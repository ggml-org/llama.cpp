#include "common-context.cuh"
#include "common-launch.cuh"
#include "internal-ops.cuh"
#include "top-k-mask.cuh"

#include <algorithm>
#include <chrono>
#include <thread>
#include <unordered_set>

#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#elif defined(_M_ARM64)
#include <intrin.h>
#endif

#define CUDA_SAXPY_BLOCK_SIZE 256

// dst = a*x + y
static __global__ void saxpy_f32(const float * x, const float * y, float * dst, const float a, const int64_t n) {
    const int64_t i = (int64_t) blockDim.x*blockIdx.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    dst[i] = a*x[i] + y[i];
}

static bool ggml_cuda_internal_saxpy_supported(int device, const ggml_tensor * op) {
    GGML_UNUSED(device);
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * y = op->src[1];

    return x != nullptr && y != nullptr &&
        x->type == GGML_TYPE_F32 && y->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
        ggml_are_same_shape(x, op) && ggml_are_same_shape(y, op) &&
        ggml_is_contiguous(x) && ggml_is_contiguous(y) && ggml_is_contiguous(op);
}

static void ggml_cuda_internal_saxpy(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x = dst->src[0];
    const ggml_tensor * y = dst->src[1];

    float a;
    memcpy(&a, &dst->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(a));

    const int64_t n          = ggml_nelements(dst);
    const int64_t num_blocks = (n + CUDA_SAXPY_BLOCK_SIZE - 1) / CUDA_SAXPY_BLOCK_SIZE;

    saxpy_f32<<<num_blocks, CUDA_SAXPY_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) x->data, (const float *) y->data, (float *) dst->data, a, n);
}

// the MoE expert cache: the experts of a group of layers share its slots, with one LRU list per frequency class
// its state is in tensors that the ops update in place:
//   map      I32 [n_expert, n_layer]: slot of each expert, -1 if not cached
//   lru      I32 [4*n_slots + 2*n_class + 4 + 2*n_log]: key (layer*n_expert + expert, -1 if empty), prev, next and class of each slot,
//            head and tail of each class list, the slots in use, then the log of the last assign:
//            hits, misses, tokens, then (expert, slot) of each hit and of each miss
//   crf      F32 [n_expert, n_layer]: decayed number of uses of each expert
//   last_use I64 [n_expert, n_layer]: clock of the layer at the last use of each expert, -1 if not used
//   clock    I64 [n_layer + 2]: tokens seen by each layer, then the hits and the misses of all layers
//   decay    F32 [n_decay + n_class]: decay of the CRF after d tokens, then the least CRF of each class
//   carry    I32 [n_layer]: fraction of a miss that each layer carries to its next assign with a share, in 1/65536
// the kernels read host memory at its host address and use warps of 32 lanes
// tests/test-moe-cache-ops.cpp has a reference of the ops on the host
#if !defined(GGML_USE_MUSA)
#define GGML_CUDA_INTERNAL_CACHE_OPS

#define CUDA_CACHE_BLOCK_SIZE 256
#define CUDA_CACHE_FILL_BLOCKS 2
#define CUDA_CACHE_FILL_STREAMS 3 // side streams of the copies, the one after them is for the book ops, the last one for the host calls
#define CUDA_CACHE_MAX_SMEM (32*1024)
#define CUDA_CACHE_SHARE_MAX_TOKENS 8 // tokens of an assign with a share

static_assert(CUDA_CACHE_FILL_STREAMS + 2 == sizeof(ggml_cuda_internal_async::streams)/sizeof(cudaStream_t), "wrong number of side streams");

struct cache_state {
    int32_t     * map;      // [n_expert, n_layer], NULL for book
    int32_t     * key_of;   // [n_slots]
    int32_t     * prev;     // [n_slots]
    int32_t     * next;     // [n_slots]
    int32_t     * list_of;  // [n_slots]
    int32_t     * head;     // [n_class]
    int32_t     * tail;     // [n_class]
    int32_t     * n_filled;
    int32_t     * log;      // hits, misses, tokens, then (expert, slot) of each
    float       * crf;      // [n_expert, n_layer]
    int64_t     * last_use; // [n_expert, n_layer]
    int64_t     * clock;    // [n_layer + 2]
    const float * decay;    // [n_decay + n_class]
    int32_t       n_expert;
    int32_t       n_layer;
    int32_t       n_slots;
    int32_t       n_class;
    int32_t       n_decay;
    int32_t       n_log;
};

// op: params layer, n_slots, n_class; map is NULL for book
static cache_state cache_state_init(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    cache_state st;
    st.n_expert = crf->ne[0];
    st.n_layer  = crf->ne[1];
    st.n_slots  = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    st.n_class  = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    st.n_decay  = decay->ne[0] - st.n_class;
    st.n_log    = (ggml_nelements(lru) - (4*(int64_t) st.n_slots + 2*st.n_class + 4))/2;
    st.map      = map ? (int32_t *) map->data : nullptr;
    st.key_of   = (int32_t *) lru->data;
    st.prev     = st.key_of   + st.n_slots;
    st.next     = st.prev     + st.n_slots;
    st.list_of  = st.next     + st.n_slots;
    st.head     = st.list_of  + st.n_slots;
    st.tail     = st.head     + st.n_class;
    st.n_filled = st.tail     + st.n_class;
    st.log      = st.n_filled + 1;
    st.crf      = (float *)   crf->data;
    st.last_use = (int64_t *) last_use->data;
    st.clock    = (int64_t *) clock->data;
    st.decay    = (const float *) decay->data;
    return st;
}

static bool cache_state_supported(
        const ggml_tensor * op, const ggml_tensor * map, const ggml_tensor * lru, const ggml_tensor * crf,
        const ggml_tensor * last_use, const ggml_tensor * clock, const ggml_tensor * decay) {
    for (const ggml_tensor * t : { lru, crf, last_use, clock, decay }) {
        if (t == nullptr || !ggml_is_contiguous(t)) {
            return false;
        }
    }
    const int64_t il      = op->op_params[GGML_INTERNAL_OP_PARAMS + 0];
    const int64_t n_slots = op->op_params[GGML_INTERNAL_OP_PARAMS + 1];
    const int64_t n_class = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    return lru->type == GGML_TYPE_I32 && crf->type == GGML_TYPE_F32 && decay->type == GGML_TYPE_F32 &&
        last_use->type == GGML_TYPE_I64 && clock->type == GGML_TYPE_I64 &&
        (map == nullptr || (map->type == GGML_TYPE_I32 && ggml_is_contiguous(map) && ggml_are_same_shape(map, crf))) &&
        ggml_are_same_shape(crf, last_use) && clock->ne[0] == crf->ne[1] + 2 && ggml_nelements(crf) <= INT32_MAX &&
        il >= 0 && il < crf->ne[1] && n_slots > 0 && n_slots <= INT32_MAX/8 && n_class > 0 && n_class <= WARP_SIZE && decay->ne[0] >= n_class &&
        ggml_nelements(lru) >= 4*n_slots + 2*n_class + 4;
}

static __device__ void cache_move(const cache_state & st, const int32_t s, const int c) {
    const int from = st.list_of[s];
    if (from == c && s == st.tail[from]) {
        return;
    }
    if (st.prev[s] >= 0) {
        st.next[st.prev[s]] = st.next[s];
    } else {
        st.head[from] = st.next[s];
    }
    if (st.next[s] >= 0) {
        st.prev[st.next[s]] = st.prev[s];
    } else {
        st.tail[from] = st.prev[s];
    }
    st.prev[s] = st.tail[c];
    st.next[s] = -1;
    if (st.tail[c] >= 0) {
        st.next[st.tail[c]] = s;
    } else {
        st.head[c] = s;
    }
    st.tail[c]    = s;
    st.list_of[s] = c;
}

static __device__ void cache_use(const cache_state & st, const int il, const int32_t key) {
    const int64_t d = st.clock[il] - st.last_use[key];
    st.crf[key]      = fmaf(st.crf[key], d < st.n_decay ? st.decay[d] : 0.0f, 1.0f);
    st.last_use[key] = st.clock[il];
}

static __device__ int cache_class_of(const cache_state & st, const int32_t key) {
    const float crf = st.crf[key];
    int c = 0;
    for (int i = 1; i < st.n_class; ++i) {
        c += crf >= st.decay[st.n_decay + i];
    }
    return c;
}

// an empty slot, else the least recently used slot of each list not selected by this layer with the max age/2^class
// called by a warp, lane c searches list c
static __device__ int32_t cache_victim(const cache_state & st, const int il, const int32_t * s_slot, const int lane) {
    int32_t s     = -1;
    int64_t score = -1; // no candidate
    bool    empty = false;
    if (lane < st.n_class) {
        for (s = st.head[lane]; s >= 0; s = st.next[s]) {
            const int32_t key = st.key_of[s];
            if (key < 0 || key / st.n_expert != il || s_slot[key % st.n_expert] == -2) {
                break;
            }
        }
        if (s >= 0) {
            const int32_t key = st.key_of[s];
            empty = key < 0;
            if (!empty) {
                // age/2^class, times 2^(n_class - 1)
                score = (st.clock[key / st.n_expert] - st.last_use[key]) << (st.n_class - 1 - lane);
            }
        }
    }
    const ggml_cuda_thread_mask_t m = __ballot_sync(GGML_CUDA_FULL_THREAD_MASK, empty);
    if (m != 0) {
        return __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, s, __ffs((unsigned int) m) - 1, WARP_SIZE);
    }
    // the max score, the lower class on ties
    int src = lane;
#pragma unroll
    for (int offset = WARP_SIZE/2; offset > 0; offset >>= 1) {
        const int64_t score_o = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, score, offset, WARP_SIZE);
        const int     src_o   = __shfl_xor_sync(GGML_CUDA_FULL_THREAD_MASK, src,   offset, WARP_SIZE);
        if (score_o > score || (score_o == score && src_o < src)) {
            score = score_o;
            src   = src_o;
        }
    }
    s = __shfl_sync(GGML_CUDA_FULL_THREAD_MASK, s, src, WARP_SIZE);
    return score < 0 ? -1 : s;
}

static __device__ void cache_book_apply(const cache_state & st, const int il, const int n_hit, const int n_miss, const int n_tokens) {
    for (int k = threadIdx.x; k < n_hit; k += blockDim.x) {
        cache_use(st, il, il*st.n_expert + st.log[3 + 2*k]);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        for (int k = 0; k < n_hit + n_miss; ++k) {
            cache_move(st, st.log[3 + 2*k + 1], cache_class_of(st, il*st.n_expert + st.log[3 + 2*k]));
        }
        st.clock[il]             += n_tokens;
        st.clock[st.n_layer + 0] += n_hit;
        st.clock[st.n_layer + 1] += n_miss;
        st.log[0] = 0;
        st.log[1] = 0;
        st.log[2] = 0;
    }
}

// one block, the list updates are serial
template <bool fused_book>
static __global__ void cache_assign(
        const int32_t * ids_ptr, int32_t * dst_ptr, int32_t * carry, const cache_state st,
        const int il, const int n_ids, const int n_tokens, const uint32_t share_q, const int n_zero) {
    const int32_t * GGML_CUDA_RESTRICT ids = ids_ptr;
    int32_t       * GGML_CUDA_RESTRICT dst = dst_ptr;

    ggml_cuda_pdl_lc();

    extern __shared__ int32_t smem[];
    int32_t * s_slot  = smem;                  // [n_expert] slot of each expert, -2 if not selected, -1 if a miss without a slot yet
    int32_t * s_first = s_slot  + st.n_expert; // [n_expert] 1 + index of the expert in s_uniq, 0 if not selected
    int32_t * s_uniq  = s_first + st.n_expert; // [n_ids] selected experts in the order of their first use
    int32_t * s_pos   = s_uniq  + n_ids;       // [n_ids] index in ids of the first use
    int32_t * s_miss  = s_pos   + n_ids;       // [n_ids] misses, as indices in s_uniq
    int32_t * s_ids   = s_miss  + n_ids;       // [n_ids]
    __shared__ int n_uniq;
    __shared__ int n_miss;
    __shared__ int n_host; // the misses left to the host are the first ones of s_miss

    int32_t * map = st.map + (int64_t) il*st.n_expert;

#if !defined(GGML_USE_HIP)
    // the kernels between two layers evict the lists from the caches, load them in parallel before the serial updates
    for (int i = 32*threadIdx.x; i < 4*st.n_slots + 2*st.n_class; i += 32*blockDim.x) {
        asm volatile("prefetch.global.L1 [%0];" :: "l"(st.key_of + i));
    }
#endif

    for (int e = threadIdx.x; e < st.n_expert; e += blockDim.x) {
        s_slot[e]  = -2;
        s_first[e] = 0;
    }
    __syncthreads();

    // the kernel reads the ids and the state from here on
    ggml_cuda_pdl_sync();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e = ids[i];
        s_ids[i]       = e;
        dst[n_ids + i] = -1;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n = 0;
        for (int i = 0; i < n_ids; ++i) {
            const int32_t e = s_ids[i];
            if (s_first[e] == 0) {
                s_uniq[n] = e;
                s_pos[n]  = i;
                s_first[e] = ++n;
            }
        }
        n_uniq = n;
    }
    __syncthreads();

    // load s_slot once per unique expert to avoid duplicate-ID write races; update CRF of misses
    for (int k = threadIdx.x; k < n_uniq; k += blockDim.x) {
        const int32_t e = s_uniq[k];
        const int32_t s = map[e];
        s_slot[e] = s;
        if (s < 0) {
            cache_use(st, il, il*st.n_expert + e);
        }
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int n     = 0;
        int n_hit = 0;
        for (int k = 0; k < n_uniq; ++k) {
            const int32_t s = s_slot[s_uniq[k]];
            if (s < 0) {
                s_miss[n++] = k;
            } else {
                st.log[3 + 2*n_hit + 0] = s_uniq[k];
                st.log[3 + 2*n_hit + 1] = s;
                n_hit++;
            }
        }

        // with a share, part of the misses is left to the host once the cache is full, the carry keeps the share right on average
        int n_keep = 0;
        if (carry != nullptr) {
            const uint64_t acc = (uint64_t) n*(*st.n_filled == st.n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            n_keep    = (int) min(acc >> 16, (uint64_t) n);
        }
        if (n_keep > 0) {
            // the misses with the lowest CRF, all the misses are used at the same clock
            const float * crf = st.crf + (int64_t) il*st.n_expert;
            for (int i = 1; i < n; ++i) {
                const int32_t k = s_miss[i];
                const int32_t e = s_uniq[k];
                int j = i;
                for (; j > 0; --j) {
                    const int32_t e_j = s_uniq[s_miss[j - 1]];
                    if (!(crf[e_j] > crf[e] || (crf[e_j] == crf[e] && e_j > e))) {
                        break;
                    }
                    s_miss[j] = s_miss[j - 1];
                }
                s_miss[j] = k;
            }
            // each gets one of the n_zero slots after the cached ones that its tokens do not use yet, a miss that gets none is copied
            const int n_used = n_ids/n_tokens;
            uint64_t token_zero[CUDA_CACHE_SHARE_MAX_TOKENS] = { 0 };
            for (int i = 0; i < n_keep; ) {
                const int32_t e = s_uniq[s_miss[i]];
                uint64_t used = 0;
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        used |= token_zero[k/n_used];
                    }
                }
                const int z = used == ~0ull ? 64 : __ffsll((long long) ~used) - 1;
                if (z >= n_zero) {
                    n_keep--;
                    const int32_t t = s_miss[i];
                    s_miss[i]      = s_miss[n_keep];
                    s_miss[n_keep] = t;
                    continue;
                }
                for (int k = 0; k < n_ids; ++k) {
                    if (s_ids[k] == e) {
                        token_zero[k/n_used] |= 1ull << z;
                    }
                }
                s_slot[e] = st.n_slots + z;
                i++;
            }
        }

        // the copied misses in expert order, so that consecutive experts often get consecutive slots
        for (int i = n_keep + 1; i < n; ++i) {
            const int32_t k = s_miss[i];
            int j = i;
            for (; j > n_keep && s_uniq[s_miss[j - 1]] > s_uniq[k]; --j) {
                s_miss[j] = s_miss[j - 1];
            }
            s_miss[j] = k;
        }
        n_miss = n;
        n_host = n_keep;
    }
    __syncthreads();

    if (threadIdx.x < WARP_SIZE) {
        const int lane = threadIdx.x;
        for (int i = n_host; i < n_miss; ++i) {
            const int32_t k = s_miss[i];
            const int32_t e = s_uniq[k];
            const int32_t v = cache_victim(st, il, s_slot, lane);
            if (lane == 0 && v >= 0) {
                if (st.key_of[v] >= 0) {
                    st.map[st.key_of[v]] = -1;
                } else {
                    (*st.n_filled)++;
                }
                st.key_of[v] = il*st.n_expert + e;
                map[e]       = v;
                s_slot[e]    = v;
                cache_move(st, v, cache_class_of(st, il*st.n_expert + e));
                dst[n_ids + s_pos[k]] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 0] = e;
                st.log[3 + 2*(n_uniq - n_miss + i - n_host) + 1] = v;
            }
            ggml_cuda_syncwarp();
        }
    }
    __syncthreads();

    for (int i = threadIdx.x; i < n_ids; i += blockDim.x) {
        const int32_t e      = s_ids[i];
        const int32_t s      = s_slot[e];
        const bool    host   = s >= st.n_slots;
        const bool    copied = dst[n_ids + s_pos[s_first[e] - 1]] >= 0;
        dst[i]           = s;
        dst[2*n_ids + i] = copied || host ? -1 : s;
        dst[3*n_ids + i] = copied ? s : -1;
        if (carry != nullptr) {
            dst[4*n_ids + i] = host ? e : -1;
        }
    }

    if constexpr (fused_book) {
        // st.log[3..] was published before the previous __syncthreads(); skip redundant header writes and barrier
        cache_book_apply(st, il, n_uniq - n_miss, n_miss - n_host, n_tokens);
    } else if (threadIdx.x == 0) {
        st.log[0] = n_uniq - n_miss;
        st.log[1] = n_miss - n_host;
        st.log[2] = n_tokens;
    }
}

static __global__ void cache_book(const cache_state st, const int il) {
    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    cache_book_apply(st, il, st.log[0], st.log[1], st.log[2]);
}

// ggml_internal_cache_assign: give a cache slot to each selected expert of a layer
// args: ids I32 [n_used, n_tokens]: the selected experts, in [0, n_expert), then map, lru, crf, last_use, clock, decay, and carry for a share
// params: layer, n_slots, n_class, and for a share: the share of the misses in 1/65536, n_zero
// dst:  I32 [n_used*n_tokens, 4]: the slot of each selected expert, the expert to copy to that slot (-1 if none),
//       the slot if the expert was cached (else -1), the slot if the expert is copied (else -1)
// a miss takes an empty slot, else the least recently used slot of each class with the max age/2^class
// with a share, dst is [n_used*n_tokens, 5]: once all the slots are in use, the share of the misses with the lowest CRF is left to the host.
// such an expert is not cached: its slot is one of the n_zero slots after the cached ones, which no other expert of its tokens has (a miss
// that gets none is copied), it is -1 in the two planes after it, and the last plane has the expert, -1 for the others
// the CRF and the list position of the hits, the clock and the counters are left to ggml_internal_cache_book,
// which must run before the next assign on the same state
// ggml_internal_cache_assign_book: same contract as ggml_internal_cache_assign, but also runs cache_book before returning
static size_t ggml_cuda_internal_cache_assign_smem(const ggml_tensor * op) {
    return (2*op->src[3]->ne[0] + 4*ggml_nelements(op->src[0]))*sizeof(int32_t);
}

static bool ggml_cuda_internal_cache_assign_supported(int device, const ggml_tensor * op) {
    if (device < 0 || device >= ggml_cuda_info().device_count || ggml_cuda_info().devices[device].warp_size != WARP_SIZE) {
        return false;
    }
    const ggml_tensor * ids = op->src[0];
    if (ids == nullptr || op->src[1] == nullptr || !cache_state_supported(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6])) {
        return false;
    }
    const cache_state st    = cache_state_init(op, op->src[1], op->src[2], op->src[3], op->src[4], op->src[5], op->src[6]);
    const int64_t     n_ids = ggml_nelements(ids);

    const ggml_tensor * carry = op->src[7];
    if (carry != nullptr) {
        const int64_t share_q = op->op_params[GGML_INTERNAL_OP_PARAMS + 3];
        const int64_t n_zero  = op->op_params[GGML_INTERNAL_OP_PARAMS + 4];
        if (carry->type != GGML_TYPE_I32 || !ggml_is_contiguous(carry) || ggml_nelements(carry) != st.n_layer ||
                share_q < 0 || share_q > 65536 || n_zero < 0 || n_zero > 64 || ggml_nrows(ids) > CUDA_CACHE_SHARE_MAX_TOKENS) {
            return false;
        }
    }

    return ids->type == GGML_TYPE_I32 && ggml_is_contiguous(ids) && op->type == GGML_TYPE_I32 && ggml_is_contiguous(op) &&
        op->ne[0] == n_ids && op->ne[1] == (carry != nullptr ? 5 : 4) && n_ids > 0 &&
        std::min<int64_t>(n_ids, st.n_expert) <= std::min(st.n_slots, st.n_log) &&
        ggml_cuda_internal_cache_assign_smem(op) <= CUDA_CACHE_MAX_SMEM;
}

template <bool fused_book>
static void ggml_cuda_internal_cache_assign_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ids   = dst->src[0];
    const ggml_tensor * carry = dst->src[7];
    const int32_t       il    = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, dst->src[1], dst->src[2], dst->src[3], dst->src[4], dst->src[5], dst->src[6]);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), ggml_cuda_internal_cache_assign_smem(dst), ctx.stream());
    ggml_cuda_kernel_launch(cache_assign<fused_book>, launch_params,
        (const int32_t *) ids->data, (int32_t *) dst->data, carry ? (int32_t *) carry->data : nullptr, st, il,
        (int) ggml_nelements(ids), (int) ggml_nrows(ids),
        (uint32_t) dst->op_params[GGML_INTERNAL_OP_PARAMS + 3], (int) dst->op_params[GGML_INTERNAL_OP_PARAMS + 4]);
}

static void ggml_cuda_internal_cache_assign(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_cache_assign_impl<false>(ctx, dst);
}

static void ggml_cuda_internal_cache_assign_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_cache_assign_impl<true>(ctx, dst);
}

// few blocks: the source is read over the bus, more loads in flight do not make it faster
static __global__ void cache_fill(
        const int32_t * fills_ptr, const char * host_ptr, char * dst_ptr, const int n, const int64_t row_size) {
    const int32_t * GGML_CUDA_RESTRICT fills = fills_ptr;
    const char    * GGML_CUDA_RESTRICT host  = host_ptr;
    char          * GGML_CUDA_RESTRICT dst   = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t i0 = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    const int64_t di = (int64_t) gridDim.x*blockDim.x;

    for (int k = 0; k < n; ++k) {
        const int32_t src_row = fills[n + k];
        if (src_row < 0) {
            continue;
        }
        const char * s = host + src_row*row_size;
        char       * d = dst  + fills[k]*row_size;

        int64_t n_vec = 0;
        if ((((uintptr_t) s | (uintptr_t) d) & 15) == 0) {
            const int4 * s4 = (const int4 *) s;
            int4       * d4 = (int4 *) d;
            n_vec = row_size/16;
            int64_t i = i0;
            // several loads in flight
            for (; i + 3*di < n_vec; i += 4*di) {
                const int4 a0 = s4[i + 0*di];
                const int4 a1 = s4[i + 1*di];
                const int4 a2 = s4[i + 2*di];
                const int4 a3 = s4[i + 3*di];
                d4[i + 0*di] = a0;
                d4[i + 1*di] = a1;
                d4[i + 2*di] = a2;
                d4[i + 3*di] = a3;
            }
            for (; i < n_vec; i += di) {
                d4[i] = s4[i];
            }
        }
        for (int64_t i = 16*n_vec + i0; i < row_size; i += di) {
            d[i] = s[i];
        }
    }
}

// ggml_internal_cache_fill: copy rows from host memory to rows of a tensor
// args: fills I32 [n, 2 or more]: the row of the tensor, then the row of the host memory to copy there, -1 for none
//       rows  any type, the rows are the slices of dimension dim
// params: address of the host memory (int64), dim
// the result is fills, in place: a node that reads the copied rows takes their rows from the result, so that it follows the copy
static const char * ggml_cuda_internal_cache_fill_host(const ggml_tensor * op) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS], sizeof(addr));
    return (const char *) (intptr_t) addr;
}

// true if the device reads and writes the host memory at its host address
static bool ggml_cuda_internal_host_mapped(int device, const void * ptr) {
    ggml_cuda_set_device(device);
    cudaPointerAttributes attr;
    if (cudaPointerGetAttributes(&attr, ptr) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return attr.type == cudaMemoryTypeHost && attr.devicePointer == ptr;
}

static bool ggml_cuda_internal_cache_fill_supported(int device, const ggml_tensor * op) {
    const ggml_tensor * fills = op->src[0];
    const ggml_tensor * rows  = op->src[1];
    const int32_t       dim   = op->op_params[GGML_INTERNAL_OP_PARAMS + 2];

    if (fills == nullptr || fills->type != GGML_TYPE_I32 || !ggml_is_contiguous(fills) || fills->ne[1] < 2 ||
            rows == nullptr || dim < 0 || dim >= GGML_MAX_DIMS || !ggml_is_contiguous(rows)) {
        return false;
    }

    // the device must be able to read the host memory at its host address, a graph that is only measured has none
    const char * host = ggml_cuda_internal_cache_fill_host(op);
    return host == nullptr || ggml_cuda_internal_host_mapped(device, host);
}

static bool cache_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a->buffer == b->buffer && a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

#if defined(GGML_USE_HIP)
static cudaEvent_t cache_hip_acquire_event(ggml_cuda_internal_async & as, cudaStream_t stream) {
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &status));
    if (status != cudaStreamCaptureStatusNone) {
        if (as.hip_capture_idx >= as.hip_capture_events.size()) {
            cudaEvent_t ev = nullptr;
            CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
            as.hip_capture_events.push_back(ev);
        }
        return as.hip_capture_events[as.hip_capture_idx++];
    }
    const size_t n = as.hip_events.size();
    for (size_t i = 0; i < n; ++i) {
        const size_t idx = (as.hip_event_cursor + i) % n;
        const cudaError_t err = cudaEventQuery(as.hip_events[idx]);
        if (err == cudaSuccess) {
            as.hip_event_cursor = (idx + 1) % n;
            return as.hip_events[idx];
        }
        if (err != cudaErrorNotReady) {
            CUDA_CHECK(err);
        }
        (void) cudaGetLastError(); // not ready is no error
    }
    cudaEvent_t ev = nullptr;
    CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    as.hip_events.push_back(ev);
    as.hip_event_cursor = 0;
    return ev;
}
#endif

// stream dst waits for the work that stream src got so far
static void cache_stream_wait(ggml_cuda_internal_async & as, cudaStream_t dst, cudaStream_t src) {
#if defined(GGML_USE_HIP)
    cudaEvent_t ev = cache_hip_acquire_event(as, src);
    CUDA_CHECK(cudaEventRecord(ev, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, ev, 0));
#else
    if (as.event == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event, src));
    CUDA_CHECK(cudaStreamWaitEvent(dst, as.event, 0));
#endif
}

static cudaStream_t cache_side_stream(ggml_cuda_internal_async & as, const int i) {
    if (as.streams[i] == nullptr) {
#if defined(GGML_USE_HIP)
        if (i == 0) {
            int low = 0, high = 0;
            CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&low, &high));
            CUDA_CHECK(cudaStreamCreateWithPriority(&as.streams[i], cudaStreamNonBlocking, high));
            return as.streams[i];
        }
#endif
        CUDA_CHECK(cudaStreamCreateWithFlags(&as.streams[i], cudaStreamNonBlocking));
    }
    return as.streams[i];
}

static void cache_join_fills(ggml_backend_cuda_context & ctx) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
#if defined(GGML_USE_HIP)
    if (!as.fills.empty() && as.streams[0] != nullptr) {
        cache_stream_wait(as, ctx.stream(), as.streams[0]);
    }
    as.fills.clear();
#else
    for (int i = 0; i < std::min<int>(as.fills.size(), CUDA_CACHE_FILL_STREAMS); ++i) {
        cache_stream_wait(as, ctx.stream(), as.streams[i]);
    }
    as.fills.clear();
#endif
}

// the copies run on side streams next to the nodes after them, until a node takes the result of one of them:
// the cached rows are read while the missing ones are copied, and the copies of a layer run next to each other
static void ggml_cuda_internal_cache_fill(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const ggml_tensor * rows = dst->src[1];
    const int32_t       dim  = dst->op_params[GGML_INTERNAL_OP_PARAMS + 2];
    const char        * host = ggml_cuda_internal_cache_fill_host(dst);
    GGML_ASSERT(host != nullptr);

    // a copy to the rows of an open copy runs after it
    for (const ggml_tensor * open : as.fills) {
        if (cache_overlap(open->src[1], rows)) {
            cache_join_fills(ctx);
            break;
        }
    }

#if defined(GGML_USE_HIP)
    // single high-priority fill stream avoids ACE queue oversubscription and cross-stream event aliasing on HIP
    cudaStream_t side = cache_side_stream(as, 0);
    if (as.fills.empty() || dst->src[0] != as.fills.back()) {
        cache_stream_wait(as, side, ctx.stream());
    }
#else
    cudaStream_t side = cache_side_stream(as, as.fills.size() % CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
#endif
    as.fills.push_back(dst);

    // the result is the list, in place
    const ggml_cuda_kernel_launch_params launch_params(dim3(CUDA_CACHE_FILL_BLOCKS), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_fill, launch_params,
        (const int32_t *) dst->data, host, (char *) rows->data, (int) dst->ne[0], (int64_t) rows->nb[dim]);
}

// ggml_internal_cache_book: the part of ggml_internal_cache_assign that its result does not need, in place on lru:
// the CRF and the promotion of the hits, then the misses again so that the lists end as if the hits were promoted first, the clock, the counters
// args: lru, the result of the assign (not read), crf, last_use, clock, decay
// params: layer, n_slots, n_class
static bool ggml_cuda_internal_cache_book_supported(int device, const ggml_tensor * op) {
    if (device < 0 || device >= ggml_cuda_info().device_count || ggml_cuda_info().devices[device].warp_size != WARP_SIZE) {
        return false;
    }
    return cache_state_supported(op, nullptr, op->src[0], op->src[2], op->src[3], op->src[4], op->src[5]) &&
        op->type == GGML_TYPE_I32 && ggml_is_contiguous(op);
}

// on a side stream until a node takes a tensor of the state that it updates
static void ggml_cuda_internal_cache_book(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;
    const int32_t il = dst->op_params[GGML_INTERNAL_OP_PARAMS + 0];

    const cache_state st = cache_state_init(dst, nullptr, dst, dst->src[2], dst->src[3], dst->src[4], dst->src[5]);

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS);
    cache_stream_wait(as, side, ctx.stream());
    as.books.push_back(dst);

    const ggml_cuda_kernel_launch_params launch_params(dim3(1), dim3(CUDA_CACHE_BLOCK_SIZE), 0, side);
    ggml_cuda_kernel_launch(cache_book, launch_params, st, il);
}

static bool cache_is_fill(const ggml_tensor * node) {
    const char * id = ggml_internal_op_id(node);
    return id != nullptr && strcmp(id, "ggml_internal_cache_fill") == 0;
}

// true if the node takes the result of an open copy, also through views
// a copy that takes it only passes the list on
static bool cache_reads_fill(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    if (cache_is_fill(node)) {
        return false;
    }
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.fills.begin(), as.fills.end(), src) != as.fills.end()) {
                return true;
            }
        }
    }
    return false;
}

// a function of the host called from within the graph, e.g. to compute part of a layer on the CPU while the device computes the rest
//
// ggml_internal_host_call: copy tensors to host memory and call a function of the host
// args: cond I32, then up to 3 more tensors of any type
// params: address of the host memory (int64), of the function void (*)(void *) (int64) and of its argument (int64)
// the host memory gets the number of elements >= 0 of cond (int32) and, if it is not 0, the args from byte 64 on, one after the other,
// each padded to 64 bytes. Then the function is called, in any case
// result: I32 [1], that number
// the copy and the call run on a side stream next to the nodes after the op, until a node takes the result
// the function is called by the thread that queues the graph or waits for the backend, which has the threads of the application to compute:
// the stream waits for it on a thread of the CUDA runtime. If no thread comes in time, e.g. because it waits for the device
// in some other way, that thread calls the function
// the thread of the runtime spins while it waits: an application is slowed down by it when its own threads or other programs
// use all the CPUs
#define CUDA_HOST_CALL_MAX_ARGS 4
#define CUDA_HOST_CALL_ARGS 64
#define CUDA_HOST_CALL_TIMEOUT_MS 100

struct host_call_args {
    const char * data[CUDA_HOST_CALL_MAX_ARGS];
    int64_t      size[CUDA_HOST_CALL_MAX_ARGS];
    int          n;
};

// one block, the arguments are small
static __global__ void host_call_store(const host_call_args args, char * host_ptr, int32_t * dst_ptr) {
    char    * GGML_CUDA_RESTRICT host = host_ptr;
    int32_t * GGML_CUDA_RESTRICT dst  = dst_ptr;

    __shared__ int count;
    if (threadIdx.x == 0) {
        count = 0;
    }
    __syncthreads();

    const int32_t * cond = (const int32_t *) args.data[0];
    int n = 0;
    for (int64_t i = threadIdx.x; i < args.size[0]/4; i += blockDim.x) {
        n += cond[i] >= 0;
    }
    if (n > 0) {
        atomicAdd(&count, n);
    }
    __syncthreads();

    if (count > 0) {
        int64_t offset = CUDA_HOST_CALL_ARGS;
        for (int a = 0; a < args.n; ++a) {
            const char * s = args.data[a];
            char       * d = host + offset;
            if ((((uintptr_t) s | (uintptr_t) d | (uintptr_t) args.size[a]) & 15) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/16; i += blockDim.x) {
                    ((int4 *) d)[i] = ((const int4 *) s)[i];
                }
            } else if ((((uintptr_t) s | (uintptr_t) args.size[a]) & 3) == 0) {
                for (int64_t i = threadIdx.x; i < args.size[a]/4; i += blockDim.x) {
                    ((int32_t *) d)[i] = ((const int32_t *) s)[i];
                }
            } else {
                for (int64_t i = threadIdx.x; i < args.size[a]; i += blockDim.x) {
                    d[i] = s[i];
                }
            }
            offset += (args.size[a] + 63) & ~(int64_t) 63;
        }
    }

    if (threadIdx.x == 0) {
        dst[0]            = count;
        *(int32_t *) host = count;
    }

    // the host reads the memory after the kernel
    __threadfence_system();
}

static void host_call_run(ggml_cuda_internal_async::host_request * req) {
    req->fn(req->user);
    req->n_served.fetch_add(1);
}

// call the function of the host call that waits for it, if any
static void host_call_serve(ggml_cuda_internal_async & as) {
    ggml_cuda_internal_async::host_request * req = as.pending.exchange(nullptr);
    if (req != nullptr) {
        host_call_run(req);
    }
}

// one step of a wait without a system call
static inline void host_call_relax() {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) && (defined(__clang__) || defined(__GNUC__))
    __asm__ __volatile__("yield" ::: "memory");
#elif defined(_M_ARM64)
    __yield();
#endif
}

// on a thread of the CUDA runtime, one call at a time: they are on one stream
static void CUDART_CB host_call_gate(void * data) {
    ggml_cuda_internal_async::host_request * req = (ggml_cuda_internal_async::host_request *) data;

    const int64_t n = req->n_served.load();
    req->as->pending.store(req);

    // the wait yields only now and then: a loop of yields is a loop of system calls, and those slow down the thread that computes
    // on the other logical CPU of the core
    const auto t0 = std::chrono::steady_clock::now();
    for (int64_t i = 1; req->n_served.load() == n; ++i) {
        if (i % 1024 != 0) {
            host_call_relax();
            continue;
        }
        std::this_thread::yield();
        if (std::chrono::steady_clock::now() - t0 > std::chrono::milliseconds(CUDA_HOST_CALL_TIMEOUT_MS)) {
            ggml_cuda_internal_async::host_request * expected = req;
            if (req->as->pending.compare_exchange_strong(expected, nullptr)) {
                host_call_run(req);
            }
        }
    }
}

static void * ggml_cuda_internal_address(const ggml_tensor * op, const int i) {
    int64_t addr;
    memcpy(&addr, &op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], sizeof(addr));
    return (void *) (intptr_t) addr;
}

static bool ggml_cuda_internal_host_call_supported(int device, const ggml_tensor * op) {
    int n_args = 0;
    while (n_args < GGML_MAX_SRC && op->src[n_args] != nullptr) {
        if (!ggml_is_contiguous(op->src[n_args])) {
            return false;
        }
        n_args++;
    }
    if (n_args == 0 || n_args > CUDA_HOST_CALL_MAX_ARGS || op->src[0]->type != GGML_TYPE_I32 || op->type != GGML_TYPE_I32 || ggml_nelements(op) != 1) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % 64 == 0 && ggml_cuda_internal_host_mapped(device, host) && ggml_cuda_internal_address(op, 1) != nullptr);
}

static void ggml_cuda_internal_host_call(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_internal_async & as = *ctx.internal_async;

    host_call_args args = {};
    while (args.n < CUDA_HOST_CALL_MAX_ARGS && dst->src[args.n] != nullptr) {
        args.data[args.n] = (const char *) dst->src[args.n]->data;
        args.size[args.n] = ggml_nbytes(dst->src[args.n]);
        args.n++;
    }
    char * host = (char *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    // the request of the call, also for the graphs that capture it
    void (*fn)(void *) = (void (*)(void *)) ggml_cuda_internal_address(dst, 1);
    void * user        = ggml_cuda_internal_address(dst, 2);
    ggml_cuda_internal_async::host_request * req = nullptr;
    for (const auto & r : as.requests) {
        if (r->fn == fn && r->user == user) {
            req = r.get();
        }
    }
    if (req == nullptr) {
        as.requests.push_back(std::make_unique<ggml_cuda_internal_async::host_request>());
        req = as.requests.back().get();
        req->as   = &as;
        req->fn   = fn;
        req->user = user;
    }

    cudaStream_t side = cache_side_stream(as, CUDA_CACHE_FILL_STREAMS + 1);
    cache_stream_wait(as, side, ctx.stream());

    // without a capture, the function is called before the call joins
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &capture));
    int64_t n_served = -1;
    if (capture == cudaStreamCaptureStatusNone) {
        n_served = req->n_served.load() + 1;
        for (const auto & w : as.waits) {
            n_served += w.first == req && w.second >= 0;
        }
    }
    as.calls.push_back(dst);
    as.waits.emplace_back(req, n_served);

    // a plain launch: the kernel must not start before the function of the call before it has returned
    host_call_store<<<1, CUDA_CACHE_BLOCK_SIZE, 0, side>>>(args, host, (int32_t *) dst->data);
    CUDA_CHECK(cudaGetLastError());

    // a node that writes to the arguments waits for the copy, not for the function
#if defined(GGML_USE_HIP)
    as.event_call = cache_hip_acquire_event(as, side);
    CUDA_CHECK(cudaEventRecord(as.event_call, side));
#else
    if (as.event_call == nullptr) {
        CUDA_CHECK(cudaEventCreateWithFlags(&as.event_call, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(as.event_call, side));
#endif

#if CUDART_VERSION >= 13040
    // cudaLaunchHostFunc_v2 needs a CUDA 13.1 driver (cuLaunchHostFunc_v13010), and the driver can be older than the toolkit
    if (ggml_cuda_info().driver_version >= 13010) {
        // the runtime spins while it waits for the copy, the function starts a few us earlier than with cudaLaunchHostFunc
        CUDA_CHECK(cudaLaunchHostFunc_v2(side, host_call_gate, req, cudaHostTaskSpinWait));
        return;
    }
#endif // CUDART_VERSION >= 13040
    CUDA_CHECK(cudaLaunchHostFunc(side, host_call_gate, req));
}

// grid: [rows, chunks of a row]
template <bool vec4>
static __global__ void host_add(const int32_t * ticket, const int32_t * rows, const float * host_ptr, float * dst_ptr, const int64_t ne0) {
    const float * GGML_CUDA_RESTRICT host = host_ptr;
    float       * GGML_CUDA_RESTRICT dst  = dst_ptr;

    ggml_cuda_pdl_lc();
    ggml_cuda_pdl_sync();

    const int64_t k = blockIdx.x;
    const int64_t i = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;

    if (ticket[0] == 0 || (rows != nullptr && rows[k] < 0)) {
        return;
    }

    // 4 elements per load: the reads of the host memory are bound by their latency
    if (vec4) {
        if (i < ne0/4) {
            const int64_t j = k*(ne0/4) + i;
            const float4  a = ((const float4 *) dst)[j];
            const float4  b = ((const float4 *) host)[j];
            ((float4 *) dst)[j] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    } else if (i < ne0) {
        dst[k*ne0 + i] += host[k*ne0 + i];
    }
}

// ggml_internal_host_add: add rows that the function of a ggml_internal_host_call left in host memory, in place
// args: x F32, the result of the call, optional rows I32 with one element per row of x: the host memory has the rows with an element >= 0
//       more args are not read: with the arguments of the call here, the graph keeps them until the function has returned
// params: address of the host memory (int64), which has the layout of x
// the rows are added after the function returned, and only if the result of the call is not 0
static bool ggml_cuda_internal_host_add_supported(int device, const ggml_tensor * op) {
    const ggml_tensor * x      = op->src[0];
    const ggml_tensor * ticket = op->src[1];
    const ggml_tensor * rows   = op->src[2];

    if (x == nullptr || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || op->type != GGML_TYPE_F32 || !ggml_are_same_shape(op, x) ||
            ticket == nullptr || ticket->type != GGML_TYPE_I32 || ggml_nelements(ticket) != 1 ||
            (rows != nullptr && (rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != ggml_nrows(x)))) {
        return false;
    }

    // a graph that is only measured has no host memory
    const void * host = ggml_cuda_internal_address(op, 0);
    return host == nullptr || ((uintptr_t) host % sizeof(float) == 0 && ggml_cuda_internal_host_mapped(device, host));
}

static void ggml_cuda_internal_host_add(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * ticket = dst->src[1];
    const ggml_tensor * rows   = dst->src[2];
    const float       * host   = (const float *) ggml_cuda_internal_address(dst, 0);
    GGML_ASSERT(host != nullptr);

    const bool    vec4 = dst->ne[0] % 4 == 0 && (((uintptr_t) dst->data | (uintptr_t) host) & 15) == 0;
    const int64_t n    = vec4 ? dst->ne[0]/4 : dst->ne[0];

    const dim3 grid(ggml_nrows(dst), (n + CUDA_CACHE_BLOCK_SIZE - 1)/CUDA_CACHE_BLOCK_SIZE);
    const ggml_cuda_kernel_launch_params launch_params(grid, dim3(CUDA_CACHE_BLOCK_SIZE), 0, ctx.stream());
    if (vec4) {
        ggml_cuda_kernel_launch(host_add<true>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    } else {
        ggml_cuda_kernel_launch(host_add<false>, launch_params,
            (const int32_t *) ticket->data, rows ? (const int32_t *) rows->data : nullptr, host, (float *) dst->data, (int64_t) dst->ne[0]);
    }
}

// true if the node takes the result of an open host call, also through views
static bool host_reads_call(const ggml_cuda_internal_async & as, const ggml_tensor * node) {
    for (int j = 0; j < GGML_MAX_SRC; ++j) {
        for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
            if (std::find(as.calls.begin(), as.calls.end(), src) != as.calls.end()) {
                return true;
            }
        }
    }
    return false;
}
#endif // GGML_CUDA_INTERNAL_CACHE_OPS

ggml_cuda_internal_async::~ggml_cuda_internal_async() {
#if defined(GGML_USE_HIP)
    for (cudaEvent_t ev : hip_events) {
        CUDA_CHECK(cudaEventDestroy(ev));
    }
    for (cudaEvent_t ev : hip_capture_events) {
        CUDA_CHECK(cudaEventDestroy(ev));
    }
#else
    if (event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event));
    }
    if (event_call != nullptr) {
        CUDA_CHECK(cudaEventDestroy(event_call));
    }
#endif
    for (cudaStream_t stream : streams) {
        if (stream != nullptr) {
            CUDA_CHECK(cudaStreamDestroy(stream));
        }
    }
}

bool ggml_cuda_internal_async_open(const ggml_backend_cuda_context & ctx) {
    return !ctx.internal_async->fills.empty() || !ctx.internal_async->books.empty() || !ctx.internal_async->calls.empty();
}

void ggml_cuda_internal_async_join(ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;

    // the thread that queues the graph calls the functions of its host calls
    host_call_serve(as);

    // a node that takes or updates a tensor of the state of an open book kernel
    bool join = node == nullptr;
    for (size_t i = 0; i < as.books.size() && !join; ++i) {
        const ggml_tensor * book = as.books[i];
        const ggml_tensor * states[] = { book, book->src[2], book->src[3], book->src[4] };
        for (const ggml_tensor * state : states) {
            join = join || cache_overlap(node, state);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                join = join || (node->src[j] != nullptr && cache_overlap(node->src[j], state));
            }
        }
    }
    if (join && !as.books.empty()) {
        cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS]);
        as.books.clear();
    }

    // a node that takes the result of an open copy, or writes to the list that an open copy reads
    join = node == nullptr || cache_reads_fill(as, node);
    for (size_t i = 0; i < as.fills.size() && !join && !cache_is_fill(node); ++i) {
        join = cache_overlap(node, as.fills[i]);
    }
    if (join && !as.fills.empty()) {
        cache_join_fills(ctx);
    }

    // a node that takes the result of an open host call waits for its function
    // a node that writes to the arguments of an open call waits for their copy to the host
    if (!as.calls.empty()) {
        if (node == nullptr || host_reads_call(as, node)) {
            cache_stream_wait(as, ctx.stream(), as.streams[CUDA_CACHE_FILL_STREAMS + 1]);

            // the functions are called before the nodes after this one: such a node may wait for the stream (e.g. a MUL_MAT_ID that reads
            // its ids on the host), and the function of a call that the stream waits for would not be called then
            for (const auto & w : as.waits) {
                while (w.first->n_served.load() < w.second) {
                    host_call_serve(as);
                }
            }
            as.calls.clear();
            as.waits.clear();
        } else {
            bool wait = false;
            for (const ggml_tensor * call : as.calls) {
                for (int j = 0; j < GGML_MAX_SRC && call->src[j] != nullptr; ++j) {
                    wait = wait || cache_overlap(node, call->src[j]);
                }
            }
            if (wait) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), as.event_call, 0));
            }
        }
    }
#if defined(GGML_USE_HIP)
    if (node == nullptr) {
        // end of graph/chunk capture or eager compute; allow reusing capture event handles on next capture
        as.hip_capture_idx = 0;
    }
#endif
#else
    GGML_UNUSED_VARS(ctx, node);
#endif
}

void ggml_cuda_internal_async_serve(ggml_backend_cuda_context & ctx) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    ggml_cuda_internal_async & as = *ctx.internal_async;
    if (as.requests.empty()) {
        return;
    }
    ggml_cuda_set_device(ctx.device);
    while (cudaStreamQuery(ctx.stream()) == cudaErrorNotReady) {
        host_call_serve(as);
    }
    (void) cudaGetLastError(); // not ready is no error
#else
    GGML_UNUSED(ctx);
#endif
}

bool ggml_cuda_internal_async_reads(const ggml_backend_cuda_context & ctx, const ggml_tensor * node) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    return cache_reads_fill(*ctx.internal_async, node) || host_reads_call(*ctx.internal_async, node);
#else
    GGML_UNUSED_VARS(ctx, node);
    return false;
#endif
}

void ggml_cuda_internal_async_reorder(ggml_cgraph * cgraph) {
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_CACHE_OVERLAP");
        return env == nullptr || atoi(env) != 0;
    }();
    if (!enabled || cgraph == nullptr || cgraph->n_nodes <= 1) {
        return;
    }

    auto base_tensor = [](const ggml_tensor * t) {
        while (t != nullptr && t->view_src != nullptr) {
            t = t->view_src;
        }
        return t;
    };

    auto is_async_op = [](const ggml_tensor * t, const char * target) {
        const char * id = ggml_internal_op_id(t);
        return id != nullptr && strcmp(id, target) == 0;
    };

    auto reads_any = [](const ggml_tensor * node, const std::vector<const ggml_tensor *> & open) {
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            for (const ggml_tensor * src = node->src[j]; src != nullptr; src = ggml_cuda_is_view_or_noop(src) ? src->src[0] : nullptr) {
                if (std::find(open.begin(), open.end(), src) != open.end()) {
                    return true;
                }
            }
        }
        return false;
    };

    auto is_mutating_op = [](const ggml_tensor * t) {
        if (t->op == GGML_OP_CPY || t->op == GGML_OP_SET || t->op == GGML_OP_SET_ROWS ||
            t->op == GGML_OP_FILL || t->op == GGML_OP_CUSTOM || t->op == GGML_OP_NONE) {
            return true;
        }
        if (t->view_src != nullptr && !ggml_cuda_is_view_or_noop(t)) {
            return true; // in-place op
        }
        return false;
    };

    std::vector<const ggml_tensor *> open_fills;
    std::vector<const ggml_tensor *> open_calls;

    int i = 0;
    while (i < cgraph->n_nodes) {
        ggml_tensor * node = cgraph->nodes[i];
        if (ggml_cuda_is_view_or_noop(node)) {
            i++;
            continue;
        }
        if (cache_is_fill(node)) {
            open_fills.push_back(node);
            i++;
            continue;
        }
        if (is_async_op(node, "ggml_internal_host_call")) {
            open_calls.push_back(node);
            i++;
            continue;
        }

        const bool joins_fill = !open_fills.empty() && reads_any(node, open_fills);
        const bool joins_call = !open_calls.empty() && reads_any(node, open_calls);
        if (!joins_fill && !joins_call) {
            i++;
            continue;
        }

        // node at index i is the first compute node that joins an open fill or host call.
        // Scan forward past i for an independent pure parallel branch (e.g. MoE shared expert FFN)
        // that merges back into the blocked chain, and hoist its backward slice to just before i.
        constexpr int max_lookahead = 64;
        const int scan_end = std::min(cgraph->n_nodes, i + max_lookahead);

        std::unordered_set<const ggml_tensor *> blocked;
        std::unordered_set<const ggml_tensor *> cand_set;
        std::unordered_set<const ggml_tensor *> mutated_bases;
        std::vector<int> cand_indices;
        const ggml_tensor * merge_node = nullptr;

        auto mark_mutated = [&](const ggml_tensor * t) {
            if (const ggml_tensor * b = base_tensor(t)) {
                mutated_bases.insert(b);
            }
        };

        blocked.insert(node);
        if (is_mutating_op(node)) {
            mark_mutated(node);
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                mark_mutated(node->src[j]);
            }
        }

        for (int k = i + 1; k < scan_end; ++k) {
            ggml_tensor * cand = cgraph->nodes[k];
            if (is_async_op(cand, "ggml_internal_cache_assign") ||
                is_async_op(cand, "ggml_internal_cache_assign_book") ||
                cache_is_fill(cand) ||
                is_async_op(cand, "ggml_internal_cache_book") ||
                is_async_op(cand, "ggml_internal_host_call")) {
                break;
            }

            if (is_mutating_op(cand)) {
                blocked.insert(cand);
                mark_mutated(cand);
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    mark_mutated(cand->src[j]);
                }
                continue;
            }

            bool can_hoist = (cand->flags & GGML_TENSOR_FLAG_OUTPUT) == 0;
            if (can_hoist &&
                ((!open_fills.empty() && reads_any(cand, open_fills)) ||
                 (!open_calls.empty() && reads_any(cand, open_calls)))) {
                can_hoist = false;
            }
            if (can_hoist && cand->view_src != nullptr) {
                if (blocked.count(cand->view_src) || mutated_bases.count(base_tensor(cand->view_src))) {
                    can_hoist = false;
                }
            }
            for (int j = 0; j < GGML_MAX_SRC && can_hoist; ++j) {
                const ggml_tensor * s = cand->src[j];
                if (s == nullptr) {
                    continue;
                }
                if (blocked.count(s) || mutated_bases.count(base_tensor(s))) {
                    can_hoist = false;
                }
            }

            if (can_hoist) {
                cand_indices.push_back(k);
                cand_set.insert(cand);
            } else {
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cand->src[j] != nullptr && cand_set.count(cand->src[j])) {
                        merge_node = cand;
                        break;
                    }
                }
                if (merge_node != nullptr) {
                    break;
                }
                blocked.insert(cand);
            }
        }

        if (merge_node != nullptr && !cand_indices.empty()) {
            // Keep only the backward slice of cand_set that feeds merge_node.
            std::unordered_set<const ggml_tensor *> needed;
            std::vector<const ggml_tensor *> stack;
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (merge_node->src[j] != nullptr && cand_set.count(merge_node->src[j])) {
                    if (needed.insert(merge_node->src[j]).second) {
                        stack.push_back(merge_node->src[j]);
                    }
                }
            }
            while (!stack.empty()) {
                const ggml_tensor * cur = stack.back();
                stack.pop_back();
                if (cur->view_src != nullptr && cand_set.count(cur->view_src) && needed.insert(cur->view_src).second) {
                    stack.push_back(cur->view_src);
                }
                for (int j = 0; j < GGML_MAX_SRC; ++j) {
                    if (cur->src[j] != nullptr && cand_set.count(cur->src[j]) && needed.insert(cur->src[j]).second) {
                        stack.push_back(cur->src[j]);
                    }
                }
            }

            std::vector<int> hoist_indices;
            bool has_compute = false;
            for (int idx : cand_indices) {
                const ggml_tensor * t = cgraph->nodes[idx];
                if (needed.count(t)) {
                    hoist_indices.push_back(idx);
                    if (!ggml_cuda_is_view_or_noop(t)) {
                        has_compute = true;
                    }
                }
            }

            if (has_compute && !hoist_indices.empty()) {
                const int end = hoist_indices.back() + 1;
                std::vector<ggml_tensor *> reordered;
                reordered.reserve(end - i);
                size_t hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        reordered.push_back(cgraph->nodes[idx]);
                        hi++;
                    }
                }
                hi = 0;
                for (int idx = i; idx < end; ++idx) {
                    if (hi < hoist_indices.size() && hoist_indices[hi] == idx) {
                        hi++;
                    } else {
                        reordered.push_back(cgraph->nodes[idx]);
                    }
                }
                std::copy(reordered.begin(), reordered.end(), cgraph->nodes + i);
                i += (int) hoist_indices.size();
            }
        }

        if (joins_fill) {
            open_fills.clear();
        }
        if (joins_call) {
            open_calls.clear();
        }
        i++;
    }
#else
    GGML_UNUSED(cgraph);
#endif
}

// see ggml_compute_forward_top_k_rows: top_k, score, blocks, extra -> cell lists (I32) or their masks (F16, F32)
static bool ggml_cuda_internal_top_k_rows_supported(int device, const ggml_tensor * op) {
    GGML_UNUSED(device);
    return op->src[0] != nullptr && op->src[0]->type == GGML_TYPE_I32 &&
        (op->type == GGML_TYPE_I32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
}

struct ggml_cuda_internal_op {
    const char * id;
    bool (*supported)(int device, const ggml_tensor * op);
    void (*forward)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
};

static const ggml_cuda_internal_op ggml_cuda_internal_ops[] = {
    { "ggml_internal_saxpy",             ggml_cuda_internal_saxpy_supported,        ggml_cuda_internal_saxpy        },
    { "ggml_internal_top_k_rows",        ggml_cuda_internal_top_k_rows_supported,   ggml_cuda_op_top_k_rows         },
#ifdef GGML_CUDA_INTERNAL_CACHE_OPS
    { "ggml_internal_cache_assign",      ggml_cuda_internal_cache_assign_supported, ggml_cuda_internal_cache_assign      },
    { "ggml_internal_cache_assign_book", ggml_cuda_internal_cache_assign_supported, ggml_cuda_internal_cache_assign_book },
    { "ggml_internal_cache_book",        ggml_cuda_internal_cache_book_supported,   ggml_cuda_internal_cache_book        },
    { "ggml_internal_cache_fill",        ggml_cuda_internal_cache_fill_supported,   ggml_cuda_internal_cache_fill        },
    { "ggml_internal_host_call",         ggml_cuda_internal_host_call_supported,    ggml_cuda_internal_host_call         },
    { "ggml_internal_host_add",          ggml_cuda_internal_host_add_supported,     ggml_cuda_internal_host_add          },
#endif
};

static const ggml_cuda_internal_op * ggml_cuda_internal_op_find(const ggml_tensor * op) {
    const char * id = ggml_internal_op_id(op);
    if (id == nullptr) {
        return nullptr;
    }
    for (const ggml_cuda_internal_op & iop : ggml_cuda_internal_ops) {
        if (strcmp(iop.id, id) == 0) {
            return &iop;
        }
    }
    return nullptr;
}

bool ggml_cuda_internal_op_supported(int device, const ggml_tensor * op) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(op);
    return iop != nullptr && iop->supported(device, op);
}

bool ggml_cuda_op_internal(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_cuda_internal_op * iop = ggml_cuda_internal_op_find(dst);
    if (iop == nullptr) {
        return false;
    }
    iop->forward(ctx, dst);
    return true;
}
