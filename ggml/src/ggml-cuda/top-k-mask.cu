#include "common-context.cuh"
#include "common-launch.cuh"
#include "common-reduce.cuh"
#include "top-k-mask.cuh"
#include "convert.cuh"

#include <algorithm>
#include <cstdint>

#define CUDA_TOP_K_MASK_BLOCK_SIZE 512

// one block per row: fill the row with -inf, then copy the mask cells of the live picks and the extra cells
template <typename T>
static __global__ void top_k_mask_kernel(
        const T * mask, const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t n_kv, const int64_t ne1, const int64_t ne2,
        const int64_t m1, const int64_t m2, const int64_t m3,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sm1, const int64_t sm2, const int64_t sm3,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3,
        const bool vec) {
    ggml_cuda_pdl_lc();

    const int64_t ir = blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    const T       * mask_row  = mask  + (i1 % m1)*sm1 + (i2 % m2)*sm2 + (i3 % m3)*sm3;
    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    const T ninf = ggml_cuda_cast<T>(-INFINITY);
    if (vec) {
        constexpr int nv = sizeof(int4)/sizeof(T);
        T fill[nv];
#pragma unroll
        for (int j = 0; j < nv; ++j) {
            fill[j] = ninf;
        }
        const int4 fill4 = *(const int4 *) fill;
        for (int64_t i = threadIdx.x; i < n_kv/nv; i += blockDim.x) {
            ((int4 *) dst_row)[i] = fill4;
        }
    } else {
        for (int64_t i = threadIdx.x; i < n_kv; i += blockDim.x) {
            dst_row[i] = ninf;
        }
    }

    __syncthreads();

    // one thread per pick or extra cell; cells kept twice get the same value
    for (int64_t i = threadIdx.x; i < n_top + n_extra; i += blockDim.x) {
        if (i >= n_top) {
            const int32_t c = extra[(i - n_top)*se0 + i1*se1 + i2*se2 + i3*se3];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
            continue;
        }

        const int32_t p = top_k_row[i*sk0];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        if (!blocks) {
            if (p < n_kv) {
                dst_row[p] = mask_row[p];
            }
            continue;
        }
        for (int64_t k = 0; k < n_blk; ++k) {
            const int32_t c = blocks[k*sb0 + p*sb1];
            if (c >= 0 && c < n_kv) {
                dst_row[c] = mask_row[c];
            }
        }
    }
}

template <typename T>
static void top_k_mask_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mask   = dst->src[0];
    const ggml_tensor * top_k  = dst->src[1];
    const ggml_tensor * score  = dst->src[2];
    const ggml_tensor * blocks = dst->src[3];
    const ggml_tensor * extra  = dst->src[4];

    const int64_t n_kv = mask->ne[0];

    GGML_ASSERT(dst->nb[0] == sizeof(T) && mask->nb[0] == sizeof(T));
    GGML_ASSERT(dst->nb[1] % sizeof(T) == 0 && mask->nb[1] % sizeof(T) == 0);

    // 16-byte stores need every dst row aligned
    const bool vec = (n_kv*sizeof(T)) % sizeof(int4) == 0 &&
        dst->nb[1] % sizeof(int4) == 0 && dst->nb[2] % sizeof(int4) == 0 && dst->nb[3] % sizeof(int4) == 0 &&
        (uintptr_t) dst->data % sizeof(int4) == 0;

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const dim3 block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const dim3 grid_dims(ggml_nrows(dst), 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(top_k_mask_kernel<T>, launch_params,
            (const T *) mask->data, (const int32_t *) top_k->data,
            score  ? (const float   *) score->data  : nullptr,
            blocks ? (const int32_t *) blocks->data : nullptr,
            extra  ? (const int32_t *) extra->data  : nullptr,
            (T *) dst->data,
            n_kv, dst->ne[1], dst->ne[2],
            mask->ne[1], mask->ne[2], mask->ne[3],
            top_k->ne[0], n_pick, blocks ? blocks->ne[0] : 1, extra ? extra->ne[0] : 0,
            mask->nb[1]/sizeof(T), mask->nb[2]/sizeof(T), mask->nb[3]/sizeof(T),
            dst->nb[1]/sizeof(T),  dst->nb[2]/sizeof(T),  dst->nb[3]/sizeof(T),
            top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
            score  ? score->nb[0]/sf  : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
            blocks ? blocks->nb[0]/si : 0, blocks ? blocks->nb[1]/si : 0,
            extra  ? extra->nb[0]/si  : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0,
            vec);
}

void ggml_cuda_op_top_k_mask(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F16:
            top_k_mask_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_mask_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}

// Merge the last warp-sized part of a bitonic sequence in registers.
template <int width>
static __device__ __forceinline__ int32_t top_k_rows_merge(int32_t v, int i, int k) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int j = width/2;
    const int32_t other = ggml_cuda_shfl_xor(v, j, warp_size);
    v = ((i & k) != 0) == ((i & j) == 0) ? max(v, other) : min(v, other);
    if constexpr (j > 1) {
        v = top_k_rows_merge<j>(v, i, k);
    }
    return v;
}

template <int k>
static __device__ __forceinline__ int32_t top_k_rows_sort_warp(int32_t v, int i) {
    if constexpr (k > 2) {
        v = top_k_rows_sort_warp<k/2>(v, i);
    }
    return top_k_rows_merge<k>(v, i, k);
}

// n_pad is a power of two at least as large as a physical warp.
static __device__ __forceinline__ void top_k_rows_sort(int32_t * picks, const int32_t * src, int64_t stride, int n_top, int n_pad) {
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int tid = threadIdx.x;
    for (int i = tid; i < n_pad; i += blockDim.x) {
        int32_t v = i < n_top ? src[i*stride] : INT32_MAX;
        picks[i] = top_k_rows_sort_warp<warp_size>(v, i);
    }
    __syncthreads();

    for (int k = 2*warp_size; k <= n_pad; k <<= 1) {
        for (int j = k/2; j >= warp_size; j >>= 1) {
            for (int p = tid; p < n_pad/2; p += blockDim.x) {
                const int i = 2*(p & ~(j - 1)) + (p & (j - 1));
                const int32_t a = picks[i];
                const int32_t b = picks[i + j];
                picks[i]     = (i & k) ? max(a, b) : min(a, b);
                picks[i + j] = (i & k) ? min(a, b) : max(a, b);
            }
            __syncthreads();
        }
        for (int i = tid; i < n_pad; i += blockDim.x) {
            picks[i] = top_k_rows_merge<warp_size>(picks[i], i, k);
        }
        __syncthreads();
    }
}

static constexpr int top_k_rows_small_max = 192;

template <typename T, bool small>
static __global__ void top_k_rows_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst,
        const int64_t ir_offset, const int n_pad,
        const int64_t n_res, const int64_t ne1, const int64_t ne2, const int32_t n_kv,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    const int64_t ir = ir_offset + blockIdx.x;
    const int64_t i1 = ir % ne1;
    const int64_t i2 = (ir / ne1) % ne2;
    const int64_t i3 = ir / (ne1*ne2);

    T             * dst_row   = dst   + i1*sd1 + i2*sd2 + i3*sd3;
    const int32_t * top_k_row = top_k + i1*sk1 + i2*sk2 + i3*sk3;

    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    const int lane = threadIdx.x % warp_size;
    const int64_t tid = int64_t(blockIdx.y)*blockDim.x + threadIdx.x;
    const int64_t step = int64_t(gridDim.y)*blockDim.x;

    auto emit = [&](int64_t e, int32_t c) {
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            dst_row[e] = c;
        } else {
            dst_row[e] = ggml_cuda_cast<T>(c >= 0 ? 0.0f : -INFINITY);
        }
    };

    auto live = [&](int32_t p) {
        return p >= 0 && p < n_pick && (!score || score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY);
    };

    auto emit_tail = [&](int64_t e) {
        const int64_t i = e - n_top*n_blk;
        emit(e, i < n_extra ? extra[i*se0 + i1*se1 + i2*se2 + i3*se3] : -1);
    };

    // For short lists a thread per cell costs less than a warp per pick.
    if constexpr (small) {
        __shared__ int32_t short_picks[top_k_rows_small_max];
        if (threadIdx.x < n_top) {
            short_picks[threadIdx.x] = top_k_row[threadIdx.x*sk0];
        }
        __syncthreads();

        if (tid < n_top*n_blk) {
            const int k = (int) (tid / n_blk);
            const int32_t p = short_picks[k];
            int rank = 0;
            for (int j = 0; j < (int) n_top; ++j) {
                rank += short_picks[j] < p || (short_picks[j] == p && j < k);
            }
            const int64_t i = tid % n_blk;
            emit(rank*n_blk + i, live(p) ? (blocks ? blocks[i*sb0 + p*sb1] : p) : -1);
        } else if (tid < n_res) {
            emit_tail(tid);
        }
        return;
    }

    // Keep duplicate and invalid picks in signed sort order. The list order fixes the order of attention sums.
    if (n_pad) {
        extern __shared__ int32_t picks[];
        top_k_rows_sort(picks, top_k_row, sk0, (int) n_top, n_pad);
        for (int64_t k = tid; k < n_top; k += blockDim.x) {
            const int32_t p = picks[k];
            const bool valid = live(p);
            const int64_t d = k*n_blk;
            if (n_blk == 4 && d + 4 <= n_res) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    emit(d + i, valid ? blocks[i*sb0 + p*sb1] : -1);
                }
            } else {
                for (int64_t i = 0; i < n_blk && d + i < n_res; ++i) {
                    emit(d + i, valid ? (blocks ? blocks[i*sb0 + p*sb1] : p) : -1);
                }
            }
        }
    } else {
        // Spread a short batch over more SMs. Rank each pick once for all its cells.
        for (int64_t k = tid / warp_size; k < n_top; k += step / warp_size) {
            const int32_t p = top_k_row[k*sk0];
            int rank = 0;
            for (int64_t j = lane; j < n_top; j += warp_size) {
                const int32_t pj = top_k_row[j*sk0];
                rank += pj < p || (pj == p && j < k);
            }
            const int64_t d = warp_reduce_sum<warp_size>(rank)*n_blk;
            const bool valid = live(p);
            for (int64_t i = lane; i < n_blk && d + i < n_res; i += warp_size) {
                emit(d + i, valid ? (blocks ? blocks[i*sb0 + p*sb1] : p) : -1);
            }
        }
    }
    for (int64_t e = n_top*n_blk + tid; e < n_res; e += step) {
        emit_tail(e);
    }
}

template <typename T, int n> struct alignas(sizeof(T)*n) top_k_rows_vec { T v[n]; };

template <typename T>
static __device__ __forceinline__ T top_k_rows_pad_val() {
    if constexpr (std::is_same_v<T, int32_t>) {
        return -1;
    } else {
        return ggml_cuda_cast<T>(-INFINITY);
    }
}

// coalesced 16-byte stores for the trailing padding of a row, peeling any unaligned head/tail elements
template <typename T, int block_size>
static __device__ __forceinline__ void top_k_rows_fill_tail(
        T * row_ptr, const int64_t e_begin, const int64_t n_res, const T pad_val) {
    if (e_begin >= n_res) {
        return;
    }
    constexpr int nv = sizeof(int4) / sizeof(T);
    static_assert(block_size >= nv, "block_size must cover at least one int4");

    const int     tid      = threadIdx.x;
    const int64_t count    = n_res - e_begin;
    const int     misalign = (int) (((uintptr_t) (row_ptr + e_begin) / sizeof(T)) & (nv - 1));
    const int     head     = misalign == 0 ? 0 : (int) min(count, (int64_t) (nv - misalign));
    const int64_t n_vec    = (count - head) / nv;
    const int64_t tail_beg = e_begin + head + n_vec*nv;

    if (tid < head) {
        row_ptr[e_begin + tid] = pad_val;
    }
    top_k_rows_vec<T, nv> fill;
#pragma unroll
    for (int j = 0; j < nv; ++j) {
        fill.v[j] = pad_val;
    }
    for (int64_t i = tid; i < n_vec; i += block_size) {
        ((top_k_rows_vec<T, nv> *) (row_ptr + e_begin + head))[i] = fill;
    }
    if (tid < n_res - tail_beg) {
        row_ptr[tail_beg + tid] = pad_val;
    }
}

// one block per group of n_group rows: mark the rows in which each pick is live in a bit-packed bitmap
// (in shared memory when it fits, else global pool memory), then list the marked picks in pick order
// the rows past ne1 that complete the last group have no picks and no extra cells
template <typename T, int block_size, int pack_bits>
static __global__ void top_k_rows_grouped_kernel(
        const int32_t * top_k, const float * score, const int32_t * blocks, const int32_t * extra, T * dst, uint32_t * rows_of_all,
        const int64_t ig_offset, const int64_t n_words, const bool vec4,
        const int64_t n_res, const int64_t ne1, const int64_t n_grp1, const int64_t ne2, const int32_t n_kv, const int n_group,
        const int64_t n_top, const int64_t n_pick, const int64_t n_blk, const int64_t n_extra,
        const int64_t sd1, const int64_t sd2, const int64_t sd3,
        const int64_t sk0, const int64_t sk1, const int64_t sk2, const int64_t sk3,
        const int64_t ss0, const int64_t ss1, const int64_t ss2, const int64_t ss3,
        const int64_t sb0, const int64_t sb1,
        const int64_t se0, const int64_t se1, const int64_t se2, const int64_t se3) {
    ggml_cuda_pdl_lc();

    constexpr int      picks_per_word = 32 / pack_bits;
    [[maybe_unused]] constexpr uint32_t slot_mask = UINT32_MAX >> (32 - pack_bits);
    constexpr int      warp_size      = ggml_cuda_get_physical_warp_size();
    constexpr int      n_warps        = block_size / warp_size;
    static_assert(pack_bits == 1 || pack_bits == 8 || pack_bits == 16 || pack_bits == 32, "invalid pack_bits");
    static_assert(block_size % warp_size == 0, "block_size must be a multiple of warp_size");
    static_assert((pack_bits == 1) == std::is_same_v<T, int32_t>, "only lists use one bit per pick");

    extern __shared__ uint32_t s_rows_of[];
    __shared__ int warp_totals[2][n_warps];

    const int64_t ig = ig_offset + blockIdx.x;
    const int64_t g  = ig % n_grp1;
    const int64_t i2 = (ig / n_grp1) % ne2;
    const int64_t i3 = ig / (n_grp1*ne2);

    uint32_t * rows_of = rows_of_all ? (rows_of_all + int64_t(blockIdx.x)*n_words) : s_rows_of;

    T * out = dst + (std::is_same_v<T, int32_t> ? g : g*n_group)*sd1 + i2*sd2 + i3*sd3;
    const T pad = top_k_rows_pad_val<T>();

    // The list stores the cell once, the mask stores each row's visibility of it.
    auto emit = [&](int64_t e, int32_t c, uint32_t rows) {
        if (e >= n_res) {
            return;
        }
        c = c >= 0 && c < n_kv ? c : -1;
        if constexpr (std::is_same_v<T, int32_t>) {
            out[e] = c;
        } else {
            for (int j = 0; j < n_group; ++j) {
                out[j*sd1 + e] = ggml_cuda_cast<T>(c >= 0 && ((rows >> j) & 1u) ? 0.0f : -INFINITY);
            }
        }
    };

    auto emit_pick = [&](int64_t e, int64_t p, uint32_t rows) {
        if (vec4 && e + 4 <= n_res) {
            const auto cells = *(const top_k_rows_vec<int32_t, 4> *) (blocks + p*sb1);
            top_k_rows_vec<T, 4> keep;
            [[maybe_unused]] top_k_rows_vec<T, 4> skip;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int32_t c = cells.v[i];
                const bool valid = c >= 0 && c < n_kv;
                if constexpr (std::is_same_v<T, int32_t>) {
                    keep.v[i] = valid ? c : -1;
                } else {
                    keep.v[i] = valid ? ggml_cuda_cast<T>(0.0f) : pad;
                    skip.v[i] = pad;
                }
            }
            if constexpr (std::is_same_v<T, int32_t>) {
                *(top_k_rows_vec<T, 4> *) (out + e) = keep;
            } else {
                for (int j = 0; j < n_group; ++j) {
                    *(top_k_rows_vec<T, 4> *) (out + j*sd1 + e) = ((rows >> j) & 1u) ? keep : skip;
                }
            }
        } else {
            for (int64_t i = 0; i < n_blk; ++i) {
                emit(e + i, blocks ? blocks[i*sb0 + p*sb1] : (int32_t) p, rows);
            }
        }
    };


    ggml_cuda_pdl_sync();

    for (int64_t w = threadIdx.x; w < n_words; w += block_size) {
        rows_of[w] = 0u;
    }
    __syncthreads();

    for (int64_t k = threadIdx.x; k < n_group*n_top; k += block_size) {
        const int     j  = (int) (k / n_top);
        const int64_t i1 = g*n_group + j;
        if (i1 >= ne1) {
            break;
        }
        const int32_t p = top_k[(k % n_top)*sk0 + i1*sk1 + i2*sk2 + i3*sk3];
        if (p < 0 || p >= n_pick) {
            continue;
        }
        if (score && !(score[p*ss0 + i1*ss1 + i2*ss2 + i3*ss3] > -INFINITY)) {
            continue;
        }
        const int shift = (p % picks_per_word)*pack_bits;
        atomicOr(rows_of + p / picks_per_word, (pack_bits == 1 ? 1u : (1u << j)) << shift);
    }
    __syncthreads();

    // compact the marked picks: double-buffered warp totals need one barrier per chunk of block_size words
    const int lane = threadIdx.x % warp_size;
    const int warp = threadIdx.x / warp_size;

    int64_t n_listed = 0;
    int     iter     = 0;
    for (int64_t w0 = 0; w0 < n_words; w0 += block_size, ++iter) {
        const int      buf   = iter & 1;
        const int64_t  w_idx = w0 + threadIdx.x;
        const uint32_t word  = w_idx < n_words ? rows_of[w_idx] : 0u;

        int cnt = 0;
        if constexpr (pack_bits == 1) {
            cnt = __popc(word);
        } else {
#pragma unroll
            for (int s = 0; s < picks_per_word; ++s) {
                cnt += ((word >> (s * pack_bits)) & slot_mask) != 0u;
            }
        }

        const int w_incl = ggml_cuda_any(cnt != 0) ? warp_prefix_inclusive_sum<int, warp_size>(cnt) : 0;
        if (lane == warp_size - 1) {
            warp_totals[buf][warp] = w_incl;
        }
        __syncthreads();

        int before = 0;
        int total  = 0;
#pragma unroll
        for (int w = 0; w < n_warps; ++w) {
            const int wc = warp_totals[buf][w];
            if (w < warp) {
                before += wc;
            }
            total += wc;
        }

        if (total == 0) {
            continue;
        }

        int64_t pick_ord = n_listed + before + (w_incl - cnt);
        if constexpr (pack_bits == 1) {
            for (uint32_t bits = word; bits; bits &= bits - 1) {
                emit_pick(pick_ord*n_blk, w_idx*32 + __ffs(bits) - 1, 1u);
                ++pick_ord;
            }
        } else if (cnt > 0) {
#pragma unroll
            for (int s = 0; s < picks_per_word; ++s) {
                const uint32_t rows = (word >> (s * pack_bits)) & slot_mask;
                if (rows != 0u) {
                    emit_pick(pick_ord*n_blk, w_idx*picks_per_word + s, rows);
                    ++pick_ord;
                }
            }
        }
        n_listed += total;
    }

    // each row's own extra cells, then coalesced 16-byte padding stores per row
    const int64_t e_extra = n_listed*n_blk;
    for (int64_t k = threadIdx.x; k < n_group*n_extra; k += block_size) {
        const int     j  = (int) (k / n_extra);
        const int64_t i1 = g*n_group + j;
        emit(e_extra + k, i1 < ne1 ? extra[(k % n_extra)*se0 + i1*se1 + i2*se2 + i3*se3] : -1, 1u << j);
    }

    const int64_t e_pad = e_extra + n_group*n_extra;
    const int     n_out = std::is_same_v<T, int32_t> ? 1 : n_group;
    for (int j = 0; j < n_out; ++j) {
        top_k_rows_fill_tail<T, block_size>(out + j*sd1, e_pad, n_res, pad);
    }
}

template <typename T>
static void top_k_rows_grouped_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    const int32_t n_kv     = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int     n_group  = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1);
    const int64_t n_res    = dst->ne[0];
    const int64_t n_blk    = blocks ? blocks->ne[0] : 1;
    const int64_t n_pick   = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    GGML_ASSERT(n_group > 1 && n_group <= 32);
    const int64_t n_grp1   = (top_k->ne[1] + n_group - 1)/n_group;
    const int64_t n_groups = n_grp1*top_k->ne[2]*top_k->ne[3];

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    if (n_groups == 0 || n_res == 0) {
        return;
    }

    // A list only needs the union of picks. Masks also need the membership of each row.
    const int     pack_bits      = std::is_same_v<T, int32_t> ? 1 : n_group <= 8 ? 8 : n_group <= 16 ? 16 : 32;
    const int     picks_per_word = 32 / pack_bits;
    const int64_t n_words        = (n_pick + picks_per_word - 1) / picks_per_word;
    const size_t  smem_rows      = (size_t) n_words * sizeof(uint32_t);
    const auto & device          = ggml_cuda_info().devices[ctx.device];
    const size_t  smem_totals    = 2*(CUDA_TOP_K_MASK_BLOCK_SIZE / device.warp_size)*sizeof(int);
    const bool    use_smem       = smem_rows + smem_totals <= device.smpb;

    constexpr int64_t max_groups = (int64_t) UINT32_MAX / CUDA_TOP_K_MASK_BLOCK_SIZE;
    ggml_cuda_pool_alloc<uint32_t> rows_of(ctx.pool());
    uint32_t * rows_ptr = use_smem ? nullptr : rows_of.alloc((size_t) std::min(n_groups, max_groups) * (size_t) n_words);

    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);

    const int64_t sb0 = blocks ? blocks->nb[0]/si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1]/si : 0;

    constexpr size_t vec4_bytes = 4 * sizeof(T);
    const bool blocks_vec4 = blocks != nullptr && n_blk == 4 && sb0 == 1 && (sb1 & 3) == 0 &&
        ((uintptr_t) blocks->data & (sizeof(int4) - 1)) == 0;
    const bool dst_vec4 = n_blk == 4 &&
        ((uintptr_t) dst->data & (vec4_bytes - 1)) == 0 &&
        (dst->nb[1] & (vec4_bytes - 1)) == 0 &&
        (dst->nb[2] & (vec4_bytes - 1)) == 0 &&
        (dst->nb[3] & (vec4_bytes - 1)) == 0;

    const dim3   block_dims(CUDA_TOP_K_MASK_BLOCK_SIZE, 1, 1);
    const size_t smem = use_smem ? smem_rows : 0;

    for (int64_t ig_offset = 0; ig_offset < n_groups; ig_offset += max_groups) {
        const int64_t iter_groups = std::min(max_groups, n_groups - ig_offset);
        const dim3 grid_dims((uint32_t) iter_groups, 1, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, smem, ctx.stream());

        auto launch = [&](auto kernel) {
            ggml_cuda_kernel_launch(kernel, launch_params,
                    (const int32_t *) top_k->data,
                    score  ? (const float   *) score->data  : nullptr,
                    blocks ? (const int32_t *) blocks->data : nullptr,
                    extra  ? (const int32_t *) extra->data  : nullptr,
                    (T *) dst->data, rows_ptr,
                    ig_offset, n_words, blocks_vec4 && dst_vec4,
                    n_res, top_k->ne[1], n_grp1, top_k->ne[2], n_kv, n_group,
                    top_k->ne[0], n_pick, n_blk, extra ? extra->ne[0] : 0,
                    dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                    top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                    score  ? score->nb[0]/sf : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                    sb0, sb1,
                    extra  ? extra->nb[0]/si : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
        };

        if constexpr (std::is_same_v<T, int32_t>) {
            launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE, 1>);
        } else if (pack_bits == 8) {
            launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE, 8>);
        } else if (pack_bits == 16) {
            launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE, 16>);
        } else {
            launch(top_k_rows_grouped_kernel<T, CUDA_TOP_K_MASK_BLOCK_SIZE, 32>);
        }
    }
}

template <typename T>
static void top_k_rows_cuda(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * top_k  = dst->src[0];
    const ggml_tensor * score  = dst->src[1];
    const ggml_tensor * blocks = dst->src[2];
    const ggml_tensor * extra  = dst->src[3];

    if (ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 1) > 1) {
        top_k_rows_grouped_cuda<T>(ctx, dst);
        return;
    }

    const int32_t n_kv   = ggml_get_op_params_i32(dst, GGML_INTERNAL_OP_PARAMS + 0);
    const int64_t n_res  = dst->ne[0];
    const int64_t n_rows = ggml_nrows(dst);
    const int64_t n_top  = top_k->ne[0];
    const int64_t n_blk  = blocks ? blocks->ne[0] : 1;

    GGML_ASSERT(dst->nb[0] == sizeof(T));
    if (n_rows == 0 || n_res == 0) {
        return;
    }

    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const size_t si = sizeof(int32_t);
    const size_t sf = sizeof(float);
    const int64_t sb0 = blocks ? blocks->nb[0]/si : 0;
    const int64_t sb1 = blocks ? blocks->nb[1]/si : 0;
    GGML_ASSERT(n_top <= INT32_MAX);

    const auto & device = ggml_cuda_info().devices[ctx.device];
    constexpr int block_size = 256;
    constexpr int64_t max_rows = UINT32_MAX / block_size;
    const int warps = block_size / device.warp_size;
    const int64_t cell_blocks = 1 + (n_res - 1)/block_size;
    // The per-cell path scatters by rank, so all pick slots must fit.
    const bool few_rows = n_rows <= 4;
    const bool small = n_top <= (few_rows ? 64 : top_k_rows_small_max) && n_top*n_blk <= n_res && cell_blocks <= 65535;
    int n_pad = 0;
    // A few rows benefit from using multiple blocks. Cap the per-row sort at 16 KiB.
    if (!small && !few_rows && n_top <= 4096) {
        n_pad = device.warp_size;
        while (n_pad < n_top) {
            n_pad *= 2;
        }
        if (n_pad*sizeof(int32_t) > device.smpb) {
            n_pad = 0;
        }
    }
    const int64_t rank_blocks = std::clamp<int64_t>((n_top + warps - 1)/warps, 1, 65535);
    const int64_t n_blocks = small ? cell_blocks : (n_pad ? 1 : rank_blocks);
    const auto kernel = small ? top_k_rows_kernel<T, true> : top_k_rows_kernel<T, false>;
    const dim3 block_dims(block_size, 1, 1);
    for (int64_t ir_offset = 0; ir_offset < n_rows; ir_offset += max_rows) {
        const int64_t iter_rows = std::min(max_rows, n_rows - ir_offset);
        const dim3 grid_dims((uint32_t) iter_rows, (uint32_t) n_blocks, 1);
        const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, n_pad*sizeof(int32_t), ctx.stream());

        ggml_cuda_kernel_launch(kernel, launch_params,
                (const int32_t *) top_k->data,
                score  ? (const float   *) score->data  : nullptr,
                blocks ? (const int32_t *) blocks->data : nullptr,
                extra  ? (const int32_t *) extra->data  : nullptr,
                (T *) dst->data,
                ir_offset, n_pad,
                n_res, dst->ne[1], dst->ne[2], n_kv,
                n_top, n_pick, n_blk, extra ? extra->ne[0] : 0,
                dst->nb[1]/sizeof(T), dst->nb[2]/sizeof(T), dst->nb[3]/sizeof(T),
                top_k->nb[0]/si, top_k->nb[1]/si, top_k->nb[2]/si, top_k->nb[3]/si,
                score  ? score->nb[0]/sf : 0, score ? score->nb[1]/sf : 0, score ? score->nb[2]/sf : 0, score ? score->nb[3]/sf : 0,
                sb0, sb1,
                extra  ? extra->nb[0]/si : 0, extra ? extra->nb[1]/si : 0, extra ? extra->nb[2]/si : 0, extra ? extra->nb[3]/si : 0);
    }
}

void ggml_cuda_op_top_k_rows(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_I32:
            top_k_rows_cuda<int32_t>(ctx, dst);
            break;
        case GGML_TYPE_F16:
            top_k_rows_cuda<half>(ctx, dst);
            break;
        case GGML_TYPE_F32:
            top_k_rows_cuda<float>(ctx, dst);
            break;
        default:
            GGML_ABORT("unsupported type");
    }
}
