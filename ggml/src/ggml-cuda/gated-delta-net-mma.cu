#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-reduce.cuh"
#include "common-math.cuh"
#include "gated-delta-net-mma.cuh"
#include "mma.cuh"

#include <climits>
#include <cstring>
#include <mutex>

namespace ggml_cuda_gated_delta_net_mma {
constexpr int D = 128;
using bf16      = nv_bfloat16;

template <int R, int C> struct matrix {
#ifdef GGML_USE_HIP
    static constexpr int alloc = C + 4;
#else
    static constexpr int alloc = C;
#endif // GGML_USE_HIP
    bf16 hi[R * alloc], lo[R * alloc];

    static __device__ __forceinline__ int index(int r, int c) {
#ifdef GGML_USE_HIP
        return r * alloc + c;
#else
        return 2 * ggml_cuda_mma::swizzle<C / 2, nv_bfloat162>(r * (C / 2) + c / 2, r) + c % 2;
#endif // GGML_USE_HIP
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
#ifdef GGML_USE_MUSA
        store(r, c, x.x);
        store(r, c + 1, x.y);
#else
        const int    i                            = index(r, c);
        const auto   h                            = __float22bfloat162_rn(x);
        const float2 rounded                      = __bfloat1622float2(h);
        *reinterpret_cast<nv_bfloat162 *>(hi + i) = h;
        *reinterpret_cast<nv_bfloat162 *>(lo + i) =
            __float22bfloat162_rn(make_float2(x.x - rounded.x, x.y - rounded.y));
#endif // GGML_USE_MUSA
    }

    __device__ __forceinline__ void store(int r, int c, float x) {
        const int  i = index(r, c);
        const bf16 h = __float2bfloat16(x);
        hi[i]        = h;
        lo[i]        = __float2bfloat16(x - __bfloat162float(h));
    }
};

template <int C, int V> struct alignas(128) shared {
    matrix<C, D> q, k;
    matrix<C, C> p, inverse;
    matrix<C, V> delta;

    union {
        matrix<D, V> state;
        matrix<C, V> solved;
    } scratch;

    float lower[C * C], prefix[C], beta[C];

    static __device__ __forceinline__ int lower_index(int r, int c) { return r * C + c; }
};

#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
using namespace ggml_cuda_mma;
#ifdef GGML_USE_HIP
using acc    = tile<16, 16, float, DATA_LAYOUT_J_MAJOR>;
using a_tile = tile<16, 8, nv_bfloat162, get_input_data_layout()>;
using b_tile = a_tile;
#else
using acc    = tile<16, 8, float>;
using a_tile = tile<16, 8, nv_bfloat162>;
using b_tile = tile<8, 8, nv_bfloat162>;
#endif // GGML_USE_HIP

template <class tile_t, bool TRANS, int R, int C>
__device__ __forceinline__ tile_t load(const matrix<R, C> & m, int row, int col, bool low) {
    tile_t       t;
    const bf16 * data = low ? m.lo : m.hi;
#ifdef GGML_USE_HIP
#ifdef AMD_MFMA_AVAILABLE
    if constexpr (!TRANS) {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            t.x[i] = *reinterpret_cast<const nv_bfloat162 *>(data + m.index(r, c));
        }
    } else {
#pragma unroll
        for (int i = 0; i < tile_t::ne; ++i) {
            const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
            const bf16 x = data[m.index(c, r)];
            const bf16 y = data[m.index(c + 1, r)];
            t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
        }
    }
#else
#pragma unroll
    for (int i = 0; i < tile_t::ne; ++i) {
        const int  r = row + tile_t::get_i(i), c = col + 2 * tile_t::get_j(i);
        const bf16 x = data[TRANS ? m.index(c, r) : m.index(r, c)];
        const bf16 y = data[TRANS ? m.index(c + 1, r) : m.index(r, c + 1)];
        t.x[i]       = __float22bfloat162_rn(make_float2(__bfloat162float(x), __bfloat162float(y)));
    }
#endif // AMD_MFMA_AVAILABLE
#else
    const auto * packed = reinterpret_cast<const nv_bfloat162 *>(data);
    if constexpr (TRANS) {
        load_ldmatrix_trans_swizzled<C / 2>(t, packed, col * (C / 2) + row / 2);
    } else {
        load_ldmatrix_swizzled<C / 2>(t, packed, row * (C / 2) + col / 2);
    }
#endif // GGML_USE_HIP
    return t;
}

// B is addressed as B-transpose. Preserve both BF16 first-order residual terms.
template <int K, bool TA = false, bool TB = false, int AR, int AC, int BR, int BC>
__device__ __forceinline__ void product(acc & c, const matrix<AR, AC> & a, const matrix<BR, BC> & b, int row, int col) {
#pragma unroll
    for (int k = 0; k < K; k += 16) {
        const auto ah = load<a_tile, TA>(a, row, k, false);
        const auto al = load<a_tile, TA>(a, row, k, true);
        const auto bh = load<b_tile, TB>(b, col, k, false);
        const auto bl = load<b_tile, TB>(b, col, k, true);
        mma(c, al, bh);
        mma(c, ah, bl);
        mma(c, ah, bh);
    }
}

template <int R, int C> __device__ __forceinline__ void store(matrix<R, C> & m, const acc & x, int r, int c) {
#pragma unroll
#ifdef GGML_USE_HIP
    for (int i = 0; i < acc::ne; ++i) {
        m.store(r + acc::get_i(i), c + acc::get_j(i), x.x[i]);
    }
#else
    for (int i = 0; i < acc::ne; i += 2) {
        m.store2(r + acc::get_i(i), c + acc::get_j(i), make_float2(x.x[i], x.x[i + 1]));
    }
#endif // GGML_USE_HIP
}
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)

// Each block owns V independent value columns and advances by C tokens.
// Keep recurrent state in FP32; pack high/residual BF16 operands inside the block.
template <int C, int V, int BLOCKS = 1>
static __global__ __launch_bounds__(256, BLOCKS) void gdn_single(ggml_cuda_gdn_mma_args a) {
#if defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    static_assert(256 % warp_size == 0, "block must span a whole number of waves");
    constexpr int warps = 256 / warp_size;
    constexpr int input_rows = warp_size / 32;  // input rows a wave stages per step
#ifdef GGML_USE_HIP
    constexpr int N = 16;
#else
    constexpr int N = 8;
#endif // GGML_USE_HIP
    static_assert(C >= 16 && (C & (C - 1)) == 0 && V % N == 0 && D % V == 0, "invalid GDN tile");
    extern __shared__ __align__(128) unsigned char bytes[];
    auto & s    = *reinterpret_cast<shared<C, V> *>(bytes);
    const int lane = threadIdx.x;
    const int warp = threadIdx.y;
    const int tid = warp * warp_size + lane;
    const int sub = warp_size > 32 ? lane / 32 : 0;
    const int slane = warp_size > 32 ? lane % 32 : lane;
    const int slice = blockIdx.x % (D / V);
    const int h = (blockIdx.x / (D / V)) % a.H;
    const int seq = blockIdx.x / ((D / V) * a.H);
    const int v0 = slice * V;
    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = seq * a.sv3 + h * a.sv1 + v0;
    const int64_t goff = seq * a.sb3 + h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;
    constexpr int state_tiles = (D / 16) * (V / N);
    constexpr int PER_WARP = state_tiles / warps;
    static_assert(state_tiles % warps == 0, "state must divide across warps");
    acc state[PER_WARP];
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int tile_index = warp + j * warps, r = (tile_index / (V / N)) * 16, c = (tile_index % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            state[j].x[i] = a.state[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)];
        }
    }
    auto read_qk = [&](int64_t t, float4 & q, float4 & k) {
        q = k = make_float4(0, 0, 0, 0);
        if (t < a.n_tokens) {
            const int64_t off = qoff + t * a.sq2 + 4 * slane;
            if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                q = *reinterpret_cast<const float4 *>(a.q + off);
                k = *reinterpret_cast<const float4 *>(a.k + off);
            } else {
                q = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                k = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
            }
        }
    };
    // Carry the first eight input rows across chunks to hide global-load latency.
    constexpr int  QK_ROWS  = warps * input_rows;
    constexpr bool PREFETCH = C == 16 && V == 32;
    float4 next_q;
    float4 next_k;
    if constexpr (PREFETCH) {
        read_qk(warp * input_rows + sub, next_q, next_k);
    }
    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = min((int64_t) C, a.n_tokens - t0);
#pragma unroll
        for (int j = 0; j < C / QK_ROWS; ++j) {
            const int t = warp * input_rows + sub + QK_ROWS * j;
            const int d = 4 * slane;
            float4 q;
            float4 k;
            if (PREFETCH && j == 0) {
                q = next_q;
                k = next_k;
            } else {
                read_qk(t0 + t, q, k);
            }
            s.q.store2(t, d, make_float2(q.x * a.scale, q.y * a.scale));
            s.q.store2(t, d + 2, make_float2(q.z * a.scale, q.w * a.scale));
            s.k.store2(t, d, make_float2(k.x, k.y));
            s.k.store2(t, d + 2, make_float2(k.z, k.w));
        }
        // Load gates in parallel before the FP32 prefix scan.
        if (warp == 0) {
            float carry = 0.f;
            for (int base = 0; base < C; base += warp_size) {
                const int   t    = base + lane;
                float       g    = t < valid ? a.g[goff + (t0 + t) * a.sb2] : 0.f;
                const float beta = t < valid ? a.beta[goff + (t0 + t) * a.sb2] : 0.f;
#pragma unroll
                for (int offset = 1; offset < warp_size; offset *= 2) {
                    const float previous = ggml_cuda_shfl_up(g, offset, warp_size);
                    if (lane >= offset) {
                        g += previous;
                    }
                }
                g += carry;
                if (t < C) {
                    s.prefix[t] = g;
                    s.beta[t]   = beta;
                }
                carry = ggml_cuda_shfl(g, warp_size - 1, warp_size);
            }
        }
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            store(s.scratch.state, state[j], (ti / (V / N)) * 16, (ti % (V / N)) * N);
        }
        __syncthreads();
        if constexpr (PREFETCH) {
            if (t0 + C < a.n_tokens) {
                read_qk(t0 + C + warp * input_rows + sub, next_q, next_k);
            }
        }
        // V32 overlaps Gram work with one output tile per projection warp.
        constexpr bool SPLIT_PROJECTION = C == 16 && V == 32;
        acc            base_output[((C / 16) * (V / N) + warps - 1) / warps];
        // delta = beta * (v - decay * K S), base output = decay * Q S
        auto           project = [&]() {
            if constexpr (V == 32) {
                if (warp < 4) {
                    return;
                }
            }
            for (int ti = (V == 32 ? warp - 4 : warp); ti < (C / 16) * (V / N); ti += (V == 32 ? 4 : warps)) {
                const int r = (ti / (V / N)) * 16;
                const int c = (ti % (V / N)) * N;
                acc qs;
                acc ks;
                product<D, false, true>(qs, s.q, s.scratch.state, r, c);
                product<D, false, true>(ks, s.k, s.scratch.state, r, c);
#pragma unroll
                for (int i = 0; i < acc::ne; ++i) {
                    const int t = r + acc::get_i(i);
                    const int v = c + acc::get_j(i);
                    const float decay = expf(s.prefix[t]);
                    const float vv    = t < valid ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.f;
                    s.delta.store(t, v, s.beta[t] * (vv - decay * ks.x[i]));
                    base_output[ti / warps].x[i] = decay * qs.x[i];
                }
            }
        };
        // A = beta * strict_tril(K K^T * decay), P = tril(Q K^T * decay)
        for (int ti = warp; ti < 2 * (C / 16) * (C / N) && (V != 32 || warp < 4); ti += (V == 32 ? 4 : warps)) {
            const bool gram = ti < (C / 16) * (C / N);
            const int  t = ti % ((C / 16) * (C / N)), r = (t / (C / N)) * 16, c = (t % (C / N)) * N;
            acc        x;
            if (gram) {
                product<D>(x, s.k, s.k, r, c);
            } else {
                product<D>(x, s.q, s.k, r, c);
            }
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int   rr = r + acc::get_i(i), cc = c + acc::get_j(i);
                const float v = rr < valid && cc <= rr ? x.x[i] * expf(s.prefix[rr] - s.prefix[cc]) : 0.f;
                if (gram) {
                    if (cc < rr) {
                        s.lower[s.lower_index(rr, cc)] = v * s.beta[rr];
                    }
                } else {
                    s.p.store(rr, cc, v);
                }
            }
        }
        if constexpr (V == 32) {
            project();
        }
        __syncthreads();
        // inverse = (I + A)^-1 by forward substitution
        for (int row = warp; row < C; row += warps) {
            float x[(C + warp_size - 1) / warp_size];
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                const int col = lane + warp_size * j;
                x[j] = col == row ? 1.f : (col < row ? -s.lower[s.lower_index(row, col)] : 0.f);
            }
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = ggml_cuda_shfl(x[pivot / warp_size], pivot % warp_size, warp_size);
#pragma unroll
                for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                    const int col = lane + warp_size * j;
                    if (col < pivot) {
                        x[j] -= xp * s.lower[s.lower_index(pivot, col)];
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < (C + warp_size - 1) / warp_size; ++j) {
                if (lane + warp_size * j < C) {
                    s.inverse.store(row, lane + warp_size * j, x[j]);
                }
            }
        }
        if constexpr (V != 32) {
            project();
        }
        __syncthreads();
        // solved = inverse * delta
        for (int ti = warp; ti < (C / 16) * (V / N); ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.inverse, s.delta, r, c);
            store(s.scratch.solved, x, r, c);
        }
        __syncthreads();
        // out = base output + P * solved
        for (int ti = (SPLIT_PROJECTION ? warp - 4 : warp); ti < (C / 16) * (V / N) && (!SPLIT_PROJECTION || warp >= 4);
             ti += warps) {
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
            acc       x;
            product<C, false, true>(x, s.p, s.scratch.solved, r, c);
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                const int t = r + acc::get_i(i);
                const int v = c + acc::get_j(i);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_output[ti / warps].x[i] + x.x[i];
                }
            }
        }
        // S = decay(chunk) * S + K^T * (solved * decay to chunk end)
        for (int i = tid; i < C * V; i += warps * warp_size) {
            const int t = i / V;
            const int v = i % V;
            const int j = s.scratch.solved.index(t, v);
            const float x = __bfloat162float(s.scratch.solved.hi[j]) + __bfloat162float(s.scratch.solved.lo[j]);
            s.delta.store(t, v, x * expf(s.prefix[valid - 1] - s.prefix[t]));
        }
        __syncthreads();
        const float decay = expf(s.prefix[valid - 1]);
#pragma unroll
        for (int j = 0; j < PER_WARP; ++j) {
            const int ti = warp + j * warps;
            const int r = (ti / (V / N)) * 16;
            const int c = (ti % (V / N)) * N;
#pragma unroll
            for (int i = 0; i < acc::ne; ++i) {
                state[j].x[i] *= decay;
            }
            product<C, true, true>(state[j], s.k, s.delta, r, c);
        }
        __syncthreads();
    }
#pragma unroll
    for (int j = 0; j < PER_WARP; ++j) {
        const int ti = warp + j * warps;
        const int r = (ti / (V / N)) * 16;
        const int c = (ti % (V / N)) * N;
#pragma unroll
        for (int i = 0; i < acc::ne; ++i) {
            a.state_out[soff + (v0 + c + acc::get_j(i)) * D + r + acc::get_i(i)] = state[j].x[i];
        }
    }
#else
    GGML_UNUSED_VARS(a);
    NO_DEVICE_CODE;
#endif // defined(AMPERE_MMA_AVAILABLE) || (defined(AMD_WMMA_AVAILABLE) && defined(RDNA3)) || defined(AMD_MFMA_AVAILABLE)
}

template <int C, int V, int BLOCKS = 1>
static bool init(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES] = {};
    std::call_once(once[device], [device] {
        ggml_cuda_set_device(device);
        if (sizeof(shared<C, V>) > ggml_cuda_info().devices[device].smpbo) {
            return;
        }
        const auto status = cudaFuncSetAttribute((const void *) gdn_single<C, V, BLOCKS>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(shared<C, V>));
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
template <int R, int C>
struct volta_f16_mat {
    static constexpr int STRIDE = C + 4;
    alignas(16) half data[R * STRIDE];

    __device__ __forceinline__ void store(int r, int c, float x) {
        data[r * STRIDE + c] = __float2half_rn(x);
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        *reinterpret_cast<half2 *>(&data[r * STRIDE + c]) = __float22half2_rn(x);
    }

    __device__ __forceinline__ float load_f32(int r, int c) const {
        return __half2float(data[r * STRIDE + c]);
    }
};

template <int R, int C>
struct volta_f16_pair {
    volta_f16_mat<R, C> hi, lo;

    __device__ __forceinline__ void store(int r, int c, float x) {
        const half h = __float2half_rn(x);
        hi.data[r * hi.STRIDE + c] = h;
        lo.data[r * lo.STRIDE + c] = __float2half_rn(x - __half2float(h));
    }

    __device__ __forceinline__ void store2(int r, int c, float2 x) {
        const half2 h = __float22half2_rn(x);
        const float2 hf = __half22float2(h);
        *reinterpret_cast<half2 *>(&hi.data[r * hi.STRIDE + c]) = h;
        *reinterpret_cast<half2 *>(&lo.data[r * lo.STRIDE + c]) = __float22half2_rn(make_float2(x.x - hf.x, x.y - hf.y));
    }

    __device__ __forceinline__ float load_f32(int r, int c) const {
        return __half2float(hi.data[r * hi.STRIDE + c]) + __half2float(lo.data[r * lo.STRIDE + c]);
    }
};

static __device__ __forceinline__ uint32_t volta_pack_h2(half a, half b) {
    uint32_t r;
    half2 h2 = __halves2half2(a, b);
    memcpy(&r, &h2, 4);
    return r;
}

static __device__ __forceinline__ void volta_hmma_m8n8k4_f32(
        float (&d)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == GGML_CUDA_CC_VOLTA
    asm volatile(
        "mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3, %4, %5, %6, %7}, "
        "{%8, %9}, {%10, %11}, "
        "{%0, %1, %2, %3, %4, %5, %6, %7};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]),
          "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
        : "r"(a0), "r"(a1), "r"(b0), "r"(b1)
    );
#else
    GGML_UNUSED_VARS(d, a0, a1, b0, b1);
#endif
}

template <int K, bool TA, bool TB, int AR, int AC, int BR, int BC>
static __device__ __forceinline__ void volta_f16_mma_32x8(
        float (&acc)[8], const volta_f16_mat<AR, AC> & A, const volta_f16_mat<BR, BC> & B,
        const int r0, const int c0, const int lane) {
    const int b_col = ((lane >> 4) << 2) + (lane & 3);
    #pragma unroll 4
    for (int k = 0; k < K; k += 4) {
        uint2 ah, bh;
        if constexpr (!TA) {
            ah = *reinterpret_cast<const uint2 *>(&A.data[(r0 + lane) * A.STRIDE + k]);
        } else {
            const int col = r0 + lane;
            ah.x = volta_pack_h2(A.data[(k + 0) * A.STRIDE + col], A.data[(k + 1) * A.STRIDE + col]);
            ah.y = volta_pack_h2(A.data[(k + 2) * A.STRIDE + col], A.data[(k + 3) * A.STRIDE + col]);
        }
        if constexpr (!TB) {
            bh = *reinterpret_cast<const uint2 *>(&B.data[(c0 + b_col) * B.STRIDE + k]);
        } else {
            const int col = c0 + b_col;
            bh.x = volta_pack_h2(B.data[(k + 0) * B.STRIDE + col], B.data[(k + 1) * B.STRIDE + col]);
            bh.y = volta_pack_h2(B.data[(k + 2) * B.STRIDE + col], B.data[(k + 3) * B.STRIDE + col]);
        }
        volta_hmma_m8n8k4_f32(acc, ah.x, ah.y, bh.x, bh.y);
    }
}

template <int R, int C>
static __device__ __forceinline__ void volta_store_tile_32x8(
        volta_f16_mat<R, C> & M, const float (&acc)[8], int r0, int c0, int lane) {
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        M.store(r0 + (l & 2) + (lane & ~2), c0 + (lane & 2) + (l & 5), acc[l]);
    }
}

template <int R, int C>
static __device__ __forceinline__ void volta_store_pair_tile_32x8(
        volta_f16_pair<R, C> & M, const float (&acc)[8], int r0, int c0, int lane) {
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        M.store(r0 + (l & 2) + (lane & ~2), c0 + (lane & 2) + (l & 5), acc[l]);
    }
}

// 48,128 B static shared memory fits 2 blocks per SM on Volta (96 KB shared carveout).
// Keeping k, delta, and solved in hi+lo FP16 pairs keeps recurrence error below 1e-7 NMSE.
struct alignas(128) gdn_volta_shared {
    static constexpr int C = 32, V = 32;
    volta_f16_mat<C, D>  q;
    volta_f16_pair<C, D> k;
    volta_f16_mat<C, C>  p, inv;
    volta_f16_pair<C, V> delta;
    union { volta_f16_mat<D, V> state; volta_f16_pair<C, V> solved; } scratch;
    float lower[C * C], prefix[C], beta[C];
};

__launch_bounds__(256, 2)
static __global__ void gdn_volta_c32_v32(ggml_cuda_gdn_mma_args a) {
    constexpr int C = 32, V = 32;
    __shared__ gdn_volta_shared s;
    const int lane  = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const int slice = blockIdx.x & 3;
    const int h     = (blockIdx.x >> 2) % a.H;
    const int seq   = (blockIdx.x >> 2) / a.H;
    const int v0    = slice * V;

    const int64_t soff = ((int64_t) seq * a.H + h) * D * D;
    const int64_t qoff = (seq / a.rq3) * a.sq3 + (h % a.H_k) * a.sq1;
    const int64_t voff = (int64_t) seq * a.sv3 + (int64_t) h * a.sv1 + v0;
    const int64_t goff = (int64_t) seq * a.sb3 + (int64_t) h * a.sb1;
    float * out = a.dst + ((int64_t) seq * a.n_tokens * a.H + h) * D + v0;

    float st[2][8];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * 8, r0 = (ti >> 2) * 32, c0 = (ti & 3) * 8;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            st[j][l] = a.state[soff + (size_t) (v0 + c0 + (lane & 2) + (l & 5)) * D + r0 + (l & 2) + (lane & ~2)];
        }
    }

    for (int64_t t0 = 0; t0 < a.n_tokens; t0 += C) {
        const int valid = (int) min((int64_t) C, a.n_tokens - t0);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int t = warp + j * 8, d = lane * 4;
            float4 qv = make_float4(0, 0, 0, 0), kv = make_float4(0, 0, 0, 0);
            if (t < valid) {
                const int64_t off = qoff + (t0 + t) * a.sq2 + d;
                if ((((uintptr_t) (a.q + off) | (uintptr_t) (a.k + off)) & 15) == 0) {
                    qv = *reinterpret_cast<const float4 *>(a.q + off);
                    kv = *reinterpret_cast<const float4 *>(a.k + off);
                } else {
                    qv = make_float4(a.q[off], a.q[off + 1], a.q[off + 2], a.q[off + 3]);
                    kv = make_float4(a.k[off], a.k[off + 1], a.k[off + 2], a.k[off + 3]);
                }
            }
            s.q.store2(t, d, make_float2(qv.x * a.scale, qv.y * a.scale));
            s.q.store2(t, d + 2, make_float2(qv.z * a.scale, qv.w * a.scale));
            s.k.store2(t, d, make_float2(kv.x, kv.y));
            s.k.store2(t, d + 2, make_float2(kv.z, kv.w));
        }
        if (warp == 0) {
            float gv = (lane < valid) ? a.g[goff + (t0 + lane) * a.sb2] : 0.0f;
            const float bv = (lane < valid) ? a.beta[goff + (t0 + lane) * a.sb2] : 0.0f;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const float prev = __shfl_up_sync(0xffffffffu, gv, off);
                if (lane >= off) {
                    gv += prev;
                }
            }
            s.prefix[lane] = gv;
            s.beta[lane]   = bv;
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * 8;
            volta_store_tile_32x8(s.scratch.state, st[j], (ti >> 2) * 32, (ti & 3) * 8, lane);
        }
        __syncthreads();

        float base_out[8];
        if (warp < 4) {
            const int c0 = warp * 8;
            float kk[8] = {0}, qk[8] = {0};
            volta_f16_mma_32x8<D, false, false>(kk, s.k.hi, s.k.hi, 0, c0, lane);
            volta_f16_mma_32x8<D, false, false>(kk, s.k.hi, s.k.lo, 0, c0, lane);
            volta_f16_mma_32x8<D, false, false>(kk, s.k.lo, s.k.hi, 0, c0, lane);
            volta_f16_mma_32x8<D, false, false>(qk, s.q, s.k.hi, 0, c0, lane);
            volta_f16_mma_32x8<D, false, false>(qk, s.q, s.k.lo, 0, c0, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int rr = (l & 2) + (lane & ~2), cc = c0 + (lane & 2) + (l & 5);
                const float dec = (rr < valid && cc <= rr) ? expf(s.prefix[rr] - s.prefix[cc]) : 0.0f;
                if (cc < rr) {
                    s.lower[rr * C + cc] = kk[l] * dec * s.beta[rr];
                }
                s.p.store(rr, cc, qk[l] * dec);
            }
        } else {
            const int c0 = (warp - 4) * 8;
            float qs[8] = {0}, ks[8] = {0};
            volta_f16_mma_32x8<D, false, true>(qs, s.q, s.scratch.state, 0, c0, lane);
            volta_f16_mma_32x8<D, false, true>(ks, s.k.hi, s.scratch.state, 0, c0, lane);
            volta_f16_mma_32x8<D, false, true>(ks, s.k.lo, s.scratch.state, 0, c0, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t = (l & 2) + (lane & ~2), v = c0 + (lane & 2) + (l & 5);
                const float dec = expf(s.prefix[t]);
                const float vv = (t < valid) ? a.v[voff + (t0 + t) * a.sv2 + v] : 0.0f;
                s.delta.store(t, v, s.beta[t] * (vv - dec * ks[l]));
                base_out[l] = dec * qs[l];
            }
        }
        __syncthreads();

        #pragma unroll
        for (int row = warp; row < C; row += 8) {
            float x = (lane == row) ? 1.0f : ((lane < row) ? -s.lower[row * C + lane] : 0.0f);
            for (int pivot = row - 1; pivot > 0; --pivot) {
                const float xp = __shfl_sync(0xffffffffu, x, pivot);
                if (lane < pivot) {
                    x -= xp * s.lower[pivot * C + lane];
                }
            }
            s.inv.store(row, lane, x);
        }
        __syncthreads();

        if (warp < 4) {
            const int c0 = warp * 8;
            float sv[8] = {0};
            volta_f16_mma_32x8<C, false, true>(sv, s.inv, s.delta.hi, 0, c0, lane);
            volta_f16_mma_32x8<C, false, true>(sv, s.inv, s.delta.lo, 0, c0, lane);
            volta_store_pair_tile_32x8(s.scratch.solved, sv, 0, c0, lane);
        }
        __syncthreads();

        if (warp >= 4) {
            const int c0 = (warp - 4) * 8;
            float ps[8] = {0};
            volta_f16_mma_32x8<C, false, true>(ps, s.p, s.scratch.solved.hi, 0, c0, lane);
            volta_f16_mma_32x8<C, false, true>(ps, s.p, s.scratch.solved.lo, 0, c0, lane);
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                const int t = (l & 2) + (lane & ~2), v = c0 + (lane & 2) + (l & 5);
                if (t < valid) {
                    out[(t0 + t) * a.H * D + v] = base_out[l] + ps[l];
                }
            }
        }
        const float p_end = s.prefix[valid - 1];
        #pragma unroll
        for (int i = tid; i < C * V; i += 256) {
            const int t = i >> 5, v = i & 31;
            const float x = (t < valid) ? s.scratch.solved.load_f32(t, v) * expf(p_end - s.prefix[t]) : 0.0f;
            s.delta.store(t, v, x);
        }
        __syncthreads();

        const float chunk_decay = expf(p_end);
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            const int ti = warp + j * 8, r0 = (ti >> 2) * 32, c0 = (ti & 3) * 8;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                st[j][l] *= chunk_decay;
            }
            volta_f16_mma_32x8<C, true, true>(st[j], s.k.hi, s.delta.hi, r0, c0, lane);
            volta_f16_mma_32x8<C, true, true>(st[j], s.k.hi, s.delta.lo, r0, c0, lane);
            volta_f16_mma_32x8<C, true, true>(st[j], s.k.lo, s.delta.hi, r0, c0, lane);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int ti = warp + j * 8, r0 = (ti >> 2) * 32, c0 = (ti & 3) * 8;
        #pragma unroll
        for (int l = 0; l < 8; ++l) {
            a.state_out[soff + (size_t) (v0 + c0 + (lane & 2) + (l & 5)) * D + r0 + (l & 2) + (lane & ~2)] = st[j][l];
        }
    }
}

static bool init_volta(int device) {
    static std::once_flag once[GGML_CUDA_MAX_DEVICES];
    static bool           available[GGML_CUDA_MAX_DEVICES];
    std::call_once(once[device], [device]() {
        ggml_cuda_set_device(device);
        const auto status = cudaFuncSetAttribute(
            (const void *) gdn_volta_c32_v32,
            cudaFuncAttributePreferredSharedMemoryCarveout,
            cudaSharedmemCarveoutMaxShared);
        available[device] = status == cudaSuccess;
        if (status != cudaSuccess) {
            (void) cudaGetLastError();
        }
    });
    return available[device];
}
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

enum class gdn_path {
    ar,
    slice32_one_block,
    slice32_two_blocks,
    slice64,
    whole_head,
    volta_c32_v32
};

static gdn_path select_gdn_mma_path(int device, const ggml_cuda_gdn_mma_args & a) {
    GGML_ASSERT(device >= 0 && device < GGML_CUDA_MAX_DEVICES);
    if (!a.eligible || a.H_k != 16 || (a.H != 16 && a.H != 32 && a.H != 48 && a.H != 64) || a.n_tokens < 64 ||
        a.n_tokens > INT64_MAX - 32 || a.rq3 <= 0 || a.n_seqs <= 0 || a.n_seqs > INT_MAX / (a.H * 4)) {
        return gdn_path::ar;
    }
    const auto & info = ggml_cuda_info().devices[device];
#ifdef GGML_USE_HIP
    if (GGML_CUDA_CC_IS_RDNA3_5(info.cc)) {
        if (a.n_tokens < 2048) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    if (GGML_CUDA_CC_IS_CDNA(info.cc)) {
        if (!amd_mfma_available(info.cc)) {
            return gdn_path::ar;
        }
        const int64_t blocks            = a.H * a.n_seqs * 2;
        const int64_t blocks_nwaves     = (blocks + info.nsm - 1) / info.nsm;
        const int64_t blocks_efficiency = 100 * blocks / (info.nsm * blocks_nwaves);
        if (blocks_nwaves > 1 && blocks_efficiency < 60) {
            return gdn_path::ar;
        }
        return init<16, 64>(device) ? gdn_path::slice64 : gdn_path::ar;
    }
    return gdn_path::ar;
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(info);
    return gdn_path::ar;
#else
    if (info.cc == GGML_CUDA_CC_VOLTA) {
        return init_volta(device) ? gdn_path::volta_c32_v32 : gdn_path::ar;
    }
    // Enable only architectures benchmarked for this schedule. MMA support alone does not imply a speedup.
    if (!ampere_mma_available(info.cc) ||
        (info.cc != GGML_CUDA_CC_AMPERE_GA10X && info.cc != GGML_CUDA_CC_ADA_LOVELACE &&
         info.cc != GGML_CUDA_CC_BLACKWELL && info.cc != GGML_CUDA_CC_GB10)) {
        return gdn_path::ar;
    }
    // Value splitting pays off when whole heads leave at least half the SMs idle.
    if (a.H * a.n_seqs * 2 <= info.nsm) {
        // A grid that already fits in one wave benefits from a larger register budget.
        if (a.H * a.n_seqs * 4 <= info.nsm) {
            return init<16, 32, 1>(device) ? gdn_path::slice32_one_block : gdn_path::ar;
        }
        return init<16, 32, 2>(device) ? gdn_path::slice32_two_blocks : gdn_path::ar;
    }
    return init<16, 128>(device) ? gdn_path::whole_head : gdn_path::ar;
#endif // GGML_USE_HIP
}
}  // namespace
using namespace ggml_cuda_gated_delta_net_mma;

bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args & a) {
    return a.state_out && select_gdn_mma_path(device, a) != gdn_path::ar;
}

bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args & a, cudaStream_t stream) {
    if (!a.state_out) {
        return false;
    }
    const auto path = select_gdn_mma_path(device, a);
    if (path == gdn_path::ar) {
        return false;
    }
#ifdef GGML_USE_HIP
    const int warp_size = ggml_cuda_info().devices[device].warp_size;
    gdn_single<16, 64><<<a.H * a.n_seqs * 2, dim3(warp_size, 256 / warp_size), sizeof(shared<16, 64>), stream>>>(a);
#elif !defined(GGML_USE_MUSA)
    if (path == gdn_path::volta_c32_v32) {
        gdn_volta_c32_v32<<<(unsigned) (a.H * a.n_seqs * 4), dim3(32, 8), 0, stream>>>(a);
    } else if (path == gdn_path::slice32_two_blocks) {
        gdn_single<16, 32, 2><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else if (path == gdn_path::slice32_one_block) {
        gdn_single<16, 32, 1><<<a.H * a.n_seqs * 4, dim3(32, 8), sizeof(shared<16, 32>), stream>>>(a);
    } else {
        gdn_single<16, 128><<<a.H * a.n_seqs, dim3(32, 8), sizeof(shared<16, 128>), stream>>>(a);
    }
#endif // GGML_USE_HIP
    CUDA_CHECK(cudaGetLastError());
    return true;
}
