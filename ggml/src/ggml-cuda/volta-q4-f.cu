#include "volta-q4-f.cuh"

#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-math.cuh"
#include "common-reduce.cuh"
#include "convert.cuh"
#include "mmid.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

constexpr int Q4F_MMA_BN       = 64;
constexpr int Q4F_MMA_WM       = 2;
constexpr int Q4F_MMA_WN       = 2;
constexpr int Q4F_MMA_GROUPS   = 2;
constexpr int Q4F_MMA_BK       = Q4F_MMA_GROUPS*QK8_1;

__device__ __forceinline__ void q4f_mma884(
        float (&c)[8], uint32_t a0, uint32_t a1, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 700
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
                 : "r"(a0), "r"(a1), "r"(b0), "r"(b1));
#else
    NO_DEVICE_CODE;
#endif
}

static __device__ __forceinline__ int q4f_bank_row(int row) {
    return row ^ (((row >> 3) & 1) << 2);
}

static __device__ __forceinline__ uint32_t q4f_magic_q_half2(uint32_t code_bytes) {
    const uint32_t value = (code_bytes & 0x000f000fu) | 0x64006400u;
    uint32_t q;
    asm("sub.rn.f16x2 %0, %1, %2;" : "=r"(q) : "r"(value), "r"(0x64006400u));
    return q;
}

// Split four adjacent-pair bytes into eight exact half2 FP16 integer values in K order.
static __device__ __forceinline__ void q4f_unpack_q_half2(uint32_t word,
        uint32_t & h01, uint32_t & h23, uint32_t & h45, uint32_t & h67) {
    const uint32_t lo = word & 0x0f0f0f0fu;
    const uint32_t hi = (word >> 4) & 0x0f0f0f0fu;

    h01 = q4f_magic_q_half2(__byte_perm(lo, hi, 0x0410));
    h23 = q4f_magic_q_half2(__byte_perm(lo, hi, 0x0511));
    h45 = q4f_magic_q_half2(__byte_perm(lo, hi, 0x0622));
    h67 = q4f_magic_q_half2(__byte_perm(lo, hi, 0x0733));
}

static __device__ __forceinline__ uint32_t q4f_scale_q_half2(uint32_t q_bits, float d, float o) {
    const half2 qh = __halves2half2(__ushort_as_half((uint16_t) (q_bits & 0xffffu)),
                                    __ushort_as_half((uint16_t) (q_bits >> 16)));
    const float2 qf = __half22float2(qh);
    const half2 wh = __float22half2_rn(make_float2(__fmul_rn(__fadd_rn(qf.x, o), d),
                                                   __fmul_rn(__fadd_rn(qf.y, o), d)));
    return uint32_t(__half_as_ushort(__low2half(wh))) |
           (uint32_t(__half_as_ushort(__high2half(wh))) << 16);
}

static __device__ __forceinline__ uint4 q4f_decode_weight(uint32_t word, float d, float o) {
    uint32_t h01, h23, h45, h67;
    q4f_unpack_q_half2(word, h01, h23, h45, h67);
    return make_uint4(q4f_scale_q_half2(h01, d, o),
                      q4f_scale_q_half2(h23, d, o),
                      q4f_scale_q_half2(h45, d, o),
                      q4f_scale_q_half2(h67, d, o));
}

static __device__ __forceinline__ uint32_t q4f_pack_half2(half2 h) {
    return uint32_t(__half_as_ushort(__low2half(h))) |
           (uint32_t(__half_as_ushort(__high2half(h))) << 16);
}

static __device__ __forceinline__ uint32_t q4f_load_u32(const uint8_t * p) {
    uint32_t v;
    ggml_cuda_memcpy_1<4>(&v, p);
    return v;
}

template <typename src_t>
__global__ void q4f_pack_activations_f16(
        const src_t * __restrict__ src, uint4 * __restrict__ dst,
        const int64_t stride, const int m, const int32_t * __restrict__ source_rows) {
    const int row = blockIdx.x*blockDim.x + threadIdx.x;
    const int kc  = blockIdx.y;

    if (row >= m) {
        return;
    }

    const int64_t src_row = source_rows ? source_rows[row] : row;
    const src_t * p = src + src_row*stride + int64_t(kc)*8;
    const half h[8] = {
        ggml_cuda_cast<half>(p[0]), ggml_cuda_cast<half>(p[1]),
        ggml_cuda_cast<half>(p[2]), ggml_cuda_cast<half>(p[3]),
        ggml_cuda_cast<half>(p[4]), ggml_cuda_cast<half>(p[5]),
        ggml_cuda_cast<half>(p[6]), ggml_cuda_cast<half>(p[7]),
    };

    uint4 out;
    out.x = q4f_pack_half2(__halves2half2(h[0], h[1]));
    out.y = q4f_pack_half2(__halves2half2(h[2], h[3]));
    out.z = q4f_pack_half2(__halves2half2(h[4], h[5]));
    out.w = q4f_pack_half2(__halves2half2(h[6], h[7]));
    dst[int64_t(kc)*m + row] = out;
}

template <int BM>
struct q4f_mma_tile {
    static constexpr int BK       = Q4F_MMA_BK;
    static constexpr int BN       = Q4F_MMA_BN;
    static constexpr int WM       = Q4F_MMA_WM;
    static constexpr int WN       = Q4F_MMA_WN;
    static constexpr int GROUPS   = Q4F_MMA_GROUPS;
    static constexpr int THREADS  = (BM/(WM*8))*(BN/(WN*32))*32;

    struct APrefetch {
        static constexpr int count = GROUPS*BM;
        static constexpr int slots = (count + THREADS - 1)/THREADS;
        uint4 vals[slots][4];
    };

    struct BPrefetch {
        static constexpr int count = GROUPS*BN;
        static constexpr int slots = (count + THREADS - 1)/THREADS;
        uint32_t words[slots][4];
        uint32_t ds[slots];
    };

    static __device__ __forceinline__ void load_a(
            const uint4 * __restrict__ a_packed, const int m0, const int m_hi, const int k0, const int quant_rows,
            APrefetch & pf) {
        const int kc0 = k0/8;

#pragma unroll
        for (int slot = 0; slot < APrefetch::slots; ++slot) {
            const int i = threadIdx.x + slot*THREADS;
            if (i >= APrefetch::count) {
                continue;
            }

            const int row      = i % BM;
            const int kb_local = i / BM;
            const int grow     = m0 + row;

            if (grow < m_hi) {
                const int64_t base = int64_t(kc0 + 4*kb_local)*quant_rows + grow;
                pf.vals[slot][0] = a_packed[base + 0*quant_rows];
                pf.vals[slot][1] = a_packed[base + 1*quant_rows];
                pf.vals[slot][2] = a_packed[base + 2*quant_rows];
                pf.vals[slot][3] = a_packed[base + 3*quant_rows];
            } else {
                pf.vals[slot][0] = make_uint4(0, 0, 0, 0);
                pf.vals[slot][1] = make_uint4(0, 0, 0, 0);
                pf.vals[slot][2] = make_uint4(0, 0, 0, 0);
                pf.vals[slot][3] = make_uint4(0, 0, 0, 0);
            }
        }
    }

    static __device__ __forceinline__ void load_b(
            const char * __restrict__ b, const int n0, const int n, const int k0, const size_t weight_stride,
            BPrefetch & pf) {
#pragma unroll
        for (int slot = 0; slot < BPrefetch::slots; ++slot) {
            const int i = threadIdx.x + slot*THREADS;
            if (i >= BPrefetch::count) {
                continue;
            }

            const int col_in_tile = i / GROUPS;
            const int kb_local    = i % GROUPS;
            const int col         = n0 + col_in_tile;

            if (col < n) {
                const int kb_abs  = k0/32 + kb_local;
                const int blk     = kb_abs >> 3;
                const int chunk   = kb_abs & 7;

                const block_q4_f * w = reinterpret_cast<const block_q4_f *>(b + size_t(col)*weight_stride) + blk;
                const uint8_t * qs = w->qs + 16*chunk;

                pf.words[slot][0] = q4f_load_u32(qs + 0);
                pf.words[slot][1] = q4f_load_u32(qs + 4);
                pf.words[slot][2] = q4f_load_u32(qs + 8);
                pf.words[slot][3] = q4f_load_u32(qs + 12);
                pf.ds[slot] = uint32_t(__half_as_ushort(w->d)) |
                              (uint32_t(__half_as_ushort(w->o)) << 16);
            } else {
                pf.words[slot][0] = 0;
                pf.words[slot][1] = 0;
                pf.words[slot][2] = 0;
                pf.words[slot][3] = 0;
                pf.ds[slot] = 0;
            }
        }
    }

    static __device__ __forceinline__ void commit_a(
            const APrefetch & pf, uint4 (&as)[BK/8][BM]) {
#pragma unroll
        for (int slot = 0; slot < APrefetch::slots; ++slot) {
            const int i = threadIdx.x + slot*THREADS;
            if (i >= APrefetch::count) {
                continue;
            }

            const int row      = i % BM;
            const int kb_local = i / BM;

            as[4*kb_local + 0][row] = pf.vals[slot][0];
            as[4*kb_local + 1][row] = pf.vals[slot][1];
            as[4*kb_local + 2][row] = pf.vals[slot][2];
            as[4*kb_local + 3][row] = pf.vals[slot][3];
        }
    }

    static __device__ __forceinline__ void commit_b(
            const BPrefetch & pf, uint4 (&bs)[BK/8][BN]) {
#pragma unroll
        for (int slot = 0; slot < BPrefetch::slots; ++slot) {
            const int i = threadIdx.x + slot*THREADS;
            if (i >= BPrefetch::count) {
                continue;
            }

            const int col_in_tile = i / GROUPS;
            const int kb_local    = i % GROUPS;
            const int dst         = q4f_bank_row(col_in_tile);

            const uint32_t d_bits = pf.ds[slot] & 0xffffu;
            const uint32_t o_bits = pf.ds[slot] >> 16;
            const float d = __half2float(__ushort_as_half((uint16_t) d_bits));
            const float o = __half2float(__ushort_as_half((uint16_t) o_bits));

            bs[4*kb_local + 0][dst] = q4f_decode_weight(pf.words[slot][0], d, o);
            bs[4*kb_local + 1][dst] = q4f_decode_weight(pf.words[slot][1], d, o);
            bs[4*kb_local + 2][dst] = q4f_decode_weight(pf.words[slot][2], d, o);
            bs[4*kb_local + 3][dst] = q4f_decode_weight(pf.words[slot][3], d, o);
        }
    }

    static __device__ __forceinline__ void mma_pair(
            float (&acc)[WM][WN][8], const uint4 (&as)[BK/8][BM], const uint4 (&bs)[BK/8][BN],
            const int w, const int wm, const int wn, const int idx, const int bidx) {
        uint4 ar[WM], br[WN], an[WM];

#pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            ar[mi] = as[w][wm + mi*8 + idx];
        }

#pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            br[ni] = bs[w][wn + ni*32 + bidx];
        }

#pragma unroll
        for (int mi = 0; mi < WM; ++mi) {
            an[mi] = as[w + 1][wm + mi*8 + idx];
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    q4f_mma884(acc[mi][ni],
                        h ? ar[mi].z : ar[mi].x, h ? ar[mi].w : ar[mi].y,
                        h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                }
            }
        }

#pragma unroll
        for (int ni = 0; ni < WN; ++ni) {
            br[ni] = bs[w + 1][wn + ni*32 + bidx];
        }

#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    q4f_mma884(acc[mi][ni],
                        h ? an[mi].z : an[mi].x, h ? an[mi].w : an[mi].y,
                        h ? br[ni].z : br[ni].x, h ? br[ni].w : br[ni].y);
                }
            }
        }
    }

    static __device__ __forceinline__ void run(
            const uint4 * __restrict__ a_packed, const char * __restrict__ b, float * __restrict__ c,
            const int m0, const int m_hi, const int quant_rows, const int n, const int k,
            const size_t weight_stride, const int dst_stride, const int64_t dst_tok_stride, const int n_used,
            const int32_t * __restrict__ output_rows,
            uint4 (&as)[BK/8][BM], uint4 (&bs)[BK/8][BN]) {
        const int n0 = blockIdx.x*BN;

        const int warp = threadIdx.x >> 5;
        const int lane = threadIdx.x & 31;
        const int wm   = (warp / (BN/(WN*32)))*(WM*8);
        const int wn   = (warp % (BN/(WN*32)))*(WN*32);
        const int group = (lane >> 2) & 3;
        const int idx   = (lane & 3) + ((lane & 16) ? 4 : 0);
        const int bidx  = q4f_bank_row(group*8 + idx);

        APrefetch pa;
        BPrefetch pb;

        load_a(a_packed, m0, m_hi, 0, quant_rows, pa);
        load_b(b, n0, n, 0, weight_stride, pb);
        commit_a(pa, as);
        commit_b(pb, bs);
        __syncthreads();

        float acc[WM][WN][8] = {};

        for (int k0 = 0; k0 < k; k0 += BK) {
            const bool has_next = k0 + BK < k;
            if (has_next) {
                load_a(a_packed, m0, m_hi, k0 + BK, quant_rows, pa);
                load_b(b, n0, n, k0 + BK, weight_stride, pb);
            }

#pragma unroll
            for (int w = 0; w < BK/8; w += 2) {
                mma_pair(acc, as, bs, w, wm, wn, idx, bidx);
            }

            if (has_next) {
                __syncthreads();
                commit_a(pa, as);
                commit_b(pb, bs);
                __syncthreads();
            }
        }

#pragma unroll
        for (int j = 0; j < 8; j += 2) {
            const int row_off = (lane & 1) + (j & 2) + ((lane & 16) ? 4 : 0);
            const int col_off = group*8 + (lane & 2) + (j & 4);

#pragma unroll
            for (int mi = 0; mi < WM; ++mi) {
#pragma unroll
                for (int ni = 0; ni < WN; ++ni) {
                    const int row = m0 + wm + mi*8 + row_off;
                    const int col = n0 + wn + ni*32 + col_off;

                    if (row < m_hi && col < n) {
                        const int out_row = output_rows ? output_rows[row] : row;
                        int64_t dst_offset;
                        if (output_rows) {
                            const int token = out_row / n_used;
                            const int slot  = out_row - token*n_used;
                            dst_offset = int64_t(token)*dst_tok_stride + int64_t(slot)*dst_stride + col;
                        } else {
                            dst_offset = int64_t(out_row)*dst_stride + col;
                        }
                        c[dst_offset] = acc[mi][ni][j];
                        if (col + 1 < n) {
                            c[dst_offset + 1] = acc[mi][ni][j + 1];
                        }
                    }
                }
            }
        }
    }
};

template <int BM>
__global__ void q4f_mma_kernel(
        const uint4 * __restrict__ a_packed, const char * __restrict__ b, float * __restrict__ c,
        const int m, const int n, const int k, const size_t weight_stride, const int dst_stride) {
    __shared__ uint4 as[Q4F_MMA_BK/8][BM];
    __shared__ uint4 bs[Q4F_MMA_BK/8][Q4F_MMA_BN];

    const int m0 = blockIdx.y*BM;
    const int m_hi = min(m0 + BM, m);

    q4f_mma_tile<BM>::run(a_packed, b, c, m0, m_hi, m, n, k, weight_stride, dst_stride, dst_stride, 1, nullptr, as, bs);
}

template <int BM>
__global__ void q4f_mma_grouped_kernel(
        const uint4 * __restrict__ a_packed, const char * __restrict__ b, float * __restrict__ c,
        const ggml_cuda_mm_id_tile_spec * __restrict__ tiles, const int32_t * __restrict__ output_rows,
        const int quant_rows, const int n, const int k, const size_t weight_stride, const size_t expert_stride,
        const int dst_stride, const int64_t dst_tok_stride, const int n_used) {
    __shared__ uint4 as[Q4F_MMA_BK/8][BM];
    __shared__ uint4 bs[Q4F_MMA_BK/8][Q4F_MMA_BN];

    const ggml_cuda_mm_id_tile_spec spec = tiles[blockIdx.y];
    if (spec.expert < 0 || spec.col_high <= spec.col_low) {
        return;
    }

    const int m0 = spec.col_low;
    const int m_hi = min(spec.col_high, m0 + BM);
    const char * b_expert = b + size_t(spec.expert)*expert_stride;

    q4f_mma_tile<BM>::run(a_packed, b_expert, c, m0, m_hi, quant_rows, n, k,
        weight_stride, dst_stride, dst_tok_stride, n_used, output_rows, as, bs);
}

template <typename src_t>
static void launch_pack_activations(
        const src_t * src, uint4 * a_packed, int64_t stride, int m, int k,
        const int32_t * source_rows, cudaStream_t stream) {
    const dim3 grid((m + 127)/128, k/8);
    q4f_pack_activations_f16<src_t><<<grid, 128, 0, stream>>>(src, a_packed, stride, m, source_rows);
}

template <int BM>
static void launch_mma(
        const uint4 * a_packed, const char * b, float * c, int m, int n, int k,
        size_t weight_stride, int dst_stride, cudaStream_t stream) {
    constexpr int threads = q4f_mma_tile<BM>::THREADS;
    const dim3 grid((n + Q4F_MMA_BN - 1)/Q4F_MMA_BN, (m + BM - 1)/BM);
    q4f_mma_kernel<BM><<<grid, threads, 0, stream>>>(a_packed, b, c, m, n, k, weight_stride, dst_stride);
}

template <int BM>
static void launch_grouped_mma(
        const uint4 * a_packed, const char * b, float * c,
        const ggml_cuda_mm_id_tile_spec * tiles, const int32_t * output_rows,
        int quant_rows, int n, int k, size_t weight_stride, size_t expert_stride, int dst_stride,
        int64_t dst_tok_stride, int n_used, int ntiles, cudaStream_t stream) {
    constexpr int threads = q4f_mma_tile<BM>::THREADS;
    const dim3 grid((n + Q4F_MMA_BN - 1)/Q4F_MMA_BN, ntiles);
    q4f_mma_grouped_kernel<BM><<<grid, threads, 0, stream>>>(a_packed, b, c, tiles, output_rows,
        quant_rows, n, k, weight_stride, expert_stride, dst_stride, dst_tok_stride, n_used);
}

static void launch_dense(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int m = (int) src1->ne[1];
    const int n = (int) src0->ne[1];
    const int k = (int) src0->ne[0];

    const int64_t stride = src1->nb[1] / ggml_type_size(src1->type);
    const size_t weight_stride = src0->nb[1];
    const int64_t dst_stride = dst->nb[1] / sizeof(float);
    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<uint4> a_packed(ctx.pool());
    a_packed.alloc(size_t(k/8)*m);

    if (src1->type == GGML_TYPE_F32) {
        launch_pack_activations<float>((const float *) src1->data, a_packed.get(), stride, m, k, nullptr, stream);
    } else {
        GGML_ASSERT(src1->type == GGML_TYPE_BF16);
        launch_pack_activations<nv_bfloat16>((const nv_bfloat16 *) src1->data, a_packed.get(), stride, m, k, nullptr, stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const char * b = (const char *) src0->data;
    float * c = (float *) dst->data;

    const int tiles64  = (m + 63)/64;
    const int tiles128 = (m + 127)/128;

    if (2*tiles128 > tiles64) {
        launch_mma<64>(a_packed.get(), b, c, m, n, k, weight_stride, (int) dst_stride, stream);
    } else {
        launch_mma<128>(a_packed.get(), b, c, m, n, k, weight_stride, (int) dst_stride, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void launch_grouped(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids,
        ggml_tensor * dst) {
    const int k           = (int) src0->ne[0];
    const int n           = (int) src0->ne[1];
    const int experts     = (int) src0->ne[2];
    const int n_used      = (int) ids->ne[0];
    const int n_tokens    = (int) ids->ne[1];
    const int quant_rows  = n_tokens*n_used;
    const int channels    = (int) src1->ne[1];

    const int64_t stride          = src1->nb[1] / ggml_type_size(src1->type);
    const size_t  weight_stride   = src0->nb[1];
    const size_t  expert_stride   = src0->nb[2];
    const int64_t dst_stride      = dst->nb[1] / sizeof(float);
    const int64_t dst_tok_stride  = dst->nb[2] / sizeof(float);
    const int     si1             = ids->nb[1] / sizeof(int32_t);
    const int     sis1            = src1->nb[2] / src1->nb[1];

    const int avg     = (quant_rows + experts - 1)/experts;
    const int bm      = avg < 96 ? 64 : 128;
    const int ntiles  = (int) ggml_cuda_mm_ids_n_tiles(experts, quant_rows, bm);

    cudaStream_t stream = ctx.stream();

    ggml_cuda_pool_alloc<int32_t> source_rows(ctx.pool(), quant_rows);
    ggml_cuda_pool_alloc<int32_t> output_rows(ctx.pool(), quant_rows);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles(ctx.pool(), ntiles);

    ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, source_rows.get(), output_rows.get(), tiles.get(),
        experts, n_tokens, n_used, channels, bm, si1, sis1, false, dst->data, n,
        dst_stride, dst_tok_stride, GGML_TYPE_F32, stream);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_pool_alloc<uint4> a_packed(ctx.pool());
    a_packed.alloc(size_t(k/8)*quant_rows);

    if (src1->type == GGML_TYPE_F32) {
        launch_pack_activations<float>((const float *) src1->data, a_packed.get(), stride, quant_rows, k, source_rows.get(), stream);
    } else {
        GGML_ASSERT(src1->type == GGML_TYPE_BF16);
        launch_pack_activations<nv_bfloat16>((const nv_bfloat16 *) src1->data, a_packed.get(), stride, quant_rows, k, source_rows.get(), stream);
    }
    CUDA_CHECK(cudaGetLastError());

    const char * b = (const char *) src0->data;
    float * c = (float *) dst->data;

    if (bm == 128) {
        launch_grouped_mma<128>(a_packed.get(), b, c, tiles.get(), output_rows.get(), quant_rows, n, k,
            weight_stride, expert_stride, (int) dst_stride, dst_tok_stride, n_used, ntiles, stream);
    } else {
        launch_grouped_mma<64>(a_packed.get(), b, c, tiles.get(), output_rows.get(), quant_rows, n, k,
            weight_stride, expert_stride, (int) dst_stride, dst_tok_stride, n_used, ntiles, stream);
    }
    CUDA_CHECK(cudaGetLastError());
}

} // namespace

bool ggml_cuda_volta_q4_f_supported(const ggml_tensor * dst, int cc) {
    if (!dst || (dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID) || !dst->src[0] || !dst->src[1]) {
        return false;
    }

    if (cc != GGML_CUDA_CC_VOLTA || !volta_mma_available(cc)) {
        return false;
    }

    const ggml_tensor * w = dst->src[0];
    const ggml_tensor * a = dst->src[1];

    if (w->type != GGML_TYPE_Q4_F || (a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16) || dst->type != GGML_TYPE_F32) {
        return false;
    }

    if (w->ne[3] != 1 || a->ne[3] != 1 || dst->ne[3] != 1) {
        return false;
    }

    if (w->ne[0] <= 0 || w->ne[0] % QK4_F != 0 || w->ne[1] <= 0 || a->ne[1] <= 0) {
        return false;
    }

    if (w->ne[0] != a->ne[0] || w->ne[1] != dst->ne[0]) {
        return false;
    }

    if (w->nb[0] != ggml_type_size(GGML_TYPE_Q4_F) ||
        a->nb[0] != ggml_type_size(a->type) ||
        dst->nb[0] != sizeof(float)) {
        return false;
    }

    const size_t ts_a = ggml_type_size(a->type);
    if (w->nb[1] < ggml_row_size(GGML_TYPE_Q4_F, w->ne[0]) ||
        a->nb[1] < (size_t) a->ne[0]*ts_a ||
        a->nb[1] % ts_a != 0 ||
        dst->nb[1] < (size_t) dst->ne[0]*sizeof(float)) {
        return false;
    }

    if (uintptr_t(w->data) % 4 != 0 || w->nb[1] % 4 != 0 ||
        uintptr_t(a->data) % ts_a != 0 ||
        uintptr_t(dst->data) % sizeof(float) != 0) {
        return false;
    }

    if (w->ne[0]/8 > 65535 || (w->ne[1] + 63)/64 > 65535) {
        return false;
    }

    if (dst->op == GGML_OP_MUL_MAT) {
        if (w->ne[2] != 1 || a->ne[2] != 1 || dst->ne[2] != 1 || a->ne[1] != dst->ne[1]) {
            return false;
        }
        if ((a->ne[1] + 63)/64 > 65535) {
            return false;
        }
        return true;
    }

    const ggml_tensor * ids = dst->src[2];
    if (!ids || ids->type != GGML_TYPE_I32 || ids->ne[0] <= 0 || ids->ne[1] <= 0 ||
        ids->ne[2] != 1 || ids->ne[3] != 1 || ids->ne[0] >= (1 << 10) || ids->ne[1] >= (1 << 22)) {
        return false;
    }
    if (ids->nb[0] != sizeof(int32_t) || ids->nb[1] < (size_t) ids->ne[0]*sizeof(int32_t) ||
        ids->nb[1] % sizeof(int32_t) != 0 || uintptr_t(ids->data) % sizeof(int32_t) != 0) {
        return false;
    }

    if (w->ne[2] <= 0 || w->nb[2] < w->nb[1] * (size_t) w->ne[1] || w->nb[2] % 4 != 0) {
        return false;
    }
    if (a->ne[2] != ids->ne[1] || dst->ne[1] != ids->ne[0] || dst->ne[2] != ids->ne[1]) {
        return false;
    }
    if (ids->ne[0] % a->ne[1] != 0 || a->nb[2] < a->nb[1] * (size_t) a->ne[1] ||
        a->nb[2] % a->nb[1] != 0) {
        return false;
    }
    if (dst->nb[2] < dst->nb[1] * (size_t) dst->ne[1] || dst->nb[2] % sizeof(float) != 0) {
        return false;
    }

    const int64_t quant_rows = ids->ne[0] * ids->ne[1];
    if (quant_rows <= 0 || quant_rows > 0x7fffffffLL || (quant_rows + 127)/128 > 65535) {
        return false;
    }
    const int bm = (quant_rows + w->ne[2] - 1) / w->ne[2] < 96 ? 64 : 128;
    if (ggml_cuda_mm_ids_n_tiles(w->ne[2], quant_rows, bm) > 65535) {
        return false;
    }

    return true;
}

bool ggml_cuda_should_use_volta_q4_f_mma(const ggml_tensor * dst, int cc) {
#if defined(GGML_CUDA_FORCE_MMQ) || defined(GGML_CUDA_FORCE_CUBLAS)
    GGML_UNUSED(dst);
    GGML_UNUSED(cc);
    return false;
#else
    if (!ggml_cuda_volta_q4_f_supported(dst, cc) || ggml_get_src_scale(dst, 0) != nullptr) {
        return false;
    }

    const ggml_tensor * w = dst->src[0];
    const int64_t k = w->ne[0];
    const int64_t n = w->ne[1];
    if (k < 512 || n < 4096) {
        return false;
    }

    if (dst->op == GGML_OP_MUL_MAT) {
        const int64_t m = dst->src[1]->ne[1];
        return m >= 96 && m <= 256;
    }

    const ggml_tensor * ids = dst->src[2];
    const int64_t rows = ids->ne[0] * ids->ne[1];
    const int64_t avg = (rows + w->ne[2] - 1) / w->ne[2];
    return avg >= 64;
#endif
}

void ggml_cuda_mul_mat_volta_q4_f(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (dst->op == GGML_OP_MUL_MAT_ID) {
        launch_grouped(ctx, src0, src1, dst->src[2], dst);
    } else {
        launch_dense(ctx, src0, src1, dst);
    }
}

#else

bool ggml_cuda_volta_q4_f_supported(const ggml_tensor *, int) {
    return false;
}

bool ggml_cuda_should_use_volta_q4_f_mma(const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_mul_mat_volta_q4_f(
        ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
