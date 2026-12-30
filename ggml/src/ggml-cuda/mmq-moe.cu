#include "mmq-moe.cuh"
#include "common-arch.cuh"
#include "common-fastdiv.cuh"
#include "common-launch.cuh"
#include "common-math.cuh"
#include "cp-async.cuh"
#include "mmid.cuh"
#include "unary.cuh"

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)

#if defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)
#define GGML_CUDA_MMQ_MOE_AVAILABLE
#endif // defined(TURING_MMA_AVAILABLE) && defined(CP_ASYNC_AVAILABLE)

// Kernel for the MUL_MAT_ID Q4_K and Q5_K experts. Each lane loads its part of the weights from VRAM to registers in the order of the tensor core
// fragments, only src1 goes through shared memory. In the m16n8k32 MMA the ints 2*c and 2*c + 1 of a sub-block are the k ints c and c + 4.
// src1 uses the same order.

static constexpr int MMQ_MOE_K        = 256; // values per K step, one block
static constexpr int MMQ_MOE_ROWS     = 8;   // rows of a half fragment
static constexpr int MMQ_MOE_I        = 128; // weight rows per tile
static constexpr int MMQ_MOE_NSTAGES  = 2;

static_assert(sizeof(block_q4_K) == 16 + 128,      "bad block_q4_K size");
static_assert(sizeof(block_q5_K) == 16 + 32 + 128, "bad block_q5_K size");

#ifdef GGML_CUDA_MMQ_MOE_AVAILABLE
static constexpr __device__ int mmq_moe_nbytes_block(const ggml_type type) {
    return type == GGML_TYPE_Q5_K ? sizeof(block_q5_K) : sizeof(block_q4_K);
}

// The part of one block of 8 rows that lane 4*r + c loads: 2 of the 8 ints of each sub-block of row r, and the scales of row r.
// Both types start with the same 16 bytes of scales and mins and end with the low 4 bits. Q5_K has the high bits in between.
template <ggml_type type>
struct mmq_moe_lane {
    int4 qs[2];
    int4 sc;
    int2 qh; // Q5_K: bit 4*h + t of each byte is the high bit of a value in sub-block t of half h

    // x: 8 contiguous rows of nb blocks, kb: block of 256 values
    __device__ __forceinline__ void load(const char * __restrict__ x, const int kb, const int nb) {
        const int    r = threadIdx.x / 4;
        const int    c = threadIdx.x % 4;
        const char * b = x + (int64_t) (r*nb + kb)*mmq_moe_nbytes_block(type);
        sc = *(const int4 *) b;
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh = *(const int2 *) (b + 16 + 8*c);
        }
        b += mmq_moe_nbytes_block(type) - 128;
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int2 lo = *(const int2 *) (b + 64*h +  0 + 8*c);
            const int2 hi = *(const int2 *) (b + 64*h + 32 + 8*c);
            qs[h] = make_int4(lo.x, lo.y, hi.x, hi.y);
        }
    }

    // The 8 values of sub-block t of half h
    __device__ __forceinline__ int2 values(const int h, const int t) const {
        const int s   = 4*(t % 2);
        int2      ret = t < 2 ? make_int2(qs[h].x, qs[h].y) : make_int2(qs[h].z, qs[h].w);
        ret.x = (ret.x >> s) & 0x0F0F0F0F;
        ret.y = (ret.y >> s) & 0x0F0F0F0F;
        if constexpr (type == GGML_TYPE_Q5_K) {
            ret.x |= ((qh.x >> (4*h + t)) & 0x01010101) << 4;
            ret.y |= ((qh.y >> (4*h + t)) & 0x01010101) << 4;
        }
        return ret;
    }

    // d of the 8 sub-blocks
    __device__ __forceinline__ void scales(float (&d)[8]) const {
        const unsigned int u0 = sc.y, u2 = sc.w;
        const unsigned int s[2] = { u0 & 0x3F3F3F3F, (u2 & 0x0F0F0F0F) | ((u0 >> 2) & 0x30303030) };
        const float ds = __low2float(*(const half2 *) &sc.x);
#pragma unroll
        for (int l = 0; l < 8; ++l) {
            d[l] = ds*float((s[l/4] >> (8*(l % 4))) & 0xFF);
        }
    }

    // -min of the sub-blocks 2*c and 2*c + 1
    __device__ __forceinline__ float2 mins() const {
        const int          c  = threadIdx.x % 4;
        const unsigned int u1 = sc.z, u2 = sc.w;
        const unsigned int m  = (c < 2 ? u1 & 0x3F3F3F3F : ((u2 >> 4) & 0x0F0F0F0F) | ((u1 >> 2) & 0x30303030)) >> (16*(c % 2));
        const float dmin = -__high2float(*(const half2 *) &sc.x);
        return make_float2(dmin*float(m & 0xFF), dmin*float((m >> 8) & 0xFF));
    }

    __device__ __forceinline__ int mins_half2() const {
        const float2 m   = mins();
        const half2  ret = make_half2(__float2half(m.x), __float2half(m.y));
        return *(const int *) &ret;
    }
};

static __device__ __forceinline__ void mmq_moe_store(void * __restrict__ dst, const ggml_type type_dst, const int64_t i, const float v) {
    if (type_dst == GGML_TYPE_BF16) {
        ((nv_bfloat16 *) dst)[i] = __float2bfloat16(v);
    } else {
        ((float *) dst)[i] = v;
    }
}
#endif // GGML_CUDA_MMQ_MOE_AVAILABLE

// src1 of 256 values
static constexpr __host__ __device__ int mmq_moe_stage_nbytes(const int J) {
    return MMQ_MOE_K/128*J*(int) sizeof(block_q8_1_mmq);
}

static constexpr __host__ __device__ int mmq_moe_nbytes_shared(const int J) {
    return MMQ_MOE_NSTAGES*(16 + 4*J + mmq_moe_stage_nbytes(J));
}

// One persistent block per SM: block b runs the tiles b, b + gridDim.x, ... The src1 stage (cp.async) and the weight registers of the next K step
// are loaded while the MMAs of the current one run.
// has_fusion: x and x_gate are the up and gate weights, a warp has 8 rows of each and dst is the GLU.
template <ggml_type type, int J, bool has_fusion>
__launch_bounds__(GGML_CUDA_MMQ_MOE_NTHREADS, 1)
static __global__ void mul_mat_q_moe(
        const char * __restrict__ x, const char * __restrict__ x_gate, const int * __restrict__ y,
        const int32_t * __restrict__ ids_dst, const ggml_cuda_mm_id_tile_spec * __restrict__ tile_spec,
        void * __restrict__ dst, const ggml_type type_dst, const ggml_glu_op glu_op, const float glu_limit,
        const int nsteps, const int ngroups_channel, const int ncols_y, const int stride_col_dst,
        const uint3 nti, const int ntj) {
#ifdef GGML_CUDA_MMQ_MOE_AVAILABLE
    constexpr int NST     = MMQ_MOE_NSTAGES;
    constexpr int I_dst   = has_fusion ? MMQ_MOE_I/2 : MMQ_MOE_I;
    constexpr int NH      = MMQ_MOE_K/128;
    constexpr int STAGE_W = mmq_moe_stage_nbytes(J)/4;
    constexpr int Y_HALF  = J*(int) sizeof(block_q8_1_mmq)/16; // 16 byte chunks per 128 values
    constexpr int Y_ITERS = (NH*Y_HALF + 255)/256;
    constexpr int NJ      = J/8;                               // column groups
    constexpr int Y_W     = sizeof(block_q8_1_mmq)/4;

    extern __shared__ int smem[];
    int4 * tinfo  = (int4 *) smem;    // NST x {it, -, col_low, col_high}, it < 0: no more tiles
    int  * ids_sh = smem + 4*NST;     // NST x J ids_dst
    int  * stages = ids_sh + NST*J;   // NST x src1 of one K step

    const int tid  = threadIdx.y*WARP_SIZE + threadIdx.x;
    const int lane = threadIdx.x;
    const int lr   = lane/4;
    const int lc   = lane%4;
    const unsigned int smem_stages = ggml_cuda_cvta_generic_to_shared(stages);
    const unsigned int smem_ids    = ggml_cuda_cvta_generic_to_shared(ids_sh);
    const int64_t y_stride = (int64_t) ncols_y*sizeof(block_q8_1_mmq); // per 128 values
    const int64_t x_stride_group = (int64_t) nsteps*MMQ_MOE_ROWS*mmq_moe_nbytes_block(type); // 8 rows

    // Producer: tile p_u, K step p_k, ring slot p_s, tile slot p_q. Every warp runs it.
    int  p_u    = blockIdx.x;
    int  p_m    = -1;
    int  p_jt   = -1;
    bool p_done = false;
    int4 p_spec = make_int4(0, 0, 0, 0); // expert, col_low, col_high, it
    int4 la_spec;
    auto window = [&]() {
        const int jt = p_jt + 1 + lane;
        la_spec = jt < ntj ? *((const int4 *) tile_spec + jt) : make_int4(0, 0, 0, 0);
    };
    // Find the tile_spec entry of tile p_u, empty entries are skipped.
    auto next_tile = [&]() {
        const uint2 dm = fast_div_modulo(p_u, nti);
        int delta = dm.x - p_m;
        if (delta > 0) {
            while (true) {
                const bool         nonempty = la_spec.y < la_spec.z;
                const unsigned int mask     = __ballot_sync(0xFFFFFFFF, nonempty);
                const int          n        = __popc(mask);
                if (n >= delta) {
                    const unsigned int hit = __ballot_sync(0xFFFFFFFF, nonempty && __popc(mask & ((1u << lane) - 1)) == delta - 1);
                    const int k = __ffs(hit) - 1;
                    p_spec.x = __shfl_sync(0xFFFFFFFF, la_spec.x, k);
                    p_spec.y = __shfl_sync(0xFFFFFFFF, la_spec.y, k);
                    p_spec.z = __shfl_sync(0xFFFFFFFF, la_spec.z, k);
                    p_jt += k + 1;
                    break;
                }
                if (p_jt + WARP_SIZE >= ntj - 1) {
                    p_done = true;
                    return;
                }
                delta -= n;
                p_jt  += WARP_SIZE;
                window();
            }
            p_m = dm.x;
            window();
        }
        p_spec.w = dm.y;
    };
    window();
    next_tile();
    int p_k = 0, p_s = 0, p_q = 0;

    const char * xp[2] = {};
    const char * yp    = nullptr;
    mmq_moe_lane<type> nx[2];

    auto begin_tile = [&]() {
        if (!p_done) {
            const int col_low = p_spec.y, col_high = p_spec.z;
            const char * x0  = x + ((int64_t) p_spec.x*ngroups_channel + p_spec.w*(I_dst/8))*x_stride_group;
            const char * x0g = has_fusion ? x_gate + (x0 - x) : nullptr;
            xp[0] = x0 + (has_fusion ? 1 : 2)*(int) threadIdx.y*x_stride_group;
            xp[1] = has_fusion ? x0g + (int) threadIdx.y*x_stride_group : xp[0] + x_stride_group;
            yp    = (const char *) y + (int64_t) col_low*sizeof(block_q8_1_mmq);
            if (tid == 0) {
                tinfo[p_q] = make_int4(p_spec.w, 0, col_low, col_high);
            }
            if (tid < J && col_low + tid < col_high) {
                cp_async_ca_4(smem_ids + 4*(p_q*J + tid), ids_dst + col_low + tid);
            }
            // Prefetch the contiguous weights of the tile into L2.
            if (tid == 0 || (has_fusion && tid == WARP_SIZE)) {
                cp_async_bulk_prefetch_l2(has_fusion && tid == WARP_SIZE ? x0g : x0, (I_dst/8)*x_stride_group);
            }
        } else if (tid == 0) {
            tinfo[p_q] = make_int4(-1, 0, 0, 0);
        }
    };
    // Start the loads of K step p_k of tile p_u, then advance.
    auto load_next = [&]() {
        nx[0].load(xp[0], p_k, nsteps);
        nx[1].load(xp[1], p_k, nsteps);
        const unsigned int dst_y = smem_stages + p_s*(STAGE_W*4);
        const char * ys = yp + NH*p_k*y_stride;
#pragma unroll
        for (int it = 0; it < Y_ITERS; ++it) {
            const int c = tid + it*256;
            if ((NH*Y_HALF) % 256 == 0 || c < NH*Y_HALF) {
                const int h = NH == 2 && c >= Y_HALF;
                cp_async_cg_16<0>(dst_y + 16*c, ys + h*y_stride + 16*(c - h*Y_HALF));
            }
        }
        p_s = p_s == NST - 1 ? 0 : p_s + 1;
        if (++p_k < nsteps) {
            return;
        }
        p_k = 0;
        p_q = p_q == NST - 1 ? 0 : p_q + 1;
        p_u += gridDim.x;
        next_tile();
        begin_tile();
    };

    begin_tile();
    if (!p_done) {
        load_next();
    }
    cp_async_commit_group();

    // Consumer: K step c_k, tile slot c_q, ring slot c_s.
    int   c_k = 0, c_s = 0, c_q = 0;
    int4  c_info = make_int4(0, 0, 0, 0);
    float sum[NJ][4] = {}; // [column group]: rows r of group 0 and 1 x columns 2*c and 2*c + 1
    int   m_prev[2]  = {}; // mins of the previous step
    int   s_prev[NJ] = {}; // sums of src1 of the previous step

    while (true) {
        cp_async_wait_group<NST - 2>();
        __syncthreads(); // stage c_s is visible, all warps are done with the previous stage and write-back

        if (c_k == 0) {
            c_info = tinfo[c_q];
            if (c_info.x < 0) {
                break;
            }
        }
        const mmq_moe_lane<type> cur[2] = { nx[0], nx[1] };
        if (!p_done) {
            load_next();
        }
        cp_async_commit_group();

        const int * ys = stages + c_s*STAGE_W; // [NH][J][Y_W]
        c_s = c_s == NST - 1 ? 0 : c_s + 1;
        const int nj = (c_info.w - c_info.z + 7)/8; // column groups with data

        float dA[2][8];
        cur[0].scales(dA[0]);
        cur[1].scales(dA[1]);

        // Mins: the products of the 16 mins of 512 values and the sums of src1 are one FP16 MMA.
        {
            const int  mA[2]  = { cur[0].mins_half2(), cur[1].mins_half2() };
            const bool second = c_k % 2 == 1;
            const bool flush  = second || c_k == nsteps - 1;
#pragma unroll
            for (int jg = 0; jg < NJ; ++jg) {
                if (jg >= nj) {
                    break;
                }
                const int2 s2 = *(const int2 *) (ys + (lc/2)*(J*Y_W) + (jg*8 + lr)*Y_W + (lc % 2)*2);
                const int  sB = (int) (((unsigned int) s2.x >> 16) | ((unsigned int) s2.y & 0xFFFF0000));
                if (flush) {
                    float * S = sum[jg];
                    asm("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+f"(S[0]), "+f"(S[1]), "+f"(S[2]), "+f"(S[3])
                        : "r"(second ? m_prev[0] : mA[0]), "r"(second ? m_prev[1] : mA[1]), "r"(second ? mA[0] : 0), "r"(second ? mA[1] : 0),
                          "r"(second ? s_prev[jg] : sB), "r"(second ? sB : 0));
                }
                s_prev[jg] = sB;
            }
            m_prev[0] = mA[0];
            m_prev[1] = mA[1];
        }

#pragma unroll
        for (int h = 0; h < NH; ++h) {
            // [sub-block 4*h + t][register], the registers are {row 0..7, k int c}, {row 8..15, k int c}, {row 0..7, k int c + 4}, {row 8..15, k int c + 4}
            int A[4][4];
#pragma unroll
            for (int g = 0; g < 2; ++g) {
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int2 q = cur[g].values(h, t);
                    A[t][g + 0] = q.x;
                    A[t][g + 2] = q.y;
                }
            }
#pragma unroll
            for (int jg = 0; jg < NJ; ++jg) {
                if (jg >= nj) {
                    break;
                }
                const int * yj = ys + h*(J*Y_W) + jg*8*Y_W;
                const int4 ds0 = *(const int4 *) (yj + (2*lc + 0)*Y_W);
                const int4 ds1 = *(const int4 *) (yj + (2*lc + 1)*Y_W);
#pragma unroll
                for (int t = 0; t < 4; ++t) {
                    const int2 B = *(const int2 *) (yj + lr*Y_W + 4 + 8*t + 2*lc);
                    const int  i0 = t == 0 ? ds0.x : t == 1 ? ds0.y : t == 2 ? ds0.z : ds0.w;
                    const int  i1 = t == 0 ? ds1.x : t == 1 ? ds1.y : t == 2 ? ds1.z : ds1.w;
                    const float dB[2] = { __low2float(*(const half2 *) &i0), __low2float(*(const half2 *) &i1) };
                    // |C| < 2^22: accumulate on the bits of 1.5*2^23 and subtract it, faster than int -> float conversions
                    int C[4] = { 0x4B400000, 0x4B400000, 0x4B400000, 0x4B400000 };
                    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};"
                        : "+r"(C[0]), "+r"(C[1]), "+r"(C[2]), "+r"(C[3])
                        : "r"(A[t][0]), "r"(A[t][1]), "r"(A[t][2]), "r"(A[t][3]), "r"(B.x), "r"(B.y));
#pragma unroll
                    for (int l = 0; l < 4; ++l) {
                        sum[jg][l] += (__int_as_float(C[l]) - 12582912.0f)*(dA[l/2][4*h + t]*dB[l % 2]);
                    }
                }
            }
        }

        if (++c_k == nsteps) {
            const int ncols = c_info.w - c_info.z;
#pragma unroll
            for (int jg = 0; jg < NJ; ++jg) {
#pragma unroll
                for (int lj = 0; lj < 2; ++lj) {
                    const int j = jg*8 + 2*lc + lj;
                    if (j < ncols) {
                        const int64_t i0 = (int64_t) ids_sh[c_q*J + j]*stride_col_dst + c_info.x*I_dst;
                        if constexpr (has_fusion) {
                            mmq_moe_store(dst, type_dst, i0 + threadIdx.y*8 + lr, ggml_cuda_op_glu_single(glu_op, sum[jg][2 + lj], sum[jg][lj], glu_limit));
                        } else {
                            mmq_moe_store(dst, type_dst, i0 + threadIdx.y*16 + 0 + lr, sum[jg][0 + lj]);
                            mmq_moe_store(dst, type_dst, i0 + threadIdx.y*16 + 8 + lr, sum[jg][2 + lj]);
                        }
                    }
                    sum[jg][0 + lj] = 0.0f;
                    sum[jg][2 + lj] = 0.0f;
                }
            }
            c_k = 0;
            c_q = c_q == NST - 1 ? 0 : c_q + 1;
        }
    }
#else
    GGML_UNUSED_VARS(x, x_gate, y, ids_dst, tile_spec, dst, type_dst, glu_op, glu_limit, nsteps, ngroups_channel, ncols_y, stride_col_dst, nti, ntj);
    NO_DEVICE_CODE;
#endif // GGML_CUDA_MMQ_MOE_AVAILABLE
}

template <ggml_type type, bool has_fusion>
static void launch_mmq_moe(const mmq_args & args, const int nsm, cudaStream_t stream) {
    constexpr int J      = GGML_CUDA_MMQ_MOE_J;
    constexpr int nbytes = mmq_moe_nbytes_shared(J);
    const int64_t nti    = args.nrows_x/(has_fusion ? MMQ_MOE_I/2 : MMQ_MOE_I);
    const int64_t ntiles = nti*args.ntj;
    GGML_ASSERT(ntiles < INT_MAX/2);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_moe<type, J, has_fusion>), nbytes);
    mul_mat_q_moe<type, J, has_fusion><<<std::min<int64_t>(ntiles, nsm), dim3(WARP_SIZE, GGML_CUDA_MMQ_MOE_NTHREADS/WARP_SIZE, 1), nbytes, stream>>>
        (args.x, (const char *) args.fusion.gate, args.y, args.ids_dst, args.tile_spec, args.dst, args.type_dst,
         args.fusion.glu_op, args.fusion.glu_limit, (int) args.ncols_x/MMQ_MOE_K, (int) args.nrows_x/MMQ_MOE_ROWS,
         (int) args.ncols_y, (int) args.nrows_dst, init_fastdiv_values(nti), (int) args.ntj);
    CUDA_CHECK(cudaGetLastError());
}

template <ggml_type type>
static void launch_mmq_moe(const mmq_args & args, const int nsm, cudaStream_t stream) {
    if (args.fusion.gate) {
        launch_mmq_moe<type, true>(args, nsm, stream);
    } else {
        launch_mmq_moe<type, false>(args, nsm, stream);
    }
}

void ggml_cuda_launch_mmq_moe(const mmq_args & args, const int nsm, cudaStream_t stream) {
    GGML_ASSERT(args.J_best == GGML_CUDA_MMQ_MOE_J);
    GGML_ASSERT(args.ids_dst && args.tile_spec);
    switch (args.type_x) {
        case GGML_TYPE_Q4_K: launch_mmq_moe<GGML_TYPE_Q4_K>(args, nsm, stream); break;
        case GGML_TYPE_Q5_K: launch_mmq_moe<GGML_TYPE_Q5_K>(args, nsm, stream); break;
        default:
            GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_should_use_mmq_moe(const ggml_tensor * src0, const ggml_tensor * gate, const ggml_tensor * src1, const ggml_tensor * ids, const int device) {
    const ggml_cuda_device_info::cuda_device_info & info = ggml_cuda_info().devices[device];
    if (!ids || (src0->type != GGML_TYPE_Q4_K && src0->type != GGML_TYPE_Q5_K) || ggml_cuda_highest_compiled_arch(info.cc) < GGML_CUDA_CC_AMPERE) {
        return false;
    }
    const bool is_gb10 = info.cc == GGML_CUDA_CC_GB10;
    if (info.type == GGML_BACKEND_DEVICE_TYPE_IGPU && !is_gb10) {
        return false; // TODO: not tested on Orin and Thor
    }

    // Two K steps or more: with one the producer would overwrite the tile slot that the consumer still uses.
    if (src0->ne[0] % MMQ_MOE_K != 0 || src0->ne[0] < 2*MMQ_MOE_K || src0->ne[1] % MMQ_MOE_I != 0 || src0->ne[3] != 1 || src1->ne[3] != 1) {
        return false;
    }
    for (const ggml_tensor * x : { src0, gate }) {
        if (x && (x->type != src0->type || !ggml_are_same_shape(x, src0) || !ggml_is_contiguous(x) || (uintptr_t) x->data % 16 != 0)) {
            return false;
        }
    }

    // Few-row MMQ is faster up to 24 tokens. Above that the limits are measured: this kernel is always faster on Ampere and GB10, discrete Ada
    // needs some tokens per expert and Blackwell also enough tokens. Q5_K needs more of both than Q4_K.
    const bool    is_q5_K      = src0->type == GGML_TYPE_Q5_K;
    const int64_t n_tokens     = src1->ne[2];
    const int64_t n_experts    = src0->ne[2];
    const int64_t n_rows_y     = n_tokens*ids->ne[0];
    const int64_t n_tokens_min = info.cc >= GGML_CUDA_CC_BLACKWELL && !is_gb10 ? (is_q5_K ? 128 : 64) : 25;
    const int64_t n_rows_y_min = info.cc >= GGML_CUDA_CC_ADA_LOVELACE && !is_gb10 ? (is_q5_K ? 6 : 2)*n_experts : 0;
    if (n_tokens < n_tokens_min || n_rows_y < n_rows_y_min) {
        return false;
    }

    const int64_t nti = src0->ne[1]/(gate ? MMQ_MOE_I/2 : MMQ_MOE_I);
    return nti*ggml_cuda_mm_ids_n_tiles(n_experts, n_rows_y, GGML_CUDA_MMQ_MOE_J) < INT_MAX/2 &&
        (size_t) mmq_moe_nbytes_shared(GGML_CUDA_MMQ_MOE_J) <= info.smpbo;
}

#else

bool ggml_cuda_should_use_mmq_moe(const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, const ggml_tensor *, int) {
    return false;
}

void ggml_cuda_launch_mmq_moe(const mmq_args &, int, cudaStream_t) {
    GGML_ABORT("the MoE MMQ kernel is only supported with CUDA");
}

#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA) && !defined(GGML_USE_HGGC)
