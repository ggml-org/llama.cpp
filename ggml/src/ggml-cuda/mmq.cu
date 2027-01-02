#include "common-arch.cuh"
#include "common-context.cuh"
#include "convert.cuh"
#include "cpy.cuh"
#include "getrows.cuh"
#include "mmq-config.cuh"
#include "quantize.cuh"
#include "mmid.cuh"
#include "mmq-moe.cuh"

#include <climits>
#include <cstdint>

static void ggml_cuda_mul_mat_q_switch_type(ggml_backend_cuda_context & ctx, const mmq_args & args, cudaStream_t stream, const ggml_prec prec_src1) {
    switch (args.type_x) {
        case GGML_TYPE_F32:
            mul_mat_q_case<GGML_TYPE_F32, GGML_PREC_F32>(ctx, args, stream);
            break;
        case GGML_TYPE_F16:
            mul_mat_q_case<GGML_TYPE_F16, GGML_PREC_F16>(ctx, args, stream);
            break;
        case GGML_TYPE_BF16:
            mul_mat_q_case<GGML_TYPE_BF16, GGML_PREC_BF16>(ctx, args, stream);
            break;
        case GGML_TYPE_Q1_0:
            mul_mat_q_case<GGML_TYPE_Q1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q2_0:
            mul_mat_q_case<GGML_TYPE_Q2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_0:
            mul_mat_q_case<GGML_TYPE_Q4_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_1:
            mul_mat_q_case<GGML_TYPE_Q4_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_0:
            mul_mat_q_case<GGML_TYPE_Q5_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_1:
            mul_mat_q_case<GGML_TYPE_Q5_1, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q8_0:
            mul_mat_q_case<GGML_TYPE_Q8_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ1_0:
            mul_mat_q_case<GGML_TYPE_TQ1_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_TQ2_0:
            mul_mat_q_case<GGML_TYPE_TQ2_0, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_Q2_K:
            mul_mat_q_case<GGML_TYPE_Q2_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q3_K:
            mul_mat_q_case<GGML_TYPE_Q3_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q4_K:
            mul_mat_q_case<GGML_TYPE_Q4_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q5_K:
            mul_mat_q_case<GGML_TYPE_Q5_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_Q6_K:
            mul_mat_q_case<GGML_TYPE_Q6_K, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_IQ1_S:
            mul_mat_q_case<GGML_TYPE_IQ1_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XXS:
            mul_mat_q_case<GGML_TYPE_IQ2_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_XS:
            mul_mat_q_case<GGML_TYPE_IQ2_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ2_S:
            mul_mat_q_case<GGML_TYPE_IQ2_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_XXS:
            mul_mat_q_case<GGML_TYPE_IQ3_XXS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ3_S:
            mul_mat_q_case<GGML_TYPE_IQ3_S, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_XS:
            mul_mat_q_case<GGML_TYPE_IQ4_XS, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_IQ4_NL:
            mul_mat_q_case<GGML_TYPE_IQ4_NL, GGML_PREC_Q8>(ctx, args, stream);
            break;
// -----------------------------------------------------------------------
        case GGML_TYPE_MXFP4:
            // src1 at Q4 uses the native FP4 instructions, which are Blackwell-only
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_MXFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        case GGML_TYPE_NVFP4:
            if (prec_src1 == GGML_PREC_Q4) {
                mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q4>(ctx, args, stream);
                break;
            }
            mul_mat_q_case<GGML_TYPE_NVFP4, GGML_PREC_Q8>(ctx, args, stream);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

// overrides the src1 precision requested by the graph, "auto" keeps the requested one
static ggml_prec ggml_cuda_mmq_get_prec_env() {
    const char * env_c = getenv("GGML_CUDA_MMQ_PREC");
    if (env_c == nullptr) {
        return GGML_PREC_UNDEFINED;
    }
    std::string env_cpp = env_c;
    for (char & c : env_cpp) {
        c = std::tolower(c);
    }
    if (env_cpp == "q4") {
        return GGML_PREC_Q4;
    }
    if (env_cpp == "q8") {
        return GGML_PREC_Q8;
    }
    if (env_cpp != "auto") {
        GGML_LOG_WARN("%s: Unknown value for GGML_CUDA_MMQ_PREC: '%s'. Available: 'q4', 'q8', 'auto'.\n", __func__, env_cpp.c_str());
    }
    return GGML_PREC_UNDEFINED;
}

// GGML_CUDA_MMQ_PREC if set, else the src1 precision requested by the graph
static ggml_prec ggml_cuda_mmq_get_prec(const ggml_prec prec_requested) {
    static const ggml_prec prec_env = ggml_cuda_mmq_get_prec_env();
    return prec_env != GGML_PREC_UNDEFINED ? prec_env : prec_requested;
}

bool ggml_cuda_mmq_prec_src1_supported(const ggml_prec prec_requested) {
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);
    return prec == GGML_PREC_UNDEFINED || prec == GGML_PREC_Q8 || prec == GGML_PREC_Q4;
}

// src1 is quantized to Q8_1 unless the FP4 types can use 4-bit activations, in which case they
// default to the native W4A4 instructions on Blackwell.
ggml_prec ggml_cuda_mmq_get_prec_src1(const ggml_type type, const ggml_prec prec_requested, const int cc) {
    if (type == GGML_TYPE_F32) {
        return GGML_PREC_F32;
    }
    if (type == GGML_TYPE_F16) {
        return GGML_PREC_F16;
    }
    if (type == GGML_TYPE_BF16) {
        return GGML_PREC_BF16;
    }
    GGML_ASSERT(ggml_cuda_mmq_prec_src1_supported(prec_requested));
    const ggml_prec prec = ggml_cuda_mmq_get_prec(prec_requested);

    // Q4 only for the FP4 types on Blackwell
    const bool can_use_q4 = (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_MXFP4) && blackwell_mma_available(cc);
    if (prec == GGML_PREC_Q8 || !can_use_q4) {
        return GGML_PREC_Q8;
    }
    return GGML_PREC_Q4;
}

// Tile width in ne11 (dense) / ne12 (MoE) direction with the fewest tiles that fits into shared memory, 0 if there is none.
static int ggml_cuda_mmq_get_J_best(
        const ggml_type type, const int64_t ncols, const bool fallback, const int cc, const size_t smpbo, const ggml_prec prec_src1,
        int * nthreads_best = nullptr) {
    int J_best        = 0;
    int ntiles_J_best = INT_MAX;

    for (int J = 8; J <= 128 && ntiles_J_best > 1; J += 8) {
        const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(type, J, fallback, cc, prec_src1, 0);
        if (config.type == GGML_TYPE_COUNT) {
            continue;
        }

        if (mmq_get_nbytes_shared(config, cc) > smpbo) {
            continue;
        }

        const int ntiles_x = (ncols + config.J - 1) / config.J;

        if (ntiles_x < ntiles_J_best) {
            J_best = J;
            if (nthreads_best) {
                *nthreads_best = config.nthreads;
            }
            ntiles_J_best = ntiles_x;
        }
    }
    return J_best;
}

void ggml_cuda_mul_mat_q(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * ids, ggml_tensor * dst,
        const ggml_cuda_mm_fusion_args_host * fusion) {
    GGML_ASSERT(        src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(        dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);
    GGML_ASSERT(!ids || ids->type  == GGML_TYPE_I32); // Optional, used for batched GGML_MUL_MAT_ID.

    // Fused gate/up/GLU: src0 is the up weight, dst the GLU output.
    // Fused scale (no gate): dst is the MUL_MAT whose attached weight scale is applied.
    const ggml_tensor * gate = fusion ? fusion->gate : nullptr;
    ggml_cuda_mm_fusion_args_device fusion_device = {};
    if (fusion) {
        GGML_ASSERT(!fusion->x_bias && !fusion->gate_bias);
        // NVFP4 weight scales (only applied for NVFP4): one value per tensor, or one per expert with ids.
        for (const ggml_tensor * scale : { fusion->x_scale, fusion->gate_scale }) {
            GGML_ASSERT(!scale || (src0->type == GGML_TYPE_NVFP4 && scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale) &&
                ggml_nelements(scale) == (ids ? src0->ne[2] : 1)));
        }
        if (gate) {
            GGML_ASSERT(!fusion->x_scale == !fusion->gate_scale);
            GGML_ASSERT(gate->type == src0->type && ggml_are_same_shape(gate, src0) && ggml_are_same_stride(gate, src0));
            fusion_device.gate       = gate->data;
            fusion_device.gate_scale = fusion->gate_scale ? fusion->gate_scale->data : nullptr;
            fusion_device.glu_op     = fusion->glu_op;
            fusion_device.glu_limit  = fusion->glu_limit;
        } else {
            GGML_ASSERT(!fusion->gate_scale && fusion->x_scale);
        }
        fusion_device.x_scale = fusion->x_scale ? fusion->x_scale->data : nullptr;
    }

    GGML_TENSOR_BINARY_OP_LOCALS;

    cudaStream_t stream = ctx.stream();

    const int    id    = ggml_cuda_get_device();
    const int    cc    = ggml_cuda_info().devices[id].cc;
    const size_t smpbo = ggml_cuda_info().devices[id].smpbo;

    const size_t ts_src0 = ggml_type_size(src0->type);
    const size_t ts_src1 = ggml_type_size(src1->type);
    const size_t ts_dst  = ggml_type_size(dst->type);

    GGML_ASSERT(        nb00       == ts_src0);
    GGML_ASSERT(        nb10       == ts_src1);
    GGML_ASSERT(        nb0        == ts_dst);
    GGML_ASSERT(!ids || ids->nb[0] == ggml_type_size(ids->type));

    const char  * src0_d = (const char  *) src0->data;
    void        *  dst_d =                  dst->data;

    // If src0 (or the fused gate weight) is a temporary compute buffer, clear any potential padding.
    for (const ggml_tensor * t : { src0, gate }) {
        if (t && ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
            const size_t size_data  = ggml_nbytes(t);
            const size_t size_alloc = ggml_backend_buffer_get_alloc_size(t->buffer, t);
            if (size_alloc > size_data) {
                GGML_ASSERT(ggml_is_contiguously_allocated(t));
                GGML_ASSERT(!t->view_src);
                CUDA_CHECK(cudaMemsetAsync((char *) t->data + size_data, 0, size_alloc - size_data, stream));
            }
        }
    }

    const int64_t ne10_padded = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const int64_t s01 = src0->nb[1] / ts_src0;
    const int64_t s1  =  dst->nb[1] / ts_dst;
    const int64_t s02 = src0->nb[2] / ts_src0;
    const int64_t s2  =  dst->nb[2] / ts_dst;
    const int64_t s03 = src0->nb[3] / ts_src0;
    const int64_t s3  =  dst->nb[3] / ts_dst;

    const bool fallback = ggml_cuda_mmq_needs_fallback(src0->type, ne01);

    // With fusion dst can be the GLU output, not a MUL_MAT; the src1 precision requested by the fused MUL_MATs is in the fusion args.
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(src0->type, fusion ? fusion->prec_src1 : ggml_prec_get_src(dst, 1), cc);

    const bool use_native_fp4 = prec_src1 == GGML_PREC_Q4;
    const size_t y_block_size       = use_native_fp4 ? sizeof(block_fp4_mmq) : sizeof(block_q8_1_mmq);
    const size_t y_values_per_block = use_native_fp4 ? QK_FP4_MMQ            : QK8_1_MMQ;

    const bool use_mmq_moe = !fusion_device.x_scale && ggml_cuda_should_use_mmq_moe(src0, gate, src1, ids, id);

    int J_best        = 0;
    int nthreads_best = 0;
    int nstages_best  = 0;
    if (use_mmq_moe) {
        J_best        = GGML_CUDA_MMQ_MOE_J;
        nthreads_best = GGML_CUDA_MMQ_MOE_NTHREADS;
    } else {
        int64_t ncols_opt = ne11;
        if (ids) {
            const int64_t n_expert_used = ids->ne[0];
            ncols_opt = ne12;

            // Each expert only sees ne12*n_expert_used/ne02 tokens on average.
            ncols_opt = (ne12*n_expert_used + ne02 - 1) / ne02;
            if (cc == GGML_CUDA_CC_BLACKWELL && !fallback && ncols_opt <= 16 &&
                    (src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K)) {
                ncols_opt = ncols_opt <= 8 ? 16 : 32;
            }
        }

        // MoE: try a 2-stage config first, with tiles wider than the mean tokens per expert.
        auto get_config_pipe = [&](const int J) {
            const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
            return config.type != GGML_TYPE_COUNT && (size_t) ggml_cuda_mmq_kq_pipe_nbytes_shared(config) <= smpbo;
        };
        if (ids && !fallback && ne13 == 1 && ncols_opt >= GGML_CUDA_MMQ_KQ_PIPE_J_MIN && ncols_opt <= 128 &&
                get_config_pipe(GGML_PAD(ncols_opt, 8))) {
            for (int J = GGML_PAD(std::min<int64_t>(128, std::max(ncols_opt + 16, 3*ncols_opt/2)), 8); J >= 8; J -= 8) {
                if (!get_config_pipe(J)) {
                    continue;
                }
                const ggml_cuda_mmq_config config = ggml_cuda_mmq_get_config(src0->type, J, fallback, cc, prec_src1, 2);
                if (ggml_cuda_mmq_moe_pipe_ok(config, fusion_device.gate != nullptr, src0->data, fusion_device.gate,
                        ne01, ne00, ne12*ids->ne[0], ne02, ggml_cuda_info().devices[id].nsm)) {
                    J_best        = J;
                    nthreads_best = config.nthreads;
                    nstages_best  = config.nstages;
                }
                break;
            }
        }
        if (nstages_best == 0) {
            J_best = ggml_cuda_mmq_get_J_best(src0->type, ncols_opt, fallback, cc, smpbo, prec_src1, &nthreads_best);
        }
    }
    GGML_ASSERT(J_best > 0);

    // A tile of size J can read in at most J - 1 extra columns.
    // For simplicity, round up the padding of a full tile to a multiple of the number of bytes that nthreads can load in parallel.
    const size_t src1_load_chunk_size = nthreads_best * sizeof(int);
    const size_t src1_q8_1_padding = ((J_best * sizeof(block_q8_1_mmq) + src1_load_chunk_size - 1) / src1_load_chunk_size)
        * src1_load_chunk_size;

    if (!ids) {
        const int ntj = (ne1 + J_best - 1) / J_best;

        if (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;

            constexpr size_t block_bytes = sizeof(block_f32_mmq);
            const int k_vram             = src0->type == GGML_TYPE_F32 ? MMQ_ITER_K_F32 : MMQ_ITER_K_F16;
            GGML_ASSERT(ne00 % k_vram == 0);
            GGML_ASSERT(uintptr_t(src0->data) % 16 == 0);
            GGML_ASSERT(src0->nb[1] % block_bytes == 0);
            GGML_ASSERT(src0->nb[2] % block_bytes == 0);
            GGML_ASSERT(src0->nb[3] % block_bytes == 0);
            const int64_t x_s01 = src0->nb[1] / block_bytes;
            const int64_t x_s02 = src0->nb[2] / block_bytes;
            const int64_t x_s03 = src0->nb[3] / block_bytes;
            const bool use_src1_direct =
                src1->type == src0->type &&
                ne10 % k_vram == 0 &&
                ne11 % J_best == 0 &&
                src1->nb[1] % 16 == 0 &&
                src1->nb[2] % 16 == 0 &&
                src1->nb[3] % 16 == 0 &&
                ggml_cuda_is_aligned(src1, 16);
            ggml_cuda_pool_alloc<char> src1_float_tmp(ctx.pool());
            const int * y_ptr;
            int64_t y_s11, y_s12, y_s13;

            if (use_src1_direct) {
                y_ptr = (const int *) src1->data;
                y_s11 = src1->nb[1] / sizeof(int);
                y_s12 = src1->nb[2] / sizeof(int);
                y_s13 = src1->nb[3] / sizeof(int);
            } else {
                const int64_t n_rows_total = ne13 * ne12 * ne11 + J_best - 1;
                src1_float_tmp.alloc(n_rows_total * ne10 * ts_src0);
                if (src1->type == src0->type) {
                    ggml_tensor src1_tmp = *src1;
                    src1_tmp.data  = src1_float_tmp.get();
                    src1_tmp.nb[0] = ts_src0;
                    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
                        src1_tmp.nb[i] = src1_tmp.nb[i - 1] * src1_tmp.ne[i - 1];
                    }
                    ggml_cuda_cpy(ctx, src1, &src1_tmp);
                } else if (ggml_is_contiguous(src1)) {
                    switch (src0->type) {
                        case GGML_TYPE_F32:
                            ggml_get_to_fp32_cuda(src1->type)(src1->data, (float *) src1_float_tmp.get(), ggml_nelements(src1), stream);
                            break;
                        case GGML_TYPE_F16:
                            ggml_get_to_fp16_cuda(src1->type)(src1->data, (half *) src1_float_tmp.get(), ggml_nelements(src1), stream);
                            break;
                        case GGML_TYPE_BF16:
                            ggml_get_to_bf16_cuda(src1->type)(src1->data, (nv_bfloat16 *) src1_float_tmp.get(), ggml_nelements(src1), stream);
                            break;
                        default:
                            GGML_ABORT("fatal error");
                    }
                } else {
                    switch (src0->type) {
                        case GGML_TYPE_F32:
                            ggml_get_to_fp32_nc_cuda(src1->type)(src1->data, (float *) src1_float_tmp.get(), ne10, ne11, ne12, ne13, s11, s12, s13, stream);
                            break;
                        case GGML_TYPE_F16:
                            ggml_get_to_fp16_nc_cuda(src1->type)(src1->data, (half *) src1_float_tmp.get(), ne10, ne11, ne12, ne13, s11, s12, s13, stream);
                            break;
                        case GGML_TYPE_BF16:
                            ggml_get_to_bf16_nc_cuda(src1->type)(src1->data, (nv_bfloat16 *) src1_float_tmp.get(), ne10, ne11, ne12, ne13, s11, s12, s13, stream);
                            break;
                        default:
                            GGML_ABORT("fatal error");
                    }
                }
                CUDA_CHECK(cudaGetLastError());

                y_ptr = (const int *) src1_float_tmp.get();
                y_s11 = (ne10 / k_vram) * MMQ_TILE_NE_K;
                y_s12 = ne11 * y_s11;
                y_s13 = ne12 * y_s12;
            }
            GGML_ASSERT(uintptr_t(y_ptr) % 16 == 0);
            GGML_ASSERT((y_s11 * sizeof(int)) % 16 == 0);
            GGML_ASSERT((y_s12 * sizeof(int)) % 16 == 0);
            GGML_ASSERT((y_s13 * sizeof(int)) % 16 == 0);

            const mmq_args args = {
                src0_d, src0->type, y_ptr, nullptr, nullptr, dst_d, dst->type,
                nullptr,
                ne00, ne01, ne1, x_s01, ne11, s1,
                ne02, ne12, x_s02, y_s12, s2,
                ne03, ne13, x_s03, y_s13, s3,
                ntj, J_best, fusion_device, 0, y_s11};
            ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
            return;
        }

        const size_t nbytes_src1_q8_1 = ne13*ne12 * ne11*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
        ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
        ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
        if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
            src1_scale.alloc(ne13*ne12*ne11 + J_best-1); // Needs to be padded for unconditional memory access.
        }

        {
            const int64_t s11 = src1->nb[1] / ts_src1;
            const int64_t s12 = src1->nb[2] / ts_src1;
            const int64_t s13 = src1->nb[3] / ts_src1;
            if (use_native_fp4) {
                static constexpr size_t align_float8 = 32;
                const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
                static_assert(sizeof(block_fp4_mmq) == 4 * sizeof(block_q8_1));
                quantize_mmq_fp4_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13, ne10_padded,
                                        ne11, ne12, ne13, stream);

            } else {
                quantize_mmq_q8_1_cuda(src1->data, src1->type, nullptr, src1_q8_1.get(), src0->type, ne10, s11, s12, s13, ne10_padded,
                                       ne11, ne12, ne13, stream);
            }
            CUDA_CHECK(cudaGetLastError());
        }

        // Stride depends on quantization format
        const int64_t s12 = use_native_fp4 ?
                                ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
        const int64_t s13 = ne12*s12;

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_q8_1.ptr, nullptr, nullptr, dst_d, dst->type,
            src0->type == GGML_TYPE_NVFP4 && use_native_fp4 ? src1_scale.ptr : nullptr,
            ne00, ne01, ne1, s01, ne11, s1,
            ne02, ne12, s02, s12, s2,
            ne03, ne13, s03, s13, s3,
            ntj, J_best, fusion_device};
        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    GGML_ASSERT(ne13 == 1);
    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;
    GGML_ASSERT(ne1 == n_expert_used);

    ggml_cuda_pool_alloc<int32_t> ids_src1(ctx.pool(), ne_get_rows);
    ggml_cuda_pool_alloc<int32_t> ids_dst(ctx.pool(), ne_get_rows + J_best-1); // Needs to be padded for unconditional memory access.

    const int ntj = ggml_cuda_mm_ids_n_tiles(ne02, ne_get_rows, J_best);
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tile_spec(ctx.pool(), ntj);

    // gate/up activations are broadcast across experts (ne11 == 1): quantize each token once and
    // scatter to its slots. ids_src1 then holds the inverse map (token slot -> compact row).
    const bool dedup_bcast = src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16 && ne11 == 1 && n_expert_used > 1;

    {
        GGML_ASSERT(ids->nb[0] == ggml_element_size(ids));
        const int si1  = ids->nb[1] / ggml_element_size(ids);
        const int sis1 = nb12 / nb11;

        ggml_cuda_launch_mm_ids_helper((const int32_t *) ids->data, ids_src1.get(), ids_dst.get(), tile_spec.get(),
            ne02, ne12, n_expert_used, ne11, J_best, si1, sis1, /*write_inverse =*/ dedup_bcast, dst_d, ne0, s1, s2, dst->type, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    if (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) {
        constexpr size_t block_bytes = sizeof(block_f32_mmq);
        const int k_vram             = src0->type == GGML_TYPE_F32 ? MMQ_ITER_K_F32 : MMQ_ITER_K_F16;
        GGML_ASSERT(ne00 % k_vram == 0);
        GGML_ASSERT(uintptr_t(src0->data) % 16 == 0);
        GGML_ASSERT(src0->nb[1] % block_bytes == 0);
        GGML_ASSERT(src0->nb[2] % block_bytes == 0);
        GGML_ASSERT(src0->nb[3] % block_bytes == 0);
        const int64_t x_s01 = src0->nb[1] / block_bytes;
        const int64_t x_s02 = src0->nb[2] / block_bytes;
        const int64_t x_s03 = src0->nb[3] / block_bytes;

        const int64_t n_rows_total = ne_get_rows + J_best - 1;
        ggml_cuda_pool_alloc<char> src1_float_tmp(ctx.pool(), n_rows_total * ne10 * ts_src0);
        get_rows_cuda(src1->data, src1->type, ids_src1.get(), src1_float_tmp.get(), src0->type,
            ne10, src1->nb[1], 0, 0, ne_get_rows, 1, 1, sizeof(int32_t), 0, 0, ne10 * ts_src0, 0, 0, stream);
        CUDA_CHECK(cudaGetLastError());
        GGML_ASSERT(uintptr_t(src1_float_tmp.get()) % 16 == 0);

        const mmq_args args = {
            src0_d, src0->type, (const int *) src1_float_tmp.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
            nullptr,
            ne00, ne01, ne_get_rows, x_s01, ne_get_rows, s1,
            ne02,    1, x_s02, 0, s2,
            ne03, ne13, x_s03, 0, s3,
            ntj, J_best, fusion_device, 0, (ne10 / k_vram) * MMQ_TILE_NE_K};

        ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
        return;
    }

    const size_t nbytes_src1_q8_1 = ne12*n_expert_used*ne10_padded * y_block_size/y_values_per_block + src1_q8_1_padding;
    ggml_cuda_pool_alloc<char> src1_q8_1(ctx.pool(), nbytes_src1_q8_1);
    ggml_cuda_pool_alloc<float> src1_scale(ctx.pool());
    if (src0->type == GGML_TYPE_NVFP4 && use_native_fp4) {
        src1_scale.alloc(ne12*n_expert_used + J_best-1); // Needs to be padded for unconditional memory access.
    }

    const int64_t ne11_flat = ne12*n_expert_used;
    const int64_t ne12_flat = 1;
    const int64_t ne13_flat = 1;

    {
        const int64_t s11 = src1->nb[1] / ts_src1;
        const int64_t s12 = src1->nb[2] / ts_src1;
        const int64_t s13 = src1->nb[3] / ts_src1;

        if (use_native_fp4) {
            static constexpr size_t align_float8 = 32;
            const bool use_aligned_float8 = ggml_cuda_is_aligned(src1, align_float8);
            if (dedup_bcast) {
                quantize_scatter_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10,
                                        /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
            } else {
                quantize_mmq_fp4_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src1_scale.ptr, src0->type, use_aligned_float8, ne10, s11, s12, s13,
                                        ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
            }
        } else if (dedup_bcast) {
            quantize_scatter_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10,
                                    /*stride_token=*/s12, ne10_padded, ne12, ne11_flat, n_expert_used, stream);
        } else {
            quantize_mmq_q8_1_cuda(src1->data, src1->type, ids_src1.get(), src1_q8_1.get(), src0->type, ne10, s11, s12, s13,
                                   ne10_padded, ne11_flat, ne12_flat, ne13_flat, stream);
        }
        CUDA_CHECK(cudaGetLastError());
    }

    static_assert(QK_FP4_MMQ == 8 * QK_MXFP4, "QK_FP4_MMQ needs to be 8 * QK_MXFP4");
    const int64_t s12 = use_native_fp4 ? ne11 * ne10_padded * sizeof(block_fp4_mmq) / (QK_FP4_MMQ * sizeof(int)) :
                                         ne11 * ne10_padded * sizeof(block_q8_1) / (QK8_1 * sizeof(int));
    const int64_t s13 = ne12*s12;

    // Note that ne02 is used instead of ne12 because the number of y channels determines the z dimension of the CUDA grid.
    const mmq_args args = {
        src0_d, src0->type, (const int *) src1_q8_1.get(), ids_dst.get(), tile_spec.get(), dst_d, dst->type,
        src1_scale.ptr,
        ne00, ne01, ne_get_rows, s01, ne_get_rows, s1,
        ne02,    1, s02, s12, s2,
        ne03, ne13, s03, s13, s3,
        ntj, J_best, fusion_device, nstages_best};

    if (use_mmq_moe) {
        ggml_cuda_launch_mmq_moe(args, ggml_cuda_info().devices[id].nsm, stream);
        return;
    }
    ggml_cuda_mul_mat_q_switch_type(ctx, args, stream, prec_src1);
}

bool ggml_cuda_should_use_mmq(const ggml_tensor * src0, int cc, int64_t ne11, int64_t n_experts, ggml_prec prec_acc) {
#ifdef GGML_CUDA_FORCE_CUBLAS
    return false;
#endif // GGML_CUDA_FORCE_CUBLAS

    const enum ggml_type type = src0->type;

    if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        constexpr size_t block_bytes = sizeof(block_f32_mmq);
        const int k_vram             = type == GGML_TYPE_F32 ? MMQ_ITER_K_F32 : MMQ_ITER_K_F16;
        if (src0->nb[0] != ggml_type_size(type) ||
                src0->ne[0] % k_vram != 0 ||
                reinterpret_cast<uintptr_t>(src0->data) % 16 != 0 ||
                src0->nb[1] % block_bytes != 0 ||
                src0->nb[2] % block_bytes != 0 ||
                src0->nb[3] % block_bytes != 0) {
            return false;
        }

        // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
        {
            const int    id    = ggml_cuda_get_device();
            const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
            if (smpbo < 48 * 1024) {
                return false;
            }
        }

        const ggml_prec prec_src1    = ggml_cuda_mmq_get_prec_src1(type, GGML_PREC_UNDEFINED, cc);
        const ggml_prec prec_acc_mmq = ggml_cuda_mmq_get_config(type, 8, false, cc, prec_src1, 0).prec_acc;
        if ((prec_acc == GGML_PREC_F32  && prec_acc_mmq != GGML_PREC_F32) ||
            (prec_acc == GGML_PREC_BF16 && prec_acc_mmq == GGML_PREC_F16)) {
            return false;
        }

        if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
            if (n_experts > 0) {
                switch (type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                        return !ampere_mma_available(cc) || ne11 > 128;
                    case GGML_TYPE_F16:
                        return (!volta_mma_available(cc) && !turing_mma_available(cc)) || ne11 > 128;
                    default:
                        GGML_ABORT("fatal error");
                }
            }

            if (cc >= GGML_CUDA_CC_BLACKWELL) {
                return type == GGML_TYPE_F32 && ne11 <= 64;
            }
            if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                return false;
            }
            if (cc >= GGML_CUDA_CC_AMPERE) {
                return (type == GGML_TYPE_F32 || type == GGML_TYPE_BF16) && ne11 <= 128;
            }
            if (cc >= GGML_CUDA_CC_TURING) {
                return type == GGML_TYPE_BF16 && ne11 <= 256;
            }
            if (cc >= GGML_CUDA_CC_VOLTA) {
                if (type == GGML_TYPE_F16) {
                    return ne11 <= 128;
                }
                if (type == GGML_TYPE_BF16) {
                    return ne11 <= 256;
                }
                return false;
            }
            return ne11 <= (type == GGML_TYPE_BF16 ? 256 : 128);
        }

        if (GGML_CUDA_CC_IS_AMD(cc)) {
            if (n_experts > 0) {
                if (GGML_CUDA_CC_IS_CDNA(cc)) {
                    if (GGML_CUDA_CC_IS_CDNA3(cc) && type == GGML_TYPE_BF16) {
                        return true;
                    }
                    return ne11 > 128;
                }
                if (amd_wmma_available(cc)) {
                    return type == GGML_TYPE_F32 || ne11 > 128;
                }
                if (GGML_CUDA_CC_IS_GCN(cc) && type == GGML_TYPE_BF16) {
                    return ne11 <= 256;
                }
                return true;
            }

            if (GGML_CUDA_CC_IS_RDNA4(cc)) {
                return type == GGML_TYPE_F32 || ne11 <= 32;
            }
            if (amd_wmma_available(cc)) {
                if (type == GGML_TYPE_F32) {
                    return true;
                }
                return ne11 <= (type == GGML_TYPE_BF16 ? 256 : 128);
            }
            if (GGML_CUDA_CC_IS_RDNA(cc)) {
                return ne11 <= 128;
            }
            if (GGML_CUDA_CC_IS_CDNA(cc)) {
                return ne11 <= (type == GGML_TYPE_F16 ? 128 : 64);
            }
            if (GGML_CUDA_CC_IS_GCN(cc)) {
                if (type == GGML_TYPE_F16) {
                    return ne11 <= 512;
                }
                return ne11 <= (type == GGML_TYPE_BF16 ? 32 : 16);
            }
            return false;
        }

        return false;
    }

    bool mmq_supported;

    switch (type) {
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
// -------------------------------------------------
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
// -------------------------------------------------
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_IQ4_NL:
// -------------------------------------------------
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            mmq_supported = true;
            break;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
            // MMQ configs exist for NVIDIA only.
            mmq_supported = !GGML_CUDA_CC_IS_AMD(cc);
            break;
        default:
            mmq_supported = false;
            break;
    }

    if (!mmq_supported) {
        return false;
    }

    // MMQ tiles require at least 48 KiB per-block shared memory; fall back to BLAS otherwise.
    {
        const int    id    = ggml_cuda_get_device();
        const size_t smpbo = ggml_cuda_info().devices[id].smpbo;
        if (smpbo < 48 * 1024) {
            return false;
        }
    }

    // sm_80: MMQ saturates earlier than cuBLAS.
    if (cc == GGML_CUDA_CC_AMPERE && n_experts == 0) {
        switch (type) {
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_TQ1_0:
                return ne11 < 192;
            case GGML_TYPE_Q1_0:
                return ne11 < 512;
            case GGML_TYPE_Q2_0:
            case GGML_TYPE_Q4_0:
            case GGML_TYPE_Q4_1:
            case GGML_TYPE_Q5_0:
            case GGML_TYPE_Q5_1:
            case GGML_TYPE_Q3_K:
            case GGML_TYPE_Q4_K:
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ4_XS:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_TQ2_0:
                return ne11 < 384;
            default:
                return ne11 < 256;
        }
    }

    if (turing_mma_available(cc)) {
        return true;
    }

    if (ggml_cuda_highest_compiled_arch(cc) < GGML_CUDA_CC_DP4A) {
        // for MoE, mmq is faster even without native dp4a
        // TODO: check if cards older than pascal might benefit from this as well
        return cc >= GGML_CUDA_CC_PASCAL && n_experts > 0;
    }

#ifdef GGML_CUDA_FORCE_MMQ
    return true;
#endif //GGML_CUDA_FORCE_MMQ

    if (GGML_CUDA_CC_IS_NVIDIA(cc)) {
        return !fp16_mma_hardware_available(cc) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE || n_experts > 0;
    }

    if (amd_mfma_available(cc)) {
        // As of ROCM 7.0 rocblas/tensile performs very poorly on CDNA3 and hipblaslt (via ROCBLAS_USE_HIPBLASLT)
        // performs better but is currently suffering from a crash on this architecture.
        // TODO: Revisit when hipblaslt is fixed on CDNA3
        if (GGML_CUDA_CC_IS_CDNA3(cc)) {
            return true;
        }
        if (n_experts > 64 || ne11 <= 128) {
            return true;
        }
        if (type == GGML_TYPE_Q4_0 || type == GGML_TYPE_Q4_1 || type == GGML_TYPE_Q5_0 || type == GGML_TYPE_Q5_1) {
            return true;
        }
        if (ne11 <= 256 && (type == GGML_TYPE_Q2_K || type == GGML_TYPE_Q3_K || type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_IQ2_XS || type == GGML_TYPE_IQ2_S)) {
            return true;
        }
        return false;
    }

    if (amd_wmma_available(cc)) {
        if (GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc)) {
            // High expert counts are almost always better on MMQ due to
            //     the synchronization overhead in the cuBLAS/hipBLAS path:
            // https://github.com/ggml-org/llama.cpp/pull/18202
            if (n_experts >= 64) {
                return true;
            }

            // For some quantization types MMQ can have lower peak TOPS than hipBLAS
            //     so it's only faster for sufficiently small batch sizes:
            switch (type) {
                case GGML_TYPE_Q6_K:
                    return ne11 <= (GGML_CUDA_CC_IS_RDNA3_0(cc) ? 128 : 256);
                case GGML_TYPE_IQ2_XS:
                case GGML_TYPE_IQ2_S:
                    return GGML_CUDA_CC_IS_RDNA3_5(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || ne11 <= 128;
                default:
                    return true;
            }
        }

        // For RDNA4 MMQ is consistently faster than dequantization + hipBLAS:
        // https://github.com/ggml-org/llama.cpp/pull/18537#issuecomment-3706422301
        return true;
    }

    // gfx900 (Vega 10), gfx909, and gfx90c lack native dp4a, losing to dequant + hipBLAS
    // for dense matrices; keep MMQ only for MoE, where the
    // hipBLAS path is much slower.
    if (cc == GGML_CUDA_CC_VEGA || GGML_CUDA_CC_IS_GCN_APU(cc)) {
        return n_experts > 0;
    }

    // MUSA: the MMQ kernels compute wrong values on PH1 (MTT S5000).
    if (cc == GGML_CUDA_CC_PH1) {
        return false;
    }

    return (!GGML_CUDA_CC_IS_CDNA(cc)) || ne11 < MMQ_DP4A_MAX_BATCH_SIZE;
}

bool ggml_cuda_mmq_fusion_is_efficient(
        const ggml_type type, const ggml_prec prec_requested, const int64_t nrows_x, const int64_t ncols, const int64_t nchannels, const int device) {
    const int    cc    = ggml_cuda_info().devices[device].cc;
    const int    nsm   = ggml_cuda_info().devices[device].nsm;
    const size_t smpbo = ggml_cuda_info().devices[device].smpbo;

    // Same tile width as ggml_cuda_mul_mat_q; the fused kernel has no fallback and writes I/2 output rows per tile.
    const bool      fallback  = false;
    const ggml_prec prec_src1 = ggml_cuda_mmq_get_prec_src1(type, prec_requested, cc);
    const int       J_best    = ggml_cuda_mmq_get_J_best(type, ncols, fallback, cc, smpbo, prec_src1);
    if (J_best == 0) {
        return false;
    }
    const int64_t nrows_tile = ggml_cuda_mmq_get_config(type, J_best, fallback, cc, prec_src1, 0).I / 2;
    const int64_t ntiles     = (ncols + J_best - 1)/J_best * ((nrows_x + nrows_tile - 1)/nrows_tile) * nchannels;
    // Same condition as launch_mul_mat_q uses to run the stream-k kernel with one block per tile.
    const int64_t tiles_nwaves             = (ntiles + nsm - 1) / nsm;
    const int64_t tiles_efficiency_percent = 100 * ntiles / (nsm*tiles_nwaves);
    return tiles_efficiency_percent >= 90;
}
