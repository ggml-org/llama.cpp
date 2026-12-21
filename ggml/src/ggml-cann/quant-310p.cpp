#include "quant-310p.h"

#ifdef ASCEND_310P

#include "common.h"

#ifdef GGML_CANN_QUANT_310P
#include "aclnn_ops.h"
#include "aclrtlaunch_quant_310p.h"
#include "quant-310p-layout.h"

#include <aclnnop/aclnn_cast.h>
#include <aclnnop/aclnn_mm.h>
#include <aclnnop/aclnn_mul.h>

#include <algorithm>
#include <cstring>
#endif

#ifdef GGML_CANN_QUANT_310P_CUBE
#include "aclrtlaunch_quant_310p_convert.h"
#include <aclnnop/aclnn_gather_v2.h>
#include <aclnnop/aclnn_quant_matmul_weight_nz.h>
#include <aclnnop/aclnn_zero.h>
#endif

bool ggml_cann_quant_310p_raw_weight(const ggml_tensor * weight) {
    switch (weight->type) {
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_Q8_1:
        case GGML_TYPE_Q8_K:
            return true;
        default:
            return false;
    }
}

bool ggml_cann_quant_310p_weight_only_weight(const ggml_tensor * weight) {
#ifdef GGML_CANN_QUANT_310P
    static const bool enabled = false; // W8A8 default on => weight-only off
    return enabled && weight->view_src == nullptr && ggml_is_contiguous(weight) &&
           (weight->type == GGML_TYPE_Q4_0 || weight->type == GGML_TYPE_Q8_0 ||
            (ggml_cann_quant_310p_raw_weight(weight) && ggml_cann_quant_310p_weight_only_channel())) &&
           weight->ne[0] > 0 && weight->ne[0] <= 65504 && weight->ne[0] % cann_quant_wo_k == 0 &&
           weight->ne[1] > 0 && weight->ne[1] <= cann_quant_max_cols && weight->ne[1] % 16 == 0 &&
           (weight->ne[1] <= cann_quant_cube_max_cols || ggml_cann_quant_310p_weight_only_channel()) &&
           weight->ne[2] == 1 && weight->ne[3] == 1;
#else
    GGML_UNUSED(weight);
    return false;
#endif
}

bool ggml_cann_quant_310p_weight_only_channel() {
    static const bool enabled = true; // per-channel scales default on
    return enabled;
}

int ggml_cann_quant_310p_weight_only_cols(const ggml_tensor * weight) {
#ifdef GGML_CANN_QUANT_310P
    const bool wide = weight->ne[1] > cann_quant_cube_max_cols || weight->type == GGML_TYPE_Q8_0 ||
                      (ggml_cann_quant_310p_raw_weight(weight) && weight->type != GGML_TYPE_Q6_K);
    if (wide && weight->ne[1] >= 1024 && ggml_cann_quant_310p_weight_only_channel()) {
        if (weight->ne[1] >= 8192) {
            return cann_quant_wo_q8_wide_cols;
        }
        return cann_quant_wo_q8_cols;
    }
    return cann_quant_wo_cols;
#else
    GGML_UNUSED(weight);
    return 0;
#endif
}

#ifdef GGML_CANN_QUANT_310P
static bool ggml_cann_quant_310p_dense_shape(const ggml_tensor * dst) {
    const auto * input = dst->src[1];
    return dst->op == GGML_OP_MUL_MAT && dst->src[0]->ne[2] == 1 &&
           input->ne[2] == 1 && input->ne[3] == 1 && input->ne[1] <= 65520;
}
#endif

bool ggml_cann_quant_310p_supports(const ggml_tensor * dst) {
#ifdef GGML_CANN_QUANT_310P
    const ggml_tensor * weight = dst->src[0];
    const ggml_tensor * input = dst->src[1];
    const bool raw_weight = ggml_cann_quant_310p_raw_weight(weight);
    if ((weight->type != GGML_TYPE_Q4_0 && weight->type != GGML_TYPE_Q8_0 && !raw_weight) ||
            weight->view_src != nullptr || !ggml_is_contiguous(weight) || ggml_is_empty(weight) ||
            ggml_is_empty(input) || dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (raw_weight) {
        bool packed = ggml_cann_quant_310p_weight_only_weight(weight);
#ifdef GGML_CANN_QUANT_310P_CUBE
        packed |= ggml_cann_quant_310p_cube_weight(weight);
#endif
        return (input->type == GGML_TYPE_F32 || input->type == GGML_TYPE_F16) &&
               ggml_is_contiguous(input) && ggml_cann_quant_310p_dense_shape(dst) && packed;
    }
    if (dst->op == GGML_OP_GET_ROWS) {
        return input->type == GGML_TYPE_I32 && input->nb[0] == sizeof(int32_t);
    }
    if ((input->type != GGML_TYPE_F32 && input->type != GGML_TYPE_F16) ||
            !ggml_is_contiguous(input) || weight->ne[1] % 8 != 0) {
        return false;
    }
    if (dst->op == GGML_OP_MUL_MAT_ID) {
        const ggml_tensor * ids = dst->src[2];
        return ids->type == GGML_TYPE_I32 && ids->nb[0] == sizeof(int32_t);
    }
    return dst->op == GGML_OP_MUL_MAT;
#else
    GGML_UNUSED(dst);
    return false;
#endif
}

#ifdef GGML_CANN_QUANT_310P
static void * ggml_cann_quant_310p_tiling(ggml_backend_cann_context & ctx, const cann_quant_tiling & p) {
    constexpr size_t slot_size = 128;
    constexpr size_t slot_count = 512;
    aclrtStream stream = ctx.stream();
    if (ctx.quant_tiling_host == nullptr) {
        ACL_CHECK(aclrtMallocHost(&ctx.quant_tiling_host, slot_size * slot_count));
        ACL_CHECK(aclrtMalloc(&ctx.quant_tiling_device.cache, slot_size * slot_count, ACL_MEM_MALLOC_HUGE_FIRST));
    }
    if (ctx.quant_tiling_slot == slot_count) {
        ACL_CHECK(aclrtSynchronizeStream(stream));
        ctx.quant_tiling_slot = 0;
    }
    const size_t offset = ctx.quant_tiling_slot++ * slot_size;
    auto * host = static_cast<char *>(ctx.quant_tiling_host) + offset;
    auto * device = static_cast<char *>(ctx.quant_tiling_device.cache) + offset;
    std::memcpy(host, &p, sizeof(p));
    ACL_CHECK(aclrtMemcpyAsync(device, slot_size, host, sizeof(p), ACL_MEMCPY_HOST_TO_DEVICE, stream));
    return device;
}

bool ggml_cann_rope_310p(ggml_backend_cann_context & ctx, ggml_tensor * dst, bool is_neox) {
    const auto * input = dst->src[0];
    if (input->ne[0] > 2048 || input->ne[0] % 16 != 0 ||
        !ggml_is_contiguous(input) || !ggml_is_contiguous(dst)) {
        return false;
    }
    cann_quant_tiling p = {};
    p.op = CANN_QUANT_ROPE;
    p.k = input->ne[0];
    p.n = input->ne[1];
    p.tokens = input->ne[2];
    p.batches = input->ne[3];
    p.rope_neox = is_neox;
    p.input_half = input->type == GGML_TYPE_F16;
    void * device = ggml_cann_quant_310p_tiling(ctx, p);
    ACL_CHECK(aclrtlaunch_quant_310p(std::min<int64_t>(8, p.n * p.tokens * p.batches), ctx.stream(),
                                   ctx.rope_cache.cos_cache, input->data, ctx.rope_cache.sin_cache, dst->data, device));
    return true;
}

static bool quant_310p_weight_only(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    const auto * weight = dst->src[0];
    const auto * input = dst->src[1];
    if (!ggml_cann_quant_310p_dense_shape(dst) || !ggml_cann_quant_310p_weight_only_weight(weight)) {
        return false;
    }

    const auto layout = cann_quant_layout(weight->ne[0], weight->type == GGML_TYPE_Q4_0 ? 4 : 8);
    cann_quant_tiling p = {};
    p.op = CANN_QUANT_WEIGHT_ONLY;
    p.k = weight->ne[0];
    p.n = weight->ne[1];
    p.tokens = input->ne[1];
    p.weight_stride = ggml_cann_quant_310p_raw_weight(weight) ? ggml_row_size(weight->type, p.k) : layout.stride;
    p.input_half = input->type == GGML_TYPE_F16;
    p.weight_only_channel = ggml_cann_quant_310p_weight_only_channel();
    p.weight_tile = ggml_cann_quant_310p_weight_only_cols(weight);

    constexpr size_t elem = sizeof(ggml_fp16_t);
    constexpr size_t unpack_limit = 128ull << 20;
    const int64_t cols = p.n;
    const size_t weight_bytes = cols * p.k * elem;
    const bool wide = cols > cann_quant_cube_max_cols;
    if (p.tokens >= 128 && (weight_bytes <= unpack_limit || wide)) {
        const int64_t tile = wide ? std::min<int64_t>(cann_quant_cube_tile_cols(cols),
                    unpack_limit / (p.k * elem) / p.weight_tile * p.weight_tile) : cols;
        auto * packed = static_cast<char *>(weight->data) + cols * p.weight_stride;
        const size_t packed_stride = p.k + p.k / 16 * elem;
        const size_t scale_elem = p.weight_only_channel ? sizeof(float) : 0;
        ggml_cann_pool_alloc unpacked(ctx.pool(), tile * (p.k * elem + scale_elem));
        p.op = CANN_QUANT_WEIGHT_ONLY_DEQUANTIZE;
        p.weight_stride = 0;
        auto x = ggml_cann_create_tensor(input, nullptr, nullptr, 2);
        for (int64_t col = 0; col < cols; col += tile) {
            p.n = std::min(tile, cols - col);
            void * device = ggml_cann_quant_310p_tiling(ctx, p);
            ACL_CHECK(aclrtlaunch_quant_310p(8, ctx.stream(), packed + col * packed_stride,
                                           input->data, input->data, unpacked.get(), device));
            int64_t ne[] = { p.n, p.k };
            size_t nb[] = { size_t(p.k) * elem, elem };
            auto w = ggml_cann_create_tensor(unpacked.get(), ACL_FLOAT16, elem, ne, nb, 2, ACL_FORMAT_FRACTAL_NZ);
            int64_t y_ne[] = { p.n, p.tokens };
            auto y = ggml_cann_create_tensor(dst, y_ne, dst->nb, 2, ACL_FORMAT_ND, col * sizeof(float));
            GGML_CANN_CALL_ACLNN_OP(ctx, Mm, x.get(), w.get(), y.get(), 2);
            if (p.weight_only_channel) {
                int64_t scale_ne[] = { p.n, 1 };
                size_t scale_nb[] = { sizeof(float), size_t(p.n) * sizeof(float) };
                auto scale = ggml_cann_create_tensor(static_cast<char *>(unpacked.get()) + p.n * p.k * elem,
                                                     ACL_FLOAT, sizeof(float), scale_ne, scale_nb, 2);
                GGML_CANN_CALL_ACLNN_OP(ctx, InplaceMul, y.get(), scale.get());
            }
        }
        return true;
    }

    void * activation = input->data;
    ggml_cann_pool_alloc cast;
    if (p.tokens > 1) {
        const int64_t padded = GGML_PAD(p.tokens, 16);
        activation = cast.alloc(ctx.pool(), padded * p.k * sizeof(ggml_fp16_t));
        p.op = CANN_QUANT_WEIGHT_ONLY_ACTIVATE;
        void * device = ggml_cann_quant_310p_tiling(ctx, p);
        ACL_CHECK(aclrtlaunch_quant_310p(8, ctx.stream(), input->data, input->data, input->data, activation, device));
        p.op = CANN_QUANT_WEIGHT_ONLY;
    } else if (!p.input_half && p.k > cann_quant_wo_decode_cache_k) {
        constexpr size_t elem = sizeof(ggml_fp16_t);
        const int64_t count = ggml_nelements(input);
        activation = cast.alloc(ctx.pool(), count * elem);
        int64_t ne[] = { count };
        size_t nb[] = { elem };
        size_t input_nb[] = { sizeof(float) };
        auto target = ggml_cann_create_tensor(activation, ACL_FLOAT16, elem, ne, nb, 1);
        auto source_flat = ggml_cann_create_tensor(input->data, ACL_FLOAT, sizeof(float), ne, input_nb, 1);
        GGML_CANN_CALL_ACLNN_OP(ctx, Cast, source_flat.get(), ACL_FLOAT16, target.get());
    }
    const int32_t rows = p.weight_tile == cann_quant_wo_q8_wide_cols ? cann_quant_wo_q8_rows : cann_quant_wo_rows;
    const int64_t tasks = ((p.n + p.weight_tile - 1) / p.weight_tile) * ((p.tokens + rows - 1) / rows);
    void * device = ggml_cann_quant_310p_tiling(ctx, p);
    ACL_CHECK(aclrtlaunch_quant_310p(std::min<int64_t>(8, tasks), ctx.stream(), weight->data, activation, activation,
                                   dst->data, device));
    return true;
}
#endif

#ifdef GGML_CANN_QUANT_310P_CUBE
bool ggml_cann_quant_310p_cube_weight(const ggml_tensor * weight) {
    static const bool enabled = true; // W8A8 default on
    return enabled && weight->view_src == nullptr && ggml_is_contiguous(weight) &&
           (weight->type == GGML_TYPE_Q4_0 || weight->type == GGML_TYPE_Q8_0 ||
            (ggml_cann_quant_310p_raw_weight(weight) && weight->ne[2] == 1)) &&
           weight->ne[0] > 0 && weight->ne[0] <= 65504 &&
           weight->ne[1] > 0 && weight->ne[1] <= cann_quant_max_cols && weight->ne[1] % 16 == 0 &&
           (weight->ne[1] <= cann_quant_cube_max_cols || weight->ne[2] == 1) &&
           weight->ne[3] == 1;
}

static acl_tensor_ptr quant_310p_matrix(void * data, aclDataType type, size_t size, int64_t cols, int64_t rows) {
    int64_t ne[] = { cols, rows };
    size_t nb[] = { size, size * cols };
    return ggml_cann_create_tensor(data, type, size, ne, nb, 2);
}

static bool quant_310p_cube_mm(ggml_backend_cann_context & ctx, const ggml_tensor * weight, int64_t expert,
                              void * input, void * output, int64_t rows, int64_t col = 0) {
    const int64_t k = weight->ne[0];
    const int64_t cols = weight->ne[1];
    const int64_t n = cann_quant_cube_cols(std::min(cann_quant_cube_tile_cols(cols), cols - col));
    const int64_t packed_cols = cann_quant_cube_packed_cols(cols);
    const int64_t offset = expert * packed_cols + col;
    const auto layout = cann_quant_layout(k, weight->type == GGML_TYPE_Q4_0 ? 4 : 8);
    const int64_t nrows = ggml_nrows(weight);
    const size_t stride = ggml_cann_quant_310p_raw_weight(weight) ? ggml_row_size(weight->type, k) : layout.stride;
    auto * nz = static_cast<char *>(weight->data) + nrows * stride;
    int64_t w_dims[] = { n, k };
    int64_t w_strides[] = { k, 1 };
    int64_t w_storage[] = { k / 32, n / 16, 16, 32 };
    acl_tensor_ptr w(aclCreateTensor(w_dims, 2, ACL_INT8, w_strides, 0, ACL_FORMAT_FRACTAL_NZ,
                                     w_storage, 4, nz + offset * k));
    int64_t scale_ne[] = { n };
    size_t scale_nb[] = { sizeof(uint64_t) };
    auto scale = ggml_cann_create_tensor(nz + packed_cols * k * weight->ne[2] + offset * sizeof(uint64_t),
                                         ACL_INT64, sizeof(uint64_t), scale_ne, scale_nb, 1);
    auto x = quant_310p_matrix(input, ACL_INT8, 1, k, rows);
    auto y = quant_310p_matrix(output, ACL_FLOAT16, sizeof(ggml_fp16_t), n, rows);
    uint64_t size = 0;
    aclOpExecutor * executor = nullptr;
    const auto status = aclnnQuantMatmulWeightNzGetWorkspaceSize(x.get(), w.get(), nullptr, scale.get(),
        nullptr, nullptr, nullptr, nullptr, nullptr, false, true, 0, y.get(), &size, &executor);
    if (status != ACL_SUCCESS) {
        return false;
    }
    ggml_cann_pool_alloc workspace(ctx.pool());
    if (size > 0) {
        workspace.alloc(size);
    }
    ACL_CHECK(aclnnQuantMatmulWeightNz(workspace.get(), size, executor, ctx.stream()));
    return true;
}

static void quant_310p_convert(ggml_backend_cann_context & ctx, cann_quant_tiling & p, int32_t op,
                               void * input, void * scales, void * output) {
    p.op = op;
    void * device = ggml_cann_quant_310p_tiling(ctx, p);
    const int64_t tasks = op == CANN_QUANT_CUBE_RESCALE && p.tokens < 8
        ? p.tokens * ((p.n + cann_quant_tile_k - 1) / cann_quant_tile_k) : p.tokens;
    ACL_CHECK(aclrtlaunch_quant_310p_convert(std::min<int64_t>(8, tasks), ctx.stream(),
                                            input, scales, output, device));
}

static acl_tensor_ptr quant_310p_indices(void * data, int64_t count) {
    int64_t ne[] = { count };
    size_t nb[] = { sizeof(int32_t) };
    return ggml_cann_create_tensor(data, ACL_INT32, sizeof(int32_t), ne, nb, 1);
}

static bool quant_310p_cube_moe(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * weight = dst->src[0];
    const ggml_tensor * input = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const int64_t experts = weight->ne[2];
    const int64_t slots = ggml_nelements(ids);
    const int64_t input_rows = input->ne[1] * input->ne[2];
    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    if (ids->ne[1] < 16 || n > cann_quant_cube_max_cols || slots >= INT32_MAX || input_rows >= INT32_MAX ||
            experts >= INT32_MAX) {
        return false;
    }

    std::vector<char> read_ids(ggml_nbytes(ids));
    std::vector<int32_t> expert_ids(slots);
    std::vector<int32_t> ends(experts + 1, 0);
    ACL_CHECK(aclrtSynchronizeStream(ctx.stream()));
    ACL_CHECK(aclrtMemcpy(read_ids.data(), read_ids.size(), ids->data, read_ids.size(), ACL_MEMCPY_DEVICE_TO_HOST));
    for (int64_t s = 0; s < slots; ++s) {
        const int64_t offset = (s / ids->ne[0]) * ids->nb[1] + (s % ids->ne[0]) * sizeof(int32_t);
        int32_t expert;
        std::memcpy(&expert, read_ids.data() + offset, sizeof(expert));
        expert_ids[s] = expert;
        if (expert >= 0 && expert < experts) {
            ++ends[expert + 1];
        }
    }
    for (int64_t e = 1; e <= experts; ++e) {
        ends[e] += ends[e - 1];
    }
    const int64_t active = ends.back();
    if (active == 0) {
        auto out = ggml_cann_create_tensor(dst);
        GGML_CANN_CALL_ACLNN_OP(ctx, InplaceZero, out.get());
        return true;
    }

    std::vector<int32_t> next = ends;
    std::vector<int32_t> sorted(active);
    std::vector<int32_t> inverse(slots);
    for (int64_t s = 0; s < slots; ++s) {
        const int32_t expert = expert_ids[s];
        if (expert < 0 || expert >= experts) {
            inverse[s] = active;
        } else {
            const int32_t index = next[expert]++;
            sorted[index] = s / ids->ne[0] * input->ne[1] + (s % ids->ne[0]) % input->ne[1];
            inverse[s] = index;
        }
    }

    const size_t sorted_bytes = sorted.size() * sizeof(int32_t);
    const size_t inverse_bytes = inverse.size() * sizeof(int32_t);
    ggml_cann_pool_alloc sorted_ids(ctx.pool(), sorted_bytes);
    ggml_cann_pool_alloc inverse_ids(ctx.pool(), inverse_bytes);
    ACL_CHECK(aclrtMemcpy(sorted_ids.get(), sorted_bytes, sorted.data(), sorted_bytes, ACL_MEMCPY_HOST_TO_DEVICE));
    ACL_CHECK(aclrtMemcpy(inverse_ids.get(), inverse_bytes, inverse.data(), inverse_bytes, ACL_MEMCPY_HOST_TO_DEVICE));

    const size_t elem = ggml_element_size(input);
    const auto dtype = ggml_cann_type_mapping(input->type);
    ggml_cann_pool_alloc gathered(ctx.pool(), active * k * elem);
    auto mapping = quant_310p_indices(sorted_ids.get(), active);
    auto src = quant_310p_matrix(input->data, dtype, elem, k, input_rows);
    auto ordered = quant_310p_matrix(gathered.get(), dtype, elem, k, active);
    GGML_CANN_CALL_ACLNN_OP(ctx, GatherV2, src.get(), 0, mapping.get(), ordered.get());

    cann_quant_tiling p = {};
    p.k = k;
    p.n = n;
    p.cube_cols = cann_quant_cube_cols(n);
    p.output_row_stride = n;
    p.tokens = active;
    p.input_half = input->type == GGML_TYPE_F16;
    ggml_cann_pool_alloc act(ctx.pool(), active * k);
    ggml_cann_pool_alloc scale(ctx.pool(), active * 32);
    ggml_cann_pool_alloc out_half(ctx.pool(), active * p.cube_cols * sizeof(ggml_fp16_t));
    ggml_cann_pool_alloc out(ctx.pool(), (active + 1) * n * sizeof(float));
    quant_310p_convert(ctx, p, CANN_QUANT_CUBE_ACTIVATE, gathered.get(), scale.get(), act.get());
    for (int64_t e = 0; e < experts; ++e) {
        const int64_t count = ends[e + 1] - ends[e];
        if (count != 0 && !quant_310p_cube_mm(ctx, weight, e,
                static_cast<char *>(act.get()) + ends[e] * k,
                static_cast<ggml_fp16_t *>(out_half.get()) + ends[e] * p.cube_cols, count)) {
            return false;
        }
    }
    quant_310p_convert(ctx, p, CANN_QUANT_CUBE_RESCALE, out_half.get(), scale.get(), out.get());

    auto zero = quant_310p_matrix(static_cast<float *>(out.get()) + active * n, ACL_FLOAT, sizeof(float), n, 1);
    GGML_CANN_CALL_ACLNN_OP(ctx, InplaceZero, zero.get());
    auto original = quant_310p_indices(inverse_ids.get(), slots);
    auto result = quant_310p_matrix(out.get(), ACL_FLOAT, sizeof(float), n, active + 1);
    auto dest = quant_310p_matrix(dst->data, ACL_FLOAT, sizeof(float), n, slots);
    GGML_CANN_CALL_ACLNN_OP(ctx, GatherV2, result.get(), 0, original.get(), dest.get());
    return true;
}

static bool ggml_cann_quant_310p_cube(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * weight = dst->src[0];
    const ggml_tensor * input = dst->src[1];
    if (dst->op == GGML_OP_MUL_MAT_ID && ggml_cann_quant_310p_cube_weight(weight)) {
        return quant_310p_cube_moe(ctx, dst);
    }
    if (dst->op != GGML_OP_MUL_MAT || weight->ne[2] != 1 || input->ne[2] != 1 || input->ne[3] != 1 ||
            !ggml_cann_quant_310p_cube_weight(weight)) {
        return false;
    }

    cann_quant_tiling p = {};
    p.k = weight->ne[0];
    const int64_t cols = weight->ne[1];
    const int64_t tile = cann_quant_cube_tile_cols(cols);
    p.output_row_stride = cols;
    p.tokens = input->ne[1];
    p.input_half = input->type == GGML_TYPE_F16;
    const int64_t act_size = ggml_nelements(input);
    const int64_t size = act_size + p.tokens * 32;
    auto & activation = ctx.quant_activation;
    if (activation.size < size) {
        if (activation.cache != nullptr) {
            ACL_CHECK(aclrtSynchronizeStream(ctx.stream()));
            ACL_CHECK(aclrtFree(activation.cache));
        }
        activation.size = size;
        ACL_CHECK(aclrtMalloc(&activation.cache, size, ACL_MEM_MALLOC_HUGE_FIRST));
        ctx.quant_activation_input = nullptr;
    }
    void * scale = static_cast<char *>(activation.cache) + act_size;
    if (ctx.quant_activation_input != input) {
        quant_310p_convert(ctx, p, CANN_QUANT_CUBE_ACTIVATE, input->data, scale, activation.cache);
        ctx.quant_activation_input = input;
    }
    ggml_cann_pool_alloc out(ctx.pool(), p.tokens * cann_quant_cube_cols(tile) * sizeof(ggml_fp16_t));
    for (int64_t col = 0; col < cols; col += tile) {
        p.n = std::min(tile, cols - col);
        p.cube_cols = cann_quant_cube_cols(p.n);
        if (!quant_310p_cube_mm(ctx, weight, 0, activation.cache, out.get(), p.tokens, col)) {
            return false;
        }
        quant_310p_convert(ctx, p, CANN_QUANT_CUBE_RESCALE, out.get(), scale,
                           static_cast<float *>(dst->data) + col);
    }
    return true;
}
#endif
void ggml_cann_quant_310p(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
#ifdef GGML_CANN_QUANT_310P
    GGML_ASSERT(ggml_cann_quant_310p_supports(dst));
#ifdef GGML_CANN_QUANT_310P_CUBE
    if (ggml_cann_quant_310p_cube(ctx, dst)) {
        return;
    }
#endif
    if (quant_310p_weight_only(ctx, dst)) {
        return;
    }

    const ggml_tensor * weight = dst->src[0];
    GGML_ASSERT(!ggml_cann_quant_310p_raw_weight(weight) && "CANN rejected the packed quantized matrix");
    const ggml_tensor * input = dst->src[1];
    const ggml_tensor * ids = dst->src[2];
    const int32_t bits = weight->type == GGML_TYPE_Q4_0 ? 4 : 8;
    const auto layout = cann_quant_layout(weight->ne[0], bits);
    cann_quant_tiling p = {};
    p.k = weight->ne[0];
    p.n = weight->ne[1];
    p.weight_stride = layout.stride;
    p.scale_offset = layout.scale_offset;
    p.weight_batches_2 = weight->ne[2];
    p.bits = bits;
    p.input_half = input->type == GGML_TYPE_F16;

    int64_t tasks;
    if (dst->op == GGML_OP_GET_ROWS) {
        ids = input;
        p.op = CANN_QUANT_GET_ROWS;
        p.batches = weight->ne[2] * weight->ne[3];
        p.tokens = ids->ne[0];
        p.index_stride_2 = ids->nb[2] / sizeof(int32_t);
        tasks = p.batches * p.tokens * ((p.k + cann_quant_tile_k - 1) / cann_quant_tile_k);
    } else if (dst->op == GGML_OP_MUL_MAT_ID) {
        p.op = CANN_QUANT_MUL_MAT_ID;
        p.tokens = ids->ne[0];
        p.batches = ids->ne[1];
        p.input_rows = input->ne[1];
        tasks = p.batches * p.tokens * ((p.n + cann_quant_tile_rows - 1) / cann_quant_tile_rows);
    } else {
        p.op = CANN_QUANT_MUL_MAT;
        p.batches = input->ne[2] * input->ne[3];
        p.tokens = input->ne[1];
        p.input_batches_2 = input->ne[2];
        p.broadcast_2 = input->ne[2] / weight->ne[2];
        p.broadcast_3 = input->ne[3] / weight->ne[3];
        const int64_t token_tiles = (p.tokens + cann_quant_tile_tokens - 1) / cann_quant_tile_tokens;
        tasks = p.batches * token_tiles * ((p.n + cann_quant_tile_rows - 1) / cann_quant_tile_rows);
    }
    if (ids != nullptr) {
        p.index_stride_1 = ids->nb[1] / sizeof(int32_t);
    }

    void * device = ggml_cann_quant_310p_tiling(ctx, p);
    aclrtStream stream = ctx.stream();
    const uint32_t blocks = std::min<int64_t>(8, tasks);
    ACL_CHECK(aclrtlaunch_quant_310p(blocks, stream, weight->data, input->data, ids ? ids->data : input->data,
                                   dst->data, device));
#else
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("310P quantized operators require AscendC");
#endif
}

#endif
