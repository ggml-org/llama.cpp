#include "ggml.h"
#include "ggml-backend-impl.h"
#include "utils.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>

zdnn_data_types ggml_zdnn_type_mapping(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
            return FP32;
        case GGML_TYPE_F16:
            return FP16;
        case GGML_TYPE_BF16:
            return BFLOAT;
        case GGML_TYPE_I8:
            return INT8;
        case GGML_TYPE_I32:
            return INT32;
        default:
            GGML_ABORT("%s: fatal: unable to determine zTensor data type",
                       __func__);
            break;
    }
}

void ggml_zdnn_create_tensor(zdnn_tensor_desc  & pre_tfm_desc,
                             zdnn_tensor_desc  & tfm_desc,
                             zdnn_ztensor      & ztensor,
                       const ggml_tensor       * src,
                       const int64_t           * ne,
                       const zdnn_data_layouts   layout) {
    zdnn_init_pre_transformed_desc(
        layout,
        ggml_zdnn_type_mapping(src->type),
        &pre_tfm_desc,
        ne[3], ne[2], ne[1], ne[0]
    );

    ZDNN_CHECK(zdnn_generate_transformed_desc(&pre_tfm_desc, &tfm_desc));
    ZDNN_CHECK(zdnn_init_ztensor_with_malloc(&pre_tfm_desc, &tfm_desc, &ztensor));
}

void ggml_zdnn_load_tensor(zdnn_ztensor & ztensor, void * buffer) {
    ZDNN_CHECK(zdnn_transform_ztensor(&ztensor, buffer));
}

// size of the groups along ne0 that get their own scale, or 0 for one scale per row
// the groups are spread evenly over ne0 and rounded up to 128 values, the last group is zero padded
int64_t ggml_zdnn_q_group_size(const ggml_tensor * tensor) {
    // benchmarked on Llama-3.2-1B and Qwen2.5-1.5B Q8_0 with the channel scales:
    // 2048 is 15-18% faster than 1024, and 1024 lowers the KL divergence to the CPU by 13-19%
    // GGML_ZDNN_HIGH_PREC=1 selects 1024 for users that want the lower loss
    // always re-measure with different models to see if different sizes need a dispatching logic
    static const bool high_prec = std::getenv("GGML_ZDNN_HIGH_PREC") != nullptr &&
                                  std::atoi(std::getenv("GGML_ZDNN_HIGH_PREC")) != 0;
    const int64_t group_size_max = high_prec ? 1024 : 2048;

    const int64_t ne0 = tensor->ne[0];
    if (ne0 <= group_size_max) {
        return 0;
    }

    const int64_t n_groups = (ne0 + group_size_max - 1) / group_size_max;
    return GGML_PAD((ne0 + n_groups - 1) / n_groups, 128);
}

void ggml_zdnn_alloc_ztensor(ggml_backend_zdnn_buffer * buffer) {
    if (buffer->ztensor.buffer == nullptr) {
        ZDNN_CHECK(zdnn_allochelper_ztensor(&buffer->ztensor));
    }
}

void ggml_zdnn_load_tensor_q(ggml_backend_zdnn_buffer * buffer, const ggml_tensor * tensor) {
    ggml_zdnn_alloc_ztensor(buffer);

    const int64_t ne0 = tensor->ne[0];
    const int64_t ne1 = tensor->ne[1];
    const int64_t ne2 = tensor->ne[2];

    const ggml_to_float_t to_float = ggml_get_type_traits(tensor->type)->to_float;
    GGML_ASSERT(to_float != nullptr);

    // zDNN takes one scale per zTensor, so requantize each group of each row to int8 with its own scale
    // a group is the whole row, unless the weights are stacked into groups along ne0
    // rows are written transposed as zDNN computes inputs (ne11, ne0) x weights (ne0, ne1)
    const ggml_zdnn_q_layout layout = ggml_zdnn_q_weights_layout(buffer, tensor);

    const int64_t n_stacks = layout.n_stacks;
    const int64_t n_groups = layout.n_groups;
    const int64_t gs       = layout.gs;

    // benchmarked: 256 rows fill a 256-byte cache line per write, padding each row by a line avoids cache set conflicts
    constexpr int64_t n_tile   = 256;
    const     int64_t x_stride = ne0 + 64;

    // the rows past ne0 of the last group stay zero as padding
    std::vector<int8_t> q(n_groups * gs * ne1);
    std::vector<float>  x(n_tile * x_stride);
    std::vector<float>  id(n_tile * n_groups);
    std::vector<double> sum_sq(ne0);
    std::vector<float>  channel_id(ne0);

    if (buffer->ztensor.is_transformed) {
        zdnn_reset_ztensor(&buffer->ztensor);
    }

    // each expert is a matrix with its own scales, in its own stacks of the ztensor
    for (int64_t i2 = 0; i2 < ne2; i2++) {
        const char * data           = (const char *)tensor->data + i2*tensor->nb[2];
        float      * channel_scales = buffer->channel_scales.data() + i2*ne0;
        float      * scales         = buffer->scales.data() + i2*n_groups*ne1;

        // a few input channels with larger weights than the rest would set the scale of every group,
        // so divide each input channel by its RMS over the rows and multiply the inputs by it instead
        // with groups of 1024, this lowered the KL divergence to the CPU by 10-18% on Llama-3.2-1B and Qwen2.5-1.5B Q8_0 at the same speed
        std::fill(sum_sq.begin(), sum_sq.end(), 0.0);
        for (int64_t i1 = 0; i1 < ne1; i1++) {
            to_float(data + i1*tensor->nb[1], x.data(), ne0);
            for (int64_t i0 = 0; i0 < ne0; i0++) {
                sum_sq[i0] += (double)x[i0] * x[i0];
            }
        }

        for (int64_t i0 = 0; i0 < ne0; i0++) {
            const float c = (float)std::sqrt(sum_sq[i0] / ne1);
            channel_scales[i0] = c ? c : 1.0f;
            channel_id[i0] = 1.0f / channel_scales[i0];
        }

        for (int64_t i1 = 0; i1 < ne1; i1 += n_tile) {
            const int64_t nt = std::min(n_tile, ne1 - i1);

            for (int64_t t = 0; t < nt; t++) {
                float * xt = x.data() + t*x_stride;
                to_float(data + (i1 + t)*tensor->nb[1], xt, ne0);

                for (int64_t i0 = 0; i0 < ne0; i0++) {
                    xt[i0] *= channel_id[i0];
                }

                for (int64_t g = 0; g < n_groups; g++) {
                    float amax = 0.0f;
                    for (int64_t i0 = g*gs; i0 < std::min((g + 1)*gs, ne0); i0++) {
                        amax = std::max(amax, fabsf(xt[i0]));
                    }

                    const float d = amax / 127.0f;
                    scales[g*ne1 + i1 + t] = d;
                    id[t*n_groups + g] = d ? 1.0f/d : 0.0f;
                }
            }

            for (int64_t i0 = 0; i0 < ne0; i0++) {
                const int64_t g = i0 / gs;
                int8_t * qi = q.data() + i0*ne1 + i1;
                for (int64_t t = 0; t < nt; t++) {
                    qi[t] = (int8_t)roundf(x[t*x_stride + i0] * id[t*n_groups + g]);
                }
            }
        }

        if (ne2 > 1) {
            zdnn_tensor_desc view_pre_tfm_desc;
            zdnn_tensor_desc view_tfm_desc;
            zdnn_ztensor     view = ggml_zdnn_stack_view(&view_pre_tfm_desc, &view_tfm_desc, buffer->ztensor, n_stacks, i2*n_groups, n_groups);
            ZDNN_CHECK(zdnn_transform_quantized_ztensor(&view, false, -127, 127, q.data()));
        } else {
            ZDNN_CHECK(zdnn_transform_quantized_ztensor(&buffer->ztensor, false, -127, 127, q.data()));
        }
    }

    buffer->ztensor.is_transformed = true;
}

ggml_zdnn_q_layout ggml_zdnn_q_weights_layout(const ggml_backend_zdnn_buffer * buffer, const ggml_tensor * tensor) {
    const bool    stacked  = buffer->pre_tfm_desc.layout == ZDNN_3DS;
    const int64_t n_stacks = stacked ? buffer->pre_tfm_desc.dim3 : 1;

    return { n_stacks, n_stacks / tensor->ne[2], stacked ? (int64_t)buffer->pre_tfm_desc.dim2 : tensor->ne[0] };
}

void ggml_zdnn_q_weights_desc(zdnn_tensor_desc * pre_tfm_desc,
                              zdnn_tensor_desc * tfm_desc,
                        const ggml_tensor      * tensor) {
    const int64_t gs       = ggml_zdnn_q_group_size(tensor);
    const int64_t n_groups = gs > 0 ? (tensor->ne[0] + gs - 1) / gs : 1;
    const int64_t n_stacks = tensor->ne[2] * n_groups;

    if (n_stacks > 1) {
        // stack the weights by expert, then into groups along ne0, each group of each row gets its own scale
        zdnn_init_pre_transformed_desc(
            ZDNN_3DS,
            INT8,
            pre_tfm_desc,
            n_stacks, gs > 0 ? gs : tensor->ne[0], tensor->ne[1]
        );
    } else {
        zdnn_init_pre_transformed_desc(
            ZDNN_2D,
            INT8,
            pre_tfm_desc,
            tensor->ne[0], tensor->ne[1]
        );
    }

    ZDNN_CHECK(zdnn_generate_quantized_transformed_desc(pre_tfm_desc, QUANTIZED_WEIGHTS_INT8, tfm_desc));
}

void ggml_zdnn_load_weights(ggml_backend_zdnn_buffer * buffer, const ggml_tensor * tensor) {
    std::lock_guard<std::mutex> lock(buffer->mutex);

    if (buffer->ztensor.is_transformed) {
        return;
    }

    if (ggml_is_quantized(tensor->type)) {
        ggml_zdnn_load_tensor_q(buffer, tensor);
    } else {
        ggml_zdnn_alloc_ztensor(buffer);
        ggml_zdnn_load_tensor(buffer->ztensor, tensor->data);
    }
}

// ggml allows a larger allocation only for these tensors, the others keep a ztensor allocated by zDNN
bool ggml_zdnn_ztensor_in_alloc(const ggml_tensor * tensor) {
    return ggml_op_is_empty(tensor->op) || ggml_is_quantized(tensor->type) || ggml_op_alloc_size_may_expand(tensor->op);
}

void ggml_zdnn_init_tensor_desc(zdnn_tensor_desc & pre_tfm_desc,
                                zdnn_tensor_desc & tfm_desc,
                          const ggml_tensor      * tensor) {
    if (ggml_is_quantized(tensor->type)) {
        GGML_ASSERT(tensor->ne[3] == 1);

        ggml_zdnn_q_weights_desc(&pre_tfm_desc, &tfm_desc, tensor);
        return;
    }

    switch (tensor->op) {
        case GGML_OP_MUL_MAT:
            {
                zdnn_init_pre_transformed_desc(
                    ZDNN_2D,
                    ggml_zdnn_type_mapping(tensor->type),
                    &pre_tfm_desc,
                    tensor->ne[1], tensor->ne[0]
                );
            } break;

        default:
            {
                // For 4D tensors, GGML uses NCHW layout. However, because zDNN
                // automatically transforms everything to NHWC, we will use it
                // directly to avoid the performance penalty changing the
                // layout and reshaping the tensor.
                zdnn_init_pre_transformed_desc(
                    ZDNN_NHWC,
                    ggml_zdnn_type_mapping(tensor->type),
                    &pre_tfm_desc,
                    tensor->ne[3], tensor->ne[2], tensor->ne[1], tensor->ne[0]
                );

                // TODO: Consider adding a ggml check.
                // TODO: If tensor = 4D, use ZDNN_NCHW by default.
                // TODO: If tensor = 2D, use ZDNN_NHWC by default.
            } break;
    }

    ZDNN_CHECK(zdnn_generate_transformed_desc(&pre_tfm_desc, &tfm_desc));
}

void ggml_zdnn_init_tensor(ggml_backend_zdnn_buffer * buffer, const ggml_tensor * tensor, bool mapped) {
    ggml_zdnn_init_tensor_desc(buffer->pre_tfm_desc, buffer->tfm_desc, tensor);

    if (ggml_is_quantized(tensor->type)) {
        const int64_t n_stacks = ggml_zdnn_q_weights_layout(buffer, tensor).n_stacks;

        buffer->scales.resize(n_stacks * tensor->ne[1]);
        buffer->channel_scales.resize(tensor->ne[2] * tensor->ne[0]);

        zdnn_init_quantized_ztensor(&buffer->pre_tfm_desc, &buffer->tfm_desc, 1.0f, 0.0f, &buffer->ztensor);
    } else {
        zdnn_init_ztensor(&buffer->pre_tfm_desc, &buffer->tfm_desc, &buffer->ztensor);
    }

    // mapped weights have no room for the ztensor, so it is allocated on first use
    if (mapped && tensor->op == GGML_OP_NONE) {
        return;
    }

    if (mapped || !ggml_zdnn_ztensor_in_alloc(tensor)) {
        ZDNN_CHECK(zdnn_allochelper_ztensor(&buffer->ztensor));
        return;
    }

    // the ztensor uses the memory after the tensor data, see ggml_backend_zdnn_buffer_type_get_alloc_size
    buffer->ztensor.buffer      = (void *)GGML_PAD((uintptr_t)tensor->data + ggml_nbytes(tensor), GGML_ZDNN_ZTENSOR_ALIGN);
    buffer->ztensor.buffer_size = zdnn_getsize_ztensor(&buffer->tfm_desc);
    buffer->ztensor_in_buffer   = true;
}
