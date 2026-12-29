#include "ggml.h"
#include "mmf.hpp"
#include "utils.hpp"

#include <algorithm>

void ggml_zdnn_mul_mat_f(
          ggml_backend_zdnn_context * ctx,
    const               ggml_tensor * src0,
    const               ggml_tensor * src1,
                        ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    const enum ggml_type type = src0->type;

    GGML_ASSERT(ne0 == ne01);
    GGML_ASSERT(ne1 == ne11);
    GGML_ASSERT(ne2 == ne12);
    GGML_ASSERT(ne3 == ne13);

    // we don't support permuted src0 or src1
    GGML_ASSERT(nb00 == ggml_type_size(type));
    GGML_ASSERT(nb10 == ggml_type_size(src1->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const ggml_tensor * weights = src0;
    const ggml_tensor * inputs  = src1;
          ggml_tensor * output  = dst;

    ggml_backend_zdnn_buffer * weights_extra = (ggml_backend_zdnn_buffer *)weights->extra;
    ggml_backend_zdnn_buffer * output_extra  = (ggml_backend_zdnn_buffer *)output->extra;
    ggml_backend_zdnn_buffer * bias_extra    = (ggml_backend_zdnn_buffer *)output_extra->extra;

    const int64_t weights_rows = ne01;
    const int64_t weights_cols = ne00;
    const int64_t inputs_rows  = ne11;
    const int64_t inputs_cols  = ne10;

    assert(inputs_cols == weights_cols);

    const int64_t output_rows = ne1;
    const int64_t output_cols = ne0;

    // GGML_LOG_INFO("%s: tensor '%s' tensor dimensions: [%ld, %ld, %ld, %ld] pre_tfm_desc dimensions: [%ld, %ld, %ld, %ld]\n",
    //               __func__, weights_extra->name,
    //               weights->ne[3], weights->ne[2], weights->ne[1], weights->ne[0],
    //               weights_extra->pre_tfm_desc.dim1,
    //               weights_extra->pre_tfm_desc.dim2,
    //               weights_extra->pre_tfm_desc.dim3,
    //               weights_extra->pre_tfm_desc.dim4);

    GGML_ASSERT(weights_extra->pre_tfm_desc.dim1 == weights->ne[0] && "weights_extra->pre_tfm_desc.dim1 must match weights->ne[0]");
    GGML_ASSERT(weights_extra->pre_tfm_desc.dim2 == weights->ne[1] && "weights_extra->pre_tfm_desc.dim2 must match weights->ne[1]");

    // weights read straight into a host buffer skip set_tensor, so transform them on first use
    ggml_zdnn_load_weights(weights_extra, weights);

    // each NNPA call reads all the weights, so split the rows of the inputs only down to 64 per call
    // starting threads costs more than it saves below the same limit as in ggml_zdnn_mul_mat_q
    constexpr int64_t min_chunk_rows = 64;

    const int32_t n_threads_calls = ne10*ne0*(min_chunk_rows + ne11) >= 256*1024*1024 ? ctx->n_threads : 1;
    const int64_t n_chunks        = std::max<int64_t>(1, std::min<int64_t>(n_threads_calls, ne11 / min_chunk_rows));
    const int64_t max_rows        = (ne11 + n_chunks - 1) / n_chunks;

    zdnn_tensor_desc max_pre_tfm_desc;
    zdnn_tensor_desc max_tfm_desc;

    zdnn_init_pre_transformed_desc(ZDNN_2D, ggml_zdnn_type_mapping(inputs->type), &max_pre_tfm_desc, max_rows, inputs_cols);
    ZDNN_CHECK(zdnn_generate_transformed_desc(&max_pre_tfm_desc, &max_tfm_desc));
    const uint64_t inputs_bytes = zdnn_getsize_ztensor(&max_tfm_desc);

    zdnn_init_pre_transformed_desc(ZDNN_2D, ggml_zdnn_type_mapping(output->type), &max_pre_tfm_desc, max_rows, output_cols);
    ZDNN_CHECK(zdnn_generate_transformed_desc(&max_pre_tfm_desc, &max_tfm_desc));
    const uint64_t outputs_bytes = zdnn_getsize_ztensor(&max_tfm_desc);

    // the pool is not thread safe, so take the memory of every chunk before the workers start
    ggml_zdnn_pool_alloc<uint8_t> chunks_alloc(ctx->pool, n_chunks * (inputs_bytes + outputs_bytes));

    ggml_zdnn_parallel_for(n_chunks, n_chunks, [&](int64_t c_start, int64_t c_end) {
        for (int64_t c = c_start; c < c_end; c++) {
            const int64_t r0  = (c + 0)*inputs_rows / n_chunks;
            const int64_t nr  = (c + 1)*inputs_rows / n_chunks - r0;
            uint8_t     * mem = chunks_alloc.get() + c*(inputs_bytes + outputs_bytes);

            // the inputs can be in any host buffer or be a view, so transform them from their data on every call
            zdnn_tensor_desc inputs_pre_tfm_desc;
            zdnn_tensor_desc inputs_tfm_desc;
            zdnn_ztensor     inputs_ztensor;

            zdnn_init_pre_transformed_desc(ZDNN_2D, ggml_zdnn_type_mapping(inputs->type), &inputs_pre_tfm_desc, nr, inputs_cols);
            ZDNN_CHECK(zdnn_generate_transformed_desc(&inputs_pre_tfm_desc, &inputs_tfm_desc));
            ggml_zdnn_init_scratch_ztensor_dlf16(&inputs_pre_tfm_desc, &inputs_tfm_desc, &inputs_ztensor, mem);
            ggml_zdnn_load_tensor(inputs_ztensor, (char *)inputs->data + r0*nb11);

            zdnn_tensor_desc chunk_pre_tfm_desc;
            zdnn_tensor_desc chunk_tfm_desc;
            zdnn_ztensor     chunk_ztensor;

            zdnn_init_pre_transformed_desc(ZDNN_2D, ggml_zdnn_type_mapping(output->type), &chunk_pre_tfm_desc, nr, output_cols);
            ZDNN_CHECK(zdnn_generate_transformed_desc(&chunk_pre_tfm_desc, &chunk_tfm_desc));
            ggml_zdnn_init_scratch_ztensor_dlf16(&chunk_pre_tfm_desc, &chunk_tfm_desc, &chunk_ztensor, mem + inputs_bytes);

            ZDNN_CHECK(zdnn_matmul_transpose_op(&inputs_ztensor, &weights_extra->ztensor, &bias_extra->ztensor,
                                                false, true, MATMUL_OP_ADDITION, &chunk_ztensor));
            // TODO: Remove in the future as we are currently DLF16 -> FP32 then in the next op, FP32 -> DLF16 again. Inefficient.
            ZDNN_CHECK(zdnn_transform_origtensor(&chunk_ztensor, (char *)output->data + r0*nb1));
        }
    });

    GGML_UNUSED(weights_rows);
    GGML_UNUSED(weights_cols);
    GGML_UNUSED(output_rows);
    GGML_UNUSED(output_cols);
}
