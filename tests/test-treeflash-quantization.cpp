#include "../src/llama-ext.h"
#include "ggml-cpp.h"

int main() {
    llama_quant_model_desc desc{};
    desc.architecture = "dflash";
    desc.n_layer = 1;
    llama_model * model = llama_quant_model_from_metadata(&desc);
    const auto params = llama_model_quantize_default_params();
    auto * qs = llama_quant_init(model, &params);

    ggml_context_ptr ctx(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}));
    auto * scorer = ggml_set_name(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 32), "treeflash.Wh.weight");
    auto * table  = ggml_set_name(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, 256, 32), "treeflash.embedding.value");
    auto * attn   = ggml_set_name(ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 256, 32), "blk.0.attn_q.weight");
    GGML_ASSERT(!llama_quant_tensor_allows_quantization(qs, scorer));
    GGML_ASSERT(!llama_quant_tensor_allows_quantization(qs, table));
    GGML_ASSERT( llama_quant_tensor_allows_quantization(qs, attn));

    llama_quant_free(qs);
    llama_model_free(model);
    return 0;
}
