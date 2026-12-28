#pragma once

#ifdef ASCEND_310P

struct ggml_backend_cann_context;
struct ggml_tensor;

bool ggml_cann_quant_310p_supports(const ggml_tensor * dst);
void ggml_cann_quant_310p(ggml_backend_cann_context & ctx, ggml_tensor * dst);

#ifdef GGML_CANN_QUANT_310P
bool ggml_cann_rope_310p(ggml_backend_cann_context & ctx, ggml_tensor * dst, bool is_neox);
#endif

#ifdef GGML_CANN_QUANT_310P_CUBE
bool ggml_cann_quant_310p_cube_weight(const ggml_tensor * weight);
#endif
bool ggml_cann_quant_310p_weight_only_weight(const ggml_tensor * weight);
bool ggml_cann_quant_310p_raw_weight(const ggml_tensor * weight);
bool ggml_cann_quant_310p_weight_only_channel();
int ggml_cann_quant_310p_weight_only_cols(const ggml_tensor * weight);

#endif
