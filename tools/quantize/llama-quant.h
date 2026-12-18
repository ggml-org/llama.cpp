#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <regex>
#include <thread>
#include <unordered_map>
#include <unordered_set>

#include "../../src/llama-impl.h"
#include "../../src/llama-model.h"
#include "../../src/llama-model-loader.h"
#include "../../src/llama-ext.h"

ggml_type ftype_get_default_type(llama_ftype ftype);

llama_model_quantize_params model_quantize_default_params();

uint32_t model_quantize(
        const char * fname_inp,
        const char * fname_out,
        const llama_model_quantize_params * params);

quantize_state_impl * quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

void quant_free(const quantize_state_impl * qs);

llama_model * quant_model_from_metadata(const llama_quant_model_desc * desc);

bool quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

ggml_type quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type);

void quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);
