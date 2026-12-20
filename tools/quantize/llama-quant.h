#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <numeric>
#include <optional>
#include <queue>
#include <random>
#include <regex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "common.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"

// result of parsing --tensor-type option
struct tensor_type_option {
    std::string name;
    ggml_type type = GGML_TYPE_COUNT;
};

// the model attributes that the quantizer reads, as plain data that a test can fill without a model file
struct quant_model_attributes {
    std::string arch_name; // general.architecture
    uint32_t    n_layer       = 0; // without the NextN layers
    uint32_t    n_layer_nextn = 0;
    uint32_t    n_head        = 0; // of layer 0
    uint32_t    n_head_kv     = 0; // of layer 0
    uint32_t    n_expert      = 0;

    const llama_model * model = nullptr; // for libllama calls that take a model; no attribute is read from it
};

// fill the attributes from a model with loaded hparams, through the public getters and the metadata
// kv_overrides: the overrides given to the model load, or nullptr
quant_model_attributes quant_attributes_from_model(const llama_model * model, const llama_model_kv_override * kv_overrides);

ggml_type ftype_get_default_type(llama_ftype ftype);

llama_model_quantize_params model_quantize_default_params();

uint32_t model_quantize(
        const char * fname_inp,
        const char * fname_out,
        const llama_model_quantize_params * params);

struct quantize_state_impl;

// the state refers to attr and params, so both must outlive it
quantize_state_impl * quant_init(
        const quant_model_attributes * attr,
        const llama_model_quantize_params * params);

void quant_free(const quantize_state_impl * qs);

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
