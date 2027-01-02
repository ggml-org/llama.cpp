#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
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
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "llama-quant.h"
#include "ggml-cpp.h"
#include "log.h"

#ifdef _WIN32
#    define quant_ftell _ftelli64
#    define quant_fseek _fseeki64
#else
#    define quant_ftell ftello
#    define quant_fseek fseeko
#endif

// mmap increases speed on Linux and Windows but causes a slowdown on macOS so we use fread instead
#if defined(__linux__) || defined(_WIN32)
#    define QUANT_MMAP 1
#endif

#ifdef QUANT_MMAP
#    ifdef _WIN32
#        ifndef WIN32_LEAN_AND_MEAN
#            define WIN32_LEAN_AND_MEAN
#        endif
#        ifndef NOMINMAX
#            define NOMINMAX
#        endif
#        include <io.h>
#        include <windows.h>
#    else
#        include <fcntl.h>
#        include <sys/mman.h>
#        include <unistd.h>
#    endif
#endif

template <typename T>
struct quant_no_init {
    T value;
    quant_no_init() = default;
};

static std::string format_tensor_shape(const ggml_tensor * t) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%6" PRId64, t->ne[0]);
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), ", %6" PRId64, t->ne[i]);
    }

    return buf;
}

// tensor categorization - used to avoid repeated string matching in quantization logic.
// this is different from LLM_TN - we want broad categories, not specific tensor names per arch.
enum tensor_category {
    TENSOR_CATEGORY_TOKEN_EMBD,
    TENSOR_CATEGORY_ATTENTION_Q,
    TENSOR_CATEGORY_ATTENTION_V,
    TENSOR_CATEGORY_ATTENTION_K,
    TENSOR_CATEGORY_ATTENTION_QKV,
    TENSOR_CATEGORY_ATTENTION_KV_B,
    TENSOR_CATEGORY_ATTENTION_OUTPUT,
    TENSOR_CATEGORY_ATTENTION_GATE,
    TENSOR_CATEGORY_FFN_UP,
    TENSOR_CATEGORY_FFN_GATE,
    TENSOR_CATEGORY_FFN_DOWN,
    TENSOR_CATEGORY_FFN_LATENT,
    TENSOR_CATEGORY_OUTPUT,
    TENSOR_CATEGORY_OTHER
};

// max amount of tensor data kept in memory while quantizing a single tensor
static constexpr size_t LLAMA_QUANT_MAX_BUF_SIZE = 8ull * 1024 * 1024 * 1024;

static void zeros(std::ofstream & file, const size_t n) {
    constexpr char zero = 0;
    for (size_t i = 0; i < n; ++i) { file.write(& zero, 1); }
}

static std::string remap_layer(const std::string & orig_name, const std::vector<int> & prune, std::map<int, std::string> & mapped, int & next_id) {
    if (prune.empty()) { return orig_name; }

    static const std::regex pattern(R"(blk\.(\d+)\.)");
    if (std::smatch match; std::regex_search(orig_name, match, pattern)) {
        const int blk = std::stoi(match[1]);
        std::string new_name = orig_name;

        if (mapped.count(blk)) {
            // Already mapped, do nothing
        } else if (std::find(prune.begin(), prune.end(), blk) != prune.end()) {
            mapped[blk] = "";
        } else if (blk < prune.front()) {
            mapped[blk] = std::to_string(blk);
            next_id = blk + 1;
        } else {
            mapped[blk] = std::to_string(next_id);
            ++next_id;
        }

        return mapped[blk].empty() ? mapped[blk] : new_name.replace(match.position(1), match.length(1), mapped[blk]);
    }

    return orig_name;
}

static std::string remap_imatrix(const std::string & orig_name, const std::map<int, std::string> & mapped) {
    if (mapped.empty()) { return orig_name; }

    static const std::regex pattern(R"(blk\.(\d+)\.)");
    if (std::smatch match; std::regex_search(orig_name, match, pattern)) {
        const std::string blk(match[1]);
        std::string new_name = orig_name;

        for (const auto & p : mapped) {
            if (p.second == blk) { return new_name.replace(match.position(1), match.length(1), std::to_string(p.first)); }
        }

        GGML_ABORT("\n%s: imatrix mapping error for %s\n", __func__, orig_name.c_str());
    }

    return orig_name;
}

// helper functions for tensor name matching
static bool tensor_name_match_token_embd(const char * tensor_name) {
    return std::strcmp(tensor_name, "token_embd.weight") == 0 ||
           std::strcmp(tensor_name, "per_layer_token_embd.weight") == 0;
}

static bool tensor_name_match_output_weight(const char * tensor_name) {
    return std::strcmp(tensor_name, "output.weight") == 0;
}

// layers sharing the kv cache of an earlier layer never run their own attn_k/attn_v
static bool tensor_name_match_unused_kv(const std::string & tensor_name, const int n_unused_from) {
    if (n_unused_from < 0) { return false; }

    static const std::regex pattern(R"(^blk\.(\d+)\.attn_[kv]\.weight$)");
    if (std::smatch match; std::regex_match(tensor_name, match, pattern)) {
        return std::stoi(match[1]) >= n_unused_from;
    }

    return false;
}

// tensor categorization for quantization
static tensor_category tensor_get_category(const std::string & tensor_name) {
    if (tensor_name_match_output_weight(tensor_name.c_str()))           { return TENSOR_CATEGORY_OUTPUT; }
    if (tensor_name_match_token_embd(tensor_name.c_str()))              { return TENSOR_CATEGORY_TOKEN_EMBD; }
    // attn_qkv_gate is [attn_qkv | attn_gate] in one weight, the qkv rows decide its type
    if (tensor_name.find("attn_qkv.weight") != std::string::npos || tensor_name.find("attn_qkv_gate.weight") != std::string::npos) { return TENSOR_CATEGORY_ATTENTION_QKV; }
    if (tensor_name.find("attn_kv_b.weight") != std::string::npos)   { return TENSOR_CATEGORY_ATTENTION_KV_B; }
    if (tensor_name.find("attn_v.weight") != std::string::npos)      { return TENSOR_CATEGORY_ATTENTION_V; }
    if (tensor_name.find("attn_k.weight") != std::string::npos)      { return TENSOR_CATEGORY_ATTENTION_K; }
    if (tensor_name.find("attn_q.weight") != std::string::npos)      { return TENSOR_CATEGORY_ATTENTION_Q; }
    if (tensor_name.find("attn_output.weight") != std::string::npos) { return TENSOR_CATEGORY_ATTENTION_OUTPUT; }
    if (tensor_name.find("ffn_up") != std::string::npos)             { return TENSOR_CATEGORY_FFN_UP; }
    if (tensor_name.find("ffn_gate") != std::string::npos)           { return TENSOR_CATEGORY_FFN_GATE; }
    if (tensor_name.find("ffn_latent") != std::string::npos)         { return TENSOR_CATEGORY_FFN_LATENT; }
    if (tensor_name.find("attn_gate.weight") != std::string::npos)   { return TENSOR_CATEGORY_ATTENTION_GATE; }
    if (tensor_name.find("ffn_down") != std::string::npos)           { return TENSOR_CATEGORY_FFN_DOWN; }

    return TENSOR_CATEGORY_OTHER;
}

// check if tensor is a MoE expert tensor (used by GGML_OP_MUL_MAT_ID)
static bool tensor_is_expert(const std::string & tensor_name) {
    return tensor_name.find("_exps.")   != std::string::npos ||
           tensor_name.find("_chexps.") != std::string::npos;
}

// check if category is for attention-v-like tensors (more sensitive to quantization)
static bool category_is_attn_v(const tensor_category cat) {
    return cat == TENSOR_CATEGORY_ATTENTION_V || cat == TENSOR_CATEGORY_ATTENTION_QKV || cat == TENSOR_CATEGORY_ATTENTION_KV_B;
}

quant_model_attributes quant_attributes_from_model(const llama_model * model, const llama_model_kv_override * kv_overrides) {
    auto meta = [model](const std::string & key) {
        char buf[256];
        return llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf)) < 0 ? std::string() : std::string(buf);
    };

    auto find_override = [kv_overrides](const std::string & key, llama_model_kv_override_type tag) -> const llama_model_kv_override * {
        for (const llama_model_kv_override * o = kv_overrides; o != nullptr && o->key[0] != 0; ++o) {
            if (key == o->key) { return o->tag == tag ? o : nullptr; }
        }
        return nullptr;
    };

    quant_model_attributes attr;
    const llama_model_kv_override * o_arch = find_override("general.architecture", LLAMA_KV_OVERRIDE_TYPE_STR);
    attr.arch_name     = o_arch ? std::string(o_arch->val_str) : meta("general.architecture");
    attr.n_layer       = llama_model_n_layer(model);
    attr.n_layer_nextn = llama_model_n_layer_nextn(model);
    // the head getters abort on a model without layers
    if (attr.n_layer + attr.n_layer_nextn > 0) {
        attr.n_head    = llama_model_n_head(model);
        attr.n_head_kv = llama_model_n_head_kv(model);
    }

    const std::string key_expert = attr.arch_name + ".expert_count";
    const llama_model_kv_override * o_expert = find_override(key_expert, LLAMA_KV_OVERRIDE_TYPE_INT);
    attr.n_expert = o_expert ? (uint32_t)o_expert->val_i64 : (uint32_t)std::strtoul(meta(key_expert).c_str(), nullptr, 10);

    return attr;
}

static uint32_t attr_n_gqa(const quant_model_attributes & attr) {
    return attr.n_head_kv == 0 ? 0 : attr.n_head / attr.n_head_kv;
}

// check for the models that libllama classes as 70B in load_arch_hparams
static bool attr_is_70b(const quant_model_attributes & attr) {
    const std::string & arch = attr.arch_name;
    if (arch == "llama" || arch == "llama-embed") { return attr.n_expert != 8 && attr.n_layer == 80 && attr.n_head != attr.n_head_kv; }
    if (arch == "deci" || arch == "qwen2" || arch == "olmo" || arch == "apertus") { return attr.n_layer == 80; }
    if (arch == "jais2") { return attr.n_layer == 68; }
    return false;
}

// quantization state
struct quantize_state_impl {
    const quant_model_attributes      & attr;
    const llama_model_quantize_params * params;

    int n_attention_wv = 0;
    int n_ffn_down     = 0;
    int n_ffn_gate     = 0;
    int n_ffn_up       = 0;
    int i_attention_wv = 0;
    int i_ffn_down     = 0;
    int i_ffn_gate     = 0;
    int i_ffn_up       = 0;
    int n_fallback     = 0;
    bool has_imatrix = false;

    // used to figure out if a model has tied embeddings (tok_embd shares weights with output)
    bool has_tied_embeddings = true; // assume tied until we see output.weight
    bool has_activations = false;

    // tensor type override patterns (compiled once, queried via tensor_type_override_for())
    struct tensor_type_pattern {
        std::string pattern;
        std::regex  regex;
        ggml_type   type;
    };

    std::vector<tensor_type_pattern> tensor_type_patterns;
    std::array<bool, GGML_TYPE_COUNT> ignored_types{};
    bool has_ignored_types = false;

    quantize_state_impl(const quant_model_attributes & attr, const llama_model_quantize_params * params) : attr(attr), params(params) {
        // compile regex patterns once - they are expensive
        if (params->tt_overrides) {
            for (const auto * o = params->tt_overrides; o->pattern != nullptr; o++) {
                tensor_type_patterns.push_back({o->pattern, std::regex(o->pattern), o->type});
            }
        }

        if (params->target_exclude) {
            for (const auto * t = params->target_exclude; * t != GGML_TYPE_COUNT; t++) {
                if (* t >= 0 && * t < GGML_TYPE_COUNT) {
                    ignored_types[*t] = true;
                    has_ignored_types = true;
                }
            }
        }
    }
};

// the --tensor-type override for the tensor or GGML_TYPE_COUNT if none
static ggml_type tensor_type_override_for(const quantize_state_impl & qs, const char * tensor_name) {
    if (qs.tensor_type_patterns.empty()) { return GGML_TYPE_COUNT; }

    const std::string name(tensor_name);
    for (const auto & p : qs.tensor_type_patterns) {
        if (std::regex_search(name, p.regex)) { return p.type; }
    }

    return GGML_TYPE_COUNT;
}

// per-tensor metadata, computed in the preliminary loop and used in the main loop
struct tensor_metadata {
    std::string     name;
    ggml_type       target_type;
    tensor_category category;
    std::string     remapped_imatrix_name;
    bool            allows_quantization;
    bool            requires_imatrix;
};

// dequantization
static void llama_tensor_dequantize_impl(ggml_type type,
    const void * data,
    float * f32_output,
    std::vector<std::thread> & workers,
    const size_t nelements,
    const int nthread
) {
    const ggml_type_traits * qtype = ggml_get_type_traits(type);
    if (ggml_is_quantized(type) || ggml_needs_scale(type)) {
        if (qtype->to_float == nullptr) {
            throw std::runtime_error(string_format("type %s unsupported for integer quantization: no dequantization available", ggml_type_name(type)));
        }
    } else if (type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) {
        throw std::runtime_error(string_format("cannot dequantize/convert tensor type %s", ggml_type_name(type)));
    }

    if (nthread < 2) {
        if (type == GGML_TYPE_F16) { ggml_fp16_to_fp32_row((const ggml_fp16_t *)data, f32_output, nelements); }
        else if (type == GGML_TYPE_BF16) { ggml_bf16_to_fp32_row((const ggml_bf16_t *)data, f32_output, nelements); }
        else if (ggml_is_quantized(type) || ggml_needs_scale(type)) { qtype->to_float(data, f32_output, nelements); }
        else { GGML_ABORT("fatal error"); }

        return;
    }

    size_t block_size;
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) { block_size = 1; }
    else { block_size = (size_t)ggml_blck_size(type); }

    const size_t block_size_bytes = ggml_type_size(type);

    GGML_ASSERT(nelements % block_size == 0);
    const size_t nblocks = nelements / block_size;
    const size_t blocks_per_thread = nblocks / nthread;
    const size_t spare_blocks = nblocks - (blocks_per_thread * nthread); // if blocks aren't divisible by thread count

    size_t in_buff_offs = 0;
    size_t out_buff_offs = 0;

    for (int tnum = 0; tnum < nthread; tnum++) {
        const size_t thr_blocks = blocks_per_thread + (tnum == nthread - 1 ? spare_blocks : 0); // num blocks for this thread
        size_t thr_elems = thr_blocks * block_size; // number of elements for this thread
        const size_t thr_block_bytes = thr_blocks * block_size_bytes; // number of input bytes for this thread

        auto compute = [qtype] (ggml_type typ, const uint8_t * inbuf, float * outbuf, int nels) {
            if (typ == GGML_TYPE_F16) { ggml_fp16_to_fp32_row((const ggml_fp16_t *)inbuf, outbuf, nels); }
            else if (typ == GGML_TYPE_BF16) { ggml_bf16_to_fp32_row((const ggml_bf16_t *)inbuf, outbuf, nels); }
            else { qtype->to_float(inbuf, outbuf, nels); }
        };
        workers.emplace_back(compute, type, (const uint8_t *) data + in_buff_offs, f32_output + out_buff_offs, thr_elems);
        in_buff_offs += thr_block_bytes;
        out_buff_offs += thr_elems;
    }
    for (auto & w : workers) { w.join(); }
    workers.clear();
}

// checks if a tensor can be quantized without raising an exception or triggering an assert (hard check)
// if the tensor can be quantized but you're choosing to exclude it, consider adding it to
// tensor_allows_quantization() instead
bool quant_tensor_is_quantizable(const std::string & arch, const std::string & name) {
    const auto ends_with = [&name](const std::string & suffix) {
        return name.size() >= suffix.size() && name.compare(name.size() - suffix.size(), suffix.size(), suffix) == 0;
    };

    bool quantizable = true;

    // tensors without the suffix (ssm_a, ssm_d, biases) are elementwise operands or F32-only op inputs; graniteswitch's lora_a and lora_b are ggml_mul_mat_id src0
    quantizable &= ends_with("weight") || (arch == "graniteswitch" && (ends_with(".lora_a") || ends_with(".lora_b")));

    // ggml_mul operands
    quantizable &= name.find("_norm.weight")       == std::string::npos;
    quantizable &= name.find("engram_gate.weight") == std::string::npos;

    // i32 token-id -> expert-id routing table (DeepSeek-V4)
    quantizable &= name.find("ffn_gate_tid2eid.weight") == std::string::npos;

    // a row of it is a ggml_add operand
    quantizable &= name != "token_types.weight";

    // ggml_ssm_conv takes F32 kernels
    quantizable &= name.find("ssm_conv1d")            == std::string::npos;
    quantizable &= name.find("shortconv.conv.weight") == std::string::npos;
    quantizable &= name.find("conv_dw")               == std::string::npos;

    // multimodal projector ggml_add operands
    quantizable &= name.find(".position_embd") == std::string::npos;
    quantizable &= name.find("sam.pos_embd")   == std::string::npos;

    // multimodal projector conv kernels: ggml_mul_mat src1, CONV_2D and CONV_2D_DW take no block type
    quantizable &= name.find("conv2d_spatial.weight") == std::string::npos;
    quantizable &= name.rfind("a.conv1d.", 0)         != 0;
    quantizable &= name.find("sam.neck.")             == std::string::npos;
    quantizable &= name.find("sam.net_")              == std::string::npos;
    quantizable &= name.find(".patch_embd")           == std::string::npos;
    quantizable &= name.find(".patch_merger")         == std::string::npos;

    // ggml_sqr and ggml_sum_rows take F32 only
    quantizable &= name.find("a.rvq.codebook") == std::string::npos;

    // RWKV: ggml_rwkv_wkv6 reads time_mix_first as F32; time_mix_lerp_fused is a ggml_add and ggml_mul operand
    quantizable &= name.find("time_mix_first.weight")      == std::string::npos;
    quantizable &= name.find("time_mix_lerp_fused.weight") == std::string::npos;

    // ggml_add operands
    if (arch == "hy_v4_flash") {
        quantizable &= name.find("engram_kv_b.weight")            == std::string::npos;
        quantizable &= name.find("engram_hc_scale.weight")        == std::string::npos;
        quantizable &= name.find("indexer_compressor_ape.weight") == std::string::npos;
    }

    // ggml_ssm_conv kernels, ggml_mul scales, ggml_mul_mat src1 queries, and a bias that ggml_pad (F32 only) reads
    if (arch == "inkling2" || arch == "inkling2_loop") {
        quantizable &= name.find("_conv.weight")          == std::string::npos;
        quantizable &= name.find("_clip.weight")          == std::string::npos;
        quantizable &= name.find("_res_query.weight")     == std::string::npos;
        quantizable &= name.find("loop_msg_query.weight") == std::string::npos;
        quantizable &= name.find("attn_rel_bias.weight")  == std::string::npos;
    }

    // a ggml_add operand
    if (arch == "quark") {
        quantizable &= name.find("attn_value_res_lambda") == std::string::npos;
    }

    // ggml_mul and ggml_add operands
    if (arch == "metis16") {
        quantizable &= name != "depth_mem_stream_gate.weight";
        quantizable &= name != "depth_mem_entry_bias.weight";
        quantizable &= name.find("stream_embd") == std::string::npos;
    }

    // a ggml_add operand
    if (arch == "glm5-next") {
        quantizable &= name.find("indexer_compressor_ape") == std::string::npos;
    }

    return quantizable;
}

// checks if we allow this tensor to be quantized (soft check)
// if quantizing the tensor would raise an exception or trigger an assert, consider adding to
// quant_tensor_is_quantizable() instead
static bool tensor_allows_quantization(const llama_model_quantize_params * params, const quant_model_attributes & attr, const ggml_tensor * tensor) {
    if (params->only_copy) { return false; }

    // quantize only 2D+ tensors (matrices, experts, conv kernels)
    if (ggml_n_dims(tensor) < 2) { return false; }

    const std::string name = ggml_get_name(tensor);
    const std::string & arch = attr.arch_name;

    // ends with 'weight'?
    bool quantize = name.rfind("weight") == name.size() - 6;

    // do not quantize tensors that break the model's graph
    quantize &= quant_tensor_is_quantizable(arch, name);

    quantize &= params->quantize_output_tensor || name != "output.weight";

    // do not quantize expert gating tensors
    quantize &= name.find("ffn_gate_inp.weight") == std::string::npos;

    // these are very small (e.g. 4x4)
    quantize &= name.find("altup")  == std::string::npos;
    quantize &= name.find("laurel") == std::string::npos;

    // these are not too big so keep them as it is
    quantize &= name.find("per_layer_model_proj") == std::string::npos;

    // limite: very small gates and dense connection mixers
    if (arch == "limite") {
        quantize &= name.find("attn_gate.weight")    == std::string::npos;
        quantize &= name.find("attn_ve_gate.weight") == std::string::npos;
        quantize &= name.find("mudd_")               == std::string::npos;
    }

    // inkling2: the loop tensors
    if (arch == "inkling2" || arch == "inkling2_loop") {
        quantize &= name.find(".loop_") == std::string::npos;
    }

    // quark: the small value residual projections stay F32
    if (arch == "quark") {
        quantize &= name.find("attn_value_res_") == std::string::npos;
    }

    // zaya1: the top-1 router and the grouped conv kernels stay F32
    if (arch == "zaya1") {
        quantize &= name.find("ffn_router_")  == std::string::npos;
        quantize &= name.find("cca_conv_grp") == std::string::npos;
    }

    // plamo2: the input of ssm_out is far above the range of F16, which the matmul uses for F16 and quantized weights
    if (arch == "plamo2") {
        quantize &= name.find("ssm_out.weight") == std::string::npos;
    }

    // do not quantize positional embeddings (BERT)
    quantize &= name != "position_embd.weight";

    // do not quantize LFM3-Audio's codec FSQ
    quantize &= name.rfind("a.gen.wav.quant.", 0) != 0;

    // do not quantize MiniMax's indexer projection weights, they are tiny
    quantize &= name.find("indexer.k_proj.weight") == std::string::npos;
    quantize &= name.find("indexer.q_proj.weight") == std::string::npos;

    // metis16: small control tensors that steer every layer; the hc_ tables (ne[0] = 4) would fall back to F16
    if (arch == "metis16") {
        quantize &= name.rfind("depth_mem_", 0) == std::string::npos;
        quantize &= name.rfind("cont_", 0)      == std::string::npos;
        quantize &= name.find("attn_pass_lora") == std::string::npos;
        quantize &= name.find("ffn_exp_embd")   == std::string::npos;
        quantize &= name.find("hc_")            == std::string::npos;
    }

    // kimi-k31: the indexer picks the top-k cells, so keep its projections accurate
    if (arch == "kimi-k31") {
        quantize &= name.find("indexer.attn_q_b") == std::string::npos;
        quantize &= name.find("indexer.attn_k")   == std::string::npos;
        quantize &= name.find("indexer.proj")     == std::string::npos;
    }

    // glm5-next
    if (arch == "glm5-next") {
        quantize &= name.find("hc_")                     == std::string::npos;
        quantize &= name.find("indexer.attn_q_b")        == std::string::npos;
        quantize &= name.find("indexer.attn_k")          == std::string::npos;
        quantize &= name.find("indexer.proj")            == std::string::npos;
        quantize &= name.find("indexer_compressor_gate") == std::string::npos;
        quantize &= name.find("ssm_f_a.weight")          == std::string::npos;
        quantize &= name.find("ssm_f_b.weight")          == std::string::npos;
        quantize &= name.find("ssm_g_a.weight")          == std::string::npos;
        quantize &= name.find("ssm_g_b.weight")          == std::string::npos;
        quantize &= name.find("ssm_beta.weight")         == std::string::npos;
        quantize &= name.find("attn_kv_a_mqa.weight")    == std::string::npos;
        quantize &= name.find("attn_k_b.weight")         == std::string::npos;
        quantize &= name.find("attn_v_b.weight")         == std::string::npos;
    }

    // xing4_0: do not quantize the MHC hyper-connection gate matrices
    // (the 1D hc_*_base / hc_*_scale tensors are already excluded by the n_dims < 2 rule)
    if (arch == "xing4_0") {
        quantize &= name.find("hc_") == std::string::npos;
    }

    // raon1_mini: mHC selectors and small RDA gate projections
    if (arch == "raon1") {
        quantize &= name.find("hc_")             == std::string::npos;
        quantize &= name.find("ssm_f_a.weight")  == std::string::npos;
        quantize &= name.find("ssm_f_b.weight")  == std::string::npos;
        quantize &= name.find("ssm_beta.weight") == std::string::npos;
        quantize &= name.find("ssm_rda.weight")  == std::string::npos;
    }

    // the decision head of vllm-decision2 is small and computed in F32
    if (arch == "vllm-decision2") {
        quantize &= name.compare(0, 9, "decision.") != 0;
    }

    // do not quantize RWKV's small yet 2D weights
    quantize &= name.find("time_mix_w0.weight") == std::string::npos;
    quantize &= name.find("time_mix_w1.weight") == std::string::npos;
    quantize &= name.find("time_mix_w2.weight") == std::string::npos;
    quantize &= name.find("time_mix_v0.weight") == std::string::npos;
    quantize &= name.find("time_mix_v1.weight") == std::string::npos;
    quantize &= name.find("time_mix_v2.weight") == std::string::npos;
    quantize &= name.find("time_mix_a0.weight") == std::string::npos;
    quantize &= name.find("time_mix_a1.weight") == std::string::npos;
    quantize &= name.find("time_mix_a2.weight") == std::string::npos;
    quantize &= name.find("time_mix_g1.weight") == std::string::npos;
    quantize &= name.find("time_mix_g2.weight") == std::string::npos;
    quantize &= name.find("time_mix_decay_w1.weight") == std::string::npos;
    quantize &= name.find("time_mix_decay_w2.weight") == std::string::npos;

    // do not quantize relative position bias (T5)
    quantize &= name.find("attn_rel_b.weight") == std::string::npos;

    // do not quantize specific multimodal tensors
    quantize &= name.find(".rel_pos") == std::string::npos;

    // audio codebook
    quantize &= name.find("mm.a.code_embd") == std::string::npos;

    return quantize;
}

// mapping from an incompatible target type to its block-size-32 substitute
static ggml_type fallback_type_for(const ggml_type target_type) {
    switch (target_type) {
        // types on the left, block size 256; types on the right, block size 32
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ4_XS: return GGML_TYPE_IQ4_NL;
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_PTQ1_0: return GGML_TYPE_Q4_0;
        case GGML_TYPE_Q4_K:   return GGML_TYPE_Q5_0;
        case GGML_TYPE_Q5_K:   return GGML_TYPE_Q5_1;
        case GGML_TYPE_Q6_K:   return GGML_TYPE_Q8_0;
        default:
            if (ggml_blck_size(target_type) <= 32) { return GGML_TYPE_COUNT; } // nothing smaller to demote to
            throw std::runtime_error(string_format("no tensor type fallback is defined for type %s", ggml_type_name(target_type)));
    }
}

// if rows % blocks == 0 returns the type itself, otherwise its block-32 fallback or F16
static ggml_type compatible_type_for(const ggml_tensor * t, const ggml_type type) {
    auto fits = [t](const ggml_type gq) {
        const int64_t blck = ggml_blck_size(gq);

        return blck <= 1 || t->ne[0] % blck == 0;
    };

    if (fits(type)) { return type; }
    const ggml_type fb = fallback_type_for(type);
    return fb != GGML_TYPE_COUNT && fits(fb) ? fb : GGML_TYPE_F16;
}

// incompatible tensor shapes are handled here - fallback to a compatible type
static ggml_type tensor_type_fallback(quantize_state_impl & qs, const ggml_tensor * t, const ggml_type target_type) {
    const int64_t ncols = t->ne[0];
    const int64_t qk_k = ggml_blck_size(target_type);
    if (ncols % qk_k == 0) { return target_type; } // this tensor's shape is compatible with this quant
    ++qs.n_fallback;
    LOG_WRN("warning: %-36s - ncols %6" PRId64 " not divisible by %3" PRId64 " (required for type %7s) ",
        t->name, ncols, qk_k, ggml_type_name(target_type));

    ggml_type fallback_type = fallback_type_for(target_type);
    if (fallback_type == GGML_TYPE_COUNT || ncols % ggml_blck_size(fallback_type) != 0) {
        //
        // the fallback return type is still not compatible for this tensor!
        //
        // most likely, this tensor's first dimension is not divisible by 32.
        // this is very rare. we can either abort the quantization, or
        // fallback to F16 / F32.
        //
        LOG_WRN("(WARNING: must use F16 due to unusual shape) ");
        fallback_type = GGML_TYPE_F16;
    }
    LOG_WRN("-> falling back to %7s\n", ggml_type_name(fallback_type));

    return fallback_type;
}

static double bits_per_weight(ggml_type t) {
    return 8.0 * ggml_type_size(t) / ggml_blck_size(t);
}

// select the target tensor type based on tensor category, ftype, and model arch
static ggml_type llama_tensor_get_type_impl(quantize_state_impl & qs, ggml_type new_type, const ggml_tensor * tensor, llama_ftype ftype, tensor_category category) {
    const std::string name = ggml_get_name(tensor);

    const std::string & arch = qs.attr.arch_name;
    auto use_more_bits = [](const int i_layer, const int n_layers) -> bool {
        return i_layer < n_layers / 8 || i_layer >= 7 * n_layers / 8 || (i_layer - n_layers / 8) % 3 == 2;
    };

    const int n_expert = std::max(1, (int)qs.attr.n_expert);
    auto layer_info = [n_expert] (int i_layer, int n_layer, const char * tname) {
        if (n_expert > 1) {
            // Experts may not be consecutive and simply dividing i_ffn_down by n_expert does not work,
            // so we need to parse the tensor name
            if (sscanf(tname, "blk.%d.", &i_layer) != 1) {
                // the blocks of a decision head use their own numbering, block N is treated like backbone layer N
                if (sscanf(tname, "dec.blk.%d.", &i_layer) == 1) {
                    return std::make_pair(i_layer, n_layer);
                }
                throw std::runtime_error(string_format("Failed to determine layer for tensor %s", tname));
            }
            if (i_layer < 0 || i_layer >= n_layer) { throw std::runtime_error(string_format("Bad layer %d for tensor %s. Must be in [0, %d)", i_layer, tname, n_layer)); }
        }

        return std::make_pair(i_layer, n_layer);
    };

    // by default, for glm5-next, don't let these tensors be quantized below Q8_0
    if (arch == "glm5-next" && (
        name.find("attn_q_a")      != std::string::npos ||
        name.find("attn_q_b")      != std::string::npos ||
        name.find("nextn.eh_proj") != std::string::npos))
    {
        switch (new_type) {
            case GGML_TYPE_F32:
            case GGML_TYPE_BF16:
            case GGML_TYPE_F16:
                break;
            default:
                return GGML_TYPE_Q8_0;
        }
    }

    // raon1_mini: at Q6_K and Q8_0, where the floors below do not apply, keep the MLA latent projections at source precision:
    // quantizing them costs +5.8% mean KL in Q8_0 for 44 MB. --pure and --tensor-type bypass this, as for the floors
    if (arch == "raon1" && (ftype == LLAMA_FTYPE_MOSTLY_Q6_K || ftype == LLAMA_FTYPE_MOSTLY_Q8_0) && (
        name.find("attn_kv_a_mqa.weight") != std::string::npos ||
        name.find("attn_k_b.weight")      != std::string::npos ||
        name.find("attn_v_b.weight")      != std::string::npos)) {
        return tensor->type;
    }

    // bumping to q8_0 is preferred since these tensors are not really big
    // TODO: nemotron 3 super shares ffn_latent and afmoe, bailingmoe3, dots3note, hy-v4, kimi-k3 and laguna share attn_gate.
    //       Widening the guard is likely a win there too, but it changes their files, so it wants a perplexity comparison per architecture first.
    if (arch == "muse-spark" && (category == TENSOR_CATEGORY_FFN_LATENT || category == TENSOR_CATEGORY_ATTENTION_GATE)) {
        if (ggml_is_quantized(new_type) && bits_per_weight(new_type) < bits_per_weight(GGML_TYPE_Q8_0)) { new_type = GGML_TYPE_Q8_0; }
    }

    // for arches that share the same tensor between the token embeddings and the output,
    // we quantize the token embeddings with the quantization of the output tensor
    if (category == TENSOR_CATEGORY_OUTPUT || (qs.has_tied_embeddings && category == TENSOR_CATEGORY_TOKEN_EMBD)) {
        if (qs.params->output_tensor_type < GGML_TYPE_COUNT) { new_type = qs.params->output_tensor_type; }
        else {
            const int64_t nx = tensor->ne[0];
            const int64_t qk_k = ggml_blck_size(new_type);

            if (ftype == LLAMA_FTYPE_MOSTLY_MXFP4_MOE) {
                new_type = GGML_TYPE_Q8_0;
            }
            else if (arch == "falcon" || nx % qk_k != 0) {
                new_type = GGML_TYPE_Q8_0;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ2_S  || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M   ||
                     ftype == LLAMA_FTYPE_MOSTLY_IQ1_M) {
                new_type = GGML_TYPE_Q5_K;
            }
            else if (new_type != GGML_TYPE_Q8_0) {
                new_type = GGML_TYPE_Q6_K;
            }
        }
    } else if (ftype == LLAMA_FTYPE_MOSTLY_MXFP4_MOE) {
        if (tensor_is_expert(name)) {
            // MoE   tensors -> MXFP4
            new_type = GGML_TYPE_MXFP4;
        } else {
            // other tensors -> Q8_0
            new_type = GGML_TYPE_Q8_0;
        }
    } else if (category == TENSOR_CATEGORY_TOKEN_EMBD) {
        if (qs.params->token_embedding_type < GGML_TYPE_COUNT) {
            new_type = qs.params->token_embedding_type;
        } else {
            if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS ||
                ftype == LLAMA_FTYPE_MOSTLY_IQ1_S   || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M) {
                new_type = GGML_TYPE_Q2_K;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M) {
                new_type = GGML_TYPE_IQ3_S;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
                new_type = GGML_TYPE_IQ3_S;
            }
            else if (ftype == LLAMA_FTYPE_MOSTLY_TQ1_0 || ftype == LLAMA_FTYPE_MOSTLY_TQ2_0 || ftype == LLAMA_FTYPE_MOSTLY_Q2_0 ||
                     ftype == LLAMA_FTYPE_MOSTLY_PTQ1_0) {
                new_type = GGML_TYPE_Q4_K;
            }
        }
    } else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S ||
               ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M    || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M) {
        if (category_is_attn_v(category)) {
            if (attr_n_gqa(qs.attr) >= 4 || qs.attr.n_expert >= 4) { new_type = GGML_TYPE_Q4_K; }
            else { new_type = ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M ? GGML_TYPE_IQ3_S : GGML_TYPE_Q2_K; }

            ++qs.i_attention_wv;
        }
        else if (qs.attr.n_expert == 8 && category == TENSOR_CATEGORY_ATTENTION_K) { new_type = GGML_TYPE_Q4_K; }
        else if (category == TENSOR_CATEGORY_FFN_DOWN) {
            if (qs.i_ffn_down < qs.n_ffn_down/8) {
                new_type = ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M ? GGML_TYPE_IQ3_S : GGML_TYPE_Q2_K;
            }

            ++qs.i_ffn_down;
        }
        else if (category == TENSOR_CATEGORY_ATTENTION_OUTPUT) {
            if (qs.attr.n_expert == 8) { new_type = GGML_TYPE_Q5_K; }
            else {
                if (ftype == LLAMA_FTYPE_MOSTLY_IQ1_S || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M) { new_type = GGML_TYPE_IQ2_XXS; }
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ2_S || ftype == LLAMA_FTYPE_MOSTLY_IQ2_M) { new_type = GGML_TYPE_IQ3_S; }
            }
        }
    } else if (category_is_attn_v(category)) {
        if      (ftype == LLAMA_FTYPE_MOSTLY_Q2_K) { new_type = attr_n_gqa(qs.attr) >= 4 ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S && attr_n_gqa(qs.attr) >= 4) { new_type = GGML_TYPE_Q4_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) {
            new_type = attr_n_gqa(qs.attr) >= 4 ? GGML_TYPE_Q4_K : !qs.has_imatrix ? GGML_TYPE_IQ3_S : GGML_TYPE_IQ3_XXS;
        }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S) && attr_n_gqa(qs.attr) >= 4) { new_type = GGML_TYPE_Q4_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M) { new_type = GGML_TYPE_Q4_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M) { new_type = qs.i_attention_wv < 2 ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) { new_type = GGML_TYPE_Q5_K; }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS) && attr_n_gqa(qs.attr) >= 4) { new_type = GGML_TYPE_Q5_K; }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M || ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M) &&
                use_more_bits(qs.i_attention_wv, qs.n_attention_wv)) { new_type = GGML_TYPE_Q6_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S && qs.i_attention_wv < 4) { new_type = GGML_TYPE_Q5_K; }
        if (attr_is_70b(qs.attr)) {
            // In the 70B model we have 8 heads sharing the same attn_v weights. As a result, the attn_v.weight tensor is
            // 8x smaller compared to attn_q.weight. Hence, we can get a nice boost in quantization accuracy with
            // nearly negligible increase in model size by quantizing this tensor with more bits:
            if (new_type == GGML_TYPE_Q3_K || new_type == GGML_TYPE_Q4_K) { new_type = GGML_TYPE_Q5_K; }
        }
        if (qs.attr.n_expert == 8) {
            // for the 8-expert model, bumping this to Q8_0 trades just ~128MB
            // TODO: explore better strategies
            new_type = GGML_TYPE_Q8_0;
        }

        ++qs.i_attention_wv;
    } else if (category == TENSOR_CATEGORY_ATTENTION_K) {
        if (qs.attr.n_expert == 8) {
            // TODO: explore better strategies
            new_type = GGML_TYPE_Q8_0;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS) { new_type = GGML_TYPE_IQ3_XXS; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) { new_type = GGML_TYPE_IQ2_S; }
    } else if (category == TENSOR_CATEGORY_ATTENTION_Q) {
        if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS) { new_type = GGML_TYPE_IQ3_XXS; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) { new_type = GGML_TYPE_IQ2_S; }
    } else if (category == TENSOR_CATEGORY_FFN_DOWN) {
        auto info = layer_info(qs.i_ffn_down, qs.n_ffn_down, name.c_str());
        int i_layer = info.first, n_layer = info.second;
        if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K) { new_type = GGML_TYPE_Q3_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S) { if (i_layer < n_layer/8) new_type = GGML_TYPE_Q4_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS && !qs.has_imatrix) { new_type = i_layer < n_layer / 8 ? GGML_TYPE_Q4_K : GGML_TYPE_Q3_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M) {
            new_type = i_layer < n_layer/16 ? GGML_TYPE_Q5_K
                     : arch != "falcon" || use_more_bits(i_layer, n_layer) ? GGML_TYPE_Q4_K
                     : GGML_TYPE_Q3_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M && (i_layer < n_layer / 8 || (qs.attr.n_expert == 8 && use_more_bits(i_layer, n_layer)))) {
            new_type = GGML_TYPE_Q4_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) { new_type = arch == "falcon" ? GGML_TYPE_Q4_K : GGML_TYPE_Q5_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M) {
            if (arch == "falcon") {
                new_type = i_layer < n_layer / 16 ? GGML_TYPE_Q6_K : use_more_bits(i_layer, n_layer) ? GGML_TYPE_Q5_K : GGML_TYPE_Q4_K;
            } else if (use_more_bits(i_layer, n_layer)) { new_type = GGML_TYPE_Q6_K; }
        }
        else if (i_layer < n_layer / 8 && (ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS) && !qs.has_imatrix) {
            new_type = GGML_TYPE_Q5_K;
        }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M && use_more_bits(i_layer, n_layer)) { new_type = GGML_TYPE_Q6_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S && arch != "falcon" && i_layer < n_layer/8) { new_type = GGML_TYPE_Q5_K; }
        else if ((ftype == LLAMA_FTYPE_MOSTLY_Q4_0 || ftype == LLAMA_FTYPE_MOSTLY_Q5_0) && qs.has_imatrix && i_layer < n_layer / 8) {
            // Safeguard against instability in the initial ffn_down layers, which can occur with Q4_0/Q5_0 quantization even when an imatrix is used.
            // The rationale is two-fold: first, to guarantee that the resulting quantization remains consistent with the pre-imatrix state,
            // and second, because Q4_1/Q5_1 tend to exhibit instability in ffn_down layers without an imatrix.
            new_type = ftype == LLAMA_FTYPE_MOSTLY_Q4_0 ? GGML_TYPE_Q4_1 : GGML_TYPE_Q5_1;
        }

        ++qs.i_ffn_down;
    } else if (category == TENSOR_CATEGORY_ATTENTION_OUTPUT) {
        if (arch != "falcon") {
            if (qs.attr.n_expert == 8) {
                if (ftype == LLAMA_FTYPE_MOSTLY_Q2_K   || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS ||
                    ftype == LLAMA_FTYPE_MOSTLY_Q3_K_S || ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M  || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL  ||
                    ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S || ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M  || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S  ||
                    ftype == LLAMA_FTYPE_MOSTLY_IQ3_M  || ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS) { new_type = GGML_TYPE_Q5_K; }
            } else {
                if      (ftype == LLAMA_FTYPE_MOSTLY_Q2_K   ) { new_type = GGML_TYPE_Q3_K; }
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS) { new_type = GGML_TYPE_IQ3_S; }
                else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M ) { new_type = GGML_TYPE_Q4_K; }
                else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L ) { new_type = GGML_TYPE_Q5_K; }
                else if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_M  ) { new_type = GGML_TYPE_Q4_K; }
            }
        } else if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L) { new_type = GGML_TYPE_Q4_K; }
    }
    else if (category == TENSOR_CATEGORY_ATTENTION_QKV) {
        if (ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M || ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L || ftype == LLAMA_FTYPE_MOSTLY_IQ3_M) { new_type = GGML_TYPE_Q4_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M) { new_type = GGML_TYPE_Q5_K; }
        else if (ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M) { new_type = GGML_TYPE_Q6_K; }
    }
    else if (category == TENSOR_CATEGORY_FFN_GATE) {
        auto info = layer_info(qs.i_ffn_gate, qs.n_ffn_gate, name.c_str());
        int i_layer = info.first, n_layer = info.second;
        if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS && i_layer >= n_layer / 8 && i_layer < 7 * n_layer / 8) { new_type = GGML_TYPE_IQ3_XXS; }

        ++qs.i_ffn_gate;
    }
    else if (category == TENSOR_CATEGORY_FFN_UP) {
        auto info = layer_info(qs.i_ffn_up, qs.n_ffn_up, name.c_str());
        int i_layer = info.first, n_layer = info.second;
        if (ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS && i_layer >= n_layer / 8 && i_layer < 7 * n_layer / 8) { new_type = GGML_TYPE_IQ3_XXS; }

        ++qs.i_ffn_up;
    }

    // raon1_mini: the dense attention projections and the shared expert carry most of the low-bit loss, attn_output and attn_gate most of all
    // only raise to a floor, after the counters above are updated, so the rest of the mixture does not change
    if (arch == "raon1" && ggml_is_quantized(new_type)) {
        const bool k_4_5 = ftype == LLAMA_FTYPE_MOSTLY_Q4_K_S || ftype == LLAMA_FTYPE_MOSTLY_Q4_K_M ||
                           ftype == LLAMA_FTYPE_MOSTLY_Q5_K_S || ftype == LLAMA_FTYPE_MOSTLY_Q5_K_M;
        // IQ4_XS/NL and the 1-3 bit K and IQ mixtures (not Q2_0, TQ1_0, TQ2_0 or Q1_0)
        const bool low   = ftype == LLAMA_FTYPE_MOSTLY_IQ4_XS  || ftype == LLAMA_FTYPE_MOSTLY_IQ4_NL ||
                           ftype == LLAMA_FTYPE_MOSTLY_Q3_K_S  || ftype == LLAMA_FTYPE_MOSTLY_Q3_K_M || ftype == LLAMA_FTYPE_MOSTLY_Q3_K_L ||
                           ftype == LLAMA_FTYPE_MOSTLY_IQ3_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ3_S  ||
                           ftype == LLAMA_FTYPE_MOSTLY_IQ3_M   || ftype == LLAMA_FTYPE_MOSTLY_Q2_K   || ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S ||
                           ftype == LLAMA_FTYPE_MOSTLY_IQ2_XXS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_XS || ftype == LLAMA_FTYPE_MOSTLY_IQ2_S  ||
                           ftype == LLAMA_FTYPE_MOSTLY_IQ2_M   || ftype == LLAMA_FTYPE_MOSTLY_IQ1_S  || ftype == LLAMA_FTYPE_MOSTLY_IQ1_M;
        ggml_type floor_type = GGML_TYPE_COUNT;
        if (category == TENSOR_CATEGORY_ATTENTION_OUTPUT || category == TENSOR_CATEGORY_ATTENTION_GATE) {
            floor_type = k_4_5 ? GGML_TYPE_Q8_0 : low ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        } else if (name.find("attn_q_a.weight") != std::string::npos || name.find("attn_q_b.weight")      != std::string::npos ||
                   name.find("attn_k_b.weight") != std::string::npos || name.find("attn_kv_a_mqa.weight") != std::string::npos ||
                   name.find("attn_v_b.weight") != std::string::npos || name.find("_shexp.weight")        != std::string::npos) {
            floor_type = k_4_5 || low ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        } else if (category == TENSOR_CATEGORY_ATTENTION_Q || category == TENSOR_CATEGORY_ATTENTION_K ||
                   category == TENSOR_CATEGORY_ATTENTION_V || name.find("ssm_g.weight") != std::string::npos) {
            floor_type = k_4_5 ? GGML_TYPE_Q6_K : GGML_TYPE_COUNT;
        }
        if (floor_type != GGML_TYPE_COUNT && bits_per_weight(new_type) < bits_per_weight(floor_type)) {
            new_type = floor_type;
        }
    }

    return new_type;
}

// determine the ggml_type that this tensor should be quantized to
static ggml_type llama_tensor_get_type(quantize_state_impl & qs,
    const llama_model_quantize_params * params,
    const ggml_tensor * tensor,
    const ggml_type default_type,
    const tensor_metadata & tm
) {
    if (params->target_bpw != -1.0f || params->target_size != -1) { return tensor->type; }
    if (!tensor_allows_quantization(params, qs.attr, tensor)) { return tensor->type; }
    if (params->token_embedding_type < GGML_TYPE_COUNT && tm.category == TENSOR_CATEGORY_TOKEN_EMBD) {
        // per_layer_token_embd follows --token-embedding-type by default, but it is a large
        // separate table, so let an explicit --tensor-type name it
        const bool named = std::strcmp(tensor->name, "per_layer_token_embd.weight") == 0 && tensor_type_override_for(qs, tensor->name) != GGML_TYPE_COUNT;
        if (!named) { return params->token_embedding_type; }
    }
    if (params->output_tensor_type < GGML_TYPE_COUNT && tm.category == TENSOR_CATEGORY_OUTPUT) { return params->output_tensor_type; }

    ggml_type new_type = default_type;

    // if the user provided tensor types, use those
    const ggml_type manual_type = tensor_type_override_for(qs, tensor->name);
    const bool manual = manual_type != GGML_TYPE_COUNT;
    if (manual && manual_type != new_type) {
        LOG_WRN("%s: %-36s - applying manual override: %s -> %s\n",
            __func__, tensor->name, ggml_type_name(new_type), ggml_type_name(manual_type));
        new_type = manual_type;
    }

    // get more optimal quantization type based on the tensor shape, layer, etc.
    // also run for manual overrides to advance the per-category layer counters
    if (ggml_is_quantized(default_type) && !params->pure) {
        const ggml_type auto_type = llama_tensor_get_type_impl(qs, default_type, tensor, params->ftype, tm.category);
        if (!manual) { new_type = auto_type; }
    }

    // if incompatible tensor shape, fallback to a compatible type
    if (ggml_is_quantized(new_type)) {
        new_type = tensor_type_fallback(qs, tensor, new_type);
    }

    return new_type;
}

// quantize rows [first_row, first_row + nrows), indexed globally across all expert matrices
// note: chunks never cross an expert boundary since each expert has its own imatrix slice
static size_t llama_tensor_quantize_impl(ggml_type new_type,
    const float * f32_data,
    void * new_data,
    const int64_t chunk_size,
    int64_t first_row,
    int64_t nrows,
    int64_t nrows_per_expert,
    int64_t n_per_row,
    const float * imatrix,
    std::vector<std::thread> & workers,
    const int nthread
) {
    const size_t row_size = ggml_row_size(new_type, n_per_row);

    auto imatrix_for_row = [=](int64_t row_global) {
        return imatrix ? imatrix + (row_global / nrows_per_expert) * n_per_row : nullptr;
    };

    if (nthread < 2) {
        // single-thread
        size_t new_size = 0;
        for (int64_t row = 0; row < nrows;) {
            const int64_t row_global = first_row + row;
            const int64_t this_nrow  = std::min(nrows - row, nrows_per_expert - row_global % nrows_per_expert);
            void * this_data = (char *) new_data + row * row_size;
            size_t this_size = ggml_quantize_chunk(new_type, f32_data + row * n_per_row, this_data, 0, this_nrow, n_per_row, imatrix_for_row(row_global));
            if (!ggml_validate_row_data(new_type, this_data, this_size)) { throw std::runtime_error("quantized data validation failed"); }

            new_size += this_size;
            row += this_nrow;
        }

        return new_size;
    }

    std::mutex mutex;
    int64_t counter = 0;
    size_t new_size = 0;
    bool valid = true;
    auto compute = [&mutex, &counter, &new_size, &valid, new_type, f32_data, new_data, chunk_size,
            first_row, nrows, nrows_per_expert, n_per_row, row_size, imatrix_for_row] {
        const int64_t nrows_per_chunk = chunk_size / n_per_row;
        size_t local_size = 0;
        while (true) {
            std::unique_lock<std::mutex> lock(mutex);
            if (counter >= nrows) {
                if (local_size > 0) { new_size += local_size; }
                break;
            }
            const int64_t row        = counter;
            const int64_t row_global = first_row + row;
            // stop at the expert boundary
            const int64_t this_nrow  = std::min(std::min(nrows - row, nrows_per_chunk), nrows_per_expert - row_global % nrows_per_expert);
            counter += this_nrow;
            lock.unlock();

            void * this_data = (char *) new_data + row * row_size;
            size_t this_size = ggml_quantize_chunk(new_type, f32_data + row * n_per_row, this_data, 0, this_nrow, n_per_row, imatrix_for_row(row_global));
            local_size += this_size;

            // validate the quantized data
            if (!ggml_validate_row_data(new_type, this_data, this_size)) {
                std::unique_lock<std::mutex> lock(mutex);
                valid = false;
                break;
            }
        }
    };

    for (int it = 0; it < nthread - 1; ++it) { workers.emplace_back(compute); }
    compute();
    for (auto & w : workers) { w.join(); }
    workers.clear();
    if (!valid) { throw std::runtime_error("quantized data validation failed"); }

    return new_size;
}

// source tensor
struct quant_tensor_weight {
    uint16_t      idx;  // split index
    size_t        offs; // data offset in the split file
    ggml_tensor * tensor;
};

// order by layer then by name
struct quant_weight_name_order {
    bool operator()(const std::string & a, const std::string & b) const {
        int a_layer = -1;
        int b_layer = -1;
        sscanf(a.c_str(), "blk.%d.", &a_layer);
        sscanf(b.c_str(), "blk.%d.", &b_layer);
        if (a_layer != b_layer) { return a_layer < b_layer; }

        return a < b;
    }
};

struct quant_file_closer {
    void operator()(FILE * f) const { std::fclose(f); }
};

using quant_file_ptr = std::unique_ptr<FILE, quant_file_closer>;

#ifdef QUANT_MMAP
// read-only mapping of the whole file
struct quant_mapping {
    uint8_t * addr = nullptr;
    size_t    size = 0;
#ifdef _WIN32
    HANDLE handle = nullptr;
#else
    std::vector<std::pair<size_t, size_t>> unmapped;
#endif

    quant_mapping(FILE * file, size_t file_size) : size(file_size) {
#ifdef _WIN32
        handle = CreateFileMappingA((HANDLE) _get_osfhandle(_fileno(file)), nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (handle == nullptr) { throw std::runtime_error(string_format("CreateFileMappingA failed: error %lu", GetLastError())); }

        addr = (uint8_t *) MapViewOfFile(handle, FILE_MAP_READ, 0, 0, 0);
        if (addr == nullptr) {
            const DWORD err = GetLastError();
            CloseHandle(handle);
            throw std::runtime_error(string_format("MapViewOfFile failed: error %lu", err));
        }
#else
        const int fd = fileno(file);
#ifdef __linux__
        const int err = posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);
        if (err != 0) { LOG_WRN("%s: posix_fadvise(.., POSIX_FADV_SEQUENTIAL) failed: %s\n", __func__, std::strerror(err)); }
#endif
        void * ptr = mmap(nullptr, size, PROT_READ, MAP_SHARED, fd, 0);
        if (ptr == MAP_FAILED) { throw std::runtime_error(string_format("mmap failed: %s", std::strerror(errno))); }

        addr = (uint8_t *) ptr;
#endif
    }

    quant_mapping(const quant_mapping &) = delete;
    quant_mapping & operator=(const quant_mapping &) = delete;

    ~quant_mapping() {
#ifdef _WIN32
        UnmapViewOfFile(addr);
        CloseHandle(handle);
#else
        std::sort(unmapped.begin(), unmapped.end());
        size_t pos = 0;
        for (const auto & [first, last] : unmapped) {
            if (pos < first) { munmap(addr + pos, first - pos); }
            pos = std::max(pos, last);
        }
        if (pos < size) { munmap(addr + pos, size - pos); }
#endif
    }

    void unmap(size_t first, size_t last) {
#ifdef _WIN32
        GGML_UNUSED(first);
        GGML_UNUSED(last);
#else
        const size_t page = (size_t) sysconf(_SC_PAGESIZE);
        first = (first + page - 1) / page * page;
        last  = last / page * page;
        if (first >= last) { return; }

        if (munmap(addr + first, last - first) != 0) {
            LOG_WRN("%s: munmap failed: %s\n", __func__, std::strerror(errno));
            return;
        }

        unmapped.emplace_back(first, last);
#endif
    }
};
#endif

// source model
struct quant_source {
    const llama_model_kv_override * kv_overrides = nullptr;

    std::vector<gguf_context_ptr> ggufs; // ggufs[0] holds model metadata
    std::vector<ggml_context_ptr> ctxs;
    std::vector<quant_file_ptr>   files;
#ifdef QUANT_MMAP
    std::vector<std::unique_ptr<quant_mapping>> mappings; // null where a file is read with fread
#endif

    std::map<std::string, quant_tensor_weight, quant_weight_name_order> weights;
    uint64_t n_elements = 0;
};

// read model metadata and override if needed
template <typename T>
static bool source_get_key(const quant_source & src, const std::string & key, T & result) {
    static_assert(std::is_same_v<T, std::string> || std::is_same_v<T, uint16_t> || std::is_same_v<T, uint32_t> || std::is_same_v<T, int32_t>);
    constexpr bool is_str = std::is_same_v<T, std::string>;

    for (const llama_model_kv_override * o = src.kv_overrides; o != nullptr && o->key[0] != 0; ++o) {
        if (key != o->key) { continue; }
        if (o->tag == (is_str ? LLAMA_KV_OVERRIDE_TYPE_STR : LLAMA_KV_OVERRIDE_TYPE_INT)) {
            if constexpr (is_str) { result = o->val_str; }
            else { result = (T) o->val_i64; }

            return true;
        }

        break;
    }

    const gguf_context * meta = src.ggufs[0].get();
    const int64_t kid = gguf_find_key(meta, key.c_str());
    if (kid < 0) { return false; }

    const gguf_type expected = is_str ? GGUF_TYPE_STRING :
        std::is_same_v<T, uint16_t> ? GGUF_TYPE_UINT16 :
        std::is_same_v<T, uint32_t> ? GGUF_TYPE_UINT32 : GGUF_TYPE_INT32;
    if (gguf_get_kv_type(meta, kid) != expected) {
        throw std::runtime_error(string_format("key %s has wrong type %s but expected type %s",
            key.c_str(), gguf_type_name(gguf_get_kv_type(meta, kid)), gguf_type_name(expected)));
    }

    if constexpr (is_str) { result = gguf_get_val_str(meta, kid); }
    else if constexpr (std::is_same_v<T, uint16_t>) { result = gguf_get_val_u16(meta, kid); }
    else if constexpr (std::is_same_v<T, uint32_t>) { result = gguf_get_val_u32(meta, kid); }
    else { result = gguf_get_val_i32(meta, kid); }

    return true;
}

static void source_add_split(quant_source & src, const std::string & path, gguf_context_ptr gguf, ggml_context_ptr ctx) {
    quant_file_ptr file(ggml_fopen(path.c_str(), "rb"));
    if (!file) { throw std::runtime_error(string_format("failed to open %s: %s", path.c_str(), std::strerror(errno))); }

    int64_t file_size = -1;
    if (quant_fseek(file.get(), 0, SEEK_END) == 0) { file_size = quant_ftell(file.get()); }
    if (file_size < 0) { throw std::runtime_error(string_format("failed to get the size of %s", path.c_str())); }

#ifdef QUANT_MMAP
    std::unique_ptr<quant_mapping> mapping;
    try {
        mapping = std::make_unique<quant_mapping>(file.get(), (size_t) file_size);
    } catch (const std::exception & e) {
        LOG_WRN("%s: cannot map %s (%s), reading it instead\n", __func__, path.c_str(), e.what());
    }
#endif

    const uint16_t idx = (uint16_t) src.files.size();
    for (ggml_tensor * cur = ggml_get_first_tensor(ctx.get()); cur; cur = ggml_get_next_tensor(ctx.get(), cur)) {
        if (src.weights.count(cur->name)) {
            throw std::runtime_error(string_format("invalid model: tensor '%s' is duplicated", ggml_get_name(cur)));
        }

        const int64_t tensor_idx = gguf_find_tensor(gguf.get(), ggml_get_name(cur));
        if (tensor_idx < 0) {
            throw std::runtime_error(string_format("tensor '%s' not found in the model", ggml_get_name(cur)));
        }

        const size_t offs = gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(), tensor_idx);
        if (offs + ggml_nbytes(cur) < offs || offs + ggml_nbytes(cur) > (size_t) file_size) {
            throw std::runtime_error(string_format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(cur)));
        }

        src.n_elements += ggml_nelements(cur);
        src.weights.emplace(cur->name, quant_tensor_weight{ idx, offs, cur });
    }

    src.ggufs.push_back(std::move(gguf));
    src.ctxs.push_back(std::move(ctx));
    src.files.push_back(std::move(file));
#ifdef QUANT_MMAP
    src.mappings.push_back(std::move(mapping));
#endif
}

// open the model file and, for a split model, the other splits
static void source_open(quant_source & src, const std::string & fname) {
    auto init = [](const std::string & path, ggml_context_ptr & ctx) {
        ggml_context * ctx_raw = nullptr;
        const gguf_init_params params = {
            /*.no_alloc = */ true,
            /*.ctx      = */ &ctx_raw,
        };

        gguf_context_ptr gguf { gguf_init_from_file(path.c_str(), params) };
        ctx.reset(ctx_raw);

        return gguf;
    };

    ggml_context_ptr ctx;
    gguf_context_ptr gguf = init(fname, ctx);
    if (!gguf) { throw std::runtime_error(string_format("failed to load model from %s", fname.c_str())); }
    source_add_split(src, fname, std::move(gguf), std::move(ctx));

    uint16_t n_split = 0;
    source_get_key(src, LLM_KV_SPLIT_COUNT, n_split);
    if (n_split <= 1) { return; }

    const std::string kv_split_no = LLM_KV_SPLIT_NO;
    uint16_t split_no = 0;
    if (!source_get_key(src, kv_split_no, split_no)) {
        throw std::runtime_error(string_format("key not found in model: %s", kv_split_no.c_str()));
    }

    if (split_no != 0) {
        throw std::runtime_error(string_format("illegal split file idx: %d (file: %s), model must be loaded with the first split", split_no, fname.c_str()));
    }

    std::vector<char> buf(fname.size() + 1, 0);
    const int prefix_len = llama_split_prefix(buf.data(), buf.size(), fname.c_str(), 0, n_split);
    if (prefix_len == 0) { throw std::runtime_error(string_format("invalid split file name: %s", fname.c_str())); }
    const std::string prefix(buf.data(), prefix_len);

    for (uint16_t i = 1; i < n_split; ++i) {
        const std::string path(buf.data(), llama_split_path(buf.data(), buf.size(), prefix.c_str(), i, n_split));
        gguf = init(path, ctx);
        if (!gguf) { throw std::runtime_error(string_format("failed to load GGUF split from %s", path.c_str())); }

        const int64_t kid = gguf_find_key(gguf.get(), kv_split_no.c_str());
        if (kid < 0) {
            throw std::runtime_error(string_format("missing key %s in GGUF split %s", kv_split_no.c_str(), path.c_str()));
        }

        if (gguf_get_kv_type(gguf.get(), kid) != GGUF_TYPE_UINT16) {
            throw std::runtime_error(string_format("invalid type for %s in GGUF split %s", kv_split_no.c_str(), path.c_str()));
        }

        if (gguf_get_val_u16(gguf.get(), kid) != i) {
            throw std::runtime_error(string_format("invalid split file idx: %d (file: %s), expected %d", gguf_get_val_u16(gguf.get(), kid), path.c_str(), i));
        }

        source_add_split(src, path, std::move(gguf), std::move(ctx));
    }

    const std::string kv_n_tensors = LLM_KV_SPLIT_TENSORS_COUNT;
    int32_t n_declared = 0;
    if (!source_get_key(src, kv_n_tensors, n_declared)) {
        throw std::runtime_error(string_format("key not found in model: %s", kv_n_tensors.c_str()));
    }

    if (n_declared != (int32_t) src.weights.size()) {
        throw std::runtime_error(string_format("corrupted model: %d tensors expected but %zu found", n_declared, src.weights.size()));
    }
}

// general.file_type else the most common tensor type marked as guessed
static llama_ftype source_ftype(const quant_source & src) {
    uint32_t ftype_val = 0;
    if (source_get_key(src, "general.file_type", ftype_val)) { return (llama_ftype) ftype_val; }

    std::map<ggml_type, uint32_t> n_type;
    uint32_t n_type_max = 0;
    ggml_type type_max = GGML_TYPE_F32;
    for (const auto & it : src.weights) {
        const ggml_type type = it.second.tensor->type;
        n_type[type]++;
        if (n_type_max < n_type[type]) {
            n_type_max = n_type[type];
            type_max   = type;
        }
    }

    llama_ftype ftype;
    switch (type_max) {
        case GGML_TYPE_F32:     ftype = LLAMA_FTYPE_ALL_F32;        break;
        case GGML_TYPE_F16:     ftype = LLAMA_FTYPE_MOSTLY_F16;     break;
        case GGML_TYPE_BF16:    ftype = LLAMA_FTYPE_MOSTLY_BF16;    break;
        case GGML_TYPE_Q4_0:    ftype = LLAMA_FTYPE_MOSTLY_Q4_0;    break;
        case GGML_TYPE_Q4_1:    ftype = LLAMA_FTYPE_MOSTLY_Q4_1;    break;
        case GGML_TYPE_Q5_0:    ftype = LLAMA_FTYPE_MOSTLY_Q5_0;    break;
        case GGML_TYPE_Q5_1:    ftype = LLAMA_FTYPE_MOSTLY_Q5_1;    break;
        case GGML_TYPE_Q8_0:    ftype = LLAMA_FTYPE_MOSTLY_Q8_0;    break;
        case GGML_TYPE_Q2_K:    ftype = LLAMA_FTYPE_MOSTLY_Q2_K;    break;
        case GGML_TYPE_Q3_K:    ftype = LLAMA_FTYPE_MOSTLY_Q3_K_M;  break;
        case GGML_TYPE_Q4_K:    ftype = LLAMA_FTYPE_MOSTLY_Q4_K_M;  break;
        case GGML_TYPE_Q5_K:    ftype = LLAMA_FTYPE_MOSTLY_Q5_K_M;  break;
        case GGML_TYPE_Q6_K:    ftype = LLAMA_FTYPE_MOSTLY_Q6_K;    break;
        case GGML_TYPE_TQ1_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ1_0;   break;
        case GGML_TYPE_TQ2_0:   ftype = LLAMA_FTYPE_MOSTLY_TQ2_0;   break;
        case GGML_TYPE_PTQ1_0:  ftype = LLAMA_FTYPE_MOSTLY_PTQ1_0;  break;
        case GGML_TYPE_IQ2_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ2_XXS; break;
        case GGML_TYPE_IQ2_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ2_XS;  break;
        case GGML_TYPE_IQ2_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ2_S;   break;
        case GGML_TYPE_IQ3_XXS: ftype = LLAMA_FTYPE_MOSTLY_IQ3_XXS; break;
        case GGML_TYPE_IQ1_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_S;   break;
        case GGML_TYPE_IQ1_M:   ftype = LLAMA_FTYPE_MOSTLY_IQ1_M;   break;
        case GGML_TYPE_IQ4_NL:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_NL;  break;
        case GGML_TYPE_IQ4_XS:  ftype = LLAMA_FTYPE_MOSTLY_IQ4_XS;  break;
        case GGML_TYPE_IQ3_S:   ftype = LLAMA_FTYPE_MOSTLY_IQ3_S;   break;
        case GGML_TYPE_NVFP4:   ftype = LLAMA_FTYPE_MOSTLY_NVFP4;   break;
        case GGML_TYPE_Q1_0:    ftype = LLAMA_FTYPE_MOSTLY_Q1_0;    break;
        case GGML_TYPE_Q2_0:    ftype = LLAMA_FTYPE_MOSTLY_Q2_0;    break;
        case GGML_TYPE_F8_E4M3: ftype = LLAMA_FTYPE_MOSTLY_F8_E4M3; break;
        default:
            {
                LOG_WRN("%s: unknown type %s\n", __func__, ggml_type_name(type_max));
                ftype = LLAMA_FTYPE_ALL_F32;
            } break;
    }

    return (llama_ftype) (ftype | LLAMA_FTYPE_GUESSED);
}

// the mapped bytes of a split, or null where the split is read with fread
static const uint8_t * source_mapped(const quant_source & src, uint16_t idx) {
#ifdef QUANT_MMAP
    const quant_mapping * mapping = src.mappings.at(idx).get();
    return mapping ? mapping->addr : nullptr;
#else
    GGML_UNUSED(src);
    GGML_UNUSED(idx);
    return nullptr;
#endif
}

// free the mapped pages of a tensor that is done
static void source_unmap(quant_source & src, const quant_tensor_weight & w) {
#ifdef QUANT_MMAP
    if (quant_mapping * mapping = src.mappings.at(w.idx).get()) { mapping->unmap(w.offs, w.offs + ggml_nbytes(w.tensor)); }
#else
    GGML_UNUSED(src);
    GGML_UNUSED(w);
#endif
}

// a byte range of a tensor, from the mapping or read into buf, with its rows checked
static const void * source_read(quant_source & src, const quant_tensor_weight & w, size_t offs, size_t size, void * buf) {
    GGML_ASSERT(offs + size <= ggml_nbytes(w.tensor));

    const void * data = buf;
    if (const uint8_t * mapped = source_mapped(src, w.idx)) {
        data = mapped + w.offs + offs;
    } else {
        GGML_ASSERT(buf != nullptr);
        FILE * file = src.files.at(w.idx).get();
        if (quant_fseek(file, (int64_t) (w.offs + offs), SEEK_SET) != 0 || std::fread(buf, 1, size, file) != size) {
            throw std::runtime_error(string_format("failed to read %zu bytes at offset %zu for tensor '%s'", size, w.offs + offs, ggml_get_name(w.tensor)));
        }
    }

    if (!ggml_validate_row_data(w.tensor->type, data, size)) {
        throw std::runtime_error(string_format("tensor '%s' has invalid data", ggml_get_name(w.tensor)));
    }

    return data;
}

// GGML_TYPE scores
struct type_scores {
    ggml_type type = GGML_TYPE_COUNT;
    float bpw = 0.0f;
    size_t bytes = 0;
    double error = 0.0;
    double mse = 0.0;
    double wce = 0.0;
};

// Tensor quantization type choice
struct type_choice {
    const quant_tensor_weight * w = nullptr;
    std::vector<type_scores> candidates;
    std::vector<type_scores> evaluations; // candidates before hull pruning
    int choice = -1;
    float min_bpw = 0.0;
    float max_bpw = 0.0;
    size_t n_elements = 0;
    float boost = 1.0f;
};

// Returns tensor type overrides that meet a global file size or bpw target.
// Tensors scored by an earlier call are not scored again
static std::unordered_map<std::string, ggml_type> target_bpw_type(
    quant_source & src,
    quantize_state_impl & qs,
    const std::vector<const quant_tensor_weight *> & tensors,
    const std::map<int, std::string> & mapped,
    const std::unordered_map<std::string, std::vector<float>> * values_data,
    const std::unordered_map<std::string, std::vector<float>> * activations_data,
    const std::unordered_map<std::string, std::vector<float>> * statistics_data,
    const std::vector<std::string> * stats_schema,
    const std::unordered_map<std::string, ggml_type> * locked_tensors,
    int nthread,
    const std::vector<type_choice> * scored = nullptr
) {
    bool interrupted = false;
    std::mutex interrupt_mutex;
    auto poll_interrupt = [&]() {
        if (!qs.params->abort_callback) { return false; }
        std::lock_guard<std::mutex> lock(interrupt_mutex);
        if (!interrupted) { interrupted = qs.params->abort_callback(qs.params->abort_callback_data); }
        return interrupted;
    };

    // Quantization types
    static constexpr ggml_type quant_types[] = {
        GGML_TYPE_IQ1_S,
        GGML_TYPE_IQ1_M,
        GGML_TYPE_IQ2_XXS,
        GGML_TYPE_IQ2_XS,
        GGML_TYPE_IQ2_S,
        GGML_TYPE_IQ3_XXS,
        GGML_TYPE_IQ3_S,
        GGML_TYPE_IQ4_XS,
        GGML_TYPE_IQ4_NL,
        GGML_TYPE_Q2_K,
        GGML_TYPE_Q3_K,
        GGML_TYPE_Q4_0,
        GGML_TYPE_Q4_1,
        GGML_TYPE_Q4_K,
        GGML_TYPE_Q5_0,
        GGML_TYPE_Q5_1,
        GGML_TYPE_Q5_K,
        GGML_TYPE_Q6_K,
        GGML_TYPE_Q8_0,
        GGML_TYPE_F16,
        GGML_TYPE_BF16,
    };

    static constexpr double TBT_EPSILON = 1e-12;
    static constexpr double TBT_INFINITY = std::numeric_limits<double>::infinity();
    static constexpr uint64_t BPW_STATE_MAGIC = 0x4250572d5632;    // "BPW-V2"
    static constexpr uint64_t PROBE_STATE_MAGIC = 0x444B4C2D5631;  // "DKL-V1"
    static constexpr uint64_t HASH_MAGIC = 0xeabada55cafed00d;
    static constexpr float ffn_down_boost = 6.0f;
    static constexpr float output_boost = 3.0f;
    static constexpr float tied_embd_boost = 2.5f;
    static constexpr float attn_v_boost = 1.25f;
    static constexpr float boost_taper = 2.2f; // boost starves other tensors below 2.2 bpw
    static constexpr double downward_threshold = 0.08; // potential gains smaller than 8% are not trusted
    const char * func = __func__;

    // --target-exclude must leave at least one quant type in the pool
    if (qs.has_ignored_types) {
        bool all_ignored = true;
        for (const ggml_type t : quant_types) {
            if (!qs.ignored_types[t]) { all_ignored = false; break; }
        }

        if (all_ignored) { throw std::runtime_error(string_format("%s: --target-exclude excludes every quant type in the selection pool\n", func)); }
    }

    // Degrade-one delta-KL rows by tensor and probe type
    std::map<std::pair<std::string, ggml_type>, double> probe_rows;
    for (const auto * p = qs.params->dkl_probes; p && p->name != nullptr; p++) {
        if (p->type < 0 || p->type >= GGML_TYPE_COUNT) {
            throw std::runtime_error(string_format("%s: probe row for %s has an invalid type %d\n",
                func, p->name, (int)p->type));
        }

        if (!probe_rows.emplace(std::make_pair(std::string(p->name), p->type), p->dkl).second) {
            throw std::runtime_error(string_format("%s: dKL probes repeat %s at %s\n",
                func, p->name, ggml_type_name(p->type)));
        }
    }

    const bool probed = !probe_rows.empty();
    const uint64_t state_magic = probed ? PROBE_STATE_MAGIC : BPW_STATE_MAGIC;

    // Tensor size in bytes for a given type
    auto tensor_bytes = [](const ggml_tensor * gt, const ggml_type gq) -> size_t {
        return (size_t)ggml_nrows(gt) * ggml_row_size(gq, gt->ne[0]);
    };

    // Tensor bpw for a given type
    auto tensor_bpw = [&](const ggml_tensor * gt, const ggml_type gq) -> double {
        return (double)tensor_bytes(gt, gq) * 8.0 / (double)ggml_nelements(gt);
    };

    // Check if tensor is compatible with quantization type
    auto is_compatible = [](const ggml_tensor * gt, const ggml_type gq) -> bool {
        const int64_t blck = ggml_blck_size(gq);
        return blck <= 1 || gt->ne[0] % blck == 0;
    };

    // Get suitable fallback for type
    auto make_compatible = [&](const ggml_tensor * gt, const ggml_type gq) -> ggml_type {
        return compatible_type_for(gt, gq);
    };

    // Check if tensor is an IQ type
    auto is_iq = [](const enum ggml_type gt) {
        switch (gt) {
            case GGML_TYPE_IQ1_S:
            case GGML_TYPE_IQ1_M:
            case GGML_TYPE_IQ2_XXS:
            case GGML_TYPE_IQ2_XS:
            case GGML_TYPE_IQ2_S:
            case GGML_TYPE_IQ3_XXS:
            case GGML_TYPE_IQ3_S:
            case GGML_TYPE_IQ4_NL:
            case GGML_TYPE_IQ4_XS:
                return true;
            default:
                return false;
        }
    };

    // Check if tensor can be quantized
    auto can_quantize = [&](const ggml_tensor * gt) -> bool {
        if (ggml_n_dims(gt) < 2 || ggml_n_dims(gt) > 3) { return false; } // skip 1D & 4D+ tensors
        return tensor_allows_quantization(qs.params, qs.attr, gt);
    };

    // DJB2 hashing algorithm
    auto djb2_hash = [&](const uint8_t * data, const size_t n, uint64_t h = 5381) -> uint64_t {
        for (size_t i = 0; i < n; ++i) { h = (h << 5) + h + data[i]; }
        return h ? h : HASH_MAGIC;
    };

    // Model ID from the metadata, the imatrix data and the pruned layers
    const uint64_t model_id = [&] {
        const size_t sz = gguf_get_meta_size(src.ggufs[0].get());
        std::vector<uint8_t> buf(sz);
        gguf_get_meta_data(src.ggufs[0].get(), buf.data());
        uint64_t h = djb2_hash(buf.data(), buf.size());
        auto hash_bytes = [&](const void * data, const size_t n) { h = djb2_hash((const uint8_t *)data, n, h); };
        auto hash_size = [&](const uint64_t n) { hash_bytes(& n, sizeof(n)); };

        for (const auto * m : { values_data, activations_data, statistics_data }) {
            const uint8_t present = m != nullptr;
            hash_bytes(& present, sizeof(present));
            if (!m) { continue; }

            // the maps have no fixed order
            std::vector<std::string> names;
            names.reserve(m->size());
            for (const auto & e : * m) { names.push_back(e.first); }
            std::sort(names.begin(), names.end());

            hash_size(names.size());
            for (const auto & name : names) {
                const std::vector<float> & v = m->at(name);
                hash_size(name.size());
                hash_bytes(name.data(), name.size());
                hash_size(v.size());
                hash_bytes(v.data(), v.size() * sizeof(float));
            }
        }

        const uint8_t has_schema = stats_schema != nullptr;
        hash_bytes(& has_schema, sizeof(has_schema));
        if (stats_schema) {
            hash_size(stats_schema->size());
            for (const auto & name : * stats_schema) {
                hash_size(name.size());
                hash_bytes(name.data(), name.size());
            }
        }

        for (const auto & [blk, num] : mapped) {
            const int32_t b = blk;
            hash_bytes(& b, sizeof(b));
            hash_size(num.size());
            hash_bytes(num.data(), num.size());
        }

        // sort by tensor name, then type
        for (const auto & [key, dkl] : probe_rows) {
            const std::string type_name = ggml_type_name(key.second);
            hash_size(key.first.size());
            hash_bytes(key.first.data(), key.first.size());
            hash_size(type_name.size());
            hash_bytes(type_name.data(), type_name.size());
            hash_bytes(& dkl, sizeof(dkl));
        }

        return h;
    }();

    std::string checkpoint_file;

    {
        char hex[17];
        std::string name;
        std::snprintf(hex, sizeof(hex), "%016" PRIx64, (uint64_t)model_id);
        source_get_key(src, "general.name", name);
        name.erase(0, name.find_last_of('/') + 1);
        std::replace(name.begin(), name.end(), ' ', '_');
        name.empty() ? checkpoint_file = qs.attr.arch_name : checkpoint_file = name;
        checkpoint_file += "-" + std::string(hex) + ".bpw_state";

        if (qs.params->state_file) {
            if (qs.params->state_file[0] != '\0') { checkpoint_file = qs.params->state_file; }
            const char * fname = checkpoint_file.c_str();
            FILE * f = std::fopen(fname, "rb");
            if (!f && errno == ENOENT) {
                f = std::fopen(fname, "wbx");
                if (!f) { throw std::runtime_error(string_format("%s: failed to open %s: %s\n", func, fname, std::strerror(errno))); }
                std::fclose(f);
                if (std::remove(fname) != 0) { LOG_WRN("%s: failed to remove %s: %s\n", func, fname, std::strerror(errno)); }
            } else {
                const bool readable = f && (std::fgetc(f) != EOF || !std::ferror(f));
                const int err = errno;
                if (f) { std::fclose(f); }
                if (!readable) { throw std::runtime_error(string_format("%s: failed to open %s: %s\n", func, fname, std::strerror(err))); }
            }
        }
    }

    // Save vector<type_choice> state to disk
    auto save_state = [&](const std::vector<type_choice> & all_tensors) {
        const std::string tmp = checkpoint_file + ".tmp";
        std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
        if (!ofs) {
            LOG_WRN("\n\t%s: failed to save progress to %s (open error)\n", func, tmp.c_str());
            return;
        }
        ofs.write((const char *)& state_magic, sizeof(state_magic));
        ofs.write((const char *)& model_id, sizeof(model_id));
        const uint64_t n = all_tensors.size();
        ofs.write((const char *)& n, sizeof(n));
        for (const auto & tn : all_tensors) {
            const std::string name = ggml_get_name(tn.w->tensor);
            const auto len = (uint32_t)name.size();
            ofs.write((const char *)& len, sizeof(len));
            ofs.write(name.data(), len);

            const auto & saved = probed ? tn.evaluations : tn.candidates;
            const uint64_t sz = saved.size();
            ofs.write((const char *)& sz, sizeof(sz));
            ofs.write((const char *)& tn.choice, sizeof(tn.choice));
            ofs.write((const char *)& tn.min_bpw, sizeof(tn.min_bpw));
            ofs.write((const char *)& tn.max_bpw, sizeof(tn.max_bpw));
            const uint64_t ne = tn.n_elements;
            ofs.write((const char *)& ne, sizeof(ne));

            for (const auto & c : saved) {
                const int32_t tp = c.type;
                const uint64_t bt = c.bytes;
                ofs.write((const char *)& tp, sizeof(tp));
                ofs.write((const char *)& c.bpw, sizeof(c.bpw));
                ofs.write((const char *)& bt, sizeof(bt));
                ofs.write((const char *)& c.error, sizeof(c.error));
            }
        }

        const bool werr = ofs.fail() || ofs.bad();
        ofs.close();
        if (werr || ofs.fail() || ofs.bad()) {
            std::remove(tmp.c_str());
            LOG_WRN("\n\t%s: failed to save progress to %s (write error)\n", func, tmp.c_str());
            return;
        }

        std::remove(checkpoint_file.c_str());
        if (std::rename(tmp.c_str(), checkpoint_file.c_str()) != 0) {
            LOG_WRN("\n\t%s: failed to save progress to %s (rename error), kept in %s\n", func, checkpoint_file.c_str(), tmp.c_str());
            return;
        }

        LOG_INF("\t%s: saved target progress for %zu tensors to %s\n", func, all_tensors.size(), checkpoint_file.c_str());
    };

    // Load vector<type_choice> state from disk
    auto load_state = [&]() -> std::unordered_map<std::string, type_choice> {
        std::ifstream ifs(checkpoint_file, std::ios::binary);
        if (!ifs) { return {}; }

        uint64_t magic = 0;
        uint64_t id = 0;
        ifs.read((char *)& magic, sizeof(magic));
        ifs.read((char *)& id, sizeof(id));
        if (magic == (probed ? BPW_STATE_MAGIC : PROBE_STATE_MAGIC)) {
            LOG_WRN("%s: %s holds scores from a previous run %s, rescoring\n",
                func, checkpoint_file.c_str(), probed ? "without dKL probes" : "with dKL probes");
            return {};
        }

        if (id != model_id) {
            LOG_WRN("%s: state file does not match this model, imatrix or pruned layers, ignoring\n", func);
            return {};
        }

        if (magic != state_magic) {
            LOG_WRN("%s: invalid state file, ignoring\n", func);
            return {};
        }

        std::unordered_map<std::string, type_choice> out;
        uint64_t n = 0;
        ifs.read((char *)& n, sizeof(n));
        for (uint64_t i = 0; i < n; ++i) {
            if (!ifs.good()) { break; }
            uint32_t len = 0;
            ifs.read((char *)& len, sizeof(len));
            if (len >= GGML_MAX_NAME) {
                LOG_WRN("%s: state file name length exceeds limits, ignoring\n", func);
                return {};
            }
            std::string name(len, '\0');
            ifs.read(name.data(), len);

            type_choice si;
            uint64_t sz = 0;
            ifs.read((char *)& sz, sizeof(sz));
            if (!ifs.good()) { break; }
            if (sz == 0 || sz > std::size(quant_types)) {
                LOG_WRN("%s: candidate count out of range, ignoring state file\n", func);
                return {};
            }
            ifs.read((char *)& si.choice, sizeof(si.choice));
            ifs.read((char *)& si.min_bpw, sizeof(si.min_bpw));
            ifs.read((char *)& si.max_bpw, sizeof(si.max_bpw));
            uint64_t ne = 0;
            ifs.read((char *)& ne, sizeof(ne));
            si.n_elements = (size_t)ne;

            si.candidates.resize(sz);
            for (auto & cd : si.candidates) {
                if (!ifs.good()) { break; }
                int32_t t = 0;
                uint64_t b = 0;
                ifs.read((char *)& t, sizeof(t));
                if (!ifs.good()) { break; }
                if (std::find(std::begin(quant_types), std::end(quant_types), t) == std::end(quant_types)) {
                    LOG_WRN("%s: candidate type is not in the selection pool, ignoring state file\n", func);
                    return {};
                }
                cd.type = (ggml_type)t;
                ifs.read((char *)& cd.bpw, sizeof(cd.bpw));
                ifs.read((char *)& b, sizeof(b));
                cd.bytes = (size_t)b;
                ifs.read((char *)& cd.error, sizeof(cd.error));
            }

            if (probed) { si.evaluations = si.candidates; }
            out.emplace(std::move(name), std::move(si));
        }

        if (!ifs.good()) {
            LOG_WRN("%s: state file truncated or read error, ignoring\n", func);
            return {};
        }

        LOG_INF("\t%s: using %s (data for %zu tensors loaded)\n", func, checkpoint_file.c_str(), out.size());
        return out;
    };

    // Check for interruptions and try save progress
    auto throw_if_aborted = [&](const std::vector<type_choice> & all_tensors) {
        if (interrupted) {
            if (qs.params->state_file) {
                if (qs.has_ignored_types) {
                    LOG_WRN("\n\t%s: interrupted; state checkpoint is not written while --target-exclude is active\n", func);
                } else {
                    LOG_INF("\n\t%s: interrupted, saving progress for %zu tensors to %s\n", func, all_tensors.size(), checkpoint_file.c_str());
                    save_state(all_tensors);
                }
            } else {
                LOG_INF("\n\t%s: interrupted\n", func);
            }

            throw std::runtime_error("interrupted");
        }
    };

    // Quality metrics
    struct quant_error {
        double error = std::numeric_limits<double>::infinity();
        double mse = 0.0;
        double wce = 0.0;
    };

    // Pre-calculated stats for MSE
    struct mse_cache {
        std::vector<double> row_sq_norm;
    };

    // Pre-calculated stats for WCE
    struct wce_cache {
        std::vector<double> row_sq_norm;
    };

    // Determine optimization strategy
    auto is_angle_sensitive = [](const std::string & name) -> bool {
        return name.find("attn_q.weight") != std::string::npos ||
               name.find("attn_k.weight") != std::string::npos ||
               name.find("attn_qkv.weight") != std::string::npos ||
               name.find("attn_q_a.weight") != std::string::npos ||
               name.find("attn_q_b.weight") != std::string::npos;
    };

    // Tensors sensitive to distortion in dot-product/inner-product calculations (TurboQuant)
    auto is_inner_product_sensitive = [](const std::string & name) -> bool {
        // Query/Key and variants (fused, latent, and enc/dec)
        if (name.find("attn_q") != std::string::npos || name.find("attn_k") != std::string::npos) { return true; }
        // Attention Output and variants (standard, enc/dec, cross-attn)
        if (name.find("attn_o") != std::string::npos) { return true; }
        // Value and variants
        if (name.find("attn_v") != std::string::npos) { return true; }

        return false;
    };

    // Estimate error for a given type using a sampled subset of rows
    auto compute_quant_error = [&](
        const ggml_tensor * t,
        const ggml_type quant_type,
        const std::vector<float> & f32_sample,
        const std::vector<int64_t> & rows_sample,
        const float * values_sample,
        const float * activations_sample,
        std::vector<uint8_t> & quantized_buffer,
        std::vector<float> & dequantized_buffer,
        const wce_cache * ref_wce = nullptr,
        const mse_cache * ref_mse = nullptr,
        const float * values_winsorized = nullptr
    ) -> quant_error
    {
        const int64_t n_per_row = t->ne[0];
        const int64_t ne2 = t->ne[2] > 0 ? t->ne[2] : 1;
        const size_t sample_elems = f32_sample.size();
        const size_t sample_rows = n_per_row > 0 ? sample_elems / (size_t)n_per_row : 0;

        quant_error qe;
        if (sample_rows == 0) {
            qe.error = 0.0;
            return qe;
        }

        const size_t row_sz = ggml_row_size(quant_type, n_per_row);
        constexpr size_t SAFETY_PADDING = 256;
        if (quantized_buffer.size() < row_sz + SAFETY_PADDING) { quantized_buffer.resize(row_sz + SAFETY_PADDING); }
        if (dequantized_buffer.size() < (size_t)n_per_row) { dequantized_buffer.resize((size_t)n_per_row); }

        const ggml_type_traits * traits = ggml_get_type_traits(quant_type);
        if (!traits || !traits->to_float) { return qe; }

        auto quant_dequant_row = [&](const float * src, float * dst, const float * v) {
            ggml_quantize_chunk(quant_type, src, quantized_buffer.data(), 0, 1, n_per_row, v);
            if (quant_type == GGML_TYPE_F16) { ggml_fp16_to_fp32_row((const ggml_fp16_t *)quantized_buffer.data(), dst, (int)n_per_row); }
            else if (quant_type == GGML_TYPE_BF16) { ggml_bf16_to_fp32_row((const ggml_bf16_t *)quantized_buffer.data(), dst, (int)n_per_row); }
            else { traits->to_float(quantized_buffer.data(), dst, (int)n_per_row); }
        };

        const bool has_vals = values_sample != nullptr;
        const bool has_acts = activations_sample != nullptr;
        const bool use_wce = has_acts && has_vals && is_angle_sensitive(t->name);
        const float * valw = values_winsorized ? values_winsorized : values_sample;

        // Sampled stats for MSE
        std::vector<double> local_row_sq_norm;
        const std::vector<double> * ptr_row_sq_norm = nullptr;

        // Setup reference stats pointers for MSE
        if (!use_wce) {
            if (ref_mse) {
                ptr_row_sq_norm = & ref_mse->row_sq_norm;
            } else {
                local_row_sq_norm.reserve(sample_rows);
                size_t off = 0;
                for (int64_t s = 0; s < ne2; ++s) {
                    const int64_t rs = rows_sample[s];
                    const float * val = has_vals ? valw + s * n_per_row : nullptr;
                    const float * act = has_acts ? activations_sample + s * n_per_row : nullptr;
                    for (int64_t r = 0; r < rs; ++r) {
                        const float * x = f32_sample.data() + off;
                        double sum = 0.0;
                        double bias_sum = 0.0;
                        if (val && act) {
                            for (int64_t j = 0; j < n_per_row; ++j) {
                                const double act_j = act[j];
                                const double variance = std::max(0.0, (double)val[j] - act_j * act_j);
                                sum += variance * x[j] * x[j];
                                bias_sum += act_j * x[j];
                            }
                            sum += bias_sum * bias_sum;
                        } else if (val) {
                            for (int64_t j = 0; j < n_per_row; ++j) { sum += std::max(0.0f, val[j]) * x[j] * x[j]; }
                        } else {
                            for (int64_t j = 0; j < n_per_row; ++j) { sum += x[j] * x[j]; }
                        }

                        local_row_sq_norm.push_back(sum);
                        off += (size_t)n_per_row;
                    }
                }

                ptr_row_sq_norm = & local_row_sq_norm;
            }
        }

        // Helper for trimmed mean
        auto trimmed_mean = [](std::vector<double> & v) -> double {
            const auto n = v.size();
            if (n == 0) { return 0.0; }
            if (n < 100) { return std::accumulate(v.begin(), v.end(), 0.0) / (double)n; }
            const auto k = (size_t)((double)n * 0.01); // trim 1% from each end
            std::nth_element(v.begin(), v.begin() + k, v.end());
            std::nth_element(v.begin() + k, v.end() - k, v.end());
            return std::accumulate(v.begin() + k, v.end() - k, 0.0) / std::max(1.0, (double)(n - 2 * k));
        };

        // Weighted Cosine Error (WCE)
        if (use_wce) {
            double total_cos_error = 0.0;
            size_t off = 0;
            size_t sample_idx = 0;

            const std::vector<double> * cached_norm_x = ref_wce && !ref_wce->row_sq_norm.empty() ? & ref_wce->row_sq_norm : nullptr;

            for (int64_t s = 0; s < ne2; ++s) {
                const int64_t rs = rows_sample[s];
                if (rs == 0) { continue; }

                const float * v  = values_sample + s * n_per_row;
                const float * vw = valw + s * n_per_row;
                double slice_sum = 0.0;

                for (int64_t r = 0; r < rs; ++r, ++sample_idx) {
                    const float * wx = f32_sample.data() + off;
                    float * wy = dequantized_buffer.data();
                    quant_dequant_row(wx, wy, v);

                    double dot = 0.0;
                    double ny = 0.0;
                    double nx = 0.0;
                    const bool calc_nx = !cached_norm_x;

                    if (calc_nx) {
                        for (int64_t j = 0; j < n_per_row; ++j) {
                            const double w = std::max(0.0f, vw[j]);
                            const double xj = wx[j];
                            const double yj = wy[j];
                            const double yw = yj * w;
                            dot += xj * yw;
                            ny += yj * yw;
                            nx += xj * xj * w;
                        }
                    } else {
                        nx = (* cached_norm_x)[sample_idx];
                        for (int64_t j = 0; j < n_per_row; ++j) {
                            const double w = std::max(0.0f, vw[j]);
                            const double yj = wy[j];
                            const double yw = yj * w;
                            dot += (double) wx[j] * yw;
                            ny += yj * yw;
                        }
                    }

                    // Cosine Distance
                    double cos_sim;
                    const double norm_prod = nx * ny;

                    if (norm_prod <= TBT_EPSILON) { cos_sim = nx <= TBT_EPSILON && ny <= TBT_EPSILON ? 1.0 : 0.0; }
                    else { cos_sim = dot / std::sqrt(norm_prod); }

                    if (cos_sim > 1.0) { cos_sim = 1.0; }
                    else if (cos_sim < -1.0) { cos_sim = -1.0; }

                    slice_sum += 1.0 - cos_sim;
                    off += (size_t) n_per_row;
                }

                const double nrows = t->ne[1];
                total_cos_error += slice_sum / (double)rs * (double)nrows;
            }

            qe.wce = total_cos_error;
            qe.error = qe.wce;
            return qe;
        }

        // Expected Output Error MSE (EOE-MSE)
        size_t off = 0;
        size_t row_idx = 0;
        double total_wmse = 0.0;

        for (int64_t s = 0; s < ne2; ++s) {
            const int64_t rs = rows_sample[s];
            if (rs == 0) { continue; }

            const float * val  = has_vals ? values_sample + s * n_per_row : nullptr;
            const float * mval = has_vals ? valw + s * n_per_row : nullptr;
            const float * act  = has_acts ? activations_sample + s * n_per_row : nullptr;

            std::vector<double> slice_mse_norm;
            slice_mse_norm.reserve(rs);

            for (int64_t r = 0; r < rs; ++r, ++row_idx) {
                const float * x = f32_sample.data() + off;
                float * y = dequantized_buffer.data();
                quant_dequant_row(x, y, val);

                double w_err = 0.0;
                double bias_num = 0.0;

                if (mval && act) {
                    for (int64_t j = 0; j < n_per_row; ++j) {
                        const double w = std::max(0.0f, mval[j]);
                        const double a = act[j];
                        const double e = (double)y[j] - (double)x[j];
                        w_err += w * e * e;
                        bias_num += a * e;
                    }
                    w_err += bias_num * bias_num;
                } else if (mval) {
                    for (int64_t j = 0; j < n_per_row; ++j) {
                        const double w = std::max(0.0f, mval[j]);
                        const double e = (double)y[j] - (double)x[j];
                        w_err += w * e * e;
                    }
                } else {
                    for (int64_t j = 0; j < n_per_row; ++j) {
                        const double e = (double)y[j] - (double)x[j];
                        w_err += e * e;
                    }
                }

                const double rsn = (* ptr_row_sq_norm)[row_idx];
                const double m_norm = rsn > TBT_EPSILON ? w_err / rsn : 0.0;
                slice_mse_norm.push_back(std::isfinite(m_norm) ? m_norm : TBT_INFINITY);

                off += (size_t)n_per_row;
            }

            const int64_t nrows = t->ne[1];
            const double slice_mean_mse = trimmed_mean(slice_mse_norm) * (double)nrows;

            total_wmse += slice_mean_mse;
        }

        qe.mse = total_wmse;
        qe.error = total_wmse;
        return qe;
    };

    std::unordered_map<std::string, type_choice> bpw_data;
    if (qs.params->state_file && !checkpoint_file.empty()) { bpw_data = load_state(); }

    auto has_side_data = [&](const auto * m, const std::string & name, const int64_t n2, const int64_t n_per_row) {
        if (!m) { return false; }
        auto it = m->find(name);
        if (it == m->end()) { return false; }
        const size_t req = (size_t) n2 * (size_t) n_per_row;
        const size_t sz = it->second.size();
        return sz == req || sz == (size_t) n_per_row;
    };

    // Look up stats used by CNIF
    enum { ENERGY, H_NORM, L2_DIST, COSSIM, PCC, N_STATS };
    const char * stat_names[N_STATS] = { "sum_sq", "h_norm", "l2_dist", "cossim", "pearson" };
    size_t stat_pos[N_STATS] = {};
    size_t min_stats = 0;
    bool use_cnif = statistics_data && !statistics_data->empty();
    for (int i = 0; use_cnif && i < N_STATS; ++i) {
        const size_t n = stats_schema ? stats_schema->size() : 0;
        size_t p = 0;
        while (p < n && (* stats_schema)[p] != stat_names[i]) { ++p; }
        if (p == n) {
            LOG_WRN("%s: statistics have no %s metric, skipping CNIF; model quality may be compromised\n", func, stat_names[i]);
            use_cnif = false;
        }
        stat_pos[i] = p;
        min_stats = std::max(min_stats, p + 1);
    }

    // Precompute the Centered‑Normalized Importance Factor (CNIF)
    std::unordered_map<std::string, float> cnif_scores;
    if (use_cnif) {
        struct tensor_score {
            std::string name;
            float score = 0.0f;
        };

        auto corr_error = [](float x) {
            if (!std::isfinite(x)) { return 0.0f; }
            return 1.0f - std::abs(std::clamp(x, -1.0f, 1.0f));
        };

        auto sort_scores = [](std::vector<tensor_score> & scores) {
            std::sort(scores.begin(), scores.end(), [](const tensor_score & a, const tensor_score & b) {
                return a.score < b.score || (a.score == b.score && a.name < b.name);
            });
        };

        auto median = [](const auto & values, auto get_value) {
            const size_t mid = values.size() / 2;
            if (values.size() % 2 != 0) { return get_value(values[mid]); }
            return 0.5f * (get_value(values[mid - 1]) + get_value(values[mid]));
        };

        auto rank = [&](std::vector<tensor_score> & scores, const float beta) {
            if (scores.empty()) { return; }

            sort_scores(scores);

            if (scores.size() == 1) {
                cnif_scores[scores[0].name] = 1.0f;
                return;
            }

            for (size_t i = 0; i < scores.size();) {
                size_t j = i + 1;
                while (j < scores.size() && std::abs(scores[j].score - scores[i].score) <= 1e-6f) { ++j; }

                const float p = 0.5f * (float)(i + j - 1) / (float)(scores.size() - 1);
                const float scale = std::exp(beta * (2.0f * p - 1.0f));
                for (size_t k = i; k < j; ++k) { cnif_scores[scores[k].name] = scale; }
                i = j;
            }
        };

        auto cnif = [&](std::vector<tensor_score> & scores, const float beta) {
            constexpr size_t min_scores = 8;
            constexpr float eps = 1e-6f;
            constexpr float mad_factor = 1.4826f; // Median Absolute Deviation estimator for normal distributions

            if (scores.size() < min_scores) {
                rank(scores, beta);
                return;
            }

            sort_scores(scores);

            const float med = median(scores, [](const tensor_score & s) { return s.score; });
            std::vector<float> deviations;
            deviations.reserve(scores.size());
            for (const auto & score : scores) { deviations.push_back(std::abs(score.score - med)); }

            std::sort(deviations.begin(), deviations.end());
            const float mad = median(deviations, [](float x) { return x; });
            if (mad <= eps) {
                rank(scores, beta);
                return;
            }

            const float inv_scale = 1.0f / (mad_factor * mad + eps);
            for (const auto & score : scores) {
                const float z = std::clamp((score.score - med) * inv_scale, -4.0f, 4.0f);
                cnif_scores[score.name] = std::exp(beta * std::tanh(0.8f * z));
            }
        };

        std::vector<tensor_score> mse_scores;
        std::vector<tensor_score> wce_scores;
        mse_scores.reserve(tensors.size());
        wce_scores.reserve(tensors.size());
        cnif_scores.reserve(tensors.size());

        for (const auto * tw : tensors) {
            const ggml_tensor * tensor = tw->tensor;
            if (!can_quantize(tensor)) { continue; }

            const std::string name = remap_imatrix(ggml_get_name(tensor), mapped);
            auto it = statistics_data->find(name);
            if (it == statistics_data->end() || it->second.size() < min_stats) { continue; }

            // Heads have no previous-layer counterpart so they stay outside the pool at cnif = 1.0
            if (tensor_name_match_token_embd(ggml_get_name(tensor)) || tensor_name_match_output_weight(ggml_get_name(tensor))) { continue; }

            const auto & ts = it->second;
            const float h_norm = std::isfinite(ts[stat_pos[H_NORM]]) ? std::clamp(ts[stat_pos[H_NORM]], 0.0f, 100.0f) : 100.0f;
            const float concentration = 1.0f - h_norm / 100.0f;
            const float energy = std::isfinite(ts[stat_pos[ENERGY]]) ? std::max(0.0f, ts[stat_pos[ENERGY]]) : 0.0f;
            const float l2_dist = std::isfinite(ts[stat_pos[L2_DIST]]) ? std::max(0.0f, ts[stat_pos[L2_DIST]]) : 0.0f;
            const float rel_l2 = l2_dist / (std::sqrt(energy) + TBT_EPSILON);
            const float density = rel_l2 / (1.0f + rel_l2);
            const float fragility = 0.5f * (corr_error(ts[stat_pos[COSSIM]]) + corr_error(ts[stat_pos[PCC]]));

            const int64_t n_per_row = tensor->ne[0];
            const int64_t ne2 = tensor->ne[2] > 0 ? tensor->ne[2] : 1;
            const bool has_vals = has_side_data(values_data, name, ne2, n_per_row);
            const bool has_acts = has_side_data(activations_data, name, ne2, n_per_row);
            const bool use_wce = has_vals && has_acts && is_angle_sensitive(name);

            // parameters tuned for better results at low bitrates (<= 4.5 bits)
            const float score = use_wce
                ? 0.75f * concentration + 0.15f * density + 0.10f * fragility
                : 0.40f * concentration + 0.35f * density + 0.25f * fragility;

            auto & scores = use_wce ? wce_scores : mse_scores;
            scores.push_back({ name, score });
        }

        cnif(mse_scores, 0.40f);
        cnif(wce_scores, 0.25f);
    }

    // Outlier mitigation (simulate TurboQuant rotation)
    auto outlier_smoothing = [&](const std::vector<float>& src, std::vector<float>& dst, const int64_t n_rows, const int64_t len) {
        dst.resize(src.size());
        for (int64_t r = 0; r < n_rows; ++r) {
            const float* src_row = src.data() + r * len;
            float* dst_row = dst.data() + r * len;

            // Fast variance estimation
            double mean_d = 0.0;
            double M2 = 0.0;
            for (int64_t i = 0; i < len; ++i) {
                double delta = src_row[i] - mean_d;
                mean_d += delta / (i + 1);
                M2 += delta * (src_row[i] - mean_d);
            }

            const float mean = mean_d;
            float variance = M2 / len;
            const float std_dev = std::sqrt(std::max(0.0f, variance));

            // Clip at 4 standard deviations to simulate the effect of rotation spreading the outlier energy
            float clip_val = 4.0f * std_dev;

            if (clip_val > 1e-4f) {
                for (int64_t i = 0; i < len; ++i) { dst_row[i] = std::clamp(src_row[i], mean - clip_val, mean + clip_val); }
            } else {
                std::memcpy(dst_row, src_row, len * sizeof(float));
            }
        }
    };

    // HMT Randomized SVD condition number estimator: kappa = sigma 1 / sigma 20. See https://arxiv.org/abs/0909.4061
    auto randomized_svd_condition_number = [&](const std::vector<float> & f32_sample, const int64_t n_per_row, const int64_t total_rows_sampled) -> float {
        constexpr int64_t target_rank = 25;
        constexpr int64_t k = 20;   // 20th singular value for condition number estimation
        constexpr float eps_norm = 1e-8f;
        constexpr float eps_eig = TBT_EPSILON;
        constexpr int jacobi_sweeps = 20;
        if (total_rows_sampled < 1 || n_per_row < 1) { return TBT_INFINITY; }

        const int64_t m = total_rows_sampled;
        const int64_t n = n_per_row;

        // Jacobi eigenvalue decomposition for symmetric matrix
        auto jacobi_diag = [&](std::vector<float> & A, const int64_t dim, const int max_sweeps) {
            for (int sweep = 0; sweep < max_sweeps; ++sweep) {
                bool converged = true;
                for (int64_t p = 0; p < dim - 1; ++p) {
                    for (int64_t q = p + 1; q < dim; ++q) {
                        const float app = A[p * dim + p];
                        const float aqq = A[q * dim + q];
                        const float apq = A[p * dim + q];
                        if (std::abs(apq) <= eps_eig) { continue; }
                        converged = false;

                        const float tau = (aqq - app) / (2.0f * apq);
                        const float t   = tau >= 0.0f
                            ? 1.0f / (tau + std::sqrt(1.0f + tau * tau))
                            : -1.0f / (-tau + std::sqrt(1.0f + tau * tau));
                        const float c   = 1.0f / std::sqrt(1.0f + t * t);
                        const float s   = c * t;

                        A[p * dim + p] = app - t * apq;
                        A[q * dim + q] = aqq + t * apq;
                        A[p * dim + q] = 0.0f;
                        A[q * dim + p] = 0.0f;

                        for (int64_t r = 0; r < dim; ++r) {
                            if (r == p || r == q) { continue; }
                            const float arp = A[r * dim + p];
                            const float arq = A[r * dim + q];
                            A[r * dim + p] = c * arp - s * arq;
                            A[p * dim + r] = A[r * dim + p];
                            A[r * dim + q] = s * arp + c * arq;
                            A[q * dim + r] = A[r * dim + q];
                        }
                    }
                }

                if (converged) { break; }
            }
        };

        auto matmul_a = [&](
            const std::vector<float> & A, const int64_t rows_a,
            const int64_t cols_a, const std::vector<float> & B,
            const int64_t cols_b, std::vector<float> & C
        )
        {
            C.assign((size_t)rows_a * (size_t)cols_b, 0.0f);
            for (int64_t i = 0; i < rows_a; ++i) {
                const size_t i_a = (size_t)i * (size_t)cols_a;
                const size_t i_c = (size_t)i * (size_t)cols_b;
                for (int64_t l = 0; l < cols_a; ++l) {
                    const float aik = A[i_a + (size_t)l];
                    if (aik == 0.0f) { continue; }
                    const size_t k_b = (size_t)l * (size_t)cols_b;
                    for (int64_t j = 0; j < cols_b; ++j) {
                        C[i_c + (size_t)j] += aik * B[k_b + (size_t)j];
                    }
                }
            }
        };

        // C = A^T * B  (A is rows_a x cols_a, B is rows_a x cols_b, C is cols_a x cols_b)
        auto matmul_b = [&](
            const std::vector<float> & A,
            const int64_t rows_a,
            const int64_t cols_a,
            const std::vector<float> & B, const int64_t cols_b,
            std::vector<float> & C
        )
        {
            C.assign((size_t)cols_a * (size_t)cols_b, 0.0f);
            for (int64_t i = 0; i < cols_a; ++i) {
                const size_t i_c = (size_t)i * (size_t)cols_b;
                for (int64_t l = 0; l < rows_a; ++l) {
                    const float aki = A[(size_t)l * (size_t)cols_a + (size_t)i];
                    if (aki == 0.0f) { continue; }
                    const size_t k_b = (size_t)l * (size_t)cols_b;
                    for (int64_t j = 0; j < cols_b; ++j) {
                        C[i_c + (size_t)j] += aki * B[k_b + (size_t)j];
                    }
                }
            }
        };

        // Modified Gram-Schmidt QR Decomposition. Q gets orthonormal columns from Y (Y is rows x cols)
        auto mgs_qr = [&](
            const std::vector<float> & Y,
            const int64_t rows, const int64_t cols,
            std::vector<float> & Q
        )
        {
            Q.assign((size_t)rows * (size_t)cols, 0.0f);
            std::vector<float> v(rows);
            for (int64_t j = 0; j < cols; ++j) {
                for (int64_t i = 0; i < rows; ++i) {
                    v[i] = Y[(size_t)i * (size_t)cols + (size_t)j];
                }

                for (int64_t b = 0; b < j; ++b) {
                    double dot = 0.0;
                    for (int64_t i = 0; i < rows; ++i) {
                        dot += (double)v[i] * (double)Q[(size_t)i * (size_t)cols + (size_t)b];
                    }
                    for (int64_t i = 0; i < rows; ++i) {
                        v[i] -= (float)dot * Q[(size_t)i * (size_t)cols + (size_t)b];
                    }
                }

                double norm_sq = 0.0;
                for (int64_t i = 0; i < rows; ++i) {
                    norm_sq += (double)v[i] * (double)v[i];
                }

                const float norm = std::sqrt((float)norm_sq);
                if (norm > eps_norm) {
                    const float inv = 1.0f / norm;
                    for (int64_t i = 0; i < rows; ++i) {
                        Q[(size_t)i * (size_t)cols + (size_t)j] = v[i] * inv;
                    }
                }
            }
        };

        // Filter and row-normalize valid rows (exclude NaN/Inf and near zero norm rows)
        std::vector<float> norm_matrix;
        norm_matrix.reserve((size_t)m * (size_t)n);
        for (int64_t r = 0; r < m; ++r) {
            const float * row = f32_sample.data() + r * n;
            double l2_sq = 0.0;
            for (int64_t j = 0; j < n; ++j) {
                const float val = row[j];
                if (!std::isfinite(val)) { l2_sq = -1.0; break; }
                l2_sq += (double)val * (double)val;
            }

            if (l2_sq < 0.0) { continue; }
            const float l2 = std::sqrt((float)l2_sq);
            if (l2 <= eps_norm) { continue; }
            const float inv_l2 = 1.0f / l2;
            const size_t cur = norm_matrix.size();
            norm_matrix.resize(cur + (size_t)n);
            float * dst = norm_matrix.data() + cur;
            for (int64_t j = 0; j < n; ++j) { dst[j] = row[j] * inv_l2; }
        }

        const int64_t valid_m = (int64_t)norm_matrix.size() / n;
        if (valid_m < 2) { return TBT_INFINITY; }
        const bool hmt_direct = valid_m >= target_rank;
        const bool hmt_transpose = !hmt_direct && n >= target_rank;

        // Deterministic random Gaussian projection using Golden Ratio * Random Scrambling Hashing
        std::mt19937 rng((uint64_t)(n_per_row * 0x9E3779B97F4A7C15ULL + valid_m * 0xBF58476D1CE4E5B9ULL));
        std::normal_distribution<float> normal(0.0f, 1.0f);

        // Estimate the condition number (kappa)
        auto condition_number = [&](const std::vector<float> & eigenvalues) -> float {
            if ((int64_t)eigenvalues.size() < k) { return TBT_INFINITY; }
            const float sigma_max = std::sqrt(std::max(0.0f, eigenvalues[0]));
            const float sigma_min = std::sqrt(std::max(0.0f, eigenvalues[k - 1]));
            if (sigma_min <= eps_eig) { return TBT_INFINITY; }

            return sigma_max / sigma_min;
        };

        if (hmt_direct) {
            // HMT on A (valid_m x n) with q=1 power iteration
            std::vector<float> Omega((size_t)n * (size_t)target_rank);
            for (auto & v : Omega) { v = normal(rng); }

            std::vector<float> Y0;
            std::vector<float> Z;
            std::vector<float> Y1;
            std::vector<float> Q;
            std::vector<float> B;
            std::vector<float> C;
            matmul_a(norm_matrix, valid_m, n, Omega, target_rank, Y0);  // Y0 = A * Omega
            matmul_b(norm_matrix, valid_m, n, Y0, target_rank, Z);      // Z = A^T * Y0
            matmul_a(norm_matrix, valid_m, n, Z, target_rank, Y1);      // Y1 = A * Z
            mgs_qr(Y1, valid_m, target_rank, Q);
            matmul_b(Q, valid_m, target_rank, norm_matrix, n, B);       // B = Q^T * A

            // C = B * B^T (target_rank x target_rank)
            C.assign((size_t)target_rank * (size_t)target_rank, 0.0f);
            for (int64_t i = 0; i < target_rank; ++i) {
                for (int64_t j = 0; j < target_rank; ++j) {
                    double sum = 0.0;
                    for (int64_t l = 0; l < n; ++l) {
                        sum += (double)B[(size_t)i * (size_t)n + (size_t)l] * (double)B[(size_t)j * (size_t)n + (size_t)l];
                    }

                    C[(size_t)i * (size_t)target_rank + (size_t)j] = (float)sum;
                }
            }

            jacobi_diag(C, target_rank, jacobi_sweeps);
            std::vector<float> eigenvalues;
            eigenvalues.reserve(target_rank);
            for (int64_t i = 0; i < target_rank; ++i) { eigenvalues.push_back(C[i * target_rank + i]); }
            std::sort(eigenvalues.begin(), eigenvalues.end(), std::greater<float>());

            return condition_number(eigenvalues);
        }

        if (hmt_transpose) {
            // HMT on A^T (n x valid_m) with q=1 power iteration
            std::vector<float> Omega((size_t)valid_m * (size_t)target_rank);
            for (auto & v : Omega) { v = normal(rng); }

            std::vector<float> Y0;
            std::vector<float> Z;
            std::vector<float> Y1;
            std::vector<float> Q;
            std::vector<float> B;
            std::vector<float> C;
            matmul_b(norm_matrix, valid_m, n, Omega, target_rank, Y0);   // Y0 = A^T * Omega
            matmul_a(norm_matrix, valid_m, n, Y0, target_rank, Z);       // Z = A * Y0
            matmul_b(norm_matrix, valid_m, n, Z, target_rank, Y1);       // Y1 = A^T * Z
            mgs_qr(Y1, n, target_rank, Q);

            // B = Q^T * A^T  (target_rank x valid_m)
            B.assign((size_t)target_rank * (size_t)valid_m, 0.0f);
            for (int64_t j = 0; j < target_rank; ++j) {
                for (int64_t k = 0; k < valid_m; ++k) {
                    double sum = 0.0;
                    for (int64_t i = 0; i < n; ++i) {
                        sum += (double)Q[(size_t)i * (size_t)target_rank + (size_t)j] * (double)norm_matrix[(size_t)k * (size_t)n + (size_t)i];
                    }

                    B[(size_t)j * (size_t)valid_m + (size_t)k] = (float)sum;
                }
            }

            // C = B * B^T (target_rank x target_rank)
            C.assign((size_t)target_rank * (size_t)target_rank, 0.0f);
            for (int64_t i = 0; i < target_rank; ++i) {
                for (int64_t j = 0; j < target_rank; ++j) {
                    double sum = 0.0;
                    for (int64_t l = 0; l < valid_m; ++l) {
                        sum += (double)B[(size_t)i * (size_t)valid_m + (size_t)l] * (double)B[(size_t)j * (size_t)valid_m + (size_t)l];
                    }

                    C[(size_t)i * (size_t)target_rank + (size_t)j] = (float)sum;
                }
            }

            jacobi_diag(C, target_rank, jacobi_sweeps);
            std::vector<float> eigenvalues;
            eigenvalues.reserve(target_rank);
            for (int64_t i = 0; i < target_rank; ++i) { eigenvalues.push_back(C[i * target_rank + i]); }
            std::sort(eigenvalues.begin(), eigenvalues.end(), std::greater<float>());

            return condition_number(eigenvalues);
        }

        // Fallback: full thin SVD via Gram matrix of smaller dimension + Jacobi
        const bool gram_rows = valid_m <= n;
        if (gram_rows) {
            const int64_t gram_dim = valid_m;
            std::vector<float> G((size_t)gram_dim * (size_t)gram_dim, 0.0f);
            for (int64_t i = 0; i < gram_dim; ++i) {
                for (int64_t j = i; j < gram_dim; ++j) {
                    double sum = 0.0;
                    for (int64_t l = 0; l < n; ++l) {
                        sum += (double)norm_matrix[(size_t)i * (size_t)n + (size_t)l] * (double)norm_matrix[(size_t)j * (size_t)n + (size_t)l];
                    }

                    G[(size_t)i * (size_t)gram_dim + (size_t)j] = (float)sum;
                    G[(size_t)j * (size_t)gram_dim + (size_t)i] = (float)sum;
                }
            }

            jacobi_diag(G, gram_dim, jacobi_sweeps);
            std::vector<float> eigenvalues;
            eigenvalues.reserve(gram_dim);
            for (int64_t i = 0; i < gram_dim; ++i) { eigenvalues.push_back(G[i * gram_dim + i]); }
            std::sort(eigenvalues.begin(), eigenvalues.end(), std::greater<float>());

            return condition_number(eigenvalues);
        }

        // G = A^T * A (n x n)
        const int64_t gram_dim = n;
        std::vector<float> G((size_t)gram_dim * (size_t)gram_dim, 0.0f);
        for (int64_t i = 0; i < gram_dim; ++i) {
            for (int64_t j = i; j < gram_dim; ++j) {
                double sum = 0.0;
                for (int64_t l = 0; l < valid_m; ++l) {
                    sum += (double)norm_matrix[(size_t)l * (size_t)n + (size_t)i] * (double)norm_matrix[(size_t)l * (size_t)n + (size_t)j];
                }

                G[(size_t)i * (size_t)gram_dim + (size_t)j] = (float)sum;
                G[(size_t)j * (size_t)gram_dim + (size_t)i] = (float)sum;
            }
        }

        jacobi_diag(G, gram_dim, jacobi_sweeps);
        std::vector<float> eigenvalues;
        eigenvalues.reserve(gram_dim);
        for (int64_t i = 0; i < gram_dim; ++i) { eigenvalues.push_back(G[i * gram_dim + i]); }
        std::sort(eigenvalues.begin(), eigenvalues.end(), std::greater<float>());

        return condition_number(eigenvalues);
    };

    // Map [1, ∞) to [1, M]; alpha controls mapping aggressiveness towards M
    auto squash_kappa = [](float kappa) -> float {
        constexpr float M = 5.0f;
        constexpr float alpha = 0.15f;
        if (!std::isfinite(kappa)) { return M; }

        return 1.0f + (M - 1.0f) * std::tanh(alpha * std::log(kappa));
    };

    auto simplify_pareto = [&](std::vector<type_scores> & candidates) {
        std::sort(candidates.begin(), candidates.end(), [](const auto& a, const auto& b) {
            return a.bytes < b.bytes || (a.bytes == b.bytes && (a.error < b.error || (a.error == b.error && a.type < b.type)));
        });
        candidates.erase(std::unique(candidates.begin(), candidates.end(),
            [](const auto & a, const auto &b) { return a.bytes == b.bytes; }), candidates.end());

        std::vector<type_scores> hull;
        double min_err = TBT_INFINITY;
        for(const auto & c : candidates) {
            if (c.error < min_err) {
                min_err = c.error;
                hull.push_back(c);
            }
        }

        candidates = std::move(hull);
        if (candidates.size() < 3) { return; }
        std::vector<type_scores> convex;
        auto cross = [](const auto& a, const auto& b, const auto& c) {
            return ((double)b.bytes - (double)a.bytes) * (c.error - a.error) - ((double)c.bytes - (double)a.bytes) * (b.error - a.error);
        };

        for (const auto & c : candidates) {
            while (convex.size() >= 2 && cross(convex[convex.size()-2], convex.back(), c) <= TBT_EPSILON) { convex.pop_back(); }
            convex.push_back(c);
        }

        candidates = std::move(convex);
    };

    // Parallelize tensor processing (courtesy of https://github.com/ddh0)
    const int n_workers = std::max(1, std::min(nthread, (int) tensors.size()));
    const size_t max_buf_worker = std::max<size_t>(1, (qs.params->max_buf_size ? qs.params->max_buf_size : LLAMA_QUANT_MAX_BUF_SIZE) / n_workers);

    auto process_tensor = [&](
        const quant_tensor_weight * tw,
        std::vector<quant_no_init<uint8_t>> & thread_local_buffer,
        std::vector<float> & f32_sample,
        std::vector<float> & smoothed_sample,
        std::vector<float> & val_cache,
        std::vector<float> & act_cache,
        std::mutex & loader_mutex,
        std::mutex & log_mutex
    ) -> std::optional<type_choice>
    {
        ggml_tensor * tensor = tw->tensor;
        struct tensor_guard {
            ggml_tensor * t;
            void * orig;
            ~tensor_guard() { t->data = orig; }
        } guard{tensor, tensor->data};

        const std::string name = ggml_get_name(tensor);
        if (poll_interrupt()) { return std::nullopt; }

        const std::string remapped_name = remap_imatrix(name, mapped);

        // Check cache
        if (auto tn = bpw_data.find(name); tn != bpw_data.end()) {
            type_choice tc;
            tc.w = tw;
            tc.candidates = tn->second.candidates;
            tc.choice = tn->second.choice;
            tc.min_bpw = tn->second.min_bpw;
            tc.max_bpw = tn->second.max_bpw;
            tc.n_elements = tn->second.n_elements ? tn->second.n_elements : (size_t)ggml_nelements(tensor);
            // remove ignored types
            if (qs.has_ignored_types) {
                tc.candidates.erase(std::remove_if(tc.candidates.begin(), tc.candidates.end(),
                    [&](const type_scores & c) { return c.type >= 0 && c.type < GGML_TYPE_COUNT && qs.ignored_types[c.type]; }),
                    tc.candidates.end());

                if (tc.candidates.empty()) {
                    // locked tensors are exempt
                    const bool is_locked = locked_tensors && locked_tensors->find(name) != locked_tensors->end();
                    if (!is_locked) {
                        throw std::runtime_error(string_format("%s: tensor '%s' has %zu quant type candidates left after --target-exclude\n", func, name.c_str(), tc.candidates.size()));
                    }

                    type_scores fb;
                    fb.type = tensor->type;
                    fb.bytes = ggml_nbytes(tensor);
                    fb.bpw = fb.bytes * 8.0f / tc.n_elements;
                    tc.candidates.push_back(fb);
                }

                tc.choice = 0;
            }

            // probed checkpoints hold candidates before pruning
            if (probed) {
                tc.evaluations = tc.candidates;
                simplify_pareto(tc.candidates);
                tc.choice = 0;
                tc.min_bpw = tc.candidates.front().bpw;
                tc.max_bpw = tc.candidates.back().bpw;
            }

            return tc;
        }

        {
            std::lock_guard<std::mutex> lock(log_mutex);
            LOG_INF("\t%s: - processing tensor %45s \t(%12" PRId64 " elements)\n", func, name.c_str(), ggml_nelements(tensor));
        }

        const size_t tensor_nbytes = ggml_nbytes(tensor);
        const size_t row_nbytes = ggml_row_size(tensor->type, tensor->ne[0]);
        const bool mapped = source_mapped(src, tw->idx) != nullptr;
        const bool stream_rows = !mapped && tensor_nbytes > max_buf_worker;

        if (!stream_rows) {
            if (!mapped && thread_local_buffer.size() < tensor_nbytes) { thread_local_buffer.resize(tensor_nbytes); }
            std::lock_guard<std::mutex> lock(loader_mutex);
            tensor->data = const_cast<void *>(source_read(src, *tw, 0, tensor_nbytes, thread_local_buffer.data()));
        } else if (thread_local_buffer.size() < row_nbytes) {
            thread_local_buffer.resize(row_nbytes);
        }

        auto load_row = [&](const int64_t slice, const int64_t row) -> const uint8_t * {
            const size_t offs = ((size_t) slice*tensor->ne[1] + row) * row_nbytes;
            if (!stream_rows) { return (const uint8_t *) tensor->data + offs; }
            std::lock_guard<std::mutex> lock(loader_mutex);
            return (const uint8_t *) source_read(src, *tw, offs, row_nbytes, thread_local_buffer.data());
        };

        // Sampling
        const int64_t n_per_row = tensor->ne[0];
        const int64_t nrows_total = tensor->ne[1];
        const int64_t ne2 = tensor->ne[2] > 0 ? tensor->ne[2] : 1;

        // Compute rows based on tensor shape and slice count
        auto sample_count = [&](const int64_t n, const int64_t rows, const int64_t n2, const bool has_acts) {
            constexpr double k_scale = 1.0;
            const double tensor_budget = (has_acts ? 1.0 : 0.5) * k_scale * 1024.0 * 1024.0;
            const double scale = std::clamp(std::sqrt(std::max(1.0, (double)rows) / 4096.0), 0.5, 2.0); // more rows for large tensors
            const double slice_budget = tensor_budget * scale / std::max<int64_t>(1, n2);
            const int64_t min_r = (has_acts ? 512 : 256) * (int64_t)k_scale;
            const int64_t max_r = 4096 * (int64_t)k_scale;
            int64_t tr = std::llround(slice_budget / std::max<int64_t>(1, n));
            tr = std::max<int64_t>(min_r, std::min<int64_t>(tr, std::min<int64_t>(rows, max_r)));
            if (rows <= min_r * 2) { tr = rows; }
            return tr;
        };

        const int64_t rows_to_sample = sample_count(n_per_row, nrows_total, ne2, activations_data != nullptr);
        f32_sample.clear();
        f32_sample.reserve((size_t)ne2 * (size_t)std::min(nrows_total, rows_to_sample) * (size_t)n_per_row);
        std::vector<int64_t> rows_sample(ne2, 0);

        // Populate f32_sample
        {
            const ggml_type src_type = tensor->type;
            const ggml_type_traits * traits = ggml_get_type_traits(src_type);

            for (int64_t slice = 0; slice < ne2; ++slice) {
                std::mt19937 rng(djb2_hash((const uint8_t*)name.data(), name.size()) ^ HASH_MAGIC ^ slice);
                const int64_t limit = std::max<int64_t>(1, std::min<int64_t>(nrows_total, rows_to_sample));
                const double stride = (double)nrows_total / limit;
                int64_t offset = stride > 1.0 ? std::uniform_int_distribution<int64_t>(0, (int64_t)stride - 1)(rng) : 0;

                int64_t count = 0;
                for (int64_t i = 0; i < limit; ++i) {
                    int64_t r = offset + std::llround(i * stride);
                    if (r >= nrows_total) { break; }

                    const uint8_t * src = load_row(slice, r);
                    size_t cur_sz = f32_sample.size();
                    f32_sample.resize(cur_sz + n_per_row);
                    float * dst = f32_sample.data() + cur_sz;

                    if (src_type == GGML_TYPE_F32) { std::memcpy(dst, src, n_per_row * sizeof(float)); }
                    else if (src_type == GGML_TYPE_F16) { ggml_fp16_to_fp32_row((const ggml_fp16_t*)src, dst, (int)n_per_row); }
                    else if (src_type == GGML_TYPE_BF16) { ggml_bf16_to_fp32_row((const ggml_bf16_t*)src, dst, (int)n_per_row); }
                    else if (traits && traits->to_float) { traits->to_float(src, dst, (int)n_per_row); }
                    else { throw std::runtime_error(string_format("unsupported source type %s for sampling", ggml_type_name(src_type))); }

                    ++count;
                }

                rows_sample[slice] = count;
            }
        }

        smoothed_sample.clear();
        bool is_outlier_heavy = remapped_name.find("ffn_down") != std::string::npos;
        if (is_outlier_heavy) { outlier_smoothing(f32_sample, smoothed_sample, rows_to_sample * ne2, n_per_row); }

        // Prepare side data
        auto get_side_data = [&](const auto * m) {
            if (!m) { return std::pair<const float *, size_t>{nullptr, 0}; }
            auto it = m->find(remapped_name);
            return it != m->end() ? std::pair{it->second.data(), it->second.size()} : std::pair<const float*, size_t>{nullptr, 0};
        };

        auto [val_ptr, val_sz] = get_side_data(values_data);
        auto [act_ptr, act_sz] = get_side_data(activations_data);

        // Cache WCE stats per tensor
        const float * val_vec_ptr = nullptr;
        const float * act_vec_ptr = nullptr;

        auto prepare_broadcast = [&](const float* src, size_t sz, std::vector<float>& storage, const float*& out_ptr) {
            if (!src) {
                out_ptr = nullptr;
                return;
            }
            size_t req = (size_t)ne2 * n_per_row;
            if (sz == req) { out_ptr = src; }
            else if (sz == (size_t)n_per_row) {
                storage.resize(req);
                for (int s = 0; s < ne2; ++s) { std::memcpy(storage.data() + s * n_per_row, src, n_per_row * sizeof(float)); }
                out_ptr = storage.data();
            } else {
                std::lock_guard<std::mutex> lock(log_mutex);
                out_ptr = nullptr;
                LOG_WRN("%s: side data mismatch for %s\n", func, name.c_str());
            }
        };

        prepare_broadcast(val_ptr, val_sz, val_cache, val_vec_ptr);
        prepare_broadcast(act_ptr, act_sz, act_cache, act_vec_ptr);

        // Cap (winsorize) each row-slice at exp(med + 4 * 1.4826 * mad) of ln(val) to reduce noise and prevent skewness
        // Activation-side equivalent of the ±4 sigma weight clip in outlier_smoothing
        std::vector<float> val_metric;
        const float * ptr_val_metric = nullptr;
        if (val_vec_ptr) {
            val_metric.assign(val_vec_ptr, val_vec_ptr + (size_t)ne2 * n_per_row);
            std::vector<float> scratch;
            for (int64_t s = 0; s < ne2; ++s) {
                const float * vrow = val_vec_ptr + s * n_per_row;
                scratch.clear();
                for (int64_t j = 0; j < n_per_row; ++j) {
                    const float v = vrow[j];
                    if (v > 0.0f) { scratch.push_back(std::log(v)); }
                }

                if (scratch.size() < 8 || scratch.size() < (size_t)n_per_row / 2) { continue; } // too few positive entries; leave untouched
                auto mid = scratch.begin() + scratch.size() / 2;
                std::nth_element(scratch.begin(), mid, scratch.end());
                const float med = * mid;
                for (auto & d : scratch) { d = std::fabs(d - med); }
                std::nth_element(scratch.begin(), mid, scratch.end());
                const float mad = * mid;
                if (mad <= 1e-6f * std::max(1.0f, std::fabs(med))) { continue; } // abnormal row stats: leave untouched
                const float cap = std::exp(med + 4.0f * 1.4826f * mad);
                float * dst = val_metric.data() + s * n_per_row;
                float row_max = -INFINITY;
                for (int64_t j = 0; j < n_per_row; ++j) {
                    row_max = std::max(row_max, dst[j]);
                    dst[j] = std::min(dst[j], cap);
                }
            }

            ptr_val_metric = val_metric.data();
        }

        const bool use_wce = val_vec_ptr && act_vec_ptr && is_angle_sensitive(remapped_name);

        // Precompute WCE reference stats
        wce_cache ref_wce;
        mse_cache ref_mse;
        size_t total_rows_sampled = 0;
        for (int64_t r : rows_sample) { total_rows_sampled += r; }

        if (use_wce) {
            ref_wce.row_sq_norm.reserve(total_rows_sampled);
            size_t off = 0;
            for (int64_t s = 0; s < ne2; ++s) {
                const int64_t rs = rows_sample[s];
                if (rs == 0) { continue; }
                const float * v = ptr_val_metric + s * n_per_row;
                for (int64_t r = 0; r < rs; ++r) {
                    const float * wx = f32_sample.data() + off;
                    double norm_x = 0.0;
                    for (int64_t j = 0; j < n_per_row; ++j) {
                        const double w = v ? std::max(0.0f, v[j]) : 1.0;
                        norm_x += (double)wx[j] * wx[j] * w;
                    }
                    ref_wce.row_sq_norm.push_back(norm_x);
                    off += n_per_row;
                }
            }
        } else {
            // Precompute MSE reference stats
            ref_mse.row_sq_norm.reserve(total_rows_sampled);
            const bool has_acts = act_vec_ptr != nullptr;
            const bool has_vals = val_vec_ptr != nullptr;

            size_t off = 0;
            for (int64_t s = 0; s < ne2; ++s) {
                const int64_t rs = rows_sample[s];
                const float * val = has_vals ? ptr_val_metric + s * n_per_row : nullptr;
                const float * act = has_acts ? act_vec_ptr + s * n_per_row : nullptr;
                for (int64_t r = 0; r < rs; ++r) {
                    const float * x = f32_sample.data() + off;
                    double sum = 0.0;
                    double bias_sum = 0.0;
                    if (val && act) {
                        for (int64_t j = 0; j < n_per_row; ++j) {
                            const double act_j = act[j];
                            const double variance = std::max(0.0, (double)val[j] - act_j * act_j);
                            sum += variance * x[j] * x[j];
                            bias_sum += act_j * x[j];
                        }
                        sum += bias_sum * bias_sum;
                    } else if (val) {
                        for (int64_t j = 0; j < n_per_row; ++j) {
                            sum += std::max(0.0f, val[j]) * x[j] * x[j];
                        }
                    } else {
                        for (int64_t j = 0; j < n_per_row; ++j) { sum += x[j] * x[j]; }
                    }

                    ref_mse.row_sq_norm.push_back(sum);
                    off += (size_t)n_per_row;
                }
            }
        }

        float kappa_raw = std::numeric_limits<float>::quiet_NaN();
        float kappa_factor = 1.0f;
        if (statistics_data && !statistics_data->empty()) {
            kappa_raw = randomized_svd_condition_number(f32_sample, n_per_row, (int64_t)total_rows_sampled);
            kappa_factor = squash_kappa(kappa_raw);
        }

        // Build candidates
        std::vector<ggml_type> valid_types;
        valid_types.reserve(std::size(quant_types));
        size_t max_row_sz = 0;
        const bool valid_matrix = val_vec_ptr != nullptr;

        for (auto t : quant_types) {
            if (is_iq(t) && !valid_matrix) { continue; }
            if (qs.ignored_types[t]) { continue; }
            ggml_type compat = make_compatible(tensor, t);
            if (qs.ignored_types[compat]) { continue; }
            if (!is_compatible(tensor, compat)) { continue; }
            valid_types.push_back(compat);
            max_row_sz = std::max(max_row_sz, ggml_row_size(compat, n_per_row));
        }

        std::sort(valid_types.begin(), valid_types.end());
        valid_types.erase(std::unique(valid_types.begin(), valid_types.end()), valid_types.end());

        // Evaluate candidates
        std::vector<type_scores> evaluations;
        evaluations.reserve(valid_types.size());
        std::vector<uint8_t> q_buf;
        std::vector<float> dq_buf;
        if (total_rows_sampled > 0 && max_row_sz > 0) {
            q_buf.reserve(max_row_sz + 256); // safety padding
            dq_buf.reserve(n_per_row);
        }

        float cnif_score = 1.0f;
        if (auto it = cnif_scores.find(remapped_name); it != cnif_scores.end()) { cnif_score = it->second; }
        const float scaling_factor = cnif_score * kappa_factor;
        const bool ip_sensitive = is_inner_product_sensitive(remapped_name);

        std::vector<double> raw_errors;
        raw_errors.reserve(valid_types.size());

        for (ggml_type vt : valid_types) {
            if (poll_interrupt()) { return std::nullopt; }
            const wce_cache * ptr_ref_wce = use_wce && !ref_wce.row_sq_norm.empty() ? & ref_wce : nullptr;
            const mse_cache * ptr_ref_mse = !use_wce && !ref_mse.row_sq_norm.empty() ? & ref_mse : nullptr;
            const float bpw = (float)ggml_type_size(vt) * 8.0f / (float)ggml_blck_size(vt);
            const std::vector<float>& eval_sample = is_outlier_heavy && bpw < 3.0f ? smoothed_sample : f32_sample;

            quant_error qe = compute_quant_error(
                tensor,
                vt,
                eval_sample,
                rows_sample,
                val_vec_ptr,
                act_vec_ptr,
                q_buf,
                dq_buf,
                ptr_ref_wce,
                ptr_ref_mse,
                ptr_val_metric
            );

            double error = qe.error;
            if (ip_sensitive) { error *= 1.0f + 0.5f * std::pow(2.0f, 3.0f - bpw); } // error adjustment for inner-product sensitive tensors at low bpw

            type_scores candidate;
            candidate.type = vt;
            candidate.bpw = (float)tensor_bpw(tensor, vt);
            candidate.bytes = tensor_bytes(tensor, vt);
            candidate.error = error * scaling_factor;
            candidate.mse = qe.mse;
            candidate.wce = qe.wce;
            evaluations.push_back(candidate);
            raw_errors.push_back(qe.error);
        }

        type_choice ch;
        ch.w = tw;
        ch.n_elements = ggml_nelements(tensor);

        for (const auto & ev : evaluations) {
            if (ev.bytes == 0) { continue; }
            ch.candidates.push_back(ev);
        }

        if (ch.candidates.empty()) {
            const bool is_locked = locked_tensors && locked_tensors->find(name) != locked_tensors->end();
            if (qs.has_ignored_types && !is_locked) {
                throw std::runtime_error(string_format("%s: tensor '%s' has %zu quant type candidates left after --target-exclude\n", func, name.c_str(), ch.candidates.size()));
            }

            type_scores fb;
            fb.type = tensor->type;
            fb.bytes = ggml_nbytes(tensor);
            fb.bpw = fb.bytes * 8.0f / ch.n_elements;
            ch.candidates.push_back(fb);
        }

        ch.evaluations = ch.candidates;
        simplify_pareto(ch.candidates);
        ch.choice = 0;
        ch.min_bpw = ch.candidates.front().bpw;
        ch.max_bpw = ch.candidates.back().bpw;
        return ch;
    };

    std::vector<type_choice> all_tensors; // this vector will be populated by the parallel workers
    if (scored) {
        all_tensors = * scored;
    } else {
        std::atomic<size_t> idx{0};
        std::mutex m_load;
        std::mutex m_log;
        std::mutex m_res;
        std::exception_ptr w_exception;
        std::atomic<bool> w_failed{false};
        std::vector<std::thread> threads;
        threads.reserve(n_workers);

        for (int i = 0; i < n_workers; ++i) {
            threads.emplace_back([&](){
                try {
                    std::vector<quant_no_init<uint8_t>> buf;
                    std::vector<float> f32_sample;
                    std::vector<float> smoothed_sample;
                    std::vector<float> val_cache;
                    std::vector<float> act_cache;
                    while(true) {
                        if (w_failed.load(std::memory_order_relaxed) || poll_interrupt()) { break; }
                        const size_t cur = idx.fetch_add(1);
                        if (cur >= tensors.size()) { break; }
                        if (!can_quantize(tensors[cur]->tensor)) { continue; }

                        auto res = process_tensor(tensors[cur], buf, f32_sample, smoothed_sample, val_cache, act_cache, m_load, m_log);
                        if (res) {
                            std::lock_guard<std::mutex> lock(m_res);
                            all_tensors.push_back(std::move(*res));
                        } else {
                            break;
                        }
                    }
                } catch (...) {
                    std::lock_guard<std::mutex> lock(m_res);
                    if (!w_failed.exchange(true)) {
                        w_exception = std::current_exception();
                    }
                }
            });
        }

        for(auto& t : threads) { t.join(); }

        if (w_exception) {
            std::rethrow_exception(w_exception);
        }
    }

    if (interrupted) {
        std::unordered_set<std::string> reached;
        for (const auto & tc : all_tensors) { reached.insert(ggml_get_name(tc.w->tensor)); }
        for (const auto * tw : tensors) {
            const std::string name = ggml_get_name(tw->tensor);
            const auto it = bpw_data.find(name);
            if (it == bpw_data.end() || reached.count(name)) { continue; }
            type_choice tc = it->second;
            tc.w = tw;
            all_tensors.push_back(std::move(tc));
        }
    }

    throw_if_aborted(all_tensors);
    if (qs.params->state_file) {
        if (qs.has_ignored_types) { LOG_WRN("\t%s: state checkpoint cannot be saved while --target-exclude is active\n", func); }
        else { save_state(all_tensors); }
    }

    if (all_tensors.empty()) { return {}; }

    // Probed tensor's errors are scaled so that its score at the probe type (default Q2_K) is the degrade-one delta-KL
    std::unordered_map<std::string, double> probe_scale;
    std::unordered_set<std::string> unprobed_pins;
    std::unordered_map<std::string, ggml_type> measured_pins;
    if (probed) {
        struct probe_scores {
            ggml_type type;
            double dkl;
            double error;
        };

        std::unordered_map<std::string, probe_scores> scores;
        std::unordered_set<std::string> unprobed;
        std::unordered_map<std::string, ggml_type> probe_types;
        size_t n_bad_dkl = 0;
        size_t n_excluded = 0;
        for (const auto & tn : all_tensors) {
            const ggml_tensor * tensor = tn.w->tensor;
            const std::string name = ggml_get_name(tensor);
            const std::string remapped = remap_imatrix(name, mapped);
            const ggml_type pt = make_compatible(tensor, GGML_TYPE_Q2_K);
            probe_types[remapped] = pt;

            const auto row = probe_rows.find({ remapped, pt });
            if (row == probe_rows.end()) {
                unprobed.insert(name);
                continue;
            }

            if (!std::isfinite(row->second) || row->second <= 0.0) {
                LOG_WRN("%s: dKL %g of %s at %s is not finite and positive, the tensor is not probed\n",
                    func, row->second, name.c_str(), ggml_type_name(pt));
                unprobed.insert(name);
                n_bad_dkl++;
                continue;
            }

            const auto ev = std::find_if(tn.evaluations.begin(), tn.evaluations.end(), [&](const type_scores & c) { return c.type == pt; });
            if (ev == tn.evaluations.end()) {
                if (qs.ignored_types[pt]) {
                    LOG_WRN("%s: --target-exclude excludes %s, the probe type of %s, the tensor is not probed\n",
                        func, ggml_type_name(pt), name.c_str());
                    unprobed.insert(name);
                    n_excluded++;
                    continue;
                }

                throw std::runtime_error(string_format("%s: %s has no %s candidate to scale\n", func, name.c_str(), ggml_type_name(pt)));
            }

            if (!std::isfinite(ev->error) || ev->error <= 0.0) {
                throw std::runtime_error(string_format("%s: error %g of %s at %s is not finite and positive\n", func, ev->error, name.c_str(), ggml_type_name(pt)));
            }

            probe_scale[name] = row->second / ev->error;
            scores[name] = { pt, row->second, ev->error };
        }

        size_t n_stray = 0;
        size_t n_other_type = 0;
        for (const auto & row : probe_rows) {
            const auto it = probe_types.find(row.first.first);
            n_stray      += it == probe_types.end();
            n_other_type += it != probe_types.end() && it->second != row.first.second;
        }
        LOG_INF("\t%s: measured scores for %zu tensors, %zu not probed, %zu dKL probes with no matching tensor\n",
            func, probe_scale.size(), unprobed.size(), n_stray);

        if (probe_scale.empty()) {
            throw std::runtime_error(string_format("%s: no tensor has a measured score; of the %zu dKL probes, %zu with no matching tensor, %zu are at an excluded probe type, %zu have a dKL that is not finite and positive, %zu name a scored tensor at another type than its probe type\n",
                func, probe_rows.size(), n_stray, n_excluded, n_bad_dkl, n_other_type));
        } else {
            if (!unprobed.empty()) {
                llama_model_quantize_params params_t = * qs.params;
                params_t.state_file = nullptr;
                params_t.dkl_probes = nullptr;
                quantize_state_impl qs_t = qs;
                qs_t.params = & params_t;
                const auto mix_t = target_bpw_type(src, qs_t, tensors, mapped, nullptr, nullptr, nullptr, nullptr, locked_tensors, nthread, & all_tensors);

                if (locked_tensors) { measured_pins = * locked_tensors; }
                for (const auto * tw : tensors) {
                    const std::string name = ggml_get_name(tw->tensor);
                    if (!unprobed.count(name)) { continue; }
                    const ggml_type type = mix_t.at(name);
                    if (measured_pins.emplace(name, type).second) { unprobed_pins.insert(name); }
                    LOG_INF("\t%s: unprobed tensor %s keeps %s\n",
                        func, name.c_str(), ggml_type_name(type));
                }

                locked_tensors = & measured_pins;
            }

            for (auto & tn : all_tensors) {
                const auto it = probe_scale.find(ggml_get_name(tn.w->tensor));
                if (it == probe_scale.end()) { continue; }
                tn.candidates = tn.evaluations;
                for (auto & c : tn.candidates) { c.error *= it->second; }
                simplify_pareto(tn.candidates);
                tn.choice = 0;
            }

            for (const auto * tw : tensors) {
                const std::string name = ggml_get_name(tw->tensor);
                const auto it = scores.find(name);
                if (it == scores.end()) { continue; }
                LOG_INF("\t%s: score: %-30.30s\t%-10.8sdkl=%-30.18gerr=%-25.18gscale=%-25.18g\n",
                    func, name.c_str(), ggml_type_name(it->second.type), it->second.dkl, it->second.error, probe_scale.at(name));
            }
        }
    }

    // Compute total elements across all tensors and bytes for non-quantizable tensors
    size_t n_elements = 0;
    size_t nq_bytes = 0;
    for (const auto * it : tensors) {
        const ggml_tensor * tensor = it->tensor;
        n_elements += (size_t)ggml_nelements(tensor);
        if (!can_quantize(tensor)) { nq_bytes += ggml_nbytes(tensor); }
    }

    // Exclude user defined tensors (--tensor-type) from the Lagrangian optimization (courtesy of https://github.com/AesSedai)
    std::vector<type_choice> pinned_tensors;
    if (locked_tensors && !locked_tensors->empty()) {
        std::vector<type_choice> variable_tensors;
        variable_tensors.reserve(all_tensors.size());
        for (auto & tn : all_tensors) {
            const std::string name = ggml_get_name(tn.w->tensor);
            auto lt = locked_tensors->find(name);
            if (lt != locked_tensors->end()) {
                const ggml_type mc = tensor_type_fallback(qs, tn.w->tensor, lt->second);
                int idx = -1;
                for (int j = 0; j < (int)tn.candidates.size(); ++j) {
                    if (tn.candidates[j].type == mc) {
                        idx = j;
                        break;
                    }
                }

                if (idx == -1) {
                    // Pinned type was pareto-pruned or not evaluated; add with unknown error
                    type_scores ts;
                    ts.type = mc;
                    ts.bpw = (float)tensor_bpw(tn.w->tensor, mc);
                    ts.bytes = tensor_bytes(tn.w->tensor, mc);
                    ts.error = std::numeric_limits<float>::quiet_NaN();
                    tn.candidates.push_back(ts);
                    idx = (int)tn.candidates.size() - 1;
                }

                tn.choice = idx;
                pinned_tensors.push_back(std::move(tn));
            } else {
                variable_tensors.push_back(std::move(tn));
            }
        }

        all_tensors = std::move(variable_tensors);
    }

    size_t pinned_bytes = 0;
    for (const auto & tc : pinned_tensors) { pinned_bytes += tc.candidates[tc.choice].bytes; }

    size_t min_total_bytes = 0;
    size_t max_total_bytes = 0;
    for (const auto & tn : all_tensors) {
        min_total_bytes += tn.candidates.front().bytes;
        max_total_bytes += tn.candidates.back().bytes;
    }

    size_t total_budget_bytes = 0;
    size_t total_fixed_bytes = nq_bytes + pinned_bytes;
    if (qs.params->target_size != -1) {
        total_fixed_bytes += gguf_get_meta_size(src.ggufs[0].get());
        total_budget_bytes = (size_t)qs.params->target_size;
    } else {
        total_budget_bytes = std::llround(qs.params->target_bpw * (double)n_elements / 8.0);
    }

    size_t pinned_min_bytes = 0;
    for (const auto & tc : pinned_tensors) { pinned_min_bytes += tc.candidates.front().bytes; }

    const size_t min_bytes = total_fixed_bytes + min_total_bytes;
    const size_t unpinned_min_bytes = min_bytes - pinned_bytes + pinned_min_bytes;
    const bool clamped = total_budget_bytes < min_bytes;

    auto size_str = [&](const size_t bytes) {
        return qs.params->target_size != -1 ? string_format("%zu bytes", bytes) : string_format("%.4f bpw", (double)bytes * 8.0 / n_elements);
    };

    const std::string requested = qs.params->target_size != -1 ? string_format("file size %zu", total_budget_bytes) : string_format("bpw %.4f", qs.params->target_bpw);
    size_t budget_bytes = 0;
    if (!clamped) {
        budget_bytes = total_budget_bytes - total_fixed_bytes;
        if (!pinned_tensors.empty() && budget_bytes > max_total_bytes) {
            LOG_WRN("\t%s: target %s is not reachable with the pinned tensors (maximum ~%s); clamping to maximum\n",
                func, requested.c_str(), size_str(total_fixed_bytes + max_total_bytes).c_str());
        }
    } else {
        if (total_budget_bytes >= unpinned_min_bytes) {
            throw std::runtime_error(string_format("%s: target %s is not reachable with the pinned tensors (minimum ~%s)",
                func, requested.c_str(), size_str(min_bytes).c_str()));
        }

        const std::string pinned_min = pinned_tensors.empty() ? "" : string_format(" (~%s with the pinned tensors)", size_str(min_bytes).c_str());
        LOG_WRN("\t%s: requested %s is smaller than minimum possible model size (~%s); clamping to minimum%s\n",
            func, requested.c_str(), size_str(unpinned_min_bytes).c_str(), pinned_min.c_str());

        budget_bytes = min_total_bytes;
    }

    // pins starve the selection process when remaining bpw is below boost_taper
    if (!pinned_tensors.empty() && !all_tensors.empty()) {
        size_t pinned_elements = 0;
        for (const auto & tc : pinned_tensors) { pinned_elements += tc.n_elements; }
        size_t rest_elements = 0;
        for (const auto & tn : all_tensors) { rest_elements += tn.n_elements; }

        const size_t other_fixed_bytes = total_fixed_bytes - pinned_bytes;
        const double shared_bpw = std::max(0.0, 8.0 * ((double)total_budget_bytes - (double)other_fixed_bytes) / (double)(pinned_elements + rest_elements));
        const double rest_bpw = 8.0 * (double)std::min(budget_bytes, max_total_bytes) / (double)rest_elements;
        const std::string n_unprobed = unprobed_pins.empty() ? "" : string_format(" (%zu unprobed)", unprobed_pins.size());
        LOG_INF("\t%s: pinning %zu tensors%s (%.2f%% of weights) leaves %.4f bpw available for the rest\n",
            func, pinned_tensors.size(), n_unprobed.c_str(), 100.0 * pinned_elements / (pinned_elements + rest_elements), rest_bpw);

        if (!clamped && rest_bpw < boost_taper && shared_bpw >= boost_taper) {
            LOG_WRN("\t%s: remaining bpw is below the %.1f safety limit; model's quality may be severely compromised\n", func, boost_taper);
        }
    }

    // Get the types' override
    auto build_mix = [&]() -> std::unordered_map<std::string, ggml_type> {
        std::unordered_map<std::string, ggml_type> quant_mix;
        std::unordered_map<std::string, const type_choice *> optimized;
        std::unordered_map<std::string, const type_choice *> pinned;
        optimized.reserve(all_tensors.size());
        for (const auto & tn : all_tensors) { optimized[ggml_get_name(tn.w->tensor)] = & tn; }
        pinned.reserve(pinned_tensors.size());
        for (const auto & tn : pinned_tensors) { pinned[ggml_get_name(tn.w->tensor)] = & tn; }

        if (!scored) { LOG_INF("\t%s: tensor quantization mix:\n", func); }
        for (const auto * tn : tensors) {
            const std::string name = ggml_get_name(tn->tensor);

            auto pd = pinned.find(name);
            bool is_pinned = pd != pinned.end();
            const auto * tn_ptr = is_pinned ? pd->second : nullptr;

            if (!tn_ptr) {
                auto opt = optimized.find(name);
                if (opt != optimized.end()) { tn_ptr = opt->second; }
            }

            if (tn_ptr) {
                const auto & tp = * tn_ptr;
                const auto & choice = tp.candidates[tp.choice];
                quant_mix[name] = choice.type;
                if (scored) { continue; }

                LOG_INF("\t%s: %45s %s\t%8s, \t%1.4f bpw,\terror: %.4f%s\n",
                    func,
                    name.c_str(),
                    tp.boost > 1.0f ? "⬆︎" : "-",
                    ggml_type_name(choice.type),
                    choice.bpw,
                    choice.error,
                    is_pinned ? (unprobed_pins.count(name) ? " (estimated)" : " (pinned)") : "");
            }
        }

        return quant_mix;
    };

    if (budget_bytes <= min_total_bytes) {
        for(auto & tn : all_tensors) { tn.choice = 0; }
        return build_mix();
    }
    if (budget_bytes >= max_total_bytes) {
        for(auto & tn : all_tensors) { tn.choice = (int)tn.candidates.size() - 1; }
        return build_mix();
    }

    // Certain tensors have a higher impact on model quality, so they get a boost
    size_t total_elements = 0;
    for (const auto & tn : all_tensors) { total_elements += tn.n_elements; }
    const double global_bpw = 8.0 * (double)budget_bytes / (double)total_elements;
    for (auto & tn : all_tensors) {
        const std::string tensor_name = ggml_get_name(tn.w->tensor);
        if (probe_scale.count(tensor_name)) { continue; } // no boosting required for dKL probed tensors
        if (tensor_name.find("ffn_down.weight") != std::string::npos) {
            if (global_bpw < boost_taper) {
                for (auto & candidate : tn.candidates) { candidate.error *= 1.0 + std::pow(2.0, 3.0 - candidate.bpw); }
            } else {
                tn.boost = ffn_down_boost;
            }
        } else if (tensor_name == "output.weight") {
            tn.boost = output_boost;
        } else if (tensor_name.find("attn_v") != std::string::npos) {
            tn.boost = attn_v_boost;
        } else if (qs.has_tied_embeddings && tensor_name == "token_embd.weight" && global_bpw >= boost_taper) {
            const double embd_share = (double)tn.n_elements / (double)total_elements;
            tn.boost = embd_share <= 0.10 ? tied_embd_boost : (float)std::max(1.25, (double)tied_embd_boost * (1.0 - 3.0 * (embd_share - 0.10)));
        }
    }

    // Minimize error subject to a size target constraint
    auto lagrangian_relaxation = [&](const double mu, std::vector<int> & choices, size_t & bytes, double & cost) {
        choices.resize(all_tensors.size());
        bytes = 0;
        cost = 0.0;
        for (size_t i = 0; i < all_tensors.size(); ++i) {
            const auto & tn = all_tensors[i];
            const double eff_mu = mu / tn.boost; // boosted tensors get a lower penalty
            int best = 0;
            for(int j = 1; j < (int)tn.candidates.size(); ++j) {
                double lr = (tn.candidates[j].error - tn.candidates[best].error) + eff_mu * ((double)tn.candidates[j].bytes - (double)tn.candidates[best].bytes) * 8.0;
                if (lr < -TBT_EPSILON || (std::abs(lr) <= TBT_EPSILON && tn.candidates[j].bytes < tn.candidates[best].bytes)) { best = j; }
            }

            choices[i] = best;
            bytes += tn.candidates[best].bytes;
            cost += tn.candidates[best].error;
        }
    };

    // Binary search for mu then greedy upgrade upwards followed by greedy upgrade downwards of any leftover budget
    auto run_auction = [&](const size_t budget) {
        size_t min_bytes = 0;
        size_t max_bytes = 0;
        for (const auto & tn : all_tensors) {
            min_bytes += tn.candidates.front().bytes;
            max_bytes += tn.candidates.back().bytes;
        }

        if (budget <= min_bytes) {
            for (auto & tn : all_tensors) { tn.choice = 0; }
            return;
        }

        if (budget >= max_bytes) {
            for (auto & tn : all_tensors) { tn.choice = (int)tn.candidates.size() - 1; }
            return;
        }

        // Binary search for mu
        double mu_lo = 0.0;
        double mu_hi = 1.0;
        std::vector<int> ch_lo;
        std::vector<int> ch_hi;
        std::vector<int> ch_under;
        std::vector<int> ch_over;
        size_t bt_lo;
        size_t bt_hi;
        size_t bt_mid;
        double dummy;

        lagrangian_relaxation(mu_lo, ch_lo, bt_lo, dummy);
        int safety = 0;

        do {
            lagrangian_relaxation(mu_hi, ch_hi, bt_hi, dummy);
            if (bt_hi <= budget || bt_hi == std::numeric_limits<size_t>::max()) { break; }
            mu_hi *= 2.0;
        } while(++safety < 60);

        double gap_under = TBT_INFINITY;
        double gap_over = TBT_INFINITY;

        for(int i = 0; i < 40; ++i) {
            double mu = 0.5 * (mu_lo + mu_hi);
            std::vector<int> ch_mid;
            double cost_mid = 0.0;
            lagrangian_relaxation(mu, ch_mid, bt_mid, cost_mid);

            double gap = std::abs((double)bt_mid - (double)budget);
            if (bt_mid > budget) {
                mu_lo = mu;
                if (gap < gap_over) {
                    gap_over = gap;
                    ch_over = ch_mid;
                }
            } else {
                mu_hi = mu;
                if (gap < gap_under) {
                    gap_under = gap;
                    ch_under = ch_mid;
                }
            }
        }

        if (!ch_under.empty()) {
            for(size_t i = 0; i < all_tensors.size(); ++i) { all_tensors[i].choice = ch_under[i]; }
        }
        else if (!ch_over.empty()) {
            for(size_t i = 0; i < all_tensors.size(); ++i) { all_tensors[i].choice = ch_over[i]; }
        }
        else if (bt_hi <= budget && !ch_hi.empty()) {
            for(size_t i = 0; i < all_tensors.size(); ++i) { all_tensors[i].choice = ch_hi[i]; }
        }
        else {
            for(auto& tn : all_tensors) { tn.choice = 0; }
        }

        auto current_bytes = [&] {
            size_t cb = 0;
            for(const auto & tn : all_tensors) { cb += tn.candidates[tn.choice].bytes; }
            return cb;
        };

        struct tensor_upgrade {
            int index;
            int next_choice;
            double score;
            bool operator<(const tensor_upgrade & other) const {
                return score < other.score;
            }
        };

        // greedy upwards/downwards upgrades in case there is budget left
        auto allocate_remaining = [&] {
            size_t cb = current_bytes();
            std::priority_queue<tensor_upgrade> queue;

            auto push_next = [&](const int i) {
                const auto & tn = all_tensors[i];
                int next = tn.choice + 1;
                if (next < (int)tn.candidates.size()) {
                    const double err = std::max(0.0, tn.candidates[tn.choice].error - tn.candidates[next].error);
                    auto bytes = (double)(tn.candidates[next].bytes - tn.candidates[tn.choice].bytes);
                    if (bytes > TBT_EPSILON) {
                        double ratio = err / bytes;
                        ratio *= tn.boost; // boosted tensors get a higher priority
                        queue.push({i, next, ratio});
                    }
                }
            };

            for (size_t i = 0; i < all_tensors.size(); ++i) { push_next((int)i); }

            while (!queue.empty()) {
                auto top = queue.top();
                queue.pop();

                int i = top.index;
                int next = top.next_choice;
                if (all_tensors[i].choice >= next) { continue; }

                size_t delta_bt = all_tensors[i].candidates[next].bytes - all_tensors[i].candidates[all_tensors[i].choice].bytes;
                if (cb + delta_bt <= budget) {
                    cb += delta_bt;
                    all_tensors[i].choice = next;
                    push_next(i);
                }
            }
        };

        // upwards upgrade
        allocate_remaining();

        // upgrade cannot swap one large for several small so we try downwards too
        auto total_cost = [&] {
            double cost = 0.0;
            for (const auto & tn : all_tensors) { cost += tn.boost * tn.candidates[tn.choice].error; }
            return cost;
        };

        std::vector<int> under_choices(all_tensors.size());
        for (size_t i = 0; i < all_tensors.size(); ++i) { under_choices[i] = all_tensors[i].choice; }
        const double under_cost = total_cost();

        const std::vector<int> & over = ch_over.empty() ? ch_lo : ch_over;
        for (size_t i = 0; i < all_tensors.size(); ++i) { all_tensors[i].choice = over[i]; }

        // drop the step with the least boosted error per byte, counting no more bytes than are still over budget
        size_t cb = current_bytes();
        while (cb > budget) {
            int best = -1;
            double best_score = TBT_INFINITY;
            for (size_t i = 0; i < all_tensors.size(); ++i) {
                const auto & tn = all_tensors[i];
                if (tn.choice == 0) { continue; }
                const double err = tn.boost * std::max(0.0, tn.candidates[tn.choice - 1].error - tn.candidates[tn.choice].error);
                const size_t freed = tn.candidates[tn.choice].bytes - tn.candidates[tn.choice - 1].bytes;
                const double score = err / (double)std::min(freed, cb - budget);
                if (score < best_score) {
                    best_score = score;
                    best = (int)i;
                }
            }

            if (best < 0) { break; }
            auto & tn = all_tensors[best];
            cb -= tn.candidates[tn.choice].bytes - tn.candidates[tn.choice - 1].bytes;
            --tn.choice;
        }

        allocate_remaining();
        if (current_bytes() > budget || total_cost() >= under_cost * (1.0 - downward_threshold)) {
            for (size_t i = 0; i < all_tensors.size(); ++i) { all_tensors[i].choice = under_choices[i]; }
        }
    };

    run_auction(budget_bytes);

    // Dense ffn_down cap
    if (global_bpw >= boost_taper) {
        const std::regex dense_ffn_down("blk\\.[0-9]+\\.ffn_down\\.weight");
        std::vector<size_t> role;
        for (size_t i = 0; i < all_tensors.size(); ++i) {
            if (std::regex_match(std::string(ggml_get_name(all_tensors[i].w->tensor)), dense_ffn_down)) {
                role.push_back(i);
            }
        }

        if (role.size() >= 8) {
            std::vector<double> role_bpw;
            role_bpw.reserve(role.size());
            for (const size_t i : role) { role_bpw.push_back(all_tensors[i].candidates[all_tensors[i].choice].bpw); }
            std::sort(role_bpw.begin(), role_bpw.end());
            const size_t mid = role_bpw.size() / 2;
            const double median_bpw = role_bpw.size() % 2 ? role_bpw[mid] : 0.5 * (role_bpw[mid - 1] + role_bpw[mid]);

            std::vector<size_t> outlier;
            for (const size_t i : role) {
                if (median_bpw - (double)all_tensors[i].candidates[all_tensors[i].choice].bpw > 2.0) { outlier.push_back(i); }
            }

            if (!outlier.empty()) {
                // nominal-bpw tie break: K-quants first, then IQ, then legacy
                auto family_rank = [&](const ggml_type gt) {
                    switch (gt) {
                        case GGML_TYPE_Q2_K:
                        case GGML_TYPE_Q3_K:
                        case GGML_TYPE_Q4_K:
                        case GGML_TYPE_Q5_K:
                        case GGML_TYPE_Q6_K:
                            return 0;
                        default:
                            return is_iq(gt) ? 1 : 2;
                    }
                };

                ggml_type fill = GGML_TYPE_Q8_0;
                double fill_bpw = TBT_INFINITY;
                int fill_rank = 3;
                for (const ggml_type t : quant_types) {
                    if (!ggml_is_quantized(t)) { continue; }
                    if (qs.ignored_types[t]) { continue; }
                    const double nominal = (double)ggml_type_size(t) * 8.0 / (double)ggml_blck_size(t);
                    if (nominal < median_bpw) { continue; }
                    const int rank = family_rank(t);
                    if (nominal < fill_bpw || (nominal == fill_bpw && rank < fill_rank)) {
                        fill = t;
                        fill_bpw = nominal;
                        fill_rank = rank;
                    }
                }

                if (fill_bpw == TBT_INFINITY && qs.ignored_types[fill]) {
                    LOG_WRN("\t%s: ffn_down type %s is ignored by --target-exclude, keeping the auto-selected type\n",
                        func, ggml_type_name(fill));
                } else {
                    size_t locked_bytes = 0;
                    std::vector<type_choice> remaining;
                    remaining.reserve(all_tensors.size());
                    for (size_t i = 0; i < all_tensors.size(); ++i) {
                        auto & tn = all_tensors[i];
                        if (!std::binary_search(outlier.begin(), outlier.end(), i)) {
                            remaining.push_back(std::move(tn));
                            continue;
                        }

                        const ggml_tensor * tensor = tn.w->tensor;
                        const ggml_type mc = make_compatible(tensor, fill);
                        if (qs.ignored_types[mc]) {
                            // the found resolution is excluded; keep the auction-chosen type
                            remaining.push_back(std::move(tn));
                            continue;
                        }
                        int idx = -1;
                        for (int j = 0; j < (int)tn.candidates.size(); ++j) {
                            if (tn.candidates[j].type == mc) { idx = j; break; }
                        }

                        if (idx == -1) {
                            type_scores ts;
                            ts.type = mc;
                            ts.bpw = (float)tensor_bpw(tensor, mc);
                            ts.bytes = tensor_bytes(tensor, mc);
                            ts.error = std::numeric_limits<float>::quiet_NaN();
                            tn.candidates.push_back(ts);
                            idx = (int)tn.candidates.size() - 1;
                        }

                        tn.choice = idx;
                        locked_bytes += tn.candidates[idx].bytes;
                        pinned_tensors.push_back(std::move(tn));
                    }

                    all_tensors = std::move(remaining);
                    run_auction(budget_bytes > locked_bytes ? budget_bytes - locked_bytes : 0);
                }
            }
        }
    }

    // Expert down-projection cap
    if (global_bpw < boost_taper) {
        const std::regex expert_ffn_down("blk\\.[0-9]+\\.ffn_down_exps\\.weight");
        const std::regex expert_ffn_gate("blk\\.[0-9]+\\.ffn_gate_exps\\.weight");
        const std::regex expert_ffn_up  ("blk\\.[0-9]+\\.ffn_up_exps\\.weight");

        // Element-weighted mean of the chosen bpw
        auto mean_bpw = [&](const std::regex & re, std::vector<size_t> * members) -> double {
            double num = 0.0;
            double den = 0.0;
            for (size_t i = 0; i < all_tensors.size(); ++i) {
                const auto & tn = all_tensors[i];
                if (!std::regex_match(std::string(ggml_get_name(tn.w->tensor)), re)) { continue; }
                num += (double)tn.n_elements * (double)tn.candidates[tn.choice].bpw;
                den += (double)tn.n_elements;
                if (members) { members->push_back(i); }
            }

            return den > 0.0 ? num / den : -1.0;
        };

        std::vector<size_t> role;
        std::vector<size_t> siblings;
        const double down_bpw = mean_bpw(expert_ffn_down, &role);
        // mean_bpw appends so siblings gets both the gate and the up tensors
        const double gate_bpw = mean_bpw(expert_ffn_gate, &siblings);
        const double up_bpw = mean_bpw(expert_ffn_up,   &siblings);
        const double sibling_bpw = std::max(gate_bpw, up_bpw);
        std::sort(siblings.begin(), siblings.end());
        if (!role.empty() && sibling_bpw > 0.0 && down_bpw > sibling_bpw) {
            std::vector<size_t> outliers;
            for (const size_t i : role) {
                if ((double)all_tensors[i].candidates[all_tensors[i].choice].bpw > sibling_bpw) { outliers.push_back(i); }
            }

            if (!outliers.empty()) {
                size_t locked_bytes = 0;
                std::vector<type_choice> remaining;
                remaining.reserve(all_tensors.size());
                for (size_t i = 0; i < all_tensors.size(); ++i) {
                    auto & tn = all_tensors[i];
                    if (!std::binary_search(outliers.begin(), outliers.end(), i)) {
                        if (std::binary_search(siblings.begin(), siblings.end(), i)) {
                            locked_bytes += tn.candidates[tn.choice].bytes;
                            pinned_tensors.push_back(std::move(tn));
                            continue;
                        }

                        if (std::binary_search(role.begin(), role.end(), i)) {
                            const ggml_type chosen = tn.candidates[tn.choice].type;
                            std::vector<type_scores> kept;
                            kept.reserve(tn.candidates.size());
                            for (const auto & c : tn.candidates) {
                                if ((double)c.bpw <= sibling_bpw) { kept.push_back(c); }
                            }

                            int new_choice = -1;
                            for (int j = 0; j < (int)kept.size(); ++j) {
                                if (kept[j].type == chosen) { new_choice = j; break; }
                            }

                            if (new_choice >= 0) {
                                tn.candidates = std::move(kept);
                                tn.choice     = new_choice;
                            }
                        }

                        remaining.push_back(std::move(tn));
                        continue;
                    }

                    int idx = -1;
                    for (int j = 0; j < (int)tn.candidates.size(); ++j) {
                        if ((double)tn.candidates[j].bpw > sibling_bpw) { continue; }
                        if (idx == -1 || tn.candidates[j].bpw > tn.candidates[idx].bpw) { idx = j; }
                    }

                    if (idx == -1) {
                        remaining.push_back(std::move(tn));
                        continue;
                    }

                    tn.choice = idx;
                    locked_bytes += tn.candidates[idx].bytes;
                    pinned_tensors.push_back(std::move(tn));
                }

                all_tensors = std::move(remaining);
                run_auction(budget_bytes > locked_bytes ? budget_bytes - locked_bytes : 0);
            }
        }
    }

    return build_mix();
}

// imatrix requirement check
static bool tensor_requires_imatrix(const char * tensor_name, const ggml_type dst_type, const llama_ftype ftype) {
    if (tensor_name_match_token_embd(tensor_name) || tensor_name_match_output_weight(tensor_name)) { return false; }
    switch (dst_type) {
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ1_S:
            return true;
        case GGML_TYPE_Q2_K:
            // as a general rule, the k-type quantizations don't require imatrix data.
            // the only exception is Q2_K tensors that are part of a Q2_K_S file.
            return ftype == LLAMA_FTYPE_MOSTLY_Q2_K_S;
        default:
            return false;
    }
}

// given a file type, get the default tensor type
ggml_type ftype_get_default_type(const llama_ftype ftype) {
    switch (ftype) {
        case LLAMA_FTYPE_MOSTLY_Q4_0: return GGML_TYPE_Q4_0;
        case LLAMA_FTYPE_MOSTLY_Q4_1: return GGML_TYPE_Q4_1;
        case LLAMA_FTYPE_MOSTLY_Q5_0: return GGML_TYPE_Q5_0;
        case LLAMA_FTYPE_MOSTLY_Q5_1: return GGML_TYPE_Q5_1;
        case LLAMA_FTYPE_MOSTLY_Q8_0: return GGML_TYPE_Q8_0;
        case LLAMA_FTYPE_MOSTLY_F16:  return GGML_TYPE_F16;
        case LLAMA_FTYPE_MOSTLY_BF16: return GGML_TYPE_BF16;
        case LLAMA_FTYPE_ALL_F32:     return GGML_TYPE_F32;
        case LLAMA_FTYPE_MOSTLY_Q1_0: return GGML_TYPE_Q1_0;
        case LLAMA_FTYPE_MOSTLY_Q2_0: return GGML_TYPE_Q2_0;

        case LLAMA_FTYPE_MOSTLY_MXFP4_MOE: return GGML_TYPE_MXFP4;

        // K-quants
        case LLAMA_FTYPE_MOSTLY_Q2_K_S:
        case LLAMA_FTYPE_MOSTLY_Q2_K:    return GGML_TYPE_Q2_K;
        case LLAMA_FTYPE_MOSTLY_IQ3_XS:  return GGML_TYPE_IQ3_S;
        case LLAMA_FTYPE_MOSTLY_Q3_K_S:
        case LLAMA_FTYPE_MOSTLY_Q3_K_M:
        case LLAMA_FTYPE_MOSTLY_Q3_K_L:  return GGML_TYPE_Q3_K;
        case LLAMA_FTYPE_MOSTLY_Q4_K_S:
        case LLAMA_FTYPE_MOSTLY_Q4_K_M:  return GGML_TYPE_Q4_K;
        case LLAMA_FTYPE_MOSTLY_Q5_K_S:
        case LLAMA_FTYPE_MOSTLY_Q5_K_M:  return GGML_TYPE_Q5_K;
        case LLAMA_FTYPE_MOSTLY_Q6_K:    return GGML_TYPE_Q6_K;
        // Ternary quants
        case LLAMA_FTYPE_MOSTLY_TQ1_0:   return GGML_TYPE_TQ1_0;
        case LLAMA_FTYPE_MOSTLY_TQ2_0:   return GGML_TYPE_TQ2_0;
        case LLAMA_FTYPE_MOSTLY_PTQ1_0:  return GGML_TYPE_PTQ1_0;
        // Lattice and Non-linear quants
        case LLAMA_FTYPE_MOSTLY_IQ2_XXS: return GGML_TYPE_IQ2_XXS;
        case LLAMA_FTYPE_MOSTLY_IQ2_XS:  return GGML_TYPE_IQ2_XS;
        case LLAMA_FTYPE_MOSTLY_IQ2_S:   return GGML_TYPE_IQ2_XS;
        case LLAMA_FTYPE_MOSTLY_IQ2_M:   return GGML_TYPE_IQ2_S;
        case LLAMA_FTYPE_MOSTLY_IQ3_XXS: return GGML_TYPE_IQ3_XXS;
        case LLAMA_FTYPE_MOSTLY_IQ1_S:   return GGML_TYPE_IQ1_S;
        case LLAMA_FTYPE_MOSTLY_IQ1_M:   return GGML_TYPE_IQ1_M;
        case LLAMA_FTYPE_MOSTLY_IQ4_NL:  return GGML_TYPE_IQ4_NL;
        case LLAMA_FTYPE_MOSTLY_IQ4_XS:  return GGML_TYPE_IQ4_XS;
        case LLAMA_FTYPE_MOSTLY_IQ3_S:
        case LLAMA_FTYPE_MOSTLY_IQ3_M:   return GGML_TYPE_IQ3_S;

        default: return GGML_TYPE_COUNT;
    }
}

static void init_quantize_state_counters(quantize_state_impl & qs, std::vector<tensor_metadata> & metadata) {
    for (auto & tm : metadata) {
        tm.category = tensor_get_category(tm.name);
        if (category_is_attn_v(tm.category)) { ++qs.n_attention_wv; }
        if (tm.category == TENSOR_CATEGORY_OUTPUT) { qs.has_tied_embeddings = false; }
    }

    qs.n_ffn_down = qs.n_ffn_gate = qs.n_ffn_up = (int)(qs.attr.n_layer + qs.attr.n_layer_nextn);
}

// main quantization driver
static void llama_model_quantize_impl(const std::string & fname_inp, const std::string & fname_out, const llama_model_quantize_params * params) {
    llama_ftype ftype = params->ftype;
    int nthread = params->nthread;
    if (nthread <= 0) { nthread = (int)std::thread::hardware_concurrency(); }

    const ggml_type default_type = ftype_get_default_type(ftype);
    if (default_type == GGML_TYPE_COUNT) { throw std::runtime_error(string_format("invalid output file type %d\n", ftype)); }

    const llama_model_kv_override * kv_overrides = params->kv_overrides;

    llama_model_params mparams = llama_model_default_params();
    mparams.kv_overrides = kv_overrides;
    mparams.hparams_only = true;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(fname_inp.c_str(), mparams), llama_model_free);
    if (!model) {
        throw std::runtime_error(string_format("failed to load the hyperparameters of %s", fname_inp.c_str()));
    }

    const quant_model_attributes attr = quant_attributes_from_model(model.get(), kv_overrides);
    quantize_state_impl qs(attr, params);

    quant_source src;
    src.kv_overrides = kv_overrides;
    source_open(src, fname_inp);

    if (params->only_copy) { ftype = source_ftype(src); }
    const std::unordered_map<std::string, std::vector<float>> * values_data = nullptr;
    const std::unordered_map<std::string, std::vector<float>> * activations_data = nullptr;
    const std::unordered_map<std::string, std::vector<float>> * statistics_data = nullptr;
    std::unordered_map<std::string, std::vector<float>> vdata;
    std::unordered_map<std::string, std::vector<float>> adata;
    std::unordered_map<std::string, std::vector<float>> sdata;
    const std::vector<std::string> * stats_schema = nullptr;
    std::vector<std::string> sschema;
    if (params->imatrix) {
        for (const llama_model_imatrix_data * i = params->imatrix; i->name != nullptr; i++) {
            vdata.emplace(i->name, std::vector<float>(i->data, i->data + i->size));
        }

        values_data = & vdata;
        if (values_data) {
            LOG_INF("%s: have importance matrix data with %d entries", __func__, (int)values_data->size());
            qs.has_imatrix = true;
            // check imatrix for nans or infs
            for (const auto & kv : * values_data) {
                for (float f : kv.second) {
                    if (!std::isfinite(f)) { throw std::runtime_error(string_format("imatrix contains non-finite value %f\n", f)); }
                }
            }
        }
    }

    if (params->activations) {
        for (const llama_model_imatrix_data * a = params->activations; a->name != nullptr; a++) {
            adata.emplace(a->name, std::vector<float>(a->data, a->data + a->size));
        }

        activations_data = & adata;
        if (activations_data) {
            LOG_INF(" - %d activations", (int)activations_data->size());
            qs.has_activations = true;
            // check activations for nans or infs
            for (const auto & kv : * activations_data) {
                for (float f : kv.second) {
                    if (!std::isfinite(f)) { throw std::runtime_error(string_format("activations contain non-finite value %f\n", f)); }
                }
            }
        }
    }

    if (params->statistics) {
        for (const llama_model_imatrix_data * s = params->statistics; s->name != nullptr; s++) {
            sdata.emplace(s->name, std::vector<float>(s->data, s->data + s->size));
        }
        if (params->stats_schema) {
            for (const char * const * s = params->stats_schema; * s != nullptr; s++) { sschema.emplace_back(* s); }
            stats_schema = & sschema;
        }

        statistics_data = & sdata;
        if (statistics_data) { LOG_INF(" and %d statistics", (int)statistics_data->size());
        }
    }

    LOG_INF("\n");

    const size_t align = GGUF_DEFAULT_ALIGNMENT;
    gguf_context_ptr ctx_out { gguf_init_empty() };
    std::vector<int> prune_list = {};
    if (params->prune_layers) {
        for (const int32_t * p = params->prune_layers; * p != -1; p++) { prune_list.push_back(* p); }
    }

    // copy the KV pairs from the input file
    gguf_set_kv     (ctx_out.get(), src.ggufs[0].get());
    gguf_set_val_u32(ctx_out.get(), "general.quantization_version", GGML_QNT_VERSION);
    gguf_set_val_u32(ctx_out.get(), "general.file_type", ftype);

    // Remove split metadata
    gguf_remove_key(ctx_out.get(), LLM_KV_SPLIT_NO);
    gguf_remove_key(ctx_out.get(), LLM_KV_SPLIT_COUNT);
    gguf_remove_key(ctx_out.get(), LLM_KV_SPLIT_TENSORS_COUNT);

    if (params->kv_overrides) {
        for (const llama_model_kv_override * kvo = params->kv_overrides; kvo->key[0] != 0; ++kvo) {
            if (kvo->tag == LLAMA_KV_OVERRIDE_TYPE_FLOAT) {
                gguf_set_val_f32(ctx_out.get(), kvo->key, kvo->val_f64);
            } else if (kvo->tag == LLAMA_KV_OVERRIDE_TYPE_INT) {
                // Setting type to UINT32. See https://github.com/ggml-org/llama.cpp/pull/14182 for context
                gguf_set_val_u32(ctx_out.get(), kvo->key, (uint32_t)std::abs(kvo->val_i64));
            } else if (kvo->tag == LLAMA_KV_OVERRIDE_TYPE_BOOL) {
                gguf_set_val_bool(ctx_out.get(), kvo->key, kvo->val_bool);
            } else if (kvo->tag == LLAMA_KV_OVERRIDE_TYPE_STR) {
                gguf_set_val_str(ctx_out.get(), kvo->key, kvo->val_str);
            } else {
                LOG_WRN("%s: unknown KV override type for key %s\n", __func__, kvo->key);
            }
        }
    }

    const std::string key_block_count = attr.arch_name + ".block_count";

    // first layer without its own kv cache
    int n_unused_kv_from = -1;
    {
        uint32_t n_block = 0;
        uint32_t n_shared = 0;
        source_get_key(src, key_block_count, n_block);
        source_get_key(src, attr.arch_name + ".attention.shared_kv_layers", n_shared);
        if (n_shared > 0 && n_shared <= n_block) { n_unused_kv_from = (int)(n_block - n_shared); }
    }

    std::map<int, std::string> mapped;
    int blk_id = 0;

    // make a list of weights
    std::vector<const quant_tensor_weight *> tensors;
    std::unordered_set<std::string> unused_kv_tensors;
    tensors.reserve(src.weights.size());
    for (const auto & it : src.weights) {
        const std::string remapped_name(remap_layer(it.first, prune_list, mapped, blk_id));
        if (remapped_name.empty()) {
            LOG_DBG("%s: pruning tensor %s\n", __func__, it.first.c_str());
            continue;
        }
        if (remapped_name != it.first) {
            ggml_set_name(it.second.tensor, remapped_name.c_str());
            LOG_DBG("%s: tensor %s remapped to %s\n", __func__, it.first.c_str(), ggml_get_name(it.second.tensor));
        }
        if (tensor_name_match_unused_kv(it.first, n_unused_kv_from)) { unused_kv_tensors.insert(remapped_name); }

        tensors.push_back(&it.second);
    }

    if (!prune_list.empty()) { gguf_set_val_u32(ctx_out.get(), key_block_count.c_str(), blk_id); }

    // keep_split requires that the weights are sorted by split index
    if (params->keep_split) {
        std::sort(tensors.begin(), tensors.end(), [](const quant_tensor_weight * a, const quant_tensor_weight * b) {
            if (a->idx == b->idx) { return a->offs < b->offs; }
            return a->idx < b->idx;
        });
    }

    // compute tensor metadata once and cache it
    std::vector<tensor_metadata> metadata(tensors.size());
    for (size_t i = 0; i < tensors.size(); ++i) { metadata[i].name = ggml_get_name(tensors[i]->tensor); }

    // initialize quantization state counters and metadata categories
    init_quantize_state_counters(qs, metadata);

    int idx = 0;
    uint16_t n_split = 1;

    // Assume split index is continuous
    if (params->keep_split) {
        for (const auto * it : tensors) { n_split = std::max((uint16_t)(it->idx + 1), n_split); }
    }

    std::vector<gguf_context_ptr> ctx_outs(n_split);
    ctx_outs[0] = std::move(ctx_out);

    // flag for --dry-run
    bool will_require_imatrix = false;

    // preliminary iteration over all weights
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto * it = tensors[i];
        const struct ggml_tensor * tensor = it->tensor;

        uint16_t i_split = params->keep_split ? it->idx : 0;
        if (!ctx_outs[i_split]) { ctx_outs[i_split].reset(gguf_init_empty()); }
        gguf_add_tensor(ctx_outs[i_split].get(), tensor);

        metadata[i].allows_quantization = tensor_allows_quantization(params, attr, tensor);

        if (metadata[i].allows_quantization) { metadata[i].target_type = llama_tensor_get_type(qs, params, tensor, default_type, metadata[i]); }
        else { metadata[i].target_type = tensor->type; }

        if (metadata[i].allows_quantization && unused_kv_tensors.count(metadata[i].name)) {
            metadata[i].target_type = tensor_type_fallback(qs, tensor, GGML_TYPE_Q4_0);
            LOG_INF("%s: unused tensor (%s shares an earlier layer's kv cache) - converting to %s\n",
                __func__, metadata[i].name.c_str(), ggml_type_name(metadata[i].target_type));
        }

        if (metadata[i].target_type != tensor->type && ggml_needs_scale(metadata[i].target_type)) {
            throw std::runtime_error(string_format("cannot quantize %s to %s: this type needs a weight scale that llama-quantize does not compute",
                metadata[i].name.c_str(), ggml_type_name(metadata[i].target_type)));
        }

        metadata[i].requires_imatrix = tensor_requires_imatrix(tensor->name, metadata[i].target_type, ftype);

        if (params->imatrix) { metadata[i].remapped_imatrix_name = remap_imatrix(tensor->name, mapped); }
        else if (metadata[i].allows_quantization && metadata[i].requires_imatrix) {
            if (params->dry_run) { will_require_imatrix = true; }
            else {
                LOG_ERR("\n============================================================================\n"
                        " ERROR: this quantization requires an importance matrix!\n"
                        "        - offending tensor: %s\n"
                        "        - target type: %s\n"
                        "============================================================================\n\n",
                        metadata[i].name.c_str(), ggml_type_name(metadata[i].target_type));
                throw std::runtime_error("this quantization requires an imatrix!");
            }
        }
    }

    // report missing imatrix coverage early
    if (values_data) {
        std::vector<std::string> no_imatrix;
        for (size_t i = 0; i < tensors.size(); ++i) {
            const char * name = metadata[i].name.c_str();
            if (!metadata[i].allows_quantization || unused_kv_tensors.count(metadata[i].name)) { continue; }
            if (tensor_name_match_token_embd(name) || tensor_name_match_output_weight(name)) { continue; }
            if (!values_data->count(metadata[i].remapped_imatrix_name)) { no_imatrix.push_back(metadata[i].name); }
        }

        if (!no_imatrix.empty()) {
            LOG_WRN("%s: %zu quantizable tensors have no imatrix data:\n", __func__, no_imatrix.size());
            for (const auto & name : no_imatrix) { LOG_WRN("%s:     %s\n", __func__, name.c_str()); }
        }
    }

    // Set split info if needed
    if (n_split > 1) {
        for (size_t i = 0; i < ctx_outs.size(); ++i) {
            gguf_set_val_u16(ctx_outs[i].get(), LLM_KV_SPLIT_NO, i);
            gguf_set_val_u16(ctx_outs[i].get(), LLM_KV_SPLIT_COUNT, n_split);
            gguf_set_val_i32(ctx_outs[i].get(), LLM_KV_SPLIT_TENSORS_COUNT, (int32_t)tensors.size());
        }
    }

    size_t total_size_org = 0;
    size_t total_size_new = 0;

    std::vector<std::thread> workers;
    workers.reserve(nthread);

    std::vector<quant_no_init<uint8_t>> read_data;
    std::vector<quant_no_init<uint8_t>> work;
    std::vector<quant_no_init<float>> f32_conv_buf;

    const size_t max_buf_size = params->max_buf_size ? params->max_buf_size : LLAMA_QUANT_MAX_BUF_SIZE;

    std::unordered_map<std::string, ggml_type> bpw_overrides = {};
    if ((params->target_bpw != -1.0f || params->target_size != -1) && !params->only_copy) {
        if (params->imatrix) {
            if (params->pure) {
                LOG_WRN("%s: --target-bpw/--target-size specified with --pure, ignoring --pure\n", __func__);
            }
            if (params->target_size >= 0) {
                LOG_INF("%s: computing tensor quantization mix to achieve file size %.2f MiB\n", __func__, (double)params->target_size / 1024.0 / 1024.0);
            } else {
                LOG_INF("%s: computing tensor quantization mix to achieve %.4f bpw\n", __func__, params->target_bpw);
            }

            if (qs.has_ignored_types) {
                std::string excluded;
                for (size_t i = 0; i < qs.ignored_types.size(); ++i) {
                    if (qs.ignored_types[i]) {
                        if (!excluded.empty()) { excluded += ", "; }
                        excluded += ggml_type_name((ggml_type)i);
                    }
                }

                LOG_INF("%s: --target-exclude ignores quant types: %s\n", __func__, excluded.c_str());

                // pinned types have precedence over ignored
                for (const auto & p : qs.tensor_type_patterns) {
                    if (p.type < GGML_TYPE_COUNT && qs.ignored_types[p.type]) {
                        LOG_WRN("%s: --tensor-type pattern '%s' pins type %s which is ignored by --target-exclude, keeping the pinned type\n",
                            __func__, p.pattern.c_str(), ggml_type_name(p.type));
                    }
                }

                const std::pair<const char *, ggml_type> type_flags[] = {
                    { "--token-embedding-type", params->token_embedding_type },
                    { "--output-tensor-type",   params->output_tensor_type },
                };
                for (const auto & [flag, type] : type_flags) {
                    if (type < GGML_TYPE_COUNT && qs.ignored_types[type]) {
                        LOG_WRN("%s: %s pins type %s which is ignored by --target-exclude, keeping the pinned type\n", __func__, flag, ggml_type_name(type));
                    }
                }
            }

            // Build tensor type map from --tensor-type + embedding + output flags
            std::unordered_map<std::string, ggml_type> locked_tensors;
            for (size_t i = 0; i < tensors.size(); ++i) {
                if (!metadata[i].allows_quantization) { continue; }
                const char * name = ggml_get_name(tensors[i]->tensor);
                ggml_type locked = tensor_type_override_for(qs, name);
                if (metadata[i].category == TENSOR_CATEGORY_TOKEN_EMBD) {
                    const bool named = locked != GGML_TYPE_COUNT && std::strcmp(name, "per_layer_token_embd.weight") == 0;
                    if (params->token_embedding_type < GGML_TYPE_COUNT && !named) {
                        locked = params->token_embedding_type;
                    } else if (locked == GGML_TYPE_COUNT && qs.has_tied_embeddings && params->output_tensor_type < GGML_TYPE_COUNT) {
                        // tied embeddings take the output type, same as in llama_tensor_get_type_impl
                        locked = params->output_tensor_type;
                    }
                } else if (metadata[i].category == TENSOR_CATEGORY_OUTPUT && params->output_tensor_type < GGML_TYPE_COUNT) {
                    locked = params->output_tensor_type;
                }

                if (locked != GGML_TYPE_COUNT && locked != tensors[i]->tensor->type && ggml_needs_scale(locked)) {
                    throw std::runtime_error(string_format("can't quantize %s to %s: this type needs a weight scale that llama-quantize can't compute",
                        name, ggml_type_name(locked)));
                }

                if (locked != GGML_TYPE_COUNT) { locked_tensors[name] = locked; }
            }

            // do not allocate budget to unused kv tensors
            for (size_t i = 0; i < tensors.size(); ++i) {
                if (metadata[i].allows_quantization && unused_kv_tensors.count(metadata[i].name)) {
                    locked_tensors[metadata[i].name] = metadata[i].target_type;
                }
            }

            // get quantization type overrides targeting a given bits per weight budget
            const auto * lt = locked_tensors.empty() ? nullptr : & locked_tensors;
            bpw_overrides = target_bpw_type(src, qs, tensors, mapped, values_data, activations_data, statistics_data, stats_schema, lt, nthread);
            for (size_t i = 0; i < tensors.size(); ++i) {
                const std::string name = ggml_get_name(tensors[i]->tensor);
                auto it = bpw_overrides.find(name);
                if (it != bpw_overrides.end()) {
                    metadata[i].target_type = it->second;
                    metadata[i].requires_imatrix = tensor_requires_imatrix(name.c_str(), metadata[i].target_type, ftype);
                }
            }
        } else {
            throw std::runtime_error(string_format("--target-bpw/--target-size require an imatrix but none was provided\n"));
        }
    }

    int cur_split = -1;
    std::ofstream fout;
    auto close_ofstream = [&]() {
        // Write metadata and close file handler
        if (fout.is_open()) {
            fout.seekp(0);
            std::vector<uint8_t> data(gguf_get_meta_size(ctx_outs[cur_split].get()));
            gguf_get_meta_data(ctx_outs[cur_split].get(), data.data());
            fout.write((const char *) data.data(), data.size());
            fout.close();
        }
    };
    auto new_ofstream = [&](int index) {
        cur_split = index;
        GGML_ASSERT(ctx_outs[cur_split] && "Find uninitialized gguf_context");
        std::string fname = fname_out;
        if (params->keep_split) {
            std::vector<char> split_path(fname_out.size() + sizeof("-00000-of-00000.gguf"), 0);
            llama_split_path(split_path.data(), split_path.size(), fname_out.c_str(), cur_split, n_split);
            fname = std::string(split_path.data());
        }

        fout = std::ofstream(fname, std::ios::binary);
        fout.exceptions(std::ofstream::failbit); // fail fast on write errors
        const size_t meta_size = gguf_get_meta_size(ctx_outs[cur_split].get());
        // placeholder for the meta data
        ::zeros(fout, meta_size);
    };

    // no output file for --dry-run
    if (!params->dry_run) { new_ofstream(0); }

    // main loop: iterate over all weights
    for (size_t i = 0; i < tensors.size(); ++i) {
        if (params->abort_callback && params->abort_callback(params->abort_callback_data)) { throw std::runtime_error("interrupted"); }
        const auto & weight = *tensors[i];
        const auto & tm = metadata[i];
        ggml_tensor * tensor = weight.tensor;

        if (!params->dry_run && (weight.idx != cur_split && params->keep_split)) {
            close_ofstream();
            new_ofstream(weight.idx);
        }

        const size_t tensor_size = ggml_nbytes(tensor);

        // read a byte range of the current tensor
        auto load_range = [&](size_t offs, size_t size) -> const void * {
            if (!source_mapped(src, weight.idx) && read_data.size() < size) { read_data.resize(size); }
            return source_read(src, weight, offs, size, read_data.data());
        };

        LOG_INF("[%4d/%4d] %-36s - [%s], type = %6s, ",
            ++idx, (int) src.weights.size(), ggml_get_name(tensor), format_tensor_shape(tensor).c_str(), ggml_type_name(tensor->type));

        const ggml_type cur_type = tensor->type;
        const ggml_type new_type = tm.target_type;

        // If we've decided to quantize to the same type the tensor is already in then there's nothing to do.
        bool quantize = cur_type != new_type;

        size_t new_size;

        if (params->dry_run) {
            // the --dry-run option calculates the final quantization size without quantizing
            if (quantize) {
                new_size = ggml_nrows(tensor) * ggml_row_size(new_type, tensor->ne[0]);
                LOG_INF("size = %.2f MiB -> %.2f MiB (%s)\n", tensor_size/1024.0/1024.0, new_size/1024.0/1024.0, ggml_type_name(new_type));
                if (!will_require_imatrix && tm.requires_imatrix) { will_require_imatrix = true; }
            } else {
                new_size = tensor_size;
                LOG_INF("size = %.2f MiB\n", new_size/1024.0/1024.0);
            }
            total_size_org += tensor_size;
            total_size_new += new_size;
        } else {
            // no --dry-run, perform quantization
            if (!quantize) {
                new_size = tensor_size;
                LOG_INF("size = %.2f MiB\n", tensor_size/1024.0/1024.0);

                // copy in slabs of whole rows, so that each slab can be validated
                const size_t row_size   = ggml_row_size(tensor->type, tensor->ne[0]);
                const size_t slab_size  = std::max<size_t>(row_size, (max_buf_size/row_size)*row_size);

                for (size_t offs = 0; offs < tensor_size; offs += slab_size) {
                    const size_t size = std::min(slab_size, tensor_size - offs);
                    fout.write((const char *) load_range(offs, size), size);
                }
            } else {
                const float * imatrix = nullptr;
                if (values_data) {
                    auto it = values_data->find(tm.remapped_imatrix_name);
                    if (it == values_data->end()) {
                        LOG_INF("\n====== %s: did not find imatrix data for %s\n", __func__, tensor->name);
                    } else {
                        if (it->second.size() == (size_t)tensor->ne[0]*tensor->ne[2]*tensor->ne[3]) {
                            imatrix = it->second.data();
                        } else {
                            LOG_INF("\n====== %s: imatrix size %d is different from tensor size %d for %s\n", __func__,
                                    (int)it->second.size(), (int)tensor->ne[0] * (int)tensor->ne[2] * (int)tensor->ne[3], tensor->name);

                            // this can happen when quantizing an old mixtral model with split tensors with a new incompatible imatrix
                            // this is a significant error and it may be good idea to abort the process if this happens,
                            // since many people will miss the error and not realize that most of the model is being quantized without an imatrix
                            // tok_embd should be ignored in this case, since it always causes this warning
                            if (!tensor_name_match_token_embd(tensor->name)) {
                                throw std::runtime_error(string_format("imatrix size %d is different from tensor size %d for %s",
                                    (int)it->second.size(), (int)tensor->ne[0] * (int)tensor->ne[2] * (int)tensor->ne[3], tensor->name));
                            }
                        }
                    }
                }
                if (!imatrix && tm.requires_imatrix) {
                    LOG_ERR("\n\n============================================================\n");
                    LOG_ERR("Missing importance matrix for tensor %s in a very low-bit quantization\n", tensor->name);
                    LOG_ERR("The result will be garbage, so bailing out\n");
                    LOG_ERR("============================================================\n\n");
                    throw std::runtime_error(string_format("Missing importance matrix for tensor %s in a very low-bit quantization", tensor->name));
                }

                if (ggml_is_quantized(tensor->type) && !params->allow_requantize) {
                    throw std::runtime_error(string_format("requantizing from type %s is disabled", ggml_type_name(tensor->type)));
                }

                LOG_INF("converting to %7s ", ggml_type_name(new_type));
                common_log_flush(common_log_main());
                fflush(stdout);

                const int64_t n_per_row = tensor->ne[0];
                const int64_t nrows_per_expert = tensor->ne[1];
                const int64_t nrows_total = ggml_nrows(tensor);

                const size_t row_size_src = ggml_row_size(tensor->type, n_per_row);
                const size_t row_size_dst = ggml_row_size(new_type,     n_per_row);

                // process the rows in slabs, so that the buffers stay below max_buf_size
                const size_t bytes_per_row = row_size_src + row_size_dst + (tensor->type == GGML_TYPE_F32 ? 0 : n_per_row*sizeof(float));
                const int64_t nrows_slab = std::max<int64_t>(1, std::min<int64_t>(nrows_total, max_buf_size/bytes_per_row));

                static constexpr int64_t min_chunk_size = 32 * 512;
                const int64_t chunk_size = (n_per_row >= min_chunk_size ? n_per_row : n_per_row * ((min_chunk_size + n_per_row - 1)/n_per_row));

                // process rows across all experts in one pass to keep all threads busy
                new_size = 0;
                for (int64_t ir = 0; ir < nrows_total; ir += nrows_slab) {
                    const int64_t nrows_cur = std::min(nrows_slab, nrows_total - ir);
                    const int64_t nelements_cur = nrows_cur * n_per_row;

                    const void * src = load_range(ir*row_size_src, nrows_cur*row_size_src);

                    const float * f32_data;
                    if (tensor->type == GGML_TYPE_F32) {
                        f32_data = (const float *) src;
                    } else {
                        if (f32_conv_buf.size() < (size_t) nelements_cur) {
                            f32_conv_buf.resize(nelements_cur);
                        }
                        llama_tensor_dequantize_impl(tensor->type, src, (float *) f32_conv_buf.data(), workers, nelements_cur, nthread);
                        f32_data = (const float *) f32_conv_buf.data();
                    }

                    if (work.size() < nrows_cur*row_size_dst) {
                        work.resize(nrows_cur*row_size_dst);
                    }

                    const int64_t nchunk = (nelements_cur + chunk_size - 1)/chunk_size;
                    const int64_t nthread_use = nthread > 1 ? std::max((int64_t)1, std::min((int64_t)nthread, nchunk)) : 1;

                    const size_t size_cur = llama_tensor_quantize_impl(new_type, f32_data, work.data(), chunk_size, ir, nrows_cur, nrows_per_expert, n_per_row, imatrix, workers, nthread_use);

                    fout.write((const char *) work.data(), size_cur);
                    new_size += size_cur;
                }
                LOG_INF("size = %.2f MiB -> %.2f MiB\n", tensor_size/1024.0/1024.0, new_size/1024.0/1024.0);
            }
            total_size_org += tensor_size;
            total_size_new += new_size;

            // update the gguf metadata as we go
            gguf_set_tensor_type(ctx_outs[cur_split].get(), metadata[i].name.c_str(), new_type);
            GGML_ASSERT(gguf_get_tensor_size(ctx_outs[cur_split].get(), gguf_find_tensor(ctx_outs[cur_split].get(), metadata[i].name.c_str())) == new_size);

            // tensor data is already written, add the padding
            zeros(fout, GGML_PAD(new_size, align) - new_size);

            source_unmap(src, weight);
        }
    }

    if (!params->dry_run) { close_ofstream(); }

    LOG_INF("%s: model size  = %8.2f MiB (%7.4f BPW)\n", __func__, total_size_org/1024.0/1024.0, total_size_org*8.0/src.n_elements);
    LOG_INF("%s: quant size  = %8.2f MiB (%7.4f BPW)\n", __func__, total_size_new/1024.0/1024.0, total_size_new*8.0/src.n_elements);

    if (!params->imatrix && params->dry_run && will_require_imatrix) {
        LOG_WRN("%s: WARNING: dry run completed successfully, but actually completing this quantization will require an imatrix!\n", __func__);
    }

    if (qs.n_fallback > 0) {
        LOG_WRN("%s: WARNING: %d of %d tensor(s) required fallback quantization\n", __func__, qs.n_fallback, (int) src.weights.size());
    }
}

// interface implementation
llama_model_quantize_params model_quantize_default_params() {
    llama_model_quantize_params result = {
        /*.nthread                     =*/ 0,
        /*.ftype                       =*/ LLAMA_FTYPE_MOSTLY_Q8_0,
        /*.output_tensor_type          =*/ GGML_TYPE_COUNT,
        /*.token_embedding_type        =*/ GGML_TYPE_COUNT,
        /*.allow_requantize            =*/ false,
        /*.quantize_output_tensor      =*/ true,
        /*.only_copy                   =*/ false,
        /*.pure                        =*/ false,
        /*.keep_split                  =*/ false,
        /*.dry_run                     =*/ false,
        /*.imatrix                     =*/ nullptr,
        /*.kv_overrides                =*/ nullptr,
        /*.tt_overrides                =*/ nullptr,
        /*.prune_layers                =*/ nullptr,
        /*.max_buf_size                =*/ LLAMA_QUANT_MAX_BUF_SIZE,
        /*.activations                 =*/ nullptr,
        /*.statistics                  =*/ nullptr,
        /*.stats_schema                =*/ nullptr,
        /*.target_bpw                  =*/ -1.0f,
        /*.target_size                 =*/ -1,
        /*.state_file                  =*/ nullptr,
        /*.target_exclude              =*/ nullptr,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.dkl_probes                  =*/ nullptr
    };

    return result;
}

uint32_t model_quantize(const char * fname_inp, const char * fname_out, const llama_model_quantize_params * params) {
    uint32_t res = 0;
    try { llama_model_quantize_impl(fname_inp, fname_out, params); }
    catch (const std::exception & err) {
        LOG_ERR("%s: failed to quantize: %s\n", __func__, err.what());
        res = 1;
    }

    common_log_flush(common_log_main());

    return res;
}

// Helper functions for external tools exposed in llama-quant.h
quantize_state_impl * quant_init(const quant_model_attributes * attr, const llama_model_quantize_params * params) {
    return new quantize_state_impl(*attr, params);
}

void quant_free(const quantize_state_impl * qs) {
    delete qs;
}

bool quant_tensor_allows_quantization(const quantize_state_impl * qs, const ggml_tensor * tensor) {
    return tensor_allows_quantization(qs->params, qs->attr, tensor);
}

ggml_type quant_get_fallback_type(const ggml_tensor * tensor, ggml_type type) {
    return compatible_type_for(tensor, type);
}

void quant_compute_types(
    quantize_state_impl * qs,
    const llama_ftype ftype,
    ggml_tensor ** tensors,
    ggml_type * result_types,
    const size_t n_tensors
) {
    // reset per-computation state
    qs->n_attention_wv = 0;
    qs->n_ffn_down = 0;
    qs->n_ffn_gate = 0;
    qs->n_ffn_up = 0;
    qs->i_attention_wv = 0;
    qs->i_ffn_down = 0;
    qs->i_ffn_gate = 0;
    qs->i_ffn_up = 0;
    qs->n_fallback = 0;
    qs->has_imatrix = false;
    qs->has_tied_embeddings = true;

    // build metadata from tensor names
    std::vector<tensor_metadata> metadata(n_tensors);
    for (size_t i = 0; i < n_tensors; i++) { metadata[i].name = ggml_get_name(tensors[i]); }

    // initialize counters and categories
    init_quantize_state_counters(*qs, metadata);

    // use a local copy of params with the requested ftype
    llama_model_quantize_params local_params = *qs->params;
    local_params.ftype = ftype;

    const ggml_type default_type = ftype_get_default_type(ftype);

    // compute types
    for (size_t i = 0; i < n_tensors; i++) { result_types[i] = llama_tensor_get_type(*qs, &local_params, tensors[i], default_type, metadata[i]); }
}
