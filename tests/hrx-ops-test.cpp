#include "backend-context.h"
#include "backend-buffer-binding.h"
#include "dispatch/dispatch-scheduler.h"
#include "dispatch_registration/common/dispatch-gated-mul-mat-id.h"
#include "dispatch_registration/common/dispatch-mul-mat-id.h"
#include "dispatch_registration/common/dispatch-activation-publication.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-hrx.h"
#include "hrx-interop-utils.h"
#include "hrx_runtime.h"
#include "hrx-api-compat.h"
#include "ggml-impl.h"
#include "ggml-quants.h"
#include "ggml.h"
#include "graph/graph.h"
#include "kernel-corpus/kernel-corpus.h"
#include "rope-claim-params.h"
#include "runtime/graph-executor.h"
#include "testing_suite.h"

#include <algorithm>
#include <array>
#include <cinttypes>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <type_traits>
#include <cstdint>
#include <utility>
#include <vector>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (false)

// engine#2774: an equality that says both sides when it fails, so a count or a layout that moved reads as its new
// value rather than as a bare "requirement failed". Integers compare by value across signedness (2 against a size_t).
template <typename L, typename R> static bool require_eq_equal(const L & lhs, const R & rhs) {
    if constexpr (std::is_integral_v<L> && std::is_integral_v<R> && std::is_signed_v<L> != std::is_signed_v<R>) {
        if constexpr (std::is_signed_v<L>) {
            return lhs >= 0 && static_cast<std::uintmax_t>(lhs) == static_cast<std::uintmax_t>(rhs);
        } else {
            return rhs >= 0 && static_cast<std::uintmax_t>(lhs) == static_cast<std::uintmax_t>(rhs);
        }
    } else {
        return lhs == rhs;
    }
}
#define REQUIRE_EQ(lhs, rhs)                                                                                        \
    do {                                                                                                          \
        const auto & require_eq_lhs = (lhs);                                                                      \
        const auto & require_eq_rhs = (rhs);                                                                      \
        if (!require_eq_equal(require_eq_lhs, require_eq_rhs)) {                                                  \
            std::ostringstream require_eq_out;                                                                    \
            require_eq_out << require_eq_lhs << " vs " << require_eq_rhs;                                         \
            std::fprintf(stderr, "%s:%d: requirement failed: %s == %s (%s)\n", __FILE__, __LINE__, #lhs, #rhs,  \
                         require_eq_out.str().c_str());                                                           \
            std::abort();                                                                                         \
        }                                                                                                         \
    } while (false)

static void restore_environment_value(const char * name, bool had_value, const std::string & value) {
    if (had_value) {
        REQUIRE(setenv(name, value.c_str(), 1) == 0);
    } else {
        REQUIRE(unsetenv(name) == 0);
    }
}

static std::string expected_config_value(float value) {
    std::ostringstream out;
    out.precision(9);
    out << value;
    return out.str();
}

static constexpr float   kQwenRmsNormEps        = 0.000001f;
static constexpr int64_t kQwenFlashHeadSize     = 128;
static constexpr int64_t kQwenRouterExpertCount = 128;
static constexpr int64_t kQwenRouterRouteCount  = 8;
static constexpr int64_t kQwenHiddenSize        = 2048;
static constexpr int64_t kQwenMoeIntermediate   = 768;
static constexpr int64_t kQwenVocabularyCount   = 151936;
static constexpr int64_t kGemmaHiddenSize       = 3840;
static constexpr int64_t kGemmaPromptTokenCount = 18;
static constexpr float   kGemmaRmsNormEps       = 0.000001f;

static ggml::hrx::Value make_test_value(ggml::hrx::ValueId        id,
                                        ggml::hrx::ValueStorageId storage,
                                        ggml::hrx::ValueId        storage_root,
                                        ggml::hrx::ValueId        alias_source,
                                        size_t                    storage_offset,
                                        size_t                    storage_byte_count,
                                        ggml_type                 type,
                                        int64_t                   element_count) {
    ggml::hrx::Value value   = {};
    value.id                 = id;
    value.kind               = ggml::hrx::ValueKind::Transient;
    value.storage            = storage;
    value.storage_root       = storage_root;
    value.alias_source       = alias_source;
    value.storage_offset     = storage_offset;
    value.storage_byte_count = storage_byte_count;
    value.type               = type;
    value.ne                 = { element_count, 1, 1, 1 };
    value.nb                 = { ggml_type_size(type), ggml_type_size(type) * static_cast<size_t>(element_count),
                                 ggml_type_size(type) * static_cast<size_t>(element_count),
                                 ggml_type_size(type) * static_cast<size_t>(element_count) };
    value.element_count      = element_count;
    value.byte_count         = ggml_row_size(type, element_count);
    value.contiguous         = true;
    return value;
}

static std::vector<float> make_input(int64_t hidden_size, int64_t token_count) {
    std::vector<float> data(hidden_size * token_count);
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>((i % 29) - 14) * 0.125f;
    }
    return data;
}

static std::vector<float> make_weight(int64_t hidden_size) {
    std::vector<float> data(hidden_size);
    for (int64_t i = 0; i < hidden_size; ++i) {
        data[i] = 0.5f + static_cast<float>(i % 17) * 0.03125f;
    }
    return data;
}

// engine#2774: the low-token striped variant has no registration, so every shape runs the plain kernel.
static const char * expected_plain_rmsnorm_binary_kernel(int64_t /*hidden_size*/, int64_t /*token_count*/) {
    return "loom_libs:ggml_rmsnorm_binary_f32";
}

// engine#2774: the format-generic matmul kernels the Loom tree selects today, measured without the add-on. The kquant
// family (engine#444) reads the block formats as stored; the rest run the generic f32 kernels.
static constexpr const char * kKquantDecode = "loom_libs:ggml_kquant_mul_mat_decode_f32";         // 1 token
static constexpr const char * kKquantTokens = "loom_libs:ggml_kquant_mul_mat_decode_tokens_f32";  // a few tokens
static constexpr const char * kF32Decode    = "loom_libs:ggml_mul_mat_f32_f32_decode_wave64";     // 1 token
static constexpr const char * kF32Wmma      = "loom_libs:ggml_mul_mat_f32_f32_wmma";
static constexpr const char * kSwigluWmma   = "loom_libs:ggml_mul_mat_swiglu_f32_f32_wmma";
// engine#3120 opt-in for the dense rows the add-on serves in the shipped build: the row accepts a hip: kernel for the
// node and still compares its value against the CPU reference.
static constexpr const char * kAddonDense   = "addon_dense";

static std::vector<float> make_router_input(int64_t hidden_size, int64_t token_count) {
    std::vector<float> data(hidden_size * token_count);
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>((i % 41) - 20) * 0.01f;
    }
    return data;
}

static std::vector<float> make_router_weight(int64_t hidden_size, int64_t expert_count) {
    std::vector<float> data(hidden_size * expert_count);
    for (int64_t expert = 0; expert < expert_count; ++expert) {
        for (int64_t column = 0; column < hidden_size; ++column) {
            data[expert * hidden_size + column] = static_cast<float>(((expert + column) % 31) - 15) * 0.0025f;
        }
    }
    return data;
}

static std::vector<float> make_router_logits(int64_t token_count) {
    std::vector<float> data(kQwenRouterExpertCount * token_count);
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>(i % kQwenRouterRouteCount);
    }
    return data;
}

static std::vector<float> make_flash_query(int64_t token_count, int64_t head_size = kQwenFlashHeadSize) {
    std::vector<float> data(static_cast<size_t>(head_size) * static_cast<size_t>(token_count));
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        data[i] = static_cast<float>((i % 37) - 18) * 0.01f;
    }
    return data;
}

static std::vector<ggml_fp16_t> make_flash_key_value(int64_t token_count,
                                                     int     offset,
                                                     int64_t head_size = kQwenFlashHeadSize) {
    std::vector<ggml_fp16_t> data(static_cast<size_t>(head_size) * static_cast<size_t>(token_count));
    for (int64_t i = 0; i < static_cast<int64_t>(data.size()); ++i) {
        const float value = static_cast<float>(((i + offset) % 31) - 15) * 0.015f;
        data[i]           = ggml_fp32_to_fp16(value);
    }
    return data;
}

static std::vector<ggml_fp16_t> make_flash_mask(int64_t query_token_count, int64_t key_value_token_count) {
    std::vector<ggml_fp16_t> data(query_token_count * key_value_token_count);
    for (int64_t query = 0; query < query_token_count; ++query) {
        for (int64_t key = 0; key < key_value_token_count; ++key) {
            const float value                         = key <= query + 1 ? 0.0f : -10000.0f;
            data[query * key_value_token_count + key] = ggml_fp32_to_fp16(value);
        }
    }
    return data;
}

static std::vector<float> rmsnorm_mul_reference(const std::vector<float> & input,
                                                const std::vector<float> & weight,
                                                int64_t                    hidden_size,
                                                int64_t                    token_count) {
    std::vector<float> output(input.size());
    for (int64_t token = 0; token < token_count; ++token) {
        float sum_squares = 0.0f;
        for (int64_t column = 0; column < hidden_size; ++column) {
            const float value = input[token * hidden_size + column];
            sum_squares += value * value;
        }
        const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(hidden_size) + kQwenRmsNormEps);
        for (int64_t column = 0; column < hidden_size; ++column) {
            output[token * hidden_size + column] = input[token * hidden_size + column] * scale * weight[column];
        }
    }
    return output;
}

static std::vector<float> rmsnorm_reference(const std::vector<float> & input,
                                            int64_t                    hidden_size,
                                            int64_t                    token_count,
                                            float                      epsilon) {
    std::vector<float> output(input.size());
    for (int64_t token = 0; token < token_count; ++token) {
        float sum_squares = 0.0f;
        for (int64_t column = 0; column < hidden_size; ++column) {
            const float value = input[token * hidden_size + column];
            sum_squares += value * value;
        }
        const float scale = 1.0f / std::sqrt(sum_squares / static_cast<float>(hidden_size) + epsilon);
        for (int64_t column = 0; column < hidden_size; ++column) {
            output[token * hidden_size + column] = input[token * hidden_size + column] * scale;
        }
    }
    return output;
}

static std::vector<float> router_projection_reference(const std::vector<float> & input,
                                                      const std::vector<float> & weight,
                                                      int64_t                    hidden_size,
                                                      int64_t                    expert_count,
                                                      int64_t                    token_count) {
    std::vector<float> output(expert_count * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t expert = 0; expert < expert_count; ++expert) {
            float sum = 0.0f;
            for (int64_t column = 0; column < hidden_size; ++column) {
                sum += input[token * hidden_size + column] * weight[expert * hidden_size + column];
            }
            output[token * expert_count + expert] = sum;
        }
    }
    return output;
}

struct RouterTop8Reference {
    std::vector<int32_t> ids;
    std::vector<float>   weights;
};

static RouterTop8Reference router_top8_reference(const std::vector<float> & logits, int64_t token_count) {
    RouterTop8Reference reference;
    reference.ids.resize(kQwenRouterRouteCount * token_count);
    reference.weights.resize(kQwenRouterRouteCount * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        bool    used[kQwenRouterExpertCount]    = {};
        int64_t selected[kQwenRouterRouteCount] = {};
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            int64_t best_expert = -1;
            float   best_value  = -std::numeric_limits<float>::infinity();
            for (int64_t expert = 0; expert < kQwenRouterExpertCount; ++expert) {
                const float value = logits[token * kQwenRouterExpertCount + expert];
                if (!used[expert] &&
                    (best_expert < 0 || value > best_value || (value == best_value && expert < best_expert))) {
                    best_value  = value;
                    best_expert = expert;
                }
            }
            selected[route]   = best_expert;
            used[best_expert] = true;
            reference.ids[token * kQwenRouterRouteCount + route] = static_cast<int32_t>(best_expert);
        }

        float max_selected = -std::numeric_limits<float>::infinity();
        for (const int64_t expert : selected) {
            max_selected = std::max(max_selected, logits[token * kQwenRouterExpertCount + expert]);
        }
        float sum = 0.0f;
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            const float value = std::exp(logits[token * kQwenRouterExpertCount + selected[route]] - max_selected);
            reference.weights[token * kQwenRouterRouteCount + route] = value;
            sum += value;
        }
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            reference.weights[token * kQwenRouterRouteCount + route] /= sum;
        }
    }
    return reference;
}

static std::vector<float> flash_attention_reference(const std::vector<float> &       query,
                                                    const std::vector<ggml_fp16_t> & key,
                                                    const std::vector<ggml_fp16_t> & value,
                                                    const std::vector<ggml_fp16_t> & mask,
                                                    int64_t                          query_token_count,
                                                    int64_t                          key_value_token_count,
                                                    int64_t                          qk_head_size = kQwenFlashHeadSize,
                                                    int64_t                          value_head_size = -1,
                                                    float                            scale           = 0.0f) {
    const int64_t      actual_value_head_size = value_head_size > 0 ? value_head_size : qk_head_size;
    std::vector<float> output(static_cast<size_t>(query_token_count) * static_cast<size_t>(actual_value_head_size));
    const float        actual_scale = scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(qk_head_size)) : scale;
    for (int64_t query_token = 0; query_token < query_token_count; ++query_token) {
        std::vector<float> scores(key_value_token_count);
        float              max_score = -std::numeric_limits<float>::infinity();
        for (int64_t key_token = 0; key_token < key_value_token_count; ++key_token) {
            float dot = 0.0f;
            for (int64_t channel = 0; channel < qk_head_size; ++channel) {
                dot += query[query_token * qk_head_size + channel] *
                       ggml_fp16_to_fp32(key[key_token * qk_head_size + channel]);
            }
            const float score =
                dot * actual_scale + ggml_fp16_to_fp32(mask[query_token * key_value_token_count + key_token]);
            scores[key_token] = score;
            max_score         = std::max(max_score, score);
        }

        float sum = 0.0f;
        for (float & score : scores) {
            score = std::exp(score - max_score);
            sum += score;
        }
        for (int64_t channel = 0; channel < actual_value_head_size; ++channel) {
            float weighted_sum = 0.0f;
            for (int64_t key_token = 0; key_token < key_value_token_count; ++key_token) {
                const float probability = scores[key_token] / sum;
                weighted_sum += probability * ggml_fp16_to_fp32(value[key_token * actual_value_head_size + channel]);
            }
            output[query_token * actual_value_head_size + channel] = weighted_sum;
        }
    }
    return output;
}

static ggml_tensor * build_rmsnorm_mul_graph(ggml_context * ctx,
                                             ggml_tensor *  input,
                                             ggml_tensor *  weight,
                                             float          eps = kQwenRmsNormEps) {
    ggml_tensor * rms = ggml_rms_norm(ctx, input, eps);
    REQUIRE(rms != nullptr);
    ggml_tensor * output = ggml_mul(ctx, rms, weight);
    REQUIRE(output != nullptr);
    return output;
}

static ggml_tensor * build_qwen_flash_attention_graph(ggml_context * ctx,
                                                      ggml_tensor *  query,
                                                      ggml_tensor *  key,
                                                      ggml_tensor *  value,
                                                      ggml_tensor *  mask,
                                                      int64_t        head_size = kQwenFlashHeadSize,
                                                      float          scale     = 0.0f) {
    const float   actual_scale = scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(head_size)) : scale;
    ggml_tensor * output       = ggml_flash_attn_ext(ctx, query, key, value, mask, actual_scale, 0.0f, 0.0f);
    REQUIRE(output != nullptr);
    return output;
}

static ggml_tensor * build_qwen_router_top8_graph(ggml_context * ctx,
                                                  ggml_tensor *  logits,
                                                  ggml_tensor ** route_ids = nullptr) {
    ggml_tensor * probs = ggml_soft_max(ctx, logits);
    REQUIRE(probs != nullptr);
    ggml_tensor * probs_reshaped = ggml_reshape_3d(ctx, probs, 1, logits->ne[0], logits->ne[1]);
    REQUIRE(probs_reshaped != nullptr);
    ggml_tensor * argsort = ggml_argsort(ctx, probs, GGML_SORT_ORDER_DESC);
    REQUIRE(argsort != nullptr);
    ggml_tensor * topk = ggml_view_2d(ctx, argsort, kQwenRouterRouteCount, logits->ne[1], argsort->nb[1], 0);
    REQUIRE(topk != nullptr);
    if (route_ids != nullptr) {
        *route_ids = topk;
    }
    ggml_tensor * selected = ggml_get_rows(ctx, probs_reshaped, topk);
    REQUIRE(selected != nullptr);
    ggml_tensor * selected_reshaped = ggml_reshape_2d(ctx, selected, kQwenRouterRouteCount, logits->ne[1]);
    REQUIRE(selected_reshaped != nullptr);
    ggml_tensor * sum = ggml_sum_rows(ctx, selected_reshaped);
    REQUIRE(sum != nullptr);
    ggml_tensor * clamped_sum = ggml_clamp(ctx, sum, 1.0e-7f, std::numeric_limits<float>::infinity());
    REQUIRE(clamped_sum != nullptr);
    ggml_tensor * normalized = ggml_div(ctx, selected_reshaped, clamped_sum);
    REQUIRE(normalized != nullptr);
    ggml_tensor * output = ggml_reshape_3d(ctx, normalized, 1, kQwenRouterRouteCount, logits->ne[1]);
    REQUIRE(output != nullptr);
    return output;
}

static std::string kernel_name_for_id(uint64_t kernel_id) {
    const ggml::hrx::KernelResolveResult resolved =
        ggml::hrx::resolve_kernel_definition(ggml::hrx::get_qwen_kernel_corpus(), "gfx1151", kernel_id);
    REQUIRE(resolved.found());
    return ggml::hrx::kernel_definition_name(*resolved.definition);
}

static std::vector<std::string> scheduled_kernel_sequence(ggml_cgraph * graph) {
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    if (!scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics)) {
        for (const std::string & error : scheduler.plan().status.errors()) {
            std::fprintf(stderr, "scheduler error: %s\n", error.c_str());
        }
        std::fprintf(stderr, "unsupported: %s\n", diagnostics.unsupported_message.c_str());
        for (const ggml::hrx::DispatchRegistrationAttempt & attempt : diagnostics.match.attempts) {
            std::fprintf(stderr, "  attempt %s matched=%d\n", attempt.name.c_str(), attempt.matched ? 1 : 0);
            if (!attempt.covered_nodes.empty()) {
                std::fprintf(stderr, "    covered:");
                for (size_t node : attempt.covered_nodes) {
                    std::fprintf(stderr, " %zu", node);
                }
                std::fprintf(stderr, "\n");
            }
            for (const std::string & error : attempt.errors) {
                std::fprintf(stderr, "    %s\n", error.c_str());
            }
        }
        std::abort();
    }
    REQUIRE(scheduler.plan().valid());

    std::vector<std::string> names;
    names.reserve(scheduler.plan().dispatches.size());
    for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
        names.push_back(kernel_name_for_id(dispatch.kernel.kernel_id));
    }
    return names;
}

// engine#3577: common.pad_tail_f32 takes a contiguous f32 PAD whose output is the source's bytes followed by zeros -
// one axis grown at its end, every axis above it 1, no left padding - and nothing else. Host only: the plan is built
// for gfx1151 without a device (the values are test-backend-ops' PAD_EXT cases).
static void run_pad_tail_schedule_checks() {
    // v_view: the source is V as build_qkv hands it over - a [head_dim, heads, tokens] view of the fused QKV output,
    // whose token stride is the fused row (3 * head_dim * heads); otherwise a packed tensor
    const auto plan_for = [](const std::array<int64_t, 4> & ne, int lp2, int rp0, int rp2, int rp3, bool v_view,
                             std::vector<std::string> & kernels) {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * ctx      = ggml_init(params);
        REQUIRE(ctx != nullptr);
        ggml_tensor * src = nullptr;
        if (v_view) {
            ggml_tensor * qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * ne[0] * ne[1], ne[2]);
            src = ggml_view_3d(ctx, qkv, ne[0], ne[1], ne[2], ne[0] * sizeof(float), qkv->nb[1],
                               2 * ne[0] * ne[1] * sizeof(float));
        } else {
            src = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, ne[0], ne[1], ne[2], ne[3]);
        }
        ggml_tensor * out = ggml_pad_ext(ctx, src, 0, rp0, 0, 0, lp2, rp2, 0, rp3);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        const bool scheduled = scheduler.schedule_graph(imported.graph, { "gfx1151" });
        kernels.clear();
        if (scheduled) {
            for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
                kernels.push_back(kernel_name_for_id(dispatch.kernel.kernel_id));
            }
        }
        ggml_free(ctx);
        return scheduled;
    };
    const auto one = [](const std::vector<std::string> & kernels, const char * name) {
        return kernels.size() == 1 && kernels.front() == name;
    };
    // a packed source also matches the add-on's general hip.pad_f32 (priority 100), which then serves it (engine#3120:
    // an add-on route is accepted by name); a strided source only this kernel takes
    const auto pad_route = [&one](const std::vector<std::string> & kernels) {
        return one(kernels, "loom_libs:ggml_pad_tail_f32") ||
               (kernels.size() == 1 && kernels.front().compare(0, 4, "hip:") == 0);
    };
    std::vector<std::string> kernels;
    // the encoder's V: a strided view, padded at the end of the token axis - the 12 PADs strict refused
    REQUIRE(plan_for({ 64, 12, 200, 1 }, 0, 0, 56, 0, true, kernels) && one(kernels, "loom_libs:ggml_pad_tail_f32"));
    // the encoder's K: packed (the RoPE output)
    REQUIRE(plan_for({ 64, 12, 200, 1 }, 0, 0, 56, 0, false, kernels) && pad_route(kernels));
    // the outermost axis, every axis below unchanged
    REQUIRE(plan_for({ 64, 12, 3, 5 }, 0, 0, 0, 2, false, kernels) && pad_route(kernels));
    // never this kernel: a left pad (zeros BEFORE the source), two padded axes, or an inner axis padded under an
    // outer axis above 1 - each interleaves zeros with the source
    REQUIRE(!plan_for({ 64, 12, 200, 1 }, 1, 0, 55, 0, true, kernels) || !one(kernels, "loom_libs:ggml_pad_tail_f32"));
    REQUIRE(!plan_for({ 64, 12, 200, 1 }, 0, 1, 56, 0, false, kernels) ||
            !one(kernels, "loom_libs:ggml_pad_tail_f32"));
    REQUIRE(!plan_for({ 64, 12, 200, 2 }, 0, 0, 56, 0, false, kernels) ||
            !one(kernels, "loom_libs:ggml_pad_tail_f32"));

    // PR #523 review: one program for every input length. The encoder's V pad at two token counts (and two mask
    // lengths) must compile identically - the token-dependent values are launch arguments of a Dynamic kernel.
    const auto pad_spec = [](int64_t tokens, int rp2) {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * ctx      = ggml_init(params);
        REQUIRE(ctx != nullptr);
        ggml_tensor * qkv   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3 * 64 * 12, tokens);
        ggml_tensor * v     = ggml_view_3d(ctx, qkv, 64, 12, tokens, 64 * sizeof(float), qkv->nb[1],
                                           2 * 64 * 12 * sizeof(float));
        ggml_tensor * out   = ggml_pad_ext(ctx, v, 0, 0, 0, 0, 0, rp2, 0, 0);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
        REQUIRE(scheduler.plan().dispatches.size() == 1);
        ggml::hrx::KernelSpecialization spec = scheduler.plan().dispatches.front().kernel;
        ggml_free(ctx);
        return spec;
    };
    const ggml::hrx::KernelSpecialization short_input = pad_spec(7, 25);
    const ggml::hrx::KernelSpecialization long_input  = pad_spec(200, 56);
    REQUIRE(kernel_name_for_id(short_input.kernel_id) == "loom_libs:ggml_pad_tail_f32");
    REQUIRE(short_input.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
    REQUIRE(short_input.compile_parameters == long_input.compile_parameters);
    REQUIRE(short_input.integer_parameters.at("source_ne2") == 7);
    REQUIRE(long_input.integer_parameters.at("source_ne2") == 200);
}

// engine#3491: Inkling's MoE SITU activation scales and sigmoids `gate` / `up`, views of the fused gate_up output
// (1152 of every 2304 columns). common.scale_strided_f32 / common.unary_strided_f32 densify the view and run the packed
// kernel; a packed input keeps the packed matcher. Host only: the plan is built for gfx1151 without a device.
static void run_strided_elementwise_schedule_checks() {
    const auto plan_for = [](bool view, bool sigmoid, std::vector<std::string> & kernels) {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * ctx      = ggml_init(params);
        REQUIRE(ctx != nullptr);
        ggml_tensor * x = nullptr;
        if (view) {
            ggml_tensor * gate_up = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2304, 8);
            x = ggml_view_2d(ctx, gate_up, 1152, 8, gate_up->nb[1], 0);
        } else {
            x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1152, 8);
        }
        ggml_tensor * out   = sigmoid ? ggml_sigmoid(ctx, x) : ggml_scale(ctx, x, 0.04f);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        const bool scheduled = scheduler.schedule_graph(imported.graph, { "gfx1151" });
        kernels.clear();
        if (scheduled) {
            for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
                kernels.push_back(kernel_name_for_id(dispatch.kernel.kernel_id));
            }
        }
        ggml_free(ctx);
        return scheduled;
    };
    const auto ends_with = [](const std::vector<std::string> & kernels, const char * last) {
        return !kernels.empty() && kernels.back() == last;
    };
    std::vector<std::string> kernels;
    // the view: a densify copy, then the packed kernel
    REQUIRE(plan_for(true, false, kernels) && kernels.size() == 2 &&
            ends_with(kernels, "loom_libs:ggml_scale_bias_f32"));
    REQUIRE(plan_for(true, true, kernels) && kernels.size() == 2 && ends_with(kernels, "loom_libs:ggml_unary_f32"));
    // packed: one dispatch, as before (no densify)
    REQUIRE(plan_for(false, false, kernels) && kernels.size() == 1);
    REQUIRE(plan_for(false, true, kernels) && kernels.size() == 1 && ends_with(kernels, "loom_libs:ggml_unary_f32"));
}

// engine#3491: common.softmax_rows_f32 takes a SOFT_MAX with a positive scale and no mask (Inkling's loop controller
// softmaxes 2..5 logits at scale 1/48); a non-positive scale, a mask or ALiBi stay off it. Host only: the plan is built
// for gfx1151 without a device.
static void run_softmax_rows_scale_schedule_checks() {
    const auto plan_for = [](int64_t cols, int64_t rows, float scale, bool mask, std::vector<std::string> & kernels) {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * ctx      = ggml_init(params);
        REQUIRE(ctx != nullptr);
        ggml_tensor * logits = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, cols, rows, 369);
        ggml_tensor * m      = mask ? ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cols, rows) : nullptr;
        ggml_tensor * out    = ggml_soft_max_ext(ctx, logits, m, scale, 0.0f);
        ggml_cgraph * graph  = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        const bool scheduled = scheduler.schedule_graph(imported.graph, { "gfx1151" });
        kernels.clear();
        if (scheduled) {
            for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
                kernels.push_back(kernel_name_for_id(dispatch.kernel.kernel_id));
            }
        }
        ggml_free(ctx);
        return scheduled;
    };
    const auto rows_kernel = [](const std::vector<std::string> & kernels) {
        return kernels.size() == 1 && kernels.front() == "loom_libs:ggml_softmax_rows_f32";
    };
    std::vector<std::string> kernels;
    for (int64_t cols : { 2, 3, 4, 5 }) {
        REQUIRE(plan_for(cols, 1, 1.0f / 48.0f, false, kernels) && rows_kernel(kernels));
        REQUIRE(plan_for(cols, 4, 1.0f / 48.0f, false, kernels) && rows_kernel(kernels));
    }
    REQUIRE(plan_for(16, 3, 1.0f, false, kernels) && rows_kernel(kernels));   // the unscaled form, as before
    REQUIRE(!plan_for(3, 1, -0.5f, false, kernels) || !rows_kernel(kernels));  // negative: the max pass would be wrong
    REQUIRE(!plan_for(3, 1, 1.0f / 48.0f, true, kernels) || !rows_kernel(kernels));   // a mask is not this kernel
}

// engine#3554: OpenELM's per-head q norm reads a view of the fused QKV row, f32[64, 16, tokens] whose token stride is
// the whole fused row (16 + 4 + 4 heads). common.rmsnorm_strided_f32 densifies it and runs the packed rmsnorm; a
// layout the kernel reads directly keeps common.rmsnorm_f32. Host only: the plan is built for gfx1151 without a device.
static void run_rmsnorm_strided_schedule_checks() {
    const auto plan_for = [](int view, std::vector<std::string> & kernels) {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * ctx      = ggml_init(params);
        REQUIRE(ctx != nullptr);
        ggml_tensor * x = nullptr;
        if (view == 1) {        // OpenELM: [head_dim, q heads, tokens] out of the fused [head_dim * 24, tokens]
            ggml_tensor * qkv = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 64 * 24, 2);
            x = ggml_view_3d(ctx, qkv, 64, 16, 2, 64 * sizeof(float), qkv->nb[1], 0);
        } else if (view == 2) { // the head and token strides line up: one stride, read in place
            ggml_tensor * rows = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 80, 32);
            x = ggml_view_3d(ctx, rows, 64, 16, 2, rows->nb[1], rows->nb[1] * 16, 0);
        } else {
            x = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 16, 2);
        }
        ggml_tensor * out   = ggml_rms_norm(ctx, x, 1e-6f);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(graph, out);
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        const bool scheduled = scheduler.schedule_graph(imported.graph, { "gfx1151" });
        kernels.clear();
        if (scheduled) {
            for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
                kernels.push_back(kernel_name_for_id(dispatch.kernel.kernel_id));
            }
        }
        ggml_free(ctx);
        return scheduled;
    };
    std::vector<std::string> kernels;
    // the fused-QKV view: the strided-source copy, then the packed rmsnorm
    REQUIRE(plan_for(1, kernels) && kernels.size() == 2 && kernels[0] == "loom_libs:ggml_copy_strided_source_f32" &&
            kernels[1] == "loom_libs:ggml_rmsnorm_f32");
    // one row stride and packed: the rmsnorm alone, as before (no copy)
    REQUIRE(plan_for(2, kernels) && kernels.size() == 1 && kernels[0] == "loom_libs:ggml_rmsnorm_f32");
    REQUIRE(plan_for(0, kernels) && kernels.size() == 1 && kernels[0] == "loom_libs:ggml_rmsnorm_f32");
}

// Each weight is bound at least once, and every binding uses `layout`.
static void require_weight_binding_layout(ggml_cgraph * graph, const std::vector<ggml_tensor *> & weights,
                                          const char * layout) {
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    for (ggml_tensor * weight : weights) {
        const ggml::hrx::Value * value = imported.graph.values().find_tensor(weight);
        REQUIRE(value != nullptr);
        size_t binding_count = 0;
        for (const auto & dispatch : scheduler.plan().dispatches) {
            for (const auto & binding : dispatch.bindings) {
                if (binding.value == value->id) {
                    REQUIRE_EQ(binding.layout, layout);
                    ++binding_count;
                }
            }
        }
        REQUIRE(binding_count > 0);
    }
}

static void require_native_weight_bindings(ggml_cgraph * graph, const std::vector<ggml_tensor *> & weights) {
    for (ggml_tensor * weight : weights) {
        REQUIRE(!ggml_backend_hrx_weight_has_repackable_source(weight));
    }
    require_weight_binding_layout(graph, weights, ggml::hrx::kNativeWeightLayout);
}

static void require_packed_weight_bindings(ggml_cgraph * graph, const std::vector<ggml_tensor *> & weights) {
    for (ggml_tensor * weight : weights) {
        REQUIRE(ggml_backend_hrx_weight_has_repackable_source(weight));
    }
    require_weight_binding_layout(graph, weights, ggml::hrx::kQ4KPackedK256Row64Layout);
}

// engine#3120: imported weight on a route that reads it as stored (HIP add-on, engine#444 kquant family).
static void require_stored_weight_bindings(ggml_cgraph * graph, const std::vector<ggml_tensor *> & weights) {
    for (ggml_tensor * weight : weights) {
        REQUIRE(ggml_backend_hrx_weight_has_repackable_source(weight));
    }
    require_weight_binding_layout(graph, weights, ggml::hrx::kNativeWeightLayout);
}

// engine#3389: a graph's packed request is decided by the dispatch builder from the weight's type and buffer usage,
// before any device buffer exists (dispatch-mul-mat.cpp build_mul_mat_dispatch; eligibility is
// GGML_BACKEND_BUFFER_USAGE_WEIGHTS, backend-buffer-binding.cpp:150). So the host tier can ask the scheduler the same
// question the device rows answer with a plain CPU buffer carrying that flag - the plan-level answer needs no device.
struct HostWeightLayoutFixture {
    ggml_context *        ctx     = nullptr;
    ggml_backend_buffer_t weights = nullptr;
    ggml_tensor *         weight  = nullptr;
};

static HostWeightLayoutFixture make_host_weight_layout_fixture(ggml_type weight_type, int64_t input_size = 256,
                                                              int64_t output_size = 64) {
    HostWeightLayoutFixture fixture;
    ggml_init_params        params = {};
    params.mem_size                = 1024 * 1024;
    params.no_alloc                = true;
    fixture.ctx                    = ggml_init(params);
    REQUIRE(fixture.ctx != nullptr);
    fixture.weight = ggml_new_tensor_2d(fixture.ctx, weight_type, input_size, output_size);
    REQUIRE(fixture.weight != nullptr);
    fixture.weights = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), ggml_nbytes(fixture.weight));
    REQUIRE(fixture.weights != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(fixture.weights, fixture.weight, ggml_backend_buffer_get_base(fixture.weights)) ==
            GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(fixture.weights, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return fixture;
}

static void free_host_weight_layout_fixture(HostWeightLayoutFixture & fixture) {
    ggml_backend_buffer_free(fixture.weights);
    ggml_free(fixture.ctx);
    fixture = {};
}

// engine#3389: a one-token Q6_K decode is the one graph shape today that asks for the packed weight rows on both
// routes (the add-on's kquant_tokens declines one token for K-quants). Its graph must keep making that request; when
// the route moved to the stored layout (engine#3120) nothing in the suite could see it.
static void run_host_weight_packed_decode_layout_case() {
    HostWeightLayoutFixture fixture = make_host_weight_layout_fixture(GGML_TYPE_Q6_K);
    ggml_tensor *           input   = ggml_new_tensor_2d(fixture.ctx, GGML_TYPE_F32, 256, 1);
    ggml_tensor *           output  = ggml_mul_mat(fixture.ctx, fixture.weight, input);
    ggml_cgraph *           graph   = ggml_new_graph(fixture.ctx);
    REQUIRE(input != nullptr && output != nullptr && graph != nullptr);
    ggml_build_forward_expand(graph, output);
    require_weight_binding_layout(graph, { fixture.weight }, ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout);
    free_host_weight_layout_fixture(fixture);
}

// engine#3389 with engine#1316/#192: a program holds one resident layout per weight, so a graph that gathers a weight
// natively and contracts it keeps the stored layout for both readers - the packed copy is a second program's. That is
// the stored-layout half of the coverage the four rows were written for, and it needs no device to check.
static void run_host_weight_mixed_layout_declined_case(ggml_type weight_type) {
    HostWeightLayoutFixture fixture = make_host_weight_layout_fixture(weight_type);
    ggml_tensor *           ids     = ggml_new_tensor_1d(fixture.ctx, GGML_TYPE_I32, 1);
    ggml_tensor *           rows    = ggml_get_rows(fixture.ctx, fixture.weight, ids);
    ggml_tensor *           output  = ggml_mul_mat(fixture.ctx, fixture.weight, rows);
    ggml_cgraph *           graph   = ggml_new_graph(fixture.ctx);
    REQUIRE(ids != nullptr && rows != nullptr && output != nullptr && graph != nullptr);
    ggml_build_forward_expand(graph, output);
    require_weight_binding_layout(graph, { fixture.weight }, ggml::hrx::kNativeWeightLayout);
    free_host_weight_layout_fixture(fixture);
}

static ggml::hrx::KernelSpecialization scheduled_kernel_specialization(ggml_cgraph * graph,
                                                                        const char *  kernel_name) {
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    REQUIRE(scheduler.plan().valid());
    for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
        if (kernel_name_for_id(dispatch.kernel.kernel_id) == kernel_name) {
            return dispatch.kernel;
        }
    }
    REQUIRE(false);
    return {};
}

static size_t producer_index_for_tensor(const ggml::hrx::Graph & graph, const ggml_tensor * tensor) {
    const ggml::hrx::Value * value = graph.values().find_tensor(tensor);
    REQUIRE(value != nullptr);
    const ggml::hrx::GraphNode * producer = graph.index().producer(value->id);
    REQUIRE(producer != nullptr);
    size_t index = 0;
    REQUIRE(graph.index().node_index(producer, index));
    return index;
}

static ggml::hrx::ValueId next_plan_value(const ggml::hrx::Graph & graph, const ggml::hrx::CommandPlan & plan) {
    return ggml::hrx::ValueId(
        static_cast<int32_t>(graph.values().size() + plan.transients.size() + plan.completion_counter_requests.size()));
}

static void append_match_to_plan(ggml::hrx::CommandPlan &   plan,
                                 ggml::hrx::DispatchMatch & match,
                                 std::vector<bool> &        covered_nodes) {
    for (ggml::hrx::Dispatch & dispatch : match.initialization_dispatches) {
        plan.initialization_dispatches.push_back(std::move(dispatch));
    }
    for (ggml::hrx::Dispatch & dispatch : match.dispatches) {
        plan.dispatches.push_back(std::move(dispatch));
    }
    for (ggml::hrx::CommandPlanTransient & transient : match.transients) {
        plan.transients.push_back(std::move(transient));
    }
    for (ggml::hrx::CommandPlanConstantInitialization & initialization : match.constant_initializations) {
        plan.constant_initializations.push_back(std::move(initialization));
    }
    for (ggml::hrx::CommandPlanCompletionCounterRequest & request : match.completion_counter_requests) {
        plan.completion_counter_requests.push_back(std::move(request));
    }
    REQUIRE(plan.metadata.append(std::move(match.metadata), plan.status));
    plan.status.append(match.status);
    for (size_t covered_node : match.covered_nodes) {
        REQUIRE(covered_node < covered_nodes.size());
        REQUIRE(!covered_nodes[covered_node]);
        covered_nodes[covered_node] = true;
    }
}

static void match_dispatch_at_index(const ggml::hrx::Graph &            graph,
                                    const ggml::hrx::DispatchRegistry & registry,
                                    ggml::hrx::CommandPlan &            plan,
                                    std::vector<bool> &                 covered_nodes,
                                    size_t                              root_index,
                                    ggml::hrx::DispatchMatch &          match) {
    REQUIRE(root_index < graph.nodes().size());
    const ggml::hrx::DispatchMatchContext context = {
        graph, &graph.nodes()[root_index], root_index, covered_nodes, plan, next_plan_value(graph, plan), &registry,
    };
    ggml::hrx::DispatchMatchDiagnostics diagnostics;
    if (!registry.match(context, match, &diagnostics)) {
        std::fprintf(stderr, "manual matcher failed for node %zu %s\n", root_index,
                     ggml_op_name(graph.nodes()[root_index].op));
        const ggml::hrx::GraphNode & node = graph.nodes()[root_index];
        for (size_t input_index = 0; input_index < node.inputs.size(); ++input_index) {
            const ggml::hrx::Value * input = graph.values().find(node.inputs[input_index]);
            if (input != nullptr) {
                std::fprintf(stderr,
                             "  input %zu value=%d type=%d ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64
                             "] nb=[%zu,%zu,%zu,%zu]\n",
                             input_index, input->id.value, static_cast<int>(input->type), input->ne[0], input->ne[1],
                             input->ne[2], input->ne[3], input->nb[0], input->nb[1], input->nb[2], input->nb[3]);
            }
        }
        const ggml::hrx::Value * output = graph.values().find(node.output);
        if (output != nullptr) {
            std::fprintf(stderr,
                         "  output value=%d type=%d ne=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64
                         "] nb=[%zu,%zu,%zu,%zu]\n",
                         output->id.value, static_cast<int>(output->type), output->ne[0], output->ne[1], output->ne[2],
                         output->ne[3], output->nb[0], output->nb[1], output->nb[2], output->nb[3]);
        }
        for (const ggml::hrx::CommandPlanAlternateValue & alternate : plan.metadata.alternate_values()) {
            std::fprintf(stderr, "  alternate graph=%d value=%d type=%d bytes=%zu name=%s\n",
                         alternate.graph_value.value, alternate.alternate_value.value, static_cast<int>(alternate.type),
                         alternate.byte_count, alternate.name.c_str());
        }
        for (const ggml::hrx::DispatchRegistrationAttempt & attempt : diagnostics.attempts) {
            std::fprintf(stderr, "  attempt %s matched=%d\n", attempt.name.c_str(), attempt.matched ? 1 : 0);
            for (const std::string & error : attempt.errors) {
                std::fprintf(stderr, "    %s\n", error.c_str());
            }
        }
        std::abort();
    }
    append_match_to_plan(plan, match, covered_nodes);
    REQUIRE(plan.valid());
}

// engine#2774: every expectation below names a kernel some GGML_HRX_KERNEL_REF registers, which
// ggml/src/ggml-hrx/tools/check_stale_expectations.py checks from the source. A miss aborts and prints what ran.
static void require_kernel_subsequence(const std::vector<std::string> & sequence,
                                       const std::vector<std::string> & expected) {
    size_t sequence_index = 0;
    for (const std::string & name : expected) {
        while (sequence_index < sequence.size() && sequence[sequence_index] != name) {
            ++sequence_index;
        }
        if (sequence_index >= sequence.size()) {
            std::fprintf(stderr, "missing expected kernel: %s\nscheduled kernels:\n", name.c_str());
            for (const std::string & scheduled : sequence) {
                std::fprintf(stderr, "  %s\n", scheduled.c_str());
            }
            std::abort();
        }
        ++sequence_index;
    }
}

static bool sequence_has_kernel(const std::vector<std::string> & sequence, const char * name) {
    return std::find(sequence.begin(), sequence.end(), name) != sequence.end();
}

// engine#3120: the private HIP add-on is the shipped configuration, and for the shapes below it is what dispatch
// schedules -- so a row that names the Loom kernel it was written around aborts on the name and never reaches its CPU
// reference. Every one of the 14 rows resolved to a named registration in the 2026-11-21 add-on build (`bc3051d`):
//
//   kquant_tokens_q8     hip:k_61d118a92b4c = HRX_ID_kqt_swiglu_q4k_q4k          q4_k/q4_k swiglu, 2..5 tokens
//   dense_decode_kquant  hip:k_3eef74efaf0a = HRX_ID_dense_q4k_swiglu_q8_decode   q4_k swiglu, 1 token, input 4096
//   hrx_dense_prefill    hip:k_a074247a0b6a = HRX_ID_hrx_dp_f32_to_f16            iq4_xs prefill, 256/512 tokens
//                        hip:k_f7cc5eb2ed87 = HRX_ID_hrx_dp_mm_iq4_xs_m64_w4_f2
//   gemv_wide_decode     hip:k_d3eccfeebe3f = HRX_ID_gemv_wide_q4k_r2w8u2        q/k/v for the fused postprocess
//   fa_prompt_f16        hip:k_c8f927eca76a = HRX_ID_fa_prompt_f16_d128           flash-attention prefill
//
// The objects are content-addressed, so the row accepts any `hip:` kernel instead of pinning a hash -- a pinned one rots
// on the next kernel edit, which is engine#456/#2774's rule for the same reason. Two things keep that from being a
// wildcard: the acceptance is opt-in per ROW (`addon_route` is passed where the row is built), not keyed on the expected
// name -- these names are shared, `ggml_flash_attention_f32_f16_wmma` is expected by 7 rows here and
// `..._swiglu_q4_q8_1_x4_lowtoken_dot` by rows the add-on and the Loom kquant family serve differently -- and the row
// still compares against its CPU reference afterwards, so a wrong add-on kernel fails on the VALUE. The name arm was
// chaining a correct comparison behind an expectation no add-on build can satisfy.
//
// `loom_route` covers the one shape here that is NOT an add-on case: with the Loom tree the kquant swiglu family
// (engine#444, added to test-hrx-ops.cpp's matcher table and never to this file) serves it.
//
// engine#3120 (pi-i679): the decision below is a pure function, because three states were being printed as one. An opt-in
// is not free -- it *drops* the expectation the row names, so a green run must say which expectation is no longer
// asserted, and it must say so with a word that cannot be mistaken for "served". The outcome is also where a stale opt-in
// can be caught without a device: if the Loom kernel the row expects is scheduled anyway, the opt-in has stopped being
// needed and from then on can only hide a real mis-selection. `route_outcome` is the used table AND the asserted one (host
// case `route_outcome`, no device), which is the shape engine#3116/pi-os3 arrived at for the same reason: a printer nobody
// asserts on is how "accepted" and "accepted for the wrong reason" became the same word.
enum class RouteKind {
    FallThrough,        // not an add-on or Loom-route row: assert the expectation normally
    AddOnServed,        // opted in, a hip: object took the node -- the expectation is NOT asserted
    LoomRouteServed,    // opted in, the named alternative Loom kernel ran
};

struct RouteOutcome {
    RouteKind   kind                       = RouteKind::FallThrough;
    std::string served_by;                                    // the scheduled hip: kernel, or the loom route name
    bool        expectation_also_scheduled = false;            // the stale-opt-in signal, only meaningful for AddOnServed
};

static RouteOutcome route_outcome(const std::vector<std::string> & sequence,
                                 const std::vector<std::string> & expected,
                                 const char *                     addon_route,
                                 const char *                     loom_route) {
    RouteOutcome outcome;
    if (addon_route != nullptr && !expected.empty()) {
        outcome.expectation_also_scheduled = sequence_has_kernel(sequence, expected.front().c_str());
        for (const std::string & scheduled : sequence) {
            if (scheduled.compare(0, 4, "hip:") == 0) {
                outcome.kind      = RouteKind::AddOnServed;
                outcome.served_by = scheduled;
                return outcome;
            }
        }
    }
    if (loom_route != nullptr && sequence_has_kernel(sequence, loom_route)) {
        outcome.kind      = RouteKind::LoomRouteServed;
        outcome.served_by = loom_route;
    }
    return outcome;
}

static void require_kernel_subsequence_route(const std::vector<std::string> & sequence,
                                             const std::vector<std::string> & expected,
                                             const char *                     addon_route,
                                             const char *                     loom_route = nullptr) {
    const RouteOutcome outcome = route_outcome(sequence, expected, addon_route, loom_route);
    if (outcome.kind == RouteKind::AddOnServed) {
        std::fprintf(stderr,
                     "engine#3120: %s is NOT asserted on this route -- a hip: kernel is scheduled (%s, %s), so the row "
                     "compares its value against the CPU reference instead\n",
                     expected.front().c_str(), addon_route, outcome.served_by.c_str());
        if (outcome.expectation_also_scheduled) {
            std::fprintf(stderr,
                         "engine#3120: ... and %s ran anyway, so the addon_route opt-in (%s) is no longer needed -- remove "
                         "it, or it will hide a future mis-selection\n",
                         expected.front().c_str(), addon_route);
        }
        return;
    }
    if (outcome.kind == RouteKind::LoomRouteServed) {
        std::fprintf(stderr, "engine#3120: %s is served by %s (engine#444 family) -- comparing the value\n",
                     expected.front().c_str(), loom_route);
        return;
    }
    if (addon_route != nullptr && !expected.empty()) {
        std::fprintf(stderr, "engine#3120: no hip: kernel scheduled for %s (%s) -- reading the named expectation\n",
                     expected.front().c_str(), addon_route);
    }
    require_kernel_subsequence(sequence, expected);
}

// engine#3120: the arm for the decision above. Host case (no device): every branch of route_outcome, including the one the
// green run prints and the one that says an opt-in has gone stale.
static void run_route_outcome_checks() {
    const std::vector<std::string> expected = { "loom_libs:ggml_flash_attention_f32_f16_wmma" };

    {   // a hip: object took the node: accepted, and the expectation is explicitly not asserted
        const RouteOutcome outcome = route_outcome({ "hip:k_c8f927eca76a" }, expected, "fa_prompt_f16", nullptr);
        REQUIRE(outcome.kind == RouteKind::AddOnServed);
        REQUIRE(outcome.served_by == "hip:k_c8f927eca76a");
        REQUIRE(!outcome.expectation_also_scheduled);
    }
    {   // ... and when the expected Loom kernel also ran, the opt-in is stale -- the signal must be set
        const RouteOutcome outcome = route_outcome({ "loom_libs:ggml_flash_attention_f32_f16_wmma", "hip:k_c8f927eca76a" },
                                                   expected, "fa_prompt_f16", nullptr);
        REQUIRE(outcome.kind == RouteKind::AddOnServed);
        REQUIRE(outcome.expectation_also_scheduled);
    }
    {   // opted in, but the Loom kernel is the only thing scheduled: NOT an add-on case, so it must fall through and abort
        const RouteOutcome outcome = route_outcome({ "loom_libs:ggml_attention_rows_f32_f16" }, expected, "fa_prompt_f16", nullptr);
        REQUIRE(outcome.kind == RouteKind::FallThrough);
        REQUIRE(!outcome.served_by.empty() == false);
    }
    {   // the Loom-route family (engine#444): accepted by name, not by any hip: object
        const RouteOutcome outcome = route_outcome({ "loom_libs:ggml_kquant_swiglu_decode_f32" }, expected, nullptr,
                                                   "loom_libs:ggml_kquant_swiglu_decode_f32");
        REQUIRE(outcome.kind == RouteKind::LoomRouteServed);
        REQUIRE(outcome.served_by == "loom_libs:ggml_kquant_swiglu_decode_f32");
    }
    {   // no opt-in at all: unchanged behaviour
        const RouteOutcome outcome = route_outcome({ "loom_libs:ggml_flash_attention_f32_f16_wmma" }, expected, nullptr, nullptr);
        REQUIRE(outcome.kind == RouteKind::FallThrough);
        REQUIRE(!outcome.expectation_also_scheduled);
    }
    {   // engine#3120: the two layout assertions the swiglu rows CHOOSE BETWEEN must not be the same string, or the choice
        // is empty. #475 branches on the route to require `kNativeWeightLayout` on the add-on path and
        // `kQ4KPackedK256Row64Layout` on the Loom path; if those constants ever collapsed into one value, both branches
        // would assert the same thing and agree no matter which route ran -- the arm would be green and the property it
        // exists for gone. They are `"ggml-native"` and `"q4k-packed-k256-row64"` (dispatch/dispatch.h:15-16) today.
        REQUIRE(std::string(ggml::hrx::kNativeWeightLayout) != std::string(ggml::hrx::kQ4KPackedK256Row64Layout));
    }
}

static void run_alternate_value_alias_lookup_checks() {
    constexpr int64_t element_count   = 2048;
    const size_t      full_bytes      = ggml_row_size(GGML_TYPE_F32, element_count);
    const size_t      f16_bytes       = ggml_row_size(GGML_TYPE_F16, element_count);
    const size_t      q8_bytes        = ggml_row_size(GGML_TYPE_Q8_1, element_count);
    const size_t      symmetric_bytes = 1536;

    ggml::hrx::Graph       graph;
    ggml::hrx::Status      status;
    ggml::hrx::CommandPlan plan;

    const ggml::hrx::ValueId        root(0);
    const ggml::hrx::ValueId        full_alias(1);
    const ggml::hrx::ValueId        partial_alias(2);
    const ggml::hrx::ValueId        reordered_alias(3);
    const ggml::hrx::ValueId        unrelated_same_storage(4);
    const ggml::hrx::ValueId        different_shape_alias(5);
    const ggml::hrx::ValueId        incompatible_q8_shape_alias(6);
    const ggml::hrx::ValueId        f16_alternate(99);
    const ggml::hrx::ValueId        q8_alternate(100);
    const ggml::hrx::ValueStorageId storage(0);

    status = graph.values().add_snapshot_storage({ storage, root, full_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(root, storage, root, ggml::hrx::ValueId(), 0, full_bytes, GGML_TYPE_F32, element_count));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(full_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(partial_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count / 2));
    REQUIRE(status.success());
    ggml::hrx::Value reordered =
        make_test_value(reordered_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count);
    reordered.contiguous = false;
    status               = graph.values().add_snapshot_value(std::move(reordered));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_test_value(unrelated_same_storage, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count));
    REQUIRE(status.success());
    ggml::hrx::Value different_shape =
        make_test_value(different_shape_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count);
    different_shape.ne = { element_count / 2, 2, 1, 1 };
    different_shape.nb = { sizeof(float), static_cast<size_t>(element_count / 2) * sizeof(float), full_bytes,
                           full_bytes };
    status             = graph.values().add_snapshot_value(std::move(different_shape));
    REQUIRE(status.success());
    ggml::hrx::Value incompatible_q8_shape =
        make_test_value(incompatible_q8_shape_alias, storage, root, root, 0, full_bytes, GGML_TYPE_F32, element_count);
    incompatible_q8_shape.ne = { 64, element_count / 64, 1, 1 };
    incompatible_q8_shape.nb = { sizeof(float), 64 * sizeof(float), full_bytes, full_bytes };
    status = graph.values().add_snapshot_value(std::move(incompatible_q8_shape));
    REQUIRE(status.success());

    graph.add_node(GGML_OP_RESHAPE, full_alias, { root });
    graph.add_node(GGML_OP_VIEW, partial_alias, { root });
    graph.add_node(GGML_OP_TRANSPOSE, reordered_alias, { root });
    graph.add_node(GGML_OP_CPY, unrelated_same_storage, { root });
    graph.add_node(GGML_OP_RESHAPE, different_shape_alias, { root });
    graph.add_node(GGML_OP_RESHAPE, incompatible_q8_shape_alias, { root });
    status = graph.build_index();
    REQUIRE(status.success());

    REQUIRE(plan.metadata.append_alternate_value({ root, q8_alternate, GGML_TYPE_Q8_1, q8_bytes, "q8" }, status));
    REQUIRE(plan.metadata.append_alternate_value({ root, f16_alternate, GGML_TYPE_F16, f16_bytes, "f16" }, status));
    REQUIRE(plan.metadata.append_alternate_value(
        { root, ggml::hrx::ValueId(104), GGML_TYPE_COUNT, symmetric_bytes, "symmetric-i4" }, status));

    const ggml::hrx::CommandPlanAlternateValue * exact =
        ggml::hrx::find_alternate_value(graph, plan, root, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(exact != nullptr);
    REQUIRE(exact->alternate_value == q8_alternate);

    const ggml::hrx::CommandPlanAlternateValue * through_full_alias =
        ggml::hrx::find_alternate_value(graph, plan, full_alias, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(through_full_alias != nullptr);
    REQUIRE(through_full_alias->alternate_value == q8_alternate);

    const ggml::hrx::CommandPlanAlternateValue * through_partial_alias =
        ggml::hrx::find_alternate_value(graph, plan, partial_alias, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(through_partial_alias == nullptr);

    const ggml::hrx::CommandPlanAlternateValue * through_reordered_alias =
        ggml::hrx::find_alternate_value(graph, plan, reordered_alias, GGML_TYPE_Q8_1, q8_bytes);
    REQUIRE(through_reordered_alias == nullptr);

    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, unrelated_same_storage, GGML_TYPE_Q8_1, q8_bytes) == nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, different_shape_alias, GGML_TYPE_Q8_1, q8_bytes) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, incompatible_q8_shape_alias, GGML_TYPE_Q8_1, q8_bytes) ==
            nullptr);

    const ggml::hrx::CommandPlanAlternateValue * f16_exact =
        ggml::hrx::find_alternate_value(graph, plan, root, GGML_TYPE_F16, f16_bytes);
    REQUIRE(f16_exact != nullptr);
    REQUIRE(f16_exact->alternate_value == f16_alternate);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, different_shape_alias, GGML_TYPE_F16, f16_bytes) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, full_alias, GGML_TYPE_COUNT, symmetric_bytes) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, plan, different_shape_alias, GGML_TYPE_COUNT, symmetric_bytes) ==
            nullptr);

    ggml::hrx::Status conflict_status;
    REQUIRE(!plan.metadata.append_alternate_value(
        { root, ggml::hrx::ValueId(101), GGML_TYPE_Q8_1, q8_bytes, "q8-conflict" }, conflict_status));

    ggml::hrx::Status        generated_status;
    const ggml::hrx::ValueId k16_value(102);
    REQUIRE(plan.metadata.append_generated_resource(
        { root, ggml::hrx::GeneratedResourceRole::F16K16Major, k16_value, f16_bytes, {} }, generated_status));
    const ggml::hrx::CommandPlanGeneratedResource * generated_through_alias = ggml::hrx::find_generated_resource(
        graph, plan, full_alias, ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes);
    REQUIRE(generated_through_alias != nullptr);
    REQUIRE(generated_through_alias->generated_value == k16_value);
    REQUIRE(ggml::hrx::find_generated_resource(graph, plan, partial_alias,
                                               ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes) == nullptr);
    REQUIRE(ggml::hrx::find_generated_resource(graph, plan, reordered_alias,
                                               ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes) == nullptr);
    REQUIRE(ggml::hrx::find_generated_resource(graph, plan, different_shape_alias,
                                               ggml::hrx::GeneratedResourceRole::F16K16Major, f16_bytes) == nullptr);
}

static bool publication_accepts_add(const ggml::hrx::DispatchMatchContext &,
                                    const ggml::hrx::GraphNode & consumer,
                                    const ggml::hrx::Value &     input) {
    return consumer.op == GGML_OP_ADD &&
           std::find(consumer.inputs.begin(), consumer.inputs.end(), input.id) != consumer.inputs.end();
}

static bool publication_accepts_mul(const ggml::hrx::DispatchMatchContext &,
                                    const ggml::hrx::GraphNode & consumer,
                                    const ggml::hrx::Value &     input) {
    return consumer.op == GGML_OP_MUL &&
           std::find(consumer.inputs.begin(), consumer.inputs.end(), input.id) != consumer.inputs.end();
}

static bool publication_accepts_mul_output_13(const ggml::hrx::DispatchMatchContext & context,
                                              const ggml::hrx::GraphNode &            consumer,
                                              const ggml::hrx::Value &                input) {
    return consumer.output == ggml::hrx::ValueId(13) && publication_accepts_mul(context, consumer, input);
}

static bool publication_accepts_mul_output_15(const ggml::hrx::DispatchMatchContext & context,
                                              const ggml::hrx::GraphNode &            consumer,
                                              const ggml::hrx::Value &                input) {
    return consumer.output == ggml::hrx::ValueId(15) && publication_accepts_mul(context, consumer, input);
}

// a lambda's default argument cannot name a local, so the element count it defaults to lives at file scope
static constexpr int64_t kActPubElements = 2048 * 2;

static void run_activation_publication_contract_checks() {
    constexpr int64_t row_size  = 2048;
    constexpr int64_t row_count = 2;
    constexpr int64_t elements  = row_size * row_count;
    const size_t      f32_bytes = ggml_row_size(GGML_TYPE_F32, elements);

    auto make_activation = [&](ggml::hrx::ValueId id, ggml::hrx::ValueStorageId storage, ggml::hrx::ValueId root,
                               ggml::hrx::ValueId alias, int64_t element_count = kActPubElements) {
        ggml::hrx::Value value = make_test_value(id, storage, root, alias, 0, f32_bytes, GGML_TYPE_F32, element_count);
        if (element_count == elements) {
            value.ne = { row_size, row_count, 1, 1 };
            value.nb = { sizeof(float), static_cast<size_t>(row_size) * sizeof(float), f32_bytes, f32_bytes };
        }
        return value;
    };

    ggml::hrx::Graph         graph;
    ggml::hrx::Status        status;
    const ggml::hrx::ValueId root(0);
    const ggml::hrx::ValueId reshaped(1);
    const ggml::hrx::ValueId partial(2);
    const ggml::hrx::ValueId transposed(3);
    const ggml::hrx::ValueId different_shape(8);
    const ggml::hrx::ValueId incompatible_q8_shape(10);
    const ggml::hrx::ValueId shape_back(12);
    const ggml::hrx::ValueId mismatched_alias_source(14);
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(0), root, f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_activation(root, ggml::hrx::ValueStorageId(0), root, ggml::hrx::ValueId()));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(reshaped, ggml::hrx::ValueStorageId(0), root, root));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_activation(partial, ggml::hrx::ValueStorageId(0), root, root, elements / 2));
    REQUIRE(status.success());
    ggml::hrx::Value reordered = make_activation(transposed, ggml::hrx::ValueStorageId(0), root, root);
    reordered.contiguous       = false;
    status                     = graph.values().add_snapshot_value(std::move(reordered));
    REQUIRE(status.success());

    for (int32_t value = 4; value < 8; ++value) {
        const ggml::hrx::ValueStorageId storage(value - 3);
        const ggml::hrx::ValueId        id(value);
        status = graph.values().add_snapshot_storage({ storage, id, f32_bytes });
        REQUIRE(status.success());
        status = graph.values().add_snapshot_value(make_activation(id, storage, id, ggml::hrx::ValueId()));
        REQUIRE(status.success());
    }
    ggml::hrx::Value different = make_activation(different_shape, ggml::hrx::ValueStorageId(0), root, root);
    different.ne               = { row_size / 2, row_count * 2, 1, 1 };
    different.nb = { sizeof(float), static_cast<size_t>(row_size / 2) * sizeof(float), f32_bytes, f32_bytes };
    status       = graph.values().add_snapshot_value(std::move(different));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(5), ggml::hrx::ValueId(9), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(9), ggml::hrx::ValueStorageId(5),
                                                               ggml::hrx::ValueId(9), ggml::hrx::ValueId()));
    REQUIRE(status.success());
    ggml::hrx::Value incompatible = make_activation(incompatible_q8_shape, ggml::hrx::ValueStorageId(0), root, root);
    incompatible.ne               = { 64, elements / 64, 1, 1 };
    incompatible.nb               = { sizeof(float), 64 * sizeof(float), f32_bytes, f32_bytes };
    status                        = graph.values().add_snapshot_value(std::move(incompatible));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(6), ggml::hrx::ValueId(11), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(11), ggml::hrx::ValueStorageId(6),
                                                               ggml::hrx::ValueId(11), ggml::hrx::ValueId()));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(
        make_activation(shape_back, ggml::hrx::ValueStorageId(0), root, different_shape));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(7), ggml::hrx::ValueId(13), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(13), ggml::hrx::ValueStorageId(7),
                                                               ggml::hrx::ValueId(13), ggml::hrx::ValueId()));
    REQUIRE(status.success());
    ggml::hrx::Value mismatched = make_activation(
        mismatched_alias_source, ggml::hrx::ValueStorageId(0), root, root);
    mismatched.ne = { row_size / 2, row_count * 2, 1, 1 };
    mismatched.nb = { sizeof(float), static_cast<size_t>(row_size / 2) * sizeof(float), f32_bytes, f32_bytes };
    status = graph.values().add_snapshot_value(std::move(mismatched));
    REQUIRE(status.success());
    status = graph.values().add_snapshot_storage({ ggml::hrx::ValueStorageId(8), ggml::hrx::ValueId(15), f32_bytes });
    REQUIRE(status.success());
    status = graph.values().add_snapshot_value(make_activation(ggml::hrx::ValueId(15), ggml::hrx::ValueStorageId(8),
                                                               ggml::hrx::ValueId(15), ggml::hrx::ValueId()));
    REQUIRE(status.success());

    graph.add_node(GGML_OP_RESHAPE, reshaped, { root });
    graph.add_node(GGML_OP_VIEW, partial, { root });
    graph.add_node(GGML_OP_TRANSPOSE, transposed, { root });
    graph.add_node(GGML_OP_ADD, ggml::hrx::ValueId(4), { root, root });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(5), { reshaped, reshaped });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(6), { partial, partial });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(7), { transposed, transposed });
    graph.add_node(GGML_OP_RESHAPE, different_shape, { root });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(9), { different_shape, different_shape });
    graph.add_node(GGML_OP_RESHAPE, incompatible_q8_shape, { root });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(11), { incompatible_q8_shape, incompatible_q8_shape });
    graph.add_node(GGML_OP_RESHAPE, shape_back, { different_shape });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(13), { shape_back, shape_back });
    graph.add_node(GGML_OP_RESHAPE, mismatched_alias_source, { different_shape });
    graph.add_node(GGML_OP_MUL, ggml::hrx::ValueId(15), { mismatched_alias_source, mismatched_alias_source });
    status = graph.build_index();
    REQUIRE(status.success());

    ggml::hrx::DispatchRegistryBuilder publication_registry_builder;
    publication_registry_builder.add_activation_consumer({
        "test.q8.mul",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationConsumerUse::BandwidthLimited,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul,
    });
    publication_registry_builder.add_activation_consumer({
        "test.f16-row.add",
        GGML_OP_ADD,
        ggml::hrx::DispatchActivationInputF16Row,
        ggml::hrx::DispatchActivationConsumerUse::Row,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_add,
    });
    const ggml::hrx::DispatchRegistry publication_registry = publication_registry_builder.build();
    const std::vector<bool>               covered(graph.nodes().size(), false);
    ggml::hrx::CommandPlan                plan;
    const ggml::hrx::DispatchMatchContext context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &publication_registry,
    };
    const ggml::hrx::Value * produced = graph.values().find(root);
    REQUIRE(produced != nullptr);

    const ggml::hrx::CommonActivationPublicationCapabilities direct_only = {
        ggml::hrx::DispatchActivationInputQ8_1X4,
    };
    const ggml::hrx::CommonActivationPublicationPlan direct_only_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, direct_only);
    REQUIRE(!direct_only_plan.matched());
    REQUIRE(direct_only_plan.fallback_reason ==
            ggml::hrx::CommonActivationPublicationFallbackReason::NoQualifiedConsumer);

    const ggml::hrx::CommonActivationPublicationCapabilities q8_capabilities = {
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationInputQ8_1X4,
    };
    const ggml::hrx::CommonActivationPublicationPlan q8_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, q8_capabilities);
    REQUIRE(q8_plan.matched());
    const ggml::hrx::CommonActivationPublicationDemand q8_demand = q8_plan.preferred();
    REQUIRE(q8_demand.format == ggml::hrx::CommonActivationPublicationFormat::Q8_1X4);
    REQUIRE(q8_demand.consumer_value->id == reshaped);
    REQUIRE(q8_demand.alias_depth == 1);
    REQUIRE(q8_demand.mixed_fanout);

    const ggml::hrx::CommonActivationPublicationCapabilities f16_capabilities = {
        ggml::hrx::DispatchActivationInputF16Row,
    };
    const ggml::hrx::CommonActivationPublicationPlan f16_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, f16_capabilities);
    REQUIRE(f16_plan.matched());
    const ggml::hrx::CommonActivationPublicationDemand f16_demand = f16_plan.preferred();
    REQUIRE(f16_demand.format == ggml::hrx::CommonActivationPublicationFormat::F16Row);
    REQUIRE(f16_demand.consumer_value->id == root);
    REQUIRE(f16_demand.alias_depth == 0);
    REQUIRE(f16_demand.mixed_fanout);

    ggml::hrx::DispatchRegistryBuilder direct_k16_registry_builder;
    direct_k16_registry_builder.add_activation_consumer({
        "test.k16.mul",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputF16K16Major,
        ggml::hrx::DispatchActivationConsumerUse::Tiled,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul,
    });
    const ggml::hrx::DispatchRegistry direct_k16_registry = direct_k16_registry_builder.build();
    const ggml::hrx::DispatchMatchContext direct_k16_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &direct_k16_registry,
    };
    const ggml::hrx::CommonActivationPublicationCapabilities mixed_alias_capabilities = {
        ggml::hrx::DispatchActivationInputQ8_1X4 | ggml::hrx::DispatchActivationInputF16K16Major,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationProducerRequirementNone,
    };
    const ggml::hrx::CommonActivationPublicationDemand direct_k16_through_q8_alias =
        ggml::hrx::common_select_activation_publication_plan(
            direct_k16_context, *produced, mixed_alias_capabilities).publications.front();
    REQUIRE(!direct_k16_through_q8_alias.matched());

    ggml::hrx::DispatchRegistryBuilder shape_back_registry_builder;
    shape_back_registry_builder.add_activation_consumer({
        "test.k16.shape-back",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputF16K16Major,
        ggml::hrx::DispatchActivationConsumerUse::Tiled,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul_output_13,
    });
    const ggml::hrx::DispatchRegistry shape_back_registry = shape_back_registry_builder.build();
    const ggml::hrx::DispatchMatchContext shape_back_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &shape_back_registry,
    };
    REQUIRE(!ggml::hrx::common_select_activation_publication_plan(
                 shape_back_context, *produced, mixed_alias_capabilities).matched());

    ggml::hrx::CommonActivationPublicationCapabilities multiple_capabilities = {
        ggml::hrx::DispatchActivationInputQ8_1X4 | ggml::hrx::DispatchActivationInputF16Row,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchActivationInputQ8_1X4 | ggml::hrx::DispatchActivationInputF16Row,
    };
    ggml::hrx::DispatchRegistryBuilder mismatched_alias_registry_builder;
    mismatched_alias_registry_builder.add_activation_consumer({
        "test.q8.mismatched-alias-source",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationConsumerUse::BandwidthLimited,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul_output_15,
    });
    const ggml::hrx::DispatchRegistry mismatched_alias_registry = mismatched_alias_registry_builder.build();
    const ggml::hrx::DispatchMatchContext mismatched_alias_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &mismatched_alias_registry,
    };
    REQUIRE(!ggml::hrx::common_select_activation_publication_plan(
                 mismatched_alias_context, *produced, multiple_capabilities).matched());

    const ggml::hrx::CommonActivationPublicationPlan multiple_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, multiple_capabilities);
    REQUIRE(multiple_plan.publication_count == 2);
    REQUIRE(multiple_plan.publications[0].format == ggml::hrx::CommonActivationPublicationFormat::Q8_1X4);
    REQUIRE(multiple_plan.publications[1].format == ggml::hrx::CommonActivationPublicationFormat::F16Row);
    ggml::hrx::DispatchRegistryBuilder q8_only_registry_builder;
    q8_only_registry_builder.add_activation_consumer({
        "test.q8.only",
        GGML_OP_MUL,
        ggml::hrx::DispatchActivationInputQ8_1X4,
        ggml::hrx::DispatchActivationConsumerUse::BandwidthLimited,
        ggml::hrx::DispatchActivationProducerRequirementNone,
        ggml::hrx::DispatchSource::Common,
        publication_accepts_mul,
    });
    const ggml::hrx::DispatchRegistry q8_only_registry = q8_only_registry_builder.build();
    const ggml::hrx::DispatchMatchContext q8_only_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(100), &q8_only_registry,
    };
    const ggml::hrx::CommonActivationPublicationPlan companion_plan =
        ggml::hrx::common_select_activation_publication_plan(q8_only_context, *produced, multiple_capabilities);
    REQUIRE(companion_plan.publication_count == 2);
    REQUIRE(companion_plan.publications[0].format == ggml::hrx::CommonActivationPublicationFormat::Q8_1X4);
    REQUIRE(companion_plan.publications[1].format == ggml::hrx::CommonActivationPublicationFormat::F16Row);
    REQUIRE(companion_plan.publications[1].consumer == companion_plan.publications[0].consumer);
    multiple_capabilities.co_publication_formats = ggml::hrx::DispatchActivationInputNone;
    REQUIRE(ggml::hrx::common_select_activation_publication_plan(context, *produced, multiple_capabilities)
                .publication_count == 1);

    const ggml::hrx::CommonActivationPublicationCapabilities disabled_capabilities;
    const ggml::hrx::CommonActivationPublicationPlan disabled_plan =
        ggml::hrx::common_select_activation_publication_plan(context, *produced, disabled_capabilities);
    REQUIRE(!disabled_plan.matched());
    REQUIRE(disabled_plan.fallback_reason ==
            ggml::hrx::CommonActivationPublicationFallbackReason::NoEnabledCandidates);

    ggml::hrx::DispatchMatch match;
    match.completion_counter_requests.push_back({ ggml::hrx::ValueId(100), "existing.counter", 1 });
    const ggml::hrx::CommonActivationPublicationDemand symmetric_demand = {
        ggml::hrx::CommonActivationPublicationFormat::SymmetricI4K32,
        produced,
        &graph.nodes()[3],
    };
    ggml::hrx::CommonActivationPublication symmetric;
    ggml::hrx::CommonActivationPublication q8;
    ggml::hrx::CommonActivationPublication f16;
    ggml::hrx::CommonActivationPublication k16;
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, symmetric_demand,
                                                             "test.symmetric_i4", symmetric));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, symmetric, "test.symmetric_i4"));
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, q8_demand, "test.q8", q8));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, q8, "test.q8"));
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, f16_demand, "test.f16", f16));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, f16, "test.f16"));
    const ggml::hrx::CommonActivationPublicationDemand k16_demand = {
        ggml::hrx::CommonActivationPublicationFormat::F16K16Major,
        q8_demand.consumer_value,
        q8_demand.consumer,
    };
    REQUIRE(ggml::hrx::common_reserve_activation_publication(context, match, *produced, k16_demand, "test.k16", k16));
    REQUIRE(ggml::hrx::common_append_activation_publication(match, k16, "test.k16"));

    ggml::hrx::DispatchMatch              invalid_id_match;
    const ggml::hrx::DispatchMatchContext invalid_id_context = {
        graph, &graph.nodes().front(), 0, covered, plan, ggml::hrx::ValueId(-1),
    };
    ggml::hrx::CommonActivationPublication invalid_id_publication;
    REQUIRE(!ggml::hrx::common_reserve_activation_publication(invalid_id_context, invalid_id_match, *produced,
                                                              f16_demand, "test.invalid_id", invalid_id_publication));
    REQUIRE(invalid_id_match.transients.empty());

    ggml::hrx::DispatchMatch conflict_match;
    REQUIRE(ggml::hrx::common_append_activation_publication(conflict_match, q8, "test.q8"));
    ggml::hrx::CommonActivationPublication conflicting_q8 = q8;
    conflicting_q8.alternate_value                        = ggml::hrx::ValueId(200);
    REQUIRE(!ggml::hrx::common_append_activation_publication(conflict_match, conflicting_q8, "test.q8.conflict"));
    REQUIRE(!conflict_match.status.success());

    REQUIRE(match.status.success());
    REQUIRE(match.transients.size() == 4);
    REQUIRE(symmetric.alternate_value == ggml::hrx::ValueId(101));
    REQUIRE(q8.alternate_value == ggml::hrx::ValueId(102));
    REQUIRE(f16.alternate_value == ggml::hrx::ValueId(103));
    REQUIRE(k16.alternate_value == ggml::hrx::ValueId(104));
    REQUIRE(symmetric.payload_bytes == static_cast<size_t>(elements) / 2);
    REQUIRE(symmetric.scales_offset % 256 == 0);
    REQUIRE(symmetric.sums_offset % 256 == 0);
    REQUIRE(q8.byte_count == static_cast<size_t>(row_count) * ggml_row_size(GGML_TYPE_Q8_1, row_size));
    REQUIRE(f16.byte_count == static_cast<size_t>(elements) * sizeof(ggml_fp16_t));
    REQUIRE(symmetric.binding(symmetric.scales_offset, symmetric.scales_bytes).value == symmetric.alternate_value);

    ggml::hrx::CommandPlan recorded;
    recorded.metadata = std::move(match.metadata);
    const std::vector<ggml::hrx::CommandPlanActivationPublicationDiagnostic> & diagnostics =
        recorded.metadata.activation_publication_diagnostics();
    REQUIRE(diagnostics.size() == 4);
    REQUIRE(diagnostics[1].source_value == root);
    REQUIRE(diagnostics[1].alternate_value == q8.alternate_value);
    REQUIRE(diagnostics[1].consumer_value == reshaped);
    REQUIRE(diagnostics[1].requested_format == "q8-1-x4");
    REQUIRE(diagnostics[1].publication_name == "test.q8");
    REQUIRE(diagnostics[1].publication_stage == "published");
    REQUIRE(diagnostics[1].fallback_reason == "none");
    REQUIRE(diagnostics[1].alias_depth == 1);
    REQUIRE(diagnostics[1].mixed_fanout);
    REQUIRE(ggml::hrx::find_alternate_value(graph, recorded, reshaped, GGML_TYPE_Q8_1, q8.byte_count) != nullptr);
    REQUIRE(ggml::hrx::find_alternate_value(graph, recorded, reshaped, GGML_TYPE_F16, f16.byte_count) != nullptr);
    REQUIRE(ggml::hrx::find_generated_resource(graph, recorded, reshaped, ggml::hrx::GeneratedResourceRole::F16K16Major,
                                               k16.byte_count) != nullptr);
}

static std::vector<float> make_pattern_f32(size_t element_count, int seed, float scale = 0.01f) {
    std::vector<float> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        const int value = static_cast<int>((i * 17 + static_cast<size_t>(seed) * 29) % 97) - 48;
        data[i]         = static_cast<float>(value) * scale;
    }
    return data;
}

static std::vector<float> make_gemma_scaled_embedding_input(int64_t hidden_size, int64_t token_count) {
    std::vector<float> data            = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 29, 0.0005f);
    const float        embedding_scale = std::sqrt(static_cast<float>(hidden_size));
    for (float & value : data) {
        value *= embedding_scale;
    }
    return data;
}

static std::vector<int32_t> make_i32_mod_data(size_t element_count, int32_t modulo) {
    std::vector<int32_t> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        data[i] = static_cast<int32_t>(i % static_cast<size_t>(modulo));
    }
    return data;
}

static std::vector<int64_t> make_i64_mod_data(size_t element_count, int64_t modulo) {
    std::vector<int64_t> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        data[i] = static_cast<int64_t>(i % static_cast<size_t>(modulo));
    }
    return data;
}

static std::vector<ggml_fp16_t> make_pattern_f16(size_t element_count, int seed, float scale = 0.01f) {
    const std::vector<float> f32 = make_pattern_f32(element_count, seed, scale);
    std::vector<ggml_fp16_t> data(element_count);
    for (size_t i = 0; i < element_count; ++i) {
        data[i] = ggml_fp32_to_fp16(f32[i]);
    }
    return data;
}

static std::vector<uint8_t> make_quantized_rows(ggml_type type, int64_t row_length, int64_t row_count, int seed) {
    const ggml_type_traits * traits = ggml_get_type_traits(type);
    REQUIRE(traits != nullptr);
    ggml_quantize_init(type);
    const size_t         row_size = ggml_row_size(type, row_length);
    std::vector<uint8_t> data(static_cast<size_t>(row_count) * row_size);
    if (type == GGML_TYPE_IQ2_XXS || type == GGML_TYPE_IQ2_XS) {
        std::vector<float> source(static_cast<size_t>(row_length * row_count));
        std::vector<float> importance(static_cast<size_t>(row_length), 1.0f);
        for (int64_t r = 0; r < row_count; ++r) {
            for (int64_t c = 0; c < row_length; ++c) {
                const int value = static_cast<int>((r * 13 + c * 7 + seed * 31) % 101) - 50;
                source[static_cast<size_t>(r * row_length + c)] = static_cast<float>(value) * 0.005f;
            }
        }
        const size_t bytes_written = type == GGML_TYPE_IQ2_XXS ?
                                         quantize_iq2_xxs(source.data(), data.data(), row_count, row_length,
                                                          importance.data()) :
                                         quantize_iq2_xs(source.data(), data.data(), row_count, row_length,
                                                         importance.data());
        REQUIRE(bytes_written == data.size());
        return data;
    }
    REQUIRE(traits->from_float_ref != nullptr);
    std::vector<float>   row(static_cast<size_t>(row_length));
    for (int64_t r = 0; r < row_count; ++r) {
        for (int64_t c = 0; c < row_length; ++c) {
            const int value             = static_cast<int>((r * 13 + c * 7 + seed * 31) % 101) - 50;
            row[static_cast<size_t>(c)] = static_cast<float>(value) * 0.005f;
        }
        traits->from_float_ref(row.data(), data.data() + static_cast<size_t>(r) * row_size, row_length);
    }
    return data;
}

static std::vector<uint8_t> make_iq1_rows(ggml_type type, int64_t row_length, int64_t row_count, int seed) {
    REQUIRE(type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M);
    REQUIRE(row_length % 256 == 0);
    const size_t row_size   = ggml_row_size(type, row_length);
    const size_t block_size = type == GGML_TYPE_IQ1_S ? 50 : 56;
    REQUIRE(row_size == static_cast<size_t>(row_length / 256) * block_size);
    std::vector<uint8_t> data(static_cast<size_t>(row_count) * row_size);
    for (int64_t row = 0; row < row_count; ++row) {
        uint8_t * row_data = data.data() + static_cast<size_t>(row) * row_size;
        for (int64_t block = 0; block < row_length / 256; ++block) {
            uint8_t * dst = row_data + static_cast<size_t>(block) * block_size;
            if (type == GGML_TYPE_IQ1_S) {
                const ggml_fp16_t d = ggml_fp32_to_fp16(0.015625f);
                std::memcpy(dst, &d, sizeof(d));
                for (int i = 0; i < 32; ++i) {
                    dst[2 + i] = static_cast<uint8_t>((row * 13 + block * 29 + i * 37 + seed) & 0xff);
                }
                for (int group = 0; group < 8; ++group) {
                    uint16_t qh = 0;
                    for (int entry = 0; entry < 4; ++entry) {
                        qh |= static_cast<uint16_t>(((row + block + group + entry + seed) & 7) << (3 * entry));
                    }
                    qh |= static_cast<uint16_t>(((row + block + group) & 7) << 12);
                    qh |= static_cast<uint16_t>(((row + group) & 1) << 15);
                    std::memcpy(dst + 34 + 2 * group, &qh, sizeof(qh));
                }
            } else {
                for (int i = 0; i < 32; ++i) {
                    dst[i] = static_cast<uint8_t>((row * 17 + block * 31 + i * 41 + seed) & 0xff);
                }
                for (int i = 0; i < 16; ++i) {
                    const uint8_t low  = static_cast<uint8_t>((row + block + i + seed) & 7);
                    const uint8_t high = static_cast<uint8_t>((row + block + i + seed + 3) & 7);
                    dst[32 + i] = static_cast<uint8_t>(low | ((i & 1) ? 0x08 : 0) | (high << 4) |
                                                        ((i & 2) ? 0x80 : 0));
                }
                const uint16_t base_bits = ggml_fp32_to_fp16(0.015625f);
                for (int word = 0; word < 4; ++word) {
                    const uint16_t local_scales = static_cast<uint16_t>(1 | (2 << 3) | (3 << 6) | (4 << 9));
                    const uint16_t base_nibble  = static_cast<uint16_t>((base_bits >> (4 * word)) & 0xf);
                    const uint16_t scales       = static_cast<uint16_t>(local_scales | (base_nibble << 12));
                    std::memcpy(dst + 48 + 2 * word, &scales, sizeof(scales));
                }
            }
        }
    }
    return data;
}

static std::vector<uint8_t> make_matmul_weight_bytes(ggml_type type, int64_t row_length, int64_t row_count, int seed) {
    if (type == GGML_TYPE_IQ1_S || type == GGML_TYPE_IQ1_M) {
        return make_iq1_rows(type, row_length, row_count, seed);
    }
    if (type == GGML_TYPE_F32) {
        (void) seed;
        const std::vector<float> weights(static_cast<size_t>(row_length * row_count), 0.00390625f);
        std::vector<uint8_t>     bytes(weights.size() * sizeof(float));
        std::memcpy(bytes.data(), weights.data(), bytes.size());
        return bytes;
    }

    if (type == GGML_TYPE_F16) {
        (void) seed;
        const std::vector<ggml_fp16_t> weights(static_cast<size_t>(row_length * row_count),
                                               ggml_fp32_to_fp16(0.00390625f));
        std::vector<uint8_t>           bytes(weights.size() * sizeof(ggml_fp16_t));
        std::memcpy(bytes.data(), weights.data(), bytes.size());
        return bytes;
    }

    if (type == GGML_TYPE_BF16) {
        (void) seed;
        const std::vector<ggml_bf16_t> weights(static_cast<size_t>(row_length * row_count),
                                               ggml_fp32_to_bf16(0.00390625f));
        std::vector<uint8_t>           bytes(weights.size() * sizeof(ggml_bf16_t));
        std::memcpy(bytes.data(), weights.data(), bytes.size());
        return bytes;
    }

    return make_quantized_rows(type, row_length, row_count, seed);
}

static void set_tensor_bytes(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t byte_count) {
    REQUIRE(tensor != nullptr);
    REQUIRE(ggml_nbytes(tensor) == byte_count);
    ggml_backend_tensor_set(tensor, data, 0, byte_count);
    ggml_backend_synchronize(backend);
}

static void set_tensor_pair_bytes(ggml_backend_t cpu_backend,
                                  ggml_tensor *  cpu_tensor,
                                  ggml_backend_t hrx_backend,
                                  ggml_tensor *  hrx_tensor,
                                  const void *   data,
                                  size_t         byte_count) {
    set_tensor_bytes(cpu_backend, cpu_tensor, data, byte_count);
    set_tensor_bytes(hrx_backend, hrx_tensor, data, byte_count);
}

static std::vector<float> get_f32_tensor(ggml_backend_t backend, ggml_tensor * tensor) {
    REQUIRE(tensor != nullptr);
    const size_t       element_count = static_cast<size_t>(ggml_nelements(tensor));
    std::vector<float> data(element_count);
    if (tensor->type == GGML_TYPE_F32) {
        ggml_backend_tensor_get(tensor, data.data(), 0, data.size() * sizeof(float));
    } else if (tensor->type == GGML_TYPE_F16) {
        std::vector<ggml_fp16_t> f16(element_count);
        ggml_backend_tensor_get(tensor, f16.data(), 0, f16.size() * sizeof(ggml_fp16_t));
        for (size_t i = 0; i < element_count; ++i) {
            data[i] = ggml_fp16_to_fp32(f16[i]);
        }
    } else {
        REQUIRE(false);
    }
    ggml_backend_synchronize(backend);
    return data;
}

static void require_close(const std::vector<float> & actual,
                          const std::vector<float> & expected,
                          float                      abs_tolerance,
                          float                      rel_tolerance = 0.0f) {
    REQUIRE(actual.size() == expected.size());
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff    = std::fabs(actual[i] - expected[i]);
        const float allowed = abs_tolerance + rel_tolerance * std::fabs(expected[i]);
        if (!std::isfinite(actual[i]) || !std::isfinite(expected[i]) || diff > allowed) {
            std::fprintf(stderr, "value mismatch at %zu: actual=%g expected=%g diff=%g allowed=%g\n", i, actual[i],
                         expected[i], diff, allowed);
            std::abort();
        }
    }
}

static ggml_backend_t init_cpu_backend() {
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    REQUIRE(backend != nullptr);
    return backend;
}

struct AttentionPostprocessGraph {
    ggml_tensor * input               = nullptr;
    ggml_tensor * hidden_state        = nullptr;
    ggml_tensor * attention_weight    = nullptr;
    ggml_tensor * query_weight        = nullptr;
    ggml_tensor * key_weight          = nullptr;
    ggml_tensor * value_weight        = nullptr;
    ggml_tensor * query_norm_weight   = nullptr;
    ggml_tensor * key_norm_weight     = nullptr;
    ggml_tensor * positions           = nullptr;
    ggml_tensor * freq_factors        = nullptr;
    ggml_tensor * key_cache           = nullptr;
    ggml_tensor * value_cache         = nullptr;
    ggml_tensor * key_cache_indices   = nullptr;
    ggml_tensor * value_cache_indices = nullptr;
    ggml_tensor * attention_mask      = nullptr;
    ggml_tensor * query_reshape       = nullptr;
    ggml_tensor * query_output        = nullptr;
    ggml_tensor * key_output          = nullptr;
    ggml_tensor * value_output        = nullptr;
};

static AttentionPostprocessGraph build_attention_postprocess_graph(ggml_context * ctx,
                                                                   int64_t        token_count,
                                                                   int64_t        query_head_count,
                                                                   int64_t        key_value_head_count,
                                                                   int64_t        cache_row_count,
                                                                   bool           explicit_factors = true) {
    AttentionPostprocessGraph graph;
    const int64_t             query_size     = query_head_count * kQwenFlashHeadSize;
    const int64_t             key_value_size = key_value_head_count * kQwenFlashHeadSize;

    graph.input        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    graph.query_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, query_size);
    graph.key_weight   = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, key_value_size);
    graph.value_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, key_value_size);
    REQUIRE(graph.input != nullptr);
    REQUIRE(graph.query_weight != nullptr);
    REQUIRE(graph.key_weight != nullptr);
    REQUIRE(graph.value_weight != nullptr);

    ggml_tensor * query_raw = ggml_mul_mat(ctx, graph.query_weight, graph.input);
    ggml_tensor * key_raw   = ggml_mul_mat(ctx, graph.key_weight, graph.input);
    ggml_tensor * value_raw = ggml_mul_mat(ctx, graph.value_weight, graph.input);
    REQUIRE(query_raw != nullptr);
    REQUIRE(key_raw != nullptr);
    REQUIRE(value_raw != nullptr);

    ggml_tensor * query_reshape = ggml_reshape_3d(ctx, query_raw, kQwenFlashHeadSize, query_head_count, token_count);
    ggml_tensor * key_reshape   = ggml_reshape_3d(ctx, key_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    ggml_tensor * value_reshape =
        ggml_reshape_3d(ctx, value_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    REQUIRE(query_reshape != nullptr);
    REQUIRE(key_reshape != nullptr);
    REQUIRE(value_reshape != nullptr);
    graph.query_reshape = query_reshape;

    graph.query_norm_weight   = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize);
    graph.key_norm_weight     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize);
    graph.positions           = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
    graph.freq_factors        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize / 2);
    REQUIRE(graph.query_norm_weight != nullptr);
    REQUIRE(graph.key_norm_weight != nullptr);
    REQUIRE(graph.positions != nullptr);
    REQUIRE(graph.freq_factors != nullptr);

    ggml_tensor * query_norm = ggml_rms_norm(ctx, query_reshape, kQwenRmsNormEps);
    ggml_tensor * query_mul  = ggml_mul(ctx, query_norm, graph.query_norm_weight);
    REQUIRE(query_norm != nullptr);
    REQUIRE(query_mul != nullptr);
    graph.query_output = ggml_rope_ext(ctx, query_mul, graph.positions,
                                       explicit_factors ? graph.freq_factors : nullptr, kQwenFlashHeadSize,
                                       GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(graph.query_output != nullptr);

    ggml_tensor * key_norm = ggml_rms_norm(ctx, key_reshape, kQwenRmsNormEps);
    ggml_tensor * key_mul  = ggml_mul(ctx, key_norm, graph.key_norm_weight);
    REQUIRE(key_norm != nullptr);
    REQUIRE(key_mul != nullptr);
    ggml_tensor * key_rope = ggml_rope_ext(ctx, key_mul, graph.positions,
                                           explicit_factors ? graph.freq_factors : nullptr, kQwenFlashHeadSize,
                                           GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(key_rope != nullptr);

    ggml_tensor * key_cache_rows   = ggml_reshape_2d(ctx, key_rope, key_value_size, token_count);
    ggml_tensor * value_cache_rows = ggml_reshape_2d(ctx, value_reshape, key_value_size, token_count);
    REQUIRE(key_cache_rows != nullptr);
    REQUIRE(value_cache_rows != nullptr);

    graph.key_cache           = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_size, cache_row_count);
    graph.value_cache         = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_size, cache_row_count);
    graph.key_cache_indices   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
    graph.value_cache_indices = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
    REQUIRE(graph.key_cache != nullptr);
    REQUIRE(graph.value_cache != nullptr);
    REQUIRE(graph.key_cache_indices != nullptr);
    REQUIRE(graph.value_cache_indices != nullptr);

    graph.key_output   = ggml_set_rows(ctx, graph.key_cache, key_cache_rows, graph.key_cache_indices);
    graph.value_output = ggml_set_rows(ctx, graph.value_cache, value_cache_rows, graph.value_cache_indices);
    REQUIRE(graph.key_output != nullptr);
    REQUIRE(graph.value_output != nullptr);
    return graph;
}

static ggml_tensor * append_qwen_full_cache_flash_attention_consumer(ggml_context *              ctx,
                                                                     AttentionPostprocessGraph & graph,
                                                                     int64_t                     token_count,
                                                                     int64_t                     query_head_count,
                                                                     int64_t                     key_value_head_count,
                                                                     int64_t                     cache_row_count) {
    ggml_tensor * query_layout =
        ggml_reshape_3d(ctx, graph.query_output, kQwenFlashHeadSize, query_head_count, token_count);
    ggml_tensor * query_permute = ggml_permute(ctx, query_layout, 0, 2, 1, 3);
    ggml_tensor * key_cache_layout =
        ggml_reshape_3d(ctx, graph.key_cache, kQwenFlashHeadSize, key_value_head_count, cache_row_count);
    ggml_tensor * key_permute = ggml_permute(ctx, key_cache_layout, 0, 2, 1, 3);
    ggml_tensor * value_cache_layout =
        ggml_reshape_3d(ctx, graph.value_cache, kQwenFlashHeadSize, key_value_head_count, cache_row_count);
    ggml_tensor * value_permute = ggml_permute(ctx, value_cache_layout, 0, 2, 1, 3);
    graph.attention_mask        = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, cache_row_count, token_count);
    REQUIRE(query_layout != nullptr);
    REQUIRE(query_permute != nullptr);
    REQUIRE(key_cache_layout != nullptr);
    REQUIRE(key_permute != nullptr);
    REQUIRE(value_cache_layout != nullptr);
    REQUIRE(value_permute != nullptr);
    REQUIRE(graph.attention_mask != nullptr);
    return build_qwen_flash_attention_graph(ctx, query_permute, key_permute, value_permute, graph.attention_mask);
}

struct QwenFlashAttentionLayoutGraph {
    ggml_tensor * query  = nullptr;
    ggml_tensor * key    = nullptr;
    ggml_tensor * value  = nullptr;
    ggml_tensor * mask   = nullptr;
    ggml_tensor * output = nullptr;
};

static QwenFlashAttentionLayoutGraph build_qwen_flash_attention_layout_graph(
    ggml_context * ctx,
    int64_t        query_token_count,
    int64_t        key_value_token_count,
    int64_t        qk_head_size    = kQwenFlashHeadSize,
    int64_t        value_head_size = kQwenFlashHeadSize,
    float          scale           = 0.0f) {
    QwenFlashAttentionLayoutGraph graph;
    constexpr int64_t             query_head_count     = 32;
    constexpr int64_t             key_value_head_count = 4;

    // A cache is allocated to the kernel's 64-token tile, not to the token count: the split matcher declines K/V
    // storage shorter than the padded capacity (engine#2494). The mask keeps the graph's logical key length -- it
    // is what tells the matcher how many keys are real.
    const int64_t key_value_capacity = ((key_value_token_count + 63) / 64) * 64;
    ggml_tensor * query_storage =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, qk_head_size, query_head_count, query_token_count);
    ggml_tensor * key_storage =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, qk_head_size, key_value_head_count, key_value_capacity);
    ggml_tensor * value_storage =
        ggml_new_tensor_3d(ctx, GGML_TYPE_F16, value_head_size, key_value_head_count, key_value_capacity);
    REQUIRE(query_storage != nullptr);
    REQUIRE(key_storage != nullptr);
    REQUIRE(value_storage != nullptr);

    graph.query = ggml_permute(ctx, query_storage, 0, 2, 1, 3);
    graph.key   = ggml_permute(ctx, key_storage, 0, 2, 1, 3);
    graph.value = ggml_permute(ctx, value_storage, 0, 2, 1, 3);
    graph.mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_token_count, query_token_count);
    REQUIRE(graph.query != nullptr);
    REQUIRE(graph.key != nullptr);
    REQUIRE(graph.value != nullptr);
    REQUIRE(graph.mask != nullptr);

    graph.output =
        build_qwen_flash_attention_graph(ctx, graph.query, graph.key, graph.value, graph.mask, qk_head_size, scale);
    return graph;
}

static AttentionPostprocessGraph build_decode_attention_qkv_graph(ggml_context * ctx) {
    constexpr int64_t         token_count          = 1;
    constexpr int64_t         query_head_count     = 32;
    constexpr int64_t         key_value_head_count = 4;
    constexpr int64_t         cache_row_count      = 1024;
    AttentionPostprocessGraph graph =
        build_attention_postprocess_graph(ctx, token_count, query_head_count, key_value_head_count, cache_row_count);

    graph.hidden_state     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    graph.attention_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    REQUIRE(graph.hidden_state != nullptr);
    REQUIRE(graph.attention_weight != nullptr);
    ggml_tensor * attention_rms = ggml_rms_norm(ctx, graph.hidden_state, kQwenRmsNormEps);
    REQUIRE(attention_rms != nullptr);
    graph.input = ggml_mul(ctx, attention_rms, graph.attention_weight);
    REQUIRE(graph.input != nullptr);

    const int64_t key_value_size = key_value_head_count * kQwenFlashHeadSize;
    ggml_tensor * query_raw      = ggml_mul_mat(ctx, graph.query_weight, graph.input);
    ggml_tensor * key_raw        = ggml_mul_mat(ctx, graph.key_weight, graph.input);
    ggml_tensor * value_raw      = ggml_mul_mat(ctx, graph.value_weight, graph.input);
    REQUIRE(query_raw != nullptr);
    REQUIRE(key_raw != nullptr);
    REQUIRE(value_raw != nullptr);

    ggml_tensor * query_reshape = ggml_reshape_3d(ctx, query_raw, kQwenFlashHeadSize, query_head_count, token_count);
    ggml_tensor * key_reshape   = ggml_reshape_3d(ctx, key_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    ggml_tensor * value_reshape =
        ggml_reshape_3d(ctx, value_raw, kQwenFlashHeadSize, key_value_head_count, token_count);
    REQUIRE(query_reshape != nullptr);
    REQUIRE(key_reshape != nullptr);
    REQUIRE(value_reshape != nullptr);

    ggml_tensor * query_norm = ggml_rms_norm(ctx, query_reshape, kQwenRmsNormEps);
    ggml_tensor * query_mul  = ggml_mul(ctx, query_norm, graph.query_norm_weight);
    REQUIRE(query_norm != nullptr);
    REQUIRE(query_mul != nullptr);
    graph.query_output = ggml_rope_ext(ctx, query_mul, graph.positions, graph.freq_factors, kQwenFlashHeadSize,
                                       GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(graph.query_output != nullptr);

    ggml_tensor * key_norm = ggml_rms_norm(ctx, key_reshape, kQwenRmsNormEps);
    ggml_tensor * key_mul  = ggml_mul(ctx, key_norm, graph.key_norm_weight);
    REQUIRE(key_norm != nullptr);
    REQUIRE(key_mul != nullptr);
    ggml_tensor * key_rope = ggml_rope_ext(ctx, key_mul, graph.positions, graph.freq_factors, kQwenFlashHeadSize,
                                           GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(key_rope != nullptr);

    ggml_tensor * key_cache_rows   = ggml_reshape_2d(ctx, key_rope, key_value_size, token_count);
    ggml_tensor * value_cache_rows = ggml_reshape_2d(ctx, value_reshape, key_value_size, token_count);
    REQUIRE(key_cache_rows != nullptr);
    REQUIRE(value_cache_rows != nullptr);
    graph.key_output   = ggml_set_rows(ctx, graph.key_cache, key_cache_rows, graph.key_cache_indices);
    graph.value_output = ggml_set_rows(ctx, graph.value_cache, value_cache_rows, graph.value_cache_indices);
    REQUIRE(graph.key_output != nullptr);
    REQUIRE(graph.value_output != nullptr);
    return graph;
}

struct RoutedMoeGraph {
    ggml_tensor * logits       = nullptr;
    ggml_tensor * input        = nullptr;
    ggml_tensor * gate_weight  = nullptr;
    ggml_tensor * up_weight    = nullptr;
    ggml_tensor * down_weight  = nullptr;
    ggml_tensor * gate_output  = nullptr;
    ggml_tensor * down_output  = nullptr;
    ggml_tensor * hidden_state = nullptr;
    ggml_tensor * norm_weight  = nullptr;
    ggml_tensor * output       = nullptr;
};

static RoutedMoeGraph build_routed_moe_graph(ggml_context * ctx,
                                             ggml_type      down_weight_type,
                                             bool           include_next_rmsnorm,
                                             ggml_type      gate_weight_type = GGML_TYPE_Q4_K,
                                             ggml_type      up_weight_type = GGML_TYPE_Q4_K) {
    RoutedMoeGraph    graph;
    constexpr int64_t token_count = 1;
    graph.logits                  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenRouterExpertCount, token_count);
    REQUIRE(graph.logits != nullptr);
    ggml_tensor * route_ids     = nullptr;
    ggml_tensor * route_weights = build_qwen_router_top8_graph(ctx, graph.logits, &route_ids);
    REQUIRE(route_weights != nullptr);
    REQUIRE(route_ids != nullptr);

    graph.input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenHiddenSize, 1, token_count);
    graph.gate_weight =
        ggml_new_tensor_3d(ctx, gate_weight_type, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    graph.up_weight =
        ggml_new_tensor_3d(ctx, up_weight_type, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    graph.down_weight =
        ggml_new_tensor_3d(ctx, down_weight_type, kQwenMoeIntermediate, kQwenHiddenSize, kQwenRouterExpertCount);
    graph.hidden_state = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    REQUIRE(graph.input != nullptr);
    REQUIRE(graph.gate_weight != nullptr);
    REQUIRE(graph.up_weight != nullptr);
    REQUIRE(graph.down_weight != nullptr);
    REQUIRE(graph.hidden_state != nullptr);

    ggml_tensor * gate = ggml_mul_mat_id(ctx, graph.gate_weight, graph.input, route_ids);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, graph.up_weight, graph.input, route_ids);
    REQUIRE(gate != nullptr);
    REQUIRE(up != nullptr);
    ggml_tensor * glu = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
    REQUIRE(glu != nullptr);
    ggml_tensor * down = ggml_mul_mat_id(ctx, graph.down_weight, glu, route_ids);
    REQUIRE(down != nullptr);
    graph.gate_output = gate;
    graph.down_output = down;
    ggml_tensor * weighted = ggml_mul(ctx, down, route_weights);
    REQUIRE(weighted != nullptr);

    std::vector<ggml_tensor *> route_views;
    route_views.reserve(kQwenRouterRouteCount);
    for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
        ggml_tensor * view = ggml_view_2d(ctx, weighted, kQwenHiddenSize, token_count, weighted->nb[2],
                                          static_cast<size_t>(route) * weighted->nb[1]);
        REQUIRE(view != nullptr);
        route_views.push_back(view);
    }

    ggml_tensor * reduced = route_views.front();
    for (size_t i = 1; i < route_views.size(); ++i) {
        reduced = ggml_add(ctx, reduced, route_views[i]);
        REQUIRE(reduced != nullptr);
    }

    // engine#2774: the in-place reduce+next-RMSNorm needs a transient residual (#95), as in a model.
    // An identity scale makes it one.
    ggml_tensor * residual_input = graph.hidden_state;
    if (include_next_rmsnorm) {
        residual_input = ggml_scale(ctx, graph.hidden_state, 1.0f);
        REQUIRE(residual_input != nullptr);
    }
    ggml_tensor * residual = ggml_add(ctx, residual_input, reduced);
    REQUIRE(residual != nullptr);
    graph.output = residual;

    if (include_next_rmsnorm) {
        graph.norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
        REQUIRE(graph.norm_weight != nullptr);
        ggml_tensor * rms = ggml_rms_norm(ctx, residual, kQwenRmsNormEps);
        REQUIRE(rms != nullptr);
        graph.output = ggml_mul(ctx, rms, graph.norm_weight);
        REQUIRE(graph.output != nullptr);
    }

    return graph;
}

static void run_routed_codebook_admission_checks() {
    ggml::hrx::DispatchRegistryBuilder pair_builder;
    ggml::hrx::register_gated_mul_mat_id_dispatches(pair_builder);
    const ggml::hrx::DispatchRegistry pair_registry = pair_builder.build();
    ggml::hrx::DispatchRegistryBuilder plain_builder;
    ggml::hrx::register_mul_mat_id_dispatches(plain_builder);
    const ggml::hrx::DispatchRegistry plain_registry = plain_builder.build();
    // engine#2774: the fusion-order guard refuses a match that reads a value the plan has not written (here the
    // router's ARGSORT ids), so an empty plan made every arm below fail -- the negative arms vacuously. Plan what
    // precedes the root with the full registry, in index order as the scheduler does, then ask the restricted one.
    const ggml::hrx::DispatchRegistry * full_registry = ggml::hrx::find_dispatch_registry({ "gfx1151" });
    REQUIRE(full_registry != nullptr);
    auto match_root = [full_registry](const ggml::hrx::Graph & graph, const ggml_tensor * root,
                                      const ggml::hrx::DispatchRegistry & registry, ggml::hrx::DispatchMatch & match) {
        const size_t root_index = producer_index_for_tensor(graph, root);
        std::vector<bool> covered(graph.nodes().size(), false);
        for (size_t i = 0; i < graph.nodes().size(); ++i) {
            covered[i] = !graph.nodes()[i].compute;
        }
        ggml::hrx::CommandPlan plan;
        for (size_t i = 0; i < root_index; ++i) {
            const ggml_op op = graph.nodes()[i].op;
            if (op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE) {
                covered[i] = true;  // a layout alias the scheduler elides, not a dispatch
                continue;
            }
            if (!covered[i]) {
                ggml::hrx::DispatchMatch before;
                match_dispatch_at_index(graph, *full_registry, plan, covered, i, before);
            }
        }
        REQUIRE(!covered[root_index]);
        const ggml::hrx::DispatchMatchContext context = {
            graph, &graph.nodes()[root_index], root_index, covered, plan, next_plan_value(graph, plan), &registry,
        };
        return registry.match(context, match);
    };
    // engine#572: an IQ3_XXS pair runs the workgroup-table decode (six bindings, fork #487) unless
    // GGML_HRX_IQ3S_TABLE_DECODE=0 puts the skinny/tiled selector (seven, with the grid) back.
    const char * iq3s_env   = std::getenv("GGML_HRX_IQ3S_TABLE_DECODE");
    const bool   iq3s_table = iq3s_env == nullptr || std::strcmp(iq3s_env, "0") != 0;
    // engine#679: these graphs are one token, so by default the IQ3_XXS pair runs the routed kquant decode (five
    // bindings: input, ids, gate, up, output) instead; GGML_HRX_KQUANT_MOE_DECODE=0 puts the WMMA pair back.
    const char * moe_env     = std::getenv("GGML_HRX_KQUANT_MOE_DECODE");
    const bool   moe_decode  = moe_env == nullptr || std::strcmp(moe_env, "0") != 0;
    const char * pair_kernel = moe_decode ? "kquant_moe_swiglu_decode" : iq3s_table ? "iq3s_table" : "pair_input";
    const size_t pair_bindings = moe_decode ? 5 : iq3s_table ? 6 : 7;
    auto find_pair = [pair_kernel](const ggml::hrx::DispatchMatch & match) -> const ggml::hrx::Dispatch * {
        for (const ggml::hrx::Dispatch & dispatch : match.dispatches) {
            const std::string name = kernel_name_for_id(dispatch.kernel.kernel_id);
            if (name.find(pair_kernel) != std::string::npos) {
                return &dispatch;
            }
        }
        return nullptr;
    };
    // engine#2774: the plain registry's format-generic expert matmul now reads the codebook formats as stored, so
    // it serves the gate and the down projection that the pair registry declines.
    auto plain_kernel = [](const ggml::hrx::DispatchMatch & match) {
        return match.dispatches.empty() ? std::string() : kernel_name_for_id(match.dispatches.back().kernel.kernel_id);
    };

    const std::array<ggml_type, 3> unsupported = { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ3_XXS };
    for (const ggml_type format : unsupported) {
        ggml_init_params params = {};
        params.mem_size = 8 * 1024 * 1024;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        REQUIRE(ctx != nullptr);
        RoutedMoeGraph routed = build_routed_moe_graph(ctx, format, true, format, format);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        REQUIRE(graph != nullptr);
        ggml_tensor * residual = ggml_dup_tensor(ctx, routed.down_output);
        REQUIRE(residual != nullptr);
        ggml_tensor * postops = ggml_add(ctx, routed.down_output, residual);
        REQUIRE(postops != nullptr);
        ggml_build_forward_expand(graph, postops);
        const ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchMatch match;
        if (format == GGML_TYPE_IQ3_XXS) {
            REQUIRE(match_root(imported.graph, routed.gate_output, pair_registry, match));
            const ggml::hrx::Dispatch * pair = find_pair(match);
            REQUIRE(pair != nullptr);
            REQUIRE(pair->bindings.size() == pair_bindings);
        } else {
            REQUIRE(!match_root(imported.graph, routed.gate_output, pair_registry, match));
        }
        ggml::hrx::DispatchMatch plain_match;
        REQUIRE(match_root(imported.graph, routed.gate_output, plain_registry, plain_match));
        REQUIRE(plain_kernel(plain_match) == "loom_libs:ggml_mul_mat_id_f32_f32_wmma");
        ggml::hrx::DispatchMatch postops_match;
        REQUIRE(match_root(imported.graph, routed.down_output, plain_registry, postops_match));
        REQUIRE(plain_kernel(postops_match) == "loom_libs:ggml_mul_mat_id_postops_f32_f32_wmma");
        ggml_free(ctx);
    }

    for (const bool iq3_is_gate : { false, true }) {
        ggml_init_params params = {};
        params.mem_size = 8 * 1024 * 1024;
        params.no_alloc = true;
        ggml_context * ctx = ggml_init(params);
        REQUIRE(ctx != nullptr);
        const ggml_type gate_type = iq3_is_gate ? GGML_TYPE_IQ3_XXS : GGML_TYPE_Q4_K;
        const ggml_type up_type = iq3_is_gate ? GGML_TYPE_Q4_K : GGML_TYPE_IQ3_XXS;
        RoutedMoeGraph routed = build_routed_moe_graph(ctx, GGML_TYPE_Q4_K, false, gate_type, up_type);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        REQUIRE(graph != nullptr);
        ggml_build_forward_expand(graph, routed.output);
        const ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchMatch pair_match;
        REQUIRE(match_root(imported.graph, routed.gate_output, pair_registry, pair_match));
        const ggml::hrx::Dispatch * pair = find_pair(pair_match);
        REQUIRE(pair != nullptr);
        REQUIRE(pair->bindings.size() == pair_bindings);
        ggml_free(ctx);
    }

    ggml_init_params params = {};
    params.mem_size = 8 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    RoutedMoeGraph routed = build_routed_moe_graph(ctx, GGML_TYPE_Q4_K, true);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_tensor * residual = ggml_dup_tensor(ctx, routed.down_output);
    REQUIRE(residual != nullptr);
    ggml_tensor * postops = ggml_add(ctx, routed.down_output, residual);
    REQUIRE(postops != nullptr);
    ggml_build_forward_expand(graph, postops);
    const ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchMatch postops_match;
    REQUIRE(match_root(imported.graph, routed.down_output, plain_registry, postops_match));
    bool found_postops = false;
    for (const ggml::hrx::Dispatch & dispatch : postops_match.dispatches) {
        const std::string name = kernel_name_for_id(dispatch.kernel.kernel_id);
        found_postops |= name.find("postops") != std::string::npos;
    }
    REQUIRE(found_postops);
    ggml_free(ctx);
}

static void run_rmsnorm_support_checks() {
    ggml_backend_hrx_device_context device_context  = {};
    ggml_backend_hrx_context        backend_context = {};
    device_context.architecture                     = "gfx1151";
    backend_context.device                          = &device_context;
    const ggml::hrx::GraphExecutor executor(backend_context);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 1);
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 256);
    REQUIRE(input != nullptr);
    REQUIRE(weight != nullptr);
    ggml_tensor * output = build_rmsnorm_mul_graph(ctx, input, weight);
    ggml_cgraph * graph  = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    const ggml::hrx::GraphSupportResult support = executor.can_execute(*graph);
    REQUIRE(support.supported);
    REQUIRE(support.status.success());

    ggml_tensor * wrong_eps_output = build_rmsnorm_mul_graph(ctx, input, weight, 1.0e-5f);
    ggml_cgraph * wrong_eps_graph  = ggml_new_graph(ctx);
    REQUIRE(wrong_eps_graph != nullptr);
    ggml_build_forward_expand(wrong_eps_graph, wrong_eps_output);
    const ggml::hrx::GraphSupportResult wrong_eps_support = executor.can_execute(*wrong_eps_graph);
    REQUIRE(wrong_eps_support.supported);
    REQUIRE(wrong_eps_support.status.success());
    require_kernel_subsequence(scheduled_kernel_sequence(wrong_eps_graph), { "loom_libs:ggml_rmsnorm_binary_f32" });

    ggml_tensor * standalone_output = ggml_rms_norm(ctx, input, 1.0e-5f);
    REQUIRE(standalone_output != nullptr);
    ggml_cgraph * standalone_graph = ggml_new_graph(ctx);
    REQUIRE(standalone_graph != nullptr);
    ggml_build_forward_expand(standalone_graph, standalone_output);
    const ggml::hrx::GraphSupportResult standalone_support = executor.can_execute(*standalone_graph);
    REQUIRE(standalone_support.supported);
    REQUIRE(standalone_support.status.success());
    require_kernel_subsequence(scheduled_kernel_sequence(standalone_graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_tensor * q8_input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, 1);
    ggml_tensor * q8_rhs    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor * q8_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount);
    REQUIRE(q8_input != nullptr);
    REQUIRE(q8_rhs != nullptr);
    REQUIRE(q8_weight != nullptr);
    ggml_tensor * q8_rms    = ggml_rms_norm(ctx, q8_input, 1.0e-5f);
    ggml_tensor * q8_binary = ggml_add(ctx, q8_rms, q8_rhs);
    ggml_tensor * q8_output = ggml_mul_mat(ctx, q8_weight, q8_binary);
    REQUIRE(q8_output != nullptr);
    ggml_cgraph * q8_graph = ggml_new_graph(ctx);
    REQUIRE(q8_graph != nullptr);
    ggml_build_forward_expand(q8_graph, q8_output);
    require_kernel_subsequence(scheduled_kernel_sequence(q8_graph),
                               { "loom_libs:ggml_rmsnorm_binary_f32",
                                 "loom_libs:ggml_mul_mat_q6_k_packed_token1_f16_wmma" });

    ggml_tensor * wrong_type_input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 256, 1);
    ggml_tensor * wrong_type_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F16, 256);
    REQUIRE(wrong_type_input != nullptr);
    REQUIRE(wrong_type_weight != nullptr);
    ggml_tensor * wrong_type_output = build_rmsnorm_mul_graph(ctx, wrong_type_input, wrong_type_weight);
    ggml_cgraph * wrong_type_graph  = ggml_new_graph(ctx);
    REQUIRE(wrong_type_graph != nullptr);
    ggml_build_forward_expand(wrong_type_graph, wrong_type_output);
    const ggml::hrx::GraphSupportResult wrong_type_support = executor.can_execute(*wrong_type_graph);
    REQUIRE(!wrong_type_support.supported);

    ggml_tensor * wrong_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128);
    REQUIRE(wrong_weight != nullptr);
    ggml_tensor * wrong_weight_output = build_rmsnorm_mul_graph(ctx, input, wrong_weight);
    ggml_cgraph * wrong_weight_graph  = ggml_new_graph(ctx);
    REQUIRE(wrong_weight_graph != nullptr);
    ggml_build_forward_expand(wrong_weight_graph, wrong_weight_output);
    const ggml::hrx::GraphSupportResult wrong_weight_support = executor.can_execute(*wrong_weight_graph);
    REQUIRE(!wrong_weight_support.supported);

    ggml_free(ctx);
}

static void run_rmsnorm_mul_case(int64_t hidden_size, int64_t token_count) {
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(hidden_size * token_count * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
    REQUIRE(input != nullptr);
    REQUIRE(weight != nullptr);
    ggml_tensor * output = build_rmsnorm_mul_graph(ctx, input, weight);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph),
                               { expected_plain_rmsnorm_binary_kernel(hidden_size, token_count) });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> input_data  = make_input(hidden_size, token_count);
    const std::vector<float> weight_data = make_weight(hidden_size);
    const std::vector<float> expected    = rmsnorm_mul_reference(input_data, weight_data, hidden_size, token_count);

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 5.0e-4f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_rmsnorm_binary_add_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t hidden_size = 256;
    constexpr int64_t token_count = 4;
    constexpr float   epsilon     = 1.0e-5f;

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * cpu_rhs   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * hrx_rhs   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, hidden_size);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(cpu_rhs != nullptr);
    REQUIRE(hrx_input != nullptr);
    REQUIRE(hrx_rhs != nullptr);

    ggml_tensor * cpu_rms    = ggml_rms_norm(cpu_ctx, cpu_input, epsilon);
    ggml_tensor * hrx_rms    = ggml_rms_norm(hrx_ctx, hrx_input, epsilon);
    ggml_tensor * cpu_output = ggml_add(cpu_ctx, cpu_rms, cpu_rhs);
    ggml_tensor * hrx_output = ggml_add(hrx_ctx, hrx_rms, hrx_rhs);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input = make_pattern_f32(hidden_size * token_count, 17, 0.02f);
    const std::vector<float> rhs   = make_pattern_f32(hidden_size, 18, 0.03f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_rhs, hrx_backend, hrx_rhs, rhs.data(), rhs.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_post_proj_cpu_reference_case(int64_t token_count, bool normalized_add = false) {
    constexpr int64_t hidden_size = 640;
    constexpr float   epsilon     = 1.0e-6f;
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    struct GraphTensors {
        ggml_tensor * input;
        ggml_tensor * weight;
        ggml_tensor * residual;
        ggml_tensor * raw;
        ggml_tensor * raw_side;
        ggml_tensor * output;
    };

    auto build = [&](ggml_context * ctx) {
        GraphTensors g = {};
        g.input         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, token_count);
        g.weight        = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
        g.residual      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, token_count);
        g.raw           = ggml_add(ctx, g.input, g.residual);
        ggml_tensor * normalized = ggml_rms_norm(ctx, g.raw, epsilon);
        ggml_tensor * scaled     = normalized_add ? ggml_add(ctx, normalized, g.weight) :
                                                   ggml_mul(ctx, normalized, g.weight);
        g.output        = ggml_add(ctx, scaled, g.residual);
        g.raw_side      = ggml_mul(ctx, g.raw, g.residual);
        REQUIRE(g.output != nullptr);
        REQUIRE(g.raw_side != nullptr);
        return g;
    };
    GraphTensors cpu = build(cpu_ctx);
    GraphTensors hrx = build(hrx_ctx);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(cpu_graph, cpu.raw_side);
    ggml_build_forward_expand(hrx_graph, hrx.output);
    ggml_build_forward_expand(hrx_graph, hrx.raw_side);
    // engine#2774: the fused rmsnorm-mul-add has no registration; the norm-scale and the residual add run apart.
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "loom_libs:ggml_rmsnorm_binary_f32", "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    const std::vector<float> input    = make_pattern_f32(hidden_size * token_count, 37, 0.02f);
    const std::vector<float> residual = make_pattern_f32(hidden_size * token_count, 43, 0.04f);
    const std::vector<float> weight   = make_weight(hidden_size);
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.residual, hrx_backend, hrx.residual, residual.data(),
                          residual.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.weight, hrx_backend, hrx.weight, weight.data(),
                          weight.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx.output), get_f32_tensor(cpu_backend, cpu.output), 5.0e-4f);
    require_close(get_f32_tensor(hrx_backend, hrx.raw_side), get_f32_tensor(cpu_backend, cpu.raw_side), 1.0e-5f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_post_proj_matcher_negatives() {
    constexpr int64_t hidden_size = 640;
    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    const ggml::hrx::DispatchRegistry * registry = ggml::hrx::find_dispatch_registry({ "gfx1151" });
    REQUIRE(registry != nullptr);

    for (const int variant : { 0, 1, 2, 3, 4 }) {
        ggml_context * ctx = ggml_init(params);
        REQUIRE(ctx != nullptr);
        ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, 3);
        ggml_tensor * weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
        ggml_tensor * rhs = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, 3);
        ggml_tensor * raw = ggml_add(ctx, input, rhs);
        ggml_tensor * residual = variant == 2 ? ggml_view_2d(ctx, raw, hidden_size, 3, raw->nb[1], 0) :
                                 variant == 3 ? ggml_mul(ctx, raw, rhs) :
                                                rhs;
        ggml_tensor * rms = ggml_rms_norm(ctx, raw, 1.0e-6f);
        ggml_tensor * scaled = variant == 4 ? ggml_add(ctx, rms, weight) : ggml_mul(ctx, rms, weight);
        ggml_tensor * output = ggml_add(ctx, scaled, residual);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        REQUIRE(graph != nullptr);
        ggml_build_forward_expand(graph, output);
        if (variant == 1) {
            ggml_build_forward_expand(graph, ggml_mul(ctx, scaled, rhs));
        }
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        const size_t rms_index = producer_index_for_tensor(imported.graph, rms);
        const size_t raw_index = producer_index_for_tensor(imported.graph, raw);
        ggml::hrx::CommandPlan plan;
        std::vector<bool> covered(imported.graph.nodes().size(), false);
        auto kernel = [&]() {
            ggml::hrx::DispatchMatch match;
            const ggml::hrx::DispatchMatchContext context = {
                imported.graph, &imported.graph.nodes()[rms_index],    rms_index, covered,
                plan,           next_plan_value(imported.graph, plan),
            };
            REQUIRE(registry->match(context, match));
            REQUIRE(match.dispatches.size() == 1);
            const auto & specialization = match.dispatches[0].kernel;
            return kernel_name_for_id(specialization.kernel_id);
        };
        // engine#2774: the fusion-order guard refuses a norm that reads a value the plan has not written yet, so the
        // add that produces `raw` is planned first, as the scheduler would.
        ggml::hrx::DispatchMatch raw_match;
        match_dispatch_at_index(imported.graph, *registry, plan, covered, raw_index, raw_match);
        REQUIRE(kernel() == "loom_libs:ggml_rmsnorm_binary_f32");
        if (variant == 3) {
            REQUIRE(kernel() == "loom_libs:ggml_rmsnorm_binary_f32");
            covered[producer_index_for_tensor(imported.graph, residual)] = true;
        }
        if (variant == 2) {
            const size_t view_index = producer_index_for_tensor(imported.graph, residual);
            covered[view_index] = true;
            const ggml::hrx::Value * raw_value = imported.graph.values().find_tensor(raw);
            const ggml::hrx::Value * residual_value = imported.graph.values().find_tensor(residual);
            REQUIRE(raw_value != nullptr);
            REQUIRE(residual_value != nullptr);
            REQUIRE(raw_value->storage_root == residual_value->storage_root);
        }
        // engine#2774: no registration selects the fused rmsnorm-mul-add, so no variant fuses. If a fusion is
        // registered again, variants 1 (shared scale) and 2 (aliased residual) must still decline it.
        REQUIRE(kernel() == "loom_libs:ggml_rmsnorm_binary_f32");
        ggml_free(ctx);
    }
}

static void run_rmsnorm_gate_cpu_reference_case(int64_t hidden_size,
                                               int64_t head_count,
                                               int64_t token_count,
                                               ggml_unary_op gate_op) {
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t hrx = ggml_backend_hrx_init(0);
    REQUIRE(hrx != nullptr);
    const int64_t elements = hidden_size * head_count * token_count;
    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(elements * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);

    struct Graph {
        ggml_tensor * input;
        ggml_tensor * weight;
        ggml_tensor * gate;
        ggml_tensor * output;
        ggml_cgraph * graph;
    };

    auto build = [&](ggml_context * ctx) {
        Graph g;
        g.input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, hidden_size, head_count, token_count);
        g.weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, hidden_size);
        g.gate = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size * head_count, token_count);
        ggml_tensor * normalized = build_rmsnorm_mul_graph(ctx, g.input, g.weight);
        ggml_tensor * reshaped_gate = ggml_reshape_3d(ctx, g.gate, hidden_size, head_count, token_count);
        g.output = ggml_mul(ctx, normalized, ggml_unary(ctx, reshaped_gate, gate_op));
        g.graph = ggml_new_graph(ctx);
        ggml_build_forward_expand(g.graph, g.output);
        return g;
    };
    Graph a = build(cpu_ctx);
    Graph b = build(hrx_ctx);
    require_kernel_subsequence(scheduled_kernel_sequence(b.graph), { "loom_libs:ggml_rmsnorm_gate_f32_f16" });
    ggml_backend_buffer_t a_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    ggml_backend_buffer_t b_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx);
    REQUIRE(a_buffer != nullptr && b_buffer != nullptr);
    const auto input = make_pattern_f32(elements, 23, 0.05f);
    const auto weight = make_pattern_f32(hidden_size, 11, 0.075f);
    const auto gate = make_pattern_f32(elements, 29, 0.125f);
    set_tensor_pair_bytes(cpu, a.input, hrx, b.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu, a.weight, hrx, b.weight, weight.data(), weight.size() * sizeof(float));
    set_tensor_pair_bytes(cpu, a.gate, hrx, b.gate, gate.data(), gate.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, a.graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx, b.graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu);
    ggml_backend_synchronize(hrx);
    const auto actual = get_f32_tensor(hrx, b.output);
    const auto cpu_output = get_f32_tensor(cpu, a.output);
    if (gate_op == GGML_UNARY_OP_GELU) {
        // The CPU GELU route uses an F16 lookup table. Keep the tighter HRX
        // check against the defining function instead of inheriting its rounding.
        auto expected = rmsnorm_mul_reference(input, weight, hidden_size, head_count * token_count);
        for (size_t i = 0; i < expected.size(); ++i) {
            const double x = gate[i];
            const double gelu = 0.5 * x * (1.0 + std::tanh(0.7978845608028654 * x * (1.0 + 0.044715 * x * x)));
            expected[i] *= static_cast<float>(gelu);
        }
        require_close(actual, expected, 2.0e-5f);
        require_close(cpu_output, expected, 2.0e-5f, 5.0e-4f);
    } else {
        require_close(actual, cpu_output, 2.0e-5f);
    }

    ggml_backend_buffer_free(a_buffer);
    ggml_backend_buffer_free(b_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu);
    ggml_backend_free(hrx);
}

static void run_rmsnorm_cpu_reference_case(int64_t hidden_size = 256,
                                           int64_t token_count = 4,
                                           float   epsilon     = 1.0e-5f) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(hidden_size * token_count * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(hrx_input != nullptr);

    ggml_tensor * cpu_output = ggml_rms_norm(cpu_ctx, cpu_input, epsilon);
    ggml_tensor * hrx_output = ggml_rms_norm(hrx_ctx, hrx_input, epsilon);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_f32" });
    // engine#3382: the kernel takes token_count as a workload argument, so one program serves any token count.
    REQUIRE(scheduled_kernel_specialization(hrx_graph, "loom_libs:ggml_rmsnorm_f32").workload_specialization ==
            ggml::hrx::WorkloadSpecialization::Dynamic);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input    = make_pattern_f32(hidden_size * token_count, 19, 0.02f);
    const std::vector<float> expected = rmsnorm_reference(input, hidden_size, token_count, epsilon);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(cpu_backend, cpu_output), expected, 5.0e-4f);
    require_close(get_f32_tensor(hrx_backend, hrx_output), expected, 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_strided_rmsnorm_cpu_reference_case(int64_t token_count) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t hidden_size  = 256;
    constexpr int64_t input_stride = 512;
    constexpr float   epsilon      = 1.0e-5f;
    constexpr size_t  input_offset = 4 * sizeof(float);
    const size_t      storage_elements =
        input_offset / sizeof(float) + static_cast<size_t>((token_count - 1) * input_stride + hidden_size);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_storage = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * cpu_input =
        ggml_view_2d(cpu_ctx, cpu_storage, hidden_size, token_count, input_stride * sizeof(float), input_offset);
    ggml_tensor * cpu_output  = ggml_rms_norm(cpu_ctx, cpu_input, epsilon);
    ggml_tensor * hrx_storage = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * hrx_input =
        ggml_view_2d(hrx_ctx, hrx_storage, hidden_size, token_count, input_stride * sizeof(float), input_offset);
    ggml_tensor * hrx_output = ggml_rms_norm(hrx_ctx, hrx_input, epsilon);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> rows = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 53, 0.015f);
    std::vector<float>       storage(storage_elements, -19.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        std::memcpy(storage.data() + input_offset / sizeof(float) + static_cast<size_t>(token * input_stride),
                    rows.data() + static_cast<size_t>(token * hidden_size),
                    static_cast<size_t>(hidden_size) * sizeof(float));
    }
    const std::vector<float> expected = rmsnorm_reference(rows, hidden_size, token_count, epsilon);
    set_tensor_pair_bytes(cpu_backend, cpu_storage, hrx_backend, hrx_storage, storage.data(),
                          storage.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(cpu_backend, cpu_output), expected, 5.0e-4f);
    require_close(get_f32_tensor(hrx_backend, hrx_output), expected, 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_strided_rmsnorm_binary_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t hidden_size  = 256;
    constexpr int64_t token_count  = 64;
    constexpr int64_t input_stride = 288;
    constexpr float   epsilon      = 1.0e-5f;
    const size_t      storage_elements = static_cast<size_t>((token_count - 1) * input_stride + hidden_size);

    ggml_init_params params = {};
    params.mem_size         = 2 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_storage = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * cpu_input =
        ggml_view_2d(cpu_ctx, cpu_storage, hidden_size, token_count, input_stride * sizeof(float), 0);
    ggml_tensor * cpu_scale   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * cpu_output  = ggml_mul(cpu_ctx, ggml_rms_norm(cpu_ctx, cpu_input, epsilon), cpu_scale);
    ggml_tensor * hrx_storage = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * hrx_input =
        ggml_view_2d(hrx_ctx, hrx_storage, hidden_size, token_count, input_stride * sizeof(float), 0);
    ggml_tensor * hrx_scale  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * hrx_output = ggml_mul(hrx_ctx, ggml_rms_norm(hrx_ctx, hrx_input, epsilon), hrx_scale);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    // engine#2774: the strided rmsnorm-binary has no registration; the norm and the broadcast binary run apart.
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "loom_libs:ggml_rmsnorm_f32", "loom_libs:ggml_binary_bc_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> rows  = make_pattern_f32(hidden_size * token_count, 54, 0.015f);
    const std::vector<float> scale = make_pattern_f32(hidden_size, 55, 0.03f);
    std::vector<float>       storage(storage_elements, -19.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        std::memcpy(storage.data() + static_cast<size_t>(token * input_stride),
                    rows.data() + static_cast<size_t>(token * hidden_size),
                    static_cast<size_t>(hidden_size) * sizeof(float));
    }
    set_tensor_pair_bytes(cpu_backend, cpu_storage, hrx_backend, hrx_storage, storage.data(),
                          storage.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_scale, hrx_backend, hrx_scale, scale.data(), scale.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_strided_cont_cpu_reference_case(int64_t token_count) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t width        = 64;
    constexpr int64_t row_count    = 40;
    constexpr int64_t token_stride = 4096;
    constexpr size_t  view_offset  = 8 * sizeof(float);
    const size_t      storage_elements =
        view_offset / sizeof(float) + static_cast<size_t>((token_count - 1) * token_stride + width * row_count);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_storage = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * cpu_view    = ggml_view_3d(cpu_ctx, cpu_storage, width, row_count, token_count, width * sizeof(float),
                                             token_stride * sizeof(float), view_offset);
    ggml_tensor * cpu_output  = ggml_cont(cpu_ctx, cpu_view);
    ggml_tensor * hrx_storage = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
    ggml_tensor * hrx_view    = ggml_view_3d(hrx_ctx, hrx_storage, width, row_count, token_count, width * sizeof(float),
                                             token_stride * sizeof(float), view_offset);
    ggml_tensor * hrx_output  = ggml_cont(hrx_ctx, hrx_view);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_copy_strided_source_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> rows = make_pattern_f32(static_cast<size_t>(width * row_count * token_count), 59, 0.01f);
    std::vector<float>       storage(storage_elements, -37.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        std::memcpy(storage.data() + view_offset / sizeof(float) + static_cast<size_t>(token * token_stride),
                    rows.data() + static_cast<size_t>(token * width * row_count),
                    static_cast<size_t>(width * row_count) * sizeof(float));
    }
    set_tensor_pair_bytes(cpu_backend, cpu_storage, hrx_backend, hrx_storage, storage.data(),
                          storage.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(cpu_backend, cpu_output), rows, 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_output), rows, 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_rmsnorm_mul_cpu_reference_case(int64_t hidden_size,
                                               int64_t token_count,
                                               float   epsilon,
                                               bool    adversarial = false) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(hidden_size * token_count * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * cpu_weight = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, hidden_size);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor * hrx_weight = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, hidden_size);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(cpu_weight != nullptr);
    REQUIRE(hrx_input != nullptr);
    REQUIRE(hrx_weight != nullptr);

    ggml_tensor * cpu_output = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_weight, epsilon);
    ggml_tensor * hrx_output = build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_weight, epsilon);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { expected_plain_rmsnorm_binary_kernel(hidden_size, token_count) });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    std::vector<float> input = make_pattern_f32(hidden_size * token_count, 23, 0.02f);
    if (adversarial) {
        for (size_t i = 0; i < input.size(); ++i) {
            switch (i % 8) {
                case 0: input[i] = 0.0f; break;
                case 1: input[i] = 1.0e-6f; break;
                case 2: input[i] = -1.0e-6f; break;
                case 3: input[i] = 8.0f; break;
                case 4: input[i] = -8.0f; break;
                case 5: input[i] = 0.125f; break;
                case 6: input[i] = -0.25f; break;
                default: input[i] = 1.5f; break;
            }
        }
    }
    const std::vector<float> weight = make_weight(hidden_size);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(),
                          weight.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_scaled_rmsnorm_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(hrx_input != nullptr);

    ggml_tensor * cpu_output = ggml_rms_norm(cpu_ctx, cpu_input, kGemmaRmsNormEps);
    ggml_tensor * hrx_output = ggml_rms_norm(hrx_ctx, hrx_input, kGemmaRmsNormEps);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input = make_gemma_scaled_embedding_input(kGemmaHiddenSize, kGemmaPromptTokenCount);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gemma_scaled_rmsnorm_mul_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * cpu_weight = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, kGemmaHiddenSize);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * hrx_weight = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, kGemmaHiddenSize);
    REQUIRE(cpu_input != nullptr);
    REQUIRE(cpu_weight != nullptr);
    REQUIRE(hrx_input != nullptr);
    REQUIRE(hrx_weight != nullptr);

    ggml_tensor * cpu_output = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_weight, kGemmaRmsNormEps);
    ggml_tensor * hrx_output = build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_weight, kGemmaRmsNormEps);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rmsnorm_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input  = make_gemma_scaled_embedding_input(kGemmaHiddenSize, kGemmaPromptTokenCount);
    const std::vector<float> weight = make_weight(kGemmaHiddenSize);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(),
                          weight.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_scheduled_hrx_scale_rmsnorm_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu_backend = init_cpu_backend();
    REQUIRE(hrx_backend != nullptr);

    ggml_backend_t       backends[] = { hrx_backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    REQUIRE(sched != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(input != nullptr);
    ggml_backend_sched_set_tensor_backend(sched, input, hrx_backend);

    ggml_tensor * scaled = ggml_scale(ctx, input, std::sqrt(static_cast<float>(kGemmaHiddenSize)));
    ggml_tensor * output = ggml_rms_norm(ctx, scaled, kGemmaRmsNormEps);
    REQUIRE(scaled != nullptr);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    const ggml::hrx::KernelSpecialization scale_specialization =
        scheduled_kernel_specialization(graph, "loom_libs:ggml_scale_f32");
    // engine#3382: the kernel takes element_count as a workload argument, so one program serves any count.
    REQUIRE(scale_specialization.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);

    REQUIRE(ggml_backend_sched_alloc_graph(sched, graph));
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, scaled) == hrx_backend);
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, output) == hrx_backend);

    const std::vector<float> input_data =
        make_pattern_f32(static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount), 31, 0.0005f);
    std::vector<float> scaled_input    = input_data;
    const float        embedding_scale = std::sqrt(static_cast<float>(kGemmaHiddenSize));
    for (float & value : scaled_input) {
        value *= embedding_scale;
    }
    const std::vector<float> expected =
        rmsnorm_reference(scaled_input, kGemmaHiddenSize, kGemmaPromptTokenCount, kGemmaRmsNormEps);

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    REQUIRE(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_synchronize(sched);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    require_close(actual, expected, 5.0e-4f);

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(hrx_backend);
    ggml_backend_free(cpu_backend);
}

static void run_scheduled_hrx_rmsnorm_scale_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu_backend = init_cpu_backend();
    REQUIRE(hrx_backend != nullptr);

    ggml_backend_t       backends[] = { hrx_backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    REQUIRE(sched != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(input != nullptr);
    ggml_backend_sched_set_tensor_backend(sched, input, hrx_backend);

    ggml_tensor * normalized = ggml_rms_norm(ctx, input, kGemmaRmsNormEps);
    ggml_tensor * output     = ggml_scale(ctx, normalized, 0.5f);
    REQUIRE(normalized != nullptr);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    REQUIRE(ggml_backend_sched_alloc_graph(sched, graph));
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, normalized) == hrx_backend);
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, output) == hrx_backend);

    const std::vector<float> input_data =
        make_pattern_f32(static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount), 37, 0.0005f);
    std::vector<float> expected =
        rmsnorm_reference(input_data, kGemmaHiddenSize, kGemmaPromptTokenCount, kGemmaRmsNormEps);
    for (float & value : expected) {
        value *= 0.5f;
    }

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    REQUIRE(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_synchronize(sched);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    require_close(actual, expected, 5.0e-4f);

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(hrx_backend);
    ggml_backend_free(cpu_backend);
}

static void run_scheduled_hrx_rmsnorm_view_scale_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu_backend = init_cpu_backend();
    REQUIRE(hrx_backend != nullptr);

    ggml_backend_t       backends[] = { hrx_backend, cpu_backend };
    ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    REQUIRE(sched != nullptr);

    ggml_init_params params = {};
    params.mem_size = static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount * sizeof(float) * 8 + 1024 * 1024);
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kGemmaHiddenSize, kGemmaPromptTokenCount);
    REQUIRE(input != nullptr);
    ggml_backend_sched_set_tensor_backend(sched, input, hrx_backend);

    ggml_tensor * normalized = ggml_rms_norm(ctx, input, kGemmaRmsNormEps);
    ggml_tensor * view       = ggml_reshape_2d(ctx, normalized, kGemmaHiddenSize, kGemmaPromptTokenCount);
    ggml_tensor * output     = ggml_scale(ctx, view, 0.25f);
    REQUIRE(normalized != nullptr);
    REQUIRE(view != nullptr);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    REQUIRE(ggml_backend_sched_alloc_graph(sched, graph));
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, normalized) == hrx_backend);
    REQUIRE(ggml_backend_sched_get_tensor_backend(sched, output) == hrx_backend);

    const std::vector<float> input_data =
        make_pattern_f32(static_cast<size_t>(kGemmaHiddenSize * kGemmaPromptTokenCount), 41, 0.0005f);
    std::vector<float> expected =
        rmsnorm_reference(input_data, kGemmaHiddenSize, kGemmaPromptTokenCount, kGemmaRmsNormEps);
    for (float & value : expected) {
        value *= 0.25f;
    }

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    REQUIRE(ggml_backend_sched_graph_compute(sched, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_sched_synchronize(sched);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    require_close(actual, expected, 5.0e-4f);

    ggml_free(ctx);
    ggml_backend_sched_free(sched);
    ggml_backend_free(hrx_backend);
    ggml_backend_free(cpu_backend);
}

static void run_external_view_input_rmsnorm_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    static constexpr int64_t kHeadSize  = 256;
    static constexpr int64_t kHeadCount = 16;
    const int64_t            row_count  = kHeadCount * kGemmaPromptTokenCount;

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(kHeadSize * row_count * sizeof(float) * 4 + 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * root = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kHeadSize, kHeadCount, kGemmaPromptTokenCount, 1);
    REQUIRE(root != nullptr);
    ggml_tensor * input_view = ggml_view_4d(ctx, root, kHeadSize, kHeadCount, kGemmaPromptTokenCount, 1, root->nb[1],
                                            root->nb[2], root->nb[3], 0);
    REQUIRE(input_view != nullptr);
    ggml_tensor * output = ggml_rms_norm(ctx, input_view, kGemmaRmsNormEps);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    output->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_graph_add_node(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_rmsnorm_f32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> input    = make_pattern_f32(static_cast<size_t>(kHeadSize * row_count), 29, 0.0025f);
    const std::vector<float> expected = rmsnorm_reference(input, kHeadSize, row_count, kGemmaRmsNormEps);

    ggml_backend_tensor_set(root, input.data(), 0, input.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, output), expected, 5.0e-4f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(hrx_backend);
}

static void run_split_local_view_alias_import_case() {
    static constexpr int64_t kHeadSize       = 256;
    static constexpr int64_t kKeyValueHeads  = 8;
    static constexpr int64_t kKeyValueHidden = kHeadSize * kKeyValueHeads;
    static constexpr int64_t kRootHeads      = kKeyValueHeads + 1;
    const size_t             split_offset    = static_cast<size_t>(kHeadSize * sizeof(float));

    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size =
        static_cast<size_t>(kHeadSize * kRootHeads * kGemmaPromptTokenCount * sizeof(float) * 4 + 1024 * 1024);
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * root = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kHeadSize, kRootHeads, kGemmaPromptTokenCount, 1);
    REQUIRE(root != nullptr);
    ggml_tensor * split_input = ggml_view_4d(ctx, root, kHeadSize, kKeyValueHeads, kGemmaPromptTokenCount, 1,
                                             root->nb[1], root->nb[2], root->nb[3], split_offset);
    REQUIRE(split_input != nullptr);
    ggml_tensor * flattened =
        ggml_view_2d(ctx, split_input, kKeyValueHidden, kGemmaPromptTokenCount, split_input->nb[2], 0);
    REQUIRE(flattened != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    flattened->flags |= GGML_TENSOR_FLAG_COMPUTE;
    ggml_graph_add_node(graph, flattened);

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    REQUIRE(imported.graph.nodes().size() == 1);
    REQUIRE(ggml::hrx::is_layout_alias_node(imported.graph, imported.graph.nodes().front()));

    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    REQUIRE(scheduler.plan().dispatches.empty());

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const size_t             root_element_count = static_cast<size_t>(kHeadSize * kRootHeads * kGemmaPromptTokenCount);
    const std::vector<float> root_data          = make_pattern_f32(root_element_count, 37, 0.001f);
    ggml_backend_tensor_set(root, root_data.data(), 0, root_data.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);

    std::vector<float> actual(static_cast<size_t>(kKeyValueHidden * kGemmaPromptTokenCount));
    ggml_backend_tensor_get(flattened, actual.data(), 0, actual.size() * sizeof(float));
    const float * expected = root_data.data() + split_offset / sizeof(float);
    require_close(actual, std::vector<float>(expected, expected + actual.size()), 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(hrx_backend);
}

static void run_router_projection_case(int64_t token_count) {
    static constexpr int64_t kHiddenSize  = 2048;
    static constexpr int64_t kExpertCount = 128;

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(
        (kHiddenSize * token_count + kHiddenSize * kExpertCount + kExpertCount * token_count) * sizeof(float) * 4 +
        1024 * 1024);
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHiddenSize, kExpertCount);
    ggml_tensor * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kHiddenSize, token_count);
    REQUIRE(weight != nullptr);
    REQUIRE(input != nullptr);
    ggml_tensor * output = ggml_mul_mat(ctx, weight, input);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph),
                               { "qwen3_moe:qwen3_moe_router_projection_f32_four_row_wave32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> input_data  = make_router_input(kHiddenSize, token_count);
    const std::vector<float> weight_data = make_router_weight(kHiddenSize, kExpertCount);
    const std::vector<float> expected =
        router_projection_reference(input_data, weight_data, kHiddenSize, kExpertCount, token_count);

    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 1.0e-2f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_imported_native_weight_case() {
    static constexpr int64_t kInputSize  = 2048;
    static constexpr int64_t kOutputSize = 128;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(backend->context);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInputSize, kOutputSize);
    ggml_tensor * weight_alias = ggml_view_2d(ctx, weight, kInputSize, kOutputSize, weight->nb[1], 0);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * output = ggml_mul_mat(ctx, weight_alias, input);
    ggml_tensor * reshaped_weight = ggml_view_2d(
        ctx, weight, kInputSize / 2, kOutputSize * 2, kInputSize / 2 * sizeof(float), 0);
    ggml_tensor * reshaped_input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kInputSize / 2, 1);
    ggml_tensor * reshaped_output = ggml_mul_mat(ctx, reshaped_weight, reshaped_input);
    REQUIRE(output != nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    graph->uid = 950001;
    ggml_cgraph * reshaped_graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(reshaped_graph, reshaped_output);
    reshaped_graph->uid = 950002;

    std::vector<float> weight_data = make_router_weight(kInputSize, kOutputSize);
    const std::vector<float> input_data = make_router_input(kInputSize, 1);
    const std::vector<float> expected =
        router_projection_reference(input_data, weight_data, kInputSize, kOutputSize, 1);
    const auto reshaped_input_data = make_router_input(kInputSize / 2, 1);
    const auto reshaped_expected = router_projection_reference(
        reshaped_input_data, weight_data, kInputSize / 2, kOutputSize * 2, 1);
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), weight_data.data(), weight_data.size() * sizeof(float),
        weight_data.size() * sizeof(float));
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, weight, weight_data.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t transient = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(transient != nullptr);
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(reshaped_input, reshaped_input_data.data(), 0, reshaped_input_data.size() * sizeof(float));

    ggml_backend_hrx_retained_region region = {};
    REQUIRE(ggml_backend_hrx_get_retained_region(weight, region));
    REQUIRE(region.offset == 0);
    ggml_backend_hrx_retained_region alias_region = {};
    REQUIRE(ggml_backend_hrx_get_retained_region(weight_alias, alias_region));
    REQUIRE(alias_region.identity == region.identity);
    REQUIRE(alias_region.offset == region.offset);
    REQUIRE(alias_region.length == region.length);
    const auto before = backend_state->host_weights.stats();
    for (int run = 0; run < 2; ++run) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        std::vector<float> actual(expected.size());
        ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
        require_close(actual, expected, 1.0e-2f);
    }
    // Graph geometry changes how the same native bytes are interpreted, not their resident representation.
    for (int run = 0; run < 2; ++run) {
        REQUIRE(ggml_backend_graph_compute(backend, reshaped_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, reshaped_output), reshaped_expected, 1.0e-2f);
    }
    const auto after = backend_state->host_weights.stats();
    REQUIRE(after.misses == before.misses + 1);
    REQUIRE(after.allocation_count == before.allocation_count + 1);
    ggml_backend_hrx_cache_stats cache = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &cache));
    REQUIRE(cache.prepared_program_hits >= 1);
    std::vector<float> readback(weight_data.size());
    ggml_backend_tensor_get(weight, readback.data(), 0, readback.size() * sizeof(float));
    REQUIRE(readback == weight_data);

    ggml_backend_buffer_free(transient);
    ggml_backend_buffer_free(imported);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_mutable_host_input_after_writeback_case(bool hrx_host) {
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(backend->context);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    constexpr int64_t count = 128;
    // engine#3402: the writer's result lives in host memory and is NOT a graph input of the writer. A graph input is
    // never written back to the caller's tensor (fork b4e751594), so an in-place write on the input no longer defers
    // a writeback; a host-bound output does. The reader reads the same host bytes through its own leaf.
    ggml_tensor * source = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, count);
    ggml_tensor * written = ggml_scale(ctx, source, 1.0f);
    ggml_tensor * input = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, count);
    ggml_tensor * output = ggml_scale(ctx, input, 2.0f);
    ggml_cgraph * writer = ggml_new_graph(ctx);
    ggml_cgraph * reader = ggml_new_graph(ctx);
    REQUIRE(written != nullptr);
    REQUIRE(output != nullptr);
    REQUIRE(writer != nullptr);
    REQUIRE(reader != nullptr);
    ggml_build_forward_expand(writer, written);
    ggml_build_forward_expand(reader, output);
    writer->uid = 950011;
    reader->uid = 950012;

    ggml_backend_buffer_type_t host_type = hrx_host ?
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)) : ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_t host = ggml_backend_buft_alloc_buffer(host_type, ggml_nbytes(input));
    REQUIRE(host != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(host, written, ggml_backend_buffer_get_base(host)) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(host, input, ggml_backend_buffer_get_base(host)) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_t device = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(device != nullptr);

    const std::vector<float> previous = make_pattern_f32(count, 21, 0.01f);
    const std::vector<float> current = make_pattern_f32(count, 42, 0.03f);
    std::vector<float> expected = current;
    for (float & value : expected) {
        value *= 2.0f;
    }
    ggml_backend_hrx_cache_stats cold = {};
    for (int run = 0; run < 2; ++run) {
        ggml_backend_tensor_set(source, previous.data(), 0, ggml_nbytes(source));
        hrx_timeline_point_t before_writer = {};
        REQUIRE(!ggml::hrx::take_status(hrx_stream_get_timeline_position(backend_state->stream, &before_writer)));
        REQUIRE(ggml_backend_graph_compute_async(backend, writer) == GGML_STATUS_SUCCESS);
        // engine#3402: the writer stages a host download (it writes a host-bound output that is not one of its
        // inputs), and since fork 1c1153316 (engine#1251) that writeback is published BEFORE the compute returns, so
        // a CPU split reading the same host tensor next sees it. Nothing is left pending, and the host bytes already
        // hold the writer's result.
        REQUIRE(!backend_state->graph_replay_state.has_pending_host_writebacks());
        {
            std::vector<float> published(count);
            std::memcpy(published.data(), written->data, ggml_nbytes(written));
            require_close(published, previous, 0.0f);
        }
        hrx_timeline_point_t after_writer = {};
        REQUIRE(!ggml::hrx::take_status(hrx_stream_get_timeline_position(backend_state->stream, &after_writer)));
        const char * replay_setting = std::getenv("GGML_HRX_DISABLE_GRAPH_REPLAY");
        const bool replay_enabled = replay_setting == nullptr || replay_setting[0] == '0';
        if (replay_enabled) {
            // The recorded launch advances once; the queued host-download tail must advance again.
            REQUIRE(after_writer.value >= before_writer.value + 2);
        }
        REQUIRE(!ggml::hrx::take_status(hrx_stream_synchronize(backend_state->stream)));
        REQUIRE(!backend_state->graph_replay_state.has_pending_host_writebacks());
        // Qwen's metadata initialization writes staged inputs; the next microbatch supplies new host values.
        ggml_backend_tensor_set(input, current.data(), 0, ggml_nbytes(input));
        REQUIRE(ggml_backend_graph_compute_async(backend, reader) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, output), expected, 1.0e-6f);
        if (run == 0) {
            REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &cold));
        } else {
            ggml_backend_hrx_cache_stats warm = {};
            REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &warm));
            REQUIRE(warm.graph_program_builds == cold.graph_program_builds);
            REQUIRE(warm.prepared_program_builds == cold.prepared_program_builds);
            REQUIRE(warm.prepared_program_hits >= cold.prepared_program_hits + 2);
        }
    }

    ggml_backend_buffer_free(device);
    ggml_backend_buffer_free(host);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

enum class PackedWeightSourceKind { Imported, CpuHost, HrxHost, CoherentSubregion };

// engine#3389: the weighted graphs here are one-token Q6_K decodes. Q6_K is the type whose one token asks for the
// packed rows on both routes (a 2..8-token batch is served stored, dispatch-kquant-decode.cpp:210-235).
static void run_weight_persistence_sequence_case() {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu != nullptr && backend != nullptr);
    auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q6_K, input_size, output_size);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q6_K, input_size, output_size);
    ggml_tensor * cpu_second_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q6_K, input_size, output_size);
    ggml_tensor * hrx_second_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q6_K, input_size, output_size);
    ggml_tensor * cpu_third_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q6_K, input_size, output_size);
    ggml_tensor * hrx_third_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q6_K, input_size, output_size);
    ggml_tensor * cpu_ids = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * hrx_ids = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, 1);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, 1);
    ggml_tensor * cpu_rows = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * cpu_second_rows = ggml_get_rows(cpu_ctx, cpu_second_weight, cpu_ids);
    ggml_tensor * cpu_third_rows = ggml_get_rows(cpu_ctx, cpu_third_weight, cpu_ids);
    ggml_tensor * cpu_matmul = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * cpu_third_matmul = ggml_mul_mat(cpu_ctx, cpu_third_weight, cpu_input);
    ggml_tensor * cpu_no_weight_output = ggml_add(cpu_ctx, cpu_input, cpu_input);
    ggml_cgraph * cpu_native = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_packed = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_third_packed = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_second_native = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_no_weight = ggml_new_graph(cpu_ctx);
    ggml_build_forward_expand(cpu_native, cpu_rows);
    ggml_build_forward_expand(cpu_packed, cpu_matmul);
    ggml_build_forward_expand(cpu_third_packed, cpu_third_matmul);
    ggml_build_forward_expand(cpu_second_native, cpu_second_rows);
    ggml_build_forward_expand(cpu_no_weight, cpu_no_weight_output);
    ggml_cgraph * cpu_two_weights = ggml_new_graph(cpu_ctx);
    ggml_build_forward_expand(cpu_two_weights, cpu_rows);
    ggml_build_forward_expand(cpu_two_weights, cpu_third_rows);

    ggml_tensor * hrx_rows = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_matmul = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_third_matmul = ggml_mul_mat(hrx_ctx, hrx_third_weight, hrx_input);
    ggml_tensor * hrx_rows_structural = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_matmul_structural = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_second_rows = ggml_get_rows(hrx_ctx, hrx_second_weight, hrx_ids);
    ggml_tensor * hrx_third_rows = ggml_get_rows(hrx_ctx, hrx_third_weight, hrx_ids);
    ggml_tensor * hrx_two_first = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_two_second = ggml_get_rows(hrx_ctx, hrx_third_weight, hrx_ids);
    ggml_tensor * hrx_no_weight_output = ggml_add(hrx_ctx, hrx_input, hrx_input);
    ggml_cgraph * hrx_native = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_packed = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_third_packed = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_native_structural = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_packed_structural = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_second_native = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_empty = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_no_weight = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_two_weights = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_two_weights_structural = ggml_new_graph(hrx_ctx);
    ggml_build_forward_expand(hrx_native, hrx_rows);
    ggml_build_forward_expand(hrx_packed, hrx_matmul);
    ggml_build_forward_expand(hrx_third_packed, hrx_third_matmul);
    ggml_build_forward_expand(hrx_native_structural, hrx_rows_structural);
    ggml_build_forward_expand(hrx_packed_structural, hrx_matmul_structural);
    ggml_build_forward_expand(hrx_second_native, hrx_second_rows);
    ggml_build_forward_expand(hrx_no_weight, hrx_no_weight_output);
    ggml_build_forward_expand(hrx_two_weights, hrx_rows);
    ggml_build_forward_expand(hrx_two_weights, hrx_third_rows);
    ggml_build_forward_expand(hrx_two_weights_structural, hrx_two_first);
    ggml_build_forward_expand(hrx_two_weights_structural, hrx_two_second);
    hrx_native->uid = 951061;
    hrx_packed->uid = 951062;
    hrx_third_packed->uid = 951069;
    hrx_native_structural->uid = 951063;
    hrx_packed_structural->uid = 951064;
    hrx_second_native->uid = 951067;
    hrx_no_weight->uid = 951068;
    hrx_two_weights->uid = 951065;
    hrx_two_weights_structural->uid = 951066;

    std::vector<uint8_t> weight = make_matmul_weight_bytes(GGML_TYPE_Q6_K, input_size, output_size, 11);
    std::vector<uint8_t> second_weight = make_matmul_weight_bytes(GGML_TYPE_Q6_K, input_size, output_size, 23);
    std::vector<uint8_t> source_storage(weight.size() + second_weight.size());
    std::copy(weight.begin(), weight.end(), source_storage.begin());
    std::copy(second_weight.begin(), second_weight.end(), source_storage.begin() + weight.size());
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), source_storage.data(), source_storage.size(), source_storage.size());
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, source_storage.data()) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_second_weight, source_storage.data() + weight.size()) ==
            GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    std::vector<uint8_t> third_weight = make_matmul_weight_bytes(GGML_TYPE_Q6_K, input_size, output_size, 47);
    ggml_backend_buffer_t third_imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), third_weight.data(), third_weight.size(), third_weight.size());
    REQUIRE(third_imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(third_imported, hrx_third_weight, third_weight.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(third_imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t cpu_tensors = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    ggml_backend_buffer_t hrx_tensors = ggml_backend_alloc_ctx_tensors(hrx_ctx, backend);
    REQUIRE(cpu_tensors != nullptr && hrx_tensors != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    ggml_backend_tensor_set(cpu_second_weight, second_weight.data(), 0, second_weight.size());
    ggml_backend_tensor_set(cpu_third_weight, third_weight.data(), 0, third_weight.size());
    const std::array<int32_t, 3> ids = { 0, 1, 63 };
    set_tensor_pair_bytes(cpu, cpu_ids, backend, hrx_ids, ids.data(), sizeof(ids));
    const std::vector<float> input = make_pattern_f32(input_size, 17, 0.01f);
    set_tensor_pair_bytes(cpu, cpu_input, backend, hrx_input, input.data(), input.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_native) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_packed) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_third_packed) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_second_native) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_no_weight) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_two_weights) == GGML_STATUS_SUCCESS);
    const std::vector<float> expected_native = get_f32_tensor(cpu, cpu_rows);
    const std::vector<float> expected_packed = get_f32_tensor(cpu, cpu_matmul);
    const std::vector<float> expected_third_packed = get_f32_tensor(cpu, cpu_third_matmul);
    const std::vector<float> expected_second = get_f32_tensor(cpu, cpu_second_rows);
    const std::vector<float> expected_third = get_f32_tensor(cpu, cpu_third_rows);
    const std::vector<float> expected_no_weight = get_f32_tensor(cpu, cpu_no_weight_output);
    float source_gap = 0.0f;
    for (size_t index = 0; index < expected_native.size(); ++index) {
        source_gap = std::max(source_gap, std::fabs(expected_native[index] - expected_second[index]));
    }
    REQUIRE(source_gap > 0.1f);
    REQUIRE(std::any_of(expected_packed.begin(), expected_packed.end(),
                        [](float value) { return std::fabs(value) > 0.1f; }));

    auto execute = [&](ggml_cgraph * graph, ggml_tensor * output, const std::vector<float> & expected,
                       size_t live_allocations) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, output), expected, 2.0e-2f, 3.0e-2f);
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &stats));
        REQUIRE(stats.weight_live_allocations == live_allocations);
        return stats;
    };
    const auto native_first = execute(hrx_native, hrx_rows, expected_native, 1);
    REQUIRE(native_first.weight_materializations == 1);
    REQUIRE(native_first.weight_duplicate_warnings == 0);
    const auto packed_first = execute(hrx_packed, hrx_matmul, expected_packed, 2);
    REQUIRE(packed_first.weight_materializations == 2);
    REQUIRE(packed_first.weight_live_bytes == 2 * weight.size());
    REQUIRE(packed_first.weight_duplicate_warnings == 1);
    for (int cycle = 0; cycle < 3; ++cycle) {
        const auto native = execute(hrx_native, hrx_rows, expected_native, 2);
        const auto packed = execute(hrx_packed, hrx_matmul, expected_packed, 2);
        for (const auto & warm : { native, packed }) {
            REQUIRE(warm.weight_materializations == packed_first.weight_materializations);
            REQUIRE(warm.weight_uploaded_bytes == packed_first.weight_uploaded_bytes);
            REQUIRE(warm.weight_duplicate_warnings == packed_first.weight_duplicate_warnings);
            REQUIRE(warm.prepared_program_builds == packed_first.prepared_program_builds);
            REQUIRE(warm.prepared_program_hits > packed_first.prepared_program_hits);
        }
    }
    const bool replay_disabled = ggml::hrx::graph_replay_disabled_by_environment();
    const auto recorded_native = ggml::hrx::GraphExecutor(*state).execute(*hrx_native);
    REQUIRE(recorded_native.success());
    REQUIRE(recorded_native.graph_replay_event == (replay_disabled ? ggml::hrx::HrxGraphReplayEvent::Disabled :
                                                     ggml::hrx::HrxGraphReplayEvent::Hit));
    ggml_backend_synchronize(backend);

    const auto structural_before = state->prepared_programs.stats();
    execute(hrx_native_structural, hrx_rows_structural, expected_native, 2);
    execute(hrx_packed_structural, hrx_matmul_structural, expected_packed, 2);
    const auto structural_return = execute(hrx_native_structural, hrx_rows_structural, expected_native, 2);
    REQUIRE(structural_return.weight_materializations == packed_first.weight_materializations);
    REQUIRE(structural_return.weight_uploaded_bytes == packed_first.weight_uploaded_bytes);
    REQUIRE(state->prepared_programs.stats().builds > structural_before.builds);
    const auto distinct_second = execute(hrx_second_native, hrx_second_rows, expected_second, 3);
    REQUIRE(distinct_second.weight_materializations == structural_return.weight_materializations + 1);
    REQUIRE(distinct_second.weight_duplicate_warnings == packed_first.weight_duplicate_warnings);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_empty) == GGML_STATUS_SUCCESS);
    REQUIRE(hrx_no_weight->n_nodes > 0);
    const auto no_weight = execute(hrx_no_weight, hrx_no_weight_output, expected_no_weight, 3);
    REQUIRE(no_weight.weight_materializations == distinct_second.weight_materializations);
    REQUIRE(no_weight.weight_uploaded_bytes == distinct_second.weight_uploaded_bytes);
    REQUIRE(no_weight.weight_live_bytes == distinct_second.weight_live_bytes);
    execute(hrx_native, hrx_rows, expected_native, 3);
    execute(hrx_second_native, hrx_second_rows, expected_second, 3);
    const auto packed_reused = execute(hrx_packed, hrx_matmul, expected_packed, 3);
    REQUIRE(packed_reused.weight_materializations == no_weight.weight_materializations);
    REQUIRE(packed_reused.weight_uploaded_bytes == no_weight.weight_uploaded_bytes);

    auto verify_two_weights = [&](ggml_cgraph * graph, ggml_tensor * first, ggml_tensor * second) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, first), expected_native, 2.0e-2f, 3.0e-2f);
        require_close(get_f32_tensor(backend, second), expected_third, 2.0e-2f, 3.0e-2f);
        REQUIRE(state->host_weights.stats().allocation_count == 3);
    };
    auto fail_then_retry = [&](ggml_cgraph * two_weights, ggml_tensor * first, ggml_tensor * second) {
        ggml_backend_synchronize(backend);
        state->graph_programs.clear();
        state->prepared_programs.clear();
        state->host_weights.clear();
        const auto before_failure = execute(hrx_second_native, hrx_second_rows, expected_second, 1);
        const auto owner = state->graph_programs.get_or_build(
            *hrx_two_weights, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
        REQUIRE(owner.valid());
        state->host_weights.fail_cold_acquire_after_for_test(1);
        REQUIRE(ggml_backend_graph_compute(backend, two_weights) == GGML_STATUS_FAILED);
        ggml_backend_synchronize(backend);
        ggml_backend_hrx_cache_stats failed = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &failed));
        REQUIRE(failed.weight_live_allocations == 2);
        REQUIRE(failed.weight_materializations == before_failure.weight_materializations + 1);
        const auto preserved_second = execute(hrx_second_native, hrx_second_rows, expected_second, 2);
        REQUIRE(preserved_second.weight_materializations == failed.weight_materializations);
        verify_two_weights(two_weights, first, second);
        REQUIRE(state->host_weights.stats().misses == failed.weight_materializations + 1);
    };
    fail_then_retry(hrx_two_weights, hrx_rows, hrx_third_rows);
    fail_then_retry(hrx_two_weights_structural, hrx_two_first, hrx_two_second);
    execute(hrx_third_packed, hrx_third_matmul, expected_third_packed, 4);
    const auto all_layouts = execute(hrx_packed, hrx_matmul, expected_packed, 5);
    ggml_backend_synchronize(backend);
    state->graph_programs.clear();
    state->prepared_programs.clear();
    REQUIRE(state->host_weights.stats().allocation_count == 5);
    const auto rebuilt = execute(hrx_packed, hrx_matmul, expected_packed, 5);
    REQUIRE(rebuilt.weight_materializations == all_layouts.weight_materializations);
    REQUIRE(rebuilt.weight_uploaded_bytes == all_layouts.weight_uploaded_bytes);

    ggml_backend_buffer_free(hrx_tensors);
    ggml_backend_buffer_free(cpu_tensors);
    ggml_backend_buffer_free(imported);
    ggml_backend_buffer_free(third_imported);
    ggml_free(hrx_ctx);
    ggml_free(cpu_ctx);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
}

static void run_failed_submission_weight_lifetime_case(bool uncached = false) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    const char * old_flag = std::getenv("GGML_HRX_DISABLE_GRAPH_REPLAY");
    const bool had_flag = old_flag != nullptr;
    const std::string old_flag_value = had_flag ? old_flag : "";
    REQUIRE(setenv("GGML_HRX_DISABLE_GRAPH_REPLAY", "0", 1) == 0);

    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu != nullptr && backend != nullptr);
    auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q4_K, input_size, output_size);
    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, 3);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, 3);
    ggml_tensor * cpu_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * hrx_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    hrx_graph->uid = 951081;

    std::vector<uint8_t> weight = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, output_size, 59);
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), weight.data(), weight.size(), weight.size());
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, weight.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t input_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_cpu_buffer_type(), ggml_nbytes(hrx_input));
    REQUIRE(input_host != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(input_host, hrx_input, ggml_backend_buffer_get_base(input_host)) ==
            GGML_STATUS_SUCCESS);
    ggml_backend_buffer_t cpu_tensors = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    ggml_backend_buffer_t hrx_tensors = ggml_backend_alloc_ctx_tensors(hrx_ctx, backend);
    REQUIRE(cpu_tensors != nullptr && hrx_tensors != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    const std::vector<float> input = make_pattern_f32(input_size * 3, 41, 0.01f);
    set_tensor_pair_bytes(cpu, cpu_input, backend, hrx_input, input.data(), input.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_graph) == GGML_STATUS_SUCCESS);
    const std::vector<float> expected = get_f32_tensor(cpu, cpu_output);
    REQUIRE(std::any_of(expected.begin(), expected.end(), [](float value) { return std::fabs(value) > 0.1f; }));
    const std::vector<float> poisoned(expected.size(), 123.0f);
    ggml_backend_tensor_set(hrx_output, poisoned.data(), 0, poisoned.size() * sizeof(float));
    REQUIRE(std::any_of(expected.begin(), expected.end(),
                        [](float value) { return std::fabs(value - 123.0f) > 0.1f; }));

    auto bind = [&](const ggml::hrx::GraphProgram & program, ggml_cgraph & graph) {
        auto match = program.match_trusted_graph(graph, true);
        REQUIRE(match.valid());
        std::vector<ggml::hrx::CommandProgramBinding> external_bindings;
        for (const auto & external : match.external_bindings) {
            ggml::hrx::ValueBufferBinding buffer;
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(external.tensor, buffer));
            external_bindings.push_back(ggml::hrx::make_command_program_binding(
                external.value, buffer, ggml_nbytes(external.tensor) == 0));
        }
        auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external_bindings));
        REQUIRE(bindings.valid());
        return bindings;
    };
    auto packed_lookup = state->graph_programs.get_or_build(
        *hrx_graph, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
    REQUIRE(packed_lookup.valid());
    auto packed_bindings = bind(*packed_lookup.program, *hrx_graph);
    auto packed_demands = ggml::hrx::collect_command_program_weight_demands(
        packed_lookup.program->commands(), packed_bindings);
    REQUIRE(packed_demands.valid());
    REQUIRE(packed_demands.weights.size() == 1 && packed_demands.weights.front().requires_materialization);
    const auto packed_source = packed_demands.weights.front().source;
    // engine#2774: the imported Q4_K weight still needs a device copy (requires_materialization above), but the decode
    // now reads it as stored (engine#444 / #2137), so that copy is in the native layout, not row64. The lifetime this
    // case is about -- a materialized weight surviving a failed submission -- does not depend on which layout it is.
    REQUIRE_EQ(packed_source.layout, ggml::hrx::kNativeWeightLayout);
    REQUIRE(packed_source.materialized_length > 0);
    auto preuploaded = state->host_weights.acquire(state->device->device, state->stream,
                                                   state->host_transfers, packed_source);
    REQUIRE(preuploaded.valid());
    ggml_backend_synchronize(backend);
    preuploaded.lease = {};
    const ggml::hrx::CommandProgramExecutionContext execution_context = {
        state->device->device, state->stream, state->device->architecture.c_str(),
        &ggml::hrx::get_qwen_kernel_corpus(), &state->kernel_executables, &state->transient_arena,
        &state->host_transfers, &state->host_weights, &state->device->host_buffers, &state->graph_replay_state,
    };
    std::shared_ptr<ggml::hrx::PreparedCommandProgramCacheEntry> entry;
    std::unique_ptr<ggml::hrx::PreparedCommandProgram> uncached_prepared;
    ggml::hrx::PreparedCommandProgram * prepared = nullptr;
    if (uncached) {
        uncached_prepared = std::make_unique<ggml::hrx::PreparedCommandProgram>(
            ggml::hrx::prepare_command_program(execution_context, packed_lookup.program->commands(), packed_bindings));
        REQUIRE(uncached_prepared->valid());
        REQUIRE(ggml::hrx::bind_and_execute_prepared_command_program(
            execution_context, packed_lookup.program->commands(), packed_bindings, *uncached_prepared));
        prepared = uncached_prepared.get();
    } else {
        entry = state->prepared_programs.get_or_create(
            execution_context, packed_lookup.program->uid(), packed_lookup.program->command_shape_hash(), packed_bindings);
        const auto execution = state->prepared_programs.execute_with_result(
            execution_context, packed_lookup.program->commands(), packed_bindings, entry);
        REQUIRE(execution.success);
        REQUIRE(entry->recorded.valid());
        prepared = &entry->prepared;
    }
    REQUIRE(!prepared->host_staging.empty());
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_set(hrx_output, poisoned.data(), 0, poisoned.size() * sizeof(float));
    // The invalid final command fails after the real weight reader is queued, before the completion boundary.
    prepared->commands.emplace_back();
    hrx_semaphore_t gate = nullptr;
    REQUIRE(!ggml::hrx::take_status(hrx_semaphore_create(state->device->device, 0, &gate)));
    REQUIRE(!ggml::hrx::take_status(hrx_stream_wait_on(state->stream, { gate, 1 })));
    std::mutex gate_mutex;
    std::condition_variable gate_cv;
    bool finished = false;
    bool timed_out = false;
    std::thread watchdog([&] {
        std::unique_lock<std::mutex> lock(gate_mutex);
        if (!gate_cv.wait_for(lock, std::chrono::seconds(5), [&] { return finished; })) {
            timed_out = true;
            hrx_status_t signal = hrx_semaphore_signal(gate, 1);
            hrx_status_ignore(signal);
        }
    });
    const bool execution_failed = !ggml::hrx::execute_prepared_command_program(
        execution_context, *prepared);
    std::weak_ptr<ggml::hrx::PreparedCommandProgramCacheEntry> sole_resource = entry;
    const bool flush_ok = !ggml::hrx::take_status(hrx_stream_flush(state->stream));
    entry.reset();
    uncached_prepared.reset();
    if (uncached) {
        state->graph_programs.clear();
        state->kernel_executables.clear();
    }
    const auto pending_stats = state->host_weights.stats();
    bool stream_complete = true;
    const bool query_ok = !ggml::hrx::take_status(hrx_stream_query(state->stream, &stream_complete));
    const bool cache_only_owner = sole_resource.use_count() == 1;
    {
        std::lock_guard<std::mutex> lock(gate_mutex);
        finished = true;
    }
    gate_cv.notify_one();
    const bool signal_ok = !ggml::hrx::take_status(hrx_semaphore_signal(gate, 1));
    watchdog.join();
    REQUIRE(execution_failed && flush_ok && query_ok && signal_ok && !timed_out);
    REQUIRE(!stream_complete);
    REQUIRE(cache_only_owner == !uncached);
    REQUIRE(sole_resource.expired() == uncached);
    REQUIRE(pending_stats.allocation_count == 1);
    REQUIRE(pending_stats.resident_bytes == packed_source.materialized_length);

    REQUIRE(!ggml::hrx::take_status(hrx_stream_synchronize(state->stream)));
    require_close(get_f32_tensor(backend, hrx_output), expected, 2.0e-2f, 3.0e-2f);
    REQUIRE(sole_resource.expired() == uncached);
    const auto completed = state->host_weights.stats();
    REQUIRE(completed.allocation_count == 1);
    REQUIRE(completed.resident_bytes == packed_source.materialized_length);
    state->graph_programs.clear();
    state->prepared_programs.clear();
    REQUIRE(sole_resource.expired());
    REQUIRE(state->host_weights.stats().allocation_count == 1);
    state->host_weights.clear();
    REQUIRE(state->host_weights.stats().allocation_count == 0);
    hrx_semaphore_release(gate);
    ggml_backend_buffer_free(hrx_tensors);
    ggml_backend_buffer_free(cpu_tensors);
    ggml_backend_buffer_free(imported);
    ggml_backend_buffer_free(input_host);
    ggml_free(hrx_ctx);
    ggml_free(cpu_ctx);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
    restore_environment_value("GGML_HRX_DISABLE_GRAPH_REPLAY", had_flag, old_flag_value);
}

static void run_imported_packed_weight_case(ggml_type weight_type,
                                            PackedWeightSourceKind source_kind = PackedWeightSourceKind::Imported) {
    static constexpr int64_t kInputSize = 2048;
    static constexpr int64_t kOutputSize = 128;
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu_backend != nullptr);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, kInputSize, kOutputSize);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, kInputSize, kOutputSize);
    ggml_tensor * cpu_decode_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * hrx_decode_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * cpu_other_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * hrx_other_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kInputSize, 1);
    ggml_tensor * cpu_norm_weight = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, kInputSize);
    ggml_tensor * hrx_norm_weight = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, kInputSize);
    ggml_tensor * cpu_prefill_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kInputSize, 32);
    ggml_tensor * hrx_prefill_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kInputSize, 32);
    ggml_tensor * cpu_prefill_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_prefill_input);
    ggml_tensor * hrx_prefill_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_prefill_input);
    ggml_cgraph * cpu_prefill = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_prefill = ggml_new_graph(hrx_ctx);
    ggml_build_forward_expand(cpu_prefill, cpu_prefill_output);
    ggml_build_forward_expand(hrx_prefill, hrx_prefill_output);
    hrx_prefill->uid = 951004;
    ggml_tensor * cpu_native_indices = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * hrx_native_indices = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, 3);
    ggml_tensor * cpu_decode_rhs = build_rmsnorm_mul_graph(cpu_ctx, cpu_decode_input, cpu_norm_weight);
    ggml_tensor * hrx_decode_rhs = build_rmsnorm_mul_graph(hrx_ctx, hrx_decode_input, hrx_norm_weight);
    ggml_tensor * cpu_decode_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_decode_rhs);
    ggml_tensor * hrx_decode_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_decode_rhs);
    ggml_tensor * cpu_other_rhs = build_rmsnorm_mul_graph(cpu_ctx, cpu_other_input, cpu_norm_weight);
    ggml_tensor * hrx_other_rhs = build_rmsnorm_mul_graph(hrx_ctx, hrx_other_input, hrx_norm_weight);
    ggml_tensor * cpu_other_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_other_rhs);
    ggml_tensor * hrx_other_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_other_rhs);
    ggml_tensor * cpu_native_output = ggml_get_rows(cpu_ctx, cpu_weight, cpu_native_indices);
    ggml_tensor * hrx_native_output = ggml_get_rows(hrx_ctx, hrx_weight, hrx_native_indices);
    const bool cpu_host_source = source_kind == PackedWeightSourceKind::CpuHost;
    const bool hrx_host_source = source_kind == PackedWeightSourceKind::HrxHost;
    const bool coherent_subregion = source_kind == PackedWeightSourceKind::CoherentSubregion;
    ggml_cgraph * cpu_decode = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_decode = ggml_new_graph(hrx_ctx);
    ggml_cgraph * cpu_other = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_other = ggml_new_graph(hrx_ctx);
    ggml_cgraph * cpu_native = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_native = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_decode != nullptr && hrx_decode != nullptr && cpu_other != nullptr && hrx_other != nullptr);
    REQUIRE(cpu_native != nullptr && hrx_native != nullptr);
    ggml_build_forward_expand(cpu_decode, cpu_decode_output);
    ggml_build_forward_expand(hrx_decode, hrx_decode_output);
    ggml_build_forward_expand(cpu_other, cpu_other_output);
    ggml_build_forward_expand(hrx_other, hrx_other_output);
    ggml_build_forward_expand(cpu_native, cpu_native_output);
    ggml_build_forward_expand(hrx_native, hrx_native_output);
    hrx_decode->uid = 951001;
    hrx_native->uid = 951002;
    hrx_other->uid = 951003;

    std::vector<uint8_t> source = make_matmul_weight_bytes(weight_type, kInputSize, kOutputSize, 6);
    ggml_backend_buffer_t imported = nullptr;
    ggml_backend_buffer_t owner = nullptr;
    ggml_tensor * owner_weight = nullptr;
    uint8_t * coherent_owner_base = nullptr;
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(hrx_backend->context);
    if (cpu_host_source) {
        imported = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, ggml_backend_buffer_get_base(imported)) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(hrx_weight, source.data(), 0, source.size());
    } else if (hrx_host_source) {
        imported = ggml_backend_buft_alloc_buffer(
            ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, ggml_backend_buffer_get_base(imported)) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(hrx_weight, source.data(), 0, source.size());
    } else if (coherent_subregion) {
        const bool original_direct = backend_state->device->use_direct_host_bindings;
        backend_state->device->use_direct_host_bindings = true;
        owner = ggml_backend_buft_alloc_buffer(
            ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), source.size() + 256);
        backend_state->device->use_direct_host_bindings = original_direct;
        REQUIRE(owner != nullptr);
        auto * owner_base = static_cast<uint8_t *>(ggml_backend_buffer_get_base(owner));
        coherent_owner_base = owner_base;
        owner_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, kInputSize, kOutputSize);
        REQUIRE(ggml_backend_tensor_alloc(owner, owner_weight, owner_base + 256) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_set(owner_weight, source.data(), 0, source.size());
        imported = ggml_backend_dev_buffer_from_host_ptr(
            ggml_backend_get_device(hrx_backend), owner_base + 256, source.size(), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, owner_base + 256) == GGML_STATUS_SUCCESS);
    } else {
        imported = ggml_backend_dev_buffer_from_host_ptr(
            ggml_backend_get_device(hrx_backend), source.data(), source.size(), source.size());
        REQUIRE(imported != nullptr);
        REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, source.data()) == GGML_STATUS_SUCCESS);
    }
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t decode_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), 2 * ggml_nbytes(hrx_decode_input));
    ggml_backend_buffer_t other_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), ggml_nbytes(hrx_other_input));
    REQUIRE(decode_host != nullptr && other_host != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(decode_host, hrx_decode_input, ggml_backend_buffer_get_base(decode_host)) ==
            GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(other_host, hrx_other_input, ggml_backend_buffer_get_base(other_host)) ==
            GGML_STATUS_SUCCESS);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    REQUIRE(hrx_buffer != nullptr && cpu_buffer != nullptr);
    ggml_backend_tensor_set(cpu_weight, source.data(), 0, source.size());
    const std::vector<float> prefill_input = make_pattern_f32(kInputSize * 32, 89, 0.01f);
    set_tensor_pair_bytes(cpu_backend, cpu_prefill_input, hrx_backend, hrx_prefill_input, prefill_input.data(),
                          prefill_input.size() * sizeof(float));
    const std::vector<float> decode_input = make_pattern_f32(kInputSize, 7, 0.01f);
    const std::array<int32_t, 3> native_indices = { 1, 17, 63 };
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, decode_input.data(),
                          decode_input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_other_input, hrx_backend, hrx_other_input, decode_input.data(),
                          decode_input.size() * sizeof(float));
    const std::vector<float> norm_weight = make_weight(kInputSize);
    set_tensor_pair_bytes(cpu_backend, cpu_norm_weight, hrx_backend, hrx_norm_weight, norm_weight.data(),
                          norm_weight.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_native_indices, hrx_backend, hrx_native_indices, native_indices.data(),
                          native_indices.size() * sizeof(int32_t));

    auto compute_and_compare = [&](ggml_cgraph * cpu_graph, ggml_cgraph * hrx_graph,
                                   ggml_tensor * cpu_output, ggml_tensor * hrx_output) {
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0f, 3.0e-2f);
    };

    if (source_kind != PackedWeightSourceKind::Imported) {
        REQUIRE(!ggml_backend_hrx_weight_has_repackable_source(hrx_weight));
        ggml::hrx::ValueBufferBinding source_binding;
        REQUIRE(ggml_backend_hrx_resolve_value_buffer(hrx_weight, source_binding));
        REQUIRE(source_binding.source_host_data != nullptr);
        REQUIRE(source_binding.capacity >= source.size());
        REQUIRE((source_binding.buffer != nullptr) == coherent_subregion);
        REQUIRE((source_binding.host_data != nullptr) == !coherent_subregion);
        if (coherent_subregion) {
            REQUIRE(source_binding.source_host_data == coherent_owner_base);
            REQUIRE(source_binding.offset == 256);
            REQUIRE(source_binding.capacity == source.size() + 256);
        }
        ggml_backend_hrx_cache_stats before_stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &before_stats));
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        ggml_backend_hrx_cache_stats first_stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &first_stats));
        const uint64_t expected_materializations = coherent_subregion ? 0 : 1;
        REQUIRE(first_stats.weight_materializations == expected_materializations);
        const size_t first_uploaded_bytes = first_stats.weight_uploaded_bytes;

        // Immutable GGUF weights retain one native copy while mutable inputs change.
        const std::vector<float> shifted_input = make_pattern_f32(kInputSize, 79, 0.06f);
        set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, shifted_input.data(),
                              shifted_input.size() * sizeof(float));
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        ggml_backend_hrx_cache_stats repeated_stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &repeated_stats));
        REQUIRE(repeated_stats.graph_program_builds == first_stats.graph_program_builds);
        REQUIRE(repeated_stats.prepared_program_builds == first_stats.prepared_program_builds);
        REQUIRE(repeated_stats.prepared_program_hits > first_stats.prepared_program_hits);
        REQUIRE(repeated_stats.weight_materializations == expected_materializations);
        REQUIRE(repeated_stats.weight_uploaded_bytes == first_uploaded_bytes);

        auto lookup = backend_state->graph_programs.get_or_build(
            *hrx_decode, ggml::hrx::get_qwen_kernel_corpus(), backend_state->device->architecture);
        REQUIRE(lookup.valid());
        const auto * weight_value = lookup.program->graph().values().find_tensor(hrx_weight);
        REQUIRE(weight_value != nullptr);
        // engine#2774: a Q6_K decode now reads the packed row64 scale-row layout, so a host-native Q6_K weight is bound
        // packed for the decode (one copy, made from the host data) and gets a native copy too once a graph that reads
        // it as stored runs (below). Q4_K decodes read the stored layout (engine#444's kquant family), one copy.
        const bool        q6k_packed_decode = weight_type == GGML_TYPE_Q6_K;
        const std::string decode_layout =
            q6k_packed_decode ? ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout : ggml::hrx::kNativeWeightLayout;
        bool native_weight = false;
        for (const auto & command : lookup.program->commands().commands) {
            for (const auto & binding : command.bindings) {
                if (binding.value == weight_value->id) {
                    REQUIRE_EQ(binding.layout, decode_layout);
                    native_weight = true;
                }
            }
        }
        REQUIRE(native_weight);
        auto match = lookup.program->match_trusted_graph(*hrx_decode, true);
        REQUIRE(match.valid());
        std::vector<ggml::hrx::CommandProgramBinding> external;
        for (const auto & slot : match.external_bindings) {
            ggml::hrx::ValueBufferBinding value;
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(slot.tensor, value));
            external.push_back(ggml::hrx::make_command_program_binding(
                slot.value, value, ggml_nbytes(slot.tensor) == 0));
        }
        auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external));
        REQUIRE(bindings.valid());
        const auto * weight_binding = bindings.find_by_value(weight_value->id);
        REQUIRE(weight_binding != nullptr);
        REQUIRE(weight_binding->source_host_data == source_binding.source_host_data);
        REQUIRE(weight_binding->offset == source_binding.offset);
        REQUIRE(weight_binding->capacity == source_binding.capacity);
        const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
        const ggml::hrx::CommandProgramExecutionContext execution_context = {
            backend_state->device->device, backend_state->stream, backend_state->device->architecture.c_str(),
            &corpus, &backend_state->kernel_executables, &backend_state->transient_arena,
            &backend_state->host_transfers, &backend_state->host_weights, &backend_state->device->host_buffers,
            &backend_state->graph_replay_state,
        };
        auto prepared = ggml::hrx::prepare_command_program(
            execution_context, lookup.program->commands(), bindings);
        REQUIRE(prepared.valid());
        REQUIRE(prepared.resident_host_weights.size() == expected_materializations);
        const bool staged_weight = std::any_of(prepared.host_staging.begin(), prepared.host_staging.end(),
                                               [&](const auto & staging) { return staging.value == weight_value->id.value; });
        REQUIRE(!staged_weight);
        compute_and_compare(cpu_other, hrx_other, cpu_other_output, hrx_other_output);
        compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
        const std::vector<float> first_rows = get_f32_tensor(cpu_backend, cpu_native_output);
        const std::array<int32_t, 3> changed_indices = { 2, 19, 71 };
        set_tensor_pair_bytes(cpu_backend, cpu_native_indices, hrx_backend, hrx_native_indices,
                              changed_indices.data(), sizeof(changed_indices));
        compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
        const std::vector<float> changed_rows = get_f32_tensor(cpu_backend, cpu_native_output);
        bool token_rows_changed = false;
        for (size_t index = 0; index < changed_rows.size(); ++index) {
            token_rows_changed = token_rows_changed || std::fabs(first_rows[index] - changed_rows[index]) > 1.0e-3f;
        }
        REQUIRE(token_rows_changed);
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        // the stored-layout readers above add the Q6_K weight's second (native) copy; measured 2 copies, 2x the bytes
        const uint64_t layout_copies = q6k_packed_decode && !coherent_subregion ? 2 : 1;
        REQUIRE_EQ(stats.weight_materializations, expected_materializations * layout_copies);
        REQUIRE_EQ(stats.weight_uploaded_bytes, first_uploaded_bytes * layout_copies);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_backend_buffer_free(other_host);
        ggml_backend_buffer_free(decode_host);
        ggml_backend_buffer_free(imported);
        if (owner != nullptr) {
            ggml_backend_buffer_free(owner);
        }
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
        ggml_backend_free(cpu_backend);
        ggml_backend_free(hrx_backend);
        return;
    }

    ggml_backend_hrx_cache_stats stats = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_live_allocations == 0);
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_materializations == 1);
    REQUIRE(stats.weight_live_allocations == 1);
    REQUIRE(stats.weight_live_bytes == stats.weight_uploaded_bytes);
    const size_t first_weight_uploaded_bytes = stats.weight_uploaded_bytes;
    const std::vector<float> first_output = get_f32_tensor(cpu_backend, cpu_decode_output);
    const std::vector<float> changed_input = make_pattern_f32(kInputSize, 41, 0.04f);
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, changed_input.data(),
                          changed_input.size() * sizeof(float));
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    const std::vector<float> changed_output = get_f32_tensor(cpu_backend, cpu_decode_output);
    bool output_changed = false;
    for (size_t index = 0; index < changed_output.size(); ++index) {
        const float stale_difference = std::fabs(first_output[index] - changed_output[index]);
        const float allowed_difference = 1.0f + 3.0e-2f * std::fabs(changed_output[index]);
        output_changed = output_changed || stale_difference > allowed_difference;
    }
    REQUIRE(output_changed);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.prepared_program_builds == 1);
    REQUIRE(stats.prepared_program_hits >= 1);
    REQUIRE(stats.weight_materializations == 1);
    REQUIRE(stats.weight_uploaded_bytes == first_weight_uploaded_bytes);
    auto lookup = backend_state->graph_programs.get_or_build(
        *hrx_decode, ggml::hrx::get_qwen_kernel_corpus(), backend_state->device->architecture);
    REQUIRE(lookup.valid());
    REQUIRE(lookup.program->mutable_sources_current());
    auto bindings_for_match = [](const ggml::hrx::GraphProgramMatch & match) {
        std::vector<ggml::hrx::CommandProgramBinding> external;
        for (const auto & slot : match.external_bindings) {
            ggml::hrx::ValueBufferBinding value = {};
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(slot.tensor, value));
            external.push_back(ggml::hrx::make_command_program_binding(
                slot.value, value, ggml_nbytes(slot.tensor) == 0));
        }
        return ggml::hrx::CommandProgramBindings::from_bindings(std::move(external));
    };
    const auto & replay_corpus = ggml::hrx::get_qwen_kernel_corpus();
    const ggml::hrx::CommandProgramExecutionContext replay_context = {
        backend_state->device->device, backend_state->stream, backend_state->device->architecture.c_str(),
        &replay_corpus, &backend_state->kernel_executables, &backend_state->transient_arena,
        &backend_state->host_transfers, &backend_state->host_weights, &backend_state->device->host_buffers,
        &backend_state->graph_replay_state,
    };
    auto staging_match = lookup.program->match_host_staging_graph(*hrx_decode);
    REQUIRE(staging_match.valid());
    auto staging_bindings = bindings_for_match(staging_match);
    REQUIRE(staging_bindings.valid());
    {
        const auto graph_replay = backend_state->prepared_programs.execute_with_result(
            replay_context, lookup.program->commands(), staging_bindings, lookup.program->prepared_entry());
        REQUIRE(graph_replay.success);
        const char * replay_setting = std::getenv("GGML_HRX_DISABLE_GRAPH_REPLAY");
        const bool replay_disabled = replay_setting != nullptr && replay_setting[0] != '\0' && replay_setting[0] != '0';
        const auto expected_graph_replay_event = replay_disabled ? ggml::hrx::HrxGraphReplayEvent::Disabled :
                                                           ggml::hrx::HrxGraphReplayEvent::Hit;
        REQUIRE(graph_replay.graph_replay_event == expected_graph_replay_event);
        ggml_backend_synchronize(hrx_backend);
    }
    const std::string row64_layout = weight_type == GGML_TYPE_Q4_K ?
        ggml::hrx::kQ4KPackedK256Row64Layout : ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
    // engine#2774: in the add-on build a hip: object serves the Q4_K decode and reads the weight as stored, so no row64
    // copy is made (one materialization, no duplicate warning); the Loom decode reads row64 as before (measured, both
    // builds, 23 Nov). Q6_K takes its row64 copy on both routes.
    const std::vector<std::string> decode_sequence = scheduled_kernel_sequence(hrx_decode);
    const auto is_hip_kernel    = [](const std::string & k) { return k.compare(0, 4, "hip:") == 0; };
    const bool q4k_addon_decode = weight_type == GGML_TYPE_Q4_K &&
                                  std::any_of(decode_sequence.begin(), decode_sequence.end(), is_hip_kernel);
    bool selected_row64 = false;
    for (const ggml::hrx::Command & command : lookup.program->commands().commands) {
        for (const ggml::hrx::CommandBinding & binding : command.bindings) {
            selected_row64 = selected_row64 || binding.layout == row64_layout;
        }
    }
    REQUIRE_EQ(selected_row64, !q4k_addon_decode);
    compute_and_compare(cpu_other, hrx_other, cpu_other_output, hrx_other_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_materializations == 1);
    REQUIRE(stats.weight_live_allocations == 1);
    REQUIRE(stats.weight_reuses >= 1);
    REQUIRE(stats.graph_program_builds == 1);
    REQUIRE(stats.prepared_program_builds == 2);
    const std::vector<float> first_other_output = get_f32_tensor(cpu_backend, cpu_other_output);
    const std::vector<float> changed_other_input = make_pattern_f32(kInputSize, 67, 0.05f);
    set_tensor_pair_bytes(cpu_backend, cpu_other_input, hrx_backend, hrx_other_input, changed_other_input.data(),
                          changed_other_input.size() * sizeof(float));
    const auto prepared_before_other = backend_state->prepared_programs.stats();
    compute_and_compare(cpu_other, hrx_other, cpu_other_output, hrx_other_output);
    const std::vector<float> changed_other_output = get_f32_tensor(cpu_backend, cpu_other_output);
    bool other_output_changed = false;
    for (size_t index = 0; index < changed_other_output.size(); ++index) {
        const float stale_difference = std::fabs(first_other_output[index] - changed_other_output[index]);
        const float allowed_difference = 1.0f + 3.0e-2f * std::fabs(changed_other_output[index]);
        other_output_changed = other_output_changed || stale_difference > allowed_difference;
    }
    REQUIRE(other_output_changed);
    const auto prepared_after_other = backend_state->prepared_programs.stats();
    REQUIRE(prepared_after_other.builds == prepared_before_other.builds);
    REQUIRE(prepared_after_other.hits == prepared_before_other.hits + 1);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE(stats.weight_materializations == 1);
    auto full_match = lookup.program->match_trusted_graph(*hrx_other, true);
    REQUIRE(full_match.valid());
    auto full_bindings = bindings_for_match(full_match);
    REQUIRE(full_bindings.valid());
    {
        const auto cache_replay = backend_state->prepared_programs.execute_with_result(
            replay_context, lookup.program->uid(), lookup.program->command_shape_hash(), lookup.program->commands(),
            full_bindings);
        REQUIRE(cache_replay.success);
        REQUIRE(cache_replay.graph_replay_event ==
                (ggml::hrx::graph_replay_disabled_by_environment() ? ggml::hrx::HrxGraphReplayEvent::Disabled :
                                                                  ggml::hrx::HrxGraphReplayEvent::Hit));
        ggml_backend_synchronize(hrx_backend);
    }
    std::vector<uint8_t> readback(source.size());
    ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
    REQUIRE(readback == source);

    compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    const uint64_t native_materializations = q4k_addon_decode ? 1 : 2;
    REQUIRE_EQ(stats.weight_materializations, native_materializations);
    REQUIRE_EQ(stats.weight_live_allocations, native_materializations);
    const uint64_t uploaded_bytes = stats.weight_uploaded_bytes;
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    compute_and_compare(cpu_native, hrx_native, cpu_native_output, hrx_native_output);
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
    REQUIRE_EQ(stats.weight_materializations, native_materializations);
    REQUIRE_EQ(stats.weight_live_allocations, native_materializations);
    REQUIRE(stats.weight_uploaded_bytes == uploaded_bytes);

    const auto warmed_layouts = stats;
    auto prefill_lookup = backend_state->graph_programs.get_or_build(
        *hrx_prefill, ggml::hrx::get_qwen_kernel_corpus(), backend_state->device->architecture);
    REQUIRE(prefill_lookup.valid());
    const auto * prefill_weight = prefill_lookup.program->graph().values().find_tensor(hrx_weight);
    REQUIRE(prefill_weight != nullptr);
    bool native_prefill = false;
    for (const auto & command : prefill_lookup.program->commands().commands) {
        for (const auto & binding : command.bindings) {
            if (binding.value == prefill_weight->id) {
                REQUIRE(binding.layout == ggml::hrx::kNativeWeightLayout);
                native_prefill = true;
            }
        }
    }
    REQUIRE(native_prefill);
    for (int cycle = 0; cycle < 3; ++cycle) {
        compute_and_compare(cpu_prefill, hrx_prefill, cpu_prefill_output, hrx_prefill_output);
        compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        REQUIRE(stats.weight_materializations == warmed_layouts.weight_materializations);
        REQUIRE(stats.weight_uploaded_bytes == warmed_layouts.weight_uploaded_bytes);
        REQUIRE(stats.weight_live_allocations == warmed_layouts.weight_live_allocations);
        REQUIRE(stats.weight_live_bytes == warmed_layouts.weight_live_bytes);
        REQUIRE(stats.weight_duplicate_warnings == warmed_layouts.weight_duplicate_warnings);
    }
    REQUIRE_EQ(stats.weight_duplicate_warnings, q4k_addon_decode ? 0 : 1);   // one layout, no duplicate

    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    ggml_backend_hrx_cache_stats before_offset_change = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &before_offset_change));
    hrx_decode_input->data = static_cast<uint8_t *>(ggml_backend_buffer_get_base(decode_host)) +
                             ggml_nbytes(hrx_decode_input);
    const std::vector<float> shifted_input = make_pattern_f32(kInputSize, 79, 0.06f);
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, shifted_input.data(),
                          shifted_input.size() * sizeof(float));
    REQUIRE(!lookup.program->mutable_sources_current());
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    ggml_backend_hrx_cache_stats after_offset_change = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &after_offset_change));
    REQUIRE(after_offset_change.prepared_program_builds == before_offset_change.prepared_program_builds + 1);
    REQUIRE(after_offset_change.weight_materializations == before_offset_change.weight_materializations);

    ggml_backend_buffer_t rebound_host = ggml_backend_buft_alloc_buffer(
        ggml_backend_dev_host_buffer_type(ggml_backend_get_device(hrx_backend)), ggml_nbytes(hrx_decode_input));
    REQUIRE(rebound_host != nullptr);
    hrx_decode_input->buffer = rebound_host;
    hrx_decode_input->data = ggml_backend_buffer_get_base(rebound_host);
    const std::vector<float> rebound_input = make_pattern_f32(kInputSize, 83, 0.06f);
    set_tensor_pair_bytes(cpu_backend, cpu_decode_input, hrx_backend, hrx_decode_input, rebound_input.data(),
                          rebound_input.size() * sizeof(float));
    REQUIRE(!lookup.program->mutable_sources_current());
    ggml_backend_hrx_cache_stats before_rebind = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &before_rebind));
    compute_and_compare(cpu_decode, hrx_decode, cpu_decode_output, hrx_decode_output);
    ggml_backend_hrx_cache_stats after_rebind = {};
    REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &after_rebind));
    REQUIRE(after_rebind.graph_program_builds == before_rebind.graph_program_builds);
    REQUIRE(after_rebind.prepared_program_builds == before_rebind.prepared_program_builds + 1);
    REQUIRE(after_rebind.weight_materializations == before_rebind.weight_materializations);

    {
        // A recording retains its buffers even after prepared bindings and cache ownership are gone.
        auto full_match = lookup.program->match_trusted_graph(*hrx_decode, true);
        REQUIRE(full_match.valid());
        const ggml::hrx::CommandProgram & commands = lookup.program->commands();
        std::vector<ggml::hrx::CommandProgramBinding> external_bindings;
        for (const auto & external : full_match.external_bindings) {
            ggml::hrx::ValueBufferBinding value = {};
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(external.tensor, value));
            external_bindings.push_back(ggml::hrx::make_command_program_binding(
                external.value, value, ggml_nbytes(external.tensor) == 0));
        }
        auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external_bindings));
        REQUIRE(bindings.valid());
        ggml_backend_synchronize(hrx_backend);
        backend_state->host_weights.clear();
        const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
        const ggml::hrx::CommandProgramExecutionContext execution_context = {
            backend_state->device->device, backend_state->stream, backend_state->device->architecture.c_str(),
            &corpus, &backend_state->kernel_executables, &backend_state->transient_arena,
            &backend_state->host_transfers, &backend_state->host_weights, &backend_state->device->host_buffers,
            &backend_state->graph_replay_state,
        };
        auto prepared = ggml::hrx::prepare_command_program(execution_context, commands, bindings);
        REQUIRE(prepared.valid());
        REQUIRE(prepared.resident_host_weights.size() == 1);
        ggml::hrx::RecordedCommandGraph recorded;
        const auto launch = ggml::hrx::bind_and_launch_recorded_command_graph(
            execution_context, commands, bindings, prepared, recorded);
        REQUIRE(launch.success);
        REQUIRE(recorded.valid());
        ggml_backend_synchronize(hrx_backend);
        const auto expected = get_f32_tensor(hrx_backend, hrx_decode_output);
        require_close(expected, get_f32_tensor(cpu_backend, cpu_decode_output), 1.0f, 3.0e-2f);
        const std::vector<float> poisoned(expected.size(), 123.0f);
        REQUIRE(expected != poisoned);
        prepared = {};
        backend_state->graph_programs.clear();
        backend_state->prepared_programs.clear();
        lookup = {};
        backend_state->host_weights.clear();
        REQUIRE(backend_state->host_weights.stats().allocation_count == 0);
        ggml_backend_tensor_set(hrx_decode_output, poisoned.data(), 0, poisoned.size() * sizeof(float));
        REQUIRE(!ggml::hrx::take_status(hrx_graph_exec_launch(recorded.exec, backend_state->stream)));
        ggml_backend_synchronize(hrx_backend);
        REQUIRE(get_f32_tensor(hrx_backend, hrx_decode_output) == expected);
        recorded = {};
        REQUIRE(backend_state->host_weights.stats().allocation_count == 0);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_backend_buffer_free(other_host);
    ggml_backend_buffer_free(decode_host);
    ggml_backend_buffer_free(rebound_host);
    ggml_backend_buffer_free(imported);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

// engine#3389: a command program holds one resident layout per weight (engine#1316 declines a packed match for a
// weight that GET_ROWS also reads; engine#192 refuses a program that asks both). So "native and packed of one weight
// in one program" is not reachable, and the two-layout coverage here is two programs: a one-token decode reads the
// packed rows, a gather of the same weight reads the stored copy, and the cache holds both with one duplicate warning.
static void run_mixed_weight_layout_program_case(ggml_type weight_type) {
    static constexpr int64_t input_size = 2048;
    static constexpr int64_t output_size = 128;
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(cpu != nullptr && backend != nullptr);
    auto * state = static_cast<ggml_backend_hrx_context *>(backend->context);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr && hrx_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor * cpu_ids = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, 1);
    ggml_tensor * hrx_ids = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, 1);
    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, 1);
    ggml_tensor * hrx_input = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, 1);
    ggml_tensor * cpu_norm_weight = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, input_size);
    ggml_tensor * hrx_norm_weight = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, input_size);
    ggml_tensor * cpu_mixed_rows = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * hrx_mixed_rows = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * cpu_mixed = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_mixed_rows);
    ggml_tensor * hrx_mixed = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_mixed_rows);
    ggml_tensor * cpu_decode_rhs = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_norm_weight);
    ggml_tensor * hrx_decode_rhs = build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_norm_weight);
    ggml_tensor * cpu_decode = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_decode_rhs);
    ggml_tensor * hrx_decode = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_decode_rhs);
    ggml_tensor * cpu_gather = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * hrx_gather = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_cgraph * cpu_mixed_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_decode_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * cpu_gather_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_mixed_graph = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_decode_graph = ggml_new_graph(hrx_ctx);
    ggml_cgraph * hrx_gather_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_mixed_graph != nullptr && cpu_decode_graph != nullptr && cpu_gather_graph != nullptr);
    REQUIRE(hrx_mixed_graph != nullptr && hrx_decode_graph != nullptr && hrx_gather_graph != nullptr);
    ggml_build_forward_expand(cpu_mixed_graph, cpu_mixed);
    ggml_build_forward_expand(cpu_decode_graph, cpu_decode);
    ggml_build_forward_expand(cpu_gather_graph, cpu_gather);
    ggml_build_forward_expand(hrx_mixed_graph, hrx_mixed);
    ggml_build_forward_expand(hrx_decode_graph, hrx_decode);
    ggml_build_forward_expand(hrx_gather_graph, hrx_gather);
    hrx_mixed_graph->uid = 951041;
    hrx_decode_graph->uid = 951042;
    hrx_gather_graph->uid = 951043;

    std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, input_size, output_size, 6);
    ggml_backend_buffer_t imported = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), weight.data(), weight.size(), weight.size());
    REQUIRE(imported != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(imported, hrx_weight, weight.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(imported, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t hrx_tensors = ggml_backend_alloc_ctx_tensors(hrx_ctx, backend);
    ggml_backend_buffer_t cpu_tensors = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    REQUIRE(hrx_tensors != nullptr && cpu_tensors != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
    const std::array<int32_t, 1> ids = { 5 };
    set_tensor_pair_bytes(cpu, cpu_ids, backend, hrx_ids, ids.data(), sizeof(ids));
    const std::vector<float> input = make_pattern_f32(input_size, 13, 0.01f);
    set_tensor_pair_bytes(cpu, cpu_input, backend, hrx_input, input.data(), input.size() * sizeof(float));
    const std::vector<float> norm_weight = make_weight(input_size);
    set_tensor_pair_bytes(cpu, cpu_norm_weight, backend, hrx_norm_weight, norm_weight.data(),
                          norm_weight.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_mixed_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_decode_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_gather_graph) == GGML_STATUS_SUCCESS);
    const std::vector<float> expected_mixed = get_f32_tensor(cpu, cpu_mixed);
    const std::vector<float> expected_decode = get_f32_tensor(cpu, cpu_decode);
    const std::vector<float> expected_rows = get_f32_tensor(cpu, cpu_gather);

    auto stats = [&] {
        ggml_backend_hrx_cache_stats value = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(backend, &value));
        return value;
    };
    const auto before = stats();
    const auto imported_mixed = ggml::hrx::import_ggml_graph(*hrx_mixed_graph);
    REQUIRE(imported_mixed.valid());
    const auto * weight_value = imported_mixed.graph.values().find_tensor(hrx_weight);
    REQUIRE(weight_value != nullptr);
    // Same program: the gather keeps the stored layout, so the contraction that shares the weight is declined its
    // packed copy and the program makes one resident copy.
    auto mixed_lookup = state->graph_programs.get_or_build(
        *hrx_mixed_graph, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
    REQUIRE(mixed_lookup.valid());
    bool mixed_bound = false;
    for (const auto & command : mixed_lookup.program->commands().commands) {
        for (const auto & binding : command.bindings) {
            if (binding.value == weight_value->id) {
                REQUIRE_EQ(binding.layout, ggml::hrx::kNativeWeightLayout);
                mixed_bound = true;
            }
        }
    }
    REQUIRE(mixed_bound);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_mixed_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_mixed), expected_mixed, 1.0f, 3.0e-2f);
    const auto mixed_run = stats();
    REQUIRE(mixed_run.weight_materializations == before.weight_materializations + 1);
    REQUIRE(mixed_run.weight_live_allocations == 1);
    REQUIRE(mixed_run.weight_live_bytes == weight.size());
    REQUIRE(mixed_run.weight_duplicate_warnings == 0);

    // A second program asks for the packed rows. A one-token Q6_K decode takes them on both routes; the Q4_K row is
    // route-dependent, so its expected layout is the plan's (the add-on can serve that decode stored).
    const char * packed_layout = weight_type == GGML_TYPE_Q4_K ? ggml::hrx::kQ4KPackedK256Row64Layout :
                                                                  ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout;
    auto decode_lookup = state->graph_programs.get_or_build(
        *hrx_decode_graph, ggml::hrx::get_qwen_kernel_corpus(), state->device->architecture);
    REQUIRE(decode_lookup.valid());
    // A ValueId is only meaningful inside the graph it came from: the mixed and the decode programs are separate
    // imports, and a tensor has a different id in each (the mixed program meets the weight before the gather, the
    // decode program meets it after the activation). The decode bindings are therefore matched against the weight's
    // value in the decode program's own graph - engine#3389.
    const ggml::hrx::Value * decode_weight_value = decode_lookup.program->graph().values().find_tensor(hrx_weight);
    REQUIRE(decode_weight_value != nullptr);
    bool decode_bound = false;
    bool decode_packed = false;
    bool decode_native = false;
    for (const auto & command : decode_lookup.program->commands().commands) {
        for (const auto & binding : command.bindings) {
            if (binding.value != decode_weight_value->id) {
                continue;
            }
            decode_bound = true;
            if (binding.layout == ggml::hrx::kNativeWeightLayout) {
                decode_native = true;
            } else {
                REQUIRE_EQ(binding.layout, packed_layout);
                decode_packed = true;
            }
        }
    }
    REQUIRE(decode_bound);
    REQUIRE(!(decode_packed && decode_native));
    // Q6_K is the type the packed path was built for here: one token asks for the packed rows on both routes. A route
    // change that drops it must fail this row, not re-baseline it.
    if (weight_type == GGML_TYPE_Q6_K) {
        REQUIRE(decode_packed);
    }
    const bool packed_decode = decode_packed;
    REQUIRE(ggml_backend_graph_compute(backend, hrx_decode_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_decode), expected_decode, 1.0f, 3.0e-2f);
    const auto decode_run = stats();
    const uint64_t expected_copies = packed_decode ? 2 : 1;
    const uint64_t expected_materializations =
        before.weight_materializations + (packed_decode ? 2 : 1);
    REQUIRE(decode_run.weight_materializations == expected_materializations);
    REQUIRE(decode_run.weight_live_allocations == expected_copies);
    REQUIRE(decode_run.weight_live_bytes == expected_copies * weight.size());
    REQUIRE(decode_run.weight_duplicate_warnings == (packed_decode ? 1u : 0u));

    // A graph change serves the stored copy and keeps the packed one.
    REQUIRE(ggml_backend_graph_compute(backend, hrx_gather_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    require_close(get_f32_tensor(backend, hrx_gather), expected_rows, 1.0e-3f);
    const auto gather_run = stats();
    REQUIRE(gather_run.weight_materializations == decode_run.weight_materializations);
    REQUIRE(gather_run.weight_duplicate_warnings == decode_run.weight_duplicate_warnings);
    REQUIRE(ggml_backend_graph_compute(backend, hrx_decode_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    REQUIRE(stats().weight_materializations == decode_run.weight_materializations);

    if (packed_decode) {
        // Two resident copies of one weight, in two different device buffers.
        auto resident_buffer = [&](ggml_cgraph & graph, ggml::hrx::GraphProgram & program,
                                   size_t & length) -> hrx_buffer_t {
            const ggml::hrx::Value * program_weight = program.graph().values().find_tensor(hrx_weight);
            REQUIRE(program_weight != nullptr);
            auto match = program.match_trusted_graph(graph, true);
            REQUIRE(match.valid());
            std::vector<ggml::hrx::CommandProgramBinding> external;
            for (const auto & slot : match.external_bindings) {
                ggml::hrx::ValueBufferBinding value = {};
                REQUIRE(ggml_backend_hrx_resolve_value_buffer(slot.tensor, value));
                external.push_back(ggml::hrx::make_command_program_binding(slot.value, value,
                                                                          ggml_nbytes(slot.tensor) == 0));
            }
            auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external));
            REQUIRE(bindings.valid());
            const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
            const ggml::hrx::CommandProgramExecutionContext execution_context = {
                state->device->device, state->stream, state->device->architecture.c_str(), &corpus,
                &state->kernel_executables, &state->transient_arena, &state->host_transfers, &state->host_weights,
                &state->device->host_buffers, &state->graph_replay_state,
            };
            auto prepared = ggml::hrx::prepare_command_program(execution_context, program.commands(), bindings);
            REQUIRE(prepared.valid());
            for (const auto & resident : prepared.resident_host_weights) {
                if (resident.value == program_weight->id) {
                    length = resident.source.materialized_length;
                    return resident.lease.buffer();
                }
            }
            REQUIRE(false);
            return nullptr;
        };
        size_t stored_length = 0;
        size_t packed_length = 0;
        const hrx_buffer_t stored_buffer = resident_buffer(*hrx_mixed_graph, *mixed_lookup.program, stored_length);
        const hrx_buffer_t packed_buffer = resident_buffer(*hrx_decode_graph, *decode_lookup.program, packed_length);
        REQUIRE(stored_buffer != nullptr && packed_buffer != nullptr);
        REQUIRE(stored_buffer != packed_buffer);
        REQUIRE(stored_length == weight.size());
        REQUIRE(packed_length == weight.size());
    }

    std::vector<uint8_t> readback(weight.size());
    ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
    REQUIRE(readback == weight);
    ggml_backend_buffer_free(hrx_tensors);
    ggml_backend_buffer_free(cpu_tensors);
    ggml_backend_buffer_free(imported);
    ggml_free(hrx_ctx);
    ggml_free(cpu_ctx);
    ggml_backend_free(backend);
    ggml_backend_free(cpu);
}


// engine#3389: the 256-token prefill these fixtures ran reads the weight as stored on both routes now, so the row is
// rebuilt around a shape that asks for the packed rows on both: a one-token Q6_K decode with a normalized activation.
// The subject is kept - whether the packed copy is made from a repackable host source or from the weight's own device
// buffer - which is what the source-kind rows of imported_packed_weight exercise for the imported kinds only.
static void run_q6_decode_source_eligibility_case() {
    static constexpr int64_t input_size = 2048;
    static constexpr int64_t output_size = 128;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    ggml_backend_t cpu = init_cpu_backend();
    REQUIRE(backend != nullptr && cpu != nullptr);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(backend->context);
    const std::vector<uint8_t> weight_bytes = make_matmul_weight_bytes(GGML_TYPE_Q6_K, input_size, output_size, 17);
    const std::vector<float> input_bytes = make_pattern_f32(input_size, 23, 0.01f);
    const std::vector<float> norm_bytes = make_weight(input_size);

    ggml_init_params params = {};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q6_K, input_size, output_size);
    ggml_tensor * cpu_input = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, 1);
    ggml_tensor * cpu_norm = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, input_size);
    ggml_tensor * cpu_rhs = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_norm);
    ggml_tensor * cpu_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_rhs);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu);
    REQUIRE(cpu_buffer != nullptr);
    ggml_backend_tensor_set(cpu_weight, weight_bytes.data(), 0, weight_bytes.size());
    ggml_backend_tensor_set(cpu_input, input_bytes.data(), 0, input_bytes.size() * sizeof(float));
    ggml_backend_tensor_set(cpu_norm, norm_bytes.data(), 0, norm_bytes.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu, cpu_graph) == GGML_STATUS_SUCCESS);
    const std::vector<float> expected = get_f32_tensor(cpu, cpu_output);

    struct Fixture {
        ggml_context * ctx = nullptr;
        ggml_tensor * weight = nullptr;
        ggml_tensor * output = nullptr;
        ggml_cgraph * graph = nullptr;
        ggml_backend_buffer_t weight_buffer = nullptr;
        ggml_backend_buffer_t other_buffer = nullptr;
        std::vector<uint8_t> source;
        bool imported = false;
    };
    std::vector<Fixture> fixtures;
    auto make_fixture = [&](bool imported) {
        Fixture fixture;
        fixture.imported = imported;
        fixture.ctx = ggml_init(params);
        REQUIRE(fixture.ctx != nullptr);
        fixture.weight = ggml_new_tensor_2d(fixture.ctx, GGML_TYPE_Q6_K, input_size, output_size);
        ggml_tensor * input = ggml_new_tensor_2d(fixture.ctx, GGML_TYPE_F32, input_size, 1);
        ggml_tensor * norm = ggml_new_tensor_1d(fixture.ctx, GGML_TYPE_F32, input_size);
        ggml_tensor * rhs = build_rmsnorm_mul_graph(fixture.ctx, input, norm);
        fixture.output = ggml_mul_mat(fixture.ctx, fixture.weight, rhs);
        fixture.graph = ggml_new_graph(fixture.ctx);
        ggml_build_forward_expand(fixture.graph, fixture.output);
        fixture.graph->uid = 960001;
        fixture.source = weight_bytes;
        if (imported) {
            fixture.weight_buffer = ggml_backend_dev_buffer_from_host_ptr(
                ggml_backend_get_device(backend), fixture.source.data(), fixture.source.size(), fixture.source.size());
            REQUIRE(fixture.weight_buffer != nullptr);
            REQUIRE(ggml_backend_tensor_alloc(fixture.weight_buffer, fixture.weight, fixture.source.data()) ==
                    GGML_STATUS_SUCCESS);
        } else {
            const auto buft = ggml_backend_get_default_buffer_type(backend);
            const size_t alignment = ggml_backend_buft_get_alignment(buft);
            const size_t bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, fixture.weight), alignment);
            fixture.weight_buffer = ggml_backend_buft_alloc_buffer(buft, bytes);
            REQUIRE(fixture.weight_buffer != nullptr);
            ggml_tallocr allocator = ggml_tallocr_new(fixture.weight_buffer);
            REQUIRE(ggml_tallocr_alloc(&allocator, fixture.weight) == GGML_STATUS_SUCCESS);
        }
        ggml_backend_buffer_set_usage(fixture.weight_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        fixture.other_buffer = ggml_backend_alloc_ctx_tensors(fixture.ctx, backend);
        REQUIRE(fixture.other_buffer != nullptr);
        if (!imported) {
            ggml_backend_tensor_set(fixture.weight, weight_bytes.data(), 0, weight_bytes.size());
        }
        ggml_backend_tensor_set(input, input_bytes.data(), 0, input_bytes.size() * sizeof(float));
        ggml_backend_tensor_set(norm, norm_bytes.data(), 0, norm_bytes.size() * sizeof(float));
        return fixture;
    };

    auto verify_and_run = [&](Fixture & fixture) {
        REQUIRE(ggml_backend_hrx_weight_has_repackable_source(fixture.weight) == fixture.imported);
        auto graph_import = ggml::hrx::import_ggml_graph(*fixture.graph);
        REQUIRE(graph_import.valid());
        const ggml::hrx::Value * value = graph_import.graph.values().find_tensor(fixture.weight);
        REQUIRE(value != nullptr);
        auto lookup = backend_state->graph_programs.get_or_build(
            *fixture.graph, ggml::hrx::get_qwen_kernel_corpus(), backend_state->device->architecture);
        REQUIRE(lookup.valid());
        bool found_binding = false;
        for (const auto & command : lookup.program->commands().commands) {
            for (const auto & binding : command.bindings) {
                if (binding.value == value->id) {
                    REQUIRE_EQ(binding.layout, ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout);
                    found_binding = true;
                }
            }
        }
        REQUIRE(found_binding);
        const auto before = backend_state->host_weights.stats();
        REQUIRE(ggml_backend_graph_compute(backend, fixture.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, fixture.output), expected, 1.0f, 3.0e-2f);
        std::vector<uint8_t> readback(weight_bytes.size());
        ggml_backend_tensor_get(fixture.weight, readback.data(), 0, readback.size());
        REQUIRE(readback == weight_bytes);
        const auto after = backend_state->host_weights.stats();
        // One packed copy, made from the source the weight has: host data for the imported fixture, the weight's own
        // device buffer for the uploaded one.
        REQUIRE_EQ(after.misses, before.misses + 1);
        auto match = lookup.program->match_trusted_graph(*fixture.graph, true);
        REQUIRE(match.valid());
        std::vector<ggml::hrx::CommandProgramBinding> external;
        for (const auto & slot : match.external_bindings) {
            ggml::hrx::ValueBufferBinding buffer = {};
            REQUIRE(ggml_backend_hrx_resolve_value_buffer(slot.tensor, buffer));
            external.push_back(ggml::hrx::make_command_program_binding(slot.value, buffer, ggml_nbytes(slot.tensor) == 0));
        }
        auto bindings = ggml::hrx::CommandProgramBindings::from_bindings(std::move(external));
        REQUIRE(bindings.valid());
        const auto & corpus = ggml::hrx::get_qwen_kernel_corpus();
        const ggml::hrx::CommandProgramExecutionContext execution_context = {
            backend_state->device->device, backend_state->stream, backend_state->device->architecture.c_str(),
            &corpus, &backend_state->kernel_executables, &backend_state->transient_arena,
            &backend_state->host_transfers, &backend_state->host_weights, &backend_state->device->host_buffers,
            &backend_state->graph_replay_state,
        };
        auto prepared = ggml::hrx::prepare_command_program(execution_context, lookup.program->commands(), bindings);
        REQUIRE(prepared.valid());
        bool found_resident = false;
        for (const auto & resident : prepared.resident_host_weights) {
            if (resident.value != value->id) {
                continue;
            }
            found_resident = true;
            REQUIRE_EQ(resident.source.host_data != nullptr, fixture.imported);
            REQUIRE_EQ(resident.source.device_buffer != nullptr, !fixture.imported);
        }
        REQUIRE(found_resident);
    };
    fixtures.push_back(make_fixture(true));
    fixtures.push_back(make_fixture(false));
    verify_and_run(fixtures[0]);
    verify_and_run(fixtures[1]);
    for (Fixture & fixture : fixtures) {
        ggml_backend_buffer_free(fixture.other_buffer);
        ggml_backend_buffer_free(fixture.weight_buffer);
        ggml_free(fixture.ctx);
    }
    ggml_backend_buffer_free(cpu_buffer);
    ggml_free(cpu_ctx);
    ggml_backend_free(cpu);
    ggml_backend_free(backend);
}


static void run_mul_mat_id_expert_scale_case(ggml_type weight_type, int64_t token_count, int64_t route_stride,
                                             bool include_invalid_ids = false, bool expose_matmul = false) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    constexpr int64_t expert_count = 128;
    constexpr int64_t route_count = 8;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * weight = ggml_new_tensor_3d(ctx, weight_type, input_size, output_size, expert_count);
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_size, 1, token_count);
    ggml_tensor * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, route_stride, token_count);
    ggml_tensor * ids = route_stride == route_count ? ids_storage :
        ggml_view_2d(ctx, ids_storage, route_count, token_count, ids_storage->nb[1], 0);
    ggml_tensor * scales = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, expert_count);
    ggml_tensor * matmul = ggml_mul_mat_id(ctx, weight, input, ids);
    ggml_tensor * scale_rows = ggml_reshape_3d(ctx, scales, 1, expert_count, 1);
    ggml_tensor * repeated = ggml_repeat_4d(ctx, scale_rows, 1, expert_count, token_count, 1);
    ggml_tensor * selected = ggml_get_rows(ctx, repeated, ids);
    ggml_tensor * output = ggml_mul(ctx, matmul, selected);
    if (expose_matmul) {
        ggml_set_output(matmul);
    }
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    const std::vector<std::string> kernels = scheduled_kernel_sequence(graph);
    // engine#2774: no matcher selects the expert-scale fusion (`..._scaled_publish_f32`), so the scale runs as its own
    // repeat / get_rows / mul chain after the expert matmul. Measured without the add-on: the decode expert matmul at 2
    // tokens, the WMMA one at 8; in the add-on build a hip: object serves it. Either way it runs before the chain.
    const char * expert_kernel = token_count <= 2 ? "loom_libs:ggml_mul_mat_id_decode_f32_wave64" :
                                                    "loom_libs:ggml_mul_mat_id_f32_f32_wmma";
    require_kernel_subsequence_route(kernels, { expert_kernel }, "addon_routed_expert");
    const RouteOutcome expert = route_outcome(kernels, { expert_kernel }, "addon_routed_expert", nullptr);
    require_kernel_subsequence(kernels, {
        expert.kind == RouteKind::AddOnServed ? expert.served_by : std::string(expert_kernel),
        "loom_libs:ggml_repeat_scalar_3d_f32", "loom_libs:ggml_get_rows_scalar_3d_f32", "loom_libs:ggml_binary_bc_f32"
    });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    const std::vector<uint8_t> weight_data =
        make_quantized_rows(weight_type, input_size, output_size * expert_count, 57);
    const std::vector<float> input_data = make_pattern_f32(input_size * token_count, 11, 0.01f);
    std::vector<int32_t> ids_data(route_stride * token_count, -1);
    std::vector<float> scales_data(expert_count);
    for (int64_t expert = 0; expert < expert_count; ++expert) {
        scales_data[expert] = 0.25f + 0.01f * expert;
    }
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < route_count; ++route) {
            int32_t expert = static_cast<int32_t>((token * 17 + route * 19) % expert_count);
            const bool use_invalid_ids = include_invalid_ids && token == 0;
            if (use_invalid_ids) {
                if (route == 1) expert = -1;
                if (route == 2) expert = expert_count;
                if (route == 3) expert = std::numeric_limits<int32_t>::min();
                if (route == 4) expert = std::numeric_limits<int32_t>::max();
            }
            ids_data[token * route_stride + route] = expert;
        }
    }
    ggml_backend_tensor_set(weight, weight_data.data(), 0, weight_data.size());
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(ids_storage, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
    ggml_backend_tensor_set(scales, scales_data.data(), 0, scales_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    const ggml_type_traits * traits = ggml_get_type_traits(weight_type);
    REQUIRE(traits != nullptr);
    REQUIRE(traits->to_float != nullptr);
    const size_t row_size = ggml_row_size(weight_type, input_size);
    std::vector<float> dequantized(input_size);
    std::vector<float> expected(output_size * route_count * token_count, 0.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < route_count; ++route) {
            const int32_t expert = ids_data[token * route_stride + route];
            const bool valid_expert = expert >= 0 && expert < expert_count;
            if (!valid_expert) {
                continue;
            }
            for (int64_t channel = 0; channel < output_size; ++channel) {
                const size_t row = static_cast<size_t>(expert * output_size + channel);
                traits->to_float(weight_data.data() + row * row_size, dequantized.data(), input_size);
                float dot = 0.0f;
                for (int64_t index = 0; index < input_size; ++index) {
                    dot += dequantized[index] * input_data[token * input_size + index];
                }
                expected[(token * route_count + route) * output_size + channel] = dot * scales_data[expert];
            }
        }
    }
    require_close(get_f32_tensor(backend, output), expected, 3.0e-2f, 3.0e-2f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

enum class ScalarGetRowsScenario {
    Expanded,
    ExpandedInvalidIds,
    Repeated,
    RepeatedInvalidIds,
    RepeatedExposed,
};

static void run_scalar_3d_get_rows_case(int64_t token_count, int64_t route_stride,
                                        ScalarGetRowsScenario scenario) {
    const bool include_invalid_ids = scenario == ScalarGetRowsScenario::ExpandedInvalidIds ||
                                     scenario == ScalarGetRowsScenario::RepeatedInvalidIds;
    const bool repeat_scales = scenario == ScalarGetRowsScenario::Repeated ||
                               scenario == ScalarGetRowsScenario::RepeatedInvalidIds ||
                               scenario == ScalarGetRowsScenario::RepeatedExposed;
    const bool expose_repeat = scenario == ScalarGetRowsScenario::RepeatedExposed;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * scales = repeat_scales ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 128) :
        ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, 128, token_count);
    ggml_tensor * ids_storage = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, route_stride, token_count);
    REQUIRE(scales != nullptr);
    REQUIRE(ids_storage != nullptr);
    ggml_tensor * ids = route_stride == 8 ? ids_storage :
        ggml_view_2d(ctx, ids_storage, 8, token_count, ids_storage->nb[1], 0);
    REQUIRE(ids != nullptr);
    ggml_tensor * repeated = nullptr;
    ggml_tensor * gather_scales = scales;
    if (repeat_scales) {
        ggml_tensor * reshaped = ggml_reshape_3d(ctx, scales, 1, 128, 1);
        repeated = ggml_repeat_4d(ctx, reshaped, 1, 128, token_count, 1);
        gather_scales = repeated;
        if (expose_repeat) {
            ggml_set_output(repeated);
        }
    }
    ggml_tensor * output = ggml_get_rows(ctx, gather_scales, ids);
    REQUIRE(output != nullptr);
    ggml_set_output(output);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    if (repeat_scales) {
        ggml_build_forward_expand(graph, ids);
    }
    ggml_build_forward_expand(graph, output);
    if (repeat_scales) {
        require_kernel_subsequence(scheduled_kernel_sequence(graph),
                                   { "loom_libs:ggml_repeat_scalar_3d_f32", "loom_libs:ggml_get_rows_scalar_3d_f32" });
    } else {
        require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_get_rows_scalar_3d_f32" });
    }

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    std::vector<float> scales_data(repeat_scales ? 128 : 128 * token_count);
    std::vector<int32_t> ids_data(route_stride * token_count, -1);
    std::vector<float> expected(8 * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t expert = 0; expert < 128; ++expert) {
            const bool initialize_scales = !repeat_scales || token == 0;
            if (initialize_scales) {
                const size_t scale_index = static_cast<size_t>(repeat_scales ? expert : token * 128 + expert);
                scales_data[scale_index] = static_cast<float>(repeat_scales ? 0 : token * 1024) + expert * 0.25f;
            }
        }
        for (int64_t route = 0; route < 8; ++route) {
            int32_t expert = route == 0 ? 0 : route == 7 ? 127 :
                             static_cast<int32_t>((token * 17 + route * 19) % 128);
            if (include_invalid_ids) {
                switch (route) {
                    case 1: expert = -1; break;
                    case 2: expert = 128; break;
                    case 3: expert = std::numeric_limits<int32_t>::min(); break;
                    case 4: expert = std::numeric_limits<int32_t>::max(); break;
                }
            }
            ids_data[token * route_stride + route] = expert;
            const bool valid_expert = expert >= 0 && expert < 128;
            const size_t scale_index = static_cast<size_t>((repeat_scales ? 0 : token * 128) + expert);
            expected[token * 8 + route] = valid_expert ? scales_data[scale_index] : 0.0f;
        }
    }

    ggml_backend_tensor_set(scales, scales_data.data(), 0, scales_data.size() * sizeof(float));
    ggml_backend_tensor_set(ids_storage, ids_data.data(), 0, ids_data.size() * sizeof(int32_t));
    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    REQUIRE(actual == expected);
    if (expose_repeat) {
        std::vector<float> repeated_data(128 * token_count);
        ggml_backend_tensor_get(repeated, repeated_data.data(), 0, repeated_data.size() * sizeof(float));
        for (int64_t token = 0; token < token_count; ++token) {
            for (int64_t expert = 0; expert < 128; ++expert) {
                REQUIRE(repeated_data[token * 128 + expert] == scales_data[expert]);
            }
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

static void run_router_top8_case(int64_t token_count) {
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size    = static_cast<size_t>(kQwenRouterExpertCount * token_count * sizeof(float) * 16 + 1024 * 1024);
    params.no_alloc    = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenRouterExpertCount, token_count);
    REQUIRE(logits != nullptr);
    ggml_tensor * route_ids = nullptr;
    ggml_tensor * output = build_qwen_router_top8_graph(ctx, logits, &route_ids);
    ggml_set_output(route_ids);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "qwen3_moe:qwen3_moe_router_top8_f32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float> logits_data = make_router_logits(token_count);
    const RouterTop8Reference expected = router_top8_reference(logits_data, token_count);

    ggml_backend_tensor_set(logits, logits_data.data(), 0, logits_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.weights.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected.weights[i]);
        REQUIRE(diff <= 1.0e-5f);
    }

    const size_t row_stride = route_ids->nb[1] / sizeof(int32_t);
    const size_t span = (static_cast<size_t>(token_count) - 1) * row_stride + kQwenRouterRouteCount;
    std::vector<int32_t> actual_ids(span);
    ggml_backend_tensor_get(route_ids, actual_ids.data(), 0, span * sizeof(int32_t));
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            const size_t output_index = token * kQwenRouterRouteCount + route;
            const size_t storage_index = token * row_stride + route;
            if (actual_ids[storage_index] != expected.ids[output_index]) {
                std::fprintf(stderr, "router IDs token=%" PRId64 " route=%" PRId64 " stride=%zu actual=%d expected=%d\n",
                             token, route, row_stride, actual_ids[storage_index], expected.ids[output_index]);
            }
            REQUIRE(actual_ids[storage_index] == expected.ids[output_index]);
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// Repeated high-numbered experts exercise partition packing and complete expert coverage.
static void run_router_common_matmul_case(int64_t expert_count, int64_t token_count) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 128;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_init_params params = {};
    params.mem_size = 4 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * logits = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, expert_count, token_count);
    ggml_tensor * ids = nullptr;
    ggml_tensor * weights = build_qwen_router_top8_graph(ctx, logits, &ids);
    ggml_tensor * input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_size, 1, token_count);
    ggml_tensor * experts = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, input_size, output_size, expert_count);
    ggml_tensor * routed = ggml_mul_mat_id(ctx, experts, input, ids);
    ggml_tensor * output = ggml_mul(ctx, routed, weights);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    const auto kernels = scheduled_kernel_sequence(graph);
    require_kernel_subsequence(kernels, { "qwen3_moe:qwen3_moe_router_top8_f32",
                                         "loom_libs:ggml_moe_build_expert_partition_table" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);
    std::vector<float> logits_data(expert_count * token_count, -100.0f);
    // A single nonzero input keeps FP16 accumulation exact; this test checks routing.
    std::vector<float> input_data(input_size * token_count, 0.0f);
    for (int64_t token = 0; token < token_count; ++token) {
        input_data[token * input_size] = 1.0f;
    }
    std::vector<ggml_fp16_t> expert_data(input_size * output_size * expert_count);
    for (int64_t expert = 0; expert < expert_count; ++expert) {
        const float value = static_cast<float>(expert + 1) / expert_count;
        std::fill_n(expert_data.data() + expert * input_size * output_size, input_size * output_size, ggml_fp32_to_fp16(value));
    }
    float total = 0.0f;
    for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
        total += std::exp(-static_cast<float>(route));
        for (int64_t token = 0; token < token_count; ++token) {
            logits_data[token * expert_count + expert_count - 1 - route] = -static_cast<float>(route);
        }
    }
    std::vector<float> expected(output_size * kQwenRouterRouteCount * token_count);
    for (int64_t token = 0; token < token_count; ++token) {
        for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
            const float expert = static_cast<float>(expert_count - route) / expert_count;
            const float probability = std::exp(-static_cast<float>(route)) / total;
            std::fill_n(expected.data() + (token * kQwenRouterRouteCount + route) * output_size,
                        output_size, expert * probability);
        }
    }
    ggml_backend_tensor_set(logits, logits_data.data(), 0, logits_data.size() * sizeof(float));
    ggml_backend_tensor_set(input, input_data.data(), 0, input_data.size() * sizeof(float));
    ggml_backend_tensor_set(experts, expert_data.data(), 0, expert_data.size() * sizeof(ggml_fp16_t));
    for (int replay = 0; replay < 2; ++replay) {
        REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, output), expected, 1.0e-4f);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// engine#3380: the decode-split FA kernel computes the attention output's Q8_1 x4 alternate for the projection that
// follows it, and this graph has no such consumer, so the plan must not register the alternate at all. Plan-only:
// the case builds the graph and reads the plan back (like the other engine#3380 rows, #506), so a host run reaches it.
static void run_qwen_flash_attention_case() {
    // engine#2774: decode-split declines a K/V shorter than one 64-token block (engine#2494), so use a full block.
    static constexpr int64_t kQueryTokenCount    = 2;
    static constexpr int64_t kKeyValueTokenCount = 64;

    ggml_init_params params = {};
    params.mem_size         = 2 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, kQueryTokenCount, 1);
    ggml_tensor * key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, kKeyValueTokenCount, 1);
    ggml_tensor * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, kKeyValueTokenCount, 1);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kKeyValueTokenCount, kQueryTokenCount);
    REQUIRE(query != nullptr);
    REQUIRE(key != nullptr);
    REQUIRE(value != nullptr);
    REQUIRE(mask != nullptr);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph),
                               { "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8" });
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    const ggml::hrx::Value * output_value = imported.graph.values().find_tensor(output);
    REQUIRE(output_value != nullptr);
    REQUIRE(scheduler.plan().metadata.find_alternate_value(
                output_value->id, GGML_TYPE_Q8_1,
                static_cast<size_t>(kQueryTokenCount) * ggml_row_size(GGML_TYPE_Q8_1, kQwenFlashHeadSize)) == nullptr);
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);
    ggml_tensor * common_query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, 16, 1);
    ggml_tensor * common_key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, 16, 1);
    ggml_tensor * common_value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, kQwenFlashHeadSize, 16, 1);
    ggml_tensor * common_mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 16, 16);
    REQUIRE(common_query != nullptr);
    REQUIRE(common_key != nullptr);
    REQUIRE(common_value != nullptr);
    REQUIRE(common_mask != nullptr);
    ggml_tensor * common_output =
        build_qwen_flash_attention_graph(ctx, common_query, common_key, common_value, common_mask);
    ggml_cgraph * common_graph = ggml_new_graph(ctx);
    REQUIRE(common_graph != nullptr);
    ggml_build_forward_expand(common_graph, common_output);
    require_kernel_subsequence(scheduled_kernel_sequence(common_graph),
                               { "loom_libs:ggml_flash_attention_f32_f16_wmma" });
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);

    ggml_free(ctx);
}

static constexpr const char * kDecodeSplitKernelName =
    "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8";
static constexpr int64_t kDecodeKvTileSize = 64;

static void run_common_flash_attention_cpu_reference_case(int64_t      head_size,
                                                          int64_t      query_token_count,
                                                          int64_t      key_value_token_count,
                                                          float        scale,
                                                          const char * expected_kernel,
                                                          int64_t      value_head_size = -1,
                                                          const char * addon_route = nullptr) {
    if (value_head_size < 0) {
        value_head_size = head_size;
    }
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, query_token_count, 1);
    // engine#2494: the decode-split kernel reads K/V in whole 64-token blocks, so its storage must be the PADDED
    // capacity while the mask carries the real token count. Allocating `key_value_token_count` here made the 65-key
    // cases (kv65) hand the kernel 65 slots for a 128-slot walk: a page fault and a MODE2 reset on the box.
    const int64_t key_value_capacity =
        expected_kernel != nullptr && std::string(expected_kernel) == kDecodeSplitKernelName
            ? ((key_value_token_count + kDecodeKvTileSize - 1) / kDecodeKvTileSize) * kDecodeKvTileSize
            : key_value_token_count;
    ggml_tensor * key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, head_size, key_value_capacity, 1);
    ggml_tensor * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, value_head_size, key_value_capacity, 1);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_token_count, query_token_count);
    REQUIRE(query != nullptr);
    REQUIRE(key != nullptr);
    REQUIRE(value != nullptr);
    REQUIRE(mask != nullptr);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask, head_size, scale);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    const std::vector<std::string> fa_sequence = scheduled_kernel_sequence(graph);
    require_kernel_subsequence_route(fa_sequence, { expected_kernel }, addon_route);
    // engine#2774: when a hip: object serves the node, the named Loom kernel is not in the plan, so there is no
    // specialization of it to read; the row then rests on its CPU reference, as require_kernel_subsequence_route says.
    const bool fa_addon_served =
        route_outcome(fa_sequence, { expected_kernel }, addon_route, nullptr).kind == RouteKind::AddOnServed;
    // engine#3123: no flash-attention matcher opts into a dynamic workload -- no dispatch-flash-attention source sets
    // WorkloadSpecialization::Dynamic -- so an FA kernel keeps the `KernelSpecialization` default, `Exact`, for every
    // shape. This used to answer `Dynamic`
    // for every shape except 256/256, which no matcher can produce: those 26 rows therefore failed on every pin, and
    // they are worth keeping green because the padded-capacity binding is what makes the split kernel legitimate here.
    const ggml::hrx::WorkloadSpecialization expected_specialization = ggml::hrx::WorkloadSpecialization::Exact;
    REQUIRE(fa_addon_served ||
            scheduled_kernel_specialization(graph, expected_kernel).workload_specialization == expected_specialization);

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float>       query_data = make_flash_query(query_token_count, head_size);
    std::vector<ggml_fp16_t> key_data   = make_flash_key_value(key_value_token_count, 3, head_size);
    std::vector<ggml_fp16_t> value_data = make_flash_key_value(key_value_token_count, 11, value_head_size);
    // the padded tail of the storage is read by the kernel in whole blocks and masked out: fill it with zeros so the
    // case never depends on uninitialised device memory (engine#2494)
    key_data.resize(static_cast<size_t>(key_value_capacity * head_size), ggml_fp32_to_fp16(0.0f));
    value_data.resize(static_cast<size_t>(key_value_capacity * value_head_size), ggml_fp32_to_fp16(0.0f));
    const std::vector<ggml_fp16_t> mask_data  = make_flash_mask(query_token_count, key_value_token_count);
    const std::vector<float>       expected =
        flash_attention_reference(query_data, key_data, value_data, mask_data, query_token_count, key_value_token_count,
                                  head_size, value_head_size, scale);

    ggml_backend_tensor_set(query, query_data.data(), 0, query_data.size() * sizeof(float));
    ggml_backend_tensor_set(key, key_data.data(), 0, key_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(value, value_data.data(), 0, value_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 5.0e-2f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}

static void run_asymmetric_flash_attention_cpu_reference_case() {
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);

    constexpr int64_t query_token_count     = 23;
    constexpr int64_t key_value_token_count = 256;
    constexpr int64_t qk_head_size          = 96;
    constexpr int64_t value_head_size       = 64;
    const float       scale                 = 1.0f / std::sqrt(static_cast<float>(qk_head_size));

    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * query = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, qk_head_size, query_token_count, 1);
    ggml_tensor * key   = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, qk_head_size, key_value_token_count, 1);
    ggml_tensor * value = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, value_head_size, key_value_token_count, 1);
    ggml_tensor * mask  = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, key_value_token_count, query_token_count);
    REQUIRE(query != nullptr);
    REQUIRE(key != nullptr);
    REQUIRE(value != nullptr);
    REQUIRE(mask != nullptr);
    ggml_tensor * output = build_qwen_flash_attention_graph(ctx, query, key, value, mask, qk_head_size, scale);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    // engine#2774: since #95 the WMMA FA matchers want V with the QK head-size stride (MLA), so a dense
    // asymmetric V runs the attention-rows kernel.
    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_attention_rows_f32_f16" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(buffer != nullptr);

    const std::vector<float>       query_data = make_flash_query(query_token_count, qk_head_size);
    const std::vector<ggml_fp16_t> key_data   = make_flash_key_value(key_value_token_count, 3, qk_head_size);
    const std::vector<ggml_fp16_t> value_data = make_flash_key_value(key_value_token_count, 11, value_head_size);
    const std::vector<ggml_fp16_t> mask_data  = make_flash_mask(query_token_count, key_value_token_count);
    const std::vector<float>       expected =
        flash_attention_reference(query_data, key_data, value_data, mask_data, query_token_count, key_value_token_count,
                                  qk_head_size, value_head_size, scale);

    ggml_backend_tensor_set(query, query_data.data(), 0, query_data.size() * sizeof(float));
    ggml_backend_tensor_set(key, key_data.data(), 0, key_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(value, value_data.data(), 0, value_data.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(mask, mask_data.data(), 0, mask_data.size() * sizeof(ggml_fp16_t));

    REQUIRE(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);

    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const float diff = std::fabs(actual[i] - expected[i]);
        REQUIRE(diff <= 5.0e-2f);
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}

static void run_qwen_decode_split_flash_attention_scheduling_case(int64_t query_token_count,
                                                                  int64_t key_value_token_count,
                                                                  bool    use_common_dispatch = false,
                                                                  int64_t qk_head_size        = kQwenFlashHeadSize,
                                                                  int64_t value_head_size     = kQwenFlashHeadSize,
                                                                  float   scale               = 0.0f) {
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    if (use_common_dispatch) {
        REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);
    } else {
        REQUIRE(unsetenv(kDisableQwenDispatchEnv) == 0);
    }

    constexpr int64_t query_head_count     = 32;
    constexpr int64_t key_value_head_count = 4;
    const int64_t     query_hidden_size    = query_head_count * qk_head_size;
    const int64_t     output_hidden_size   = query_head_count * value_head_size;
    const size_t      q8_row_bytes         = ggml_row_size(GGML_TYPE_Q8_1, output_hidden_size);
    const size_t      q8_output_bytes      = static_cast<size_t>(query_token_count) * q8_row_bytes;
    const int64_t     key_value_capacity   = (key_value_token_count + 63) / 64 * 64;
    const int64_t     key_value_blocks     = key_value_capacity / 64;
    const size_t      partial_scalar_bytes =
        static_cast<size_t>(key_value_head_count * key_value_blocks * 16) * sizeof(float);
    const size_t partial_output_bytes =
        static_cast<size_t>(key_value_head_count * key_value_blocks * 16 * value_head_size) * sizeof(ggml_fp16_t);

    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    QwenFlashAttentionLayoutGraph attention = build_qwen_flash_attention_layout_graph(
        ctx, query_token_count, key_value_token_count, qk_head_size, value_head_size, scale);
    ggml_tensor * attention_output =
        ggml_reshape_2d(ctx, attention.output, output_hidden_size, query_token_count);
    ggml_tensor * consumer_weight =
        ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, output_hidden_size, kQwenHiddenSize);
    ggml_tensor * consumer_output = ggml_mul_mat(ctx, consumer_weight, attention_output);
    REQUIRE(attention_output != nullptr);
    REQUIRE(consumer_weight != nullptr);
    REQUIRE(consumer_output != nullptr);

    ggml_cgraph * cgraph = ggml_new_graph(ctx);
    REQUIRE(cgraph != nullptr);
    ggml_build_forward_expand(cgraph, consumer_output);

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*cgraph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics));
    const ggml::hrx::CommandPlan & plan = scheduler.plan();
    REQUIRE(plan.valid());
    REQUIRE(plan.dispatches.size() == static_cast<size_t>(query_token_count + 1));
    REQUIRE(plan.transients.size() == 4);
    REQUIRE(plan.completion_counter_requests.size() == 1);

    REQUIRE(plan.transients[0].size == partial_scalar_bytes);
    REQUIRE(plan.transients[1].size == partial_scalar_bytes);
    REQUIRE(plan.transients[2].size == partial_output_bytes);
    REQUIRE(plan.transients[3].size == q8_output_bytes);
    REQUIRE(plan.completion_counter_requests[0].count == key_value_head_count);

    const ggml::hrx::Value * query_value       = imported.graph.values().find_tensor(attention.query);
    const ggml::hrx::Value * mask_value        = imported.graph.values().find_tensor(attention.mask);
    const ggml::hrx::Value * output_value      = imported.graph.values().find_tensor(attention.output);
    const ggml::hrx::Value * publication_value = imported.graph.values().find_tensor(attention_output);
    REQUIRE(query_value != nullptr);
    REQUIRE(mask_value != nullptr);
    REQUIRE(output_value != nullptr);
    REQUIRE(publication_value != nullptr);
    const ggml::hrx::CommandPlanAlternateValue * q8_alternate =
        ggml::hrx::find_alternate_value(imported.graph, plan, publication_value->id, GGML_TYPE_Q8_1, q8_output_bytes);
    REQUIRE(q8_alternate != nullptr);
    REQUIRE(q8_alternate->alternate_value == plan.transients[3].value);

    const size_t query_row_bytes  = static_cast<size_t>(query_hidden_size) * sizeof(float);
    const size_t mask_row_bytes   = static_cast<size_t>(key_value_token_count) * sizeof(ggml_fp16_t);
    const size_t output_row_bytes = static_cast<size_t>(output_hidden_size) * sizeof(float);
    for (int64_t row = 0; row < query_token_count; ++row) {
        const ggml::hrx::Dispatch & dispatch = plan.dispatches[static_cast<size_t>(row)];
        const char * expected_kernel         = "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8";
        REQUIRE(kernel_name_for_id(dispatch.kernel.kernel_id) == expected_kernel);
        REQUIRE(dispatch.kernel.workload_specialization == ggml::hrx::WorkloadSpecialization::Exact);
        REQUIRE(dispatch.kernel.integer_parameters.at("key_value_token_count") == key_value_token_count);
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.query_head_count") ==
                std::to_string(query_head_count));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.key_value_head_count") ==
                std::to_string(key_value_head_count));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.qk_head_size") ==
                std::to_string(qk_head_size));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.value_head_size") ==
                std::to_string(value_head_size));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.attention_scale") ==
                expected_config_value(scale == 0.0f ? 1.0f / std::sqrt(static_cast<float>(qk_head_size)) : scale));
        REQUIRE(dispatch.kernel.compile_parameters.at("ggml.flash_attention.decode.key_value_token_capacity") ==
                std::to_string(key_value_capacity));
        REQUIRE(dispatch.bindings.size() == 10);
        REQUIRE(dispatch.bindings[0].value == query_value->id);
        REQUIRE(dispatch.bindings[0].offset == static_cast<size_t>(row) * query_value->nb[1]);
        REQUIRE(dispatch.bindings[0].length == query_row_bytes);
        REQUIRE(dispatch.bindings[3].value == mask_value->id);
        REQUIRE(dispatch.bindings[3].offset == static_cast<size_t>(row) * mask_value->nb[1]);
        REQUIRE(dispatch.bindings[3].length == mask_row_bytes);
        REQUIRE(dispatch.bindings[8].value == output_value->id);
        REQUIRE(dispatch.bindings[8].offset == static_cast<size_t>(row) * output_value->nb[2]);
        REQUIRE(dispatch.bindings[8].length == output_row_bytes);
        REQUIRE(dispatch.bindings[9].value == q8_alternate->alternate_value);
        REQUIRE(dispatch.bindings[9].offset == static_cast<size_t>(row) * q8_row_bytes);
        REQUIRE(dispatch.bindings[9].length == q8_row_bytes);
    }

    ggml_free(ctx);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}

// engine#3580: phi-2's value head is 80 wide. The next_q8 decode-split kernel packs its q8 alternate per query head in
// 32-value blocks from the head's channel 0, which only lines up with the flattened row's blocks when the head width is
// a multiple of 32; the matcher publishes it only for a multiple of 64 (the q8 publish motif's declared contract, PR
// #532 review). A head of 80 or 96 (Phi-3) keeps the kernel (its f32 output is right, and it stays on HRX) but
// publishes no q8 alternate, while 64 and 128 keep the alternate. Host only: the plan is built for gfx1151 without a
// device.
static void run_decode_split_next_q8_head_size_checks() {
    static constexpr const char * kDisableQwenDispatchEnv = "GGML_HRX_DISABLE_QWEN_DISPATCH";
    const char *                  original_env            = std::getenv(kDisableQwenDispatchEnv);
    const bool                    had_original_env        = original_env != nullptr;
    const std::string             original_env_value      = had_original_env ? original_env : "";
    REQUIRE(setenv(kDisableQwenDispatchEnv, "1", 1) == 0);
    const auto attention_kernel = [](int64_t head_size, bool & has_q8_alternate) {
        ggml_init_params params = {};
        params.mem_size         = 128 * 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * ctx      = ggml_init(params);
        REQUIRE(ctx != nullptr);
        QwenFlashAttentionLayoutGraph attention =
            build_qwen_flash_attention_layout_graph(ctx, 1, 64, head_size, head_size, 0.0f);
        const int64_t output_hidden_size = 32 * head_size;
        ggml_tensor * attention_output   = ggml_reshape_2d(ctx, attention.output, output_hidden_size, 1);
        ggml_tensor * consumer_weight    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, output_hidden_size, kQwenHiddenSize);
        ggml_tensor * consumer_output    = ggml_mul_mat(ctx, consumer_weight, attention_output);
        ggml_cgraph * cgraph             = ggml_new_graph(ctx);
        ggml_build_forward_expand(cgraph, consumer_output);
        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*cgraph);
        REQUIRE(imported.valid());
        ggml::hrx::DispatchScheduler scheduler;
        REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
        std::string kernel;
        for (const ggml::hrx::Dispatch & dispatch : scheduler.plan().dispatches) {
            const std::string name = kernel_name_for_id(dispatch.kernel.kernel_id);
            if (name.find("flash_attention") != std::string::npos) {
                kernel = name;
            }
        }
        const ggml::hrx::Value * publication = imported.graph.values().find_tensor(attention_output);
        REQUIRE(publication != nullptr);
        const size_t q8_bytes = ggml_row_size(GGML_TYPE_Q8_1, output_hidden_size);
        has_q8_alternate = ggml::hrx::find_alternate_value(imported.graph, scheduler.plan(), publication->id,
                                                           GGML_TYPE_Q8_1, q8_bytes) != nullptr;
        ggml_free(ctx);
        return kernel;
    };
    const std::string next_q8 = "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8";
    bool              q8      = false;
    // phi-2: 80 wide, Phi-3: 96 wide - the same kernel on HRX, but no q8 alternate for the projection to read
    REQUIRE(attention_kernel(80, q8) == next_q8 && !q8);
    REQUIRE(attention_kernel(96, q8) == next_q8 && !q8);
    // multiples of 32 keep next_q8 and its q8 alternate, as before
    REQUIRE(attention_kernel(64, q8) == next_q8 && q8);
    REQUIRE(attention_kernel(128, q8) == next_q8 && q8);
    restore_environment_value(kDisableQwenDispatchEnv, had_original_env, original_env_value);
}

// engine#3380: the fused attention-output route is o_proj MUL_MAT -> residual ADD -> RMS_NORM -> MUL, then the next
// projection reads the normalized row as q8_1 x4. Its kernel accumulates the projection into the residual buffer
// (qwen3_moe.dense_quantized.output_accumulation=1, dispatch-qwen-matmul.cpp:437), so the residual input must be a
// value the plan owns: writing a caller-owned value is what the matcher refuses (#95). The shipped Qwen3-MoE graph
// supplies such a value -- inpSA is the layer input, produced inside the same graph (src/models/qwen3moe.cpp:83, 127,
// 155, 161). This builds the residual from a producer for the same reason. A leaf residual is a graph input
// (ValueKind::External) and is the one shape the matcher may not fuse; this row used one until engine#3380, so its own
// decline read as "selected in no configuration".
static void run_qwen_decode_attention_output_next_q8_scheduling_case(bool include_get_rows_selectors) {
    constexpr int64_t query_token_count     = 1;
    constexpr int64_t key_value_token_count = 512;
    constexpr int64_t attention_hidden_size = 4096;
    const size_t      attention_q8_bytes    = ggml_row_size(GGML_TYPE_Q8_1, attention_hidden_size);
    const size_t      next_q8_bytes         = ggml_row_size(GGML_TYPE_Q8_1, kQwenHiddenSize);

    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    QwenFlashAttentionLayoutGraph attention =
        build_qwen_flash_attention_layout_graph(ctx, query_token_count, key_value_token_count);
    ggml_tensor * attention_output = ggml_reshape_2d(ctx, attention.output, attention_hidden_size, query_token_count);
    ggml_tensor * output_weight    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, attention_hidden_size, kQwenHiddenSize);
    ggml_tensor * projection       = ggml_mul_mat(ctx, output_weight, attention_output);
    ggml_tensor * residual_left    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, query_token_count);
    ggml_tensor * residual_right   = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, query_token_count);
    ggml_tensor * residual_input   = ggml_add(ctx, residual_left, residual_right);
    ggml_tensor * selected_projection = projection;
    ggml_tensor * selected_residual   = residual_input;
    ggml_tensor * row_indices         = nullptr;
    if (include_get_rows_selectors) {
        row_indices         = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
        selected_projection = ggml_get_rows(ctx, projection, row_indices);
        selected_residual   = ggml_get_rows(ctx, residual_input, row_indices);
        REQUIRE(row_indices != nullptr);
        REQUIRE(selected_projection != nullptr);
        REQUIRE(selected_residual != nullptr);
    }
    ggml_tensor * residual    = ggml_add(ctx, selected_projection, selected_residual);
    ggml_tensor * norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor * rms         = ggml_rms_norm(ctx, residual, kQwenRmsNormEps);
    ggml_tensor * normalized  = ggml_mul(ctx, rms, norm_weight);
    ggml_tensor * next_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenHiddenSize);
    ggml_tensor * next_output = ggml_mul_mat(ctx, next_weight, normalized);
    REQUIRE(attention_output != nullptr);
    REQUIRE(output_weight != nullptr);
    REQUIRE(projection != nullptr);
    REQUIRE(residual_left != nullptr);
    REQUIRE(residual_right != nullptr);
    REQUIRE(residual_input != nullptr);
    REQUIRE(residual != nullptr);
    REQUIRE(norm_weight != nullptr);
    REQUIRE(rms != nullptr);
    REQUIRE(normalized != nullptr);
    REQUIRE(next_weight != nullptr);
    REQUIRE(next_output != nullptr);

    ggml_cgraph * cgraph = ggml_new_graph(ctx);
    REQUIRE(cgraph != nullptr);
    ggml_build_forward_expand(cgraph, next_output);

    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*cgraph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler           scheduler;
    ggml::hrx::DispatchScheduleDiagnostics diagnostics;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }, &diagnostics));
    const ggml::hrx::CommandPlan & plan = scheduler.plan();
    REQUIRE(plan.valid());
    const auto projection_it = std::find_if(plan.dispatches.begin(), plan.dispatches.end(), [](const auto & dispatch) {
        return kernel_name_for_id(dispatch.kernel.kernel_id) ==
               "qwen3_moe:qwen3_moe_dense_linear_q4k_q8_1_x4_next_q8";
    });
    // engine#3085: a tree that builds the private add-on has its own one-token MUL_MAT matchers, and hip.gemv_wide
    // (fused, 329) claims a one-token Q4_K projection whose q8_1 input already exists before this route at 300 is tried.
    // That is the shipped build; say what is no longer asserted instead of aborting on a name no add-on build produces.
    if (projection_it == plan.dispatches.end()) {
        for (const ggml::hrx::Dispatch & dispatch : plan.dispatches) {
            const std::string scheduled_name = kernel_name_for_id(dispatch.kernel.kernel_id);
            if (scheduled_name.compare(0, 4, "hip:") == 0) {
                std::fprintf(stderr,
                             "engine#3380: an add-on kernel (%s) is in this plan and the loom attention-output route is "
                             "not selected, so this row does NOT assert it (engine#3085 pattern; "
                             "GGML_HRX_LOG_DISPATCH=1 names the registration that took the node)\n",
                             scheduled_name.c_str());
                ggml_free(ctx);
                return;
            }
        }
    }
    REQUIRE(projection_it != plan.dispatches.end());
    // The residual's producer is a dispatch of its own: FA, residual, the fused route, the next projection.
    REQUIRE(plan.dispatches.size() == 4);
    REQUIRE(plan.completion_counter_requests.size() == 2);
    const ggml::hrx::Dispatch & projection_dispatch = *projection_it;
    REQUIRE(kernel_name_for_id(projection_dispatch.kernel.kernel_id) ==
            "qwen3_moe:qwen3_moe_dense_linear_q4k_q8_1_x4_next_q8");
    REQUIRE(projection_dispatch.kernel.integer_parameters.at("token_count") == query_token_count);
    REQUIRE(projection_dispatch.kernel.compile_parameters.at("qwen3_moe.dense_quantized.input_size") ==
            std::to_string(attention_hidden_size));
    REQUIRE(projection_dispatch.kernel.compile_parameters.at("qwen3_moe.dense_quantized.output_size") ==
            std::to_string(kQwenHiddenSize));
    REQUIRE(projection_dispatch.kernel.compile_parameters.at("qwen3_moe.dense_quantized.output_accumulation") == "1");
    REQUIRE(projection_dispatch.bindings.size() == 7);

    const ggml::hrx::Value * flash_output_value   = imported.graph.values().find_tensor(attention_output);
    const ggml::hrx::Value * residual_input_value = imported.graph.values().find_tensor(residual_input);
    const ggml::hrx::Value * residual_value       = imported.graph.values().find_tensor(residual);
    const ggml::hrx::Value * normalized_value     = imported.graph.values().find_tensor(normalized);
    REQUIRE(flash_output_value != nullptr);
    REQUIRE(residual_input_value != nullptr);
    // The property the leaf fixture lacked, and the reason the matcher refused it: only a graph-internal value may be
    // the in-place residual target (dispatch-qwen-matmul.cpp's residual clause, #95).
    REQUIRE(residual_input_value->kind == ggml::hrx::ValueKind::Transient);
    REQUIRE(residual_value != nullptr);
    REQUIRE(normalized_value != nullptr);
    const ggml::hrx::CommandPlanAlternateValue * attention_q8 =
        ggml::hrx::find_alternate_value(imported.graph, plan, flash_output_value->id, GGML_TYPE_Q8_1,
                                        attention_q8_bytes);
    const ggml::hrx::CommandPlanAlternateValue * next_q8 =
        ggml::hrx::find_alternate_value(imported.graph, plan, normalized_value->id, GGML_TYPE_Q8_1, next_q8_bytes);
    REQUIRE(attention_q8 != nullptr);
    REQUIRE(next_q8 != nullptr);
    REQUIRE(projection_dispatch.bindings[0].value == attention_q8->alternate_value);
    REQUIRE(projection_dispatch.bindings[2].value == residual_value->id);
    REQUIRE(projection_dispatch.bindings[4].value == normalized_value->id);
    REQUIRE(projection_dispatch.bindings[6].value == next_q8->alternate_value);

    const ggml::hrx::Value * aliased_residual = imported.graph.values().find(residual_value->id);
    REQUIRE(aliased_residual != nullptr);
    REQUIRE(aliased_residual->alias_source == residual_input_value->id);

    ggml_free(ctx);
}

static void run_add_f32_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params cpu_params = {};
    cpu_params.mem_size         = 256 * 1024;
    cpu_params.no_alloc         = true;
    ggml_init_params hrx_params = cpu_params;
    ggml_context *   cpu_ctx    = ggml_init(cpu_params);
    ggml_context *   hrx_ctx    = ggml_init(hrx_params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t element_count = 257;
    ggml_tensor *     cpu_a         = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     cpu_b         = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     cpu_output    = ggml_add(cpu_ctx, cpu_a, cpu_b);
    ggml_tensor *     hrx_a         = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     hrx_b         = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor *     hrx_output    = ggml_add(hrx_ctx, hrx_a, hrx_b);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> a = make_pattern_f32(element_count, 1, 0.125f);
    const std::vector<float> b = make_pattern_f32(element_count, 2, 0.25f);
    set_tensor_pair_bytes(cpu_backend, cpu_a, hrx_backend, hrx_a, a.data(), a.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_b, hrx_backend, hrx_b, b.data(), b.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

// One-token decode whose recurrent state is read in place from the cache rows it is written back to (llama.cpp#388's
// identity view) must update those rows in place, without the "new state -> cache" copy; a gathered state (its own
// tensor) keeps the out-of-place kernel and the copy. Both against the CPU backend over chained steps, two sequences.
static void run_gdn_decode_state_in_place_case(bool in_place) {
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t hrx = ggml_backend_hrx_init(0);
    REQUIRE(hrx != nullptr);
    constexpr int64_t width      = 128;
    constexpr int64_t heads      = 2;
    constexpr int64_t seqs       = 2;
    constexpr int64_t hidden     = 3 * width * heads;
    constexpr int64_t state_size = width * width * heads;
    struct fixture {
        ggml_context * ctx = nullptr;
        ggml_cgraph *  graph = nullptr;
        ggml_tensor *  raw = nullptr, * g = nullptr, * beta = nullptr, * bias = nullptr, * decay = nullptr;
        ggml_tensor *  cache = nullptr, * state = nullptr, * attention = nullptr;
        ggml_backend_buffer_t buffer = nullptr;
    };
    const auto build = [&](ggml_backend_t backend) {
        fixture f;
        f.ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
        REQUIRE(f.ctx != nullptr);
        f.raw = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, hidden, seqs);
        const auto view = [&](size_t offset) {
            return ggml_view_4d(f.ctx, f.raw, width, heads, 1, seqs, width * sizeof(float), hidden * sizeof(float),
                                hidden * sizeof(float), offset);
        };
        ggml_tensor * q = view(0);
        ggml_tensor * k = view(width * heads * sizeof(float));
        ggml_tensor * v = view(2 * width * heads * sizeof(float));
        f.g     = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, heads, seqs);
        f.beta  = ggml_dup_tensor(f.ctx, f.g);
        f.bias  = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, heads);
        f.decay = ggml_dup_tensor(f.ctx, f.bias);
        // the model's gate chain: softplus(alpha + dt) * A, sigmoid(beta), L2-normalised q / k
        ggml_tensor * gate = ggml_mul(
            f.ctx, ggml_softplus(f.ctx, ggml_add(f.ctx, ggml_reshape_3d(f.ctx, f.g, heads, 1, seqs), f.bias)), f.decay);
        gate               = ggml_reshape_4d(f.ctx, gate, 1, heads, 1, seqs);
        ggml_tensor * beta = ggml_sigmoid(f.ctx, ggml_reshape_4d(f.ctx, f.beta, 1, heads, 1, seqs));
        q                  = ggml_l2_norm(f.ctx, q, 1.e-6f);
        k                  = ggml_l2_norm(f.ctx, k, 1.e-6f);
        f.cache = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, state_size, seqs);
        ggml_tensor * state_rows = nullptr;
        if (in_place) {
            state_rows = ggml_view_2d(f.ctx, f.cache, state_size, seqs, f.cache->nb[1], 0);
        } else {
            f.state    = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, state_size, seqs);
            state_rows = f.state;
        }
        ggml_tensor * state = ggml_reshape_4d(f.ctx, state_rows, width, width, heads, seqs);
        ggml_tensor * gdn   = ggml_gated_delta_net(f.ctx, q, k, v, gate, beta, state, 1);
        f.attention = ggml_view_4d(f.ctx, gdn, width, heads, 1, seqs, width * sizeof(float), width * heads * sizeof(float),
                                   width * heads * sizeof(float), 0);
        ggml_tensor * new_state = ggml_view_2d(f.ctx, gdn, state_size, seqs, state_size * sizeof(float),
                                               width * heads * seqs * sizeof(float));
        f.graph = ggml_new_graph(f.ctx);
        ggml_build_forward_expand(f.graph,
                                  ggml_cpy(f.ctx, new_state, ggml_view_2d(f.ctx, f.cache, state_size, seqs, f.cache->nb[1], 0)));
        f.attention = ggml_scale(f.ctx, f.attention, 0.5f);
        ggml_build_forward_expand(f.graph, f.attention);
        f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
        REQUIRE(f.buffer != nullptr);
        return f;
    };
    fixture c = build(cpu);
    fixture h = build(hrx);
    const auto sequence = scheduled_kernel_sequence(h.graph);
    const auto has      = [&](const char * name) { return std::find(sequence.begin(), sequence.end(), name) != sequence.end(); };
    const bool inplace_kernel = has("loom_libs:llm_gated_delta_net_f32_wmma_head128_inplace") ||
                                has("loom_libs:llm_gated_delta_net_f32_wmma_head128_inplace_projection_epilogue");
    const bool copy_kernel = has("loom_libs:ggml_copy_f32");
    if (inplace_kernel != in_place || copy_kernel == in_place) {
        for (const std::string & name : sequence) {
            std::fprintf(stderr, "  scheduled %s\n", name.c_str());
        }
    }
    REQUIRE(inplace_kernel == in_place);
    REQUIRE(copy_kernel == !in_place);

    const auto set = [&](ggml_tensor * ct, ggml_tensor * ht, const std::vector<float> & values) {
        set_tensor_pair_bytes(cpu, ct, hrx, ht, values.data(), values.size() * sizeof(float));
    };
    const auto initial = make_pattern_f32(state_size * seqs, 23, 0.015625f);
    set(c.cache, h.cache, initial);
    if (!in_place) {
        set(c.state, h.state, initial);
    }
    set(c.bias, h.bias, std::vector<float>(heads, 0.0f));
    set(c.decay, h.decay, { -1.0f, -0.5f });
    for (int step = 0; step < 4; ++step) {  // each step reads the state the previous one wrote
        set(c.raw, h.raw, make_pattern_f32(hidden * seqs, 31 + step, 0.03125f));
        std::vector<float> gate(heads * seqs), beta(heads * seqs);
        for (size_t i = 0; i < gate.size(); ++i) {
            gate[i] = -0.1f - 0.05f * (float) i - 0.02f * (float) step;
            beta[i] = 0.4f + 0.05f * (float) i;
        }
        set(c.g, h.g, gate);
        set(c.beta, h.beta, beta);
        REQUIRE(ggml_backend_graph_compute(cpu, c.graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx, h.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu);
        ggml_backend_synchronize(hrx);
        require_close(get_f32_tensor(hrx, h.attention), get_f32_tensor(cpu, c.attention), 5.0e-4f);
        require_close(get_f32_tensor(hrx, h.cache), get_f32_tensor(cpu, c.cache), 5.0e-4f);
        if (!in_place) {  // the gathered form reads its own state: carry the written rows forward like a gather would
            const auto rows = get_f32_tensor(cpu, c.cache);
            set(c.state, h.state, rows);
        }
    }
    ggml_backend_buffer_free(c.buffer);
    ggml_backend_buffer_free(h.buffer);
    ggml_free(c.ctx);
    ggml_free(h.ctx);
    ggml_backend_free(cpu);
    ggml_backend_free(hrx);
}

static void run_gdn_snapshot_cpu_reference_case(int64_t tokens, bool rms_scale_norm = false) {
    ggml_backend_t cpu = init_cpu_backend();
    ggml_backend_t hrx = ggml_backend_hrx_init(0);
    REQUIRE(hrx != nullptr);
    constexpr int64_t width = 128;
    constexpr int64_t heads = 2;
    constexpr int64_t state_size = width * width * heads;
    constexpr size_t state_bytes = state_size * sizeof(float);
    struct fixture {
        ggml_context * ctx;
        ggml_cgraph * graph;
        ggml_tensor * raw;
        ggml_tensor * bias;
        ggml_tensor * decay;
        ggml_tensor * q;
        ggml_tensor * k;
        ggml_tensor * v;
        ggml_tensor * g;
        ggml_tensor * beta;
        ggml_tensor * state;
        ggml_tensor * cache;
        ggml_tensor * attention;
        ggml_backend_buffer_t buffer;
    };
    const auto build = [&](ggml_backend_t backend) {
        fixture f{};
        f.ctx = ggml_init({ 2 * 1024 * 1024, nullptr, true });
        REQUIRE(f.ctx != nullptr);
        constexpr int64_t hidden = 3 * width * heads;
        f.raw = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, hidden, tokens);
        const auto view = [&](size_t offset) {
            return ggml_view_4d(f.ctx, f.raw, width, heads, tokens, 1,
                    width * sizeof(float), hidden * sizeof(float), hidden * tokens * sizeof(float), offset);
        };
        f.q = view(0);
        f.k = view(width * heads * sizeof(float));
        f.v = view(2 * width * heads * sizeof(float));
        f.g = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, heads, tokens);
        f.beta = ggml_dup_tensor(f.ctx, f.g);
        f.bias = ggml_new_tensor_1d(f.ctx, GGML_TYPE_F32, heads);
        f.decay = ggml_dup_tensor(f.ctx, f.bias);
        auto * gate = ggml_mul(f.ctx, ggml_softplus(f.ctx, ggml_add(f.ctx,
                ggml_reshape_3d(f.ctx, f.g, heads, tokens, 1), f.bias)), f.decay);
        gate = ggml_reshape_4d(f.ctx, gate, 1, heads, tokens, 1);
        auto * beta = ggml_sigmoid(f.ctx, ggml_reshape_4d(f.ctx, f.beta, 1, heads, tokens, 1));
        f.state = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, state_size, 1);
        auto * state = ggml_reshape_4d(f.ctx, f.state, width, width, heads, 1);
        f.cache = ggml_new_tensor_2d(f.ctx, GGML_TYPE_F32, state_size, tokens);
        const auto normalize = [&](ggml_tensor * input) {
            if (rms_scale_norm) {
                return ggml_scale(f.ctx, ggml_rms_norm(f.ctx, input, 1.e-6f / width), 1.0f / std::sqrt(float(width)));
            }
            return ggml_l2_norm(f.ctx, input, 1.e-6f);
        };
        auto * gdn = ggml_gated_delta_net(f.ctx, normalize(f.q), normalize(f.k), f.v, gate, beta, state, tokens);
        f.attention = ggml_view_4d(f.ctx, gdn, width, heads, tokens, 1,
                width * sizeof(float), width * heads * sizeof(float), width * heads * tokens * sizeof(float), 0);
        auto * snapshots = ggml_view_3d(f.ctx, gdn, state_size, 1, tokens,
                state_bytes, state_bytes, width * heads * tokens * sizeof(float));
        auto * target = ggml_view_3d(f.ctx, f.cache, state_size, 1, tokens, state_bytes, state_bytes, 0);
        f.graph = ggml_new_graph(f.ctx);
        ggml_build_forward_expand(f.graph, ggml_cpy(f.ctx, snapshots, target));
        f.attention = ggml_scale(f.ctx, f.attention, 0.5f);
        ggml_build_forward_expand(f.graph, f.attention);
        f.buffer = ggml_backend_alloc_ctx_tensors(f.ctx, backend);
        REQUIRE(f.buffer != nullptr);
        return f;
    };
    fixture c = build(cpu);
    fixture h = build(hrx);
    require_kernel_subsequence(scheduled_kernel_sequence(h.graph),
            { "loom_libs:llm_gated_delta_net_f32_wmma_head128_snapshot_projection_epilogue" });
    const auto q = make_pattern_f32(width * heads * tokens, 31, 0.03125f);
    const auto k = make_pattern_f32(q.size(), 19, 0.046875f);
    const auto v = make_pattern_f32(q.size(), 17, 0.03125f);
    const auto state = make_pattern_f32(state_size, 23, 0.015625f);
    std::vector<float> gate(heads * tokens, -0.1f);
    const std::vector<float> beta(heads * tokens, 0.5f);
    const auto set = [&](ggml_tensor * ct, ggml_tensor * ht, const std::vector<float> & values) {
        set_tensor_pair_bytes(cpu, ct, hrx, ht, values.data(), values.size() * sizeof(float));
    };
    std::vector<float> raw(3 * q.size());
    const size_t row_width = width * heads;
    for (int64_t t = 0; t < tokens; ++t) {
        std::copy_n(q.data() + t * row_width, row_width, raw.data() + 3 * t * row_width);
        std::copy_n(k.data() + t * row_width, row_width, raw.data() + (3 * t + 1) * row_width);
        std::copy_n(v.data() + t * row_width, row_width, raw.data() + (3 * t + 2) * row_width);
    }
    set(c.raw, h.raw, raw);
    set(c.g, h.g, gate);
    set(c.beta, h.beta, beta);
    set(c.bias, h.bias, std::vector<float>(heads, 0.0f));
    // The second head underflows cumulative decay, while the first retains ordinary decay.
    set(c.decay, h.decay, { -1.0f, -200.0f });
    set(c.state, h.state, state);
    const auto compute_and_compare = [&] {
        REQUIRE(ggml_backend_graph_compute(cpu, c.graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx, h.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu);
        ggml_backend_synchronize(hrx);
        require_close(get_f32_tensor(hrx, h.attention), get_f32_tensor(cpu, c.attention), 5.0e-4f);
        require_close(get_f32_tensor(hrx, h.cache), get_f32_tensor(cpu, c.cache), 5.0e-4f);
    };
    compute_and_compare();

    // Keep later contributions alive after the first cumulative decay underflows.
    for (int64_t t = 1; t < tokens; ++t) {
        gate[t * heads + 1] = -6.0f + 0.1f * t;
    }
    set(c.g, h.g, gate);
    for (float & value : raw) {
        value *= -0.75f;
    }
    set(c.raw, h.raw, raw);
    compute_and_compare();
    const auto cpu_snapshots = get_f32_tensor(cpu, c.cache);
    const auto hrx_snapshots = get_f32_tensor(hrx, h.cache);

    // Snapshots are newest first. Continue independently from every accepted prefix.
    // Mild decay makes the resumed output sensitive to the restored state.
    set(c.decay, h.decay, { -1.0f, -1.0f });
    for (int64_t accepted = 0; accepted <= tokens; ++accepted) {
        const size_t offset = (tokens - accepted) * state_size;
        const float * cpu_state = accepted == 0 ? state.data() : cpu_snapshots.data() + offset;
        const float * hrx_state = accepted == 0 ? state.data() : hrx_snapshots.data() + offset;
        ggml_backend_tensor_set(c.state, cpu_state, 0, state_bytes);
        ggml_backend_tensor_set(h.state, hrx_state, 0, state_bytes);
        compute_and_compare();
    }
    if (rms_scale_norm) {
        // Small Q/K rows distinguish additive epsilon from the old L2 clamp.
        for (int64_t t = 0; t < tokens; ++t) {
            for (size_t i = 0; i < 2 * row_width; ++i) {
                raw[3 * t * row_width + i] *= t == 0 ? 0.0f : 1.e-4f;
            }
        }
        set(c.raw, h.raw, raw);
        set(c.state, h.state, state);
        compute_and_compare();
    }
    for (auto * f : { &c, &h }) {
        ggml_backend_buffer_free(f->buffer);
        ggml_free(f->ctx);
    }
    ggml_backend_free(cpu);
    ggml_backend_free(hrx);
}

static void run_dynamic_generic_ops_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t element_count = 257;
    ggml_tensor * cpu_input = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * hrx_input = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * cpu_unary = ggml_sqr(cpu_ctx, cpu_input);
    ggml_tensor * hrx_unary = ggml_sqr(hrx_ctx, hrx_input);
    ggml_tensor * cpu_copy_target = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * hrx_copy_target = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, element_count);
    ggml_tensor * cpu_copy = ggml_cpy(cpu_ctx, cpu_input, cpu_copy_target);
    ggml_tensor * hrx_copy = ggml_cpy(hrx_ctx, hrx_input, hrx_copy_target);
    ggml_tensor * cpu_dup = ggml_dup(cpu_ctx, cpu_input);
    ggml_tensor * hrx_dup = ggml_dup(hrx_ctx, hrx_input);
    ggml_tensor * cpu_concat_lhs = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, 64, 7);
    ggml_tensor * cpu_concat_rhs = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, 32, 7);
    ggml_tensor * hrx_concat_lhs = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, 64, 7);
    ggml_tensor * hrx_concat_rhs = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, 32, 7);
    ggml_tensor * cpu_concat = ggml_concat(cpu_ctx, cpu_concat_lhs, cpu_concat_rhs, 0);
    ggml_tensor * hrx_concat = ggml_concat(hrx_ctx, hrx_concat_lhs, hrx_concat_rhs, 0);
    REQUIRE(cpu_unary != nullptr && hrx_unary != nullptr);
    REQUIRE(cpu_copy != nullptr && hrx_copy != nullptr);
    REQUIRE(cpu_dup != nullptr);
    REQUIRE(hrx_dup != nullptr);
    REQUIRE(ggml_backend_supports_op(hrx_backend, hrx_dup));
    REQUIRE(cpu_concat != nullptr && hrx_concat != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr && hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_unary);
    ggml_build_forward_expand(cpu_graph, cpu_copy);
    ggml_build_forward_expand(cpu_graph, cpu_dup);
    ggml_build_forward_expand(cpu_graph, cpu_concat);
    ggml_build_forward_expand(hrx_graph, hrx_unary);
    ggml_build_forward_expand(hrx_graph, hrx_copy);
    ggml_build_forward_expand(hrx_graph, hrx_dup);
    ggml_build_forward_expand(hrx_graph, hrx_concat);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "loom_libs:ggml_unary_f32", "loom_libs:ggml_copy_f32", "loom_libs:ggml_copy_f32",
                                 "loom_libs:ggml_concat_dim0_f32" });
    // engine#3382: unary and copy take element_count as a workload argument, so one program serves any count.
    // concat_dim0's compiled kernel reads row_count as a compile-time config, so its dispatch stays Exact.
    for (const auto & row : { std::pair<const char *, ggml::hrx::WorkloadSpecialization>{
                                  "loom_libs:ggml_unary_f32", ggml::hrx::WorkloadSpecialization::Dynamic },
                              { "loom_libs:ggml_copy_f32", ggml::hrx::WorkloadSpecialization::Dynamic },
                              { "loom_libs:ggml_concat_dim0_f32", ggml::hrx::WorkloadSpecialization::Exact } }) {
        const ggml::hrx::KernelSpecialization specialization =
            scheduled_kernel_specialization(hrx_graph, row.first);
        REQUIRE(specialization.workload_specialization == row.second);
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr && hrx_buffer != nullptr);
    const std::vector<float> input = make_pattern_f32(element_count, 73, 0.03125f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    const std::vector<float> concat_lhs = make_pattern_f32(64 * 7, 79, 0.015625f);
    const std::vector<float> concat_rhs = make_pattern_f32(32 * 7, 83, 0.0234375f);
    set_tensor_pair_bytes(cpu_backend, cpu_concat_lhs, hrx_backend, hrx_concat_lhs, concat_lhs.data(),
                          concat_lhs.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_concat_rhs, hrx_backend, hrx_concat_rhs, concat_rhs.data(),
                          concat_rhs.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_unary), get_f32_tensor(cpu_backend, cpu_unary), 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_copy), get_f32_tensor(cpu_backend, cpu_copy), 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_dup), get_f32_tensor(cpu_backend, cpu_dup), 0.0f);
    require_close(get_f32_tensor(hrx_backend, hrx_concat), get_f32_tensor(cpu_backend, cpu_concat), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_view_mul_f32_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t hidden_size = 2048;
    constexpr int64_t token_count = 2;
    ggml_tensor *     cpu_source  = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, hidden_size, 3, token_count);
    ggml_tensor *     hrx_source  = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, hidden_size, 3, token_count);
    REQUIRE(cpu_source != nullptr);
    REQUIRE(hrx_source != nullptr);
    ggml_tensor * cpu_lhs = ggml_view_2d(cpu_ctx, cpu_source, hidden_size, token_count, cpu_source->nb[2], 0);
    ggml_tensor * cpu_rhs =
        ggml_view_2d(cpu_ctx, cpu_source, hidden_size, token_count, cpu_source->nb[2], 2 * cpu_source->nb[1]);
    ggml_tensor * hrx_lhs = ggml_view_2d(hrx_ctx, hrx_source, hidden_size, token_count, hrx_source->nb[2], 0);
    ggml_tensor * hrx_rhs =
        ggml_view_2d(hrx_ctx, hrx_source, hidden_size, token_count, hrx_source->nb[2], 2 * hrx_source->nb[1]);
    REQUIRE(cpu_lhs != nullptr);
    REQUIRE(cpu_rhs != nullptr);
    REQUIRE(hrx_lhs != nullptr);
    REQUIRE(hrx_rhs != nullptr);
    ggml_tensor * cpu_output = ggml_mul(cpu_ctx, cpu_lhs, cpu_rhs);
    ggml_tensor * hrx_output = ggml_mul(hrx_ctx, hrx_lhs, hrx_rhs);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> source = make_pattern_f32(hidden_size * 3 * token_count, 19, 0.015625f);
    set_tensor_pair_bytes(cpu_backend, cpu_source, hrx_backend, hrx_source, source.data(),
                          source.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_glu_split_f32_cpu_reference_case(ggml_glu_op glu_op) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 256 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t hidden_size = 256;
    constexpr int64_t token_count = 3;
    ggml_tensor *     cpu_gate    = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     cpu_up      = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     cpu_output  = ggml_glu_split(cpu_ctx, cpu_gate, cpu_up, glu_op);
    ggml_tensor *     hrx_gate    = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     hrx_up      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
    ggml_tensor *     hrx_output  = ggml_glu_split(hrx_ctx, hrx_gate, hrx_up, glu_op);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> gate = make_pattern_f32(hidden_size * token_count, 21, 0.02f);
    const std::vector<float> up   = make_pattern_f32(hidden_size * token_count, 22, 0.03f);
    set_tensor_pair_bytes(cpu_backend, cpu_gate, hrx_backend, hrx_gate, gate.data(), gate.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_up, hrx_backend, hrx_up, up.data(), up.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_glu_packed_f32_cpu_reference_case(ggml_glu_op glu_op,
                                                  bool        swapped,
                                                  int64_t     hidden_size = 256,
                                                  int64_t     token_count = 3) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(16 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, 2 * hidden_size, token_count);
    ggml_tensor * cpu_output = ggml_glu(cpu_ctx, cpu_input, glu_op, swapped);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, 2 * hidden_size, token_count);
    ggml_tensor * hrx_output = ggml_glu(hrx_ctx, hrx_input, glu_op, swapped);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input =
        make_pattern_f32(static_cast<size_t>(2 * hidden_size * token_count), swapped ? 24 : 23, 0.02f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_gather_add_f32_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t hidden_size        = 256;
    constexpr int64_t source_token_count = 11;
    constexpr int64_t output_token_count = 5;
    ggml_tensor *     cpu_a              = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor *     cpu_b              = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor *     cpu_ids            = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, output_token_count);
    ggml_tensor *     cpu_rows_a         = ggml_get_rows(cpu_ctx, cpu_a, cpu_ids);
    ggml_tensor *     cpu_rows_b         = ggml_get_rows(cpu_ctx, cpu_b, cpu_ids);
    ggml_tensor *     cpu_output         = ggml_add(cpu_ctx, cpu_rows_a, cpu_rows_b);

    ggml_tensor * hrx_a      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor * hrx_b      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, source_token_count);
    ggml_tensor * hrx_ids    = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, output_token_count);
    ggml_tensor * hrx_rows_a = ggml_get_rows(hrx_ctx, hrx_a, hrx_ids);
    ggml_tensor * hrx_rows_b = ggml_get_rows(hrx_ctx, hrx_b, hrx_ids);
    ggml_tensor * hrx_output = ggml_add(hrx_ctx, hrx_rows_a, hrx_rows_b);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "hrx:ggml_gather_add_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float>   a   = make_pattern_f32(hidden_size * source_token_count, 3, 0.05f);
    const std::vector<float>   b   = make_pattern_f32(hidden_size * source_token_count, 4, 0.075f);
    const std::vector<int32_t> ids = { 9, 3, 7, 1, 5 };
    set_tensor_pair_bytes(cpu_backend, cpu_a, hrx_backend, hrx_a, a.data(), a.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_b, hrx_backend, hrx_b, b.data(), b.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_scale_add_f32_cpu_reference_case(bool strided_residual) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 512 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t width          = 257;
    constexpr int64_t token_count    = 3;
    constexpr int64_t residual_width = 320;
    ggml_tensor *     cpu_input      = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, width, token_count);
    ggml_tensor *     hrx_input      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, width, token_count);
    ggml_tensor *     cpu_residual_storage =
        ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, strided_residual ? residual_width : width, token_count);
    ggml_tensor * hrx_residual_storage =
        ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, strided_residual ? residual_width : width, token_count);
    ggml_tensor * cpu_residual = strided_residual ? ggml_view_2d(cpu_ctx, cpu_residual_storage, width, token_count,
                                                                 cpu_residual_storage->nb[1], 0) :
                                                    cpu_residual_storage;
    ggml_tensor * hrx_residual = strided_residual ? ggml_view_2d(hrx_ctx, hrx_residual_storage, width, token_count,
                                                                 hrx_residual_storage->nb[1], 0) :
                                                    hrx_residual_storage;
    ggml_tensor * cpu_scaled   = ggml_scale_bias(cpu_ctx, cpu_input, 0.177800179f, -0.125f);
    ggml_tensor * hrx_scaled   = ggml_scale_bias(hrx_ctx, hrx_input, 0.177800179f, -0.125f);
    ggml_tensor * cpu_output   = ggml_add(cpu_ctx, cpu_scaled, cpu_residual);
    ggml_tensor * hrx_output   = ggml_add(hrx_ctx, hrx_scaled, hrx_residual);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    // engine#2774: the fused scale-add has no registration; scale and add run apart.
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "loom_libs:ggml_scale_f32", "loom_libs:ggml_binary_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input = make_pattern_f32(width * token_count, 31, 0.03125f);
    const std::vector<float> residual =
        make_pattern_f32((strided_residual ? residual_width : width) * token_count, 37, 0.046875f);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_residual_storage, hrx_backend, hrx_residual_storage, residual.data(),
                          residual.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 0.0f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

// engine#3122, the other direction: a match that does NOT extend past its root keeps the read-back exemption, so a
// requested root value still gets its route. Without this arm the cheapest way to make the case above pass
// is to drop the exemption entirely -- which would send every extended match to the unfused path and turn a
// correctness fix into a silent performance regression nobody attributes to it.
static void run_get_rows_root_readback_survives_case() {
    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 256, 8);
    ggml_tensor * ids    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 6);
    ggml_tensor * output = ggml_get_rows(ctx, weight, ids);
    REQUIRE(weight != nullptr && ids != nullptr && output != nullptr);
    ggml_set_output(output);
    ggml_set_name(output, "hrx-readback.rows");   // requested, but nothing inside the match consumes it

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    // The match is its own root and writes this value, so the read-back exemption still applies and the kernel runs.
    // That is the positive control: without it, the cheapest way to make the `get_rows_scale` rows pass is to drop the
    // exemption entirely, which would send every extended match to the unfused path.
    //
    // The kernel here is the SingleOp registration (`common.get_rows.f32`), not the Fused one (`…f32_next`, priority
    // 150): that matcher requires a consumer demanding an alternate of this value
    // (`collect_alternate_demands(graph, *match.output)` non-empty, dispatch-get-rows.cpp), and this fixture's output
    // is the graph output with no consumer at all — so it declines by construction, on the unpatched tree as well.
    // Measured, not assumed: with the engine#3122 patch in place this row schedules
    // `loom_libs:ggml_get_rows_f32`, i.e. the requested value did NOT cost the fusion its exemption.
    //
    // Mutation-tested, not merely argued: relinking libggml-hrx.so with `root_output_confined_to_match()` forced to
    // false -- i.e. dropping the exemption -- makes this row fail, and the failure names why nothing can stand in for
    // the declined registration:
    //   attempt common.get_rows.f32 matched=0
    //     covered: 0
    //   scheduler error: unsupported HRX node 0: GET_ROWS output=... <-GET_ROWS inputs=[...] consumers=[]
    // Every other registration in the attempt list is `matched=0` too, so no other kernel carries this name. That is
    // what makes the row a control rather than a decoration: deleting the exemption cannot be the cheap way to make
    // the engine#3122 rows green.
    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_get_rows_f32" });
    ggml_free(ctx);
}

static void run_get_rows_f32_cpu_reference_case(ggml_type weight_type,
                                                int64_t   hidden_size      = kQwenHiddenSize,
                                                int64_t   vocabulary_count = 64,
                                                int64_t   token_count      = 7) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, hidden_size, vocabulary_count);
    ggml_tensor * cpu_ids    = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * cpu_output = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, hidden_size, vocabulary_count);
    ggml_tensor * hrx_ids    = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * hrx_output = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_get_rows_f32" });
    const ggml::hrx::KernelSpecialization specialization =
        scheduled_kernel_specialization(hrx_graph, "loom_libs:ggml_get_rows_f32");
    REQUIRE(specialization.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
    int64_t expected_token_capacity = 1;
    while (expected_token_capacity < token_count) {
        expected_token_capacity *= 2;
    }
    REQUIRE(specialization.compile_parameters.at("ggml.get_rows_f32.token_capacity") ==
            std::to_string(expected_token_capacity));

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, hidden_size, vocabulary_count, 5);
    std::vector<int32_t>       ids(static_cast<size_t>(token_count));
    for (int64_t i = 0; i < token_count; ++i) {
        ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 17 + 3) % vocabulary_count);
    }
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 5.0e-4f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_get_rows_q8_1_zero_weight_case() {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t vocabulary_count = 64;
    constexpr int64_t hidden_size      = kQwenHiddenSize;
    constexpr int64_t token_count      = 7;
    ggml_tensor *     weight           = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q8_1, hidden_size, vocabulary_count);
    ggml_tensor *     ids              = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor *     output           = ggml_get_rows(hrx_ctx, weight, ids);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(hrx_ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);

    require_kernel_subsequence(scheduled_kernel_sequence(graph), { "loom_libs:ggml_get_rows_f32" });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const std::vector<uint8_t> weight_bytes(ggml_nbytes(weight), 0);
    const std::vector<int32_t> id_values = { 3, 17, 29, 41, 53, 7, 19 };
    set_tensor_bytes(hrx_backend, weight, weight_bytes.data(), weight_bytes.size());
    set_tensor_bytes(hrx_backend, ids, id_values.data(), id_values.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, output),
                  std::vector<float>(static_cast<size_t>(hidden_size * token_count), 0.0f), 0.0f, 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(hrx_ctx);
    ggml_backend_free(hrx_backend);
}

static void run_get_rows_scale_f32_cpu_reference_case(ggml_type weight_type = GGML_TYPE_F32,
                                                      int64_t   hidden_size = 256,
                                                      int64_t   row_count   = 8,
                                                      int64_t   token_count = 6) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 4 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    const float scale = weight_type == GGML_TYPE_Q5_1 ? 25.2982216f : 0.177800179f;
    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, hidden_size, row_count);
    ggml_tensor * cpu_ids    = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * cpu_rows   = ggml_get_rows(cpu_ctx, cpu_weight, cpu_ids);
    ggml_tensor * cpu_output = ggml_scale(cpu_ctx, cpu_rows, scale);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, hidden_size, row_count);
    ggml_tensor * hrx_ids    = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
    ggml_tensor * hrx_rows   = ggml_get_rows(hrx_ctx, hrx_weight, hrx_ids);
    ggml_tensor * hrx_output = ggml_scale(hrx_ctx, hrx_rows, scale);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);
    ggml_set_output(cpu_rows);
    ggml_set_output(hrx_rows);
    // engine#3122: `ggml_set_output()` marks the value as one the caller reads, but this backend's read-back protocol is
    // the NAME (engine#1259): a fused match may not swallow an `hrx-readback.` value. Without the name the flag alone is
    // not enough -- and with it, the only correct route here is the UNFUSED pair, because the fused `get_rows`+`scale`
    // dispatch keeps this value inside its own program.
    ggml_set_name(cpu_rows, "hrx-readback.rows");
    ggml_set_name(hrx_rows, "hrx-readback.rows");

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);
    // ...and therefore the plan must be the unfused pair: get_rows writes the value the caller asked for, then scale.
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "loom_libs:ggml_get_rows_f32", "loom_libs:ggml_scale_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, hidden_size, row_count, 9);
    const std::vector<int32_t> ids    = { 0, static_cast<int32_t>(row_count - 1), 2,
                                          2, static_cast<int32_t>(row_count - 2), 1 };
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const float tolerance = weight_type == GGML_TYPE_F32 ? 0.0f : 5.0e-4f;
    require_close(get_f32_tensor(hrx_backend, hrx_rows), get_f32_tensor(cpu_backend, cpu_rows), tolerance);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), tolerance);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

// engine#3340: the FUSED get_rows + scale route on CPU's reference. The case above has to name its rows `hrx-readback.`
// (engine#3122), which forces the unfused pair, so before this nothing compared the fused kernel's VALUE against the
// CPU: MiniCPM4-8B's last layer (Granite graph: get_rows(attn_out, out_ids) -> scale(residual_scale) -> add with
// get_rows(residual, out_ids)) came back with the scaled term missing. `computed_table` makes the table an f32
// intermediate (as attn_out is) instead of a graph input; `residual_add` adds the second get_rows, as the model does.
static void run_get_rows_scale_fused_case(int64_t hidden_size, int64_t row_count, int64_t token_count,
                                          bool computed_table, bool residual_add) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 8 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr float kScale = 0.247487372f;  // MiniCPM4-8B's residual_scale, 1.4 / sqrt(32)
    struct G {
        ggml_tensor * a = nullptr;
        ggml_tensor * b = nullptr;
        ggml_tensor * residual = nullptr;
        ggml_tensor * ids = nullptr;
        ggml_tensor * output = nullptr;
    };
    auto build = [&](ggml_context * ctx) {
        G g;
        g.a        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, row_count);
        g.b        = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, row_count);
        g.residual = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, hidden_size, row_count);
        g.ids      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * table = computed_table ? ggml_add(ctx, g.a, g.b) : g.a;
        ggml_tensor * rows  = ggml_get_rows(ctx, table, g.ids);
        g.output            = ggml_scale(ctx, rows, kScale);
        if (residual_add) {
            g.output = ggml_add(ctx, g.output, ggml_get_rows(ctx, g.residual, g.ids));
        }
        return g;
    };
    G cpu = build(cpu_ctx);
    G hrx = build(hrx_ctx);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(hrx_graph, hrx.output);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_get_rows_scale_f32" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    const std::vector<float> a        = make_pattern_f32(hidden_size * row_count, 7, 0.5f);
    const std::vector<float> b        = make_pattern_f32(hidden_size * row_count, 11, 0.25f);
    const std::vector<float> residual = make_pattern_f32(hidden_size * row_count, 13, 1.0f);
    std::vector<int32_t>     ids(static_cast<size_t>(token_count));
    for (int64_t i = 0; i < token_count; ++i) {
        ids[static_cast<size_t>(i)] = static_cast<int32_t>((row_count - 1 - 3 * i) % row_count + row_count) % row_count;
    }
    set_tensor_pair_bytes(cpu_backend, cpu.a, hrx_backend, hrx.a, a.data(), a.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.b, hrx_backend, hrx.b, b.data(), b.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.residual, hrx_backend, hrx.residual, residual.data(),
                          residual.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.ids, hrx_backend, hrx.ids, ids.data(), ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx.output), get_f32_tensor(cpu_backend, cpu.output), 1.0e-6f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

// engine#3340: the same truncation took get_rows_rmsnorm's epsilon to 0. An all-zero embedding row is where that
// shows: the CPU's rmsnorm gives 0 (0 * rsqrt(0 + eps)), an epsilon of 0 gives 0 * rsqrt(0) = NaN, and the q8 publish
// carries it into the projection. The row is all zeros because every Q4_K block of it is (its scales included).
static void run_get_rows_rmsnorm_zero_row_case() {
    constexpr int64_t input_size = 2048, vocabulary_count = 8, output_size = 256, token_count = 3;
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);
    ggml_init_params params = {};
    params.mem_size         = 8 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);
    auto build = [&](ggml_context * ctx) {
        ggml_tensor * embedding = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, input_size, vocabulary_count);
        ggml_tensor * tokens    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * norm      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, input_size);
        ggml_tensor * weight    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, input_size, output_size);
        ggml_tensor * rows      = ggml_get_rows(ctx, embedding, tokens);
        ggml_tensor * output    = ggml_mul_mat(ctx, weight, build_rmsnorm_mul_graph(ctx, rows, norm));
        return std::array<ggml_tensor *, 5>{ embedding, tokens, norm, weight, output };
    };
    const auto cpu = build(cpu_ctx);
    const auto hrx = build(hrx_ctx);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu[4]);
    ggml_build_forward_expand(hrx_graph, hrx[4]);
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "loom_libs:ggml_get_rows_rmsnorm_binary_q8_1_x4_f16" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    std::vector<uint8_t> embedding = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, vocabulary_count, 5);
    const size_t         row_bytes = ggml_row_size(GGML_TYPE_Q4_K, input_size);
    std::fill(embedding.begin() + 2 * row_bytes, embedding.begin() + 3 * row_bytes, uint8_t{ 0 });  // row 2: all zero
    const std::vector<int32_t> tokens = { 1, 2, 4 };
    const std::vector<float>   norm   = make_pattern_f32(input_size, 3, 0.5f);
    const std::vector<uint8_t> weight = make_matmul_weight_bytes(GGML_TYPE_Q6_K, input_size, output_size, 7);
    set_tensor_pair_bytes(cpu_backend, cpu[0], hrx_backend, hrx[0], embedding.data(), embedding.size());
    set_tensor_pair_bytes(cpu_backend, cpu[1], hrx_backend, hrx[1], tokens.data(), tokens.size() * sizeof(int32_t));
    set_tensor_pair_bytes(cpu_backend, cpu[2], hrx_backend, hrx[2], norm.data(), norm.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu[3], hrx_backend, hrx[3], weight.data(), weight.size());
    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const std::vector<float> actual = get_f32_tensor(hrx_backend, hrx[4]);
    for (int64_t i = 0; i < output_size; ++i) {   // token 1 is the zero row: its projection is exactly 0, never NaN
        REQUIRE(actual[static_cast<size_t>(output_size + i)] == 0.0f);
    }
    // the other tokens go through q8 activations, so compare the whole result by relative L2, not element-wise
    const std::vector<float> expected = get_f32_tensor(cpu_backend, cpu[4]);
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        REQUIRE(std::isfinite(actual[i]));
        diff2 += (static_cast<double>(actual[i]) - expected[i]) * (static_cast<double>(actual[i]) - expected[i]);
        ref2 += static_cast<double>(expected[i]) * expected[i];
    }
    const double rel_l2 = std::sqrt(diff2 / ref2);
    std::fprintf(stderr, "get_rows_rmsnorm.zero_row: relative L2 vs CPU %.4g (q8 activations)\n", rel_l2);
    REQUIRE(rel_l2 < 0.05);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static auto allocate_test_weight(ggml_backend_t backend, ggml_tensor * weight) {
    const auto buft = ggml_backend_get_default_buffer_type(backend);
    const size_t alignment = ggml_backend_buft_get_alignment(buft);
    const size_t size = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, weight), alignment);
    auto buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        ggml_backend_buft_alloc_buffer(buft, size), ggml_backend_buffer_free);
    REQUIRE(buffer != nullptr);
    ggml_tallocr allocator = ggml_tallocr_new(buffer.get());
    REQUIRE(ggml_tallocr_alloc(&allocator, weight) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

static auto import_test_weight(ggml_backend_t backend, ggml_tensor * weight, std::vector<uint8_t> & bytes) {
    auto buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(backend), bytes.data(), bytes.size(),
                                              bytes.size()), ggml_backend_buffer_free);
    REQUIRE(buffer != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(buffer.get(), weight, bytes.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    return buffer;
}

static void run_dense_matmul_cpu_reference_case(ggml_type    weight_type,
                                                const char * expected_kernel,
                                                int64_t      token_count,
                                                int64_t      output_size,
                                                int64_t      input_size = kQwenHiddenSize,
                                                bool         normalize_input = false,
                                                bool         square_output = false,
                                                ggml_type    cache_type = GGML_TYPE_COUNT,
                                                bool         verify_uploaded_native = false,
                                                const char * addon_route = nullptr) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor *     cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor *     cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor *     hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_norm_w = normalize_input ? ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, input_size) : nullptr;
    ggml_tensor *     hrx_norm_w = normalize_input ? ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, input_size) : nullptr;
    ggml_tensor *     cpu_rhs    = normalize_input ? build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_norm_w) : cpu_input;
    ggml_tensor *     hrx_rhs    = normalize_input ? build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_norm_w) : hrx_input;
    ggml_tensor *     cpu_output = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_rhs);
    ggml_tensor *     hrx_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_rhs);
    if (square_output) {
        cpu_output = ggml_sqr(cpu_ctx, cpu_output);
        hrx_output = ggml_sqr(hrx_ctx, hrx_output);
    }
    ggml_tensor * cpu_indices = nullptr;
    ggml_tensor * hrx_indices = nullptr;
    ggml_tensor * cpu_cache = nullptr;
    ggml_tensor * hrx_cache = nullptr;
    if (cache_type != GGML_TYPE_COUNT) {
        REQUIRE(token_count == 1);
        cpu_indices = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        hrx_indices = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        cpu_cache = ggml_new_tensor_2d(cpu_ctx, cache_type, output_size, 17);
        hrx_cache = ggml_new_tensor_2d(hrx_ctx, cache_type, output_size, 17);
        cpu_output = ggml_set_rows(cpu_ctx, cpu_cache, cpu_output, cpu_indices);
        hrx_output = ggml_set_rows(hrx_ctx, hrx_cache, hrx_output, hrx_indices);
    }
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    auto hrx_weight_buffer = allocate_test_weight(hrx_backend, hrx_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    const auto sequence = scheduled_kernel_sequence(hrx_graph);
    require_kernel_subsequence_route(sequence, { expected_kernel }, addon_route);
    const bool packed_q4_input = weight_type == GGML_TYPE_Q4_K;
    const bool iq4_xs_weight = weight_type == GGML_TYPE_IQ4_XS;
    const bool prefill_tokens = token_count >= 256;
    const bool packed_iq4_xs_input = iq4_xs_weight && prefill_tokens;
    const bool packed_input = packed_q4_input || packed_iq4_xs_input || square_output;
    const bool normalized_packed_input = normalize_input && packed_input;
    // engine#3120: after an add-on acceptance the q8 producer must be followed by the kernel that served the node, not
    // by the Loom kernel the row names. `..._q8_1_x4_publish` is a corpus export no matcher selects (engine#2774); the
    // q8-publishing rmsnorm is `ggml_rmsnorm_binary_q8_1_x4`.
    static constexpr const char * kQ8RmsNormKernel = "loom_libs:ggml_rmsnorm_binary_q8_1_x4";
    if (normalized_packed_input) {
        const RouteOutcome outcome = route_outcome(sequence, { expected_kernel }, addon_route, nullptr);
        const std::string  served  = outcome.kind == RouteKind::FallThrough ? std::string(expected_kernel) : outcome.served_by;
        require_kernel_subsequence(sequence, { kQ8RmsNormKernel, served });
        REQUIRE(std::find(sequence.begin(), sequence.end(), "qwen3_moe:ggml_quantize_q8_1_x4_f32") == sequence.end());
    } else if (normalize_input) {
        REQUIRE(std::find(sequence.begin(), sequence.end(), kQ8RmsNormKernel) == sequence.end());
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    if (verify_uploaded_native) {
        // engine#2774: an uploaded weight has no host source to repack from, but a Q6_K decode now reads the packed
        // row64 scale-row layout, which HRX makes from the uploaded copy (a second device copy); others stay native.
        REQUIRE(!ggml_backend_hrx_weight_has_repackable_source(hrx_weight));
        require_weight_binding_layout(hrx_graph, { hrx_weight },
                                      weight_type == GGML_TYPE_Q6_K ? ggml::hrx::kQ6KPackedK256Row64ScaleRowLayout :
                                                                      ggml::hrx::kNativeWeightLayout);
    }

    const std::vector<uint8_t> weight         = make_matmul_weight_bytes(weight_type, input_size, output_size, 6);
    const bool                 weight_is_f16  = weight_type == GGML_TYPE_F16;
    const bool                 weight_is_bf16 = weight_type == GGML_TYPE_BF16;
    const bool                 weight_is_f32  = weight_type == GGML_TYPE_F32;
    const bool                 weight_is_dense_float = weight_is_f16 || weight_is_bf16 || weight_is_f32;
    std::vector<float>         input                 = weight_is_dense_float ?
                                                           std::vector<float>(static_cast<size_t>(input_size * token_count), 0.00390625f) :
                                  make_pattern_f32(input_size * token_count, 7, 0.01f);
    if (cache_type != GGML_TYPE_COUNT) {
        for (size_t i = 0; i < input.size(); ++i) {
            const int value = i % 32 == 0 ? 127 : static_cast<int>((i * 29) % 255) - 127;
            input[i] = static_cast<float>(value) * 0.0078125f;
        }
    }
    if (verify_uploaded_native) {
        ggml_backend_tensor_set(cpu_weight, weight.data(), 0, weight.size());
        std::vector<uint8_t> upload_staging = weight;
        ggml_backend_tensor_set(hrx_weight, upload_staging.data(), 0, upload_staging.size());
        std::fill(upload_staging.begin(), upload_staging.end(), 0);
        upload_staging.clear();
        upload_staging.shrink_to_fit();
        std::vector<uint8_t> readback(weight.size());
        ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
        REQUIRE(readback == weight);
    } else {
        set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    }
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    if (normalize_input) {
        const std::vector<float> norm_w = make_weight(input_size);
        set_tensor_pair_bytes(cpu_backend, cpu_norm_w, hrx_backend, hrx_norm_w, norm_w.data(),
                              norm_w.size() * sizeof(float));
    }
    if (cache_type != GGML_TYPE_COUNT) {
        const int64_t index = 7;
        set_tensor_pair_bytes(cpu_backend, cpu_indices, hrx_backend, hrx_indices, &index, sizeof(index));
        const std::vector<uint8_t> cache(ggml_nbytes(cpu_cache), 0);
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(), cache.size());
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const float abs_tolerance = cache_type != GGML_TYPE_COUNT ? 2.0e-3f : 1.0f;
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), abs_tolerance,
                  cache_type != GGML_TYPE_COUNT ? 1.0e-4f : 3.0e-2f);
    if (verify_uploaded_native) {
        std::vector<uint8_t> readback(weight.size());
        ggml_backend_tensor_get(hrx_weight, readback.data(), 0, readback.size());
        REQUIRE(readback == weight);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_prefill_value_cache_repeated_indices_case() {
    static constexpr const char * disable_env = "GGML_HRX_DISABLE_PREFILL_V_CACHE_FUSION";
    const char *                  old_env     = std::getenv(disable_env);
    const bool                    had_env     = old_env != nullptr;
    const std::string             old_value   = had_env ? old_env : "";
    REQUIRE(unsetenv(disable_env) == 0);

    constexpr int64_t input_size       = 1536;
    constexpr int64_t output_size      = 256;
    constexpr int64_t token_count      = 64;
    constexpr int64_t vocabulary_count = 128;
    constexpr int64_t cache_row_count  = 512;

    ggml_backend_t fused_backend = ggml_backend_hrx_init(0);
    ggml_backend_t split_backend = ggml_backend_hrx_init(0);
    REQUIRE(fused_backend != nullptr);
    REQUIRE(split_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * fused_ctx = ggml_init(params);
    ggml_context * split_ctx = ggml_init(params);
    REQUIRE(fused_ctx != nullptr);
    REQUIRE(split_ctx != nullptr);

    auto build_graph = [](ggml_context * ctx) {
        ggml_tensor * embedding = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, input_size, vocabulary_count);
        ggml_tensor * tokens    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * norm      = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, input_size);
        ggml_tensor * weight    = ggml_new_tensor_2d(ctx, GGML_TYPE_Q6_K, input_size, output_size);
        ggml_tensor * indices   = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cache     = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, output_size, cache_row_count);
        ggml_tensor * rows      = ggml_get_rows(ctx, embedding, tokens);
        ggml_tensor * input     = build_rmsnorm_mul_graph(ctx, rows, norm);
        ggml_tensor * projected = ggml_mul_mat(ctx, weight, input);
        ggml_tensor * output    = ggml_set_rows(ctx, cache, projected, indices);
        return std::array<ggml_tensor *, 7>{ embedding, tokens, norm, weight, indices, cache, output };
    };

    const auto fused = build_graph(fused_ctx);
    const auto split = build_graph(split_ctx);
    auto       fused_embedding_buffer  = allocate_test_weight(fused_backend, fused[0]);
    auto       fused_projection_buffer = allocate_test_weight(fused_backend, fused[3]);
    auto       split_embedding_buffer  = allocate_test_weight(split_backend, split[0]);
    auto       split_projection_buffer = allocate_test_weight(split_backend, split[3]);

    ggml_cgraph * fused_graph = ggml_new_graph(fused_ctx);
    ggml_cgraph * split_graph = ggml_new_graph(split_ctx);
    REQUIRE(fused_graph != nullptr);
    REQUIRE(split_graph != nullptr);
    ggml_build_forward_expand(fused_graph, fused[6]);
    ggml_build_forward_expand(split_graph, split[6]);
    // engine#2774: the prefill V-matmul + set_rows fusion has no registration (and nothing reads disable_env any more),
    // so both graphs schedule the q8 embedding rmsnorm, the matmul (a hip: object in the add-on build) and set_rows.
    // The case still compares the two graphs' caches, which is what the repeated indices exercise.
    auto require_split = [](ggml_cgraph * graph) {
        const std::vector<std::string> sequence = scheduled_kernel_sequence(graph);
        require_kernel_subsequence(sequence, { "loom_libs:ggml_get_rows_rmsnorm_binary_q8_1_x4_f16",
                                               "loom_libs:ggml_set_rows" });
        require_kernel_subsequence_route(sequence, { kF32Wmma }, kAddonDense);
    };
    require_split(fused_graph);
    REQUIRE(setenv(disable_env, "1", 1) == 0);
    require_split(split_graph);

    ggml_backend_buffer_t fused_buffer = ggml_backend_alloc_ctx_tensors(fused_ctx, fused_backend);
    ggml_backend_buffer_t split_buffer = ggml_backend_alloc_ctx_tensors(split_ctx, split_backend);
    REQUIRE(fused_buffer != nullptr);
    REQUIRE(split_buffer != nullptr);

    const std::vector<uint8_t> embedding = make_matmul_weight_bytes(GGML_TYPE_Q4_K, input_size, vocabulary_count, 5);
    const std::vector<uint8_t> projection = make_matmul_weight_bytes(GGML_TYPE_Q6_K, input_size, output_size, 11);
    const std::vector<float>   norm       = make_weight(input_size);
    const std::vector<int32_t> tokens(static_cast<size_t>(token_count), 3);
    std::vector<int64_t>       indices(static_cast<size_t>(token_count));
    for (int64_t token = 0; token < token_count; ++token) {
        indices[static_cast<size_t>(token)] = (token * 37 + 11) % 31;
    }
    const std::vector<ggml_fp16_t> cache(static_cast<size_t>(output_size * cache_row_count), ggml_fp32_to_fp16(-2.5f));

    set_tensor_pair_bytes(fused_backend, fused[0], split_backend, split[0], embedding.data(), embedding.size());
    set_tensor_pair_bytes(fused_backend, fused[1], split_backend, split[1], tokens.data(),
                          tokens.size() * sizeof(int32_t));
    set_tensor_pair_bytes(fused_backend, fused[2], split_backend, split[2], norm.data(), norm.size() * sizeof(float));
    set_tensor_pair_bytes(fused_backend, fused[3], split_backend, split[3], projection.data(), projection.size());
    set_tensor_pair_bytes(fused_backend, fused[4], split_backend, split[4], indices.data(),
                          indices.size() * sizeof(int64_t));
    set_tensor_pair_bytes(fused_backend, fused[5], split_backend, split[5], cache.data(),
                          cache.size() * sizeof(ggml_fp16_t));

    REQUIRE(unsetenv(disable_env) == 0);
    REQUIRE(ggml_backend_graph_compute(fused_backend, fused_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(fused_backend);
    REQUIRE(setenv(disable_env, "1", 1) == 0);
    REQUIRE(ggml_backend_graph_compute(split_backend, split_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(split_backend);
    require_close(get_f32_tensor(fused_backend, fused[6]), get_f32_tensor(split_backend, split[6]), 0.0f);

    ggml_backend_buffer_free(fused_buffer);
    ggml_backend_buffer_free(split_buffer);
    ggml_free(fused_ctx);
    ggml_free(split_ctx);
    ggml_backend_free(fused_backend);
    ggml_backend_free(split_backend);
    restore_environment_value(disable_env, had_env, old_value);
}

static void run_dense_matmul_unary_cpu_reference_case(ggml_type    weight_type,
                                                      const char * expected_kernel,
                                                      int64_t      token_count,
                                                      int64_t      output_size,
                                                      int64_t      input_size = kQwenHiddenSize) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor *     cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor *     cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_matmul = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor *     cpu_output = ggml_sqr(cpu_ctx, cpu_matmul);
    ggml_tensor *     hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor *     hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     hrx_matmul = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor *     hrx_output = ggml_sqr(hrx_ctx, hrx_matmul);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { expected_kernel });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> weight(ggml_nbytes(cpu_weight), 0);
    const std::vector<float>   input = make_pattern_f32(input_size * token_count, 7, 0.01f);
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0e-1f, 3.0e-2f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_dense_matmul_swiglu_cpu_reference_case(ggml_type    gate_weight_type,
                                                       ggml_type    up_weight_type,
                                                       const char * expected_kernel,
                                                       int64_t      token_count,
                                                       int64_t      output_size,
                                                       ggml_glu_op  glu_op     = GGML_GLU_OP_SWIGLU,
                                                       int64_t      input_size = kQwenHiddenSize,
                                                       bool         verify_uploaded_native = false,
                                                       bool         import_weights = false,
                                                       const char * addon_route = nullptr,
                                                       const char * loom_route  = nullptr) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(48 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_gate_weight = ggml_new_tensor_2d(cpu_ctx, gate_weight_type, input_size, output_size);
    ggml_tensor * cpu_up_weight   = ggml_new_tensor_2d(cpu_ctx, up_weight_type, input_size, output_size);
    ggml_tensor * cpu_input       = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * cpu_gate        = ggml_mul_mat(cpu_ctx, cpu_gate_weight, cpu_input);
    ggml_tensor * cpu_up          = ggml_mul_mat(cpu_ctx, cpu_up_weight, cpu_input);
    ggml_tensor * cpu_output      = ggml_glu_split(cpu_ctx, cpu_gate, cpu_up, glu_op);
    ggml_tensor * hrx_gate_weight = ggml_new_tensor_2d(hrx_ctx, gate_weight_type, input_size, output_size);
    ggml_tensor * hrx_up_weight   = ggml_new_tensor_2d(hrx_ctx, up_weight_type, input_size, output_size);
    ggml_tensor * hrx_input       = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_gate        = ggml_mul_mat(hrx_ctx, hrx_gate_weight, hrx_input);
    ggml_tensor * hrx_up          = ggml_mul_mat(hrx_ctx, hrx_up_weight, hrx_input);
    ggml_tensor * hrx_output      = ggml_glu_split(hrx_ctx, hrx_gate, hrx_up, glu_op);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    std::vector<uint8_t> gate_weight = make_matmul_weight_bytes(gate_weight_type, input_size, output_size, 6);
    std::vector<uint8_t> up_weight   = make_matmul_weight_bytes(up_weight_type, input_size, output_size, 11);
    auto hrx_gate_buffer = import_weights ? import_test_weight(hrx_backend, hrx_gate_weight, gate_weight) :
                                            allocate_test_weight(hrx_backend, hrx_gate_weight);
    auto hrx_up_buffer = import_weights ? import_test_weight(hrx_backend, hrx_up_weight, up_weight) :
                                        allocate_test_weight(hrx_backend, hrx_up_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence_route(scheduled_kernel_sequence(hrx_graph), { expected_kernel },
                                     addon_route, loom_route);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    if (verify_uploaded_native) {
        require_native_weight_bindings(hrx_graph, { hrx_gate_weight, hrx_up_weight });
    }
    if (import_weights) {
        // engine#3120: the packed K256/row64 layout is a fact about the LOOM kquant route. When the add-on serves this node
        // its kernels read the weight *stored* (the same distinction `hrx-backend-test` labels "#2392 add-on reads the weight
        // stored"), so asserting the packed layout there fails on a route that is behaving as designed -- measured as 8 rows
        // on 2026-11-21 with `:453 requirement failed: binding.layout == kQ4KPackedK256Row64Layout`, after the acceptance had
        // already been granted. Pin the layout to the route that ran, and leave the value comparison below to decide whether
        // the arithmetic is right -- which is the part that should never be relaxed.
        // The add-on and the engine#444 kquant route both read an imported weight as stored.
        if (route_outcome(scheduled_kernel_sequence(hrx_graph), { expected_kernel }, addon_route, loom_route).kind !=
            RouteKind::FallThrough) {
            require_stored_weight_bindings(hrx_graph, { hrx_gate_weight, hrx_up_weight });
        } else {
            require_packed_weight_bindings(hrx_graph, { hrx_gate_weight, hrx_up_weight });
        }
    }

    const std::vector<float>   input(static_cast<size_t>(input_size * token_count), 0.00390625f);
    if (verify_uploaded_native) {
        ggml_backend_tensor_set(cpu_gate_weight, gate_weight.data(), 0, gate_weight.size());
        ggml_backend_tensor_set(cpu_up_weight, up_weight.data(), 0, up_weight.size());
        std::vector<uint8_t> gate_staging = gate_weight;
        std::vector<uint8_t> up_staging = up_weight;
        ggml_backend_tensor_set(hrx_gate_weight, gate_staging.data(), 0, gate_staging.size());
        ggml_backend_tensor_set(hrx_up_weight, up_staging.data(), 0, up_staging.size());
        std::fill(gate_staging.begin(), gate_staging.end(), 0);
        std::fill(up_staging.begin(), up_staging.end(), 0);
    } else if (import_weights) {
        ggml_backend_tensor_set(cpu_gate_weight, gate_weight.data(), 0, gate_weight.size());
        ggml_backend_tensor_set(cpu_up_weight, up_weight.data(), 0, up_weight.size());
    } else {
        set_tensor_pair_bytes(cpu_backend, cpu_gate_weight, hrx_backend, hrx_gate_weight, gate_weight.data(),
                              gate_weight.size());
        set_tensor_pair_bytes(cpu_backend, cpu_up_weight, hrx_backend, hrx_up_weight, up_weight.data(), up_weight.size());
    }
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    auto * backend_state = static_cast<ggml_backend_hrx_context *>(hrx_backend->context);
    const auto before = backend_state->host_weights.stats();
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0e-4f, 1.0e-3f);
    if (verify_uploaded_native) {
        const auto after = backend_state->host_weights.stats();
        REQUIRE(after.misses == before.misses);
        REQUIRE(after.allocation_count == before.allocation_count);
        std::vector<uint8_t> gate_readback(gate_weight.size());
        std::vector<uint8_t> up_readback(up_weight.size());
        ggml_backend_tensor_get(hrx_gate_weight, gate_readback.data(), 0, gate_readback.size());
        ggml_backend_tensor_get(hrx_up_weight, up_readback.data(), 0, up_readback.size());
        REQUIRE(gate_readback == gate_weight);
        REQUIRE(up_readback == up_weight);
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_mixed_symmetric_source_eligibility_case() {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 64;
    constexpr int64_t token_count = 2;
    ggml_backend_t backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);
    ggml_tensor * gate_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q5_K, input_size, output_size);
    ggml_tensor * up_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_IQ4_XS, input_size, output_size);
    ggml_tensor * input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * gate = ggml_mul_mat(ctx, gate_weight, input);
    ggml_tensor * up = ggml_mul_mat(ctx, up_weight, input);
    ggml_tensor * output = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    std::vector<uint8_t> gate_bytes = make_matmul_weight_bytes(GGML_TYPE_Q5_K, input_size, output_size, 6);
    std::vector<uint8_t> up_bytes = make_matmul_weight_bytes(GGML_TYPE_IQ4_XS, input_size, output_size, 11);
    ggml_backend_buffer_t gate_buffer = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), gate_bytes.data(), gate_bytes.size(), gate_bytes.size());
    ggml_backend_buffer_t up_buffer = ggml_backend_dev_buffer_from_host_ptr(
        ggml_backend_get_device(backend), up_bytes.data(), up_bytes.size(), up_bytes.size());
    REQUIRE(gate_buffer != nullptr);
    REQUIRE(up_buffer != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(gate_buffer, gate_weight, gate_bytes.data()) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_tensor_alloc(up_buffer, up_weight, up_bytes.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(gate_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_set_usage(up_buffer, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    ggml_backend_buffer_t other_buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    REQUIRE(other_buffer != nullptr);
    ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    const ggml::hrx::Value * gate_value = imported.graph.values().find_tensor(gate_weight);
    const ggml::hrx::Value * up_value = imported.graph.values().find_tensor(up_weight);
    REQUIRE(gate_value != nullptr);
    REQUIRE(up_value != nullptr);
    // engine#2774: the kquant swiglu decode (engine#444, `kquant.swiglu.decode_f32`, priority 315) now outranks the
    // symmetric-i4 dual (310) for this mixed Q5_K / IQ4_XS pair and reads both weights as stored, so they are not
    // converted; in the add-on build a hip: object serves the pair the same way (measured on both builds, 23 Nov).
    bool found_kernel = false;
    size_t stored_bindings = 0;
    for (const auto & dispatch : scheduler.plan().dispatches) {
        const std::string name = kernel_name_for_id(dispatch.kernel.kernel_id);
        found_kernel |= name == "loom_libs:ggml_kquant_swiglu_decode_tokens_f32" || name.compare(0, 4, "hip:") == 0;
        for (const auto & binding : dispatch.bindings) {
            const bool is_weight = binding.value == gate_value->id || binding.value == up_value->id;
            if (is_weight) {
                REQUIRE_EQ(binding.layout, ggml::hrx::kNativeWeightLayout);
                ++stored_bindings;
            }
        }
    }
    REQUIRE(found_kernel);
    REQUIRE_EQ(stored_bindings, 2u);  // one fused dispatch binds the gate and the up weight once each (both builds)
    ggml_backend_buffer_free(other_buffer);
    ggml_backend_buffer_free(up_buffer);
    ggml_backend_buffer_free(gate_buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);

    run_dense_matmul_swiglu_cpu_reference_case(
        GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS, "loom_libs:ggml_kquant_swiglu_decode_tokens_f32",
        token_count, output_size, GGML_GLU_OP_SWIGLU, input_size, true, false, kAddonDense);
}

static void run_dense_matmul_packed_glu_cpu_reference_case(ggml_type    weight_type,
                                                           const char * expected_kernel,
                                                           int64_t      token_count,
                                                           int64_t      output_size,
                                                           ggml_glu_op  glu_op     = GGML_GLU_OP_SWIGLU,
                                                           bool         swapped    = false,
                                                           int64_t      input_size = 256) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(64 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, 2 * output_size);
    ggml_tensor * cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * cpu_packed = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * cpu_output = ggml_glu(cpu_ctx, cpu_packed, glu_op, swapped);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, 2 * output_size);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_packed = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_output = ggml_glu(hrx_ctx, hrx_packed, glu_op, swapped);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { expected_kernel });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> weight = make_matmul_weight_bytes(weight_type, input_size, 2 * output_size, 15);
    const std::vector<float>   input(static_cast<size_t>(input_size * token_count), 0.00390625f);
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0f, 3.0e-2f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_dense_matmul_binary_cpu_reference_case(ggml_type    lhs_weight_type,
                                                       ggml_type    rhs_weight_type,
                                                       const char * expected_kernel,
                                                       int64_t      token_count,
                                                       int64_t      output_size,
                                                       bool         import_weights = false) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(48 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t input_size     = kQwenHiddenSize;
    ggml_tensor *     cpu_lhs_weight = ggml_new_tensor_2d(cpu_ctx, lhs_weight_type, input_size, output_size);
    ggml_tensor *     cpu_rhs_weight = ggml_new_tensor_2d(cpu_ctx, rhs_weight_type, input_size, output_size);
    ggml_tensor *     cpu_input      = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_lhs        = ggml_mul_mat(cpu_ctx, cpu_lhs_weight, cpu_input);
    ggml_tensor *     cpu_rhs        = ggml_mul_mat(cpu_ctx, cpu_rhs_weight, cpu_input);
    ggml_tensor *     cpu_output     = ggml_sub(cpu_ctx, cpu_lhs, cpu_rhs);
    ggml_tensor *     hrx_lhs_weight = ggml_new_tensor_2d(hrx_ctx, lhs_weight_type, input_size, output_size);
    ggml_tensor *     hrx_rhs_weight = ggml_new_tensor_2d(hrx_ctx, rhs_weight_type, input_size, output_size);
    ggml_tensor *     hrx_input      = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     hrx_lhs        = ggml_mul_mat(hrx_ctx, hrx_lhs_weight, hrx_input);
    ggml_tensor *     hrx_rhs        = ggml_mul_mat(hrx_ctx, hrx_rhs_weight, hrx_input);
    ggml_tensor *     hrx_output     = ggml_sub(hrx_ctx, hrx_lhs, hrx_rhs);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    std::vector<uint8_t> lhs_weight = make_matmul_weight_bytes(lhs_weight_type, input_size, output_size, 6);
    std::vector<uint8_t> rhs_weight = make_matmul_weight_bytes(rhs_weight_type, input_size, output_size, 11);
    auto hrx_lhs_buffer = import_weights ? import_test_weight(hrx_backend, hrx_lhs_weight, lhs_weight) :
                                           allocate_test_weight(hrx_backend, hrx_lhs_weight);
    auto hrx_rhs_buffer = import_weights ? import_test_weight(hrx_backend, hrx_rhs_weight, rhs_weight) :
                                           allocate_test_weight(hrx_backend, hrx_rhs_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { expected_kernel });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);
    if (import_weights) {
        require_packed_weight_bindings(hrx_graph, { hrx_lhs_weight, hrx_rhs_weight });
    }

    const std::vector<float>   input(static_cast<size_t>(input_size * token_count), 0.00390625f);
    if (import_weights) {
        ggml_backend_tensor_set(cpu_lhs_weight, lhs_weight.data(), 0, lhs_weight.size());
        ggml_backend_tensor_set(cpu_rhs_weight, rhs_weight.data(), 0, rhs_weight.size());
    } else {
        set_tensor_pair_bytes(cpu_backend, cpu_lhs_weight, hrx_backend, hrx_lhs_weight, lhs_weight.data(),
                              lhs_weight.size());
        set_tensor_pair_bytes(cpu_backend, cpu_rhs_weight, hrx_backend, hrx_rhs_weight, rhs_weight.data(),
                              rhs_weight.size());
    }
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0e-4f, 1.0e-3f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_vector_f32_into_kquant_cpu_reference_case() {
    constexpr int64_t input_size        = 256;
    constexpr int64_t intermediate_size = 256;
    constexpr int64_t output_size       = 128;
    constexpr int64_t token_count       = 1;

    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor * cpu_first_weight  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, intermediate_size);
    ggml_tensor * cpu_second_weight = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q4_K, intermediate_size, output_size);
    ggml_tensor * cpu_input         = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * cpu_hidden        = ggml_mul_mat(cpu_ctx, cpu_first_weight, cpu_input);
    ggml_tensor * cpu_output        = ggml_mul_mat(cpu_ctx, cpu_second_weight, cpu_hidden);
    ggml_tensor * hrx_first_weight  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, intermediate_size);
    ggml_tensor * hrx_second_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q4_K, intermediate_size, output_size);
    ggml_tensor * hrx_input         = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_hidden        = ggml_mul_mat(hrx_ctx, hrx_first_weight, hrx_input);
    ggml_tensor * hrx_output        = ggml_mul_mat(hrx_ctx, hrx_second_weight, hrx_hidden);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    std::vector<uint8_t> second_weight =
        make_matmul_weight_bytes(GGML_TYPE_Q4_K, intermediate_size, output_size, 11);
    auto hrx_first_weight_buffer = allocate_test_weight(hrx_backend, hrx_first_weight);
    auto hrx_second_weight_buffer = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>(
        ggml_backend_dev_buffer_from_host_ptr(ggml_backend_get_device(hrx_backend),
                                              second_weight.data(), second_weight.size(),
                                              second_weight.size()), ggml_backend_buffer_free);
    REQUIRE(hrx_second_weight_buffer != nullptr);
    REQUIRE(ggml_backend_tensor_alloc(hrx_second_weight_buffer.get(), hrx_second_weight,
                                      second_weight.data()) == GGML_STATUS_SUCCESS);
    ggml_backend_buffer_set_usage(hrx_second_weight_buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    // engine#2774: the f32-vector q8-publish route is gone. The f32 decode kernel feeds the engine#444 kquant
    // decode, which reads Q4_K as stored: no quantize pass, no q8 alternate.
    {
        const std::vector<std::string> sequence = scheduled_kernel_sequence(hrx_graph);
        require_kernel_subsequence(sequence, { "loom_libs:ggml_mul_mat_f32_f32_decode_wave64",
                                               "loom_libs:ggml_kquant_mul_mat_decode_f32" });
        REQUIRE(std::find(sequence.begin(), sequence.end(), "qwen3_moe:ggml_quantize_q8_1_x4_f32") == sequence.end());
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> first_weight = make_matmul_weight_bytes(GGML_TYPE_F32, input_size, intermediate_size, 6);
    const std::vector<float> input = make_pattern_f32(input_size * token_count, 7, 0.01f);
    set_tensor_pair_bytes(cpu_backend, cpu_first_weight, hrx_backend, hrx_first_weight, first_weight.data(),
                          first_weight.size());
    ggml_backend_tensor_set(cpu_second_weight, second_weight.data(), 0, second_weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0f, 5.0e-2f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_dense_matmul_postops_cpu_reference_case(ggml_type    weight_type,
                                                        const char * expected_kernel,
                                                        int64_t      token_count,
                                                        int64_t      output_size,
                                                        bool         include_bias,
                                                        bool         include_residual,
                                                        bool         include_next_rmsnorm,
                                                        int64_t      input_size  = kQwenHiddenSize,
                                                        const char * addon_route = nullptr) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(96 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    ggml_tensor *     cpu_weight = ggml_new_tensor_2d(cpu_ctx, weight_type, input_size, output_size);
    ggml_tensor *     cpu_input  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     cpu_bias   = include_bias ? ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor *     cpu_residual =
        include_residual ? ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, output_size, token_count) : nullptr;
    ggml_tensor * cpu_norm_weight =
        include_next_rmsnorm ? ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor * cpu_projection = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_input);
    ggml_tensor * cpu_postops    = cpu_projection;
    if (include_bias) {
        cpu_postops = ggml_add(cpu_ctx, cpu_postops, cpu_bias);
    }
    if (include_residual) {
        cpu_postops = ggml_add(cpu_ctx, cpu_postops, cpu_residual);
    }
    ggml_tensor * cpu_output = cpu_postops;
    if (include_next_rmsnorm) {
        ggml_tensor * cpu_rms        = ggml_rms_norm(cpu_ctx, cpu_postops, kQwenRmsNormEps);
        ggml_tensor * cpu_normalized = ggml_mul(cpu_ctx, cpu_rms, cpu_norm_weight);
        cpu_output                   = ggml_add(cpu_ctx, cpu_normalized, cpu_postops);
    }

    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, weight_type, input_size, output_size);
    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor * hrx_bias   = include_bias ? ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor * hrx_residual =
        include_residual ? ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, output_size, token_count) : nullptr;
    ggml_tensor * hrx_norm_weight =
        include_next_rmsnorm ? ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, output_size) : nullptr;
    ggml_tensor * hrx_projection = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_input);
    ggml_tensor * hrx_postops    = hrx_projection;
    if (include_bias) {
        hrx_postops = ggml_add(hrx_ctx, hrx_postops, hrx_bias);
    }
    if (include_residual) {
        hrx_postops = ggml_add(hrx_ctx, hrx_postops, hrx_residual);
    }
    ggml_tensor * hrx_output = hrx_postops;
    if (include_next_rmsnorm) {
        ggml_tensor * hrx_rms        = ggml_rms_norm(hrx_ctx, hrx_postops, kQwenRmsNormEps);
        ggml_tensor * hrx_normalized = ggml_mul(hrx_ctx, hrx_rms, hrx_norm_weight);
        hrx_output                   = ggml_add(hrx_ctx, hrx_normalized, hrx_postops);
    }
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    {
        const auto sequence = scheduled_kernel_sequence(hrx_graph);
        require_kernel_subsequence_route(sequence, { expected_kernel }, addon_route);
        if (include_next_rmsnorm) {  // the norm and its residual add run on Loom whichever route served the matmul
            require_kernel_subsequence(sequence, { expected_plain_rmsnorm_binary_kernel(output_size, token_count),
                                                   "loom_libs:ggml_binary_f32" });
        }
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<uint8_t> weight(ggml_nbytes(cpu_weight), 0);
    const std::vector<float>   input(static_cast<size_t>(input_size * token_count), 0.00390625f);
    const std::vector<float>   bias     = make_pattern_f32(static_cast<size_t>(output_size), 13, 0.02f);
    const std::vector<float>   residual = make_pattern_f32(static_cast<size_t>(output_size * token_count), 23, 0.02f);
    const std::vector<float>   norm_weight = make_weight(output_size);
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    if (include_bias) {
        set_tensor_pair_bytes(cpu_backend, cpu_bias, hrx_backend, hrx_bias, bias.data(), bias.size() * sizeof(float));
    }
    if (include_residual) {
        set_tensor_pair_bytes(cpu_backend, cpu_residual, hrx_backend, hrx_residual, residual.data(),
                              residual.size() * sizeof(float));
    }
    if (include_next_rmsnorm) {
        set_tensor_pair_bytes(cpu_backend, cpu_norm_weight, hrx_backend, hrx_norm_weight, norm_weight.data(),
                              norm_weight.size() * sizeof(float));
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    if (!include_next_rmsnorm) {
        require_close(get_f32_tensor(hrx_backend, hrx_postops), get_f32_tensor(cpu_backend, cpu_postops), 1.0f,
                      3.0e-2f);
    }
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 1.0f, 5.0e-2f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_dense_matmul_zero_weight_case(ggml_type    weight_type,
                                              const char * expected_kernel,
                                              int64_t      token_count = 2) {
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = static_cast<size_t>(32 * 1024 * 1024);
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    constexpr int64_t input_size  = kQwenHiddenSize;
    constexpr int64_t output_size = 128;
    ggml_tensor *     weight      = ggml_new_tensor_2d(ctx, weight_type, input_size, output_size);
    ggml_tensor *     input       = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, input_size, token_count);
    ggml_tensor *     output      = ggml_mul_mat(ctx, weight, input);
    REQUIRE(output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, output);
    require_kernel_subsequence(scheduled_kernel_sequence(graph), { expected_kernel });

    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, hrx_backend);
    REQUIRE(buffer != nullptr);

    const std::vector<uint8_t> weight_bytes(ggml_nbytes(weight), 0);
    const std::vector<float>   input_data = make_pattern_f32(input_size * token_count, 7, 0.01f);
    const std::vector<float>   expected(static_cast<size_t>(output_size * token_count), 0.0f);
    set_tensor_bytes(hrx_backend, weight, weight_bytes.data(), weight_bytes.size());
    set_tensor_bytes(hrx_backend, input, input_data.data(), input_data.size() * sizeof(float));

    REQUIRE(ggml_backend_graph_compute(hrx_backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, output), expected, 0.0f, 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(hrx_backend);
}

static void run_endpoint_rmsnorm_q6k_q8_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 32 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t token_count = 1;
    ggml_tensor *     cpu_input   = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    ggml_tensor *     cpu_norm_w  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor *     cpu_weight  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount);
    ggml_tensor *     cpu_norm    = build_rmsnorm_mul_graph(cpu_ctx, cpu_input, cpu_norm_w);
    ggml_tensor *     cpu_output  = ggml_mul_mat(cpu_ctx, cpu_weight, cpu_norm);

    ggml_tensor * hrx_input  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, kQwenHiddenSize, token_count);
    ggml_tensor * hrx_norm_w = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, kQwenHiddenSize);
    ggml_tensor * hrx_weight = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount);
    ggml_tensor * hrx_norm   = build_rmsnorm_mul_graph(hrx_ctx, hrx_input, hrx_norm_w);
    ggml_tensor * hrx_output = ggml_mul_mat(hrx_ctx, hrx_weight, hrx_norm);
    REQUIRE(cpu_output != nullptr);
    REQUIRE(hrx_output != nullptr);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu_output);
    ggml_build_forward_expand(hrx_graph, hrx_output);

    require_kernel_subsequence(
        scheduled_kernel_sequence(hrx_graph),
        { "qwen3_moe:qwen3_moe_rmsnorm_f32_quantize_q8_1_x4", "qwen3_moe:ggml_linear_q6k_q8_1_x4" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float>   input  = make_pattern_f32(kQwenHiddenSize * token_count, 8, 0.01f);
    const std::vector<float>   norm_w = make_weight(kQwenHiddenSize);
    const std::vector<uint8_t> weight = make_quantized_rows(GGML_TYPE_Q6_K, kQwenHiddenSize, kQwenVocabularyCount, 9);
    set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_norm_w, hrx_backend, hrx_norm_w, norm_w.data(),
                          norm_w.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu_weight, hrx_backend, hrx_weight, weight.data(), weight.size());

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx_output), get_f32_tensor(cpu_backend, cpu_output), 6.0e-1f, 3.0e-2f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_lfm_head_rope_cpu_reference_case(int64_t head_count, int64_t token_count, bool cache_output) {
    constexpr int64_t head_size = 64;
    constexpr float   epsilon   = 1.0e-5f;
    const int64_t     row_size  = head_size * head_count;
    const int64_t     cache_rows = token_count + 64;

    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    struct HeadGraph {
        ggml_tensor * input;
        ggml_tensor * weight;
        ggml_tensor * positions;
        ggml_tensor * cache;
        ggml_tensor * row_ids;
        ggml_tensor * output;
    };

    auto build = [&](ggml_context * ctx) {
        HeadGraph g = {};
        g.input     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        g.weight    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, head_size);
        g.positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * normalized = ggml_rms_norm(ctx, g.input, epsilon);
        ggml_tensor * scaled     = ggml_mul(ctx, normalized, g.weight);
        ggml_tensor * rope = ggml_rope_ext(ctx, scaled, g.positions, nullptr, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                          10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        g.output = rope;
        if (cache_output) {
            g.cache   = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, row_size, cache_rows);
            g.row_ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, token_count);
            ggml_tensor * rows = ggml_reshape_2d(ctx, rope, row_size, token_count);
            ggml_tensor * view = ggml_view_2d(ctx, rows, row_size, token_count, rows->nb[1], 0);
            g.output = ggml_set_rows(ctx, g.cache, view, g.row_ids);
        }
        REQUIRE(g.output != nullptr);
        return g;
    };

    HeadGraph cpu = build(cpu_ctx);
    HeadGraph hrx = build(hrx_ctx);
    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(hrx_graph, hrx.output);
    const std::vector<std::string> kernels = scheduled_kernel_sequence(hrx_graph);
    // engine#2774: since f2099e9b7 the rmsnorm*weight->rope fusion serves only sectioned ropes (MROPE/IMROPE),
    // so a NEOX head runs the plain kernels.
    REQUIRE(std::find(kernels.begin(), kernels.end(), "loom_libs:ggml_rmsnorm_mul_rope_f32") == kernels.end());
    if (cache_output) {
        require_kernel_subsequence(kernels, { "loom_libs:ggml_rope_f32", "loom_libs:ggml_set_rows" });
    } else {
        require_kernel_subsequence(kernels,
                                   { "loom_libs:ggml_rmsnorm_f32", "loom_libs:ggml_binary_bc_f32", "loom_libs:ggml_rope_f32" });
    }

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> input  = make_pattern_f32(static_cast<size_t>(row_size * token_count), 47, 0.03f);
    const std::vector<float> weight = make_weight(head_size);
    std::vector<int32_t> positions(static_cast<size_t>(token_count));
    std::vector<int64_t> row_ids(static_cast<size_t>(token_count));
    for (int64_t i = 0; i < token_count; ++i) {
        positions[static_cast<size_t>(i)] = static_cast<int32_t>(3 + 2 * i);
        row_ids[static_cast<size_t>(i)]   = (17 * i + 5) % cache_rows;
    }
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.weight, hrx_backend, hrx.weight, weight.data(),
                          weight.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions, positions.data(),
                          positions.size() * sizeof(int32_t));
    if (cache_output) {
        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(row_size * cache_rows), ggml_fp32_to_fp16(-3.0f));
        set_tensor_pair_bytes(cpu_backend, cpu.cache, hrx_backend, hrx.cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu.row_ids, hrx_backend, hrx.row_ids, row_ids.data(),
                              row_ids.size() * sizeof(int64_t));
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const float tolerance = cache_output ? 1.0e-3f : 1.0e-4f;
    require_close(get_f32_tensor(hrx_backend, hrx.output), get_f32_tensor(cpu_backend, cpu.output), tolerance,
                  tolerance);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_lfm_head_rope_availability_checks() {
    // engine#2774: the fused matcher serves only sectioned ropes since f2099e9b7, so this uses an IMROPE head
    // (4 positions per row, sections sum to n_dims / 2).
    // The fusion must decline while its positions are not written by the plan (fusion-order guard), and take the
    // node when they are a graph input.
    for (const bool cast_positions : { true, false }) {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * ctx      = ggml_init(params);
        REQUIRE(ctx != nullptr);

        ggml_tensor * input     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 64, 8, 1);
        ggml_tensor * weight    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
        ggml_tensor * positions = cast_positions ? ggml_cast(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 4), GGML_TYPE_I32) :
                                                   ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 4);
        ggml_tensor * rms       = ggml_rms_norm(ctx, input, 1.0e-5f);
        ggml_tensor * scaled    = ggml_mul(ctx, rms, weight);
        int           sections[GGML_MROPE_SECTIONS] = { 16, 8, 8, 0 };
        ggml_tensor * output    = ggml_rope_multi(ctx, scaled, positions, nullptr, 64, sections, GGML_ROPE_TYPE_IMROPE, 0,
                                                  10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        REQUIRE(output != nullptr);
        ggml_cgraph * graph = ggml_new_graph(ctx);
        REQUIRE(graph != nullptr);
        ggml_build_forward_expand(graph, output);

        ggml::hrx::GraphImportResult imported = ggml::hrx::import_ggml_graph(*graph);
        REQUIRE(imported.valid());
        const ggml::hrx::DispatchRegistry * registry = ggml::hrx::find_dispatch_registry({ "gfx1151" });
        REQUIRE(registry != nullptr);
        const size_t           rms_index = producer_index_for_tensor(imported.graph, rms);
        ggml::hrx::CommandPlan plan;
        std::vector<bool>      covered(imported.graph.nodes().size(), false);
        ggml::hrx::DispatchMatch match;
        const ggml::hrx::DispatchMatchContext context = {
            imported.graph, &imported.graph.nodes()[rms_index],    rms_index, covered,
            plan,           next_plan_value(imported.graph, plan),
        };
        REQUIRE(registry->match(context, match));
        REQUIRE(match.dispatches.size() == 1);
        REQUIRE(kernel_name_for_id(match.dispatches[0].kernel.kernel_id) ==
                (cast_positions ? "loom_libs:ggml_rmsnorm_f32" : "loom_libs:ggml_rmsnorm_mul_rope_f32"));
        ggml_free(ctx);
    }
}

static void run_rope_set_rows_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    constexpr int64_t head_size       = 8;
    constexpr int64_t head_count      = 2;
    constexpr int64_t token_count     = 3;
    constexpr int64_t cache_row_count = 8;
    constexpr int64_t hidden_size     = head_size * head_count;

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_out = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                              10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_out = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                              10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_f32" });
        const ggml::hrx::KernelSpecialization specialization =
            scheduled_kernel_specialization(hrx_graph, "loom_libs:ggml_rope_f32");
        REQUIRE(specialization.workload_specialization == ggml::hrx::WorkloadSpecialization::Dynamic);
        REQUIRE(specialization.compile_parameters.at("ggml.rope_f32.token_capacity") == "4");
        // engine#2774: input_span is compile-time config sized by the token capacity CLASS (4 here), so every token
        // count in the class shares one program (dispatch-rope-set-rows.cpp rope_input_span_for_capacity):
        // 4 * hidden_size.
        REQUIRE(specialization.compile_parameters.at("ggml.rope_f32.input_span") == std::to_string(4 * hidden_size));
        REQUIRE(specialization.integer_parameters.count("input_span") == 0);

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 41, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-4f, 1.0e-4f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    auto run_partial_rope_case = [&](int offset, int mode, int64_t partial_tokens,
                                     int64_t partial_head_size = 128, int64_t partial_n_dims = 96,
                                     int64_t partial_head_count = 3) {
        ggml_init_params params = {};
        params.mem_size         = 8 * 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor *     cpu_input =
            ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, partial_head_size, partial_head_count, partial_tokens);
        ggml_tensor * cpu_pos  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, partial_tokens);
        ggml_tensor * cpu_freq = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, partial_n_dims / 2);
        ggml_tensor * cpu_out  = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, partial_n_dims,
                                               mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_input =
            ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, partial_head_size, partial_head_count, partial_tokens);
        ggml_tensor * hrx_pos  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, partial_tokens);
        ggml_tensor * hrx_freq = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, partial_n_dims / 2);
        ggml_tensor * hrx_out  = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, partial_n_dims,
                                               mode, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_rope_set_offset(cpu_out, offset);
        ggml_rope_set_offset(hrx_out, offset);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);
        if (offset != 0) {
            // engine#2774: no rope kernel applies an offset (rope-claim-params.h, the n_offs guard), so the
            // fused-context claim refuses such a rotation and a model's graph runs it on the CPU (engine#1467's rule:
            // a claim is never broader than its matchers). This standalone graph bypasses the claim, so assert the
            // refusal itself.
            const ggml::hrx::OpParams     imported_params = ggml::hrx::import_op_params(*hrx_out);
            const ggml::hrx::RopeParams * rope_params =
                ggml::hrx::op_params_as<ggml::hrx::RopeParams>(imported_params);
            REQUIRE(rope_params != nullptr);
            REQUIRE(rope_params->n_offs == offset);
            REQUIRE(!ggml::hrx::rope_params_supported_by_any_fusion(*rope_params, partial_head_size));
            ggml_free(cpu_ctx);
            ggml_free(hrx_ctx);
            return;
        }

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float> input =
            make_pattern_f32(static_cast<size_t>(partial_head_size * partial_head_count * partial_tokens), 47, 0.01f);
        const std::vector<int32_t> pos(static_cast<size_t>(partial_tokens), 29);
        std::vector<float>         freq(static_cast<size_t>(partial_n_dims / 2));
        for (size_t i = 0; i < freq.size(); ++i) {
            freq[i] = 1.0f + 0.01f * static_cast<float>(i);
        }
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-4f, 1.0e-4f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    };
    for (int mode : { GGML_ROPE_TYPE_NORMAL, GGML_ROPE_TYPE_NEOX }) {
        for (int offset : { 0, 16, 32 }) {
            run_partial_rope_case(offset, mode, 1);
            run_partial_rope_case(offset, mode, 4);
        }
    }

    // MiniCPM3 rotates only the trailing 32 channels of each 96-channel query head.
    run_partial_rope_case(64, GGML_ROPE_TYPE_NEOX, 1, 96, 32, 40);
    run_partial_rope_case(64, GGML_ROPE_TYPE_NEOX, 512, 96, 32, 40);

    auto run_view_set_rows_case = [&](int64_t view_token_count) {
        ggml_init_params params = {};
        params.mem_size         = 16 * 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        constexpr int64_t phi_hidden_size     = 1024;
        constexpr int64_t phi_cache_row_count = 256;
        constexpr int64_t phi_row_stride      = 5120;
        constexpr size_t  row_offset          = 8 * sizeof(float);
        const size_t      storage_elements =
            row_offset / sizeof(float) + static_cast<size_t>((view_token_count - 1) * phi_row_stride + phi_hidden_size);

        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, phi_hidden_size, phi_cache_row_count);
        ggml_tensor * cpu_store = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, storage_elements);
        ggml_tensor * cpu_rows  = ggml_view_2d(cpu_ctx, cpu_store, phi_hidden_size, view_token_count,
                                               phi_row_stride * sizeof(float), row_offset);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, view_token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, phi_hidden_size, phi_cache_row_count);
        ggml_tensor * hrx_store = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, storage_elements);
        ggml_tensor * hrx_rows  = ggml_view_2d(hrx_ctx, hrx_store, phi_hidden_size, view_token_count,
                                               phi_row_stride * sizeof(float), row_offset);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, view_token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_set_rows" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(phi_hidden_size * phi_cache_row_count),
                                             ggml_fp32_to_fp16(-2.5f));
        std::vector<float>             storage(storage_elements, -17.0f);
        const std::vector<float>       rows =
            make_pattern_f32(static_cast<size_t>(phi_hidden_size * view_token_count), 52, 0.004f);
        for (int64_t token = 0; token < view_token_count; ++token) {
            std::memcpy(storage.data() + row_offset / sizeof(float) + static_cast<size_t>(token * phi_row_stride),
                        rows.data() + static_cast<size_t>(token * phi_hidden_size),
                        static_cast<size_t>(phi_hidden_size) * sizeof(float));
        }
        std::vector<int64_t> ids(static_cast<size_t>(view_token_count));
        for (int64_t i = 0; i < view_token_count; ++i) {
            ids[static_cast<size_t>(i)] = (i * 17 + 3) % phi_cache_row_count;
        }

        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_store, hrx_backend, hrx_store, storage.data(),
                              storage.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    };

    run_view_set_rows_case(2);
    run_view_set_rows_case(14);

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_out   = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_out   = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 45, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-4f, 1.0e-4f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_rows  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, token_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_rows  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, token_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_set_rows" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-4.0f));
        const std::vector<ggml_fp16_t> rows =
            make_pattern_f16(static_cast<size_t>(hidden_size * token_count), 44, 0.04f);
        const std::vector<int64_t> ids = { 7, 0, 5 };
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_rows, hrx_backend, hrx_rows, rows.data(),
                              rows.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_rows  = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F32, hidden_size, token_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_rows  = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F32, hidden_size, token_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_set_rows" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-2.0f));
        const std::vector<float>   rows = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 42, 0.04f);
        const std::vector<int64_t> ids  = { 6, 2, 4 };
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_rows, hrx_backend, hrx_rows, rows.data(), rows.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_rope = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                               10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * cpu_rows = ggml_reshape_2d(cpu_ctx, cpu_rope, hidden_size, token_count);
        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_rope = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NEOX, 0,
                                               10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_rows = ggml_reshape_2d(hrx_ctx, hrx_rope, hidden_size, token_count);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_set_rows_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 43, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-3.0f));
        const std::vector<int64_t>     ids = { 5, 1, 3 };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    {
        ggml_init_params params = {};
        params.mem_size         = 1024 * 1024;
        params.no_alloc         = true;
        ggml_context * cpu_ctx  = ggml_init(params);
        ggml_context * hrx_ctx  = ggml_init(params);
        REQUIRE(cpu_ctx != nullptr);
        REQUIRE(hrx_ctx != nullptr);

        ggml_tensor * cpu_input = ggml_new_tensor_3d(cpu_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * cpu_pos   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * cpu_freq  = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * cpu_rope  = ggml_rope_ext(cpu_ctx, cpu_input, cpu_pos, cpu_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * cpu_rows  = ggml_reshape_2d(cpu_ctx, cpu_rope, hidden_size, token_count);
        ggml_tensor * cpu_cache = ggml_new_tensor_2d(cpu_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * cpu_ids   = ggml_new_tensor_1d(cpu_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * cpu_out   = ggml_set_rows(cpu_ctx, cpu_cache, cpu_rows, cpu_ids);
        ggml_tensor * hrx_input = ggml_new_tensor_3d(hrx_ctx, GGML_TYPE_F32, head_size, head_count, token_count);
        ggml_tensor * hrx_pos   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I32, token_count);
        ggml_tensor * hrx_freq  = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_F32, head_size / 2);
        ggml_tensor * hrx_rope  = ggml_rope_ext(hrx_ctx, hrx_input, hrx_pos, hrx_freq, head_size, GGML_ROPE_TYPE_NORMAL,
                                                0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        ggml_tensor * hrx_rows  = ggml_reshape_2d(hrx_ctx, hrx_rope, hidden_size, token_count);
        ggml_tensor * hrx_cache = ggml_new_tensor_2d(hrx_ctx, GGML_TYPE_F16, hidden_size, cache_row_count);
        ggml_tensor * hrx_ids   = ggml_new_tensor_1d(hrx_ctx, GGML_TYPE_I64, token_count);
        ggml_tensor * hrx_out   = ggml_set_rows(hrx_ctx, hrx_cache, hrx_rows, hrx_ids);
        REQUIRE(cpu_out != nullptr);
        REQUIRE(hrx_out != nullptr);

        ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
        ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
        REQUIRE(cpu_graph != nullptr);
        REQUIRE(hrx_graph != nullptr);
        ggml_build_forward_expand(cpu_graph, cpu_out);
        ggml_build_forward_expand(hrx_graph, hrx_out);
        require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), { "loom_libs:ggml_rope_set_rows_f32" });

        ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
        ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
        REQUIRE(cpu_buffer != nullptr);
        REQUIRE(hrx_buffer != nullptr);

        const std::vector<float>   input = make_pattern_f32(static_cast<size_t>(hidden_size * token_count), 46, 0.03f);
        const std::vector<int32_t> pos   = { 0, 1, 7 };
        const std::vector<float>   freq  = { 1.0f, 0.5f, 0.25f, 0.125f };
        const std::vector<ggml_fp16_t> cache(static_cast<size_t>(hidden_size * cache_row_count),
                                             ggml_fp32_to_fp16(-5.0f));
        const std::vector<int64_t>     ids = { 4, 2, 6 };
        set_tensor_pair_bytes(cpu_backend, cpu_input, hrx_backend, hrx_input, input.data(),
                              input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_pos, hrx_backend, hrx_pos, pos.data(), pos.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu_freq, hrx_backend, hrx_freq, freq.data(), freq.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu_cache, hrx_backend, hrx_cache, cache.data(),
                              cache.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu_ids, hrx_backend, hrx_ids, ids.data(), ids.size() * sizeof(int64_t));

        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx_out), get_f32_tensor(cpu_backend, cpu_out), 1.0e-3f, 1.0e-3f);

        ggml_backend_buffer_free(cpu_buffer);
        ggml_backend_buffer_free(hrx_buffer);
        ggml_free(cpu_ctx);
        ggml_free(hrx_ctx);
    }

    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_rope_unit_factors_cpu_reference_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_init_params params = {};
    params.mem_size = 1024 * 1024;
    params.no_alloc = true;
    ggml_context * ctx = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * implicit_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, 1, 2);
    ggml_tensor * explicit_input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize, 1, 2);
    ggml_tensor * positions = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    ggml_tensor * factors = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenFlashHeadSize / 2);
    ggml_tensor * implicit_output = ggml_rope_ext(ctx, implicit_input, positions, nullptr, kQwenFlashHeadSize,
                                                  GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    ggml_tensor * explicit_output = ggml_rope_ext(ctx, explicit_input, positions, factors, kQwenFlashHeadSize,
                                                  GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
    REQUIRE(implicit_output != nullptr);
    REQUIRE(explicit_output != nullptr);
    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, implicit_output);
    ggml_build_forward_expand(graph, explicit_output);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, cpu_backend);
    REQUIRE(buffer != nullptr);

    const auto input = make_pattern_f32(2 * kQwenFlashHeadSize, 21, 0.5f);
    const std::array<int32_t, 2> position_data = { 8, 9 };
    const std::vector<float> unit_factors(kQwenFlashHeadSize / 2, 1.0f);
    ggml_backend_tensor_set(implicit_input, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(explicit_input, input.data(), 0, input.size() * sizeof(float));
    ggml_backend_tensor_set(positions, position_data.data(), 0, sizeof(position_data));
    ggml_backend_tensor_set(factors, unit_factors.data(), 0, unit_factors.size() * sizeof(float));
    REQUIRE(ggml_backend_graph_compute(cpu_backend, graph) == GGML_STATUS_SUCCESS);
    require_close(get_f32_tensor(cpu_backend, explicit_output), get_f32_tensor(cpu_backend, implicit_output),
                  0.0f, 0.0f);

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(cpu_backend);
}

static void initialize_attention_postprocess_data(ggml_backend_t cpu_backend,
                                                  const AttentionPostprocessGraph & cpu,
                                                  ggml_backend_t hrx_backend,
                                                  const AttentionPostprocessGraph & hrx) {
    const int64_t token_count     = cpu.positions->ne[0];
    const int64_t query_size      = cpu.query_weight->ne[1];
    const int64_t key_value_size  = cpu.key_weight->ne[1];
    const int64_t cache_row_count = cpu.key_cache->ne[1];
    const std::vector<float>   input     = make_pattern_f32(kQwenHiddenSize * token_count, 10, 0.01f);
    const std::vector<uint8_t> query_w   = make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, query_size, 11);
    const std::vector<uint8_t> key_w     = make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, key_value_size, 12);
    const std::vector<uint8_t> value_w   = make_quantized_rows(GGML_TYPE_Q6_K, kQwenHiddenSize, key_value_size, 13);
    const std::vector<float>   query_nw  = make_weight(kQwenFlashHeadSize);
    const std::vector<float>   key_nw    = make_pattern_f32(kQwenFlashHeadSize, 14, 0.02f);
    const std::vector<ggml_fp16_t> key_cache(static_cast<size_t>(key_value_size * cache_row_count),
                                             ggml_fp32_to_fp16(0.0f));
    const std::vector<ggml_fp16_t> value_cache(static_cast<size_t>(key_value_size * cache_row_count),
                                               ggml_fp32_to_fp16(0.0f));

    if (cpu.hidden_state != nullptr) {
        const auto attention_weight = make_weight(kQwenHiddenSize);
        set_tensor_pair_bytes(cpu_backend, cpu.hidden_state, hrx_backend, hrx.hidden_state,
                              input.data(), input.size() * sizeof(float));
        set_tensor_pair_bytes(cpu_backend, cpu.attention_weight, hrx_backend, hrx.attention_weight,
                              attention_weight.data(), attention_weight.size() * sizeof(float));
    } else {
        set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input,
                              input.data(), input.size() * sizeof(float));
    }
    set_tensor_pair_bytes(cpu_backend, cpu.query_weight, hrx_backend, hrx.query_weight, query_w.data(), query_w.size());
    set_tensor_pair_bytes(cpu_backend, cpu.key_weight, hrx_backend, hrx.key_weight, key_w.data(), key_w.size());
    set_tensor_pair_bytes(cpu_backend, cpu.value_weight, hrx_backend, hrx.value_weight, value_w.data(), value_w.size());
    set_tensor_pair_bytes(cpu_backend, cpu.query_norm_weight, hrx_backend, hrx.query_norm_weight, query_nw.data(),
                          query_nw.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.key_norm_weight, hrx_backend, hrx.key_norm_weight, key_nw.data(),
                          key_nw.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.key_cache, hrx_backend, hrx.key_cache, key_cache.data(),
                          key_cache.size() * sizeof(ggml_fp16_t));
    set_tensor_pair_bytes(cpu_backend, cpu.value_cache, hrx_backend, hrx.value_cache, value_cache.data(),
                          value_cache.size() * sizeof(ggml_fp16_t));
}

static std::pair<std::vector<float>, std::vector<float>> run_attention_postprocess_cpu_reference_case(
    bool check_decode = false, bool implicit_rope = false, const char * addon_route = nullptr) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 32 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    const int64_t token_count          = check_decode ? 1 : 2;
    const int64_t query_head_count     = check_decode ? 32 : 4;
    const int64_t key_value_head_count = check_decode ? 4 : 2;
    const int64_t cache_row_count      = check_decode ? 1024 : 8;
    const int64_t query_size           = query_head_count * kQwenFlashHeadSize;
    const int64_t key_value_size       = key_value_head_count * kQwenFlashHeadSize;
    const bool    explicit_factors        = !implicit_rope;
    AttentionPostprocessGraph cpu = check_decode ?
        build_decode_attention_qkv_graph(cpu_ctx) :
        build_attention_postprocess_graph(cpu_ctx, token_count, query_head_count,
                                          key_value_head_count, cache_row_count, explicit_factors);
    AttentionPostprocessGraph hrx = check_decode ?
        build_decode_attention_qkv_graph(hrx_ctx) :
        build_attention_postprocess_graph(hrx_ctx, token_count, query_head_count,
                                          key_value_head_count, cache_row_count, explicit_factors);

    auto hrx_query_buffer = allocate_test_weight(hrx_backend, hrx.query_weight);
    auto hrx_key_buffer   = allocate_test_weight(hrx_backend, hrx.key_weight);
    auto hrx_value_buffer = allocate_test_weight(hrx_backend, hrx.value_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    // A stable graph UID exercises the cached execution contract across changing inputs.
    hrx_graph->uid = check_decode ? 4003 : 4002;
    ggml_build_forward_expand(cpu_graph, cpu.query_output);
    ggml_build_forward_expand(cpu_graph, cpu.key_output);
    ggml_build_forward_expand(cpu_graph, cpu.value_output);
    ggml_build_forward_expand(hrx_graph, hrx.query_output);
    ggml_build_forward_expand(hrx_graph, hrx.key_output);
    ggml_build_forward_expand(hrx_graph, hrx.value_output);

    require_kernel_subsequence_route(scheduled_kernel_sequence(hrx_graph),
                                    { check_decode ? "qwen3_moe:qwen3_moe_attention_qkv_postprocess_fused_decode" :
                                                     "qwen3_moe:qwen3_moe_attention_postprocess_f32_f16" },
                                    addon_route);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    std::vector<int32_t> positions = check_decode ? std::vector<int32_t>{ 8 } : std::vector<int32_t>{ 8, 9 };
    std::vector<float> factors(static_cast<size_t>(kQwenFlashHeadSize / 2), 1.0f);
    std::vector<int64_t>           cache_indices = make_i64_mod_data(token_count, cache_row_count);

    initialize_attention_postprocess_data(cpu_backend, cpu, hrx_backend, hrx);
    set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions, positions.data(),
                          positions.size() * sizeof(int32_t));
    set_tensor_pair_bytes(cpu_backend, cpu.freq_factors, hrx_backend, hrx.freq_factors, factors.data(),
                          factors.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.key_cache_indices, hrx_backend, hrx.key_cache_indices, cache_indices.data(),
                          cache_indices.size() * sizeof(int64_t));
    set_tensor_pair_bytes(cpu_backend, cpu.value_cache_indices, hrx_backend, hrx.value_cache_indices,
                          cache_indices.data(), cache_indices.size() * sizeof(int64_t));

    ggml_backend_hrx_cache_stats first_stats = {};
    const int rounds = implicit_rope ? 1 : 3;
    std::vector<float> unit_query;
    std::vector<float> unit_key_cache;
    for (int round = 0; round < rounds; ++round) {
        const bool factor_change_round = round == 1;
        const bool update_factors = factor_change_round && explicit_factors;
        if (update_factors) {
            for (size_t channel = 0; channel < factors.size(); ++channel) {
                factors[channel] = channel % 3 == 0 ? 0.5f : channel % 3 == 1 ? 2.0f : 4.0f;
            }
            set_tensor_pair_bytes(cpu_backend, cpu.freq_factors, hrx_backend, hrx.freq_factors,
                                  factors.data(), factors.size() * sizeof(float));
        }
        if (round == 2) {
            for (int64_t token = 0; token < token_count; ++token) {
                positions[token] += static_cast<int32_t>(cache_row_count);
                cache_indices[token] = positions[token] % cache_row_count;
            }
            set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions,
                                  positions.data(), positions.size() * sizeof(int32_t));
            set_tensor_pair_bytes(cpu_backend, cpu.key_cache_indices, hrx_backend, hrx.key_cache_indices,
                                  cache_indices.data(), cache_indices.size() * sizeof(int64_t));
            set_tensor_pair_bytes(cpu_backend, cpu.value_cache_indices, hrx_backend, hrx.value_cache_indices,
                                  cache_indices.data(), cache_indices.size() * sizeof(int64_t));
        }
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx.query_output), get_f32_tensor(cpu_backend, cpu.query_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.key_output), get_f32_tensor(cpu_backend, cpu.key_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.value_output), get_f32_tensor(cpu_backend, cpu.value_output), 2.0f,
                      5.0e-2f);

        const auto actual_query = get_f32_tensor(hrx_backend, hrx.query_output);
        const auto actual_key_cache = get_f32_tensor(hrx_backend, hrx.key_cache);
        if (round == 0) {
            unit_query = actual_query;
            unit_key_cache = actual_key_cache;
        } else if (round == 1) {
            auto rotated = [](const std::vector<float> & base, int64_t row, int64_t head_count,
                              int64_t position, const std::vector<float> & divisors) {
                std::vector<float> expected = base;
                const float theta_step = std::pow(10000.0f, -2.0f / static_cast<float>(kQwenFlashHeadSize));
                for (int64_t head = 0; head < head_count; ++head) {
                    float theta = 1.0f;
                    for (int64_t channel = 0; channel < kQwenFlashHeadSize / 2; ++channel) {
                        const size_t low = static_cast<size_t>(row * head_count * kQwenFlashHeadSize +
                                                                head * kQwenFlashHeadSize + channel);
                        const size_t high = low + kQwenFlashHeadSize / 2;
                        const float angle = static_cast<float>(position) * theta *
                                            (1.0f / divisors[channel] - 1.0f);
                        expected[low] = base[low] * std::cos(angle) - base[high] * std::sin(angle);
                        expected[high] = base[low] * std::sin(angle) + base[high] * std::cos(angle);
                        theta *= theta_step;
                    }
                }
                return expected;
            };
            std::vector<float> expected_query = unit_query;
            std::vector<float> expected_key_cache = unit_key_cache;
            for (int64_t token = 0; token < token_count; ++token) {
                const auto query_row = rotated(unit_query, token, query_head_count, positions[token], factors);
                const auto key_row = rotated(unit_key_cache, cache_indices[token], key_value_head_count,
                                             positions[token], factors);
                const size_t query_offset = static_cast<size_t>(token * query_size);
                const size_t key_offset = static_cast<size_t>(cache_indices[token] * key_value_size);
                std::copy_n(query_row.begin() + query_offset, query_size, expected_query.begin() + query_offset);
                std::copy_n(key_row.begin() + key_offset, key_value_size,
                            expected_key_cache.begin() + key_offset);
            }
            float maximum_rotation_change = 0.0f;
            for (size_t i = 0; i < expected_query.size(); ++i) {
                maximum_rotation_change = std::max(maximum_rotation_change,
                                                   std::abs(expected_query[i] - unit_query[i]));
            }
            REQUIRE(maximum_rotation_change > 0.1f);
            require_close(actual_query, expected_query, 5.0e-3f, 5.0e-3f);
            require_close(actual_key_cache, expected_key_cache, 1.0e-2f, 1.0e-2f);
        }

        if (explicit_factors) {
            std::vector<float> actual_factors(factors.size());
            ggml_backend_tensor_get(hrx.freq_factors, actual_factors.data(), 0,
                                    actual_factors.size() * sizeof(float));
            REQUIRE(actual_factors == factors);
        }
        if (round == 2) {
            std::vector<int32_t> actual_positions(positions.size());
            std::vector<int64_t> actual_key_indices(cache_indices.size());
            std::vector<int64_t> actual_value_indices(cache_indices.size());
            ggml_backend_tensor_get(hrx.positions, actual_positions.data(), 0,
                                    actual_positions.size() * sizeof(int32_t));
            ggml_backend_tensor_get(hrx.key_cache_indices, actual_key_indices.data(), 0,
                                    actual_key_indices.size() * sizeof(int64_t));
            ggml_backend_tensor_get(hrx.value_cache_indices, actual_value_indices.data(), 0,
                                    actual_value_indices.size() * sizeof(int64_t));
            REQUIRE(actual_positions == positions);
            REQUIRE(actual_key_indices == cache_indices);
            REQUIRE(actual_value_indices == cache_indices);
        }
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        if (round == 0) {
            first_stats = stats;
        } else {
            REQUIRE(stats.prepared_program_builds == first_stats.prepared_program_builds);
            REQUIRE(stats.graph_program_builds == first_stats.graph_program_builds);
            REQUIRE(stats.graph_program_hits > first_stats.graph_program_hits);
        }
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
    return { unit_query, unit_key_cache };
}

static void run_attention_postprocess_metadata_reuse_case() {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 32 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    constexpr int64_t token_count          = 2;
    constexpr int64_t query_head_count     = 4;
    constexpr int64_t key_value_head_count = 2;
    constexpr int64_t cache_row_count      = 8;
    constexpr int64_t query_size           = query_head_count * kQwenFlashHeadSize;
    constexpr int64_t key_value_size       = key_value_head_count * kQwenFlashHeadSize;
    AttentionPostprocessGraph cpu = build_attention_postprocess_graph(
        cpu_ctx, token_count, query_head_count, key_value_head_count, cache_row_count);
    AttentionPostprocessGraph hrx = build_attention_postprocess_graph(
        hrx_ctx, token_count, query_head_count, key_value_head_count, cache_row_count);
    ggml_tensor * cpu_flash = append_qwen_full_cache_flash_attention_consumer(
        cpu_ctx, cpu, token_count, query_head_count, key_value_head_count, cache_row_count);
    ggml_tensor * hrx_flash = append_qwen_full_cache_flash_attention_consumer(
        hrx_ctx, hrx, token_count, query_head_count, key_value_head_count, cache_row_count);
    ggml_set_output(cpu.query_output);
    ggml_set_output(hrx.query_output);

    auto hrx_query_buffer = allocate_test_weight(hrx_backend, hrx.query_weight);
    auto hrx_key_buffer   = allocate_test_weight(hrx_backend, hrx.key_weight);
    auto hrx_value_buffer = allocate_test_weight(hrx_backend, hrx.value_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    // A stable graph UID exercises the cached execution contract across changing inputs.
    hrx_graph->uid = 4001;
    ggml_build_forward_expand(cpu_graph, cpu.query_output);
    ggml_build_forward_expand(cpu_graph, cpu.key_output);
    ggml_build_forward_expand(cpu_graph, cpu.value_output);
    ggml_build_forward_expand(hrx_graph, hrx.query_output);
    ggml_build_forward_expand(hrx_graph, hrx.key_output);
    ggml_build_forward_expand(hrx_graph, hrx.value_output);
    ggml_build_forward_expand(cpu_graph, cpu_flash);
    ggml_build_forward_expand(hrx_graph, hrx_flash);
    REQUIRE(ggml_backend_supports_op(hrx_backend, hrx_flash));
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph),
                               { "qwen3_moe:qwen3_moe_attention_postprocess_f32_f16" });

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    initialize_attention_postprocess_data(cpu_backend, cpu, hrx_backend, hrx);
    // Keep factors fixed so each execution changes only caller attention metadata.
    const std::vector<float> factors(static_cast<size_t>(kQwenFlashHeadSize / 2), 1.0f);
    set_tensor_pair_bytes(cpu_backend, cpu.freq_factors, hrx_backend, hrx.freq_factors,
                          factors.data(), factors.size() * sizeof(float));
    std::vector<int32_t> positions(token_count);
    std::vector<int64_t> cache_indices(token_count);
    ggml_backend_hrx_cache_stats first_stats = {};
    for (int round = 0; round < 3; ++round) {
        std::vector<ggml_fp16_t> supplied_mask(token_count * cache_row_count, ggml_fp32_to_fp16(-INFINITY));
        for (int64_t token = 0; token < token_count; ++token) {
            positions[token] = static_cast<int32_t>(6 + round * token_count + token);
            cache_indices[token] = positions[token] % cache_row_count;
            // A window of one retains exactly the current physical row, including after wrap.
            supplied_mask[token * cache_row_count + cache_indices[token]] = ggml_fp32_to_fp16(0.0f);
        }
        set_tensor_pair_bytes(cpu_backend, cpu.attention_mask, hrx_backend, hrx.attention_mask,
                              supplied_mask.data(), supplied_mask.size() * sizeof(ggml_fp16_t));
        set_tensor_pair_bytes(cpu_backend, cpu.positions, hrx_backend, hrx.positions,
                              positions.data(), positions.size() * sizeof(int32_t));
        set_tensor_pair_bytes(cpu_backend, cpu.key_cache_indices, hrx_backend, hrx.key_cache_indices,
                              cache_indices.data(), cache_indices.size() * sizeof(int64_t));
        set_tensor_pair_bytes(cpu_backend, cpu.value_cache_indices, hrx_backend, hrx.value_cache_indices,
                              cache_indices.data(), cache_indices.size() * sizeof(int64_t));
        REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(cpu_backend);
        ggml_backend_synchronize(hrx_backend);
        require_close(get_f32_tensor(hrx_backend, hrx.query_output), get_f32_tensor(cpu_backend, cpu.query_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.key_output), get_f32_tensor(cpu_backend, cpu.key_output), 2.0f,
                      5.0e-2f);
        require_close(get_f32_tensor(hrx_backend, hrx.value_output), get_f32_tensor(cpu_backend, cpu.value_output), 2.0f,
                      5.0e-2f);

        std::vector<float> actual_factors(factors.size());
        ggml_backend_tensor_get(hrx.freq_factors, actual_factors.data(), 0,
                                actual_factors.size() * sizeof(float));
        REQUIRE(actual_factors == factors);

        std::vector<int32_t> actual_positions(positions.size());
        std::vector<int64_t> actual_key_indices(cache_indices.size());
        std::vector<int64_t> actual_value_indices(cache_indices.size());
        ggml_backend_tensor_get(hrx.positions, actual_positions.data(), 0,
                                actual_positions.size() * sizeof(int32_t));
        ggml_backend_tensor_get(hrx.key_cache_indices, actual_key_indices.data(), 0,
                                actual_key_indices.size() * sizeof(int64_t));
        ggml_backend_tensor_get(hrx.value_cache_indices, actual_value_indices.data(), 0,
                                actual_value_indices.size() * sizeof(int64_t));
        REQUIRE(actual_positions == positions);
        REQUIRE(actual_key_indices == cache_indices);
        REQUIRE(actual_value_indices == cache_indices);

        std::vector<ggml_fp16_t> actual_mask(supplied_mask.size());
        ggml_backend_tensor_get(hrx.attention_mask, actual_mask.data(), 0,
                                actual_mask.size() * sizeof(ggml_fp16_t));
        REQUIRE(actual_mask == supplied_mask);

        const auto cached_values = get_f32_tensor(hrx_backend, hrx.value_cache);
        std::vector<float> expected(token_count * query_size);
        for (int64_t token = 0; token < token_count; ++token) {
            for (int64_t head = 0; head < query_head_count; ++head) {
                const int64_t value_head = head / (query_head_count / key_value_head_count);
                for (int64_t channel = 0; channel < kQwenFlashHeadSize; ++channel) {
                    expected[token * query_size + head * kQwenFlashHeadSize + channel] =
                        cached_values[cache_indices[token] * key_value_size +
                                      value_head * kQwenFlashHeadSize + channel];
                }
            }
        }
        require_close(get_f32_tensor(hrx_backend, hrx_flash), expected, 2.0e-3f, 1.0e-3f);
        ggml_backend_hrx_cache_stats stats = {};
        REQUIRE(ggml_backend_hrx_get_cache_stats(hrx_backend, &stats));
        if (round == 0) {
            first_stats = stats;
        } else {
            REQUIRE(stats.prepared_program_builds == first_stats.prepared_program_builds);
            REQUIRE(stats.graph_program_builds == first_stats.graph_program_builds);
            REQUIRE(stats.graph_program_hits > first_stats.graph_program_hits);
        }
    }

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_routed_moe_cpu_reference_case(ggml_type down_weight_type, bool include_next_rmsnorm) {
    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size         = 64 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * cpu_ctx  = ggml_init(params);
    ggml_context * hrx_ctx  = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    RoutedMoeGraph cpu = build_routed_moe_graph(cpu_ctx, down_weight_type, include_next_rmsnorm);
    RoutedMoeGraph hrx = build_routed_moe_graph(hrx_ctx, down_weight_type, include_next_rmsnorm);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(hrx_graph, hrx.output);

    std::vector<std::string> expected = {
        "qwen3_moe:qwen3_moe_router_top8_f32",
        "loom_libs:ggml_moe_build_expert_table",
        "loom_libs:ggml_moe_build_expert_partition_table",
        "loom_libs:ggml_mul_mat_id_swiglu_f16_f16_wmma",
        "loom_libs:ggml_mul_mat_id_f16_f16_wmma",
        include_next_rmsnorm ? "qwen3_moe:qwen3_moe_routed_down_weighted_reduce_next_rmsnorm_f32" :
                               "qwen3_moe:qwen3_moe_routed_down_weighted_reduce_f16_f32",
    };
    require_kernel_subsequence(scheduled_kernel_sequence(hrx_graph), expected);

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const std::vector<float> logits = make_router_logits(1);
    const std::vector<float> input  = make_pattern_f32(kQwenHiddenSize, 15, 0.01f);
    const std::vector<float> hidden = make_pattern_f32(kQwenHiddenSize, 16, 0.02f);
    set_tensor_pair_bytes(cpu_backend, cpu.logits, hrx_backend, hrx.logits, logits.data(),
                          logits.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.hidden_state, hrx_backend, hrx.hidden_state, hidden.data(),
                          hidden.size() * sizeof(float));
    if (include_next_rmsnorm) {
        const std::vector<float> norm = make_weight(kQwenHiddenSize);
        set_tensor_pair_bytes(cpu_backend, cpu.norm_weight, hrx_backend, hrx.norm_weight, norm.data(),
                              norm.size() * sizeof(float));
    }

    {
        const std::vector<uint8_t> gate =
            make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenMoeIntermediate * kQwenRouterExpertCount, 17);
        set_tensor_pair_bytes(cpu_backend, cpu.gate_weight, hrx_backend, hrx.gate_weight, gate.data(), gate.size());
    }
    {
        const std::vector<uint8_t> up =
            make_quantized_rows(GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenMoeIntermediate * kQwenRouterExpertCount, 18);
        set_tensor_pair_bytes(cpu_backend, cpu.up_weight, hrx_backend, hrx.up_weight, up.data(), up.size());
    }
    {
        const std::vector<uint8_t> down =
            make_quantized_rows(down_weight_type, kQwenMoeIntermediate, kQwenHiddenSize * kQwenRouterExpertCount, 19);
        set_tensor_pair_bytes(cpu_backend, cpu.down_weight, hrx_backend, hrx.down_weight, down.data(), down.size());
    }

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    require_close(get_f32_tensor(hrx_backend, hrx.output), get_f32_tensor(cpu_backend, cpu.output), 2.5f, 1.0e-1f);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_routed_pair_cpu_reference_case(ggml_type gate_type, ggml_type up_type, int64_t token_count) {
    constexpr int64_t input_size = 256;
    constexpr int64_t output_size = 128;
    constexpr int64_t expert_count = 4;
    constexpr int64_t route_count = 2;

    ggml_backend_t cpu_backend = init_cpu_backend();
    ggml_backend_t hrx_backend = ggml_backend_hrx_init(0);
    REQUIRE(hrx_backend != nullptr);

    ggml_init_params params = {};
    params.mem_size = 8 * 1024 * 1024;
    params.no_alloc = true;
    ggml_context * cpu_ctx = ggml_init(params);
    ggml_context * hrx_ctx = ggml_init(params);
    REQUIRE(cpu_ctx != nullptr);
    REQUIRE(hrx_ctx != nullptr);

    struct RoutedPairGraph {
        ggml_tensor * gate_weight;
        ggml_tensor * up_weight;
        ggml_tensor * input;
        ggml_tensor * route_ids;
        ggml_tensor * output;
    };
    auto build = [=](ggml_context * ctx) {
        RoutedPairGraph graph = {};
        graph.gate_weight = ggml_new_tensor_3d(ctx, gate_type, input_size, output_size, expert_count);
        graph.up_weight = ggml_new_tensor_3d(ctx, up_type, input_size, output_size, expert_count);
        graph.input = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, input_size, 1, token_count);
        graph.route_ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, route_count, token_count);
        REQUIRE(graph.gate_weight != nullptr);
        REQUIRE(graph.up_weight != nullptr);
        REQUIRE(graph.input != nullptr);
        REQUIRE(graph.route_ids != nullptr);
        ggml_tensor * gate = ggml_mul_mat_id(ctx, graph.gate_weight, graph.input, graph.route_ids);
        ggml_tensor * up = ggml_mul_mat_id(ctx, graph.up_weight, graph.input, graph.route_ids);
        REQUIRE(gate != nullptr);
        REQUIRE(up != nullptr);
        graph.output = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
        REQUIRE(graph.output != nullptr);
        return graph;
    };
    const RoutedPairGraph cpu = build(cpu_ctx);
    const RoutedPairGraph hrx = build(hrx_ctx);
    auto hrx_gate_buffer = allocate_test_weight(hrx_backend, hrx.gate_weight);
    auto hrx_up_buffer = allocate_test_weight(hrx_backend, hrx.up_weight);

    ggml_cgraph * cpu_graph = ggml_new_graph(cpu_ctx);
    ggml_cgraph * hrx_graph = ggml_new_graph(hrx_ctx);
    REQUIRE(cpu_graph != nullptr);
    REQUIRE(hrx_graph != nullptr);
    ggml_build_forward_expand(cpu_graph, cpu.output);
    ggml_build_forward_expand(hrx_graph, hrx.output);
    // engine#2774: engine#572 made the workgroup-table decode the default for an IQ3_XXS gate or up weight.
    // GGML_HRX_IQ3S_TABLE_DECODE=0 puts the skinny/tiled selector back.
    const char * iq3s_env      = std::getenv("GGML_HRX_IQ3S_TABLE_DECODE");
    const bool   iq3s_disabled = iq3s_env != nullptr && std::strcmp(iq3s_env, "0") == 0;
    const bool   iq3s_pair     = !iq3s_disabled && (gate_type == GGML_TYPE_IQ3_XXS || up_type == GGML_TYPE_IQ3_XXS);
    // engine#679: one token through a pair with an IQ3_XXS weight runs the routed kquant decode, unless
    // GGML_HRX_KQUANT_MOE_DECODE=0 (=all also takes it; every pair here has an IQ3_XXS weight).
    const char * moe_env    = std::getenv("GGML_HRX_KQUANT_MOE_DECODE");
    const bool   moe_decode = token_count == 1 && (moe_env == nullptr || std::strcmp(moe_env, "0") != 0) &&
                            (gate_type == GGML_TYPE_IQ3_XXS || up_type == GGML_TYPE_IQ3_XXS);
    const char * expected_kernel = moe_decode ? "loom_libs:ggml_kquant_moe_swiglu_decode_f32" :
                                   iq3s_pair ? "loom_libs:ggml_mul_mat_id_swiglu_f32_f32_wmma_iq3s_table" :
                                   token_count <= 5 ?
                                       "loom_libs:ggml_mul_mat_id_skinny_pair_input_f32_swiglu_publish_f32" :
                                       "loom_libs:ggml_mul_mat_id_tiled_pair_input_f32_swiglu_publish_f32";
    // engine#3120 opt-in: the add-on's mul_mat_id takes a Q4_K gate on its own and splits a mixed Q4_K / IQ3_XXS pair
    // (the IQ3_XXS half then runs the generic expert matmul); the row still compares against its CPU reference.
    require_kernel_subsequence_route(scheduled_kernel_sequence(hrx_graph), { expected_kernel }, "addon_routed_gate");

    ggml_backend_buffer_t cpu_buffer = ggml_backend_alloc_ctx_tensors(cpu_ctx, cpu_backend);
    ggml_backend_buffer_t hrx_buffer = ggml_backend_alloc_ctx_tensors(hrx_ctx, hrx_backend);
    REQUIRE(cpu_buffer != nullptr);
    REQUIRE(hrx_buffer != nullptr);

    const int64_t row_count = output_size * expert_count;
    const std::vector<uint8_t> gate_weight = make_matmul_weight_bytes(gate_type, input_size, row_count, 6);
    const std::vector<uint8_t> up_weight = make_matmul_weight_bytes(up_type, input_size, row_count, 11);
    const std::vector<float> input = make_pattern_f32(input_size * token_count, 7, 0.1f);
    std::vector<int32_t> route_ids(static_cast<size_t>(route_count * token_count));
    for (int64_t token = 0; token < token_count; ++token) {
        route_ids[static_cast<size_t>(route_count * token)] = static_cast<int32_t>(token % expert_count);
        route_ids[static_cast<size_t>(route_count * token + 1)] = static_cast<int32_t>((token + 1) % expert_count);
    }
    set_tensor_pair_bytes(cpu_backend, cpu.gate_weight, hrx_backend, hrx.gate_weight, gate_weight.data(),
                          gate_weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu.up_weight, hrx_backend, hrx.up_weight, up_weight.data(), up_weight.size());
    set_tensor_pair_bytes(cpu_backend, cpu.input, hrx_backend, hrx.input, input.data(), input.size() * sizeof(float));
    set_tensor_pair_bytes(cpu_backend, cpu.route_ids, hrx_backend, hrx.route_ids, route_ids.data(),
                          route_ids.size() * sizeof(int32_t));

    REQUIRE(ggml_backend_graph_compute(cpu_backend, cpu_graph) == GGML_STATUS_SUCCESS);
    REQUIRE(ggml_backend_graph_compute(hrx_backend, hrx_graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(cpu_backend);
    ggml_backend_synchronize(hrx_backend);
    const std::vector<float> expected = get_f32_tensor(cpu_backend, cpu.output);
    const std::vector<float> actual = get_f32_tensor(hrx_backend, hrx.output);
    REQUIRE(actual.size() == expected.size());
    double squared_error_sum = 0.0;
    double reference_energy = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        REQUIRE(std::isfinite(actual[i]));
        REQUIRE(std::isfinite(expected[i]));
        const double difference = static_cast<double>(actual[i]) - expected[i];
        squared_error_sum += difference * difference;
        reference_energy += static_cast<double>(expected[i]) * expected[i];
    }
    REQUIRE(reference_energy > 1.0e-6);
    const double normalized_mean_squared_error = squared_error_sum / reference_energy;
    std::fprintf(stderr, "routed pair gate=%s up=%s tokens=%" PRId64 " NMSE=%g\n", ggml_type_name(gate_type),
                 ggml_type_name(up_type), token_count, normalized_mean_squared_error);
    REQUIRE(normalized_mean_squared_error <= 5.0e-4);

    ggml_backend_buffer_free(cpu_buffer);
    ggml_backend_buffer_free(hrx_buffer);
    ggml_free(cpu_ctx);
    ggml_free(hrx_ctx);
    ggml_backend_free(cpu_backend);
    ggml_backend_free(hrx_backend);
}

static void run_decode_routed_moe_scheduling_case(ggml_type down_weight_type, bool alias_gate_input = false) {
    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    ggml_tensor * hidden_state     = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, 1);
    ggml_tensor * attention_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    REQUIRE(hidden_state != nullptr);
    REQUIRE(attention_weight != nullptr);
    ggml_tensor * attention_rms = ggml_rms_norm(ctx, hidden_state, kQwenRmsNormEps);
    REQUIRE(attention_rms != nullptr);
    ggml_tensor * attention_prepared = ggml_mul(ctx, attention_rms, attention_weight);
    REQUIRE(attention_prepared != nullptr);
    ggml_tensor * moe_input = attention_prepared;
    if (alias_gate_input) {
        moe_input = ggml_reshape_2d(ctx, attention_prepared, kQwenHiddenSize, 1);
        REQUIRE(moe_input != nullptr);
    }

    ggml_tensor * router_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, kQwenHiddenSize, kQwenRouterExpertCount);
    REQUIRE(router_weight != nullptr);
    ggml_tensor * logits = ggml_mul_mat(ctx, router_weight, attention_prepared);
    REQUIRE(logits != nullptr);
    ggml_tensor * route_ids     = nullptr;
    ggml_tensor * route_weights = build_qwen_router_top8_graph(ctx, logits, &route_ids);
    REQUIRE(route_ids != nullptr);
    REQUIRE(route_weights != nullptr);

    ggml_tensor * gate_weight =
        ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    ggml_tensor * up_weight =
        ggml_new_tensor_3d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenMoeIntermediate, kQwenRouterExpertCount);
    ggml_tensor * down_weight =
        ggml_new_tensor_3d(ctx, down_weight_type, kQwenMoeIntermediate, kQwenHiddenSize, kQwenRouterExpertCount);
    REQUIRE(gate_weight != nullptr);
    REQUIRE(up_weight != nullptr);
    REQUIRE(down_weight != nullptr);

    ggml_tensor * gate = ggml_mul_mat_id(ctx, gate_weight, moe_input, route_ids);
    ggml_tensor * up   = ggml_mul_mat_id(ctx, up_weight, moe_input, route_ids);
    REQUIRE(gate != nullptr);
    REQUIRE(up != nullptr);
    ggml_tensor * glu = ggml_glu_split(ctx, gate, up, GGML_GLU_OP_SWIGLU);
    REQUIRE(glu != nullptr);
    ggml_tensor * down = ggml_mul_mat_id(ctx, down_weight, glu, route_ids);
    REQUIRE(down != nullptr);
    ggml_tensor * weighted = ggml_mul(ctx, down, route_weights);
    REQUIRE(weighted != nullptr);

    std::vector<ggml_tensor *> route_views;
    route_views.reserve(kQwenRouterRouteCount);
    for (int64_t route = 0; route < kQwenRouterRouteCount; ++route) {
        ggml_tensor * view = ggml_view_2d(ctx, weighted, kQwenHiddenSize, 1, weighted->nb[2],
                                          static_cast<size_t>(route) * weighted->nb[1]);
        REQUIRE(view != nullptr);
        route_views.push_back(view);
    }

    ggml_tensor * reduced = route_views.front();
    for (size_t i = 1; i < route_views.size(); ++i) {
        reduced = ggml_add(ctx, reduced, route_views[i]);
        REQUIRE(reduced != nullptr);
    }
    ggml_tensor * residual = ggml_add(ctx, hidden_state, reduced);
    REQUIRE(residual != nullptr);
    ggml_tensor * next_norm_weight = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, kQwenHiddenSize);
    REQUIRE(next_norm_weight != nullptr);
    ggml_tensor * next_rms = ggml_rms_norm(ctx, residual, kQwenRmsNormEps);
    REQUIRE(next_rms != nullptr);
    ggml_tensor * output = ggml_mul(ctx, next_rms, next_norm_weight);
    REQUIRE(output != nullptr);
    ggml_tensor * next_weight = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_K, kQwenHiddenSize, kQwenHiddenSize);
    ggml_tensor * next_output = ggml_mul_mat(ctx, next_weight, output);
    REQUIRE(next_weight != nullptr);
    REQUIRE(next_output != nullptr);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    REQUIRE(graph != nullptr);
    ggml_build_forward_expand(graph, next_output);

    // engine#2774: the gate/up pair publishes q8 for a Q4_K down projection, and the down projection is the generic
    // decode expert matmul (a hip: object in the add-on build); the route weighting and reduce run as binaries.
    const std::vector<std::string> sequence = scheduled_kernel_sequence(graph);
    require_kernel_subsequence(sequence, {
        "qwen3_moe:qwen3_moe_rmsnorm_f32_quantize_q8_1_x4",
        "qwen3_moe:qwen3_moe_router_projection_top8_fused_decode_f32",
        down_weight_type == GGML_TYPE_Q4_K ? "qwen3_moe:qwen3_moe_routed_gate_up_swiglu_q4k_q8_1_x4_next_q8" :
                                             "qwen3_moe:qwen3_moe_routed_gate_up_swiglu_q4k_q8",
    });
    require_kernel_subsequence_route(sequence, { "loom_libs:ggml_mul_mat_id_decode_f32_wave64" }, "addon_routed_down");
    ggml_free(ctx);
}

static void run_decode_attention_qkv_scheduling_case() {
    ggml_init_params params = {};
    params.mem_size         = 128 * 1024 * 1024;
    params.no_alloc         = true;
    ggml_context * ctx      = ggml_init(params);
    REQUIRE(ctx != nullptr);

    AttentionPostprocessGraph graph  = build_decode_attention_qkv_graph(ctx);
    ggml_tensor * flash = append_qwen_full_cache_flash_attention_consumer(ctx, graph, 1, 32, 4, 1024);
    ggml_cgraph *             cgraph = ggml_new_graph(ctx);
    REQUIRE(cgraph != nullptr);
    ggml_build_forward_expand(cgraph, graph.query_output);
    ggml_build_forward_expand(cgraph, graph.key_output);
    ggml_build_forward_expand(cgraph, graph.value_output);
    ggml_build_forward_expand(cgraph, flash);

    require_kernel_subsequence_route(scheduled_kernel_sequence(cgraph),
                                     { "qwen3_moe:qwen3_moe_rmsnorm_f32_quantize_q8_1_x4",
                                       "qwen3_moe:qwen3_moe_attention_qkv_postprocess_fused_decode" },
                                     "gemv_wide_decode");
    auto imported = ggml::hrx::import_ggml_graph(*cgraph);
    REQUIRE(imported.valid());
    ggml::hrx::DispatchScheduler scheduler;
    REQUIRE(scheduler.schedule_graph(imported.graph, { "gfx1151" }));
    REQUIRE(scheduler.plan().initialization_dispatches.empty());
    ggml_free(ctx);
}

struct SsmConvPrefillGraph {
    ggml_context * ctx = nullptr;
    ggml_tensor * input = nullptr;
    ggml_tensor * weight = nullptr;
    ggml_tensor * pool = nullptr;
    ggml_tensor * initial = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * filter = nullptr;
    ggml_tensor * output = nullptr;
    ggml_tensor * cache = nullptr;
    ggml_cgraph * graph = nullptr;
};

static SsmConvPrefillGraph make_ssm_conv_prefill_graph(ggml_type type,
                                                       int64_t   k,
                                                       int64_t   n,
                                                       bool      expose,
                                                       bool      gathered,
                                                       bool      clear_state) {
    ggml_init_params params = {};
    params.mem_size = 32 * 1024 * 1024;
    params.no_alloc = true;
    SsmConvPrefillGraph c;
    c.ctx = ggml_init(params);
    REQUIRE(c.ctx != nullptr);
    c.input = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, k, 512);
    c.weight = ggml_new_tensor_2d(c.ctx, type, k, n);
    c.pool = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3 * n, 2);
    c.initial = ggml_new_tensor_3d(c.ctx, GGML_TYPE_F32, 3, n, 1);
    c.ids = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 1);
    c.filter = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 4, n);
    c.graph = ggml_new_graph(c.ctx);
    auto state = c.initial;
    if (gathered) {
        if (clear_state) {
            auto row = ggml_view_2d(c.ctx, c.pool, 3 * n, 1, c.pool->nb[1], 0);
            ggml_build_forward_expand(c.graph, ggml_scale_inplace(c.ctx, row, 0.0f));
        }
        state = ggml_get_rows(c.ctx, c.pool, c.ids);
        ggml_build_forward_expand(c.graph, state);
        state = ggml_reshape_3d(c.ctx, state, 3, n, 1);
    }
    auto raw = ggml_mul_mat(c.ctx, c.weight, c.input);
    auto x = ggml_reshape_3d(c.ctx, raw, n, 512, 1);
    auto window = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
    auto tail = ggml_view_3d(c.ctx, window, 3, n, 1, window->nb[1], window->nb[2], 512 * sizeof(float));
    c.cache = ggml_view_2d(c.ctx, c.pool, 3 * n, 1, c.pool->nb[1], 0);
    ggml_build_forward_expand(c.graph, ggml_cpy(c.ctx, tail, c.cache));
    c.output = ggml_silu(c.ctx, ggml_ssm_conv(c.ctx, window, c.filter));
    ggml_set_output(c.output);
    ggml_build_forward_expand(c.graph, c.output);
    if (expose) {
        ggml_set_output(raw);
        ggml_build_forward_expand(c.graph, ggml_scale(c.ctx, raw, 0.5f));
    }
    const auto sequence = scheduled_kernel_sequence(c.graph);
    const char * fused = gathered ? "loom_libs:ggml_mul_mat_quantized_f16_wmma_prefill_conv4_interior" :
                                    "loom_libs:ggml_mul_mat_quantized_f16_wmma_prefill_conv4";
    REQUIRE((std::find(sequence.begin(), sequence.end(), fused) != sequence.end()) == !expose);
    if (gathered && !expose) {
        REQUIRE(std::find(sequence.begin(), sequence.end(), "loom_libs:llm_ssm_conv_dconv4_silu_prefill_finish_f32") !=
                sequence.end());
    }
    return c;
}

static void run_ssm_conv_prefill_recurrent_case(ggml_type type, bool gathered, bool clear_state) {
    const int64_t k = 256;
    const int64_t n = 8192;
    auto backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    auto a = make_ssm_conv_prefill_graph(type, k, n, false, gathered, clear_state);
    auto b = make_ssm_conv_prefill_graph(type, k, n, true, gathered, clear_state);
    auto aw = allocate_test_weight(backend, a.weight);
    auto bw = allocate_test_weight(backend, b.weight);
    auto ab = ggml_backend_alloc_ctx_tensors(a.ctx, backend);
    auto bb = ggml_backend_alloc_ctx_tensors(b.ctx, backend);
    REQUIRE(ab != nullptr && bb != nullptr);
    const auto weights = make_matmul_weight_bytes(type, k, n, 6);
    const auto filters = make_pattern_f32(4 * n, 11, 0.0625f);
    const auto states = make_pattern_f32(6 * n, 17, 0.03125f);
    set_tensor_pair_bytes(backend, a.weight, backend, b.weight, weights.data(), weights.size());
    set_tensor_pair_bytes(backend, a.filter, backend, b.filter, filters.data(), filters.size() * sizeof(float));
    set_tensor_pair_bytes(backend, a.pool, backend, b.pool, states.data(), states.size() * sizeof(float));
    set_tensor_pair_bytes(backend, a.initial, backend, b.initial, states.data(), 3 * n * sizeof(float));
    for (int round = 0; round < 5; ++round) {
        const int32_t id = round % 2;
        set_tensor_pair_bytes(backend, a.ids, backend, b.ids, &id, sizeof(id));
        const auto input = make_pattern_f32(k * 512, 7 + round, 0.0625f);
        set_tensor_pair_bytes(backend, a.input, backend, b.input, input.data(), input.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(backend, a.graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        const auto actual = get_f32_tensor(backend, a.output);
        const auto expected = get_f32_tensor(backend, b.output);
        require_close(get_f32_tensor(backend, a.cache), get_f32_tensor(backend, b.cache), 0.0f, 0.0f);
        require_close(actual, expected, 0.0f, 0.0f);
    }
    ggml_backend_buffer_free(ab);
    ggml_backend_buffer_free(bb);
    aw.reset();
    bw.reset();
    ggml_free(a.ctx);
    ggml_free(b.ctx);
    ggml_backend_free(backend);
}

// One-token conv-state update whose state is either gathered (get_rows, a copy) or read in place from the cache row the
// update writes back (llm_graph_input_rs::s_copy_identity, engine C4-STREAMS). The fused decode kernel declares state
// and cache noalias, so its matcher must decline the in-place form (state and cache share storage); both forms must give
// the same output and cache.
struct SsmConvDecodeGraph {
    ggml_context * ctx    = nullptr;
    ggml_tensor *  x      = nullptr;
    ggml_tensor *  pool   = nullptr;
    ggml_tensor *  ids    = nullptr;
    ggml_tensor *  filter = nullptr;
    ggml_tensor *  output = nullptr;
    ggml_cgraph *  graph  = nullptr;
};

static SsmConvDecodeGraph make_ssm_conv_decode_graph(int64_t n, bool in_place) {
    ggml_init_params params = {};
    params.mem_size         = 8 * 1024 * 1024;
    params.no_alloc         = true;
    SsmConvDecodeGraph c;
    c.ctx = ggml_init(params);
    REQUIRE(c.ctx != nullptr);
    c.x      = ggml_new_tensor_1d(c.ctx, GGML_TYPE_F32, n);
    c.pool   = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 3 * n, 2);
    c.ids    = ggml_new_tensor_1d(c.ctx, GGML_TYPE_I32, 1);
    c.filter = ggml_new_tensor_2d(c.ctx, GGML_TYPE_F32, 4, n);
    c.graph  = ggml_new_graph(c.ctx);
    ggml_tensor * cache = ggml_view_2d(c.ctx, c.pool, 3 * n, 1, c.pool->nb[1], 0);
    ggml_tensor * state = nullptr;
    if (in_place) {
        state = ggml_reshape_3d(c.ctx, ggml_view_2d(c.ctx, c.pool, 3 * n, 1, c.pool->nb[1], 0), 3, n, 1);
    } else {
        ggml_tensor * rows = ggml_get_rows(c.ctx, c.pool, c.ids);
        ggml_build_forward_expand(c.graph, rows);
        state = ggml_reshape_3d(c.ctx, rows, 3, n, 1);
    }
    ggml_tensor * x      = ggml_reshape_3d(c.ctx, c.x, n, 1, 1);
    ggml_tensor * window = ggml_concat(c.ctx, state, ggml_transpose(c.ctx, x), 0);
    ggml_tensor * tail   = ggml_view_3d(c.ctx, window, 3, n, 1, window->nb[1], window->nb[2], sizeof(float));
    ggml_build_forward_expand(c.graph, ggml_cpy(c.ctx, tail, cache));
    c.output = ggml_silu(c.ctx, ggml_ssm_conv(c.ctx, window, c.filter));
    ggml_set_output(c.output);
    ggml_build_forward_expand(c.graph, c.output);
    const auto   sequence = scheduled_kernel_sequence(c.graph);
    const bool   fused    = std::find(sequence.begin(), sequence.end(),
                                      "loom_libs:llm_ssm_conv_dconv4_silu_decode_f32") != sequence.end();
    if (fused == in_place || std::getenv("HRX_TEST_PRINT_SEQUENCE") != nullptr) {
        for (const std::string & name : sequence) {
            std::fprintf(stderr, "  scheduled %s\n", name.c_str());
        }
    }
    REQUIRE(fused == !in_place);
    return c;
}

static void run_ssm_conv_decode_in_place_state_schedule_checks() {
    for (const bool in_place : { true, false }) {
        auto c = make_ssm_conv_decode_graph(8192, in_place);
        ggml_free(c.ctx);
    }
}

static void run_ssm_conv_decode_in_place_state_case() {
    const int64_t n       = 8192;
    auto          backend = ggml_backend_hrx_init(0);
    REQUIRE(backend != nullptr);
    auto a  = make_ssm_conv_decode_graph(n, true);
    auto b  = make_ssm_conv_decode_graph(n, false);
    auto ab = ggml_backend_alloc_ctx_tensors(a.ctx, backend);
    auto bb = ggml_backend_alloc_ctx_tensors(b.ctx, backend);
    REQUIRE(ab != nullptr && bb != nullptr);
    const auto    filters = make_pattern_f32(4 * n, 11, 0.0625f);
    const auto    states  = make_pattern_f32(6 * n, 17, 0.03125f);
    const int32_t id      = 0;
    set_tensor_pair_bytes(backend, a.filter, backend, b.filter, filters.data(), filters.size() * sizeof(float));
    set_tensor_pair_bytes(backend, a.pool, backend, b.pool, states.data(), states.size() * sizeof(float));
    set_tensor_pair_bytes(backend, a.ids, backend, b.ids, &id, sizeof(id));
    for (int round = 0; round < 6; ++round) {  // each round reads the state the previous one wrote
        const auto x = make_pattern_f32(n, 7 + round, 0.0625f);
        set_tensor_pair_bytes(backend, a.x, backend, b.x, x.data(), x.size() * sizeof(float));
        REQUIRE(ggml_backend_graph_compute(backend, a.graph) == GGML_STATUS_SUCCESS);
        REQUIRE(ggml_backend_graph_compute(backend, b.graph) == GGML_STATUS_SUCCESS);
        ggml_backend_synchronize(backend);
        require_close(get_f32_tensor(backend, a.pool), get_f32_tensor(backend, b.pool), 0.0f, 0.0f);
        require_close(get_f32_tensor(backend, a.output), get_f32_tensor(backend, b.output), 1e-6f, 1e-5f);
    }
    ggml_backend_buffer_free(ab);
    ggml_backend_buffer_free(bb);
    ggml_free(a.ctx);
    ggml_free(b.ctx);
    ggml_backend_free(backend);
}

static void run_vector_output_capacity_experiment() {
    constexpr int64_t kSmallVectorInputSize = 256;
    constexpr int64_t kAboveOldOutputSize   = 262208;
    constexpr int64_t kLiftedOutputSize     = 524288;

    run_dense_matmul_cpu_reference_case(GGML_TYPE_F32, kF32Decode, 1, kAboveOldOutputSize,
                                        kSmallVectorInputSize);
    run_dense_matmul_unary_cpu_reference_case(GGML_TYPE_F32, kF32Decode, 1,
                                              kAboveOldOutputSize, kSmallVectorInputSize);
    run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16, "loom_libs:ggml_mul_mat_add_f32_f32_decode_wave64", 1,
                                                kAboveOldOutputSize, true, false, false, kSmallVectorInputSize);
    run_dense_matmul_cpu_reference_case(GGML_TYPE_F16, kF32Decode, 1, kLiftedOutputSize,
                                        kSmallVectorInputSize);
}

static void run_vector_postops_cpu_reference_case() {
    constexpr int64_t kVectorInputSize  = 256;
    constexpr int64_t kVectorOutputSize = 256;

    run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16, "loom_libs:ggml_mul_mat_add_f32_f32_decode_wave64", 1,
                                                kVectorOutputSize, true, false, false, kVectorInputSize);
    run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16, "loom_libs:ggml_mul_mat_add_f32_f32_decode_wave64", 1,
                                                kVectorOutputSize, true, true, false, kVectorInputSize);
}

static const char * glu_op_name(ggml_glu_op op) {
    switch (op) {
        case GGML_GLU_OP_REGLU:
            return "reglu";
        case GGML_GLU_OP_GEGLU:
            return "geglu";
        case GGML_GLU_OP_SWIGLU:
            return "swiglu";
        case GGML_GLU_OP_SWIGLU_OAI:
            return "swiglu_oai";
        case GGML_GLU_OP_GEGLU_ERF:
            return "geglu_erf";
        case GGML_GLU_OP_GEGLU_QUICK:
            return "geglu_quick";
        case GGML_GLU_OP_COUNT:
            break;
    }
    return "unknown_glu";
}

static std::string type_name(ggml_type type) {
    return ggml_type_name(type);
}

using test_runner::Suite;

// engine#3488: five rows below assert behaviour only the HIP add-on's kernels provide -- a `*_lowtoken_dot`
// body the Loom corpus has no kernel for, or a native-weight binding the no-add-on path never materialises.
// The add-on build passes all five; the no-add-on build is the configuration that fails them, and it is not
// expected to meet them until the native path grows those kernels (the open decision in engine#3488). They are
// labelled known-fail ONLY in a build without the add-on, so the add-on build keeps asserting them and a
// no-add-on fix turns into an UNEXPECTED-PASS that must retire the label, instead of staying hidden behind it.
#if defined(GGML_HRX_HIP_ADDON)
template <typename F> static void addon_kernel_case(Suite & suite, std::string name, const char * reason, F && run) {
    (void) reason;  // the add-on build asserts the row: its kernels are the reason it passes
    suite.device_case(std::move(name), std::forward<F>(run));
}
#else
template <typename F> static void addon_kernel_case(Suite & suite, std::string name, const char * reason, F && run) {
    suite.known_fail_device_case(std::move(name), reason, std::forward<F>(run));
}
#endif

static void register_basic_ops_cases(Suite & suite) {
    suite.host_case("support.route_outcome", [] { run_route_outcome_checks(); });   // engine#3120: the route decision
    suite.host_case("support.rmsnorm", [] { run_rmsnorm_support_checks(); });
    suite.host_case("softmax_rows.scale.schedule", [] { run_softmax_rows_scale_schedule_checks(); });   // engine#3491
    suite.host_case("strided_elementwise.schedule", [] { run_strided_elementwise_schedule_checks(); });   // engine#3491
    suite.host_case("pad_tail.schedule", [] { run_pad_tail_schedule_checks(); });   // engine#3577
    suite.host_case("rmsnorm.strided.schedule", [] { run_rmsnorm_strided_schedule_checks(); });   // engine#3554
    // engine#3383: the fallback takes an alternate only through a full ordered layout alias, never through a reordering
    // view or a write that reuses the storage.
    suite.host_case("support.alternate_value_alias_lookup", [] { run_alternate_value_alias_lookup_checks(); });
    suite.host_case("support.activation_publication_contract", [] { run_activation_publication_contract_checks(); });
    suite.device_case("add_f32.cpu_reference", [] { run_add_f32_cpu_reference_case(); });
    suite.device_case("dynamic_generic_ops.cpu_reference", [] { run_dynamic_generic_ops_cpu_reference_case(); });
    // the model's own gate chain (softplus(alpha + dt) * A, sigmoid(beta), L2-normalised q/k): a direct GATED_DELTA_NET
    // with plain gate/beta inputs reaches no HRX matcher, so it has no form to test here
    suite.device_case("gdn_decode.state_in_place", [] { run_gdn_decode_state_in_place_case(true); });
    suite.device_case("gdn_decode.state_gathered", [] { run_gdn_decode_state_in_place_case(false); });
    for (int64_t tokens = 2; tokens <= 5; ++tokens) {
        suite.device_case("gdn_snapshot.cpu_reference." + std::to_string(tokens),
                          [tokens] { run_gdn_snapshot_cpu_reference_case(tokens); });
        suite.device_case("gdn_snapshot.rms_scale.cpu_reference." + std::to_string(tokens),
                          [tokens] { run_gdn_snapshot_cpu_reference_case(tokens, true); });
    }
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("ssm_conv_prefill_recurrent." + type_name(type) + ".plain",
                          [type] { run_ssm_conv_prefill_recurrent_case(type, false, false); });
        suite.device_case("ssm_conv_prefill_recurrent." + type_name(type) + ".gathered",
                          [type] { run_ssm_conv_prefill_recurrent_case(type, true, false); });
        suite.device_case("ssm_conv_prefill_recurrent." + type_name(type) + ".gathered_clear_state",
                          [type] { run_ssm_conv_prefill_recurrent_case(type, true, true); });
    }
    suite.host_case("ssm_conv_decode.in_place_state.schedule", [] { run_ssm_conv_decode_in_place_state_schedule_checks(); });
    suite.device_case("ssm_conv_decode.in_place_state", [] { run_ssm_conv_decode_in_place_state_case(); });
    suite.device_case("view_mul_f32.cpu_reference", [] { run_view_mul_f32_cpu_reference_case(); });
    for (const int64_t token_count : { 2, 23 }) {
        suite.device_case("strided_cont.tokens" + std::to_string(token_count),
                          [token_count] { run_strided_cont_cpu_reference_case(token_count); });
    }
    for (const ggml_glu_op op :
         { GGML_GLU_OP_REGLU, GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK }) {
        suite.device_case(std::string("glu_split_f32.") + glu_op_name(op),
                          [op] { run_glu_split_f32_cpu_reference_case(op); });
        suite.device_case(std::string("glu_packed_f32.") + glu_op_name(op) + ".normal",
                          [op] { run_glu_packed_f32_cpu_reference_case(op, false); });
    }
    suite.device_case("glu_packed_f32.swiglu.gated",
                      [] { run_glu_packed_f32_cpu_reference_case(GGML_GLU_OP_SWIGLU, true); });
    suite.device_case("glu_packed_f32.swiglu.outputs8192.tokens2",
                      [] { run_glu_packed_f32_cpu_reference_case(GGML_GLU_OP_SWIGLU, false, 8192, 2); });
    suite.device_case("glu_packed_f32.swiglu.outputs8192.tokens14",
                      [] { run_glu_packed_f32_cpu_reference_case(GGML_GLU_OP_SWIGLU, false, 8192, 14); });
    suite.device_case("gather_add_f32.cpu_reference", [] { run_gather_add_f32_cpu_reference_case(); });
    suite.device_case("scale_add_f32.cpu_reference.packed", [] { run_scale_add_f32_cpu_reference_case(false); });
    suite.device_case("scale_add_f32.cpu_reference.strided", [] { run_scale_add_f32_cpu_reference_case(true); });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_F16,
                                  GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        suite.device_case("get_rows_f32." + type_name(type), [type] { run_get_rows_f32_cpu_reference_case(type); });
    }
    // A scheduling question that compares no values: a host case, so it also runs where no device is visible
    // (`support.rmsnorm` above plans the same way). Measured both directions -- with `ROCR_VISIBLE_DEVICES` hiding the
    // device it still schedules and passes, and as a device case the suite dropped it and returned 77, i.e. a
    // device-free run never executed the control at all.
    suite.host_case("get_rows_f32.root_readback_survives", [] { run_get_rows_root_readback_survives_case(); });
    suite.device_case("get_rows_f32.q1_0.rows2048", [] { run_get_rows_f32_cpu_reference_case(GGML_TYPE_Q1_0, 2048); });
    suite.device_case("get_rows_f32.q5_1.rows640", [] { run_get_rows_f32_cpu_reference_case(GGML_TYPE_Q5_1, 640); });
    suite.device_case("get_rows_q8_1.zero_weight", [] { run_get_rows_q8_1_zero_weight_case(); });
    suite.device_case("get_rows_scale_f32.cpu_reference", [] { run_get_rows_scale_f32_cpu_reference_case(); });
    suite.device_case("get_rows_scale_f32.q5_1.cpu_reference",
                      [] { run_get_rows_scale_f32_cpu_reference_case(GGML_TYPE_Q5_1, 640); });
    suite.device_case("get_rows_rmsnorm.zero_row.cpu_reference", [] { run_get_rows_rmsnorm_zero_row_case(); });
    // engine#3340: the fused route's value, in the shapes MiniCPM4-8B's last layer takes and around them
    for (const int64_t tokens : { 1, 6 }) {
        for (const bool computed : { false, true }) {
            for (const bool residual : { false, true }) {
                suite.device_case(std::string("get_rows_scale_f32.fused.tokens") + std::to_string(tokens) +
                                      (computed ? ".computed_table" : ".input_table") +
                                      (residual ? ".residual_add" : ""),
                                  [=] { run_get_rows_scale_fused_case(4096, 26, tokens, computed, residual); });
            }
        }
    }
}

static void register_dense_matmul_cases(Suite & suite) {
    // Distinct gate/up weights cover cached metadata, multiple K blocks, and tile tails.
    for (const ggml_type gate : { GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS }) {
        for (const ggml_type up : { GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS }) {
            for (const int64_t input_size : { 256, 768 }) {
                suite.device_case("dense_matmul.metadata_pair." + type_name(gate) + "." + type_name(up) + ".k" + std::to_string(input_size), [gate, up, input_size] {
                    run_dense_matmul_swiglu_cpu_reference_case(gate, up, kSwigluWmma, 33, 65, GGML_GLU_OP_SWIGLU,
                                                               input_size, false, false, kAddonDense);
                });
            }
        }
    }

    // Multiple blocks and output tails check the prepared state lifetime and row guards.
    for (const ggml_type type : { GGML_TYPE_Q5_K, GGML_TYPE_IQ4_XS }) {
        for (const int64_t input_size : { 256, 768 }) {
            suite.device_case("dense_metadata_reuse." + type_name(type) + ".input" + std::to_string(input_size), [type, input_size] {
                run_dense_matmul_postops_cpu_reference_case(type, "loom_libs:ggml_mul_mat_bias_add_f32_f32_wmma", 33,
                                                            65, true, true, false, input_size, kAddonDense);
            });
        }
    }

    // K=384 exercises a partial 256-weight tile; N=65 exercises an unpaired output row.
    for (const int64_t input_size : { 256, 384, 768 }) {
        suite.device_case("dense_matmul.q1_0.vector_tail.k" + std::to_string(input_size), [input_size] {
            // engine#2774: the kquant decode (engine#444) takes whole 256-weight K blocks; K=384 runs the generic one.
            run_dense_matmul_cpu_reference_case(
                GGML_TYPE_Q1_0,
                input_size % 256 == 0 ? "loom_libs:ggml_kquant_mul_mat_decode_f32" :
                                        "loom_libs:ggml_mul_mat_f32_f32_decode_wave64",
                1, 65, input_size);
        });
    }

    for (const ggml_type type : { GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M }) {
        const char * type_suffix   = type == GGML_TYPE_IQ1_S ? "iq1_s" : "iq1_m";
        // engine#2774: the per-format IQ1 kernels have no registration; the kquant family serves both formats.
        const char * vector_kernel = "loom_libs:ggml_kquant_mul_mat_decode_f32";
        const char * tiled_kernel  = "loom_libs:ggml_kquant_mul_mat_decode_tokens_f32";
        suite.device_case(std::string("dense_matmul.") + type_suffix + ".vector.tokens1.outputs128", [=] {
            run_dense_matmul_cpu_reference_case(type, vector_kernel, 1, 128, 2048);
        });
        suite.device_case(std::string("dense_matmul.") + type_suffix + ".tiled.tokens64.outputs128", [=] {
            run_dense_matmul_cpu_reference_case(type, tiled_kernel, 64, 128, 2048);
        });
    }
    for (const int64_t tokens : { 1, 3, 5 }) {
        for (const int64_t outputs : { 1, 4, 47, 48, 63 }) {
            suite.device_case(
                "dense_matmul.q4_k.tokens" + std::to_string(tokens) + ".outputs" + std::to_string(outputs),
                [tokens, outputs] {
                    run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, tokens == 1 ? kKquantDecode : kKquantTokens,
                                                        tokens, outputs, kQwenHiddenSize, false, false,
                                                        GGML_TYPE_COUNT, false, kAddonDense);
                });
        }
    }
    for (const ggml_type type :
         { GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_F32 }) {
        suite.device_case("dense_matmul." + type_name(type) + ".tokens3.outputs47", [type] {
            const bool kquant = type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_Q8_0;
            run_dense_matmul_cpu_reference_case(type, kquant ? kKquantTokens : kF32Wmma, 3, 47, kQwenHiddenSize,
                                                false, false, GGML_TYPE_COUNT, false, kAddonDense);
        });
    }
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        suite.device_case("dense_matmul." + type_name(type) + ".tiled.tokens33.outputs65.input512", [type] {
            run_dense_matmul_cpu_reference_case(type, kF32Wmma, 33, 65, 512, false, false, GGML_TYPE_COUNT, false,
                                                kAddonDense);
        });
    }
    suite.device_case("dense_matmul_unary.f32.tokens3.outputs47", [] {
        run_dense_matmul_unary_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_f32_f32_wmma", 3, 47);
    });
    suite.device_case("get_rows_f32.f32.rows262144.tokens4.outputs1",
                      [] { run_get_rows_f32_cpu_reference_case(GGML_TYPE_F32, 262144, 4, 1); });
    suite.device_case("dense_matmul.q4_k.skinny.tokens2.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, kKquantTokens, 2, 128, kQwenHiddenSize, false, false,
                                            GGML_TYPE_COUNT, false, kAddonDense);
    });
    suite.device_case("dense_matmul.q4_k.vector.tokens1.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, "loom_libs:ggml_kquant_mul_mat_decode_f32", 1, 128);
    });
    for (const ggml_type type : { GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS }) {
        suite.device_case("dense_matmul." + type_name(type) + ".codebook.vector.tokens1.outputs128", [type] {
            run_dense_matmul_cpu_reference_case(type, "loom_libs:ggml_kquant_mul_mat_decode_f32", 1, 128, 2048);
        });
        suite.device_case("dense_matmul." + type_name(type) + ".codebook.tiled.tokens64.outputs128", [type] {
            run_dense_matmul_cpu_reference_case(type, "loom_libs:ggml_kquant_mul_mat_decode_tokens_f32", 64, 128, 2048);
        });
    }
    suite.device_case("dense_matmul.iq3_xxs.codebook.vector.tokens1.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ3_XXS, "loom_libs:ggml_kquant_mul_mat_decode_f32", 1, 128,
                                            2048);
    });
    suite.device_case("dense_matmul.iq3_xxs.codebook.tiled.tokens64.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ3_XXS, "loom_libs:ggml_kquant_mul_mat_decode_tokens_f32", 64,
                                            128, 2048);
    });
    for (const ggml_type type : { GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_S }) {
        // engine#2774: the codebook formats run the kquant family (engine#444), not a per-format kernel.
        const char * vector_kernel = "loom_libs:ggml_kquant_mul_mat_decode_f32";
        const char * tiled_kernel  = "loom_libs:ggml_kquant_mul_mat_decode_tokens_f32";
        suite.device_case("dense_matmul." + type_name(type) + ".codebook_control.vector.tokens1.outputs128",
                          [type, vector_kernel] {
                              run_dense_matmul_cpu_reference_case(type, vector_kernel, 1, 128, 2048);
                          });
        suite.device_case("dense_matmul." + type_name(type) + ".codebook_control.tiled.tokens64.outputs128",
                          [type, tiled_kernel] {
                              run_dense_matmul_cpu_reference_case(type, tiled_kernel, 64, 128, 2048);
                          });
    }
    suite.device_case("dense_matmul.iq4_xs.vector.tokens1.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_XS, "loom_libs:ggml_kquant_mul_mat_decode_f32", 1, 128);
    });
    suite.device_case("dense_matmul.iq4_xs.tiled.tokens64.outputs128", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_XS, kF32Wmma, 64, 128, kQwenHiddenSize, false, false,
                                            GGML_TYPE_COUNT, false, kAddonDense);
    });
    suite.device_case("dense_matmul.iq4_xs.prefill.tokens256.outputs128", [] {
        // engine#3120: the add-on's prefill matcher serves this shape with the f32->f16 cast and its own iq4_xs
        // matmul (hrx_dense_prefill: HRX_ID_hrx_dp_f32_to_f16 + HRX_ID_hrx_dp_mm_iq4_xs_m64_w4_f2).
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_XS,
                                            "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256", 256, 128,
                                            kQwenHiddenSize, true, false, GGML_TYPE_COUNT, false,
                                            "hrx_dense_prefill");
    });
    // Exercise the production K dimension and a partial output tile.
    suite.device_case("dense_matmul.iq4_xs.prefill.tokens512.outputs64", [] {
        run_dense_matmul_cpu_reference_case(
            GGML_TYPE_IQ4_XS, "loom_libs:ggml_mul_mat_q5_k_iq4_xs_q8_1_x4_wmma_token256", 512, 64, 3072, true, false,
            GGML_TYPE_COUNT, false, "hrx_dense_prefill");
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (const ggml_type cache_type : { GGML_TYPE_F16, GGML_TYPE_F32 }) {
            suite.device_case(
                "attention_v_matmul." + type_name(type) + ".cache_" + type_name(cache_type), [type, cache_type] {
                    run_dense_matmul_cpu_reference_case(type,
                                                        "loom_libs:llm_attention_v_matmul_set_rows_decode_f32_f32", 1,
                                                        1024, 2048, false, false, cache_type);
                });
        }
    }
    suite.device_case("attention_v_matmul.q6_k.prefill_f16.repeated_indices",
                      [] { run_prefill_value_cache_repeated_indices_case(); });
    for (const ggml_type type :
         { GGML_TYPE_Q1_0, GGML_TYPE_Q4_0, GGML_TYPE_Q4_1, GGML_TYPE_Q5_0, GGML_TYPE_Q5_1, GGML_TYPE_IQ2_S,
           GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_NL, GGML_TYPE_F16, GGML_TYPE_BF16 }) {
        // engine#2774: Q1_0, Q8_0 and IQ2_S run the kquant family; Q6_K quantizes its input and runs the generic WMMA
        // kernel even for one token; the rest run the generic f32 kernels.
        const bool    kquant        = type == GGML_TYPE_Q1_0 || type == GGML_TYPE_Q8_0 || type == GGML_TYPE_IQ2_S;
        const char *  vector_kernel = kquant ? kKquantDecode : type == GGML_TYPE_Q6_K ? kF32Wmma : kF32Decode;
        const int64_t outputs       = type == GGML_TYPE_IQ2_S ? 640 : (type == GGML_TYPE_IQ4_NL ? 1024 : 128);
        const int64_t input         = type == GGML_TYPE_IQ4_NL ? 640 : kQwenHiddenSize;
        const bool    tiled_route   = type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ4_NL;
        const char *  route         = tiled_route ? "tiled" : "skinny";
        const char *  kernel        = kquant ? kKquantTokens : kF32Wmma;
        suite.device_case(
            "dense_matmul." + type_name(type) + "." + route + ".tokens2.outputs" + std::to_string(outputs),
            [type, outputs, input, kernel] {
                run_dense_matmul_cpu_reference_case(type, kernel, 2, outputs, input, false, false, GGML_TYPE_COUNT,
                                                    false, kAddonDense);
            });
        suite.device_case("dense_matmul." + type_name(type) + ".vector.tokens1.outputs" + std::to_string(outputs),
                          [type, vector_kernel, outputs, input] {
                              run_dense_matmul_cpu_reference_case(type, vector_kernel, 1, outputs, input, false, false,
                                                                  GGML_TYPE_COUNT, false, kAddonDense);
                          });
    }
    suite.device_case("dense_matmul.iq4_nl.tiled.tokens64.outputs1024", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_IQ4_NL, kF32Wmma, 64, 1024, 640, false, false,
                                            GGML_TYPE_COUNT, false, kAddonDense);
    });
    suite.device_case("dense_matmul.q5_0.tiled.tokens2.outputs256.input640", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q5_0, "loom_libs:ggml_mul_mat_f32_f32_wmma", 2, 256, 640);
    });
    suite.device_case("dense_matmul.q5_0.tiled.tokens2.outputs128.input544", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q5_0, "loom_libs:ggml_mul_mat_f32_f32_wmma", 2, 128, 544);
    });
    suite.device_case("dense_matmul.q5_0.vector.tokens1.outputs256.input640", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q5_0, "loom_libs:ggml_mul_mat_f32_f32_decode_wave64", 1, 256,
                                            640);
    });
    suite.device_case("dense_matmul.q8_1.zero_weight.skinny", [] {
        run_dense_matmul_zero_weight_case(GGML_TYPE_Q8_1, "loom_libs:ggml_mul_mat_f32_f32_wmma");
    });
    suite.device_case("dense_matmul.q8_1.zero_weight.vector", [] {
        run_dense_matmul_zero_weight_case(GGML_TYPE_Q8_1, "loom_libs:ggml_mul_mat_f32_f32_decode_wave64", 1);
    });
    suite.device_case("dense_matmul.f32.skinny.tokens2.outputs256", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_f32_f32_wmma", 2, 256);
    });
    suite.device_case("dense_matmul.f32.vector.tokens1.outputs256", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_f32_f32_decode_wave64", 1, 256);
    });
    suite.device_case("dense_matmul_unary.f32.tokens2.outputs128", [] {
        run_dense_matmul_unary_cpu_reference_case(GGML_TYPE_F32, "loom_libs:ggml_mul_mat_f32_f32_wmma", 2, 128);
    });
    suite.device_case("dense_matmul_swiglu.q4_k.f16.swiglu.tokens2.outputs128", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_F16,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128);
    });
    suite.device_case("dense_matmul_swiglu.q4_k.f16.geglu.tokens2.outputs128", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_F16,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128,
                                                   GGML_GLU_OP_GEGLU);
    });
    suite.device_case("dense_matmul_swiglu.iq4_nl.iq4_nl.geglu.tokens2.outputs2048.input640", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_wmma", 2, 2048,
                                                   GGML_GLU_OP_GEGLU, 640);
    });
    suite.device_case("dense_matmul_swiglu.iq4_nl.iq4_nl.geglu.tokens64.outputs128.input640", [] {
        run_dense_matmul_swiglu_cpu_reference_case(
            GGML_TYPE_IQ4_NL, GGML_TYPE_IQ4_NL, kSwigluWmma, 64, 128, GGML_GLU_OP_GEGLU, 640, false, false,
            kAddonDense);
    });
    for (const ggml_glu_op op : { GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK }) {
        suite.device_case(std::string("dense_matmul_swiglu.q4_k.f16.") + glu_op_name(op) + ".tokens2.outputs128", [op] {
            run_dense_matmul_swiglu_cpu_reference_case(
                GGML_TYPE_Q4_K, GGML_TYPE_F16, "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128, op);
        });
    }
    suite.device_case("dense_matmul_packed_glu.q4_k.tokens2.outputs128", [] {
        run_dense_matmul_packed_glu_cpu_reference_case(
            GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_f32_f32_wmma", 2, 128);
    });
    suite.device_case("dense_matmul_packed_glu.q4_k.swiglu.tokens2.outputs128.gated", [] {
        run_dense_matmul_packed_glu_cpu_reference_case(GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_f32_f32_wmma", 2,
                                                       128, GGML_GLU_OP_SWIGLU, true);
    });
    suite.device_case("dense_matmul_binary.q4_k.f16.tokens2.outputs128", [] {
        run_dense_matmul_binary_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_F16,
                                                   "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2, 128);
    });
    suite.device_case("vector_f32_into_kquant.cpu_reference", [] { run_vector_f32_into_kquant_cpu_reference_case(); });
    for (const ggml_glu_op op :
         { GGML_GLU_OP_SWIGLU, GGML_GLU_OP_GEGLU, GGML_GLU_OP_REGLU, GGML_GLU_OP_GEGLU_ERF, GGML_GLU_OP_GEGLU_QUICK }) {
        for (const int64_t outputs : { 128, 4096 }) {
            suite.device_case(std::string("dense_matmul_swiglu.q4_k.q4_k.lowtoken.") + glu_op_name(op) +
                                  ".tokens4.outputs" + std::to_string(outputs),
                              [op, outputs] {
                                  // engine#3120: q4_k/q4_k swiglu at 4 tokens is the add-on's kquant_tokens_q8
                                  // (HRX_ID_kqt_swiglu_q4k_q4k) in an add-on build.
                                  run_dense_matmul_swiglu_cpu_reference_case(
                                      GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                      "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot", 4, outputs, op,
                                      kQwenHiddenSize, false, true, "kquant_tokens_q8");
                              });
        }
        for (const int64_t tokens : { 256, 512 }) {
            if (tokens == 512) {
                suite.device_case(
                    std::string("dense_matmul_swiglu.q4_k.q4_k.prefill.") + glu_op_name(op) + ".tokens512.outputs4096",
                    [op] {
                        run_dense_matmul_swiglu_cpu_reference_case(
                            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                            "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 512, 4096, op,
                            kQwenHiddenSize, false, true);
                    });
            } else {
                for (const int64_t outputs : { 128, 4096 }) {
                    suite.device_case(std::string("dense_matmul_swiglu.q4_k.q4_k.prefill.") + glu_op_name(op) +
                                          ".tokens256.outputs" + std::to_string(outputs),
                                      [op, outputs] {
                                          run_dense_matmul_swiglu_cpu_reference_case(
                                              GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                              "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 256,
                                              outputs, op, kQwenHiddenSize, false, true);
                                      });
                }
            }
        }
    }
    for (const int64_t tokens : { 1, 2, 3, 5 }) {
        suite.device_case(
            "dense_matmul_swiglu.q4_k.q4_k.lowtoken.tokens" + std::to_string(tokens) + ".outputs4160", [tokens] {
                // engine#3120: 2..5 tokens is the add-on's kquant_tokens_q8 (HRX_ID_kqt_swiglu_q4k_q4k); at 1 token
                // the Loom kquant swiglu family (engine#444) serves it, which test-hrx-ops.cpp accepts and this file
                // never did.
                run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                           "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot",
                                                           tokens, 4160, GGML_GLU_OP_SWIGLU, kQwenHiddenSize, false,
                                                           true, "kquant_tokens_q8",
                                                           "loom_libs:ggml_kquant_swiglu_decode_f32");
            });
    }
    for (const int64_t tokens : { 1, 2, 5 }) {
        const std::string name =
            "dense_matmul_swiglu.q4_k.q4_k.swiglu.tokens" + std::to_string(tokens) + ".outputs16384.input4096";
        auto run = [tokens] {
            // engine#3120: 1 token here is dense_decode_kquant (HRX_ID_dense_q4k_swiglu_q8_decode), the rest
            // kquant_tokens_q8 -- both add-on families, so the row accepts the add-on route.
            run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                       "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot", tokens,
                                                       16384, GGML_GLU_OP_SWIGLU, 4096, false, true,
                                                       "kquant_tokens_q8/dense_decode_kquant");
        };
        if (tokens == 1) {
            // engine#3120's dense_decode_kquant route exists only in the add-on; engine#3488 labels the no-add-on arm.
            addon_kernel_case(suite, name,
                              "engine#3488: no-add-on build has no dense_decode_kquant / lowtoken_dot body", run);
        } else {
            suite.device_case(name, run);
        }
    }
    suite.device_case("dense_matmul_swiglu.q4_k.q4_k.reglu.tokens3.outputs16384.input4352", [] {
        run_dense_matmul_swiglu_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                   "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot", 3,
                                                   16384, GGML_GLU_OP_REGLU, 4352, false, true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.lowtoken.tokens4.outputs128", [] {
        run_dense_matmul_binary_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_Q4_K,
                                                   "loom_libs:ggml_mul_mat_swiglu_q4_q8_1_x4_lowtoken_dot", 4, 128,
                                                   true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.prefill.tokens256.outputs128", [] {
        run_dense_matmul_binary_cpu_reference_case(
            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 256,
            128, true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.prefill.tokens256.outputs4096", [] {
        run_dense_matmul_binary_cpu_reference_case(
            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 256,
            4096, true);
    });
    suite.device_case("dense_matmul_binary.q4_k.q4_k.prefill.tokens1024.outputs2048", [] {
        run_dense_matmul_binary_cpu_reference_case(
            GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_q4_k_f16_wmma_prefill_wave32", 1024,
            2048, true);
    });
    suite.device_case("dense_matmul_postops.f16.bias.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_bias_f32_f32_wmma",
                                                    33, 256, true, false, false);
    });
    suite.device_case("dense_matmul_postops.f16.residual.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_add_f32_f32_wmma",
                                                    33, 256, false, true, false);
    });
    suite.device_case("dense_matmul_postops.f16.bias_residual.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_bias_add_f32_f32_wmma",
                                                    33, 256, true, true, false);
    });
    suite.device_case("dense_matmul_postops.f16.residual.alias.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_add_f32_f32_wmma",
                                                    33, 256, false, true, true);
    });
    suite.device_case("dense_matmul_postops.f16.bias_residual.alias.tokens33.outputs256", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_F16,
                                                    "loom_libs:ggml_mul_mat_bias_add_f32_f32_wmma",
                                                    33, 256, true, true, true);
    });
    for (const ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        const int64_t input_size = type == GGML_TYPE_Q4_K ? 20480 : 8192;
        suite.device_case(
            "dense_matmul." + type_name(type) + ".skinny.tokens5.outputs4096.input" + std::to_string(input_size),
            [type, input_size] {
                run_dense_matmul_cpu_reference_case(type, type == GGML_TYPE_Q4_K ? kKquantTokens : kF32Wmma, 5, 4096,
                                                    input_size, false, false, GGML_TYPE_COUNT, false, kAddonDense);
            });
        suite.device_case("dense_matmul_postops." + type_name(type) + ".add.tokens5.outputs4160", [type, input_size] {
            run_dense_matmul_postops_cpu_reference_case(type, kKquantTokens, 5, 4160, false, true, false,
                                                        input_size + 256, kAddonDense);
        });
        suite.device_case("dense_matmul_postops." + type_name(type) + ".add.alias.tokens5.outputs4224",
                          [type, input_size] {
                run_dense_matmul_postops_cpu_reference_case(type, kKquantTokens, 5, 4224, false, true, true,
                                                            input_size + 256, kAddonDense);
            });
    }
    suite.device_case("dense_matmul.q4_k.skinny.tokens5.outputs4096.input8192", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, kKquantTokens, 5, 4096, 8192, false, false,
                                            GGML_TYPE_COUNT, false, kAddonDense);
    });
    for (const int64_t input_size : { 6144, 6400, 6656 }) {
        suite.device_case(
            "dense_matmul.q4_k.skinny.tokens5.outputs5120.input" + std::to_string(input_size), [input_size] {
                run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, kKquantTokens, 5, 5120, input_size, false, false,
                                                    GGML_TYPE_COUNT, false, kAddonDense);
                          });
        suite.device_case("dense_matmul_postops.q4_k.add.alias.tokens5.outputs5120.input" + std::to_string(input_size),
                          [input_size] {
                run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q4_K, kKquantTokens, 5, 5120, false, true, true,
                                                            input_size, kAddonDense);
            });
    }
    suite.device_case("dense_matmul.q4_k.skinny.tokens4.outputs4096.input4096", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, kKquantTokens, 4, 4096, 4096, false, false,
                                            GGML_TYPE_COUNT, false, kAddonDense);
    });
    suite.device_case("dense_matmul_postops.q4_k.add.tokens4.outputs4160.input6400", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q4_K, kKquantTokens, 4, 4160, false, true, false, 6400,
                                                    kAddonDense);
    });
    suite.device_case("dense_matmul_postops.q4_k.add.alias.tokens4.outputs4224.input6656", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q4_K, kKquantTokens, 4, 4224, false, true, true, 6656,
                                                    kAddonDense);
    });
    suite.device_case("endpoint_rmsnorm_q6k_q8.cpu_reference",
                      [] { run_endpoint_rmsnorm_q6k_q8_cpu_reference_case(); });
    suite.device_case("dense_matmul.q6_k.skinny.tokens5.outputs4096.input16384", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, kF32Wmma, 5, 4096, 16384, false, false, GGML_TYPE_COUNT,
                                            false, kAddonDense);
    });
    suite.device_case("dense_matmul_postops.q6_k.add.tokens5.outputs4160.input16640", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q6_K, kKquantTokens, 5, 4160, false, true, false, 16640,
                                                    kAddonDense);
    });
    suite.device_case("dense_matmul_postops.q6_k.add.alias.tokens5.outputs4224.input16640", [] {
        run_dense_matmul_postops_cpu_reference_case(GGML_TYPE_Q6_K, kKquantTokens, 5, 4224, false, true, true, 16640,
                                                    kAddonDense);
    });
    for (const int64_t tokens : { 1, 3, 5 }) {
        suite.device_case(
            "dense_matmul.q4_k.contiguous.tokens" + std::to_string(tokens) + ".outputs256.input5120", [tokens] {
                run_dense_matmul_cpu_reference_case(GGML_TYPE_Q4_K, kF32Wmma, tokens, 256, 5120, true, false,
                                                    GGML_TYPE_COUNT, false, kAddonDense);
            });
        suite.device_case(
            "dense_matmul.q6_k.contiguous.tokens" + std::to_string(tokens) + ".outputs256.input5120", [tokens] {
                run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, kF32Wmma, tokens, 256, 5120, true, true);
            });
    }
    suite.device_case("dense_matmul.q6_k.vector_q6.tokens1.outputs256.input5120", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, kF32Wmma, 1, 256, 5120, true);
    });
    suite.device_case("dense_matmul.q6_k.vector_q6.tokens1.outputs320.input512", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, kF32Wmma, 1, 320, 512, true);
    });
}

static void register_rmsnorm_and_scheduling_cases(Suite & suite) {
    suite.host_case("support.lfm_head_rope.availability", [] { run_lfm_head_rope_availability_checks(); });
    suite.host_case("gemma_post_proj.matcher_negatives", [] { run_gemma_post_proj_matcher_negatives(); });
    for (const int64_t token_count : { 1, 3, 64 }) {
        suite.device_case("gemma_post_proj.tokens" + std::to_string(token_count),
                          [token_count] { run_gemma_post_proj_cpu_reference_case(token_count); });
    }
    suite.device_case("gemma_post_proj.normalized_add.tokens3",
                      [] { run_gemma_post_proj_cpu_reference_case(3, true); });
    suite.device_case("rmsnorm.default", [] { run_rmsnorm_cpu_reference_case(); });
    suite.device_case("rmsnorm.hidden3840.tokens18", [] { run_rmsnorm_cpu_reference_case(3840, 18, 1.0e-6f); });
    for (const int64_t token_count : { 2, 23 }) {
        suite.device_case("strided_rmsnorm.tokens" + std::to_string(token_count),
                          [token_count] { run_strided_rmsnorm_cpu_reference_case(token_count); });
    }
    suite.device_case("strided_rmsnorm_binary.minicpm_pp512_witness",
                      [] { run_strided_rmsnorm_binary_cpu_reference_case(); });
    suite.device_case("rmsnorm_binary_add.cpu_reference", [] { run_rmsnorm_binary_add_cpu_reference_case(); });
    suite.device_case("rmsnorm_gate.silu.hidden128.tokens1.stride7",
                      [] { run_rmsnorm_gate_cpu_reference_case(128, 1, 7, GGML_UNARY_OP_SILU); });
    suite.device_case("rmsnorm_gate.gelu.hidden256.tokens3.stride3",
                      [] { run_rmsnorm_gate_cpu_reference_case(256, 3, 3, GGML_UNARY_OP_GELU); });
    suite.device_case("rmsnorm_gate.relu.hidden512.tokens3.stride5",
                      [] { run_rmsnorm_gate_cpu_reference_case(512, 3, 5, GGML_UNARY_OP_RELU); });
    suite.device_case("rmsnorm_gate.gelu_erf.hidden1024.tokens1.stride4",
                      [] { run_rmsnorm_gate_cpu_reference_case(1024, 1, 4, GGML_UNARY_OP_GELU_ERF); });
    suite.device_case("rmsnorm_gate.silu.hidden128.tokens48.stride512",
                      [] { run_rmsnorm_gate_cpu_reference_case(128, 48, 512, GGML_UNARY_OP_SILU); });
    suite.device_case("rmsnorm_mul.hidden3840.tokens18", [] { run_rmsnorm_mul_cpu_reference_case(3840, 18, 1.0e-6f); });
    for (const int64_t hidden_size : { 1024, 2048, 2560, 3072, 4096, 5120 }) {
        suite.device_case("rmsnorm_mul.lowtoken.random.hidden" + std::to_string(hidden_size) + ".tokens1",
                          [hidden_size] { run_rmsnorm_mul_cpu_reference_case(hidden_size, 1, 1.0e-6f); });
        suite.device_case("rmsnorm_mul.lowtoken.adversarial.hidden" + std::to_string(hidden_size) + ".tokens1",
                          [hidden_size] { run_rmsnorm_mul_cpu_reference_case(hidden_size, 1, 1.0e-5f, true); });
    }
    for (const int64_t hidden_size : { 2048, 5120 }) {
        for (const int64_t token_count : { 2, 4 }) {
            suite.device_case("rmsnorm_mul.lowtoken.random.hidden" + std::to_string(hidden_size) + ".tokens" +
                                  std::to_string(token_count),
                              [hidden_size, token_count] {
                                  run_rmsnorm_mul_cpu_reference_case(hidden_size, token_count, 1.0e-6f);
                              });
        }
    }
    suite.device_case("gemma_scaled_rmsnorm.cpu_reference", [] { run_gemma_scaled_rmsnorm_cpu_reference_case(); });
    suite.device_case("gemma_scaled_rmsnorm_mul.cpu_reference",
                      [] { run_gemma_scaled_rmsnorm_mul_cpu_reference_case(); });
    suite.device_case("scheduled.scale_rmsnorm", [] { run_scheduled_hrx_scale_rmsnorm_case(); });
    suite.device_case("scheduled.rmsnorm_scale", [] { run_scheduled_hrx_rmsnorm_scale_case(); });
    suite.device_case("scheduled.rmsnorm_view_scale", [] { run_scheduled_hrx_rmsnorm_view_scale_case(); });
    suite.device_case("external_view_input_rmsnorm", [] { run_external_view_input_rmsnorm_case(); });
    suite.device_case("split_local_view_alias_import", [] { run_split_local_view_alias_import_case(); });
    suite.device_case("rope_set_rows.cpu_reference", [] { run_rope_set_rows_cpu_reference_case(); });
    for (const int64_t head_count : { 8, 32 }) {
        for (const int64_t token_count : { 1, 64 }) {
            suite.device_case(
                "lfm_head_rope.query.heads" + std::to_string(head_count) + ".tokens" + std::to_string(token_count),
                [head_count, token_count] { run_lfm_head_rope_cpu_reference_case(head_count, token_count, false); });
        }
    }
    suite.device_case("lfm_head_rope.query.heads7.tokens3", [] { run_lfm_head_rope_cpu_reference_case(7, 3, false); });
    for (const int64_t token_count : { 1, 64 }) {
        suite.device_case("lfm_head_rope.cache.heads8.tokens" + std::to_string(token_count),
                          [token_count] { run_lfm_head_rope_cpu_reference_case(8, token_count, true); });
    }
    suite.host_case("attention_postprocess.cpu_unit_factors", [] { run_rope_unit_factors_cpu_reference_case(); });
    suite.device_case("attention_postprocess.cpu_reference", [] {
        const auto explicit_unit = run_attention_postprocess_cpu_reference_case();
        const auto implicit = run_attention_postprocess_cpu_reference_case(false, true);
        require_close(explicit_unit.first, implicit.first, 1.0e-4f, 1.0e-4f);
        require_close(explicit_unit.second, implicit.second, 1.0e-3f, 1.0e-3f);
    });
    // engine#3120: the add-on replaces the fused postprocess with two gemv_wide_decode objects
    // (HRX_ID_gemv_wide_q4k_r2w8u2) plus the Loom v_matmul.
    suite.device_case("attention_postprocess.decode_factors", [] {
        run_attention_postprocess_cpu_reference_case(true, false, "gemv_wide_decode");
    });
    suite.device_case("attention_postprocess.metadata_reuse",
                      [] { run_attention_postprocess_metadata_reuse_case(); });
    suite.device_case("routed_moe.q4_k.next_rmsnorm", [] { run_routed_moe_cpu_reference_case(GGML_TYPE_Q4_K, true); });
    suite.host_case("routed_moe.codebook_admission", [] { run_routed_codebook_admission_checks(); });
    suite.device_case("routed_pair.iq3_xxs.iq3_xxs.skinny.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 1);
    });
    suite.device_case("routed_pair.iq3_xxs.iq3_xxs.tiled.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_XXS, 6);
    });
    suite.device_case("routed_pair.iq3_xxs.q4_k.skinny.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_IQ3_XXS, GGML_TYPE_Q4_K, 1);
    });
    suite.device_case("routed_pair.q4_k.iq3_xxs.tiled.cpu_reference", [] {
        run_routed_pair_cpu_reference_case(GGML_TYPE_Q4_K, GGML_TYPE_IQ3_XXS, 6);
    });
    suite.device_case("flash_attention.asymmetric", [] { run_asymmetric_flash_attention_cpu_reference_case(); });
    suite.device_case("routed_moe.q6_k", [] { run_routed_moe_cpu_reference_case(GGML_TYPE_Q6_K, false); });
    suite.device_case("decode_attention_qkv.scheduling", [] { run_decode_attention_qkv_scheduling_case(); });
    suite.device_case("decode_routed_moe.q4_k", [] { run_decode_routed_moe_scheduling_case(GGML_TYPE_Q4_K); });
    suite.device_case("decode_routed_moe.q6_k", [] { run_decode_routed_moe_scheduling_case(GGML_TYPE_Q6_K); });
    // engine#3384: the gate/up input is a reshape alias of the rmsnorm-mul output, and the publish still happens.
    suite.device_case("decode_routed_moe.q6_k.alias_gate_input",
                      [] { run_decode_routed_moe_scheduling_case(GGML_TYPE_Q6_K, true); });
    suite.device_case("rmsnorm_mul.hidden256.tokens1", [] { run_rmsnorm_mul_case(256, 1); });
    suite.device_case("rmsnorm_mul.hidden256.tokens4", [] { run_rmsnorm_mul_case(256, 4); });
    suite.device_case("rmsnorm_mul.hidden2048.tokens1", [] { run_rmsnorm_mul_case(2048, 1); });
    suite.device_case("router_projection.tokens4", [] { run_router_projection_case(4); });
    suite.device_case("imported_native_weight", [] { run_imported_native_weight_case(); });
    suite.device_case("mutable_host_input_after_writeback.cpu",
                      [] { run_mutable_host_input_after_writeback_case(false); });
    suite.device_case("mutable_host_input_after_writeback.hrx",
                      [] { run_mutable_host_input_after_writeback_case(true); });
    // engine#3389: the plan-level half of the four packed / mixed-layout rows below, so a graph that stops asking for
    // a packed copy fails on any machine, not only on one with an HRX device.
    suite.host_case("host_weight.packed_decode.q6_k", [] { run_host_weight_packed_decode_layout_case(); });
    suite.host_case("host_weight.mixed_layout_declined.q4_k",
                    [] { run_host_weight_mixed_layout_declined_case(GGML_TYPE_Q4_K); });
    suite.host_case("host_weight.mixed_layout_declined.q6_k",
                    [] { run_host_weight_mixed_layout_declined_case(GGML_TYPE_Q6_K); });
    suite.device_case("weight_persistence_sequence", [] { run_weight_persistence_sequence_case(); });
    suite.device_case("failed_submission_weight_lifetime", [] { run_failed_submission_weight_lifetime_case(); });
    suite.device_case("failed_submission_weight_lifetime.uncached", [] { run_failed_submission_weight_lifetime_case(true); });
    suite.device_case("imported_packed_weight.q4_k", [] { run_imported_packed_weight_case(GGML_TYPE_Q4_K); });
    suite.device_case("imported_packed_weight.q6_k", [] { run_imported_packed_weight_case(GGML_TYPE_Q6_K); });
    suite.device_case("mixed_weight_layout_program.q4_k",
                      [] { run_mixed_weight_layout_program_case(GGML_TYPE_Q4_K); });
    suite.device_case("mixed_weight_layout_program.q6_k",
                      [] { run_mixed_weight_layout_program_case(GGML_TYPE_Q6_K); });
    // Standard GGUF weights are immutable: native host copies can be retained across token inputs.
    const char * kNativeWeightLayout =
        "engine#3488: no-add-on build retains no native-weight layout (binding.layout == decode_layout)";
    addon_kernel_case(suite, "cpu_host_native_weight.q4_k", kNativeWeightLayout, [] {
        run_imported_packed_weight_case(GGML_TYPE_Q4_K, PackedWeightSourceKind::CpuHost);
    });
    suite.device_case("cpu_host_native_weight.q6_k", [] {
        run_imported_packed_weight_case(GGML_TYPE_Q6_K, PackedWeightSourceKind::CpuHost);
    });
    addon_kernel_case(suite, "hrx_host_native_weight.q4_k", kNativeWeightLayout, [] {
        run_imported_packed_weight_case(GGML_TYPE_Q4_K, PackedWeightSourceKind::HrxHost);
    });
    addon_kernel_case(suite, "coherent_subregion_native_weight.q4_k",
                      "engine#3488: no-add-on build rematerialises the packed weight every token", [] {
        run_imported_packed_weight_case(GGML_TYPE_Q4_K, PackedWeightSourceKind::CoherentSubregion);
    });
    suite.device_case("q6_decode_source_eligibility.q6_k", [] { run_q6_decode_source_eligibility_case(); });
    suite.device_case("uploaded_native_q6_vector", [] {
        run_dense_matmul_cpu_reference_case(GGML_TYPE_Q6_K, kF32Wmma, 1, 128, 2048, false, false, GGML_TYPE_COUNT,
                                            true);
    });
    addon_kernel_case(suite, "uploaded_native_gated_q4",
                      "engine#3488: no-add-on build has no ggml_mul_mat_swiglu_f32_f32_lowtoken_dot body", [] {
                          // engine#3120: served by the add-on's fused q4_k/q4_k swiglu (kquant_tokens_q8), as the
                          // lowtoken rows are.
                          run_dense_matmul_swiglu_cpu_reference_case(
                              GGML_TYPE_Q4_K, GGML_TYPE_Q4_K, "loom_libs:ggml_mul_mat_swiglu_f32_f32_lowtoken_dot", 2,
                              128, GGML_GLU_OP_SWIGLU, 2048, true, false, "kquant_tokens_q8");
                      });
    suite.device_case("mixed_symmetric_source_eligibility", [] { run_mixed_symmetric_source_eligibility_case(); });
    for (int64_t tokens : { 1, 2, 8 }) {
        for (int64_t stride : { 8, 128 }) {
            suite.device_case("scalar_3d_get_rows.tokens" + std::to_string(tokens) + ".stride" +
                                  std::to_string(stride),
                              [=] { run_scalar_3d_get_rows_case(tokens, stride, ScalarGetRowsScenario::Expanded); });
        }
    }
    for (int64_t stride : { 8, 128 }) {
        suite.device_case("scalar_3d_get_rows.invalid_ids.stride" + std::to_string(stride),
                          [=] { run_scalar_3d_get_rows_case(2, stride, ScalarGetRowsScenario::ExpandedInvalidIds); });
    }
    for (int64_t tokens : { 1, 2, 8, 128 }) {
        for (int64_t stride : { 8, 128 }) {
            suite.device_case("standalone_repeat_get_rows_scalar_3d.tokens" + std::to_string(tokens) + ".stride" +
                                  std::to_string(stride),
                              [=] { run_scalar_3d_get_rows_case(tokens, stride, ScalarGetRowsScenario::Repeated); });
        }
    }
    suite.device_case("standalone_repeat_get_rows_scalar_3d.invalid_ids", [] {
        run_scalar_3d_get_rows_case(2, 128, ScalarGetRowsScenario::RepeatedInvalidIds);
    });
    suite.device_case("standalone_repeat_get_rows_scalar_3d.exposed_repeat", [] {
        run_scalar_3d_get_rows_case(2, 128, ScalarGetRowsScenario::RepeatedExposed);
    });
    for (ggml_type weight_type : { GGML_TYPE_Q5_1, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q6_K }) {
        for (int64_t token_count : { 2, 8 }) {
            suite.device_case("mul_mat_id_expert_scale." + std::string(ggml_type_name(weight_type)) + ".tokens" +
                                  std::to_string(token_count),
                              [=] { run_mul_mat_id_expert_scale_case(weight_type, token_count, 8); });
        }
    }
    suite.device_case("mul_mat_id_expert_scale.invalid_ids.compact", [] {
        run_mul_mat_id_expert_scale_case(GGML_TYPE_Q5_1, 2, 8, true);
    });
    suite.device_case("mul_mat_id_expert_scale.exposed_matmul", [] {
        run_mul_mat_id_expert_scale_case(GGML_TYPE_Q5_1, 2, 8, false, true);
    });
    for (int64_t tokens : { 1, 2, 4, 8 }) {
        suite.device_case("router_top8.tokens" + std::to_string(tokens), [=] { run_router_top8_case(tokens); });
    }
    // tokens=33 is the smallest batch in which one expert owns more than 32 rows, which is the first shape whose
    // partition table carries a partition index above zero. Until engine#2861 that was decoded with the wrong
    // descriptor layout and gathered past the expert weight tensor, so the 512-token case below was the only one that
    // reached it; a suite that can only see a defect at 512 tokens is a suite that runs it in a sweep and resets the
    // GPU. Keep the small shape: it fails faster and it fails on its own.
    for (int64_t experts : { 128, 256, 512 }) {
        for (int64_t tokens : { 1, 2, 33, 512 }) {
            suite.device_case("router_common_matmul.experts" + std::to_string(experts) + ".tokens" + std::to_string(tokens),
                              [=] { run_router_common_matmul_case(experts, tokens); });
        }
    }
    // engine#3380: the decode-split publish is consumer-driven now, so this graph (FA alone, no q8 consumer) plans
    // no alternate. Host-tier like the other plan-only rows of this issue.
    suite.host_case("qwen_flash_attention", [] { run_qwen_flash_attention_case(); });
}

static void register_flash_attention_cases(Suite & suite) {
    suite.device_case("common_flash_attention.prefill.head128.query256.kv256.exact", [] {
        // engine#3120: in an add-on build this prefill shape is fa_prompt_f16 (HRX_ID_fa_prompt_f16_d128); the decode
        // rows below keep naming their kernel exactly, which is why the arm is passed here and not by kernel name.
        run_common_flash_attention_cpu_reference_case(128, 256, 256, 1.0f / std::sqrt(128.0f),
                                                      "loom_libs:ggml_flash_attention_f32_f16_wmma", -1,
                                                      "fa_prompt_f16");
    });
    for (int64_t head_size = 64; head_size <= 512; head_size += 64) {
        suite.device_case("common_flash_attention.decode.head" + std::to_string(head_size) + ".query2.kv65",
                          [head_size] {
                              run_common_flash_attention_cpu_reference_case(
                                  head_size, 2, 65, 1.0f / std::sqrt(static_cast<float>(head_size)),
                                  "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8");
                          });
        suite.device_case(
            "common_flash_attention.prefill.head" + std::to_string(head_size) + ".query16.kv64", [head_size] {
                run_common_flash_attention_cpu_reference_case(head_size, 16, 64,
                                                              1.0f / std::sqrt(static_cast<float>(head_size)),
                                                              "loom_libs:ggml_flash_attention_f32_f16_wmma");
            });
        suite.device_case(
            "common_flash_attention.prefill.head" + std::to_string(head_size) + ".query17.kv65", [head_size] {
                run_common_flash_attention_cpu_reference_case(head_size, 17, 65,
                                                              1.0f / std::sqrt(static_cast<float>(head_size)),
                                                              "loom_libs:ggml_flash_attention_f32_f16_wmma");
            });
    }
    suite.device_case("common_flash_attention.decode.head96.query2.kv4.capacity320", [] {
        run_common_flash_attention_cpu_reference_case(
            96, 2, 4, 1.0f / std::sqrt(96.0f), "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8", 320);
    });
    suite.device_case("common_flash_attention.decode.head320.query2.kv64.capacity64", [] {
        run_common_flash_attention_cpu_reference_case(
            320, 2, 64, 1.0f / std::sqrt(320.0f), "loom_libs:ggml_flash_attention_decode_split_f32_f16_wmma_next_q8",
            64);
    });
    suite.device_case("qwen_decode_split_flash_attention.query1.kv512",
                      [] { run_qwen_decode_split_flash_attention_scheduling_case(1, 512); });
    suite.device_case("qwen_decode_split_flash_attention.query4.kv513",
                      [] { run_qwen_decode_split_flash_attention_scheduling_case(4, 513); });
    suite.device_case("qwen_decode_split_flash_attention.query1.kv512.masked",
                      [] { run_qwen_decode_split_flash_attention_scheduling_case(1, 512, true); });
    // Host-tier: like the attention-output rows above, these two build a graph and read the plan back; they never open
    // a device. engine#3380's ordered-reshape regression made them fail only on a GPU box, so no host run saw it.
    suite.host_case("qwen_decode_split_flash_attention.query1.kv512.masked.head96.value64", [] {
        run_qwen_decode_split_flash_attention_scheduling_case(1, 512, true, 96, 64, 1.0f / std::sqrt(96.0f));
    });
    suite.host_case("qwen_decode_split_flash_attention.query4.kv513.masked.head96.value64", [] {
        run_qwen_decode_split_flash_attention_scheduling_case(4, 513, true, 96, 64, 1.0f / std::sqrt(96.0f));
    });
    // Host-tier: the case builds a graph and reads the plan back, it never opens a device. As a device case it was
    // skipped everywhere except a GPU box, so nothing checked this route on a host (engine#3380).
    suite.host_case("decode_split_next_q8.head_size",
                    [] { run_decode_split_next_q8_head_size_checks(); });   // engine#3580
    suite.host_case("qwen_decode_attention_output_next_q8.no_selectors",
                    [] { run_qwen_decode_attention_output_next_q8_scheduling_case(false); });
    suite.host_case("qwen_decode_attention_output_next_q8.selectors",
                    [] { run_qwen_decode_attention_output_next_q8_scheduling_case(true); });
}

static void register_hrx_ops_cases(Suite & suite) {
    register_basic_ops_cases(suite);
    register_dense_matmul_cases(suite);
    register_rmsnorm_and_scheduling_cases(suite);
    register_flash_attention_cases(suite);
}

int main(int argc, char ** argv) {
    Suite suite(test_runner::Config::with_prefix("HRX test", "hrx", "GGML_HRX_TEST"));
    register_hrx_ops_cases(suite);

    test_runner::Options options;
    if (!suite.parse_options(argc, argv, options)) {
        suite.print_usage(argc > 0 ? argv[0] : "hrx-ops-test");
        return 2;
    }
    if (options.help) {
        return suite.run(options, false);
    }

    const bool run_vector_cap_experiment = std::getenv("GGML_HRX_RUN_VECTOR_CAP_EXPERIMENT") != nullptr;
    const bool run_vector_publish_test   = std::getenv("GGML_HRX_RUN_VECTOR_PUBLISH_TEST") != nullptr;
    const bool run_vector_postops_test   = std::getenv("GGML_HRX_RUN_VECTOR_POSTOPS_TEST") != nullptr;

    const bool has_device = ggml_backend_hrx_get_device_count() != 0;
    if (!options.runner_control && run_vector_cap_experiment) {
        run_vector_output_capacity_experiment();
        return 0;
    }
    if (!options.runner_control && run_vector_publish_test) {
        run_vector_f32_into_kquant_cpu_reference_case();
        return 0;
    }
    if (!options.runner_control && run_vector_postops_test) {
        run_vector_postops_cpu_reference_case();
        return 0;
    }

    return suite.run(options, has_device);
}
