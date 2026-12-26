#pragma once

#include "chat.h"
#include "chat-auto-parser.h"
#include "chat-auto-parser-helpers.h"
#include "chat-peg-parser.h"
#include "common.h"
#include "ggml.h"
#include "json-schema-to-grammar.h"
#include "json.h"

#include <functional>
#include <optional>
#include <set>
#include <string>
#include <vector>

using json = common_json;

// iterate over the function tools of an OpenAI-style tools array, passing each tool with its index in the array
void foreach_function(const json & tools, const common_chat_tool_choice & tool_choice, const std::function<void(size_t, const json &)> & fn);

// iterate over the parameters of a function tool, passing each parameter with its index and the document that owns it
void foreach_parameter(const json & function, const std::function<void(size_t, const common_chat_schema_property &, const common_chat_schema_document_ptr &)> & fn);

// render a template; the override arguments let a parser feed in messages, tools or context it has rewritten
common_chat_prompt common_chat_template_direct_apply_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override = std::nullopt,
    const std::optional<json> & tools_override = std::nullopt,
    const std::optional<json> & additional_context = std::nullopt);

// the suffix a template appends when add_generation_prompt is set
std::string common_chat_template_generation_prompt_impl(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs,
    const std::optional<json> & messages_override = std::nullopt,
    const std::optional<json> & tools_override = std::nullopt,
    const std::optional<json> & additional_context = std::nullopt);

bool is_lfm2_template(const std::string & src);

std::unique_ptr<common_chat_dialect> common_chat_dialect_apertus_1_5(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_cohere2moe(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_deepseek_v3_2(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_functionary_v3_2(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_gemma4(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_gigachat_v3(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_gpt_oss(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_harmony_xml(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_inkling(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_k2_horizon(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_kimi_k2(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_kimi_k3(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_ling3(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_lfm2(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_llm_jp_harmony(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_minicpm5(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_minimax_m3(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_ministral_3(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_muse(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_olala(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_qwen3_coder(const common_chat_template & tmpl);

std::unique_ptr<common_chat_dialect> common_chat_dialect_translate_gemma(const common_chat_template & tmpl);
