#include "parsers.h"

namespace {

struct gpt_oss_dialect final : common_chat_dialect {
    const char * name() const override { return "GPT-OSS"; }

    void adjust_caps(chat_template_caps & caps) const override {
        jinja::caps_set_reasoning_effort_levels(caps, { "low", "medium", "high" });
    }

    common_chat_params init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_params gpt_oss_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_params data;

    // Copy reasoning to the "thinking" field as expected by the gpt-oss template
    auto adjusted_messages = json::array();
    for (auto msg : inputs.messages) {
        if (msg.contains("reasoning_content") && msg.at("reasoning_content").is_string()) {
            msg["thinking"] = msg.at("reasoning_content");
            if (msg.contains("tool_calls") && msg.at("tool_calls").is_array() && !msg.at("tool_calls").empty()) {
                msg.erase("content");
            }
        }
        adjusted_messages.push_back(msg);
    }

    auto prompt = common_chat_template_direct_apply_impl(tmpl, inputs, /* messages_override= */ adjusted_messages);

    // Check if we need to replace the return token with end token during
    // inference and without generation prompt. For more details see:
    // https://github.com/ggml-org/llama.cpp/issues/15417
    if (inputs.is_inference && !inputs.add_generation_prompt) {
        static constexpr std::string_view return_token = "<|return|>";
        static constexpr std::string_view end_token    = "<|end|>";
        prompt.replace_last(std::string(return_token), std::string(end_token));
    }

    data.prompt            = std::move(prompt);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs, /* messages_override= */ adjusted_messages);
    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|start|>assistant" },
        { COMMON_CHAT_ROLE_USER,      "<|start|>user"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|start|>developer" },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|start|>system"    },
        { COMMON_CHAT_ROLE_TOOL,      "<|start|>functions" },
    };

    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    data.thinking_start_tag = "<|channel|>analysis<|message|>";
    data.thinking_end_tags  = {"<|end|>"};

    // These special tokens are required to parse properly
    data.preserved_tokens = {
        "<|channel|>", "<|constrain|>", "<|message|>", "<|start|>", "<|end|>",
    };

    // Adjust prompt for continuation
    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = "<|start|>assistant<|channel|>analysis<|message|>" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "<|end|><|start|>assistant<|channel|>final<|message|>" + msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        auto start_assistant = p.token("<|start|>") + p.literal("assistant");
        auto start           = p.rule("start", start_assistant);
        auto end             = p.rule("end", p.token("<|end|>"));
        auto content         = p.rule("message-content", p.until(p.token("<|end|>")));
        // gpt-oss-120b sometimes writes "comment" instead of "commentary"
        auto commentary      = p.literal("commentary") | p.literal("comment");
        auto channel         = p.token("<|channel|>") + (commentary | p.literal("analysis"));
        auto constrain_type  = p.chars("[A-Za-z0-9_-]", 1, -1);
        auto constraint      = p.optional(p.chars("[ ]", 1, -1) + p.optional(p.token("<|constrain|>")) + constrain_type);

        // Occasionally, gpt-oss-20b will prefix channels with this commentary
        auto stray_commentary = p.optional(p.token("<|channel|>") + p.literal("commentary") + p.optional(p.literal(" to=assistant")));
        auto start_analysis = stray_commentary + p.token("<|channel|>") + p.literal("analysis") + p.token("<|message|>");

        if (extract_reasoning) {
            p.rule("analysis", start_analysis + p.reasoning(content) + end);
        } else {
            p.rule("analysis", p.content(start_analysis + content + end));
        }

        auto analysis = p.ref("analysis");
        auto preamble = p.rule("preamble", p.token("<|channel|>") + commentary + p.token("<|message|>") + p.content(content) + end);
        auto final_msg = p.rule("final", stray_commentary + p.token("<|channel|>") + p.literal("final") + constraint + p.token("<|message|>") + p.content(content));

        // Consume any unsolicited tool calls, e.g. builtin functions
        auto unsolicited = p.rule("unsolicited", p.atomic(p.optional(channel) + p.literal(" to=") + content + end));

        auto any = p.rule("any", preamble | analysis);

        if (has_response_format) {
            auto response_format = p.rule("response-format",
                p.token("<|channel|>") + p.literal("final") + constraint + p.token("<|message|>") +
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)));

            return p.zero_or_more(start + analysis) + start + response_format;
        }

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto in_role    = p.choice();
            auto in_channel = p.choice();

            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");
                const auto   params   = common_chat_tool_parameters(function);

                auto func_name  = p.tool_name(p.literal(name));
                auto args       = p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", params));

                // recipient in role header
                //   <|start|>assistant to=functions.NAME<|channel|>(commentary|analysis)[constraint]<|message|>ARGS
                in_role |= p.rule("tool-" + std::to_string(tool_index) + "-in-role",
                    p.atomic(func_name + channel + constraint + p.token("<|message|>")) + args);

                // recipient in channel header
                //   <|start|>assistant<|channel|>(commentary|analysis) to=functions.NAME[constraint]<|message|>ARGS
                in_channel |= p.rule("tool-" + std::to_string(tool_index) + "-in-channel",
                    p.atomic(func_name + constraint + p.token("<|message|>")) + args);
            });

            // The recipient prefix is the trigger, so the grammar constrains the name that follows it
            auto to_functions = p.tool_open(p.literal(" to=functions."));
            auto tool_call = p.choice({
                p.trigger_rule("tool-call-in-role", start_assistant + to_functions, in_role),
                p.trigger_rule("tool-call-in-channel", start_assistant + channel + to_functions, in_channel),
                // gpt-oss-120b sometimes omits the functions namespace. Not a trigger: " to=" alone would also constrain " to=assistant"
                p.rule("tool-call-in-channel-bare", start_assistant + channel + p.tool_open(p.literal(" to=")) + in_channel)
            });

            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                return p.zero_or_more(start + any) + tool_call;
            }

            return p.zero_or_more(start + any) + (tool_call | (start + final_msg));
        }

        return p.zero_or_more(start + any) + start + (final_msg | unsolicited);
    });

    if (include_grammar) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO);
        });
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_gpt_oss(const common_chat_template & tmpl) {
    // GPT-OSS - has unique channel-based structure that needs dedicated handler
    if (tmpl.source().find("<|channel|>") != std::string::npos) {
        return std::make_unique<gpt_oss_dialect>();
    }
    return nullptr;
}
