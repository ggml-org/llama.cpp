#include "parsers.h"

// An assistant turn is a sequence of channels, each "<|channel_start|>{name}<|content|>{text}<|channel_end|>":
//   analysis (reasoning), final (answer), then tools when the model calls some:
//   <toolcalls><call id="{id}"><name>{name}</name><arguments>{json}</arguments></call>...</toolcalls>
// The generation prompt opens the analysis channel, and closes it right away when reasoning is disabled.
namespace {

struct olala_dialect final : common_chat_dialect {
    const char * name() const override { return "Olala"; }

    void adjust_caps(chat_template_caps & caps) const override {
        jinja::caps_set_reasoning_effort_levels(caps, { "none", "low", "medium", "high" });
    }

    common_chat_session init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_session olala_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_session session;

    common_chat_prompt prompt = common_chat_template_direct_apply_impl(tmpl, inputs);
    std::string gen_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    session.set_supports_thinking(true);

    session.set_thinking_start_tag("<|channel_start|>analysis<|content|>");
    session.set_thinking_end_tags({ "<|channel_end|>" });

    session.set_preserved_tokens({
        "<|im_start|>", "<|im_end|>", "<|channel_start|>", "<|channel_end|>", "<|content|>",
    });

    session.set_message_delimiters({
        { COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant" },
        { COMMON_CHAT_ROLE_USER,      "<|im_start|>user"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>system"    },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>developer" },
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool"      },
    });

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        gen_prompt = "<|im_start|>assistant<|channel_start|>analysis<|content|>" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            gen_prompt += "<|channel_end|><|channel_start|>final<|content|>" + msg.render_content();
        }

        prompt.append(gen_prompt);
    }

    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    session.set_prompt(std::move(prompt));
    session.set_generation_prompt(std::move(gen_prompt));

    auto arena = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        auto channel_start = p.token("<|channel_start|>");
        auto channel_end   = p.token("<|channel_end|>");
        auto open_content  = p.token("<|content|>");

        auto start = p.token("<|im_start|>") + p.literal("assistant");
        auto text  = p.until(p.token("<|channel_end|>"));
        auto open  = [&](const char * name) { return channel_start + p.literal(name) + open_content; };

        if (has_response_format) {
            // The answer must be bare JSON, so the analysis channel is consumed even when it is not extracted
            auto reasoning = extract_reasoning ? p.reasoning(text) : text;
            auto response  = p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema));
            return start + open("analysis") + reasoning + channel_end + p.rule("response-format", open("final") + response + channel_end);
        }

        // Without extraction the analysis channel stays in the content with its markers
        auto analysis  = p.rule("analysis", extract_reasoning ? open("analysis") + p.reasoning(text) + channel_end :
                                                                p.content(open("analysis") + text + channel_end));
        auto final_msg = p.rule("final", open("final") + p.content(text) + channel_end);

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");
                const auto        schema   = common_chat_tool_parameters(function);

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(
                    p.tool_open(p.literal("<call id=\"") + p.tool_id(p.until("\"")) + p.literal("\">") + p.space() +
                                p.literal("<name>") + p.tool_name(p.literal(name)) + p.literal("</name>") + p.space() +
                                p.literal("<arguments>")) +
                    p.tool_args(p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-schema", schema)) +
                    p.tool_close(p.literal("</arguments>") + p.space() + p.literal("</call>"))));
            });

            // The tools channel opener is the trigger, tool markup written in the answer stays content
            auto min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;
            auto max_calls = inputs.parallel_tool_calls ? -1 : 1;
            auto tools     = p.trigger_rule("tools", open("tools"),
                p.space() + p.literal("<toolcalls>") + p.space() + p.repeat(tool_choice + p.space(), min_calls, max_calls) +
                p.literal("</toolcalls>") + p.space() + channel_end);

            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                return start + analysis + p.optional(final_msg) + tools;
            }
            return start + analysis + (tools | (final_msg + p.optional(tools)));
        }

        return start + analysis + final_msg;
    });

    if (include_grammar) {
        // The grammar scans for the trigger itself, so the sampler runs it from the first token
        session.set_grammar_lazy(false);
        session.set_grammar(build_grammar([&](const common_grammar_builder & builder) {
            arena.build_grammar(builder, !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO);
        }));
    }

    session.set_parser(std::make_unique<common_chat_peg_parser>(std::move(arena)));

    return session;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_olala(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // Olala: <|channel_start|>{analysis,final,tools}<|content|>...<|channel_end|>, XML tool calls with JSON arguments
    if (src.find("<|channel_start|>") != std::string::npos && src.find("<toolcalls>") != std::string::npos) {
        return std::make_unique<olala_dialect>();
    }
    return nullptr;
}
