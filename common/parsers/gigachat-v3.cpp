#include "parsers.h"

namespace {

struct gigachat_v3_dialect final : common_chat_dialect {
    const char * name() const override { return "GigaChatV3"; }

    common_chat_session init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_session gigachat_v3_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {

    common_chat_session session;

    auto prompt = common_chat_template_direct_apply_impl(tmpl, inputs);
    auto gen_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    session.set_supports_thinking(false);
    session.set_preserved_tokens({
        "<|message_sep|>\n\n",
        "<|role_sep|>\n",
    });

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;
        gen_prompt = "assistant<|role_sep|>\n" + msg.render_content();
        prompt.append(gen_prompt);
    }

    auto has_tools         = inputs.tools.is_array() && !inputs.tools.empty();
    auto include_grammar   = has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE;
    const auto *tool_call_start_prefix = "<|message_sep|>\n\nfunction call<|role_sep|>\n";

    session.set_prompt(std::move(prompt));
    session.set_generation_prompt(std::move(gen_prompt));

    auto arena = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto ret = p.eps();
        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            // Build a choice of all available tools
            auto tool_choice = p.choice();
            for (size_t i = 0; i < inputs.tools.size(); i++) {
                const auto & tool = inputs.tools[i];
                const auto & function = tool.at("function");
                std::string name = function.at("name");
                const auto  schema = common_chat_tool_parameters(function);

                auto tool_name = p.json_member("name", "\"" + p.tool_name(p.literal(name)) + "\"");
                auto tool_args = p.json_member("arguments", p.tool_args(p.schema(p.json(), "tool-" + std::to_string(i) + "-schema", schema)));

                auto tool_open = p.tool_open(p.literal("{") << tool_name);

                tool_choice |= p.rule("tool-" + std::to_string(i), tool_open << "," << tool_args << "}");
            }

            // Define the tool call structure
            auto min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;
            auto max_calls = 1; // parallel toolcalls are not supported
            auto tool_call = p.rule("tool-call", p.literal(tool_call_start_prefix) + tool_choice);
            auto tool_calls = p.trigger_rule("tool-call-root", p.repeat(tool_call, /* min = */ min_calls, /* max = */ max_calls));

            ret = p.content(p.until("<|message_sep|>\n\n")) << tool_calls;
        } else {
            // Content only parser
            include_grammar = false;
            ret = p.content(p.rest());
        }

        return p.literal("assistant<|role_sep|>\n") + ret;
    });

    if (include_grammar) {
        session.set_grammar_lazy(has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO);

        session.set_grammar(build_grammar([&](const common_grammar_builder & builder) {
            arena.build_grammar(builder, session.grammar_lazy());
        }));

        session.set_grammar_triggers({
            {COMMON_GRAMMAR_TRIGGER_TYPE_WORD, tool_call_start_prefix}
        });
    }
    session.set_parser(std::make_unique<common_chat_peg_parser>(std::move(arena)));

    return session;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_gigachat_v3(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    if (src.find("<|role_sep|>") != std::string::npos &&
        src.find("<|message_sep|>") != std::string::npos &&
        src.find("<|function_call|>") == std::string::npos) {
        return std::make_unique<gigachat_v3_dialect>();
    }
    return nullptr;
}
