#include "parsers.h"

namespace {

struct muse_dialect final : common_chat_dialect {
    bool is_freeform_reasoning;

    explicit muse_dialect(bool is_freeform_reasoning)
        : is_freeform_reasoning(is_freeform_reasoning) {}

    const char * name() const override { return "Muse"; }

    void adjust_caps(chat_template_caps & caps) const override {
        // Muse Glimmer interpolates reasoning_strength verbatim without validating it;
        // Muse Spark and Muse Glimmer 1.5 define reasoning_effort_map, which caps_get infers directly.
        if (is_freeform_reasoning) {
            jinja::caps_set_reasoning_effort_levels(caps, { "low", "medium", "high", "xhigh" });
        }
    }

    common_chat_params init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

// Muse Glimmer and Muse Spark parser.
// The assistant turn is a list of messages:
//   <|start|>assistant to=self<|message|>REASONING<|eom|>
//   <|start|>assistant to=commentary<|message|>CONTENT<|eom|>
//   <|start|>assistant to=NAME<|message|><atem:function_calls>...</atem:function_calls><|eom|>
//   <|start|>assistant to=user<|message|>CONTENT<|eom|>
common_chat_params muse_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_params data;

    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();

    // Muse Glimmer 1.5 states the schema in the system message
    std::optional<json> additional_context;
    if (has_response_format) {
        additional_context = json{
            { "response_format", {
                { "type", "json_schema" },
                { "json_schema", { { "schema", inputs.json_schema } } },
            } },
        };
    }

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs, std::nullopt, std::nullopt, additional_context);
    data.generation_prompt = "<|start|>assistant";
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;
    data.supports_thinking = true;

    data.thinking_start_tag = "<|start|>assistant to=self<|message|>";
    data.thinking_end_tags  = {"<|eom|>"};

    data.preserved_tokens = {
        "<|start|>", "<|message|>", "<|eom|>",
        // ATEM tool-call markup emitted on " to=<tool>" turns.
        "<atem:function_calls>", "<atem:invoke", "<atem:parameter", "</atem:parameter>",
        "</atem:invoke>", "</atem:function_calls>",
    };

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|start|>assistant" },
        { COMMON_CHAT_ROLE_USER,      "<|start|>user"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|start|>system"    },
        { COMMON_CHAT_ROLE_TOOL,      "<|start|>tool"      },
    };

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = "<|start|>assistant to=self<|message|>" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += "<|eom|><|start|>assistant to=user<|message|>" + msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    auto extract_reasoning = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    auto has_tools       = inputs.tools.is_array() && !inputs.tools.empty();
    // Constrained grammar whenever tools are offered or a response format is requested.
    auto include_grammar = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        auto start_token = p.token("<|start|>");
        auto message     = p.token("<|message|>");
        auto eom         = p.token("<|eom|>");
        auto start       = p.rule("start", start_token + p.literal("assistant"));

        if (!extract_reasoning && !include_grammar) {
            return start + p.content(p.rest());
        }

        if (extract_reasoning) {
            p.rule("analysis", p.literal(" to=self") + message + p.reasoning(p.until(eom)) + eom);
        } else {
            p.rule("analysis", p.literal(" to=self") + message + p.content(p.until(eom)) + eom);
        }
        auto analysis = p.ref("analysis");

        auto preamble = p.rule("preamble", p.literal(" to=commentary") + message + p.content(p.until(eom)) + eom);

        auto aside = p.rule("aside", analysis | preamble);

        // Tool-turn to a recipient that is none of the reserved channels (self/commentary/user) or the declared tools: degrade to content instead of failing the whole parse. The model emits bare " to=<name><|message|>args" turns when the prompt offers tools as plain text (no tools array), and a peg miss there would 500 the whole request. The recipient name is structural; only the payload is content. Negate evaluates right after " to=" is consumed, so the alternatives below deliberately exclude that prefix.
        auto reserved_recipient = p.choice();
        reserved_recipient |= p.literal("self") + message;
        reserved_recipient |= p.literal("commentary") + message;
        reserved_recipient |= p.literal("user") + message;
        // Declared names are reserved only when their ATEM rules are actually in the grammar (tool_choice != none): under an active grammar the model cannot emit the bare form, so treating it as content would shadow nothing. Without tool rules (no tools array, or tool_choice none) every recipient is fair game.
        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            foreach_function(inputs.tools, [&](size_t, const json & tool) {
                reserved_recipient |= p.literal(std::string(tool.at("function").at("name"))) + message;
            });
        }
        auto unknown_tool_turn = p.rule("unknown-tool-turn",
            start + p.literal(" to=") + p.negate(reserved_recipient) + p.until(message) + message
                + p.content(p.until(eom)) + p.optional(eom));

        auto recipient  = p.optional(p.literal(" to=user"));
        auto final_msg  = p.rule("final", recipient + message + p.content(p.until(eom)));

        if (has_response_format) {
            auto response_json   = p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema));
            auto response_format = p.rule("response-format",
                recipient + message +
                ((p.literal("```json") + p.space() + response_json + p.space() + p.literal("```")) | response_json));

            return p.zero_or_more(start + analysis) + start + response_format;
        }

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto arg_close    = p.tool_arg_close(p.literal("</atem:parameter>"));
            auto string_value = p.rule("xml-arg-string", p.through(p.tool_arg_string_value(p.until("</atem:parameter>")), arg_close));

            auto tool_choice = p.choice();
            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto &      function = tool.at("function");
                const std::string name     = function.at("name");

                std::vector<common_peg_parser> arg_rules;
                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & prop, const common_chat_schema_document_ptr & doc) {
                    auto types = prop.schema->value_types();

                    auto value_parser = p.eps();
                    if (types.is_only(common_chat_schema::TYPE_STRING)) {
                        value_parser = string_value;
                    } else if (types.has(common_chat_schema::TYPE_STRING)) {
                        // The string alternative accepts any text, so only the parser needs the JSON alternatives.
                        auto json_value = p.choice();
                        if (types.has(common_chat_schema::TYPE_OBJECT)) {
                            json_value |= p.json_object();
                        }
                        if (types.has(common_chat_schema::TYPE_ARRAY)) {
                            json_value |= p.json_array();
                        }
                        if (types.has(common_chat_schema::TYPE_NUMBER) || types.has(common_chat_schema::TYPE_INTEGER)) {
                            json_value |= p.json_number();
                        }
                        if (types.has(common_chat_schema::TYPE_BOOLEAN)) {
                            json_value |= p.json_bool();
                        }
                        if (types.has(common_chat_schema::TYPE_NULL)) {
                            json_value |= p.json_null();
                        }
                        value_parser = p.gbnf(p.atomic(p.tool_arg_json_value(json_value) + arg_close) | string_value, "xml-arg-string");
                    } else {
                        value_parser = p.tool_arg_json_value(
                                p.schema(p.json(), "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index) + "-schema", doc, *prop.schema))
                            + arg_close;
                    }

                    arg_rules.push_back(p.tool_arg(
                        p.tool_arg_open(p.literal("<atem:parameter name=\"") + p.tool_arg_name(p.literal(prop.name)) + p.literal("\">")) +
                        value_parser));
                });

                auto args = p.eps();
                if (!arg_rules.empty()) {
                    args = p.zero_or_more(p.choice(arg_rules) + p.space());
                }

                auto open = p.tool_open(start_token + p.literal("assistant to=") + p.tool_name(p.literal(name)) + message);
                auto body = p.rule("tool-" + std::to_string(tool_index),
                    p.literal("<atem:function_calls>") + p.space() + p.literal("<atem:invoke name=\"" + name + "\">") + p.space()
                    << p.tool_args(args)
                    << p.tool_close(p.literal("</atem:invoke>") + p.space() + p.literal("</atem:function_calls>")));

                tool_choice |= open + body;
            });

            auto more       = inputs.parallel_tool_calls ? p.zero_or_more(eom + tool_choice) : p.eps();
            auto tool_calls = p.rule("tool-calls", tool_choice + more);

            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                // Limit to a single analysis channel before a tool call.
                return p.optional(start + analysis) + tool_calls;
            }

            auto trailing_calls = p.optional(eom + tool_calls);
            return p.zero_or_more(start + (aside | unknown_tool_turn))
                + (tool_calls | unknown_tool_turn | (start + final_msg + trailing_calls));
        }

        return p.zero_or_more(start + (aside | unknown_tool_turn))
            + (unknown_tool_turn | (start + final_msg));
    });

    if (include_grammar) {
        // Every message starts with a recipient header, so the grammar is not lazy.
        // The model cannot generate a recipient that is not self, commentary, user, or a tool.
        data.grammar_lazy = false;
        data.grammar      = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder);
        });
    }

    return data;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_muse(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // Muse Glimmer and Muse Spark format using " to=<recipient>" recipients and <|eom|>/<|eot|> message terminators.
    if (src.find("<atem:function_calls>") != std::string::npos && src.find("<|eom|>") != std::string::npos) {
        const bool is_freeform_reasoning =
            src.find("reasoning_strength") != std::string::npos &&
            src.find("reasoning_effort_map") == std::string::npos;
        return std::make_unique<muse_dialect>(is_freeform_reasoning);
    }
    return nullptr;
}
