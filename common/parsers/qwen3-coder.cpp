#include "parsers.h"

#include <cstdint>
#include <functional>
#include <map>

// Required arguments match once. Optional arguments match at most once.
// Either kind may appear first. Past COMMON_CHAT_MAX_PERMUTE arguments, the
// grammar keeps required arguments together and optional arguments after them.
static common_peg_parser qwen_tool_arguments(
    common_chat_peg_builder &                    p,
    const std::string &                          prefix,
    const std::vector<common_peg_parser> &       required,
    const std::vector<common_peg_parser> &       optional) {
    const size_t nreq = required.size();
    const size_t nopt = optional.size();
    if (nreq + nopt > COMMON_CHAT_MAX_PERMUTE) {
        auto args = p.permute(prefix, required);
        if (!optional.empty()) {
            args = args + p.zero_or_more(p.choice(optional));
        }
        return args;
    }
    if (nreq + nopt == 0) {
        return p.eps();
    }

    std::map<uint32_t, common_peg_parser>                         rules;
    std::function<common_peg_parser(uint32_t, uint32_t)>          state;
    const uint32_t req_all = nreq == 0 ? 0u : (1u << nreq) - 1u;
    const uint32_t opt_all = nopt == 0 ? 0u : (1u << nopt) - 1u;

    state = [&](uint32_t req_left, uint32_t opt_left) -> common_peg_parser {
        // A rule wrapping only eps() renders as an empty GBNF rule, which fails to parse.
        if (req_left == 0 && opt_left == 0) {
            return p.eps();
        }

        const uint32_t key = (req_left << 16) | opt_left;
        auto           cached = rules.find(key);
        if (cached != rules.end()) {
            return cached->second;
        }

        auto alternatives = p.choice();
        for (size_t i = 0; i < nreq; i++) {
            if (req_left & (1u << i)) {
                alternatives |= required[i] + state(req_left & ~(1u << i), opt_left);
            }
        }
        for (size_t j = 0; j < nopt; j++) {
            if (opt_left & (1u << j)) {
                alternatives |= optional[j] + state(req_left, opt_left & ~(1u << j));
            }
        }

        auto body = req_left == 0 ? p.optional(alternatives) : alternatives;
        return rules.emplace(key, p.rule(prefix + "-" + std::to_string(key), body)).first->second;
    };

    return state(req_all, opt_all);
}

common_chat_params common_chat_params_init_qwen3_coder(const common_chat_template &          tmpl,
                                                              const autoparser::generation_params & inputs) {
    common_chat_params data;

    const std::string GEN_PREFIX = "<|im_start|>assistant\n";

    data.prompt            = common_chat_template_direct_apply_impl(tmpl, inputs);
    data.generation_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    data.format            = COMMON_CHAT_FORMAT_PEG_NATIVE;

    auto supports_reasoning = tmpl.source().find("<think>") != std::string::npos;

    data.supports_thinking = supports_reasoning;
    data.preserved_tokens  = {
        "<tool_call>",
        "</tool_call>",
    };

    auto is_qwen3_coder  = !supports_reasoning;

    // Compact reasoning: "<think>" + reasoning + "</think>" + content with no separators (Qwen4), unlike the
    // "<think>\n...\n</think>\n\n" of Qwen3.5. The template shows it when thinking is turned off.
    bool compact_think = false;
    if (supports_reasoning) {
        autoparser::generation_params probe;
        probe.messages              = json::array({ { { "role", "user" }, { "content", "x" } } });
        probe.add_generation_prompt = true;
        probe.enable_thinking       = false;
        try {
            compact_think = string_ends_with(common_chat_template_generation_prompt(tmpl, probe), "<think></think>");
        } catch (const std::exception &) {
            // a template that cannot render without thinking keeps the default layout
        }
    }

    if (supports_reasoning) {
        data.thinking_start_tag = "<think>";
        // Support both </think> and <tool_call> as reasoning end sequences.
        // The newline variant comes first so it is included in the forced message
        // <function= is omitted, as it is a workaround for Qwen3-Coder which is not a thinking model
        data.thinking_end_tags = { "\n</think>", "</think>", "<tool_call>" };
        if (compact_think) {
            data.thinking_end_tags = { "</think>", "<tool_call>" };
        }
        data.preserved_tokens.insert(data.preserved_tokens.end(), { "<think>", "</think>" });
    }

    data.message_delimiters = {
        { COMMON_CHAT_ROLE_ASSISTANT, "<|im_start|>assistant"             },
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>user\n<tool_response>" }, // Qwen3-Coder, Qwen3.5, Nemotron Nano 3
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool_response"         }, // StepFun-3.5-Flash
        { COMMON_CHAT_ROLE_TOOL,      "<|im_start|>tool\n"                }, // Qwen4
        { COMMON_CHAT_ROLE_USER,      "<|im_start|>user"                  },
        { COMMON_CHAT_ROLE_SYSTEM,    "<|im_start|>system"                },
    };

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = inputs.json_schema.is_object() && !inputs.json_schema.empty();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        data.generation_prompt = GEN_PREFIX;
        if (supports_reasoning) {
            data.generation_prompt += (compact_think ? "<think>" : "<think>\n") + msg.reasoning_content;
            if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
                data.generation_prompt += compact_think ? "</think>" : "\n</think>\n\n";
            }
        }
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            data.generation_prompt += msg.render_content();
        }

        data.prompt.append(data.generation_prompt);
    }

    data.parser = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        auto generation_prompt = p.literal(GEN_PREFIX);

        // The template strips the newline before </think>, so leave it out of the reasoning
        auto think_end   = (p.literal("\n") + p.token("</think>")) | p.token("</think>");
        auto think_body  = p.until(think_end | p.token("<tool_call>"));
        auto think_close = think_end | p.peek(p.token("<tool_call>"));

        auto reasoning_extracted = p.optional(p.token("<think>") + p.space() + p.reasoning(think_body) + think_close);
        auto reasoning_skipped   = p.optional(p.token("<think>") + p.space() + think_body + think_close);

        auto reasoning = p.eps();
        if (supports_reasoning && extract_reasoning) {
            reasoning = reasoning_extracted;
        }

        // Response format parser
        if (has_response_format) {
            // The answer must be bare JSON, so the think block is consumed even when it is not extracted
            if (supports_reasoning && !extract_reasoning) {
                reasoning = reasoning_skipped;
            }
            return generation_prompt + (reasoning << p.content(p.schema(p.json(), "response-format", inputs.json_schema)));
        }

        // Tool call parser
        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            auto arg_close  = p.tool_arg_close(p.literal("\n</parameter>\n"));
            // The model may write an empty string with a single "\n"
            auto arg_lead   = p.gbnf(p.peek(p.literal("\n</parameter>\n")) | p.literal("\n") | p.eps(), "");
            auto arg_string = p.rule("xml-arg-string",
                arg_lead + p.through(p.tool_arg_string_value(p.until("\n</parameter>\n")), arg_close));

            auto min_calls = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED ? 1 : 0;

            auto more       = inputs.parallel_tool_calls ? p.zero_or_more(p.ref("tool-call")) : p.eps();
            auto starts     = p.token("<tool_call>");
            auto tool_calls = p.choice();

            auto tool_choice = p.choice();
            common_chat_foreach_tool(inputs.tools, inputs.tool_choice, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                std::vector<common_peg_parser> required_args;
                std::vector<common_peg_parser> optional_args;

                foreach_parameter(function, [&](size_t param_index, const common_chat_schema_property & param, const common_chat_schema_document_ptr & doc) {
                    auto rule_name = "tool-" + std::to_string(tool_index) + "-arg-" + std::to_string(param_index);

                    auto arg_open = p.tool_arg_open("<parameter=" + p.tool_arg_name(p.literal(param.name)) + ">");

                    auto types = param.schema->value_types();

                    auto arg_value = p.eps();
                    if (!types.has(common_chat_schema::TYPE_STRING)) {
                        arg_value = p.literal("\n") + p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, *param.schema)) + arg_close;
                    } else if (types.is_only(common_chat_schema::TYPE_STRING)) {
                        arg_value = arg_string;
                    } else {
                        // The string alternative accepts any text, so the grammar only keeps the raw string
                        // rule. The parser still tries the JSON alternatives first to type the value.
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
                        arg_value = p.gbnf(p.atomic(p.literal("\n") + p.tool_arg_json_value(json_value) + arg_close) | arg_string, "xml-arg-string");
                    }

                    auto arg_rule = p.rule(rule_name, p.tool_arg(arg_open + arg_value));

                    (param.required ? required_args : optional_args).push_back(arg_rule);
                });

                // Accept arguments in any order. Qwen does not keep declaration order,
                // and an optional argument may appear before a required one.
                auto args = qwen_tool_arguments(p, "tool-" + std::to_string(tool_index) + "-args", required_args, optional_args);

                auto opener = p.tool_open("<function=" + p.tool_name(p.literal(name)) + ">");
                auto body   = p.literal("\n") + p.tool_args(args) + p.tool_close(p.literal("</function>\n"));

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(opener + body));

                if (is_qwen3_coder) {
                    // Qwen3-Coder models sometimes omit <tool_call>, so the full <function=name> opener is also a trigger.
                    // Do not trigger on <function alone, it occurs in normal content, e.g. #include <functional>.
                    tool_calls |= p.trigger_rule("tool-calls-" + std::to_string(tool_index), opener, body + p.token("</tool_call>") + p.space() + more);
                    starts     |= opener;
                }
            });

            auto tool_call_body = tool_choice + p.token("</tool_call>") + p.space();
            p.rule("tool-call", p.token("<tool_call>") + p.literal("\n") + tool_call_body);

            tool_calls |= p.trigger_rule("tool-calls", p.token("<tool_call>"), p.literal("\n") + tool_call_body + more);

            // The templates separate content from the tool calls with one or two newlines,
            // stop the content before them
            auto content_end = (p.literal("\n\n") + starts) | (p.literal("\n") + starts) | starts;

            return generation_prompt + (reasoning << p.content(p.until(content_end)) << p.repeat(tool_calls, min_calls, 1));
        }

        // Content only parser
        return generation_prompt + (reasoning << p.content(p.rest()));
    });

    if (include_grammar) {
        // The grammar scans for the triggers itself, so the sampler runs it from the first token
        data.grammar_lazy = false;
        data.grammar = build_grammar([&](const common_grammar_builder & builder) {
            data.parser.build_grammar(builder, !has_response_format && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_AUTO);
        });
    }

    return data;
}
