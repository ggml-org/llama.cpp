#include "parsers.h"

namespace {

class minimax_m3_mapper final : public common_chat_peg_mapper {
  public:
    static constexpr const char * TOOL_ARG_OBJECT = "tool-arg-object";
    static constexpr const char * TOOL_ARG_ARRAY  = "tool-arg-array";
    static constexpr const char * TOOL_ARG_ITEM   = "tool-arg-item";

    using common_chat_peg_mapper::common_chat_peg_mapper;

    void from_ast(const common_peg_ast_arena & arena, const common_peg_parse_result & result) override {
        for (const auto & node : result.nodes) {
            visit(arena, node);
        }
    }

  private:
    static void collect(const common_peg_ast_arena &     arena,
                        const common_peg_ast_node &      node,
                        const std::string &              tag,
                        std::vector<common_peg_ast_id> & out) {
        for (auto child_id : node.children) {
            const auto & child = arena.get(child_id);
            if (child.tag == tag) {
                out.push_back(child_id);
            } else {
                collect(arena, child, tag, out);
            }
        }
    }

    static common_peg_ast_id value_of(const common_peg_ast_arena & arena, const common_peg_ast_node & node) {
        for (auto child_id : node.children) {
            const auto & tag = arena.get(child_id).tag;
            if (tag == common_chat_peg_builder::TOOL_ARG_VALUE ||
                tag == common_chat_peg_builder::TOOL_ARG_STRING_VALUE ||
                tag == TOOL_ARG_OBJECT ||
                tag == TOOL_ARG_ARRAY) {
                return child_id;
            }
        }
        return COMMON_PEG_INVALID_AST_ID;
    }

    static std::string member_to_json(const common_peg_ast_arena & arena, const common_peg_ast_node & node) {
        auto name_id = arena.find_by_tag(node, common_chat_peg_builder::TOOL_ARG_NAME);
        if (name_id == COMMON_PEG_INVALID_AST_ID) {
            return "";
        }

        return json(arena.get(name_id).text).dump() + ":" +
               value_to_json(arena, value_of(arena, node), !node.is_partial);
    }

    static std::string container_to_json(const common_peg_ast_arena & arena,
                                         const common_peg_ast_node & node,
                                         bool                        is_object,
                                         bool                        closed) {
        const std::string tag = is_object ? common_chat_peg_builder::TOOL_ARG : TOOL_ARG_ITEM;

        std::vector<common_peg_ast_id> entries;
        collect(arena, node, tag, entries);

        std::string out = is_object ? "{" : "[";

        bool add_comma = false;
        for (auto entry_id : entries) {
            const auto & entry = arena.get(entry_id);

            std::string text;
            if (is_object) {
                text = member_to_json(arena, entry);
            } else {
                text = value_to_json(arena, value_of(arena, entry), !entry.is_partial);
            }

            if (text.empty()) {
                continue;
            }

            if (add_comma) {
                out += ",";
            }
            add_comma = true;
            out += text;
        }

        if (closed) {
            out += is_object ? "}" : "]";
        }
        return out;
    }

    static std::string value_to_json(const common_peg_ast_arena & arena, common_peg_ast_id id, bool closed) {
        if (id == COMMON_PEG_INVALID_AST_ID) {
            return "";
        }

        const auto & node = arena.get(id);

        if (node.tag == TOOL_ARG_OBJECT) {
            return container_to_json(arena, node, /* is_object = */ true, closed);
        }

        if (node.tag == TOOL_ARG_ARRAY) {
            return container_to_json(arena, node, /* is_object = */ false, closed);
        }

        if (node.tag == common_chat_peg_builder::TOOL_ARG_STRING_VALUE) {
            return "\"" + common_chat_escape_json_string_inner(node.sanitized_text()) + (closed ? "\"" : "");
        }

        // Numbers and booleans are written verbatim by the template
        return std::string(node.text);
    }

    void visit(const common_peg_ast_arena & arena, common_peg_ast_id id) {
        const auto & node = arena.get(id);

        if (node.tag == common_chat_peg_builder::REASONING) {
            result.reasoning_content += node.sanitized_text();
            return;
        }

        if (node.tag == common_chat_peg_builder::CONTENT) {
            result.content += node.sanitized_text();
            return;
        }

        if (node.tag == common_chat_peg_builder::TOOL) {
            auto name_id = arena.find_by_tag(node, common_chat_peg_builder::TOOL_NAME);
            if (name_id != COMMON_PEG_INVALID_AST_ID) {
                common_chat_tool_call call;
                call.name      = std::string(arena.get(name_id).text);
                call.arguments = container_to_json(arena, node, /* is_object = */ true, !node.is_partial);
                result.tool_calls.push_back(call);
            }
            return;
        }

        for (auto child_id : node.children) {
            visit(arena, child_id);
        }
    }
};

class minimax_m3_parser final : public common_chat_peg_parser {
  public:
    using common_chat_peg_parser::common_chat_peg_parser;

    std::unique_ptr<common_chat_parser> clone() const override {
        return std::make_unique<minimax_m3_parser>(*this);
    }

  protected:
    std::unique_ptr<common_chat_peg_mapper> make_mapper(common_chat_msg & msg) const override {
        return std::make_unique<minimax_m3_mapper>(msg);
    }
};

struct minimax_m3_dialect final : common_chat_dialect {
    const char * name() const override { return "MiniMax-M3"; }

    common_chat_session init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_session minimax_m3_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_session session;

    auto prompt     = common_chat_template_direct_apply_impl(tmpl, inputs);
    auto gen_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);
    session.set_supports_thinking(true);
    session.set_thinking_start_tag("<mm:think>");
    session.set_thinking_end_tags({"</mm:think>"});

    // M3 prefixes every tool tag with the namespace token "]<]minimax[>[";
    // params use the parameter name as the tag (<file_path>...</file_path>).
    const std::string NS          = "]<]minimax[>[";
    const std::string THINK_START = "<mm:think>";
    const std::string THINK_END   = "</mm:think>";
    const std::string FC_START    = NS + "<tool_call>";
    const std::string FC_END      = NS + "</tool_call>";
    const std::string INVOKE_END  = NS + "</invoke>";

    session.set_preserved_tokens({
        NS,
        "<tool_call>",
        "</tool_call>",
        THINK_START,
        THINK_END,
    });

    session.set_message_delimiters({
        { COMMON_CHAT_ROLE_ASSISTANT, "]~b]ai"        },
        { COMMON_CHAT_ROLE_USER,      "]~b]user"      },
        { COMMON_CHAT_ROLE_TOOL,      "]~b]tool"      },
        { COMMON_CHAT_ROLE_SYSTEM,    "]~b]developer" },
        { COMMON_CHAT_ROLE_SYSTEM,    "]~b]system"    },
    });

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);

    const std::string GEN_PROMPT = gen_prompt;

    using mm3 = minimax_m3_mapper;

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        gen_prompt = GEN_PROMPT + THINK_START + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            gen_prompt += THINK_END + msg.render_content();
        }

        prompt.append(gen_prompt);
    }

    session.set_prompt(std::move(prompt));
    session.set_generation_prompt(std::move(gen_prompt));

    auto arena = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        auto generation_prompt = p.prefix(GEN_PROMPT, THINK_START);
        auto end = p.end();

        auto reasoning = p.eps();
        if (extract_reasoning) {
            auto block = inputs.enable_thinking
                             ? p.literal(THINK_START) + p.space() +
                                   p.through(p.reasoning(p.until(THINK_END)), THINK_END)
                             : p.literal(THINK_START) + p.through(p.until(THINK_END), THINK_END);

            // A turn without reasoning is prefixed with a bare </mm:think>, written either by the
            // generation prompt (thinking_mode = "disabled") or by the model itself.
            reasoning = p.optional(p.choice({ block, p.literal(THINK_END) }));
        }

        if (has_response_format) {
            auto response_format = p.rule("response-format",
                p.literal("```json") + p.space() +
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)) +
                p.space() + p.literal("```"));
            return generation_prompt + reasoning + response_format + end;
        }

        if (!has_tools || inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_NONE) {
            return generation_prompt + reasoning + p.content(p.rest()) + end;
        }

        auto tool_choice = p.choice();
        foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
            const auto & function = tool.at("function");
            std::string  name     = function.at("name");
            auto         params   = common_chat_tool_parameters(function);
            auto         doc      = std::make_shared<const common_chat_schema_document>(common_chat_schema_from_json(params));

            // The template expands argument values recursively in XML (see the to_xml() macro)
            std::function<common_peg_parser(const common_chat_schema &, const std::string &, const std::string &)> value_of;
            std::function<common_peg_parser(const common_chat_schema_object &, const std::string &)>              members_of;

            auto element_of = [&](const std::string & tag, const common_chat_schema & schema, const std::string & rule_name) {
                const std::string close = NS + "</" + tag + ">";
                return p.rule(rule_name,
                    p.tool_arg(
                        p.tool_arg_open(
                            p.literal(NS + "<") +
                            p.tool_arg_name(p.literal(tag)) +
                            p.literal(">")) +
                        value_of(schema, rule_name, close)));
            };

            value_of = [&](const common_chat_schema & schema,
                           const std::string & rule_name,
                           const std::string & close) -> common_peg_parser {
                auto close_tag = p.tool_arg_close(p.literal(close));

                // A string accepts anything, so a union with a string alternative is a string
                if (schema.may_be_string()) {
                    return p.through(p.tool_arg_string_value(p.until(close)), close_tag);
                }

                if (schema.kind() == common_chat_schema::KIND_ANY_OF) {
                    std::vector<common_peg_parser> choices;

                    size_t index = 0;
                    for (const auto & alternative : static_cast<const common_chat_schema_any_of &>(schema).children) {
                        const std::string alt_name = rule_name + "-" + std::to_string(index++);

                        // There is a risk that this breaks streaming deltas, but that's a risk we
                        // assume to provide tool arg streaming.
                        choices.push_back(value_of(*alternative, alt_name, close));
                    }

                    return p.choice(choices);
                }

                if (schema.kind() == common_chat_schema::KIND_OBJECT) {
                    const auto & object = static_cast<const common_chat_schema_object &>(schema);
                    if (!object.properties.empty()) {
                        return p.tag(mm3::TOOL_ARG_OBJECT, members_of(object, rule_name)) + p.space() + close_tag;
                    }
                }

                if (schema.kind() == common_chat_schema::KIND_ARRAY) {
                    const std::string item_close = NS + "</item>";
                    auto item = p.rule(rule_name + "-item",
                        p.tag(mm3::TOOL_ARG_ITEM,
                              p.literal(NS + "<item>") +
                                  value_of(*static_cast<const common_chat_schema_array &>(schema).items, rule_name + "-item", item_close)));
                    return p.tag(mm3::TOOL_ARG_ARRAY, p.repeat(p.space() + item, 0, -1)) + p.space() + close_tag;
                }

                return p.tool_arg_json_value(p.schema(p.json(), rule_name + "-schema", doc, schema)) + close_tag;
            };

            // Required properties in schema order, then any number of optional ones in any order.
            members_of = [&](const common_chat_schema_object & object, const std::string & rule_prefix) -> common_peg_parser {
                std::vector<common_peg_parser> required_elements;
                std::vector<common_peg_parser> optional_elements;
                for (size_t i = 0; i < object.properties.size(); i++) {
                    const auto & prop    = object.properties[i];
                    auto         element = element_of(prop.name, *prop.schema, rule_prefix + "-" + std::to_string(i));
                    (prop.required ? required_elements : optional_elements).push_back(element);
                }

                common_peg_parser members = p.eps();
                for (size_t i = 0; i < required_elements.size(); i++) {
                    if (i > 0) {
                        members = members + p.space();
                    }
                    members = members + required_elements[i];
                }

                if (!optional_elements.empty()) {
                    common_peg_parser any_optional = p.choice();
                    for (const auto & element : optional_elements) {
                        any_optional |= element;
                    }
                    members = members + p.repeat(p.space() + any_optional, 0, -1);
                }

                return members;
            };

            common_peg_parser invoke_body = p.eps();
            if (doc->root->kind() == common_chat_schema::KIND_OBJECT) {
                invoke_body = members_of(static_cast<const common_chat_schema_object &>(*doc->root), "tool-" + std::to_string(tool_index) + "-arg");
            }

            auto func_parser = p.tool(
                p.tool_open(p.literal(NS + "<invoke name=\"") +
                            p.tool_name(p.literal(name)) + p.literal("\">")) +
                p.space() + invoke_body + p.space() +
                p.tool_close(p.literal(INVOKE_END)));

            tool_choice |= p.rule("tool-" + std::to_string(tool_index), func_parser);
        });

        auto require_tools = inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED;

        common_peg_parser tool_calls = p.eps();
        if (inputs.parallel_tool_calls) {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice +
                p.zero_or_more(p.space() + tool_choice) + p.space() + p.literal(FC_END));
        } else {
            tool_calls = p.trigger_rule("tool-call",
                p.literal(FC_START) + p.space() + tool_choice + p.space() + p.literal(FC_END));
        }

        if (!require_tools) {
            tool_calls = p.optional(tool_calls);
        }

        auto content_before_tools = p.content(p.until(FC_START));
        return generation_prompt + reasoning + content_before_tools + tool_calls + end;
    });

    if (include_grammar) {
        const bool grammar_lazy = !(has_response_format || (has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED));
        session.set_grammar_lazy(grammar_lazy);
        session.set_grammar(build_grammar([&](const common_grammar_builder & builder) {
            arena.build_grammar(builder, grammar_lazy);
        }));

        session.set_grammar_triggers({
            { COMMON_GRAMMAR_TRIGGER_TYPE_WORD, FC_START },
        });
    }

    session.set_parser(std::make_unique<minimax_m3_parser>(std::move(arena)));

    return session;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_minimax_m3(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // MiniMax-M3: the namespace token "]<]minimax[>[" collides with the autoparser's
    // markup delimiters, so detect the template and use a dedicated parser.
    if (src.find("]<]minimax[>[") != std::string::npos &&
        src.find("<tool_call>") != std::string::npos &&
        src.find("<invoke name=") != std::string::npos) {
        return std::make_unique<minimax_m3_dialect>();
    }
    return nullptr;
}
