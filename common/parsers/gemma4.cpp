#include "parsers.h"

#include "log.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <optional>

namespace {

class gemma4_mapper final : public common_chat_peg_mapper {
  public:
    // Tags of the Gemma 4 argument syntax. The parser may wrap them in any rules.
    static constexpr const char * STRING         = "gemma4-string";
    static constexpr const char * STRING_CONTENT = "gemma4-string-content";
    static constexpr const char * NUMBER         = "gemma4-number";
    static constexpr const char * BOOL           = "gemma4-bool";
    static constexpr const char * NULL_          = "gemma4-null";
    static constexpr const char * ARRAY          = "gemma4-array";
    static constexpr const char * DICT           = "gemma4-dict";
    static constexpr const char * DICT_KV        = "gemma4-dict-kv";
    static constexpr const char * DICT_KEY       = "gemma4-dict-key";
    static constexpr const char * DICT_KEY_NAME  = "gemma4-dict-key-name";

    using common_chat_peg_mapper::common_chat_peg_mapper;

    void from_ast(const common_peg_ast_arena & arena, const common_peg_parse_result & result) override {
        for (const auto & node : result.nodes) {
            visit(arena, node);
        }
    }

  private:
    // Collects the nearest descendants carrying tag, looking through the rules the parser
    // wraps around the tagged nodes.
    static void collect(const common_peg_ast_arena & arena, const common_peg_ast_node & node, const std::string & tag, std::vector<common_peg_ast_id> & out) {
        for (auto child_id : node.children) {
            const auto & child = arena.get(child_id);
            if (child.tag == tag) {
                out.push_back(child_id);
            } else {
                collect(arena, child, tag, out);
            }
        }
    }

    static std::string to_json(const common_peg_ast_arena & arena, common_peg_ast_id id) {
        const auto & node = arena.get(id);

        if (node.text.empty()) {
            return "";
        }

        if (node.tag == NUMBER || node.tag == BOOL || node.tag == NULL_) {
            return std::string(node.text);
        }

        if (node.tag == STRING_CONTENT) {
            return common_chat_escape_json_string_inner(node.sanitized_text());
        }

        if (node.tag == STRING) {
            std::string out = "\"";
            for (auto child_id : node.children) {
                out += to_json(arena, child_id);
            }
            if (!node.is_partial) {
                out += "\"";
            }
            return out;
        }

        if (node.tag == ARRAY) {
            std::string out = "[";
            for (size_t i = 0; i < node.children.size(); i++) {
                if (i > 0) {
                    out += ',';
                }
                out += to_json(arena, node.children[i]);
            }
            if (!node.is_partial) {
                out += ']';
            }
            return out;
        }

        if (node.tag == DICT_KEY) {
            auto name_id = arena.find_by_tag(node, DICT_KEY_NAME);

            std::string out = "\"";
            if (name_id != COMMON_PEG_INVALID_AST_ID) {
                out += common_chat_escape_json_string_inner(std::string(arena.get(name_id).text));
            }
            if (!node.is_partial) {
                out += "\":";
            }
            return out;
        }

        if (node.tag == DICT) {
            std::vector<common_peg_ast_id> members;
            collect(arena, node, DICT_KV, members);

            std::string out = "{";
            for (size_t i = 0; i < members.size(); i++) {
                if (i > 0) {
                    out += ',';
                }
                out += to_json(arena, members[i]);
            }
            if (!node.is_partial) {
                out += '}';
            }
            return out;
        }

        // members, rules and other wrappers
        std::string out;
        for (auto child_id : node.children) {
            out += to_json(arena, child_id);
        }
        return out;
    }

    void visit(const common_peg_ast_arena & arena, common_peg_ast_id id) {
        const auto & node = arena.get(id);

        if (node.tag == "reasoning") {
            result.reasoning_content += node.sanitized_text();
            return;
        }

        if (node.tag == "content") {
            result.content += node.sanitized_text();
            return;
        }

        if (node.tag == "tool") {
            auto name_id = arena.find_by_tag(node, "tool-name");
            auto args_id = arena.find_by_tag(node, "tool-args");

            if (name_id != COMMON_PEG_INVALID_AST_ID && args_id != COMMON_PEG_INVALID_AST_ID) {
                const auto & name_node = arena.get(name_id);
                const auto & args_node = arena.get(args_id);

                if (!name_node.is_partial) {
                    common_chat_tool_call call;
                    call.name = std::string(name_node.text);
                    if (!args_node.children.empty()) {
                        call.arguments = to_json(arena, args_node.children[0]);
                    }
                    result.tool_calls.push_back(call);
                }
            }

            return;
        }

        for (auto child_id : node.children) {
            visit(arena, child_id);
        }
    }
};

class gemma4_parser final : public common_chat_peg_parser {
  public:
    using common_chat_peg_parser::common_chat_peg_parser;

    std::unique_ptr<common_chat_parser> clone() const override {
        return std::make_unique<gemma4_parser>(*this);
    }

  protected:
    std::unique_ptr<common_chat_peg_mapper> make_mapper(common_chat_msg & msg) const override {
        return std::make_unique<gemma4_mapper>(msg);
    }
};

using gemma4 = gemma4_mapper;

struct depth_guard {
    int & depth;
    depth_guard(int & depth) : depth(depth) {
        if (++depth > COMMON_RECURSIVE_LIMIT) {
            throw std::invalid_argument("JSON schema is nested more than " + std::to_string(COMMON_RECURSIVE_LIMIT) + " levels deep");
        }
    }
    ~depth_guard() { depth--; }
};

// Gemma 4 value parsers
void gemma4_value_rules(common_chat_peg_builder & p) {
    // The tags are what gemma4_to_json() in the mapper reads, the rules may wrap them freely.
    auto string_delim = p.token("<|\"|>");

    p.rule("gemma4-string", p.tag(gemma4::STRING, string_delim + p.tag(gemma4::STRING_CONTENT, p.until(string_delim)) + string_delim));

    p.rule("gemma4-bool", p.tag(gemma4::BOOL, p.json_bool()));

    p.rule("gemma4-null", p.tag(gemma4::NULL_, p.json_null()));

    p.rule("gemma4-number", p.tag(gemma4::NUMBER, p.json_number()));

    // Keys are bare in the template, but Gemma 4 occasionally wraps them in quotes
    p.rule("gemma4-dict-key", p.tag(gemma4::DICT_KEY, p.choice({
        string_delim + p.tag(gemma4::DICT_KEY_NAME, p.until(string_delim)) + string_delim,
        p.literal("\"") + p.tag(gemma4::DICT_KEY_NAME, p.chars("[^\"]", 1, -1)) + p.literal("\""),
        p.literal("'") + p.tag(gemma4::DICT_KEY_NAME, p.chars("[^']", 1, -1)) + p.literal("'"),
        p.tag(gemma4::DICT_KEY_NAME, p.chars("[^:}]", 1, -1)),
    }) + p.literal(":")));

    p.rule("gemma4-dict-kv", p.tag(gemma4::DICT_KV, p.ref("gemma4-dict-key") + p.space() + p.ref("gemma4-value")));

    p.rule("gemma4-dict", [&]() {
        auto ws = p.space();
        auto member = p.ref("gemma4-dict-kv");
        auto members = p.sequence({member, p.zero_or_more(p.sequence({p.literal(","), ws, member}))});
        return p.tag(gemma4::DICT, p.sequence({
            p.literal("{"), ws,
            p.choice({p.literal("}"), p.sequence({members, ws, p.literal("}")})})
        }));
    });

    p.rule("gemma4-array", [&]() {
        auto ws = p.space();
        auto value = p.ref("gemma4-value");
        auto elements = p.sequence({value, p.zero_or_more(p.sequence({p.literal(","), ws, value}))});
        return p.tag(gemma4::ARRAY, p.sequence({
            p.literal("["), ws,
            p.choice({p.literal("]"), p.sequence({elements, ws, p.literal("]")})})
        }));
    });

    p.rule("gemma4-value", [&]() {
        return p.choice({
            p.ref("gemma4-string"), p.ref("gemma4-dict"), p.ref("gemma4-array"),
            p.ref("gemma4-number"), p.ref("gemma4-bool"), p.ref("gemma4-null")
        });
    });
}

// Gemma 4 uses different delimiters and cannot leverage the json-schema-to-grammar implementation.
// This implements a subset to enforce properties.
class gemma4_schema_parser {
    common_chat_peg_builder & p_;
    std::string               root_;
    int                       depth_ = 0;

    std::map<const common_chat_schema *, std::string> refs_;

  public:
    gemma4_schema_parser(common_chat_peg_builder & p, std::string root) : p_(p), root_(std::move(root)) {}

    common_peg_parser visit(const common_chat_schema & node) { return visit(node, root_); }

  private:
    common_peg_parser visit(const common_chat_schema & node, const std::string & name) {
        depth_guard guard(depth_);
        switch (node.kind()) {
            case common_chat_schema::KIND_REF:    return visit_ref(node.as<common_chat_schema_ref>());
            case common_chat_schema::KIND_ANY_OF: return visit_any_of(node.as<common_chat_schema_any_of>(), name);
            case common_chat_schema::KIND_ALL_OF: return visit_all_of(node.as<common_chat_schema_all_of>(), name);
            case common_chat_schema::KIND_ARRAY:  return visit_array(node.as<common_chat_schema_array>(), name);
            case common_chat_schema::KIND_TUPLE:  return visit_tuple(node.as<common_chat_schema_tuple>(), name);
            case common_chat_schema::KIND_OBJECT: return visit_object(node.as<common_chat_schema_object>(), name);
            default:                              return p_.ref("gemma4-value");
        }
    }

    // Whether a schema contributes a shape of its own, as opposed to accepting any value.
    static bool shaped(const common_chat_schema & node) {
        switch (node.kind()) {
            case common_chat_schema::KIND_REF:
                return node.as<common_chat_schema_ref>().target != nullptr;
            case common_chat_schema::KIND_ANY_OF:
                for (const auto & child : node.as<common_chat_schema_any_of>().children) {
                    if (shaped(*child)) {
                        return true;
                    }
                }
                return false;
            case common_chat_schema::KIND_ALL_OF: {
                const auto & children = node.as<common_chat_schema_all_of>().children;
                return children.size() == 1 && shaped(*children[0]);
            }
            case common_chat_schema::KIND_ARRAY:
            case common_chat_schema::KIND_TUPLE:
            case common_chat_schema::KIND_OBJECT:
                return true;
            default:
                return false;
        }
    }

    // The template writes keys bare. Models keep that for identifiers and quote anything else,
    // with single or double quotes or the string delimiter, so those are accepted as well.
    common_peg_parser key(const std::string & key) {
        auto name = [&]() { return p_.tag(gemma4::DICT_KEY_NAME, p_.literal(key)); };

        bool identifier = !key.empty() && !std::isdigit(static_cast<unsigned char>(key[0]));
        for (char c : key) {
            if (!std::isalnum(static_cast<unsigned char>(c)) && c != '_') {
                identifier = false;
            }
        }
        if (identifier) {
            return p_.tag(gemma4::DICT_KEY, name() + p_.literal(":"));
        }

        auto alts = p_.choice();
        if (!key.empty() && key.find_first_of(":}") == std::string::npos && std::string("'\"<").find(key[0]) == std::string::npos) {
            // Check if key is unambiguous
            alts |= name();
        }
        // Gemma 4 may emit keys in its string delimiters or quotes
        alts |= p_.token("<|\"|>") + name() + p_.token("<|\"|>");
        if (key.find('\'') == std::string::npos) {
            alts |= p_.literal("'") + name() + p_.literal("'");
        }
        if (key.find('"') == std::string::npos) {
            alts |= p_.literal("\"") + name() + p_.literal("\"");
        }
        return p_.tag(gemma4::DICT_KEY, alts + p_.literal(":"));
    }

    common_peg_parser visit_ref(const common_chat_schema_ref & ref) {
        if (!ref.target) {
            return p_.ref("gemma4-value");
        }
        auto it = refs_.find(ref.target);
        if (it != refs_.end()) {
            return p_.ref(it->second);
        }
        // A target reached from several places gets one rule, named by the order it was first seen.
        auto rule = root_ + "-ref-" + std::to_string(refs_.size());
        refs_[ref.target] = rule;
        return p_.rule(rule, [&]() { return visit(*ref.target, rule + "-value"); });
    }

    // Shaped alternatives are tried first, then anything else collapses into one generic value.
    common_peg_parser visit_any_of(const common_chat_schema_any_of & node, const std::string & name) {
        if (!shaped(node)) {
            return p_.ref("gemma4-value");
        }
        if (node.children.size() == 1) {
            return visit(*node.children[0], name);
        }
        auto alts  = p_.choice();
        bool loose = false;
        for (size_t i = 0; i < node.children.size(); i++) {
            if (shaped(*node.children[i])) {
                alts |= visit(*node.children[i], name + "-" + std::to_string(i));
            } else {
                loose = true;
            }
        }
        if (loose) {
            alts |= p_.ref("gemma4-value");
        }
        return p_.rule(name, alts);
    }

    common_peg_parser visit_all_of(const common_chat_schema_all_of & node, const std::string & name) {
        if (node.children.size() == 1) {
            return visit(*node.children[0], name);
        }
        return p_.ref("gemma4-value");
    }

    common_peg_parser visit_array(const common_chat_schema_array & node, const std::string & name) {
        auto ws       = p_.space();
        auto item     = node.items && shaped(*node.items) ? visit(*node.items, name + "-item") : p_.ref("gemma4-value");
        auto elements = item + p_.zero_or_more(p_.literal(",") + ws + item);
        return p_.rule(name, p_.tag(gemma4::ARRAY,
            p_.literal("[") + ws + (p_.literal("]") | (elements + ws + p_.literal("]")))));
    }

    common_peg_parser visit_tuple(const common_chat_schema_tuple & node, const std::string & name) {
        auto ws    = p_.space();
        auto items = p_.sequence();
        for (size_t i = 0; i < node.items.size(); i++) {
            if (i > 0) {
                items = items + p_.literal(",") + ws;
            }
            items = items + visit(*node.items[i], name + "-" + std::to_string(i));
        }
        return p_.rule(name, p_.tag(gemma4::ARRAY, p_.literal("[") + ws + items + ws + p_.literal("]")));
    }

    common_peg_parser visit_object(const common_chat_schema_object & node, const std::string & name) {
        auto ws = p_.space();

        std::vector<const common_chat_schema_property *> props;
        for (const auto & prop : node.properties) {
            props.push_back(&prop);
        }

        // The Gemma 4 jinja template sorts properties, so our rules need to match.
        auto lower = [](const std::string & s) {
            std::string out = s;
            for (auto & c : out) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return out;
        };
        std::stable_sort(props.begin(), props.end(), [&](const auto * a, const auto * b) {
            return lower(a->name) < lower(b->name);
        });

        if (props.empty()) {
            if (node.additional_properties) {
                return p_.ref("gemma4-dict");
            }
            return p_.rule(name, p_.tag(gemma4::DICT, p_.literal("{") + ws + p_.literal("}")));
        }

        std::optional<common_peg_parser> rest;
        std::optional<common_peg_parser> first;
        if (node.additional_properties) {
            auto kv = p_.ref("gemma4-dict-kv");
            rest    = p_.zero_or_more(p_.literal(",") + ws + kv);
            first   = p_.optional(kv + *rest);
        }

        auto then_rest = [&](const common_peg_parser & parser) {
            return rest ? parser + *rest : parser;
        };

        for (size_t i = props.size(); i-- > 0;) {
            const auto & prop = *props[i];
            auto kv = p_.tag(gemma4::DICT_KV, key(prop.name) + ws + visit(*prop.schema, name + "-" + std::to_string(i)));

            common_peg_parser rest_i  = then_rest(p_.literal(",") + ws + kv);
            common_peg_parser first_i = then_rest(kv);
            if (!prop.required) {
                rest_i  = then_rest(p_.optional(p_.literal(",") + ws + kv));
                first_i = first ? (first_i | *first) : p_.optional(first_i);
            }

            if (i > 0) {
                rest = p_.rule(name + "-rest-" + std::to_string(i), rest_i);
            }
            first = first_i;
        }

        return p_.rule(name, p_.tag(gemma4::DICT, p_.literal("{") + ws + *first + ws + p_.literal("}")));
    }
};

struct gemma4_dialect final : common_chat_dialect {
    const char * name() const override { return "Gemma4"; }

    common_chat_session init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_session gemma4_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {
    common_chat_session session;

    auto prompt     = common_chat_template_direct_apply_impl(tmpl, inputs);
    auto gen_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs);

    if (inputs.add_generation_prompt && string_ends_with(prompt.str(), "<turn|>\n")) {
        // This may happen if the model generates content + tool_call, the
        // template does not add the model's next turn and confuses the model
        // from emitting its proper reasoning token sequence.
        gen_prompt = "<|turn>model\n";
        prompt.append(gen_prompt);
    }

    session.set_message_delimiters({
        { COMMON_CHAT_ROLE_USER,      "<|turn>user"  },
        { COMMON_CHAT_ROLE_ASSISTANT, "<|turn>model" },
    });

    session.set_supports_thinking(true);
    session.set_thinking_start_tag("<|channel>thought");
    // a tool call may start before the thought channel is closed; <channel|> stays first, the budget sampler forces it
    session.set_thinking_end_tags({"<channel|>", "<|tool_call>"});

    session.set_preserved_tokens({
        "<|channel>",
        "<channel|>",
        "<|tool_call>",
        "<tool_call|>",
        "<|turn>",
    });

    if (inputs.has_continuation()) {
        const auto & msg = inputs.continue_msg;

        gen_prompt = string_ends_with(prompt.str(), "<turn|>\n") ? "<|turn>model\n" : "";
        gen_prompt += "<|channel>thought\n" + msg.reasoning_content;
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_CONTENT) {
            gen_prompt += "<channel|>" + msg.render_content();
        }

        prompt.append(gen_prompt);
    }

    session.set_prompt(std::move(prompt));
    session.set_generation_prompt(std::move(gen_prompt));

    auto has_tools           = inputs.tools.is_array() && !inputs.tools.empty();
    auto has_response_format = !inputs.json_schema.is_null() && inputs.json_schema.is_object();
    auto include_grammar     = has_response_format || (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE);
    auto extract_reasoning   = inputs.reasoning_format != COMMON_REASONING_FORMAT_NONE;

    auto arena = build_chat_peg_parser(inputs.specials, [&](common_chat_peg_builder & p) {
        auto start = p.rule("start", p.optional(p.token("<|turn>") + p.literal("model\n")));
        auto channel_start = p.token("<|channel>");
        auto channel_end = p.token("<channel|>");
        auto think_start = channel_start + p.literal("thought");
        auto tool_call_start = p.token("<|tool_call>");
        // the model may start a tool call before closing the thought channel
        auto think_end = channel_end | p.peek(tool_call_start);

        if (extract_reasoning) {
            p.rule("thought", think_start + p.space() + p.reasoning(p.until(channel_end | tool_call_start)) + think_end);
        } else {
            p.rule("thought", p.content(think_start + p.space() + p.until(channel_end | tool_call_start) + think_end));
        }

        auto consume_empty_channels = p.gbnf(p.zero_or_more(channel_start + p.negate(p.literal("thought"))), "");
        auto thought = (p.peek(channel_start) + consume_empty_channels + p.ref("thought")) | p.negate(channel_start);

        if (has_response_format) {
            auto response_format = p.literal("```json") <<
                p.content(p.schema(p.json(), "response-format-schema", inputs.json_schema)) <<
                p.literal("```");
            return start + p.optional(thought) + response_format;
        }

        if (has_tools && inputs.tool_choice != COMMON_CHAT_TOOL_CHOICE_NONE) {
            gemma4_value_rules(p);

            auto tool_choice = p.choice();

            foreach_function(inputs.tools, [&](size_t tool_index, const json & tool) {
                const auto & function = tool.at("function");
                std::string  name     = function.at("name");

                // Arguments follow the shape of the parameter schema when it is an object,
                // see gemma4_schema_parser, and are a generic dict otherwise.
                auto args = p.ref("gemma4-dict");
                try {
                    auto doc = common_chat_schema_from_json(common_chat_tool_parameters(function));
                    if (doc.root->kind() == common_chat_schema::KIND_OBJECT) {
                        args = gemma4_schema_parser(p, "tool-" + std::to_string(tool_index) + "-args").visit(*doc.root);
                    }
                } catch (const std::exception & e) {
                    LOG_WRN("%s: tool %s uses the generic argument parser: %s\n", __func__, name.c_str(), e.what());
                }

                tool_choice |= p.rule("tool-" + std::to_string(tool_index), p.tool(p.sequence({
                    p.tool_open(p.tool_name(p.literal(name)) + p.peek(p.literal("{"))),
                    p.tool_args(args),
                })));
            });

            auto tool_call_rest = p.literal("call:") + tool_choice + p.token("<tool_call|>");
            auto tool_call      = p.rule("tool-call", tool_call_start + tool_call_rest);
            auto more           = inputs.parallel_tool_calls ? p.zero_or_more(tool_call) : p.eps();

            auto tool_calls = p.trigger_rule("tool-calls", tool_call_start, tool_call_rest + more);

            if (inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED) {
                return start + thought + tool_calls;
            }

            auto scan_to_toolcall = p.rule("scan-to-toolcall", p.until(tool_call_start));
            auto content = p.rule("content", p.content(p.until(channel_start | channel_end | tool_call_start)));
            auto message = p.rule("message", thought + content);
            return start + p.zero_or_more(message) + scan_to_toolcall + p.optional(tool_calls);
        }

        // Gemma 4 may emit an extra <|channel>thought\n<channel|> at the end of the content. It may
        // also emit a single trailing <channel|> token. Consume all complete reasoning blocks and
        // then stop at the first unmatched <channel|> token.
        auto content = p.rule("content", p.content(p.until(channel_start | channel_end)));
        auto message = p.rule("message", thought + content);
        return start + p.one_or_more(message);
    });

    if (include_grammar) {
        session.set_grammar_lazy(false);
        session.set_grammar(build_grammar([&](const common_grammar_builder & builder) {
            arena.build_grammar(builder, !(has_response_format || (has_tools && inputs.tool_choice == COMMON_CHAT_TOOL_CHOICE_REQUIRED)));
        }));
    }

    session.set_parser(std::make_unique<gemma4_parser>(std::move(arena)));

    return session;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_gemma4(const common_chat_template & tmpl) {
    if (tmpl.source().find("'<|tool_call>call:'") != std::string::npos) {
        return std::make_unique<gemma4_dialect>();
    }
    return nullptr;
}
