// Chat support (incl. tool call grammar constraining & output parsing) w/ generic & custom template handlers.

#pragma once

#include "common.h"
#include "peg-parser.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/caps.h"

#include "json.h"

#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

using chat_template_caps = jinja::caps;

struct common_chat_templates;

namespace autoparser {
struct generation_params;
struct autoparser;
}  // namespace autoparser

class common_chat_parser;
class common_chat_session;
struct common_chat_template;

// Base class for dedicated chat template dialects (see common/parsers).
struct common_chat_dialect {
    virtual ~common_chat_dialect() = default;

    virtual const char * name() const = 0;

    virtual common_chat_session init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const = 0;

    // Adjusts inferred template capabilities when a template does not encode them directly.
    virtual void adjust_caps(chat_template_caps & /* caps */) const {}
};

struct common_chat_tool_call {
    std::string name;
    std::string arguments;
    std::string id;

    bool operator==(const common_chat_tool_call & other) const {
        return name == other.name && arguments == other.arguments && id == other.id;
    }
};

struct common_chat_msg_content_part {
    std::string type;
    std::string text;
    std::string name; // tool_reference: name of a tool from the request tools

    // TODO @ngxson : no known chat templates support reasoning_content in content parts yet
    //                this can be useful for models with interleaved thinking (like Kimi-K2)
    //                if you see any templates explicitly support this, please ping me
    // std::string reasoning_content;

    bool operator==(const common_chat_msg_content_part & other) const {
        return type == other.type && text == other.text && name == other.name;
    }
};

struct common_chat_template {
    jinja::program prog;
    std::string bos_tok;
    std::string eos_tok;
    std::string src;
    chat_template_caps caps;
    // Dedicated dialect picked once from the template, null when the differential autoparser is used
    std::unique_ptr<common_chat_dialect> dialect;

    // Differential analysis, run once here when there is no dedicated dialect. Null when there
    // is one, or when the analysis failed, in which case analysis_error says why.
    std::unique_ptr<autoparser::autoparser> analysis;
    std::string analysis_error;

    common_chat_template(const std::string & src, const std::string & bos_token, const std::string & eos_token);

    // autoparser is incomplete here, so these are defined where it is complete
    ~common_chat_template();
    common_chat_template(common_chat_template &&);
    common_chat_template & operator=(common_chat_template &&);

    const std::string & source() const { return src; }
    const std::string & bos_token() const { return bos_tok; }
    const std::string & eos_token() const { return eos_tok; }

    chat_template_caps original_caps() const {
        return caps;
    }
};

struct common_chat_msg {
    std::string                               role;
    std::string                               content;
    std::vector<common_chat_msg_content_part> content_parts;
    std::vector<common_chat_tool_call>        tool_calls;
    std::string                               reasoning_content;
    std::string                               tool_name;
    std::string                               tool_call_id;
    // non-OpenAI message keys as a JSON object string, only for templates that read them (DeepSeek V4.1)
    std::string                               extra_json;

    common_json to_json_oaicompat(bool concat_typed_text = false) const;

    std::string render_content(const std::string & delimiter = "\n\n") const;

    bool empty() const {
        return content.empty() && content_parts.empty() && tool_calls.empty() && reasoning_content.empty() &&
               tool_name.empty() && tool_call_id.empty();
    }

    bool contains_media() const {
        for (const auto & part : content_parts) {
            if (part.type == "media_marker") {
                return true;
            }
        }
        return false;
    }

    void set_tool_call_ids(std::vector<std::string> &           ids_cache,
                           const std::function<std::string()> & gen_tool_call_id) {
        for (auto i = 0u; i < tool_calls.size(); i++) {
            if (ids_cache.size() <= i) {
                auto id = tool_calls[i].id;
                if (id.empty()) {
                    id = gen_tool_call_id();
                }
                ids_cache.push_back(id);
            }
            tool_calls[i].id = ids_cache[i];
        }
    }

    bool operator==(const common_chat_msg & other) const {
        return role == other.role && content == other.content && content_parts == other.content_parts &&
               tool_calls == other.tool_calls && reasoning_content == other.reasoning_content &&
               tool_name == other.tool_name && tool_call_id == other.tool_call_id;
    }

    bool operator!=(const common_chat_msg & other) const { return !(*this == other); }
};

struct common_chat_msg_diff {
    std::string           reasoning_content_delta;
    std::string           content_delta;
    size_t                tool_call_index = std::string::npos;
    common_chat_tool_call tool_call_delta;

    static std::vector<common_chat_msg_diff> compute_diffs(const common_chat_msg & msg_prv,
                                                           const common_chat_msg & msg_new);

    bool operator==(const common_chat_msg_diff & other) const {
        return content_delta == other.content_delta && tool_call_index == other.tool_call_index &&
               tool_call_delta == other.tool_call_delta;
    }
};

enum common_chat_role {
    COMMON_CHAT_ROLE_UNKNOWN,
    COMMON_CHAT_ROLE_SYSTEM,
    COMMON_CHAT_ROLE_ASSISTANT,
    COMMON_CHAT_ROLE_USER,
    COMMON_CHAT_ROLE_TOOL
};

common_chat_role common_chat_role_from_string(const std::string & role);
const char *     common_chat_role_to_string(common_chat_role role);

struct common_chat_msg_span {
    common_chat_role role = COMMON_CHAT_ROLE_UNKNOWN;
    std::size_t pos = 0;
    std::size_t len = 0;

    bool valid() const {
        return role != COMMON_CHAT_ROLE_UNKNOWN;
    }
};

struct common_chat_msg_spans {
    std::vector<common_chat_msg_span> spans;

    void add(common_chat_role role, size_t pos, size_t len) {
        spans.push_back({ role, pos, len });
    }

    bool is_user_start(int32_t pos) const {
        for (auto it = spans.begin(); it != spans.end(); ++it) {
            if (it->role == COMMON_CHAT_ROLE_USER && pos == (int32_t) it->pos) {
                return true;
            }
        }
        return false;
    }

    int32_t last_user_message_pos() const {
        for (auto it = spans.rbegin(); it != spans.rend(); ++it) {
            if (it->role == COMMON_CHAT_ROLE_USER) {
                return (int32_t) it->pos;
            }
        }
        return -1;
    }
};

struct common_chat_msg_delimiter {
    common_chat_role role = COMMON_CHAT_ROLE_UNKNOWN;
    std::string      delimiter;
    llama_tokens     tokens = {};
};

struct common_chat_msg_delimiters {
    std::vector<common_chat_msg_delimiter> delimiters;

    common_chat_msg_delimiters() = default;
    common_chat_msg_delimiters(std::initializer_list<common_chat_msg_delimiter> delims) : delimiters(delims) {}

    void add(common_chat_role role, const std::string & delimiter) {
        delimiters.push_back({ role, delimiter });
    }

    void tokenize(const llama_vocab * vocab);

    // split tokens into message spans. skips maps a start index to a length of a region to jump over without matching
    common_chat_msg_spans split(const llama_tokens & tokens, const std::map<size_t, size_t> & skips = {}) const;
};

struct common_chat_tool {
    std::string name;
    std::string description;
    std::string parameters;

    // withheld from the system prompt, a tool_reference reveals it later in the conversation
    bool defer_loading = false;
};

enum common_chat_tool_choice_mode {
    COMMON_CHAT_TOOL_CHOICE_AUTO,
    COMMON_CHAT_TOOL_CHOICE_REQUIRED,
    COMMON_CHAT_TOOL_CHOICE_NONE,
};

struct common_chat_tool_choice {
    common_chat_tool_choice_mode mode = COMMON_CHAT_TOOL_CHOICE_AUTO;

    // Names of the tools the model may call, every tool when empty.
    std::vector<std::string> allowed;

    common_chat_tool_choice() = default;
    common_chat_tool_choice(common_chat_tool_choice_mode mode) : mode(mode) {}

    bool operator==(common_chat_tool_choice_mode other) const { return mode == other; }
    bool operator!=(common_chat_tool_choice_mode other) const { return mode != other; }

    bool allows(const std::string & name) const;

    std::string prompt_hint() const;
    void apply_prompt_hint(common_json & messages) const;

    bool is_auto() const { return mode == COMMON_CHAT_TOOL_CHOICE_AUTO; }
    bool is_required() const { return mode == COMMON_CHAT_TOOL_CHOICE_REQUIRED; }
    bool is_none() const { return mode == COMMON_CHAT_TOOL_CHOICE_NONE; }
};

// Keep the original tool indices when restricting the parser's tool set.
void common_chat_foreach_tool(const common_json & tools, const common_chat_tool_choice & tool_choice,
                              const std::function<void(size_t, const common_json &)> & fn);

// Continuation method provided via `continue_final_message`
enum common_chat_continuation {
    COMMON_CHAT_CONTINUATION_NONE,
    COMMON_CHAT_CONTINUATION_AUTO,
    COMMON_CHAT_CONTINUATION_REASONING,
    COMMON_CHAT_CONTINUATION_CONTENT,
};

struct common_chat_templates_inputs {
    std::vector<common_chat_msg>          messages;
    std::string                           grammar;
    std::string                           json_schema;
    bool                                  add_generation_prompt  = true;
    common_chat_continuation              continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
    bool                                  use_jinja              = true;
    // Parameters below only supported when use_jinja is true
    std::vector<common_chat_tool>         tools;
    common_chat_tool_choice               tool_choice         = COMMON_CHAT_TOOL_CHOICE_AUTO;
    bool                                  prompt_hints        = true;
    bool                                  parallel_tool_calls = false;
    common_reasoning_format               reasoning_format    = COMMON_REASONING_FORMAT_NONE; // TODO: refactor this to "bool enable_thinking"
    bool                                  enable_thinking     = true;
    std::chrono::system_clock::time_point now                 = std::chrono::system_clock::now();
    std::map<std::string, std::string>    chat_template_kwargs;
    bool                                  add_bos = false;
    bool                                  add_eos = false;
    bool                                  force_pure_content = false;
};

// marks of common_chat_prompt_part, bit 0 is the same as jinja::MARK_INPUT
constexpr uint32_t COMMON_CHAT_MARK_INPUT = 1u << 0; // from user input, special tokens inside must not be parsed
constexpr uint32_t COMMON_CHAT_MARK_MEDIA = 1u << 1; // one or more media markers from media_marker content parts

struct common_chat_prompt_part {
    std::string text;
    uint32_t    mark = 0; // 0 means template text

    bool is_input() const { return mark != 0; }
    bool is_media() const { return (mark & COMMON_CHAT_MARK_MEDIA) != 0; }
};

// rendered chat template, split into template parts and user input parts
struct common_chat_prompt {
    std::vector<common_chat_prompt_part> parts;

    common_chat_prompt() = default;

    // single part of template text
    explicit common_chat_prompt(std::string text) { parts.push_back({std::move(text), 0}); }

    std::string str() const;

    void append(const std::string & text, uint32_t mark = 0);

    // replace the last occurrence of `from`, user input parts are skipped
    void replace_last(const std::string & from, const std::string & to);
};

struct common_chat_input {
    std::string              text;
    std::vector<llama_token> tokens;

    common_chat_input() = default;

    // plain text, with no tokens
    explicit common_chat_input(std::string text) : text(std::move(text)), tokens(this->text.size(), LLAMA_TOKEN_NULL) {}

    size_t size() const { return text.size(); }
    bool empty() const { return text.empty(); }

    void append(const std::string & piece, llama_token token);
    void append(const common_chat_input & chunk);

    void prepend(const std::string & prefix);
    void prepend(const common_chat_input & prefix);

    void truncate(size_t pos);

    common_chat_input substr(size_t pos, size_t n = std::string::npos) const;
};

common_chat_input common_chat_input_tokenize(const llama_vocab * vocab, const std::string & text);

class common_chat_parser {
  public:
    common_chat_parser() { result.role = "assistant"; }
    virtual ~common_chat_parser() = default;

    virtual std::unique_ptr<common_chat_parser> clone() const = 0;

    // Underlying PEG arena when backed by a PEG grammar, or nullptr.
    virtual const common_peg_arena * peg_arena() const { return nullptr; }

    void set_debug(bool enabled) { debug = enabled; }
    void set_generation_prompt(common_chat_input prefix);
    void set_dialect(std::string name) { dialect_name = std::move(name); }

    const std::string &     dialect() const { return dialect_name; }
    const common_chat_msg & msg()     const { return result; }

    const common_chat_msg & feed(const common_chat_input & chunk);
    const common_chat_msg & finish(const common_chat_input & chunk = {});

  protected:
    virtual common_chat_msg parse(const common_chat_input & input, bool is_partial) const = 0;

    std::string       dialect_name;
    common_chat_input input;
    common_chat_msg   result;
    bool              started  = false;
    bool              finished = false;
    bool              debug    = false;
};

// Check if the template supplied via "--chat-template" is supported or not. Returns true if it's valid
bool common_chat_verify_template(const std::string & tmpl, bool use_jinja);

void common_chat_templates_free(struct common_chat_templates * tmpls);

struct common_chat_templates_deleter {
    void operator()(common_chat_templates * tmpls) { common_chat_templates_free(tmpls); }
};

typedef std::unique_ptr<struct common_chat_templates, common_chat_templates_deleter> common_chat_templates_ptr;

common_chat_templates_ptr common_chat_templates_init(const struct llama_model * model,
                                                     const std::string &        chat_template_override,
                                                     const std::string &        bos_token_override = "",
                                                     const std::string &        eos_token_override = "");

// override special tokens for testing
void        common_chat_templates_set_specials(struct common_chat_templates * tmpls, common_peg_tokens specials);

bool        common_chat_templates_was_explicit(const struct common_chat_templates * tmpls);
std::string common_chat_templates_source(const struct common_chat_templates * tmpls, const std::string & variant = "");

common_chat_session common_chat_templates_apply(const struct common_chat_templates *        tmpls,
                                                const struct common_chat_templates_inputs & inputs);

// Format single message, while taking into account the position of that message in chat history
std::string common_chat_format_single(const struct common_chat_templates * tmpls,
                                      const std::vector<common_chat_msg> & past_msg,
                                      const common_chat_msg &              new_msg,
                                      bool                                 add_ass,
                                      bool                                 use_jinja);

// Returns an example of formatted chat
std::string common_chat_format_example(const struct common_chat_templates *       tmpls,
                                       bool                                       use_jinja,
                                       const std::map<std::string, std::string> & chat_template_kwargs);

struct common_chat_session_params {
    bool echo  = false; // include the assistant prefill in the output when continuing a message
    bool debug = false; // enable debug output for the PEG parser

    std::string media_marker; // text of the media_marker parts in the messages, kept for the caller

    // tokenize the generation prompt when there is no vocab for testing
    std::function<common_chat_input(const std::string &)> tokenize;
};

class common_chat_session {
  public:
    common_chat_session();
    common_chat_session(const common_chat_session & other);
    common_chat_session & operator=(const common_chat_session & other);
    common_chat_session(common_chat_session &&) noexcept = default;
    common_chat_session & operator=(common_chat_session &&) noexcept = default;
    ~common_chat_session() = default;

    common_chat_session(const common_chat_templates *        tmpls,
                        const llama_vocab *                  vocab,
                        const common_chat_templates_inputs & inputs,
                        const common_chat_session_params &   params = {});

    const common_chat_prompt & prompt()       const { return prompt_parts; }
    const std::string &        dialect()      const { return parser_->dialect(); }
    const common_chat_msg &    msg()          const { return parser_->msg(); }
    const common_chat_parser & parser()       const { return *parser_; }
    const std::string &        media_marker() const { return media_marker_text; }

    const std::string &                         grammar()            const { return grammar_text; }
    bool                                        grammar_lazy()       const { return grammar_lazy_; }
    const std::vector<common_grammar_trigger> & grammar_triggers()   const { return grammar_triggers_; }
    const std::vector<std::string> &            preserved_tokens()   const { return preserved_token_strings; }
    const std::string &                         generation_prompt()  const { return generation_prompt_text; }
    bool                                        supports_thinking()  const { return supports_thinking_; }
    const std::string &                         thinking_start_tag() const { return thinking_start; }
    const std::vector<std::string> &            thinking_end_tags()  const { return thinking_ends; }
    const std::vector<std::string> &            additional_stops()   const { return stops; }

    const common_chat_msg_delimiters & message_delimiters() const { return delimiters; }

    void set_dialect(std::string name);
    void set_prompt(common_chat_prompt prompt)                          { prompt_parts = std::move(prompt); }
    void append_prompt(const std::string & text, uint32_t mark = 0)     { prompt_parts.append(text, mark); }
    void set_grammar(std::string grammar)                               { grammar_text = std::move(grammar); }
    void set_grammar_lazy(bool lazy)                                    { grammar_lazy_ = lazy; }
    void set_grammar_triggers(std::vector<common_grammar_trigger> trgs) { grammar_triggers_ = std::move(trgs); }
    void add_grammar_trigger(common_grammar_trigger trg)                { grammar_triggers_.push_back(std::move(trg)); }
    void set_preserved_tokens(std::vector<std::string> tokens)          { preserved_token_strings = std::move(tokens); }
    void add_preserved_token(std::string token)                         { preserved_token_strings.push_back(std::move(token)); }
    void add_preserved_tokens(std::initializer_list<std::string> toks)  { preserved_token_strings.insert(preserved_token_strings.end(), toks.begin(), toks.end()); }
    void set_additional_stops(std::vector<std::string> extra_stops)     { stops = std::move(extra_stops); }
    void set_generation_prompt(std::string gen_prompt)                  { generation_prompt_text = std::move(gen_prompt); }
    void set_supports_thinking(bool supports)                           { supports_thinking_ = supports; }
    void set_thinking_start_tag(std::string tag)                        { thinking_start = std::move(tag); }
    void set_thinking_end_tags(std::vector<std::string> tags)           { thinking_ends = std::move(tags); }
    void add_thinking_end_tag(std::string tag)                          { thinking_ends.push_back(std::move(tag)); }
    void set_message_delimiters(common_chat_msg_delimiters delims)      { delimiters = std::move(delims); }
    void set_parser(std::unique_ptr<common_chat_parser> parser);

    void mark_continuation(const common_chat_msg & msg);

    void apply_sampling(common_params_sampling & sampling) const;

    bool has_template() const { return templated; }

    const common_chat_msg & feed(const common_chat_input & chunk);

    const common_chat_msg & finish(const common_chat_input & chunk = {});

  private:
    common_chat_prompt                  prompt_parts;
    std::string                         grammar_text;
    bool                                grammar_lazy_ = false;
    std::vector<common_grammar_trigger> grammar_triggers_;
    std::vector<std::string>            preserved_token_strings;
    std::set<llama_token>               preserved_token_ids;
    std::vector<std::string>            stops;
    std::string                         generation_prompt_text;
    bool                                supports_thinking_ = false;
    std::string                         thinking_start;
    std::vector<std::string>            thinking_ends;
    std::string                         media_marker_text;

    std::unique_ptr<common_chat_parser> parser_;
    common_chat_msg_delimiters          delimiters;
    bool                                templated = false;
};

// used by arg and server
const char *            common_reasoning_format_name(common_reasoning_format format);
common_reasoning_format common_reasoning_format_from_name(const std::string & format);

common_chat_tool_choice common_chat_tool_choice_parse_oaicompat(const common_json & tool_choice, const std::vector<common_chat_tool> & tools);

bool common_chat_templates_support_enable_thinking(const common_chat_templates * chat_templates);

// Parses a JSON array of messages in OpenAI's chat completion API format.
std::vector<common_chat_msg> common_chat_msgs_parse_oaicompat(const common_json & messages);

std::vector<common_chat_tool> common_chat_tools_parse_oaicompat(const common_json & tools);

common_chat_continuation common_chat_continuation_parse(const common_json & value);

// DEPRECATED: only used in tests
common_json common_chat_msgs_to_json_oaicompat(const std::vector<common_chat_msg> & msgs, bool concat_typed_text = false);

common_json common_chat_tools_to_json_oaicompat(const std::vector<common_chat_tool> & tools);

// The parameters schema of a function tool. A tool without parameters, or with an empty {}, takes zero arguments.
common_json common_chat_tool_parameters(const common_json & function);

// get template caps, useful for reporting to server /props endpoint
common_json common_chat_templates_get_caps(const common_chat_templates * chat_templates);

common_chat_prompt common_chat_template_direct_apply(
    const common_chat_template & tmpl,
    const autoparser::generation_params & inputs);

std::string common_chat_template_generation_prompt(
    const common_chat_template &          tmpl,
    const autoparser::generation_params & inputs);


// specialized per-task preset
struct common_chat_prompt_preset {
    std::string system;
    std::string user;
    bool has_language       = false; // the preset already handles the language, do not append it
    bool has_context        = false; // the preset already handles the context, use preset.user
    bool media_first        = false; // the media goes before the user text
    bool needs_audio_length = false; // the user text depends on the audio length, call again with it
    std::string assistant_prefix;    // start of the assistant turn, put in the prompt
};

// audio_length: in seconds, 0 if unknown
// context: extra info from the user (e.g. names, hotwords), only used by some presets, see has_context
common_chat_prompt_preset common_chat_get_asr_prompt(const common_chat_templates * chat_templates, const std::string & language = "",
                                                     double audio_length = 0.0, const std::string & context = "");

// prompt of the model's "tts" chat template for the text to speak, empty if the model has none
// language and voice are optional, the template defines their defaults
// g2p (optional): the letter-to-sound model of the template's tts_g2p(), e.g. mtmd_gen_audio_g2p()
std::string common_chat_get_tts_prompt(const common_chat_templates * chat_templates, const std::string & text,
                                       const std::string & language = "", const std::string & voice = "",
                                       const std::function<std::string(const std::string & word)> & g2p = nullptr);

// system prompt line for the speech language and voice (e.g. LFM3-Audio), empty if not used
std::string common_chat_get_speech_system_prompt(const common_chat_templates * chat_templates,
                                                 const std::string & language, const std::string & voice);
