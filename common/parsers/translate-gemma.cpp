#include "parsers.h"
#include "log.h"

// TranslateGemma does not support tools or reasoning, it only needs user messages in its own content schema
namespace {

struct translate_gemma_dialect final : common_chat_dialect {
    const char * name() const override { return "TranslateGemma"; }

    common_chat_session init(
            const common_chat_template & tmpl,
            const autoparser::generation_params & inputs) const override;
};

common_chat_session translate_gemma_dialect::init(
        const common_chat_template & tmpl,
        const autoparser::generation_params & inputs) const {

    common_chat_session session;

    // default to chat_template_kwargs, or en-GB if not specified
    std::string src_lang = inputs.extra_context.value("source_lang_code", "en-GB");
    std::string tgt_lang = inputs.extra_context.value("target_lang_code", "en-GB");
    for (const char * key : { "source_lang_code", "target_lang_code" }) {
        if (!inputs.extra_context.contains(key)) {
            LOG_WRN("TranslateGemma: %s not set in chat_template_kwargs, defaulting to en-GB\n", key);
        }
    }

    json messages = inputs.messages;
    for (auto & message : messages) {
        if (message.value("role", "") != "user") {
            continue;
        }
        std::string text;
        const auto & content = message.contains("content") ? message.at("content") : json();
        if (content.is_string()) {
            text = content.get<std::string>();
        } else if (content.is_array()) {
            for (const auto & part : content) {
                if (!text.empty()) {
                    text += "\n";
                }
                text += part.value("text", "");
            }
        }
        message["content"] = json::array({
            json{
                {"type", "text"},
                {"text", text},
                {"source_lang_code", src_lang},
                {"target_lang_code", tgt_lang},
            }
        });
    }

    common_chat_prompt prompt = common_chat_template_direct_apply_impl(tmpl, inputs, messages);
    std::string gen_prompt = common_chat_template_generation_prompt_impl(tmpl, inputs, messages);
    session.set_supports_thinking(false);

    if (inputs.has_continuation()) {
        gen_prompt = "<start_of_turn>model\n" + inputs.continue_msg.render_content();
        prompt.append(gen_prompt);
    }

    session.set_prompt(std::move(prompt));
    session.set_generation_prompt(gen_prompt);

    auto arena = build_chat_peg_parser([&](common_chat_peg_builder & p) {
        return p.literal(gen_prompt) << p.content(p.rest());
    });

    session.set_parser(std::make_unique<common_chat_peg_parser>(std::move(arena)));

    return session;
}

} // namespace

std::unique_ptr<common_chat_dialect> common_chat_dialect_translate_gemma(const common_chat_template & tmpl) {
    const auto & src = tmpl.source();
    // TranslateGemma - user content must follow a custom schema with language codes
    if (src.find("[source_lang_code]") != std::string::npos &&
        src.find("[target_lang_code]") != std::string::npos) {
        return std::make_unique<translate_gemma_dialect>();
    }
    return nullptr;
}
