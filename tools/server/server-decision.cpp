#include "server-decision.h"

#include "chat-auto-parser.h"
#include "../../src/llama-ext.h" // staging API: llama_pool_span_type

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <stdexcept>

static const char * decision_question_type_name(server_decision_question_type type) {
    switch (type) {
        case SERVER_DECISION_QUESTION_CHOICE: return "choice";
        case SERVER_DECISION_QUESTION_SCORE:  return "score";
        case SERVER_DECISION_QUESTION_NOUL:   return "noul";
        case SERVER_DECISION_QUESTION_NUMBER: return "number";
        case SERVER_DECISION_QUESTION_BOX:    return "box";
        case SERVER_DECISION_QUESTION_BOXES:  return "boxes";
        case SERVER_DECISION_QUESTION_READ:   return "read";
    }
    return "";
}

// lev reads noul from a rating scale: 0 = certainly no, 8 = certainly yes
static const size_t DECISION_LEV_N_RATINGS = 9;

// h2o-lightning follows serve_config.json and h2o_lightning_shim.py of the model repo
// a longer state keeps its head and its tail
static const size_t DECISION_H2O_MAX_STATE_TOKENS = 32000;

// the recursive functions of this file walk request JSON, a deeper value would overflow the stack
static const int RECURSIVE_LIMIT = 128;

// lfm3-d1 prompt
static const std::string D1_HEAD      = "<|startoftext|><|im_start|>user\n";
static const std::string D1_HEADER    = "QUESTION:\n";
static const std::string D1_ASSISTANT = "<|im_end|>\n<|im_start|>assistant\n";

// lfm3-d1: a number question has at most this many values (d1 prompt.py Estimate)
static const size_t D1_MAX_VALUES = 128;
// lfm3-d1: a boxes question reads this many instances at most (d1 box.py INSTANCES, prompt 1)
static const size_t D1_BOX_INSTANCES = 16;
// lfm3-d1: the calibration tables of the typed answers (d1 calibration.json)
static const char * const D1_CALIBRATION_TABLES[] = { "found:text", "found:number", "found:date", "found:box", "box", "estimate", "multiple", "found:boxes", "boxes" };

// python bool() of a JSON value
static bool decision_is_truthy(const json & val) {
    return !(val.is_null() || (val.is_boolean() && !val.get<bool>()) || (val.is_number() && val.get<double>() == 0.0) ||
        (val.is_string() && val.get<std::string>().empty()) || ((val.is_array() || val.is_object()) && val.empty()));
}

// lfm3-d1: the questions read at their own slots, with their own answer
static bool decision_is_typed(const server_decision_question & question) {
    return question.multiple || question.type == SERVER_DECISION_QUESTION_NUMBER || question.type == SERVER_DECISION_QUESTION_BOX || question.type == SERVER_DECISION_QUESTION_BOXES ||
        question.type == SERVER_DECISION_QUESTION_READ;
}

// lfm3-d1: the values of a number question, d1 grid.py
static std::vector<double> decision_grid(const server_decision_question & question) {
    const double step = (question.high - question.low) / (question.n_values - 1);
    std::vector<double> values;
    for (size_t i = 0; i + 1 < question.n_values; i++) {
        values.push_back(question.low + i * step);
    }
    values.push_back(question.high);
    return values;
}

// lfm3-d1: the codes a number is read with if its values are not number tokens (d1 prompt.py grid_question)
static server_decision_question decision_grid_question(const server_decision_question & question) {
    server_decision_question out;
    // a score up to 10 values, else a choice
    out.type = question.n_values <= 10 ? SERVER_DECISION_QUESTION_SCORE : SERVER_DECISION_QUESTION_CHOICE;
    for (size_t i = 0; i < question.n_values; i++) {
        out.options.push_back({std::to_string(i), json()});
    }
    return out;
}

static server_decision_question decision_yes_no() {
    server_decision_question out;
    out.type    = SERVER_DECISION_QUESTION_NOUL;
    out.options = {{"true", json()}, {"false", json()}};
    return out;
}

// python math.isclose(a, b, abs_tol=abs_tol)
static bool decision_is_close(double a, double b, double abs_tol) {
    return std::fabs(a - b) <= std::max(1e-9 * std::max(std::fabs(a), std::fabs(b)), abs_tol);
}

// lfm3-d1: a box is read in the one picture of the prompt (d1 runner.py)
static void decision_check_box_media(const std::vector<server_decision_question> & questions, const server_tokens & tokens) {
    const bool has_box = std::any_of(questions.begin(), questions.end(), [](const server_decision_question & q) {
        return q.type == SERVER_DECISION_QUESTION_BOX || q.type == SERVER_DECISION_QUESTION_BOXES;
    });
    if (!has_box) {
        return;
    }
    size_t n_images = 0;
    for (size_t i = 0; i < tokens.size(); i++) {
        if (tokens[i] == LLAMA_TOKEN_NULL) {
            const auto & chunk = tokens.find_chunk(i);
            n_images += mtmd_input_chunk_get_type(chunk.get()) == MTMD_INPUT_CHUNK_TYPE_IMAGE;
            i += mtmd_input_chunk_get_n_tokens(chunk.get()) - 1;
        }
    }
    if (n_images != 1) {
        throw std::invalid_argument(string_format("a box or boxes question reads exactly one picture, this request has %zu", n_images));
    }
}

// lfm3-d1: the number of prompt positions a question is read at
static size_t decision_n_positions(const server_decision_question & question) {
    switch (question.type) {
        case SERVER_DECISION_QUESTION_BOX:   return 5;
        case SERVER_DECISION_QUESTION_BOXES: return 5 * question.n_blocks;
        case SERVER_DECISION_QUESTION_READ:  return 2;
        default:                             return question.multiple ? question.options.size() : 1;
    }
}

static std::string decision_meta_str(const llama_model * model, const std::string & key) {
    char buf[256];
    const int32_t n = llama_model_meta_val_str(model, key.c_str(), buf, sizeof(buf));
    return n < 0 ? "" : std::string(buf);
}

//
// model-specific setup
//

void server_decision_context::init(const llama_model * model) {
    *this = server_decision_context(); // the model can be reloaded

    const common_decision_type model_type = common_get_decision_type(model);
    if (model_type == COMMON_DECISION_TYPE_NONE) {
        return;
    }

    const std::string prefix    = decision_meta_str(model, "general.architecture") + ".decision.";
    const std::string type_name = decision_meta_str(model, prefix + "type");

    vocab = llama_model_get_vocab(model);

    const char * tmpl_src = llama_model_chat_template(model, "systemone");
    if (tmpl_src == nullptr) {
        throw std::runtime_error("decision model has no \"systemone\" template");
    }
    tmpl = std::make_shared<const common_chat_template>(tmpl_src, "", "");

    const std::string prefix_temp = prefix + "temperature.";
    for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
        char key[256];
        char val[64];
        if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix_temp)) {
            continue;
        }
        if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
            continue;
        }
        const float temp = std::strtof(val, nullptr);
        if (temp <= 0.0f) {
            throw std::runtime_error(string_format("invalid decision temperature: %s = %s", key, val));
        }
        temperatures[key + prefix_temp.size()] = temp;
    }

    // "<n_levels>.<level>" -> offset
    const std::string prefix_bias = prefix + "score_bias.";
    for (int32_t i = 0; i < llama_model_meta_count(model); i++) {
        char key[256];
        char val[64];
        if (llama_model_meta_key_by_index(model, i, key, sizeof(key)) < 0 || !string_starts_with(key, prefix_bias)) {
            continue;
        }
        if (llama_model_meta_val_str_by_index(model, i, val, sizeof(val)) < 0) {
            continue;
        }
        const auto parts = string_split<std::string>(key + prefix_bias.size(), '.');
        const size_t n     = parts.size() == 2 ? std::strtoul(parts[0].c_str(), nullptr, 10) : 0;
        const size_t level = parts.size() == 2 ? std::strtoul(parts[1].c_str(), nullptr, 10) : 0;
        if (n < 2 || n > 255 || level >= n) {
            throw std::runtime_error(string_format("invalid decision score bias: %s", key));
        }
        auto & bias = score_bias[n];
        bias.resize(n, 0.0f);
        bias[level] = std::strtof(val, nullptr);
    }

    // lfm3-d1: "<name>" -> [raw, calibrated, raw, calibrated, ...]
    for (const char * name : D1_CALIBRATION_TABLES) {
        const std::vector<float> values = llama_model_decision_calibration(model, name);
        if (values.size() % 2 != 0) {
            throw std::runtime_error(string_format("invalid decision calibration: %s", name));
        }
        for (size_t j = 0; j < values.size(); j += 2) {
            calibration[name].emplace_back(values[j], values[j + 1]);
        }
    }

    if (model_type == COMMON_DECISION_TYPE_OPENJEV) {
        // one letter per option, each must be a single token
        const std::string letters = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz";
        for (const char c : letters) {
            const auto toks = common_tokenize(vocab, std::string(1, c), false, false);
            if (toks.size() != 1) {
                throw std::runtime_error(string_format("decision label '%c' is not a single token", c));
            }
            labels.push_back(toks[0]);
        }
        n_options_max   = labels.size();
        noul_true_first = true;
    } else if (model_type == COMMON_DECISION_TYPE_LEV || model_type == COMMON_DECISION_TYPE_GRANITE_SWITCH || model_type == COMMON_DECISION_TYPE_NIMBLE || model_type == COMMON_DECISION_TYPE_PPLX_DECIDER || model_type == COMMON_DECISION_TYPE_VLLM_D3) {
        // label codes are A..Z then AA..ZZ, only the ones that are a single token are used
        std::vector<std::string> codes;
        for (char a = 'A'; a <= 'Z'; a++) {
            codes.push_back(std::string(1, a));
        }
        for (char a = 'A'; a <= 'Z'; a++) {
            for (char b = 'A'; b <= 'Z'; b++) {
                codes.push_back(std::string{a, b});
            }
        }
        for (const auto & code : codes) {
            const auto toks = common_tokenize(vocab, code, false, false);
            if (toks.size() == 1 && labels.size() < 255) {
                labels.push_back(toks[0]);
                label_texts.push_back(code);
            }
        }
        n_options_max = labels.size();
        if (model_type == COMMON_DECISION_TYPE_VLLM_D3) {
            canonical_legend = true;
        }
        if (model_type == COMMON_DECISION_TYPE_GRANITE_SWITCH) {
            noul_true_first = true;
        }
    } else if (model_type == COMMON_DECISION_TYPE_KEV) {
        // the hidden state of an option is read at the token that ends it
        const auto toks = common_tokenize(vocab, "<|box_end|>", false, true);
        if (toks.size() != 1) {
            throw std::runtime_error("decision model has no <|box_end|> token");
        }
        token_marker  = toks[0];
        n_options_max = 255;
    } else if (model_type == COMMON_DECISION_TYPE_LAYA) {
        token_marker = llama_vocab_mask(vocab);
        token_sep    = llama_vocab_sep(vocab);
        if (token_marker == LLAMA_TOKEN_NULL || token_sep == LLAMA_TOKEN_NULL) {
            throw std::runtime_error("decision model has no mask or sep token");
        }
        text_marker = common_token_to_piece(vocab, token_marker, true);

        const std::string val = decision_meta_str(model, prefix + "max_head_tokens");
        max_head_tokens = std::strtoul(val.c_str(), nullptr, 10);
        if (max_head_tokens == 0) {
            throw std::runtime_error("decision model has no valid max_head_tokens");
        }
        n_options_max = 255;
    } else if (model_type == COMMON_DECISION_TYPE_CLEF || model_type == COMMON_DECISION_TYPE_CLEF_OMNI) {
        n_options_max   = 255;
        noul_true_first = true;
        choice_sorted   = true;
    } else if (model_type == COMMON_DECISION_TYPE_VLLM_DECISION2) {
        n_options_max       = 255;
        noul_criteria_order = true;
        strict_payload      = true;
        canonical_legend    = true;
    } else if (model_type == COMMON_DECISION_TYPE_LFM2_D1 || model_type == COMMON_DECISION_TYPE_LFM3_D1 || model_type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) {
        n_options_max   = 255;
        noul_true_first = true;
        if (model_type != COMMON_DECISION_TYPE_LFM2_D1) {
            // the texts of the special tokens are broken in the input
            init_quoted_spellings(LLAMA_TOKEN_ATTR_CONTROL, 2);
        }
    } else if (model_type == COMMON_DECISION_TYPE_LFM2_D1_OMNI) {
        token_marker = llama_vocab_mask(vocab);
        if (token_marker == LLAMA_TOKEN_NULL) {
            throw std::runtime_error("decision model has no mask token");
        }
        n_options_max = 255;
    } else if (model_type == COMMON_DECISION_TYPE_H2O_LIGHTNING || model_type == COMMON_DECISION_TYPE_NEMOTRON_DECISION) {
        // the answer is read at the token of a label, its text is given to the template
        for (uint32_t i = 0; llama_model_decision_label(model, i) != nullptr; i++) {
            const std::string text = llama_model_decision_label(model, i);
            const auto toks = common_tokenize(vocab, text, false, false);
            if (toks.size() != 1 || std::find(labels.begin(), labels.end(), toks[0]) != labels.end()) {
                throw std::runtime_error(string_format("decision label \"%s\" is not a single distinct token", text.c_str()));
            }
            labels.push_back(toks[0]);
            label_texts.push_back(text);
        }
        if (labels.empty()) {
            throw std::runtime_error("decision model has no labels");
        }
        n_options_max = labels.size();
        if (model_type == COMMON_DECISION_TYPE_H2O_LIGHTNING) {
            init_quoted_spellings(LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_USER_DEFINED, 1);
            noul_true_first = true;
        } else {
            max_input_tokens = llama_model_n_ctx_train(model);
            token_marker = llama_vocab_mask(vocab);
            if (token_marker == LLAMA_TOKEN_NULL || labels.size() < 2) {
                throw std::runtime_error("decision model requires a mask token and at least two labels");
            }
            const std::string state_end = decision_meta_str(model, prefix + "state_end_token_id");
            if (!state_end.empty()) {
                token_sep = std::stoi(state_end);
                if (token_sep < 0 || token_sep >= llama_vocab_n_tokens(vocab) || token_sep == token_marker) {
                    throw std::runtime_error("invalid decision state-end token");
                }
            }
        }
    } else if (model_type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        // the classes come from the GGUF classifier labels, the request API is binary: [inconsistent, consistent]
        const uint32_t n_classes = llama_model_n_cls_out(model);
        if (n_classes != 2 || llama_model_n_embd_out(model) != (int32_t) n_classes) {
            throw std::runtime_error(string_format("decision model must have 2 classifier labels and output one score per class, got %u labels and %d scores",
                n_classes, llama_model_n_embd_out(model)));
        }
        n_options_max = n_classes;
        choice_sorted = true;
    } else {
        throw std::runtime_error("unsupported decision model type: " + type_name);
    }
    type = model_type;

    if (is_lfm3_d1()) {
        // the template has no typed questions: they are written after the instructions of a noul question
        server_decision_question noul;
        noul.type         = SERVER_DECISION_QUESTION_NOUL;
        noul.instructions = "";
        noul.options      = {{"true", json()}, {"false", json()}};
        const std::string lone = render(json(), {}, noul, 0, 0);
        const size_t pos_lead = lone.rfind(D1_ASSISTANT);
        if (!string_starts_with(lone, D1_HEAD) || pos_lead == std::string::npos) {
            throw std::runtime_error("unexpected layout of the decision prompt");
        }
        d1_noul_tail = lone.substr(D1_HEAD.size());
        d1_lead      = lone.substr(pos_lead + D1_ASSISTANT.size());

        // a box edge is read in thousandths of the picture as number tokens, else on 128 codes (d1 box.py edge_grid)
        d1_edge_grid.low      = 0.0;
        d1_edge_grid.high     = 0.999;
        d1_edge_grid.n_values = 1000;
        if (!d1_number_groups(d1_edge_grid, d1_edge_groups, 1000.0)) {
            d1_edge_grid.high     = 1.0;
            d1_edge_grid.n_values = 128;
            try {
                d1_labels(decision_grid_question(d1_edge_grid), d1_edge_codes, d1_edge_groups);
            } catch (const std::exception &) {
                d1_edge_groups.clear();
            }
        }
    }

    SRV_INF("decision model type: %s\n", type_name.c_str());
}

void server_decision_context::init_quoted_spellings(uint32_t attrs, size_t min_size) {
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); id++) {
        if (llama_vocab_get_attr(vocab, id) & attrs) {
            const std::string text = llama_vocab_get_text(vocab, id);
            if (text.size() >= min_size) {
                quoted_spellings.push_back(text);
            }
        }
    }
    std::stable_sort(quoted_spellings.begin(), quoted_spellings.end(), [](const std::string & a, const std::string & b) {
        return a.size() > b.size();
    });
    for (const auto & spelling : quoted_spellings) {
        if (quoted_first.find(spelling[0]) == std::string::npos) {
            quoted_first += spelling[0];
        }
    }
}

//
// request parsing
//

// lfm3-d1-omni: a spoken question, its instructions are an input_audio part
static bool decision_is_spoken(const json & instructions) {
    return instructions.is_object() && json_value(instructions, "type", std::string()) == "input_audio";
}

static bool decision_is_payload(const json & val) {
    return val.is_string() || val.is_object() || val.is_array();
}

std::vector<server_decision_question> server_decision_context::parse_questions(const json & body, bool support_audio_input) const {
    const bool is_nemotron = type == COMMON_DECISION_TYPE_NEMOTRON_DECISION;
    // lfm2-d1, lfm2-d1-omni, lfm3-d1 and vllm-d3 accept a null state, for example to ask about images only
    const bool null_state = type == COMMON_DECISION_TYPE_LFM2_D1 || type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || type == COMMON_DECISION_TYPE_VLLM_D3 || type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI;
    if (!body.contains("state") || (body.at("state").is_null() && !null_state && !is_nemotron)) {
        throw std::invalid_argument("\"state\" must be provided");
    }
    if (strict_payload && !decision_is_payload(body.at("state"))) {
        throw std::invalid_argument("\"state\" must be text, an object or an array");
    }
    if (!body.contains("questions") || !body.at("questions").is_object() || body.at("questions").empty()) {
        throw std::invalid_argument("\"questions\" must be a non-empty object");
    }
    if (type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV && body.at("questions").size() != 1) {
        throw std::invalid_argument("this model answers exactly one question");
    }
    if (is_nemotron && body.at("questions").size() > 512) {
        throw std::invalid_argument("this model supports at most 512 questions");
    }

    std::vector<server_decision_question> questions;
    for (const auto & [id, q] : body.at("questions").items()) {
        auto err = [&id = id](const std::string & msg) {
            return std::invalid_argument("questions." + id + ": " + msg);
        };
        if (!q.is_object()) {
            throw err("must be an object");
        }
        if (is_nemotron) {
            if (id.empty() || !q.contains("instructions")) {
                throw err("a question name and instructions are required");
            }
            for (const auto & field : q.items()) {
                if (field.key() != "type" && field.key() != "instructions" && field.key() != "criteria") {
                    throw err("unsupported field: " + field.key());
                }
            }
        }
        // the vllm-d3 prompt has a default question
        // h2o-lightning: the instructions can be left out, the template has a default, and the type defaults to choice
        const bool is_h2o = type == COMMON_DECISION_TYPE_H2O_LIGHTNING;
        const json instructions = q.contains("instructions") ? q.at("instructions") : (is_h2o ? json(std::string()) : json());
        // minicpm-ocr-jev answers one fixed question, the prompt is entirely in the template
        const bool is_ocr_jev = type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV;
        if (instructions.is_null() && type != COMMON_DECISION_TYPE_VLLM_D3 && !is_h2o && !is_ocr_jev && !is_nemotron) {
            throw err("\"instructions\" must be provided");
        }
        if (strict_payload && (!decision_is_payload(instructions) || instructions == "")) {
            throw err("\"instructions\" must be non-empty text, an object or an array");
        }
        if (!is_nemotron && (type != COMMON_DECISION_TYPE_LFM3_D1_OMNI || !support_audio_input) && decision_is_spoken(instructions)) {
            throw err("spoken instructions are only supported by lfm3-d1-omni with audio input");
        }

        server_decision_question question;
        question.id           = id;
        question.instructions = instructions;

        const std::string type_name = json_value(q, "type", std::string(is_h2o ? "choice" : ""));
        const json        criteria  = q.contains("criteria") ? q.at("criteria") : json();

        // lfm3-d1: the typed questions of d1 prompt.py
        const json multiple = q.contains("multiple") ? q.at("multiple") : json(false);
        if (!multiple.is_boolean()) {
            throw err("\"multiple\" must be a boolean");
        }
        if (multiple.get<bool>() && (type_name != "choice" || !is_lfm3_d1())) {
            throw err("\"multiple\" is only supported for a choice question of lfm3-d1 and lfm3-d1-omni");
        }
        question.multiple = multiple.get<bool>();
        if (q.contains("step") && !q.contains("range")) {
            throw err("\"step\" needs a \"range\"");
        }
        if (q.contains("range") && (type_name != "number" || !is_lfm3_d1())) {
            throw err("\"range\" is only supported for a number question of lfm3-d1 and lfm3-d1-omni");
        }
        if (q.contains("max") && (type_name != "boxes" || !is_lfm3_d1())) {
            throw err("\"max\" is only supported for a boxes question of lfm3-d1 and lfm3-d1-omni");
        }

        if (type_name == "choice") {
            question.type = SERVER_DECISION_QUESTION_CHOICE;
            if (!criteria.is_object() || criteria.empty()) {
                throw err("\"criteria\" must be a non-empty object");
            }
            for (const auto & [key, description] : criteria.items()) {
                if (is_nemotron && key.empty()) {
                    throw err("option keys must be non-empty");
                }
                if (strict_payload && (key.empty() || !(description.is_null() || decision_is_payload(description)))) {
                    throw err("option keys must be non-empty, descriptions must be null, text, an object or an array");
                }
                question.options.push_back({key, description});
            }
            if ((strict_payload || is_nemotron) && question.options.size() < 2) {
                throw err("\"criteria\" must have at least 2 options");
            }
            if (choice_sorted) {
                std::sort(question.options.begin(), question.options.end(), [](const auto & a, const auto & b) {
                    return a.key < b.key;
                });
            }
        } else if (type_name == "score") {
            question.type = SERVER_DECISION_QUESTION_SCORE;
            // h2o-lightning: from 1 level, the maximum is n_options_max
            if (is_h2o && (!criteria.is_array() || criteria.empty())) {
                throw err("\"criteria\" must be a non-empty array");
            }
            const size_t max_levels = is_nemotron ? n_options_max : 10;
            if (!is_h2o && (!criteria.is_array() || criteria.size() < 2 || criteria.size() > max_levels)) {
                throw err(string_format("\"criteria\" must be an array of 2 to %zu levels", max_levels));
            }
            for (size_t i = 0; i < criteria.size(); i++) {
                if (strict_payload && !decision_is_payload(criteria.at(i))) {
                    throw err("level descriptions must be text, an object or an array");
                }
                question.options.push_back({std::to_string(i), criteria.at(i)});
            }
        } else if (type_name == "noul") {
            question.type = SERVER_DECISION_QUESTION_NOUL;
            if (!criteria.is_null() && !criteria.is_object()) {
                throw err("\"criteria\" must be an object");
            }
            if ((strict_payload || is_nemotron) && criteria.is_object()) {
                for (const auto & [key, description] : criteria.items()) {
                    if ((key != "false" && key != "true") || (strict_payload && !decision_is_payload(description))) {
                        throw err(std::string("\"criteria\" may only describe \"false\" and \"true\"") +
                                  (is_nemotron ? "" : " with text, an object or an array"));
                    }
                }
            }
            for (const char * key : {"false", "true"}) {
                json description;
                if (criteria.is_object() && criteria.contains(key)) {
                    description = criteria.at(key);
                } else if (is_nemotron) {
                    description = std::string(key) == "true" ? "Yes, the condition holds." : "No, the condition does not hold.";
                } else if (criteria.is_object() && (type == COMMON_DECISION_TYPE_LFM2_D1_OMNI || is_h2o)) {
                    // lfm2-d1-omni and h2o-lightning also read the descriptions under "no" and "yes"
                    const char * alias = std::string(key) == "true" ? "yes" : "no";
                    description = criteria.contains(alias) ? criteria.at(alias) : json();
                }
                question.options.push_back({key, description});
            }
            if (noul_true_first || (noul_criteria_order && criteria.is_object() && criteria.size() == 2 && criteria.begin().key() == "true")) {
                std::swap(question.options[0], question.options[1]);
            }
        } else if ((type_name == "text" || type_name == "date" || (type_name == "number" && !q.contains("range"))) && is_lfm3_d1()) {
            // a span of the state, a number without a range is read there too
            question.type      = SERVER_DECISION_QUESTION_READ;
            question.read_type = type_name;
            question.unit      = type_name == "number" && q.contains("unit") ? q.at("unit") : json();
            if (!question.unit.is_null() && !question.unit.is_string()) {
                throw err("\"unit\" must be text");
            }
        } else if (type_name == "number" && is_lfm3_d1()) {
            question.type = SERVER_DECISION_QUESTION_NUMBER;
            const json & range = q.at("range");
            if (!range.is_array() || range.size() != 2 || !range[0].is_number() || !range[1].is_number()) {
                throw err("\"range\" must be [low, high]");
            }
            question.low  = range[0].get<double>();
            question.high = range[1].get<double>();
            if (!std::isfinite(question.high - question.low) || question.low >= question.high) {
                throw err("\"range\" must go from low to high");
            }
            question.n_values = D1_MAX_VALUES;
            if (q.contains("step")) {
                const json & step = q.at("step");
                const double n_steps = step.is_number() ? (question.high - question.low) / step.get<double>() : 0.0;
                // python math.isclose, a finer step is read on the maximum number of values
                if (!step.is_number() || step.get<double>() <= 0.0 || !std::isfinite(n_steps) || std::round(n_steps) < 1.0 ||
                    std::fabs(n_steps - std::round(n_steps)) > 1e-9 * std::max(std::fabs(n_steps), std::fabs(std::round(n_steps)))) {
                    throw err("\"step\" must be above 0 and divide the range");
                }
                question.n_values = (size_t) std::min((double) D1_MAX_VALUES, std::round(n_steps) + 1.0);
            }
            question.unit = q.contains("unit") ? q.at("unit") : json();
            if (!question.unit.is_null() && !question.unit.is_string()) {
                throw err("\"unit\" must be text");
            }
        } else if (type_name == "box" && is_lfm3_d1()) {
            question.type = SERVER_DECISION_QUESTION_BOX;
        } else if (type_name == "boxes" && is_lfm3_d1()) {
            question.type     = SERVER_DECISION_QUESTION_BOXES;
            question.n_blocks = D1_BOX_INSTANCES;
            if (q.contains("max")) {
                const json & max = q.at("max");
                if (!max.is_number_integer() || max.get<int64_t>() < 1 || max.get<int64_t>() > (int64_t) D1_BOX_INSTANCES) {
                    throw err(string_format("\"max\" must be a whole number from 1 to %zu", D1_BOX_INSTANCES));
                }
                question.n_blocks = max.get<int64_t>();
            }
        } else {
            throw err(is_lfm3_d1() ? "\"type\" must be one of: choice, score, noul, text, number, date, box, boxes" : "\"type\" must be one of: choice, score, noul");
        }

        // the classes are fixed: "0" is inconsistent, "1" is consistent
        if (type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
            // the task text is in the template, an instructions from the request would be dropped
            if (!instructions.is_null()) {
                throw err("\"instructions\" is not used by this model, the task is part of its prompt");
            }
            if (question.type == SERVER_DECISION_QUESTION_CHOICE) {
                const auto & opts = question.options;
                if (opts.size() != 2 || opts[0].key != "0" || opts[1].key != "1" || !opts[0].description.is_null() || !opts[1].description.is_null()) {
                    throw err("\"criteria\" must be {\"0\": null, \"1\": null}");
                }
            } else if (question.type == SERVER_DECISION_QUESTION_NOUL) {
                if (!criteria.is_null()) {
                    throw err("\"criteria\" is not supported for a noul question");
                }
            } else {
                throw err("only choice and noul questions are supported");
            }
        }

        if (question.options.size() > n_options_max) {
            throw err(string_format("too many options (%zu), this model supports at most %zu", question.options.size(), n_options_max));
        }

        questions.push_back(std::move(question));
    }
    return questions;
}

//
// images
//

static const size_t DECISION_MAX_IMAGES = 8;
// lfm3-d1: the reference has no limit, this one only bounds the files decoded before the prompt is checked against the batch size
static const size_t DECISION_MAX_MEDIA_D1 = 16;

// any media, mtmd tells an audio clip or a video from an image by its content
static void decision_load_image(const json & url, std::vector<raw_buffer> & files, size_t max_files = DECISION_MAX_IMAGES) {
    if (!url.is_string() || !string_starts_with(url.get<std::string>(), "data:")) {
        throw std::invalid_argument("media must be data URLs (data:image/..., data:audio/... or data:video/...;base64,...)");
    }
    if (files.size() >= max_files) {
        throw std::invalid_argument(string_format("too many images, the maximum is %zu", max_files));
    }
    handle_media(files, url.get<std::string>(), "");
}

// audio is base64 data, as a data URL or not (OpenAI input_audio)
static void decision_load_audio(const json & data, std::vector<raw_buffer> & files, size_t max_files = DECISION_MAX_IMAGES) {
    if (!data.is_string() || string_starts_with(data.get<std::string>(), "http") || string_starts_with(data.get<std::string>(), "file://")) {
        throw std::invalid_argument("audio must be base64 data");
    }
    if (files.size() >= max_files) {
        throw std::invalid_argument(string_format("too many media files, the maximum is %zu", max_files));
    }
    handle_media(files, data.get<std::string>(), "");
}

// the joint head reads media grouped by kind, as the model was trained: images, then audio, then video
std::vector<raw_buffer> decision_order_media(const std::vector<raw_buffer> & files, const mtmd_helper_init_opt & init_opt, bool allow_video) {
    auto rank_of = [&](const raw_buffer & file) -> int {
        mtmd_helper_media_meta meta;
        if (mtmd_helper_get_media_meta(file.data(), file.size(), init_opt, &meta) == 0) {
            switch (meta.type) {
                case MTMD_HELPER_MEDIA_TYPE_IMAGE: return 0;
                case MTMD_HELPER_MEDIA_TYPE_AUDIO: return 1;
                case MTMD_HELPER_MEDIA_TYPE_VIDEO:
                    if (!allow_video) {
                        throw std::invalid_argument("video input is not supported by this model");
                    }
                    return 2;
                default:                           break;
            }
        }
        return 3; // mtmd reports the error when the prompt is tokenized
    };

    std::vector<std::pair<int, const raw_buffer *>> ranked;
    ranked.reserve(files.size());
    for (const auto & file : files) {
        ranked.emplace_back(rank_of(file), &file);
    }
    std::stable_sort(ranked.begin(), ranked.end(), [](const auto & a, const auto & b) { return a.first < b.first; });

    std::vector<raw_buffer> out;
    out.reserve(files.size());
    for (const auto & entry : ranked) {
        out.push_back(*entry.second);
    }
    return out;
}

server_decision_params server_decision_context::parse_params(const json & body) const {
    server_decision_params params;
    for (const char * key : {"score_readout", "abstain_below", "set_size"}) {
        if (body.contains(key) && !body.at(key).is_null() && !is_lfm3_d1()) {
            throw std::invalid_argument(string_format("\"%s\" is only supported by lfm3-d1 and lfm3-d1-omni", key));
        }
    }
    if (body.contains("score_readout") && !body.at("score_readout").is_null()) {
        const json & readout = body.at("score_readout");
        if (!readout.is_string() || (readout != "mean" && readout != "median" && readout != "argmax")) {
            throw std::invalid_argument("\"score_readout\" must be one of: mean, median, argmax");
        }
        params.score_readout = readout.get<std::string>();
    }
    if (body.contains("abstain_below") && !body.at("abstain_below").is_null()) {
        const json & share = body.at("abstain_below");
        if (!share.is_number() || !(share.get<double>() > 0.0 && share.get<double>() <= 1.0)) {
            throw std::invalid_argument("\"abstain_below\" must be a share in (0, 1]");
        }
        params.abstain_below = share.get<double>();
    }
    if (body.contains("set_size") && !body.at("set_size").is_null()) {
        const json & set_size = body.at("set_size");
        if (!set_size.is_number_integer() || set_size.get<int64_t>() < 1) {
            throw std::invalid_argument("\"set_size\" must be a whole number from 1");
        }
        params.set_size = set_size.get<int64_t>();
    }
    return params;
}

json server_decision_context::parse_state(const json & body, std::vector<raw_buffer> & files) const {
    if (type == COMMON_DECISION_TYPE_NEMOTRON_DECISION) {
        for (const auto & [key, value] : body.items()) {
            if (key == "assets") {
                if (!value.is_object() || !value.empty()) {
                    throw std::invalid_argument("\"assets\" must be an empty object for text decisions");
                }
                continue;
            }
            if (key != "state" && key != "questions" && key != "model") {
                throw std::invalid_argument("unsupported field for text decisions: " + key);
            }
        }
        return body.at("state");
    }
    if (type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV && !body.at("state").is_string()) {
        throw std::invalid_argument("\"state\" must be the OCR text");
    }
    if (body.contains("videos") && !body.at("videos").is_null() && !body.at("videos").empty()) {
        throw std::invalid_argument("\"videos\" is not supported");
    }
    const size_t max_files = is_lfm3_d1() ? DECISION_MAX_MEDIA_D1 : DECISION_MAX_IMAGES;
    // "images" and "audio" are aliases of "files"
    for (const char * key : {"files", "images", "audio"}) {
        if (!body.contains(key) || body.at(key).is_null()) {
            continue;
        }
        if (!body.at(key).is_array()) {
            throw std::invalid_argument(string_format("\"%s\" must be an array", key));
        }
        for (const auto & url : body.at(key)) {
            decision_load_image(url, files, max_files);
        }
    }

    // the prompt has the original image, then the image rendered from the OCR text
    if (type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV && files.size() != 2) {
        throw std::invalid_argument(string_format("this model needs exactly 2 images (the original, then the rendered one), got %zu", files.size()));
    }

    const json & state = body.at("state");
    const bool is_wrapped = state.is_object() && state.contains("messages");
    const json & messages = is_wrapped ? state.at("messages") : state;
    if (!messages.is_array()) {
        return state;
    }

    // chat messages: take the image and audio parts out of the content
    json messages_out = json::array();
    for (const auto & msg : messages) {
        if (!msg.is_object() || !msg.contains("content") || !msg.at("content").is_array()) {
            messages_out.push_back(msg);
            continue;
        }
        json content = json::array();
        for (const auto & part : msg.at("content")) {
            if (part.is_object() && json_value(part, "type", std::string()) == "image_url" && part.contains("image_url")) {
                const json & image_url = part.at("image_url");
                decision_load_image(image_url.is_object() && image_url.contains("url") ? image_url.at("url") : image_url, files, max_files);
            } else if (part.is_object() && json_value(part, "type", std::string()) == "input_audio" && part.contains("input_audio")) {
                const json input_audio = json_value(part, "input_audio", json::object());
                decision_load_audio(input_audio.contains("data") ? input_audio.at("data") : json_value(input_audio, "url", json()), files, max_files);
            } else if (is_lfm3_d1() && part.is_object() && json_value(part, "type", std::string()) == "video_url" && part.contains("video_url")) {
                const json & video_url = part.at("video_url");
                decision_load_image(video_url.is_object() && video_url.contains("url") ? video_url.at("url") : video_url, files, max_files);
            } else {
                content.push_back(part);
            }
        }
        json msg_out = msg;
        msg_out["content"] = content;
        messages_out.push_back(msg_out);
    }

    if (!is_wrapped) {
        return messages_out;
    }
    json state_out = state;
    state_out["messages"] = messages_out;
    return state_out;
}

//
// prompt
//

// replace text in all strings of a JSON value
static json decision_replace_text(const json & val, const std::string & search, const std::string & replace, int depth = 0) {
    if (depth >= RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
    }
    if (val.is_string()) {
        std::string str = val.get<std::string>();
        string_replace_all(str, search, replace);
        return str;
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(decision_replace_text(item, search, replace, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        json out = json::object();
        for (const auto & [key, item] : val.items()) {
            out[key] = decision_replace_text(item, search, replace, depth + 1);
        }
        return out;
    }
    return val;
}

// sort the keys of all objects of a JSON value
static json decision_sort_keys(const json & val, int depth = 0) {
    if (depth >= RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(decision_sort_keys(item, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        std::map<std::string, json> sorted;
        for (const auto & [key, item] : val.items()) {
            sorted[key] = decision_sort_keys(item, depth + 1);
        }
        json out = json::object();
        for (const auto & [key, item] : sorted) {
            out[key] = item;
        }
        return out;
    }
    return val;
}

// kev flattens a JSON value into text, the keys of an object are kept as labels (kev/api.py: render)
static std::string decision_kev_render(const json & val, int indent = 0, int depth = 0) {
    if (depth >= RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
    }
    const std::string pad(2 * indent, ' ');
    if (val.is_null()) {
        return "";
    }
    if (val.is_string()) {
        return val.get<std::string>();
    }
    if (val.is_boolean()) {
        return val.get<bool>() ? "True" : "False";
    }
    if (val.is_array()) {
        std::string out;
        for (const auto & item : val) {
            const std::string text = decision_kev_render(item, indent + 1, depth + 1);
            out += (out.empty() ? "" : "\n") + pad + "- " + text.substr(std::min(text.size(), text.find_first_not_of(" \t\n\r")));
        }
        return out;
    }
    if (val.is_object()) {
        std::string out;
        for (const auto & [key, item] : val.items()) {
            const bool is_nested = item.is_object() || item.is_array();
            out += (out.empty() ? "" : "\n") + pad + key + (is_nested ? ":\n" : ": ") + decision_kev_render(item, is_nested ? indent + 1 : 0, depth + 1);
        }
        return out;
    }
    return val.dump();
}

// same result as std::regex_replace with <\|([A-Za-z0-9_]+)\|>
// std::regex is not used: libstdc++ recurses for each char, a long input overflows the stack
std::string server_decision_escape_special_tokens(const std::string & text) {
    const auto is_name = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    };
    std::string out;
    size_t n_done = 0; // the chars of text that are in out
    for (size_t i = text.find("<|"); i != std::string::npos; i = text.find("<|", std::max(i + 1, n_done))) {
        size_t j = i + 2;
        while (j < text.size() && is_name(text[j])) {
            j++;
        }
        if (j > i + 2 && text.compare(j, 2, "|>") == 0) {
            out.append(text, n_done, i - n_done);
            out += "<\xC2\xA6";
            out.append(text, i + 2, j - i - 2);
            out += "\xC2\xA6>";
            n_done = j + 2;
        }
    }
    if (n_done == 0) {
        return text;
    }
    out.append(text, n_done, std::string::npos);
    return out;
}

// kev text input: special tokens written in the text must not be parsed as such
static std::string decision_kev_text(const json & val) {
    return server_decision_escape_special_tokens(decision_kev_render(val));
}

// lfm2-d1-omni, lfm3-d1: special tokens written in the input must not be parsed as such, in keys too
template <typename F>
static json decision_escape(const json & val, const F & escape, int depth = 0) {
    if (depth >= RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
    }
    if (val.is_string()) {
        return escape(val.get<std::string>());
    }
    if (val.is_array()) {
        json out = json::array();
        for (const auto & item : val) {
            out.push_back(decision_escape(item, escape, depth + 1));
        }
        return out;
    }
    if (val.is_object()) {
        json out = json::object();
        for (const auto & [key, item] : val.items()) {
            out[escape(key)] = decision_escape(item, escape, depth + 1);
        }
        return out;
    }
    return val;
}

std::string server_decision_context::d1_break(const std::string & text) const {
    static const std::string zwsp = "\xE2\x80\x8B";
    std::string cur = text;
    // again for a match that overlapped the one broken before it
    for (bool changed = true; changed;) {
        changed = false;
        std::string out;
        for (size_t i = 0; i < cur.size();) {
            const std::string * hit = nullptr;
            if (quoted_first.find(cur[i]) != std::string::npos) {
                for (const auto & spelling : quoted_spellings) {
                    if (cur.compare(i, spelling.size(), spelling) == 0) {
                        hit = &spelling;
                        break;
                    }
                }
            }
            if (hit == nullptr) {
                out += cur[i++];
                continue;
            }
            // after the first character, its UTF-8 bytes
            const unsigned char c = (*hit)[0];
            const size_t n = c < 0x80 ? 1 : c < 0xE0 ? 2 : c < 0xF0 ? 3 : 4;
            out += hit->substr(0, n) + zwsp + hit->substr(n);
            i += hit->size();
            changed = true;
        }
        cur = std::move(out);
    }
    return cur;
}

//
// h2o-lightning: the texts are rendered the way the reference shim renders them with Python (json.dumps, str.lstrip)
//

// one code point of UTF-8 text at s[i], i moves past it; an invalid byte is read as is
static uint32_t decision_utf8_next(const std::string & s, size_t & i) {
    const unsigned char c = s[i];
    size_t n = c < 0x80 ? 1 : (c >> 5) == 0x6 ? 2 : (c >> 4) == 0xe ? 3 : (c >> 3) == 0x1e ? 4 : 1;
    if (i + n > s.size()) {
        n = 1;
    }
    uint32_t cp = n == 1 ? c : n == 2 ? (c & 0x1f) : n == 3 ? (c & 0x0f) : (c & 0x07);
    for (size_t k = 1; k < n; k++) {
        cp = (cp << 6) | (s[i + k] & 0x3f);
    }
    i += n;
    return cp;
}

// str.isspace() of Python
static bool decision_py_isspace(uint32_t cp) {
    return (cp >= 0x09 && cp <= 0x0d) || (cp >= 0x1c && cp <= 0x20) || cp == 0x85 || cp == 0xa0 || cp == 0x1680 ||
           (cp >= 0x2000 && cp <= 0x200a) || cp == 0x2028 || cp == 0x2029 || cp == 0x202f || cp == 0x205f || cp == 0x3000;
}

static std::string decision_py_rstrip(const std::string & s) {
    size_t end = 0;
    for (size_t i = 0; i < s.size();) {
        if (!decision_py_isspace(decision_utf8_next(s, i))) {
            end = i;
        }
    }
    return s.substr(0, end);
}

static std::string decision_py_lstrip(const std::string & s) {
    size_t i = 0;
    while (i < s.size()) {
        size_t next = i;
        if (!decision_py_isspace(decision_utf8_next(s, next))) {
            break;
        }
        i = next;
    }
    return s.substr(i);
}

// a code point as JSON escapes, a surrogate pair above the BMP
static std::string decision_py_escape_cp(uint32_t cp) {
    if (cp < 0x10000) {
        return string_format("\\u%04x", cp);
    }
    cp -= 0x10000;
    return string_format("\\u%04x\\u%04x", 0xd800 + (cp >> 10), 0xdc00 + (cp & 0x3ff));
}

// repr() of a Python float: the shortest digits that read back the same, in exponent form below 1e-4 and from 1e16
static std::string decision_py_float(double v) {
    char buf[64];
    // the fewest digits that read back the same
    for (int prec = 0; prec < 17; prec++) {
        snprintf(buf, sizeof(buf), "%.*e", prec, v);
        if (std::strtod(buf, nullptr) == v) {
            break;
        }
    }
    const std::string sci(buf); // for example "-1.25e+03"
    const size_t pos_e = sci.find('e');
    const int    exp   = std::atoi(sci.c_str() + pos_e + 1);
    std::string sign;
    std::string digits;
    for (size_t i = 0; i < pos_e; i++) {
        if (sci[i] == '-') {
            sign = "-";
        } else if (sci[i] != '.') {
            digits += sci[i];
        }
    }
    const int n = (int) digits.size();
    if (exp < -4 || exp >= 16) {
        return sign + digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + string_format("e%c%02d", exp < 0 ? '-' : '+', std::abs(exp));
    }
    if (exp >= n - 1) {
        return sign + digits + std::string(exp - (n - 1), '0') + ".0";
    }
    if (exp >= 0) {
        return sign + digits.substr(0, exp + 1) + "." + digits.substr(exp + 1);
    }
    return sign + "0." + std::string(-exp - 1, '0') + digits;
}

static void decision_py_str(std::string & out, const std::string & s, bool ensure_ascii) {
    out += '"';
    for (size_t i = 0; i < s.size();) {
        const unsigned char c = s[i];
        switch (c) {
            case '"':  out += "\\\""; i++; continue;
            case '\\': out += "\\\\"; i++; continue;
            case '\b': out += "\\b";  i++; continue;
            case '\f': out += "\\f";  i++; continue;
            case '\n': out += "\\n";  i++; continue;
            case '\r': out += "\\r";  i++; continue;
            case '\t': out += "\\t";  i++; continue;
            default:   break;
        }
        if (c < 0x20 || (ensure_ascii && c == 0x7f)) {
            out += string_format("\\u%04x", c);
            i++;
        } else if (c < 0x80 || !ensure_ascii) {
            out += (char) c;
            i++;
        } else {
            out += decision_py_escape_cp(decision_utf8_next(s, i));
        }
    }
    out += '"';
}

// json.dumps() of Python: indent < 0 is no indent, keys stay in their order
static void decision_py_dump(std::string & out, const json & val, int indent, int level, const std::string & item_sep, const std::string & key_sep, bool ensure_ascii) {
    if (level >= RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
    }
    const auto newline = [&](int lvl) {
        return indent < 0 ? std::string() : "\n" + std::string(indent * lvl, ' ');
    };
    if (val.is_null()) {
        out += "null";
    } else if (val.is_boolean()) {
        out += val.get<bool>() ? "true" : "false";
    } else if (val.is_number_float()) {
        out += decision_py_float(val.get<double>());
    } else if (val.is_number()) {
        out += val.dump();
    } else if (val.is_string()) {
        decision_py_str(out, val.get<std::string>(), ensure_ascii);
    } else if (val.is_array()) {
        if (val.empty()) {
            out += "[]";
            return;
        }
        out += "[" + newline(level + 1);
        for (size_t i = 0; i < val.size(); i++) {
            if (i > 0) {
                out += item_sep + newline(level + 1);
            }
            decision_py_dump(out, val.at(i), indent, level + 1, item_sep, key_sep, ensure_ascii);
        }
        out += newline(level) + "]";
    } else if (val.is_object()) {
        if (val.empty()) {
            out += "{}";
            return;
        }
        out += "{" + newline(level + 1);
        bool first = true;
        for (const auto & [key, item] : val.items()) {
            if (!first) {
                out += item_sep + newline(level + 1);
            }
            first = false;
            decision_py_str(out, key, ensure_ascii);
            out += key_sep;
            decision_py_dump(out, item, indent, level + 1, item_sep, key_sep, ensure_ascii);
        }
        out += newline(level) + "}";
    }
}

// python str.isprintable() of a code point above ASCII, for the common characters
static bool decision_py_is_printable(uint32_t cpt) {
    return !(cpt <= 0xA0 || cpt == 0xAD || cpt == 0x1680 || (cpt >= 0x2000 && cpt <= 0x200F) || (cpt >= 0x2028 && cpt <= 0x202F) ||
        (cpt >= 0x205F && cpt <= 0x206F) || cpt == 0x3000 || cpt == 0xFEFF || (cpt >= 0xFFF9 && cpt <= 0xFFFB) ||
        (cpt >= 0xE000 && cpt <= 0xF8FF) || cpt >= 0xF0000);
}

// python repr() of a string
static std::string decision_py_quote(const std::string & text) {
    const char quote = text.find('\'') != std::string::npos && text.find('"') == std::string::npos ? '"' : '\'';
    std::string out(1, quote);
    for (size_t i = 0; i < text.size();) {
        const size_t start = i;
        const uint32_t c = decision_utf8_next(text, i);
        if (c == (uint32_t) quote || c == '\\') {
            out += std::string("\\") + (char) c;
        } else if (c == '\t') {
            out += "\\t";
        } else if (c == '\n') {
            out += "\\n";
        } else if (c == '\r') {
            out += "\\r";
        } else if (c < 0x20 || c == 0x7F) {
            out += string_format("\\x%02x", c);
        } else if (c < 0x7F || decision_py_is_printable(c)) {
            out.append(text, start, i - start);
        } else {
            out += c <= 0xFF ? string_format("\\x%02x", c) : c <= 0xFFFF ? string_format("\\u%04x", c) : string_format("\\U%08x", c);
        }
    }
    return out + quote;
}

// python repr() of a JSON value
static std::string decision_py_repr(const json & val, int depth = 0) {
    if (depth >= RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(RECURSIVE_LIMIT) + " levels deep");
    }
    if (val.is_null()) {
        return "None";
    }
    if (val.is_boolean()) {
        return val.get<bool>() ? "True" : "False";
    }
    if (val.is_number_integer()) {
        return val.dump();
    }
    if (val.is_number()) {
        return decision_py_float(val.get<double>());
    }
    if (val.is_string()) {
        return decision_py_quote(val.get<std::string>());
    }
    std::string out;
    if (val.is_array()) {
        for (const auto & item : val) {
            out += (out.empty() ? "" : ", ") + decision_py_repr(item, depth + 1);
        }
        return "[" + out + "]";
    }
    for (const auto & [key, item] : val.items()) {
        out += (out.empty() ? "" : ", ") + decision_py_quote(key) + ": " + decision_py_repr(item, depth + 1);
    }
    return "{" + out + "}";
}

// python str() of a JSON value
static std::string decision_py_text(const json & val) {
    return val.is_string() ? val.get<std::string>() : decision_py_repr(val);
}

static std::string decision_py_dumps(const json & val, int indent, const std::string & item_sep, const std::string & key_sep, bool ensure_ascii) {
    std::string out;
    decision_py_dump(out, val, indent, 0, item_sep, key_sep, ensure_ascii);
    return out;
}

// a state longer than max_state_tokens keeps its head and its tail around a "..." line
std::string server_decision_context::h2o_cut_state(const std::string & text) const {
    // a byte-level BPE never has more tokens than bytes
    const size_t max_state_tokens = DECISION_H2O_MAX_STATE_TOKENS;
    if (text.size() <= max_state_tokens) {
        return text;
    }
    const llama_tokens tokens = common_tokenize(vocab, text, false, true);
    if (tokens.size() <= max_state_tokens) {
        return text;
    }
    // each half is the text of its token pieces, a cut inside a character gives U+FFFD as in a JSON response of the server
    const size_t half = max_state_tokens / 2;
    auto text_of = [&](llama_tokens::const_iterator begin, llama_tokens::const_iterator end) {
        std::string out;
        for (auto it = begin; it != end; ++it) {
            out += common_token_to_piece(vocab, *it, true);
        }
        return json::parse(json::make(out).dump_safe()).get<std::string>();
    };
    return text_of(tokens.begin(), tokens.begin() + half) + "\n...\n" + text_of(tokens.end() - half, tokens.end());
}

// the special token texts written in the input are quoted with JSON escapes, so they stay text
std::string server_decision_context::h2o_quote(const std::string & text) const {
    std::string out;
    for (size_t i = 0; i < text.size();) {
        bool is_quoted = false;
        if (quoted_first.find(text[i]) == std::string::npos) {
            out += text[i++];
            continue;
        }
        for (const auto & spelling : quoted_spellings) {
            if (text.compare(i, spelling.size(), spelling) == 0) {
                std::string quoted = spelling;
                string_replace_all(quoted, "<", "\\u003c");
                string_replace_all(quoted, ">", "\\u003e");
                out += quoted;
                i += spelling.size();
                is_quoted = true;
                break;
            }
        }
        if (!is_quoted) {
            out += text[i++];
        }
    }
    return out;
}

json server_decision_context::prepare_state(const json & state) const {
    if (type != COMMON_DECISION_TYPE_H2O_LIGHTNING) {
        return state;
    }
    // done once per request: compact JSON, the cut, the quoting
    return h2o_quote(h2o_cut_state(state.is_string() ? state.get<std::string>() : decision_py_dumps(state, -1, ",", ":", false)));
}

json server_decision_context::render_h2o(const json & state, const server_decision_question & question) const {
    // the instructions are JSON with an indent of 1, the descriptions are default JSON, the state is from prepare_state()
    const std::string instructions = decision_py_lstrip(question.instructions.is_string() ?
            question.instructions.get<std::string>() : decision_py_dumps(question.instructions, 1, ",", ": ", true));

    json options = json::array();
    for (size_t i = 0; i < question.options.size(); i++) {
        const auto & opt = question.options[i];
        json description; // null if not provided, the template has a default, except a score level that is shown as JSON null
        if (question.type == SERVER_DECISION_QUESTION_SCORE && opt.description.is_null()) {
            description = "null";
        } else if (!opt.description.is_null()) {
            description = h2o_quote(opt.description.is_string() ? opt.description.get<std::string>() : decision_py_dumps(opt.description, -1, ", ", ": ", false));
        }
        const std::string key = h2o_quote(opt.key);

        // the user turn is stripped like Python's str.strip(), the template only trims ASCII whitespace
        // so the text that ends the turn is stripped here, a space keeps a description that is only whitespace
        if (i + 1 == question.options.size()) {
            const bool is_key = question.type == SERVER_DECISION_QUESTION_CHOICE && description.is_null();
            if (is_key || description.is_string()) {
                const std::string text = is_key ? key : description.get<std::string>();
                const std::string stripped = decision_py_rstrip(text);
                if (stripped != text) {
                    description = stripped.empty() ? " " : stripped;
                }
            }
        }

        json option = json::object();
        option["label"]       = label_texts[i];
        option["key"]         = key;
        option["description"] = description;
        options.push_back(option);
    }

    json inp = json::object();
    inp["type"]         = decision_question_type_name(question.type);
    inp["state"]        = state;
    inp["instructions"] = h2o_quote(instructions);
    inp["options"]      = options;
    return inp;
}

// given to the lfm2-d1-omni template: text between the pieces of the prompt, and at the start of the pieces that are cut to a token budget
static const std::string D1OMNI_MARKER        = "<<d1omni:";
static const std::string D1OMNI_SEP           = "<<d1omni:sep>>";
static const std::string D1OMNI_MARK_STATE    = "<<d1omni:state>>";
static const std::string D1OMNI_MARK_QUESTION = "<<d1omni:question>>";
static const std::string D1OMNI_MARK_OPTION   = "<<d1omni:option>>";

// max_length, image_text_length and audio_text_length of the model config, the converter checks them
static const size_t D1OMNI_MAX_TOKENS       = 16384;
static const size_t D1OMNI_MAX_TOKENS_IMAGE = 896;
static const size_t D1OMNI_MAX_TOKENS_AUDIO = 15360;

size_t server_decision_context::n_variants(const server_decision_question & question) const {
    // lev shows the options of a choice in 2 orders, to cancel the preference for the first label
    if (type == COMMON_DECISION_TYPE_LEV && question.type == SERVER_DECISION_QUESTION_CHOICE && question.options.size() > 1) {
        return 2;
    }
    return 1;
}

size_t server_decision_context::n_outputs(const server_decision_question & question) const {
    if (type == COMMON_DECISION_TYPE_LEV && question.type == SERVER_DECISION_QUESTION_NOUL) {
        return DECISION_LEV_N_RATINGS;
    }
    // lfm3-d1: yes and no for each option
    if (question.multiple) {
        return 2 * question.options.size();
    }
    if (question.type == SERVER_DECISION_QUESTION_NUMBER) {
        return question.n_values;
    }
    // a read: the scores of its start and its end at each entry of the state prefix, see d1_state_map()
    if (question.type == SERVER_DECISION_QUESTION_READ) {
        return 2;
    }
    // presence (yes, no), then the values of the 4 edges
    if (question.type == SERVER_DECISION_QUESTION_BOX || question.type == SERVER_DECISION_QUESTION_BOXES) {
        return decision_n_positions(question) / 5 * (2 + 4 * d1_edge_groups.size());
    }
    return question.options.size();
}

// label codes follow prompt.py of the model repo
void server_decision_context::d1_labels(const server_decision_question & question, std::vector<std::string> & texts, std::vector<llama_tokens> & groups) const {
    const size_t n_options = question.options.size();

    auto get_single_tokens = [&](const std::vector<std::string> & forms) {
        llama_tokens out;
        for (const auto & form : forms) {
            const auto toks = common_tokenize(vocab, form, false, false);
            if (toks.size() == 1 && std::find(out.begin(), out.end(), toks[0]) == out.end()) {
                out.push_back(toks[0]);
            }
        }
        return out;
    };

    if (question.type != SERVER_DECISION_QUESTION_CHOICE) {
        for (const auto & opt : question.options) {
            llama_tokens group;
            if (question.type == SERVER_DECISION_QUESTION_SCORE) {
                group = get_single_tokens({opt.key});
            } else if (opt.key == "true") {
                group = get_single_tokens({"yes", "Yes", "YES"});
            } else {
                group = get_single_tokens({"no", "No", "NO"});
            }
            if (group.empty()) {
                throw std::runtime_error("decision label is not a single token: " + opt.key);
            }
            texts.push_back(opt.key);
            groups.push_back(group);
        }
        return;
    }

    bool is_letters = true;
    for (const auto & opt : question.options) {
        is_letters = is_letters && opt.key.size() == 1 && std::isalpha((unsigned char) opt.key[0]);
    }

    std::vector<std::string> codes;
    for (size_t i = 0; i < n_options; i++) {
        if (is_letters) {
            codes.push_back(question.options[i].key);
        } else if (n_options <= 26) {
            codes.push_back(std::string(1, 'A' + i));
        } else if (type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) {
            // A..Z, then AA, AB..
            codes.push_back(i < 26 ? std::string(1, 'A' + i) : std::string{(char) ('A' + (i - 26) / 26), (char) ('A' + (i - 26) % 26)});
        } else {
            codes.push_back(string_format("%02zu", i));
        }
    }

    std::vector<std::string> pool;
    for (char c = 'A'; c <= 'Z'; c++) {
        pool.push_back(std::string(1, c));
    }
    for (int i = 0; i < 100; i++) {
        pool.push_back(string_format("%02d", i));
    }
    for (char c = 'a'; c <= 'z'; c++) {
        pool.push_back(std::string(1, c));
    }
    for (int i = 0; i < 200; i++) {
        pool.push_back(string_format("#%d", i));
    }
    for (char a = 'A'; a <= 'Z'; a++) {
        for (char b = 'A'; b <= 'Z'; b++) {
            pool.push_back(std::string{a, b});
        }
    }

    llama_tokens used;
    auto take = [&](const std::string & code) {
        const auto toks = common_tokenize(vocab, code, false, false);
        if (toks.size() != 1 || std::find(used.begin(), used.end(), toks[0]) != used.end()) {
            return false;
        }
        used.push_back(toks[0]);
        llama_tokens group = {toks[0]};
        for (const llama_token tok : get_single_tokens({" " + code})) {
            if (tok != toks[0]) {
                group.push_back(tok);
            }
        }
        texts.push_back(code);
        groups.push_back(group);
        return true;
    };
    for (const auto & code : codes) {
        bool is_taken = take(code);
        for (size_t i = 0; !is_taken && i < pool.size(); i++) {
            is_taken = take(pool[i]);
        }
        if (!is_taken) {
            throw std::invalid_argument(string_format("no single-token label left for %zu options", n_options));
        }
    }
}

bool server_decision_context::d1_number_groups(const server_decision_question & question, std::vector<llama_tokens> & groups, double scale) const {
    groups.clear();
    for (const double value : decision_grid(question)) {
        const double n = std::nearbyint(value * scale);
        if (!decision_is_close(n, value * scale, 1e-6) || std::fabs(n) > 1e15) {
            groups.clear();
            return false;
        }
        const std::string text = std::to_string((long long) n);
        const auto toks = common_tokenize(vocab, text, false, false);
        if (toks.size() != 1) {
            groups.clear();
            return false;
        }
        llama_tokens group = {toks[0]};
        const auto toks_space = common_tokenize(vocab, " " + text, false, false);
        if (toks_space.size() == 1 && toks_space[0] != toks[0]) {
            group.push_back(toks_space[0]);
        }
        groups.push_back(group);
    }
    return true;
}

void server_decision_context::d1_readout(const server_decision_question & question, bool has_media, std::vector<llama_tokens> & groups, std::vector<int32_t> & offsets) const {
    std::vector<std::string> texts;
    groups.clear();
    offsets.clear();
    if (question.type == SERVER_DECISION_QUESTION_NUMBER) {
        if (!d1_number_groups(question, groups)) {
            d1_labels(decision_grid_question(question), texts, groups);
        }
        offsets.assign(groups.size(), 0);
        return;
    }
    if (!decision_is_typed(question)) {
        d1_labels(question, texts, groups);
        offsets.assign(groups.size(), 0);
        return;
    }

    // the other typed answers are read at the colon of each slot, after the assistant header
    std::vector<size_t> slot_ends;
    const std::string text = d1_typed_text(question, has_media, &slot_ends);
    const size_t pos_tail = text.rfind(D1_ASSISTANT);
    const std::string tail = text.substr(pos_tail);
    const llama_tokens toks = common_tokenize(vocab, tail, false, true);
    std::vector<size_t> ends; // the end of each token in tail
    std::string pieces;
    for (const llama_token tok : toks) {
        pieces += common_token_to_piece(vocab, tok, true);
        ends.push_back(pieces.size());
    }
    if (pieces != tail) {
        throw std::runtime_error("unexpected tokens of the decision prompt");
    }

    std::vector<llama_tokens> yes_no;
    d1_labels(decision_yes_no(), texts, yes_no);
    for (size_t i = 0; i < slot_ends.size(); i++) {
        // the token of the colon, the rest of it is whitespace
        const size_t pos = slot_ends[i] - pos_tail;
        const size_t j = std::upper_bound(ends.begin(), ends.end(), pos - 1) - ends.begin();
        if (j >= toks.size() || tail[pos - 1] != ':' || tail.find_first_not_of(" \t\n", pos) < ends[j]) {
            throw std::runtime_error("unexpected tokens of the decision prompt");
        }
        // a box reads its presence, then its 4 edges
        const bool is_edge = (question.type == SERVER_DECISION_QUESTION_BOX || question.type == SERVER_DECISION_QUESTION_BOXES) && i % 5 != 0;
        // a read slot points at the state, it reads no label
        const std::vector<llama_tokens> no_labels(1);
        const auto & slot_groups = question.type == SERVER_DECISION_QUESTION_READ ? no_labels : is_edge ? d1_edge_groups : yes_no;
        groups.insert(groups.end(), slot_groups.begin(), slot_groups.end());
        offsets.insert(offsets.end(), slot_groups.size(), (int32_t) j - (int32_t) (toks.size() - 1));
    }
}

std::string server_decision_context::d1_typed_text(const server_decision_question & question, bool has_media, std::vector<size_t> * slot_ends) const {
    // text from the request: no special tokens, no media markers if the prompt has media
    auto user = [&](const json & val) {
        std::string text = decision_py_text(val);
        if (has_media) {
            string_replace_all(text, get_media_marker(), " ");
        }
        return d1_break(text);
    };
    // after the assistant header, one line per slot: "<name>:"
    auto with_slots = [&](std::string text, const std::vector<std::string> & names) {
        text += D1_ASSISTANT + d1_lead;
        for (size_t i = 0; i < names.size(); i++) {
            text += (i > 0 ? "\n" : "") + names[i] + ":";
            if (slot_ends != nullptr) {
                slot_ends->push_back(text.size());
            }
        }
        return text;
    };
    if (slot_ends != nullptr) {
        slot_ends->clear();
    }

    if (question.type == SERVER_DECISION_QUESTION_NUMBER) {
        const std::string low  = string_format("%g", question.low);
        const std::string high = string_format("%g", question.high);
        const std::string step = string_format("%g", (question.high - question.low) / (question.n_values - 1));
        const std::string unit = question.unit.is_null() ? "" : " " + user(question.unit);
        std::vector<llama_tokens> groups;
        if (d1_number_groups(question, groups)) {
            return "\n\nEstimate from " + low + " to " + high + unit + ", in steps of " + step + ". Reply with the number only." + D1_ASSISTANT + d1_lead;
        }
        std::vector<std::string> codes;
        d1_labels(decision_grid_question(question), codes, groups);
        return "\n\nEstimate from " + low + " to " + high + unit + " on " + std::to_string(question.n_values) + " equally spaced values, step " + step + ": " +
            codes.front() + " is " + low + ", " + codes.back() + " is " + high + ". Reply with the code only." + D1_ASSISTANT + d1_lead;
    }

    if (question.type == SERVER_DECISION_QUESTION_READ) {
        const std::string unit = question.read_type == "number" && decision_is_truthy(question.unit) ? " (unit: " + user(question.unit) + ")" : "";
        return with_slots("\n\nRead the " + question.read_type + unit + " from the state, or nothing if it is absent.", { "start", "end" });
    }

    if (question.type == SERVER_DECISION_QUESTION_BOX || question.type == SERVER_DECISION_QUESTION_BOXES) {
        if (d1_edge_groups.empty()) {
            throw std::invalid_argument("this model does not support box questions");
        }
        static const char * edges[] = { "top", "bottom", "left", "right" };
        const std::string legend = d1_edge_codes.empty() ?
            "Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, left and right from its left edge." :
            string_format("Each edge is a code on a %zu-value scale: %s is 0 (top or left), %s is 1 (bottom or right). Values are equally spaced.",
                d1_edge_codes.size(), d1_edge_codes.front().c_str(), d1_edge_codes.back().c_str());
        if (question.type == SERVER_DECISION_QUESTION_BOX) {
            return with_slots("\n\nPresence is yes or no. " + legend + " Reply with yes or no at present, then one " + (d1_edge_codes.empty() ? "number" : "code") + " at top, bottom, left and right.",
                { "present", edges[0], edges[1], edges[2], edges[3] });
        }
        std::vector<std::string> names;
        for (size_t k = 1; k <= question.n_blocks; k++) {
            names.push_back("present " + std::to_string(k));
            for (const char * edge : edges) {
                names.push_back(std::string(edge) + " " + std::to_string(k));
            }
        }
        std::string text = with_slots(string_format("\n\nEvery one of them, %zu at most, in reading order (left edge, then top). Present k is yes when there are at least k. ", D1_BOX_INSTANCES) +
            legend + " Reply with yes or no at each present, then its top, bottom, left and right.", names);
        // fewer blocks than trained: the last colon is read with the newline a next block would follow, if they are one token
        const llama_tokens toks = common_tokenize(vocab, text.substr(text.rfind(D1_ASSISTANT)) + "\n", false, true);
        const std::string last = common_token_to_piece(vocab, toks.back(), true);
        if (question.n_blocks < D1_BOX_INSTANCES && last.rfind(':') != std::string::npos && last.find_first_not_of(" \t\n", last.rfind(':') + 1) == std::string::npos) {
            text += "\n";
        }
        return text;
    }

    GGML_ASSERT(question.multiple);
    std::string lines;
    std::vector<std::string> names;
    for (const auto & opt : question.options) {
        const std::string name = user(json(opt.key).dump_safe());
        // python: the description, or the name if it is empty
        lines += (lines.empty() ? "" : "\n") + name + ": " + user(decision_is_truthy(opt.description) ? opt.description : json(opt.key));
        names.push_back(name);
    }
    return with_slots("\n\nOptions:\n" + lines + "\n\nReply with yes or no for each option.", names);
}

json server_decision_context::render_options(const server_decision_question & question, size_t variant) const {
    const size_t n_options = question.options.size();

    std::vector<std::string>  d1_texts;
    std::vector<llama_tokens> d1_groups;
    if (type == COMMON_DECISION_TYPE_LFM2_D1 || type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) {
        d1_labels(question, d1_texts, d1_groups);
    }

    // the second variant shows the options in the reverse order
    json options = json::array();
    for (size_t i = 0; i < n_options; i++) {
        const auto & opt = question.options[variant == 0 ? i : n_options - 1 - i];
        json option = json{
            {"key",         opt.key},
            {"description", opt.description},
        };
        if (type == COMMON_DECISION_TYPE_KEV) {
            option["key"] = decision_kev_text(opt.key);
            if (!opt.description.is_null()) {
                option["description"] = decision_kev_text(opt.description);
            }
        }
        if (!label_texts.empty()) {
            option["label"] = label_texts[i];
        }
        if (!d1_texts.empty()) {
            option["label"] = d1_texts[i];
        }
        options.push_back(option);
    }
    return options;
}

std::string server_decision_context::render(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const server_decision_question & question,
        size_t variant,
        size_t n_images,
        bool is_audio) const {
    // lfm3-d1: the template writes the prompt up to the instructions of a typed question, the rest is written here
    if (is_lfm3_d1() && decision_is_typed(question)) {
        server_decision_question noul = decision_yes_no();
        noul.instructions = question.instructions;
        const std::string head = render(state, questions, noul, variant, n_images, is_audio);
        if (!string_ends_with(head, d1_noul_tail)) {
            throw std::runtime_error("unexpected layout of the decision prompt");
        }
        const bool has_media = n_images > 0 || decision_is_spoken(question.instructions);
        return head.substr(0, head.size() - d1_noul_tail.size()) + d1_typed_text(question, has_media);
    }

    // the template is given raw JSON values, it serializes the ones that are not strings
    // h2o-lightning: the template is given texts
    json inp = type == COMMON_DECISION_TYPE_H2O_LIGHTNING ? render_h2o(state, question) : json{
        {"id",           question.id},
        {"type",         decision_question_type_name(question.type)},
        {"instructions", question.instructions},
        {"state",        state},
        {"options",      render_options(question, variant)},
    };

    // the nimble prompt lists all the questions of the request
    if (type == COMMON_DECISION_TYPE_NIMBLE) {
        inp["questions"] = json::array();
        for (const auto & q : questions) {
            inp["questions"].push_back(json{
                {"id",           q.id},
                {"type",         decision_question_type_name(q.type)},
                {"instructions", q.instructions},
                {"options",      render_options(q, 0)},
            });
        }
    }

    // lev was trained with sorted keys
    if (type == COMMON_DECISION_TYPE_LEV) {
        inp = decision_sort_keys(inp);
    }

    // the kev template only takes text
    if (type == COMMON_DECISION_TYPE_KEV) {
        inp["state"]        = decision_kev_text(state);
        inp["instructions"] = decision_kev_text(question.instructions);
    }

    // the OCR text must not be parsed as special tokens
    if (type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        inp["state"] = server_decision_escape_special_tokens(state.get<std::string>());
    }

    // the input must not contain the marker of the options
    if (!text_marker.empty()) {
        inp = decision_replace_text(inp, text_marker, " ");
    }

    // lfm3-d1-omni: a spoken question is heard where its text would be, after the media of the state
    const bool is_spoken = decision_is_spoken(question.instructions);
    if (is_spoken) {
        inp["instructions"] = "";
    }
    if (is_lfm3_d1()) {
        // the d1 prompt writes the values of a question with python str()
        if (!is_spoken && !inp["instructions"].is_string()) {
            inp["instructions"] = decision_py_text(inp["instructions"]);
        }
        for (auto & opt : inp["options"]) {
            const json & desc = opt["description"];
            // a choice option without a description is written with its key
            const bool keep = desc.is_string() || desc.is_null() || (question.type == SERVER_DECISION_QUESTION_CHOICE && !decision_is_truthy(desc));
            if (!keep) {
                opt["description"] = decision_py_text(desc);
            }
        }
        inp = decision_escape(inp, [this](const std::string & text) { return d1_break(text); });
    }

    if (type == COMMON_DECISION_TYPE_LFM2_D1_OMNI) {
        inp = decision_replace_text(decision_escape(inp, server_decision_escape_special_tokens), D1OMNI_MARKER, "<<d1omni ");
        inp["audio"]         = is_audio;
        inp["sep"]           = D1OMNI_SEP;
        inp["mark_state"]    = D1OMNI_MARK_STATE;
        inp["mark_question"] = D1OMNI_MARK_QUESTION;
        inp["mark_option"]   = D1OMNI_MARK_OPTION;
    }

    // the template puts one media marker per image
    json images = json::array();
    if (n_images > 0 || is_spoken) {
        inp = decision_replace_text(inp, get_media_marker(), " ");
        for (size_t i = 0; i < n_images; i++) {
            images.push_back(get_media_marker());
        }
    }
    inp["images"] = images;
    if (is_spoken) {
        inp["instructions"] = get_media_marker();
    }

    jinja::context ctx(tmpl->source());
    jinja::global_from_json(ctx, inp, false);
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(tmpl->prog);
    return jinja::runtime::gather_string_parts(results)->as_string().str();
}

void server_decision_context::fill_task(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const server_decision_question & question,
        size_t variant,
        const std::vector<raw_buffer> & files,
        mtmd_context * mctx,
        const mtmd_helper_init_opt & init_opt,
        server_task & task) const {
    // each question has its own prompt, with the spans that the head reads
    if (type == COMMON_DECISION_TYPE_VLLM_DECISION2) {
        fill_task_joint(state, { question }, files, mctx, init_opt, task);
        return;
    }
    if (type == COMMON_DECISION_TYPE_LFM2_D1_OMNI) {
        fill_task_d1omni(state, questions, question, variant, files, mctx, init_opt, task);
        return;
    }
    if (type == COMMON_DECISION_TYPE_NEMOTRON_DECISION) {
        fill_task_nemotron(state, question, task);
        return;
    }

    const std::string prompt = render(state, questions, question, variant, files.size());

    if (type == COMMON_DECISION_TYPE_MINICPM_OCR_JEV) {
        task.tokens          = process_mtmd_prompt(mctx, prompt, files, init_opt);
        task.decision.pooled = true;
        return;
    }

    std::vector<raw_buffer> media = files;
    if (decision_is_spoken(question.instructions)) {
        const json audio = json_value(question.instructions, "input_audio", json::object());
        decision_load_audio(audio.contains("data") ? audio.at("data") : json(), media, is_lfm3_d1() ? DECISION_MAX_MEDIA_D1 : DECISION_MAX_IMAGES);
    }

    if (type == COMMON_DECISION_TYPE_OPENJEV || type == COMMON_DECISION_TYPE_GRANITE_SWITCH || type == COMMON_DECISION_TYPE_LEV || type == COMMON_DECISION_TYPE_NIMBLE || type == COMMON_DECISION_TYPE_PPLX_DECIDER || type == COMMON_DECISION_TYPE_VLLM_D3 ||
        type == COMMON_DECISION_TYPE_H2O_LIGHTNING) {
        // lev reads the ratings of a noul question at its first labels, not at the digits
        task.decision.labels.assign(labels.begin(), labels.begin() + n_outputs(question));
    }
    // lfm3-d1: the position of each output from the last token
    std::vector<int32_t> offsets;
    if (type == COMMON_DECISION_TYPE_LFM2_D1 || type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) {
        std::vector<llama_tokens> groups;
        d1_readout(question, !media.empty(), groups, offsets);
        for (const auto & group : groups) {
            task.decision.labels.insert(task.decision.labels.end(), group.begin(), group.end());
            task.decision.label_groups.push_back(group.size());
        }
        // the short convs of lfm3 d1 have no memory to separate the sequences of a batch
        task.decision.no_batching = is_lfm3_d1();
    }
    auto set_label_pos = [&]() {
        if (is_lfm3_d1()) {
            for (const int32_t offset : offsets) {
                task.decision.label_pos.push_back(task.tokens.size() - 1 + offset);
            }
            decision_check_box_media({ question }, task.tokens);
        }
    };
    if (type == COMMON_DECISION_TYPE_OPENJEV || type == COMMON_DECISION_TYPE_LEV || type == COMMON_DECISION_TYPE_NIMBLE || type == COMMON_DECISION_TYPE_PPLX_DECIDER || type == COMMON_DECISION_TYPE_VLLM_D3 || type == COMMON_DECISION_TYPE_LFM2_D1 ||
        type == COMMON_DECISION_TYPE_H2O_LIGHTNING || type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI) {
        if (!media.empty()) {
            // the d1 reference sees the frames of a video as stored, not its soundtrack, and resamples audio with a sinc
            mtmd_helper_init_opt opt = init_opt;
            opt.video_params.no_soundtrack   = is_lfm3_d1();
            opt.video_params.no_pixel_aspect = is_lfm3_d1();
            opt.audio_resample_sinc          = is_lfm3_d1();
            task.tokens = process_mtmd_prompt(mctx, prompt, media, opt);
            set_label_pos();
            return;
        }
    }

    llama_tokens tokens = common_tokenize(vocab, prompt, false, true);
    if (type == COMMON_DECISION_TYPE_LAYA) {
        fill_task_laya(tokens, question, task);
    }
    if (type == COMMON_DECISION_TYPE_KEV) {
        // an option is read at its end token, the question at the last token
        for (size_t i = 0; i < tokens.size(); i++) {
            if (tokens[i] == token_marker) {
                task.decision.markers.push_back(i);
            }
        }
        if (task.decision.markers.size() != question.options.size()) {
            throw std::runtime_error("unexpected layout of the decision prompt");
        }
        task.decision.pointer = tokens.size() - 1;
    }
    task.tokens = server_tokens(tokens, false);
    set_label_pos();
}

void server_decision_context::fill_task_nemotron(const json & state, const server_decision_question & question, server_task & task) const {
    json options = json::array();
    for (size_t i = 0; i < question.options.size(); ++i) {
        const auto & opt = question.options[i];
        options.push_back(json{{"code", label_texts[i]}, {"label", opt.key}, {"meaning", opt.description}});
    }
    llama_tokens tokens;
    const auto append_part = [&](const char * part_name, std::string content) {
        // Transformers removes its private marking characters from user input.
        constexpr const char * control_token_start = "\xF3\xB0\x80\x80"; // U+F0000
        constexpr const char * control_token_end   = "\xF3\xB0\x80\x81"; // U+F0001
        string_replace_all(content, control_token_start, "");
        string_replace_all(content, control_token_end, "");
        autoparser::generation_params inputs;
        inputs.extra_context = {{"decision_content", std::move(content)}, {"decision_part", part_name}};
        const auto prompt = common_chat_template_direct_apply(*tmpl, inputs);
        for (const auto & part : prompt.parts) {
            for (const auto id : common_tokenize(vocab, part.text, false, true)) {
                if (part.is_input() && (llama_vocab_get_attr(vocab, id) & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN))) {
                    // Encode this spelling separately to preserve the trained BPE boundaries on both sides.
                    const auto plain = common_tokenize(vocab, llama_vocab_get_text(vocab, id), false, false);
                    tokens.insert(tokens.end(), plain.begin(), plain.end());
                } else {
                    tokens.push_back(id);
                }
            }
        }
    };

    auto prefix = decision_py_dumps(json{{"state", state}}, -1, ", ", ": ", false);
    auto suffix = decision_py_dumps(json{{"question", question.instructions}, {"options", std::move(options)}}, -1, ", ", ": ", false);
    prefix.pop_back();          // leave the outer JSON object open
    suffix.replace(0, 1, ", ");
    if (token_sep == LLAMA_TOKEN_NULL) {
        append_part("full", prefix + suffix);
    } else {
        append_part("state", std::move(prefix));
        tokens.push_back(token_sep);
        append_part("question", std::move(suffix));
        if (std::count(tokens.begin(), tokens.end(), token_sep) != 1) {
            throw std::runtime_error("decision prompt requires a single state-end token");
        }
    }
    if (tokens.empty() || tokens.back() != token_marker || std::count(tokens.begin(), tokens.end(), token_marker) != 1) {
        throw std::runtime_error("decision prompt requires a single trailing mask token");
    }
    if (tokens.size() > max_input_tokens) {
        throw std::invalid_argument(string_format("decision prompt exceeds the model limit of %zu tokens", max_input_tokens));
    }
    task.decision.labels.assign(labels.begin(), labels.begin() + question.options.size());
    task.tokens = server_tokens(tokens, false);
}

// the prompt is: [cls] question [sep] ([marker] option)* [sep] state [sep]
// options and question are cut to fit max_head_tokens, the same way the model was trained
void server_decision_context::fill_task_laya(llama_tokens & tokens, const server_decision_question & question, server_task & task) const {
    const size_t n_options = question.options.size();

    std::vector<size_t> markers;
    for (size_t i = 0; i < tokens.size(); i++) {
        if (tokens[i] == token_marker) {
            markers.push_back(i);
        }
    }
    const auto invalid = std::runtime_error("unexpected layout of the decision prompt");
    if (markers.size() != n_options || markers[0] < 2 || tokens[markers[0] - 1] != token_sep || tokens.back() != token_sep) {
        throw invalid;
    }
    const size_t head_end = markers[0] - 1;
    const size_t opts_end = std::find(tokens.begin() + markers.back(), tokens.end(), token_sep) - tokens.begin();
    if (opts_end + 1 >= tokens.size()) {
        throw invalid;
    }

    // marker + text of each option
    std::vector<llama_tokens> options;
    size_t n_options_tokens = 0;
    auto set_max = [&](size_t n_max) {
        n_options_tokens = 0;
        for (auto & opt : options) {
            opt.resize(std::min(opt.size(), n_max));
            n_options_tokens += opt.size();
        }
    };
    for (size_t i = 0; i < n_options; i++) {
        const size_t end = i + 1 < n_options ? markers[i + 1] : opts_end;
        options.emplace_back(tokens.begin() + markers[i], tokens.begin() + end);
    }
    set_max(max_option_tokens + 1);
    if (n_options_tokens + 16 > max_head_tokens) {
        // too many or too long options, shrink them evenly
        set_max(std::max((size_t) 4, (max_head_tokens - std::min(max_head_tokens, (size_t) 16)) / n_options));
    }
    const size_t n_question_max = std::max((size_t) 8, max_head_tokens - std::min(max_head_tokens, n_options_tokens));

    llama_tokens out;
    out.push_back(tokens[0]);
    out.insert(out.end(), tokens.begin() + 1, tokens.begin() + std::min(head_end, 1 + n_question_max));
    out.push_back(token_sep);
    for (const auto & opt : options) {
        task.decision.markers.push_back(out.size());
        out.insert(out.end(), opt.begin(), opt.end());
    }
    out.insert(out.end(), tokens.begin() + opts_end, tokens.end());
    tokens = std::move(out);

    // the output has one score per question type
    task.decision.column = question.type;
}

// each piece is cut to its budget as the model was trained (d1-omni prompt.py: encode), the state gets the room that is left
// the media come first, the text after them has a budget of its own
void server_decision_context::fill_task_d1omni(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const server_decision_question & question,
        size_t variant,
        const std::vector<raw_buffer> & files,
        mtmd_context * mctx,
        const mtmd_helper_init_opt & init_opt,
        server_task & task) const {
    const auto invalid = std::runtime_error("unexpected layout of the decision prompt");

    // the prompt depends on the kind of media, mtmd tells an audio clip from an image by its content
    std::string markers;
    server_tokens media(llama_tokens(), false);
    bool is_audio = false;
    if (!files.empty()) {
        for (size_t i = 0; i < files.size(); i++) {
            markers += get_media_marker();
        }
        media = process_mtmd_prompt(mctx, markers, files, init_opt);
        for (size_t i = 0; i < media.size(); i++) {
            if (media[i] == LLAMA_TOKEN_NULL) {
                const auto & chunk = media.find_chunk(i);
                is_audio = is_audio || mtmd_input_chunk_get_type(chunk.get()) == MTMD_INPUT_CHUNK_TYPE_AUDIO;
                i += mtmd_input_chunk_get_n_tokens(chunk.get()) - 1;
            }
        }
    }
    if (is_audio && files.size() > 1) {
        throw std::invalid_argument("a request has images or one audio clip, not both");
    }
    const size_t n_media = media.size();

    const std::string prompt = render(state, questions, question, variant, files.size(), is_audio);
    std::vector<std::string> pieces = string_split(prompt, D1OMNI_SEP);
    if (pieces.empty() || pieces[0] != markers) {
        throw invalid;
    }

    size_t n_max = D1OMNI_MAX_TOKENS;
    if (!files.empty()) {
        n_max = std::min(is_audio ? D1OMNI_MAX_TOKENS_AUDIO : D1OMNI_MAX_TOKENS_IMAGE, D1OMNI_MAX_TOKENS - std::min(D1OMNI_MAX_TOKENS, n_media));
        if (n_max < 64) {
            throw std::invalid_argument(string_format("the media take %zu of the %zu positions, send fewer images", n_media, D1OMNI_MAX_TOKENS));
        }
    }

    // the options get max(96, min(24 n + 32, max / 2)) tokens, shared evenly
    const int64_t n_options      = question.options.size();
    const int64_t n_budget       = std::max<int64_t>(96, std::min<int64_t>(24 * n_options + 32, n_max / 2));
    const int64_t n_option_max   = std::max<int64_t>(2, (n_budget - 3 * n_options) / n_options);
    const int64_t n_question_max = std::max<int64_t>(16, n_budget);

    llama_tokens head;  // before the state
    llama_tokens body;  // the state
    llama_tokens tail;  // after the state
    bool has_state = false;
    for (size_t i_piece = 1; i_piece < pieces.size(); i_piece++) {
        std::string piece = pieces[i_piece];
        int64_t n_piece_max = -1;
        bool is_state = false;
        if (string_starts_with(piece, D1OMNI_MARK_STATE)) {
            piece    = piece.substr(D1OMNI_MARK_STATE.size());
            is_state = true;
        } else if (string_starts_with(piece, D1OMNI_MARK_QUESTION)) {
            piece = piece.substr(D1OMNI_MARK_QUESTION.size());
            n_piece_max = n_question_max;
        } else if (string_starts_with(piece, D1OMNI_MARK_OPTION)) {
            piece = piece.substr(D1OMNI_MARK_OPTION.size());
            n_piece_max = n_option_max;
        }

        llama_tokens tokens = common_tokenize(vocab, piece, false, true);
        if (n_piece_max >= 0 && (int64_t) tokens.size() > n_piece_max) {
            tokens.resize(n_piece_max);
        }

        if (is_state) {
            if (has_state) {
                throw invalid;
            }
            body      = std::move(tokens);
            has_state = true;
        } else {
            llama_tokens & dst = has_state ? tail : head;
            dst.insert(dst.end(), tokens.begin(), tokens.end());
        }
    }
    if (!has_state) {
        throw invalid;
    }

    const size_t n_room = n_max - std::min(n_max, head.size() + tail.size());
    body.resize(std::min(body.size(), n_room));

    llama_tokens tokens = std::move(head);
    tokens.insert(tokens.end(), body.begin(), body.end());
    tokens.insert(tokens.end(), tail.begin(), tail.end());
    tokens.resize(std::min(tokens.size(), n_max));

    for (size_t i = 0; i < tokens.size(); i++) {
        if (tokens[i] == token_marker) {
            task.decision.markers.push_back(n_media + i);
        }
    }
    if ((int64_t) task.decision.markers.size() != n_options) {
        throw std::invalid_argument("the options do not fit in the context");
    }

    // the output has one score per question type
    task.decision.column = question.type;
    if (files.empty()) {
        task.tokens = server_tokens(tokens, false);
    } else {
        task.tokens = std::move(media);
        for (const llama_token token : tokens) {
            task.tokens.push_back(token);
        }
    }
}

std::vector<size_t> server_decision_set_tokens(const std::vector<server_task> & tasks) {
    std::vector<size_t> n_tokens = { 0 };
    for (const auto & task : tasks) {
        size_t n_state = 0;
        int32_t last = 0;
        for (const int32_t scope : task.decision.attn_scope) {
            if (scope == 0) {
                n_state++;
                continue;
            }
            if (scope != last) {
                n_tokens.push_back(0);
                last = scope;
            }
            n_tokens.back()++;
        }
        n_tokens[0] = n_state;
    }
    return n_tokens;
}

// lfm3-d1 packs the questions of a state as d1 attention.py pack_set does
std::vector<size_t> server_decision_context::split_sets(const std::vector<server_decision_question> & questions, const server_decision_params & params, const std::vector<size_t> & n_tokens, size_t n_ubatch) const {
    if (!is_lfm3_d1()) {
        return {};
    }
    // the logits of a prompt are kept for at most COMMON_DECISION_LFM3_D1_MAX_OUTPUTS positions
    auto n_max_positions = [&](size_t set_size) {
        size_t n_max = 0;
        for (size_t i = 0; i < questions.size(); i += set_size) {
            size_t n = 0;
            for (size_t j = i; j < std::min(questions.size(), i + set_size); j++) {
                n += decision_n_positions(questions[j]);
            }
            n_max = std::max(n_max, n);
        }
        return n_max;
    };
    auto fits_ubatch = [&](size_t set_size) {
        for (size_t i = 0; i < questions.size() && !n_tokens.empty(); i += set_size) {
            size_t n = n_tokens[0];
            for (size_t j = i; j < std::min(questions.size(), i + set_size); j++) {
                n += n_tokens[j + 1];
            }
            if (n > n_ubatch) {
                return false;
            }
        }
        return true;
    };
    // the largest set size that fits, so that the answers are the ones of the reference with this set size
    size_t set_size = params.set_size > 0 ? params.set_size : COMMON_DECISION_LFM3_D1_SET_SIZE;
    while (set_size > 1 && n_max_positions(set_size) > COMMON_DECISION_LFM3_D1_MAX_OUTPUTS) {
        if (params.set_size > 0) {
            throw std::invalid_argument(string_format("the questions of a set are read at more than %d positions, use a smaller \"set_size\"", COMMON_DECISION_LFM3_D1_MAX_OUTPUTS));
        }
        set_size--;
    }
    while (params.set_size == 0 && set_size > 1 && !fits_ubatch(set_size)) {
        set_size--;
    }

    std::vector<size_t> ends;
    for (size_t i = set_size; i < questions.size(); i += set_size) {
        ends.push_back(i);
    }
    ends.push_back(questions.size());
    return ends;
}

void server_decision_context::fill_task_set(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const std::vector<raw_buffer> & files,
        mtmd_context * mctx,
        const mtmd_helper_init_opt & init_opt,
        server_task & task) const {
    GGML_ASSERT(!questions.empty());

    std::string head = D1_HEAD;
    for (size_t i = 0; i < files.size(); i++) {
        head += get_media_marker();
    }
    auto suffix = [&](const server_decision_question & question) {
        const std::string lone = render(json(), questions, question, 0, files.size());
        if (!string_starts_with(lone, head)) {
            throw std::runtime_error("unexpected layout of the decision prompt");
        }
        return lone.substr(head.size());
    };

    mtmd_helper_init_opt opt = init_opt;
    opt.audio_resample_sinc = true;

    // the first question is its lone prompt
    fill_task(state, questions, questions[0], 0, files, mctx, init_opt, task);
    // its tokens, LLAMA_TOKEN_NULL at the positions of a spoken question's clip
    llama_tokens first = common_tokenize(vocab, suffix(questions[0]), false, true);
    if (decision_is_spoken(questions[0].instructions)) {
        std::vector<raw_buffer> audio;
        const json input_audio = json_value(questions[0].instructions, "input_audio", json::object());
        decision_load_audio(input_audio.contains("data") ? input_audio.at("data") : json(), audio, DECISION_MAX_MEDIA_D1);
        const server_tokens tokens = process_mtmd_prompt(mctx, suffix(questions[0]), audio, opt);
        first.clear();
        for (size_t i = 0; i < tokens.size(); i++) {
            first.push_back(tokens[i]);
        }
    }
    // the group of the first question must be the end of its prompt, the tokenizer must not merge across it
    const size_t n_first = first.size();
    if (n_first >= task.tokens.size()) {
        throw std::runtime_error("unexpected layout of the decision prompt");
    }
    for (size_t i = 0; i < n_first; i++) {
        if (task.tokens[task.tokens.size() - n_first + i] != first[i]) {
            throw std::runtime_error("unexpected layout of the decision prompt");
        }
    }
    task.decision.attn_scope.assign(task.tokens.size(), 0);
    std::fill(task.decision.attn_scope.end() - n_first, task.decision.attn_scope.end(), 1);

    for (size_t k = 1; k < questions.size(); k++) {
        const std::string text = (state.is_null() ? "" : D1_HEADER) + suffix(questions[k]);
        const bool is_spoken = decision_is_spoken(questions[k].instructions);
        const size_t n_before = task.tokens.size();
        if (is_spoken) {
            // the clip of a spoken question is heard where its text would be
            std::vector<raw_buffer> audio;
            const json input_audio = json_value(questions[k].instructions, "input_audio", json::object());
            decision_load_audio(input_audio.contains("data") ? input_audio.at("data") : json(), audio, DECISION_MAX_MEDIA_D1);
            const server_tokens tokens = process_mtmd_prompt(mctx, text, audio, opt);
            if (!task.tokens.has_mtmd) {
                task.tokens = server_tokens(task.tokens.get_text_tokens(), true);
            }
            for (size_t i = 0; i < tokens.size();) {
                if (tokens[i] != LLAMA_TOKEN_NULL) {
                    task.tokens.push_back(tokens[i++]);
                    continue;
                }
                const auto & chunk = tokens.find_chunk(i);
                task.tokens.push_back(chunk.get());
                i += mtmd_input_chunk_get_n_tokens(chunk.get());
            }
        } else {
            for (const llama_token token : common_tokenize(vocab, text, false, true)) {
                task.tokens.push_back(token);
            }
        }
        task.decision.attn_scope.resize(task.tokens.size(), k + 1);
        GGML_ASSERT(task.tokens.size() > n_before);

        std::vector<llama_tokens> groups;
        std::vector<int32_t>      offsets;
        d1_readout(questions[k], !files.empty() || is_spoken, groups, offsets);
        for (size_t i = 0; i < groups.size(); i++) {
            task.decision.labels.insert(task.decision.labels.end(), groups[i].begin(), groups[i].end());
            task.decision.label_groups.push_back(groups[i].size());
            task.decision.label_pos.push_back(task.tokens.size() - 1 + offsets[i]);
        }
    }
    decision_check_box_media(questions, task.tokens);

    // a read slot is a span: the model gives its score at each entry of the prompt
    for (size_t o = 0; o < task.decision.label_groups.size(); o++) {
        if (task.decision.label_groups[o] == 0) {
            task.decision.span.resize(task.tokens.size(), 0);
            task.decision.span_types.push_back(LLAMA_POOL_SPAN_TYPE_DECISION_READ);
            task.decision.span[task.decision.label_pos[o]] = task.decision.span_types.size();
        }
    }
}

// lfm3-d1 reads (d1 pointer.py, json_spans.py)

// true if s[a, b) is only python whitespace
static bool decision_is_blank(const std::string & s, size_t a, size_t b) {
    for (size_t i = a; i < b;) {
        if (!decision_py_isspace(decision_utf8_next(s, i))) {
            return false;
        }
    }
    return true;
}

// the start of the UTF-8 character at or before byte i, and the end of the one at or after it
static size_t decision_utf8_floor(const std::string & s, size_t i) {
    while (i > 0 && i < s.size() && (s[i] & 0xc0) == 0x80) {
        i--;
    }
    return i;
}

static size_t decision_utf8_ceil(const std::string & s, size_t i) {
    while (i < s.size() && (s[i] & 0xc0) == 0x80) {
        i++;
    }
    return i;
}

// the strings of a JSON text, without their quotes, and their RFC 6901 paths (json_spans.py string_paths)
static void decision_json_paths(const std::string & text, size_t & at, const std::string & path, std::vector<std::tuple<size_t, size_t, std::string>> & out, int depth = 0) {
    const auto invalid = std::runtime_error("unexpected JSON state");
    if (depth > RECURSIVE_LIMIT) {
        throw invalid;
    }
    auto skip = [&]() {
        while (at < text.size() && std::isspace((unsigned char) text[at])) {
            at++;
        }
    };
    // a string from its opening quote, at moves past its closing quote
    auto string_end = [&]() {
        size_t end = at + 1;
        while (end < text.size() && text[end] != '"') {
            end += text[end] == '\\' ? 2 : 1;
        }
        if (end >= text.size()) {
            throw invalid;
        }
        return end;
    };
    skip();
    if (at >= text.size()) {
        throw invalid;
    }
    if (text[at] == '{' || text[at] == '[') {
        const bool is_object = text[at] == '{';
        const char close = is_object ? '}' : ']';
        at++;
        skip();
        for (size_t index = 0; at < text.size() && text[at] != close; index++) {
            std::string name = std::to_string(index);
            if (is_object) {
                if (text[at] != '"') {
                    throw invalid;
                }
                const size_t end = string_end();
                name = json::parse(text.substr(at, end + 1 - at)).get<std::string>();
                string_replace_all(name, "~", "~0");
                string_replace_all(name, "/", "~1");
                at = end + 1;
                skip();
                if (at >= text.size() || text[at] != ':') {
                    throw invalid;
                }
                at++;
            }
            decision_json_paths(text, at, path + "/" + name, out, depth + 1);
            skip();
            if (at < text.size() && text[at] == ',') {
                at++;
                skip();
            }
        }
        if (at >= text.size()) {
            throw invalid;
        }
        at++;
        return;
    }
    if (text[at] == '"') {
        const size_t end = string_end();
        out.emplace_back(at + 1, end, path);
        at = end + 1;
        return;
    }
    while (at < text.size() && text[at] != ',' && text[at] != ']' && text[at] != '}' && !std::isspace((unsigned char) text[at])) {
        at++;
    }
}

server_decision_state_map server_decision_context::d1_state_map(const json & state, const server_task & task) const {
    const auto invalid = std::runtime_error("unexpected layout of the decision prompt");

    // the text of each entry of the state prefix (attn scope 0), a media entry has none
    const auto & scope = task.decision.attn_scope;
    std::string prefix;
    std::vector<std::pair<size_t, size_t>> pieces;
    for (size_t i = 0; i < task.tokens.size() && i < scope.size() && scope[i] == 0; i++) {
        const size_t a = prefix.size();
        if (task.tokens[i] != LLAMA_TOKEN_NULL) {
            prefix += common_token_to_piece(vocab, task.tokens[i], true);
        }
        pieces.emplace_back(a, prefix.size());
    }

    server_decision_state_map map;

    // the state ends the prefix, before the header of the first question
    // its escapes of special tokens map to the bytes they follow
    size_t start = prefix.size();
    size_t stop  = start;
    std::vector<size_t> boundaries = { 0 };
    if (!state.is_null()) {
        map.text = state.is_string() ? state.get<std::string>() : decision_py_dumps(state, 2, ",", ": ", false);
        const std::string escaped = d1_break(map.text);
        const std::string tail    = escaped + "\n\n\n" + D1_HEADER;
        if (!string_ends_with(prefix, tail)) {
            throw invalid;
        }
        start = prefix.size() - tail.size();
        stop  = start + escaped.size();

        static const std::string zwsp = "\xE2\x80\x8B";
        boundaries.clear();
        size_t j = 0;
        for (size_t i = 0; i < escaped.size();) {
            if (escaped.compare(i, zwsp.size(), zwsp) == 0 && map.text.compare(j, zwsp.size(), zwsp) != 0) {
                boundaries.insert(boundaries.end(), zwsp.size(), j);
                i += zwsp.size();
            } else if (j < map.text.size() && escaped[i] == map.text[j]) {
                boundaries.push_back(j++);
                i++;
            } else {
                throw invalid;
            }
        }
        if (j != map.text.size()) {
            throw invalid;
        }
        boundaries.push_back(j);

        if (!state.is_string()) {
            size_t at = 0;
            decision_json_paths(map.text, at, "", map.paths);
        }
    }

    // an entry is in the state if it writes state text, with whitespace at most around it
    size_t width = 1;
    for (size_t i = 0; i < pieces.size(); i++) {
        const auto [a, b] = pieces[i];
        const size_t lo = std::max(a, start);
        const size_t hi = std::min(b, stop);
        std::pair<int64_t, int64_t> span = { -1, -1 };
        if (lo < hi && decision_is_blank(prefix, a, lo) && decision_is_blank(prefix, hi, b)) {
            // a token with part of a character points at all of it
            const size_t left  = decision_utf8_floor(map.text, boundaries[lo - start]);
            const size_t right = decision_utf8_ceil(map.text, boundaries[hi - start]);
            if (left < right && right <= map.text.size() && !decision_is_blank(map.text, left, right)) {
                span  = { (int64_t) left, (int64_t) right };
                width = i + 1;
            }
        }
        map.offsets.push_back(span);
    }
    if (map.offsets.empty() || map.offsets[0].first >= 0) {
        throw invalid;
    }
    map.offsets.resize(width);
    return map;
}

//
// joint prompt (clef)
//

// given to the template: text between the pieces of the prompt, and at the start of the span of a question or of an option
static const std::string CLEF_MARKER        = "<<clef:";
static const std::string CLEF_SEP           = "<<clef:sep>>";
static const std::string CLEF_MARK_QUESTION = "<<clef:question>>";
static const std::string CLEF_MARK_OPTION   = "<<clef:option>>";

void server_decision_context::fill_task_joint(
        const json & state,
        const std::vector<server_decision_question> & questions,
        const std::vector<raw_buffer> & files,
        mtmd_context * mctx,
        const mtmd_helper_init_opt & init_opt,
        server_task & task) const {
    json inp_questions = json::array();
    for (const auto & question : questions) {
        json options = json::array();
        for (const auto & opt : question.options) {
            options.push_back(json{
                {"key",         opt.key},
                {"description", opt.description},
            });
        }
        inp_questions.push_back(json{
            {"id",           question.id},
            {"type",         decision_question_type_name(question.type)},
            {"instructions", question.instructions},
            {"options",      options},
        });
    }

    // the template is given raw JSON values with sorted keys, and no marker in the input
    json inp = json{
        {"state",     state},
        {"questions", inp_questions},
    };
    inp = decision_replace_text(decision_sort_keys(inp), CLEF_MARKER, "<<clef ");

    // the model reads media grouped by kind: images, then audio, then video
    // clef-omni: mtmd lays out a video as Qwen3-VL does, the model was trained with the layout of the Qwen3-Omni processor
    const std::vector<raw_buffer> media = decision_order_media(files, init_opt, type != COMMON_DECISION_TYPE_CLEF_OMNI);

    // the template puts one media marker per file
    json images = json::array();
    if (!media.empty()) {
        inp = decision_replace_text(inp, get_media_marker(), " ");
        for (size_t i = 0; i < media.size(); i++) {
            images.push_back(get_media_marker());
        }
    }
    inp["images"]        = images;
    inp["sep"]           = CLEF_SEP;
    inp["mark_question"] = CLEF_MARK_QUESTION;
    inp["mark_option"]   = CLEF_MARK_OPTION;

    jinja::context ctx(tmpl->source());
    jinja::global_from_json(ctx, inp, false);
    jinja::runtime runtime(ctx);
    const jinja::value results = runtime.execute(tmpl->prog);
    const std::string prompt   = jinja::runtime::gather_string_parts(results)->as_string().str();

    const auto invalid = std::runtime_error("unexpected layout of the decision prompt");

    // the model was trained with the pieces tokenized one by one
    const std::vector<std::string> pieces = string_split(prompt, CLEF_SEP);
    size_t i_piece = 0;

    task.tokens = server_tokens(llama_tokens(), false);
    if (!media.empty()) {
        // the text before the images is tokenized with them, a vision token separates the pieces anyway
        std::string head;
        while (i_piece < pieces.size() && head.find(get_media_marker()) == std::string::npos) {
            head += pieces[i_piece++];
        }
        if (head.find(get_media_marker()) == std::string::npos || head.find(CLEF_MARKER) != std::string::npos) {
            throw invalid;
        }
        task.tokens = process_mtmd_prompt(mctx, head, media, init_opt);
        task.decision.span.resize(task.tokens.size(), 0);
    }

    size_t i_question = 0;
    size_t n_scores   = 0;
    for (; i_piece < pieces.size(); i_piece++) {
        std::string piece = pieces[i_piece];
        int32_t type = LLAMA_POOL_SPAN_TYPE_DEFAULT;
        if (string_starts_with(piece, CLEF_MARK_QUESTION)) {
            piece = piece.substr(CLEF_MARK_QUESTION.size());
            if (i_question >= questions.size()) {
                throw invalid;
            }
            switch (questions[i_question++].type) {
                case SERVER_DECISION_QUESTION_NOUL:   type = LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_NOUL;   break;
                case SERVER_DECISION_QUESTION_CHOICE: type = LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_CHOICE; break;
                case SERVER_DECISION_QUESTION_SCORE:  type = LLAMA_POOL_SPAN_TYPE_DECISION_QUESTION_SCORE;  break;
                case SERVER_DECISION_QUESTION_NUMBER:
                case SERVER_DECISION_QUESTION_BOX:
                case SERVER_DECISION_QUESTION_BOXES:
                case SERVER_DECISION_QUESTION_READ:   throw invalid;
            }
        } else if (string_starts_with(piece, CLEF_MARK_OPTION)) {
            piece = piece.substr(CLEF_MARK_OPTION.size());
            type = LLAMA_POOL_SPAN_TYPE_DECISION_OPTION;
            n_scores++;
        }

        const llama_tokens piece_tokens = common_tokenize(vocab, piece, false, true);
        if (type != LLAMA_POOL_SPAN_TYPE_DEFAULT && piece_tokens.empty()) {
            throw std::invalid_argument("the instructions and the options of a question must not be empty");
        }
        for (const llama_token token : piece_tokens) {
            task.tokens.push_back(token);
        }

        // each question and each option is one span
        int32_t span = 0;
        if (type != LLAMA_POOL_SPAN_TYPE_DEFAULT) {
            task.decision.span_types.push_back(type);
            span = task.decision.span_types.size();
        }
        task.decision.span.resize(task.tokens.size(), span);
    }

    size_t n_options = 0;
    for (const auto & question : questions) {
        n_options += question.options.size();
    }
    if (i_question != questions.size() || n_scores != n_options) {
        throw invalid;
    }
    if (n_spans_max > 0 && task.decision.span_types.size() > n_spans_max) {
        throw std::invalid_argument(string_format("too many questions and options (%zu), the maximum is %u",
            task.decision.span_types.size(), n_spans_max));
    }
}

//
// answer
//

float server_decision_context::get_temperature(const server_decision_question & question) const {
    const size_t n = question.options.size();
    const std::string type_name = decision_question_type_name(question.type);

    // the temperature can depend on the number of options, the buckets are the ones used to fit it
    std::string bucket;
    if (type == COMMON_DECISION_TYPE_LEV) {
        bucket = n <= 8 ? "small" : n <= 26 ? "mid" : "large";
    } else {
        bucket = n <= 2 ? "2" : n <= 5 ? "3_5" : n <= 10 ? "6_10" : "11";
    }

    for (const auto & name : {type_name + "." + bucket, type_name}) {
        const auto it = temperatures.find(name);
        if (it != temperatures.end()) {
            return it->second;
        }
    }
    return 1.0f;
}

// confidence formulas are the ones published by TypeSafe

static double decision_confidence_choice(const std::vector<double> & probs) {
    if (probs.size() < 2) {
        return 1.0;
    }
    const double uniform = 1.0 / probs.size();
    const double p_max   = *std::max_element(probs.begin(), probs.end());
    return std::max(0.0, (p_max - uniform) / (1.0 - uniform));
}

static double decision_confidence_score(const std::vector<double> & probs) {
    if (probs.size() < 2) {
        return 1.0;
    }
    const size_t n    = probs.size();
    const size_t mode = std::max_element(probs.begin(), probs.end()) - probs.begin();

    // mean distance to the mode, relative to the one of a uniform distribution around its center
    double dist         = 0.0;
    double dist_uniform = 0.0;
    for (size_t i = 0; i < n; i++) {
        dist         += probs[i] * std::fabs((double) i - (double) mode);
        dist_uniform += std::fabs((double) i - (n - 1) / 2.0) / n;
    }
    return std::max(0.0, 1.0 - dist / dist_uniform);
}

// VLLM_DECISION2, VLLM_D3: normalized entropy, as in the reference implementation
static double decision_confidence_entropy(const std::vector<double> & probs) {
    if (probs.size() < 2) {
        return 1.0;
    }
    double entropy = 0.0;
    for (const double p : probs) {
        if (p > 0.0) {
            entropy -= p * std::log(p);
        }
    }
    return std::max(0.0, std::min(1.0, 1.0 - entropy / std::log((double) probs.size())));
}

double server_decision_context::get_decision_confidence(server_decision_question_type question_type, const std::vector<double> & probs) const {
    if (type == COMMON_DECISION_TYPE_VLLM_DECISION2 || type == COMMON_DECISION_TYPE_VLLM_D3) {
        return decision_confidence_entropy(probs);
    }
    // lfm3-d1: the probability of the answer (d1 api.py)
    if (is_lfm3_d1()) {
        return *std::max_element(probs.begin(), probs.end());
    }
    switch (question_type) {
        case SERVER_DECISION_QUESTION_CHOICE: return decision_confidence_choice(probs);
        case SERVER_DECISION_QUESTION_SCORE:  return decision_confidence_score(probs);
        case SERVER_DECISION_QUESTION_NOUL:   break;
        case SERVER_DECISION_QUESTION_NUMBER:
        case SERVER_DECISION_QUESTION_BOX:
        case SERVER_DECISION_QUESTION_BOXES:
        case SERVER_DECISION_QUESTION_READ:   break;
    }
    throw std::runtime_error("no confidence for this question type");
}

// lfm3-d1: value through increasing knots, linear between them, flat past the ends (d1 calibration.py)
static double decision_through(const std::vector<std::pair<double, double>> & knots, double value) {
    if (knots.empty()) {
        return value;
    }
    const size_t i = std::lower_bound(knots.begin(), knots.end(), value, [](const auto & knot, double v) { return knot.first < v; }) - knots.begin();
    if (i == 0) {
        return knots.front().second;
    }
    if (i == knots.size()) {
        return knots.back().second;
    }
    const auto & [a, pa] = knots[i - 1];
    const auto & [b, pb] = knots[i];
    return pa + (value - a) * (pb - pa) / (b - a);
}

// lfm3-d1: a box is [top, bottom, left, right] in fractions of the picture (d1 box.py)
using decision_box = std::array<double, 4>;

static std::vector<double> decision_softmax(const float * scores, size_t n) {
    const double s_max = *std::max_element(scores, scores + n);
    std::vector<double> probs(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; i++) {
        probs[i] = std::exp((double) scores[i] - s_max);
        sum += probs[i];
    }
    for (double & p : probs) {
        p /= sum;
    }
    return probs;
}

// two edges of one axis, crossed ones become one bin about their middle
static std::pair<double, double> decision_box_ordered(double a, double b, double step) {
    if (a < b) {
        return { a, b };
    }
    const double half   = step / 2;
    const double middle = std::min(1 - half, std::max(half, (a + b) / 2));
    return { middle - half, middle + half };
}

static decision_box decision_box_rectangle(const decision_box & edges, double step) {
    const auto [top, bottom] = decision_box_ordered(edges[0], edges[1], step);
    const auto [left, right] = decision_box_ordered(edges[2], edges[3], step);
    return { top, bottom, left, right };
}

static double decision_box_iou(const decision_box & a, const decision_box & b) {
    const double overlap = std::max(0.0, std::min(a[1], b[1]) - std::max(a[0], b[0])) * std::max(0.0, std::min(a[3], b[3]) - std::max(a[2], b[2]));
    return overlap / ((a[1] - a[0]) * (a[3] - a[2]) + (b[1] - b[0]) * (b[3] - b[2]) - overlap);
}

// the share of boxes drawn from the edge distributions that overlap the box, IoU >= 0.5
// the draws are the first 512 points of the Halton sequence in 4 dimensions
static double decision_box_confidence(const std::array<std::vector<double>, 4> & edges, const decision_box & box, const std::vector<double> & values, double step) {
    static const size_t n_draws = 512;
    std::array<std::vector<double>, 4> cdfs;
    for (size_t k = 0; k < 4; k++) {
        double mass = 0.0;
        for (const double p : edges[k]) {
            mass += p;
            cdfs[k].push_back(mass);
        }
    }
    size_t hits = 0;
    for (size_t i = 1; i <= n_draws; i++) {
        decision_box drawn;
        const int bases[4] = { 2, 3, 5, 7 };
        for (size_t k = 0; k < 4; k++) {
            double u = 0.0;
            double scale = 1.0;
            for (size_t j = i; j > 0; j /= bases[k]) {
                scale /= bases[k];
                u += (j % bases[k]) * scale;
            }
            const size_t at = std::lower_bound(cdfs[k].begin(), cdfs[k].end(), u) - cdfs[k].begin();
            drawn[k] = values[std::min(values.size() - 1, at)];
        }
        hits += decision_box_iou(decision_box_rectangle(drawn, step), box) >= 0.5;
    }
    return (double) hits / n_draws;
}

static json decision_box_json(const decision_box & box) {
    return json{
        {"top",    box[0]},
        {"bottom", box[1]},
        {"left",   box[2]},
        {"right",  box[3]},
    };
}

// lfm3-d1: the option of a choice that says the answerer does not know (d1 api.py abstain_option), -1 if none
static int decision_abstain_option(const server_decision_question & question, std::string (*text_of)(const json &)) {
    static const std::vector<std::string> idk_texts = { "i don't know", "i do not know", "i don't know the answer", "i do not know the answer" };
    for (size_t i = 0; i < question.options.size(); i++) {
        const json & desc = question.options[i].description;
        std::string text = decision_py_rstrip(decision_py_lstrip(decision_is_truthy(desc) ? text_of(desc) : question.options[i].key));
        std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
        string_replace_all(text, "\xE2\x80\x99", "'");
        while (!text.empty() && (text.back() == '.' || text.back() == '!')) {
            text.pop_back();
        }
        if (std::find(idk_texts.begin(), idk_texts.end(), text) != idk_texts.end()) {
            return i;
        }
    }
    return -1;
}

// lfm3-d1: the answer of a read from the scores of its start and end slots (d1 pointer.py spans, read; api.py answer)
// scores: the start row, then the end row, each over the entries of the state prefix
static json decision_d1_read(const server_decision_question & question, const std::vector<float> & scores, const server_decision_state_map & map,
        const std::vector<std::pair<double, double>> & table) {
    const size_t n_prefix = scores.size() / 2;
    const size_t width    = map.offsets.size();
    if (scores.size() % 2 != 0 || width == 0 || width > n_prefix) {
        throw std::runtime_error("decision result does not match the state");
    }
    auto is_valid = [&](size_t i) {
        return i == 0 || map.offsets[i].first >= 0;
    };
    // log softmax over the entries a read can point at
    auto log_probs = [&](const float * row) {
        double max = -INFINITY;
        for (size_t i = 0; i < width; i++) {
            if (is_valid(i)) {
                max = std::max(max, (double) row[i]);
            }
        }
        double sum = 0.0;
        for (size_t i = 0; i < width; i++) {
            if (is_valid(i)) {
                sum += std::exp(row[i] - max);
            }
        }
        std::vector<double> res(width, -INFINITY);
        for (size_t i = 0; i < width; i++) {
            if (is_valid(i)) {
                res[i] = row[i] - max - std::log(sum);
            }
        }
        return res;
    };
    const std::vector<double> start = log_probs(scores.data());
    const std::vector<double> end   = log_probs(scores.data() + n_prefix);

    // found if entry 0 (nothing) is not the start, then the likeliest span of at most max_tokens entries
    const double found_raw  = -std::expm1(start[0]);
    const size_t max_tokens = question.read_type == "text" ? 512 : 32;
    size_t first = 0;
    size_t last  = 0;
    if (width > 1 && found_raw >= 0.5) {
        const size_t cap = std::min(max_tokens, width - 1);
        double best = -INFINITY;
        for (size_t a = 1; a < width; a++) {
            size_t e_best  = a;
            double e_score = -INFINITY;
            for (size_t e = a; e < std::min(width, a + cap); e++) {
                if (end[e] > e_score) {
                    e_score = end[e];
                    e_best  = e;
                }
            }
            if (start[a] + e_score > best) {
                best  = start[a] + e_score;
                first = a;
                last  = e_best;
            }
        }
    }

    // the span in the state text: no whitespace around it, inside the one JSON string it starts or ends in
    json text = nullptr;
    json span = nullptr;
    json path = nullptr;
    if (first != 0) {
        if (!is_valid(first) || !is_valid(last) || last < first) {
            throw std::runtime_error("invalid read span");
        }
        size_t a = map.offsets[first].first;
        size_t b = map.offsets[last].second;
        for (size_t i = a; i < b;) {
            const size_t next = i;
            if (!decision_py_isspace(decision_utf8_next(map.text, i))) {
                a = next;
                break;
            }
            a = i;
        }
        while (b > a) {
            size_t prev = decision_utf8_floor(map.text, b - 1);
            size_t i    = prev;
            if (!decision_py_isspace(decision_utf8_next(map.text, i))) {
                break;
            }
            b = prev;
        }
        std::vector<std::tuple<size_t, size_t, std::string>> held;
        for (const auto & p : map.paths) {
            if (std::get<0>(p) < b && a < std::get<1>(p)) {
                held.push_back(p);
            }
        }
        if (held.size() == 1) {
            a = std::max(a, std::get<0>(held[0]));
            b = std::min(b, std::get<1>(held[0]));
            path = std::get<2>(held[0]);
            // the characters of the JSON string, not their escapes, unless the span cuts one
            const std::string escaped = map.text.substr(a, b - a);
            try {
                text = json::parse("\"" + escaped + "\"").get<std::string>();
            } catch (const std::exception &) {
                text = escaped;
            }
        } else {
            text = map.text.substr(a, b - a);
        }
        // python offsets count characters
        auto n_chars = [&](size_t n) {
            size_t count = 0;
            for (size_t i = 0; i < n; count++) {
                decision_utf8_next(map.text, i);
            }
            return count;
        };
        span = json::array({ n_chars(a), n_chars(b) });
    }

    const double found   = decision_through(table, found_raw);
    const bool   present = found >= 0.5;
    if (!present) {
        text = nullptr;
        span = nullptr;
    }

    // a number or a date is the text as written, the client parses it
    json res = {
        {"type",  question.read_type},
        {"text",  text},
        {"span",  span},
        {"found", found},
    };
    if (present && !path.is_null()) {
        res["path"] = path;
    }
    if (question.read_type == "number") {
        res["unit"] = question.unit;
    }
    return res;
}

json server_decision_context::format_answer(const server_decision_question & question, const std::vector<std::vector<float>> & scores, bool has_media, const server_decision_params & params,
        const server_decision_state_map * state_map) const {
    const size_t n = n_outputs(question);
    if (scores.size() != n_variants(question)) {
        throw std::runtime_error("decision result does not match the number of variants");
    }

    // lfm3-d1: a typed answer is read without temperature, then through its calibration table (d1 api.py)
    if (question.type == SERVER_DECISION_QUESTION_READ) {
        if (state_map == nullptr) {
            throw std::runtime_error("a read needs the state map");
        }
        const auto it = calibration.find("found:" + question.read_type);
        return decision_d1_read(question, scores[0], *state_map, it == calibration.end() ? std::vector<std::pair<double, double>>() : it->second);
    }
    if (decision_is_typed(question)) {
        const auto & s = scores[0];
        if (s.size() != n) {
            throw std::runtime_error("decision result does not match the number of options");
        }
        if (std::any_of(s.begin(), s.end(), [](float v) { return std::isnan(v) || v == INFINITY; })) {
            throw std::runtime_error("the model could not evaluate the decision");
        }
        auto get_table = [&](const std::string & name) {
            const auto it = calibration.find(name);
            return it == calibration.end() ? std::vector<std::pair<double, double>>() : it->second;
        };

        if (question.type == SERVER_DECISION_QUESTION_BOX || question.type == SERVER_DECISION_QUESTION_BOXES) {
            const server_decision_question & grid = d1_edge_grid;
            const std::vector<double> values = decision_grid(grid);
            const double step = (grid.high - grid.low) / (grid.n_values - 1);

            // each block is the presence (yes, no), then the distributions of the 4 edges
            const size_t n_block = 2 + 4 * grid.n_values;
            auto read_block = [&](size_t b, std::array<std::vector<double>, 4> & edges, decision_box & box) {
                for (size_t k = 0; k < 4; k++) {
                    edges[k] = decision_softmax(s.data() + b * n_block + 2 + k * grid.n_values, grid.n_values);
                    double mass = 0.0;
                    box[k] = values.back();
                    for (size_t i = 0; i < grid.n_values; i++) {
                        mass += edges[k][i];
                        if (mass >= 0.5) {
                            box[k] = values[i];
                            break;
                        }
                    }
                }
                box = decision_box_rectangle(box, step);
            };
            auto p_present = [&](size_t b) {
                return decision_softmax(s.data() + b * n_block, 2)[0];
            };

            std::array<std::vector<double>, 4> edges;
            decision_box box;
            if (question.type == SERVER_DECISION_QUESTION_BOX) {
                const double found = decision_through(get_table("found:box"), p_present(0));
                if (found < 0.5) {
                    return json{{"type", "box"}, {"box", nullptr}, {"found", found}, {"confidence", 0.0}};
                }
                read_block(0, edges, box);
                return json{
                    {"type",       "box"},
                    {"box",        decision_box_json(box)},
                    {"found",      found},
                    {"confidence", decision_through(get_table("box"), decision_box_confidence(edges, box, values, step))},
                };
            }

            // block k is present if there are at least k instances, so the presence does not increase
            const auto table_found = get_table("found:boxes");
            const auto table_conf  = get_table("boxes");
            json presence = json::array();
            std::vector<std::pair<decision_box, json>> found_boxes;
            double below = 1.0;
            bool is_cut = false;
            for (size_t b = 0; b < question.n_blocks; b++) {
                below = std::min(below, decision_through(table_found, p_present(b)));
                presence.push_back(below);
                is_cut = is_cut || below < 0.5;
                if (!is_cut) {
                    read_block(b, edges, box);
                    found_boxes.emplace_back(box, json{
                        {"box",        decision_box_json(box)},
                        {"found",      below},
                        {"confidence", decision_through(table_conf, decision_box_confidence(edges, box, values, step))},
                    });
                }
            }
            // in reading order: left edge, then top
            std::stable_sort(found_boxes.begin(), found_boxes.end(), [](const auto & a, const auto & b) {
                return std::make_pair(a.first[2], a.first[0]) < std::make_pair(b.first[2], b.first[0]);
            });
            json boxes = json::array();
            for (const auto & item : found_boxes) {
                boxes.push_back(item.second);
            }
            return json{
                {"type",     "boxes"},
                {"boxes",    boxes},
                {"count",    found_boxes.size()},
                {"at_least", !found_boxes.empty() && found_boxes.size() == question.n_blocks},
                {"presence", presence},
            };
        }

        if (question.multiple) {
            const auto table = get_table("multiple");
            json choices       = json::array();
            json probabilities = json::object();
            for (size_t i = 0; i < question.options.size(); i++) {
                const double p = decision_through(table, 1.0 / (1.0 + std::exp((double) s[2 * i + 1] - s[2 * i])));
                if (p >= 0.5) {
                    choices.push_back(question.options[i].key);
                }
                probabilities[question.options[i].key] = p;
            }
            return json{
                {"type",          "choice"},
                {"choices",       choices},
                {"probabilities", probabilities},
            };
        }

        // the quantiles are read at the levels the table gives (d1 grid.py)
        auto table = get_table("estimate");
        for (auto & knot : table) {
            std::swap(knot.first, knot.second);
        }
        const std::vector<double> probs  = decision_softmax(s.data(), n);
        const std::vector<double> values = decision_grid(question);
        const double levels[3] = { decision_through(table, 0.1), decision_through(table, 0.5), decision_through(table, 0.9) };
        double quantiles[3] = { values.back(), values.back(), values.back() };
        bool   is_set[3]    = { false, false, false };
        double mass = 0.0;
        for (size_t i = 0; i < n; i++) {
            mass += probs[i];
            for (size_t k = 0; k < 3; k++) {
                if (!is_set[k] && mass >= levels[k]) {
                    quantiles[k] = values[i];
                    is_set[k]    = true;
                }
            }
        }
        return json{
            {"type",     "number"},
            {"number",   quantiles[1]},
            {"interval", json::array({quantiles[0], quantiles[2]})},
            {"unit",     question.unit},
        };
    }

    // softmax over the outputs of each variant, then the average of the variants
    // lfm2-d1-omni: image and audio answers are not calibrated
    float temperature = has_media && type == COMMON_DECISION_TYPE_LFM2_D1_OMNI ? 1.0f : get_temperature(question);
    // a model can have its own temperature for requests with media
    const auto it_image = temperatures.find("image");
    if (has_media && it_image != temperatures.end()) {
        temperature = it_image->second;
    }
    std::vector<double> probs(n, 0.0);
    for (size_t v = 0; v < scores.size(); v++) {
        const auto & s = scores[v];
        if (s.size() != n) {
            throw std::runtime_error("decision result does not match the number of options");
        }
        // a joint head returns NaN if it could not use the decision order, +inf would make the softmax NaN
        if (std::any_of(s.begin(), s.end(), [](float v) { return std::isnan(v) || v == INFINITY; })) {
            throw std::runtime_error("the model could not evaluate the decision");
        }
        std::vector<double> logits(s.begin(), s.end());
        if (question.type == SERVER_DECISION_QUESTION_SCORE && score_bias.count(n) > 0) {
            for (size_t i = 0; i < n; i++) {
                logits[i] += score_bias.at(n)[i];
            }
        }
        const double logit_max = *std::max_element(logits.begin(), logits.end());
        std::vector<double> p(n);
        double sum = 0.0;
        for (size_t i = 0; i < n; i++) {
            p[i] = std::exp((logits[i] - logit_max) / temperature);
            sum += p[i];
        }
        for (size_t i = 0; i < n; i++) {
            // the second variant is in the reverse order
            probs[v == 0 ? i : n - 1 - i] += p[i] / sum / scores.size();
        }
    }

    json answer = json{{"type", decision_question_type_name(question.type)}};

    if (question.type == SERVER_DECISION_QUESTION_NOUL) {
        if (type == COMMON_DECISION_TYPE_LEV) {
            double expected = 0.0;
            for (size_t i = 0; i < n; i++) {
                expected += probs[i] * i / (n - 1);
            }
            answer["noul"] = expected;
            return answer;
        }
        for (size_t i = 0; i < n; i++) {
            if (question.options[i].key == "true") {
                answer["noul"] = probs[i];
            }
        }
        return answer;
    }

    json probabilities = json::object();
    for (size_t i = 0; i < n; i++) {
        probabilities[question.options[i].key] = probs[i];
    }

    if (question.type == SERVER_DECISION_QUESTION_CHOICE) {
        size_t best = std::max_element(probs.begin(), probs.end()) - probs.begin();
        // lfm3-d1: the "I don't know" option if the best other option has less than abstain_below of their mass (d1 api.py choice_index)
        const int abstain = params.abstain_below > 0.0 ? decision_abstain_option(question, decision_py_text) : -1;
        if (abstain >= 0) {
            double total = 0.0;
            double p_max = 0.0;
            for (size_t i = 0; i < n; i++) {
                if ((int) i != abstain) {
                    total += probs[i];
                    p_max  = std::max(p_max, probs[i]);
                }
            }
            if (total <= 0.0 || p_max < params.abstain_below * total) {
                best = abstain;
            }
        }
        answer["choice"]        = question.options[best].key;
        answer["probabilities"] = probabilities;
        answer["confidence"]    = abstain >= 0 ? probs[best] : get_decision_confidence(question.type, probs);
    } else {
        double expected = 0.0;
        json legend = json::object();
        for (size_t i = 0; i < n; i++) {
            expected += i * probs[i];
            const json & description = question.options[i].description;
            legend[question.options[i].key] = canonical_legend && !description.is_string() ? json(decision_sort_keys(description).dump()) : description;
        }
        // lfm3-d1: by default the median level, the first whose cumulative probability reaches one half (d1 api.py score_level)
        if (is_lfm3_d1() && params.score_readout == "median") {
            double mass = 0.0;
            size_t level = n - 1;
            for (size_t i = 0; i < n && mass < 0.5; i++) {
                mass += probs[i];
                level = i;
            }
            expected = (double) level;
        } else if (is_lfm3_d1() && params.score_readout == "argmax") {
            expected = (double) (std::max_element(probs.begin(), probs.end()) - probs.begin());
        }
        answer["score"]         = expected;
        answer["legend"]        = legend;
        answer["probabilities"] = probabilities;
        answer["confidence"]    = get_decision_confidence(question.type, probs);
    }
    return answer;
}

//
// shared prompt prefix
//

std::vector<server_task> server_decision_group_tasks(std::vector<server_task> && tasks, size_t n_slots) {
    n_slots = std::max(n_slots, (size_t) 1);

    std::vector<server_task> groups;
    for (size_t i = 0; i < tasks.size(); i += n_slots) {
        const size_t end = std::min(tasks.size(), i + n_slots);
        server_task & parent = tasks[i];

        // every task must have at least one token of its own to evaluate
        size_t n_shared = parent.tokens.size() - 1;
        for (size_t j = i + 1; j < end; j++) {
            n_shared = std::min(n_shared, parent.tokens.get_common_prefix(tasks[j].tokens));
            n_shared = std::min({n_shared, tasks[j].tokens.size() - 1, (size_t) parent.decision.pos_first(), (size_t) tasks[j].decision.pos_first()});
        }

        if (end - i < 2 || n_shared == 0) {
            for (size_t j = i; j < end; j++) {
                groups.push_back(std::move(tasks[j]));
            }
            continue;
        }

        parent.n_tokens_shared = n_shared;
        for (size_t j = i + 1; j < end; j++) {
            tasks[j].id_parent = parent.id;
            parent.child_tasks.push_back(std::move(tasks[j]));
        }
        groups.push_back(std::move(parent));
    }
    return groups;
}
