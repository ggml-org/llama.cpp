#pragma once

#include "server-common.h"
#include "server-task.h"

#include <algorithm>
#include <map>
#include <memory>
#include <string>
#include <vector>

// typed decision models (TypeSafe /v1/systemone API)
// the model answers each question in one forward pass, no token is generated

enum server_decision_question_type {
    SERVER_DECISION_QUESTION_CHOICE,
    SERVER_DECISION_QUESTION_SCORE,
    SERVER_DECISION_QUESTION_NOUL,
    SERVER_DECISION_QUESTION_NUMBER, // lfm3-d1: an estimate on a grid of values
    SERVER_DECISION_QUESTION_BOX,    // lfm3-d1: where something is in the picture
    SERVER_DECISION_QUESTION_BOXES,  // lfm3-d1: every instance of something in the picture
    SERVER_DECISION_QUESTION_READ,   // lfm3-d1: a text, number or date read from the state
};

struct server_decision_option {
    std::string key;
    json description; // null if not provided
};

struct server_decision_question {
    std::string id;
    server_decision_question_type type;
    json instructions;
    std::vector<server_decision_option> options; // in the order of the model outputs

    // lfm3-d1
    bool   multiple = false;   // choice: each option is its own yes or no
    double low      = 0.0;     // number: the range of the grid
    double high     = 0.0;
    size_t n_values = 0;       // number: the size of the grid
    json   unit     = nullptr; // number: null or text
    size_t n_blocks = 0;       // boxes: the most instances read
    std::string read_type = ""; // read: "text", "number" or "date"
};

// lfm3-d1: where a read can point, the prompt entries that write the state (d1 pointer.py StatePositions)
struct server_decision_state_map {
    std::string text; // the state as the prompt writes it, without the escapes of special tokens

    // for each entry of the prompt up to the last one in the state: its bytes in text, {-1, -1} if it is not in it
    // entry 0 is never in it, a read points there when it finds nothing
    std::vector<std::pair<int64_t, int64_t>> offsets;

    // the bytes of each string of a JSON state, without the quotes, and its RFC 6901 path
    std::vector<std::tuple<size_t, size_t, std::string>> paths;
};

// lfm3-d1: the request options of d1 api.py
struct server_decision_params {
    std::string score_readout = "median"; // a score answer: "mean", "median" or "argmax" level
    double      abstain_below = 0.0;      // a choice picks its "I don't know" option if the best other one is below this share, 0 = off
    size_t      set_size      = 0;        // questions read in one pass, 0 = the model's
};

struct server_decision_context {
    common_decision_type type = COMMON_DECISION_TYPE_NONE;

    // max questions and options in one prompt, see llama_n_spans_max(), set after init()
    uint32_t n_spans_max = 0;

    // read the "<arch>.decision.*" metadata, type stays NONE if the model has none
    void init(const llama_model * model);

    // true if the questions of a request start with the same tokens, and the model can continue from them
    bool can_share_prompt() const {
        switch (type) {
            case COMMON_DECISION_TYPE_OPENJEV:
            case COMMON_DECISION_TYPE_GRANITE_SWITCH:
            case COMMON_DECISION_TYPE_LEV:
            case COMMON_DECISION_TYPE_KEV:
            case COMMON_DECISION_TYPE_NIMBLE:
            case COMMON_DECISION_TYPE_PPLX_DECIDER:
            case COMMON_DECISION_TYPE_VLLM_DECISION2:
            case COMMON_DECISION_TYPE_LFM2_D1:
            case COMMON_DECISION_TYPE_H2O_LIGHTNING:
                return true;
            default:
                return false;
        }
    }

    // true if all the questions of a request go in one prompt, see fill_task_joint()
    bool is_joint() const {
        return type == COMMON_DECISION_TYPE_CLEF || type == COMMON_DECISION_TYPE_CLEF_OMNI;
    }

    bool is_lfm3_d1() const {
        return type == COMMON_DECISION_TYPE_LFM3_D1 || type == COMMON_DECISION_TYPE_LFM3_D1_OMNI;
    }

    // true if the prompt of the model has a place for images
    bool can_use_images() const {
        switch (type) {
            case COMMON_DECISION_TYPE_OPENJEV:
            case COMMON_DECISION_TYPE_CLEF:
            case COMMON_DECISION_TYPE_PPLX_DECIDER:
            case COMMON_DECISION_TYPE_VLLM_D3:
            case COMMON_DECISION_TYPE_LFM2_D1:
            case COMMON_DECISION_TYPE_LFM2_D1_OMNI:
            case COMMON_DECISION_TYPE_H2O_LIGHTNING:
            case COMMON_DECISION_TYPE_MINICPM_OCR_JEV:
            case COMMON_DECISION_TYPE_LFM3_D1:
            case COMMON_DECISION_TYPE_LFM3_D1_OMNI:
            case COMMON_DECISION_TYPE_CLEF_OMNI:
                return true;
            default:
                return false;
        }
    }

    // false for a decision-only model, it serves no text generation
    bool can_generate() const {
        const auto out = server_model_output_modalities(type, true, false);
        return std::find(out.begin(), out.end(), "text") != out.end();
    }

    // throw std::invalid_argument on bad input
    // support_audio_input: false if the server has no audio encoder, a spoken question is then rejected
    std::vector<server_decision_question> parse_questions(const json & body, bool support_audio_input) const;

    // throw std::invalid_argument on bad input
    server_decision_params parse_params(const json & body) const;

    // lfm3-d1: the state map of the prompt of a task made by fill_task_set()
    server_decision_state_map d1_state_map(const json & state, const server_task & task) const;

    // the state as the model reads it, done once per request; returns the state for most models
    json prepare_state(const json & state) const;

    // returns the state without its images, they are appended to files in order
    // images come from "files" (aliases "images" and "audio") and from the image_url and input_audio parts of a state made of chat messages
    // an image can be an audio clip if the model supports it
    json parse_state(const json & body, std::vector<raw_buffer> & files) const;

    // number of prompts that are evaluated to answer this question, each one shows the options in a different order
    size_t n_variants(const server_decision_question & question) const;

    // set the prompt of one variant of this question, and where to read its result
    // mctx is only used if there are files
    void fill_task(
            const json & state,
            const std::vector<server_decision_question> & questions,
            const server_decision_question & question,
            size_t variant,
            const std::vector<raw_buffer> & files,
            mtmd_context * mctx,
            const mtmd_helper_init_opt & init_opt,
            server_task & task) const;

    // set the prompt of all the questions, the result has the scores of all their options, in order
    // mctx is only used if there are files
    void fill_task_joint(
            const json & state,
            const std::vector<server_decision_question> & questions,
            const std::vector<raw_buffer> & files,
            mtmd_context * mctx,
            const mtmd_helper_init_opt & init_opt,
            server_task & task) const;

    // lfm3-d1: the end of each set of questions packed in one prompt, empty if each question has its own prompt
    // n_tokens: see server_decision_set_tokens(), if given the sets also fit in n_ubatch when the request has no "set_size"
    std::vector<size_t> split_sets(const std::vector<server_decision_question> & questions, const server_decision_params & params, const std::vector<size_t> & n_tokens = {}, size_t n_ubatch = 0) const;

    // set the prompt of these questions packed after their state, the result has the scores of all their options
    void fill_task_set(
            const json & state,
            const std::vector<server_decision_question> & questions,
            const std::vector<raw_buffer> & files,
            mtmd_context * mctx,
            const mtmd_helper_init_opt & init_opt,
            server_task & task) const;

    // number of scores in the result of a question
    size_t n_outputs(const server_decision_question & question) const;

    // scores: the raw model outputs of each variant
    // state_map: lfm3-d1, needed by a read
    json format_answer(const server_decision_question & question, const std::vector<std::vector<float>> & scores, bool has_media = false, const server_decision_params & params = {},
            const server_decision_state_map * state_map = nullptr) const;

private:
    const llama_vocab * vocab = nullptr;
    std::shared_ptr<const common_chat_template> tmpl; // the "systemone" template

    std::map<std::string, float> temperatures; // "<type>" or "<type>.<n_options bucket>"
    std::map<size_t, std::vector<float>> score_bias; // added to the scores of a score question, by number of levels
    std::map<std::string, std::vector<std::pair<double, double>>> calibration; // (raw, calibrated) knots of a typed answer, by name
    size_t n_options_max   = 0;
    size_t max_input_tokens = 0; // Nemotron decision read limit
    bool   noul_true_first = false; // noul options are [true, false] instead of [false, true]
    bool   noul_criteria_order = false; // noul options are in the order of the criteria keys, if given
    bool   choice_sorted   = false; // choice options are in the order of their keys
    bool   strict_payload  = false; // state, instructions and descriptions must be text, an object or an array
    bool   canonical_legend = false; // non-string score descriptions are returned as canonical JSON text

    // OPENJEV, LEV, NIMBLE, PPLX_DECIDER, VLLM_D3, H2O_LIGHTNING
    std::vector<llama_token> labels;
    std::vector<std::string> label_texts; // only if the label of an option is given to the template

    // LAYA, KEV
    llama_token token_marker      = LLAMA_TOKEN_NULL;
    llama_token token_sep         = LLAMA_TOKEN_NULL;
    std::string text_marker;
    size_t      max_head_tokens   = 0; // question + options
    size_t      max_option_tokens = 48;

    // LFM3_D1
    std::string d1_noul_tail; // what the template writes after the instructions of a noul question without criteria
    std::string d1_lead;      // what the template writes after the assistant header
    server_decision_question  d1_edge_grid;   // the values of a box edge
    std::vector<llama_tokens> d1_edge_groups; // the label tokens of each value, empty if box questions are not supported
    std::vector<std::string>  d1_edge_codes;  // the label text of each value, empty if the values are number tokens

    // H2O_LIGHTNING
    std::vector<std::string> quoted_spellings; // texts of the special tokens, quoted in the input, longest first
    std::string              quoted_first;     // the first bytes of these texts

    std::string render(
            const json & state,
            const std::vector<server_decision_question> & questions,
            const server_decision_question & question,
            size_t variant,
            size_t n_images,
            bool is_audio = false) const;
    json render_options(const server_decision_question & question, size_t variant) const;
    // LFM2_D1: label text and tokens of each option
    void d1_labels(const server_decision_question & question, std::vector<std::string> & texts, std::vector<llama_tokens> & groups) const;
    // LFM2_D1, LFM3_D1: label tokens of each output, and its position from the last token of the prompt
    void d1_readout(const server_decision_question & question, bool has_media, std::vector<llama_tokens> & groups, std::vector<int32_t> & offsets) const;
    // LFM3_D1: number question, the label tokens of each grid value if they are all single numbers
    bool d1_number_groups(const server_decision_question & question, std::vector<llama_tokens> & groups, double scale = 1.0) const;
    // LFM3_D1: the text of a typed question after its instructions, to the end of the prompt (d1 prompt.py)
    // slot_ends: if the answer is read at several places, the end of the text of each
    std::string d1_typed_text(const server_decision_question & question, bool has_media, std::vector<size_t> * slot_ends = nullptr) const;
    // H2O_LIGHTNING: the input of the template, its texts are rendered as the reference shim does
    json render_h2o(const json & state, const server_decision_question & question) const;
    std::string h2o_cut_state(const std::string & text) const;
    std::string h2o_quote(const std::string & text) const;
    // the texts of the tokens with these attributes, quoted_spellings and quoted_first
    void init_quoted_spellings(uint32_t attrs, size_t min_size);
    // LFM3_D1: a zero-width space after the first character of each special token text (d1 prompt.py: plain)
    std::string d1_break(const std::string & text) const;
    void fill_task_nemotron(const json & state, const server_decision_question & question, server_task & task) const;
    void fill_task_laya(llama_tokens & tokens, const server_decision_question & question, server_task & task) const;
    void fill_task_d1omni(
            const json & state,
            const std::vector<server_decision_question> & questions,
            const server_decision_question & question,
            size_t variant,
            const std::vector<raw_buffer> & files,
            mtmd_context * mctx,
            const mtmd_helper_init_opt & init_opt,
            server_task & task) const;

    float get_temperature(const server_decision_question & question) const;
    double get_decision_confidence(server_decision_question_type type, const std::vector<double> & probs) const;
};

// group the tasks so that the common prefix of their prompts is evaluated only once
// each group is one parent and its children, it takes at most n_slots slots
// note: the order of the tasks is preserved
std::vector<server_task> server_decision_group_tasks(std::vector<server_task> && tasks, size_t n_slots);

// lfm3-d1: number of tokens of the state, then of each question in order, from the tasks of fill_task_set()
std::vector<size_t> server_decision_set_tokens(const std::vector<server_task> & tasks);

// order the media as the joint head reads them: images, then audio, then video
// throw std::invalid_argument on a video if allow_video is false
std::vector<raw_buffer> decision_order_media(const std::vector<raw_buffer> & files, const mtmd_helper_init_opt & init_opt, bool allow_video = true);

// write "<|name|>" with U+00A6 in place of "|", so text from the request is not parsed as special tokens
std::string server_decision_escape_special_tokens(const std::string & text);
