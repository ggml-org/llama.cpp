#pragma once

#include <cstdint>
#include <string>
#include <vector>

struct llama_vocab;
struct mtmd_context;
struct mtmd_batch;
struct mtmd_input_chunk;

struct mtmd_output_ctc {
    std::vector<float> data;
    int32_t n_rows = 0;
    int32_t n_cols = 0;
    int32_t n_frames_input = 0;
};

// valid until the batch is modified or freed; nullptr when CTC output is unavailable
const mtmd_output_ctc * mtmd_batch_get_output_ctc(const mtmd_batch * batch, const mtmd_input_chunk * chunk);
const char * mtmd_get_alignment_tokenizer_json(const mtmd_context * ctx);

struct mtmd_timed_word {
    std::string text;
    double start_s;
    double end_s;
};

std::vector<mtmd_timed_word> mtmd_align_word_timestamps(
        const std::string & transcript,
        const std::string & language,
        const llama_vocab * decoder_vocab,
        const std::string & alignment_tokenizer_json,
        const float * ctc_logits,
        int32_t n_frames_ctc,
        int32_t n_classes_ctc,
        int32_t n_frames_audio);
