#pragma once

#include "ggml.h"
#include "llama.h"
#include "llama-cpp.h"
#include "mtmd.h"

#include <algorithm>
#include <cctype>
#include <climits>
#include <cmath>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd-helper and its unit tests only !!!
// shared by mtmd-helper.cpp, mtmd-helper-gen.cpp, mtmd-helper-video-ffmpeg.cpp
// NOT part of the public mtmd-helper.h API

#define MTMD_HELPER_INTERNAL_HEADER

//
// logging
//

struct mtmd_helper_logger {
    ggml_log_callback default_callback = [](ggml_log_level level, const char * text, void * user_data) {
        (void) level;
        (void) user_data;
        fputs(text, stderr);
        fflush(stderr);
    };

    ggml_log_callback log_callback = default_callback;
    void * log_callback_user_data;

    void log_v(enum ggml_log_level level, const char * format, va_list args) {
        if (format == NULL) {
            return;
        }
        va_list args_copy;
        va_copy(args_copy, args);
        char buffer[128];
        int len = vsnprintf(buffer, 128, format, args);
        if (len < 128) {
            log_callback(level, buffer, log_callback_user_data);
        } else {
            char * buffer2 = (char *) calloc(len + 1, sizeof(char));
            vsnprintf(buffer2, len + 1, format, args_copy);
            buffer2[len] = 0;
            log_callback(level, buffer2, log_callback_user_data);
            free(buffer2);
        }
        va_end(args_copy);
    }

    void log(enum ggml_log_level level, const char * format, ...) {
        va_list args;
        va_start(args, format);
        log_v(level, format, args);
        va_end(args);
    }
};

// inline, so all TUs including this header share one instance
inline mtmd_helper_logger g_logger;

#define LOG_DBG(...) g_logger.log(GGML_LOG_LEVEL_DEBUG, __VA_ARGS__)
#define LOG_INF(...) g_logger.log(GGML_LOG_LEVEL_INFO,  __VA_ARGS__)
#define LOG_WRN(...) g_logger.log(GGML_LOG_LEVEL_WARN,  __VA_ARGS__)
#define LOG_ERR(...) g_logger.log(GGML_LOG_LEVEL_ERROR, __VA_ARGS__)

//
// video
//

struct mtmd_helper_video_decoder;

// only with MTMD_VIDEO; the user_data of open() is ffmpeg_bin_dir
const mtmd_helper_video_decoder * mtmd_helper_video_decoder_ffmpeg();

//
// embd batch
//

// helper struct to make working with embd batch easier
// note: this will be removed after llama_batch_ext refactoring
struct decode_embd_batch {
    int n_pos_per_embd;
    int n_mmproj_embd;
    int32_t n_tokens;
    const float * embd;              // [n_tokens, n_mmproj_embd], not owned
    std::vector<llama_pos> pos;      // [n_pos_per_embd, n_tokens], section-major
    std::vector<llama_pos> pos_view; // sliced positions of the last get_view()
    std::vector<int8_t>    logits;
    llama_seq_id seq_id = 0;

    llama_batch_ext_ptr batch; // rendered sub-batch, see render()

    decode_embd_batch(const float * embd, int32_t n_tokens, int n_pos_per_embd, int n_mmproj_embd)
            : n_pos_per_embd(n_pos_per_embd), n_mmproj_embd(n_mmproj_embd), n_tokens(n_tokens), embd(embd) {
        GGML_ASSERT(n_tokens > 0 && n_pos_per_embd > 0 && n_mmproj_embd > 0);
        pos   .resize((size_t) n_tokens * (size_t) n_pos_per_embd);
        logits.resize(n_tokens);
    }

    void set_position_normal(llama_pos pos_0, llama_seq_id seq_id) {
        this->seq_id = seq_id;
        for (int i = 0; i < n_tokens; i++) {
            pos[i] = pos_0 + i;
        }
    }

    // M-RoPE for image
    void set_position_mrope_2d(const std::vector<mtmd_decoder_pos> & rel_pos, llama_seq_id seq_id) {
        GGML_ASSERT(n_pos_per_embd == 4);
        GGML_ASSERT(!rel_pos.empty() && (int32_t)rel_pos.size() == n_tokens);
        this->seq_id = seq_id;
        for (int32_t i = 0; i < n_tokens; i++) {
            const size_t idx = (size_t) i;
            const size_t n   = (size_t) n_tokens;
            pos[idx        ] = rel_pos[i].t;
            pos[idx + n    ] = rel_pos[i].y;
            pos[idx + n * 2] = rel_pos[i].x;
            pos[idx + n * 3] = rel_pos[i].z;
        }
    }

    // M-RoPE for audio
    void set_position_mrope_1d(llama_pos pos_0, llama_seq_id seq_id) {
        GGML_ASSERT(n_pos_per_embd == 4);
        this->seq_id = seq_id;
        for (int i = 0; i < n_tokens; i++) {
            const size_t idx = (size_t) i;
            const size_t n   = (size_t) n_tokens;
            pos[idx        ] = pos_0 + i;
            pos[idx + n    ] = pos_0 + i;
            pos[idx + n * 2] = pos_0 + i;
            pos[idx + n * 3] = pos_0 + i;
        }
    }

    // describe the entries [offset, offset + n) with section-major positions
    mtmd_helper_embd_batch get_view(int offset, int n) {
        GGML_ASSERT(offset >= 0 && n > 0 && offset + n <= n_tokens);
        pos_view.clear();
        pos_view.reserve((size_t) n * (size_t) n_pos_per_embd);
        for (int j = 0; j < n_pos_per_embd; j++) {
            const size_t src = (size_t) j * (size_t) n_tokens + (size_t) offset;
            pos_view.insert(pos_view.end(), pos.data() + src, pos.data() + src + n);
        }
        return {
            /*n_tokens =*/ n,
            /*embd     =*/ embd + (size_t) offset * n_mmproj_embd,
            /*n_embd   =*/ n_mmproj_embd,
            /*pos      =*/ pos_view.data(),
            /*n_pos    =*/ n_pos_per_embd,
            /*seq_id   =*/ seq_id,
        };
    }

    // render the entries [offset, offset + n) into a batch owned by this object, ready for llama_process()
    llama_batch_ext * render(llama_context * lctx, int offset, int n) {
        GGML_ASSERT(offset >= 0 && n > 0 && offset + n <= n_tokens);
        if (!batch) {
            batch.reset(llama_batch_ext_init(lctx));
        }
        llama_batch_ext_clear(batch.get());
        for (int i = offset; i < offset + n; i++) {
            const llama_embd e = { embd + (size_t) i * n_mmproj_embd, 1, (size_t) n_mmproj_embd };
            const int32_t idx = llama_batch_ext_add_embd(batch.get(), seq_id, e);
            GGML_ASSERT(idx >= 0);

            llama_pos p[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
            for (int j = 0; j < n_pos_per_embd; j++) {
                p[j] = pos[(size_t) j * (size_t) n_tokens + (size_t) i];
            }
            llama_batch_ext_set_pos(batch.get(), idx, p);

            if (logits[i]) {
                llama_batch_ext_set_output_logits(batch.get(), idx, true);
            }
        }
        return batch.get();
    }
};

//
// wav
//

inline void mtmd_helper_put_bytes(std::vector<char> & buf, const void * p, size_t n) {
    const char * c = (const char *) p;
    buf.insert(buf.end(), c, c + n);
}

// data_sz == UINT32_MAX writes the "unknown length" sentinel (streaming), same as ffmpeg does on a pipe
// multi-channel PCM is interleaved
inline void mtmd_helper_wav16_header(std::vector<char> & buf, uint32_t data_sz, int32_t rate, uint16_t ch = 1) {
    const uint32_t riff_sz   = data_sz == UINT32_MAX ? UINT32_MAX : 36 + data_sz;
    const uint32_t fmt_sz    = 16, byte_rate = (uint32_t) rate * 2 * ch;
    const uint16_t fmt = 1, align = 2 * ch, bits = 16;
    const uint32_t rate32    = (uint32_t) rate;
    mtmd_helper_put_bytes(buf, "RIFF", 4); mtmd_helper_put_bytes(buf, &riff_sz, 4); mtmd_helper_put_bytes(buf, "WAVE", 4);
    mtmd_helper_put_bytes(buf, "fmt ", 4); mtmd_helper_put_bytes(buf, &fmt_sz, 4);
    mtmd_helper_put_bytes(buf, &fmt, 2); mtmd_helper_put_bytes(buf, &ch, 2); mtmd_helper_put_bytes(buf, &rate32, 4);
    mtmd_helper_put_bytes(buf, &byte_rate, 4); mtmd_helper_put_bytes(buf, &align, 2); mtmd_helper_put_bytes(buf, &bits, 2);
    mtmd_helper_put_bytes(buf, "data", 4); mtmd_helper_put_bytes(buf, &data_sz, 4);
}

inline void mtmd_helper_wav16_append_pcm(std::vector<char> & buf, const float * pcm, size_t n) {
    for (size_t i = 0; i < n; i++) {
        int16_t s = (int16_t) std::lround(std::max(-1.0f, std::min(1.0f, pcm[i])) * 32767.0f);
        mtmd_helper_put_bytes(buf, &s, 2);
    }
}

inline bool mtmd_helper_wav16_write(std::vector<char> & buf, const std::vector<float> & pcm, int32_t rate, uint16_t ch = 1) {
    // RIFF chunk sizes are 32-bit; refuse to emit a file with a truncated header
    if (pcm.size() > ((size_t) UINT32_MAX - 36) / 2) {
        return false;
    }
    mtmd_helper_wav16_header(buf, (uint32_t) (pcm.size() * 2), rate, ch);
    mtmd_helper_wav16_append_pcm(buf, pcm.data(), pcm.size());
    return true;
}

//
// pocket-tts
//

inline int mtmd_helper_count_words(const std::string & s) {
    int n = 0;
    bool in_word = false;
    for (char c : s) {
        if (c == ' ') {
            in_word = false;
        } else if (!in_word) {
            in_word = true;
            n++;
        }
    }
    return n;
}

// same normalization as prepare_text_prompt() in the reference, it affects quality
inline std::string mtmd_helper_pockettts_prepare_text(const std::string & in, bool pad_short) {
    std::string s;
    s.reserve(in.size() + 1);
    for (char c : in) {
        if (c == '\n' || c == '\r') {
            s += ' ';
        } else if (c == ';') {
            s += ',';
        } else {
            s += c;
        }
    }
    const size_t b = s.find_first_not_of(' ');
    const size_t e = s.find_last_not_of(' ');
    if (b == std::string::npos) {
        return "";
    }
    s = s.substr(b, e - b + 1);
    if (s[0] >= 'a' && s[0] <= 'z') {
        s[0] = (char) (s[0] - 'a' + 'A');
    }
    const unsigned char last = (unsigned char) s.back();
    if (std::isalnum(last)) {
        s += '.';
    }
    if (pad_short && mtmd_helper_count_words(s) < 5) {
        s = std::string(8, ' ') + s;
    }
    return s;
}

// cut after runs of boundary tokens, so punctuation stays with the sentence it ends
inline std::vector<std::vector<llama_token>> mtmd_helper_split_on(const std::vector<llama_token> & ids,
                                                                  const std::vector<llama_token> & boundary) {
    std::vector<std::vector<llama_token>> out;
    size_t start = 0;
    bool prev_was_boundary = false;
    for (size_t i = 0; i < ids.size(); i++) {
        const bool is_boundary = std::find(boundary.begin(), boundary.end(), ids[i]) != boundary.end();
        if (!is_boundary && prev_was_boundary) {
            out.emplace_back(ids.begin() + start, ids.begin() + i);
            start = i;
        }
        prev_was_boundary = is_boundary;
    }
    out.emplace_back(ids.begin() + start, ids.end());
    return out;
}

//
// drama3 / fish-s2
//

// offset of the leading speaker tag <|speaker:N|> after optional whitespace, npos without one
inline size_t mtmd_helper_speaker_tag_pos(const std::string & text) {
    const size_t lead = text.find_first_not_of(" \t\n\r\f\v");
    static const std::string open = "<|speaker:";
    if (lead == std::string::npos || text.compare(lead, open.size(), open) != 0) {
        return std::string::npos;
    }
    size_t i = lead + open.size();
    const size_t digits = i;
    while (i < text.size() && text[i] >= '0' && text[i] <= '9') {
        i++;
    }
    return i > digits && text.compare(i, 2, "|>") == 0 ? lead : std::string::npos;
}

// the speaker tag follows "Text: " directly (default speaker 0), an untagged target reuses it
inline void mtmd_helper_speaker_tag_apply(std::string & text, std::string & ref_text) {
    std::string tag = "<|speaker:0|>";
    const size_t lead = mtmd_helper_speaker_tag_pos(ref_text);
    if (lead == std::string::npos) {
        ref_text = tag + " " + ref_text;
    } else {
        ref_text = ref_text.substr(lead);
        tag = ref_text.substr(0, ref_text.find("|>") + 2);
    }
    if (mtmd_helper_speaker_tag_pos(text) == std::string::npos) {
        text = tag + " " + text;
    }
}

//
// voxcpm2
//

// chars of U+4E00..U+9FFF only, each is 3 bytes in UTF-8
inline bool mtmd_helper_is_cjk(const std::string & s) {
    if (s.empty() || s.size() % 3 != 0) {
        return false;
    }
    for (size_t i = 0; i < s.size(); i += 3) {
        const auto b0 = (unsigned char) s[i];
        const auto b1 = (unsigned char) s[i + 1];
        const auto b2 = (unsigned char) s[i + 2];
        if ((b0 & 0xF0) != 0xE0 || (b1 & 0xC0) != 0x80 || (b2 & 0xC0) != 0x80) {
            return false;
        }
        const uint32_t cp = ((b0 & 0x0F) << 12) | ((b1 & 0x3F) << 6) | (b2 & 0x3F);
        if (cp < 0x4E00 || cp > 0x9FFF) {
            return false;
        }
    }
    return true;
}

//
// moshi
//

// frame f has the semantic code of step f and the acoustic codes of step f + delay
// return false while the oldest semantic code still waits for its acoustic codes
inline bool mtmd_helper_moshi_delay_push(std::vector<int32_t> & cb0_hist, int delay,
                                         const std::vector<int32_t> & codes, std::vector<int32_t> & frame) {
    cb0_hist.push_back(codes[0]);
    if ((int) cb0_hist.size() <= delay) {
        return false;
    }
    frame = codes;
    frame[0] = cb0_hist.front();
    cb0_hist.erase(cb0_hist.begin());
    return true;
}

//
// fish dac
//

// Drain complete frames in codec batches. Only advance past a batch after it decodes.
template <typename Decode>
bool mtmd_helper_fish_dac_decode(mtmd_gen_audio_type type, size_t n_frames, size_t & n_decoded,
                               bool stream, bool flush, Decode decode) {
    const size_t chunk_frames = type == MTMD_GEN_AUDIO_TYPE_DRAMA3 && n_decoded == 0 ? 1 : 7;
    if (!flush && (!stream || n_frames - n_decoded < chunk_frames)) {
        return true;
    }
    while (n_decoded < n_frames) {
        const size_t n = std::min(n_frames - n_decoded, (size_t) 64);
        if (!decode(n_decoded, n)) {
            return false;
        }
        n_decoded += n;
    }
    return true;
}
