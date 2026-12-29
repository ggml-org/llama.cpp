#pragma once

#include "mtmd.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

// mono pcm at rate resampled to target as torchaudio.functional.resample does, see mtmd_helper_init_opt::audio_resample_sinc
std::vector<float> mtmd_helper_resample_sinc(const std::vector<float> & pcm, int32_t rate, int32_t target);

// decode an audio buffer to mono pcm at target_rate; fails when the audio is longer than max_seconds (0 = default)
bool mtmd_helper_decode_audio(const unsigned char * buf, size_t len, int32_t target_rate,
                              std::vector<float> & pcmf32, bool use_sinc, int32_t max_seconds);

// pocket-tts / phonon: cut the text tokens into chunks of at most max_chunk_tokens, at sentence ends first
// see split_into_best_sentences() in the reference
std::vector<std::vector<llama_token>> mtmd_helper_pockettts_split_chunks(const llama_vocab * vocab, const std::vector<llama_token> & ids,
                                                                         int max_chunk_tokens);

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
