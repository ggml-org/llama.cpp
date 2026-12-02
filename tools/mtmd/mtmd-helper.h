#ifndef MTMD_HELPER_H
#define MTMD_HELPER_H

#include "ggml.h"
#include "llama.h"
#include "mtmd.h"

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

//
// libmtmd helper functions
//
// Please note that these helpers are not guaranteed to be stable.
// BREAKING CHANGES are expected.
//

struct mtmd_helper_video;
typedef struct mtmd_helper_video mtmd_helper_video;

struct mtmd_helper_video_stream_info {
    uint32_t width;    // as displayed (rotation and pixel aspect ratio applied)
    uint32_t height;
    float    fps;
    int32_t  n_frames; // -1 if unknown
    float    duration; // in seconds, -1 if unknown
};

// Video decoder: the built-in one runs ffmpeg/ffprobe (MTMD_VIDEO), an application can provide its own.
// Call order: open, start, read_audio, read_frame..., close
struct mtmd_helper_video_decoder {
    // path and/or buf is set; buf is only valid during the call
    // returns the decoder state, NULL on failure
    void * (*open)(void * user_data, const char * path, const unsigned char * buf, size_t len,
                   struct mtmd_helper_video_stream_info * info);
    // optional: called once with the size read_frame() will ask for
    // if fps > 0, a decoder that resamples to fps itself sets *fps_picked; otherwise the helper picks frames by index
    bool (*start)(void * state, uint32_t width, uint32_t height, float fps, bool * fps_picked);
    // next frame in presentation order, as RGB24 scaled to width x height (same on every call)
    // rgb == NULL skips the frame; returns false at the end of the stream or on error
    bool (*read_frame)(void * state, unsigned char * rgb, uint32_t width, uint32_t height);
    // optional: the soundtrack as mono F32 PCM at sample_rate, starting at the first video frame
    // the samples are valid until the next call to the decoder; NULL if there is no soundtrack
    const float * (*read_audio)(void * state, int sample_rate, size_t * n_samples);
    void (*close)(void * state);
    void * user_data;
};

struct mtmd_helper_video_init_params {
    float fps_target;            // desired output fps; <= 0 means use the video's native fps, defaulted to 4.0f
    const char * ffmpeg_bin_dir; // directory containing ffmpeg/ffprobe binaries; NULL means search PATH
    int64_t timestamp_interval_ms; // interval for adding timestamp as text chunk (example: "[10m50.5s]"); <= 0 means no timestamp, defaulted to 5000ms
    bool no_soundtrack;          // frames only, also for models that hear the soundtrack of a video (LFM3-Omni)
    const struct mtmd_helper_video_decoder * decoder; // NULL means ffmpeg (requires MTMD_VIDEO)
    // TODO @ngxson : allow "placeholder" bitmap output for counting tokens
};

MTMD_API struct mtmd_helper_video_init_params mtmd_helper_video_init_params_default(void);

// opt for mtmd_helper_bitmap_init_from_*()
struct mtmd_helper_init_opt {
    struct mtmd_helper_video_init_params video_params;
};
typedef struct mtmd_helper_init_opt mtmd_helper_init_opt;

MTMD_API struct mtmd_helper_init_opt mtmd_helper_init_opt_default(void);

// Set callback for all future logging events.
// If this is not called, or NULL is supplied, everything is output on stderr.
// Note: this also call mtmd_log_set() internally
MTMD_API void mtmd_helper_log_set(ggml_log_callback log_callback, void * user_data);

struct mtmd_helper_bitmap_wrapper {
    mtmd_bitmap * bitmap;
    mtmd_helper_video * video_ctx;
};

// helper function to construct a mtmd_bitmap from a file
// it calls mtmd_helper_bitmap_init_from_buf() internally
// returns nullptr on failure
// this function is thread-safe
MTMD_API struct mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_file(
                    const mtmd_context * ctx,
                    const char * fname,
                    bool placeholder,
                    struct mtmd_helper_init_opt opt);

// helper function to construct a mtmd_bitmap from a buffer containing a file
// supported formats:
//     image: formats supported by stb_image: jpg, png, bmp, gif, etc.
//            webp is decoded via ffmpeg (MTMD_VIDEO build with ffmpeg in PATH), or via opt.video_params.decoder if ffmpeg is not built in
//     audio: formats supported by miniaudio: wav, mp3, flac
// note:
//   - for now, video input is only supported via C++ helper functions
//   - audio files will be auto-detected based on magic bytes
//   - output bitmap will have SHA-256 hash (hex string) as the ID
// returns nullptr on failure
// this function is thread-safe
MTMD_API struct mtmd_helper_bitmap_wrapper mtmd_helper_bitmap_init_from_buf(
                    const mtmd_context * ctx,
                    const unsigned char * buf, size_t len,
                    bool placeholder,
                    struct mtmd_helper_init_opt opt);

enum mtmd_helper_media_type {
    MTMD_HELPER_MEDIA_TYPE_UNKNOWN,
    MTMD_HELPER_MEDIA_TYPE_IMAGE,
    MTMD_HELPER_MEDIA_TYPE_AUDIO,
    MTMD_HELPER_MEDIA_TYPE_VIDEO,
};

struct mtmd_helper_media_meta {
    enum mtmd_helper_media_type type;
    uint32_t width;       // image, video (frame size)
    uint32_t height;
    int32_t  sample_rate; // audio, at the source rate
    float    duration;    // audio, video: in seconds, -1 if unknown
    int32_t  n_frames;    // video: -1 if unknown
};
typedef struct mtmd_helper_media_meta mtmd_helper_media_meta;

// metadata of a media file in a buffer, the same formats as mtmd_helper_bitmap_init_from_buf()
// only the headers are read (ffprobe or opt.video_params.decoder for video), nothing is decoded
// returns 0 on success, 1 if the format is not recognized
// this function is thread-safe
MTMD_API int32_t mtmd_helper_get_media_meta(
                    const unsigned char * buf, size_t len,
                    struct mtmd_helper_init_opt opt,
                    struct mtmd_helper_media_meta * out);

// streaming resampler for raw mono F32 PCM (e.g. realtime input), to match mtmd_get_audio_sample_rate()
// it keeps state between calls, use one per stream
struct mtmd_helper_resampler;
typedef struct mtmd_helper_resampler mtmd_helper_resampler;

// returns NULL on failure
MTMD_API mtmd_helper_resampler * mtmd_helper_resampler_init(int32_t rate_in, int32_t rate_out);
MTMD_API void                    mtmd_helper_resampler_free(mtmd_helper_resampler * ctx);

// *out is valid until the next call
// returns the number of output samples (can be 0), < 0 on error
MTMD_API int64_t mtmd_helper_resampler_process(mtmd_helper_resampler * ctx, const float * in, size_t n_in, const float ** out);

// helper to count the total number of tokens from a list of chunks, useful to keep track of KV cache
MTMD_API size_t mtmd_helper_get_n_tokens(const mtmd_input_chunks * chunks);

// helper to count the total position of tokens from a list of chunks, useful to keep track of n_past
// normally, n_pos is equal to n_tokens, but for M-RoPE it is different
MTMD_API llama_pos mtmd_helper_get_n_pos(const mtmd_input_chunks * chunks);

// helper to get the list of relative positions corresponding to the embedding tokens, to be used by M-RoPE
// out_pos must have length == mtmd_helper_get_n_tokens(image)
MTMD_API void mtmd_helper_image_get_decoder_pos(const mtmd_image_tokens * image, llama_pos pos_0, struct mtmd_decoder_pos * out_pos);

// helper function that automatically:
// 1. decode text chunks
// 2. run mtmd_encode_chunk() on image chunks, then mtmd_get_output_embd() and then decode the embeddings
// if any of the mtmd_encode_chunk() or decode calls return non-zero, stop and forward the error
// otherwise, returns 0 on success
// this function is NOT thread-safe
MTMD_API int32_t mtmd_helper_eval_chunks(mtmd_context * ctx,
                                         struct llama_context * lctx,
                                         const mtmd_input_chunks * chunks,
                                         llama_pos n_past,
                                         llama_seq_id seq_id,
                                         int32_t n_batch,
                                         bool logits_last,
                                         llama_pos * new_n_past);

// works like mtmd_helper_eval_chunks(), but only for a single chunk
// this function is NOT thread-safe
MTMD_API int32_t mtmd_helper_eval_chunk_single(mtmd_context * ctx,
                                               struct llama_context * lctx,
                                               const mtmd_input_chunk * chunk,
                                               llama_pos n_past,
                                               llama_seq_id seq_id,
                                               int32_t n_batch,
                                               bool logits_last,
                                               llama_pos * new_n_past);

// one decoded sub-batch of embeddings, passed to mtmd_helper_post_decode_callback
struct mtmd_helper_embd_batch {
    int32_t n_tokens;
    const float     * embd;   // [n_tokens, n_embd]
    int32_t           n_embd;
    const llama_pos * pos;    // [n_pos, n_tokens], section-major
    int32_t           n_pos;  // 4 for M-RoPE models, 1 otherwise
    llama_seq_id      seq_id;
};

typedef int32_t (*mtmd_helper_post_decode_callback)(const struct mtmd_helper_embd_batch * batch, void * user_data);

// helper function to decode an image whose embeddings have already been calculated
// this helper will handle batching and pre/post decoding setup (for ex. gemma 3 requires non-causal attention)
// ret 0 on success, -1 on chunk not being a valid image chunk, 1 on decode failure
MTMD_API int32_t mtmd_helper_decode_image_chunk(mtmd_context * ctx,
                                                struct llama_context * lctx,
                                                const mtmd_input_chunk * chunk,
                                                float * encoded_embd,
                                                llama_pos n_past,
                                                llama_seq_id seq_id,
                                                int32_t n_batch,
                                                llama_pos * new_n_past,
                                                mtmd_helper_post_decode_callback callback,
                                                void * user_data);

//
// video input helpers (requires ffmpeg/ffprobe installed on the system, or a mtmd_helper_video_decoder)
// the notion of video only exists at the helper level, it is not visible to the core mtmd library
//
// NOTE: this implementation is model-agnostic, it can be used with any vision-capable model
//       however, it may not be accurate for some specific models
//       (this is expected for now, to keep the implementation simple)
//

struct mtmd_helper_video_info {
    uint32_t width;
    uint32_t height;
    float    fps;      // effective fps (fps_target if set, else original video fps)
    int32_t  n_frames; // estimated total frames at effective fps (-1 if unknown)
};

// note: mtmd_helper_video_init_params is defined at the top, as it is part of mtmd_helper_init_opt

// returns NULL on failure (no decoder, ffprobe not found, file unreadable, etc.)
MTMD_API mtmd_helper_video * mtmd_helper_video_init(
                    const struct mtmd_context * mctx,
                    const char * path,
                    struct mtmd_helper_video_init_params params);

// Same as mtmd_helper_video_init(), but reads from an in-memory buffer.
// The caller does not need to keep the buffer alive.
MTMD_API mtmd_helper_video * mtmd_helper_video_init_from_buf(
                    const struct mtmd_context * mctx,
                    const unsigned char * buf, size_t len,
                    struct mtmd_helper_video_init_params params);
MTMD_API void mtmd_helper_video_free(mtmd_helper_video * ctx);
MTMD_API struct mtmd_helper_video_info mtmd_helper_video_get_info(const mtmd_helper_video * ctx);

// Read the next item from the video stream; exactly one of out_bitmap or out_text is set per call.
// *out_bitmap - heap-allocated; caller must free with mtmd_bitmap_free()
// *out_text   - heap-allocated (always via strdup/malloc); caller must free with free()
// returns 0 on success, -1 on EOF, -2 on error
MTMD_API int32_t mtmd_helper_video_read_next(mtmd_helper_video * ctx,
            mtmd_bitmap ** out_bitmap,
            char ** out_text);

struct mtmd_helper_cap {
    bool chat; // false for tts-only models (no chat template) and realtime transcription models (token delay)

    // input capabilities
    bool vision;
    bool audio;
    bool video; // built-in decoder only (MTMD_VIDEO), a custom decoder is not counted

    // realtime capabilities
    bool audio_stream; // realtime transcription, see mtmd_audio_stream_init()
    bool audio_duplex; // full duplex (e.g. Hibiki): the model speaks while it listens, see the moshi pipeline of mtmd_helper_gen_audio

    // output capabilities
    bool text_gen; // false for an audio-only model (tts-only, no chat template)
    bool audio_gen;
    bool audio_gen_spk_ref; // accepts a speaker reference audio for voice cloning
};
typedef struct mtmd_helper_cap mtmd_helper_cap;

// mctx can be NULL (text-only model)
MTMD_API struct mtmd_helper_cap mtmd_helper_get_capabilities(const struct llama_model * model, const struct mtmd_context * mctx);

DEPRECATED(MTMD_API bool mtmd_helper_model_can_chat(const struct llama_context * lctx, const struct mtmd_context * mctx),
           "use mtmd_helper_get_capabilities() instead");
DEPRECATED(MTMD_API bool mtmd_helper_support_video(const struct mtmd_context * ctx),
           "use mtmd_helper_get_capabilities() instead");

//
// Audio generation helpers
// (early-stage experimental, subjected to breaking changes)
//

// audio generation helper context
// contains accumulator for generated audio features and PCM audio
struct mtmd_helper_gen_audio;
typedef struct mtmd_helper_gen_audio mtmd_helper_gen_audio;

enum mtmd_helper_gen_audio_outtype {
    MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM, // raw F32 PCM, channels interleaved
    MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV, // WAV PCM 16-bit LE
};
// what a response that continues a sequence (n_past > 0) outputs
enum mtmd_helper_gen_audio_out_mode {
    MTMD_HELPER_GEN_AUDIO_OUT_AUTO,  // the model switches between text and audio itself
    MTMD_HELPER_GEN_AUDIO_OUT_TEXT,
    MTMD_HELPER_GEN_AUDIO_OUT_AUDIO,
    MTMD_HELPER_GEN_AUDIO_OUT_MIXED, // interleaved text and audio
};
struct mtmd_helper_gen_audio_inp {
    bool stream; // if true, output() must be called after each step_gen()
    llama_seq_id seq_id;

    // the text to speak; for a model with a "tts" chat template (e.g. LFM3-Audio), the prompt rendered from it
    const char * prompt;
    size_t       prompt_len;

    // > 0: continue a sequence of n_past positions with raw text (LFM3-Audio only)
    int32_t n_past;
    enum mtmd_helper_gen_audio_out_mode out_mode; // n_past > 0 only (default: auto)

    mtmd_bitmap * speaker_ref; // optional, can be NULL: audio to clone, or a voice bitmap
    const char * speaker_ref_text; // optional, can be NULL: transcript of speaker_ref, for models that use it to clone the voice (e.g. Fish S2, Qwen3-TTS)
    const char * lang; // optional, can be NULL

    int32_t  top_k;
    float    top_p;
    float    temp; // audio frame temperature if the model supports it, < 0 = model default, 0 = greedy
    uint32_t seed; // UINT32_MAX for random (default: random)

    // delivery (only for models that support it); other models reject non-default values
    float speed;    // speaking speed relative to a typical pace, > 0 (default: 1.0 = the model's own pace)
    float loudness; // target loudness in LUFS, < 0 (default: 0.0 = the model's own loudness)

    // classifier-free guidance scale of the audio codes, > 0, 1.0 = no guidance (only for models that support it)
    // default: 0.0 = the model's own; other models reject non-default values
    float cfg_scale;

    // steps of the flow-matching ODE solver, fewer is faster with less accurate audio (only for models that support it)
    // default: 0 = the model's own; other models reject non-default values
    int32_t flow_steps;

    enum mtmd_helper_gen_audio_outtype out_type;
};

MTMD_API struct mtmd_helper_gen_audio_inp mtmd_helper_gen_audio_inp_default(void);

// returns nullptr if the context cannot run the pipeline of the model (e.g. a context too small)
MTMD_API mtmd_helper_gen_audio * mtmd_helper_gen_audio_init(
                                    struct llama_context * lctx,
                                    struct mtmd_context * mctx);

typedef struct mtmd_helper_gen_audio_cache mtmd_helper_gen_audio_cache;

// Process-local, thread-safe LRU cache for audio generation reference checkpoints,
// shareable across multiple mtmd_helper_gen_audio instances (e.g. server slots) that share
// the same llama_context and mtmd_context. Entries are keyed by context identity, so helpers
// using different contexts never reuse each other's checkpoints; clear or free the cache
// before destroying or recreating those contexts, or when adapters, control vectors, or other
// mutable llama_context state changes. Zero disables caching and drops all entries.
MTMD_API mtmd_helper_gen_audio_cache * mtmd_helper_gen_audio_cache_init(size_t max_bytes);
MTMD_API void mtmd_helper_gen_audio_cache_free(mtmd_helper_gen_audio_cache * cache);
MTMD_API void mtmd_helper_gen_audio_cache_clear(mtmd_helper_gen_audio_cache * cache);
MTMD_API void mtmd_helper_gen_audio_cache_set_limit(mtmd_helper_gen_audio_cache * cache, size_t max_bytes);

// Attach a shared reference checkpoint cache to this helper (non-owning; NULL detaches).
// The cache must outlive every attached helper. Call between requests.
// Use a fixed step_prompt batch size for requests that reuse a checkpoint.
MTMD_API void mtmd_helper_gen_audio_set_reference_cache(
                        mtmd_helper_gen_audio * ctx,
                        mtmd_helper_gen_audio_cache * cache);

MTMD_API void mtmd_helper_gen_audio_free(mtmd_helper_gen_audio * ctx);

MTMD_API void mtmd_helper_gen_audio_reset(mtmd_helper_gen_audio * ctx);

// frame limit for a caller that has none of its own (e.g. no -n); 0 = step_gen() stops by itself
MTMD_API int32_t mtmd_helper_gen_audio_max_frames(const mtmd_helper_gen_audio * ctx);

// returns 0 on success, 2 if the input is invalid for the model (e.g. unsupported speed or loudness), 1 on other errors
MTMD_API int32_t mtmd_helper_gen_audio_set_input(
                        mtmd_helper_gen_audio * ctx,
                        const struct mtmd_helper_gen_audio_inp * inp);

// processes at most n_batch prompt tokens per call, n_batch must not exceed llama_n_batch() of the context
// returns: >0 = number of prompt tokens remaining, 0 = done, <0 = error
MTMD_API int32_t mtmd_helper_gen_audio_step_prompt(
                        mtmd_helper_gen_audio * ctx,
                        int32_t n_batch);

// generates one frame; must only be called after step_prompt() has returned 0
// sampled can be LLAMA_TOKEN_NULL for pipelines with no discrete backbone token
// out_stop (optional) is set on end-of-speech, the caller must then stop the loop
// h_state_out is valid until next step_gen() or reset() call, null if no frame is generated
MTMD_API int32_t mtmd_helper_gen_audio_step_gen(
                        mtmd_helper_gen_audio * ctx,
                        llama_token sampled,
                        const float *  h_state_in,
                        const float ** h_state_out,
                        bool * out_stop);

// true if the next step_gen() takes a text token: the caller samples it from the logits and passes it as sampled
// false if the next step generates an audio frame from h_state_in
MTMD_API bool mtmd_helper_gen_audio_next_is_text(mtmd_helper_gen_audio * ctx);

// bias for the text tokens the caller samples (e.g. no switch to audio in a text-only response), n_bias is set to its size
MTMD_API const llama_logit_bias * mtmd_helper_gen_audio_get_logit_bias(mtmd_helper_gen_audio * ctx, size_t * n_bias);

// bias for the text the caller samples while it transcribes an audio stream opened with a prompt (see mtmd_audio_stream_params)
// writes up to n_max entries to out, returns the size of the bias
MTMD_API int32_t mtmd_helper_audio_stream_get_logit_bias(const mtmd_context * mctx, const struct llama_model * model,
                                                         llama_logit_bias * out, int32_t n_max);

// out_data valid until next get_output() or reset() call
// out_n_samples (optional, can be NULL) receives the number of generated PCM samples per channel (see mtmd_gen_audio_info::n_channels)
// if inp->stream is true: returns only audio produced since the previous call, and
// *out_data_len == 0 whenever a full window_frames batch hasn't accumulated yet
MTMD_API int32_t mtmd_helper_gen_audio_get_output(
                        mtmd_helper_gen_audio * ctx,
                        int32_t * out_sample_rate,
                        const char ** out_data,
                        size_t * out_data_len,
                        int64_t * out_n_samples);

// forces any buffered codes through code2wav now, regardless of window_frames;
// call once when generation has ended, before the last get_output() in stream mode
MTMD_API int32_t mtmd_helper_gen_audio_flush(mtmd_helper_gen_audio * ctx);

#ifdef __cplusplus
} // extern "C"
#endif

#ifdef __cplusplus
#include <set>
#include <memory>
#include <string>
#include <vector>

namespace mtmd_helper {

//
// C++ wrappers
//

// video-related C++ wrappers
struct mtmd_helper_video_deleter {
    void operator()(mtmd_helper_video * val) { mtmd_helper_video_free(val); }
};
using video_ptr = std::unique_ptr<mtmd_helper_video, mtmd_helper_video_deleter>;

// audio input-related C++ wrappers
struct mtmd_helper_resampler_deleter {
    void operator()(mtmd_helper_resampler * val) { mtmd_helper_resampler_free(val); }
};
using resampler_ptr = std::unique_ptr<mtmd_helper_resampler, mtmd_helper_resampler_deleter>;

// audio generation-related C++ wrappers
struct mtmd_helper_gen_audio_cache_deleter {
    void operator()(mtmd_helper_gen_audio_cache * val) { mtmd_helper_gen_audio_cache_free(val); }
};
using gen_audio_cache_ptr = std::unique_ptr<mtmd_helper_gen_audio_cache, mtmd_helper_gen_audio_cache_deleter>;
struct gen_audio_cache {
    gen_audio_cache_ptr ptr;
    void init(size_t max_bytes) {
        ptr.reset(mtmd_helper_gen_audio_cache_init(max_bytes));
    }
    void reset() {
        ptr.reset();
    }
    bool valid() const {
        return ptr.get() != nullptr;
    }
    void clear() {
        mtmd_helper_gen_audio_cache_clear(ptr.get());
    }
    void set_limit(size_t max_bytes) {
        mtmd_helper_gen_audio_cache_set_limit(ptr.get(), max_bytes);
    }
    mtmd_helper_gen_audio_cache * get() const {
        return ptr.get();
    }
};

struct mtmd_helper_gen_audio_deleter {
    void operator()(mtmd_helper_gen_audio * val) { mtmd_helper_gen_audio_free(val); }
};
using gen_audio_ptr = std::unique_ptr<mtmd_helper_gen_audio, mtmd_helper_gen_audio_deleter>;
struct gen_audio {

    // sub-struct, RAII wrapper for mtmd_helper_gen_audio_inp
    struct inp {
        mtmd_helper_gen_audio_inp data = mtmd_helper_gen_audio_inp_default();
        std::string prompt_str;
        std::string lang_str;
        std::string speaker_ref_text_str;
        mtmd::bitmap_ptr speaker_ref_ptr;

        inp()                             = default;
        inp(inp &&)                       = default;
        inp & operator=(inp &&)           = default;
        inp(const inp &)                  = delete;
        inp & operator=(const inp &)      = delete;

        void set_prompt     (std::string p)        { prompt_str = std::move(p); }
        void set_lang       (std::string l)        { lang_str   = std::move(l); }
        void set_speaker_ref(mtmd::bitmap_ptr bmp) { speaker_ref_ptr = std::move(bmp); }
        void set_speaker_ref_text(std::string t)   { speaker_ref_text_str = std::move(t); }

        // pointers are only valid as long as *this is alive
        const mtmd_helper_gen_audio_inp * get() {
            data.prompt      = prompt_str.c_str();
            data.prompt_len  = prompt_str.size();
            data.lang        = lang_str.empty() ? nullptr : lang_str.c_str();
            data.speaker_ref = speaker_ref_ptr.get();
            data.speaker_ref_text = speaker_ref_text_str.empty() ? nullptr : speaker_ref_text_str.c_str();
            return &data;
        }
    };

    gen_audio_ptr ctx;
    void init(struct llama_context * lctx, struct mtmd_context * mctx) {
        ctx.reset(mtmd_helper_gen_audio_init(lctx, mctx));
    }
    bool valid() const {
        return ctx.get() != nullptr;
    }
    // caller's limit if > 0, else the limit of the model
    int32_t max_frames(int32_t n_predict) const {
        const int32_t n_model = mtmd_helper_gen_audio_max_frames(ctx.get());
        return n_predict > 0 ? n_predict : n_model > 0 ? n_model : INT32_MAX;
    }
    void set_reference_cache(mtmd_helper_gen_audio_cache * cache) {
        mtmd_helper_gen_audio_set_reference_cache(ctx.get(), cache);
    }
    void reset() {
        mtmd_helper_gen_audio_reset(ctx.get());
    }
    int32_t set_input(const struct mtmd_helper_gen_audio_inp * inp) {
        return mtmd_helper_gen_audio_set_input(ctx.get(), inp);
    }
    int32_t step_prompt(int32_t n_batch) {
        return mtmd_helper_gen_audio_step_prompt(ctx.get(), n_batch);
    }
    int32_t step_gen(llama_token sampled, const float * h_state, const float ** h_state_out, bool * out_stop = nullptr) {
        return mtmd_helper_gen_audio_step_gen(ctx.get(), sampled, h_state, h_state_out, out_stop);
    }
    bool next_is_text() {
        return mtmd_helper_gen_audio_next_is_text(ctx.get());
    }
    std::vector<llama_logit_bias> logit_bias() {
        size_t n = 0;
        const llama_logit_bias * bias = mtmd_helper_gen_audio_get_logit_bias(ctx.get(), &n);
        return std::vector<llama_logit_bias>(bias, bias + n);
    }
    int32_t get_output(int32_t * out_sample_rate, const char ** out_data, size_t * out_data_len, int64_t * out_n_samples = nullptr) {
        return mtmd_helper_gen_audio_get_output(ctx.get(), out_sample_rate, out_data, out_data_len, out_n_samples);
    }
    int32_t flush() {
        return mtmd_helper_gen_audio_flush(ctx.get());
    }
};

inline std::vector<llama_logit_bias> audio_stream_logit_bias(const mtmd_context * mctx, const llama_model * model) {
    std::vector<llama_logit_bias> bias(mtmd_helper_audio_stream_get_logit_bias(mctx, model, nullptr, 0));
    mtmd_helper_audio_stream_get_logit_bias(mctx, model, bias.data(), (int32_t) bias.size());
    return bias;
}

} // namespace mtmd_helper

//
// test API (C++ only)
// internals of mtmd_helper_video, do not use in applications
//

struct mtmd_helper_video_seq {
    float fps_target = 0.0f;
    mtmd_helper_video_info info = {};
    std::string id;

    bool    src_alive     = false;
    int32_t current_frame = 0;

    std::string prompt_start         = "Video:";
    int32_t     timestamp_interval_ms = 5000;
    float       next_timestamp_ms     = 0.0f;

    mtmd_video_template tmpl = MTMD_VIDEO_TEMPLATE_DEFAULT;

    int32_t     target_frames = 0;
    int32_t     out_width     = 0;
    int32_t     out_height    = 0;

    std::vector<int32_t> frame_indices;
    size_t      next_index = 0;
    int32_t     src_frame  = 0;
    double      src_fps    = 0.0;

    std::vector<uint8_t> frame_buf;
    std::string   pending_text;
    mtmd_bitmap * pending_frame = nullptr;

    int32_t            n_src_frames = 0;
    int                audio_rate   = 0;
    std::vector<float> soundtrack;
    mtmd_bitmap *      pending_audio = nullptr;
    bool          start_emitted = false;

    mtmd_helper_video_seq() = default;
    mtmd_helper_video_seq(const mtmd_helper_video_seq &) = delete;
    mtmd_helper_video_seq & operator=(const mtmd_helper_video_seq &) = delete;
    virtual ~mtmd_helper_video_seq();

    virtual bool read_raw_frame() = 0;
    virtual bool skip_raw_frame() { return read_raw_frame(); }

    void configure(const mtmd_video_config & cfg, const mtmd_helper_video_stream_info & src, float fps_target_arg);

    // pick the frames of fps_target by index, for a source that yields every frame
    void sample_by_index(const mtmd_helper_video_stream_info & src);
    // pcm: mono, starting at the first video frame
    void set_soundtrack(const float * pcm, size_t n, int rate);

    int32_t ts_per_n_frames() const;

    mtmd_bitmap * soundtrack_slice(int32_t idx) const;
    mtmd_bitmap * read_next_frame();
    int32_t read_next(mtmd_bitmap ** out_bitmap, char ** out_text);
};
#endif

#endif
