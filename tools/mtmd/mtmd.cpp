#include "mtmd-subcontext.h"
#include "models/models.h"
#include "mtmd-impl.h"
#include "mtmd.h"
#include "mtmd-internal.h"
#include "mtmd-audio.h"
#include "mtmd-image.h"
#include "debug/mtmd-debug.h"

#include "llama.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <limits>
#include <map>
#include <mutex>
#include <optional>
#include <type_traits>
#include <vector>

std::string mtmd_format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

// remember to bump this if the serialization format changes
#define MTMD_SERIALIZATION_VERSION 5

// oldest compat version that can be loaded
#define MTMD_SERIALIZATION_VERSION_MIN 2

struct mtmd_serialization {
    // note: using 64-bit here for future-proofing
    uint64_t version = MTMD_SERIALIZATION_VERSION;
    std::vector<char> data;
    size_t read_pos = 0; // cursor used when reading

    // for writing
    mtmd_serialization(uint64_t version) : version(version) {
        write(version);
    }

    // for reading
    mtmd_serialization(uint64_t version, const char * buf, size_t len) {
        // copy buf to data
        data.assign(buf, buf + len);
        uint64_t ver_in = read<uint64_t>();
        if (ver_in < MTMD_SERIALIZATION_VERSION_MIN || ver_in > version) {
            throw std::runtime_error("version mismatch");
        }
        this->version = ver_in;
    }

    template <typename T>
    void write(T value) {
        static_assert(std::is_trivially_copyable<T>::value && !std::is_same<T, bool>::value,
            "T must be trivially copyable and not bool");
        const char * p = reinterpret_cast<const char *>(&value);
        data.insert(data.end(), p, p + sizeof(T));
    }

    template <typename T>
    T read() {
        static_assert(std::is_trivially_copyable<T>::value && !std::is_same<T, bool>::value,
            "T must be trivially copyable and not bool");
        if (read_pos + sizeof(T) > data.size()) {
            throw std::runtime_error("read OOB");
        }
        T value;
        std::memcpy(&value, data.data() + read_pos, sizeof(T));
        read_pos += sizeof(T);
        return value;
    }

};

template <>
void mtmd_serialization::write<bool>(bool value) {
    write<uint8_t>(value ? 1 : 0);
}
template <>
bool mtmd_serialization::read<bool>() {
    return read<uint8_t>() != 0;
}

template <>
void mtmd_serialization::write<std::string>(std::string value) {
    write<uint64_t>(value.size());
    data.insert(data.end(), value.begin(), value.end());
}
template <>
std::string mtmd_serialization::read<std::string>() {
    uint64_t len = read<uint64_t>();
    if (read_pos + len > data.size()) {
        throw std::runtime_error("read_string OOB");
    }
    std::string str(data.data() + read_pos, len);
    read_pos += len;
    return str;
}

// only mtmd.cpp needs these, so they're implemented here rather than in mtmd-impl.h
void mtmd_image_f32::serialize(mtmd_serialization & ser) const {
    // remember to bump MTMD_SERIALIZATION_VERSION if this is changed
    // note: buf is intentionally NOT serialized; the loaded mtmd_image_f32 will always be a placeholder
    ser.write(add_viewsep);
    ser.write(add_newline);
    ser.write(lead_pad);
    ser.write((int32_t)suffix_type);
    ser.write((int32_t)anyres.grid_x);
    ser.write((int32_t)anyres.grid_y);
    ser.write((int32_t)anyres.orig_nx);
    ser.write((int32_t)anyres.orig_ny);
    ser.write((int32_t)nx_);
    ser.write((int32_t)ny_);
    ser.write(audio_n_ctx);
}
void mtmd_image_f32::deserialize(mtmd_serialization & ser) {
    add_viewsep = ser.read<bool>();
    add_newline = ser.read<bool>();
    lead_pad = ser.read<int32_t>();
    if (ser.version >= 3) {
        const int32_t suffix_raw = ser.read<int32_t>();
        if (suffix_raw < 0 || suffix_raw >= MTMD_SUFFIX_COUNT) {
            throw std::runtime_error("invalid suffix type");
        }
        suffix_type = (mtmd_suffix_type)suffix_raw;
        anyres.grid_x = ser.read<int32_t>();
        anyres.grid_y = ser.read<int32_t>();
        anyres.orig_nx = ser.read<int32_t>();
        anyres.orig_ny = ser.read<int32_t>();
    }
    nx_ = ser.read<int32_t>();
    ny_ = ser.read<int32_t>();
    if (ser.version >= 5) {
        audio_n_ctx = ser.read<int32_t>();
        if (audio_n_ctx < 0 || audio_n_ctx > nx_) {
            throw std::runtime_error("invalid audio_n_ctx");
        }
    }
    buf.clear(); // always a placeholder after loading
}

void mtmd_image_f32_batch::serialize(mtmd_serialization & ser) const {
    // remember to bump MTMD_SERIALIZATION_VERSION if this is changed
    ser.write(is_audio);
    ser.write<uint64_t>(entries.size());
    for (const auto & entry : entries) {
        entry.serialize(ser);
    }
}
void mtmd_image_f32_batch::deserialize(mtmd_serialization & ser) {
    is_audio = ser.read<bool>();
    uint64_t n = ser.read<uint64_t>();
    constexpr size_t min_entry_bytes = sizeof(uint8_t) * 2 + sizeof(int32_t) * 2;
    if (n > (ser.data.size() - ser.read_pos) / min_entry_bytes) {
        throw std::runtime_error("entries count exceeds buffer size");
    }
    entries.clear();
    entries.reserve(n);
    for (uint64_t i = 0; i < n; i++) {
        mtmd_image_f32 entry;
        entry.deserialize(ser);
        entries.push_back(std::move(entry));
    }
}

// for still image data, layout is RGBRGBRGB...
// length of data must be nx * ny * 3 bytes
//
// for audio bitmap: nx = sample count, ny = 1, layout is F32 F32 F32 ...
// length of data must be nx * sizeof(float) bytes
struct mtmd_bitmap {
    uint32_t nx = 0;
    uint32_t ny = 0;
    std::string id; // optional user-defined id, for ex: can be set to image hash, useful for KV cache tracking
    bool is_audio = false; // true if the bitmap is audio
    bool is_voice = false;
    std::shared_ptr<const mtmd_gen_ref> gen_ref; // gen-side reference of a predefined voice, if any
    bool mergeable = false; // [QWEN_VIDEO] set only on frames of the same video
    bool is_video  = false; // see mtmd_bitmap_set_is_video()
    std::string transcript; // see mtmd_bitmap_set_transcript()

    // lazy-loaded bitmap
    mtmd_bitmap_lazy_callback lazy_callback = nullptr;
    void * lazy_user_data = nullptr;

    mtmd_bitmap(const unsigned char * data, uint32_t nx, uint32_t ny)
        : nx(nx), ny(ny), is_audio(false) {
        if (data) {
            size_t data_size = (size_t)nx * ny * 3;
            this->data.resize(data_size);
            std::memcpy(this->data.data(), data, data_size);
        }
    }

    mtmd_bitmap(const unsigned char * data, uint32_t n_samples)
        : nx(n_samples), ny(1), is_audio(true) {
        if (data) {
            size_t data_size = (size_t)nx * sizeof(float);
            this->data.resize(data_size);
            std::memcpy(this->data.data(), data, data_size);
        }
    }

    static mtmd_bitmap * init_voice(const std::string & name, const mtmd_gen_voice & voice, uint32_t n_embd) {
        const float *  rows   = voice.rows.data();
        const uint32_t n_rows = voice.rows.size() / n_embd;
        auto * bitmap = new mtmd_bitmap(nullptr, n_embd, n_rows);
        bitmap->is_voice = true;
        if (!voice.ref.tokens.empty()) {
            bitmap->gen_ref = std::make_shared<const mtmd_gen_ref>(voice.ref);
        }
        bitmap->id = name;
        bitmap->data.assign((const unsigned char *) rows, (const unsigned char *) (rows + (size_t) n_embd * n_rows));
        return bitmap;
    }

    const std::vector<unsigned char> & get_ro_buf() const {
        return data;
    }

    bool is_placeholder() const {
        return data.empty();
    }

    size_t n_bytes() const {
        return data.size();
    }

    bool is_video_frame() const {
        return mergeable && is_video;
    }

    bool can_merge_with(const mtmd_bitmap & other) const {
        // [QWEN_VIDEO] can (temporal) merge if both are images with same size
        return mergeable && other.mergeable
            && !is_audio && !other.is_audio
            && nx == other.nx && ny == other.ny;
    }

  private:
    std::vector<unsigned char> data;
};

// position indexing for decoder model
enum mtmd_pos_type {
    MTMD_POS_TYPE_NORMAL,    // number of positions equals to number of tokens
    MTMD_POS_TYPE_MROPE,     // qwen-vl mrope style, each image takes max(t,h,w) position indexes
    MTMD_POS_TYPE_HUNYUANVL, // HunyuanVL mrope + BOI/EOI/newline layout with XD-RoPE dim-3
    MTMD_POS_TYPE_SENSENOVA_U1, // U1 uses zero-based H/W and one temporal position per image
    MTMD_POS_TYPE_CANVAS,    // MiniCPM-V 4.7: overview + slices in one chunk, sharing one 2D canvas (see mtmd_image_tokens::canvas_tile_grid)
    MTMD_POS_TYPE_COUNT,     // for validation
};


struct mtmd_image_tokens {
    // nx and ny are the internal output token grid. Public output dimensions depend on the position type.
    uint32_t nx = 0; // number of tokens in x direction
    uint32_t ny = 0; // number of tokens in y direction
    mtmd_pos_type pos = MTMD_POS_TYPE_NORMAL;
    uint32_t image_idx = 0; // 0-based position of this image among image chunks in the prompt(used by pos == MTMD_POS_TYPE_HUNYUANVL)
    uint32_t n_temporal_merge = 1; // for qwen-vl style temporal merge
    uint32_t n_tokens() const {
        if (pos == MTMD_POS_TYPE_HUNYUANVL) {
            // [BOI] [row0 tokens + newline] ... [row(ny-1) tokens + newline] [EOI]
            return (nx + 1) * ny + 2;
        }
        if (pos == MTMD_POS_TYPE_CANVAS) {
            uint32_t n = 0;
            for (size_t k = 0; k < batch_f32.entries.size(); ++k) {
                const auto [gw, gh] = canvas_tile_grid(k);
                n += gw * gh + (uint32_t) mtmd_suffix_rows(batch_f32.entries[k].suffix_type).size();
            }
            return n;
        }
        uint32_t nz = batch_f32.entries.size();
        if (n_temporal_merge > 1) {
            // [QWEN_VIDEO] this logic is quite ugly, it's mostly to make qwen-vl temporal merge work, can be improved in the future
            // TODO: simplify this by repeating the last frame until it fits the temporal merge
            if (nz % n_temporal_merge != 0) {
                nz = nz / n_temporal_merge + 1;
            } else {
                nz = nz / n_temporal_merge;
            }
        }
        return nx * ny * nz;
    }

    uint32_t output_nx() const {
        return pos == MTMD_POS_TYPE_NORMAL || pos == MTMD_POS_TYPE_SENSENOVA_U1 ? n_tokens() : nx;
    }

    uint32_t output_ny() const {
        return pos == MTMD_POS_TYPE_NORMAL || pos == MTMD_POS_TYPE_SENSENOVA_U1 ? 1 : ny;
    }
    mtmd_image_f32_batch batch_f32; // preprocessed image patches
    std::string id; // optional user-defined ID, useful for KV cache tracking
    std::string cache_id; // disambiguates slices and merged frames for embd_cache

    // true if one of entries in batch_f32 is a placeholder
    bool is_placeholder() const {
        for (const auto & entry : batch_f32.entries) {
            if (entry.is_placeholder()) {
                return true;
            }
        }
        return false;
    }

    // MTMD_POS_TYPE_CANVAS: entries are [overview, slices row by row], nx/ny is the token grid of the last entry
    // returns the token grid (w, h) of entry k, scaled from its pixel size
    std::pair<uint32_t, uint32_t> canvas_tile_grid(size_t k) const {
        const auto & ref = batch_f32.entries.back();
        const auto & e   = batch_f32.entries[k];
        return { (uint32_t) e.nx() * nx / ref.nx(), (uint32_t) e.ny() * ny / ref.ny() };
    }

    bool can_batch_with(const mtmd_image_tokens & other) {
        // a canvas chunk holds a whole image group, its layout is not given by nx/ny alone
        if (nx != other.nx || ny != other.ny || pos != other.pos || pos == MTMD_POS_TYPE_CANVAS) {
            return false;
        }
        // the graph uses one input image shape for the whole batch
        return !batch_f32.entries.empty() && !other.batch_f32.entries.empty() &&
            batch_f32.entries[0].get_size() == other.batch_f32.entries[0].get_size();
    }

    mtmd_image_tokens clone() {
        return mtmd_image_tokens{
            nx,
            ny,
            pos,
            image_idx,
            n_temporal_merge,
            batch_f32.clone(),
            id,
            cache_id
        };
    }

    void serialize(mtmd_serialization & ser) const {
        // remember to bump MTMD_SERIALIZATION_VERSION if this is changed
        ser.write(nx);
        ser.write(ny);
        ser.write((uint32_t)pos);
        ser.write(image_idx);
        ser.write(n_temporal_merge);
        ser.write(id);
        batch_f32.serialize(ser);
    }
    void deserialize(mtmd_serialization & ser) {
        nx = ser.read<uint32_t>();
        ny = ser.read<uint32_t>();
        uint32_t pos_raw = ser.read<uint32_t>();
        if (pos_raw >= MTMD_POS_TYPE_COUNT) {
            throw std::runtime_error("invalid pos type");
        }
        pos = (mtmd_pos_type)pos_raw;
        image_idx = ser.read<uint32_t>();
        n_temporal_merge = ser.read<uint32_t>();
        id = ser.read<std::string>();
        batch_f32.deserialize(ser);
    }
};
using mtmd_image_tokens_ptr = std::unique_ptr<mtmd_image_tokens>;

// the mel of a clip is computed by its first encode, its chunks share the result
using mtmd_audio_source_ptr = std::shared_ptr<mtmd_audio_preproc_out>;

// an audio track split across chunks (e.g. the soundtrack of a video): it is encoded once, as one clip, and every
// chunk takes its rows of it
struct mtmd_audio_track {
    mtmd_image_f32_batch batch_f32; // the mel of the whole track
    mtmd_audio_source_ptr source;
    uint32_t n_tokens = 0;
    std::vector<float> embd;        // filled by the first encode
    std::shared_ptr<const mtmd_gen_ref> gen_ref; // gen-side reference of a predefined voice, if any
};

struct mtmd_audio_tokens {
    uint32_t n_tokens = 0; // number of tokens
    mtmd_image_f32_batch batch_f32; // preprocessed image patches
    std::string id; // optional user-defined ID, useful for KV cache tracking

    mtmd_audio_source_ptr source; // if set, batch_f32 has the shape of the mel of chunk source_idx
    uint32_t source_idx = 0;

    // a slice of a track: the rows [row_begin, row_begin + n_tokens) of it, batch_f32 is unused
    std::shared_ptr<mtmd_audio_track> track;
    uint32_t row_begin = 0;

    // true if one of entries in batch_f32 is a placeholder
    bool is_placeholder() const {
        if (source || (track && track->source)) {
            return false;
        }
        if (track && track->batch_f32.entries.empty()) {
            return track->embd.empty(); // a voice: its rows are not serialized
        }
        for (const auto & entry : (track ? track->batch_f32 : batch_f32).entries) {
            if (entry.is_placeholder()) {
                return true;
            }
        }
        return false;
    }

    mtmd_audio_tokens clone() {
        return mtmd_audio_tokens{
            n_tokens,
            batch_f32.clone(),
            id,
            source,
            source_idx,
            track,
            row_begin,
        };
    }

    void serialize(mtmd_serialization & ser) const {
        // remember to bump MTMD_SERIALIZATION_VERSION if this is changed
        ser.write(n_tokens);
        ser.write(id);
        batch_f32.serialize(ser);
        // a slice keeps its own copy of the track
        ser.write(track != nullptr);
        if (track) {
            ser.write(row_begin);
            ser.write(track->n_tokens);
            track->batch_f32.serialize(ser);
        }
    }
    void deserialize(mtmd_serialization & ser) {
        n_tokens = ser.read<uint32_t>();
        id = ser.read<std::string>();
        batch_f32.deserialize(ser);
        track.reset();
        if (ser.version >= 4 && ser.read<bool>()) {
            row_begin = ser.read<uint32_t>();
            track = std::make_shared<mtmd_audio_track>();
            track->n_tokens = ser.read<uint32_t>();
            track->batch_f32.deserialize(ser);
        }
        source.reset();
    }
};
using mtmd_audio_tokens_ptr = std::unique_ptr<mtmd_audio_tokens>;

struct mtmd_input_chunk {
    mtmd_input_chunk_type type;
    std::vector<llama_token> tokens_text;
    mtmd_image_tokens_ptr tokens_image;
    mtmd_audio_tokens_ptr tokens_audio;

    bool can_batch_with(const mtmd_input_chunk & other) const {
        if (type != other.type) {
            return false;
        }

        if (tokens_image && other.tokens_image) {
            return tokens_image->can_batch_with(*other.tokens_image);
        }

        // TODO: allow batching audio chunks of the same size

        return false;
    }

    bool is_placeholder() const {
        if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return tokens_image && tokens_image->is_placeholder();
        } else if (type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            return tokens_audio && tokens_audio->is_placeholder();
        }
        return false;
    }

    void serialize(mtmd_serialization & ser) const {
        // remember to bump MTMD_SERIALIZATION_VERSION if this is changed
        ser.write((uint32_t)type);

        ser.write<uint64_t>(tokens_text.size());
        for (llama_token tok : tokens_text) {
            ser.write((int32_t)tok);
        }

        ser.write(tokens_image != nullptr);
        if (tokens_image) {
            tokens_image->serialize(ser);
        }

        ser.write(tokens_audio != nullptr);
        if (tokens_audio) {
            tokens_audio->serialize(ser);
        }
    }
    void deserialize(mtmd_serialization & ser) {
        uint32_t type_raw = ser.read<uint32_t>();
        if (type_raw >= MTMD_INPUT_CHUNK_TYPE_COUNT) {
            throw std::runtime_error("invalid chunk type");
        }
        type = (mtmd_input_chunk_type)type_raw;

        uint64_t n_tokens_text = ser.read<uint64_t>();
        // reject before resize() so a tiny corrupted/malicious buffer can't force a huge allocation
        if (n_tokens_text > (ser.data.size() - ser.read_pos) / sizeof(int32_t)) {
            throw std::runtime_error("tokens_text length exceeds buffer size");
        }
        tokens_text.resize(n_tokens_text);
        for (uint64_t i = 0; i < n_tokens_text; i++) {
            tokens_text[i] = (llama_token)ser.read<int32_t>();
        }

        if (ser.read<bool>()) {
            tokens_image = std::make_unique<mtmd_image_tokens>();
            tokens_image->deserialize(ser);
        } else {
            tokens_image.reset();
        }

        if (ser.read<bool>()) {
            tokens_audio = std::make_unique<mtmd_audio_tokens>();
            tokens_audio->deserialize(ser);
        } else {
            tokens_audio.reset();
        }

        // catch buffers where the declared type doesn't match which payload is actually present,
        // so a mismatched chunk can't slip through and null-deref/abort later in an accessor
        if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE && !tokens_image) {
            throw std::runtime_error("type is IMAGE but tokens_image is missing");
        }
        if (type == MTMD_INPUT_CHUNK_TYPE_AUDIO && !tokens_audio) {
            throw std::runtime_error("type is AUDIO but tokens_audio is missing");
        }
    }
};

struct mtmd_input_chunks {
    std::vector<mtmd_input_chunk> entries;
};

struct mtmd_batch {
    mtmd_context * ctx;
    std::vector<const mtmd_input_chunk *> entries;
    mtmd_output output;
    bool encoded = false;
    mtmd_batch(mtmd_context * ctx): ctx(ctx) {}
    int32_t output_offset(const mtmd_input_chunk * chunk) const {
        if (!encoded) {
            return -1;
        }
        int32_t offset = 0;
        for (const auto * entry : entries) {
            if (entry == chunk) {
                return offset;
            }
            offset += mtmd_input_chunk_get_n_tokens(entry);
        }
        return -1;
    }
    int32_t n_tokens() const {
        int32_t n = 0;
        for (const auto * chunk : entries) {
            n += mtmd_input_chunk_get_n_tokens(chunk);
        }
        return n;
    }
};

// slice template, used by some llava-uhd models to correctly place the special tokens around image embeddings
// models not having it (llava-1.6) will process embeddings without any special tokens in-between
enum mtmd_slice_tmpl {
    MTMD_SLICE_TMPL_NONE,
    MTMD_SLICE_TMPL_MINICPMV_2_5,
    MTMD_SLICE_TMPL_MINICPMV_2_6,
    MTMD_SLICE_TMPL_LLAMA4,
    MTMD_SLICE_TMPL_IDEFICS3,
    MTMD_SLICE_TMPL_LFM2,
    MTMD_SLICE_TMPL_STEP3VL,
};

const char * mtmd_default_marker() {
    return "<__media__>";
}

static mtmd_flash_attn_type mtmd_to_flash_attn_type(enum llama_flash_attn_type flash_attn_type) {
    switch (flash_attn_type) {
        case LLAMA_FLASH_ATTN_TYPE_AUTO:     return MTMD_FLASH_ATTN_TYPE_AUTO;
        case LLAMA_FLASH_ATTN_TYPE_DISABLED: return MTMD_FLASH_ATTN_TYPE_DISABLED;
        case LLAMA_FLASH_ATTN_TYPE_ENABLED:  return MTMD_FLASH_ATTN_TYPE_ENABLED;
    }
    return MTMD_FLASH_ATTN_TYPE_AUTO;
}

mtmd_context_params mtmd_context_params_default() {
    mtmd_context_params params {
        /* use_gpu           */ true,
        /* device            */ nullptr,
        /* print_timings     */ true,
        /* n_threads         */ 4,
        /* image_marker      */ nullptr,
        /* media_marker      */ mtmd_default_marker(),
        /* flash_attn_type   */ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /* warmup            */ true,
        /* image_min_tokens  */ -1,
        /* image_max_tokens  */ -1,
        /* cb_eval           */ nullptr,
        /* cb_eval_user_data */ nullptr,
        /* batch_max_tokens  */ 1024,
        /* progress_callback */ nullptr,
        /* progress_callback_user_data */ nullptr,
        /* embd_cache_size_mib */ 0,
    };
    return params;
}

// chatterbox multilingual has a perceiver in its conditioning encoder (speaker encoding context)
static bool cbx_is_mtl(const mtmd_model & model) {
    return model.cbx_read_tensor("a.cenc.perceiver.pre_attention_query", nullptr, 0) > 0;
}

// a stage of the mmproj that is a libllama text model: its layers are stored under a prefix, with the libllama names
// libllama loads them from a synthetic GGUF: gdst holds the arch hparams, the tensor data is read from the mmproj file
struct mtmd_owned_llama_source {
    std::ifstream f;
    std::map<std::string, std::pair<size_t, size_t>> tensors; // name in the synthetic model -> offset and size in the mmproj
};

static void mtmd_owned_llama_set_tensor_data(ggml_tensor * t, void * user_data) {
    auto * src = (mtmd_owned_llama_source *) user_data;
    std::vector<uint8_t> buf(ggml_nbytes(t), 0);
    const std::string name = t->name;
    auto it = src->tensors.find(name);
    if (it != src->tensors.end()) {
        if (it->second.second != buf.size()) {
            throw std::runtime_error(mtmd_format("unexpected size of %s", t->name));
        }
        src->f.seekg((std::streamoff) it->second.first, std::ios::beg);
        if (!src->f.read((char *) buf.data(), (std::streamsize) buf.size())) {
            throw std::runtime_error(mtmd_format("failed to read %s", t->name));
        }
    } else {
        // optional tensors that libllama creates by itself, give them neutral values (scale = 1, dense_2 = identity, others = 0)
        // any other missing tensor is an error: a weight left at 0 gives wrong output without any error
        // (e.g. a model built from metadata has separate q, k, v and no fused qkv)
        auto ends_with = [&](const char * suffix) {
            const size_t n = strlen(suffix);
            return name.size() >= n && name.compare(name.size() - n, n, suffix) == 0;
        };
        const bool optional = ends_with("scale") || ends_with(".bias") || name == "dense_2.weight" ||
                              name == "cls.output.weight" || // Qwen3 reranking head, unused by YuE2 NAR
                              name == "rope_freqs.weight" || // granite, voxcpm2 residual LM
                              name == "token_embd.weight" || name == "output.weight"; // inputs are embedding rows, outputs are hidden states
        if (!optional || t->type != GGML_TYPE_F32) {
            throw std::runtime_error(mtmd_format("tensor %s is missing from the mmproj", t->name));
        }
        float * w = (float *) buf.data();
        if (ends_with("scale") || name == "rope_freqs.weight") {
            std::fill(w, w + ggml_nelements(t), 1.0f);
        } else if (name == "dense_2.weight") {
            GGML_ASSERT(t->ne[0] == t->ne[1]);
            for (int64_t i = 0; i < t->ne[0]; i++) {
                w[i * t->ne[0] + i] = 1.0f;
            }
        }
    }
    ggml_backend_tensor_set(t, buf.data(), 0, buf.size());
}

// the layers are the tensors "<prefix>blk.*" and "<prefix>output_norm.*" of the mmproj, n_tensors receives their count
static llama_model * mtmd_owned_llama_load(const char * fname, ggml_backend_dev_t device, gguf_context * gdst, const std::string & prefix, size_t & n_tensors) {
    ggml_context * meta = nullptr;
    gguf_init_params gparams = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context_ptr gsrc(gguf_init_from_file(fname, gparams));
    ggml_context_ptr meta_ptr(meta);
    if (!gsrc) {
        throw std::runtime_error(mtmd_format("failed to read %s", fname));
    }

    mtmd_owned_llama_source src;
    for (int64_t i = 0; i < gguf_get_n_tensors(gsrc.get()); i++) {
        const std::string name = gguf_get_tensor_name(gsrc.get(), i);
        if (name.rfind(prefix + "blk.", 0) != 0 && name.rfind(prefix + "output_norm.", 0) != 0) {
            continue;
        }
        // the synthetic model only takes the type from here, the shapes come from the hparams
        ggml_tensor t = *ggml_get_tensor(meta, name.c_str());
        ggml_set_name(&t, name.substr(prefix.size()).c_str());
        gguf_add_tensor(gdst, &t);
        src.tensors[t.name] = { gguf_get_data_offset(gsrc.get()) + gguf_get_tensor_offset(gsrc.get(), i), ggml_nbytes(&t) };
    }
    n_tensors = src.tensors.size();
    src.f = open_ifstream_binary(fname);
    if (!src.f) {
        throw std::runtime_error(mtmd_format("failed to open %s", fname));
    }

    llama_model_params mparams = llama_model_default_params();
    std::vector<ggml_backend_dev_t> devs;
    if (device && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        devs = { device, nullptr };
        mparams.devices      = devs.data();
        mparams.n_gpu_layers = -1;
    } else {
        mparams.n_gpu_layers = 0;
    }
    llama_model * model = llama_model_init_from_user(gdst, mtmd_owned_llama_set_tensor_data, &src, mparams);
    if (!model) {
        throw std::runtime_error(mtmd_format("failed to load the layers under %s", prefix.c_str()));
    }
    return model;
}

// yue2: the NAR layers are a qwen3 text model
static llama_model * mtmd_yue2_nar_load(const char * fname, ggml_backend_dev_t device, const mtmd_hparams & hparams) {
    const llm_arch arch = LLM_ARCH_QWEN3;
    gguf_context_ptr gdst(gguf_init_empty());
    auto key = [&](llm_kv kv) { return llama_arch_kv_name(arch, kv); };
    gguf_set_val_str(gdst.get(), key(LLM_KV_GENERAL_ARCHITECTURE).c_str(), llama_arch_name(arch));
    gguf_set_val_str(gdst.get(), key(LLM_KV_TOKENIZER_MODEL).c_str(),       "none");
    gguf_set_val_u32(gdst.get(), key(LLM_KV_VOCAB_SIZE).c_str(),                    1);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_CONTEXT_LENGTH).c_str(),                mtmd_graph_yue2_gen::n_ctx_max);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_EMBEDDING_LENGTH).c_str(),              hparams.n_embd);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_FEED_FORWARD_LENGTH).c_str(),           hparams.n_ff);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_BLOCK_COUNT).c_str(),                   hparams.n_layer);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_ATTENTION_HEAD_COUNT).c_str(),          hparams.n_head);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(),       hparams.n_head_kv);
    gguf_set_val_f32(gdst.get(), key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(),   hparams.eps);
    gguf_set_val_f32(gdst.get(), key(LLM_KV_ROPE_FREQ_BASE).c_str(),                mtmd_graph_yue2_gen::rope_theta);

    size_t n_tensors = 0;
    llama_model * model = mtmd_owned_llama_load(fname, device, gdst.get(), "a.gen.nar.", n_tensors);
    if (n_tensors != (size_t) hparams.n_layer * 11 + 1) {
        llama_model_free(model);
        throw std::runtime_error("yue2: unexpected NAR tensors in the mmproj");
    }
    return model;
}

// tiny-voca: the prosody and acoustic stacks, same arch as the text model
static llama_model * mtmd_tiny_voca_stack_load(const char * fname, ggml_backend_dev_t device, const mtmd_hparams & hparams, const char * prefix, int n_layer) {
    const llm_arch arch = LLM_ARCH_TINY_VOCA;
    gguf_context_ptr gdst(gguf_init_empty());
    auto key = [&](llm_kv kv) { return llama_arch_kv_name(arch, kv); };
    gguf_set_val_str(gdst.get(), key(LLM_KV_GENERAL_ARCHITECTURE).c_str(), llama_arch_name(arch));
    gguf_set_val_str(gdst.get(), key(LLM_KV_TOKENIZER_MODEL).c_str(),       "none");
    gguf_set_val_u32(gdst.get(), key(LLM_KV_VOCAB_SIZE).c_str(),                    1);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_CONTEXT_LENGTH).c_str(),                mtmd_graph_tiny_voca::n_max_frames);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_EMBEDDING_LENGTH).c_str(),              hparams.n_embd);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_FEED_FORWARD_LENGTH).c_str(),           hparams.n_ff);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_BLOCK_COUNT).c_str(),                   n_layer);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_ATTENTION_HEAD_COUNT).c_str(),          hparams.n_head);
    gguf_set_val_u32(gdst.get(), key(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(),       hparams.n_head);
    gguf_set_val_f32(gdst.get(), key(LLM_KV_ATTENTION_LAYERNORM_EPS).c_str(),       hparams.eps);
    gguf_set_val_f32(gdst.get(), key(LLM_KV_ROPE_FREQ_BASE).c_str(),                mtmd_graph_tiny_voca::rope_theta);
    gguf_set_val_bool(gdst.get(), key(LLM_KV_ATTENTION_CAUSAL).c_str(),             false);

    size_t n_tensors = 0;
    llama_model * model = mtmd_owned_llama_load(fname, device, gdst.get(), prefix, n_tensors);
    if (n_tensors != (size_t) n_layer * 18 + 2) {
        llama_model_free(model);
        throw std::runtime_error(mtmd_format("tiny_voca: unexpected tensors under %s in the mmproj", prefix));
    }
    return model;
}

// voxcpm2: the residual LM is a granite text model with RoPE off, its sizes come from the tensor shapes
static llama_model * mtmd_voxcpm2_res_load(const char * fname, ggml_backend_dev_t device, const mtmd_hparams & hparams) {
    using g = mtmd_graph_voxcpm2_gen;
    ggml_context * meta = nullptr;
    gguf_init_params gparams = { /*no_alloc =*/ true, /*ctx =*/ &meta };
    gguf_context_ptr gsrc(gguf_init_from_file(fname, gparams));
    ggml_context_ptr meta_ptr(meta);
    if (!gsrc) {
        throw std::runtime_error(mtmd_format("failed to read %s", fname));
    }
    auto shape = [&](const char * name) {
        const ggml_tensor * t = ggml_get_tensor(meta, name);
        if (!t) {
            throw std::runtime_error(mtmd_format("voxcpm2: missing tensor %s", name));
        }
        return t;
    };
    uint32_t n_layer = 0;
    while (ggml_get_tensor(meta, mtmd_format("a.gen.res.blk.%u.attn_norm.weight", n_layer).c_str())) {
        n_layer++;
    }
    const ggml_tensor * q    = shape("a.gen.res.blk.0.attn_q.weight");
    const ggml_tensor * k    = shape("a.gen.res.blk.0.attn_k.weight");
    const ggml_tensor * gate = shape("a.gen.res.blk.0.ffn_gate.weight");
    if (q->ne[1] % g::head_dim != 0 || k->ne[1] % g::head_dim != 0) {
        throw std::runtime_error(mtmd_format("voxcpm2: the residual LM heads are not of size %d", g::head_dim));
    }

    const llm_arch arch = LLM_ARCH_GRANITE;
    gguf_context_ptr gdst(gguf_init_empty());
    gguf_context * dst = gdst.get();
    auto key = [&](llm_kv kv) { return llama_arch_kv_name(arch, kv); };
    gguf_set_val_str (dst, key(LLM_KV_GENERAL_ARCHITECTURE).c_str(), llama_arch_name(arch));
    gguf_set_val_str (dst, key(LLM_KV_TOKENIZER_MODEL).c_str(),       "none");
    gguf_set_val_u32 (dst, key(LLM_KV_VOCAB_SIZE).c_str(),                    1);
    gguf_set_val_u32 (dst, key(LLM_KV_CONTEXT_LENGTH).c_str(),                g::n_ctx_res);
    gguf_set_val_u32 (dst, key(LLM_KV_EMBEDDING_LENGTH).c_str(),              (uint32_t) q->ne[0]);
    gguf_set_val_u32 (dst, key(LLM_KV_FEED_FORWARD_LENGTH).c_str(),           (uint32_t) gate->ne[1]);
    gguf_set_val_u32 (dst, key(LLM_KV_BLOCK_COUNT).c_str(),                   n_layer);
    gguf_set_val_u32 (dst, key(LLM_KV_ATTENTION_HEAD_COUNT).c_str(),          (uint32_t) (q->ne[1] / g::head_dim));
    gguf_set_val_u32 (dst, key(LLM_KV_ATTENTION_HEAD_COUNT_KV).c_str(),       (uint32_t) (k->ne[1] / g::head_dim));
    gguf_set_val_u32 (dst, key(LLM_KV_ATTENTION_KEY_LENGTH).c_str(),          g::head_dim); // kv_channels, may differ from n_embd / n_head
    gguf_set_val_u32 (dst, key(LLM_KV_ATTENTION_VALUE_LENGTH).c_str(),        g::head_dim);
    gguf_set_val_f32 (dst, key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS).c_str(),   hparams.eps);
    gguf_set_val_f32 (dst, key(LLM_KV_LOGIT_SCALE).c_str(),                   1.0f);
    gguf_set_val_bool(dst, key(LLM_KV_ROPE_SCALING_FINETUNED).c_str(),        false);

    size_t n_tensors = 0;
    llama_model * model = mtmd_owned_llama_load(fname, device, dst, "a.gen.res.", n_tensors);
    if (n_tensors != (size_t) n_layer * 9 + 1) {
        llama_model_free(model);
        throw std::runtime_error("voxcpm2: unexpected residual LM tensors in the mmproj");
    }
    return model;
}

struct mtmd_context {
    // must outlive the subcontexts below
    mtmd_models models;
    std::unique_ptr<mtmd_backends> backends; // shared by the subcontexts

    // held by every public function that runs a graph, the internals never lock
    std::mutex compute_mutex;

    std::unique_ptr<mtmd_subcontext> ctx_v; // vision
    std::unique_ptr<mtmd_subcontext> ctx_a; // audio
    mtmd_output output;
    mtmd_embd_cache embd_cache; // guarded by compute_mutex

    // generation context
    std::unique_ptr<mtmd_subcontext> ctx_gen_a; // audio

    // yue2: the NAR layers, run on a llama_context of their own, see mtmd_gen_flow_yue2()
    llama_model_ptr       yue2_nar;
    llama_flash_attn_type yue2_flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;

    // voxcpm2: the residual LM, each gen state has a llama_context of it, see mtmd_gen_code_voxcpm2()
    llama_model_ptr       voxcpm2_res;
    llama_flash_attn_type voxcpm2_flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;

    // tiny-voca: the frame stacks, run on llama_contexts of their own, see mtmd_gen_wav_tiny_voca()
    llama_model_ptr       tiny_voca_prosody;
    llama_model_ptr       tiny_voca_acoustic;
    llama_flash_attn_type tiny_voca_flash_attn = LLAMA_FLASH_ATTN_TYPE_AUTO;

    // gen-side reference data of the last encoded chunk (chatterbox), see mtmd_gen_state_set_ref()
    mtmd_gen_ref gen_ref;

    bool print_timings;
    int n_threads;
    std::string media_marker;
    const int n_embd_text = -1; // -1 means llm context not provided, skip checking this
    const llama_vocab * vocab = nullptr; // can be nullptr if text_model is not provided
    const llama_model * text_model = nullptr; // for the token embeddings of mtmd_audio_stream
    mtmd_pos_type pos_type;

    // these are not token, but strings used to mark the beginning and end of image/audio embeddings
    std::string img_beg;
    std::string img_end;
    std::string aud_beg;
    std::string aud_end;
    std::string vid_beg; // wraps a whole video (lazy bitmap with is_video)
    std::string vid_end;

    // for llava-uhd style models, we need special tokens in-between slices
    // minicpmv calls them "slices", llama 4 calls them "tiles"
    mtmd_slice_tmpl slice_tmpl = MTMD_SLICE_TMPL_NONE;
    std::vector<llama_token> tok_ov_img_start;  // overview image
    std::vector<llama_token> tok_ov_img_end;    // overview image
    std::vector<llama_token> tok_slices_start;  // start of all slices
    std::vector<llama_token> tok_slices_end;    // end of all slices
    std::vector<llama_token> tok_sli_img_start; // single slice start
    std::vector<llama_token> tok_sli_img_end;   // single slice end
    std::vector<llama_token> tok_sli_img_mid;   // between 2 slices
    std::vector<llama_token> tok_row_end;       // end of row
    bool tok_row_end_trail = false;
    bool ov_img_first      = false;

    // MiniCPM-V 4.6/4.7 prepends an <image_id>N</image_id> tag before <image>
    bool has_prompt_img_id = false;

    // Kimi-K3.1 writes the original image size after img_beg
    bool has_prompt_img_size = false;

    // string template for slice image delimiters with row/col (idefics3)
    std::string sli_img_start_tmpl;

    std::unique_ptr<mtmd_audio_preprocessor> audio_preproc;
    std::unique_ptr<mtmd_image_preprocessor> image_preproc;

    // batching
    int32_t batch_max_tokens;

    // TODO @ngxson : add timings

    mtmd_context(const char * mmproj_fname,
                   const llama_model * text_model,
                   const mtmd_context_params & ctx_params,
                   bool no_alloc = false) :
        print_timings   (ctx_params.print_timings),
        n_threads       (ctx_params.n_threads),
        media_marker    (ctx_params.media_marker),
        n_embd_text     (text_model ? llama_model_n_embd_inp(text_model) : -1),
        vocab           (text_model ? llama_model_get_vocab(text_model) : nullptr),
        text_model      (text_model),
        batch_max_tokens(ctx_params.batch_max_tokens)
    {
        if (ctx_params.embd_cache_size_mib > 0) {
            constexpr size_t mib = 1024 * 1024;
            const size_t max_mib = std::numeric_limits<size_t>::max() / mib;
            const size_t req_mib = static_cast<size_t>(ctx_params.embd_cache_size_mib);
            if (req_mib > max_mib) {
                LOG_WRN("%s: embd_cache_size_mib (%zu) exceeds address space, capping to %zu MiB\n", __func__, req_mib, max_mib);
                embd_cache.limit = max_mib * mib;
            } else {
                embd_cache.limit = req_mib * mib;
            }
            LOG_INF("%s: image embedding cache enabled, limit %zu MiB\n", __func__, embd_cache.limit / mib);
        }
        if (ctx_params.image_marker != nullptr) {
            throw std::runtime_error("custom image_marker is not supported anymore, use media_marker instead");
        }

        if (media_marker.empty()) {
            throw std::runtime_error("media_marker must not be empty");
        }

        if (text_model) {
            auto decoder_rope_type = llama_model_rope_type(text_model);
            switch (decoder_rope_type) {
                case LLAMA_ROPE_TYPE_NONE:
                case LLAMA_ROPE_TYPE_NORM:
                case LLAMA_ROPE_TYPE_NEOX:
                    {
                        pos_type = MTMD_POS_TYPE_NORMAL;
                    } break;
                case LLAMA_ROPE_TYPE_MROPE:
                case LLAMA_ROPE_TYPE_IMROPE:
                    {
                        pos_type = MTMD_POS_TYPE_MROPE;
                    } break;
                default:
                    throw std::runtime_error(mtmd_format("unsupported decoder rope type: %d\n", decoder_rope_type));
            }
        }

        ggml_backend_dev_t device = mtmd_select_device(ctx_params.use_gpu, ctx_params.device);

        mtmd_model_params model_params;
        model_params.image_min_tokens            = ctx_params.image_min_tokens;
        model_params.image_max_tokens            = ctx_params.image_max_tokens;
        model_params.no_alloc                    = no_alloc;
        model_params.progress_callback           = ctx_params.progress_callback;
        model_params.progress_callback_user_data = ctx_params.progress_callback_user_data;

        ggml_backend_buffer_type_t buft = device
            ? ggml_backend_dev_buffer_type(device)
            : ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
        models = mtmd_model_load(mmproj_fname, model_params, buft);

        // soprano and pocket-tts without voice cloning have no encoder
        if (!models.v && !models.a && !models.gen_a) {
            throw std::runtime_error(mtmd_format("Failed to load mmproj model from %s\n", mmproj_fname));
        }

        int max_nodes = 0;
        for (const auto * m : { models.v.get(), models.a.get(), models.gen_a.get() }) {
            if (m) {
                max_nodes = std::max(max_nodes, m->max_nodes);
            }
        }

        // no_alloc only measures memory, nothing is computed
        backends = std::make_unique<mtmd_backends>(device, no_alloc ? 1 : ctx_params.n_threads, max_nodes,
                                                   ctx_params.cb_eval, ctx_params.cb_eval_user_data);

        // like llama_context::sched_reserve(), each warmup reserves its graph on the shared scheduler
        mtmd_subctx_params sctx_params {
            /* flash_attn_type   */ mtmd_to_flash_attn_type(ctx_params.flash_attn_type),
            /* warmup            */ ctx_params.warmup,
        };
        if (models.v) {
            ctx_v = std::make_unique<mtmd_subcontext>(*models.v, *backends, sctx_params);
        }
        if (models.a) {
            ctx_a = std::make_unique<mtmd_subcontext>(*models.a, *backends, sctx_params);
        }
        if (models.gen_a) {
            ctx_gen_a = std::make_unique<mtmd_subcontext>(*models.gen_a, *backends, sctx_params);
        }

        if (models.gen_a && models.gen_a->proj_type == PROJECTOR_TYPE_YUE2_GEN && !no_alloc) {
            yue2_nar.reset(mtmd_yue2_nar_load(mmproj_fname, device, models.gen_a->hparams));
            yue2_flash_attn = ctx_params.flash_attn_type;
        }
        if (models.gen_a && models.gen_a->proj_type == PROJECTOR_TYPE_VOXCPM2_GEN && !no_alloc) {
            voxcpm2_res.reset(mtmd_voxcpm2_res_load(mmproj_fname, device, models.gen_a->hparams));
            voxcpm2_flash_attn = ctx_params.flash_attn_type;
        }
        if (models.gen_a && models.gen_a->proj_type == PROJECTOR_TYPE_TINY_VOCA && !no_alloc) {
            using g = mtmd_graph_tiny_voca;
            const auto & hp = models.gen_a->hparams;
            tiny_voca_prosody .reset(mtmd_tiny_voca_stack_load(mmproj_fname, device, hp, "a.gen.prosody.",  g::n_prosody_layer));
            tiny_voca_acoustic.reset(mtmd_tiny_voca_stack_load(mmproj_fname, device, hp, "a.gen.acoustic.", g::n_acoustic_layer));
            tiny_voca_flash_attn = ctx_params.flash_attn_type;
        }
        for (size_t i = 0; i < backends->ptrs.size(); ++i) {
            const size_t size = ggml_backend_sched_get_buffer_size(backends->sched.get(), backends->ptrs[i]);
            if (size > 1) {
                LOG_INF("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                        ggml_backend_buft_name(backends->bufts[i]), size / 1024.0 / 1024.0);
            }
        }

        // if both vision and audio mmproj are present, we need to validate their n_embd
        // deepstack vision rows are wider (e.g. Qwen3-Omni); the audio rows are zero-padded to that width
        if (ctx_v && ctx_a) {
            int n_embd_v = ctx_v->model.n_mmproj_embd();
            int n_embd_a = ctx_a->model.n_mmproj_embd();
            if (n_embd_a <= 0) {
                throw std::runtime_error(mtmd_format(
                    "invalid audio mmproj, its width is %d\n", n_embd_a));
            }
            if (n_embd_v != (int64_t) n_embd_a * (1 + ctx_v->model.n_deepstack_layers)) {
                throw std::runtime_error(mtmd_format(
                    "mismatch between vision and audio mmproj (n_embd_v = %d, n_embd_a = %d),"
                    " the vision width must be the audio width times (1 + deepstack layers of the vision model)\n",
                    n_embd_v, n_embd_a));
            }
        }

        // the vision width is the row width of the context, the audio rows are padded to it
        // a gen-only mmproj is validated below
        int n_embd_mmproj = ctx_v || ctx_a ? (ctx_v ? ctx_v : ctx_a)->model.n_mmproj_embd() : n_embd_text;
        if (n_embd_text > 0 && n_embd_text != n_embd_mmproj) {
            throw std::runtime_error(mtmd_format(
                "mismatch between text model (n_embd = %d) and mmproj (n_embd = %d)\n"
                "hint: you may be using wrong mmproj\n",
                n_embd_text, n_embd_mmproj));
        }
        if (ctx_gen_a) {
            int n_embd_gen = ctx_gen_a->model.n_mmproj_embd();
            if (n_embd_text > 0 && n_embd_text != n_embd_gen) {
                throw std::runtime_error(mtmd_format(
                    "mismatch between text model (n_embd = %d) and gen-audio mmproj (n_embd = %d)\n"
                    "hint: you may be using wrong mmproj\n",
                    n_embd_text, n_embd_gen));
            }
        }
        if (ctx_v) {
            init_vision();
        }
        if (ctx_a) {
            init_audio(ctx_params.warmup);
        }
        if (backends->backend != backends->backend_cpu) {
            if (batch_max_tokens > 0 && ((ctx_v && ctx_v->support_batch) || (ctx_a && ctx_a->support_batch))) {
                const size_t row_size = sizeof(float) * (size_t) n_embd_mmproj;
                if (row_size > SIZE_MAX / (size_t) batch_max_tokens) {
                    throw std::runtime_error("mtmd output buffer too large");
                }
                backends->output_size = std::max(backends->output_size, row_size * batch_max_tokens);
            }
            if (ctx_params.warmup && !no_alloc) {
                backends->reserve_output();
            }
        }
    }

    void init_vision() {
        GGML_ASSERT(ctx_v != nullptr);
        image_preproc.reset();

        projector_type proj = ctx_v->model.proj_type;

        switch (proj) {
            case PROJECTOR_TYPE_MLP:
            case PROJECTOR_TYPE_MLP_NORM:
            case PROJECTOR_TYPE_LDP:
            case PROJECTOR_TYPE_LDPV2:
            case PROJECTOR_TYPE_COGVLM:
            case PROJECTOR_TYPE_JANUS_PRO:
            case PROJECTOR_TYPE_GLM_EDGE:
                {
                    bool has_pinpoints = !ctx_v->model.hparams.image_res_candidates.empty();
                    if (has_pinpoints) {
                        image_preproc = std::make_unique<mtmd_image_preprocessor_llava_uhd>(models.v.get());
                    } else {
                        image_preproc = std::make_unique<mtmd_image_preprocessor_fixed_size>(models.v.get());
                    }
                } break;
            case PROJECTOR_TYPE_MINICPMV:
                {
                    int minicpmv_version = ctx_v->model.hparams.minicpmv_version;
                    if (minicpmv_version == 2) {
                        // minicpmv 2.5 format:
                        // <image> (overview) </image><slice><image> (slice) </image><image> (slice) </image>\n ... </slice>
                        slice_tmpl        = MTMD_SLICE_TMPL_MINICPMV_2_5;
                        tok_ov_img_start  = {lookup_token("<image>")};
                        tok_ov_img_end    = {lookup_token("</image>")};
                        tok_slices_start  = {lookup_token("<slice>")};
                        tok_slices_end    = {lookup_token("</slice>")};
                        tok_sli_img_start = tok_ov_img_start;
                        tok_sli_img_end   = tok_ov_img_end;
                        tok_row_end       = {lookup_token("\n")};
                        tok_row_end_trail = false; // no trailing end-of-row token
                        ov_img_first      = true;
                    } else if (minicpmv_version == 3 || minicpmv_version == 4 || minicpmv_version == 5 || minicpmv_version == 6 || minicpmv_version == 100045) {
                        // minicpmv 2.6 format:
                        // <image> (overview) </image><slice> (slice) </slice><slice> (slice) </slice>\n ...
                        slice_tmpl        = MTMD_SLICE_TMPL_MINICPMV_2_6;
                        tok_ov_img_start  = {lookup_token("<image>")};
                        tok_ov_img_end    = {lookup_token("</image>")};
                        tok_sli_img_start = {lookup_token("<slice>")};
                        tok_sli_img_end   = {lookup_token("</slice>")};
                        tok_row_end       = {lookup_token("\n")};
                        tok_row_end_trail = false; // no trailing end-of-row token
                        ov_img_first      = true;

                    } else if (minicpmv_version != 0) {
                        throw std::runtime_error(mtmd_format("unsupported minicpmv version: %d\n", minicpmv_version));
                    }
                    image_preproc = std::make_unique<mtmd_image_preprocessor_llava_uhd>(models.v.get());
                } break;
            case PROJECTOR_TYPE_MINICPMV4_6:
            case PROJECTOR_TYPE_MINICPMV4_7:
            case PROJECTOR_TYPE_MINICPMO5_5:
            case PROJECTOR_TYPE_MINICPM_OCR_1_0:
                {
                    slice_tmpl        = MTMD_SLICE_TMPL_MINICPMV_2_6;
                    tok_ov_img_start  = {lookup_token("<image>")};
                    tok_ov_img_end    = {lookup_token("</image>")};
                    tok_sli_img_start = {lookup_token("<slice>")};
                    tok_sli_img_end   = {lookup_token("</slice>")};
                    tok_row_end       = {lookup_token("\n")};
                    tok_row_end_trail = false; // no trailing end-of-row token
                    ov_img_first      = true;
                    has_prompt_img_id = true;
                    if (ctx_v->model.proj_type == PROJECTOR_TYPE_MINICPM_OCR_1_0) {
                        image_preproc = std::make_unique<mtmd_image_preprocessor_minicpm_ocr_1_0>(models.v.get());
                    } else {
                        image_preproc = std::make_unique<mtmd_image_preprocessor_minicpmv>(models.v.get());
                    }
                } break;
            case PROJECTOR_TYPE_QWEN3VL:
                {
                    // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                    img_beg = "<|vision_start|>";
                    img_end = "<|vision_end|>";
                    // vllm-d3 has the same projector as Qwen3-VL, only the text model tells them apart
                    char decision_type[64];
                    if (text_model && llama_model_meta_val_str(text_model, "qwen35.decision.type", decision_type, sizeof(decision_type)) >= 0
                            && std::string(decision_type) == "vllm-d3") {
                        models.v->hparams.video_max_frames       = 32;
                        models.v->hparams.video_max_frame_tokens = 196; // 200704 pixels
                    }
                    image_preproc = std::make_unique<mtmd_image_preprocessor_qwen3vl>(models.v.get());
                } break;
            case PROJECTOR_TYPE_QWEN2VL:
            case PROJECTOR_TYPE_QWEN25VL:
            case PROJECTOR_TYPE_LING3VL:
            case PROJECTOR_TYPE_MIMOVL:
            case PROJECTOR_TYPE_MAGEVL:
                {
                    // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                    img_beg = "<|vision_start|>";
                    img_end = "<|vision_end|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_MINIMAX_M3:
                {
                    // ]<]start of image[>[ ... (image embeddings) ... ]<]end of image[>[
                    img_beg = "]<]start of image[>[";
                    img_end = "]<]end of image[>[";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_SENSENOVA_U1:
                {
                    img_beg = "<img>";
                    img_end = "</img>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_INKLING2V:
                {
                    // the chat template code gives the image its own message block
                    img_beg = "<|content_image|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_inkling2v>(models.v.get());
                } break;
            case PROJECTOR_TYPE_MUSE_GLIMMER:
            case PROJECTOR_TYPE_MUSE_GLIMMER_1_5:
                {
                    img_beg = "<|image_start|>";
                    img_end = "<|image_end|>";
                    vid_beg = "<|vid_start|>";
                    vid_end = "<|vid_end|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_muse_glimmer>(models.v.get());
                } break;
            case PROJECTOR_TYPE_LFM3VL:
                {
                    // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                    img_beg = "<|vision_start|>";
                    img_end = "<|vision_end|>";
                    vid_beg = img_beg;
                    vid_end = img_end;
                    image_preproc = std::make_unique<mtmd_image_preprocessor_lfm3vl>(models.v.get());
                } break;
            case PROJECTOR_TYPE_YOUTUVL:
                {
                    // <|vision_start|> ... (image embeddings) ... <|vision_end|>
                    img_beg = "<|vision_start|>";
                    img_end = "<|vision_end|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_youtuvl>(models.v.get());
                } break;
            case PROJECTOR_TYPE_YASA2:
                {
                    img_beg = "<image>";
                    img_end = "</image>";
                    // Currently only supprots single-tile preprocessing: any input is downscaled
                    // to one image_size x image_size tile (64 output tokens via 8x8 adaptive avg
                    // pool).
                    // However, the model itself supports llava-uhd multi-tile tiling for high-res
                    // images. This will be implemented in a future PR (dispatch on has_pinpoints
                    // - see LDP/COGVLM branch above) and emit image_grid_pinpoints in the conversion
                    // script.
                    image_preproc = std::make_unique<mtmd_image_preprocessor_fixed_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_GEMMA3:
            case PROJECTOR_TYPE_GEMMA3NV:
                {
                    // <start_of_image> ... (image embeddings) ... <end_of_image>
                    img_beg = "<start_of_image>";
                    img_end = "<end_of_image>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_fixed_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_IDEFICS3:
                {
                    // https://github.com/huggingface/transformers/blob/a42ba80fa520c784c8f11a973ca9034e5f859b79/src/transformers/models/idefics3/processing_idefics3.py#L192-L215
                    slice_tmpl         = MTMD_SLICE_TMPL_IDEFICS3;
                    tok_ov_img_start   = {lookup_token("\n\n"), lookup_token("<fake_token_around_image>"), lookup_token("<global-img>")};
                    tok_ov_img_end     = {lookup_token("<fake_token_around_image>")};
                    tok_row_end        = {lookup_token("\n")};
                    sli_img_start_tmpl = "<fake_token_around_image><row_%d_col_%d>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_idefics3>(models.v.get());
                } break;
            case PROJECTOR_TYPE_PIXTRAL:
                {
                    // https://github.com/huggingface/transformers/blob/1cd110c6cb6a6237614130c470e9a902dbc1a4bd/docs/source/en/model_doc/pixtral.md
                    img_end = "[IMG_END]";
                    if (ctx_v->model.hparams.image_longest_edge > 0) {
                        image_preproc = std::make_unique<mtmd_image_preprocessor_longest_edge>(models.v.get());
                    } else {
                        image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                    }
                } break;
            case PROJECTOR_TYPE_PHI4:
                {
                    // Phi-4 uses media marker insertion only. Keep image boundary text empty.
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_LLAMA4:
                {
                    // (more details in mtmd_context constructor)
                    img_beg = "<|image_start|>";
                    img_end = "<|image_end|>";
                    LOG_WRN("%s: llama 4 vision is known to have degraded quality:\n"
                            "    https://github.com/ggml-org/llama.cpp/pull/13282\n", __func__);
                    image_preproc = std::make_unique<mtmd_image_preprocessor_llava_uhd>(models.v.get());
                    ov_img_first = false;
                } break;
            case PROJECTOR_TYPE_STEP3VL:
                {
                    // Step3 format:
                    //   <patch_start> (patch) <patch_end> [<patch_newline>]
                    //   ... (all patch rows)
                    //   <im_start> (overview) <im_end>
                    slice_tmpl        = MTMD_SLICE_TMPL_STEP3VL;
                    tok_ov_img_start  = {lookup_token("<im_start>")};
                    tok_ov_img_end    = {lookup_token("<im_end>")};
                    tok_sli_img_start = {lookup_token("<patch_start>")};
                    tok_sli_img_end   = {lookup_token("<patch_end>")};
                    tok_row_end       = {lookup_token("<patch_newline>")};
                    tok_row_end_trail = false;
                    ov_img_first      = false; // patches first, overview last
                    image_preproc = std::make_unique<mtmd_image_preprocessor_step3vl>(models.v.get());
                } break;
            case PROJECTOR_TYPE_INTERNVL:
                {
                    // <img> ... (image embeddings) ... </img>
                    img_beg = "<img>";
                    img_end = "</img>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_internvl>(models.v.get());
                    ov_img_first = false;
                } break;
            case PROJECTOR_TYPE_COHERE2V:
                {
                    // <|START_OF_IMG|> (tile embeddings) <|IMG_LINE_BREAK|> ... <|END_OF_IMG|>
                    img_beg = "<|START_OF_IMG|>";
                    img_end = "<|END_OF_IMG|>";
                    tok_sli_img_end = {lookup_token("<|IMG_LINE_BREAK|>")};
                    tok_ov_img_end  = tok_sli_img_end;
                    ov_img_first = false;
                    image_preproc = std::make_unique<mtmd_image_preprocessor_cohere2v>(models.v.get());
                } break;
            case PROJECTOR_TYPE_KIMIVL:
                {
                    // <|media_start|> ... (image embeddings) ... <|media_end|>
                    img_beg = "<|media_start|>";
                    img_end = "<|media_end|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_KIMIK25:
                {
                    // GLM-5.2-V reuses the Kimi-K2.5 vision encoder and projector, but marks
                    // images with its own tokens, so decide based on the text model vocab
                    if (lookup_token("<|begin_of_image|>") != LLAMA_TOKEN_NULL) {
                        // <|begin_of_image|> ... (image embeddings) ... <|end_of_image|>
                        img_beg = "<|begin_of_image|>";
                        img_end = "<|end_of_image|>";
                        image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                    } else {
                        // <|media_begin|> ... (image embeddings) ... <|media_end|>
                        img_beg = "<|media_begin|>";
                        img_end = "<|media_end|>";
                        image_preproc = std::make_unique<mtmd_image_preprocessor_kimik25>(models.v.get());
                    }
                } break;
            case PROJECTOR_TYPE_KIMIK31:
                {
                    // <|media_begin|>image WxH<|media_content|> ... (image embeddings) ... <|media_end|>
                    img_beg = "<|media_begin|>";
                    img_end = "<|media_end|>";
                    has_prompt_img_size = true;
                    image_preproc = std::make_unique<mtmd_image_preprocessor_kimik25>(models.v.get());
                } break;
            case PROJECTOR_TYPE_LIGHTONOCR:
                {
                    // <|im_start|> ... (image embeddings) ... <|im_end|>
                    img_beg = "<|im_start|>";
                    img_end = "<|im_end|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_longest_edge>(models.v.get());
                } break;
            case PROJECTOR_TYPE_DEEPSEEK4V:
                {
                    // no vocab tokens are added; the start/end/newline markers are learned embeddings emitted by the encoder
                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseek4v>(models.v.get());
                } break;
            case PROJECTOR_TYPE_DEEPSEEK41V:
                {
                    // as deepseek4v: markers come from the encoder, the block is decoded causally
                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseek41v>(models.v.get());
                } break;
            case PROJECTOR_TYPE_DOTS_OCR:
            case PROJECTOR_TYPE_DOTS3NOTE_V:
                {
                    // <|img|> ... (image embeddings) ... <|endofimg|>
                    img_beg = "<|img|>";
                    img_end = "<|endofimg|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_NEMOTRON_V2_VL:
                {
                    image_preproc = std::make_unique<mtmd_image_preprocessor_fixed_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_NEMOTRON_OMNI:
                {
                    img_beg = "<img>";
                    img_end = "</img>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_LFM2:
                {
                    // multi-tile:
                    //   <|image_start|>
                    //     <|img_row_1_col_1|> (tile) <|img_row_1_col_2|> (tile) ...
                    //     <|img_thumbnail|> (thumbnail)
                    //   <|image_end|>
                    // single-tile:
                    //   <|image_start|> (image) <|image_end|>
                    img_beg            = "<|image_start|>";
                    img_end            = "<|image_end|>";
                    slice_tmpl         = MTMD_SLICE_TMPL_LFM2;
                    sli_img_start_tmpl = "<|img_row_%d_col_%d|>";
                    tok_ov_img_start   = {lookup_token("<|img_thumbnail|>")};
                    ov_img_first       = false;
                    image_preproc = std::make_unique<mtmd_image_preprocessor_lfm2>(models.v.get());
                } break;
            case PROJECTOR_TYPE_D1OMNI_V:
                {
                    // same tiles and thumbnail as lfm2, without separator tokens
                    image_preproc = std::make_unique<mtmd_image_preprocessor_lfm2>(models.v.get());
                } break;
            case PROJECTOR_TYPE_GLM4V:
                {
                    // <|begin_of_image|> ... (image embeddings) ... <|end_of_image|>
                    img_beg = "<|begin_of_image|>";
                    img_end = "<|end_of_image|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_GLM5V:
                {
                    // <|begin_of_image|> ... (image embeddings) ... <|end_of_image|>
                    img_beg = "<|begin_of_image|>";
                    img_end = "<|end_of_image|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_glm5v>(models.v.get());
                } break;
            case PROJECTOR_TYPE_PADDLEOCR:
                {
                    // <|IMAGE_START|> ... (image embeddings) ... <|IMAGE_END|>
                    img_beg = "<|IMAGE_START|>";
                    img_end = "<|IMAGE_END|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_GEMMA4V:
            case PROJECTOR_TYPE_GEMMA4UV:
                {
                    // <|image> ... (image embeddings) ... <image|>
                    img_beg = "<|image>";
                    img_end = "<image|>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_DEEPSEEKOCR:
            case PROJECTOR_TYPE_DEEPSEEKOCR2:
                {
                    img_end = "\n"; // prevent empty batch on llama-server
                    image_preproc = std::make_unique<mtmd_image_preprocessor_deepseekocr>(models.v.get());
                    ov_img_first = false;
                } break;
            case PROJECTOR_TYPE_HUNYUANVL:
                {
                    // note: these use fullwidth ｜ (U+FF5C) and ▁ (U+2581) to match the tokenizer vocabulary
                    img_beg = "<｜hy_place▁holder▁no▁100｜>";
                    img_end = "<｜hy_place▁holder▁no▁101｜>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_HY_V4_FLASH:
                {
                    if (text_model && pos_type != MTMD_POS_TYPE_MROPE) {
                        throw std::runtime_error("the hy_v4_flash projector needs a text model with M-RoPE rope sections");
                    }
                    img_beg = "<｜hy_image▁start:opensource｜>";
                    img_end = "<｜hy_image▁end:opensource｜>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_EXAONE4_5:
                {
                    // <vision> ... (image embeddings) ... </vision>
                    img_beg = "<vision>";
                    img_end = "</vision>";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_dyn_size>(models.v.get());
                } break;
            case PROJECTOR_TYPE_GRANITE_DOCLING_V2:
                {
                    // Tiles are emitted in raster order, followed by the thumbnail when present.
                    img_beg            = "";
                    img_end            = "";
                    sli_img_start_tmpl = "<fake_token_around_image><row_%d_col_%d>";
                    tok_row_end        = {lookup_token("\n")};
                    tok_row_end_trail  = true;
                    // the overview prefix supplies the two newlines after the final tile row
                    tok_ov_img_start   = {lookup_token("\n\n"), lookup_token("<fake_token_around_image>"), lookup_token("<global-img>")};
                    tok_ov_img_end     = {lookup_token("<fake_token_around_image>")};
                    ov_img_first       = false;
                    image_preproc = std::make_unique<mtmd_image_preprocessor_granite_docling_v2>(models.v.get());
                } break;
            case PROJECTOR_TYPE_GRANITE4_VISION:
                {
                    // ... (image embeddings) \n ...
                    img_beg = "";
                    img_end = "\n";
                    image_preproc = std::make_unique<mtmd_image_preprocessor_granite>(models.v.get());
                } break;
            default:
                throw std::runtime_error(mtmd_format("%s: unexpected vision projector type %d\n", __func__, proj));
        }

        GGML_ASSERT(image_preproc != nullptr);
    }

    void init_audio(bool warmup) {
        GGML_ASSERT(ctx_a != nullptr);
        audio_preproc.reset();

        projector_type proj = ctx_a->model.proj_type;

        LOG_WRN("%s: audio input is in experimental stage and may have reduced quality:\n"
                "    https://github.com/ggml-org/llama.cpp/discussions/13759\n", __func__);

        // set preprocessor
        switch (proj) {
            case PROJECTOR_TYPE_QWEN2A:
            case PROJECTOR_TYPE_QWEN25O:
                {
                    // <|audio_bos|> ... (embeddings) ... <|audio_eos|>
                    aud_beg = "<|audio_bos|>";
                    aud_end = "<|audio_eos|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_whisper>(models.a.get());
                } break;
            case PROJECTOR_TYPE_HIGGS_AUDIO:
                {
                    // the 4s chunks are joined in one <|audio_bos|> ... <|audio_eos|> span
                    aud_beg = "<|audio_bos|>";
                    aud_end = "<|audio_eos|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_higgs_audio>(models.a.get());
                } break;
            case PROJECTOR_TYPE_VIBEVOICE_ASR:
                {
                    aud_beg = "<|object_ref_start|>";
                    aud_end = "<|object_ref_end|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_vibevoice_asr>(models.a.get());
                } break;
            case PROJECTOR_TYPE_MUSE_SPARK_AUDIO:
                {
                    aud_beg = "<|soft_audio_start|>";
                    aud_end = "<|soft_audio_end|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_muse_spark_audio>(models.a.get());
                } break;
            case PROJECTOR_TYPE_QWEN3A:
                {
                    aud_beg = "<|audio_start|>";
                    aud_end = "<|audio_end|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_qwen3a>(models.a.get());
                } break;
            case PROJECTOR_TYPE_FISH_RT_A:
                {
                    // see mtmd_fish_rt_encode() for the markers between the blocks
                    aud_beg = "<|audio_start|>";
                    aud_end = "<|audio_end|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_fish_rt>(models.a.get());
                } break;
            case PROJECTOR_TYPE_VOXTRAL:
                {
                    // [BEGIN_AUDIO] ... (embeddings) ...
                    aud_beg = "[BEGIN_AUDIO]";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_whisper>(models.a.get());
                } break;
            case PROJECTOR_TYPE_MUSIC_FLAMINGO:
                {
                    // <sound> ... (embeddings) ...
                    aud_beg = "<sound>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_whisper>(models.a.get());
                } break;
            case PROJECTOR_TYPE_VOXTRAL_RT:
            case PROJECTOR_TYPE_MOSHI:
                {
                    // audio and text share positions, only usable via mtmd_audio_stream
                } break;
            case PROJECTOR_TYPE_ULTRAVOX:
            case PROJECTOR_TYPE_GLMA:
            case PROJECTOR_TYPE_MERALION:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_whisper>(models.a.get());
                } break;
            case PROJECTOR_TYPE_LFM2A:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_conformer>(models.a.get());
                } break;
            case PROJECTOR_TYPE_D1OMNI_A:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_d1omni>(models.a.get());
                } break;
            case PROJECTOR_TYPE_LFM3A:
                {
                    // LFM3-Omni wraps the audio in the image span, LFM3-Audio (no vision tower) places it bare
                    if (ctx_v) {
                        aud_beg = img_beg;
                        aud_end = img_end;
                    }
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_lfm3a>(models.a.get());
                } break;
            case PROJECTOR_TYPE_GRANITE_SPEECH:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_granite_speech>(models.a.get());
                } break;
            case PROJECTOR_TYPE_GEMMA4A:
                {
                    aud_beg = "<|audio>";
                    aud_end = "<audio|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_gemma4a>(models.a.get());
                } break;
            case PROJECTOR_TYPE_PARAKEET:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_parakeet>(models.a.get());
                } break;
            case PROJECTOR_TYPE_NEMOTRON_TRANSCRIBE:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_nemotron_transcribe>(models.a.get());
                } break;
            case PROJECTOR_TYPE_COHERE_ASR_V2:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_cohere_asr_v2>(models.a.get());
                } break;
            case PROJECTOR_TYPE_GEMMA4UA:
                {
                    aud_beg = "<|audio>";
                    aud_end = "<audio|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_gemma4ua>(models.a.get());
                } break;
            case PROJECTOR_TYPE_DOTS3NOTE_A:
                {
                    // <|audio_comp_start|> ... (embeddings) ... <|audio_comp_end|>
                    aud_beg = "<|audio_comp_start|>";
                    aud_end = "<|audio_comp_end|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_dots3note>(models.a.get());
                } break;
            case PROJECTOR_TYPE_MIMO_AUDIO:
                {
                    aud_beg = "<|mimo_audio_start|>";
                    aud_end = "<|mimo_audio_end|>";
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_mimo_audio>(models.a.get());
                } break;
            case PROJECTOR_TYPE_QWEN3TTS_SPKENC:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_qwen3tts_spk>(models.a.get());
                } break;
            case PROJECTOR_TYPE_ZONOS3_SPKENC:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_zonos3_spk>(models.a.get());
                } break;
            case PROJECTOR_TYPE_POCKETTTS_SPKENC:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_pockettts>(models.a.get());
                } break;
            case PROJECTOR_TYPE_FISH_S2_SPKENC:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_spk_ref>(models.a.get(), mtmd_hparams::fish_s2_max_spk_seconds);
                } break;
            case PROJECTOR_TYPE_VOXCPM2_SPKENC:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_spk_ref>(models.a.get(), mtmd_hparams::voxcpm2_max_spk_seconds);
                } break;
            case PROJECTOR_TYPE_REVERB_SPKENC:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_spk_ref>(models.a.get(), mtmd_graph_reverb_spkenc::max_spk_seconds);
                } break;
            case PROJECTOR_TYPE_CHATTERBOX_SPKENC:
                {
                    audio_preproc = std::make_unique<mtmd_audio_preprocessor_chatterbox_ref>(models.a.get(), cbx_is_mtl(*models.a));
                } break;
            default:
                throw std::runtime_error(mtmd_format("%s: unexpected audio projector type %d\n", __func__, proj));
        }

        // initialize audio preprocessor
        if (audio_preproc) {
            audio_preproc->mel_config.n_threads = n_threads;
            audio_preproc->mel_config.sched     = backends->sched.get();
            audio_preproc->initialize();
            // only the preprocessors that use the log-mel graph fill n_fft_bins
            if (audio_preproc->mel_config.n_fft_bins > 0 && warmup) {
                mtmd_audio_log_mel_reserve(audio_preproc->mel_config);
            }
        }
    }

    // get the subcontext based on chunk type
    mtmd_subcontext * get_subctx(const mtmd_input_chunk * chunk) const {
        if (chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
            return ctx_v.get();
        } else if (chunk->type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            return ctx_a.get();
        }
        GGML_ABORT("unknown chunk type");
    }

    projector_type proj_type_v() const {
        return ctx_v ? ctx_v->model.proj_type : PROJECTOR_TYPE_UNKNOWN;
    }

    projector_type proj_type_a() const {
        return ctx_a ? ctx_a->model.proj_type : PROJECTOR_TYPE_UNKNOWN;
    }

    // [LFM3_OMNI] the audio of a video is its soundtrack, see MTMD_VIDEO_TEMPLATE_LFM3_OMNI
    bool video_has_soundtrack() const {
        return proj_type_v() == PROJECTOR_TYPE_LFM3VL && proj_type_a() == PROJECTOR_TYPE_LFM3A;
    }

    int64_t n_embd_out() const {
        if (ctx_v) {
            return ctx_v->model.n_mmproj_embd();
        } else if (ctx_a) {
            return ctx_a->model.n_mmproj_embd();
        } else {
            throw std::runtime_error("no mmproj model loaded");
        }
    }

private:
    llama_token lookup_token(const std::string & token_text) {
        if (vocab == nullptr) {
            // TODO @ngxson : this case is currently hit by mtmd_get_memory_usage
            // but we should reconsider this if this case is needed in other places in the future
            return LLAMA_TOKEN_NULL;
        }
        const int n_vocab = llama_vocab_n_tokens(vocab);
        for (int i = 0; i < n_vocab; i++) {
            if (token_to_piece(vocab, i, true) == token_text) {
                return i;
            }
        }
        return LLAMA_TOKEN_NULL;
    }

    std::string token_to_piece(const llama_vocab * vocab, llama_token token, bool special) {
        if (vocab == nullptr) {
            throw std::runtime_error("llama_vocab is not provided");
        }
        std::string piece;
        piece.resize(piece.capacity());  // using string internal cache, 15 bytes + '\n'
        const int n_chars = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
        if (n_chars < 0) {
            piece.resize(-n_chars);
            int check = llama_token_to_piece(vocab, token, &piece[0], piece.size(), 0, special);
            GGML_ASSERT(check == -n_chars);
        } else {
            piece.resize(n_chars);
        }
        return piece;
    }
};

mtmd_context * mtmd_init_from_file(const char * mmproj_fname,
        const struct llama_model * text_model,
        const struct mtmd_context_params ctx_params) {
    try {
        return new mtmd_context(mmproj_fname, text_model, ctx_params);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return nullptr;
    }
}

void mtmd_free(mtmd_context * ctx) {
    delete ctx;
}

std::vector<std::vector<const mtmd_bitmap *>> mtmd_group_mergeable_bitmaps(std::vector<mtmd_internal_part> & parts, int n_merge) {
    std::vector<std::vector<const mtmd_bitmap *>> output;
    for (size_t i = 0; i < parts.size(); i++) {
        if (parts[i].bitmap == nullptr) {
            continue; // text part
        }
        const bool has_next = n_merge > 1 && i + 1 < parts.size() && parts[i + 1].bitmap != nullptr;
        if (has_next && parts[i].bitmap->can_merge_with(*parts[i + 1].bitmap)) {
            LOG_DBG("%s: merging 2 frames at part index %zu and %zu\n", __func__, i, i + 1);
            output.push_back({parts[i].bitmap, parts[i + 1].bitmap});
            parts.erase(parts.begin() + i + 1);
            continue;
        }
        LOG_DBG("%s: no merging for part index %zu\n", __func__, i);
        output.push_back({parts[i].bitmap});
    }
    return output;
}

// MiniCPM-V 4.7: the suffix after each tile. The overview is </image>, or </image><slice> when there are crops
// a crop is </slice><slice>, </slice>\n<slice> at the end of a row, and </slice> on the last crop
static void mtmd_canvas_assign_suffixes(mtmd_image_preproc_out & preproc) {
    const int n_col = preproc.grid_x;
    const int n_row = preproc.grid_y;
    if (preproc.entries.empty()) {
        preproc.overview.suffix_type = MTMD_SUFFIX_MINICPMV_OV;
        return;
    }
    preproc.overview.suffix_type = MTMD_SUFFIX_MINICPMV_OV_SLICE;
    preproc.overview.anyres.grid_x = n_col;
    preproc.overview.anyres.grid_y = n_row;
    for (int y = 0; y < n_row; y++) {
        for (int x = 0; x < n_col; x++) {
            auto & suffix = preproc.entries[y * n_col + x].suffix_type;
            const bool end_of_row = x == n_col - 1;
            const bool end_of_grid = end_of_row && y == n_row - 1;
            if (end_of_grid) {
                suffix = MTMD_SUFFIX_MINICPMV_LAST;
            } else if (end_of_row) {
                suffix = MTMD_SUFFIX_MINICPMV_ROW_END;
            } else {
                suffix = MTMD_SUFFIX_MINICPMV_SLICE;
            }
        }
    }
}

// Overview first, then slices row by row. nx and ny are the token grid of the last entry.
static void mtmd_canvas_fill_tokens(mtmd_image_tokens & image_tokens, mtmd_image_preproc_out && preproc, uint32_t nx, uint32_t ny) {
    mtmd_canvas_assign_suffixes(preproc);
    image_tokens.pos = MTMD_POS_TYPE_CANVAS;
    image_tokens.nx = nx;
    image_tokens.ny = ny;
    auto & entries = image_tokens.batch_f32.entries;
    entries.push_back(std::move(preproc.overview));
    for (auto & slice : preproc.entries) {
        entries.push_back(std::move(slice));
    }
}

struct mtmd_tokenizer {
    const mtmd_context * ctx;

    std::string input_text; // note: can contain null bytes; do not use c_str()
    bool add_special;
    bool parse_special;
    const llama_vocab * vocab;

    using part = mtmd_internal_part;
    std::vector<part> parts;
    // these will be freed when mtmd_tokenizer finishes
    std::vector<mtmd::bitmap> bm_from_lazy; // TODO @ngxson : refactor, free bm_from_lazy progressively
    std::vector<const char *> text_from_lazy;

    // [LFM3_OMNI] the audio pieces of a video are joined back and encoded as one clip, each piece takes its rows
    struct soundtrack {
        std::vector<const mtmd_bitmap *> pieces;
        std::shared_ptr<mtmd_audio_track> track; // built on the first piece
        size_t   n_samples  = 0; // samples of the pieces added so far
        uint32_t n_assigned = 0; // rows of the pieces added so far
    };
    std::vector<soundtrack> soundtracks;
    std::map<const mtmd_bitmap *, size_t> soundtrack_of; // piece -> index in soundtracks

    mtmd_input_chunks cur;
    uint32_t n_images_added = 0; // 0-based index assigned to the next image chunk

    ~mtmd_tokenizer() {
        // note: mtmd::bitmap is already RAII
        for (auto & str : text_from_lazy) {
            free((void *)str);
        }
    }

    mtmd_tokenizer(const mtmd_context * ctx,
            const mtmd_input_text * text,
            const mtmd_bitmap * const * bmps,
            size_t n_bitmaps) : ctx(ctx) {
        add_special   = text->add_special;
        parse_special = text->parse_special;
        vocab         = ctx->vocab;

        input_text.assign(text->text, text->text_len);

        std::vector<const mtmd_bitmap *> bitmaps(bmps, bmps + n_bitmaps);
        auto parts_str = split_text(input_text, ctx->media_marker);
        size_t i_bm = 0;
        for (const auto & part : parts_str) {
            if (part == ctx->media_marker) {
                if (i_bm >= bitmaps.size()) {
                    throw std::runtime_error(mtmd_format("number of media markers in text (%zu) exceeds number of bitmaps (%zu)", i_bm + 1, bitmaps.size()));
                }
                parts.push_back({"", bitmaps[i_bm++]});
            } else {
                parts.push_back({std::move(part), nullptr, parse_special});
            }
        }

        size_t n_markers = 0;
        for (const auto & part : parts) {
            if (part.bitmap != nullptr) {
                n_markers++;
            }
        }
        if (n_markers != bitmaps.size()) {
            throw std::runtime_error(mtmd_format("number of media markers in text (%zu) does not match number of bitmaps (%zu)", n_markers, bitmaps.size()));
        }

        expand_lazy_bitmaps();
    }

    mtmd_tokenizer(const mtmd_context * ctx,
            const mtmd_input_part * const * input_parts,
            size_t n_parts,
            bool add_special) : ctx(ctx) {
        this->add_special = add_special;
        parse_special = true; // only used for text returned by lazy bitmaps
        vocab         = ctx->vocab;

        for (size_t i = 0; i < n_parts; i++) {
            const mtmd_input_part * p = input_parts[i];
            if (p->text != nullptr) {
                parts.push_back({std::string(p->text->text, p->text->text_len), nullptr, p->text->parse_special});
            } else {
                parts.push_back({"", p->bitmap});
            }
        }

        expand_lazy_bitmaps();
    }

    void expand_lazy_bitmaps() {
        std::vector<part> expanded;
        expanded.reserve(parts.size());
        for (auto & p : parts) {
            if (p.bitmap != nullptr && p.bitmap->lazy_callback) {
                LOG_DBG("%s: expanding lazy bitmap\n", __func__);
                const bool is_video = p.bitmap->is_video;
                if (is_video && !ctx->vid_beg.empty()) {
                    expanded.push_back({ctx->vid_beg, nullptr, true});
                }
                soundtrack st;
                for (size_t i = 0;; i++) {
                    char * out_str = nullptr;
                    mtmd_bitmap * out_bm = nullptr;
                    int res = p.bitmap->lazy_callback(i,
                                    p.bitmap->lazy_user_data,
                                    &out_bm,
                                    &out_str);
                    if (out_bm && out_str) {
                        throw std::runtime_error(mtmd_format("lazy callback cannot return both bitmap and text"));
                    }
                    if (res == 0) {
                        // OK, append the returned chunk; lazy part is not yet added
                        if (out_bm) {
                            auto & ptr = bm_from_lazy.emplace_back(out_bm); // remember to free it later
                            expanded.push_back({"", ptr.ptr.get()});
                            if (is_video && out_bm->is_audio && ctx->video_has_soundtrack()) {
                                st.pieces.push_back(out_bm);
                            }
                            LOG_DBG("%s: lazy callback returned bitmap with dimensions %d x %d\n", __func__, out_bm->nx, out_bm->ny);
                        } else if (out_str) {
                            auto & ptr = text_from_lazy.emplace_back(out_str); // remember to free it later
                            expanded.push_back({ptr, nullptr, parse_special || is_video});
                            LOG_DBG("%s: lazy callback returned text: %s\n", __func__, out_str);
                        }
                    } else if (res == -1) {
                        // EOF: lazy part removes itself (not added to expanded)
                        if (is_video && !ctx->vid_end.empty()) {
                            expanded.push_back({ctx->vid_end, nullptr, true});
                        }
                        break;
                    } else if (res == -2) {
                        // error
                        throw std::runtime_error(mtmd_format("lazy callback returned error"));
                    }
                }
                if (!st.pieces.empty()) {
                    for (const auto * piece : st.pieces) {
                        soundtrack_of[piece] = soundtracks.size();
                    }
                    soundtracks.push_back(std::move(st));
                }
            } else {
                expanded.push_back(std::move(p));
            }
        }
        parts = std::move(expanded);
    }

    int32_t tokenize(mtmd_input_chunks * output) {
        cur.entries.clear();

        // [QWEN_VIDEO] handle frame merging for models that support it (i.e. qwen-vl)
        int n_merge_frames = 1;
        if (ctx->ctx_v) {
            n_merge_frames = ctx->ctx_v->model.n_temporal_merge();
            GGML_ASSERT(n_merge_frames <= 2 && "we only support merging maximum 2 images for now; open an issue if this model supports merging more");
        }

        auto merged_bitmaps = mtmd_group_mergeable_bitmaps(parts, n_merge_frames);

        size_t i_bm = 0;
        for (const auto & p : parts) {
            if (p.bitmap != nullptr) {
                if (i_bm >= merged_bitmaps.size()) {
                    LOG_ERR("%s: error: number of bitmaps (%zu) does not match number of markers (%zu)\n",
                            __func__, merged_bitmaps.size(), parts.size() - 1);
                    return 1;
                }
                auto bmps = merged_bitmaps[i_bm++];
                int32_t res = add_media(bmps);
                if (res != 0) {
                    return res;
                }
            } else {
                add_text(p.text, p.parse_special);
            }
        }

        if (vocab != nullptr) {
            // an encoder-decoder model starts the decoder sequence with its decoder start token instead of BOS
            // its media chunks go to the encoder, so the token goes to the first text chunk, after them
            const llama_model * tmodel = ctx->text_model;
            const bool is_enc_dec = tmodel && llama_model_has_encoder(tmodel) && llama_model_has_decoder(tmodel);
            llama_token tok_first = LLAMA_TOKEN_NULL;
            if (is_enc_dec) {
                tok_first = llama_model_decoder_start_token(tmodel);
            } else if (llama_vocab_get_add_bos(vocab)) {
                tok_first = llama_vocab_bos(vocab);
            }
            if (add_special && tok_first != LLAMA_TOKEN_NULL) {
                size_t i_first = 0;
                while (is_enc_dec && i_first < cur.entries.size() && cur.entries[i_first].type != MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    i_first++;
                }
                // if first chunk is text, we add BOS token to first text chunk
                // otherwise, create a new text chunk with BOS token
                if (i_first < cur.entries.size() && cur.entries[i_first].type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
                    // add BOS token to the beginning of first text chunk
                    cur.entries[i_first].tokens_text.insert(cur.entries[i_first].tokens_text.begin(), tok_first);
                } else {
                    // create a new text chunk with BOS token at the beginning
                    mtmd_input_chunk bos_chunk{
                        MTMD_INPUT_CHUNK_TYPE_TEXT,
                        {tok_first},
                        nullptr, // image tokens
                        nullptr, // audio tokens
                    };
                    cur.entries.insert(cur.entries.begin() + i_first, std::move(bos_chunk));
                }
            }

            if (add_special && llama_vocab_get_add_eos(vocab)) {
                // if last chunk is text, we add EOS token to it
                add_text({llama_vocab_eos(vocab)});
            }
        }

        if (i_bm != merged_bitmaps.size()) {
            LOG_ERR("%s: error: number of bitmaps (%zu) does not match number of markers (%zu)\n",
                    __func__, merged_bitmaps.size(), parts.size() - 1);
            return 1;
        }

        *output = std::move(cur);

        return 0;
    }

    void add_text(const std::string & txt, bool parse_special) {
        if (vocab == nullptr) {
            throw std::runtime_error("llama_vocab is not provided");
        }
        LOG_DBG("%s: %s\n", __func__, txt.c_str());
        auto tokens = mtmd_tokenize_text_internal(vocab, txt, /* add_special */ false, parse_special);
        add_text(tokens);
    }

    void add_text(const std::vector<llama_token> & tokens) {
        if (tokens.empty()) {
            return;
        }
        // if last entry is also a text chunk, add tokens to it instead of creating new chunk
        if (!cur.entries.empty() && cur.entries.back().type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            cur.entries.back().tokens_text.insert(
                                            cur.entries.back().tokens_text.end(),
                                            tokens.begin(),
                                            tokens.end());
        } else {
            mtmd_input_chunk chunk{
                MTMD_INPUT_CHUNK_TYPE_TEXT,
                tokens,
                nullptr, // image tokens
                nullptr, // audio tokens
            };
            cur.entries.emplace_back(std::move(chunk));
        }
    }

    int32_t add_media(std::vector<const mtmd_bitmap *> & bitmaps) {
        GGML_ASSERT(!bitmaps.empty());

        // note: only one type of media is supported per call, caller should enforce this
        if (bitmaps[0]->is_voice) {
            GGML_ASSERT(bitmaps.size() == 1);
            return add_voice(*bitmaps[0]);
        }
        const bool is_vision = !bitmaps[0]->is_audio;

        if (is_vision) {
            // handle image

            if (!ctx->ctx_v) {
                LOG_ERR("%s: error: model does not support vision input\n", __func__);
                return 2;
            }

            // MuseGlimmer wraps the whole video with <|vid_start|>...<|vid_end|> and separates groups with
            // <|vid_frame_separator|> (no <|image_start|>/<|image_end|> around individual video frame pairs).
            const bool is_video = bitmaps[0]->is_video_frame();
            const bool is_glimmer = ctx->proj_type_v() == PROJECTOR_TYPE_MUSE_GLIMMER ||
                                    ctx->proj_type_v() == PROJECTOR_TYPE_MUSE_GLIMMER_1_5;
            const bool emit_img_markers = !(is_glimmer && is_video);
            if (emit_img_markers && !ctx->img_beg.empty()) {
                add_text(ctx->img_beg, true); // add image begin token
            }
            if (ctx->has_prompt_img_size) {
                add_text(mtmd_format("image %ux%u<|media_content|>", bitmaps[0]->nx, bitmaps[0]->ny), true);
            }

            // TODO @ngxson : this is quite hacky because preprocessor only support batch with one single element, that need to be fixed in the future (e.g. by changing the preprocessor interface always take single input)

            mtmd_image_preproc_out preproc_out;

            for (const auto * bmp : bitmaps) {
                // sanity check
                GGML_ASSERT(!bmp->is_audio);
                GGML_ASSERT(ctx->image_preproc != nullptr);
                if (bmp->nx <= 0 || bmp->ny <= 0) {
                    LOG_ERR("%s: error: invalid bitmap dimensions: nx = %d, ny = %d\n",
                            __func__, bmp->nx, bmp->ny);
                    return 2;
                }

                // convert mtmd_bitmap to mtmd_image_u8
                mtmd_image_u8 img_u8;
                img_u8.set_size(
                    {(int)bmp->nx, (int)bmp->ny},
                    bmp->is_placeholder());
                img_u8.cpy_buf(bmp->get_ro_buf());

                // preprocess image
                mtmd_image_preproc_out tmp_preproc_out = bmp->is_video_frame()
                    ? ctx->image_preproc->preprocess_video_frame(img_u8)
                    : ctx->image_preproc->preprocess(img_u8);

                // move entries and grid dimensions to the "global" preproc_out
                for (auto & entry : tmp_preproc_out.entries) {
                    preproc_out.entries.emplace_back(std::move(entry));
                }

                // for llava-uhd style, we need to handle grid too
                // we don't care about overwriting these values for now because the case where bitmaps.size() > 1 is only for frame merging (qwen-vl), not supported by llava-uhd
                if ((tmp_preproc_out.grid_x > 0 && tmp_preproc_out.grid_y > 0)
                        || tmp_preproc_out.has_overview()) {
                    GGML_ASSERT(bitmaps.size() == 1);
                    preproc_out.grid_x = tmp_preproc_out.grid_x;
                    preproc_out.grid_y = tmp_preproc_out.grid_y;
                    preproc_out.overview = std::move(tmp_preproc_out.overview);
                }
            }

            LOG_DBG("%s: preproc_out has %zu entries, grid_x = %d, grid_y = %d, has_overview = %d\n",
                    __func__, preproc_out.entries.size(), preproc_out.grid_x, preproc_out.grid_y,
                    preproc_out.has_overview() ? 1 : 0);

            // handle llava-uhd style preprocessing
            // (output either a grid, or overview-only)
            const bool has_tiling_grid = (preproc_out.grid_x > 0 && preproc_out.grid_y > 0)
                || preproc_out.has_overview();

            if (has_tiling_grid && (ctx->proj_type_v() == PROJECTOR_TYPE_MINICPMV4_7 ||
                                    ctx->proj_type_v() == PROJECTOR_TYPE_MINICPMO5_5)) {
                GGML_ASSERT(bitmaps.size() == 1);
                if (ctx->has_prompt_img_id) {
                    add_text("<image_id>" + std::to_string(n_images_added) + "</image_id>", true);
                }
                add_text(ctx->tok_ov_img_start);
                // the separators after <image> are appended by the graph, see add_canvas_chunk()
                add_canvas_chunk(std::move(preproc_out), bitmaps[0]->id);
            } else if (has_tiling_grid) {
                // [QWEN_VIDEO] we do not support "frame merging" for llama-uhd style, so no batching for now
                GGML_ASSERT(bitmaps.size() == 1);

                const int n_col = preproc_out.grid_x;
                const int n_row = preproc_out.grid_y;
                const bool has_overview = preproc_out.has_overview();

                // split batch into chunks of single images
                auto chunks = split_batch_to_chunk(std::move(preproc_out), bitmaps[0]->id);
                GGML_ASSERT(chunks.size() > 0);

                // NOTE: preproc_out is invalidated after this point, do not use it anymore

                // split_batch_to_chunk puts the overview image first, if there is one
                std::optional<mtmd_input_chunk> ov_chunk;
                if (has_overview) {
                    ov_chunk = std::move(chunks.front());
                    chunks.erase(chunks.begin());
                }
                const bool overview_follows_tiles = ov_chunk.has_value() && !ctx->ov_img_first;

                // add overview image (first)
                if (ov_chunk && ctx->ov_img_first) {
                    if (ctx->has_prompt_img_id) {
                        add_text("<image_id>" + std::to_string(n_images_added) + "</image_id>", true);
                    }
                    add_text(ctx->tok_ov_img_start);
                    cur.entries.emplace_back(std::move(*ov_chunk));
                    add_text(ctx->tok_ov_img_end);
                }

                // add slices (or tiles)
                if (!chunks.empty()) {
                    LOG_DBG("%s: adding %d slices (%d rows x %d cols)\n", __func__, (int)chunks.size(), n_row, n_col);
                    GGML_ASSERT((int)chunks.size() == n_row * n_col);
                    add_text(ctx->tok_slices_start);
                    for (int y = 0; y < n_row; y++) {
                        for (int x = 0; x < n_col; x++) {
                            const bool is_last_in_row = (x == n_col - 1);
                            if (!ctx->tok_sli_img_start.empty()) {
                                add_text(ctx->tok_sli_img_start);
                            } else if (!ctx->sli_img_start_tmpl.empty()) {
                                // If using a template to preceed a slice image
                                const size_t sz = std::snprintf(nullptr, 0, ctx->sli_img_start_tmpl.c_str(), y+1, x+1) + 1;
                                std::unique_ptr<char[]> buf(new char[sz]);
                                std::snprintf(buf.get(), sz, ctx->sli_img_start_tmpl.c_str(), y+1, x+1);
                                add_text(std::string(buf.get(), buf.get() + sz - 1), true);
                            }

                            auto & curr_chunk = chunks[y * n_col + x];
                            auto & curr_batch = curr_chunk.tokens_image->batch_f32;
                            if (curr_batch.entries.size() != 1) {
                                throw std::runtime_error(mtmd_format("%s: expect 1 image in batch_f32", __func__));
                            }

                            LOG_DBG("%s: adding slice image at row %d col %d\n", __func__, y, x);
                            cur.entries.emplace_back(std::move(curr_chunk));

                            add_text(ctx->tok_sli_img_end);
                            if (!is_last_in_row) {
                                add_text(ctx->tok_sli_img_mid);
                            }
                        }
                        if (y != n_row - 1 || (ctx->tok_row_end_trail && !overview_follows_tiles)) {
                            add_text(ctx->tok_row_end);
                        }
                    }
                    add_text(ctx->tok_slices_end);
                }

                // add overview image (last)
                if (ov_chunk && !ctx->ov_img_first) {
                    add_text(ctx->tok_ov_img_start);
                    cur.entries.emplace_back(std::move(*ov_chunk));
                    add_text(ctx->tok_ov_img_end);
                }
            } else {

                if (preproc_out.entries.size() == 0) {
                    LOG_ERR("%s: no image tokens produced by preprocessor (ref: https://github.com/ggml-org/llama.cpp/pull/24769)\n", __func__);
                    return 2;
                }

                if (ctx->proj_type_v() == PROJECTOR_TYPE_DEEPSEEK4V) {
                    // the text model perceives input in blocks of N tokens (N = COMPRESS_PAD_TO = 4, same as the CSA compress ratio)
                    // image need to be aligned to block size, while adding IMAGE_PAD embeddings to the beginning
                    // TODO @ngxson : maybe refactor this in the future
                    constexpr int32_t align = 4;
                    size_t n_past = 0;
                    for (const auto & e : cur.entries) {
                        n_past += mtmd_input_chunk_get_n_tokens(&e);
                    }
                    preproc_out.entries[0].lead_pad = align - 1 - (int32_t)(n_past % align);
                }

                size_t n_tokens = 0;
                for (auto & e : preproc_out.entries) {
                    n_tokens += ctx->ctx_v->model.n_output_tokens(&e, is_video);
                    if (ctx->ctx_v->model.n_temporal_merge() == 2) {
                        // [QWEN_VIDEO] pair input is merged to the same embd, so only count as one image
                        break;
                    }
                }

                mtmd_image_tokens_ptr image_tokens(new mtmd_image_tokens);

                // [QWEN_VIDEO] improve this in the future
                image_tokens->n_temporal_merge = ctx->ctx_v->model.n_temporal_merge();

                const uint32_t nx = ctx->ctx_v->model.n_output_tokens_x(&preproc_out.entries[0], is_video);
                const uint32_t ny = ctx->ctx_v->model.n_output_tokens_y(&preproc_out.entries[0], is_video);
                if (mtmd_decode_use_mrope(ctx) || (size_t) nx * ny == (size_t) ctx->ctx_v->model.n_output_tokens(&preproc_out.entries[0], is_video)) {
                    image_tokens->nx = nx;
                    image_tokens->ny = ny;
                } else {
                    image_tokens->nx = n_tokens;
                    image_tokens->ny = 1;
                }
                image_tokens->pos = ctx->pos_type;
                // U1 uses M-RoPE, but unlike Qwen its image H/W coordinates are
                // zero-based and the whole image occupies one temporal position.
                if (ctx->proj_type_v() == PROJECTOR_TYPE_SENSENOVA_U1) {
                    image_tokens->pos = MTMD_POS_TYPE_SENSENOVA_U1;
                }
                // HunyuanVL wraps the image grid with BOI/EOI and adds one newline per row,
                // and uses XD-RoPE (dim-3 = image index). Override the position type so that
                // n_tokens() and mtmd_image_tokens_get_decoder_pos pick the HunyuanVL layout.
                else if (ctx->proj_type_v() == PROJECTOR_TYPE_HUNYUANVL) {
                    image_tokens->pos       = MTMD_POS_TYPE_HUNYUANVL;
                    image_tokens->image_idx = n_images_added;
                    GGML_ASSERT(n_tokens == (size_t)image_tokens->n_tokens());
                }

                mtmd_image_f32_batch batch_f32;
                batch_f32.is_audio = false;
                batch_f32.is_video = is_video;
                batch_f32.entries = std::move(preproc_out.entries);
                // do NOT use preproc_out from this point on, it's moved

                image_tokens->batch_f32 = std::move(batch_f32);
                image_tokens->id = bitmaps[0]->id; // optional
                if (bitmaps.size() == 1) {
                    image_tokens->cache_id = bitmaps[0]->id;
                } else {
                    bool all_have_id = true;
                    for (const auto * bmp : bitmaps) {
                        if (bmp->id.empty()) {
                            all_have_id = false;
                            break;
                        }
                    }
                    if (all_have_id) {
                        std::string cid;
                        for (size_t i = 0; i < bitmaps.size(); ++i) {
                            if (i > 0) {
                                cid += "+";
                            }
                            cid += std::to_string(bitmaps[i]->id.size()) + ":" + bitmaps[i]->id;
                        }
                        image_tokens->cache_id = std::move(cid);
                    }
                }

                LOG_DBG("image_tokens->nx = %d\n", image_tokens->nx);
                LOG_DBG("image_tokens->ny = %d\n", image_tokens->ny);
                LOG_DBG("batch_f32 size = %d\n", (int)image_tokens->batch_f32.entries.size());

                mtmd_input_chunk chunk{
                    MTMD_INPUT_CHUNK_TYPE_IMAGE,
                    {}, // text tokens
                    std::move(image_tokens),
                    nullptr, // audio tokens
                };
                cur.entries.emplace_back(std::move(chunk));
            }

            if (emit_img_markers && !ctx->img_end.empty()) {
                add_text(ctx->img_end, true); // add image end token
            }

            // advance image-chunk counter so the next image gets the next XD-RoPE dim-3 slot
            n_images_added++;

        } else {
            // handle audio

            GGML_ASSERT(bitmaps.size() == 1); // no batching support for now
            auto & bitmap = bitmaps[0];

            if (!ctx->ctx_a) {
                LOG_ERR("%s: error: model does not support audio input\n", __func__);
                return 2;
            }

            if (auto it = soundtrack_of.find(bitmap); it != soundtrack_of.end()) {
                return add_soundtrack_piece(soundtracks[it->second], *bitmap);
            }

            if (bitmap->nx == 0) {
                LOG_ERR("%s: error: empty audio data\n", __func__);
                return 2;
            }

            if (!ctx->aud_beg.empty()) {
                add_text(ctx->aud_beg, true); // add audio begin token
            }

            // sanity check
            GGML_ASSERT(ctx->audio_preproc != nullptr);

            // qwen3tts: a clip with a transcript also gives the reference codes, see mtmd_qwen3tts_ref_encode()
            mtmd_image_f32 ref_wav;
            bool with_ref_codes = ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_QWEN3TTS_SPKENC &&
                                  ctx->ctx_gen_a && ctx->ctx_gen_a->model.has_ref_encoder() &&
                                  !bitmap->transcript.empty();

            // preprocess audio
            auto source = std::make_shared<mtmd_audio_preproc_out>();
            {
                std::vector<float> dummy;
                const float * samples = nullptr;
                size_t n_samples = 0;
                if (bitmap->is_placeholder()) {
                    // TODO @ngxson : skip underlay processing if bitmap is placeholder
                    GGML_ASSERT(bitmap->ny == 1);

                    dummy.resize(bitmap->nx);
                    samples = dummy.data();
                    n_samples = dummy.size();
                } else {
                    const auto & buf = bitmap->get_ro_buf();
                    if (buf.size() <= sizeof(float)) {
                        LOG_ERR("%s: error: audio data is too short\n", __func__);
                        return 2;
                    }
                    GGML_ASSERT(buf.size() % sizeof(float) == 0);

                    samples = (const float *)buf.data();
                    n_samples = buf.size() / sizeof(float);
                }
                if (!ctx->audio_preproc) {
                    LOG_ERR("%s: this model takes audio input only via mtmd_audio_stream\n", __func__);
                    return 2;
                }
                if (with_ref_codes) {
                    // a cut clip no longer matches its transcript, so a long clip gives no codes at all
                    const size_t sample_rate = (size_t) ctx->ctx_gen_a->model.hparams.audio_sample_rate;
                    const size_t max_samples = (size_t) mtmd_hparams::qwen3tts_max_ref_seconds * sample_rate;
                    if (n_samples > max_samples) {
                        LOG_WRN("%s: speaker reference is %.1f s, longer than %d s, the reference codes are skipped\n", __func__,
                                (double) n_samples / sample_rate, mtmd_hparams::qwen3tts_max_ref_seconds);
                        with_ref_codes = false;
                    } else {
                        ref_wav.set_size({(int) n_samples, 1}, false, true);
                        ref_wav.cpy_buf(std::vector<float>(samples, samples + n_samples));
                    }
                }
                *source = ctx->audio_preproc->preprocess(samples, n_samples);
                if (source->entries.empty()) {
                    LOG_ERR("Unable to preprocess audio\n");
                    return 2;
                }
            }

            // one chunk for the five entries of a chatterbox clip, one token per talker conditioning row
            if (ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_CHATTERBOX_SPKENC) {
                GGML_ASSERT(source->entries.size() == 5);
                // mtl: spkr, perceiver query rows, emotion; turbo: spkr, t3 speech tokens
                const size_t n_query  = ctx->ctx_a->model.cbx_read_tensor("a.cenc.perceiver.pre_attention_query", nullptr, 0) / ctx->n_embd_out();
                const size_t n_tokens = cbx_is_mtl(ctx->ctx_a->model) ? 2 + n_query : 1 + (size_t) source->entries[2].nx() / 4;

                mtmd_image_f32_batch batch_f32;
                batch_f32.is_audio = true;
                batch_f32.entries  = std::move(source->entries);

                mtmd_audio_tokens_ptr audio_tokens(new mtmd_audio_tokens);
                audio_tokens->n_tokens  = (uint32_t) n_tokens;
                audio_tokens->batch_f32 = std::move(batch_f32);
                audio_tokens->id        = bitmap->id;

                mtmd_input_chunk chunk{
                    MTMD_INPUT_CHUNK_TYPE_AUDIO,
                    {}, // text tokens
                    nullptr, // image tokens
                    std::move(audio_tokens),
                };
                cur.entries.emplace_back(std::move(chunk));
            } else
            // consider each mel_spec as a separate audio chunk
            // TODO: maybe support batching, but this may come with memory cost
            for (size_t i = 0; i < source->entries.size(); i++) {
                mtmd_image_f32 mel_f32 = source->entries[i];

                size_t n_tokens = ctx->ctx_a->model.n_output_tokens(&mel_f32);
                if (ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_FISH_RT_A) {
                    n_tokens = mtmd_graph_fish_rt_a::n_tokens(n_tokens);
                }

                mtmd_image_f32_batch batch_f32;
                batch_f32.is_audio = true;
                batch_f32.entries.push_back(std::move(mel_f32));

                // the reference waveform is a second entry, its frames follow the speaker row
                if (with_ref_codes && i == 0) {
                    const auto & gen_hparams = ctx->ctx_gen_a->model.hparams;
                    int64_t samples_per_frame = gen_hparams.mimi_downsample;
                    for (int32_t ratio : gen_hparams.seanet_ratios) {
                        samples_per_frame *= ratio;
                    }
                    n_tokens += (ref_wav.nx() + samples_per_frame - 1) / samples_per_frame;
                    batch_f32.entries.push_back(std::move(ref_wav));
                }

                mtmd_audio_tokens_ptr audio_tokens(new mtmd_audio_tokens);
                audio_tokens->n_tokens = n_tokens;
                audio_tokens->batch_f32 = std::move(batch_f32);
                audio_tokens->id = bitmap->id; // optional
                if (source->needs_compute()) {
                    audio_tokens->source = source;
                    audio_tokens->source_idx = (uint32_t) i;
                }

                LOG_DBG("audio_tokens->n_tokens = %d\n", audio_tokens->n_tokens);

                mtmd_input_chunk chunk{
                    MTMD_INPUT_CHUNK_TYPE_AUDIO,
                    {}, // text tokens
                    nullptr, // image tokens
                    std::move(audio_tokens),
                };
                cur.entries.emplace_back(std::move(chunk));
            }

            if (!ctx->aud_end.empty()) {
                add_text(ctx->aud_end, true); // add audio end token
            }
        }

        return 0;
    }

    int32_t add_voice(const mtmd_bitmap & bitmap) {
        if (bitmap.ny == 0) {
            LOG_ERR("%s: error: voice \"%s\" holds no embeddings\n", __func__, bitmap.id.c_str());
            return 2;
        }
        auto track = std::make_shared<mtmd_audio_track>();
        track->n_tokens = bitmap.ny;
        const auto & buf = bitmap.get_ro_buf();
        track->embd.assign((const float *) buf.data(), (const float *) (buf.data() + buf.size()));
        track->gen_ref = bitmap.gen_ref;

        mtmd_audio_tokens_ptr audio_tokens(new mtmd_audio_tokens);
        audio_tokens->n_tokens = bitmap.ny;
        audio_tokens->id       = bitmap.id;
        audio_tokens->track    = std::move(track);

        cur.entries.emplace_back(mtmd_input_chunk{
            MTMD_INPUT_CHUNK_TYPE_AUDIO,
            {}, // text tokens
            nullptr, // image tokens
            std::move(audio_tokens),
        });
        return 0;
    }

    // a piece of a soundtrack goes in without the audio markers, it lies inside the span of its video
    int32_t add_soundtrack_piece(soundtrack & st, const mtmd_bitmap & bitmap) {
        if (!st.track) {
            std::vector<float> samples;
            for (const auto * piece : st.pieces) {
                if (piece->is_placeholder()) {
                    samples.resize(samples.size() + piece->nx, 0.0f);
                } else {
                    const float * data = (const float *) piece->get_ro_buf().data();
                    samples.insert(samples.end(), data, data + piece->nx);
                }
            }
            if (!ctx->audio_preproc) {
                LOG_ERR("%s: unable to preprocess the soundtrack\n", __func__);
                return 2;
            }
            auto source = std::make_shared<mtmd_audio_preproc_out>(ctx->audio_preproc->preprocess(samples.data(), samples.size()));
            if (source->entries.size() != 1) {
                LOG_ERR("%s: unable to preprocess the soundtrack\n", __func__);
                return 2;
            }
            mtmd_image_f32 mel_f32 = source->entries[0];
            st.track = std::make_shared<mtmd_audio_track>();
            st.track->n_tokens = ctx->ctx_a->model.n_output_tokens(&mel_f32);
            if (source->needs_compute()) {
                st.track->source = source;
            }
            st.track->batch_f32.is_audio = true;
            st.track->batch_f32.entries.push_back(std::move(mel_f32));
        }

        // rows of [begin, end): round(sample / samples per row), the last piece takes the rest of the track
        const double samples_per_row = 8.0 * ctx->ctx_a->model.hparams.audio_hop_len; // one row per 8 mel frames
        const uint32_t n_tokens = st.track->n_tokens;
        st.n_samples += bitmap.nx;
        const uint32_t begin = st.n_assigned;
        const uint32_t end   = &bitmap == st.pieces.back() ? n_tokens
                             : std::clamp((uint32_t) std::nearbyint(st.n_samples / samples_per_row), begin, n_tokens);
        st.n_assigned = end;
        if (end == begin) {
            return 0;
        }

        mtmd_audio_tokens_ptr audio_tokens(new mtmd_audio_tokens);
        audio_tokens->n_tokens  = end - begin;
        audio_tokens->track     = st.track;
        audio_tokens->row_begin = begin;
        audio_tokens->id        = bitmap.id;
        cur.entries.emplace_back(mtmd_input_chunk{
            MTMD_INPUT_CHUNK_TYPE_AUDIO,
            {}, // text tokens
            nullptr, // image tokens
            std::move(audio_tokens),
        });
        return 0;
    }

    // MiniCPM-V 4.7: the overview and all slices go in one chunk, the graph appends the separators after each tile:
    //   [ov] </image><slice> [S00] </slice><slice> [S01] </slice>\n<slice> [S10] </slice><slice> [S11] </slice>
    void add_canvas_chunk(mtmd_image_preproc_out && preproc_out, const std::string & id) {
        GGML_ASSERT(preproc_out.has_overview());
        GGML_ASSERT((int) preproc_out.entries.size() == preproc_out.grid_x * preproc_out.grid_y);
        // token grid of the last entry, the grids of the other entries are scaled from it
        const mtmd_image_f32 * ref = preproc_out.entries.empty() ? &preproc_out.overview : &preproc_out.entries.back();
        const uint32_t nx = ctx->ctx_v->model.n_output_tokens_x(ref);
        const uint32_t ny = ctx->ctx_v->model.n_output_tokens_y(ref);

        mtmd_image_tokens_ptr image_tokens(new mtmd_image_tokens);
        image_tokens->id = id;
        image_tokens->cache_id = id;
        mtmd_canvas_fill_tokens(*image_tokens, std::move(preproc_out), nx, ny);

        size_t n_tokens = 0;
        for (const auto & entry : image_tokens->batch_f32.entries) {
            n_tokens += ctx->ctx_v->model.n_output_tokens(&entry);
        }
        GGML_ASSERT(n_tokens == image_tokens->n_tokens());

        mtmd_input_chunk chunk{
            MTMD_INPUT_CHUNK_TYPE_IMAGE,
            {}, // text tokens
            std::move(image_tokens),
            nullptr, // audio tokens
        };
        cur.entries.emplace_back(std::move(chunk));
    }

    std::vector<mtmd_input_chunk> split_batch_to_chunk(mtmd_image_preproc_out && preproc_out, const std::string & id) {
        std::vector<mtmd_input_chunk> chunks;
        const int n_col = preproc_out.grid_x;
        const int n_row = preproc_out.grid_y;
        size_t tile_idx = 0;

        auto process_chunk = [&](mtmd_image_f32 && img) {
            mtmd_image_tokens_ptr image_tokens(new mtmd_image_tokens);
            image_tokens->nx = ctx->ctx_v->model.n_output_tokens(&img);
            image_tokens->ny = 1;
            image_tokens->batch_f32.entries.push_back(std::move(img));
            image_tokens->id = id;
            if (!id.empty()) {
                image_tokens->cache_id = id + "#tile:" + std::to_string(tile_idx) + ":" + std::to_string(n_col) + "x" + std::to_string(n_row);
            }
            tile_idx++;

            GGML_ASSERT(image_tokens->nx > 0);

            mtmd_input_chunk chunk{
                MTMD_INPUT_CHUNK_TYPE_IMAGE,
                {}, // text tokens
                std::move(image_tokens),
                nullptr, // audio tokens
            };
            chunks.emplace_back(std::move(chunk));
        };

        // overview image first (optional for some models, e.g. Granite Docling V2)
        auto & overview = preproc_out.overview;
        if (overview.nx() > 0 && overview.ny() > 0) {
            process_chunk(std::move(preproc_out.overview));
        }

        // then, process slices
        for (auto & entry : preproc_out.entries) {
            if (entry.nx() == 0 || entry.ny() == 0) {
                throw std::runtime_error(mtmd_format("%s: invalid image slice for llava-uhd style preprocessing\n", __func__));
            }
            process_chunk(std::move(entry));
        }

        return chunks;
    }

    // for example: "a <__media__> b <__media__> c" --> "a", "<__media__>", "b", "<__media__>", "c"
    static std::vector<std::string> split_text(const std::string & input, const std::string & delimiter) {
        std::vector<std::string> result;
        if (input.empty()) {
            return result;
        }
        size_t start = 0;
        size_t pos = 0;
        while ((pos = input.find(delimiter, start)) != std::string::npos) {
            if (pos > start) {
                result.push_back(input.substr(start, pos - start));
            }
            result.push_back(delimiter);
            start = pos + delimiter.length();
        }
        if (start < input.length()) {
            result.push_back(input.substr(start));
        }
        return result;
    }

    // copied from common_tokenize
    static std::vector<llama_token> mtmd_tokenize_text_internal(
        const struct llama_vocab * vocab,
               const std::string & text,
                            bool   add_special,
                            bool   parse_special) {
        if (vocab == nullptr) {
            throw std::runtime_error("llama_vocab is not provided");
        }
        // upper limit for the number of tokens
        int n_tokens = text.length() + 2 * add_special;
        std::vector<llama_token> result(n_tokens);
        n_tokens = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
        if (n_tokens == std::numeric_limits<int32_t>::min()) {
            throw std::runtime_error("Tokenization failed: input text too large, tokenization result exceeds int32_t limit");
        }
        if (n_tokens < 0) {
            result.resize(-n_tokens);
            int check = llama_tokenize(vocab, text.data(), text.length(), result.data(), result.size(), add_special, parse_special);
            GGML_ASSERT(check == -n_tokens);
        } else {
            result.resize(n_tokens);
        }
        return result;
    }
};

int32_t mtmd_tokenize(const mtmd_context * ctx,
            mtmd_input_chunks * output,
            const mtmd_input_text * text,
            const mtmd_bitmap * const * bitmaps,
            size_t n_bitmaps) {
    try {
        mtmd_tokenizer tokenizer(ctx, text, bitmaps, n_bitmaps);
        return tokenizer.tokenize(output);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 2;
    }
}

int32_t mtmd_tokenize_from_parts(const mtmd_context * ctx,
            mtmd_input_chunks * output,
            const mtmd_input_part * const * parts,
            size_t n_parts,
            bool add_special) {
    for (size_t i = 0; i < n_parts; i++) {
        if ((parts[i]->text == nullptr) == (parts[i]->bitmap == nullptr)) {
            LOG_ERR("%s: part %zu must have either text or bitmap set, not both\n", __func__, i);
            return 1;
        }
        if (parts[i]->text != nullptr && parts[i]->text->text == nullptr) {
            LOG_ERR("%s: part %zu has null text pointer\n", __func__, i);
            return 1;
        }
    }
    try {
        mtmd_tokenizer tokenizer(ctx, parts, n_parts, add_special);
        return tokenizer.tokenize(output);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 2;
    }
}

static int32_t mtmd_encode_impl(mtmd_context * ctx, const mtmd_image_tokens * image_tokens, mtmd_output & output) {
    auto & out_embd = output.host;
    mtmd_subcontext * sctx = ctx->ctx_v.get();
    if (!sctx) {
        LOG_ERR("%s: this API does not support non-vision input, please use mtmd_encode_chunk instead\n", __func__);
        return 1;
    }

    int n_embd_out = ctx->n_embd_out();
    auto n_tokens_out = image_tokens->n_tokens();
    output.n_elements = (size_t) n_embd_out * n_tokens_out;

    if (image_tokens->is_placeholder()) {
        LOG_ERR("%s: image tokens batch is placeholder\n", __func__);
        return 1;
    }

    if (image_tokens->pos == MTMD_POS_TYPE_CANVAS) {
        // the tiles differ in size, encode them one by one
        out_embd.resize(output.n_elements);
        size_t offset = 0;
        for (const auto & entry : image_tokens->batch_f32.entries) {
            mtmd_image_f32_batch one;
            one.entries.push_back(entry);
            std::vector<float> embd((size_t) n_embd_out * sctx->model.n_output_tokens(&entry));
            if (!sctx->encode_batch(ctx->n_threads, &one, embd)) {
                return 1;
            }
            GGML_ASSERT(offset + embd.size() <= out_embd.size());
            std::copy(embd.begin(), embd.end(), out_embd.begin() + offset);
            offset += embd.size();
        }
        GGML_ASSERT(offset == out_embd.size());
        return 0;
    }

    bool ok = sctx->encode_batch(ctx->n_threads,
        &image_tokens->batch_f32,
        out_embd, &output);

    return ok ? 0 : 1;
}

static int32_t cbx_ref_encode(mtmd_context * ctx, const mtmd_audio_tokens * audio_tokens, std::vector<float> & out_embd);
static int32_t voxcpm2_ref_encode(mtmd_context * ctx, const mtmd_audio_tokens * audio_tokens, std::vector<float> & out_embd);

// copy of batch_f32, the mel is computed from source when there is one
static bool mtmd_audio_batch_prepare(mtmd_context * ctx, const mtmd_image_f32_batch & batch_f32, mtmd_audio_preproc_out * source, uint32_t idx, mtmd_image_f32_batch & batch) {
    batch = batch_f32.clone();
    if (source) {
        if (!ctx->audio_preproc->compute(*source)) {
            LOG_ERR("%s: unable to compute the mel\n", __func__);
            return false;
        }
        GGML_ASSERT(idx < source->entries.size());
        batch.entries[0] = source->entries[idx];
    }
    return true;
}

static bool mtmd_audio_batch_encode(mtmd_context * ctx, const mtmd_image_f32_batch & batch_f32, mtmd_audio_preproc_out * source, uint32_t idx, std::vector<float> & out_embd, mtmd_output * output = nullptr) {
    mtmd_image_f32_batch batch;
    return mtmd_audio_batch_prepare(ctx, batch_f32, source, idx, batch) && ctx->ctx_a->encode_batch(ctx->n_threads, &batch, out_embd, output);
}

static bool mtmd_audio_stream_marker_rows(const mtmd_context * ctx, const std::string & text, std::vector<float> & rows);

// fish_rt_a: <|audio_end|><|audio_start|> between two blocks of rows
static int32_t mtmd_fish_rt_encode(mtmd_context * ctx, const mtmd_audio_tokens * audio_tokens, std::vector<float> & out_embd) {
    using g = mtmd_graph_fish_rt_a;

    if (!ctx->text_model) {
        LOG_ERR("%s: this model needs the text model to embed the audio markers\n", __func__);
        return 1;
    }

    GGML_ASSERT(audio_tokens->batch_f32.entries.size() == 1);
    const size_t n_embd = ctx->ctx_a->model.n_mmproj_embd();
    const int64_t n_rows = ctx->ctx_a->model.n_output_tokens(&audio_tokens->batch_f32.entries[0]);
    GGML_ASSERT(g::n_tokens(n_rows) == (int64_t) audio_tokens->n_tokens);

    std::vector<float> rows((size_t) n_rows * n_embd);
    if (!mtmd_audio_batch_encode(ctx, audio_tokens->batch_f32, audio_tokens->source.get(), audio_tokens->source_idx, rows)) {
        return 1;
    }

    std::vector<float> sep;
    if (!mtmd_audio_stream_marker_rows(ctx, ctx->aud_end + ctx->aud_beg, sep) || sep.size() != 2 * n_embd) {
        LOG_ERR("%s: cannot get the embeddings of the audio markers\n", __func__);
        return 1;
    }

    out_embd.clear();
    out_embd.reserve((size_t) audio_tokens->n_tokens * n_embd);
    for (int64_t r = 0; r < n_rows; r += g::block_rows) {
        if (r > 0) {
            out_embd.insert(out_embd.end(), sep.begin(), sep.end());
        }
        const int64_t n = std::min(g::block_rows, n_rows - r);
        out_embd.insert(out_embd.end(), rows.begin() + r * n_embd, rows.begin() + (r + n) * n_embd);
    }
    return 0;
}

// fish_s2_spkenc: one backbone row per reference frame, the codes go to ctx->gen_ref, see mtmd_gen_state_set_ref()
static int32_t mtmd_fish_s2_ref_encode(mtmd_context * ctx, const mtmd_audio_tokens * audio_tokens, std::vector<float> & out_embd) {
    mtmd_image_f32_batch batch;
    if (!mtmd_audio_batch_prepare(ctx, audio_tokens->batch_f32, audio_tokens->source.get(), audio_tokens->source_idx, batch)) {
        return 1;
    }
    std::vector<int32_t> codes;
    out_embd.resize((size_t) audio_tokens->n_tokens * ctx->n_embd_out());

    mtmd_subctx_encode_params params;
    params.imgs      = &batch;
    params.n_threads = ctx->n_threads;
    params.out_embd  = &out_embd;
    params.out_codes = &codes;
    if (!ctx->ctx_a->encode(&params)) {
        return 1;
    }
    const size_t n_cb = ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_REVERB_SPKENC ? (size_t) mtmd_graph_reverb_gen::n_codebooks
                                                                                       : (size_t) ctx->ctx_a->model.gen_code_embd_w->ne[2];
    if (codes.size() != (size_t) audio_tokens->n_tokens * n_cb) {
        LOG_ERR("%s: %zu reference codes for %u frames\n", __func__, codes.size(), audio_tokens->n_tokens);
        return 1;
    }
    ctx->gen_ref.tokens = std::move(codes);
    return 0;
}

// qwen3tts: the speaker row, then one talker input row per reference frame
// the reference codes go to ctx->gen_ref, so GEN_WAV continues from them, see mtmd_gen_state_set_ref()
static int32_t mtmd_qwen3tts_ref_encode(mtmd_context * ctx, const mtmd_audio_tokens * audio_tokens, std::vector<float> & out_embd) {
    const size_t n_embd  = ctx->n_embd_out();
    const auto & entries = audio_tokens->batch_f32.entries;
    GGML_ASSERT(entries.size() == 2);

    mtmd_image_f32_batch mel;
    mel.is_audio = true;
    mel.entries.push_back(entries[0]);

    std::vector<float> speaker(n_embd);
    if (!mtmd_audio_batch_encode(ctx, mel, audio_tokens->source.get(), audio_tokens->source_idx, speaker)) {
        return 1;
    }

    mtmd_image_f32_batch wav;
    wav.is_audio = true;
    wav.entries.push_back(entries[1]);

    std::vector<int32_t> codes;
    std::vector<float>   rows;

    mtmd_subctx_encode_params params;
    params.imgs          = &wav;
    params.n_threads     = ctx->n_threads;
    params.gen_process   = MTMD_SUBCTX_GEN_PROCESS_TOKENIZE;
    params.out_codes     = &codes;
    params.out_code_embd = &rows;

    if (!ctx->ctx_gen_a->encode(&params)) {
        LOG_ERR("%s: encode failed (reference codes)\n", __func__);
        return 1;
    }
    if (rows.size() != (size_t) (audio_tokens->n_tokens - 1) * n_embd) {
        LOG_ERR("%s: %zu reference rows, expected %u\n", __func__, rows.size() / n_embd, audio_tokens->n_tokens - 1);
        return 1;
    }

    out_embd = std::move(speaker);
    out_embd.insert(out_embd.end(), rows.begin(), rows.end());
    ctx->gen_ref.tokens = std::move(codes);
    return 0;
}

static int32_t mtmd_encode_chunk_impl(mtmd_context * ctx, const mtmd_input_chunk * chunk, mtmd_output & output) {
    auto & out_embd = output.host;
    ctx->gen_ref = {}; // see mtmd_gen_state_set_ref()
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        LOG_WRN("mtmd_encode_chunk has no effect for text chunks\n");
        return 0;
    }
    output.release_buffer();
    out_embd.clear();
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        if (!ctx->ctx_v) {
            LOG_ERR("%s: model does not support vision input\n", __func__);
            return 1;
        }
        if (chunk->tokens_image == nullptr) {
            LOG_ERR("%s: image tokens are null\n", __func__);
            return 1;
        }
        if (chunk->tokens_image->is_placeholder()) {
            LOG_ERR("%s: image tokens batch is placeholder\n", __func__);
            return 1;
        }
        return mtmd_encode_impl(ctx, chunk->tokens_image.get(), output);
    } else if (chunk->type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        if (chunk->tokens_audio == nullptr) {
            LOG_ERR("%s: audio tokens are null\n", __func__);
            return 1;
        }
        if (chunk->tokens_audio->is_placeholder()) {
            LOG_ERR("%s: audio tokens batch is placeholder\n", __func__);
            return 1;
        }
        const auto & track = chunk->tokens_audio->track;
        // a filled track (e.g. a voice) needs no audio encoder
        if (!ctx->ctx_a && (!track || track->embd.empty())) {
            LOG_ERR("%s: model does not support audio input\n", __func__);
            return 1;
        }
        if (track) {
            if (track->embd.empty()) {
                // no padding here: this path requires n_embd_out() to equal the audio width
                // (soundtrack tracks are LFM3-only today, models without deepstack vision)
                track->embd.resize((size_t) track->n_tokens * ctx->n_embd_out());
                if (!mtmd_audio_batch_encode(ctx, track->batch_f32, track->source.get(), 0, track->embd)) {
                    track->embd.clear();
                    return 1;
                }
            }
            const size_t n_mmproj_embd = track->embd.size() / track->n_tokens;
            const size_t off = (size_t) chunk->tokens_audio->row_begin * n_mmproj_embd;
            out_embd.assign(track->embd.begin() + off,
                            track->embd.begin() + off + (size_t) chunk->tokens_audio->n_tokens * n_mmproj_embd);
            if (track->gen_ref) {
                ctx->gen_ref = *track->gen_ref;
            }
            return 0;
        }
        if (ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_CHATTERBOX_SPKENC) {
            return cbx_ref_encode(ctx, chunk->tokens_audio.get(), out_embd);
        }
        if (ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_VOXCPM2_SPKENC) {
            return voxcpm2_ref_encode(ctx, chunk->tokens_audio.get(), out_embd);
        }
        if (ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_FISH_S2_SPKENC || ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_REVERB_SPKENC) {
            return mtmd_fish_s2_ref_encode(ctx, chunk->tokens_audio.get(), out_embd);
        }
        if (ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_QWEN3TTS_SPKENC && chunk->tokens_audio->batch_f32.entries.size() == 2) {
            return mtmd_qwen3tts_ref_encode(ctx, chunk->tokens_audio.get(), out_embd);
        }
        if (ctx->ctx_a->model.proj_type == PROJECTOR_TYPE_FISH_RT_A) {
            return mtmd_fish_rt_encode(ctx, chunk->tokens_audio.get(), out_embd);
        }
        // the audio graph writes rows of the audio width; pad to the vision width if wider
        const size_t n_tokens = chunk->tokens_audio->n_tokens;
        const size_t n_embd_a = ctx->ctx_a->model.n_mmproj_embd();
        const size_t n_embd_out = ctx->n_embd_out();
        output.n_elements = n_tokens * n_embd_a;
        if (n_embd_out != n_embd_a) {
            out_embd.resize(output.n_elements);
        }
        bool ok = mtmd_audio_batch_encode(ctx, chunk->tokens_audio->batch_f32, chunk->tokens_audio->source.get(), chunk->tokens_audio->source_idx, out_embd, n_embd_out == n_embd_a ? &output : nullptr);
        if (ok && n_embd_out != n_embd_a) {
            mtmd_audio_embd_pad_rows(out_embd, n_tokens, n_embd_a, n_embd_out);
        }
        return ok ? 0 : 1;
    }

    LOG_ERR("%s: unknown chunk type %d\n", __func__, (int)chunk->type);
    return 1;
}

int32_t mtmd_encode_chunk(mtmd_context * ctx, const mtmd_input_chunk * chunk) {
    // this is the non-batching version
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    try {
        return mtmd_encode_chunk_impl(ctx, chunk, ctx->output);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 1;
    }
}

int32_t mtmd_encode(mtmd_context * ctx, const mtmd_image_tokens * image_tokens) {
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    try {
        ctx->output.release_buffer();
        return mtmd_encode_impl(ctx, image_tokens, ctx->output);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 1;
    }
}

float * mtmd_get_output_embd(mtmd_context * ctx) {
    float * data = ctx->output.data();
    ctx->output.release_buffer();
    return data;
}

int32_t mtmd_batch_transfer_output(mtmd_batch * batch, const mtmd_input_chunk * chunk, llama_batch_ext * dst,
                                   llama_seq_id seq_id, llama_pos pos, int32_t offset, int32_t n_tokens) {
    const int32_t start = batch->output_offset(chunk);
    if (start < 0 || !dst || offset < 0 || n_tokens <= 0 ||
            (int64_t) start + offset + n_tokens > INT32_MAX || (int64_t) pos + offset + n_tokens - 1 > INT32_MAX ||
            (size_t) offset + n_tokens > mtmd_input_chunk_get_n_tokens(chunk)) {
        return -1;
    }

    auto & output = batch->output;
    ggml_context_ptr meta;
    auto * src = output.tensor;
    if (!src) {
        const size_t width = batch->ctx->n_embd_out();
        if (output.host.size() != width*batch->n_tokens()) {
            return -1;
        }
        meta.reset(ggml_init({ ggml_tensor_overhead(), nullptr, true }));
        src = ggml_new_tensor_2d(meta.get(), GGML_TYPE_F32, width, batch->n_tokens());
        src->data = output.host.data();
    }
    const int32_t first = llama_batch_ext_add_embd_tensor(dst, seq_id, src, start + offset, n_tokens);
    if (first < 0) {
        return first;
    }
    const bool mrope = mtmd_decode_use_mrope(batch->ctx);
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t row = offset + i;
        const llama_pos p = pos + row;
        llama_pos positions[4] = { p, p, p, p };
        if (mrope && chunk->tokens_image) {
            const auto v = mtmd_image_tokens_get_decoder_pos(chunk->tokens_image.get(), pos, row);
            positions[0] = v.t;
            positions[1] = v.y;
            positions[2] = v.x;
            positions[3] = v.z;
        }
        llama_batch_ext_set_pos(dst, first + i, positions);
    }
    return first;
}

//
// audio generation
//

mtmd_gen_audio_info mtmd_gen_audio_get_info(const mtmd_context * ctx) {
    mtmd_gen_audio_info info{};
    info.model_variant = "";
    info.n_channels    = 1;
    if (!ctx->ctx_gen_a) {
        info.type = MTMD_GEN_AUDIO_TYPE_NONE;
        return info;
    }
    info.model_variant = ctx->ctx_gen_a->model.hparams.gen_model_variant.c_str();
    info.n_voices      = (int32_t) ctx->ctx_gen_a->model.gen_voices.size();
    switch (ctx->ctx_gen_a->model.proj_type) {
        case PROJECTOR_TYPE_QWEN3TTS_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_QWEN3TTS;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_POCKETTTS_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_POCKETTTS;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_MOSHI_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_MOSHI;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_SOPRANO:
            info.type = MTMD_GEN_AUDIO_TYPE_SOPRANO;
            info.sample_rate = 32000;
            break;
        case PROJECTOR_TYPE_LFM3A_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_LFM3A;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_CHATTERBOX:
            info.type = MTMD_GEN_AUDIO_TYPE_CHATTERBOX;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_DRAMA3_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_DRAMA3;
            info.sample_rate = 44100;
            break;
        case PROJECTOR_TYPE_ZONOS3_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_ZONOS3;
            info.sample_rate = 44100;
            break;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_YUE2_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_YUE2;
            info.sample_rate = 48000;
            info.n_channels  = mtmd_graph_yue2_gen::n_channels;
            break;
        case PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_MINIMAX_MUSIC3;
            info.sample_rate = 44100;
            info.n_channels  = mtmd_graph_music3_gen::n_channels;
            break;
        case PROJECTOR_TYPE_FISH_S2_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_FISH_S2;
            info.sample_rate = 44100;
            break;
        case PROJECTOR_TYPE_REVERB_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_REVERB;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_VOXCPM2_GEN:
            info.type = MTMD_GEN_AUDIO_TYPE_VOXCPM2;
            info.sample_rate = 48000;
            break;
        case PROJECTOR_TYPE_KOKORO:
            info.type = MTMD_GEN_AUDIO_TYPE_KOKORO;
            info.sample_rate = 24000;
            break;
        case PROJECTOR_TYPE_TINY_VOCA:
            info.type = MTMD_GEN_AUDIO_TYPE_TINY_VOCA;
            info.sample_rate = 24000;
            break;
        default:
            info.type = MTMD_GEN_AUDIO_TYPE_NONE;
            break;
    }
    return info;
}

size_t mtmd_gen_audio_read_tensor(mtmd_context * ctx, const char * name, float * out, size_t n_max) {
    if (!ctx->ctx_gen_a) {
        return 0;
    }
    return ctx->ctx_gen_a->model.cbx_read_tensor(name, out, n_max);
}

// raw 192-dim CAMPPlus x-vector of the fbank entry
static bool cbx_ref_xvec(mtmd_context * ctx, const mtmd_image_f32 & fbank, std::vector<float> & xvec) {
    mtmd_image_f32 mel_img;
    mel_img.set_size(fbank.get_size(), false, true);
    mel_img.cpy_buf(fbank.get_ro_buf());
    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(mel_img));
    xvec.resize(192);
    if (!ctx->ctx_a->encode_batch(ctx->n_threads, &batch, xvec)) {
        LOG_ERR("%s: speaker encoder failed\n", __func__);
        return false;
    }
    return true;
}

// s3 speech tokens of a log-mel entry, rows optionally receives their speech embedding rows
static int32_t cbx_ref_tokenize(mtmd_context * ctx, const mtmd_image_f32 & mel,
                            std::vector<int32_t> & codes, std::vector<float> * rows) {
    mtmd_image_f32 mel_img;
    mel_img.set_size(mel.get_size(), false, true);
    mel_img.cpy_buf(mel.get_ro_buf());

    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(mel_img));

    std::vector<int32_t> out_codes;
    std::vector<float>   out_embd;

    mtmd_subctx_encode_params params;
    params.imgs        = &batch;
    params.n_threads   = ctx->n_threads;
    params.gen_process = MTMD_SUBCTX_GEN_PROCESS_TOKENIZE;
    params.out_codes     = &out_codes;
    params.out_code_embd = rows ? &out_embd : nullptr;

    if (!ctx->ctx_gen_a->encode(&params)) {
        LOG_ERR("%s: encode failed (tokenize)\n", __func__);
        return 1;
    }

    codes = std::move(out_codes);
    if (rows) {
        *rows = std::move(out_embd);
    }
    return 0;
}

// talker conditioning rows: the speaker row, then on mtl the perceiver block and the emotion row
static int32_t cbx_ref_cond(mtmd_context * ctx, const mtmd_image_f32 & ve_mel,
                        const std::vector<float> & pse, std::vector<float> & out_rows) {
    mtmd_subcontext * sctx = ctx->ctx_a.get();
    // n_expect 0 accepts any non-empty size
    auto read_t = [&](const char * name, std::vector<float> & v, size_t n_expect) -> bool {
        const size_t n = sctx->model.cbx_read_tensor(name, nullptr, 0);
        if (n == 0 || (n_expect > 0 && n != n_expect)) {
            return false;
        }
        v.resize(n);
        return sctx->model.cbx_read_tensor(name, v.data(), n) == n;
    };

    // voice encoder (embeds_from_wavs): 3-layer lstm per 160-frame partial, the normalized partial embeddings are averaged
    const std::vector<float> & mel = ve_mel.get_ro_buf();
    const int n_mel     = 40;
    const int n_partial = 160;
    const int n_h       = 256;
    const int step      = (int) lround((16000.0 / 1.3) / n_partial); // reference rate 1.3
    if (ve_mel.nx() < n_partial || mel.size() < (size_t) ve_mel.nx() * n_mel) {
        LOG_ERR("%s: voice encoder mel too short\n", __func__);
        return 1;
    }
    const int n_wins = (ve_mel.nx() - n_partial) / step + 1;

    std::vector<float> w_ih[3], w_hh[3], b_ih[3], b_hh[3];
    std::vector<float> w_proj, b_proj;
    for (int l = 0; l < 3; l++) {
        const std::string s = std::to_string(l);
        const size_t n_in = l == 0 ? n_mel : n_h;
        if (!read_t(("a.ve.lstm.weight_ih_l" + s).c_str(), w_ih[l], 4 * n_h * n_in) ||
            !read_t(("a.ve.lstm.weight_hh_l" + s).c_str(), w_hh[l], 4 * n_h * n_h) ||
            !read_t(("a.ve.lstm.bias_ih_l" + s).c_str(), b_ih[l], 4 * n_h) ||
            !read_t(("a.ve.lstm.bias_hh_l" + s).c_str(), b_hh[l], 4 * n_h)) {
            LOG_ERR("%s: model has no voice encoder\n", __func__);
            return 1;
        }
    }
    if (!read_t("a.ve.proj.weight", w_proj, n_h * n_h) || !read_t("a.ve.proj.bias", b_proj, n_h)) {
        LOG_ERR("%s: model has no voice encoder projection\n", __func__);
        return 1;
    }

    std::vector<float> ve(n_h, 0.0f);
    std::vector<float> h((size_t) 3 * n_h), c((size_t) 3 * n_h), x(n_h), g((size_t) 4 * n_h);
    for (int p = 0; p < n_wins; p++) {
        std::fill(h.begin(), h.end(), 0.0f);
        std::fill(c.begin(), c.end(), 0.0f);
        for (int t = 0; t < n_partial; t++) {
            const float * in = mel.data() + (size_t) (p * step + t) * n_mel;
            int n_in = n_mel;
            for (int l = 0; l < 3; l++) {
                float * hl = h.data() + (size_t) l * n_h;
                float * cl = c.data() + (size_t) l * n_h;
                for (int j = 0; j < 4 * n_h; j++) {
                    double acc = b_ih[l][(size_t) j] + b_hh[l][(size_t) j];
                    const float * wi = w_ih[l].data() + (size_t) j * n_in;
                    for (int i = 0; i < n_in; i++) {
                        acc += (double) wi[i] * in[i];
                    }
                    const float * wh = w_hh[l].data() + (size_t) j * n_h;
                    for (int i = 0; i < n_h; i++) {
                        acc += (double) wh[i] * hl[i];
                    }
                    g[(size_t) j] = (float) acc;
                }
                // torch gate order: input, forget, cell, output
                for (int i = 0; i < n_h; i++) {
                    const float gi = 1.0f / (1.0f + expf(-g[(size_t) i]));
                    const float gf = 1.0f / (1.0f + expf(-g[(size_t) i + n_h]));
                    const float gc = tanhf(g[(size_t) i + 2 * n_h]);
                    const float go = 1.0f / (1.0f + expf(-g[(size_t) i + 3 * n_h]));
                    cl[i] = gf * cl[i] + gi * gc;
                    x[(size_t) i] = go * tanhf(cl[i]);
                }
                memcpy(hl, x.data(), (size_t) n_h * sizeof(float));
                in   = hl;
                n_in = n_h;
            }
        }
        // projected, relu'd, normalized partial embedding
        std::vector<float> e(n_h);
        double norm = 0.0;
        for (int o = 0; o < n_h; o++) {
            double acc = b_proj[(size_t) o];
            const float * w = w_proj.data() + (size_t) o * n_h;
            const float * hl = h.data() + (size_t) 2 * n_h;
            for (int i = 0; i < n_h; i++) {
                acc += (double) w[i] * hl[i];
            }
            e[(size_t) o] = (float) std::max(acc, 0.0);
            norm += (double) e[(size_t) o] * e[(size_t) o];
        }
        norm = sqrt(norm);
        for (int o = 0; o < n_h; o++) {
            ve[(size_t) o] += (float) (e[(size_t) o] / norm);
        }
    }
    double norm = 0.0;
    for (float v : ve) {
        norm += (double) v * v;
    }
    norm = sqrt(norm);
    for (float & v : ve) {
        v = (float) (v / norm);
    }

    // speaker projection row
    const int n_e = (int) ctx->n_embd_out();
    std::vector<float> w_spkr, b_spkr;
    if (!read_t("a.cenc.spkr_enc.weight", w_spkr, (size_t) n_e * n_h) || !read_t("a.cenc.spkr_enc.bias", b_spkr, n_e)) {
        LOG_ERR("%s: model has no speaker conditioning projection\n", __func__);
        return 1;
    }
    std::vector<float> rows((size_t) n_e);
    for (int o = 0; o < n_e; o++) {
        double acc = b_spkr[(size_t) o];
        const float * w = w_spkr.data() + (size_t) o * n_h;
        for (int i = 0; i < n_h; i++) {
            acc += (double) w[i] * ve[(size_t) i];
        }
        rows[(size_t) o] = (float) acc;
    }

    // the perceiver runs its shared attention block as cross then self attention
    std::vector<float> query;
    if (read_t("a.cenc.perceiver.pre_attention_query", query, 0)) {
        const int    n_head = 4;
        const size_t n_ee   = (size_t) n_e * n_e;
        if (pse.empty() || pse.size() % n_e != 0 || query.size() % n_e != 0 || n_e % n_head != 0) {
            LOG_ERR("%s: reference speech embeddings required for the perceiver\n", __func__);
            return 1;
        }
        std::vector<float> ln_w, ln_b, wq, bq, wk, bk, wv, bv, wo, bo, emo;
        if (!read_t("a.cenc.perceiver.attn.norm.weight", ln_w, n_e) || !read_t("a.cenc.perceiver.attn.norm.bias", ln_b, n_e) ||
            !read_t("a.cenc.perceiver.attn.to_q.weight", wq, n_ee) || !read_t("a.cenc.perceiver.attn.to_q.bias", bq, n_e) ||
            !read_t("a.cenc.perceiver.attn.to_k.weight", wk, n_ee) || !read_t("a.cenc.perceiver.attn.to_k.bias", bk, n_e) ||
            !read_t("a.cenc.perceiver.attn.to_v.weight", wv, n_ee) || !read_t("a.cenc.perceiver.attn.to_v.bias", bv, n_e) ||
            !read_t("a.cenc.perceiver.attn.proj_out.weight", wo, n_ee) || !read_t("a.cenc.perceiver.attn.proj_out.bias", bo, n_e) ||
            !read_t("a.cenc.emotion_adv_fc.weight", emo, n_e)) {
            LOG_ERR("%s: model has an incomplete perceiver\n", __func__);
            return 1;
        }
        const int d_head = n_e / n_head;

        auto layer_norm = [&](const float * in, float * out) {
            double mean = 0.0, var = 0.0;
            for (int i = 0; i < n_e; i++) {
                mean += in[i];
            }
            mean /= n_e;
            for (int i = 0; i < n_e; i++) {
                var += (in[i] - mean) * (in[i] - mean);
            }
            const double sd = sqrt(var / n_e + 1e-5);
            for (int i = 0; i < n_e; i++) {
                out[i] = (float) ((in[i] - mean) / sd * ln_w[(size_t) i] + ln_b[(size_t) i]);
            }
        };
        auto linear = [&](const std::vector<float> & w, const std::vector<float> & b,
                          const std::vector<float> & in, int n_rows, std::vector<float> & out) {
            out.resize((size_t) n_rows * n_e);
            for (int r = 0; r < n_rows; r++) {
                for (int o = 0; o < n_e; o++) {
                    double acc = b[(size_t) o];
                    const float * wr = w.data() + (size_t) o * n_e;
                    const float * ir = in.data() + (size_t) r * n_e;
                    for (int i = 0; i < n_e; i++) {
                        acc += (double) wr[i] * ir[i];
                    }
                    out[(size_t) r * n_e + o] = (float) acc;
                }
            }
        };
        auto attn_block = [&](const std::vector<float> & x1, int n1,
                              const std::vector<float> & x2, int n2, std::vector<float> & out) {
            std::vector<float> nx1((size_t) n1 * n_e), nx2((size_t) n2 * n_e);
            for (int r = 0; r < n1; r++) {
                layer_norm(x1.data() + (size_t) r * n_e, nx1.data() + (size_t) r * n_e);
            }
            for (int r = 0; r < n2; r++) {
                layer_norm(x2.data() + (size_t) r * n_e, nx2.data() + (size_t) r * n_e);
            }
            std::vector<float> q, k, v;
            linear(wq, bq, nx1, n1, q);
            linear(wk, bk, nx2, n2, k);
            linear(wv, bv, nx2, n2, v);

            std::vector<float> ctxt((size_t) n1 * n_e);
            std::vector<double> sc((size_t) n2);
            for (int hd = 0; hd < n_head; hd++) {
                const int off = hd * d_head;
                for (int t = 0; t < n1; t++) {
                    double mx = -1e30;
                    for (int s = 0; s < n2; s++) {
                        double acc = 0.0;
                        for (int i = 0; i < d_head; i++) {
                            acc += (double) q[(size_t) t * n_e + off + i] * k[(size_t) s * n_e + off + i];
                        }
                        sc[(size_t) s] = acc / sqrt((double) d_head);
                        mx = std::max(mx, sc[(size_t) s]);
                    }
                    double sum = 0.0;
                    for (int s = 0; s < n2; s++) {
                        sc[(size_t) s] = exp(sc[(size_t) s] - mx);
                        sum += sc[(size_t) s];
                    }
                    for (int i = 0; i < d_head; i++) {
                        double acc = 0.0;
                        for (int s = 0; s < n2; s++) {
                            acc += sc[(size_t) s] * v[(size_t) s * n_e + off + i];
                        }
                        ctxt[(size_t) t * n_e + off + i] = (float) (acc / sum);
                    }
                }
            }
            linear(wo, bo, ctxt, n1, out);
            for (size_t i = 0; i < out.size(); i++) {
                out[i] += x1[i];
            }
        };

        const int n_q = (int) (query.size() / n_e);
        std::vector<float> pre, p32;
        attn_block(query, n_q, pse, (int) (pse.size() / (size_t) n_e), pre);
        attn_block(pre, n_q, pre, n_q, p32);

        rows.insert(rows.end(), p32.begin(), p32.end());
        const float exaggeration = 0.5f; // reference default
        for (int i = 0; i < n_e; i++) {
            rows.push_back(emo[(size_t) i] * exaggeration);
        }
    }

    out_rows = std::move(rows);
    return 0;
}

// talker conditioning rows go to out_embd, the flow decoder reference to ctx->gen_ref
static int32_t cbx_ref_encode(mtmd_context * ctx, const mtmd_audio_tokens * audio_tokens, std::vector<float> & out_embd) {
    if (!ctx->ctx_gen_a) {
        LOG_ERR("%s: reference encoding needs the audio generation context\n", __func__);
        return 1;
    }
    const auto & entries = audio_tokens->batch_f32.entries;
    GGML_ASSERT(entries.size() == 5);

    std::vector<float> xvec;
    if (!cbx_ref_xvec(ctx, entries[0], xvec)) {
        return 1;
    }

    std::vector<int32_t> flow_codes, t3_codes;
    std::vector<float> t3_rows;
    if (cbx_ref_tokenize(ctx, entries[1], flow_codes, nullptr) != 0 ||
        cbx_ref_tokenize(ctx, entries[2], t3_codes, &t3_rows) != 0) {
        return 1;
    }

    const size_t n_feat = (size_t) entries[3].nx() * 80;
    if ((size_t) entries[3].nx() != 2 * flow_codes.size()) {
        LOG_ERR("%s: reference mel length %d does not match %zu codes\n",
                __func__, entries[3].nx(), flow_codes.size());
        return 1;
    }

    // [spkr, perceiver block] on mtl, [spkr, reference speech rows] on turbo
    const bool mtl = cbx_is_mtl(ctx->ctx_a->model);
    std::vector<float> pse;
    if (mtl) {
        pse = std::move(t3_rows);
    }
    std::vector<float> rows;
    if (cbx_ref_cond(ctx, entries[4], pse, rows) != 0) {
        return 1;
    }
    if (!mtl) {
        rows.insert(rows.end(), t3_rows.begin(), t3_rows.end());
    }
    if (rows.size() != (size_t) audio_tokens->n_tokens * (size_t) ctx->n_embd_out()) {
        LOG_ERR("%s: unexpected number of conditioning rows\n", __func__);
        return 1;
    }

    ctx->gen_ref.tokens = std::move(flow_codes);
    ctx->gen_ref.feat.assign(entries[3].get_ro_buf().begin(), entries[3].get_ro_buf().begin() + n_feat);
    ctx->gen_ref.spk = std::move(xvec);

    out_embd = std::move(rows);
    return 0;
}

// the AudioVAE encoder of the audio model gives the latent patches, LocEnc of the gen model turns them into backbone rows
static int32_t voxcpm2_ref_encode(mtmd_context * ctx, const mtmd_audio_tokens * audio_tokens, std::vector<float> & out_embd) {
    using g = mtmd_graph_voxcpm2_gen;
    if (!ctx->ctx_gen_a) {
        LOG_ERR("%s: reference encoding needs the audio generation context\n", __func__);
        return 1;
    }
    std::vector<float> latents((size_t) audio_tokens->n_tokens * g::n_latent * g::n_patch);
    if (!mtmd_audio_batch_encode(ctx, audio_tokens->batch_f32, audio_tokens->source.get(), audio_tokens->source_idx, latents)) {
        return 1;
    }

    // the batch entry is unused, present to satisfy the encode interface
    mtmd_image_f32 dummy;
    dummy.set_size({1, 1}, false, true);
    dummy.cpy_buf(std::vector<float>(1, 0.0f));
    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(dummy));

    // LocEnc reads each patch alone, so the patches go in pieces of n_rows_max
    const size_t n_frame = g::n_latent * g::n_patch;
    out_embd.clear();
    for (size_t i = 0; i < latents.size(); i += n_frame * g::n_rows_max) {
        const size_t n = std::min(n_frame * g::n_rows_max, latents.size() - i);
        const std::vector<float> piece(latents.begin() + i, latents.begin() + i + n);
        std::vector<float> piece_out;
        mtmd_subctx_encode_params params;
        params.imgs        = &batch;
        params.n_threads   = ctx->n_threads;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_LATENT_IN;
        params.feats       = &piece;
        params.out_feats   = &piece_out;
        if (!ctx->ctx_gen_a->encode(&params)) {
            LOG_ERR("%s: encode failed (LocEnc)\n", __func__);
            return 1;
        }
        out_embd.insert(out_embd.end(), piece_out.begin(), piece_out.end());
    }
    return 0;
}

int32_t mtmd_gen_audio_g2p(const mtmd_context * ctx, const char * word, char * buf, size_t buf_size) {
    if (!ctx || !ctx->ctx_gen_a || !word || !buf || buf_size == 0) {
        return 0;
    }
    std::string out;
    if (ctx->ctx_gen_a->model.proj_type == PROJECTOR_TYPE_TINY_VOCA) {
        out = mtmd_graph_tiny_voca::g2p(ctx->ctx_gen_a->model.tiny_voca, word);
    }
    if (out.size() + 1 > buf_size) {
        return -1;
    }
    memcpy(buf, out.c_str(), out.size() + 1);
    return (int32_t) out.size();
}

const char * mtmd_gen_audio_voice_name(const mtmd_context * ctx, int32_t idx) {
    if (!ctx->ctx_gen_a || idx < 0) {
        return nullptr;
    }
    const auto & model = ctx->ctx_gen_a->model;
    const auto & voices = model.gen_voices;
    if (idx >= (int32_t) voices.size()) {
        return nullptr;
    }
    // the default voice goes first, the others keep their order
    const auto def = voices.find(model.hparams.gen_default_voice);
    if (def != voices.end() && idx == 0) {
        return def->first.c_str();
    }
    int32_t i = def != voices.end() ? 1 : 0;
    for (auto it = voices.begin(); it != voices.end(); ++it) {
        if (it != def && i++ == idx) {
            return it->first.c_str();
        }
    }
    return nullptr;
}

mtmd_bitmap * mtmd_gen_audio_get_voice(const mtmd_context * ctx, const char * name) {
    if (!ctx->ctx_gen_a || !name) {
        return nullptr;
    }
    // the name is matched case-insensitively, as the lfm3a "tts" chat template lowers it
    const auto & voices = ctx->ctx_gen_a->model.gen_voices;
    const auto it = std::find_if(voices.begin(), voices.end(), [name](const auto & voice) {
        return std::equal(voice.first.begin(), voice.first.end(), name, name + strlen(name),
                          [](unsigned char a, unsigned char b) { return std::tolower(a) == std::tolower(b); });
    });
    if (it == voices.end()) {
        return nullptr;
    }
    return mtmd_bitmap::init_voice(it->first, it->second, ctx->ctx_gen_a->model.n_mmproj_embd());
}

mtmd_gen_inp mtmd_gen_inp_default(const mtmd_context * ctx) {
    mtmd_gen_inp inp{};
    inp.type  = MTMD_GEN_PROCESS_TYPE_GEN_CODE;
    inp.speed = 1.0f;
    if (!ctx->ctx_gen_a) {
        return inp;
    }

    switch (ctx->ctx_gen_a->model.proj_type) {
        case PROJECTOR_TYPE_QWEN3TTS_GEN:
            // https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base/blob/main/generation_config.json
            inp.top_k = 50;
            inp.top_p = 1.0f;
            inp.temp  = 0.9f; // TODO: handle this on graph
            break;
        case PROJECTOR_TYPE_POCKETTTS_GEN:
            // https://github.com/kyutai-labs/pocket-tts/blob/main/pocket_tts/default_parameters.py
            inp.top_k = 50;
            inp.top_p = 1.0f;
            inp.temp  = 0.3f;
            break;
        case PROJECTOR_TYPE_SOPRANO:
        case PROJECTOR_TYPE_KOKORO:
        case PROJECTOR_TYPE_TINY_VOCA:
            inp.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
            break;
        case PROJECTOR_TYPE_MOSHI_GEN:
            // lm_gen_config of the checkpoint (audio codes), the text token is sampled by the caller
            inp.top_k = 250;
            inp.top_p = 1.0f;
            inp.temp  = 0.8f;
            break;
        case PROJECTOR_TYPE_VOXCPM2_GEN:
            // UnifiedCFM.forward(): unit gaussian noise, see VoxCPM2Model._inference() for the steps and the guidance
            inp.temp      = 1.0f;
            inp.n_steps   = mtmd_graph_voxcpm2_gen::n_steps_default;
            inp.cfg_scale = mtmd_graph_voxcpm2_gen::cfg_default;
            break;
        case PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN:
            // top-k 50 is fixed in the graph, like the reference
            inp.top_k = 50;
            inp.top_p = 1.0f;
            inp.temp  = 1.0f;
            break;
        case PROJECTOR_TYPE_DRAMA3_GEN:
            // codebook heads, same as the reference (sglang-omni fishaudio_drama3)
            inp.top_k = 30;
            inp.top_p = 0.9f;
            inp.temp  = 1.0f;
            break;
        case PROJECTOR_TYPE_ZONOS3_GEN:
            // sampled in the helper, defaults of registries/generation.json
            inp.top_k          = 80;
            inp.top_p          = 0.69f;
            inp.temp           = 0.75f;
            inp.penalty_repeat = 2.4f;
            inp.penalty_last_n = 96;
            break;
        case PROJECTOR_TYPE_LFM3A_GEN:
            {
                // MaskGIT sampling runs in the helper, with the settings of the checkpoint
                const auto * hparams = &ctx->ctx_gen_a->model.hparams;
                inp.top_k          = hparams->gen_top_k;
                inp.top_p          = 1.0f;
                inp.temp           = hparams->gen_temp;
                inp.penalty_repeat = hparams->gen_penalty_repeat;
                inp.penalty_last_n = hparams->gen_penalty_last_n;
            } break;
        default:
            break;
    }
    return inp;
}

struct mtmd_gen_state {
    mtmd_subcontext * sctx = nullptr;
    mtmd_subctx_gen_state * gen_state = nullptr;

    std::vector<int32_t> out_codes; // this frame's 16 sampled codes (GEN_CODE)
    std::vector<float>   out_feats; // this frame's continuous features, if any (GEN_CODE)
    std::vector<float>   out_embd;  // next-step hidden state fed back to backbone (GEN_CODE)
    std::vector<float>   out_audio; // decoded PCM samples for the current frame (GEN_WAV)

    // voice reference for GEN_WAV, from a speaker clip or a predefined voice (chatterbox)
    // qwen3tts: the reference codes, decoded with the first GEN_WAV call so the speech continues from them
    mtmd_gen_ref ref;
    bool ref_decoded = false;

    // lfm3a: the codec graph yields STFT frames, the ISTFT runs on the host
    std::unique_ptr<mtmd_audio_streaming_istft> istft;

    // zonos3: the iSTFT head runs on the host
    std::unique_ptr<mtmd_audio_zonos3_synth> zonos3_synth;

    // voxcpm2: residual LM context of the sequence (its KV keeps the previous rows), and the patch of the last frame
    llama_context_ptr  voxcpm2_res;
    llama_pos          voxcpm2_n_past = 0;
    std::vector<float> voxcpm2_cond;
    // minimax_music3: tail of the previous window, the next one starts from it, see mtmd_gen_wav_music3()
    std::vector<float> flow_prev_latent;
    std::vector<float> flow_prev_cond;

    ~mtmd_gen_state() {
        delete gen_state;
    }
};

mtmd_gen_state_params mtmd_gen_state_params_default(void) {
    mtmd_gen_state_params params{};
    params.seed = UINT32_MAX;
    return params;
}

mtmd_gen_state * mtmd_gen_state_init(mtmd_context * ctx, mtmd_gen_state_params params) {
    if (!ctx->ctx_gen_a) {
        LOG_ERR("%s: model does not support audio generation\n", __func__);
        return nullptr;
    }
    auto st = std::make_unique<mtmd_gen_state>();
    st->sctx   = ctx->ctx_gen_a.get();
    st->gen_state = ctx->ctx_gen_a->gen_state_init(params.seed);
    if (!st->gen_state) {
        return nullptr;
    }
    if (ctx->ctx_gen_a->model.proj_type == PROJECTOR_TYPE_LFM3A_GEN) {
        const auto * hparams = &ctx->ctx_gen_a->model.hparams;
        st->istft = std::make_unique<mtmd_audio_streaming_istft>(hparams->audio_n_fft, hparams->audio_hop_len);
    }
    if (ctx->ctx_gen_a->model.proj_type == PROJECTOR_TYPE_VOXCPM2_GEN) {
        using g = mtmd_graph_voxcpm2_gen;
        llama_context_params cparams = llama_context_default_params();
        cparams.n_ctx           = g::n_ctx_res;
        cparams.n_seq_max       = 1;
        cparams.n_threads       = ctx->n_threads;
        cparams.n_threads_batch = ctx->n_threads;
        cparams.embeddings      = true;
        cparams.pooling_type    = LLAMA_POOLING_TYPE_NONE;
        cparams.flash_attn_type = ctx->voxcpm2_flash_attn;
        cparams.no_perf         = true;
        if (ctx->voxcpm2_res) {
            st->voxcpm2_res.reset(llama_init_from_model(ctx->voxcpm2_res.get(), cparams));
        }
        if (!st->voxcpm2_res) {
            LOG_ERR("%s: cannot create the residual LM context\n", __func__);
            return nullptr;
        }
        st->voxcpm2_cond.assign(g::n_latent * g::n_patch, 0.0f);
    }
    return st.release();
}

void mtmd_gen_state_free(mtmd_gen_state * state) {
    delete state;
}

void mtmd_gen_state_reset(mtmd_gen_state * state) {
    state->gen_state->reset();
    state->ref_decoded = false;
    if (state->istft) {
        const auto * hparams = &state->sctx->model.hparams;
        state->istft = std::make_unique<mtmd_audio_streaming_istft>(hparams->audio_n_fft, hparams->audio_hop_len);
    }
    state->zonos3_synth.reset();
    if (state->voxcpm2_res) {
        llama_memory_clear(llama_get_memory(state->voxcpm2_res.get()), true);
        state->voxcpm2_n_past = 0;
        std::fill(state->voxcpm2_cond.begin(), state->voxcpm2_cond.end(), 0.0f);
    }
    state->flow_prev_latent.clear();
    state->flow_prev_cond.clear();
}

// zonos3 GEN_WAV: n_codes == 0 flushes and resets the state
static int32_t mtmd_gen_wav_zonos3(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    mtmd_subcontext * sctx = ctx->ctx_gen_a.get();
    const auto & z = sctx->model.zonos3;
    using g = mtmd_graph_zonos3_gen;

    if (!state->zonos3_synth) {
        state->zonos3_synth = std::make_unique<mtmd_audio_zonos3_synth>(z.mixer, z.resample, g::n_fft[0], g::n_fft[1], g::hop, g::rs_orig, g::rs_new);
    }
    auto & audio = state->out_audio;
    audio.clear();

    if (!inp->codes || inp->n_codes == 0) {
        state->zonos3_synth->flush(audio);
        mtmd_gen_state_reset(state);
    } else {
        if (inp->n_codes % g::n_codebooks != 0) {
            LOG_ERR("%s: expected whole frames of %d codes\n", __func__, g::n_codebooks);
            return 1;
        }
        std::vector<int32_t> in_codes(inp->codes, inp->codes + inp->n_codes);
        std::vector<float>   spec;

        // no hidden-state input, the batch entry is an unused placeholder
        mtmd_image_f32 dummy;
        dummy.set_size({1, 1}, false, true);
        dummy.cpy_buf(std::vector<float>(1, 0.0f));

        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(dummy));

        mtmd_subctx_encode_params params;
        params.imgs        = &batch;
        params.n_threads   = ctx->n_threads;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        params.codes       = &in_codes;
        params.out_feats   = &spec;
        params.gen_state   = state->gen_state;
        if (!sctx->encode(&params)) {
            LOG_ERR("%s: encode failed (codec)\n", __func__);
            return 1;
        }
        const int64_t n_rows = (g::n_fft[0] + 2) + (g::n_fft[1] + 2);
        GGML_ASSERT(spec.size() % (size_t) n_rows == 0);
        state->zonos3_synth->push(spec.data(), (int64_t) (spec.size() / n_rows), audio);
    }

    out->audio     = audio.data();
    out->n_samples = audio.size();
    return 0;
}

// lfm3a GEN_WAV: ISTFT of the codec output, n_codes == 0 flushes and resets the state
static int32_t mtmd_gen_wav_lfm3a(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    mtmd_subcontext * sctx = ctx->ctx_gen_a.get();
    const auto & hparams = sctx->model.hparams;

    const int n_bins = hparams.audio_n_fft / 2 + 1;
    const int n_trim = (hparams.audio_n_fft - hparams.audio_hop_len) / 2;

    auto & audio = state->out_audio;
    audio.clear();

    if (!inp->codes || inp->n_codes == 0) {
        // the tail beyond the last frame is padding, like the centered ISTFT of the reference
        audio = state->istft->flush();
        audio.resize(audio.size() - std::min(audio.size(), (size_t) n_trim));
        mtmd_gen_state_reset(state);
    } else {
        std::vector<int32_t> in_codes(inp->codes, inp->codes + inp->n_codes);
        std::vector<float>   feats;

        // no hidden-state input, the batch entry is an unused placeholder
        mtmd_image_f32 dummy;
        dummy.set_size({1, 1}, false, true);
        dummy.cpy_buf(std::vector<float>(1, 0.0f));

        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(dummy));

        mtmd_subctx_encode_params params;
        params.imgs        = &batch;
        params.n_threads   = ctx->n_threads;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        params.codes       = &in_codes;
        params.out_feats   = &feats;
        params.gen_state   = state->gen_state;
        if (!sctx->encode(&params)) {
            LOG_ERR("%s: encode failed (codec)\n", __func__);
            return 1;
        }

        // [2 * n_bins, n_stft_frames]: log magnitude, then phase
        GGML_ASSERT(feats.size() % (2 * (size_t) n_bins) == 0);
        const size_t n_frames = feats.size() / (2 * (size_t) n_bins);
        std::vector<float> spec(2 * (size_t) n_bins);
        for (size_t f = 0; f < n_frames; f++) {
            const float * fr = feats.data() + f * 2 * n_bins;
            for (int j = 0; j < n_bins; j++) {
                const float mag = std::exp(fr[j]);
                spec[2 * j + 0] = mag * std::cos(fr[n_bins + j]);
                spec[2 * j + 1] = mag * std::sin(fr[n_bins + j]);
            }
            const std::vector<float> pcm = state->istft->process_frame(spec.data());
            audio.insert(audio.end(), pcm.begin(), pcm.end());
        }
    }

    out->audio     = audio.data();
    out->n_samples = audio.size();
    return 0;
}

// one pass of an mtmd graph, rows in -> rows out (PCM for GEN_WAV), used by yue2 and tiny-voca
static bool gen_encode_rows(mtmd_context * ctx, mtmd_gen_state * state, mtmd_subctx_gen_process proc, const std::vector<float> & in, std::vector<float> & out) {
    mtmd_image_f32 dummy;
    dummy.set_size({1, 1}, false, true);
    dummy.cpy_buf(std::vector<float>(1, 0.0f));
    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(dummy));

    mtmd_subctx_encode_params params;
    params.imgs        = &batch;
    params.n_threads   = ctx->n_threads;
    params.gen_process = proc;
    params.feats       = &in;
    if (proc == MTMD_SUBCTX_GEN_PROCESS_GEN_WAV) {
        params.out_audio = &out;
        params.gen_state = state->gen_state;
    } else {
        params.out_feats = &out;
    }
    return ctx->ctx_gen_a->encode(&params);
}

// NAR context: the backbone keys/values, then the NAR rows of each pass
// the state only loads into the same KV layout, try both flash attention settings
static llama_context_ptr yue2_nar_context(mtmd_context * ctx, const mtmd_gen_inp * inp, int32_t n_rows) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx          = (uint32_t) (inp->backbone_n_past + n_rows);
    cparams.n_batch        = (uint32_t) n_rows;
    cparams.n_ubatch       = (uint32_t) n_rows; // non-causal, the rows of a pass must be in one ubatch
    cparams.n_seq_max      = 1;
    cparams.n_threads      = ctx->n_threads;
    cparams.n_threads_batch = ctx->n_threads;
    cparams.embeddings     = true;
    cparams.pooling_type   = LLAMA_POOLING_TYPE_NONE;
    cparams.attention_type = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    cparams.no_perf        = true;

    std::vector<llama_flash_attn_type> fa_types = { ctx->yue2_flash_attn };
    if (ctx->yue2_flash_attn == LLAMA_FLASH_ATTN_TYPE_AUTO) {
        fa_types = { LLAMA_FLASH_ATTN_TYPE_ENABLED, LLAMA_FLASH_ATTN_TYPE_DISABLED };
    }
    for (llama_flash_attn_type fa : fa_types) {
        cparams.flash_attn_type = fa;
        llama_context_ptr lctx(llama_init_from_model(ctx->yue2_nar.get(), cparams));
        if (!lctx) {
            continue;
        }
        if (llama_state_seq_set_data(lctx.get(), inp->backbone_state, inp->backbone_state_size, 0) == 0) {
            continue;
        }
        if (llama_memory_seq_pos_max(llama_get_memory(lctx.get()), 0) != inp->backbone_n_past - 1) {
            LOG_ERR("%s: the backbone state does not hold %d positions\n", __func__, inp->backbone_n_past);
            return nullptr;
        }
        return lctx;
    }
    LOG_ERR("%s: cannot load the backbone state, the backbone context must use an F16 KV cache\n", __func__);
    return nullptr;
}

// yue2 GEN_CODE: flow matching from noise to the VAE latents of one chunk, see synthesize() in the reference (nar.py)
static int32_t mtmd_gen_flow_yue2(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_yue2_gen;
    const auto & y = ctx->ctx_gen_a->model.yue2;
    const int64_t n_embd = ctx->ctx_gen_a->model.hparams.n_embd;

    if (!ctx->yue2_nar || inp->n_codes == 0 || !inp->backbone_state || inp->backbone_n_past <= 0) {
        LOG_ERR("%s: yue2 needs the frame count and the backbone state\n", __func__);
        return 1;
    }
    const int64_t n_frames = (int64_t) inp->n_codes;
    const int64_t n_rows   = n_frames + 2; // latent start, frames, latent end
    const int64_t n_past   = inp->backbone_n_past;
    if (n_past + n_rows > g::n_ctx_max) {
        LOG_ERR("%s: song too long: %lld prompt positions + %lld frames, max %d positions\n", __func__,
                (long long) n_past, (long long) n_frames, g::n_ctx_max);
        return 1;
    }
    llama_context_ptr lctx = yue2_nar_context(ctx, inp, (int32_t) n_rows);
    if (!lctx) {
        return 1;
    }
    llama_memory_t mem = llama_get_memory(lctx.get());

    // sinusoidal position of each NAR row (AudioPositionEmbedding), interleaved sin/cos
    std::vector<float> pos_embd((size_t) (n_rows * n_embd));
    for (int64_t i = 0; i < n_rows; i++) {
        for (int64_t j = 0; j < n_embd / 2; j++) {
            const double a = (double) i * std::exp((double) (2 * j) * -std::log(10000.0) / (double) n_embd);
            pos_embd[i * n_embd + 2 * j]     = (float) std::sin(a);
            pos_embd[i * n_embd + 2 * j + 1] = (float) std::cos(a);
        }
    }

    // TimestepEmbedder: [cos, sin] of t * freqs -> linear -> silu -> linear
    auto time_embd = [&](double t) {
        const double raw = std::clamp(std::log(t / (1.0 - t)), -20.0, 20.0);
        const double ts  = 1.0 / (1.0 + std::exp(-raw)); // timestep_shift = 1
        const int64_t half = g::n_freq / 2;
        std::vector<float> f(g::n_freq);
        for (int64_t j = 0; j < half; j++) {
            const double a = ts * std::exp(-std::log(10000.0) * (double) j / (double) half);
            f[j]        = (float) std::cos(a);
            f[half + j] = (float) std::sin(a);
        }
        std::vector<float> h(y.time0_b), o(y.time2_b);
        for (int64_t r = 0; r < n_embd; r++) {
            for (int64_t c = 0; c < g::n_freq; c++) {
                h[r] += y.time0_w[r * g::n_freq + c] * f[c];
            }
            h[r] = h[r] / (1.0f + std::exp(-h[r]));
        }
        for (int64_t r = 0; r < n_embd; r++) {
            for (int64_t c = 0; c < n_embd; c++) {
                o[r] += y.time2_w[r * n_embd + c] * h[c];
            }
        }
        return o;
    };

    // the projections are per row, run them in passes of at most n_proj_rows_max rows
    std::vector<float> piece_in, piece_out;
    auto encode_rows = [&](mtmd_subctx_gen_process proc, const std::vector<float> & in, std::vector<float> & res) -> bool {
        const size_t n_col = in.size() / (size_t) n_rows;
        res.clear();
        for (int64_t r0 = 0; r0 < n_rows; r0 += g::n_proj_rows_max) {
            const int64_t r1 = std::min<int64_t>(r0 + g::n_proj_rows_max, n_rows);
            piece_in.assign(in.begin() + r0 * n_col, in.begin() + r1 * n_col);
            if (!gen_encode_rows(ctx, state, proc, piece_in, piece_out)) {
                return false;
            }
            res.insert(res.end(), piece_out.begin(), piece_out.end());
        }
        return true;
    };

    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx.get()));
    std::vector<float> x_rows((size_t) (n_rows * g::n_latent), 0.0f);
    std::vector<float> embd, hidden, vel;
    auto velocity = [&](const std::vector<float> & x, double t, std::vector<float> & v) -> bool {
        std::copy(x.begin(), x.end(), x_rows.begin() + g::n_latent); // the start and end rows stay 0
        if (!encode_rows(MTMD_SUBCTX_GEN_PROCESS_LATENT_IN, x_rows, embd)) {
            return false;
        }
        const std::vector<float> temb = time_embd(t);
        llama_batch_ext_clear(batch.get());
        for (int64_t i = 0; i < n_rows; i++) {
            for (int64_t j = 0; j < n_embd; j++) {
                embd[i * n_embd + j] = embd[i * n_embd + j] + temb[j] + pos_embd[i * n_embd + j];
            }
            const llama_embd row = { embd.data() + i * n_embd, 1, (size_t) n_embd };
            const llama_pos  p   = (llama_pos) (n_past + i);
            const int32_t    idx = llama_batch_ext_add_embd(batch.get(), 0, row);
            if (idx < 0) {
                LOG_ERR("%s: failed to add a row to the batch (error %d)\n", __func__, idx);
                return false;
            }
            llama_batch_ext_set_pos(batch.get(), idx, &p);
            llama_batch_ext_set_output_embd(batch.get(), idx, true);
        }
        if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("%s: NAR decode failed\n", __func__);
            return false;
        }
        const float * h = llama_get_embeddings(lctx.get());
        hidden.assign(h, h + n_rows * n_embd);
        llama_memory_seq_rm(mem, 0, (llama_pos) n_past, -1);
        if (!encode_rows(MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, hidden, vel)) {
            return false;
        }
        v.assign(vel.begin() + g::n_latent, vel.end() - g::n_latent);
        return true;
    };

    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x((size_t) (n_frames * g::n_latent));
    for (auto & v : x) {
        v = dist(state->gen_state->rng);
    }

    // midpoint solver from t = 1 (noise) to t = 0
    std::vector<float> v1, v2, mid(x.size());
    const int    n_steps = inp->n_steps > 0 ? inp->n_steps : g::ode_steps;
    const double dt = 1.0 / n_steps;
    bool ok = true;
    for (int step = 0; step < n_steps && ok; step++) {
        const double t = 1.0 - step * dt;
        ok = velocity(x, t, v1);
        for (size_t i = 0; ok && i < x.size(); i++) {
            mid[i] = x[i] - v1[i] * (float) (dt / 2);
        }
        ok = ok && velocity(mid, t - dt / 2, v2);
        for (size_t i = 0; ok && i < x.size(); i++) {
            x[i] -= v2[i] * (float) dt;
        }
    }
    if (!ok) {
        return 1;
    }

    state->out_feats = std::move(x);
    out->feats   = state->out_feats.data();
    out->n_feats = state->out_feats.size();
    return 0;
}

// tiny-voca: one pass of a frame stack, embedding rows in -> hidden rows out
static bool tiny_voca_stack(mtmd_context * ctx, llama_model * model, const std::vector<float> & in, std::vector<float> & out) {
    const int64_t n_embd = llama_model_n_embd(model);
    const int32_t n_rows = (int32_t) (in.size() / n_embd);

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx           = (uint32_t) n_rows;
    cparams.n_batch         = (uint32_t) n_rows;
    cparams.n_ubatch        = (uint32_t) n_rows; // non-causal, all rows must be in one ubatch
    cparams.n_seq_max       = 1;
    cparams.n_threads       = ctx->n_threads;
    cparams.n_threads_batch = ctx->n_threads;
    cparams.embeddings      = true;
    cparams.pooling_type    = LLAMA_POOLING_TYPE_NONE;
    cparams.attention_type  = LLAMA_ATTENTION_TYPE_NON_CAUSAL;
    cparams.flash_attn_type = ctx->tiny_voca_flash_attn;
    cparams.no_perf         = true;
    llama_context_ptr lctx(llama_init_from_model(model, cparams));
    if (!lctx) {
        LOG_ERR("%s: failed to create the context of a frame stack\n", __func__);
        return false;
    }

    llama_batch_ext_ptr batch(llama_batch_ext_init(lctx.get()));
    for (int32_t i = 0; i < n_rows; i++) {
        const llama_embd row = { in.data() + (size_t) i * n_embd, 1, (size_t) n_embd };
        const llama_pos  p   = i;
        const int32_t    idx = llama_batch_ext_add_embd(batch.get(), 0, row);
        if (idx < 0) {
            LOG_ERR("%s: failed to add a row to the batch (error %d)\n", __func__, idx);
            return false;
        }
        llama_batch_ext_set_pos(batch.get(), idx, &p);
        llama_batch_ext_set_output_embd(batch.get(), idx, true);
    }
    if (llama_process(lctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
        LOG_ERR("%s: frame stack decode failed\n", __func__);
        return false;
    }
    const float * h = llama_get_embeddings(lctx.get());
    out.assign(h, h + (size_t) n_rows * n_embd);
    return true;
}

// tiny-voca GEN_WAV: phoneme tokens + encoder states -> waveform, see TinyVoca.synthesize() in the reference (model.py)
// codes: the tokens; feats: the voice row (encoder half, frame half), then the encoder state of each token
static int32_t mtmd_gen_wav_tiny_voca(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_tiny_voca;
    const auto &  tv     = ctx->ctx_gen_a->model.tiny_voca;
    const int64_t n_embd = ctx->ctx_gen_a->model.hparams.n_embd;
    const int64_t n_tok  = (int64_t) inp->n_codes;

    if (inp->type != MTMD_GEN_PROCESS_TYPE_GEN_WAV || !inp->codes || n_tok == 0 || !inp->feats ||
            inp->n_feats != (size_t) ((2 + n_tok) * n_embd)) {
        LOG_ERR("%s: tiny_voca requires the phoneme tokens, the voice row and the encoder state of each token\n", __func__);
        return 1;
    }
    if (n_tok > g::n_max_tokens) {
        LOG_ERR("%s: the utterance has %lld tokens, at most %d are allowed, split the text\n", __func__, (long long) n_tok, g::n_max_tokens);
        return 1;
    }
    if (!std::isfinite(inp->speed) || inp->speed < 0.25f || inp->speed > 4.0f) {
        LOG_ERR("%s: speed must be between 0.25 and 4\n", __func__);
        return 1;
    }
    for (int64_t i = 0; i < n_tok; i++) {
        if (inp->codes[i] < 0 || inp->codes[i] >= (int32_t) tv.token_class.size()) {
            LOG_ERR("%s: token out of range (%d)\n", __func__, inp->codes[i]);
            return 1;
        }
    }
    const float * frame_voice = inp->feats + n_embd;
    const std::vector<float> hidden(inp->feats + 2 * n_embd, inp->feats + inp->n_feats);

    std::vector<float> dur_out;
    if (!gen_encode_rows(ctx, state, MTMD_SUBCTX_GEN_PROCESS_LATENT_IN, hidden, dur_out) || dur_out.size() != (size_t) (2 * n_tok)) {
        LOG_ERR("%s: duration predictor failed\n", __func__);
        return 1;
    }

    // frames per token: a phone lasts at least one frame, a pause token only when its presence logit is > 0
    std::vector<int64_t> dur(n_tok);
    int64_t n_frames = 0;
    for (int64_t i = 0; i < n_tok; i++) {
        const float  o0     = std::clamp(dur_out[2 * i], 0.0f, std::log1p(g::max_dur));
        const double frames = std::max(1.0, std::nearbyint((double) std::expm1(o0) / inp->speed));
        const bool   phone  = tv.token_class[inp->codes[i]] > 0.0f;
        dur[i] = phone || dur_out[2 * i + 1] > 0.0f ? (int64_t) frames : 0;
        n_frames += dur[i];
    }
    if (n_frames < 1 || n_frames > g::n_max_frames) {
        LOG_ERR("%s: the utterance has %lld frames, it must have 1 to %d, split the text\n", __func__, (long long) n_frames, g::n_max_frames);
        return 1;
    }

    // token states repeated by their duration, plus the position inside the token and the frame voice
    std::vector<float>   x((size_t) (n_frames * n_embd));
    std::vector<int64_t> owner(n_frames);
    for (int64_t i = 0, f = 0; i < n_tok; i++) {
        for (int64_t o = 0; o < dur[i]; o++, f++) {
            const float rel  = ((float) o + 0.5f) / (float) dur[i];
            const float feat[3] = { rel, 1.0f - rel, std::log1p((float) dur[i]) / 4.0f };
            float * row = x.data() + f * n_embd;
            for (int64_t c = 0; c < n_embd; c++) {
                const float * w = tv.frame_pos_w.data() + c * 3;
                row[c] = hidden[i * n_embd + c] + tv.frame_pos_b[c] + w[0] * feat[0] + w[1] * feat[1] + w[2] * feat[2] + frame_voice[c];
            }
            owner[f] = i;
        }
    }

    std::vector<float> h_pro;
    if (!tiny_voca_stack(ctx, ctx->tiny_voca_prosody.get(), x, h_pro)) {
        return 1;
    }

    // pitch, voicing and energy; the frames of a vowel are always voiced
    std::vector<float> f0(n_frames);
    for (int64_t f = 0; f < n_frames; f++) {
        float p[3];
        const float * h = h_pro.data() + f * n_embd;
        for (int k = 0; k < 3; k++) {
            const float * w = tv.prosody_head_w.data() + k * n_embd;
            float acc = tv.prosody_head_b[k];
            for (int64_t c = 0; c < n_embd; c++) {
                acc += w[c] * h[c];
            }
            p[k] = acc;
        }
        if (tv.token_class[inp->codes[owner[f]]] == 2.0f) {
            p[1] = std::max(p[1], 2.0f);
        }
        f0[f] = std::clamp(g::f0_ref * std::exp(p[0]), g::f0_min, g::f0_max);

        // the acoustic stack is conditioned on the clamped pitch and energy and the hard voicing decision
        const float cond[3] = { std::clamp(p[0], -2.0f, 1.5f), p[1] > 0.0f ? 1.0f : 0.0f, std::clamp(p[2], -4.5f, 3.0f) };
        float * row = x.data() + f * n_embd;
        for (int64_t c = 0; c < n_embd; c++) {
            const float * w = tv.prosody_proj_w.data() + c * 3;
            row[c] = h[c] + tv.prosody_proj_b[c] + w[0] * cond[0] + w[1] * cond[1] + w[2] * cond[2];
        }
    }

    std::vector<float> h_ac, voc;
    if (!tiny_voca_stack(ctx, ctx->tiny_voca_acoustic.get(), x, h_ac)) {
        return 1;
    }
    if (!gen_encode_rows(ctx, state, MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT, h_ac, voc) || voc.size() != (size_t) (n_frames * g::n_voc)) {
        LOG_ERR("%s: source-filter heads failed\n", __func__);
        return 1;
    }

    g::synth(voc, f0, state->gen_state->rng, state->out_audio);
    out->audio     = state->out_audio.data();
    out->n_samples = state->out_audio.size();
    return 0;
}

// soprano GEN_WAV: hidden states -> STFT frames -> waveform
// a long input is decoded in pieces, each with enough context frames on both sides to match one pass over the whole input
static int32_t mtmd_gen_wav_soprano(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_soprano;
    const auto & model  = ctx->ctx_gen_a->model;
    const size_t n_embd = (size_t) model.n_mmproj_embd();
    if (inp->type != MTMD_GEN_PROCESS_TYPE_GEN_WAV || !inp->feats || inp->n_feats < 2 * n_embd || inp->n_feats % n_embd != 0 || inp->codes) {
        LOG_ERR("%s: soprano requires at least 2 frames of features, without codes\n", __func__);
        return 1;
    }
    const int64_t n_frames = (int64_t) (inp->n_feats / n_embd);
    const int64_t n_row    = model.vocos.output_w->ne[1];

    // receptive field of the convs on the upsampled frames, then in input frames
    int64_t n_ctx_up = ggml_n_dims(model.vocos.input_w) == 3 ? model.vocos.input_w->ne[0] / 2 : 0;
    for (const auto & b : model.vocos.blocks) {
        n_ctx_up += b.dwconv_w->ne[0] / 2;
    }
    const int64_t n_ctx  = (n_ctx_up + g::upscale - 1) / g::upscale;
    const int64_t n_core = g::n_frames_max - 2 * n_ctx - 1;
    GGML_ASSERT(n_core > 0);

    // a piece outputs the upsampled frames [upscale * s, upscale * e), the last one also the final frame
    std::vector<float> spectrum;
    std::vector<float> spec;
    for (int64_t s = 0; s < n_frames - 1;) {
        const int64_t a    = std::max<int64_t>(0, s - n_ctx);
        const bool    last = n_frames - a <= g::n_frames_max;
        const int64_t e    = last ? n_frames - 1 : s + n_core;
        const int64_t b    = std::min(n_frames - 1, e + n_ctx);
        const std::vector<float> feats(inp->feats + a * n_embd, inp->feats + (b + 1) * n_embd);
        if (!gen_encode_rows(ctx, state, MTMD_SUBCTX_GEN_PROCESS_GEN_WAV, feats, spec)) {
            LOG_ERR("%s: encode failed (gen_wav)\n", __func__);
            return 1;
        }
        const int64_t r0 = g::upscale * (s - a);
        const int64_t r1 = g::upscale * (e - a) + (last ? 1 : 0);
        GGML_ASSERT((int64_t) spec.size() >= r1 * n_row);
        spectrum.insert(spectrum.end(), spec.begin() + r0 * n_row, spec.begin() + r1 * n_row);
        s = e;
    }

    g::decode_spectrum(model, spectrum, state->out_audio);
    out->audio     = state->out_audio.data();
    out->n_samples = state->out_audio.size();
    return 0;
}

// yue2 GEN_WAV: latents -> interleaved stereo PCM in one VAE pass, the caller splits a long song into tiles
static int32_t mtmd_gen_wav_yue2(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_yue2_gen;
    if (!inp->feats || inp->n_feats == 0 || inp->n_feats % g::n_latent != 0) {
        LOG_ERR("%s: yue2 needs whole latent frames\n", __func__);
        return 1;
    }
    // the VAE has no state across calls, the caller tiles a long song with overlaps
    if (inp->n_feats / g::n_latent > (size_t) g::n_vae_rows_max) {
        LOG_ERR("%s: too many latent frames (%zu, max %d per call)\n", __func__, inp->n_feats / g::n_latent, g::n_vae_rows_max);
        return 1;
    }
    const std::vector<float> feats(inp->feats, inp->feats + inp->n_feats);
    auto & audio = state->out_audio;
    if (!gen_encode_rows(ctx, state, MTMD_SUBCTX_GEN_PROCESS_GEN_WAV, feats, audio)) {
        LOG_ERR("%s: encode failed (vae)\n", __func__);
        return 1;
    }
    for (auto & v : audio) {
        v = std::clamp(v, -1.0f, 1.0f);
    }

    out->audio     = audio.data();
    out->n_samples = audio.size();
    return 0;
}

// reverb GEN_CODE: codes -> backbone rows, or hidden states (feats) -> head logits
// the rows are independent, so they go in pieces of n_rows_max; GEN_WAV is one tile
static int32_t mtmd_gen_reverb(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_reverb_gen;
    const size_t n_embd    = (size_t) ctx->ctx_gen_a->model.n_mmproj_embd();
    const bool   has_codes = inp->codes && inp->n_codes > 0;
    const bool   has_feats = inp->feats && inp->n_feats > 0;
    if (has_codes == has_feats || (has_codes && inp->n_codes % g::n_codebooks != 0) || (has_feats && inp->n_feats % n_embd != 0)) {
        LOG_ERR("%s: reverb needs whole frames of codes, or whole hidden states\n", __func__);
        return 1;
    }
    const bool   is_wav = inp->type == MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    const size_t n_in   = has_codes ? (size_t) g::n_codebooks : n_embd;
    const size_t n_rows = (has_codes ? inp->n_codes : inp->n_feats) / n_in;
    if (is_wav && (!has_codes || n_rows > (size_t) g::n_wav_frames_max)) {
        LOG_ERR("%s: reverb gen_wav takes at most %d frames of codes per call\n", __func__, g::n_wav_frames_max);
        return 1;
    }

    // the batch entry is unused, present to satisfy the encode interface
    mtmd_image_f32 dummy;
    dummy.set_size({1, 1}, false, true);
    dummy.cpy_buf(std::vector<float>(1, 0.0f));
    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(dummy));

    std::vector<float> & dst = is_wav ? state->out_audio : state->out_feats;
    dst.clear();
    const size_t n_piece = is_wav ? n_rows : (size_t) g::n_rows_max;
    for (size_t i0 = 0; i0 < n_rows; i0 += n_piece) {
        const size_t n = std::min(n_piece, n_rows - i0);
        std::vector<int32_t> codes;
        std::vector<float>   feats;
        std::vector<float>   piece_out;
        if (has_codes) {
            codes.assign(inp->codes + i0 * n_in, inp->codes + (i0 + n) * n_in);
        } else {
            feats.assign(inp->feats + i0 * n_in, inp->feats + (i0 + n) * n_in);
        }
        mtmd_subctx_encode_params params;
        params.imgs        = &batch;
        params.n_threads   = ctx->n_threads;
        params.gen_process = is_wav ? MTMD_SUBCTX_GEN_PROCESS_GEN_WAV : has_codes ? MTMD_SUBCTX_GEN_PROCESS_LATENT_IN : MTMD_SUBCTX_GEN_PROCESS_LATENT_OUT;
        params.codes       = has_codes ? &codes : nullptr;
        params.feats       = has_feats ? &feats : nullptr;
        params.out_feats   = is_wav ? nullptr : &piece_out;
        params.out_audio   = is_wav ? &piece_out : nullptr;
        params.gen_state   = state->gen_state;
        if (!ctx->ctx_gen_a->encode(&params)) {
            LOG_ERR("%s: encode failed (%s)\n", __func__, is_wav ? "codec decoder" : "gen_code");
            return 1;
        }
        dst.insert(dst.end(), piece_out.begin(), piece_out.end());
    }
    if (is_wav) {
        out->audio     = dst.data();
        out->n_samples = dst.size();
    } else {
        out->feats   = dst.data();
        out->n_feats = dst.size();
    }
    return 0;
}

// voxcpm2 GEN_CODE: the backbone rows go through the residual LM, then code0 >= 0 makes the next frame
// see VoxCPM2Model._inference(): the prompt rows are read in batches, then each frame is one call
static int32_t mtmd_gen_code_voxcpm2(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_voxcpm2_gen;
    mtmd_subcontext * sctx = ctx->ctx_gen_a.get();
    const size_t n_text = (size_t) sctx->model.n_mmproj_embd();
    const bool   prompt = inp->code0 < 0;
    const int    n_rows = prompt && inp->n_codes > 1 ? (int) inp->n_codes : 1;

    if (!inp->embd || (inp->feats && inp->n_feats != n_text * n_rows)) {
        LOG_ERR("%s: voxcpm2 needs the hidden states, and the input rows for audio rows\n", __func__);
        return 1;
    }
    const int n_steps = inp->n_steps > 0 ? inp->n_steps : g::n_steps_default;
    if (!prompt && (n_steps < 2 || n_steps > g::n_steps_max)) {
        LOG_ERR("%s: flow steps must be in [2, %d]\n", __func__, g::n_steps_max);
        return 1;
    }
    if (state->voxcpm2_n_past + n_rows > g::n_ctx_res) {
        LOG_ERR("%s: the residual LM holds at most %d rows\n", __func__, g::n_ctx_res);
        return 1;
    }

    auto make_batch = [&](const float * rows, int n) {
        mtmd_image_f32 img;
        img.set_size({(int) n_text, n}, false, true);
        img.cpy_buf(std::vector<float>(rows, rows + n_text * n));
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(img));
        return batch;
    };

    // FSQ (audio rows), residual LM inputs, and the stop score of a single row
    // the rows are independent, so the prompt rows go in pieces of n_rows_max
    std::vector<float> res_out; // residual LM input rows, then the (FSQ'd) hidden states
    bool is_eos = false;
    {
        std::vector<float> h_rows;
        for (int i0 = 0; i0 < n_rows; i0 += g::n_rows_max) {
            const int n = std::min(g::n_rows_max, n_rows - i0);
            mtmd_image_f32_batch piece = make_batch(inp->embd + (size_t) i0 * n_text, n);
            std::vector<float> x_rows;
            if (inp->feats) {
                x_rows.assign(inp->feats + (size_t) i0 * n_text, inp->feats + (size_t) (i0 + n) * n_text);
            }
            std::vector<float> piece_out;
            mtmd_subctx_encode_params params;
            params.imgs        = &piece;
            params.n_threads   = ctx->n_threads;
            params.gen_process = MTMD_SUBCTX_GEN_PROCESS_RES_INP;
            params.feats       = inp->feats ? &x_rows : nullptr;
            params.out_feats   = &piece_out;
            params.out_is_eos  = &is_eos;
            if (!sctx->encode(&params)) {
                LOG_ERR("%s: encode failed (res_inp)\n", __func__);
                return 1;
            }
            res_out.insert(res_out.end(), piece_out.begin(), piece_out.begin() + (size_t) n * n_text);
            h_rows.insert(h_rows.end(), piece_out.begin() + (size_t) n * n_text, piece_out.end());
        }
        res_out.insert(res_out.end(), h_rows.begin(), h_rows.end());
    }

    // residual LM, causal over all the rows of the sequence
    llama_context * lctx = state->voxcpm2_res.get();
    {
        llama_batch_ext_ptr lbatch(llama_batch_ext_init(lctx));
        for (int i = 0; i < n_rows; i++) {
            const llama_embd row = { res_out.data() + (size_t) i * n_text, 1, n_text };
            const int32_t    idx = llama_batch_ext_add_embd(lbatch.get(), 0, row);
            if (idx < 0) {
                LOG_ERR("%s: failed to add a row to the batch (error %d)\n", __func__, idx);
                return 1;
            }
            const llama_pos p = state->voxcpm2_n_past + i;
            llama_batch_ext_set_pos(lbatch.get(), idx, &p);
            llama_batch_ext_set_output_embd(lbatch.get(), idx, true); // required with embeddings on, only the last is read
        }
        if (llama_process(lctx, LLAMA_PROCESS_TYPE_DECODE, lbatch.get()) != 0) {
            LOG_ERR("%s: residual LM decode failed\n", __func__);
            return 1;
        }
        state->voxcpm2_n_past += n_rows;
    }

    state->out_embd.clear();
    state->out_feats.clear();
    if (prompt) {
        return 0;
    }

    // flow matching from [FSQ'd hidden state, residual LM output], then LocEnc of the new patch
    const float * r = llama_get_embeddings_ith(lctx, -1);
    std::vector<float> rows(res_out.begin() + n_text, res_out.end());
    rows.insert(rows.end(), r, r + n_text);
    mtmd_image_f32_batch batch = make_batch(rows.data(), 2);
    std::vector<float> next_embd(n_text);
    std::vector<float> patch;
    {
        mtmd_subctx_encode_params params;
        params.imgs        = &batch;
        params.n_threads   = ctx->n_threads;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.feats       = &state->voxcpm2_cond;
        params.temp        = inp->temp;
        params.n_steps     = n_steps;
        params.cfg_scale   = inp->cfg_scale > 0.0f ? inp->cfg_scale : g::cfg_default;
        params.out_embd    = &next_embd;
        params.out_feats   = &patch;
        params.gen_state   = state->gen_state;
        if (!sctx->encode(&params)) {
            LOG_ERR("%s: encode failed (flow)\n", __func__);
            // drop the row of this frame, so the state stays as before the call
            state->voxcpm2_n_past -= n_rows;
            llama_memory_seq_rm(llama_get_memory(lctx), 0, (llama_pos) state->voxcpm2_n_past, -1);
            return 1;
        }
    }
    state->voxcpm2_cond = patch;
    state->out_embd     = std::move(next_embd);
    state->out_feats    = std::move(patch);

    out->embd    = state->out_embd.data();
    out->feats   = state->out_feats.data();
    out->n_feats = state->out_feats.size();
    out->is_eos  = is_eos;
    return 0;
}

// minimax_music3: one pass of an mtmd graph on rows of floats
static bool music3_encode(mtmd_context * ctx, mtmd_gen_state * state, mtmd_subctx_encode_params & params, const std::vector<float> & in) {
    mtmd_image_f32 dummy;
    dummy.set_size({1, 1}, false, true);
    dummy.cpy_buf(std::vector<float>(1, 0.0f));
    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(dummy));

    params.imgs      = &batch;
    params.n_threads = ctx->n_threads;
    params.feats     = &in;
    params.gen_state = state->gen_state;
    return ctx->ctx_gen_a->encode(&params);
}

// minimax_music3 GEN_CODE: the depth decoder of one frame, see _generate_depth_codes() of the reference (encoders.py)
static int32_t mtmd_gen_code_music3(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_music3_gen;
    const size_t n_embd = (size_t) ctx->ctx_gen_a->model.n_mmproj_embd();
    if (!inp->feats || (inp->n_feats != n_embd && inp->n_feats != 2 * n_embd)) {
        LOG_ERR("%s: minimax_music3 needs 1 or 2 backbone hidden rows\n", __func__);
        return 1;
    }
    const std::vector<float> rows(inp->feats, inp->feats + inp->n_feats);

    std::vector<float> out_embd(n_embd);
    mtmd_subctx_encode_params params;
    params.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
    params.out_embd    = &out_embd;
    params.out_codes   = &state->out_codes;
    params.out_feats   = &state->out_feats;
    params.code0       = inp->code0;
    params.cfg_scale   = inp->cfg_scale > 0.0f ? inp->cfg_scale : g::depth_cfg;
    params.temp        = inp->temp;
    if (!music3_encode(ctx, state, params, rows)) {
        LOG_ERR("%s: encode failed (depth decoder)\n", __func__);
        return 1;
    }
    state->out_embd = std::move(out_embd);

    out->embd    = state->out_embd.data();
    out->codes   = state->out_codes.data();
    out->n_codes = state->out_codes.size();
    out->feats   = state->out_feats.data();
    out->n_feats = state->out_feats.size();
    return 0;
}

// minimax_music3 GEN_WAV: condition rows of one window -> flow matching -> vocoder, see denoise.py of the reference
// a window starts from the tail of the previous one, kept in the state
static int32_t mtmd_gen_wav_music3(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    using g = mtmd_graph_music3_gen;
    const auto & m = ctx->ctx_gen_a->model.music3;
    const size_t n_embd = (size_t) ctx->ctx_gen_a->model.hparams.n_embd;
    const size_t n_cond = (size_t) m.cond_w->ne[2];
    const size_t n_in   = (size_t) m.pre_w->ne[0]; // [latent, zeros, condition]
    const size_t n_lc   = g::n_latent;
    if (!inp->feats || inp->n_feats == 0 || inp->n_feats % n_embd != 0) {
        LOG_ERR("%s: minimax_music3 needs whole condition rows\n", __func__);
        return 1;
    }
    // the DiT attends over the whole window, the caller splits a song into overlapping windows
    if (inp->n_feats / n_embd > (size_t) g::n_win_frames_max) {
        LOG_ERR("%s: window too long (%zu frames, max %d)\n", __func__, inp->n_feats / n_embd, g::n_win_frames_max);
        return 1;
    }
    const std::vector<float> rows(inp->feats, inp->feats + inp->n_feats);

    std::vector<float> cond;
    {
        mtmd_subctx_encode_params params;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_FLOW_COND;
        params.out_feats   = &cond;
        if (!music3_encode(ctx, state, params, rows)) {
            LOG_ERR("%s: encode failed (condition)\n", __func__);
            return 1;
        }
    }
    const size_t n_lat = cond.size() / n_cond;

    // the overlap takes the condition of the previous window, its latents are blended toward the previous ones
    auto & prev_lat  = state->flow_prev_latent;
    auto & prev_cond = state->flow_prev_cond;
    const size_t n_ov = std::min(prev_lat.size() / n_lc, n_lat);
    std::copy(prev_cond.begin(), prev_cond.begin() + n_ov * n_cond, cond.begin());

    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(n_lat * n_lc);
    for (auto & v : x) {
        v = dist(state->gen_state->rng);
    }
    const std::vector<float> noise_ov(x.begin(), x.begin() + n_ov * n_lc);

    // batch 0 is conditioned, batch 1 has a zero condition
    std::vector<float> dit_in(2 * n_lat * n_in, 0.0f);
    for (size_t i = 0; i < n_lat; i++) {
        std::copy(cond.begin() + i * n_cond, cond.begin() + (i + 1) * n_cond, dit_in.begin() + i * n_in + 2 * n_lc);
    }

    // FlowMatchEulerDiscreteScheduler with invert_sigmas: t = 1 - linspace(1, 1 / n, n), then 1
    const int n_steps = inp->n_steps > 0 ? inp->n_steps : g::flow_steps;
    std::vector<float> ts(n_steps + 1, 1.0f);
    for (int i = 0; i < n_steps; i++) {
        const double sigma = n_steps > 1 ? 1.0 + i * (1.0 / n_steps - 1.0) / (n_steps - 1) : 1.0;
        ts[i] = 1.0f - (float) sigma;
    }

    std::vector<float> vel;
    for (int i = 0; i < n_steps; i++) {
        const float t = ts[i];
        for (size_t j = 0; j < n_ov * n_lc; j++) {
            x[j] = (1.0f - (1.0f - 1e-6f) * t) * noise_ov[j] + t * prev_lat[j];
        }
        for (size_t b = 0; b < 2; b++) {
            for (size_t r = 0; r < n_lat; r++) {
                std::copy(x.begin() + r * n_lc, x.begin() + (r + 1) * n_lc, dit_in.begin() + (b * n_lat + r) * n_in);
            }
        }
        mtmd_subctx_encode_params params;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_FLOW_STEP;
        params.flow_t      = t;
        params.cfg_scale   = g::dit_cfg;
        params.out_feats   = &vel;
        if (!music3_encode(ctx, state, params, dit_in) || vel.size() != x.size()) {
            LOG_ERR("%s: encode failed (flow step %d)\n", __func__, i);
            return 1;
        }
        const float dt = ts[i + 1] - ts[i];
        for (size_t j = 0; j < x.size(); j++) {
            x[j] += dt * vel[j];
        }
    }
    std::copy(prev_lat.begin(), prev_lat.begin() + n_ov * n_lc, x.begin());

    // the next window starts from latent frames [L - 2 * n_overlap, L - n_overlap) of this one
    const size_t s0 = n_lat > 2 * (size_t) g::n_overlap ? n_lat - 2 * g::n_overlap : 0;
    const size_t s1 = n_lat > (size_t) g::n_overlap ? n_lat - g::n_overlap : 0;
    prev_lat.assign(x.begin() + s0 * n_lc, x.begin() + s1 * n_lc);
    prev_cond.assign(cond.begin() + s0 * n_cond, cond.begin() + s1 * n_cond);

    mtmd_subctx_encode_params params;
    params.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
    params.out_audio   = &state->out_audio;
    if (!music3_encode(ctx, state, params, x)) {
        LOG_ERR("%s: encode failed (vocoder)\n", __func__);
        return 1;
    }
    out->audio     = state->out_audio.data();
    out->n_samples = state->out_audio.size();
    return 0;
}

int32_t mtmd_gen_state_set_ref(mtmd_context * ctx, mtmd_gen_state * state) {
    if (!state || state->sctx != ctx->ctx_gen_a.get()) {
        LOG_ERR("%s: invalid gen state\n", __func__);
        return 1;
    }
    if (ctx->gen_ref.tokens.empty()) {
        LOG_ERR("%s: the last encode produced no reference data\n", __func__);
        return 1;
    }
    state->ref = ctx->gen_ref;
    state->ref_decoded = false;
    return 0;
}

const int32_t * mtmd_gen_state_get_ref_codes(const mtmd_gen_state * state, size_t * n_codes) {
    if (n_codes) {
        *n_codes = state ? state->ref.tokens.size() : 0;
    }
    return state && !state->ref.tokens.empty() ? state->ref.tokens.data() : nullptr;
}

static int32_t mtmd_gen_audio_process_impl(mtmd_context * ctx, mtmd_gen_state * state, const mtmd_gen_inp * inp, mtmd_gen_out * out) {
    mtmd_subcontext * sctx = ctx->ctx_gen_a.get();
    if (!sctx) {
        LOG_ERR("%s: model does not support audio generation\n", __func__);
        return 1;
    }
    if (!state || state->sctx != sctx) {
        LOG_ERR("%s: invalid gen state\n", __func__);
        return 1;
    }

    *out = {};

    if (sctx->model.proj_type == PROJECTOR_TYPE_YUE2_GEN) {
        return inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE ? mtmd_gen_flow_yue2(ctx, state, inp, out)
                                                           : mtmd_gen_wav_yue2(ctx, state, inp, out);
    }
    if (sctx->model.proj_type == PROJECTOR_TYPE_MINIMAX_MUSIC3_GEN) {
        return inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE ? mtmd_gen_code_music3(ctx, state, inp, out)
                                                           : mtmd_gen_wav_music3(ctx, state, inp, out);
    }

    if (sctx->model.proj_type == PROJECTOR_TYPE_VOXCPM2_GEN) {
        if (inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE) {
            return mtmd_gen_code_voxcpm2(ctx, state, inp, out);
        }
        const size_t n_frame = mtmd_graph_voxcpm2_gen::n_latent * mtmd_graph_voxcpm2_gen::n_patch;
        if (!inp->feats || inp->n_feats == 0 || inp->n_feats % n_frame != 0 || inp->codes) {
            LOG_ERR("%s: voxcpm2 gen_wav needs whole patches of latents\n", __func__);
            return 1;
        }
    }

    if (sctx->model.proj_type == PROJECTOR_TYPE_TINY_VOCA) {
        return mtmd_gen_wav_tiny_voca(ctx, state, inp, out);
    }

    if (sctx->model.proj_type == PROJECTOR_TYPE_REVERB_GEN) {
        return mtmd_gen_reverb(ctx, state, inp, out);
    }

    if (sctx->model.proj_type == PROJECTOR_TYPE_SOPRANO) {
        return mtmd_gen_wav_soprano(ctx, state, inp, out);
    }

    if (sctx->model.proj_type == PROJECTOR_TYPE_KOKORO) {
        if (inp->type != MTMD_GEN_PROCESS_TYPE_GEN_WAV || !inp->codes || inp->n_codes == 0 || !inp->feats || inp->n_feats == 0) {
            LOG_ERR("%s: kokoro requires the phoneme tokens and their features\n", __func__);
            return 1;
        }
        if (!std::isfinite(inp->speed) || inp->speed <= 0.0f) {
            LOG_ERR("%s: speed must be > 0\n", __func__);
            return 1;
        }
        const std::vector<int32_t> in_codes(inp->codes, inp->codes + inp->n_codes);
        const std::vector<float>   in_feats(inp->feats, inp->feats + inp->n_feats);

        // the batch entry is unused, present to satisfy the encode interface
        mtmd_image_f32 dummy;
        dummy.set_size({1, 1}, false, true);
        dummy.cpy_buf(std::vector<float>(1, 0.0f));
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(dummy));

        mtmd_subctx_encode_params params;
        params.imgs        = &batch;
        params.n_threads   = ctx->n_threads;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
        params.codes       = &in_codes;
        params.feats       = &in_feats;
        params.speed       = inp->speed;
        params.out_audio   = &state->out_audio;
        params.gen_state   = state->gen_state;

        if (!sctx->encode(&params)) {
            LOG_ERR("%s: encode failed (gen_wav)\n", __func__);
            return 1;
        }

        out->audio     = state->out_audio.data();
        out->n_samples = state->out_audio.size();
        return 0;
    }

    if (inp->type == MTMD_GEN_PROCESS_TYPE_GEN_WAV && sctx->model.proj_type == PROJECTOR_TYPE_LFM3A_GEN) {
        return mtmd_gen_wav_lfm3a(ctx, state, inp, out);
    }
    if (inp->type == MTMD_GEN_PROCESS_TYPE_GEN_WAV && sctx->model.proj_type == PROJECTOR_TYPE_ZONOS3_GEN) {
        return mtmd_gen_wav_zonos3(ctx, state, inp, out);
    }

    if (inp->type == MTMD_GEN_PROCESS_TYPE_GEN_CODE) {
        const size_t n_embd = (size_t) sctx->model.n_mmproj_embd();

        // the hidden state may be omitted when the graph does not use it
        mtmd_image_f32 hidden_state;
        hidden_state.set_size({(int) n_embd, 1}, false, true);
        hidden_state.cpy_buf(inp->embd ? std::vector<float>(inp->embd, inp->embd + n_embd) : std::vector<float>(n_embd, 0.0f));

        std::vector<int32_t> in_codes;
        if (inp->codes) {
            in_codes.assign(inp->codes, inp->codes + inp->n_codes);
        }

        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(hidden_state));

        std::vector<float>   out_embd(n_embd);
        std::vector<int32_t> out_codes;
        std::vector<float>   out_feats;
        bool is_eos = false;

        mtmd_subctx_encode_params params;
        params.imgs          = &batch;
        params.n_threads     = ctx->n_threads;
        params.gen_process   = MTMD_SUBCTX_GEN_PROCESS_GEN_CODE;
        params.out_embd      = &out_embd;
        params.out_codes     = &out_codes;
        params.out_feats     = &out_feats;
        params.code0         = inp->code0;
        params.top_k         = inp->top_k;
        params.top_p         = inp->top_p;
        params.temp          = inp->temp;
        params.codes         = inp->codes ? &in_codes : nullptr;
        params.out_is_eos    = &is_eos;
        params.gen_state     = state->gen_state;

        if (!sctx->encode(&params)) {
            LOG_ERR("%s: encode failed (gen_code)\n", __func__);
            return 1;
        }

        state->out_embd  = std::move(out_embd);
        state->out_codes = std::move(out_codes);
        state->out_feats = std::move(out_feats);

        out->embd      = state->out_embd.data();
        out->codes     = state->out_codes.data();
        out->n_codes   = state->out_codes.size();
        out->feats     = state->out_feats.data();
        out->n_feats   = state->out_feats.size();
        out->is_eos    = is_eos;
        return 0;
    }

    // MTMD_GEN_PROCESS_TYPE_GEN_WAV
    if (sctx->model.proj_type == PROJECTOR_TYPE_CHATTERBOX) {
        if (!inp->codes || inp->n_codes == 0) {
            LOG_ERR("%s: codes required for gen_wav\n", __func__);
            return 1;
        }
        if (state->ref.tokens.empty()) {
            LOG_ERR("%s: gen_wav needs a voice reference, see mtmd_gen_state_set_ref()\n", __func__);
            return 1;
        }
        // the flow decoder runs the whole utterance in one graph, its size is bounded at warmup
        using cbx = mtmd_graph_chatterbox;
        if (inp->n_codes > (size_t) cbx::n_gen_tokens_max) {
            LOG_ERR("%s: too many speech tokens (%zu, max %d)\n", __func__, inp->n_codes, cbx::n_gen_tokens_max);
            return 1;
        }
        if (state->ref.tokens.size() > (size_t) cbx::n_ref_tokens_max || state->ref.feat.size() != 2 * 80 * state->ref.tokens.size()) {
            LOG_ERR("%s: unexpected voice reference (%zu tokens, max %d, %zu mel values)\n", __func__,
                    state->ref.tokens.size(), cbx::n_ref_tokens_max, state->ref.feat.size());
            return 1;
        }
        std::vector<int32_t> in_codes(inp->codes, inp->codes + inp->n_codes);

        // the batch entry is unused, present to satisfy the encode interface
        mtmd_image_f32 dummy;
        dummy.set_size({1, 1}, false, true);
        dummy.cpy_buf(std::vector<float>(1, 0.0f));
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(dummy));

        mtmd_subctx_encode_params params;
        params.imgs        = &batch;
        params.n_threads   = ctx->n_threads;
        params.gen_process = MTMD_SUBCTX_GEN_PROCESS_TTS;
        params.codes       = &in_codes;
        params.out_audio   = &state->out_audio;
        params.ref         = &state->ref;
        params.gen_state   = state->gen_state;

        if (!sctx->encode(&params)) {
            LOG_ERR("%s: encode failed (gen_wav)\n", __func__);
            return 1;
        }

        out->audio     = state->out_audio.data();
        out->n_samples = state->out_audio.size();
        return 0;
    }

    const bool has_codes = inp->codes && inp->n_codes > 0;
    const bool has_feats = inp->feats && inp->n_feats > 0;
    if (has_codes == has_feats) {
        LOG_ERR("%s: gen_wav requires exactly one of codes or feats\n", __func__);
        return 1;
    }
    std::vector<int32_t> in_codes;
    std::vector<float>   in_feats;
    if (has_codes) {
        in_codes.assign(inp->codes, inp->codes + inp->n_codes);
    } else {
        in_feats.assign(inp->feats, inp->feats + inp->n_feats);
    }

    // gen_wav has no hidden-state input, the batch entry is an unused placeholder
    // TODO @ngxson : some models in the future may require hidden-state input, need to update this code later
    mtmd_image_f32 dummy;
    dummy.set_size({1, 1}, false, true);
    dummy.cpy_buf(std::vector<float>(1, 0.0f));

    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(dummy));

    mtmd_subctx_encode_params params;
    params.imgs        = &batch;
    params.n_threads   = ctx->n_threads;
    params.gen_process = MTMD_SUBCTX_GEN_PROCESS_GEN_WAV;
    params.out_audio   = &state->out_audio;
    params.gen_state   = state->gen_state;

    // qwen3tts: the first call puts the end of the reference before its codes, so the speech continues from it
    // a batch shorter than the window carries a wrong state, so the reference only fills the free part of this window
    size_t n_ref_used = 0;
    size_t n_frames   = 0;
    if (sctx->model.proj_type == PROJECTOR_TYPE_QWEN3TTS_GEN && has_codes) {
        const size_t n_codes = (size_t) sctx->model.gen_code_head_w->ne[2] + 1;
        if (!state->ref.tokens.empty() && !state->ref_decoded) {
            state->ref_decoded = true;
            const size_t n_win = (size_t) sctx->model.hparams.wav_tfm_swa;
            const size_t n_in  = in_codes.size() / n_codes;
            n_ref_used = std::min(state->ref.tokens.size() / n_codes, n_win > n_in ? n_win - n_in : 0);
            in_codes.insert(in_codes.begin(), state->ref.tokens.end() - (std::ptrdiff_t) (n_ref_used * n_codes), state->ref.tokens.end());
        }
        n_frames = in_codes.size() / n_codes;
    }

    params.codes = has_codes ? &in_codes : nullptr;
    params.feats = has_feats ? &in_feats : nullptr;
    if (!sctx->encode(&params)) {
        LOG_ERR("%s: encode failed (code2wav)\n", __func__);
        return 1;
    }

    if (n_ref_used > 0) {
        const size_t hop = state->out_audio.size() / n_frames;
        state->out_audio.erase(state->out_audio.begin(), state->out_audio.begin() + (std::ptrdiff_t) (n_ref_used * hop));
    }

    out->audio      = state->out_audio.data();
    out->n_samples  = state->out_audio.size();

    return 0;
}

int32_t mtmd_gen_audio_process(mtmd_context * ctx, mtmd_gen_state * state, const struct mtmd_gen_inp * inp, struct mtmd_gen_out * out) {
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    try {
        return mtmd_gen_audio_process_impl(ctx, state, inp, out);
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 1;
    }
}

mtmd_batch * mtmd_batch_init(mtmd_context * ctx) {
    return new mtmd_batch(ctx);
}

void mtmd_batch_free(mtmd_batch * batch) {
    if (batch) {
        delete batch;
    }
}

void mtmd_batch_clear(mtmd_batch * batch) {
    batch->entries.clear();
    batch->output.release_buffer();
    batch->encoded = false;
}

int32_t mtmd_batch_add_chunk(mtmd_batch * batch, const mtmd_input_chunk * chunk) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        LOG_ERR("%s: text chunk is not supported in batch\n", __func__);
        return 1;
    }

    auto * ctx = batch->ctx->get_subctx(chunk);
    if (!ctx) {
        LOG_ERR("%s: model does not support input chunk type %d\n", __func__, (int)chunk->type);
        return 1;
    }

    if (batch->entries.empty()) {
        // batch must have at least one chunk
        batch->entries.push_back(chunk);
        return 0;
    }

    if (!ctx->support_batch) {
        // if no batching support, batch can only have one single chunk
        return 2; // "batch too large" error code
    }

    int32_t new_n_tokens = batch->n_tokens() + (int32_t)mtmd_input_chunk_get_n_tokens(chunk);
    if (new_n_tokens > batch->ctx->batch_max_tokens) {
        return 2; // "batch too large" error code
    }

    auto & first_chunk = batch->entries[0];
    if (first_chunk->can_batch_with(*chunk)) {
        batch->entries.push_back(chunk);
        batch->output.release_buffer();
        batch->encoded = false;
        return 0;
    }

    return 3; // "cannot batch" error code
}

static std::string mtmd_embd_cache_key(const mtmd_context * ctx, const mtmd_input_chunk * chunk) {
    if (!ctx || !chunk || chunk->type != MTMD_INPUT_CHUNK_TYPE_IMAGE || !chunk->tokens_image || chunk->tokens_image->cache_id.empty()) {
        return "";
    }
    const auto & t = *chunk->tokens_image;
    std::string key = std::to_string(static_cast<int>(ctx->proj_type_v()))
        + ":" + std::to_string(ctx->n_embd_out())
        + ":" + std::to_string(t.cache_id.size()) + ":" + t.cache_id
        + ":" + std::to_string(t.nx) + "x" + std::to_string(t.ny)
        + ":" + std::to_string(t.n_tokens())
        + ":" + std::to_string(static_cast<int>(t.pos))
        + ":" + std::to_string(t.n_temporal_merge)
        + ":" + (t.batch_f32.is_video ? "1" : "0")
        + ":" + std::to_string(t.batch_f32.entries.size());
    for (const auto & e : t.batch_f32.entries) {
        key += ":" + std::to_string(e.nx()) + "x" + std::to_string(e.ny())
            + "+" + std::to_string(e.lead_pad)
            + "," + (e.add_viewsep ? "1" : "0")
            + "," + (e.add_newline ? "1" : "0")
            + "," + std::to_string(static_cast<int>(e.suffix_type))
            + "," + std::to_string(e.anyres.grid_x) + "x" + std::to_string(e.anyres.grid_y)
            + "," + std::to_string(e.anyres.orig_nx) + "x" + std::to_string(e.anyres.orig_ny);
    }
    return key;
}

static int32_t mtmd_encode_entries(mtmd_context * ctx, const std::vector<const mtmd_input_chunk *> & entries, mtmd_output & output) {
    if (entries.empty()) {
        LOG_ERR("%s: entries is empty\n", __func__);
        return 1;
    }
    if (entries.size() == 1) {
        return mtmd_encode_chunk_impl(ctx, entries.front(), output);
    }
    mtmd::input_chunk_ptr batch_chunk(mtmd_input_chunk_copy(entries[0]));
    if (batch_chunk->tokens_image) {
        auto & b0_f32 = batch_chunk->tokens_image->batch_f32;
        for (size_t ic = 1; ic < entries.size(); ic++) {
            auto & chunk = entries[ic];
            GGML_ASSERT(chunk->tokens_image);
            auto b1_f32 = chunk->tokens_image->batch_f32.clone();
            for (size_t i = 0; i < b1_f32.entries.size(); i++) {
                b0_f32.entries.push_back(std::move(b1_f32.entries[i]));
            }
        }
    } else if (batch_chunk->tokens_audio) {
        auto & b0_f32 = batch_chunk->tokens_audio->batch_f32;
        for (size_t ic = 1; ic < entries.size(); ic++) {
            auto & chunk = entries[ic];
            GGML_ASSERT(chunk->tokens_audio);
            auto b1_f32 = chunk->tokens_audio->batch_f32.clone();
            for (size_t i = 0; i < b1_f32.entries.size(); i++) {
                b0_f32.entries.push_back(std::move(b1_f32.entries[i]));
            }
        }
    } else {
        LOG_ERR("%s: unsupported chunk type\n", __func__);
        return 1;
    }
    LOG_DBG("%s: encoding batch with %zu entries and total %zu tokens\n",
            __func__, entries.size(), mtmd_input_chunk_get_n_tokens(batch_chunk.get()));
    return mtmd_encode_chunk_impl(ctx, batch_chunk.get(), output);
}

static int32_t mtmd_batch_encode_impl(mtmd_batch * batch) {
    if (batch->entries.empty()) {
        LOG_ERR("%s: batch is empty\n", __func__);
        return 1;
    }
    for (const auto * chunk : batch->entries) {
        if (chunk->is_placeholder()) {
            LOG_ERR("%s: chunk is placeholder\n", __func__);
            return 1;
        }
    }
    auto & cache = batch->ctx->embd_cache;
    if (!cache.enabled() || batch->entries.front()->type != MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        return mtmd_encode_entries(batch->ctx, batch->entries, batch->output);
    }

    const size_t n_embd = static_cast<size_t>(batch->ctx->n_embd_out());
    const size_t max_elems = cache.limit / sizeof(float);
    std::vector<const std::vector<float> *> hits(batch->entries.size(), nullptr);
    std::vector<const mtmd_input_chunk *> misses;
    std::vector<std::string> miss_keys;
    size_t n_hit = 0;
    size_t n_miss = 0;
    bool has_storable_miss = false;

    for (size_t i = 0; i < batch->entries.size(); i++) {
        std::string key = mtmd_embd_cache_key(batch->ctx, batch->entries[i]);
        if (key.empty()) {
            misses.push_back(batch->entries[i]);
            miss_keys.push_back(std::move(key));
            n_miss++;
            continue;
        }
        const size_t expected = mtmd_input_chunk_get_n_tokens(batch->entries[i]) * n_embd;
        const std::vector<float> * hit = cache.get(key);
        if (hit && hit->size() == expected) {
            hits[i] = hit;
            n_hit++;
        } else {
            if (hit) {
                cache.erase(key);
            }
            if (expected > 0 && expected <= max_elems) {
                has_storable_miss = true;
            }
            misses.push_back(batch->entries[i]);
            miss_keys.push_back(std::move(key));
            n_miss++;
        }
    }

    if (n_hit == 0 && !has_storable_miss) {
        return mtmd_encode_entries(batch->ctx, batch->entries, batch->output);
    }

    cache.n_hit += n_hit;
    cache.n_miss += n_miss;

    if (misses.empty()) {
        size_t total = 0;
        for (const auto * hit : hits) {
            total += hit->size();
        }
        batch->output.release_buffer();
        batch->output.host.clear();
        batch->output.host.reserve(total);
        for (const auto * hit : hits) {
            batch->output.host.insert(batch->output.host.end(), hit->begin(), hit->end());
        }
        batch->output.n_elements = batch->output.host.size();
        LOG_DBG("%s: image embedding cache: %zu hit, %zu miss, %.1f MiB used (total hits %zu, misses %zu)\n",
                __func__, n_hit, n_miss, cache.size / (1024.0 * 1024.0), cache.n_hit, cache.n_miss);
        return 0;
    }

    size_t expected_miss_values = 0;
    for (const auto * miss : misses) {
        expected_miss_values += mtmd_input_chunk_get_n_tokens(miss) * n_embd;
    }

    if (n_hit == 0) {
        int32_t res = mtmd_encode_entries(batch->ctx, batch->entries, batch->output);
        if (res != 0) {
            return res;
        }
        float * out_data = batch->output.data();
        if (!out_data || batch->output.host.size() != expected_miss_values) {
            LOG_WRN("%s: image embedding cache: unexpected encoder output size (%zu vs %zu), skipping cache store\n",
                    __func__, batch->output.host.size(), expected_miss_values);
            return 0;
        }
        size_t offset = 0;
        for (size_t j = 0; j < misses.size(); j++) {
            const size_t n = mtmd_input_chunk_get_n_tokens(misses[j]) * n_embd;
            if (!miss_keys[j].empty() && n > 0 && n <= max_elems) {
                cache.put(miss_keys[j], std::vector<float>(out_data + offset, out_data + offset + n));
            }
            offset += n;
        }
        LOG_DBG("%s: image embedding cache: %zu hit, %zu miss, %.1f MiB used (total hits %zu, misses %zu)\n",
                __func__, n_hit, n_miss, cache.size / (1024.0 * 1024.0), cache.n_hit, cache.n_miss);
        return 0;
    }

    mtmd_output miss_output;
    int32_t res = mtmd_encode_entries(batch->ctx, misses, miss_output);
    if (res != 0) {
        return res;
    }
    float * miss_data = miss_output.data();
    if (!miss_data || miss_output.host.size() != expected_miss_values) {
        LOG_WRN("%s: image embedding cache: unexpected encoder output size (%zu vs %zu), encoding uncached\n",
                __func__, miss_output.host.size(), expected_miss_values);
        miss_output.release_buffer();
        return mtmd_encode_entries(batch->ctx, batch->entries, batch->output);
    }

    size_t total = expected_miss_values;
    for (const auto * h : hits) {
        if (h) {
            total += h->size();
        }
    }
    batch->output.release_buffer();
    batch->output.host.clear();
    batch->output.host.reserve(total);

    size_t miss_offset = 0;
    size_t miss_j = 0;
    std::vector<std::pair<std::string, std::vector<float>>> to_cache;
    to_cache.reserve(misses.size());
    for (size_t i = 0; i < batch->entries.size(); i++) {
        if (hits[i]) {
            batch->output.host.insert(batch->output.host.end(), hits[i]->begin(), hits[i]->end());
        } else {
            const size_t n = mtmd_input_chunk_get_n_tokens(batch->entries[i]) * n_embd;
            batch->output.host.insert(batch->output.host.end(), miss_data + miss_offset, miss_data + miss_offset + n);
            if (!miss_keys[miss_j].empty() && n > 0 && n <= max_elems) {
                to_cache.emplace_back(std::move(miss_keys[miss_j]), std::vector<float>(miss_data + miss_offset, miss_data + miss_offset + n));
            }
            miss_offset += n;
            miss_j++;
        }
    }
    batch->output.n_elements = batch->output.host.size();
    for (auto & entry : to_cache) {
        cache.put(entry.first, std::move(entry.second));
    }
    LOG_DBG("%s: image embedding cache: %zu hit, %zu miss, %.1f MiB used (total hits %zu, misses %zu)\n",
            __func__, n_hit, n_miss, cache.size / (1024.0 * 1024.0), cache.n_hit, cache.n_miss);
    return 0;
}

int32_t mtmd_batch_encode(mtmd_batch * batch) {
    std::lock_guard<std::mutex> lock(batch->ctx->compute_mutex);
    batch->encoded = false;
    try {
        const int32_t ret = mtmd_batch_encode_impl(batch);
        batch->encoded = ret == 0;
        return ret;
    } catch (const std::exception & e) {
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return 1;
    }
}

float * mtmd_batch_get_output_embd(mtmd_batch * batch, const mtmd_input_chunk * chunk) {
    const int32_t offset = batch->output_offset(chunk);
    if (offset < 0) {
        return nullptr;
    }
    float * data = batch->output.data();
    const size_t width = batch->ctx->n_embd_out();
    return (offset + mtmd_input_chunk_get_n_tokens(chunk))*width <= batch->output.host.size() ? data + offset*width : nullptr;
}

bool mtmd_decode_use_non_causal(const mtmd_context * ctx, const mtmd_input_chunk * chunk) {
    auto proj_type = ctx->proj_type_v();
    if (chunk && chunk->type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        proj_type = ctx->proj_type_a();
    }
    switch (proj_type) {
        case PROJECTOR_TYPE_GEMMA4V:
            {
                // E2B (n_embd = 1536) and E4B (n_embd = 2560) always use causal
                // note: use mmproj n_embd, because text model may not be provided (e.g. mtmd_get_memory_usage)
                const int n_embd = ctx->ctx_v->model.n_mmproj_embd();
                return n_embd != 1536 && n_embd != 2560;
            }
        case PROJECTOR_TYPE_GEMMA4UV:
        case PROJECTOR_TYPE_GEMMA3:
        case PROJECTOR_TYPE_SENSENOVA_U1:
        case PROJECTOR_TYPE_DEEPSEEK4V:
            return true;
        default:
            return false;
    }
}

bool mtmd_decode_use_mrope(const mtmd_context * ctx) {
    return ctx->pos_type == MTMD_POS_TYPE_MROPE;
}

bool mtmd_support_vision(const mtmd_context * ctx) {
    return ctx->ctx_v != nullptr;
}

bool mtmd_support_audio(const mtmd_context * ctx) {
    return ctx->ctx_a != nullptr;
}

int mtmd_get_audio_sample_rate(const mtmd_context * ctx) {
    if (!ctx->ctx_a) {
        return -1;
    }
    return ctx->ctx_a->model.hparams.audio_sample_rate;
}

mtmd_video_config mtmd_video_config_init(mtmd_video_template tmpl, const mtmd_image_preprocessor * preproc,
                                         int32_t src_width, int32_t src_height,
                                         int32_t src_n_frames, float src_fps) {
    mtmd_video_config cfg{tmpl, 0.0f, 0, 0, 0};
    if (tmpl == MTMD_VIDEO_TEMPLATE_DEFAULT) {
        return cfg;
    }

    // matches Qwen3VLVideoProcessor and Lfm3VlVideoProcessor: 2 fps sampling with a [4, 768] frame clamp
    // LFM3-Omni samples at most 384 frames and hears the soundtrack
    cfg.fps = 2.0f;
    if (src_n_frames <= 0 || src_fps <= 0.0f) {
        return cfg;
    }

    if (tmpl == MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER) {
        const int32_t max_frames = (preproc && preproc->get_video_max_frames() > 0)
                                 ? preproc->get_video_max_frames() : 600;
        int32_t n = (int32_t)((double) src_n_frames * (double) cfg.fps / (double) src_fps);
        n = std::min(n, std::min(max_frames, src_n_frames));
        n = std::max(2, (n / 2) * 2);
        cfg.n_frames = std::min(n, src_n_frames);
        // Leave frame_width/height = 0 so ffmpeg emits raw RGB24 and preprocess_video_frame applies exact Lanczos
        return cfg;
    }

    int32_t n = (int32_t)((double) src_n_frames / src_fps * cfg.fps);
    // a model may sample fewer frames than its processor (e.g. vllm-d3: 32)
    int32_t max_frames = tmpl == MTMD_VIDEO_TEMPLATE_LFM3_OMNI ? 384 : 768;
    if (preproc && preproc->get_video_max_frames() > 0) {
        max_frames = std::min(max_frames, preproc->get_video_max_frames());
    }
    n = std::clamp(n, 4, std::max(4, max_frames));
    n = std::min(n, src_n_frames);
    cfg.n_frames = n;

    mtmd_image_size size;
    if (preproc && preproc->get_video_frame_size(n, src_width, src_height, size)) {
        cfg.frame_width  = size.width;
        cfg.frame_height = size.height;
    }
    return cfg;
}

mtmd_video_config mtmd_get_video_config(const mtmd_context * ctx,
                                        int32_t src_width, int32_t src_height,
                                        int32_t src_n_frames, float src_fps) {
    mtmd_video_template tmpl = MTMD_VIDEO_TEMPLATE_DEFAULT;
    switch (ctx->ctx_v ? ctx->ctx_v->model.proj_type : PROJECTOR_TYPE_UNKNOWN) {
        case PROJECTOR_TYPE_LFM3VL:
            tmpl = ctx->video_has_soundtrack() ? MTMD_VIDEO_TEMPLATE_LFM3_OMNI : MTMD_VIDEO_TEMPLATE_LFM3;
            break;
        case PROJECTOR_TYPE_QWEN3VL:
            tmpl = MTMD_VIDEO_TEMPLATE_QWEN3VL;
            break;
        case PROJECTOR_TYPE_MUSE_GLIMMER:
        case PROJECTOR_TYPE_MUSE_GLIMMER_1_5:
            tmpl = MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER;
            break;
        default:
            break;
    }
    return mtmd_video_config_init(tmpl, ctx->image_preproc.get(), src_width, src_height, src_n_frames, src_fps);
}

const char * mtmd_get_marker(const mtmd_context * ctx) {
    return ctx->media_marker.c_str();
}

//
// public API functions
//

// mtmd_bitmap

mtmd_bitmap * mtmd_bitmap_init(uint32_t nx,
                               uint32_t ny,
                               const unsigned char * data) {
    mtmd_bitmap * bitmap = new mtmd_bitmap(data, nx, ny);
    return bitmap;
}

mtmd_bitmap * mtmd_bitmap_init_from_audio(size_t n_samples,
                                          const float * data) {
    mtmd_bitmap * bitmap = new mtmd_bitmap((const unsigned char *)data, n_samples);
    GGML_ASSERT(bitmap->is_audio);
    if (!bitmap->is_placeholder()) {
        GGML_ASSERT(bitmap->get_ro_buf().size() == n_samples * sizeof(float));
    }
    return bitmap;
}

uint32_t mtmd_bitmap_get_nx(const mtmd_bitmap * bitmap) {
    return bitmap->nx;
}

uint32_t mtmd_bitmap_get_ny(const mtmd_bitmap * bitmap) {
    return bitmap->ny;
}

const unsigned char * mtmd_bitmap_get_data(const mtmd_bitmap * bitmap) {
    if (bitmap->is_placeholder()) {
        return nullptr;
    }
    return bitmap->get_ro_buf().data();
}

size_t mtmd_bitmap_get_n_bytes(const mtmd_bitmap * bitmap) {
    if (bitmap->is_placeholder()) {
        return 0;
    }
    return bitmap->get_ro_buf().size();
}

bool mtmd_bitmap_is_audio(const mtmd_bitmap * bitmap) {
    return bitmap->is_audio;
}

bool mtmd_bitmap_is_voice(const mtmd_bitmap * bitmap) {
    return bitmap->is_voice;
}

const char * mtmd_bitmap_get_id(const mtmd_bitmap * bitmap) {
    return bitmap->id.c_str();
}

void mtmd_bitmap_set_id(mtmd_bitmap * bitmap, const char * id) {
    if (id) {
        bitmap->id = std::string(id);
    } else {
        bitmap->id.clear();
    }
}

void mtmd_bitmap_set_mergeable(mtmd_bitmap * bitmap, bool mergeable) {
    bitmap->mergeable = mergeable;
}

void mtmd_bitmap_set_is_video(mtmd_bitmap * bitmap, bool is_video) {
    bitmap->is_video = is_video;
}

void mtmd_bitmap_set_transcript(mtmd_bitmap * bitmap, const char * transcript) {
    if (transcript) {
        bitmap->transcript = std::string(transcript);
    } else {
        bitmap->transcript.clear();
    }
}

mtmd_bitmap * mtmd_bitmap_init_lazy(const mtmd_context * ctx,
                                    const char * id,
                                    void * user_data,
                                    mtmd_bitmap_lazy_callback callback) {
    GGML_UNUSED(ctx); // reserved for future use
    mtmd_bitmap * bitmap = new mtmd_bitmap(nullptr, 0, 0);
    bitmap->lazy_callback = callback;
    bitmap->lazy_user_data = user_data;
    mtmd_bitmap_set_id(bitmap, id);
    return bitmap;
}

void mtmd_bitmap_free(mtmd_bitmap * bitmap) {
    if (bitmap) {
        delete bitmap;
    }
}

// mtmd_input_chunks

mtmd_input_chunks * mtmd_input_chunks_init() {
    return new mtmd_input_chunks;
}

size_t mtmd_input_chunks_size(const mtmd_input_chunks * chunks) {
    return chunks->entries.size();
}

const mtmd_input_chunk * mtmd_input_chunks_get(const mtmd_input_chunks * chunks, size_t idx) {
    if (idx >= chunks->entries.size()) {
        return nullptr;
    }
    return &chunks->entries[idx];
}

void mtmd_input_chunks_free(mtmd_input_chunks * chunks) {
    if (chunks) {
        delete chunks;
    }
}

// mtmd_input_chunk

enum mtmd_input_chunk_type mtmd_input_chunk_get_type(const mtmd_input_chunk * chunk) {
    return chunk->type;
}

const llama_token * mtmd_input_chunk_get_tokens_text(const mtmd_input_chunk * chunk, size_t * n_tokens_output) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        *n_tokens_output = chunk->tokens_text.size();
        return chunk->tokens_text.data();
    }
    *n_tokens_output = 0;
    return nullptr;
}

const mtmd_image_tokens * mtmd_input_chunk_get_tokens_image(const mtmd_input_chunk * chunk) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        return chunk->tokens_image.get();
    }
    return nullptr;
}

size_t mtmd_input_chunk_get_n_tokens(const mtmd_input_chunk * chunk) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        return chunk->tokens_text.size();
    } else if (chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        return mtmd_image_tokens_get_n_tokens(chunk->tokens_image.get());
    } else if (chunk->type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        return chunk->tokens_audio->n_tokens;
    } else {
        GGML_ABORT("invalid chunk type");
    }
}

llama_pos mtmd_input_chunk_get_n_pos(const mtmd_input_chunk * chunk) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
        return chunk->tokens_text.size();
    } else if (chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        return mtmd_image_tokens_get_n_pos(chunk->tokens_image.get());
    } else if (chunk->type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        return chunk->tokens_audio->n_tokens;
    } else {
        GGML_ABORT("invalid chunk type");
    }
}

const char * mtmd_input_chunk_get_id(const mtmd_input_chunk * chunk) {
    if (chunk->type == MTMD_INPUT_CHUNK_TYPE_IMAGE) {
        return chunk->tokens_image->id.c_str();
    } else if (chunk->type == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
        return chunk->tokens_audio->id.c_str();
    }
    return nullptr;
}

mtmd_input_chunk * mtmd_input_chunk_copy(const mtmd_input_chunk * chunk) {
    mtmd_input_chunk * copy = new mtmd_input_chunk{
        chunk->type,
        chunk->tokens_text,
        nullptr,
        nullptr,
    };
    if (chunk->tokens_image) {
        // copy the image tokens
        copy->tokens_image = mtmd_image_tokens_ptr(new mtmd_image_tokens());
        *copy->tokens_image = chunk->tokens_image->clone();
    }
    if (chunk->tokens_audio) {
        // copy the audio tokens
        copy->tokens_audio = mtmd_audio_tokens_ptr(new mtmd_audio_tokens());
        *copy->tokens_audio = chunk->tokens_audio->clone();
    }
    return copy;
}

void mtmd_input_chunk_free(mtmd_input_chunk * chunk) {
    if (chunk) {
        delete chunk;
    }
}

// returns 0 on success
static int32_t mtmd_input_chunk_save_impl(const mtmd_input_chunk * chunk, std::vector<char> & out_buf) {
    try {
        mtmd_serialization ser(MTMD_SERIALIZATION_VERSION);
        chunk->serialize(ser);
        out_buf = std::move(ser.data);
        return 0;
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
        return -1;
    }
}

mtmd_input_chunk * mtmd_input_chunk_get_placeholder(const mtmd_input_chunk * chunk) {
    // this is hacky, but still faster than copy the whole batch data
    std::vector<char> buf;
    if (mtmd_input_chunk_save_impl(chunk, buf) != 0) {
        return nullptr;
    }
    return mtmd_input_chunk_load(buf.data(), buf.size());
}

int32_t mtmd_input_chunk_save(const mtmd_input_chunk * chunk, char * out_buf, size_t out_len, size_t * expected_out_len) {
    std::vector<char> buf;
    if (mtmd_input_chunk_save_impl(chunk, buf) != 0) {
        return -1;
    }
    if (expected_out_len) {
        *expected_out_len = buf.size();
    }
    if (!out_buf) {
        // caller is only querying the required size
        return 0;
    }
    if (out_len < buf.size()) {
        LOG_ERR("%s: out_buf is too small, need %zu bytes, got %zu\n", __func__, buf.size(), out_len);
        return -1;
    }
    std::memcpy(out_buf, buf.data(), buf.size());
    return 0;
}

mtmd_input_chunk * mtmd_input_chunk_load(const char * buf, size_t len) {
    try {
        mtmd_serialization ser(MTMD_SERIALIZATION_VERSION, buf, len);
        mtmd::input_chunk_ptr chunk(new mtmd_input_chunk());
        chunk->deserialize(ser);
        return chunk.release();
    } catch (const std::exception & e) {
        LOG_ERR("%s: %s\n", __func__, e.what());
        return nullptr;
    }
}

// mtmd_image_tokens

size_t mtmd_image_tokens_get_n_tokens(const mtmd_image_tokens * image_tokens) {
    return image_tokens->n_tokens();
}

size_t mtmd_image_tokens_get_nx(const mtmd_image_tokens * image_tokens) {
    return image_tokens->output_nx();
}

size_t mtmd_image_tokens_get_ny(const mtmd_image_tokens * image_tokens) {
    return image_tokens->output_ny();
}

// map a tile coordinate onto the canvas like the reference: round(linspace(0, span - 1, n)), round() breaks ties to even, matching nearbyint
static uint32_t mtmd_canvas_scale(uint32_t index, uint32_t n, uint32_t span) {
    if (n <= 1 || span <= 1) {
        return 0;
    }
    const double v = (double) index * (double) (span - 1) / (double) (n - 1);
    return std::min((uint32_t) std::nearbyint(v), span - 1);
}

// MTMD_POS_TYPE_CANVAS: canvas size (width, height) in tokens, the grid of slices, or the overview alone
static std::pair<uint32_t, uint32_t> mtmd_canvas_size(const mtmd_image_tokens * image_tokens) {
    const auto & grid = image_tokens->batch_f32.entries[0].anyres;
    if (grid.is_tiled()) {
        return {
            (uint32_t) grid.grid_x * image_tokens->nx,
            (uint32_t) grid.grid_y * image_tokens->ny,
        };
    }
    return { image_tokens->nx, image_tokens->ny };
}

// The overview samples the whole canvas. A crop is its own row and column, shifted by the crop's top-left.
static std::pair<uint32_t, uint32_t> mtmd_canvas_coord(const mtmd_image_tokens * image_tokens, size_t entry, uint32_t row, uint32_t col) {
    if (entry == 0) {
        const auto [width, height] = mtmd_canvas_size(image_tokens);
        const auto [gw, gh] = image_tokens->canvas_tile_grid(0);
        return {
            mtmd_canvas_scale(row, gh, height),
            mtmd_canvas_scale(col, gw, width),
        };
    }
    const auto & grid = image_tokens->batch_f32.entries[0].anyres;
    const uint32_t n_col = (uint32_t) grid.grid_x;
    const uint32_t crop = (uint32_t) entry - 1;
    return {
        (crop / n_col) * image_tokens->ny + row,
        (crop % n_col) * image_tokens->nx + col,
    };
}

// MTMD_POS_TYPE_CANVAS: every tile shares the <image> token before the chunk as origin
// the overview is stretched over the whole canvas, each slice fills its own cell; slot z is that origin
// slot t is the KV cache position: a token keeps the previous t when it comes later on the canvas, otherwise it takes the next t
static mtmd_decoder_pos mtmd_canvas_decoder_pos(const mtmd_image_tokens * image_tokens, llama_pos pos_0, size_t index) {
    const auto & entries = image_tokens->batch_f32.entries;
    const uint32_t origin = (uint32_t) (pos_0 - 1);
    const uint32_t nx = image_tokens->nx;
    const uint32_t ny = image_tokens->ny;
    const auto [canvas_w, canvas_h] = mtmd_canvas_size(image_tokens);
    const uint32_t n_col = (uint32_t) entries[0].anyres.grid_x;
    uint32_t t = (uint32_t) pos_0;
    bool seen = false;
    uint32_t prev_h = 0;
    uint32_t prev_w = 0;
    auto advance = [&](uint32_t h, uint32_t w) {
        if (seen && (h < prev_h || (h == prev_h && w <= prev_w))) {
            t++;
        }
        seen = true;
        prev_h = h;
        prev_w = w;
    };

    auto at = [&](uint32_t h, uint32_t w) {
        mtmd_decoder_pos pos;
        pos.t = t;
        pos.x = origin + w;
        pos.y = origin + h;
        pos.z = origin;
        return pos;
    };

    for (size_t entry = 0; entry < entries.size(); ++entry) {
        const auto [gw, gh] = image_tokens->canvas_tile_grid(entry);
        const size_t n_content = (size_t) gw * (size_t) gh;
        const auto [h0, w0] = mtmd_canvas_coord(image_tokens, entry, 0, 0);
        const auto [h1, w1] = mtmd_canvas_coord(image_tokens, entry, gh - 1, gw - 1);
        // Cells of a crop increase strictly in (h, w) and share the first cell's t.
        // An overview only stays non-decreasing: a very wide or tall image can put two tokens on the same (h, w).
        // The following marker is compared against the last cell.
        advance(h0, w0);
        if (index < n_content) {
            const auto [h, w] = mtmd_canvas_coord(image_tokens, entry, (uint32_t) (index / gw), (uint32_t) (index % gw));
            return at(h, w);
        }
        prev_h = h1;
        prev_w = w1;
        index -= n_content;

        const auto & markers = mtmd_suffix_rows(entries[entry].suffix_type);
        for (size_t j = 0; j < markers.size(); ++j) {
            std::pair<uint32_t, uint32_t> cell;
            if (markers[j] == 0) {
                // </image>, one past the far corner
                cell = { canvas_h, canvas_w };
            } else if (markers[j] == 1) {
                // <slice>, top-left of the next crop
                GGML_ASSERT(n_col > 0);
                cell = { ((uint32_t) entry / n_col) * ny, ((uint32_t) entry % n_col) * nx };
            } else if (markers[j] == 2) {
                // </slice>, last cell of this crop
                cell = mtmd_canvas_coord(image_tokens, entry, gh - 1, gw - 1);
            } else if (markers[j] == 3) {
                // "\n", just past the right edge of this row of crops
                GGML_ASSERT(n_col > 0 && entry > 0);
                cell = { (((uint32_t) entry - 1) / n_col + 1) * ny - 1, n_col * nx };
            } else {
                GGML_ABORT("invalid canvas marker");
            }
            const auto [h, w] = cell;
            advance(h, w);
            if (index == j) {
                return at(h, w);
            }
        }
        index -= markers.size();
    }
    GGML_ABORT("token index out of range");
}

mtmd_decoder_pos mtmd_image_tokens_get_decoder_pos(const mtmd_image_tokens * image_tokens, llama_pos pos_0, size_t i) {
    mtmd_decoder_pos pos;
    switch (image_tokens->pos) {
        case MTMD_POS_TYPE_MROPE:
            {
                pos.t = pos_0;
                pos.x = pos_0 + (i % image_tokens->nx);
                pos.y = pos_0 + (i / image_tokens->nx);
                pos.z = 0; // unused for now
            } break;
        case MTMD_POS_TYPE_NORMAL:
            {
                pos.t = pos_0 + i;
                pos.x = pos_0 + i;
                pos.y = pos_0 + i;
                pos.z = pos_0 + i;
            } break;
        case MTMD_POS_TYPE_SENSENOVA_U1:
            {
                pos.t = pos_0;
                pos.x = i % image_tokens->nx;
                pos.y = i / image_tokens->nx;
                pos.z = 0;
            } break;
        case MTMD_POS_TYPE_HUNYUANVL:
            {
                // HunyuanVL layout: [BOI] [row0 tokens + newline] ... [row(ny-1) tokens + newline] [EOI]
                // Total = 1 + ny*(nx+1) + 1. BOI and EOI use sequential positions in every dim;
                // content and row-newline tokens use (row, col) with XD-RoPE dim-3 = image_idx.
                const uint32_t nx      = image_tokens->nx;
                const uint32_t n_total = image_tokens->n_tokens();
                if (i == 0) {
                    // BOI
                    pos.t = pos_0 + i;
                    pos.x = pos_0 + i;
                    pos.y = pos_0 + i;
                    pos.z = pos_0 + i;
                } else if (i == n_total - 1) {
                    // EOI
                    pos.t = pos_0 + i;
                    pos.x = pos_0 + i;
                    pos.y = pos_0 + i;
                    pos.z = pos_0 + i;
                } else {
                    // content token at (row, col), or the trailing newline of a row (col == nx)
                    //   section 0 = sequential, section 1 = w(col), section 2 = h(row), section 3 = image_count.
                    // set_position_mrope_2d writes .y -> section 1 and .x -> section 2
                    const uint32_t offset = (uint32_t)i - 1;
                    const uint32_t row    = offset / (nx + 1);
                    const uint32_t col    = offset % (nx + 1);
                    pos.t = pos_0 + i;
                    pos.x = row;
                    pos.y = col;
                    pos.z = image_tokens->image_idx;
                }
            } break;
        case MTMD_POS_TYPE_CANVAS:
            {
                pos = mtmd_canvas_decoder_pos(image_tokens, pos_0, i);
            } break;
        default:
            GGML_ABORT("invalid position type");
    }
    return pos;
}

const char * mtmd_image_tokens_get_id(const mtmd_image_tokens * image_tokens) {
    return image_tokens->id.c_str();
}

llama_pos mtmd_image_tokens_get_n_pos(const mtmd_image_tokens * image_tokens) {
    switch (image_tokens->pos) {
        case MTMD_POS_TYPE_MROPE:
            return std::max(image_tokens->nx, image_tokens->ny);
        case MTMD_POS_TYPE_NORMAL:
            return image_tokens->n_tokens();
        case MTMD_POS_TYPE_SENSENOVA_U1:
            return 1;
        case MTMD_POS_TYPE_HUNYUANVL:
            // HunyuanVL: the sequential (dim-0) position advances by the full token count
            // (includes BOI/EOI and row newline tokens), not by max(nx, ny)
            return image_tokens->n_tokens();
        case MTMD_POS_TYPE_CANVAS:
            {
                // Text starts at origin + max(height, width) + 1. pos_0 == 1 puts the origin at 0, so the span is that max.
                // Markers on a 1x1 crop walk t past the canvas. Text then starts one position after that t.
                const auto [canvas_w, canvas_h] = mtmd_canvas_size(image_tokens);
                const llama_pos n_canvas = std::max(canvas_w, canvas_h);
                const llama_pos n_kv = mtmd_canvas_decoder_pos(image_tokens, 1, image_tokens->n_tokens() - 1).t;
                if (n_kv > n_canvas) {
                    return n_kv;
                }
                return n_canvas;
            }
        default:
            GGML_ABORT("invalid position type");
    }
}

// test function

mtmd_input_chunk * mtmd_test_create_canvas_chunk(int ov_nx, int ov_ny, int n_col, int n_row, int nx, int ny) {
    mtmd_image_preproc_out preproc_out;
    preproc_out.overview.set_size({ ov_nx, ov_ny }, true, false);
    preproc_out.grid_x = n_col;
    preproc_out.grid_y = n_row;
    for (int i = 0; i < n_col * n_row; i++) {
        mtmd_image_f32 slice;
        slice.set_size({ nx, ny }, true, false);
        preproc_out.entries.push_back(std::move(slice));
    }
    const bool has_slices = n_col * n_row > 0;

    // create a canvas chunk
    mtmd_image_tokens_ptr image_tokens(new mtmd_image_tokens);
    mtmd_canvas_fill_tokens(*image_tokens, std::move(preproc_out),
                            has_slices ? (uint32_t) nx : (uint32_t) ov_nx,
                            has_slices ? (uint32_t) ny : (uint32_t) ov_ny);
    return new mtmd_input_chunk{
        MTMD_INPUT_CHUNK_TYPE_IMAGE,
        {}, // text tokens
        std::move(image_tokens),
        nullptr, // audio tokens
    };
}

mtmd_input_chunks * mtmd_test_create_input_chunks() {
    mtmd_input_chunks * chunks = mtmd_input_chunks_init();
    if (!chunks) {
        return nullptr;
    }

    // create a text chunk
    std::vector<llama_token> tokens_text = { 1, 2, 3, 4, 5 };
    mtmd_input_chunk chunk_text{
        MTMD_INPUT_CHUNK_TYPE_TEXT,
        std::move(tokens_text),
        nullptr, // image tokens
        nullptr, // audio tokens
    };
    chunks->entries.emplace_back(std::move(chunk_text));

    // create an image chunk
    mtmd_image_tokens_ptr image_tokens(new mtmd_image_tokens);
    image_tokens->nx = 4;
    image_tokens->ny = 4;
    image_tokens->batch_f32.entries.resize(16);
    image_tokens->id = "image_1";
    mtmd_input_chunk chunk_image{
        MTMD_INPUT_CHUNK_TYPE_IMAGE,
        {}, // text tokens
        std::move(image_tokens),
        nullptr, // audio tokens
    };
    chunks->entries.emplace_back(std::move(chunk_image));

    return chunks;
}

struct mtmd_logger_state g_logger_state = {mtmd_log_callback_default, NULL};

void mtmd_log_set(ggml_log_callback log_callback, void * user_data) {
    g_logger_state.log_callback = log_callback ? log_callback : mtmd_log_callback_default;
    g_logger_state.log_callback_user_data = user_data;
}

struct mtmd_caps mtmd_get_cap_from_file(const char * fname) {
    try {
        auto tmp = mtmd_model_get_caps(fname);
        mtmd_caps cap;
        cap.inp_audio  = tmp.has_audio;
        cap.inp_vision = tmp.has_vision;
        cap.gen_audio  = tmp.has_gen_audio;
        return cap;
    } catch (const std::exception & e) {
        LOG_ERR("%s: failed to get capabilities from file '%s': %s\n", __func__, fname, e.what());
        return mtmd_caps{ false, false, false };
    }
}

//
// Debugging API (NOT intended for public use)
//

static void mtmd_debug_encode_impl(mtmd_context * ctx, mtmd_subcontext * sctx, mtmd_image_f32 & image) {
    sctx->debug_output_embeddings = true;
    int n_mmproj_embd = sctx->model.n_mmproj_embd();
    int n_tokens = sctx->model.n_output_tokens(&image);
    std::vector<float> embd_output(n_tokens * n_mmproj_embd, 0.0f);
    bool ok = sctx->encode_image(ctx->n_threads,
        &image,
        embd_output);
    if (!ok) {
        LOG_ERR("%s: failed to encode image\n", __func__);
    }
}

void mtmd_debug_encode_image(mtmd_context * ctx, const std::vector<std::vector<float>> & image) {
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    if (!ctx->ctx_v) {
        LOG_ERR("%s: model does not support vision input\n", __func__);
        return;
    }
    const int img_sz = (int)image.size();
    std::vector<float> img_buf;
    img_buf.reserve(img_sz * img_sz);
    for (const auto & row : image) {
        img_buf.insert(img_buf.end(), row.begin(), row.end());
    }
    mtmd_image_f32 inp_image;
    inp_image.set_size({img_sz, img_sz}, false, false);
    inp_image.cpy_buf(img_buf);
    LOG_INF("%s: created input image with nx=%d, ny=%d\n", __func__, img_sz, img_sz);
    mtmd_debug_encode_impl(ctx, ctx->ctx_v.get(), inp_image);
}

void mtmd_debug_encode_audio(mtmd_context * ctx, const std::vector<float> & input) {
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    if (!ctx->ctx_a) {
        LOG_ERR("%s: model does not support audio input\n", __func__);
        return;
    }
    int n_mel = ctx->ctx_a->model.hparams.n_mel_bins;
    const int audio_nx = (int)input.size();
    std::vector<float> audio_buf(audio_nx * n_mel);
    for (int i = 0; i < audio_nx; i++) {
        for (int j = 0; j < n_mel; j++) {
            audio_buf[j * audio_nx + i] = input[i];
        }
    }
    mtmd_image_f32 inp_audio;
    inp_audio.set_size({audio_nx, n_mel}, false, true);
    inp_audio.cpy_buf(audio_buf);
    LOG_INF("%s: created input audio with nx=%d, ny=%d\n", __func__, audio_nx, n_mel);
    mtmd_debug_encode_impl(ctx, ctx->ctx_a.get(), inp_audio);
}

void mtmd_debug_preprocess_image(mtmd_context * ctx, const std::vector<uint8_t> & rgb_values, int nx, int ny) {
    if (!ctx->ctx_v) {
        LOG_ERR("%s: model does not support vision input\n", __func__);
        return;
    }
    mtmd_image_u8 img_u8;
    img_u8.set_size({nx, ny}, false);
    img_u8.cpy_buf(rgb_values);
    GGML_ASSERT(ctx->image_preproc != nullptr);
    mtmd_image_preproc_out preproc_out = ctx->image_preproc->preprocess(img_u8);

    mtmd_image_f32_batch batch_f32;
    batch_f32.is_audio = false;
    for (auto & entry : preproc_out.entries) {
        batch_f32.entries.push_back(std::move(entry));
    }

    LOG_INF("%s: preprocessed image to batch_f32 with %d entries\n", __func__, (int)batch_f32.entries.size());
    for (size_t i = 0; i < batch_f32.entries.size(); i++) {
        LOG_INF("%s: entry %zu has nx=%d, ny=%d\n", __func__, i, batch_f32.entries[i].nx(), batch_f32.entries[i].ny());
        // TODO: better way to dump entry content?
    }
}

void mtmd_debug_preprocess_audio(mtmd_context * ctx, const std::vector<float> & samples) {
    std::lock_guard<std::mutex> lock(ctx->compute_mutex);
    if (!ctx->ctx_a || !ctx->audio_preproc) {
        LOG_ERR("%s: model does not support audio input\n", __func__);
        return;
    }
    mtmd_audio_preproc_out out = ctx->audio_preproc->preprocess(samples.data(), samples.size());
    if (out.entries.empty() || !ctx->audio_preproc->compute(out)) {
        LOG_ERR("%s: failed to preprocess audio\n", __func__);
        return;
    }
    LOG_INF("%s: preprocessed audio to %zu mel spec chunks\n", __func__, out.entries.size());
    for (size_t i = 0; i < out.entries.size(); i++) {
        const auto & mel = out.entries[i];
        const auto & data = mel.get_ro_buf();
        LOG_INF("%s: mel spec chunk %zu has n_len=%d, n_mel=%d\n", __func__, i, mel.nx(), mel.ny());

        // dump mel entries: data is stored as [n_mel][n_len] (mel-major)
        for (int m = 0; m < mel.ny(); m++) {
            for (int t = 0; t < mel.nx(); t++) {
                LOG_INF("mel[%zu][m=%d][t=%d] = %f\n", i, m, t, data[(size_t) m * mel.nx() + t]);
            }
        }
    }
}

static void stub_log_callback(enum ggml_log_level, const char *, void *) {
    // do nothing
}

int32_t mtmd_get_n_reallocs_unexpected(const mtmd_context * ctx) {
    return ctx->backends->n_reallocs_unexpected;
}

size_t mtmd_get_compute_buffer_size(const mtmd_context * ctx) {
    size_t res = 0;
    for (const auto & [dev, size] : ctx->backends->get_mem_compute()) {
        res += size;
    }
    return res;
}

mtmd_memory_usage mtmd_get_memory_usage(const char * mmproj_fname,
                                        struct mtmd_context_params ctx_params) {
    mtmd::context_ptr ctx;
    auto saved_log_callback = g_logger_state.log_callback;
    auto saved_log_user_data = g_logger_state.log_callback_user_data;

    ctx_params.progress_callback = nullptr;

    try {
        mtmd_log_set(stub_log_callback, nullptr); // suppress logging
        ctx.reset(new mtmd_context(mmproj_fname, nullptr, ctx_params, true));
        mtmd_log_set(saved_log_callback, saved_log_user_data); // restore log callback
        // compute buffers are shared, weights are per model
        std::map<ggml_backend_dev_t, size_t> total_mem = ctx->backends->get_mem_compute();
        if (ctx->backends->output_size) {
            total_mem[ggml_backend_get_device(ctx->backends->backend)] += ctx->backends->output_size;
        }
        for (const auto * m : { ctx->models.v.get(), ctx->models.a.get(), ctx->models.gen_a.get() }) {
            if (m) {
                for (auto & [dev, size] : m->mem_weights) {
                    total_mem[dev] += size;
                }
            }
        }
        mtmd_memory_usage res;
        res.backend_mem_usage = std::move(total_mem);
        res.image_max_tokens  = ctx->ctx_v ? ctx->ctx_v->model.image_max_tokens() : -1;
        res.use_non_causal    = ctx->ctx_v ? mtmd_decode_use_non_causal(ctx.get(), nullptr) : false;
        return res;
    } catch (const std::exception & e) {
        mtmd_log_set(saved_log_callback, saved_log_user_data); // restore log callback
        LOG_ERR("%s: error: %s\n", __func__, e.what());
        return {{}, -1, false};
    }
}

//
// realtime audio input
//

// the model-independent part of a stream, the model-specific part is in the subclasses below
struct mtmd_audio_stream {
    mtmd_context * ctx;
    mtmd_subcontext * sctx;

    // model constants
    int n_mel;
    int hop;
    int n_embd;          // decoder embedding size
    int frames_per_tok;  // mel frames per decoder row
    int samples_per_tok;
    int n_step_mel;      // mel frames per encoder call

    // samples not yet turned into mel frames, buf[0] is at absolute index buf_pos
    std::vector<float> buf;
    int64_t buf_pos   = 0;
    int64_t n_samples = 0; // total samples pushed, including padding
    int64_t n_frames  = 0; // mel frames computed so far

    std::vector<float> mel;     // pending mel frames, frame-major
    std::vector<float> embd;    // pending audio embeddings
    size_t embd_off = 0;        // rows of embd already consumed
    std::vector<float> out;     // rows of the last step

    int64_t n_rows = 0;         // rows produced so far
    int64_t n_rows_done = 0;    // audio rows whose text has been sampled, see mtmd_audio_stream_get_n_rows()
    int64_t n_rows_flushed = 0; // audio rows up to the end of the last flush
    bool pending_flush = false;
    bool ended = false;
    bool seq_start = false;     // the rows of the last step start a new sequence


    virtual ~mtmd_audio_stream() = default;

    // model constants and initial state, false on failure
    virtual bool    init(const mtmd_audio_stream_params & params) = 0;
    virtual int32_t flush(bool end) = 0;
    virtual int32_t step(llama_token last_token) = 0;

    void add_silence(int64_t n) {
        buf.insert(buf.end(), n, 0.0f);
        n_samples += n;
    }
};

// Voxtral Realtime: a row is an audio embedding plus the embedding of the previous token
struct mtmd_audio_stream_voxtral_rt : mtmd_audio_stream {
    mtmd_subctx_enc_state * enc_state = nullptr;

    int n_fft;
    int n_frames_max;    // encoder frames per encode() call
    int n_right_pad;     // silence tokens added by flush()
    float log_mel_max;   // global_log_mel_max in params.json

    std::vector<llama_token> prefix; // text tokens paired with the first rows

    mtmd_audio_cache cache;

    std::vector<float> mel_ctx; // last 2 mel frames, the left context of the conv stem
    std::vector<float> tok_embd;

    ~mtmd_audio_stream_voxtral_rt() override {
        delete enc_state;
    }

    bool    init(const mtmd_audio_stream_params & params) override;
    int32_t flush(bool end) override;
    int32_t step(llama_token last_token) override;
};

// LFM3-Audio: the rows are plain audio embeddings of a chat turn, the model answers after the audio
// live ASR (with a prompt), trained layout: <prompt> [A x 12] text<|text_end|> ... [A x r] <|mixed_end|> text<|text_end|>
// training samples are max 30 s: restart the sequence at a silent chunk after 15 s, always after 30 s; the encoder keeps its state
struct mtmd_audio_stream_lfm3a : mtmd_audio_stream {
    int win; // samples per mel frame
    mtmd_subctx_enc_state * enc_state = nullptr;

    // live ASR
    static constexpr int64_t chunk_rows       = 12;
    static constexpr int32_t max_chunk_tokens = 48; // text tokens per chunk, then the chunk is closed
    static constexpr int32_t max_final_tokens = 96;

    std::vector<llama_token> prompt; // empty: the rows of a chat turn
    llama_token tok_text_end  = LLAMA_TOKEN_NULL;
    llama_token tok_mixed_end = LLAMA_TOKEN_NULL;
    int64_t soft_seq_rows = 0;
    int64_t max_seq_rows  = 0;

    bool    started        = false;
    bool    done           = false; // the text of the final chunk is complete
    bool    in_chunk       = false; // the text of the last chunk is being sampled
    bool    final_chunk    = false;
    bool    chunk_has_text = false;
    int32_t n_chunk_text   = 0;
    int64_t n_chunk_rows   = 0;
    int64_t n_seq_rows     = 0;     // audio rows since the sequence started
    std::vector<llama_token> closing; // the tokens that close the last chunk, they go in before the next one
    std::vector<float> tok_embd;
    // the audio markers of the model (LFM3-Omni), as rows around the audio
    std::vector<float> beg_rows;
    std::vector<float> end_rows;
    bool beg_done = false;
    bool end_done = false;

    ~mtmd_audio_stream_lfm3a() override {
        delete enc_state;
    }

    bool    init(const mtmd_audio_stream_params & params) override;
    int32_t flush(bool end) override;
    int32_t step(llama_token last_token) override;

    bool    add_tokens(const llama_token * tokens, size_t n);
    int32_t step_live(llama_token last_token);
};

// Fish Realtime1 thinker: the rows of a chat turn, the encoder runs on whole 1 s blocks (100 mel frames)
// the rows go out like mtmd_fish_rt_encode(), with <|audio_end|><|audio_start|> between two blocks
struct mtmd_audio_stream_fish_rt : mtmd_audio_stream_lfm3a {
    std::vector<float> sep_rows;

    bool    init(const mtmd_audio_stream_params & params) override;
    int32_t flush(bool end) override;
    int32_t step(llama_token last_token) override;
};

// Moshi family (e.g. Hibiki): full duplex, one row per 80 ms frame of input audio
// row = embeddings of the input codes (the acoustic ones lag by acoustic_delay frames) + the text token sampled from the previous row
// the codes the model generates are added by the caller, see the moshi pipeline of mtmd_helper_gen_audio
struct mtmd_audio_stream_moshi : mtmd_audio_stream {
    static constexpr int acoustic_delay = 2;
    static constexpr int n_frames_max   = 4; // frames per encoder call

    mtmd_subctx_enc_state * enc_state = nullptr;

    int n_q = 0;
    llama_token tok_text_start = LLAMA_TOKEN_NULL;

    std::vector<float> codes_embd; // n_q rows per encoded frame, from frame codes_off
    int64_t codes_off = 0;
    int64_t n_frames_enc = 0;
    std::vector<float> init_embd;  // n_q rows of the initial codes
    std::vector<float> tok_embd;

    ~mtmd_audio_stream_moshi() override {
        delete enc_state;
    }

    bool    init(const mtmd_audio_stream_params & params) override;
    int32_t flush(bool end) override;
    int32_t step(llama_token last_token) override;

    bool encode();
    const float * code_row(int64_t frame, int k) const;
};

// Gemma 4: the encoder is causal
struct mtmd_audio_stream_gemma4a : mtmd_audio_stream {
    mtmd_subctx_enc_state * enc_state = nullptr;

    int n_fft;
    int win;
    int pad_left;
    int64_t seg_len;
    int64_t seg_start = 0; // first sample of the current segment, n_frames counts its frames

    std::vector<float> beg_rows;
    std::vector<float> end_rows;
    bool beg_done = false;
    bool end_done = false;

    ~mtmd_audio_stream_gemma4a() override {
        delete enc_state;
    }

    bool    init(const mtmd_audio_stream_params & params) override;
    int32_t flush(bool end) override;
    int32_t step(llama_token last_token) override;

    int64_t n_seg_frames(int64_t n, bool complete) const;
    bool    compute_mel(int64_t n_seg, bool complete);
    bool    encode(int n);
};

// Higgs Audio: each 4 s chunk is encoded on its own, so a chunk goes out once it is complete
// a flush encodes the partial chunk as a chunk of its own, the reference also cuts chunks at VAD boundaries
struct mtmd_audio_stream_higgs_audio : mtmd_audio_stream {
    int64_t chunk_len = 0; // samples per complete chunk

    std::vector<float> beg_rows;
    std::vector<float> end_rows;
    bool beg_done = false;
    bool end_done = false;

    bool    init(const mtmd_audio_stream_params & params) override;
    int32_t flush(bool end) override;
    int32_t step(llama_token last_token) override;

    int64_t n_chunk_rows(int64_t n) const;
    bool    encode(int64_t n);
};

// VibeVoice-ASR: the encoder is causal, its convs keep their left context in the state
// the reference scales the whole clip to -25 dBFS, here the gain comes from the audio pushed so far (see mtmd_audio_vibevoice_gain)
struct mtmd_audio_stream_vibevoice_asr : mtmd_audio_stream {
    mtmd_subctx_enc_state * enc_state = nullptr;

    int64_t n_step     = 0; // samples per encoder call
    int64_t n_step_max = 0; // largest call, the warmup size
    int64_t n_stat     = 0; // pushed samples counted in sum_sq and peak
    double  sum_sq     = 0.0;
    double  peak       = 0.0;

    std::vector<float> beg_rows;
    std::vector<float> end_rows;
    bool beg_done = false;
    bool end_done = false;

    ~mtmd_audio_stream_vibevoice_asr() override {
        delete enc_state;
    }

    bool    init(const mtmd_audio_stream_params & params) override;
    int32_t flush(bool end) override;
    int32_t step(llama_token last_token) override;

    bool    encode(int64_t n);
};

bool mtmd_support_audio_stream(const mtmd_context * ctx) {
    if (!ctx->ctx_a || !ctx->text_model) {
        return false;
    }
    const projector_type proj = ctx->ctx_a->model.proj_type;
    return proj == PROJECTOR_TYPE_VOXTRAL_RT || proj == PROJECTOR_TYPE_LFM3A || proj == PROJECTOR_TYPE_GEMMA4A ||
           proj == PROJECTOR_TYPE_HIGGS_AUDIO || proj == PROJECTOR_TYPE_VIBEVOICE_ASR || proj == PROJECTOR_TYPE_MOSHI ||
           proj == PROJECTOR_TYPE_FISH_RT_A;
}

mtmd_audio_stream_params mtmd_audio_stream_params_default(void) {
    mtmd_audio_stream_params params;
    params.step_ms  = 320;
    params.prompt   = nullptr;
    params.n_prompt = 0;
    return params;
}

mtmd_audio_stream * mtmd_audio_stream_init(mtmd_context * ctx, mtmd_audio_stream_params params) {
    if (!mtmd_support_audio_stream(ctx)) {
        LOG_ERR("%s: the model does not support streaming audio input\n", __func__);
        return nullptr;
    }
    const mtmd_hparams * hparams = &ctx->ctx_a->model.hparams;

    std::unique_ptr<mtmd_audio_stream> s;
    switch (ctx->ctx_a->model.proj_type) {
        case PROJECTOR_TYPE_VOXTRAL_RT: s = std::make_unique<mtmd_audio_stream_voxtral_rt>(); break;
        case PROJECTOR_TYPE_LFM3A:      s = std::make_unique<mtmd_audio_stream_lfm3a>();      break;
        case PROJECTOR_TYPE_FISH_RT_A:  s = std::make_unique<mtmd_audio_stream_fish_rt>();    break;
        case PROJECTOR_TYPE_GEMMA4A:    s = std::make_unique<mtmd_audio_stream_gemma4a>();    break;
        case PROJECTOR_TYPE_HIGGS_AUDIO:   s = std::make_unique<mtmd_audio_stream_higgs_audio>();   break;
        case PROJECTOR_TYPE_VIBEVOICE_ASR: s = std::make_unique<mtmd_audio_stream_vibevoice_asr>(); break;
        case PROJECTOR_TYPE_MOSHI:         s = std::make_unique<mtmd_audio_stream_moshi>();         break;
        default:                        GGML_ABORT("unsupported projector");
    }
    s->ctx      = ctx;
    s->sctx = ctx->ctx_a.get();
    s->n_mel    = hparams->n_mel_bins;
    s->hop      = hparams->audio_hop_len;
    s->n_embd   = ctx->ctx_a->model.n_mmproj_embd();
    if (s->n_embd != ctx->n_embd_text) {
        LOG_ERR("%s: mmproj embedding size %d does not match the text model (%d)\n", __func__, s->n_embd, ctx->n_embd_text);
        return nullptr;
    }
    if (!s->init(params)) {
        return nullptr;
    }
    return s.release();
}

void mtmd_audio_stream_free(mtmd_audio_stream * stream) {
    delete stream;
}

int32_t mtmd_audio_stream_push(mtmd_audio_stream * s, const float * samples, size_t n_samples) {
    if (s->ended) {
        return 1;
    }
    s->buf.insert(s->buf.end(), samples, samples + n_samples);
    s->n_samples += n_samples;
    return 0;
}

int32_t mtmd_audio_stream_flush(mtmd_audio_stream * s, bool end) {
    if (s->ended) {
        return 1;
    }
    std::lock_guard<std::mutex> lock(s->ctx->compute_mutex);
    return s->flush(end);
}

int32_t mtmd_audio_stream_step(mtmd_audio_stream * s, llama_token last_token) {
    std::lock_guard<std::mutex> lock(s->ctx->compute_mutex);
    return s->step(last_token);
}

const float * mtmd_audio_stream_get_output_embd(const mtmd_audio_stream * s) {
    return s->out.data();
}

bool mtmd_audio_stream_is_seq_start(const mtmd_audio_stream * s) {
    return s->seq_start;
}


// token embeddings of aud_beg / aud_end
static bool mtmd_audio_stream_marker_rows(const mtmd_context * ctx, const std::string & text, std::vector<float> & rows) {
    rows.clear();
    if (text.empty()) {
        return true;
    }
    const llama_vocab * vocab = llama_model_get_vocab(ctx->text_model);
    std::vector<llama_token> tokens(text.size() + 4);
    const int32_t n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), tokens.data(), (int32_t) tokens.size(), false, true);
    if (n <= 0) {
        LOG_ERR("%s: cannot tokenize the audio marker %s\n", __func__, text.c_str());
        return false;
    }
    rows.resize((size_t) n * ctx->n_embd_text);
    return llama_model_get_tok_embd_rows(ctx->text_model, tokens.data(), n, rows.data()) != 0;
}

//
// Voxtral Realtime
//

bool mtmd_audio_stream_voxtral_rt::init(const mtmd_audio_stream_params & params) {
    const mtmd_hparams * hparams = &sctx->model.hparams;
    const llama_vocab * vocab = ctx->vocab;

    n_fft = hparams->audio_n_fft;

    // one decoder row per 80 ms of audio: the conv stem has stride 2, then frames are stacked
    frames_per_tok  = 2 * hparams->proj_stack_factor;
    samples_per_tok = frames_per_tok * hop;
    n_frames_max    = (hparams->warmup_audio_size - 2) / 2;
    log_mel_max     = 1.5f;

    // the encoder works in whole decoder rows
    int n_step = (int) ((int64_t) params.step_ms * hparams->audio_sample_rate / 1000 / hop);
    n_step = std::max(n_step, frames_per_tok);
    n_step = MTMD_ALIGN(n_step, frames_per_tok);
    n_step_mel = std::min(n_step, 2 * n_frames_max);

    if (params.n_prompt > 0) {
        LOG_ERR("%s: Voxtral Realtime takes no prompt\n", __func__);
        return false;
    }

    // prefix: BOS then one pad token per silence token and per delay token
    // the output lags behind the audio by n_delay rows, the text model is conditioned on the same value
    const int n_delay    = llama_model_n_tokens_delay(ctx->text_model);
    const int n_left_pad = 32;
    n_right_pad = n_delay + 1 + 10;
    {
        const std::string pad_str = "[STREAMING_PAD]";
        std::vector<llama_token> pad(8);
        const int n_pad = llama_tokenize(vocab, pad_str.c_str(), pad_str.size(), pad.data(), pad.size(), false, true);
        if (n_pad != 1) {
            LOG_ERR("%s: cannot find the %s token\n", __func__, pad_str.c_str());
            return false;
        }
        prefix.push_back(llama_vocab_bos(vocab));
        prefix.insert(prefix.end(), n_left_pad + n_delay, pad[0]);
    }

    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(hparams->audio_window_len, true);
    cache.fill_mel_filterbank_matrix(n_mel, n_fft, hparams->audio_sample_rate);

    enc_state = sctx->enc_state_init(n_frames_max);
    if (!enc_state) {
        return false;
    }

    // the first mel frame is centered on the first sample, so its window starts before the audio
    buf.assign(n_fft / 2, 0.0f);
    buf_pos = -n_fft / 2;
    mel_ctx.assign(2 * n_mel, 0.0f);

    // silence before the audio
    add_silence((int64_t) n_left_pad * samples_per_tok);

    return true;
}

int32_t mtmd_audio_stream_voxtral_rt::flush(bool end) {
    // align to a whole row, then add the silence the model expects after the audio
    const int64_t n_align = (samples_per_tok - n_samples % samples_per_tok) % samples_per_tok;
    add_silence(n_align + (int64_t) n_right_pad * samples_per_tok);
    // one row per samples_per_tok, the left padding included
    n_rows_flushed = n_samples / samples_per_tok;
    pending_flush = true;
    ended = end;
    return 0;
}

// mel frame k is centered on sample k * hop, with force the samples past the end are taken as silence
static void mtmd_audio_stream_compute_mel(mtmd_audio_stream_voxtral_rt * s, bool force) {
    const int half = s->n_fft / 2;
    std::vector<float> window(s->n_fft);
    std::vector<float> frame(s->n_mel);

    while (true) {
        const int64_t start = s->n_frames * s->hop - half;
        if (start + s->n_fft > s->n_samples && !(force && start + half < s->n_samples)) {
            break;
        }
        for (int j = 0; j < s->n_fft; j++) {
            const int64_t idx = start + j - s->buf_pos;
            window[j] = idx < (int64_t) s->buf.size() ? s->buf[idx] : 0.0f;
        }
        mtmd_audio_log_mel_frame(s->cache, window.data(), s->n_fft, s->n_mel, frame.data());
        for (int m = 0; m < s->n_mel; m++) {
            const float v = std::max(frame[m], s->log_mel_max - 8.0f);
            s->mel.push_back((v + 4.0f) / 4.0f);
        }
        s->n_frames++;
    }

    // drop the samples no frame will need again
    const int64_t keep_from = s->n_frames * s->hop - half;
    if (keep_from > s->buf_pos) {
        s->buf.erase(s->buf.begin(), s->buf.begin() + (keep_from - s->buf_pos));
        s->buf_pos = keep_from;
    }
}

static bool mtmd_audio_stream_encode(mtmd_audio_stream_voxtral_rt * s, bool force) {
    while (true) {
        const int n_avail = (int) (s->mel.size() / s->n_mel);
        int n = n_avail - n_avail % s->frames_per_tok;
        if (!force) {
            if (n_avail < s->n_step_mel) {
                break;
            }
            n = std::min(n, s->n_step_mel);
        }
        n = std::min(n, 2 * s->n_frames_max);
        if (n <= 0) {
            break;
        }

        // 2 context frames, then the new frames, stored mel-major
        const int n_in = 2 + n;
        std::vector<float> data((size_t) s->n_mel * n_in);
        for (int m = 0; m < s->n_mel; m++) {
            data[(size_t) m * n_in + 0] = s->mel_ctx[m];
            data[(size_t) m * n_in + 1] = s->mel_ctx[s->n_mel + m];
            for (int t = 0; t < n; t++) {
                data[(size_t) m * n_in + 2 + t] = s->mel[(size_t) t * s->n_mel + m];
            }
        }

        mtmd_image_f32 img;
        img.set_size({n_in, s->n_mel}, false, /* is_audio */ true);
        img.cpy_buf(data);
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(img));

        std::vector<float> res((size_t) s->n_embd * (n / s->frames_per_tok));
        mtmd_subctx_encode_params params;
        params.n_threads = s->ctx->n_threads;
        params.imgs      = &batch;
        params.out_embd  = &res;
        params.enc_state = s->enc_state;
        if (!s->sctx->encode(&params)) {
            LOG_ERR("%s: failed to encode audio\n", __func__);
            return false;
        }
        s->embd.insert(s->embd.end(), res.begin(), res.end());

        s->mel_ctx.assign(s->mel.begin() + (size_t) (n - 2) * s->n_mel, s->mel.begin() + (size_t) n * s->n_mel);
        s->mel.erase(s->mel.begin(), s->mel.begin() + (size_t) n * s->n_mel);
    }
    return true;
}

// out rows = audio embeddings + token embeddings
static bool mtmd_audio_stream_add_rows(mtmd_audio_stream_voxtral_rt * s, const llama_token * tokens, size_t n) {
    s->tok_embd.resize(n * s->n_embd);
    if (llama_model_get_tok_embd_rows(s->ctx->text_model, tokens, n, s->tok_embd.data()) == 0) {
        LOG_ERR("%s: invalid token\n", __func__);
        return false;
    }
    const float * audio = s->embd.data() + s->embd_off * s->n_embd;
    for (size_t i = 0; i < n * s->n_embd; i++) {
        s->out.push_back(audio[i] + s->tok_embd[i]);
    }
    s->embd_off += n;
    s->n_rows   += n;
    return true;
}

int32_t mtmd_audio_stream_voxtral_rt::step(llama_token last_token) {
    const bool force = pending_flush;
    pending_flush = false;

    // last_token was sampled from the last row, the text of every row so far is out
    n_rows_done = n_rows;

    mtmd_audio_stream_compute_mel(this, force);
    if (!mtmd_audio_stream_encode(this, force)) {
        return -2;
    }

    // drop the consumed rows once in a while
    if (embd_off >= 1024) {
        embd.erase(embd.begin(), embd.begin() + embd_off * n_embd);
        embd_off = 0;
    }

    const int64_t n_avail = (int64_t) (embd.size() / n_embd) - embd_off;
    out.clear();

    if (n_rows == 0) {
        // the prefix rows go out together, the caller samples from the last one
        const int64_t n_prefix = (int64_t) prefix.size();
        if (n_avail < n_prefix) {
            return ended ? -1 : 0;
        }
        if (!mtmd_audio_stream_add_rows(this, prefix.data(), prefix.size())) {
            return -2;
        }
        return (int32_t) n_prefix;
    }

    if (n_avail == 0) {
        return ended ? -1 : 0;
    }
    if (last_token == LLAMA_TOKEN_NULL) {
        LOG_ERR("%s: the token sampled from the previous row is required\n", __func__);
        return -2;
    }
    if (!mtmd_audio_stream_add_rows(this, &last_token, 1)) {
        return -2;
    }
    return 1;
}

//
// LFM3-Audio
//

bool mtmd_audio_stream_lfm3a::init(const mtmd_audio_stream_params & params) {
    const mtmd_hparams * hparams = &sctx->model.hparams;

    // one row per 8 mel frames (three stride-2 convs), mel frames are not centered
    win             = hparams->audio_window_len;
    frames_per_tok  = 8;
    samples_per_tok = frames_per_tok * hop;

    const int n_step = (int) ((int64_t) params.step_ms * hparams->audio_sample_rate / 1000 / hop);
    n_step_mel = MTMD_ALIGN(std::max(n_step, frames_per_tok), frames_per_tok);

    if (params.n_prompt > 0) {
        // live ASR, a chunk per encoder call
        n_step_mel = (int) chunk_rows * frames_per_tok;
        prompt.assign(params.prompt, params.prompt + params.n_prompt);

        const llama_vocab * vocab = llama_model_get_vocab(ctx->text_model);
        auto find_token = [&](const char * piece) {
            llama_token tok[2];
            const int n = llama_tokenize(vocab, piece, (int32_t) strlen(piece), tok, 2, false, true);
            return n == 1 ? tok[0] : LLAMA_TOKEN_NULL;
        };
        tok_text_end  = find_token("<|text_end|>");
        tok_mixed_end = find_token("<|mixed_end|>");
        if (tok_text_end == LLAMA_TOKEN_NULL || tok_mixed_end == LLAMA_TOKEN_NULL) {
            LOG_ERR("%s: the vocab lacks the tokens of LFM3-Audio live ASR\n", __func__);
            return false;
        }
        soft_seq_rows = std::lround(15.0 * hparams->audio_sample_rate / samples_per_tok);
        max_seq_rows  = std::lround(30.0 * hparams->audio_sample_rate / samples_per_tok);
    }

    enc_state = sctx->enc_state_init(n_step_mel);
    if (!enc_state) {
        return false;
    }

    // the markers the tokenizer puts around an audio clip go around the stream as well
    return mtmd_audio_stream_marker_rows(ctx, ctx->aud_beg, beg_rows) && mtmd_audio_stream_marker_rows(ctx, ctx->aud_end, end_rows);
}

// end: pad the tail like mtmd_audio_preprocessor_lfm3a, so the rows match encoding the clip at once
// otherwise only whole rows are encoded, a padded partial row would change the encoder state
// live ASR: pad the last chunk with silence, so its text comes out
int32_t mtmd_audio_stream_lfm3a::flush(bool end) {
    if (end) {
        const int64_t n_padded = n_samples <= win ? win : n_samples + (hop - (n_samples - win) % hop) % hop;
        add_silence(n_padded - n_samples);
    } else if (!prompt.empty() && n_samples > 0) {
        const int64_t frames_per_chunk = chunk_rows * frames_per_tok;
        const int64_t n_frames_audio   = n_samples <= win ? 1 : (n_samples - win + hop - 1) / hop + 1;
        const int64_t n_frames_padded  = (n_frames_audio + frames_per_chunk - 1) / frames_per_chunk * frames_per_chunk;
        add_silence(win + (n_frames_padded - 1) * hop - n_samples);
    }
    n_rows_flushed = (n_samples >= win ? (n_samples - win) / hop + 1 : 0) / frames_per_tok;
    pending_flush = true;
    ended = end;
    return 0;
}

// mel frame k covers samples [k * hop, k * hop + win), computed with the offline preprocessor
static bool mtmd_audio_stream_compute_mel(mtmd_audio_stream_lfm3a * s) {
    const int64_t n_total = s->n_samples >= s->win ? (s->n_samples - s->win) / s->hop + 1 : 0;
    const int64_t n_new   = n_total - s->n_frames;
    if (n_new <= 0) {
        return true;
    }
    const int64_t start = s->n_frames * s->hop - s->buf_pos;
    const size_t  len   = (size_t) (s->win + (n_new - 1) * s->hop);
    mtmd_audio_preproc_out out = s->ctx->audio_preproc->preprocess(s->buf.data() + start, len);
    if (out.entries.size() != 1 || !s->ctx->audio_preproc->compute(out)) {
        LOG_ERR("%s: unable to preprocess audio\n", __func__);
        return false;
    }
    // fish_rt_a pads the window to 640 samples, the frames after n_new are dropped
    const auto & mel = out.entries[0];
    const auto & data = mel.get_ro_buf();
    GGML_ASSERT(mel.nx() >= n_new && mel.ny() == s->n_mel);
    for (int64_t t = 0; t < n_new; t++) {
        for (int m = 0; m < s->n_mel; m++) {
            s->mel.push_back(data[(size_t) m * mel.nx() + t]);
        }
    }
    s->n_frames = n_total;

    const int64_t keep_from = s->n_frames * s->hop;
    if (keep_from > s->buf_pos) {
        s->buf.erase(s->buf.begin(), s->buf.begin() + (keep_from - s->buf_pos));
        s->buf_pos = keep_from;
    }
    return true;
}

// whole rows only, except for the last call of an ended stream; the encoder state carries the rest
static bool mtmd_audio_stream_encode(mtmd_audio_stream_lfm3a * s, bool flush) {
    const int n_avail = (int) (s->mel.size() / s->n_mel);
    int n = n_avail - n_avail % s->frames_per_tok;
    if (flush && s->ended) {
        n = n_avail;
    } else if (!flush) {
        n -= n % s->n_step_mel;
    }
    if (n <= 0) {
        return true;
    }

    std::vector<float> data((size_t) s->n_mel * n);
    for (int m = 0; m < s->n_mel; m++) {
        for (int t = 0; t < n; t++) {
            data[(size_t) m * n + t] = s->mel[(size_t) t * s->n_mel + m];
        }
    }
    mtmd_image_f32 img;
    img.set_size({n, s->n_mel}, false, /* is_audio */ true);
    img.cpy_buf(data);
    const int n_rows = s->sctx->model.n_output_tokens(&img);

    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(img));

    std::vector<float> res((size_t) s->n_embd * n_rows);
    mtmd_subctx_encode_params params;
    params.n_threads = s->ctx->n_threads;
    params.imgs      = &batch;
    params.out_embd  = &res;
    params.enc_state = s->enc_state;
    if (!s->sctx->encode(&params)) {
        LOG_ERR("%s: failed to encode audio\n", __func__);
        return false;
    }
    s->embd.insert(s->embd.end(), res.begin(), res.end());
    s->mel.erase(s->mel.begin(), s->mel.begin() + (size_t) n * s->n_mel);
    return true;
}

int32_t mtmd_audio_stream_lfm3a::step(llama_token last_token) {
    const bool flush = pending_flush;
    pending_flush = false;

    if (!mtmd_audio_stream_compute_mel(this) || !mtmd_audio_stream_encode(this, flush)) {
        return -2;
    }
    if (!prompt.empty()) {
        return step_live(last_token);
    }

    // rows carry no text, all of them go out at once and last_token is not used
    const int64_t n_avail = (int64_t) (embd.size() / n_embd) - embd_off;
    out.clear();
    if (n_avail > 0 || ended) {
        if (!beg_done) {
            beg_done = true;
            out = beg_rows;
        }
        out.insert(out.end(), embd.begin() + embd_off * n_embd, embd.end());
        embd.clear();
        embd_off = 0;
        if (ended && !end_done) {
            end_done = true;
            out.insert(out.end(), end_rows.begin(), end_rows.end());
        }
    }
    const int64_t n_out = (int64_t) (out.size() / n_embd);
    if (n_out == 0) {
        return ended ? -1 : 0;
    }
    n_rows      += n_out;
    n_rows_done += n_avail; // the markers are not audio rows
    return (int32_t) n_out;
}

//
// Fish Realtime1 thinker
//

bool mtmd_audio_stream_fish_rt::init(const mtmd_audio_stream_params & params) {
    using g = mtmd_graph_fish_rt_a;
    const mtmd_hparams * hparams = &sctx->model.hparams;

    if (params.n_prompt > 0) {
        LOG_ERR("%s: the Fish Realtime1 thinker takes no prompt\n", __func__);
        return false;
    }

    win             = hparams->audio_window_len;
    frames_per_tok  = g::chunk_frames;
    samples_per_tok = frames_per_tok * hop;

    const int n_step = (int) ((int64_t) params.step_ms * hparams->audio_sample_rate / 1000 / hop);
    n_step_mel = MTMD_ALIGN(std::max(n_step, frames_per_tok), frames_per_tok);

    enc_state = sctx->enc_state_init(n_step_mel);
    if (!enc_state) {
        return false;
    }

    if (!mtmd_audio_stream_marker_rows(ctx, ctx->aud_beg, beg_rows) || !mtmd_audio_stream_marker_rows(ctx, ctx->aud_end, end_rows) ||
            !mtmd_audio_stream_marker_rows(ctx, ctx->aud_end + ctx->aud_beg, sep_rows)) {
        return false;
    }
    if (sep_rows.size() != 2 * (size_t) n_embd) {
        LOG_ERR("%s: the audio markers are not single tokens\n", __func__);
        return false;
    }
    return true;
}

// end: pad the tail like mtmd_audio_preprocessor_fish_rt, the last block can be partial
// otherwise only whole blocks are encoded
int32_t mtmd_audio_stream_fish_rt::flush(bool end) {
    using g = mtmd_graph_fish_rt_a;
    if (end && n_samples > 0) {
        add_silence((g::pad_multiple - n_samples % g::pad_multiple) % g::pad_multiple);
    }
    const int64_t n_frames_avail = n_samples >= win ? (n_samples - win) / hop + 1 : 0;
    n_rows_flushed = mtmd_graph_qwen3a::qwen3a_tokens_for_frames(end ? n_frames_avail : n_frames_avail / frames_per_tok * frames_per_tok);
    pending_flush = true;
    ended = end;
    return 0;
}

int32_t mtmd_audio_stream_fish_rt::step(llama_token /*last_token*/) {
    using g = mtmd_graph_fish_rt_a;
    const bool flush = pending_flush;
    pending_flush = false;

    if (!mtmd_audio_stream_compute_mel(this) || !mtmd_audio_stream_encode(this, flush)) {
        return -2;
    }

    const int64_t n_avail = (int64_t) (embd.size() / n_embd) - embd_off;
    out.clear();
    if (n_avail > 0 || ended) {
        if (!beg_done) {
            beg_done = true;
            out = beg_rows;
        }
        for (int64_t i = 0; i < n_avail; i++) {
            const int64_t r = n_rows_done + i;
            if (r > 0 && r % g::block_rows == 0) {
                out.insert(out.end(), sep_rows.begin(), sep_rows.end());
            }
            const auto row = embd.begin() + (embd_off + i) * n_embd;
            out.insert(out.end(), row, row + n_embd);
        }
        embd.clear();
        embd_off = 0;
        if (ended && !end_done) {
            end_done = true;
            out.insert(out.end(), end_rows.begin(), end_rows.end());
        }
    }
    const int64_t n_out = (int64_t) (out.size() / n_embd);
    if (n_out == 0) {
        return ended ? -1 : 0;
    }
    n_rows      += n_out;
    n_rows_done += n_avail; // the markers are not audio rows
    return (int32_t) n_out;
}

bool mtmd_audio_stream_lfm3a::add_tokens(const llama_token * tokens, size_t n) {
    if (n == 0) {
        return true;
    }
    tok_embd.resize(n * n_embd);
    if (llama_model_get_tok_embd_rows(ctx->text_model, tokens, n, tok_embd.data()) == 0) {
        LOG_ERR("%s: invalid token\n", __func__);
        return false;
    }
    out.insert(out.end(), tok_embd.begin(), tok_embd.end());
    return true;
}

// last_token continues the text of the chunk, or <|text_end|> closes it and the next 12 rows go out (the rest at the end)
int32_t mtmd_audio_stream_lfm3a::step_live(llama_token last_token) {
    out.clear();
    seq_start = false;

    // drop the consumed rows once in a while
    if (embd_off >= 1024) {
        embd.erase(embd.begin(), embd.begin() + embd_off * n_embd);
        embd_off = 0;
    }

    if (in_chunk) {
        if (last_token == LLAMA_TOKEN_NULL) {
            LOG_ERR("%s: the token sampled from the previous row is required\n", __func__);
            return -2;
        }
        if (last_token != tok_text_end) {
            chunk_has_text = true;
            if (n_chunk_text + 1 < (final_chunk ? max_final_tokens : max_chunk_tokens)) {
                n_chunk_text++;
                return add_tokens(&last_token, 1) ? 1 : -2;
            }
            // close a runaway chunk like the model should have
            closing.push_back(last_token);
        }
        // the text of the chunk is complete, its closing tokens go in before the next chunk
        in_chunk     = false;
        n_rows_done += n_chunk_rows;
        if (final_chunk) {
            done = true;
        }
        closing.push_back(tok_text_end);
    }
    if (done) {
        return -1;
    }

    const int64_t n_avail = (int64_t) (embd.size() / n_embd) - embd_off;
    const bool    drained = ended && mel.empty();
    const bool    final   = drained && n_avail <= chunk_rows;
    if (!final && n_avail < chunk_rows) {
        return 0;
    }
    if (final && n_avail == 0 && !started) {
        done = true; // no audio at all
        return -1;
    }

    if (!started || n_seq_rows >= max_seq_rows || (n_seq_rows >= soft_seq_rows && !chunk_has_text)) {
        closing    = prompt; // the closing tokens go away with the sequence
        seq_start  = true;
        n_seq_rows = 0;
    }
    const int64_t n_feed = final ? n_avail : chunk_rows;
    if (!add_tokens(closing.data(), closing.size())) {
        return -2;
    }
    closing.clear();
    const float * rows = embd.data() + embd_off * n_embd;
    out.insert(out.end(), rows, rows + (size_t) n_feed * n_embd);
    embd_off += n_feed;
    if (final && !add_tokens(&tok_mixed_end, 1)) {
        return -2;
    }

    started        = true;
    in_chunk       = true;
    final_chunk    = final;
    chunk_has_text = false;
    n_chunk_text   = 0;
    n_chunk_rows   = n_feed;
    n_seq_rows    += n_feed;
    n_rows        += n_feed;
    return (int32_t) (out.size() / n_embd);
}

//
// Gemma 4
//

bool mtmd_audio_stream_gemma4a::init(const mtmd_audio_stream_params & params) {
    const mtmd_hparams * hparams = &sctx->model.hparams;

    if (params.n_prompt > 0) {
        LOG_ERR("%s: Gemma 4 takes no prompt, its audio is a chat turn\n", __func__);
        return false;
    }
    if (!ctx->audio_preproc || !ctx->audio_preproc->mel_config.cache) {
        LOG_ERR("%s: the audio preprocessor is not initialized\n", __func__);
        return false;
    }

    // one row per 4 mel frames (two stride-2 convs)
    n_fft           = hparams->audio_n_fft;
    win             = hparams->audio_window_len;
    pad_left        = win / 2;
    seg_len         = (int64_t) mtmd_audio_preprocessor_gemma4a::segment_seconds * hparams->audio_sample_rate;
    frames_per_tok  = 4;
    samples_per_tok = frames_per_tok * hop;

    // whole attention blocks, so the rows match the offline path
    const int n_step = (int) ((int64_t) params.step_ms * hparams->audio_sample_rate / 1000 / hop);
    n_step_mel = MTMD_ALIGN(std::max(n_step, frames_per_tok), (int) mtmd_graph_gemma4a::chunk_size * frames_per_tok);

    enc_state = sctx->enc_state_init(n_step_mel);
    if (!enc_state) {
        return false;
    }

    return mtmd_audio_stream_marker_rows(ctx, ctx->aud_beg, beg_rows) && mtmd_audio_stream_marker_rows(ctx, ctx->aud_end, end_rows);
}

// mel frames of a segment with n samples
// complete: same count as mtmd_audio_preprocessor_gemma4a, otherwise: only frames with a full window
int64_t mtmd_audio_stream_gemma4a::n_seg_frames(int64_t n, bool complete) const {
    if (complete) {
        return std::max<int64_t>(0, (n + pad_left - (win + 1)) / hop + 1);
    }
    return n + pad_left >= win + 1 ? (n + pad_left - (win + 1)) / hop + 1 : 0;
}

// frame k reads samples [k * hop - pad_left, k * hop - pad_left + n_fft) of the segment, zero outside of it
// the window is zero past win, so the samples after the segment end do not count
bool mtmd_audio_stream_gemma4a::compute_mel(int64_t n_seg, bool complete) {
    const int64_t n_total = n_seg_frames(n_seg, complete);
    const int64_t n_new   = n_total - n_frames;
    if (n_new <= 0) {
        return true;
    }

    const int64_t first = seg_start + n_frames * hop - pad_left;
    std::vector<float> samples((size_t) ((n_new - 1) * hop + n_fft), 0.0f);
    for (size_t j = 0; j < samples.size(); j++) {
        const int64_t idx = first + (int64_t) j;
        if (idx >= seg_start && idx < seg_start + n_seg) {
            GGML_ASSERT(idx >= buf_pos && idx - buf_pos < (int64_t) buf.size());
            samples[j] = buf[idx - buf_pos];
        }
    }

    const mtmd_audio_mel_config & cfg = ctx->audio_preproc->mel_config;
    std::vector<float> frames((size_t) n_new * n_mel);
    if (!mtmd_audio_log_mel(cfg, samples.data(), cfg.cache->hann_window.data(), n_new, frames.data())) {
        LOG_ERR("%s: unable to compute the mel spectrogram\n", __func__);
        return false;
    }
    for (int64_t t = 0; t < n_new; t++) {
        for (int m = 0; m < n_mel; m++) {
            mel.push_back(frames[(size_t) m * n_new + t]);
        }
    }
    n_frames = n_total;

    // drop the samples no frame will need again
    const int64_t keep_from = std::max(seg_start, seg_start + n_frames * hop - pad_left);
    if (keep_from > buf_pos) {
        buf.erase(buf.begin(), buf.begin() + (keep_from - buf_pos));
        buf_pos = keep_from;
    }
    return true;
}

bool mtmd_audio_stream_gemma4a::encode(int n) {
    std::vector<float> data((size_t) n_mel * n);
    for (int m = 0; m < n_mel; m++) {
        for (int t = 0; t < n; t++) {
            data[(size_t) m * n + t] = mel[(size_t) t * n_mel + m];
        }
    }
    mtmd_image_f32 img;
    img.set_size({n, n_mel}, false, /* is_audio */ true);
    img.cpy_buf(data);
    const int n_out = sctx->model.n_output_tokens(&img);

    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(img));

    std::vector<float> res((size_t) n_embd * n_out);
    mtmd_subctx_encode_params params;
    params.n_threads = ctx->n_threads;
    params.imgs      = &batch;
    params.out_embd  = &res;
    params.enc_state = enc_state;
    if (!sctx->encode(&params)) {
        LOG_ERR("%s: failed to encode audio\n", __func__);
        return false;
    }
    embd.insert(embd.end(), res.begin(), res.end());
    mel.erase(mel.begin(), mel.begin() + (size_t) n * n_mel);
    return true;
}

// no padding here, step() pads a segment once it is complete
int32_t mtmd_audio_stream_gemma4a::flush(bool end) {
    const int64_t n_full = n_samples / seg_len;
    const int64_t n_rest = n_samples % seg_len;
    const int64_t rows_full = (n_seg_frames(seg_len, true) + frames_per_tok - 1) / frames_per_tok;
    const int64_t rows_rest = end ? (n_seg_frames(n_rest, true) + frames_per_tok - 1) / frames_per_tok
                                  : n_seg_frames(n_rest, false) / frames_per_tok;
    n_rows_flushed = n_full * rows_full + rows_rest;
    pending_flush = true;
    ended = end;
    return 0;
}

int32_t mtmd_audio_stream_gemma4a::step(llama_token /* last_token */) {
    const bool flush = pending_flush;
    pending_flush = false;

    // whole rows only, except at the end of a segment: a partial row puts its zero padding into the state
    while (true) {
        const int64_t seg_end  = seg_start + seg_len;
        const int64_t n_seg    = std::min(n_samples, seg_end) - seg_start;
        const bool    complete = n_samples >= seg_end || ended;
        if (!compute_mel(n_seg, complete)) {
            return -2;
        }
        const int n_avail = (int) (mel.size() / n_mel);
        int n = n_avail;
        if (!complete) {
            n -= n % frames_per_tok;
            if (!flush) {
                n -= n % n_step_mel;
            }
        }
        if (n > 0 && !encode(n)) {
            return -2;
        }
        if (n_samples < seg_end) {
            break;
        }
        // next segment starts from a zero state
        seg_start = seg_end;
        n_frames  = 0;
        ggml_backend_buffer_clear(enc_state->buf.get(), 0);
    }

    // rows carry no text, all of them go out at once and last_token is not used
    const int64_t n_avail = (int64_t) (embd.size() / n_embd);
    out.clear();
    if (n_avail > 0 || ended) {
        if (!beg_done) {
            beg_done = true;
            out = beg_rows;
        }
        out.insert(out.end(), embd.begin(), embd.end());
        embd.clear();
        if (ended && !end_done) {
            end_done = true;
            out.insert(out.end(), end_rows.begin(), end_rows.end());
        }
    }
    const int64_t n_out = (int64_t) (out.size() / n_embd);
    if (n_out == 0) {
        return ended ? -1 : 0;
    }
    n_rows      += n_out;
    n_rows_done += n_avail; // the markers are not audio rows
    return (int32_t) n_out;
}

// encodes one audio entry, the rows are appended to embd
static bool mtmd_audio_stream_encode(mtmd_audio_stream & s, mtmd_image_f32 && img, mtmd_subctx_enc_state * enc_state) {
    const int n_out = s.sctx->model.n_output_tokens(&img);

    mtmd_image_f32_batch batch;
    batch.is_audio = true;
    batch.entries.push_back(std::move(img));

    std::vector<float> res((size_t) s.n_embd * n_out);
    mtmd_subctx_encode_params params;
    params.n_threads = s.ctx->n_threads;
    params.imgs      = &batch;
    params.out_embd  = &res;
    params.enc_state = enc_state;
    if (!s.sctx->encode(&params)) {
        LOG_ERR("%s: failed to encode audio\n", __func__);
        return false;
    }
    s.embd.insert(s.embd.end(), res.begin(), res.end());
    return true;
}

// rows carry no text: all of them go out at once between the audio markers, last_token is not used
static int32_t mtmd_audio_stream_emit_rows(mtmd_audio_stream & s, const std::vector<float> & beg_rows, const std::vector<float> & end_rows,
                                           bool & beg_done, bool & end_done) {
    const int64_t n_avail = (int64_t) (s.embd.size() / s.n_embd);
    s.out.clear();
    if (n_avail > 0 || s.ended) {
        if (!beg_done) {
            beg_done = true;
            s.out = beg_rows;
        }
        s.out.insert(s.out.end(), s.embd.begin(), s.embd.end());
        s.embd.clear();
        if (s.ended && !end_done) {
            end_done = true;
            s.out.insert(s.out.end(), end_rows.begin(), end_rows.end());
        }
    }
    const int64_t n_out = (int64_t) (s.out.size() / s.n_embd);
    if (n_out == 0) {
        return s.ended ? -1 : 0;
    }
    s.n_rows      += n_out;
    s.n_rows_done += n_avail; // the markers are not audio rows
    return (int32_t) n_out;
}

//
// Higgs Audio
//

bool mtmd_audio_stream_higgs_audio::init(const mtmd_audio_stream_params & params) {
    const mtmd_hparams * hparams = &sctx->model.hparams;
    if (params.n_prompt > 0) {
        LOG_ERR("%s: Higgs Audio takes no prompt, its audio is a chat turn\n", __func__);
        return false;
    }
    if (!ctx->audio_preproc) {
        LOG_ERR("%s: the audio preprocessor is not initialized\n", __func__);
        return false;
    }
    chunk_len       = (int64_t) hparams->audio_chunk_len * hparams->audio_sample_rate;
    frames_per_tok  = 8; // stride-2 conv, avgpool, stride-2 projector conv
    samples_per_tok = frames_per_tok * hop;
    return mtmd_audio_stream_marker_rows(ctx, ctx->aud_beg, beg_rows) && mtmd_audio_stream_marker_rows(ctx, ctx->aud_end, end_rows);
}

// rows of a chunk with n samples, see mtmd_audio_preprocessor_higgs_audio
int64_t mtmd_audio_stream_higgs_audio::n_chunk_rows(int64_t n) const {
    const int64_t n_frames = n / hop;
    if (n_frames < 3) {
        return 0;
    }
    return ((n_frames + 1) / 2 / 2 + 1) / 2;
}

bool mtmd_audio_stream_higgs_audio::encode(int64_t n) {
    mtmd_audio_preproc_out pre = ctx->audio_preproc->preprocess(buf.data(), (size_t) n);
    if (pre.entries.empty() || !ctx->audio_preproc->compute(pre)) {
        LOG_ERR("%s: unable to preprocess the audio\n", __func__);
        return false;
    }
    for (auto & entry : pre.entries) {
        if (!mtmd_audio_stream_encode(*this, std::move(entry), nullptr)) {
            return false;
        }
    }
    buf.erase(buf.begin(), buf.begin() + n);
    buf_pos += n;
    return true;
}

int32_t mtmd_audio_stream_higgs_audio::flush(bool end) {
    const int64_t n_pending = n_samples - buf_pos;
    n_rows_flushed = n_rows_done + (int64_t) (embd.size() / n_embd) + (n_pending / chunk_len) * n_chunk_rows(chunk_len) + n_chunk_rows(n_pending % chunk_len);
    pending_flush = true;
    ended = end;
    return 0;
}

int32_t mtmd_audio_stream_higgs_audio::step(llama_token /* last_token */) {
    const bool flush = pending_flush;
    pending_flush = false;

    while ((int64_t) buf.size() >= chunk_len) {
        if (!encode(chunk_len)) {
            return -2;
        }
    }
    // a tail too short for a row is kept until the next flush, or dropped at the end
    if ((flush || ended) && !buf.empty()) {
        if (n_chunk_rows((int64_t) buf.size()) > 0) {
            if (!encode((int64_t) buf.size())) {
                return -2;
            }
        } else if (ended) {
            buf_pos += (int64_t) buf.size();
            buf.clear();
        }
    }
    return mtmd_audio_stream_emit_rows(*this, beg_rows, end_rows, beg_done, end_done);
}

//
// VibeVoice-ASR
//

bool mtmd_audio_stream_vibevoice_asr::init(const mtmd_audio_stream_params & params) {
    const mtmd_hparams * hparams = &sctx->model.hparams;
    if (params.n_prompt > 0) {
        LOG_ERR("%s: VibeVoice-ASR takes no prompt, its audio is a chat turn\n", __func__);
        return false;
    }
    hop             = hparams->audio_samples_per_token();
    frames_per_tok  = 1;
    samples_per_tok = hop;
    n_step     = std::max<int64_t>(1, ((int64_t) params.step_ms * hparams->audio_sample_rate / 1000 + hop - 1) / hop) * hop;
    n_step_max = std::max(n_step, (int64_t) hparams->audio_chunk_len * hparams->audio_sample_rate / hop * hop);

    enc_state = sctx->enc_state_init(0);
    if (!enc_state) {
        return false;
    }
    return mtmd_audio_stream_marker_rows(ctx, ctx->aud_beg, beg_rows) && mtmd_audio_stream_marker_rows(ctx, ctx->aud_end, end_rows);
}

// n is a multiple of hop, see mtmd_audio_preprocessor_vibevoice_asr for the gain
bool mtmd_audio_stream_vibevoice_asr::encode(int64_t n) {
    const double gain = mtmd_audio_vibevoice_gain(sum_sq, n_stat, peak);

    std::vector<float> data((size_t) n);
    for (int64_t i = 0; i < n; i++) {
        data[i] = (float) (buf[i] * gain);
    }
    mtmd_image_f32 img;
    img.set_size({(int) n, 1}, false, /* is_audio */ true);
    img.cpy_buf(data);
    if (!mtmd_audio_stream_encode(*this, std::move(img), enc_state)) {
        return false;
    }
    buf.erase(buf.begin(), buf.begin() + n);
    buf_pos += n;
    return true;
}

int32_t mtmd_audio_stream_vibevoice_asr::flush(bool end) {
    n_rows_flushed = end ? (n_samples + hop - 1) / hop : n_samples / hop;
    pending_flush = true;
    ended = end;
    return 0;
}

int32_t mtmd_audio_stream_vibevoice_asr::step(llama_token /* last_token */) {
    const bool flush = pending_flush;
    pending_flush = false;

    // the padding added at the end does not count in the gain
    for (int64_t i = n_stat - buf_pos; i < (int64_t) buf.size(); i++) {
        sum_sq += (double) buf[i] * buf[i];
        peak    = std::max(peak, (double) std::fabs(buf[i]));
    }
    n_stat = n_samples;
    if (ended && n_samples % hop != 0) {
        add_silence(hop - n_samples % hop);
        n_stat = n_samples;
    }

    // whole rows only: a partial row would put its zero padding into the state
    int64_t n = (int64_t) buf.size();
    n -= n % hop;
    if (!flush && !ended) {
        n -= n % n_step;
    }
    while (n > 0) {
        const int64_t m = std::min(n, n_step_max);
        if (!encode(m)) {
            return -2;
        }
        n -= m;
    }
    return mtmd_audio_stream_emit_rows(*this, beg_rows, end_rows, beg_done, end_done);
}

int64_t mtmd_audio_stream_get_n_rows(const mtmd_audio_stream * s) {
    return s->n_rows_done;
}

int64_t mtmd_audio_stream_get_n_rows_flushed(const mtmd_audio_stream * s) {
    return s->n_rows_flushed;
}

//
// Moshi
//

bool mtmd_audio_stream_moshi::init(const mtmd_audio_stream_params & params) {
    if (params.n_prompt > 0) {
        LOG_ERR("%s: moshi takes no prompt\n", __func__);
        return false;
    }
    n_q = (int) sctx->model.mm_a_code_embd->ne[2];
    samples_per_tok = mtmd_graph_moshi::n_samples_per_frame;

    const std::string name = "<|text_start|>";
    std::vector<llama_token> toks(4);
    if (llama_tokenize(ctx->vocab, name.c_str(), (int32_t) name.size(), toks.data(), (int32_t) toks.size(), false, true) != 1) {
        LOG_ERR("%s: cannot find the %s token\n", __func__, name.c_str());
        return false;
    }
    tok_text_start = toks[0];

    enc_state = sctx->enc_state_init(0);
    return enc_state != nullptr;
}

int32_t mtmd_audio_stream_moshi::flush(bool end) {
    // pad to a whole frame
    const int64_t n_align = (samples_per_tok - n_samples % samples_per_tok) % samples_per_tok;
    add_silence(n_align);
    n_rows_flushed = n_samples / samples_per_tok;
    ended = end;
    return 0;
}

// encodes the whole frames of buf, n_frames_max per call
bool mtmd_audio_stream_moshi::encode() {
    while (true) {
        const int64_t n = std::min<int64_t>((int64_t) buf.size() / samples_per_tok, n_frames_max);
        if (n <= 0) {
            return true;
        }
        const size_t n_in = (size_t) (n * samples_per_tok);

        mtmd_image_f32 img;
        img.set_size({(int) n_in, 1}, false, /* is_audio */ true);
        img.cpy_buf(std::vector<float>(buf.begin(), buf.begin() + n_in));
        mtmd_image_f32_batch batch;
        batch.is_audio = true;
        batch.entries.push_back(std::move(img));

        std::vector<float> res((size_t) n_embd * n_q * (n + 1));
        mtmd_subctx_encode_params params;
        params.n_threads = ctx->n_threads;
        params.imgs      = &batch;
        params.out_embd  = &res;
        params.enc_state = enc_state;
        if (!sctx->encode(&params)) {
            LOG_ERR("%s: failed to encode audio\n", __func__);
            return false;
        }
        const size_t n_codes = (size_t) n_embd * n_q * n;
        codes_embd.insert(codes_embd.end(), res.begin(), res.begin() + n_codes);
        init_embd.assign(res.begin() + n_codes, res.end());
        n_frames_enc += n;

        buf.erase(buf.begin(), buf.begin() + n_in);
        buf_pos += (int64_t) n_in;
    }
}

const float * mtmd_audio_stream_moshi::code_row(int64_t frame, int k) const {
    return codes_embd.data() + ((size_t) (frame - codes_off) * n_q + k) * n_embd;
}

int32_t mtmd_audio_stream_moshi::step(llama_token last_token) {
    n_rows_done = n_rows;
    out.clear();

    if (!encode()) {
        return -2;
    }
    // row p goes with frame p
    if (n_rows >= n_frames_enc) {
        return ended ? -1 : 0;
    }
    const int64_t p = n_rows;

    // the text of the previous row, see _get_initial_token() of the reference
    const llama_token tok = p == 0 ? tok_text_start : last_token;
    if (tok == LLAMA_TOKEN_NULL) {
        LOG_ERR("%s: the token sampled from the previous row is required\n", __func__);
        return -2;
    }
    tok_embd.resize(n_embd);
    if (llama_model_get_tok_embd_rows(ctx->text_model, &tok, 1, tok_embd.data()) == 0) {
        return -2;
    }

    // the semantic code has no delay; a stream starts with initial codes, the first frame is never seen, like the reference
    out = tok_embd;
    for (int k = 0; k < n_q; k++) {
        const int64_t delay = k == 0 ? 0 : acoustic_delay;
        const float * row = p <= delay ? init_embd.data() + (size_t) k * n_embd : code_row(p - delay, k);
        for (int i = 0; i < n_embd; i++) {
            out[i] += row[i];
        }
    }
    n_rows++;

    // drop the frames no row will need again
    const int64_t keep_from = std::max<int64_t>(0, n_rows - acoustic_delay);
    if (keep_from - codes_off >= 64) {
        codes_embd.erase(codes_embd.begin(), codes_embd.begin() + (size_t) (keep_from - codes_off) * n_q * n_embd);
        codes_off = keep_from;
    }
    return 1;
}
