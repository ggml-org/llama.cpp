#pragma once

#include "mtmd.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <new>
#include <tuple>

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

struct mtmd_reference_key {
    std::array<uint8_t, 32> audio, transcript, rows, codes;
    int32_t head, end;
    uint32_t seed;
    using context_type = std::tuple<const void *, const void *, bool, uint32_t, int32_t, int32_t, int32_t>;
    context_type context;

    bool operator==(const mtmd_reference_key & other) const {
        return std::tie(audio, transcript, rows, codes, head, end, seed, context) == std::tie(
                other.audio, other.transcript, other.rows, other.codes, other.head, other.end, other.seed,
                other.context);
    }
};

enum class mtmd_prefix_result { miss, hit, error };
enum class mtmd_prefix_load   { ok, transient_miss, corrupt };

template<typename Key, typename State>
class mtmd_prefix_cache {
    struct blob {
        State state{};
        size_t size = 0;
        std::unique_ptr<uint8_t[]> data;
    };
    struct entry {
        Key key;
        std::shared_ptr<const blob> payload;
    };
    mutable std::mutex mutex;
    std::list<entry> lru;
    size_t limit = 0;
    size_t used = 0;

    void trim_locked(size_t bytes) {
        while (!lru.empty() && used > bytes) {
            used -= lru.back().payload->size;
            lru.pop_back();
        }
    }

public:
    void clear() {
        std::lock_guard<std::mutex> lock(mutex);
        lru.clear();
        used = 0;
    }

    void set_limit(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex);
        limit = bytes;
        trim_locked(bytes);
    }

    size_t get_limit() const {
        std::lock_guard<std::mutex> lock(mutex);
        return limit;
    }

    bool enabled() const {
        return get_limit() != 0;
    }

    template<typename Save>
    bool save(const Key & key, size_t size, Save save_state) {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (!limit || size == 0 || size > limit) {
                return false;
            }
        }
        // Build the immutable payload outside the mutex so serialization does not block other slots
        // and a failed snapshot never evicts existing valid entries.
        auto payload = std::make_shared<blob>();
        payload->size = size;
        payload->data.reset(new (std::nothrow) uint8_t[size]);
        if (!payload->data) {
            return false;
        }
        if (!save_state(payload->state, payload->data.get())) {
            return false;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (!limit || size > limit) {
            return false;
        }
        auto old = std::find_if(lru.begin(), lru.end(), [&](const entry & item) { return item.key == key; });
        if (old != lru.end()) {
            used -= old->payload->size;
            lru.erase(old);
        }
        // Stored payload stays within limit (one in-flight save may transiently hold up to size bytes).
        trim_locked(limit - size);
        lru.push_front(entry{ key, std::move(payload) });
        used += size;
        return true;
    }

    template<typename Load, typename Reset>
    mtmd_prefix_result restore(const Key & key, Load load, Reset reset) {
        std::shared_ptr<const blob> payload;
        {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = std::find_if(lru.begin(), lru.end(), [&](const entry & item) { return item.key == key; });
            if (it == lru.end()) {
                return mtmd_prefix_result::miss;
            }
            payload = it->payload;
            lru.splice(lru.begin(), lru, it);
        }
        const mtmd_prefix_load status = load(payload->state, payload->data.get(), payload->size);
        if (status == mtmd_prefix_load::ok) {
            return mtmd_prefix_result::hit;
        }
        if (status == mtmd_prefix_load::corrupt) {
            std::lock_guard<std::mutex> lock(mutex);
            auto it = std::find_if(lru.begin(), lru.end(), [&](const entry & item) {
                return item.key == key && item.payload == payload;
            });
            if (it != lru.end()) {
                used -= it->payload->size;
                lru.erase(it);
            }
        }
        return reset() ? mtmd_prefix_result::miss : mtmd_prefix_result::error;
    }
};
