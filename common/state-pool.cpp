#include "common.h"

#include "ggml-backend.h"
#include "log.h"

#include <map>
#include <mutex>
#include <unordered_map>

namespace {

constexpr size_t STATE_POOL_MIN_BLOCK = 1024ull * 1024ull;

struct state_pool_block {
    ggml_backend_buffer_t buf  = nullptr;
    size_t                size = 0;
};

class state_pool {
public:
    void init(size_t limit_mib) {
        std::lock_guard<std::mutex> lock(mtx);

        limit   = limit_mib * 1024ull * 1024ull;
        enabled = limit_mib > 0;
    }

    void * alloc(size_t size) {
        if (!enabled || size < STATE_POOL_MIN_BLOCK) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lock(mtx);

        if (!enabled) {
            return nullptr;
        }

        if (!init_buft()) {
            enabled = false;
            return nullptr;
        }

        const size_t want = round_up(size);

        auto it = free_blocks.lower_bound(want);
        if (it != free_blocks.end() && it->first <= want + want / 4) {
            void * ptr = it->second;
            free_blocks.erase(it);
            return ptr;
        }

        while (total + want > limit && !free_blocks.empty()) {
            drop_free_block(free_blocks.begin());
        }

        if (total + want > limit) {
            return nullptr;
        }

        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, want);
        if (buf == nullptr) {
            LOG_WRN("%s: failed to allocate %.2f MiB of pinned memory, state data uses the normal heap\n",
                    __func__, want / (1024.0 * 1024.0));
            return nullptr;
        }

        if (ggml_backend_buffer_get_type(buf) != buft) {
            LOG_WRN("%s: pinned host buffers are not available, state data uses the normal heap\n", __func__);
            ggml_backend_buffer_free(buf);
            enabled = false;
            return nullptr;
        }

        void * ptr = ggml_backend_buffer_get_base(buf);
        blocks[ptr] = { buf, want };
        total += want;

        return ptr;
    }

    bool release(void * ptr) {
        if (ptr == nullptr) {
            return false;
        }

        std::lock_guard<std::mutex> lock(mtx);

        auto it = blocks.find(ptr);
        if (it == blocks.end()) {
            return false;
        }

        free_blocks.emplace(it->second.size, ptr);

        return true;
    }

private:
    static size_t round_up(size_t size) {
        size_t step = STATE_POOL_MIN_BLOCK;
        for (size_t s = size >> 4; s > step; s >>= 1) {
            step <<= 1;
        }
        return (size + step - 1) / step * step;
    }

    bool init_buft() {
        if (enabled_once) {
            return buft != nullptr;
        }

        enabled_once = true;

        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_GPU) {
                continue;
            }

            buft = ggml_backend_dev_host_buffer_type(dev);
            if (buft != nullptr) {
                LOG_INF("%s: pinned state pool enabled, limit = %.0f MiB (%s)\n",
                        __func__, limit / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                break;
            }
        }

        if (buft == nullptr) {
            LOG_WRN("%s: --cache-pin-ram is set but no GPU backend has host buffers, state data uses the normal heap\n", __func__);
        }

        return buft != nullptr;
    }

    void drop_free_block(std::multimap<size_t, void *>::iterator it) {
        void * ptr = it->second;
        free_blocks.erase(it);

        auto b = blocks.find(ptr);
        total -= b->second.size;
        ggml_backend_buffer_free(b->second.buf);
        blocks.erase(b);
    }

    std::mutex mtx;

    bool   enabled      = false;
    bool   enabled_once = false;
    size_t limit        = 0;
    size_t total        = 0;

    ggml_backend_buffer_type_t buft = nullptr;

    std::unordered_map<void *, state_pool_block> blocks;
    std::multimap<size_t, void *> free_blocks;
};

state_pool & get_pool() {
    static state_pool * pool = new state_pool();
    return *pool;
}

}

void common_state_pool_init(size_t limit_mib) {
    get_pool().init(limit_mib);
}

void * common_state_pool_alloc(size_t size) {
    return get_pool().alloc(size);
}

bool common_state_pool_free(void * ptr) {
    return get_pool().release(ptr);
}
