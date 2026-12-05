#include "testing.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "mtmd-audio.h"
#include "mtmd-subcontext.h"
#include "mtmd-helper.h"
#include "mtmd-helper-impl.h"
#include "mtmd-image.h"
#include "mtmd-internal.h"
#include "models/models.h"

#include "chat-tts-norm.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

// this test file contains:
// 1. test cases for mtmd helpers
// 2. test cases for internal mtmd components
// internal headers can be included here

struct test_registry {
    using fn_t = void (*)(testing &);

    struct entry {
        std::string name;
        fn_t fn;
    };

    static std::vector<entry> & all() {
        static std::vector<entry> entries;
        return entries;
    }

    test_registry(const char * name, fn_t fn) {
        all().push_back({ name, fn });
    }
};

#define MAKE_TEST(name)                                               \
    static void name(testing & t);                                    \
    static const test_registry test_registry_ ## name(#name, &name);  \
    static void name(testing & t)


MAKE_TEST(test_reference_prefix_cache) {
    mtmd_prefix_cache<int, int> cache;
    const auto put = [&](int key, size_t size, int value = -1) {
        const int stored = value < 0 ? key : value;
        return cache.save(key, size, [&](int & state, uint8_t * data) {
            state = stored;
            std::fill_n(data, size, (uint8_t) stored);
            return true;
        });
    };
    const auto get = [&](int key, int expected = -1) {
        const int want = expected < 0 ? key : expected;
        return cache.restore(key, [&](int state, const uint8_t * data, size_t size) {
            return (state == want && std::all_of(data, data + size, [&](uint8_t value) { return value == (uint8_t) want; }))
                    ? mtmd_prefix_load::ok : mtmd_prefix_load::corrupt;
        }, [] { return true; });
    };
    cache.set_limit(64);
    t.assert_true(put(1, 32));
    t.assert_true(put(1, 16));
    t.assert_true(put(2, 32));
    t.assert_true(put(3, 16));
    t.assert_true(get(1) == mtmd_prefix_result::hit && get(2) == mtmd_prefix_result::hit && get(3) == mtmd_prefix_result::hit);

    // LRU recency: touch 1 and 3 so 2 becomes least-recently-used, then insert 4 (32 bytes -> evicts 2, keeps 1 & 3)
    t.assert_true(get(1) == mtmd_prefix_result::hit);
    t.assert_true(get(3) == mtmd_prefix_result::hit);
    t.assert_true(put(4, 32));
    t.assert_true(get(2) == mtmd_prefix_result::miss);
    t.assert_true(get(1) == mtmd_prefix_result::hit && get(3) == mtmd_prefix_result::hit && get(4) == mtmd_prefix_result::hit);

    // Same-key refresh failure preserves the existing valid entry and does not evict peers
    t.assert_true(!cache.save(1, 16, [](int &, uint8_t *) { return false; }));
    t.assert_true(get(1) == mtmd_prefix_result::hit && get(3) == mtmd_prefix_result::hit && get(4) == mtmd_prefix_result::hit);

    // Shrinking limit evicts LRU entries (3 is LRU after touching 1, 3, 4 -> touch 1 and 4 so 3 is evicted)
    t.assert_true(get(1) == mtmd_prefix_result::hit);
    t.assert_true(get(4) == mtmd_prefix_result::hit);
    cache.set_limit(48);
    t.assert_true(get(3) == mtmd_prefix_result::miss);
    t.assert_true(get(1) == mtmd_prefix_result::hit && get(4) == mtmd_prefix_result::hit);
    cache.set_limit(0);
    t.assert_true(!cache.enabled());
    t.assert_true(get(1) == mtmd_prefix_result::miss && get(4) == mtmd_prefix_result::miss);

    // Oversized entry (> limit) leaves existing entries intact
    cache.set_limit(64);
    t.assert_true(put(1, 32));
    t.assert_true(get(1) == mtmd_prefix_result::hit);
    t.assert_true(put(2, 40));
    t.assert_true(get(1) == mtmd_prefix_result::miss && get(2) == mtmd_prefix_result::hit);
    t.assert_true(!put(3, 65));
    t.assert_true(get(2) == mtmd_prefix_result::hit);

    // Transient restore miss (e.g. KV pool contention) preserves the shared entry while resetting caller state
    int live = 0;
    t.assert_true(cache.save(4, 8, [](int & state, uint8_t * data) { state = 7; std::fill_n(data, 8, (uint8_t) 7); return true; }));
    t.assert_true(cache.restore(4, [&](int state, const uint8_t *, size_t) {
        live = state;
        return mtmd_prefix_load::transient_miss;
    }, [&] {
        live = 0;
        return true;
    }) == mtmd_prefix_result::miss && live == 0);
    t.assert_true(get(4, 7) == mtmd_prefix_result::hit);

    // Corrupt restore drops entry and invokes reset callback
    const auto fail_corrupt = [&](bool can_reset) {
        return cache.restore(4, [&](int state, const uint8_t *, size_t) {
            live = state;
            return mtmd_prefix_load::corrupt;
        }, [&] {
            live = 0;
            return can_reset;
        });
    };
    t.assert_true(fail_corrupt(true) == mtmd_prefix_result::miss && live == 0);
    t.assert_true(get(4, 7) == mtmd_prefix_result::miss);
    t.assert_true(cache.save(4, 8, [](int & state, uint8_t *) { state = 7; return true; }));
    t.assert_true(fail_corrupt(false) == mtmd_prefix_result::error);

    // Stale corrupt restore must NOT evict a newer replacement saved while load() ran outside the lock
    t.assert_true(put(4, 8, 7));
    t.assert_true(cache.restore(4, [&](int state, const uint8_t *, size_t) {
        t.assert_true(state == 7);
        // Simulate another slot refreshing key 4 while this slot's load() is in flight
        t.assert_true(put(4, 8, 9));
        return mtmd_prefix_load::corrupt;
    }, [] { return true; }) == mtmd_prefix_result::miss);
    t.assert_true(get(4, 9) == mtmd_prefix_result::hit);

    // Concurrent multi-thread save/restore/clear/set_limit stress check
    cache.set_limit(256);
    std::atomic<bool> ok{ true };
    std::vector<std::thread> workers;
    for (int tid = 0; tid < 4; ++tid) {
        workers.emplace_back([&, tid] {
            for (int iter = 0; iter < 200; ++iter) {
                const int k = (tid * 3 + iter) % 8;
                const uint8_t fill = (uint8_t) (k + 1);
                cache.save(k, 32, [&](int & state, uint8_t * data) {
                    state = k;
                    std::fill_n(data, 32, fill);
                    return true;
                });
                const auto res = cache.restore(k, [&](int state, const uint8_t * data, size_t size) {
                    if (state != k || size != 32 ||
                            !std::all_of(data, data + size, [&](uint8_t b) { return b == fill; })) {
                        ok.store(false);
                        return mtmd_prefix_load::corrupt;
                    }
                    return mtmd_prefix_load::ok;
                }, [] { return true; });
                if (res == mtmd_prefix_result::error) {
                    ok.store(false);
                }
                if (iter % 50 == 0) {
                    cache.set_limit((iter % 100 == 0) ? 128 : 256);
                }
                if (iter % 75 == 0 && tid == 0) {
                    cache.clear();
                }
            }
        });
    }
    for (auto & th : workers) {
        th.join();
    }
    t.assert_true(ok.load());
    cache.clear();

    // Shared cache C API lifecycle & null safety
    mtmd_helper_gen_audio_cache * c_cache = mtmd_helper_gen_audio_cache_init(1024);
    t.assert_true(c_cache != nullptr);
    mtmd_helper_gen_audio_cache_set_limit(c_cache, 2048);
    mtmd_helper_gen_audio_cache_clear(c_cache);
    mtmd_helper_gen_audio_cache_free(c_cache);
    mtmd_helper_gen_audio_cache_clear(nullptr);
    mtmd_helper_gen_audio_cache_set_limit(nullptr, 0);
    mtmd_helper_gen_audio_cache_free(nullptr);
    mtmd_helper_gen_audio_set_reference_cache(nullptr, nullptr);

    // Opaque C state snapshot API null/invalid boundary checks
    uint8_t buf[64] = {};
    t.assert_true(mtmd_gen_state_get_size(nullptr, nullptr) == 0);
    t.assert_true(mtmd_gen_state_get_data(nullptr, nullptr, buf, sizeof(buf)) == 0);
    t.assert_true(mtmd_gen_state_set_data(nullptr, nullptr, buf, sizeof(buf)) == 0);
}

MAKE_TEST(test_reference_prefix_key) {
    const int ctx_a = 0, ctx_b = 0, mctx_a = 0, mctx_b = 0;
    mtmd_reference_key key{ {}, {}, {}, {}, 1, 2, 4, { &ctx_a, &mctx_a, true, 256, 32, 2, 2 } };
    key.audio[0] = 1;
    key.transcript[0] = 2;
    key.rows[0] = 3;
    key.codes[0] = 4;
    const auto miss = [&](auto change) {
        auto candidate = key;
        change(candidate);
        t.assert_true(!(candidate == key));
    };
    miss([](auto & value) { ++value.audio[0]; });
    miss([](auto & value) { ++value.transcript[0]; });
    miss([](auto & value) { ++value.rows[0]; });
    miss([](auto & value) { ++value.codes[0]; });
    miss([](auto & value) { ++value.seed; });
    miss([](auto & value) { value.head = 0; value.end = 3; });
    miss([&](auto & value) { value.context = { &ctx_b, &mctx_a, true, 256, 32, 2, 2 }; });
    miss([&](auto & value) { value.context = { &ctx_a, &mctx_b, true, 256, 32, 2, 2 }; });
    miss([&](auto & value) { value.context = { &ctx_a, &mctx_a, false, 256, 32, 2, 2 }; });
}

MAKE_TEST(test_drama3_state_snapshot) {
    constexpr size_t n_layers = 2;
    constexpr int64_t kv_dim = 8;
    constexpr int64_t kv_rows_max = 16;
    constexpr size_t n_codec_slots = 2;

    const auto make_state = [&]() {
        mtmd_subctx_gen_state st;
        const size_t n_tensors = 1 + 2 * n_layers + n_codec_slots;
        ggml_init_params params = {
            /* mem_size   */ ggml_tensor_overhead() * (n_tensors + 2),
            /* mem_buffer */ nullptr,
            /* no_alloc   */ true,
        };
        st.ctx_data.reset(ggml_init(params));
        t.assert_true(st.ctx_data != nullptr);
        st.slots.push_back(ggml_new_tensor_2d(st.ctx_data.get(), GGML_TYPE_F32, 1, 1));
        for (size_t i = 0; i < 2 * n_layers; ++i) {
            st.slots.push_back(ggml_new_tensor_2d(st.ctx_data.get(), GGML_TYPE_F32, kv_dim, kv_rows_max));
        }
        for (size_t i = 0; i < n_codec_slots; ++i) {
            st.slots.push_back(ggml_new_tensor_2d(st.ctx_data.get(), GGML_TYPE_F32, 4, 6));
        }
        st.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(st.ctx_data.get(), ggml_backend_cpu_buffer_type()));
        t.assert_true(st.buf != nullptr);
        st.reset();
        return st;
    };

    mtmd_subctx_gen_state src = make_state();
    // pos == 0 (uninitialized / cold) must return 0
    t.assert_true(mtmd_drama3_state_get_size(&src, n_layers) == 0);

    // Non-integer and out-of-range positions must be rejected
    for (float bad_pos : { -1.0f, 0.0f, 3.5f, 4096.0f, 17.0f }) {
        ggml_backend_tensor_set(src.slots[0], &bad_pos, 0, sizeof(bad_pos));
        t.assert_true(mtmd_drama3_state_get_size(&src, n_layers) == 0);
    }

    // Populate valid state: 5 evaluated rows + non-default RNG + non-zero codec scratch
    constexpr int32_t n_rows = 5;
    const float pos_val = (float) n_rows;
    ggml_backend_tensor_set(src.slots[0], &pos_val, 0, sizeof(pos_val));
    std::vector<std::vector<float>> expected_kv(2 * n_layers);
    for (size_t i = 0; i < 2 * n_layers; ++i) {
        std::vector<float> vals(kv_dim * kv_rows_max, -99.0f);
        for (int32_t r = 0; r < n_rows; ++r) {
            for (int64_t c = 0; c < kv_dim; ++c) {
                vals[r * kv_dim + c] = (float) ((i + 1) * 100 + r * 10 + c);
            }
        }
        ggml_backend_tensor_set(src.slots[1 + i], vals.data(), 0, vals.size() * sizeof(float));
        expected_kv[i].assign(vals.begin(), vals.begin() + n_rows * kv_dim);
    }
    src.rng.seed(12345u);
    for (int i = 0; i < 17; ++i) {
        (void) src.rng();
    }

    const size_t sz = mtmd_drama3_state_get_size(&src, n_layers);
    t.assert_true(sz > 32);
    std::vector<uint8_t> snap(sz + 32, 0xA5);
    t.assert_true(mtmd_drama3_state_get_data(&src, n_layers, snap.data(), sz - 1) == 0);
    t.assert_true(mtmd_drama3_state_get_data(&src, n_layers, snap.data(), snap.size()) == sz);

    // Prepare a dirty destination state (stale pos, KV, RNG, and non-zero Fish DAC codec slots)
    mtmd_subctx_gen_state dst = make_state();
    const float dirty_pos = 9.0f;
    ggml_backend_tensor_set(dst.slots[0], &dirty_pos, 0, sizeof(dirty_pos));
    for (size_t i = 0; i < 2 * n_layers; ++i) {
        std::vector<float> dirty(kv_dim * kv_rows_max, 777.0f);
        ggml_backend_tensor_set(dst.slots[1 + i], dirty.data(), 0, dirty.size() * sizeof(float));
    }
    for (size_t i = 0; i < n_codec_slots; ++i) {
        std::vector<float> dirty_codec(4 * 6, 42.0f);
        ggml_backend_tensor_set(dst.slots[1 + 2 * n_layers + i], dirty_codec.data(), 0, dirty_codec.size() * sizeof(float));
    }
    dst.rng.seed(99999u);

    // Oversized input buffer (size > total) must succeed and return exact bytes consumed
    t.assert_true(mtmd_drama3_state_set_data(&dst, n_layers, snap.data(), sz + 17) == sz);

    // Verify restored pos, KV rows, zeroed codec slots, and exact RNG continuation
    float out_pos = 0.0f;
    ggml_backend_tensor_get(dst.slots[0], &out_pos, 0, sizeof(out_pos));
    t.assert_true(out_pos == pos_val);
    for (size_t i = 0; i < 2 * n_layers; ++i) {
        std::vector<float> got(n_rows * kv_dim, 0.0f);
        ggml_backend_tensor_get(dst.slots[1 + i], got.data(), 0, got.size() * sizeof(float));
        t.assert_true(got == expected_kv[i]);
    }
    for (size_t i = 0; i < n_codec_slots; ++i) {
        std::vector<float> got_codec(4 * 6, -1.0f);
        ggml_backend_tensor_get(dst.slots[1 + 2 * n_layers + i], got_codec.data(), 0, got_codec.size() * sizeof(float));
        t.assert_true(std::all_of(got_codec.begin(), got_codec.end(), [](float v) { return v == 0.0f; }));
    }
    std::mt19937 expected_rng = src.rng;
    for (int i = 0; i < 10; ++i) {
        t.assert_true(dst.rng() == expected_rng());
    }

    // Corrupt header / payload rejection checks + strong atomicity (dst remains completely unmodified)
    const std::mt19937 saved_rng_before_corrupt = dst.rng;
    t.assert_true(mtmd_drama3_state_set_data(&dst, n_layers, snap.data(), 16) == 0);
    t.assert_true(mtmd_drama3_state_set_data(&dst, n_layers, snap.data(), sz - 1) == 0);
    t.assert_true(mtmd_drama3_state_set_data(&dst, n_layers + 1, snap.data(), sz) == 0);

    auto test_corrupt = [&](auto mutate) {
        std::vector<uint8_t> bad(snap.begin(), snap.begin() + sz);
        mutate(bad);
        t.assert_true(mtmd_drama3_state_set_data(&dst, n_layers, bad.data(), bad.size()) == 0);
    };
    test_corrupt([](std::vector<uint8_t> & b) { b[0] ^= 0xFF; });  // bad magic
    test_corrupt([](std::vector<uint8_t> & b) { b[4] ^= 0x01; });  // bad version
    test_corrupt([](std::vector<uint8_t> & b) { int32_t r = 0; std::memcpy(b.data() + 8, &r, 4); });   // n_rows == 0
    test_corrupt([](std::vector<uint8_t> & b) { int32_t r = 17; std::memcpy(b.data() + 8, &r, 4); });  // n_rows > ne[1]
    test_corrupt([](std::vector<uint8_t> & b) { uint64_t k = 1; std::memcpy(b.data() + 16, &k, 8); }); // bad kv_bytes
    test_corrupt([](std::vector<uint8_t> & b) { uint64_t r = 0; std::memcpy(b.data() + 24, &r, 8); }); // rng_bytes == 0
    test_corrupt([](std::vector<uint8_t> & b) { b.back() = '!'; }); // invalid RNG token

    // Verify dst was left completely untouched by all failed restores
    float after_pos = -1.0f;
    ggml_backend_tensor_get(dst.slots[0], &after_pos, 0, sizeof(after_pos));
    t.assert_true(after_pos == pos_val);
    for (size_t i = 0; i < 2 * n_layers; ++i) {
        std::vector<float> got(n_rows * kv_dim, 0.0f);
        ggml_backend_tensor_get(dst.slots[1 + i], got.data(), 0, got.size() * sizeof(float));
        t.assert_true(got == expected_kv[i]);
    }
    for (size_t i = 0; i < n_codec_slots; ++i) {
        std::vector<float> got_codec(4 * 6, -1.0f);
        ggml_backend_tensor_get(dst.slots[1 + 2 * n_layers + i], got_codec.data(), 0, got_codec.size() * sizeof(float));
        t.assert_true(std::all_of(got_codec.begin(), got_codec.end(), [](float v) { return v == 0.0f; }));
    }
    std::mt19937 expected_after = saved_rng_before_corrupt;
    t.assert_true(dst.rng() == expected_after());
}

//
// mtmd_image
//

MAKE_TEST(test_image_preprocessor_longest_edge) {
    mtmd_hparams hparams;
    hparams.image_longest_edge = 1540;
    hparams.patch_size = 14;
    hparams.n_merge = 2;

    const std::vector<std::pair<mtmd_image_size, mtmd_image_size>> cases = {
        { {  463,  463 }, {  476,  476 } },
        { {  463,  300 }, {  476,  308 } },
        { {  448,  280 }, {  448,  280 } },
        { { 2000, 1000 }, { 1540,  784 } },
    };

    for (const auto & [input, expected] : cases) {
        const mtmd_image_size actual = mtmd_image_preprocessor_longest_edge::get_target_size(hparams, input);
        const std::string name = std::to_string(input.width) + "x" + std::to_string(input.height);
        t.assert_equal(name + " width", expected.width, actual.width);
        t.assert_equal(name + " height", expected.height, actual.height);
    }
}

MAKE_TEST(test_image_preprocessor_dyn_size) {
    // { patch_size, image size, expected size }
    // a side that is an even number plus .5 merged patches rounds down, like Python round() in smart_resize
    const std::vector<std::tuple<int, mtmd_image_size, mtmd_image_size>> cases = {
        { 16, {  768, 400 }, {  768, 384 } },
        { 16, {  800, 336 }, {  800, 320 } },
        { 16, {  400, 400 }, {  384, 384 } },
        { 16, {  640, 240 }, {  640, 256 } },
        { 14, {  966, 560 }, {  952, 560 } },
    };

    for (const auto & [patch_size, input, expected] : cases) {
        mtmd_hparams hparams;
        hparams.patch_size = patch_size;
        hparams.n_merge = 2;
        hparams.image_round_half_even = true;
        hparams.set_limit_image_tokens(8, 4096);

        const mtmd_image_size actual = mtmd_image_preprocessor_dyn_size::get_target_size(hparams, input);
        const std::string name = std::to_string(input.width) + "x" + std::to_string(input.height);
        t.assert_equal(name + " width", expected.width, actual.width);
        t.assert_equal(name + " height", expected.height, actual.height);
    }
}

MAKE_TEST(test_image_preprocessor_qwen3vl_video) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { n_frames, frame size, expected size from Qwen3VLVideoProcessor smart_resize }
    const std::vector<std::tuple<int, mtmd_image_size, mtmd_image_size>> cases = {
        {  20, {  720,  358 }, {  704,  352 } }, // 720 / 32 = 22.5 rounds half to even
        { 768, { 1920, 1080 }, {  224,  128 } }, // over the longest_edge budget
        {   4, {   16,   40 }, {   32,   64 } }, // edge below the factor is upscaled first
        {   2, {   32,   32 }, {   64,   64 } }, // under the shortest_edge budget
        {   5, { 2760, 1552 }, { 2752, 1536 } }, // 5 / 2 = 2.5 rounds half to even
        {   4, {  250, 6000 }, {  256, 6016 } },
    };

    for (const auto & [n_frames, input, expected] : cases) {
        mtmd_image_size actual;
        const std::string name = std::to_string(n_frames) + " frames of " + std::to_string(input.width) + "x" + std::to_string(input.height);
        if (!t.assert_true(name + " has a frame size", preproc.get_video_frame_size(n_frames, input.width, input.height, actual))) {
            continue;
        }
        t.assert_equal(name + " width", expected.width, actual.width);
        t.assert_equal(name + " height", expected.height, actual.height);
    }
}

static std::string image_size_to_str(const mtmd_image_size & size) {
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}

static std::string resize_algo_to_str(resize_algo algo) {
    std::string str;
    switch (algo & ~RESIZE_ALGO_FLAG_TORCH) {
        case RESIZE_ALGO_BILINEAR: str = "bilinear"; break;
        case RESIZE_ALGO_BICUBIC:  str = "bicubic";  break;
        case RESIZE_ALGO_LANCZOS:  str = "lanczos";  break;
        default:                   str = "unknown";  break;
    }
    if (algo & RESIZE_ALGO_FLAG_TORCH) {
        str += "_torch";
    }
    return str;
}

// pseudo-random pixels: s = s * 1103515245 + 12345 from s = 1, one byte (s >> 16) & 255 per channel
static mtmd_image_u8 make_test_image(const mtmd_image_size & size) {
    mtmd_image_u8 img;
    img.set_size(size, false);
    uint32_t s = 1;
    auto next = [&s]() {
        s = s * 1103515245u + 12345u;
        return static_cast<uint8_t>(s >> 16);
    };
    for (int y = 0; y < size.height; y++) {
        for (int x = 0; x < size.width; x++) {
            img.set_pixel(x, y, { next(), next(), next() });
        }
    }
    return img;
}

// FNV-1a of the pixels
static uint32_t hash_pixels(const mtmd_image_u8 & img, uint32_t hash = 2166136261u) {
    for (uint8_t v : img.get_ro_buf()) {
        hash = (hash ^ v) * 16777619u;
    }
    return hash;
}

MAKE_TEST(test_image_preprocessor_lfm2) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.set_limit_image_tokens(64, 256);
    hparams.preproc_min_tiles            = 2;
    hparams.preproc_max_tiles            = 10;
    hparams.preproc_tile_size            = 512;
    hparams.preproc_max_pixels_tolerance = 2.0f;

    // { image size, expected tiling }
    const std::vector<std::pair<mtmd_image_size, bool>> cases = {
        { {  704, 704 }, false },
        // 720 / (patch_size * n_merge) is exactly 22.5, so this only matches HF
        // if round_by_factor rounds half to even (22) instead of away from zero (23)
        { {  720, 720 }, false },
        { {  736, 736 }, true  },
        { { 1024, 977 }, true  },
        { { 1056, 384 }, false },
    };

    for (const auto & [size, expected] : cases) {
        const bool actual = mtmd_image_preprocessor_lfm2::should_tile(hparams, size);

        t.assert_equal(
            "tiling for " + std::to_string(size.width) + "x" + std::to_string(size.height),
            std::string(expected ? "tiled" : "single"),
            std::string(actual   ? "tiled" : "single"));
    }

    // { image size, expected size from HF smart_resize }
    const std::vector<std::pair<mtmd_image_size, mtmd_image_size>> resize_cases = {
        { {  400, 600 }, { 384, 608 } }, // 400 / 32 = 12.5 rounds half to even
        { {  480, 336 }, { 480, 320 } },
        { {   64, 169 }, { 160, 416 } }, // 169 * beta / 32 is exactly 13 in double
        { { 1024, 768 }, { 576, 416 } },
    };

    for (const auto & [size, expected] : resize_cases) {
        t.assert_equal("smart_resize for " + image_size_to_str(size), image_size_to_str(expected),
            image_size_to_str(mtmd_image_preprocessor_lfm2::smart_resize(hparams, size)));
    }

    // { image size, expected grid from HF }
    const std::vector<std::pair<mtmd_image_size, mtmd_image_size>> grid_cases = {
        { {  720, 1600 }, { 2, 4 } }, // 0.45 is an exact tie between 2/4 and 2/5 in double, not in float
        { {  420, 1440 }, { 1, 3 } },
        { {  255, 2160 }, { 1, 8 } },
        { { 1024,  768 }, { 3, 2 } },
    };

    for (const auto & [size, expected] : grid_cases) {
        t.assert_equal("grid for " + image_size_to_str(size), image_size_to_str(expected),
            image_size_to_str(mtmd_image_preprocessor_lfm2::get_grid_layout(hparams, size.height, size.width)));
    }

    // do_image_splitting=false
    hparams.preproc_min_tiles = 1;
    hparams.preproc_max_tiles = 1;
    t.assert_equal("tiling for 1024x977 with max_tiles=1", std::string("single"),
            std::string(mtmd_image_preprocessor_lfm2::should_tile(hparams, { 1024, 977 }) ? "tiled" : "single"));
}

MAKE_TEST(test_image_preprocessor_lfm2_torch_resize) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.set_limit_image_tokens(64, 256);
    hparams.preproc_min_tiles            = 2;
    hparams.preproc_max_tiles            = 10;
    hparams.preproc_tile_size            = 512;
    hparams.preproc_max_pixels_tolerance = 2.0f;
    // Lfm2VlImageProcessor stretches the image to the tile grid
    hparams.image_pad_rf = PAD_NONE;

    // { resize algo, image size, expected hash of the tiles and the thumbnail from Lfm2VlImageProcessor (torchvision 0.29, native uint8 resize: arm64, or x86 with AVX2/AVX512) }
    const std::vector<std::tuple<resize_algo, mtmd_image_size, uint32_t>> cases = {
        { RESIZE_ALGO_BILINEAR, {  620,  410 }, 0xf5e9c941 }, // 608x416
        { RESIZE_ALGO_BILINEAR, { 2000, 1500 }, 0x3331f56c }, // 3x2 tiles, 576x416 thumbnail
        { RESIZE_ALGO_BICUBIC,  {  620,  410 }, 0x2b34eac9 },
        { RESIZE_ALGO_BICUBIC,  { 2000, 1500 }, 0xb035d942 },
    };

    for (const auto & [base_algo, size, expected] : cases) {
        const resize_algo algo = static_cast<resize_algo>(base_algo | RESIZE_ALGO_FLAG_TORCH);
        hparams.image_resize_algo_rf = algo;
        hparams.image_resize_algo_ov = algo;
        const mtmd_image_preprocessor_lfm2 preproc(hparams);
        const auto sliced = preproc.slice_image(make_test_image(size), preproc.get_slice_instructions(size));

        uint32_t hash = 2166136261u;
        for (const auto & slice : sliced.slices) {
            hash = hash_pixels(slice, hash);
        }
        hash = hash_pixels(sliced.overview, hash);
        t.assert_equal("pixels of " + std::to_string(size.width) + "x" + std::to_string(size.height) + " with resize algo " + resize_algo_to_str(algo), expected, hash);
    }
}

MAKE_TEST(test_image_preprocessor_inkling2v) {
    mtmd_hparams hparams;
    hparams.patch_size = 20;
    hparams.n_merge = 2;
    for (int c = 0; c < 3; ++c) {
        hparams.image_mean[c] = hparams.image_std[c] = 0.5f;
    }
    mtmd_image_preprocessor_inkling2v preproc(hparams);
    for (const auto & size : std::vector<mtmd_image_size>{{1, 1}, {40, 40}, {61, 43}, {83, 45}, {161, 21}}) {
        mtmd_image_u8 image;
        image.set_size(size, false);
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                image.set_pixel(x, y, {uint8_t(x % 256), uint8_t(y % 256), 255});
            }
        }
        const auto result = preproc.preprocess(image);
        t.assert_equal("one image", size_t(1), result.entries.size());
        const auto & output = result.entries[0];
        t.assert_equal("width ceil", ((size.width + 39) / 40) * 40, output.nx());
        t.assert_equal("height ceil", ((size.height + 39) / 40) * 40, output.ny());
        const auto & pixels = output.get_ro_buf();
        bool exact = true;
        for (int y = 0; y < output.ny(); ++y) {
            for (int x = 0; x < output.nx(); ++x) {
                const bool pad = x >= size.width || y >= size.height;
                const float rgb[3] = {float(x % 256), float(y % 256), 255.0f};
                for (int c = 0; c < 3; ++c) {
                    const float expected = ((pad ? -1.0f : rgb[c]) - 127.5f) / 127.5f;
                    exact = exact && pixels[3 * (size_t(y) * output.nx() + x) + c] == expected;
                }
            }
        }
        t.assert_true("pixels and negative padding", exact);
        image.set_size(size, true);
        const auto placeholder = preproc.preprocess(image);
        t.assert_true("placeholder", placeholder.entries[0].is_placeholder());
        t.assert_equal("placeholder width", output.nx(), placeholder.entries[0].nx());
        t.assert_equal("placeholder height", output.ny(), placeholder.entries[0].ny());
    }
    // an image above image_max_pixels is resized down, the output stays aligned
    hparams.image_max_pixels = 16 * 40 * 40;
    mtmd_image_u8 large;
    large.set_size({1000, 300}, false);
    large.cpy_buf(std::vector<uint8_t>(1000 * 300 * 3, 17));
    const auto capped = preproc.preprocess(large);
    t.assert_true("capped area", capped.entries[0].nx() * capped.entries[0].ny() <= hparams.image_max_pixels);
    t.assert_equal("capped width aligned", 0, capped.entries[0].nx() % 40);
    t.assert_equal("capped height aligned", 0, capped.entries[0].ny() % 40);
}

//
// mtmd temporal merge
//

MAKE_TEST(test_temporal_merge_grouping) {
    std::vector<mtmd::bitmap_ptr> pool; // keeps the bitmaps alive until the end of the test

    // spec chars:
    //   v = video frame, w = video frame of another size, a = audio, i = plain image, t = text
    auto make_parts = [&pool](const std::string & spec) {
        std::vector<mtmd_internal_part> parts;
        for (char c : spec) {
            if (c == 't') {
                parts.push_back({ "hello", nullptr });
                continue;
            }
            mtmd_bitmap * bm = nullptr;
            switch (c) {
                case 'v': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                case 'w': bm = mtmd_bitmap_init(200, 200, nullptr);   break;
                case 'a': bm = mtmd_bitmap_init_from_audio(100, nullptr); break;
                case 'i': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                default: throw std::runtime_error(std::string("unknown spec char: ") + c);
            }
            mtmd_bitmap_set_mergeable(bm, c != 'i');
            pool.emplace_back(bm);
            parts.push_back({ "", bm });
        }
        return parts;
    };

    // { parts, n_merge, expected size of each group }
    const std::vector<std::tuple<std::string, int, std::string>> cases = {
        { "vv",   2, "2"    },
        { "vvv",  2, "21"   },
        { "vvvv", 2, "22"   },
        { "vvi",  2, "21"   },
        { "tvvt", 2, "2"    },
        { "vtv",  2, "11"   }, // text in between breaks the merge
        { "vw",   2, "11"   }, // different sizes cannot be merged
        { "aa",   2, "11"   }, // audio is never merged
        { "ii",   2, "11"   }, // two unrelated images must stay separated
        { "iv",   2, "11"   },
        { "vi",   2, "11"   },
        { "vv",   1, "11"   }, // model without temporal merge
    };

    for (const auto & [spec, n_merge, expected] : cases) {
        auto parts  = make_parts(spec);
        auto groups = mtmd_group_mergeable_bitmaps(parts, n_merge);

        std::string actual;
        for (const auto & group : groups) {
            actual += std::to_string(group.size());
        }

        const std::string name = "\"" + spec + "\" with n_merge=" + std::to_string(n_merge);
        t.assert_equal("groups for " + name, expected, actual);

        size_t n_bitmap_parts = 0;
        for (const auto & p : parts) {
            n_bitmap_parts += p.bitmap != nullptr ? 1 : 0;
        }
        t.assert_equal("remaining bitmap parts for " + name, groups.size(), n_bitmap_parts);
    }
}

//
// mtmd_helper video
//

MAKE_TEST(test_video_config) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { template, n_frames and fps of the source, expected fps, n_frames and frame size }
    // the 1920x1080 sizes are from Qwen3VLVideoProcessor smart_resize
    const std::vector<std::tuple<mtmd_video_template, int32_t, float, float, int32_t, mtmd_image_size>> cases = {
        { MTMD_VIDEO_TEMPLATE_QWEN3VL,   36000, 30.0f, 2.0f, 768, { 224, 128 } },
        { MTMD_VIDEO_TEMPLATE_LFM3,      36000, 30.0f, 2.0f, 768, { 224, 128 } },
        { MTMD_VIDEO_TEMPLATE_LFM3_OMNI, 36000, 30.0f, 2.0f, 384, { 320, 192 } },
        { MTMD_VIDEO_TEMPLATE_QWEN3VL,      -1, 30.0f, 2.0f,   0, {   0,   0 } }, // frame count unknown
        { MTMD_VIDEO_TEMPLATE_DEFAULT,   36000, 30.0f, 0.0f,   0, {   0,   0 } },
    };

    for (const auto & [tmpl, n_frames, fps, expected_fps, expected_n_frames, expected_size] : cases) {
        const mtmd_video_config cfg = mtmd_video_config_init(tmpl, &preproc, 1920, 1080, n_frames, fps);
        const std::string name = "template " + std::to_string(tmpl) + " with " + std::to_string(n_frames) + " frames";
        t.assert_equal(name + " template", (int) tmpl, (int) cfg.tmpl);
        t.assert_equal(name + " fps", expected_fps, cfg.fps);
        t.assert_equal(name + " n_frames", expected_n_frames, cfg.n_frames);
        t.assert_equal(name + " frame size", image_size_to_str(expected_size), image_size_to_str({ cfg.frame_width, cfg.frame_height }));
    }
}

// n_frames source frames, each one starts with its index
struct test_video_source : mtmd_helper_video_seq {
    int32_t n_frames;
    int32_t n_read    = 0;
    int32_t n_skipped = 0;

    test_video_source(int32_t n_frames) : n_frames(n_frames) {}

    bool skip_raw_frame() override {
        if (n_read >= n_frames) {
            return false;
        }
        n_read++;
        n_skipped++;
        return true;
    }

    bool read_raw_frame() override {
        if (n_read >= n_frames) {
            return false;
        }
        frame_buf[0] = static_cast<uint8_t>(n_read & 255);
        frame_buf[1] = static_cast<uint8_t>(n_read >> 8);
        n_read++;
        return true;
    }
};

// text as is, a frame as [source index], an audio bitmap as {n_samples}
static std::string video_sequence_to_str(testing & t, mtmd_helper_video_seq & video) {
    std::string out;
    mtmd_bitmap * bitmap;
    char * text;
    int32_t ret;
    while ((ret = video.read_next(&bitmap, &text)) == 0) {
        if (text) {
            out += text;
            free(text);
        } else if (mtmd_bitmap_is_audio(bitmap)) {
            out += "{" + std::to_string(mtmd_bitmap_get_n_bytes(bitmap) / sizeof(float)) + "}";
            mtmd_bitmap_free(bitmap);
        } else {
            const unsigned char * data = mtmd_bitmap_get_data(bitmap);
            out += "[" + std::to_string(data[0] | data[1] << 8) + "]";
            mtmd_bitmap_free(bitmap);
        }
    }
    t.assert_equal("end of stream", -1, ret);
    return out;
}

MAKE_TEST(test_video_sequence_qwen3vl) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { source video, expected frame size and sequence from Qwen3VLProcessor (transformers 4.57.1) }
    const std::vector<std::tuple<mtmd_helper_video_stream_info, mtmd_image_size, std::string>> cases = {
        { {  720, 358, 24.0f, 240, -1.0f }, { 704, 352 },
            "<0.3 seconds>[0][13]<1.3 seconds>[25][38]<2.4 seconds>[50][63]<3.4 seconds>[75][88]<4.5 seconds>[101][113]"
            "<5.5 seconds>[126][138]<6.6 seconds>[151][164]<7.6 seconds>[176][189]<8.6 seconds>[201][214]<9.7 seconds>[226][239]" },
        // odd frame count: the last group repeats its last frame
        { {  640, 480, 10.0f,  35, -1.0f }, { 640, 480 },
            "<0.3 seconds>[0][6]<1.4 seconds>[11][17]<2.5 seconds>[23][28]<3.4 seconds>[34]" },
        // fewer frames than the minimum of 4
        { {  320, 240, 30.0f,   3, -1.0f }, { 320, 256 },
            "<0.0 seconds>[0][1]<0.1 seconds>[2]" },
        { { 1280, 720, 30000.0f / 1001.0f, 300, -1.0f }, { 1280, 704 },
            "<0.3 seconds>[0][16]<1.3 seconds>[31][47]<2.4 seconds>[63][79]<3.4 seconds>[94][110]<4.5 seconds>[126][142]"
            "<5.5 seconds>[157][173]<6.6 seconds>[189][205]<7.6 seconds>[220][236]<8.7 seconds>[252][268]<9.7 seconds>[283][299]" },
    };

    for (const auto & [src, expected_size, expected] : cases) {
        const std::string name = std::to_string(src.n_frames) + " frames of " + std::to_string(src.width) + "x" + std::to_string(src.height);
        const mtmd_video_config cfg = mtmd_video_config_init(MTMD_VIDEO_TEMPLATE_QWEN3VL, &preproc, src.width, src.height, src.n_frames, src.fps);
        test_video_source video(src.n_frames);
        video.configure(cfg, src, 0.0f);
        video.src_alive = true;
        t.assert_equal(name + " frame size", image_size_to_str(expected_size), image_size_to_str({ (int) video.info.width, (int) video.info.height }));
        t.assert_equal(name + " sequence", expected, video_sequence_to_str(t, video));
    }
}

// the soundtrack of each group comes after its frames
MAKE_TEST(test_video_sequence_lfm3_omni) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_lfm3vl preproc(hparams);

    const mtmd_helper_video_stream_info src = { 64, 64, 2.0f, 9, -1.0f };
    const mtmd_video_config cfg = mtmd_video_config_init(MTMD_VIDEO_TEMPLATE_LFM3_OMNI, &preproc, src.width, src.height, src.n_frames, src.fps);
    test_video_source video(src.n_frames);
    video.configure(cfg, src, 0.0f);
    video.src_alive = true;
    // the video is 4.5 seconds long, the rest of the soundtrack is dropped
    const std::vector<float> pcm(500, 0.0f);
    video.set_soundtrack(pcm.data(), pcm.size(), 100);

    t.assert_equal("sequence",
        std::string("<0.2 seconds>[0][1]{100}<1.2 seconds>[2][3]{100}<2.2 seconds>[4][5]{100}<3.2 seconds>[6][7]{100}<4.0 seconds>[8]{50}"),
        video_sequence_to_str(t, video));
}

// a source that gives every frame: the frames of fps_target are picked by index
MAKE_TEST(test_video_sequence_sample_by_index) {
    const mtmd_video_config cfg = { MTMD_VIDEO_TEMPLATE_DEFAULT, 0.0f, 0, 0, 0 };

    // { source video, frames in the source, expected sequence, expected number of skipped frames }
    const std::vector<std::tuple<mtmd_helper_video_stream_info, int32_t, std::string, int32_t>> cases = {
        { { 64, 64, 8.0f, 16, -1.0f }, 16, "Video:[0][0m0.00s][4][8][0m1.00s][12]", 9 },
        // unknown length: every frame is kept
        { { 64, 64, 8.0f, -1, -1.0f },  3, "Video:[0][0m0.00s][1][2]", 0 },
    };

    for (const auto & [src, n_frames, expected, expected_skipped] : cases) {
        const std::string name = std::to_string(src.n_frames) + " frames";
        test_video_source video(n_frames);
        video.timestamp_interval_ms = 1000;
        video.configure(cfg, src, 2.0f);
        video.sample_by_index(src);
        video.src_alive = true;
        t.assert_equal(name + " sequence", expected, video_sequence_to_str(t, video));
        t.assert_equal(name + " skipped", expected_skipped, video.n_skipped);
    }
}

//
// mtmd_audio
//

MAKE_TEST(test_audio_preprocessor_whisper_chunks) {
    mtmd_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 400;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_preprocessor_whisper preproc(hparams, sched.get());
    preproc.initialize();

    // { sample count, expected chunks }, one chunk of 3000 frames covers 480000 samples
    const std::vector<std::pair<size_t, size_t>> cases = {
        {       0, 0 },
        {       1, 1 },
        {     200, 1 },
        {     201, 1 },
        {   32000, 1 },
        {  479834, 1 },
        {  479839, 1 },
        {  479840, 1 },
        {  479999, 1 },
        {  480000, 1 },
        {  480001, 2 },
        {  480159, 2 },
        {  480160, 2 },
        {  959840, 2 },
        {  959999, 2 },
        {  960000, 2 },
        {  960001, 3 },
        { 1440000, 3 },
    };

    for (const auto & [n_samples, expected] : cases) {
        const std::string name = std::to_string(n_samples) + " samples";
        std::vector<float> samples(n_samples, 0.0f);
        if (n_samples > 0) {
            samples.back() = 0.5f;
        }
        mtmd_audio_preproc_out out = preproc.preprocess(samples.data(), samples.size());
        t.assert_equal("chunks for " + name, expected, out.entries.size());
        for (const auto & mel : out.entries) {
            t.assert_equal("frames for " + name, 3000, mel.nx());
            t.assert_equal("mel bins for " + name, 128, mel.ny());
        }
    }
}

MAKE_TEST(test_audio_preprocessor_qwen3a_tail) {
    mtmd_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 400;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_preprocessor_qwen3a preproc(hparams, sched.get());
    preproc.initialize();

    // one 800-frame window covers 128000 samples (hop 160), so longer audio is split;
    // the last window is emitted with its exact frame count, the graph pads the final 100-frame chunk
    // { sample count, expected n_len of each output window }
    const std::vector<std::pair<size_t, std::vector<int64_t>>> cases = {
        {       0, {}          },
        {       1, {1}         },
        {   32000, {200}       },
        {  128000, {800}       },
        {  128160, {800, 1}    },
        {  168000, {800, 250}  },
        {  170080, {800, 263}  },
        {  176000, {800, 300}  },
    };

    for (const auto & [n_samples, expected] : cases) {
        const std::string name = std::to_string(n_samples) + " samples";
        std::vector<float> samples(n_samples, 0.0f);
        if (n_samples > 0) {
            samples.back() = 0.5f;
        }
        mtmd_audio_preproc_out out = preproc.preprocess(samples.data(), samples.size());
        t.assert_equal("windows for " + name, expected.size(), out.entries.size());
        for (size_t i = 0; i < out.entries.size(); i++) {
            t.assert_equal("frames for " + name, expected[i], out.entries[i].nx());
            t.assert_equal("mel bins for " + name, 128, out.entries[i].ny());
        }
    }
}

// audio rows are zero-padded to the (deepstack) vision width, e.g. Qwen3-Omni
MAKE_TEST(test_audio_embd_pad_rows) {
    {
        // one row, 2 -> 8
        std::vector<float> embd = {1.f, 2.f};
        mtmd_audio_embd_pad_rows(embd, 1, 2, 8);
        t.assert_equal("one row size", (size_t) 8, embd.size());
        const std::vector<float> want = {1.f, 2.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        bool content = embd.size() == want.size();
        for (size_t i = 0; i < embd.size() && i < want.size(); ++i) {
            content = content && embd[i] == want[i];
        }
        t.assert_true("one row zero-padded", content);
    }
    {
        // three rows, 4 -> 8: rows must keep their order and never leak into each other
        const size_t n_tokens = 3, n_embd_row = 4, n_embd_out = 8;
        std::vector<float> embd;
        for (size_t i = 0; i < n_tokens * n_embd_row; ++i) {
            embd.push_back((float) i);
        }
        mtmd_audio_embd_pad_rows(embd, n_tokens, n_embd_row, n_embd_out);
        t.assert_equal("three rows size", n_tokens * n_embd_out, embd.size());
        bool content = embd.size() == n_tokens * n_embd_out;
        for (size_t i = 0; i < n_tokens && content; ++i) {
            for (size_t j = 0; content && j < n_embd_out; ++j) {
                const float want = j < n_embd_row ? (float) (i * n_embd_row + j) : 0.0f;
                content = content && embd[i * n_embd_out + j] == want;
            }
        }
        t.assert_true("three rows content", content);
    }
    {
        // no-op when the widths match
        std::vector<float> embd = {1.f, 2.f, 3.f, 4.f};
        mtmd_audio_embd_pad_rows(embd, 2, 2, 2);
        t.assert_equal("identity size", (size_t) 4, embd.size());
        t.assert_true("identity content", embd == std::vector<float>({1.f, 2.f, 3.f, 4.f}));
    }
    {
        // no rows: nothing to pad, and the row 0 fill must not touch out-of-bounds memory
        std::vector<float> embd;
        mtmd_audio_embd_pad_rows(embd, 0, 2, 8);
        t.assert_equal("zero rows size", (size_t) 0, embd.size());
    }
}

MAKE_TEST(test_audio_preprocessor_conformer) {
    mtmd_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 512;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    // 0.4 s of tones, 0.2 s of silence, 0.4 s of a quiet tone
    const double pi = 3.14159265358979323846;
    const int sr = hparams.audio_sample_rate;
    std::vector<float> samples(sr, 0.0f);
    for (int i = 0; i < sr; i++) {
        const double ts = (double) i / sr;
        if (i < 0.4 * sr) {
            samples[i] = (float) (0.3 * std::sin(2 * pi * 300 * ts) + 0.2 * std::sin(2 * pi * 1200 * ts) + 0.1 * std::sin(2 * pi * 3500 * ts));
        } else if (i >= 0.6 * sr) {
            samples[i] = (float) (1e-3 * std::sin(2 * pi * 800 * ts));
        }
    }

    // reference values from NeMo AudioToMelSpectrogramPreprocessor (liquid-audio 1.3.0)
    // { mel bin, frame, value }
    const std::vector<std::tuple<int, int, float>> cases = {
        {   8,  0,  3.6104f }, // tones
        {  24, 50, -0.6371f }, // silence
        {  24, 60, -0.0476f }, // silence -> quiet tone
        { 100, 20, -0.0913f }, // tones, high bin
    };

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    // the result must not depend on the number of threads
    for (int n_threads : { 1, 4, 7 }) {
        mtmd_audio_preprocessor_conformer preproc(hparams, sched.get());
        preproc.mel_config.n_threads = n_threads;
        preproc.initialize();
        mtmd_audio_preproc_out out = preproc.preprocess(samples.data(), samples.size());
        if (!t.assert_true("preprocess", !out.entries.empty() && preproc.compute(out))) {
            return;
        }
        const mtmd_image_f32 & mel = out.entries[0];
        t.assert_equal("n_len", 101, mel.nx());

        for (const auto & [bin, frame, expected] : cases) {
            const float actual = mel.get_ro_buf()[bin * mel.nx() + frame];
            t.assert_true("mel[" + std::to_string(bin) + "][" + std::to_string(frame) + "] = " + std::to_string(actual) + ", expected " + std::to_string(expected), std::fabs(actual - expected) < 1e-3f);
        }
    }
}

MAKE_TEST(test_audio_preprocessor_threads) {
    mtmd_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 512;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    // chirp: every frame has a different content
    std::vector<float> samples(hparams.audio_sample_rate * 5);
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = (float) (0.3 * std::sin(0.05 * i + 2e-6 * i * i));
    }

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_preprocessor_conformer preproc(hparams, sched.get());
    preproc.initialize();
    // tokenize only gets the shapes, encode must get the same ones
    mtmd_audio_preproc_out ref = preproc.preprocess(samples.data(), samples.size());
    if (!t.assert_true("preprocess", ref.entries.size() == 1 && ref.needs_compute())) {
        return;
    }
    const mtmd_image_size shape = ref.entries[0].get_size();
    if (!t.assert_true("compute", preproc.compute(ref))) {
        return;
    }
    t.assert_true("shape", ref.entries.size() == 1 && ref.entries[0].get_size() == shape);
    t.assert_true("computed", !ref.needs_compute());

    // frames are independent, so the whole output must be bit-exact with the single-threaded one
    for (int n_threads : { 4, 12 }) {
        preproc.mel_config.n_threads = n_threads;
        mtmd_audio_preproc_out out = preproc.preprocess(samples.data(), samples.size());
        const bool ok = preproc.compute(out);
        t.assert_true("n_threads = " + std::to_string(n_threads), ok && out.entries[0].get_ro_buf() == ref.entries[0].get_ro_buf());
    }
}

MAKE_TEST(test_audio_log_mel_precision) {
    const int n_mel    = 80;
    const int n_fft    = 400;
    const int hop      = 160;
    const int n_frames = 200;

    mtmd_audio_cache cache;
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
    cache.fill_mel_filterbank_matrix(n_mel, n_fft, 16000);

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_mel_config config;
    config.sched      = sched.get();
    config.n_threads  = 2;
    config.n_mel      = n_mel;
    config.n_fft_bins = 1 + n_fft / 2;
    config.hop_length = hop;
    config.cache      = &cache;

    // a loud tone next to a 74 dB weaker one: rounding the DFT inputs to F16 or TF32 loses the weak one
    const double pi = 3.14159265358979323846;
    std::vector<float> samples((size_t) (n_frames - 1) * hop + n_fft);
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = (float) (0.5 * std::sin(2 * pi * 200 * i / 16000) + 1e-4 * std::sin(2 * pi * 6000 * i / 16000));
    }

    std::vector<float> out((size_t) n_frames * n_mel);
    if (!t.assert_true("log mel", mtmd_audio_log_mel(config, samples.data(), cache.hann_window.data(), n_frames, out.data()))) {
        return;
    }

    const int n_bins = n_fft / 2 + 1;
    double max_diff = 0.0;
    std::vector<double> power(n_bins);
    for (int i = 0; i < n_frames; i++) {
        for (int k = 0; k < n_bins; k++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < n_fft; j++) {
                const double x = (double) cache.hann_window[j] * samples[(size_t) i * hop + j];
                re += x * std::cos(2 * pi * j * k / n_fft);
                im -= x * std::sin(2 * pi * j * k / n_fft);
            }
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < n_mel; m++) {
            double sum = 0.0;
            for (int k = 0; k < n_bins; k++) {
                sum += power[k] * cache.filters.data[(size_t) m * n_bins + k];
            }
            const double expected = std::log10(std::max(sum, (double) config.mel_floor));
            max_diff = std::max(max_diff, std::fabs(expected - out[(size_t) m * n_frames + i]));
        }
    }
    t.assert_true("max_diff = " + std::to_string(max_diff), max_diff < 0.05);
}

MAKE_TEST(test_audio_log_mel_blocks) {
    const int n_mel    = 80;
    const int n_fft    = 400;
    const int hop      = 160;
    const int n_frames = 8192 + 100; // long audio is split into blocks, 8192 is a block boundary

    mtmd_audio_cache cache;
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
    cache.fill_mel_filterbank_matrix(n_mel, n_fft, 16000);

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_mel_config config;
    config.sched       = sched.get();
    config.n_threads   = 2;
    config.n_mel       = n_mel;
    config.n_fft_bins  = 1 + n_fft / 2;
    config.hop_length  = hop;
    config.cache       = &cache;

    std::vector<float> samples((size_t) (n_frames - 1) * hop + n_fft);
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = (float) (0.3 * std::sin(0.05 * i + 1e-6 * i * i));
    }

    // frames are independent: the frames around the seam must not change when computed on their own
    // not bit-exact, matmul kernels may round differently depending on the shape
    const int off   = 8192 - 50;
    const int n_sub = n_frames - off;
    std::vector<float> all((size_t) n_frames * n_mel);
    std::vector<float> sub((size_t) n_sub * n_mel);
    const float * window = cache.hann_window.data();
    if (!t.assert_true("all", mtmd_audio_log_mel(config, samples.data(), window, n_frames, all.data())) ||
        !t.assert_true("sub", mtmd_audio_log_mel(config, samples.data() + (size_t) off * hop, window, n_sub, sub.data()))) {
        return;
    }

    float max_diff = 0.0f;
    for (int j = 0; j < n_mel; j++) {
        for (int i = 0; i < n_sub; i++) {
            max_diff = std::max(max_diff, std::fabs(all[(size_t) j * n_frames + off + i] - sub[(size_t) j * n_sub + i]));
        }
    }
    t.assert_true("max_diff = " + std::to_string(max_diff), max_diff < 1e-5f);
}

//
// mtmd_helper_resampler
//

static std::vector<float> make_tone(double freq, int rate, size_t n) {
    const double pi = 3.14159265358979323846;
    std::vector<float> x(n);
    for (size_t i = 0; i < n; i++) {
        x[i] = (float) (0.5 * std::sin(2 * pi * freq * i / rate));
    }
    return x;
}

// amplitude of the freq component, skipping the edges
static double tone_amplitude(const std::vector<float> & x, double freq, int rate) {
    const double pi = 3.14159265358979323846;
    const size_t skip = rate / 10;
    double re = 0.0, im = 0.0;
    for (size_t i = skip; i < x.size() - skip; i++) {
        re += x[i] * std::cos(2 * pi * freq * i / rate);
        im += x[i] * std::sin(2 * pi * freq * i / rate);
    }
    return 2.0 * std::sqrt(re * re + im * im) / (x.size() - 2 * skip);
}

MAKE_TEST(test_audio_fft) {
    // the sizes in use: powers of two, and an odd part (400 = 16 * 25, 736 = 32 * 23, 1920 = 128 * 15)
    // plus small edge cases: 4 = gather + one stage, 6 = n_odd 3 with n_sub 2, 15 = odd composite with n_sub 1
    const int sizes[] = { 1, 2, 3, 4, 6, 12, 15, 256, 400, 512, 736, 1920 };
    const double pi = 3.14159265358979323846;
    for (int n : sizes) {
        mtmd_audio_cache cache;
        cache.fill_sin_cos_table(n);
        // phase offset so that x[0] != 0 (n = 1 would otherwise compare all zeros)
        std::vector<float> x(2 * n);
        for (int i = 0; i < 2 * n; i++) {
            x[i] = (float) std::sin(0.37 * i + 0.001 * i * i + 0.5);
        }
        std::vector<float> out(8 * n);
        for (bool inv : { false, true }) {
            // input sized exactly as documented so that sanitizers catch any overread
            const std::vector<float> in(x.begin(), x.begin() + (inv ? 2 * n : n));
            if (inv) {
                mtmd_audio_ifft(cache, in.data(), n, out.data());
            } else {
                mtmd_audio_fft(cache, in.data(), n, out.data());
            }
            double max_err = 0.0, max_ref = 0.0;
            for (int k = 0; k < n; k++) {
                double re = 0.0, im = 0.0;
                for (int j = 0; j < n; j++) {
                    const double theta = (inv ? 2 : -2) * pi * (double) ((int64_t) j * k % n) / n;
                    const double a = inv ? x[2 * j] : x[j];
                    const double b = inv ? x[2 * j + 1] : 0.0;
                    re += a * std::cos(theta) - b * std::sin(theta);
                    im += a * std::sin(theta) + b * std::cos(theta);
                }
                if (inv) {
                    re /= n;
                    im /= n;
                }
                max_err = std::max({ max_err, std::fabs(re - out[2 * k]), std::fabs(im - out[2 * k + 1]) });
                max_ref = std::max({ max_ref, std::fabs(re), std::fabs(im) });
            }
            t.assert_true(std::string(inv ? "ifft" : "fft") + " n = " + std::to_string(n) + ", relative error " + std::to_string(max_err / max_ref),
                          max_ref > 0.0 && max_err <= 1e-5 * max_ref);
        }

        // round trip: ifft(fft(x)) == x for real x
        std::vector<float> spec(8 * n);
        mtmd_audio_fft(cache, x.data(), n, spec.data());
        const std::vector<float> spec_in(spec.begin(), spec.begin() + 2 * n);
        mtmd_audio_ifft(cache, spec_in.data(), n, out.data());
        double max_err = 0.0, max_ref = 0.0;
        for (int k = 0; k < n; k++) {
            max_err = std::max({ max_err, (double) std::fabs(out[2 * k] - x[k]), (double) std::fabs(out[2 * k + 1]) });
            max_ref = std::max(max_ref, (double) std::fabs(x[k]));
        }
        t.assert_true("fft round trip n = " + std::to_string(n) + ", relative error " + std::to_string(max_err / max_ref),
                      max_ref > 0.0 && max_err <= 1e-5 * max_ref);
    }
}

static std::vector<float> resample_chunked(mtmd_helper_resampler * rs, const std::vector<float> & in, size_t chunk) {
    std::vector<float> res;
    for (size_t off = 0; off < in.size(); off += chunk) {
        const float * out = nullptr;
        const int64_t n = mtmd_helper_resampler_process(rs, in.data() + off, std::min(chunk, in.size() - off), &out);
        if (n < 0) {
            return {};
        }
        res.insert(res.end(), out, out + n);
    }
    return res;
}

MAKE_TEST(test_helper_resampler) {
    const int rate_out = 16000;
    for (int rate_in : { 8000, 24000, 44100, 48000 }) {
        const std::string name = std::to_string(rate_in) + " -> " + std::to_string(rate_out);
        const std::vector<float> in = make_tone(440, rate_in, (size_t) rate_in * 2);

        mtmd_helper::resampler_ptr rs_all(mtmd_helper_resampler_init(rate_in, rate_out));
        mtmd_helper::resampler_ptr rs_chk(mtmd_helper_resampler_init(rate_in, rate_out));
        if (!t.assert_true(name + " init", rs_all && rs_chk)) {
            continue;
        }
        const std::vector<float> all = resample_chunked(rs_all.get(), in, in.size());
        const std::vector<float> chk = resample_chunked(rs_chk.get(), in, 1234); // odd size, not a multiple of the ratio

        t.assert_equal(name + " n_samples", (size_t) rate_out * 2, all.size());
        t.assert_true(name + " chunked == one-shot", all == chk);

        const double amp = tone_amplitude(all, 440, rate_out);
        t.assert_true(name + " amplitude = " + std::to_string(amp), std::fabs(amp - 0.5) < 0.02);
    }

    // above the output Nyquist: 10 kHz at 48 kHz aliases to 6 kHz at 16 kHz, the low-pass filter must cut it
    {
        mtmd_helper::resampler_ptr rs(mtmd_helper_resampler_init(48000, rate_out));
        const std::vector<float> out = resample_chunked(rs.get(), make_tone(10000, 48000, 48000 * 2), 4800);
        const double db = 20 * std::log10(tone_amplitude(out, 6000, rate_out) / 0.5);
        t.assert_true("aliasing = " + std::to_string(db) + " dB", db < -15); // about -20 dB with lpfOrder = 8, -10 dB with the default
    }

    // same rate: no copy
    {
        mtmd_helper::resampler_ptr rs(mtmd_helper_resampler_init(rate_out, rate_out));
        const std::vector<float> in = make_tone(440, rate_out, 1000);
        const float * out = nullptr;
        const int64_t n = rs ? mtmd_helper_resampler_process(rs.get(), in.data(), in.size(), &out) : -1;
        t.assert_true("passthrough", n == (int64_t) in.size() && out == in.data());
    }

    t.assert_true("invalid rate", mtmd_helper_resampler_init(0, rate_out) == nullptr);
}

//
// kokoro
//

// a dictionary for tts_dict(): entries in any order, sorted here
static common_tts_dict kokoro_dict(std::vector<std::pair<std::string, std::string>> entries) {
    std::sort(entries.begin(), entries.end());
    common_tts_dict dict;
    for (auto & e : entries) {
        dict.keys.push_back(e.first);
        dict.values.push_back(e.second);
    }
    return dict;
}

// the "tts" template with small dictionaries: a few lexicon words, fixed tags, and a model for unknown words over the letters z a b i n g
MAKE_TEST(test_kokoro_tts_template) {
    std::string path = __FILE__;
    const size_t pos = path.find_last_of("/\\");
    path = (pos == std::string::npos ? std::string(".") : path.substr(0, pos)) + "/../models/templates/hexgrad-Kokoro-82M-tts.jinja";
    std::ifstream fs(path, std::ios_base::binary);
    if (!t.assert_true("template file is readable: " + path, fs.is_open())) {
        return;
    }
    const std::string tmpl((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());

    const auto dicts = std::make_shared<const common_tts_dicts>(common_tts_dicts{
        {"gold", kokoro_dict({
            {"hello", "\"h\xc9\x99l\xcb\x88O\""},
            {"world", "\"w\xcb\x88\xc9\x9c\xc9\xb9ld\""},
            {"I", "\"\xcb\x88I\""},
            {"read", "{\"ADJ\":\"\xc9\xb9\xcb\x88\xc9\x9b" "d\",\"DEFAULT\":\"\xc9\xb9\xcb\x88id\",\"VBD\":\"\xc9\xb9\xcb\x88\xc9\x9b" "d\",\"VBN\":\"\xc9\xb9\xcb\x88\xc9\x9b" "d\",\"VBP\":\"\xc9\xb9\xcb\x88\xc9\x9b" "d\"}"},
            {"it", "\"\xc9\xaat\""},
            {"three", "\"\xce\xb8\xc9\xb9\xcb\x88i\""},
            {"cat", "\"k\xcb\x88\xc3\xa6t\""},
            {"walk", "\"w\xcb\x88\xc9\x94k\""},
            {"the", "\"\xc3\xb0i\""},
            {"Z", "\"z\xcb\x88i\""},
            {"'s", "\"s\""},
            {"a", "\"A\""},
            {"and", "\"\xc3\xa6nd\""},
            {"is", "\"\xc9\xaaz\""},
        })},
        {"silver", kokoro_dict({
        })},
        {"gold_gb", kokoro_dict({
            {"hello", "\"h\xc9\x99l\xcb\x88Q\""},
            {"world", "\"w\xcb\x88\xc9\x9c\xcb\x90ld\""},
            {"walk", "\"w\xcb\x88\xc9\x94\xcb\x90k\""},
        })},
        {"silver_gb", kokoro_dict({
        })},
        {"pos_classes", kokoro_dict({
            {"", "[\"NN\",\"NNP\",\"PRP\",\"VBD\"]"},
        })},
        {"pos_tagdict", kokoro_dict({
            {"I", "\"PRP\""},
            {"read", "\"VBD\""},
            {"it", "\"PRP\""},
            {".", "\".\""},
            {",", "\",\""},
        })},
        {"pos_weights", kokoro_dict({
            {"bias", "{\"c0\":1.0}"},
        })},
        {"lts", kokoro_dict({
            {"z", "{\"z\":0.1}"},
            {"b", "{\"b\":0.1}"},
            {"i", "{\"\xc9\xaa\":0.1}"},
            {"n", "{\"\xc5\x8b\":0.1}"},
            {"g", "{\"\":0.1}"},
            {"a", "{\"\xcb\x88\xc3\xa6\":0.1,\"\xc3\xa6\":0.06}"},
            {"z:z a", "{\"\xcb\x88\xc3\xa6\":0.2,\"\xc3\xa6\":0.01}"},
            {"$", "{\"\":0.2}"},
        })},
        {"lts_gb", kokoro_dict({
            {"z", "{\"z\":0.1}"},
            {"b", "{\"b\":0.1}"},
            {"i", "{\"\xc9\xaa\":0.1}"},
            {"n", "{\"\xc5\x8b\":0.1}"},
            {"g", "{\"\":0.1}"},
            {"a", "{\"\xcb\x88\xc9\x91\xcb\x90\":0.1,\"\xc9\x91\xcb\x90\":0.06}"},
            {"z:z a", "{\"\xcb\x88\xc9\x91\xcb\x90\":0.2,\"\xc9\x91\xcb\x90\":0.01}"},
            {"$", "{\"\":0.2}"},
        })},
    });

    // voice, text, expected phonemes
    const std::vector<std::array<std::string, 3>> cases = {
        // words of the lexicon
        { "af_heart", "Hello world.", "h\xc9\x99l\xcb\x88O w\xcb\x88\xc9\x9c\xc9\xb9ld." },
        // the pronunciation depends on the part of speech
        { "af_heart", "I read it.", "\xcb\x8cI \xc9\xb9\xcb\x88\xc9\x9b" "d \xc9\xaat." },
        // a number, and the -s suffix rule
        { "af_heart", "3 cats", "\xce\xb8\xc9\xb9\xcb\x88i k\xcb\x88\xc3\xa6ts" },
        // the -ed and -ing suffix rules
        { "af_heart", "walked, walking", "w\xcb\x88\xc9\x94kt, w\xcb\x88\xc9\x94k\xc9\xaa\xc5\x8b" },
        // not in the lexicon: predicted from the spelling
        { "af_heart", "zab", "z\xcb\x88\xc3\xa6" "b" },
        // the free search gives two primary stresses, the stress pass keeps one
        { "af_heart", "zaba", "z\xcb\x88\xc3\xa6" "b\xc3\xa6" },
        // a doubled consonant says one sound
        { "af_heart", "zabbing", "z\xcb\x88\xc3\xa6" "b\xc9\xaa\xc5\x8b" },
        // an unknown word with 's
        { "af_heart", "The zab's cat", "\xc3\xb0\xc9\x99 z\xcb\x88\xc3\xa6" "bs k\xcb\x88\xc3\xa6t" },
        // no vowel: spelled out
        { "af_heart", "zz", "z\xcb\x8ciz\xcb\x88i" },
        // an accented letter is read as its base letter
        { "af_heart", "H\xc3\xa9ll\xc3\xb3 world.", "h\xc9\x99l\xcb\x88O w\xcb\x88\xc9\x9c\xc9\xb9ld." },
        // digits glued to letters are read as a number
        { "af_heart", "3Z cats", "\xce\xb8\xc9\xb9\xcb\x88i z\xcb\x88i k\xcb\x88\xc3\xa6ts" },
        // an unknown word in mixed case is read part by part
        { "af_heart", "catWalk", "k\xcb\x88\xc3\xa6tw\xcb\x88\xc9\x94k" },
        // a british voice uses the british lexicon
        { "bf_emma", "Hello world.", "h\xc9\x99l\xcb\x88Q w\xcb\x88\xc9\x9c\xcb\x90ld." },
        // and the british model for unknown words
        { "bf_emma", "zaba", "z\xcb\x88\xc9\x91\xcb\x90" "b\xc9\x91\xcb\x90" },
        // a voice of another language takes phonemes, they pass through
        { "ef_dora", "\xcb\x88ola, m\xcb\x88undo.", "\xcb\x88ola, m\xcb\x88undo." },
    };

    jinja::lexer lexer;
    const jinja::program ast = jinja::parse_from_tokens(lexer.tokenize(tmpl));
    for (const auto & c : cases) {
        std::string out;
        try {
            jinja::context ctx(tmpl);
            common_chat_tts_norm_add_builtins(ctx, dicts);
            auto msg = jinja::mk_val<jinja::value_object>();
            msg->insert("role", jinja::mk_val<jinja::value_string>("user"));
            msg->insert("content", jinja::mk_val<jinja::value_string>(c[1]));
            auto msgs = jinja::mk_val<jinja::value_array>();
            msgs->push_back(msg);
            ctx.set_val("messages", msgs);
            ctx.set_val("language", jinja::mk_val<jinja::value_string>(""));
            ctx.set_val("voice", jinja::mk_val<jinja::value_string>(c[0]));
            jinja::runtime runtime(ctx);
            out = jinja::runtime::gather_string_parts(runtime.execute(ast))->as_string().str();
        } catch (const std::exception & e) {
            out = std::string("exception: ") + e.what();
        }
        if (!t.assert_true(c[0] + ": " + c[1], out == c[2])) {
            t.log("Expected: " + c[2]);
            t.log("Actual  : " + out);
        }
    }
}

MAKE_TEST(test_fish_dac_chunks) {
    const auto drama = MTMD_GEN_AUDIO_TYPE_DRAMA3;
    const auto fish  = MTMD_GEN_AUDIO_TYPE_FISH_S2;
    struct test_case {
        mtmd_gen_audio_type type;
        bool stream;
        size_t frames;
        std::vector<size_t> before_eos;
        std::vector<size_t> at_flush;
    };
    const std::vector<test_case> cases = {
        { drama, true,   0, {},          {} },
        { drama, true,   1, {1},         {} },
        { drama, true,   2, {1},         {1} },
        { drama, true,   7, {1},         {6} },
        { drama, true,   8, {1, 7},      {} },
        { drama, true,  17, {1, 7, 7},   {2} },
        { fish,  true,   2, {},          {2} },
        { fish,  true,   7, {7},         {} },
        { fish,  true,  17, {7, 7},      {3} },
        { drama, false,  2, {},          {2} },
        { drama, false, 70, {},          {64, 6} },
    };
    for (const auto & c : cases) {
        const std::string name = std::string(c.type == drama ? "Drama 3" : "Fish S2") +
            (c.stream ? " stream " : " full ") + std::to_string(c.frames);
        size_t n_decoded = 0;
        std::vector<size_t> chunks;
        std::vector<float> pcm;
        // A frame contains its 2048 sample indices, so a skipped or repeated frame breaks the ramp.
        auto decode = [&](size_t first, size_t n) {
            chunks.push_back(n);
            for (size_t i = first * 2048; i < (first + n) * 2048; ++i) {
                pcm.push_back((float) i);
            }
            return true;
        };
        for (size_t frames = 1; frames <= c.frames; ++frames) {
            mtmd_helper_fish_dac_decode(c.type, frames, n_decoded, c.stream, false, decode);
        }
        t.assert_true(name + " before EOS", chunks == c.before_eos);
        chunks.clear();
        mtmd_helper_fish_dac_decode(c.type, c.frames, n_decoded, c.stream, true, decode);
        t.assert_true(name + " flush", chunks == c.at_flush);
        chunks.clear();
        mtmd_helper_fish_dac_decode(c.type, c.frames, n_decoded, c.stream, true, decode);
        t.assert_true(name + " second flush", chunks.empty());
        t.assert_equal(name + " samples", c.frames * 2048, pcm.size());
        bool contiguous = true;
        for (size_t i = 0; i < pcm.size(); ++i) {
            contiguous = contiguous && pcm[i] == (float) i;
        }
        t.assert_true(name + " sample order", contiguous);
    }
}

// every frame is the constant 0.25 (only the DC bin, of magnitude n_fft * 0.25)
// the overlap-add of hann windows at a quarter hop sums to 2, their squares to 1.5: the output is 0.25 * 2 / 1.5
MAKE_TEST(test_kokoro_istft) {
    const int n_fft = 20, hop = 5, n_frames = 9;
    std::vector<float> spec((size_t) n_frames * (n_fft + 2), 0.0f);
    for (int fr = 0; fr < n_frames; fr++) {
        float * row = spec.data() + (size_t) fr * (n_fft + 2);
        // the first half of a row is log magnitudes, the second half phases
        for (int k = 0; k <= n_fft / 2; k++) {
            row[k] = k == 0 ? logf(n_fft * 0.25f) : -100.0f;
        }
    }
    std::vector<float> audio;
    mtmd_graph_kokoro::istft(spec, audio);
    t.assert_equal("samples", (size_t) (n_frames - 1) * hop, audio.size());
    // the first and last hop are covered by fewer frames
    float max_err = 0.0f;
    for (size_t i = hop; i + hop < audio.size(); i++) {
        max_err = std::max(max_err, std::fabs(audio[i] - 1.0f / 3.0f));
    }
    t.assert_true("constant signal, max error " + std::to_string(max_err), max_err < 1e-4f);
}

// 13 tokens per 100-frame chunk; the tail is ceil^3 (one halving per stride-2 conv layer)
MAKE_TEST(test_qwen3a_tokens_for_frames) {
    const std::vector<std::pair<int64_t, int64_t>> cases = {
        {    0,   0 },
        {    1,   1 },
        {   99,  13 },
        {  100,  13 },
        {  101,  14 },
        {  110,  15 },
        {  200,  26 },
        {  210,  28 },
        { 1000, 130 },
        { 1024, 133 },
    };

    for (const auto & [frames, expected] : cases) {
        const std::string name = std::to_string(frames) + " frames";
        t.assert_equal(name, expected, mtmd_graph_qwen3a::qwen3a_tokens_for_frames(frames));
    }
}

//
// main
//

int main(int argc, char ** argv) {
    testing t(std::cout);
    t.verbose = true;

    // the audio preprocessors run on the CPU backend
    ggml_backend_load_all();

    // the video helper logs every frame at debug level
    mtmd_helper_log_set([](ggml_log_level level, const char * text, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) {
            fputs(text, stderr);
        }
    }, nullptr);

    // usage: test-mtmd-impl [filter_regex]
    for (int i = 1; i < argc; i++) {
        t.set_filter(argv[i]);
    }

    for (const auto & e : test_registry::all()) {
        t.test(e.name, e.fn);
    }

    return t.summary();
}
