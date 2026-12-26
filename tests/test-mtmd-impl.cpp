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
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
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

MAKE_TEST(test_pixtral_resize_opencv) {
    mtmd_model model = {};
    auto & hp = model.hparams;
    hp.image_longest_edge = 1540;
    hp.patch_size = 14;
    hp.n_merge = 2;
    hp.image_floor_before_align = true;
    auto target = [&](int w, int h) {
        return mtmd_image_preprocessor_longest_edge::get_target_size(hp, {w, h});
    };
    t.assert_equal("floor before alignment", 84, target(2000, 110).height);
    hp.image_floor_before_align = false;
    hp.image_round_half_even = true;
    t.assert_equal("round before alignment", 112, target(2000, 110).height);
    t.assert_equal("round 84.5 to even", 84, target(3080, 169).height);
    t.assert_equal("thin image", 28, target(4000, 1).height);

    hp.patch_size = 2;
    hp.image_resize_algo = static_cast<resize_algo>(RESIZE_ALGO_BICUBIC | RESIZE_ALGO_FLAG_OPENCV);
    for (int c = 0; c < 3; ++c) {
        hp.image_mean[c] = 0.0f;
        hp.image_std[c] = 1.0f;
    }

    mtmd_image_preprocessor_longest_edge preproc(&model);
    mtmd_image_u8 img;
    img.set_size({2, 2}, false);
    img.set_pixel(1, 0, {255, 0, 0});
    img.set_pixel(0, 1, {255, 0, 0});
    const auto out = preproc.preprocess(img);
    const auto & pixels = out.entries.at(0).get_ro_buf();
    // cv2.resize(..., interpolation=cv2.INTER_CUBIC) on a float32 checkerboard
    const float expected[] = {-0.23318481f, 0.16888428f, 0.83111572f, 1.23318481f};
    for (int x = 0; x < 4; ++x) {
        t.assert_true("red " + std::to_string(x), std::abs(pixels.at(3*x) - expected[x]) < 1e-6f);
    }

    img.set_size({2, 2}, true);
    const auto placeholder = preproc.preprocess(img);
    t.assert_true("placeholder", placeholder.entries.at(0).is_placeholder());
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

MAKE_TEST(test_image_preprocessor_lfm3vl_input_max_pixels) {
    mtmd_hparams hparams;
    hparams.patch_size       = 16;
    hparams.n_merge          = 2;
    hparams.image_resize_pad = PAD_NONE;
    hparams.set_image_resize_algo(RESIZE_ALGO_BICUBIC, true);
    hparams.set_limit_image_tokens(64, 4096);
    hparams.image_input_max_pixels = 1638400;
    const mtmd_image_preprocessor_lfm3vl preproc(hparams);

    // { image size, expected size from the d1 reference: media.py cap_pixels, then its image processor }
    const std::vector<std::pair<mtmd_image_size, mtmd_image_size>> cases = {
        { { 2000, 1500 }, { 1472, 1120 } }, // capped to 1478x1108 first
        { { 4032, 3024 }, { 1472, 1120 } },
        { { 1280, 1280 }, { 1280, 1280 } }, // exactly the cap
        { { 3000,  500 }, { 3008,  512 } },
    };
    for (const auto & [size, expected] : cases) {
        mtmd_image_u8 img;
        img.set_size(size, true);
        const mtmd_image_preproc_out out = preproc.preprocess(img);
        if (!t.assert_equal(image_size_to_str(size) + " entries", (size_t) 1, out.entries.size())) {
            continue;
        }
        t.assert_equal(image_size_to_str(size), image_size_to_str(expected),
            image_size_to_str({ out.entries[0].nx(), out.entries[0].ny() }));
    }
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
// mtmd decoder positions
//

MAKE_TEST(test_decoder_pos_minicpmv4_7) {
    // transformers 5.19 MiniCPMV4_7Model.get_rope_index, five text tokens then <image>, so the chunk starts at pos_0 = 6.
    // The chat template inserts "\n" after the image. llama.cpp does not, and these rows leave that token out.
    struct test_case {
        int ov_nx, ov_ny, n_col, n_row, nx, ny;
        llama_pos pos_text; // T, H and W of the first text token after the image are all this value
        std::vector<std::array<uint32_t, 3>> pos; // {Z, H, W} for every token of the chunk. Z is the RoPE origin, not the KV slot t
    };
    const llama_pos pos_0 = 6;
    const std::vector<test_case> cases = {
        // overview 5 wide by 2 high, four 7x2 crops, canvas 14 by 4. Text starts at 20.
        { 5, 2, 2, 2, 7, 2, 20, {
            {5, 5, 5}, {5, 5, 8}, {5, 5, 11}, {5, 5, 15}, {5, 5, 18}, // overview row 0
            {5, 8, 5}, {5, 8, 8}, {5, 8, 11}, {5, 8, 15}, {5, 8, 18}, // overview row 1
            {5, 9, 19}, {5, 5, 5},                                     // </image>, <slice>
            {5, 5, 5}, {5, 5, 6}, {5, 5, 7}, {5, 5, 8}, {5, 5, 9}, {5, 5, 10}, {5, 5, 11}, // crop (0,0) row 0
            {5, 6, 5}, {5, 6, 6}, {5, 6, 7}, {5, 6, 8}, {5, 6, 9}, {5, 6, 10}, {5, 6, 11}, // crop (0,0) row 1
            {5, 6, 11}, {5, 5, 12},                                                        // </slice>, <slice>
            {5, 5, 12}, {5, 5, 13}, {5, 5, 14}, {5, 5, 15}, {5, 5, 16}, {5, 5, 17}, {5, 5, 18}, // crop (0,1) row 0
            {5, 6, 12}, {5, 6, 13}, {5, 6, 14}, {5, 6, 15}, {5, 6, 16}, {5, 6, 17}, {5, 6, 18}, // crop (0,1) row 1
            {5, 6, 18}, {5, 6, 19}, {5, 7, 5},                                              // </slice>, newline, <slice>
            {5, 7, 5}, {5, 7, 6}, {5, 7, 7}, {5, 7, 8}, {5, 7, 9}, {5, 7, 10}, {5, 7, 11}, // crop (1,0) row 0
            {5, 8, 5}, {5, 8, 6}, {5, 8, 7}, {5, 8, 8}, {5, 8, 9}, {5, 8, 10}, {5, 8, 11}, // crop (1,0) row 1
            {5, 8, 11}, {5, 7, 12},                                                        // </slice>, <slice>
            {5, 7, 12}, {5, 7, 13}, {5, 7, 14}, {5, 7, 15}, {5, 7, 16}, {5, 7, 17}, {5, 7, 18}, // crop (1,1) row 0
            {5, 8, 12}, {5, 8, 13}, {5, 8, 14}, {5, 8, 15}, {5, 8, 16}, {5, 8, 17}, {5, 8, 18}, // crop (1,1) row 1
            {5, 8, 18},                                                                        // </slice>
        } },
        // overview 4 by 3, no crops. Text starts at 10.
        { 4, 3, 0, 0, 0, 0, 10, {
            {5, 5, 5}, {5, 5, 6}, {5, 5, 7}, {5, 5, 8}, // overview row 0
            {5, 6, 5}, {5, 6, 6}, {5, 6, 7}, {5, 6, 8}, // overview row 1
            {5, 7, 5}, {5, 7, 6}, {5, 7, 7}, {5, 7, 8}, // overview row 2
            {5, 8, 9},                                 // </image>
        } },
    };

    for (const auto & tc : cases) {
        const std::string name = std::to_string(tc.ov_nx) + "x" + std::to_string(tc.ov_ny) + " overview, " +
            std::to_string(tc.n_col) + "x" + std::to_string(tc.n_row) + " crops of " +
            std::to_string(tc.nx) + "x" + std::to_string(tc.ny);
        mtmd::input_chunk_ptr chunk(mtmd_test_create_canvas_chunk(tc.ov_nx, tc.ov_ny, tc.n_col, tc.n_row, tc.nx, tc.ny));
        const mtmd_image_tokens * image_tokens = mtmd_input_chunk_get_tokens_image(chunk.get());
        const size_t n_tokens = mtmd_image_tokens_get_n_tokens(image_tokens);
        t.assert_equal(name + " token count", tc.pos.size(), n_tokens);

        // The mask orders cells by t, then (y, x) (llama_kv_cell_ext::is_2d_gt). Text must start after the last t.
        mtmd_decoder_pos prev{};
        for (size_t i = 0; i < n_tokens; i++) {
            const mtmd_decoder_pos got = mtmd_image_tokens_get_decoder_pos(image_tokens, pos_0, i);
            const auto & want = tc.pos[i];
            t.assert_equal(name + " Z " + std::to_string(i), want[0], got.z);
            t.assert_equal(name + " H " + std::to_string(i), want[1], got.y);
            t.assert_equal(name + " W " + std::to_string(i), want[2], got.x);
            if (i > 0) {
                t.assert_true(name + " order " + std::to_string(i),
                    std::tie(prev.t, prev.y, prev.x) < std::tie(got.t, got.y, got.x));
            }
            prev = got;
        }
        const llama_pos n_pos = mtmd_image_tokens_get_n_pos(image_tokens);
        t.assert_equal(name + " text position", tc.pos_text, pos_0 + n_pos);
        t.assert_true(name + " text is after the chunk", n_tokens > 0 && (llama_pos) prev.t < pos_0 + n_pos);
    }

    // one 1x1 slice: the markers need more KV positions than the 1x1 canvas, so the text starts one position after the last t
    {
        mtmd::input_chunk_ptr chunk(mtmd_test_create_canvas_chunk(1, 1, 1, 1, 1, 1));
        const mtmd_image_tokens * image_tokens = mtmd_input_chunk_get_tokens_image(chunk.get());
        const llama_pos n_pos = mtmd_image_tokens_get_n_pos(image_tokens);
        t.assert_equal("1x1 slice: text starts after the last KV position", (llama_pos) 4, n_pos);
        const size_t n_tokens = mtmd_image_tokens_get_n_tokens(image_tokens);
        const mtmd_decoder_pos last = mtmd_image_tokens_get_decoder_pos(image_tokens, pos_0, n_tokens - 1);
        t.assert_true("1x1 slice: the chunk ends before the text", (llama_pos) last.t < pos_0 + n_pos);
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

MAKE_TEST(test_video_frame_indices_muse_glimmer) {
    // { source frames, fps, sample count, sample position, expected index from torch.linspace(...).long() }
    const std::vector<std::tuple<int32_t, float, int32_t, int32_t, int32_t>> cases = {
        {     1, 30.0f,   1,   0,     0 },
        {   360, 60.0f,  12,   2,    65 },
        {   456, 24.0f,  38,  18,   221 },
        {  2000, 25.0f, 160,  80,  1005 },
        {   706, 24.0f,  58,  19,   234 },
        {   344, 30.0f,  22,  15,   245 },
        { 25339, 30.0f, 600, 396, 16750 },
    };

    for (const auto & [n_frames, fps, n, pos, expected] : cases) {
        const mtmd_helper_video_stream_info src = { 64, 64, fps, n_frames, -1.0f, 0, 0 };
        const mtmd_video_config cfg = mtmd_video_config_init(MTMD_VIDEO_TEMPLATE_MUSE_GLIMMER, nullptr, src.width, src.height, n_frames, fps);
        test_video_source video(n_frames);
        video.configure(cfg, src, 0.0f);
        const std::string name = std::to_string(n_frames) + " frames";
        if (t.assert_equal(name + " sample count", (size_t) n, video.frame_indices.size())) {
            t.assert_equal(name + " first", 0, video.frame_indices.front());
            t.assert_equal(name + " last", n_frames - 1, video.frame_indices.back());
            t.assert_equal(name + " sample " + std::to_string(pos), expected, video.frame_indices[pos]);
        }
    }
}

MAKE_TEST(test_video_sequence_qwen3vl) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { source video, expected frame size and sequence from Qwen3VLProcessor (transformers 4.57.1) }
    const std::vector<std::tuple<mtmd_helper_video_stream_info, mtmd_image_size, std::string>> cases = {
        { {  720, 358, 24.0f, 240, -1.0f, 0, 0 }, { 704, 352 },
            "<0.3 seconds>[0][13]<1.3 seconds>[25][38]<2.4 seconds>[50][63]<3.4 seconds>[75][88]<4.5 seconds>[101][113]"
            "<5.5 seconds>[126][138]<6.6 seconds>[151][164]<7.6 seconds>[176][189]<8.6 seconds>[201][214]<9.7 seconds>[226][239]" },
        // odd frame count: the last group repeats its last frame
        { {  640, 480, 10.0f,  35, -1.0f, 0, 0 }, { 640, 480 },
            "<0.3 seconds>[0][6]<1.4 seconds>[11][17]<2.5 seconds>[23][28]<3.4 seconds>[34]" },
        // fewer frames than the minimum of 4
        { {  320, 240, 30.0f,   3, -1.0f, 0, 0 }, { 320, 256 },
            "<0.0 seconds>[0][1]<0.1 seconds>[2]" },
        { { 1280, 720, 30000.0f / 1001.0f, 300, -1.0f, 0, 0 }, { 1280, 704 },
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

// vllm-d3: at most 32 frames, each at most 196 tokens (200704 pixels)
MAKE_TEST(test_video_sequence_vllm_d3) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.video_max_frames       = 32;
    hparams.video_max_frame_tokens = 196;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { source video, expected frame size and sequence from d3_runtime.py (Qwen3VLProcessor, transformers 5.17.0) }
    const std::vector<std::tuple<mtmd_helper_video_stream_info, mtmd_image_size, std::string>> cases = {
        { {  640,  360,  8.0f,  32, -1.0f, 0, 0 }, { 576, 320 },
            "<0.2 seconds>[0][4]<1.4 seconds>[9][13]<2.5 seconds>[18][22]<3.6 seconds>[27][31]" },
        { {  640,  360, 30.0f, 300, -1.0f, 0, 0 }, { 576, 320 },
            "<0.3 seconds>[0][16]<1.3 seconds>[31][47]<2.4 seconds>[63][79]<3.4 seconds>[94][110]<4.5 seconds>[126][142]"
            "<5.5 seconds>[157][173]<6.6 seconds>[189][205]<7.6 seconds>[220][236]<8.7 seconds>[252][268]<9.7 seconds>[283][299]" },
        // 40 frames at 2 fps, capped to 32
        { {  640,  360, 30.0f, 600, -1.0f, 0, 0 }, { 576, 320 },
            "<0.3 seconds>[0][19]<1.6 seconds>[39][58]<2.9 seconds>[77][97]<4.2 seconds>[116][135]<5.5 seconds>[155][174]"
            "<6.8 seconds>[193][213]<8.1 seconds>[232][251]<9.3 seconds>[271][290]<10.6 seconds>[309][328]<11.9 seconds>[348][367]"
            "<13.2 seconds>[386][406]<14.5 seconds>[425][444]<15.8 seconds>[464][483]<17.1 seconds>[502][522]<18.4 seconds>[541][560]"
            "<19.6 seconds>[580][599]" },
        // odd frame count: the last group repeats its last frame
        { { 1920, 1080, 30.0f, 225, -1.0f, 0, 0 }, { 576, 320 },
            "<0.3 seconds>[0][16]<1.3 seconds>[32][48]<2.4 seconds>[64][80]<3.5 seconds>[96][112]<4.5 seconds>[128][144]"
            "<5.6 seconds>[160][176]<6.7 seconds>[192][208]<7.5 seconds>[224]" },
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

    const mtmd_helper_video_stream_info src = { 64, 64, 2.0f, 9, -1.0f, 0, 0 };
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
        { { 64, 64, 8.0f, 16, -1.0f, 0, 0 }, 16, "Video:[0][0m0.00s][4][8][0m1.00s][12]", 9 },
        // unknown length: every frame is kept
        { { 64, 64, 8.0f, -1, -1.0f, 0, 0 },  3, "Video:[0][0m0.00s][1][2]", 0 },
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
// mtmd_helper image
//

static std::vector<unsigned char> make_valid_2x1_png() {
    return {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01,
        0x08, 0x02, 0x00, 0x00, 0x00, 0x7b, 0x40, 0xe8, 0xdd, 0x00, 0x00, 0x00,
        0x0f, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xe4, 0x12, 0x91, 0x93,
        0x93, 0x93, 0x03, 0x00, 0x01, 0xda, 0x00, 0x98, 0xd4, 0x83, 0x6e, 0xe9,
        0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42, 0x60, 0x82,
    };
}

MAKE_TEST(test_helper_image_formats) {
    struct image_case {
        std::string name;
        std::vector<unsigned char> data;
        uint32_t width;
        uint32_t height;
    };

    // 2x1 images with pixels (10, 20, 30) and (40, 50, 60)
    const std::vector<image_case> cases = {
        {
            "png",
            make_valid_2x1_png(),
            2,
            1,
        },
        {
            "png alpha",
            {
                0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
                0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01,
                0x08, 0x06, 0x00, 0x00, 0x00, 0xf4, 0x22, 0x7f, 0x8a, 0x00, 0x00, 0x00,
                0x11, 0x49, 0x44, 0x41, 0x54, 0x78, 0x9c, 0x63, 0xe4, 0x12, 0x91, 0x63,
                0x90, 0x93, 0x93, 0x6b, 0x00, 0x00, 0x03, 0x30, 0x01, 0x18, 0x67, 0x1a,
                0x0c, 0x7b, 0x00, 0x00, 0x00, 0x00, 0x49, 0x45, 0x4e, 0x44, 0xae, 0x42,
                0x60, 0x82,
            },
            2,
            1,
        },
        {
            "gif",
            {
                0x47, 0x49, 0x46, 0x38, 0x37, 0x61, 0x02, 0x00, 0x01, 0x00, 0x81, 0x00,
                0x00, 0x28, 0x32, 0x3c, 0x0a, 0x14, 0x1e, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x2c, 0x00, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01, 0x00, 0x00, 0x08,
                0x05, 0x00, 0x03, 0x00, 0x08, 0x08, 0x00, 0x3b,
            },
            2,
            1,
        },
        {
            "bmp",
            {
                0x42, 0x4d, 0x3e, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x36, 0x00,
                0x00, 0x00, 0x28, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01, 0x00,
                0x00, 0x00, 0x01, 0x00, 0x18, 0x00, 0x00, 0x00, 0x00, 0x00, 0x08, 0x00,
                0x00, 0x00, 0xc4, 0x0e, 0x00, 0x00, 0xc4, 0x0e, 0x00, 0x00, 0x00, 0x00,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x1e, 0x14, 0x0a, 0x3c, 0x32, 0x28,
                0x00, 0x00,
            },
            2,
            1,
        },
        {
            "tga",
            {
                0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
                0x02, 0x00, 0x01, 0x00, 0x18, 0x00, 0x1e, 0x14, 0x0a, 0x3c, 0x32, 0x28,
                0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x54, 0x52, 0x55, 0x45,
                0x56, 0x49, 0x53, 0x49, 0x4f, 0x4e, 0x2d, 0x58, 0x46, 0x49, 0x4c, 0x45,
                0x2e, 0x00,
            },
            2,
            1,
        },
        {
            "pnm",
            {
                0x50, 0x36, 0x0a, 0x32, 0x20, 0x31, 0x0a, 0x32, 0x35, 0x35, 0x0a,
                0x0a, 0x14, 0x1e, 0x28, 0x32, 0x3c,
            },
            2,
            1,
        },
    };

    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    for (const auto & c : cases) {
        mtmd_helper_media_meta meta = {};
        t.assert_equal(c.name + " metadata status",
            0, mtmd_helper_get_media_meta(c.data.data(), c.data.size(), opt, &meta));
        t.assert_equal(c.name + " metadata type", (int) MTMD_HELPER_MEDIA_TYPE_IMAGE, (int) meta.type);
        t.assert_equal(c.name + " metadata width", c.width, meta.width);
        t.assert_equal(c.name + " metadata height", c.height, meta.height);

        auto result = mtmd_helper_bitmap_init_from_buf(nullptr, c.data.data(), c.data.size(), false, opt);
        if (!t.assert_true(c.name + " decode", result.bitmap != nullptr && result.video_ctx == nullptr)) {
            mtmd_helper_video_free(result.video_ctx);
            mtmd_bitmap_free(result.bitmap);
            continue;
        }
        t.assert_equal(c.name + " width", c.width, mtmd_bitmap_get_nx(result.bitmap));
        t.assert_equal(c.name + " height", c.height, mtmd_bitmap_get_ny(result.bitmap));
        const size_t n_bytes = mtmd_bitmap_get_n_bytes(result.bitmap);
        t.assert_equal(c.name + " bytes", (size_t) 6, n_bytes);
        const unsigned char * data = mtmd_bitmap_get_data(result.bitmap);
        const std::array<unsigned char, 6> expected = { 10, 20, 30, 40, 50, 60 };
        if (n_bytes == expected.size()) {
            t.assert_true(c.name + " RGB", memcmp(data, expected.data(), expected.size()) == 0);
        }
        const char * id = mtmd_bitmap_get_id(result.bitmap);
        t.assert_true(c.name + " id", id != nullptr);
        if (id) {
            t.assert_equal(c.name + " id length", (size_t) 64, strlen(id));
        }
        mtmd_bitmap_free(result.bitmap);
    }
}

static std::string test_jpeg_fixture_path() {
    std::string path = __FILE__;
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos ? std::string(".") : path.substr(0, pos)) + "/../tools/mtmd/test-1.jpeg";
}

MAKE_TEST(test_helper_image_jpeg) {
    const std::string path = test_jpeg_fixture_path();
    std::ifstream fs(path, std::ios_base::binary);
    if (!t.assert_true("JPEG fixture is readable: " + path, fs.is_open())) {
        return;
    }
    const std::vector<unsigned char> data((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());

    const mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    mtmd_helper_media_meta meta = {};
    t.assert_equal("JPEG metadata status", 0, mtmd_helper_get_media_meta(data.data(), data.size(), opt, &meta));
    t.assert_equal("JPEG metadata type", (int) MTMD_HELPER_MEDIA_TYPE_IMAGE, (int) meta.type);
    t.assert_equal("JPEG metadata width", (uint32_t) 640, meta.width);
    t.assert_equal("JPEG metadata height", (uint32_t) 488, meta.height);

    auto result = mtmd_helper_bitmap_init_from_buf(nullptr, data.data(), data.size(), false, opt);
    if (!t.assert_true("JPEG decode", result.bitmap != nullptr && result.video_ctx == nullptr)) {
        mtmd_helper_video_free(result.video_ctx);
        mtmd_bitmap_free(result.bitmap);
        return;
    }
    t.assert_equal("JPEG width", (uint32_t) 640, mtmd_bitmap_get_nx(result.bitmap));
    t.assert_equal("JPEG height", (uint32_t) 488, mtmd_bitmap_get_ny(result.bitmap));
    t.assert_equal("JPEG bytes", (size_t) 640 * 488 * 3, mtmd_bitmap_get_n_bytes(result.bitmap));
    mtmd_bitmap_free(result.bitmap);
}

struct mock_video_decoder_state {
    int open_calls       = 0;
    int start_calls      = 0;
    int read_frame_calls = 0;
    int read_audio_calls = 0;
    int close_calls      = 0;

    bool open_succeeds   = false;
    bool start_succeeds  = true;
    int  max_frames      = 1;
    mtmd_helper_video_stream_info info = { 64, 48, 4.0f, 2, 0.5f, 0, 0 };

    static void * on_open(void * user_data, const char *, const unsigned char *, size_t,
                          mtmd_helper_video_stream_info * out_info) {
        auto * st = static_cast<mock_video_decoder_state *>(user_data);
        st->open_calls++;
        if (!st->open_succeeds) {
            return nullptr;
        }
        *out_info = st->info;
        return st;
    }

    static bool on_start(void * state, uint32_t, uint32_t, float, bool * fps_picked) {
        auto * st = static_cast<mock_video_decoder_state *>(state);
        st->start_calls++;
        *fps_picked = false;
        return st->start_succeeds;
    }

    static bool on_read_frame(void * state, unsigned char * rgb, uint32_t width, uint32_t height) {
        auto * st = static_cast<mock_video_decoder_state *>(state);
        if (st->read_frame_calls >= st->max_frames) {
            return false;
        }
        st->read_frame_calls++;
        if (rgb) {
            const size_t n = (size_t) width * height * 3;
            for (size_t i = 0; i < n; i++) {
                rgb[i] = static_cast<uint8_t>((i + st->read_frame_calls) & 0xff);
            }
        }
        return true;
    }

    static const float * on_read_audio(void * state, int, size_t * n_samples) {
        auto * st = static_cast<mock_video_decoder_state *>(state);
        st->read_audio_calls++;
        *n_samples = 0;
        return nullptr;
    }

    static void on_close(void * state) {
        auto * st = static_cast<mock_video_decoder_state *>(state);
        st->close_calls++;
    }

    mtmd_helper_video_decoder make_decoder() {
        return {
            on_open,
            on_start,
            on_read_frame,
            on_read_audio,
            on_close,
            this,
        };
    }
};

static uint32_t png_crc32(const unsigned char * data, size_t len) {
    uint32_t crc = 0xffffffffu;
    for (size_t i = 0; i < len; i++) {
        crc ^= data[i];
        for (int b = 0; b < 8; b++) {
            crc = (crc >> 1) ^ ((crc & 1u) ? 0xedb88320u : 0u);
        }
    }
    return crc ^ 0xffffffffu;
}

static void append_be32(std::vector<unsigned char> & out, uint32_t v) {
    out.push_back(static_cast<unsigned char>((v >> 24) & 0xff));
    out.push_back(static_cast<unsigned char>((v >> 16) & 0xff));
    out.push_back(static_cast<unsigned char>((v >> 8) & 0xff));
    out.push_back(static_cast<unsigned char>(v & 0xff));
}

static void append_png_chunk(std::vector<unsigned char> & out, const char type[4],
                             const std::vector<unsigned char> & payload) {
    append_be32(out, static_cast<uint32_t>(payload.size()));
    const size_t type_pos = out.size();
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    const uint32_t crc = png_crc32(out.data() + type_pos, 4 + payload.size());
    append_be32(out, crc);
}

static std::vector<unsigned char> make_test_png(uint32_t width, uint32_t height, bool with_idat,
                                                bool truncated_idat = false) {
    std::vector<unsigned char> png = { 0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a };
    std::vector<unsigned char> ihdr;
    append_be32(ihdr, width);
    append_be32(ihdr, height);
    ihdr.push_back(8); // bit depth
    ihdr.push_back(2); // RGB
    ihdr.push_back(0); // compression
    ihdr.push_back(0); // filter
    ihdr.push_back(0); // interlace
    append_png_chunk(png, "IHDR", ihdr);
    if (with_idat) {
        if (truncated_idat) {
            append_png_chunk(png, "IDAT", { 0x78, 0x9c, 0x00 });
        } else {
            append_png_chunk(png, "IDAT", { 0x78, 0x9c, 0x63, 0x00, 0x00, 0x00, 0x02, 0x00, 0x01 });
            append_png_chunk(png, "IEND", {});
        }
    }
    return png;
}

static std::vector<unsigned char> make_bytes(const char * s) {
    return std::vector<unsigned char>(s, s + strlen(s));
}

MAKE_TEST(test_helper_image_malformed) {
    const std::vector<unsigned char> truncated_png_pre_ihdr = {
        0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x00, 0x00, 0x0d,
        0x49, 0x48, 0x44, 0x52, 0x00, 0x00, 0x00, 0x02, 0x00, 0x00, 0x00, 0x01,
    };
    const std::vector<unsigned char> truncated_png_idat = make_test_png(2, 1, true, true);
    const std::vector<unsigned char> truncated_jpeg_header = {
        0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00,
    };
    const std::vector<unsigned char> truncated_gif = { 'G', 'I', 'F', '8', '9', 'a', 0x02, 0x00 };
    const std::vector<unsigned char> truncated_bmp = { 'B', 'M', 0x3e, 0x00 };

    struct malformed_case {
        std::string name;
        std::vector<unsigned char> data;
        int expected_meta_rc;
    };
    std::vector<malformed_case> cases = {
        { "truncated PNG pre-IHDR",     truncated_png_pre_ihdr,                    1 },
        { "truncated PNG IDAT",         truncated_png_idat,                        0 },
        { "truncated JPEG header",      truncated_jpeg_header,                     1 },
        { "truncated GIF",              truncated_gif,                             1 },
        { "truncated BMP",              truncated_bmp,                             1 },
        { "unsupported PNM P3",         make_bytes("P3\n100 100\n255\n"),         1 },
        { "unsupported PNM maxval 100", make_bytes("P6\n100 100\n100\n"),         1 },
        { "unsupported PNM P1 space",   make_bytes("P1 10 10\n"),                 1 },
        { "unsupported PNM P7 tab",     make_bytes("P7\t10 10\n"),                1 },
        { "unsupported PNM P4 cr",      make_bytes("P4\r10 10\n"),                1 },
    };

    std::ifstream fs(test_jpeg_fixture_path(), std::ios_base::binary);
    if (t.assert_true("JPEG fixture readable for truncation test", fs.is_open())) {
        std::vector<unsigned char> jpeg_data((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
        jpeg_data.resize(jpeg_data.size() / 2);
        cases.push_back({ "truncated JPEG scan", std::move(jpeg_data), 0 });
    }

    for (const auto & c : cases) {
        mock_video_decoder_state spy;
        spy.open_succeeds = true;
        mtmd_helper_video_decoder dec = spy.make_decoder();
        mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
        opt.video_params.decoder = &dec;

        mtmd_helper_media_meta meta = {};
        t.assert_equal(c.name + " metadata status", c.expected_meta_rc,
            mtmd_helper_get_media_meta(c.data.data(), c.data.size(), opt, &meta));
        t.assert_equal(c.name + " meta open_calls", 0, spy.open_calls);

        auto result = mtmd_helper_bitmap_init_from_buf(nullptr, c.data.data(), c.data.size(), false, opt);
        t.assert_true(c.name + " rejected", result.bitmap == nullptr && result.video_ctx == nullptr);
        t.assert_equal(c.name + " init open_calls", 0, spy.open_calls);
        mtmd_helper_video_free(result.video_ctx);
        mtmd_bitmap_free(result.bitmap);

        if (c.expected_meta_rc == 1) {
            auto ph = mtmd_helper_bitmap_init_from_buf(nullptr, c.data.data(), c.data.size(), true, opt);
            t.assert_true(c.name + " placeholder rejected", ph.bitmap == nullptr && ph.video_ctx == nullptr);
            t.assert_equal(c.name + " placeholder open_calls", 0, spy.open_calls);
            mtmd_helper_video_free(ph.video_ctx);
            mtmd_bitmap_free(ph.bitmap);
        }
    }
}

MAKE_TEST(test_helper_image_pixel_limits) {
    const mtmd_helper_init_opt default_opt = mtmd_helper_init_opt_default();
    t.assert_equal("default image_max_pixels", (uint64_t) (64ULL * 1024 * 1024), default_opt.image_max_pixels);

    // 20000x16000 PNG with IDAT: metadata succeeds regardless of image_max_pixels,
    // decode and placeholder fail without video fallback
    {
        const std::vector<unsigned char> big_png = make_test_png(20000, 16000, true);
        mock_video_decoder_state spy;
        mtmd_helper_video_decoder dec = spy.make_decoder();
        mtmd_helper_init_opt opt = default_opt;
        opt.video_params.decoder = &dec;

        mtmd_helper_media_meta meta = {};
        t.assert_equal("20000x16000 meta rc", 0,
            mtmd_helper_get_media_meta(big_png.data(), big_png.size(), opt, &meta));
        t.assert_equal("20000x16000 meta width", (uint32_t) 20000, meta.width);
        t.assert_equal("20000x16000 meta height", (uint32_t) 16000, meta.height);

        mtmd_helper_init_opt small_opt = opt;
        small_opt.image_max_pixels = 16;
        mtmd_helper_media_meta meta_small = {};
        t.assert_equal("20000x16000 meta unaffected by image_max_pixels", 0,
            mtmd_helper_get_media_meta(big_png.data(), big_png.size(), small_opt, &meta_small));
        t.assert_equal("20000x16000 meta width small_opt", (uint32_t) 20000, meta_small.width);

        for (bool placeholder : { false, true }) {
            const std::string tag = placeholder ? "20000x16000 placeholder" : "20000x16000 decode";
            auto res = mtmd_helper_bitmap_init_from_buf(nullptr, big_png.data(), big_png.size(), placeholder, opt);
            t.assert_true(tag + " rejected", res.bitmap == nullptr && res.video_ctx == nullptr);
            mtmd_helper_video_free(res.video_ctx);
            mtmd_bitmap_free(res.bitmap);

            mtmd_helper_init_opt zero_opt = opt;
            zero_opt.image_max_pixels = 0; // 0 = default (64M), must still reject 320M
            auto res_zero = mtmd_helper_bitmap_init_from_buf(
                nullptr, big_png.data(), big_png.size(), placeholder, zero_opt);
            t.assert_true(tag + " zero_opt rejected", res_zero.bitmap == nullptr && res_zero.video_ctx == nullptr);
            mtmd_helper_video_free(res_zero.video_ctx);
            mtmd_bitmap_free(res_zero.bitmap);
        }
        t.assert_equal("20000x16000 spy open_calls", 0, spy.open_calls);
    }

    // PNG/PNM > 0xFFFFFF per-axis limit, pre-IDAT oversized PNG, and overflow/zero dimensions
    {
        struct reject_case {
            std::string name;
            std::vector<unsigned char> data;
            int expected_meta_rc;
        };
        const std::vector<reject_case> cases = {
            { "20000000x1 PNG (>0xFFFFFF)",  make_test_png(20000000, 1, true),     1 },
            { "20000000x1 PNM (>0xFFFFFF)",  make_bytes("P6\n20000000 1\n255\n"),  1 },
            { "pre-IDAT 20000x16000 PNG",    make_test_png(20000, 16000, false),    1 },
            { "65536x65536 PNG (u32 wrap)",  make_test_png(65536, 65536, true),    0 },
            { "65536x32768 PNG (i32 wrap)",  make_test_png(65536, 32768, true),    0 },
            { "46341x46341 PNG (i32 ovf)",   make_test_png(46341, 46341, true),    0 },
            { "0x10 PNG",                    make_test_png(0, 10, true),           1 },
            { "0x10 PNM",                    make_bytes("P6\n0 10\n255\n"),        1 },
        };
        for (const auto & c : cases) {
            mock_video_decoder_state spy;
            spy.open_succeeds = true;
            mtmd_helper_video_decoder dec = spy.make_decoder();
            mtmd_helper_init_opt opt = default_opt;
            opt.video_params.decoder = &dec;

            mtmd_helper_media_meta meta = {};
            t.assert_equal(c.name + " meta rc", c.expected_meta_rc,
                mtmd_helper_get_media_meta(c.data.data(), c.data.size(), opt, &meta));
            t.assert_equal(c.name + " meta open_calls", 0, spy.open_calls);
            for (bool placeholder : { false, true }) {
                const std::string tag = c.name + (placeholder ? " placeholder" : " decode");
                auto res = mtmd_helper_bitmap_init_from_buf(nullptr, c.data.data(), c.data.size(), placeholder, opt);
                t.assert_true(tag + " rejected", res.bitmap == nullptr && res.video_ctx == nullptr);
                mtmd_helper_video_free(res.video_ctx);
                mtmd_bitmap_free(res.bitmap);
            }
            t.assert_equal(c.name + " spy open_calls", 0, spy.open_calls);
        }
    }

    // Exact vs -1 vs 0=default limit, placeholder, and id preservation on 2x1 PNG
    {
        const std::vector<unsigned char> png = make_valid_2x1_png();
        mock_video_decoder_state spy;
        mtmd_helper_video_decoder dec = spy.make_decoder();

        auto check_limit = [&](uint64_t limit, bool expect_ok, bool placeholder, const std::string & tag) {
            mtmd_helper_init_opt opt = default_opt;
            opt.video_params.decoder = &dec;
            opt.image_max_pixels = limit;
            auto res = mtmd_helper_bitmap_init_from_buf(nullptr, png.data(), png.size(), placeholder, opt);
            if (!expect_ok) {
                t.assert_true(tag + " rejected", res.bitmap == nullptr && res.video_ctx == nullptr);
            } else if (t.assert_true(tag + " accepted", res.bitmap != nullptr && res.video_ctx == nullptr)) {
                t.assert_equal(tag + " nx", (uint32_t) 2, mtmd_bitmap_get_nx(res.bitmap));
                t.assert_equal(tag + " ny", (uint32_t) 1, mtmd_bitmap_get_ny(res.bitmap));
                const char * id = mtmd_bitmap_get_id(res.bitmap);
                if (placeholder) {
                    t.assert_true(tag + " placeholder data null", mtmd_bitmap_get_data(res.bitmap) == nullptr);
                    t.assert_equal(tag + " placeholder bytes", (size_t) 0, mtmd_bitmap_get_n_bytes(res.bitmap));
                    t.assert_true(tag + " placeholder empty id", id != nullptr && id[0] == '\0');
                } else {
                    t.assert_equal(tag + " decoded bytes", (size_t) 6, mtmd_bitmap_get_n_bytes(res.bitmap));
                    t.assert_true(tag + " sha256 id", id != nullptr && strlen(id) == 64);
                }
            }
            mtmd_helper_video_free(res.video_ctx);
            mtmd_bitmap_free(res.bitmap);
        };

        check_limit(2, true,  false, "2x1 PNG exact=2 decode");
        check_limit(2, true,  true,  "2x1 PNG exact=2 placeholder");
        check_limit(1, false, false, "2x1 PNG exact-1=1 decode");
        check_limit(1, false, true,  "2x1 PNG exact-1=1 placeholder");
        check_limit(0, true,  false, "2x1 PNG zero=default decode");
        check_limit(0, true,  true,  "2x1 PNG zero=default placeholder");
        t.assert_equal("2x1 PNG spy open_calls", 0, spy.open_calls);
    }

    // Real JPEG (test-1.jpeg, 640x488 = 312320 pixels): buffer limits and mtmd_helper_bitmap_init_from_file
    {
        const std::string jpeg_path = test_jpeg_fixture_path();
        std::ifstream fs(jpeg_path, std::ios_base::binary);
        if (t.assert_true("JPEG fixture readable for file test", fs.is_open())) {
            const std::vector<unsigned char> jpeg_data(
                (std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());
            const uint64_t exact_pixels = 640ULL * 488ULL;

            mock_video_decoder_state spy;
            mtmd_helper_video_decoder dec = spy.make_decoder();
            mtmd_helper_init_opt opt = default_opt;
            opt.video_params.decoder = &dec;

            opt.image_max_pixels = exact_pixels;
            auto res_exact = mtmd_helper_bitmap_init_from_buf(nullptr, jpeg_data.data(), jpeg_data.size(), false, opt);
            if (t.assert_true("JPEG buf exact limit", res_exact.bitmap != nullptr && res_exact.video_ctx == nullptr)) {
                t.assert_equal("JPEG buf exact nx", (uint32_t) 640, mtmd_bitmap_get_nx(res_exact.bitmap));
                t.assert_equal("JPEG buf exact ny", (uint32_t) 488, mtmd_bitmap_get_ny(res_exact.bitmap));
            }
            const std::string expected_id = res_exact.bitmap ? mtmd_bitmap_get_id(res_exact.bitmap) : "";
            mtmd_bitmap_free(res_exact.bitmap);

            opt.image_max_pixels = exact_pixels - 1;
            auto res_under = mtmd_helper_bitmap_init_from_buf(nullptr, jpeg_data.data(), jpeg_data.size(), false, opt);
            t.assert_true("JPEG buf exact-1 rejected", res_under.bitmap == nullptr && res_under.video_ctx == nullptr);
            mtmd_bitmap_free(res_under.bitmap);

            auto res_under_ph = mtmd_helper_bitmap_init_from_buf(
                nullptr, jpeg_data.data(), jpeg_data.size(), true, opt);
            t.assert_true("JPEG buf exact-1 placeholder rejected",
                res_under_ph.bitmap == nullptr && res_under_ph.video_ctx == nullptr);
            mtmd_bitmap_free(res_under_ph.bitmap);
            t.assert_equal("JPEG buf spy open_calls", 0, spy.open_calls);

            // mtmd_helper_bitmap_init_from_file on test-1.jpeg
            auto file_default = mtmd_helper_bitmap_init_from_file(nullptr, jpeg_path.c_str(), false, default_opt);
            if (t.assert_true("JPEG file default",
                    file_default.bitmap != nullptr && file_default.video_ctx == nullptr)) {
                t.assert_equal("JPEG file nx", (uint32_t) 640, mtmd_bitmap_get_nx(file_default.bitmap));
                t.assert_equal("JPEG file ny", (uint32_t) 488, mtmd_bitmap_get_ny(file_default.bitmap));
                t.assert_equal("JPEG file bytes", (size_t) (exact_pixels * 3),
                    mtmd_bitmap_get_n_bytes(file_default.bitmap));
                t.assert_equal("JPEG file id matches buf", expected_id,
                    std::string(mtmd_bitmap_get_id(file_default.bitmap)));
            }
            mtmd_bitmap_free(file_default.bitmap);

            mtmd_helper_init_opt file_ph_opt = default_opt;
            file_ph_opt.image_max_pixels = 0; // 0 = default
            auto file_ph = mtmd_helper_bitmap_init_from_file(nullptr, jpeg_path.c_str(), true, file_ph_opt);
            if (t.assert_true("JPEG file placeholder", file_ph.bitmap != nullptr && file_ph.video_ctx == nullptr)) {
                t.assert_equal("JPEG file placeholder nx", (uint32_t) 640, mtmd_bitmap_get_nx(file_ph.bitmap));
                t.assert_equal("JPEG file placeholder ny", (uint32_t) 488, mtmd_bitmap_get_ny(file_ph.bitmap));
                t.assert_true("JPEG file placeholder data null", mtmd_bitmap_get_data(file_ph.bitmap) == nullptr);
            }
            mtmd_bitmap_free(file_ph.bitmap);

            mtmd_helper_init_opt file_over_opt = default_opt;
            file_over_opt.image_max_pixels = exact_pixels - 1;
            auto file_over = mtmd_helper_bitmap_init_from_file(nullptr, jpeg_path.c_str(), false, file_over_opt);
            t.assert_true("JPEG file exact-1 rejected", file_over.bitmap == nullptr && file_over.video_ctx == nullptr);
            mtmd_bitmap_free(file_over.bitmap);

            auto file_missing = mtmd_helper_bitmap_init_from_file(
                nullptr, "/nonexistent/mtmd/test-1.jpeg", false, default_opt);
            t.assert_true("missing file rejected", file_missing.bitmap == nullptr && file_missing.video_ctx == nullptr);
            mtmd_bitmap_free(file_missing.bitmap);
        }
    }
}

MAKE_TEST(test_helper_still_image_and_video_limits) {
    const std::vector<unsigned char> webp_dummy = { 'R', 'I', 'F', 'F', 0, 0, 0, 0, 'W', 'E', 'B', 'P' };
    const std::vector<unsigned char> video_dummy = { 'M', 'O', 'C', 'K', 'V', 'I', 'D', 'E', 'O' };

    // WebP mock via mtmd_helper_decode_still_image: valid, placeholder, exact vs -1 vs 0=default
    {
        auto run_still = [&](uint32_t w, uint32_t h, uint64_t limit, bool placeholder, bool expect_ok,
                             const std::string & tag) {
            mock_video_decoder_state st;
            st.open_succeeds = true;
            st.info = { w, h, 1.0f, 1, 1.0f, 0, 0 };
            mtmd_helper_video_decoder dec = st.make_decoder();
            mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
            opt.video_params.decoder = &dec;
            opt.image_max_pixels = limit;

            mtmd::bitmap_ptr bmp(
                mtmd_helper_decode_still_image(webp_dummy.data(), webp_dummy.size(), placeholder, opt));
            t.assert_equal(tag + " open_calls", 1, st.open_calls);
            t.assert_equal(tag + " close_calls", 1, st.close_calls);
            if (!expect_ok) {
                t.assert_true(tag + " rejected", bmp.get() == nullptr);
                t.assert_equal(tag + " start_calls", 0, st.start_calls);
                t.assert_equal(tag + " read_frame_calls", 0, st.read_frame_calls);
                return;
            }
            if (t.assert_true(tag + " accepted", bmp.get() != nullptr)) {
                t.assert_equal(tag + " nx", w, mtmd_bitmap_get_nx(bmp.get()));
                t.assert_equal(tag + " ny", h, mtmd_bitmap_get_ny(bmp.get()));
                if (placeholder) {
                    t.assert_true(tag + " placeholder data null", mtmd_bitmap_get_data(bmp.get()) == nullptr);
                    t.assert_equal(tag + " start_calls", 0, st.start_calls);
                    t.assert_equal(tag + " read_frame_calls", 0, st.read_frame_calls);
                } else {
                    t.assert_equal(tag + " bytes", (size_t) w * h * 3, mtmd_bitmap_get_n_bytes(bmp.get()));
                    t.assert_equal(tag + " start_calls", 1, st.start_calls);
                    t.assert_equal(tag + " read_frame_calls", 1, st.read_frame_calls);
                }
            }
        };

        run_still(16, 8, 128, false, true,  "WebP 16x8 exact=128 decode");
        run_still(16, 8, 128, true,  true,  "WebP 16x8 exact=128 placeholder");
        run_still(16, 8, 127, false, false, "WebP 16x8 exact-1=127 decode");
        run_still(16, 8, 127, true,  false, "WebP 16x8 exact-1=127 placeholder");
        run_still(16, 8, 0,   false, true,  "WebP 16x8 zero=default decode");
        run_still(20000, 16000, 0, false, false, "WebP 20000x16000 default decode");
        run_still(20000, 16000, 0, true,  false, "WebP 20000x16000 default placeholder");
        run_still(65536, 65536, 0, false, false, "WebP 65536x65536 overflow");
        run_still(65536, 32768, 0, false, false, "WebP 65536x32768 overflow");
        run_still(46341, 46341, 0, false, false, "WebP 46341x46341 overflow");
        run_still((uint32_t) INT32_MAX + 1u, 1, 0, false, false, "WebP >INT32_MAX width");
        run_still((uint32_t) INT32_MAX + 1u, 1, UINT64_MAX, true, false,
            "WebP >INT32_MAX width UINT64_MAX placeholder");
        run_still(1, (uint32_t) INT32_MAX + 1u, UINT64_MAX, true, false,
            "WebP >INT32_MAX height UINT64_MAX placeholder");
    }

    // video_init mock including mctx == nullptr and dimension limit rejection
    {
        mock_video_decoder_state st;
        st.open_succeeds = true;
        st.max_frames    = 2;
        st.info          = { 64, 48, 4.0f, 2, 0.5f, 0, 0 };
        mtmd_helper_video_decoder dec = st.make_decoder();

        mtmd_helper_video_init_params params = mtmd_helper_video_init_params_default();
        params.decoder = &dec;
        params.no_soundtrack = false; // verifies mctx == nullptr safely skips load_soundtrack

        {
            mtmd_helper::video_ptr vctx(mtmd_helper_video_init_from_buf(
                nullptr, video_dummy.data(), video_dummy.size(), params));
            if (t.assert_true("video_init with mctx == nullptr succeeds", vctx != nullptr)) {
                const mtmd_helper_video_info info = mtmd_helper_video_get_info(vctx.get());
                t.assert_equal("video_init width", (uint32_t) 64, info.width);
                t.assert_equal("video_init height", (uint32_t) 48, info.height);
                t.assert_equal("video_init skipped audio when mctx == nullptr", 0, st.read_audio_calls);
                t.assert_equal("video_init start_calls", 1, st.start_calls);

                int n_frames = 0;
                std::vector<std::string> texts;
                mtmd_bitmap * bmp = nullptr;
                char * text       = nullptr;
                int32_t ret       = 0;
                while ((ret = mtmd_helper_video_read_next(vctx.get(), &bmp, &text)) == 0) {
                    if (text) {
                        texts.emplace_back(text);
                        free(text);
                    }
                    if (bmp) {
                        n_frames++;
                        t.assert_equal("video frame width", (uint32_t) 64, mtmd_bitmap_get_nx(bmp));
                        t.assert_equal("video frame height", (uint32_t) 48, mtmd_bitmap_get_ny(bmp));
                        mtmd_bitmap_free(bmp);
                    }
                }
                t.assert_equal("video_init EOF", -1, ret);
                t.assert_true("video_init text markers",
                    texts == std::vector<std::string>({ "Video:", "[0m0.00s]" }));
                t.assert_equal("video_init frames", 2, n_frames);
            }
        }
        t.assert_equal("video_init close_calls", 1, st.close_calls);

        // Fallthrough through mtmd_helper_bitmap_init_from_buf with mctx == nullptr
        mock_video_decoder_state st_buf;
        st_buf.open_succeeds = true;
        st_buf.max_frames    = 1;
        st_buf.info          = { 32, 24, 4.0f, 1, 0.25f, 0, 0 };
        mtmd_helper_video_decoder dec_buf = st_buf.make_decoder();
        mtmd_helper_init_opt opt_buf = mtmd_helper_init_opt_default();
        opt_buf.video_params.decoder = &dec_buf;
        {
            auto res = mtmd_helper_bitmap_init_from_buf(
                nullptr, video_dummy.data(), video_dummy.size(), false, opt_buf);
            t.assert_true("bitmap_init video fallback with mctx == nullptr",
                res.bitmap != nullptr && res.video_ctx != nullptr);
            if (res.bitmap) {
                const char * id = mtmd_bitmap_get_id(res.bitmap);
                t.assert_true("bitmap_init video fallback id", id != nullptr && strlen(id) == 64);
            }
            mtmd_bitmap_free(res.bitmap);
            mtmd_helper_video_free(res.video_ctx);
        }
        t.assert_equal("bitmap_init video fallback close_calls", 1, st_buf.close_calls);

        // Non-Netpbm 'P...' prefixes must still be allowed to reach the video decoder
        for (const char * prefix : { "P0\n10 10\n255\n", "P8\n10 10\n255\n", "P6X10 10\n255\n", "P6" }) {
            mock_video_decoder_state non_pnm_st;
            non_pnm_st.open_succeeds = true;
            non_pnm_st.max_frames    = 1;
            non_pnm_st.info          = { 16, 12, 4.0f, 1, 0.25f, 0, 0 };
            mtmd_helper_video_decoder non_pnm_dec = non_pnm_st.make_decoder();
            mtmd_helper_init_opt non_pnm_opt = mtmd_helper_init_opt_default();
            non_pnm_opt.video_params.decoder = &non_pnm_dec;

            const std::vector<unsigned char> buf = make_bytes(prefix);
            mtmd_helper_media_meta meta = {};
            t.assert_equal(std::string("non-PNM meta ") + prefix, 0,
                mtmd_helper_get_media_meta(buf.data(), buf.size(), non_pnm_opt, &meta));
            t.assert_equal(std::string("non-PNM meta open_calls ") + prefix, 1, non_pnm_st.open_calls);

            auto res = mtmd_helper_bitmap_init_from_buf(nullptr, buf.data(), buf.size(), false, non_pnm_opt);
            t.assert_true(std::string("non-PNM video fallback ") + prefix,
                res.bitmap != nullptr && res.video_ctx != nullptr);
            t.assert_equal(std::string("non-PNM init open_calls ") + prefix, 2, non_pnm_st.open_calls);
            mtmd_bitmap_free(res.bitmap);
            mtmd_helper_video_free(res.video_ctx);
        }

        // Oversized and overflow video dimensions must be rejected before configure/start
        const std::vector<std::tuple<std::string, uint32_t, uint32_t>> bad_videos = {
            { "video 20000x16000",   20000u, 16000u },
            { "video 65536x65536",   65536u, 65536u },
            { "video 65536x32768",   65536u, 32768u },
            { "video 46341x46341",   46341u, 46341u },
            { "video >INT32_MAX w",  (uint32_t) INT32_MAX + 1u, 1u },
        };
        for (const auto & [name, w, h] : bad_videos) {
            mock_video_decoder_state bad_st;
            bad_st.open_succeeds = true;
            bad_st.info = { w, h, 4.0f, 1, 0.25f, 0, 0 };
            mtmd_helper_video_decoder bad_dec = bad_st.make_decoder();
            mtmd_helper_video_init_params bad_params = mtmd_helper_video_init_params_default();
            bad_params.decoder = &bad_dec;

            mtmd_helper::video_ptr vctx(mtmd_helper_video_init_from_buf(
                nullptr, video_dummy.data(), video_dummy.size(), bad_params));
            t.assert_true(name + " rejected", vctx == nullptr);
            t.assert_equal(name + " open_calls", 1, bad_st.open_calls);
            t.assert_equal(name + " start_calls", 0, bad_st.start_calls);
            t.assert_equal(name + " read_frame_calls", 0, bad_st.read_frame_calls);
            t.assert_equal(name + " close_calls", 1, bad_st.close_calls);
        }
    }
}

//
// mtmd_audio
//

MAKE_TEST(test_audio_resample_sinc) {
    // { source rate, { index, expected sample at 16 kHz from the d1 reference: media.py resampled } }
    const std::vector<std::pair<int32_t, std::vector<std::pair<size_t, float>>>> cases = {
        { 24000, { { 0, 0.03031061f }, { 1, 0.3568525f }, { 7, 0.745156f  }, { 100, -0.8002395f }, { 401, 0.3633046f }, { 798, -0.3846135f }, { 799, -0.3568525f } } },
        { 44100, { { 0, 0.04311183f }, { 1, 0.3561076f }, { 7, 0.7451321f }, { 100, -0.8002676f }, { 401, 0.363288f  }, { 798, -0.3847996f }, { 799, -0.3561094f } } },
    };
    for (const auto & [rate, expected] : cases) {
        // 50 ms of 440 Hz and 3 kHz
        const double pi = 3.14159265358979323846;
        std::vector<float> pcm(rate / 20);
        for (size_t i = 0; i < pcm.size(); i++) {
            pcm[i] = (float) (0.5 * std::sin(2 * pi * 440 * i / rate) + 0.3 * std::sin(2 * pi * 3000 * i / rate));
        }
        const std::vector<float> out = mtmd_helper_resample_sinc(pcm, rate, 16000);
        const std::string name = std::to_string(rate) + " Hz";
        if (!t.assert_equal(name + " samples", (size_t) 800, out.size())) {
            continue;
        }
        for (const auto & [i, value] : expected) {
            t.assert_true(name + " sample " + std::to_string(i), std::fabs(out[i] - value) < 1e-5f);
        }
    }
}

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
// pocket-tts / phonon
//

// a vocab-only GGUF with a phonon-like (t5 / unigram) tokenizer: words "a" and "b" and the punctuation it splits on
// "..." is one piece, as in the phonon vocab, and scores above three "."
static std::string pockettts_vocab_gguf() {
    const std::vector<std::tuple<const char *, float, int32_t>> pieces = {
        { "<pad>", 0.0f, LLAMA_TOKEN_TYPE_CONTROL }, { "</s>", 0.0f, LLAMA_TOKEN_TYPE_CONTROL },
        { "<unk>", 0.0f, LLAMA_TOKEN_TYPE_UNKNOWN },
        { "\xe2\x96\x81", -2.0f, LLAMA_TOKEN_TYPE_NORMAL }, { "\xe2\x96\x81" "a", -1.0f, LLAMA_TOKEN_TYPE_NORMAL },
        { "\xe2\x96\x81" "b", -1.0f, LLAMA_TOKEN_TYPE_NORMAL }, { "a", -3.0f, LLAMA_TOKEN_TYPE_NORMAL },
        { "b", -3.0f, LLAMA_TOKEN_TYPE_NORMAL }, { ".", -2.0f, LLAMA_TOKEN_TYPE_NORMAL },
        { "...", -2.5f, LLAMA_TOKEN_TYPE_NORMAL }, { "?", -2.0f, LLAMA_TOKEN_TYPE_NORMAL },
        { ",", -2.0f, LLAMA_TOKEN_TYPE_NORMAL },
    };
    std::vector<const char *> tokens;
    std::vector<float> scores;
    std::vector<int32_t> types;
    for (const auto & [piece, score, type] : pieces) {
        tokens.push_back(piece);
        scores.push_back(score);
        types.push_back(type);
    }

    gguf_context_ptr ctx(gguf_init_empty());
    gguf_set_val_str(ctx.get(), "general.architecture", "pockettts");
    gguf_set_val_str(ctx.get(), "tokenizer.ggml.model", "t5");
    gguf_set_arr_str(ctx.get(), "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(ctx.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_bool(ctx.get(), "tokenizer.ggml.add_space_prefix", true);
    gguf_set_val_bool(ctx.get(), "tokenizer.ggml.add_bos_token", false);
    gguf_set_val_bool(ctx.get(), "tokenizer.ggml.add_eos_token", false);

    static const unsigned int proc_id = std::random_device{}();
    const std::string fname = (std::filesystem::temp_directory_path() /
                               ("test-mtmd-impl-pockettts-vocab-" + std::to_string(proc_id) + ".gguf")).string();
    gguf_write_to_file(ctx.get(), fname.c_str(), false);
    return fname;
}

MAKE_TEST(test_pockettts_split_chunks) {
    const std::string fname = pockettts_vocab_gguf();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(fname.c_str(), mparams);
    std::filesystem::remove(fname);
    if (!t.assert_true("vocab loads", model != nullptr)) {
        return;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    auto tokenize = [&](const std::string & text) {
        std::vector<llama_token> ids(text.size() + 8);
        const int n = llama_tokenize(vocab, text.c_str(), (int32_t) text.size(), ids.data(), (int32_t) ids.size(), false, false);
        ids.resize(std::max(n, 0));
        return ids;
    };
    auto words = [](const char * w, int n) {
        std::string s;
        for (int i = 0; i < n; i++) {
            s += (i ? " " : "") + std::string(w);
        }
        return s;
    };
    // each chunk as its token count, and the piece it ends on
    auto describe = [&](const std::vector<std::vector<llama_token>> & chunks) {
        std::string out;
        for (const auto & c : chunks) {
            std::string piece(16, '\0');
            const int len = c.empty() ? 0 : llama_token_to_piece(vocab, c.back(), piece.data(), (int32_t) piece.size(), 0, false);
            piece.resize(std::max(len, 0));
            piece.erase(0, piece.find_first_not_of(' '));
            out += (out.empty() ? "" : " | ") + std::to_string(c.size()) + " " + piece;
        }
        return out;
    };

    const int max_tokens = 50;
    // the sentence end each case's text uses, with the chunks expected
    const std::vector<std::tuple<std::string, std::string, std::string>> cases = {
        // 30 words and the mark are 31 tokens: two such sentences do not fit in one chunk
        { "full stop",       words("a", 30) + ". " + words("b", 30) + ".",     "31 . | 31 ." },
        { "ellipsis",        words("a", 30) + "... " + words("b", 30) + "...", "31 ... | 31 ..." },
        { "question mark",   words("a", 30) + "? " + words("b", 30) + "?",     "31 ? | 31 ?" },
        // a sentence too long for one chunk is cut again at a comma
        { "comma",           words("a", 40) + ", " + words("b", 30) + ".",     "41 , | 31 ." },
        // short sentences are packed together up to the limit
        { "packed",          words("a", 10) + ". " + words("b", 10) + ". " + words("a", 40) + ".", "22 . | 41 ." },
        // nothing to cut at: one oversized chunk, which warns
        { "no punctuation",  words("a", 60),                                   "60 a" },
        { "short",           words("a", 10) + "...",                           "11 ..." },
    };
    for (const auto & [name, text, expected] : cases) {
        const auto ids = tokenize(text);
        t.assert_equal(name, expected, describe(mtmd_helper_pockettts_split_chunks(vocab, ids, max_tokens)));
    }

    llama_model_free(model);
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
