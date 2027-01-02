#pragma once

#include "ggml.h"
#include "mtmd-model.h"

#include <vector>
#include <string>

#define MTMD_INTERNAL_HEADER

struct mtmd_image_preproc_out {
    std::vector<mtmd_image_f32> entries;
    // grid size is required for llava-uhd style models

    mtmd_image_f32 overview; // overview image (downscaled image)
    int grid_x = 0;
    int grid_y = 0;

    void append(const mtmd_hparams & hparams, const mtmd_image_u8 & img, bool normalized = true);
    void append(const mtmd_hparams & hparams, const std::vector<mtmd_image_u8> & imgs, bool normalized = true);
    void append(const mtmd_hparams & hparams, mtmd_image_f32 & img, bool normalized = true);

    void append_overview(const mtmd_hparams & hparams, const mtmd_image_u8 & img, bool normalized = true);
    bool has_overview() const {
        return overview.nx() > 0 || overview.ny() > 0;
    }
};

// base class, models must inherit from this class
struct mtmd_image_preprocessor {
    const mtmd_hparams & hparams;

    mtmd_image_preprocessor(const mtmd_model * model): hparams(model->hparams) {}
    mtmd_image_preprocessor(const mtmd_hparams & hparams): hparams(hparams) {}

    virtual ~mtmd_image_preprocessor() = default;
    virtual mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const = 0;
    // frames of a video, which the video helper may have already sized
    virtual mtmd_image_preproc_out preprocess_video_frame(const mtmd_image_u8 & img) const { return preprocess(img); }
    // frame size of a video with n_frames sampled frames, as the reference video processor; false if none
    virtual bool get_video_frame_size(int /*n_frames*/, int /*width*/, int /*height*/, mtmd_image_size & /*out*/) const { return false; }
    // model-specific max sampled video frames (0 = use template default)
    virtual int get_video_max_frames() const { return 0; }
};

/**
 * implementation of LLaVA-UHD:
 *  - https://arxiv.org/pdf/2403.11703
 *  - https://github.com/thunlp/LLaVA-UHD
 *  - https://github.com/thunlp/LLaVA-UHD/blob/302301bc2175f7e717fb8548516188e89f649753/llava_uhd/train/llava-uhd/slice_logic.py#L118
 *
 * overview:
 *   - an image always have a single overview (downscaled image)
 *   - an image can have 0 or multiple slices, depending on the image size
 *   - each slice can then be considered as a separate image
 *
 * note: the term "slice" and "tile" are used interchangeably
 *
 * for example:
 *
 * [overview] --> [slice 1] --> [slice 2]
 *           |                |
 *           +--> [slice 3] --> [slice 4]
 *
 * NOTE: for the ordering of overview, set "ov_img_first" on the mtmd_context
 */
struct mtmd_image_preprocessor_llava_uhd : mtmd_image_preprocessor {
    mtmd_image_preprocessor_llava_uhd(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preprocessor_llava_uhd(const mtmd_hparams & hparams) : mtmd_image_preprocessor(hparams) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;

    struct slice_coordinates {
        int x;
        int y;
        mtmd_image_size size;
    };

    struct slice_instructions {
        mtmd_image_size overview_size; // size of downscaled image
        mtmd_image_size refined_size;  // size of image right before slicing (must be multiple of slice size)
        mtmd_image_size grid_size;     // grid_size.width * grid_size.height = number of slices
        std::vector<slice_coordinates> slices;
    };

    virtual slice_instructions get_slice_instructions(const mtmd_image_size & original_size) const;

    struct slice_output {
        mtmd_image_u8 overview;
        std::vector<mtmd_image_u8> slices;
    };
    slice_output slice_image(const mtmd_image_u8 & img, const slice_instructions & inst) const;

protected:
    // align slices to a multiple of the merger factor (integer merger tokens per slice)
    virtual int get_slice_align() const {
        const int merge = hparams.n_merge > 0 ? hparams.n_merge : 1;
        return hparams.patch_size * merge;
    }

    // rounding for snapping a length to a multiple of the align size
    virtual int align_round(double v) const {
        return static_cast<int>(std::round(v));
    }

    mtmd_image_size get_best_resize(const mtmd_image_size & original_size, int scale_resolution, int patch_size, bool allow_upscale = false) const;

    /**
     * Selects the best resolution from a list of possible resolutions based on the original size.
     *
     * For example, when given a list of resolutions:
     *  - 100x100
     *  - 200x100
     *  - 100x200
     *  - 200x200
     *
     * And an input image of size 111x200, then 100x200 is the best fit (least wasted resolution).
     *
     * @param original_size The original size of the image
     * @param possible_resolutions A list of possible resolutions
     * @return The best fit resolution
     */
    mtmd_image_size select_best_resolution(const mtmd_image_size & original_size, const std::vector<mtmd_image_size> & possible_resolutions) const;

private:
    mtmd_image_size resize_maintain_aspect_ratio(const mtmd_image_size & orig, const mtmd_image_size & target_max) const;
    int ensure_divide(int length, int patch_size) const;
    mtmd_image_size get_refine_size(const mtmd_image_size & original_size, const mtmd_image_size & grid, int scale_resolution, int patch_size, bool allow_upscale = false) const;
    mtmd_image_size get_best_grid(const int max_slice_nums, const int multiple, const float log_ratio) const;
};

// downscale or upscale the input image to fixed size
struct mtmd_image_preprocessor_fixed_size : mtmd_image_preprocessor {
    mtmd_image_preprocessor_fixed_size(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// resize image to multiple of patch_size*n_merge, while preserving aspect ratio
// if image_resize_pad is true, the resized image will be padded, otherwise it will be either stretched or center-cropped depending on image_resize_pad
// this is used by models with native support for dynamic image size, for example: Qwen-VL, Pixtral, Kimi-VL, etc
struct mtmd_image_preprocessor_dyn_size : mtmd_image_preprocessor {
    mtmd_image_preprocessor_dyn_size(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preprocessor_dyn_size(const mtmd_hparams & hparams) : mtmd_image_preprocessor(hparams) {}
    static mtmd_image_size get_target_size(const mtmd_hparams & hparams, const mtmd_image_size & original_size);
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    virtual mtmd_image_size target_size(const mtmd_image_size & original_size) const { return get_target_size(hparams, original_size); }
};

// Kimi-K2.5 / K3.1 navit_resize_image: scale down to the patch limits, then pad bottom-right with black to a multiple of patch_size*n_merge
struct mtmd_image_preprocessor_kimik25 : mtmd_image_preprocessor {
    mtmd_image_preprocessor_kimik25(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// Qwen3-VL, same as dyn_size for images, video frames are sized as Qwen3VLVideoProcessor
struct mtmd_image_preprocessor_qwen3vl : mtmd_image_preprocessor_dyn_size {
    using mtmd_image_preprocessor_dyn_size::mtmd_image_preprocessor_dyn_size;
    // the video helper sizes the frames (get_video_frame_size), they are only snapped to the grid
    mtmd_image_preproc_out preprocess_video_frame(const mtmd_image_u8 & img) const override;
    bool get_video_frame_size(int n_frames, int width, int height, mtmd_image_size & out) const override;
    int get_video_max_frames() const override;

    mtmd_image_preproc_out resize_to(const mtmd_image_u8 & img, const mtmd_image_size & size) const;
    // with temporal_factor > 1 it is the Qwen3-VL video variant over n_frames
    static mtmd_image_size smart_resize(int width, int height, int factor, int64_t min_pixels, int64_t max_pixels,
                                        int n_frames = 1, int temporal_factor = 1);
};

// LFM3-VL, same as qwen3vl but images are sized exactly as the transformers Qwen2-VL smart_resize
// an image above image_input_max_pixels is first downscaled to it, as Pillow does (d1 media.py cap_pixels)
struct mtmd_image_preprocessor_lfm3vl : mtmd_image_preprocessor_qwen3vl {
    using mtmd_image_preprocessor_qwen3vl::mtmd_image_preprocessor_qwen3vl;
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    mtmd_image_size target_size(const mtmd_image_size & original_size) const override;
};

// GLM 5.3 flash, similar to dyn_size, but each edge is aligned up to patch_size*n_merge, and max budget is met by a search over the height with the width scaled proportionally
struct mtmd_image_preprocessor_glm5v : mtmd_image_preprocessor {
    mtmd_image_preprocessor_glm5v(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// similar to mtmd_image_preprocessor_dyn_size, but cap the longest edge at hparams.image_longest_edge, while preserving aspect ratio
struct mtmd_image_preprocessor_longest_edge : mtmd_image_preprocessor {
    mtmd_image_preprocessor_longest_edge(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    static mtmd_image_size get_target_size(const mtmd_hparams & hparams, const mtmd_image_size & original_size);
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// ref: inference/image_processor.py in the HF repo (DeepSeek-V4-Flash-Vision)
struct mtmd_image_preprocessor_deepseek4v : mtmd_image_preprocessor {
    mtmd_image_preprocessor_deepseek4v(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;

private:
    struct grid_info {
        int n_llm_h;
        int n_llm_w;
        int n_tokens; // token count of the block (incl. newline/pad rows and start/end, excl. lead pads)
    };
    static grid_info grid_tokens(int best_height, int best_width, int patch_size, int r);
    static void solve_resize_ratio(int height, int width, int p, int r, int max_n_token, int & best_height, int & best_width);
    static void safe_resize(int height, int width, int & best_height, int & best_width, int p, int r, int max_n_token);
};

// ref: inference/image_processor.py in the HF repo (DeepSeek-V4.1-Flash): plan_image_grid / load_image
struct mtmd_image_preprocessor_deepseek41v : mtmd_image_preprocessor {
    mtmd_image_preprocessor_deepseek41v(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    // target pixel size (multiples of patch_size) for an image of the given size, exposed for tests
    static void plan_grid(int width, int height, int p, int r, int max_n_token, int min_pixels,
                          int & best_width, int & best_height);
};

// custom llava-uhd slicing logic for MiniCPM-V
struct mtmd_image_preprocessor_minicpmv : mtmd_image_preprocessor_llava_uhd {
    using mtmd_image_preprocessor_llava_uhd::mtmd_image_preprocessor_llava_uhd;
    slice_instructions get_slice_instructions(const mtmd_image_size & original_size) const override;

protected:
    // always patch_size * 4, even in 4x mode (the 2x2 vit_merger slot stays)
    int get_slice_align() const override {
        return hparams.patch_size * 4;
    }

    // Python's round() breaks ties to even, unlike std::round
    int align_round(double v) const override {
        const double fl = std::floor(v);
        const double diff = v - fl;
        if (diff > 0.5) {
            return static_cast<int>(fl) + 1;
        }
        if (diff < 0.5) {
            return static_cast<int>(fl);
        }
        const int lo = static_cast<int>(fl);
        return (lo % 2 == 0) ? lo : lo + 1;
    }
};

// MiniCPM-OCR 1.0: find_best_resize aligns to patch_size * n_merge (28 in 4x).
struct mtmd_image_preprocessor_minicpm_ocr_1_0 : mtmd_image_preprocessor_minicpmv {
    using mtmd_image_preprocessor_minicpmv::mtmd_image_preprocessor_minicpmv;

protected:
    int get_slice_align() const override {
        const int merge = hparams.n_merge > 0 ? hparams.n_merge : 2;
        return hparams.patch_size * merge;
    }
};

// custom llava-uhd slicing logic for LFM2
// tiling params (min/max tiles, tile size, pixels tolerance) come from hparams
// ref: https://github.com/huggingface/transformers/blob/v5.1.0/src/transformers/models/lfm2_vl/image_processing_lfm2_vl_fast.py
struct mtmd_image_preprocessor_lfm2 : mtmd_image_preprocessor_llava_uhd {
    using mtmd_image_preprocessor_llava_uhd::mtmd_image_preprocessor_llava_uhd;
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    slice_instructions get_slice_instructions(const mtmd_image_size & original_size) const override;

    static bool should_tile(const mtmd_hparams & hparams, const mtmd_image_size & original_size);
    static mtmd_image_size smart_resize(const mtmd_hparams & hparams, const mtmd_image_size & original_size);
    static mtmd_image_size get_grid_layout(const mtmd_hparams & hparams, int height, int width);

private:
    static mtmd_image_size find_closest_aspect_ratio(
            const mtmd_hparams & hparams,
            double aspect_ratio,
            const std::vector<mtmd_image_size> & target_ratios,
            int width, int height);
    static std::vector<mtmd_image_size> get_target_ratios(const mtmd_hparams & hparams);
};

struct mtmd_image_preprocessor_idefics3 : mtmd_image_preprocessor_llava_uhd {
    mtmd_image_preprocessor_idefics3(const mtmd_model * model) : mtmd_image_preprocessor_llava_uhd(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

struct mtmd_image_preprocessor_internvl : mtmd_image_preprocessor_llava_uhd {
    mtmd_image_preprocessor_internvl(const mtmd_model * model) : mtmd_image_preprocessor_llava_uhd(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// stretch the image to a grid of tiles, add a thumbnail if there is more than 1 tile
// ref: https://github.com/huggingface/transformers/blob/main/src/transformers/models/cohere2_vision/image_processing_cohere2_vision.py
struct mtmd_image_preprocessor_cohere2v : mtmd_image_preprocessor_llava_uhd {
    mtmd_image_preprocessor_cohere2v(const mtmd_model * model) : mtmd_image_preprocessor_llava_uhd(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    slice_instructions get_slice_instructions(const mtmd_image_size & original_size) const override;
};

// DeepSeek-VL2: global view + llava-style best-fit tile grid, both padded to keep the aspect ratio
struct mtmd_image_preprocessor_deepseekvl2 : mtmd_image_preprocessor_llava_uhd {
    mtmd_image_preprocessor_deepseekvl2(const mtmd_model * model) : mtmd_image_preprocessor_llava_uhd(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// DeepSeek-OCR (v1/v2) global view + optional local tile grid
struct mtmd_image_preprocessor_deepseekocr : mtmd_image_preprocessor {
    mtmd_image_preprocessor_deepseekocr(const mtmd_model * model)
        : mtmd_image_preprocessor(model),
            fuse_row(model->proj_type == PROJECTOR_TYPE_DEEPSEEKOCR),
          base_size(hparams.image_size),
          tile_size(hparams.preproc_tile_size),
          min_tiles(hparams.preproc_min_tiles),
          max_tiles(hparams.preproc_max_tiles) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;

private:
    bool fuse_row; // v1 fuses a tile-row into one image; v2 keeps tiles separate
    int base_size; // global view
    int tile_size; // each tile
    int min_tiles;
    int max_tiles;

    std::vector<mtmd_image_size> get_target_ratios() const;
    mtmd_image_size find_closest_aspect_ratio(
            float aspect_ratio,
            const std::vector<mtmd_image_size> & target_ratios,
            int width, int height) const;
};

// custom image preprocessing for Step3VL
// ref: https://huggingface.co/stepfun-ai/Step3-VL-10B/blob/main/processing_step3.py
struct mtmd_image_preprocessor_step3vl : mtmd_image_preprocessor_llava_uhd {
    mtmd_image_preprocessor_step3vl(const mtmd_model * model) : mtmd_image_preprocessor_llava_uhd(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    static slice_instructions build_slice_instructions(const mtmd_hparams & params, const mtmd_image_size & prepared_size);

private:
    static constexpr int   default_image_longest_edge = 3024;
    static constexpr int   default_image_crop_size    = 504;
    static constexpr float small_aspect_ratio_limit   = 1.5f;
    static constexpr float wide_aspect_ratio_limit    = 4.0f;
    static constexpr float crop_rounding_threshold    = 0.2f;

    void img_u8_resize_bilinear_to_f32(
            const mtmd_image_u8 & src,
            mtmd_image_f32 & dst,
            int target_width,
            int target_height,
            const float mean[3],
            const float std[3]) const;
    static int get_image_longest_edge(const mtmd_hparams & params);
    static int determine_window_size(const mtmd_hparams & params, int longer, int shorter);
    static int calc_crop_extent(int length, int window_size);
    static std::vector<int> calc_grid(int length, int window_size);
    static mtmd_image_u8 prepare_image(const mtmd_image_u8 & img, const mtmd_hparams & params);
    static mtmd_image_u8 crop_with_black_padding(const mtmd_image_u8 & image, int x, int y, int w, int h);
};

struct mtmd_image_preprocessor_youtuvl : mtmd_image_preprocessor {
    mtmd_image_preprocessor_youtuvl(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// llava-next "anyres": stacks the overview and all tiles into one image, assembled in a single graph
struct mtmd_image_preprocessor_granite : mtmd_image_preprocessor_llava_uhd {
    mtmd_image_preprocessor_granite(const mtmd_model * model) : mtmd_image_preprocessor_llava_uhd(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};

// Granite Docling V2: split the page into image_size tiles on the aspect-closest grid allowed by the tile budget, then add a thumbnail of the whole page when split (tiles first, thumbnail last).
struct mtmd_image_preprocessor_granite_docling_v2 : mtmd_image_preprocessor_llava_uhd {
    mtmd_image_preprocessor_granite_docling_v2(const mtmd_model * model) : mtmd_image_preprocessor_llava_uhd(model) {}
    mtmd_image_preprocessor_granite_docling_v2(const mtmd_hparams & hparams) : mtmd_image_preprocessor_llava_uhd(hparams) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;

    // per-page tile budget (HF get_page_max_patches / get_tile_budget)
    int get_page_max_patches(const mtmd_image_size & orig) const;
    // aspect-closest grid (HF get_optimal_tiled_canvas), grid_x = columns, grid_y = rows
    void get_optimal_tiled_canvas(const mtmd_image_size & orig, int max_patches, int & grid_x, int & grid_y) const;
};

// pick the patch grid closest to the input aspect ratio under the per-image token cap, stretch-resize.
struct mtmd_image_preprocessor_muse_glimmer : mtmd_image_preprocessor {
    mtmd_image_preprocessor_muse_glimmer(const mtmd_model * model) : mtmd_image_preprocessor(model) {}
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
    mtmd_image_preproc_out preprocess_video_frame(const mtmd_image_u8 & img) const override;
    int get_video_max_frames() const override;
};

// pad bottom-right to a multiple of patch_size*n_merge; resize only if the image is above image_max_pixels
struct mtmd_image_preprocessor_inkling2v : mtmd_image_preprocessor {
    using mtmd_image_preprocessor::mtmd_image_preprocessor;
    mtmd_image_preproc_out preprocess(const mtmd_image_u8 & img) const override;
};
