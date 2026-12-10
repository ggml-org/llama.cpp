#pragma once

#include "mtmd.h"

#include <string>
#include <vector>

// !!! Internal header, to be used by mtmd and its unit tests only !!!

#define MTMD_INTERNAL_HEADER

// bitmap is null for text parts
struct mtmd_internal_part {
    std::string text;
    const mtmd_bitmap * bitmap;
    // only used for text parts
    bool parse_special = false;
};

// [QWEN_VIDEO] merged parts are erased from `parts`, so one group always maps to one part
std::vector<std::vector<const mtmd_bitmap *>> mtmd_group_mergeable_bitmaps(std::vector<mtmd_internal_part> & parts, int n_merge);

struct mtmd_image_preprocessor;
struct mtmd_subctx_gen_state;

// mtmd_get_video_config() for a given template, without a context
mtmd_video_config mtmd_video_config_init(mtmd_video_template tmpl, const mtmd_image_preprocessor * preproc,
                                         int32_t src_width, int32_t src_height,
                                         int32_t src_n_frames, float src_fps);

// Drama 3 opaque state snapshot helpers (called by mtmd_gen_state_* and unit tests)
size_t mtmd_drama3_state_get_size(const mtmd_subctx_gen_state * gen_state, size_t n_layers);
size_t mtmd_drama3_state_get_data(const mtmd_subctx_gen_state * gen_state, size_t n_layers, uint8_t * dst, size_t size);
size_t mtmd_drama3_state_set_data(mtmd_subctx_gen_state * gen_state, size_t n_layers, const uint8_t * src, size_t size);
