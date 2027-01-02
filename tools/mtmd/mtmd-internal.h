#pragma once

#include "mtmd.h"

#include <list>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

// !!! Internal header, to be used by mtmd and its unit tests only !!!

#define MTMD_INTERNAL_HEADER

struct mtmd_embd_cache {
    size_t limit  = 0;
    size_t size   = 0;
    std::list<std::pair<std::string, std::vector<float>>> lru;
    std::unordered_map<std::string, std::list<std::pair<std::string, std::vector<float>>>::iterator> index;
    size_t n_hit  = 0;
    size_t n_miss = 0;

    bool enabled() const { return limit > 0; }

    const std::vector<float> * get(const std::string & key) {
        auto it = index.find(key);
        if (it == index.end()) {
            return nullptr;
        }
        lru.splice(lru.begin(), lru, it->second);
        return &it->second->second;
    }

    void erase(const std::string & key) {
        auto it = index.find(key);
        if (it == index.end()) {
            return;
        }
        size -= it->second->second.size() * sizeof(float);
        lru.erase(it->second);
        index.erase(it);
    }

    void put(const std::string & key, std::vector<float> vec) {
        if (!enabled() || key.empty() || vec.empty()) {
            return;
        }
        if (vec.size() > limit / sizeof(float)) {
            erase(key);
            return;
        }
        const size_t bytes = vec.size() * sizeof(float);
        auto it = index.find(key);
        if (it != index.end()) {
            if (it->second->second.size() != vec.size()) {
                erase(key);
            } else {
                lru.splice(lru.begin(), lru, it->second);
                it->second->second = std::move(vec);
                return;
            }
        }
        while (bytes > limit - size && !lru.empty()) {
            size -= lru.back().second.size() * sizeof(float);
            index.erase(lru.back().first);
            lru.pop_back();
        }
        lru.emplace_front(key, std::move(vec));
        index[key] = lru.begin();
        size += bytes;
    }
};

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

// mtmd_get_video_config() for a given template, without a context
mtmd_video_config mtmd_video_config_init(mtmd_video_template tmpl, const mtmd_image_preprocessor * preproc,
                                         int32_t src_width, int32_t src_height,
                                         int32_t src_n_frames, float src_fps);

// MiniCPM-V 4.7 canvas chunk with no pixels, for decoder-position tests.
// n_col * n_row == 0 means overview only.
mtmd_input_chunk * mtmd_test_create_canvas_chunk(int ov_nx, int ov_ny, int n_col, int n_row, int nx, int ny);
