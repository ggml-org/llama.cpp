#pragma once

#include "hf-cache.h"

#include <string>
#include <vector>

struct gguf_split_info {
    std::string prefix; // tag included
    std::string tag;
    int index;
    int count;
};

gguf_split_info get_gguf_split_info(const std::string & path);

hf_cache::hf_file find_best_model(const hf_cache::hf_files & files,
                                  const std::string        & tag);
