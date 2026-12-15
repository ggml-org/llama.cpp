#pragma once

#include "driver.h"
#include "qwen35-protocol.h"

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace q35_hex {

struct distilled_weights {
    size_t         arena_bytes = 0;
    q35_weight_dir dir         = {};
    uint32_t       n_slabs     = 0;
    rpcmem_arena   slabs[Q35_MAX_WEIGHT_SLABS];
};

bool load_qwen35_4b_weights(
    const char *                   path_model,
    const std::vector<std::string> & splits,
    bool                           no_alloc,
    distilled_weights &            out,
    std::string &                  err);

} // namespace q35_hex
