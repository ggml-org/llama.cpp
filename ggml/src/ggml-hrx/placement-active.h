// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// engine #3824: ggml_build_forward_select() keeps every branch in graph->nodes but sets GGML_TENSOR_FLAG_COMPUTE only on
// the selected one. An unselected branch never runs, so the placement census must not count it (the graph importer
// skips it too). Tested without a device in tests/test-hrx-placement-inactive.cpp.

#pragma once

#include "ggml.h"

namespace ggml::hrx {

// false: an unselected forward_select branch. It never runs, so it cannot be misplaced.
inline bool placement_node_is_computed(const ggml_tensor * node) {
    return node != nullptr && (node->flags & GGML_TENSOR_FLAG_COMPUTE) != 0;
}

}  // namespace ggml::hrx
