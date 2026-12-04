// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "dispatch-softmax-mask.h"

#include "dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <utility>

// engine#3709: GGML_OP_SOFT_MAX with an f32 mask AND one sink logit per head, which is how Inkling-2-Mini's
// non-flash attention scores its 24 query heads. common.softmax_mask_rows_f32 (engine#3549) takes exactly two
// inputs and sends a third to the CPU by design, so it never competes with this one. The arithmetic is
// ggml-cpu's: max = max(max(w), sink[head]), sum = sum(exp(w - max)) + exp(sink[head] - max).
// Note: in Inkling-2-Mini's graph the sink input is a zero fill (src/models/inkling2.cpp, ggml_fill(..., 0.0f)), so
// there the sink term only ever contributes exp(0 - max); the sink arithmetic is not otherwise load-bearing for Inkling.
namespace ggml::hrx {

namespace {

static constexpr KernelCatalogRef kSoftmaxMaskSinkRowsF32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_softmax_mask_rows_sink_f32");

// The row count past which one lane per row loses to the CPU (see the measurement in the matcher).
static constexpr int64_t kSoftmaxMaskSinkDecodeRows = 8;

bool match_softmax_mask_sink_rows_f32(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->inputs.size() != 3) {
        return false;  // two inputs: common.softmax_mask_rows_f32
    }
    const SoftMaxParams * params = op_params_as<SoftMaxParams>(node->params);
    if (params == nullptr || !std::isfinite(params->scale) || params->max_bias != 0.0f) {
        return false;  // ALiBi stays on the CPU
    }
    const Value * input  = context.graph.values().find(node->inputs[0]);
    const Value * mask   = context.graph.values().find(node->inputs[1]);
    const Value * sinks  = context.graph.values().find(node->inputs[2]);
    const Value * output = context.graph.values().find(node->output);
    if (input == nullptr || mask == nullptr || sinks == nullptr || output == nullptr ||
        input->type != GGML_TYPE_F32 || mask->type != GGML_TYPE_F32 || sinks->type != GGML_TYPE_F32 ||
        output->type != GGML_TYPE_F32 || !input->contiguous || !output->contiguous || !sinks->contiguous ||
        input->ne != output->ne) {
        return false;
    }
    const int64_t cols    = input->ne[0];
    const int64_t q_rows  = input->ne[1];
    const int64_t heads   = input->ne[2] * input->ne[3];
    const int64_t rows    = q_rows * heads;
    if (cols < 1 || cols > 65535 || rows < 1 || rows > 16777215 || q_rows < 1) {
        return false;
    }
    // Decode-shaped only. Three scalar passes per row, one lane per row: fine for a decode step (q_rows = 1,
    // 24 heads) and slower than the CPU for a prefill batch. Measured on Inkling-2-Mini (UD-Q4_K_XL, -fa 0):
    // with the grouped matmuls already gated off prefill, pp512 was 56.44 +/- 9.67 against the parent's
    // 70.79 +/- 0.83, and tg32 gained (8.67 vs 7.18), so the remaining prefill cost is this kernel (engine#3709).
    if (q_rows > kSoftmaxMaskSinkDecodeRows) {
        return false;
    }
    // one sink per head, packed: the kernel indexes it by row / q_rows
    if (sinks->ne[0] != heads || sinks->nb[0] != sizeof(float) ||
        sinks->ne[1] * sinks->ne[2] * sinks->ne[3] != 1) {
        return false;
    }
    if (mask->nb[0] != sizeof(float) || mask->ne[0] < cols || mask->ne[1] < q_rows || mask->ne[2] != 1 ||
        mask->ne[3] != 1 || mask->nb[1] % sizeof(float) != 0) {
        return false;
    }
    const int64_t mask_stride = static_cast<int64_t>(mask->nb[1] / sizeof(float));
    const int64_t mask_span   = (q_rows - 1) * mask_stride + cols;
    if (mask_stride < cols || mask_span > (int64_t{ 1 } << 30)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel                         = make_kernel_specialization(kSoftmaxMaskSinkRowsF32Kernel);
    dispatch.kernel.workload_specialization = WorkloadSpecialization::Dynamic;
    dispatch.kernel.compile_parameters.emplace("ggml.softmax_mask_rows_sink_f32.scale",
                                               common_to_config_value(params->scale));
    dispatch.kernel.integer_parameters.emplace("column_count", cols);
    dispatch.kernel.integer_parameters.emplace("row_count", rows);
    dispatch.kernel.integer_parameters.emplace("q_row_count", q_rows);
    dispatch.kernel.integer_parameters.emplace("mask_stride", mask_stride);
    dispatch.kernel.integer_parameters.emplace("mask_span", mask_span);
    dispatch.bindings.push_back({ input->storage_root, input->storage_offset, input->byte_count });
    dispatch.bindings.push_back({ mask->storage_root, mask->storage_offset, static_cast<size_t>(mask_span) * sizeof(float) });
    dispatch.bindings.push_back({ sinks->id, 0, sinks->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_softmax_mask_sink_dispatches(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.softmax_mask_sink_rows_f32",
        GGML_OP_SOFT_MAX,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_softmax_mask_sink_rows_f32,
    });
}

}  // namespace ggml::hrx
