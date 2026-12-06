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

#include "dispatch-mul-mat-rocmfp4.h"

#include "dispatch-mul-mat-common.h"
#include "ggml.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <utility>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kMulMatVecRocmFp4F32Kernel =
    GGML_HRX_KERNEL_REF("hrx", "ggml_mul_mat_vec_rocmfp4_f32");

// ROCmFP4 weight x f32 activation matvec (engine#3851 step 1). A row is 18 bytes per 32 values for
// type 100 (two UE4M3 scales) and 17 for type 101 (one), which the kernel takes as launch
// parameters alongside the shape, so one compiled kernel serves both.
static bool match_rocmfp4_matvec_dispatch(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * weight = common_graph_value(context.graph, node->inputs[0]);
    const Value * input  = common_graph_value(context.graph, node->inputs[1]);
    const Value * output = common_graph_value(context.graph, node->output);
    if (weight == nullptr || input == nullptr || output == nullptr) {
        return false;
    }
    if (weight->type != GGML_TYPE_Q4_0_ROCMFP4 && weight->type != GGML_TYPE_Q4_0_ROCMFP4_FAST) {
        return false;
    }
    if (input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32) {
        return false;
    }
    if (!common_is_2d(*weight) || !common_is_2d(*input) || !common_is_2d(*output) || !weight->contiguous ||
        !input->contiguous || !output->contiguous) {
        return false;
    }
    const int64_t input_size  = weight->ne[0];
    const int64_t output_size = weight->ne[1];
    const int64_t token_count = input->ne[1];
    if (input_size <= 0 || input_size % 32 != 0 || input->ne[0] != input_size || output->ne[0] != output_size) {
        return false;
    }
    // the kernel bounds these three values with index.assume (input_size 32..1048576, output_size
    // 1..262144, token_count 1..4096): outside them the assumption it is lowered against is false,
    // which is undefined behaviour rather than a fallback. Decline the node and let another matcher
    // (or the backend's own path) take it.
    if (input_size > 1048576 || output_size > 262144 || token_count > 4096) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kMulMatVecRocmFp4F32Kernel);
    dispatch.kernel.integer_parameters.emplace("input_size", input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", output_size);
    dispatch.kernel.integer_parameters.emplace("token_count", token_count);
    dispatch.kernel.integer_parameters.emplace("block_bytes", (int64_t) ggml_type_size(weight->type));
    dispatch.kernel.integer_parameters.emplace("dual_scale", weight->type == GGML_TYPE_Q4_0_ROCMFP4 ? 1 : 0);
    dispatch.bindings.push_back({ input->id, 0, input->byte_count });
    dispatch.bindings.push_back({ weight->id, 0, weight->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_mul_mat_rocmfp4_dispatch(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.mul_mat.rocmfp4_matvec_f32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::SingleOp,
        // below common.mul_mat.iq3_xxs_matvec_f32 (84): a ROCmFP4 weight is never an IQ3_XXS one, and
        // above the generic f32 matchers (80/70/60), which cannot read these types at all
        83,
        DispatchSource::Common,
        match_rocmfp4_matvec_dispatch,
    });
}

}  // namespace ggml::hrx
