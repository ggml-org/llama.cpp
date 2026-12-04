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
#include "dispatch-grouped-mul-mat.h"

#include "ggml.h"
#include "kernel-corpus/kernel-corpus-catalog-verify.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <utility>

namespace ggml::hrx {
namespace {

static constexpr KernelCatalogRef kGroupedMulMatF16F32Kernel =
    GGML_HRX_KERNEL_REF("loom_libs", "ggml_grouped_mul_mat_f16_f32");

// The token count past which this kernel loses to the CPU (see the measurement in the matcher).
static constexpr int64_t kGroupedMulMatDecodeTokens = 8;

// ne[0..2] as given, ne[3] == 1, and densely packed with the given element size
static bool packed_3d(const Value & value, int64_t ne0, int64_t ne1, int64_t ne2, size_t element_size) {
    if (value.ne[0] != ne0 || value.ne[1] != ne1 || value.ne[2] != ne2 || value.ne[3] != 1) {
        return false;
    }
    return value.nb[0] == element_size && value.nb[1] == element_size * static_cast<size_t>(ne0) &&
           value.nb[2] == value.nb[1] * static_cast<size_t>(ne1);
}

// Why a grouped MUL_MAT was declined: silent unless GGML_HRX_GMM_DEBUG is set, and each distinct reason prints
// once, because a decode graph offers the same shape 48 times (engine#3709).
static bool decline(const char * reason, const Value * a = nullptr, const Value * b = nullptr, const Value * c = nullptr) {
    static bool on = std::getenv("GGML_HRX_GMM_DEBUG") != nullptr;
    if (on) {
        static std::set<std::string> seen;
        std::string key = reason;
        for (const Value * v : { a, b, c }) {
            if (v == nullptr) {
                continue;
            }
            char buf[128];
            std::snprintf(buf, sizeof(buf), " ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] t=%d",
                          (long long) v->ne[0], (long long) v->ne[1], (long long) v->ne[2], (long long) v->ne[3],
                          v->nb[0], v->nb[1], v->nb[2], v->nb[3], (int) v->type);
            key += buf;
        }
        if (seen.insert(key).second) {
            std::fprintf(stderr, "hrx grouped_mul_mat: declined (%s):%s\n", reason, key.substr(std::strlen(reason)).c_str());
        }
    }
    return false;
}

static bool match_grouped_mul_mat_dispatch(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * weight = context.graph.values().find(node->inputs[0]);
    const Value * input  = context.graph.values().find(node->inputs[1]);
    const Value * output = context.graph.values().find(node->output);
    if (weight == nullptr || input == nullptr || output == nullptr) {
        return false;
    }
    if (weight->type != GGML_TYPE_F16 || input->type != GGML_TYPE_F32 || output->type != GGML_TYPE_F32) {
        return decline("dtype", weight, input, output);
    }
    const int64_t k  = weight->ne[0];
    const int64_t n  = weight->ne[1];
    const int64_t g  = weight->ne[2];  // weight groups: the kv heads of a grouped-query attention
    const int64_t m  = input->ne[1];
    const int64_t gi = input->ne[2];   // input groups: the query heads, g * group_divisor of them
    // only the batched case: 2-D weights belong to the regular MUL_MAT kernels
    if (g < 2 || g > 4096 || k < 1 || k > 65536 || n < 1 || n > 65536 || m < 1 || m > 65535) {
        return decline("extent", weight, input, output);
    }
    // Decode-shaped only. This kernel computes one output element per workitem with a scalar k loop, which is
    // fine at m=1 and much slower than the CPU's vectorised path at prefill: measured on Inkling-2-Mini
    // (UD-Q4_K_XL, -fa 0) pp512 went 70.79 -> 38.93 tok/s with the kernel claiming prefill (engine#3709).
    // Prefill stays on the CPU until there is a tiled or wmma variant to take it.
    if (m > kGroupedMulMatDecodeTokens) {
        return decline("prefill-batch", weight, input, output);
    }
    // Broadcast: every weight group serves a run of `group_divisor` input groups, which is how the K and V
    // projections of grouped-query attention run (Inkling-2-Mini: 24 query heads over 8 kv heads, divisor 3 --
    // engine#3709). A divisor of 1 is the old one-weight-per-group case.
    if (gi < g || gi > 4096 || gi % g != 0) {
        return decline("group-broadcast", weight, input, output);
    }
    const int64_t group_divisor = gi / g;
    // The weight need not be packed: Inkling's KQV weight is a KV-cache view, [128,256,8] with a 1024-element
    // row stride, because one position's 8 kv heads are contiguous and a head's 128 columns are strided by that.
    // The kernel takes the row and group strides explicitly, so both layouts go through one code path.
    if (weight->nb[0] != sizeof(uint16_t) || weight->nb[1] < static_cast<size_t>(k) * sizeof(uint16_t)) {
        return decline("weight-element-stride", weight);
    }
    const int64_t weight_row_stride   = static_cast<int64_t>(weight->nb[1] / sizeof(uint16_t));
    const int64_t weight_group_stride = static_cast<int64_t>(weight->nb[2] / sizeof(uint16_t));
    // No ordering between the two strides: in the KV-cache view a head's columns are contiguous (group stride
    // 128 elements) while positions are a row stride of 1024, so groups interleave *inside* a position.
    if (weight->nb[2] % sizeof(uint16_t) != 0 || weight_group_stride < k) {
        return decline("weight-group-stride", weight);
    }
    // the flat view the kernel reads is bounded by the largest element index + 1, and must stay inside the tensor.
    // g already counts WEIGHT groups (weight->ne[2]); the largest one read is g - 1 (= gi / group_divisor - 1, which is
    // what the .loom kernel's own span uses). Dividing g by group_divisor again understated the bound by
    // (g - g / group_divisor) groups: 6 x 128 f16 on Inkling's KV view (review of fork #550).
    const int64_t weight_span = (g - 1) * weight_group_stride + (n - 1) * weight_row_stride + k;
    if (weight_span < 1 || weight_span > (int64_t{ 1 } << 30) ||
        static_cast<size_t>(weight_span) * sizeof(uint16_t) > weight->byte_count) {
        return decline("weight-span", weight);
    }
    // The input is strided the same way the weight is: a decode query is [128,1,24] with nb [4,12288,512], a
    // group's 128 columns contiguous and tokens a stride of all 24 heads.
    if (input->nb[0] != sizeof(float) || input->nb[1] < static_cast<size_t>(k) * sizeof(float) ||
        input->nb[2] % sizeof(float) != 0) {
        return decline("input-element-stride", input);
    }
    const int64_t input_row_stride   = static_cast<int64_t>(input->nb[1] / sizeof(float));
    const int64_t input_group_stride = static_cast<int64_t>(input->nb[2] / sizeof(float));
    if (input_group_stride < k) {
        return decline("input-group-stride", input);
    }
    const int64_t input_span = (gi - 1) * input_group_stride + (m - 1) * input_row_stride + k;
    if (input_span < 1 || input_span > (int64_t{ 1 } << 30) ||
        static_cast<size_t>(input_span) * sizeof(float) > input->byte_count) {
        return decline("input-span", input);
    }
    if (!packed_3d(*output, n, m, gi, sizeof(float))) {
        return decline("output-not-packed", output);
    }
    if (output->alias_source.value >= 0) {
        return decline("output-alias", output);
    }
    if (input->storage == output->storage || weight->storage == output->storage) {
        return decline("same-storage", weight, input, output);
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kGroupedMulMatF16F32Kernel);
    dispatch.kernel.integer_parameters.emplace("input_size", k);
    dispatch.kernel.integer_parameters.emplace("output_size", n);
    dispatch.kernel.integer_parameters.emplace("token_count", m);
    dispatch.kernel.integer_parameters.emplace("group_count", gi);
    dispatch.kernel.integer_parameters.emplace("group_divisor", group_divisor);
    dispatch.kernel.integer_parameters.emplace("weight_row_stride", weight_row_stride);
    dispatch.kernel.integer_parameters.emplace("weight_group_stride", weight_group_stride);
    dispatch.kernel.integer_parameters.emplace("input_row_stride", input_row_stride);
    dispatch.kernel.integer_parameters.emplace("input_group_stride", input_group_stride);
    dispatch.bindings.push_back({ weight->id, 0, weight->byte_count });
    dispatch.bindings.push_back({ input->id, 0, input->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });

    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_grouped_mul_mat_dispatch(DispatchRegistryBuilder & registry) {
    registry.add({
        "common.grouped_mul_mat_f16_f32",
        GGML_OP_MUL_MAT,
        DispatchMatchKind::SingleOp,
        0,
        DispatchSource::Common,
        match_grouped_mul_mat_dispatch,
    });
}

}  // namespace ggml::hrx
