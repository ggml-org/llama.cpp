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
//
// engine #3824: the rule for common.get_rows_strided_f32 (get-rows-strided.h), without a device. Builds the gathers
// with ggml itself (CPU backend), takes the facts the way device_supports_op does, and checks
//   1. which shapes the form claims: the qwen4exp hc_inject crop yes; packed sources, overlapping rows, F16 no;
//   2. that the kernel's index formula (b * batch_stride + id * row_stride + column, ggml_get_rows_strided_f32 in
//      ops/small_rows_f32.loom) reads exactly what the CPU GET_ROWS returns, element for element.
// The HRX kernel itself is checked against the CPU in test-hrx-ops (get_rows.strided_f32.*).

#include "get-rows-strided.h"

#include "ggml.h"
#include "ggml-cpu.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;

static void check(bool ok, const std::string & what) {
    if (!ok) {
        std::printf("FAIL %s\n", what.c_str());
        ++failures;
    }
}

static ggml::hrx::get_rows_strided_facts facts_of(const ggml_tensor * op) {
    ggml::hrx::get_rows_strided_facts f;
    f.src_type    = op->src[0]->type;
    f.ids_type    = op->src[1]->type;
    f.out_type    = op->type;
    f.src_bytes   = static_cast<int64_t>(ggml_nbytes(op->src[0]));
    f.out_is_view = op->view_src != nullptr;
    for (int i = 0; i < 4; ++i) {
        f.src_ne[i] = op->src[0]->ne[i];
        f.src_nb[i] = static_cast<int64_t>(op->src[0]->nb[i]);
        f.ids_ne[i] = op->src[1]->ne[i];
        f.ids_nb[i] = static_cast<int64_t>(op->src[1]->nb[i]);
        f.out_ne[i] = op->ne[i];
        f.out_nb[i] = static_cast<int64_t>(op->nb[i]);
    }
    return f;
}

static ggml_context * new_context() {
    ggml_init_params params = { 64 * 1024 * 1024, nullptr, false };
    return ggml_init(params);
}

// The gather the kernel performs, from the plan alone, reading the source as the flat span the binding covers.
static std::vector<float> kernel_formula(const ggml::hrx::get_rows_strided_plan & p, const float * span,
                                         const int32_t * ids) {
    std::vector<float> out(static_cast<size_t>(p.width * p.id_count * p.batch_count));
    for (int64_t linear = 0; linear < static_cast<int64_t>(out.size()); ++linear) {
        const int64_t per_batch = p.width * p.id_count;
        const int64_t batch = linear / per_batch, within = linear % per_batch;
        const int64_t slot = within / p.width, column = within % p.width;
        int64_t id = ids[batch * p.id_stride + slot];
        id = id < 0 || id >= p.source_rows ? 0 : id;
        int64_t src = batch * p.batch_stride + id * p.row_stride + column;
        src = src < p.source_extent ? src : 0;
        out[static_cast<size_t>(linear)] = span[src];
    }
    return out;
}

// qwen4exp build_hc_mix: lo_inject [n_lo + hc, nt], inject = view_2d(lo_inject, hc, nt, nb1, n_lo floats), then the
// last layer's crop get_rows(inject, out_ids).
static void hc_inject_case(int64_t n_lo, int64_t hc, int64_t nt, std::vector<int32_t> out_ids) {
    ggml_context * ctx = new_context();
    ggml_tensor * lo_inject = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_lo + hc, nt);
    for (int64_t i = 0; i < ggml_nelements(lo_inject); ++i) {
        static_cast<float *>(lo_inject->data)[i] = 0.25f * static_cast<float>(i) - 3.0f;
    }
    ggml_tensor * inject = ggml_view_2d(ctx, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(GGML_TYPE_F32, n_lo));
    ggml_tensor * ids    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, static_cast<int64_t>(out_ids.size()));
    std::memcpy(ids->data, out_ids.data(), out_ids.size() * sizeof(int32_t));
    ggml_tensor * rows = ggml_get_rows(ctx, inject, ids);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, rows);
    check(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "cpu compute");

    const std::string tag = "hc_inject n_lo=" + std::to_string(n_lo) + " hc=" + std::to_string(hc) + " nt=" +
                            std::to_string(nt) + " ids=" + std::to_string(out_ids.size());
    ggml::hrx::get_rows_strided_plan plan;
    check(ggml::hrx::get_rows_strided_f32_plan(facts_of(rows), plan), tag + ": claimed");
    check(plan.width == hc && plan.row_stride == n_lo + hc && plan.batch_stride == 0 &&
              plan.source_rows == nt && plan.id_count == static_cast<int64_t>(out_ids.size()),
          tag + ": plan parameters");
    check(plan.source_extent == (nt - 1) * (n_lo + hc) + hc, tag + ": extent ends at the last slice element");
    const std::vector<float> want(static_cast<const float *>(rows->data),
                                  static_cast<const float *>(rows->data) + ggml_nelements(rows));
    const std::vector<float> got = kernel_formula(plan, static_cast<const float *>(inject->data), out_ids.data());
    check(got == want, tag + ": kernel formula == CPU GET_ROWS (bit-exact)");
    ggml_free(ctx);
}

// A batched source [W, S, B] cut from a wider [W + pad, S, B] tensor, ids [R, B].
static void batched_case() {
    ggml_context * ctx = new_context();
    const int64_t w = 3, pad = 5, s = 6, b = 3, r = 4;
    ggml_tensor * wide = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, w + pad, s, b);
    for (int64_t i = 0; i < ggml_nelements(wide); ++i) {
        static_cast<float *>(wide->data)[i] = static_cast<float>(i) * 0.5f + 1.0f;
    }
    ggml_tensor * src = ggml_view_3d(ctx, wide, w, s, b, wide->nb[1], wide->nb[2], ggml_row_size(GGML_TYPE_F32, 2));
    ggml_tensor * ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, r, b);
    std::vector<int32_t> id_values = { 5, 0, 3, 3, 1, 2, 4, 0, 0, 5, 2, 1 };
    std::memcpy(ids->data, id_values.data(), id_values.size() * sizeof(int32_t));
    ggml_tensor * rows = ggml_get_rows(ctx, src, ids);
    ggml_cgraph * gf   = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, rows);
    check(ggml_graph_compute_with_ctx(ctx, gf, 1) == GGML_STATUS_SUCCESS, "cpu compute (batched)");
    ggml::hrx::get_rows_strided_plan plan;
    check(ggml::hrx::get_rows_strided_f32_plan(facts_of(rows), plan), "batched: claimed");
    check(plan.row_stride == w + pad && plan.batch_stride == (w + pad) * s && plan.batch_count == b,
          "batched: strides");
    const std::vector<float> want(static_cast<const float *>(rows->data),
                                  static_cast<const float *>(rows->data) + ggml_nelements(rows));
    const std::vector<float> got = kernel_formula(plan, static_cast<const float *>(src->data), id_values.data());
    check(got == want, "batched: kernel formula == CPU GET_ROWS (bit-exact)");
    ggml_free(ctx);
}

static void decline_cases() {
    ggml_context * ctx = new_context();
    ggml::hrx::get_rows_strided_plan plan;
    ggml_tensor * ids = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 2);
    // a packed F32 source keeps its existing form (common.get_rows.f32 / common.get_rows_small_f32)
    ggml_tensor * packed4 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, 8);
    check(!ggml::hrx::get_rows_strided_f32_plan(facts_of(ggml_get_rows(ctx, packed4, ids)), plan), "packed w=4 declined");
    ggml_tensor * packed3 = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 3, 8);
    check(!ggml::hrx::get_rows_strided_f32_plan(facts_of(ggml_get_rows(ctx, packed3, ids)), plan), "packed w=3 declined");
    // F16 strided source: not this form (the add-on's own gathers ask hip_tensor_claimed)
    ggml_tensor * wide16 = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 12, 8);
    ggml_tensor * view16 = ggml_view_2d(ctx, wide16, 4, 8, wide16->nb[1], 0);
    check(!ggml::hrx::get_rows_strided_f32_plan(facts_of(ggml_get_rows(ctx, view16, ids)), plan), "f16 declined");
    // overlapping rows (row stride below the width) are not a gather this kernel states
    ggml_tensor * flat    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 64);
    ggml_tensor * overlap = ggml_view_2d(ctx, flat, 4, 8, 2 * sizeof(float), 0);
    check(!ggml::hrx::get_rows_strided_f32_plan(facts_of(ggml_get_rows(ctx, overlap, ids)), plan), "overlap declined");
    // the kernel's exclusive bounds: width 65536 declined
    ggml_tensor * huge  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 65536 + 4, 2);
    ggml_tensor * hview = ggml_view_2d(ctx, huge, 65536, 2, huge->nb[1], 0);
    check(!ggml::hrx::get_rows_strided_f32_plan(facts_of(ggml_get_rows(ctx, hview, ids)), plan), "width 65536 declined");
    ggml_free(ctx);
}

int main() {
    hc_inject_case(16, 4, 2, { 1 });            // the refused node's shape: [4,2] -> [4,1], last token
    hc_inject_case(16, 4, 7, { 6, 0, 3 });      // a verify batch's outputs
    hc_inject_case(2048, 4, 32, { 31 });        // a wide stride (n_lo chosen large; the rule does not depend on it)
    batched_case();
    decline_cases();
    if (failures != 0) {
        std::printf("test-hrx-get-rows-strided: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test-hrx-get-rows-strided: OK\n");
    return 0;
}
