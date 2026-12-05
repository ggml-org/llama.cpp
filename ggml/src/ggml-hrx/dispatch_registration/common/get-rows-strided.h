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
// engine #3824: GET_ROWS of F32 rows read through a row stride (common.get_rows_strided_f32, kernel
// ggml_get_rows_strided_f32 in ops/small_rows_f32.loom). Every other GET_ROWS form needs a contiguous source, so a
// gather over a column slice of a wider tensor -- qwen4exp's hyper-connection inject, a [4, n_tokens] view of the
// hc_down/inject projection at a row stride of n_lo + 4 floats, cropped by out_ids on the last layer -- had no HRX
// form and ran on the CPU (the one live node that kept Qwen4 from loading under GGML_HRX_STRICT=1).
//
// One rule, two callers: the matcher (graph values) and device_supports_op (ggml tensors) both build these facts and
// ask get_rows_strided_f32_plan(). Header-only and free of ggml/graph types, so tests/test-hrx-get-rows-strided.cpp
// pins it without a device.

#pragma once

#include <cstdint>

namespace ggml::hrx {

struct get_rows_strided_facts {
    // ggml types, as int32 so this header needs no ggml include (GGML_TYPE_F32 = 0, GGML_TYPE_I32 = 26)
    int32_t src_type = -1, ids_type = -1, out_type = -1;
    int64_t src_ne[4] = {}, src_nb[4] = {};   // nb in bytes
    int64_t ids_ne[4] = {}, ids_nb[4] = {};
    int64_t out_ne[4] = {}, out_nb[4] = {};
    int64_t src_bytes   = 0;                  // the source's byte span from its first element (ggml_nbytes)
    bool    out_is_view = false;              // the output aliases another tensor's storage
};

// The kernel's integer parameters. All strides are in floats (source) or int32 elements (ids).
struct get_rows_strided_plan {
    int64_t width = 0, id_count = 0, batch_count = 0, source_rows = 0, id_stride = 0;
    int64_t row_stride = 0, batch_stride = 0, source_extent = 0;
};

inline constexpr int32_t kGetRowsStridedF32 = 0;   // GGML_TYPE_F32
inline constexpr int32_t kGetRowsStridedI32 = 26;  // GGML_TYPE_I32

// true and a filled plan when common.get_rows_strided_f32 executes the node. Only sources that are NOT packed: a packed
// source keeps its existing form (common.get_rows.f32 for widths that are a multiple of 4, common.get_rows_small_f32
// otherwise), so this registration changes nothing for any shape that already dispatched. The bounds are the kernel's
// index.assume ranges, which are exclusive of their upper limit (engine #1259).
inline bool get_rows_strided_f32_plan(const get_rows_strided_facts & f, get_rows_strided_plan & p) {
    constexpr int64_t f32 = 4, i32 = 4;
    if (f.src_type != kGetRowsStridedF32 || f.ids_type != kGetRowsStridedI32 || f.out_type != kGetRowsStridedF32 ||
        f.out_is_view) {
        return false;
    }
    const int64_t w = f.src_ne[0], s = f.src_ne[1], b = f.src_ne[2];
    if (w < 1 || s < 1 || b < 1 || f.src_ne[3] != 1 || f.src_nb[0] != f32 || f.src_nb[1] % f32 != 0 ||
        f.src_nb[2] % f32 != 0) {
        return false;
    }
    const int64_t rs = f.src_nb[1] / f32;
    const int64_t bs = b > 1 ? f.src_nb[2] / f32 : 0;
    const bool    src_packed = rs == w && (b == 1 || bs == w * s);
    if (src_packed || rs < w || (b > 1 && bs < rs * s)) {
        return false;  // packed: an existing form takes it; overlapping rows or batches: not a gather we can state
    }
    // ids [R, B] (I32), rows may be strided as in common.get_rows_small_f32
    const int64_t r = f.ids_ne[0];
    if (r < 1 || f.ids_ne[1] != b || f.ids_ne[2] != 1 || f.ids_ne[3] != 1 || f.ids_nb[0] != i32 ||
        f.ids_nb[1] % i32 != 0) {
        return false;
    }
    const int64_t id_stride = f.ids_nb[1] / i32;
    if (id_stride < r) {
        return false;
    }
    // output [W, R, B], packed
    if (f.out_ne[0] != w || f.out_ne[1] != r || f.out_ne[2] != b || f.out_ne[3] != 1 || f.out_nb[0] != f32 ||
        f.out_nb[1] != w * f32 || f.out_nb[2] != w * r * f32) {
        return false;
    }
    if (f.src_bytes <= 0 || f.src_bytes % f32 != 0) {
        return false;
    }
    const int64_t extent = f.src_bytes / f32;
    // the last element any id can address must sit inside the binding: (b-1)*bs + (s-1)*rs + w <= extent
    if ((b - 1) * bs + (s - 1) * rs + w > extent) {
        return false;
    }
    if (w >= 65536 || s >= 65536 || b >= 65536 || r >= 65536 || id_stride >= 1048576 || rs >= 16777216 ||
        bs >= 268435456 || extent >= 268435456) {
        return false;
    }
    p = { w, r, b, s, id_stride, rs, bs, extent };
    return true;
}

}  // namespace ggml::hrx
