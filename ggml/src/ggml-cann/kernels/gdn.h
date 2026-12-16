/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

// Gated delta net (GDN) operator, implemented by kernels/gdn_kernel.cpp.

#ifndef GGML_CANN_GDN_H
#define GGML_CANN_GDN_H

#include <stdint.h>

struct ggml_tensor;
struct ggml_backend_cann_context;

// GDN operator, implemented by kernels/gdn_kernel.cpp. Replay and snapshots follow ggml_gated_delta_net_ext.
void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst);

// GDN operator that writes the recurrent state into the cache at state_out instead of the snapshot tail of dst, so the caller's state copy is not needed. slot_stride is the distance in float elements between snapshot slots.
void ggml_cann_gated_delta_net_fused(ggml_backend_cann_context & ctx, ggml_tensor * dst,
        void * state_out, int64_t slot_stride);

#endif // GGML_CANN_GDN_H
