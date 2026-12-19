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

// Gated delta net (GDN) operator, implemented by kernels/gdn/gdn.cpp.

#ifndef GGML_CANN_GDN_H
#define GGML_CANN_GDN_H

#include <stdint.h>

struct ggml_tensor;
struct ggml_backend_cann_context;

// GDN operator, implemented by kernels/gdn/gdn.cpp. Replay and snapshots follow ggml_gated_delta_net_ext.
void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst);

// Shape and layout checks of the GDN kernels for this SOC. The support query runs it so a shape that
// no kernel plan fits falls back instead of aborting at launch.
bool ggml_cann_gdn_supported(const ggml_tensor * op);

#endif // GGML_CANN_GDN_H
