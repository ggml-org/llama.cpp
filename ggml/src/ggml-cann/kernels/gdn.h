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

struct ggml_tensor;
struct ggml_backend_cann_context;

/**
 * @brief Computes the gated delta net (GDN) operator with an AscendC kernel.
 *
 * Replay of pending tokens and state snapshots follow ggml_gated_delta_net_ext.
 *
 * @param ctx Backend context providing the stream.
 * @param dst Output tensor; src deps are q, k, v, g, beta, state and the optional replay tensors (pend_k, pend_v, pend_gb, n_rep).
 */
void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst);

#endif // GGML_CANN_GDN_H
