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

#include "common.h"

#include "cann_utils.h"

int32_t ggml_cann_core_count(int device, int attr, int32_t fallback) {
    static thread_local int32_t cached_device = -1;
    static thread_local int      cached_attr   = -1;
    static thread_local int32_t cached_cores  = 1;

    if (cached_device != device || cached_attr != attr) {
        int64_t n = 0;
        cached_cores = fallback;
        if (aclrtGetDeviceInfo((uint32_t) device, (aclrtDevAttr) attr, &n) == ACL_SUCCESS && n > 0) {
            cached_cores = (int32_t) n;
        }
        cached_device = device;
        cached_attr   = attr;
    }
    return cached_cores;
}

uint32_t ggml_cann_stride(const ggml_tensor * t, int dim, size_t elem_size) {
    return (uint32_t) (t->nb[dim] / elem_size);
}
