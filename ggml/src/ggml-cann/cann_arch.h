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

// Architecture selection for the CANN custom kernels. The AscendC compiler defines __NPU_ARCH__ in the device pass (2201 on dav-2201/910B, 2002 on dav-m200/310P) but not in the host/stub pass; the CMake defines ASCEND_910B/ASCEND_310P for the host. Map both to one pair of names so the kernel and host code share a single check.

#ifndef GGML_CANN_ARCH_H
#define GGML_CANN_ARCH_H

#if defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2201)
#define CANN_ARCH_910B 1
#elif defined(__NPU_ARCH__) && (__NPU_ARCH__ == 2002)
#define CANN_ARCH_310P 1
#elif defined(ASCEND_910B)
#define CANN_ARCH_910B 1
#elif defined(ASCEND_310P)
#define CANN_ARCH_310P 1
#endif

#endif // GGML_CANN_ARCH_H
