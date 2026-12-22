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

#ifndef GGML_CANN_GDN_ARGS_H
#define GGML_CANN_GDN_ARGS_H

// Pass one value through the AscendC stub. Read its words together before initializing the pipeline.
template <typename T>
struct gdn_args {
    static_assert(sizeof(T) % sizeof(uint64_t) == 0);
    uint64_t words[sizeof(T) / sizeof(uint64_t)];
};

template <typename T>
inline gdn_args<T> gdn_pack(const T & params) {
    gdn_args<T> args;
    __builtin_memcpy(&args, &params, sizeof(args));
    return args;
}

template <typename T>
__aicore__ inline T gdn_unpack(const gdn_args<T> & args) {
    constexpr uint32_t count = sizeof(T) / sizeof(uint64_t);
    const volatile uint64_t * src = args.words;
    uint64_t words[count];
#pragma unroll
    for (uint32_t i = 0; i < count; ++i) {
        words[i] = src[i];
    }
    T params;
    __builtin_memcpy(&params, words, sizeof(params));
    return params;
}

#endif // GGML_CANN_GDN_ARGS_H
