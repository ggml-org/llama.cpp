//
// MIT license
// Copyright (C) 2025 Intel Corporation
// SPDX-License-Identifier: MIT
//

//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//

#ifndef GGML_SYCL_FATTN_HPP
#define GGML_SYCL_FATTN_HPP

#include "common.hpp"

void ggml_sycl_flash_attn_ext(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

bool ggml_sycl_flash_attn_ext_supported(int device, const ggml_tensor * dst);

// Reports if flash attention runs this node with the oneMKL kernel, which waits on the host
bool ggml_sycl_flash_attn_ext_needs_sync(int device, const ggml_tensor * dst);

// Reports if flash attention runs this node with the oneDNN kernel
bool ggml_sycl_flash_attn_ext_uses_onednn(int device, const ggml_tensor * dst);

// Name of the kernel path flash attention takes for this node (TILE, VEC, DPAS, ONEDNN, MKL, NONE); host only, no device
// work. For the GGML_SYCL_HANG_SEC reporter.
const char * ggml_sycl_flash_attn_ext_path_name(int device, const ggml_tensor * dst);

// Scratch that flash attention needs beyond the output tensor
struct ggml_sycl_fattn_extra {
    uintptr_t K_buffer_ptr     = 0;   // F16 copy of the K cache
    uintptr_t V_buffer_ptr     = 0;   // F16 copy of the V cache
    uintptr_t Q_buffer_ptr     = 0;   // dense F16 copy of Q, oneDNN only
    uintptr_t scale_buffer_ptr = 0;   // the softmax scale as an F16 scalar, oneDNN only
    uintptr_t out_buffer_ptr   = 0;   // F16 SDPA output before conversion to F32, oneDNN only
    uintptr_t end              = 0;   // one past the last reserved byte; sizes the allocation
};

// ggml_sycl_fattn_get_extra() is the single source of truth for the layout: it both sizes
// the reservation and hands out the pointers, so the two cannot disagree.
// Each field is the address of one reserved block, or 0 if that block was not reserved,
// in which case the caller allocates from the scratch pool instead.
ggml_sycl_fattn_extra ggml_sycl_fattn_get_extra(const ggml_tensor * dst);

size_t ggml_sycl_flash_attn_ext_get_alloc_size(const ggml_tensor * dst);

void ggml_sycl_flash_attn_ext_mkl(ggml_backend_sycl_context & ctx, ggml_tensor * dst);

// GGML_SYCL_FA_CHECK=1 (debug, off by default): host-side checks before every FLASH_ATTN_EXT launch.
// What launch_fattn (TILE / VEC) knows and the dispatcher does not.
struct ggml_sycl_fa_check_launch {
    int  ncols1;
    int  ncols2;
    int  nbatch_fa;
    bool need_f16_K;
    bool need_f16_V;
    bool stream_k;
};
// the graph allocator's scratch size for this node, measured as the allocator sees it (data == NULL), at tensor init
void ggml_sycl_fa_check_note_alloc(const ggml_tensor * dst);
// lp == nullptr: a kernel that does not go through launch_fattn. grid_out (launch only): the predicted grid x, y, z
void ggml_sycl_fa_check(const ggml_tensor * dst, const ggml_sycl_fa_check_launch * lp, int64_t * grid_out);
// launch only: the grid launch_fattn computed against the predicted one
void ggml_sycl_fa_check_grid(const ggml_tensor * dst, const int64_t * predicted, int64_t x, int64_t y, int64_t z);

#endif // GGML_SYCL_FATTN_HPP
