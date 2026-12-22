#pragma once

#include "ggml-backend.h"

bool ggml_cuda_cpy_tensor_n(const ggml_tensor * const * srcs, ggml_tensor * const * dsts, size_t n_tensors);

bool ggml_cuda_get_tensor_n(int device,
        const ggml_tensor * const * tensors, void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);

bool ggml_cuda_set_tensor_n(int device,
        ggml_tensor * const * tensors, const void * const * data, const size_t * offsets,
        const size_t * sizes, size_t n_tensors);
