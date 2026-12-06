#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Allocate a pipeline for n_devices GPUs.
// devices[] holds the GPU device IDs in rank order.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    const int * devices, size_t n_devices);

// Release all resources owned by the pipeline.
void ggml_cuda_ar_pipeline_free(ggml_cuda_ar_pipeline * pipeline);

// Execute an in-place AllReduce (sum) across tensors[0..n_devices-1].
// tensors[i] must live on the device managed by backends[i] and be
// contiguous F32, F16, or BF16.
// Preconditions are checked by the CUDA comm dispatcher before calling this.
// Returns true once the reduction work has been enqueued successfully.
bool ggml_cuda_ar_allreduce(
    ggml_cuda_ar_pipeline * pipeline,
    ggml_backend_t        * backends,
    ggml_tensor           ** tensors);

// One-shot AllReduce (sum) of small F32 tensors over CUDA peer-to-peer access, for tensor parallelism within one process.
// Each GPU writes its tensor into a receive buffer on every other GPU, then adds the values of all GPUs in rank order, so every GPU gets the same result.

struct ggml_cuda_ar_oneshot;

// Returns nullptr unless there are 2 to 8 GPUs, every pair of them is connected by NVLink with peer access, and the receive buffers can be allocated.
ggml_cuda_ar_oneshot * ggml_cuda_ar_oneshot_init(const int * devices, size_t n_devices);

void ggml_cuda_ar_oneshot_free(ggml_cuda_ar_oneshot * ar);

// In-place sum of tensors[i], which is on the device of backends[i], enqueued on the stream of backends[i].
// Returns false and does nothing if the tensors are not F32 or are too large.
bool ggml_cuda_ar_oneshot_allreduce(ggml_cuda_ar_oneshot * ar, ggml_backend_t * backends, ggml_tensor ** tensors);
