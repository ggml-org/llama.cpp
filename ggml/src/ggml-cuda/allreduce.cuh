#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

#include <cstddef>

// Opaque pipeline context -- owns all pinned buffers, streams, and events.
struct ggml_cuda_ar_pipeline;

// Other AllReduce implementation (NCCL/RCCL) that the pipeline can use for some tensor sizes.
// Same contract as ggml_cuda_ar_allreduce.  If it returns false it must not have queued any work,
// the pipeline then reduces the tensors itself.
typedef bool (*ggml_cuda_ar_ext_fn)(void * ctx, ggml_tensor ** tensors);

// Allocate a pipeline for n_devices GPUs and autotune it.
// backends[] and devices[] hold the backends and their GPU device IDs in rank order.
// peer_access tells whether peer access between the GPUs is enabled (GGML_CUDA_P2P),
// which the P2P mailbox needs.
// ext_fn (may be nullptr) is measured by the autotuning as well and is called with ext_ctx
// for the tensor sizes where it is the fastest.
// Returns nullptr on allocation failure.
ggml_cuda_ar_pipeline * ggml_cuda_ar_pipeline_init(
    ggml_backend_t * backends, const int * devices, size_t n_devices, bool peer_access,
    ggml_cuda_ar_ext_fn ext_fn, void * ext_ctx);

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

