#pragma once

#include "common.cuh"

#include <cstdint>

// T: type of q, k and v (float or nv_bfloat16)
template <typename T>
struct ggml_cuda_gdn_mma_args {
    const T *     q;
    const T *     k;
    const T *     v;
    const float * g;
    const float * beta;
    const float * state;
    float *       dst;
    float *       state_out;

    int64_t H;
    int64_t H_k;
    int64_t n_tokens;
    int64_t n_seqs;
    int64_t rq3;
    // strides in elements
    int64_t sq1;
    int64_t sq2;
    int64_t sq3;
    int64_t sv1;
    int64_t sv2;
    int64_t sv3;
    int64_t sb1;
    int64_t sb2;
    int64_t sb3;
    float   scale;
    bool    eligible;

    // ragged: I32 [4, n_seqs], per seq: pending tokens to replay, first token, token count, keep
    // n_tokens is then the total of all the seqs and n_seq_tokens_max the largest count of a seq
    const int32_t * seq_info;
    int64_t         n_seq_tokens_max;
};

// true when ggml_cuda_gdn_mma_launch would run the chunked kernel for these args
template <typename T>
bool ggml_cuda_gdn_mma_supported(int device, const ggml_cuda_gdn_mma_args<T> & args);
template <typename T>
bool ggml_cuda_gdn_mma_launch(int device, const ggml_cuda_gdn_mma_args<T> & args, cudaStream_t stream);
