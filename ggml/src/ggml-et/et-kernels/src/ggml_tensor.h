// ET kernel entry-point parameter structs and tensor helpers.

#ifndef GGML_TENSOR_H
#define GGML_TENSOR_H

#include <stddef.h>
#include <stdint.h>

#include "ggml.h"

struct ggml_et_binary_params {
    struct ggml_tensor src0;
    struct ggml_tensor src1;
    struct ggml_tensor dst;
};

// bias.data == NULL -> unfused MUL_MAT; otherwise dst = mat_mul(...) + bias.
struct ggml_et_mm_q8_params {
    struct ggml_tensor src0;
    struct ggml_tensor src1;
    struct ggml_tensor dst;
    struct ggml_tensor bias;
};

struct ggml_et_mul_mat_id_params {
    struct ggml_tensor src0;  // [K, M, n_expert]
    struct ggml_tensor src1;  // [K, n_expert_used, batch]
    struct ggml_tensor src2;  // [n_expert_used, batch] (I32 expert indices)
    struct ggml_tensor dst;   // [M, n_expert_used, batch, 1]
};

// ne[i] == 1 axes are skipped: their stride is unobservable.
static inline int ggml_tensor_is_contiguous(const struct ggml_tensor * t, int type_size) {
    int64_t expected = type_size;
    for (int i = 0; i < GGML_MAX_DIMS; i++) {
        if (t->ne[i] > 1 && (int64_t) t->nb[i] != expected) {
            return 0;
        }
        expected *= t->ne[i];
    }
    return 1;
}

// byte span from t->data through the last element, valid for any stride order.
static inline uint64_t ggml_tensor_byte_span(const struct ggml_tensor * t) {
    if (t->ne[0] <= 0 || t->ne[1] <= 0 || t->ne[2] <= 0 || t->ne[3] <= 0) {
        return 0;
    }
    uint64_t span = (uint64_t) t->ne[0] * (uint64_t) t->nb[0];
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        span += (uint64_t) (t->ne[i] - 1) * (uint64_t) t->nb[i];
    }
    return span;
}

static inline int ggml_tensors_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const uint64_t a0 = (uint64_t) a->data; // beginning
    const uint64_t a1 = a0 + ggml_tensor_byte_span(a); // end
    const uint64_t b0 = (uint64_t) b->data;
    const uint64_t b1 = b0 + ggml_tensor_byte_span(b);
    return a0 < b1 && b0 < a1;
}

#endif  // GGML_TENSOR_H
