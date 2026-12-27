#include "moe-reduce.hpp"
#include "ggml-impl.h"

#include <algorithm>

static constexpr int moe_reduce_max_experts = 16;
static constexpr int moe_reduce_block_size  = 256;
// read at launch, so the device compiler cannot fold the xor below
static volatile uint32_t moe_reduce_zero = 0;

// dst[:, t] = sum over k in order of experts[:, k, t] * weights[k, t], four columns per work-item.
// Products and sums rounded in the order of the unfused MUL and ADD chain, so the result is bit-identical.
static void moe_reduce_f32_sycl(const float * experts, const float * weights, float * dst, int64_t n_embd,
                                int n_used, int64_t n_tokens, int64_t se1, int64_t se2, int64_t sw1, int64_t sw2,
                                int64_t sd1, uint32_t zero, queue_ptr stream) {
    const int64_t n4         = n_embd / 4;
    const int64_t block_size = std::min<int64_t>(moe_reduce_block_size, GGML_PAD(n4, WARP_SIZE));
    const int64_t num_blocks = (n4 + block_size - 1) / block_size;

    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>(n_tokens, num_blocks * block_size), sycl::range<2>(1, block_size)),
        [=](sycl::nd_item<2> item) {
            const int64_t i4 = item.get_global_id(1);
            if (i4 >= n4) {
                return;
            }
            const int64_t it = item.get_global_id(0);

            const float * e = experts + it*se2 + 4*i4;
            const float * w = weights + it*sw2;

            sycl::float4 acc = *reinterpret_cast<const sycl::float4 *>(e) * w[0];
            for (int k = 1; k < n_used; ++k) {
                const sycl::float4 p = *reinterpret_cast<const sycl::float4 *>(e + k*se1) * w[k*sw1];
                // xor with a run-time zero: the product is rounded on its own, as the unfused MUL stores it,
                // instead of being merged into a multiply-add
                acc += (p.template as<sycl::uint4>() ^ zero).template as<sycl::float4>();
            }
            *reinterpret_cast<sycl::float4 *>(dst + it*sd1 + 4*i4) = acc;
        });
}

static bool moe_reduce_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

int ggml_sycl_moe_reduce_fused(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int node_idx) {
    if (!g_ggml_sycl_enable_fusion) {
        return 0;
    }

    const ggml_tensor * mul = cgraph->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return 0;
    }
    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const int64_t       n_embd  = experts->ne[0];
    const int64_t       n_used  = experts->ne[1];
    const int64_t       n_tok   = experts->ne[2];
    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || n_used < 2 ||
        n_used > moe_reduce_max_experts || experts->ne[3] != 1 || weights->ne[0] != 1 || weights->ne[1] != n_used ||
        weights->ne[2] != n_tok || weights->ne[3] != 1 || n_embd % 4 != 0 || !ggml_are_same_shape(mul, experts)) {
        return 0;
    }

    // one VIEW per expert and n_used - 1 ADDs summing them in expert order; the views either all come first
    // or each one just before the ADD that takes it
    int                 idxs[2 * moe_reduce_max_experts];
    enum ggml_op        ops[2 * moe_reduce_max_experts];
    const ggml_tensor * views[moe_reduce_max_experts] = {};
    const int           count  = (int) (2 * n_used);
    int                 n_view = 0;
    int                 n_add  = 0;
    const ggml_tensor * sum    = nullptr;
    idxs[0] = node_idx;
    ops[0]  = GGML_OP_MUL;
    for (int i = 1; i < count; ++i) {
        const int j = node_idx + i;
        if (j >= cgraph->n_nodes) {
            return 0;
        }
        const ggml_tensor * node = cgraph->nodes[j];
        idxs[i] = j;
        ops[i]  = node->op;
        if (node->op == GGML_OP_VIEW) {
            if (n_view >= n_used || node->view_src != mul || node->src[0] != mul ||
                node->view_offs != (size_t) n_view * mul->nb[1] || node->ne[0] != n_embd || node->ne[1] != n_tok ||
                node->ne[2] != 1 || node->ne[3] != 1 || node->nb[1] != mul->nb[2]) {
                return 0;
            }
            views[n_view++] = node;
        } else if (node->op == GGML_OP_ADD) {
            // ADD k sums the running total and view k + 1
            const ggml_tensor * lhs = n_add == 0 ? views[0] : sum;
            const ggml_tensor * rhs = views[n_add + 1];
            if (n_view < n_add + 2 || node->src[0] != lhs || node->src[1] != rhs || node->type != GGML_TYPE_F32) {
                return 0;
            }
            sum = node;
            n_add++;
        } else {
            return 0;
        }
    }
    if (n_view != n_used || n_add != n_used - 1 || ops[count - 1] != GGML_OP_ADD) {
        return 0;
    }
    const int outputs[1] = { idxs[count - 1] };
    if (!ggml_can_fuse_subgraph_ext(cgraph, idxs, count, ops, outputs, 1)) {
        return 0;
    }

    const ggml_tensor * dst = sum;
    if (dst->ne[0] != n_embd || dst->ne[1] != n_tok || dst->ne[2] != 1 || dst->ne[3] != 1 || !ggml_is_contiguous(dst) ||
        experts->nb[0] != sizeof(float) || weights->nb[1] != sizeof(float) || dst->nb[0] != sizeof(float)) {
        return 0;
    }
    const int64_t se1 = experts->nb[1] / sizeof(float);
    const int64_t se2 = experts->nb[2] / sizeof(float);
    const int64_t sw1 = weights->nb[1] / sizeof(float);
    const int64_t sw2 = weights->nb[2] / sizeof(float);
    const int64_t sd1 = dst->nb[1] / sizeof(float);
    if ((uintptr_t) experts->data % 16 != 0 || (uintptr_t) dst->data % 16 != 0 || se1 % 4 != 0 || se2 % 4 != 0 ||
        sd1 % 4 != 0) {
        return 0;
    }

    queue_ptr stream = ctx.stream();

    // the sum is often allocated over the experts, which are dead after the MUL in the unfused graph: then the
    // kernel would overwrite rows that other work-groups still read, so it goes to a scratch buffer first
    const bool direct = !moe_reduce_overlap(dst, experts) && !moe_reduce_overlap(dst, weights);
    ggml_sycl_pool_alloc<float> scratch(ctx.pool());
    float * out = direct ? (float *) dst->data : scratch.alloc(n_embd * n_tok);
    moe_reduce_f32_sycl((const float *) experts->data, (const float *) weights->data, out, n_embd, (int) n_used, n_tok,
                        se1, se2, sw1, sw2, direct ? sd1 : n_embd, moe_reduce_zero, stream);
    if (!direct) {
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(dst->data, out, ggml_nbytes(dst))));
    }

    return count - 1;
}
