#ifndef GGML_SYCL_MOE_REDUCE_HPP
#define GGML_SYCL_MOE_REDUCE_HPP

#include "common.hpp"

// MUL(experts, weights), one VIEW per expert and the ADD chain that sums them, as llm_graph builds the MoE output:
// runs them as one kernel and returns the number of nodes after node_idx it covered, 0 if it does not apply
int ggml_sycl_moe_reduce_fused(ggml_backend_sycl_context & ctx, const ggml_cgraph * cgraph, int node_idx);

#endif // GGML_SYCL_MOE_REDUCE_HPP
