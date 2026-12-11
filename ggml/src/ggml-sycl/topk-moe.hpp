#ifndef GGML_SYCL_TOPK_MOE_HPP
#define GGML_SYCL_TOPK_MOE_HPP

#include "common.hpp"

// Detect a fusable op subgraph starting at cgraph node `i` and, if found, dispatch the fused
// kernel. Returns the number of *following* nodes consumed (0 = no fusion applies at i).
int ggml_sycl_fuse(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

int ggml_sycl_fuse_topk_moe(ggml_backend_sycl_context & ctx, ggml_cgraph * cgraph, int i);

// whether the out nodes of the fused subgraph [node_idx, node_idx + node_count) leave every source it reads intact
bool ggml_sycl_check_fusion_memory_ranges(const ggml_cgraph * cgraph, int node_idx, int node_count, const int * out_nodes,
                                          int out_count, bool is_topk_moe = false,
                                          const ggml_tensor * may_alias = nullptr);

#endif  // GGML_SYCL_TOPK_MOE_HPP
