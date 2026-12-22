#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_gated_delta_net(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // gated_delta_net: one kernel per (S_V, KDA, tgpp, replay).
    {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gated_delta_net.cl.h"
        };
    #else
        const std::string kernel_src = read_file("gated_delta_net.cl");
    #endif

        const int gdn_sizes[4] = { 16, 32, 64, 128 };
        const int sg_size = backend_ctx->gpu_family == GPU_FAMILY::ADRENO ? 64 : backend_ctx->gpu_family == GPU_FAMILY::INTEL ? 32 : -1;
        if (sg_size < 0) {
            GGML_LOG_ERROR("Unsupported GPU Family: only Adreno and Intel are supported.\n");
            exit(1);
        }

        for (int si = 0; si < 4; si++) {
            const int S_V = gdn_sizes[si];

            // MUST match the dispatcher heuristic in ggml_cl_gated_delta_net_recurrent exactly.
            int lanes_per_column;
            if (S_V >= 128) {
                lanes_per_column = 8;
            } else {
                lanes_per_column = std::min(S_V, sg_size);
            }

            // Round LANES_PER_COLUMN down until it is:
            //  * power-of-two
            //  * divides both S_V and sg_size
            while (lanes_per_column > 1 &&
                    (((lanes_per_column & (lanes_per_column - 1)) != 0) ||
                    (S_V % lanes_per_column) != 0 ||
                    (sg_size % lanes_per_column) != 0)) {
                lanes_per_column >>= 1;
            }

            GGML_ASSERT(lanes_per_column >= 1);
            GGML_ASSERT(((lanes_per_column & (lanes_per_column - 1)) == 0));
            GGML_ASSERT((S_V % lanes_per_column) == 0);
            GGML_ASSERT((sg_size % lanes_per_column) == 0);

            const bool is_partial_reduce = (lanes_per_column != 1) && (lanes_per_column < sg_size);
            int use_qcom_shuffle = 0;
            if (is_partial_reduce) {
                // the E031.38 compiler gets this partial shuffle reduction wrong
                if (backend_ctx->has_qcom_subgroup_shuffle && !ggml_cl_e031_38_workarounds) {
                    use_qcom_shuffle = 1;
                }
            }
            for (int kda = 0; kda < 2; kda++) {
                for (int tgpp = 0; tgpp < 2; tgpp++) {
                    const int cpl = (tgpp == 0) ? 1 : 4;
                    const int spw  = (tgpp == 0) ? 1 : 1;

                    std::string opts = compile_opts;
                    opts += " -DS_V=" + std::to_string(S_V);
                    opts += " -DKDA=" + std::to_string(kda);
                    opts += " -DSUBGROUP_SIZE=" + std::to_string(sg_size);
                    opts += " -DLANES_PER_COLUMN=" + std::to_string(lanes_per_column);
                    opts += " -DCOLS_PER_LANE_GROUP=" + std::to_string(cpl);
                    opts += " -DUSE_QCOM_SUBGROUP_SHUFFLE=" + std::to_string(use_qcom_shuffle);

                    // Since spw=1 is found to be optimal, SUBGROUPS_PER_WG > 1 code in
                    // the kernel is removed. If you want to experiment with spw > 1,
                    // Please remember to implement code to handle it.
                    opts += " -DSUBGROUPS_PER_WG=" + std::to_string(spw);

                    for (int replay = 0; replay < 2; replay++) {
                        const std::string opts_rep = opts + " -DREPLAY=" + std::to_string(replay);
                        backend_ctx->gated_delta_net_opts[si][kda][tgpp][replay] = opts_rep;
                        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts_rep);

                        CL_CHECK((backend_ctx->gated_delta_net.kernel_gated_delta_net_f32[si][kda][tgpp][replay] =
                                    clCreateKernel(prog, "kernel_gated_delta_net", &err), err));
                        CL_CHECK(clReleaseProgram(prog));
                    }
                }
            }
        }
        GGML_LOG_CONT(".");
    }

    // gated_delta_net chunkwise prefill (S_V=128, scalar gate). Adreno only: the
    // kernels are written for the 64-wide wave (lane = token of a 64-token chunk).
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gated_delta_net_chunk.cl.h"
        };
    #else
        const std::string kernel_src = read_file("gated_delta_net_chunk.cl");
    #endif
        // Default on for X2E and A8X except the Adreno 850 (E17), where the recurrent kernel is better;
        // other gens opt in. GGML_OPENCL_GDN_CHUNK: 0 forces it off, any other integer forces it on.
        const bool x2_class = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                              backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
        bool gdn_chunk = x2_class && backend_ctx->adreno_cl_compiler_version.type != ADRENO_CL_COMPILER_TYPE::E17;
        if (const char * e = getenv("GGML_OPENCL_GDN_CHUNK")) {
            if (e[0] != '\0') {
                gdn_chunk = atoi(e) != 0;
            }
        }
        backend_ctx->gdn_chunk = gdn_chunk;
        std::string opts = compile_opts;
        opts += " -DS_V=128 -DNCOL=" + std::to_string(backend_ctx->gdn_chunk_ncol);
        // Not fatal: a compiler that rejects these kernels only loses the chunked path.
        // Two kernels in one program: not built where each program must hold one kernel.
        cl_program prog = backend_ctx->split_kernel_programs ? nullptr :
                          build_program_from_source(backend_ctx, kernel_src.c_str(), opts, /*fatal=*/false, "gated_delta_net_chunk");
        if (prog != nullptr) {
            CL_CHECK((backend_ctx->gated_delta_net.kernel_gdn_chunk_prep = clCreateKernel(prog, "kernel_gdn_chunk_prep", &err), err));
            CL_CHECK((backend_ctx->gated_delta_net.kernel_gdn_chunk_scan = clCreateKernel(prog, "kernel_gdn_chunk_scan", &err), err));
            CL_CHECK(clReleaseProgram(prog));
        } else if (!backend_ctx->split_kernel_programs) {
            GGML_LOG_WARN("ggml_opencl: gated_delta_net_chunk did not build; the chunked prefill path is off\n");
        }
        GGML_LOG_CONT(".");
    }
}

// The GDN_FUSED_IO=1 build of a gated_delta_net kernel, compiled the first time a fusion needs it.
static cl_kernel ggml_cl_gated_delta_net_fused_kernel(ggml_backend_opencl_context * backend_ctx, int si, int kda, int tgpp, int replay) {
    cl_kernel & kernel = backend_ctx->gated_delta_net.kernel_gated_delta_net_f32_fused[si][kda][tgpp][replay];
    if (kernel == nullptr) {
    #ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gated_delta_net.cl.h"
        };
    #else
        const std::string kernel_src = read_file("gated_delta_net.cl");
    #endif
        cl_int err;
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
                                                    backend_ctx->gated_delta_net_opts[si][kda][tgpp][replay] + " -DGDN_FUSED_IO=1");
        CL_CHECK((kernel = clCreateKernel(prog, "kernel_gated_delta_net", &err), err));
        CL_CHECK(clReleaseProgram(prog));
    }
    return kernel;
}

// Tokens the chunked prefill takes (whole 64-token chunks before the reserved tail), 0 when
// the op runs on the recurrent kernel alone. At least two chunks: a single chunk does not
// amortise the prep. The fusions below are wired into the recurrent kernel only, so they
// decline any op this returns non-zero for.
static int64_t ggml_cl_gdn_chunk_tokens(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * dst) {
    const ggml_tensor * src_v = dst->src[2];
    const int64_t S_v      = src_v->ne[0];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t K        = ggml_get_op_params_i32(dst, 0);
    const bool    kda      = dst->src[3]->ne[0] == S_v;
    const int64_t CH       = 64;
    // Not with replay inputs (src[6..9]): the pending tokens must update the state before the
    // first chunk, and only the recurrent kernel replays them.
    if (!backend_ctx->gdn_chunk || backend_ctx->gated_delta_net.kernel_gdn_chunk_scan == nullptr || S_v != 128 || kda ||
        dst->src[6] != nullptr) {
        return 0;
    }
    const int64_t reserve = K > 1 ? K : 0;
    return n_tokens - reserve >= 2 * CH ? ((n_tokens - reserve) / CH) * CH : 0;
}

// gated_delta_net -> cpy(snapshot tail -> recurrent cache): the kernel writes its K state
// snapshots straight into the cache (slot s -> rollback group s, slot 0 newest) and the cpy
// is skipped. Mirrors ggml_cuda_try_gdn_cache_fusion. Returns the number of nodes to skip
// after the gdn (0 = no fusion).
int ggml_opencl_try_gdn_cache_fusion(ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, int node_idx,
                                     ggml_opencl_gdn_fused & fused) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    // the kernel leaves the snapshot tail unwritten, so the gdn output must not be a graph output
    if (gdn->op != GGML_OP_GATED_DELTA_NET || gdn->type != GGML_TYPE_F32 ||
        (gdn->flags & GGML_TENSOR_FLAG_OUTPUT) || ggml_cl_gdn_chunk_tokens(backend_ctx, gdn) > 0) {
        return 0;
    }

    const ggml_tensor * src_v     = gdn->src[2];
    const int64_t       S_v       = src_v->ne[0];
    const int64_t       H         = src_v->ne[1];
    const int64_t       n_tokens  = src_v->ne[2];
    const int64_t       n_seqs    = src_v->ne[3];
    const int64_t       D         = S_v * S_v * H;
    const int64_t       K         = ggml_get_op_params_i32(gdn, 0);
    const int64_t       n_written = std::min<int64_t>(n_tokens, K);

    // the snapshot tail starts right after the attention scores
    const size_t tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    // the snapshot cpy is the first real node after the gdn (skip views/no-ops)
    const ggml_tensor * cpy  = nullptr;
    int                 skip = 0;
    for (int j = node_idx + 1; j < cgraph->n_nodes && cpy == nullptr; ++j) {
        const ggml_tensor * n = cgraph->nodes[j];
        if (ggml_is_empty(n) || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_TRANSPOSE ||
            n->op == GGML_OP_VIEW || n->op == GGML_OP_PERMUTE || n->op == GGML_OP_NONE) {
            continue;
        }
        if (n->op != GGML_OP_CPY || (n->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            return 0;
        }
        cpy  = n;
        skip = j - node_idx;
    }
    if (cpy == nullptr) {
        return 0;
    }

    const ggml_tensor * src = cpy->src[0]; // view of the gdn snapshot tail
    const ggml_tensor * dst = cpy->src[1]; // cache view the kernel writes to

    if (src->op != GGML_OP_VIEW || src->view_src != gdn || src->view_offs != tail_off ||
        !ggml_is_contiguous(src)) {
        return 0;
    }

    // dst is the [D, n_seqs, n_written] cache view with the per-seq stride the kernel assumes
    if (dst->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 || dst->extra == nullptr ||
        dst->ne[0] != D || dst->ne[1] != n_seqs || dst->ne[2] != n_written || dst->ne[3] != 1 ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) || dst->nb[1] != (size_t) ggml_row_size(GGML_TYPE_F32, D)) {
        return 0;
    }

    const cl_ulong slot_stride = K > 1 ? (cl_ulong) (dst->nb[2] / sizeof(float)) : 0;
    // the kernel forms slot*stride + D*n_seqs as a uint
    if (slot_stride * (cl_ulong) K + (cl_ulong) D * n_seqs > (cl_ulong) UINT32_MAX) {
        return 0;
    }

    fused.snap_view   = dst;
    fused.slot_stride = slot_stride;
    return skip;
}

// gated_delta_net whose input state is reshape([view](get_rows(cache, ids))), as build_rs
// produces it: the kernel can read cache row ids[0] in place. Single sequence only, where each
// lane reads exactly what it later writes; with several sequences the recurrent memory swaps
// cells through ids, and only the unfused gather-before-write order is safe.
// Returns the get_rows node index with fused.state_* filled in, or -1; the caller checks the
// other consumers and writers (ggml_opencl_mark_gdn_state_fusions).
int ggml_opencl_try_gdn_state_fusion(ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph, int node_idx,
                                     ggml_opencl_gdn_fused & fused) {
    const ggml_tensor * gdn = cgraph->nodes[node_idx];
    if (gdn->op != GGML_OP_GATED_DELTA_NET || ggml_cl_gdn_chunk_tokens(backend_ctx, gdn) > 0) {
        return -1;
    }
    const ggml_tensor * src_v  = gdn->src[2];
    const ggml_tensor * st     = gdn->src[5];
    const int64_t       D      = src_v->ne[0] * src_v->ne[0] * src_v->ne[1];
    const int64_t       n_seqs = src_v->ne[3];
    if (n_seqs != 1) {
        return -1;
    }

    // st is a reshape of the get_rows result at offset 0, possibly through one view of it
    if (st == nullptr || st->op != GGML_OP_RESHAPE || st->view_src == nullptr || st->view_offs != 0 ||
        (st->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    const ggml_tensor * gr  = st->view_src;
    const ggml_tensor * mid = st->src[0];
    if (mid != gr && (mid == nullptr || mid->op != GGML_OP_VIEW || mid->src[0] != gr || mid->view_offs != 0 ||
                      (mid->flags & GGML_TENSOR_FLAG_OUTPUT))) {
        return -1;
    }
    if (gr->op != GGML_OP_GET_ROWS || gr->type != GGML_TYPE_F32 || (gr->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        gr->ne[0] != D || gr->ne[1] != n_seqs || gr->ne[2] != 1 || gr->ne[3] != 1) {
        return -1;
    }
    const ggml_tensor * rows = gr->src[0];
    const ggml_tensor * ids  = gr->src[1];
    if (rows == nullptr || ids == nullptr || rows->extra == nullptr || ids->extra == nullptr ||
        rows->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 ||
        rows->ne[0] != D || rows->ne[2] != 1 || rows->ne[3] != 1 ||
        rows->nb[0] != sizeof(float) || rows->nb[1] % sizeof(float) != 0 ||
        ids->ne[0] != n_seqs || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        ids->nb[0] != sizeof(int32_t)) {
        return -1;
    }
    // the get_rows node precedes the gdn by a handful of nodes
    int gr_idx = -1;
    for (int j = node_idx - 1; j >= 0 && j >= node_idx - 64; --j) {
        if (cgraph->nodes[j] == gr) {
            gr_idx = j;
            break;
        }
    }
    if (gr_idx < 0) {
        return -1;
    }
    fused.state_rows       = rows;
    fused.state_ids        = ids;
    fused.state_row_stride = (cl_ulong) (rows->nb[1] / sizeof(float));
    return gr_idx;
}

// Mark the get_rows nodes that ggml_opencl_try_gdn_state_fusion folds into a gdn, provided
// (a) the gathered state has no other consumer (the gdn, the reshape and the view between
// them are the only allowed users; zero-element nodes such as build_rs's empty view of the
// extra states and its cpy read and write nothing), (b) nothing writes the cache between the
// get_rows and the gdn, and (c) the ids stay allocated until the gdn reads them.
void ggml_opencl_mark_gdn_state_fusions(ggml_backend_opencl_context * backend_ctx, const ggml_cgraph * cgraph,
                                        std::vector<char> & skip_node) {
    struct cand { int gr_idx; int gdn_idx; const ggml_tensor * gdn; const ggml_tensor * st; const ggml_tensor * ids; bool ok; };
    std::vector<cand> cands;
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_GATED_DELTA_NET) {
            continue;
        }
        ggml_opencl_gdn_fused fused;
        const int gr_idx = ggml_opencl_try_gdn_state_fusion(backend_ctx, cgraph, i, fused);
        if (gr_idx < 0) {
            continue;
        }
        // (b): a non-empty node between the two that is a view into the cache
        // (cpy, set_rows and in-place ops all are) writes it
        const ggml_tensor * rows       = fused.state_rows;
        const ggml_tensor * cache_base = rows->view_src ? rows->view_src : rows;
        bool cache_written = false;
        for (int j = gr_idx + 1; j < i && !cache_written; ++j) {
            const ggml_tensor * n = cgraph->nodes[j];
            if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_PERMUTE ||
                n->op == GGML_OP_TRANSPOSE || n->op == GGML_OP_NONE || ggml_is_empty(n)) {
                continue;
            }
            cache_written = n->view_src == cache_base;
        }
        if (!cache_written) {
            cands.push_back({ gr_idx, i, node, node->src[5], fused.state_ids, true });
        }
    }
    if (cands.empty()) {
        return;
    }
    // (c): the allocator frees a tensor after its last consumer in the graph, and with the
    // get_rows skipped that consumer can be the get_rows itself; the ids slot may then be
    // reused before the gdn reads it. Keep the fusion only when a later node reads the ids too.
    std::unordered_map<const ggml_tensor *, int> ids_last_use;
    for (const cand & cd : cands) {
        ids_last_use[cd.ids] = -1;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        for (int k = 0; k < GGML_MAX_SRC && node->src[k] != nullptr; ++k) {
            const ggml_tensor * s = node->src[k];
            auto it = ids_last_use.find(s->view_src ? s->view_src : s);
            if (it != ids_last_use.end()) {
                it->second = i;
            }
        }
    }
    for (cand & cd : cands) {
        if (ids_last_use[cd.ids] <= cd.gdn_idx) {
            cd.ok = false;
        }
    }
    // (a): the get_rows result, the view between it and the reshape, and the reshape -> cand
    std::unordered_map<const ggml_tensor *, size_t> owner;
    for (size_t c = 0; c < cands.size(); ++c) {
        owner[cgraph->nodes[cands[c].gr_idx]] = c;
        owner[cands[c].st] = c;
        owner[cands[c].st->src[0]] = c;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (ggml_is_empty(node)) {
            continue;
        }
        if (node->view_src != nullptr) {
            auto it = owner.find(node->view_src);
            if (it != owner.end() && node != cands[it->second].st && node != cands[it->second].st->src[0]) {
                cands[it->second].ok = false;
            }
        }
        for (int k = 0; k < GGML_MAX_SRC && node->src[k] != nullptr; ++k) {
            auto it = owner.find(node->src[k]);
            if (it == owner.end()) {
                continue;
            }
            const cand & cd = cands[it->second];
            if (!(node == cd.gdn && k == 5) && !(node == cd.st) && !(node == cd.st->src[0])) {
                cands[it->second].ok = false;
            }
        }
    }
    for (const cand & cd : cands) {
        if (cd.ok) {
            skip_node[cd.gr_idx] = 1;
        }
    }
}

// The recurrent kernel over tokens t0..n_tokens-1. tail_state (when set) replaces the
// op's input state: the chunked path leaves the state after its whole chunks there.
// fused (when set) is a fusion the graph loop matched, only ever for an op that does not
// take the chunked path.
void ggml_cl_gated_delta_net_recurrent(ggml_backend_t backend, ggml_tensor * dst, const ggml_opencl_gdn_fused * fused,
                                       cl_uint t0, cl_mem tail_state, cl_ulong off_tail_state) {
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    GGML_ASSERT(src_q && src_q->extra);
    GGML_ASSERT(src_k && src_k->extra);
    GGML_ASSERT(src_v && src_v->extra);
    GGML_ASSERT(src_g && src_g->extra);
    GGML_ASSERT(src_beta && src_beta->extra);
    GGML_ASSERT(src_state && src_state->extra);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const cl_uint S_v      = (cl_uint) src_v->ne[0];
    const cl_uint H_v      = (cl_uint) src_v->ne[1];
    const cl_uint n_tokens = (cl_uint) src_v->ne[2];
    const cl_uint n_seqs   = (cl_uint) src_v->ne[3];
    const cl_uint K        = (cl_uint) ggml_get_op_params_i32(dst, 0);
    const bool replay      = dst->src[6] != nullptr;
    const cl_uint n_pend   = replay ? (cl_uint) ggml_get_op_params_i32(dst, 1) : 0;
    const cl_uint keep     = replay ? (cl_uint) ggml_get_op_params_i32(dst, 2) : 0;

    int si;
    switch (S_v) {
        case 16:  si = 0; break;
        case 32:  si = 1; break;
        case 64:  si = 2; break;
        case 128: si = 3; break;
        default:
            GGML_ASSERT(false && "ggml_cl_gated_delta_net: unsupported S_v");
    }

    const int kda = (src_g->ne[0] == (int64_t) S_v) ? 1 : 0;

    // TODO: Optimize when S_v!=128. Not necessary for now as Qwen3.5/6 are all S_v=128
    // token generation mode (tgpp=0):
    // process 1 token at a time, so columns per lane (cpl) == 1
    // prompt processing mode (tgpp=1):
    // cpl=4 to process 4 tokens for single-token. 4 is chosen for Adreno 750 as per
    // work-item/thread has at most 128 registers.
    // All Qwen3.5/6 models are S_v == 128, so LANES_PER_COLUMN == 8
    // such that ROWS_PER_LANE = 128/8 = 16
    // Variables in the kernel:
    // k_reg, q_reg, g_exp are all 16 floats
    // s_shard has cpl*ROWS_PER_LANE = 4*16 = 64 floats
    // Total 112 registers used.
    // subgroups_per_workgroup (spw) can be set to 1,2,4,8,16 for tg and 1,2,4 for pp
    // for S_v=128.
    // Empirically found that when spw=1, we get the best performance for both tg and pp
    const int tgpp = (n_tokens == 1) ? 0 : 1;
    const int cpl  = (tgpp == 0) ? 1 : 4;
    // spw needs adjustment when S_v != 128
    const int spw  = (tgpp == 0) ? 1 : 1;

    cl_kernel kernel = fused ? ggml_cl_gated_delta_net_fused_kernel(backend_ctx, si, kda, tgpp, replay)
                             : backend_ctx->gated_delta_net.kernel_gated_delta_net_f32[si][kda][tgpp][replay];
    GGML_ASSERT(kernel != nullptr);

    const cl_uint s_off = S_v * H_v * n_tokens * n_seqs;

    const cl_uint sq1 = (cl_uint)(src_q->nb[1]    / sizeof(float));
    const cl_uint sq2 = (cl_uint)(src_q->nb[2]    / sizeof(float));
    const cl_uint sq3 = (cl_uint)(src_q->nb[3]    / sizeof(float));
    const cl_uint sk1 = (cl_uint)(src_k->nb[1]    / sizeof(float));
    const cl_uint sk2 = (cl_uint)(src_k->nb[2]    / sizeof(float));
    const cl_uint sk3 = (cl_uint)(src_k->nb[3]    / sizeof(float));
    const cl_uint sv1 = (cl_uint)(src_v->nb[1]    / sizeof(float));
    const cl_uint sv2 = (cl_uint)(src_v->nb[2]    / sizeof(float));
    const cl_uint sv3 = (cl_uint)(src_v->nb[3]    / sizeof(float));
    const cl_uint sb1 = (cl_uint)(src_beta->nb[1] / sizeof(float));
    const cl_uint sb2 = (cl_uint)(src_beta->nb[2] / sizeof(float));
    const cl_uint sb3 = (cl_uint)(src_beta->nb[3] / sizeof(float));

    const cl_uint H_k = (cl_uint) src_q->ne[1];
    const cl_uint rq3 = (cl_uint)(src_v->ne[3] / src_q->ne[3]);

    const float scale = 1.0f / sqrtf((float) S_v);

    ggml_tensor_extra_cl * extra_q     = (ggml_tensor_extra_cl *) src_q->extra;
    ggml_tensor_extra_cl * extra_k     = (ggml_tensor_extra_cl *) src_k->extra;
    ggml_tensor_extra_cl * extra_v     = (ggml_tensor_extra_cl *) src_v->extra;
    ggml_tensor_extra_cl * extra_g     = (ggml_tensor_extra_cl *) src_g->extra;
    ggml_tensor_extra_cl * extra_beta  = (ggml_tensor_extra_cl *) src_beta->extra;
    ggml_tensor_extra_cl * extra_state = (ggml_tensor_extra_cl *) src_state->extra;
    ggml_tensor_extra_cl * extra_dst   = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong off_q     = extra_q->offset     + src_q->view_offs;
    const cl_ulong off_k     = extra_k->offset     + src_k->view_offs;
    const cl_ulong off_v     = extra_v->offset     + src_v->view_offs;
    const cl_ulong off_g     = extra_g->offset     + src_g->view_offs;
    const cl_ulong off_beta  = extra_beta->offset  + src_beta->view_offs;
    const cl_ulong off_state = extra_state->offset + src_state->view_offs;
    const cl_ulong off_dst   = extra_dst->offset   + dst->view_offs;

    int idx = 0;
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_q->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_q));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_k->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_k));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_v->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_v));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_g->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_g));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_beta->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_beta));
    // input state: src_state, the chunked path's tail state, or the cache rows when the get_rows was fused
    cl_mem   state_mem    = tail_state != nullptr ? tail_state : extra_state->data_device;
    cl_ulong off_state_in = tail_state != nullptr ? off_tail_state : off_state;
    if (fused != nullptr && fused->state_ids != nullptr) {
        ggml_tensor_extra_cl * extra_rows = (ggml_tensor_extra_cl *) fused->state_rows->extra;
        GGML_ASSERT(extra_rows && tail_state == nullptr);
        state_mem    = extra_rows->data_device;
        off_state_in = extra_rows->offset + fused->state_rows->view_offs;
    }
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &state_mem));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_state_in));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_dst->data_device));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_dst));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_v));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_tokens));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_seqs));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &s_off));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb1));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb2));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_k));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &rq3));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(float),    &scale));

    if (replay) {
        const ggml_tensor * src_pk  = dst->src[6];
        const ggml_tensor * src_pv  = dst->src[7];
        const ggml_tensor * src_pgb = dst->src[8];
        const ggml_tensor * src_rep = dst->src[9];

        GGML_ASSERT(src_pk  && src_pk->extra);
        GGML_ASSERT(src_pv  && src_pv->extra);
        GGML_ASSERT(src_pgb && src_pgb->extra);
        GGML_ASSERT(src_rep && src_rep->extra);

        const ggml_tensor_extra_cl * extra_pk  = (const ggml_tensor_extra_cl *) src_pk->extra;
        const ggml_tensor_extra_cl * extra_pv  = (const ggml_tensor_extra_cl *) src_pv->extra;
        const ggml_tensor_extra_cl * extra_pgb = (const ggml_tensor_extra_cl *) src_pgb->extra;
        const ggml_tensor_extra_cl * extra_rep = (const ggml_tensor_extra_cl *) src_rep->extra;

        const cl_ulong off_pk  = extra_pk->offset  + src_pk->view_offs;
        const cl_ulong off_pv  = extra_pv->offset  + src_pv->view_offs;
        const cl_ulong off_pgb = extra_pgb->offset + src_pgb->view_offs;
        const cl_ulong off_rep = extra_rep->offset + src_rep->view_offs;

        const cl_ulong spk1 = src_pk->nb[1]  / sizeof(float);
        const cl_ulong spk2 = src_pk->nb[2]  / sizeof(float);
        const cl_ulong spk3 = src_pk->nb[3]  / sizeof(float);
        const cl_ulong spv1 = src_pv->nb[1]  / sizeof(float);
        const cl_ulong spv2 = src_pv->nb[2]  / sizeof(float);
        const cl_ulong spv3 = src_pv->nb[3]  / sizeof(float);
        const cl_ulong spg1 = src_pgb->nb[1] / sizeof(float);
        const cl_ulong spg2 = src_pgb->nb[2] / sizeof(float);
        const cl_ulong spg3 = src_pgb->nb[3] / sizeof(float);

        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_pend));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &keep));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_pk->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_pk));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spk1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spk2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spk3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_pv->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_pv));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spv1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spv2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spv3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_pgb->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_pgb));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spg1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spg2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &spg3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_rep->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_rep));
    }
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint), &K));
    CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint), &t0));

    if (fused) {
        // snapshots: the cache view the skipped cpy would have filled, or the dst tail
        cl_mem   snap_mem         = extra_dst->data_device;
        cl_ulong off_snap         = off_dst + (cl_ulong) s_off * sizeof(float);
        cl_uint  snap_slot_stride = S_v * S_v * H_v * n_seqs;
        if (fused->snap_view != nullptr) {
            ggml_tensor_extra_cl * extra_cache = (ggml_tensor_extra_cl *) fused->snap_view->extra;
            GGML_ASSERT(extra_cache);
            snap_mem         = extra_cache->data_device;
            off_snap         = extra_cache->offset + fused->snap_view->view_offs;
            snap_slot_stride = (cl_uint) fused->slot_stride;
        }
        // input state: row stride 0 = the state argument above is the [S_v, S_v, H_v, n_seqs] tensor
        cl_mem   rows_mem         = extra_state->data_device;
        cl_ulong off_rows         = 0;
        cl_ulong state_row_stride = 0;
        if (fused->state_ids != nullptr) {
            ggml_tensor_extra_cl * extra_ids = (ggml_tensor_extra_cl *) fused->state_ids->extra;
            GGML_ASSERT(extra_ids);
            rows_mem         = extra_ids->data_device;
            off_rows         = extra_ids->offset + fused->state_ids->view_offs;
            state_row_stride = fused->state_row_stride;
        }
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &snap_mem));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_snap));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &snap_slot_stride));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &rows_mem));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_rows));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &state_row_stride));
    }

    // Subgroup size is 64 for Adreno and 32 for Intel
    const int sg_size = backend_ctx->gpu_family == GPU_FAMILY::ADRENO ? 64 : backend_ctx->gpu_family == GPU_FAMILY::INTEL ? 32 : -1;
    if (sg_size < 0) {
        GGML_LOG_ERROR("Unsupported GPU Family: only Adreno and Intel are supported.\n");
        exit(1);
    }

    // For the subgroup-shuffle kernel, we can safely prefer 8 lanes/column for S_v>=128
    // For the subgroup-shuffle kernel:
    //   S_v >= 128  -> prefer 8 lanes/column (good occupancy & register pressure tradeoff)
    //   else        -> min(S_v, subgroup_size)
    int lanes_per_column;
    if ((int)S_v >= 128) {
        lanes_per_column = 8;
    } else {
        lanes_per_column = std::min((int)S_v, sg_size);
    }

    // Max workgroup size for Adreno 750 is 1024
    const int wg_size = sg_size * spw;

    // Ensure lanes_per_column is a power-of-two and divides both S_v and subgroup_size.
    // (Required for lane-group shuffle-xor reduction correctness.)
    while (lanes_per_column > 1 &&
            (((lanes_per_column & (lanes_per_column - 1)) != 0) ||
            (((int)S_v % lanes_per_column) != 0) ||
            (sg_size % lanes_per_column) != 0)) {
        lanes_per_column >>= 1;
    }
    GGML_ASSERT(lanes_per_column >= 1);
    GGML_ASSERT(((lanes_per_column & (lanes_per_column - 1)) == 0));
    GGML_ASSERT(((int)S_v % lanes_per_column) == 0);
    GGML_ASSERT((sg_size % lanes_per_column) == 0);

    const int cols_per_wg = spw * (sg_size / lanes_per_column) * cpl;
    GGML_ASSERT(cols_per_wg > 0);
    GGML_ASSERT(((int)S_v % cols_per_wg) == 0);

    size_t global_work_size[3];
    size_t local_work_size[3];

    global_work_size[0] = (size_t) H_v * (size_t) wg_size;
    global_work_size[1] = (size_t) n_seqs;
    global_work_size[2] = (size_t) S_v / (size_t) cols_per_wg;

    local_work_size[0]  = (size_t) wg_size;
    local_work_size[1]  = 1;
    local_work_size[2]  = 1;

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// Chunkwise (WY) prefill: whole 64-token chunks through kernel_gdn_chunk_prep +
// kernel_gdn_chunk_scan, then the recurrent kernel finishes the tail (the tokens past
// the last whole chunk, plus the last K tokens when snapshots are wanted, since only
// the recurrent kernel writes per-token states).
void ggml_cl_gated_delta_net(ggml_backend_t backend, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * src_q     = dst->src[0];
    const ggml_tensor * src_k     = dst->src[1];
    const ggml_tensor * src_v     = dst->src[2];
    const ggml_tensor * src_g     = dst->src[3];
    const ggml_tensor * src_beta  = dst->src[4];
    const ggml_tensor * src_state = dst->src[5];

    const int64_t S_v      = src_v->ne[0];
    const int64_t H_v      = src_v->ne[1];
    const int64_t n_tokens = src_v->ne[2];
    const int64_t n_seqs   = src_v->ne[3];

    const int64_t CH     = 64;
    const int64_t n_full = ggml_cl_gdn_chunk_tokens(backend_ctx, dst);

    const int64_t n_chunks = n_full / CH;
    const int64_t n_tail   = n_tokens - n_full;
    const int64_t n_ch     = n_chunks * H_v * n_seqs;

    // scratch: W, Qg, Kg, U, Kb, Qb (S_v*64 floats each), P (64*64), gamma (1) per chunk-head
    const cl_ulong sz_mat = (cl_ulong) n_ch * S_v * CH * sizeof(float);
    const cl_ulong sz_p   = (cl_ulong) n_ch * CH * CH * sizeof(float);
    const cl_ulong off_w = 0, off_qg = sz_mat, off_kg = 2 * sz_mat, off_u = 3 * sz_mat, off_kb = 4 * sz_mat, off_qb = 5 * sz_mat;
    const cl_ulong off_p = 6 * sz_mat;
    const cl_ulong off_gamma = off_p + sz_p;
    const cl_ulong scr_bytes = off_gamma + ((cl_ulong) n_ch * sizeof(float) + 255) / 256 * 256;
    const size_t state_bytes = (size_t) S_v * S_v * H_v * n_seqs * sizeof(float);

    // The scratch grows with the ubatch: when the device cannot allocate it in one buffer,
    // the whole op stays on the recurrent kernel.
    if (n_full == 0 || scr_bytes > backend_ctx->max_alloc_size ||
        (n_tail > 0 && state_bytes > backend_ctx->max_alloc_size)) {
        ggml_cl_gated_delta_net_recurrent(backend, dst, nullptr, 0, nullptr, 0);
        return;
    }

    backend_ctx->prealloc_gdn_chunk.allocate(backend_ctx->context, scr_bytes);
    if (n_tail > 0) {
        backend_ctx->prealloc_gdn_state.allocate(backend_ctx->context, state_bytes);
    }

    ggml_tensor_extra_cl * extra_q     = (ggml_tensor_extra_cl *) src_q->extra;
    ggml_tensor_extra_cl * extra_k     = (ggml_tensor_extra_cl *) src_k->extra;
    ggml_tensor_extra_cl * extra_v     = (ggml_tensor_extra_cl *) src_v->extra;
    ggml_tensor_extra_cl * extra_g     = (ggml_tensor_extra_cl *) src_g->extra;
    ggml_tensor_extra_cl * extra_beta  = (ggml_tensor_extra_cl *) src_beta->extra;
    ggml_tensor_extra_cl * extra_state = (ggml_tensor_extra_cl *) src_state->extra;
    ggml_tensor_extra_cl * extra_dst   = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong off_q     = extra_q->offset     + src_q->view_offs;
    const cl_ulong off_k     = extra_k->offset     + src_k->view_offs;
    const cl_ulong off_v     = extra_v->offset     + src_v->view_offs;
    const cl_ulong off_g     = extra_g->offset     + src_g->view_offs;
    const cl_ulong off_beta  = extra_beta->offset  + src_beta->view_offs;
    const cl_ulong off_dst   = extra_dst->offset   + dst->view_offs;

    const cl_uint H_v_u = (cl_uint) H_v;
    const cl_uint H_k   = (cl_uint) src_q->ne[1];
    const cl_uint rq3   = (cl_uint)(src_v->ne[3] / src_q->ne[3]);
    // v-heads h and h + H_k share k-head h: one prep workgroup serves both when H_v == 2 H_k
    const cl_uint hpair = (H_v_u == 2 * H_k) ? 2 : 1;
    const cl_uint n_chunks_u = (cl_uint) n_chunks;
    const cl_uint n_tokens_u = (cl_uint) n_tokens;
    const cl_uint sq1 = (cl_uint)(src_q->nb[1] / sizeof(float)), sq2 = (cl_uint)(src_q->nb[2] / sizeof(float)), sq3 = (cl_uint)(src_q->nb[3] / sizeof(float));
    const cl_uint sk1 = (cl_uint)(src_k->nb[1] / sizeof(float)), sk2 = (cl_uint)(src_k->nb[2] / sizeof(float)), sk3 = (cl_uint)(src_k->nb[3] / sizeof(float));
    const cl_uint sv1 = (cl_uint)(src_v->nb[1] / sizeof(float)), sv2 = (cl_uint)(src_v->nb[2] / sizeof(float)), sv3 = (cl_uint)(src_v->nb[3] / sizeof(float));
    const cl_uint sb1 = (cl_uint)(src_beta->nb[1] / sizeof(float)), sb2 = (cl_uint)(src_beta->nb[2] / sizeof(float)), sb3 = (cl_uint)(src_beta->nb[3] / sizeof(float));
    const float scale = 1.0f / sqrtf((float) S_v);

    cl_mem scr = backend_ctx->prealloc_gdn_chunk.buffer;

    {
        cl_kernel kernel = backend_ctx->gated_delta_net.kernel_gdn_chunk_prep;
        int idx = 0;
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_q->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_q));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_k->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_k));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_v->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_v));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_g->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_g));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_beta->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_beta));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &scr));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_w));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_qg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_kg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_p));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_gamma));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_kb));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_qb));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_v_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_k));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &hpair));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_chunks_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &rq3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sq3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sk3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sv3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb1));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb2));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &sb3));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(float),    &scale));

        size_t global_work_size[3] = { (size_t) n_chunks * CH, (size_t) (H_v / hpair), (size_t) n_seqs };
        size_t local_work_size[3]  = { (size_t) CH, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    }

    // input state: the [S_v, S_v, H_v, n_seqs] tensor
    cl_mem   state_mem    = extra_state->data_device;
    cl_ulong off_state_in = extra_state->offset + src_state->view_offs;

    // output state: the tail scratch, or (no tail, so K == 1) the final-state slot of dst
    cl_mem   sout_mem = backend_ctx->prealloc_gdn_state.buffer;
    cl_ulong off_sout = 0;
    if (n_tail == 0) {
        sout_mem = extra_dst->data_device;
        off_sout = off_dst + (cl_ulong) S_v * H_v * n_tokens * n_seqs * sizeof(float);
    }

    {
        cl_kernel kernel = backend_ctx->gated_delta_net.kernel_gdn_chunk_scan;
        int idx = 0;
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &scr));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_w));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_qg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_kg));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_p));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_gamma));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &state_mem));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_state_in));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &extra_dst->data_device));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_dst));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_mem),   &sout_mem));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_ulong), &off_sout));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &H_v_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_tokens_u));
        CL_CHECK(clSetKernelArg(kernel, idx++, sizeof(cl_uint),  &n_chunks_u));

        size_t global_work_size[3] = { (size_t) (S_v / backend_ctx->gdn_chunk_ncol) * CH, (size_t) H_v, (size_t) n_seqs };
        size_t local_work_size[3]  = { (size_t) CH, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    }

    if (n_tail > 0) {
        ggml_cl_gated_delta_net_recurrent(backend, dst, nullptr, (cl_uint) n_full, backend_ctx->prealloc_gdn_state.buffer, 0);
    }
}
