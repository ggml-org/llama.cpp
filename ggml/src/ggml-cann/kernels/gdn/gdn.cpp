/*
 * Copyright (c) 2023-2026 The ggml authors
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy
 * of this software and associated documentation files (the "Software"), to
 * deal in the Software without restriction, including without limitation the
 * rights to use, copy, modify, merge, publish, distribute, sublicense, and/or
 * sell copies of the Software, and to permit persons to whom the Software is
 * furnished to do so, subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in
 * all copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS
 * IN THE SOFTWARE.
 */

#include "common.h"

#include "cann_arch.h"

#include "gdn.h"

#if defined(GGML_CANN_CUSTOM_KERNELS) && (defined(ASCEND_910B) || defined(ASCEND_310P))

#include "cann_utils.h"
#include "kernels/gdn/gdn_kernel.h"

#include <cstdlib>
#include <cstring>

// Escape hatch: GGML_CANN_GDN_CHUNK=0 keeps the vector kernel for every shape.
static bool gdn_chunk_enabled() {
    static const bool enabled = [] {
        const char * v = getenv("GGML_CANN_GDN_CHUNK");
        if (v == nullptr) {
            return true;
        }
        return !(strcmp(v, "0") == 0 || strcmp(v, "off") == 0 || strcmp(v, "false") == 0 || strcmp(v, "no") == 0);
    }();
    return enabled;
}

static void gdn_strides(const ggml_tensor * t, uint32_t & s1, uint32_t & s2, uint32_t & s3) {
    const size_t size = ggml_element_size(t);
    s1 = ggml_cann_stride(t, 1, size);
    s2 = ggml_cann_stride(t, 2, size);
    s3 = ggml_cann_stride(t, 3, size);
}

template <typename Params>
static void gdn_set_inputs(Params & p, const ggml_tensor * dst, int64_t logical_width) {
    const ggml_tensor * v = dst->src[2];
    p.s        = (uint32_t) v->ne[0];
    p.h        = (uint32_t) v->ne[1];
    p.hk       = (uint32_t) dst->src[0]->ne[1];
    p.n_tokens = (uint32_t) v->ne[2];
    p.n_seqs   = (uint32_t) v->ne[3];
    p.scale    = 1.0f / sqrtf((float) logical_width);
#if CANN_ARCH_910B
    p.qkv_bf16 = v->type == GGML_TYPE_BF16;
#endif
    gdn_strides(dst->src[0], p.q_s1, p.q_s2, p.q_s3);
    gdn_strides(dst->src[1], p.k_s1, p.k_s2, p.k_s3);
    gdn_strides(v,           p.v_s1, p.v_s2, p.v_s3);
    gdn_strides(dst->src[3], p.g_s1, p.g_s2, p.g_s3);
    gdn_strides(dst->src[4], p.b_s1, p.b_s2, p.b_s3);
    p.s_s3 = ggml_cann_stride(dst->src[5], 3, sizeof(float));
}

extern "C" void gdn_launch(uint32_t blocks, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state,
        void * pend_k, void * pend_v, void * pend_gb, void * n_rep, void * dst,
        const gdn_kernel_params * params);

#include <algorithm>
#include <cmath>
#include <mutex>

#include "kernels/gdn/gdn_chunk_kernel.h"
#include "tiling/platform/platform_ascendc.h"
#if CANN_ARCH_910B
#include "tiling/tiling_api.h"
#else
#include "aclnn_ops.h"
#endif

namespace {

uint64_t gdn_ub_bytes() {
    static const uint64_t bytes = [] {
        uint64_t ub = 0;
        if (auto * plat = platform_ascendc::PlatformAscendCManager::GetInstance()) {
            plat->GetCoreMemSize(platform_ascendc::CoreMemType::UB, ub);
        }
#if CANN_ARCH_310P
        if (ub == 0) {
            ub = 248 * 1024;
        }
#endif
        return ub;
    }();
    return bytes;
}

// Split whole groups of eight rows only when enough tokens amortize the extra loads.
uint32_t gdn_row_split(uint32_t s, uint32_t pairs, uint32_t tokens, uint32_t cores) {
    if (tokens < 8 || !pairs || pairs >= cores) {
        return 1;
    }
    const uint32_t groups = s / 8;
    uint32_t split = std::min(groups, cores / pairs);
    while (split > 1 && groups % split != 0) {
        --split;
    }
    return std::max(1u, split);
}

#if CANN_ARCH_910B

uint32_t gdn_round_up(uint32_t v, uint32_t align) {
    return (v + align - 1) / align * align;
}

bool gdn_vec_tiling(uint32_t s, uint32_t pairs, uint32_t tokens, uint32_t cores, uint64_t ub_bytes,
        gdn_kernel_params & p) {
    // Keep padded rows and state buffers within the 32-bit launch parameters.
    if (s == 0 || s > UINT32_MAX - 7u || ub_bytes == 0) {
        return false;
    }
    p.s_pad = gdn_round_up(s, 8);
    if ((uint64_t) p.s_pad * s > (uint64_t) UINT32_MAX / 4u) {
        return false;
    }

    const uint32_t split0 = gdn_row_split(s, pairs, tokens, cores);
    const uint32_t row_cap = 128;
    // Headroom for the TPipe bookkeeping and the queue headers.
    const uint64_t budget = ub_bytes > 8192 ? ub_bytes - 8192 : 0;

    for (uint32_t depth = 2; depth >= 1; --depth) {
        for (uint32_t split = split0;;) {
            const uint32_t rows_per = (s + split - 1) / split;
            for (uint32_t cr = rows_per < row_cap ? rows_per : row_cap;; cr /= 2) {
                const uint32_t cr8 = gdn_round_up(cr, 8);
                p.rows_per    = rows_per;
                p.chunk_rows  = cr;
                p.queue_depth = depth;
                p.ub_state    = rows_per * p.s_pad * 4u;
                p.ub_prod     = cr * p.s_pad * 4u;
                p.ub_expg     = p.s_pad * 4u;
                p.ub_sums     = cr8 * 4u;
                p.ub_part     = cr8 * 4u;
                // one 32B block per delta value, eight values per Brcb repeat
                p.ub_delta8   = cr8 * 8u * 4u;
                // the high level reduction is only used up to 128 columns, where its scratch need is bounded by 64 columns per row
                p.ub_reduce = cr8 * 64u * 4u;
                p.ub_qk   = p.s_pad * 4u;
                p.ub_qv   = gdn_round_up(rows_per * 4u, 32u);
                p.ub_qg   = p.s_pad * 4u;
                p.ub_qq   = p.s_pad * 4u;
                p.ub_qout = cr8 * 4u;
                if (p.qkv_bf16) {
                    p.ub_qk += gdn_round_up(p.s_pad * 2u, 32u);
                    p.ub_qq = p.ub_qk;
                    p.ub_qv += gdn_round_up(cr * 2u, 32u);
                }

                const uint64_t total = (uint64_t) p.ub_state + p.ub_prod + p.ub_expg + p.ub_sums +
                    p.ub_part + p.ub_delta8 + p.ub_reduce + (uint64_t) depth *
                    ((uint64_t) p.ub_qk + p.ub_qv + p.ub_qg + p.ub_qq + p.ub_qout);
                if (total <= budget) {
                    // Launch only blocks that own rows after rounding up the split.
                    p.row_split = (s + rows_per - 1) / rows_per;
                    return true;
                }
                if (cr == 1) {
                    break;
                }
            }
            if (split >= s) {
                break;
            }
            split = split * 2 <= s ? split * 2 : s;
        }
    }
    return false;
}

extern "C" void gdn_chunk_launch_kernel(uint32_t numBlocks, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state, void * dst,
        void * ws, void * sys_ws, const gdn_chunk_params * params, const gdn_chunk_tiling * tiling);

struct gdn_chunk {
    struct tiling {
        gdn_chunk_tiling data = {};
        size_t system_offset = 0;
        size_t workspace_size = 0;
    };

    static ggml_cann_tiling_key key(const ggml_tensor * dst) {
        const auto * v = dst->src[2];
        return { gdn_round_up(v->ne[0], 32), uint64_t(v->ne[1] * v->ne[3]) };
    }

    static tiling make_tiling(ggml_backend_cann_context &, const ggml_tensor * dst);
    static bool launch(ggml_backend_cann_context & ctx, ggml_tensor * dst, const tiling & plan, void * workspace);
};

bool gdn_chunk_gen_tiling(platform_ascendc::PlatformAscendC * plat, int32_t M, int32_t N, int32_t K,
        bool transA, bool transB, int32_t fixM, int32_t fixN, AscendC::tiling::TCubeTiling & tiling,
        bool f32) {
    matmul_tiling::MultiCoreMatmulTiling api(*plat);
    api.SetDim(1);
    const auto dt = f32 ? matmul_tiling::DataType::DT_FLOAT : matmul_tiling::DataType::DT_BFLOAT16;
    api.SetAType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dt, transA);
    api.SetBType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, dt, transB);
    api.SetCType(matmul_tiling::TPosition::GM, matmul_tiling::CubeFormat::ND, matmul_tiling::DataType::DT_FLOAT);
    api.SetOrgShape(M, N, K);
    api.SetShape(M, N, K);
    api.EnableBias(false);
    // the L0 split is capped by the real shape: the small head sizes produce N/M below the historic 64/128
    api.SetFixSplit(fixM < M ? fixM : M, fixN < N ? fixN : N, -1);
    api.SetDoubleBuffer(true, true, false, false);
    api.SetBufferSpace(-1, -1, -1);
    return api.GetTiling(tiling) != -1;
}

gdn_chunk_ws gdn_chunk_ws_make(uint32_t c, uint32_t dp) {
    gdn_chunk_ws o = {};
    auto reserve = [&](uint32_t bytes) {
        const uint32_t offset = o.end;
        o.end += bytes;
        return offset;
    };

    const uint32_t gram = c * c * sizeof(float);
    const uint32_t tile = c * dp * sizeof(float);
    const uint32_t operand = 3 * c * dp * sizeof(uint16_t);
    o.gkk   = reserve(gram);
    o.gqk   = reserve(gram);
    o.pk    = reserve(tile);
    o.pq    = reserve(2 * tile); // alternating output tiles
    o.u2    = reserve(dp * dp * sizeof(float));
    o.q     = reserve(operand);
    o.k     = reserve(operand);
    o.kb    = reserve(operand);
    o.ks    = reserve(operand);
    o.m     = reserve(3 * dp * dp * sizeof(uint16_t));
    o.intra = reserve(3 * c * c * sizeof(uint16_t));
    o.ds    = reserve(operand);
    o.qs    = reserve(operand);

    // After projection flag 13, the solve can reuse the Q, K and transposed K operands.
    o.dall = o.q;
    o.lf = o.dall + tile;
    o.c1 = o.lf + gram;
    GGML_ASSERT(o.c1 + tile / 4 <= o.ks);
    return o;
}

gdn_chunk::tiling gdn_chunk::make_tiling(ggml_backend_cann_context &, const ggml_tensor * dst) {
    // The vendor tiling API is not reentrant across contexts.
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    const uint32_t dp = gdn_round_up(dst->src[2]->ne[0], 32);
    tiling out;
    auto * plat = platform_ascendc::PlatformAscendCManager::GetInstance();
    if (!plat) {
        return out;
    }
    const int32_t c = (int32_t) GDN_CHUNK_C;
    const int32_t d = (int32_t) dp;
    // gram (C,C,3dp) and the two projections (C,dp,3dp)
    auto & rt = out.data.rt;
    rt.dp = dp;
    rt.ws = gdn_chunk_ws_make(c, dp);
    GGML_ASSERT(rt.ws.end <= GDN_CHUNK_WS_END);
    rt.ws_bytes = gdn_round_up(rt.ws.end, 32);

    // Each AIV holds half the state and processes half the value columns.
    const uint32_t hd = dp / 2;
    rt.ub_m   = hd * dp * 4;
    rt.ub_a   = c * hd * 4;
    rt.ub_b   = rt.ub_a;
    rt.ub_t   = rt.ub_a;
    rt.ub_g   = c * c * 4;
    rt.ub_q   = c * c / 2 * 4;
    rt.ub_hi  = c * hd * 2;
    rt.ub_lo  = rt.ub_hi;
    rt.ub_s   = 12 * c * sizeof(float); // four scalar arrays and eight broadcast lanes
    rt.ub_decay = c * c * sizeof(float);
    const uint32_t ub = rt.ub_m + rt.ub_a + rt.ub_b + rt.ub_t + rt.ub_g + rt.ub_q +
                        rt.ub_hi + rt.ub_lo + rt.ub_s + rt.ub_decay;

    const bool ok = ub + 8192 <= gdn_ub_bytes() &&
             gdn_chunk_gen_tiling(plat, c, c, 3 * d, false, true, 64, 64, out.data.gp, false) &&
             gdn_chunk_gen_tiling(plat, c, d, 3 * c, false, false, 64, 128, out.data.intra, false) &&
             gdn_chunk_gen_tiling(plat, d, d, 3 * c, true, false, 128, 128, out.data.state, false) &&
             // 4-block solve correction: f32 operands, M = C/4
             gdn_chunk_gen_tiling(plat, c / 4, d, c, false, false, 16, 128, out.data.corr, true);
    if (ok) {
        const auto * v = dst->src[2];
        out.system_offset = GGML_PAD(v->ne[1] * v->ne[3] * rt.ws_bytes, 512);
        const size_t lib_size = plat->GetLibApiWorkSpaceSize();
        out.workspace_size = out.system_offset + (lib_size ? lib_size : 1024);
    }
    return out;
}

// Each AIV copies half the padded width. The DMA gap is a 16-bit count of 32-byte blocks.
bool gdn_chunk_stride_ok(const ggml_tensor * t, uint32_t dp) {
    const size_t size = ggml_element_size(t);
    const size_t row = t->ne[0] * size;
    const size_t half = dp / 2 * size;
    const size_t last = row > half ? row - half : row;
    return t->nb[0] == size && ((uintptr_t) t->data | row | t->nb[1] | t->nb[2] | t->nb[3]) % 32 == 0 &&
           t->nb[2] >= std::min(row, half) && (t->nb[2] - last) / 32 <= UINT16_MAX;
}

bool gdn_use_chunk(const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const int64_t s        = v->ne[0];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t n_heads  = v->ne[1];
    if (q->ne[0] != s || s <= 0 || n_tokens <= 0 || n_heads <= 0 || n_seqs <= 0 || q->ne[1] <= 0) {
        return false;
    }
    const uint64_t pairs = (uint64_t) n_heads * n_seqs;
    if (pairs > 1024 || pairs < 8) {
        return false;
    }
    if (s == 128) {
        // A nearly empty tile pays for a full Cube pass. With fewer pairs, the vector kernel can split more rows.
        const int64_t min_tokens = pairs < 12 ? 128 : pairs < 24 ? GDN_CHUNK_C : 48;
        const bool short_tail = pairs < 12 ? (n_tokens > 128 && n_tokens < 144) :
                                pairs < 24 && n_tokens > GDN_CHUNK_C && n_tokens < 68;
        if (n_tokens < min_tokens || short_tail) {
            return false;
        }
    } else if (pairs < 16 || n_tokens < 2 * GDN_CHUNK_C ||
               (n_tokens <= 1024 && (s <= 64 || (s <= 96 && pairs >= 32)))) {
        return false;
    }
    if (s > GDN_CHUNK_MAX_DP || n_tokens > UINT32_MAX) {
        return false;
    }
    const uint32_t dp = gdn_round_up((uint32_t) s, 32);
    for (const ggml_tensor * t : { q, k, v }) {
        if (!gdn_chunk_stride_ok(t, dp)) {
            return false;
        }
    }
    // The gate DMA starts at the sequence boundary.
    for (const ggml_tensor * t : { g, beta }) {
        if (t->nb[0] != sizeof(float) || t->nb[3] % 32 != 0 ||
            std::max({ t->nb[1], t->nb[2], t->nb[3] }) > UINT32_MAX) {
            return false;
        }
    }
    if (!ggml_is_contiguous(state) || !ggml_is_contiguous(dst) ||
        dst->ne[0] != s * n_heads || dst->ne[1] < n_tokens * n_seqs + s * n_seqs) {
        return false;
    }

    return true;
}

bool gdn_chunk::launch(ggml_backend_cann_context & ctx, ggml_tensor * dst, const tiling & plan, void * workspace) {
    if (!plan.workspace_size) {
        return false;
    }
    gdn_chunk_params p = {};
    gdn_set_inputs(p, dst, dst->src[2]->ne[0]);
    p.n_chunks = (p.n_tokens - 1) / GDN_CHUNK_C + 1;
    gdn_chunk_launch_kernel(p.h * p.n_seqs, ctx.stream(),
            dst->src[0]->data, dst->src[1]->data, dst->src[2]->data, dst->src[3]->data,
            dst->src[4]->data, dst->src[5]->data, dst->data,
            workspace, static_cast<char *>(workspace) + plan.system_offset, &p, &plan.data);
    ACL_CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
    return true;
}

#elif CANN_ARCH_310P

uint64_t gdn_ub_budget() {
    const uint64_t ub = gdn_ub_bytes();
    return ub > 16384 ? ub - 16384 : ub / 2;
}

uint32_t gdn_align8(uint32_t v) {
    return (v + 7u) & ~7u;
}

extern "C" void gdn_chunk_launch_kernel(uint32_t blocks, aclrtStream stream,
        void * q, void * k, void * v, void * g, void * beta, void * state, void * dst,
        const gdn_chunk_params * params);

void gdn_chunk_run(ggml_backend_cann_context & ctx, ggml_tensor * dst, int64_t logical_width) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];
    gdn_chunk_params p = {};
    gdn_set_inputs(p, dst, logical_width);

    gdn_chunk_launch_kernel(p.h * p.n_seqs, ctx.stream(), q->data, k->data, v->data, g->data,
            beta->data, state->data, dst->data, &p);
    ACL_CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));
}

static void gdn_contiguous_strides(ggml_tensor & t) {
    t.nb[0] = sizeof(float);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        t.nb[i] = t.nb[i - 1] * t.ne[i - 1];
    }
}

static uint32_t gdn_padded_width(int64_t d) {
    return d <= GDN_CHUNK_D_SMALL ? GDN_CHUNK_D_SMALL :
           d <= GDN_CHUNK_D_MEDIUM ? GDN_CHUNK_D_MEDIUM : GDN_CHUNK_D_LARGE;
}

struct gdn_chunk {
    struct tiling {
        uint32_t width;
        size_t offsets[5] = {};
        size_t workspace_size = 0;
    };

    static ggml_cann_tiling_key key(const ggml_tensor * dst) {
        const auto * v = dst->src[2];
        return { uint64_t(v->ne[0]), uint64_t(v->ne[1]), uint64_t(v->ne[2]), uint64_t(v->ne[3]),
                 uint64_t(dst->src[0]->ne[1]) };
    }

    static tiling make_tiling(ggml_backend_cann_context &, const ggml_tensor * dst) {
        const auto * v = dst->src[2];
        const size_t width = gdn_padded_width(v->ne[0]);
        tiling plan = { uint32_t(width) };
        if (width != size_t(v->ne[0])) {
            const size_t row = width * v->ne[3] * sizeof(float);
            const size_t q = row * dst->src[0]->ne[1] * v->ne[2];
            const size_t values = row * v->ne[1] * v->ne[2];
            const size_t state = row * v->ne[1] * width;
            const size_t sizes[] = { q, q, values, state, values + state };
            for (int i = 0; i < 5; ++i) {
                plan.offsets[i] = plan.workspace_size;
                plan.workspace_size += GGML_PAD(sizes[i], 512);
            }
        }
        return plan;
    }

    static bool launch(ggml_backend_cann_context & ctx, ggml_tensor * dst, const tiling & plan, void * workspace);
};

bool gdn_chunk::launch(ggml_backend_cann_context & ctx, ggml_tensor * dst, const tiling & plan, void * workspace) {
    const int64_t d = dst->src[2]->ne[0];
    const int64_t p = plan.width;
    if (d == p) {
        gdn_chunk_run(ctx, dst, d);
        return true;
    }

    auto * base = static_cast<char *>(workspace);
    ggml_tensor padded = *dst;
    ggml_tensor inputs[4] = {};

    // Only the state needs padding along both axes.
    const int slots[] = { 0, 1, 2, 5 };
    for (int i = 0; i < 4; ++i) {
        const int slot = slots[i];
        ggml_tensor & t = inputs[i];
        t.src[0] = dst->src[slot];
        t.type = GGML_TYPE_F32;
        memcpy(t.ne, t.src[0]->ne, sizeof(t.ne));
        t.ne[0] = p;
        t.op_params[1] = (int32_t) (p - d);
        if (slot == 5) {
            t.ne[1] = p;
            t.op_params[3] = (int32_t) (p - d);
        }
        gdn_contiguous_strides(t);
        t.data = base + plan.offsets[i];
        ggml_cann_pad(ctx, &t);
        padded.src[slot] = &t;
    }

    const ggml_tensor & v = inputs[2];
    padded.ne[0] = p * v.ne[1];
    padded.ne[1] = (v.ne[2] + p) * v.ne[3];
    gdn_contiguous_strides(padded);
    padded.data = base + plan.offsets[4];
    gdn_chunk_run(ctx, &padded, d);

    // A strided store can round up to a DMA block. Pack into the spent input buffers first, then copy the exact byte count.
    auto crop = [&](const ggml_tensor & layout, void * src, void * out, bool state) {
        ggml_tensor view = layout;
        view.data = src;
        view.ne[0] = d;
        if (state) {
            view.ne[1] = d;
        }
        ggml_tensor packed = view;
        gdn_contiguous_strides(packed);
        packed.data = layout.data;
        packed.src[0] = &view;
        ggml_cann_dup(ctx, &packed);
        const size_t bytes = ggml_nbytes(&packed);
        ACL_CHECK(aclrtMemcpyAsync(out, bytes, packed.data, bytes, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
    };
    auto * scores = static_cast<char *>(padded.data);
    auto * tail = static_cast<char *>(dst->data) + ggml_nelements(dst->src[2]) * sizeof(float);
    crop(v, scores, dst->data, false);
    crop(inputs[3], scores + ggml_nbytes(&v), tail, true);
    return true;
}

bool gdn_use_chunk(const ggml_tensor * dst) {
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * state = dst->src[5];
    const int64_t d = v->ne[0];
    const int64_t h = v->ne[1];
    const int64_t t = v->ne[2];
    const int64_t b = v->ne[3];

    // Wider native tiles pay off before the vector kernel starts splitting rows.
    const bool wide = d == GDN_CHUNK_D_MEDIUM || d == GDN_CHUNK_D_LARGE;
    const int64_t min_tokens = wide ? 3 : (h == 1 && b == 1 ? 64 : 8);
    if (d < 1 || d > GDN_CHUNK_D_LARGE || h < 1 || b < 1 ||
            b > UINT16_MAX / h || t < min_tokens) {
        return false;
    }
    const int64_t p = gdn_padded_width(d);
    const bool pad = d != p;
    // For aligned rows the vector kernel avoids the extra copies on short or narrow inputs.
    if (pad && d % 8 == 0 && (d <= GDN_CHUNK_D_SMALL || t < 32 || h * b < 4)) {
        return false;
    }

    // DMA gaps count 32-byte blocks. Bound the padded scores and state together before allocating.
    const size_t blocks = (size_t) p * sizeof(float) / 32;
    if ((size_t) (h - 1) > UINT16_MAX / blocks || t > UINT32_MAX / p / h / b - p) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t) d * h * sizeof(float) ||
            state->nb[1] != (size_t) d * sizeof(float) || state->nb[2] != (size_t) d * d * sizeof(float)) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        const ggml_tensor * x = dst->src[i];
        for (int j = 1; j < 4; ++j) {
            if (x->nb[j] % sizeof(float) != 0) {
                return false;
            }
        }
        if (!pad && (x->nb[2] % 32 != 0 || x->nb[2] / 32 < blocks ||
                x->nb[2] / 32 - blocks > UINT16_MAX)) {
            return false;
        }
    }
    return true;
}

// Attention and state rows share the same pitch. Compact only the slots written by this launch.
void gdn_compact_output(ggml_backend_cann_context & ctx, ggml_tensor * dst, void * src, uint64_t rows) {
    const size_t width = dst->src[2]->ne[0] * sizeof(float);
    const size_t pitch = gdn_align8(dst->src[2]->ne[0]) * sizeof(float);
    ACL_CHECK(aclrtMemcpy2dAsync(dst->data, width, src, pitch, width, rows, ACL_MEMCPY_DEVICE_TO_DEVICE, ctx.stream()));
}

// The support check and launch use the same UB budget.
static bool gdn_vec_tiling(uint32_t s, uint32_t s_pad, uint32_t pairs, uint32_t n_tok_all,
        int32_t cores, uint64_t ub_budget, gdn_kernel_params & p, uint64_t & ub_used) {
    const uint32_t max_split = s >= 8 ? s / 8u : 1u;   // rows_per stays a multiple of 8

    uint32_t row_split = gdn_row_split(s, pairs, n_tok_all, cores);

    auto plan_buffers = [&](uint32_t rp, uint32_t cr, uint32_t cpad) {
        p.bytes_state      = rp * s_pad * sizeof(float);
        p.bytes_prod       = cr * s_pad * sizeof(float);
        p.bytes_expg       = s_pad * sizeof(float);
        p.bytes_g8         = 8 * sizeof(float);
        p.bytes_expg8      = 8 * sizeof(float);
        // Keep the delta tile at its tuned UB offset.
        p.bytes_sums       = 2 * cpad * sizeof(float);
        p.bytes_delta8     = cpad * 8 * sizeof(float);
        p.bytes_que_k      = s_pad * sizeof(float);
        p.bytes_que_g      = s_pad * sizeof(float);
        p.bytes_que_q      = s_pad * sizeof(float);
        p.bytes_que_v      = rp * sizeof(float);
        p.bytes_que_out    = cpad * sizeof(float);
        uint64_t total = (uint64_t) p.bytes_state + p.bytes_prod + p.bytes_expg + p.bytes_g8 +
            p.bytes_expg8 + p.bytes_sums + p.bytes_delta8 +
            2 * ((uint64_t) p.bytes_que_k + p.bytes_que_g + p.bytes_que_q + p.bytes_que_v +
                 p.bytes_que_out);
        return total;
    };

    for (;;) {
        const uint32_t rows_per = std::min(s, gdn_align8((s + row_split - 1) / row_split));
        const uint32_t prod_cap = 96u * 1024u / (s_pad * sizeof(float));
        uint32_t cr = std::min({ rows_per, s_pad > 64 ? 32u : 64u, prod_cap });
        if (cr >= 8) {
            cr &= ~7u;
        }
        const uint32_t chunk_pad = gdn_align8(cr);

        ub_used = plan_buffers(rows_per, cr, chunk_pad);
        if (ub_used <= ub_budget) {
            p.row_split  = row_split;
            p.rows_per   = rows_per;
            p.chunk_rows = cr;
            return true;
        }
        if (row_split >= max_split) {
            return false;
        }
        ++row_split;
    }
}

static bool gdn_vec_fits(uint32_t s, uint32_t h, uint32_t n_seqs, uint32_t n_tokens,
        uint32_t n_pend) {
    const uint64_t ub_budget = gdn_ub_budget();
    gdn_kernel_params p = {};
    uint64_t ub_used = 0;
    // the core count only picks the starting split; the search reaches the same minimum footprint
    return gdn_vec_tiling(s, gdn_align8(s), h * n_seqs, n_tokens + n_pend, 1, ub_budget, p, ub_used);
}

#endif

struct gdn_recurrent {
    struct tiling {
        gdn_kernel_params params = {};
        uint32_t blocks = 0;
        size_t workspace_size = 0;
#if CANN_ARCH_310P
        uint64_t out_rows = 0;
#endif
    };

    static ggml_cann_tiling_key key(const ggml_tensor * dst) {
        const auto * v = dst->src[2];
        return { uint64_t(v->ne[0]), uint64_t(v->ne[1] * v->ne[3]), uint64_t(v->ne[2]), uint64_t(v->type),
                 uint32_t(ggml_get_op_params_i32(dst, 0)),
                 dst->src[6] ? uint32_t(ggml_get_op_params_i32(dst, 1)) : 0u };
    }

    static tiling make_tiling(ggml_backend_cann_context & ctx, const ggml_tensor * dst);
    static void launch(ggml_backend_cann_context & ctx, ggml_tensor * dst, const tiling & plan, void * workspace);
};

gdn_recurrent::tiling gdn_recurrent::make_tiling(ggml_backend_cann_context & ctx, const ggml_tensor * dst) {
    tiling plan;
    auto & p = plan.params;
    const auto * v = dst->src[2];
    p.s = v->ne[0];
    p.n_tokens = v->ne[2];
    p.k_snap = ggml_get_op_params_i32(dst, 0);
    p.n_pend = dst->src[6] ? ggml_get_op_params_i32(dst, 1) : 0;
#if CANN_ARCH_910B
    p.qkv_bf16 = v->type == GGML_TYPE_BF16;
#endif
    const uint32_t pairs = v->ne[1] * v->ne[3];
    const uint32_t cores = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_VECTOR_CORE_NUM, 1);
    const uint32_t tokens = p.n_tokens + p.n_pend;
#if CANN_ARCH_910B
    GGML_ASSERT(gdn_vec_tiling(p.s, pairs, tokens, cores, gdn_ub_bytes(), p));
    const uint32_t n_launch = pairs * p.row_split;
#else
    p.s_pad = gdn_align8(p.s);
    const uint64_t attn_rows = (uint64_t) pairs * p.n_tokens;
    const uint64_t slot_rows = (uint64_t) pairs * p.s;
    // K=1 writes the state even when replay has no new tokens.
    const uint32_t slots = p.k_snap == 1 ? 1u : std::min(p.n_tokens, p.k_snap);
    const uint64_t out_rows = attn_rows + slots * slot_rows;
    GGML_ASSERT(out_rows <= UINT32_MAX);
    p.attn_rows = (uint32_t) attn_rows;
    p.state_slot_rows = (uint32_t) slot_rows;

    const uint64_t ub_budget  = gdn_ub_budget();

    uint64_t ub_used = 0;
    if (!gdn_vec_tiling(p.s, p.s_pad, pairs, tokens, cores, ub_budget, p, ub_used)) {
        GGML_ABORT("CANN: gdn vector kernel tiling does not fit the UB (%llu > %llu bytes)",
                (unsigned long long) ub_used, (unsigned long long) ub_budget);
    }

    plan.out_rows = out_rows;
    if (p.s_pad != p.s) {
        plan.workspace_size = out_rows * p.s_pad * sizeof(float) + 512;
    }

    const uint32_t n_blocks = pairs * p.row_split;

    const uint32_t ai_cores = ggml_cann_core_count(ctx.device, ACL_DEV_ATTR_AICORE_CORE_NUM, 8);
    const uint32_t n_launch = n_blocks > 3 * ai_cores ? ai_cores : n_blocks;
    p.multi_pair = n_launch < n_blocks ? 1u : 0u;
#endif

    plan.blocks = n_launch;
    return plan;
}

void gdn_recurrent::launch(ggml_backend_cann_context & ctx, ggml_tensor * dst, const tiling & plan, void * workspace) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * g     = dst->src[3];
    const ggml_tensor * beta  = dst->src[4];
    const ggml_tensor * state = dst->src[5];

    const ggml_tensor * pend_k  = dst->src[6];
    const ggml_tensor * pend_v  = dst->src[7];
    const ggml_tensor * pend_gb = dst->src[8];
    const ggml_tensor * n_rep   = dst->src[9];

    GGML_ASSERT(k->type == q->type && v->type == q->type);
    GGML_ASSERT(g->type == GGML_TYPE_F32 && beta->type == GGML_TYPE_F32 && state->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    // Refresh strides and replay flags even when two layouts share the same plan.
    auto p = plan.params;
    gdn_set_inputs(p, dst, v->ne[0]);
    p.g0 = g->ne[0];
    p.keep = pend_k && ggml_get_op_params_i32(dst, 2) != 0;
    if (pend_k) {
        gdn_strides(pend_k,  p.pk_s1, p.pk_s2, p.pk_s3);
        gdn_strides(pend_v,  p.pv_s1, p.pv_s2, p.pv_s3);
        gdn_strides(pend_gb, p.gb_s1, p.gb_s2, p.gb_s3);
    }

    void * out_ptr = workspace ? workspace : dst->data;
    gdn_launch(plan.blocks, ctx.stream(),
            q->data, k->data, v->data, g->data, beta->data, state->data,
            pend_k  != nullptr ? pend_k->data  : nullptr,
            pend_v  != nullptr ? pend_v->data  : nullptr,
            pend_gb != nullptr ? pend_gb->data : nullptr,
            n_rep   != nullptr ? n_rep->data   : nullptr,
            out_ptr, &p);
    ACL_CHECK(aclrtGetLastError(ACL_RT_THREAD_LEVEL));

#if CANN_ARCH_310P
    if (out_ptr != dst->data) {
        gdn_compact_output(ctx, dst, out_ptr, plan.out_rows);
    }
#endif
}

bool gdn_chunk_eligible(const ggml_tensor * dst) {
    return gdn_chunk_enabled() && !dst->src[6] && !dst->src[9] && ggml_get_op_params_i32(dst, 0) == 1 &&
           dst->src[3]->ne[0] == 1 && gdn_use_chunk(dst);
}

} // namespace

void ggml_cann_gated_delta_net(ggml_backend_cann_context & ctx, ggml_tensor * dst) {
    if (gdn_chunk_eligible(dst) && ggml_cann_launch<gdn_chunk>(ctx, dst)) {
        return;
    }
    ggml_cann_launch<gdn_recurrent>(ctx, dst);
}

bool ggml_cann_gdn_supported(const ggml_tensor * op) {
    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * g     = op->src[3];
    const ggml_tensor * beta  = op->src[4];
    const ggml_tensor * state = op->src[5];

    if (!q || !k || !v || !g || !beta || !state) {
        return false;
    }
    if (k->type != q->type || v->type != q->type) {
        return false;
    }
    if (q->type != GGML_TYPE_F32) {
#if CANN_ARCH_910B
        if (q->type != GGML_TYPE_BF16) {
            return false;
        }
#else
        return false;
#endif
    }
    const auto strides32 = [](const ggml_tensor * t) {
        const size_t size = ggml_element_size(t);
#if CANN_ARCH_310P
        // The vector kernel uses 32-bit offsets even for strided views.
        if (ggml_nbytes(t) / size > UINT32_MAX) {
            return false;
        }
#endif
        return std::max({ t->nb[1], t->nb[2], t->nb[3] }) / size <= UINT32_MAX;
    };
    for (const ggml_tensor * t : { q, k, v, g, beta, state }) {
        if (!strides32(t)) {
            return false;
        }
    }
    if (!ggml_is_contiguous_rows(q) || !ggml_is_contiguous_rows(k) ||
        !ggml_is_contiguous_rows(v)) {
        return false;
    }
    if (!ggml_is_contiguous(g) || !ggml_is_contiguous(beta) || !ggml_is_contiguous(state)) {
        return false;
    }

    const int64_t s = v->ne[0];
#if CANN_ARCH_310P
    // The vector repeat stride is 8 bits in units of 8 floats.
    if (s < 1 || s > 2040) {
        return false;
    }
#else
    if (s <= 0 || s > (int64_t) UINT32_MAX) {
        return false;
    }
#endif
    if (q->ne[0] != s || k->ne[0] != s) {
        return false;
    }
    // the kernel indexes q and k with hk from q and loops the tokens of v, so neither may be broadcast
    if (q->ne[3] != v->ne[3] || k->ne[3] != v->ne[3] || q->ne[2] != v->ne[2] || k->ne[2] != v->ne[2]) {
        return false;
    }
    if (q->ne[1] == 0 || k->ne[1] != q->ne[1] || v->ne[1] % q->ne[1] != 0) {
        return false;
    }
    if (g->ne[0] != 1 && g->ne[0] != s) {
        return false;
    }
    if (beta->ne[0] != 1) {
        return false;
    }
    // the kernel walks g and beta with the head/token/seq indices of v, and the state as [s, s, h, n_seqs]
    if (g->ne[1] != v->ne[1] || g->ne[2] != v->ne[2] || g->ne[3] != v->ne[3] ||
        beta->ne[1] != v->ne[1] || beta->ne[2] != v->ne[2] || beta->ne[3] != v->ne[3]) {
        return false;
    }
    if (state->ne[0] != s || state->ne[1] != s || state->ne[2] != v->ne[1] || state->ne[3] != v->ne[3]) {
        return false;
    }
    if (ggml_get_op_params_i32(op, 0) < 1) {
        return false;
    }

    int32_t pending_tokens = 0;
    if (const ggml_tensor * pk = op->src[6]) {
        pending_tokens = ggml_get_op_params_i32(op, 1);
        if (!op->src[7] || !op->src[8] || !op->src[9] || pending_tokens < 0 ||
            !strides32(pk) || !strides32(op->src[7]) || !strides32(op->src[8])) {
            return false;
        }
    }

#if CANN_ARCH_310P
    return gdn_vec_fits((uint32_t) s, (uint32_t) v->ne[1], (uint32_t) v->ne[3],
            (uint32_t) v->ne[2], (uint32_t) pending_tokens);
#else
    // A shape that no UB plan fits must fall back to the CPU backend instead of aborting the launch.
    const uint64_t ub_bytes = gdn_ub_bytes();
    gdn_kernel_params p = {};
    p.qkv_bf16 = q->type == GGML_TYPE_BF16;
    return gdn_vec_tiling((uint32_t) s, 1, 0, 1, ub_bytes, p);
#endif
}

#endif // GGML_CANN_CUSTOM_KERNELS
