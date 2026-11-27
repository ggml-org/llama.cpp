#include <algorithm>
#include <array>
#include <memory>
#include <mutex>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <optional>
#include <unordered_map>
#include <vector>

#include "fattn-onednn.hpp"
#include "fattn-tile.hpp"

extern int g_ggml_sycl_fa_q10_dispatch;  // GGML_SYCL_FA_Q10_DISPATCH, see fattn.cpp
#include "convert.hpp"

// set minimum query length to treat as prefill (32)
#define GGML_SYCL_FA_ONEDNN_MIN_Q 32

bool ggml_sycl_fattn_onednn_binds_kv(const ggml_tensor * K, const ggml_tensor * V) {
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        return false;
    }
    auto bindable = [](const ggml_tensor * t) {
        return t->nb[0] == sizeof(sycl::half) && t->nb[1] % sizeof(sycl::half) == 0 &&
               t->nb[2] % sizeof(sycl::half) == 0 && t->nb[3] % sizeof(sycl::half) == 0;
    };
    return bindable(K) && bindable(V);
}

#if GGML_SYCL_DNNL
// per device: set once a oneDNN SDPA execute throws, so dispatch stops picking oneDNN there
static std::atomic<bool> g_ggml_sycl_fa_onednn_failed[GGML_SYCL_MAX_DEVICES] = {};
#endif

bool ggml_sycl_flash_attn_ext_onednn_failed(int device) {
#if GGML_SYCL_DNNL
    return g_ggml_sycl_fa_onednn_failed[device].load(std::memory_order_relaxed);
#else
    GGML_UNUSED(device);
    return false;
#endif
}

bool ggml_sycl_flash_attn_ext_onednn_supported(const ggml_tensor * dst, bool use_shape_limit) {
#if !GGML_SYCL_DNNL
    GGML_UNUSED(dst);
    GGML_UNUSED(use_shape_limit);
    return false;
#else
    if (!g_ggml_sycl_fa_onednn) {
        return false;
    }
    // without a fused SDPA kernel oneDNN falls back to the same matmul, so reuse the check
    // (GGML_SYCL_FA_Q10_DISPATCH=1: not checked and a mask is required, as in build-q10; see fattn.cpp)
    if (!g_ggml_sycl_fa_q10_dispatch && !ggml_sycl_dnnl_has_optimized_gemm(ggml_sycl_get_device())) {
        return false;
    }
    if (g_ggml_sycl_fa_q10_dispatch && dst->src[3] == nullptr) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    // F16 KV: native SDPA at any KV length.
    // Non-F16: dequant to F16 then SDPA at prefill lengths. Only the
    // standard quantized KV cache types (Q4_0-Q8_0) and F32 are accepted
    // because their to_fp16_sycl conversion is verified. BF16 and IQ*
    // are excluded: BF16 needs a strided conversion kernel that does not
    // exist yet; IQ types are model-weight-only quants with no dequant
    // registration and are never used as KV caches.
    if (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) {
        auto kt = K->type, vt = V->type;
        bool k_ok = kt == GGML_TYPE_F32 || kt == GGML_TYPE_Q4_0 || kt == GGML_TYPE_Q4_1 ||
                    kt == GGML_TYPE_Q5_0 || kt == GGML_TYPE_Q5_1 || kt == GGML_TYPE_Q8_0;
        bool v_ok = vt == GGML_TYPE_F32 || vt == GGML_TYPE_Q4_0 || vt == GGML_TYPE_Q4_1 ||
                    vt == GGML_TYPE_Q5_0 || vt == GGML_TYPE_Q5_1 || vt == GGML_TYPE_Q8_0;
        if (!k_ok || !v_ok) {
            return false;
        }
        if (use_shape_limit && (Q->ne[1] < 32 || K->ne[1] < 1024)) {
            return false;
        }
        for (const ggml_tensor * t : {K, V}) {
            if (t->type == GGML_TYPE_F16 && t->nb[1] % (t->ne[0] * 2) != 0) {
                return false;
            }
        }
    }
    // Optional KV-length ceiling (GGML_SYCL_FA_ONEDNN_MAX_KV, 0 = unlimited). Escape hatch:
    // very long sequences make the fused SDPA slow enough to risk the xe driver watchdog on
    // some stacks; past the cap we fall back to the native FA kernel instead.
    if (g_ggml_sycl_fa_onednn_max_kv > 0 && K->ne[1] > g_ggml_sycl_fa_onednn_max_kv) {
        return false;
    }
    // gate for the following cases
    // 1. the mask is optional: without one the SDPA graph has no Add node (e.g. vision encoders)
    // 2. types other than f16 need different logical_tensor declaration
    // 3. the mask must be shape [1, 1, q, seq]
    // 4. sinks: excludes attention sink (Xiao et al., 2024) that can't be modeled by oneDNN graph
    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) {
        return false;
    }
    if (sinks) {
        return false;
    }
    float max_bias = 0.0f, logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }
    // K and V must share head_dim: the SDPA graph uses a single `d` for both.
    const int64_t d = K->ne[0];
    if (V->ne[0] != d || Q->ne[3] != 1) {
        return false;
    }
    // GQA must divide evenly.
    if (K->ne[2] == 0 || Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    // Prefill only.
    if (use_shape_limit && Q->ne[1] < GGML_SYCL_FA_ONEDNN_MIN_Q) {
        return false;
    }
    return true;
#endif
}

#if GGML_SYCL_DNNL

#include "dnnl.hpp"
#include "dnnl_sycl.hpp"
#include "oneapi/dnnl/dnnl_graph.hpp"   // graph API lives only under oneapi/dnnl/, not at the include root

using namespace dnnl;
using namespace dnnl::graph;

// strided src (f16 or f32) -> contiguous f16 [ne0,ne1,ne2,ne3] (ne0 innermost). nb* are BYTE strides.
template <typename src_t>
static void cont_to_f16_sycl(const char * src, sycl::half * dst,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        size_t nb1, size_t nb2, size_t nb3, dpct::queue_ptr stream) {
    const int64_t n = ne0 * ne1 * ne2 * ne3;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t i0 = i % ne0; i /= ne0;
        const int64_t i1 = i % ne1; i /= ne1;
        const int64_t i2 = i % ne2; const int64_t i3 = i / ne2;
        const src_t * p = (const src_t *) (src + i1 * nb1 + i2 * nb2 + i3 * nb3) + i0;
        dst[gid] = (sycl::half) (*p);
    });
}

// oneDNN SDPA out (f16 contiguous [mb,H,q,d]) -> ggml dst (f32 [head_dim,H,n_tok,mb], contiguous).
static void permute_sdpa_out_sycl(const sycl::half * out, float * dst,
        int64_t mb, int64_t H, int64_t q, int64_t d, dpct::queue_ptr stream) {
    const int64_t n = mb * H * q * d;
    stream->parallel_for(sycl::range<1>(n), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        int64_t       i   = gid;
        const int64_t e = i % d; i /= d;
        const int64_t t = i % q; i /= q;
        const int64_t h = i % H; const int64_t b = i / H;
        dst[e + h * d + t * d * H + b * d * H * q] = (float) out[gid];
    });
}

// ---------------------------------------------------------------------------------------------------------------
// arc/prompt-attn: GGML_SYCL_FA_PGEMM=1 (off by default; unset = the oneDNN SDPA partition below, unchanged).
// Prompt attention as key tiles of two oneDNN f16 matmuls with an online softmax between them, per KV head:
//   S[R x Tt] (f32) = Q_g[R x d] . K_g[t0:t0+Tt]^T         (R = rep * q rows of the dense f16 Q, contiguous per KV head)
//   tile softmax:   s = S / f16(1/kq_scale) + mask; m' = max(m, max s); P = exp(s - m') (f16);
//                   l = l * exp(m - m') + sum P; O row *= exp(m - m')
//   O[R x d] (f32) += P[R x Tt] . V_g[t0:t0+Tt]             (sum post-op)
// and dst = O / l in ggml's [d, H, q] layout. The matmul shapes do not depend on the key count (strides are per row),
// so their primitives are created once per card and reused; the last, shorter tile has its own.
// GGML_SYCL_FA_PGEMM_TILE (512), _MIN_Q (256), _MIN_KV (2048).
// ---------------------------------------------------------------------------------------------------------------
static int fa_pgemm_env(const char * n, int def) {
    const char * e = getenv(n);
    return e ? atoi(e) : def;
}

struct fa_pgemm_prim {
    dnnl::matmul::primitive_desc pd;
    dnnl::matmul                 prim;
};

// C[M x N] (f32, row stride ldc) (+)= A[M x K] (f16, row stride a_rs) . B[K x N] (f16, strides b_sk, b_sn);
// with B > 1 a batch of B such products (batch strides a_bs, b_bs, c_bs)
static std::shared_ptr<fa_pgemm_prim> fa_pgemm_get(const dnnl::engine & eng, int64_t M, int64_t N, int64_t K, int64_t a_rs,
                                                   int64_t b_sk, int64_t b_sn, int64_t ldc, bool sum, int64_t B = 1,
                                                   int64_t a_bs = 0, int64_t b_bs = 0, int64_t c_bs = 0) {
    static std::mutex                                                      mx;
    static std::unordered_map<std::string, std::shared_ptr<fa_pgemm_prim>> cache;
    char key[256];
    snprintf(key, sizeof(key), "%p|%lld,%lld,%lld|%lld|%lld,%lld|%lld|%d|%lld,%lld,%lld,%lld", (void *) eng.get(), (long long) M,
             (long long) N, (long long) K, (long long) a_rs, (long long) b_sk, (long long) b_sn, (long long) ldc, (int) sum,
             (long long) B, (long long) a_bs, (long long) b_bs, (long long) c_bs);
    std::lock_guard<std::mutex> lk(mx);
    auto it = cache.find(key);
    if (it != cache.end()) {
        return it->second;
    }
    using dt = dnnl::memory::data_type;
    const dnnl::memory::desc a_md = B > 1 ? dnnl::memory::desc({ B, M, K }, dt::f16, { a_bs, a_rs, 1 })
                                          : dnnl::memory::desc({ M, K }, dt::f16, { a_rs, 1 });
    const dnnl::memory::desc b_md = B > 1 ? dnnl::memory::desc({ B, K, N }, dt::f16, { b_bs, b_sk, b_sn })
                                          : dnnl::memory::desc({ K, N }, dt::f16, { b_sk, b_sn });
    const dnnl::memory::desc c_md = B > 1 ? dnnl::memory::desc({ B, M, N }, dt::f32, { c_bs, ldc, 1 })
                                          : dnnl::memory::desc({ M, N }, dt::f32, { ldc, 1 });
    dnnl::primitive_attr attr;
    attr.set_scratchpad_mode(dnnl::scratchpad_mode::user);
    attr.set_fpmath_mode(dnnl::fpmath_mode::f16);
    if (sum) {
        dnnl::post_ops po;
        po.append_sum(1.0f);
        attr.set_post_ops(po);
    }
    auto p  = std::make_shared<fa_pgemm_prim>();
    p->pd   = dnnl::matmul::primitive_desc(eng, a_md, b_md, c_md, attr);
    p->prim = dnnl::matmul(p->pd);
    cache.emplace(key, p);
    return p;
}

static void fa_pgemm_run(ggml_backend_sycl_context & ctx, const dnnl::engine & eng, dnnl::stream & strm,
                         const fa_pgemm_prim & p, const void * a, const void * b, void * c) {
    const auto                    sp_md = p.pd.scratchpad_desc();
    ggml_sycl_pool_alloc<uint8_t> sp(ctx.pool());
    void *                        sp_ptr = sp_md.get_size() > 0 ? sp.alloc(sp_md.get_size()) : nullptr;
    std::unordered_map<int, dnnl::memory> args;
    args.insert({ DNNL_ARG_SRC, dnnl::memory(p.pd.src_desc(), eng, const_cast<void *>(a)) });
    args.insert({ DNNL_ARG_WEIGHTS, dnnl::memory(p.pd.weights_desc(), eng, const_cast<void *>(b)) });
    args.insert({ DNNL_ARG_DST, dnnl::memory(p.pd.dst_desc(), eng, c) });
    args.insert({ DNNL_ARG_SCRATCHPAD, dnnl::memory(sp_md, eng, sp_ptr) });
    p.prim.execute(strm, args);
}

// one 16-lane sub-group per row of the tile; rows are (query head j, token t) with t fastest, so t = row % q
static void fa_pgemm_softmax(dpct::queue_ptr stream, const float * S, sycl::half * P, int64_t ld, int64_t R, int64_t Tt,
                             int64_t q, const sycl::half * mask, int64_t mrs, float scale_div, float * Mrow, float * Lrow,
                             float * O, int64_t d, int64_t row0 = 0) {
    constexpr int SG  = 16;
    constexpr int RPW = 16;
    const size_t  nwg = (size_t) ((R + RPW - 1) / RPW);
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(nwg * RPW * SG), sycl::range<1>(RPW * SG)),
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto    sg   = it.get_sub_group();
        const int     lane = (int) sg.get_local_id()[0];
        const int64_t row  = (int64_t) (it.get_global_id(0) / SG);
        if (row >= R) {
            return;  // uniform over the sub-group
        }
        const int64_t      t  = (row0 + row) % q;
        const float *      s  = S + row * ld;
        const sycl::half * mk = mask + t * mrs;
        float              mx = -INFINITY;
        for (int64_t j = lane; j < Tt; j += SG) {
            mx = sycl::fmax(mx, s[j] / scale_div + (float) mk[j]);
        }
        mx               = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        const float mo   = Mrow[row];
        const float mn   = sycl::fmax(mo, mx);
        sycl::half * p   = P + row * ld;
        float        sum = 0.0f;
        float        alpha;
        if (mn == -INFINITY) {
            for (int64_t j = lane; j < Tt; j += SG) {
                p[j] = (sycl::half) 0.0f;
            }
            alpha = 1.0f;
        } else {
            for (int64_t j = lane; j < Tt; j += SG) {
                const float e = sycl::exp(s[j] / scale_div + (float) mk[j] - mn);
                p[j]          = (sycl::half) e;
                sum += e;
            }
            alpha = mo == -INFINITY ? 0.0f : sycl::exp(mo - mn);
        }
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (alpha != 1.0f) {
            float * o = O + row * d;
            for (int64_t e = lane; e < d; e += SG) {
                o[e] *= alpha;
            }
        }
        if (lane == 0) {
            Mrow[row] = mn;
            Lrow[row] = Lrow[row] * alpha + sum;
        }
    });
}

// GGML_SYCL_FA_PGEMM_SMX=1: the same tile softmax with 4-wide loads / stores (columns j = 4 * (lane + 16 k) .. +3),
// sycl::native::exp and a multiply by 1 / scale_div (exact for a power-of-two scale such as 1/16 at head size 256);
// columns past the last multiple of 64 run the scalar loop. Same per-row algorithm, different exp and summation order.
static void fa_pgemm_softmax_v(dpct::queue_ptr stream, const float * S, sycl::half * P, int64_t ld, int64_t R, int64_t Tt,
                               int64_t q, const sycl::half * mask, int64_t mrs, float scale_div, float * Mrow, float * Lrow,
                               float * O, int64_t d, int64_t row0 = 0) {
    constexpr int SG  = 16;
    constexpr int RPW = 16;
    const size_t  nwg = (size_t) ((R + RPW - 1) / RPW);
    const float   inv = 1.0f / scale_div;
    const int64_t Tv  = Tt / 64 * 64;  // vectorised part
    stream->parallel_for(sycl::nd_range<1>(sycl::range<1>(nwg * RPW * SG), sycl::range<1>(RPW * SG)),
                         [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const auto    sg   = it.get_sub_group();
        const int     lane = (int) sg.get_local_id()[0];
        const int64_t row  = (int64_t) (it.get_global_id(0) / SG);
        if (row >= R) {
            return;
        }
        const int64_t      t  = (row0 + row) % q;
        const float *      s  = S + row * ld;
        const sycl::half * mk = mask + t * mrs;
        float              mx = -INFINITY;
        for (int64_t j = 4 * lane; j < Tv; j += 4 * SG) {
            const sycl::float4 v = *(const sycl::float4 *) (s + j);
            const sycl::half4  m = *(const sycl::half4 *) (mk + j);
            mx = sycl::fmax(mx, sycl::fmax(sycl::fmax(v.x() * inv + (float) m.x(), v.y() * inv + (float) m.y()),
                                           sycl::fmax(v.z() * inv + (float) m.z(), v.w() * inv + (float) m.w())));
        }
        for (int64_t j = Tv + lane; j < Tt; j += SG) {
            mx = sycl::fmax(mx, s[j] * inv + (float) mk[j]);
        }
        mx               = sycl::reduce_over_group(sg, mx, sycl::maximum<float>());
        const float mo   = Mrow[row];
        const float mn   = sycl::fmax(mo, mx);
        sycl::half * p   = P + row * ld;
        float        sum = 0.0f;
        float        alpha;
        if (mn == -INFINITY) {
            for (int64_t j = lane; j < Tt; j += SG) {
                p[j] = (sycl::half) 0.0f;
            }
            alpha = 1.0f;
        } else {
            for (int64_t j = 4 * lane; j < Tv; j += 4 * SG) {
                const sycl::float4 v = *(const sycl::float4 *) (s + j);
                const sycl::half4  m = *(const sycl::half4 *) (mk + j);
                const float e0 = sycl::native::exp(v.x() * inv + (float) m.x() - mn);
                const float e1 = sycl::native::exp(v.y() * inv + (float) m.y() - mn);
                const float e2 = sycl::native::exp(v.z() * inv + (float) m.z() - mn);
                const float e3 = sycl::native::exp(v.w() * inv + (float) m.w() - mn);
                *(sycl::half4 *) (p + j) = sycl::half4((sycl::half) e0, (sycl::half) e1, (sycl::half) e2, (sycl::half) e3);
                sum += (e0 + e1) + (e2 + e3);
            }
            for (int64_t j = Tv + lane; j < Tt; j += SG) {
                const float e = sycl::native::exp(s[j] * inv + (float) mk[j] - mn);
                p[j]          = (sycl::half) e;
                sum += e;
            }
            alpha = mo == -INFINITY ? 0.0f : sycl::native::exp(mo - mn);
        }
        sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
        if (alpha != 1.0f) {
            float * o = O + row * d;
            for (int64_t e = 4 * lane; e + 3 < d; e += 4 * SG) {
                sycl::float4 v = *(sycl::float4 *) (o + e);
                *(sycl::float4 *) (o + e) = v * alpha;
            }
            for (int64_t e = d / 4 * 4 + lane; e < d; e += SG) {
                o[e] *= alpha;
            }
        }
        if (lane == 0) {
            Mrow[row] = mn;
            Lrow[row] = Lrow[row] * alpha + sum;
        }
    });
}

// GGML_SYCL_FA_PGEMM value (0 off, 1 = per-KV-head loop, 2 = all KV heads of the card in one batched matmul per tile,
// K / V staged in the cache's own token-major layout [seq][Hkv][d] so the batch strides do not depend on the key count)
static int fa_pgemm_mode() {
    static const int on = fa_pgemm_env("GGML_SYCL_FA_PGEMM", 0);
    return on;
}

static bool fa_pgemm_shape_ok(const ggml_tensor * dst) {
    static const int min_q  = fa_pgemm_env("GGML_SYCL_FA_PGEMM_MIN_Q", 256);
    static const int min_kv = fa_pgemm_env("GGML_SYCL_FA_PGEMM_MIN_KV", 2048);
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    return Q->ne[1] >= min_q && K->ne[1] >= min_kv && Q->ne[3] == 1 && mask && mask->type == GGML_TYPE_F16 &&
           mask->ne[1] >= Q->ne[1] && mask->ne[0] >= K->ne[1];
}

// mode 2: a quantized K / V view whose rows (all KV heads of one token) are contiguous, so one contiguous
// dequantization gives the dense f16 [seq][Hkv][d] copy
static bool fa_pgemm_interleaved(const ggml_tensor * dst) {
    if (fa_pgemm_mode() < 2 || !fa_pgemm_shape_ok(dst)) {
        return false;
    }
    for (int i = 1; i <= 2; ++i) {
        const ggml_tensor * t = dst->src[i];
        if (!ggml_is_quantized(t->type) || t->ne[3] != 1 || t->nb[2] != ggml_row_size(t->type, t->ne[0]) ||
            t->nb[1] != (size_t) t->ne[2] * t->nb[2]) {
            return false;
        }
    }
    return dst->src[1]->ne[0] == dst->src[2]->ne[0] && dst->src[1]->ne[2] == dst->src[2]->ne[2];
}

// returns false when the call does not qualify (the caller then runs the oneDNN SDPA as before)
static bool fa_pgemm(ggml_backend_sycl_context & ctx, ggml_tensor * dst, const sycl::half * Qf, const sycl::half * K_ptr,
                     const sycl::half * V_ptr, const std::array<int64_t, 5> & k_str, const std::array<int64_t, 5> & v_str,
                     float kq_scale, dpct::queue_ptr stream, const dnnl::engine & eng, dnnl::stream & strm) {
    const int        on     = fa_pgemm_mode();
    static const int tile   = std::max(16, fa_pgemm_env("GGML_SYCL_FA_PGEMM_TILE", 512) / 16 * 16);
    static const int min_q  = fa_pgemm_env("GGML_SYCL_FA_PGEMM_MIN_Q", 256);
    static const int min_kv = fa_pgemm_env("GGML_SYCL_FA_PGEMM_MIN_KV", 2048);
    static const int smx    = fa_pgemm_env("GGML_SYCL_FA_PGEMM_SMX", 0);
    // GGML_SYCL_FA_PGEMM_PROF=1 (diagnostic; needs GGML_SYCL_QUEUE_PROFILING=1): a profiling barrier after each phase,
    // GPU time per phase summed per call, printed every 32 calls (the barriers themselves cost a little)
    static const int prof   = fa_pgemm_env("GGML_SYCL_FA_PGEMM_PROF", 0);
    // GGML_SYCL_FA_PGEMM_RB=N (mode 1 only; 0 / unset = off = one block of all R rows, the path as before): the rows of a
    // KV head are processed in blocks of N rows, each block with its own pass over the key tiles, so that the block's
    // S (N x T f32), P (N x T f16) and O (N x d f32) stay in the L2 and a larger key tile (GGML_SYCL_FA_PGEMM_TILE)
    // fits. Rows are independent in the online softmax, so only the GEMM shapes change.
    static const int rb_env = fa_pgemm_env("GGML_SYCL_FA_PGEMM_RB", 0);
    if (!on) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * mask = dst->src[3];
    const int64_t       d    = K->ne[0];
    const int64_t       seq  = K->ne[1];
    const int64_t       Hkv  = K->ne[2];
    const int64_t       H    = Q->ne[2];
    const int64_t       q    = Q->ne[1];
    if (!fa_pgemm_shape_ok(dst)) {
        return false;
    }
    static std::atomic<bool> logged[GGML_SYCL_MAX_DEVICES] = {};  // one line per card
    if (!logged[ctx.device].exchange(true)) {
        fprintf(stderr, "[sycl] %s: card %d: GGML_SYCL_FA_PGEMM=%d: KV heads %lld, keys %lld, key tiles of %d, q >= %d, keys >= %d, softmax %s, row blocks %d\n", __func__, ctx.device, on, (long long) Hkv, (long long) seq, tile, min_q,
                      min_kv, smx ? "SMX" : "v1", on < 2 ? rb_env : 0);
    }
    const int64_t rep = H / Hkv;
    const int64_t R   = rep * q;
    const int64_t T   = std::min<int64_t>(tile, seq);
    const int64_t nbat = on >= 2 ? Hkv : 1;  // KV heads per matmul call
    const int64_t RB   = (on < 2 && rb_env > 0) ? std::min<int64_t>(R, rb_env) : R;  // rows per block
    ggml_sycl_pool_alloc<float>      S(ctx.pool(), (size_t) nbat * RB * T);
    ggml_sycl_pool_alloc<sycl::half> P(ctx.pool(), (size_t) nbat * RB * T);
    ggml_sycl_pool_alloc<float>      O(ctx.pool(), (size_t) H * q * d);
    ggml_sycl_pool_alloc<float>      ML(ctx.pool(), (size_t) 2 * H * q);
    float *                          Op = O.get();
    float *                          Mp = ML.get();
    float *                          Lp = Mp + H * q;
    const int64_t                    nr = H * q;
    std::vector<std::pair<int, sycl::event>> marks;
    auto mark = [&](int ph) {
        if (prof) {
            marks.emplace_back(ph, stream->ext_oneapi_submit_barrier());
        }
    };
    mark(-1);
    stream->memset(Op, 0, (size_t) H * q * d * sizeof(float));
    stream->parallel_for(sycl::range<1>((size_t) nr), [=](sycl::id<1> i) {
        Mp[i] = -INFINITY;
        Lp[i] = 0.0f;
    });
    const float        scale_div = (float) (sycl::half) (1.0f / kq_scale);  // as the oneDNN graph's Divide by an f16 scalar
    const sycl::half * mk        = (const sycl::half *) mask->data;
    const int64_t      mrs       = (int64_t) (mask->nb[1] / sizeof(sycl::half));
    const int64_t      khs = k_str[1], krs = k_str[3], vhs = v_str[1], vrs = v_str[3];
    if (on >= 2) {
        for (int64_t t0 = 0; t0 < seq; t0 += T) {
            const int64_t Tt = std::min<int64_t>(T, seq - t0);
            const auto    g1 = fa_pgemm_get(eng, R, Tt, d, d, 1, krs, T, false, nbat, R * d, khs, R * T);
            fa_pgemm_run(ctx, eng, strm, *g1, Qf, K_ptr + t0 * krs, S.get());
            mark(1);
            if (smx) {
                fa_pgemm_softmax_v(stream, S.get(), P.get(), T, nbat * R, Tt, q, mk + t0, mrs, scale_div, Mp, Lp, Op, d);
            } else {
                fa_pgemm_softmax(stream, S.get(), P.get(), T, nbat * R, Tt, q, mk + t0, mrs, scale_div, Mp, Lp, Op, d);
            }
            mark(2);
            const auto g2 = fa_pgemm_get(eng, R, d, Tt, T, vrs, 1, d, true, nbat, R * T, vhs, R * d);
            fa_pgemm_run(ctx, eng, strm, *g2, P.get(), V_ptr + t0 * vrs, Op);
            mark(3);
        }
    }
    for (int64_t g = 0; on < 2 && g < Hkv; ++g) {
        const sycl::half * Qg = Qf + g * R * d;
        const sycl::half * Kg = K_ptr + g * khs;
        const sycl::half * Vg = V_ptr + g * vhs;
        float *            Og = Op + g * R * d;
        for (int64_t r0 = 0; r0 < R; r0 += RB) {
            const int64_t      Rb = std::min<int64_t>(RB, R - r0);
            const sycl::half * Qb = Qg + r0 * d;
            float *            Ob = Og + r0 * d;
            float *            Mb = Mp + g * R + r0;
            float *            Lb = Lp + g * R + r0;
            for (int64_t t0 = 0; t0 < seq; t0 += T) {
                const int64_t Tt = std::min<int64_t>(T, seq - t0);
                const auto    g1 = fa_pgemm_get(eng, Rb, Tt, d, d, 1, krs, T, false);
                fa_pgemm_run(ctx, eng, strm, *g1, Qb, Kg + t0 * krs, S.get());
                mark(1);
                if (smx) {
                    fa_pgemm_softmax_v(stream, S.get(), P.get(), T, Rb, Tt, q, mk + t0, mrs, scale_div, Mb, Lb, Ob, d, r0);
                } else {
                    fa_pgemm_softmax(stream, S.get(), P.get(), T, Rb, Tt, q, mk + t0, mrs, scale_div, Mb, Lb, Ob, d, r0);
                }
                mark(2);
                const auto g2 = fa_pgemm_get(eng, Rb, d, Tt, T, vrs, 1, d, true);
                fa_pgemm_run(ctx, eng, strm, *g2, P.get(), Vg + t0 * vrs, Ob);
                mark(3);
            }
        }
    }
    float * out = (float *) dst->data;
    stream->parallel_for(sycl::range<1>((size_t) (nr * d)), [=](sycl::id<1> ix) {
        const int64_t gid = ix[0];
        const int64_t e   = gid % d;
        const int64_t r   = gid / d;  // = hq * q + t
        const int64_t hq  = r / q;
        const int64_t t   = r % q;
        const float   l   = Lp[r];
        out[e + hq * d + t * d * H] = l > 0.0f ? Op[gid] / l : 0.0f;
    });
    mark(4);
    if (prof) {
        // phase of the interval ending at each mark: 1 = init + GEMM1 (first) / GEMM1, 2 = softmax, 3 = GEMM2, 4 = output
        static double acc[5] = {};
        static int    n_calls = 0;
        uint64_t      prev    = 0;
        for (auto & m : marks) {
            m.second.wait();
            const uint64_t e = m.second.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (prev && m.first > 0 && e >= prev) {
                acc[m.first] += (e - prev) / 1e6;
            }
            prev = e;
        }
        if (++n_calls % 32 == 0) {
            GGML_LOG_INFO("%s: GGML_SYCL_FA_PGEMM_PROF: ms per call (mean of 32; keys %lld, heads %lld, tile %lld): GEMM1 %.3f softmax %.3f GEMM2 %.3f output %.3f\n",
                          __func__, (long long) seq, (long long) Hkv, (long long) T, acc[1] / 32, acc[2] / 32, acc[3] / 32, acc[4] / 32);
            for (double & a : acc) {
                a = 0;
            }
        }
    }
    return true;
}

// Build + compile the contiguous-input GQA SDPA graph (MatMul->Divide->[Add]->SoftMax->MatMul), f32 out.
// The Add node is only present with a mask.
// Mirrors the hardware-verified scratch/onednn_sdpa_probe.cpp build_gqa (partitions=1, sdp_primitive_kernel_t).
// m_rs = the mask's row stride in elements (mask->nb[1] / 2): a FA_WINDOW view keeps the full row stride of the
// unwindowed mask while its ne[0] is the window, so the mask must not be declared dense (fix, arc/prompt-attn)
static sdpa_partition build_sdpa(const engine & eng, int H, int Hkv, int q, int seq, int d, bool has_mask,
                                 const std::array<int64_t, 5> & k_str, const std::array<int64_t, 5> & v_str, int64_t m_rs) try {
    using ltype = logical_tensor::layout_type;
    using dt    = logical_tensor::data_type;
    using ldims = logical_tensor::dims;
    const dt    fi = dt::f32, t = dt::f16;
    const int   rep = H / Hkv;
    const ldims q_sz = {1, Hkv, rep, q, d}, kv_sz = {1, Hkv, 1, seq, d}, s_sz = {1, Hkv, rep, q, seq},
                sc = {1, 1, 1, 1, 1}, msk = {1, 1, 1, q, seq}, o_sz = {1, Hkv, rep, q, d};
    const ldims k_st(k_str.begin(), k_str.end()), v_st(v_str.begin(), v_str.end());
    int64_t        id = 0;
    sdpa_partition E;

    auto query  = logical_tensor(id++, t,  q_sz, ltype::strided);
    auto key    = logical_tensor(id++, t,  kv_sz, k_st);
    auto score  = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto bmm1   = op(id++, op::kind::MatMul, "bmm1");
    bmm1.set_attr<bool>(op::attr::transpose_b, true);          // key is [.., seq, d]
    bmm1.add_inputs({query, key}); bmm1.add_outputs({score});

    auto scale  = logical_tensor(id++, t,  sc,   ltype::strided);
    auto scaled = logical_tensor(id++, fi, s_sz, ltype::strided);
    auto sdiv   = op(id++, op::kind::Divide, "scale_div");     // score / (1/kq_scale) == score * kq_scale
    sdiv.add_inputs({score, scale}); sdiv.add_outputs({scaled});

    // without a mask the scaled scores feed the softmax directly
    logical_tensor    mask;
    logical_tensor    smax_in = scaled;
    std::optional<op> madd;
    if (has_mask) {
        mask    = logical_tensor(id++, t,  msk,  ldims{ (int64_t) q * m_rs, (int64_t) q * m_rs, (int64_t) q * m_rs, m_rs, 1 });
        smax_in = logical_tensor(id++, fi, s_sz, ltype::strided);
        madd.emplace(id++, op::kind::Add, "mask_add");
        madd->add_inputs({scaled, mask}); madd->add_outputs({smax_in});
    }

    auto probs  = logical_tensor(id++, t,  s_sz, ltype::strided);
    auto smax   = op(id++, op::kind::SoftMax, "softmax");
    smax.set_attr<int64_t>(op::attr::axis, -1);
    smax.set_attr<std::string>(op::attr::mode, "inf_as_zero");
    smax.add_inputs({smax_in}); smax.add_outputs({probs});

    auto value  = logical_tensor(id++, t,  kv_sz, v_st);
    // f16 output is REQUIRED to hit sdp_primitive_kernel_t (the systolic micro-kernel); an f32 output
    // falls to larger_partition_kernel_t which materializes N^2 (confirmed: scratch/onednn_sdpa_kernel_probe.cpp).
    // converted to the f32 ggml dst in the permute below.
    auto output = logical_tensor(id++, t,  o_sz, ltype::strided);   // f16 contiguous [mb,Hkv,rep,q,d]
    auto bmm2   = op(id++, op::kind::MatMul, "bmm2");
    bmm2.add_inputs({probs, value}); bmm2.add_outputs({output});

    dnnl::graph::graph g(eng.get_kind());
    g.add_op(bmm1); g.add_op(sdiv);
    if (madd) {
        g.add_op(*madd);
    }
    g.add_op(smax); g.add_op(bmm2);
    g.finalize();

    auto parts = g.get_partitions();
    if (parts.size() != 1 || !parts[0].is_supported()) {
        GGML_LOG_WARN("%s: oneDNN did not fuse the SDPA graph; falling back to TILE kernel\n", __func__);
        return E;   // ok stays false -> caller falls back to TILE
    }
    E.ins      = parts[0].get_input_ports();
    E.out      = parts[0].get_output_ports()[0];
    E.cp       = parts[0].compile(E.ins, {E.out}, eng);
    E.out      = E.cp.query_logical_tensor(E.out.get_id());
    E.id_q     = query.get_id(); E.id_k = key.get_id(); E.id_v = value.get_id();
    E.id_scale = scale.get_id();
    E.id_mask  = has_mask ? mask.get_id() : 0;
    E.has_mask = has_mask;
    E.ok       = true;
    return E;
}
catch (const std::exception & e) {
    // compile() can reject a stride set the partitioner never inspects; memoise the failure so the
    // fallback costs one build rather than one per call.
    GGML_LOG_WARN("%s: oneDNN SDPA partition build failed (%s); falling back to TILE kernel\n", __func__, e.what());
    return {};
}

void ggml_sycl_flash_attn_ext_onednn(ggml_backend_sycl_context & ctx, ggml_tensor * dst) try {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t d   = K->ne[0];   // head_dim
    const int64_t seq = K->ne[1];   // n_kv
    const int64_t Hkv = K->ne[2];   // n_head_kv
    const int64_t H   = Q->ne[2];   // n_head
    const int64_t q   = Q->ne[1];   // n_tok
    const int64_t mb  = Q->ne[3];   // batch (== 1, gated)

    float kq_scale = 1.0f;
    memcpy(&kq_scale, (const float *) dst->op_params + 0, sizeof(float));

    dpct::queue_ptr stream = ctx.stream();
    dnnl::engine    eng    = ctx.engine_dnnl(stream);
    dnnl::stream    strm   = ctx.stream_dnnl(stream);

    const ggml_sycl_fattn_extra extra = ggml_sycl_fattn_get_extra(dst);

    // Q: always f32 -- copy to dense f16.
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Qf_pool;
    sycl::half * Qf_ptr = (sycl::half *) extra.Q_buffer_ptr;
    if (!Qf_ptr) {
        Qf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        Qf_ptr = Qf_pool->get();
    }
    cont_to_f16_sycl<float>((const char *) Q->data, Qf_ptr, d, q, H, mb, Q->nb[1], Q->nb[2], Q->nb[3], stream);

    // K/V: bind the f16 cache in place. llama.cpp permutes it to [token][head][dim], so its head
    // plane is strided rather than dense, which is what an explicit stride vector expresses.
    // Quantized and f32 KV still stage a dense copy -- the layout the k_str/v_str defaults describe.
    sycl::half * K_ptr = nullptr;
    sycl::half * V_ptr = nullptr;
    std::array<int64_t, 5> k_str{ Hkv * seq * d, seq * d, seq * d, d, 1 };
    std::array<int64_t, 5> v_str = k_str;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Kf_pool;
    std::optional<ggml_sycl_pool_alloc<sycl::half>> Vf_pool;
    // Helper: hand out reserved space, or fall back to the pool.
    auto stage_k = [&](size_t n) { if (extra.K_buffer_ptr) { return (sycl::half *) extra.K_buffer_ptr; }
                                  Kf_pool.emplace(ctx.pool(), n); return Kf_pool->get(); };
    auto stage_v = [&](size_t n) { if (extra.V_buffer_ptr) { return (sycl::half *) extra.V_buffer_ptr; }
                                  Vf_pool.emplace(ctx.pool(), n); return Vf_pool->get(); };

    auto elem_strides = [](const ggml_tensor * t) {
        const int64_t s1 = (int64_t) (t->nb[1] / t->nb[0]);
        const int64_t s2 = (int64_t) (t->nb[2] / t->nb[0]);
        const int64_t s3 = (int64_t) (t->nb[3] / t->nb[0]);
        // dims are {mb=1, Hkv, rep=1, seq, d}; the size-1 dims at 0 and 2 never advance an address.
        return std::array<int64_t, 5>{ s3, s2, s2, s1, 1 };
    };

    if (fa_pgemm_interleaved(dst)) {
        // arc/prompt-attn GGML_SYCL_FA_PGEMM=2: dense f16 [seq][Hkv][d] (the cache's own order), one contiguous dequantization
        K_ptr = stage_k((size_t) ggml_nelements(K));
        V_ptr = stage_v((size_t) ggml_nelements(V));
        ggml_get_to_fp16_sycl(K->type, dst)((const char *) K->data, K_ptr, ggml_nelements(K), stream);
        ggml_get_to_fp16_sycl(V->type, dst)((const char *) V->data, V_ptr, ggml_nelements(V), stream);
        k_str = { Hkv * seq * d, d, d, Hkv * d, 1 };
        v_str = k_str;
    } else if (ggml_sycl_fattn_onednn_binds_kv(K, V)) {
        K_ptr = (sycl::half *) K->data;
        V_ptr = (sycl::half *) V->data;
        k_str = elem_strides(K);
        v_str = elem_strides(V);
    } else if (K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16) {
        K_ptr = stage_k((size_t) Hkv * seq * d);
        V_ptr = stage_v((size_t) Hkv * seq * d);
        cont_to_f16_sycl<sycl::half>((const char *) K->data, K_ptr, d, seq, Hkv, mb, K->nb[1], K->nb[2], K->nb[3], stream);
        cont_to_f16_sycl<sycl::half>((const char *) V->data, V_ptr, d, seq, Hkv, mb, V->nb[1], V->nb[2], V->nb[3], stream);
    } else if (ggml_is_quantized(K->type)) {
        // Quantized K/V: dequant to dense F16 using pool, same lifetime as F16 path.
        K_ptr = stage_k((size_t) ggml_nelements(K));
        {
            const char * K_data = (const char *)K->data;
            const bool k_non_dense = ((int64_t)K->ne[1] * K->nb[1] != K->nb[2]) && K->ne[2] > 1;
            if (ggml_is_contiguously_allocated(K) && !k_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(K->type, dst);
                to_fp16(K_data, K_ptr, ggml_nelements(K), stream);
            } else {
                const size_t ts = ggml_type_size(K->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(K->type);
                to_fp16(K_data, K_ptr,
                        K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                        (int64_t)K->nb[1] / ts, (int64_t)K->nb[2] / ts, (int64_t)K->nb[3] / ts, stream);
            }
        }
        // Quantized V: always dequant separately. Even when K and V share
        // the same underlying allocation (V is a view of K with the same
        // data pointer), their logical values differ because the quantized
        // elements at different positions/offsets represent different K/V
        // data. Master's F16 path also never aliases K and V.
        V_ptr = stage_v((size_t) ggml_nelements(V));
        {
            const char * V_data = (const char *)V->data;
            const bool v_non_dense = ((int64_t)V->ne[1] * V->nb[1] != V->nb[2]) && V->ne[2] > 1;
            if (ggml_is_contiguously_allocated(V) && !v_non_dense) {
                to_fp16_sycl_t to_fp16 = ggml_get_to_fp16_sycl(V->type, dst);
                to_fp16(V_data, V_ptr, ggml_nelements(V), stream);
            } else {
                const size_t ts = ggml_type_size(V->type);
                to_fp16_nc_sycl_t to_fp16 = ggml_get_to_fp16_nc_sycl(V->type);
                to_fp16(V_data, V_ptr,
                        V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                        (int64_t)V->nb[1] / ts, (int64_t)V->nb[2] / ts, (int64_t)V->nb[3] / ts, stream);
            }
        }
    } else {
        // F32: strided copy to dense F16 via cont_to_f16_sycl<float>.
        K_ptr = stage_k((size_t) ggml_nelements(K));
        cont_to_f16_sycl<float>((const char *) K->data, K_ptr, K->ne[0], K->ne[1], K->ne[2], K->ne[3],
                                K->nb[1], K->nb[2], K->nb[3], stream);
        V_ptr = stage_v((size_t) ggml_nelements(V));
        cont_to_f16_sycl<float>((const char *) V->data, V_ptr, V->ne[0], V->ne[1], V->ne[2], V->ne[3],
                                V->nb[1], V->nb[2], V->nb[3], stream);
    }

    // arc/prompt-attn: GGML_SYCL_FA_PGEMM=1 takes the call here (off by default)
    // arc/prompt-attn: GGML_SYCL_FA_NOWAIT=1 (off by default) drops the multi-card host wait after the call, here and
    // after the SDPA below: every buffer of the call is this card's (its own pool and reserved space), used on this
    // card's single in-order queue, so a later reuse is ordered behind these kernels without the host blocking
    static const bool fa_nowait = getenv("GGML_SYCL_FA_NOWAIT") && atoi(getenv("GGML_SYCL_FA_NOWAIT")) != 0;
    if (fa_pgemm(ctx, dst, Qf_ptr, K_ptr, V_ptr, k_str, v_str, kq_scale, stream, eng, strm)) {
        if (ggml_sycl_info().device_count > 1 && !fa_nowait) {
            stream->wait_and_throw();
        }
        return;
    }

    // divide-by-(1/scale) reproduces ggml's score *= kq_scale on the proven probe graph.
    //
    // The scale must not be uploaded with an async memcpy from a stack local: on the in-order
    // queue that copy waits behind the K/V staging kernels, and once those take long enough
    // (n_kv >= ~26k on B70) the host frame is recycled before the copy runs, feeding the SDPA a
    // garbage scale (output collapses to a repeated token). Write the scalar from a kernel
    // instead -- the value is captured into the command, so no host memory has to outlive the
    // call, and the enqueue stays async.
    const sycl::half scale_h = (sycl::half) (1.0f / kq_scale);
    std::optional<ggml_sycl_pool_alloc<sycl::half>> scbuf;
    sycl::half * scale_dev = (sycl::half *) extra.scale_buffer_ptr;
    if (!scale_dev) {
        scbuf.emplace(ctx.pool(), 1);
        scale_dev = scbuf->get();
    }
    stream->single_task([=]() { *scale_dev = scale_h; });

    // f16 contiguous SDPA out [mb,H,q,d]
    std::optional<ggml_sycl_pool_alloc<sycl::half>> outf_pool;
    sycl::half * outf_ptr = (sycl::half *) extra.out_buffer_ptr;
    if (!outf_ptr) {
        outf_pool.emplace(ctx.pool(), (size_t) H * q * d);
        outf_ptr = outf_pool->get();
    }

    // compile once per (shape, mask presence, KV strides) in this device's context, reuse across layers/calls.
    // Stride 2 always repeats stride 1 and stride 4 is always 1, so the key covers every entry that can differ.
    const bool has_mask = mask != nullptr;
    char keyb[256];
    const int64_t m_rs = has_mask ? (int64_t) (mask->nb[1] / sizeof(sycl::half)) : (int64_t) seq;
    snprintf(keyb, sizeof(keyb), "%lld:%lld:%lld:%lld:%lld:%d:%lld:%lld:%lld:%lld:%lld:%lld:%lld",
             (long long) H, (long long) Hkv, (long long) q, (long long) seq, (long long) d, (int) has_mask,
             (long long) k_str[0], (long long) k_str[1], (long long) k_str[3],
             (long long) v_str[0], (long long) v_str[1], (long long) v_str[3], (long long) m_rs);
    auto it = ctx.sdpa_partitions.find(keyb);
    if (it == ctx.sdpa_partitions.end()) {
        // fa27-up19: GGML_SYCL_FA_CACHE_MAX=<n> (0 = unlimited, as before). The key holds the KV length, so a long
        // prompt compiles a new partition at every batch step and all of them were kept for the life of the
        // server. At <n> entries of this card, drop this card's entries. Safe: the cache is per card context (only
        // this card's thread executes them), and with several cards each call ends with a wait on its queue, so
        // none is in flight here; the other cards' entries are untouched. (Rebased onto upstream's per-context
        // cache: the owner's device-prefix filter and shared-cache mutex are no longer needed.)
        static const size_t cache_max = [] { const char * e = getenv("GGML_SYCL_FA_CACHE_MAX"); return e ? (size_t) atoll(e) : (size_t) 0; }();
        if (cache_max > 0 && ggml_sycl_info().device_count > 1 && ctx.sdpa_partitions.size() >= cache_max) {
            ctx.sdpa_partitions.clear();
        }
        it = ctx.sdpa_partitions.emplace(keyb, build_sdpa(eng, (int) H, (int) Hkv, (int) q, (int) seq, (int) d, has_mask, k_str, v_str, m_rs)).first;
    }
    sdpa_partition & E = it->second;
    if (!E.ok) {
        // oneDNN can decline a shape or a stride set that _supported() never sees; build_sdpa warns per key.
        ggml_sycl_flash_attn_ext_tile(ctx, dst);
        return;
    }

    auto id2ptr = [&](size_t r) -> void * {
        if (r == E.id_q)     return Qf_ptr;
        if (r == E.id_k)     return K_ptr;
        if (r == E.id_v)     return V_ptr;
        if (r == E.id_scale) return scale_dev;
        if (E.has_mask && r == E.id_mask) return (void *) mask->data;
        return nullptr;
    };
    std::vector<tensor> ti;
    ti.reserve(E.ins.size());
    for (auto & lt : E.ins) {
        ti.emplace_back(lt, eng, id2ptr(lt.get_id()));
    }
    tensor to(E.out, eng, outf_ptr);
    E.cp.execute(strm, ti, {to});

    permute_sdpa_out_sycl(outf_ptr, (float *) dst->data, mb, H, q, d, stream);
    // Single device needs no sync: the dnnl stream wraps this same in-order queue, so the SDPA
    // serializes with the staging kernels before it and the permute/pool reuse after it. The
    // garbage output formerly blamed on the missing sync here was the scale use-after-return
    // fixed above. Keep the conservative wait for multi-GPU, where other devices' streams can
    // race the pool (arc/prompt-attn: not with GGML_SYCL_FA_NOWAIT=1, see above):
    if (ggml_sycl_info().device_count > 1 && !fa_nowait) {
        stream->wait_and_throw();
    }
}
catch (const std::exception & e) {
    // any oneDNN/SYCL failure is non-fatal: warn once, stop picking oneDNN on this device, run TILE instead
    if (!g_ggml_sycl_fa_onednn_failed[ctx.device].exchange(true)) {
        GGML_LOG_WARN("%s: oneDNN SDPA failed (%s); falling back to TILE kernel\n", __func__, e.what());
    }
    ggml_sycl_flash_attn_ext_tile(ctx, dst);
}

#endif // GGML_SYCL_DNNL
