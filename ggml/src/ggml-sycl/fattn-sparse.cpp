#include "fattn.hpp"
#include "fattn-sparse.hpp"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <cmath>
#include <vector>

static constexpr int64_t SPARSE_FA_PAD       = 256;
static constexpr int64_t SPARSE_FA_MIN_RATIO = 2;

extern int g_ggml_sycl_enable_sparse_fa;
extern int g_ggml_sycl_debug_sparse_fa;
extern int g_ggml_sycl_sparse_fa_margin;

static int sparse_fa_enabled(void) {
    return g_ggml_sycl_enable_sparse_fa;
}

static int sparse_fa_debug(void) {
    return g_ggml_sycl_debug_sparse_fa;
}

// slack above n_kv_max; callers may exceed the hint by a few always-attended positions
static int sparse_fa_margin(void) {
    return g_ggml_sycl_sparse_fa_margin;
}

// largest query batch (e.g. MTP verification) that still uses the sparse path
static int64_t sparse_fa_max_q(void) {
    static const int64_t v = [] {
        const char * e = getenv("GGML_SYCL_SPARSE_FA_MAX_Q");
        const long long x = e ? atoll(e) : 8;
        return (int64_t) (x < 1 ? 1 : x);
    }();
    return v;
}

// Unordered output is fine: softmax over the selected set is permutation invariant.
static void sparse_fa_compact_mask(sycl::queue * stream,
                                   const sycl::half * __restrict__ mask,
                                   int32_t * __restrict__ indices,
                                   int32_t * __restrict__ count,
                                   const int64_t n_kv,
                                   const int64_t n_kv_g,
                                   const int64_t n_q,
                                   const size_t mask_s1) {
    constexpr size_t WG = 256;
    const size_t global = (size_t) GGML_PAD(n_kv, (int64_t) WG);

    stream->parallel_for(
        sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(WG)),
        [=](sycl::nd_item<1> item) {
            const int64_t i = (int64_t) item.get_global_id(0);
            if (i >= n_kv) {
                return;
            }
            bool any = false;
            for (int64_t r = 0; r < n_q && !any; ++r) {
                any = sycl::isfinite((float) mask[(size_t) r * mask_s1 + (size_t) i]);
            }
            if (!any) {
                return;
            }

            sycl::atomic_ref<int32_t,
                             sycl::memory_order::relaxed,
                             sycl::memory_scope::device,
                             sycl::access::address_space::global_space> ctr(*count);

            const int32_t pos = ctr.fetch_add(1);
            if (pos < (int32_t) n_kv_g) {
                indices[pos] = (int32_t) i;
            }
        });
}

// Rows along ne[0] are contiguous for every type used as a KV cache, so this is
// a plain byte copy and needs no per-type code. Padding slots are zeroed.
static void sparse_fa_gather_rows(sycl::queue * stream,
                                  const uint8_t * __restrict__ src,
                                  uint8_t * __restrict__ dst,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const size_t row_size,
                                  const size_t src_nb1,
                                  const size_t src_nb2,
                                  const int64_t n_kv_g,
                                  const int64_t n_head) {
    GGML_ASSERT(row_size % sizeof(uint32_t) == 0);
    const size_t words = row_size / sizeof(uint32_t);

    stream->parallel_for(
        sycl::range<3>((size_t) n_head, (size_t) n_kv_g, words),
        [=](sycl::id<3> id) {
            const int64_t h    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];
            const size_t  w    = id[2];

            uint32_t * dst_row =
                (uint32_t *) (dst + ((size_t) (h * n_kv_g + slot)) * row_size);

            if (slot >= (int64_t) *count) {
                dst_row[w] = 0;
                return;
            }

            const uint32_t * src_row =
                (const uint32_t *) (src + (size_t) indices[slot] * src_nb1 +
                                    (size_t) h * src_nb2);
            dst_row[w] = src_row[w];
        });
}

static void sparse_fa_gather_mask(sycl::queue * stream,
                                  const sycl::half * __restrict__ mask,
                                  sycl::half * __restrict__ mask_g,
                                  const int32_t * __restrict__ indices,
                                  const int32_t * __restrict__ count,
                                  const int64_t n_kv_g,
                                  const int64_t n_rows,
                                  const size_t mask_s1) {
    stream->parallel_for(
        sycl::range<2>((size_t) n_rows, (size_t) n_kv_g),
        [=](sycl::id<2> id) {
            const int64_t r    = (int64_t) id[0];
            const int64_t slot = (int64_t) id[1];

            sycl::half v = sycl::half(-INFINITY);
            if (slot < (int64_t) *count) {
                v = mask[(size_t) r * mask_s1 + (size_t) indices[slot]];
            }
            mask_g[(size_t) r * n_kv_g + slot] = v;
        });
}

static bool sparse_fa_applicable(const ggml_tensor * dst, int64_t & n_kv_g_out) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (!Q || !K || !V || !mask) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    if (n_kv_max <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    // decode and small multi-token batches (MTP verification); prefill amortises the scan already
    const int64_t n_q = Q->ne[1];
    if (n_q < 1 || n_q > sparse_fa_max_q() || mask->ne[1] < n_q) {
        return false;
    }
    if (K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < K->ne[1]) {
        return false;
    }
    if (K->ne[2] != V->ne[2]) {
        return false;
    }

    // nb[1] may stride over heads (interleaved cache); only ne[0] must be contiguous
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }

    const int64_t n_kv_g = GGML_PAD(n_q * (int64_t) n_kv_max + sparse_fa_margin(), SPARSE_FA_PAD);
    if (n_kv_g * SPARSE_FA_MIN_RATIO > K->ne[1]) {
        return false;
    }

    n_kv_g_out = n_kv_g;
    return true;
}

static int sparse_fa_env(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

// prompt batches: the union of the per-row selections is data dependent, so its size is read back before gathering
static bool sparse_fa_prefill(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const int enabled = sparse_fa_env("GGML_SYCL_SPARSE_FA_PREFILL", 1);
    static const int check   = sparse_fa_env("GGML_SYCL_SPARSE_FA_CHECK", 0);
    static const int min_kv  = sparse_fa_env("GGML_SYCL_SPARSE_FA_PREFILL_MIN_KV", 16384);
    if (!enabled) {
        return false;
    }

    const ggml_tensor * Q    = dst->src[0];
    ggml_tensor *       K    = dst->src[1];
    ggml_tensor *       V    = dst->src[2];
    ggml_tensor *       mask = dst->src[3];
    if (!Q || !K || !V || !mask || ggml_get_op_params_i32(dst, 4) <= 0) {
        return false;
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    const int64_t n_q  = Q->ne[1];
    const int64_t n_kv = K->ne[1];
    if (n_q <= sparse_fa_max_q() || mask->ne[1] < n_q || n_kv < min_kv) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < n_kv || K->ne[2] != V->ne[2] || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type)) {
        return false;
    }

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }

    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];
    const size_t  mask_s1  = mask->nb[1] / sizeof(sycl::half);

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<int32_t> idx_alloc(ctx.pool(), (size_t) n_kv);
    ggml_sycl_pool_alloc<int32_t> cnt_alloc(ctx.pool(), 1);
    int32_t * d_idx = idx_alloc.get();
    int32_t * d_cnt = cnt_alloc.get();

    SYCL_CHECK(CHECK_TRY_ERROR(stream->memset(d_cnt, 0, sizeof(int32_t))));
    sparse_fa_compact_mask(stream, (const sycl::half *) mask->data, d_idx, d_cnt, n_kv, n_kv, n_q, mask_s1);

    int32_t h_cnt = 0;
    SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t))));
    SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));

    const int64_t n_kv_g = GGML_PAD(std::max<int64_t>(h_cnt, 1), SPARSE_FA_PAD);
    if (sparse_fa_debug()) {
        fprintf(stderr, "[FA-SPARSE-PF] n_q=%lld n_kv=%lld union=%d n_kv_g=%lld%s\n", (long long) n_q,
                (long long) n_kv, (int) h_cnt, (long long) n_kv_g,
                n_kv_g * SPARSE_FA_MIN_RATIO > n_kv ? "  dense" : "");
    }
    if (n_kv_g * SPARSE_FA_MIN_RATIO > n_kv) {
        return false;
    }

    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_g);
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    sparse_fa_gather_rows(stream, (const uint8_t *) K->data, d_K, d_idx, d_cnt, k_row, K->nb[1], K->nb[2], n_kv_g, n_head_k);
    sparse_fa_gather_rows(stream, (const uint8_t *) V->data, d_V, d_idx, d_cnt, v_row, V->nb[1], V->nb[2], n_kv_g, n_head_k);
    sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask, d_idx, d_cnt, n_kv_g, n_rows_m, mask_s1);

    ggml_tensor K_g = *K;
    K_g.data      = d_K;
    K_g.ne[1]     = n_kv_g;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_g * k_row;
    K_g.nb[3]     = (size_t) n_head_k * n_kv_g * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;

    ggml_tensor V_g = *V;
    V_g.data      = d_V;
    V_g.ne[1]     = n_kv_g;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_g * v_row;
    V_g.nb[3]     = (size_t) V->ne[2] * n_kv_g * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_g;
    M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;   // avoid re-entering the sparse paths

    ggml_sycl_flash_attn_ext(ctx, &dst_g);

    if (check) {
        // dense reference into a scratch buffer, compared on the host
        const int64_t n = ggml_nelements(dst);
        ggml_sycl_pool_alloc<float> ref_alloc(ctx.pool(), (size_t) n);
        ggml_tensor dst_r = *dst;
        dst_r.data         = ref_alloc.get();
        dst_r.view_src     = nullptr;
        dst_r.view_offs    = 0;
        dst_r.op_params[4] = 0;
        ggml_sycl_flash_attn_ext(ctx, &dst_r);
        std::vector<float> hs(n), hr(n);
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(hs.data(), dst->data, n * sizeof(float))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(hr.data(), dst_r.data, n * sizeof(float))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        double  max_diff = 0.0, max_ref = 0.0, se = 0.0, sr = 0.0;
        int64_t n_bad = 0;
        for (int64_t i = 0; i < n; ++i) {
            if (!std::isfinite(hs[i]) || !std::isfinite(hr[i])) {
                n_bad++;
                continue;
            }
            const double d = (double) hs[i] - (double) hr[i];
            max_diff = std::max(max_diff, std::fabs(d));
            max_ref  = std::max(max_ref, std::fabs((double) hr[i]));
            se += d * d;
            sr += (double) hr[i] * hr[i];
        }
        fprintf(stderr, "[FA-SPARSE-PF-CHECK] n_q=%lld n_kv=%lld union=%d max|diff|=%.3g max|ref|=%.3g nmse=%.3g nonfinite=%lld\n",
                (long long) n_q, (long long) n_kv, (int) h_cnt, max_diff, max_ref, sr > 0 ? se / sr : 0.0,
                (long long) n_bad);
    }
    return true;
}

bool ggml_sycl_flash_attn_ext_sparse(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (sparse_fa_enabled() && sparse_fa_prefill(ctx, dst)) {
        return true;
    }

    int64_t n_kv_g = 0;
    if (!sparse_fa_enabled() || !sparse_fa_applicable(dst, n_kv_g)) {
        return false;
    }

    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];

    const int64_t n_kv     = K->ne[1];
    const int64_t n_head_k = K->ne[2];
    const int64_t n_rows_m = mask->ne[1];

    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);

    dpct::queue_ptr stream = ctx.stream();

    ggml_sycl_pool_alloc<int32_t>    idx_alloc(ctx.pool(), (size_t) n_kv_g);
    ggml_sycl_pool_alloc<int32_t>    cnt_alloc(ctx.pool(), 1);
    ggml_sycl_pool_alloc<uint8_t>    k_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t>    v_alloc(ctx.pool(), (size_t) n_head_k * n_kv_g * v_row);
    ggml_sycl_pool_alloc<sycl::half> m_alloc(ctx.pool(), (size_t) n_rows_m * n_kv_g);

    int32_t *    d_idx  = idx_alloc.get();
    int32_t *    d_cnt  = cnt_alloc.get();
    uint8_t *    d_K    = k_alloc.get();
    uint8_t *    d_V    = v_alloc.get();
    sycl::half * d_mask = m_alloc.get();

    // reset with a kernel: on Level Zero a queue memset is not always ordered before the next kernel
    stream->single_task([=]() { *d_cnt = 0; });

    sparse_fa_compact_mask(stream, (const sycl::half *) mask->data,
                           d_idx, d_cnt, n_kv, n_kv_g, dst->src[0]->ne[1],
                           mask->nb[1] / sizeof(sycl::half));

    sparse_fa_gather_rows(stream, (const uint8_t *) K->data, d_K, d_idx, d_cnt,
                          k_row, K->nb[1], K->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_rows(stream, (const uint8_t *) V->data, d_V, d_idx, d_cnt,
                          v_row, V->nb[1], V->nb[2], n_kv_g, n_head_k);

    sparse_fa_gather_mask(stream, (const sycl::half *) mask->data, d_mask,
                          d_idx, d_cnt, n_kv_g, n_rows_m,
                          mask->nb[1] / sizeof(sycl::half));

    if (sparse_fa_debug() && stream->ext_oneapi_get_state() != sycl::ext::oneapi::experimental::queue_state::recording) {
        int32_t h_cnt = 0;
        SYCL_CHECK(CHECK_TRY_ERROR(stream->memcpy(&h_cnt, d_cnt, sizeof(int32_t))));
        SYCL_CHECK(CHECK_TRY_ERROR(stream->wait()));
        fprintf(stderr, "[FA-SPARSE] n_kv=%lld n_kv_max=%d n_kv_g=%lld finite=%d%s\n",
                (long long) n_kv, ggml_get_op_params_i32(dst, 4),
                (long long) n_kv_g, (int) h_cnt,
                h_cnt > (int32_t) n_kv_g ? "  OVERFLOW" : "");
    }

    // shallow copies retargeted at the gathered buffers; kernels are unchanged
    ggml_tensor K_g = *K;
    K_g.data      = d_K;
    K_g.ne[1]     = n_kv_g;
    K_g.nb[1]     = k_row;
    K_g.nb[2]     = (size_t) n_kv_g * k_row;
    K_g.nb[3]     = (size_t) n_head_k * n_kv_g * k_row;
    K_g.view_src  = nullptr;
    K_g.view_offs = 0;

    ggml_tensor V_g = *V;
    V_g.data      = d_V;
    V_g.ne[1]     = n_kv_g;
    V_g.nb[1]     = v_row;
    V_g.nb[2]     = (size_t) n_kv_g * v_row;
    V_g.nb[3]     = (size_t) V->ne[2] * n_kv_g * v_row;
    V_g.view_src  = nullptr;
    V_g.view_offs = 0;

    ggml_tensor M_g = *mask;
    M_g.data      = d_mask;
    M_g.ne[0]     = n_kv_g;
    M_g.nb[1]     = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2]     = M_g.nb[1] * mask->ne[1];
    M_g.nb[3]     = M_g.nb[2];
    M_g.view_src  = nullptr;
    M_g.view_offs = 0;

    ggml_tensor dst_g = *dst;
    dst_g.src[1] = &K_g;
    dst_g.src[2] = &V_g;
    dst_g.src[3] = &M_g;
    dst_g.op_params[4] = 0;   // avoid re-entering this path

    ggml_sycl_flash_attn_ext(ctx, &dst_g);

    return true;
}


// ---- compact prompt attention over a unified KV pool (fa27-up6) ----
extern std::atomic<uint64_t> g_ggml_sycl_graph_epoch;

namespace {
struct compact_state {
    const void * mask_ptr = nullptr;
    uint64_t     epoch    = ~0ull;
    int64_t      nq = 0, n_kv = 0, n_rows = 0;
    int32_t      cnt = 0;
    int64_t      n_kv_g = 0;
    int32_t *    idx = nullptr;   size_t idx_cap = 0;
    int32_t *    dcnt = nullptr;
    uint8_t *    flags = nullptr; size_t flags_cap = 0;
    int32_t *    bcnt = nullptr;  size_t bcnt_cap = 0;
    int32_t *    boff = nullptr;  size_t boff_cap = 0;
    sycl::half * mask_g = nullptr; size_t mask_cap = 0;
};
}

template <typename T> static T * compact_grow(sycl::queue * q, T * p, size_t & cap, size_t need) {
    if (need <= cap) {
        return p;
    }
    if (p) {
        q->wait();
        sycl::free(p, *q);
    }
    cap = need + need / 4;
    return sycl::malloc_device<T>(cap, *q);
}

static bool compact_prepare(ggml_backend_sycl_context & ctx, const ggml_tensor * mask, int64_t nq, int64_t n_kv, compact_state *& out) {
    static compact_state st[GGML_SYCL_MAX_DEVICES];
    compact_state & s     = st[ctx.device];
    const uint64_t  epoch = g_ggml_sycl_graph_epoch.load(std::memory_order_relaxed);
    const int64_t   n_rows = mask->ne[1];
    out = &s;
    if (s.mask_ptr == mask->data && s.epoch == epoch && s.nq == nq && s.n_kv == n_kv && s.n_rows == n_rows) {
        return s.cnt > 0;
    }
    sycl::queue *     q   = ctx.stream();
    constexpr int     BW  = 256;
    const int64_t     nb  = (n_kv + BW - 1) / BW;
    const sycl::half * m  = (const sycl::half *) mask->data;
    const size_t      s1  = mask->nb[1] / sizeof(sycl::half);
    s.flags = compact_grow(q, s.flags, s.flags_cap, (size_t) nb * BW);
    s.bcnt  = compact_grow(q, s.bcnt, s.bcnt_cap, (size_t) nb);
    s.boff  = compact_grow(q, s.boff, s.boff_cap, (size_t) nb);
    if (!s.dcnt) { s.dcnt = sycl::malloc_device<int32_t>(1, *q); }
    uint8_t * flags = s.flags;
    int32_t * bcnt  = s.bcnt;
    // 1. per column: visible from any of the first nq rows; per block of 256: count
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * BW), sycl::range<1>(BW)), [=](sycl::nd_item<1> it) {
        const int64_t c   = (int64_t) it.get_global_id(0);
        bool          vis = false;
        if (c < n_kv) {
            for (int64_t r = 0; r < nq && !vis; ++r) {
                vis = (float) m[(size_t) r * s1 + c] != -INFINITY;
            }
        }
        flags[c] = vis ? 1 : 0;
        const int n = sycl::reduce_over_group(it.get_group(), vis ? 1 : 0, sycl::plus<int>());
        if (it.get_local_id(0) == 0) {
            bcnt[it.get_group(0)] = n;
        }
    });
    std::vector<int32_t> h((size_t) nb);
    q->memcpy(h.data(), bcnt, (size_t) nb * sizeof(int32_t)).wait();
    int32_t total = 0;
    for (int64_t b = 0; b < nb; ++b) {
        const int32_t n = h[(size_t) b];
        h[(size_t) b]   = total;
        total += n;
    }
    s.mask_ptr = mask->data; s.epoch = epoch; s.nq = nq; s.n_kv = n_kv; s.n_rows = n_rows; s.cnt = total;
    s.n_kv_g = GGML_PAD((int64_t) std::max<int32_t>(total, 1), 256);
    if (total == 0 || s.n_kv_g * 4 > n_kv * 3) {
        s.cnt = 0;  // under a quarter hidden: not worth it
        return false;
    }
    int32_t * boff = s.boff;
    q->memcpy(boff, h.data(), (size_t) nb * sizeof(int32_t));
    s.idx = compact_grow(q, s.idx, s.idx_cap, (size_t) total);
    int32_t * idx = s.idx;
    // 2. ordered list of the visible columns
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nb * BW), sycl::range<1>(BW)), [=](sycl::nd_item<1> it) {
        const int64_t c   = (int64_t) it.get_global_id(0);
        const int     f   = flags[c];
        const int     pos = sycl::exclusive_scan_over_group(it.get_group(), f, sycl::plus<int>());
        if (f) {
            idx[boff[it.get_group(0)] + pos] = (int32_t) c;
        }
    });
    q->memcpy(s.dcnt, &s.cnt, sizeof(int32_t)).wait();
    // 3. the mask's visible columns, once for the graph
    s.mask_g = compact_grow(q, s.mask_g, s.mask_cap, (size_t) n_rows * s.n_kv_g);
    sparse_fa_gather_mask(q, m, s.mask_g, s.idx, s.dcnt, s.n_kv_g, n_rows, s1);
    return true;
}

bool ggml_sycl_flash_attn_ext_compact(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const int on = [] { const char * e = getenv("GGML_SYCL_FA_COMPACT"); return e ? atoi(e) : 1; }();
    ggml_tensor * Q    = dst->src[0];
    ggml_tensor * K    = dst->src[1];
    ggml_tensor * V    = dst->src[2];
    ggml_tensor * mask = dst->src[3];
    static const int min_rows = [] { const char * e = getenv("GGML_SYCL_FA_COMPACT_MIN_ROWS"); return e ? atoi(e) : 256; }();
    if (!on || !Q || !K || !V || !mask || Q->ne[1] < std::max(32, min_rows) || mask->type != GGML_TYPE_F16 || K->ne[1] < 4096 ||
        mask->ne[0] != K->ne[1] || V->ne[1] != K->ne[1] || mask->ne[2] != 1 || mask->ne[3] != 1 || K->ne[3] != 1 ||
        V->ne[3] != 1 || K->ne[2] != V->ne[2] || K->nb[0] != ggml_type_size(K->type) ||
        V->nb[0] != ggml_type_size(V->type) || ggml_get_op_params_i32(dst, 4) > 0) {
        return false;
    }
    const size_t k_row = ggml_row_size(K->type, K->ne[0]);
    const size_t v_row = ggml_row_size(V->type, V->ne[0]);
    if (k_row % sizeof(uint32_t) || v_row % sizeof(uint32_t)) {
        return false;
    }
    compact_state * s = nullptr;
    if (!compact_prepare(ctx, mask, Q->ne[1], K->ne[1], s)) {
        return false;
    }
    sycl::queue *  q      = ctx.stream();
    const int64_t  n_kv_g = s->n_kv_g;
    const int64_t  n_head = K->ne[2];
    ggml_sycl_pool_alloc<uint8_t> k_alloc(ctx.pool(), (size_t) n_head * n_kv_g * k_row);
    ggml_sycl_pool_alloc<uint8_t> v_alloc(ctx.pool(), (size_t) n_head * n_kv_g * v_row);
    sparse_fa_gather_rows(q, (const uint8_t *) K->data, k_alloc.get(), s->idx, s->dcnt, k_row, K->nb[1], K->nb[2], n_kv_g, n_head);
    sparse_fa_gather_rows(q, (const uint8_t *) V->data, v_alloc.get(), s->idx, s->dcnt, v_row, V->nb[1], V->nb[2], n_kv_g, n_head);

    ggml_tensor K_g = *K;
    K_g.data = k_alloc.get(); K_g.ne[1] = n_kv_g; K_g.nb[1] = k_row; K_g.nb[2] = (size_t) n_kv_g * k_row;
    K_g.nb[3] = (size_t) n_head * n_kv_g * k_row; K_g.view_src = nullptr; K_g.view_offs = 0;
    ggml_tensor V_g = *V;
    V_g.data = v_alloc.get(); V_g.ne[1] = n_kv_g; V_g.nb[1] = v_row; V_g.nb[2] = (size_t) n_kv_g * v_row;
    V_g.nb[3] = (size_t) n_head * n_kv_g * v_row; V_g.view_src = nullptr; V_g.view_offs = 0;
    ggml_tensor M_g = *mask;
    M_g.data = s->mask_g; M_g.ne[0] = n_kv_g; M_g.nb[1] = (size_t) n_kv_g * sizeof(sycl::half);
    M_g.nb[2] = M_g.nb[1] * mask->ne[1]; M_g.nb[3] = M_g.nb[2]; M_g.view_src = nullptr; M_g.view_offs = 0;
    ggml_tensor d_g = *dst;
    d_g.src[1] = &K_g; d_g.src[2] = &V_g; d_g.src[3] = &M_g;
    ggml_sycl_flash_attn_ext_impl_public(ctx, &d_g);
    return true;
}
