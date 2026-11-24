// Decode flash attention for small query batches (generation and speculative verification) with grouped-query
// attention. Each work-group takes one KV head and one slice of the cache and serves every query row that reads that
// head (gqa_ratio heads x n_q tokens) from a single pass over its K/V, so the cache is read once per KV head instead
// of once per query head. A second kernel merges the slices.
//
//   phase 1: one work-item per cell scores it against all rows (Q in local memory, read as broadcasts)
//   phase 2: per row, the tile max, the rescale factor, the probabilities and their sum (online softmax)
//   phase 3: one work-item per output dim accumulates p * V over the tile for all rows
//
// GGML_SYCL_FA_DEC=0 disables it.

#include <sycl/sycl.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"

#include <atomic>
#include <cmath>
#include <vector>
#include <cstring>
#include <type_traits>

static constexpr int FA_DEC_WG = 128;  // work-items per group = cells per tile

template <typename T> struct fa_dec_row;

template <> struct fa_dec_row<block_q8_0> {
    static inline void load32(const char * row, int b, float * out) {
        const block_q8_0 * blk = (const block_q8_0 *) row + b;
        const float        d   = (float) blk->d;
#pragma unroll
        for (int t = 0; t < 32; ++t) {
            out[t] = d * (float) blk->qs[t];
        }
    }
    static inline float load1(const char * row, int i) {
        const block_q8_0 * blk = (const block_q8_0 *) row + i / QK8_0;
        return (float) blk->d * (float) blk->qs[i % QK8_0];
    }
};

template <> struct fa_dec_row<sycl::half> {
    static inline void load32(const char * row, int b, float * out) {
        const sycl::half * h = (const sycl::half *) row + b * 32;
#pragma unroll
        for (int t = 0; t < 32; ++t) {
            out[t] = (float) h[t];
        }
    }
    static inline float load1(const char * row, int i) { return (float) ((const sycl::half *) row)[i]; }
};

// grid: (n_head_kv * n_rg, n_split); rows r = q * gqa + g  ->  query token q, query head hkv * gqa + g.
// Each group takes NR rows (row group rg: rows rg * NR ..); more than 16 rows per group spills registers and
// SLM caps occupancy, so wide batches (MTP verify, 4 tokens x gqa 6) run as several row groups over the same cells.
template <int D, int NR, typename TK, typename TV>
static void fa_dec_partial(const char * Q, size_t nbq1, size_t nbq2, const char * K, size_t nbk1, size_t nbk2,
                           const char * V, size_t nbv1, size_t nbv2, const sycl::half * mask, size_t mask_s1,
                           float * part, sycl::float2 * meta, int n_kv, int chunk, int n_split, int n_head_kv,
                           int n_rg, int gqa, int R, float scale, dpct::queue_ptr stream) {
    constexpr int DPT = D / FA_DEC_WG;
    static_assert(D % FA_DEC_WG == 0 && D % 32 == 0, "D must be a multiple of the work-group size");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<float, 1> q_acc(sycl::range<1>(NR * D), cgh);
        sycl::local_accessor<float, 1> s_acc(sycl::range<1>(FA_DEC_WG * NR), cgh);  // [cell][row]
        sycl::local_accessor<float, 1> st_acc(sycl::range<1>(3 * NR), cgh);         // running max, sum, alpha
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_head_kv * n_rg, (size_t) n_split * FA_DEC_WG),
                              sycl::range<2>(1, FA_DEC_WG)),
            [=](sycl::nd_item<2> it) {
                const int hkv   = (int) it.get_group(0) / n_rg;
                const int r0    = (int) it.get_group(0) % n_rg * NR;  // first row of this group
                const int split = (int) it.get_group(1);
                const int tid   = (int) it.get_local_id(1);
                float *   qs    = q_acc.get_multi_ptr<sycl::access::decorated::no>().get();
                float *   ss    = s_acc.get_multi_ptr<sycl::access::decorated::no>().get();
                float *   st    = st_acc.get_multi_ptr<sycl::access::decorated::no>().get();

                for (int i = tid; i < NR * D; i += FA_DEC_WG) {
                    const int r = r0 + i / D;
                    const int d = i % D;
                    float     v = 0.0f;
                    if (r < R) {
                        const int q = r / gqa;
                        const int h = hkv * gqa + r % gqa;
                        v           = ((const float *) (Q + q * nbq1 + h * nbq2))[d];
                        if constexpr (std::is_same_v<TK, sycl::half>) {
                            v = (float) (sycl::half) v;  // as the reference: Q in the K type before the dot product
                        }
                    }
                    qs[i] = v;
                }
                if (tid < NR) {
                    st[tid]          = -INFINITY;
                    st[NR + tid]     = 0.0f;
                    st[2 * NR + tid] = 1.0f;
                }
                float acc[NR][DPT];
#pragma unroll
                for (int r = 0; r < NR; ++r) {
#pragma unroll
                    for (int j = 0; j < DPT; ++j) {
                        acc[r][j] = 0.0f;
                    }
                }
                sycl::group_barrier(it.get_group());

                const int c_begin = split * chunk;
                const int c_end   = sycl::min(c_begin + chunk, n_kv);
                const char * Kh   = K + (size_t) hkv * nbk2;
                const char * Vh   = V + (size_t) hkv * nbv2;

                for (int c0 = c_begin; c0 < c_end; c0 += FA_DEC_WG) {
                    // phase 1: scores of cell c0 + tid against every row
                    const int c = c0 + tid;
                    float     s[NR];
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        s[r] = 0.0f;
                    }
                    if (c < c_end) {
                        const char * krow = Kh + (size_t) c * nbk1;
                        for (int b = 0; b < D / 32; ++b) {
                            float kf[32];
                            fa_dec_row<TK>::load32(krow, b, kf);
#pragma unroll
                            for (int r = 0; r < NR; ++r) {
                                const float * qr = qs + r * D + b * 32;
                                float         a  = 0.0f;
#pragma unroll
                                for (int t = 0; t < 32; ++t) {
                                    a += kf[t] * qr[t];
                                }
                                s[r] += a;
                            }
                        }
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const int   rg = r0 + r;
                            const float mv = rg < R ? (float) mask[(size_t) (rg / gqa) * mask_s1 + c] : -INFINITY;
                            s[r]           = s[r] * scale + mv;
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            s[r] = -INFINITY;
                        }
                    }
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        ss[tid * NR + r] = s[r];
                    }
                    sycl::group_barrier(it.get_group());

                    // phase 2: one work-item per row (NR <= FA_DEC_WG): tile max, rescale, probabilities, sum
                    if (tid < NR) {
                        const int r     = tid;
                        float     m_old = st[r];
                        float     m_t   = -INFINITY;
                        for (int i = 0; i < FA_DEC_WG; ++i) {
                            m_t = sycl::fmax(m_t, ss[i * NR + r]);
                        }
                        const float m_new = sycl::fmax(m_old, m_t);
                        float       alpha = 1.0f;
                        float       sum   = 0.0f;
                        if (m_new != -INFINITY) {
                            alpha = m_old == -INFINITY ? 0.0f : sycl::exp(m_old - m_new);
                            for (int i = 0; i < FA_DEC_WG; ++i) {
                                const float x = ss[i * NR + r];
                                const float p = x == -INFINITY ? 0.0f : sycl::exp(x - m_new);
                                ss[i * NR + r] = p;
                                sum += p;
                            }
                        } else {
                            for (int i = 0; i < FA_DEC_WG; ++i) {
                                ss[i * NR + r] = 0.0f;
                            }
                        }
                        st[r]          = m_new;
                        st[NR + r]     = st[NR + r] * alpha + sum;
                        st[2 * NR + r] = alpha;
                    }
                    sycl::group_barrier(it.get_group());

                    // phase 3: acc = acc * alpha + sum_c p[c] * V[c]
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const float al = st[2 * NR + r];
#pragma unroll
                        for (int j = 0; j < DPT; ++j) {
                            acc[r][j] *= al;
                        }
                    }
                    const int n_c = sycl::min(FA_DEC_WG, c_end - c0);
                    for (int i = 0; i < n_c; ++i) {
                        const char * vrow = Vh + (size_t) (c0 + i) * nbv1;
                        float        vv[DPT];
#pragma unroll
                        for (int j = 0; j < DPT; ++j) {
                            vv[j] = fa_dec_row<TV>::load1(vrow, tid + j * FA_DEC_WG);
                        }
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const float p = ss[i * NR + r];
#pragma unroll
                            for (int j = 0; j < DPT; ++j) {
                                acc[r][j] += p * vv[j];
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }

                // partial results: part[hkv][split][r][D], meta[hkv][split][r] = (max, sum), n_rg * NR rows each
                const size_t base = ((size_t) hkv * n_split + split) * (n_rg * NR) + r0;
#pragma unroll
                for (int r = 0; r < NR; ++r) {
#pragma unroll
                    for (int j = 0; j < DPT; ++j) {
                        part[(base + r) * D + tid + j * FA_DEC_WG] = acc[r][j];
                    }
                }
                if (tid < NR) {
                    meta[base + tid] = sycl::float2(st[tid], st[NR + tid]);
                }
            });
    });
}

// one work-group per (row, KV head): merges the slices into dst[q][h][d]; NR = rows per slice in part/meta
template <int D>
static void fa_dec_combine(const float * part, const sycl::float2 * meta, float * dst, int n_split, int n_head_kv,
                           int NR, int gqa, int R, int n_head, dpct::queue_ptr stream) {
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_head_kv * R, D), sycl::range<2>(1, D)), [=](sycl::nd_item<2> it) {
            const int hkv = (int) it.get_group(0) / R;
            const int r   = (int) it.get_group(0) % R;
            const int d   = (int) it.get_local_id(1);
            float     m   = -INFINITY;
            for (int s = 0; s < n_split; ++s) {
                m = sycl::fmax(m, meta[((size_t) hkv * n_split + s) * NR + r].x());
            }
            float num = 0.0f;
            float den = 0.0f;
            if (m != -INFINITY) {
                for (int s = 0; s < n_split; ++s) {
                    const size_t       idx = ((size_t) hkv * n_split + s) * NR + r;
                    const sycl::float2 ms  = meta[idx];
                    if (ms.x() == -INFINITY) {
                        continue;
                    }
                    const float f = sycl::exp(ms.x() - m);
                    num += f * part[idx * D + d];
                    den += f * ms.y();
                }
            }
            const int q = r / gqa;
            const int h = hkv * gqa + r % gqa;
            dst[((size_t) q * n_head + h) * D + d] = den > 0.0f ? num / den : 0.0f;
        });
}

template <int D, int NR, typename TK, typename TV>
static void fa_dec_launch(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int R, int gqa, float scale) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv      = (int) K->ne[1];
    const int n_head_kv = (int) K->ne[2];
    const int n_head    = (int) Q->ne[2];

    // enough groups to fill the device a few times over, but no slice shorter than two tiles
    static const int split_mult = [] { const char * e = getenv("GGML_SYCL_FA_DEC_SPLIT_MULT"); return e ? atoi(e) : 4; }();
    static const int min_tiles  = [] { const char * e = getenv("GGML_SYCL_FA_DEC_MIN_TILES"); return e ? atoi(e) : 2; }();
    const int nsm      = ggml_sycl_info().devices[ctx.device].nsm;
    const int target   = split_mult * nsm;
    int       n_split  = std::max(1, (target + n_head_kv - 1) / n_head_kv);
    n_split            = std::min(n_split, std::max(1, n_kv / (min_tiles * FA_DEC_WG)));
    int       chunk    = (n_kv + n_split - 1) / n_split;
    chunk              = (chunk + FA_DEC_WG - 1) / FA_DEC_WG * FA_DEC_WG;
    n_split            = (n_kv + chunk - 1) / chunk;

    const int n_rg = (R + NR - 1) / NR;
    const int RT   = n_rg * NR;

    dpct::queue_ptr stream = ctx.stream();
    ggml_sycl_pool_alloc<float>        part(ctx.pool(), (size_t) n_head_kv * n_split * RT * D);
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool(), (size_t) n_head_kv * n_split * RT);

    fa_dec_partial<D, NR, TK, TV>((const char *) Q->data, Q->nb[1], Q->nb[2], (const char *) K->data, K->nb[1],
                                  K->nb[2], (const char *) V->data, V->nb[1], V->nb[2],
                                  (const sycl::half *) mask->data, mask->nb[1] / sizeof(sycl::half), part.get(),
                                  meta.get(), n_kv, chunk, n_split, n_head_kv, n_rg, gqa, R, scale, stream);
    fa_dec_combine<D>(part.get(), meta.get(), (float *) dst->data, n_split, n_head_kv, RT, gqa, R, n_head, stream);
}


// ---------------------------------------------------------------------------------------------------------------
// fattn-dec2 (GGML_SYCL_FA_DEC2=1; fa27-speed): D = 256, q8_0 K and V, up to 24 query rows in one pass, so MTP
// verification (4 tokens x gqa 6) reads the cache once. On the A770 the first kernel is serial in three places: its
// softmax runs one work-item per row over the whole tile, its scores load K a byte at a time and read Q from local
// memory for every multiply, and more than 16 rows re-read the cache. Here:
//   Q    quantized to int8 per 32-dim block once per work-group (scale folded in), kept in local memory
//   K    one sub-group per cell: each lane takes 16 codes of the row (one aligned 16- or 20-byte load) and does
//        4 dp4a per row, then a sub-group sum
//   p    softmax of a 64-cell tile with one sub-group per row, all lanes busy
//   V    each work-item owns 2 output dims, one 2-byte load per cell, all rows at once
static constexpr int FA2_T  = 64;   // cells per tile

// ginfo != nullptr (GGML_SYCL_FA_DEC_SEQ): the batch's tokens come in G_max token groups (a group = consecutive tokens
// of one sequence, see fa_dec2_seq_groups): ginfo[0] = number of groups, ginfo[1 + g] = first token of group g,
// ginfo[1 + G_max + g] = its token count; tiles_all then holds one live-tile list per group (stride n_live + 1, count at
// [n_live]). Work-groups of group g read only the tiles its own rows see; part/meta get a leading group index.
template <int NR, int FA2_WG, bool KQ4>
static void fa_dec2_partial(const char * Q_all, size_t nbq1, size_t nbq2, const char * K, size_t nbk1, size_t nbk2,
                            const char * V, size_t nbv1, size_t nbv2, const sycl::half * mask_all, size_t mask_s1,
                            float * part, sycl::float2 * meta, int n_kv, int chunk, int n_split, int n_head_kv,
                            const int32_t * tiles_all, int n_live,
                            int gqa, int R_all, float scale, dpct::queue_ptr stream,
                            const int32_t * ginfo = nullptr, int G_max = 1) {
    static const bool skip_masked_env = [] { const char * e = getenv("GGML_SYCL_FA_SKIP_MASKED"); return !e || atoi(e) != 0; }();
    const bool        skip_masked     = skip_masked_env;  // a kernel may not read a dynamically initialized static
    constexpr int D   = 256;
    constexpr int NB  = D / 32;
    constexpr int SG  = 16;
    constexpr int NSG = FA2_WG / SG;
    constexpr int DPT = D / FA2_WG;  // output dims per work-item: 2 or 1
    constexpr int BS  = KQ4 ? 18 : 34;  // bytes per 32-dim block: q4_0 or q8_0
    static_assert(DPT == 1 || DPT == 2);
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int, 1>   qi_acc(sycl::range<1>(NR * D / 4), cgh);  // Q codes [row][D] as int8
        sycl::local_accessor<float, 1> qd_acc(sycl::range<1>(NR * NB), cgh);    // Q block scale * softmax scale
        sycl::local_accessor<float, 1> p_acc(sycl::range<1>(FA2_T * NR), cgh);  // [cell][row] scores, then p
        sycl::local_accessor<float, 1> st_acc(sycl::range<1>(3 * NR), cgh);     // running max, sum, tile rescale
        sycl::local_accessor<int, 1>   qs_acc(sycl::range<1>(KQ4 ? NR * NB * 2 : 1), cgh);  // q4_0: Q code sums per half block
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) n_head_kv * (ginfo ? G_max : 1), (size_t) n_split * FA2_WG),
                              sycl::range<2>(1, FA2_WG)),
            [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                const int  g0    = (int) it.get_group(0);
                const int  hkv   = ginfo ? g0 % n_head_kv : g0;
                const int  grp   = ginfo ? g0 / n_head_kv : 0;
                if (ginfo && grp >= ginfo[0]) {
                    return;  // unused group slot: the whole work-group leaves before any barrier
                }
                const int          tq0   = ginfo ? ginfo[1 + grp] : 0;
                const int          R     = ginfo ? ginfo[1 + G_max + grp] * gqa : R_all;
                const int          nq    = (R + gqa - 1) / gqa;  // distinct mask rows (query tokens)
                const char *       Q     = Q_all + (size_t) tq0 * nbq1;
                const sycl::half * mask  = mask_all + (size_t) tq0 * mask_s1;
                const int32_t *    tiles = ginfo ? tiles_all + (size_t) grp * (n_live + 1) : tiles_all;
                const int  split = (int) it.get_group(1);
                const int  tid   = (int) it.get_local_id(1);
                const auto sg    = it.get_sub_group();
                const int  lane  = (int) sg.get_local_linear_id();
                const int  sgid  = (int) sg.get_group_linear_id();
                int *      qi    = qi_acc.get_multi_ptr<sycl::access::decorated::no>().get();
                float *    qd    = qd_acc.get_multi_ptr<sycl::access::decorated::no>().get();
                float *    pp    = p_acc.get_multi_ptr<sycl::access::decorated::no>().get();
                float *    st    = st_acc.get_multi_ptr<sycl::access::decorated::no>().get();
                int *      qsum  = qs_acc.get_multi_ptr<sycl::access::decorated::no>().get();

                // Q -> int8 per (row, 32-dim block): one sub-group per pair, 2 dims per lane
                for (int pr = sgid; pr < NR * NB; pr += NSG) {
                    const int r  = pr / NB;
                    const int b  = pr % NB;
                    float     v0 = 0.0f, v1 = 0.0f;
                    if (r < R) {
                        const int     q    = r / gqa;
                        const int     h    = hkv * gqa + r % gqa;
                        const float * qrow = (const float *) (Q + q * nbq1 + h * nbq2) + b * 32 + 2 * lane;
                        v0                 = qrow[0];
                        v1                 = qrow[1];
                    }
                    float amax = sycl::fmax(sycl::fabs(v0), sycl::fabs(v1));
                    amax       = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
                    const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
                    int8_t *    qb = (int8_t *) qi + r * D + b * 32 + 2 * lane;
                    qb[0]          = (int8_t) sycl::round(v0 * id);
                    qb[1]          = (int8_t) sycl::round(v1 * id);
                    if (lane == 0) {
                        qd[r * NB + b] = amax / 127.0f * scale;
                    }
                    if constexpr (KQ4) {
                        // lanes 0-7 hold dims 0-15 of the block, lanes 8-15 dims 16-31
                        const int s2 = (int) qb[0] + (int) qb[1];
                        const int lo = sycl::reduce_over_group(sg, lane < 8 ? s2 : 0, std::plus<>());
                        const int hi = sycl::reduce_over_group(sg, lane < 8 ? 0 : s2, std::plus<>());
                        if (lane == 0) {
                            qsum[(r * NB + b) * 2]     = lo;
                            qsum[(r * NB + b) * 2 + 1] = hi;
                        }
                    }
                }
                if (tid < NR) {
                    st[tid]          = -INFINITY;
                    st[NR + tid]     = 0.0f;
                    st[2 * NR + tid] = 1.0f;
                }
                float acc[NR][DPT];
#pragma unroll
                for (int r = 0; r < NR; ++r) {
#pragma unroll
                    for (int j = 0; j < DPT; ++j) {
                        acc[r][j] = 0.0f;
                    }
                }
                sycl::group_barrier(it.get_group());

                const int    c_begin = split * chunk;
                const int    c_end   = sycl::min(c_begin + chunk, n_kv);
                const char * Kh      = K + (size_t) hkv * nbk2;
                const char * Vh      = V + (size_t) hkv * nbv2;

                // phase 1 lane geometry: block kb = lane / 2, half kh = lane % 2: codes at 34 kb + 2 + 16 kh
                const int kb   = lane >> 1;
                const int koff = KQ4 ? BS * kb + 2 : 34 * kb + 2 + 16 * (lane & 1);
                const int kal  = koff & ~3;
                const bool kmis = (koff & 3) != 0;  // 2 bytes off for even blocks
                // phase 3: dims DPT * tid .. in block vb
                const int vb   = (DPT * tid) / 32;
                const int vi   = (DPT * tid) % 32;
                const int voff = KQ4 ? BS * vb + 2 + vi % 16 : 34 * vb + 2 + vi;
                const int vsh  = KQ4 && vi >= 16 ? 4 : 0;  // q4_0: high nibbles hold dims 16-31

                // tiles != nullptr: chunk counts live tiles, each work-group takes chunk entries of the list
                // the same number of tiles per work-group as the contiguous split (chunk / FA2_T), over the live list
                const int n_lv    = tiles ? tiles[n_live] : 0;
                // all tiles live: exactly the contiguous split's shares, so the result is bit-identical
                const int tpw     = !tiles ? 0 : n_lv == n_live ? chunk / FA2_T : sycl::max(1, (n_lv + n_split - 1) / n_split);
                const int t_begin = tiles ? split * tpw : 0;
                const int t_end   = tiles ? sycl::min(t_begin + tpw, n_lv) : (c_end - c_begin + FA2_T - 1) / FA2_T;
                for (int ti = t_begin; ti < t_end; ++ti) {
                    const int c0      = tiles ? tiles[ti] * FA2_T : c_begin + ti * FA2_T;
                    const int c_end_t = sycl::min(c0 + FA2_T, tiles ? n_kv : c_end);
                    if (skip_masked) {
                        // the whole work-group takes the same branch, so the barriers below stay matched
                        bool live = false;
                        for (int i = tid; i < FA2_T * nq; i += FA2_WG) {
                            const int c = c0 + i % FA2_T;
                            if (c < c_end_t && (float) mask[(size_t) (i / FA2_T) * mask_s1 + c] != -INFINITY) {
                                live = true;
                            }
                        }
                        if (!sycl::any_of_group(it.get_group(), live)) {
                            continue;
                        }
                    }
                    // phase 1: scores, one sub-group per cell
                    for (int ci = sgid; ci < FA2_T; ci += NSG) {
                        const int c = c0 + ci;
                        if (c < c_end_t) {
                            const char * krow = Kh + (size_t) c * nbk1;
                            const int *  kw   = (const int *) (krow + kal);
                            int          k4[4];
                            if (kmis) {
                                const int w0 = kw[0], w1 = kw[1], w2 = kw[2], w3 = kw[3], w4 = kw[4];
                                k4[0] = (int) (((uint32_t) w0 >> 16) | ((uint32_t) w1 << 16));
                                k4[1] = (int) (((uint32_t) w1 >> 16) | ((uint32_t) w2 << 16));
                                k4[2] = (int) (((uint32_t) w2 >> 16) | ((uint32_t) w3 << 16));
                                k4[3] = (int) (((uint32_t) w3 >> 16) | ((uint32_t) w4 << 16));
                            } else {
                                k4[0] = kw[0]; k4[1] = kw[1]; k4[2] = kw[2]; k4[3] = kw[3];
                            }
                            if constexpr (KQ4) {
#pragma unroll
                                for (int t = 0; t < 4; ++t) {
                                    k4[t] = (int) (((uint32_t) k4[t] >> (4 * (lane & 1))) & 0x0F0F0F0Fu);
                                }
                            }
                            const float dk = (float) *(const sycl::half *) (krow + BS * kb);
#pragma unroll
                            for (int r = 0; r < NR; ++r) {
                                const int * qr  = qi + (r * D + 32 * kb + 16 * (lane & 1)) / 4;
                                int         dot = ggml_sycl_dp4a(k4[0], qr[0], 0);
                                dot             = ggml_sycl_dp4a(k4[1], qr[1], dot);
                                dot             = ggml_sycl_dp4a(k4[2], qr[2], dot);
                                dot             = ggml_sycl_dp4a(k4[3], qr[3], dot);
                                if constexpr (KQ4) {
                                    dot -= 8 * qsum[(r * NB + kb) * 2 + (lane & 1)];
                                }
                                const float sc  = sycl::reduce_over_group(sg, dk * qd[r * NB + kb] * (float) dot,
                                                                          std::plus<>());
                                if (lane == r % SG) {
                                    pp[ci * NR + r] = r < R ? sc + (float) mask[(size_t) (r / gqa) * mask_s1 + c] : -INFINITY;
                                }
                            }
                        } else {
                            for (int r = lane; r < NR; r += SG) {
                                pp[ci * NR + r] = -INFINITY;
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    // phase 2: online softmax over the tile, one sub-group per row
                    for (int r = sgid; r < NR; r += NSG) {
                        float x[FA2_T / SG];
                        float mt = -INFINITY;
#pragma unroll
                        for (int j = 0; j < FA2_T / SG; ++j) {
                            x[j] = pp[(lane + SG * j) * NR + r];
                            mt   = sycl::fmax(mt, x[j]);
                        }
                        mt                = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                        const float m_old = st[r];
                        const float m_new = sycl::fmax(m_old, mt);
                        float       alpha = 1.0f;
                        float       sum   = 0.0f;
                        if (m_new != -INFINITY) {
                            alpha = m_old == -INFINITY ? 0.0f : sycl::exp(m_old - m_new);
#pragma unroll
                            for (int j = 0; j < FA2_T / SG; ++j) {
                                const float pj = x[j] == -INFINITY ? 0.0f : sycl::exp(x[j] - m_new);
                                pp[(lane + SG * j) * NR + r] = pj;
                                sum += pj;
                            }
                        } else {
#pragma unroll
                            for (int j = 0; j < FA2_T / SG; ++j) {
                                pp[(lane + SG * j) * NR + r] = 0.0f;
                            }
                        }
                        sum = sycl::reduce_over_group(sg, sum, std::plus<>());
                        if (lane == 0) {
                            st[r]          = m_new;
                            st[NR + r]     = st[NR + r] * alpha + sum;
                            st[2 * NR + r] = alpha;
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    // phase 3: acc = acc * alpha + sum over the tile of p * V
#pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const float al = st[2 * NR + r];
#pragma unroll
                        for (int j = 0; j < DPT; ++j) {
                            acc[r][j] *= al;
                        }
                    }
                    const int n_c = sycl::min(FA2_T, c_end_t - c0);
#pragma unroll 4
                    for (int ci = 0; ci < n_c; ++ci) {
                        const char *   vrow = Vh + (size_t) (c0 + ci) * nbv1;
                        const float    dv   = (float) *(const sycl::half *) (vrow + BS * vb);
                        float          vv[DPT];
                        if constexpr (KQ4) {
                            if constexpr (DPT == 2) {
                                const uint16_t u = *(const uint16_t *) (vrow + voff);
                                vv[0]            = dv * (float) ((int) ((u >> vsh) & 0xF) - 8);
                                vv[DPT - 1]      = dv * (float) ((int) ((u >> (8 + vsh)) & 0xF) - 8);
                            } else {
                                vv[0] = dv * (float) ((int) ((*(const uint8_t *) (vrow + voff) >> vsh) & 0xF) - 8);
                            }
                        } else if constexpr (DPT == 2) {
                            const uint16_t u = *(const uint16_t *) (vrow + voff);
                            vv[0]            = dv * (float) (int8_t) (u & 0xFF);
                            vv[DPT - 1]      = dv * (float) (int8_t) (u >> 8);
                        } else {
                            vv[0] = dv * (float) *(const int8_t *) (vrow + voff);
                        }
                        const float *  pc   = pp + ci * NR;
#pragma unroll
                        for (int r = 0; r < NR; ++r) {
                            const float pr = pc[r];
#pragma unroll
                            for (int j = 0; j < DPT; ++j) {
                                acc[r][j] += pr * vv[j];
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }

                const size_t base = ((size_t) (grp * n_head_kv + hkv) * n_split + split) * NR;
#pragma unroll
                for (int r = 0; r < NR; ++r) {
#pragma unroll
                    for (int j = 0; j < DPT; ++j) {
                        part[(base + r) * D + DPT * tid + j] = acc[r][j];
                    }
                }
                if (tid < NR) {
                    meta[base + tid] = sycl::float2(st[tid], st[NR + tid]);
                }
            });
    });
}

extern std::atomic<uint64_t> g_ggml_sycl_graph_epoch;  // ggml-sycl.cpp

// live 64-cell tiles of the mask over its first nq rows, listed in order on the device, count at list[cap];
// cached per graph and mask view; no host synchronisation
static const int32_t * fa_dec2_live_tiles(ggml_backend_sycl_context & ctx, const ggml_tensor * mask, int nq, int n_kv) {
    static const int on = [] { const char * e = getenv("GGML_SYCL_FA_DEC2_TILES"); return e ? atoi(e) : 1; }();
    if (!on || n_kv < 8 * FA2_T) {
        return nullptr;
    }
    struct entry { const void * ptr = nullptr; uint64_t epoch = ~0ull; int nq = 0, n_kv = 0; int32_t * list = nullptr;
                   uint8_t * flags = nullptr; size_t cap = 0; };
    static entry   cache[GGML_SYCL_MAX_DEVICES][4];
    static int     next[GGML_SYCL_MAX_DEVICES] = {};
    const uint64_t epoch = g_ggml_sycl_graph_epoch.load(std::memory_order_relaxed);
    for (auto & c : cache[ctx.device]) {
        if (c.ptr == mask->data && c.epoch == epoch && c.nq == nq && c.n_kv == n_kv) {
            return c.list;
        }
    }
    entry &       c  = cache[ctx.device][next[ctx.device]++ % 4];
    sycl::queue * q  = ctx.stream();
    const int     nt = (n_kv + FA2_T - 1) / FA2_T;
    if ((size_t) nt + 1 > c.cap) {
        if (c.list) {
            q->wait();
            sycl::free(c.list, *q);
            sycl::free(c.flags, *q);
        }
        c.cap   = (size_t) nt + nt / 4 + 1;
        c.list  = sycl::malloc_device<int32_t>(c.cap + 1, *q);
        c.flags = sycl::malloc_device<uint8_t>(c.cap, *q);
    }
    const sycl::half * m     = (const sycl::half *) mask->data;
    const size_t       s1    = mask->nb[1] / sizeof(sycl::half);
    uint8_t *          flags = c.flags;
    int32_t *          list  = c.list;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nt * FA2_T), sycl::range<1>(FA2_T)), [=](sycl::nd_item<1> it) {
        const int col = (int) it.get_global_id(0);
        bool      vis = false;
        if (col < n_kv) {
            for (int r = 0; r < nq && !vis; ++r) {
                vis = (float) m[(size_t) r * s1 + col] != -INFINITY;
            }
        }
        const bool any = sycl::any_of_group(it.get_group(), vis);
        if (it.get_local_id(0) == 0) {
            flags[it.get_group(0)] = any ? 1 : 0;
        }
    });
    // ordered compaction in one work-group; the count goes after the list
    constexpr int CW = 1024;
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>(CW), sycl::range<1>(CW)), [=](sycl::nd_item<1> it) {
        const int tid  = (int) it.get_local_id(0);
        int       base = 0;
        for (int t0 = 0; t0 < nt; t0 += CW) {
            const int t   = t0 + tid;
            const int f   = t < nt ? flags[t] : 0;
            const int pos = sycl::exclusive_scan_over_group(it.get_group(), f, sycl::plus<int>());
            if (f) {
                list[base + pos] = t;
            }
            base += sycl::reduce_over_group(it.get_group(), f, sycl::plus<int>());
        }
        if (tid == 0) {
            list[nt] = base;
        }
    });
    c.ptr = mask->data; c.epoch = epoch; c.nq = nq; c.n_kv = n_kv;
    return c.list;
}

template <int NR, int WGS, bool KQ4>
static void fa_dec2_launch(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int R, int gqa, float scale) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv      = (int) K->ne[1];
    const int n_head_kv = (int) K->ne[2];
    const int n_head    = (int) Q->ne[2];

    // work-groups per KV head in units of the core count: A770, 27B shapes: 16 best for one token, 8 for 2-4 (MTP)
    static const int split_env  = [] { const char * e = getenv("GGML_SYCL_FA_DEC2_SPLIT_MULT"); return e ? atoi(e) : 0; }();
    const int        split_mult = split_env > 0 ? split_env : (NR <= 8 ? 16 : 8);
    const int nsm     = ggml_sycl_info().devices[ctx.device].nsm;
    int       n_split = std::max(1, (split_mult * nsm + n_head_kv - 1) / n_head_kv);
    n_split           = std::min(n_split, std::max(1, n_kv / (2 * FA2_T)));
    int chunk         = (n_kv + n_split - 1) / n_split;
    chunk             = (chunk + FA2_T - 1) / FA2_T * FA2_T;
    n_split           = (n_kv + chunk - 1) / chunk;
    // a unified pool with other slots' cells: the work-groups share the live tiles (count read on the device)
    const int32_t * tiles  = fa_dec2_live_tiles(ctx, mask, (R + gqa - 1) / gqa, n_kv);
    const int       n_live = (n_kv + FA2_T - 1) / FA2_T;  // the list's length slot (count at tiles[n_live])

    dpct::queue_ptr stream = ctx.stream();
    ggml_sycl_pool_alloc<float>        part(ctx.pool(), (size_t) n_head_kv * n_split * NR * 256);
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool(), (size_t) n_head_kv * n_split * NR);

    fa_dec2_partial<NR, WGS, KQ4>((const char *) Q->data, Q->nb[1], Q->nb[2], (const char *) K->data, K->nb[1], K->nb[2],
                        (const char *) V->data, V->nb[1], V->nb[2], (const sycl::half *) mask->data,
                        mask->nb[1] / sizeof(sycl::half), part.get(), meta.get(), n_kv, chunk, n_split, n_head_kv, tiles, n_live,
                        gqa, R, scale, stream);
    fa_dec_combine<256>(part.get(), meta.get(), (float *) dst->data, n_split, n_head_kv, NR, gqa, R, n_head, stream);
}

// ---------------------------------------------------------------------------------------------------------------
// GGML_SYCL_FA_DEC_SEQ (arc/attn-seq-cells, off by default): sequence-aware passes for decode batches of several slots.
// With --kv-unified, a batch of two generating slots (2 x (1 + 3) tokens, gqa 6 = 48 rows) ran as fixed passes of
// 32 / gqa = 5 tokens: the first pass held slot A's 4 tokens and slot B's first, so it read the live tiles of both
// conversations (A + B), and the second read B again. Here the batch's tokens are grouped on the device from the mask:
// consecutive tokens whose mask rows differ in at most `diff` 64-cell tiles (the tokens of one sequence: each adds one
// cell) stay together, up to tpc tokens; a group reads only the tiles its own rows see. Results of unmasked cells are
// computed exactly as before; only which tiles a pass visits (and so how they are split across work-groups) changes.
// The grouping is a pure scheduling choice: a wrong grouping costs time, never correctness (every row keeps its mask).
static constexpr int FA_SEQ_MAX_TOK = 64;

struct fa_seq_groups {
    const int32_t * ginfo;   // [0] = groups, [1 + g] = first token, [1 + G_max + g] = tokens
    const int32_t * tokmap;  // per token: group << 8 | token index within the group
    const int32_t * lists;   // per group: live tiles, stride nt + 1, count at [nt]
};

static fa_seq_groups fa_dec2_seq_groups(ggml_backend_sycl_context & ctx, const ggml_tensor * mask, int ntok, int n_kv,
                                        int tpc, int G_max, int diff) {
    struct entry { const void * ptr = nullptr; uint64_t epoch = ~0ull; int ntok = 0, n_kv = 0, tpc = 0, G_max = 0;
                   int32_t * buf = nullptr; uint32_t * rm = nullptr; size_t cap = 0, rcap = 0; };
    static entry   cache[GGML_SYCL_MAX_DEVICES][4];
    static int     next[GGML_SYCL_MAX_DEVICES] = {};
    const uint64_t epoch = g_ggml_sycl_graph_epoch.load(std::memory_order_relaxed);
    const int      nt    = (n_kv + FA2_T - 1) / FA2_T;
    const size_t   hdr   = 1 + 2 * (size_t) G_max + FA_SEQ_MAX_TOK;
    for (auto & c : cache[ctx.device]) {
        if (c.ptr == mask->data && c.epoch == epoch && c.ntok == ntok && c.n_kv == n_kv && c.tpc == tpc && c.G_max == G_max) {
            return { c.buf, c.buf + 1 + 2 * G_max, c.buf + hdr };
        }
    }
    entry &       c    = cache[ctx.device][next[ctx.device]++ % 4];
    sycl::queue * q    = ctx.stream();
    const size_t  need = hdr + (size_t) G_max * (nt + 1);
    if (need > c.cap || (size_t) 2 * nt > c.rcap) {
        if (c.buf) {
            q->wait();
            sycl::free(c.buf, *q);
            sycl::free(c.rm, *q);
        }
        c.cap  = need + need / 4;
        c.rcap = (size_t) 2 * nt + nt / 2 + 2;
        c.buf  = sycl::malloc_device<int32_t>(c.cap, *q);
        c.rm   = sycl::malloc_device<uint32_t>(c.rcap, *q);
    }
    const sycl::half * m      = (const sycl::half *) mask->data;
    const size_t       s1     = mask->nb[1] / sizeof(sycl::half);
    uint32_t *         rm     = c.rm;
    int32_t *          ginfo  = c.buf;
    int32_t *          tokmap = c.buf + 1 + 2 * G_max;
    int32_t *          lists  = c.buf + hdr;
    // per 64-cell tile: the bit set of the token rows that see a cell of it (two 32-bit words)
    q->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) nt * FA2_T), sycl::range<1>(FA2_T)), [=](sycl::nd_item<1> it) {
        const int col = (int) it.get_global_id(0);
        uint32_t  lo = 0, hi = 0;
        if (col < n_kv) {
            for (int r = 0; r < ntok; ++r) {
                if ((float) m[(size_t) r * s1 + col] != -INFINITY) {
                    if (r < 32) { lo |= 1u << r; } else { hi |= 1u << (r - 32); }
                }
            }
        }
        lo = sycl::reduce_over_group(it.get_group(), lo, sycl::bit_or<uint32_t>());
        hi = sycl::reduce_over_group(it.get_group(), hi, sycl::bit_or<uint32_t>());
        if (it.get_local_id(0) == 0) {
            rm[2 * it.get_group(0)]     = lo;
            rm[2 * it.get_group(0) + 1] = hi;
        }
    });
    // one work-group: tiles where consecutive rows differ, the groups, then one ordered live list per group
    constexpr int CW = 1024;
    q->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<int, 1> sd(sycl::range<1>(FA_SEQ_MAX_TOK), cgh);
        sycl::local_accessor<int, 1> sq(sycl::range<1>(FA_SEQ_MAX_TOK + 2), cgh);
        cgh.parallel_for(sycl::nd_range<1>(sycl::range<1>(CW), sycl::range<1>(CW)), [=](sycl::nd_item<1> it) {
            const int tid = (int) it.get_local_id(0);
            int *     sdp = sd.get_multi_ptr<sycl::access::decorated::no>().get();
            int *     sqp = sq.get_multi_ptr<sycl::access::decorated::no>().get();
            for (int r = 1; r < ntok; ++r) {
                int cnt = 0;
                for (int t = tid; t < nt; t += CW) {
                    const uint64_t b = (uint64_t) rm[2 * t] | ((uint64_t) rm[2 * t + 1] << 32);
                    cnt += (int) (((b >> r) ^ (b >> (r - 1))) & 1u);
                }
                cnt = sycl::reduce_over_group(it.get_group(), cnt, sycl::plus<int>());
                if (tid == 0) {
                    sdp[r] = cnt;
                }
            }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                int ng = 0, size = 0;
                for (int r = 0; r < ntok; ++r) {
                    if (r == 0 || sdp[r] > diff || size == tpc) {
                        sqp[ng++] = r;
                        size      = 0;
                    }
                    ++size;
                }
                if (ng > G_max) {  // more sequence runs than the launch has room for: fixed passes of tpc tokens
                    ng = 0;
                    for (int r = 0; r < ntok; r += tpc) {
                        sqp[ng++] = r;
                    }
                }
                sqp[ng]                 = ntok;
                sqp[FA_SEQ_MAX_TOK + 1] = ng;
                ginfo[0]                = ng;
                for (int g = 0; g < G_max; ++g) {
                    ginfo[1 + g]         = g < ng ? sqp[g] : 0;
                    ginfo[1 + G_max + g] = g < ng ? sqp[g + 1] - sqp[g] : 0;
                }
                for (int g = 0; g < ng; ++g) {
                    for (int r = sqp[g]; r < sqp[g + 1]; ++r) {
                        tokmap[r] = (g << 8) | (r - sqp[g]);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
            const int ng = sqp[FA_SEQ_MAX_TOK + 1];
            for (int g = 0; g < ng; ++g) {
                const int      r0   = sqp[g], r1 = sqp[g + 1];
                const uint64_t gb   = (r1 - r0 >= 64 ? ~0ull : ((1ull << (r1 - r0)) - 1)) << r0;
                int32_t *      lg   = lists + (size_t) g * (nt + 1);
                int            base = 0;
                for (int t0 = 0; t0 < nt; t0 += CW) {
                    const int t = t0 + tid;
                    int       f = 0;
                    if (t < nt) {
                        const uint64_t b = (uint64_t) rm[2 * t] | ((uint64_t) rm[2 * t + 1] << 32);
                        f                = (b & gb) != 0;
                    }
                    const int pos = sycl::exclusive_scan_over_group(it.get_group(), f, sycl::plus<int>());
                    if (f) {
                        lg[base + pos] = t;
                    }
                    base += sycl::reduce_over_group(it.get_group(), f, sycl::plus<int>());
                }
                if (tid == 0) {
                    lg[nt] = base;
                }
            }
        });
    });
    c.ptr = mask->data; c.epoch = epoch; c.ntok = ntok; c.n_kv = n_kv; c.tpc = tpc; c.G_max = G_max;
    return { ginfo, tokmap, lists };
}

// fa_dec_combine for the grouped layout: row r = token q, head g of KV head hkv is local row (q - first) * gqa + g of
// its group's slices; the merge arithmetic is fa_dec_combine's
template <int D>
static void fa_dec_combine_seq(const float * part, const sycl::float2 * meta, float * dst, int n_split, int n_head_kv,
                               int NR, int gqa, int R, int n_head, const int32_t * tokmap, dpct::queue_ptr stream) {
    stream->parallel_for(
        sycl::nd_range<2>(sycl::range<2>((size_t) n_head_kv * R, D), sycl::range<2>(1, D)), [=](sycl::nd_item<2> it) {
            const int    hkv = (int) it.get_group(0) / R;
            const int    r   = (int) it.get_group(0) % R;
            const int    d   = (int) it.get_local_id(1);
            const int    q   = r / gqa;
            const int    tm  = tokmap[q];
            const int    lr  = (tm & 255) * gqa + r % gqa;
            const size_t gb  = (size_t) ((tm >> 8) * n_head_kv + hkv) * n_split;
            float        m   = -INFINITY;
            for (int s = 0; s < n_split; ++s) {
                m = sycl::fmax(m, meta[(gb + s) * NR + lr].x());
            }
            float num = 0.0f;
            float den = 0.0f;
            if (m != -INFINITY) {
                for (int s = 0; s < n_split; ++s) {
                    const size_t       idx = (gb + s) * NR + lr;
                    const sycl::float2 ms  = meta[idx];
                    if (ms.x() == -INFINITY) {
                        continue;
                    }
                    const float f = sycl::exp(ms.x() - m);
                    num += f * part[idx * D + d];
                    den += f * ms.y();
                }
            }
            const int h = hkv * gqa + r % gqa;
            dst[((size_t) q * n_head + h) * D + d] = den > 0.0f ? num / den : 0.0f;
        });
}

template <int NR, int WGS, bool KQ4>
static void fa_dec2_launch_seq(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int ntok, int gqa, float scale,
                               int tpc, int G_max, int diff) {
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int n_kv      = (int) K->ne[1];
    const int n_head_kv = (int) K->ne[2];
    const int n_head    = (int) Q->ne[2];

    // the work-group split of fa_dec2_launch for NR rows
    static const int split_env  = [] { const char * e = getenv("GGML_SYCL_FA_DEC2_SPLIT_MULT"); return e ? atoi(e) : 0; }();
    const int        split_mult = split_env > 0 ? split_env : (NR <= 8 ? 16 : 8);
    const int nsm     = ggml_sycl_info().devices[ctx.device].nsm;
    int       n_split = std::max(1, (split_mult * nsm + n_head_kv - 1) / n_head_kv);
    n_split           = std::min(n_split, std::max(1, n_kv / (2 * FA2_T)));
    int chunk         = (n_kv + n_split - 1) / n_split;
    chunk             = (chunk + FA2_T - 1) / FA2_T * FA2_T;
    n_split           = (n_kv + chunk - 1) / chunk;
    const int nt      = (n_kv + FA2_T - 1) / FA2_T;

    const fa_seq_groups sg = fa_dec2_seq_groups(ctx, mask, ntok, n_kv, tpc, G_max, diff);

    dpct::queue_ptr stream = ctx.stream();
    ggml_sycl_pool_alloc<float>        part(ctx.pool(), (size_t) G_max * n_head_kv * n_split * NR * 256);
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool(), (size_t) G_max * n_head_kv * n_split * NR);

    fa_dec2_partial<NR, WGS, KQ4>((const char *) Q->data, Q->nb[1], Q->nb[2], (const char *) K->data, K->nb[1], K->nb[2],
                        (const char *) V->data, V->nb[1], V->nb[2], (const sycl::half *) mask->data,
                        mask->nb[1] / sizeof(sycl::half), part.get(), meta.get(), n_kv, chunk, n_split, n_head_kv,
                        sg.lists, nt, gqa, ntok * gqa, scale, stream, sg.ginfo, G_max);
    fa_dec_combine_seq<256>(part.get(), meta.get(), (float *) dst->data, n_split, n_head_kv, NR, gqa, ntok * gqa, n_head,
                            sg.tokmap, stream);
}

// sequence-aware decode attention; false = not taken (the caller goes on with the other paths)
template <bool KQ4>
static bool fa_dec2_seq_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int ntok, int gqa, float scale, int tpc_env) {
    static const int extra = [] { const char * e = getenv("GGML_SYCL_FA_DEC_SEQ_EXTRA"); return e ? atoi(e) : 1; }();
    static const int diff  = [] { const char * e = getenv("GGML_SYCL_FA_DEC_SEQ_DIFF"); return e ? atoi(e) : 2; }();
    const int tpc = tpc_env > 0 ? std::min(tpc_env, 32 / gqa) : 32 / gqa;
    if (tpc < 1 || ntok < 2 || ntok > FA_SEQ_MAX_TOK) {
        return false;
    }
    const int G_max = std::min(ntok, (ntok + tpc - 1) / tpc + std::max(0, extra));
    const int rows  = std::min(ntok, tpc) * gqa;
    if (rows <= 8) {
        fa_dec2_launch_seq<8, 128, KQ4>(ctx, dst, ntok, gqa, scale, tpc, G_max, diff);
    } else if (rows <= 16) {
        fa_dec2_launch_seq<16, 256, KQ4>(ctx, dst, ntok, gqa, scale, tpc, G_max, diff);
    } else if (rows <= 24) {
        fa_dec2_launch_seq<24, 256, KQ4>(ctx, dst, ntok, gqa, scale, tpc, G_max, diff);
    } else {
        fa_dec2_launch_seq<32, 256, KQ4>(ctx, dst, ntok, gqa, scale, tpc, G_max, diff);
    }
    return true;
}

template <bool KQ4>
static bool fa_dec2_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int R, int gqa, float scale) {
    if (R <= 8) {
        fa_dec2_launch<8, 128, KQ4>(ctx, dst, R, gqa, scale);
    } else if (R <= 16) {
        fa_dec2_launch<16, 256, KQ4>(ctx, dst, R, gqa, scale);
    } else if (R <= 24) {
        fa_dec2_launch<24, 256, KQ4>(ctx, dst, R, gqa, scale);
    } else if (R <= 32) {
        fa_dec2_launch<32, 256, KQ4>(ctx, dst, R, gqa, scale);  // gqa 8 x 4 tokens (Qwen3.6-35B-A3B MTP verify)
    } else {
        return false;
    }
    return true;
}

template <int D, typename TK, typename TV>
static bool fa_dec_dispatch_nr(ggml_backend_sycl_context & ctx, ggml_tensor * dst, int R, int gqa, float scale) {
    if (R <= 8) {
        fa_dec_launch<D, 8, TK, TV>(ctx, dst, R, gqa, scale);
    } else if (R <= 32) {
        fa_dec_launch<D, 16, TK, TV>(ctx, dst, R, gqa, scale);  // R > 16: two row groups
    } else {
        return false;
    }
    return true;
}

bool ggml_sycl_flash_attn_ext_dec(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    static const int enabled = [] {
        const char * e = getenv("GGML_SYCL_FA_DEC");
        return e ? atoi(e) : 1;
    }();
    static const int min_kv = [] {
        const char * e = getenv("GGML_SYCL_FA_DEC_MIN_KV");
        return e ? atoi(e) : 512;
    }();
    if (!enabled) {
        return false;
    }
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    float scale, max_bias, softcap;
    memcpy(&scale, (const float *) dst->op_params + 0, sizeof(float));
    memcpy(&max_bias, (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&softcap, (const float *) dst->op_params + 2, sizeof(float));

    if (Q->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || mask == nullptr || mask->type != GGML_TYPE_F16 ||
        sinks != nullptr || max_bias != 0.0f || softcap != 0.0f) {
        return false;
    }
    const int D = (int) Q->ne[0];
    if (K->ne[0] != D || V->ne[0] != D || (D != 128 && D != 256)) {
        return false;
    }
    if (Q->ne[3] != 1 || K->ne[3] != 1 || V->ne[3] != 1 || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    static const int dec2 = [] { const char * e = getenv("GGML_SYCL_FA_DEC2"); return e ? atoi(e) : 0; }();
    // q4_0 K/V: dec2 only (D = 256)
    const bool q4 = K->type == GGML_TYPE_Q4_0 && dec2 && D == 256;
    if (K->type != V->type || (K->type != GGML_TYPE_Q8_0 && K->type != GGML_TYPE_F16 && !q4)) {
        return false;
    }
    if (K->ne[1] < min_kv || K->ne[1] > INT32_MAX || V->ne[1] != K->ne[1] || mask->ne[0] < K->ne[1] ||
        mask->ne[1] < Q->ne[1]) {
        return false;
    }
    if (Q->nb[0] != sizeof(float) || K->nb[0] != ggml_type_size(K->type) || V->nb[0] != ggml_type_size(V->type) ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    if (Q->ne[2] % K->ne[2] != 0) {
        return false;
    }
    const int gqa = (int) (Q->ne[2] / K->ne[2]);
    const int R   = (int) Q->ne[1] * gqa;
    // GGML_SYCL_FA_DEC_SEQ: 1 = sequence-aware passes for batches of > 32 rows (several slots), 2 = also for 2+ token
    // batches of <= 32 rows (e.g. two slots with one token each); 0 (default) = the fixed passes below
    static const int seq_mode = [] { const char * e = getenv("GGML_SYCL_FA_DEC_SEQ"); return e ? atoi(e) : 0; }();
    if (seq_mode > 0 && dec2 && D == 256 && (K->type == GGML_TYPE_Q8_0 || q4) && (R > 32 || seq_mode >= 2) &&
        Q->ne[1] >= 2 && Q->ne[1] <= FA_SEQ_MAX_TOK && K->ne[1] >= 8 * FA2_T && dst->ne[1] == Q->ne[2] &&
        dst->ne[2] == Q->ne[1]) {
        static const int tpc_env   = [] { const char * e = getenv("GGML_SYCL_FA_DEC_CHUNK_TPC"); return e ? atoi(e) : 0; }();
        static const int chunk_tok = [] { const char * e = getenv("GGML_SYCL_FA_DEC_CHUNK_TOK"); return e ? atoi(e) : 64; }();
        if (R <= 32 || Q->ne[1] <= chunk_tok) {
            const bool ok = q4 ? fa_dec2_seq_dispatch<true>(ctx, dst, (int) Q->ne[1], gqa, scale, tpc_env)
                               : fa_dec2_seq_dispatch<false>(ctx, dst, (int) Q->ne[1], gqa, scale, tpc_env);
            if (ok) {
                return true;
            }
        }
    }
    if (R > 32) {
        static const int chunk_tok = [] { const char * e = getenv("GGML_SYCL_FA_DEC_CHUNK_TOK"); return e ? atoi(e) : 64; }();
        // tokens per dec2 pass; GGML_SYCL_FA_DEC_CHUNK_TPC (default 32 / gqa): 4 lines groups up with MTP verifies of
        // 1 + 3 tokens per slot, so a group rarely holds two slots tokens (and reads both slots cells)
        static const int tpc_env = [] { const char * e = getenv("GGML_SYCL_FA_DEC_CHUNK_TPC"); return e ? atoi(e) : 0; }();
        const int tpc = tpc_env > 0 ? std::min(tpc_env, 32 / gqa) : 32 / gqa;
        if (!dec2 || D != 256 || tpc < 1 || Q->ne[1] > chunk_tok || (K->type != GGML_TYPE_Q8_0 && !q4) ||
            dst->ne[1] != Q->ne[2] || dst->ne[2] != Q->ne[1]) {
            return false;
        }
        for (int64_t t0 = 0; t0 < Q->ne[1]; t0 += tpc) {
            const int   nt = (int) std::min<int64_t>(tpc, Q->ne[1] - t0);
            ggml_tensor q2 = *Q;
            q2.ne[1]       = nt;
            q2.data        = (char *) Q->data + t0 * Q->nb[1];
            ggml_tensor m2 = *mask;
            m2.ne[1]       = nt;
            m2.data        = (char *) mask->data + t0 * mask->nb[1];
            ggml_tensor d2 = *dst;
            d2.ne[2]       = nt;
            d2.data        = (char *) dst->data + t0 * dst->nb[2];
            d2.src[0]      = &q2;
            d2.src[3]      = &m2;
            const bool ok  = q4 ? fa_dec2_dispatch<true>(ctx, &d2, nt * gqa, gqa, scale)
                                : fa_dec2_dispatch<false>(ctx, &d2, nt * gqa, gqa, scale);
            GGML_ASSERT(ok);
        }
        return true;
    }

    if (q4) {
        return fa_dec2_dispatch<true>(ctx, dst, R, gqa, scale);
    }
    if (dec2 && K->type == GGML_TYPE_Q8_0 && D == 256 && R <= 32 && fa_dec2_dispatch<false>(ctx, dst, R, gqa, scale)) {
        return true;
    }
    if (K->type == GGML_TYPE_Q8_0) {
        return D == 256 ? fa_dec_dispatch_nr<256, block_q8_0, block_q8_0>(ctx, dst, R, gqa, scale)
                        : fa_dec_dispatch_nr<128, block_q8_0, block_q8_0>(ctx, dst, R, gqa, scale);
    }
    return D == 256 ? fa_dec_dispatch_nr<256, sycl::half, sycl::half>(ctx, dst, R, gqa, scale)
                    : fa_dec_dispatch_nr<128, sycl::half, sycl::half>(ctx, dst, R, gqa, scale);
}
