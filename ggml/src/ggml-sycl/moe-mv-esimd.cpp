#include "moe-mv-esimd.hpp"

#include <algorithm>

#ifdef GGML_SYCL_DMMV_HAS_ESIMD

#include "esimd.hpp"
#include "layout.hpp"

using namespace sycl::ext::intel::esimd;

// One launch for all types. A format struct describes the blocks of a type, one of the two row loops below multiplies a
// row with the activation, and GLU selects between w * y and swiglu(w * y, w_up * y).
//
// Fields of a format:
//   reordered  the layout it reads: the per-expert reorder (layout.hpp) or the canonical blocks. The types that are
//              reordered have a format for both: weights in a view are not reordered (MoE cache)
//   unit       values of the smallest step
//   bytes      bytes of a unit in the canonical layout
//   steps      units per loop step, largest first. Some are smaller for canonical blocks, to not spill on Xe-HPG
// A unit is addressed as (p, nb, ib): reordered, p is the expert slice, nb its units and ib the unit in the slice;
// canonical, p is the row and ib the unit in the row.

static constexpr int MOE_MV_WG    = 32;
static constexpr int MOE_MV_MAX_Y = 16384; // activation values that fit the SLM of the int8 kernels

template <int... N> struct moe_mv_steps {};

// SLM blocks are 16-byte aligned. With the tag the block functions also compile for GPUs without LSC (Xe-LP).
using moe_mv_slm_aligned = overaligned_tag<16>;

ESIMD_INLINE float moe_mv_swiglu(float g, float u, const float limit) {
    g = g > limit ? limit : g;
    u = u > limit ? limit : u < -limit ? -limit : u;
    return g / (1.0f + sycl::exp(-g)) * u;
}

//
// int8 activation: dp4a against 4 weight codes a lane, then scale and min of each group of values
//
// Further fields of a format:
//   group      values per scale, 16 or 32
//   offset     subtracted from every code
//   has_min    decode() also gives a min per group, added to every value of it
//   grid_words dwords of the codebook that is staged in SLM, grid() is its address
//

// SLM: [codebook] [activation scales] [sum of the int8 values per 16] [int8 activation]
// There is a scale per 32 values. It is stored twice for units of 64 values, whose scales would not be 16-byte aligned.
template <int GRID_WORDS, int UNIT> struct moe_mv_slm {
    static constexpr int      nd   = UNIT == 64 ? 2 : 1;
    static constexpr uint32_t yd   = GRID_WORDS * sizeof(uint32_t);
    static constexpr uint32_t ys   = yd + MOE_MV_MAX_Y / 32 * nd * sizeof(float);
    static constexpr uint32_t yq   = ys + MOE_MV_MAX_Y / 16 * sizeof(int32_t);
    static constexpr uint32_t size = yq + MOE_MV_MAX_Y;
};

template <typename SLM> ESIMD_INLINE void moe_mv_quantize_y(const float * y, const int n, const int tid) {
    for (int j = tid; j < n / 32; j += MOE_MV_WG) {
        simd<float, 32>   v    = block_load<float, 32>(y + j * 32);
        const float       amax = hmax<float>(abs(v));
        const float       id   = amax > 0.0f ? 127.0f / amax : 0.0f;
        simd<int32_t, 32> q    = convert<int32_t>(rnde<float, 32>(v * id));
        simd<int32_t, 16> q0   = q.select<16, 1>(0);
        simd<int32_t, 16> q1   = q.select<16, 1>(16);
        simd<int32_t, 2>  s;
        s[0] = reduce<int32_t>(q0, std::plus<>{});
        s[1] = reduce<int32_t>(q1, std::plus<>{});
        slm_block_store<int8_t, 32>(SLM::yq + j * 32, convert<int8_t>(q), moe_mv_slm_aligned{});
        for (int i = 0; i < SLM::nd; ++i) {
            slm_scalar_store<float>(SLM::yd + (j * SLM::nd + i) * sizeof(float), amax / 127.0f);
        }
        slm_block_store<int32_t, 2>(SLM::ys + j * 2 * sizeof(int32_t), s, element_aligned_tag{});
    }
}

ESIMD_INLINE void moe_mv_stage_grid(const uint32_t * grid, const int n_words, const int tid) {
    for (int i = tid * 16; i < n_words; i += MOE_MV_WG * 16) {
        slm_block_store<uint32_t, 16>(i * sizeof(uint32_t), block_load<uint32_t, 16>(grid + i), moe_mv_slm_aligned{});
    }
}

template <int NG, int N> ESIMD_INLINE simd<int32_t, NG> moe_mv_pair_sums(simd<int32_t, N> v) {
    if constexpr (N == NG) {
        return v;
    } else {
        simd<int32_t, N / 2> h = v.template select<N / 2, 2>(0) + v.template select<N / 2, 2>(1);
        return moe_mv_pair_sums<NG, N / 2>(h);
    }
}

template <typename F, bool GLU> struct moe_mv_int8 {
    static constexpr int R        = GLU ? 1 : 4;
    using SLM                     = moe_mv_slm<F::grid_words, F::unit>;
    static constexpr int slm_size = SLM::size;

    static ESIMD_INLINE void prologue(const ggml_sycl_moe_mv & mv, int tid) {
        if constexpr (F::grid_words > 0) {
            moe_mv_stage_grid(F::grid(), F::grid_words, tid);
        }
        moe_mv_quantize_y<SLM>(mv.y, mv.n_y * mv.ncols, tid);
    }

    template <int N> struct act {
        static constexpr int ng = F::unit * N / F::group;
        simd<int32_t, F::unit * N / 4> q;
        simd<float, ng>                d;
        simd<float, ng>                s; // sums, only for formats with an offset or a min
    };

    template <int N> static ESIMD_INLINE void load_act(const int u, act<N> & y) {
        constexpr int n32 = F::unit * N / 32;
        y.q = slm_block_load<int32_t, F::unit * N / 4>(SLM::yq + u * F::unit, moe_mv_slm_aligned{});
        constexpr int nd = SLM::nd;
        simd<float, n32 * nd> d = slm_block_load<float, n32 * nd>(SLM::yd + u * F::unit / 32 * nd * sizeof(float), moe_mv_slm_aligned{});
        y.d = d.template replicate_vs_w_hs<n32, nd, 32 / F::group, 0>(0);
        if constexpr (F::offset != 0.0f || F::has_min) {
            simd<int32_t, 2 * n32> s = slm_block_load<int32_t, 2 * n32>(SLM::ys + u * F::unit / 16 * sizeof(int32_t), moe_mv_slm_aligned{});
            y.s = convert<float>(moe_mv_pair_sums<act<N>::ng, 2 * n32>(s));
        }
    }

    template <int N> static ESIMD_INLINE float dot(const uint8_t * p, size_t nb, size_t ib, act<N> & y) {
        constexpr int NL = F::unit * N / 4;
        constexpr int NG = act<N>::ng;
        simd<uint32_t, NL> w;
        simd<float, NG>    sc;
        simd<float, NG>    mn;
        F::template decode<N>(p, nb, ib, w, sc, mn);
        simd<int32_t, NL> l = dp4a<int32_t, int32_t, int32_t, int32_t, NL>(simd<int32_t, NL>(0), y.q, w.template bit_cast_view<int32_t>());
        simd<float, NG>   s = convert<float>(moe_mv_pair_sums<NG, NL>(l));
        if constexpr (F::offset != 0.0f) {
            s -= y.s * F::offset;
        }
        s *= sc;
        if constexpr (F::has_min) {
            s += y.s * mn;
        }
        s *= y.d;
        return reduce<float>(s, std::plus<>{});
    }

    template <int N, int... REST>
    static ESIMD_INLINE void walk(moe_mv_steps<N, REST...>, const uint8_t * pg, const uint8_t * pu, size_t nb, size_t ib, int yu, int n, int u, float & g, float & v) {
        for (; u + N <= n; u += N) {
            act<N> y;
            load_act<N>(yu + u, y);
            g += dot<N>(pg, nb, ib + u, y);
            if constexpr (GLU) {
                v += dot<N>(pu, nb, ib + u, y);
            }
        }
        if constexpr (sizeof...(REST) > 0) {
            walk(moe_mv_steps<REST...>{}, pg, pu, nb, ib, yu, n, u, g, v);
        }
    }

    static ESIMD_INLINE void rows(const ggml_sycl_moe_mv & mv, size_t w_off, int iy, int row0, int nr, float * dst) {
        const int n = mv.ncols / F::unit;
        for (int r = 0; r < nr; ++r) {
            const size_t    row = row0 + r;
            const size_t    off = w_off + (F::reordered ? 0 : row * n * F::bytes);
            const size_t    ib  = F::reordered ? row * n : 0;
            const uint8_t * pg  = (const uint8_t *) mv.w + off;
            const uint8_t * pu  = (const uint8_t *) mv.w_up + off;
            float g = 0.0f;
            float v = 0.0f;
            walk(typename F::steps{}, pg, pu, (size_t) mv.nrows * n, ib, iy * n, n, 0, g, v);
            dst[r] = GLU ? moe_mv_swiglu(g, v, mv.glu_limit) : g;
        }
    }
};

//
// f32 activation
//
// F::mac() multiplies N units with their activation values and adds the products to the 16 lanes of acc
//

template <typename F, bool GLU> struct moe_mv_f32 {
    static constexpr int R        = GLU ? 1 : 2;
    static constexpr int slm_size = 0;

    template <int N, int... REST>
    static ESIMD_INLINE void walk(moe_mv_steps<N, REST...>, const uint8_t * pg, const uint8_t * pu, size_t nb, size_t ib, const float * y, int n, int u, simd<float, 16> & g, simd<float, 16> & v) {
        for (; u + N <= n; u += N) {
            simd<float, F::unit * N> yv = block_load<float, F::unit * N>(y + u * F::unit);
            F::template mac<N>(pg, nb, ib + u, yv, g);
            if constexpr (GLU) {
                F::template mac<N>(pu, nb, ib + u, yv, v);
            }
        }
        if constexpr (sizeof...(REST) > 0) {
            walk(moe_mv_steps<REST...>{}, pg, pu, nb, ib, y, n, u, g, v);
        }
    }

    static ESIMD_INLINE void rows(const ggml_sycl_moe_mv & mv, size_t w_off, int iy, int row0, int nr, float * dst) {
        const int     n = mv.ncols / F::unit;
        const float * y = mv.y + (size_t) iy * mv.ncols;
        for (int r = 0; r < nr; ++r) {
            const size_t    row = row0 + r;
            const size_t    off = w_off + (F::reordered ? 0 : row * n * F::bytes);
            const size_t    ib  = F::reordered ? row * n : 0;
            const uint8_t * pg  = (const uint8_t *) mv.w + off;
            const uint8_t * pu  = (const uint8_t *) mv.w_up + off;
            simd<float, 16> g = 0.0f;
            simd<float, 16> v = 0.0f;
            walk(typename F::steps{}, pg, pu, (size_t) mv.nrows * n, ib, y, n, 0, g, v);
            const float gs = reduce<float>(g, std::plus<>{});
            dst[r] = GLU ? moe_mv_swiglu(gs, reduce<float>(v, std::plus<>{}), mv.glu_limit) : gs;
        }
    }
};

// Walks the (expert, R rows) units of one token with one thread per hardware thread slot: each thread takes every
// n_threads-th unit, so there is one launch wave and no barrier in the main loop.
template <typename K> static void moe_mv_launch(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream) {
    // 8 thread slots per compute unit
    const int n_wg = std::max(1, (int) stream->get_device().get_info<sycl::info::device::max_compute_units>() * 8 / MOE_MV_WG);

    stream->parallel_for(
        sycl::nd_range<1>((size_t) n_wg * MOE_MV_WG, MOE_MV_WG),
        [=](sycl::nd_item<1> it) [[intel::sycl_explicit_simd]] {
            if constexpr (K::slm_size > 0) {
                slm_init<K::slm_size>();
                K::prologue(mv, it.get_local_id(0));
                barrier();
            }
            constexpr int R         = K::R;
            const int     n_units   = (mv.nrows + R - 1) / R;
            const int     total     = mv.n_used * n_units;
            const int     n_threads = it.get_global_range(0);
            for (int u = it.get_global_id(0); u < total; u += n_threads) {
                const int     e    = u / n_units;
                const int     row0 = (u - e * n_units) * R;
                const int32_t id   = mv.ids[e];
                float *       dst  = (float *) ((char *) mv.dst + (size_t) e * mv.dst_stride) + row0;
                const int     nr   = std::min(R, mv.nrows - row0);
                if (id < 0) { // skipped slot
                    for (int r = 0; r < nr; ++r) {
                        dst[r] = 0.0f;
                    }
                    continue;
                }
                K::rows(mv, (size_t) id * mv.expert_stride, mv.n_y == 1 ? 0 : e, row0, nr, dst);
            }
        });
}

//
// block decoders
//

// spread the 4 low bits of each lane to the lowest bit of its 4 bytes
template <int N> ESIMD_INLINE simd<uint32_t, N> moe_mv_spread_bits(simd<uint32_t, N> b) {
    return ((b & 0xfu) * 0x00204081u) & 0x01010101u;
}

// N bytes of a canonical row, whose blocks may start at 2 mod 4
template <int N> ESIMD_INLINE simd<uint8_t, N> moe_mv_load_bytes(const uint8_t * p) {
    simd<uint8_t, N> r;
    if ((uintptr_t) p & 2) {
        constexpr int NW = (N + 2 + 3) / 4;
        simd<uint32_t, NW> t = block_load<uint32_t, NW>((const uint32_t *) (p - 2), element_aligned_tag{});
        r = t.template bit_cast_view<uint8_t>().template select<N, 1>(2);
    } else {
        constexpr int NW = (N + 3) / 4;
        simd<uint32_t, NW> t = block_load<uint32_t, NW>((const uint32_t *) p, element_aligned_tag{});
        r = t.template bit_cast_view<uint8_t>().template select<N, 1>(0);
    }
    return r;
}

// bytes a block of the stream that starts with field F of layout.hpp: the field and the ones that join it
template <typename B, int F> constexpr int moe_mv_stream_size() {
    using L = ggml_sycl_layout<B>;
    int n = L::seg[F].size;
    for (int f = F + 1; f < L::N && L::seg[f].join; ++f) {
        n += L::seg[f].size;
    }
    return n;
}

// NU units of U blocks, read from either layout. nb and ib count units.
template <typename B, int U, int NU, bool REORDERED> struct moe_mv_blocks {
    using L                = ggml_sycl_layout<B>;
    static constexpr int N = U * NU;

    const uint8_t * p;
    size_t          nb;
    size_t          ib;
    simd<uint8_t, REORDERED ? 1 : N * (int) sizeof(B)> raw;

    ESIMD_INLINE moe_mv_blocks(const uint8_t * p, size_t nb, size_t ib) : p(p), nb(nb * U), ib(ib * U) {
        if constexpr (!REORDERED) {
            const uint8_t * src = p + this->ib * sizeof(B);
            if constexpr (U * sizeof(B) % 4 == 0) {
                raw.template bit_cast_view<uint32_t>() =
                    block_load<uint32_t, N * sizeof(B) / 4>((const uint32_t *) src, element_aligned_tag{});
            } else {
                raw = moe_mv_load_bytes<N * sizeof(B)>(src);
            }
        }
    }

    // the stream that starts with field F, of all N blocks
    template <int F, typename T = uint8_t> ESIMD_INLINE simd<T, moe_mv_stream_size<B, F>() * N / sizeof(T)> get() {
        constexpr int S = moe_mv_stream_size<B, F>();
        simd<uint8_t, S * N> v;
        if constexpr (REORDERED) {
            constexpr int   off = offset<F>();
            const uint8_t * src = p + nb * off + ib * S;
            // the start of a stream of 2-byte units is only 2-byte aligned
            using W = std::conditional_t<S * U % 4 == 0, uint32_t, uint16_t>;
            v.template bit_cast_view<W>() = block_load<W, S * N / sizeof(W)>((const W *) src, element_aligned_tag{});
        } else {
            copy_field<F, 0>(v);
        }
        return v.template bit_cast_view<T>();
    }

  private:
    template <int F> static constexpr int offset() {
        int n = 0;
        for (int f = 0; f < F; ++f) {
            n += L::seg[f].size;
        }
        return n;
    }

    template <int F, int AT, int S> ESIMD_INLINE void copy_field(simd<uint8_t, S> & v) {
        constexpr int aos  = L::seg[F].aos;
        constexpr int size = L::seg[F].size;
#pragma unroll
        for (int k = 0; k < N; ++k) {
            v.template select<size, 1>(k * (S / N) + AT) = raw.template select<size, 1>(k * (int) sizeof(B) + aos);
        }
        if constexpr (AT + size < S / N) {
            copy_field<F + 1, AT + size>(v);
        }
    }
};

struct moe_mv_format {
    static constexpr bool  reordered  = false;
    static constexpr int   bytes      = 0;
    static constexpr int   group      = 32;
    static constexpr float offset     = 0.0f;
    static constexpr bool  has_min    = false;
    static constexpr int   grid_words = 0;
    static const uint32_t * grid() { return nullptr; }
};

// q4_0, q4_1, q5_0, q5_1: 2 blocks of 32 values a unit
template <typename B> struct moe_mv_q45 : moe_mv_format {
    static constexpr bool  is_q5     = std::is_same_v<B, block_q5_0> || std::is_same_v<B, block_q5_1>;
    static constexpr bool  has_min   = std::is_same_v<B, block_q4_1> || std::is_same_v<B, block_q5_1>;
    static constexpr float offset    = has_min ? 0.0f : is_q5 ? 16.0f : 8.0f;
    static constexpr int   unit      = 64;
    static constexpr int   bytes     = 2 * sizeof(B);
    using steps                      = moe_mv_steps<10, 4, 2, 1>;

    template <int NU, int N = 2 * NU>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t, size_t ib, simd<uint32_t, 8 * N> & w, simd<float, N> & sc, simd<float, N> & mn) {
        constexpr int BS = sizeof(B);
        constexpr int QH = has_min ? 4 : 2;
        constexpr int QS = QH + (is_q5 ? 4 : 0);
        simd<uint32_t, BS * N / 4> raw = block_load<uint32_t, BS * N / 4>((const uint32_t *) (p + ib * bytes), element_aligned_tag{});
        auto rb = raw.template bit_cast_view<uint8_t>();
        auto rh = raw.template bit_cast_view<sycl::half>();
        simd<uint8_t, 16 * N> qs;
#pragma unroll
        for (int s = 0; s < N; ++s) {
            qs.template select<16, 1>(16 * s) = rb.template select<16, 1>(s * BS + QS);
        }
        simd<sycl::half, N> dh = rh.template select<N, BS / 2>(0);
        sc = dh;
        if constexpr (has_min) {
            simd<sycl::half, N> mh = rh.template select<N, BS / 2>(1);
            mn = mh;
        }
        auto w2 = w.template bit_cast_view<uint32_t, N, 8>();
        auto q2 = qs.template bit_cast_view<uint32_t, N, 4>();
        w2.template select<N, 1, 4, 1>(0, 0) = q2 & 0x0f0f0f0fu;
        w2.template select<N, 1, 4, 1>(0, 4) = (q2 >> 4) & 0x0f0f0f0fu;
        if constexpr (is_q5) {
            simd<uint8_t, 4 * N> qh;
#pragma unroll
            for (int s = 0; s < N; ++s) {
                qh.template select<4, 1>(4 * s) = rb.template select<4, 1>(s * BS + QH);
            }
            const simd<uint32_t, 8 * N> lane(0, 1);
            simd<uint32_t, N>           hw = qh.template bit_cast_view<uint32_t>();
            simd<uint32_t, 8 * N>       h  = hw.template replicate_vs_w_hs<N, 1, 8, 0>(0);
            w |= moe_mv_spread_bits<8 * N>(h >> ((lane & 7) * 4)) << 4;
        }
    }
};

// q2_0: one block of 64 values a unit
struct moe_mv_q2_0 : moe_mv_format {
    static constexpr float offset    = 1.0f;
    static constexpr int   unit      = 64;
    static constexpr int   bytes     = sizeof(block_q2_0);
    using steps                      = moe_mv_steps<10, 4, 2, 1>;

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t, size_t ib, simd<uint32_t, 16 * N> & w, simd<float, 2 * N> & sc, simd<float, 2 * N> &) {
        constexpr int BS = sizeof(block_q2_0);
        simd<uint8_t, bytes * N> raw = moe_mv_load_bytes<bytes * N>(p + ib * bytes);
        auto rh = raw.template bit_cast_view<sycl::half>();
        simd<uint32_t, 16 * N> x;
#pragma unroll
        for (int s = 0; s < N; ++s) {
            x.template select<16, 1>(16 * s) = raw.template select<16, 1>(s * BS + 2);
            const sycl::half ds = rh[s * BS / 2];
            const float      df = ds;
            sc.template select<2, 1>(2 * s) = df;
        }
        w = (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
    }
};

// q1_0: one block of 128 sign bits a unit
struct moe_mv_q1_0 : moe_mv_format {
    static constexpr int unit  = QK1_0;
    static constexpr int bytes = sizeof(block_q1_0);
    using steps                = moe_mv_steps<4, 2, 1>;

    template <int N> static ESIMD_INLINE void mac(const uint8_t * p, size_t, size_t ib, simd<float, 128 * N> & y, simd<float, 16> & acc) {
        simd<uint8_t, bytes * N> raw = moe_mv_load_bytes<bytes * N>(p + ib * bytes);
        auto rw = raw.template bit_cast_view<uint16_t>();
        auto rh = raw.template bit_cast_view<sycl::half>();
        auto yb = y.template bit_cast_view<uint32_t>();
        const simd<uint32_t, 16> shift(31, -1);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<float, 16> t = 0.0f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                // a cleared bit is -d: flip the sign of y
                const uint32_t       neg = ~(uint32_t) rw[k * bytes / 2 + 1 + s];
                simd<uint32_t, 16>   m   = (simd<uint32_t, 16>(neg) << shift) & 0x80000000u;
                simd<uint32_t, 16>   v   = yb.template select<16, 1>(128 * k + 16 * s) ^ m;
                t += v.template bit_cast_view<float>();
            }
            const sycl::half dh = rh[k * bytes / 2];
            const float      d  = dh;
            acc += t * d;
        }
    }
};

// E2M1 codes, 4 to a lane: twice the value plus 12
template <int N> ESIMD_INLINE simd<uint32_t, N> moe_mv_e2m1(simd<uint32_t, N> c) {
    simd<uint32_t, N> b0 = c & 0x01010101u;
    simd<uint32_t, N> b1 = (c >> 1) & 0x01010101u;
    simd<uint32_t, N> b2 = (c >> 2) & 0x01010101u;
    simd<uint32_t, N> h0 = b0 & b2;
    simd<uint32_t, N> h1 = b1 & b2;
    // 0 1 2 3 4 6 8 12
    simd<uint32_t, N> v  = (c & 0x07070707u) + h0 + (h1 << 1) + ((h0 & h1) << 1);
    simd<uint32_t, N> m  = ((c >> 3) & 0x01010101u) * 0xffu;
    return v + 0x0c0c0c0cu - ((v & m) << 1);
}

// mxfp4: 2 blocks of 32 values a unit
template <bool REORDERED> struct moe_mv_mxfp4 : moe_mv_format {
    static constexpr float offset    = 12.0f;
    static constexpr bool  reordered = REORDERED;
    static constexpr int   unit      = 64;
    static constexpr int   bytes     = 2 * sizeof(block_mxfp4);
    using steps                      = moe_mv_steps<10, 4, 2, 1>;

    template <int NU, int N = 2 * NU>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 8 * N> & w, simd<float, N> & sc, simd<float, N> &) {
        using L = ggml_sycl_layout<block_mxfp4>;
        moe_mv_blocks<block_mxfp4, 2, NU, REORDERED> b(p, nb, ib);
        simd<uint32_t, 4 * N> q = b.template get<L::QS, uint32_t>();
        simd<uint32_t, N>     e = b.template get<L::E>();
        auto w2 = w.template bit_cast_view<uint32_t, N, 8>();
        auto q2 = q.template bit_cast_view<uint32_t, N, 4>();
        w2.template select<N, 1, 4, 1>(0, 0) = q2 & 0x0f0f0f0fu;
        w2.template select<N, 1, 4, 1>(0, 4) = (q2 >> 4) & 0x0f0f0f0fu;
        w = moe_mv_e2m1<8 * N>(w);
        // GGML_E8M0_TO_FP32_HALF
        simd<uint32_t, N> bits = e << 23;
        bits.merge(0x00400000u, e == 0);
        simd<float, N> f = bits.template bit_cast_view<float>();
        sc = f * 0.5f;
    }
};

// q2_K: [qs 64] [scales and mins 16] [d, dmin 4] per block
template <bool REORDERED> struct moe_mv_q2_k : moe_mv_format {
    static constexpr bool reordered = REORDERED;
    static constexpr int  bytes     = sizeof(block_q2_K);
    static constexpr int  group     = 16;
    static constexpr bool has_min   = true;
    static constexpr int  unit      = QK_K;
    using steps                     = moe_mv_steps<4, 2, 1>;

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 16 * N> & sc, simd<float, 16 * N> & mn) {
        using L = ggml_sycl_layout<block_q2_K>;
        moe_mv_blocks<block_q2_K, 1, N, REORDERED> b(p, nb, ib);
        simd<uint32_t, 16 * N> q  = b.template get<L::QS, uint32_t>();
        simd<uint32_t, 16 * N> s  = b.template get<L::SC>();
        simd<float, 2 * N>     dm = b.template get<L::DM, sycl::half>();
        sc = s & 0xfu;
        mn = s >> 4;
#pragma unroll
        for (int k = 0; k < N; ++k) {
            const float d = dm[2 * k];
            const float m = dm[2 * k + 1];
            sc.template select<16, 1>(16 * k) *= d;
            mn.template select<16, 1>(16 * k) *= -m;
        }
#pragma unroll
        for (int h = 0; h < 2 * N; ++h) {
            simd<uint32_t, 8> qh = q.template select<8, 1>(8 * h);
#pragma unroll
            for (int s4 = 0; s4 < 4; ++s4) {
                w.template select<8, 1>(32 * h + 8 * s4) = (qh >> (2 * s4)) & 0x03030303u;
            }
        }
    }
};

// in two halves: more than 32 lanes need LSC, which Xe-LP does not have
ESIMD_INLINE simd<uint32_t, 64> moe_mv_slm_gather64(simd<uint32_t, 64> off) {
    simd<uint32_t, 64> r;
    r.select<32, 1>(0)  = slm_gather<uint32_t, 32>(off.select<32, 1>(0).read());
    r.select<32, 1>(32) = slm_gather<uint32_t, 32>(off.select<32, 1>(32).read());
    return r;
}

// negate the bytes of each 4-byte lane whose bit is set in sgn (4 bits per lane), the bytes are 1..127
template <int N> ESIMD_INLINE simd<uint32_t, N> moe_mv_apply_signs(simd<uint32_t, N> grid, simd<uint32_t, N> sgn) {
    simd<uint32_t, N> m = moe_mv_spread_bits<N>(sgn);
    return (grid ^ (m * 0xffu)) + m;
}

// The 8 signs of an 8-value grid entry from their 7-bit field, the 8th is the parity of the 7 bits.
template <int N> ESIMD_INLINE simd<uint32_t, N> moe_mv_signs7(simd<uint32_t, N> s7) {
    return s7 | ((cbit(s7) & 1u) << 7);
}

// 64 lanes from 32 8-value grid entries and their sign bytes
ESIMD_INLINE simd<uint32_t, 64> moe_mv_grid8(simd<uint32_t, 32> idx, simd<uint32_t, 32> sgn) {
    const simd<uint32_t, 64> half4 = (simd<uint32_t, 64>(0, 1) & 1) * 4;
    simd<uint32_t, 64> off = idx.replicate_vs_w_hs<32, 1, 2, 0>(0);
    simd<uint32_t, 64> sg  = sgn.replicate_vs_w_hs<32, 1, 2, 0>(0);
    off = off * (uint32_t) sizeof(uint64_t) + half4;
    return moe_mv_apply_signs<64>(moe_mv_slm_gather64(off), sg >> half4);
}

// iq3_s: [qs 64] [qh 8] [signs 32] [d, scales 6] per block
template <bool REORDERED> struct moe_mv_iq3_s : moe_mv_format {
    static constexpr bool reordered  = REORDERED;
    static constexpr int  bytes      = sizeof(block_iq3_s);
    static constexpr int  grid_words = 512;
    static constexpr int  unit       = QK_K;
    using steps                      = std::conditional_t<REORDERED, moe_mv_steps<4, 2, 1>, moe_mv_steps<3, 2, 1>>;
    static const uint32_t * grid() { return iq3s_grid; }

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 8 * N> & sc, simd<float, 8 * N> &) {
        using L = ggml_sycl_layout<block_iq3_s>;
        moe_mv_blocks<block_iq3_s, 1, N, REORDERED> b(p, nb, ib);
        simd<uint8_t, 64 * N> qs   = b.template get<L::QS>();
        simd<uint8_t, 8 * N>  qh   = b.template get<L::QH>();
        simd<uint8_t, 32 * N> sg   = b.template get<L::SG>();
        simd<uint16_t, 3 * N> meta = b.template get<L::D, uint16_t>();
        const simd<uint32_t, 64> lane(0, 1);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<uint32_t, 64> qh64 = qh.template replicate_vs_w_hs<8, 1, 8, 0>(8 * k);
            simd<uint32_t, 64> idx  = qs.template select<64, 1>(64 * k);
            idx |= ((qh64 >> (lane & 7)) & 1u) << 8;
            simd<uint32_t, 64> off  = idx * (uint32_t) sizeof(uint32_t);
            simd<uint32_t, 64> sgn  = sg.template replicate_vs_w_hs<32, 1, 2, 0>(32 * k);
            w.template select<64, 1>(64 * k) = moe_mv_apply_signs<64>(moe_mv_slm_gather64(off), sgn >> ((lane & 1) * 4));

            const sycl::half dh = meta.template bit_cast_view<sycl::half>()[3 * k];
            const float      d  = dh;
            simd<uint16_t, 2> s16 = meta.template select<2, 1>(3 * k + 1);
            simd<uint32_t, 4> s4  = s16.template bit_cast_view<uint8_t>();
            simd<float, 4>    lo  = s4 & 0xfu;
            simd<float, 4>    hi  = s4 >> 4;
            sc.template select<4, 2>(8 * k)     = (lo * 2.0f + 1.0f) * d;
            sc.template select<4, 2>(8 * k + 1) = (hi * 2.0f + 1.0f) * d;
        }
    }
};

// iq3_xxs: [qs 64, scales and signs 32] [d 2] per block
template <bool REORDERED> struct moe_mv_iq3_xxs : moe_mv_format {
    static constexpr bool reordered  = REORDERED;
    static constexpr int  bytes      = sizeof(block_iq3_xxs);
    static constexpr int  grid_words = 256;
    static constexpr int  unit       = QK_K;
    using steps                      = std::conditional_t<REORDERED, moe_mv_steps<4, 2, 1>, moe_mv_steps<3, 2, 1>>;
    static const uint32_t * grid() { return iq3xxs_grid; }

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 8 * N> & sc, simd<float, 8 * N> &) {
        using L = ggml_sycl_layout<block_iq3_xxs>;
        moe_mv_blocks<block_iq3_xxs, 1, N, REORDERED> b(p, nb, ib);
        simd<uint8_t, 96 * N> q = b.template get<L::QS>();
        simd<float, N>        d = b.template get<L::D, sycl::half>();
        const simd<uint32_t, 64> lane(0, 1);
        const simd<uint32_t, 64> shift7 = ((lane & 7) >> 1) * 7;
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<uint32_t, 64> idx = q.template select<64, 1>(96 * k);
            simd<uint32_t, 64> off = idx * (uint32_t) sizeof(uint32_t);
            simd<uint8_t, 32>  sb  = q.template select<32, 1>(96 * k + 64);
            simd<uint32_t, 8>  aux = sb.template bit_cast_view<uint32_t>();
            simd<float, 8>     s4f = aux >> 28;
            const float        dk  = d[k];
            sc.template select<8, 1>(8 * k) = (s4f + 0.5f) * (0.5f * dk);

            simd<uint32_t, 64> aux64 = aux.template replicate_vs_w_hs<8, 1, 8, 0>(0);
            simd<uint32_t, 64> sgn   = moe_mv_signs7<64>((aux64 >> shift7) & 127u);
            w.template select<64, 1>(64 * k) = moe_mv_apply_signs<64>(moe_mv_slm_gather64(off), sgn >> ((lane & 1) * 4));
        }
    }
};

// iq2_xxs: [4 grid indices, scale and signs 8] * 8 [d 2] per block
template <bool REORDERED> struct moe_mv_iq2_xxs : moe_mv_format {
    static constexpr bool reordered  = REORDERED;
    static constexpr int  bytes      = sizeof(block_iq2_xxs);
    static constexpr int  grid_words = 512;
    static constexpr int  unit       = QK_K;
    using steps                      = std::conditional_t<REORDERED, moe_mv_steps<4, 2, 1>, moe_mv_steps<3, 2, 1>>;
    static const uint32_t * grid() { return (const uint32_t *) iq2xxs_grid; }

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 8 * N> & sc, simd<float, 8 * N> &) {
        using L = ggml_sycl_layout<block_iq2_xxs>;
        moe_mv_blocks<block_iq2_xxs, 1, N, REORDERED> b(p, nb, ib);
        simd<uint32_t, 16 * N> q = b.template get<L::QS, uint32_t>();
        simd<float, N>         d = b.template get<L::D, sycl::half>();
        const simd<uint32_t, 32> lane(0, 1);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<uint32_t, 8>  iw  = q.template select<8, 2>(16 * k);
            simd<uint32_t, 8>  aux = q.template select<8, 2>(16 * k + 1);
            simd<uint32_t, 32> idx = iw.template bit_cast_view<uint8_t>();
            simd<uint32_t, 32> a32 = aux.template replicate_vs_w_hs<8, 1, 4, 0>(0);
            w.template select<64, 1>(64 * k) = moe_mv_grid8(idx, moe_mv_signs7<32>((a32 >> ((lane & 3) * 7)) & 127u));
            simd<float, 8> s4f = aux >> 28;
            const float    dk  = d[k];
            sc.template select<8, 1>(8 * k) = (s4f + 0.5f) * (0.25f * dk);
        }
    }
};

// iq2_xs: [grid index and signs 2] * 32 [scales 8] [d 2] per block
template <bool REORDERED> struct moe_mv_iq2_xs : moe_mv_format {
    static constexpr bool reordered  = REORDERED;
    static constexpr int  bytes      = sizeof(block_iq2_xs);
    static constexpr int  group      = 16;
    static constexpr int  grid_words = 1024;
    static constexpr int  unit       = QK_K;
    using steps                      = moe_mv_steps<4, 2, 1>;
    static const uint32_t * grid() { return (const uint32_t *) iq2xs_grid; }

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 16 * N> & sc, simd<float, 16 * N> &) {
        using L = ggml_sycl_layout<block_iq2_xs>;
        moe_mv_blocks<block_iq2_xs, 1, N, REORDERED> b(p, nb, ib);
        simd<uint32_t, 16 * N> q  = b.template get<L::QS, uint32_t>();
        simd<uint32_t, 2 * N>  sw = b.template get<L::SC, uint32_t>();
        simd<float, N>         d  = b.template get<L::D, sycl::half>();
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<uint32_t, 32> e = q.template bit_cast_view<uint16_t>().template select<32, 1>(32 * k);
            w.template select<64, 1>(64 * k) = moe_mv_grid8(e & 511u, moe_mv_signs7<32>(e >> 9));
            simd<uint32_t, 8> s8 = sw.template bit_cast_view<uint8_t>().template select<8, 1>(8 * k);
            simd<float, 8>    lf = s8 & 0xfu;
            simd<float, 8>    hf = s8 >> 4;
            const float       dk = d[k];
            sc.template select<8, 2>(16 * k)     = (lf + 0.5f) * (0.25f * dk);
            sc.template select<8, 2>(16 * k + 1) = (hf + 0.5f) * (0.25f * dk);
        }
    }
};

// iq2_s: [qs 32, signs 32] [qh 8] [scales 8] [d 2] per block
template <bool REORDERED> struct moe_mv_iq2_s : moe_mv_format {
    static constexpr bool reordered  = REORDERED;
    static constexpr int  bytes      = sizeof(block_iq2_s);
    static constexpr int  group      = 16;
    static constexpr int  grid_words = 2048;
    static constexpr int  unit       = QK_K;
    using steps                      = moe_mv_steps<4, 2, 1>;
    static const uint32_t * grid() { return (const uint32_t *) iq2s_grid; }

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t nb, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 16 * N> & sc, simd<float, 16 * N> &) {
        using L = ggml_sycl_layout<block_iq2_s>;
        moe_mv_blocks<block_iq2_s, 1, N, REORDERED> b(p, nb, ib);
        simd<uint8_t, 64 * N> qs = b.template get<L::QS>();
        simd<uint8_t, 8 * N>  qh = b.template get<L::QH>();
        simd<uint8_t, 8 * N>  sb = b.template get<L::SC>();
        simd<float, N>        d  = b.template get<L::D, sycl::half>();
        const simd<uint32_t, 32> lane(0, 1);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<uint32_t, 32> lo   = qs.template select<32, 1>(64 * k);
            simd<uint32_t, 32> sgn  = qs.template select<32, 1>(64 * k + 32);
            simd<uint32_t, 32> qh32 = qh.template replicate_vs_w_hs<8, 1, 4, 0>(8 * k);
            w.template select<64, 1>(64 * k) = moe_mv_grid8(lo | (((qh32 >> ((lane & 3) * 2)) & 3u) << 8), sgn);
            simd<uint32_t, 8> s8 = sb.template select<8, 1>(8 * k);
            simd<float, 8>    lf = s8 & 0xfu;
            simd<float, 8>    hf = s8 >> 4;
            const float       dk = d[k];
            sc.template select<8, 2>(16 * k)     = (lf + 0.5f) * (0.25f * dk);
            sc.template select<8, 2>(16 * k + 1) = (hf + 0.5f) * (0.25f * dk);
        }
    }
};

// iq1_s and iq1_m weights are scale * (g +- 1/8) with g in -1..1: the codes are 8 * (g + 1) + 1 +- 1
ESIMD_INLINE simd<uint32_t, 64> moe_mv_iq1_codes(simd<uint32_t, 32> idx, simd<uint32_t, 32> neg) {
    const simd<uint32_t, 64> half4 = (simd<uint32_t, 64>(0, 1) & 1) * 4;
    simd<uint32_t, 32> g   = slm_gather<uint32_t, 32>(idx * (uint32_t) sizeof(uint32_t));
    simd<uint32_t, 64> g64 = g.replicate_vs_w_hs<32, 1, 2, 0>(0);
    simd<uint32_t, 32> add = (neg ^ 1u) * 0x02020202u;
    simd<uint32_t, 64> a64 = add.replicate_vs_w_hs<32, 1, 2, 0>(0);
    return (((g64 >> half4) & 0x0f0f0f0fu) << 3) + a64;
}

struct moe_mv_iq1 : moe_mv_format {
    static constexpr float offset     = 9.0f;
    static constexpr int   grid_words = NGRID_IQ1S;
    static constexpr int   unit       = QK_K;
    using steps                       = moe_mv_steps<4, 2, 1>;
    static const uint32_t * grid() { return iq1s_grid_gpu; }
};

// iq1_s: [d 2] [qs 32] [3 high index bits per entry, scale and sign of the delta 2] * 8
struct moe_mv_iq1_s : moe_mv_iq1 {
    static constexpr int bytes = sizeof(block_iq1_s);

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 8 * N> & sc, simd<float, 8 * N> &) {
        simd<uint8_t, bytes * N> raw = moe_mv_load_bytes<bytes * N>(p + ib * bytes);
        const simd<uint32_t, 32> lane(0, 1);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<uint32_t, 32> lo  = raw.template select<32, 1>(k * bytes + 2);
            simd<uint32_t, 8>  qh  = raw.template bit_cast_view<uint16_t>().template select<8, 1>((k * bytes + 34) / 2);
            simd<uint32_t, 32> h32 = qh.template replicate_vs_w_hs<8, 1, 4, 0>(0);
            w.template select<64, 1>(64 * k) = moe_mv_iq1_codes(lo | (((h32 >> ((lane & 3) * 3)) & 7u) << 8), h32 >> 15);
            const sycl::half dh = raw.template bit_cast_view<sycl::half>()[k * bytes / 2];
            const float      d  = dh;
            simd<float, 8>   s  = ((qh >> 12) & 7u) * 2u + 1u;
            sc.template select<8, 1>(8 * k) = s * (0.125f * d);
        }
    }
};

// iq1_m: [qs 32] [3 high index bits and the sign of the delta, 4 bits per entry] * 32 [3-bit scales, d 8]
struct moe_mv_iq1_m : moe_mv_iq1 {
    static constexpr int group = 16;
    static constexpr int bytes = sizeof(block_iq1_m);

    template <int N>
    static ESIMD_INLINE void decode(const uint8_t * p, size_t, size_t ib, simd<uint32_t, 64 * N> & w, simd<float, 16 * N> & sc, simd<float, 16 * N> &) {
        simd<uint32_t, bytes * N / 4> rw = block_load<uint32_t, bytes * N / 4>((const uint32_t *) (p + ib * bytes), element_aligned_tag{});
        auto raw = rw.template bit_cast_view<uint8_t>();
        const simd<uint32_t, 32> lane(0, 1);
#pragma unroll
        for (int k = 0; k < N; ++k) {
            simd<uint32_t, 32> lo  = raw.template select<32, 1>(k * bytes);
            simd<uint8_t, 16>  qh  = raw.template select<16, 1>(k * bytes + 32);
            simd<uint32_t, 32> h32 = qh.template replicate_vs_w_hs<16, 1, 2, 0>(0);
            h32 = (h32 >> ((lane & 1) * 4)) & 0xfu;
            w.template select<64, 1>(64 * k) = moe_mv_iq1_codes(lo | ((h32 & 7u) << 8), h32 >> 3);
            simd<uint32_t, 4>  s16 = rw.template bit_cast_view<uint16_t>().template select<4, 1>((k * bytes + 48) / 2);
            simd<uint32_t, 4>  top = (s16 >> 12) << (simd<uint32_t, 4>(0, 1) * 4);
            simd<uint16_t, 1>  db  = (uint16_t) reduce<uint32_t>(top, std::plus<>{});
            const sycl::half   dh  = db.template bit_cast_view<sycl::half>()[0];
            const float        d   = dh;
            simd<uint32_t, 16> s   = s16.template replicate_vs_w_hs<4, 1, 4, 0>(0);
            simd<float, 16>    sf  = ((s >> ((simd<uint32_t, 16>(0, 1) & 3) * 3)) & 7u) * 2u + 1u;
            sc.template select<16, 1>(16 * k) = sf * (0.125f * d);
        }
    }
};

// iq4_nl code to value: a polynomial fit, exact after rounding
template <int N> ESIMD_INLINE simd<float, N> moe_mv_iq4_values(simd<uint16_t, N> n) {
    using h = sycl::half;
    simd<h, N> x = n;
    x -= h(7.5f);
    simd<h, N> p = h(1.447913936e-04f);
    p = p * x + h(1.084357675e-03f);
    p = p * x + h(6.978526453e-02f);
    p = p * x + h(-1.134981564e-01f);
    p = p * x + h(1.161644985e+01f);
    p = p * x + h(-4.417674999e+00f);
    simd<float, N> pf = p;
    return rnde<float, N>(pf);
}

// iq4_nl: 2 blocks of 32 values a unit
struct moe_mv_iq4_nl : moe_mv_format {
    static constexpr int unit  = 64;
    static constexpr int bytes = 2 * sizeof(block_iq4_nl);
    using steps                = moe_mv_steps<10, 4, 2, 1>;

    template <int NU> static ESIMD_INLINE void mac(const uint8_t * p, size_t, size_t ib, simd<float, 64 * NU> & y, simd<float, 16> & acc) {
        constexpr int BS = sizeof(block_iq4_nl);
        constexpr int N  = 2 * NU;
        simd<uint32_t, N * BS / 4> raw = block_load<uint32_t, N * BS / 4>((const uint32_t *) (p + ib * bytes), element_aligned_tag{});
        auto rb = raw.template bit_cast_view<uint8_t>();
        auto rh = raw.template bit_cast_view<sycl::half>();
        simd<uint16_t, 16 * N> q;
        simd<sycl::half, N>    dh = rh.template select<N, BS / 2>(0);
        simd<float, N>         d  = dh;
#pragma unroll
        for (int s = 0; s < N; ++s) {
            q.template select<16, 1>(16 * s) = rb.template select<16, 1>(s * BS + 2);
        }
        simd<float, 16 * N> lo = moe_mv_iq4_values<16 * N>(q & 0xF);
        simd<float, 16 * N> hi = moe_mv_iq4_values<16 * N>(q >> 4);
#pragma unroll
        for (int s = 0; s < N; ++s) {
            simd<float, 16> t = y.template select<16, 1>(32 * s) * lo.template select<16, 1>(16 * s) +
                                y.template select<16, 1>(32 * s + 16) * hi.template select<16, 1>(16 * s);
            const float ds = d[s];
            acc += t * ds;
        }
    }
};

// iq4_xs: [qs 128] [d, scales_h, scales_l 8] per block
template <bool REORDERED> struct moe_mv_iq4_xs : moe_mv_format {
    static constexpr bool reordered = REORDERED;
    static constexpr int  bytes     = sizeof(block_iq4_xs);
    static constexpr int  unit      = QK_K;
    using steps                     = moe_mv_steps<1>;

    template <int N> static ESIMD_INLINE void mac(const uint8_t * p, size_t nb, size_t ib, simd<float, 256> & y, simd<float, 16> & acc) {
        using L = ggml_sycl_layout<block_iq4_xs>;
        moe_mv_blocks<block_iq4_xs, 1, N, REORDERED> b(p, nb, ib);
        simd<uint16_t, 128> q  = b.template get<L::QS>();
        simd<uint32_t, 2>   m  = b.template get<L::D, uint32_t>();
        simd<float, 128>    lo = moe_mv_iq4_values<128>(q & 0xF);
        simd<float, 128>    hi = moe_mv_iq4_values<128>(q >> 4);
        const simd<uint32_t, 8> sub(0, 1);
        const uint32_t      sl = m[1];
        const uint32_t      sh = m[0] >> 16;
        const sycl::half    d  = m.template bit_cast_view<sycl::half>()[0];
        const float         df = d;
        simd<uint32_t, 8>   ls = ((sl >> (sub * 4u)) & 0xFu) | (((sh >> (sub * 2u)) & 3u) << 4);
        simd<float, 8>      sc = (convert<float>(ls) - 32.0f) * df;
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            simd<float, 16> t = y.template select<16, 1>(32 * s) * lo.template select<16, 1>(16 * s) +
                                y.template select<16, 1>(32 * s + 16) * hi.template select<16, 1>(16 * s);
            const float ss = sc[s];
            acc += t * ss;
        }
    }
};

// f16, bf16 and f32
template <typename T> struct moe_mv_float : moe_mv_format {
    static constexpr int unit  = 64;
    static constexpr int bytes = 64 * sizeof(T);
    using steps                = moe_mv_steps<8, 4, 2, 1>;

    template <int N> static ESIMD_INLINE void mac(const uint8_t * p, size_t, size_t ib, simd<float, 64 * N> & y, simd<float, 16> & acc) {
        constexpr int NV = 64 * N;
        simd<uint32_t, NV * sizeof(T) / 4> raw = block_load<uint32_t, NV * sizeof(T) / 4>((const uint32_t *) (p + ib * bytes), element_aligned_tag{});
        simd<float, NV> w;
        if constexpr (std::is_same_v<T, sycl::ext::oneapi::bfloat16>) {
            simd<uint32_t, NV> b = raw.template bit_cast_view<uint16_t>();
            b <<= 16;
            w = b.template bit_cast_view<float>();
        } else {
            simd<T, NV> t = raw.template bit_cast_view<T>();
            w = t;
        }
#pragma unroll
        for (int s = 0; s < NV / 16; ++s) {
            acc += y.template select<16, 1>(16 * s) * w.template select<16, 1>(16 * s);
        }
    }
};

// f8_e4m3
struct moe_mv_f8_e4m3 : moe_mv_format {
    static constexpr int unit  = 64;
    static constexpr int bytes = 64;
    using steps                = moe_mv_steps<4, 2, 1>;

    template <int N> static ESIMD_INLINE void mac(const uint8_t * p, size_t, size_t ib, simd<float, 64 * N> & y, simd<float, 16> & acc) {
        constexpr int NV = 64 * N;
        simd<uint32_t, NV / 4> raw = block_load<uint32_t, NV / 4>((const uint32_t *) (p + ib * bytes), element_aligned_tag{});
        simd<uint32_t, NV> x  = raw.template bit_cast_view<uint8_t>();
        simd<uint32_t, NV> ax = x & 0x7Fu;
        // see ggml_f8_e4m3_to_fp32: rebias the exponent, subnormals are M * 2^-9, 0x7F is NaN
        simd<uint32_t, NV> b   = (ax << 20) + (120u << 23);
        simd<float, NV>    sub = convert<float>(ax) * (1.0f / 512.0f);
        b.merge(sub.template bit_cast_view<uint32_t>(), ax < 8u);
        b.merge(simd<uint32_t, NV>(0x7FC00000u), ax == 0x7Fu);
        b |= (x & 0x80u) << 24;
        simd<float, NV> w = b.template bit_cast_view<float>();
#pragma unroll
        for (int s = 0; s < NV / 16; ++s) {
            acc += y.template select<16, 1>(16 * s) * w.template select<16, 1>(16 * s);
        }
    }
};

// q8_0: 2 blocks of 32 values a unit
template <bool REORDERED> struct moe_mv_q8_0 : moe_mv_format {
    static constexpr bool reordered = REORDERED;
    static constexpr int  unit      = 64;
    static constexpr int  bytes     = 2 * sizeof(block_q8_0);
    using steps                     = moe_mv_steps<4, 2, 1>;

    template <int N> static ESIMD_INLINE void mac(const uint8_t * p, size_t nb, size_t ib, simd<float, 64 * N> & y, simd<float, 16> & acc) {
        using L = ggml_sycl_layout<block_q8_0>;
        moe_mv_blocks<block_q8_0, 2, N, REORDERED> b(p, nb, ib);
        simd<int8_t, 64 * N> q = b.template get<L::QS, int8_t>();
        simd<float, 64 * N>  w = convert<float>(q);
        simd<float, 2 * N>   d = b.template get<L::D, sycl::half>();
#pragma unroll
        for (int s = 0; s < 2 * N; ++s) {
            simd<float, 16> t = y.template select<16, 1>(32 * s) * w.template select<16, 1>(32 * s) +
                                y.template select<16, 1>(32 * s + 16) * w.template select<16, 1>(32 * s + 16);
            const float ds = d[s];
            acc += t * ds;
        }
    }
};

// q3_K to q6_K on the decoders of the dense mat-vec, which take two rows at once: gate and up, or two rows of one expert
template <ggml_type T, typename B, bool REORDERED> struct moe_mv_k {
    static constexpr bool reordered = REORDERED;
    static constexpr int  unit      = QK_K;
    static constexpr int  bytes     = sizeof(B);
    using block                     = B;
};

template <ggml_type T, typename F, bool GLU> struct moe_mv_f32_pair {
    static constexpr int R        = GLU ? 1 : 2;
    static constexpr int slm_size = 0;
    using traits = ggml_sycl_esimd::esimd_reorder_q_traits<T>;

    static ESIMD_INLINE typename traits::block load(const uint8_t * p, size_t ib) {
        using L = ggml_sycl_layout<typename F::block>;
        moe_mv_blocks<typename F::block, 1, 1, false> b(p, 0, ib);
        typename traits::block r;
        if constexpr (T == GGML_TYPE_Q3_K) {
            r.qs     = b.template get<L::QS>();
            r.hmask  = b.template get<L::HM>();
            r.scales = b.template get<L::SC>();
        } else if constexpr (T == GGML_TYPE_Q6_K) {
            r.ql     = b.template get<L::QL>();
            r.qh     = b.template get<L::QH>();
            r.scales = b.template get<L::SC, int8_t>();
        } else {
            r.qs     = b.template get<L::QS>();
            r.scales = b.template get<L::SC>();
            if constexpr (T == GGML_TYPE_Q5_K) {
                r.qh = b.template get<L::QH>();
            }
        }
        if constexpr (T == GGML_TYPE_Q3_K || T == GGML_TYPE_Q6_K) {
            simd<float, 1> d = b.template get<L::D, sycl::half>();
            r.d = d[0];
        } else {
            simd<float, 2> dm = b.template get<L::DM, sycl::half>();
            r.dall = dm[0];
            r.dmin = dm[1];
        }
        return r;
    }

    static ESIMD_INLINE void rows(const ggml_sycl_moe_mv & mv, size_t w_off, int iy, int row0, int nr, float * dst) {
        const int       n     = mv.ncols / QK_K;
        const size_t    nb    = (size_t) mv.nrows * n;
        const float *   y     = mv.y + (size_t) iy * mv.ncols;
        const bool      has_b = GLU || nr > 1;
        const uint8_t * wa    = (const uint8_t *) mv.w + w_off;
        const uint8_t * wb    = (const uint8_t *) (GLU ? mv.w_up : mv.w) + w_off;
        const auto      pa    = traits::make_ptrs(wa, nb);
        const auto      pb    = traits::make_ptrs(wb, nb);
        const size_t    ia    = (size_t) row0 * n;
        const size_t    ibb   = GLU ? ia : ia + n;
        simd<float, 32> a = 0.0f;
        simd<float, 32> b = 0.0f;
        for (int u = 0; u < n; ++u) {
            simd<float, 256> yv = block_load<float, 256>(y + u * QK_K);
            if constexpr (F::reordered) {
                traits::mac_pair(pa, ia + u, pb, ibb + u, has_b, yv, a, b);
            } else {
                // without a second row b is not used
                typename traits::block ba = load(wa, ia + u);
                typename traits::block bb = load(wb, (has_b ? ibb : ia) + u);
                traits::mac_blocks(ba, bb, yv, a, b);
            }
        }
        const float sa = reduce<float>(a, std::plus<>{});
        const float sb = reduce<float>(b, std::plus<>{});
        if constexpr (GLU) {
            dst[0] = moe_mv_swiglu(sa, sb, mv.glu_limit);
        } else {
            dst[0] = sa;
            if (nr > 1) {
                dst[1] = sb;
            }
        }
    }
};

// calls fn with the kernel of the type, false if it has none. NVFP4 is not here: the MMVQ kernel is faster.
template <bool GLU, bool REORDERED, typename Fn> static bool moe_mv_dispatch(ggml_type type, Fn && fn) {
#define MOE_MV_INT8(F) fn(moe_mv_int8<F, GLU>{}, F{}, true)
#define MOE_MV_F32(F)  fn(moe_mv_f32<F, GLU>{}, F{}, false)
#define MOE_MV_K(T, B) fn(moe_mv_f32_pair<T, moe_mv_k<T, B, REORDERED>, GLU>{}, moe_mv_k<T, B, REORDERED>{}, false)
    switch (type) {
        case GGML_TYPE_Q1_0:    return MOE_MV_F32(moe_mv_q1_0);
        case GGML_TYPE_Q2_0:    return MOE_MV_INT8(moe_mv_q2_0);
        case GGML_TYPE_Q4_0:    return MOE_MV_INT8(moe_mv_q45<block_q4_0>);
        case GGML_TYPE_Q4_1:    return MOE_MV_INT8(moe_mv_q45<block_q4_1>);
        case GGML_TYPE_Q5_0:    return MOE_MV_INT8(moe_mv_q45<block_q5_0>);
        case GGML_TYPE_Q5_1:    return MOE_MV_INT8(moe_mv_q45<block_q5_1>);
        case GGML_TYPE_Q8_0:    return MOE_MV_F32(moe_mv_q8_0<REORDERED>);
        case GGML_TYPE_MXFP4:   return MOE_MV_INT8(moe_mv_mxfp4<REORDERED>);
        case GGML_TYPE_F8_E4M3:
            // always has a weight scale, which must be applied before the SWIGLU
            if constexpr (GLU) {
                return false;
            } else {
                return MOE_MV_F32(moe_mv_f8_e4m3);
            }
        case GGML_TYPE_Q2_K:    return MOE_MV_INT8(moe_mv_q2_k<REORDERED>);
        case GGML_TYPE_Q3_K:    return MOE_MV_K(GGML_TYPE_Q3_K, block_q3_K);
        case GGML_TYPE_Q4_K:    return MOE_MV_K(GGML_TYPE_Q4_K, block_q4_K);
        case GGML_TYPE_Q5_K:    return MOE_MV_K(GGML_TYPE_Q5_K, block_q5_K);
        case GGML_TYPE_Q6_K:    return MOE_MV_K(GGML_TYPE_Q6_K, block_q6_K);
        case GGML_TYPE_IQ1_S:   return MOE_MV_INT8(moe_mv_iq1_s);
        case GGML_TYPE_IQ1_M:   return MOE_MV_INT8(moe_mv_iq1_m);
        case GGML_TYPE_IQ2_XXS: return MOE_MV_INT8(moe_mv_iq2_xxs<REORDERED>);
        case GGML_TYPE_IQ2_XS:  return MOE_MV_INT8(moe_mv_iq2_xs<REORDERED>);
        case GGML_TYPE_IQ2_S:   return MOE_MV_INT8(moe_mv_iq2_s<REORDERED>);
        case GGML_TYPE_IQ3_XXS: return MOE_MV_INT8(moe_mv_iq3_xxs<REORDERED>);
        case GGML_TYPE_IQ3_S:   return MOE_MV_INT8(moe_mv_iq3_s<REORDERED>);
        case GGML_TYPE_IQ4_NL:  return MOE_MV_F32(moe_mv_iq4_nl);
        case GGML_TYPE_IQ4_XS:  return MOE_MV_F32(moe_mv_iq4_xs<REORDERED>);
        case GGML_TYPE_F16:     return MOE_MV_F32(moe_mv_float<sycl::half>);
        case GGML_TYPE_BF16:    return MOE_MV_F32(moe_mv_float<sycl::ext::oneapi::bfloat16>);
        case GGML_TYPE_F32:     return MOE_MV_F32(moe_mv_float<float>);
        default:                return false;
    }
#undef MOE_MV_INT8
#undef MOE_MV_F32
#undef MOE_MV_K
}

template <bool GLU, typename Fn> static bool moe_mv_dispatch(const ggml_sycl_moe_mv & mv, Fn && fn) {
    return mv.reordered ? moe_mv_dispatch<GLU, true>(mv.type, fn) : moe_mv_dispatch<GLU, false>(mv.type, fn);
}

template <typename F> static bool moe_mv_fits(const ggml_sycl_moe_mv & mv, const bool int8_y) {
    // canonical units of an odd number of 2-byte words are loaded from any 2-byte boundary, the rest needs 4 bytes
    const size_t align = !F::reordered && F::bytes % 4 != 0 ? 2 : 4;
    return mv.reordered == F::reordered && mv.ncols % F::unit == 0 && (!int8_y || mv.n_y * mv.ncols <= MOE_MV_MAX_Y) &&
           ((uintptr_t) mv.w | (uintptr_t) mv.w_up | mv.expert_stride) % align == 0;
}

bool ggml_sycl_moe_mv_esimd_supported(const ggml_sycl_moe_mv & mv) {
    return moe_mv_dispatch<false>(mv, [&](auto, auto format, bool int8_y) { return moe_mv_fits<decltype(format)>(mv, int8_y); });
}

bool ggml_sycl_moe_mv_esimd(const ggml_sycl_moe_mv & mv, dpct::queue_ptr stream) {
    auto launch = [&](auto kernel, auto format, bool int8_y) {
        if (!moe_mv_fits<decltype(format)>(mv, int8_y)) {
            return false;
        }
        moe_mv_launch<decltype(kernel)>(mv, stream);
        return true;
    };
    return mv.w_up ? moe_mv_dispatch<true>(mv, launch) : moe_mv_dispatch<false>(mv, launch);
}

#else

bool ggml_sycl_moe_mv_esimd_supported(const ggml_sycl_moe_mv &) {
    return false;
}

bool ggml_sycl_moe_mv_esimd(const ggml_sycl_moe_mv &, dpct::queue_ptr) {
    return false;
}

#endif // GGML_SYCL_DMMV_HAS_ESIMD
