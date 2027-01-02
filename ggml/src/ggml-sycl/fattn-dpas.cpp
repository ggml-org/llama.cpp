#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include "dpct/helper.hpp"
#include "common.hpp"
#include "fattn-common.hpp"
#include "fattn-dpas.hpp"

// GGML_SYCL_SUPPORT_XMX=OFF builds skip the DPAS below, as do spir64_gen builds for sub-group 8
// targets (Xe-HPG) or mixed target lists, which cannot compile it
#if !defined(GGML_SYCL_SUPPORT_XMX) || (defined(GGML_SYCL_XMX_AOT_SG) && GGML_SYCL_XMX_AOT_SG != 16)
#define GGML_SYCL_FA_DPAS_BUILD 0
#else
#define GGML_SYCL_FA_DPAS_BUILD 1
#endif

#if GGML_SYCL_FA_DPAS_BUILD
static constexpr int   FA_DPAS_WG    = 256;      // work-group size
static constexpr int   FA_DPAS_NSG   = 16;       // sub-groups of 16 lanes
static constexpr int   FA_DPAS_MAX_Q = 31;       // larger batches go to the prefill kernels
static constexpr int   FA_DPAS_MAX_G = 32;       // query heads per KV head
static constexpr float FA_DPAS_MINF  = -1.0e30f; // finite start value of the running max

static bool fattn_dpas_support_arch(gpu_arch arch) {
    return arch == gpu_arch::intel_gpu_bmg_g21 || arch == gpu_arch::intel_gpu_bmg_g31 ||
           arch == gpu_arch::intel_gpu_lnl_m   || arch == gpu_arch::intel_gpu_ptl_h   ||
           arch == gpu_arch::intel_gpu_ptl_u   || arch == gpu_arch::intel_gpu_wcl;
}

// head sizes with a compiled kernel (multiples of the 32-dim q4_0 / q8_0 block)
static bool fattn_dpas_head_ok(int64_t d) {
    return d == 64 || d == 96 || d == 128 || d == 256 || d == 512;
}

// F16 K/V: single-token decode at head size 128, read in blocks of 16 keys.
// Shorter caches are faster on the tile kernel. On Arc B60 the crossover falls with the query heads in the batch, counted over all sequences.
// From 128 heads it is at 1024 keys. Below that it is at 262144 / heads keys for multiples of 16 query heads per KV head and at 16384 for other multiples of 4.
// It is at 1024 keys for other counts, which the tile kernel handles at most two at a time.
// With one sequence, one KV head and at most 16 query heads, the keys split into too many slices and the tile kernel is faster.
static bool fattn_dpas_f16_decode_ok(const ggml_tensor * Q, const ggml_tensor * K, const ggml_tensor * V, const ggml_tensor * kv_rows) {
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];
    if (K->ne[0] != 128 || Q->ne[1] != 1 || n_kv % 16 != 0 || V->ne[1] != K->ne[1]) {
        return false;
    }
    const int64_t G      = Q->ne[2] / K->ne[2];
    const int64_t heads  = Q->ne[2] * Q->ne[3];
    const int64_t min_kv = G % 4 != 0 || heads >= 128 ? 1024 : G % 16 == 0 ? 262144 / heads : 16384;
    return G >= 4 && n_kv >= min_kv && K->ne[2] * Q->ne[3] * ((G + 15) / 16) >= 2;
}
#endif // GGML_SYCL_FA_DPAS_BUILD

bool ggml_sycl_flash_attn_ext_dpas_supported(int device, const ggml_tensor * dst) {
#if !GGML_SYCL_FA_DPAS_BUILD
    GGML_UNUSED(device);
    GGML_UNUSED(dst);
    return false;
#else
    if (!g_ggml_sycl_fa_dpas || ggml_flash_attn_ext_has_bias(dst) || !fattn_dpas_support_arch(ggml_sycl_info().devices[device].hw_info.arch)) {
        return false;
    }

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * sinks   = dst->src[4];
    const ggml_tensor * kv_rows = dst->src[5];

    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const bool f16kv    = K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16;
    const bool quant_kv = (K->type == GGML_TYPE_Q4_0 || K->type == GGML_TYPE_Q8_0) && V->type == K->type;
    if (!(quant_kv || f16kv) || Q->type != GGML_TYPE_F32 ||
        (sinks && sinks->type != GGML_TYPE_F32)) {
        return false;
    }
    if (!fattn_dpas_head_ok(K->ne[0]) || V->ne[0] != K->ne[0] || Q->ne[0] != K->ne[0]) {
        return false;
    }
    if (Q->ne[1] < 1 || Q->ne[1] > FA_DPAS_MAX_Q || K->ne[1] < 1 || n_kv < 1) {
        return false;
    }
    if (K->ne[2] < 1 || V->ne[2] != K->ne[2] || Q->ne[2] % K->ne[2] != 0 || Q->ne[2] / K->ne[2] > FA_DPAS_MAX_G) {
        return false;
    }
    if (kv_rows) {
        if (kv_rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(kv_rows) ||
            kv_rows->ne[1] != Q->ne[3] || K->ne[3] != 1 || V->ne[3] != 1) {
            return false;
        }
    } else if (Q->ne[3] != K->ne[3] || V->ne[3] != K->ne[3]) {
        return false;
    }
    if (f16kv && Q->ne[1] == 1) {
        // single-token F16 decode: D=128 where it beats the tile kernel, D=256 with G >= 6 behind the experimental knob;
        // multi-query F16 slices (2..31, e.g. QSA) always use DPAS
        const int64_t G = Q->ne[2] / K->ne[2];
        if (!(g_ggml_sycl_fa_dpas_f16_kv && K->ne[0] == 256 && G >= 6) && !fattn_dpas_f16_decode_ok(Q, K, V, kv_rows)) {
            return false;
        }
    }

    float max_bias      = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));
    if (max_bias != 0.0f || logit_softcap != 0.0f) {
        return false;
    }

    if (mask && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->nb[0] != sizeof(sycl::half) ||
                 mask->ne[0] < n_kv || mask->ne[1] < Q->ne[1])) {
        return false;
    }
    if (sinks && (sinks->nb[0] != sizeof(float) || sinks->ne[0] < Q->ne[2])) {
        return false;
    }
    if (Q->nb[0] != sizeof(float)) {
        return false;
    }
    // q4_0 / q8_0 rows are read as dwords from the dword at or before the row start: rows must start on 2-byte bounds
    // (head sizes with an odd block count, e.g. 96, put every other head 2 bytes into a dword)
    // so a row's first/last dword may hold 2 bytes outside it; aligned dwords never cross the 128-byte buffer alignment
    // F16 rows are read as 16-byte vectors (the unstaged arms load fa_dpas_int4), so they must be 16-byte aligned
    const int row_align = f16kv ? 16 : 2;
    for (const ggml_tensor * t : { K, V }) {
        if (t->nb[0] != ggml_type_size(t->type) || t->nb[1] % row_align != 0 || t->nb[2] % row_align != 0 ||
            t->nb[3] % row_align != 0 || (uintptr_t) t->data % row_align != 0) {
            return false;
        }
    }
    return true;
#endif
}

#if GGML_SYCL_FA_DPAS_BUILD

typedef short fa_dpas_short8 __attribute__((ext_vector_type(8)));
typedef int   fa_dpas_int4   __attribute__((ext_vector_type(4)));
typedef int   fa_dpas_int8   __attribute__((ext_vector_type(8)));
typedef float fa_dpas_float8 __attribute__((ext_vector_type(8)));

// Xe2 DPAS (SIMD16, systolic depth 8, repeat count 8) as inline vISA: joint_matrix has no s4 type.
// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s4, 16 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s4(const fa_dpas_short8 & a, const fa_dpas_int4 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=64 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s4.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// d = a x b. a: 8 rows x 32 s8, 2 per lane per row. b: 32 x 16 s8, 32 bytes per lane, one column per lane.
static inline void fa_dpas_s8_s8(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_int8 & d) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.s8.s8.8.8 (M1, 16) %0.0 %%null.0 DB.0 DA(0,0)\n"
            "}\n"
            : "=rw"(d)
            : "rw"(b), "rw"(a));
#else
    d = 0;
    GGML_UNUSED(a);
    GGML_UNUSED(b);
#endif
}

// acc += a x b. a: 8 rows x 16 f16, one per lane per row. b: 16 x 16 f16 as pairs, 8 dwords per lane, one column per lane.
static inline void fa_dpas_f16(const fa_dpas_short8 & a, const fa_dpas_int8 & b, fa_dpas_float8 & acc) {
#ifdef __SYCL_DEVICE_ONLY__
    __asm__("{\n"
            ".decl DB v_type=G type=ud num_elts=128 align=GRF alias=<%1,0>\n"
            ".decl DA v_type=G type=ud num_elts=64 align=GRF alias=<%2,0>\n"
            "dpas.hf.hf.8.8 (M1, 16) %0.0 %0.0 DB.0 DA(0,0)\n"
            "}\n"
            : "+rw"(acc)
            : "rw"(b), "rw"(a));
#else
    GGML_UNUSED(a);
    GGML_UNUSED(b);
    GGML_UNUSED(acc);
#endif
}

// Block b of a row = f16 scale + NQ dwords of quants (q4_0: 18 bytes, NQ 4; q8_0: 34 bytes, NQ 8), at byte (2 + 4 NQ) b.
// w = the NQ + 1 dwords from that byte / 4. An odd block starts 2 bytes into w[0].
template <int NQ> static inline void fa_dpas_split_block(const uint32_t * w, bool odd, uint32_t & sc, uint32_t * q) {
    if (!odd) {
        sc = w[0] & 0xFFFFu;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = (w[i] >> 16) | (w[i + 1] << 16);
        }
    } else {
        sc = w[0] >> 16;
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            q[i] = w[i + 1];
        }
    }
}

struct fa_dpas_params {
    const char *   Q;
    const char *   K;
    const char *   V;
    const char *   mask;
    float *        dst;
    float *        parts;  // per-split partial results, nsplit > 1 only
    sycl::float2 * meta;   // per-split (max, sum), nsplit > 1 only
    float          scale;
    const float *  sinks;   // per query head softmax sink logit, or null
    const int32_t * kv_rows; // per-slice K/V row list, or null
    int            G;      // query heads per KV head
    int            nq;     // query tokens per work-group
    int            nqc;    // token chunks
    int            ne01;
    int            ne02;
    int            ne11;
    int            ne33;
    int            nsplit;
    int            chunk;  // keys per split
    int64_t        nb01, nb02, nb03;
    int64_t        nb11, nb12, nb13;
    int64_t        nb21, nb22, nb23;
    int64_t        nb31, nb33;
};

// One work-group = one KV head x nq query tokens x one slice of the keys: S = Q K^T by s8 x s4 / s8 x s8 DPAS on the
// raw K blocks, online softmax, O^T += V^T P^T by f16 DPAS. KG: key groups per tile (16 keys each, TK = 16*KG).
// ST: stage K/V tiles in SLM (1: 16-byte, 2: dword loads).
// LG: 256-register file (no spills at 32 rows, same occupancy). Q8: K/V are q8_0, else q4_0.
// F16: K/V are plain f16 -- hf-hf DPAS both stages, no block unpacking (experimental GGML_SYCL_FA_DPAS_F16_KV arm).
// KR: K/V rows are read through p.kv_rows; a separate variant so that the kernels without it are unchanged.
// kv_len: per-slice end of a grouped list, only padding follows; or null. Only KR reads it. Not a member of p: shifting the fields of p slows down these kernels.
// PIPE (ST 2, 16 rows): load each tile into registers one phase early, so the V loads overlap Q.K and the K loads overlap P.V.
// PIPE P.V takes whole V blocks: the sub-groups of one block split its key groups and add their O at the end.
template <int D, int NR16, int KG, int TC, int ST, bool LG, bool Q8, bool F16, bool KR, bool PIPE>
static void fattn_dpas_kernel(const fa_dpas_params p, const int32_t * kv_len, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int RMAX  = 16 * NR16;
    constexpr int RTMAX = RMAX / 8;                         // 8-row tiles in Q.K
    constexpr int TK    = 16 * KG;                          // keys per tile
    static_assert(QK4_0 == QK8_0, "q4_0 and q8_0 blocks hold the same number of dims");
    constexpr int BB    = Q8 ? (int) sizeof(block_q8_0) : (int) sizeof(block_q4_0); // bytes per block
    constexpr int NQ    = (BB - 2) / 4;                     // quant dwords per block
    constexpr int NB    = D / QK4_0;                        // blocks per row
    constexpr int DPS   = D <= 128 ? 8 : D <= 256 ? 16 : 32; // head dims per sub-group in P.V, inside one 32-dim block
    constexpr int NPV   = D / DPS;                          // sub-groups doing P.V, the rest only reach its barrier
    constexpr bool ALLPV = NPV == FA_DPAS_NSG;              // every sub-group does P.V: no runtime check in the loops
    constexpr int XT    = DPS / 8;                          // 8-dim tiles per sub-group in P.V
    constexpr int PS    = TK + 16;                          // f16 row stride of P
    constexpr int RW    = F16 ? D / 2 : NB * BB / 4;        // dwords per row
    constexpr bool ODD  = !F16 && (NB * BB) % 4 != 0;       // odd block count: rows may start 2 bytes into a dword
    constexpr int SW    = RW + 1;                           // odd SLM row stride: no bank conflicts for lane = key
    constexpr int NC    = D / 16;                           // f16 dpas chunks: 16 dims per hf-hf call
    static_assert(D % QK4_0 == 0 && D % DPS == 0 && NPV <= FA_DPAS_NSG && QK4_0 % DPS == 0, "unsupported head size");
    static_assert(ST != 1 || RW % 4 == 0, "16-byte staging needs rows of 16-byte multiples");
    constexpr int KSUB = PIPE ? FA_DPAS_NSG / NB : 1;      // PIPE: sub-groups sharing a V block in P.V
    constexpr int XV   = PIPE ? QK4_0 / 8 : XT;            // 8-dim tiles per sub-group in P.V
    constexpr int PNV  = TK * RW;                          // dwords per staged tile
    constexpr int PPER = PIPE ? (PNV + FA_DPAS_WG - 1) / FA_DPAS_WG : 1;
    static_assert(!PIPE || (!F16 && ST == 2 && NR16 == 1 && FA_DPAS_NSG % NB == 0 && KG % KSUB == 0 &&
                            NB * 16 * (QK4_0 + 1) <= TK * SW), "unsupported pipelined layout");

    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<fa_dpas_short8, 1> sQ8(sycl::range<1>(F16 ? RTMAX * NC * 16 : RTMAX * NB * 16), cgh); // Q s8 / Q f16 [tile][chunk][lane]
        sycl::local_accessor<fa_dpas_float8, 1> sDQ(sycl::range<1>(F16 ? 1 : RTMAX * NB), cgh);            // Q scales [tile][block]
        sycl::local_accessor<float, 1>          sS(sycl::range<1>(RMAX * TK), cgh);        // S [row][key]
        sycl::local_accessor<fa_dpas_int8, 1>   sP(sycl::range<1>(RMAX * PS / 16), cgh);   // P f16 [row][key]
        sycl::local_accessor<float, 1>          sM(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sL(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<float, 1>          sA(sycl::range<1>(RMAX), cgh);
        sycl::local_accessor<uint32_t, 1>       sKV(sycl::range<1>(ST ? TK * SW : 1), cgh);
        const sycl::nd_range<3> ndr(sycl::range<3>((size_t) ne03 * p.nqc, nkvh, (size_t) p.nsplit * FA_DPAS_WG),
                                    sycl::range<3>(1, 1, FA_DPAS_WG));
        auto kern_raw = [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                const int tid   = it.get_local_id(2);
                const int split = it.get_group(2);
                const int kvh   = it.get_group(1);
                const int seq   = it.get_group(0) / p.nqc;
                const int c0    = (it.get_group(0) % p.nqc) * p.nq;
                const int G     = p.G;
                const int R     = p.nq * G;
                const int RT    = (R + 7) / 8;
                auto      sg    = it.get_sub_group();
                const int w     = tid / 16;
                const int lane  = tid % 16;
                short *   sQs   = (short *) &sQ8[0];
                short *   sPs   = (short *) &sP[0];
                if constexpr (F16) {
                    // Q -> f16 (scale folded in), staged [row tile][16-dim chunk][lane = dim in chunk][row in tile]:
                    // lane l of the hf-hf dpas A operand holds Q dim (ct*16 + l) of rows t*8 .. t*8+7
                    for (int e = tid; e < RT * 8 * NC; e += FA_DPAS_WG) {
                        const int  r    = e / NC;
                        const int  ct   = e % NC;
                        const int  c    = c0 + r / G;
                        const bool real = r < R && c < p.ne01;
                        const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                            (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + ct * 16;
                        const int t = r / 8;
                        const int m = r % 8;
#pragma unroll
                        for (int l = 0; l < 16; ++l) {
                            const float x = real ? qr[l] * p.scale : 0.0f;
                            sQs[(((t * NC + ct) * 16 + l)) * 8 + m] = (short) sycl::bit_cast<uint16_t>(sycl::half(x));
                        }
                    }
                } else {
                    // Q -> s8, one scale per row and block. Lane l holds the 2 dims of K column elements 2 l, 2 l + 1:
                    // q4_0 packs dims l and l + 16 into byte l, q8_0 stores dims in order
                    for (int e = tid; e < RT * 8 * NB; e += FA_DPAS_WG) {
                    const int  r    = e / NB;
                    const int  b    = e % NB;
                    const int  c    = c0 + r / G;
                    const bool real = r < R && c < p.ne01;
                    const float * qr = (const float *) (p.Q + seq * p.nb03 + (int64_t) (real ? c : 0) * p.nb01 +
                                                        (int64_t) (kvh * G + (real ? r % G : 0)) * p.nb02) + b * QK4_0;
                    float x[QK4_0];
                    float amax = 0.0f;
#pragma unroll
                    for (int i = 0; i < QK4_0; ++i) {
                        x[i] = real ? qr[i] * p.scale : 0.0f;
                        amax = sycl::fmax(amax, sycl::fabs(x[i]));
                    }
                    const float dq = amax / 127.0f;
                    const float iq = amax > 0.0f ? 127.0f / amax : 0.0f;
                    const int   t  = r / 8;
                    const int   m  = r % 8;
                    ((float *) &sDQ[0])[(t * NB + b) * 8 + m] = dq;
#pragma unroll
                    for (int l = 0; l < 16; ++l) {
                        const int lo = (int) sycl::rint(x[Q8 ? 2 * l : l] * iq);
                        const int hi = (int) sycl::rint(x[Q8 ? 2 * l + 1 : l + 16] * iq);
                        sQs[((t * NB + b) * 16 + l) * 8 + m] = (short) ((lo & 0xFF) | ((hi & 0xFF) << 8));
                    }
                }
                } // else (Q8/Q4_0 Q staging)
                // rows without a query keep P = 0
                for (int e = tid; e < RMAX * PS; e += FA_DPAS_WG) {
                    sPs[e] = 0;
                }
                if (tid < RMAX) {
                    // the sink is one more key with logit sinks[head] and no value; the first key slice owns it
                    const bool sink = p.sinks && split == 0 && tid < R;
                    sM[tid] = sink ? p.sinks[kvh * G + tid % G] : FA_DPAS_MINF;
                    sL[tid] = sink ? 1.0f : 0.0f;
                    sA[tid] = 1.0f;
                }
                sycl::group_barrier(it.get_group());

                const int    k_begin = split * p.chunk;
                int          k_max   = p.ne11;
                if constexpr (KR) {
                    if (kv_len) {
                        k_max = kv_len[seq];
                    }
                }
                const int    k_end   = sycl::min(k_begin + p.chunk, k_max);
                const char * Kh      = p.K + seq * p.nb13 + kvh * p.nb12;
                const char * Vh      = p.V + seq * p.nb23 + kvh * p.nb22;
                const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;
                [[maybe_unused]] const int32_t * rows = KR ? p.kv_rows + (int64_t) seq * p.ne11 : nullptr;

                // O^T: lane = query row, element m = head dim
                fa_dpas_float8 o[NR16][XV];
#pragma unroll
                for (int t = 0; t < NR16; ++t) {
#pragma unroll
                    for (int x = 0; x < XV; ++x) {
                        o[t][x] = 0.0f;
                    }
                }
                // the dims of this sub-group lie in one V block
                [[maybe_unused]] const int vb  = PIPE ? w % NB : (DPS * w) / QK4_0;
                [[maybe_unused]] const int vd0 = PIPE ? 0 : (DPS * w) % QK4_0;

                // the K/V row of key j and whether it is a real key. Keys past k_end repeat key k_begin
                // (kv_rows: keys past k_end and padding read row 0); their scores are -inf.
                auto kv_row = [&](int j, bool & jv) -> int {
                    if constexpr (KR) {
                        const int r = j < k_end ? rows[j] : -1;
                        jv          = r >= 0;
                        return jv ? r : 0;
                    } else {
                        jv = j < k_end;
                        return jv ? j : k_begin;
                    }
                };

                auto stage = [&](const char * base, int64_t nb, int t0) {
                    if constexpr (ST == 2) {
                        for (int e = tid; e < TK * RW; e += FA_DPAS_WG) {
                            const int key = e / RW;
                            const int q   = e - key * RW;
                            bool      jv;
                            const int j   = kv_row(t0 + key, jv);
                            sKV[key * SW + q] = ((const uint32_t *) (base + (int64_t) j * nb))[q];
                        }
                        return;
                    }
                    constexpr int RV  = ST == 1 ? RW / 4 : 1;
                    constexpr int NV  = TK * RV;
                    constexpr int PER = (NV + FA_DPAS_WG - 1) / FA_DPAS_WG;
                    sycl::uint4 v[PER];
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            bool      jv;
                            const int j   = kv_row(t0 + key, jv);
                            if constexpr (KR) {
                                v[i] = jv ? ((const sycl::uint4 *) (base + (int64_t) j * nb))[q] : sycl::uint4(0u, 0u, 0u, 0u);
                            } else {
                                v[i] = ((const sycl::uint4 *) (base + (int64_t) j * nb))[q];
                            }
                        }
                    }
#pragma unroll
                    for (int i = 0; i < PER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < NV) {
                            const int key = e / RV;
                            const int q   = e - key * RV;
                            const int o   = key * SW + 4 * q;
                            sKV[o + 0] = v[i][0];
                            sKV[o + 1] = v[i][1];
                            sKV[o + 2] = v[i][2];
                            sKV[o + 3] = v[i][3];
                        }
                    }
                };

                // the NQ + 1 dwords of block b: of tile key kk in SLM, or of a row that starts 2 ph bytes into dword row[0]
                [[maybe_unused]] auto load_block = [&](const uint32_t * row, int ph, int kk, int b, uint32_t * wv) {
                    const int wd = (2 * ph + BB * b) / 4;
                    if constexpr (ST) {
                        GGML_UNUSED(row);
#pragma unroll
                        for (int i = 0; i < NQ + 1; ++i) {
                            wv[i] = sKV[kk * SW + wd + i];
                        }
                    } else {
                        GGML_UNUSED(kk);
#pragma unroll
                        for (int i = 0; i < NQ + 1; ++i) {
                            wv[i] = row[wd + i];
                        }
                    }
                };

                // start loading the rows of keys t0 .. t0 + TK - 1 into L1 while the current phase computes
                auto prefetch_rows = [&](const char * base, int64_t nb, int t0) {
                    constexpr int NL = F16 ? RW * 4 / 64 : RW * 4 / 64 + 1; // cache lines per row
                    for (int e = tid; e < TK * NL; e += FA_DPAS_WG) {
                        const int j = t0 + e / NL;
                        if (j < k_end) {
                            if constexpr (KR) {
                                const int jr = rows[j];
                                if (jr >= 0) {
                                    char * pa = const_cast<char *>(base) + (int64_t) jr * nb + (e % NL) * 64;
                                    sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                                }
                            } else {
                                char * pa = const_cast<char *>(base) + (int64_t) j * nb + (e % NL) * 64;
                                sycl::ext::oneapi::experimental::prefetch(pa, sycl::ext::oneapi::experimental::properties{ sycl::ext::oneapi::experimental::prefetch_hint_L1 });
                            }
                        }
                    }
                };

                // PIPE: the dwords of one tile in flight, element e = tid + i WG as in stage()
                uint32_t pr[PPER];
                auto issue = [&](const char * base, int64_t nb, int t0) {
#pragma unroll
                    for (int i = 0; i < PPER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < PNV) {
                            const int key = e / RW;
                            const int q   = e - key * RW;
                            bool      jv;
                            const int j   = kv_row(t0 + key, jv);
                            pr[i] = ((const uint32_t *) (base + (int64_t) j * nb))[q];
                        }
                    }
                };
                auto commit = [&]() {
#pragma unroll
                    for (int i = 0; i < PPER; ++i) {
                        const int e = tid + i * FA_DPAS_WG;
                        if (e < PNV) {
                            const int key = e / RW;
                            sKV[key * SW + (e - key * RW)] = pr[i];
                        }
                    }
                };
                if constexpr (PIPE) {
                    issue(Kh, p.nb11, k_begin);
                    commit();
                    sycl::group_barrier(it.get_group());
                }

                const int nch = (RT + TC - 1) / TC;
                for (int t0 = k_begin; t0 < k_end; t0 += TK) {
                    if constexpr (PIPE) {
                        issue(Vh, p.nb21, t0);
                    } else {
                        if constexpr (ST) {
                            stage(Kh, p.nb11, t0);
                            sycl::group_barrier(it.get_group());
                        }
                        prefetch_rows(Vh, p.nb21, t0);
                    }

                    // S = Q K^T, job = (key group, TC row tiles)
                    for (int job = w; job < KG * nch; job += FA_DPAS_NSG) {
                        const int  kg = job % KG;
                        const int  ch = job / KG;
                        const int  j  = t0 + kg * 16 + lane;
                        bool       jv;
                        const int  jr = kv_row(j, jv);
                        const char *     kb = Kh + (int64_t) jr * p.nb11;
                        const int        kp = (ST || !ODD) ? 0 : (int) (((uintptr_t) kb >> 1) & 1); // row starts 2 bytes into a dword
                        const uint32_t * kr = (const uint32_t *) (kb - 2 * kp);
                        fa_dpas_float8 s[TC];
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            s[tt] = 0.0f;
                        }
                        if constexpr (F16) {
                            // S = Q K^T in 16-dim hf-hf dpas chunks: load K once per chunk and reuse across all TC row tiles.
                            GGML_UNUSED(kr);
                            GGML_UNUSED(kp);
#pragma unroll
                            for (int ct = 0; ct < NC; ++ct) {
                                fa_dpas_int8 kv8;
                                if constexpr (ST) {
                                    const int w0 = (kg * 16 + lane) * SW + ct * 8;
                                    kv8 = fa_dpas_int8{ (int) sKV[w0 + 0], (int) sKV[w0 + 1], (int) sKV[w0 + 2],
                                                        (int) sKV[w0 + 3], (int) sKV[w0 + 4], (int) sKV[w0 + 5],
                                                        (int) sKV[w0 + 6], (int) sKV[w0 + 7] };
                                } else {
                                    // direct reads: supported() guarantees 16-byte-aligned rows
                                    const char * kq = kb + (int64_t) ct * 32;
                                    const fa_dpas_int4 kv0 = *reinterpret_cast<const fa_dpas_int4 *>(kq);
                                    const fa_dpas_int4 kv1 = *reinterpret_cast<const fa_dpas_int4 *>(kq + 16);
                                    kv8 = fa_dpas_int8{ kv0[0], kv0[1], kv0[2], kv0[3],
                                                        kv1[0], kv1[1], kv1[2], kv1[3] };
                                }
#pragma unroll
                                for (int tt = 0; tt < TC; ++tt) {
                                    const int t = ch * TC + tt;
                                    if (t < RT) {
                                        fa_dpas_f16(sQ8[(t * NC + ct) * 16 + lane], kv8, s[tt]);
                                    }
                                }
                            }
                        } else {
#pragma unroll
                        for (int b = 0; b < NB; ++b) {
                            uint32_t wv[NQ + 1];
                            uint32_t sc;
                            uint32_t q[NQ];
                            load_block(kr, kp, kg * 16 + lane, b, wv);
                            fa_dpas_split_block<NQ>(wv, (b + kp) % 2 != 0, sc, q);
                            const float dk = static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc));
#pragma unroll
                            for (int tt = 0; tt < TC; ++tt) {
                                const int t = ch * TC + tt;
                                if (t < RT) {
                                    fa_dpas_int8 ia;
                                    if constexpr (Q8) {
                                        const fa_dpas_int8 bv = { (int) q[0], (int) q[1], (int) q[2], (int) q[3],
                                                                  (int) q[4], (int) q[5], (int) q[6], (int) q[7] };
                                        fa_dpas_s8_s8(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                    } else {
                                        // u4 (n + 8) -> s4 n
                                        const fa_dpas_int4 bv = { (int) (q[0] ^ 0x88888888u), (int) (q[1] ^ 0x88888888u),
                                                                  (int) (q[2] ^ 0x88888888u), (int) (q[3] ^ 0x88888888u) };
                                        fa_dpas_s8_s4(sQ8[(t * NB + b) * 16 + lane], bv, ia);
                                    }
                                    const fa_dpas_float8 ds = sDQ[t * NB + b] * dk;
                                    s[tt] += __builtin_convertvector(ia, fa_dpas_float8) * ds;
                                }
                            }
                        }
                        } // else (Q8/Q4_0 QK^T)
#pragma unroll
                        for (int tt = 0; tt < TC; ++tt) {
                            const int t = ch * TC + tt;
                            if (t < RT) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    const int r = t * 8 + m;
                                    const int c = c0 + r / G;
                                    if (r < R) {
                                        const bool  ok = jv && c < p.ne01;
                                        const float mv = (ok && mrow) ? static_cast<float>(mrow[((int64_t) c * p.nb31) / (int64_t) sizeof(sycl::half) + j]) : 0.0f;
                                        sS[r * TK + kg * 16 + lane] = ok ? s[tt][m] + mv : -INFINITY;
                                    }
                                }
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if constexpr (PIPE) {
                        commit(); // V(t0); the softmax does not use sKV
                        if (t0 + TK < k_end) {
                            issue(Kh, p.nb11, t0 + TK);
                        }
                    } else if constexpr (ST) {
                        stage(Vh, p.nb21, t0); // the softmax does not use sKV
                    }

                    // online softmax per row -> P
                    for (int r = w; r < R; r += FA_DPAS_NSG) {
                        float sv[KG];
                        float mt = -INFINITY;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            sv[i] = sS[r * TK + i * 16 + lane];
                            mt    = sycl::fmax(mt, sv[i]);
                        }
                        mt = sycl::reduce_over_group(sg, mt, sycl::maximum<float>());
                        const float m_old = sM[r];
                        const float m_new = sycl::fmax(m_old, mt);
                        float       lt    = 0.0f;
#pragma unroll
                        for (int i = 0; i < KG; ++i) {
                            const float pv = sycl::native::exp(sv[i] - m_new);
                            sPs[r * PS + i * 16 + lane] = (short) sycl::bit_cast<uint16_t>(sycl::half(pv));
                            lt += pv;
                        }
                        lt = sycl::reduce_over_group(sg, lt, sycl::plus<float>());
                        if (lane == 0) {
                            const float a = sycl::native::exp(m_old - m_new);
                            sA[r] = a;
                            sL[r] = sL[r] * a + lt;
                            sM[r] = m_new;
                        }
                    }
                    sycl::group_barrier(it.get_group());

                    if constexpr (!PIPE) {
                        prefetch_rows(Kh, p.nb11, t0 + TK);
                    }

                    // O^T = diag(alpha) O^T + V^T P^T. A = V^T (8 dims x 16 keys, lane = key), B = P^T (16 keys x 16 rows)
#pragma unroll
                    for (int t = 0; t < NR16; ++t) {
                        const float a = sA[t * 16 + lane];
#pragma unroll
                        for (int x = 0; x < XV; ++x) {
                            o[t][x] *= a;
                        }
                    }
#pragma unroll 1
                    for (int kg = PIPE ? w / NB : 0; kg < ((PIPE || ALLPV || w < NPV) ? KG : 0); kg += KSUB) {
                        const int  j  = t0 + kg * 16 + lane;
                        bool       jv;
                        const int  jr = kv_row(j, jv);
                        const char *     vbp = Vh + (int64_t) jr * p.nb21;
                        const int        vp  = (ST || !ODD) ? 0 : (int) (((uintptr_t) vbp >> 1) & 1);
                        const uint32_t * vr  = (const uint32_t *) (vbp - 2 * vp);
                        fa_dpas_short8 va[XV];
                        if constexpr (F16) {
                            // plain f16 V: this sub-group owns dims w*DPS .. w*DPS+DPS (exclusive), 8 per x chunk;
                            // dword i of a chunk holds dims (base + 2i, base + 2i + 1)
#pragma unroll
                            for (int x = 0; x < XT; ++x) {
                                if (!jv) {
                                    va[x] = 0;
                                    continue;
                                }
                                const int d0 = w * DPS + x * 8;
                                if constexpr (ST) {
                                    const int w0 = (kg * 16 + lane) * SW + d0 / 2;
                                    const uint32_t c0w = sKV[w0 + 0], c1w = sKV[w0 + 1], c2w = sKV[w0 + 2], c3w = sKV[w0 + 3];
                                    va[x] = fa_dpas_short8{ (short) (c0w & 0xFFFFu), (short) (c0w >> 16),
                                                            (short) (c1w & 0xFFFFu), (short) (c1w >> 16),
                                                            (short) (c2w & 0xFFFFu), (short) (c2w >> 16),
                                                            (short) (c3w & 0xFFFFu), (short) (c3w >> 16) };
                                } else {
                                    const fa_dpas_int4 vv = *reinterpret_cast<const fa_dpas_int4 *>(vbp + d0 * 2);
                                    va[x] = fa_dpas_short8{ (short) (vv[0] & 0xFFFFu), (short) (vv[0] >> 16),
                                                            (short) (vv[1] & 0xFFFFu), (short) (vv[1] >> 16),
                                                            (short) (vv[2] & 0xFFFFu), (short) (vv[2] >> 16),
                                                            (short) (vv[3] & 0xFFFFu), (short) (vv[3] >> 16) };
                                }
                            }
                        } else {
                        uint32_t wv[NQ + 1];
                        uint32_t sc;
                        uint32_t q[NQ];
                        load_block(vr, vp, kg * 16 + lane, vb, wv);
                        fa_dpas_split_block<NQ>(wv, (vb + vp) % 2 != 0, sc, q);
                        const float dv = jv ? static_cast<float>(sycl::bit_cast<sycl::half>((uint16_t) sc)) : 0.0f;
#pragma unroll
                        for (int x = 0; x < XV; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = vd0 + x * 8 + m;
                                int       v;
                                if constexpr (Q8) {
                                    v = (int8_t) ((q[d / 4] >> (8 * (d % 4))) & 0xFF);
                                } else {
                                    const int byte = d % 16;
                                    v = (int) ((q[byte / 4] >> (8 * (byte % 4) + 4 * (d / 16))) & 0xF) - 8;
                                }
                                va[x][m] = (short) sycl::bit_cast<uint16_t>(sycl::half((float) v * dv));
                            }
                        }
                        } // else (Q8/Q4_0 V decode)
#pragma unroll
                        for (int t = 0; t < NR16; ++t) {
                            const fa_dpas_int8 pb = sP[((t * 16 + lane) * PS + kg * 16) / 16];
#pragma unroll
                            for (int x = 0; x < XV; ++x) {
                                fa_dpas_f16(va[x], pb, o[t][x]);
                            }
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    if constexpr (PIPE) {
                        if (t0 + TK < k_end) {
                            commit(); // K(t0 + TK)
                            sycl::group_barrier(it.get_group());
                        }
                    }
                }
                if constexpr (PIPE) {
                    // sKV is free after the last P.V barrier: add the O of key-group subsets 1 .. KSUB - 1 to subset 0
                    float *   red = (float *) &sKV[0];
                    const int ks  = w / NB;
                    for (int s2 = 1; s2 < KSUB; ++s2) {
                        if (ks == s2) {
#pragma unroll
                            for (int x = 0; x < XV; ++x) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    red[(vb * 16 + lane) * (QK4_0 + 1) + x * 8 + m] = o[0][x][m];
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        if (ks == 0) {
#pragma unroll
                            for (int x = 0; x < XV; ++x) {
#pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    o[0][x][m] += red[(vb * 16 + lane) * (QK4_0 + 1) + x * 8 + m];
                                }
                            }
                        }
                        sycl::group_barrier(it.get_group());
                    }
                }

#pragma unroll
                for (int t = 0; t < NR16; ++t) {
                    const int r = t * 16 + lane;
                    const int c = c0 + r / G;
                    if ((PIPE ? w < NB : (ALLPV || w < NPV)) && r < R && c < p.ne01) {
                        const int64_t jdu = ((int64_t) seq * p.ne01 + c) * p.ne02 + kvh * G + r % G;
                        const float   l   = sL[r];
#pragma unroll
                        for (int x = 0; x < XV; ++x) {
#pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                const int d = PIPE ? vb * QK4_0 + x * 8 + m : w * DPS + x * 8 + m;
                                if (p.nsplit == 1) {
                                    p.dst[jdu * D + d] = l > 0.0f ? o[t][x][m] / l : 0.0f;
                                } else {
                                    p.parts[(jdu * p.nsplit + split) * D + d] = o[t][x][m];
                                }
                            }
                        }
                    }
                }
                if (p.nsplit > 1 && tid < R && c0 + tid / G < p.ne01) {
                    const int64_t jdu = ((int64_t) seq * p.ne01 + c0 + tid / G) * p.ne02 + kvh * G + tid % G;
                    p.meta[jdu * p.nsplit + split] = sycl::float2(sM[tid], sL[tid]);
                }
            };

        struct kern_props {
            decltype(kern_raw) k;
            void               operator()(sycl::nd_item<3> it) const { k(it); }
            auto               get(sycl::ext::oneapi::experimental::properties_tag) const {
                if constexpr (LG) {
                    return sycl::ext::oneapi::experimental::properties{
                        sycl::ext::intel::experimental::grf_size<256>,
                        sycl::ext::oneapi::experimental::sub_group_size<16>
                    };
                } else {
                    return sycl::ext::oneapi::experimental::properties{
                        sycl::ext::oneapi::experimental::sub_group_size<16>
                    };
                }
            }
        };

        kern_props kern{ kern_raw };
        cgh.parallel_for(ndr, kern);
    });
}

// F16 K/V decode at head size 128. One sub-group per KV split and per group of up to 16 query heads of one KV head.
// Each lane keeps one query head and its online softmax, so all heads of the group share each K and V load.
// S = K Q^T and O^T += V^T P^T by f16 DPAS, f32 softmax and accumulation.
// KR: K/V rows are read through p.kv_rows, padding (row -1) reads row 0 and scores -inf.
template <bool KR>
static void fattn_dpas_f16_decode(const fa_dpas_params p, const int nkvh, const int ne03, dpct::queue_ptr stream) {
    constexpr int D    = 128;
    const int     ngrp = (p.G + 15) / 16;

    stream->submit([&](sycl::handler & cgh) {
        const sycl::nd_range<3> ndr({ (size_t) ne03, (size_t) nkvh * ngrp, (size_t) p.nsplit * 16 }, { 1, 1, 16 });

        auto kern_raw = [=](sycl::nd_item<3> it) {
            const int  lane  = it.get_local_id(2);
            const int  seq   = it.get_group(0);
            const int  kvh   = it.get_group(1) / ngrp;
            const int  hq    = (it.get_group(1) % ngrp) * 16 + lane;
            const bool live  = hq < p.G;
            const int  head  = kvh * p.G + (live ? hq : 0);
            const int  split = it.get_group(2);
            const int  begin = split * p.chunk;
            const int  end   = sycl::min(begin + p.chunk, p.ne11);
            const int  kr    = p.nb11 / 2;
            const int  vr    = p.nb21 / 2;

            const float *      q    = (const float *) (p.Q + seq * p.nb03 + head * p.nb02);
            const short *      kb   = (const short *) (p.K + seq * p.nb13 + kvh * p.nb12) + (int64_t) begin * kr;
            const short *      vb   = (const short *) (p.V + seq * p.nb23 + kvh * p.nb22) + (int64_t) begin * vr;
            const sycl::half * mrow = p.mask ? (const sycl::half *) (p.mask + (seq % p.ne33) * p.nb33) : nullptr;
            [[maybe_unused]] const short *   kh   = (const short *) (p.K + kvh * p.nb12);
            [[maybe_unused]] const short *   vh   = (const short *) (p.V + kvh * p.nb22);
            [[maybe_unused]] const int32_t * rows = KR ? p.kv_rows + (int64_t) seq * p.ne11 : nullptr;

            // K is read as pairs of adjacent elements, so Q is packed in the same even / odd order
            fa_dpas_int8 query[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                sycl::half16 f;
#pragma unroll
                for (int d = 0; d < 16; ++d) {
                    f[d] = live ? sycl::half(q[(j / 2) * 32 + 2 * d + j % 2]) : sycl::half(0.0f);
                }
                __builtin_memcpy(&query[j], &f, sizeof(f));
            }

            // the sink is one more key with logit sinks[head] and no value; the first key slice owns it
            const bool     sink = p.sinks && split == 0;
            float          mx   = sink ? p.sinks[head] : FA_DPAS_MINF;
            float          sum  = sink ? 1.0f : 0.0f;
            fa_dpas_float8 acc[D / 8] = {};

            for (int i = begin; i < end; i += 16, kb += 16 * kr, vb += 16 * vr) {
                // the 16 K rows of this block, and the V row of key i + lane
                const short * kp[16];
                const short * vp;
                [[maybe_unused]] bool jv[16];
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    if constexpr (KR) {
                        const int row = rows[i + r];
                        jv[r] = row >= 0;
                        kp[r] = kh + (int64_t) sycl::max(row, 0) * kr;
                    } else {
                        kp[r] = kb + r * kr;
                    }
                }
                if constexpr (KR) {
                    vp = vh + (int64_t) sycl::max(rows[i + lane], 0) * vr;
                } else {
                    vp = vb + lane * vr;
                }

                fa_dpas_float8 s[2] = {};
#pragma unroll
                for (int j = 0; j < 8; j += 2) {
#pragma unroll
                    for (int t = 0; t < 2; ++t) {
                        fa_dpas_short8 even, odd;
#pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            uint32_t pair;
                            __builtin_memcpy(&pair, kp[t * 8 + r] + j * 16 + 2 * lane, sizeof(pair));
                            even[r] = (short) pair;
                            odd[r]  = (short) (pair >> 16);
                        }
                        fa_dpas_f16(even, query[j], s[t]);
                        fa_dpas_f16(odd, query[j + 1], s[t]);
                    }
                }

                float next = mx;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float x = s[r / 8][r % 8] * p.scale + (mrow ? (float) mrow[i + r] : 0.0f);
                    if constexpr (KR) {
                        x = jv[r] ? x : -INFINITY;
                    }
                    s[r / 8][r % 8] = x;
                    next = sycl::fmax(next, x);
                }
                const float alpha = sycl::native::exp(mx - next);
                mx = next;
                sum *= alpha;
                sycl::half16 probs;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    const float w = sycl::native::exp(s[r / 8][r % 8] - mx);
                    sum += w;
                    probs[r] = sycl::half(w);
                }

                // lane r loads the values of key r
                fa_dpas_int8 b;
                __builtin_memcpy(&b, &probs, sizeof(b));
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
                    fa_dpas_short8 a;
                    __builtin_memcpy(&a, vp + d * 8, sizeof(a));
                    acc[d] *= alpha;
                    fa_dpas_f16(a, b, acc[d]);
                }
            }

            if (!live) {
                return;
            }
            const int64_t jdu = (int64_t) seq * p.ne02 + head;
            if (p.nsplit == 1) {
                const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        p.dst[jdu * D + d * 8 + m] = acc[d][m] * inv;
                    }
                }
            } else {
                p.meta[jdu * p.nsplit + split] = sycl::float2(mx, sum);
#pragma unroll
                for (int d = 0; d < D / 8; ++d) {
                    __builtin_memcpy(p.parts + (jdu * p.nsplit + split) * D + d * 8, &acc[d], sizeof(acc[d]));
                }
            }
        };

        struct kern_props {
            decltype(kern_raw) k;
            void               operator()(sycl::nd_item<3> it) const { k(it); }
            auto               get(sycl::ext::oneapi::experimental::properties_tag) const {
                return sycl::ext::oneapi::experimental::properties{
                    sycl::ext::intel::experimental::grf_size<256>,
                    sycl::ext::oneapi::experimental::sub_group_size<16>
                };
            }
        };

        kern_props kern{ kern_raw };
        cgh.parallel_for(ndr, kern);
    });
}

// DEC: launch fattn_dpas_f16_decode, NR16, TC and ST do not apply
template <int D, int NR16, int KG, int TC, int ST, bool Q8, bool F16 = false, bool PIPE = false, bool DEC = false>
static void fattn_dpas_case(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    constexpr int TK = 16 * KG;

    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * K       = dst->src[1];
    const ggml_tensor * V       = dst->src[2];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    const int ne01 = Q->ne[1];
    const int ne11 = kv_rows ? kv_rows->ne[0] : K->ne[1];
    const int nkvh = K->ne[2];
    const int ne03 = Q->ne[3];

    fa_dpas_params p;
    p.Q       = (const char *) Q->data;
    p.K       = (const char *) K->data;
    p.V       = (const char *) V->data;
    p.mask    = mask ? (const char *) mask->data : nullptr;
    p.sinks   = dst->src[4] ? (const float *) dst->src[4]->data : nullptr;
    p.kv_rows = kv_rows ? (const int32_t *) kv_rows->data : nullptr;
    p.dst     = (float *) dst->data;
    memcpy(&p.scale, (const float *) dst->op_params + 0, sizeof(float));
    p.G    = Q->ne[2] / K->ne[2];
    p.nq   = std::max(1, std::min(ne01, 16 * NR16 / p.G));
    p.nqc  = (ne01 + p.nq - 1) / p.nq;
    p.ne01 = ne01;
    p.ne02 = Q->ne[2];
    p.ne11 = ne11;
    p.ne33 = mask ? mask->ne[3] : 1;
    p.nb01 = Q->nb[1];
    p.nb02 = Q->nb[2];
    p.nb03 = Q->nb[3];
    p.nb11 = K->nb[1];
    p.nb12 = K->nb[2];
    p.nb13 = kv_rows ? 0 : K->nb[3];
    p.nb21 = V->nb[1];
    p.nb22 = V->nb[2];
    p.nb23 = kv_rows ? 0 : V->nb[3];
    p.nb31 = mask ? mask->nb[1] : 0;
    p.nb33 = mask ? mask->nb[3] : 0;

    // split the keys so that all work-groups run in one wave
    // SLM fits about 4 work-groups per Xe2 core with 16 rows, 2 with 32; the 256-register file of PIPE fits 2.
    // Xe2 core = 8 EUs, nsm = EUs / 16.
    const int xe_cores = std::max(1, ggml_sycl_info().devices[ctx.device].nsm * 2);
    // DEC: one sub-group per work-group, four 256-register threads per EU
    const int wave     = xe_cores * (DEC ? 32 : NR16 == 1 && !PIPE ? 4 : 2);
    const int nwg      = nkvh * ne03 * (DEC ? (p.G + 15) / 16 : p.nqc);
    const int ntiles   = (ne11 + TK - 1) / TK;
    int nsplit = std::max(1, std::min(wave / nwg, ntiles));
    p.chunk    = ((ntiles + nsplit - 1) / nsplit) * TK;
    nsplit     = (ne11 + p.chunk - 1) / p.chunk;
    p.nsplit   = nsplit;

    ggml_sycl_pool_alloc<float>        parts(ctx.pool());
    ggml_sycl_pool_alloc<sycl::float2> meta(ctx.pool());
    if (nsplit > 1) {
        parts.alloc((size_t) nsplit * ggml_nelements(dst));
        meta.alloc((size_t) nsplit * ggml_nrows(dst));
    }
    p.parts = parts.get();
    p.meta  = meta.get();

    dpct::queue_ptr stream = ctx.stream();

    // a grouped list holds the union of its queries' rows, then padding (row -1): stop the keys of each list at its last row
    ggml_sycl_pool_alloc<int32_t> kv_len(ctx.pool());
    if (kv_rows && ne01 > 1) {
        const int32_t * rows = p.kv_rows;
        int32_t *       len  = kv_len.alloc(ne03);
        stream->parallel_for(sycl::nd_range<1>(sycl::range<1>((size_t) ne03 * 256), sycl::range<1>(256)),
                             [=](sycl::nd_item<1> it) {
                                 const int64_t   s = it.get_group(0);
                                 const int32_t * r = rows + s * ne11;
                                 int             n = 0;
                                 for (int e = it.get_local_id(0); e < ne11; e += 256) {
                                     n = r[e] >= 0 ? e + 1 : n;
                                 }
                                 n = sycl::reduce_over_group(it.get_group(), n, sycl::maximum<int>());
                                 if (it.get_local_id(0) == 0) {
                                     len[s] = n;
                                 }
                             });
    }

    auto launch = [&](auto lg) {
        constexpr bool LG = decltype(lg)::value;
        if (kv_rows) {
            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, Q8, F16, true, PIPE>(p, kv_len.get(), nkvh, ne03, stream);
        } else {
            fattn_dpas_kernel<D, NR16, KG, TC, ST, LG, Q8, F16, false, PIPE>(p, nullptr, nkvh, ne03, stream);
        }
    };
    if constexpr (DEC) {
        static_assert(D == 128 && F16 && KG == 1 && !PIPE, "unsupported decode layout");
        if (kv_rows) {
            fattn_dpas_f16_decode<true>(p, nkvh, ne03, stream);
        } else {
            fattn_dpas_f16_decode<false>(p, nkvh, ne03, stream);
        }
    } else if constexpr (PIPE) {
        // the large register file holds PIPE's tile in flight
        launch(std::true_type{});
    } else if constexpr (NR16 == 2) {
        // the large register file pays off for 32-row launches from about 4K keys
        if (ne11 >= 4096) {
            launch(std::true_type{});
        } else {
            launch(std::false_type{});
        }
    } else {
        launch(std::false_type{});
    }

    if (nsplit > 1) {
        float *        parts_p = parts.get();
        sycl::float2 * meta_p  = meta.get();
        float *        dst_p   = (float *) dst->data;
        stream->submit([&](sycl::handler & cgh) {
            sycl::local_accessor<uint8_t, 1> lm(sycl::range<1>(nsplit * sizeof(sycl::float2)), cgh);
            cgh.parallel_for(
                sycl::nd_range<3>(sycl::range<3>(Q->ne[3], Q->ne[2], (size_t) ne01 * D), sycl::range<3>(1, 1, D)),
                [=](sycl::nd_item<3>) [[sycl::reqd_sub_group_size(16)]] {
                    flash_attn_combine_results<D>(parts_p, meta_p, dst_p, nsplit,
                                                  lm.get_multi_ptr<sycl::access::decorated::no>().get());
                });
        });
    }
}

template <bool Q8> static void fattn_dpas_dispatch(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    const int D    = K->ne[0];
    const int G    = Q->ne[2] / K->ne[2];
    const int ne01 = Q->ne[1];

    bool aligned16 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned16 = aligned16 && t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && t->nb[3] % 16 == 0 &&
                    (uintptr_t) t->data % 16 == 0;
    }

    // single token decode: staged K/V tiles are faster at long context.
    // GGML_SYCL_FA_DPAS_Q8_0_RETILE=1 re-tiles the Q8_0 arm: the staged tile halves to ~17.7 KB SLM
    // (64 keys per tile), doubling work-group co-residency -- measured +9.8-10.5% tg128 at 128k
    // context on 27B models. 0 (default) keeps 128-key tiles.
    const bool retile = g_ggml_sycl_fa_dpas_q8_0_retile;
    if (Q8 && D == 256 && ne01 == 1 && G <= 16 && retile && aligned16) {
        fattn_dpas_case<256, 1, 4, 1, 1, Q8>(ctx, dst);
        return;
    }
    if (D == 256 && ne01 == 1 && G <= 16 && aligned16) {
        fattn_dpas_case<256, 1, 8, 1, 1, Q8>(ctx, dst);
        return;
    }
    const bool rows16 = ne01 * G <= 16;
    // 256-key tiles for one row tile; 128 at head size 512 so S and the Q copy stay in SLM for the planned waves
#define FATTN_DPAS_D(D_, KG16_)                                                                        \
    case D_:                                                                                           \
        if (rows16) {                                                                                  \
            fattn_dpas_case<D_, 1, KG16_, 1, 0, Q8>(ctx, dst);                                     \
        } else {                                                                                       \
            fattn_dpas_case<D_, 2, 8, 2, 0, Q8>(ctx, dst);                                         \
        }                                                                                              \
        break;
    // q8_0 at head size 128: its 136-byte rows gather poorly per lane, stage them in SLM by coalesced dword loads
    bool aligned4 = true;
    for (const ggml_tensor * t : { K, V }) {
        aligned4 = aligned4 && t->nb[1] % 4 == 0 && t->nb[2] % 4 == 0 && t->nb[3] % 4 == 0 && (uintptr_t) t->data % 4 == 0;
    }
    if (Q8 && D == 128 && aligned4) {
        if (rows16) {
            fattn_dpas_case<128, 1, 16, 1, 2, Q8, false, true>(ctx, dst);
        } else {
            fattn_dpas_case<128, 2, 8, 2, 2, Q8>(ctx, dst);
        }
        return;
    }
    switch (D) {
        FATTN_DPAS_D( 64, 16)
        FATTN_DPAS_D( 96, 16)
        FATTN_DPAS_D(128, 16)
        FATTN_DPAS_D(256, 16)
        FATTN_DPAS_D(512, 8)
        default:
            GGML_ABORT("fattn-dpas: unsupported head size %d", D);
    }
#undef FATTN_DPAS_D
}

// F16-KV arm: multi-query batches (2..31) at all DPAS head sizes, single-token D=128 decode, plus experimental
// single-token D=256 decode (GGML_SYCL_FA_DPAS_F16_KV=1). supported() guarantees 16-byte alignment of K/V rows.
static void fattn_dpas_dispatch_f16(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];

    const int  D      = K->ne[0];
    const int  G      = Q->ne[2] / K->ne[2];
    const int  ne01   = Q->ne[1];
    const bool rows16 = ne01 * G <= 16;

    switch (D) {
        case 64:
            if (rows16) {
                fattn_dpas_case<64, 1, 8, 1, 1, false, true>(ctx, dst);
            } else {
                fattn_dpas_case<64, 2, 8, 2, 1, false, true>(ctx, dst);
            }
            break;
        case 96:
            if (rows16) {
                fattn_dpas_case<96, 1, 8, 1, 1, false, true>(ctx, dst);
            } else {
                fattn_dpas_case<96, 2, 8, 2, 1, false, true>(ctx, dst);
            }
            break;
        case 128:
            if (ne01 == 1) {
                fattn_dpas_case<128, 1, 1, 1, 0, false, true, false, true>(ctx, dst);
            } else if (rows16) {
                fattn_dpas_case<128, 1, 8, 1, 1, false, true>(ctx, dst);
            } else {
                fattn_dpas_case<128, 2, 4, 1, 1, false, true>(ctx, dst);
            }
            break;
        case 256:
            // 16-row shapes: staged 64-key tiles; 32-row shapes: unstaged 128-key tiles
            if (rows16) {
                fattn_dpas_case<256, 1, 4, 1, 1, false, true>(ctx, dst);
            } else {
                fattn_dpas_case<256, 2, 8, 2, 0, false, true>(ctx, dst);
            }
            break;
        case 512:
            if (rows16) {
                fattn_dpas_case<512, 1, 8, 1, 0, false, true>(ctx, dst);
            } else {
                fattn_dpas_case<512, 2, 8, 2, 0, false, true>(ctx, dst);
            }
            break;
        default:
            GGML_ABORT("fattn-dpas: unsupported head size %d", D);
    }
}

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    if (dst->src[1]->type == GGML_TYPE_Q8_0) {
        fattn_dpas_dispatch<true>(ctx, dst);
    } else if (dst->src[1]->type == GGML_TYPE_F16) {
        fattn_dpas_dispatch_f16(ctx, dst);
    } else {
        fattn_dpas_dispatch<false>(ctx, dst);
    }
}

#else

void ggml_sycl_flash_attn_ext_dpas(ggml_backend_sycl_context & ctx, ggml_tensor * dst) {
    GGML_UNUSED(ctx);
    GGML_UNUSED(dst);
    GGML_ABORT("fattn-dpas: not built for this target");
}

#endif // GGML_SYCL_FA_DPAS_BUILD
