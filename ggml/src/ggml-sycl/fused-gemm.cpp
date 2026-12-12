#include "fused-gemm.hpp"
#include "fused-gemm-esimd.hpp"

#include "xmx-compat.hpp"

#include <algorithm>
#include <string>
#include <tuple>
#include <mutex>
#include <set>
#include <unordered_map>

namespace mx = ggml_sycl_xmx::matrix;

// FG_ / fg_ is short for fused GEMM: the weights are dequantized inside the GEMM, into the XMX tiles.

// A k step is one 32-value weight sub-block; iq3_s and the other superblock formats split their
// superblock into steps of this width. The sub-groups of a work-group each walk their own K range
// and are summed at the end.
static constexpr int FG_BK     = QK4_NL;

// Element traits of one joint_matrix operand type. The A stage and the B pack compute in f32 and
// convert once, in registers, when they write the element, so any type costs the same one pass.
//   store: storage in SLM (A) and in the packed B buffer
//   mtype: matrix_type in matrix_combinations
//   mode:  GGML_SYCL_DYNAMIC_PRECISION value that selects this type
//   src:   ggml type that needs no conversion into this type (GGML_TYPE_COUNT: none)
//   slow:  XMX throughput class, 0 is fastest. f16 and bf16 share the DPAS rate; tf32 does half the
//          K per instruction. B60, Qwen3-30B-A3B pp512: f16 1108, bf16 1000, tf32 751 t/s
template <typename T> struct fg_elem;

template <> struct fg_elem<sycl::half> {
    using store = sycl::half;
    using pair  = sycl::half2;
    static constexpr mx::matrix_type mtype = mx::matrix_type::fp16;
    static constexpr int             mode  = GGML_SYCL_DYNAMIC_PRECISION_F16;
    static constexpr ggml_type       src   = GGML_TYPE_F16;
    static constexpr int             mant  = 10;
    static constexpr int             slow  = 0;
    static store cvt(float x) { return (store) x; }
    static pair make(float x, float y) { return pair((store) x, (store) y); }
};

// tf32 rounds to nearest even with plain bit ops: round_to_tf32 needs a SPIR-V extension that the
// DG2 AOT target rejects
static inline uint32_t fg_round_bits(float x, int drop) {
    const uint32_t u = sycl::bit_cast<uint32_t>(x);
    if ((u & 0x7f800000u) == 0x7f800000u) {
        return (u & 0x7fffffu) ? u | (1u << drop) : u; // nan stays nan
    }
    return u + ((1u << (drop - 1)) - 1) + ((u >> drop) & 1);
}

struct alignas(4) fg_bf16x2 {
    sycl::ext::oneapi::bfloat16 x, y;
};

template <> struct fg_elem<sycl::ext::oneapi::bfloat16> {
    using store = sycl::ext::oneapi::bfloat16;
    using pair  = fg_bf16x2;
    static constexpr mx::matrix_type mtype = mx::matrix_type::bf16;
    static constexpr int             mode  = GGML_SYCL_DYNAMIC_PRECISION_BF16;
    static constexpr ggml_type       src   = GGML_TYPE_BF16;
    static constexpr int             mant  = 7;
    static constexpr int             slow  = 0;
    static store cvt(float x) { return store(x); }
    static pair make(float x, float y) { return { cvt(x), cvt(y) }; }
};

// tf32 keeps f32 range and f16 mantissa, in f32 storage
template <> struct fg_elem<mx::precision::tf32> {
    using store = float;
    using pair  = sycl::float2;
    static constexpr mx::matrix_type mtype = mx::matrix_type::tf32;
    static constexpr int             mode  = GGML_SYCL_DYNAMIC_PRECISION_TF32;
    static constexpr ggml_type       src   = GGML_TYPE_COUNT;
    static constexpr int             mant  = 10;
    static constexpr int             slow  = 1;
    static store cvt(float x) { return sycl::bit_cast<float>(fg_round_bits(x, 13) & ~0x1fffu); }
    static pair make(float x, float y) { return pair(cvt(x), cvt(y)); }
};

// One joint_matrix combination (A type, B type, TM x TN x TK, sub-group size; C and D are f32) and
// the tiling built on it. A sub-group owns SG_ROWS rows of A (at least 16) and BN (at least 32)
// columns of B. A and B may differ: the device lists the pairs it supports.
template <typename TA, typename TB, int TM_, int TN_, int TK_, int SG_> struct fg_combo {
    using ta  = TA;
    using tb  = TB;
    using EA  = fg_elem<TA>;
    using EB  = fg_elem<TB>;
    using tsa = typename EA::store;
    using tsb = typename EB::store;
    static constexpr int TM = TM_;
    static constexpr int TN = TN_;
    static constexpr int TK = TK_;
    static constexpr int SG = SG_;
    static constexpr int VNNI    = 4 / sizeof(tsb);  // K rows of B packed in one 32-bit word
    static constexpr int SG_ROWS = TM > 16 ? TM : 16;
    static constexpr int RPL     = SG_ROWS / SG;     // A rows one lane decodes per k step
    static constexpr int MT      = SG_ROWS / TM;
    static constexpr int BN      = TN > 32 ? TN : 32;
    static constexpr int NT      = BN / TN;
    static constexpr int WG_SIZE = FG_KSPLIT * SG;
    static constexpr mx::layout b_layout = VNNI == 1 ? mx::layout::row_major : mx::layout::ext_intel_packed;
    // a 64-wide N is mostly padding here and a 32x64 f32 accumulator needs 128 registers per lane,
    // so it spills: 13x slower on B60
    static constexpr bool efficient = TN <= 32;
    static_assert(SG_ROWS % SG == 0 && SG_ROWS % TM == 0 && BN % TN == 0 && FG_BK % TK == 0, "bad tile");
    static_assert(BN <= GGML_SYCL_FG_MAX_N, "header gate must cover the tile width");
};

using fg_half = sycl::half;
using fg_bf16 = sycl::ext::oneapi::bfloat16;
using fg_tf32 = mx::precision::tf32;

// The combinations the ESIMD grouped GEMM (fused-gemm-esimd.cpp) stands in for: 8 x SG x 16 with f16
// or bf16 operands, the shape of one dpas, on sub-group 16 (Xe2, Xe-HPC) or 8 (Xe-HPG). Its B is
// packed and tiled as theirs is.
template <typename S> static constexpr bool fg_esimd_combo() {
    return S::TM == 8 && S::TN == S::SG && S::TK == 16 && (S::SG == 16 || S::SG == 8) &&
           std::is_same_v<typename S::ta, typename S::tb> &&
           (std::is_same_v<typename S::ta, fg_half> || std::is_same_v<typename S::ta, fg_bf16>);
}

// One bit of GGML_SYCL_XMX_GATHER_SHAPES per combination. Only combinations some device lists in
// matrix_combinations are built (appendix of sycl_ext_oneapi_matrix and the runtime's own list).
template <typename F> static void fg_visit_combo(int idx, F && f);
static constexpr int FG_N_COMBOS = 8;

// A spir64_gen AOT build (GGML_SYCL_XMX_AOT_SG) drops the combinations of the other sub-group size
// entirely: ocloc rejects even an empty kernel that asks for a sub-group size it lacks. An XMX-emulation
// build asks for hardware sub-groups of 16 (ggml_sycl_xmx::hw_sub_group_size) and keeps them all.
template <int SG> static constexpr bool fg_listed() {
#if defined(GGML_SYCL_XMX_AOT_SG) && !defined(GGML_SYCL_XMX_EMULATION)
    return SG == GGML_SYCL_XMX_AOT_SG;
#else
    return true;
#endif
}

template <typename S, typename F> static void fg_call_combo(F && f) {
    if constexpr (fg_listed<S::SG>()) {
        f(S{});
    }
}

template <typename F> static void fg_visit_combo(int idx, F && f) {
    switch (idx) {
        case 0: fg_call_combo<fg_combo<fg_half, fg_half, 8, 16, 16, 16>>(f);  break; // Xe2, Xe3, Xe-HPC
        case 1: fg_call_combo<fg_combo<fg_half, fg_half, 16, 16, 16, 16>>(f); break; // Xe2, Xe3, Xe-HPC
        case 2: fg_call_combo<fg_combo<fg_half, fg_half, 32, 64, 16, 16>>(f); break; // Xe2, Xe3, Xe-HPC
        case 3: fg_call_combo<fg_combo<fg_half, fg_half, 32, 64, 32, 16>>(f); break; // Xe2, Xe3, Xe-HPC
        case 4: fg_call_combo<fg_combo<fg_half, fg_half, 8, 8, 16, 8>>(f);    break; // Xe-HPG (Arc A), ARL-H
        case 5: fg_call_combo<fg_combo<fg_tf32, fg_tf32, 8, 16, 8, 16>>(f);   break; // Xe2, Xe3, Xe-HPC
        case 6: fg_call_combo<fg_combo<fg_bf16, fg_bf16, 8, 16, 16, 16>>(f);  break; // Xe2, Xe3, Xe-HPC
        case 7: fg_call_combo<fg_combo<fg_bf16, fg_bf16, 8, 8, 16, 8>>(f);    break; // Xe-HPG (Arc A), ARL-H
        default: GGML_ABORT("bad XMX combination %d", idx);
    }
}

// AOT with -fsycl-targets=intel_gpu_*: compile each tile body only for targets with its sub-group
// size, since IGC fails on the other ones. A JIT build keeps them all, but each combination lands in
// its own device image (joint_matrix is an optional kernel feature) and only a combination the
// device reports is launched, so the runtime never asks IGC for the others.
// (FG_AOT_SG is defined in fused-gemm.hpp, which the ESIMD kernels share)

// Upper bound on the tile count when total_rows rows are routed to n_as experts: the worst case gives
// each expert one row and fills whole tiles with the rest. The bound depends only on the shape, not
// on the routing, so the pool reuses one buffer every ubatch instead of keeping one per size seen.
static constexpr int64_t grouped_gemm_max_tiles(int64_t total_rows, int64_t n_as, int64_t BN) {
    return total_rows <= n_as ? total_rows : n_as + (total_rows - n_as) / BN;
}
// Tiles do not cross experts, so the bound is not ceil(total_rows / BN): 34 rows over 2 experts with
// BN = 16 split 17 + 17 need 2 + 2 tiles, where the ceil gives 3.
static_assert(grouped_gemm_max_tiles(34, 2, 16) == 4);

// the device lists S with an f32 accumulator and output
template <typename S> static bool fg_device_has_combo(const std::vector<mx::combination> & combinations) {
    for (const auto & c : combinations) {
        if (c.atype == S::EA::mtype && c.btype == S::EB::mtype && c.ctype == mx::matrix_type::fp32 &&
            c.dtype == mx::matrix_type::fp32 &&
            (c.max_msize >= (size_t) S::TM || c.msize == (size_t) S::TM) &&
            (c.max_nsize >= (size_t) S::TN || c.nsize == (size_t) S::TN) &&
            (c.max_ksize >= (size_t) S::TK || c.ksize == (size_t) S::TK)) {
            return true;
        }
    }
    return false;
}

template <typename T> static const char * fg_type_name() {
    return std::is_same_v<T, fg_half> ? "f16" : std::is_same_v<T, fg_bf16> ? "bf16" : "tf32";
}

static std::string fg_combo_name(int idx) {
    std::string name;
    fg_visit_combo(idx, [&](auto s) {
        using S = decltype(s);
        name = std::string(fg_type_name<typename S::ta>()) + "x" + fg_type_name<typename S::tb>() + " " +
               std::to_string(S::TM) + "x" + std::to_string(S::TN) + "x" + std::to_string(S::TK) + " sg" +
               std::to_string(S::SG);
    });
    return name;
}

// The combinations of the architectures GGML_SYCL_XMX_EMULATED_HW selects, one bit each: Xe-HPG's are those
// on sub-group 8, Xe2's those on sub-group 16
static int fg_xmx_emulated_hw_combos() {
    int m = 0;
    for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
        fg_visit_combo(idx, [&](auto s) {
            using S = decltype(s);
            if (((g_ggml_sycl_xmx_emulated_hw & GGML_SYCL_XMX_EMULATED_HW_XEHPG) && S::SG == 8) ||
                ((g_ggml_sycl_xmx_emulated_hw & GGML_SYCL_XMX_EMULATED_HW_XE2) && S::SG == 16)) {
                m |= 1 << idx;
            }
        });
    }
    return m;
}

// Combinations this build has kernels for and the device offers, one bit each: those it lists, plus
// those of the architectures GGML_SYCL_XMX_EMULATED_HW emulates (the device's own stay available), each only if
// the device has the hardware sub-group size its joint_matrix kernel launches with
// (ggml_sycl_xmx::hw_sub_group_size: emulated, a logical sub-group of 8 runs on hardware sub-groups of
// 16). Cached per device: on a mixed box the first caller's verdict is not the others'.
static int fg_device_combos(const sycl::device & dev) {
    static std::mutex                            mtx;
    static std::unordered_map<sycl::device, int> known;
    std::lock_guard<std::mutex>                  lock(mtx);
    const auto                                   it = known.find(dev);
    if (it != known.end()) {
        return it->second;
    }
    int native = 0, launchable = 0;
    try {
        const auto sg_sizes = dev.get_info<sycl::info::device::sub_group_sizes>();
        for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
            fg_visit_combo(idx, [&](auto s) {
                const size_t hw = ggml_sycl_xmx::hw_sub_group_size(decltype(s)::SG);
                if (std::find(sg_sizes.begin(), sg_sizes.end(), hw) != sg_sizes.end()) {
                    launchable |= 1 << idx;
                }
            });
        }
        const auto combinations = dev.get_info<sycl::ext::oneapi::experimental::info::device::matrix_combinations>();
        for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
            fg_visit_combo(idx, [&](auto s) {
                if (fg_device_has_combo<decltype(s)>(combinations)) {
                    native |= 1 << idx;
                }
            });
        }
    } catch (const sycl::exception &) {
        native = 0; // no XMX
    }
    const int emulated  = fg_xmx_emulated_hw_combos();
    const int available = (native | emulated) & launchable;
    GGML_LOG_INFO("%s: %s: XMX dequant-GEMM combinations available 0x%x (emulated 0x%x), allowed 0x%x\n", __func__,
                  dev.get_info<sycl::info::device::name>().c_str(), available, available & ~native,
                  g_ggml_sycl_xmx_gather_shapes);
    known.emplace(dev, available);
    return available;
}

// Rank of combination S for a src1 of type src1_type, lower is better. Order:
//  1. throughput: a tile that does not spill, then the fastest type class of A and B
//  2. B type equal to the src1 type, so the pack is a plain copy
//  3. B at least as precise as f16
//  4. the device's native DPAS tile (8 x SG x 32 bytes of K), then the largest M x K
// A costs nothing to convert: the A stage emits any type at the same cost.
template <typename S> static int64_t fg_rank(ggml_type src1_type) {
    const int64_t spills  = !S::efficient;
    const int64_t slow    = std::max(S::EA::slow, S::EB::slow);
    const int64_t convert = S::EB::src != src1_type;
    const int64_t lossy   = S::EB::mant < 10;
    const int64_t foreign = !(S::TM == 8 && S::TN == S::SG);
    const int64_t mk      = 1024 - S::TM * S::TK;
    return ((((spills * 2 + slow) * 2 + convert) * 2 + lossy) * 2 + foreign) * 2048 + mk;
}

// whether XMX operands of type mode (a GGML_SYCL_DYNAMIC_PRECISION value) meet the src1 request
// [TAG_GGML_PREC]. f16 lacks the f32 range that BF16 and F32 ask for; an F32 request goes only as far
// down as GGML_SYCL_DYNAMIC_REQUIRED_PRECISION allows.
static bool fg_mode_meets(int mode, int32_t src1_prec) {
    if (src1_prec == GGML_PREC_UNDEFINED || src1_prec >= GGML_PREC_F16) {
        return true;
    }
    if (src1_prec >= GGML_PREC_BF16) {
        return mode != GGML_SYCL_DYNAMIC_PRECISION_F16;
    }
    switch (g_ggml_sycl_dynamic_required_precision) {
        case GGML_SYCL_DYNAMIC_PRECISION_TF32: return mode == GGML_SYCL_DYNAMIC_PRECISION_TF32;
        case GGML_SYCL_DYNAMIC_PRECISION_BF16: return mode != GGML_SYCL_DYNAMIC_PRECISION_F16;
        default:                               return false;
    }
}

// whether XMX operands of type mode hold every value of a src0 of type src0_type: f16 lacks the range
// of BF16 weights, which would overflow to inf above 65504.
static bool fg_mode_holds_src0(int mode, ggml_type src0_type) {
    return !(src0_type == GGML_TYPE_BF16 && mode == GGML_SYCL_DYNAMIC_PRECISION_F16);
}

// Best allowed combination for this call, or -1 if none. The type is GGML_SYCL_DYNAMIC_PRECISION if it
// meets the src1 request and holds src0; if not, bf16 then tf32 for a BF16 request or a BF16 src0
// (fastest first) and tf32 then bf16 for an F32 request (most mantissa first).
static int fg_pick_combo(dpct::queue_ptr stream, ggml_type src0_type, ggml_type src1_type, int32_t src1_prec) {
    const sycl::device dev     = stream->get_device();
    const int          allowed = fg_device_combos(dev) & g_ggml_sycl_xmx_gather_shapes;
    const bool         f32_req = src1_prec != GGML_PREC_UNDEFINED && src1_prec < GGML_PREC_BF16;
    const int          modes[] = {
        g_ggml_sycl_dynamic_precision,
        f32_req ? GGML_SYCL_DYNAMIC_PRECISION_TF32 : GGML_SYCL_DYNAMIC_PRECISION_BF16,
        f32_req ? GGML_SYCL_DYNAMIC_PRECISION_BF16 : GGML_SYCL_DYNAMIC_PRECISION_TF32,
    };
    int     best      = -1;
    int64_t best_rank = 0;
    for (int i = 0; i < 3 && best < 0; ++i) {
        const int mode = modes[i];
        if (!fg_mode_meets(mode, src1_prec) || !fg_mode_holds_src0(mode, src0_type)) {
            continue;
        }
        for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
            if (!(allowed & (1 << idx))) {
                continue;
            }
            fg_visit_combo(idx, [&](auto s) {
                using S = decltype(s);
                if (S::EA::mode != mode || S::EB::mode != mode) {
                    return;
                }
                const int64_t rank = fg_rank<S>(src1_type);
                if (best < 0 || rank < best_rank) {
                    best      = idx;
                    best_rank = rank;
                }
            });
        }
    }
    // log each distinct decision once
    static std::mutex                                      mtx;
    static std::set<std::tuple<size_t, int, int, int32_t, int>> seen;
    std::lock_guard<std::mutex>                            lock(mtx);
    if (seen.emplace(std::hash<sycl::device>{}(dev), (int) src0_type, (int) src1_type, src1_prec, best).second) {
        GGML_LOG_INFO("%s: src0 %s, src1 %s, src1 prec %d -> %s\n", __func__, ggml_type_name(src0_type),
                      ggml_type_name(src1_type), src1_prec,
                      best >= 0 ? fg_combo_name(best).c_str() : "none (library GEMM)");
    }
    return best;
}

// src1 [N][K] -> packed [K/V][Npad][V] so B tiles load straight from global memory
template <typename E, typename T_src>
static void fused_gemm_pack_b(const T_src * y, typename E::store * packed, int N, int Npad, int K,
                              dpct::queue_ptr stream) {
    constexpr int V   = 4 / sizeof(typename E::store);
    const int     kqs = K / V;
    stream->parallel_for(sycl::range<1>((size_t) Npad * kqs), [=](sycl::id<1> id) {
        const int idx = id[0];
        const int n   = idx / kqs;
        const int kq  = idx - n * kqs;
        typename E::store vals[V] = {};
        if (n < N) {
            const T_src * src = y + (size_t) n * K + V * kq;
#pragma unroll
            for (int v = 0; v < V; ++v) {
                vals[v] = E::cvt((float) src[v]);
            }
        }
        typename E::store * out = packed + ((size_t) kq * Npad + n) * V;
#pragma unroll
        for (int v = 0; v < V; ++v) {
            out[v] = vals[v];
        }
    });
}

// A stage: one lane owns one row and decodes FG_BK values of it per k step, with every scale
// folded into the value so the mad below sees plain A elements. One fg_a<format> per weight format,
// reading the block's fields through fg_at in either layout (ggml_sycl_layout in fused-gemm.hpp).
// values per stored block, so a row of K values is K/qk blocks
template <typename block_q_t> struct fg_block_traits;
template <> struct fg_block_traits<block_iq4_nl> { static constexpr int qk = QK4_NL; };
template <> struct fg_block_traits<block_iq3_s>  { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq3_xxs> { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq4_xs>  { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq2_xxs> { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq2_xs>  { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq2_s>   { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq1_s>   { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_iq1_m>   { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q8_0>    { static constexpr int qk = QK8_0; };
template <> struct fg_block_traits<block_q2_K>    { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q3_K>    { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q4_K>    { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q5_K>    { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q6_K>    { static constexpr int qk = QK_K; };
template <> struct fg_block_traits<block_q4_0>    { static constexpr int qk = QK4_0; };
template <> struct fg_block_traits<block_q4_1>    { static constexpr int qk = QK4_1; };
template <> struct fg_block_traits<block_q5_0>    { static constexpr int qk = QK5_0; };
template <> struct fg_block_traits<block_q5_1>    { static constexpr int qk = QK5_1; };
template <> struct fg_block_traits<block_q1_0>    { static constexpr int qk = QK1_0; };
template <> struct fg_block_traits<block_q2_0>    { static constexpr int qk = QK2_0; };
template <> struct fg_block_traits<block_mxfp4>   { static constexpr int qk = QK_MXFP4; };
template <> struct fg_block_traits<block_nvfp4>   { static constexpr int qk = QK_NVFP4; };
template <> struct fg_block_traits<sycl::half>    { static constexpr int qk = 1; };
template <> struct fg_block_traits<sycl::ext::oneapi::bfloat16> { static constexpr int qk = 1; };

// Where a block's fields are: in the canonical layout at their offset in the block, in the reorder
// (SoA) layout in their streams over the nblocks blocks of the matrix (of the expert slice for
// MUL_MAT_ID). f<F>(inner) is byte `inner` of field F of the block.
template <typename T, bool reordered> struct fg_at;

template <typename T> struct fg_at<T, false> {
    using L = ggml_sycl_layout<T>;
    const uint8_t * b;

    template <int F> const __dpct_inline__ uint8_t * f(const int inner = 0) const { return b + L::seg[F].aos + inner; }
};

template <typename T> struct fg_at<T, true> {
    using L = ggml_sycl_layout<T>;
    const uint8_t * x;
    size_t          nblocks;
    size_t          ib;

    template <int F> const __dpct_inline__ uint8_t * f(const int inner = 0) const {
        return x + nblocks * ggml_sycl_layout_pre<L>(F) + ib * ggml_sycl_layout_stride<L>(F) + ggml_sycl_layout_off<L>(F) +
               inner;
    }
};

// fields read as values: halves and the 16-bit words sit on even bytes in both layouts, a dword may
// not (q5_0's qh is at offset 2), so it is read as bytes
static __dpct_inline__ float fg_f16(const uint8_t * p) {
    return (float) sycl::bit_cast<sycl::half>(*(const uint16_t *) p);
}

static __dpct_inline__ uint16_t fg_u16(const uint8_t * p) {
    return *(const uint16_t *) p;
}

static __dpct_inline__ uint32_t fg_u32(const uint8_t * p) {
    return fg_u16(p) | ((uint32_t) fg_u16(p + 2) << 16);
}

// N bytes of a field in registers, loaded once in 16-bit words: the decodes then pick their values
// from them instead of loading a byte per value
template <int N> struct fg_bytes {
    uint8_t b[N];
};

template <int N> static __dpct_inline__ fg_bytes<N> fg_load(const uint8_t * p) {
    fg_bytes<N> r;
#pragma unroll
    for (int i = 0; i < N / 2; ++i) {
        ((uint16_t *) r.b)[i] = fg_u16(p + 2 * i);
    }
    return r;
}

template <typename T> struct fg_a;

// The A stages of the iq formats are the dequantize_block_iq* kernels rewritten for one k step.
// There a work-item handled one quarter (il) of one 32-wide sub-block (ib); here one lane produces
// the whole step, so il becomes a loop and ib is the k step j inside the superblock. Each quarter
// yields 8 consecutive values, i.e. 4 pairs at a[4*il], so nothing larger than 8 floats is ever live.
template <typename E>
static __dpct_inline__ void fg_pack_quarter(const float * __restrict__ t, typename E::pair * a, int il) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        a[4 * il + j] = E::make(t[2 * j], t[2 * j + 1]);
    }
}

template <> struct fg_a<block_iq4_nl> {
    template <typename E, typename P> static __dpct_inline__ void stage(const P & p, const int, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_iq4_nl>;
        const float     d  = fg_f16(p.template f<L::D>());
        const auto      qb = fg_load<16>(p.template f<L::QS>());
        const uint8_t * qs = qb.b;
#pragma unroll
        for (int j = 0; j < QK4_NL / 2; j += 2) {
            const uint8_t q0 = qs[j];
            const uint8_t q1 = qs[j + 1];
            a[j / 2]         = E::make(d * kvalues_iq4nl[q0 & 0xf], d * kvalues_iq4nl[q1 & 0xf]);
            a[j / 2 + 8]     = E::make(d * kvalues_iq4nl[q0 >> 4], d * kvalues_iq4nl[q1 >> 4]);
        }
    }
};

// iq3_s: k step j is sub-block j of the superblock; grid entries are taken as dwords and the sign
// bit is a plain shift, as in dequantize_block_iq3_s
template <> struct fg_a<block_iq3_s> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib8, typename E::pair * a) {
        using L               = ggml_sycl_layout<block_iq3_s>;
        const uint8_t * qs    = p.template f<L::QS>(8 * ib8);
        const int       qh    = *p.template f<L::QH>(ib8);
        const uint8_t * signs = p.template f<L::SG>(4 * ib8);
        const float     d =
            fg_f16(p.template f<L::D>()) * (1 + 2 * ((*p.template f<L::SC>(ib8 / 2) >> (4 * (ib8 % 2))) & 0xf));
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint32_t grid1 = iq3s_grid[qs[2 * il + 0] | ((qh << (8 - 2 * il)) & 256)];
            const uint32_t grid2 = iq3s_grid[qs[2 * il + 1] | ((qh << (7 - 2 * il)) & 256)];
            const int      sg    = signs[il];
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float g1a = (float) ((grid1 >> (16 * j + 0)) & 0xff);
                const float g1b = (float) ((grid1 >> (16 * j + 8)) & 0xff);
                const float g2a = (float) ((grid2 >> (16 * j + 0)) & 0xff);
                const float g2b = (float) ((grid2 >> (16 * j + 8)) & 0xff);
                const int   s   = 2 * j;
                a[4 * il + j] =
                    E::make(d * ((sg & (1 << (s + 0))) ? -g1a : g1a), d * ((sg & (1 << (s + 1))) ? -g1b : g1b));
                a[4 * il + j + 2] =
                    E::make(d * ((sg & (1 << (s + 4))) ? -g2a : g2a), d * ((sg & (1 << (s + 5))) ? -g2b : g2b));
            }
        }
    }
};

template <> struct fg_a<block_iq4_xs> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_iq4_xs>;
        // low nibbles fill the first half of the step, high nibbles the second, so the two halves
        // land at a[0..7] and a[8..15] and no quarter loop is needed
        const int       sl = (*p.template f<L::SL>(ib / 2) >> (4 * (ib % 2))) & 0xf;
        const int       sh = (fg_u16(p.template f<L::SH>()) >> (2 * ib)) & 3;
        const float     d  = fg_f16(p.template f<L::D>()) * ((sl | (sh << 4)) - 32);
        const uint8_t * q4 = p.template f<L::QS>(16 * ib);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a[j]     = E::make(d * kvalues_iq4nl[q4[2 * j] & 0xf], d * kvalues_iq4nl[q4[2 * j + 1] & 0xf]);
            a[8 + j] = E::make(d * kvalues_iq4nl[q4[2 * j] >> 4], d * kvalues_iq4nl[q4[2 * j + 1] >> 4]);
        }
    }
};

template <> struct fg_a<block_iq3_xxs> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L               = ggml_sycl_layout<block_iq3_xxs>;
        const uint8_t * q3    = p.template f<L::QS>(8 * ib);
        const uint32_t  aux32 = fg_u32(p.template f<L::QS>(QK_K / 4 + 4 * ib));
        const float     d     = fg_f16(p.template f<L::D>()) * (0.5f + (aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t * grid1 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 0]);
            const uint8_t * grid2 = (const uint8_t *) (iq3xxs_grid + q3[2 * il + 1]);
            const uint8_t   signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
            float           t[8];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                t[j + 0] = d * grid1[j] * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f);
                t[j + 4] = d * grid2[j] * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

template <> struct fg_a<block_iq2_xxs> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L               = ggml_sycl_layout<block_iq2_xxs>;
        const uint8_t * aux8  = p.template f<L::QS>(8 * ib);
        const uint32_t  aux32 = fg_u32(aux8 + 4);
        const float     d     = fg_f16(p.template f<L::D>()) * (0.5f + (aux32 >> 28)) * 0.25f;
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t * grid  = (const uint8_t *) (iq2xxs_grid + aux8[il]);
            const uint8_t   signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
            float           t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

template <> struct fg_a<block_iq2_xs> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_iq2_xs>;
        const uint8_t * q2 = p.template f<L::QS>(8 * ib);
        const float     db = fg_f16(p.template f<L::D>());
        const int       sc = *p.template f<L::SC>(ib);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint16_t  q     = fg_u16(q2 + 2 * il);
            const uint8_t * grid  = (const uint8_t *) (iq2xs_grid + (q & 511));
            const float     d     = db * (0.5f + ((sc >> (4 * (il / 2))) & 0xf)) * 0.25f;
            const uint8_t   signs = ksigns_iq2xs[q >> 9];
            float           t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

template <> struct fg_a<block_iq2_s> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_iq2_s>;
        const uint8_t * qs = p.template f<L::QS>();
        const int       qh = *p.template f<L::QH>(ib);
        const int       sc = *p.template f<L::SC>(ib);
        const float     db = fg_f16(p.template f<L::D>());
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const uint8_t * grid  = (const uint8_t *) (iq2s_grid + (qs[4 * ib + il] | ((qh << (8 - 2 * il)) & 0x300)));
            const float     d     = db * (0.5f + ((sc >> (4 * (il / 2))) & 0xf)) * 0.25f;
            const uint8_t   signs = qs[QK_K / 8 + 4 * ib + il];
            float           t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

template <> struct fg_a<block_iq1_s> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L               = ggml_sycl_layout<block_iq1_s>;
        const uint8_t * qs    = p.template f<L::QS>(4 * ib);
        const uint16_t  qh    = fg_u16(p.template f<L::QH>(2 * ib));
        const float     delta = qh & 0x8000 ? -1 - IQ1S_DELTA : -1 + IQ1S_DELTA;
        const float     d     = fg_f16(p.template f<L::D>()) * (2 * ((qh >> 12) & 7) + 1);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            uint32_t       grid32[2];
            const int8_t * q = (const int8_t *) grid32;
            grid32[0]        = iq1s_grid_gpu[qs[il] | (((qh >> (3 * il)) & 7) << 8)];
            grid32[1]        = (grid32[0] >> 4) & 0x0f0f0f0f;
            grid32[0] &= 0x0f0f0f0f;
            float t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * (q[j] + delta);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

template <> struct fg_a<block_iq1_m> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_iq1_m>;
        const uint8_t * qs = p.template f<L::QS>(4 * ib);
        const uint8_t * qh = p.template f<L::QH>(2 * ib);
        uint16_t        sc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            sc[i] = fg_u16(p.template f<L::SC>(2 * i));
        }
        iq1m_scale_t scale;
        scale.u16 = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
#pragma unroll
        for (int il = 0; il < 4; ++il) {
            const int      ib16  = 2 * ib + il / 2;
            const float    d     = (float) scale.f16 * (2 * ((sc[ib16 / 4] >> (3 * (ib16 % 4))) & 0x7) + 1);
            const float    delta = qh[il / 2] & (0x08 << (4 * (il % 2))) ? -1 - IQ1M_DELTA : -1 + IQ1M_DELTA;
            uint32_t       grid32[2];
            const int8_t * q = (const int8_t *) grid32;
            grid32[0]        = iq1s_grid_gpu[qs[il] | (((qh[il / 2] >> (4 * (il % 2))) & 7) << 8)];
            grid32[1]        = (grid32[0] >> 4) & 0x0f0f0f0f;
            grid32[0] &= 0x0f0f0f0f;
            float t[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                t[j] = d * (q[j] + delta);
            }
            fg_pack_quarter<E>(t, a, il);
        }
    }
};

// q8_0 and the k-quants: each decode takes the fields of one 32-value sub-block, as in dequantize.hpp
template <typename E>
static __dpct_inline__ void fg_decode_q8_0(const int8_t * __restrict__ qs, const float d, typename E::pair * a) {
#pragma unroll
    for (int j = 0; j < QK8_0 / 2; ++j) {
        a[j] = E::make(d * qs[2 * j], d * qs[2 * j + 1]);
    }
}

// same unpack as get_scale_min_k4() in dequantize.hpp
static __dpct_inline__ void fg_scale_min_k4(const int j, const uint8_t * __restrict__ q, uint8_t & d, uint8_t & m) {
    if (j < 4) {
        d = q[j] & 63;
        m = q[j + 4] & 63;
    } else {
        d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4);
    }
}

template <typename E>
static __dpct_inline__ void fg_decode_q2_K(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ scales,
                                           const float d, const float dmin, const int ib, typename E::pair * a) {
    const uint8_t * q = qs + 32 * (ib / 4);
    const int shift = 2 * (ib % 4);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint8_t sc = scales[2 * ib + j / 8];
        const float dl = d * (sc & 0xF);
        const float ml = dmin * (sc >> 4);
        a[j] = E::make(dl * ((q[2 * j] >> shift) & 3) - ml,
                       dl * ((q[2 * j + 1] >> shift) & 3) - ml);
    }
}

// scales of the two 16-value halves of sub-block ib
static __dpct_inline__ void fg_q3_K_dl(const uint8_t * __restrict__ scales, const float d, const int ib, float * dl) {
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int s  = 2 * ib + i;
        const int sc = ((scales[s % 8] >> (4 * (s / 8))) & 0xF) | (((scales[8 + s % 4] >> (2 * (s / 4))) & 3) << 4);
        dl[i] = d * (sc - 32);
    }
}

template <typename E>
static __dpct_inline__ void fg_decode_q3_K(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ hmask,
                                           const uint8_t * __restrict__ scales, const float d, const int ib,
                                           typename E::pair * a) {
    // block_q3_K is 110 bytes, so qs and hmask are only 2-byte aligned
    const uint16_t * q = (const uint16_t *) (qs + 32 * (ib / 4));
    const uint16_t * h = (const uint16_t *) hmask;
    const int shift = 2 * (ib % 4);
    float dl[2];
    fg_q3_K_dl(scales, d, ib, dl);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        // per byte: 2 low bits, plus 4 if the hmask bit is set, minus 4
        const uint32_t v = ((q[j] >> shift) & 0x0303u) | (((h[j] >> ib) & 0x0101u) << 2);
        a[j] = E::make(dl[j / 8] * ((int) (v & 0xFF) - 4), dl[j / 8] * ((int) (v >> 8) - 4));
    }
}

// q4_K sub-block ib (0..7) uses scale/min pair ib and the low (even ib) or high (odd ib) nibbles of
// qs[32 * (ib / 2) ...], as in dequantize_row_q4_K
template <typename E>
static __dpct_inline__ void fg_decode_q4_K(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ scales,
                                           const sycl::half2 dm, const int ib, typename E::pair * a) {
    uint8_t sc, mb;
    fg_scale_min_k4(ib, scales, sc, mb);
    const float     d     = (float) dm[0] * sc;
    const float     m     = (float) dm[1] * mb;
    const uint8_t * q     = qs + 32 * (ib / 2);
    const int       shift = 4 * (ib % 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        a[j] = E::make(d * ((q[2 * j] >> shift) & 0xF) - m, d * ((q[2 * j + 1] >> shift) & 0xF) - m);
    }
}

// q5_K: q4_K plus one high bit per value, bit ib of qh[l]
template <typename E>
static __dpct_inline__ void fg_decode_q5_K(const uint8_t * __restrict__ qs, const uint8_t * __restrict__ qh,
                                           const uint8_t * __restrict__ scales, const sycl::half2 dm, const int ib,
                                           typename E::pair * a) {
    uint8_t sc, mb;
    fg_scale_min_k4(ib, scales, sc, mb);
    const float     d     = (float) dm[0] * sc;
    const float     m     = (float) dm[1] * mb;
    const uint8_t * q     = qs + 32 * (ib / 2);
    const int       shift = 4 * (ib % 2);
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int l = 2 * j;
        a[j] = E::make(d * (((q[l] >> shift) & 0xF) | (((qh[l] >> ib) & 1) << 4)) - m,
                       d * (((q[l + 1] >> shift) & 0xF) | (((qh[l + 1] >> ib) & 1) << 4)) - m);
    }
}

// q6_K: sub-block ib is quarter r = ib % 4 of half h = ib / 4. The half selects ql + 64h, qh + 32h
// and scales + 8h; the quarter selects ql + 32(r & 1), the ql nibble r / 2, the qh bit pair r and
// scales + 2r, as in dequantize_row_q6_K. The scale changes at value 16 of the sub-block.
template <typename E>
static __dpct_inline__ void fg_decode_q6_K(const uint8_t * __restrict__ ql, const uint8_t * __restrict__ qh,
                                           const int8_t * __restrict__ scales, const float d, const int ib,
                                           typename E::pair * a) {
    const int       h  = ib / 4;
    const int       r  = ib % 4;
    const uint8_t * q  = ql + 64 * h + 32 * (r & 1);
    const uint8_t * hb = qh + 32 * h;
    const int8_t *  sc = scales + 8 * h + 2 * r;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int   l  = 2 * j;
        const float dl = d * sc[j / 8];
        const int   q0 = (((q[l] >> (4 * (r / 2))) & 0xF) | (((hb[l] >> (2 * r)) & 3) << 4)) - 32;
        const int   q1 = (((q[l + 1] >> (4 * (r / 2))) & 0xF) | (((hb[l + 1] >> (2 * r)) & 3) << 4)) - 32;
        a[j] = E::make(dl * q0, dl * q1);
    }
}

template <> struct fg_a<block_q8_0> {
    template <typename E, typename P> static __dpct_inline__ void stage(const P & p, const int, typename E::pair * a) {
        using L = ggml_sycl_layout<block_q8_0>;
        fg_decode_q8_0<E>((const int8_t *) p.template f<L::QS>(), fg_f16(p.template f<L::D>()), a);
    }
};

template <> struct fg_a<block_q2_K> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L = ggml_sycl_layout<block_q2_K>;
        fg_decode_q2_K<E>(p.template f<L::QS>(), p.template f<L::SC>(), fg_f16(p.template f<L::DM>()),
                          fg_f16(p.template f<L::DM>(2)), ib, a);
    }
};

template <> struct fg_a<block_q3_K> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L = ggml_sycl_layout<block_q3_K>;
        fg_decode_q3_K<E>(p.template f<L::QS>(), p.template f<L::HM>(), p.template f<L::SC>(),
                          fg_f16(p.template f<L::D>()), ib, a);
    }
};

template <> struct fg_a<block_q4_K> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L = ggml_sycl_layout<block_q4_K>;
        fg_decode_q4_K<E>(p.template f<L::QS>(), p.template f<L::SC>(), *(const sycl::half2 *) p.template f<L::DM>(),
                          ib, a);
    }
};

template <> struct fg_a<block_q5_K> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L = ggml_sycl_layout<block_q5_K>;
        fg_decode_q5_K<E>(p.template f<L::QS>(), p.template f<L::QH>(), p.template f<L::SC>(),
                          *(const sycl::half2 *) p.template f<L::DM>(), ib, a);
    }
};

template <> struct fg_a<block_q6_K> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int ib, typename E::pair * a) {
        using L = ggml_sycl_layout<block_q6_K>;
        fg_decode_q6_K<E>(p.template f<L::QL>(), p.template f<L::QH>(), (const int8_t *) p.template f<L::SC>(),
                          fg_f16(p.template f<L::D>()), ib, a);
    }
};

// The formats below are one value lambda each: a[i] = (v(2 i), v(2 i + 1)) for k in [0, 32) of the k step.
// The formats below are one value lambda each: a[i] = (v(2 i), v(2 i + 1)) for k in [0, 32) of the k step.
template <typename E, typename V> static __dpct_inline__ void fg_stage_values(V && v, typename E::pair * a) {
#pragma unroll
    for (int i = 0; i < FG_BK / 2; ++i) {
        a[i] = E::make(v(2 * i), v(2 * i + 1));
    }
}

// 32-value blocks of nibbles: byte j holds k = j (low nibble) and k = j + 16 (high nibble)
static __dpct_inline__ int fg_nibble(const uint8_t * qs, const int k) {
    return (k < 16 ? qs[k] : qs[k - 16] >> 4) & 0xf;
}

// q5_0 / q5_1: bit k of qh is the fifth bit of value k
static __dpct_inline__ int fg_q5_code(const uint8_t * qs, const uint32_t qh, const int k) {
    return fg_nibble(qs, k) | (int) (((qh >> k) & 1) << 4);
}

template <> struct fg_a<block_q4_0> {
    template <typename E, typename P> static __dpct_inline__ void stage(const P & p, const int, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_q4_0>;
        const auto      qb = fg_load<16>(p.template f<L::QS>());
        const uint8_t * qs = qb.b;
        const float     d  = fg_f16(p.template f<L::D>());
        fg_stage_values<E>([&](int k) { return d * (fg_nibble(qs, k) - 8); }, a);
    }
};

template <> struct fg_a<block_q4_1> {
    template <typename E, typename P> static __dpct_inline__ void stage(const P & p, const int, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_q4_1>;
        const auto      qb = fg_load<16>(p.template f<L::QS>());
        const uint8_t * qs = qb.b;
        const float     d = fg_f16(p.template f<L::DM>()), m = fg_f16(p.template f<L::DM>(2));
        fg_stage_values<E>([&](int k) { return d * fg_nibble(qs, k) + m; }, a);
    }
};

template <> struct fg_a<block_q5_0> {
    template <typename E, typename P> static __dpct_inline__ void stage(const P & p, const int, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_q5_0>;
        const auto      qb = fg_load<16>(p.template f<L::QS>());
        const uint8_t * qs = qb.b;
        const uint32_t  qh = fg_u32(p.template f<L::QH>());
        const float     d  = fg_f16(p.template f<L::D>());
        fg_stage_values<E>([&](int k) { return d * (fg_q5_code(qs, qh, k) - 16); }, a);
    }
};

template <> struct fg_a<block_q5_1> {
    template <typename E, typename P> static __dpct_inline__ void stage(const P & p, const int, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_q5_1>;
        const auto      qb = fg_load<16>(p.template f<L::QS>());
        const uint8_t * qs = qb.b;
        const uint32_t  qh = fg_u32(p.template f<L::QH>());
        const float     d = fg_f16(p.template f<L::DM>()), m = fg_f16(p.template f<L::DM>(2));
        fg_stage_values<E>([&](int k) { return d * fg_q5_code(qs, qh, k) + m; }, a);
    }
};

template <typename E>
static __dpct_inline__ void fg_decode_mxfp4(const uint8_t * __restrict__ qs, const uint8_t e, typename E::pair * a) {
    const float d = 0.5f * ggml_sycl_e8m0_to_fp32(e);
    fg_stage_values<E>([&](int k) { return d * kvalues_mxfp4[fg_nibble(qs, k)]; }, a);
}

template <> struct fg_a<block_mxfp4> {
    template <typename E, typename P> static __dpct_inline__ void stage(const P & p, const int, typename E::pair * a) {
        using L = ggml_sycl_layout<block_mxfp4>;
        fg_decode_mxfp4<E>(p.template f<L::QS>(), *p.template f<L::E>(), a);
    }
};

// q1_0: 128 values per block, four k steps; bit k % 8 of byte k / 8 of the step picks +d or -d
template <> struct fg_a<block_q1_0> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int j, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_q1_0>;
        const uint8_t * qs = p.template f<L::QS>(j * (FG_BK / 8));
        const float     d  = fg_f16(p.template f<L::D>());
        fg_stage_values<E>([&](int k) { return (qs[k / 8] >> (k % 8)) & 1 ? d : -d; }, a);
    }
};

// q2_0: 64 values per block, two k steps; two bits per value, (q - 1) * d
template <> struct fg_a<block_q2_0> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int j, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_q2_0>;
        const uint8_t * qs = p.template f<L::QS>(j * (FG_BK / 4));
        const float     d  = fg_f16(p.template f<L::D>());
        fg_stage_values<E>([&](int k) { return d * (((qs[k / 4] >> (2 * (k % 4))) & 3) - 1); }, a);
    }
};

// nvfp4: 64 values per block, two k steps of two 16-value sub-blocks with a UE4M3 scale each; byte j of
// a sub-block holds its value j (low nibble) and j + 8 (high nibble)
template <> struct fg_a<block_nvfp4> {
    template <typename E, typename P>
    static __dpct_inline__ void stage(const P & p, const int j, typename E::pair * a) {
        using L            = ggml_sycl_layout<block_nvfp4>;
        const int       s0 = j * (FG_BK / QK_NVFP4_SUB);
        const uint8_t * qs = p.template f<L::QS>(s0 * (QK_NVFP4_SUB / 2));
        const float     d0 = ggml_sycl_ue4m3_to_fp32(*p.template f<L::D>(s0));
        const float     d1 = ggml_sycl_ue4m3_to_fp32(*p.template f<L::D>(s0 + 1));
        fg_stage_values<E>(
            [&](int k) {
                const uint8_t q = qs[(k / QK_NVFP4_SUB) * (QK_NVFP4_SUB / 2) + k % (QK_NVFP4_SUB / 2)];
                return (k < QK_NVFP4_SUB ? d0 : d1) *
                       kvalues_mxfp4[(k % QK_NVFP4_SUB) < QK_NVFP4_SUB / 2 ? q & 0xf : q >> 4];
            },
            a);
    }
};

// f16 / bf16 weights: nothing to decode, one k step is 32 consecutive values; no reorder layout
template <typename E>
static __dpct_inline__ void fg_stage_plain(const sycl::half * __restrict__ xrow, const int kb, typename E::pair * a) {
    fg_stage_values<E>([&](int k) { return (float) xrow[kb * FG_BK + k]; }, a);
}

template <typename E>
static __dpct_inline__ void fg_stage_plain(const sycl::ext::oneapi::bfloat16 * __restrict__ xrow,
                                           const int          kb,
                                           typename E::pair * a) {
    fg_stage_values<E>([&](int k) { return (float) xrow[kb * FG_BK + k]; }, a);
}

// a plain f16 / bf16 matrix rather than a format with a layout table
template <typename T> static constexpr bool fg_plain_type() {
    return std::is_same_v<T, sycl::half> || std::is_same_v<T, sycl::ext::oneapi::bfloat16>;
}

// The formats whose backend reorder (reorder_qw) writes the streams of their layout table. A reordered
// weight of another format is declined: its reorder, if it has one (iq3_s, iq3_xxs for the mat-vec),
// is laid out for another kernel.
template <typename T> static constexpr bool fg_reorder_layout() {
    return std::is_same_v<T, block_q8_0> || std::is_same_v<T, block_q2_K> || std::is_same_v<T, block_q3_K> ||
           std::is_same_v<T, block_q4_K> || std::is_same_v<T, block_q5_K> || std::is_same_v<T, block_q6_K> ||
           std::is_same_v<T, block_iq3_xxs> || std::is_same_v<T, block_iq3_s> || std::is_same_v<T, block_iq2_xxs> ||
           std::is_same_v<T, block_iq2_xs> || std::is_same_v<T, block_iq2_s> || std::is_same_v<T, block_iq4_nl> ||
           std::is_same_v<T, block_iq4_xs> || std::is_same_v<T, block_mxfp4>;
}

// one SG_ROWS x BN output tile: B columns [b0, b0 + BN) of packed_b go to dst columns [n0, n1),
// n1 - n0 <= BN
template <typename S, typename block_q_t, bool reordered>
static void fused_dequant_gemm_tile(
    const block_q_t * __restrict__ x,
    const typename S::tsb * __restrict__ packed_b,
    float * __restrict__ dst,
    const int M, const int Npad, const int K, const int ldd,
    const int b0, const int n0, const int n1,
    sycl::local_accessor<typename S::tsa, 1> tile_a,
    sycl::local_accessor<float, 1> tile_c,
    const sycl::nd_item<2> & item, ggml_sycl_grouped_gemm_rows dst_rows = {}) {
    if constexpr (fg_built<S::SG>()) {
        using EA = typename S::EA;
        using TA = typename S::ta;
        using TB = typename S::tb;
        const auto sg     = ggml_sycl_xmx::sub_group_of<S::SG>(item);
        const int  sg_id  = sg.get_group_id()[0];
        const int  lane   = sg.get_local_id()[0];
        const int  m0     = item.get_group(1) * S::SG_ROWS;
        const int  nstep  = K / FG_BK;
        const int  a_base = sg_id * S::SG_ROWS * FG_BK;
        const int  c_base = sg_id * S::SG_ROWS * S::BN;

        mx::joint_matrix<sycl::sub_group, float, mx::use::accumulator, S::TM, S::TN> acc[S::MT][S::NT];
#pragma unroll
        for (int mt = 0; mt < S::MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < S::NT; ++nt) {
                mx::joint_matrix_fill(sg, acc[mt][nt], 0.0f);
            }
        }

        // lane decodes rows lane, lane + SG, ... of the sub-group's SG_ROWS
        constexpr int KPB =
            fg_plain_type<block_q_t>() ? 1 : fg_block_traits<block_q_t>::qk / FG_BK;  // k steps per block
        const size_t          bpr     = K / fg_block_traits<block_q_t>::qk;
        const size_t          nblocks = (size_t) M * bpr;
        size_t                row_blk[S::RPL];
        bool                  row_ok[S::RPL];
        typename EA::pair *   a[S::RPL];
#pragma unroll
        for (int r = 0; r < S::RPL; ++r) {
            const int row = m0 + r * S::SG + lane;
            row_ok[r]  = row < M;
            row_blk[r] = (size_t) (row_ok[r] ? row : 0) * bpr;
            a[r]       = (typename EA::pair *) &tile_a[a_base + (r * S::SG + lane) * FG_BK];
        }

        const auto b_ptr = sycl::address_space_cast<sycl::access::address_space::global_space,
                                                    sycl::access::decorated::no>(packed_b);
        const int b_stride = Npad * S::VNNI;

        const int kb_begin = (sg_id * nstep) / FG_KSPLIT;
        const int kb_end   = ((sg_id + 1) * nstep) / FG_KSPLIT;
        for (int kb = kb_begin; kb < kb_end; ++kb) {
#pragma unroll
            for (int r = 0; r < S::RPL; ++r) {
                if (row_ok[r]) {
                    if constexpr (fg_plain_type<block_q_t>()) {
                        fg_stage_plain<EA>(x + row_blk[r], kb, a[r]);
                    } else if constexpr (reordered) {
                        fg_a<block_q_t>::template stage<EA>(
                            fg_at<block_q_t, true>{ (const uint8_t *) x, nblocks, row_blk[r] + kb / KPB }, kb % KPB,
                            a[r]);
                    } else {
                        fg_a<block_q_t>::template stage<EA>(
                            fg_at<block_q_t, false>{ (const uint8_t *) (x + row_blk[r] + kb / KPB) }, kb % KPB, a[r]);
                    }
                } else {
#pragma unroll
                    for (int j = 0; j < FG_BK / 2; ++j) {
                        a[r][j] = EA::make(0.0f, 0.0f);
                    }
                }
            }
            ggml_sycl_xmx::group_barrier(sg);

#pragma unroll
            for (int kt = 0; kt < FG_BK / S::TK; ++kt) {
                const int kq0 = (kb * FG_BK + kt * S::TK) / S::VNNI;
                mx::joint_matrix<sycl::sub_group, TB, mx::use::b, S::TK, S::TN, S::b_layout> sub_b[S::NT];
#pragma unroll
                for (int nt = 0; nt < S::NT; ++nt) {
                    mx::joint_matrix_load(sg, sub_b[nt], b_ptr + (size_t) kq0 * b_stride + (b0 + nt * S::TN) * S::VNNI, b_stride);
                }
#pragma unroll
                for (int mt = 0; mt < S::MT; ++mt) {
                    mx::joint_matrix<sycl::sub_group, TA, mx::use::a, S::TM, S::TK, mx::layout::row_major> sub_a;
                    mx::joint_matrix_load(sg, sub_a,
                        tile_a.template get_multi_ptr<sycl::access::decorated::no>() + a_base + (mt * S::TM) * FG_BK + kt * S::TK,
                        FG_BK);
#pragma unroll
                    for (int nt = 0; nt < S::NT; ++nt) {
                        mx::joint_matrix_mad(sg, acc[mt][nt], sub_a, sub_b[nt], acc[mt][nt]);
                    }
                }
            }
            // the next step overwrites tile_a
            ggml_sycl_xmx::group_barrier(sg);
        }

#pragma unroll
        for (int mt = 0; mt < S::MT; ++mt) {
#pragma unroll
            for (int nt = 0; nt < S::NT; ++nt) {
                mx::joint_matrix_store(sg, acc[mt][nt],
                    tile_c.template get_multi_ptr<sycl::access::decorated::no>() + c_base + (mt * S::TM) * S::BN + nt * S::TN,
                    S::BN, mx::layout::row_major);
            }
        }
        sycl::group_barrier(item.get_group());

        // sum the K splits; consecutive lanes write consecutive rows of one dst column
        for (int idx = item.get_local_linear_id(); idx < S::SG_ROWS * S::BN; idx += S::WG_SIZE) {
            const int r = idx % S::SG_ROWS;
            const int c = idx / S::SG_ROWS;
            const int m = m0 + r;
            const int n = n0 + c;
            if (m < M && n < n1) {
                float sum = 0.0f;
#pragma unroll
                for (int s = 0; s < FG_KSPLIT; ++s) {
                    sum += tile_c[s * S::SG_ROWS * S::BN + r * S::BN + c];
                }
                if (dst_rows.map) {
                    const mmid_row_mapping row = dst_rows.map[n];
                    float * out = (float *) (dst_rows.base + (row.i1 % dst_rows.ne1) * dst_rows.nb1 + row.i2 * dst_rows.nb2);
                    out[m] = sum;
                } else {
                    dst[(size_t) n * ldd + m] = sum;
                }
            }
        }
    }
}

template <typename S, typename block_q_t, bool reordered = false>
static void fused_dequant_gemm_launch(const void * src0, const typename S::tsb * packed, float * dst, const int M,
                                      const int N, const int Npad, const int K, const int ldd,
                                      const int64_t groups_n, const int64_t groups_m, dpct::queue_ptr stream) {
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<typename S::tsa, 1> tile_a(FG_KSPLIT * S::SG_ROWS * FG_BK, cgh);
        sycl::local_accessor<float, 1>          tile_c(FG_KSPLIT * S::SG_ROWS * S::BN, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(groups_n, groups_m * S::WG_SIZE), sycl::range<2>(1, S::WG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(S::SG))]] {
                const int n0 = item.get_group(0) * S::BN;
                fused_dequant_gemm_tile<S, block_q_t, reordered>((const block_q_t *) src0, packed, dst, M, Npad, K,
                                                      ldd, n0, n0, N, tile_a, tile_c, item);
            });
    });
}

// grouped: work-group (t, mt) is tile t of the schedule; its B columns sit at t * BN
template <typename S, typename block_q_t, bool reordered>
static void grouped_dequant_gemm_launch(const char * src0_dd, const size_t expert_stride,
                                        const ggml_sycl_grouped_gemm_tile * tiles_ptr, const typename S::tsb * packed,
                                        float * dst, const int M, const int Npad, const int K, const int64_t n_tiles,
                                        const int64_t groups_m, dpct::queue_ptr stream,
                                        ggml_sycl_grouped_gemm_rows dst_rows = {}) {
    if constexpr (fg_esimd_combo<S>() && ggml_sycl_grouped_gemm_esimd_has<block_q_t>) {
        // the register-operand ESIMD kernel, either weight layout: no SLM A image (GGML_SYCL_MMID_ESIMD)
        if (ggml_sycl_grouped_gemm_esimd_enabled() &&
            ggml_sycl_grouped_gemm_esimd<block_q_t, typename S::tsb, S::SG>(src0_dd, expert_stride, tiles_ptr, packed,
                                                                            dst, M, Npad, K, dst_rows, reordered,
                                                                            n_tiles, stream)) {
            return;
        }
    }
    stream->submit([&](sycl::handler & cgh) {
        sycl::local_accessor<typename S::tsa, 1> tile_a(FG_KSPLIT * S::SG_ROWS * FG_BK, cgh);
        sycl::local_accessor<float, 1>          tile_c(FG_KSPLIT * S::SG_ROWS * S::BN, cgh);
        cgh.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(n_tiles, groups_m * S::WG_SIZE), sycl::range<2>(1, S::WG_SIZE)),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(ggml_sycl_xmx::hw_sub_group_size(S::SG))]] {
                const int                         t    = item.get_group(0);
                const ggml_sycl_grouped_gemm_tile tile = tiles_ptr[t];
                if (tile.n0 == tile.n1) {
                    return;
                }
                const block_q_t *       x    = (const block_q_t *) (src0_dd + (size_t) tile.expert * expert_stride);
                fused_dequant_gemm_tile<S, block_q_t, reordered>(x, packed, dst, M, Npad, K, M, t * S::BN, tile.n0,
                                                                 tile.n1, tile_a, tile_c, item, dst_rows);
            });
    });
}

// src1 f32 rows -> packed [K/V][n_tiles*BN][V], tile t holds its rows [n0, n1) at columns t*BN..,
// zero past n1. The column runs fastest so a sub-group writes one contiguous run.
template <typename S>
static void grouped_gemm_pack_b(const float * y, typename S::tsb * packed, const ggml_sycl_grouped_gemm_tile * tiles,
                                int Npad, int K, dpct::queue_ptr stream) {
    using E        = typename S::EB;
    constexpr int V = S::VNNI;
    const int kqs   = K / V;
    stream->parallel_for(sycl::range<1>((size_t) Npad * kqs), [=](sycl::id<1> id) {
        const size_t                      idx  = id[0];
        const int                         kq   = idx / Npad;
        const int                         n    = idx - (size_t) kq * Npad;
        const ggml_sycl_grouped_gemm_tile tile = tiles[n / S::BN];
        const int                         row  = tile.n0 + n % S::BN;
        // one guarded load run per work-item, as a per-element select costs ~1.5% prefill
        typename S::tsb vals[V] = {};
        if (row < tile.n1) {
            const float * src = y + (size_t) row * K + V * kq;
#pragma unroll
            for (int v = 0; v < V; ++v) {
                vals[v] = E::cvt(src[v]);
            }
        }
        typename S::tsb * out = packed + ((size_t) kq * Npad + n) * V;
#pragma unroll
        for (int v = 0; v < V; ++v) {
            out[v] = vals[v];
        }
    });
}

// Only the iq formats take the plain path; the others take only the grouped path. The plain kernel decodes
// A again for every BN columns of a dense batch, and for those formats that costs more than the one
// dequantization of the library GEMM.
template <typename T> static constexpr bool fg_plain_ok() {
    return std::is_same_v<T, block_iq4_nl> || std::is_same_v<T, block_iq3_s> || std::is_same_v<T, block_iq4_xs> ||
           std::is_same_v<T, block_iq3_xxs> || std::is_same_v<T, block_iq2_xxs> || std::is_same_v<T, block_iq2_xs> ||
           std::is_same_v<T, block_iq2_s> || std::is_same_v<T, block_iq1_s> || std::is_same_v<T, block_iq1_m>;
}

template <typename T, bool R> struct fg_tag {
    using type                     = T;
    static constexpr bool reordered = R;
};

// calls f(fg_tag<block_q_t, reordered>{}) for the weight format and layout; false if it has no A stage
template <typename T, typename F> static bool fg_visit_layout(bool reordered, F && f) {
    if (!reordered) {
        f(fg_tag<T, false>{});
        return true;
    }
    if constexpr (fg_reorder_layout<T>()) {
        f(fg_tag<T, true>{});
        return true;
    }
    return false;
}

template <typename F> static bool fg_visit_type(ggml_type type, bool reordered, F && f) {
    switch (type) {
        case GGML_TYPE_IQ4_NL:  return fg_visit_layout<block_iq4_nl>(reordered, f);
        case GGML_TYPE_IQ3_S:   return fg_visit_layout<block_iq3_s>(reordered, f);
        case GGML_TYPE_IQ4_XS:  return fg_visit_layout<block_iq4_xs>(reordered, f);
        case GGML_TYPE_IQ3_XXS: return fg_visit_layout<block_iq3_xxs>(reordered, f);
        case GGML_TYPE_IQ2_XXS: return fg_visit_layout<block_iq2_xxs>(reordered, f);
        case GGML_TYPE_IQ2_XS:  return fg_visit_layout<block_iq2_xs>(reordered, f);
        case GGML_TYPE_IQ2_S:   return fg_visit_layout<block_iq2_s>(reordered, f);
        case GGML_TYPE_IQ1_S:   return fg_visit_layout<block_iq1_s>(reordered, f);
        case GGML_TYPE_IQ1_M:   return fg_visit_layout<block_iq1_m>(reordered, f);
        case GGML_TYPE_Q8_0:    return fg_visit_layout<block_q8_0>(reordered, f);
        case GGML_TYPE_Q2_K:    return fg_visit_layout<block_q2_K>(reordered, f);
        case GGML_TYPE_Q3_K:    return fg_visit_layout<block_q3_K>(reordered, f);
        case GGML_TYPE_Q4_K:    return fg_visit_layout<block_q4_K>(reordered, f);
        case GGML_TYPE_Q5_K:    return fg_visit_layout<block_q5_K>(reordered, f);
        case GGML_TYPE_Q6_K:    return fg_visit_layout<block_q6_K>(reordered, f);
        case GGML_TYPE_Q4_0:    return fg_visit_layout<block_q4_0>(reordered, f);
        case GGML_TYPE_Q4_1:    return fg_visit_layout<block_q4_1>(reordered, f);
        case GGML_TYPE_Q5_0:    return fg_visit_layout<block_q5_0>(reordered, f);
        case GGML_TYPE_Q5_1:    return fg_visit_layout<block_q5_1>(reordered, f);
        case GGML_TYPE_Q1_0:    return fg_visit_layout<block_q1_0>(reordered, f);
        case GGML_TYPE_Q2_0:    return fg_visit_layout<block_q2_0>(reordered, f);
        case GGML_TYPE_MXFP4:   return fg_visit_layout<block_mxfp4>(reordered, f);
        case GGML_TYPE_NVFP4:   return fg_visit_layout<block_nvfp4>(reordered, f);
        case GGML_TYPE_F16:     return fg_visit_layout<sycl::half>(reordered, f);
        case GGML_TYPE_BF16:    return fg_visit_layout<sycl::ext::oneapi::bfloat16>(reordered, f);
        default:                return false;
    }
}

// The ESIMD grouped GEMM loads A straight into its dpas operands, so the joint_matrix tile shape
// means nothing to it; it runs on the fg_esimd_combo of the picked operand type and sub-group size. A
// grouped call whose weight it covers is moved there from any other shape of that type and sub-group
// size, if the device lists it, whatever GGML_SYCL_XMX_GATHER_SHAPES allows: the shape bits choose
// among joint_matrix tiles.
// A call the ESIMD kernel then declines (a shape it does not take) runs that combination's joint_matrix
// kernel.
static int fg_esimd_remap(dpct::queue_ptr stream, int combo, ggml_type src0_type, bool reordered) {
    if (combo < 0 || !ggml_sycl_grouped_gemm_esimd_enabled()) {
        return combo;
    }
    bool covered = false;
    fg_visit_type(src0_type, reordered, [&](auto tag) {
        using T = decltype(tag);
        covered = ggml_sycl_grouped_gemm_esimd_has<typename T::type>;
    });
    if (!covered) {
        return combo;
    }
    int target = -1;
    fg_visit_combo(combo, [&](auto s) {
        using S = decltype(s);
        if constexpr (std::is_same_v<typename S::ta, typename S::tb>) {
            for (int idx = 0; idx < FG_N_COMBOS; ++idx) {
                fg_visit_combo(idx, [&](auto t) {
                    using U = decltype(t);
                    if constexpr (fg_esimd_combo<U>() && U::SG == S::SG && std::is_same_v<typename U::ta, typename S::ta>) {
                        target = idx;
                    }
                });
            }
        }
    });
    if (target < 0 || target == combo || !(fg_device_combos(stream->get_device()) & (1 << target))) {
        return combo;
    }
    return target;
}

template <typename S>
static bool fg_fused_run(ggml_type src0_type, bool src0_reordered, const void * src0, const void * src1, ggml_type src1_type,
                         float * dst, int64_t M, int64_t N, int64_t K, int64_t ldd, ggml_sycl_pool & pool,
                         dpct::queue_ptr stream) {
    const int64_t groups_n = (N + S::BN - 1) / S::BN;
    const int64_t groups_m = (M + S::SG_ROWS - 1) / S::SG_ROWS;
    const int     Npad     = (int) (groups_n * S::BN);

    // src1 is read in its own type: one pass, converted in registers only if B differs
    ggml_sycl_pool_alloc<typename S::tsb> packed_b(pool, (size_t) K * Npad);
    if (src1_type == GGML_TYPE_F16) {
        fused_gemm_pack_b<typename S::EB>((const sycl::half *) src1, packed_b.get(), (int) N, Npad, (int) K, stream);
    } else if (src1_type == GGML_TYPE_BF16) {
        fused_gemm_pack_b<typename S::EB>((const fg_bf16 *) src1, packed_b.get(), (int) N, Npad, (int) K, stream);
    } else {
        fused_gemm_pack_b<typename S::EB>((const float *) src1, packed_b.get(), (int) N, Npad, (int) K, stream);
    }

    const typename S::tsb * packed = packed_b.get();
    return fg_visit_type(src0_type, src0_reordered, [&](auto tag) {
        using block_q_t = typename decltype(tag)::type;
        if constexpr (fg_plain_ok<block_q_t>()) {
            fused_dequant_gemm_launch<S, block_q_t, decltype(tag)::reordered>(src0, packed, dst, (int) M, (int) N,
                                                                              Npad, (int) K, (int) ldd, groups_n,
                                                                              groups_m, stream);
        }
    });
}

bool ggml_sycl_fused_dequant_gemm(ggml_type src0_type, bool src0_reordered, const void * src0, const void * src1, ggml_type src1_type,
                                  int32_t src1_prec, float * dst, int64_t M, int64_t N, int64_t K, int64_t ldd,
                                  ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    // every BN columns dequantize A again, so wide N is left to the library GEMM.
    // src0_reordered: the persistent weight reorder may have been installed on this
    // tensor by an earlier small-batch mul_mat; the A stage then has to decode the
    // SoA layout. Types whose reorder is not their layout table (fg_reorder_layout)
    // decline via fg_visit_layout and the caller falls through to the
    // reorder-aware conversion route.
    bool plain_ok = false;
    fg_visit_type(src0_type, src0_reordered, [&](auto tag) { plain_ok = fg_plain_ok<typename decltype(tag)::type>(); });
    if (g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type) || !plain_ok) {
        return false;
    }
    if (src1_type != GGML_TYPE_F32 && src1_type != GGML_TYPE_F16 && src1_type != GGML_TYPE_BF16) {
        return false;
    }
    if (!ggml_sycl_fused_dequant_gemm_shape_ok(src0_type, M, N, K, ldd)) {
        return false;
    }
    const int combo = fg_pick_combo(stream, src0_type, src1_type, src1_prec);
    if (combo < 0) {
        return false;
    }
    bool launched = false;
    fg_visit_combo(combo, [&](auto s) {
        launched = fg_fused_run<decltype(s)>(src0_type, src0_reordered, src0, src1, src1_type, dst, M, N, K, ldd, pool, stream);
    });
    return launched;
}

// Dense MUL_MAT on the ESIMD dequant GEMM: src1 packed once as the dpas B operand, the weight decoded
// straight into the A operand per 64 columns (ggml_sycl_dense_gemm_esimd).
template <typename S>
static bool fg_dense_esimd_run(ggml_type src0_type, bool reordered, const void * src0, const float * src1, float * dst,
                               int64_t M, int64_t N, int64_t K, ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    if constexpr (!fg_esimd_combo<S>() || S::SG != 16) {
        return false;
    } else {
        const int Npad = (int) (((N + S::BN - 1) / S::BN) * S::BN);
        ggml_sycl_pool_alloc<typename S::tsb> packed_b(pool, (size_t) K * Npad);
        fused_gemm_pack_b<typename S::EB>(src1, packed_b.get(), (int) N, Npad, (int) K, stream);
        const typename S::tsb * packed   = packed_b.get();
        bool                    launched = false;
        fg_visit_type(src0_type, reordered, [&](auto tag) {
            using block_q_t = typename decltype(tag)::type;
            if constexpr (ggml_sycl_grouped_gemm_esimd_has<block_q_t> && !std::is_same_v<block_q_t, sycl::half> &&
                          !std::is_same_v<block_q_t, sycl::ext::oneapi::bfloat16>) {
                launched = ggml_sycl_dense_gemm_esimd<block_q_t, typename S::tsb>(
                    (const char *) src0, packed, dst, (int) M, (int) N, Npad, (int) K, reordered, stream);
            }
        });
        return launched;
    }
}

bool ggml_sycl_dense_dequant_gemm_esimd(ggml_type src0_type, const void * src0, const float * src1, int32_t src1_prec,
                                        float * dst, int64_t M, int64_t N, int64_t K, bool reordered,
                                        ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    if (g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 || !ggml_sycl_grouped_gemm_esimd_enabled() ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type) ||
        !ggml_sycl_fused_dequant_gemm_shape_ok(src0_type, M, 1, K, M) || N <= 0 ||
        N > INT32_MAX / 4 - GGML_SYCL_FG_BN || M > INT32_MAX / K ||
        ((N + GGML_SYCL_FG_BN - 1) / GGML_SYCL_FG_BN) * GGML_SYCL_FG_BN > INT32_MAX / K) {
        return false;
    }
    bool covered = false;
    fg_visit_type(src0_type, reordered, [&](auto tag) {
        using block_q_t = typename decltype(tag)::type;
        covered         = ggml_sycl_grouped_gemm_esimd_has<block_q_t> && !std::is_same_v<block_q_t, sycl::half> &&
                  !std::is_same_v<block_q_t, sycl::ext::oneapi::bfloat16>;
    });
    if (!covered) {
        return false;
    }
    const int combo = fg_esimd_remap(stream, fg_pick_combo(stream, src0_type, GGML_TYPE_F32, src1_prec), src0_type, reordered);
    if (combo < 0) {
        return false;
    }
    bool launched = false;
    fg_visit_combo(combo, [&](auto s) {
        launched = fg_dense_esimd_run<decltype(s)>(src0_type, reordered, src0, src1, dst, M, N, K, pool, stream);
    });
    return launched;
}

template <typename S>
static bool fg_grouped_run(ggml_type src0_type, bool reordered, const void * src0_base, size_t expert_stride,
                           const float * src1, float * dst, const int64_t * expert_row_offsets, int64_t n_as, int64_t M,
                           int64_t K, std::vector<ggml_sycl_grouped_gemm_tile> & tiles, ggml_sycl_pool & pool,
                           dpct::queue_ptr stream) {
    // the host knows every slice, so it lays out the work-groups: no search on the device
    tiles.clear();
    for (int64_t e = 0; e < n_as; ++e) {
        const int64_t end = expert_row_offsets[e + 1];
        for (int64_t n0 = expert_row_offsets[e]; n0 < end; n0 += S::BN) {
            tiles.push_back({ (int32_t) e, (int32_t) n0, (int32_t) std::min<int64_t>(n0 + S::BN, end) });
        }
    }
    const int64_t n_tiles  = tiles.size();
    const int64_t groups_m = (M + S::SG_ROWS - 1) / S::SG_ROWS;
    const int     Npad     = (int) (n_tiles * S::BN);

    const int64_t max_tiles = grouped_gemm_max_tiles(expert_row_offsets[n_as], n_as, S::BN);
    GGML_ASSERT(n_tiles <= max_tiles);
    ggml_sycl_pool_alloc<ggml_sycl_grouped_gemm_tile> tiles_dev(pool, max_tiles);
    SYCL_CHECK(CHECK_TRY_ERROR(
        stream->memcpy(tiles_dev.get(), tiles.data(), n_tiles * sizeof(ggml_sycl_grouped_gemm_tile))));

    ggml_sycl_pool_alloc<typename S::tsb> packed_b(pool, (size_t) K * max_tiles * S::BN);
    grouped_gemm_pack_b<S>(src1, packed_b.get(), tiles_dev.get(), Npad, (int) K, stream);

    const typename S::tsb *             packed    = packed_b.get();
    const ggml_sycl_grouped_gemm_tile * tiles_ptr = tiles_dev.get();
    const char *                        src0_dd   = (const char *) src0_base;
    return fg_visit_type(src0_type, reordered, [&](auto tag) {
        using T = decltype(tag);
        grouped_dequant_gemm_launch<S, typename T::type, T::reordered>(src0_dd, expert_stride, tiles_ptr, packed, dst,
                                                                       (int) M, Npad, (int) K, n_tiles, groups_m,
                                                                       stream);
    });
}

bool ggml_sycl_grouped_dequant_gemm(ggml_type src0_type, bool reordered, const void * src0_base, size_t expert_stride,
                                    const float * src1, int32_t src1_prec, float * dst,
                                    const int64_t * expert_row_offsets, int64_t n_as, int64_t M, int64_t K,
                                    int64_t total_rows, std::vector<ggml_sycl_grouped_gemm_tile> & tiles,
                                    ggml_sycl_pool & pool, dpct::queue_ptr stream) {
    int64_t n_active = 0;
    for (int64_t e = 0; e < n_as; ++e) {
        n_active += expert_row_offsets[e + 1] > expert_row_offsets[e];
    }
    if (g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type) || !fg_visit_type(src0_type, reordered, [](auto) {})) {
        return false;
    }
    if (!ggml_sycl_grouped_dequant_gemm_shape_ok(src0_type, M, K, total_rows, n_active)) {
        return false;
    }
    const int combo = fg_esimd_remap(stream, fg_pick_combo(stream, src0_type, GGML_TYPE_F32, src1_prec), src0_type, reordered);
    if (combo < 0) {
        return false;
    }
    bool launched = false;
    fg_visit_combo(combo, [&](auto s) {
        launched = fg_grouped_run<decltype(s)>(src0_type, reordered, src0_base, expert_stride, src1, dst,
                                               expert_row_offsets, n_as, M, K, tiles, pool, stream);
    });
    return launched;
}

// One work-group sorts routes by expert and builds the tile table.
static constexpr int MMID_SCHED_WG = 256;

using mmid_sched_atomic = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed,
                                           sycl::memory_scope::work_group,
                                           sycl::access::address_space::local_space>;

bool ggml_sycl_build_mmid_schedule(const int32_t * ids_dev, size_t ids_token_stride, int64_t n_as, int64_t n_ids,
                                   int64_t n_tokens, int64_t n_tiles_max, mmid_row_mapping * row_mapping,
                                   ggml_sycl_grouped_gemm_tile * tiles, uint32_t * expert_offsets,
                                   dpct::queue_ptr stream) {
    if (n_as <= 0 || n_as > GGML_SYCL_MMID_SCHED_MAX_EXPERTS || n_ids <= 0 || n_tokens <= 0 || n_ids > INT32_MAX / n_tokens) {
        return false;
    }
    const int64_t n_routes = n_tokens * n_ids;
    if (n_tiles_max < grouped_gemm_max_tiles(n_routes, n_as, GGML_SYCL_FG_BN)) {
        return false;
    }

    stream->submit([&](sycl::handler & cgh) {
        // l_cnt is reused: route counts, then the write cursors, then the tile count per expert
        sycl::local_accessor<uint32_t, 1> l_cnt(n_as + 1, cgh);
        sycl::local_accessor<uint32_t, 1> l_off(n_as + 1, cgh);
        sycl::local_accessor<uint32_t, 1> l_toff(n_as + 1, cgh);
        cgh.parallel_for(
            sycl::nd_range<1>(MMID_SCHED_WG, MMID_SCHED_WG),
            [=](sycl::nd_item<1> item) {
                const auto     grp = item.get_group();
                const int64_t  tid = item.get_local_id(0);
                uint32_t * cnt  = l_cnt.get_multi_ptr<sycl::access::decorated::no>().get();
                uint32_t * off  = l_off.get_multi_ptr<sycl::access::decorated::no>().get();
                uint32_t * toff = l_toff.get_multi_ptr<sycl::access::decorated::no>().get();

                for (int64_t e = tid; e < n_as; e += MMID_SCHED_WG) {
                    cnt[e] = 0;
                }
                // a dropped route must leave a row that names (0, 0) rather than stale memory
                for (int64_t r = tid; r < n_routes; r += MMID_SCHED_WG) {
                    row_mapping[r] = { 0, 0 };
                }
                sycl::group_barrier(grp);

                for (int64_t r = tid; r < n_routes; r += MMID_SCHED_WG) {
                    const int64_t   token  = r / n_ids;
                    const int64_t   slot   = r - token * n_ids;
                    const int32_t * id_row = (const int32_t *) ((const char *) ids_dev + token * ids_token_stride);
                    const int32_t   e      = id_row[slot];
                    if (e >= 0 && e < n_as) {
                        mmid_sched_atomic(cnt[e]).fetch_add(1u);
                    }
                }
                sycl::group_barrier(grp);

                sycl::joint_exclusive_scan(grp, cnt, cnt + n_as, off, 0u, sycl::plus<uint32_t>());
                sycl::group_barrier(grp);
                if (tid == 0) {
                    off[n_as] = off[n_as - 1] + cnt[n_as - 1];
                }
                sycl::group_barrier(grp);

                for (int64_t e = tid; e < n_as; e += MMID_SCHED_WG) {
                    cnt[e] = off[e];
                }
                sycl::group_barrier(grp);

                // Atomic arrival order can differ from the host sort; each expert gets the same rows.
                for (int64_t r = tid; r < n_routes; r += MMID_SCHED_WG) {
                    const int64_t   token  = r / n_ids;
                    const int64_t   slot   = r - token * n_ids;
                    const int32_t * id_row = (const int32_t *) ((const char *) ids_dev + token * ids_token_stride);
                    const int32_t   e      = id_row[slot];
                    if (e >= 0 && e < n_as) {
                        const uint32_t pos = mmid_sched_atomic(cnt[e]).fetch_add(1u);
                        row_mapping[pos]   = { (int32_t) slot, (int32_t) token };
                    }
                }
                sycl::group_barrier(grp);

                for (int64_t e = tid; e < n_as; e += MMID_SCHED_WG) {
                    cnt[e] = (off[e + 1] - off[e] + GGML_SYCL_FG_BN - 1) / GGML_SYCL_FG_BN;
                }
                sycl::group_barrier(grp);

                sycl::joint_exclusive_scan(grp, cnt, cnt + n_as, toff, 0u, sycl::plus<uint32_t>());
                sycl::group_barrier(grp);
                if (tid == 0) {
                    toff[n_as] = toff[n_as - 1] + cnt[n_as - 1];
                }
                sycl::group_barrier(grp);

                const uint32_t n_tiles = toff[n_as];
                for (int64_t e = tid; e < n_as; e += MMID_SCHED_WG) {
                    const uint32_t base = off[e];
                    const uint32_t end  = off[e + 1];
                    for (uint32_t j = 0; j < cnt[e]; ++j) {
                        const uint32_t n0 = base + j * GGML_SYCL_FG_BN;
                        const uint32_t n1 = n0 + GGML_SYCL_FG_BN < end ? n0 + GGML_SYCL_FG_BN : end;
                        tiles[toff[e] + j] = { (int32_t) e, (int32_t) n0, (int32_t) n1 };
                    }
                }
                // the launch is bounded, so the unused tail must be tiles the GEMM skips
                for (int64_t t = n_tiles + tid; t < n_tiles_max; t += MMID_SCHED_WG) {
                    tiles[t] = { 0, 0, 0 };
                }
                for (int64_t e = tid; e <= n_as; e += MMID_SCHED_WG) {
                    expert_offsets[e] = off[e];
                }
            });
    });
    return true;
}

template <typename S>
static bool fg_grouped_device_run(ggml_type src0_type, bool reordered, const void * src0_base, size_t expert_stride,
                                   ggml_sycl_grouped_gemm_rows src1, ggml_sycl_grouped_gemm_rows dst,
                                   const int32_t * ids_dev, size_t ids_token_stride, int64_t n_as, int64_t n_ids,
                                   int64_t n_tokens, int64_t M, int64_t K, ggml_sycl_pool & pool,
                                   dpct::queue_ptr stream) {
    if constexpr (S::BN != GGML_SYCL_FG_BN) {
        return false;
    } else {
        const int64_t total_rows = n_tokens * n_ids;
        const int64_t max_tiles = grouped_gemm_max_tiles(total_rows, n_as, S::BN);
        if (max_tiles > INT32_MAX / S::BN) {
            return false;
        }
        const int Npad = (int) (max_tiles * S::BN);
        ggml_sycl_pool_alloc<mmid_row_mapping> rows(pool, total_rows);
        ggml_sycl_pool_alloc<ggml_sycl_grouped_gemm_tile> tiles(pool, max_tiles);
        ggml_sycl_pool_alloc<uint32_t> offsets(pool, n_as + 1);
        if (!ggml_sycl_build_mmid_schedule(ids_dev, ids_token_stride, n_as, n_ids, n_tokens, max_tiles,
                                           rows.get(), tiles.get(), offsets.get(), stream)) {
            return false;
        }
        src1.map = rows.get();
        dst.map = rows.get();
        ggml_sycl_pool_alloc<typename S::tsb> packed_b(pool, (size_t) K * Npad);
        const ggml_sycl_grouped_gemm_tile * tile_ptr = tiles.get();
        typename S::tsb * packed = packed_b.get();
        using E = typename S::EB;
        constexpr int V = S::VNNI;
        stream->parallel_for(sycl::range<1>((size_t) Npad * (K / V)), [=](sycl::id<1> id) {
            const size_t idx = id[0];
            const int kq = idx / Npad;
            const int n = idx - (size_t) kq * Npad;
            const ggml_sycl_grouped_gemm_tile tile = tile_ptr[n / S::BN];
            const int row = tile.n0 + n % S::BN;
            typename S::tsb vals[V] = {};
            if (row < tile.n1) {
                const mmid_row_mapping mapping = src1.map[row];
                const float * in = (const float *) (src1.base + (mapping.i1 % src1.ne1) * src1.nb1 + mapping.i2 * src1.nb2) + V * kq;
#pragma unroll
                for (int v = 0; v < V; ++v) {
                    vals[v] = E::cvt(in[v]);
                }
            }
            typename S::tsb * out = packed + ((size_t) kq * Npad + n) * V;
#pragma unroll
            for (int v = 0; v < V; ++v) {
                out[v] = vals[v];
            }
        });
        const int64_t groups_m = (M + S::SG_ROWS - 1) / S::SG_ROWS;
        return fg_visit_type(src0_type, reordered, [&](auto tag) {
            using T = decltype(tag);
            grouped_dequant_gemm_launch<S, typename T::type, T::reordered>((const char *) src0_base, expert_stride,
                tile_ptr, packed, (float *) dst.base, (int) M, Npad, (int) K, max_tiles, groups_m, stream, dst);
        });
    }
}

bool ggml_sycl_grouped_dequant_gemm_device_supported(ggml_type src0_type, bool reordered, int32_t src1_prec,
                                                      int64_t n_as, int64_t n_ids, int64_t n_tokens,
                                                      int64_t M, int64_t K, dpct::queue_ptr stream) {
    if (n_as <= 0 || n_as > GGML_SYCL_MMID_SCHED_MAX_EXPERTS || n_ids <= 0 || n_tokens <= 0 ||
        n_ids > INT32_MAX / n_tokens) {
        return false;
    }
    const int64_t total_rows = n_ids * n_tokens;
    // The active expert count is unknown until the GPU builds the schedule.
    if (g_ggml_sycl_dynamic_precision == GGML_SYCL_DYNAMIC_PRECISION_F32 ||
        !ggml_sycl_xmx_gather_type_enabled(src0_type) || !fg_visit_type(src0_type, reordered, [](auto) {}) ||
        !ggml_sycl_grouped_dequant_gemm_shape_ok(src0_type, M, K, total_rows, std::min(n_as, total_rows),
                                                (g_ggml_sycl_mmid_sched & GGML_SYCL_MMID_SCHED_UNBOUNDED) != 0)) {
        return false;
    }
    const sycl::device device = stream->get_device();
    if (device.get_info<sycl::info::device::max_work_group_size>() < MMID_SCHED_WG ||
        device.get_info<sycl::info::device::local_mem_size>() < 3 * (n_as + 1) * sizeof(uint32_t)) {
        return false;
    }
    if (grouped_gemm_max_tiles(total_rows, n_as, GGML_SYCL_FG_BN) > INT32_MAX / GGML_SYCL_FG_BN) {
        return false;
    }
    const int combo = fg_esimd_remap(stream, fg_pick_combo(stream, src0_type, GGML_TYPE_F32, src1_prec), src0_type, reordered);
    if (combo < 0) {
        return false;
    }
    // the device schedule is built for GGML_SYCL_FG_BN-wide tiles, see fg_grouped_device_run()
    bool bn_ok = false;
    fg_visit_combo(combo, [&](auto s) { bn_ok = decltype(s)::BN == GGML_SYCL_FG_BN; });
    return bn_ok;
}

bool ggml_sycl_grouped_dequant_gemm_device(ggml_type src0_type, bool reordered, const void * src0_base,
                                           size_t expert_stride, const ggml_sycl_grouped_gemm_rows & src1,
                                           int32_t src1_prec, const ggml_sycl_grouped_gemm_rows & dst,
                                           const int32_t * ids_dev, size_t ids_token_stride, int64_t n_as,
                                           int64_t n_ids, int64_t n_tokens, int64_t M, int64_t K, ggml_sycl_pool & pool,
                                           dpct::queue_ptr stream) {
    if (src1.ne1 <= 0 || dst.ne1 <= 0 ||
        !ggml_sycl_grouped_dequant_gemm_device_supported(src0_type, reordered, src1_prec, n_as, n_ids,
                                                        n_tokens, M, K, stream)) {
        return false;
    }
    const int combo = fg_esimd_remap(stream, fg_pick_combo(stream, src0_type, GGML_TYPE_F32, src1_prec), src0_type, reordered);
    bool launched = false;
    fg_visit_combo(combo, [&](auto s) {
        launched = fg_grouped_device_run<decltype(s)>(src0_type, reordered, src0_base, expert_stride, src1, dst,
            ids_dev, ids_token_stride, n_as, n_ids, n_tokens, M, K, pool, stream);
    });
    return launched;
}
