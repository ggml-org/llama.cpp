#include "mmq-cutlass.cuh"

#ifdef GGML_CUDA_CUTLASS
#include "mmq-few.cuh"
#include "mmvq.cuh"
#include "quantize.cuh"
#include "unary.cuh"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"
#include "cutlass/epilogue/fusion/sm90_callbacks_tma_warpspecialized.hpp"

namespace ggml_cutlass_sm120 {

using namespace cute;
namespace fusion = cutlass::epilogue::fusion;

struct glu_params {
    ggml_glu_op op;
};

template <class T>
struct glu_op {
    using Arguments = glu_params;

    CUTLASS_DEVICE T operator()(const T & gate, const T & up, const Arguments & args) const {
        T out;
        CUTLASS_PRAGMA_UNROLL
        for (size_t i = 0; i < T::kElements; ++i) {
            out[i] = ggml_cuda_op_glu_single(args.op, gate[i], up[i], 0.0f);
        }
        return out;
    }
};

template <int tile_n, bool glu>
struct nvfp4_kernel_traits {
    using Output       = float;
    using ElementA     = cutlass::nv_float4_t<cutlass::float_e2m1_t>;
    using ElementB     = ElementA;
    using LayoutA      = cutlass::layout::RowMajor;
    using LayoutB      = cutlass::layout::ColumnMajor;
    using LayoutD      = cutlass::layout::RowMajor;
    using TileShape    = Shape<_128, Int<tile_n>, _128>;
    using ClusterShape = Shape<_1, _1, _1>;
    using ElementC     = std::conditional_t<glu, float, void>;

    static constexpr auto round_style = cutlass::FloatRoundStyle::round_to_nearest;
    using Multiply = fusion::Sm90Compute<cutlass::multiplies, float, float, round_style>;
    using RowScale = fusion::Sm90EVT<Multiply, fusion::Sm90AccFetch, fusion::Sm90ColBroadcast<0, TileShape, float>>;
    using Scaled = fusion::Sm90EVT<Multiply, RowScale, fusion::Sm90ScalarBroadcast<float>>;
    using Glu = fusion::Sm90EVT<fusion::Sm90Compute<glu_op, float, float, round_style>, fusion::Sm90SrcFetch<float>, Scaled>;

    static constexpr int alignment_a = 32;
    static constexpr int alignment_b = 32;
    static constexpr int alignment_d = 128 / cutlass::sizeof_bits<Output>::value;

    using EpilogueBuilder = cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120,
        cutlass::arch::OpClassBlockScaledTensorOp,
        TileShape,
        ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        float,
        float,
        ElementC,
        LayoutD,
        alignment_d,
        Output,
        LayoutD,
        alignment_d,
        cutlass::epilogue::collective::EpilogueScheduleAuto,
        std::conditional_t<glu, Glu, Scaled>>;
    using CollectiveEpilogue = typename EpilogueBuilder::CollectiveOp;
    using StageCount = cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>;
    using MainloopBuilder = cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120,
        cutlass::arch::OpClassBlockScaledTensorOp,
        ElementA,
        LayoutA,
        alignment_a,
        ElementB,
        LayoutB,
        alignment_b,
        float,
        TileShape,
        ClusterShape,
        StageCount,
        cutlass::gemm::collective::KernelScheduleAuto>;
    using CollectiveMainloop = typename MainloopBuilder::CollectiveOp;
    using ProblemShape = Shape<int, int, int, int>;
    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<
        ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;
    using Gemm = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    using StrideA = typename GemmKernel::StrideA;
    using StrideB = typename GemmKernel::StrideB;
    using StrideC = typename GemmKernel::StrideC;
    using StrideD = typename GemmKernel::StrideD;
    using Scale = cutlass::float_ue4m3_t;
    using BlockScaleConfig = typename CollectiveMainloop::Sm1xxBlkScaledConfig;

    static_assert(CollectiveMainloop::SFVecSize == QK_NVFP4_SUB);
};

struct nvfp4_input {
    const uint8_t * values;
    const uint8_t * scales;
    const float * row_scale;
    int m;
    int n;
    int k;
};

template <int tile_n, bool glu>
struct nvfp4_gemm {
    using traits = nvfp4_kernel_traits<tile_n, glu>;
    using gemm_t = typename traits::Gemm;
    using config = typename traits::BlockScaleConfig;
    gemm_t gemm;
    ggml_cuda_pool_alloc<char> workspace;

    bool prepare(ggml_backend_cuda_context & ctx, const nvfp4_input & a, const ggml_cuda_cutlass_weight & b,
            const ggml_tensor * mm, float * dst, const float * gate = nullptr, ggml_glu_op op = GGML_GLU_OP_SWIGLU) {
        const auto shape = make_shape(a.m, a.n, a.k, 1);
        const auto mn = make_shape(a.m, a.n, 1);
        const ggml_tensor * scale = ggml_get_src_scale(mm, 0);
        const float * scalar = scale && ggml_nelements(scale) == 1 ? (const float *) scale->data : nullptr;

        typename gemm_t::Arguments args = {
            cutlass::gemm::GemmUniversalMode::kGemm,
            shape,
            {
                reinterpret_cast<const typename gemm_t::ElementA *>(a.values),
                cutlass::make_cute_packed_stride(typename traits::StrideA{}, make_shape(a.m, a.k, 1)),
                reinterpret_cast<const typename gemm_t::ElementB *>(b.values),
                cutlass::make_cute_packed_stride(typename traits::StrideB{}, make_shape(a.n, a.k, 1)),
                reinterpret_cast<const typename traits::Scale *>(a.scales),
                config::tile_atom_to_shape_SFA(shape),
                reinterpret_cast<const typename traits::Scale *>(b.scales),
                config::tile_atom_to_shape_SFB(shape),
            },
            {
                {},
                gate,
                cutlass::make_cute_packed_stride(typename traits::StrideC{}, mn),
                dst,
                cutlass::make_cute_packed_stride(typename traits::StrideD{}, mn),
            },
        };
        typename traits::Scaled::Arguments scaled = {
            { {}, { a.row_scale, 0.0f, {} }, {} },
            { { 1.0f }, { scalar }, {} },
            {}
        };
        if constexpr (glu) {
            args.epilogue.thread = { {}, scaled, { op } };
        } else {
            args.epilogue.thread = scaled;
        }
        if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
            return false;
        }
        const size_t bytes = gemm_t::get_workspace_size(args);
        void * ptr = bytes ? workspace.alloc(ctx.pool(), bytes) : nullptr;
        return gemm.initialize(args, ptr, ctx.stream()) == cutlass::Status::kSuccess;
    }

    void run(cudaStream_t stream) {
        CUDA_CHECK_GEN(gemm.run(stream), cutlass::Status::kSuccess, cutlassGetStatusString);
    }
};

template <int tile_n>
static bool mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * glu,
        const ggml_cuda_cutlass_weight & weight, const ggml_cuda_cutlass_weight & gate_weight, const ggml_tensor * tmp) {
    const ggml_tensor * x = up->src[1];
    const int m = x->ne[1];
    const int n = up->ne[0];
    const int k = weight.k;
    const size_t off = GGML_PAD(size_t(m) * (k / 2), size_t(128));
    const size_t n_scales = size_t(GGML_PAD(m, 128)) * (k / QK_NVFP4_SUB);
    ggml_cuda_pool_alloc<uint8_t> packed(ctx.pool(), off + n_scales);
    ggml_cuda_pool_alloc<float> rows(ctx.pool(), GGML_PAD(m, 128));
    const nvfp4_input a = { packed.get(), packed.get() + off, rows.get(), m, n, k };
    nvfp4_gemm<tile_n, false> first;
    nvfp4_gemm<tile_n, true> second;
    if (gate) {
        float * g = (float *) tmp->data;
        if (!first.prepare(ctx, a, gate_weight, gate, g) ||
            !second.prepare(ctx, a, weight, up, (float *) glu->data, g, ggml_get_glu_op(glu))) {
            return false;
        }
    } else if (!first.prepare(ctx, a, weight, up, (float *) up->data)) {
        return false;
    }

    cudaStream_t stream = ctx.stream();
    if (m % 128) {
        CUDA_CHECK(cudaMemsetAsync(packed.get() + off, 0, n_scales, stream));
        CUDA_CHECK(cudaMemsetAsync(rows.get() + m, 0, (GGML_PAD(m, 128) - m) * sizeof(float), stream));
    }
    quantize_cutlass_nvfp4_cuda(x, packed.get(), rows.get(), k, stream);
    first.run(stream);
    if (gate) {
        second.run(stream);
    }
    return true;
}

} // namespace ggml_cutlass_sm120

bool ggml_cuda_mul_mat_cutlass(ggml_backend_cuda_context & ctx, ggml_tensor * up, ggml_tensor * gate, ggml_tensor * glu, const ggml_tensor * tmp) {
    const ggml_tensor * x = up->src[1];
    const ggml_tensor * dst = glu ? glu : up;
    const ggml_backend_buffer_type_t buft = ggml_backend_cuda_buffer_type(ctx.device);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_prec_get_src(up, 1);
    if (!up->src[0] || !x || !x->data || !dst->data || !ggml_is_matrix(x) || !ggml_is_matrix(dst) ||
        !ggml_is_contiguous(x) || (x->type != GGML_TYPE_F32 && x->type != GGML_TYPE_BF16) ||
        dst->type != GGML_TYPE_F32 || x->ne[0] != up->src[0]->ne[0] || dst->ne[0] != up->src[0]->ne[1] ||
        x->ne[1] != dst->ne[1] || x->ne[1] < 1 || x->ne[1] > INT_MAX - 128 ||
        !ggml_cuda_mmq_prec_src1_supported(prec) || ggml_cuda_mmq_get_prec_src1(up->src[0]->type, prec, cc) != GGML_PREC_Q4 ||
        !ggml_cuda_is_aligned(dst, 16) || !ggml_is_contiguous(dst) ||
        !x->buffer || !dst->buffer || ggml_backend_buffer_get_type(x->buffer) != buft ||
        ggml_backend_buffer_get_type(dst->buffer) != buft) {
        return false;
    }

    ggml_cuda_cutlass_weight weight;
    ggml_cuda_cutlass_weight gate_weight;
    if (!ggml_cuda_cutlass_weight_from_tensor(up->src[0], weight)) {
        return false;
    }
    if (x->ne[1] > INT_MAX / std::max(weight.k, dst->ne[0])) {
        return false;
    }
    // Both projections derive their activation scales from x. Each epilogue applies its own weight scale.
    if (gate && (!tmp || !tmp->data || !tmp->buffer || !glu ||
            ggml_backend_buffer_get_type(tmp->buffer) != buft ||
            tmp->type != GGML_TYPE_F32 || !ggml_cuda_is_aligned(tmp, 16) || !ggml_is_contiguous(tmp) ||
            !ggml_are_same_shape(tmp, up) || gate->src[1] != x || ggml_prec_get_src(gate, 1) != prec ||
            !ggml_are_same_shape(up, gate) || !ggml_are_same_shape(up, glu) || glu->type != GGML_TYPE_F32 ||
            !ggml_cuda_cutlass_weight_from_tensor(gate->src[0], gate_weight) || gate_weight.k != weight.k ||
            ggml_cuda_should_use_mmvq(up->src[0]->type, cc, x->ne[1]) ||
            ggml_cuda_should_use_mmq_few(up->src[0], x, nullptr, up, cc))) {
        return false;
    }

    const int64_t tiles = ((x->ne[1] + 127) / 128) * ((up->ne[0] + 127) / 128);
    if (tiles < ggml_cuda_info().devices[ctx.device].nsm || up->ne[0] % 128 == 64) {
        return ggml_cutlass_sm120::mul_mat<64>(ctx, up, gate, glu, weight, gate_weight, tmp);
    }
    return ggml_cutlass_sm120::mul_mat<128>(ctx, up, gate, glu, weight, gate_weight, tmp);
}
#endif // GGML_CUDA_CUTLASS
