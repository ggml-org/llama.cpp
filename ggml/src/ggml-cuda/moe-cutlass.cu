#include "moe-cutlass.cuh"

#ifdef GGML_CUDA_CUTLASS
#include "mmq.cuh"
#include "mmvq.cuh"

#include "cute/tensor.hpp"
#include "cutlass/cutlass.h"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/group_array_problem_shape.hpp"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace ggml_cutlass_moe {

using namespace cute;

static __global__ void count_routes(ggml_cuda_moe_routes routes) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = route < routes.count ? routes.expert(route) : -1;
    const unsigned peers = __match_any_sync(0xffffffff, e);
    if (unsigned(e) < unsigned(routes.experts) && int(threadIdx.x % 32) == __ffs(peers) - 1) {
        atomicAdd(routes.bounds + e, __popc(peers));
    }
}

static __global__ void scan_routes(ggml_cuda_moe_routes routes, int * offsets) {
    extern __shared__ int sums[];
    const int e = threadIdx.x;
    sums[e] = routes.bounds[e];
    __syncthreads();
    for (int step = 1; step < routes.experts; step *= 2) {
        const int prev = e >= step ? sums[e - step] : 0;
        __syncthreads();
        sums[e] += prev;
        __syncthreads();
    }
    if (e == 0) {
        routes.bounds[0] = 0;
    }
    routes.bounds[e + 1] = sums[e];
    offsets[e] = e == 0 ? 0 : sums[e - 1];
}

static __global__ void scatter_routes(ggml_cuda_moe_routes routes, int * offsets) {
    const int route = blockIdx.x * blockDim.x + threadIdx.x;
    const int e = route < routes.count ? routes.expert(route) : -1;
    const unsigned peers = __match_any_sync(0xffffffff, e);
    if (route >= routes.count) {
        return;
    }
    if (unsigned(e) >= unsigned(routes.experts)) {
        routes.rows[route] = -1;
        return;
    }

    const int leader = __ffs(peers) - 1;
    const int lane = threadIdx.x % 32;
    const int start = lane == leader ? atomicAdd(offsets + e, __popc(peers)) : 0;
    routes.rows[route] = __shfl_sync(peers, start, leader) + __popc(peers & ((1u << lane) - 1));
}

static ggml_cuda_moe_routes group_routes(const ggml_tensor * mm, int * storage, cudaStream_t stream) {
    const ggml_tensor * ids = mm->src[2];
    const int experts = mm->src[0]->ne[2];
    const int count = ggml_nelements(ids);
    ggml_cuda_moe_routes routes = {
        (const int32_t *) ids->data, int64_t(ids->nb[1] / sizeof(int32_t)), int(ids->ne[0]),
        experts, count, storage, storage + experts + 1,
    };
    constexpr int threads = 256;
    const int blocks = (count - 1) / threads + 1;
    int * offsets = routes.rows + count;
    CUDA_CHECK(cudaMemsetAsync(storage, 0, experts * sizeof(int), stream));
    count_routes<<<blocks, threads, 0, stream>>>(routes);
    scan_routes<<<1, experts, experts * sizeof(int), stream>>>(routes, offsets);
    scatter_routes<<<blocks, threads, 0, stream>>>(routes, offsets);
    CUDA_CHECK(cudaGetLastError());
    return routes;
}

template <bool mx> struct kernel_traits {
    using Scale   = std::conditional_t<mx, cutlass::float_ue8m0_t, cutlass::float_ue4m3_t>;
    using Output  = float;
    using FP4     = cutlass::float_e2m1_t;
    using NVFP4   = cutlass::nv_float4_t<FP4>;
    using ElementAMainloop = std::conditional_t<mx, cute::tuple<FP4, Scale>, NVFP4>;
    using ElementBMainloop = std::conditional_t<mx, cute::tuple<cutlass::float_e4m3_t, Scale>, NVFP4>;
    using LayoutA          = cutlass::layout::RowMajor;
    using LayoutB          = cutlass::layout::ColumnMajor;
    using LayoutD          = cutlass::layout::ColumnMajor;
    using TileShape        = Shape<_128, _64, _128>;
    using ClusterShape     = Shape<_1, _1, _1>;

    static constexpr int alignment_a = 32;
    static constexpr int alignment_b = mx ? 16 : 32;
    static constexpr int alignment_d = 4;

    using CollectiveEpilogue = typename cutlass::epilogue::collective::CollectiveBuilder<
        cutlass::arch::Sm120,
        cutlass::arch::OpClassBlockScaledTensorOp,
        TileShape,
        ClusterShape,
        cutlass::epilogue::collective::EpilogueTileAuto,
        float,
        float,
        void,
        LayoutD *,
        alignment_d,
        Output,
        LayoutD *,
        alignment_d,
        cutlass::epilogue::collective::EpilogueScheduleAuto>::CollectiveOp;
    using StageCount         = cutlass::gemm::collective::StageCountAutoCarveout<static_cast<int>(
        sizeof(typename CollectiveEpilogue::SharedStorage))>;
    using CollectiveMainloop = typename cutlass::gemm::collective::CollectiveBuilder<
        cutlass::arch::Sm120,
        cutlass::arch::OpClassBlockScaledTensorOp,
        ElementAMainloop,
        LayoutA *,
        alignment_a,
        ElementBMainloop,
        LayoutB *,
        alignment_b,
        float,
        TileShape,
        ClusterShape,
        StageCount,
        cutlass::gemm::collective::KernelScheduleAuto>::CollectiveOp;
    using ProblemShape = cutlass::gemm::GroupProblemShape<Shape<int, int, int>>;
    using GemmKernel = cutlass::gemm::kernel::GemmUniversal<ProblemShape, CollectiveMainloop, CollectiveEpilogue, void>;
    using Gemm       = cutlass::gemm::device::GemmUniversalAdapter<GemmKernel>;
    using StrideA    = typename GemmKernel::InternalStrideA;
    using StrideB    = typename GemmKernel::InternalStrideB;
    using StrideD    = typename GemmKernel::InternalStrideD;
    using LayoutSFA  = typename CollectiveMainloop::InternalLayoutSFA;
    using LayoutSFB  = typename CollectiveMainloop::InternalLayoutSFB;
    using BlockScaleConfig = typename CollectiveMainloop::Sm1xxBlkScaledConfig;

    static constexpr int scale_granularity = CollectiveMainloop::SFVecSize;
    static_assert(scale_granularity == (mx ? QK_MXFP4 : QK_NVFP4_SUB));
};

template <typename Traits> struct grouped_metadata {
    typename Traits::ProblemShape::UnderlyingProblemShape * shapes;
    const typename Traits::Gemm::ElementA **                a;
    const typename Traits::Gemm::ElementB **                b;
    typename Traits::Output **                              d;
    typename Traits::StrideA *                              stride_a;
    typename Traits::StrideB *                              stride_b;
    typename Traits::StrideD *                              stride_d;
    const typename Traits::Scale **                         scale_a;
    const typename Traits::Scale **                         scale_b;
    typename Traits::LayoutSFA *                            layout_scale_a;
    typename Traits::LayoutSFB *                            layout_scale_b;
};

static size_t align_up(size_t value, size_t alignment = 128) {
    return (value + alignment - 1) & ~(alignment - 1);
}

template <typename T> static T * take(char * base, size_t & offset, int count) {
    offset     = align_up(offset, alignof(T) > 128 ? alignof(T) : 128);
    T * result = base == nullptr ? nullptr : reinterpret_cast<T *>(base + offset);
    offset += sizeof(T) * count;
    return result;
}

template <typename Traits> static grouped_metadata<Traits> make_metadata(char * base, int groups, size_t & size) {
    size = 0;
    grouped_metadata<Traits> result;
    result.shapes         = take<typename Traits::ProblemShape::UnderlyingProblemShape>(base, size, groups);
    result.a              = take<const typename Traits::Gemm::ElementA *>(base, size, groups);
    result.b              = take<const typename Traits::Gemm::ElementB *>(base, size, groups);
    result.d              = take<typename Traits::Output *>(base, size, groups);
    result.stride_a       = take<typename Traits::StrideA>(base, size, groups);
    result.stride_b       = take<typename Traits::StrideB>(base, size, groups);
    result.stride_d       = take<typename Traits::StrideD>(base, size, groups);
    result.scale_a        = take<const typename Traits::Scale *>(base, size, groups);
    result.scale_b        = take<const typename Traits::Scale *>(base, size, groups);
    result.layout_scale_a = take<typename Traits::LayoutSFA>(base, size, groups);
    result.layout_scale_b = take<typename Traits::LayoutSFB>(base, size, groups);
    size                  = align_up(size);
    return result;
}

template <bool mx>
static __global__ void setup_metadata(grouped_metadata<kernel_traits<mx>> meta, ggml_cuda_moe_routes routes,
        ggml_cuda_moe_input input, ggml_cuda_cutlass_weight gate, ggml_cuda_cutlass_weight up,
        float * dst, int n, int groups) {
    using traits = kernel_traits<mx>;
    using config = typename traits::BlockScaleConfig;
    using problem = typename traits::ProblemShape::UnderlyingProblemShape;

    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    if (g >= groups) {
        return;
    }
    const bool second = g >= routes.experts;
    const auto w = second ? up : gate;
    const int e = second ? g - routes.experts : g;
    const int rows = routes.bounds[e + 1] - routes.bounds[e];
    const int first = rows ? routes.bounds[e] : 0;
    const int k = input.k;
    const int scales = k / traits::scale_granularity;
    const int padded_n = GGML_PAD(n, 128);

    meta.shapes[g] = problem(n, rows, k);
    meta.a[g] = reinterpret_cast<const typename traits::Gemm::ElementA *>(w.values + int64_t(e) * n * (k / 2));
    meta.b[g] = reinterpret_cast<const typename traits::Gemm::ElementB *>(input.values + int64_t(first) * (mx ? k : k / 2));
    meta.d[g] = dst + (int64_t(first) + (second ? routes.count : 0)) * n;
    meta.stride_a[g] = cutlass::make_cute_packed_stride(typename traits::StrideA{}, make_shape(n, k, 1));
    meta.stride_b[g] = cutlass::make_cute_packed_stride(typename traits::StrideB{}, make_shape(rows, k, 1));
    meta.stride_d[g] = cutlass::make_cute_packed_stride(typename traits::StrideD{}, make_shape(n, rows, 1));
    meta.scale_a[g] = reinterpret_cast<const typename traits::Scale *>(w.scales + int64_t(e) * padded_n * scales);
    meta.scale_b[g] = reinterpret_cast<const typename traits::Scale *>(input.scales + (rows ? routes.scale_row(e) * scales : 0));
    const auto shape = make_shape(padded_n, rows ? rows : 1, k, 1);
    meta.layout_scale_a[g] = config::tile_atom_to_shape_SFA(shape);
    meta.layout_scale_b[g] = config::tile_atom_to_shape_SFB(shape);
}

template <bool mx>
static bool project(ggml_backend_cuda_context & ctx, ggml_cuda_moe_routes routes, ggml_cuda_moe_input input,
        const ggml_tensor * mm, const ggml_tensor * up, float * dst) {
    using traits = kernel_traits<mx>;
    using gemm_t = typename traits::Gemm;
    ggml_cuda_cutlass_weight w;
    ggml_cuda_cutlass_weight u;
    if (!ggml_cuda_cutlass_weight_from_tensor(mm->src[0], w) || w.k != input.k ||
        (up && (!ggml_cuda_cutlass_weight_from_tensor(up->src[0], u) || u.k != input.k))) {
        return false;
    }

    const int groups = routes.experts * (up ? 2 : 1);
    size_t bytes;
    make_metadata<traits>(nullptr, groups, bytes);
    ggml_cuda_pool_alloc<char> storage(ctx.pool(), bytes);
    const auto meta = make_metadata<traits>(storage.get(), groups, bytes);
    setup_metadata<mx><<<(groups + 127) / 128, 128, 0, ctx.stream()>>>(meta, routes, input, w, u, dst, mm->ne[0], groups);
    CUDA_CHECK(cudaGetLastError());

    cutlass::KernelHardwareInfo hw{};
    CUDA_CHECK(cudaGetDevice(&hw.device_id));
    hw.sm_count = ggml_cuda_info().devices[ctx.device].nsm;
    typename traits::ProblemShape shapes{};
    shapes.num_groups = groups;
    shapes.problem_shapes = meta.shapes;
    shapes.host_problem_shapes = nullptr;
    typename gemm_t::Arguments args = {
        cutlass::gemm::GemmUniversalMode::kGrouped,
        shapes,
        { meta.a, meta.stride_a, meta.b, meta.stride_b, meta.scale_a, meta.layout_scale_a, meta.scale_b, meta.layout_scale_b },
        { {}, nullptr, nullptr, meta.d, meta.stride_d },
        hw,
    };
    args.epilogue.thread.alpha = 1.0f;
    args.epilogue.thread.beta  = 0.0f;

    gemm_t gemm;
    if (gemm.can_implement(args) != cutlass::Status::kSuccess) {
        return false;
    }
    ggml_cuda_pool_alloc<char> workspace(ctx.pool());
    const size_t size = gemm_t::get_workspace_size(args);
    void * ptr = size ? workspace.alloc(size) : nullptr;
    if (gemm.initialize(args, ptr, ctx.stream()) != cutlass::Status::kSuccess) {
        return false;
    }
    CUDA_CHECK_GEN(gemm.run(ctx.stream()), cutlass::Status::kSuccess, cutlassGetStatusString);
    return true;
}

static bool supported(ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    const ggml_tensor * w = mm->src[0];
    const ggml_tensor * x = mm->src[1];
    const ggml_tensor * ids = mm->src[2];
    const ggml_tensor * scale = ggml_get_src_scale(mm, 0);
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_prec prec = ggml_cuda_mmq_get_prec(ggml_prec_get_src(mm, 1));
    const bool mx = w->type == GGML_TYPE_MXFP4;
    return ggml_cuda_repack_is_cutlass_blockscaled(w) && w->ne[1] % 4 == 0 &&
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_BF16) && ggml_is_contiguous(x) &&
        mm->type == GGML_TYPE_F32 && ggml_is_contiguous(mm) && ids->nb[0] == sizeof(int32_t) &&
        ids->nb[1] % sizeof(int32_t) == 0 && ids->ne[1] > get_mmvq_mmid_max_batch(w->type, cc) &&
        ggml_nelements(ids) <= INT_MAX / std::max<int64_t>(GGML_PAD(w->ne[0], 128), w->ne[1]) &&
        (!scale || (scale->type == GGML_TYPE_F32 && ggml_is_contiguous(scale))) &&
        ggml_cuda_mmq_prec_src1_supported(prec) && (!mx || prec == GGML_PREC_UNDEFINED) &&
        ggml_cuda_mmq_get_prec_src1(w->type, prec, cc) == GGML_PREC_Q4;
}

template <bool mx>
static bool run(ggml_backend_cuda_context & ctx, const ggml_tensor * first, const ggml_cuda_moe_ffn * ffn, ggml_tensor * dst) {
    const ggml_tensor * ids = first->src[2];
    const ggml_tensor * up = ffn ? ffn->up.mm : nullptr;
    const ggml_tensor * down = ffn ? ffn->down.mm : first;
    const int k1 = GGML_PAD(first->src[0]->ne[0], 128);
    const int k2 = GGML_PAD(down->src[0]->ne[0], 128);
    const int k = std::max(k1, k2);
    const int experts = first->src[0]->ne[2];
    const int count = ggml_nelements(ids);
    const int64_t width = std::max(first->ne[0] * (up ? 2 : 1), down->ne[0]);
    ggml_cuda_pool_alloc<int> storage(ctx.pool(), count + 2 * experts + 1);
    const auto routes = group_routes(first, storage.get(), ctx.stream());

    // W2 consumes the quantized GLU output after the W13 accumulators are dead.
    const size_t scales = GGML_PAD(size_t(count) + 127 * experts, size_t(128)) * (k / (mx ? QK_MXFP4 : QK_NVFP4_SUB));
    ggml_cuda_pool_alloc<uint8_t> values(ctx.pool(), size_t(count) * (mx ? k : k / 2));
    ggml_cuda_pool_alloc<uint8_t> tiled(ctx.pool(), scales);
    ggml_cuda_pool_alloc<float> row_scale(ctx.pool(), count);
    ggml_cuda_pool_alloc<float> acc(ctx.pool(), count * width);
    ggml_cuda_moe_input input{values.get(), tiled.get(), row_scale.get(), k1};
    ggml_cuda_quantize_moe_input(first->src[1], input, routes, mx, ctx.stream());
    if (!project<mx>(ctx, routes, input, first, up, acc.get())) {
        return false;
    }

    if (ffn) {
        input.k = k2;
        ggml_cuda_quantize_moe_glu(*ffn, acc.get(), row_scale.get(), input, routes, mx, ctx.stream());
        if (!project<mx>(ctx, routes, input, down, nullptr, acc.get())) {
            return false;
        }
    }

#ifdef GGML_CUDA_DEBUG
    GGML_LOG_DEBUG("%s: CUTLASS %s %s, experts = %d, routes = %d, tokens = %d\n", __func__,
        mx ? "MXFP4" : "NVFP4", ffn ? "grouped W13/W2" : "grouped MUL_MAT_ID",
        experts, count, int(ids->ne[1]));
#endif
    const ggml_cuda_moe_projection output = ffn ? ffn->down : ggml_cuda_moe_projection{first, nullptr};
    ggml_cuda_moe_scatter(output, acc.get(), row_scale.get(), routes, ffn ? ffn->weights : nullptr, dst, ctx.stream());
    return true;
}

} // namespace ggml_cutlass_moe

bool ggml_cuda_mul_mat_id_cutlass(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    using namespace ggml_cutlass_moe;
    if (!supported(ctx, dst)) {
        return false;
    }
    return dst->src[0]->type == GGML_TYPE_MXFP4 ? run<true>(ctx, dst, nullptr, dst) : run<false>(ctx, dst, nullptr, dst);
}

bool ggml_cuda_moe_cutlass(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_ffn & ffn) {
    using namespace ggml_cutlass_moe;
    const ggml_tensor * gate = ffn.gate.mm;
    const ggml_tensor * up = ffn.up.mm;
    const ggml_tensor * down = ffn.down.mm;
    if (!supported(ctx, gate) || (up && !supported(ctx, up)) || !supported(ctx, down) ||
        ffn.glu->ne[0] > 8192 || !ggml_is_contiguous(ffn.dst)) {
        return false;
    }
    return gate->src[0]->type == GGML_TYPE_MXFP4 ?
        run<true>(ctx, gate, &ffn, ffn.dst) : run<false>(ctx, gate, &ffn, ffn.dst);
}

#endif // GGML_CUDA_CUTLASS
