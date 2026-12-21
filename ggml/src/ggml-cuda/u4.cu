#include "u4.cuh"
#include "u4-kernels.cuh"

#include <algorithm>

// Accuracy reference: FP32 products with compensated sums, one block per tile of 16 rows and column.
static __global__ void u4_mul_mat_ref(const char * w, const int tiles, const int nu, const float * x, const int64_t stride, float * dst) {
    const int tile = blockIdx.x, col = blockIdx.y, i = threadIdx.x;
    const int j = i/64, hi = (i/32)%2, k = i%32;
    const int64_t    size = (int64_t) tiles*nu*16;
    const uint8_t  * xq = (const uint8_t *) w + ((int64_t) tile*nu*128 + j*32 + (k%16)/4)*16 + (k/16)*8 + k%4;
    const half2    * xd = (const half2   *) (w + size*128) + (int64_t) tile*nu*16;
    const uint8_t  * xm = (const uint8_t *) (w + size*132) + (int64_t) tile*nu*16;

    float sum[16] = {}, comp[16] = {};
    for (int u = 0; u < nu; u++) {
        const float xi = x[col*stride + u*256 + i];
#pragma unroll
        for (int r = 0; r < 16; r++) {
            const int   q  = ((xq[(int64_t) u*2048 + (r%8)*64 + (r/8)*4] >> 4*hi) & 15) ^ 8;
            const half2 dm = xd[u*16 + r];
            const float y  = fmaf(__low2float(dm), (float) q, -__high2float(dm)*(float) xm[u*16 + r])*xi - comp[r];
            const float t  = sum[r] + y;
            comp[r] = (t - sum[r]) - y;
            sum[r]  = t;
        }
    }
    __shared__ double s[16][256];
    for (int r = 0; r < 16; r++) {
        s[r][i] = (double) sum[r] - (double) comp[r];
    }
    __syncthreads();
    if (i < 16) {
        double total = 0.0;
        for (int n = 0; n < 256; n++) {
            total += s[i][n];
        }
        dst[((int64_t) col*tiles + tile)*16 + i] = (float) total;
    }
}

int ggml_cuda_u4_planes() {
    static const int planes = [] {
        const char * env = getenv("GGML_CUDA_U4_BITS");
        return env != nullptr && atoi(env) == 16 ? 4 : 3;
    }();
    return planes;
}

template <int P>
struct u4_kernel {
    void (*fn)(u4_mats, const u4_act<P> *, const float *, float, int, int);
    int ncg;
    int tiles;
    int warps;
    int nbytes_shared;
};

template <int P, int ncg, int nt, int nw, int nv, bool clamp, bool swiglu, bool lora, bool part = false>
static u4_kernel<P> u4_get_kernel() {
    static const u4_kernel<P> k = [] {
        u4_kernel<P> r = { u4_mul_mat<P, ncg, nt, nw, nv, clamp, swiglu, lora, part>, ncg, (swiglu ? nt/2 : nt)*nv, nw*nv,
            std::max(1, (nw - 1)*nv*nt*ncg*4*32)*(int) sizeof(float) };
        CUDA_CHECK(cudaFuncSetAttribute(r.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, r.nbytes_shared));
        return r;
    }();
    return k;
}

static int u4_ncg(const int ncol, const bool swiglu) {
    return ncol <= 32 ? (ncol + 7)/8 : swiglu || ggml_cuda_u4_planes() == 3 ? 4 : 8;
}

// fastest configurations on an RTX 3090
template <int P>
static u4_kernel<P> u4_select(const int ncol, const bool swiglu, const bool lora) {
    constexpr bool p3 = P == 3;
    if (swiglu) {
        switch (u4_ncg(ncol, swiglu)) {
            case 1:  return u4_get_kernel<P, 1, 2, p3 ? 2 : 4, 1, false, true, false>();
            case 2:  return u4_get_kernel<P, 2, 4, 2, 1, true,  true, false>();
            case 3:  return u4_get_kernel<P, 3, 4, 2, 1, true,  true, false>();
            default: return ncol > 32 ? u4_get_kernel<P, 4, 4, 1, 4, false, true, false>() :
                                        u4_get_kernel<P, 4, p3 ? 4 : 2, p3 ? 2 : 3, 1, p3, true, false>();
        }
    }
    if (lora) {
        switch (u4_ncg(ncol, swiglu)) {
            case 1:  return u4_get_kernel<P, 1, p3 ? 1 : 2, p3 ? 2 : 4, 1, false, false, true>();
            case 2:  return u4_get_kernel<P, 2, 2, p3 ? 3 : 4, 1, !p3,   false, true>();
            case 3:  return u4_get_kernel<P, 3, 2, 4, 1, true,  false, true>();
            case 4:
                if (ncol <= 32) {
                    return u4_get_kernel<P, 4, p3 ? 3 : 2, 4, 1, true, false, true>();
                }
                [[fallthrough]];
            default: return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, true>();
        }
    }
    switch (u4_ncg(ncol, swiglu)) {
        case 1:  return u4_get_kernel<P, 1, 1, 2, 1, false, false, false>();
        case 2:  return u4_get_kernel<P, 2, p3 ? 2 : 4, p3 ? 3 : 4, 1, !p3, false, false>();
        case 3:  return u4_get_kernel<P, 3, 4, 4, 1, true,  false, false>();
        case 4:
            if (ncol <= 32) {
                return u4_get_kernel<P, 4, p3 ? 2 : 4, p3 ? 3 : 4, 1, p3, false, false>();
            }
            [[fallthrough]];
        default: return u4_get_kernel<P, p3 ? 4 : 8, p3 ? 3 : 2, p3 ? 1 : 2, p3 ? 4 : 2, p3, false, false>();
    }
}

template <int P>
static u4_kernel<P> u4_select(const ggml_cuda_u4_plan & plan) {
    return plan.mats.n_units ? u4_get_kernel<P, 2, 4, 4, 1, true, false, false, true>() : u4_select<P>(plan.ncol, plan.swiglu, plan.lora_a != nullptr);
}

bool ggml_cuda_u4_supported(const ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const ggml_tensor * x = op->src[1];
    return op->op == GGML_OP_MUL_MAT && w->type == GGML_TYPE_Q4_U && w->view_src == nullptr && w->ne[1] % 16 == 0 && w->ne[2]*w->ne[3] == 1 &&
        op->src[2] == nullptr && op->src[3] == nullptr &&
        x->type == GGML_TYPE_F32 && x->nb[0] == sizeof(float) && x->nb[1] % 16 == 0 && (x->ne[2]*x->ne[3] == 1 || ggml_is_contiguous(x)) &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
}

void ggml_cuda_u4_launch(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, const void * act) {
    ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
        const auto k = u4_select<planes()>(plan);
        const int nsets = (plan.ncol + 8*k.ncg - 1)/(8*k.ncg);
        int blocks = 0;
        for (int i = 0; i < (plan.swiglu ? 1 : plan.mats.n); ++i) {
            blocks += (plan.mats.tiles[i] + k.tiles - 1)/k.tiles;
        }
        k.fn<<<dim3(nsets, blocks), dim3(32, k.warps), k.nbytes_shared, ctx.stream()>>>(
            plan.mats, a, plan.lora_b, plan.lora_scale, plan.nu, plan.ncol);
        CUDA_CHECK(cudaGetLastError());
    });
}

u4_first ggml_cuda_u4_first(const ggml_cuda_u4_plan & plan, int & lines) {
    static const int limit = [] { const char * env = getenv("GGML_CUDA_U4_PREFETCH"); return env ? atoi(env) : 2048; }();
    u4_first f = { plan.mats, plan.swiglu, 0, 0, plan.nu };
    ggml_cuda_u4_dispatch(nullptr, [&](auto *, auto planes) {
        f.units = u4_select<planes()>(plan).warps; // they split the units
    });
    for (int i = 0; i < plan.mats.n; ++i) {
        f.tiles += plan.mats.tiles[i];
    }
    f.tiles = std::min(f.tiles, limit/(2*f.units));
    lines   = f.tiles*f.units*(2048/U4_LINE);
    return f;
}

static void u4_set_x(ggml_cuda_u4_plan & plan, const ggml_tensor * x) {
    plan.x    = x;
    plan.nu   = x->ne[0]/256;
    plan.ncol = ggml_nrows(x);
    plan.ncg  = plan.mats.n_units ? 2 : u4_ncg(plan.ncol, plan.swiglu);
}

static int u4_groups(const ggml_cuda_u4_plan & plan) { // groups of 8 columns in all sets
    return (plan.ncol + 8*plan.ncg - 1)/(8*plan.ncg)*plan.ncg;
}

size_t ggml_cuda_u4_act_size(const ggml_cuda_u4_plan & plan) {
    return (size_t) plan.nu*u4_groups(plan)*(ggml_cuda_u4_planes() == 3 ? sizeof(u4_act<3>) : sizeof(u4_act<4>));
}

// The activations are quantized before dst is written, so dst can overlap src1.
static void u4_run(ggml_backend_cuda_context & ctx, const ggml_cuda_u4_plan & plan, const ggml_cuda_u4_source * source = nullptr) {
    ggml_cuda_pool_alloc<char> act(ctx.pool(), ggml_cuda_u4_act_size(plan));
    if (source) {
        (*source)(act.get(), plan.nu, plan.ncg, u4_groups(plan));
    } else {
        ggml_cuda_u4_dispatch(act.get(), [&](auto * a, auto planes) {
            u4_quantize<planes()><<<dim3(plan.nu, u4_groups(plan)), dim3(32, 8), 0, ctx.stream()>>>(
                (const float *) plan.x->data, plan.x->nb[1]/sizeof(float), plan.lora_a, a, plan.nu, plan.ncg, plan.ncol);
        });
    }
    ggml_cuda_u4_launch(ctx, plan, act.get());
}

static void u4_add(u4_mats & mats, const ggml_tensor * mm, const ggml_tensor * dst) {
    mats.w    [mats.n] = (const char *) mm->src[0]->data;
    mats.dst  [mats.n] = (float *) dst->data;
    mats.tiles[mats.n] = mm->src[0]->ne[1]/16;
    mats.n++;
}

void ggml_cuda_u4_mul_mat(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_u4_source * source) {
    if (ggml_get_op_params_i32(dst, 2) != 0) {
        return; // done by the DFlash2 lattice op, see ggml_dflash2_lattice_set_partial
    }
    static const bool ref = getenv("GGML_CUDA_U4_REF") != nullptr; // accuracy checks, set GGML_CUDA_U4_FUSION=0 with it
    if (ref && !source) {
        const ggml_tensor * w = dst->src[0];
        const ggml_tensor * x = dst->src[1];
        u4_mul_mat_ref<<<dim3(w->ne[1]/16, ggml_nrows(x)), 256, 0, ctx.stream()>>>((const char *) w->data, w->ne[1]/16, w->ne[0]/256,
            (const float *) x->data, x->nb[1]/sizeof(float), (float *) dst->data);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    ggml_cuda_u4_plan plan;
    u4_add(plan.mats, dst, dst);
    u4_set_x(plan, dst->src[1]);
    u4_run(ctx, plan, source);
}

void ggml_cuda_u4_mul_vec(cudaStream_t stream, const ggml_tensor * w, const float * x, float * y) {
    const int nu    = w->ne[0]/256;
    const int tiles = w->ne[1]/16;
    u4_mats mats{};
    mats.w    [0] = (const char *) w->data;
    mats.dst  [0] = y;
    mats.tiles[0] = tiles;
    mats.n = 1;

    char * act;
    CUDA_CHECK(cudaMalloc(&act, nu*sizeof(u4_act<4>)));
    ggml_cuda_u4_dispatch(act, [&](auto * a, auto planes) {
        const auto k = u4_select<planes()>(1, false, false);
        u4_quantize<planes()><<<dim3(nu, 1), dim3(32, 8), 0, stream>>>(x, w->ne[0], nullptr, a, nu, 1, 1);
        k.fn<<<dim3(1, (tiles + k.tiles - 1)/k.tiles), dim3(32, k.warps), k.nbytes_shared, stream>>>(mats, a, nullptr, 0.0f, nu, 1);
    });
    CUDA_CHECK(cudaStreamSynchronize(stream));
    CUDA_CHECK(cudaFree(act));
}

void ggml_cuda_u4_mul_mat_part(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const uint32_t units, const u4_row * rows, const float * coef, u4_max * maxima) {
    GGML_ASSERT(ggml_nrows(dst) <= 16);
    ggml_cuda_u4_plan plan;
    u4_add(plan.mats, dst, dst);
    plan.mats.maxima = maxima;
    plan.mats.rows   = rows;
    plan.mats.coef   = coef;
    for (int u = 0; u < dst->src[0]->ne[0]/256; ++u) {
        if (units >> u & 1) {
            plan.mats.units[plan.mats.n_units++] = u;
        }
    }
    u4_set_x(plan, dst->src[1]);
    u4_run(ctx, plan);
}

static bool u4_fusion_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_U4_FUSION");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

bool ggml_cuda_u4_is_mm(const ggml_tensor * t) {
    return t->op == GGML_OP_MUL_MAT && t->src[0]->type == GGML_TYPE_Q4_U && ggml_get_op_params_i32(t, 2) == 0;
}

static bool u4_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return (char *) a->data < (char *) b->data + ggml_nbytes(b) && (char *) b->data < (char *) a->data + ggml_nbytes(a);
}

bool ggml_cuda_u4_make_plan(const ggml_cgraph * cgraph, const int i, ggml_cuda_u4_plan & plan) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!ggml_cuda_u4_is_mm(mm) || !u4_fusion_enabled()) {
        return false;
    }
    u4_mats & mats = plan.mats;

    const ggml_op ops_glu[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
    const int out_glu = i + 2;
    if (ggml_can_fuse_subgraph(cgraph, i, 3, ops_glu, &out_glu, 1)) {
        const ggml_tensor * glu  = cgraph->nodes[i + 2];
        const ggml_tensor * gate = glu->src[0];
        const ggml_tensor * up   = glu->src[1];
        if (up != nullptr && ggml_cuda_u4_is_mm(gate) && ggml_cuda_u4_is_mm(up) && gate != up && gate->src[1] == up->src[1] && ggml_are_same_shape(gate, up) &&
                ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU && glu->type == GGML_TYPE_F32 && ggml_is_contiguous(glu)) {
            u4_add(mats, gate, glu);
            u4_add(mats, up,   glu);
            plan.swiglu  = true;
            plan.n_reads = 2;
            plan.last    = out_glu;
            u4_set_x(plan, mm->src[1]);
            return true;
        }
    }

    // build_lora_mm: ADD(w*x, SCALE(b*(a*x)))
    const ggml_op ops_lora[] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_ADD };
    const int out_lora = i + 4;
    if (ggml_can_fuse_subgraph(cgraph, i, 5, ops_lora, &out_lora, 1)) {
        const ggml_tensor * ax    = cgraph->nodes[i + 1];
        const ggml_tensor * bax   = cgraph->nodes[i + 2];
        const ggml_tensor * scale = cgraph->nodes[i + 3];
        const ggml_tensor * add   = cgraph->nodes[i + 4];
        const ggml_tensor * a = ax->src[0];
        const ggml_tensor * b = bax->src[0];
        if (add->src[0] == mm && add->src[1] == scale && scale->src[0] == bax && bax->src[1] == ax && ax->src[1] == mm->src[1] &&
                ggml_get_op_params_f32(scale, 1) == 0.0f && ggml_are_same_shape(add, mm) && ggml_is_contiguous(add) && add->type == GGML_TYPE_F32 &&
                a->type == GGML_TYPE_F32 && a->ne[1] == 1 && ggml_is_contiguous(a) && b->type == GGML_TYPE_F32 && b->ne[0] == 1 && ggml_is_contiguous(b)) {
            plan.lora_a     = (const float *) a->data;
            plan.lora_b     = (const float *) b->data;
            plan.lora_scale = ggml_get_op_params_f32(scale, 0);
            plan.n_reads    = 2;
            plan.last       = out_lora;
            u4_add(mats, mm, add);
            u4_set_x(plan, mm->src[1]);
            return true;
        }
    }

    int last = i;
    const ggml_tensor * group[U4_MAX_MATS];
    for (int j = i; j < cgraph->n_nodes && mats.n < U4_MAX_MATS; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (ggml_cuda_is_view_or_noop(node)) {
            continue;
        }
        if (!ggml_cuda_u4_is_mm(node) || node->src[1] != mm->src[1] ||
                std::any_of(group, group + mats.n, [&](const ggml_tensor * t) { return u4_overlap(t, node); })) {
            break;
        }
        group[mats.n] = node;
        u4_add(mats, node, node);
        last = j;
    }
    plan.n_reads = mats.n;
    plan.last    = last;
    u4_set_x(plan, mm->src[1]);
    return true;
}

int ggml_cuda_u4_try_fuse(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i, const ggml_cuda_u4_source * source) {
    ggml_cuda_u4_plan plan;
    if (!ggml_cuda_u4_make_plan(cgraph, i, plan) || plan.last == i || (source && plan.lora_a)) {
        return 0;
    }
    u4_run(ctx, plan, source);
    return plan.last - i;
}

void ggml_cuda_u4_gather(ggml_cgraph * cgraph) {
    if (!u4_fusion_enabled()) {
        return;
    }
    for (int i = 0; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * mm = cgraph->nodes[i];
        if (!ggml_cuda_u4_is_mm(mm)) {
            continue;
        }
        const ggml_tensor * x = mm->src[1];
        for (int j = i + 1, n = 1; j < std::min(cgraph->n_nodes, i + 64) && n < U4_MAX_MATS; ++j) {
            const ggml_tensor * node = cgraph->nodes[j];
            if (node->view_src != nullptr && (node->view_src == x || node->view_src == x->view_src) && !ggml_cuda_is_view_or_noop(node)) {
                break; // written in place
            }
            if (ggml_cuda_u4_is_mm(node) && node->src[1] == x) {
                std::rotate(cgraph->nodes + i + 1, cgraph->nodes + j, cgraph->nodes + j + 1);
                i++, n++;
            }
        }
    }
}
