#include "../cl-common.h"
#include "../ops.h"

#include <climits>

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// Flash attention with all intermediate state in on-chip global memory (cl_qcom_onchip_global_memory).
// One kernel takes the large batches of F16 KV, another one the small batches and decode. ggml_cl_flash_attn runs the other paths for all that they decline.

// Rows (query x head in the KV group), subgroups and keys per tile of a workgroup, see flash_attn_gmem.cl
static constexpr int FA_GMEM_ROWS = 256;
static constexpr int FA_GMEM_NSG  = 8;
static constexpr int FA_GMEM_KEYS = 256;

// most workgroups that share the keys of a job
static constexpr int FA_GMEM_MAX_SPLIT = 16;

// A workgroup shares the work on K and V between its rows. With few KV heads and fewer rows than this the other paths are faster.
static constexpr int64_t FA_GMEM_MIN_ROWS = 4*FA_GMEM_ROWS;

// Decode kernel, see flash_attn_gmem_decode.cl: rows of a KV head that it takes (twice as many with few KV heads), children of a merge node, number of counters
static constexpr int FA_GMEM_DECODE_MAX_ROWS = 32;
static constexpr int FA_GMEM_DECODE_KIDS     = 8;
static constexpr int FA_GMEM_DECODE_COUNTERS = 1 << 16;

// limit of STEP_VARS in the kernel
static constexpr int64_t FA_GMEM_MAX_KV = 1 << 20;

// Scratch of one workgroup in 4 byte words. The kernel checks it against its slot layout at build time.
static size_t ggml_cl_fa_gmem_slot_words(int dk, int dv) {
    const size_t kb = CEIL_DIV(dk, 32);
    const size_t vb = dv/8;
    return kb*(64*35 + FA_GMEM_ROWS*9) + vb*(8*72 + FA_GMEM_ROWS*8) + FA_GMEM_ROWS*(64 + 16 + 3) + FA_GMEM_NSG*64 + 64;
}

// What does not change between the calls of a layer: device, types, head sizes and parameters.
static bool ggml_cl_fa_gmem_supports(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * dst) {
    // off by default, GGML_OPENCL_FA_GMEM=1 turns it on
    static const bool enabled = [] {
        const char * e = getenv("GGML_OPENCL_FA_GMEM");
        return e != nullptr && atoi(e) != 0;
    }();
    if (!enabled || backend_ctx->gmem_size == 0 || !backend_ctx->fp16_support ||
        !backend_ctx->has_khr_subgroup_shuffle || !backend_ctx->has_integer_dot) {
        return false;
    }
    // tuned on these generations only
    if (backend_ctx->adreno_gen != ADRENO_GPU_GEN::X2E && backend_ctx->adreno_gen != ADRENO_GPU_GEN::A8X) {
        return false;
    }
    if (ggml_opencl_fa_e17_shuffle_loop_crash(backend_ctx)) {
        return false;
    }

    const ggml_tensor * q    = dst->src[0];
    const ggml_tensor * k    = dst->src[1];
    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    // each stream of Q has its own stream of K and V, and of the mask unless there is one mask for all
    if (k->ne[2] == 0 || q->ne[2] % k->ne[2] != 0 || k->ne[3] != q->ne[3] || v->ne[3] != q->ne[3]) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || (mask->ne[3] != 1 && mask->ne[3] != q->ne[3]))) {
        return false;
    }
    const float max_bias = ggml_get_op_params_f32(dst, 1);
    const float softcap  = ggml_get_op_params_f32(dst, 2);
    return max_bias == 0.0f && softcap == 0.0f;
}

// The kernels read Q as float4 or smaller, and K and V as half4 texels.
static bool ggml_cl_fa_gmem_layout_ok(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * mask) {
    const auto * extra_q = (const ggml_tensor_extra_cl *) q->extra;
    if (q->nb[0] != sizeof(float) || (extra_q->offset + q->view_offs) % 16 != 0 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0 || q->nb[3] % 16 != 0) {
        return false;
    }
    for (const ggml_tensor * t : { k, v }) {
        if (t->nb[0] != sizeof(ggml_fp16_t) || t->nb[1] % 8 != 0 || t->nb[2] % 8 != 0) {
            return false;
        }
    }
    return mask == nullptr || mask->nb[0] == sizeof(ggml_fp16_t);
}

// nullptr when the kernel does not build or does not run as workgroups of lws with 64 lanes per subgroup
static cl_kernel ggml_cl_fa_gmem_build(ggml_backend_opencl_context * backend_ctx, const std::string & kernel_src, const char * name, const std::string & defines, size_t lws) {
    // no -cl-finite-math-only, the mask has infinities
    std::string opts = "-cl-std=CL3.0 -cl-mad-enable -cl-unsafe-math-optimizations" + defines;
    if (backend_ctx->adreno_use_large_buffer) {
        opts += " -qcom-enable-large-buffer";
    }

    cl_kernel kernel = nullptr;
    cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, /*fatal=*/false, name);
    if (prog != nullptr) {
        cl_int err;
        CL_CHECK((kernel = clCreateKernel(prog, name, &err), err));
        CL_CHECK(clReleaseProgram(prog));

        size_t sg_size = 0;
#if CL_TARGET_OPENCL_VERSION >= 210
        if (backend_ctx->get_kernel_sub_group_info && backend_ctx->get_kernel_sub_group_info(kernel, backend_ctx->device, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof(lws), &lws, sizeof(sg_size), &sg_size, nullptr) != CL_SUCCESS) {
            sg_size = 0;
        }
#endif
        if (sg_size != 64 || backend_ctx->get_kernel_workgroup_size(kernel) < lws) {
            CL_CHECK(clReleaseKernel(kernel));
            kernel = nullptr;
        }
    }
    return kernel;
}

static cl_kernel ggml_cl_fa_gmem_get_kernel(ggml_backend_opencl_context * backend_ctx, int dk, int dv, int gqa) {
    const std::tuple<int, int, int> key = {dk, dv, gqa};
    const auto it = backend_ctx->fa.gmem_kernels.find(key);
    if (it != backend_ctx->fa.gmem_kernels.end()) {
        return it->second;
    }
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "flash_attn_gmem.cl.h"
    };
#else
    const std::string kernel_src = read_file("flash_attn_gmem.cl");
#endif
    const std::string defines =
        " -DDK=" + std::to_string(dk) + " -DDV=" + std::to_string(dv) + " -DGQA=" + std::to_string(gqa) +
        " -DROWS=" + std::to_string(FA_GMEM_ROWS) + " -DNSG=" + std::to_string(FA_GMEM_NSG) +
        " -DSLOT=" + std::to_string(ggml_cl_fa_gmem_slot_words(dk, dv));
    return backend_ctx->fa.gmem_kernels[key] = ggml_cl_fa_gmem_build(backend_ctx, kernel_src, "kernel_flash_attn_gmem", defines, FA_GMEM_NSG*64);
}

static cl_kernel ggml_cl_fa_gmem_get_decode_kernel(ggml_backend_opencl_context * backend_ctx, int dk, int dv, int rows) {
    const std::tuple<int, int, int> key = {dk, dv, rows};
    const auto it = backend_ctx->fa.gmem_decode_kernels.find(key);
    if (it != backend_ctx->fa.gmem_decode_kernels.end()) {
        return it->second;
    }
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "flash_attn_gmem_decode.cl.h"
    };
#else
    const std::string kernel_src = read_file("flash_attn_gmem_decode.cl");
#endif
    const std::string defines = " -DDK=" + std::to_string(dk) + " -DDV=" + std::to_string(dv) + " -DR=" + std::to_string(rows);
    return backend_ctx->fa.gmem_decode_kernels[key] = ggml_cl_fa_gmem_build(backend_ctx, kernel_src, "kernel_flash_attn_gmem_decode", defines, 64);
}

static bool ggml_cl_fa_gmem_alloc_scratch(ggml_backend_opencl_context * backend_ctx) {
    auto & gmem = backend_ctx->fa.gmem;
    if (gmem.buffer != nullptr) {
        return true;
    }
    cl_int err = CL_INVALID_OPERATION;
#if GGML_OPENCL_TARGET_VERSION >= 300
    if (backend_ctx->create_buffer_with_properties) {
        cl_mem_properties props[] = { 0x41A2 /* CL_MEM_ONCHIP_GLOBAL_QCOM */, 1, 0x41A3 /* CL_MEM_ONCHIP_GLOBAL_OFFSET_QCOM */, 0, 0 };
        gmem.buffer = backend_ctx->create_buffer_with_properties(backend_ctx->context, props, CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS, backend_ctx->gmem_size, NULL, &err);
    }
#endif
    if (err != CL_SUCCESS) {
        GGML_LOG_WARN("ggml_opencl: failed to allocate on-chip global memory (err=%d)\n", err);
        gmem.buffer = nullptr;
        backend_ctx->gmem_size = 0;
        return false;
    }
    gmem.size = backend_ctx->gmem_size;
    return true;
}

// half4 texels over stream s of the K or V tensor
static bool ggml_cl_fa_gmem_create_image(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t, int64_t s, cl_mem & sub, cl_mem & img) {
    const auto * extra = (const ggml_tensor_extra_cl *) t->extra;
    const size_t size = t->ne[0]*t->nb[0] + (t->ne[1] - 1)*t->nb[1] + (t->ne[2] - 1)*t->nb[2];
    cl_buffer_region region = { (size_t) (extra->offset + t->view_offs + s*t->nb[3]), size };
    const size_t width = region.size/8;
    if (width > backend_ctx->image_max_buffer_size || width > INT_MAX) {
        return false;
    }
    cl_int err;
    sub = clCreateSubBuffer(extra->data_device, CL_MEM_READ_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    if (err != CL_SUCCESS) {
        sub = nullptr;
        return false;
    }
    const cl_image_format format = { CL_RGBA, CL_HALF_FLOAT };
    cl_image_desc desc = {};
    desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = width;
    desc.buffer      = sub;
    img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
    if (err != CL_SUCCESS) {
        img = nullptr;
        return false;
    }
    return true;
}

// The kernels start with the same arguments, for stream s. Returns the index of the next one.
static int ggml_cl_fa_gmem_set_args(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, cl_mem k_img, cl_mem v_img, int64_t s, const ggml_tensor * dst) {
    const ggml_tensor * q     = dst->src[0];
    const ggml_tensor * k     = dst->src[1];
    const ggml_tensor * v     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * sinks = dst->src[4];

    // an unused buffer argument still needs a valid buffer
    const auto * extra_q = (const ggml_tensor_extra_cl *) q->extra;
    const auto * extra_m = (const ggml_tensor_extra_cl *) (mask  ? mask->extra  : q->extra);
    const auto * extra_s = (const ggml_tensor_extra_cl *) (sinks ? sinks->extra : q->extra);
    const auto * extra_d = (const ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong off_q = extra_q->offset + q->view_offs + s*q->nb[3];
    const cl_ulong off_m = mask  ? extra_m->offset + mask->view_offs + (mask->ne[3] > 1 ? s*mask->nb[3] : 0) : 0;
    const cl_ulong off_s = sinks ? extra_s->offset + sinks->view_offs : 0;
    const cl_ulong off_d = extra_d->offset + dst->view_offs + s*dst->nb[3];
    const cl_ulong nb1_m = mask ? mask->nb[1] : 0;

    const int k_nb1 = k->nb[1]/8;
    const int k_nb2 = k->nb[2]/8;
    const int v_nb1 = v->nb[1]/8;
    const int v_nb2 = v->nb[2]/8;

    int i = 0;
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extra_q->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_q));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &q->nb[1]));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &q->nb[2]));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &k_img));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &k_nb1));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &k_nb2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &v_img));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &v_nb1));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &v_nb2));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extra_m->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_m));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &nb1_m));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extra_s->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_s));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &extra_d->data_device));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &off_d));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &dst->nb[1]));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_ulong), &dst->nb[2]));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &backend_ctx->fa.gmem.buffer));
    return i;
}

// Jobs of the prefill kernel: a KV head x a block of FA_GMEM_ROWS rows
static int ggml_cl_fa_gmem_jobs(const ggml_tensor * q, const ggml_tensor * k) {
    return k->ne[2]*CEIL_DIV(q->ne[1]*(q->ne[2]/k->ne[2]), FA_GMEM_ROWS);
}

// Workgroups that share the keys of a job. A dispatch runs one workgroup per shader core at a time, and a split costs about one tile of keys more.
static int ggml_cl_fa_gmem_n_split(const ggml_backend_opencl_context * backend_ctx, int jobs, int n_kv, int slots) {
    const int cu    = MAX(1, (int) backend_ctx->fa.compute_units);
    const int tiles = CEIL_DIV(n_kv, FA_GMEM_KEYS);
    int best = 1;
    int64_t best_cost = INT64_MAX;
    for (int n = 1; n <= MIN(MIN(FA_GMEM_MAX_SPLIT, slots), tiles); ++n) {
        const int per = CEIL_DIV(tiles, n);
        if (CEIL_DIV(tiles, per) != n) {
            continue;
        }
        const int64_t cost = CEIL_DIV((int64_t) jobs*n, cu)*(per + 1);
        if (cost < best_cost) {
            best      = n;
            best_cost = cost;
        }
    }
    return best;
}

static void ggml_cl_fa_gmem_run(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, cl_mem k_img, cl_mem v_img, int64_t s, int slots, int n_split, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];

    const int   n_q       = q->ne[1];
    const int   n_kv      = k->ne[1];
    const int   n_head_kv = k->ne[2];
    const float scale     = ggml_get_op_params_f32(dst, 0);
    const int   has_mask  = dst->src[3] != nullptr;
    const int   has_sinks = dst->src[4] != nullptr;

    int i = ggml_cl_fa_gmem_set_args(backend_ctx, kernel, k_img, v_img, s, dst);
    const int arg_job0 = i++;
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem),   &backend_ctx->fa.gmem_counters));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_q));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_kv));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_head_kv));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_split));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(float),    &scale));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &has_mask));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &has_sinks));

    // Each workgroup of a dispatch has its own slot, and the splits of a job run in the same dispatch.
    // Whole rounds of 16 workgroups keep all shader cores of X2E busy.
    const int groups = n_split*ggml_cl_fa_gmem_jobs(q, k);
    const int step = MAX(1, (slots >= 16 ? slots/16*16 : slots)/n_split)*n_split;
    for (int job0 = 0; job0 < groups; job0 += step) {
        CL_CHECK(clSetKernelArg(kernel, arg_job0, sizeof(int), &job0));
        size_t lws[] = { FA_GMEM_NSG*64 };
        size_t gws[] = { (size_t) MIN(step, groups - job0)*lws[0] };
        backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
    }
}

// How a decode call is split, see flash_attn_gmem_decode.cl
struct ggml_cl_fa_gmem_decode_plan {
    int rows;       // rows per job
    int chunk_keys; // keys per job
    int n_chunk;
    int slots;      // partials and counters per set of rows, the sum over the levels of the merge tree
    int n_set;      // sets of rows over all KV heads
};

static bool ggml_cl_fa_gmem_plan_decode(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, ggml_cl_fa_gmem_decode_plan & plan) {
    const int n_kv      = k->ne[1];
    const int n_head_kv = k->ne[2];
    const int rows_kv   = q->ne[1]*(q->ne[2]/n_head_kv);

    plan.rows  = q->ne[1] == 1 ? 2 : 4;
    plan.n_set = n_head_kv*CEIL_DIV(rows_kv, plan.rows);

    // About one job for each subgroup that the device runs at once. Smaller jobs cost more merges, larger ones leave shader cores idle at the end.
    const int jobs = 8*MAX(1, (int) backend_ctx->fa.compute_units);
    plan.chunk_keys = (int) MIN(512, MAX(64, GGML_PAD(CEIL_DIV((int64_t) n_kv*plan.n_set, jobs), 64)));

    // more keys per job when the partials do not fit, as long as the weights of a job fit in local memory
    for (; plan.chunk_keys*plan.rows*sizeof(float) <= backend_ctx->local_mem_size/2; plan.chunk_keys *= 2) {
        plan.n_chunk = CEIL_DIV(n_kv, plan.chunk_keys);
        plan.slots   = 1;
        for (int width = plan.n_chunk; width > 1; width = CEIL_DIV(width, FA_GMEM_DECODE_KIDS)) {
            plan.slots += width;
        }
        const size_t partials = (size_t) plan.n_set*plan.slots;
        if (partials <= (size_t) FA_GMEM_DECODE_COUNTERS && partials*plan.rows*(v->ne[0] + 2)*sizeof(float) <= backend_ctx->gmem_size) {
            return true;
        }
    }
    return false;
}

static void ggml_cl_fa_gmem_run_decode(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, cl_mem k_img, cl_mem v_img, int64_t s, const ggml_cl_fa_gmem_decode_plan & plan, ggml_tensor * dst) {
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];

    const int   n_q       = q->ne[1];
    const int   n_kv      = k->ne[1];
    const int   n_head_kv = k->ne[2];
    const int   gqa       = q->ne[2]/n_head_kv;
    const float scale     = ggml_get_op_params_f32(dst, 0);
    const int   has_mask  = dst->src[3] != nullptr;
    const int   has_sinks = dst->src[4] != nullptr;

    int i = ggml_cl_fa_gmem_set_args(backend_ctx, kernel, k_img, v_img, s, dst);
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(cl_mem), &backend_ctx->fa.gmem_counters));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &n_q));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &n_kv));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &n_head_kv));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &gqa));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &plan.chunk_keys));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &plan.n_chunk));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &plan.slots));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(float),  &scale));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &has_mask));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),    &has_sinks));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(float)*plan.rows*plan.chunk_keys, nullptr));

    size_t lws[] = { 64 };
    size_t gws[] = { (size_t) plan.n_set*plan.n_chunk*lws[0] };
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
}

// The counters that find the last job of a merge start at 0, and each call leaves them at 0.
static bool ggml_cl_fa_gmem_alloc_counters(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->fa.gmem_counters == nullptr) {
        std::vector<cl_uint> zeros(FA_GMEM_DECODE_COUNTERS, 0);
        cl_int err;
        backend_ctx->fa.gmem_counters = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, zeros.size()*sizeof(cl_uint), zeros.data(), &err);
        if (err != CL_SUCCESS) {
            backend_ctx->fa.gmem_counters = nullptr;
            return false;
        }
    }
    return true;
}

static bool ggml_cl_fa_gmem_is_pow2_dim(int64_t d) {
    return d == 64 || d == 128 || d == 256 || d == 512;
}

bool ggml_cl_flash_attn_gmem(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    if (!ggml_cl_fa_gmem_supports(backend_ctx, dst)) {
        return false;
    }

    const ggml_tensor * v    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const int64_t dk  = q->ne[0];
    const int64_t dv  = v->ne[0];
    const int64_t gqa = q->ne[2]/k->ne[2];
    const int64_t rows_kv = q->ne[1]*gqa;

    // Build all kernels before the size checks, so that the small warmup batch builds them.
    cl_kernel prefill = dk <= 512 && dk % 4 == 0 && dv % 8 == 0 ? ggml_cl_fa_gmem_get_kernel(backend_ctx, dk, dv, gqa) : nullptr;
    cl_kernel decode  = nullptr;
    if (ggml_cl_fa_gmem_is_pow2_dim(dk) && ggml_cl_fa_gmem_is_pow2_dim(dv)) {
        cl_kernel rows2 = ggml_cl_fa_gmem_get_decode_kernel(backend_ctx, dk, dv, 2);
        cl_kernel rows4 = ggml_cl_fa_gmem_get_decode_kernel(backend_ctx, dk, dv, 4);
        decode = q->ne[1] == 1 ? rows2 : rows4;
    }
    if (k->ne[1] > FA_GMEM_MAX_KV || !ggml_cl_fa_gmem_layout_ok(q, k, v, mask)) {
        return false;
    }

    // With few KV heads the prefill kernel has few jobs, and the splits of a job get short. The decode kernel then takes twice as many rows.
    const bool    few_heads   = k->ne[2] < 8;
    const int64_t decode_rows = few_heads ? 2*FA_GMEM_DECODE_MAX_ROWS : FA_GMEM_DECODE_MAX_ROWS;

    ggml_cl_fa_gmem_decode_plan plan = {};
    int slots   = 0;
    int n_split = 1;
    const bool use_decode = decode != nullptr && rows_kv <= decode_rows && ggml_cl_fa_gmem_plan_decode(backend_ctx, q, k, v, plan);
    if (!use_decode) {
        if (prefill == nullptr || (few_heads && q->ne[1]*q->ne[2] < FA_GMEM_MIN_ROWS) || rows_kv <= decode_rows || k->ne[1] % 32 != 0) {
            return false;
        }
        // the decomposed path is faster here
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X && dk > 256 && k->ne[1] > 1024) {
            return false;
        }
        slots = backend_ctx->gmem_size/(ggml_cl_fa_gmem_slot_words(dk, dv)*sizeof(cl_uint));
        if (slots == 0) {
            return false;
        }
        n_split = ggml_cl_fa_gmem_n_split(backend_ctx, ggml_cl_fa_gmem_jobs(q, k), k->ne[1], slots);
    }
    if (!ggml_cl_fa_gmem_alloc_scratch(backend_ctx) || ((use_decode || n_split > 1) && !ggml_cl_fa_gmem_alloc_counters(backend_ctx))) {
        return false;
    }

    // K image, K buffer, V image, V buffer of each stream. All are made before the first dispatch, so that a failure leaves dst to the other paths.
    std::vector<cl_mem> mems(4*q->ne[3], nullptr);
    bool ok = true;
    for (int64_t s = 0; ok && s < q->ne[3]; ++s) {
        ok = ggml_cl_fa_gmem_create_image(backend_ctx, k, s, mems[4*s + 1], mems[4*s + 0]) &&
             ggml_cl_fa_gmem_create_image(backend_ctx, v, s, mems[4*s + 3], mems[4*s + 2]);
    }
    // one stream after the other, as each dispatch uses all of the scratch and the counters
    for (int64_t s = 0; ok && s < q->ne[3]; ++s) {
        if (use_decode) {
            ggml_cl_fa_gmem_run_decode(backend_ctx, decode, mems[4*s + 0], mems[4*s + 2], s, plan, dst);
        } else {
            ggml_cl_fa_gmem_run(backend_ctx, prefill, mems[4*s + 0], mems[4*s + 2], s, slots, n_split, dst);
        }
    }
    for (cl_mem mem : mems) {
        if (mem != nullptr) {
            CL_CHECK(clReleaseMemObject(mem));
        }
    }
    return ok;
}

#endif // GGML_OPENCL_USE_ADRENO_KERNELS
