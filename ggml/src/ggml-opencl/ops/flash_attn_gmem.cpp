#include "../cl-common.h"
#include "../ops.h"

#include <climits>

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS

// Flash attention prefill in one kernel, with all intermediate state in on-chip global memory (cl_qcom_onchip_global_memory).
// This path takes the large F16 KV batches. ggml_cl_flash_attn runs the other paths for all that it declines.

// Rows (query x head in the KV group) and subgroups per workgroup, see flash_attn_gmem.cl
static constexpr int FA_GMEM_ROWS = 256;
static constexpr int FA_GMEM_NSG  = 8;

// A workgroup shares the work on K and V between its rows. With fewer rows than this the other paths are faster.
static constexpr int64_t FA_GMEM_MIN_ROWS = 8*FA_GMEM_ROWS;

// limit of STEP_VARS in the kernel
static constexpr int64_t FA_GMEM_MAX_KV = 1 << 20;

// Scratch of one workgroup in 4 byte words. The kernel checks it against its slot layout at build time.
static size_t ggml_cl_fa_gmem_slot_words(int dk, int dv) {
    const size_t kb = CEIL_DIV(dk, 32);
    const size_t vb = dv/8;
    return kb*(64*35 + FA_GMEM_ROWS*9) + vb*(8*72 + FA_GMEM_ROWS*8) + FA_GMEM_ROWS*(64 + 16 + 3 + 128) + FA_GMEM_NSG*64 + 64;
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
    if (q->ne[0] > 512 || q->ne[0] % 4 != 0 || v->ne[0] % 8 != 0) {
        return false;
    }
    if (q->ne[3] != 1 || k->ne[2] == 0 || q->ne[2] % k->ne[2] != 0) {
        return false;
    }
    if (mask != nullptr && (mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || mask->ne[3] != 1)) {
        return false;
    }
    const float max_bias = ggml_get_op_params_f32(dst, 1);
    const float softcap  = ggml_get_op_params_f32(dst, 2);
    return max_bias == 0.0f && softcap == 0.0f;
}

// The kernel reads Q as float4, and K and V as half4 texels.
static bool ggml_cl_fa_gmem_layout_ok(const ggml_tensor * q, const ggml_tensor * k, const ggml_tensor * v, const ggml_tensor * mask) {
    const auto * extra_q = (const ggml_tensor_extra_cl *) q->extra;
    if (q->nb[0] != sizeof(float) || (extra_q->offset + q->view_offs) % 16 != 0 || q->nb[1] % 16 != 0 || q->nb[2] % 16 != 0) {
        return false;
    }
    for (const ggml_tensor * t : { k, v }) {
        if (t->nb[0] != sizeof(ggml_fp16_t) || t->nb[1] % 8 != 0 || t->nb[2] % 8 != 0) {
            return false;
        }
    }
    return mask == nullptr || mask->nb[0] == sizeof(ggml_fp16_t);
}

// nullptr when the kernel does not build or does not fit the device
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
    // no -cl-finite-math-only, the mask has infinities
    std::string opts = "-cl-std=CL3.0 -cl-mad-enable -cl-unsafe-math-optimizations"
        " -DDK=" + std::to_string(dk) + " -DDV=" + std::to_string(dv) + " -DGQA=" + std::to_string(gqa) +
        " -DROWS=" + std::to_string(FA_GMEM_ROWS) + " -DNSG=" + std::to_string(FA_GMEM_NSG) +
        " -DSLOT=" + std::to_string(ggml_cl_fa_gmem_slot_words(dk, dv));
    if (backend_ctx->adreno_use_large_buffer) {
        opts += " -qcom-enable-large-buffer";
    }

    cl_kernel kernel = nullptr;
    cl_program prog = build_program_from_source_ex(backend_ctx->context, backend_ctx->device, kernel_src.c_str(), opts, /*fatal=*/false, "flash_attn_gmem");
    if (prog != nullptr) {
        cl_int err;
        CL_CHECK((kernel = clCreateKernel(prog, "kernel_flash_attn_gmem", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        size_t sg_size = 0;
#if CL_TARGET_OPENCL_VERSION >= 210
        const size_t lws = FA_GMEM_NSG*64;
        if (clGetKernelSubGroupInfo(kernel, backend_ctx->device, CL_KERNEL_MAX_SUB_GROUP_SIZE_FOR_NDRANGE, sizeof(lws), &lws, sizeof(sg_size), &sg_size, nullptr) != CL_SUCCESS) {
            sg_size = 0;
        }
#endif
        if (sg_size != 64 || backend_ctx->get_kernel_workgroup_size(kernel) < FA_GMEM_NSG*64) {
            CL_CHECK(clReleaseKernel(kernel));
            kernel = nullptr;
        }
    }
    backend_ctx->fa.gmem_kernels[key] = kernel;
    return kernel;
}

static bool ggml_cl_fa_gmem_alloc_scratch(ggml_backend_opencl_context * backend_ctx) {
    auto & gmem = backend_ctx->fa.gmem;
    if (gmem.buffer != nullptr) {
        return true;
    }
    cl_int err = CL_INVALID_OPERATION;
#if GGML_OPENCL_TARGET_VERSION >= 300
    cl_mem_properties props[] = { 0x41A2 /* CL_MEM_ONCHIP_GLOBAL_QCOM */, 1, 0x41A3 /* CL_MEM_ONCHIP_GLOBAL_OFFSET_QCOM */, 0, 0 };
    gmem.buffer = clCreateBufferWithProperties(backend_ctx->context, props, CL_MEM_READ_WRITE | CL_MEM_HOST_NO_ACCESS, backend_ctx->gmem_size, NULL, &err);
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

// half4 texels over the whole K or V tensor
static bool ggml_cl_fa_gmem_create_image(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * t, cl_mem & sub, cl_mem & img) {
    const auto * extra = (const ggml_tensor_extra_cl *) t->extra;
    cl_buffer_region region = { (size_t) (extra->offset + t->view_offs), ggml_nbytes(t) };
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

static void ggml_cl_fa_gmem_run(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, cl_mem k_img, cl_mem v_img, int slots, ggml_tensor * dst) {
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

    const cl_ulong off_q = extra_q->offset + q->view_offs;
    const cl_ulong off_m = mask  ? extra_m->offset + mask->view_offs  : 0;
    const cl_ulong off_s = sinks ? extra_s->offset + sinks->view_offs : 0;
    const cl_ulong off_d = extra_d->offset + dst->view_offs;
    const cl_ulong nb1_m = mask ? mask->nb[1] : 0;

    const int k_nb1 = k->nb[1]/8;
    const int k_nb2 = k->nb[2]/8;
    const int v_nb1 = v->nb[1]/8;
    const int v_nb2 = v->nb[2]/8;

    const int   n_q       = q->ne[1];
    const int   n_kv      = k->ne[1];
    const int   n_head    = q->ne[2];
    const int   n_head_kv = k->ne[2];
    const float scale     = ggml_get_op_params_f32(dst, 0);
    const int   has_mask  = mask  != nullptr;
    const int   has_sinks = sinks != nullptr;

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
    const int arg_job0 = i++;
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_q));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_kv));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &n_head_kv));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(float),    &scale));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &has_mask));
    CL_CHECK(clSetKernelArg(kernel, i++, sizeof(int),      &has_sinks));

    // Each workgroup of a dispatch has its own slot. Whole rounds of 16 workgroups keep all shader cores of X2E busy.
    const int jobs = n_head_kv*CEIL_DIV(n_q*(n_head/n_head_kv), FA_GMEM_ROWS);
    const int step = slots >= 16 ? slots/16*16 : slots;
    for (int job0 = 0; job0 < jobs; job0 += step) {
        CL_CHECK(clSetKernelArg(kernel, arg_job0, sizeof(int), &job0));
        size_t lws[] = { FA_GMEM_NSG*64 };
        size_t gws[] = { (size_t) MIN(step, jobs - job0)*lws[0] };
        backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
    }
}

bool ggml_cl_flash_attn_gmem(ggml_backend_t backend, const ggml_tensor * q, const ggml_tensor * k, ggml_tensor * dst) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    if (!ggml_cl_fa_gmem_supports(backend_ctx, dst)) {
        return false;
    }

    const ggml_tensor * v = dst->src[2];

    // Build before the size checks, so that the small warmup batch builds the kernel too.
    cl_kernel kernel = ggml_cl_fa_gmem_get_kernel(backend_ctx, q->ne[0], v->ne[0], q->ne[2]/k->ne[2]);
    if (kernel == nullptr) {
        return false;
    }
    if (q->ne[1]*q->ne[2] < FA_GMEM_MIN_ROWS || k->ne[1] % 32 != 0 || k->ne[1] > FA_GMEM_MAX_KV || !ggml_cl_fa_gmem_layout_ok(q, k, v, dst->src[3])) {
        return false;
    }
    // the decomposed path is faster here
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X && q->ne[0] > 256 && k->ne[1] > 1024) {
        return false;
    }
    const int slots = backend_ctx->gmem_size/(ggml_cl_fa_gmem_slot_words(q->ne[0], v->ne[0])*sizeof(cl_uint));
    if (slots == 0 || !ggml_cl_fa_gmem_alloc_scratch(backend_ctx)) {
        return false;
    }

    cl_mem k_sub = nullptr, k_img = nullptr;
    cl_mem v_sub = nullptr, v_img = nullptr;
    const bool ok = ggml_cl_fa_gmem_create_image(backend_ctx, k, k_sub, k_img) &&
                    ggml_cl_fa_gmem_create_image(backend_ctx, v, v_sub, v_img);
    if (ok) {
        ggml_cl_fa_gmem_run(backend_ctx, kernel, k_img, v_img, slots, dst);
    }
    for (cl_mem mem : { k_img, k_sub, v_img, v_sub }) {
        if (mem != nullptr) {
            CL_CHECK(clReleaseMemObject(mem));
        }
    }
    return ok;
}

#endif // GGML_OPENCL_USE_ADRENO_KERNELS
