#include "../cl-common.h"
#include "../ops.h"

static size_t pool_2d_subgroup_size(const ggml_backend_opencl_context * backend_ctx) {
    return backend_ctx->gpu_family == GPU_FAMILY::ADRENO ? 64 : 32;
}

void ggml_cl_load_kernels_pool_2d(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "pool_2d.cl.h"
    };
#else
    const std::string kernel_src = read_file("pool_2d.cl");
#endif
    // MiniMax-M3 masks unused indexer positions with -infinity.
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx, /*fast_math=*/false);
    cl_int err;
    cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
    CL_CHECK((backend_ctx->kernel_pool_2d_f32 = clCreateKernel(prog, "kernel_pool_2d_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));

    const size_t subgroup_size = pool_2d_subgroup_size(backend_ctx);
    // The generic kernel is faster on Adreno A6x (e.g. Adreno 619).
    if (backend_ctx->adreno_gen != ADRENO_GPU_GEN::A6X && backend_ctx->max_workgroup_size >= subgroup_size) {
        prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
                compile_opts + " -DPOOL_2D_SUBGROUP_SIZE=" + std::to_string(subgroup_size),
                /*fatal=*/false, "pool_2d_max_128");
        if (prog) {
            cl_kernel kernel = clCreateKernel(prog, "kernel_pool_2d_max_128_f32", &err);
            if (err == CL_SUCCESS && kernel) {
                size_t kernel_workgroup_size = 0;
                const cl_int wg_err = clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,
                        sizeof(kernel_workgroup_size), &kernel_workgroup_size, nullptr);
                if (wg_err == CL_SUCCESS && kernel_workgroup_size >= subgroup_size) {
                    backend_ctx->kernel_pool_2d_max_128_f32 = kernel;
                } else {
                    CL_CHECK(clReleaseKernel(kernel));
                }
            }
            CL_CHECK(clReleaseProgram(prog));
        }
    }
    GGML_LOG_CONT(".");
}

void ggml_cl_pool_2d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const auto * extra0 = (const ggml_tensor_extra_cl *) src0->extra;
    const auto * extrad = (const ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const cl_long src_w = src0->ne[0];
    const cl_long src_h = src0->ne[1];
    const cl_ulong dst_w = dst->ne[0];
    const cl_int k0 = ggml_get_op_params_i32(dst, 1);
    const cl_int k1 = ggml_get_op_params_i32(dst, 2);
    const cl_int s0 = ggml_get_op_params_i32(dst, 3);
    const cl_int s1 = ggml_get_op_params_i32(dst, 4);
    const cl_int p0 = ggml_get_op_params_i32(dst, 5);
    const cl_int p1 = ggml_get_op_params_i32(dst, 6);
    const cl_int is_avg = ggml_get_op_params_i32(dst, 0) == GGML_OP_POOL_AVG;

    const bool use_subgroup = backend_ctx->kernel_pool_2d_max_128_f32 && !is_avg &&
        k0 == 128 && k1 == 1 && s0 == 128 && s1 == 1 && p0 == 0 && p1 == 0 &&
        dst_w == (cl_ulong) (src_w / 128) && dst->ne[1] == src_h;
    cl_kernel kernel = use_subgroup ? backend_ctx->kernel_pool_2d_max_128_f32 : backend_ctx->kernel_pool_2d_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_long),  &src_w));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_long),  &src_h));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &dst_w));

    if (use_subgroup) {
        const size_t local_x = pool_2d_subgroup_size(backend_ctx);
        size_t local_work_size[]  = { local_x, 1, 1 };
        size_t global_work_size[] = { (size_t) dst_w * local_x, (size_t) dst->ne[1], (size_t) (dst->ne[2] * dst->ne[3]) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        return;
    }

    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_int),   &k0));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_int),   &k1));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_int),   &s0));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &s1));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_int),   &p0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_int),   &p1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_int),   &is_avg));

    const size_t local_x = std::min<size_t>(64, dst_w);
    size_t local_y = std::max<size_t>(1, 64 / local_x);
    while (dst->ne[1] % local_y != 0) {
        local_y--;
    }
    size_t local_work_size[]  = { local_x, local_y, 1 };
    size_t global_work_size[] = { ((size_t) dst_w + local_x - 1) / local_x * local_x, (size_t) dst->ne[1], (size_t) (dst->ne[2] * dst->ne[3]) };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
