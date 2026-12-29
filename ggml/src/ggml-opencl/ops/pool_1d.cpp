#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_pool_1d(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "pool_1d.cl.h"
    };
#else
    const std::string kernel_src = read_file("pool_1d.cl");
#endif
    // Candidate-block scores can contain -infinity.
    const std::string compile_opts = ggml_opencl_make_compile_opts(backend_ctx, /*fast_math=*/false);
    cl_int err;
    cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
    CL_CHECK((backend_ctx->kernel_pool_1d_f32 = clCreateKernel(prog, "kernel_pool_1d_f32", &err), err));
    CL_CHECK((backend_ctx->kernel_pool_1d_max_f32 = clCreateKernel(prog, "kernel_pool_1d_max_f32", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_pool_1d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const auto * extra0 = (const ggml_tensor_extra_cl *) src0->extra;
    const auto * extrad = (const ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const cl_long src_w = src0->ne[0];
    const cl_int k0 = ggml_get_op_params_i32(dst, 1);
    const cl_int s0 = ggml_get_op_params_i32(dst, 2);
    const cl_int p0 = ggml_get_op_params_i32(dst, 3);
    const cl_int is_avg = ggml_get_op_params_i32(dst, 0) == GGML_OP_POOL_AVG;

    constexpr size_t nth = 64;
    const bool parallel_max = !is_avg && k0 >= 256 && src_w >= 256 &&
            backend_ctx->get_kernel_workgroup_size(backend_ctx->kernel_pool_1d_max_f32) >= nth;
    cl_kernel kernel = parallel_max ? backend_ctx->kernel_pool_1d_max_f32 : backend_ctx->kernel_pool_1d_f32;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_long),  &src_w));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &k0));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &s0));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &p0));
    if (parallel_max) {
        size_t global_work_size[] = { nth * (size_t) dst->ne[0], (size_t) ggml_nrows(dst) };
        size_t local_work_size[] = { nth, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
    } else {
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int), &is_avg));
        size_t global_work_size[] = { (size_t) dst->ne[0], (size_t) ggml_nrows(dst) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, nullptr, dst);
    }
}
