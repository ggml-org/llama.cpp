#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_col2im_1d(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "col2im_1d.cl.h"
    };
#else
    const std::string kernel_src = read_file("col2im_1d.cl");
#endif
    cl_int err;
    cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), backend_ctx->kernel_compile_opts);
    CL_CHECK((backend_ctx->col2im_1d.kernel_f32 = clCreateKernel(prog, "kernel_col2im_1d_f32", &err), err));
    CL_CHECK((backend_ctx->col2im_1d.kernel_f16 = clCreateKernel(prog, "kernel_col2im_1d_f16", &err), err));
    CL_CHECK(clReleaseProgram(prog));
    GGML_LOG_CONT(".");
}

void ggml_cl_col2im_1d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_UNUSED(src1);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const auto * extra0 = (const ggml_tensor_extra_cl *) src0->extra;
    const auto * extrad = (const ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const cl_long t_in   = src0->ne[1];
    const cl_long t_out  = dst->ne[0];
    const cl_long k_oc   = src0->ne[0];
    const cl_long k      = k_oc / dst->op_params[1];
    const cl_int  stride = dst->op_params[0];
    const cl_int  pad    = dst->op_params[2];

    cl_kernel kernel = src0->type == GGML_TYPE_F16 ? backend_ctx->col2im_1d.kernel_f16 : backend_ctx->col2im_1d.kernel_f32;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_long),  &t_in));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_long),  &t_out));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_long),  &k_oc));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_long),  &k));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &stride));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &pad));

    size_t global_work_size[] = { (size_t) t_out, (size_t) dst->ne[1] };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, nullptr, dst);
}
