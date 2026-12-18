#include "../cl-common.h"

void ggml_cl_load_kernels_conv_3d(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src_f32 {
        #include "conv3d.cl.h"
    };
    const std::string kernel_src_f16_f32 {
        #include "conv3d_f16_f32.cl.h"
    };
#else
    const std::string kernel_src_f32 = read_file("conv3d.cl");
    const std::string kernel_src_f16_f32 = read_file("conv3d_f16_f32.cl");
#endif
    cl_program prog_f32 = build_program_from_source(backend_ctx, kernel_src_f32.c_str(), compile_opts);
    cl_program prog_f16_f32 = build_program_from_source(backend_ctx, kernel_src_f16_f32.c_str(), compile_opts);

    CL_CHECK((backend_ctx->conv_3d.kernel_conv_3d_f32 = clCreateKernel(prog_f32, "kernel_conv_3d", &err), err));
    CL_CHECK((backend_ctx->conv_3d.kernel_conv_3d_f16_f32 = clCreateKernel(prog_f16_f32, "kernel_conv_3d", &err), err));
    CL_CHECK(clReleaseProgram(prog_f32));
    CL_CHECK(clReleaseProgram(prog_f16_f32));
    GGML_LOG_CONT(".");
}

void ggml_cl_conv_3d(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    auto * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    auto * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    auto * extrad = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offsets[] = {
        extra0->offset + src0->view_offs,
        extra1->offset + src1->view_offs,
        extrad->offset + dst->view_offs,
    };
    const cl_mem buffers[] = {
        extra0->data_device,
        extra1->data_device,
        extrad->data_device,
    };
    const cl_uint shape[] = {
        (cl_uint) ne00, (cl_uint) ne01, (cl_uint) ne02,
        (cl_uint) ne10, (cl_uint) ne11, (cl_uint) ne12,
        (cl_uint) ne0,  (cl_uint) ne1,  (cl_uint) ne2,
    };
    const cl_int params[] = {
        dst->op_params[0], dst->op_params[1], dst->op_params[2],
        dst->op_params[3], dst->op_params[4], dst->op_params[5],
        dst->op_params[6], dst->op_params[7], dst->op_params[8],
    };
    const cl_uint dims[] = {
        (cl_uint) dst->op_params[11],
        (cl_uint) dst->op_params[9],
        (cl_uint) dst->op_params[10],
    };
    const cl_ulong strides[] = {
        (cl_ulong) (nb00/ggml_type_size(src0->type)),
        (cl_ulong) (nb01/ggml_type_size(src0->type)),
        (cl_ulong) (nb02/ggml_type_size(src0->type)),
        (cl_ulong) (nb03/ggml_type_size(src0->type)),
        (cl_ulong) (nb10/ggml_type_size(src1->type)),
        (cl_ulong) (nb11/ggml_type_size(src1->type)),
        (cl_ulong) (nb12/ggml_type_size(src1->type)),
        (cl_ulong) (nb13/ggml_type_size(src1->type)),
        (cl_ulong) (nb0/ggml_type_size(dst->type)),
        (cl_ulong) (nb1/ggml_type_size(dst->type)),
        (cl_ulong) (nb2/ggml_type_size(dst->type)),
        (cl_ulong) (nb3/ggml_type_size(dst->type)),
    };

    const cl_uint bs_k = 64, bs_npq = 64, bs_crs = 16, wg_k = 16, wg_npq = 8;
    const size_t shared = bs_k*bs_crs*(src0->type == GGML_TYPE_F16 ? sizeof(cl_half) : sizeof(cl_float)) + bs_crs*(bs_npq/4)*sizeof(cl_float4);
    cl_kernel kernel = src0->type == GGML_TYPE_F16 ? backend_ctx->conv_3d.kernel_conv_3d_f16_f32 : backend_ctx->conv_3d.kernel_conv_3d_f32;

    cl_uint arg = 0;
    for (int i = 0; i < 3; ++i) {
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem), &buffers[i]));
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offsets[i]));
    }
    CL_CHECK(clSetKernelArg(kernel, arg++, shared, nullptr));
    for (const auto & value : dims) {
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(value), &value));
    }
    for (const auto & value : shape) {
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(value), &value));
    }
    for (const auto & value : params) {
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(value), &value));
    }
    for (const auto & value : strides) {
        CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(value), &value));
    }

    size_t global[] = {
        ((size_t) dims[0] + bs_k - 1)/bs_k*wg_k,
        ((size_t) dims[2]*shape[6]*shape[7]*shape[8] + bs_npq - 1)/bs_npq*wg_npq,
        1,
    };
    size_t local[] = { wg_k, wg_npq, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global, local, dst);
}
