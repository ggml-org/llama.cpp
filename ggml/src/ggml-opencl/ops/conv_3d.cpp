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

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const cl_uint Cout = (cl_uint) dst->op_params[11];
    const cl_uint Cin  = (cl_uint) dst->op_params[9];
    const cl_uint N    = (cl_uint) dst->op_params[10];
    const cl_uint KW   = (cl_uint) ne00;
    const cl_uint KH   = (cl_uint) ne01;
    const cl_uint KD   = (cl_uint) ne02;
    const cl_uint W    = (cl_uint) ne10;
    const cl_uint H    = (cl_uint) ne11;
    const cl_uint ID   = (cl_uint) ne12;
    const cl_uint OW   = (cl_uint) ne0;
    const cl_uint OH   = (cl_uint) ne1;
    const cl_uint OD   = (cl_uint) ne2;

    const cl_int s0 = dst->op_params[0];
    const cl_int s1 = dst->op_params[1];
    const cl_int s2 = dst->op_params[2];
    const cl_int p0 = dst->op_params[3];
    const cl_int p1 = dst->op_params[4];
    const cl_int p2 = dst->op_params[5];
    const cl_int d0 = dst->op_params[6];
    const cl_int d1 = dst->op_params[7];
    const cl_int d2 = dst->op_params[8];

    const cl_ulong cl_nb00 = nb00/ggml_type_size(src0->type);
    const cl_ulong cl_nb01 = nb01/ggml_type_size(src0->type);
    const cl_ulong cl_nb02 = nb02/ggml_type_size(src0->type);
    const cl_ulong cl_nb03 = nb03/ggml_type_size(src0->type);
    const cl_ulong cl_nb10 = nb10/ggml_type_size(src1->type);
    const cl_ulong cl_nb11 = nb11/ggml_type_size(src1->type);
    const cl_ulong cl_nb12 = nb12/ggml_type_size(src1->type);
    const cl_ulong cl_nb13 = nb13/ggml_type_size(src1->type);
    const cl_ulong cl_nb0  = nb0/ggml_type_size(dst->type);
    const cl_ulong cl_nb1  = nb1/ggml_type_size(dst->type);
    const cl_ulong cl_nb2  = nb2/ggml_type_size(dst->type);
    const cl_ulong cl_nb3  = nb3/ggml_type_size(dst->type);

    const cl_uint bs_k   = 64;
    const cl_uint bs_npq = 64;
    const cl_uint bs_crs = 16;
    const cl_uint wg_k   = 16;
    const cl_uint wg_npq = 8;

    const size_t shared = bs_k*bs_crs*(src0->type == GGML_TYPE_F16 ?
        sizeof(cl_half) :
        sizeof(cl_float)) + bs_crs*(bs_npq/4)*sizeof(cl_float4);
    cl_kernel kernel = src0->type == GGML_TYPE_F16 ?
        backend_ctx->conv_3d.kernel_conv_3d_f16_f32 :
        backend_ctx->conv_3d.kernel_conv_3d_f32;

    cl_uint arg = 0;
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, arg++, shared,           nullptr));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &Cout));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &Cin));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &N));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &KW));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &KH));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &KD));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &W));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &H));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &ID));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &OW));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &OH));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_uint),  &OD));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &s0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &s1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &s2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &p0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &p1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &p2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &d0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &d1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_int),   &d2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb00));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb01));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb02));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb03));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb10));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb11));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb12));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb13));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb0));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb1));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb2));
    CL_CHECK(clSetKernelArg(kernel, arg++, sizeof(cl_ulong), &cl_nb3));

    const size_t npq = (size_t) N * OW * OH * OD;
    size_t global[] = {
        CEIL_DIV((size_t) Cout, bs_k) * wg_k,
        CEIL_DIV(npq, bs_npq) * wg_npq,
        1,
    };
    size_t local[] = { wg_k, wg_npq, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global, local, dst);
}
