#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_scale(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // scale
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "scale.cl.h"
        };
#else
        const std::string kernel_src = read_file("scale.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->scale.kernel_scale_f32    = clCreateKernel(prog, "kernel_scale_f32", &err), err));
        CL_CHECK((backend_ctx->scale.kernel_scale_f32_4  = clCreateKernel(prog, "kernel_scale_f32_4", &err), err));
        CL_CHECK((backend_ctx->scale.kernel_scale_f32_nc = clCreateKernel(prog, "kernel_scale_f32_nc", &err), err));
        CL_CHECK((backend_ctx->scale.kernel_scale_f16    = clCreateKernel(prog, "kernel_scale_f16", &err), err));
        CL_CHECK((backend_ctx->scale.kernel_scale_f16_4  = clCreateKernel(prog, "kernel_scale_f16_4", &err), err));
        CL_CHECK((backend_ctx->scale.kernel_scale_f16_nc = clCreateKernel(prog, "kernel_scale_f16_nc", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

void ggml_cl_scale(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0 && src0->extra);
    GGML_ASSERT(dst && dst->extra);
    GGML_UNUSED(src1);

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const auto * extra0 = (const ggml_tensor_extra_cl *) src0->extra;
    const auto * extrad = (const ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;
    const float scale = ggml_get_op_params_f32(dst, 0);
    const float bias  = ggml_get_op_params_f32(dst, 1);
    const bool is_f16 = src0->type == GGML_TYPE_F16;

    cl_kernel kernel;

    if (ggml_is_contiguous(src0) && ggml_is_contiguous(dst)) {
        size_t n = ggml_nelements(dst);
        const size_t alignment = 4 * ggml_element_size(src0);
        if (n % 4 == 0 && offset0 % alignment == 0 && offsetd % alignment == 0) {
            kernel = is_f16 ? backend_ctx->scale.kernel_scale_f16_4 : backend_ctx->scale.kernel_scale_f32_4;
            n /= 4;
        } else {
            kernel = is_f16 ? backend_ctx->scale.kernel_scale_f16 : backend_ctx->scale.kernel_scale_f32;
        }

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(float),    &scale));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(float),    &bias));

        size_t global_work_size[] = {n, 1, 1};
        size_t local_work_size[]  = {64, 1, 1};
        size_t * local_work_size_ptr = local_work_size;
        if (n % local_work_size[0] != 0 && !backend_ctx->non_uniform_workgroups) {
            local_work_size_ptr = nullptr;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size_ptr, dst);
    } else {
        kernel = is_f16 ? backend_ctx->scale.kernel_scale_f16_nc : backend_ctx->scale.kernel_scale_f32_nc;
        const cl_ulong ne00 = src0->ne[0];
        GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
        GGML_TENSOR_LOCALS(cl_ulong, nb,  dst,  nb);

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(float),    &scale));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(float),    &bias));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &ne00));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb00));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb0));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb1));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb2));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb3));

        const size_t nth = 64;
        size_t global_work_size[] = {(size_t)src0->ne[1] * nth, (size_t)src0->ne[2], (size_t)src0->ne[3]};
        size_t local_work_size[]  = {nth, 1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    }
}
