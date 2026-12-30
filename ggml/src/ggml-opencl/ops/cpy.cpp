#include "../cl-common.h"
#include "../ops.h"

void ggml_cl_load_kernels_cpy(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    // cpy
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "cpy.cl.h"
        };
#else
        const std::string kernel_src = read_file("cpy.cl");
#endif
        const bool no_cpy_pack = backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X;

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
            no_cpy_pack ? compile_opts + " -DGGML_CL_NO_CPY_PACK" : compile_opts);

        CL_CHECK((backend_ctx->cpy.kernel_cpy_f16_f16 = clCreateKernel(prog, "kernel_cpy_f16_f16", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f16_f32 = clCreateKernel(prog, "kernel_cpy_f16_f32", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_f16 = clCreateKernel(prog, "kernel_cpy_f32_f16", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_f32 = clCreateKernel(prog, "kernel_cpy_f32_f32", &err), err));
        if (!no_cpy_pack) {
            CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_f32_pack = clCreateKernel(prog, "kernel_cpy_f32_f32_pack", &err), err));
        }
        {   // optional: without it ggml_cl_cpy keeps the row-mapped kernel
            cl_int err_flat = CL_SUCCESS;
            cl_kernel k = clCreateKernel(prog, "kernel_cpy_f32_f32_flat", &err_flat);
            if (err_flat == CL_SUCCESS) {
                backend_ctx->cpy.kernel_cpy_f32_f32_flat = k;
            }
        }
        CL_CHECK((backend_ctx->cpy.kernel_cpy_i32_i32 = clCreateKernel(prog, "kernel_cpy_i32_i32", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_i32_f32 = clCreateKernel(prog, "kernel_cpy_i32_f32", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_i32 = clCreateKernel(prog, "kernel_cpy_f32_i32", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_q8_0 = clCreateKernel(prog, "kernel_cpy_f32_q8_0", &err), err));
        CL_CHECK((backend_ctx->cpy.kernel_cpy_f32_q4_0 = clCreateKernel(prog, "kernel_cpy_f32_q4_0", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

}

void ggml_cl_cpy(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);

    // GGML_OP_CPY happens between src0 and src1.
    // GGML_OP_DUP and GGML_OP_CONT happen between src0 and dst.
    UNUSED(dst);

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);

    const enum ggml_type src0t = src0->type;
    const enum ggml_type src1t = src1->type;

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;

    // A contiguous f32 -> f32 copy is a linear move. The kernel below maps one workgroup to
    // each row, so a tensor with few long rows runs on a single compute unit; dispatch those
    // over the whole device instead. GGML_OPENCL_CPY_FLAT=0 restores the row-mapped path.
    static const bool cpy_flat_on = []{
        const char * e = getenv("GGML_OPENCL_CPY_FLAT");
        return !(e && e[0] == '0');
    }();
    if (cpy_flat_on && backend_ctx->cpy.kernel_cpy_f32_f32_flat != nullptr &&
        src0t == GGML_TYPE_F32 && src1t == GGML_TYPE_F32 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
        ggml_nelements(src0) == ggml_nelements(src1)) {
        cl_kernel k = backend_ctx->cpy.kernel_cpy_f32_f32_flat;
        const cl_ulong nelem = (cl_ulong) ggml_nelements(src0);
        const cl_ulong n4    = nelem / 4;

        CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(k, 2, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(k, 3, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(k, 4, sizeof(cl_ulong), &nelem));
        CL_CHECK(clSetKernelArg(k, 5, sizeof(cl_ulong), &n4));

        // one work item per float4, plus one for the trailing scalars
        const size_t items = (size_t) n4 + ((nelem % 4) ? 1 : 0);
        const size_t lsz   = MIN((size_t) 64, backend_ctx->max_workgroup_size);
        size_t global_work_size[] = { ((items + lsz - 1) / lsz) * lsz, 1, 1 };
        size_t local_work_size[]  = { lsz, 1, 1 };

        backend_ctx->enqueue_ndrange_kernel(k, 1, global_work_size, local_work_size, src1);
        return;
    }

    // f32 -> q8_0/q4_0, used by the KV cache shift. The KV cache is AoS; a dst uploaded whole with set_tensor is SoA.
    if (src0t == GGML_TYPE_F32 && (src1t == GGML_TYPE_Q8_0 || src1t == GGML_TYPE_Q4_0)) {
        cl_kernel k = src1t == GGML_TYPE_Q8_0 ? backend_ctx->cpy.kernel_cpy_f32_q8_0 : backend_ctx->cpy.kernel_cpy_f32_q4_0;

        const bool     soa      = src1t == GGML_TYPE_Q8_0 ? ggml_cl_is_q8_0_soa(src1) : ggml_cl_is_q4_0_soa(src1);
        const cl_ulong blk_size = ggml_type_size(src1t);
        const cl_ulong qs_size  = blk_size - sizeof(ggml_fp16_t);

        const ggml_tensor * base = src1->view_src != nullptr ? src1->view_src : src1;

        // set_tensor gives a whole 2D dst the weight layout (transposed q8_0, noshuffle q4_0), which the kernel does not write.
        // As in flash_attn, the kernel then writes the AoS bytes from get_tensor into a temp buffer and set_tensor converts them back.
        bool weight_layout = false;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        if (soa) {
            weight_layout = src1t == GGML_TYPE_Q8_0
                ? enable_adreno_trans_weight(backend_ctx, base)
                : (use_adreno_kernels(backend_ctx, base) || use_adreno_moe_kernels(backend_ctx, base));
            GGML_ASSERT((!weight_layout || src1t == GGML_TYPE_Q8_0) && "cpy: q4_0 dst with the weight layout is not supported, set_tensor cannot convert q4_0 again");
        }
#endif

        std::vector<uint8_t> host;
        cl_mem   tmp = nullptr;
        cl_mem   mem_q;
        cl_mem   mem_d;
        cl_ulong offset_q;
        cl_ulong offset_d;
        cl_ulong q_stride;
        cl_ulong d_stride;
        cl_ulong blk_off;
        if (weight_layout) {
            host.resize(ggml_nbytes(base));
            ggml_backend_opencl_buffer_get_tensor(base->buffer, base, host.data(), 0, host.size());
            cl_int err;
            tmp = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR, host.size(), host.data(), &err);
            CL_CHECK(err);
            mem_q    = tmp;
            mem_d    = tmp;
            offset_q = src1->view_offs + sizeof(ggml_fp16_t);
            offset_d = src1->view_offs;
            q_stride = blk_size;
            d_stride = blk_size;
            blk_off  = 0;
        } else if (soa) {
            if (src1t == GGML_TYPE_Q8_0) {
                ggml_tensor_extra_cl_q8_0 * e = (ggml_tensor_extra_cl_q8_0 *) base->extra;
                mem_q = e->q;
                mem_d = e->d;
            } else {
                ggml_tensor_extra_cl_q4_0 * e = (ggml_tensor_extra_cl_q4_0 *) base->extra;
                mem_q = e->q;
                mem_d = e->d;
            }
            offset_q = 0;
            offset_d = 0;
            q_stride = qs_size;
            d_stride = sizeof(ggml_fp16_t);
            blk_off  = src1->view_src != nullptr ? src1->view_offs / blk_size : 0;
        } else {
            mem_q    = extra1->data_device;
            mem_d    = extra1->data_device;
            offset_q = offset1 + sizeof(ggml_fp16_t);
            offset_d = offset1;
            q_stride = blk_size;
            d_stride = blk_size;
            blk_off  = 0;
        }

        CL_CHECK(clSetKernelArg(k,  0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(k,  1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(k,  2, sizeof(cl_mem),   &mem_q));
        CL_CHECK(clSetKernelArg(k,  3, sizeof(cl_ulong), &offset_q));
        CL_CHECK(clSetKernelArg(k,  4, sizeof(cl_mem),   &mem_d));
        CL_CHECK(clSetKernelArg(k,  5, sizeof(cl_ulong), &offset_d));
        CL_CHECK(clSetKernelArg(k,  6, sizeof(cl_ulong), &q_stride));
        CL_CHECK(clSetKernelArg(k,  7, sizeof(cl_ulong), &d_stride));
        CL_CHECK(clSetKernelArg(k,  8, sizeof(cl_ulong), &blk_off));
        CL_CHECK(clSetKernelArg(k,  9, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(k, 10, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(k, 11, sizeof(int),      &ne02));
        CL_CHECK(clSetKernelArg(k, 12, sizeof(cl_ulong), &nb01));
        CL_CHECK(clSetKernelArg(k, 13, sizeof(cl_ulong), &nb02));
        CL_CHECK(clSetKernelArg(k, 14, sizeof(cl_ulong), &nb03));

        // one work item per block of 32, one workgroup per source row
        const int nth = MIN(64, ne00 / 32);

        size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
        size_t local_work_size[]  = {(size_t)nth, 1, 1};

        backend_ctx->enqueue_ndrange_kernel(k, 3, global_work_size, local_work_size, src1);

        if (tmp != nullptr) {
            CL_CHECK(clEnqueueReadBuffer(backend_ctx->queue, tmp, CL_TRUE, 0, host.size(), host.data(), 0, NULL, NULL));
            CL_CHECK(clReleaseMemObject(tmp));
            ggml_backend_opencl_buffer_set_tensor(base->buffer, const_cast<ggml_tensor *>(base), host.data(), 0, host.size());
        }
        return;
    }

    cl_kernel kernel;

    switch (src0t) {
        case GGML_TYPE_F32:
            switch (src1t) {
                case GGML_TYPE_I32:
                    kernel = backend_ctx->cpy.kernel_cpy_f32_i32;
                    break;
                case GGML_TYPE_F16:
                    kernel = backend_ctx->cpy.kernel_cpy_f32_f16;
                    break;
                case GGML_TYPE_F32:
                    kernel = (ne00 < 32 && backend_ctx->cpy.kernel_cpy_f32_f32_pack)
                                       ? backend_ctx->cpy.kernel_cpy_f32_f32_pack
                                       : backend_ctx->cpy.kernel_cpy_f32_f32;
                    break;
                default:
                    GGML_ASSERT(false && "not implemented");
            }
            break;
        case GGML_TYPE_F16:
            switch (src1t) {
                case GGML_TYPE_F16:
                    kernel = backend_ctx->cpy.kernel_cpy_f16_f16;
                    break;
                case GGML_TYPE_F32:
                    kernel = backend_ctx->cpy.kernel_cpy_f16_f32;
                    break;
                default:
                    GGML_ASSERT(false && "not implemented");
            }
            break;
        case GGML_TYPE_I32:
            switch (src1t) {
                case GGML_TYPE_F32:
                    kernel = backend_ctx->cpy.kernel_cpy_i32_f32;
                    break;
                case GGML_TYPE_I32:
                    kernel = backend_ctx->cpy.kernel_cpy_i32_i32;
                    break;
                default:
                    GGML_ASSERT(false && "not implemented");
            }
            break;
        default:
            GGML_ASSERT(false && "not implemented");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne13));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb13));

    if (kernel == backend_ctx->cpy.kernel_cpy_f32_f32_pack) {
        const int maxwg = (int)backend_ctx->get_kernel_workgroup_size(kernel);
        const int base  = MIN(64, maxwg);
        const int tpr   = MIN(ne00, base);                 // threads per row
        const int rpw   = MAX(1, base / tpr);              // rows per workgroup
        const int lsz   = tpr * rpw;                       // <= base <= maxwg
        const int nrows = ne01*ne02*ne03;
        const int nwg   = (nrows + rpw - 1) / rpw;

        size_t global_work_size[] = {(size_t)nwg*lsz, 1, 1};
        size_t local_work_size[]  = {(size_t)lsz, 1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 1, global_work_size, local_work_size, src1);
    } else {
        const int nth = MIN(64, ne00);

        size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
        size_t local_work_size[] = {(size_t)nth, 1, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, src1);
    }
}

void ggml_cl_dup(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_cl_cpy(backend, src0, dst, nullptr);
    GGML_UNUSED(src1);
}
