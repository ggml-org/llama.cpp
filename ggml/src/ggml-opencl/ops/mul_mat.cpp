#include "../cl-common.h"
#include "../ops.h"

#include <climits>

static std::string ggml_cl_q2_k_mm_options(const ggml_backend_opencl_context * backend_ctx) {
    const bool x2 = backend_ctx->gpu_family == ADRENO &&
                   (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X || backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
    int bk = x2 ? 16 : 32;
    bool half = x2;
    if (const char * env = getenv("GGML_OPENCL_LM_BK")) {
        const int value = atoi(env);
        if (value == 16 || value == 32) {
            bk = value;
        }
    }
    if (const char * env = getenv("GGML_OPENCL_LM_HALF")) {
        half = atoi(env) != 0;
    }
    return " -DBK=" + std::to_string(bk) + " -DLM_HALF=" + std::to_string(half ? 1 : 0);
}

static std::string ggml_cl_q3_k_mm_options(const ggml_backend_opencl_context * backend_ctx) {
    const bool x2 = backend_ctx->gpu_family == ADRENO &&
                   (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X || backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
    int bk = x2 ? 16 : 32;
    bool half = x2;
    if (const char * env = getenv("GGML_OPENCL_LM_BK")) {
        const int value = atoi(env);
        if (value == 16 || value == 32) {
            bk = value;
        }
    }
    if (const char * env = getenv("GGML_OPENCL_LM_HALF")) {
        half = atoi(env) != 0;
    }
    return " -DBK=" + std::to_string(bk) + " -DLM_HALF=" + std::to_string(half ? 1 : 0);
}

void ggml_cl_load_kernels_mul_mat(ggml_backend_opencl_context * backend_ctx) {
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;

    // mul_mv_q4_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32 = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_v
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_v.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_v.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_v = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_v", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_8x_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_8x_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_8x_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_8x_flat = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_8x_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_1d_8x_flat
    // This kernel does not compiler on Adreno cl compiler 38.01. Skip it for
    // those compiler versions since it is anyway not used for Adreno.
    if (backend_ctx->gpu_family != ADRENO ||
        backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0) ||
        backend_ctx->adreno_cl_compiler_version.type == E17 ||
        backend_ctx->adreno_cl_compiler_version.type == DX) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_1d_8x_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_1d_8x_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_8x_flat = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_1d_8x_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_0_f32_1d_16x_flat
    // This kernel does not compiler on Adreno cl compiler 38.01. Skip it for
    // those compiler versions since it is anyway not used for Adreno.
    if (backend_ctx->gpu_family != ADRENO ||
        backend_ctx->adreno_cl_compiler_version.newer_than_or_same(E031, 38, 11, 0) ||
    backend_ctx->adreno_cl_compiler_version.type == DX) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_0_f32_1d_16x_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_0_f32_1d_16x_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_16x_flat = clCreateKernel(prog, "kernel_mul_mat_q4_0_f32_1d_16x_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_1_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32 = clCreateKernel(prog, "kernel_mul_mv_q4_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_1_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_1_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_1_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q4_1_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_k_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q4_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q4_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q4_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q4_k_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q4_K_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Few-row variant (Adreno): with N_DST=16 a weight of a handful of rows runs as
        // one subgroup computing 16 rows serially over K, leaving the GPU mostly idle.
        if (backend_ctx->gpu_family == ADRENO) {
            const std::string q4k_ndst4_opts = compile_opts + " -D Q4K_N_DST_OVERRIDE=4";
            cl_program prog4 =
                build_program_from_source(backend_ctx, kernel_src.c_str(), q4k_ndst4_opts);
            backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4 = clCreateKernel(prog4, "kernel_mul_mv_q4_K_f32_flat", &err);
            if (err != CL_SUCCESS) backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4 = nullptr;
            CL_CHECK(clReleaseProgram(prog4));
        }
    }

    // mul_mv_q5_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32 = clCreateKernel(prog, "kernel_mul_mv_q5_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q5_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_1_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32 = clCreateKernel(prog, "kernel_mul_mv_q5_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_1_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_1_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_1_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q5_1_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_k_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q2_K_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q2_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q2_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q2_k_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts + ggml_cl_q2_k_mm_options(backend_ctx));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q2_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q2_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q2_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q3_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q3_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q3_k_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q3_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q3_K_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q3_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q3_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q3_k_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts + ggml_cl_q3_k_mm_options(backend_ctx));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q3_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q3_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q3_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q3_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q3_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q3_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q3_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_k_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q5_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q5_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q5_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q5_k_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q5_K_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
    }

    // mul_mv_q6_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q6_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q6_k_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32 = clCreateKernel(prog, "kernel_mul_mv_q6_K_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q6_k_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q6_k_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q6_k_f32_flat.cl");
#endif
        const std::string q6k_opts = backend_ctx->q6_k_flat_old_compiler
            ? compile_opts + " -DADRENO_OLD_COMPILER=1"
            : compile_opts;
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q6k_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q6_K_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q8_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q8_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q8_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32 = clCreateKernel(prog, "kernel_mul_mv_q8_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q8_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q8_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q8_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q8_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q1_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q1_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q1_0_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32 = clCreateKernel(prog, "kernel_mul_mv_q1_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q1_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q1_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q1_0_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q1_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq4_nl_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_nl_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_nl_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32 = clCreateKernel(prog, "kernel_mul_mv_iq4_nl_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq4_nl_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_nl_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_nl_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq4_nl_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_mxfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_mxfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_mxfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32 = clCreateKernel(prog, "kernel_mul_mv_mxfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_mxfp4_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_mxfp4_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_mxfp4_f32_flat.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32_flat = clCreateKernel(prog, "kernel_mul_mv_mxfp4_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f16
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f16.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f16.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f16 = clCreateKernel(prog, "kernel_mul_mat_f16_f16", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_1row
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_1row.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_1row.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_1row = clCreateKernel(prog, "kernel_mul_mat_f16_f32_1row", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_mrow (multi-row decode GEMV)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_mrow.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_mrow.cl");
#endif
        // Four kernels follow one that calls sub_group_reduce_add: give each its own program where
        // the compiler requires it (the index is the kernel's guard in the .cl file).
        cl_program prog = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 1, "kernel_mul_mat_f16_f32_mrow", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2 = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 4, "kernel_mul_mat_f16_f32_mrow_r2", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4 = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 5, "kernel_mul_mat_f16_f32_mrow_r4", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8 = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 2, "kernel_mul_mat_f16_f32_mrow_h8", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2 = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 3, "kernel_mul_mat_f16_f32_mrow_h8r2", &err), err));
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }

        // These launch a fixed 64 x 16 workgroup; E031.38 (Adreno 642L) allows them only 640-896
        // work-items, so drop any that cannot take it. Without the base kernel the dispatch uses
        // the 1row kernel, and without a variant it uses the base kernel.
        for (cl_kernel * k : { &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow,    &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2,
                               &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4, &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8,
                               &backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2 }) {
            if (backend_ctx->get_kernel_workgroup_size(*k) < 64 * 16) {
                CL_CHECK(clReleaseKernel(*k));
                *k = nullptr;
            }
        }
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_pl (small-matrix f16 decode GEMV, gemma-4 per-layer shapes)
    // X2E by default; GGML_OPENCL_F16_PL=0/1 turns it off/on
    const char * f16_pl_env = getenv("GGML_OPENCL_F16_PL");
    if (f16_pl_env && f16_pl_env[0] ? f16_pl_env[0] != '0' : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_pl.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_pl.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        const char * names[2][3] = {
            { "kernel_mul_mv_f16_f32_pl_l64_rb1", "kernel_mul_mv_f16_f32_pl_l64_rb2", "kernel_mul_mv_f16_f32_pl_l64_rb4" },
            { "kernel_mul_mv_f16_f32_pl_l32_rb2", "kernel_mul_mv_f16_f32_pl_l32_rb4", "kernel_mul_mv_f16_f32_pl_l32_rb8" } };
        for (int l = 0; l < 2; ++l) {
            for (int i = 0; i < 3; ++i) {
                CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[l][i] = clCreateKernel(prog, names[l][i], &err), err));
            }
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32_l4
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32_l4.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32_l4.cl");
#endif
        cl_program prog = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4   = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 1, "kernel_mul_mat_f16_f32_l4", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 2, "kernel_mul_mat_f16_f32_l4_dr", &err), err));
        if (backend_ctx->gpu_family == ADRENO) {
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_ls = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 3, "kernel_mul_mat_f16_f32_l4_dr_ls", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_lq = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 4, "kernel_mul_mat_f16_f32_l4_dr_lq", &err), err));
        }

        cl_int err_x8 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 5, "kernel_mul_mat_f16_f32_l4_x8", &err_x8);
        if (err_x8 != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 = nullptr; }

        cl_int err_x8p = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 7, "kernel_mul_mat_f16_f32_l4_x8_pair", &err_x8p);
        if (err_x8p != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair = nullptr; }

        cl_int err_x8g = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4 =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 8, "kernel_mul_mat_f16_f32_l4_x8_gqa4", &err_x8g);
        if (err_x8g != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4 = nullptr; }

        cl_int err_y8 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8 =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 6, "kernel_mul_mat_f16_f32_l4_y8", &err_y8);
        if (err_y8 != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8 = nullptr; }

        cl_int err_y8g = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 9, "kernel_mul_mat_f16_f32_l4_y8_gqa", &err_y8g);
        if (err_y8g != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa = nullptr; }

        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

    // mul_mv_f16_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f16_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f16_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32 = clCreateKernel(prog, "kernel_mul_mat_f16_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_f32_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_f32_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_f32_f32.cl");
#endif
        // kernel_mul_mv_f32_f32_r2 follows a kernel that calls sub_group_reduce_add
        cl_program prog = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f32_f32 = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 1, "kernel_mul_mat_f32_f32", &err), err));
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X) {
            cl_kernel kernel = cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 2, "kernel_mul_mv_f32_f32_r2", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (max_workgroup >= 64) {
                backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 = kernel;
            } else {
                CL_CHECK(clReleaseKernel(kernel));
            }
        }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

    // mul_mat_f16_f32_tiled
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mat_f16_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mat_f16_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tiled = clCreateKernel(prog, "mul_mat_f16_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_f32_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f32_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f32_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f32_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_f32_f32_l4_lm", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_f32_f32_mc = clCreateKernel(prog, "kernel_gemv_f32_f32_mc", &err), err));
        cl_kernel mcr = clCreateKernel(prog, "kernel_gemv_f32_f32_mcr", &err);
        if (err == CL_SUCCESS) {
            if (backend_ctx->get_kernel_workgroup_size(mcr) >= 64) {
                backend_ctx->mul_mat.kernel_gemv_f32_f32_mcr = mcr;
            } else {
                CL_CHECK(clReleaseKernel(mcr));
            }
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_f16_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_f16_f32_l4_lm", &err), err));

        const std::string narrow_opts = compile_opts + " -DBN=8 -DTN=1 -DKERNEL_NAME_LM=kernel_mul_mm_f16_f32_l4_lm_n8";
        cl_program narrow_prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), narrow_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_n8 = clCreateKernel(narrow_prog, "kernel_mul_mm_f16_f32_l4_lm_n8", &err), err));
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        // skinny f16 GEMM for 2..10 columns (DSpark / MTP verify), src1 through an image
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X) {
            for (int n = 2; n <= 10; ++n) {
                const std::string kn = "kernel_mul_mm_f16_f32_skinny_n" + std::to_string(n) + "_direct_img";
                cl_int kerr = CL_SUCCESS;
                cl_kernel k = clCreateKernel(prog, kn.c_str(), &kerr);
                size_t max_wg = 0;
                if (kerr != CL_SUCCESS ||
                    clGetKernelWorkGroupInfo(k, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_wg), &max_wg, nullptr) != CL_SUCCESS ||
                    max_wg < 256) {
                    if (k != nullptr) {
                        CL_CHECK(clReleaseKernel(k));
                    }
                    k = nullptr;
                }
                backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny_direct_img[n] = k;
            }
        }
#endif
        cl_kernel reduce = clCreateKernel(prog, "kernel_mul_mm_f16_f32_l4_lm_splitk_reduce", &err);
        backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce = err == CL_SUCCESS ? reduce : nullptr;
        CL_CHECK(clReleaseProgram(prog));
        CL_CHECK(clReleaseProgram(narrow_prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_f16_f32_skinny
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_skinny.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_skinny.cl");
#endif
        auto & mm = backend_ctx->mul_mat;
        std::string skinny_opts = compile_opts +
            " -DTR=" + std::to_string(mm.mm_skinny_tr) +
            " -DTC=" + std::to_string(mm.mm_skinny_tc) +
            " -DKL=" + std::to_string(mm.mm_skinny_kl) +
            " -DCR=" + std::to_string(mm.mm_skinny_cr) +
            " -DBN_MAX=" + std::to_string(mm.mm_skinny_bn_max);
        // the compiler does not predefine the shuffle extension macro
        if (backend_ctx->has_subgroup_shuffle) {
            skinny_opts += backend_ctx->has_qcom_subgroup_shuffle
                ? " -D cl_qcom_subgroup_shuffle=1"
                : " -D cl_khr_subgroup_shuffle=1";
        }
        cl_program skinny_prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), skinny_opts);
        cl_kernel skinny = clCreateKernel(skinny_prog, "kernel_mul_mm_f16_f32_skinny", &err);
        mm.kernel_mul_mm_f16_f32_skinny = err == CL_SUCCESS ? skinny : nullptr;
        CL_CHECK(clReleaseProgram(skinny_prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q4_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q4_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q4_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q4_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q4_1_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q4_1_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q4_1_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q4_1_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q4_1_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q5_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q5_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q5_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q5_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q5_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q5_1_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q5_1_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q5_1_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q5_1_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q5_1_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q8_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q8_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q8_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q8_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q8_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q1_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q1_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q1_0_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q1_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q1_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq4_nl_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq4_nl_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq4_nl_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq4_nl_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq4_nl_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q4_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q4_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q4_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q4_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q4_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q6_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q6_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q6_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q6_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q6_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q5_k_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q5_k_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q5_k_f32_l4_lm.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q5_k_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q5_k_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq2_s_grid_src {
        #include "iq2_s_grid.cl.h"
    };
#else
    const std::string iq2_s_grid_src = read_file("iq2_s_grid.cl");
#endif

    // mul_mv_iq2_s_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_s_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_s_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq2_s_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq2_s_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq2_s_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq2_s_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq2_s_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq2_s_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq2_xs_grid_src {
        #include "iq2_xs_grid.cl.h"
    };
#else
    const std::string iq2_xs_grid_src = read_file("iq2_xs_grid.cl");
#endif

    // mul_mv_iq2_xs_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xs_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq2_xs_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq2_xs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq2_xs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq2_xs_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq2_xs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq2_xs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq2_xxs_grid_src {
        #include "iq2_xxs_grid.cl.h"
    };
#else
    const std::string iq2_xxs_grid_src = read_file("iq2_xxs_grid.cl");
#endif

    // mul_mv_iq2_xxs_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xxs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xxs_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq2_xxs_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq2_xxs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq2_xxs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq2_xxs_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq2_xxs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq2_xxs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xxs_f32.cl");
#endif
        const std::string src = iq2_xxs_grid_src + kernel_src;
        cl_program prog = nullptr;
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 1, "kernel_mul_mv_iq2_xxs_f32", &err), err));
        // MUL_MAT_ID over AoS iq2_xxs experts (the prefill GEMM is optional)
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_xxs_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 2, "kernel_mul_mv_id_iq2_xxs_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xxs_f32_aos = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 3, "kernel_gemm_moe_iq2_xxs_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xxs_f32_aos = nullptr; }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_xs_f32.cl");
#endif
        const std::string src = iq2_xs_grid_src + kernel_src;
        cl_program prog = nullptr;
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 1, "kernel_mul_mv_iq2_xs_f32", &err), err));
        // MUL_MAT_ID over AoS iq2_xs experts (the prefill GEMM is optional)
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_xs_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 2, "kernel_mul_mv_id_iq2_xs_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xs_f32_aos = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 3, "kernel_gemm_moe_iq2_xs_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_xs_f32_aos = nullptr; }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq2_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq2_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq2_s_f32.cl");
#endif
        const std::string src = iq2_s_grid_src + kernel_src;
        cl_program prog = nullptr;
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 1, "kernel_mul_mv_iq2_s_f32", &err), err));
        // MUL_MAT_ID over AoS iq2_s experts (the prefill GEMM is optional)
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq2_s_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 2, "kernel_mul_mv_id_iq2_s_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_s_f32_aos = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 3, "kernel_gemm_moe_iq2_s_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq2_s_f32_aos = nullptr; }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

    // fwht
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "fwht.cl.h"
        };
#else
        const std::string kernel_src = read_file("fwht.cl");
#endif
        for (int i = 0; i < 2; ++i) {
            const std::string opts = compile_opts + (i == 0 ? " -DSRC_TYPE=float" : " -DSRC_TYPE=half");
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_fwht[i] = clCreateKernel(prog, "kernel_fwht", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            size_t nth = 128;
            const size_t max_workgroup = backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_fwht[i]);
            while (nth > max_workgroup) {
                nth /= 2;
            }
            backend_ctx->mul_mat.fwht_workgroup_size[i] = nth;
        }
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq1_s_grid_src {
        #include "iq1_s_grid.cl.h"
    };
#else
    const std::string iq1_s_grid_src = read_file("iq1_s_grid.cl");
#endif

    // mul_mv_iq1_s_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_s_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_s_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq1_s_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq1_s_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq1_s_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq1_s_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq1_s_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq1_s_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq1_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_s_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32 = clCreateKernel(prog, "kernel_mul_mv_iq1_s_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq1_m_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_m_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_m_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq1_m_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq1_m_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq1_m_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq1_m_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq1_m_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq1_m_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq1_m_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq1_m_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq1_m_f32.cl");
#endif
        const std::string src = iq1_s_grid_src + kernel_src;
        cl_program prog = nullptr;
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 1, "kernel_mul_mv_iq1_m_f32", &err), err));
        // MUL_MAT_ID over AoS iq1_m experts (the prefill GEMM is optional)
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq1_m_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 2, "kernel_mul_mv_id_iq1_m_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq1_m_f32_aos = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 3, "kernel_gemm_moe_iq1_m_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq1_m_f32_aos = nullptr; }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq3_s_grid_src {
        #include "iq3_s_grid.cl.h"
    };
#else
    const std::string iq3_s_grid_src = read_file("iq3_s_grid.cl");
#endif

    // mul_mv_iq3_s_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_s_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_s_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq3_s_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq3_s_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq3_s_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq3_s_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq3_s_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq3_s_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq3_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_s_f32.cl");
#endif
        const std::string src = iq3_s_grid_src + kernel_src;
        cl_program prog = nullptr;
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 1, "kernel_mul_mv_iq3_s_f32", &err), err));
        // MUL_MAT_ID over AoS iq3_s experts (the prefill GEMM is optional)
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_s_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 2, "kernel_mul_mv_id_iq3_s_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_s_f32_aos = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 3, "kernel_gemm_moe_iq3_s_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_s_f32_aos = nullptr; }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq3_xxs_grid_src {
        #include "iq3_xxs_grid.cl.h"
    };
#else
    const std::string iq3_xxs_grid_src = read_file("iq3_xxs_grid.cl");
#endif

    // mul_mv_iq3_xxs_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_xxs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_xxs_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq3_xxs_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq3_xxs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq3_xxs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq3_xxs_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq3_xxs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq3_xxs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq3_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq3_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq3_xxs_f32.cl");
#endif
        const std::string src = iq3_xxs_grid_src + kernel_src;
        cl_program prog = nullptr;
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 1, "kernel_mul_mv_iq3_xxs_f32", &err), err));
        // MUL_MAT_ID over AoS iq3_xxs experts (the prefill GEMM is optional)
        CL_CHECK((backend_ctx->mul_mat_id.kernel_mul_mv_id_iq3_xxs_f32 = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 2, "kernel_mul_mv_id_iq3_xxs_f32", &err), err));
        backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_xxs_f32_aos = cl_create_kernel_for(backend_ctx, src, compile_opts, prog, 3, "kernel_gemm_moe_iq3_xxs_f32_aos", &err);
        if (err != CL_SUCCESS) { backend_ctx->mul_mat_id.kernel_gemm_moe_iq3_xxs_f32_aos = nullptr; }
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq4_xs_grid_src {
        #include "iq4_xs_grid.cl.h"
    };
#else
    const std::string iq4_xs_grid_src = read_file("iq4_xs_grid.cl");
#endif

    // mul_mv_iq4_xs_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_xs_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_xs_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq4_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat = clCreateKernel(prog, "kernel_mul_mv_iq4_xs_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_iq4_xs_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_iq4_xs_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_iq4_xs_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq4_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_iq4_xs_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_iq4_xs_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_iq4_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_iq4_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_iq4_xs_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq4_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32 = clCreateKernel(prog, "kernel_mul_mv_iq4_xs_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_0_f32_flat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_0_f32_flat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_0_f32_flat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32_flat = clCreateKernel(prog, "kernel_mul_mv_q2_0_f32_flat", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q2_0_f32_l4_lm
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_q2_0_f32_l4_lm.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_q2_0_f32_l4_lm.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_q2_0_f32_l4_lm = clCreateKernel(prog, "kernel_mul_mm_q2_0_f32_l4_lm", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mv_q2_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mv_q2_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mv_q2_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32 = clCreateKernel(prog, "kernel_mul_mv_q2_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }
}

// Copy a noncontiguous tensor to contiguous tensor. ne[] remains the same but
// nb[] is recalculated such that tensor is contiguous.
static void ggml_cl_copy_to_contiguous(ggml_backend_t backend, const ggml_tensor * src, cl_mem dst,
                                       cl_ulong &nb0, cl_ulong &nb1, cl_ulong &nb2, cl_ulong &nb3) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    const int tensor_type_size = ggml_type_size(src->type);

    const int ne00 = src->ne[0];
    const int ne01 = src->ne[1];
    const int ne02 = src->ne[2];
    const int ne03 = src->ne[3];

    const cl_ulong nb00 = src->nb[0];
    const cl_ulong nb01 = src->nb[1];
    const cl_ulong nb02 = src->nb[2];
    const cl_ulong nb03 = src->nb[3];

    const int ne0 = src->ne[0];
    const int ne1 = src->ne[1];
    const int ne2 = src->ne[2];
    const int ne3 = src->ne[3];

    nb0 = tensor_type_size;
    nb1 = tensor_type_size*ne00;
    nb2 = tensor_type_size*ne00*ne01;
    nb3 = tensor_type_size*ne00*ne01*ne02;

    ggml_tensor_extra_cl * extra = (ggml_tensor_extra_cl *)src->extra;

    cl_ulong offset0 = extra->offset + src->view_offs;
    cl_ulong offsetd = 0;

    cl_kernel kernel;

    switch (src->type) {
        case GGML_TYPE_F32:
            kernel = backend_ctx->cpy.kernel_cpy_f32_f32;
            break;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16: // stored as f16 on device
            kernel = backend_ctx->cpy.kernel_cpy_f16_f16;
            break;
        default:
            GGML_ASSERT(false && "not implemented");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &dst));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne03));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne2));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne3));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb0));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb3));

    const int nth = MIN(64, ne00);

    size_t global_work_size[] = {(size_t)ne01*nth, (size_t)ne02, (size_t)ne03};
    size_t local_work_size[] = {(size_t)nth, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, src);
}

// Dequant a possibly-strided q4_0/q8_0 tensor to tight-packed f16. Returns a
// temp cl_mem the caller must release. SoA inputs are reconstructed into a
// temp AoS buffer reported via *extra_reconstruct (also caller-released).
// this is for quantized K cache without FA.
static cl_mem ggml_cl_mul_mat_dequant_quant_to_f16(
        ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor *           tensor,
        cl_mem *                      extra_reconstruct /* out, may be NULL */
) {
    GGML_ASSERT(tensor->type == GGML_TYPE_Q4_0 || tensor->type == GGML_TYPE_Q8_0);

    if (extra_reconstruct) {
        *extra_reconstruct = NULL;
    }

    cl_mem   src_buf;
    cl_ulong src_offset;
    cl_ulong src_nb1;
    cl_ulong src_nb2;
    cl_ulong src_nb3;

    uintptr_t pool_key_buf = 0;
    cl_ulong  pool_key_off = (cl_ulong) tensor->view_offs;

    const bool is_soa = tensor->type == GGML_TYPE_Q4_0
        ? ggml_cl_is_q4_0_soa(tensor)
        : ggml_cl_is_q8_0_soa(tensor);

    cl_mem aos = nullptr;
    if (is_soa) {
        // Reconstruct full parent AoS; view's own nb[] then index it correctly.
        const ggml_tensor * parent = tensor->view_src ? tensor->view_src : tensor;
        const ggml_tensor * soa_src = parent;
        const size_t block_bytes = (size_t) ggml_type_size(tensor->type);
        const size_t blck_size   = (size_t) ggml_blck_size(tensor->type);
        const size_t parent_row_blocks = (size_t) parent->ne[0] / blck_size;
        const size_t parent_row_bytes  = parent_row_blocks * block_bytes;
        const size_t parent_nbytes = (size_t) ggml_nelements(parent) / blck_size * block_bytes;

        cl_int err;
        aos = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, parent_nbytes, NULL, &err);
        CL_CHECK(err);

        // large q4_0/q8_0 WEIGHTS are stored transposed and small weights
        // (and the AoS KV-cache, handled in the else branch above) are not.
        // choose a proper restore kernel based on this.
        bool restored = false;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
        const int p_ne00 = (int) parent->ne[0];
        const int p_ne01 = (int) parent->ne[1];
        if (tensor->type == GGML_TYPE_Q8_0 && enable_adreno_trans_weight(backend_ctx, parent)) {
            auto * extra = (ggml_tensor_extra_cl_q8_0 *) soa_src->extra;
            pool_key_buf = (uintptr_t) extra->q;
            cl_kernel kernel = backend_ctx->repack.kernel_restore_block_q8_0_trans;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra->q));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &aos));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_int), &p_ne00));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_int), &p_ne01));
            size_t gws[] = { (size_t)(((p_ne01 + 63) / 64) * 64), 1, 1 };
            size_t lws[] = { 64, 1, 1 };
            CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL, gws, lws, 0, NULL, NULL));
            restored = true;
        } else if (tensor->type == GGML_TYPE_Q4_0 &&
                   use_adreno_kernels(backend_ctx, parent) &&
                   !use_adreno_moe_kernels(backend_ctx, parent)) {
            auto * extra = (ggml_tensor_extra_cl_q4_0 *) soa_src->extra;
            pool_key_buf = (uintptr_t) extra->q;
            const size_t size_q = (size_t) ggml_nelements(parent) / blck_size * (blck_size / 2);
            const size_t size_d = (size_t) ggml_nelements(parent) / blck_size * sizeof(ggml_fp16_t);

            cl_int err;
            cl_mem buf_tq = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size_q, NULL, &err);
            CL_CHECK(err);

            cl_mem buf_td = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, size_d, NULL, &err);
            CL_CHECK(err);
            if (use_q4_0_bin_kernels(backend_ctx, parent)) {
                transpose_2d_as_32b(backend_ctx, extra->q, buf_tq, size_q, p_ne01, p_ne00 / 8);
            } else {
                transpose_2d_as_16b(backend_ctx, extra->q, buf_tq, size_q, p_ne01, p_ne00 / 4);
            }
            transpose_2d_as_16b(backend_ctx, extra->d, buf_td, size_d, p_ne01, p_ne00 / 32);

            cl_uchar mask_0F = 0x0F;
            cl_uchar mask_F0 = 0xF0;
            cl_kernel kernel = backend_ctx->repack.kernel_restore_block_q4_0_noshuffle;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &buf_tq));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &buf_td));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &aos));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_uchar), &mask_0F));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_uchar), &mask_F0));

            const size_t n_blk = parent_nbytes / block_bytes;
            size_t gws[] = { n_blk, 1, 1 };
            size_t lws[] = { 1, 1, 1 };
            CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL, gws, lws, 0, NULL, NULL));

            CL_CHECK(clReleaseMemObject(buf_tq));
            CL_CHECK(clReleaseMemObject(buf_td));
            restored = true;
        }
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

        if (!restored) {
            cl_kernel kernel;
            if (tensor->type == GGML_TYPE_Q8_0) {
                auto * extra = (ggml_tensor_extra_cl_q8_0 *) soa_src->extra;
                kernel = backend_ctx->repack.kernel_restore_block_q8_0;
                CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra->q));
                CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->d));
                CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &aos));
                pool_key_buf = (uintptr_t) extra->q;
            } else {
                auto * extra = (ggml_tensor_extra_cl_q4_0 *) soa_src->extra;
                kernel = backend_ctx->repack.kernel_restore_block_q4_0;
                CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra->q));
                CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra->d));
                CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &aos));
                pool_key_buf = (uintptr_t) extra->q;
            }

            const size_t n_blocks = parent_nbytes / block_bytes;
            size_t gws_rec[] = { n_blocks, 1, 1 };
            size_t lws_rec[] = { 1, 1, 1 };
            CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, kernel, 3, NULL, gws_rec, lws_rec, 0, NULL, NULL));
        }

        (void) parent_row_blocks;
        (void) parent_row_bytes;
        src_buf    = aos;
        src_offset = tensor->view_offs;
        src_nb1    = tensor->nb[1];
        src_nb2    = tensor->nb[2];
        src_nb3    = tensor->nb[3];

        if (extra_reconstruct) {
            *extra_reconstruct = aos;
        }
    } else {
        auto * extra = (ggml_tensor_extra_cl *) tensor->extra;
        GGML_ASSERT(extra && extra->data_device);
        src_buf    = extra->data_device;
        src_offset = extra->offset + tensor->view_offs;
        src_nb1    = tensor->nb[1];
        src_nb2    = tensor->nb[2];
        src_nb3    = tensor->nb[3];
        pool_key_buf = (uintptr_t) extra->data_device;
        pool_key_off = (cl_ulong) src_offset;
    }

    const cl_int nblk0 = (cl_int) (tensor->ne[0] / ggml_blck_size(tensor->type));
    const cl_int ne1_  = (cl_int) tensor->ne[1];
    const cl_int ne2_  = (cl_int) tensor->ne[2];
    const cl_int ne3_  = (cl_int) tensor->ne[3];

    const size_t out_bytes = (size_t) ggml_nelements(tensor) * sizeof(ggml_fp16_t);

    // reuse a pooled f16 buffer for this KV-cache view across decode steps instead of
    // allocating new one per attention op
    cl_mem out = nullptr;
    {
        auto & pool = backend_ctx->dequant_f16_pool;
        ggml_backend_opencl_context::ImagePoolKey key{pool_key_buf, (uint64_t) pool_key_off};
        auto it = pool.find(key);
        if (it != pool.end() && it->second.k_bytes >= out_bytes && it->second.image) {
            out = it->second.image;
        } else {
            if (it != pool.end()) {
                if (it->second.image) { CL_CHECK(clReleaseMemObject(it->second.image)); }
                pool.erase(it);
            }
            cl_int err = CL_SUCCESS;
            out = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE, out_bytes, NULL, &err);
            CL_CHECK(err);
            ggml_backend_opencl_context::ImagePoolEntry entry;
            entry.image   = out;
            entry.k_bytes = out_bytes;
            pool[key]     = entry;
        }
    }

    cl_kernel dq_kernel = tensor->type == GGML_TYPE_Q8_0
        ? backend_ctx->repack.kernel_dequant_q8_0_f16_view_aos
        : backend_ctx->repack.kernel_dequant_q4_0_f16_view_aos;

    CL_CHECK(clSetKernelArg(dq_kernel, 0, sizeof(cl_mem),   &src_buf));
    CL_CHECK(clSetKernelArg(dq_kernel, 1, sizeof(cl_ulong), &src_offset));
    CL_CHECK(clSetKernelArg(dq_kernel, 2, sizeof(cl_ulong), &src_nb1));
    CL_CHECK(clSetKernelArg(dq_kernel, 3, sizeof(cl_ulong), &src_nb2));
    CL_CHECK(clSetKernelArg(dq_kernel, 4, sizeof(cl_ulong), &src_nb3));
    CL_CHECK(clSetKernelArg(dq_kernel, 5, sizeof(cl_int),   &nblk0));
    CL_CHECK(clSetKernelArg(dq_kernel, 6, sizeof(cl_int),   &ne1_));
    CL_CHECK(clSetKernelArg(dq_kernel, 7, sizeof(cl_int),   &ne2_));
    CL_CHECK(clSetKernelArg(dq_kernel, 8, sizeof(cl_int),   &ne3_));
    CL_CHECK(clSetKernelArg(dq_kernel, 9, sizeof(cl_mem),   &out));

    size_t gws[3] = { (size_t) nblk0, (size_t) ne1_, (size_t) (ne2_ * ne3_) };
    size_t lws[3] = { 1, 1, 1 };
    CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, dq_kernel, 3, NULL, gws, lws, 0, NULL, NULL));

    // release the reconstructed aos if
    //  1. it was actually reconstructed
    //  2. the caller didn't request it to be returned
    // src_buf may refer to aos, so we should release after this enqueue
    if (aos && !extra_reconstruct) {
        CL_CHECK(clReleaseMemObject(aos));
    }
    return out;
}

static int ggml_cl_mcr_lpr_log2(int ne00) {
    int lpr_log2 = 6;
    while (lpr_log2 > 2 && ((ne00 / 4) >> lpr_log2) < 4) {
        lpr_log2--;
    }
    return lpr_log2;
}

static bool ggml_cl_mcr_wide_enough(int ne00, int ne01) {
    const int rows_per_wg = 64 >> ggml_cl_mcr_lpr_log2(ne00);
    return CEIL_DIV((size_t) ne01, rows_per_wg) >= 256;
}

static bool ggml_cl_mm_f32_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    // Small-N f32 GEMV for the spec/MTP verify batch: the tiled GEMM
    // below always computes a full 64x64 tile, so at ne11=3 with a
    // skinny f32 weight (GDN ssm_alpha/ssm_beta, M=32) it launches one
    // under-occupied WG at ~2.3% tile utilization. Route to a per-output
    // (m,n) GEMV (64-thread WG, K-split + __local reduce) instead.
    // 2D contiguous, small N + skinny M only. Default on for X2E, GGML_OPENCL_F32_MC=0/1 forces it.
    // On the X2E the row-shared GEMV also beats the tiled GEMM on wide weights
    // (gemma-4 per-layer projections, M = 2560).
    static const int f32_mc_env = [] {
        const char * env = getenv("GGML_OPENCL_F32_MC");
        return env ? atoi(env) : -1;
    }();
    const bool f32_mc = f32_mc_env >= 0 ? f32_mc_env != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;

    static const int f32_mcr_env = [] {
        const char * env = getenv("GGML_OPENCL_F32_MCR");
        return env && *env ? atoi(env) : -1;
    }();
    const bool f32_mcr = f32_mcr_env >= 0 ? f32_mcr_env != 0 :
        (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X);
    const bool f32_mcr_allowed = f32_mc_env >= 0 ? f32_mc_env != 0 : !adreno_e17_compiler_quirks(backend_ctx);

    if (f32_mcr && f32_mcr_allowed && backend_ctx->mul_mat.kernel_gemv_f32_f32_mcr != nullptr &&
        ne11 >= 2 && ne11 <= 8 && ne00 > 0 && ne00 <= INT_MAX && ne01 > 0 &&
        (ne01 <= 512 || backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E) &&
        (size_t) ne01 <= SIZE_MAX / 64 && (ne00 % 4 == 0) &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        offset0 % 16 == 0 && offset1 % 16 == 0 && offsetd % sizeof(float) == 0 &&
        ggml_cl_mcr_wide_enough((int) ne00, (int) ne01)
    ) {
        const int K = (int) ne00;
        const int M = (int) ne01;
        const int N = (int) ne11;

        const int stride_a = K;
        const int stride_b = K;
        const int stride_d = M;

        const int lpr_log2 = ggml_cl_mcr_lpr_log2(K);
        const int rows_per_wg = 64 >> lpr_log2;

        cl_kernel mcr = backend_ctx->mul_mat.kernel_gemv_f32_f32_mcr;

        CL_CHECK(clSetKernelArg(mcr,  0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(mcr,  1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(mcr,  2, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(mcr,  3, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(mcr,  4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(mcr,  5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(mcr,  6, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(mcr,  7, sizeof(int),      &M));
        CL_CHECK(clSetKernelArg(mcr,  8, sizeof(int),      &N));
        CL_CHECK(clSetKernelArg(mcr,  9, sizeof(int),      &stride_a));
        CL_CHECK(clSetKernelArg(mcr, 10, sizeof(int),      &stride_b));
        CL_CHECK(clSetKernelArg(mcr, 11, sizeof(int),      &stride_d));
        CL_CHECK(clSetKernelArg(mcr, 12, sizeof(int),      &lpr_log2));

        size_t global[] = {CEIL_DIV((size_t) M, rows_per_wg) * 64, 1, 1};
        size_t local[] = {64, 1, 1};

        backend_ctx->enqueue_ndrange_kernel(mcr, 3, global, local, dst);
        return true;
    }

    if (f32_mc && ne11 >= 2 && ne11 <= 8 && ne01 <= 512 && (ne00 % 4 == 0) &&
        ne02 == 1 && ne12 == 1 && ne13 == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1)) {
        cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_f32_f32_mc;

        int stride_a = ne00;
        int stride_b = ne00;
        int stride_d = ne01;
        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne11));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &stride_a));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &stride_b));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &stride_d));
        size_t global_work_size[3] = {64, (size_t) ne01 * (size_t) ne11, 1};
        size_t local_work_size[3] = {64, 1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        return true;
    }

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_f32_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    cl_mem mem_src0 = extra0->data_device;
    cl_mem mem_src1 = extra1->data_device;

    cl_ulong nb00_cont = nb00;
    cl_ulong nb01_cont = nb01;
    cl_ulong nb02_cont = nb02;
    cl_ulong nb03_cont = nb03;

    cl_ulong nb10_cont = nb10;
    cl_ulong nb11_cont = nb11;
    cl_ulong nb12_cont = nb12;
    cl_ulong nb13_cont = nb13;

    cl_ulong offset0_cont = offset0;
    cl_ulong offset1_cont = offset1;

    if (!ggml_is_contiguous(src0)) {
        backend_ctx->prealloc_src0.allocate(backend_ctx->context, ggml_nbytes(src0));
        ggml_cl_copy_to_contiguous(backend, src0, backend_ctx->prealloc_src0.buffer,
            nb00_cont, nb01_cont, nb02_cont, nb03_cont);
        mem_src0 = backend_ctx->prealloc_src0.buffer;
        offset0_cont = 0;
    }

    if (!ggml_is_contiguous(src1)) {
        backend_ctx->prealloc_src1.allocate(backend_ctx->context, ggml_nbytes(src1));
        ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1.buffer,
            nb10_cont, nb11_cont, nb12_cont, nb13_cont);
        mem_src1 = backend_ctx->prealloc_src1.buffer;
        offset1_cont = 0;
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &mem_src0));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0_cont));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &mem_src1));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1_cont));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_f16_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ggml_cl_can_use_adreno_xmem_gemm_f16_f32(backend_ctx, src0, src1, dst)) {
        ggml_cl_mul_mat_f16_f32_adreno_xmem(backend, src0, src1, dst);
        return true;
    }
#endif

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    // skinny f16 GEMM for 2..10 columns; GGML_OPENCL_F16_SKINNY=0 turns it off
    static const char * f16_skinny_env = getenv("GGML_OPENCL_F16_SKINNY");
    cl_kernel skinny = (f16_skinny_env && f16_skinny_env[0] == '0') || ne11 < 2 || ne11 > 10 ? nullptr :
        backend_ctx->mul_mat.kernel_mul_mm_f16_f32_skinny_direct_img[ne11];
    const size_t src1_bytes = ggml_nbytes(src1);
    if (skinny != nullptr && dst->type == GGML_TYPE_F32 &&
        ne00 >= 256 && ne01 >= 64 && ne00 % 128 == 0 &&
        ne02 == 1 && ne03 == 1 && ne12 == 1 && ne13 == 1 && ne2 == 1 && ne3 == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst) &&
        offset0 % sizeof(cl_half4) == 0 && offset1 % backend_ctx->alignment == 0 && offsetd % sizeof(cl_float) == 0 &&
        src1_bytes > 0 && src1_bytes % sizeof(cl_float4) == 0 &&
        src1_bytes / sizeof(cl_float4) <= backend_ctx->image_max_buffer_size) {
        cl_int ierr = CL_SUCCESS;
        cl_buffer_region region = { (size_t) offset1, src1_bytes };
        cl_mem src1_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &ierr);
        cl_mem src1_img = nullptr;
        if (ierr == CL_SUCCESS) {
            cl_image_format format = { CL_RGBA, CL_FLOAT };
            cl_image_desc desc = {};
            desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            desc.image_width = src1_bytes / sizeof(cl_float4);
            desc.buffer = src1_sub;
            src1_img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &ierr);
        }
        if (ierr == CL_SUCCESS) {
            const cl_ulong image_offset = 0;
            const int stride_a = ne00;
            const int stride_b = ne00;
            const int stride_d = ne01;
            CL_CHECK(clSetKernelArg(skinny,  0, sizeof(cl_mem),   &extra0->data_device));
            CL_CHECK(clSetKernelArg(skinny,  1, sizeof(cl_ulong), &offset0));
            CL_CHECK(clSetKernelArg(skinny,  2, sizeof(cl_mem),   &src1_img));
            CL_CHECK(clSetKernelArg(skinny,  3, sizeof(cl_ulong), &image_offset));
            CL_CHECK(clSetKernelArg(skinny,  4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(skinny,  5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(skinny,  6, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(skinny,  7, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(skinny,  8, sizeof(int),      &ne11));
            CL_CHECK(clSetKernelArg(skinny,  9, sizeof(int),      &stride_a));
            CL_CHECK(clSetKernelArg(skinny, 10, sizeof(int),      &stride_b));
            CL_CHECK(clSetKernelArg(skinny, 11, sizeof(int),      &stride_d));
            size_t global_work_size[] = { (size_t) CEIL_DIV(ne01, 16) * 256, 1, 1 };
            size_t local_work_size[]  = { 256, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(skinny, 3, global_work_size, local_work_size, dst);
            CL_CHECK(clReleaseMemObject(src1_img));
            CL_CHECK(clReleaseMemObject(src1_sub));
            return true;
        }
        if (src1_img != nullptr) { CL_CHECK(clReleaseMemObject(src1_img)); }
        if (src1_sub != nullptr) { CL_CHECK(clReleaseMemObject(src1_sub)); }
    }

    // Verify-batch KQ / KQV (ne11 <= 8 per head; prefill unchanged). Default on for X2E and A8X,
    // GGML_OPENCL_MM_VERIFY=0/1 forces it:
    //  - GQA fold: the r2 query heads sharing a K/V head have adjacent src1 and
    //    dst columns, so dispatch ne02 batches of ne11*r2 columns and read src0 once.
    //  - read a permuted K or transposed V cache view in place instead of copying it.
    //  - a skinny-N kernel for the folded widths (8 < N <= 64).
    //  - split K when the grid is small and K is long.
    static const int mm_verify_env = [] {
        const char * env = getenv("GGML_OPENCL_MM_VERIFY");
        return env && *env ? atoi(env) : -1;
    }();
    const bool mm_verify = ne11 <= 8 && (mm_verify_env >= 0 ? mm_verify_env != 0 :
        (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X));

    const bool gqa_fold = mm_verify && r2 > 1 && r3 == 1 && ne11 >= 2 && ggml_is_contiguous(dst);
    const int ne11_mm = gqa_fold ? ne11 * r2 : ne11;
    const int ne12_mm = gqa_fold ? ne02      : ne12;
    const int r2_mm   = gqa_fold ? 1         : r2;

    static const char * mm_narrow_n_env = getenv("GGML_OPENCL_MM_NARROW_N");
    const bool use_narrow_n = (mm_narrow_n_env == nullptr || mm_narrow_n_env[0] != '0') && ne11_mm >= 2 && ne11_mm <= 8;
    cl_kernel kernel = use_narrow_n ? backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm_n8 : backend_ctx->mul_mat.kernel_mul_mm_f16_f32_l4_lm;
    int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    // The kernels step src0 batches by (i03*ne02 + i02)*batch_stride_a; the stride of
    // a size-1 dim is arbitrary, so with ne02 == 1 take it from ne03.
    const cl_ulong nb02_a = (ne02 == 1 && ne03 > 1) ? nb03 : nb02;
    const bool src0_in_place = ggml_is_contiguous(src0) ||
        (mm_verify && nb00 == sizeof(ggml_fp16_t) && nb01 % 8 == 0 && nb02_a % 8 == 0 &&
         (ne03 == 1 || nb03 == nb02_a*(cl_ulong)ne02) &&
         nb02_a/2*(cl_ulong)ne02*(cl_ulong)ne03 + nb01/2*(cl_ulong)ne01 < (cl_ulong)INT_MAX);

    int stride_a       = src0_in_place ? (int)(nb01/2)   : ne00;
    int batch_stride_a = src0_in_place ? (int)(nb02_a/2) : ne00*ne01;
    int batch_stride_b = ne10*ne11_mm;
    int batch_stride_d = ne0*ne11_mm;

    cl_mem mem_src0 = extra0->data_device;
    cl_mem mem_src1 = extra1->data_device;

    cl_ulong nb00_cont = nb00;
    cl_ulong nb01_cont = nb01;
    cl_ulong nb02_cont = nb02;
    cl_ulong nb03_cont = nb03;

    cl_ulong nb10_cont = nb10;
    cl_ulong nb11_cont = nb11;
    cl_ulong nb12_cont = nb12;
    cl_ulong nb13_cont = nb13;

    cl_ulong offset0_cont = offset0;
    cl_ulong offset1_cont = offset1;

    if (!src0_in_place) {
        backend_ctx->prealloc_src0.allocate(backend_ctx->context, ggml_nbytes(src0));
        ggml_cl_copy_to_contiguous(backend, src0, backend_ctx->prealloc_src0.buffer,
            nb00_cont, nb01_cont, nb02_cont, nb03_cont);
        mem_src0 = backend_ctx->prealloc_src0.buffer;
        offset0_cont = 0;
    }

    if (!ggml_is_contiguous(src1)) {
        backend_ctx->prealloc_src1.allocate(backend_ctx->context, ggml_nbytes(src1));
        ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1.buffer,
                nb10_cont, nb11_cont, nb12_cont, nb13_cont);
        mem_src1 = backend_ctx->prealloc_src1.buffer;
        offset1_cont = 0;
    }

    const auto & mm = backend_ctx->mul_mat;
    const bool use_skinny = mm_verify && !use_narrow_n &&
        ne11_mm > 8 && ne11_mm <= mm.mm_skinny_bn_max &&
        mm.kernel_mul_mm_f16_f32_skinny != nullptr &&
        ne00 % 8 == 0 && ne10 % 4 == 0 && offset1_cont % 16 == 0;
    if (use_skinny) {
        kernel = mm.kernel_mul_mm_f16_f32_skinny;
        nth0   = mm.mm_skinny_kl * mm.mm_skinny_cr * CEIL_DIV(ne11_mm, mm.mm_skinny_tc);
    }

    // BN=8/TN=1 keeps 128 threads for small batches, including attention KQ/KQV.
    const int bn = use_narrow_n ? 8 : 64;
    const int bm = use_skinny ? mm.mm_skinny_cr * mm.mm_skinny_tr : 64;
    const int n_col_tiles = use_skinny ? 1 : CEIL_DIV(ne11_mm, bn);
    const size_t n_wg = (size_t)CEIL_DIV(ne01, bm) * (size_t)n_col_tiles * (size_t)ne12_mm*ne13;

    // Split K into slices dispatched as extra batches when the grid is small,
    // then fold the partial sums. The slice length is a multiple of the K step.
    const int splitk_wgs = 64;
    int nsplit = 1;
    int kslice = ne00;
    const int k_step      = use_skinny ? 8 * mm.mm_skinny_kl : 16;
    const int k_min       = use_skinny ? 256 : 512;
    const int k_slice_min = use_skinny ? 128 : 256;
    if (mm_verify && n_wg < (size_t)splitk_wgs && ne00 >= k_min &&
        ggml_is_contiguous(dst) && ggml_nelements(dst) % 4 == 0 && offsetd % 16 == 0 &&
        mm.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce != nullptr) {
        int want = (int)CEIL_DIV((size_t)splitk_wgs, n_wg);
        if (want > ne00 / k_slice_min) {
            want = ne00 / k_slice_min;
        }
        if (want > 1) {
            kslice = CEIL_DIV(CEIL_DIV(ne00, want), k_step) * k_step;
            nsplit = CEIL_DIV(ne00, kslice);
        }
    }
    const bool use_splitk = nsplit > 1;

    cl_mem   mem_dst    = extrad->data_device;
    cl_ulong offsetd_mm = offsetd;
    if (use_splitk) {
        backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context, (size_t)nsplit * ggml_nbytes(dst));
        mem_dst    = backend_ctx->prealloc_splitk_partial.buffer;
        offsetd_mm = 0;
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &mem_src0));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0_cont));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &mem_src1));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1_cont));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &mem_dst));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd_mm));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11_mm));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12_mm));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &stride_a));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2_mm));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &nsplit));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &kslice));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, bm)*nth0), (size_t)n_col_tiles, (size_t)ne12_mm*ne13*nsplit};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    if (use_splitk) {
        cl_kernel rk = mm.kernel_mul_mm_f16_f32_l4_lm_splitk_reduce;
        const int tot4 = (int)(ggml_nelements(dst) / 4);
        CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
        CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(rk, 3, sizeof(int),      &tot4));
        CL_CHECK(clSetKernelArg(rk, 4, sizeof(int),      &nsplit));
        size_t r_global[] = {(size_t)CEIL_DIV(tot4, 64) * 64};
        size_t r_local[]  = {64};
        backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
    }
    return true;
}

static void ggml_cl_mul_mat_f16_f32_tiled(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int M = src0->ne[1];
    const int N = src1->ne[1];
    const int K = src0->ne[0];

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tiled;

    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(int),      &N));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_ulong), &offsetd));

    // Tiling parameters. These need to be tuned for optimal performance.
    // They must match the #defines in the kernel mul_mat_f16_f32.cl.
    //
    // OPWM / OPWN: Output tile size per Work-Group. A work-group computes a tile of size OPWM x OPWN.
    // TPWM / TPWN: Threads per Work-group. This is the work-group size.
    // OPTM / OPTN: Output elements per Thread. Each thread computes OPTM x OPTN elements.
    //
    // The following relationships must hold:
    //   OPWM = TPWM * OPTM
    //   OPWN = TPWN * OPTN
    //
    const int OPWM = 64;
    const int OPWN = 64;
    const int TPWM = 16;
    const int TPWN = 8;

    size_t local_work_size[2] = { TPWM, TPWN };
    size_t global_work_size[2] = {
        (size_t) ((M + OPWM - 1) / OPWM) * TPWM,
        (size_t) ((N + OPWN - 1) / OPWN) * TPWN,
    };

    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size, local_work_size, dst);
}

static bool ggml_cl_mm_q1_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl_q1_0 * extra0 = (ggml_tensor_extra_cl_q1_0 *) src0->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q1_0_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q2_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q2_0 * extra0_q2_0 = (ggml_tensor_extra_cl_q2_0 *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_q2_0_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_q2_0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_q2_0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq3_s_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq3_s * extra0_iq3_s = (ggml_tensor_extra_cl_iq3_s *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq3_s_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq3_s->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq3_s->sg));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq3_s->qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0_iq3_s->sc));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra0_iq3_s->d));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq3_xxs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq3_xxs * extra0_iq3_xxs = (ggml_tensor_extra_cl_iq3_xxs *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq3_xxs_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq3_xxs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq3_xxs->sas));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq3_xxs->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq4_xs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq4_xs * extra0_iq4_xs = (ggml_tensor_extra_cl_iq4_xs *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq4_xs_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq4_xs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq4_xs->sl));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq4_xs->sh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0_iq4_xs->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq1_m_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq1_m * extra0_iq1_m = (ggml_tensor_extra_cl_iq1_m *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq1_m_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq1_m->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq1_m->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq1_m->sc));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq1_s_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq1_s * extra0_iq1_s = (ggml_tensor_extra_cl_iq1_s *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq1_s_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq1_s->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq1_s->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq1_s->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq2_s_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq2_s * extra0_iq2_s = (ggml_tensor_extra_cl_iq2_s *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq2_s_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq2_s->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq2_s->sg));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq2_s->qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0_iq2_s->sc));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra0_iq2_s->d));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq2_xs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq2_xs * extra0_iq2_xs = (ggml_tensor_extra_cl_iq2_xs *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq2_xs_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq2_xs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq2_xs->sc));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq2_xs->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq2_xxs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq2_xxs * extra0_iq2_xxs = (ggml_tensor_extra_cl_iq2_xxs *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = nullptr;
    int nth0 = 0;
if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mm_iq2_xxs_f32_l4_lm;
    nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;
    offset0 = src0->view_offs;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq2_xxs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq2_xxs->sas));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq2_xxs->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne10));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}


#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// K split for the generic q4_0/q4_1/q8_0 GEMM on a narrow output: a weight the Adreno layout
// declines (260 x 8192 hc_*_down_inject in Qwen4) gets few workgroups, each over all of K.
// Each K chunk runs as one batch of the same kernel into the split-K scratch, then the chunks
// are summed. a = index of the dst argument; the l4_lm argument layout follows it.
// GGML_OPENCL_LM_KSPLIT: 0/1 = off, N = force N chunks.
static bool ggml_cl_lm_splitk(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, int a, int nth0,
                              int ne00, int ne01, int ne10, int ne11, int ne02, int ne12, int ne13,
                              ggml_tensor_extra_cl * extrad, cl_ulong offsetd, ggml_tensor * dst) {
    static const char * ks_env = getenv("GGML_OPENCL_LM_KSPLIT");
    static const int    env    = ks_env ? atoi(ks_env) : -1;
    if (env == 0 || env == 1) {
        return false;
    }
    if (ne02 != 1 || ne12 != 1 || ne13 != 1 || !backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32) {
        return false;
    }
    if (!ggml_is_contiguous(dst) || dst->ne[0] != ne01) {
        return false;
    }
    const int base = (int)(CEIL_DIV(ne01, 64) * CEIL_DIV(ne11, 64));
    int s = 1;
    if (env > 1) {
        s = env;
        if (ne00 % (32 * s) != 0) {
            return false;
        }
    } else {
        if (base >= 64) {
            return false;
        }
        while (base * s * 2 <= 384 && ne00 % (32 * s * 2) == 0 && ne00 / (s * 2) >= 1024) {
            s *= 2;
        }
    }
    if (s < 2) {
        return false;
    }

    const size_t mn = (size_t)ne01 * (size_t)ne11;
    backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context, (size_t)s * mn * sizeof(float));

    const int      kc   = ne00 / s;
    const int      bsd  = (int)mn;
    const int      one  = 1;
    const cl_ulong zero = 0;
    CL_CHECK(clSetKernelArg(kernel, a +  0, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
    CL_CHECK(clSetKernelArg(kernel, a +  1, sizeof(cl_ulong), &zero));
    CL_CHECK(clSetKernelArg(kernel, a +  2, sizeof(int),      &kc));   // ne00: K of one chunk
    CL_CHECK(clSetKernelArg(kernel, a +  6, sizeof(int),      &s));    // ne12: one batch per chunk
    CL_CHECK(clSetKernelArg(kernel, a +  7, sizeof(int),      &ne10)); // stride_a: full row
    CL_CHECK(clSetKernelArg(kernel, a +  8, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, a + 10, sizeof(int),      &kc));   // batch_stride_a: chunk offset
    CL_CHECK(clSetKernelArg(kernel, a + 11, sizeof(int),      &kc));   // batch_stride_b
    CL_CHECK(clSetKernelArg(kernel, a + 12, sizeof(int),      &bsd));  // batch_stride_d
    CL_CHECK(clSetKernelArg(kernel, a + 13, sizeof(int),      &one));  // r2
    CL_CHECK(clSetKernelArg(kernel, a + 14, sizeof(int),      &one));  // r3
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)s};
    size_t local_work_size[]  = {(size_t)nth0, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    cl_kernel rk = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
    const int nr = (int)mn;
    CL_CHECK(clSetKernelArg(rk, 0, sizeof(cl_mem),   &backend_ctx->prealloc_splitk_partial.buffer));
    CL_CHECK(clSetKernelArg(rk, 1, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(rk, 2, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(rk, 3, sizeof(int),      &nr));
    CL_CHECK(clSetKernelArg(rk, 4, sizeof(int),      &s));
    size_t r_global[1] = { CEIL_DIV(mn, (size_t)64) * 64 };
    size_t r_local[1]  = { 64 };
    backend_ctx->enqueue_ndrange_kernel(rk, 1, r_global, r_local, dst);
    return true;
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

static bool ggml_cl_mm_q4_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_0 * extra0 = (ggml_tensor_extra_cl_q4_0 *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_0_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ggml_cl_lm_splitk(backend_ctx, kernel, 4, nth0, ne00, ne01, ne10, ne11, ne02, ne12, ne13, extrad, offsetd, dst)) {
        return true;
    }
#endif
    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q4_1_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_1 * extra0 = (ggml_tensor_extra_cl_q4_1 *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_1_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->m));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r3));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ggml_cl_lm_splitk(backend_ctx, kernel, 5, nth0, ne00, ne01, ne10, ne11, ne02, ne12, ne13, extrad, offsetd, dst)) {
        return true;
    }
#endif
    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q5_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q5_0 * extra0 = (ggml_tensor_extra_cl_q5_0 *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q5_0_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q5_1_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q5_1 * extra0 = (ggml_tensor_extra_cl_q5_1 *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q5_1_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0->m));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// A q8_0 weight the Adreno layout declines for rows not a multiple of 64 (260 x 8192 in Qwen4)
// runs the generic GEMM. Where the q8_0 coopmat GEMM exists (the 850), rewrite the weight per call
// into its layout padded to 64 rows, run it into a scratch and copy out without the padding.
// GGML_OPENCL_Q8_FLAT_COOPMAT=0 turns it off.
static bool ggml_cl_mm_q8_0_flat_coopmat(ggml_backend_opencl_context * backend_ctx,
                                         const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                         const ggml_tensor_extra_cl_q8_0 * extra0) {
    static const char * env = getenv("GGML_OPENCL_Q8_FLAT_COOPMAT");
    if ((env && atoi(env) == 0) ||
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat == nullptr ||
        backend_ctx->mul_mat.kernel_pack_b_f16_coopmat == nullptr ||
        backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad == nullptr) {
        return false;
    }
    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int N = src1->ne[1];
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        N < 64 || K % 256 != 0 || !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
        !ggml_is_contiguous(dst) || dst->ne[0] != M) {
        return false;
    }
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int Mp      = (int)CEIL_DIV(M, 64) * 64;
    const int n_tiles = (int)CEIL_DIV(N, 64);
    cl_context context = backend_ctx->context;

    backend_ctx->prealloc_moe_qa.allocate(context, (size_t)Mp * K);
    backend_ctx->prealloc_moe_da.allocate(context, (size_t)Mp * (K / 32) * sizeof(cl_half));
    cl_mem qn = backend_ctx->prealloc_moe_qa.buffer;
    cl_mem dn = backend_ctx->prealloc_moe_da.buffer;
    {
        cl_kernel k = backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad;
        CL_CHECK(clSetKernelArg(k, 0, sizeof(cl_mem), &extra0->q));
        CL_CHECK(clSetKernelArg(k, 1, sizeof(cl_mem), &qn));
        CL_CHECK(clSetKernelArg(k, 2, sizeof(int),    &K));
        CL_CHECK(clSetKernelArg(k, 3, sizeof(int),    &M));
        CL_CHECK(clSetKernelArg(k, 4, sizeof(int),    &Mp));
        size_t lws[2] = { 64, 4 };
        size_t gws[2] = { (size_t)Mp, (size_t)(K / 4 / 64) * 4 };
        backend_ctx->enqueue_ndrange_kernel(k, 2, gws, lws, dst);

        cl_kernel kd = backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad_d;
        CL_CHECK(clSetKernelArg(kd, 0, sizeof(cl_mem), &extra0->d));
        CL_CHECK(clSetKernelArg(kd, 1, sizeof(cl_mem), &dn));
        CL_CHECK(clSetKernelArg(kd, 2, sizeof(int),    &K));
        CL_CHECK(clSetKernelArg(kd, 3, sizeof(int),    &M));
        CL_CHECK(clSetKernelArg(kd, 4, sizeof(int),    &Mp));
        size_t lwd[2] = { 64, 1 };
        size_t gwd[2] = { (size_t)Mp, (size_t)(K / 32) };
        backend_ctx->enqueue_ndrange_kernel(kd, 2, gwd, lwd, dst);
    }

    backend_ctx->prealloc_act_trans.allocate(context, (size_t)n_tiles * 64 * K * sizeof(cl_half));
    {
        cl_kernel pk = backend_ctx->mul_mat.kernel_pack_b_f16_coopmat;
        CL_CHECK(clSetKernelArg(pk, 0, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(pk, 1, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(pk, 2, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
        CL_CHECK(clSetKernelArg(pk, 3, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(pk, 4, sizeof(int),      &N));
        size_t p_local[2]  = { 64, 4 };
        size_t p_global[2] = { (size_t)n_tiles * 64, (size_t)CEIL_DIV(K, 64) * 4 };
        backend_ctx->enqueue_ndrange_kernel(pk, 2, p_global, p_local, dst);
    }

    backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)Mp * N * sizeof(float));
    cl_mem cs = backend_ctx->prealloc_splitk_partial.buffer;
    {
        cl_kernel kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat;
        const cl_ulong zero = 0;
        cl_uint ka = 0;
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &qn));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &dn));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &cs));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &zero));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &Mp));
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &N));
        size_t c_local[3]  = { 64, 1, 4 };
        size_t c_global[3] = { 64, (size_t)(Mp / 64), (size_t)CEIL_DIV(n_tiles, 4) * 4 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, c_global, c_local, dst);
    }
    {
        cl_kernel kc = backend_ctx->mul_mat.kernel_copy_rows_unpad_f32;
        CL_CHECK(clSetKernelArg(kc, 0, sizeof(cl_mem),   &cs));
        CL_CHECK(clSetKernelArg(kc, 1, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kc, 2, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kc, 3, sizeof(int),      &M));
        CL_CHECK(clSetKernelArg(kc, 4, sizeof(int),      &Mp));
        CL_CHECK(clSetKernelArg(kc, 5, sizeof(int),      &N));
        size_t lc[2] = { 64, 1 };
        size_t gc[2] = { (size_t)CEIL_DIV(M, 64) * 64, (size_t)N };
        backend_ctx->enqueue_ndrange_kernel(kc, 2, gc, lc, dst);
    }
    return true;
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

static bool ggml_cl_mm_q8_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q8_0 * extra0 = (ggml_tensor_extra_cl_q8_0 *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ggml_cl_mm_q8_0_flat_coopmat(backend_ctx, src0, src1, dst, extra0)) {
        return true;
    }
#endif

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q8_0_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ggml_cl_lm_splitk(backend_ctx, kernel, 4, nth0, ne00, ne01, ne10, ne11, ne02, ne12, ne13, extrad, offsetd, dst)) {
        return true;
    }
#endif
    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_iq4_nl_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq4_nl * extra0 = (ggml_tensor_extra_cl_iq4_nl *) soa0_src->extra;
    ggml_tensor_extra_cl *        extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *        extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_iq4_nl_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q2_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q2_K * extra0 = (ggml_tensor_extra_cl_q2_K *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q2_k_f32_l4_lm;
    const int nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->dm));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q3_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q3_K * extra0 = (ggml_tensor_extra_cl_q3_K *) soa0_src->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q3_k_f32_l4_lm;
    const int nth0 = (backend_ctx->gpu_family == GPU_FAMILY::INTEL) ? 64 : 128;
    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->hm));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &r3));

    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)CEIL_DIV(ne11, 64), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q4_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_K * extra0 = (ggml_tensor_extra_cl_q4_K *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q4_k_f32_l4_lm;
    // (BM*BN)/(TM*TN): Intel uses an 8x8 microtile (WG=64), others 4x8 (WG=128)
    const int nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128;

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->s));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0->dm));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q5_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q5_K * extra0 = (ggml_tensor_extra_cl_q5_K *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q5_k_f32_l4_lm;
    const int nth0 = (backend_ctx->gpu_family == INTEL) ? 64 : 128; // Intel 8x8 microtile

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->s));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0->dm));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static bool ggml_cl_mm_q6_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_LOCALS(int, ne0, src0, ne);
    GGML_TENSOR_LOCALS(int, ne1, src1, ne);
    GGML_TENSOR_LOCALS(int, ne,  dst,  ne);

    if (ne11 < 32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1)) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q6_K * extra0 = (ggml_tensor_extra_cl_q6_K *) soa0_src->extra;
    ggml_tensor_extra_cl *      extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl *      extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_q6_k_f32_l4_lm;
    const int nth0 = 128; // calculated as (BM*BN)/(TM*TN)

    int batch_stride_a = ne00*ne01;
    int batch_stride_b = ne10*ne11;
    int batch_stride_d = ne0*ne1;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->ql));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->s));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10)); // stride_a
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne10)); // stride_b
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne01)); // stride_d
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &batch_stride_a));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &batch_stride_b));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &batch_stride_d));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));

    // 64 is block tile size BM and BN - change here when BM and BN in the kernel are changed.
    size_t global_work_size[] = {(size_t)(CEIL_DIV(ne01, 64)*nth0), (size_t)(CEIL_DIV(ne11, 64)), (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, 1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    return true;
}

static void ggml_cl_mv_f32_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool f32_use_mv) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int nrows = 1;
    cl_kernel kernel;

    //GGML_ASSERT(ne02 == ne12);
    kernel = backend_ctx->mul_mat.kernel_mul_mat_f32_f32;
    nrows = 4;
    if (f32_use_mv && ne11 > 1 && backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 != nullptr) {
        kernel = backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2;
    }

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 32;
        nth1 = 1;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &r3));

    int64_t ny = (ne11 + nrows - 1)/nrows;
    int64_t nx = kernel == backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 ? CEIL_DIV(ne01, 2) : ne01;

    size_t global_work_size[] = {(size_t)nx*nth0, (size_t)ny*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_f16_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int nrows = 1;
    cl_kernel kernel;
    bool use_f16_mrow = false;

    //GGML_ASSERT(ne02 == ne12);
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 32;
        nth1 = 1;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    // heuristic for packing more work for Adreno
    const bool adreno_use_lane_split =
        backend_ctx->gpu_family == ADRENO &&
        ne11 == 1 &&
        ne01 >= 8 &&
        ne00 % 4 == 0 &&
        r3 == 1 && r2 >= 1 && r2 <= 8 &&
        (ne12 % r2) == 0;

    if (ne11 * ne12 < 4) {
        // Decode (single token): the legacy _1row runs one 64-lane
        // subgroup per WG (one output row), under-utilizing BW. Route the
        // wide f16 weight matmuls (attn proj + lm_head) to the multi-row
        // variant: MROW rows per WG -> more loads in flight + activation
        // staged once in __local. ne00<=8192 bounds the LDS. The mrow WG
        // is 64 x MROW = 1024 work-items (> Intel's 512 max) and reduces
        // within a 64-wide subgroup, so skip on Intel.
        if (backend_ctx->f16_mrow && backend_ctx->gpu_family != INTEL &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow != nullptr &&
            ne00 >= 128 && ne01 >= 8 && ne00 % 4 == 0 && ne00 <= 8192) {
            // The register-blocked / half8 variants cast the src0 row pointer to
            // half4 / half8 (8- and 16-byte loads) with no scalar fallback inside
            // the kernel. ne00 % 4 == 0 constrains the element count per row, NOT
            // the byte stride between rows: a permuted or strided src0 (or a view
            // at an odd offset) can leave nb01/nb02/nb03 unaligned. Only take them
            // when every row this dispatch touches is aligned; the base mrow kernel
            // re-checks per row and falls back to its scalar loop.
            const cl_ulong row_addr_bits = offset0 | nb01 | nb02 | nb03;
            const bool aligned8  = (row_addr_bits & 7)  == 0;
            const bool aligned16 = (row_addr_bits & 15) == 0;

            // Register-blocked variants: each subgroup does RPT rows (more
            // weight loads in flight per lane). 8/16 use half8 (128-bit)
            // loads, gated on ne00 % 8 == 0.
            const int rpt = backend_ctx->f16_mrow_rpt;
            if (rpt == 16 && ne00 % 8 == 0 && aligned16 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2 != nullptr) {
                kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8r2;
            } else if (rpt == 8 && ne00 % 8 == 0 && aligned16 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8 != nullptr) {
                kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_h8;
            } else if (rpt == 4 && aligned8 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4 != nullptr) {
                kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r4;
            } else if (rpt == 2 && aligned8 && backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2 != nullptr) {
                kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow_r2;
            } else {
                kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_mrow;
            }
            use_f16_mrow = true;
        } else {
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_1row;
        }
    } else if (adreno_use_lane_split && ne00 >= 64 && ne00 <= 128) {
        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_lq;
        nrows  = 1;
    } else if (adreno_use_lane_split && r2 >= 2 && ne00 > 128 && ne00 <= 256) {
        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_ls;
        nrows  = 1;
    } else if (ne00 >= 128 && ne01 >= 8 && ne00%4 == 0) {
        // multi-output decode variants when Q is a single row
        static const char * mm_force_l4_env = getenv("GGML_OPENCL_MM_F16_FORCE_L4");
        static const bool mm_force_l4_on = (mm_force_l4_env != nullptr && mm_force_l4_env[0] != '0');
        const bool can_multi_out = !mm_force_l4_on && ne11 == 1 && ne01 >= 64 && ne01 % 8 == 0;
        // paired-K-row variant that doubles per-wave-cycle
        static const char * mm_kq_pair_env = getenv("GGML_OPENCL_MM_KQ_PAIR");
        static const bool mm_kq_pair_on = (mm_kq_pair_env != nullptr && mm_kq_pair_env[0] != '0');
        // GQA-coalesced variant that reads each K-row once and
        // emits gqa_ratio outputs
        static const char * mm_kq_gqa_env = getenv("GGML_OPENCL_MM_KQ_GQA");
        static const bool mm_kq_gqa_on = (mm_kq_gqa_env != nullptr && mm_kq_gqa_env[0] != '0');
        // GQA-coalesced KQV variant (DK=128/r2=8/r3=1) that reads
        // each V slab once per K-head and emits all r2 Q-heads
        static const char * mm_kqv_gqa_env = getenv("GGML_OPENCL_MM_KQV_GQA");
        static const bool mm_kqv_gqa_on = (mm_kqv_gqa_env != nullptr && mm_kqv_gqa_env[0] != '0');
        if (can_multi_out && (ne01 % 16) == 0 && ne00 == 128 && r2 == 8 && r3 == 1 && mm_kq_gqa_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4 != nullptr) {
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4;
            nrows = 1;
        } else if (can_multi_out && ne00 <= 256 && mm_kq_pair_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair != nullptr) {
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair;
            nrows = 1;
        } else if (can_multi_out && ne00 <= 256 &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 != nullptr) {
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8;
            nrows = 1;
        } else if (can_multi_out && ne01 == 128 && r2 == 8 && r3 == 1 && mm_kqv_gqa_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa != nullptr) {
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa;
            nrows = 1;
        } else if (can_multi_out &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8 != nullptr) {
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8;
            nrows = 1;
        } else if (ne11 == 1) {
            // Decode shapes that don't satisfy the x8/y8 row
            // constraints (ne01 < 64 or ne01 % 8 != 0) fall back to
            // upstream's 4-output _dr kernel.
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr;
            nrows  = 1; // not used by this kernel
        } else {
            kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4;
            nrows = ne11;
        }
    } else {
        kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32;
        nrows = 4;
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &r3));
    if (use_f16_mrow) {
        const int MROW = 16; // must match MROW in mul_mv_f16_f32_mrow.cl
        // rows-per-subgroup multiplier for the selected variant:
        //   1/2/4 -> half4 register blocking; 8 -> half8(1 row); 16 -> half8(2 rows)
        const int rpt = backend_ctx->f16_mrow_rpt;
        int rmul;
        if (rpt == 16) {
            rmul = (ne00 % 8 == 0) ? 2 : 1;
        } else if (rpt == 8) {
            rmul = 1;
        } else {
            rmul = rpt; // 1,2,4
        }

        const int rows_per_wg = MROW * rmul;
        // __local activation buffer: ne00 floats, rounded up for float4 access
        CL_CHECK(clSetKernelArg(kernel, 24, sizeof(float) * ((ne00 + 3) / 4 * 4), nullptr));
        size_t mrow_global[] = { (size_t)((ne01 + rows_per_wg - 1) / rows_per_wg) * 64, (size_t)ne11 * MROW, (size_t)ne12 * ne13 };
        size_t mrow_local[]  = { 64, (size_t)MROW, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, mrow_global, mrow_local, dst);
        return;
    }

    if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8 ||
               kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_pair ||
               kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8) {
        // multi-output decode variants: each WG processes 8 outputs along ne01, ne11 == 1
        const int64_t n_wg_x = ne01 / 8;
        size_t global_work_size[] = {(size_t)n_wg_x*nth0, (size_t)nth1, (size_t)ne12*ne13};
        size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4) {
        // GQA-coalesced KQ: one WG per K-head emits N_K_ROWS_GQA=16 K-rows * r2 Q-heads
        const int64_t n_wg_x = ne01 / 16;
        size_t global_work_size[] = {(size_t)n_wg_x*nth0, (size_t)nth1, (size_t)ne02*ne13};
        size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa) {
        // GQA-coalesced KQV: one WG per K-head emits 8 DV-rows * r2 Q-heads
        const int64_t n_wg_x = ne01 / 8;
        size_t global_work_size[] = {(size_t)n_wg_x*nth0, (size_t)nth1, (size_t)ne02*ne13};
        size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
    } else {
        if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr) {
            const int NDST_DR = 4;
            size_t global_work_size[] = {(size_t)CEIL_DIV(ne01, NDST_DR)*nth0, (size_t)nth1, (size_t)ne12*ne13};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_ls) {
            size_t global_work_size[] = {(size_t)CEIL_DIV(ne01, 2)*nth0, (size_t)nth1, (size_t)ne02*ne03};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else if (kernel == backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_dr_lq) {
            size_t global_work_size[] = {(size_t)CEIL_DIV(ne01, 4)*nth0, (size_t)nth1, (size_t)ne02*ne03};
            size_t local_work_size[]  = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        } else {
            int64_t ny = (ne11 + nrows - 1)/nrows;

            size_t global_work_size[] = {(size_t)ne01*nth0, (size_t)ny*nth1, (size_t)ne12*ne13};
            size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        }
    }

}

static void ggml_cl_mv_f16_f16(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int nrows = 4;
    cl_kernel kernel;

    //GGML_ASSERT(ne02 == ne12);
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 32;
        nth1 = 1;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f16;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb10));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 23, sizeof(int),      &r3));

    int64_t ny = (ne11 + nrows - 1)/nrows;

    size_t global_work_size[] = {(size_t)ne01*nth0, (size_t)ny*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q1_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl_q1_0 * extra0_q1_0 = (ggml_tensor_extra_cl_q1_0 *) src0->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32_flat;

    // nth0 - subgroup size
    // nth1 - number of subgroups per workgroup
    // ndst - number of output values per workgroup = output per subgroup * number of subgroups
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = nth1*4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = nth1*4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q1_0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q1_0_f32;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = nth1*4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = nth1*4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q2_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q2_0 * extra0_q2_0 = (ggml_tensor_extra_cl_q2_0 *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_q2_0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_q2_0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q2_0_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq3_xxs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq3_xxs * extra0_iq3_xxs = (ggml_tensor_extra_cl_iq3_xxs *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq3_xxs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq3_xxs->sas));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq3_xxs->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq4_xs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq4_xs * extra0_iq4_xs = (ggml_tensor_extra_cl_iq4_xs *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq4_xs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq4_xs->sl));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq4_xs->sh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0_iq4_xs->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq3_s_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq3_s * extra0_iq3_s = (ggml_tensor_extra_cl_iq3_s *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq3_s->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq3_s->sg));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq3_s->qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0_iq3_s->sc));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra0_iq3_s->d));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq1_m_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq1_m * extra0_iq1_m = (ggml_tensor_extra_cl_iq1_m *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq1_m->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq1_m->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq1_m->sc));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq1_s_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq1_s * extra0_iq1_s = (ggml_tensor_extra_cl_iq1_s *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq1_s->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq1_s->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq1_s->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_s_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq2_s_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq2_s * extra0_iq2_s = (ggml_tensor_extra_cl_iq2_s *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq2_s->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq2_s->sg));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq2_s->qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0_iq2_s->sc));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra0_iq2_s->d));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 22, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq2_xs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq2_xs * extra0_iq2_xs = (ggml_tensor_extra_cl_iq2_xs *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq2_xs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq2_xs->sc));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq2_xs->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq2_xxs_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq2_xxs * extra0_iq2_xxs = (ggml_tensor_extra_cl_iq2_xxs *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;
if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32_flat;
    offset0 = src0->view_offs;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0_iq2_xxs->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0_iq2_xxs->sas));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0_iq2_xxs->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong),  &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),  &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong),  &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),  &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),       &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),  &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong),  &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong),  &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),       &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),       &ne1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),       &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),       &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q
    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}


static void ggml_cl_mv_q4_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

    // This should have been satisfied.
    GGML_ASSERT(ne11 == ne1);
    GGML_ASSERT(ne01 == ne0);

#ifdef GGML_OPENCL_SOA_Q
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;

        kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_8x_flat;
        ndst = 8;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;

        kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_8x_flat;
        ndst =8;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#else // GGML_OPENCL_SOA_Q
    if (backend_ctx->gpu_family == INTEL) {
        // Use 1D local size. Each workgroup is a SIMD group. Each SIMD
        // group produces N_DST (4 for Q4_0 kernel) values in the result.
        // The number of workgroups on dim 0 (the leading dimension) is
        // the nearest multiple of 4 that covers ne0 (equals ne01).
        nth0 = 16;
        nth1 = 1;

        kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;

        kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_v;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q4_1_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_1 * extra0_q4_1 = (ggml_tensor_extra_cl_q4_1 *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32_flat;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_1->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_1->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q4_1->m));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r3));
#else
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_1_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q5_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q5_0 * extra0_q5_0 = (ggml_tensor_extra_cl_q5_0 *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32_flat;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_0->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r3));
#else
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_0_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q5_1_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q5_1 * extra0_q5_1 = (ggml_tensor_extra_cl_q5_1 *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32_flat;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_1->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_1->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_1->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_1->m));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r3));
#else
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_1_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q8_0_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q8_0 * extra0_q8_0 = (ggml_tensor_extra_cl_q8_0 *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32_flat;

    // nth0 - subgroup size
    // nth1 - number of subgroups per workgroup
    // ndst - number of output values per workgroup = output per subgroup * number of subgroups
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = nth1*4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = nth1*4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q8_0->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q8_0_f32;

    // nth0 - subgroup size
    // nth1 - number of subgroups per workgroup
    // ndst - number of output values per workgroup = output per subgroup * number of subgroups
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = nth1*4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = nth1*4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_iq4_nl_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_iq4_nl * extra0_iq4_nl = (ggml_tensor_extra_cl_iq4_nl *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32_flat;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 8;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 8;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_iq4_nl->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_iq4_nl->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_nl_f32;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    // Each subgroup produces N_DST values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q2_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q2_K * extra0_q2_K = (ggml_tensor_extra_cl_q2_K *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q2_K_f32_flat;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q2_K->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q2_K->sc));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q2_K->dm));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q2_K_f32;

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif

    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q3_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q3_K * extra0_q3_K = (ggml_tensor_extra_cl_q3_K *) soa0_src->extra;
    cl_ulong offset0 = src0->view_offs;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);
    int r2 = ne12/ne02;
    int r3 = ne13/ne03;
    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 2;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 2;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q3_K_f32_flat;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q3_K->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q3_K->hm));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q3_K->sc));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q3_K->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q3_K_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q4_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_K * extra0_q4_K = (ggml_tensor_extra_cl_q4_K *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 16; // 8->16 rows per subgroup - matches N_DST in mul_mv_q4_k_f32_flat.cl (32 spills)
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = 16;
        // weights of up to GGML_OPENCL_Q4K_NDST4_MAX_ROWS rows (default 512) take the N_DST=4 build
        static const int ndst4_max_rows = []{
            const char * e = getenv("GGML_OPENCL_Q4K_NDST4_MAX_ROWS");
            return (e && e[0]) ? atoi(e) : 512;
        }();
        if (ne01 <= ndst4_max_rows && backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4 != nullptr) {
            kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32_flat_ndst4;
            ndst = 4;
        }
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_K->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_K->s));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q4_K->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q4_K->dm));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q4_K_f32;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),     &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),        &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),     &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),        &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),     &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),        &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),        &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),        &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong),   &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong),   &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong),   &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),        &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong),   &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong),   &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong),   &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),        &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),        &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),        &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),        &r3));
#endif // GGML_OPENCL_SOA_Q

    size_t global_work_size[] = {(size_t)(ne01+ndst*nth1-1)/(ndst*nth1)*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q5_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q5_K * extra0_q5_K = (ggml_tensor_extra_cl_q5_K *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
        kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32_flat;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 8; // 4->8 rows per subgroup (2x activation reuse)
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = 16;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_K->q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_K->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_K->s));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_K->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0_q5_K->dm));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 19, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 20, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 21, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q5_K_f32;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 1;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 1;
        ndst = 4;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(int),      &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),      &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    size_t global_work_size[] = {(size_t)(ne01+ndst*nth1-1)/(ndst*nth1)*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_q6_k_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32_flat;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = 4;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = 16;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q6_K->ql));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q6_K->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q6_K->s));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q6_K->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r3));
    // The optimizer-barrier arg exists only in the ADRENO_OLD_COMPILER build of
    // this kernel; conformant compilers get the original 17-arg signature.
    if (backend_ctx->q6_k_flat_old_compiler) {
        cl_uchar q6k_mask = 0xFF;   // never 0xFE in prod; see the kernel note
        CL_CHECK(clSetKernelArg(kernel, 17, sizeof(cl_uchar), &q6k_mask));
    }
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_q6_K_f32;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = 1;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = 1;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
#endif // GGML_OPENCL_SOA_Q

    size_t global_work_size[] = {(size_t)(ne01+ndst*nth1-1)/(ndst*nth1)*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

static void ggml_cl_mv_mxfp4_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

#ifndef GGML_OPENCL_SOA_Q
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
#endif

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_mxfp4 * extra0_mxfp4 = (ggml_tensor_extra_cl_mxfp4 *) soa0_src->extra;
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    cl_kernel kernel;

#ifdef GGML_OPENCL_SOA_Q
    kernel = backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32_flat;

    cl_mem q;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = nth1*2;

        q = extra0_mxfp4->q;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = nth1*2;

        q = extra0_mxfp4->q_img;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_mxfp4->e));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r3));
#else
    kernel = backend_ctx->mul_mat.kernel_mul_mv_mxfp4_f32;

    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
        nth1 = 2;
        ndst = nth1*2;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
        nth1 = 2;
        ndst = nth1*2;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r3));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(float)*nth0,nullptr));
#endif

    // Each SIMD group produces N_DST values in the result. Assuming each
    // workgroup has N_SIMDGROUP SIMD groups, then each workgroup will
    // produce N_DST*N_SIMDGROUP values in the result.
    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

bool ggml_cl_mul_mat_can_use_fwht(const ggml_backend_opencl_context * backend_ctx, const ggml_tensor * op) {
    const ggml_tensor * a = op->src[0];
    const ggml_tensor * b = op->src[1];
    const int64_t n = a->ne[0];

    return ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD &&
           a->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 &&
           (b->type == GGML_TYPE_F32 || b->type == GGML_TYPE_F16) &&
           n >= 2 && n <= std::numeric_limits<int>::max() && (n & (n - 1)) == 0 && a->ne[1] == n &&
           (uint64_t)n <= backend_ctx->local_mem_size/sizeof(float) &&
           ggml_is_contiguous_rows(b) && ggml_is_contiguous(op) && ggml_are_same_shape(b, op);
}

static void ggml_cl_fwht(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst) {
    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    auto * extra_src = (ggml_tensor_extra_cl *) src->extra;
    auto * extra_dst = (ggml_tensor_extra_cl *) dst->extra;

    const cl_ulong offset_src = extra_src->offset + src->view_offs;
    const cl_ulong offset_dst = extra_dst->offset + dst->view_offs;

    GGML_ASSERT(ggml_nrows(src) <= UINT32_MAX); // the kernel indexes rows with 32-bit math
    const cl_uint  ne1 = src->ne[1];
    const cl_uint  ne2 = src->ne[2];
    const cl_ulong nb1 = src->nb[1];
    const cl_ulong nb2 = src->nb[2];
    const cl_ulong nb3 = src->nb[3];

    const int n = src->ne[0];
    const float scale = 1.0f/sqrtf((float)n);
    const int type_index = src->type == GGML_TYPE_F16 ? 1 : 0;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_fwht[type_index];
    const size_t nth = std::min((size_t)n/2, backend_ctx->mul_mat.fwht_workgroup_size[type_index]);

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra_src->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset_src));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra_dst->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset_dst));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &n));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_uint),  &ne1));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_uint),  &ne2));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &nb1));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb2));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb3));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(float), &scale));
    CL_CHECK(clSetKernelArg(kernel, 11, n*sizeof(float), nullptr));

    size_t global[] = { nth, (size_t)ggml_nrows(src) };
    size_t local[] = { nth, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, global, local, dst);
}

// MUL_MAT over an IQ expert stack kept as ggml blocks (ggml_cl_iq_moe_aos): the dense AoS GEMV of
// the type, one column per work row. Only batched shapes reach it; model weights are 2-D.
static void ggml_cl_mv_iq_aos_f32(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *) dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    int nth0 = 32;
    int nth1 = 1;
    int ndst = 4;
    if (backend_ctx->gpu_family == INTEL) {
        nth0 = 16;
    } else if (backend_ctx->gpu_family == ADRENO) {
        nth0 = 64;
    } else {
        GGML_ASSERT(false && "TODO: Unknown GPU");
    }

    cl_kernel kernel = nullptr;
    switch (src0->type) {
        case GGML_TYPE_IQ4_XS:  kernel = backend_ctx->mul_mat.kernel_mul_mv_iq4_xs_f32;  break;
        case GGML_TYPE_IQ2_XXS: kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xxs_f32; break;
        case GGML_TYPE_IQ2_XS:  kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_xs_f32;  break;
        case GGML_TYPE_IQ2_S:   kernel = backend_ctx->mul_mat.kernel_mul_mv_iq2_s_f32;   break;
        case GGML_TYPE_IQ1_M:   kernel = backend_ctx->mul_mat.kernel_mul_mv_iq1_m_f32;   break;
        case GGML_TYPE_IQ3_XXS: kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_xxs_f32; break;
        case GGML_TYPE_IQ3_S:   kernel = backend_ctx->mul_mat.kernel_mul_mv_iq3_s_f32;   break;
        default: GGML_ABORT("not an IQ expert type");
    }

    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &nb03));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_ulong), &nb13));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(int),      &ne1));
    CL_CHECK(clSetKernelArg(kernel, 17, sizeof(int),      &r2));
    CL_CHECK(clSetKernelArg(kernel, 18, sizeof(int),      &r3));

    size_t global_work_size[] = {(size_t)(ne01 + ndst-1)/ndst*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
    size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}

// An f32 weight with an f16 copy (see set_tensor) seen as an f16 tensor over that copy.
// Returns src0 itself when it has no copy. tmp/tmp_extra must outlive the use.
const ggml_tensor * ggml_cl_f16_shadow_view(const ggml_tensor * src0, ggml_tensor * tmp, ggml_tensor_extra_cl * tmp_extra) {
    if (src0->type != GGML_TYPE_F32 || src0->view_src != nullptr || src0->extra == nullptr ||
        ((const ggml_tensor_extra_cl *) src0->extra)->f16_shadow == nullptr) {
        return src0;
    }
    *tmp       = *src0;
    *tmp_extra = {};
    tmp_extra->data_device = ((const ggml_tensor_extra_cl *) src0->extra)->f16_shadow;
    tmp_extra->offset      = 0;
    tmp->type      = GGML_TYPE_F16;
    tmp->extra     = tmp_extra;
    tmp->view_offs = 0;
    tmp->nb[0] = sizeof(ggml_fp16_t);
    tmp->nb[1] = tmp->nb[0] * src0->ne[0];
    tmp->nb[2] = tmp->nb[1] * src0->ne[1];
    tmp->nb[3] = tmp->nb[2] * src0->ne[2];
    return tmp;
}

// Single-token f16 GEMV for small matrices (kernel_mul_mv_f16_f32_pl): one row split over
// 64 or 32 lanes, so short rows (K = 256) still fill a subgroup's 16-byte loads. For the
// gemma-4 per-layer-embedding shapes, which reach it through the f16 copy of their f32
// weights. gate != nullptr applies GELU * gate[r]. Returns false (nothing enqueued) when the
// shape is not one it serves.
bool ggml_cl_mul_mv_f16_pl(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1,
                           ggml_tensor * dst, const ggml_tensor * gate) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    static const int env = [] { const char * e = getenv("GGML_OPENCL_F16_PL"); return (e && e[0]) ? atoi(e) : -1; }();
    if (env == 0 || backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[0][0] == nullptr) { return false; }
    if (src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) { return false; }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[1] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1) { return false; }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) { return false; }
    const int K = (int) src0->ne[0];
    const int M = (int) src0->ne[1];
    if (K % 8 != 0) { return false; }
    int lpr_log2;
    if (K % 512 == 0) {
        lpr_log2 = 6;
    } else if (K == 256) {
        lpr_log2 = 5;
    } else {
        return false;
    }
    // the measured shapes: short rows, or few rows
    if (env < 0 && !((K <= 512 && M <= 4096) || (M <= 512 && K <= 4096))) { return false; }

    static const int rb_env = [] { const char * e = getenv("GGML_OPENCL_F16_PL_RB"); return (e && e[0]) ? atoi(e) : 0; }();
    // RB index 0/1/2 = 1/2/4 rows (LPR 64) or 2/4/8 row pairs (LPR 32)
    const int ki = rb_env ? std::min(std::max(rb_env - 1, 0), 2) : 0;
    const int rb = lpr_log2 == 6 ? (1 << ki) : (2 << ki);
    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mv_f16_f32_pl[lpr_log2 == 6 ? 0 : 1][ki];

    ggml_tensor_extra_cl * ex0 = (ggml_tensor_extra_cl *) src0->extra;
    ggml_tensor_extra_cl * ex1 = (ggml_tensor_extra_cl *) src1->extra;
    ggml_tensor_extra_cl * exd = (ggml_tensor_extra_cl *) dst->extra;
    const cl_ulong off0 = ex0->offset + src0->view_offs;
    const cl_ulong off1 = ex1->offset + src1->view_offs;
    const cl_ulong offd = exd->offset + dst->view_offs;
    cl_mem   gmem = ex1->data_device;
    cl_ulong offg = off1;
    cl_int   mode = 0;
    if (gate) {
        ggml_tensor_extra_cl * exg = (ggml_tensor_extra_cl *) gate->extra;
        gmem = exg->data_device;
        offg = exg->offset + gate->view_offs;
        mode = 1;
    }

    int a = 0;
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex0->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off0));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &ex1->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &off1));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &gmem));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offg));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_mem),   &exd->data_device));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &K));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &M));
    CL_CHECK(clSetKernelArg(kernel, a++, sizeof(cl_int),   &mode));

    const int rows_per_sg = rb * (64 >> lpr_log2);
    const int nsg         = 4;
    size_t lws[1] = { (size_t) 64 * nsg };
    size_t gws[1] = { (size_t) CEIL_DIV(M, rows_per_sg * nsg) * 64 * nsg };
    backend_ctx->enqueue_ndrange_kernel(kernel, 1, gws, lws, dst);
    return true;
}

void ggml_cl_mul_mat(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    // bf16 is stored as f16 on device
    const enum ggml_type src0t = (src0->type == GGML_TYPE_BF16) ? GGML_TYPE_F16 : src0->type;
    const enum ggml_type src1t = src1->type;

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    if (ggml_cl_mul_mat_can_use_fwht(backend_ctx, dst)) {
        ggml_cl_fwht(backend, src1, dst);
        return;
    }

    if (ggml_cl_iq_moe_aos(src0)) {
        ggml_cl_mv_iq_aos_f32(backend, src0, src1, dst);
        return;
    }

    // single-token GEMV over an f32 weight that has an f16 copy (see set_tensor)
    if (src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && src1->ne[1] == 1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1) {
        ggml_tensor          f16_src0;
        ggml_tensor_extra_cl f16_extra;
        const ggml_tensor *  w = ggml_cl_f16_shadow_view(src0, &f16_src0, &f16_extra);
        if (w != src0) {
            ggml_cl_mul_mat(backend, w, src1, dst);
            return;
        }
    }

    if (ggml_cl_mul_mv_f16_pl(backend, src0, src1, dst, nullptr)) {
        return;
    }

    // quant kv without FA
    // used for non-contiguous src0 (the usual head-major permuted K view when n_head_kv>1)
    // AND for the contiguous case that occurs when n_head_kv==1 (e.g. Gemma-4 E2B)
    // keep contiguous non-view Q4_0 bin-kernel weights on the native broadcast path
    bool q4_0_bin_layout = false;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    q4_0_bin_layout = src0t == GGML_TYPE_Q4_0 && src0->view_src == nullptr &&
                      ggml_is_contiguous(src0) &&
                      src0->ne[2] == 1 && src0->ne[3] == 1 &&
                      use_adreno_kernels(backend_ctx, src0) &&
                      !use_adreno_moe_kernels(backend_ctx, src0) &&
                      use_q4_0_bin_kernels(backend_ctx, src0);
#endif
    // Route views through dequant-to-f16 so layout checks and view_offs use the parent tensor.
    if ((src0t == GGML_TYPE_Q4_0 || src0t == GGML_TYPE_Q8_0) && !q4_0_bin_layout &&
        (!ggml_is_contiguous(src0) || src0->view_src != nullptr || src1->ne[2] > src0->ne[2])) {
        cl_mem f16_buf = ggml_cl_mul_mat_dequant_quant_to_f16(backend_ctx, src0, nullptr);

        ggml_tensor         fake_src0 = *src0;
        ggml_tensor_extra_cl fake_extra = {};
        fake_extra.data_device = f16_buf;
        fake_extra.offset      = 0;
        fake_src0.type     = GGML_TYPE_F16;
        fake_src0.extra    = &fake_extra;
        fake_src0.view_src = nullptr;
        fake_src0.view_offs = 0;
        fake_src0.nb[0] = sizeof(ggml_fp16_t);
        fake_src0.nb[1] = fake_src0.nb[0] * src0->ne[0];
        fake_src0.nb[2] = fake_src0.nb[1] * src0->ne[1];
        fake_src0.nb[3] = fake_src0.nb[2] * src0->ne[2];

        ggml_cl_mul_mat(backend, &fake_src0, src1, dst);
        return;
    }

    // The kernels below read src1 as contiguous; a permuted src1 (the MLA absorbed
    // q and FA output) is copied first.
    if (src1t == GGML_TYPE_F32 && !ggml_is_contiguous(src1) &&
        (src0t == GGML_TYPE_Q4_1 || src0t == GGML_TYPE_Q5_0 || src0t == GGML_TYPE_Q5_1 ||
         src0t == GGML_TYPE_MXFP4 || src0t == GGML_TYPE_IQ4_NL || src0t == GGML_TYPE_Q4_K ||
         src0t == GGML_TYPE_Q5_K || src0t == GGML_TYPE_Q6_K)) {
        ggml_tensor          fake_src1 = *src1;
        ggml_tensor_extra_cl fake_extra = {};
        cl_ulong nb[4];
        backend_ctx->prealloc_src1_cont.allocate(backend_ctx->context, ggml_nbytes(src1));
        ggml_cl_copy_to_contiguous(backend, src1, backend_ctx->prealloc_src1_cont.buffer,
            nb[0], nb[1], nb[2], nb[3]);
        fake_extra.data_device = backend_ctx->prealloc_src1_cont.buffer;
        fake_extra.offset      = 0;
        fake_src1.extra     = &fake_extra;
        fake_src1.view_src  = nullptr;
        fake_src1.view_offs = 0;
        for (int i = 0; i < 4; i++) {
            fake_src1.nb[i] = nb[i];
        }
        ggml_tensor d = *dst;
        d.src[1] = &fake_src1;
        ggml_cl_mul_mat(backend, src0, &fake_src1, &d);
        return;
    }

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

#ifdef GGML_OPENCL_SOA_Q
    // view->extra stays pre-SoA; cast to the SoA struct would SIGSEGV.
    // Follow view_src to reach the real SoA extra.
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)soa0_src->extra;
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    ggml_tensor_extra_cl_q2_0 * extra0_q2_0 = (ggml_tensor_extra_cl_q2_0 *)soa0_src->extra;
    ggml_tensor_extra_cl_q2_K * extra0_q2_K = (ggml_tensor_extra_cl_q2_K *)soa0_src->extra;
    ggml_tensor_extra_cl_q3_K * extra0_q3_K = (ggml_tensor_extra_cl_q3_K *)soa0_src->extra;
    ggml_tensor_extra_cl_iq2_s * extra0_iq2_s = (ggml_tensor_extra_cl_iq2_s *)soa0_src->extra;
    ggml_tensor_extra_cl_iq2_xs * extra0_iq2_xs = (ggml_tensor_extra_cl_iq2_xs *)soa0_src->extra;
    ggml_tensor_extra_cl_iq2_xxs * extra0_iq2_xxs = (ggml_tensor_extra_cl_iq2_xxs *)soa0_src->extra;
    ggml_tensor_extra_cl_iq1_m * extra0_iq1_m = (ggml_tensor_extra_cl_iq1_m *)soa0_src->extra;
    ggml_tensor_extra_cl_iq1_s * extra0_iq1_s = (ggml_tensor_extra_cl_iq1_s *)soa0_src->extra;
    ggml_tensor_extra_cl_iq3_s * extra0_iq3_s = (ggml_tensor_extra_cl_iq3_s *)soa0_src->extra;
    ggml_tensor_extra_cl_iq3_xxs * extra0_iq3_xxs = (ggml_tensor_extra_cl_iq3_xxs *)soa0_src->extra;
    ggml_tensor_extra_cl_iq4_xs * extra0_iq4_xs = (ggml_tensor_extra_cl_iq4_xs *)soa0_src->extra;
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
#endif

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb,  dst,  nb);

    int r2 = ne12/ne02;
    int r3 = ne13/ne03;

    GGML_ASSERT(ne00 == ne10);

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    // adreno GEMM/GEMV kernels do not support broadcast, assuming ne2 and ne3 are 1 for src1
    // so we handle broadcast here
    if ((ne12 > 1 || ne13 > 1) && ne02 == 1 && ne03 == 1 &&
        src0t != GGML_TYPE_F16 && src0t != GGML_TYPE_F32) {
        for (int i13 = 0; i13 < ne13; ++i13) {
            for (int i12 = 0; i12 < ne12; ++i12) {
                ggml_tensor s1 = *src1;
                s1.ne[2] = 1; s1.ne[3] = 1;
                s1.view_offs = src1->view_offs + (size_t)i12*nb12 + (size_t)i13*nb13;
                ggml_tensor d = *dst;
                d.ne[2] = 1; d.ne[3] = 1;
                d.view_offs = dst->view_offs + (size_t)i12*nb2 + (size_t)i13*nb3;
                d.src[1] = &s1;
                ggml_cl_mul_mat(backend, src0, &s1, &d);
            }
        }
        return;
    }
#endif

    int nth0 = 32;
    int nth1 = 1;

    cl_kernel kernel;

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ggml_cl_mul_mat_f16_f32_attn_adreno(backend, src0, src1, dst)) {
        return;
    }
#endif

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    if (ne01 && ne1 && use_adreno_kernels(backend_ctx, src0)) {
        // NOTE: Kernels using image1d_buffer_t (e.g., src0_q) would normally require
        // a limit check, but q4_0 / q4_1 tensors are very unlikely to exceed that
        // limit, so the check is omitted.

        // q1_0 x fp32
        if (src0t == GGML_TYPE_Q1_0 && src1t == GGML_TYPE_F32 &&
            enable_adreno_trans_weight(backend_ctx, src0)) {
                ggml_cl_mul_mat_q1_0_f32_adreno(backend, src0, src1, dst);
                return;
        }

        // q2_0 x fp32
        if (src0t == GGML_TYPE_Q2_0 && src1t == GGML_TYPE_F32 && extra0_q2_0->noshuffle) {
            ggml_cl_mul_mat_q2_0_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q4_0 x fp32
        if(src0t == GGML_TYPE_Q4_0 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q4_0_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q4_1 x fp32
        if (src0t == GGML_TYPE_Q4_1 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q4_1_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q5_0 x fp32
        if (src0t == GGML_TYPE_Q5_0 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q5_0_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q5_1 x fp32
        if (src0t == GGML_TYPE_Q5_1 && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_q5_1_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq4_nl x fp32
        if (src0t == GGML_TYPE_IQ4_NL && src1t == GGML_TYPE_F32) {
            ggml_cl_mul_mat_iq4_nl_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q8_0 x fp32
        if (src0t == GGML_TYPE_Q8_0 && src1t == GGML_TYPE_F32 &&
            enable_adreno_trans_weight(backend_ctx, src0)) {
                ggml_cl_mul_mat_q8_0_f32_adreno(backend, src0, src1, dst);
                return;
        }

        // q2_k x fp32
        if (src0t == GGML_TYPE_Q2_K && src1t == GGML_TYPE_F32 && extra0_q2_K->noshuffle) {
            ggml_cl_mul_mat_q2_k_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q3_k x fp32
        if (src0t == GGML_TYPE_Q3_K && src1t == GGML_TYPE_F32 && extra0_q3_K->noshuffle) {
            ggml_cl_mul_mat_q3_k_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq2_s x fp32
        if (src0t == GGML_TYPE_IQ2_S && src1t == GGML_TYPE_F32 && extra0_iq2_s->noshuffle) {
            ggml_cl_mul_mat_iq2_s_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq2_xs x fp32
        if (src0t == GGML_TYPE_IQ2_XS && src1t == GGML_TYPE_F32 && extra0_iq2_xs->noshuffle) {
            ggml_cl_mul_mat_iq2_xs_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq2_xxs x fp32
        if (src0t == GGML_TYPE_IQ2_XXS && src1t == GGML_TYPE_F32 && extra0_iq2_xxs->noshuffle) {
            ggml_cl_mul_mat_iq2_xxs_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq3_s x fp32
        if (src0t == GGML_TYPE_IQ3_S && src1t == GGML_TYPE_F32 && extra0_iq3_s->noshuffle) {
            ggml_cl_mul_mat_iq3_s_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq3_xxs x fp32
        if (src0t == GGML_TYPE_IQ3_XXS && src1t == GGML_TYPE_F32 && extra0_iq3_xxs->noshuffle) {
            ggml_cl_mul_mat_iq3_xxs_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq4_xs x fp32
        if (src0t == GGML_TYPE_IQ4_XS && src1t == GGML_TYPE_F32 && extra0_iq4_xs->noshuffle) {
            ggml_cl_mul_mat_iq4_xs_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq1_m x fp32
        if (src0t == GGML_TYPE_IQ1_M && src1t == GGML_TYPE_F32 && extra0_iq1_m->noshuffle) {
            ggml_cl_mul_mat_iq1_m_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // iq1_s x fp32
        if (src0t == GGML_TYPE_IQ1_S && src1t == GGML_TYPE_F32 && extra0_iq1_s->noshuffle) {
            ggml_cl_mul_mat_iq1_s_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q4_k x fp32
        if (src0t == GGML_TYPE_Q4_K && src1t == GGML_TYPE_F32 && !use_flat_gemv_for_large_m_q4_K(backend_ctx, src0)) {
            ggml_cl_mul_mat_q4_K_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q6_K x fp32
        if (src0t == GGML_TYPE_Q6_K && src1t == GGML_TYPE_F32 && !use_flat_gemv_for_large_m_q6_K(backend_ctx, src0)) {
            ggml_cl_mul_mat_q6_K_f32_adreno(backend, src0, src1, dst);
            return;
        }

        // q5_K x fp32
        if (src0t == GGML_TYPE_Q5_K && src1t == GGML_TYPE_F32 &&
            enable_adreno_trans_weight_q5_K(backend_ctx, src0)) {
            ggml_cl_mul_mat_q5_K_f32_adreno(backend, src0, src1, dst);
            return;
        }
    } // if (ne01 && ne1)
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

    // GEMM using local memory
    // Current BK = 16, so ne00 % 16 == 0
    //
    // Certain A7X compiler (E031.41) executes kernel_mul_mm_f32_f32_l4_lm poorly;
    // matrices with ne11 <= 8 appears OK.
    // Fallback to the MV style kernels for A7x and ne11 > 8.
    // Override with GGML_OPENCL_A7X_F32_LM_BYPASS=0.
    static const char * a7x_f32lm_env    = getenv("GGML_OPENCL_A7X_F32_LM_BYPASS");
    static const bool   a7x_f32lm_bypass = (a7x_f32lm_env == nullptr || a7x_f32lm_env[0] != '0');
    // The 64-column tile wastes work on small F32 matrices, including block rotations.
    const bool f32_use_mv = (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ||
                            (backend_ctx->mul_mat.kernel_mul_mv_f32_f32_r2 != nullptr && ne00 <= 512)) &&
                           src0t == GGML_TYPE_F32 && ne00 >= 256 && ne00 <= 1024 && ne00 % 16 == 0 && ne01 <= 512 && ne11 <= 16 &&
                           ne02 == 1 && ne12 == 1 && ne13 == 1 &&
                           ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && (offset0 | offset1) % 16 == 0;
    if (src1t == GGML_TYPE_F32 &&
        ne00 % 16 == 0 &&
        ne11 > 1 && !f32_use_mv &&
        !(a7x_f32lm_bypass && src0t == GGML_TYPE_F32 && ne11 > 8 &&
          backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X)) {
        switch(src0t) {
            case GGML_TYPE_F32:
                if (ggml_cl_mm_f32_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_F16:
                if (ggml_cl_mm_f16_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q1_0:
                if (ggml_cl_mm_q1_0_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q2_0:
                if (ggml_cl_mm_q2_0_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q4_0:
                if (ggml_cl_mm_q4_0_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q4_1:
                if (ggml_cl_mm_q4_1_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q5_0:
                if (ggml_cl_mm_q5_0_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q5_1:
                if (ggml_cl_mm_q5_1_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q8_0:
                if (ggml_cl_mm_q8_0_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ4_NL:
                if (ggml_cl_mm_iq4_nl_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q2_K:
                if (ggml_cl_mm_q2_k_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q3_K:
                if (ggml_cl_mm_q3_k_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ3_S:
                if (ggml_cl_mm_iq3_s_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ3_XXS:
                if (ggml_cl_mm_iq3_xxs_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ4_XS:
                if (ggml_cl_mm_iq4_xs_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ1_M:
                if (ggml_cl_mm_iq1_m_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ1_S:
                if (ggml_cl_mm_iq1_s_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ2_S:
                if (ggml_cl_mm_iq2_s_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ2_XS:
                if (ggml_cl_mm_iq2_xs_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_IQ2_XXS:
                if (ggml_cl_mm_iq2_xxs_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q4_K:
                if (ggml_cl_mm_q4_k_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q5_K:
                if (ggml_cl_mm_q5_k_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            case GGML_TYPE_Q6_K:
                if (ggml_cl_mm_q6_k_f32(backend, src0, src1, dst)) {
                    return;
                }
                break;
            default:
                break;
        }
    }

    if (src0t == GGML_TYPE_F16 && src1t == GGML_TYPE_F32 &&
        src0->ne[1] > 32 &&   // M > 32
        src1->ne[1] > 32 &&   // N > 32
        src0->ne[0] > 32 &&   // K > 32
        src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 &&
        ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_tiled != NULL) {
        ggml_cl_mul_mat_f16_f32_tiled(backend, src0, src1, dst);
        return;
    }

    // mul_mv_q4_0_f32_1d_{8x,16x}_flat do not build on Adreno compilers older than E031.38.11
    // and are skipped at load; fall through to the general path.
    const bool have_q4_0_flat_gemm =
        src0t != GGML_TYPE_Q4_0 ||
        (backend_ctx->gpu_family == ADRENO ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_8x_flat  != nullptr :
         backend_ctx->gpu_family == INTEL  ? backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_16x_flat != nullptr : true);

    if (!ggml_is_transposed(src0) &&
        !ggml_is_transposed(src1) &&
        src1t == GGML_TYPE_F32 &&
        ne00%32 == 0 &&
        have_q4_0_flat_gemm &&
        ne11 > 2) {
#ifdef GGML_OPENCL_SOA_Q
        // Set up kernel.
        switch(src0t) {
            case GGML_TYPE_Q4_0:
                // This should have been satisfied.
                GGML_ASSERT(ne11 == ne1);
                GGML_ASSERT(ne01 == ne0);

                if (backend_ctx->gpu_family == INTEL) {
                    nth0 = 16;
                    nth1 = 1;

                    kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_16x_flat;
                } else if (backend_ctx->gpu_family == ADRENO) {
                    nth0 = 64;
                    nth1 = 1;

                    kernel = backend_ctx->mul_mat.kernel_mul_mat_q4_0_f32_1d_8x_flat;
                } else {
                    GGML_ASSERT(false && "TODO: Unknown GPU");
                }

                CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q4_0->q));
                CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
                CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra1->data_device));
                CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offset1));
                CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
                CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
                CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
                CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
                CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
                CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
                CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
                CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
                CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
                CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));
                break;
            default:
                break;
        }

        // Launch kernel.
        if (src0t == GGML_TYPE_Q4_0) {
            size_t global_work_size[] = {(size_t)(ne01 + 7)/8*nth0, (size_t)ne11*nth1, (size_t)ne12*ne13};
            size_t local_work_size[] = {(size_t)nth0, (size_t)nth1, 1};

            if (backend_ctx->gpu_family == INTEL) {
                // Set global size for Intel. It uses 16x output values.
                global_work_size[0] = (size_t)(ne01 + 15)/16*nth0;
                global_work_size[1] = (size_t)ne11*nth1;
                global_work_size[2] = (size_t)ne12*ne13;
            }

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
            return;
        }
#else // GGML_OPENCL_SOA_Q
        // TODO: add block_q4_0 variant.
#endif // GGML_OPENCL_SOA_Q
    }

    // use custom matrix x vector kernel
    switch (src0t) {
        case GGML_TYPE_F32:
            GGML_ASSERT(src1t == GGML_TYPE_F32);
            ggml_cl_mv_f32_f32(backend, src0, src1, dst, f32_use_mv);
            return;
        case GGML_TYPE_F16:
            if (src1t == GGML_TYPE_F32) {
                ggml_cl_mv_f16_f32(backend, src0, src1, dst);
            } else {
                ggml_cl_mv_f16_f16(backend, src0, src1, dst);
            }
            return;
        case GGML_TYPE_Q1_0:
            ggml_cl_mv_q1_0_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q2_0:
            ggml_cl_mv_q2_0_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q4_0:
            ggml_cl_mv_q4_0_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q4_1:
            ggml_cl_mv_q4_1_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q5_0:
            ggml_cl_mv_q5_0_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q5_1:
            ggml_cl_mv_q5_1_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q8_0:
            ggml_cl_mv_q8_0_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ4_NL:
            ggml_cl_mv_iq4_nl_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q2_K:
            ggml_cl_mv_q2_k_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q3_K:
            ggml_cl_mv_q3_k_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ3_XXS:
            ggml_cl_mv_iq3_xxs_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ4_XS:
            ggml_cl_mv_iq4_xs_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ3_S:
            ggml_cl_mv_iq3_s_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ1_M:
            ggml_cl_mv_iq1_m_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ1_S:
            ggml_cl_mv_iq1_s_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ2_S:
            ggml_cl_mv_iq2_s_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ2_XS:
            ggml_cl_mv_iq2_xs_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_IQ2_XXS:
            ggml_cl_mv_iq2_xxs_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q4_K:
            ggml_cl_mv_q4_k_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q5_K:
            ggml_cl_mv_q5_k_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_Q6_K:
            ggml_cl_mv_q6_k_f32(backend, src0, src1, dst);
            return;
        case GGML_TYPE_MXFP4:
            ggml_cl_mv_mxfp4_f32(backend, src0, src1, dst);
            return;
        default:
            GGML_ASSERT(false && "not implemented");
    }
}

void ggml_cl_mul_mat_ext(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const ggml_tensor * ids = dst->op == GGML_OP_MUL_MAT_ID ? dst->src[2] : nullptr;
    if (ids) {
        ggml_cl_mul_mat_id(backend, src0, src1, dst);
    } else {
        ggml_cl_mul_mat(backend, src0, src1, dst);
    }

    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    if (!scale) {
        return;
    }
    GGML_ASSERT(ggml_is_contiguous(dst) && dst->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32);

    cl_ulong channel_stride = 0;
    cl_ulong expert_stride  = 0;
    if (!ggml_is_scalar(scale)) {
        if (ids && ggml_is_vector(scale) && scale->ne[0] == src0->ne[2]) {
            expert_stride = scale->nb[0];
        } else {
            channel_stride = scale->nb[0];
            expert_stride  = ids ? scale->nb[1] : 0;
        }
    }

    auto * backend_ctx = (ggml_backend_opencl_context *) backend->context;
    auto * ed = (ggml_tensor_extra_cl *) dst->extra;
    auto * es = (ggml_tensor_extra_cl *) scale->extra;
    auto * ei = ids ? (ggml_tensor_extra_cl *) ids->extra : nullptr;
    const cl_ulong offsetd = ed->offset + dst->view_offs;
    const cl_ulong offsets = es->offset + scale->view_offs;
    const cl_mem   ids_buf = ids ? ei->data_device : nullptr;
    const cl_ulong offseti = ids ? ei->offset + ids->view_offs : 0;
    const cl_ulong ids_nb0 = ids ? ids->nb[0] : 0;
    const cl_ulong ids_nb1 = ids ? ids->nb[1] : 0;
    const cl_long n_expert = src0->ne[2];
    const int ne0 = dst->ne[0];
    const int ne1 = dst->ne[1];

    cl_kernel kernel = backend_ctx->mul.kernel_mul_mat_scale;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &ed->data_device));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &es->data_device));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &offsets));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong), &channel_stride));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &expert_stride));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &ids_buf));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offseti));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &ids_nb0));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_ulong), &ids_nb1));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_long),  &n_expert));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));

    // few rows (decode): 1 element per work-item to keep enough work-items, else 8
    const size_t nth   = 128;
    const size_t nrows = (size_t) ne1*dst->ne[2]*dst->ne[3];
    const size_t elems_per_item = nrows < 32 ? 1 : 8;
    const size_t nwg   = CEIL_DIV((size_t) ne0, nth*elems_per_item);
    size_t global_work_size[] = { nwg*nth, (size_t) ne1, (size_t) (dst->ne[2]*dst->ne[3]) };
    size_t local_work_size[]  = { nth, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
}
