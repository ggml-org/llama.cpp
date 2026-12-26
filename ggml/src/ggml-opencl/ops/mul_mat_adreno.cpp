#include "../cl-common.h"
#include "../ops.h"

#include <climits>

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
// Default for the dense dp4a prefill GEMMs (q4_0, iq4_nl, q8_0, q4_K, q5_K): X2E and A8X.
// A8X includes the Adreno 850 (E17 compiler): MUL_MAT passes with every dense dp4a GEMM
// forced on there with driver 0891.17.1 / E17.52.10.18, so no compiler exception is made.
static bool ggml_cl_dense_dp4a_default_on(const ggml_backend_opencl_context * backend_ctx) {
    return backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X;
}

static bool ggml_cl_coopk_dp4a_enabled(const ggml_backend_opencl_context * backend_ctx) {
    static const char * const env = getenv("GGML_OPENCL_COOPK_DP4A");
    if (env && *env && atoi(env) == 0) {
        return false;
    }
    if (!backend_ctx->has_integer_dot) {
        return false;
    }
    if (backend_ctx->gpu_family == GPU_FAMILY::ADRENO) {
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::ADRENO_UNKNOWN ||
            backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X ||
            backend_ctx->adreno_gen == ADRENO_GPU_GEN::A7X) {
            return false;
        }
    }
    return true;
}

static bool ggml_cl_coopk_dp4a_narrow_on(const ggml_backend_opencl_context * backend_ctx,
                                         const ggml_tensor * op, int rows) {
    if (!ggml_cl_coopk_dp4a_enabled(backend_ctx)) {
        return false;
    }
    // Each lane handles rows output rows; subgroups split K for the same rows.
    // Full row groups and 32-value K blocks avoid tail checks in the kernels.
    return op->ne[1] >= 2 && op->ne[1] <= 4
        && rows > 0 && (op->src[0]->ne[1] % (64 * rows)) == 0
        && (op->src[0]->ne[0] % 32) == 0;
}

// COOPK_NSG sizes the local reduction buffer, so a smaller workgroup requires a rebuild.
static cl_program ggml_cl_build_program_coopk(ggml_backend_opencl_context * backend_ctx,
                                              const char * kernel_src, const char * kernel_name,
                                              const std::string & opts_base, int & nsg, bool fatal = true) {
    while (nsg >= 2) {
        const std::string opts = opts_base + " -DCOOPK_NSG=" + std::to_string(nsg);
        cl_program program = build_program_from_source(backend_ctx, kernel_src, opts, fatal);
        if (program == nullptr) {
            return nullptr;
        }
        cl_int err;
        cl_kernel kernel = clCreateKernel(program, kernel_name, &err);
        if (err != CL_SUCCESS) {
            CL_CHECK(clReleaseProgram(program));
            if (fatal) {
                CL_CHECK(err);
            }
            return nullptr;
        }
        size_t max_workgroup_size = 0;
        CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE,
                                        sizeof(max_workgroup_size), &max_workgroup_size, NULL));
        CL_CHECK(clReleaseKernel(kernel));
        if ((size_t) 64 * nsg <= max_workgroup_size) {
            return program;
        }
        CL_CHECK(clReleaseProgram(program));
        nsg /= 2;
    }
    return nullptr;
}

static void load_cl_kernel_coopk_q4_0_bin_c8(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_coopk_q4_0_q8_1_dp4a_bin_c8.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_coopk_q4_0_q8_1_dp4a_bin_c8.cl");
#endif
    cl_program program = ggml_cl_build_program_coopk(backend_ctx, kernel_src.c_str(),
        "kernel_gemm_coopk_q4_0_q8_1_dp4a_bin_c8",
        backend_ctx->kernel_compile_opts + " -DCOOPK_ROWS=" + std::to_string(backend_ctx->mul_mat.rows_coopk_dp4a_q4_0_bin_c8),
        backend_ctx->mul_mat.nsg_coopk_dp4a_q4_0_bin_c8, false);
    if (program == nullptr) {
        return;
    }

    cl_int err;

    cl_kernel gemm = clCreateKernel(program, "kernel_gemm_coopk_q4_0_q8_1_dp4a_bin_c8", &err);
    if (err != CL_SUCCESS) {
        CL_CHECK(clReleaseProgram(program));
        return;
    }

    cl_kernel quant = clCreateKernel(program, "kernel_quant_a_q8_1_eo", &err);
    CL_CHECK(clReleaseProgram(program));
    if (err != CL_SUCCESS) {
        CL_CHECK(clReleaseKernel(gemm));
        return;
    }

    if (backend_ctx->get_kernel_workgroup_size(quant) < 64) {
        CL_CHECK(clReleaseKernel(gemm));
        CL_CHECK(clReleaseKernel(quant));
        return;
    }

    backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_bin_c8 = gemm;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_eo = quant;
}

static void load_cl_kernel_coopk_q4_k_bin_c8(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_coopk_q4_k_q8_1_dp4a_bin_c8.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_coopk_q4_k_q8_1_dp4a_bin_c8.cl");
#endif
    cl_program program = ggml_cl_build_program_coopk(backend_ctx, kernel_src.c_str(),
        "kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c8", backend_ctx->kernel_compile_opts,
        backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c8, false);
    if (program == nullptr) {
        return;
    }

    cl_int err;

    cl_kernel gemm = clCreateKernel(program, "kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c8", &err);
    if (err != CL_SUCCESS) {
        CL_CHECK(clReleaseProgram(program));
        return;
    }

    cl_kernel quant = clCreateKernel(program, "kernel_quant_a_q8_1_k4", &err);
    CL_CHECK(clReleaseProgram(program));
    if (err != CL_SUCCESS) {
        CL_CHECK(clReleaseKernel(gemm));
        return;
    }

    if (backend_ctx->get_kernel_workgroup_size(quant) < 64) {
        CL_CHECK(clReleaseKernel(gemm));
        CL_CHECK(clReleaseKernel(quant));
        return;
    }

    backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c8 = gemm;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_k4 = quant;
}

static void load_cl_kernel_coopk_q6_k_bin_c8(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_coopk_q6_k_q8_1_dp4a_bin_c8.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_coopk_q6_k_q8_1_dp4a_bin_c8.cl");
#endif
    cl_program program = ggml_cl_build_program_coopk(backend_ctx, kernel_src.c_str(),
        "kernel_gemm_coopk_q6_k_q8_1_dp4a_bin_c8", backend_ctx->kernel_compile_opts,
        backend_ctx->mul_mat.nsg_coopk_dp4a_q6_k_bin_c8, false);
    if (program == nullptr) {
        return;
    }

    cl_int err;

    cl_kernel gemm = clCreateKernel(program, "kernel_gemm_coopk_q6_k_q8_1_dp4a_bin_c8", &err);
    if (err != CL_SUCCESS) {
        CL_CHECK(clReleaseProgram(program));
        return;
    }

    cl_kernel quant = clCreateKernel(program, "kernel_quant_a_q8_1_k4h", &err);
    CL_CHECK(clReleaseProgram(program));
    if (err != CL_SUCCESS) {
        CL_CHECK(clReleaseKernel(gemm));
        return;
    }

    if (backend_ctx->get_kernel_workgroup_size(quant) < 64) {
        CL_CHECK(clReleaseKernel(gemm));
        CL_CHECK(clReleaseKernel(quant));
        return;
    }

    backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_bin_c8 = gemm;
    backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h = quant;
}

// The tiled-layout variants are built from the bin-layout sources; they do not need the kernel library.
static void load_cl_kernel_coopk_tiled_c8(ggml_backend_opencl_context * backend_ctx, const std::string & kernel_src,
                                          const char * gemm_name, const char * quant_name, int & nsg,
                                          cl_kernel & gemm_out, cl_kernel & quant_out) {
    cl_program program = ggml_cl_build_program_coopk(backend_ctx, kernel_src.c_str(), gemm_name,
        backend_ctx->kernel_compile_opts, nsg, false);
    if (program == nullptr) {
        return;
    }

    cl_int err;

    cl_kernel gemm = clCreateKernel(program, gemm_name, &err);
    if (err != CL_SUCCESS) {
        CL_CHECK(clReleaseProgram(program));
        return;
    }

    if (quant_out == nullptr) {
        cl_kernel quant = clCreateKernel(program, quant_name, &err);
        if (err != CL_SUCCESS || backend_ctx->get_kernel_workgroup_size(quant) < 64) {
            if (err == CL_SUCCESS) {
                CL_CHECK(clReleaseKernel(quant));
            }
            CL_CHECK(clReleaseKernel(gemm));
            CL_CHECK(clReleaseProgram(program));
            return;
        }
        quant_out = quant;
    }
    CL_CHECK(clReleaseProgram(program));

    gemm_out = gemm;
}

static void load_cl_kernel_coopk_q4_k_tiled_c8(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_coopk_q4_k_q8_1_dp4a_bin_c8.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_coopk_q4_k_q8_1_dp4a_bin_c8.cl");
#endif
    load_cl_kernel_coopk_tiled_c8(backend_ctx, kernel_src, "kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8",
        "kernel_quant_a_q8_1_k4", backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c8,
        backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8, backend_ctx->mul_mat.kernel_quant_a_q8_1_k4);
}

static void load_cl_kernel_coopk_q6_k_tiled_c8(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string kernel_src {
        #include "gemm_coopk_q6_k_q8_1_dp4a_bin_c8.cl.h"
    };
#else
    const std::string kernel_src = read_file("gemm_coopk_q6_k_q8_1_dp4a_bin_c8.cl");
#endif
    load_cl_kernel_coopk_tiled_c8(backend_ctx, kernel_src, "kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8",
        "kernel_quant_a_q8_1_k4h", backend_ctx->mul_mat.nsg_coopk_dp4a_q6_k_bin_c8,
        backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8, backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h);
}

static void ggml_cl_coopk_build_narrow(ggml_backend_opencl_context * backend_ctx,
                                       const std::string & kernel_src, const char * kernel_name,
                                       int rows, int & nsg, cl_kernel & kernel_c4, cl_kernel & kernel_c2) {
    const std::string base_opts = backend_ctx->kernel_compile_opts
        + " -DCOOPK_ROWS=" + std::to_string(rows);
    for (int cols = 4; cols >= 2; cols -= 2) {
        int nsg_eff = nsg;
        cl_program program = ggml_cl_build_program_coopk(
            backend_ctx, kernel_src.c_str(), kernel_name,
            base_opts + " -DCOOPK_COLS=" + std::to_string(cols), nsg_eff);
        if (program == nullptr) {
            return;
        }
        cl_int err;
        cl_kernel kernel = clCreateKernel(program, kernel_name, &err);
        if (err != CL_SUCCESS) { kernel = nullptr; }
        CL_CHECK(clReleaseProgram(program));
        if (cols == 4) {
            kernel_c4 = kernel;
            nsg  = nsg_eff;
            if (kernel == nullptr) {
                return;
            }
        } else {
            // Both widths share one stored subgroup count for launch.
            if (kernel != nullptr && nsg_eff != nsg) {
                CL_CHECK(clReleaseKernel(kernel));
                kernel = nullptr;
            }
            kernel_c2 = kernel;
        }
    }
}

static void load_cl_kernels_gemm_coopk(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO || !ggml_cl_coopk_dp4a_enabled(backend_ctx)) {
        return;
    }

    // Q4_0
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_coopk_q4_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_coopk_q4_0_q8_1_dp4a.cl");
#endif
        ggml_cl_coopk_build_narrow(backend_ctx, kernel_src, "kernel_gemm_coopk_q4_0_q8_1_dp4a",
                                 backend_ctx->mul_mat.rows_coopk_dp4a_q4_0, backend_ctx->mul_mat.nsg_coopk_dp4a_q4_0,
                                 backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_c4,
                                 backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_c2);

        static const bool use_coopk_bin = [] {
            const char * env = getenv("GGML_OPENCL_COOPK_Q4_0_BIN");
            return !env || !*env || atoi(env) != 0;
        }();

        if (use_adreno_bin_kernels(backend_ctx) && use_coopk_bin) {
            load_cl_kernel_coopk_q4_0_bin_c8(backend_ctx);
        }
        GGML_LOG_CONT(".");
    }

    // Q4_K
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_coopk_q4_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_coopk_q4_k_q8_1_dp4a.cl");
#endif
        ggml_cl_coopk_build_narrow(backend_ctx, kernel_src, "kernel_gemm_coopk_q4_k_q8_1_dp4a",
                                 backend_ctx->mul_mat.rows_coopk_dp4a_q4_k, backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k,
                                 backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_c4,
                                 backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_c2);

        static const bool use_coopk_bin = [] {
            const char * env = getenv("GGML_OPENCL_COOPK_Q4_K_BIN");
            return !env || !*env || atoi(env) != 0;
        }();

        if (use_adreno_bin_kernels(backend_ctx) && use_coopk_bin) {
            const std::string base_opts = backend_ctx->kernel_compile_opts
                + " -DCOOPK_Q_BIN=1 -DCOOPK_ROWS=" + std::to_string(backend_ctx->mul_mat.rows_coopk_dp4a_q4_k);
            for (int cols = 4; cols >= 2; cols -= 2) {
                int & nsg = (cols == 4) ? backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c4
                                        : backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c2;
                int nsg_eff = nsg;
                cl_program program = ggml_cl_build_program_coopk(
                    backend_ctx, kernel_src.c_str(), "kernel_gemm_coopk_q4_k_q8_1_dp4a",
                    base_opts + " -DCOOPK_COLS=" + std::to_string(cols), nsg_eff);
                if (program == nullptr) {
                    continue;
                }
                cl_int err;
                cl_kernel kernel = clCreateKernel(program, "kernel_gemm_coopk_q4_k_q8_1_dp4a", &err);
                if (err != CL_SUCCESS) { kernel = nullptr; }
                CL_CHECK(clReleaseProgram(program));
                if (cols == 4) {
                    backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c4 = kernel;
                } else {
                    backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c2 = kernel;
                }
                nsg = nsg_eff;
            }
            load_cl_kernel_coopk_q4_k_bin_c8(backend_ctx);
        }

        static const bool use_coopk_q4_k_tiled = [] {
            const char * env = getenv("GGML_OPENCL_COOPK_Q4_K_TILED");
            return !env || !*env || atoi(env) != 0;
        }();

        if (use_coopk_q4_k_tiled) {
            load_cl_kernel_coopk_q4_k_tiled_c8(backend_ctx);
        }
        GGML_LOG_CONT(".");
    }

    // Q6_K
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_coopk_q6_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_coopk_q6_k_q8_1_dp4a.cl");
#endif
        ggml_cl_coopk_build_narrow(backend_ctx, kernel_src, "kernel_gemm_coopk_q6_k_q8_1_dp4a",
                                 backend_ctx->mul_mat.rows_coopk_dp4a_q6_k, backend_ctx->mul_mat.nsg_coopk_dp4a_q6_k,
                                 backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_c4,
                                 backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_c2);

        static const bool use_coopk_bin = [] {
            const char * env = getenv("GGML_OPENCL_COOPK_Q6_K_BIN");
            return !env || !*env || atoi(env) != 0;
        }();

        if (use_adreno_bin_kernels(backend_ctx) && use_coopk_bin) {
            load_cl_kernel_coopk_q6_k_bin_c8(backend_ctx);
        }

        static const bool use_coopk_tiled = [] {
            const char * env = getenv("GGML_OPENCL_COOPK_Q6_K_TILED");
            return !env || !*env || atoi(env) != 0;
        }();

        if (use_coopk_tiled) {
            load_cl_kernel_coopk_q6_k_tiled_c8(backend_ctx);
        }
        GGML_LOG_CONT(".");
    }
}

static void load_cl_kernels_coopmat(ggml_backend_opencl_context * backend_ctx) {
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO || !strstr(backend_ctx->device_name.c_str(), "850")) {
        return;
    }

    cl_int err;
    const std::string opts = "-cl-std=CL" + std::to_string(backend_ctx->opencl_c_version.major) + "." +
                             std::to_string(backend_ctx->opencl_c_version.minor) +
                             (backend_ctx->adreno_use_large_buffer ? " -qcom-enable-large-buffer" : "");

    // pack_b_f16_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "pack_b_f16_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("pack_b_f16_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (!prog) {
            return;
        }
        CL_CHECK((backend_ctx->mul_mat.kernel_pack_b_f16_coopmat = clCreateKernel(prog, "kernel_pack_b_f16_coopmat", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad = clCreateKernel(prog, "kernel_q8_0_flat_to_ns_pad", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_q8_0_flat_to_ns_pad_d = clCreateKernel(prog, "kernel_q8_0_flat_to_ns_pad_d", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_copy_rows_unpad_f32 = clCreateKernel(prog, "kernel_copy_rows_unpad_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_0_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_0_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_0_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q4_1_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_1_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_1_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_1_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q5_0_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_0_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_0_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q8_0_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q8_0_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q8_0_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q4_k_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_k_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_k_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel reading the 16-bit transposed quants of the plain Q4_K layout, so that loading
        // coopmat does not move Q4_K weights to the binary layout (decode keeps its GEMV and fused GLU kernels)
        cl_program prog16 = build_program_from_source(backend_ctx, kernel_src.c_str(), opts + " -DQ4K_Q16", false);
        if (prog16) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16 = clCreateKernel(prog16, "kernel_gemm_noshuffle_q4_k_f32_coopmat_q16", &err), err));
            CL_CHECK(clReleaseProgram(prog16));
            GGML_LOG_CONT(".");
        }
    }

    // mul_mm_f16_f32_attn_coopmat (attention KQ / KQV)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_attn_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_attn_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_pack_b_f16_attn_coopmat = clCreateKernel(prog, "kernel_pack_b_f16_attn_coopmat", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_attn_coopmat = clCreateKernel(prog, "kernel_mul_mm_f16_f32_attn_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // flash_attn_coopmat (fused FA, DK = DV = 64, 128, 256, 512; f16, q8_0 or q4_0 K/V; 80, 96, 112 on the 128
    // tile (80, 112 f16 only); DK/DV 96/64, 192/128, 320/256, 576/512); GGML_OPENCL_FA_COOPMAT=0 skips it.
    // The softmax is exp-bound, -cl-fast-relaxed-math is 1.6x at the same error.
    if (const char * e = getenv("GGML_OPENCL_FA_COOPMAT"); !(e && e[0] == '0')) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "flash_attn_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("flash_attn_coopmat.cl");
#endif
        static const char * kv_defs[3] = { "", " -DFA_KV_Q8_0", " -DFA_KV_Q4_0" };
        // same order as ggml_cl_fa_coopmat_hd_idx
        static const int hds[11][2] = { { 64, 64 }, { 128, 128 }, { 256, 256 }, { 512, 512 }, { 80, 80 }, { 96, 96 }, { 112, 112 },
                                        { 96, 64 }, { 192, 128 }, { 320, 256 }, { 576, 512 } };
        for (int i = 0; i < 33; i++) {
            const int ti = i / 11, hi = i % 11;
            const int hd = hds[hi][0], dv = hds[hi][1];
            auto & fk = backend_ctx->fa.fa_coopmat[ti][hi];
            // f16 DK 512: only the int8 prefill build below, the rest goes to the generic kernels
            const bool i8_only = ti == 0 && hd == 512;
            if (ti != 0 && (hi == 4 || hi == 6)) {
                continue; // 80, 112: f16 K/V only (not a whole number of q8_0 / q4_0 blocks)
            }
            // 80, 96, 112 run on the 128 tile
            const int dk = hd % 64 == 0 ? hd : 128;
            const std::string hd_opts = opts + " -cl-fast-relaxed-math" + kv_defs[ti] + " -DDK=" + std::to_string(dk) +
                (dk != hd ? " -DDR=" + std::to_string(hd) : "") + (dv != hd ? " -DDVO=" + std::to_string(dv) : "");
            auto build = [&](const char * defs, cl_kernel * kn, cl_kernel * kr, cl_kernel * kv = nullptr, cl_kernel * kd = nullptr) {
                if (i8_only) {
                    return;
                }
                cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), hd_opts + defs, false);
                if (prog) {
                    CL_CHECK((*kn = clCreateKernel(prog, "kernel_fa_coopmat", &err), err));
                    if (kr) {
                        CL_CHECK((*kr = clCreateKernel(prog, "kernel_fa_coopmat_reduce", &err), err));
                    }
                    if (kv) {
                        CL_CHECK((*kv = clCreateKernel(prog, "kernel_fa_vec_dec", &err), err));
                    }
                    if (kd) {
                        CL_CHECK((*kd = clCreateKernel(prog, "kernel_fa_coopmat_deq", &err), err));
                    }
                    CL_CHECK(clReleaseProgram(prog));
                    GGML_LOG_CONT(".");
                }
            };
            // DV 512 with f16 K/V (MLA 576/512): the 4 DV waves share one S instead of each computing Q.K over
            // all 576 dims. Youtu-LLM-2B pp512 @ d4096 on the 850: 121 -> 181 t/s
            fk.shared_s = ti == 0 && dv == 512;
            const char * shs = fk.shared_s ? " -DFA_SHARED_S" : "";
            build(shs, &fk.plain, &fk.reduce, dk <= 128 ? &fk.vec : nullptr, ti != 0 ? &fk.deq : nullptr);
            // small-batch build (decode / spec verify): P streamed one chunk at a time into P.V
            build((std::string(" -DFA_STREAM_P") + shs).c_str(), &fk.sb, nullptr);
            if (hd == 256) {
                build(" -DFA_DV_SPLIT", &fk.prefill, nullptr);
            }
            // int8 Q K^T variant, GGML_OPENCL_FA_COOPMAT_I8=0 disables it
            if (ggml_cl_fa_coopmat_i8_enabled() && ti == 0 && dv == hd && (hd == 128 || hd == 256 || hd == 512)) {
                cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(),
                    hd_opts + " -DFA_QK_I8" + (hd == 256 ? " -DFA_DV_SPLIT" : ""), false);
                if (prog) {
                    // DK 512 reads Q as int8 rows
                    const char * pre_names[5] = { "kernel_fa_i8_kstat", "kernel_fa_i8_qstat", "kernel_fa_i8_gain",
                                                  "kernel_fa_i8_kpack", hd == 512 ? "kernel_fa_i8_qpack" : "kernel_fa_i8_qgain" };
                    CL_CHECK((fk.i8 = clCreateKernel(prog, "kernel_fa_coopmat", &err), err));
                    for (int pi = 0; pi < 5; pi++) {
                        CL_CHECK((fk.i8_pre[pi] = clCreateKernel(prog, pre_names[pi], &err), err));
                    }
                    CL_CHECK(clReleaseProgram(prog));
                    GGML_LOG_CONT(".");
                }
            }
            fk.ndv = dv == 512 ? 4 : 1;
        }
    }

    // gemm_noshuffle_q5_k_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_k_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_k_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_noshuffle_q6_k_f32_coopmat
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_f32_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_f32_coopmat.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_k_f32_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }

    // MoE GEMM v2 (gemm_moe_f32_ns_coopmat2.cl): A from registers, f16 dequant, scales per super-block.
    // A type whose v2 build fails falls back to its *_f32_ns_coopmat kernel below. GGML_OPENCL_MOE_COOPMAT_V2=0 turns v2 off.
    backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat  = nullptr;
    backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat  = nullptr;
    static const char * moe_coopmat_v2_env = getenv("GGML_OPENCL_MOE_COOPMAT_V2");
    if (moe_coopmat_v2_env == nullptr || atoi(moe_coopmat_v2_env) != 0) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_f32_ns_coopmat2.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_f32_ns_coopmat2.cl");
#endif
        struct { const char * def; const char * name; cl_kernel * k; } v2[] = {
            { "T_Q4_0",  "kernel_gemm_moe_q4_0_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat  },
            { "T_Q5_0",  "kernel_gemm_moe_q5_0_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat  },
            { "T_Q4_K",  "kernel_gemm_moe_q4_k_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat  },
            { "T_Q5_K",  "kernel_gemm_moe_q5_k_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat  },
            { "T_Q6_K",  "kernel_gemm_moe_q6_k_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat  },
            { "T_MXFP4", "kernel_gemm_moe_mxfp4_f32_ns_coopmat2", &backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat },
            { "T_Q8_0",  "kernel_gemm_moe_q8_0_f32_ns_coopmat2",  &backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns_coopmat  },
        };
        for (auto & e : v2) {
            const std::string opts = std::string(" -cl-std=CL3.0 -qcom-ray-tracing-kernel -qcom-disable-promote-pointer-to-texture -D") + e.def;
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts, false);
            if (prog) {
                CL_CHECK((*e.k = clCreateKernel(prog, e.name, &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_f32_ns_coopmat
    // built only on A850 (see the check above), a failed build is not fatal.
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32_ns_coopmat.cl");
#endif
        // the router buffers are sub-buffers; read through texture promotion they give wrong values
        std::string coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }
    // gemm_moe_mxfp4_f32_ns_coopmat_rp: the same GEMM with A dequantized into registers and a packed B,
    // in its own program for the reason given in the kernel source
    backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp = nullptr;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32_ns_coopmat_rp.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32_ns_coopmat_rp.cl");
#endif
        std::string coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns_coopmat_rp", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
    }
    // gemm_moe_q4_0_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_0_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_0_f32_ns_coopmat.cl");
#endif
        std::string q4_0_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q4_0_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q4_0_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q4_0_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q4_0_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat_id.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q4_1_f32_ns_coopmat, same options as the mxfp4 one
    backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat = nullptr;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_1_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_1_f32_ns_coopmat.cl");
#endif
        std::string q4_1_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q4_1_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q4_1_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q4_1_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q4_1_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat_id.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q5_0_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_0_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_0_f32_ns_coopmat.cl");
#endif
        std::string q5_0_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q5_0_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q5_0_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q5_0_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q5_0_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat_id.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q5_1_f32_ns_coopmat, same options as the mxfp4 one
    backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat = nullptr;
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_1_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_1_f32_ns_coopmat.cl");
#endif
        std::string q5_1_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q5_1_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q5_1_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q5_1_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q5_1_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat_id.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q4_k_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_k_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_k_f32_ns_coopmat.cl");
#endif
        std::string q4_k_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q4_k_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q4_k_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q4_k_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q4_k_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat_id.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q5_k_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_k_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_k_f32_ns_coopmat.cl");
#endif
        std::string q5_k_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q5_k_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q5_k_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q5_k_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q5_k_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat_id.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }

    // gemm_moe_q6_k_f32_ns_coopmat, same options as the mxfp4 one
    if (backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat == nullptr) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q6_k_f32_ns_coopmat.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q6_k_f32_ns_coopmat.cl");
#endif
        std::string q6_k_coopmat_opts =
            " -cl-std=CL3.0 "
            " -qcom-ray-tracing-kernel "
            " -qcom-disable-promote-pointer-to-texture ";

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), q6_k_coopmat_opts, false);
        if (prog) {
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat = clCreateKernel(prog, "kernel_gemm_moe_q6_k_f32_ns_coopmat", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }
        // the same kernel with A from registers and a packed B (MOE_RP in the source)
        cl_program prog_rp = backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat ? build_program_from_source(backend_ctx, kernel_src.c_str(), q6_k_coopmat_opts + " -DMOE_RP", false) : nullptr;
        if (prog_rp) {
            cl_kernel k_rp = clCreateKernel(prog_rp, "kernel_gemm_moe_q6_k_f32_ns_coopmat", &err);
            CL_CHECK(err);
            backend_ctx->mul_mat_id.moe_coopmat_rp[backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_coopmat] = k_rp;
            CL_CHECK(clReleaseProgram(prog_rp));
            GGML_LOG_CONT(".");
        }
    }
}
#endif

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
static void load_a7_dp4a_gemm(ggml_backend_opencl_context * backend_ctx, ggml_cl_a7_dp4a_gemm & g, const char * name,
                              int tile_words, bool tn_first, int k_align, int order, int bias) {
    size_t bin_size = 0;
    const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel(name, &bin_size);
    if (!kernel_bin || bin_size == 0) {
        return;
    }
    cl_int err;
    cl_program bin_prog = build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);
    CL_CHECK((g.gemm = clCreateKernel(bin_prog, (std::string("kernel_") + name).c_str(), &err), err));
    CL_CHECK(clReleaseProgram(bin_prog));
    GGML_LOG_CONT(".");

    std::vector<uint32_t> cm_zeros(128 + 2 * tile_words, 0);
    CL_CHECK((g.cm = clCreateBuffer(backend_ctx->context, CL_MEM_READ_WRITE | CL_MEM_COPY_HOST_PTR,
        cm_zeros.size() * sizeof(uint32_t), cm_zeros.data(), &err), err));

    g.tile_words = tile_words;
    g.tn_first   = tn_first;
    g.k_align    = k_align;
    g.order      = order;
    g.bias       = bias;
}
#endif

void ggml_cl_load_kernels_mul_mat_adreno(ggml_backend_opencl_context * backend_ctx) {
#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
    cl_int err;
    const std::string & compile_opts = backend_ctx->kernel_compile_opts;
    const auto opencl_c_std =
        std::string("CL") + std::to_string(backend_ctx->opencl_c_version.major) + "." +
        std::to_string(backend_ctx->opencl_c_version.minor);

    // transpose
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "transpose.cl.h"
        };
#else
        const std::string kernel_src = read_file("transpose.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_32_16 = clCreateKernel(prog, "kernel_transpose_32_16", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_32    = clCreateKernel(prog, "kernel_transpose_32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_16    = clCreateKernel(prog, "kernel_transpose_16", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_8_buf  = clCreateKernel(prog, "kernel_transpose_8_buf", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_16_buf = clCreateKernel(prog, "kernel_transpose_16_buf", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_32_buf = clCreateKernel(prog, "kernel_transpose_32_buf", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_transpose_16_4x1 = clCreateKernel(prog, "kernel_transpose_16_4x1", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q1_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q1_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q1_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q1_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q1_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q1_0_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable "
                                       " -DSIMDGROUP_WIDTH=" +
                                       std::to_string(backend_ctx->adreno_wave_size);

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv_general {
            #include "gemv_noshuffle_q1_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv_general = read_file("gemv_noshuffle_q1_0_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q1_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        const char * nsg1_min_m_env = getenv("GGML_OPENCL_Q1_0_GEMV_NSG1_MIN_M");
        backend_ctx->min_m_gemv_nsg1_q1_0 = nsg1_min_m_env ? atoi(nsg1_min_m_env) :
            (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 8192 : 0);
        if (backend_ctx->min_m_gemv_nsg1_q1_0 > 0) {
            const std::string nsg1_opts = CL_gemv_compile_opts + " -DN_SIMDGROUP=1";
            cl_program prog_nsg1 = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), nsg1_opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32_nsg1 = clCreateKernel(prog_nsg1, "kernel_gemv_noshuffle_q1_0_f32", &err), err));
            CL_CHECK(clReleaseProgram(prog_nsg1));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q2_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q2_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q2_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q2_k_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q2_k_q8_1_dp4a
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q2_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q2_k_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q2_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_q2_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q3_k_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q3_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q3_k_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q3_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_q3_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

#ifdef GGML_OPENCL_EMBED_KERNELS
    const std::string iq2_s_grid_src {
        #include "iq2_s_grid.cl.h"
    };
    const std::string iq2_xs_grid_src {
        #include "iq2_xs_grid.cl.h"
    };
    const std::string iq2_xxs_grid_src {
        #include "iq2_xxs_grid.cl.h"
    };
    const std::string iq1_s_grid_src {
        #include "iq1_s_grid.cl.h"
    };
    const std::string iq3_s_grid_src {
        #include "iq3_s_grid.cl.h"
    };
    const std::string iq3_xxs_grid_src {
        #include "iq3_xxs_grid.cl.h"
    };
    const std::string iq4_xs_grid_src {
        #include "iq4_xs_grid.cl.h"
    };
#else
    const std::string iq2_s_grid_src = read_file("iq2_s_grid.cl");
    const std::string iq2_xs_grid_src = read_file("iq2_xs_grid.cl");
    const std::string iq2_xxs_grid_src = read_file("iq2_xxs_grid.cl");
    const std::string iq1_s_grid_src = read_file("iq1_s_grid.cl");
    const std::string iq3_s_grid_src = read_file("iq3_s_grid.cl");
    const std::string iq3_xxs_grid_src = read_file("iq3_xxs_grid.cl");
    const std::string iq4_xs_grid_src = read_file("iq4_xs_grid.cl");
#endif

    // gemm_noshuffle_q2_0_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q2_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q2_0_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q2_0_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_0_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_q2_0_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q2_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q2_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q2_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q2_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q2_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q2_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q2_0_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_Q2_0_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8 || nsg == 16 || nsg == 32) {
                backend_ctx->mul_mat.q2_0_mv_nsg = nsg;
            }
        }
        for (int wide = 0; wide < 2; ++wide) {
            const std::string opts = compile_opts + " -DQ2_0_MV_WIDE=" + std::to_string(wide);
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_q2_0_f32", &err);
            CL_CHECK(err);
            CL_CHECK(clReleaseProgram(prog));
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            size_t workgroup = 512;
            while (workgroup > max_workgroup) {
                workgroup /= 2;
            }
            GGML_ASSERT(workgroup >= 64);
            if (wide) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_wide = kernel;
                backend_ctx->mul_mat.q2_0_mv_workgroup_size_wide = workgroup;
            } else {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32 = kernel;
                backend_ctx->mul_mat.q2_0_mv_workgroup_size = workgroup;
            }
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_s_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_s_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_s_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq2_s_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_xs_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_xs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_xs_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq2_xs_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_xxs_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_xxs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_xxs_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq2_xxs_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_xxs_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xxs_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq2_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq2_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq2_xxs_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ2_XXS_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq2_xxs_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ2_XXS_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq2_xxs_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq2_xxs_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq2_xxs_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq2_xxs_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq2_xxs_f32 = kernel;
                cl_kernel export_grid = clCreateKernel(prog, "kernel_iq2_xxs_grid_export", &err);
                CL_CHECK(err);
                backend_ctx->iq2_xxs_grid_buffer.allocate(backend_ctx->context, 512*sizeof(cl_uint));
                CL_CHECK(clSetKernelArg(export_grid, 0, sizeof(cl_mem), &backend_ctx->iq2_xxs_grid_buffer.buffer));
                size_t global[] = { 512 };
                size_t local[] = { 64 };
                cl_event evt;
                CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, export_grid, 1, nullptr, global, local, 0, nullptr, &evt));
                CL_CHECK(clWaitForEvents(1, &evt));
                CL_CHECK(clReleaseEvent(evt));
                CL_CHECK(clReleaseKernel(export_grid));
                CL_CHECK(clReleaseProgram(prog));

                cl_image_format format = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc desc = {};
                desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                desc.image_width = 512;
                desc.buffer = backend_ctx->iq2_xxs_grid_buffer.buffer;
                backend_ctx->iq2_xxs_grid_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
                CL_CHECK(err);
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq2_xxs_mv_nsg > 1);
            backend_ctx->mul_mat.iq2_xxs_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_xs_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_xs_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq2_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq2_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq2_xs_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ2_XS_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq2_xs_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ2_XS_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq2_xs_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq2_xs_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq2_xs_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq2_xs_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq2_xs_f32 = kernel;
                cl_kernel export_grid = clCreateKernel(prog, "kernel_iq2_xs_grid_export", &err);
                CL_CHECK(err);
                backend_ctx->iq2_xs_grid_buffer.allocate(backend_ctx->context, 1024*sizeof(cl_uint));
                CL_CHECK(clSetKernelArg(export_grid, 0, sizeof(cl_mem), &backend_ctx->iq2_xs_grid_buffer.buffer));
                size_t global[] = { 1024 };
                size_t local[] = { 64 };
                cl_event evt;
                CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, export_grid, 1, nullptr, global, local, 0, nullptr, &evt));
                CL_CHECK(clWaitForEvents(1, &evt));
                CL_CHECK(clReleaseEvent(evt));
                CL_CHECK(clReleaseKernel(export_grid));
                CL_CHECK(clReleaseProgram(prog));

                cl_image_format format = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc desc = {};
                desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                desc.image_width = 1024;
                desc.buffer = backend_ctx->iq2_xs_grid_buffer.buffer;
                backend_ctx->iq2_xs_grid_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
                CL_CHECK(err);
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq2_xs_mv_nsg > 1);
            backend_ctx->mul_mat.iq2_xs_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq2_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq2_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq2_s_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq2_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq2_s_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq2_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq2_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq2_s_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ2_S_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq2_s_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ2_S_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq2_s_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq2_s_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq2_s_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq2_s_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq2_s_f32 = kernel;
                cl_kernel export_grid = clCreateKernel(prog, "kernel_iq2_s_grid_export", &err);
                CL_CHECK(err);
                backend_ctx->iq2_s_grid_buffer.allocate(backend_ctx->context, 2048*sizeof(cl_uint));
                CL_CHECK(clSetKernelArg(export_grid, 0, sizeof(cl_mem), &backend_ctx->iq2_s_grid_buffer.buffer));
                size_t global[] = { 2048 };
                size_t local[] = { 64 };
                cl_event evt;
                CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, export_grid, 1, nullptr, global, local, 0, nullptr, &evt));
                CL_CHECK(clWaitForEvents(1, &evt));
                CL_CHECK(clReleaseEvent(evt));
                CL_CHECK(clReleaseKernel(export_grid));
                CL_CHECK(clReleaseProgram(prog));

                cl_image_format format = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc desc = {};
                desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                desc.image_width = 2048;
                desc.buffer = backend_ctx->iq2_s_grid_buffer.buffer;
                backend_ctx->iq2_s_grid_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
                CL_CHECK(err);
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq2_s_mv_nsg > 1);
            backend_ctx->mul_mat.iq2_s_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq1_s_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq1_s_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq1_s_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq1_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq1_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq1_s_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_s_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq1_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq1_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq1_s_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ1_S_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq1_s_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ1_S_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq1_s_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq1_s_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq1_s_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq1_s_f32 = kernel;
                cl_kernel export_grid = clCreateKernel(prog, "kernel_iq1_s_grid_export", &err);
                CL_CHECK(err);
                backend_ctx->iq1_s_grid_buffer.allocate(backend_ctx->context, 2048*sizeof(cl_uint));
                CL_CHECK(clSetKernelArg(export_grid, 0, sizeof(cl_mem), &backend_ctx->iq1_s_grid_buffer.buffer));
                size_t global[] = { 2048 };
                size_t local[] = { 64 };
                cl_event evt;
                CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, export_grid, 1, nullptr, global, local, 0, nullptr, &evt));
                CL_CHECK(clWaitForEvents(1, &evt));
                CL_CHECK(clReleaseEvent(evt));
                CL_CHECK(clReleaseKernel(export_grid));
                CL_CHECK(clReleaseProgram(prog));

                cl_image_format format = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc desc = {};
                desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                desc.image_width = 2048;
                desc.buffer = backend_ctx->iq1_s_grid_buffer.buffer;
                backend_ctx->iq1_s_grid_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
                CL_CHECK(err);
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq1_s_mv_nsg > 1);
            backend_ctx->mul_mat.iq1_s_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq1_m_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq1_m_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq1_m_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_m_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_m_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq1_m_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq1_m_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq1_m_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq1_m_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq1_m_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq1_m_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq1_m_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ1_M_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq1_m_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ1_M_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq1_m_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq1_s_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq1_m_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq1_m_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq1_m_f32 = kernel;
                CL_CHECK(clReleaseProgram(prog));
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq1_m_mv_nsg > 1);
            backend_ctx->mul_mat.iq1_m_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq3_s_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq3_s_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq3_s_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq3_s_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_s_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq3_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq3_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq3_s_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_s_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_s_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq3_s_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq3_s_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq3_s_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ3_S_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq3_s_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ3_S_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq3_s_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq3_s_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq3_s_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq3_s_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq3_s_f32 = kernel;
                cl_kernel export_grid = clCreateKernel(prog, "kernel_iq3_s_grid_export", &err);
                CL_CHECK(err);
                backend_ctx->iq3_s_grid_buffer.allocate(backend_ctx->context, 512*sizeof(cl_uint));
                CL_CHECK(clSetKernelArg(export_grid, 0, sizeof(cl_mem), &backend_ctx->iq3_s_grid_buffer.buffer));
                size_t global[] = { 512 };
                size_t local[] = { 64 };
                cl_event evt;
                CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, export_grid, 1, nullptr, global, local, 0, nullptr, &evt));
                CL_CHECK(clWaitForEvents(1, &evt));
                CL_CHECK(clReleaseEvent(evt));
                CL_CHECK(clReleaseKernel(export_grid));
                CL_CHECK(clReleaseProgram(prog));

                cl_image_format format = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc desc = {};
                desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                desc.image_width = 512;
                desc.buffer = backend_ctx->iq3_s_grid_buffer.buffer;
                backend_ctx->iq3_s_grid_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
                CL_CHECK(err);
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq3_s_mv_nsg > 1);
            backend_ctx->mul_mat.iq3_s_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq3_xxs_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq3_xxs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq3_xxs_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq3_xxs_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq3_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq3_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq3_xxs_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq3_xxs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq3_xxs_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq3_xxs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq3_xxs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq3_xxs_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ3_XXS_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq3_xxs_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ3_XXS_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq3_xxs_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq3_xxs_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq3_xxs_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq3_xxs_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq3_xxs_f32 = kernel;
                cl_kernel export_grid = clCreateKernel(prog, "kernel_iq3_xxs_grid_export", &err);
                CL_CHECK(err);
                backend_ctx->iq3_xxs_grid_buffer.allocate(backend_ctx->context, 256*sizeof(cl_uint));
                CL_CHECK(clSetKernelArg(export_grid, 0, sizeof(cl_mem), &backend_ctx->iq3_xxs_grid_buffer.buffer));
                size_t global[] = { 256 };
                size_t local[] = { 64 };
                cl_event evt;
                CL_CHECK(clEnqueueNDRangeKernel(backend_ctx->queue, export_grid, 1, nullptr, global, local, 0, nullptr, &evt));
                CL_CHECK(clWaitForEvents(1, &evt));
                CL_CHECK(clReleaseEvent(evt));
                CL_CHECK(clReleaseKernel(export_grid));
                CL_CHECK(clReleaseProgram(prog));

                cl_image_format format = { CL_R, CL_UNSIGNED_INT32 };
                cl_image_desc desc = {};
                desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                desc.image_width = 256;
                desc.buffer = backend_ctx->iq3_xxs_grid_buffer.buffer;
                backend_ctx->iq3_xxs_grid_image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
                CL_CHECK(err);
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq3_xxs_mv_nsg > 1);
            backend_ctx->mul_mat.iq3_xxs_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq4_xs_q8_1_dp4a
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq4_xs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq4_xs_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq4_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        prog = build_program_from_source(backend_ctx, (iq4_xs_grid_src + kernel_src).c_str(), compile_opts + " -DTILESIZE_N=8");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a_narrow = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq4_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq4_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq4_xs_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, (iq4_xs_grid_src + kernel_src).c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_xs_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq4_xs_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq4_xs_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq4_xs_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_IQ4_XS_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.iq4_xs_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DIQ4_XS_MV_NSG=" + std::to_string(backend_ctx->mul_mat.iq4_xs_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, (iq4_xs_grid_src + kernel_src).c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_iq4_xs_f32", &err);
            CL_CHECK(err);
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.iq4_xs_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_iq4_xs_f32 = kernel;
                CL_CHECK(clReleaseProgram(prog));
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            CL_CHECK(clReleaseProgram(prog));
            GGML_ASSERT(backend_ctx->mul_mat.iq4_xs_mv_nsg > 1);
            backend_ctx->mul_mat.iq4_xs_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q3_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q3_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q3_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q3_k_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q3_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q3_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q3_k_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_Q3_K_MV_R")) {
            const int rows = atoi(env);
            if (rows == 1 || rows == 2 || rows == 4) {
                backend_ctx->mul_mat.q3_k_mv_rows = rows;
            }
        }
        if (const char * env = getenv("GGML_OPENCL_Q3_K_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.q3_k_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DQ3_K_MV_R=" + std::to_string(backend_ctx->mul_mat.q3_k_mv_rows) +
                                     " -DQ3_K_MV_NSG=" + std::to_string(backend_ctx->mul_mat.q3_k_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_q3_k_f32", &err);
            CL_CHECK(err);
            CL_CHECK(clReleaseProgram(prog));
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.q3_k_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q3_k_f32 = kernel;
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            GGML_ASSERT(backend_ctx->mul_mat.q3_k_mv_nsg > 1);
            backend_ctx->mul_mat.q3_k_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q2_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q2_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q2_k_f32.cl");
#endif
        if (const char * env = getenv("GGML_OPENCL_Q2_K_MV_R")) {
            const int rows = atoi(env);
            if (rows == 1 || rows == 2 || rows == 4) {
                backend_ctx->mul_mat.q2_k_mv_rows = rows;
            }
        }
        if (const char * env = getenv("GGML_OPENCL_Q2_K_MV_NSG")) {
            const int nsg = atoi(env);
            if (nsg == 1 || nsg == 2 || nsg == 4 || nsg == 8) {
                backend_ctx->mul_mat.q2_k_mv_nsg = nsg;
            }
        }
        for (;;) {
            const std::string opts = compile_opts + " -DQ2_K_MV_R=" + std::to_string(backend_ctx->mul_mat.q2_k_mv_rows) +
                                     " -DQ2_K_MV_NSG=" + std::to_string(backend_ctx->mul_mat.q2_k_mv_nsg);
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            cl_kernel kernel = clCreateKernel(prog, "kernel_gemv_noshuffle_q2_k_f32", &err);
            CL_CHECK(err);
            CL_CHECK(clReleaseProgram(prog));
            size_t max_workgroup;
            CL_CHECK(clGetKernelWorkGroupInfo(kernel, backend_ctx->device, CL_KERNEL_WORK_GROUP_SIZE, sizeof(max_workgroup), &max_workgroup, nullptr));
            if (64*(size_t)backend_ctx->mul_mat.q2_k_mv_nsg <= max_workgroup) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_k_f32 = kernel;
                break;
            }
            CL_CHECK(clReleaseKernel(kernel));
            GGML_ASSERT(backend_ctx->mul_mat.q2_k_mv_nsg > 1);
            backend_ctx->mul_mat.q2_k_mv_nsg /= 2;
        }
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_general
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable "
                                       " -DSIMDGROUP_WIDTH=" +
                                       std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X) {
            CL_gemv_compile_opts += " -DGGML_CL_A6X_CONSTFOLD_FIX";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv_general {
            #include "gemv_noshuffle_q4_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv_general = read_file("gemv_noshuffle_q4_0_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_mc3", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_splitk", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle
    {
        // Gemv 2048, 16384
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=2048 "
            " -DBLOCK_STRIDE_A=16384 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv {
            #include "gemv_noshuffle_q4_0_f32_spec.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv = read_file("gemv_noshuffle_q4_0_f32_spec.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_4096 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Gemv 2048, 16384
        CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=2048 "
            " -DBLOCK_STRIDE_A=16384 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_11008 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Gemv 5504, 44032
        CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=5504 "
            " -DBLOCK_STRIDE_A=44032 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_11008_1_4096 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");

        // Gemv 16000, 128000
        CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -DLINE_STRIDE_A=16000 "
            " -DBLOCK_STRIDE_A=128000 "
            " -DSIMDGROUP_WIDTH=" +
            std::to_string(backend_ctx->adreno_wave_size);

        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

        prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32000_1_4096 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mat_Ab_Bi_8x4
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemm {
            #include "gemm_noshuffle_q4_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemm = read_file("gemm_noshuffle_q4_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemm.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q4_0_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q4_0_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans =
                clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_32b_trans", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk =
                clCreateKernel(prog, "kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_0_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_0_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_noshuffle_q4_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_1_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_1_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAT ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_1_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_1_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_1_f32_mc3", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_0_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_0_q8_1_dp4a (dp4a dense q5_0 prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_0_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a_wimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_0_q8_1_dp4a_wimg", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q5_0_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q5_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q5_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_0_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_0_f32_splitk", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_1_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_1_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_1_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q5_1_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q5_1_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q5_1_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_1_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_1_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq4_nl_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq4_nl_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq4_nl_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_nl_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_iq4_nl_q8_1_dp4a (dp4a dense IQ4_NL prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_iq4_nl_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_iq4_nl_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_0_q8_1_dp4a (dp4a dense q4_0 prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_0_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_act_vload4 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_0_q8_1_dp4a_act_vload4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_iq4_nl_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_iq4_nl_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_iq4_nl_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_iq4_nl_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_iq4_nl_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_q8_0_f32_8x4
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q8_0_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q8_0_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q8_0_f32_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin = nullptr;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q8_0_f32_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_f32_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q8_0_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemv_noshuffle_general_q8_0_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable "
                                       " -DSIMDGROUP_WIDTH=" +
                                       std::to_string(backend_ctx->adreno_wave_size);
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAT ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src_CL_gemv_general {
            #include "gemv_noshuffle_q8_0_f32.cl.h"
        };
#else
        const std::string kernel_src_CL_gemv_general = read_file("gemv_noshuffle_q8_0_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src_CL_gemv_general.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_splitk = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32_splitk", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_mc = clCreateKernel(prog, "kernel_gemv_noshuffle_q8_0_f32_mc", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_r1 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_r1", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_kimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_kimg", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_f32_cok", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_k_q8_1_dp4a (dp4a dense prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_k_q8_1_dp4a.cl");
#endif
        // X1 uses a smaller N tile to reduce local memory and register use.
        int tile_n = (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E) ? 8 : 32;
        if (const char * e = getenv("GGML_OPENCL_Q4K_DP4A_TS")) { tile_n = atoi(e); }
        GGML_ASSERT(tile_n >= 4 && tile_n <= 64 && tile_n % 4 == 0);
        backend_ctx->tile_n_dp4a_q4_k = tile_n;
        std::string dp4a_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(tile_n);
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), dp4a_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_act_vload4 = clCreateKernel(prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_act_vload4", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // Compile a smaller N tile to avoid unused columns in small batches.
        int tile_n_narrow = MIN(tile_n, 16);
        if (const char * e = getenv("GGML_OPENCL_Q4_K_DP4A_TS_NARROW")) { tile_n_narrow = atoi(e); }
        GGML_ASSERT(tile_n_narrow >= 4 && tile_n_narrow <= 64 && tile_n_narrow % 4 == 0);
        if (const char * e = getenv("GGML_OPENCL_Q4_K_DP4A_NARROW_MAX")) {
            backend_ctx->max_n_dp4a_narrow_q4_k = atoi(e);
        }
        backend_ctx->tile_n_dp4a_narrow_q4_k = tile_n_narrow;
        if (tile_n_narrow != tile_n) {
            std::string narrow_opts = compile_opts + " -DTILESIZE_N=" + std::to_string(tile_n_narrow);
            cl_program narrow_prog = build_program_from_source(backend_ctx, kernel_src.c_str(), narrow_opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow = clCreateKernel(narrow_prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a", &err), err));
            CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg = clCreateKernel(narrow_prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg", &err), err));
            CL_CHECK(clReleaseProgram(narrow_prog));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q8_0_q8_1_dp4a (dp4a dense q8_0 prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q8_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q8_0_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_act_vload4 = clCreateKernel(prog, "kernel_gemm_noshuffle_q8_0_q8_1_dp4a_act_vload4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_k_q8_1_dp4a (dp4a dense prefill GEMM for q5_K)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_k_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4 = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q6_k_q8_1_dp4a (dp4a dense prefill GEMM for q6_K ffn_down/output)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_q8_1_dp4a.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_act_vload4 = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a_act_vload4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // quant_a_q8_1 (plain activation q8_1 pre-pass for the dense dp4a GEMM)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "quant_a_q8_1.cl.h"
        };
#else
        const std::string kernel_src = read_file("quant_a_q8_1.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_quant_a_q8_1 = clCreateKernel(prog, "kernel_quant_a_q8_1", &err), err));
        if (use_adreno_bin_kernels(backend_ctx)) {
            CL_CHECK((backend_ctx->mul_mat.kernel_quant_b_q8_1_dp4a_a7 = clCreateKernel(prog, "kernel_quant_b_q8_1_dp4a_a7", &err), err));
            ggml_cl_a7_dp4a_gemm & g_q4_0 = backend_ctx->mul_mat.a7_dp4a_q4_0;
            load_a7_dp4a_gemm(backend_ctx, g_q4_0, "gemm_noshuffle_q4_0_q8_1_dp4a_ila_a7", 320, false, 32, 0, 8);
            if (g_q4_0.gemm) {
                cl_uint zero = 0;
                CL_CHECK(clSetKernelArg(g_q4_0.gemm,  9, sizeof(cl_uint), &zero));
                CL_CHECK(clSetKernelArg(g_q4_0.gemm, 10, sizeof(cl_uint), &zero));
            }
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_K, "gemm_noshuffle_q4_k_q8_1_dp4a_ila_a7", 320, false, 256, 0, 0);
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q6_K, "gemm_noshuffle_q6_k_q8_1_dp4a_ila_a7", 384, true,  256, 2, 32);
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q5_K, "gemm_noshuffle_q5_k_q8_1_dp4a_ila_a7", 320, false, 256, 0, 0);
            load_a7_dp4a_gemm(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q8_0, "gemm_noshuffle_q8_0_q8_1_dp4a_ila_a7", 320, true,  256, 1, 128);
        }
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_k_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }
        if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A6X) {
            CL_gemv_compile_opts += " -DGGML_CL_A6X_CONSTFOLD_FIX";
        }
        // dequant-once-per-block mc3 verify GEMV
        if (getenv("GGML_OPENCL_Q4_K_MC3_DQ")) {
            CL_gemv_compile_opts += " -DQ4K_MC3_DEQUANT_ONCE ";
        }
        // LM-staged dequant mc3 verify GEMV, stages the dequantized
        // q4_K weights in __local instead of regs
        if (getenv("GGML_OPENCL_Q4_K_MC3_LDS")) {
            CL_gemv_compile_opts += " -DQ4K_MC3_DEQUANT_LDS ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32.cl");
#endif

        // kernel_gemv_noshuffle_q4_k_f32_mc3 follows kernel_gemv_splitk_reduce_f32, which calls subgroup builtins
        cl_program prog = nullptr;

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32 = cl_create_kernel_for(backend_ctx, kernel_src, CL_gemv_compile_opts, prog, 1, "kernel_gemv_noshuffle_q4_k_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_mc3 = cl_create_kernel_for(backend_ctx, kernel_src, CL_gemv_compile_opts, prog, 5, "kernel_gemv_noshuffle_q4_k_f32_mc3", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_splitk = cl_create_kernel_for(backend_ctx, kernel_src, CL_gemv_compile_opts, prog, 3, "kernel_gemv_noshuffle_q4_k_f32_splitk", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 = cl_create_kernel_for(backend_ctx, kernel_src, CL_gemv_compile_opts, prog, 4, "kernel_gemv_splitk_reduce_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu = cl_create_kernel_for(backend_ctx, kernel_src, CL_gemv_compile_opts, prog, 2, "kernel_gemv_noshuffle_q4_k_f32_glu", &err), err));
        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }

        // The base and fused GLU GEMVs again, reading the bin (32b-transposed) q4_K plane
        // (-DQ4K_BIN). Not fatal: without them the bin layout keeps the one-row GEMV and the
        // unfused GLU. GGML_OPENCL_Q4_K_BIN_GEMV2=0 skips them, and so do devices that
        // build one program per kernel (both kernels share this program).
        backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin     = nullptr;
        backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin = nullptr;
        backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4 = nullptr;
        backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4_glu = nullptr;
        static const bool bin_gemv2_off = [] {
            const char * e = getenv("GGML_OPENCL_Q4_K_BIN_GEMV2");
            return e && e[0] == '0';
        }();
        if (!bin_gemv2_off && backend_ctx->has_vector_subgroup_broadcast && !backend_ctx->split_kernel_programs) {
            cl_program prog_bin = build_program_from_source(backend_ctx, kernel_src.c_str(),
                                                            CL_gemv_compile_opts + " -DQ4K_BIN", false);
            if (prog_bin) {
                cl_kernel kb = clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q4_k_f32", &err);
                cl_kernel kg = err == CL_SUCCESS ? clCreateKernel(prog_bin, "kernel_gemv_noshuffle_q4_k_f32_glu", &err) : nullptr;
                if (err == CL_SUCCESS) {
                    backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin     = kb;
                    backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin = kg;
                    // Four rows per lane, all operands images: default on X1E and the 850 (not the
                    // 840, where it is slower); GGML_OPENCL_Q4K_BIN_R4=0/1 turns it off/on.
                    const char * r4_env = getenv("GGML_OPENCL_Q4K_BIN_R4");
                    const bool r4 = (r4_env && r4_env[0]) ? r4_env[0] != '0' :
                                    backend_ctx->adreno_gen == ADRENO_GPU_GEN::X1E ||
                                    strstr(backend_ctx->device_name.c_str(), "850") != nullptr;
                    if (r4) {
                        cl_int err4;
                        cl_kernel k4 = clCreateKernel(prog_bin, "kernel_gemv_q4_k_bin_r4", &err4);
                        cl_kernel k4g = err4 == CL_SUCCESS ? clCreateKernel(prog_bin, "kernel_gemv_q4_k_bin_r4_glu", &err4) : nullptr;
                        if (err4 == CL_SUCCESS) {
                            backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4     = k4;
                            backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4_glu = k4g;
                        } else if (k4) {
                            clReleaseKernel(k4);
                        }
                    }
                } else if (kb) {
                    clReleaseKernel(kb);
                }
                CL_CHECK(clReleaseProgram(prog_bin));
            }
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q4_K_f32_tiled_dp4a
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q4_K_f32_tiled_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q4_K_f32_tiled_dp4a.cl");
#endif
        std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_K_f32_tiled_dp4a =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q4_K_f32_tiled_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        if (backend_ctx->has_vector_subgroup_broadcast) {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q4_k_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans =
                clCreateKernel(prog, "gemv_noshuffle_q4_k_f32_32b_trans", &err), err));
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk =
                clCreateKernel(prog, "gemv_noshuffle_q4_k_f32_32b_trans_splitk", &err);
            if (err != CL_SUCCESS) {
                backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk = nullptr;
            }
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_k_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_k_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    std::string CL_moe_compile_opts = std::string("-cl-std=") + opencl_c_std +
            " -cl-mad-enable "
            " -cl-fast-relaxed-math";
    // The MoE GEMMs (f32 and dp4a) get wrong values from the start of their local tiles on
    // the E17 compiler (Adreno 850); see MOE_LM_PAD in those kernels.
    if (adreno_e17_compiler_quirks(backend_ctx)) {
        CL_moe_compile_opts += " -DMOE_LM_PAD=1";
    }

    // gemv_noshuffle_q4_k_f32_o4 - 4-output-per-WI variant for the long-vocab
    // q4_K lm_head/embed GEMV (shares one activation read across 4 output rows).
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_k_f32_o4.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32_o4.cl");
#endif
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }
        cl_program prog = build_program_from_source(
            backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_o4 = clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_o4", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q4_k_f32_tiled - tiled-wide canonical layout, default ON
    // (opt out: GGML_OPENCL_Q4K_GEMV_TILED=0; separate convert + GEMV; weights via __global).
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q4_k_f32_tiled.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q4_k_f32_tiled.cl");
#endif
        std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_tiled", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled2 =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q4_k_f32_tiled2", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q4_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q4_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q4_1_f32_ns.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_1_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q4_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_1_f32_ns.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q4_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_1_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_1_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_1_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemv_moe_mxfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_mxfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_mxfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32 = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_mxfp4_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32 = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q4_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q4_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q4_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_0_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q4_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q4_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_0_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_0_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_0_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q8_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q8_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q8_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_0_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q8_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_f16_f32_ns (f16 / bf16 experts)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_f16_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_f16_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_f16_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_f16_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q5_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q5_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q5_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q5_0_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q5_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q5_0_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_0_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_0_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q5_0_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q5_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q5_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q5_1_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q5_1_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q5_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q5_1_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_1_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_1_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q5_1_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q4_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q4_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q4_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_k_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q4_k_f32_ns_wimg = clCreateKernel(prog, "kernel_gemv_moe_q4_k_f32_ns_wimg", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q4_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_k_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_k_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_k_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_k_q8_1_dp4a (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_k_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_q4_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // Two-rows-per-lane build (-DMOE_RB2), taken where the 128-row tile divides ne01.
        // GGML_OPENCL_MOE_RB2=0 opts out.
        if (!(getenv("GGML_OPENCL_MOE_RB2") && getenv("GGML_OPENCL_MOE_RB2")[0] == '0')) {
            const std::string o_rb2 = CL_moe_compile_opts + " -DMOE_RB2";
            cl_program p_rb2 = build_program_from_source(backend_ctx, kernel_src.c_str(), o_rb2.c_str());
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_rb2 = clCreateKernel(p_rb2, "kernel_gemm_moe_q4_k_q8_1_dp4a", &err), err));
            CL_CHECK(clReleaseProgram(p_rb2));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q4_k_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_k_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_k_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_q8_1_dp4a (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *) backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog = build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);
                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_q8_1_dp4a_ldck_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_q8_1_dp4a_ila_ldck", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_ldck_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a_ila_ldck", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_mxfp4_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_0_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_0_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_0_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_1_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_1_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_1_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_0_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_0_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_0_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_1_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_1_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_1_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_k_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_k_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_k_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_1_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_1_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_1_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_0_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_0_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_0_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_0_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_1_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_1_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_1_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_1_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_k_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_k_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_k_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_k_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q5_k_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q5_k_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q5_k_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q6_k_q8_1_dp4a_malu_bin (malu int8 prefill GEMM, A850)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_malu_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q6_k_q8_1_dp4a_ila_malu", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_malu_bin = clCreateKernel(prog, "kernel_gemm_moe_q6_k_q8_1_dp4a_ila_malu", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q4_0_q8_1_dp4a (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q4_0_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q4_0_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_q4_0_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        const std::string opts_q41 = CL_moe_compile_opts + " -DMOE_Q41";
        cl_program prog_q41 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts_q41.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a = clCreateKernel(prog_q41, "kernel_gemm_moe_q4_1_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog_q41));

        // Two-rows-per-lane builds of both (-DMOE_RB2), taken where the 128-row tile divides ne01.
        // GGML_OPENCL_MOE_RB2=0 opts out.
        if (!(getenv("GGML_OPENCL_MOE_RB2") && getenv("GGML_OPENCL_MOE_RB2")[0] == '0')) {
            const std::string o40 = CL_moe_compile_opts + " -DMOE_RB2";
            const std::string o41 = CL_moe_compile_opts + " -DMOE_RB2 -DMOE_Q41";
            cl_program p40 = build_program_from_source(backend_ctx, kernel_src.c_str(), o40.c_str());
            cl_program p41 = build_program_from_source(backend_ctx, kernel_src.c_str(), o41.c_str());
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_rb2 = clCreateKernel(p40, "kernel_gemm_moe_q4_0_q8_1_dp4a", &err), err));
            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_1_q8_1_dp4a_rb2 = clCreateKernel(p41, "kernel_gemm_moe_q4_1_q8_1_dp4a", &err), err));
            CL_CHECK(clReleaseProgram(p40));
            CL_CHECK(clReleaseProgram(p41));
        }
        GGML_LOG_CONT(".");
    }

    // gemm_moe_iq4_xs_q8_1_dp4a (dp4a prefill GEMM over AoS iq4_xs experts)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_iq4_xs_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_iq4_xs_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_iq4_xs_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_iq4_xs_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *) backend_ctx->get_adreno_bin_kernel("gemm_moe_q4_0_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog = build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);
                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q4_0_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q4_0_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q8_1_dp4a (generic dp4a MoE GEMM; MOE_QT=80 -> q8_0 expert variant)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q8_1_dp4a.cl");
#endif
        const std::string opts80 = CL_moe_compile_opts + " -DMOE_QT=80";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts80.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q80 = clCreateKernel(prog, "kernel_gemm_moe_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        const std::string opts50 = CL_moe_compile_opts + " -DMOE_QT=50";
        cl_program prog50 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts50.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q50 = clCreateKernel(prog50, "kernel_gemm_moe_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog50));

        const std::string opts5 = CL_moe_compile_opts + " -DMOE_QT=5";
        cl_program prog5 =
            build_program_from_source(backend_ctx, kernel_src.c_str(), opts5.c_str());
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q8_1_dp4a_q5k = clCreateKernel(prog5, "kernel_gemm_moe_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog5));
        GGML_LOG_CONT(".");
    }

    // moe_reorder_quant_a_q8_1 (fused reorder + q8_1 quant)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "moe_reorder_quant_a_q8_1.cl.h"
        };
#else
        const std::string kernel_src = read_file("moe_reorder_quant_a_q8_1.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_quant_a_q8_1 = clCreateKernel(prog, "kernel_moe_reorder_quant_a_q8_1", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // transpose_activation_q8 (per-tile transpose of q8_1 activations for the ldck dp4a GEMM)
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "transpose_activation_q8.cl.h"
        };
#else
        const std::string kernel_src = read_file("transpose_activation_q8.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_transpose_activation_q8 = clCreateKernel(prog, "kernel_transpose_activation_q8", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q5_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q5_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q5_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q5_k_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q5_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q5_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q5_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q5_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q5_k_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q5_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_moe_q6_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_q6_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_q6_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_q6_k_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_q6_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q6_k_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q6_k_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q6_k_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_q6_k_f32_ns", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q6_k_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q6_k_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_q6_k_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemm_moe_q6_k_q8_1_dp4a (dp4a q6_K MoE prefill GEMM)
    if (backend_ctx->has_integer_dot) {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_q6_k_q8_1_dp4a.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_q6_k_q8_1_dp4a.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a = clCreateKernel(prog, "kernel_gemm_moe_q6_k_q8_1_dp4a", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_q6_k_q8_1_dp4a_bin (dp4a prefill GEMM)
    if (backend_ctx->has_integer_dot) {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_q6_k_q8_1_dp4a_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_q6_k_q8_1_dp4a_bin = clCreateKernel(prog, "kernel_gemm_moe_q6_k_q8_1_dp4a_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemv_moe_mxfp4_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_moe_mxfp4_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_moe_mxfp4_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32_ns = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32_ns", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_gemv_moe_mxfp4_f32_ns_wimg = clCreateKernel(prog, "kernel_gemv_moe_mxfp4_f32_ns_wimg", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_moe_mxfp4_f32_ns
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_moe_mxfp4_f32_ns.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_moe_mxfp4_f32_ns.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

            CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
    }

    // gemm_moe_mxfp4_f32_ns_bin
    {
        size_t bin_size = 0;
        backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin = nullptr;

        if (use_adreno_bin_kernels(backend_ctx)) {
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_moe_mxfp4_f32_ns_ila", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, CL_moe_compile_opts, bin_size);

                CL_CHECK((backend_ctx->mul_mat_id.kernel_gemm_moe_mxfp4_f32_ns_bin = clCreateKernel(prog, "kernel_gemm_moe_mxfp4_f32_ns_ila", &err), err));
                CL_CHECK(clReleaseProgram(prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // moe_reorder_b
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "moe_reorder_b.cl.h"
        };
#else
        const std::string kernel_src = read_file("moe_reorder_b.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_b = clCreateKernel(prog, "kernel_moe_reorder_b", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16 = clCreateKernel(prog, "kernel_moe_reorder_b_f16", &err), err));
        CL_CHECK((backend_ctx->mul_mat_id.kernel_moe_reorder_b_f16_packed = clCreateKernel(prog, "kernel_moe_reorder_b_f16_packed", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        if (backend_ctx->has_vector_subgroup_broadcast) {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q6_k_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans =
                clCreateKernel(prog, "kernel_gemv_noshuffle_q6_k_f32_32b_trans", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q6_k_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q6_k_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin = nullptr;
    backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin = nullptr;
    {
        if (backend_ctx->has_vector_subgroup_broadcast) {
            std::string opts = std::string("-cl-std=") + opencl_c_std +
                                           " -cl-mad-enable "
                                           " -DSIMDGROUP_WIDTH=" +
                                           std::to_string(backend_ctx->adreno_wave_size);
#ifdef GGML_OPENCL_EMBED_KERNELS
            const std::string kernel_src {
                #include "gemv_noshuffle_q5_k_f32_32b_trans.cl.h"
            };
#else
            const std::string kernel_src = read_file("gemv_noshuffle_q5_k_f32_32b_trans.cl");
#endif
            cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), opts);
            CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans =
                clCreateKernel(prog, "gemv_noshuffle_q5_k_f32_32b_trans", &err), err));
            CL_CHECK(clReleaseProgram(prog));
            GGML_LOG_CONT(".");
        }

        if (use_adreno_bin_kernels(backend_ctx)) {
            size_t bin_size = 0;
            const char * kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q5_k_f32_32b_trans_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q5_k_f32_32b_trans_ila_a7", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }

            kernel_bin = (const char *)backend_ctx->get_adreno_bin_kernel("gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8", &bin_size);
            if (kernel_bin && bin_size > 0) {
                cl_program bin_prog =
                    build_program_from_binary(backend_ctx->context, backend_ctx->device, kernel_bin, "", bin_size);

                CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin =
                    clCreateKernel(bin_prog, "kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8", &err), err));
                CL_CHECK(clReleaseProgram(bin_prog));
                GGML_LOG_CONT(".");
            }
        }
    }

    // gemv_noshuffle_q6_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q6_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32.cl");
#endif

        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAT ";
        }

        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_mc3", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q6_k_f32_o4 - 4-output-per-WI variant, opt-in via
    // GGML_OPENCL_Q6K_GEMV_O4=1 (~3x fewer dispatches on long-vocab lm_head).
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q6_k_f32_o4.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32_o4.cl");
#endif

        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAT ";
        }

        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4 = clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_o4", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // Global-read variant: weights read from __global coalesced instead of
        // image1d_buffer (the texture cache caps the streaming lm_head read
        // bandwidth). Opt-in via GGML_OPENCL_Q6K_GEMV_O4_GLOBAL.
        cl_program prog_g = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts + " -DQ6K_O4_GLOBAL");
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4_global =
            clCreateKernel(prog_g, "kernel_gemv_noshuffle_q6_K_f32_o4_global", &err), err));
        CL_CHECK(clReleaseProgram(prog_g));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q6_k_f32_tiled - tiled-wide canonical layout, default ON
    // (opt out: GGML_OPENCL_Q6K_GEMV_TILED=0; separate convert + GEMV; weights via __global).
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q6_k_f32_tiled.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q6_k_f32_tiled.cl");
#endif
        std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_tiled", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_h =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_tiled_h", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc3 =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_tiled_mc3", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc8 =
            clCreateKernel(prog, "kernel_gemv_noshuffle_q6_K_f32_tiled_mc8", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q6_k_f32_tiled - batched (N>1) GEMM over the same tiled-wide
    // canonical layout, so batched lm_head/embed stays correct + on GPU.
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_f32_tiled.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_f32_tiled.cl");
#endif
        std::string compile_opts = std::string("-cl-std=") + opencl_c_std + " -cl-mad-enable ";
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled =
            clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32_tiled", &err), err));
        CL_CHECK(clReleaseProgram(prog));

        // NTILES=4 launches local {64,4,1} = 256 threads. Some compilers reject
        // that with CL_INVALID_WORK_GROUP_SIZE. NTILES is compile-time, so the
        // smaller launches are separate programs, built only when 256 is illegal.
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2 = nullptr;
        backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1 = nullptr;
        backend_ctx->mul_mat.q6k_tiled_gemm_ntiles = 4;
        const size_t max4 = backend_ctx->get_kernel_workgroup_size(
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled);
        if (max4 < 256) {
            const auto build_ntiles = [&](int ntiles) -> cl_kernel {
                const std::string opts = compile_opts + " -DNTILES=" + std::to_string(ntiles);
                cl_program variant = build_program_from_source(
                    backend_ctx, kernel_src.c_str(), opts);
                if (variant == nullptr) {
                    return nullptr;
                }
                cl_int variant_err = CL_SUCCESS;
                cl_kernel variant_kernel = clCreateKernel(variant, "kernel_gemm_noshuffle_q6_K_f32_tiled", &variant_err);
                CL_CHECK(clReleaseProgram(variant));
                if (variant_err != CL_SUCCESS) {
                    if (variant_kernel) {
                        clReleaseKernel(variant_kernel);
                    }
                    return nullptr;
                }
                return variant_kernel;
            };

            int chosen = 0;
            size_t max2 = 0;
            size_t max1 = 0;
            backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2 = build_ntiles(2);
            if (backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2 != nullptr) {
                max2 = backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2);
                if (max2 >= 128) {
                    chosen = 2;
                }
            }
            if (chosen == 0) {
                backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1 = build_ntiles(1);
                if (backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1 != nullptr) {
                    max1 = backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1);
                    if (max1 >= 64) {
                        chosen = 1;
                    }
                }
            }
            backend_ctx->mul_mat.q6k_tiled_gemm_ntiles = chosen;
            if (chosen == 0) {
                GGML_LOG_ERROR("ggml_opencl: q6_K tiled GEMM has no legal work-group (max4=%zu max2=%zu max1=%zu)\n",
                               max4, max2, max1);
            } else {
                GGML_LOG_WARN("ggml_opencl: q6_K tiled GEMM NTILES=4 local {64,4,1} exceeds kernel max work-group; selected NTILES=%d (max4=%zu max2=%zu max1=%zu)\n",
                              chosen, max4, max2, max1);
            }
        }
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q6_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q6_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q6_k_f32.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), CL_moe_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok = clCreateKernel(prog, "kernel_gemm_noshuffle_q6_K_f32_cok", &err), err));
        backend_ctx->mul_mat.q6k_noshuffle_gemm_max_wg =
            backend_ctx->get_kernel_workgroup_size(backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32);
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemv_noshuffle_q5_k_f32
    {
        std::string CL_gemv_compile_opts = std::string("-cl-std=") + opencl_c_std +
                                       " -cl-mad-enable ";
        if (backend_ctx->has_vector_subgroup_broadcast) {
            CL_gemv_compile_opts += " -DVECTOR_SUB_GROUP_BROADCAST ";
        }

#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemv_noshuffle_q5_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemv_noshuffle_q5_k_f32.cl");
#endif

        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), CL_gemv_compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_k_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_mc3 = clCreateKernel(prog, "kernel_gemv_noshuffle_q5_k_f32_mc3", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_noshuffle_q5_k_f32
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_noshuffle_q5_k_f32.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_noshuffle_q5_k_f32.cl");
#endif
        cl_program prog = build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32 = clCreateKernel(prog, "kernel_gemm_noshuffle_q5_k_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // gemm_xmem_f16_f32_os8
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "gemm_xmem_f16_f32_os8.cl.h"
        };
#else
        const std::string kernel_src = read_file("gemm_xmem_f16_f32_os8.cl");
#endif
        cl_program prog =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_adreno_xmem_pack_src_f32 =
            clCreateKernel(prog, "adreno_xmem_pack_src_f32", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_adreno_xmem_prepack_weight_f16 =
            clCreateKernel(prog, "adreno_xmem_prepack_weight_f16", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_gemm_xmem_f16_f32_os8 =
            clCreateKernel(prog, "kernel_gemm_xmem_f16_f32_os8", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_adreno_xmem_store_dst_f32 =
            clCreateKernel(prog, "adreno_xmem_store_dst_f32", &err), err));
        CL_CHECK(clReleaseProgram(prog));
        GGML_LOG_CONT(".");
    }

    // mul_mm_f16_f32_attn_adreno
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_attn_adreno.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_attn_adreno.cl");
#endif
        // every kernel here calls subgroup builtins
        cl_program prog = nullptr;

        cl_int err_x8gi = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 1, "kernel_mul_mat_f16_f32_l4_x8_gqa4_img", &err_x8gi);
        if (err_x8gi != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img = nullptr; }

        // The compiler that needs the program split miscompiles permuted n=1 nr=[4,1] f16/bf16
        // here; the variant is optional and null-checked by the dispatch, so skip it there.
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img = nullptr;
        if (!backend_ctx->split_kernel_programs) {
            cl_int err_x8gi_r4 = CL_SUCCESS;
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img =
                cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 3, "kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img", &err_x8gi_r4);
            if (err_x8gi_r4 != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img = nullptr; }
        }

        cl_int err_r2dk256 = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 4, "kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img", &err_r2dk256);
        if (err_r2dk256 != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img = nullptr; }

        cl_int err_y8gi = CL_SUCCESS;
        backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img =
            cl_create_kernel_for(backend_ctx, kernel_src, compile_opts, prog, 2, "kernel_mul_mat_f16_f32_l4_y8_gqa_img", &err_y8gi);
        if (err_y8gi != CL_SUCCESS) { backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img = nullptr; }

        if (prog) {
            CL_CHECK(clReleaseProgram(prog));
        }
        GGML_LOG_CONT(".");
    }

    // mul_mm_f16_f32_kq_kqv
    {
#ifdef GGML_OPENCL_EMBED_KERNELS
        const std::string kernel_src {
            #include "mul_mm_f16_f32_kq_kqv.cl.h"
        };
#else
        const std::string kernel_src = read_file("mul_mm_f16_f32_kq_kqv.cl");
#endif
        cl_program prog_kqv =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts+" -DKQV ");
        cl_program prog_kq =
            build_program_from_source(backend_ctx, kernel_src.c_str(), compile_opts);

        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kqv = clCreateKernel(prog_kqv, "mul_mm_f16_f32_kqv", &err), err));
        CL_CHECK((backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kq = clCreateKernel(prog_kq, "mul_mm_f16_f32_kq", &err), err));
        CL_CHECK(clReleaseProgram(prog_kqv));
        CL_CHECK(clReleaseProgram(prog_kq));
        GGML_LOG_CONT(".");
    }

    load_cl_kernels_gemm_coopk(backend_ctx);
    load_cl_kernels_coopmat(backend_ctx);
#else
    GGML_UNUSED(backend_ctx);
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
}

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
bool ggml_cl_can_use_adreno_xmem_gemm_f16_f32(
        const ggml_backend_opencl_context * backend_ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        const ggml_tensor * dst) {
    if (!backend_ctx->adreno_xmem_gemm_enabled) {
        return false;
    }
    if (backend_ctx->gpu_family != GPU_FAMILY::ADRENO) {
        return false;
    }
    if ((src0->type != GGML_TYPE_F16 && src0->type != GGML_TYPE_BF16) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (!ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }
    if (src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[2]  != 1 || dst->ne[3]  != 1) {
        return false;
    }
    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int N = src1->ne[1];
    if (src1->ne[0] != K || dst->ne[0] != M || dst->ne[1] != N) {
        return false;
    }
    if (N <= 1 || M < 64 || N < 16 || K < 64) {
        return false;
    }
    if ((K % 8) != 0) {
        return false;
    }
    const int kpack = K / 4;
    const int npack = CEIL_DIV(M, 4);
    if (static_cast<size_t>(N) > backend_ctx->image2d_max_width ||
        static_cast<size_t>(kpack) > backend_ctx->image2d_max_height) {
        return false;
    }
    if (static_cast<size_t>(N) > backend_ctx->image2d_max_width ||
        static_cast<size_t>(npack) > backend_ctx->image2d_max_height) {
        return false;
    }
    return true;
}

void ggml_cl_mul_mat_f16_f32_adreno_xmem(
        ggml_backend_t backend,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int K = src0->ne[0];
    const int M = src0->ne[1];
    const int N = src1->ne[1];
    const int kpack = K / 4;
    const int npack = CEIL_DIV(M, 4);
    const int os = 8;
    // Pad weights to the 32-row tiles read by the xmem kernel.
    const int npack_padded = CEIL_DIV(npack, os)*os;

    const size_t xmem_bytes = 6144;
    const size_t weight_bytes = static_cast<size_t>(kpack) * static_cast<size_t>(npack_padded) * 4u * sizeof(cl_half4);

    backend_ctx->prealloc_adreno_xmem_const.allocate(backend_ctx->context, xmem_bytes);

    cl_image_format fmt = {};
    fmt.image_channel_order = CL_RGBA;
    fmt.image_channel_data_type = CL_HALF_FLOAT;

    // Scratch kept in the context: a fresh buffer the size of the packed weight on every call
    // costs far more host time than the GEMM itself takes on the GPU.
    cl_mem src_img = backend_ctx->adreno_xmem_src_img.get(backend_ctx->context, fmt, static_cast<size_t>(N), static_cast<size_t>(kpack));
    cl_mem dst_img = backend_ctx->adreno_xmem_dst_img.get(backend_ctx->context, fmt, static_cast<size_t>(N), static_cast<size_t>(npack));
    backend_ctx->prealloc_adreno_xmem_weight.allocate(backend_ctx->context, weight_bytes);
    cl_mem weights = backend_ctx->prealloc_adreno_xmem_weight.buffer;

    cl_kernel prepack = backend_ctx->mul_mat.kernel_adreno_xmem_prepack_weight_f16;
    CL_CHECK(clSetKernelArg(prepack, 0, sizeof(cl_mem),   &weights));
    CL_CHECK(clSetKernelArg(prepack, 1, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(prepack, 2, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(prepack, 3, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(prepack, 4, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(prepack, 5, sizeof(int),      &kpack));
    CL_CHECK(clSetKernelArg(prepack, 6, sizeof(int),      &npack_padded));
    CL_CHECK(clSetKernelArg(prepack, 7, sizeof(int),      &os));
    size_t lws = 256;
    size_t max_wg = backend_ctx->get_kernel_workgroup_size(prepack);
    if (lws > max_wg) {
        lws = max_wg;
    }
    size_t gws = CEIL_DIV(static_cast<size_t>(kpack) * static_cast<size_t>(npack_padded), lws) * lws;
    backend_ctx->enqueue_ndrange_kernel(prepack, 1, &gws, &lws, dst);

    cl_kernel pack_src = backend_ctx->mul_mat.kernel_adreno_xmem_pack_src_f32;
    CL_CHECK(clSetKernelArg(pack_src, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(pack_src, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(pack_src, 2, sizeof(cl_mem),   &src_img));
    CL_CHECK(clSetKernelArg(pack_src, 3, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(pack_src, 4, sizeof(int),      &N));
    size_t pack_src_lws[2] = { 16, 16 };
    size_t pack_src_gws[2] = {
        CEIL_DIV(static_cast<size_t>(N), pack_src_lws[0])*pack_src_lws[0],
        CEIL_DIV(static_cast<size_t>(kpack), pack_src_lws[1])*pack_src_lws[1]
    };
    backend_ctx->enqueue_ndrange_kernel(pack_src, 2, pack_src_gws, pack_src_lws, dst);

    cl_kernel gemm = backend_ctx->mul_mat.kernel_gemm_xmem_f16_f32_os8;
    CL_CHECK(clSetKernelArg(gemm, 0, sizeof(cl_mem), &weights));
    CL_CHECK(clSetKernelArg(gemm, 1, sizeof(cl_mem), &backend_ctx->prealloc_adreno_xmem_const.buffer));
    CL_CHECK(clSetKernelArg(gemm, 2, sizeof(cl_mem), &src_img));
    CL_CHECK(clSetKernelArg(gemm, 3, sizeof(cl_mem), &dst_img));
    CL_CHECK(clSetKernelArg(gemm, 4, sizeof(int),    &N));
    CL_CHECK(clSetKernelArg(gemm, 5, sizeof(int),    &npack));
    CL_CHECK(clSetKernelArg(gemm, 6, sizeof(int),    &kpack));
    const size_t z_values = CEIL_DIV(static_cast<size_t>(npack), static_cast<size_t>(os));
    size_t gemm_lws[3] = { 64, 1, 1 };
    size_t gemm_gws[3] = {
        z_values*gemm_lws[0],
        CEIL_DIV(static_cast<size_t>(N), gemm_lws[0]),
        1
    };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, gemm_gws, gemm_lws, dst);

    cl_kernel store_dst = backend_ctx->mul_mat.kernel_adreno_xmem_store_dst_f32;
    CL_CHECK(clSetKernelArg(store_dst, 0, sizeof(cl_mem),   &dst_img));
    CL_CHECK(clSetKernelArg(store_dst, 1, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(store_dst, 2, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(store_dst, 3, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(store_dst, 4, sizeof(int),      &N));
    size_t store_lws[2] = { 16, 16 };
    size_t store_gws[2] = {
        CEIL_DIV(static_cast<size_t>(N), store_lws[0])*store_lws[0],
        CEIL_DIV(static_cast<size_t>(npack), store_lws[1])*store_lws[1]
    };
    backend_ctx->enqueue_ndrange_kernel(store_dst, 2, store_gws, store_lws, dst);
}

static bool ggml_cl_mul_mat_attn_coopmat(ggml_backend_opencl_context * backend_ctx,
                                         const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst);

bool ggml_cl_mul_mat_f16_f32_attn_adreno(
        ggml_backend_t backend,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst
) {
    const enum ggml_type src0t = (src0->type == GGML_TYPE_BF16) ? GGML_TYPE_F16 : src0->type;
    const enum ggml_type src1t = src1->type;

    if (src0t != GGML_TYPE_F16 || src1t != GGML_TYPE_F32) {
        return false;
    }

    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    const cl_ulong offset0 = extra0->offset + src0->view_offs;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_TENSOR_LOCALS(int,      ne0, src0, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb0, src0, nb);
    GGML_TENSOR_LOCALS(int,      ne1, src1, ne);
    GGML_TENSOR_LOCALS(cl_ulong, nb1, src1, nb);
    GGML_TENSOR_LOCALS(int,      ne,  dst,  ne);

    const int r2 = ne12 / ne02;
    const int r3 = ne13 / ne03;

    {
        // Two tiling assumptions these kernels make but nothing enforced:
        //
        //   ne00 % TILESIZE_K(16): the K loop has no tail, so a K that does not
        //   divide folds 1-15 rows of whatever follows the operands into every
        //   output.
        //
        //   ne01 % TILESIZE_M(64): mm_store_c_N guards the n direction with its
        //   `mask` argument but nothing guards m -- the store walks all 64 rows
        //   of the tile at a stride of M. When M does not divide, the last tile
        //   does not run off the end of the buffer, it writes 64 - (M % 64)
        //   values ON TOP OF the next column, so the result is silently wrong.
        //   Reachable on the KQV side for any head size >= 64 that is not a
        //   multiple of it (80, 96, 112).
        //
        // Attention shapes in the graph satisfy both -- head sizes are multiples
        // of 64 and n_kv is padded -- which is why this has stayed latent.
        // Declining leaves the odd shapes on the generic GEMM, which handles them.
        if (ne01 >= 64 && ne1 >= 32 && ne00 >= 16 &&
            (ne00 % 16) == 0 && (ne01 % 64) == 0 && (ne12 % ne02) == 0  &&
            // the KQ/KQV image kernels do not handle dim 3 (multi-stream batches)
            ne03 == 1 && ne13 == 1 &&
            // dst is wrapped with image1d_buffer, the size limit applies, also src0
            (ne0 * ne1 * dst->ne[2] * dst->nb[0] / 4 <= backend_ctx->image_max_buffer_size)) {
            // For KQ.
            //
            // Layout admission, mirroring the KQV arm below. The KQ kernel takes
            // no stride arguments for A or B: it derives them as K*D_A*2 and
            // K*D_B*4, i.e. it assumes both operands pack exactly D heads of K
            // elements per row. Every real KV-cache view and permuted-Q view
            // does, but a view spanning part of a wider allocation does not, and
            // the kernel then walks the wrong rows with nothing to range-check
            // it. Gate on the packed layout itself rather than on the stride
            // ORDERING, which a wider parent satisfies just as well.
            const bool kq_packed_a = (nb01 == (cl_ulong)ne00 * ne02 * ggml_type_size(src0t)) &&
                                     (nb02 == (cl_ulong)ne00 * ggml_type_size(src0t));
            const bool kq_packed_b = (nb11 == (cl_ulong)ne10 * ne12 * ggml_type_size(src1t)) &&
                                     (nb12 == (cl_ulong)ne10 * ggml_type_size(src1t));
            //
            // ggml_is_permuted(src0) stands in for "K is head-major", but it is
            // only a proxy and it COLLAPSES at n_head_kv == 1: with a single
            // head there is no head stride to be out of order, so nb01 == nb02
            // and the view reports itself unpermuted. Such a KQ was declined
            // here and fell through to the generic GEMM (gemma-4 E2B, and any
            // other multi-query model). The packed check above is the contract
            // the kernel actually needs -- it pins both strides exactly -- so
            // require permutedness only where there is more than one head for
            // it to mean anything.
            //
            // Default on; GGML_OPENCL_KQ_NHEAD_KV1=0 restores the old proxy so
            // the two routings can be compared in one binary.
            static const char * kq_nhkv1_env = getenv("GGML_OPENCL_KQ_NHEAD_KV1");
            static const bool   kq_nhkv1_on  =
                (kq_nhkv1_env == nullptr || kq_nhkv1_env[0] != '0');
            if ((ggml_is_permuted(src0) || (ne02 == 1 && kq_nhkv1_on)) && ggml_is_permuted(src1) &&
                kq_packed_a && kq_packed_b &&
                ((nb01 * ne01 / 4)/4 <= backend_ctx->image_max_buffer_size) &&
                nb00 <= nb02 &&
                nb02 <= nb01 &&
                nb01 <= nb03 &&
                nb10 <= nb12 &&
                nb12 <= nb11 &&
                nb11 <= nb13) {
                if (ggml_cl_mul_mat_attn_coopmat(backend_ctx, src0, src1, dst)) {
                    return true;
                }
                ggml_cl_mul_mat_kq_kqv_adreno(backend, src0, src1, dst, /*is_kq =*/ true);
                return true;
            }
            // For KQV. Reaching this arm is what makes the op a KQV; the callee
            // is told so explicitly rather than re-deriving it from the strides
            // the arm above has already ruled on.
            if (!ggml_is_contiguous(src0) && ggml_is_contiguous(src1) &&
                ((nb02 * ne02 / 4)/4 <= backend_ctx->image_max_buffer_size)) {
                if (ggml_cl_mul_mat_attn_coopmat(backend_ctx, src0, src1, dst)) {
                    return true;
                }
                ggml_cl_mul_mat_kq_kqv_adreno(backend, src0, src1, dst, /*is_kq =*/ false);
                return true;
            }
        }

        static const char * mm_kq_gqa_img_env = getenv("GGML_OPENCL_MM_KQ_GQA_IMG");
        static const bool mm_kq_gqa_img_on = (mm_kq_gqa_img_env == nullptr || mm_kq_gqa_img_env[0] != '0');
        static const char * mm_kq_gqa_r4_img_env = getenv("GGML_OPENCL_MM_KQ_GQA_R4_IMG");
        static const bool mm_kq_gqa_r4_img_on = (mm_kq_gqa_r4_img_env == nullptr || mm_kq_gqa_r4_img_env[0] != '0');
        const bool img_r4_gate =
            mm_kq_gqa_r4_img_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img != nullptr &&
            ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 && ne00 == 128 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 4 && (ne13 / ne03) == 1;
        if (mm_kq_gqa_img_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img != nullptr &&
            ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 && ne00 == 128 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 8 && (ne13 / ne03) == 1) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;

            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa4_img;
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 16;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return true;
                }
            }
        }

        // r2=4 specialization
        if (img_r4_gate) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r4_img;
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 16;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return true;
                }
            }
        }

        // DK=256, r2=2 specialization
        static const char * mm_kq_r2_dk256_env = getenv("GGML_OPENCL_MM_KQ_GQA_R2_DK256_IMG");
        static const bool mm_kq_r2_dk256_on = (mm_kq_r2_dk256_env != nullptr && mm_kq_r2_dk256_env[0] != '0');
        if (mm_kq_r2_dk256_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img != nullptr &&
            ne11 == 1 && ne01 >= 64 && (ne01 % 16) == 0 && ne00 == 256 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 2 && (ne13 / ne03) == 1) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t k_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            const size_t k_bytes = (k_bytes_span + 15) & ~(size_t)15;
            const size_t k_pixels = k_bytes >> 4;
            if (k_pixels > 0 && k_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_x8_gqa_r2_dk256_img;
                cl_mem K_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kq_img_pool,
                    extra0->data_device, offset0, k_bytes, CL_FLOAT);
                if (K_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &K_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 16;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return true;
                }
            }
        }

        // GQA-coalesced KQV for decode using image1d_buffer_t
        static const char * mm_kqv_gqa_img_env = getenv("GGML_OPENCL_MM_KQV_GQA_IMG");
        static const bool mm_kqv_gqa_img_on = (mm_kqv_gqa_img_env != nullptr && mm_kqv_gqa_img_env[0] != '0');
        if (mm_kqv_gqa_img_on &&
            backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img != nullptr &&
            ne11 == 1 && ne01 == 128 &&
            (ne12 % ne02) == 0 && (ne12 / ne02) == 8 && (ne13 / ne03) == 1) {
            const size_t nb00_bytes = sizeof(uint16_t);
            const size_t v_bytes_span =
                (size_t)(ne01 > 0 ? ne01 - 1 : 0) * (size_t)nb01 +
                (size_t)(ne02 > 0 ? ne02 - 1 : 0) * (size_t)nb02 +
                (size_t)(ne03 > 0 ? ne03 - 1 : 0) * (size_t)nb03 +
                (size_t)ne00 * nb00_bytes;
            const size_t v_bytes = (v_bytes_span + 7) & ~(size_t)7;
            const size_t v_pixels = v_bytes >> 3;
            if (v_pixels > 0 && v_pixels <= backend_ctx->image_max_buffer_size) {
                cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mat_f16_f32_l4_y8_gqa_img;
                cl_mem V_img = ggml_cl_img_pool_get_or_create(
                    backend_ctx, backend_ctx->kqv_img_pool,
                    extra0->data_device, offset0, v_bytes, CL_HALF_FLOAT);
                if (V_img != nullptr) {
                    cl_uint k_arg = 0;
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &V_img));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extra1->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offset1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),   &extrad->data_device));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &offsetd));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne00));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb01));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb02));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb03));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb10));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb11));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb12));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_ulong), &nb13));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne0));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &ne1));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r2));
                    CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),      &r3));

                    const int nth0_d = 64;
                    const int64_t n_wg_x = ne01 / 8;
                    size_t global_work_size[] = {(size_t)n_wg_x * nth0_d, (size_t)1, (size_t)ne02 * ne13};
                    size_t local_work_size[]  = {(size_t)nth0_d, (size_t)1, 1};
                    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
                    return true;
                }
            }
        }
    }

    return false;
}

void ggml_cl_mul_mat_kq_kqv_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, bool is_kq) {
    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];
    const int  ne02 = src0->ne[2];

    const cl_ulong nb01 = src0->nb[1];
    const cl_ulong nb02 = src0->nb[2];

    const int  ne10 = src1->ne[0];
    const int  ne11 = src1->ne[1];
    const int  ne12 = src1->ne[2];

    const cl_ulong nb10 = src1->nb[0];

    const int  ne0 = dst->ne[0];
    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 == ne10);

    cl_kernel kernel;
    cl_context context = backend_ctx->context;

    cl_int              status;
    cl_image_format     img_fmt_1d;
    cl_image_desc       img_desc_1d;
    cl_buffer_region    region;
    cl_mem              A_image1d;
    cl_mem              A_sub_buffer;
    cl_mem              B_sub_buffer;
    cl_mem              D_image1d;
    cl_mem              D_sub_buffer;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    kernel = is_kq ? backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kq
                   : backend_ctx->mul_mat.kernel_mul_mm_f16_f32_kqv;
    // create sub-buffer for A
    // <--------------------------------------------> //
    extra0 = src0->view_src ? (ggml_tensor_extra_cl *)src0->view_src->extra : (ggml_tensor_extra_cl *)src0->extra;

    region.origin = (extra0->offset + src0->view_offs);
    if (is_kq) {
        // KQ
        region.size = nb01 * ne01;
    } else {
        // KQV
        region.size = nb02 * ne02;
    }

    A_sub_buffer = clCreateSubBuffer((extra0->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);

    // <--------------------------------------------> //

    // create sub-buffer for B
    // <--------------------------------------------> //
    region.origin = (extra1->offset + src1->view_offs);
    region.size = nb10 * ne10 * ne11 * ne12;
    B_sub_buffer = clCreateSubBuffer((extra1->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    // <--------------------------------------------> //

    img_fmt_1d = {CL_RGBA, CL_FLOAT};
    memset(&img_desc_1d, 0, sizeof(img_desc_1d));
    img_desc_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    if (is_kq) {
        img_desc_1d.image_width = (nb01 * ne01 / 4)/4;
    }
    else {
        img_desc_1d.image_width = (nb02 * ne02 / 4)/4;
    }
    img_desc_1d.buffer = A_sub_buffer;
    A_image1d = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt_1d, &img_desc_1d, NULL, &status);
    CL_CHECK(status);

    // create sub-buffer for output C
    // <--------------------------------------------> //
    region.origin = (extrad->offset + dst->view_offs);
    region.size = ne0 * ne1 * dst->ne[2] * dst->nb[0]; // size of C in bytes
    D_sub_buffer = clCreateSubBuffer((extrad->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &status);
    CL_CHECK(status);
    // <--------------------------------------------> //

    // create image for C output
    // <--------------------------------------------> //
    img_fmt_1d = {CL_R, CL_FLOAT};
    memset(&img_desc_1d, 0, sizeof(img_desc_1d));
    img_desc_1d.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc_1d.image_width = ne0 * ne1 * dst->ne[2] * dst->nb[0] / 4;
    img_desc_1d.buffer = D_sub_buffer;
    D_image1d = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt_1d, &img_desc_1d, NULL, &status);
    CL_CHECK(status);
    // <--------------------------------------------> //

    int offset_src0 = 0;
    int offset_src1 = 0;

    // set kernel args
    // <--------------------------------------------> //
    cl_uint k_arg = 0;
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(cl_mem), &A_image1d));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &offset_src0));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(cl_mem), &B_sub_buffer));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &offset_src1));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(cl_mem), &D_image1d));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &extrad->offset));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &M));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &K));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &N));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &ne02));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &ne12));
    CL_CHECK(clSetKernelArg(kernel,  k_arg++, sizeof(int),    &nb01));

    size_t global_work_size[3] = {64, static_cast<size_t>(((M+63)/64)), static_cast<size_t>(((N+31)/32)*ne12)};
    size_t local_work_size[3] = {64, 1, 2};

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    // deallocate sub buffers and images
    // <--------------------------------------------> //
    CL_CHECK(clReleaseMemObject(A_image1d));
    CL_CHECK(clReleaseMemObject(D_image1d));
    CL_CHECK(clReleaseMemObject(A_sub_buffer));
    CL_CHECK(clReleaseMemObject(B_sub_buffer));
    CL_CHECK(clReleaseMemObject(D_sub_buffer));
}

void ggml_cl_mul_mat_q1_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    GGML_ASSERT(src0->type == GGML_TYPE_Q1_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q1_0 * extra0_q1_0 = (ggml_tensor_extra_cl_q1_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    GGML_ASSERT(src1->view_offs == 0);
    GGML_ASSERT(dst->view_offs == 0);

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];
    const int  ne02 = src0->ne[2];

    const int  ne10 = src1->ne[0];
    const int  ne12 = src1->ne[2];

    const int  ne0 = dst->ne[0];
    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 == ne10);
    GGML_ASSERT((ne00 % 128) == 0);
    GGML_ASSERT(ne0 == ne01);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ne1 == 1) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q (uint32: each texel packs 32 sign bits)
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 32;
        img_desc.buffer = extra0_q1_0->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // create a sub_buffer for B
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer((extra1->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // Tall M has enough row parallelism to skip the K split and its reduction.
        const bool use_nsg1 = backend_ctx->min_m_gemv_nsg1_q1_0 > 0 && M >= backend_ctx->min_m_gemv_nsg1_q1_0;
        kernel = use_nsg1 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32_nsg1 : backend_ctx->mul_mat.kernel_gemv_noshuffle_q1_0_f32;

        int r2 = 1;
        int r3 = 1;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_ulong), &extra1->offset));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong), &extrad->offset));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &ne02));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne10));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne12));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),      &ne0));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(int),      &ne1));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(int),      &r2));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(int),      &r3));

        size_t wavesize = backend_ctx->adreno_wave_size;
        const size_t nsg = use_nsg1 ? 1 : 4;
        size_t local_work_size[]  = { wavesize, nsg, 1 };
        size_t global_work_size[] = { CEIL_DIV(M, wavesize)*wavesize, nsg, 1 };

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q1_0_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q1_0->q));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q1_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &M));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &padded_N));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &N));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));

        size_t global_work_size[] = { (size_t)CEIL_DIV(N, 8), (size_t)CEIL_DIV(M, 4), 1 };
        size_t local_work_size[]  = { 2, 128, 1 };

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img_trans));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    }
}

static bool ggml_cl_mul_mat_q2_0_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_q2_0 * extra0 = (ggml_tensor_extra_cl_q2_0 *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_0_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_0_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_Q2_0_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

void ggml_cl_mul_mat_q2_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_q2_0 * extra0 = (ggml_tensor_extra_cl_q2_0 *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        const bool wide = m >= 16384 && m % 8 == 0;
        cl_kernel gemv = wide ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32_wide : backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_0_f32;
        const size_t workgroup = wide ? backend_ctx->mul_mat.q2_0_mv_workgroup_size_wide : backend_ctx->mul_mat.q2_0_mv_workgroup_size;
        const size_t rows = wide ? 8 : 4;
        size_t nsg = std::min((size_t)backend_ctx->mul_mat.q2_0_mv_nsg, wide ? size_t(8) : m >= 4096 ? size_t(16) : size_t(32));
        while (nsg > (size_t)k/64 || nsg*16 > workgroup) {
            nsg /= 2;
        }
        const size_t lanes = workgroup/nsg;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),       &stride_d));
        size_t global[] = { (size_t)CEIL_DIV(m, rows*lanes)*lanes, (size_t)n*nsg, 1 };
        size_t local[] = { lanes, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_q2_0_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_0_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}


struct ggml_cl_a7_dp4a_plane {
    cl_mem           buf;
    cl_channel_order order;
    cl_channel_type  type;
    size_t           width;
};

static bool ggml_cl_mul_mat_a7_dp4a(ggml_backend_opencl_context * backend_ctx, ggml_cl_a7_dp4a_gemm & g,
                                    std::initializer_list<ggml_cl_a7_dp4a_plane> planes,
                                    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int64_t M = src0->ne[1];
    const int64_t K = src0->ne[0];
    const int64_t N = src1->ne[1];

    if (!g.gemm || src0->view_src != nullptr || N < 32 || M % 2 != 0 || K % g.k_align != 0 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src1->ne[2] != 1 || src1->ne[3] != 1 ||
        src1->nb[0] != sizeof(float) || dst->nb[0] != sizeof(float) || dst->nb[1] != (size_t)M * sizeof(float)) {
        return false;
    }

    cl_mem  imgs[5] = {};
    cl_uint n_img   = 0;
    GGML_ASSERT(planes.size() <= 5);
    for (const ggml_cl_a7_dp4a_plane & p : planes) {
        if (p.width > backend_ctx->image_max_buffer_size) {
            break;
        }
        cl_image_format fmt  = { p.order, p.type };
        cl_image_desc   desc = {};
        desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        desc.image_width = p.width;
        desc.buffer      = p.buf;
        cl_int err;
        cl_mem img = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &fmt, &desc, NULL, &err);
        if (err != CL_SUCCESS) {
            break;
        }
        imgs[n_img++] = img;
    }
    if (n_img != planes.size()) {
        for (cl_uint i = 0; i < n_img; i++) {
            CL_CHECK(clReleaseMemObject(imgs[i]));
        }
        return false;
    }

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    cl_ulong nb11    = src1->nb[1];

    cl_int nb  = (cl_int)(K / 32);
    cl_int nt  = (cl_int)CEIL_DIV(N, 32);
    cl_int n_i = (cl_int)N;

    ggml_cl_buffer & qb = backend_ctx->prealloc_act_trans;
    qb.allocate(backend_ctx->context, (size_t)nt * nb * g.tile_words * sizeof(cl_uint));

    cl_kernel qk = backend_ctx->mul_mat.kernel_quant_b_q8_1_dp4a_a7;
    CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem),   &qb.buffer));
    CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_int),   &n_i));
    CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int),   &nb));
    CL_CHECK(clSetKernelArg(qk, 5, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(qk, 6, sizeof(cl_int),   &g.tile_words));
    CL_CHECK(clSetKernelArg(qk, 7, sizeof(cl_int),   &g.order));
    CL_CHECK(clSetKernelArg(qk, 8, sizeof(cl_int),   &g.bias));
    size_t q_gws[3] = { 256, (size_t)nb, (size_t)nt };
    size_t q_lws[3] = { 256, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(qk, 3, q_gws, q_lws, dst);

    cl_mem   c_buf = extrad->data_device;
    cl_ulong c_off = offsetd / sizeof(float);
    cl_uint  Mu = (cl_uint)M;
    cl_uint  Nu = (cl_uint)N;
    cl_uint  Ku = (cl_uint)K;

    cl_uint arg = 0;
    for (cl_uint i = 0; i < n_img; i++) {
        CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem), &imgs[i]));
    }
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem),   &qb.buffer));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem),   &g.cm));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_mem),   &c_buf));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_uint),  &Mu));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_uint),  &Nu));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_uint),  &Ku));
    CL_CHECK(clSetKernelArg(g.gemm, arg++, sizeof(cl_ulong), &c_off));

    size_t g_lws[3] = { 64, 4, 1 };
    size_t g_gws[3];
    if (g.tn_first) {
        g_gws[0] = 64; g_gws[1] = (size_t)nt * 4; g_gws[2] = (size_t)CEIL_DIV(M, 512);
    } else {
        g_gws[0] = 64; g_gws[1] = (size_t)CEIL_DIV(CEIL_DIV(M, 128), 4) * 4; g_gws[2] = (size_t)nt;
    }
    backend_ctx->enqueue_ndrange_kernel(g.gemm, 3, g_gws, g_lws, dst);

    for (cl_uint i = 0; i < n_img; i++) {
        CL_CHECK(clReleaseMemObject(imgs[i]));
    }
    return true;
}

static bool ggml_cl_mul_mat_coopmat(ggml_backend_opencl_context * backend_ctx, cl_kernel kernel,
                                    std::initializer_list<cl_mem> weights,
                                    const ggml_tensor * src1, ggml_tensor * dst, int K, int M, int N) {
    if (kernel == nullptr || M % 64 != 0 || N < 2) {
        return false;
    }
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int n_tiles = CEIL_DIV(N, 64);

    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, (size_t)n_tiles * 64 * K * sizeof(cl_half));

    cl_kernel pk = backend_ctx->mul_mat.kernel_pack_b_f16_coopmat;
    CL_CHECK(clSetKernelArg(pk, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(pk, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(pk, 2, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
    CL_CHECK(clSetKernelArg(pk, 3, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(pk, 4, sizeof(int),      &N));
    size_t p_local[2]  = { 64, 4 };
    size_t p_global[2] = { (size_t)n_tiles * 64, (size_t)CEIL_DIV(K, 64) * 4 };
    backend_ctx->enqueue_ndrange_kernel(pk, 2, p_global, p_local, dst);

    cl_uint ka = 0;
    for (cl_mem w : weights) {
        CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem), &w));
    }
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &N));

    size_t c_local[3]  = { 64, 1, 4 };
    size_t c_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(n_tiles, 4) * 4 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, c_global, c_local, dst);
    return true;
}

static bool ggml_cl_coopk_c8_image(ggml_backend_opencl_context * backend_ctx, ggml_cl_buffer & buffer, size_t bytes,
                                   cl_mem & image, cl_mem & image_buffer, size_t & image_bytes);
static int ggml_cl_coopk_ksplit(const ggml_backend_opencl_context * backend_ctx, int base_wg, int n_blocks);
static bool ggml_cl_mul_mat_coopk_tiled_c8(ggml_backend_opencl_context * backend_ctx, cl_kernel gemm, cl_kernel quant,
                                           size_t nsg, int ds_rows, const cl_mem (&w)[4], cl_uchar mask,
                                           int min_n_default, const ggml_tensor * src0, const ggml_tensor * src1,
                                           ggml_tensor * dst);

// q4_0 verify widths 2..8 on bin weights: the bin GEMM pads N to a full column tile, while the c8
// GEMM computes eight columns and splits K across subgroups and workgroups. Returns false when the
// shape or the image limits do not fit, and the caller falls through to the bin GEMM.
static bool ggml_cl_mul_mat_q4_0_f32_coopk_bin_c8(ggml_backend_opencl_context * backend_ctx, const ggml_tensor * src0,
                                                  const ggml_tensor * src1, ggml_tensor * dst) {
    const int M = src0->ne[1];
    const int K = src0->ne[0];
    const int N = dst->ne[1];
    const int rows = backend_ctx->mul_mat.rows_coopk_dp4a_q4_0_bin_c8;

    if (backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_bin_c8 == nullptr ||
        N < 2 || N > 8 || M % (64 * rows) != 0 || K % 32 != 0 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src0->view_src != nullptr ||
        src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    cl_context context = backend_ctx->context;
    ggml_tensor_extra_cl      * extra1      = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl      * extrad      = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)src0->extra;
    const cl_ulong offset1 = extra1->offset + src1->view_offs;
    const cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int    kb       = K / 32;
    const size_t qa_bytes = (size_t)8 * K;
    const size_t ds_bytes = (size_t)8 * kb * sizeof(cl_half);

    backend_ctx->prealloc_moe_qa.allocate(context, qa_bytes);
    backend_ctx->prealloc_moe_da.allocate(context, ds_bytes);

    if (!ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_qa, qa_bytes,
                                backend_ctx->coopk_c8_qa_image, backend_ctx->coopk_c8_qa_buffer, backend_ctx->coopk_c8_qa_image_bytes) ||
        !ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_da, ds_bytes,
                                backend_ctx->coopk_c8_ds_image, backend_ctx->coopk_c8_ds_buffer, backend_ctx->coopk_c8_ds_image_bytes)) {
        return false;
    }

    const int n_blocks = N * kb;

    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1_eo;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(int),      &n_blocks));
    CL_CHECK(clSetKernelArg(quant, 5, sizeof(int),      &kb));

    size_t quant_local[]  = { 64 };
    size_t quant_global[] = { (size_t)CEIL_DIV(8 * kb, 64) * 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, quant_global, quant_local, dst);

    int ksplit = ggml_cl_coopk_ksplit(backend_ctx, M / (64 * rows), kb);
    if (backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 == nullptr) {
        ksplit = 1;
    }

    cl_mem   out        = extrad->data_device;
    cl_ulong out_offset = offsetd;
    if (ksplit > 1) {
        backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * M * N * sizeof(float));
        out        = backend_ctx->prealloc_splitk_partial.buffer;
        out_offset = 0;
    }

    const size_t nsg  = backend_ctx->mul_mat.nsg_coopk_dp4a_q4_0_bin_c8;
    cl_kernel    gemm = backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_bin_c8;
    CL_CHECK(clSetKernelArg(gemm, 0, sizeof(cl_mem),   &extra0_q4_0->q));
    CL_CHECK(clSetKernelArg(gemm, 1, sizeof(cl_mem),   &extra0_q4_0->d));
    CL_CHECK(clSetKernelArg(gemm, 2, sizeof(cl_mem),   &backend_ctx->coopk_c8_qa_image));
    CL_CHECK(clSetKernelArg(gemm, 3, sizeof(cl_mem),   &backend_ctx->coopk_c8_ds_image));
    CL_CHECK(clSetKernelArg(gemm, 4, sizeof(cl_mem),   &out));
    CL_CHECK(clSetKernelArg(gemm, 5, sizeof(cl_ulong), &out_offset));
    CL_CHECK(clSetKernelArg(gemm, 6, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(gemm, 7, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(gemm, 8, sizeof(int),      &N));
    CL_CHECK(clSetKernelArg(gemm, 9, sizeof(int),      &ksplit));

    size_t local[]  = { 64, nsg, 1 };
    size_t global[] = { (size_t)M / rows, nsg * ksplit, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);

    if (ksplit > 1) {
        const int rows_out = M * N;
        cl_kernel reduce = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
        CL_CHECK(clSetKernelArg(reduce, 0, sizeof(cl_mem),   &out));
        CL_CHECK(clSetKernelArg(reduce, 1, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(reduce, 2, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(reduce, 3, sizeof(int),      &rows_out));
        CL_CHECK(clSetKernelArg(reduce, 4, sizeof(int),      &ksplit));
        size_t reduce_local[]  = { 64, 1, 1 };
        size_t reduce_global[] = { (size_t)CEIL_DIV(rows_out, 64) * 64, 1, 1 };
        backend_ctx->enqueue_ndrange_kernel(reduce, 3, reduce_global, reduce_local, dst);
    }
    return true;
}

// Attention KQ / KQV (f16 cache x f32, batched over heads with GQA broadcast) on the coopmat GEMM.
// src0 [K, M, ne02] f16 with k contiguous, src1 [K, N, ne12] f32 with k contiguous, dst [M, N, ne12] f32 contiguous.
static bool ggml_cl_mul_mat_attn_coopmat(ggml_backend_opencl_context * backend_ctx,
                                         const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    if (backend_ctx->mul_mat.kernel_mul_mm_f16_f32_attn_coopmat == nullptr ||
        src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }
    const int K    = src0->ne[0];
    const int M    = src0->ne[1];
    const int ne02 = src0->ne[2];
    const int N    = src1->ne[1];
    const int ne12 = src1->ne[2];
    if (K % 16 != 0 || M % 64 != 0 || N < 2 || ne02 == 0 || ne12 % ne02 != 0 ||
        src0->ne[3] != 1 || src1->ne[3] != 1 ||
        src0->nb[0] != sizeof(ggml_fp16_t) || src1->nb[0] != sizeof(float) ||
        (src0->nb[1] % 2) != 0 || (src1->nb[1] % 16) != 0 || (src1->nb[2] % 16) != 0 ||
        !ggml_is_contiguous(dst)) {
        return false;
    }
    ggml_tensor_extra_cl * extra0 = (ggml_tensor_extra_cl *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    cl_ulong offset0 = extra0->offset + src0->view_offs;
    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    if ((offset1 % 16) != 0 || (offset0 % 2) != 0) {
        return false;
    }
    cl_ulong nb01 = src0->nb[1], nb02 = src0->nb[2];
    cl_ulong nb11 = src1->nb[1], nb12 = src1->nb[2];
    const int r2 = ne12 / ne02;

    const int n_tiles = CEIL_DIV(N, 64);
    backend_ctx->prealloc_act_trans.allocate(backend_ctx->context, (size_t)ne12 * n_tiles * 64 * K * sizeof(cl_half));

    cl_kernel pk = backend_ctx->mul_mat.kernel_pack_b_f16_attn_coopmat;
    CL_CHECK(clSetKernelArg(pk, 0, sizeof(cl_mem),   &extra1->data_device));
    CL_CHECK(clSetKernelArg(pk, 1, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(pk, 2, sizeof(cl_ulong), &nb11));
    CL_CHECK(clSetKernelArg(pk, 3, sizeof(cl_ulong), &nb12));
    CL_CHECK(clSetKernelArg(pk, 4, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
    CL_CHECK(clSetKernelArg(pk, 5, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(pk, 6, sizeof(int),      &N));
    size_t p_local[3]  = { 64, 4, 1 };
    size_t p_global[3] = { (size_t)n_tiles * 64, (size_t)CEIL_DIV(K, 64) * 4, (size_t)ne12 };
    backend_ctx->enqueue_ndrange_kernel(pk, 3, p_global, p_local, dst);

    cl_kernel kernel = backend_ctx->mul_mat.kernel_mul_mm_f16_f32_attn_coopmat;
    cl_uint ka = 0;
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &extra0->data_device));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &offset0));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &nb01));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &nb02));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &backend_ctx->prealloc_act_trans.buffer));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &K));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &M));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &N));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &ne12));
    CL_CHECK(clSetKernelArg(kernel, ka++, sizeof(int),      &r2));

    const int n_z = n_tiles * ne12;
    size_t c_local[3]  = { 64, 1, 4 };
    size_t c_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(n_z, 4) * 4 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, c_global, c_local, dst);
    return true;
}

static void ggml_cl_mul_mat_q4_0_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ggml_cl_mul_mat_q4_0_f32_coopk_bin_c8(backend_ctx, src0, src1, dst)) {
        return;
    }

    if (ne1 == 1) {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img     = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // Split-K for small-M decode GEMVs. The base kernel puts one output row per
        // lane and splits K only inside one workgroup, so M/64 is the whole grid: a
        // 768-row weight is 12 workgroups on a 16-CU X2 and the GEMV runs far below
        // bandwidth however long K is. A second grid axis spreads K over `ksplit`
        // workgroups and kernel_gemv_splitk_reduce_f32 sums the slices, as for the
        // q8_0 and q4_K split-K GEMVs.
        //
        // M <= 2048: from 2560 rows up the base grid already fills the CUs and the
        // extra launch loses (gemma-4 12B splitting its 3840/4096-row weights:
        // -5.8% tg on the X2-90, against +1.2% with the 2048 cap).
        //
        // X2E and the Adreno 850 (the A8X that builds the q4_0 coopmat GEMM) by default:
        // split-K adds a launch per GEMV, and the q4_K split-K measured a loss on the 840
        // and X1-85 where launches cost more. On the 850 the 32b_trans GEMV is grid-bound
        // up to 2560 rows (Qwen3-4B: K/V 1024 rows ~36 GB/s, 2560 rows ~72 GB/s, 9728 rows
        // ~88 GB/s), so it splits up to 2560 rows into ~160 workgroups.
        // GGML_OPENCL_Q4_0_GEMV_SPLITK=0/1 forces it either way.
        const bool q4_0_splitk_850 = backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X &&
                                     backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat != nullptr;
        static const bool q4_0_splitk_env_set = []{
            const char * e = std::getenv("GGML_OPENCL_Q4_0_GEMV_SPLITK");
            return e && e[0] != '\0';
        }();
        static const bool q4_0_splitk_env_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q4_0_GEMV_SPLITK");
            return !(e && e[0] == '0');
        }();
        static const int q4_0_splitk_max_m = []{
            const char * e = std::getenv("GGML_OPENCL_Q4_0_GEMV_SPLITK_MAXM");
            return (e && e[0] != '\0') ? atoi(e) : 0;
        }();
        static const int q4_0_splitk_wgs = []{
            const char * e = std::getenv("GGML_OPENCL_Q4_0_GEMV_SPLITK_WGS");
            return (e && e[0] != '\0') ? atoi(e) : 0;
        }();
        const int q4_0_splitk_max_m_eff = q4_0_splitk_max_m > 0 ? q4_0_splitk_max_m : (q4_0_splitk_850 ? 2560 : 2048);
        const int q4_0_splitk_wgs_eff   = q4_0_splitk_wgs   > 0 ? q4_0_splitk_wgs   : (q4_0_splitk_850 ? 160 : 32);
        const bool q4_0_splitk_on = q4_0_splitk_env_set
            ? q4_0_splitk_env_on
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E || q4_0_splitk_850);
        if (q4_0_splitk_on && backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk &&
            backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 && M <= q4_0_splitk_max_m_eff) {
            // aim for ~q4_0_splitk_wgs workgroups in all
            const int base_wg = CEIL_DIV(M, 64);
            const int ksplit  = std::max(2, std::min(8, CEIL_DIV(q4_0_splitk_wgs_eff, base_wg)));

            backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * M * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans_splitk;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &extra0_q4_0->q_img));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &partial));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_int), &K));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_int), &M));
            CL_CHECK(clSetKernelArg(ks, 6, sizeof(cl_int), &ksplit));
            size_t lsk[3] = { 64, 4, 1 };
            size_t gsk[3] = { (size_t)CEIL_DIV(M, 64) * 64, (size_t)(4 * ksplit), 1 };
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = { 64, 1, 1 };
            size_t gr[3] = { (size_t)CEIL_DIV(M, 64) * 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_0->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &K));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &M));

        size_t wavesize = backend_ctx->adreno_wave_size;
        size_t local_work_size[3]  = { wavesize, 4, 1 };
        size_t global_work_size[3] = { (size_t)CEIL_DIV(M, 64) * 64, 4, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin != nullptr;
        const int gemm_tile_n = have_a8 ? 64 : 32;
        int N_pad = (N + gemm_tile_n - 1) & ~(gemm_tile_n - 1);

        cl_mem a_img = extra0_q4_0->q_img;
        cl_mem s_img = extra0_q4_0->d_img;
        GGML_ASSERT(a_img && s_img && "ILA Q4_0 weight images missing; set_tensor should have built them");

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_0, {
                { extra0_q4_0->q, CL_R, CL_UNSIGNED_INT32, (size_t)M * K / 8 },
                { extra0_q4_0->d, CL_R, CL_HALF_FLOAT,     (size_t)M * K / 32 } }, src0, src1, dst)) {
            return;
        }

        static const char * q4_0_bin_dp4a_env = getenv("GGML_OPENCL_Q4_0_BIN_DP4A");
                     bool   q4_0_bin_dp4a_on  = q4_0_bin_dp4a_env
                                                  ? (atoi(q4_0_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q4_0_bin_dp4a_on = backend_ctx->has_integer_dot && q4_0_bin_dp4a_on;

        if (q4_0_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &a_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &M));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &N));

            size_t local_work_size[3]  = { 64, 1, 1 };
            size_t global_work_size[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        // Pad B through a zero-filled scratch buffer when N needs
        // padding, since the GEMM kernel always reads a full N-tile.
        const bool need_pad = N_pad > N;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        if (need_pad) {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE,
                (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero),
                0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded,
                offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
        } else {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = need_pad ? (size_t)K * N_pad : (size_t)K * N;
        img_desc.buffer      = need_pad ? b_padded : b_sub_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        int line_stride_matrix_A_in_bytes = M * 4;
        int line_stride_matrix_S_in_bytes = M * 2;
        int line_stride_matrix_B_in_bytes = K * 4;
        int line_stride_matrix_C_in_bytes = M * 4;

        const int b_offset_for_kernel = 0;

        if (!have_a8) {
            const int c_offset_for_kernel = (int)offsetd;

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a7_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &a_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &b_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_A_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_S_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_B_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &line_stride_matrix_C_in_bytes));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &M));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &N));

            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            if ((m_tiles % 2) != 0) {
                // keep the work-group count in y even so every work-group is full
                m_tiles += 1;
            }

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img));
            if (b_sub_buf) {
                CL_CHECK(clReleaseMemObject(b_sub_buf));
            }
            if (b_padded) {
                CL_CHECK(clReleaseMemObject(b_padded));
            }
            return;
        }

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        const int c_offset_for_kernel = 0;

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_32b_trans_ila_a8_bin;

        cl_uint k_arg = 0;
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &a_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &s_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &b_offset_for_kernel));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &d_img));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &c_offset_for_kernel));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &K));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_A_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_S_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_B_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &line_stride_matrix_C_in_bytes));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &M));
        CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int), &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t global_work_size[3] = { 64, (size_t)CEIL_DIV(M, 64), (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));

        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
    }
}

void ggml_cl_mul_mat_q4_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_0 * extra0_q4_0 = (ggml_tensor_extra_cl_q4_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne02 = src0->ne[2];

    const int ne10 = src1->ne[0];
    const int ne12 = src1->ne[2];

    const int ne0 = dst->ne[0];
    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    // Multi-column (N=3) verify GEMV for q4_0
    static const bool q40_mc3 = (getenv("GGML_OPENCL_Q4_0_MC3") != nullptr);
    const bool use_q40_mc3 = q40_mc3 && (ne1 >= 2 && ne1 <= 4) && (ne01 < 32768);

    const bool use_bin = use_q4_0_bin_kernels(backend_ctx, src0);

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat,
            { extra0_q4_0->q, extra0_q4_0->d }, src1, dst, K, M, N)) {
        return;
    }

    if (use_bin) {
        if (use_q40_mc3) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q4_0_MC3 is bypassed by Q4_0 binary kernels\n");
                warned = true;
            }
        }
        // The narrow CoopK kernels do not read this layout; the ila path has its own c8 GEMM.
        ggml_cl_mul_mat_q4_0_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }

    if (ne1 == 1 || use_q40_mc3) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q4_0->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // A single-token GEMV over a narrow weight launches only CEIL_DIV(M/2, 64) workgroups.
        // Split K across ~24 workgroups and sum the slices with the split-K reduce.
        // Default on the X2-90 for M <= 4096; GGML_OPENCL_Q40_GEMV_SPLITK=0/1 forces it.
        static const char * q40_sk_env = getenv("GGML_OPENCL_Q40_GEMV_SPLITK");
        const bool q40_sk_on = q40_sk_env ? atoi(q40_sk_env) != 0
                                          : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
        const int  q40_base_wg = (int)CEIL_DIV(ne01/2, 64);
        const int  q40_ksplit  = std::min(8, CEIL_DIV(24, q40_base_wg));
        if (q40_sk_on && !use_q40_mc3 && ne1 == 1 && ne01 <= 4096 && ne01 % 2 == 0 && q40_ksplit >= 2 &&
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk &&
            backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32) {
            backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context, (size_t)q40_ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_splitk;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &q_img));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &partial));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(int),    &ne00));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(int),    &ne01));
            size_t lsk[3] = {64, 4, 1};
            size_t gsk[3] = {(size_t)q40_base_wg * 64, (size_t)(4 * q40_ksplit), 1};
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(int),      &q40_ksplit));
            size_t lr[1] = {64};
            size_t gr[1] = {(size_t)CEIL_DIV(ne01, 64) * 64};
            backend_ctx->enqueue_ndrange_kernel(kr, 1, gr, lr, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        if (use_q40_mc3) {
            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_mc3;
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &ne1));
        } else {
            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32;
            if (M == 4096 && K == 4096) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_4096;
            } else if (M == 4096 && K == 11008) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_4096_1_11008;
            } else if (M == 11008 && K == 4096) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_11008_1_4096;
            } else if (M == 32000 && K == 4096) {
                kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_0_f32_32000_1_4096;
            }

            int r2 = 1;
            int r3 = 1;

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img));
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
        }

        // Small-M mc3 verify is occupancy/latency-bound (too few WGs at small M, so
        // its bandwidth falls well short of the FFN matmuls'). Use 8 subgroups (512-WI WGs, half the
        // per-lane K-walk) for small M. Layout stride is fixed (4 uints/block), so only
        // the K-split count changes; the mc3 kernel reads it via get_local_size(1). The
        // ne1==1 base kernel hardcodes N_SIMDGROUP=4, so it always stays at 4.
        int mc3_nsg = (use_q40_mc3 && ne01 < 4096) ? 8 : 4;
        if (use_q40_mc3) {
            // Register pressure can lower the kernel limit below the device limit.
            const size_t max_workgroup_size = backend_ctx->get_kernel_workgroup_size(kernel);
            while (mc3_nsg > 1 && (size_t)(64 * mc3_nsg) > max_workgroup_size) {
                mc3_nsg /= 2;
            }
        }
        size_t local_work_size[3] = {64, (size_t)mc3_nsg, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, (size_t)mc3_nsg, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // CoopK uses the same untiled weight layout as gemm_noshuffle_q4_0_f32, with K-major Q8_1 activations (K contiguous).
        if (ggml_cl_coopk_dp4a_narrow_on(backend_ctx, dst, backend_ctx->mul_mat.rows_coopk_dp4a_q4_0)
            && backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_c4 != nullptr
            && ((N <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_c2
                         : backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_c4) != nullptr) {
            cl_mem b_sub_buf = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const int    cols            = (N <= 2) ? 2 : 4;
            const size_t n_blocks_padded = (size_t)cols * (K / 32);
            const size_t size_qa         = (size_t)cols * K * sizeof(cl_char);
            const size_t size_qa_prev    = backend_ctx->prealloc_moe_qa.size;
            const size_t size_da_prev    = backend_ctx->prealloc_moe_da.size;
            backend_ctx->prealloc_moe_qa.allocate(context, size_qa);
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks_padded * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks_padded * sizeof(cl_half));
            if (backend_ctx->prealloc_moe_qa.size != size_qa_prev) {
                const cl_char z8 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                             &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
            }
            if (backend_ctx->prealloc_moe_da.size != size_da_prev) {
                const cl_half z16 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
            }

            cl_int n_blocks = (cl_int)((size_t)N * (K / 32));
            cl_kernel kernel_quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(kernel_quant, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(kernel_quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 4, sizeof(cl_int), &n_blocks));
            size_t local_work_size_quant[1]  = { 64 };
            size_t global_work_size_quant[1] = { (size_t)((((size_t)n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(kernel_quant, 1, global_work_size_quant, local_work_size_quant, dst);

            cl_kernel kernel_coopk = (N <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_c2
                                              : backend_ctx->mul_mat.kernel_gemm_coopk_q4_0_q8_1_dp4a_c4;
            const cl_int n_padded = cols;
            CL_CHECK(clSetKernelArg(kernel_coopk, 0, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(kernel_coopk, 1, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(kernel_coopk, 2, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel_coopk, 3, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel_coopk, 4, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel_coopk, 5, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel_coopk, 6, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(kernel_coopk, 7, sizeof(cl_int),   &n_padded));
            CL_CHECK(clSetKernelArg(kernel_coopk, 8, sizeof(cl_int),   &K));
            CL_CHECK(clSetKernelArg(kernel_coopk, 9, sizeof(cl_int),   &N));

            const size_t nsg = (size_t)backend_ctx->mul_mat.nsg_coopk_dp4a_q4_0;
            size_t local_work_size[3]  = { 64, nsg, 1 };
            size_t global_work_size[3] = { (size_t)(M / backend_ctx->mul_mat.rows_coopk_dp4a_q4_0), nsg, 1 };
            backend_ctx->enqueue_ndrange_kernel(kernel_coopk, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        static const char * q4_0_act_vload4_env = getenv("GGML_OPENCL_Q4_0_DP4A_ACT_VLOAD4");
        const bool q4_0_act_vload4_on = q4_0_act_vload4_env == nullptr || atoi(q4_0_act_vload4_env) != 0;
        // Enable dense prefill by default on X2E/A8X when the uint4 activation tile is enabled.
        static const char * q4_0_dense_dp4a_env = getenv("GGML_OPENCL_Q4_0_DENSE_DP4A");
        bool q4_0_dense_dp4a_on = q4_0_dense_dp4a_env
            ? (atoi(q4_0_dense_dp4a_env) != 0)
            : (ggml_cl_dense_dp4a_default_on(backend_ctx) && q4_0_act_vload4_on);
        // dot prod has to be available
        q4_0_dense_dp4a_on = backend_ctx->has_integer_dot && q4_0_dense_dp4a_on;

        // Both kernels guard rows past m, so M need not be a multiple of 64.
        if (q4_0_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a
                && N > 8 && (K % 32 == 0)) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_kernel dk = q4_0_act_vload4_on
                         ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a_act_vload4
                         : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_0->q));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_0->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)CEIL_DIV(M, 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        // 2..8 columns that no narrow kernel takes: the cooperative-K GEMM needs whole
        // 64-row groups and the mc3 GEMV is opt-in, so a 260-row qwen4exp hc_*_down_inject
        // at the MTP verify width falls to the prefill GEMM below with a single workgroup
        // column. Run the single-column GEMV once per column instead.
        // GGML_OPENCL_Q40_SMALLN_GEMV=0 opts out; =N sets the widest batch it serves.
        static const int q40_smalln = [] {
            const char * e = getenv("GGML_OPENCL_Q40_SMALLN_GEMV");
            return e ? atoi(e) : 8;
        }();
        const bool q40_cok_takes_it = ggml_cl_coopk_dp4a_narrow_on(backend_ctx, dst, backend_ctx->mul_mat.rows_coopk_dp4a_q4_0);
        if (ne1 >= 2 && ne1 <= q40_smalln && !q40_cok_takes_it &&
            src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
            src1->nb[1] == (size_t) K * sizeof(float) && dst->nb[1] == (size_t) M * sizeof(float) &&
            ((size_t) K * sizeof(float)) % backend_ctx->alignment == 0 && offset1 % backend_ctx->alignment == 0) {
            for (int c = 0; c < ne1; ++c) {
                ggml_tensor src1_c = *src1;
                ggml_tensor dst_c  = *dst;
                src1_c.ne[1] = 1;
                dst_c.ne[1]  = 1;
                src1_c.view_offs += (size_t) c * src1->nb[1];
                dst_c.view_offs  += (size_t) c * dst->nb[1];
                ggml_cl_mul_mat_q4_0_f32_adreno(backend, src0, &src1_c, &dst_c);
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;
        cl_mem d_sub_buf = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for output
        region.origin = extrad->offset; // Specify the starting offset (in bytes)
        region.size = M * N * sizeof(float); // Specify the size of the sub-buffer
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, CL_MEM_WRITE_ONLY, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        if (ne0 == 4096 && ne1 == 128 && ne10 == 4096) {
            local_work_size_t[0]=4;
            local_work_size_t[1]=8;
        } else if (ne0 == 11008 && ne1 == 128 && ne10 == 4096) {
            local_work_size_t[0]=2;
            local_work_size_t[1]=8;
        } else if(ne0 == 4096 && ne1 == 128 && ne10 == 11008) {
            local_work_size_t[0]=1;
            local_work_size_t[1]=8;
        } else if(ne0 == 32000 && ne1 == 128 && ne10 == 4096) {
            local_work_size_t[0]=2;
            local_work_size_t[1]=8;
        }
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_0->q));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_0->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &d_sub_buf));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};
        if (ne0 == 4096 && ne1 == 128 && ne10 == 4096) {
            local_work_size[0] = 1;
            local_work_size[1] = 128;
        } else if (ne0 == 11008 && ne1 == 128 && ne10 == 4096) {
            local_work_size[0] = 2;
            local_work_size[1] = 64;
        } else if (ne0 == 4096 && ne1 == 128 && ne10 == 11008) {
            local_work_size[0] = 2;
            local_work_size[1] = 64;
        } else if (ne0 == 32000 && ne1 == 128 && ne10 == 4096) {
            local_work_size[0] = 2;
            local_work_size[1] = 64;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
    }
}

void ggml_cl_mul_mat_q4_1_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_1 * extra0_q4_1 = (ggml_tensor_extra_cl_q4_1 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];

    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32_coopmat,
            { extra0_q4_1->q, extra0_q4_1->d, extra0_q4_1->m }, src1, dst, K, M, N)) {
        return;
    }

    // Multi-column (N=3) verify GEMV for q4_1
    static const bool q41_mc3 = (getenv("GGML_OPENCL_Q4_1_MC3") != nullptr);
    const bool use_q41_mc3 = q41_mc3 && (ne1 >= 2 && ne1 <= 4) && (ne01 < 32768);

    if (ne1 == 1 || use_q41_mc3) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q4_1->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = use_q41_mc3 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32_mc3
                             : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_1_f32;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_1->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_1->m));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        if (use_q41_mc3) {
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int), &ne1));  // n_cols
        }

        size_t local_work_size[3] = {64, 4, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, 4, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_1_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_1->q));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_1->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_1->m));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}

// Single-column q5_0 GEMV. A narrow weight (512-row shared-expert gate/up) gets only 4
// workgroups, so split K into slices and sum them with the split-K reduce.
// GGML_OPENCL_Q5_MV_KSPLIT: 0/1 = off, N = force N slices.
static void ggml_cl_gemv_noshuffle_q5_0(ggml_backend_opencl_context * backend_ctx, const ggml_tensor_extra_cl_q5_0 * extra0,
        cl_mem qs_img, cl_mem b_img, cl_mem d_buf, cl_ulong offd, int ne00, int ne01, ggml_tensor * dst) {
    const int wgs = (int) CEIL_DIV(ne01/2, 64);
    const int nb  = ne00 / 32;
    static const char * ks_env = getenv("GGML_OPENCL_Q5_MV_KSPLIT");
    static const int    env_ks = ks_env ? atoi(ks_env) : -1;
    int s = 1;
    if (backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32_splitk && backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32) {
        if (env_ks > 1) {
            s = env_ks;
        } else if (env_ks < 0) {
            while (wgs * s * 2 <= 16 && nb / (s * 2) >= 16) {
                s *= 2;
            }
        }
        s = std::min(s, nb);
    }

    size_t local_work_size[3] = {64, 4, 1};
    if (s <= 1) {
        cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &qs_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &d_buf));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        size_t global_work_size[3] = {(size_t) wgs * 64, 4, 1};
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        return;
    }

    const int kbs = CEIL_DIV(nb, s);
    s = CEIL_DIV(nb, kbs);
    backend_ctx->prealloc_splitk_partial.allocate(backend_ctx->context, (size_t) s * ne01 * sizeof(float));
    cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

    cl_kernel kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_0_f32_splitk;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &qs_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra0->d));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &partial));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int), &ne00));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int), &ne01));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int), &kbs));
    size_t global_work_size[3] = {(size_t) wgs * 64, 4, (size_t) s};
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
    CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
    CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &d_buf));
    CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offd));
    CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
    CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &s));
    size_t lr[3] = {64, 1, 1};
    size_t gr[3] = {(size_t) CEIL_DIV(ne01, 64) * 64, 1, 1};
    backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS

#ifdef GGML_OPENCL_USE_ADRENO_KERNELS
void ggml_cl_mul_mat_q5_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q5_0 * extra0_q5_0 = (ggml_tensor_extra_cl_q5_0 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32_coopmat,
            { extra0_q5_0->qs, extra0_q5_0->qh, extra0_q5_0->d }, src1, dst, K, M, N)) {
        return;
    }

    // 2..8 columns (MTP / speculative verify): the single-column GEMV once per column. At this
    // width the prefill GEMM below costs ~10x the GEMV per call on small weights (the q5_0 shared
    // experts of Qwen4-35B-A3B Q4_0). GGML_OPENCL_Q5_SMALLN_GEMV=0 opts out; =N sets the widest batch.
    static const int q5_smalln = [] {
        const char * e = getenv("GGML_OPENCL_Q5_SMALLN_GEMV");
        return e ? atoi(e) : 8;
    }();
    if (ne1 >= 2 && ne1 <= q5_smalln &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        src1->nb[1] == (size_t) K * sizeof(float) && dst->nb[1] == (size_t) M * sizeof(float) &&
        ((size_t) K * sizeof(float)) % backend_ctx->alignment == 0 && offset1 % backend_ctx->alignment == 0) {
        for (int c = 0; c < ne1; ++c) {
            ggml_tensor src1_c = *src1;
            ggml_tensor dst_c  = *dst;
            src1_c.ne[1] = 1;
            dst_c.ne[1]  = 1;
            src1_c.view_offs += (size_t) c * src1->nb[1];
            dst_c.view_offs  += (size_t) c * dst->nb[1];
            ggml_cl_mul_mat_q5_0_f32_adreno(backend, src0, &src1_c, &dst_c);
        }
        return;
    }

    if (ne1 == 1) {
        cl_mem qs_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for qs
        img_fmt = { CL_R, CL_UNSIGNED_INT32 };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q5_0->qs;
        CL_CHECK((qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        ggml_cl_gemv_noshuffle_q5_0(backend_ctx, extra0_q5_0, qs_img, b_img, extrad->data_device, offsetd, ne00, ne01, dst);

        CL_CHECK(clReleaseMemObject(qs_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // dp4a (int8) dense q5_0 prefill GEMM, default off
        static const char * q5_dense_dp4a_env = getenv("GGML_OPENCL_Q5_DENSE_DP4A");
        static const char * q5_dense_wimg_env = getenv("GGML_OPENCL_Q5_DENSE_DP4A_WIMG");
        const bool q5_dense_wimg_on = q5_dense_wimg_env && (atoi(q5_dense_wimg_env) != 0);
              bool q5_dense_dp4a_on = q5_dense_wimg_on
            ? true
            : (q5_dense_dp4a_env && (atoi(q5_dense_dp4a_env) != 0));
        // dot prod has to be available
        q5_dense_dp4a_on = backend_ctx->has_integer_dot && q5_dense_dp4a_on;

        if (q5_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a
                && N > 8 && (K % 32 == 0) && (M % 64 == 0)) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            // optional qs texture (image1d_buffer over the nibble plane; the same
            // CL_R/UINT32 view, width M*K/8, the GEMV path builds).
            cl_mem q5_qs_img = nullptr;
            bool use_wimg = q5_dense_wimg_on;
            if (use_wimg) {
                const size_t tex = (size_t)M * (size_t)K / 8;  // uint32 texels (2 ushorts/texel)
                if (tex == 0 || tex > backend_ctx->image_max_buffer_size) {
                    use_wimg = false;
                } else {
                    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = tex;
                    img_desc.buffer      = extra0_q5_0->qs;
                    q5_qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q5_qs_img == nullptr) { use_wimg = false; q5_qs_img = nullptr; }
                }
            }

            cl_kernel dk = use_wimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a_wimg
                                    : backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_q8_1_dp4a;
            int ai = 0;
            if (use_wimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &q5_qs_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &extra0_q5_0->qs));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_0->qh));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_0->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (q5_qs_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q5_qs_img));
            }
            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_0_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q5_0->qs));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_0->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_0->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}

void ggml_cl_mul_mat_q5_1_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q5_1 * extra0_q5_1 = (ggml_tensor_extra_cl_q5_1 *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ne1 == 1) {
        cl_mem qs_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for qs
        img_fmt = { CL_R, CL_UNSIGNED_INT32 };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_q5_1->qs;
        CL_CHECK((qs_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_1_f32;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &qs_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_1->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_1->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q5_1->m));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));

        size_t local_work_size[3] = {64, 4, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, 4, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(qs_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_1_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q5_1->qs));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_1->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_1->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q5_1->m));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}

void ggml_cl_mul_mat_iq4_nl_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_iq4_nl * extra0_iq4_nl = (ggml_tensor_extra_cl_iq4_nl *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];

    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % 32 == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ne1 == 1) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer = extra0_iq4_nl->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq4_nl_f32;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_iq4_nl->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &ne01));

        size_t local_work_size[3] = {64, 4, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, 4, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // dp4a (int8) dense IQ4_NL prefill GEMM. Quantizes the [N,K] activations to
        // q8_1 and runs the int8 dot instead of the f16 half-dot. Large-batch
        // (ne1>8) only
        static const char * iq4nl_dense_dp4a_env = getenv("GGML_OPENCL_IQ4NL_DENSE_DP4A");
        bool iq4nl_dense_dp4a_on = iq4nl_dense_dp4a_env
            ? (atoi(iq4nl_dense_dp4a_env) != 0)
            : ggml_cl_dense_dp4a_default_on(backend_ctx);
        // dot prod has to be available
        iq4nl_dense_dp4a_on = backend_ctx->has_integer_dot && iq4nl_dense_dp4a_on;

        if (iq4nl_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a
                && N > 8 && (K % 32 == 0) && (M % 64 == 0)) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_iq4_nl->q));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_iq4_nl->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_nl_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_iq4_nl->q));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_iq4_nl->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne1));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3] = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}

void ggml_cl_mul_mat_q8_0_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    GGML_ASSERT(src0->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(src1->type == GGML_TYPE_F32);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    // SoA extra lives on view_src (view->extra is pre-SoA).
    const ggml_tensor * soa0_src = src0->view_src != nullptr ? src0->view_src : src0;
    ggml_tensor_extra_cl_q8_0 * extra0_q8_0 = (ggml_tensor_extra_cl_q8_0 *)soa0_src->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];
    const int  ne02 = src0->ne[2];

    const int  ne10 = src1->ne[0];
    const int  ne12 = src1->ne[2];

    const int  ne0 = dst->ne[0];
    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 == ne10);
    GGML_ASSERT((ne00 % 32) == 0);
    GGML_ASSERT(ne0 == ne01);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    if (ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_coopmat,
            { extra0_q8_0->q, extra0_q8_0->d }, src1, dst, K, M, N)) {
        return;
    }

    // Multi-column verify GEMV for ne1 2..4, reuses the ne1 == 1 image setup.
    // Default on for X2E, GGML_OPENCL_Q8_0_MC=0/1 forces it.
    static const char * q8_mc_env = getenv("GGML_OPENCL_Q8_0_MC");
    const bool q8_mc = q8_mc_env ? atoi(q8_mc_env) != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
    const bool use_q8_mc = q8_mc && ne1 >= 2 && ne1 <= 4;

    if (ne1 == 1 || use_q8_mc) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q
        img_fmt = { CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 4;
        img_desc.buffer = extra0_q8_0->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // create a sub_buffer for B
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer((extra1->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        if (use_q8_mc) {
            kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_mc;

            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int),      &ne1));

            size_t wavesize = backend_ctx->adreno_wave_size;
            size_t local_work_size[]  = { wavesize, 4, 1 };
            size_t global_work_size[] = { CEIL_DIV(M, wavesize)*wavesize, 4, 1 };

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // Split-K for small-M decode GEMVs. The base kernel puts one output row
        // per lane and splits K only inside one workgroup, so M is the sole source
        // of workgroup parallelism: gpt-oss's K and V projections are M=512 = 8
        // workgroups on a 16-CU X2, and the kernel measures 48 GB/s where the
        // M=2880/4096 projections in the same decode graph reach 122-123. Mirrors
        // the q4_0/q4_K split-K above and reuses their reduce kernel.
        //
        // Enabled where it is measured to win, like the q4_K gate: X2-90 +2.8%
        // tg32 @d4096 on gpt-oss; Adreno 840 (12 CU) NEUTRAL on Llama-3.2-3B-Q8_0
        // (0.0% @d4096 -- its K/V proj is M=1024 = 16 workgroups, which already
        // fills 12 CUs). Unmeasured on X1E/A7X/A6X and the q4_K split-K measured
        // -0.7% on X1E, so the default is not widened on absence of evidence.
        static const bool q8_splitk_env_set = []{
            const char * e = std::getenv("GGML_OPENCL_Q8_GEMV_SPLITK");
            return e && e[0] != '\0';
        }();
        static const bool q8_splitk_env_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q8_GEMV_SPLITK");
            return !(e && e[0] == '0');
        }();
        const bool q8_splitk_on = q8_splitk_env_set
            ? q8_splitk_env_on
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
        if (q8_splitk_on && backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_splitk &&
            ne01 <= 1024 && ne01 % 64 == 0) {
            const int    nsg    = 8;
            const int    ksplit = 8;                        // -> 8 * M/64 workgroups
            const size_t gx     = (size_t) CEIL_DIV(ne01, 64) * 64;

            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t) ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32_splitk;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &q_img));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &partial));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_int), &ne00));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_int), &ne01));
            size_t lsk[3] = { 64, (size_t) nsg, 1 };
            size_t gsk[3] = { gx, (size_t) (nsg * ksplit), 1 };
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = { 64, 1, 1 };
            size_t gr[3] = { (size_t) CEIL_DIV(ne01, 64) * 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q8_0_f32;

        int r2 = 1;
        int r3 = 1;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img));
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

        size_t wavesize = backend_ctx->adreno_wave_size;
        size_t local_work_size[]  = { wavesize, 4, 1 };
        size_t global_work_size[] = { CEIL_DIV(M, wavesize)*wavesize, 4, 1 };

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        static const char * q8_bin_dp4a_env = getenv("GGML_OPENCL_Q8_0_BIN_DP4A");
        const bool q8_bin_dp4a_on = backend_ctx->has_integer_dot &&
            (q8_bin_dp4a_env ? (atoi(q8_bin_dp4a_env) != 0) : true);

        if (q8_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin
                && M % 64 == 0) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);

            const size_t N_pad = ((size_t)N + 31) / 32 * 32;
            const size_t n_blocks_pad = N_pad * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks_pad * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks_pad * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem q_img = nullptr;
            img_fmt = { CL_R, CL_UNSIGNED_INT32 };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * (size_t)K / 4;
            img_desc.buffer      = extra0_q8_0->q;
            CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            cl_mem d_sub_buf = nullptr;
            cl_mem d_img = nullptr;
            region.origin = extrad->offset;
            region.size = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub_buf;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_ila_a8_bin;
            cl_uint ne00_u = (cl_uint)K;
            cl_uint ne01_u = (cl_uint)M;
            CL_CHECK(clSetKernelArg(dk, 0, sizeof(cl_mem),  &q_img));
            CL_CHECK(clSetKernelArg(dk, 1, sizeof(cl_mem),  &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(dk, 2, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, 3, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, 4, sizeof(cl_mem),  &d_img));
            CL_CHECK(clSetKernelArg(dk, 5, sizeof(cl_uint), &ne00_u));
            CL_CHECK(clSetKernelArg(dk, 6, sizeof(cl_uint), &ne01_u));
            CL_CHECK(clSetKernelArg(dk, 7, sizeof(int),     &N));

            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub_buf));
            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        // dp4a dense q8_0 prefill GEMM. Quantizes the [N,K] activations to
        // q8_1 and runs the int8 dot instead of the f16 half-dot. Large-batch
        // (ne1>8) only; q8_0 weights are already int8 (no requant) and symmetric
        // (no min term)
        static const char * q8_dense_dp4a_env = getenv("GGML_OPENCL_Q8_DENSE_DP4A");
        static const char * q8_dense_wimg_env = getenv("GGML_OPENCL_Q8_DENSE_DP4A_WIMG");
        const bool q8_dense_wimg_on = q8_dense_wimg_env && (atoi(q8_dense_wimg_env) != 0);

        const bool q8_bin_loaded = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin != nullptr);
        // bin kernel takes precedence
        bool q8_dense_dp4a_on = q8_dense_wimg_on
            ? true
            : q8_dense_dp4a_env
            ? (atoi(q8_dense_dp4a_env) != 0)
            : (ggml_cl_dense_dp4a_default_on(backend_ctx) && !q8_bin_loaded);
        // dot prod has to be available
        q8_dense_dp4a_on = backend_ctx->has_integer_dot && q8_dense_dp4a_on;

        if (q8_dense_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a
                && N > 8 && (K % 32 == 0) && (M % 64 == 0)) {
            cl_mem a_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((a_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &a_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            // optional weight texture, the same CL_R/UINT32 view, width M*K/4
            cl_mem q8_q_img = nullptr;
            bool use_wimg = q8_dense_wimg_on;
            if (use_wimg) {
                const size_t tex = (size_t)M * (size_t)K / 4;  // uint32 texels
                if (tex == 0 || tex > backend_ctx->image_max_buffer_size) {
                    use_wimg = false;
                } else {
                    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = tex;
                    img_desc.buffer      = extra0_q8_0->q;
                    q8_q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q8_q_img == nullptr) { use_wimg = false; q8_q_img = nullptr; }
                }
            }

            static const char * q8_0_act_vload4_env = getenv("GGML_OPENCL_Q8_0_DP4A_ACT_VLOAD4");
            const bool q8_0_act_vload4_on = q8_0_act_vload4_env == nullptr || atoi(q8_0_act_vload4_env) != 0;
            cl_kernel dk = use_wimg
                ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_wimg
                : q8_0_act_vload4_on
                    ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a_act_vload4
                    : backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_q8_1_dp4a;
            int ai = 0;
            if (use_wimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &q8_q_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &extra0_q8_0->q));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (q8_q_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q8_q_img));
            }
            CL_CHECK(clReleaseMemObject(a_sub));
            return;
        }

        const bool have_a8 = (backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin != nullptr);

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q8_0, {
                { extra0_q8_0->q, CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 8 },
                { extra0_q8_0->d, CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 64 } }, src0, src1, dst)) {
            return;
        }

        if (!have_a8 && backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin && M >= 64) {
            const int gemm_tile_n = 32;
            int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

            cl_mem a_img_a7  = nullptr;
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * K / 4;
            img_desc.buffer      = extra0_q8_0->q;
            CL_CHECK((a_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &a_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q8_0->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(a_img_a7));
            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        // use bin kernel if available
        if (backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin) {
            int K_pad = K;

            cl_mem b_sub_buf = nullptr;
            cl_mem d_sub_buf = nullptr;

            cl_mem a_img = nullptr;
            cl_mem s_img = nullptr;
            cl_mem b_img = nullptr;
            cl_mem d_img = nullptr;

            // subbuffer for activations
            region.origin = offset1;
            region.size = K_pad * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // Create subbuffer and image1d_buffer for dst
            region.origin = (extrad->offset); // + dst->view_offs;
            region.size = M * N * sizeof(float);
            CL_CHECK((d_sub_buf = clCreateSubBuffer((extrad->data_device), 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            // create an image for A
            img_fmt = { CL_R, CL_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 4;    // Divide by 4 for char -> float
            img_desc.buffer = extra0_q8_0->q;
            CL_CHECK((a_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // create an image for Scale
            img_fmt = { CL_R, CL_HALF_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 32;    // Block size is 32
            img_desc.buffer = extra0_q8_0->d;
            CL_CHECK((s_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // create an image for B from sub_buffer
            img_fmt = {CL_R, CL_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = K_pad * N;
            img_desc.buffer = b_sub_buf;
            CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // img for d
            img_fmt = {CL_R, CL_FLOAT};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * N;
            img_desc.buffer = d_sub_buf;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // gemm
            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32_bin;

            bool layoutA_Mfirst = true;
            bool layoutS_Mfirst = true;
            bool layoutB_Nfirst = false;
            bool layoutC_Mfirst = true;

            cl_uint lineStrideMatrixAinBytes = layoutA_Mfirst ? M * 4 : K;                // int8
            cl_uint lineStrideMatrixSinBytes = layoutS_Mfirst ? M * 2 : (K / 32) * 2;     // fp16
            cl_uint lineStrideMatrixBinBytes = layoutB_Nfirst ? N * 4 : K_pad * 4;        // fp32
            cl_uint lineStrideMatrixCinBytes = layoutC_Mfirst ? M * 4 : N * 4;            // fp32

            CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem), &a_img));
            CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem), &s_img));
            CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(kernel,  3, sizeof(int),    &extra1->offset));
            CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem), &d_img));
            CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),    &extrad->offset));
            CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),    &lineStrideMatrixAinBytes));
            CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),    &lineStrideMatrixSinBytes));
            CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),    &lineStrideMatrixBinBytes));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),    &lineStrideMatrixCinBytes));

            size_t global_work_size[] = { 64, (size_t)CEIL_DIV(M, 64), (size_t)CEIL_DIV(N, 64)};
            size_t local_work_size[]  = { 64, 2, 2 };

            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(d_sub_buf));
            CL_CHECK(clReleaseMemObject(a_img));
            CL_CHECK(clReleaseMemObject(s_img));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(d_img));
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q8_0_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q8_0->q));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q8_0->d));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(int),      &K));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(int),      &M));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),      &padded_N));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &N));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_ulong), &offsetd));

        size_t global_work_size[] = { (size_t)CEIL_DIV(N, 8), (size_t)CEIL_DIV(M, 4), 1 };
        size_t local_work_size[]  = { 2, 128, 1 };

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img_trans));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    }
}

static bool ggml_cl_coopk_c8_image(
        ggml_backend_opencl_context * backend_ctx,
        ggml_cl_buffer & buffer,
        size_t bytes,
        cl_mem & image,
        cl_mem & image_buffer,
        size_t & image_bytes
) {
    if (bytes / 16 > backend_ctx->image_max_buffer_size) {
        return false;
    }
    if (image != nullptr && image_buffer == buffer.buffer && image_bytes >= bytes) {
        return true;
    }
    if (image != nullptr) {
        CL_CHECK(clReleaseMemObject(image));
        image = nullptr;
    }

    image_buffer = nullptr;
    image_bytes = 0;

    cl_image_format format = {CL_RGBA, CL_UNSIGNED_INT32};
    cl_image_desc desc = {};
    desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    desc.image_width = bytes / 16;
    desc.buffer = buffer.buffer;

    cl_int err;
    image = clCreateImage(backend_ctx->context, CL_MEM_READ_ONLY, &format, &desc, nullptr, &err);
    if (err != CL_SUCCESS) {
        image = nullptr;
        return false;
    }

    image_buffer = buffer.buffer;
    image_bytes = bytes;
    return true;
}

static int ggml_cl_coopk_ksplit(const ggml_backend_opencl_context * backend_ctx, int base_wg, int n_blocks) {
    const int cu = MAX(1, (int) backend_ctx->fa.compute_units);
    int ksplit = 1;
    float best_eff = 0.0f;
    for (int k = 1; k <= MIN(8, n_blocks); ++k) {
        const int wg = base_wg * k;
        const int waves = CEIL_DIV(wg, cu);
        const float eff = (float) wg / (waves * cu);
        if (eff > best_eff + 0.06f) {
            best_eff = eff;
            ksplit = k;
        }
    }
    return ksplit;
}

// Time estimate for a decode GEMV grid of n_wg workgroups of waves_per_wg waves,
// in units of one workgroup's run when bandwidth is not the limit. The workgroups
// are spread over the resident slots, not just the compute units: a unit holds
// about 16 waves of these kernels, so a grid that overflows the slots by a little
// runs a second, mostly idle round (60 workgroups of 4 waves on the X2-85's 12
// units, 80 on the X2-90's 16, were both slower than no split). A round with more
// than 8 waves per unit is bandwidth-bound, so its time grows with its waves.
static float ggml_cl_gemv_rounds(const ggml_backend_opencl_context * backend_ctx, int n_wg, int waves_per_wg) {
    const int cu       = MAX(1, (int) backend_ctx->fa.compute_units);
    const int resident = cu * MAX(1, 16 / waves_per_wg);
    float t = 0.0f;
    for (int left = n_wg; left > 0; left -= resident) {
        t += MAX(1.0f, (float) (MIN(left, resident) * waves_per_wg) / (cu * 8));
    }
    return t;
}

// K slices for a decode GEMV of base_wg workgroups: the fastest estimate, the
// largest on a tie (bandwidth-bound grids tie, and measure best with more slices).
// The env (a slice count, 1 = no split) overrides it.
static int ggml_cl_gemv_ksplit(const ggml_backend_opencl_context * backend_ctx, int base_wg, int waves_per_wg,
                               int max_ksplit, const char * env) {
    const char * e = env ? std::getenv(env) : nullptr;
    if (e && e[0] != '\0') {
        return MAX(1, MIN(max_ksplit, atoi(e)));
    }
    int   best   = 1;
    float best_t = ggml_cl_gemv_rounds(backend_ctx, base_wg, waves_per_wg);
    for (int k : {2, 3, 4, 6, 8}) {
        if (k > max_ksplit) {
            break;
        }
        const float t = ggml_cl_gemv_rounds(backend_ctx, base_wg * k, waves_per_wg) / k;
        if (t <= best_t * 1.001f) {
            best   = k;
            best_t = t;
        }
    }
    return best;
}

// Subgroups per workgroup (= K-split) of the four-row q4_K bin decode GEMVs: 12 up to
// 4096 rows, 6 above, capped by the kernel's max workgroup. GGML_OPENCL_Q4K_BIN_R4_NSG
// overrides.
static size_t ggml_cl_q4_k_bin_r4_nsg(const ggml_backend_opencl_context * backend_ctx, cl_kernel kernel, int m) {
    static const int env = [] {
        const char * e = getenv("GGML_OPENCL_Q4K_BIN_R4_NSG");
        return e ? atoi(e) : 0;
    }();
    size_t nsg = env > 0 ? (size_t) env : (m <= 4096 ? 12 : 6);
    const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
    while (nsg > 1 && 64 * nsg > maxwg) { nsg--; }
    return nsg;
}

static void ggml_cl_mul_mat_q4_k_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_K * extra0_q4_k = (ggml_tensor_extra_cl_q4_K *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    const int coopk_c8_min_n = backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E ? 2 : 5;
    if (backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c8 != nullptr &&
        N >= coopk_c8_min_n && N <= 8 && M > 0 && K > 0 && M % 256 == 0 && K % 256 == 0 &&
        src0->ne[0] == K && src0->ne[1] == M && dst->ne[1] == N &&
        K <= INT_MAX / 8 && (int64_t) M * K / 8 <= INT_MAX &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src0->view_src == nullptr &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
    ) {
        const int kb = K / 32;
        const size_t qa_bytes = (size_t) 8 * K;
        const size_t ds_bytes = (size_t) 16 * kb * sizeof(cl_half);

        backend_ctx->prealloc_moe_qa.allocate(context, qa_bytes);
        backend_ctx->prealloc_moe_da.allocate(context, ds_bytes);

        if (ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_qa, qa_bytes,
                                  backend_ctx->coopk_c8_qa_image, backend_ctx->coopk_c8_qa_buffer, backend_ctx->coopk_c8_qa_image_bytes) &&
            ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_da, ds_bytes,
                                  backend_ctx->coopk_c8_ds_image, backend_ctx->coopk_c8_ds_buffer, backend_ctx->coopk_c8_ds_image_bytes)
        ) {
            const int n_blocks = N * kb;

            cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1_k4;
            CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &extra1->data_device));
            CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(quant, 4, sizeof(int), &n_blocks));
            CL_CHECK(clSetKernelArg(quant, 5, sizeof(int), &kb));

            size_t quant_local[] = {64};
            size_t quant_global[] = {(size_t) 8 * kb};
            backend_ctx->enqueue_ndrange_kernel(quant, 1, quant_global, quant_local, dst);

            int ksplit = ggml_cl_coopk_ksplit(backend_ctx, M / 256, kb);
            if (backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 == nullptr) {
                ksplit = 1;
            }

            cl_mem out = extrad->data_device;
            cl_ulong out_offset = offsetd;

            if (ksplit > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(context, (size_t) ksplit * M * N * sizeof(float));
                out = backend_ctx->prealloc_splitk_partial.buffer;
                out_offset = 0;
            }

            const cl_uchar mask_d6  = 0x3F;
            const cl_uchar mask_d4  = 0x0F;
            const cl_uchar mask_hi2 = 0xC0;

            const size_t nsg = backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c8;
            cl_kernel gemm = backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c8;

            CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem), &extra0_q4_k->q));
            CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem), &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem), &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem), &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem), &backend_ctx->coopk_c8_qa_image));
            CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem), &backend_ctx->coopk_c8_ds_image));
            CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem), &out));
            CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_ulong), &out_offset));
            CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int), &M));
            CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int), &K));
            CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int), &N));
            CL_CHECK(clSetKernelArg(gemm, 11, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(gemm, 12, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(gemm, 13, sizeof(cl_uchar), &mask_hi2));
            CL_CHECK(clSetKernelArg(gemm, 14, sizeof(int), &ksplit));

            size_t local[] = {64, nsg, 1};
            size_t global[] = {(size_t) M / 4, nsg * ksplit, 1};
            backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);

            if (ksplit > 1) {
                const int rows = M * N;
                cl_kernel reduce = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(reduce, 0, sizeof(cl_mem), &out));
                CL_CHECK(clSetKernelArg(reduce, 1, sizeof(cl_mem), &extrad->data_device));
                CL_CHECK(clSetKernelArg(reduce, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(reduce, 3, sizeof(int), &rows));
                CL_CHECK(clSetKernelArg(reduce, 4, sizeof(int), &ksplit));
                size_t reduce_local[] = {64};
                size_t reduce_global[] = {(size_t) CEIL_DIV(rows, 64) * 64};
                backend_ctx->enqueue_ndrange_kernel(reduce, 1, reduce_global, reduce_local, dst);
            }
            return;
        }
    }

    // CoopK handles with _bin use the bin weight layout (uint-transposed q), with K-major Q8_1 activations (K contiguous).
    if (ne1 >= 2 && ne1 <= 4 &&
        ggml_cl_coopk_dp4a_narrow_on(backend_ctx, dst, backend_ctx->mul_mat.rows_coopk_dp4a_q4_k) &&
        backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c4 != nullptr &&
        ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c2
                    : backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c4) != nullptr) {
        cl_mem b_sub_buf = nullptr;
        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // Allocate all kernel columns; padded columns have independent accumulators and are not stored.
        const int    cols            = (ne1 <= 2) ? 2 : 4;
        const size_t size_qa         = (size_t)cols * K * sizeof(cl_char);
        const size_t n_blocks_padded = (size_t)cols * (K / 32);
        const size_t size_qa_prev    = backend_ctx->prealloc_moe_qa.size;
        const size_t size_da_prev    = backend_ctx->prealloc_moe_da.size;
        backend_ctx->prealloc_moe_qa.allocate(context, size_qa);
        backend_ctx->prealloc_moe_da.allocate(context, n_blocks_padded * sizeof(cl_half));
        backend_ctx->prealloc_moe_sa.allocate(context, n_blocks_padded * sizeof(cl_half));
        if (backend_ctx->prealloc_moe_qa.size != size_qa_prev) {
            const cl_char z8 = 0;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                         &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
        }
        if (backend_ctx->prealloc_moe_da.size != size_da_prev) {
            const cl_half z16 = 0;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                         &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                         &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
        }

        cl_int n_blocks = (cl_int)((size_t)N * (K / 32));
        cl_kernel kernel_quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
        CL_CHECK(clSetKernelArg(kernel_quant, 0, sizeof(cl_mem), &b_sub_buf));
        CL_CHECK(clSetKernelArg(kernel_quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(kernel_quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(kernel_quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(kernel_quant, 4, sizeof(cl_int), &n_blocks));
        size_t local_work_size_quant[1]  = { 64 };
        size_t global_work_size_quant[1] = { (size_t)((((size_t)n_blocks + 63) / 64) * 64) };
        backend_ctx->enqueue_ndrange_kernel(kernel_quant, 1, global_work_size_quant, local_work_size_quant, dst);

        cl_kernel kernel_coopk = (ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c2
                                            : backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_bin_c4;
        const int nsg_selected = (ne1 <= 2) ? backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c2
                                            : backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c4;
        const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
        const cl_int   n_padded = cols;
        CL_CHECK(clSetKernelArg(kernel_coopk,  0, sizeof(cl_mem),   &extra0_q4_k->q));
        CL_CHECK(clSetKernelArg(kernel_coopk,  1, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel_coopk,  2, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel_coopk,  3, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel_coopk,  4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
        CL_CHECK(clSetKernelArg(kernel_coopk,  5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
        CL_CHECK(clSetKernelArg(kernel_coopk,  6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
        CL_CHECK(clSetKernelArg(kernel_coopk,  7, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel_coopk,  8, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel_coopk,  9, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel_coopk, 10, sizeof(cl_int),   &n_padded));
        CL_CHECK(clSetKernelArg(kernel_coopk, 11, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel_coopk, 12, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(kernel_coopk, 13, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel_coopk, 14, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel_coopk, 15, sizeof(cl_uchar), &mask_hi2));

        // Each width can compile with a different subgroup count.
        const size_t nsg = (size_t)nsg_selected;
        size_t local_work_size[3]  = { 64, nsg, 1 };
        size_t global_work_size[3] = { (size_t)(ne01 / backend_ctx->mul_mat.rows_coopk_dp4a_q4_k), nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel_coopk, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        return;
    }

    if (ne1 == 1) {
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img     = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // Split K across workgroups where the output alone cannot fill the GPU (X2E,
        // m <= 2560: 40 workgroups of 64 rows on 16 compute units at m = 2560).
        // GGML_OPENCL_Q4_K_BIN_SPLITK=0/1 turns it off/on.
        static const int bin_splitk_env = [] {
            const char * e = getenv("GGML_OPENCL_Q4_K_BIN_SPLITK");
            return (e && e[0]) ? (e[0] != '0' ? 1 : 0) : -1;
        }();
        const bool bin_splitk = bin_splitk_env >= 0 ? bin_splitk_env == 1 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
        if (bin_splitk && ne01 <= 2560 &&
            backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk != nullptr &&
            backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 != nullptr) {
            const cl_int ksplit = (ne01 <= 512) ? 8 : 4;
            backend_ctx->prealloc_splitk_partial.allocate(context, (size_t) ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans_splitk;
            CL_CHECK(clSetKernelArg(ks, 0, sizeof(cl_mem), &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(ks, 1, sizeof(cl_mem), &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(ks, 2, sizeof(cl_mem), &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(ks, 3, sizeof(cl_mem), &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(ks, 4, sizeof(cl_mem), &b_img));
            CL_CHECK(clSetKernelArg(ks, 5, sizeof(cl_mem), &partial));
            CL_CHECK(clSetKernelArg(ks, 6, sizeof(cl_int), &ne00));
            CL_CHECK(clSetKernelArg(ks, 7, sizeof(cl_int), &ne01));
            CL_CHECK(clSetKernelArg(ks, 8, sizeof(cl_int), &ksplit));
            size_t lsk[3] = { 64, 8, 1 };
            size_t gsk[3] = { (size_t) ne01, (size_t) (8 * ksplit), 1 };
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = { 64, 1, 1 };
            size_t gr[3] = { (size_t) CEIL_DIV(ne01, 64) * 64, 1, 1 };
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        // Four rows per lane, every operand an image (the images exist only where the
        // kernel was built).
        if (extra0_q4_k->q_img4 != nullptr) {
            cl_kernel k4 = backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4;
            CL_CHECK(clSetKernelArg(k4, 0, sizeof(cl_mem),   &extra0_q4_k->q_img4));
            CL_CHECK(clSetKernelArg(k4, 1, sizeof(cl_mem),   &extra0_q4_k->d_img));
            CL_CHECK(clSetKernelArg(k4, 2, sizeof(cl_mem),   &extra0_q4_k->dm_img));
            CL_CHECK(clSetKernelArg(k4, 3, sizeof(cl_mem),   &extra0_q4_k->s_img));
            CL_CHECK(clSetKernelArg(k4, 4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(k4, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(k4, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(k4, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(k4, 8, sizeof(cl_int),   &ne01));

            const size_t nsg4 = ggml_cl_q4_k_bin_r4_nsg(backend_ctx, k4, ne01);
            size_t l4[3] = { 64, nsg4, 1 };
            size_t g4[3] = { (size_t) CEIL_DIV(ne01 / 4, 64) * 64, nsg4, 1 };
            backend_ctx->enqueue_ndrange_kernel(k4, 3, g4, l4, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        // Two rows per lane over the bin plane: each broadcast of the activation serves two
        // rows. Same subgroup count as the noshuffle decode GEMV (16, capped by the max WG).
        if (backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin != nullptr) {
            const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
            cl_kernel kb = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_bin;
            CL_CHECK(clSetKernelArg(kb,  0, sizeof(cl_mem),   &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(kb,  1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kb,  2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kb,  3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kb,  4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kb,  5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kb,  6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kb,  7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(kb,  8, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kb,  9, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(kb, 10, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(kb, 11, sizeof(cl_uchar), &mask_hi2));

            static const bool wide_env = [] {
                const char * e = getenv("GGML_OPENCL_Q4K_GEMV_WIDE");
                return !e || e[0] == '\0' || e[0] != '0';
            }();
            size_t nsg_y = wide_env ? 16 : 4;
            if (wide_env) {
                const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kb);
                while (nsg_y > 4 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
            }
            size_t lb[3] = { 64, nsg_y, 1 };
            size_t gb[3] = { (size_t)CEIL_DIV(ne01 / 2, 64) * 64, nsg_y, 1 };
            backend_ctx->enqueue_ndrange_kernel(kb, 3, gb, lb, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));

        size_t local_work_size[3]  = { 64, 8, 1 };
        size_t global_work_size[3] = { (size_t)ne01, 8, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        const int gemm_tile_n = 64;
        int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin != nullptr;

        static const char * q4_k_bin_dp4a_env = getenv("GGML_OPENCL_Q4_K_BIN_DP4A");
                     bool   q4_k_bin_dp4a_on  = q4_k_bin_dp4a_env
                                                  ? (atoi(q4_k_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q4_k_bin_dp4a_on = backend_ctx->has_integer_dot && q4_k_bin_dp4a_on;

        if (q4_k_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_int),  &N));

            size_t local_work_size[3]  = { 64, 1, 1 };
            size_t global_work_size[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q4_K, {
                { extra0_q4_k->q,  CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 16 },
                { extra0_q4_k->d,  CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q4_k->dm, CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q4_k->s,  CL_R,  CL_UNSIGNED_INT16, (size_t)M * K / 256 * 6 } }, src0, src1, dst)) {
            return;
        }

        if (!have_a8) {
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        cl_mem b_buf     = nullptr;
        if (N_pad == N) {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            b_buf = b_sub_buf;
        } else {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero), 0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded, offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
            b_buf = b_padded;
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N_pad;
        img_desc.buffer      = b_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_32b_trans_ila_a8_bin;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),  &extra0_q4_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),  &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),  &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),  &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),  &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),  &d_img));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_uint), &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uint), &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),     &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t m_tiles = (size_t)CEIL_DIV(M, 64);
        size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
    }
}

// Tiled q4_K head GEMV: kernel_gemv_noshuffle_q4_k_f32_tiled2 does the same work with the
// per-sub-block form s*sum(code*y) - m*sum(y). Adreno 850, gemma-4-E4B 262144 x 2560 head:
// 5.60 -> 3.88 ms per call (68 -> 97 GB/s). Default on for the 850 only, where it was
// measured. GGML_OPENCL_Q4K_TILED_V2=1 forces it on, =0 off.
static cl_kernel ggml_cl_q4k_tiled2_pick(const ggml_backend_opencl_context * ctx) {
    static const int env = []{
        const char * e = std::getenv("GGML_OPENCL_Q4K_TILED_V2");
        return (e && e[0] != '\0') ? (e[0] != '0' ? 1 : 0) : -1;
    }();
    const bool is_850 = ctx->gpu_family == GPU_FAMILY::ADRENO &&
                        strstr(ctx->device_name.c_str(), "850") != NULL;
    const bool on = (env < 0 ? is_850 : env == 1) &&
                    ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled2 != nullptr;
    return on ? ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled2 : ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_tiled;
}

void ggml_cl_mul_mat_q4_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_K * extra0_q4_k = (ggml_tensor_extra_cl_q4_K *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int  ne00 = src0->ne[0];
    const int  ne01 = src0->ne[1];

    const int  ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int              err;
    cl_image_format     img_fmt;
    cl_image_desc       img_desc;
    cl_buffer_region    region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    cl_uchar mask_d6 = 0x3F;
    cl_uchar mask_d4 = 0x0F;
    cl_uchar mask_hi2 = 0xC0;

    // Multi-column verify GEMV
    static const bool q4k_mc3 = (getenv("GGML_OPENCL_Q4_K_MC3") != nullptr);
    const bool use_mc3 = q4k_mc3 && (ne1 == 3) && (ne01 < 32768);

    const bool use_bin = use_q4_k_bin_kernels(backend_ctx, src0);

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat,
            { extra0_q4_k->q, extra0_q4_k->s, extra0_q4_k->d, extra0_q4_k->dm }, src1, dst, K, M, N)) {
        return;
    }

    // coopmat GEMM on the plain (16-bit transposed) layout, so decode keeps the plain GEMV
    // and the fused GLU GEMV. Large-M weights (e.g. a tied Q4_K output) are stored tiled or flat
    // instead, the same weights the bin path excludes.
    if (!use_bin && src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        !use_q4k_tiled(backend_ctx, src0) && !use_flat_gemv_for_large_m_q4_K(backend_ctx, src0) &&
        ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_coopmat_q16,
            { extra0_q4_k->q, extra0_q4_k->s, extra0_q4_k->d, extra0_q4_k->dm }, src1, dst, K, M, N)) {
        return;
    }

    if (use_bin) {
        if (use_mc3) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q4_K_MC3 is bypassed by Q4_K binary kernels\n");
                warned = true;
            }
        }
        ggml_cl_mul_mat_q4_k_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }

    if (ne1 >= 2 && !use_mc3 && use_q4k_tiled(backend_ctx, src0) &&
        ggml_cl_mul_mat_coopk_tiled_c8(backend_ctx, backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_tiled_c8,
            backend_ctx->mul_mat.kernel_quant_a_q8_1_k4, backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k_bin_c8, 2,
            { extra0_q4_k->q, extra0_q4_k->s, extra0_q4_k->d, extra0_q4_k->dm }, mask_d6, 2, src0, src1, dst)) {
        return;
    }

    if (ne1 == 1 || use_mc3) {
        cl_mem q_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        const bool use_tiled = !use_mc3 && use_q4k_tiled(backend_ctx, src0);

        // image for q (not needed for the tiled path, which reads __global)
        if (!use_tiled) {
            img_fmt = { CL_R, CL_UNSIGNED_INT32};
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 2 / 4;
            img_desc.buffer = extra0_q4_k->q;
            CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
        }

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // 4-output-per-WI o4 variant for the long-vocab lm_head/embed GEMV
        // (ne01 = vocab ~256K on Gemma): shares one activation read across 4
        // output rows. Gated to large ne01 (lm_head/embed). Default on; opt-out
        // GGML_OPENCL_Q4K_GEMV_O4=0. (Skipped when mc3 handles the ne1==3 verify.)
        static const bool q4k_o4_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_O4");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        const bool use_q4k_o4 = !use_tiled && !use_mc3 && q4k_o4_env && (ne01 % 4 == 0) && (ne01 >= 32768);
        // Split-K across workgroups for small-M decode GEMVs. A single-token GEMV
        // makes only CEIL_DIV(M/2,64) workgroups; even with the wide intra-WG split
        // (16 subgroups) those all land on ONE CU, so small-M matmuls under-fill the
        // 16 CUs and their bandwidth falls well short of what the large-M FFN matmuls
        // reach. Adding a `ksplit` second grid dim that spreads K across WGs (+ a
        // reduce pass) fills the CUs. Gate is M<=2560: the tiny M<=1024 ones only
        // break even (the reduce dispatch eats the kernel win), but the big-K M=2560
        // cases (ffn_down, attn_output) make the per-call win dwarf the reduce, and
        // are byte-identical. ffn_gate/up (large M) fill the CUs already and are excluded.
        //
        // DEVICE-GATED. Split-K buys GPU time by spending an extra kernel LAUNCH (the
        // reduce), so it only pays where launches are cheap. That is a per-device
        // property and it does not travel from the X2-90 this was tuned on. Measured
        // with one binary, env A/B (tg32, GGML_OPENCL_Q4K_GEMV_SPLITK=0/1):
        //
        //     X2-90   +3.36%   gemma-4 E4B      (the number this gate was built on)
        //     840      -1.3%   Qwen3.5-4B-Q4_K_M   14.00 -> 13.85
        //     850     -20.0%   Qwen3-1.7B-Q4_K_M    6.97 -> 5.58  (6 interleaved reps)
        //
        // The kernel is not the problem. On the 850 split-K makes the GPU strictly
        // faster -- total busy 537 -> 485 ms, this GEMV 43.7 -> 34.0 us/call (-22%) --
        // and still costs a fifth of decode, because the +3696 reduce dispatches cost
        // ~550 us of HOST round-trip each against 2.7 us of GPU work (~200x; that part
        // is ~95% host-bound at decode). The 840 pays the same tax at ~42 us/dispatch.
        // Break-even needs launch cost below the ~9.7 us/call the split actually saves,
        // so this is not a "the 850 is slow" adjustment that a faster part would fix --
        // the 840 is 13x cheaper per launch and still loses.
        //
        // Enabled where it is measured to win, i.e. X2E only. The X1-85 was measured
        // afterwards and is NOT a win either: Qwen3.5-4B-Q4_K_M tg32, split-K off
        // 17.98/18.10/18.19 vs on 18.03/17.91/17.97 = -0.7%, so X1E stays excluded on
        // evidence rather than on absence of it. Do not widen this without a NEW
        // measurement. The env still forces either way so every device stays measurable.
        static const bool splitk_env_set = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_SPLITK");
            return e && e[0] != '\0';
        }();
        static const bool splitk_env_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_SPLITK");
            return !(e && e[0] == '0');
        }();
        const bool splitk_wg_env = splitk_env_set
            ? splitk_env_on
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
        // Gate: small-M decode GEMVs that under-fill the 16 CUs even with the wide
        // intra-WG split (all 16 subgroups land on one CU). M<=2560 covers Kcur/Vcur
        // (M=1024), Qcur (2048), attn_output + ffn_down (2560). The tiny ones
        // (M<=1024) only break even (reduce dispatch eats the kernel win), but the
        // big-K M=2560 cases (ffn_down K=10240 @182us, attn_output @42us) have a
        // large per-call win that dwarfs the ~5us reduce, so extending to 2560 nets
        // positive end-to-end. ffn_gate/up (M=10240) already fill the CUs -> excluded.
        const int splitk_n = splitk_wg_env && !use_tiled && !use_q4k_o4 && !use_mc3 && ne01 <= 2560
            ? ggml_cl_gemv_ksplit(backend_ctx, CEIL_DIV(ne01/2, 64), 8, 8, "GGML_OPENCL_Q4K_GEMV_KSPLIT") : 1;
        const bool use_splitk = splitk_n > 1;

        if (use_splitk) {
            const int    nsg    = 8;
            const int    ksplit = splitk_n;
            const size_t gx     = (size_t)CEIL_DIV(ne01/2, 64) * 64;

            backend_ctx->prealloc_splitk_partial.allocate(
                backend_ctx->context, (size_t)ksplit * ne01 * sizeof(float));
            cl_mem partial = backend_ctx->prealloc_splitk_partial.buffer;

            cl_kernel ks = backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_splitk;
            CL_CHECK(clSetKernelArg(ks, 0,  sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(ks, 1,  sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(ks, 2,  sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(ks, 3,  sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(ks, 4,  sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(ks, 5,  sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(ks, 6,  sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(ks, 7,  sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(ks, 8,  sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(ks, 9,  sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(ks, 10, sizeof(cl_uchar), &mask_hi2));
            size_t lsk[3] = {64, (size_t)nsg, 1};
            size_t gsk[3] = {gx, (size_t)(nsg * ksplit), 1};
            backend_ctx->enqueue_ndrange_kernel(ks, 3, gsk, lsk, dst);

            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t)CEIL_DIV(ne01, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);

            if (q_img) CL_CHECK(clReleaseMemObject(q_img));
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_img));
            return;
        }

        kernel = use_mc3    ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_mc3
               : use_tiled  ? ggml_cl_q4k_tiled2_pick(backend_ctx)
               : use_q4k_o4 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_o4
                            : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32;

        if (use_tiled) {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q4_k->q));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));
        } else {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &q_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_uchar), &mask_hi2));
        }

        // Wide K-split for the decode GEMV: the default 4-subgroup K-split leaves
        // each Adreno SP with only ~4 waves, too few to hide LPDDR weight-load
        // latency, so even the large FFN matmuls run well below the achievable
        // bandwidth. Widen to 16 subgroups/WG (= the 1024-lane Adreno WG max) so
        // each SP holds enough in-flight memory requests. Prefill is unaffected (the
        // GEMM path is separate) and coherence-identical (greedy output unchanged).
        // Applies to the plain base
        // GEMV only; tiled/o4/mc3 keep 4 (their reductions are hard-coded to 4).
        // Layout-safe: the base kernel derives its K-split from get_local_size(1)
        // and the packed block stride is a physical constant (independent of it).
        // Opt-out: GGML_OPENCL_Q4K_GEMV_WIDE=0.
        static const bool splitk_wide_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q4K_GEMV_WIDE");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        const bool   splitk_wide = splitk_wide_env && !use_tiled && !use_q4k_o4 && !use_mc3;
        size_t       nsg_y       = splitk_wide ? 16 : 4;
        // Cap the wide K-split by the kernel's real max WG. X1-class drivers cap
        // this GEMV at 768 (< 64*16 = 1024), so an uncapped lws aborts the
        // dispatch with CL_INVALID_WORK_GROUP_SIZE (-54) and breaks ALL q4_K
        // decode for M>2560. nsg_y is a pure K-split (the base kernel reads it
        // from get_local_size(1); the packed block stride is a physical constant),
        // so halving it stays coherent - just a narrower split. X2 keeps 16
        // (maxwg 1024); X1 falls to 8.
        if (splitk_wide) {
            const size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
            while (nsg_y > 4 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
        }
        size_t local_work_size[3] = {64, nsg_y, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(use_tiled ? ne01 : (use_q4k_o4 ? ne01/4 : ne01/2), 64)*64, nsg_y, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (q_img) CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {

        cl_mem b_sub_buf = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img = nullptr;
        cl_mem b_img_trans = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // Only the tiled kernels can read the tiled layout (use_q4k_tiled).
        if (use_q4k_tiled(backend_ctx, src0)) {
            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tbq = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tbq));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_kernel dk = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_K_f32_tiled_dp4a;
            CL_CHECK(clSetKernelArg(dk, 0, sizeof(cl_mem),   &extra0_q4_k->q));
            CL_CHECK(clSetKernelArg(dk, 1, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(dk, 2, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(dk, 3, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(dk, 4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, 5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, 6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, 7, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, 8, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, 9, sizeof(cl_int),   &ne00));
            CL_CHECK(clSetKernelArg(dk, 10, sizeof(cl_int),  &ne01));
            CL_CHECK(clSetKernelArg(dk, 11, sizeof(cl_int),  &ne1));

            const int WROWS_D = 4 * 64;
            const int BN_DP   = 8;
            size_t dlocal[3]  = {64, 4, 1};
            size_t dglobal[3] = {(size_t)CEIL_DIV(ne01, WROWS_D) * 64, 4, (size_t)CEIL_DIV(ne1, BN_DP)};
            backend_ctx->enqueue_ndrange_kernel(dk, 3, dglobal, dlocal, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // CoopK handles without _bin use the same untiled weight layout as gemm_noshuffle_q4_k_f32.
        // Activations use K-major Q8_1 SoA (K contiguous).
        if (ggml_cl_coopk_dp4a_narrow_on(backend_ctx, dst, backend_ctx->mul_mat.rows_coopk_dp4a_q4_k)
            && backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_c4 != nullptr
            && ((N <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_c2
                         : backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_c4) != nullptr) {
            const int    cols            = (N <= 2) ? 2 : 4;
            const size_t size_qa         = (size_t)cols * K * sizeof(cl_char);
            const size_t n_blocks_padded = (size_t)cols * (K / 32);
            const size_t size_qa_prev    = backend_ctx->prealloc_moe_qa.size;
            const size_t size_da_prev    = backend_ctx->prealloc_moe_da.size;
            backend_ctx->prealloc_moe_qa.allocate(context, size_qa);
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks_padded * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks_padded * sizeof(cl_half));
            if (backend_ctx->prealloc_moe_qa.size != size_qa_prev) {
                const cl_char z8 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                             &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
            }
            if (backend_ctx->prealloc_moe_da.size != size_da_prev) {
                const cl_half z16 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
            }

            cl_int n_blocks = (cl_int)((size_t)N * (K / 32));
            cl_kernel kernel_quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(kernel_quant, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(kernel_quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 4, sizeof(cl_int), &n_blocks));
            size_t local_work_size_quant[1]  = { 64 };
            size_t global_work_size_quant[1] = { (size_t)((((size_t)n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(kernel_quant, 1, global_work_size_quant, local_work_size_quant, dst);

            cl_kernel kernel_coopk = (N <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_c2
                                              : backend_ctx->mul_mat.kernel_gemm_coopk_q4_k_q8_1_dp4a_c4;
            const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
            const cl_int   n_padded = cols;
            CL_CHECK(clSetKernelArg(kernel_coopk,  0, sizeof(cl_mem),   &extra0_q4_k->q));
            CL_CHECK(clSetKernelArg(kernel_coopk,  1, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(kernel_coopk,  2, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(kernel_coopk,  3, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(kernel_coopk,  4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel_coopk,  5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel_coopk,  6, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel_coopk,  7, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel_coopk,  8, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kernel_coopk,  9, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(kernel_coopk, 10, sizeof(cl_int),   &n_padded));
            CL_CHECK(clSetKernelArg(kernel_coopk, 11, sizeof(cl_int),   &K));
            CL_CHECK(clSetKernelArg(kernel_coopk, 12, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(kernel_coopk, 13, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(kernel_coopk, 14, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(kernel_coopk, 15, sizeof(cl_uchar), &mask_hi2));

            const size_t nsg = (size_t)backend_ctx->mul_mat.nsg_coopk_dp4a_q4_k;
            size_t local_work_size[3]  = { 64, nsg, 1 };
            size_t global_work_size[3] = { (size_t)(M / backend_ctx->mul_mat.rows_coopk_dp4a_q4_k), nsg, 1 };
            backend_ctx->enqueue_ndrange_kernel(kernel_coopk, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size = K * (N + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B = N/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = K/4;
        int padded_height_B = (N + padding)/4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2] = { 1, 16 };
        size_t global_work_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // dp4a (int8) dense prefill GEMM and weight via texture
        static const char * q4k_dense_dp4a_env = getenv("GGML_OPENCL_Q4K_DENSE_DP4A");
        static const char * q4k_dense_wimg_env = getenv("GGML_OPENCL_Q4K_DENSE_DP4A_WIMG");

        const bool q4k_dense_wimg_on = q4k_dense_wimg_env && (atoi(q4k_dense_wimg_env) != 0);
              bool q4k_dense_dp4a_on = q4k_dense_wimg_on
            ? true
            : q4k_dense_dp4a_env
            ? (atoi(q4k_dense_dp4a_env) != 0)
            : ggml_cl_dense_dp4a_default_on(backend_ctx);

        // dp4 has to be available
        q4k_dense_dp4a_on = backend_ctx->has_integer_dot && q4k_dense_dp4a_on;

        // Min N for the dp4a prefill GEMM, default 9, i.e., ne1 > 8
        static const char * q4k_dp4a_minn_env = getenv("GGML_OPENCL_Q4K_DP4A_MINN");
        const int           q4k_dp4a_minn     = q4k_dp4a_minn_env ? atoi(q4k_dp4a_minn_env) : 9;

        if (q4k_dense_dp4a_on && N >= q4k_dp4a_minn && (K % 32 == 0) && (M % 64 == 0)) {
            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            // check if weights go through texture
            cl_mem q4k_q_img = nullptr;
            bool use_wimg = q4k_dense_wimg_on;
            if (use_wimg) {
                const size_t tex = (size_t)M * (size_t)K / 8;  // uint32 texels = bytes/4
                if (tex == 0 || tex > backend_ctx->image_max_buffer_size) {
                    use_wimg = false;
                } else {
                    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
                    memset(&img_desc, 0, sizeof(img_desc));
                    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
                    img_desc.image_width = tex;
                    img_desc.buffer      = extra0_q4_k->q;
                    q4k_q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err);
                    if (err != CL_SUCCESS || q4k_q_img == nullptr) {
                        use_wimg  = false;
                        q4k_q_img = nullptr;
                    }
                }
            }

            const bool use_narrow = backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow != nullptr
                                 && N <= backend_ctx->max_n_dp4a_narrow_q4_k;
            static const char * q4_k_act_vload4_env = getenv("GGML_OPENCL_Q4_K_DP4A_ACT_VLOAD4");
            const bool q4_k_act_vload4_on = q4_k_act_vload4_env == nullptr || atoi(q4_k_act_vload4_env) != 0;
            cl_kernel dk = use_narrow
                ? (use_wimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow_wimg
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_narrow)
                : use_wimg
                    ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_wimg
                    : q4_k_act_vload4_on
                        ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a_act_vload4
                        : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_q8_1_dp4a;
            int ai = 0;
            if (use_wimg) {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &q4k_q_img));
            } else {
                CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem), &extra0_q4_k->q));
            }
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_k->s));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_k->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q4_k->dm));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_hi2));
            const int tile_n = use_narrow ? backend_ctx->tile_n_dp4a_narrow_q4_k : backend_ctx->tile_n_dp4a_q4_k;
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, tile_n) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            if (q4k_q_img != nullptr) {
                CL_CHECK(clReleaseMemObject(q4k_q_img));
            }
            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_img_trans));
            return;
        }

        // gemm
        // Small-batch (medium n_q) occupancy fix: at ne1<=8 the 2x8 grid is
        // (1, ceil(M/2)) -> ~M/256 workgroups, which under-occupies the SP and
        // makes the GEMM much slower than the ne1==1 GEMV at the same weight
        // traffic. The _r1 (1-row) kernel doubles the M-axis workgroup count
        // and removes the accumulator spill. Opt-in via env while validating.
        static const bool q4k_gemm_r1   = (getenv("GGML_OPENCL_Q4K_GEMM_R1")   != nullptr);
        static const bool q4k_gemm_kimg = (getenv("GGML_OPENCL_Q4K_GEMM_KIMG") != nullptr);
        // Cooperative-K (intra-WG K-split + reduction) for the small-batch
        // (n_q in [2..8]) path: DEFAULT ON, opt out with GGML_OPENCL_Q4K_GEMM_COK=0.
        // Byte-identical greedy output; large-batch (ne1>8) untouched.
        static const char * q4k_cok_env = getenv("GGML_OPENCL_Q4K_GEMM_COK");
        static const bool q4k_gemm_cok  = (q4k_cok_env == nullptr) || (atoi(q4k_cok_env) != 0);
        const bool use_cok  = q4k_gemm_cok && (ne1 <= 8);
        const bool use_r1   = !use_cok && q4k_gemm_r1 && (ne1 <= 8);
        // Weights-as-image (L1/TPL1) for the small-batch weight-read-bound path.
        const bool use_kimg = !use_cok && !use_r1 && q4k_gemm_kimg && (ne1 <= 8);

        cl_mem q_img = nullptr;
        if (use_kimg) {
            img_fmt = { CL_R, CL_UNSIGNED_INT32 };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = M * K / 2 / 4;
            img_desc.buffer = extra0_q4_k->q;
            CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
        }

        kernel = use_cok  ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_cok
               : use_r1   ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_r1
               : use_kimg ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32_kimg
                          : backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_k_f32;
        int padded_N = N + padding;

        if (use_kimg) {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &q_img));
        } else {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra0_q4_k->q));
        }
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q4_k->s));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q4_k->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q4_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_uchar), &mask_hi2));

        size_t global_work_size[3];
        size_t local_work_size[3];
        if (use_cok) {
            // (COK_SG lanes x COK_NSG subgroups): one row per lane, K split
            // across the COK_NSG subgroups. ne01 is a multiple of 64.
            global_work_size[0] = (size_t)ne01;   // rows
            global_work_size[1] = 8;              // COK_NSG
            global_work_size[2] = 1;
            local_work_size[0] = 64;              // COK_SG
            local_work_size[1] = 8;               // COK_NSG
            local_work_size[2] = 1;
        } else if (use_r1) {
            // 1 row per WI (opt-in occupancy experiment).
            global_work_size[0] = (size_t)CEIL_DIV(ne1, 8);
            global_work_size[1] = (size_t)ne01;
            global_work_size[2] = 1;
            local_work_size[0] = 1;
            local_work_size[1] = 128;
            local_work_size[2] = 1;
        } else if (use_kimg) {
            // kimg is a 2-row tile (opt-in weights-as-image experiment).
            global_work_size[0] = (size_t)CEIL_DIV(ne1, 8);
            global_work_size[1] = (size_t)CEIL_DIV(ne01, 2);
            global_work_size[2] = 1;
            local_work_size[0] = 1;
            local_work_size[1] = 128;
            local_work_size[2] = 1;
        } else {
            // Default: x2-unified base kernel is the 4-row (gx<<2) tile.
            global_work_size[0] = (size_t)CEIL_DIV(ne1, 8);
            global_work_size[1] = (size_t)CEIL_DIV(ne01, 4);
            global_work_size[2] = 1;
            local_work_size[0] = 1;
            local_work_size[1] = 128;
            local_work_size[2] = 1;
        }

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);
        if (q_img) CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}

static void ggml_cl_mul_mat_q5_K_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl_q5_K * extra0_q5_k = (ggml_tensor_extra_cl_q5_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_buffer_region region;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;

    const int M = ne01;
    const int N = ne1;
    const int K = ne00;

    if (ne1 == 1) {
        cl_mem b_sub_buf  = nullptr;
        cl_mem b_img      = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q5_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q5_k->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int),   &ne01));

        size_t local_work_size[3]  = { 64, 8, 1 };
        size_t global_work_size[3] = { (size_t)ne01, 8, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        static const char * q5_k_bin_dp4a_env = getenv("GGML_OPENCL_Q5_K_BIN_DP4A");
                     bool   q5_k_bin_dp4a_on  = q5_k_bin_dp4a_env
                                                  ? (atoi(q5_k_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q5_k_bin_dp4a_on = backend_ctx->has_integer_dot && q5_k_bin_dp4a_on;

        if (q5_k_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_int),  &N));

            size_t local_work_size_dp4a[3]  = { 64, 1, 1 };
            size_t global_work_size_dp4a[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size_dp4a, local_work_size_dp4a, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        const int gemm_tile_n = 64;
        int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin != nullptr;

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q5_K, {
                { extra0_q5_k->q,  CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 16 },
                { extra0_q5_k->qh, CL_R,  CL_UNSIGNED_INT16, (size_t)M * K / 16 },
                { extra0_q5_k->d,  CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q5_k->dm, CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 },
                { extra0_q5_k->s,  CL_R,  CL_UNSIGNED_INT16, (size_t)M * K / 256 * 6 } }, src0, src1, dst)) {
            return;
        }

        if (!have_a8) {
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->q_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->dm));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q5_k->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        cl_mem b_buf     = nullptr;
        if (N_pad == N) {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            b_buf = b_sub_buf;
        } else {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero), 0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded, offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
            b_buf = b_padded;
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N_pad;
        img_desc.buffer      = b_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_32b_trans_ila_a8_bin;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),  &extra0_q5_k->q_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),  &extra0_q5_k->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),  &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),  &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),  &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),  &b_img));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_mem),  &d_img));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uint), &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_uint), &ne01));
        CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int),     &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t m_tiles = (size_t)CEIL_DIV(M, 64);
        size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
    }
}

void ggml_cl_mul_mat_q5_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q5_K * extra0_q5_k = (ggml_tensor_extra_cl_q5_K *)src0->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];
    const int ne1  = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;
    cl_buffer_region region;

    int M = ne01;
    int N = ne1;
    int K = ne00;

    cl_uchar mask_d6  = 0x3F;
    cl_uchar mask_d4  = 0x0F;
    cl_uchar mask_hi2 = 0xC0;

    // Multi-column (N=3) verify GEMV for q5_K: route the spec/MTP verify batch
    // (ne1==3) onto the efficient GEMV path instead of the transposed-GEMM dead-
    // zone (gemm_noshuffle_q5_k, the #2 chunk of MTP decode on a Q4_0-mix model
    // after q4_0 mc3). Reuses the ne1==1 GEMV image setup (q + qh + activations).
    // Default on for X2E, GGML_OPENCL_Q5_K_MC3=0/1 forces it. Per-layer only (ne01 < 32768).
    static const char * q5k_mc3_env = getenv("GGML_OPENCL_Q5_K_MC3");
    const bool q5k_mc3 = q5k_mc3_env ? atoi(q5k_mc3_env) != 0 : backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E;
    const bool use_q5k_mc3 = q5k_mc3 && (ne1 >= 2 && ne1 <= 4) && (ne01 < 32768);

    const bool use_bin = use_q5_k_bin_kernels(backend_ctx, src0);

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32_coopmat,
            { extra0_q5_k->q, extra0_q5_k->qh, extra0_q5_k->s, extra0_q5_k->d, extra0_q5_k->dm }, src1, dst, K, M, N)) {
        return;
    }

    if (use_bin) {
        if (use_q5k_mc3) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q5_K_MC3 is bypassed by Q5_K binary kernels\n");
                warned = true;
            }
        }
        ggml_cl_mul_mat_q5_K_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }

    if (ne1 == 1 || use_q5k_mc3) {
        cl_mem q_img  = nullptr;
        cl_mem qh_img = nullptr;
        cl_mem b_sub_buf = nullptr;
        cl_mem b_img = nullptr;

        // image for q (CL_R, CL_UNSIGNED_INT32): width = M*K/2/4
        img_fmt = {CL_R, CL_UNSIGNED_INT32};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 2 / 4;
        img_desc.buffer      = extra0_q5_k->q;
        CL_CHECK((q_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // image for qh (CL_R, CL_HALF_FLOAT): width = M*K/16
        img_fmt = {CL_R, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = M * K / 16;
        img_desc.buffer      = extra0_q5_k->qh;
        CL_CHECK((qh_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // subbuffer for activations
        region.origin = offset1;
        region.size   = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations (CL_RGBA, CL_FLOAT): width = K*N/4
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = use_q5k_mc3 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32_mc3
                             : backend_ctx->mul_mat.kernel_gemv_noshuffle_q5_k_f32;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &q_img));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &qh_img));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_hi2));
        if (use_q5k_mc3) {
            CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_int), &ne1));  // n_cols
        }

        size_t local_work_size[3]  = {64, 4, 1};
        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01/2, 64)*64, 4, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(q_img));
        CL_CHECK(clReleaseMemObject(qh_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        cl_mem b_sub_buf      = nullptr;
        cl_mem b_sub_buf_trans = nullptr;
        cl_mem b_img          = nullptr;
        cl_mem b_img_trans    = nullptr;

        // subbuffer for activations
        region.origin = offset1;
        region.size   = K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for activations
        img_fmt = {CL_RGBA, CL_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = N % 8;
        int padding = 0;
        if (extra_elements > 0) {
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activations
        region.origin = 0;
        region.size   = K * (N + padding) * sizeof(float) / 2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activations
        img_fmt = {CL_RGBA, CL_HALF_FLOAT};
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = K * (N + padding) / 4;
        img_desc.buffer      = b_sub_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activations
        int height_B       = N / 4;
        if (height_B == 0) height_B = 1;
        int width_B        = K / 4;
        int padded_height_B = (N + padding) / 4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        size_t local_work_size_t[2]  = {1, 16};
        size_t global_work_size_t[2] = {(size_t)width_B, (size_t)padded_height_B};
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_work_size_t, local_work_size_t, dst);

        // dp4a (int8) dense q5_K prefill GEMM
        static const char * q5k_dense_dp4a_env = getenv("GGML_OPENCL_Q5K_DENSE_DP4A");
                     bool   q5k_dense_dp4a_on  = q5k_dense_dp4a_env
            ? (atoi(q5k_dense_dp4a_env) != 0)
            : ggml_cl_dense_dp4a_default_on(backend_ctx);
        // dot prod has to be available
        q5k_dense_dp4a_on = backend_ctx->has_integer_dot && q5k_dense_dp4a_on;

        if (q5k_dense_dp4a_on && ne1 > 8 && (ne00 % 32 == 0) && (ne01 % 64 == 0)) {
            const int Mm = ne01, Nn = ne1, Kk = ne00;
            const size_t n_blocks = (size_t)Nn * (Kk / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)Nn * Kk * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            static const char * q5_k_act_vload4_env = getenv("GGML_OPENCL_Q5_K_DP4A_ACT_VLOAD4");
            const bool q5_k_act_vload4_on = q5_k_act_vload4_env == nullptr || atoi(q5_k_act_vload4_env) != 0;
            cl_kernel dk = q5_k_act_vload4_on
                         ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a_act_vload4
                         : backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->q));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->qh));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->s));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q5_k->dm));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &Mm));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &Nn));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &Kk));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d6));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_d4));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_uchar), &mask_hi2));
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(Mm / 64), (size_t)CEIL_DIV(Nn, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
            CL_CHECK(clReleaseMemObject(b_img));
            CL_CHECK(clReleaseMemObject(b_img_trans));
            return;
        }

        // gemm
        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q5_k_f32;
        int padded_N = N + padding;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q5_k->q));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q5_k->qh));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q5_k->s));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q5_k->d));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &extra0_q5_k->dm));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_int),   &ne01));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_int),   &padded_N));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_int),   &ne1));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_d6));
        CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_uchar), &mask_d4));
        CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_uchar), &mask_hi2));

        size_t global_work_size[3] = {(size_t)CEIL_DIV(ne1, 8), (size_t)CEIL_DIV(ne01, 4), 1};
        size_t local_work_size[3]  = {1, 128, 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}

static void ggml_cl_mul_mat_q6_K_f32_adreno_ila(ggml_backend_t backend, const ggml_tensor * src0,
                                                const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_buffer_region region;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;

    const int M = ne01;
    const int N = ne1;
    const int K = ne00;

    if (backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_bin_c8 != nullptr &&
        N >= 2 && N <= 8 && M > 0 && K > 0 && M % 4 == 0 && K % 256 == 0 &&
        src0->ne[0] == K && src0->ne[1] == M && dst->ne[1] == N &&
        K <= INT_MAX / 8 && (int64_t) M * K / 8 <= INT_MAX &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src0->view_src == nullptr &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && dst->ne[2] == 1 && dst->ne[3] == 1 &&
        ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
    ) {
        const int kb = K / 32;
        const size_t qa_bytes = (size_t)8 * K;
        const size_t ds_bytes = (size_t)24 * kb * sizeof(cl_half);

        backend_ctx->prealloc_moe_qa.allocate(context, qa_bytes);
        backend_ctx->prealloc_moe_da.allocate(context, ds_bytes);

        if (ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_qa, qa_bytes,
                                 backend_ctx->coopk_c8_qa_image, backend_ctx->coopk_c8_qa_buffer, backend_ctx->coopk_c8_qa_image_bytes) &&
            ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_da, ds_bytes,
                                 backend_ctx->coopk_c8_ds_image, backend_ctx->coopk_c8_ds_buffer, backend_ctx->coopk_c8_ds_image_bytes)
        ) {
            const int n_blocks = N * kb;

            cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h;
            CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &extra1->data_device));
            CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_ulong), &offset1));
            CL_CHECK(clSetKernelArg(quant, 4, sizeof(int), &n_blocks));
            CL_CHECK(clSetKernelArg(quant, 5, sizeof(int), &kb));

            size_t quant_local[] = {64};
            size_t quant_global[] = {(size_t)8 * kb};
            backend_ctx->enqueue_ndrange_kernel(quant, 1, quant_global, quant_local, dst);

            int ksplit = ggml_cl_coopk_ksplit(backend_ctx, CEIL_DIV(M / 4, 64), kb);
            if (backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 == nullptr) {
                ksplit = 1;
            }

            cl_mem out = extrad->data_device;
            cl_ulong out_offset = offsetd;

            if (ksplit > 1) {
                backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * M * N * sizeof(float));
                out = backend_ctx->prealloc_splitk_partial.buffer;
                out_offset = 0;
            }

            const cl_uchar mask_c0 = 0xC0;

            const size_t nsg = backend_ctx->mul_mat.nsg_coopk_dp4a_q6_k_bin_c8;
            cl_kernel gemm = backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_bin_c8;

            CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem), &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem), &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem), &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem), &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem), &backend_ctx->coopk_c8_qa_image));
            CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem), &backend_ctx->coopk_c8_ds_image));
            CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem), &out));
            CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_ulong), &out_offset));
            CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int), &M));
            CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int), &K));
            CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int), &N));
            CL_CHECK(clSetKernelArg(gemm, 11, sizeof(cl_uchar), &mask_c0));
            CL_CHECK(clSetKernelArg(gemm, 12, sizeof(int), &ksplit));

            size_t local[] = {64, nsg, 1};
            size_t global[] = {(size_t)CEIL_DIV(M / 4, 64) * 64, nsg * ksplit, 1};
            backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);

            if (ksplit > 1) {
                const int rows = M * N;
                cl_kernel reduce = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
                CL_CHECK(clSetKernelArg(reduce, 0, sizeof(cl_mem), &out));
                CL_CHECK(clSetKernelArg(reduce, 1, sizeof(cl_mem), &extrad->data_device));
                CL_CHECK(clSetKernelArg(reduce, 2, sizeof(cl_ulong), &offsetd));
                CL_CHECK(clSetKernelArg(reduce, 3, sizeof(int), &rows));
                CL_CHECK(clSetKernelArg(reduce, 4, sizeof(int), &ksplit));
                size_t reduce_local[] = {64};
                size_t reduce_global[] = {(size_t)CEIL_DIV(rows, 64) * 64};
                backend_ctx->enqueue_ndrange_kernel(reduce, 1, reduce_global, reduce_local, dst);
            }
            return;
        }
    }

    if (ne1 == 1) {
        cl_mem b_sub_buf  = nullptr;
        cl_mem b_img      = nullptr;

        region.origin = offset1;
        region.size   = (size_t)K * N * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt = { CL_RGBA, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N / 4;
        img_desc.buffer      = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_k_f32_32b_trans;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),   &extra0_q6_K->ql_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),   &extra0_q6_K->qh_img));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));

        size_t local_work_size[3]  = { 64, 8, 1 };
        size_t global_work_size[3] = { (size_t)ne01, 8, 1 };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
    } else {
        const int gemm_tile_n = 64;
        int N_pad = CEIL_DIV(N, gemm_tile_n) * gemm_tile_n;

        const bool have_a8 = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin != nullptr;

        static const char * q6_k_bin_dp4a_env = getenv("GGML_OPENCL_Q6_K_BIN_DP4A");
                     bool   q6_k_bin_dp4a_on  = q6_k_bin_dp4a_env
                                                  ? (atoi(q6_k_bin_dp4a_env) != 0)
                                                  : true;
        // dot prod has to be available
        q6_k_bin_dp4a_on = backend_ctx->has_integer_dot && q6_k_bin_dp4a_on;

        if (q6_k_bin_dp4a_on && backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin) {
            const int    dp4a_N_pad = CEIL_DIV(N, 32) * 32;
            const size_t n_blocks   = (size_t)dp4a_N_pad * (K / 32);

            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)dp4a_N_pad * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_mem b_sub = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            cl_int    tb = (cl_int)((size_t)N * (K / 32));
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)CEIL_DIV(tb, 64) * 64 };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            cl_mem d_sub = nullptr;
            cl_mem d_img = nullptr;
            region.origin = offsetd;
            region.size   = (size_t)M * N * sizeof(float);
            CL_CHECK((d_sub = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)M * N;
            img_desc.buffer      = d_sub;
            CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_ila_a8_bin;

            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->ql_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem), &d_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &K));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &M));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),    &N));

            size_t local_work_size[3]  = { 64, 1, 1 };
            size_t global_work_size[3] = { 64, (size_t)(M / 64), (size_t)(dp4a_N_pad / 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub));
            CL_CHECK(clReleaseMemObject(d_img));
            CL_CHECK(clReleaseMemObject(d_sub));
            return;
        }

        if (ggml_cl_mul_mat_a7_dp4a(backend_ctx, backend_ctx->mul_mat.a7_dp4a_q6_K, {
                { extra0_q6_K->ql, CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 16 },
                { extra0_q6_K->qh, CL_RG, CL_UNSIGNED_INT32, (size_t)M * K / 32 },
                { extra0_q6_K->s,  CL_R,  CL_UNSIGNED_INT32, (size_t)M * K / 64 },
                { extra0_q6_K->d,  CL_RG, CL_HALF_FLOAT,     (size_t)M * K / 512 } }, src0, src1, dst)) {
            return;
        }

        if (!have_a8) {
            cl_mem b_src_sub = nullptr;
            cl_mem b_pad_sub = nullptr;
            cl_mem b_buf     = nullptr;
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_src_sub = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            if (N_pad == N) {
                b_buf = b_src_sub;
            } else {
                size_t padded_bytes = (size_t)K * N_pad * sizeof(float);
                backend_ctx->prealloc_act_trans.allocate(context, padded_bytes);
                region.origin = 0;
                region.size   = padded_bytes;
                CL_CHECK((b_pad_sub = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
                const float b_pad_zero = 0.0f;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_pad_sub, &b_pad_zero, sizeof(float),
                                             0, padded_bytes, 0, NULL, NULL));
                CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, b_src_sub, b_pad_sub, 0, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
                b_buf = b_pad_sub;
            }

            img_fmt = { CL_R, CL_FLOAT };
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = (size_t)K * N_pad;
            img_desc.buffer      = b_buf;
            cl_mem b_img_a7;
            CL_CHECK((b_img_a7 = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int c_offset_for_kernel = (int)offsetd;

            int line_stride_B = K * (int)sizeof(float);
            int line_stride_C = M * (int)sizeof(float);

            kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a7_bin;
            cl_uint k_arg = 0;
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->ql_img));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &b_img_a7));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &offset1));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_mem),  &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &c_offset_for_kernel));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne00));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(cl_uint), &ne01));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_B));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &line_stride_C));
            CL_CHECK(clSetKernelArg(kernel, k_arg++, sizeof(int),     &N));

            size_t local_work_size[3]  = { 64, 2, 4 };
            size_t m_tiles = (size_t)CEIL_DIV(M, 64);
            size_t global_y = ((m_tiles + 1) / 2) * 2;
            size_t global_work_size[3] = { 64, global_y, (size_t)CEIL_DIV(N_pad, 32) };
            backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_a7));
            if (b_src_sub) {
                CL_CHECK(clReleaseMemObject(b_src_sub));
            }
            if (b_pad_sub) {
                CL_CHECK(clReleaseMemObject(b_pad_sub));
            }
            return;
        }

        cl_mem b_sub_buf = nullptr;
        cl_mem b_padded  = nullptr;
        cl_mem b_buf     = nullptr;
        if (N_pad == N) {
            region.origin = offset1;
            region.size   = (size_t)K * N * sizeof(float);
            CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
            b_buf = b_sub_buf;
        } else {
            CL_CHECK((b_padded = clCreateBuffer(context, CL_MEM_READ_WRITE, (size_t)K * N_pad * sizeof(float), NULL, &err), err));
            const float zero = 0.0f;
            CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, b_padded, &zero, sizeof(zero), 0, (size_t)K * N_pad * sizeof(float), 0, NULL, NULL));
            CL_CHECK(clEnqueueCopyBuffer(backend_ctx->queue, extra1->data_device, b_padded, offset1, 0, (size_t)K * N * sizeof(float), 0, NULL, NULL));
            b_buf = b_padded;
        }

        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)K * N_pad;
        img_desc.buffer      = b_buf;
        cl_mem b_img;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        region.origin = offsetd;
        region.size   = (size_t)M * N * sizeof(float);
        cl_mem d_sub_buf;
        CL_CHECK((d_sub_buf = clCreateSubBuffer(extrad->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
        img_fmt = { CL_R, CL_FLOAT };
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = (size_t)M * N;
        img_desc.buffer      = d_sub_buf;
        cl_mem d_img;
        CL_CHECK((d_img = clCreateImage(context, CL_MEM_WRITE_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_32b_trans_ila_a8_bin;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem),  &extra0_q6_K->ql_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem),  &extra0_q6_K->qh));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),  &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),  &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),  &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),  &d_img));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_uint), &ne00));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_uint), &ne01));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int),     &N));

        size_t local_work_size[3]  = { 64, 2, 2 };
        size_t m_tiles = (size_t)CEIL_DIV(M, 64);
        size_t global_work_size[3] = { 64, m_tiles, (size_t)CEIL_DIV(N_pad, gemm_tile_n) };
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_img));
        if (b_sub_buf) {
            CL_CHECK(clReleaseMemObject(b_sub_buf));
        }
        if (b_padded) {
            CL_CHECK(clReleaseMemObject(b_padded));
        }
        CL_CHECK(clReleaseMemObject(d_img));
        CL_CHECK(clReleaseMemObject(d_sub_buf));
    }
}

// int8 c8 GEMM for a tiled (use_q4k_tiled / use_q6k_tiled) vocab weight at verify widths:
// quantize the columns to q8_1, then the GEMM. ds_rows is the half8 rows per 32-K block.
static bool ggml_cl_mul_mat_coopk_tiled_c8(ggml_backend_opencl_context * backend_ctx, cl_kernel gemm, cl_kernel quant,
                                           size_t nsg, int ds_rows, const cl_mem (&w)[4], cl_uchar mask,
                                           int min_n_default, const ggml_tensor * src0, const ggml_tensor * src1,
                                           ggml_tensor * dst) {
    if (gemm == nullptr || quant == nullptr) {
        return false;
    }

    static const int min_n_env = [] {
        const char * env = getenv("GGML_OPENCL_TILED_C8_MIN_N");
        return env && *env ? atoi(env) : 0;
    }();
    static const int ksplit_env = [] {
        const char * env = getenv("GGML_OPENCL_TILED_C8_KSPLIT");
        return env && *env ? atoi(env) : 0;
    }();

    const int M = src0->ne[1];
    const int K = src0->ne[0];
    const int N = dst->ne[1];
    const int min_n = min_n_env > 0 ? min_n_env : min_n_default;

    if (N < min_n || N > 8 || M % 64 != 0 || K % 256 != 0 ||
        (int64_t) M * K / 8 > INT_MAX || src1->ne[0] != K || src1->ne[1] != N ||
        src0->ne[2] != 1 || src0->ne[3] != 1 || src0->view_src != nullptr ||
        src1->ne[2] != 1 || src1->ne[3] != 1 || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    cl_context context = backend_ctx->context;

    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int kb = K / 32;
    const size_t qa_bytes = (size_t)8 * K;
    const size_t ds_bytes = (size_t)8 * ds_rows * kb * sizeof(cl_half);

    backend_ctx->prealloc_moe_qa.allocate(context, qa_bytes);
    backend_ctx->prealloc_moe_da.allocate(context, ds_bytes);

    if (!ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_qa, qa_bytes,
                                backend_ctx->coopk_c8_qa_image, backend_ctx->coopk_c8_qa_buffer, backend_ctx->coopk_c8_qa_image_bytes) ||
        !ggml_cl_coopk_c8_image(backend_ctx, backend_ctx->prealloc_moe_da, ds_bytes,
                                backend_ctx->coopk_c8_ds_image, backend_ctx->coopk_c8_ds_buffer, backend_ctx->coopk_c8_ds_image_bytes)) {
        return false;
    }

    const int n_blocks = N * kb;

    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &extra1->data_device));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_ulong), &offset1));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(int), &n_blocks));
    CL_CHECK(clSetKernelArg(quant, 5, sizeof(int), &kb));

    size_t quant_local[] = {64};
    size_t quant_global[] = {(size_t)8 * kb};
    backend_ctx->enqueue_ndrange_kernel(quant, 1, quant_global, quant_local, dst);

    int ksplit = ggml_cl_coopk_ksplit(backend_ctx, CEIL_DIV(M / 64, 4), kb);
    if (ksplit_env > 0) {
        ksplit = ksplit_env;
    }
    ksplit = std::min(ksplit, std::max(1, (K / 256) / (int)nsg));
    if (backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32 == nullptr) {
        ksplit = 1;
    }

    cl_mem out = extrad->data_device;
    cl_ulong out_offset = offsetd;

    if (ksplit > 1) {
        backend_ctx->prealloc_splitk_partial.allocate(context, (size_t)ksplit * M * N * sizeof(float));
        out = backend_ctx->prealloc_splitk_partial.buffer;
        out_offset = 0;
    }

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem), &w[0]));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem), &w[1]));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem), &w[2]));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem), &w[3]));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem), &backend_ctx->coopk_c8_qa_image));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem), &backend_ctx->coopk_c8_ds_image));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem), &out));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_ulong), &out_offset));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int), &M));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int), &K));
    CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int), &N));
    CL_CHECK(clSetKernelArg(gemm, 11, sizeof(cl_uchar), &mask));
    CL_CHECK(clSetKernelArg(gemm, 12, sizeof(int), &ksplit));

    // four 64-row tiles per workgroup
    size_t local[] = {64, nsg, 1};
    size_t global[] = {(size_t)CEIL_DIV(M / 64, 4) * 64, nsg * ksplit, 1};
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);

    if (ksplit > 1) {
        const int rows = M * N;
        cl_kernel reduce = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
        CL_CHECK(clSetKernelArg(reduce, 0, sizeof(cl_mem), &out));
        CL_CHECK(clSetKernelArg(reduce, 1, sizeof(cl_mem), &extrad->data_device));
        CL_CHECK(clSetKernelArg(reduce, 2, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(reduce, 3, sizeof(int), &rows));
        CL_CHECK(clSetKernelArg(reduce, 4, sizeof(int), &ksplit));
        size_t reduce_local[] = {64};
        size_t reduce_global[] = {(size_t)CEIL_DIV(rows, 64) * 64};
        backend_ctx->enqueue_ndrange_kernel(reduce, 1, reduce_global, reduce_local, dst);
    }
    return true;
}

void ggml_cl_mul_mat_q6_K_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0);
    GGML_ASSERT(src0->extra);
    GGML_ASSERT(src1);
    GGML_ASSERT(src1->extra);
    GGML_ASSERT(dst);
    GGML_ASSERT(dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl_q6_K * extra0_q6_K = (ggml_tensor_extra_cl_q6_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int ne00 = src0->ne[0];
    const int ne01 = src0->ne[1];

    const int ne1 = dst->ne[1];

    GGML_ASSERT(ne00 % ggml_blck_size(src0->type) == 0);

    cl_context context = backend_ctx->context;
    cl_kernel kernel;

    cl_int           err;
    cl_buffer_region region;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;

    // Multi-column verify GEMV
    static const bool q6k_mc3 = (getenv("GGML_OPENCL_Q6_K_MC3") != nullptr);
    const bool use_q6k_mc3 = q6k_mc3 && (ne1 == 3) && (ne01 < 32768);
    // Multi-column tiled vocab GEMV for verify
    // streams the large lm_head weight once across the verify columns
    static const char * q6k_tiled_mc_env = getenv("GGML_OPENCL_Q6_K_TILED_MC");
    const bool q6k_tiled_mc = q6k_tiled_mc_env ? atoi(q6k_tiled_mc_env) != 0
                                               : (q6k_mc3 || backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
    const bool use_q6k_tiled_mc4 = q6k_tiled_mc && (ne1 >= 2 && ne1 <= 4) && (ne01 >= 32768) && use_q6k_tiled(backend_ctx, src0);
    // verify widths 5..8 (MTP/draft n_max up to 7): 8-column GEMV instead of the BN=16 tiled GEMM
    const bool use_q6k_tiled_mc8 = q6k_tiled_mc && (ne1 >= 5 && ne1 <= 8) && (ne01 >= 32768) && use_q6k_tiled(backend_ctx, src0);
    const bool use_q6k_tiled_mc = use_q6k_tiled_mc4 || use_q6k_tiled_mc8;

    const bool use_bin = use_q6_k_bin_kernels(backend_ctx, src0);

    if (use_bin && ggml_cl_mul_mat_coopmat(backend_ctx, backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_f32_coopmat,
            { extra0_q6_K->ql, extra0_q6_K->qh, extra0_q6_K->s, extra0_q6_K->d }, src1, dst, ne00, ne01, ne1)) {
        return;
    }

    if (use_bin) {
        if (use_q6k_mc3 || use_q6k_tiled_mc) {
            static bool warned = false;
            if (!warned) {
                GGML_LOG_WARN("ggml_opencl: GGML_OPENCL_Q6_K_MC3 is bypassed by Q6_K binary kernels\n");
                warned = true;
            }
        }
        // This bin layout is not supported by CoopK.
        ggml_cl_mul_mat_q6_K_f32_adreno_ila(backend, src0, src1, dst);
        return;
    }

    // verify widths 2..4 keep the multi-column GEMV, which is faster there
    if (ne1 >= 2 && use_q6k_tiled(backend_ctx, src0) &&
        ggml_cl_mul_mat_coopk_tiled_c8(backend_ctx, backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_tiled_c8,
            backend_ctx->mul_mat.kernel_quant_a_q8_1_k4h, backend_ctx->mul_mat.nsg_coopk_dp4a_q6_k_bin_c8, 3,
            { extra0_q6_K->ql, extra0_q6_K->qh, extra0_q6_K->s, extra0_q6_K->d }, 0xC0, 5, src0, src1, dst)) {
        return;
    }

    if (ne1 == 1 || use_q6k_mc3 || use_q6k_tiled_mc) {
        cl_mem ql_img = nullptr;
        cl_mem qh_img = nullptr;
        cl_mem b_sub_buffer = nullptr;
        cl_mem b_img = nullptr;

        // o4 = 4-output-per-WI variant for long-vocab lm_head/embed; gated to
        // ne01 >= 32768 so per-layer q6_K (ne01=hidden 2-8K) keeps the 2-output
        // kernel (o4 regresses there). o4_global reads the weights from __global
        // coalesced instead of image1d_buffer -- the texture cache caps the
        // read-once-per-token lm_head bandwidth, while __global reaches the higher
        // rate the rest of the model gets. Both default ON; opt out via
        // GGML_OPENCL_Q6K_GEMV_O4 / GGML_OPENCL_Q6K_GEMV_O4_GLOBAL = 0.
        static const bool gemv_o4_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_O4");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        static const bool o4_global_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_O4_GLOBAL");
            return !e || e[0] == '\0' || e[0] != '0';
        }();
        const bool use_tiled     = !use_q6k_mc3 && use_q6k_tiled(backend_ctx, src0);
        const bool use_o4        = !use_tiled && !use_q6k_mc3 && gemv_o4_env && (ne01 % 4 == 0) && (ne01 >= 32768);
        const bool use_o4_global = use_o4 && o4_global_env;

        // ql/qh image views are only needed when NOT reading weights from global.
        if (!use_o4_global && !use_tiled) {
            // image for ql
            img_fmt.image_channel_order = CL_R;
            img_fmt.image_channel_data_type = CL_FLOAT;
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = ne01 * ne00 / 8;
            img_desc.buffer = extra0_q6_K->ql;
            CL_CHECK((ql_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            // image for qh
            img_fmt.image_channel_order = CL_R;
            img_fmt.image_channel_data_type = CL_HALF_FLOAT;
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = ne01 * ne00 / 8;
            img_desc.buffer = extra0_q6_K->qh;
            CL_CHECK((qh_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
        }

        region.origin = offset1;
        region.size = ne00 * ne1 * sizeof(float);
        CL_CHECK((b_sub_buffer = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        img_fmt.image_channel_order = CL_RGBA;
        img_fmt.image_channel_data_type = CL_FLOAT;
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = ne00 * ne1 / 4;
        img_desc.buffer = b_sub_buffer;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // half-superblock K split (balanced when the superblock count is not a multiple of
        // 4, K = 2560 is 10): Qwen3-4B lm_head 4.28 -> 3.21 ms on the Adreno 850. Default
        // there only until measured elsewhere; GGML_OPENCL_Q6K_GEMV_TILED_H=0/1 forces it.
        static const int q6k_tiled_h_env = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_TILED_H");
            return (e && e[0] != '\0') ? (e[0] != '0' ? 1 : 0) : -1;
        }();
        const bool q6k_tiled_h = q6k_tiled_h_env >= 0 ? q6k_tiled_h_env == 1
            : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::A8X &&
               backend_ctx->mul_mat.kernel_gemm_noshuffle_q4_0_f32_coopmat != nullptr);
        kernel = use_q6k_mc3      ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_mc3
               : use_q6k_tiled_mc8 ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc8
               : use_q6k_tiled_mc ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_mc3
               : use_tiled        ? (q6k_tiled_h ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled_h
                                                 : backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_tiled)
               : use_o4_global ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4_global
               : use_o4        ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32_o4
                               : backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32;

        if (use_o4_global || use_tiled) {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra0_q6_K->qh));
        } else {
            CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &ql_img));
            CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &qh_img));
        }
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem),   &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem),   &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel, 7, sizeof(cl_int),   &ne00));
        CL_CHECK(clSetKernelArg(kernel, 8, sizeof(cl_int),   &ne01));
        if (use_q6k_tiled_mc) {
            CL_CHECK(clSetKernelArg(kernel, 9, sizeof(cl_int), &ne1));
        }

        const size_t gws_x = use_tiled
                                 ? (size_t) CEIL_DIV(ne01, 64) * 64
                                 : use_o4
                                 ? (size_t) CEIL_DIV(ne01/4, 64) * 64
                                 : (size_t) CEIL_DIV(ne01/2, 64) * 64;

        // Split K across workgroups so that the row-pair workgroups (20 at M = 2560)
        // spread evenly over the resident slots (ggml_cl_gemv_rounds); a reduce pass
        // adds the slices. X2E only, like the q4_K split-K: elsewhere the extra launch
        // costs more.
        static const bool q6k_splitk_env_set = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_SPLITK");
            return e && e[0] != '\0';
        }();
        static const bool q6k_splitk_env_on = []{
            const char * e = std::getenv("GGML_OPENCL_Q6K_GEMV_SPLITK");
            return !(e && e[0] == '0');
        }();
        const bool q6k_splitk_on = q6k_splitk_env_set ? q6k_splitk_env_on
                                                      : (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E);
        const bool q6k_plain = kernel == backend_ctx->mul_mat.kernel_gemv_noshuffle_q6_K_f32;
        const int  ksplit    = q6k_splitk_on && q6k_plain
            ? ggml_cl_gemv_ksplit(backend_ctx, (int) (gws_x / 64), 4, MAX(1, MIN(8, ne00 / 128)),
                                  "GGML_OPENCL_Q6K_GEMV_KSPLIT")
            : 1;
        cl_mem partial = nullptr;
        if (ksplit > 1) {
            backend_ctx->prealloc_splitk_partial.allocate(context, (size_t) ksplit * ne01 * sizeof(float));
            partial = backend_ctx->prealloc_splitk_partial.buffer;
            const cl_ulong offset0 = 0;
            CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kernel, 6, sizeof(cl_ulong), &offset0));
        }

        size_t local_work_size[3]  = {64, 4, 1};
        size_t global_work_size[3] = {gws_x, (size_t) (4 * ksplit), 1};

        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        if (ksplit > 1) {
            cl_kernel kr = backend_ctx->mul_mat.kernel_gemv_splitk_reduce_f32;
            CL_CHECK(clSetKernelArg(kr, 0, sizeof(cl_mem),   &partial));
            CL_CHECK(clSetKernelArg(kr, 1, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kr, 2, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kr, 3, sizeof(cl_int),   &ne01));
            CL_CHECK(clSetKernelArg(kr, 4, sizeof(cl_int),   &ksplit));
            size_t lr[3] = {64, 1, 1};
            size_t gr[3] = {(size_t) CEIL_DIV(ne01, 64) * 64, 1, 1};
            backend_ctx->enqueue_ndrange_kernel(kr, 3, gr, lr, dst);
        }

        if (ql_img) CL_CHECK(clReleaseMemObject(ql_img));
        if (qh_img) CL_CHECK(clReleaseMemObject(qh_img));
        CL_CHECK(clReleaseMemObject(b_sub_buffer));
        CL_CHECK(clReleaseMemObject(b_img));
    } else {
        // Tiled-layout batched GEMM. When the weight was converted to the 64-row
        // tiled canonical layout (use_q6k_tiled - the default for lm_head/embed),
        // the plain noshuffle GEMM below reads it as plain-transposed and produces
        // garbage. Use the batched GEMM that matches the decode tiled GEMV's
        // layout; it reads the f32 activation directly (column-major, no transpose).
        if (use_q6k_tiled(backend_ctx, src0)) {
            cl_mem b_sub_buf_t = nullptr;
            cl_mem b_img_t     = nullptr;

            region.origin = offset1;
            region.size = ne00 * ne1 * sizeof(float);
            CL_CHECK((b_sub_buf_t = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

            img_fmt.image_channel_order = CL_RGBA;
            img_fmt.image_channel_data_type = CL_FLOAT;
            memset(&img_desc, 0, sizeof(img_desc));
            img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
            img_desc.image_width = ne00 * ne1 / 4;
            img_desc.buffer = b_sub_buf_t;
            CL_CHECK((b_img_t = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

            const int ntiles = backend_ctx->mul_mat.q6k_tiled_gemm_ntiles;
            cl_kernel kt = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled;
            if (ntiles == 2) {
                kt = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt2;
            } else if (ntiles == 1) {
                kt = backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_tiled_nt1;
            }
            if (kt == nullptr || ntiles < 1) {
                GGML_LOG_ERROR("ggml_opencl: q6_K tiled GEMM has no launch for ne01=%d ne1=%d ntiles=%d\n", ne01, ne1, ntiles);
                CL_CHECK(clReleaseMemObject(b_img_t));
                CL_CHECK(clReleaseMemObject(b_sub_buf_t));
                GGML_ASSERT(0);
            }
            CL_CHECK(clSetKernelArg(kt, 0, sizeof(cl_mem),   &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(kt, 1, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kt, 2, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kt, 3, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kt, 4, sizeof(cl_mem),   &b_img_t));
            CL_CHECK(clSetKernelArg(kt, 5, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(kt, 6, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(kt, 7, sizeof(int),      &ne00));
            CL_CHECK(clSetKernelArg(kt, 8, sizeof(int),      &ne01));
            CL_CHECK(clSetKernelArg(kt, 9, sizeof(int),      &ne1));

            // Local size is the compiled NTILES. BN is 16 in the kernel.
            const int BN_T  = 16;
            const int WROWS = ntiles * 64;
            size_t local_work_size[3]  = {64, (size_t) ntiles, 1};
            size_t global_work_size[3] = {(size_t)CEIL_DIV(ne01, WROWS) * 64, (size_t) ntiles, (size_t)CEIL_DIV(ne1, BN_T)};
            backend_ctx->enqueue_ndrange_kernel(kt, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_img_t));
            CL_CHECK(clReleaseMemObject(b_sub_buf_t));
            return;
        }

        cl_mem b_sub_buf;
        cl_mem b_buf_trans;
        cl_mem b_img;
        cl_mem b_img_trans;

        // subbuffer for activation
        region.origin = offset1;
        region.size = ne00 * ne1 * sizeof(float);
        CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // CoopK uses the same untiled weight layout as gemm_noshuffle_q6_K_f32, with K-major Q8_1 activations (K contiguous).
        // Keep output and embedding weights on the existing path for logit stability.
        if (ggml_cl_coopk_dp4a_narrow_on(backend_ctx, dst, backend_ctx->mul_mat.rows_coopk_dp4a_q6_k)
            && backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_c4 != nullptr
            && strncmp(src0->name, "output", 6) != 0
            && strncmp(src0->name, "token_embd", 10) != 0
            && ((ne1 <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_c2
                           : backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_c4) != nullptr) {
            const int    N   = (int)ne1, K = (int)ne00;
            const int    cols            = (N <= 2) ? 2 : 4;
            const size_t n_blocks_padded = (size_t)cols * (K / 32);
            const size_t size_qa         = (size_t)cols * K * sizeof(cl_char);
            const size_t size_qa_prev    = backend_ctx->prealloc_moe_qa.size;
            const size_t size_da_prev    = backend_ctx->prealloc_moe_da.size;
            backend_ctx->prealloc_moe_qa.allocate(context, size_qa);
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks_padded * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks_padded * sizeof(cl_half));
            if (backend_ctx->prealloc_moe_qa.size != size_qa_prev) {
                const cl_char z8 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_qa.buffer,
                                             &z8, sizeof(z8), 0, backend_ctx->prealloc_moe_qa.size, 0, NULL, NULL));
            }
            if (backend_ctx->prealloc_moe_da.size != size_da_prev) {
                const cl_half z16 = 0;
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_da.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_da.size, 0, NULL, NULL));
                CL_CHECK(clEnqueueFillBuffer(backend_ctx->queue, backend_ctx->prealloc_moe_sa.buffer,
                                             &z16, sizeof(z16), 0, backend_ctx->prealloc_moe_sa.size, 0, NULL, NULL));
            }

            cl_int n_blocks = (cl_int)((size_t)N * (K / 32));
            cl_kernel kernel_quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(kernel_quant, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(kernel_quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(kernel_quant, 4, sizeof(cl_int), &n_blocks));
            size_t local_work_size_quant[1]  = { 64 };
            size_t global_work_size_quant[1] = { (size_t)((((size_t)n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(kernel_quant, 1, global_work_size_quant, local_work_size_quant, dst);

            cl_kernel kernel_coopk = (N <= 2) ? backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_c2
                                              : backend_ctx->mul_mat.kernel_gemm_coopk_q6_k_q8_1_dp4a_c4;
            const cl_ushort mask_f000 = 0xF000;
            const cl_uchar  mask_c0 = 0xC0;
            const cl_int    n_padded = cols;
            const cl_int    m = (cl_int)ne01, k = (cl_int)ne00, n = (cl_int)ne1;
            CL_CHECK(clSetKernelArg(kernel_coopk,  0, sizeof(cl_mem),    &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(kernel_coopk,  1, sizeof(cl_mem),    &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(kernel_coopk,  2, sizeof(cl_mem),    &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(kernel_coopk,  3, sizeof(cl_mem),    &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(kernel_coopk,  4, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(kernel_coopk,  5, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(kernel_coopk,  6, sizeof(cl_mem),    &extrad->data_device));
            CL_CHECK(clSetKernelArg(kernel_coopk,  7, sizeof(cl_ulong),  &offsetd));
            CL_CHECK(clSetKernelArg(kernel_coopk,  8, sizeof(cl_int),    &m));
            CL_CHECK(clSetKernelArg(kernel_coopk,  9, sizeof(cl_int),    &n_padded));
            CL_CHECK(clSetKernelArg(kernel_coopk, 10, sizeof(cl_int),    &k));
            CL_CHECK(clSetKernelArg(kernel_coopk, 11, sizeof(cl_int),    &n));
            CL_CHECK(clSetKernelArg(kernel_coopk, 12, sizeof(cl_ushort), &mask_f000));
            CL_CHECK(clSetKernelArg(kernel_coopk, 13, sizeof(cl_uchar),  &mask_c0));

            const size_t nsg = (size_t)backend_ctx->mul_mat.nsg_coopk_dp4a_q6_k;
            size_t local_work_size[3]  = { 64, nsg, 1 };
            size_t global_work_size[3] = { (size_t)(ne01 / backend_ctx->mul_mat.rows_coopk_dp4a_q6_k), nsg, 1 };
            backend_ctx->enqueue_ndrange_kernel(kernel_coopk, 3, global_work_size, local_work_size, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // dp4a (int8) dense q6_K prefill GEMM
        static const char * q6k_dense_dp4a_env = getenv("GGML_OPENCL_Q6K_DENSE_DP4A");
                     bool   q6k_dense_dp4a_on  = (q6k_dense_dp4a_env != nullptr)
                                                   ? (atoi(q6k_dense_dp4a_env) != 0)
                                                   : ggml_cl_dense_dp4a_default_on(backend_ctx);
        // dot prod has to be available
        q6k_dense_dp4a_on = backend_ctx->has_integer_dot && q6k_dense_dp4a_on;

        const bool is_output_w_dp4a = strncmp(src0->name, "output", 6) == 0 ||
                                      strncmp(src0->name, "token_embd", 10) == 0;

        // The noshuffle GEMM is launched at local {2, 128, 1} (256 threads).
        // Skip it when that exceeds the kernel work-group limit.
        const size_t q6k_gemm_max_wg = backend_ctx->mul_mat.q6k_noshuffle_gemm_max_wg;
        const bool dp4a_aligned = (ne00 % 32 == 0) && (ne01 % 64 == 0);
        const bool dp4a_possible = dp4a_aligned && backend_ctx->has_integer_dot;
        // Below 128 the kernel cannot form its required full subgroup.
        const bool skip_full_sg_gemm = dp4a_possible && q6k_gemm_max_wg < 256 &&
            (q6k_dense_dp4a_on || q6k_gemm_max_wg < 128);
        if (skip_full_sg_gemm && (is_output_w_dp4a || ne1 <= 8 || !q6k_dense_dp4a_on)) {
            static bool logged = false;
            if (!logged) {
                logged = true;
                GGML_LOG_WARN("ggml_opencl: q6_K noshuffle GEMM local {2,128,1} exceeds kernel max work-group %zu; falling back to dp4a\n",
                              q6k_gemm_max_wg);
            }
        }
        if (dp4a_aligned &&
            ((q6k_dense_dp4a_on && (!is_output_w_dp4a && ne1 > 8)) || skip_full_sg_gemm)) {
            const int M = ne01, N = ne1, K = ne00;
            const size_t n_blocks = (size_t)N * (K / 32);
            backend_ctx->prealloc_moe_qa.allocate(context, (size_t)N * K * sizeof(cl_char));
            backend_ctx->prealloc_moe_da.allocate(context, n_blocks * sizeof(cl_half));
            backend_ctx->prealloc_moe_sa.allocate(context, n_blocks * sizeof(cl_half));

            cl_int tb = (cl_int)n_blocks;
            cl_kernel qk = backend_ctx->mul_mat.kernel_quant_a_q8_1;
            CL_CHECK(clSetKernelArg(qk, 0, sizeof(cl_mem), &b_sub_buf));
            CL_CHECK(clSetKernelArg(qk, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(qk, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(qk, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
            CL_CHECK(clSetKernelArg(qk, 4, sizeof(cl_int), &tb));
            size_t q_local[1]  = { 64 };
            size_t q_global[1] = { (size_t)(((n_blocks + 63) / 64) * 64) };
            backend_ctx->enqueue_ndrange_kernel(qk, 1, q_global, q_local, dst);

            static const char * q6_k_act_vload4_env = getenv("GGML_OPENCL_Q6_K_DP4A_ACT_VLOAD4");
            const bool q6_k_act_vload4_on = q6_k_act_vload4_env == nullptr || atoi(q6_k_act_vload4_env) != 0;
            cl_kernel dk = q6_k_act_vload4_on
                         ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a_act_vload4
                         : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_k_q8_1_dp4a;
            int ai = 0;
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q6_K->ql));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q6_K->qh));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q6_K->s));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extra0_q6_K->d));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_mem),   &extrad->data_device));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_ulong), &offsetd));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &M));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &N));
            CL_CHECK(clSetKernelArg(dk, ai++, sizeof(cl_int),   &K));
            size_t d_local[3]  = { 64, 1, 1 };
            size_t d_global[3] = { 64, (size_t)(M / 64), (size_t)CEIL_DIV(N, 32) };
            backend_ctx->enqueue_ndrange_kernel(dk, 3, d_global, d_local, dst);

            CL_CHECK(clReleaseMemObject(b_sub_buf));
            return;
        }

        // image for activation
        img_fmt.image_channel_order = CL_RGBA;
        img_fmt.image_channel_data_type = CL_FLOAT;
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = ne00 * ne1 / 4;
        img_desc.buffer = b_sub_buf;
        CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

        // pad N to multiple of 8
        int extra_elements = ne1 % 8;
        int padding = 0;
        if (extra_elements > 0){
            padding = 8 - extra_elements;
        }

        // subbuffer for transposed activation
        region.origin = 0;
        region.size = ne00 * (ne1 + padding) * sizeof(float)/2;
        backend_ctx->prealloc_act_trans.allocate(context, region.size);
        CL_CHECK((b_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));

        // image for transposed activation
        img_fmt.image_channel_order = CL_RGBA;
        img_fmt.image_channel_data_type = CL_HALF_FLOAT;
        memset(&img_desc, 0, sizeof(img_desc));
        img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
        img_desc.image_width = ne00 * (ne1 + padding) / 4;
        img_desc.buffer = b_buf_trans;
        CL_CHECK((b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, NULL, &err), err));

        // transpose activation
        int height_B = ne1/4;
        if (height_B == 0) {
            height_B = 1;
        }
        int width_B = ne00/4;
        int padded_height_B = (ne1 + padding) / 4;

        kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
        CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
        CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int),    &height_B));
        CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int),    &width_B));
        CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int),    &padded_height_B));

        // The transpose kernel uses only global ids. local {1, 16} is illegal
        // when the padded height is not a multiple of 16.
        int local_y = 16;
        if (padded_height_B > 0) {
            while (local_y > 1 && (padded_height_B % local_y) != 0) {
                local_y >>= 1;
            }
        }
        size_t local_size_t[2] = { 1, (size_t)local_y };
        size_t global_size_t[2] = { (size_t)width_B, (size_t)padded_height_B };
        backend_ctx->enqueue_ndrange_kernel(kernel, 2, global_size_t, local_size_t, dst);

        // gemm
        // Cooperative-K small-batch (n_q in [2..8]) path: intra-WG K-split,
        // mirrors the q4_K _cok path (batched serving). OPT-IN
        // (GGML_OPENCL_Q6K_GEMM_COK=1), DEFAULT OFF: q6_K is the tied lm_head/
        // output projection, so the K-reassociation perturbs final logits and
        // greedy is NOT byte-identical (op-tests pass, output coherent, but not
        // bit-exact). It is also NEUTRAL on end-to-end MTP (q4_K cok already
        // captured that; the MTP bottleneck moved off the GEMMs). Keep opt-in
        // for batched serving until PPL-validated on a non-GDN q6_K model.
        static const char * q6k_cok_env = getenv("GGML_OPENCL_Q6K_GEMM_COK");
        static const bool q6k_gemm_cok  = (q6k_cok_env != nullptr) && (atoi(q6k_cok_env) != 0);
        const bool use_q6k_cok = q6k_gemm_cok && (ne1 <= 8);
        kernel = use_q6k_cok ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32_cok
                             : backend_ctx->mul_mat.kernel_gemm_noshuffle_q6_K_f32;
        int padded_N = ne1 + padding;

        cl_ushort mask_f000 = 0xF000;
        cl_uchar  mask_c0   = 0xC0;

        CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0_q6_K->ql));
        CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0_q6_K->qh));
        CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0_q6_K->s));
        CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0_q6_K->d));
        CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &b_img_trans));
        CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &ne01));
        CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &padded_N));
        CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &ne00));
        CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &ne1));
        CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_ushort),&mask_f000));
        CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_uchar), &mask_c0));

        size_t global_work_size[3];
        size_t local_work_size[3];
        if (use_q6k_cok) {
            global_work_size[0] = (size_t)ne01;   // rows (1 per lane)
            global_work_size[1] = 8;              // COK_NSG
            global_work_size[2] = 1;
            local_work_size[0] = 64;              // COK_SG
            local_work_size[1] = 8;               // COK_NSG
            local_work_size[2] = 1;
        } else {
            // Full-subgroup kernel (128 on Adreno). Keep {2, 128} when 256 is legal,
            // including a partial last work-group. Only shrink when the kernel limit
            // is below 256.
            const size_t g0 = (size_t)CEIL_DIV(ne1, 8);
            const size_t g1 = (size_t)CEIL_DIV(ne01, 4);
            size_t l0 = 2;
            size_t l1 = 128;
            const size_t max_wg = backend_ctx->mul_mat.q6k_noshuffle_gemm_max_wg;
            if (max_wg < 256 && max_wg >= 128) {
                l0 = 1;
                l1 = 128;
            } else if (max_wg < 128) {
                GGML_ABORT("ggml_opencl: q6_K noshuffle GEMM kernel max work-group %zu is below the required subgroup size 128",
                           max_wg);
            }
            global_work_size[0] = g0;
            global_work_size[1] = g1;
            global_work_size[2] = 1;
            local_work_size[0] = l0;
            local_work_size[1] = l1;
            local_work_size[2] = 1;
        }
        backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

        CL_CHECK(clReleaseMemObject(b_sub_buf));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_buf_trans));
        CL_CHECK(clReleaseMemObject(b_img_trans));
    }
}

static bool ggml_cl_mul_mat_q2_K_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_q2_K * extra0 = (ggml_tensor_extra_cl_q2_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 16 ? 8 : 32;
    cl_kernel gemm = n <= 16 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a_narrow
                             : backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_Q2_K_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm, 0, sizeof(cl_mem), &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm, 1, sizeof(cl_mem), &extra0->sc));
    CL_CHECK(clSetKernelArg(gemm, 2, sizeof(cl_mem), &extra0->dm));
    CL_CHECK(clSetKernelArg(gemm, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm, 4, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm, 5, sizeof(cl_mem), &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm, 6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(gemm, 7, sizeof(int), &m));
    CL_CHECK(clSetKernelArg(gemm, 8, sizeof(int), &n));
    CL_CHECK(clSetKernelArg(gemm, 9, sizeof(int), &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

static bool ggml_cl_mul_mat_q3_K_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_q3_K * extra0 = (ggml_tensor_extra_cl_q3_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 16 ? 8 : 32;
    cl_kernel gemm = n <= 16 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a_narrow
                             : backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_Q3_K_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),   &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),   &extra0->hm));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),   &extra0->sc));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),   &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),   &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),      &m));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),      &n));
    CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int),      &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

static bool ggml_cl_mul_mat_iq3_s_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq3_s * extra0 = (ggml_tensor_extra_cl_iq3_s *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ3_S_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->sg));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm, 11, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

static bool ggml_cl_mul_mat_iq3_xxs_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq3_xxs * extra0 = (ggml_tensor_extra_cl_iq3_xxs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ3_XXS_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->sas));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

static bool ggml_cl_mul_mat_iq1_m_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq1_m * extra0 = (ggml_tensor_extra_cl_iq1_m *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ1_M_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

static bool ggml_cl_mul_mat_iq1_s_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq1_s * extra0 = (ggml_tensor_extra_cl_iq1_s *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ1_S_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}


void ggml_cl_mul_mat_iq3_s_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq3_s * extra0 = (ggml_tensor_extra_cl_iq3_s *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq3_s_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &backend_ctx->iq3_s_grid_image));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->sg));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->qh));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra0->sc));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 12, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 13, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq3_s_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq3_s_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_s_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->sg));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

void ggml_cl_mul_mat_iq3_xxs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq3_xxs * extra0 = (ggml_tensor_extra_cl_iq3_xxs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq3_xxs_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &backend_ctx->iq3_xxs_grid_image));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->sas));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq3_xxs_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq3_xxs_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq3_xxs_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->sas));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

static bool ggml_cl_mul_mat_iq4_xs_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq4_xs * extra0 = (ggml_tensor_extra_cl_iq4_xs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ4_XS_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->sl));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->sh));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

void ggml_cl_mul_mat_iq4_xs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq4_xs * extra0 = (ggml_tensor_extra_cl_iq4_xs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq4_xs_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->sl));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->sh));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq4_xs_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq4_xs_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq4_xs_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->sl));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->sh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

void ggml_cl_mul_mat_iq1_m_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq1_m * extra0 = (ggml_tensor_extra_cl_iq1_m *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq1_m_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &backend_ctx->iq1_s_grid_image));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->qh));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->sc));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq1_m_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq1_m_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_m_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

void ggml_cl_mul_mat_iq1_s_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq1_s * extra0 = (ggml_tensor_extra_cl_iq1_s *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq1_s_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &backend_ctx->iq1_s_grid_image));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->qh));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq1_s_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq1_s_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq1_s_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

static bool ggml_cl_mul_mat_iq2_s_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq2_s * extra0 = (ggml_tensor_extra_cl_iq2_s *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_q8_1_dp4a_narrow
                             : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ2_S_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->sg));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm, 10, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm, 11, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

static bool ggml_cl_mul_mat_iq2_xs_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq2_xs * extra0 = (ggml_tensor_extra_cl_iq2_xs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ2_XS_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}

static bool ggml_cl_mul_mat_iq2_xxs_dp4a(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq2_xxs * extra0 = (ggml_tensor_extra_cl_iq2_xxs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    const int tile_n = n <= 8 ? 8 : 32;
    cl_kernel gemm = n <= 8 ? backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a_narrow
                            : backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_q8_1_dp4a;
    const char * env = getenv("GGML_OPENCL_IQ2_XXS_DENSE_DP4A");
    if (!gemm || !backend_ctx->has_integer_dot || (env && env[0] == '0') ||
        n <= 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        return false;
    }

    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem activation = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);
    const size_t n_blocks = (size_t)n*(k/32);
    backend_ctx->prealloc_moe_qa.allocate(backend_ctx->context, (size_t)n*k);
    backend_ctx->prealloc_moe_da.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));
    backend_ctx->prealloc_moe_sa.allocate(backend_ctx->context, n_blocks*sizeof(cl_half));

    cl_int nb = n_blocks;
    cl_kernel quant = backend_ctx->mul_mat.kernel_quant_a_q8_1;
    CL_CHECK(clSetKernelArg(quant, 0, sizeof(cl_mem), &activation));
    CL_CHECK(clSetKernelArg(quant, 1, sizeof(cl_mem), &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(quant, 2, sizeof(cl_mem), &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(quant, 3, sizeof(cl_mem), &backend_ctx->prealloc_moe_sa.buffer));
    CL_CHECK(clSetKernelArg(quant, 4, sizeof(cl_int), &nb));
    size_t q_global[] = { CEIL_DIV(n_blocks, 64)*64 };
    size_t q_local[] = { 64 };
    backend_ctx->enqueue_ndrange_kernel(quant, 1, q_global, q_local, dst);

    CL_CHECK(clSetKernelArg(gemm,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(gemm,  1, sizeof(cl_mem),    &extra0->sas));
    CL_CHECK(clSetKernelArg(gemm,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(gemm,  3, sizeof(cl_mem),    &backend_ctx->prealloc_moe_qa.buffer));
    CL_CHECK(clSetKernelArg(gemm,  4, sizeof(cl_mem),    &backend_ctx->prealloc_moe_da.buffer));
    CL_CHECK(clSetKernelArg(gemm,  5, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(gemm,  6, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(gemm,  7, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(gemm,  8, sizeof(int),       &n));
    CL_CHECK(clSetKernelArg(gemm,  9, sizeof(int),       &k));
    size_t global[] = { 64, (size_t)CEIL_DIV(m, 64), (size_t)CEIL_DIV(n, tile_n) };
    size_t local[] = { 64, 1, 1 };
    backend_ctx->enqueue_ndrange_kernel(gemm, 3, global, local, dst);
    CL_CHECK(clReleaseMemObject(activation));
    return true;
}


void ggml_cl_mul_mat_iq2_s_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq2_s * extra0 = (ggml_tensor_extra_cl_iq2_s *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq2_s_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &backend_ctx->iq2_s_grid_image));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->sg));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->qh));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra0->sc));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 12, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 13, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq2_s_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq2_s_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_s_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->sg));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->qh));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

void ggml_cl_mul_mat_iq2_xs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq2_xs * extra0 = (ggml_tensor_extra_cl_iq2_xs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq2_xs_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &backend_ctx->iq2_xs_grid_image));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->sc));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq2_xs_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq2_xs_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xs_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

void ggml_cl_mul_mat_iq2_xxs_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_iq2_xxs * extra0 = (ggml_tensor_extra_cl_iq2_xxs *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_iq2_xxs_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),    &backend_ctx->iq2_xxs_grid_image));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),    &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),    &extra0->sas));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),    &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),    &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong),  &offset1));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),    &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong),  &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),       &k));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),       &m));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),       &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),       &stride_d));
        const size_t nsg = backend_ctx->mul_mat.iq2_xxs_mv_nsg;
        size_t global[] = { (size_t)CEIL_DIV(m, 128)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_iq2_xxs_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_iq2_xxs_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),    &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),    &extra0->sas));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),    &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),    &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),    &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_ulong),  &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(int),       &m));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),       &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),       &k));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),       &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

void ggml_cl_mul_mat_q3_k_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_q3_K * extra0 = (ggml_tensor_extra_cl_q3_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_q3_k_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),   &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),   &extra0->hm));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),   &extra0->sc));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),   &extra0->d));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),      &k));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),      &m));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),      &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 11, sizeof(int),      &stride_d));
        const size_t rows = 64*(size_t)backend_ctx->mul_mat.q3_k_mv_rows;
        const size_t nsg = backend_ctx->mul_mat.q3_k_mv_nsg;
        size_t global[] = { CEIL_DIV((size_t)m, rows)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_q3_K_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q3_k_f32;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra0->hm));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra0->d));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(int),      &m));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(int),      &padded_n));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(int),      &k));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(int),      &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}

void ggml_cl_mul_mat_q2_k_f32_adreno(ggml_backend_t backend, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    ggml_backend_opencl_context * backend_ctx = (ggml_backend_opencl_context *)backend->context;
    ggml_tensor_extra_cl_q2_K * extra0 = (ggml_tensor_extra_cl_q2_K *)src0->extra;
    ggml_tensor_extra_cl * extra1 = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl * extrad = (ggml_tensor_extra_cl *)dst->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;
    const int m = src0->ne[1];
    const int n = src1->ne[1];
    const int k = src0->ne[0];

    if (n == 1 || !ggml_is_contiguous(src1) || offset1 % backend_ctx->alignment != 0) {
        cl_kernel gemv = backend_ctx->mul_mat.kernel_gemv_noshuffle_q2_k_f32;
        const int stride_d = dst->ne[0];
        const int stride_b = src1->nb[1]/sizeof(float);
        CL_CHECK(clSetKernelArg(gemv,  0, sizeof(cl_mem),   &extra0->qs));
        CL_CHECK(clSetKernelArg(gemv,  1, sizeof(cl_mem),   &extra0->sc));
        CL_CHECK(clSetKernelArg(gemv,  2, sizeof(cl_mem),   &extra0->dm));
        CL_CHECK(clSetKernelArg(gemv,  3, sizeof(cl_mem),   &extra1->data_device));
        CL_CHECK(clSetKernelArg(gemv,  4, sizeof(cl_ulong), &offset1));
        CL_CHECK(clSetKernelArg(gemv,  5, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(gemv,  6, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(gemv,  7, sizeof(int),      &k));
        CL_CHECK(clSetKernelArg(gemv,  8, sizeof(int),      &m));
        CL_CHECK(clSetKernelArg(gemv,  9, sizeof(int),      &stride_b));
        CL_CHECK(clSetKernelArg(gemv, 10, sizeof(int),      &stride_d));
        const size_t rows = 64*(size_t)backend_ctx->mul_mat.q2_k_mv_rows;
        const size_t nsg = backend_ctx->mul_mat.q2_k_mv_nsg;
        size_t global[] = { CEIL_DIV((size_t)m, rows)*64, (size_t)n*nsg, 1 };
        size_t local[] = { 64, nsg, 1 };
        backend_ctx->enqueue_ndrange_kernel(gemv, 3, global, local, dst);
        return;
    }

    if (ggml_cl_mul_mat_q2_K_dp4a(backend, src0, src1, dst)) {
        return;
    }

    cl_context context = backend_ctx->context;
    cl_int err;
    cl_buffer_region region = { (size_t)offset1, (size_t)k*n*sizeof(float) };
    cl_mem b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    cl_image_format img_fmt = { CL_RGBA, CL_FLOAT };
    cl_image_desc img_desc = {};
    img_desc.image_type = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)k*n/4;
    img_desc.buffer = b_sub_buf;
    cl_mem b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int padded_n = CEIL_DIV(n, 8)*8;
    region.origin = 0;
    region.size = (size_t)k*padded_n*sizeof(cl_half);
    backend_ctx->prealloc_act_trans.allocate(context, region.size);
    cl_mem b_sub_buf_trans = clCreateSubBuffer(backend_ctx->prealloc_act_trans.buffer, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err);
    CL_CHECK(err);

    img_fmt = { CL_RGBA, CL_HALF_FLOAT };
    img_desc.image_width = (size_t)k*padded_n/4;
    img_desc.buffer = b_sub_buf_trans;
    cl_mem b_img_trans = clCreateImage(context, 0, &img_fmt, &img_desc, nullptr, &err);
    CL_CHECK(err);

    const int height_b = std::max(n/4, 1);
    const int width_b = k/4;
    const int padded_height_b = padded_n/4;
    cl_kernel kernel = backend_ctx->mul_mat.kernel_transpose_32_16;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &b_img));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(int), &height_b));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(int), &width_b));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(int), &padded_height_b));
    size_t t_global[] = { (size_t)width_b, (size_t)padded_height_b };
    size_t t_local[] = { 1, 16 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 2, t_global, t_local, dst);

    kernel = backend_ctx->mul_mat.kernel_gemm_noshuffle_q2_k_f32;
    CL_CHECK(clSetKernelArg(kernel, 0, sizeof(cl_mem), &extra0->qs));
    CL_CHECK(clSetKernelArg(kernel, 1, sizeof(cl_mem), &extra0->sc));
    CL_CHECK(clSetKernelArg(kernel, 2, sizeof(cl_mem), &extra0->dm));
    CL_CHECK(clSetKernelArg(kernel, 3, sizeof(cl_mem), &b_img_trans));
    CL_CHECK(clSetKernelArg(kernel, 4, sizeof(cl_mem), &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 5, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 6, sizeof(int), &m));
    CL_CHECK(clSetKernelArg(kernel, 7, sizeof(int), &padded_n));
    CL_CHECK(clSetKernelArg(kernel, 8, sizeof(int), &k));
    CL_CHECK(clSetKernelArg(kernel, 9, sizeof(int), &n));
    size_t global[] = { (size_t)CEIL_DIV(n, 8), (size_t)CEIL_DIV(m, 512)*128, 1 };
    size_t local[] = { 1, 128, 1 };
    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global, local, dst);

    CL_CHECK(clReleaseMemObject(b_img_trans));
    CL_CHECK(clReleaseMemObject(b_sub_buf_trans));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}
void ggml_cl_mul_mat_q4_K_glu_fused(ggml_backend_t backend, ggml_tensor * gate_tensor, ggml_tensor * up_tensor, ggml_tensor * glu_tensor) {
    GGML_ASSERT(gate_tensor && up_tensor && glu_tensor);

    const ggml_tensor * Wg   = gate_tensor->src[0];
    const ggml_tensor * Wu   = up_tensor->src[0];
    const ggml_tensor * src1 = gate_tensor->src[1];   // == up_tensor->src[1]
    const ggml_tensor * dst  = glu_tensor;

    GGML_ASSERT(Wg && Wg->extra);
    GGML_ASSERT(Wu && Wu->extra);
    GGML_ASSERT(src1 && src1->extra);
    GGML_ASSERT(dst && dst->extra);

    ggml_backend_opencl_context *backend_ctx = (ggml_backend_opencl_context *)backend->context;

    ggml_tensor_extra_cl       * extra1  = (ggml_tensor_extra_cl *)src1->extra;
    ggml_tensor_extra_cl       * extrad  = (ggml_tensor_extra_cl *)dst->extra;
    ggml_tensor_extra_cl_q4_K  * extra_g = (ggml_tensor_extra_cl_q4_K *)Wg->extra;
    ggml_tensor_extra_cl_q4_K  * extra_u = (ggml_tensor_extra_cl_q4_K *)Wu->extra;

    cl_ulong offset1 = extra1->offset + src1->view_offs;
    cl_ulong offsetd = extrad->offset + dst->view_offs;

    const int K = Wg->ne[0];   // ne00
    const int M = Wg->ne[1];   // ne01 (= ffn intermediate width)
    const int N = 1;           // decode GEMV

    const cl_uchar mask_d6 = 0x3F, mask_d4 = 0x0F, mask_hi2 = 0xC0;
    const int glu_op = (int)ggml_get_glu_op(dst);

    cl_context context = backend_ctx->context;
    cl_int           err;
    cl_image_format  img_fmt;
    cl_image_desc    img_desc;
    cl_buffer_region region;

    // q images for the two weight matrices (standard noshuffle layout)
    img_fmt = { CL_R, CL_UNSIGNED_INT32 };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)M * K / 2 / 4;
    img_desc.buffer      = extra_g->q;
    cl_mem qg_img = nullptr, qu_img = nullptr;
    CL_CHECK((qg_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));
    img_desc.buffer = extra_u->q;
    CL_CHECK((qu_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    // shared activation image (one column at decode)
    region.origin = offset1;
    region.size   = (size_t)K * N * sizeof(float);
    cl_mem b_sub_buf = nullptr, b_img = nullptr;
    CL_CHECK((b_sub_buf = clCreateSubBuffer(extra1->data_device, 0, CL_BUFFER_CREATE_TYPE_REGION, &region, &err), err));
    img_fmt = { CL_RGBA, CL_FLOAT };
    memset(&img_desc, 0, sizeof(img_desc));
    img_desc.image_type  = CL_MEM_OBJECT_IMAGE1D_BUFFER;
    img_desc.image_width = (size_t)K * N / 4;
    img_desc.buffer      = b_sub_buf;
    CL_CHECK((b_img = clCreateImage(context, CL_MEM_READ_ONLY, &img_fmt, &img_desc, NULL, &err), err));

    if (use_q4_k_bin_kernels(backend_ctx, Wg) && extra_g->q_img4 != nullptr && extra_u->q_img4 != nullptr) {
        cl_kernel k4 = backend_ctx->mul_mat.kernel_gemv_q4_k_bin_r4_glu;
        CL_CHECK(clSetKernelArg(k4,  0, sizeof(cl_mem),   &extra_g->q_img4));
        CL_CHECK(clSetKernelArg(k4,  1, sizeof(cl_mem),   &extra_g->d_img));
        CL_CHECK(clSetKernelArg(k4,  2, sizeof(cl_mem),   &extra_g->dm_img));
        CL_CHECK(clSetKernelArg(k4,  3, sizeof(cl_mem),   &extra_g->s_img));
        CL_CHECK(clSetKernelArg(k4,  4, sizeof(cl_mem),   &extra_u->q_img4));
        CL_CHECK(clSetKernelArg(k4,  5, sizeof(cl_mem),   &extra_u->d_img));
        CL_CHECK(clSetKernelArg(k4,  6, sizeof(cl_mem),   &extra_u->dm_img));
        CL_CHECK(clSetKernelArg(k4,  7, sizeof(cl_mem),   &extra_u->s_img));
        CL_CHECK(clSetKernelArg(k4,  8, sizeof(cl_mem),   &b_img));
        CL_CHECK(clSetKernelArg(k4,  9, sizeof(cl_mem),   &extrad->data_device));
        CL_CHECK(clSetKernelArg(k4, 10, sizeof(cl_ulong), &offsetd));
        CL_CHECK(clSetKernelArg(k4, 11, sizeof(cl_int),   &K));
        CL_CHECK(clSetKernelArg(k4, 12, sizeof(cl_int),   &M));
        CL_CHECK(clSetKernelArg(k4, 13, sizeof(cl_int),   &glu_op));
        const size_t nsg4 = ggml_cl_q4_k_bin_r4_nsg(backend_ctx, k4, M);
        size_t l4[3] = { 64, nsg4, 1 };
        size_t g4[3] = { (size_t) CEIL_DIV(M / 4, 64) * 64, nsg4, 1 };
        backend_ctx->enqueue_ndrange_kernel(k4, 3, g4, l4, dst);

        CL_CHECK(clReleaseMemObject(qg_img));
        CL_CHECK(clReleaseMemObject(qu_img));
        CL_CHECK(clReleaseMemObject(b_img));
        CL_CHECK(clReleaseMemObject(b_sub_buf));
        return;
    }

    // the bin plane has the same texel count, so the same images serve its kernel
    cl_kernel kernel = use_q4_k_bin_kernels(backend_ctx, Wg)
                     ? backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu_bin
                     : backend_ctx->mul_mat.kernel_gemv_noshuffle_q4_k_f32_glu;
    CL_CHECK(clSetKernelArg(kernel,  0, sizeof(cl_mem),   &qg_img));
    CL_CHECK(clSetKernelArg(kernel,  1, sizeof(cl_mem),   &extra_g->d));
    CL_CHECK(clSetKernelArg(kernel,  2, sizeof(cl_mem),   &extra_g->dm));
    CL_CHECK(clSetKernelArg(kernel,  3, sizeof(cl_mem),   &extra_g->s));
    CL_CHECK(clSetKernelArg(kernel,  4, sizeof(cl_mem),   &qu_img));
    CL_CHECK(clSetKernelArg(kernel,  5, sizeof(cl_mem),   &extra_u->d));
    CL_CHECK(clSetKernelArg(kernel,  6, sizeof(cl_mem),   &extra_u->dm));
    CL_CHECK(clSetKernelArg(kernel,  7, sizeof(cl_mem),   &extra_u->s));
    CL_CHECK(clSetKernelArg(kernel,  8, sizeof(cl_mem),   &b_img));
    CL_CHECK(clSetKernelArg(kernel,  9, sizeof(cl_mem),   &extrad->data_device));
    CL_CHECK(clSetKernelArg(kernel, 10, sizeof(cl_ulong), &offsetd));
    CL_CHECK(clSetKernelArg(kernel, 11, sizeof(cl_int),   &K));
    CL_CHECK(clSetKernelArg(kernel, 12, sizeof(cl_int),   &M));
    CL_CHECK(clSetKernelArg(kernel, 13, sizeof(cl_int),   &glu_op));
    CL_CHECK(clSetKernelArg(kernel, 14, sizeof(cl_uchar), &mask_d6));
    CL_CHECK(clSetKernelArg(kernel, 15, sizeof(cl_uchar), &mask_d4));
    CL_CHECK(clSetKernelArg(kernel, 16, sizeof(cl_uchar), &mask_hi2));

    // K-split = nsg_y subgroups. HARD-CAP at 8 (512 work-items): the fused
    // kernel's cross-subgroup reduce uses a float4 reduceLM (gate+up packed) =
    // 2x the LDS of the base GEMV's float2 reduce, so 16 co-resident subgroups
    // exceed the per-CU LDS budget on X2 and the WG barrier DEADLOCKS -> GPU TDR
    // (reproduced on upstream gemma-4 E4B decode, K=2560 M=10240). This used to
    // be masked: get_kernel_workgroup_size reported 896 for this kernel (so the
    // cap loop fell to 8), but it now returns 1024 and the Adreno per-kernel WG
    // query is unreliable (over-reports), so cap explicitly instead of trusting
    // it. nsg_y < 16 also means the cross-subgroup accumulation grouping differs
    // from the standalone wide (nsg=16) GEMV, so the output is coherent but NOT
    // byte-identical to the per-op path. Keep the maxwg query as a further floor
    // for any driver that reports < 512.
    size_t maxwg = backend_ctx->get_kernel_workgroup_size(kernel);
    // X2E: the subgroup count (= waves per workgroup) with the fastest estimate over
    // the CEIL_DIV(M/2,64) workgroups, the smallest on a tie; the workgroup count does
    // not change, its work shrinks with more subgroups. GGML_OPENCL_Q4K_GLU_NSG overrides.
    size_t nsg_y = 8;
    if (backend_ctx->adreno_gen == ADRENO_GPU_GEN::X2E) {
        const int n_wg = CEIL_DIV(M / 2, 64);
        float best_t = 0.0f;
        for (int s : {1, 2, 4, 8}) {
            const float t = ggml_cl_gemv_rounds(backend_ctx, n_wg, s) / s;
            if (s == 1 || t < best_t * 0.999f) {
                nsg_y  = s;
                best_t = t;
            }
        }
    }
    if (const char * e = getenv("GGML_OPENCL_Q4K_GLU_NSG")) {
        nsg_y = (size_t) MAX(1, MIN(8, atoi(e)));
    }
    while (nsg_y > 1 && 64 * nsg_y > maxwg) { nsg_y >>= 1; }
    size_t local_work_size[3]  = { 64, nsg_y, 1 };
    size_t global_work_size[3] = { (size_t)CEIL_DIV(M / 2, 64) * 64, nsg_y, 1 };

    if (getenv("GGML_OPENCL_FUSE_DEBUG")) {
        static int dbg = 0;
        if (dbg < 3) { fprintf(stderr, "[FUSE_MM_GLU] fired #%d K=%d M=%d glu_op=%d nsg=%zu maxwg=%zu\n", ++dbg, K, M, glu_op, nsg_y, maxwg); fflush(stderr); }
    }

    backend_ctx->enqueue_ndrange_kernel(kernel, 3, global_work_size, local_work_size, dst);

    CL_CHECK(clReleaseMemObject(qg_img));
    CL_CHECK(clReleaseMemObject(qu_img));
    CL_CHECK(clReleaseMemObject(b_img));
    CL_CHECK(clReleaseMemObject(b_sub_buf));
}
#endif // GGML_OPENCL_USE_ADRENO_KERNELS
