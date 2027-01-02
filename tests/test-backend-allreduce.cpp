// Tests the AllReduce (in-place sum across devices) implementations used by the meta backend for tensor parallelism.
// Every combination of 2 or more devices is tested with each available method:
//   - native:   ggml_backend_comm_allreduce_tensor of the device backend (all devices must share one backend reg)
//   - nccl:     CUDA/HIP comm with GGML_CUDA_ALLREDUCE=nccl (only if built with NCCL/RCCL)
//   - internal: CUDA/HIP comm with GGML_CUDA_ALLREDUCE=internal
//   - generic:  copy + ADD butterfly with the public backend API, same as the meta backend fallback
// "test" mode compares the result on every rank with a reference sum, "perf" mode measures the throughput.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

enum test_mode {
    MODE_TEST,
    MODE_PERF,
};

enum ar_result {
    AR_OK,
    AR_FAIL,
    AR_UNSUPPORTED,
};

struct ar_method {
    std::string  name;
    bool         native;    // true: backend comm API, false: copy + ADD butterfly
    const char * cuda_mode; // value of GGML_CUDA_ALLREDUCE during comm init, nullptr: keep the env as is
};

struct ar_comm {
    void *                               ctx       = nullptr;
    ggml_backend_comm_free_t             free_fn   = nullptr;
    ggml_backend_comm_allreduce_tensor_t allreduce = nullptr;

    ~ar_comm() {
        if (ctx != nullptr && free_fn != nullptr) {
            free_fn(ctx);
        }
    }
};

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static bool reg_is_cuda(ggml_backend_reg_t reg) {
    const std::string name = ggml_backend_reg_name(reg);
    return name == "CUDA" || name == "ROCm" || name == "MUSA";
}

static ggml_backend_reg_t group_reg(const std::vector<ggml_backend_t> & backends) {
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backends[0]));
    for (ggml_backend_t backend : backends) {
        if (ggml_backend_dev_backend_reg(ggml_backend_get_device(backend)) != reg) {
            return nullptr;
        }
    }
    return reg;
}

static std::vector<ar_method> group_methods(const std::vector<ggml_backend_t> & backends) {
    std::vector<ar_method> methods;
    ggml_backend_reg_t reg = group_reg(backends);
    if (reg != nullptr && ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init") != nullptr) {
        if (reg_is_cuda(reg)) {
            // the CUDA backend only exports comm_init_rank if it is built with NCCL/RCCL
            if (ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init_rank") != nullptr) {
                methods.push_back({"nccl", true, "nccl"});
            }
            methods.push_back({"internal", true, "internal"});
        } else {
            methods.push_back({"native", true, nullptr});
        }
    }
    methods.push_back({"generic", false, nullptr});
    return methods;
}

static std::unique_ptr<ar_comm> ar_comm_init(const ar_method & method, std::vector<ggml_backend_t> & backends) {
    ggml_backend_reg_t reg = group_reg(backends);
    GGML_ASSERT(reg != nullptr);

    auto comm_init = (ggml_backend_comm_init_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_init");
    auto comm      = std::make_unique<ar_comm>();
    comm->free_fn   = (ggml_backend_comm_free_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_free");
    comm->allreduce = (ggml_backend_comm_allreduce_tensor_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_comm_allreduce_tensor");
    if (comm_init == nullptr || comm->free_fn == nullptr || comm->allreduce == nullptr) {
        return nullptr;
    }

    const char * env_name = "GGML_CUDA_ALLREDUCE";
    std::string  env_old;
    const bool   had_env = getenv(env_name) != nullptr;
    if (had_env) {
        env_old = getenv(env_name);
    }
    if (method.cuda_mode != nullptr) {
        set_env(env_name, method.cuda_mode);
    }
    comm->ctx = comm_init(backends.data(), backends.size());
    if (method.cuda_mode != nullptr) {
        set_env(env_name, had_env ? env_old.c_str() : nullptr);
    }

    if (comm->ctx == nullptr) {
        return nullptr;
    }
    return comm;
}

// per rank: the tensor to reduce and, for the generic method, one receive buffer and one ADD graph per step
struct ar_tensors {
    std::vector<ggml_context_ptr>           ctxs;
    std::vector<ggml_backend_buffer_ptr>    bufs;
    std::vector<ggml_tensor *>              t;
    std::vector<std::vector<ggml_tensor *>> tmp;
    std::vector<std::vector<ggml_cgraph *>> add;

    // returns false if the ADD is not supported, aborts if the allocation fails
    bool init(const std::vector<ggml_backend_t> & backends, ggml_type type, int64_t ne, int n_steps) {
        const size_t n = backends.size();
        t.resize(n);
        tmp.resize(n);
        add.resize(n);
        for (size_t j = 0; j < n; j++) {
            ggml_init_params params = {
                /*.mem_size   =*/ ggml_tensor_overhead()*(1 + 2*n_steps) + n_steps*ggml_graph_overhead_custom(4, false),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ctxs.emplace_back(ggml_init(params));
            ggml_context * ctx = ctxs.back().get();

            t[j] = ggml_new_tensor_1d(ctx, type, ne);
            ggml_format_name(t[j], "ar_%zu", j);
            for (int s = 0; s < n_steps; s++) {
                ggml_tensor * tmp_s = ggml_new_tensor_1d(ctx, type, ne);
                ggml_tensor * add_s = ggml_add_inplace(ctx, t[j], tmp_s);
                ggml_cgraph * gf    = ggml_new_graph_custom(ctx, 4, false);
                ggml_build_forward_expand(gf, add_s);
                tmp[j].push_back(tmp_s);
                add[j].push_back(gf);
                if (!ggml_backend_supports_op(backends[j], add_s)) {
                    return false;
                }
            }

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backends[j]);
            if (buf == nullptr) {
                GGML_ABORT("failed to allocate %" PRId64 " elements of %s on %s", ne, ggml_type_name(type), ggml_backend_name(backends[j]));
            }
            bufs.emplace_back(buf);
        }
        return true;
    }
};

static int generic_n_steps(size_t n) {
    return (int) std::ceil(std::log2((double) n));
}

// same order of copies and ADDs as allreduce_fallback in ggml-backend-meta.cpp
static void allreduce_generic(const std::vector<ggml_backend_t> & backends, ar_tensors & at) {
    const size_t n = backends.size();

    for (size_t j = 0; j < n; j++) {
        if ((at.t[j]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
            ggml_backend_tensor_memset(at.t[j], 0, 0, ggml_nbytes(at.t[j]));
        }
    }

    auto push = [&](size_t j_src, size_t j_dst, size_t i_buf) {
        ggml_backend_tensor_copy_async(backends[j_src], backends[j_dst], at.t[j_src], at.tmp[j_dst][i_buf]);
    };
    auto compute = [&](size_t j, size_t i_buf) {
        const ggml_status status = ggml_backend_graph_compute_async(backends[j], at.add[j][i_buf]);
        GGML_ASSERT(status == GGML_STATUS_SUCCESS);
    };

    size_t offset_j = n/2;
    while ((offset_j & (offset_j - 1)) != 0) {
        offset_j--;
    }
    const size_t offset_j_max = offset_j;
    size_t i_buf = 0;

    // fold in the ranks above the largest power of 2
    for (size_t j_src = 2*offset_j_max; j_src < n; j_src++) {
        const size_t j_dst = j_src - 2*offset_j_max;
        push(j_src, j_dst, i_buf);
        compute(j_dst, i_buf);
        i_buf = 1;
    }

    for (; offset_j >= 1; offset_j /= 2) {
        for (size_t j = 0; j < 2*offset_j_max; j++) {
            push(j, j ^ offset_j, i_buf);
        }
        for (size_t j = 0; j < 2*offset_j_max; j++) {
            compute(j, i_buf);
        }
        i_buf++;
    }
    GGML_ASSERT((int) i_buf == generic_n_steps(n));

    for (size_t j = 2*offset_j_max; j < n; j++) {
        ggml_backend_tensor_copy_async(backends[j - 2*offset_j_max], backends[j], at.t[j - 2*offset_j_max], at.t[j]);
    }
}

static bool run_allreduce(const ar_method & method, ar_comm * comm, const std::vector<ggml_backend_t> & backends, ar_tensors & at) {
    if (method.native) {
        return comm->allreduce(comm->ctx, at.t.data());
    }
    allreduce_generic(backends, at);
    return true;
}

static void synchronize_all(const std::vector<ggml_backend_t> & backends) {
    for (ggml_backend_t backend : backends) {
        ggml_backend_synchronize(backend);
    }
}

static uint64_t splitmix64(uint64_t & state) {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static void convert_from_f32(ggml_type type, const float * src, void * dst, int64_t n) {
    switch (type) {
        case GGML_TYPE_F32:  memcpy(dst, src, n*sizeof(float));                   break;
        case GGML_TYPE_F16:  ggml_fp32_to_fp16_row(src, (ggml_fp16_t *) dst, n);  break;
        case GGML_TYPE_BF16: ggml_fp32_to_bf16_row_ref(src, (ggml_bf16_t *) dst, n); break;
        default: GGML_ABORT("unsupported type %s", ggml_type_name(type));
    }
}

static void convert_to_f32(ggml_type type, const void * src, float * dst, int64_t n) {
    if (type == GGML_TYPE_F32) {
        memcpy(dst, src, n*sizeof(float));
        return;
    }
    ggml_get_type_traits(type)->to_float(src, dst, n);
}

// per element error bound: (n_ranks + 1) * u * sum_j |x_j|, the wire type of F32 can be BF16 or F16
static double unit_roundoff(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return std::ldexp(1.0, -8);
        case GGML_TYPE_F16:  return std::ldexp(1.0, -10);
        case GGML_TYPE_BF16: return std::ldexp(1.0, -7);
        default:             return 0.0;
    }
}

// error energy relative to the energy of the inputs
static double max_nmse(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return 5e-5;
        case GGML_TYPE_F16:  return 2e-6;
        case GGML_TYPE_BF16: return 1e-4;
        default:             return 0.0;
    }
}

static ar_result test_allreduce(
        const ar_method & method, ar_comm * comm, const std::vector<ggml_backend_t> & backends,
        ggml_type type, int64_t ne, int inactive, std::string & info) {
    const size_t n         = backends.size();
    const size_t nbytes    = ne*ggml_type_size(type);
    const size_t type_size = ggml_type_size(type);

    ar_tensors at;
    if (!at.init(backends, type, ne, method.native ? 0 : generic_n_steps(n))) {
        return AR_UNSUPPORTED;
    }

    std::vector<double>  ref(ne, 0.0);
    std::vector<double>  abs_sum(ne, 0.0);
    double               in_sq = 0.0;
    std::vector<float>   xf(ne);
    std::vector<uint8_t> raw(nbytes);

    for (size_t j = 0; j < n; j++) {
        if ((int) j == inactive) {
            // an inactive rank must count as zero, NaN makes any use of its data visible
            std::fill(xf.begin(), xf.end(), NAN);
            convert_from_f32(type, xf.data(), raw.data(), ne);
            ggml_backend_tensor_set(at.t[j], raw.data(), 0, nbytes);
            at.t[j]->flags &= ~GGML_TENSOR_FLAG_COMPUTE;
            continue;
        }

        uint64_t state = (uint64_t) ne * 1000003u + (uint64_t) type * 101u + j;
        for (int64_t i = 0; i < ne; i++) {
            xf[i] = (float) (splitmix64(state) >> 40) * (2.0f / (1 << 24)) - 1.0f;
        }
        convert_from_f32(type, xf.data(), raw.data(), ne);
        ggml_backend_tensor_set(at.t[j], raw.data(), 0, nbytes);
        at.t[j]->flags |= GGML_TENSOR_FLAG_COMPUTE;

        // the reference uses the inputs after the rounding to the tensor type
        convert_to_f32(type, raw.data(), xf.data(), ne);
        for (int64_t i = 0; i < ne; i++) {
            ref[i]     += xf[i];
            abs_sum[i] += std::fabs(xf[i]);
            in_sq      += (double) xf[i]*xf[i];
        }
    }

    if (!run_allreduce(method, comm, backends, at)) {
        return AR_UNSUPPORTED;
    }
    synchronize_all(backends);

    const double bound_scale = (n + 1)*unit_roundoff(type);
    double       nmse_max    = 0.0;
    int64_t      n_bad       = 0;
    int64_t      n_nonfinite = 0;
    int64_t      n_differ    = 0;
    int          first_bad_rank = -1;
    int64_t      first_bad_i    = -1;
    float        first_bad_val  = 0.0f;
    std::vector<uint8_t> raw0(nbytes);

    for (size_t j = 0; j < n; j++) {
        ggml_backend_tensor_get(at.t[j], raw.data(), 0, nbytes);
        convert_to_f32(type, raw.data(), xf.data(), ne);

        double err_sq = 0.0;
        for (int64_t i = 0; i < ne; i++) {
            const double err = (double) xf[i] - ref[i];
            const bool finite = std::isfinite(xf[i]);
            n_nonfinite += !finite;
            if (!finite || std::fabs(err) > bound_scale*abs_sum[i]) {
                if (n_bad == 0) {
                    first_bad_rank = (int) j;
                    first_bad_i    = i;
                    first_bad_val  = xf[i];
                }
                n_bad++;
            }
            if (finite) {
                err_sq += err*err;
            }
        }
        nmse_max = std::max(nmse_max, in_sq > 0.0 ? err_sq/in_sq : err_sq);

        if (j == 0) {
            raw0 = raw;
        } else {
            for (int64_t i = 0; i < ne; i++) {
                n_differ += memcmp(raw.data() + i*type_size, raw0.data() + i*type_size, type_size) != 0;
            }
        }
    }

    char buf[256];
    snprintf(buf, sizeof(buf), "nmse=%.2e ranks=%s", nmse_max, n_differ == 0 ? "identical" : "differ");
    info = buf;
    if (n_differ > 0) {
        info += " (" + std::to_string(n_differ) + " values)";
    }

    const bool ok = n_bad == 0 && nmse_max <= max_nmse(type);
    if (!ok) {
        snprintf(buf, sizeof(buf), " bad=%" PRId64 " nonfinite=%" PRId64, n_bad, n_nonfinite);
        info += buf;
        if (first_bad_rank >= 0) {
            snprintf(buf, sizeof(buf), " first_bad=[rank %d, i=%" PRId64 ", got %g, expected %g]",
                first_bad_rank, first_bad_i, first_bad_val, ref[first_bad_i]);
            info += buf;
        }
    }
    return ok ? AR_OK : AR_FAIL;
}

// Regression test for #34002: an async host upload must be ordered before an
// all-reduce that reads the tensor. A warmup all-reduce puts the comm in its
// steady-state path; the async upload then goes through the transfer queue
// and the all-reduce must still see the new values, not the previous round's.
// Uses raw buffer allocation (not ar_tensors) and a synchronous pre-fill, to
// match the standalone reproducer that fails deterministically on the race.
// Requires the async transfer queue (default on AMD discrete GPUs; force it
// with GGML_VK_ASYNC_USE_TRANSFER_QUEUE=1), otherwise uploads take the
// synchronous staging fallback and the race is hidden.
static ar_result test_allreduce_async_upload(ar_comm * comm, const std::vector<ggml_backend_t> & backends) {
    const int64_t ne = 64*1024;
    const size_t  nbytes = (size_t) ne * sizeof(float);
    const size_t  n = backends.size();

    ggml_init_params params = { ggml_tensor_overhead() * (int64_t) (n + 1) + 1024, nullptr, true };
    ggml_context_ptr ctx(ggml_init(params));
    if (!ctx) {
        return AR_UNSUPPORTED;
    }

    std::vector<ggml_tensor *> tensors(n);
    std::vector<ggml_backend_buffer_ptr> dev_bufs(n);
    std::vector<ggml_backend_buffer_ptr> host_bufs(n);
    std::vector<float *> host(n);
    for (size_t j = 0; j < n; j++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backends[j]);
        ggml_backend_buffer_type_t dev_buft = ggml_backend_dev_buffer_type(dev);
        ggml_backend_buffer_type_t host_buft = ggml_backend_dev_host_buffer_type(dev);
        if (dev_buft == nullptr || host_buft == nullptr) {
            return AR_UNSUPPORTED;
        }
        tensors[j] = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, ne);
        tensors[j]->flags |= GGML_TENSOR_FLAG_COMPUTE;
        dev_bufs[j].reset(ggml_backend_buft_alloc_buffer(dev_buft, nbytes));
        host_bufs[j].reset(ggml_backend_buft_alloc_buffer(host_buft, nbytes));
        if (!dev_bufs[j] || !host_bufs[j]) {
            return AR_UNSUPPORTED;
        }
        ggml_backend_tensor_alloc(dev_bufs[j].get(), tensors[j], ggml_backend_buffer_get_base(dev_bufs[j].get()));
        host[j] = (float *) ggml_backend_buffer_get_base(host_bufs[j].get());
    }

    // warmup: steady-state all-reduce path
    for (size_t j = 0; j < n; j++) {
        std::fill(host[j], host[j] + ne, 1.0f);
        ggml_backend_tensor_set(tensors[j], host[j], 0, nbytes);
    }
    if (!comm->allreduce(comm->ctx, tensors.data())) {
        return AR_UNSUPPORTED;
    }
    synchronize_all(backends);

    // synchronous pre-fill, so the async upload below overwrites known stale data
    for (size_t j = 0; j < n; j++) {
        std::fill(host[j], host[j] + ne, 1.0f);
        ggml_backend_tensor_set(tensors[j], host[j], 0, nbytes);
    }

    // async upload of new values, then all-reduce without any synchronize in between
    float expected = 0.0f;
    for (size_t j = 0; j < n; j++) {
        const float v = float(j + 2); // distinct per rank, so a stale read gives a wrong sum
        std::fill(host[j], host[j] + ne, v);
        expected += v;
        ggml_backend_tensor_set_async(backends[j], tensors[j], host[j], 0, nbytes);
    }
    if (!comm->allreduce(comm->ctx, tensors.data())) {
        return AR_UNSUPPORTED;
    }
    synchronize_all(backends);

    std::vector<float> out(ne);
    for (size_t j = 0; j < n; j++) {
        ggml_backend_tensor_get(tensors[j], out.data(), 0, nbytes);
        for (int64_t i = 0; i < ne; i++) {
            if (std::fabs(out[i] - expected) > 1e-3f) {
                return AR_FAIL;
            }
        }
    }
    return AR_OK;
}

static ar_result perf_allreduce(
        const ar_method & method, ar_comm * comm, const std::vector<ggml_backend_t> & backends,
        ggml_type type, int64_t ne, double target_us, int & n_runs, double & us_per_run) {
    ar_tensors at;
    if (!at.init(backends, type, ne, method.native ? 0 : generic_n_steps(backends.size()))) {
        return AR_UNSUPPORTED;
    }

    // zeros stay zeros, repeated sums cannot overflow
    for (ggml_tensor * t : at.t) {
        ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
        t->flags |= GGML_TENSOR_FLAG_COMPUTE;
    }

    if (!run_allreduce(method, comm, backends, at)) {
        return AR_UNSUPPORTED;
    }
    for (int i = 0; i < 2; i++) {
        run_allreduce(method, comm, backends, at);
    }
    synchronize_all(backends);

    auto time_runs = [&](int runs) -> double {
        const int64_t t_start = ggml_time_us();
        for (int i = 0; i < runs; i++) {
            run_allreduce(method, comm, backends, at);
        }
        synchronize_all(backends);
        return (double) (ggml_time_us() - t_start);
    };

    const int    n_calib  = 4;
    const double us_calib = std::max(time_runs(n_calib), 1.0);
    n_runs     = (int) std::clamp(target_us / (us_calib/n_calib), 4.0, 100000.0);
    us_per_run = time_runs(n_runs) / n_runs;
    return AR_OK;
}

static std::vector<std::string> split_list(const std::string & str) {
    std::vector<std::string> out;
    size_t start = 0;
    while (start <= str.size()) {
        const size_t end = std::min(str.find(',', start), str.size());
        if (end > start) {
            out.push_back(str.substr(start, end - start));
        }
        start = end + 1;
    }
    return out;
}

static void combinations(size_t n, size_t k, size_t first, std::vector<size_t> & cur, std::vector<std::vector<size_t>> & out) {
    if (cur.size() == k) {
        out.push_back(cur);
        return;
    }
    for (size_t i = first; i < n; i++) {
        cur.push_back(i);
        combinations(n, k, i + 1, cur, out);
        cur.pop_back();
    }
}

static std::string format_bytes(size_t nbytes) {
    char buf[32];
    if (nbytes >= 1024*1024) {
        snprintf(buf, sizeof(buf), "%7.2f MiB", nbytes / (1024.0*1024.0));
    } else if (nbytes >= 1024) {
        snprintf(buf, sizeof(buf), "%7.2f KiB", nbytes / 1024.0);
    } else {
        snprintf(buf, sizeof(buf), "%7zu B  ", nbytes);
    }
    return buf;
}

static void usage(char ** argv) {
    printf("Usage: %s [mode] [options]\n\n", argv[0]);
    printf("Valid modes:\n");
    printf("  test     (default) compare the AllReduce result on every rank with a reference sum\n");
    printf("  perf     performance evaluation\n\n");
    printf("Options:\n");
    printf("  -d <dev,...>       devices to build the groups from, a device can be given more than once\n");
    printf("                     (default: all GPU devices)\n");
    printf("  -n <n,...>         group sizes to test (default: 2 up to the number of devices)\n");
    printf("  -m <method,...>    methods to test: native, nccl, internal, generic (default: all available)\n");
    printf("  -t <type,...>      tensor types: f32, f16, bf16 (default: all)\n");
    printf("  -s <ne,...>        number of elements per tensor (default: depends on mode)\n");
    printf("  --perf-time <ms>   target time per perf case (default: 200)\n");
    printf("  --list             list devices and exit\n\n");
    printf("Examples:\n");
    printf("  %s\n", argv[0]);
    printf("  %s -d CUDA0,CUDA1 -m internal -t f32\n", argv[0]);
    printf("  %s perf -n 2 -s 4096,1048576\n", argv[0]);
}

int main(int argc, char ** argv) {
    test_mode                mode = MODE_TEST;
    std::vector<std::string> dev_names;
    std::vector<size_t>      group_sizes;
    std::vector<std::string> method_filter;
    std::vector<ggml_type>   types = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16 };
    std::vector<int64_t>     sizes;
    double                   perf_time_ms = 200.0;
    bool                     list_only    = false;

    for (int i = 1; i < argc; i++) {
        const std::string arg = argv[i];
        const bool has_value = i + 1 < argc;
        if (arg == "test") {
            mode = MODE_TEST;
        } else if (arg == "perf") {
            mode = MODE_PERF;
        } else if (arg == "-d" && has_value) {
            dev_names = split_list(argv[++i]);
        } else if (arg == "-n" && has_value) {
            for (const std::string & s : split_list(argv[++i])) {
                group_sizes.push_back((size_t) std::stoul(s));
            }
        } else if (arg == "-m" && has_value) {
            method_filter = split_list(argv[++i]);
        } else if (arg == "-t" && has_value) {
            types.clear();
            for (const std::string & s : split_list(argv[++i])) {
                if (s == "f32") {
                    types.push_back(GGML_TYPE_F32);
                } else if (s == "f16") {
                    types.push_back(GGML_TYPE_F16);
                } else if (s == "bf16") {
                    types.push_back(GGML_TYPE_BF16);
                } else {
                    fprintf(stderr, "error: unsupported type '%s'\n", s.c_str());
                    return 1;
                }
            }
        } else if (arg == "-s" && has_value) {
            for (const std::string & s : split_list(argv[++i])) {
                const int64_t ne = std::stoll(s);
                if (ne <= 0) {
                    fprintf(stderr, "error: invalid size '%s'\n", s.c_str());
                    return 1;
                }
                sizes.push_back(ne);
            }
        } else if (arg == "--perf-time" && has_value) {
            perf_time_ms = std::stod(argv[++i]);
        } else if (arg == "--list") {
            list_only = true;
        } else {
            usage(argv);
            return 1;
        }
    }

    if (sizes.empty()) {
        if (mode == MODE_TEST) {
            // multiples of 16 bytes, as the CUDA/HIP internal AllReduce requires, around the thresholds of the CUDA/HIP and Vulkan implementations
            sizes = { 8, 256, 4104, 32768, 65544, 262144, 1048584, 4194304, 9437192 };
        } else {
            sizes = { 256, 1024, 4096, 16384, 65536, 262144, 1048576, 4194304, 16777216 };
        }
    }

    ggml_time_init();
    ggml_backend_load_all();

    std::vector<ggml_backend_dev_t> devs;
    if (dev_names.empty()) {
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
            if (type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) {
                devs.push_back(dev);
            }
        }
    } else {
        for (const std::string & name : dev_names) {
            ggml_backend_dev_t dev = ggml_backend_dev_by_name(name.c_str());
            if (dev == nullptr) {
                fprintf(stderr, "error: no device named '%s'\n", name.c_str());
                return 1;
            }
            devs.push_back(dev);
        }
    }

    printf("Devices:\n");
    for (size_t i = 0; i < devs.size(); i++) {
        printf("  %zu: %s (%s, %s)\n", i, ggml_backend_dev_name(devs[i]), ggml_backend_dev_description(devs[i]),
            ggml_backend_reg_name(ggml_backend_dev_backend_reg(devs[i])));
    }
    if (list_only) {
        return 0;
    }
    if (devs.size() < 2) {
        printf("Need at least 2 devices for AllReduce, nothing to test\n");
        return 0;
    }

    if (group_sizes.empty()) {
        for (size_t k = 2; k <= devs.size(); k++) {
            group_sizes.push_back(k);
        }
    }

    std::vector<ggml_backend_ptr> backends_all;
    for (ggml_backend_dev_t dev : devs) {
        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            fprintf(stderr, "error: failed to initialize backend for %s\n", ggml_backend_dev_name(dev));
            return 1;
        }
        backends_all.emplace_back(backend);
    }

    int n_tests  = 0;
    int n_ok     = 0;
    int n_unsup  = 0;
    std::vector<std::string> failed;

    for (size_t k : group_sizes) {
        if (k < 2 || k > devs.size()) {
            fprintf(stderr, "warning: skipping group size %zu, have %zu devices\n", k, devs.size());
            continue;
        }
        std::vector<std::vector<size_t>> groups;
        std::vector<size_t> cur;
        combinations(devs.size(), k, 0, cur, groups);

        for (const std::vector<size_t> & group : groups) {
            std::vector<ggml_backend_t> backends;
            std::string group_name = "[";
            for (size_t idx : group) {
                backends.push_back(backends_all[idx].get());
                group_name += (backends.size() > 1 ? "," : "") + std::string(ggml_backend_name(backends.back()));
            }
            group_name += "]";
            printf("\nGroup %s:\n", group_name.c_str());

            for (const ar_method & method : group_methods(backends)) {
                if (!method_filter.empty() && std::find(method_filter.begin(), method_filter.end(), method.name) == method_filter.end()) {
                    continue;
                }

                std::unique_ptr<ar_comm> comm;
                if (method.native) {
                    comm = ar_comm_init(method, backends);
                    if (!comm) {
                        printf("  %-8s: comm init failed, skipping\n", method.name.c_str());
                        continue;
                    }
                }

                if (method.native) {
                    const ar_result res = test_allreduce_async_upload(comm.get(), backends);
                    printf("  %-8s async-upload: ", method.name.c_str());
                    if (res == AR_UNSUPPORTED) {
                        printf("not supported\n");
                        n_unsup++;
                    } else {
                        n_tests++;
                        if (res == AR_OK) {
                            n_ok++;
                            printf("\033[1;32mOK\033[0m\n");
                        } else {
                            printf("\033[1;31mFAIL\033[0m\n");
                            failed.push_back(group_name + " " + method.name + " async-upload");
                        }
                    }
                    fflush(stdout);
                }

                for (ggml_type type : types) {
                    for (int64_t ne : sizes) {
                        const size_t nbytes = ne*ggml_type_size(type);

                        if (mode == MODE_PERF) {
                            int    n_runs     = 0;
                            double us_per_run = 0.0;
                            const ar_result res = perf_allreduce(method, comm.get(), backends, type, ne, perf_time_ms*1000.0, n_runs, us_per_run);
                            printf("  %-8s %-4s ne=%9" PRId64 " (%s): ", method.name.c_str(), ggml_type_name(type), ne, format_bytes(nbytes).c_str());
                            if (res == AR_UNSUPPORTED) {
                                printf("not supported\n");
                                continue;
                            }
                            const double algbw = nbytes / us_per_run / 1e3;
                            const double busbw = algbw * 2.0*(k - 1)/k;
                            printf("%7d runs - %10.2f us/run - %8.2f GB/s alg - %8.2f GB/s bus\n", n_runs, us_per_run, algbw, busbw);
                            fflush(stdout);
                            continue;
                        }

                        // no inactive rank, first rank inactive, last rank inactive
                        for (int inactive : { -1, 0, (int) k - 1 }) {
                            std::string info;
                            const ar_result res = test_allreduce(method, comm.get(), backends, type, ne, inactive, info);
                            char case_name[128];
                            snprintf(case_name, sizeof(case_name), "%-8s %-4s ne=%9" PRId64 " inactive=%s",
                                method.name.c_str(), ggml_type_name(type), ne, inactive < 0 ? "-" : std::to_string(inactive).c_str());
                            printf("  %s: ", case_name);
                            if (res == AR_UNSUPPORTED) {
                                printf("not supported\n");
                                n_unsup++;
                                continue;
                            }
                            n_tests++;
                            if (res == AR_OK) {
                                n_ok++;
                                printf("\033[1;32mOK\033[0m   %s\n", info.c_str());
                            } else {
                                printf("\033[1;31mFAIL\033[0m %s\n", info.c_str());
                                failed.push_back(group_name + " " + case_name);
                            }
                            fflush(stdout);
                        }
                    }
                }
            }
        }
    }

    if (mode == MODE_TEST) {
        printf("\n%d/%d tests passed, %d not supported\n", n_ok, n_tests, n_unsup);
        if (!failed.empty()) {
            printf("Failed tests:\n");
            for (const std::string & name : failed) {
                printf("  %s\n", name.c_str());
            }
            printf("\033[1;31mFAIL\033[0m\n");
            return 1;
        }
        printf("\033[1;32mOK\033[0m\n");
    }
    return 0;
}
