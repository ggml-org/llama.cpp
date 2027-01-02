#include "test-backend-ops/fa-vec-test.h"

#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <regex>
#include <vector>

using set_fa_vec_override_t   = void (*)(int, int);
using clear_fa_vec_override_t = void (*)(void);

struct fa_vec_override_guard {
    clear_fa_vec_override_t clear;
    ~fa_vec_override_guard() { clear(); }
};

static std::vector<int> fa_vec_legal_ne(int dk, int dv) {
    std::vector<int> r;
    for (int ne : {1, 2, 4}) {
        const int nl = 32 / ne;
        if ((dk/4) % nl == 0 && (dv/4) % nl == 0) {
            r.push_back(ne);
        }
    }
    return r;
}

static bool run_fa_vec_slice(ggml_backend_t backend, ggml_backend_t backend_cpu, const char * params_filter) {
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_ov   = (set_fa_vec_override_t)   ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_fa_vec_override");
    auto clear_ov = (clear_fa_vec_override_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_fa_vec_override");
    if (!set_ov || !clear_ov) {
        fprintf(stderr, "error: Metal FA vec override procs unavailable\n");
        return false;
    }

    std::regex params_filter_regex;
    if (params_filter != nullptr) { params_filter_regex = std::regex(params_filter); }

    struct shape_t { int dk, dv; };
    const shape_t   shapes[] = { { 128, 128 }, { 576, 512 } };
    const int       ne01_pts[] = { 1, 3 };
    const int       ne11_pts[] = { 512, 4097 };
    const ggml_type types[]    = { GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_BF16 };

    int n_run = 0;
    int n_fail = 0;
    for (auto s : shapes) {
        for (int ne : fa_vec_legal_ne(s.dk, s.dv)) {
            for (int Q : { 1, 2, 4 }) {
                for (ggml_type type_kv : types) {
                    for (bool sinks : { false, true }) {
                        for (int ne01 : ne01_pts) {
                            for (int ne11 : ne11_pts) {
                                const bool v_is_view_of_k = s.dk == 576;
                                test_flash_attn_ext tc(s.dk, s.dv, 4, { 1, 1 }, ne11, ne01,
                                                       true, sinks, 0.0f, 0.0f, GGML_PREC_F32,
                                                       type_kv, type_kv, { 0, 1, 2, 3 }, true, v_is_view_of_k);
                                if (params_filter != nullptr && !std::regex_search(tc.vars(), params_filter_regex)) { continue; }
                                if (n_run == 0) { printf("Running FA vec slice tests\n"); }

                                const auto st = [&]() {
                                    set_ov(Q, ne);
                                    fa_vec_override_guard guard{clear_ov};
                                    return tc.eval(backend, backend_cpu, "FLASH_ATTN_EXT", nullptr);
                                }();

                                if (st == test_status_t::FAIL) {
                                    printf("  FAIL fa_vec slice: dk=%d dv=%d Q=%d ne=%d type=%s ne01=%d ne11=%d sinks=%d\n",
                                           s.dk, s.dv, Q, ne, ggml_type_name(type_kv), ne01, ne11, (int) sinks);
                                    n_fail++;
                                }
                                n_run++;
                            }
                        }
                    }
                }
            }
        }
    }

    if (n_run > 0) { printf("  fa_vec (Q,NE) slice: %d cases run, %d failed\n", n_run, n_fail); }

    return n_fail == 0;
}

static void usage(const char * argv0) {
    printf("Usage: %s [-b <backend>] [-p <params regex>]\n", argv0);
}

int main(int argc, char ** argv) {
    const char * backend_filter = nullptr;
    const char * params_filter = nullptr;

    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "-b") == 0 && i + 1 < argc) {
            backend_filter = argv[++i];
        } else if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
            params_filter = argv[++i];
        } else {
            usage(argv[0]);
            return 1;
        }
    }

    ggml_backend_load_all();

    ggml_backend_ptr backend_cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, NULL));
    if (!backend_cpu) {
        fprintf(stderr, "error: failed to initialize CPU backend\n");
        return 1;
    }

    using ggml_backend_cpu_set_use_ref_t = void (*)(ggml_backend_t, bool);
    auto * cpu_reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu.get()));
    auto * set_use_ref = (ggml_backend_cpu_set_use_ref_t) ggml_backend_reg_get_proc_address(cpu_reg, "ggml_backend_cpu_set_use_ref");
    if (set_use_ref) {
        set_use_ref(backend_cpu.get(), true);
    }

    size_t n_ok = 0;
    size_t n_run = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (backend_filter != nullptr && strcmp(backend_filter, ggml_backend_dev_name(dev)) != 0) {
            continue;
        }

        auto * reg = ggml_backend_dev_backend_reg(dev);
        if (!ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_set_fa_vec_override") ||
            !ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_tuning_clear_fa_vec_override")) {
            continue;
        }

        ggml_backend_ptr backend(ggml_backend_dev_init(dev, NULL));
        if (!backend) {
            fprintf(stderr, "error: failed to initialize backend %s\n", ggml_backend_dev_name(dev));
            return 1;
        }

        ++n_run;
        const bool ok = run_fa_vec_slice(backend.get(), backend_cpu.get(), params_filter);
        printf("  %s: %s\n", ggml_backend_name(backend.get()), ok ? "OK" : "FAIL");
        if (ok) {
            ++n_ok;
        }
    }

    backend_cpu.reset();
    ggml_quantize_free();

    if (n_run == 0) {
        fprintf(stderr, "error: no Metal backend found\n");
        return 1;
    }

    return n_ok == n_run ? 0 : 1;
}
