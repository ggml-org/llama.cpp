#include "fa-vec.h"
#include "mma-rows.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct tuner_def {
    const char * name;
    bool (*run)(ggml_backend_t, ggml_backend_dev_t, const tuner_opts &);
    bool (*pool)(const std::vector<std::string> &, const tuner_opts &);
    bool (*evaluate)(const char *, const std::vector<std::string> &, const tuner_opts &);
};

static const tuner_def k_tuners[] = {
    { "fa-vec", tuner_fa_vec_run, tuner_fa_vec_pool, tuner_fa_vec_evaluate },
    { "mma-rows", tuner_mma_rows_run, nullptr, nullptr },
};

static void usage(const char * argv0) {
    printf("usage: %s <tuner> [options] [logs...]\n", argv0);
    printf("\n");
    printf("  offline kernel tuner for the Metal backend: sweeps a kernel's config grid and\n");
    printf("  prints pasteable table rows for the machine it runs on. never a pass/fail test.\n");
    printf("\n");
    printf("  tuners:\n");
    printf("    fa-vec            flash-attn vec (Q,NE) for ggml-metal-tuning.cpp\n");
    printf("    mma-rows          few-row MMA mat-mul row cap for ggml-metal-tuning.cpp\n");
    printf("\n");
    printf("  options:\n");
    printf("    -b <name>         backend device (default: first Metal device)\n");
    printf("    --dtype <list>    restrict dtypes (fa-vec: KV, mma-rows: src0), e.g. f16,q4_0 (default: all)\n");
    printf("    --dk <list>       restrict head sizes, e.g. 128,192 (default: all; fa-vec only)\n");
    printf("    --reps <n>        timed reps per candidate, odd for an exact median (default: 7)\n");
    printf("    --seed <n>        RNG seed; per-cell seeds mix it with the shape (default: 1234)\n");
    printf("    --no-cooldown     do not pause/re-measure on thermal drift, only warn\n");
    printf("    --cool-drift <f>  anchor drift that triggers a cooldown (default: 0.10)\n");
    printf("    --cool-eps <f>    anchor tolerance to consider the GPU cool again (default: 0.03)\n");
    printf("    --cool-max-wait <s> give up cooling a cell after this many seconds (default: 120)\n");
    printf("    --cool-max-retry <n> re-measure rounds per cell before giving up (default: 2)\n");
    printf("    --pool            re-emit the table from the given sweep logs, pooled per GPU family\n");
    printf("    --evaluate <file> score a table (--pool output or ggml-metal-tuning.cpp) over the given\n");
    printf("                      sweep logs\n");
    printf("    --family <n>      with --pool or --evaluate, only Apple<n> (default: every family found)\n");
    printf("\n");
    printf("  the table goes to stdout, all diagnostics to stderr:\n");
    printf("    %s fa-vec > rows.txt 2> sweep.log\n", argv0);
}

int main(int argc, char ** argv) {
    const char * tuner = nullptr;
    const char * bname = nullptr;
    const char * table = nullptr;
    bool         pool  = false;
    tuner_opts   opts;

    std::vector<std::string> logs;

    for (int i = 1; i < argc; i++) {
        const char * a = argv[i];
        if (strcmp(a, "-h") == 0 || strcmp(a, "--help") == 0) {
            usage(argv[0]);
            return 0;
        } else if (strcmp(a, "-b") == 0 && i + 1 < argc) {
            bname = argv[++i];
        } else if (strcmp(a, "--dtype") == 0 && i + 1 < argc) {
            opts.dtype_filter = argv[++i];
        } else if (strcmp(a, "--dk") == 0 && i + 1 < argc) {
            opts.dk_filter = argv[++i];
        } else if (strcmp(a, "--reps") == 0 && i + 1 < argc) {
            opts.reps = atoi(argv[++i]);
        } else if (strcmp(a, "--seed") == 0 && i + 1 < argc) {
            opts.seed = (unsigned) strtoul(argv[++i], nullptr, 10);
        } else if (strcmp(a, "--no-cooldown") == 0) {
            opts.cooldown = false;
        } else if (strcmp(a, "--cool-drift") == 0 && i + 1 < argc) {
            opts.cool_drift = atof(argv[++i]);
        } else if (strcmp(a, "--cool-eps") == 0 && i + 1 < argc) {
            opts.cool_eps = atof(argv[++i]);
        } else if (strcmp(a, "--cool-max-wait") == 0 && i + 1 < argc) {
            opts.cool_max_wait = atoi(argv[++i]);
        } else if (strcmp(a, "--cool-max-retry") == 0 && i + 1 < argc) {
            opts.cool_max_retry = atoi(argv[++i]);
        } else if (strcmp(a, "--pool") == 0) {
            pool = true;
        } else if (strcmp(a, "--evaluate") == 0 && i + 1 < argc) {
            table = argv[++i];
        } else if (strcmp(a, "--family") == 0 && i + 1 < argc) {
            opts.family_filter = atoi(argv[++i]);
        } else if (a[0] != '-' && tuner == nullptr) {
            tuner = a;
        } else if (a[0] != '-') {
            logs.push_back(a);
        } else {
            fprintf(stderr, "error: unrecognized or incomplete argument: %s\n\n", a);
            usage(argv[0]);
            return 1;
        }
    }

    if (tuner == nullptr) {
        usage(argv[0]);
        return 1;
    }
    if (opts.reps < 1) {
        fprintf(stderr, "error: --reps must be >= 1\n");
        return 1;
    }

    const tuner_def * t = nullptr;
    for (const auto & cand : k_tuners) {
        if (strcmp(tuner, cand.name) == 0) {
            t = &cand;
            break;
        }
    }
    if (t == nullptr) {
        fprintf(stderr, "error: unknown tuner: %s\n\n", tuner);
        usage(argv[0]);
        return 1;
    }

    if (pool || table != nullptr) {
        if (logs.empty()) {
            fprintf(stderr, "error: %s needs at least one sweep log\n", table ? "--evaluate" : "--pool");
            return 1;
        }
        if (table ? t->evaluate == nullptr : t->pool == nullptr) {
            fprintf(stderr, "error: the %s tuner does not support %s\n", t->name, table ? "--evaluate" : "--pool");
            return 1;
        }

        return (table ? t->evaluate(table, logs, opts) : t->pool(logs, opts)) ? 0 : 1;
    }

    if (!logs.empty()) {
        fprintf(stderr, "error: unexpected argument: %s (only --pool and --evaluate read logs)\n\n", logs[0].c_str());
        usage(argv[0]);
        return 1;
    }

    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (bname) {
            if (strcmp(ggml_backend_dev_name(d), bname) == 0) {
                dev = d;
                break;
            }
        } else if (strncmp(ggml_backend_dev_name(d), "MTL", 3) == 0) {
            dev = d;
            break;
        }
    }

    if (dev == nullptr) {
        fprintf(stderr, "error: no %s device found\n", bname ? bname : "Metal");
        return 1;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        fprintf(stderr, "error: failed to init backend %s\n", ggml_backend_dev_name(dev));
        return 1;
    }

    fprintf(stderr, "device: %s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    const bool ok = t->run(backend, dev, opts);

    ggml_backend_free(backend);
    ggml_quantize_free();

    return ok ? 0 : 1;
}
