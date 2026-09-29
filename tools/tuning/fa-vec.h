#pragma once

#include "ggml-backend.h"
#include "ggml.h"

#include <string>
#include <vector>

struct tuner_opts {
    const char * dtype_filter   = nullptr;  // comma-separated, e.g. "f16,q4_0"; null = all
    const char * dk_filter      = nullptr;  // comma-separated dk values, e.g. "128,192"; null = all
    int          reps           = 7;
    unsigned     seed           = 1234;
    bool         cooldown       = true;
    double       cool_drift     = 0.10;
    double       cool_eps       = 0.03;
    int          cool_max_wait  = 120;
    int          cool_max_retry = 2;
    int          family_filter  = 0;  // Apple GPU family for --pool / --evaluate; 0 = all
};

struct fa_cand {
    int Q, NE;
};

// t holds absolute times in fa_build_cands order; 0.0 means not measured
struct fa_point {
    ggml_type           type_kv;
    int                 dk, dv, ne11, ne01;
    std::vector<double> t;
};

// Returns false only when the required Metal proc bridges are unavailable.
bool tuner_fa_vec_run(ggml_backend_t backend, ggml_backend_dev_t dev, const tuner_opts & opts);

// Table rows for one dtype from measured points, shared by the sweep, --pool and --evaluate.
// row_tag is the first column: the SKU token in a sweep, the family number when pooling.
std::vector<std::string> fa_emit_rows(const char *                  row_tag,
                                      ggml_type                     type_kv,
                                      const std::vector<fa_point> & pts,
                                      bool                          verbose);

// One device's measurements, read back from the stderr of one or more of its sweeps.
struct fa_log_device {
    std::string              token;       // GGML_METAL_DEVICE_*
    int                      family = 0;  // N from MTLGPUFamilyAppleN
    std::vector<std::string> sources;
    std::vector<fa_point>    pts;
    int                      n_dropped = 0;
};

// Appends into devs, merging by device token. Returns false on an unreadable file or on
// measurements before the 'device token:' line.
bool fa_parse_log(const char * path, std::vector<fa_log_device> & devs);

// Median-merges cells measured more than once and warns where the repeats disagree by more
// than dup_tol. Call once after the last fa_parse_log.
void fa_log_finalize(std::vector<fa_log_device> & devs, double dup_tol);

// Re-emit the table from sweep logs, pooling the devices of each Apple GPU family.
bool tuner_fa_vec_pool(const std::vector<std::string> & logs, const tuner_opts & opts);

// Score a table over sweep logs against per-device tables built by the same criteria.
bool tuner_fa_vec_evaluate(const char * table_path, const std::vector<std::string> & logs, const tuner_opts & opts);
