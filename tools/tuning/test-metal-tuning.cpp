#include "fa-vec.h"
#include "ggml-metal-tuning.h"

#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>

using namespace ggml_metal_tuning;

static int g_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        g_fail++;
    }
}

static void check_cfg(fa_vec_cfg_t got, int Q, int NE, const char * what) {
    if (got.Q != Q || got.NE != NE) {
        fprintf(stderr, "FAIL: %s: got {%d,%d}, want {%d,%d}\n", what, got.Q, got.NE, Q, NE);
        g_fail++;
    }
}

// A table small enough to reason about by hand: one exact bucket row and one domain default.
static const fa_vec_entry_t k_test_table[] = {
    { { 9, GGML_TYPE_F16, 128, 128, 2, 3 }, { 2, 1 } },
    { { 9, GGML_TYPE_F16, 128, 128, FA_VEC_NE11_DEFAULT, FA_VEC_DOMAIN_BATCH }, { 4, 1 } },
};

static void test_pick_in(void) {
    const size_t       n    = sizeof(k_test_table) / sizeof(k_test_table[0]);
    const fa_vec_cfg_t base = fa_vec_baseline_cfg(128, 128);

    check_cfg(base, 1, 1, "baseline cfg for dk=128");

    // short KV never reaches the table
    check_cfg(fa_vec_pick_in(k_test_table, n, 9, GGML_TYPE_F16, 128, 128, 512, 4), 1, 1, "short KV -> baseline");

    // exact bucket wins over the domain default
    check_cfg(fa_vec_pick_in(k_test_table, n, 9, GGML_TYPE_F16, 128, 128, 8192, 4), 2, 1, "exact bucket");

    // no exact row -> domain default
    check_cfg(fa_vec_pick_in(k_test_table, n, 9, GGML_TYPE_F16, 128, 128, 2048, 3), 4, 1, "domain default");

    // decode domain has no row here -> baseline
    check_cfg(fa_vec_pick_in(k_test_table, n, 9, GGML_TYPE_F16, 128, 128, 2048, 1), 1, 1, "decode -> baseline");

    // another family matches nothing
    check_cfg(fa_vec_pick_in(k_test_table, n, 7, GGML_TYPE_F16, 128, 128, 8192, 4), 1, 1, "other family -> baseline");

    // another dtype matches nothing
    check_cfg(fa_vec_pick_in(k_test_table, n, 9, GGML_TYPE_Q4_0, 128, 128, 8192, 4), 1, 1, "other dtype -> baseline");

    // an empty table always yields the baseline
    check_cfg(fa_vec_pick_in(nullptr, 0, 9, GGML_TYPE_F16, 128, 128, 8192, 4), 1, 1, "empty table -> baseline");
}

static void test_buckets(void) {
    // FA_VEC_NE11_BUCKETS = { 1024, 4096, 16384 }
    check(fa_vec_ne11_bucket(1023) == 0, "ne11 1023 -> bucket 0");
    check(fa_vec_ne11_bucket(1024) == 1, "ne11 1024 -> bucket 1");
    check(fa_vec_ne11_bucket(4095) == 1, "ne11 4095 -> bucket 1");
    check(fa_vec_ne11_bucket(4096) == 2, "ne11 4096 -> bucket 2");
    check(fa_vec_ne11_bucket(16383) == 2, "ne11 16383 -> bucket 2");
    check(fa_vec_ne11_bucket(16384) == 3, "ne11 16384 -> bucket 3");

    // FA_VEC_NE01_BUCKETS = { 2, 3, 4, 5 }
    check(fa_vec_ne01_bucket(1) == 0, "ne01 1 -> bucket 0");
    check(fa_vec_ne01_bucket(2) == 1, "ne01 2 -> bucket 1");
    check(fa_vec_ne01_bucket(5) == 4, "ne01 5 -> bucket 4");
    check(fa_vec_ne01_bucket(16) == 4, "ne01 16 -> bucket 4");
}

// Every (dk,dv) the tuner sweeps, plus (96,64) and (128,96), which the runtime supports
// but the grid does not cover. A table that drops a row here silently breaks the no-harm anchor.
static void test_baseline_ne(void) {
    struct { int dk, dv, ne; } cases[] = {
        {  32,  32, 4 }, {  64,  64, 2 }, {  96,  96, 4 }, {  96,  64, 4 },
        { 128, 128, 1 }, { 128,  96, 4 }, { 192, 192, 2 }, { 192, 128, 2 },
        { 256, 256, 1 }, { 320, 256, 2 }, { 512, 512, 1 }, { 576, 512, 2 },
    };

    for (const auto & c : cases) {
        if (fa_vec_baseline_ne(c.dk, c.dv) != c.ne) {
            fprintf(stderr, "FAIL: baseline_ne(%d,%d) = %d, want %d\n", c.dk, c.dv, fa_vec_baseline_ne(c.dk, c.dv),
                    c.ne);
            g_fail++;
        }
    }

    check(fa_vec_baseline_ne(777, 777) == 4, "unknown shape -> template default 4");
}

static std::string write_tmp(const char * name, const char * body) {
    const std::string path = (std::filesystem::temp_directory_path() / name).string();

    FILE * f = fopen(path.c_str(), "w");
    if (f == nullptr) {
        fprintf(stderr, "FAIL: cannot write %s\n", path.c_str());
        g_fail++;
        return path;
    }
    fputs(body, f);
    fclose(f);

    return path;
}

static const fa_point * find_point(const fa_log_device & d, ggml_type t, int dk, int dv, int ne11, int ne01) {
    for (const fa_point & p : d.pts) {
        if (p.type_kv == t && p.dk == dk && p.dv == dv && p.ne11 == ne11 && p.ne01 == ne01) {
            return &p;
        }
    }
    return nullptr;
}

static void test_parse_log(void) {
    // dk=32 has one legal NE (4), so fa_build_cands gives Q1NE4, Q2NE4, Q4NE4 in that order.
    const std::string a =
        write_tmp("test-metal-tuning-a.log",
                  "ggml_metal_device_init: GPU family: MTLGPUFamilyApple9  (1009)\n"
                  "device token: GGML_METAL_DEVICE_M4_PRO\n"
                  "### dtype=f16\n"
                  "# dtype=f16 dk=32 dv=32 ne11=2048 ne01=1:  Q1NE4=15.5*  Q2NE4=22.7  Q4NE4=33.8  => baseline\n"
                  "# DROP untrusted cell dk=32 dv=32 ne11=2048 ne01=2\n");

    // a second shard for the SAME device, plus a repeat of the first cell 2% off
    const std::string b =
        write_tmp("test-metal-tuning-b.log",
                  "ggml_metal_device_init: GPU family: MTLGPUFamilyApple9  (1009)\n"
                  "device token: GGML_METAL_DEVICE_M4_PRO\n"
                  "### dtype=q4_0\n"
                  "# dtype=q4_0 dk=32 dv=32 ne11=2048 ne01=1:  Q1NE4=20.0  Q2NE4=18.0*  Q4NE4=25.0  => Q2,NE4  1.11x\n"
                  "# dtype=f16 dk=32 dv=32 ne11=2048 ne01=1:  Q1NE4=15.8*  Q2NE4=23.1  Q4NE4=34.2  => baseline\n");

    std::vector<fa_log_device> devs;
    check(fa_parse_log(a.c_str(), devs), "parse shard a");
    check(fa_parse_log(b.c_str(), devs), "parse shard b");
    remove(a.c_str());
    remove(b.c_str());

    check(devs.size() == 1, "two shards of one device merge into one entry");
    if (devs.size() != 1) {
        return;
    }

    check(devs[0].token == "GGML_METAL_DEVICE_M4_PRO", "device token");
    check(devs[0].family == 9, "family read from MTLGPUFamilyApple9");
    check(devs[0].sources.size() == 2, "both shards recorded as sources");
    check(devs[0].n_dropped == 1, "DROP line counted");
    check(devs[0].pts.size() == 3, "three measurement lines before merge");

    fa_log_finalize(devs, 0.05);
    check(devs[0].pts.size() == 2, "the repeated f16 cell merged away");

    const fa_point * f16 = find_point(devs[0], GGML_TYPE_F16, 32, 32, 2048, 1);
    check(f16 != nullptr, "f16 cell survives");
    if (f16 != nullptr) {
        check(f16->t.size() == 3, "three candidates for dk=32");
        // median of {15.5, 15.8} == 15.65
        check(f16->t[0] > 15.64 && f16->t[0] < 15.66, "repeated measurement median");
    }

    const fa_point * q40 = find_point(devs[0], GGML_TYPE_Q4_0, 32, 32, 2048, 1);
    check(q40 != nullptr, "q4_0 cell survives");
    if (q40 != nullptr) {
        check(q40->t[1] > 17.99 && q40->t[1] < 18.01, "the starred best candidate parses without the star");
    }
}

// A point set where Q2NE4 beats the baseline everywhere by 20%: enough to clear both the
// no-harm rule and the aggregate gate, so emit must collapse it into one batch-domain row.
static void test_emit_rows(void) {
    std::vector<fa_point> pts;

    const int ne11_rep[] = { 2048, 3072, 8192, 32768 };
    const int ne01_rep[] = { 1, 2, 3, 4, 5, 6, 7, 8, 16 };

    for (int ne11 : ne11_rep) {
        for (int ne01 : ne01_rep) {
            // dk=32 candidates are Q1NE4, Q2NE4, Q4NE4; index 0 is the baseline
            std::vector<double> t = { 100.0, ne01 == 1 ? 120.0 : 80.0, 150.0 };
            pts.push_back({ GGML_TYPE_F16, 32, 32, ne11, ne01, t });
        }
    }

    const std::vector<std::string> rows = fa_emit_rows("9", GGML_TYPE_F16, pts, false);

    // decode (ne01==1) keeps the baseline and emits nothing; batch collapses to one row
    check(rows.size() == 1, "one collapsed batch-domain row");
    if (rows.size() == 1) {
        const bool ok = rows[0] == "    { { 9, GGML_TYPE_F16, 32, 32, -1, 1 }, { 2, 4 } },";
        if (!ok) {
            fprintf(stderr, "FAIL: emitted row was:\n%s\n", rows[0].c_str());
            g_fail++;
        }
    }

    // a point set where nothing beats the baseline emits nothing at all
    std::vector<fa_point> flat;
    for (int ne11 : ne11_rep) {
        for (int ne01 : ne01_rep) {
            std::vector<double> t = { 100.0, 110.0, 120.0 };
            flat.push_back({ GGML_TYPE_F16, 32, 32, ne11, ne01, t });
        }
    }
    check(fa_emit_rows("9", GGML_TYPE_F16, flat, false).empty(), "no winner -> no rows");

    // points of another dtype are ignored
    check(fa_emit_rows("9", GGML_TYPE_Q4_0, pts, false).empty(), "dtype filter");
}

int main(void) {
    test_buckets();
    test_baseline_ne();
    test_pick_in();
    test_parse_log();
    test_emit_rows();

    if (g_fail > 0) {
        fprintf(stderr, "\n%d check(s) failed\n", g_fail);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
