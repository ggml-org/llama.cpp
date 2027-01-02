#pragma once

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <iterator>
#include <vector>

namespace ggml_metal_tuning {

// FA vec selection buckets. ne01 (query rows) splits decode (==1) from batch (>=2), the
// batch side refined into {2,3,4,5}: Q>1 reuses one K/V load across rows, so it only pays
// off once ne01 aligns with Q. ne11 (KV length) is bucketed too, as the Q>1 crossover is
// head-size dependent (small dk crosses late, large dk wins even at short KV).
constexpr int FA_VEC_NE11_BUCKETS[] = { 1024, 4096, 16384 };
constexpr int FA_VEC_NE01_BUCKETS[] = { 2, 3, 4, 5 };

inline int fa_vec_ne11_bucket(int64_t ne11) {
    for (int i = 0; i < (int) std::size(FA_VEC_NE11_BUCKETS); ++i) {
        if (ne11 < FA_VEC_NE11_BUCKETS[i]) {
            return i;
        }
    }
    return (int) std::size(FA_VEC_NE11_BUCKETS);
}

inline int fa_vec_ne01_bucket(int64_t ne01) {
    for (int i = 0; i < (int) std::size(FA_VEC_NE01_BUCKETS); ++i) {
        if (ne01 < FA_VEC_NE01_BUCKETS[i]) {
            return i;
        }
    }
    return (int) std::size(FA_VEC_NE01_BUCKETS);
}

// Tuned table has two row kinds. Exact rows key a (ne11_b, ne01_b) bucket. Default rows
// collapse ne11 over one ne01 domain: ne11_b == FA_VEC_NE11_DEFAULT and ne01_b holds the
// domain. fa_vec_pick tries exact bucket -> domain default -> baseline; short KV
// (ne11 < FA_VEC_NE11_BUCKETS[0]) always uses baseline.
constexpr int8_t FA_VEC_NE11_DEFAULT  = -1;
constexpr int8_t FA_VEC_DOMAIN_DECODE = 0;  // ne01 == 1
constexpr int8_t FA_VEC_DOMAIN_BATCH  = 1;  // ne01 >= 2

struct fa_vec_key_t {
    int8_t  family;
    int8_t  dtype;
    int16_t dk;
    int16_t dv;
    int8_t  ne11_b;
    int8_t  ne01_b;
};

static_assert(sizeof(fa_vec_key_t) == 8, "fa_vec_key_t must be tightly packed for memcmp");

struct fa_vec_cfg_t {
    int8_t Q;
    int8_t NE;
};

struct fa_vec_entry_t {
    fa_vec_key_t key;
    fa_vec_cfg_t cfg;
};

// NE baked into each (dk,dv) baseline instantiation in kernels/fa_vec_*.metal.
// Hand-maintained mirror; keep in sync with those instantiations.
// The Metal test slice covers every legal config for dk=128 and dk=576.
inline int fa_vec_baseline_ne(int dk, int dv) {
    struct baseline_t {
        int16_t dk;
        int16_t dv;
        int8_t  ne;
    };

    constexpr baseline_t k_baseline[] = {
        {  32,  32, 4 }, {  64,  64, 2 }, {  96,  96, 4 }, {  96,  64, 4 },
        { 128, 128, 1 }, { 128,  96, 4 }, { 192, 192, 2 }, { 192, 128, 2 },
        { 256, 256, 1 }, { 320, 256, 2 }, { 512, 512, 1 }, { 576, 512, 2 },
    };

    for (const baseline_t & e : k_baseline) {
        if (e.dk == dk && e.dv == dv) {
            return e.ne;
        }
    }

    return 4;  // template default
}

inline fa_vec_cfg_t fa_vec_baseline_cfg(int dk, int dv) {
    return { 1, (int8_t) fa_vec_baseline_ne(dk, dv) };
}

// legal NE values for a (dk,dv): NL = 32/NE, require (dk/4)%NL==0 && (dv/4)%NL==0.
// test-backend-ops has its own copy; keep the two in sync.
inline std::vector<int> fa_vec_legal_ne(int dk, int dv) {
    std::vector<int> r;
    for (int ne : { 1, 2, 4 }) {
        const int nl = 32 / ne;
        if ((dk / 4) % nl == 0 && (dv / 4) % nl == 0) {
            r.push_back(ne);
        }
    }
    return r;
}

inline const fa_vec_cfg_t * fa_vec_find(const fa_vec_entry_t * tbl, size_t n, const fa_vec_key_t & k) {
    for (size_t i = 0; i < n; ++i) {
        if (memcmp(&tbl[i].key, &k, sizeof(k)) == 0) {
            return &tbl[i].cfg;
        }
    }
    return nullptr;
}

// fa_vec_pick over any table and without the override, so the offline tuner can replay a
// candidate table through the same lookup the runtime uses.
inline fa_vec_cfg_t fa_vec_pick_in(const fa_vec_entry_t * tbl,
                                   size_t                 n,
                                   int                    gpu_family,
                                   int                    dtype,
                                   int                    dk,
                                   int                    dv,
                                   int64_t                ne11,
                                   int64_t                ne01) {
    const fa_vec_cfg_t baseline = fa_vec_baseline_cfg(dk, dv);

    const int ne11_b = fa_vec_ne11_bucket(ne11);
    if (ne11_b == 0) {
        return baseline;  // short KV: attention is a small slice of the step, left to baseline
    }

    const int ne01_b = fa_vec_ne01_bucket(ne01);

    fa_vec_key_t k{};
    k.family = (int8_t) gpu_family;
    k.dtype  = (int8_t) dtype;
    k.dk     = (int16_t) dk;
    k.dv     = (int16_t) dv;
    k.ne11_b = (int8_t) ne11_b;
    k.ne01_b = (int8_t) ne01_b;

    // exact bucket, then the ne01 domain default (ne11 collapsed)
    if (auto * c = fa_vec_find(tbl, n, k)) {
        return *c;
    }
    k.ne11_b = FA_VEC_NE11_DEFAULT;
    k.ne01_b = (ne01_b == 0) ? FA_VEC_DOMAIN_DECODE : FA_VEC_DOMAIN_BATCH;
    if (auto * c = fa_vec_find(tbl, n, k)) {
        return *c;
    }

    return baseline;
}

// test/tune-only override; when set, fa_vec_pick returns it directly.
void fa_vec_set_override(fa_vec_cfg_t cfg);
void fa_vec_clear_override();

// Keyed by Apple GPU family; an untuned family matches no row and gets the baseline.
fa_vec_cfg_t fa_vec_pick(int gpu_family, int dtype, int dk, int dv, int64_t ne11, int64_t ne01);

// Few-row MMA src1 row cap: the built-in default, and the one value a tuned row can raise it to.
constexpr int MMA_ROWS_MAX_DEFAULT = 16;
constexpr int MMA_ROWS_MAX_TUNED   = 32;

// Most src1 rows of the few-row MMA mat-mul kernels, keyed by device id (enum ggml_metal_device_id) and src0 type.
// An untuned pair gets 0: keep the built-in default.
int mma_rows_max_pick(int device_id, ggml_type type);

// The largest mma_rows_max_pick value for a src0 type on any device, 0 if no device is tuned for it.
int mma_rows_max_any(ggml_type type);

// test/tune-only override; when set, mma_rows_max_pick and mma_rows_max_any return it for every device and type.
void mma_rows_set_override(int rows_max);
void mma_rows_clear_override();

}  // namespace ggml_metal_tuning
