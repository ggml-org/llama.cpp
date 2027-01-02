#include "imatrix-loader.h"
#include "common.h"
#include "log.h"
#include "gguf.h"

#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>

static bool common_imatrix_load_legacy(const std::string & fname, common_imatrix & imatrix) {
    std::ifstream in(fname, std::ios::binary);
    if (!in) {
        LOG_ERR("%s: failed to open %s\n", __func__, fname.c_str());
        return false;
    }

    in.seekg(0, std::ios::end);
    const std::streamoff file_size = in.tellg();
    if (in.fail() || file_size < 0) {
        LOG_ERR("%s: failed to determine size of %s\n", __func__, fname.c_str());
        return false;
    }
    in.seekg(0, std::ios::beg);
    if (in.fail()) {
        LOG_ERR("%s: failed to seek %s\n", __func__, fname.c_str());
        return false;
    }

    auto remaining_bytes = [&]() -> uint64_t {
        const std::streamoff pos = in.tellg();
        if (pos < 0 || pos > file_size) {
            return 0;
        }
        return (uint64_t) (file_size - pos);
    };

    int32_t n_entries = 0;
    in.read((char *) &n_entries, sizeof(n_entries));
    if (in.fail() || n_entries < 1) {
        LOG_ERR("%s: no data in file %s\n", __func__, fname.c_str());
        return false;
    }

    for (int32_t i = 0; i < n_entries; ++i) {
        int32_t len = 0;
        in.read((char *) &len, sizeof(len));
        if (in.fail() || len < 1 || (uint64_t) len > remaining_bytes()) {
            LOG_ERR("%s: failed reading name length for entry %d from %s\n", __func__, i + 1, fname.c_str());
            return false;
        }
        std::vector<char> name_as_vec((size_t) len + 1);
        in.read((char *) name_as_vec.data(), len);
        if (in.fail()) {
            LOG_ERR("%s: failed reading name for entry %d from %s\n", __func__, i + 1, fname.c_str());
            return false;
        }
        name_as_vec[(size_t) len] = 0;
        std::string name{ name_as_vec.data() };

        int32_t ncall = 0;
        in.read((char *) &ncall, sizeof(ncall));
        int32_t nval = 0;
        in.read((char *) &nval, sizeof(nval));
        const uint64_t nval_bytes = (uint64_t) nval * sizeof(float);
        if (in.fail() || nval < 1 ||
            (uint64_t) nval > (uint64_t) std::numeric_limits<size_t>::max() ||
            nval_bytes > (uint64_t) std::numeric_limits<std::streamsize>::max() ||
            nval_bytes > remaining_bytes()) {
            LOG_ERR("%s: failed reading number of values for entry %d\n", __func__, i);
            return false;
        }

        auto & e = imatrix.entries[std::move(name)];
        e.sums.resize((size_t) nval);
        in.read((char *) e.sums.data(), (std::streamsize) nval_bytes);
        if (in.fail()) {
            LOG_ERR("%s: failed reading data for entry %d\n", __func__, i);
            return false;
        }

        e.counts.resize(1);
        e.counts[0] = ncall;
    }

    // the trailing data (chunk count + dataset name) is optional
    if (in.peek() != EOF) {
        int32_t n_calls = 0;
        in.read((char *) &n_calls, sizeof(n_calls));
        if (!in.fail()) {
            imatrix.chunk_count = n_calls;

            int32_t len = 0;
            in.read((char *) &len, sizeof(len));
            if (!in.fail() && len > 0 && (uint64_t) len <= remaining_bytes()) {
                std::vector<char> dataset((size_t) len + 1, 0);
                in.read(dataset.data(), len);
                if (!in.fail()) {
                    imatrix.datasets.push_back(dataset.data());
                }
            }
        }
    }

    imatrix.chunk_size = 0;
    imatrix.is_legacy  = true;

    return true;
}

static bool common_imatrix_load_probes(const struct gguf_context * ctx_gguf, const std::string & fname, common_imatrix & imatrix) {
    const struct {
        const char *   key;
        enum gguf_type type;
    } arrays[] = {
        { LLM_KV_IMATRIX_PROBE_TENSORS, GGUF_TYPE_STRING  },
        { LLM_KV_IMATRIX_PROBE_TYPES,   GGUF_TYPE_STRING  },
        { LLM_KV_IMATRIX_PROBE_DKL,     GGUF_TYPE_FLOAT64 },
        { LLM_KV_IMATRIX_PROBE_DKL_SE,  GGUF_TYPE_FLOAT64 },
        { LLM_KV_IMATRIX_PROBE_TOKENS,  GGUF_TYPE_UINT32  },
    };

    int64_t ids[std::size(arrays)];
    int n_found = 0;
    for (size_t i = 0; i < std::size(arrays); ++i) {
        ids[i] = gguf_find_key(ctx_gguf, arrays[i].key);
        n_found += ids[i] != -1;
    }

    if (n_found == 0) { return true; }

    for (size_t i = 0; i < std::size(arrays); ++i) {
        if (ids[i] == -1 || gguf_get_kv_type(ctx_gguf, ids[i]) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx_gguf, ids[i]) != arrays[i].type) {
            LOG_ERR("%s: %s in %s is missing or is the wrong type\n", __func__, arrays[i].key, fname.c_str());
            return false;
        }
    }

    const size_t n = gguf_get_arr_n(ctx_gguf, ids[0]);
    for (size_t i = 1; i < std::size(arrays); ++i) {
        if (gguf_get_arr_n(ctx_gguf, ids[i]) != n) {
            LOG_ERR("%s: %s in %s has %zu rows, %s has %zu\n", __func__, arrays[i].key, fname.c_str(), gguf_get_arr_n(ctx_gguf, ids[i]), arrays[0].key, n);
            return false;
        }
    }

    const auto * dkl    = (const double *)   gguf_get_arr_data(ctx_gguf, ids[2]);
    const auto * dkl_se = (const double *)   gguf_get_arr_data(ctx_gguf, ids[3]);
    const auto * tokens = (const uint32_t *) gguf_get_arr_data(ctx_gguf, ids[4]);
    imatrix.probes.resize(n);
    for (size_t i = 0; i < n; ++i) {
        auto & p = imatrix.probes[i];
        p.tensor = gguf_get_arr_str(ctx_gguf, ids[0], i);
        p.type   = gguf_get_arr_str(ctx_gguf, ids[1], i);
        p.dkl    = dkl[i];
        p.dkl_se = dkl_se[i];
        p.tokens = tokens[i];
    }

    const struct {
        const char *   key;
        enum gguf_type type;
    } scalars[] = {
        { LLM_KV_IMATRIX_PROBE_CHUNK_SIZE,  GGUF_TYPE_UINT32 },
        { LLM_KV_IMATRIX_PROBE_CHUNK_COUNT, GGUF_TYPE_UINT32 },
        { LLM_KV_IMATRIX_PROBE_DATASET,     GGUF_TYPE_STRING },
    };

    for (const auto & s : scalars) {
        const int64_t id = gguf_find_key(ctx_gguf, s.key);
        if (id != -1 && gguf_get_kv_type(ctx_gguf, id) != s.type) {
            LOG_ERR("%s: %s in %s is the wrong type\n", __func__, s.key, fname.c_str());
            return false;
        }
    }

    const int64_t chunk_size_id  = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_PROBE_CHUNK_SIZE);
    const int64_t chunk_count_id = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_PROBE_CHUNK_COUNT);
    const int64_t dataset_id     = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_PROBE_DATASET);
    imatrix.probe_chunk_size  = chunk_size_id  != -1 ? gguf_get_val_u32(ctx_gguf, chunk_size_id)  : 0;
    imatrix.probe_chunk_count = chunk_count_id != -1 ? gguf_get_val_u32(ctx_gguf, chunk_count_id) : 0;
    imatrix.probe_dataset     = dataset_id     != -1 ? gguf_get_val_str(ctx_gguf, dataset_id)     : "";

    return true;
}

bool common_imatrix_load(const std::string & fname, common_imatrix & imatrix) {
    struct ggml_context * ctx = nullptr;
    struct gguf_init_params meta_gguf_params = {
        /* .no_alloc = */ false,
        /* .ctx      = */ &ctx,
    };
    struct gguf_context * ctx_gguf = gguf_init_from_file(fname.c_str(), meta_gguf_params);
    if (!ctx_gguf) {
        return common_imatrix_load_legacy(fname, imatrix);
    }

    const int64_t n_entries = gguf_get_n_tensors(ctx_gguf);
    if (n_entries < 1) {
        LOG_ERR("%s: no data in file %s\n", __func__, fname.c_str());
        gguf_free(ctx_gguf);
        ggml_free(ctx);
        return false;
    }

    const int64_t datasets_key    = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_DATASETS);
    const int64_t chunk_count_key = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_CHUNK_COUNT);
    const int64_t chunk_size_key  = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_CHUNK_SIZE);
    const int64_t nextn_key       = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_N_LAYER_NEXTN);

    const struct {
        int64_t      id;
        const char * key;
    } u32_keys[] = {
        { chunk_count_key, LLM_KV_IMATRIX_CHUNK_COUNT   },
        { chunk_size_key,  LLM_KV_IMATRIX_CHUNK_SIZE    },
        { nextn_key,       LLM_KV_IMATRIX_N_LAYER_NEXTN },
    };
    for (const auto & k : u32_keys) {
        if (k.id != -1 && gguf_get_kv_type(ctx_gguf, k.id) != GGUF_TYPE_UINT32) {
            LOG_ERR("%s: %s in %s is the wrong type\n", __func__, k.key, fname.c_str());
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            return false;
        }
    }

    if (datasets_key != -1 && gguf_get_kv_type(ctx_gguf, datasets_key) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(ctx_gguf, datasets_key) == GGUF_TYPE_STRING) {
        const int64_t n = gguf_get_arr_n(ctx_gguf, datasets_key);
        imatrix.datasets.reserve(imatrix.datasets.size() + n);
        for (int64_t i = 0; i < n; ++i) {
            imatrix.datasets.push_back(gguf_get_arr_str(ctx_gguf, datasets_key, i));
        }
    }

    imatrix.has_metadata  = datasets_key != -1 && chunk_count_key != -1 && chunk_size_key != -1;
    imatrix.chunk_count   = chunk_count_key != -1 ? gguf_get_val_u32(ctx_gguf, chunk_count_key) : 0;
    imatrix.chunk_size    = chunk_size_key  != -1 ? gguf_get_val_u32(ctx_gguf, chunk_size_key) : 0;
    imatrix.n_layer_nextn = nextn_key       != -1 ? gguf_get_val_u32(ctx_gguf, nextn_key) : 0;

    const int64_t schema_idx = gguf_find_key(ctx_gguf, LLM_KV_IMATRIX_STATS_SCHEMA);
    if (schema_idx != -1 && gguf_get_kv_type(ctx_gguf, schema_idx) == GGUF_TYPE_ARRAY &&
        gguf_get_arr_type(ctx_gguf, schema_idx) == GGUF_TYPE_STRING) {
        const int64_t n_schema = gguf_get_arr_n(ctx_gguf, schema_idx);
        imatrix.stats_schema.resize(n_schema);
        for (int64_t i = 0; i < n_schema; ++i) { imatrix.stats_schema[i] = gguf_get_arr_str(ctx_gguf, schema_idx, i); }
    } else {
        if (schema_idx != -1) {
            LOG_WRN("%s: %s in %s is not an array of strings, using the default order\n", __func__, LLM_KV_IMATRIX_STATS_SCHEMA, fname.c_str());
        }

        imatrix.stats_schema = {
            "sum_sq", "mean", "elements", "std_deviation", "skewness", "kurtosis", "gain", "h_norm", "l2_dist", "cossim", "pearson", "covariance",
        };
    }

    if (!common_imatrix_load_probes(ctx_gguf, fname, imatrix)) {
        gguf_free(ctx_gguf);
        ggml_free(ctx);
        return false;
    }

    const std::string in_sum_suffix{ ".in_sum" };
    const std::string in_sum2_suffix{ ".in_sum2" };
    const std::string counts_suffix{ ".counts" };
    const std::string stats_suffix{ ".stats" };

    struct sum_tensors {
        struct ggml_tensor * in_sum  = nullptr;
        struct ggml_tensor * in_sum2 = nullptr;
        struct ggml_tensor * counts  = nullptr;
        struct ggml_tensor * stats   = nullptr;
    };

    std::map<std::string, sum_tensors> sums_counts_for;
    for (struct ggml_tensor * cur = ggml_get_first_tensor(ctx); cur; cur = ggml_get_next_tensor(ctx, cur)) {
        std::string name = cur->name;
        if (name.empty()) { continue; }

        if (string_remove_suffix(name, in_sum_suffix)) {
            sums_counts_for[std::move(name)].in_sum = cur;
        } else if (string_remove_suffix(name, in_sum2_suffix)) {
            sums_counts_for[std::move(name)].in_sum2 = cur;
        } else if (string_remove_suffix(name, counts_suffix)) {
            sums_counts_for[std::move(name)].counts = cur;
        } else if (string_remove_suffix(name, stats_suffix)) {
            sums_counts_for[std::move(name)].stats = cur;
        }
    }

    for (const auto & sc : sums_counts_for) {
        const std::string &        name    = sc.first;
        const struct ggml_tensor * in_sum  = sc.second.in_sum;
        const struct ggml_tensor * in_sum2 = sc.second.in_sum2;
        const struct ggml_tensor * counts  = sc.second.counts;
        const struct ggml_tensor * stats   = sc.second.stats;

        if (!in_sum2 || !counts || (in_sum != nullptr && ggml_nelements(in_sum) != ggml_nelements(in_sum2))) {
            LOG_ERR("%s: mismatched sums and counts for %s\n", __func__, name.c_str());
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            return false;
        }

        if (in_sum2->type != GGML_TYPE_F32 || counts->type != GGML_TYPE_F32 ||
            (in_sum != nullptr && in_sum->type != GGML_TYPE_F32)) {
            LOG_ERR("%s: sums and counts for %s must be F32\n", __func__, name.c_str());
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            return false;
        }

        const int64_t nval    = ggml_nelements(in_sum2);
        const int64_t ncounts = ggml_nelements(counts);
        if (nval < 1 || ncounts < 1 || nval % ncounts != 0) {
            LOG_ERR("%s: invalid sums or counts dimensions for %s (%lld, %lld)\n",
                __func__, name.c_str(), (long long) nval, (long long) ncounts);
            gguf_free(ctx_gguf);
            ggml_free(ctx);
            return false;
        }

        auto & e = imatrix.entries[name];

        e.sums.resize(nval);
        for (int64_t j = 0; j < nval; ++j) {
            e.sums[j] = ((const float *) in_sum2->data)[j];
        }

        e.counts.resize(ncounts);
        for (int64_t j = 0; j < ncounts; ++j) {
            e.counts[j] = std::lround(((const float *) counts->data)[j]);
        }

        if (in_sum && ggml_nelements(in_sum) == nval) {
            e.activations.resize(nval);
            for (int64_t j = 0; j < nval; ++j) {
                e.activations[j] = ((const float *) in_sum->data)[j];
            }
        }

        if (stats && stats->type == GGML_TYPE_F32) {
            const int64_t n_stats = ggml_nelements(stats);
            e.stats.resize(n_stats);
            for (int64_t j = 0; j < n_stats; ++j) { e.stats[j] = ((const float *) stats->data)[j]; }
        }
    }

    gguf_free(ctx_gguf);
    ggml_free(ctx);
    return true;
}
