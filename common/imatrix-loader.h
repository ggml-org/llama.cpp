#pragma once

#include <cstdint>
#include <map>
#include <string>
#include <vector>

inline constexpr const char * LLM_KV_IMATRIX_DATASETS    = "imatrix.datasets";
inline constexpr const char * LLM_KV_IMATRIX_CHUNK_COUNT = "imatrix.chunk_count";
inline constexpr const char * LLM_KV_IMATRIX_CHUNK_SIZE  = "imatrix.chunk_size";
inline constexpr const char * LLM_KV_IMATRIX_STATS_SCHEMA = "imatrix.stats_schema";
inline constexpr const char * LLM_KV_IMATRIX_N_LAYER_NEXTN = "imatrix.n_layer_nextn";

inline constexpr const char * LLM_KV_IMATRIX_PROBE_TENSORS     = "imatrix.probe.tensors";
inline constexpr const char * LLM_KV_IMATRIX_PROBE_TYPES       = "imatrix.probe.types";
inline constexpr const char * LLM_KV_IMATRIX_PROBE_DKL         = "imatrix.probe.dkl";
inline constexpr const char * LLM_KV_IMATRIX_PROBE_DKL_SE      = "imatrix.probe.dkl_se";
inline constexpr const char * LLM_KV_IMATRIX_PROBE_TOKENS      = "imatrix.probe.tokens";
inline constexpr const char * LLM_KV_IMATRIX_PROBE_CHUNK_SIZE  = "imatrix.probe.chunk_size";
inline constexpr const char * LLM_KV_IMATRIX_PROBE_CHUNK_COUNT = "imatrix.probe.chunk_count";
inline constexpr const char * LLM_KV_IMATRIX_PROBE_DATASET     = "imatrix.probe.dataset";

struct common_imatrix_entry {
    std::vector<float>   sums;
    std::vector<float>   activations;
    std::vector<int64_t> counts;
    std::vector<float>   stats;
};

struct common_imatrix_probe {
    std::string tensor;
    std::string type;
    double      dkl     = 0.0;  // the degrade-one delta-KL of the tensor
    double      dkl_se  = 0.0;  // dKL's standard error
    uint32_t    tokens  = 0;
};

struct common_imatrix {
    std::map<std::string, common_imatrix_entry> entries;
    std::vector<std::string> datasets;
    std::vector<std::string> stats_schema;
    int32_t chunk_count    = 0;
    int32_t chunk_size     = 0;
    int32_t n_layer_nextn  = 0;
    bool    is_legacy      = false;
    bool    has_metadata   = false;

    std::vector<common_imatrix_probe> probes;
    int32_t     probe_chunk_size  = 0;
    int32_t     probe_chunk_count = 0;
    std::string probe_dataset;
};

bool common_imatrix_load(const std::string & fname, common_imatrix & imatrix);
