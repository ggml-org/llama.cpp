#pragma once

#include "llama.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

constexpr size_t   MONGRELKV_HEADER_BYTES      = 20u;
constexpr size_t   MONGRELKV_V1_DESC_BYTES     = 22u;
constexpr size_t   MONGRELKV_V2_DESC_BYTES     = 24u;
constexpr size_t   MONGRELKV_MAX_BLOB_BYTES    = 256u * 1024u * 1024u;
constexpr size_t   MONGRELKV_MAX_DECODED_BYTES = 512u * 1024u * 1024u;
constexpr size_t   MONGRELKV_MAX_LAYERS        = 64u;
constexpr uint32_t MONGRELKV_MAX_HEAD_DIM      = 2048u;
constexpr size_t   MONGRELKV_MAX_HANDLE_LEN    = 128u;
constexpr size_t   MONGRELKV_MAX_TENANT_LEN    = 128u;
constexpr size_t   MONGRELKV_DEFAULT_CACHE_BYTES   = 512u * 1024u * 1024u;
constexpr size_t   MONGRELKV_DEFAULT_CACHE_ENTRIES = 128u;
constexpr size_t   MONGRELKV_MAX_CACHE_BYTES       =
        sizeof(size_t) >= 8 ? (size_t) (16ULL * 1024ULL * 1024ULL * 1024ULL)
                            : (size_t) (1024ULL * 1024ULL * 1024ULL);

enum mongrelkv_scope : uint8_t {
    MONGRELKV_SCOPE_FULL_0_23     = 0,
    MONGRELKV_SCOPE_TOP_17_23     = 1,
    MONGRELKV_SCOPE_DONOR_22_23   = 2,
    MONGRELKV_SCOPE_DONOR_23_ONLY = 3,
    MONGRELKV_SCOPE_FA_5_11_17_23 = 4,
    MONGRELKV_SCOPE_FA_PLUS_22    = 5,
    MONGRELKV_SCOPE_FA_PLUS_TOP17 = 6,
    MONGRELKV_SCOPE_TOP_11_23     = 7,
};

enum mongrelkv_quant : uint8_t {
    MONGRELKV_QUANT_BF16     = 1,
    MONGRELKV_QUANT_INT8_G32 = 2,
    MONGRELKV_QUANT_INT4_G32 = 3,
};

struct mongrelkv_layer_view {
    uint16_t        layer_id     = 0;
    uint16_t        head_dim     = 0;
    bool            is_global    = false;
    mongrelkv_quant quant        = MONGRELKV_QUANT_BF16;
    uint8_t         group_size   = 0;
    const uint8_t * k_data       = nullptr;
    size_t          k_len        = 0;
    const uint8_t * v_data       = nullptr;
    size_t          v_len        = 0;
    const uint8_t * k_scales_f16 = nullptr;
    size_t          k_scales_len = 0;
    const uint8_t * v_scales_f16 = nullptr;
    size_t          v_scales_len = 0;
};

struct mongrelkv_parsed {
    uint16_t        version     = 0;
    bool            is_mixed_v2 = false;
    uint8_t         scope_id    = 0;
    mongrelkv_quant page_quant  = MONGRELKV_QUANT_BF16;
    uint16_t        group_size  = 0;
    uint16_t        n_kv_heads  = 0;
    uint32_t        n_tokens    = 0;
    uint16_t        n_layers    = 0;
    std::vector<mongrelkv_layer_view> layers;
};

struct mongrelkv_layer_encode_input {
    uint16_t        layer_id  = 0;
    uint16_t        head_dim  = 0;
    mongrelkv_quant quant     = MONGRELKV_QUANT_INT4_G32;
    const float *   k_f32     = nullptr;
    const float *   v_f32     = nullptr;
};

struct mongrelkv_stored_page {
    std::string          tenant_id;
    std::string          handle;
    std::string          sha256;
    std::vector<uint8_t> blob;
    std::shared_ptr<void> inline_lease; // optional RAII in-flight byte lease for inline mongrel_kv_v2_b64 pages
    uint8_t              scope_id    = 0;
    uint16_t             n_kv_heads  = 0;
    uint32_t             n_tokens    = 0;
    uint16_t             n_layers    = 0;
    bool                 has_local   = false;
};

struct mongrelkv_inject_stats {
    uint32_t n_tokens   = 0;
    uint32_t n_layers   = 0;
    double   dequant_ms = 0.0; // dequantization + RoPE rebasing only (non-overlapping with inject_ms)
    double   inject_ms  = 0.0; // context synchronization + KV memory write only
};

bool   mongrelkv_is_global_layer(uint16_t layer_id);
bool   mongrelkv_scope_has_local(uint8_t scope_id);
bool   mongrelkv_validate_handle(const std::string & handle);
bool   mongrelkv_validate_tenant(const std::string & tenant);
bool   mongrelkv_model_is_compatible(const struct llama_model * model);
size_t mongrelkv_decoded_bytes(const mongrelkv_parsed & parsed);

// Strictly parse a non-negative base-10 byte-budget env var (e.g. LLAMA_MONGRELKV_CACHE_BYTES).
// Rejects leading signs ('-','+'), whitespace, trailing suffixes ("100MB"), zero, or overflow
// by falling back to default_bytes, and clamps huge values to MONGRELKV_MAX_CACHE_BYTES.
size_t mongrelkv_parse_cache_bytes_env(const char * env, size_t default_bytes);

// IEEE-754 exact conversions used by the wire format
float    mongrelkv_bf16_to_f32(uint16_t bits);
uint16_t mongrelkv_f32_to_bf16_bits(float val);
float    mongrelkv_f16_to_f32(uint16_t bits);
uint16_t mongrelkv_f32_to_f16_bits(float val);

// Strict fail-closed parser for MongrelKV v1 and v2 binary blobs.
bool mongrelkv_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_parsed & out,
        std::string & err);

// Dequantize one layer into [n_tokens * n_kv_heads * head_dim] float32 K/V buffers.
// Fails closed on NaN/Inf in BF16 payloads or FP16 scales.
bool mongrelkv_dequant_layer(
        const mongrelkv_layer_view & lv,
        uint32_t n_tokens,
        uint16_t n_kv_heads,
        std::vector<float> & k_out,
        std::vector<float> & v_out,
        std::string & err);

// Validate all numeric values in a parsed blob (finiteness across all layers).
bool mongrelkv_validate_numeric(
        const mongrelkv_parsed & parsed,
        std::string & err);

// Apply RoPE position shift by delta_pos in FP64 -> FP32 matching ggml_rope_ext:
//   theta_j = delta_pos * freq_scale * rope_base^(-2*j / rope_dim) / factor_j
//   skipping pairs where freq_factors[j] >= 1e20 (unrotated proportional tail).
// Supports LLAMA_ROPE_TYPE_NEOX (pairs j, j + rope_dim/2) and
// LLAMA_ROPE_TYPE_NORM (adjacent pairs 2*j, 2*j + 1).
bool mongrelkv_rebase_rope_f32(
        float * keys,
        size_t n_vecs,
        uint32_t head_dim,
        uint32_t rope_dim,
        double rope_base,
        const float * freq_factors,
        uint32_t n_freq_factors,
        int64_t delta_pos,
        std::string & err,
        int32_t rope_type = LLAMA_ROPE_TYPE_NEOX,
        double freq_scale = 1.0);

// Encode f32 K/V layers into a canonical MongrelKV v2 binary blob.
// Wire-format invariant (pos_base == 0): encoded keys MUST be position-0-normalized (RoPE'd at
// positions [0, n_tokens)). Any extractor sourcing tokens from pos_start > 0 must rebase keys by
// -pos_start prior to encoding so downstream injection with mongrel_kv_pos_offset rotates cleanly
// by delta_pos = pos_offset.
bool mongrelkv_encode_v2(
        uint8_t scope_id,
        uint16_t n_kv_heads,
        uint32_t n_tokens,
        const std::vector<mongrelkv_layer_encode_input> & layers,
        std::vector<uint8_t> & out_blob,
        std::string & err);

// Decode, rebase (when pos_offset > 0), and inject a position-0-normalized (pos_base == 0)
// MongrelKV v1/v2 blob into a llama_context's memory for seq_id at positions
// [pos_offset, pos_offset + n_tokens).
// Sets *out_kv_full = true (when provided) if injection failed transiently due to KV cache pressure.
bool mongrelkv_inject_into_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const uint8_t * blob,
        size_t blob_len,
        int32_t pos_offset,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full = nullptr);

// Thread-safe, bounded, namespace-partitioned in-memory store for resident MongrelKV pages.
// Note: tenant_id partitions handles into logical namespaces within a trusted single-service
// deployment; llama-server's API key authorizes access to the service rather than binding
// independent per-tenant authentication principals.
class mongrelkv_page_store {
public:
    explicit mongrelkv_page_store(
            size_t max_bytes   = MONGRELKV_DEFAULT_CACHE_BYTES,
            size_t max_entries = MONGRELKV_DEFAULT_CACHE_ENTRIES);

    // Put a validated MongrelKV blob for tenant_id.
    // Returns HTTP status code:
    //   200: stored (or idempotent duplicate with matching SHA-256)
    //   400: malformed handle/tenant/blob/non-finite/oversized
    //   409: handle already exists for tenant with different SHA-256
    //   507: capacity exceeded (bytes or entry count)
    int put(
            const std::string & tenant_id,
            const std::string & requested_handle,
            std::vector<uint8_t> && blob,
            std::shared_ptr<const mongrelkv_stored_page> & out_page,
            std::string & err);

    // Returns nullptr if missing or owned by a different tenant.
    std::shared_ptr<const mongrelkv_stored_page> get(
            const std::string & tenant_id,
            const std::string & handle) const;

    // Removes page only if owned by tenant_id. Returns true if deleted, false otherwise.
    bool erase(
            const std::string & tenant_id,
            const std::string & handle);

    size_t total_bytes() const;
    size_t entry_count() const;
    size_t max_bytes() const { return max_bytes_; }

private:
    size_t max_bytes_;
    size_t max_entries_;

    mutable std::mutex mutex_;
    size_t cur_bytes_ = 0;
    std::map<std::pair<std::string, std::string>, std::shared_ptr<const mongrelkv_stored_page>> entries_;
};

// Thread-safe RAII global in-flight byte cap for queued inline mongrel_kv_v2_b64 requests.
class mongrelkv_inline_budget {
public:
    explicit mongrelkv_inline_budget(size_t max_bytes = MONGRELKV_DEFAULT_CACHE_BYTES)
        : max_bytes_(max_bytes),
          cur_bytes_(std::make_shared<std::atomic<size_t>>(0)) {}

    bool try_acquire(size_t bytes, std::shared_ptr<void> & out_lease);

    size_t cur_bytes() const { return cur_bytes_->load(std::memory_order_relaxed); }
    size_t max_bytes() const { return max_bytes_; }

private:
    size_t max_bytes_;
    std::shared_ptr<std::atomic<size_t>> cur_bytes_;
};
