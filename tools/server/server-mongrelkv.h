#pragma once

#include "llama.h"

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>
#include <vector>

constexpr size_t   MONGRELKV_HEADER_BYTES      = 20u;
constexpr size_t   MONGRELKV_V1_DESC_BYTES     = 22u;
constexpr size_t   MONGRELKV_V2_DESC_BYTES     = 24u;
constexpr size_t   MONGRELKV_HYBRID_ENVELOPE_BYTES   = 152u;
constexpr size_t   MONGRELKV_CHSP_FIXED_HEADER_BYTES = 58u;
constexpr size_t   MONGRELKV_MHSP_FIXED_HEADER_BYTES = 76u;
constexpr size_t   MONGRELKV_MHSP_LAYER_ROW_BYTES    = 16u;
constexpr size_t   MONGRELKV_MHSP_INDEXER_RING_ENTRIES = 64u;
constexpr size_t   MONGRELKV_MAX_BLOB_BYTES =
        sizeof(size_t) >= 8 ? static_cast<size_t>(1024ULL * 1024ULL * 1024ULL)
                            : (256u * 1024u * 1024u);
constexpr size_t   MONGRELKV_MAX_DECODED_BYTES =
        sizeof(size_t) >= 8 ? static_cast<size_t>(4096ULL * 1024ULL * 1024ULL)
                            : (256u * 1024u * 1024u);
constexpr size_t   MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES =
        sizeof(size_t) >= 8 ? static_cast<size_t>(3072ULL * 1024ULL * 1024ULL)
                            : MONGRELKV_MAX_BLOB_BYTES;
constexpr size_t   MONGRELKV_LONG_CONTEXT_MAX_DECODED_BYTES =
        sizeof(size_t) >= 8 ? static_cast<size_t>(8192ULL * 1024ULL * 1024ULL)
                            : MONGRELKV_MAX_DECODED_BYTES;
constexpr size_t   MONGRELKV_HARD_MAX_BLOB_BYTES    = MONGRELKV_LONG_CONTEXT_MAX_BLOB_BYTES;
constexpr size_t   MONGRELKV_HARD_MAX_DECODED_BYTES = MONGRELKV_LONG_CONTEXT_MAX_DECODED_BYTES;
constexpr size_t   MONGRELKV_MAX_LAYERS        = 64u;
constexpr uint32_t MONGRELKV_MAX_HEAD_DIM      = 2048u;
constexpr size_t   MONGRELKV_MAX_HANDLE_LEN    = 128u;
constexpr size_t   MONGRELKV_MAX_TENANT_LEN    = 128u;
constexpr size_t   MONGRELKV_MAX_SALT_LEN      = 256u;
constexpr size_t   MONGRELKV_DEFAULT_CACHE_BYTES   = 512u * 1024u * 1024u;
constexpr size_t   MONGRELKV_DEFAULT_CACHE_ENTRIES = 128u;
constexpr size_t   MONGRELKV_DEFAULT_HYDRATED_CACHE_BYTES =
        sizeof(size_t) >= 8 ? static_cast<size_t>(2048ULL * 1024ULL * 1024ULL)
                            : (256u * 1024u * 1024u);
constexpr size_t   MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES = 64u;
constexpr size_t   MONGRELKV_MAX_HYDRATED_CACHE_ENTRIES     = 1024u;
constexpr size_t   MONGRELKV_DEFAULT_DIGEST_CACHE_ENTRIES   = 512u;
constexpr size_t   MONGRELKV_DEFAULT_PATH_META_CACHE_ENTRIES = 1024u;
constexpr size_t   MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES =
        sizeof(size_t) >= 8 ? static_cast<size_t>(1024ULL * 1024ULL * 1024ULL)
                            : (256u * 1024u * 1024u);
constexpr size_t   MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_ENTRIES = 64u;
constexpr size_t   MONGRELKV_MAX_CACHE_BYTES       =
        sizeof(size_t) >= 8 ? (size_t) (16ULL * 1024ULL * 1024ULL * 1024ULL)
                            : (size_t) (1024ULL * 1024ULL * 1024ULL);

enum mongrelkv_page_format : uint8_t {
    MONGRELKV_FORMAT_MKKV = 0, // Bolt / pure-attention MKKV v1/v2
    MONGRELKV_FORMAT_CHSP = 1, // Cascade 3 (nemotron_h_moe) CHSP v1/v2
    MONGRELKV_FORMAT_MHSP = 2, // Qwen4 (qwen4exp) MHSP v1/v2
};

enum mongrelkv_scope : uint8_t {
    MONGRELKV_SCOPE_FULL_0_23      = 0,
    MONGRELKV_SCOPE_TOP_17_23      = 1,
    MONGRELKV_SCOPE_DONOR_22_23    = 2,
    MONGRELKV_SCOPE_DONOR_23_ONLY  = 3,
    MONGRELKV_SCOPE_FA_5_11_17_23  = 4,
    MONGRELKV_SCOPE_FA_PLUS_22     = 5,
    MONGRELKV_SCOPE_FA_PLUS_TOP17  = 6,
    MONGRELKV_SCOPE_TOP_11_23      = 7,
    MONGRELKV_SCOPE_GENERIC_GLOBAL = 8,
    MONGRELKV_SCOPE_GENERIC_MLA    = 9, // Generic K-only compressed MLA latent (e.g., DeepSeek-V2-Lite 27L)
};

enum mongrelkv_quant : uint8_t {
    MONGRELKV_QUANT_BF16     = 1,
    MONGRELKV_QUANT_INT8_G32 = 2,
    MONGRELKV_QUANT_INT4_G32 = 3,
};

enum mongrelkv_hybrid_kv_type : uint8_t {
    MONGRELKV_HYBRID_KV_F16  = 0,
    MONGRELKV_HYBRID_KV_Q8_0 = 1,
};

enum mongrelkv_hybrid_rec_quant : uint8_t {
    MONGRELKV_REC_FP32     = 0, // wire version 1, flags 0x0000
    MONGRELKV_REC_INT8_G32 = 1, // wire version 2, flags 0x0002
    MONGRELKV_REC_BF16     = 2, // wire version 2, flags 0x0004
};

constexpr uint8_t MONGRELKV_MHSP_LAYER_GDN = 1u;
constexpr uint8_t MONGRELKV_MHSP_LAYER_QSA = 2u;
constexpr uint8_t MONGRELKV_MHSP_LAYER_MTP = 3u;

constexpr uint8_t MONGRELKV_MHSP_PRESENCE_KV      = 0x01u;
constexpr uint8_t MONGRELKV_MHSP_PRESENCE_INDEXER = 0x02u;
constexpr uint8_t MONGRELKV_MHSP_PRESENCE_GDN     = 0x04u;
constexpr uint8_t MONGRELKV_MHSP_PRESENCE_CONV    = 0x08u;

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

struct mongrelkv_hybrid_envelope {
    uint8_t                    magic[4]              = {0, 0, 0, 0};
    uint16_t                   version               = 0;
    uint16_t                   flags                 = 0;
    uint32_t                   header_bytes          = 0;
    uint32_t                   payload_bytes         = 0;
    uint32_t                   n_pos                 = 0;
    uint32_t                   tmax                  = 0;
    std::array<uint8_t, 32>    model_fingerprint     = {};
    std::array<uint8_t, 32>    tokenizer_fingerprint = {};
    std::array<uint8_t, 32>    adapter_fingerprint   = {};
    std::array<uint8_t, 32>    prefix_token_sha256   = {};
    mongrelkv_hybrid_rec_quant rec_quant             = MONGRELKV_REC_FP32;
};

struct mongrelkv_chsp_header {
    uint32_t                 hidden            = 0;
    uint32_t                 n_mamba           = 0;
    uint32_t                 n_attn            = 0;
    uint32_t                 n_heads           = 0;
    uint32_t                 n_kv_heads        = 0;
    uint32_t                 head_dim          = 0;
    uint32_t                 rope_dim          = 0;
    uint32_t                 ssm_conv_kernel   = 0;
    uint32_t                 ssm_inner_size    = 0;
    uint32_t                 ssm_n_groups      = 0;
    uint32_t                 ssm_state_size    = 0;
    uint32_t                 ssm_n_heads       = 0;
    uint32_t                 ssm_head_dim      = 0;
    mongrelkv_hybrid_kv_type kv_type           = MONGRELKV_HYBRID_KV_F16;
    uint8_t                  last_hidden_valid = 1;
    std::string              position_contract;
    std::string              layer_pattern;
};

struct mongrelkv_chsp_mamba_view {
    const uint8_t * conv_bytes = nullptr;
    size_t          conv_len   = 0;
    size_t          conv_elems = 0;
    const uint8_t * ssm_bytes  = nullptr;
    size_t          ssm_len    = 0;
    size_t          ssm_elems  = 0;
};

struct mongrelkv_chsp_attn_view {
    const uint8_t * k_bytes = nullptr;
    const uint8_t * v_bytes = nullptr;
    size_t          kv_len  = 0;
};

struct mongrelkv_chsp_parsed {
    mongrelkv_hybrid_envelope             envelope;
    mongrelkv_chsp_header                 header;
    std::vector<mongrelkv_chsp_mamba_view> mamba_layers;
    std::vector<mongrelkv_chsp_attn_view>  attn_layers;
    const uint8_t *                       last_hidden_bytes = nullptr;
    size_t                                last_hidden_elems = 0;
    size_t                                expanded_bytes    = 0;
};

struct mongrelkv_chsp_encode_input {
    mongrelkv_hybrid_envelope          envelope;
    mongrelkv_chsp_header              header;
    mongrelkv_hybrid_rec_quant         rec_quant = MONGRELKV_REC_FP32;
    std::vector<std::vector<float>>    mamba_conv_f32;
    std::vector<std::vector<float>>    mamba_ssm_f32;
    std::vector<std::vector<float>>    attn_k_f32;
    std::vector<std::vector<float>>    attn_v_f32;
    std::vector<float>                 last_hidden_f32;
    std::vector<uint8_t>               attn_k_sim_bits; // empty = none, else size == n_attn (0, 4, or 8)
    std::vector<uint8_t>               attn_v_sim_bits; // empty = none, else size == n_attn (0, 4, or 8)
};

struct mongrelkv_mhsp_header {
    uint32_t                 hidden          = 0;
    uint32_t                 n_layers        = 0;
    uint32_t                 n_qsa           = 0;
    uint32_t                 n_gdn           = 0;
    uint32_t                 n_kv_heads      = 0;
    uint32_t                 head_dim        = 0;
    uint32_t                 idx_hd          = 0;
    uint32_t                 idx_kpool       = 0;
    uint32_t                 ple_index       = 0;
    uint32_t                 hc              = 0;
    uint32_t                 gdn_nk          = 0;
    uint32_t                 gdn_nv          = 0;
    uint32_t                 gdn_dk          = 0;
    uint32_t                 gdn_dv          = 0;
    uint32_t                 gdn_dconv       = 0;
    uint32_t                 ple_conv_k      = 0;
    uint32_t                 ple_ngram       = 0;
    uint32_t                 vocab           = 0;
    mongrelkv_hybrid_kv_type kv_type         = MONGRELKV_HYBRID_KV_F16;
    uint8_t                  has_mtp         = 0;
    uint8_t                  enable_thinking = 0;
    uint8_t                  reserved        = 0;
};

struct mongrelkv_mhsp_layer_row {
    uint16_t layer_id    = 0;
    uint8_t  layer_type  = 0;
    uint8_t  presence    = 0;
    uint32_t pool_stride = 1;
    uint32_t n_pool      = 0;
    uint32_t reserved    = 0;
};

struct mongrelkv_mhsp_layer_view {
    mongrelkv_mhsp_layer_row row;
    const uint8_t *          k_bytes      = nullptr;
    const uint8_t *          v_bytes      = nullptr;
    size_t                   kv_len       = 0;
    const uint8_t *          idx_ring_bytes   = nullptr;
    size_t                   idx_ring_elems   = 0;
    const uint8_t *          idx_pooled_bytes = nullptr;
    size_t                   idx_pooled_elems = 0;
    const uint8_t *          gdn_conv_bytes   = nullptr;
    size_t                   gdn_conv_elems   = 0;
    const uint8_t *          gdn_state_bytes  = nullptr;
    size_t                   gdn_state_len    = 0;
    size_t                   gdn_state_elems  = 0;
};

struct mongrelkv_mhsp_parsed {
    mongrelkv_hybrid_envelope              envelope;
    mongrelkv_mhsp_header                  header;
    std::vector<mongrelkv_mhsp_layer_view> layers;
    const uint8_t *                        ple_conv_bytes     = nullptr;
    size_t                                 ple_conv_elems     = 0;
    const uint8_t *                        tok_hist_bytes     = nullptr;
    size_t                                 tok_hist_len       = 0;
    const uint8_t *                        last_h_nextn_bytes = nullptr;
    size_t                                 last_h_nextn_elems = 0;
    size_t                                 expanded_bytes     = 0;
};

struct mongrelkv_mhsp_layer_encode_input {
    mongrelkv_mhsp_layer_row row;
    std::vector<float>       k_f32;
    std::vector<float>       v_f32;
    std::vector<float>       idx_ring_f32;
    std::vector<float>       idx_pooled_f32;
    std::vector<float>       gdn_conv_f32;
    std::vector<float>       gdn_state_f32; // canonical HF head order [nv, dv, dk]
    uint8_t                  k_sim_bits = 0; // 0 = none, 4 or 8 = fused group-32 simulation before wire encode
    uint8_t                  v_sim_bits = 0; // 0 = none, 4 or 8 = fused group-32 simulation before wire encode
};

struct mongrelkv_mhsp_encode_input {
    mongrelkv_hybrid_envelope                   envelope;
    mongrelkv_mhsp_header                       header;
    mongrelkv_hybrid_rec_quant                  rec_quant = MONGRELKV_REC_INT8_G32;
    std::vector<mongrelkv_mhsp_layer_encode_input> layers;
    std::vector<float>                          ple_conv_f32;
    std::vector<int32_t>                        tok_hist;
    std::vector<float>                          last_h_nextn_f32;
};

struct mongrelkv_layer_encode_input {
    uint16_t        layer_id  = 0;
    uint16_t        head_dim  = 0;
    mongrelkv_quant quant     = MONGRELKV_QUANT_INT4_G32;
    const float *   k_f32     = nullptr;
    const float *   v_f32     = nullptr;
};

struct mongrelkv_page_summary {
    mongrelkv_page_format format        = MONGRELKV_FORMAT_MKKV;
    uint8_t               scope_id      = 0;
    uint16_t              n_kv_heads    = 0;
    uint32_t              n_tokens      = 0;
    uint16_t              n_layers      = 0;
    bool                  has_local     = false;
    bool                  has_recurrent = false;
    size_t                decoded_bytes = 0;
};

struct mongrelkv_parsed_bundle {
    bool                  valid  = false;
    mongrelkv_page_format format = MONGRELKV_FORMAT_MKKV;
    mongrelkv_parsed      mkkv;
    mongrelkv_chsp_parsed chsp;
    mongrelkv_mhsp_parsed mhsp;
};

struct mongrelkv_byte_buf_io_access;

// Owned byte buffer supporting uninitialized right-sized allocations for internal direct file I/O
// (zero 64 KiB stack bounce, zero upfront zero-fill) and zero-copy adoption of std::vector<uint8_t>&&.
class mongrelkv_byte_buf {
public:
    mongrelkv_byte_buf() = default;
    ~mongrelkv_byte_buf();

    mongrelkv_byte_buf(mongrelkv_byte_buf && other) noexcept;
    mongrelkv_byte_buf & operator=(mongrelkv_byte_buf && other) noexcept;

    mongrelkv_byte_buf(const mongrelkv_byte_buf & other);
    mongrelkv_byte_buf & operator=(const mongrelkv_byte_buf & other);

    // Zero-copy adoption of an existing std::vector<uint8_t> or std::string (e.g. in-place decoded base64).
    mongrelkv_byte_buf(std::vector<uint8_t> && vec) noexcept;
    mongrelkv_byte_buf & operator=(std::vector<uint8_t> && vec) noexcept;
    mongrelkv_byte_buf(std::string && str) noexcept;
    mongrelkv_byte_buf & operator=(std::string && str) noexcept;

    void clear() noexcept;

    const uint8_t * data() const noexcept {
        if (raw_) {
            return raw_.get();
        }
        if (vec_ && !vec_->empty()) {
            return vec_->data();
        }
        if (str_ && !str_->empty()) {
            return reinterpret_cast<const uint8_t *>(str_->data());
        }
        return nullptr;
    }
    size_t          size() const noexcept     { return raw_ ? raw_size_ : (vec_ ? vec_->size() : (str_ ? str_->size() : 0u)); }
    size_t          capacity() const noexcept { return raw_ ? raw_cap_ : (vec_ ? vec_->capacity() : (str_ ? str_->capacity() : 0u)); }
    // Total backing capacity currently retained by this buffer (>= size()).
    // Used for memory-budget and store accounting so spare container capacity cannot bypass byte caps.
    size_t          retained_bytes() const noexcept {
        if (raw_) {
            return raw_cap_;
        }
        if (vec_) {
            return std::max(vec_->size(), vec_->capacity());
        }
        if (str_) {
            return std::max(str_->size(), str_->capacity());
        }
        return 0u;
    }
    bool            empty() const noexcept    { return size() == 0u; }

private:
    friend struct mongrelkv_byte_buf_io_access;

    void release_raw_to_pool() noexcept;

    std::unique_ptr<uint8_t[]>          raw_;
    size_t                              raw_size_      = 0u;
    size_t                              raw_cap_       = 0u;
    bool                                pool_eligible_ = false;
    bool                                was_reused_    = false;
    std::weak_ptr<void>                 pool_ref_;
    std::optional<std::vector<uint8_t>> vec_;
    std::optional<std::string>          str_;
};

// Release any cached buffers retained in the bounded direct-I/O read buffer pool.
void mongrelkv_release_io_blob_pool() noexcept;

struct mongrelkv_capture_workspace_stats {
    size_t   pooled_entries = 0;
    size_t   pooled_bytes   = 0;
    uint64_t acquisitions   = 0;
    uint64_t reuses         = 0;
    uint64_t fresh_allocs   = 0;
};

// Bounded reusable uninitialized FP32 capture workspace pool controls & diagnostics.
// Conservative default pool budget is min(mongrelkv_max_decoded_bytes(), 4 GiB on 64-bit / 256 MiB on 32-bit).
// Overridable via LLAMA_MONGRELKV_CAPTURE_WORKSPACE_BYTES (strict base-10 bytes; 0 disables pooling while still
// using uninitialized direct allocations without upfront zero-fill; oversized valid decimal values saturate to
// MONGRELKV_HARD_MAX_DECODED_BYTES = 8 GiB on 64-bit / 256 MiB on 32-bit).
void   mongrelkv_release_capture_workspace_pool() noexcept;
void   mongrelkv_set_capture_workspace_pool_bytes_override(int64_t max_bytes) noexcept;
size_t mongrelkv_capture_workspace_pool_budget_bytes() noexcept;
size_t mongrelkv_parse_capture_workspace_bytes_env(const char * raw, size_t default_bytes, size_t hard_cap) noexcept;
mongrelkv_capture_workspace_stats mongrelkv_get_capture_workspace_stats() noexcept;

struct mongrelkv_stored_page {
    std::string           tenant_id;
    std::string           handle;
    std::string           sha256;
    uint32_t              crc32            = 0;
    std::string           crc32_hex;
    mongrelkv_byte_buf    blob;
    std::shared_ptr<void> inline_lease; // optional RAII in-flight byte lease for inline mongrel_kv_v2_b64 pages
    mongrelkv_page_format format           = MONGRELKV_FORMAT_MKKV;
    uint8_t               scope_id         = 0;
    uint16_t              n_kv_heads       = 0;
    uint32_t              n_tokens         = 0;
    uint16_t              n_layers         = 0;
    bool                  has_local        = false;
    bool                  has_recurrent    = false;
    size_t                decoded_bytes    = 0;
    bool                  numeric_verified = false;
    bool                  model_verified   = false;
    bool                  metadata_only    = false; // true on stat-verified hydrated-first hits (empty blob; zero 35 MiB disk read)
    uint64_t              store_generation = 0;
    // Zero-copy views pointing into this->blob; populated only after blob is in its final immutable address.
    mongrelkv_parsed_bundle parsed;
};

struct mongrelkv_inject_stats {
    uint32_t n_tokens                 = 0;
    uint32_t n_layers                 = 0;
    double   dequant_ms               = 0.0; // dequantization + RoPE rebasing only (non-overlapping with inject_ms)
    double   inject_ms                = 0.0; // context synchronization + KV/hybrid memory write only
    bool     hydrated_cache_hit       = false;
    size_t   hydrated_cache_entries   = 0;
    size_t   hydrated_cache_bytes     = 0;
    uint64_t hydrated_cache_hits      = 0;
    uint64_t hydrated_cache_misses    = 0;
    uint64_t hydrated_cache_evictions = 0;
    bool     hydrated_capture_skipped = false; // true when hydrated snapshot capture was skipped before allocation/copy
};

struct mongrelkv_inject_options {
    int32_t     pos_offset            = 0;
    int32_t     captured_token_origin = 0;
    std::string tenant_id;
    std::string isolation_salt;
    std::string expected_sha256;
    bool        has_expected_crc32    = false;
    uint32_t    expected_crc32        = 0;
    bool        prevalidated_numeric  = false;
};

struct mongrelkv_prepare_stats {
    size_t parse_count              = 0;
    size_t numeric_scan_count       = 0;
    bool   digest_cache_hit         = false;
    bool   immutable_path_cache_hit = false;
};

const char * mongrelkv_format_name(mongrelkv_page_format fmt);
bool   mongrelkv_detect_format(const uint8_t * data, size_t len, mongrelkv_page_format & out);
bool   mongrelkv_is_global_layer(uint16_t layer_id);
bool   mongrelkv_is_global_layer(const struct llama_model * model, int32_t layer_id);
bool   mongrelkv_scope_has_local(uint8_t scope_id);
bool   mongrelkv_validate_handle(const std::string & handle);
bool   mongrelkv_validate_tenant(const std::string & tenant);
void   mongrelkv_get_model_layers(
        const struct llama_model * model,
        std::vector<uint16_t> & out_attn_layers,
        std::vector<uint16_t> & out_recr_layers);
bool   mongrelkv_model_is_compatible(const struct llama_model * model);
std::string mongrelkv_model_format_name(const struct llama_model * model, llama_memory_t mem);
size_t mongrelkv_decoded_bytes(const mongrelkv_parsed & parsed);

// Zero-dequant metadata-only inspection for MKKV, CHSP, and MHSP blobs (header, framing, layer table, MHSP tok_hist SHA-256, and configured blob/decoded ceilings; zero tensor decoding or full-payload numeric scan).
bool mongrelkv_inspect_metadata(
        const uint8_t * data,
        size_t len,
        mongrelkv_page_summary & out_summary,
        std::string & err);

// Validate any MKKV / CHSP / MHSP blob against a loaded model and memory backend (fail closed, zero tensor dequantization).
bool mongrelkv_validate_blob_for_model(
        const struct llama_model * model,
        llama_memory_t mem,
        const uint8_t * blob,
        size_t blob_len,
        mongrelkv_page_summary & out_summary,
        std::string & err);

// Strictly parse a non-negative base-10 byte-budget env var (e.g. LLAMA_MONGRELKV_CACHE_BYTES).
// Rejects leading signs ('-','+'), whitespace, trailing suffixes ("100MB"), zero, or overflow by falling back to default_bytes, and clamps huge values to MONGRELKV_MAX_CACHE_BYTES.
size_t mongrelkv_parse_cache_bytes_env(const char * env, size_t default_bytes);

// Same strict base-10 parser as mongrelkv_parse_cache_bytes_env, but permits "0" to disable optional caches.
size_t mongrelkv_parse_optional_cache_bytes_env(const char * env, size_t default_bytes);
// Same strict base-10 parser for optional entry-count caps (permits "0" to disable, clamps to max_entries).
size_t mongrelkv_parse_optional_cache_entries_env(
        const char * env,
        size_t default_entries,
        size_t max_entries = MONGRELKV_MAX_HYDRATED_CACHE_ENTRIES);
bool   mongrelkv_parse_bool_env(const char * env, bool default_value);

// Strictly parse a positive base-10 byte-limit env var with an optional lower-precedence fallback env var.
// Precedence: primary_env (if non-null and non-empty) > fallback_env > min(default_bytes, hard_max_bytes).
// If primary_env is non-empty and invalid (non-digit, zero, or uint64 overflow), it fails safe to
// min(default_bytes, hard_max_bytes) without falling through to fallback_env. Valid values above
// hard_max_bytes clamp to hard_max_bytes.
size_t mongrelkv_parse_limit_env_with_fallback(
        const char * primary_env,
        const char * fallback_env,
        size_t default_bytes,
        size_t hard_max_bytes) noexcept;

// Runtime-configurable bounded capacity profiles (overflow-safe, fail-closed):
// - Default profile: 1 GiB wire / 4 GiB decoded on 64-bit (256 MiB / 256 MiB on 32-bit).
// - Long-context profile (LLAMA_MONGRELKV_LONG_CONTEXT=1): 3 GiB wire / 8 GiB decoded on 64-bit.
// - Explicit env overrides (clamped to hard ceilings): LLAMA_MONGRELKV_MAX_BLOB_BYTES (fallback: MONGRELKV_MAX_BLOB_BYTES),
//   LLAMA_MONGRELKV_MAX_DECODED_BYTES (fallback: MONGRELKV_MAX_DECODED_BYTES), LLAMA_MONGRELKV_HTTP_MAX_PAYLOAD_BYTES.
size_t mongrelkv_max_blob_bytes();
size_t mongrelkv_max_decoded_bytes();
size_t mongrelkv_max_base64_len();
size_t mongrelkv_http_payload_max_bytes();

// Exact upper bound on decoded byte length for a base64 payload (exact for canonical standard base64,
// safe upper bound when whitespace is present; overflow-safe).
size_t mongrelkv_estimate_base64_decoded_upper_bound(const char * b64, size_t len) noexcept;

// Strictly validate RFC 4648 canonical base64 length/padding (at most 2 trailing '=', padded length % 4 == 0,
// data chars >= 2 and mod 4 != 1, decoded byte count in [1, max_blob_bytes]) and compute exact decoded byte count.
bool mongrelkv_validate_canonical_base64(
        const char * b64,
        size_t len,
        size_t max_blob_bytes,
        size_t & out_decoded_bytes,
        std::string & err);

// Validate and decode a base64 string in one pass directly into an exact-sized uninitialized mongrelkv_byte_buf
// (retained_bytes() == size(), zero excess base64 capacity retained) and release b64_inout on success.
bool mongrelkv_decode_base64_to_buf(
        std::string & b64_inout,
        size_t max_blob_bytes,
        mongrelkv_byte_buf & out_buf,
        std::string & err);

// MLA production precision policy: defaults to false (MLA defaults to int8, permits explicit bf16, and rejects 4-bit/mixed-4-bit extraction and registration unless LLAMA_MONGRELKV_ALLOW_MLA_INT4=1 is set).
bool   mongrelkv_allow_mla_int4();

// Programmatic overrides for unit tests and CLI tools (0 reverts limits/threads to env/default; mode < 0 reverts MLA int4 policy to env/default).
void   mongrelkv_set_limits_override(size_t max_blob_bytes, size_t max_decoded_bytes);
void   mongrelkv_set_allow_mla_int4_override(int mode);
void   mongrelkv_set_worker_threads_override(size_t max_threads);
void   mongrelkv_set_read_fail_after_bytes_override(size_t byte_limit);

// Resolve per-layer MKKV extraction quantization plan enforcing MLA production policy (MLA defaults to int8, permits explicit bf16, and rejects 4-bit/mixed-4-bit unless LLAMA_MONGRELKV_ALLOW_MLA_INT4=1).
bool   mongrelkv_resolve_mkkv_extract_quants(
        bool is_mla,
        bool is_bolt_fa4,
        size_t n_layers,
        const std::string & quant_preset,
        std::vector<mongrelkv_quant> & out_quants,
        std::string & err);

// Compute RoPE position delta = pos_offset - captured_token_origin, rejecting negative inputs or underflow fail-closed.
bool mongrelkv_compute_rope_delta_pos(
        int32_t pos_offset,
        int32_t captured_token_origin,
        int64_t & out_delta_pos,
        std::string & err);

// IEEE-754 exact conversions used by the wire format
float    mongrelkv_bf16_to_f32(uint16_t bits);
uint16_t mongrelkv_f32_to_bf16_bits(float val);
float    mongrelkv_f16_to_f32(uint16_t bits);
uint16_t mongrelkv_f32_to_f16_bits(float val);

// Group-32 symmetric quantization helpers matching MongrelKV canonical symmetric quantization math.
bool mongrelkv_quantize_group32_inplace(
        float * data,
        size_t total_elems,
        uint32_t head_dim,
        int bits,
        std::string & err);

// Fused group-32 simulation (sim_bits == 0, 4, or 8) + hybrid KV wire encoding (Q8_0 or F16).
// Preserves exact bit-for-bit output parity with mongrelkv_quantize_group32_inplace() followed by
// Q8_0/F16 wire encoding, without mutating src or making a second full-tensor pass.
bool mongrelkv_encode_hybrid_kv_fused(
        const float * src,
        size_t n_elems,
        uint32_t head_dim,
        mongrelkv_hybrid_kv_type kv_type,
        uint8_t sim_bits,
        uint8_t * dst,
        const char * what,
        std::string & err,
        bool force_scalar = false);

bool mongrelkv_encode_recurrent_state(
        const float * src,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        std::vector<uint8_t> & out,
        std::string & err);

bool mongrelkv_decode_recurrent_state(
        const uint8_t * data,
        size_t len,
        size_t n_elems,
        mongrelkv_hybrid_rec_quant quant,
        std::vector<float> & out,
        std::string & err);

// Permute Qwen4 GDN recurrent state V-heads between HF-grouped [qh*(nv/nk)+v] and GGUF-tiled [v*nk+qh] order (exact inverse pair; identity when nv == nk).
bool mongrelkv_gdn_permute_v_heads(
        const float * src,
        float * dst,
        uint32_t gdn_nk,
        uint32_t gdn_nv,
        uint32_t gdn_dk,
        uint32_t gdn_dv,
        bool hf_to_gguf,
        std::string & err);

// Permute Qwen4 GDN conv_state V-channels [gdn_dconv-1, 2*nk*dk + nv*dv] between HF-grouped [qh*(nv/nk)+v] and GGUF-tiled [v*nk+qh] order while preserving Q/K verbatim.
bool mongrelkv_gdn_permute_conv_v_channels(
        const float * src,
        float * dst,
        uint32_t gdn_dconv,
        uint32_t gdn_nk,
        uint32_t gdn_nv,
        uint32_t gdn_dk,
        uint32_t gdn_dv,
        bool hf_to_gguf,
        std::string & err);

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

// Strict fail-closed CHSP v1/v2 (Cascade 3) parser, validator, and encoder.
bool mongrelkv_chsp_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_chsp_parsed & out,
        std::string & err);

bool mongrelkv_chsp_validate_numeric(
        const mongrelkv_chsp_parsed & parsed,
        std::string & err);

bool mongrelkv_chsp_encode(
        const mongrelkv_chsp_encode_input & inp,
        std::vector<uint8_t> & out_blob,
        std::string & err);

bool mongrelkv_chsp_encode(
        const mongrelkv_chsp_encode_input & inp,
        mongrelkv_byte_buf & out_blob,
        std::string & err);

// Strict fail-closed MHSP v1/v2 (Qwen4) parser, validator, and encoder.
bool mongrelkv_mhsp_parse(
        const uint8_t * data,
        size_t len,
        mongrelkv_mhsp_parsed & out,
        std::string & err);

bool mongrelkv_mhsp_validate_numeric(
        const mongrelkv_mhsp_parsed & parsed,
        std::string & err);

bool mongrelkv_mhsp_encode(
        const mongrelkv_mhsp_encode_input & inp,
        std::vector<uint8_t> & out_blob,
        std::string & err);

bool mongrelkv_mhsp_encode(
        const mongrelkv_mhsp_encode_input & inp,
        mongrelkv_byte_buf & out_blob,
        std::string & err);

// Apply RoPE position shift by delta_pos in FP64 -> FP32 matching ggml_rope_ext (theta_j = delta_pos * freq_scale * rope_base^(-2*j / rope_dim) / factor_j, skipping pairs with freq_factors[j] >= 1e20).
// Supports LLAMA_ROPE_TYPE_NEOX (pairs j, j + rope_dim/2) and LLAMA_ROPE_TYPE_NORM (adjacent pairs 2*j, 2*j + 1).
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
// Wire-format invariant (pos_base == 0): encoded keys must be position-0-normalized (RoPE'd at [0, n_tokens)); extractors sourcing tokens from pos_start > 0 must rebase keys by -pos_start prior to encoding.
bool mongrelkv_encode_v2(
        uint8_t scope_id,
        uint16_t n_kv_heads,
        uint32_t n_tokens,
        const std::vector<mongrelkv_layer_encode_input> & layers,
        std::vector<uint8_t> & out_blob,
        std::string & err);

bool mongrelkv_encode_v2(
        uint8_t scope_id,
        uint16_t n_kv_heads,
        uint32_t n_tokens,
        const std::vector<mongrelkv_layer_encode_input> & layers,
        mongrelkv_byte_buf & out_blob,
        std::string & err);

// Runtime-dispatched hardware-accelerated SHA-256 (x86_64 SHA-NI / ARM64 SHA2) with vendor/hash fallback.
std::array<uint8_t, 32> mongrelkv_sha256(const void * data, size_t len);
std::string             mongrelkv_sha256_hex(const void * data, size_t len);

// IEEE 802.3 CRC32 and strict constant-time digest pin verification helpers.
uint32_t    mongrelkv_crc32(const void * data, size_t len);
std::string mongrelkv_crc32_hex(uint32_t crc);
bool        mongrelkv_parse_crc32(const std::string & raw, uint32_t & out_crc);
bool        mongrelkv_parse_sha256(const std::string & raw, std::string & out_lower_hex);
bool        mongrelkv_ct_equal(const std::string & a, const std::string & b);
bool        mongrelkv_verify_blob_digests(
        const std::string & actual_sha256,
        uint32_t            actual_crc32,
        const std::string & expected_sha256,
        bool                has_expected_crc32,
        uint32_t            expected_crc32,
        std::string &       err);

std::string mongrelkv_make_isolation_salt(
        const std::string & tenant_id,
        const std::string & caller_salt);
std::string mongrelkv_model_geometry_fingerprint(
        const struct llama_model * model,
        llama_memory_t mem);
std::string mongrelkv_context_geometry_fingerprint(
        const struct llama_model * model,
        struct llama_context * ctx,
        int64_t rope_delta_pos);

// TOCTOU-safe digest-keyed verification cache (keyed by SHA-256 + CRC32 + blob_len + model geometry fingerprint + generation).
class mongrelkv_digest_cache {
public:
    explicit mongrelkv_digest_cache(size_t max_entries = MONGRELKV_DEFAULT_DIGEST_CACHE_ENTRIES);

    bool lookup(
            const std::string & sha256,
            uint32_t            crc32,
            size_t              blob_len,
            const std::string & model_geom_fp,
            mongrelkv_page_summary & out_summary);

    void insert(
            const std::string & sha256,
            uint32_t            crc32,
            size_t              blob_len,
            const std::string & model_geom_fp,
            const mongrelkv_page_summary & summary);

    void     invalidate();
    size_t   entry_count() const;
    uint64_t generation()  const;

private:
    struct cache_key {
        std::string sha256;
        uint32_t    crc32    = 0;
        size_t      blob_len = 0;
        std::string model_geom_fp;
        uint64_t    gen      = 0;

        bool operator<(const cache_key & o) const {
            if (gen != o.gen) return gen < o.gen;
            if (crc32 != o.crc32) return crc32 < o.crc32;
            if (blob_len != o.blob_len) return blob_len < o.blob_len;
            if (sha256 != o.sha256) return sha256 < o.sha256;
            return model_geom_fp < o.model_geom_fp;
        }
    };

    struct lru_entry {
        cache_key              key;
        mongrelkv_page_summary summary;
    };

    size_t max_entries_;
    mutable std::mutex mutex_;
    uint64_t generation_ = 1;
    std::list<lru_entry> lru_;
    std::map<cache_key, std::list<lru_entry>::iterator> index_;
};

// Bounded, tenant-isolated device/native hydrated snapshot LRU cache.
struct mongrelkv_hydrated_cache_key {
    std::string isolation_salt;
    std::string sha256;
    uint32_t    crc32                 = 0;
    int32_t     pos_offset            = 0;
    int32_t     captured_token_origin = 0;
    std::string context_geometry_fp;
    uint64_t    invalidation_gen      = 0;

    bool operator<(const mongrelkv_hydrated_cache_key & o) const {
        if (invalidation_gen != o.invalidation_gen) return invalidation_gen < o.invalidation_gen;
        if (pos_offset != o.pos_offset) return pos_offset < o.pos_offset;
        if (captured_token_origin != o.captured_token_origin) return captured_token_origin < o.captured_token_origin;
        if (crc32 != o.crc32) return crc32 < o.crc32;
        if (isolation_salt != o.isolation_salt) return isolation_salt < o.isolation_salt;
        if (sha256 != o.sha256) return sha256 < o.sha256;
        return context_geometry_fp < o.context_geometry_fp;
    }
};

struct mongrelkv_hydrated_cache_entry {
    std::string tenant_id;
    std::string sha256;
    uint32_t    crc32    = 0;
    uint32_t    n_tokens = 0;
    uint32_t    n_layers = 0;
    size_t      nbytes   = 0;
    std::shared_ptr<llama_memory_hydrated_snapshot> snapshot;
};

class mongrelkv_hydrated_cache {
public:
    explicit mongrelkv_hydrated_cache(
            size_t max_bytes   = MONGRELKV_DEFAULT_HYDRATED_CACHE_BYTES,
            size_t max_entries = MONGRELKV_DEFAULT_HYDRATED_CACHE_ENTRIES);

    ~mongrelkv_hydrated_cache() { invalidate(); }

    std::shared_ptr<const mongrelkv_hydrated_cache_entry> lookup(
            const mongrelkv_hydrated_cache_key & key);

    // Returns true iff key is currently resident (does not modify hits/misses or LRU order).
    bool contains(const mongrelkv_hydrated_cache_key & key) const;

    // Returns cached entry and records a hit (+ updates LRU) ONLY on hit; does NOT increment misses on miss.
    std::shared_ptr<const mongrelkv_hydrated_cache_entry> lookup_hit_only(
            const mongrelkv_hydrated_cache_key & key);

    // Returns true iff cache is enabled, min_bytes fits within max_bytes_, and expected_gen (if non-zero) matches current generation_.
    bool can_admit(size_t min_bytes, uint64_t expected_gen = 0u) const;

    // Returns true iff key's generation matches, min_bytes fits within max_bytes_, cache is enabled, and key is not already resident.
    bool can_admit(const mongrelkv_hydrated_cache_key & key, size_t min_bytes) const;

    bool insert(
            const mongrelkv_hydrated_cache_key & key,
            std::shared_ptr<const mongrelkv_hydrated_cache_entry> entry);

    void     invalidate();
    void     invalidate_tenant(const std::string & tenant_id);
    void     invalidate_digest(const std::string & sha256, uint32_t crc32);

    size_t   total_bytes() const;
    size_t   entry_count() const;
    size_t   max_bytes()   const { return max_bytes_; }
    size_t   max_entries() const { return max_entries_; }
    bool     is_enabled()  const { return max_bytes_ > 0u && max_entries_ > 0u; }
    uint64_t generation()  const;

    struct cache_stats {
        size_t   entries     = 0;
        size_t   bytes       = 0;
        size_t   max_bytes   = 0;
        size_t   max_entries = 0;
        uint64_t hits        = 0;
        uint64_t misses      = 0;
        uint64_t evictions   = 0;
    };

    cache_stats stats() const;
    void        record_disabled_miss();

private:
    struct lru_item {
        mongrelkv_hydrated_cache_key key;
        std::shared_ptr<const mongrelkv_hydrated_cache_entry> entry;
    };

    size_t max_bytes_;
    size_t max_entries_;
    mutable std::mutex mutex_;
    uint64_t generation_ = 1;
    size_t   cur_bytes_  = 0;
    uint64_t hits_       = 0;
    uint64_t misses_     = 0;
    uint64_t evictions_  = 0;
    std::list<lru_item> lru_;
    std::map<mongrelkv_hydrated_cache_key, std::list<lru_item>::iterator> index_;
};

// POSIX stat file identity used to detect any in-place overwrite, truncation, rename-over, or timestamp spoofing (ctime changes on write and utimensat).
struct mongrelkv_file_identity {
    bool     valid      = false;
    uint64_t dev        = 0;
    uint64_t ino        = 0;
    uint64_t size       = 0;
    int64_t  mtime_sec  = 0;
    int64_t  mtime_nsec = 0;
    int64_t  ctime_sec  = 0;
    int64_t  ctime_nsec = 0;

    bool operator==(const mongrelkv_file_identity & o) const {
        return valid && o.valid &&
               dev == o.dev &&
               ino == o.ino &&
               size == o.size &&
               mtime_sec == o.mtime_sec &&
               mtime_nsec == o.mtime_nsec &&
               ctime_sec == o.ctime_sec &&
               ctime_nsec == o.ctime_nsec;
    }

    bool operator!=(const mongrelkv_file_identity & o) const {
        return !(*this == o);
    }
};

// Confined O_NOFOLLOW stat helper (enforces canonical prefix under base_dir, S_ISREG, and size <= mongrelkv_max_blob_bytes()).
bool mongrelkv_stat_confined_file(
        const std::string & base_dir,
        const std::string & path,
        std::string & out_canonical_path,
        mongrelkv_file_identity & out_id,
        std::string & err);

// Confined single-fd direct file reader (O_NOFOLLOW, canonical prefix check under base_dir, max blob cap, optional pre/post fstat identity).
// Reads directly into owned uninitialized storage (zero 64 KiB stack bounce, zero upfront zero-fill).
bool mongrelkv_read_confined_file(
        const std::string & base_dir,
        const std::string & path,
        mongrelkv_byte_buf & out_blob,
        std::string & out_canonical_path,
        std::string & err,
        mongrelkv_file_identity * out_identity = nullptr);

// Compatibility overload populating a std::vector<uint8_t> directly (zero 64 KiB stack bounce).
bool mongrelkv_read_confined_file(
        const std::string & base_dir,
        const std::string & path,
        std::vector<uint8_t> & out_blob,
        std::string & out_canonical_path,
        std::string & err,
        mongrelkv_file_identity * out_identity = nullptr);

struct mongrelkv_path_meta_entry {
    mongrelkv_file_identity file_id;
    std::string             sha256;
    uint32_t                crc32 = 0;
    std::string             crc32_hex;
    mongrelkv_page_summary  summary;
};

// Lightweight bounded LRU metadata index mapping (tenant_id, canonical_path, model_geom_fp) -> {file_id, sha256, crc32, summary}.
// Never retains page blobs (~256 B/entry); evicts stale entries fail-closed on any stat identity mismatch.
class mongrelkv_path_meta_cache {
public:
    explicit mongrelkv_path_meta_cache(size_t max_entries = MONGRELKV_DEFAULT_PATH_META_CACHE_ENTRIES);

    bool lookup(
            const std::string & tenant_id,
            const std::string & canonical_path,
            const std::string & model_geom_fp,
            const mongrelkv_file_identity * current_file_id,
            bool allow_skip_stat,
            mongrelkv_path_meta_entry & out_entry);

    void insert(
            const std::string & tenant_id,
            const std::string & canonical_path,
            const std::string & model_geom_fp,
            const mongrelkv_path_meta_entry & entry,
            uint64_t expected_gen = 0u);

    void     invalidate();
    void     invalidate_tenant(const std::string & tenant_id);
    void     invalidate_path(const std::string & tenant_id, const std::string & canonical_path);
    size_t   entry_count() const;
    uint64_t generation()  const;

private:
    struct meta_key {
        std::string tenant_id;
        std::string canonical_path;
        std::string model_geom_fp;

        bool operator<(const meta_key & o) const {
            if (tenant_id != o.tenant_id) return tenant_id < o.tenant_id;
            if (canonical_path != o.canonical_path) return canonical_path < o.canonical_path;
            return model_geom_fp < o.model_geom_fp;
        }
    };

    struct lru_entry {
        meta_key                  key;
        mongrelkv_path_meta_entry entry;
    };

    size_t max_entries_;
    mutable std::mutex mutex_;
    uint64_t generation_ = 1;
    std::list<lru_entry> lru_;
    std::map<meta_key, std::list<lru_entry>::iterator> index_;
};

class mongrelkv_page_store;

// Single-pass parse + model validation + numeric verification + digest-pin check + digest-cache lookup/insert.
bool mongrelkv_prepare_verified_page(
        const struct llama_model * model,
        llama_memory_t mem,
        const std::string & tenant_id,
        mongrelkv_byte_buf && blob,
        std::shared_ptr<void> inline_lease,
        const std::string & expected_sha256,
        bool has_expected_crc32,
        uint32_t expected_crc32,
        mongrelkv_digest_cache * digest_cache,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err,
        mongrelkv_prepare_stats * out_stats = nullptr,
        const std::string & requested_handle = "");

// Zero-copy pre-storage verification directly over a caller-owned byte span (e.g. HTTP binary request body).
// Validates tenant/handle/size/digest pins/parse/model/numerics and optionally pre-checks store admission
// (200 existing idempotent hit, 409 conflict, 507 capacity) BEFORE allocating one right-sized uninitialized
// buffer copy only when a brand-new verified page will actually be stored.
bool mongrelkv_prepare_verified_page_from_view(
        const struct llama_model * model,
        llama_memory_t mem,
        const std::string & tenant_id,
        const uint8_t * data,
        size_t len,
        const std::string & expected_sha256,
        bool has_expected_crc32,
        uint32_t expected_crc32,
        mongrelkv_digest_cache * digest_cache,
        const mongrelkv_page_store * store_for_precheck,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        int & out_http_status,
        std::string & err,
        mongrelkv_prepare_stats * out_stats = nullptr,
        const std::string & requested_handle = "");

// Opt-in tenant-scoped immutable path cache (disabled by default; invalidated on write/delete; enforces digest pins on every hit).
class mongrelkv_immutable_path_cache {
public:
    explicit mongrelkv_immutable_path_cache(
            bool   enabled     = false,
            size_t max_bytes   = MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_BYTES,
            size_t max_entries = MONGRELKV_DEFAULT_IMMUTABLE_PATH_CACHE_ENTRIES);

    bool is_enabled() const;
    void set_enabled(bool enabled);

    bool load_page(
            const struct llama_model * model,
            llama_memory_t mem,
            const std::string & tenant_id,
            const std::string & base_dir,
            const std::string & page_path,
            const std::string & expected_sha256,
            bool has_expected_crc32,
            uint32_t expected_crc32,
            mongrelkv_digest_cache * digest_cache,
            std::shared_ptr<const mongrelkv_stored_page> & out_page,
            std::string & err,
            mongrelkv_prepare_stats * out_stats = nullptr,
            std::string * out_canonical_path = nullptr,
            mongrelkv_file_identity * out_file_id = nullptr);

    void     invalidate();
    void     invalidate_tenant(const std::string & tenant_id);
    void     invalidate_path(const std::string & tenant_id, const std::string & canonical_path);
    size_t   total_bytes() const;
    size_t   entry_count() const;
    size_t   max_bytes()   const { return max_bytes_; }
    uint64_t generation()  const;

private:
    struct path_key {
        std::string tenant_id;
        std::string canonical_path;
        std::string model_geom_fp;
        uint64_t    gen = 0;

        bool operator<(const path_key & o) const {
            if (gen != o.gen) return gen < o.gen;
            if (tenant_id != o.tenant_id) return tenant_id < o.tenant_id;
            if (canonical_path != o.canonical_path) return canonical_path < o.canonical_path;
            return model_geom_fp < o.model_geom_fp;
        }
    };

    struct lru_item {
        path_key key;
        std::shared_ptr<const mongrelkv_stored_page> page;
        mongrelkv_file_identity file_id;
    };

    size_t max_bytes_;
    size_t max_entries_;
    mutable std::mutex mutex_;
    bool     enabled_    = false;
    uint64_t generation_ = 1;
    size_t   cur_bytes_  = 0;
    std::list<lru_item> lru_;
    std::map<path_key, std::list<lru_item>::iterator> index_;
};

// Optional per-layer RoPE rebase configuration for direct-to-native MKKV staging.
struct mongrelkv_rope_rebase_params {
    bool          enabled        = false;
    uint32_t      rope_dim       = 0;
    double        rope_base      = 0.0;
    double        freq_scale     = 1.0;
    int32_t       rope_type      = LLAMA_ROPE_TYPE_NEOX;
    int64_t       delta_pos      = 0;
    const float * freq_factors   = nullptr;
    uint32_t      n_freq_factors = 0;
};

// Direct-to-native-type MKKV layer staging into F16 or BF16 with optional chunked RoPE rebase (no full-layer FP32 allocation).
bool mongrelkv_stage_mkkv_layer_native(
        const mongrelkv_layer_view & lv,
        uint32_t n_tokens,
        uint16_t n_kv_heads,
        ggml_type dst_type_k,
        ggml_type dst_type_v,
        const mongrelkv_rope_rebase_params * rope_k,
        std::vector<uint8_t> & k_out,
        std::vector<uint8_t> & v_out,
        std::string & err);

// Direct-to-native-type hybrid (CHSP/MHSP) KV staging into F16, BF16, or Q8_0 without full-layer FP32 expansion.
bool mongrelkv_stage_hybrid_kv_native(
        const uint8_t * src,
        size_t n_elems,
        mongrelkv_hybrid_kv_type src_type,
        ggml_type dst_type,
        uint8_t * dst,
        size_t dst_bytes,
        const char * what,
        std::string & err);

// Decode, rebase (when delta_pos = pos_offset - captured_token_origin > 0 on MKKV global-only), and inject a MongrelKV (MKKV v1/v2, CHSP v1/v2, or MHSP v1/v2) blob into a llama_context's memory for seq_id.
// Sets *out_kv_full = true (when provided) if injection failed transiently due to KV/state cache pressure.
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

bool mongrelkv_inject_into_context_ex(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const uint8_t * blob,
        size_t blob_len,
        const mongrelkv_inject_options & opts,
        mongrelkv_hydrated_cache * hydrated_cache,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full = nullptr);

struct mongrelkv_path_load_stats {
    bool   path_meta_hit            = false;
    bool   hydrated_fast_path_hit   = false;
    bool   immutable_path_cache_hit = false;
    bool   digest_cache_hit         = false;
    size_t file_read_count          = 0;
    size_t parse_count              = 0;
    size_t numeric_scan_count       = 0;
};

// Stat-verified hydrated-first loader for confined mongrel_kv_page_path requests.
// On warm hydrated hits (when !strict_disk_reverify), skips reading/hashing the blob after verifying confined O_NOFOLLOW stat identity, constant-time digest pins, and hydrated residency.
bool mongrelkv_load_page_from_path_ex(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_memory_t mem,
        const std::string & tenant_id,
        const std::string & base_dir,
        const std::string & page_path,
        const mongrelkv_inject_options & opts,
        bool strict_disk_reverify,
        mongrelkv_path_meta_cache * path_meta_cache,
        mongrelkv_immutable_path_cache * immutable_path_cache,
        mongrelkv_digest_cache * digest_cache,
        mongrelkv_hydrated_cache * hydrated_cache,
        std::shared_ptr<const mongrelkv_stored_page> & out_page,
        std::string & err,
        mongrelkv_path_load_stats * out_stats = nullptr,
        const std::string * context_geom_fp_override = nullptr);

// Conservative guaranteed lower bound on llama_memory_seq_capture_hydrated_snapshot() tensor bytes.
// Always <= actual captured snapshot size (backend buffer alignment padding and full recurrent/indexer layouts can only be >= this value).
size_t mongrelkv_estimate_min_hydrated_snapshot_bytes(
        llama_memory_t mem,
        uint32_t n_tokens,
        const struct llama_kv_layer_view * kv_views,
        size_t n_kv_views,
        const struct llama_idx_layer_view * idx_views = nullptr,
        size_t n_idx_views = 0u,
        const struct llama_recurrent_layer_view * recr_views = nullptr,
        size_t n_recr_views = 0u) noexcept;

// Pre-check budget/generation/residency BEFORE allocating and copying a hydrated snapshot into hydrated_cache.
// Sets *out_skipped_before_capture = true when capture was skipped without invoking llama_memory_seq_capture_hydrated_snapshot().
bool mongrelkv_try_cache_hydrated_snapshot(
        llama_memory_t mem,
        llama_seq_id seq_id,
        int32_t pos_offset,
        uint32_t n_tokens,
        uint32_t n_layers,
        size_t min_snapshot_bytes,
        const std::string & tenant_id,
        const std::string & sha256,
        uint32_t crc32,
        const mongrelkv_hydrated_cache_key & hyd_key,
        mongrelkv_hydrated_cache * hydrated_cache,
        bool * out_skipped_before_capture = nullptr);

bool mongrelkv_inject_page_into_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        const mongrelkv_stored_page & page,
        const mongrelkv_inject_options & opts,
        mongrelkv_hydrated_cache * hydrated_cache,
        mongrelkv_inject_stats * out_stats,
        std::string & err,
        bool * out_kv_full = nullptr,
        bool * out_need_blob_reload = nullptr);

// Extract a live sequence's state from ctx and encode into the model's canonical page format:
// - Bolt / pure-attention -> MKKV v2 (scope_id=4 Bolt {5,11,17,23}, scope_id=8 generic_global pure-GQA, scope_id=9 generic_mla K-only MLA; GQA presets: "lastq8_restq4", "l23q8_restq4", "bf16", "int8", "int4"; MLA presets: "int8", "bf16", 4-bit rejected unless LLAMA_MONGRELKV_ALLOW_MLA_INT4=1).
// - Cascade 3 hybrid -> CHSP v1/v2 (presets: "chsp_k8v4_l5k4v8", "chsp_k8v4_l5k4v8_rec8", "chsp_v1", "chsp_v2_int8", "chsp_v2_bf16").
// - Qwen4 hybrid -> MHSP v1/v2 (presets: "mhsp_v2_k4v8_l35q8_rec8", "mhsp_v1", "mhsp_v2_int8", "mhsp_v2_bf16"; prefix_tokens with len == n_tokens required for PLE and prefix_token_sha256).
bool mongrelkv_extract_from_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        std::vector<uint8_t> & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err);

bool mongrelkv_extract_from_context(
        const struct llama_model * model,
        struct llama_context * ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        mongrelkv_byte_buf & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err);

// Extract a live sequence's state directly from an already-synchronized llama_memory_t handle
// (used internally by mongrelkv_extract_from_context() and focused unit tests; optional
// vocab_size_override is only consulted when model has no loaded vocabulary, e.g. synthetic test models).
bool mongrelkv_extract_from_memory(
        const struct llama_model * model,
        llama_memory_t mem,
        uint32_t n_ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        std::vector<uint8_t> & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err,
        uint32_t vocab_size_override = 0u);

bool mongrelkv_extract_from_memory(
        const struct llama_model * model,
        llama_memory_t mem,
        uint32_t n_ctx,
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const std::string & quant_preset,
        const std::vector<llama_token> & prefix_tokens,
        mongrelkv_byte_buf & out_blob,
        mongrelkv_page_summary * out_summary,
        std::string & err,
        uint32_t vocab_size_override = 0u);

// Thread-safe, bounded, namespace-partitioned in-memory store for resident MongrelKV pages (supports MKKV v1/v2, CHSP v1/v2, and MHSP v1/v2).
// Note: tenant_id partitions handles into logical namespaces within a trusted single-service deployment; llama-server's API key authorizes access to the service rather than binding independent per-tenant authentication principals.
class mongrelkv_page_store {
public:
    explicit mongrelkv_page_store(
            size_t max_bytes   = MONGRELKV_DEFAULT_CACHE_BYTES,
            size_t max_entries = MONGRELKV_DEFAULT_CACHE_ENTRIES);

    // Put a validated MongrelKV / CHSP / MHSP blob for tenant_id.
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

    // Pre-check store admission before copying a verified binary payload:
    //   200: identical (tenant_id, handle, sha256, crc32, size) already stored (returned in out_existing)
    //   409: handle exists for tenant with different digest
    //   507: capacity exceeded (entries or bytes)
    //   0:   admissible as a new entry (caller still calls put_verified() atomically under mutex)
    int check_put_admission(
            const std::string & tenant_id,
            const std::string & handle,
            const std::string & sha256,
            uint32_t crc32,
            size_t blob_bytes,
            std::shared_ptr<const mongrelkv_stored_page> & out_existing,
            std::string & err) const;

    // Admit an already single-pass-verified page into the store (zero redundant parse, numeric scan, or hash).
    int put_verified(
            const std::string & tenant_id,
            const std::string & requested_handle,
            const std::shared_ptr<const mongrelkv_stored_page> & verified_page,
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

    size_t   total_bytes() const;
    size_t   entry_count() const;
    size_t   max_bytes()   const { return max_bytes_; }
    uint64_t generation()  const;

private:
    size_t max_bytes_;
    size_t max_entries_;

    mutable std::mutex mutex_;
    uint64_t generation_ = 1;
    size_t   cur_bytes_  = 0;
    std::map<std::pair<std::string, std::string>, std::shared_ptr<const mongrelkv_stored_page>> entries_;
};

// Thread-safe RAII global in-flight byte cap for queued inline mongrel_kv_v2_b64 requests.
class mongrelkv_inline_budget {
public:
    struct lease_handle {
        std::shared_ptr<std::atomic<size_t>> counter;
        std::atomic<size_t>                  bytes{0u};

        lease_handle(std::shared_ptr<std::atomic<size_t>> c, size_t b) noexcept
            : counter(std::move(c)), bytes(b) {}

        ~lease_handle() {
            const size_t rem = bytes.exchange(0u, std::memory_order_acq_rel);
            if (rem > 0u && counter) {
                counter->fetch_sub(rem, std::memory_order_release);
            }
        }

        lease_handle(const lease_handle &) = delete;
        lease_handle & operator=(const lease_handle &) = delete;

        // Atomically release excess leased bytes (e.g. after in-place base64 decode shrinks below upper bound).
        void shrink_to(size_t new_bytes) noexcept {
            size_t cur = bytes.load(std::memory_order_acquire);
            while (new_bytes < cur) {
                if (bytes.compare_exchange_weak(
                        cur, new_bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    if (counter) {
                        counter->fetch_sub(cur - new_bytes, std::memory_order_release);
                    }
                    break;
                }
            }
        }
    };

    explicit mongrelkv_inline_budget(size_t max_bytes = MONGRELKV_DEFAULT_CACHE_BYTES)
        : max_bytes_(max_bytes),
          cur_bytes_(std::make_shared<std::atomic<size_t>>(0)) {}

    bool try_acquire(size_t bytes, std::shared_ptr<void> & out_lease);
    bool try_acquire_resizable(size_t bytes, std::shared_ptr<lease_handle> & out_lease);

    size_t cur_bytes() const { return cur_bytes_->load(std::memory_order_relaxed); }
    size_t max_bytes() const { return max_bytes_; }

private:
    size_t max_bytes_;
    std::shared_ptr<std::atomic<size_t>> cur_bytes_;
};
