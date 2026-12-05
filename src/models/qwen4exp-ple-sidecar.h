#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// CIRUPLE1 paged PLE sidecar (engine#3853).
//
// A qwen4exp checkpoint can ship its per-layer (n-gram) embedding table outside the GGUF, in
// <dir>/ple.payload.bin: 4096-byte pages, 29 rows of 136 bytes (Q8_0, 128 values) each, a 96-byte
// trailer carrying the magic, the absolute page index, the valid-row count and a SHA-256 over the
// row region, and one global BF16 scale in <dir>/ple.scale.bf16. <dir>/ple.manifest.json states the
// geometry and the hashes. The format is fully described by the publisher and the reader below is
// derived from that description; nothing here is guessed from a binary.
//
// The reader verifies every page it touches, decodes a row exactly as ggml dequantises Q8_0 (d16 *
// global scale, then the int8), and caches pages in a small LRU so a decode step's 16 lookups cost
// at most 16 reads.

struct qwen4exp_ple_geometry {
    uint64_t total_rows          = 0;
    uint64_t rows_per_page       = 0;
    uint64_t row_dim             = 0;   // values per row (128 for the Q8_0 variant)
    uint64_t row_bytes           = 0;   // encoded bytes per row (136 for Q8_0/128)
    uint64_t row_region_bytes    = 0;   // rows area of a page (4000 here)
    uint64_t trailer_bytes       = 0;   // 96
    uint64_t page_bytes          = 0;   // 4096
    uint64_t page_count          = 0;
    uint64_t final_page_valid_rows = 0;
};

class qwen4exp_ple_sidecar {
public:
    struct stats {
        uint64_t pages_read       = 0;
        uint64_t cache_hits       = 0;
        uint64_t checksum_failures = 0;
    };

    // dir holds ple.manifest.json, ple.payload.bin and ple.scale.bf16.
    // cache_pages bounds the page cache; 512 pages = 2 MiB.
    static std::unique_ptr<qwen4exp_ple_sidecar> open(const std::string & dir, size_t cache_pages = 512);

    ~qwen4exp_ple_sidecar();

    qwen4exp_ple_sidecar(const qwen4exp_ple_sidecar &) = delete;
    qwen4exp_ple_sidecar & operator=(const qwen4exp_ple_sidecar &) = delete;

    const qwen4exp_ple_geometry & geometry() const;
    float scale() const;
    std::string describe() const;

    // Decodes count rows (global row ids, as the PLE index builder produces them) into out, which
    // holds count * row_dim floats. Throws on a malformed page, a checksum mismatch or a bad id.
    void gather_rows(const int32_t * row_ids, size_t count, float * out) const;

    // Reads and checks every page. Slow (the payload is tens of GB); for a --verify run, not for a load.
    void verify_all() const;

    stats get_stats() const;

private:
    struct impl;
    explicit qwen4exp_ple_sidecar(std::unique_ptr<impl> p);
    std::unique_ptr<impl> p;
};
