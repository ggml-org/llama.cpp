#pragma once

// Placement metadata for an AIE2P prompt GEMM/GDN overlay (xdna2-overlay 1), parsed from its text manifest.

#include <cstdint>
#include <string>
#include <vector>

enum xdna_gemm_layout {
    XDNA_GEMM_LAYOUT_ROWS,     // A to the rows of cores, B to the columns
    XDNA_GEMM_LAYOUT_COLUMNS,  // A to the columns of cores, B to the rows
};

// how the sums of C come back
enum xdna_gemm_output {
    XDNA_GEMM_OUTPUT_F32,    // 32-bit floats
    XDNA_GEMM_OUTPUT_BF16,   // rounded to bfloat16, to the nearest and ties to even
    XDNA_GEMM_OUTPUT_BFP16,  // rounded to block floating point, every 8 rows of an output with one exponent
};

// one core of the overlay
struct xdna_overlay_core {
    uint8_t  tile_column = 0;
    uint8_t  tile_row    = 0;
    uint32_t parameters  = 0;  // address, in the data memory of the tile, of its runtime parameters (two, or four)
    uint32_t lock        = 0;  // lock that lets it start once the parameters are written
};

// one stream between the host and the array: a channel of a shim tile
struct xdna_overlay_stream {
    uint8_t column  = 0;
    uint8_t channel = 0;
};

// the memory tile that keeps the band of A of one stream and repeats it to the cores
struct xdna_overlay_band {
    uint8_t tile_column    = 0;
    uint8_t tile_row       = 0;
    uint8_t channel_in     = 0;  // from the host
    uint8_t descriptor_in  = 0;
    uint8_t channel_out    = 0;  // to the cores
    uint8_t descriptor_out = 0;
    uint8_t lock_free      = 0;  // sends the band can still get before a new one may come in
    uint8_t lock_full      = 0;  // sends of the band still owed to the cores
};

struct xdna_overlay {
    uint32_t         columns     = 0;  // of the array
    uint32_t         rows        = 0;
    uint32_t         memory_rows = 0;
    std::string      kernel;
    xdna_gemm_layout layout       = XDNA_GEMM_LAYOUT_ROWS;
    uint32_t         tile_m       = 0;  // rows of A, values of K and columns of B that a core multiplies in one call
    uint32_t         tile_k       = 0;
    uint32_t         tile_n       = 0;
    uint32_t         fixed_k      = 0;  // sizes the overlay is built for; 0: any
    uint32_t         fixed_n      = 0;
    xdna_gemm_output output       = XDNA_GEMM_OUTPUT_F32;
    uint32_t         split        = 1;  // pieces of every tile of B; with 2, the last row of cores sends C straight
    uint32_t         gdn          = 0;  // 1: the cores can also run the recurrence of a gated delta net
    uint32_t         rows_c       = 0;  // 1: C holds row-major tile strips ("rows 1")
    uint32_t         comp_b       = 0;  // 1: cores can decode Q6_K (4-in-3) and Q8_0 weights ("comp 1")
    uint32_t         core_rows    = 0;  // rows and columns of cores
    uint32_t         core_columns = 0;
    std::vector<xdna_overlay_core>   cores;      // by rows of cores: [row * core_columns + column]
    std::vector<xdna_overlay_stream> streams_a;  // host to array
    std::vector<xdna_overlay_stream> streams_b;  // host to array
    std::vector<xdna_overlay_stream> streams_c;  // array to host, through the memory tiles
    std::vector<xdna_overlay_stream> streams_d;  // array to host, the tiles of C of the last row of cores (split 2)
    std::vector<xdna_overlay_band>   bands;      // per stream of A, when their memory tiles can be set; else empty
    uint32_t                         band_words = 0;  // 32-bit words a band can have

    // Reads a manifest. False, with the reason in error, when it cannot be read or is not complete.
    bool load(const std::string & path, std::string & error);
    bool load_text(const std::string & text, const std::string & source, std::string & error);
    bool init_emulated_npu2(std::string & error);
};
