#include "xdna-overlay.h"

#include <fstream>
#include <sstream>

namespace {

const uint32_t XDNA_MANIFEST_VERSION = 1;
const uint32_t XDNA_MAX_ARRAY_COLS   = 64;
const uint32_t XDNA_MAX_ARRAY_ROWS   = 32;
const uint32_t XDNA_MAX_MEM_ROWS     = 8;
const uint32_t XDNA_MAX_TILE_DIM     = 65536;
const uint32_t XDNA_MAX_BAND_WORDS   = 0x1ffffu;
const uint32_t XDNA_MAX_CORE_ROWS    = 16;
const uint32_t XDNA_MAX_CORE_COLUMNS = 64;
const uint32_t XDNA_MAX_STREAMS      = 64;

bool xdna_overlay_read_u32(std::istringstream & words, uint32_t & out) {
    std::string token;
    if (!(words >> token) || token.empty()) {
        return false;
    }
    uint64_t value = 0;
    for (char ch : token) {
        if (ch < '0' || ch > '9') {
            return false;
        }
        value = value * 10 + uint64_t(ch - '0');
        if (value > UINT32_MAX) {
            return false;
        }
    }
    out = uint32_t(value);
    return true;
}

bool xdna_overlay_no_extra(std::istringstream & words) {
    std::string extra;
    return !(words >> extra);
}

// puts a stream at its number, growing the list
bool xdna_overlay_set_stream(std::vector<xdna_overlay_stream> & streams,
                             uint32_t                           number,
                             uint32_t                           column,
                             uint32_t                           channel) {
    if (number >= XDNA_MAX_STREAMS || column > 255 || channel > 255) {
        return false;
    }
    if (streams.size() <= number) {
        streams.resize(number + 1, xdna_overlay_stream{ 255, 255 });
    }
    streams[number] = { uint8_t(column), uint8_t(channel) };
    return true;
}

bool xdna_overlay_complete(const std::vector<xdna_overlay_stream> & streams) {
    for (const xdna_overlay_stream & stream : streams) {
        if (stream.column == 255) {
            return false;
        }
    }
    return !streams.empty();
}

}  // namespace

bool xdna_overlay::load(const std::string & path, std::string & error) {
    std::ifstream file(path);
    if (!file) {
        error = "cannot open the manifest " + path;
        return false;
    }
    std::ostringstream buffer;
    buffer << file.rdbuf();
    return load_text(buffer.str(), path, error);
}

bool xdna_overlay::load_text(const std::string & text, const std::string & path, std::string & error) {
    std::istringstream file(text);
    *this = xdna_overlay();

    // the cores come in any order: keep them with their place until all are read
    struct xdna_placed_core {
        uint32_t          row;
        uint32_t          column;
        xdna_overlay_core core;
    };

    std::vector<xdna_placed_core> placed_arr;
    std::vector<bool>             band_seen;

    bool        has_version = false;
    std::string line;
    uint32_t    line_number = 0;
    while (std::getline(file, line)) {
        line_number++;
        std::istringstream words(line);
        std::string        key;
        if (!(words >> key) || key[0] == '#') {
            continue;
        }
        bool ok = true;
        if (key == "xdna2-overlay") {
            uint32_t version = 0;
            ok               = xdna_overlay_read_u32(words, version) && version == XDNA_MANIFEST_VERSION &&
                 xdna_overlay_no_extra(words);
            has_version = ok;
        } else if (key == "array") {
            ok = xdna_overlay_read_u32(words, columns) && xdna_overlay_read_u32(words, rows) &&
                 xdna_overlay_read_u32(words, memory_rows) && columns <= XDNA_MAX_ARRAY_COLS &&
                 rows <= XDNA_MAX_ARRAY_ROWS && memory_rows <= XDNA_MAX_MEM_ROWS && xdna_overlay_no_extra(words);
        } else if (key == "kernel") {
            ok = bool(words >> kernel) && xdna_overlay_no_extra(words);
        } else if (key == "layout") {
            std::string name;
            ok     = bool(words >> name) && (name == "rows" || name == "columns") && xdna_overlay_no_extra(words);
            layout = name == "columns" ? XDNA_GEMM_LAYOUT_COLUMNS : XDNA_GEMM_LAYOUT_ROWS;
        } else if (key == "tile") {
            ok = xdna_overlay_read_u32(words, tile_m) && xdna_overlay_read_u32(words, tile_k) &&
                 xdna_overlay_read_u32(words, tile_n) && tile_m <= XDNA_MAX_TILE_DIM && tile_k <= XDNA_MAX_TILE_DIM &&
                 tile_n <= XDNA_MAX_TILE_DIM && xdna_overlay_no_extra(words);
        } else if (key == "fixed") {
            ok = xdna_overlay_read_u32(words, fixed_k) && xdna_overlay_read_u32(words, fixed_n) &&
                 fixed_k <= XDNA_MAX_TILE_DIM && fixed_n <= XDNA_MAX_TILE_DIM && xdna_overlay_no_extra(words);
        } else if (key == "output") {
            std::string name;
            ok = bool(words >> name) && (name == "f32" || name == "bf16" || name == "bfp16") &&
                 xdna_overlay_no_extra(words);
            output = name == "bf16"  ? XDNA_GEMM_OUTPUT_BF16 :
                     name == "bfp16" ? XDNA_GEMM_OUTPUT_BFP16 :
                                       XDNA_GEMM_OUTPUT_F32;
        } else if (key == "split") {
            ok = xdna_overlay_read_u32(words, split) && (split == 1 || split == 2) && xdna_overlay_no_extra(words);
        } else if (key == "gdn") {
            ok = xdna_overlay_read_u32(words, gdn) && gdn <= 1 && xdna_overlay_no_extra(words);
        } else if (key == "rows") {
            ok = xdna_overlay_read_u32(words, rows_c) && rows_c <= 1 && xdna_overlay_no_extra(words);
        } else if (key == "comp") {
            ok = xdna_overlay_read_u32(words, comp_b) && comp_b <= 1 && xdna_overlay_no_extra(words);
        } else if (key == "core") {
            uint32_t row = 0, column = 0, tile_column = 0, tile_row = 0, address = 0, lock_number = 0;
            ok = xdna_overlay_read_u32(words, row) && xdna_overlay_read_u32(words, column) &&
                 xdna_overlay_read_u32(words, tile_column) && xdna_overlay_read_u32(words, tile_row) &&
                 xdna_overlay_read_u32(words, address) && xdna_overlay_read_u32(words, lock_number) &&
                 row < XDNA_MAX_CORE_ROWS && column < XDNA_MAX_CORE_COLUMNS && tile_column <= 255 && tile_row <= 255 &&
                 xdna_overlay_no_extra(words);
            if (ok) {
                placed_arr.push_back({
                    row, column, { uint8_t(tile_column), uint8_t(tile_row), address, lock_number }
                });
            }
        } else if (key == "stream") {
            std::string name;
            uint32_t    number = 0, column = 0, channel = 0;
            ok = bool(words >> name) && xdna_overlay_read_u32(words, number) && xdna_overlay_read_u32(words, column) &&
                 xdna_overlay_read_u32(words, channel) && xdna_overlay_no_extra(words);
            if (ok && name == "A") {
                ok = xdna_overlay_set_stream(streams_a, number, column, channel);
            } else if (ok && name == "B") {
                ok = xdna_overlay_set_stream(streams_b, number, column, channel);
            } else if (ok && name == "C") {
                ok = xdna_overlay_set_stream(streams_c, number, column, channel);
            } else if (ok && name == "D") {
                ok = xdna_overlay_set_stream(streams_d, number, column, channel);
            } else {
                ok = false;
            }
        } else if (key == "capacity") {
            ok = xdna_overlay_read_u32(words, band_words) && band_words <= XDNA_MAX_BAND_WORDS &&
                 xdna_overlay_no_extra(words);
        } else if (key == "band") {
            uint32_t values[9] = {};
            for (uint32_t i = 0; ok && i < 9; i++) {
                ok = xdna_overlay_read_u32(words, values[i]) && values[i] <= 255;
            }
            ok = ok && values[0] < XDNA_MAX_STREAMS && xdna_overlay_no_extra(words);
            if (ok) {
                if (bands.size() <= values[0]) {
                    bands.resize(values[0] + 1);
                    band_seen.resize(values[0] + 1, false);
                }
                xdna_overlay_band & band = bands[values[0]];
                band.tile_column         = uint8_t(values[1]);
                band.tile_row            = uint8_t(values[2]);
                band.channel_in          = uint8_t(values[3]);
                band.descriptor_in       = uint8_t(values[4]);
                band.channel_out         = uint8_t(values[5]);
                band.descriptor_out      = uint8_t(values[6]);
                band.lock_free           = uint8_t(values[7]);
                band.lock_full           = uint8_t(values[8]);
                band_seen[values[0]]     = true;
            }
        } else {
            ok = false;
        }
        if (!ok) {
            error = path + ": line " + std::to_string(line_number) + " is not understood";
            return false;
        }
    }
    for (bool seen : band_seen) {
        if (!seen) {
            error = path + ": the band of a stream of A is missing in the manifest";
            return false;
        }
    }
    if (!bands.empty() && (bands.size() != streams_a.size() || band_words == 0)) {
        error = path + ": the bands of the manifest do not match its streams of A";
        return false;
    }

    if (!has_version || columns == 0 || rows == 0 || tile_m == 0 || tile_k == 0 || tile_n == 0) {
        error = path + ": the manifest is not complete";
        return false;
    }
    for (const xdna_placed_core & placed : placed_arr) {
        core_rows    = placed.row + 1 > core_rows ? placed.row + 1 : core_rows;
        core_columns = placed.column + 1 > core_columns ? placed.column + 1 : core_columns;
    }
    if (placed_arr.empty() || placed_arr.size() != size_t(core_rows) * core_columns) {
        error = path + ": the cores of the manifest do not fill a grid";
        return false;
    }
    cores.assign(placed_arr.size(), xdna_overlay_core());
    std::vector<bool> seen_arr(placed_arr.size(), false);
    for (const xdna_placed_core & placed : placed_arr) {
        const size_t at = size_t(placed.row) * core_columns + placed.column;
        if (seen_arr[at]) {
            error = path + ": a core appears twice in the manifest";
            return false;
        }
        seen_arr[at] = true;
        cores[at]    = placed.core;
    }
    if (!xdna_overlay_complete(streams_a) || !xdna_overlay_complete(streams_b) || !xdna_overlay_complete(streams_c) ||
        (split == 2 && !xdna_overlay_complete(streams_d))) {
        error = path + ": a stream is missing in the manifest";
        return false;
    }
    // the halves of B are joined in the memory tiles of the layout "columns", and only there go the streams D
    if ((split == 2 && (layout != XDNA_GEMM_LAYOUT_COLUMNS || streams_d.size() != core_columns ||
                        streams_b.size() != size_t(core_rows) * split || core_rows < 2)) ||
        (split == 1 && !streams_d.empty())) {
        error = path + ": the streams of the manifest do not match its split";
        return false;
    }
    // the rows of C come from the tiles that a memory tile joins, as the bytes of C a sum takes
    if (rows_c == 1 && (split != 1 || layout != XDNA_GEMM_LAYOUT_COLUMNS || output == XDNA_GEMM_OUTPUT_BFP16)) {
        error = path + ": rows of C need C in bf16 or f32, the layout columns and no split";
        return false;
    }
    return true;
}

bool xdna_overlay::init_emulated_npu2(std::string & error) {
    std::ostringstream manifest;
    manifest << "xdna2-overlay 1\n"
             << "array 8 6 1\n"
             << "kernel xdna2_mm_bfp16_s3\n"
             << "layout columns\n"
             << "tile 64 128 64\n"
             << "fixed 0 0\n"
             << "output bf16\n"
             << "split 1\n"
             << "gdn 1\n"
             << "rows 1\n"
             << "comp 1\n";
    for (uint32_t r = 0; r < 4; r++) {
        for (uint32_t c = 0; c < 8; c++) {
            manifest << "core " << r << " " << c << " " << c << " " << (r + 2) << " 30464 6\n";
        }
    }
    for (uint32_t c = 0; c < 8; c++) {
        manifest << "stream A " << c << " " << c << " 0\n";
    }
    const uint32_t b_cols[4] = { 3, 2, 4, 1 };
    for (uint32_t r = 0; r < 4; r++) {
        manifest << "stream B " << r << " " << b_cols[r] << " 1\n";
    }
    for (uint32_t c = 0; c < 8; c++) {
        manifest << "stream C " << c << " " << c << " 0\n";
    }
    manifest << "capacity 73728\n";
    for (uint32_t c = 0; c < 8; c++) {
        const uint32_t bd_out = (c >= 1 && c <= 4) ? 11 : 5;
        manifest << "band " << c << " " << c << " 1 0 0 0 " << bd_out << " 0 1\n";
    }
    return load_text(manifest.str(), "built-in-npu2", error);
}
