// Unit test for the CIRUPLE1 PLE sidecar reader (engine#3853).
//
// The fixture is built here, not downloaded: three shards of Q8_0 rows (a row's block scale says which
// shard it came from), correct trailers with the SHA-256 over the row region, a shard list that states
// the row order, and a manifest shaped like the publisher's. The test proves the reader decodes
// bit-exactly, maps a global row id to the shard the manifest names, caches, and refuses tampering, a
// shard list that does not add up and a path-shaped file name.
//
// With ONEBIT_PLE_SIDECAR=<dir> set, the same binary additionally opens a real sidecar (manifest and
// file sizes only, no page reads) so a box run can prove the geometry of the published artifact.

#include "models/qwen4exp-ple-sidecar.h"

#include "hash/hash.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;

static int failures = 0;

static void ok(const std::string & what, bool cond) {
    std::printf("%s %s\n", cond ? "ok  " : "FAIL", what.c_str());
    if (!cond) {
        ++failures;
    }
}

static void expect_throw(const std::string & what, const std::function<void()> & fn, const char * needle = nullptr) {
    try {
        fn();
        ok(what + " (expected a throw, got none)", false);
    } catch (const std::exception & e) {
        const std::string msg = e.what();
        const bool match = needle == nullptr || msg.find(needle) != std::string::npos;
        std::printf("%s %s: %s\n", match ? "ok  " : "FAIL", what.c_str(), msg.c_str());
        if (!match) {
            ++failures;
        }
    }
}

static void put_le16(std::vector<unsigned char> & b, size_t at, uint16_t v) {
    b[at] = (unsigned char) (v & 0xff);
    b[at + 1] = (unsigned char) (v >> 8);
}
static void put_le32(std::vector<unsigned char> & b, size_t at, uint32_t v) {
    for (int i = 0; i < 4; ++i) {
        b[at + i] = (unsigned char) ((v >> (8 * i)) & 0xff);
    }
}
static void put_le64(std::vector<unsigned char> & b, size_t at, uint64_t v) {
    for (int i = 0; i < 8; ++i) {
        b[at + i] = (unsigned char) ((v >> (8 * i)) & 0xff);
    }
}

struct fixture {
    fs::path dir;
    uint64_t shards         = 3;
    uint64_t rows_per_shard = 12;      // 36 rows in total
    uint64_t rows_per_page  = 29;
    uint64_t row_dim        = 128;
    uint64_t row_bytes      = 136;
    uint64_t row_region     = 4000;
    uint64_t trailer        = 96;
    uint64_t page_bytes     = 4096;
    uint64_t pages          = 2;       // 29 + 7
    uint64_t total_rows     = 36;
    uint64_t final_rows     = 7;
    float    scale          = 0.5f;    // bf16 0x3f00

    int8_t q(uint64_t row, uint64_t b, uint64_t j) const {
        return (int8_t) ((row * 7 + b * 3 + j) % 11 - 5);
    }

    // block scale of a row = the shard number + 1, so a decoded value says which shard it came from
    float row_scale(uint64_t row) const {
        return (float) (row / rows_per_shard + 1);
    }

    static uint16_t f16(float d) {
        uint32_t bits32;
        std::memcpy(&bits32, &d, 4);
        const uint32_t sign = (bits32 >> 16) & 0x8000;
        const int32_t  exp  = (int32_t) ((bits32 >> 23) & 0xff) - 127 + 15;
        const uint32_t mant = (bits32 >> 13) & 0x3ff;
        return (uint16_t) (sign | ((uint32_t) exp << 10) | mant);
    }

    std::vector<unsigned char> make_page(uint64_t page_index) const {
        std::vector<unsigned char> p(page_bytes, 0);
        const uint64_t n = (page_index + 1 == pages) ? final_rows : rows_per_page;
        const uint64_t first_row = page_index * rows_per_page;
        for (uint64_t r = 0; r < n; ++r) {
            const uint64_t row = first_row + r;
            const uint16_t d16 = f16(row_scale(row));
            unsigned char * rowp = p.data() + r * row_bytes;
            for (uint64_t b = 0; b < row_dim / 32; ++b) {
                unsigned char * blk = rowp + b * 34;
                blk[0] = (unsigned char) (d16 & 0xff);
                blk[1] = (unsigned char) (d16 >> 8);
                for (uint64_t j = 0; j < 32; ++j) {
                    blk[2 + j] = (unsigned char) q(row, b, j);
                }
            }
        }
        unsigned char * t = p.data() + row_region;
        std::memcpy(t, "CIRUPLE1", 8);
        put_le32(p, row_region + 8, 1);
        put_le32(p, row_region + 12, 0);
        put_le64(p, row_region + 16, page_index);
        put_le16(p, row_region + 24, (uint16_t) n);
        put_le16(p, row_region + 26, (uint16_t) row_bytes);
        put_le32(p, row_region + 28, (uint32_t) (n * row_bytes));
        const std::string h = hash_sha256_hex(p.data(), row_region);
        for (size_t i = 0; i < 32; ++i) {
            unsigned v = 0;
            std::sscanf(h.substr(2 * i, 2).c_str(), "%02x", &v);
            t[32 + i] = (unsigned char) v;
        }
        return p;
    }

    float expected(uint64_t row, uint64_t col) const {
        const uint64_t b = col / 32;
        const uint64_t j = col % 32;
        return scale * row_scale(row) * (float) q(row, b, j);
    }

    std::string shard_json(uint64_t n_shards, uint64_t rows_each) const {
        std::string w = "\"tensors\":{\"scale\":{\"dtype\":\"BF16\",\"shape\":[1],\"data_length\":2,"
                        "\"payload_sha256\":\"" + std::string(64, '0') + "\"},\"weights\":[";
        for (uint64_t i = 0; i < n_shards; ++i) {
            if (i) w += ",";
            w += "{\"name\":\"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_" +
                 std::to_string(i) + ".weight\",\"dtype\":\"Q8_0\",\"shape\":[" +
                 std::to_string(rows_each) + "," + std::to_string(row_dim) + "],\"data_length\":" +
                 std::to_string(rows_each * row_bytes) + ",\"payload_sha256\":\"" + std::string(64, '0') + "\"}";
        }
        return w + "]},";
    }

    void write_manifest(uint64_t declared_rows_per_page, uint64_t declared_shards, uint64_t declared_rows_each,
                        const std::string & payload_name = "ple.payload.bin") const {
        std::string m = "{";
        m += "\"schema\":\"ciru.qwen4-35b-a3b.ple-sidecar-manifest.v1\",";
        m += "\"counts\":{\"source_shards\":" + std::to_string(declared_shards) +
             ",\"rows_per_source_shard\":" + std::to_string(declared_rows_each) +
             ",\"total_rows\":" + std::to_string(total_rows) + ",\"page_count\":" + std::to_string(pages) + "},";
        m += "\"format\":{\"name\":\"CIRUPLE1\",\"magic_ascii\":\"CIRUPLE1\",\"version\":1,\"flags\":0,";
        m += "\"encoding\":\"Q8_0\",\"row_dim\":" + std::to_string(row_dim) +
             ",\"page_size_bytes\":" + std::to_string(page_bytes) +
             ",\"rows_per_page\":" + std::to_string(declared_rows_per_page) +
             ",\"row_bytes\":" + std::to_string(row_bytes) +
             ",\"row_region_bytes\":" + std::to_string(row_region) +
             ",\"trailer_bytes\":" + std::to_string(trailer) +
             ",\"trailer_struct\":\"<8sIIQHHI32s32s\"," +
             "\"reserved_trailer_bytes\":32,\"row_straddling\":false," +
             "\"final_page_valid_rows\":" + std::to_string(final_rows) +
             ",\"final_unused_row_slots_zero_filled\":true," +
             "\"scale_storage\":\"separate exact two-byte BF16 scalar\"},";
        m += shard_json(declared_shards, declared_rows_each);
        m += "\"outputs\":{\"payload\":{\"name\":\"" + payload_name + "\",\"bytes\":" +
             std::to_string(pages * page_bytes) + ",\"sha256\":\"" + std::string(64, '0') + "\"},";
        m += "\"scale\":{\"name\":\"ple.scale.bf16\",\"bytes\":2,\"sha256\":\"" + std::string(64, '0') + "\"}}}";
        std::ofstream(dir / "ple.manifest.json", std::ios::binary) << m;
    }

    void build() const {
        fs::create_directories(dir);
        std::ofstream pl(dir / "ple.payload.bin", std::ios::binary);
        for (uint64_t i = 0; i < pages; ++i) {
            const auto p = make_page(i);
            pl.write((const char *) p.data(), (std::streamsize) p.size());
        }
        pl.close();
        std::ofstream sc(dir / "ple.scale.bf16", std::ios::binary);
        const unsigned char sb[2] = {0x00, 0x3f};   // bf16 0.5
        sc.write((const char *) sb, 2);
        sc.close();
        write_manifest(rows_per_page, shards, rows_per_shard);
    }
};

int main() {
    fixture fx;
    fx.dir = fs::temp_directory_path() / ("ple-sidecar-test-" + std::to_string(::getpid()));
    fs::remove_all(fx.dir);
    fx.build();

    {
        auto sc = qwen4exp_ple_sidecar::open(fx.dir.string());
        const auto & g = sc->geometry();
        ok("geometry: total_rows", g.total_rows == fx.total_rows);
        ok("geometry: page_count", g.page_count == fx.pages);
        ok("geometry: row_dim", g.row_dim == fx.row_dim);
        ok("scale is the BF16 value", std::fabs(sc->scale() - 0.5f) < 1e-9f);
        std::printf("     %s\n", sc->describe().c_str());

        // rows on both sides of a shard boundary and on the short final page
        const int32_t rows[] = {0, 11, 12, 23, 24, 35};
        const size_t n_rows = sizeof(rows) / sizeof(rows[0]);
        std::vector<float> got(n_rows * fx.row_dim, -12345.0f);
        sc->gather_rows(rows, n_rows, got.data());
        bool exact = true;
        for (size_t i = 0; i < n_rows; ++i) {
            for (uint64_t c = 0; c < fx.row_dim; ++c) {
                const float want = fx.expected((uint64_t) rows[i], c);
                if (std::memcmp(&want, &got[i * fx.row_dim + c], sizeof(float)) != 0) {
                    exact = false;
                    std::printf("     row %d col %llu: want %.9g got %.9g\n", rows[i],
                                (unsigned long long) c, (double) want,
                                (double) got[i * fx.row_dim + c]);
                    break;
                }
            }
        }
        ok("rows decode bit-exactly across shard boundaries and the final page", exact);

        // the row order itself: a row's block scale names its shard, so this proves the payload is the
        // shards concatenated in the manifest's order rather than some other layout
        bool order = true;
        for (size_t i = 0; i < n_rows; ++i) {
            const float v    = got[i * fx.row_dim];
            const float want = fx.scale * fx.row_scale((uint64_t) rows[i]) * (float) fx.q((uint64_t) rows[i], 0, 0);
            if (std::fabs(v - want) > 1e-6f) {
                order = false;
            }
        }
        ok("a global row id lands in the shard the manifest names (row order)", order);

        const auto st0 = sc->get_stats();
        sc->gather_rows(rows, 1, got.data());   // page 0 again
        const auto st1 = sc->get_stats();
        ok("second read of a cached page is a cache hit", st1.cache_hits > st0.cache_hits);
        ok("every page was read from disk", st1.pages_read == fx.pages);

        expect_throw("row id past total_rows is refused", [&] {
            const int32_t bad = (int32_t) fx.total_rows;
            float out[128];
            sc->gather_rows(&bad, 1, out);
        });
        expect_throw("negative row id is refused", [&] {
            const int32_t bad = -1;
            float out[128];
            sc->gather_rows(&bad, 1, out);
        });
    }

    // A flipped byte inside the row region must fail the page checksum, not decode silently.
    {
        const fs::path pl = fx.dir / "ple.payload.bin";
        std::fstream f(pl, std::ios::in | std::ios::out | std::ios::binary);
        f.seekp(100);
        char c;
        f.seekg(100);
        f.read(&c, 1);
        c = (char) (c ^ 0x40);
        f.seekp(100);
        f.write(&c, 1);
        f.close();

        auto sc = qwen4exp_ple_sidecar::open(fx.dir.string());
        expect_throw("corrupted page is refused with a checksum error", [&] {
            const int32_t r = 0;
            float out[128];
            sc->gather_rows(&r, 1, out);
        }, "SHA-256");
        ok("checksum failure is counted", sc->get_stats().checksum_failures == 1);
        fx.build();   // restore
    }

    // A manifest whose geometry does not describe its own pages is refused at open.
    {
        fx.write_manifest(fx.rows_per_page - 1, fx.shards, fx.rows_per_shard);
        expect_throw("manifest geometry that does not add up is refused", [&] {
            auto sc = qwen4exp_ple_sidecar::open(fx.dir.string());
        });
        fx.write_manifest(fx.rows_per_page, fx.shards, fx.rows_per_shard);
    }

    // A shard list that does not add up to total_rows is refused: the row order would be a guess.
    {
        fx.write_manifest(fx.rows_per_page, fx.shards, fx.rows_per_shard - 1);
        expect_throw("a shard list that does not add up is refused", [&] {
            auto sc = qwen4exp_ple_sidecar::open(fx.dir.string());
        }, "rows");
        fx.write_manifest(fx.rows_per_page, fx.shards, fx.rows_per_shard);
    }

    // A file name is a name in the sidecar directory, never a path.
    {
        fx.write_manifest(fx.rows_per_page, fx.shards, fx.rows_per_shard, "../ple.payload.bin");
        expect_throw("a path-shaped payload name is refused", [&] {
            auto sc = qwen4exp_ple_sidecar::open(fx.dir.string());
        }, "outside the sidecar directory");
        fx.write_manifest(fx.rows_per_page, fx.shards, fx.rows_per_shard);
    }

    // A missing scale file is refused, not defaulted to 1.0.
    {
        const fs::path sp = fx.dir / "ple.scale.bf16";
        fs::rename(sp, sp.string() + ".bak");
        expect_throw("missing scale file is refused", [&] {
            auto sc = qwen4exp_ple_sidecar::open(fx.dir.string());
        });
        fs::rename(sp.string() + ".bak", sp);
    }

    // Optional: the published artifact, on a machine that has it.
    if (const char * real = std::getenv("ONEBIT_PLE_SIDECAR")) {
        try {
            auto sc = qwen4exp_ple_sidecar::open(real);
            std::printf("ok   published sidecar opens: %s\n", sc->describe().c_str());
        } catch (const std::exception & e) {
            std::printf("FAIL published sidecar %s: %s\n", real, e.what());
            ++failures;
        }
    }

    fs::remove_all(fx.dir);
    std::printf("%d failure(s)\n", failures);
    return failures == 0 ? 0 : 1;
}
