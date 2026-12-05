#include "qwen4exp-ple-sidecar.h"

#include "hash/hash.h"

#include <algorithm>
#include <cerrno>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <list>
#include <mutex>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

#include <nlohmann/json.hpp>

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

constexpr uint64_t kQ8_0Block   = 32;
constexpr uint64_t kQ8_0Bytes   = 34;

uint16_t load_le16(const unsigned char * d) {
    return (uint16_t) d[0] | ((uint16_t) d[1] << 8);
}

uint32_t load_le32(const unsigned char * d) {
    return (uint32_t) d[0] | ((uint32_t) d[1] << 8) | ((uint32_t) d[2] << 16) | ((uint32_t) d[3] << 24);
}

uint64_t load_le64(const unsigned char * d) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) {
        v |= (uint64_t) d[i] << (8 * i);
    }
    return v;
}

std::string to_hex(const unsigned char * d, size_t n) {
    static const char digits[] = "0123456789abcdef";
    std::string s(2 * n, '0');
    for (size_t i = 0; i < n; ++i) {
        s[2 * i]     = digits[d[i] >> 4];
        s[2 * i + 1] = digits[d[i] & 0x0f];
    }
    return s;
}

float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000) << 16;
    uint32_t exp  = (h >> 10) & 0x1f;
    uint32_t mant = h & 0x3ff;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            // subnormal: normalise
            exp = 127 - 15 + 1;
            while ((mant & 0x400) == 0) {
                mant <<= 1;
                --exp;
            }
            mant &= 0x3ff;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15 + 127) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t) b << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ggml's Q8_0 dequantisation for one row: per 32 values, d = f16(block scale) * global scale,
// then value = d * q. The order matches ggml's dequantize_row_q8_0 so a sidecar row and the same
// row inside a GGUF produce bit-identical floats.
void decode_q8_0_row(const unsigned char * enc, float * out, uint64_t row_dim, float global_scale) {
    const uint64_t nb = row_dim / kQ8_0Block;
    for (uint64_t b = 0; b < nb; ++b) {
        const unsigned char * blk = enc + b * kQ8_0Bytes;
        const float d = f16_to_f32(load_le16(blk)) * global_scale;
        const int8_t * qs = (const int8_t *) (blk + 2);
        for (uint64_t j = 0; j < kQ8_0Block; ++j) {
            out[b * kQ8_0Block + j] = d * (float) qs[j];
        }
    }
}

[[noreturn]] void fail(const std::string & msg) {
    throw std::runtime_error("PLE sidecar: " + msg);
}

uint64_t require_uint(const json & root, const char * key, uint64_t expected_if_present) {
    if (!root.contains(key) || !root[key].is_number_unsigned()) {
        fail(std::string("manifest is missing unsigned '") + key + "'");
    }
    const uint64_t v = root[key].get<uint64_t>();
    if (expected_if_present != UINT64_MAX && v != expected_if_present) {
        fail(std::string("manifest '") + key + "' is " + std::to_string(v) +
             ", expected " + std::to_string(expected_if_present));
    }
    return v;
}

} // namespace

struct qwen4exp_ple_sidecar::impl {
    fs::path dir;
    qwen4exp_ple_geometry g;
    float scale = 1.0f;
    int fd = -1;

    mutable std::mutex mutex;
    mutable std::list<uint64_t> lru;   // front = most recent
    struct entry {
        std::list<uint64_t>::iterator it;
        std::vector<unsigned char> page;
    };
    mutable std::unordered_map<uint64_t, entry> cache;
    size_t capacity = 512;
    mutable stats st;

    ~impl() {
        if (fd >= 0) {
            ::close(fd);
        }
    }

    void read_page(uint64_t page_index, std::vector<unsigned char> & page) const {
        if (page_index >= g.page_count) {
            fail("page index " + std::to_string(page_index) + " is past page_count");
        }
        page.resize(g.page_bytes);
        const uint64_t off = page_index * g.page_bytes;
        size_t got = 0;
        while (got < g.page_bytes) {
            const ssize_t r = ::pread(fd, page.data() + got, (size_t) (g.page_bytes - got), (off_t) (off + got));
            if (r < 0) {
                if (errno == EINTR) {
                    continue;
                }
                fail("payload read failed at page " + std::to_string(page_index) + ": " + std::strerror(errno));
            }
            if (r == 0) {
                fail("short payload read at page " + std::to_string(page_index));
            }
            got += (size_t) r;
        }
        ++st.pages_read;
        validate_page(page, page_index);
    }

    void validate_page(const std::vector<unsigned char> & page, uint64_t page_index) const {
        const unsigned char * f = page.data() + g.row_region_bytes;

        if (std::memcmp(f, "CIRUPLE1", 8) != 0) {
            fail("page " + std::to_string(page_index) + ": magic is not CIRUPLE1");
        }
        if (load_le32(f + 8) != 1) {
            fail("page " + std::to_string(page_index) + ": format version is not 1");
        }
        if (load_le32(f + 12) != 0) {
            fail("page " + std::to_string(page_index) + ": flags are not zero");
        }
        if (load_le64(f + 16) != page_index) {
            fail("page " + std::to_string(page_index) + ": trailer names page " +
                 std::to_string(load_le64(f + 16)));
        }

        const uint64_t expect_rows = (page_index + 1 == g.page_count)
                ? g.final_page_valid_rows : g.rows_per_page;
        if (load_le16(f + 24) != expect_rows) {
            fail("page " + std::to_string(page_index) + ": valid-row count " +
                 std::to_string(load_le16(f + 24)) + ", expected " + std::to_string(expect_rows));
        }
        if (load_le16(f + 26) != g.row_bytes) {
            fail("page " + std::to_string(page_index) + ": row width " +
                 std::to_string(load_le16(f + 26)) + ", expected " + std::to_string(g.row_bytes));
        }
        if (load_le32(f + 28) != expect_rows * g.row_bytes) {
            fail("page " + std::to_string(page_index) + ": valid-byte count mismatch");
        }

        const std::string want = to_hex(f + 32, 32);
        const std::string got  = hash_sha256_hex(page.data(), g.row_region_bytes);
        if (want != got) {
            ++st.checksum_failures;
            fail("page " + std::to_string(page_index) + ": row-region SHA-256 mismatch (trailer " +
                 want.substr(0, 16) + "…, bytes " + got.substr(0, 16) + "…)");
        }

        for (size_t i = 64; i < g.trailer_bytes; ++i) {
            if (f[i] != 0) {
                fail("page " + std::to_string(page_index) + ": reserved trailer bytes are not zero");
            }
        }

        const uint64_t valid = expect_rows * g.row_bytes;
        for (uint64_t i = valid; i < g.row_region_bytes; ++i) {
            if (page[i] != 0) {
                fail("page " + std::to_string(page_index) + ": unused row-region bytes are not zero");
            }
        }
    }

    const std::vector<unsigned char> & page(uint64_t page_index) const {
        auto it = cache.find(page_index);
        if (it != cache.end()) {
            ++st.cache_hits;
            lru.splice(lru.begin(), lru, it->second.it);
            return it->second.page;
        }
        if (capacity == 0) {
            fail("page cache is empty");
        }
        if (cache.size() >= capacity) {
            const uint64_t victim = lru.back();
            lru.pop_back();
            cache.erase(victim);
        }
        std::vector<unsigned char> buf;
        read_page(page_index, buf);
        auto ins = cache.emplace(page_index, entry{lru.insert(lru.begin(), page_index), std::move(buf)});
        return ins.first->second.page;
    }
};

qwen4exp_ple_sidecar::qwen4exp_ple_sidecar(std::unique_ptr<impl> p) : p(std::move(p)) {}
qwen4exp_ple_sidecar::~qwen4exp_ple_sidecar() = default;

std::unique_ptr<qwen4exp_ple_sidecar> qwen4exp_ple_sidecar::open(const std::string & dir, size_t cache_pages) {
    auto im = std::make_unique<impl>();
    im->dir = dir;
    im->capacity = cache_pages;

    const fs::path mpath = im->dir / "ple.manifest.json";
    std::ifstream mf(mpath);
    if (!mf) {
        fail("cannot open " + mpath.string());
    }
    json m;
    try {
        m = json::parse(mf);
    } catch (const std::exception & e) {
        fail("manifest is not valid JSON: " + std::string(e.what()));
    }

    if (!m.contains("format") || !m.contains("counts") || !m.contains("outputs")) {
        fail("manifest lacks format/counts/outputs");
    }
    const json & f = m["format"];
    const json & c = m["counts"];

    if (f.value("name", std::string()) != "CIRUPLE1" || f.value("magic_ascii", std::string()) != "CIRUPLE1") {
        fail("manifest is not a CIRUPLE1 sidecar");
    }
    if (f.value("encoding", std::string()) != "Q8_0") {
        fail("unsupported encoding '" + f.value("encoding", std::string()) + "' (this reader decodes Q8_0)");
    }
    if (f.value("row_straddling", true)) {
        fail("row_straddling is true: a row may span pages, which this reader does not accept");
    }
    require_uint(f, "version", 1);
    require_uint(f, "flags", 0);

    auto & g = im->g;
    g.row_dim               = require_uint(f, "row_dim",               UINT64_MAX);
    g.row_bytes             = require_uint(f, "row_bytes",             UINT64_MAX);
    g.rows_per_page         = require_uint(f, "rows_per_page",         UINT64_MAX);
    g.row_region_bytes      = require_uint(f, "row_region_bytes",      UINT64_MAX);
    g.trailer_bytes         = require_uint(f, "trailer_bytes",         UINT64_MAX);
    g.page_bytes            = require_uint(f, "page_size_bytes",       UINT64_MAX);
    g.final_page_valid_rows = require_uint(f, "final_page_valid_rows", UINT64_MAX);
    g.total_rows            = require_uint(c, "total_rows",            UINT64_MAX);
    g.page_count            = require_uint(c, "page_count",            UINT64_MAX);

    if (g.row_dim % kQ8_0Block != 0 || g.row_bytes != (g.row_dim / kQ8_0Block) * kQ8_0Bytes) {
        fail("row geometry is not Q8_0: row_dim " + std::to_string(g.row_dim) + ", row_bytes " +
             std::to_string(g.row_bytes));
    }
    if (g.rows_per_page * g.row_bytes > g.row_region_bytes) {
        fail("rows_per_page * row_bytes exceeds the row region");
    }
    if (g.row_region_bytes + g.trailer_bytes != g.page_bytes) {
        fail("row region + trailer is not one page");
    }
    if (g.final_page_valid_rows == 0 || g.final_page_valid_rows > g.rows_per_page) {
        fail("final_page_valid_rows is out of range");
    }
    if ((g.page_count - 1) * g.rows_per_page + g.final_page_valid_rows != g.total_rows) {
        fail("page geometry does not add up to total_rows");
    }

    // Shard list (optional but checked when present): the payload is the 128 shards concatenated in order,
    // so the manifest has to say that the rows are contiguous and add up, and every shard has to describe
    // one full row of the same width. This is the only place the row order is asserted before a decode.
    if (m.contains("tensors") && m["tensors"].contains("weights")) {
        const json & w = m["tensors"]["weights"];
        if (!w.is_array() || w.empty()) {
            fail("tensors.weights is empty or not an array");
        }
        uint64_t rows_sum = 0;
        for (size_t i = 0; i < w.size(); ++i) {
            const json & e = w[i];
            const std::string name = e.value("name", std::string());
            const std::string tail = "shard_" + std::to_string(i) + ".weight";
            if (name.size() < tail.size() || name.compare(name.size() - tail.size(), tail.size(), tail) != 0) {
                fail("tensors.weights[" + std::to_string(i) + "] is not named shard_" + std::to_string(i) +
                     ".weight: row order is not stated");
            }
            if (!e.contains("shape") || !e["shape"].is_array() || e["shape"].size() != 2) {
                fail("tensors.weights[" + std::to_string(i) + "] has no 2-D shape");
            }
            const uint64_t rows = e["shape"][0].get<uint64_t>();
            const uint64_t dim  = e["shape"][1].get<uint64_t>();
            if (dim != g.row_dim) {
                fail("tensors.weights[" + std::to_string(i) + "] row width " + std::to_string(dim) +
                     " is not the format's " + std::to_string(g.row_dim));
            }
            if (e.value("data_length", (uint64_t) 0) != rows * g.row_bytes) {
                fail("tensors.weights[" + std::to_string(i) + "] data_length is not rows x row_bytes");
            }
            rows_sum += rows;
        }
        if (rows_sum != g.total_rows) {
            fail("shards add up to " + std::to_string(rows_sum) + " rows, total_rows is " +
                 std::to_string(g.total_rows));
        }
    }

    const json & outp = m["outputs"];
    const std::string payload_name = outp["payload"].value("name", std::string("ple.payload.bin"));
    const std::string scale_name   = outp["scale"].value("name", std::string("ple.scale.bf16"));

    // A manifest is untrusted input: a name is a file in this directory, never a path.
    for (const std::string * n : {&payload_name, &scale_name}) {
        if (n->empty() || n->find('/') != std::string::npos || n->find("..") != std::string::npos ||
                *n == "." ) {
            fail("manifest names a file outside the sidecar directory: '" + *n + "'");
        }
    }
    const uint64_t payload_bytes   = outp["payload"].value("bytes", (uint64_t) 0);
    const uint64_t scale_bytes     = outp["scale"].value("bytes", (uint64_t) 0);

    if (payload_bytes != 0 && payload_bytes != g.page_count * g.page_bytes) {
        fail("declared payload size " + std::to_string(payload_bytes) + " is not page_count * page_size");
    }

    const fs::path ppath = im->dir / payload_name;
    const fs::path spath = im->dir / scale_name;
    std::error_code ec;
    const uint64_t psize = fs::file_size(ppath, ec);
    if (ec) {
        fail("cannot stat " + ppath.string());
    }
    if (psize != g.page_count * g.page_bytes) {
        fail(ppath.string() + " is " + std::to_string(psize) + " bytes, expected " +
             std::to_string(g.page_count * g.page_bytes));
    }
    const uint64_t ssize = fs::file_size(spath, ec);
    if (ec || ssize != 2 || (scale_bytes != 0 && scale_bytes != 2)) {
        fail("scale file must be one BF16 value");
    }
    unsigned char sb[2];
    std::ifstream sf(spath, std::ios::binary);
    if (!sf.read((char *) sb, 2)) {
        fail("cannot read the scale file");
    }
    im->scale = bf16_to_f32(load_le16(sb));

    im->fd = ::open(ppath.c_str(), O_RDONLY | O_CLOEXEC);
    if (im->fd < 0) {
        fail("cannot open " + ppath.string() + ": " + std::strerror(errno));
    }

    return std::unique_ptr<qwen4exp_ple_sidecar>(new qwen4exp_ple_sidecar(std::move(im)));
}

const qwen4exp_ple_geometry & qwen4exp_ple_sidecar::geometry() const { return p->g; }
float qwen4exp_ple_sidecar::scale() const { return p->scale; }

std::string qwen4exp_ple_sidecar::describe() const {
    char buf[256];
    std::snprintf(buf, sizeof(buf),
            "CIRUPLE1 %" PRIu64 " rows x %" PRIu64 " (Q8_0), %" PRIu64 " pages of %" PRIu64 " B, scale %.8g",
            p->g.total_rows, p->g.row_dim, p->g.page_count, p->g.page_bytes, (double) p->scale);
    return buf;
}

void qwen4exp_ple_sidecar::gather_rows(const int32_t * row_ids, size_t count, float * out) const {
    if (count == 0) {
        return;
    }
    if (row_ids == nullptr || out == nullptr) {
        fail("gather needs row ids and an output buffer");
    }
    std::lock_guard<std::mutex> lock(p->mutex);
    for (size_t i = 0; i < count; ++i) {
        const int32_t id = row_ids[i];
        if (id < 0 || (uint64_t) id >= p->g.total_rows) {
            fail("row id " + std::to_string(id) + " is out of range");
        }
        const uint64_t page_index = (uint64_t) id / p->g.rows_per_page;
        const uint64_t slot       = (uint64_t) id % p->g.rows_per_page;
        const auto & page = p->page(page_index);
        decode_q8_0_row(page.data() + slot * p->g.row_bytes, out + i * p->g.row_dim,
                        p->g.row_dim, p->scale);
    }
}

void qwen4exp_ple_sidecar::verify_all() const {
    for (uint64_t i = 0; i < p->g.page_count; ++i) {
        std::vector<unsigned char> page;
        p->read_page(i, page);   // no cache growth
    }
}

qwen4exp_ple_sidecar::stats qwen4exp_ple_sidecar::get_stats() const {
    std::lock_guard<std::mutex> lock(p->mutex);
    return p->st;
}
