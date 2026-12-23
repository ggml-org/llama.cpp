#include "moe-router-delta.h"

#include "hash/sha256/sha256.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>

namespace {

constexpr char     kMagic[8]       = { 'M', 'R', 'D', 'X', 'D', 'L', 'T', '1' };
constexpr uint32_t kSchema        = 1;
constexpr uint32_t kFlagModelSha  = 1u << 0;
constexpr uint32_t kArchitectureMax = 64;
constexpr uint32_t kShaHexLen      = 64;
constexpr size_t   kHeaderBytes   = 8 + 6*4 + kArchitectureMax + kShaHexLen + 4*4;
constexpr size_t   kTrailerBytes  = 32;
constexpr uint32_t kMaxLayers     = 1u << 16;
constexpr uint32_t kMaxDim        = 1u << 20;

// ---- little-endian serialization (the format is endian-independent) --------

void put_u32(std::vector<uint8_t> & out, uint32_t v) {
    out.push_back(uint8_t(v));
    out.push_back(uint8_t(v >> 8));
    out.push_back(uint8_t(v >> 16));
    out.push_back(uint8_t(v >> 24));
}

uint32_t get_u32(const uint8_t * p) {
    return uint32_t(p[0]) | uint32_t(p[1]) << 8 | uint32_t(p[2]) << 16 | uint32_t(p[3]) << 24;
}

void put_f32(std::vector<uint8_t> & out, float f) {
    uint32_t bits = 0;
    static_assert(sizeof(bits) == sizeof(f), "float must be 32 bits");
    std::memcpy(&bits, &f, sizeof(bits));
    put_u32(out, bits);
}

float get_f32(const uint8_t * p) {
    const uint32_t bits = get_u32(p);
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// ---- sha256 ---------------------------------------------------------------

std::string sha256_hex(const uint8_t * data, size_t size) {
    sha256_t state;
    sha256_init(&state);
    sha256_update(&state, data, size);
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    static const char * hex = "0123456789abcdef";
    std::string out(SHA256_DIGEST_SIZE*2, '0');
    for (size_t i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        out[2*i + 0] = hex[digest[i] >> 4];
        out[2*i + 1] = hex[digest[i] & 15];
    }
    return out;
}

// ---- helpers --------------------------------------------------------------

std::string lower(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) { return char(std::tolower(c)); });
    return s;
}

bool is_sha256_hex(const std::string & s) {
    if (s.size() != kShaHexLen) {
        return false;
    }
    for (char c : s) {
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) {
            return false;
        }
    }
    return true;
}

bool fail(std::string * error, const std::string & message) {
    if (error) {
        *error = message;
    }
    return false;
}

uint64_t layer_floats(uint32_t rank, uint32_t n_expert, uint32_t n_embd) {
    if (rank == 0) {
        return uint64_t(n_expert)*n_embd;
    }
    return uint64_t(rank)*n_embd + uint64_t(n_expert)*rank;
}

bool all_finite(const std::vector<float> & v) {
    for (float f : v) {
        if (!std::isfinite(f)) {
            return false;
        }
    }
    return true;
}

} // namespace

bool moe_router_delta_load(const std::string & path, const moe_router_delta_model & model,
        moe_router_delta & delta, std::string * error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        return fail(error, "cannot open router delta '" + path + "'");
    }
    std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (!in.good() && !in.eof()) {
        return fail(error, "cannot read router delta '" + path + "'");
    }
    if (data.size() < kHeaderBytes + kTrailerBytes) {
        return fail(error, "router delta is truncated");
    }
    if (std::memcmp(data.data(), kMagic, sizeof(kMagic)) != 0) {
        return fail(error, "router delta has a bad magic");
    }

    const uint8_t * p = data.data() + sizeof(kMagic);
    const uint32_t schema = get_u32(p); p += 4;
    const uint32_t flags  = get_u32(p); p += 4;
    const uint32_t n_layer  = get_u32(p); p += 4;
    const uint32_t n_expert = get_u32(p); p += 4;
    const uint32_t n_embd   = get_u32(p); p += 4;
    const uint32_t reserved0 = get_u32(p); p += 4;
    if (schema != kSchema) {
        return fail(error, "router delta schema " + std::to_string(schema) + " is not supported");
    }
    if ((flags & ~kFlagModelSha) != 0 || reserved0 != 0) {
        return fail(error, "router delta header has unknown flags or reserved fields");
    }
    if (n_layer == 0 || n_expert == 0 || n_embd == 0) {
        return fail(error, "router delta header has zero layers, experts or embedding size");
    }
    if (n_layer > kMaxLayers || n_expert > kMaxDim || n_embd > kMaxDim) {
        return fail(error, "router delta header shape is out of range");
    }

    char architecture[kArchitectureMax + 1] = { 0 };
    std::memcpy(architecture, p, kArchitectureMax); p += kArchitectureMax;
    char model_sha[kShaHexLen + 1] = { 0 };
    std::memcpy(model_sha, p, kShaHexLen); p += kShaHexLen;
    for (int i = 0; i < 4; ++i) {
        if (get_u32(p + 4*i) != 0) {
            return fail(error, "router delta header has a non-zero reserved field");
        }
    }
    p += 16;

    const bool has_model_sha = (flags & kFlagModelSha) != 0;
    if (has_model_sha && !is_sha256_hex(model_sha)) {
        return fail(error, "router delta records an invalid model hash");
    }
    if (!has_model_sha) {
        for (uint32_t i = 0; i < kShaHexLen; ++i) {
            if (model_sha[i] != '\0') {
                return fail(error, "router delta carries a model hash without the flag");
            }
        }
    }

    // the file must be exactly header + layers + trailer; this bounds every
    // allocation below by the size of the file that was actually read
    uint64_t expected = kHeaderBytes;
    for (uint32_t il = 0; il < n_layer; ++il) {
        if (data.size() < expected + 8) {
            return fail(error, "router delta is truncated in layer " + std::to_string(il));
        }
        const uint8_t * lp = data.data() + expected;
        const uint32_t rank = get_u32(lp);
        const uint32_t lres = get_u32(lp + 4);
        if (lres != 0) {
            return fail(error, "router delta layer has a non-zero reserved field");
        }
        if (rank > n_embd || rank > n_expert) {
            return fail(error, "router delta layer rank exceeds the model shape");
        }
        expected += 8 + layer_floats(rank, n_expert, n_embd)*4;
    }
    expected += kTrailerBytes;
    if (expected != data.size()) {
        return fail(error, "router delta size does not match its header (expected " +
                std::to_string(expected) + ", got " + std::to_string(data.size()) + ")");
    }

    // integrity before interpretation
    const std::string computed = sha256_hex(data.data(), data.size() - kTrailerBytes);
    std::string stored(kTrailerBytes*2, '0');
    static const char * hex = "0123456789abcdef";
    for (size_t i = 0; i < kTrailerBytes; ++i) {
        stored[2*i + 0] = hex[data[data.size() - kTrailerBytes + i] >> 4];
        stored[2*i + 1] = hex[data[data.size() - kTrailerBytes + i] & 15];
    }
    if (computed != stored) {
        return fail(error, "router delta payload hash mismatch (corrupted file)");
    }

    // identity: a delta must never change the routing of another model
    if (model.architecture != architecture) {
        return fail(error, "router delta is for architecture '" + std::string(architecture) +
                "', not '" + model.architecture + "'");
    }
    if (n_layer != model.n_layer || n_expert != model.n_expert || n_embd != model.n_embd) {
        return fail(error, "router delta shape does not match the model (layers/experts/embd)");
    }
    if (has_model_sha && !model.model_sha256.empty() &&
            lower(model.model_sha256) != lower(model_sha)) {
        return fail(error, "router delta is bound to a different model hash");
    }

    moe_router_delta parsed;
    parsed.schema = schema;
    parsed.model.architecture = architecture;
    parsed.model.model_sha256 = has_model_sha ? lower(model_sha) : std::string();
    parsed.model.n_layer  = n_layer;
    parsed.model.n_expert = n_expert;
    parsed.model.n_embd   = n_embd;
    parsed.layers.resize(n_layer);
    parsed.file_sha256 = computed;

    p = data.data() + kHeaderBytes;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const uint32_t rank = get_u32(p);
        p += 8; // rank + reserved
        moe_router_delta_layer & layer = parsed.layers[il];
        layer.rank = rank;
        const uint64_t n = layer_floats(rank, n_expert, n_embd);
        layer.a.resize(rank == 0 ? size_t(n) : size_t(rank)*n_embd);
        layer.b.resize(rank == 0 ? 0 : size_t(n_expert)*rank);
        for (float & f : layer.a) {
            f = get_f32(p); p += 4;
            if (!std::isfinite(f)) {
                return fail(error, "router delta layer " + std::to_string(il) + " has a non-finite weight");
            }
        }
        for (float & f : layer.b) {
            f = get_f32(p); p += 4;
            if (!std::isfinite(f)) {
                return fail(error, "router delta layer " + std::to_string(il) + " has a non-finite weight");
            }
        }
    }

    delta = std::move(parsed);
    return true;
}

bool moe_router_delta_save(const std::string & path, moe_router_delta & delta, std::string * error) {
    const moe_router_delta_model & m = delta.model;
    if (m.architecture.empty() || m.architecture.size() > kArchitectureMax) {
        return fail(error, "router delta architecture name is empty or too long");
    }
    if (!m.model_sha256.empty() && !is_sha256_hex(m.model_sha256)) {
        return fail(error, "router delta model hash is not 64 hex characters");
    }
    if (m.n_layer == 0 || m.n_expert == 0 || m.n_embd == 0) {
        return fail(error, "router delta model shape is incomplete");
    }
    if (delta.layers.size() != m.n_layer) {
        return fail(error, "router delta has " + std::to_string(delta.layers.size()) +
                " layers, the model has " + std::to_string(m.n_layer));
    }

    std::vector<uint8_t> out;
    out.reserve(kHeaderBytes + kTrailerBytes);
    out.insert(out.end(), kMagic, kMagic + sizeof(kMagic));
    put_u32(out, kSchema);
    put_u32(out, m.model_sha256.empty() ? 0u : kFlagModelSha);
    put_u32(out, m.n_layer);
    put_u32(out, m.n_expert);
    put_u32(out, m.n_embd);
    put_u32(out, 0);
    for (uint32_t i = 0; i < kArchitectureMax; ++i) {
        out.push_back(i < m.architecture.size() ? uint8_t(m.architecture[i]) : 0);
    }
    const std::string sha = lower(m.model_sha256);
    for (uint32_t i = 0; i < kShaHexLen; ++i) {
        out.push_back(i < sha.size() ? uint8_t(sha[i]) : 0);
    }
    for (int i = 0; i < 4; ++i) {
        put_u32(out, 0);
    }

    for (uint32_t il = 0; il < m.n_layer; ++il) {
        const moe_router_delta_layer & layer = delta.layers[il];
        if (layer.rank > m.n_embd || layer.rank > m.n_expert) {
            return fail(error, "router delta layer " + std::to_string(il) + " rank exceeds the model shape");
        }
        const uint64_t a_expected = layer.rank == 0 ? uint64_t(m.n_expert)*m.n_embd : uint64_t(layer.rank)*m.n_embd;
        const uint64_t b_expected = layer.rank == 0 ? 0 : uint64_t(m.n_expert)*layer.rank;
        if (layer.a.size() != a_expected || layer.b.size() != b_expected) {
            return fail(error, "router delta layer " + std::to_string(il) + " payload does not match its rank");
        }
        if (!all_finite(layer.a) || !all_finite(layer.b)) {
            return fail(error, "router delta layer " + std::to_string(il) + " has a non-finite weight");
        }
        put_u32(out, layer.rank);
        put_u32(out, 0);
        for (float f : layer.a) {
            put_f32(out, f);
        }
        for (float f : layer.b) {
            put_f32(out, f);
        }
    }

    sha256_t state;
    sha256_init(&state);
    sha256_update(&state, out.data(), out.size());
    unsigned char digest[SHA256_DIGEST_SIZE];
    sha256_final(&state, digest);
    static const char * hex = "0123456789abcdef";
    delta.file_sha256.assign(SHA256_DIGEST_SIZE*2, '0');
    for (size_t i = 0; i < SHA256_DIGEST_SIZE; ++i) {
        delta.file_sha256[2*i + 0] = hex[digest[i] >> 4];
        delta.file_sha256[2*i + 1] = hex[digest[i] & 15];
    }
    out.insert(out.end(), digest, digest + sizeof(digest));

    std::ofstream file(path, std::ios::binary | std::ios::trunc);
    if (!file) {
        return fail(error, "cannot create router delta '" + path + "'");
    }
    file.write(reinterpret_cast<const char *>(out.data()), std::streamsize(out.size()));
    file.close();
    if (!file) {
        return fail(error, "cannot write router delta '" + path + "'");
    }
    return true;
}

void moe_router_delta_apply(const moe_router_delta & delta, uint32_t layer,
        const float * x, float * logits, uint32_t n_tokens, float scale) {
    if (layer >= delta.layers.size() || x == nullptr || logits == nullptr || n_tokens == 0) {
        return;
    }
    const moe_router_delta_layer & l = delta.layers[layer];
    const uint32_t n_expert = delta.model.n_expert;
    const uint32_t n_embd   = delta.model.n_embd;
    if (n_expert == 0 || n_embd == 0) {
        return;
    }

    if (l.rank == 0) {
        if (l.a.size() != size_t(n_expert)*n_embd) {
            return;
        }
        for (uint32_t t = 0; t < n_tokens; ++t) {
            const float * xt = x + size_t(t)*n_embd;
            float * lt = logits + size_t(t)*n_expert;
            for (uint32_t e = 0; e < n_expert; ++e) {
                const float * w = l.a.data() + size_t(e)*n_embd;
                double acc = 0.0;
                for (uint32_t d = 0; d < n_embd; ++d) {
                    acc += double(w[d]) * double(xt[d]);
                }
                lt[e] += scale * float(acc);
            }
        }
        return;
    }

    if (l.a.size() != size_t(l.rank)*n_embd || l.b.size() != size_t(n_expert)*l.rank) {
        return;
    }
    std::vector<double> tmp(size_t(l.rank)*n_tokens, 0.0);
    for (uint32_t t = 0; t < n_tokens; ++t) {
        const float * xt = x + size_t(t)*n_embd;
        for (uint32_t r = 0; r < l.rank; ++r) {
            const float * a = l.a.data() + size_t(r)*n_embd;
            double acc = 0.0;
            for (uint32_t d = 0; d < n_embd; ++d) {
                acc += double(a[d]) * double(xt[d]);
            }
            tmp[size_t(t)*l.rank + r] = acc;
        }
    }
    for (uint32_t t = 0; t < n_tokens; ++t) {
        float * lt = logits + size_t(t)*n_expert;
        for (uint32_t e = 0; e < n_expert; ++e) {
            const float * b = l.b.data() + size_t(e)*l.rank;
            double acc = 0.0;
            for (uint32_t r = 0; r < l.rank; ++r) {
                acc += double(b[r]) * tmp[size_t(t)*l.rank + r];
            }
            lt[e] += scale * float(acc);
        }
    }
}

void moe_router_remoe_normalize(float * logits, uint32_t n_expert, uint32_t n_tokens) {
    if (logits == nullptr || n_expert == 0) {
        return;
    }
    for (uint32_t t = 0; t < n_tokens; ++t) {
        float * lt = logits + size_t(t)*n_expert;
        double sum = 0.0;
        for (uint32_t e = 0; e < n_expert; ++e) {
            lt[e] = std::max(lt[e], 0.0f);
            sum += lt[e];
        }
        if (sum > 0.0) {
            for (uint32_t e = 0; e < n_expert; ++e) {
                lt[e] = float(double(lt[e]) / sum);
            }
        }
        // an all-zero column stays zero: there is no routing signal
    }
}

bool moe_router_delta_dense(const moe_router_delta & delta, uint32_t layer, std::vector<float> & out) {
    if (layer >= delta.layers.size() || delta.model.n_expert == 0 || delta.model.n_embd == 0) {
        return false;
    }
    const moe_router_delta_layer & l = delta.layers[layer];
    const uint32_t n_expert = delta.model.n_expert;
    const uint32_t n_embd   = delta.model.n_embd;
    out.assign(size_t(n_expert)*n_embd, 0.0f);
    if (l.rank == 0) {
        if (l.a.size() != out.size()) {
            return false;
        }
        out = l.a;
        return true;
    }
    if (l.a.size() != size_t(l.rank)*n_embd || l.b.size() != size_t(n_expert)*l.rank) {
        return false;
    }
    for (uint32_t e = 0; e < n_expert; ++e) {
        for (uint32_t d = 0; d < n_embd; ++d) {
            double acc = 0.0;
            for (uint32_t r = 0; r < l.rank; ++r) {
                acc += double(l.b[size_t(e)*l.rank + r]) * double(l.a[size_t(r)*n_embd + d]);
            }
            out[size_t(e)*n_embd + d] = float(acc);
        }
    }
    return true;
}

uint64_t moe_router_delta_bytes(const moe_router_delta & delta) {
    uint64_t bytes = 0;
    for (const auto & l : delta.layers) {
        bytes += uint64_t(l.a.size() + l.b.size()) * sizeof(float);
    }
    return bytes;
}
