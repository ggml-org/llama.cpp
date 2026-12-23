// Phase 8 item 1274: the ReMoE router delta file format, identity binding,
// integrity, application math and ReMoE normalization. No model file and no
// GPU are required; training itself is external (docs/remoe-router-delta.md).

#include "moe-router-delta.h"
#include "moe-routing.h"

#include "llama.h"

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "gguf.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int checks = 0;

void require(bool condition, const std::string & message) {
    ++checks;
    if (!condition) {
        throw std::runtime_error(message);
    }
}

bool near(double a, double b, double eps = 1e-5) {
    return std::fabs(a - b) <= eps;
}

std::string sha_hex(char c) {
    return std::string(64, c);
}

moe_router_delta_model model_identity() {
    moe_router_delta_model m;
    m.architecture = "bailingmoe3";
    m.model_sha256 = sha_hex('a');
    m.n_layer      = 4;
    m.n_expert     = 6;
    m.n_embd       = 5;
    return m;
}

moe_router_delta make_delta() {
    moe_router_delta d;
    d.model = model_identity();
    d.layers.resize(d.model.n_layer);
    // layer 0: dense
    d.layers[0].rank = 0;
    for (uint32_t i = 0; i < d.model.n_expert*d.model.n_embd; ++i) {
        d.layers[0].a.push_back(0.01f * float(i) - 0.1f);
    }
    // layer 1: low-rank
    d.layers[1].rank = 2;
    for (uint32_t i = 0; i < 2*d.model.n_embd; ++i) {
        d.layers[1].a.push_back(0.1f * float(i));
    }
    for (uint32_t i = 0; i < d.model.n_expert*2; ++i) {
        d.layers[1].b.push_back(-0.05f * float(i));
    }
    // layers 2-3: zero dense (inert)
    for (uint32_t il = 2; il < d.model.n_layer; ++il) {
        d.layers[il].rank = 0;
        d.layers[il].a.assign(size_t(d.model.n_expert)*d.model.n_embd, 0.0f);
    }
    return d;
}

std::vector<uint8_t> read_file(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return std::vector<uint8_t>((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_file(const std::string & path, const std::vector<uint8_t> & data) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char *>(data.data()), std::streamsize(data.size()));
}

// The exact graph composition build_moe_ffn uses for the router delta:
//   logits = add(base_logits, mul_mat(B or W_delta, mul_mat(A or W_delta, x)))
// run on the CPU backend, compared with the host apply path. A zero delta must
// leave the base logits bit-identical (the default-off/inert case).
void require_graph_delta_matches_host(uint32_t n_embd, uint32_t n_expert, uint32_t n_tokens,
        uint32_t rank, float delta_fill) {
    moe_router_delta d;
    d.model.architecture = "synthetic";
    d.model.n_layer = 1;
    d.model.n_expert = n_expert;
    d.model.n_embd = n_embd;
    d.layers.resize(1);
    d.layers[0].rank = rank;
    const size_t n_a = rank == 0 ? size_t(n_expert)*n_embd : size_t(rank)*n_embd;
    const size_t n_b = rank == 0 ? 0 : size_t(n_expert)*rank;
    d.layers[0].a.resize(n_a);
    d.layers[0].b.resize(n_b);
    for (size_t i = 0; i < n_a; ++i) {
        d.layers[0].a[i] = delta_fill * (0.1f + 0.01f * float(i % 17));
    }
    for (size_t i = 0; i < n_b; ++i) {
        d.layers[0].b[i] = delta_fill * (0.05f - 0.003f * float(i % 11));
    }

    std::vector<float> x(size_t(n_embd)*n_tokens);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = 0.25f * float(i % 7) - 0.5f;
    }
    std::vector<float> base(size_t(n_expert)*n_tokens);
    for (size_t i = 0; i < base.size(); ++i) {
        base[i] = 0.1f * float(i % 5) - 0.2f;
    }

    // host reference through the production apply path
    std::vector<float> host = base;
    moe_router_delta_apply(d, 0, x.data(), host.data(), n_tokens, 1.0f);

    // the same computation as a ggml graph
    ggml_backend_t backend = ggml_backend_cpu_init();
    require(backend != nullptr, "CPU backend");
    ggml_init_params ip = { 4*1024*1024, nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    require(ctx != nullptr, "ggml context");

    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * tb = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_tokens);
    ggml_tensor * ta = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_embd, rank == 0 ? n_expert : rank);
    ggml_tensor * tbb = rank == 0 ? nullptr : ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n_expert);

    ggml_tensor * dlogits = ggml_mul_mat(ctx, ta, tx);
    if (tbb != nullptr) {
        dlogits = ggml_mul_mat(ctx, tbb, dlogits);
    }
    ggml_tensor * out = ggml_add(ctx, tb, dlogits);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    require(buf != nullptr, "backend buffer");

    ggml_backend_tensor_set(tx, x.data(), 0, ggml_nbytes(tx));
    ggml_backend_tensor_set(tb, base.data(), 0, ggml_nbytes(tb));
    ggml_backend_tensor_set(ta, d.layers[0].a.data(), 0, ggml_nbytes(ta));
    if (tbb != nullptr) {
        ggml_backend_tensor_set(tbb, d.layers[0].b.data(), 0, ggml_nbytes(tbb));
    }

    require(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute");

    std::vector<float> got(ggml_nelements(out));
    ggml_backend_tensor_get(out, got.data(), 0, got.size()*sizeof(float));
    for (size_t i = 0; i < got.size(); ++i) {
        require(near(got[i], host[i], 1e-4), "the graph composition equals the host apply");
        if (delta_fill == 0.0f) {
            require(got[i] == base[i], "a zero delta leaves the logits bit-identical");
        }
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
}

// ---------------------------------------------------------------------------
// Optional live proof on a real MoE model (not part of ctest, CPU only):
//   test-moe-router-delta --live <model.gguf> [--out <dir>]
//
// It reads the GGUF header, writes an inert zero delta and a delta that swaps
// experts 0 and 1 (both through moe_router_delta_save), then decodes a tiny
// prompt with no delta, the zero delta and the swap delta while capturing the
// ffn_moe_topk tensors through llama_context_params::cb_eval. With the swap,
// a token that selected expert 0 must select expert 1 instead (and vice
// versa), up to a per-expert selection bias.
// ---------------------------------------------------------------------------

struct live_capture {
    int32_t n_expert = 0;
    int32_t n_expert_used = 0;
    int32_t n_nodes = 0;
    std::vector<std::vector<int64_t>> counts; // [layer][expert]
    std::vector<std::vector<int32_t>> ids;    // [layer][token*n_used + slot]
};

bool live_cb(ggml_tensor * t, bool ask, void * user_data) {
    auto * cap = static_cast<live_capture *>(user_data);
    if (ask) {
        return t->name != nullptr && std::strncmp(t->name, "ffn_moe_topk-", 13) == 0;
    }
    if (t->type != GGML_TYPE_I32 || t->data == nullptr) {
        return true;
    }
    const char * dash = std::strrchr(t->name, '-');
    const int il = dash != nullptr ? std::atoi(dash + 1) : -1;
    if (il < 0 || size_t(il) >= cap->counts.size()) {
        return true;
    }
    const int64_t n_used   = t->ne[0];
    const int64_t n_tokens = t->ne[1];
    cap->n_expert_used = int32_t(n_used);
    const int32_t * data = static_cast<const int32_t *>(t->data);
    for (int64_t i = 0; i < n_tokens; ++i) {
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t id = data[i*n_used + k];
            if (id >= 0 && id < cap->n_expert) {
                cap->counts[il][id]++;
            }
            cap->ids[il].push_back(id);
        }
    }
    cap->n_nodes++;
    return true;
}

uint32_t live_meta_u32(gguf_context * g, const std::string & key) {
    const int64_t id = gguf_find_key(g, key.c_str());
    if (id < 0) {
        throw std::runtime_error("GGUF metadata is missing " + key);
    }
    return gguf_get_val_u32(g, id);
}

// One dense router row set [n_expert, n_embd] of a layer, F32 only.
std::vector<float> live_read_f32_tensor(const std::string & path, gguf_context * g,
        ggml_context * gctx, const std::string & name) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) {
        return {};
    }
    ggml_tensor * t = ggml_get_tensor(gctx, name.c_str());
    if (t == nullptr || t->type != GGML_TYPE_F32) {
        throw std::runtime_error(name + " is not an F32 tensor");
    }
    std::vector<float> out(ggml_nelements(t));
    std::ifstream f(path, std::ios::binary);
    f.seekg(std::streamoff(gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id)));
    f.read(reinterpret_cast<char *>(out.data()), std::streamsize(out.size()*sizeof(float)));
    if (!f) {
        throw std::runtime_error("cannot read " + name);
    }
    return out;
}

struct live_arm {
    live_capture cap;
    std::vector<float> logits;
    int32_t next = -1;
    int32_t n_prompt = 0;
    bool ok = false;
};

live_arm run_live_arm(llama_model * model, const char * delta_path, const char * prompt, int32_t n_expert) {
    live_arm arm;
    const size_t n_layer = size_t(llama_model_n_layer(model) + llama_model_n_layer_nextn(model));
    arm.cap.n_expert = n_expert;
    arm.cap.counts.assign(n_layer, std::vector<int64_t>(n_expert, 0));
    arm.cap.ids.resize(n_layer);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 256;
    cp.n_batch         = 32;
    cp.n_ubatch        = 32;
    cp.n_threads       = 8;
    cp.n_threads_batch = 8;
    cp.cb_eval         = live_cb;
    cp.cb_eval_user_data = &arm.cap;
    cp.moe_router_delta  = delta_path;

    llama_context * ctx = llama_init_from_model(model, cp);
    if (ctx == nullptr) {
        return arm;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens(std::strlen(prompt) + 64);
    const int32_t n = llama_tokenize(vocab, prompt, int32_t(std::strlen(prompt)),
            tokens.data(), int32_t(tokens.size()), true, true);
    if (n < 0) {
        llama_free(ctx);
        return arm;
    }
    tokens.resize(n);
    arm.n_prompt = n;
    llama_batch batch = llama_batch_get_one(tokens.data(), n);
    if (llama_decode(ctx, batch) != 0) {
        llama_free(ctx);
        return arm;
    }
    const float * logits = llama_get_logits(ctx);
    arm.logits.assign(logits, logits + llama_vocab_n_tokens(vocab));
    arm.next = int32_t(std::max_element(arm.logits.begin(), arm.logits.end()) - arm.logits.begin());

    // one decode step, so the trace covers the decode regime too
    llama_token next = arm.next;
    batch = llama_batch_get_one(&next, 1);
    if (llama_decode(ctx, batch) != 0) {
        llama_free(ctx);
        return arm;
    }
    llama_free(ctx);
    arm.ok = true;
    return arm;
}

int run_live(const std::string & model_path, const std::string & out_dir) {
    std::filesystem::create_directories(out_dir);

    // ---- the model's own identity and router rows, from the GGUF header ----
    ggml_context * gctx = nullptr;
    gguf_init_params gp = { /*.no_alloc =*/ true, /*.ctx =*/ &gctx };
    gguf_context * g = gguf_init_from_file(model_path.c_str(), gp);
    if (g == nullptr) {
        std::cerr << "[LIVE] cannot read the GGUF " << model_path << "\n";
        return 1;
    }

    const std::string arch = gguf_get_val_str(g, gguf_find_key(g, "general.architecture"));
    const uint32_t n_layer  = live_meta_u32(g, arch + ".block_count");
    const uint32_t n_expert = live_meta_u32(g, arch + ".expert_count");
    const uint32_t n_embd   = live_meta_u32(g, arch + ".embedding_length");
    const bool has_bias     = gguf_find_tensor(g, "blk.0.ffn_exp_probs_b.weight") >= 0;
    const bool has_groups   = gguf_find_key(g, (arch + ".expert_group_count").c_str()) >= 0;
    const uint32_t n_group  = has_groups ? live_meta_u32(g, arch + ".expert_group_count") : 1;
    const uint32_t n_per_group = n_group > 0 ? n_expert / n_group : n_expert;

    std::cout << "[LIVE] model=" << std::filesystem::path(model_path).filename().u8string()
              << " arch=" << arch << " n_layer=" << n_layer << " n_expert=" << n_expert
              << " n_embd=" << n_embd << " selection_bias=" << (has_bias ? "yes" : "no")
              << " groups=" << n_group << " experts_per_group=" << n_per_group << "\n";

    moe_router_delta_model identity;
    identity.architecture = arch;
    identity.n_layer      = n_layer;
    identity.n_expert     = n_expert;
    identity.n_embd       = n_embd;

    std::vector<std::vector<float>> gate_rows(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        gate_rows[il] = live_read_f32_tensor(model_path, g, gctx,
                "blk." + std::to_string(il) + ".ffn_gate_inp.weight");
    }
    gguf_free(g);
    ggml_free(gctx);

    // ---- the runs: CPU only, no GPU device at all ----
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    ggml_backend_dev_t no_devices[] = { nullptr };
    mp.devices = no_devices;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (model == nullptr) {
        std::cerr << "[LIVE] cannot load the model\n";
        llama_backend_free();
        return 1;
    }

    const char * prompt = "The capital of France is";
    const live_arm none = run_live_arm(model, nullptr, prompt, int32_t(n_expert));

    // pick the first captured layer, its most selected expert and the least
    // selected expert of the same routing group: swapping them leaves the
    // group scores unchanged, so the per-token top-k set must swap exactly at
    // that layer (its input is identical because no earlier layer was changed),
    // and their selection counts must trade places
    int layer_swap = -1;
    int expert0 = -1, expert1 = -1;
    for (size_t il = 0; il < none.cap.counts.size() && layer_swap < 0; ++il) {
        if (none.cap.ids[il].empty()) {
            continue;
        }
        const auto & c = none.cap.counts[il];
        std::vector<int> order(n_expert);
        for (uint32_t e = 0; e < n_expert; ++e) {
            order[e] = int(e);
        }
        std::sort(order.begin(), order.end(), [&](int a, int b) { return c[a] != c[b] ? c[a] > c[b] : a < b; });
        const int top = order[0];
        if (c[top] == 0) {
            continue;
        }
        int partner = -1;
        for (size_t j = order.size(); j-- > 0;) {
            const int e = order[j];
            if (e == top) {
                continue;
            }
            if (n_per_group > 1 && e / n_per_group != top / n_per_group) {
                continue;
            }
            partner = e;
            break;
        }
        if (partner >= 0) {
            expert0 = top;
            expert1 = partner;
            layer_swap = int(il);
        }
    }

    moe_router_delta zero;
    zero.model = identity;
    zero.layers.resize(n_layer);
    for (auto & l : zero.layers) {
        l.rank = 0;
        l.a.assign(size_t(n_expert)*n_embd, 0.0f);
    }

    moe_router_delta swap;
    swap.model = identity;
    swap.layers.resize(n_layer);
    for (auto & l : swap.layers) {
        l.rank = 0;
        l.a.assign(size_t(n_expert)*n_embd, 0.0f);
    }
    if (layer_swap >= 0 && gate_rows[layer_swap].size() == size_t(n_expert)*n_embd) {
        const auto & w = gate_rows[layer_swap];
        auto & l = swap.layers[layer_swap];
        for (uint32_t d = 0; d < n_embd; ++d) {
            l.a[expert0*n_embd + d] = w[expert1*n_embd + d] - w[expert0*n_embd + d];
            l.a[expert1*n_embd + d] = w[expert0*n_embd + d] - w[expert1*n_embd + d];
        }
    }

    std::string error;
    const std::string zero_path = (std::filesystem::path(out_dir) / "router-delta-zero.mrdx").u8string();
    const std::string swap_path = (std::filesystem::path(out_dir) / "router-delta-swap.mrdx").u8string();
    const bool saved = moe_router_delta_save(zero_path, zero, &error) &&
                       moe_router_delta_save(swap_path, swap, &error);

    live_arm zer;
    live_arm swp;
    if (saved) {
        zer = run_live_arm(model, zero_path.c_str(), prompt, int32_t(n_expert));
        swp = run_live_arm(model, swap_path.c_str(), prompt, int32_t(n_expert));
    }
    llama_model_free(model);
    llama_backend_free();

    if (!none.ok || !saved || !zer.ok || !swp.ok) {
        std::cerr << "[LIVE] a run failed: none=" << none.ok << " saved=" << saved
                  << " zero=" << zer.ok << " swap=" << swp.ok << " error=" << error << "\n";
        return 1;
    }

    // ---- the comparisons ----
    const bool logits_identical = none.logits.size() == zer.logits.size() &&
        std::memcmp(none.logits.data(), zer.logits.data(), none.logits.size()*sizeof(float)) == 0;
    float max_diff = 0.0f;
    for (size_t i = 0; i < std::min(none.logits.size(), zer.logits.size()); ++i) {
        max_diff = std::max(max_diff, std::fabs(none.logits[i] - zer.logits[i]));
    }
    bool ids_identical = true;
    for (size_t il = 0; il < none.cap.ids.size(); ++il) {
        ids_identical = ids_identical && none.cap.ids[il] == zer.cap.ids[il];
    }

    uint64_t swap_tokens = 0, swap_match = 0, swap_exercised = 0, swap_changed = 0;
    int64_t count0_none = 0, count1_none = 0, count0_swap = 0, count1_swap = 0;
    if (layer_swap >= 0 && none.cap.n_expert_used > 0) {
        const auto & a_ids = none.cap.ids[layer_swap];
        const auto & s_ids = swp.cap.ids[layer_swap];
        const size_t k = size_t(none.cap.n_expert_used);
        // only the prompt pass: the decode step of each arm continues from a
        // different sampled token, so only the prefill tokens share their input
        const size_t n_prefill = size_t(none.n_prompt)*k;
        for (size_t i = 0; i + k <= a_ids.size() && i + k <= s_ids.size() && i < n_prefill; i += k) {
            std::vector<int32_t> base(a_ids.begin() + i, a_ids.begin() + i + k);
            std::vector<int32_t> got (s_ids.begin() + i, s_ids.begin() + i + k);
            const std::vector<int32_t> orig = base;
            for (auto & v : orig) {
                if (v == expert0) count0_none++; else if (v == expert1) count1_none++;
            }
            for (auto & v : got) {
                if (v == expert0) count0_swap++; else if (v == expert1) count1_swap++;
            }
            for (auto & v : base) {
                if (v == expert0) v = expert1; else if (v == expert1) v = expert0;
            }
            std::sort(base.begin(), base.end());
            std::sort(got.begin(), got.end());
            std::vector<int32_t> sorted_orig = orig;
            std::sort(sorted_orig.begin(), sorted_orig.end());
            swap_tokens++;
            swap_match += base == got ? 1 : 0;
            swap_exercised += std::find(orig.begin(), orig.end(), expert0) != orig.end() ||
                              std::find(orig.begin(), orig.end(), expert1) != orig.end() ? 1 : 0;
            swap_changed += sorted_orig != got ? 1 : 0;
            if (base != got && swap_tokens <= 6) {
                std::cout << "[LIVE] mismatch at token row " << (i / k) << ": base={";
                for (size_t j = 0; j < orig.size(); ++j) std::cout << (j ? "," : "") << orig[j];
                std::cout << "} expected={";
                for (size_t j = 0; j < base.size(); ++j) std::cout << (j ? "," : "") << base[j];
                std::cout << "} got={";
                for (size_t j = 0; j < got.size(); ++j) std::cout << (j ? "," : "") << got[j];
                std::cout << "}\n";
            }
        }
    }

    std::cout << "[LIVE] arm none : nodes=" << none.cap.n_nodes << " n_expert_used=" << none.cap.n_expert_used
              << " next=" << none.next << "\n";
    std::cout << "[LIVE] zero delta sha256=" << zero.file_sha256 << "\n";
    std::cout << "[LIVE] zero delta: logits bit-identical=" << (logits_identical ? "true" : "false")
              << " max|diff|=" << max_diff
              << " ids identical=" << (ids_identical ? "true" : "false")
              << " next same=" << (none.next == zer.next ? "true" : "false") << "\n";
    std::cout << "[LIVE] swap delta sha256=" << swap.file_sha256
              << " layer=" << layer_swap << " experts=" << expert0 << "<->" << expert1 << "\n";
    std::cout << "[LIVE] swap delta: count[e0] none=" << count0_none
              << " swap=" << count0_swap
              << " count[e1] none=" << count1_none
              << " swap=" << count1_swap
              << " token-set swap agreement=" << swap_match << "/" << swap_tokens
              << " exercised=" << swap_exercised << " changed=" << swap_changed
              << " next none=" << none.next << " swap=" << swp.next << "\n";

    // ---- traces on disk, one line per layer: the per-expert counts ----
    auto write_counts = [&](const std::string & name, const live_arm & arm) {
        std::ofstream f((std::filesystem::path(out_dir) / name).u8string());
        f << "# layer expert_count...\n";
        for (size_t il = 0; il < arm.cap.counts.size(); ++il) {
            f << il;
            for (int64_t c : arm.cap.counts[il]) {
                f << ' ' << c;
            }
            f << '\n';
        }
    };
    write_counts("trace-none.txt", none);
    write_counts("trace-zero.txt", zer);
    write_counts("trace-swap.txt", swp);

    const bool pass = logits_identical && ids_identical && none.next == zer.next &&
        swap_tokens > 0 && swap_match == swap_tokens && swap_exercised > 0;
    std::cout << (pass ? "[LIVE PASS] " : "[LIVE FAIL] ")
              << "zero delta is inert and the swap delta swaps the routing at its layer\n";
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--live") {
            if (i + 1 >= argc) {
                std::cerr << "usage: test-moe-router-delta --live <model.gguf> [--out <dir>]\n";
                return 2;
            }
            std::string out = (std::filesystem::temp_directory_path() / "rdna2-moe-router-live").u8string();
            if (i + 3 < argc && std::string(argv[i + 2]) == "--out") {
                out = argv[i + 3];
            }
            return run_live(argv[i + 1], out);
        }
    }

    const auto dir = std::filesystem::temp_directory_path() / "rdna2-moe-router-delta-test";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);
    const std::string path = (dir / "router-delta.mrdx").u8string();

    try {
        // ---- save / load roundtrip ---------------------------------------
        moe_router_delta saved = make_delta();
        std::string error;
        bool ok = moe_router_delta_save(path, saved, &error);
        require(ok, "save failed: " + error);
        require(saved.file_sha256.size() == 64, "save records the file hash");

        moe_router_delta loaded;
        ok = moe_router_delta_load(path, model_identity(), loaded, &error);
        require(ok, "load failed: " + error);
        require(loaded.schema == 1, "schema 1");
        require(loaded.model.architecture == "bailingmoe3" &&
                loaded.model.model_sha256 == sha_hex('a'), "model identity roundtrips");
        require(loaded.model.n_layer == 4 && loaded.model.n_expert == 6 &&
                loaded.model.n_embd == 5, "shape roundtrips");
        require(loaded.layers.size() == saved.layers.size(), "layer count roundtrips");
        for (size_t il = 0; il < saved.layers.size(); ++il) {
            require(loaded.layers[il].rank == saved.layers[il].rank, "rank roundtrips");
            require(loaded.layers[il].a == saved.layers[il].a, "a payload roundtrips bit-exactly");
            require(loaded.layers[il].b == saved.layers[il].b, "b payload roundtrips bit-exactly");
        }
        require(loaded.file_sha256 == saved.file_sha256, "load reports the saved file hash");
        require(moe_router_delta_bytes(loaded) ==
                (size_t(6)*5 + 2*5 + 6*2 + 2*size_t(6)*5)*sizeof(float), "payload byte count");

        // an empty caller hash accepts a delta bound to any model of that shape
        {
            moe_router_delta_model any = model_identity();
            any.model_sha256.clear();
            moe_router_delta d;
            require(moe_router_delta_load(path, any, d, &error), "an unbound caller accepts the delta");
            require(d.model.model_sha256 == sha_hex('a'), "the delta keeps its own binding");
        }

        // ---- identity refusals -------------------------------------------
        {
            moe_router_delta d;
            auto m = model_identity(); m.architecture = "qwen4exp";
            require(!moe_router_delta_load(path, m, d, &error), "wrong architecture is refused");
            m = model_identity(); m.n_layer = 3;
            require(!moe_router_delta_load(path, m, d, &error), "wrong layer count is refused");
            m = model_identity(); m.n_expert = 7;
            require(!moe_router_delta_load(path, m, d, &error), "wrong expert count is refused");
            m = model_identity(); m.n_embd = 4;
            require(!moe_router_delta_load(path, m, d, &error), "wrong embedding size is refused");
            m = model_identity(); m.model_sha256 = sha_hex('b');
            require(!moe_router_delta_load(path, m, d, &error), "a different model hash is refused");
            require(!error.empty(), "refusals carry a message");
            require(d.layers.empty(), "a refused load leaves the delta untouched");
        }

        // ---- corrupt files are refused -----------------------------------
        {
            const std::vector<uint8_t> good = read_file(path);
            moe_router_delta d;
            std::vector<uint8_t> bad = good;
            bad[bad.size()/2] ^= 0x5a;
            write_file(path, bad);
            require(!moe_router_delta_load(path, model_identity(), d, &error), "a flipped payload byte is refused");
            require(error.find("hash") != std::string::npos, "the error names the hash mismatch");

            bad = good;
            bad[0] ^= 0xff;
            write_file(path, bad);
            require(!moe_router_delta_load(path, model_identity(), d, &error), "a bad magic is refused");

            bad = good;
            bad[28] = 1; // reserved0 of the header
            write_file(path, bad);
            require(!moe_router_delta_load(path, model_identity(), d, &error), "a reserved field is refused");

            write_file(path, std::vector<uint8_t>(good.begin(), good.begin() + good.size()/2));
            require(!moe_router_delta_load(path, model_identity(), d, &error), "a truncated file is refused");

            write_file(path, good);
            require(moe_router_delta_load(path, model_identity(), d, &error), "the restored file loads again");
        }

        // ---- save refusals -------------------------------------------------
        {
            moe_router_delta d = make_delta();
            d.layers.pop_back();
            require(!moe_router_delta_save(path, d, &error), "a layer count mismatch is refused");

            d = make_delta();
            d.layers[0].a[0] = std::numeric_limits<float>::quiet_NaN();
            require(!moe_router_delta_save(path, d, &error), "a non-finite weight is refused");

            d = make_delta();
            d.model.model_sha256 = std::string(64, 'z');
            require(!moe_router_delta_save(path, d, &error), "a malformed model hash is refused");

            d = make_delta();
            d.layers[1].rank = 99;
            require(!moe_router_delta_save(path, d, &error), "a rank beyond the model shape is refused");
        }

        // ---- application math ---------------------------------------------
        {
            moe_router_delta d;
            d.model.architecture = "synthetic";
            d.model.n_layer = 2;
            d.model.n_expert = 2;
            d.model.n_embd = 3;
            d.layers.resize(2);
            d.layers[0].rank = 0;
            d.layers[0].a = { 1,0,0, 0,1,0 }; // e0 picks d0, e1 picks d1
            d.layers[1].rank = 2;
            d.layers[1].a = { 1,0,1, 0,1,0 }; // A [2,3]
            d.layers[1].b = { 1,0, 0,1 };     // B [2,2] -> dense rows {1,0,1} and {0,1,0}

            const float x[] = { 2,3,4, 5,6,7 }; // [n_embd=3, n_tokens=2]
            float logits[4] = { 0,0, 0,0 };
            moe_router_delta_apply(d, 0, x, logits, 2, 1.0f);
            require(near(logits[0], 2) && near(logits[1], 3), "layer 0 token 0");
            require(near(logits[2], 5) && near(logits[3], 6), "layer 0 token 1");

            moe_router_delta_apply(d, 1, x, logits, 2, 1.0f);
            require(near(logits[0], 8) && near(logits[1], 6), "layer 1 adds to token 0");
            require(near(logits[2], 17) && near(logits[3], 12), "layer 1 adds to token 1");

            float half[4] = { 0,0, 0,0 };
            moe_router_delta_apply(d, 0, x, half, 2, 0.5f);
            require(near(half[0], 1) && near(half[2], 2.5), "scale blends the delta");

            float untouched[4] = { 1,2, 3,4 };
            moe_router_delta_apply(d, 9, x, untouched, 2, 1.0f);
            require(untouched[0] == 1 && untouched[3] == 4, "an out-of-range layer is a no-op");

            std::vector<float> dense;
            require(moe_router_delta_dense(d, 1, dense), "layer 1 materializes");
            require(dense == std::vector<float>({ 1,0,1, 0,1,0 }), "low-rank product is B*A");

            // a dense copy of the materialized layer applies identically
            moe_router_delta dense_delta = d;
            dense_delta.layers[1].rank = 0;
            dense_delta.layers[1].a = dense;
            dense_delta.layers[1].b.clear();
            float a_lr[4] = { 0,0, 0,0 };
            float b_dense[4] = { 0,0, 0,0 };
            moe_router_delta_apply(d, 1, x, a_lr, 2, 1.0f);
            moe_router_delta_apply(dense_delta, 1, x, b_dense, 2, 1.0f);
            for (int i = 0; i < 4; ++i) {
                require(near(a_lr[i], b_dense[i]), "low-rank and dense application agree");
            }
        }

        // ---- ReMoE normalization ------------------------------------------
        {
            float logits[] = { -1,2,0, 3,-2,0, -1,-2,-3 }; // [n_expert=3, n_tokens=3]
            moe_router_remoe_normalize(logits, 3, 3);
            require(logits[0] == 0.0f && near(logits[1], 1.0) && logits[2] == 0.0f, "token 0 normalizes to expert 1");
            require(near(logits[3], 1.0) && logits[4] == 0.0f && logits[5] == 0.0f, "token 1 normalizes to expert 0");
            require(logits[6] == 0.0f && logits[7] == 0.0f && logits[8] == 0.0f,
                    "an all-negative token stays zero instead of becoming uniform");

            float ties[] = { 1,1,1 };
            moe_router_remoe_normalize(ties, 3, 1);
            require(near(ties[0], 1.0/3.0) && near(ties[1], 1.0/3.0) && near(ties[2], 1.0/3.0),
                    "equal scores split evenly");
        }

        // ---- a delta's effect on reuse, the quality-gate metric -----------
        {
            const uint32_t n_expert = 16;
            const uint32_t n_tokens = 8;
            const uint32_t n_used   = 2;
            std::vector<float> base(size_t(n_expert)*n_tokens, 0.0f);
            for (uint32_t t = 0; t < n_tokens; ++t) {
                base[size_t(t)*n_expert + (t % n_expert)] = 2.0f;
                base[size_t(t)*n_expert + ((t + 8) % n_expert)] = 1.5f;
            }
            const moe_token_choice before = moe_token_choice_topk(base.data(), n_expert, n_tokens, n_used);
            const moe_routing_stats s_before = moe_routing_stats_from_ids(before.experts.data(), n_used, n_tokens, n_expert);
            require(s_before.reuse_ratio == 0.0 && s_before.n_active_experts == 16,
                    "the base router spreads every selection");

            moe_router_delta d;
            d.model.architecture = "synthetic";
            d.model.n_layer = 1;
            d.model.n_expert = n_expert;
            d.model.n_embd = 1;
            d.layers.resize(1);
            d.layers[0].rank = 0;
            d.layers[0].a.assign(n_expert, 0.0f);
            d.layers[0].a[0] = 3.0f; // push expert 0 up for every token

            std::vector<float> x(size_t(n_tokens), 1.0f); // [n_embd=1, n_tokens]
            std::vector<float> after_scores = base;
            moe_router_delta_apply(d, 0, x.data(), after_scores.data(), n_tokens, 1.0f);
            const moe_token_choice after = moe_token_choice_topk(after_scores.data(), n_expert, n_tokens, n_used);
            const moe_routing_stats s_after = moe_routing_stats_from_ids(after.experts.data(), n_used, n_tokens, n_expert);
            require(s_after.reuse_ratio > s_before.reuse_ratio, "the delta increases expert reuse");
            require(s_after.max_share > s_before.max_share, "and concentrates load - the gate needs both numbers");
            require(s_after.n_active_experts < s_before.n_active_experts, "fewer experts serve the batch");
        }

        // ---- the delta changes gating in the predicted direction -----------
        {
            // one token, four experts: base top-2 is {0, 3}
            float logits[] = { 0.4f, 0.2f, 0.1f, 0.3f };
            const moe_token_choice before = moe_token_choice_topk(logits, 4, 1, 2);
            require(before.experts[0] == 0 && before.experts[1] == 3, "the base router picks experts 0 and 3");

            // a dense delta that lifts expert 2 by 1.0 for x = 1
            moe_router_delta d;
            d.model.architecture = "synthetic";
            d.model.n_layer = 1;
            d.model.n_expert = 4;
            d.model.n_embd = 1;
            d.layers.resize(1);
            d.layers[0].rank = 0;
            d.layers[0].a = { 0.0f, 0.0f, 1.0f, 0.0f }; // [n_expert, n_embd]
            const float x[] = { 1.0f };
            moe_router_delta_apply(d, 0, x, logits, 1, 1.0f);
            require(near(logits[2], 1.1), "the delta boosts expert 2");

            const moe_token_choice after = moe_token_choice_topk(logits, 4, 1, 2);
            require(after.experts[0] == 2, "the boosted expert becomes top-1");
            require(after.probs[0] > before.probs[0], "its gate prob rises");
            require(after.experts[1] == 0, "the runner-up is unchanged");
        }

        // ---- the graph-side tensor composition ----------------------------
        // dense, low-rank, and the inert (all-zero) delta: the graph output
        // must equal the host apply path, and a zero delta must not perturb the
        // base logits at all.
        require_graph_delta_matches_host(4, 3, 2, 0, 1.0f);
        require_graph_delta_matches_host(4, 3, 2, 2, 1.0f);
        require_graph_delta_matches_host(4, 3, 2, 0, 0.0f);
        require_graph_delta_matches_host(4, 3, 2, 2, 0.0f);

        std::cout << "[PASS] MoE router delta format, binding, integrity and application ("
                  << checks << " checks)\n";
        std::filesystem::remove_all(dir, ec);
        return 0;
    } catch (const std::exception & e) {
        std::cerr << "[FAIL] " << e.what() << " (" << checks << " checks)\n";
        std::filesystem::remove_all(dir, ec);
        return 1;
    }
}
