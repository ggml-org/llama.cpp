#include "testing.h"

#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "llama.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <random>
#include <string>
#include <vector>

#ifndef _WIN32
#include <signal.h>
#endif

static const uint32_t n_vocab  = 256;
static const uint32_t n_embd   = 256;
static const uint32_t n_ff     = 512;
static const uint32_t n_head   = 2;
static const uint32_t n_layer  = 4;
static const uint32_t n_ff_odd = 288;
static const float target_bpw  = 4.5f;
static bool verbose = false;

static void set_tensor_data(ggml_tensor * tensor, void * /*userdata*/) {
    std::mt19937 gen(std::hash<std::string>{}(tensor->name));
    std::normal_distribution<float> dis(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(tensor));
    for (float & v : data) { v = dis(gen); }
    ggml_backend_tensor_set(tensor, data.data(), 0, ggml_nbytes(tensor));
}

// test model
static bool save_model(const std::string & fname, const uint32_t feed_forward_length) {
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                   "llama");
    gguf_set_val_u32(meta.get(), "llama.vocab_size",                       n_vocab);
    gguf_set_val_u32(meta.get(), "llama.context_length",                   256);
    gguf_set_val_u32(meta.get(), "llama.embedding_length",                 n_embd);
    gguf_set_val_u32(meta.get(), "llama.feed_forward_length",              feed_forward_length);
    gguf_set_val_u32(meta.get(), "llama.block_count",                      n_layer);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count",             n_head);
    gguf_set_val_u32(meta.get(), "llama.attention.head_count_kv",          n_head);
    gguf_set_val_f32(meta.get(), "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                   "none");

    llama_model_params mparams = llama_model_default_params();
    ggml_backend_dev_t devs[] = { nullptr };
    mparams.devices = devs;

    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_tensor_data, nullptr, mparams));
    if (!model) { return false; }
    llama_model_save_to_file(model.get(), fname.c_str());
    return true;
}

// test imatrix
struct imatrix_data {
    std::vector<std::string>        names;
    std::vector<std::vector<float>> values;
    std::vector<std::vector<float>> activations;
    std::vector<std::vector<float>> statistics;
    std::vector<std::string>        stats_schema;
};

// stats schema
static const std::vector<std::string> default_stats_schema = {
    "sum_sq", "mean", "elements", "std_deviation", "skewness", "kurtosis", "gain", "h_norm", "l2_dist", "cossim", "pearson", "covariance"
};

static std::vector<float> make_stats(std::mt19937 & gen, const int64_t n_per_row) {
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    return {
        100.0f + 100.0f * u(gen), // sum_sq
        0.01f * (u(gen) - 0.5f),  // mean
        (float) n_per_row,        // elements
        1.0f + u(gen),            // std_deviation
        u(gen) - 0.5f,            // skewness
        3.0f * u(gen),            // kurtosis
        1.0f + u(gen),            // gain
        80.0f + 20.0f * u(gen),   // h_norm
        10.0f * u(gen),           // l2_dist
        0.5f + 0.5f * u(gen),     // cossim
        0.5f + 0.5f * u(gen),     // pearson
        u(gen),                   // covariance
    };
}

static imatrix_data make_imatrix(const std::string & fname_model, const uint32_t seed) {
    imatrix_data im;

    ggml_context * ctx_meta = nullptr;
    const gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_meta };
    gguf_context_ptr ctx(gguf_init_from_file(fname_model.c_str(), params));
    ggml_context_ptr meta(ctx_meta);
    if (!ctx) { return im; }

    std::mt19937 gen(seed);
    std::uniform_real_distribution<float> u(0.0f, 1.0f);
    for (int64_t i = 0; i < gguf_get_n_tensors(ctx.get()); i++) {
        const char * name = gguf_get_tensor_name(ctx.get(), i);
        const ggml_tensor * tensor = ggml_get_tensor(meta.get(), name);
        if (ggml_n_dims(tensor) < 2 || strcmp(name, "token_embd.weight") == 0) { continue; }

        const int64_t n_per_row = tensor->ne[0];
        std::vector<float> values(n_per_row);
        std::vector<float> activations(n_per_row);
        for (int64_t j = 0; j < n_per_row; j++) {
            activations[j] = u(gen) - 0.5f;
            values[j] = activations[j] * activations[j] + std::exp(2.0f * u(gen) - 1.0f);
        }

        im.names.push_back(name);
        im.values.push_back(std::move(values));
        im.activations.push_back(std::move(activations));
        im.statistics.push_back(make_stats(gen, n_per_row));
    }

    im.stats_schema = default_stats_schema;

    return im;
}

static std::vector<llama_model_imatrix_data> imatrix_list(const imatrix_data & im, const std::vector<std::vector<float>> & data) {
    std::vector<llama_model_imatrix_data> list;
    for (size_t i = 0; i < im.names.size(); i++) {
        if (data[i].empty()) { continue; }
        list.push_back({ im.names[i].c_str(), data[i].data(), data[i].size() });
    }

    list.push_back({ nullptr, nullptr, 0 });

    return list;
}

struct quant_run {
    uint32_t rc = 1; // 0 when quantization succeeds and output is processed
    std::string log;
    int64_t file_type = -1;
    std::map<std::string, ggml_type> types;
    size_t n_bytes = 0; // tensor data
    size_t n_elements = 0;
    size_t file_size = 0;
};

static void log_callback(ggml_log_level /*level*/, const char * text, void * user_data) {
    if (user_data) { static_cast<std::string *>(user_data)->append(text); }
    if (verbose) { fputs(text, stderr); }
}

static quant_run quantize(const std::string & fname_inp, const std::string & fname_out, const imatrix_data & im, llama_model_quantize_params params) {
    const auto values      = imatrix_list(im, im.values);
    const auto activations = imatrix_list(im, im.activations);
    const auto statistics  = imatrix_list(im, im.statistics);
    std::vector<const char *> stats_schema;
    for (const auto & name : im.stats_schema) { stats_schema.push_back(name.c_str()); }
    stats_schema.push_back(nullptr);
    params.imatrix      = values.data();
    params.activations  = activations.data();
    params.statistics   = statistics.data();
    params.stats_schema = im.stats_schema.empty() ? nullptr : stats_schema.data();

    quant_run run;
    // clear previous run's output
    std::filesystem::remove(fname_out);
    llama_log_set(log_callback, &run.log);
    run.rc = llama_model_quantize(fname_inp.c_str(), fname_out.c_str(), &params);
    llama_log_set(log_callback, nullptr);
    if (run.rc != 0) { return run; }

    ggml_context * ctx_meta = nullptr;
    const gguf_init_params gparams = { /*.no_alloc =*/ true, /*.ctx =*/ &ctx_meta };
    gguf_context_ptr ctx(gguf_init_from_file(fname_out.c_str(), gparams));
    ggml_context_ptr meta(ctx_meta);
    if (!ctx) {
        run.rc = 1;
        return run;
    }

    for (int64_t i = 0; i < gguf_get_n_tensors(ctx.get()); i++) {
        const char * name = gguf_get_tensor_name(ctx.get(), i);
        run.types[name] = gguf_get_tensor_type(ctx.get(), i);
        run.n_bytes    += gguf_get_tensor_size(ctx.get(), i);
        run.n_elements += ggml_nelements(ggml_get_tensor(meta.get(), name));
    }

    const int64_t file_type_id = gguf_find_key(ctx.get(), "general.file_type");
    run.file_type = file_type_id >= 0 ? gguf_get_val_u32(ctx.get(), file_type_id) : -1;
    run.file_size = std::filesystem::file_size(fname_out);

    return run;
}

static size_t count_matches(const std::string & log, const std::string & text) {
    size_t n = 0;
    for (size_t pos = log.find(text); pos != std::string::npos; pos = log.find(text, pos + text.size())) { n++; }

    return n;
}

static size_t logged_number(const std::string & log, const std::string & text) {
    const size_t pos = log.find(text);
    return pos == std::string::npos ? SIZE_MAX : (size_t) std::strtoull(log.c_str() + pos + text.size(), nullptr, 10);
}

static size_t count_type(const quant_run & run, const ggml_type type) {
    size_t n = 0;
    for (const auto & it : run.types) { n += it.second == type; }

    return n;
}

static size_t count_type_changes(const quant_run & a, const quant_run & b) {
    size_t n = 0;
    for (const auto & it : a.types) {
        const auto other = b.types.find(it.first);
        n += other == b.types.end() || other->second != it.second;
    }

    return n;
}

// the type name of a tensor in a run's output, or "none" if the output has no such tensor
static std::string type_name_of(const quant_run & run, const std::string & name) {
    const auto it = run.types.find(name);
    return it == run.types.end() ? "none" : ggml_type_name(it->second);
}

// tensor quantization mix rows
static std::vector<std::string> mix_rows(const quant_run & run) {
    std::vector<std::string> rows;
    for (size_t pos = run.log.find("\terror: "); pos != std::string::npos; pos = run.log.find("\terror: ", pos + 1)) {
        const size_t start = run.log.rfind('\n', pos) + 1;
        rows.push_back(run.log.substr(start, run.log.find('\n', pos) - start));
    }

    return rows;
}

static size_t count_row_changes(const quant_run & a, const quant_run & b) {
    const std::vector<std::string> rows_a = mix_rows(a);
    const std::vector<std::string> rows_b = mix_rows(b);
    if (rows_a.empty() || rows_a.size() != rows_b.size()) { return SIZE_MAX; }

    size_t n = 0;
    for (size_t i = 0; i < rows_a.size(); i++) { n += rows_a[i] != rows_b[i]; }

    return n;
}

static std::string read_file(const std::string & fname) {
    std::ifstream file(fname, std::ios::binary);
    return std::string(std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>());
}

static void write_file(const std::string & fname, const std::string & data) {
    std::ofstream file(fname, std::ios::binary);
    file << data;
}

static const size_t state_header_size    = 24; // magic, model id, tensor count
static const size_t state_entry_size     = 28; // candidate count, choice, min and max bpw, elements
static const size_t state_candidate_size = 24; // type, bpw, bytes, error

// offset of the first tensor's candidate count; 0 if the checkpoint holds no candidate
static size_t first_count_offset(const std::string & state) {
    uint32_t len = 0;
    if (state.size() < state_header_size + sizeof(len)) { return 0; }
    memcpy(&len, state.data() + state_header_size, sizeof(len));
    const size_t offset = state_header_size + sizeof(len) + len;

    return state.size() >= offset + state_entry_size + state_candidate_size ? offset : 0;
}

struct fixture {
    std::string  fname_model;
    std::string  fname_out;
    std::string  fname_state;
    imatrix_data im;
    quant_run    base;
};

// first run parameters
static llama_model_quantize_params base_params(const fixture & f) {
    llama_model_quantize_params params = llama_model_quantize_default_params();
    params.nthread    = 4;
    params.target_bpw = target_bpw;
    params.state_file = f.fname_state.c_str();

    return params;
}

static std::string sibling_path(const fixture & f, const std::string & name) {
    return (std::filesystem::path(f.fname_state).parent_path() / name).string();
}

// degrade-one dKL rows set at q2_K (the probe type of every scored tensor), or at the given types
struct probe_rows {
    std::vector<std::string> names;
    std::vector<double>      dkl;
    std::vector<ggml_type>   types; // empty for q2_K

    std::vector<llama_model_probe_data> list() const {
        std::vector<llama_model_probe_data> rows;
        for (size_t i = 0; i < names.size(); i++) { rows.push_back({ names[i].c_str(), types.empty() ? GGML_TYPE_Q2_K : types[i], dkl[i] }); }
        rows.push_back({ nullptr, GGML_TYPE_COUNT, 0.0 });

        return rows;
    }
};

static std::vector<std::string> scored_names(const fixture & f) {
    std::vector<std::string> names;
    for (const auto & it : f.base.types) {
        if (it.second != GGML_TYPE_F32) { names.push_back(it.first); }
    }

    return names;
}

struct probe_scores {
    std::string type;
    double      dkl   = 0.0;
    double      error = 0.0;
    double      scale = 0.0;
};

static std::map<std::string, probe_scores> measured_scores(const quant_run & run) {
    std::map<std::string, probe_scores> scores;
    const std::string tag = "score: ";
    for (size_t pos = run.log.find(tag); pos != std::string::npos; pos = run.log.find(tag, pos + 1)) {
        char name[256];
        char type[32];
        probe_scores p;
        if (sscanf(run.log.c_str() + pos + tag.size(), "%255s %31s dkl=%lf err=%lf scale=%lf", name, type, &p.dkl, &p.error, &p.scale) == 5) {
            p.type = type;
            scores[name] = p;
        }
    }

    return scores;
}

static std::map<std::string, probe_scores> probe_errors(const fixture & f) {
    probe_rows ones;
    ones.names = scored_names(f);
    ones.dkl.assign(ones.names.size(), 1.0);
    const auto rows = ones.list();

    llama_model_quantize_params params = base_params(f);
    params.state_file = nullptr;
    params.dkl_probes = rows.data();

    return measured_scores(quantize(f.fname_model, f.fname_out, f.im, params));
}

static probe_rows scaled_rows(const std::map<std::string, probe_scores> & errors, const std::map<std::string, int> & exponents, const int exponent_rest) {
    probe_rows rows;
    for (const auto & [name, p] : errors) {
        const auto it = exponents.find(name);
        rows.names.push_back(name);
        rows.dkl.push_back(std::ldexp(p.error, it == exponents.end() ? exponent_rest : it->second));
    }

    return rows;
}

static std::string mix_row_of(const quant_run & run, const std::string & name) {
    for (const auto & row : mix_rows(run)) {
        if (row.find(" " + name + " ") != std::string::npos) { return row; }
    }

    return "";
}

static uint64_t state_magic(const std::string & state) {
    uint64_t magic = 0;
    if (state.size() >= sizeof(magic)) { memcpy(&magic, state.data(), sizeof(magic)); }

    return magic;
}

static double type_bpw(const quant_run & run, const std::string & name) {
    const auto it = run.types.find(name);
    return it == run.types.end() ? 0.0 : 8.0 * ggml_type_size(it->second) / ggml_blck_size(it->second);
}

static std::string no_score_error(const size_t n_rows, const size_t n_stray, const size_t n_excluded, const size_t n_bad_dkl, const size_t n_other_type) {
    char text[512];
    snprintf(text, sizeof(text), "no tensor has a measured score; of the %zu dKL probes, %zu with no matching tensor, %zu are at an excluded probe type, %zu have a dKL that is not finite and positive, %zu name a scored tensor at another type than its probe type",
        n_rows, n_stray, n_excluded, n_bad_dkl, n_other_type);

    return text;
}

static void test_target_bpw(testing & t, const fixture & f) {
    const double bpw = 8.0 * f.base.n_bytes / f.base.n_elements;
    t.log("final bpw " + std::to_string(bpw));
    t.assert_true("bpw does not exceed the target", bpw <= target_bpw);
    t.assert_true("bpw is within 0.05 of the target", bpw > target_bpw - 0.05);
}

static void test_state_checkpoint(testing & t, const fixture & f) {
    const size_t n_scored = count_matches(f.base.log, "processing tensor");
    const std::string n_tensors = std::to_string(n_scored) + " tensors";
    t.assert_true("first run scores tensors", n_scored > 0);
    t.assert_equal("first run saves the checkpoint", (size_t) 1, count_matches(f.base.log, "saved target progress for " + n_tensors + " to " + f.fname_state));

    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, base_params(f));
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("second run loads the checkpoint", (size_t) 1, count_matches(run.log, "using " + f.fname_state + " (data for " + n_tensors + " loaded)"));
    t.assert_equal("second run scores no tensor", (size_t) 0, count_matches(run.log, "processing tensor"));
    t.assert_equal("tensors whose type changed", (size_t) 0, count_type_changes(f.base, run));
}

static void test_target_size(testing & t, const fixture & f) {
    llama_model_quantize_params params = base_params(f);
    params.target_bpw  = -1.0f;
    params.target_size = (int64_t) f.base.file_size * 9 / 10;
    params.ftype       = LLAMA_FTYPE_MOSTLY_F16; // placeholder the CLI passes with --target-size

    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, run.rc);

    const int64_t diff = (int64_t) run.file_size - params.target_size;
    t.log("file size " + std::to_string(run.file_size) + ", " + std::to_string(diff) + " bytes from the target");
    t.assert_true("the file is within 8 KiB of the target", std::abs(diff) <= 8 * 1024);
    // general.file_type labels the quantized tensors, not the F16 placeholder
    size_t n_majority = 0;
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        if ((ggml_type) i != GGML_TYPE_F32) {
            n_majority = std::max(n_majority, count_type(run, (ggml_type) i));
        }
    }
    const std::string file_type_name = llama_ftype_name((llama_ftype) run.file_type);
    std::string majority_name;
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        if ((ggml_type) i != GGML_TYPE_F32 && count_type(run, (ggml_type) i) == n_majority) {
            std::string type_name = ggml_type_name((ggml_type) i);
            std::string type_name_upper = type_name;
            for (char & c : type_name_upper) { c = std::toupper((unsigned char) c); }
            if (file_type_name.find(type_name_upper) != std::string::npos) {
                majority_name = type_name;
            }
        }
    }
    t.log("file_type " + std::to_string(run.file_type) + " (" + file_type_name + "), majority " + majority_name + " x" + std::to_string(n_majority));
    t.assert_true("a majority non-F32 tensor type exists", n_majority > 0);
    t.assert_true("general.file_type is not the F16 placeholder", run.file_type != LLAMA_FTYPE_MOSTLY_F16);
    t.assert_true("general.file_type names a majority tensor type", !majority_name.empty());
}

static void test_excluded_type(testing & t, const fixture & f) {
    ggml_type excluded = GGML_TYPE_COUNT;
    for (const auto & it : f.base.types) {
        if (it.second != GGML_TYPE_F32 && (excluded == GGML_TYPE_COUNT || count_type(f.base, it.second) > count_type(f.base, excluded))) {
            excluded = it.second;
        }
    }

    t.assert_true("first run selects a type", excluded != GGML_TYPE_COUNT);
    if (excluded == GGML_TYPE_COUNT) { return; }
    t.log(std::string("excluding ") + ggml_type_name(excluded) + ", the type of " + std::to_string(count_type(f.base, excluded)) + " tensors");

    const ggml_type exclude[] = { excluded, GGML_TYPE_COUNT };
    llama_model_quantize_params params = base_params(f);
    params.target_exclude = exclude;

    params.state_file = nullptr;
    const quant_run scored = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, scored.rc);
    t.assert_equal("scored with excluded types, tensors of the excluded type", (size_t) 0, count_type(scored, excluded));

    params.state_file = f.fname_state.c_str();
    const std::string n_tensors = std::to_string(count_matches(f.base.log, "processing tensor")) + " tensors";
    const quant_run loaded = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, loaded.rc);
    t.assert_equal("run loads the checkpoint", (size_t) 1, count_matches(loaded.log, "using " + f.fname_state + " (data for " + n_tensors + " loaded)"));
    t.assert_equal("run scores no tensor", (size_t) 0, count_matches(loaded.log, "processing tensor"));
    t.assert_equal("loaded from checkpoint, tensors of the excluded type", (size_t) 0, count_type(loaded, excluded));
    t.assert_equal("run warns that the checkpoint is not saved", (size_t) 1, count_matches(loaded.log, "state checkpoint cannot be saved while --target-exclude is active"));
    t.assert_equal("checkpoint is not saved while types are excluded", (size_t) 0, count_matches(loaded.log, "saved target progress"));
}

static void test_all_types_excluded(testing & t, const fixture & f) {
    // every quantized type, F16 and BF16: a superset of the selection pool
    std::vector<ggml_type> exclude;
    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        const ggml_type type = (ggml_type) i;
        if (ggml_is_quantized(type) || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) { exclude.push_back(type); }
    }
    exclude.push_back(GGML_TYPE_COUNT);

    llama_model_quantize_params params = base_params(f);
    params.state_file     = nullptr;
    params.target_exclude = exclude.data();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);

    t.assert_equal("excluding every type of the selection pool fails the call", 1u, run.rc);
    t.assert_equal("the error says every type of the pool is excluded", (size_t) 1, count_matches(run.log, "--target-exclude excludes every quant type in the selection pool"));
}

static void test_unknown_type(testing & t, const fixture & f) {
    std::string state = read_file(f.fname_state);
    const size_t offset = first_count_offset(state);
    t.assert_true("first run's checkpoint holds a candidate", offset > 0);
    if (offset == 0) { return; }

    // type 4 was Q4_2; within ggml_type range but invalid
    const int32_t type = 4;
    memcpy(&state[offset + state_entry_size], &type, sizeof(type));
    const std::string fname = sibling_path(f, "unknown.bpw_state");
    write_file(fname, state);

    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("unknown type is reported", (size_t) 1, count_matches(run.log, "candidate type is not in the selection pool, ignoring state file"));
    t.assert_equal("unknown checkpoint is not loaded", (size_t) 0, count_matches(run.log, "using " + fname));
    t.assert_equal("unknown checkpoint is scored again", count_matches(f.base.log, "processing tensor"), count_matches(run.log, "processing tensor"));
    t.assert_equal("scored again, tensors whose type changed", (size_t) 0, count_type_changes(f.base, run));
}

static void test_zero_candidates(testing & t, const fixture & f) {
    std::string state = read_file(f.fname_state);
    const size_t offset = first_count_offset(state);
    t.assert_true("the first run's checkpoint holds a candidate", offset > 0);
    if (offset == 0) { return; }

    // drop the first tensor's candidates
    uint64_t n = 0;
    memcpy(&n, &state[offset], sizeof(n));
    state.erase(offset + state_entry_size, n * state_candidate_size);
    n = 0;
    memcpy(&state[offset], &n, sizeof(n));
    const std::string fname = sibling_path(f, "zero.bpw_state");
    write_file(fname, state);

    // with a type excluded, an empty candidate list that is loaded fails the call instead of crashing the test
    const ggml_type exclude[] = { GGML_TYPE_IQ1_S, GGML_TYPE_COUNT };
    llama_model_quantize_params params = base_params(f);
    params.state_file     = fname.c_str();
    params.target_exclude = exclude;
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("empty candidate list is reported", (size_t) 1, count_matches(run.log, "candidate count out of range, ignoring state file"));
    t.assert_equal("checkpoint with an empty candidate list is not loaded", (size_t) 0, count_matches(run.log, "using " + fname));
    t.assert_equal("checkpoint with an empty candidate list is scored again", count_matches(f.base.log, "processing tensor"), count_matches(run.log, "processing tensor"));
}

static void test_truncated(testing & t, const fixture & f) {
    const std::string state = read_file(f.fname_state);
    const size_t offset = first_count_offset(state);
    t.assert_true("first run's checkpoint has a candidate", offset > 0);
    if (offset == 0) { return; }

    // cut before the first candidate count, then before the first candidate type
    const std::string fname = sibling_path(f, "truncated.bpw_state");
    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    write_file(fname, state.substr(0, offset));
    const quant_run at_count = quantize(f.fname_model, f.fname_out, f.im, params);
    write_file(fname, state.substr(0, offset + state_entry_size));
    const quant_run at_type = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, at_count.rc);
    t.assert_equal("checkpoint cut before a candidate count is reported as truncated", (size_t) 1, count_matches(at_count.log, "state file truncated or read error, ignoring"));
    t.assert_equal("quantize succeeds", 0u, at_type.rc);
    t.assert_equal("checkpoint cut before a candidate type is reported as truncated", (size_t) 1, count_matches(at_type.log, "state file truncated or read error, ignoring"));
}

static void test_missing_dir(testing & t, const fixture & f) {
    const std::string dir   = sibling_path(f, "no-such-dir");
    const std::string fname = (std::filesystem::path(dir) / "model.bpw_state").string();

    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("path in missing directory fails", 1u, run.rc);
    t.assert_equal("path in missing directory is reported", (size_t) 1, count_matches(run.log, "failed to open " + fname + ": "));
    t.assert_equal("path in missing directory stops execution before scoring", (size_t) 0, count_matches(run.log, "processing tensor"));
    t.assert_true("missing directory is not created", !std::filesystem::exists(dir));
}

static void test_unreadable_file(testing & t, const fixture & f) {
#ifdef _WIN32
    GGML_UNUSED(f);
    t.skip("POSIX permissions only");
#else
    namespace fs = std::filesystem;
    std::error_code ec;
    const std::string fname = sibling_path(f, "locked.bpw_state");
    write_file(fname, "forbidden");
    // write-only, so that a probe that opens the file for writing could still damage it
    fs::permissions(fname, fs::perms::owner_write, ec);
    if (std::ifstream(fname).good()) {
        fs::permissions(fname, fs::perms::owner_read | fs::perms::owner_write, ec);
        t.skip("the file can still be read, as by root");
        return;
    }

    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    const bool kept_perms = fs::status(fname, ec).permissions() == fs::perms::owner_write;
    fs::permissions(fname, fs::perms::owner_read | fs::perms::owner_write, ec);
    t.assert_equal("an unreadable file fails the call", 1u, run.rc);
    t.assert_equal("an unreadable file is reported", (size_t) 1, count_matches(run.log, "failed to open " + fname + ": "));
    t.assert_equal("an unreadable file stops the run before scoring", (size_t) 0, count_matches(run.log, "processing tensor"));
    t.assert_true("an unreadable file keeps its permissions", kept_perms);
    t.assert_true("an unreadable file keeps its content", read_file(fname) == "forbidden");
#endif
}

static void test_directory_path(testing & t, const fixture & f) {
    const std::string fname = sibling_path(f, "dir.bpw_state");
    std::filesystem::create_directory(fname);

    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("a directory instead of a file fails the call", 1u, run.rc);
    t.assert_equal("a directory instead of a file is reported", (size_t) 1, count_matches(run.log, "failed to open " + fname + ": "));
    t.assert_equal("a directory stops the run before scoring", (size_t) 0, count_matches(run.log, "processing tensor"));
    t.assert_true("the directory is left as it was", std::filesystem::is_directory(fname) && std::filesystem::is_empty(fname));
}

static void test_save_error(testing & t, const fixture & f) {
    const std::string fname = sibling_path(f, "unsaved.bpw_state");
    write_file(fname, read_file(f.fname_state));
    std::filesystem::create_directory(fname + ".tmp");

    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("a failed save is reported", (size_t) 1, count_matches(run.log, "failed to save progress to " + fname + ".tmp (open error)"));
    t.assert_equal("a failed save logs no saved checkpoint", (size_t) 0, count_matches(run.log, "saved target progress"));
}

static void test_imatrix_swap(testing & t, const fixture & f) {
    const imatrix_data im = make_imatrix(f.fname_model, 4321);
    const std::string fname = sibling_path(f, "swap.bpw_state");
    write_file(fname, read_file(f.fname_state));

    llama_model_quantize_params params = base_params(f);
    params.state_file = nullptr;
    const quant_run fresh = quantize(f.fname_model, f.fname_out, im, params);
    params.state_file = fname.c_str();
    const quant_run reused = quantize(f.fname_model, f.fname_out, im, params);
    t.log(std::to_string(count_type_changes(f.base, fresh)) + " tensors change type with the other imatrix");
    t.assert_equal("quantize succeeds", 0u, fresh.rc);
    t.assert_equal("quantize succeeds", 0u, reused.rc);
    t.assert_equal("a checkpoint from another imatrix is reported", (size_t) 1, count_matches(reused.log, "state file does not match this model, imatrix or pruned layers, ignoring"));
    t.assert_equal("a checkpoint from another imatrix is scored again", count_matches(f.base.log, "processing tensor"), count_matches(reused.log, "processing tensor"));
    t.assert_equal("scored again with another imatrix, tensors whose type differs from a fresh run", (size_t) 0, count_type_changes(fresh, reused));
}

static void test_imatrix_parts(testing & t, const fixture & f) {
    // one float doubled in one list at a time
    auto check = [&](const std::string & part, const imatrix_data & im) {
        const std::string fname = sibling_path(f, part + ".bpw_state");
        write_file(fname, read_file(f.fname_state));

        llama_model_quantize_params params = base_params(f);
        params.state_file = fname.c_str();
        const quant_run run = quantize(f.fname_model, f.fname_out, im, params);
        t.assert_equal("quantize succeeds", 0u, run.rc);
        t.assert_equal("a checkpoint from other " + part + " is reported", (size_t) 1, count_matches(run.log, "state file does not match this model, imatrix or pruned layers, ignoring"));
        t.assert_equal("a checkpoint from other " + part + " is scored again", count_matches(f.base.log, "processing tensor"), count_matches(run.log, "processing tensor"));
    };

    imatrix_data im = f.im;
    im.values[0][0] *= 2.0f;
    check("values", im);

    im = f.im;
    im.activations[0][0] *= 2.0f;
    check("activations", im);

    im = f.im;
    im.statistics[0][0] *= 2.0f;
    check("statistics", im);
}

static void test_imatrix_order(testing & t, const fixture & f) {
    // the same imatrix data, passed in reverse order
    imatrix_data im = f.im;
    std::reverse(im.names.begin(),       im.names.end());
    std::reverse(im.values.begin(),      im.values.end());
    std::reverse(im.activations.begin(), im.activations.end());
    std::reverse(im.statistics.begin(),  im.statistics.end());
    const std::string fname = sibling_path(f, "reversed.bpw_state");
    write_file(fname, read_file(f.fname_state));

    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    const std::string n_tensors = std::to_string(count_matches(f.base.log, "processing tensor")) + " tensors";
    const quant_run run = quantize(f.fname_model, f.fname_out, im, params);
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("the same imatrix in another order loads the checkpoint", (size_t) 1, count_matches(run.log, "using " + fname + " (data for " + n_tensors + " loaded)"));
    t.assert_equal("the same imatrix in another order scores no tensor", (size_t) 0, count_matches(run.log, "processing tensor"));
}

static void test_pruned_layer(testing & t, const fixture & f) {
    // pruning a block renumbers the ones after it
    const int32_t prune[] = { 1, -1 };
    const std::string fname = sibling_path(f, "pruned.bpw_state");
    write_file(fname, read_file(f.fname_state));

    llama_model_quantize_params params = base_params(f);
    params.prune_layers = prune;
    params.state_file   = nullptr;
    const quant_run fresh = quantize(f.fname_model, f.fname_out, f.im, params);
    params.state_file = fname.c_str();
    const quant_run reused = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, fresh.rc);
    t.assert_equal("quantize succeeds", 0u, reused.rc);
    t.assert_equal("a checkpoint without pruning is reported", (size_t) 1, count_matches(reused.log, "state file does not match this model, imatrix or pruned layers, ignoring"));
    t.assert_equal("a checkpoint without pruning is scored again", count_matches(fresh.log, "processing tensor"), count_matches(reused.log, "processing tensor"));
    t.assert_equal("scored again with a pruned block, tensors whose type differs from a fresh run", (size_t) 0, count_type_changes(fresh, reused));

    // another block pruned, reusing the checkpoint saved for block 1
    const int32_t prune_other[] = { 2, -1 };
    params.prune_layers = prune_other;
    const quant_run other = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("the pruned run saves its checkpoint", (size_t) 1, count_matches(reused.log, "saved target progress"));
    t.assert_equal("quantize succeeds", 0u, other.rc);
    t.assert_equal("a checkpoint for another pruned block is reported", (size_t) 1, count_matches(other.log, "state file does not match this model, imatrix or pruned layers, ignoring"));
    t.assert_equal("a checkpoint for another pruned block is scored again", count_matches(fresh.log, "processing tensor"), count_matches(other.log, "processing tensor"));
}

static void test_stats_order(testing & t, const fixture & f) {
    // stats in reverse order
    imatrix_data im = f.im;
    std::reverse(im.stats_schema.begin(), im.stats_schema.end());
    for (auto & stats : im.statistics) { std::reverse(stats.begin(), stats.end()); }

    llama_model_quantize_params params = base_params(f);
    params.state_file = nullptr;
    const quant_run run = quantize(f.fname_model, f.fname_out, im, params);
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("statistics in different order", (size_t) 0, count_matches(run.log, "skipping CNIF"));
    t.assert_equal("statistics in different order, rows that changed", (size_t) 0, count_row_changes(f.base, run));
}

static void test_stats_missing(testing & t, const fixture & f) {
    // tensor whose stats vector is cut short or left out
    const size_t k = std::find(f.im.names.begin(), f.im.names.end(), "blk.1.ffn_down.weight") - f.im.names.begin();
    t.assert_true("imatrix has blk.1.ffn_down.weight", k < f.im.names.size());
    if (k == f.im.names.size()) { return; }

    // pearson under another name
    imatrix_data renamed = f.im;
    std::replace(renamed.stats_schema.begin(), renamed.stats_schema.end(), std::string("pearson"), std::string("spearman"));
    const std::string fname = sibling_path(f, "renamed.bpw_state");
    write_file(fname, read_file(f.fname_state));

    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    const quant_run missing = quantize(f.fname_model, f.fname_out, renamed, params);

    // no names
    imatrix_data unnamed = f.im;
    unnamed.stats_schema.clear();
    params.state_file = nullptr;
    const quant_run no_names = quantize(f.fname_model, f.fname_out, unnamed, params);

    // stats vector cut before pearson
    imatrix_data cut = f.im;
    cut.statistics[k].resize(10);
    const quant_run short_stats = quantize(f.fname_model, f.fname_out, cut, params);
    imatrix_data dropped = f.im;
    dropped.statistics[k].clear();
    const quant_run no_stats = quantize(f.fname_model, f.fname_out, dropped, params);

    const size_t n_changed = count_row_changes(f.base, missing);
    t.log(std::to_string(n_changed) + " mix rows change without CNIF");
    t.assert_equal("quantize succeeds", 0u, missing.rc);
    t.assert_true("missing metric changes the mix", n_changed > 0 && n_changed != SIZE_MAX);
    t.assert_equal("missing metric is reported", (size_t) 1, count_matches(missing.log, "statistics have no pearson metric, skipping CNIF"));
    t.assert_equal("checkpoint with different statistics names is reported", (size_t) 1, count_matches(missing.log, "state file does not match this model, imatrix or pruned layers, ignoring"));
    t.assert_equal("checkpoint with different statistics names is scored again", count_matches(f.base.log, "processing tensor"), count_matches(missing.log, "processing tensor"));
    t.assert_equal("quantize succeeds", 0u, no_names.rc);
    t.assert_equal("statistics without names are reported", (size_t) 1, count_matches(no_names.log, "statistics have no sum_sq metric, skipping CNIF"));
    t.assert_equal("statistics without names log one line", (size_t) 1, count_matches(no_names.log, "skipping CNIF"));
    t.assert_equal("statistics without names, rows that differ from a missing metric", (size_t) 0, count_row_changes(missing, no_names));
    t.assert_equal("quantize succeeds", 0u, short_stats.rc);
    t.assert_equal("a short stats vector is not reported as a missing metric", (size_t) 0, count_matches(short_stats.log, "skipping CNIF"));
    t.assert_equal("quantize succeeds", 0u, no_stats.rc);
    t.assert_equal("a short stats vector, rows that differ from a left-out one", (size_t) 0, count_row_changes(no_stats, short_stats));
}

// counts its calls, and asks to stop at call number stop_at only
struct terminate_probe {
    size_t n_calls = 0;
    size_t stop_at = 0;
};

static bool terminate_at(void * data) {
    auto * probe = static_cast<terminate_probe *>(data);
    return ++probe->n_calls == probe->stop_at;
}

static void test_abort_callback(testing & t, const fixture & f) {
    // full scoring no interruptions
    terminate_probe counter;
    llama_model_quantize_params params = base_params(f);
    params.state_file          = nullptr;
    params.abort_callback      = terminate_at;
    params.abort_callback_data = &counter;
    const quant_run counted = quantize(f.fname_model, f.fname_out, f.im, params);

    // interrupt at half the calls
    terminate_probe stopper;
    stopper.stop_at = counter.n_calls / 2;
    const std::string fname = sibling_path(f, "interrupted.bpw_state");
    params.state_file          = fname.c_str();
    params.abort_callback_data = &stopper;
    const quant_run stopped = quantize(f.fname_model, f.fname_out, f.im, params);
    const bool stopped_wrote = std::filesystem::exists(f.fname_out);
    params.abort_callback = nullptr;
    const quant_run resumed = quantize(f.fname_model, f.fname_out, f.im, params);

    const size_t n_total = count_matches(f.base.log, "processing tensor");
    const size_t n_saved = logged_number(stopped.log, "interrupted, saving progress for ");
    t.log(std::to_string(n_saved) + " of " + std::to_string(n_total) + " tensors scored before the stop at call " + std::to_string(stopper.stop_at) + " of " + std::to_string(counter.n_calls));
    t.assert_equal("quantize succeeds", 0u, counted.rc);
    t.assert_equal("a callback that never asks to stop, mix rows that changed", (size_t) 0, count_row_changes(f.base, counted));
    t.assert_equal("the interrupted call fails", 1u, stopped.rc);
    t.assert_equal("the stop is reported", (size_t) 1, count_matches(stopped.log, "failed to quantize: interrupted"));
    t.assert_true("the stop comes part way through the scoring", n_saved > 0 && n_saved < n_total);
    t.assert_equal("the stopped run saves what it scored", (size_t) 1, count_matches(stopped.log, "saved target progress for " + std::to_string(n_saved) + " tensors to " + fname));
    t.assert_true("the stopped run writes no output", !stopped_wrote);
    t.assert_equal("quantize succeeds", 0u, resumed.rc);
    t.assert_equal("the resumed run loads the saved tensors", (size_t) 1, count_matches(resumed.log, "using " + fname + " (data for " + std::to_string(n_saved) + " tensors loaded)"));
    t.assert_equal("the resumed run scores the rest", n_total - n_saved, count_matches(resumed.log, "processing tensor"));
    t.assert_equal("resumed, mix rows that differ from the first run", (size_t) 0, count_row_changes(f.base, resumed));

    // without a target, the main loop calls it once per tensor
    terminate_probe loop_stopper;
    loop_stopper.stop_at = 2;
    llama_model_quantize_params plain = llama_model_quantize_default_params();
    plain.nthread             = 4;
    plain.abort_callback      = terminate_at;
    plain.abort_callback_data = &loop_stopper;
    const quant_run main_loop = quantize(f.fname_model, f.fname_out, f.im, plain);
    t.assert_equal("a stop in the main loop fails the call", 1u, main_loop.rc);
    t.assert_equal("a stop in the main loop is reported", (size_t) 1, count_matches(main_loop.log, "failed to quantize: interrupted"));
    t.assert_equal("the main loop stops at the call that asks", (size_t) 2, loop_stopper.n_calls);
}

static void test_interrupt_first_call(testing & t, const fixture & f) {
    // a copy of the checkpoint, stopped at the first call, before the workers read it back
    const size_t n_total = count_matches(f.base.log, "processing tensor");
    const std::string fname = sibling_path(f, "first-call.bpw_state");
    write_file(fname, read_file(f.fname_state));
    terminate_probe stopper;
    stopper.stop_at = 1;
    llama_model_quantize_params params = base_params(f);
    params.state_file          = fname.c_str();
    params.abort_callback      = terminate_at;
    params.abort_callback_data = &stopper;
    const quant_run stopped = quantize(f.fname_model, f.fname_out, f.im, params);
    params.abort_callback = nullptr;
    const quant_run resumed = quantize(f.fname_model, f.fname_out, f.im, params);

    t.assert_equal("the stopped call fails", 1u, stopped.rc);
    t.assert_equal("the checkpoint keeps its tensors", (size_t) 1, count_matches(resumed.log, "using " + fname + " (data for " + std::to_string(n_total) + " tensors loaded)"));
    t.assert_equal("the next run scores nothing", (size_t) 0, count_matches(resumed.log, "processing tensor"));
}

#ifndef _WIN32
static void app_signal_handler(int, siginfo_t *, void *) {}

// true when both have the same handler, flags and mask
static bool same_action(const struct sigaction & a, const struct sigaction & b) {
    if (a.sa_flags != b.sa_flags) { return false; }
    if ((a.sa_flags & SA_SIGINFO) ? a.sa_sigaction != b.sa_sigaction : a.sa_handler != b.sa_handler) { return false; }
    for (int sig = 1; sig < NSIG; sig++) {
        if (sigismember(&a.sa_mask, sig) != sigismember(&b.sa_mask, sig)) { return false; }
    }

    return true;
}

// read SIGINT and SIGTERM disposition
struct disposition_probe {
    size_t n_calls = 0;
    struct sigaction during[2];
};

static bool probe_dispositions(void * data) {
    auto * probe = static_cast<disposition_probe *>(data);
    if (probe->n_calls++ == 0) {
        sigaction(SIGINT,  nullptr, &probe->during[0]);
        sigaction(SIGTERM, nullptr, &probe->during[1]);
    }

    return false;
}
#endif

static void test_signal_handlers(testing & t, const fixture & f) {
#ifdef _WIN32
    GGML_UNUSED(f);
    t.skip("POSIX signals only");
#else
    struct sigaction app = {};
    app.sa_sigaction = app_signal_handler;
    app.sa_flags = SA_SIGINFO;
    sigemptyset(&app.sa_mask);
    sigaddset(&app.sa_mask, SIGTERM);

    const int signals[] = { SIGINT, SIGTERM };
    struct sigaction prev[2], before[2], after[2];
    for (int i = 0; i < 2; i++) {
        sigaction(signals[i], &app, &prev[i]);
        sigaction(signals[i], nullptr, &before[i]);
    }

    // checkpoint exists, should not score
    const std::string fname = sibling_path(f, "signals.bpw_state");
    write_file(fname, read_file(f.fname_state));
    disposition_probe probe = {};
    llama_model_quantize_params params = base_params(f);
    params.state_file          = fname.c_str();
    params.abort_callback      = probe_dispositions;
    params.abort_callback_data = &probe;
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);

    for (int i = 0; i < 2; i++) {
        sigaction(signals[i], nullptr, &after[i]);
        sigaction(signals[i], &prev[i], nullptr);
    }
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_true("the callback is called", probe.n_calls > 0);
    t.assert_true("SIGINT keeps its handler, flags and mask during a call", same_action(before[0], probe.during[0]));
    t.assert_true("SIGTERM keeps its handler, flags and mask during a call", same_action(before[1], probe.during[1]));
    t.assert_true("SIGINT keeps its handler, flags and mask after a call", same_action(before[0], after[0]));
    t.assert_true("SIGTERM keeps its handler, flags and mask after a call", same_action(before[1], after[1]));
#endif
}

static void test_type_flags(testing & t, const fixture & f) {
    t.assert_true("without the flags, neither tensor has its flag's type", type_name_of(f.base, "token_embd.weight") != "q8_0" && type_name_of(f.base, "output.weight") != "q6_K");

    // a copy of the checkpoint, so that nothing is scored
    const std::string fname = sibling_path(f, "flags.bpw_state");
    write_file(fname, read_file(f.fname_state));
    llama_model_quantize_params params = base_params(f);
    params.state_file           = fname.c_str();
    params.token_embedding_type = GGML_TYPE_Q8_0;
    params.output_tensor_type   = GGML_TYPE_Q6_K;
    const quant_run flags = quantize(f.fname_model, f.fname_out, f.im, params);

    // the same two tensors pinned through --tensor-type
    const llama_model_tensor_override same[] = {
        { "^token_embd\\.weight$", GGML_TYPE_Q8_0 }, { "^output\\.weight$", GGML_TYPE_Q6_K }, { nullptr, GGML_TYPE_COUNT },
    };
    llama_model_quantize_params patterns = base_params(f);
    patterns.state_file   = fname.c_str();
    patterns.tt_overrides = same;
    const quant_run by_pattern = quantize(f.fname_model, f.fname_out, f.im, patterns);

    // --tensor-type names both tensors too, at another type
    const llama_model_tensor_override other[] = {
        { "^token_embd\\.weight$", GGML_TYPE_Q5_0 }, { "^output\\.weight$", GGML_TYPE_Q5_0 }, { nullptr, GGML_TYPE_COUNT },
    };
    params.tt_overrides = other;
    const quant_run named = quantize(f.fname_model, f.fname_out, f.im, params);

    // the flags' types excluded
    constexpr ggml_type exclude[] = { GGML_TYPE_Q8_0, GGML_TYPE_Q6_K, GGML_TYPE_COUNT };
    params.tt_overrides   = nullptr;
    params.target_exclude = exclude;
    const quant_run excluded = quantize(f.fname_model, f.fname_out, f.im, params);

    // only --output-tensor-type: the model is not tied, so the token embedding is not pinned
    params.token_embedding_type = GGML_TYPE_COUNT;
    params.target_exclude       = nullptr;
    const quant_run output_only = quantize(f.fname_model, f.fname_out, f.im, params);

    const double bpw = 8.0 * flags.n_bytes / flags.n_elements;
    t.log("realised bpw with the flags " + std::to_string(bpw));
    t.assert_equal("quantize succeeds", 0u, flags.rc);
    t.assert_equal("--token-embedding-type sets the token embedding", std::string("q8_0"), type_name_of(flags, "token_embd.weight"));
    t.assert_equal("--output-tensor-type sets the output", std::string("q6_K"), type_name_of(flags, "output.weight"));
    t.assert_equal("flags pin two tensors", (size_t) 2, count_matches(flags.log, "(pinned)"));
    t.assert_true("bpw does not exceed the target", bpw <= target_bpw);
    t.assert_true("bpw is within 0.05 of the target", bpw > target_bpw - 0.05);
    t.assert_equal("quantize succeeds", 0u, by_pattern.rc);
    t.assert_equal("flags and same --tensor-type pins, mix rows that differ", (size_t) 0, count_row_changes(by_pattern, flags));
    t.assert_equal("quantize succeeds", 0u, named.rc);
    t.assert_equal("--token-embedding-type beats --tensor-type", std::string("q8_0"), type_name_of(named, "token_embd.weight"));
    t.assert_equal("--output-tensor-type beats --tensor-type", std::string("q6_K"), type_name_of(named, "output.weight"));
    t.assert_equal("quantize succeeds", 0u, excluded.rc);
    t.assert_equal("excluded --token-embedding-type is reported", (size_t) 1, count_matches(excluded.log, "--token-embedding-type pins type q8_0 which is ignored by --target-exclude, keeping the pinned type"));
    t.assert_equal("excluded --output-tensor-type is reported", (size_t) 1, count_matches(excluded.log, "--output-tensor-type pins type q6_K which is ignored by --target-exclude, keeping the pinned type"));
    t.assert_equal("excluded --token-embedding-type keeps its type", std::string("q8_0"), type_name_of(excluded, "token_embd.weight"));
    t.assert_equal("excluded --output-tensor-type keeps its type", std::string("q6_K"), type_name_of(excluded, "output.weight"));
    t.assert_equal("quantize succeeds", 0u, output_only.rc);
    t.assert_equal("--output-tensor-type alone sets the output", std::string("q6_K"), type_name_of(output_only, "output.weight"));
    t.assert_equal("--output-tensor-type alone pins one tensor", (size_t) 1, count_matches(output_only.log, "(pinned)"));
}

static void test_needs_scale_pin(testing & t, const fixture & f) {
    const std::string error = "this type needs a weight scale that llama-quantize can't compute";

    const llama_model_tensor_override pin[] = { { "^blk\\.0\\.attn_q\\.weight$", GGML_TYPE_NVFP4 }, { nullptr, GGML_TYPE_COUNT } };
    llama_model_quantize_params params = base_params(f);
    params.state_file   = nullptr;
    params.tt_overrides = pin;
    const quant_run by_pattern = quantize(f.fname_model, f.fname_out, f.im, params);

    params.tt_overrides         = nullptr;
    params.token_embedding_type = GGML_TYPE_F8_E4M3;
    const quant_run by_token_embd = quantize(f.fname_model, f.fname_out, f.im, params);

    params.token_embedding_type = GGML_TYPE_COUNT;
    params.output_tensor_type   = GGML_TYPE_NVFP4;
    const quant_run by_output = quantize(f.fname_model, f.fname_out, f.im, params);

    params.output_tensor_type = GGML_TYPE_COUNT;
    params.tt_overrides       = pin;
    params.target_bpw         = -1.0f;
    params.ftype              = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    const quant_run no_target = quantize(f.fname_model, f.fname_out, f.im, params);

    t.assert_equal("a --tensor-type pin to nvfp4 fails the call", 1u, by_pattern.rc);
    t.assert_equal("the error names the pinned tensor and nvfp4", (size_t) 1, count_matches(by_pattern.log, "can't quantize blk.0.attn_q.weight to nvfp4: " + error));
    t.assert_equal("the call fails before any tensor is scored", (size_t) 0, count_matches(by_pattern.log, "processing tensor"));
    t.assert_equal("--token-embedding-type f8_e4m3 fails the call", 1u, by_token_embd.rc);
    t.assert_equal("the error names the token embedding and f8_e4m3", (size_t) 1, count_matches(by_token_embd.log, "can't quantize token_embd.weight to f8_e4m3: " + error));
    t.assert_equal("--output-tensor-type nvfp4 fails the call", 1u, by_output.rc);
    t.assert_equal("the error names the output and nvfp4", (size_t) 1, count_matches(by_output.log, "can't quantize output.weight to nvfp4: " + error));
    t.assert_equal("without a target, the same pin fails the call", 1u, no_target.rc);
    t.assert_equal("without a target, the preliminary check gives the error", (size_t) 1, count_matches(no_target.log, "cannot quantize blk.0.attn_q.weight to nvfp4: this type needs a weight scale that llama-quantize does not compute"));
}

// pinning one tensor must not shift the counters that pick types for later tensors
static void test_override_counter(testing & t, const fixture & f) {
    llama_model_quantize_params params = base_params(f);
    params.state_file = nullptr;
    params.target_bpw = -1.0f;
    params.ftype      = LLAMA_FTYPE_MOSTLY_Q4_K_M;
    const quant_run plain = quantize(f.fname_model, f.fname_out, f.im, params);

    const llama_model_tensor_override pin[] = { { "^blk\\.0\\.ffn_down\\.weight$", GGML_TYPE_Q8_0 }, { nullptr, GGML_TYPE_COUNT } };
    params.tt_overrides = pin;
    const quant_run pinned = quantize(f.fname_model, f.fname_out, f.im, params);

    t.assert_equal("quantize succeeds", 0u, plain.rc);
    t.assert_equal("quantize succeeds", 0u, pinned.rc);
    t.assert_equal("the pin sets blk.0.ffn_down", std::string("q8_0"), type_name_of(pinned, "blk.0.ffn_down.weight"));
    t.assert_equal("only the pinned tensor changes type", (size_t) 1, count_type_changes(plain, pinned));
}

static void test_probed_file(testing & t, const fixture & f) {
    const auto errors = probe_errors(f);
    t.assert_equal("a run with dKL probes logs a measured score per scored tensor", scored_names(f).size(), errors.size());
    if (errors.empty()) { return; }

    const std::string hot  = "blk.1.attn_q.weight";
    const std::string cold = "blk.2.ffn_up.weight";
    const probe_rows rows = scaled_rows(errors, { { hot, 20 }, { cold, -20 } }, 0);
    const auto list = rows.list();
    const std::string fname = sibling_path(f, "probed.bpw_state");
    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    params.dkl_probes = list.data();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    const uint64_t magic = state_magic(read_file(fname));
    const quant_run rerun = quantize(f.fname_model, f.fname_out, f.im, params);

    // an excluded type, scored and loaded from the probed checkpoint
    const ggml_type exclude[] = { GGML_TYPE_IQ4_XS, GGML_TYPE_COUNT };
    params.target_exclude = exclude;
    params.state_file     = nullptr;
    const quant_run scored_excluded = quantize(f.fname_model, f.fname_out, f.im, params);
    params.state_file = fname.c_str();
    const quant_run loaded_excluded = quantize(f.fname_model, f.fname_out, f.im, params);

    const auto scores = measured_scores(run);
    size_t n_scales = 0;
    for (const auto & [name, p] : scores) {
        n_scales += p.scale == (name == hot ? 1048576.0 : name == cold ? 1.0 / 1048576.0 : 1.0);
    }

    size_t n_unboosted = 0;
    for (const auto & row : mix_rows(run)) { n_unboosted += row.find(" -\t") != std::string::npos; }

    const std::string n_tensors = std::to_string(errors.size()) + " tensors";
    t.log(hot + " at " + type_name_of(run, hot) + ", " + cold + " at " + type_name_of(run, cold) + "; " + std::to_string(count_row_changes(scored_excluded, run)) + " rows change with iq4_xs excluded");
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("the summary counts every tensor as probed", (size_t) 1, count_matches(run.log, "measured scores for " + n_tensors + ", 0 not probed, 0 dKL probes with no matching tensor"));
    t.assert_equal("each scale is the dKL over the error at q2_K", errors.size(), n_scales);
    t.assert_true("the tensor scored 2^20 times higher takes 16 bits", type_bpw(run, hot) == 16.0);
    t.assert_true("the tensor scored 2^20 times lower takes under 2 bits", type_bpw(run, cold) > 0.0 && type_bpw(run, cold) < 2.0);
    t.assert_equal("probed tensors carry no boost", errors.size(), n_unboosted);
    t.assert_true("the probed checkpoint is saved as DKL-V1", magic == 0x444B4C2D5631);
    t.assert_equal("quantize succeeds", 0u, rerun.rc);
    t.assert_equal("a rerun loads the probed checkpoint", (size_t) 1, count_matches(rerun.log, "using " + fname + " (data for " + n_tensors + " loaded)"));
    t.assert_equal("a rerun scores no tensor", (size_t) 0, count_matches(rerun.log, "processing tensor"));
    t.assert_equal("rerun from the probed checkpoint, mix rows that changed", (size_t) 0, count_row_changes(run, rerun));
    t.assert_equal("quantize succeeds", 0u, scored_excluded.rc);
    t.assert_equal("quantize succeeds", 0u, loaded_excluded.rc);
    t.assert_equal("an excluded run loads the probed checkpoint", (size_t) 0, count_matches(loaded_excluded.log, "processing tensor"));
    t.assert_equal("excluded type, rows that differ between the scored and the loaded run", (size_t) 0, count_row_changes(scored_excluded, loaded_excluded));
}

static void test_unprobed_rule(testing & t, const fixture & f) {
    const auto errors = probe_errors(f);
    t.assert_true("a run with dKL probes logs measured scores", !errors.empty());
    if (errors.empty()) { return; }

    const std::vector<std::string> unprobed = { "output.weight", "blk.0.attn_v.weight", "blk.3.ffn_down.weight" };
    probe_rows rows = scaled_rows(errors, {}, -10);
    for (const auto & name : unprobed) {
        const auto it = std::find(rows.names.begin(), rows.names.end(), name);
        if (it == rows.names.end()) { continue; }
        rows.dkl.erase(rows.dkl.begin() + (it - rows.names.begin()));
        rows.names.erase(it);
    }

    const auto list = rows.list();
    llama_model_quantize_params params = base_params(f);
    params.state_file = nullptr;
    params.dkl_probes = list.data();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);

    size_t n_same = 0;
    for (const auto & name : unprobed) {
        n_same += type_name_of(run, name) == type_name_of(f.base, name);
        t.log(name + ": " + type_name_of(run, name) + ", first run " + type_name_of(f.base, name));
    }

    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("the summary counts the unprobed tensors", (size_t) 1, count_matches(run.log, "measured scores for " + std::to_string(rows.names.size()) + " tensors, 3 not probed, 0 dKL probes with no matching tensor"));
    t.assert_equal("each unprobed tensor is logged", (size_t) 3, count_matches(run.log, "unprobed tensor "));
    t.assert_equal("unprobed tensors keep the types of the existing score", (size_t) 3, n_same);
    t.assert_equal("unprobed rows are marked", (size_t) 3, count_matches(run.log, " (estimated)"));
    t.assert_equal("unprobed rows are not marked as pinned", (size_t) 0, count_matches(run.log, "(pinned)"));
    t.assert_equal("the pin line counts the unprobed tensors", (size_t) 1, count_matches(run.log, "pinning 3 tensors (3 unprobed)"));
}

static void test_probe_key(testing & t, const fixture & f) {
    probe_rows rows;
    rows.names = scored_names(f);
    rows.dkl.assign(rows.names.size(), 1.0);
    const auto list_a = rows.list();
    rows.dkl[0] = 2.0;
    const auto list_b = rows.list();
    const std::string n_tensors = std::to_string(rows.names.size()) + " tensors";

    // rows A save a checkpoint and load it
    const std::string fname = sibling_path(f, "key.bpw_state");
    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    params.dkl_probes = list_a.data();
    const quant_run saved  = quantize(f.fname_model, f.fname_out, f.im, params);
    const quant_run loaded = quantize(f.fname_model, f.fname_out, f.im, params);

    // rows B on a copy of rows A's checkpoint
    const std::string fname_b = sibling_path(f, "key-b.bpw_state");
    write_file(fname_b, read_file(fname));
    params.state_file = fname_b.c_str();
    params.dkl_probes = list_b.data();
    const quant_run other = quantize(f.fname_model, f.fname_out, f.im, params);

    // rows A on a copy of the first run's checkpoint, which has no rows
    const std::string fname_v = sibling_path(f, "key-v.bpw_state");
    write_file(fname_v, read_file(f.fname_state));
    params.state_file = fname_v.c_str();
    params.dkl_probes = list_a.data();
    const quant_run unprobed = quantize(f.fname_model, f.fname_out, f.im, params);

    t.assert_equal("quantize succeeds", 0u, saved.rc);
    t.assert_equal("a probed run saves its checkpoint", (size_t) 1, count_matches(saved.log, "saved target progress for " + n_tensors + " to " + fname));
    t.assert_equal("quantize succeeds", 0u, loaded.rc);
    t.assert_equal("the same rows load the probed checkpoint", (size_t) 1, count_matches(loaded.log, "using " + fname + " (data for " + n_tensors + " loaded)"));
    t.assert_equal("the same rows score no tensor", (size_t) 0, count_matches(loaded.log, "processing tensor"));
    t.assert_equal("quantize succeeds", 0u, other.rc);
    t.assert_equal("a checkpoint from other rows is reported", (size_t) 1, count_matches(other.log, "state file does not match this model, imatrix or pruned layers, ignoring"));
    t.assert_equal("a checkpoint from other rows is scored again", rows.names.size(), count_matches(other.log, "processing tensor"));
    t.assert_equal("quantize succeeds", 0u, unprobed.rc);
    t.assert_equal("a checkpoint without rows is reported as holding scores without dKL probes", (size_t) 1, count_matches(unprobed.log, fname_v + " holds scores from a previous run without dKL probes, rescoring"));
    t.assert_equal("a checkpoint without rows is not reported as invalid or as another key", (size_t) 0, count_matches(unprobed.log, "invalid state file") + count_matches(unprobed.log, "state file does not match"));
    t.assert_equal("a checkpoint without rows is scored again", rows.names.size(), count_matches(unprobed.log, "processing tensor"));
}

static void test_no_probes(testing & t, const fixture & f) {
    // an empty list on a copy of the first run's checkpoint
    const llama_model_probe_data empty[] = { { nullptr, GGML_TYPE_COUNT, 0.0 } };
    const std::string fname = sibling_path(f, "no-probes.bpw_state");
    write_file(fname, read_file(f.fname_state));
    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    params.dkl_probes = empty;
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);

    const std::string n_tensors = std::to_string(count_matches(f.base.log, "processing tensor")) + " tensors";
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("an empty list loads the first run's checkpoint", (size_t) 1, count_matches(run.log, "using " + fname + " (data for " + n_tensors + " loaded)"));
    t.assert_equal("an empty list scores no tensor", (size_t) 0, count_matches(run.log, "processing tensor"));
    t.assert_equal("an empty list logs no measured scores", (size_t) 0, count_matches(run.log, "measured score"));
    t.assert_equal("an empty list, mix rows that differ from the first run", (size_t) 0, count_row_changes(f.base, run));
    t.assert_true("an empty list saves a BPW-V2 checkpoint", state_magic(read_file(fname)) == 0x4250572d5632);
}

static void test_below_taper(testing & t, const fixture & f) {
    const auto errors = probe_errors(f);
    t.assert_true("a run with dKL probes logs measured scores", !errors.empty());
    if (errors.empty()) { return; }

    // unit scales at 2.0 bpw, below the taper
    const probe_rows rows = scaled_rows(errors, {}, 0);
    const auto list = rows.list();
    llama_model_quantize_params params = base_params(f);
    params.target_bpw = 2.0f;
    params.state_file = nullptr;
    params.dkl_probes = list.data();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);
    t.assert_equal("quantize succeeds", 0u, run.rc);
    if (run.rc != 0) { return; }

    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_override> pins;
    for (uint32_t il = 0; il < n_layer; il++) { patterns.push_back("^blk\\." + std::to_string(il) + "\\.ffn_down\\.weight$"); }
    for (uint32_t il = 0; il < n_layer; il++) {
        const auto it = run.types.find("blk." + std::to_string(il) + ".ffn_down.weight");
        if (it != run.types.end()) { pins.push_back({ patterns[il].c_str(), it->second }); }
    }
    pins.push_back({ nullptr, GGML_TYPE_COUNT });

    const std::string fname = sibling_path(f, "below-taper.bpw_state");
    write_file(fname, read_file(f.fname_state));
    llama_model_quantize_params plain = base_params(f);
    plain.target_bpw   = 2.0f;
    plain.state_file   = fname.c_str();
    plain.tt_overrides = pins.data();
    const quant_run pinned = quantize(f.fname_model, f.fname_out, f.im, plain);

    // the error column of a mix row
    auto error_of = [](const std::string & row) {
        const size_t pos = row.find("error: ");
        return pos == std::string::npos ? std::string() : row.substr(pos + 7, row.find(' ', pos + 7) - pos - 7);
    };

    size_t n_low = 0;
    size_t n_same = 0;
    for (uint32_t il = 0; il < n_layer; il++) {
        const std::string name = "blk." + std::to_string(il) + ".ffn_down.weight";
        const std::string score = error_of(mix_row_of(run, name));
        const std::string error = error_of(mix_row_of(pinned, name));
        n_low  += type_bpw(run, name) > 0.0 && type_bpw(run, name) < 3.0;
        n_same += !score.empty() && score == error;
        t.log(name + " at " + type_name_of(run, name) + ": score " + score + ", existing error " + error);
    }

    t.assert_equal("quantize succeeds", 0u, pinned.rc);
    t.assert_equal("every ffn_down takes under 3 bits", (size_t) n_layer, n_low);
    t.assert_equal("each probed ffn_down is scored at scale times its error, without the curve", (size_t) n_layer, n_same);
}

static void test_no_measured_score(testing & t, const fixture & f) {
    const std::vector<std::string> scored = scored_names(f);

    // the tensors that are not scored (all 1D), and block 0's scored names in a block the model does not have
    probe_rows stray;
    for (const auto & it : f.base.types) {
        if (it.second == GGML_TYPE_F32) { stray.names.push_back(it.first); }
    }
    for (const auto & name : scored) {
        if (name.rfind("blk.0.", 0) == 0) { stray.names.push_back("blk." + std::to_string(n_layer) + name.substr(5)); }
    }
    stray.dkl.assign(stray.names.size(), 1.0);

    // every scored tensor at its probe type, with a dKL that is 0, negative, NaN or infinite
    const double bad_dkl[] = { 0.0, -1e-3, NAN, INFINITY, -INFINITY };
    probe_rows bad;
    bad.names = scored;
    for (size_t i = 0; i < scored.size(); i++) { bad.dkl.push_back(bad_dkl[i % std::size(bad_dkl)]); }

    // every scored tensor at two types other than its probe type
    probe_rows other;
    for (const ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
        other.names.insert(other.names.end(), scored.begin(), scored.end());
        other.types.insert(other.types.end(), scored.size(), type);
    }
    other.dkl.assign(other.names.size(), 1.0);

    // the three lists in one, with one dKL made positive, so that one tensor has a measured score
    probe_rows mixed;
    for (const probe_rows * rows : { &stray, &bad, &other }) {
        mixed.names.insert(mixed.names.end(), rows->names.begin(), rows->names.end());
        mixed.dkl.insert(mixed.dkl.end(), rows->dkl.begin(), rows->dkl.end());
        for (size_t i = 0; i < rows->names.size(); i++) { mixed.types.push_back(rows->types.empty() ? GGML_TYPE_Q2_K : rows->types[i]); }
    }
    mixed.dkl[stray.names.size()] = 1.0;

    auto quantize_rows = [&](const probe_rows & rows) {
        const auto list = rows.list();
        llama_model_quantize_params params = base_params(f);
        params.state_file = nullptr;
        params.dkl_probes = list.data();
        return quantize(f.fname_model, f.fname_out, f.im, params);
    };

    const quant_run no_tensor  = quantize_rows(stray);
    const quant_run not_finite = quantize_rows(bad);
    const quant_run other_type = quantize_rows(other);
    const quant_run one_scored = quantize_rows(mixed);

    const std::string one_summary = "measured scores for 1 tensors, " + std::to_string(scored.size() - 1) + " not probed, " + std::to_string(stray.names.size()) + " dKL probes with no matching tensor";
    t.log(std::to_string(stray.names.size()) + " rows with no matching tensor, " + std::to_string(bad.names.size()) + " have a dKL that is not finite and positive, " + std::to_string(other.names.size()) + " are at another type");
    t.assert_equal("rows naming no scored tensor fail the call", 1u, no_tensor.rc);
    t.assert_equal("the error counts the rows naming no scored tensor", (size_t) 1, count_matches(no_tensor.log, no_score_error(stray.names.size(), stray.names.size(), 0, 0, 0)));
    t.assert_equal("rows whose dKL is not finite and positive fail the call", 1u, not_finite.rc);
    t.assert_equal("the error counts the rows whose dKL is not finite and positive", (size_t) 1, count_matches(not_finite.log, no_score_error(bad.names.size(), 0, 0, bad.names.size(), 0)));
    t.assert_equal("rows at another type than the probe type fail the call", 1u, other_type.rc);
    t.assert_equal("the error counts the rows at another type than the probe type", (size_t) 1, count_matches(other_type.log, no_score_error(other.names.size(), 0, 0, 0, other.names.size())));
    t.assert_equal("quantize succeeds", 0u, one_scored.rc);
    t.assert_equal("one row with a measured score among the others, the summary counts it", (size_t) 1, count_matches(one_scored.log, one_summary));
}

static void test_excluded_probe_type(testing & t, const fixture & f) {
    probe_rows rows;
    rows.names = scored_names(f);
    for (const auto & name : rows.names) {
        const bool down = name.find("ffn_down") != std::string::npos;
        rows.types.push_back(down ? GGML_TYPE_Q4_0 : GGML_TYPE_Q2_K);
        rows.dkl.push_back(down ? 1048576.0 : 1.0);
    }
    const auto list = rows.list();

    // nothing excluded; saving the measured checkpoint
    const std::string fname = sibling_path(f, "measured.bpw_state");
    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    params.dkl_probes = list.data();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);

    // q4_0 excluded without rows
    const ggml_type exclude[] = { GGML_TYPE_Q4_0, GGML_TYPE_COUNT };
    params.target_exclude = exclude;
    params.state_file     = nullptr;
    params.dkl_probes     = nullptr;
    const quant_run estimated = quantize(f.fname_model, f.fname_out, f.im, params);
    params.dkl_probes = list.data();
    const quant_run excluded = quantize(f.fname_model, f.fname_out, f.im, params);
    params.state_file = fname.c_str();
    const quant_run loaded = quantize(f.fname_model, f.fname_out, f.im, params);

    const auto scores = measured_scores(run);
    size_t n_q4_0   = 0;
    size_t n_hot    = 0;
    size_t n_warned = 0;
    size_t n_marked = 0;
    size_t n_same   = 0;
    for (uint32_t il = 0; il < n_layer; il++) {
        const std::string name = "blk." + std::to_string(il) + ".ffn_down.weight";
        const auto score = scores.find(name);
        n_q4_0   += score != scores.end() && score->second.type == "q4_0";
        n_hot    += type_bpw(run, name) == 16.0;
        n_warned += count_matches(excluded.log, "--target-exclude excludes q4_0, the probe type of " + name + ", the tensor is not probed");
        n_marked += mix_row_of(excluded, name).find(" (estimated)") != std::string::npos;
        n_same   += type_name_of(excluded, name) == type_name_of(estimated, name);
        t.log(name + ": " + type_name_of(run, name) + " with nothing excluded; with q4_0 excluded " + type_name_of(excluded, name) + ", without rows " + type_name_of(estimated, name));
    }

    const std::string n_tensors = std::to_string(rows.names.size()) + " tensors";
    const std::string summary = "measured scores for " + std::to_string(rows.names.size() - n_layer) + " tensors, " + std::to_string(n_layer) + " not probed, 0 dKL probes with no matching tensor";
    t.assert_equal("quantize succeeds", 0u, run.rc);
    t.assert_equal("nothing excluded, the summary counts every tensor as probed", (size_t) 1, count_matches(run.log, "measured scores for " + n_tensors + ", 0 not probed, 0 dKL probes with no matching tensor"));
    t.assert_equal("each ffn_down, whose rows q2_K blocks do not divide, is measured at q4_0", (size_t) n_layer, n_q4_0);
    t.assert_equal("nothing excluded, each ffn_down scored 2^20 times higher takes 16 bits", (size_t) n_layer, n_hot);
    t.assert_equal("quantize succeeds", 0u, estimated.rc);
    t.assert_equal("an excluded probe type does not stop the run", 0u, excluded.rc);
    t.assert_equal("the warning names q4_0 and each tensor it leaves unprobed", (size_t) n_layer, n_warned);
    t.assert_equal("the warning names no other tensor", (size_t) n_layer, count_matches(excluded.log, "--target-exclude excludes "));
    t.assert_equal("the rows of the tensors left unprobed are marked", (size_t) n_layer, n_marked);
    t.assert_equal("no other row is marked unprobed", (size_t) n_layer, count_matches(excluded.log, " (estimated)"));
    t.assert_equal("the tensors left unprobed keep the types of the existing score with the same exclude", (size_t) n_layer, n_same);
    t.assert_equal("the summary counts every other tensor as measured", (size_t) 1, count_matches(excluded.log, summary));
    t.assert_equal("loaded from the measured checkpoint, an excluded probe type does not stop the run", 0u, loaded.rc);
    t.assert_equal("an excluded run loads the measured checkpoint", (size_t) 1, count_matches(loaded.log, "using " + fname + " (data for " + n_tensors + " loaded)"));
    t.assert_equal("loaded from the measured checkpoint, mix rows that differ from the scored excluded run", (size_t) 0, count_row_changes(excluded, loaded));
}

static void test_all_probes_excluded(testing & t, const fixture & f) {
    // q2_K is the probe type of every scored tensor
    probe_rows rows;
    rows.names = scored_names(f);
    rows.dkl.assign(rows.names.size(), 1.0);
    const auto list = rows.list();
    const ggml_type exclude[] = { GGML_TYPE_Q2_K, GGML_TYPE_COUNT };
    llama_model_quantize_params params = base_params(f);
    params.state_file     = nullptr;
    params.target_exclude = exclude;
    params.dkl_probes     = list.data();
    const quant_run run = quantize(f.fname_model, f.fname_out, f.im, params);

    t.assert_equal("excluding the probe type of every tensor fails the call", 1u, run.rc);
    t.assert_equal("the error counts every row at an excluded probe type", (size_t) 1, count_matches(run.log, no_score_error(rows.names.size(), 0, rows.names.size(), 0, 0)));
}

static void test_scoring_other(testing & t, const fixture & f) {
    probe_rows rows;
    rows.names = scored_names(f);
    rows.dkl.assign(rows.names.size(), 1.0);
    const auto list = rows.list();

    // an estimated run on a copy of a measured run's checkpoint
    const std::string fname = sibling_path(f, "scoring.bpw_state");
    llama_model_quantize_params params = base_params(f);
    params.state_file = fname.c_str();
    params.dkl_probes = list.data();
    const quant_run measured = quantize(f.fname_model, f.fname_out, f.im, params);
    const std::string fname_m = sibling_path(f, "scoring-m.bpw_state");
    write_file(fname_m, read_file(fname));
    params.state_file = fname_m.c_str();
    params.dkl_probes = nullptr;
    const quant_run estimated = quantize(f.fname_model, f.fname_out, f.im, params);

    // run on a copy of the first run's checkpoint but with an older version's magic
    const uint64_t old_magic = 0x4250572d5631; // "BPW-V1"
    std::string state = read_file(f.fname_state);
    state.replace(0, sizeof(old_magic), (const char *) &old_magic, sizeof(old_magic));
    const std::string fname_u = sibling_path(f, "scoring-u.bpw_state");
    write_file(fname_u, state);
    params.state_file = fname_u.c_str();
    const quant_run unknown = quantize(f.fname_model, f.fname_out, f.im, params);

    const size_t n_scored = count_matches(f.base.log, "processing tensor");
    t.assert_equal("quantize succeeds", 0u, measured.rc);
    t.assert_equal("quantize succeeds", 0u, estimated.rc);
    t.assert_equal("a checkpoint with rows is reported as holding scores with dKL probes", (size_t) 1, count_matches(estimated.log, fname_m + " holds scores from a previous run with dKL probes, rescoring"));
    t.assert_equal("a checkpoint with rows is not reported as invalid or as another key", (size_t) 0, count_matches(estimated.log, "invalid state file") + count_matches(estimated.log, "state file does not match"));
    t.assert_equal("a checkpoint with rows is scored again", n_scored, count_matches(estimated.log, "processing tensor"));
    t.assert_equal("quantize succeeds", 0u, unknown.rc);
    t.assert_equal("a checkpoint with an unknown magic is reported as invalid", (size_t) 1, count_matches(unknown.log, "invalid state file, ignoring"));
    t.assert_equal("a checkpoint with an unknown magic is scored again", n_scored, count_matches(unknown.log, "processing tensor"));
}

// the model, its imatrix and the first run, in dir
static bool make_fixture(fixture & f, const std::filesystem::path & dir, const uint32_t feed_forward_length) {
    std::filesystem::create_directories(dir);
    f.fname_model = (dir / "model-f32.gguf").string();
    f.fname_out   = (dir / "model-out.gguf").string();
    f.fname_state = (dir / "model.bpw_state").string();
    if (!save_model(f.fname_model, feed_forward_length)) {
        fprintf(stderr, "failed to create the model\n");
        return false;
    }

    f.im = make_imatrix(f.fname_model, 1234);
    if (f.im.names.empty()) {
        fprintf(stderr, "failed to read the model\n");
        return false;
    }

    f.base = quantize(f.fname_model, f.fname_out, f.im, base_params(f));
    if (f.base.rc != 0) {
        fprintf(stderr, "the first quantization failed:\n%s", f.base.log.c_str());
        return false;
    }

    return true;
}

static int run_tests(testing & t, const std::filesystem::path & dir) {
    fixture f;
    if (!make_fixture(f, dir, n_ff)) { return 1; }

    // ffn_down rows of n_ff_odd elements, which probe at q4_0
    fixture odd;
    if (!make_fixture(odd, dir / "odd", n_ff_odd)) { return 1; }

    t.test("target_bpw",           [&](testing & t) { test_target_bpw(t, f); });
    t.test("target_size",          [&](testing & t) { test_target_size(t, f); });
    t.test("state_checkpoint",     [&](testing & t) { test_state_checkpoint(t, f); });
    t.test("excluded_type",        [&](testing & t) { test_excluded_type(t, f); });
    t.test("all_types_excluded",   [&](testing & t) { test_all_types_excluded(t, f); });
    t.test("unknown_type",         [&](testing & t) { test_unknown_type(t, f); });
    t.test("zero_candidates",      [&](testing & t) { test_zero_candidates(t, f); });
    t.test("truncated",            [&](testing & t) { test_truncated(t, f); });
    t.test("missing_dir",          [&](testing & t) { test_missing_dir(t, f); });
    t.test("unreadable_file",      [&](testing & t) { test_unreadable_file(t, f); });
    t.test("directory_path",       [&](testing & t) { test_directory_path(t, f); });
    t.test("save_error",           [&](testing & t) { test_save_error(t, f); });
    t.test("imatrix_swap",         [&](testing & t) { test_imatrix_swap(t, f); });
    t.test("imatrix_parts",        [&](testing & t) { test_imatrix_parts(t, f); });
    t.test("imatrix_order",        [&](testing & t) { test_imatrix_order(t, f); });
    t.test("pruned_layer",         [&](testing & t) { test_pruned_layer(t, f); });
    t.test("stats_order",          [&](testing & t) { test_stats_order(t, f); });
    t.test("stats_missing",        [&](testing & t) { test_stats_missing(t, f); });
    t.test("abort_callback",       [&](testing & t) { test_abort_callback(t, f); });
    t.test("interrupt_first_call", [&](testing & t) { test_interrupt_first_call(t, f); });
    t.test("signal_handlers",      [&](testing & t) { test_signal_handlers(t, f); });
    t.test("type_flags",           [&](testing & t) { test_type_flags(t, f); });
    t.test("needs_scale_pin",      [&](testing & t) { test_needs_scale_pin(t, f); });
    t.test("override_counter",     [&](testing & t) { test_override_counter(t, f); });
    t.test("probed_file",          [&](testing & t) { test_probed_file(t, f); });
    t.test("unprobed_rule",        [&](testing & t) { test_unprobed_rule(t, f); });
    t.test("probe_key",            [&](testing & t) { test_probe_key(t, f); });
    t.test("no_probes",            [&](testing & t) { test_no_probes(t, f); });
    t.test("below_taper",          [&](testing & t) { test_below_taper(t, f); });
    t.test("no_measured_score",    [&](testing & t) { test_no_measured_score(t, f); });
    t.test("excluded_probe_type",  [&](testing & t) { test_excluded_probe_type(t, odd); });
    t.test("all_probes_excluded",  [&](testing & t) { test_all_probes_excluded(t, f); });
    t.test("scoring_other",        [&](testing & t) { test_scoring_other(t, f); });

    return t.summary();
}

int main(int argc, char ** argv) {
    testing t;

    const char * env = getenv("LLAMA_TEST_VERBOSE");
    verbose = env && std::string(env) == "1";
    t.verbose = verbose;
    llama_log_set(log_callback, nullptr);

    if (argc > 1) { t.set_filter(argv[1]); }

    llama_backend_init();
    const std::filesystem::path dir = std::filesystem::temp_directory_path() / ("test-quantize-target-" + std::to_string(std::random_device{}()));
    std::filesystem::create_directories(dir);
    const int ret = run_tests(t, dir);
    std::filesystem::remove_all(dir);
    llama_backend_free();

    return ret;
}
