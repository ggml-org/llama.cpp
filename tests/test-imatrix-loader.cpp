#include "testing.h"

#include "ggml.h"
#include "gguf.h"
#include "imatrix-loader.h"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

struct temp_dir_guard {
    fs::path path;

    temp_dir_guard() {
        std::random_device rd;
        path = fs::temp_directory_path() / ("llama-test-imatrix-" + std::to_string(rd()));
        fs::create_directories(path);
    }

    ~temp_dir_guard() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

static void write_i32(std::ofstream & out, int32_t v) {
    out.write((const char *) &v, sizeof(v));
}

static void write_legacy_file(const fs::path & path, const std::string & name, int32_t ncall, const std::vector<float> & sums, int32_t chunk_count, const std::string & dataset) {
    std::ofstream out(path, std::ios::binary);
    write_i32(out, 1);
    write_i32(out, (int32_t) name.size());
    out.write(name.data(), (std::streamsize) name.size());
    write_i32(out, ncall);
    write_i32(out, (int32_t) sums.size());
    out.write((const char *) sums.data(), (std::streamsize) (sums.size() * sizeof(float)));
    write_i32(out, chunk_count);
    write_i32(out, (int32_t) dataset.size());
    out.write(dataset.data(), (std::streamsize) dataset.size());
}

static void write_gguf_imatrix(const fs::path & path, ggml_type in_sum_type, bool bad_chunk_size_kv, int64_t n_sums, int64_t n_counts) {
    gguf_context * ctx_gguf = gguf_init_empty();
    ggml_init_params params = {
        /* .mem_size   = */ ggml_tensor_overhead() * 4 + (size_t) (n_sums * 8 + n_counts * 4 + 4096),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ false,
    };
    ggml_context * ctx = ggml_init(params);

    const char * datasets[] = { "test.txt" };
    gguf_set_arr_str(ctx_gguf, LLM_KV_IMATRIX_DATASETS, datasets, 1);
    gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_CHUNK_COUNT, 2);
    if (bad_chunk_size_kv) {
        gguf_set_val_str(ctx_gguf, LLM_KV_IMATRIX_CHUNK_SIZE, "invalid");
    } else {
        gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_CHUNK_SIZE, 512);
    }
    gguf_set_val_u32(ctx_gguf, LLM_KV_IMATRIX_N_LAYER_NEXTN, 0);

    ggml_tensor * in_sum2 = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_sums);
    ggml_set_name(in_sum2, "blk.0.attn_q.weight.in_sum2");
    for (int64_t i = 0; i < n_sums; ++i) {
        ((float *) in_sum2->data)[i] = (float) (i + 1);
    }
    gguf_add_tensor(ctx_gguf, in_sum2);

    ggml_tensor * counts = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_counts);
    ggml_set_name(counts, "blk.0.attn_q.weight.counts");
    for (int64_t i = 0; i < n_counts; ++i) {
        ((float *) counts->data)[i] = 4.0f;
    }
    gguf_add_tensor(ctx_gguf, counts);

    ggml_tensor * in_sum = ggml_new_tensor_1d(ctx, in_sum_type, n_sums);
    ggml_set_name(in_sum, "blk.0.attn_q.weight.in_sum");
    std::memset(in_sum->data, 0, ggml_nbytes(in_sum));
    if (in_sum_type == GGML_TYPE_F32) {
        for (int64_t i = 0; i < n_sums; ++i) {
            ((float *) in_sum->data)[i] = (float) (i + 10);
        }
    }
    gguf_add_tensor(ctx_gguf, in_sum);

    gguf_write_to_file(ctx_gguf, path.string().c_str(), false);
    gguf_free(ctx_gguf);
    ggml_free(ctx);
}

static void test_valid_gguf(testing & t, const fs::path & dir) {
    const fs::path path = dir / "valid.gguf";
    write_gguf_imatrix(path, GGML_TYPE_F32, false, 8, 2);

    common_imatrix im;
    t.assert_true("valid gguf loads", common_imatrix_load(path.string(), im));
    t.assert_true("not legacy", !im.is_legacy);
    t.assert_true("has metadata", im.has_metadata);
    t.assert_equal("chunk_count", 2, im.chunk_count);
    t.assert_equal("chunk_size", 512, im.chunk_size);
    t.assert_equal("entries count", (size_t) 1, im.entries.size());

    const auto & e = im.entries.at("blk.0.attn_q.weight");
    t.assert_equal("sums size", (size_t) 8, e.sums.size());
    t.assert_equal("activations size", (size_t) 8, e.activations.size());
    t.assert_equal("counts size", (size_t) 2, e.counts.size());
    t.assert_equal("sums[0]", 1.0f, e.sums[0]);
    t.assert_equal("activations[0]", 10.0f, e.activations[0]);
    t.assert_equal("counts[0]", (int64_t) 4, e.counts[0]);
}

static void test_valid_legacy(testing & t, const fs::path & dir) {
    const fs::path path = dir / "valid.dat";
    write_legacy_file(path, "blk.0.attn_q.weight", 3, { 1.5f, 2.5f, 3.5f, 4.5f }, 7, "calib.txt");

    common_imatrix im;
    t.assert_true("valid legacy loads", common_imatrix_load(path.string(), im));
    t.assert_true("is legacy", im.is_legacy);
    t.assert_equal("chunk_count", 7, im.chunk_count);
    t.assert_equal("datasets count", (size_t) 1, im.datasets.size());
    t.assert_equal("dataset name", std::string("calib.txt"), im.datasets[0]);

    const auto & e = im.entries.at("blk.0.attn_q.weight");
    t.assert_equal("sums size", (size_t) 4, e.sums.size());
    t.assert_equal("counts[0]", (int64_t) 3, e.counts[0]);
    t.assert_equal("sums[2]", 3.5f, e.sums[2]);
}

static void test_reject_non_f32_in_sum(testing & t, const fs::path & dir) {
    const fs::path path = dir / "bad_in_sum_i8.gguf";
    write_gguf_imatrix(path, GGML_TYPE_I8, false, 4096, 1);

    common_imatrix im;
    t.assert_true("reject I8 in_sum", !common_imatrix_load(path.string(), im));
}

static void test_reject_wrong_kv_type(testing & t, const fs::path & dir) {
    const fs::path path = dir / "bad_kv_type.gguf";
    write_gguf_imatrix(path, GGML_TYPE_F32, true, 4, 1);

    common_imatrix im;
    t.assert_true("reject string chunk_size kv", !common_imatrix_load(path.string(), im));
}

static void test_reject_indivisible_counts(testing & t, const fs::path & dir) {
    const fs::path path = dir / "bad_counts_div.gguf";
    write_gguf_imatrix(path, GGML_TYPE_F32, false, 5, 2);

    common_imatrix im;
    t.assert_true("reject nval % ncounts != 0", !common_imatrix_load(path.string(), im));
}

static void test_reject_malformed_legacy_lengths(testing & t, const fs::path & dir) {
    const std::vector<std::pair<std::string, int32_t>> bad_name_lens = {
        { "neg2",   -2 },
        { "neg1",   -1 },
        { "zero",    0 },
        { "intmax", std::numeric_limits<int32_t>::max() },
    };

    for (const auto & [label, bad_len] : bad_name_lens) {
        const fs::path path = dir / ("bad_name_" + label + ".dat");
        {
            std::ofstream out(path, std::ios::binary);
            write_i32(out, 1);
            write_i32(out, bad_len);
        }
        common_imatrix im;
        t.assert_true("reject legacy name len " + label, !common_imatrix_load(path.string(), im));
    }

    // huge nval in a tiny file must fail before resizing
    {
        const fs::path path = dir / "bad_nval_intmax.dat";
        {
            std::ofstream out(path, std::ios::binary);
            write_i32(out, 1);
            write_i32(out, 1);
            out.write("x", 1);
            write_i32(out, 1);
            write_i32(out, std::numeric_limits<int32_t>::max());
        }
        common_imatrix im;
        t.assert_true("reject legacy huge nval", !common_imatrix_load(path.string(), im));
    }

    // oversized trailing dataset length must not overflow or allocate
    {
        const fs::path path = dir / "bad_dataset_intmax.dat";
        {
            std::ofstream out(path, std::ios::binary);
            write_i32(out, 1);
            write_i32(out, 1);
            out.write("x", 1);
            write_i32(out, 1);
            write_i32(out, 1);
            const float val = 1.0f;
            out.write((const char *) &val, sizeof(val));
            write_i32(out, 5);
            write_i32(out, std::numeric_limits<int32_t>::max());
        }
        common_imatrix im;
        t.assert_true("legacy with bad trailing dataset len still loads safely", common_imatrix_load(path.string(), im));
        t.assert_equal("bad trailing dataset ignored", (size_t) 0, im.datasets.size());
    }
}

int main(int argc, char ** argv) {
    testing t(std::cout);
    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    temp_dir_guard tmp;

    t.test("valid_gguf",               [&](testing & t) { test_valid_gguf(t, tmp.path); });
    t.test("valid_legacy",             [&](testing & t) { test_valid_legacy(t, tmp.path); });
    t.test("reject_non_f32_in_sum",    [&](testing & t) { test_reject_non_f32_in_sum(t, tmp.path); });
    t.test("reject_wrong_kv_type",     [&](testing & t) { test_reject_wrong_kv_type(t, tmp.path); });
    t.test("reject_indivisible_counts", [&](testing & t) { test_reject_indivisible_counts(t, tmp.path); });
    t.test("reject_malformed_legacy",  [&](testing & t) { test_reject_malformed_legacy_lengths(t, tmp.path); });

    return t.summary();
}
