// Unit & parity test for llama_kv_ssd_store and 3-tier llama_kv_ssd_tier.
#include "llama-kv-ssd-store.h"
#include "llama-kv-ssd-tier.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

// Internal logging hook referenced by llama-kv-ssd-tier.cpp when compiled directly into the unit test.
void llama_log_internal(enum ggml_log_level level, const char * format, ...) {
    (void) level;
    (void) format;
}

#ifdef _WIN32
#    include <malloc.h>
#endif

#define TEST_CHECK(cond)                                                               \
    do {                                                                               \
        if (!(cond)) {                                                                 \
            fprintf(stderr, "TEST_CHECK failed at %s:%d: %s\n", __FILE__, __LINE__, #cond); \
            std::abort();                                                              \
        }                                                                              \
    } while (0)

static void * alloc_4k(size_t bytes) {
#ifdef _WIN32
    return _aligned_malloc(bytes, 4096);
#else
    void * p = nullptr;
    if (posix_memalign(&p, 4096, bytes) != 0) {
        return nullptr;
    }
    return p;
#endif
}

static void free_4k(void * p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static void test_ssd_store() {
    constexpr uint64_t kBlockBytes = 8192;
    constexpr uint64_t kNumBlocks  = 256;

    llama_kv_ssd_store store;
    std::string err;
    const bool opened = store.open("", kBlockBytes, kNumBlocks, &err);
    if (!opened) {
        fprintf(stderr, "test_ssd_store: open failed: %s\n", err.c_str());
        std::abort();
    }

    auto * wbuf = static_cast<uint8_t *>(alloc_4k(kNumBlocks * kBlockBytes));
    auto * rbuf = static_cast<uint8_t *>(alloc_4k(kNumBlocks * kBlockBytes));
    TEST_CHECK(wbuf && rbuf);

    std::mt19937_64 rng(42);
    for (size_t i = 0; i < kNumBlocks * kBlockBytes; i += 8) {
        uint64_t v = rng();
        std::memcpy(wbuf + i, &v, 8);
    }

    const bool reg_ok = store.register_read_buffer(rbuf, kNumBlocks * kBlockBytes);
    TEST_CHECK(reg_ok);

    // Write in two contiguous runs.
    TEST_CHECK(store.write_blocks(0, wbuf, 128));
    TEST_CHECK(store.write_blocks(128, wbuf + 128 * kBlockBytes, 128));

    // Read back with mixed single-block and coalesced multi-block requests.
    std::memset(rbuf, 0, kNumBlocks * kBlockBytes);
    std::vector<llama_kv_ssd_store::read_req> reqs;
    for (uint64_t b = 0; b < 64; ++b) {
        reqs.push_back({ b, rbuf + b * kBlockBytes, 1 });
    }
    for (uint64_t b = 64; b < kNumBlocks; b += 4) {
        reqs.push_back({ b, rbuf + b * kBlockBytes, 4 });
    }
    TEST_CHECK(store.submit_read_batch(reqs.data(), reqs.size()));
    TEST_CHECK(store.wait_read_batch());

    TEST_CHECK(std::memcmp(wbuf, rbuf, kNumBlocks * kBlockBytes) == 0);

    printf("test_ssd_store: PASS (IoRing=%s, pre-reg=%s, %llu blocks verified)\n",
           store.using_ioring() ? "YES" : "NO",
           store.ioring_registered() ? "YES" : "NO",
           (unsigned long long) kNumBlocks);

    store.register_read_buffer(nullptr, 0);
    store.close();
    free_4k(wbuf);
    free_4k(rbuf);
}

static void test_ssd_tier(ggml_type type_k, ggml_type type_v) {
    constexpr uint32_t kLayers      = 2;
    constexpr uint32_t kKvSize      = 24576; // 24K cells * 2 layers = 48K cells -> 12K blocks (> min_slots=4096, forces SSD eviction!)
    constexpr uint32_t kKpool       = 4;
    constexpr uint32_t kEmbdGqa     = 512;

    llama_kv_ssd_tier tier;
    llama_kv_ssd_tier::params p{};
    p.ram_mib       = 16; // tight L2 RAM to force heavy SSD eviction & reload
    p.n_layers      = kLayers;
    p.kv_size       = kKvSize;
    p.n_stream      = 1;
    p.cells_per_blk = kKpool;
    p.type_k        = type_k;
    p.type_v        = type_v;
    p.n_embd_k_gqa  = kEmbdGqa;
    p.n_embd_v_gqa  = kEmbdGqa;

    std::string err;
    if (!tier.init(p, &err)) {
        fprintf(stderr, "test_ssd_tier: init failed: %s\n", err.c_str());
        std::abort();
    }

    const size_t k_rb = tier.k_row_bytes();
    const size_t v_rb = tier.v_row_bytes();

    // Reference K/V storage in plain host memory.
    std::vector<std::vector<uint8_t>> ref_k(kLayers, std::vector<uint8_t>((size_t) kKvSize * k_rb));
    std::vector<std::vector<uint8_t>> ref_v(kLayers, std::vector<uint8_t>((size_t) kKvSize * v_rb));

    std::mt19937 rng(12345 + (int) type_k * 31 + (int) type_v);
    for (uint32_t l = 0; l < kLayers; ++l) {
        for (size_t i = 0; i < ref_k[l].size(); ++i) {
            ref_k[l][i] = (uint8_t) (rng() & 0xFF);
        }
        for (size_t i = 0; i < ref_v[l].size(); ++i) {
            ref_v[l][i] = (uint8_t) (rng() & 0xFF);
        }
    }

    // Store all 24K cells in chunks of 128 across both layers (forcing eviction to SSD).
    std::vector<int64_t> idxs(128);
    for (uint32_t c0 = 0; c0 < kKvSize; c0 += 128) {
        for (uint32_t i = 0; i < 128; ++i) {
            idxs[i] = (int64_t) (c0 + i);
        }
        for (uint32_t l = 0; l < kLayers; ++l) {
            TEST_CHECK(tier.store_rows(l, ref_k[l].data() + (size_t) c0 * k_rb,
                                       ref_v[l].data() + (size_t) c0 * v_rb, idxs.data(), 128));
        }
    }

    // Build synthetic pool_idxs [kKpool, n_pool] and select pools from both start (evicted to SSD!) and end.
    const int64_t n_pool     = kKvSize / kKpool;
    const int64_t n_top_pool = 64;
    const int64_t n_q        = 4;
    const int64_t n_stage    = 1024;

    std::vector<int32_t> pool_idxs((size_t) (n_pool * kKpool));
    for (int64_t pid = 0; pid < n_pool; ++pid) {
        for (int64_t m = 0; m < kKpool; ++m) {
            pool_idxs[(size_t) (pid * kKpool + m)] = (int32_t) (pid * kKpool + m);
        }
    }

    std::vector<float>   score((size_t) (n_q * n_pool), 1.0f);
    std::vector<int32_t> top_k((size_t) (n_q * n_top_pool));
    std::vector<int32_t> tail_idxs((size_t) (n_q * (kKpool - 1)), (int32_t) kKvSize); // sentinel

    for (int64_t q = 0; q < n_q; ++q) {
        for (int64_t p = 0; p < n_top_pool; ++p) {
            // Mix early pools (guaranteed evicted to SSD) and late pools (in RAM).
            const int32_t pid = (p < 32) ? (int32_t) (p * 3 + q) : (int32_t) (n_pool - 1 - (p - 32) * 2 - q);
            top_k[(size_t) (q * n_top_pool + p)] = pid;
        }
        tail_idxs[(size_t) (q * (kKpool - 1) + 0)] = (int32_t) (q); // live tail cell at very start
    }

    std::vector<uint8_t> k_stage((size_t) n_stage * k_rb);
    std::vector<uint8_t> v_stage((size_t) n_stage * v_rb);
    std::vector<float>   m_stage((size_t) (n_q * n_stage));

    for (uint32_t l = 0; l < kLayers; ++l) {
        TEST_CHECK(tier.prepare_and_gather_k(
                l, top_k.data(), n_top_pool, score.data(), n_pool,
                pool_idxs.data(), kKpool, tail_idxs.data(),
                kKvSize, 0, n_q, n_stage, k_stage.data()));

        // Exercise 4-shard parallel gather_v_stage and fill_mask_stage.
        for (int ith = 0; ith < 4; ++ith) {
            TEST_CHECK(tier.gather_v_stage(l, n_stage, v_stage.data(), ith, 4));
            TEST_CHECK(tier.fill_mask_stage(l, n_stage, n_q, GGML_TYPE_F32, m_stage.data(), ith, 4));
        }

        // Verify every active cell in the mask matches the reference K/V byte-for-byte.
        // Reconstruct sorted unique cells expected across all queries.
        std::vector<uint32_t> expected_cells;
        for (int64_t q = 0; q < n_q; ++q) {
            for (int64_t p = 0; p < n_top_pool; ++p) {
                const int32_t pid = top_k[(size_t) (q * n_top_pool + p)];
                for (int64_t m = 0; m < kKpool; ++m) {
                    expected_cells.push_back((uint32_t) pool_idxs[(size_t) (pid * kKpool + m)]);
                }
            }
            expected_cells.push_back((uint32_t) q);
        }
        std::sort(expected_cells.begin(), expected_cells.end());
        expected_cells.erase(std::unique(expected_cells.begin(), expected_cells.end()), expected_cells.end());

        for (size_t i = 0; i < expected_cells.size(); ++i) {
            const uint32_t cell = expected_cells[i];
            TEST_CHECK(std::memcmp(k_stage.data() + i * k_rb, ref_k[l].data() + (size_t) cell * k_rb, k_rb) == 0);
            TEST_CHECK(std::memcmp(v_stage.data() + i * v_rb, ref_v[l].data() + (size_t) cell * v_rb, v_rb) == 0);
        }
        // Trailing padded mask entries must be -inf.
        for (int64_t q = 0; q < n_q; ++q) {
            for (int64_t i = (int64_t) expected_cells.size(); i < n_stage; ++i) {
                TEST_CHECK(std::isinf(m_stage[(size_t) (q * n_stage + i)]) && m_stage[(size_t) (q * n_stage + i)] < 0.0f);
            }
        }
    }

    const auto st = tier.get_stats();
    TEST_CHECK(st.ssd_writes > 0);
    TEST_CHECK(st.ssd_reads > 0);
    TEST_CHECK(st.stage_truncs == 0);

    // Verify state persistence round-trip (read_cell_range -> clear -> write_cell_range -> read_cell_range)
    // spanning evicted SSD blocks and unaligned non-multiple-of-4 boundaries.
    constexpr uint32_t kSaveFrom = 3;
    constexpr uint32_t kSaveTo   = 6005; // spans >1500 blocks, unaligned start & end
    constexpr uint32_t kSaveN    = kSaveTo - kSaveFrom;
    std::vector<uint8_t> saved_k((size_t) kSaveN * k_rb);
    std::vector<uint8_t> saved_v((size_t) kSaveN * v_rb);
    std::vector<uint8_t> check_k((size_t) kSaveN * k_rb);
    std::vector<uint8_t> check_v((size_t) kSaveN * v_rb);

    TEST_CHECK(tier.read_cell_range(0, false, kSaveFrom, kSaveTo, saved_k.data()));
    TEST_CHECK(tier.read_cell_range(0, true,  kSaveFrom, kSaveTo, saved_v.data()));
    TEST_CHECK(std::memcmp(saved_k.data(), ref_k[0].data() + (size_t) kSaveFrom * k_rb, saved_k.size()) == 0);
    TEST_CHECK(std::memcmp(saved_v.data(), ref_v[0].data() + (size_t) kSaveFrom * v_rb, saved_v.size()) == 0);

    tier.clear();
    TEST_CHECK(tier.write_cell_range(0, false, kSaveFrom, kSaveTo, saved_k.data()));
    TEST_CHECK(tier.write_cell_range(0, true,  kSaveFrom, kSaveTo, saved_v.data()));
    TEST_CHECK(tier.read_cell_range(0, false, kSaveFrom, kSaveTo, check_k.data()));
    TEST_CHECK(tier.read_cell_range(0, true,  kSaveFrom, kSaveTo, check_v.data()));
    TEST_CHECK(std::memcmp(saved_k.data(), check_k.data(), saved_k.size()) == 0);
    TEST_CHECK(std::memcmp(saved_v.data(), check_v.data(), saved_v.size()) == 0);

    printf("test_ssd_tier(%s/%s): PASS (block=%zu B, writes=%llu, reads=%llu, misses=%llu, truncs=%llu, state_rt=OK)\n",
           ggml_type_name(type_k), ggml_type_name(type_v), tier.block_bytes(),
           (unsigned long long) st.ssd_writes, (unsigned long long) st.ssd_reads,
           (unsigned long long) st.ssd_misses, (unsigned long long) st.stage_truncs);
}

int main() {
    test_ssd_store();
    test_ssd_tier(GGML_TYPE_Q8_0, GGML_TYPE_Q8_0);
    test_ssd_tier(GGML_TYPE_Q4_0, GGML_TYPE_Q4_0);
    test_ssd_tier(GGML_TYPE_Q8_0, GGML_TYPE_Q4_0);
    printf("ALL test-kv-ssd CHECKS PASSED\n");
    return 0;
}
