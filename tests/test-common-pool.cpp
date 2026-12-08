// tests for the common_pool arena and the pool-backed common_state_data allocator
//
// the phases must run in order: phase 1 exercises the pool before it is initialized
// (malloc fallback), the remaining phases run against the initialized arena.

#include "common.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <thread>
#include <vector>

static int g_failures = 0;

#define CHECK(cond) do { \
    if (!(cond)) { \
        printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        g_failures++; \
    } \
} while (0)

static bool is_aligned_16(const void * p) {
    return ((uintptr_t) p & 15) == 0;
}

static void test_uninitialized() {
    common_pool & pool = common_pool::instance();

    void * p1 = pool.alloc(100);
    void * p2 = pool.alloc(4096);

    CHECK(p1 != nullptr);
    CHECK(p2 != nullptr);
    CHECK(p1 != p2);
    CHECK(is_aligned_16(p1));
    CHECK(is_aligned_16(p2));

    std::memset(p1, 0xAA, 100);
    std::memset(p2, 0xBB, 4096);

    CHECK(((const uint8_t *) p1)[0]    == 0xAA);
    CHECK(((const uint8_t *) p1)[99]   == 0xAA);
    CHECK(((const uint8_t *) p2)[4095] == 0xBB);

    pool.release(p1, 100);
    pool.release(p2, 4096);
}

static void test_arena() {
    common_pool & pool = common_pool::instance();

    const size_t arena_size = 1024 * 1024;

    pool.init(arena_size);
    pool.init(arena_size * 2); // re-init must be a no-op

    // bump allocations are contiguous and ordered
    void * a = pool.alloc(1000);
    void * b = pool.alloc(2000);
    void * c = pool.alloc(3000);

    CHECK(a != nullptr && b != nullptr && c != nullptr);
    CHECK(a < b && b < c);
    CHECK(is_aligned_16(a));
    CHECK(is_aligned_16(b));
    CHECK(is_aligned_16(c));

    // an exactly-sized freed block is reused
    pool.release(b, 2000);

    void * b2 = pool.alloc(2000);
    CHECK(b2 == b);

    // freeing adjacent blocks coalesces them into one reusable region
    pool.release(a, 1000);
    pool.release(b2, 2000);
    pool.release(c, 3000);

    void * big = pool.alloc(6000);
    CHECK(big == a);

    pool.release(big, 6000);
}

static void test_exhaustion() {
    common_pool & pool = common_pool::instance();

    const size_t arena_size = 1024 * 1024;

    // the arena is 1 MiB and mostly free-listed in small fragments - this cannot fit
    // and must fall back to malloc without failing
    void * big = pool.alloc(arena_size);

    CHECK(big != nullptr);
    CHECK(is_aligned_16(big));

    std::memset(big, 0xCC, arena_size);
    CHECK(((const uint8_t *) big)[arena_size - 1] == 0xCC);

    // releasing a fallback block must free it, not corrupt the arena
    pool.release(big, arena_size);

    // small allocations still carve from the arena
    void * small = pool.alloc(100);

    CHECK(small != nullptr);

    std::memset(small, 0xDD, 100);
    CHECK(((const uint8_t *) small)[99] == 0xDD);

    pool.release(small, 100);
}

static void test_state_data() {
    // mimic the checkpoint flow: resize from empty, fill, read, copy, move
    common_state_data data;
    data.resize(12345);

    for (size_t i = 0; i < data.size(); i++) {
        data[i] = (uint8_t) (i & 0xFF);
    }

    CHECK(data.size() == 12345);
    CHECK(data[0] == 0x00);
    CHECK(data[12344] == (uint8_t) (12344 & 0xFF));

    common_state_data copy = data;

    CHECK(copy.size() == data.size());
    CHECK(std::equal(copy.begin(), copy.end(), data.begin()));

    common_state_data moved = std::move(copy);

    CHECK(moved.size() == data.size());
    CHECK(std::equal(moved.begin(), moved.end(), data.begin()));

    // churn: create + evict entries like the prompt cache does, verifying that
    // freed blocks are reused correctly
    std::vector<common_state_data> entries;

    for (int i = 0; i < 64; i++) {
        common_state_data entry;
        entry.resize(4096 + i * 13);

        const uint8_t fill = (uint8_t) i;
        for (size_t j = 0; j < entry.size(); j++) {
            entry[j] = fill;
        }

        entries.push_back(std::move(entry));

        if (entries.size() > 8) {
            entries.erase(entries.begin());
        }

        for (const common_state_data & e : entries) {
            CHECK(e.size() >= 4096);
            CHECK(e[0] == e.back());
            for (size_t j = 0; j < e.size(); j++) {
                if (e[j] != e[0]) {
                    CHECK(false);
                    break;
                }
            }
        }
    }

    entries.clear();
}

static void test_threads() {
    std::atomic<int> errors{0};

    auto worker = [&errors](int id) {
        std::mt19937 rng(1234 + id);
        std::uniform_int_distribution<size_t> size_dist(1, 8192);

        for (int i = 0; i < 500; i++) {
            common_state_data data;

            const size_t n = size_dist(rng);
            data.resize(n);

            const uint8_t fill = (uint8_t) (id + i);
            for (size_t j = 0; j < n; j++) {
                data[j] = fill;
            }

            for (size_t j = 0; j < n; j++) {
                if (data[j] != fill) {
                    errors.fetch_add(1);
                    break;
                }
            }
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < 8; i++) {
        threads.emplace_back(worker, i);
    }
    for (std::thread & t : threads) {
        t.join();
    }

    CHECK(errors.load() == 0);
}

int main() {
    test_uninitialized();
    test_arena();
    test_exhaustion();
    test_state_data();
    test_threads();

    if (g_failures == 0) {
        printf("test-common-pool: OK\n");
    } else {
        printf("test-common-pool: %d failure(s)\n", g_failures);
    }

    return g_failures == 0 ? 0 : 1;
}