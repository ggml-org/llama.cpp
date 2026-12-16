#include "common.h"

#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond)                                                       \
    do {                                                                  \
        if (!(cond)) {                                                    \
            fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); \
            n_fail++;                                                     \
        }                                                                 \
    } while (0)

static const size_t MiB = 1024ull * 1024ull;

static void test_state_vector() {
    const size_t sizes[] = { 0, 100, 512 * 1024, 3 * MiB, 5 * MiB + 17 };

    for (size_t n : sizes) {
        common_state_data data;
        data.resize(n);
        for (size_t i = 0; i < n; ++i) {
            data[i] = (uint8_t) (i * 31 + 7);
        }

        common_state_data copy = data;
        CHECK(copy.size() == n);
        CHECK(n == 0 || memcmp(copy.data(), data.data(), n) == 0);

        common_state_data moved = std::move(data);
        CHECK(moved.size() == n);
        CHECK(n == 0 || memcmp(moved.data(), copy.data(), n) == 0);
    }
}

static void test_pool_off() {
    CHECK(common_state_pool_alloc(4 * MiB) == nullptr);
    CHECK(common_state_pool_alloc(100) == nullptr);
    CHECK(common_state_pool_free(nullptr) == false);

    int local = 0;
    CHECK(common_state_pool_free(&local) == false);

    test_state_vector();
}

static bool has_pinned_host_backend() {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return false;
    }

    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU &&
            ggml_backend_dev_host_buffer_type(dev) != nullptr) {
            return true;
        }
    }

    return false;
}

static void test_pool_on() {
    const bool have_backend = has_pinned_host_backend();

    void * first = common_state_pool_alloc(2 * MiB);

    if (!have_backend) {
        printf("no GPU backend with pinned host buffers, only the fallback is tested\n");
        CHECK(first == nullptr);
        CHECK(common_state_pool_alloc(2 * MiB) == nullptr);
        CHECK(common_state_pool_free(nullptr) == false);
        test_state_vector();
        return;
    }

    CHECK(first != nullptr);
    if (first == nullptr) {
        test_state_vector();
        return;
    }

    CHECK(common_state_pool_alloc(512 * 1024) == nullptr);

    CHECK(common_state_pool_alloc(16 * MiB) == nullptr);

    int local = 0;
    CHECK(common_state_pool_free(&local) == false);
    CHECK(common_state_pool_free(nullptr) == false);

    memset(first, 0xAB, 2 * MiB);
    CHECK(((const uint8_t *) first)[0] == 0xAB);
    CHECK(((const uint8_t *) first)[2 * MiB - 1] == 0xAB);

    CHECK(common_state_pool_free(first) == true);
    void * second = common_state_pool_alloc(2 * MiB);
    CHECK(second == first);

    void * a = common_state_pool_alloc(4 * MiB);
    CHECK(a != nullptr);
    CHECK(common_state_pool_alloc(4 * MiB) == nullptr);

    CHECK(common_state_pool_free(second) == true);
    void * b = common_state_pool_alloc(4 * MiB);
    CHECK(b != nullptr);
    CHECK(b != a);

    memset(a, 0x11, 4 * MiB);
    memset(b, 0x22, 4 * MiB);
    CHECK(((const uint8_t *) a)[4 * MiB - 1] == 0x11);
    CHECK(((const uint8_t *) b)[0] == 0x22);

    CHECK(common_state_pool_free(a) == true);
    CHECK(common_state_pool_free(b) == true);

    test_state_vector();
}

int main(int argc, char ** argv) {
    const std::string mode = argc > 1 ? argv[1] : "off";

    ggml_backend_load_all();

    if (mode == "off") {
        test_pool_off();
    } else if (mode == "zero") {
        common_state_pool_init(0);
        test_pool_off();
    } else if (mode == "on") {
        common_state_pool_init(8);
        test_pool_on();
    } else {
        fprintf(stderr, "usage: %s [off|zero|on]\n", argv[0]);
        return 2;
    }

    if (n_fail > 0) {
        fprintf(stderr, "%d check(s) failed (mode %s)\n", n_fail, mode.c_str());
        return 1;
    }

    printf("OK (mode %s)\n", mode.c_str());
    return 0;
}
