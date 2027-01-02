// a weight at address X and a compute tensor of the same type and shape at X ^ 2^32 must stay separate tensors

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <vector>

static const size_t  BUF_SIZE = 1024ull * 1024 * 1024; // reserved address space, almost all pages stay untouched
static const int     N_BUFS   = 16;
static const int64_t N_ELEMS  = 1024;

int main(void) {
    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HTP0");
    if (!dev) {
        fprintf(stderr, "error: HTP0 device not found\n");
        return 1;
    }

    ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);

    const size_t    size = N_ELEMS * sizeof(float);
    const uintptr_t bit  = (uintptr_t) (1ull << 32);

    // allocate until two buffers hold addresses that differ only in bit 32
    std::vector<ggml_backend_buffer_ptr> bufs;
    ggml_backend_buffer_t buf_w = nullptr;
    ggml_backend_buffer_t buf_c = nullptr;
    uintptr_t addr_w = 0;

    while (!buf_w && (int) bufs.size() < N_BUFS) {
        ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, BUF_SIZE);
        if (!buf) {
            break;
        }
        bufs.emplace_back(buf);

        const uintptr_t base = (uintptr_t) ggml_backend_buffer_get_base(buf);
        for (auto & other : bufs) {
            const uintptr_t base_o = (uintptr_t) ggml_backend_buffer_get_base(other.get());
            const uintptr_t lo     = std::min(base, base_o);
            const uintptr_t hi     = std::max(base, base_o);

            // first address at or after both starts, 4 GiB apart, with bit 32 clear in the lower one
            uintptr_t a = std::max(lo, hi - bit);
            if (a & bit) {
                a = (a | (bit - 1)) + 1;
            }
            if (hi - lo < BUF_SIZE || a + 2 * size > lo + BUF_SIZE || a + bit + 2 * size > hi + BUF_SIZE) {
                continue;
            }

            buf_w  = base == hi ? buf : other.get();
            buf_c  = base == hi ? other.get() : buf;
            addr_w = a + bit;
            break;
        }
    }

    if (!buf_w) {
        fprintf(stderr, "error: no buffers 4 GiB apart after %d allocations\n", (int) bufs.size());
        return 1;
    }

    ggml_backend_buffer_set_usage(buf_w, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, /*.no_alloc =*/ true };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor * w   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, N_ELEMS);
    ggml_tensor * x   = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, N_ELEMS);
    ggml_tensor * out = ggml_add(ctx.get(), x, w);

    ggml_backend_tensor_alloc(buf_w, w,   (void *) addr_w);
    ggml_backend_tensor_alloc(buf_c, out, (void *) (addr_w ^ bit));
    ggml_backend_tensor_alloc(buf_c, x,   (void *) ((addr_w ^ bit) + size));

    const std::vector<float> ones(N_ELEMS, 1.0f);
    const std::vector<float> init(N_ELEMS, -1.0f);
    ggml_backend_tensor_set(w,   ones.data(), 0, size);
    ggml_backend_tensor_set(x,   ones.data(), 0, size);
    ggml_backend_tensor_set(out, init.data(), 0, size);

    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    if (ggml_backend_graph_compute(backend.get(), gf) != GGML_STATUS_SUCCESS) {
        fprintf(stderr, "error: graph compute failed\n");
        return 1;
    }

    std::vector<float> res_w(N_ELEMS);
    std::vector<float> res_out(N_ELEMS);
    ggml_backend_tensor_get(w,   res_w.data(),   0, size);
    ggml_backend_tensor_get(out, res_out.data(), 0, size);

    // the stub fills the output with zeros, so only check which tensor was written
    const bool ok_w   = res_w == ones;
    const bool ok_out = std::find(res_out.begin(), res_out.end(), -1.0f) == res_out.end();

    printf("weight %p, output %p: weight %s, output %s\n", w->data, out->data, ok_w ? "unchanged" : "OVERWRITTEN", ok_out ? "written" : "NOT WRITTEN");

    return ok_w && ok_out ? 0 : 1;
}
