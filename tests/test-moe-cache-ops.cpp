// MoE cache internal ops and compute buffer borrowing, against a reference on the host
// ggml_internal_cache_assign, ggml_internal_cache_fill, ggml_internal_cache_book, ggml_internal_host_call, ggml_internal_host_add and ggml_internal_host_map

#include "common.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "gguf.h"
#include "llama-cpp.h"
#include "../src/llama-ext.h"

#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#ifdef __APPLE__
#include <unistd.h>
#endif

enum test_result {
    TEST_OK,
    TEST_FAIL,
    TEST_NOT_SUPPORTED,
};

// the state of a cache as the ops keep it, each vector has the layout of its tensor
struct cache_ref {
    int n_expert;
    int n_layer;
    int n_slots;
    int n_class;
    int n_decay;

    std::vector<int32_t> map;      // [n_expert, n_layer] slot of each expert, -1 if not cached
    std::vector<int32_t> lru;      // [4*n_slots + 2*n_class + 4 + 2*n_log] see below
    std::vector<float>   crf;      // [n_expert, n_layer] decayed number of uses of each expert
    std::vector<int64_t> last_use; // [n_expert, n_layer] clock of the layer at the last use of each expert, -1 if not used
    std::vector<int64_t> clock;    // [n_layer + 2] tokens seen by each layer, then the hits and the misses of all layers
    std::vector<float>   decay;    // [n_decay + n_class] decay of the CRF after d tokens, then the least CRF of each class
    std::vector<int32_t> carry;    // [n_layer] fraction of a miss that each layer carries to its next assign with a share, in 1/65536

    int32_t * key_of()   { return lru.data(); }             // key (layer*n_expert + expert) of the expert in each slot, -1 if empty
    int32_t * prev()     { return lru.data() + 1*n_slots; } // one LRU list per class, the head is the least recently used end
    int32_t * next()     { return lru.data() + 2*n_slots; }
    int32_t * list_of()  { return lru.data() + 3*n_slots; } // class list of each slot
    int32_t * head()     { return lru.data() + 4*n_slots; }
    int32_t * tail()     { return head() + n_class; }
    int32_t * n_filled() { return tail() + n_class; }       // slots that hold an expert
    int32_t * log()      { return n_filled() + 1; }         // of the last assign: hits, misses, tokens, then (expert, slot) of each hit and of each miss

    // an empty cache: all the slots are in the list of class 0
    cache_ref(int n_expert, int n_layer, int n_slots, int n_class, int n_decay, int n_log)
        : n_expert(n_expert), n_layer(n_layer), n_slots(n_slots), n_class(n_class), n_decay(n_decay),
          map(n_expert*n_layer, -1), lru(4*n_slots + 2*n_class + 4 + 2*n_log, -1), crf(n_expert*n_layer, 0.0f),
          last_use(n_expert*n_layer, -1), clock(n_layer + 2, 0), decay(n_decay + n_class), carry(n_layer, 0) {
        for (int s = 0; s < n_slots; s++) {
            prev()[s]    = s - 1;
            next()[s]    = s + 1 < n_slots ? s + 1 : -1;
            list_of()[s] = 0;
        }
        head()[0] = 0;
        tail()[0] = n_slots - 1;
        std::fill(n_filled(), lru.data() + lru.size(), 0);

        // half-life of 4 tokens, class = floor(log2(CRF))
        for (int d = 0; d < n_decay; d++) {
            decay[d] = std::exp2(-d/4.0f);
        }
        for (int c = 0; c < n_class; c++) {
            decay[n_decay + c] = c == 0 ? 0.0f : std::ldexp(1.0f, c);
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of()[s];
        if (from == c && s == tail()[from]) {
            return;
        }
        if (prev()[s] >= 0) {
            next()[prev()[s]] = next()[s];
        } else {
            head()[from] = next()[s];
        }
        if (next()[s] >= 0) {
            prev()[next()[s]] = prev()[s];
        } else {
            tail()[from] = prev()[s];
        }
        prev()[s] = tail()[c];
        next()[s] = -1;
        if (tail()[c] >= 0) {
            next()[tail()[c]] = s;
        } else {
            head()[c] = s;
        }
        tail()[c]    = s;
        list_of()[s] = c;
    }

    // update the CRF of a key at its use
    void use(int il, int32_t key) {
        const int64_t d = clock[il] - last_use[key];
        crf[key]      = fmaf(crf[key], d < n_decay ? decay[d] : 0.0f, 1.0f);
        last_use[key] = clock[il];
    }

    int class_of(int32_t key) const {
        int c = 0;
        for (int i = 1; i < n_class; i++) {
            c += crf[key] >= decay[n_decay + i];
        }
        return c;
    }

    // ggml_internal_cache_assign: the result for the selected experts ids [n_used, n_tokens] of layer il
    // share: with a share of share_q/65536 of the misses left to the host and n_zero slots for them
    std::vector<int32_t> assign(int il, const std::vector<int32_t> & ids, int n_tokens, bool share = false, uint32_t share_q = 0, int n_zero = 0) {
        const int n_ids = (int) ids.size();
        int32_t * map_l = map.data() + il*n_expert;

        GGML_ASSERT(log()[0] == 0 && log()[1] == 0); // the book op of the last assign ran

        std::vector<int32_t> res((share ? 5 : 4)*n_ids, -1);
        std::vector<int32_t> first(n_expert, -1); // index in ids of the first use of each expert
        std::vector<int32_t> misses;

        int32_t n_hit = 0;
        for (int i = 0; i < n_ids; i++) {
            const int32_t e = ids[i];
            if (first[e] >= 0) {
                continue;
            }
            first[e] = i;
            if (map_l[e] >= 0) {
                log()[3 + 2*n_hit + 0] = e;
                log()[3 + 2*n_hit + 1] = map_l[e];
                n_hit++;
            } else {
                use(il, il*n_expert + e);
                misses.push_back(e);
            }
        }

        // once all the slots are in use, the share of the misses with the lowest CRF is left to the host, the rest of a miss is carried over
        std::vector<int32_t> zero(n_expert, -1); // the slot after the cached ones of each expert of the host
        if (share) {
            const uint64_t acc = (uint64_t) misses.size()*(*n_filled() == n_slots ? share_q : 0) + (uint32_t) carry[il];
            carry[il] = (int32_t) (acc & 0xffff);
            size_t n_keep = std::min<uint64_t>(acc >> 16, misses.size());
            if (n_keep > 0) {
                std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                    const float crf_a = crf[il*n_expert + a];
                    const float crf_b = crf[il*n_expert + b];
                    return crf_a != crf_b ? crf_a < crf_b : a < b;
                });
                // each gets a slot that no other expert of its tokens has, a miss that gets none is copied
                const int n_used = n_ids/n_tokens;
                std::vector<uint64_t> token_zero(n_tokens, 0);
                for (size_t i = 0; i < n_keep; ) {
                    const int32_t e = misses[i];
                    uint64_t used = 0;
                    for (int k = 0; k < n_ids; k++) {
                        if (ids[k] == e) {
                            used |= token_zero[k/n_used];
                        }
                    }
                    int z = 0;
                    while (z < 64 && (used >> z & 1)) {
                        z++;
                    }
                    if (z >= n_zero) {
                        std::swap(misses[i], misses[--n_keep]);
                        continue;
                    }
                    for (int k = 0; k < n_ids; k++) {
                        if (ids[k] == e) {
                            token_zero[k/n_used] |= 1ull << z;
                        }
                    }
                    zero[e] = n_slots + z;
                    i++;
                }
                misses.erase(misses.begin(), misses.begin() + n_keep);
            }
        }

        // in expert order, so that consecutive experts often get consecutive slots
        std::sort(misses.begin(), misses.end());
        int32_t n_miss = 0;
        for (int32_t e : misses) {
            // an empty slot, else the least recently used slot of each class with the max age/2^class
            int32_t v       = -1;
            int64_t v_score = -1;
            for (int c = 0; c < n_class; c++) {
                // the selected experts of this layer keep their slots
                int32_t s = head()[c];
                while (s >= 0 && key_of()[s] >= 0 && key_of()[s] / n_expert == il && first[key_of()[s] % n_expert] >= 0) {
                    s = next()[s];
                }
                if (s < 0) {
                    continue;
                }
                const int32_t key = key_of()[s];
                if (key < 0) {
                    v = s;
                    break;
                }
                // age/2^class, times 2^(n_class - 1)
                const int64_t score = (clock[key / n_expert] - last_use[key]) << (n_class - 1 - c);
                if (score > v_score) {
                    v       = s;
                    v_score = score;
                }
            }
            GGML_ASSERT(v >= 0);

            if (key_of()[v] >= 0) {
                map[key_of()[v]] = -1;
            } else {
                (*n_filled())++;
            }
            const int32_t key = il*n_expert + e;
            key_of()[v] = key;
            map_l[e]    = v;
            move(v, class_of(key));
            log()[3 + 2*(n_hit + n_miss) + 0] = e;
            log()[3 + 2*(n_hit + n_miss) + 1] = v;
            n_miss++;
            res[n_ids + first[e]] = e;
        }

        for (int i = 0; i < n_ids; i++) {
            const bool    host   = zero[ids[i]] >= 0;
            const int32_t s      = host ? zero[ids[i]] : map_l[ids[i]];
            const bool    copied = res[n_ids + first[ids[i]]] >= 0;
            res[i]           = s;
            res[2*n_ids + i] = copied || host ? -1 : s;
            res[3*n_ids + i] = copied ? s : -1;
            if (share) {
                res[4*n_ids + i] = host ? ids[i] : -1;
            }
        }

        log()[0] = n_hit;
        log()[1] = n_miss;
        log()[2] = n_tokens;

        return res;
    }

    // ggml_internal_cache_book: the CRF and the promotion of the hits, then the misses again, the clock, the counters
    void book(int il) {
        const int32_t n_hit  = log()[0];
        const int32_t n_miss = log()[1];

        for (int32_t k = 0; k < n_hit + n_miss; k++) {
            const int32_t key = il*n_expert + log()[3 + 2*k];
            if (k < n_hit) {
                use(il, key);
            }
            move(log()[3 + 2*k + 1], class_of(key));
        }

        clock[il]          += log()[2];
        clock[n_layer + 0] += n_hit;
        clock[n_layer + 1] += n_miss;
        log()[0] = 0;
        log()[1] = 0;
        log()[2] = 0;
    }
};

// memory that the device reads at its host address, in its host buffer type if it has one
struct host_memory {
    ggml_backend_buffer_ptr buf;
    std::vector<uint8_t>    vec;

    uint8_t * alloc(ggml_backend_dev_t dev, size_t size) {
        ggml_backend_buffer_type_t buft = ggml_backend_dev_host_buffer_type(dev);
        if (buft != nullptr) {
            buf.reset(ggml_backend_buft_alloc_buffer(buft, size));
        }
        if (buf) {
            return (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        }
        vec.resize(size);
        return vec.data();
    }
};

static ggml_context_ptr make_context(size_t n_tensors) {
    ggml_init_params params = { ggml_tensor_overhead()*n_tensors + ggml_graph_overhead(), nullptr, /* no_alloc */ true };
    return ggml_context_ptr(ggml_init(params));
}

static bool supported(ggml_backend_t backend, ggml_cgraph * gf) {
    for (int i = 0; i < ggml_graph_n_nodes(gf); i++) {
        if (!ggml_backend_supports_op(backend, ggml_graph_node(gf, i))) {
            return false;
        }
    }
    return true;
}

// the i-th address of the params of an op
static void set_address(ggml_tensor * op, int i, const void * addr) {
    const int64_t a = (intptr_t) addr;
    memcpy(&op->op_params[GGML_INTERNAL_OP_PARAMS + 2*i], &a, sizeof(a));
}

static void set_host(ggml_tensor * fill, const void * host) {
    set_address(fill, 0, host);
}

template <typename T>
static void set_tensor(ggml_tensor * t, const std::vector<T> & data) {
    GGML_ASSERT(data.size()*sizeof(T) == ggml_nbytes(t));
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

// false and the first difference in err if the tensor is not the reference
template <typename T>
static bool check(std::string & err, const std::string & what, const ggml_tensor * t, const std::vector<T> & ref) {
    GGML_ASSERT(ref.size()*sizeof(T) == ggml_nbytes(t));
    std::vector<T> data(ref.size());
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    for (size_t i = 0; i < ref.size(); i++) {
        if (memcmp(&data[i], &ref[i], sizeof(T)) != 0) {
            err = what + ": element " + std::to_string(i) + " of " + std::to_string(ref.size()) + " differs";
            return false;
        }
    }
    return true;
}

// the device may round fma twice
static bool check_crf(std::string & err, const std::string & what, const ggml_tensor * t, const std::vector<float> & ref) {
    GGML_ASSERT(ref.size()*sizeof(float) == ggml_nbytes(t));
    std::vector<float> data(ref.size());
    ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
    for (size_t i = 0; i < ref.size(); i++) {
        if (!(std::fabs(data[i] - ref[i]) <= 1e-6f*std::fabs(ref[i]))) {
            err = what + ": element " + std::to_string(i) + " of " + std::to_string(ref.size()) + " is " + std::to_string(data[i]) + ", expected " + std::to_string(ref[i]);
            return false;
        }
    }
    return true;
}

// rows of valid data of the type
static std::vector<uint8_t> random_rows(ggml_type type, int64_t n_per_row, int64_t n_rows, int seed) {
    std::vector<float> data(n_per_row*n_rows);
    std::default_random_engine rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (float & x : data) {
        x = dist(rng);
    }
    std::vector<uint8_t> res(ggml_row_size(type, n_per_row)*n_rows);
    if (type == GGML_TYPE_F32) {
        memcpy(res.data(), data.data(), res.size());
    } else {
        ggml_quantize_chunk(type, data.data(), res.data(), 0, n_rows, n_per_row, nullptr);
    }
    return res;
}

// ggml_internal_cache_fill: rows copied from host memory, then all the rows read by their rows in the result
// ne: of the destination, dim: dimension of its rows, n_src: rows in host memory
static test_result test_fill(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, ggml_type type, std::array<int64_t, 3> ne, int dim, int n_src, int n_fill) {
    ggml_context_ptr ctx_ptr = make_context(16);
    ggml_context *   ctx     = ctx_ptr.get();

    const int64_t n = ne[dim];

    ggml_tensor * dst = ggml_new_tensor_3d(ctx, type, ne[0], ne[1], ne[2]);

    // a list of all the rows, the first n_fill of them are copied
    ggml_tensor * fills = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n, 2);

    ggml_tensor * filled = ggml_custom_inplace(ctx, fills, &dst, 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
    set_host(filled, nullptr);
    filled->op_params[GGML_INTERNAL_OP_PARAMS + 2] = dim;

    // the read takes the rows from the result, so it follows the copy
    ggml_tensor * out = ggml_get_rows(ctx, ggml_reshape_2d(ctx, dst, ggml_nelements(dst)/n, n), ggml_view_1d(ctx, filled, n, 0));

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    const size_t row_size = dst->nb[dim];

    const std::vector<uint8_t> src_data = random_rows(type, ne[0], row_size/dst->nb[1]*n_src, 1);
    const std::vector<uint8_t> dst_data = random_rows(type, ne[0], ne[1]*ne[2], 2);

    host_memory host;
    uint8_t * host_data = host.alloc(dev, src_data.size());
    memcpy(host_data, src_data.data(), src_data.size());

    // false if the device cannot read the memory
    set_host(filled, host_data);
    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    // the rows of the destination in a random order, every third of the first n_fill entries and the rest copy nothing
    std::default_random_engine rng(n_fill);
    std::vector<int32_t> list(2*n);
    for (int i = 0; i < n; i++) {
        list[i] = i;
    }
    std::shuffle(list.begin(), list.begin() + n, rng);
    for (int i = 0; i < n; i++) {
        list[n + i] = i >= n_fill || i % 3 == 2 ? -1 : (int32_t) (rng() % n_src);
    }

    std::vector<uint8_t> ref = dst_data;
    for (int i = 0; i < n; i++) {
        if (list[n + i] >= 0) {
            memcpy(ref.data() + list[i]*row_size, src_data.data() + list[n + i]*row_size, row_size);
        }
    }

    const int64_t n_per_row = ggml_nelements(dst)/n;
    std::vector<float> ref_out(n*n_per_row);
    for (int i = 0; i < n; i++) {
        const uint8_t * row = ref.data() + list[i]*row_size;
        if (type == GGML_TYPE_F32) {
            memcpy(ref_out.data() + i*n_per_row, row, row_size);
        } else {
            ggml_get_type_traits(type)->to_float(row, ref_out.data() + i*n_per_row, n_per_row);
        }
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);

    set_tensor(dst,   dst_data);
    set_tensor(fills, list);

    // again as a captured graph, a copy leaves the same rows when it runs again
    bool ok = true;
    for (int run = 0; run < 3 && ok; run++) {
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        const std::string at = "run " + std::to_string(run) + ": ";
        ok = ok && check(err, at + "rows of the tensor", dst, ref);
        ok = ok && check(err, at + "rows that were read", out, ref_out);
        ok = ok && check(err, at + "list", fills, list);
    }

    return ok ? TEST_OK : TEST_FAIL;
}

// the ops as a model uses them, for several rounds on the same caches:
// ggml_internal_cache_assign, ggml_internal_cache_fill of each bank with its result, ggml_internal_cache_book, then a read of the copied rows
// n_banks: tensors per expert, n_caches: each with its own state, used in turn
// share_q: if not 0, the assign leaves this share of the misses to the host, in 1/65536, with n_zero slots for them after the cached ones
static test_result test_cache(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, int n_expert, int n_layer, int n_slots, int n_used, int n_tokens, int n_banks, int n_caches,
        uint32_t share_q, int n_zero) {
    const bool share    = share_q > 0;
    const int n_planes  = share ? 5 : 4;
    const int n_class   = 8;
    const int n_decay   = 16;
    const int n_per_row = 6;
    const int n_rounds  = 8;
    const int n_runs    = 3;

    const int n_ids = n_used*n_tokens;
    const int n_log = std::min(n_ids, n_expert);

    ggml_context_ptr ctx_ptr = make_context(256);
    ggml_context *   ctx     = ctx_ptr.get();

    struct cache {
        cache_ref ref;
        std::vector<std::vector<float>> ref_banks;

        ggml_tensor * map      = nullptr;
        ggml_tensor * lru      = nullptr;
        ggml_tensor * crf      = nullptr;
        ggml_tensor * last_use = nullptr;
        ggml_tensor * clock    = nullptr;
        ggml_tensor * carry    = nullptr;
        ggml_tensor * lru_last = nullptr; // result of the last book op
        ggml_tensor * crf_read = nullptr;
        std::vector<ggml_tensor *> banks;

        explicit cache(const cache_ref & ref) : ref(ref) {}
    };

    std::vector<cache> caches;
    for (int ic = 0; ic < n_caches; ic++) {
        cache c(cache_ref(n_expert, n_layer, n_slots, n_class, n_decay, n_log));
        c.map      = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_expert, n_layer);
        c.lru      = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, c.ref.lru.size());
        c.crf      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_expert, n_layer);
        c.last_use = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, n_expert, n_layer);
        c.clock    = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_layer + 2);
        c.carry    = share ? ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_layer) : nullptr;
        c.lru_last = c.lru;
        for (int b = 0; b < n_banks; b++) {
            c.banks.push_back(ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_per_row, n_slots + n_zero));
            c.ref_banks.emplace_back(n_per_row*(n_slots + n_zero), -1.0f);
        }
        caches.push_back(c);
    }
    ggml_tensor * decay = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_decay + n_class);

    // each expert of each layer, bank and cache has its own row in host memory
    const auto host_row = [&](int ic, int b, int il, int e) {
        return (size_t) (((ic*n_banks + b)*n_layer + il)*n_expert + e)*n_per_row;
    };

    struct round {
        int ic;
        int il;
        ggml_tensor * ids;
        ggml_tensor * slots;
        ggml_tensor * rows;
        std::vector<ggml_tensor *> fills;
    };
    std::vector<round> rounds;

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int r = 0; r < n_rounds; r++) {
        round rd;
        rd.ic = r % n_caches;
        rd.il = (r / n_caches) % n_layer;
        cache & c = caches[rd.ic];

        rd.ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, n_used, n_tokens);

        // the assign takes the lists from the last book op of the cache, so the two are computed in order
        ggml_tensor * args[] = { rd.ids, c.map, c.lru_last, c.crf, c.last_use, c.clock, decay, c.carry };
        rd.slots = ggml_custom_4d(ctx, GGML_TYPE_I32, n_ids, n_planes, 1, 1, args, share ? 8 : 7, nullptr, 1, const_cast<char *>("ggml_internal_cache_assign"));
        rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 0] = rd.il;
        rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 1] = n_slots;
        rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
        if (share) {
            rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 3] = (int32_t) share_q;
            rd.slots->op_params[GGML_INTERNAL_OP_PARAMS + 4] = n_zero;
        }

        // all the copies of a round, then the book op, then the read: as many ops as possible run next to each other
        // each copy passes the slots on
        ggml_tensor * filled = rd.slots;
        for (int b = 0; b < n_banks; b++) {
            filled = ggml_custom_inplace(ctx, filled, &c.banks[b], 1, nullptr, 1, const_cast<char *>("ggml_internal_cache_fill"));
            set_host(filled, nullptr);
            filled->op_params[GGML_INTERNAL_OP_PARAMS + 2] = 1;
            rd.fills.push_back(filled);
        }
        ggml_build_forward_expand(gf, filled);

        ggml_tensor * book_args[] = { rd.slots, c.crf, c.last_use, c.clock, decay };
        c.lru_last = ggml_custom_inplace(ctx, c.lru_last, book_args, 5, nullptr, 1, const_cast<char *>("ggml_internal_cache_book"));
        c.lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 0] = rd.il;
        c.lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 1] = n_slots;
        c.lru_last->op_params[GGML_INTERNAL_OP_PARAMS + 2] = n_class;
        ggml_build_forward_expand(gf, c.lru_last);

        // the rows of the selected experts by their slots in the result of the copies, every other round through a reshape of it
        if (r % 2 == 1) {
            filled = ggml_reshape_1d(ctx, filled, n_planes*n_ids);
        }
        rd.rows = ggml_get_rows(ctx, c.banks[r % n_banks], ggml_view_1d(ctx, filled, n_ids, 0));
        ggml_build_forward_expand(gf, rd.rows);

        rounds.push_back(rd);
    }

    // a node that reads the state follows the last book op
    for (cache & c : caches) {
        c.crf_read = ggml_scale(ctx, c.crf, 1.0f);
        ggml_build_forward_expand(gf, c.crf_read);
    }

    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    const size_t n_host = host_row(n_caches, 0, 0, 0);
    host_memory host;
    float * host_data = (float *) host.alloc(dev, n_host*sizeof(float));
    for (size_t i = 0; i < n_host; i++) {
        host_data[i] = (float) i;
    }

    // false if the device cannot read the memory
    for (round & rd : rounds) {
        for (int b = 0; b < n_banks; b++) {
            set_host(rd.fills[b], host_data + host_row(rd.ic, b, rd.il, 0));
        }
    }
    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);

    set_tensor(decay, caches[0].ref.decay);
    for (cache & c : caches) {
        set_tensor(c.map,      c.ref.map);
        set_tensor(c.lru,      c.ref.lru);
        set_tensor(c.crf,      c.ref.crf);
        set_tensor(c.last_use, c.ref.last_use);
        set_tensor(c.clock,    c.ref.clock);
        if (share) {
            set_tensor(c.carry, c.ref.carry);
        }
        for (int b = 0; b < n_banks; b++) {
            set_tensor(c.banks[b], c.ref_banks[b]);
        }
    }

    // the graph is run again from the state that it left, also as a captured graph
    std::default_random_engine rng(n_expert + n_slots + n_ids);
    bool ok = true;
    int n_left = 0; // misses left to the host
    for (int run = 0; run < n_runs && ok; run++) {
        // distinct experts per token, the low experts are selected more often
        std::vector<std::vector<int32_t>> ids(n_rounds);
        for (int r = 0; r < n_rounds; r++) {
            for (int it = 0; it < n_tokens; it++) {
                std::vector<int32_t> token;
                while ((int) token.size() < n_used) {
                    const int32_t e = std::min(rng() % n_expert, rng() % n_expert);
                    if (std::find(token.begin(), token.end(), e) == token.end()) {
                        token.push_back(e);
                    }
                }
                ids[r].insert(ids[r].end(), token.begin(), token.end());
            }
            set_tensor(rounds[r].ids, ids[r]);
        }

        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        for (int r = 0; r < n_rounds && ok; r++) {
            const round & rd = rounds[r];
            cache & c = caches[rd.ic];
            const std::string at = "run " + std::to_string(run) + ", round " + std::to_string(r) + ": ";

            const std::vector<int32_t> slots = c.ref.assign(rd.il, ids[r], n_tokens, share, share_q, n_zero);
            if (share) {
                n_left += std::count_if(slots.begin() + 4*n_ids, slots.end(), [](int32_t e) { return e >= 0; });
            }
            for (int b = 0; b < n_banks; b++) {
                for (int i = 0; i < n_ids; i++) {
                    if (slots[n_ids + i] >= 0) {
                        const float * row = host_data + host_row(rd.ic, b, rd.il, slots[n_ids + i]);
                        std::copy(row, row + n_per_row, c.ref_banks[b].begin() + slots[i]*n_per_row);
                    }
                }
            }
            c.ref.book(rd.il);

            // every selected expert is cached after its round, but for the ones left to the host: their slots are never filled
            std::vector<float> rows(n_ids*n_per_row);
            for (int i = 0; i < n_ids; i++) {
                const float * row = slots[i] < n_slots ? host_data + host_row(rd.ic, r % n_banks, rd.il, ids[r][i]) :
                    c.ref_banks[r % n_banks].data() + slots[i]*n_per_row;
                std::copy(row, row + n_per_row, rows.begin() + i*n_per_row);
            }

            ok = ok && check(err, at + "slots", rd.slots, slots);
            ok = ok && check(err, at + "rows of the selected experts", rd.rows, rows);
        }

        for (int ic = 0; ic < n_caches && ok; ic++) {
            cache & c = caches[ic];
            const std::string at = "run " + std::to_string(run) + ", cache " + std::to_string(ic) + ": ";
            ok = ok && check(err, at + "map",      c.map,      c.ref.map);
            ok = ok && check(err, at + "lru",      c.lru,      c.ref.lru);
            ok = ok && check_crf(err, at + "crf",      c.crf,      c.ref.crf);
            ok = ok && check_crf(err, at + "crf read", c.crf_read, c.ref.crf);
            ok = ok && check(err, at + "last_use", c.last_use, c.ref.last_use);
            ok = ok && check(err, at + "clock",    c.clock,    c.ref.clock);
            if (share) {
                ok = ok && check(err, at + "carry", c.carry, c.ref.carry);
            }
            for (int b = 0; b < n_banks; b++) {
                ok = ok && check(err, at + "bank " + std::to_string(b), c.banks[b], c.ref_banks[b]);
            }
        }
    }

    if (ok && share && n_left == 0) {
        err = "no miss was left to the host";
        ok  = false;
    }

    return ok ? TEST_OK : TEST_FAIL;
}

static void map_ids(void * user, int32_t shift, int64_t n, const int32_t * src, int32_t * dst) {
    ++*(int *) user;
    for (int64_t i = 0; i < n; ++i) {
        dst[i] = (src[i] + shift) % 4;
    }
}

// The device selects rows, the host remaps them, and the device uses the new IDs before the next call.
static test_result test_host_map(ggml_backend_t backend, ggml_backend_dev_t, std::string & err) {
    ggml_context_ptr ctx = make_context(16);
    ggml_tensor * rows = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 4);
    ggml_tensor * x    = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 4, 3);
    ggml_tensor * out  = x;
    int calls = 0;
    for (int shift : { 1, 2 }) {
        ggml_tensor * ids = ggml_argmax(ctx.get(), out);
        ggml_tensor * slots = ggml_custom_4d(ctx.get(), GGML_TYPE_I32, 3, 1, 1, 1, &ids, 1,
            nullptr, 1, const_cast<char *>("ggml_internal_host_map"));
        set_address(slots, 0, (const void *) map_ids);
        set_address(slots, 1, &calls);
        slots->op_params[GGML_INTERNAL_OP_PARAMS + 4] = shift;
        out = ggml_get_rows(ctx.get(), rows, slots);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }
    ggml_tensor * slots = out->src[1];
    ggml_tensor * copy = ggml_dup_tensor(ctx.get(), slots);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);
    std::vector<float> data(16, 0.0f);
    for (int i = 0; i < 4; ++i) {
        data[i*4 + i] = 1.0f;
    }
    set_tensor(rows, data);

#ifdef GGML_USE_METAL
    if (ggml_backend_is_metal(backend)) {
        set_tensor(x, std::vector<float>(12, 0.0f));
        // Abort before either map or before the final get_rows, with a previous graph in flight.
        for (int n = 0; n <= 2; ++n) {
            const auto first = ggml_backend_graph_compute_async(backend, gf);
            int remaining = n;
            ggml_backend_metal_set_abort_callback(backend, [](void * p) { return (*(int *) p)-- == 0; }, &remaining);
            const auto status = ggml_backend_graph_compute_async(backend, gf);
            ggml_backend_metal_set_abort_callback(backend, nullptr, nullptr);
            if (first != GGML_STATUS_SUCCESS || status != GGML_STATUS_ABORTED || calls != 2 + n) {
                ggml_backend_synchronize(backend);
                err = "aborting must finish only the submitted host maps";
                return TEST_FAIL;
            }
            calls = 0;
        }
    }
#endif

    for (int run = 0; run < 3; ++run) {
        std::vector<float> input(12, 0.0f);
        std::vector<float> ref(12, 0.0f);
        for (int i = 0; i < 3; ++i) {
            input[4*i + (i + run) % 4] = 1.0f;
            ref[4*i + (i + run + 3) % 4] = 1.0f;
        }
        set_tensor(x, input);
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS || calls != 2*(run + 1)) {
            err = "host map did not run twice";
            return TEST_FAIL;
        }
        if (!check(err, "remapped rows", out, ref)) {
            return TEST_FAIL;
        }
    }

    // A copy queued after a graph ending in a host map must see the new IDs.
    ggml_graph_clear(gf);
    ggml_build_forward_expand(gf, slots);
    set_tensor(slots, std::vector<int32_t>(3, -1));
    if (ggml_backend_graph_compute_async(backend, gf) != GGML_STATUS_SUCCESS) {
        err = "failed to submit the final host map";
        return TEST_FAIL;
    }
    ggml_backend_tensor_copy_async(backend, backend, slots, copy);
    ggml_backend_synchronize(backend);
    if (!check(err, "copied slots", copy, std::vector<int32_t>{ 1, 2, 3 })) {
        return TEST_FAIL;
    }
    return TEST_OK;
}

// a call of test_host: the function gets the arguments in the host memory and leaves rows after them
struct host_call {
    uint8_t * host    = nullptr;
    size_t    off_res = 0;
    int       n_rows  = 0;
    int       n_a     = 0;
    int       n_b     = 0;
    int       n_res   = 0;

    int     n_calls = 0;
    int32_t count   = -1;
    std::vector<int32_t> cond;
    std::vector<int32_t> a;
    std::vector<float>   b;
    std::vector<float>   res;
};

static size_t pad64(size_t n) {
    return (n + 63)/64*64;
}

static void host_fn(void * user) {
    host_call & hc = *(host_call *) user;
    hc.n_calls++;
    memcpy(&hc.count, hc.host, sizeof(hc.count));
    if (hc.count == 0) {
        return;
    }
    const int32_t * cond = (const int32_t *) (hc.host + 64);
    const int32_t * a    = (const int32_t *) (hc.host + 64 + pad64(hc.n_rows*sizeof(int32_t)));
    const float   * b    = (const float *)   (hc.host + 64 + pad64(hc.n_rows*sizeof(int32_t)) + pad64(hc.n_a*sizeof(int32_t)));
    hc.cond.assign(cond, cond + hc.n_rows);
    hc.a.assign(a, a + hc.n_a);
    hc.b.assign(b, b + hc.n_b);

    hc.res.resize(hc.n_res);
    for (int i = 0; i < hc.n_res; i++) {
        hc.res[i] = 2.0f*b[(7*i) % hc.n_b] + (float) a[i % hc.n_a];
    }
    memcpy(hc.host + hc.off_res, hc.res.data(), hc.n_res*sizeof(float));
}

// ggml_internal_host_call and ggml_internal_host_add, for several rounds on the same host memory:
// the function gets a condition and two more arguments and leaves rows, which are added to x after other nodes
// n_per_row, n_rows: of x; use_rows: the add takes the rows where the condition is not negative, else all of them;
// every third round has a condition without such an element: nothing is added
static test_result test_host(ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err, int n_per_row, int n_rows, bool use_rows) {
    const int n_rounds = 6;
    const int n_runs   = 3;
    const int n_a      = 5;
    const int n_b      = 37;

    ggml_context_ptr ctx_ptr = make_context(128);
    ggml_context *   ctx     = ctx_ptr.get();

    const size_t off_res = 64 + pad64(n_rows*sizeof(int32_t)) + pad64(n_a*sizeof(int32_t)) + pad64(n_b*sizeof(float));
    const size_t size    = off_res + pad64((size_t) n_per_row*n_rows*sizeof(float));

    struct round {
        ggml_tensor * cond;
        ggml_tensor * a;
        ggml_tensor * b;
        ggml_tensor * x;
        ggml_tensor * call;
        ggml_tensor * add;
        ggml_tensor * other;
    };
    std::vector<round>     rounds(n_rounds);
    std::vector<host_call> calls(n_rounds);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    for (int r = 0; r < n_rounds; r++) {
        round & rd = rounds[r];
        rd.cond = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_rows);
        rd.a    = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_a);
        rd.b    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n_b);
        rd.x    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n_per_row, n_rows);

        ggml_tensor * args[] = { rd.cond, rd.a, rd.b };
        rd.call = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 3, nullptr, 1, const_cast<char *>("ggml_internal_host_call"));
        ggml_build_forward_expand(gf, rd.call);

        // nodes that run next to the function
        rd.other = ggml_scale(ctx, rd.b, 3.0f);
        ggml_build_forward_expand(gf, rd.other);

        ggml_tensor * add_args[] = { rd.call, rd.cond };
        rd.add = ggml_custom_inplace(ctx, ggml_scale(ctx, rd.x, 1.0f), add_args, use_rows ? 2 : 1, nullptr, 1, const_cast<char *>("ggml_internal_host_add"));
        ggml_build_forward_expand(gf, rd.add);
    }

    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    host_memory host;
    uint8_t * host_data = host.alloc(dev, size);
    memset(host_data, 0, size);

    // false if the device cannot read and write the memory
    for (int r = 0; r < n_rounds; r++) {
        calls[r].host    = host_data;
        calls[r].off_res = off_res;
        calls[r].n_rows  = n_rows;
        calls[r].n_a     = n_a;
        calls[r].n_b     = n_b;
        calls[r].n_res   = n_per_row*n_rows;
        set_address(rounds[r].call, 0, host_data);
        set_address(rounds[r].call, 1, (const void *) host_fn);
        set_address(rounds[r].call, 2, &calls[r]);
        set_address(rounds[r].add,  0, host_data + off_res);
    }
    if (!supported(backend, gf)) {
        return TEST_NOT_SUPPORTED;
    }

    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf);

    // the graph is run again, also as a captured graph
    std::default_random_engine rng(n_per_row + n_rows);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    bool ok = true;
    for (int run = 0; run < n_runs && ok; run++) {
        std::vector<std::vector<int32_t>> cond(n_rounds, std::vector<int32_t>(n_rows));
        std::vector<std::vector<int32_t>> a(n_rounds, std::vector<int32_t>(n_a));
        std::vector<std::vector<float>>   b(n_rounds, std::vector<float>(n_b));
        std::vector<std::vector<float>>   x(n_rounds, std::vector<float>(n_per_row*n_rows));
        for (int r = 0; r < n_rounds; r++) {
            for (int32_t & v : cond[r]) {
                v = r % 3 == 2 || rng() % 3 == 0 ? -1 : (int32_t) (rng() % 100);
            }
            for (int32_t & v : a[r]) {
                v = (int32_t) (rng() % 1000);
            }
            for (float & v : b[r]) {
                v = dist(rng);
            }
            for (float & v : x[r]) {
                v = dist(rng);
            }
            set_tensor(rounds[r].cond, cond[r]);
            set_tensor(rounds[r].a,    a[r]);
            set_tensor(rounds[r].b,    b[r]);
            set_tensor(rounds[r].x,    x[r]);
            calls[r].n_calls = 0;
            calls[r].count   = -1;
        }

        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);

        for (int r = 0; r < n_rounds && ok; r++) {
            const host_call & hc = calls[r];
            const std::string at = "run " + std::to_string(run) + ", round " + std::to_string(r) + ": ";

            const int32_t count = (int32_t) std::count_if(cond[r].begin(), cond[r].end(), [](int32_t v) { return v >= 0; });
            if (hc.n_calls != 1 || hc.count != count) {
                err = at + "the function was called " + std::to_string(hc.n_calls) + " times, with the count " + std::to_string(hc.count) + " instead of " + std::to_string(count);
                return TEST_FAIL;
            }
            if (count > 0 && (hc.cond != cond[r] || hc.a != a[r] || hc.b != b[r])) {
                err = at + "the function got other arguments";
                return TEST_FAIL;
            }

            std::vector<float> sum = x[r];
            for (int k = 0; k < n_rows && count > 0; k++) {
                if (use_rows && cond[r][k] < 0) {
                    continue;
                }
                for (int i = 0; i < n_per_row; i++) {
                    sum[k*n_per_row + i] += hc.res[k*n_per_row + i];
                }
            }
            std::vector<float> other(n_b);
            for (int i = 0; i < n_b; i++) {
                other[i] = b[r][i]*3.0f;
            }
            ok = ok && check(err, at + "count", rounds[r].call,  std::vector<int32_t>{ count });
            ok = ok && check(err, at + "sum",   rounds[r].add,   sum);
            ok = ok && check(err, at + "other", rounds[r].other, other);
        }
    }

    return ok ? TEST_OK : TEST_FAIL;
}

static void set_borrow_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    // keep the router's top-k the same across backends
    const bool bias = strstr(t->name, "exp_probs_b") != nullptr;
    for (size_t i = 0; i < data.size(); ++i) {
        data[i] = bias ? 2.0f*i : dist(gen);
    }
    set_tensor(t, data);
}

// each token selects other experts: no bias of the router, and embeddings that are large against the output of the layers
static void set_unbiased_tensor(ggml_tensor * t, void *) {
    std::mt19937 gen(std::hash<std::string>{}(t->name));
    std::normal_distribution<float> dist(0.0f, 0.1f);
    std::vector<float> data(ggml_nelements(t));
    const float scale = strstr(t->name, "exp_probs_b") != nullptr ? 0.0f : strstr(t->name, "token_embd") != nullptr ? 10.0f : 1.0f;
    for (float & v : data) {
        v = scale*dist(gen);
    }
    set_tensor(t, data);
}

static gguf_context_ptr borrow_model_meta() {
    // four main MoE layers and one MTP layer
    gguf_context_ptr meta(gguf_init_empty());
    gguf_set_val_str(meta.get(), "general.architecture",                       "deepseek2");
    gguf_set_val_str(meta.get(), "tokenizer.ggml.model",                       "none");
    gguf_set_val_u32(meta.get(), "deepseek2.vocab_size",                       128);
    gguf_set_val_u32(meta.get(), "deepseek2.context_length",                   256);
    gguf_set_val_u32(meta.get(), "deepseek2.embedding_length",                 128);
    gguf_set_val_u32(meta.get(), "deepseek2.feed_forward_length",              192);
    gguf_set_val_u32(meta.get(), "deepseek2.block_count",                      6);
    gguf_set_val_u32(meta.get(), "deepseek2.nextn_predict_layers",             1);
    gguf_set_val_u32(meta.get(), "deepseek2.leading_dense_block_count",        1);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.head_count",             1);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.q_lora_rank",            512);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.kv_lora_rank",           512);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.key_length",             576);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.value_length",           512);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.key_length_mla",         192);
    gguf_set_val_u32(meta.get(), "deepseek2.attention.value_length_mla",       128);
    gguf_set_val_f32(meta.get(), "deepseek2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_u32(meta.get(), "deepseek2.rope.dimension_count",             64);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_feed_forward_length",       192);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_count",                     64);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_used_count",                2);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_shared_count",              1);
    gguf_set_val_u32(meta.get(), "deepseek2.expert_gating_func",               2);
    return meta;
}

#ifdef __APPLE__
// A host map reads from a mapped GGUF directly into shared Metal slots.
static test_result test_map_slots(ggml_backend_dev_t dev, std::string & err, size_t host_size) {
    const char * buft = ggml_backend_buft_name(ggml_backend_dev_buffer_type(dev));
    if (strncmp(buft, "MTL", 3) != 0 || strstr(buft, "_Private")) {
        return TEST_NOT_SUPPORTED;
    }
    for (const char * name : { "LLAMA_MOE_CACHE_DIRECT_IO", "LLAMA_MOE_CACHE_IN_GRAPH" }) {
        const char * val = getenv(name);
        if (val && !atoi(val)) {
            return TEST_NOT_SUPPORTED;
        }
    }

    gguf_context_ptr meta = borrow_model_meta();
    gguf_set_val_u32(meta.get(), "deepseek2.expert_count", 8);
    gguf_remove_key(meta.get(), "deepseek2.nextn_predict_layers");
    ggml_backend_dev_t cpu[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices         = cpu;
    mp.use_extra_bufts = false;
    llama_model_ptr seed(llama_model_init_from_user(meta.get(), set_unbiased_tensor, nullptr, mp));
    if (!seed) {
        err = "failed to create model";
        return TEST_FAIL;
    }
    char path[] = "/tmp/test-moe-cache-XXXXXX";
    const int fd = mkstemp(path);
    if (fd < 0) {
        err = "failed to create temporary file";
        return TEST_FAIL;
    }
    close(fd);
    llama_model_save_to_file(seed.get(), path);

    ggml_backend_dev_t devs[] = { dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    mp.load_mode             = LLAMA_LOAD_MODE_MMAP;
    mp.n_gpu_layers          = -1;
    llama_model_ptr model(llama_model_load_from_file(path, mp));

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx               = 256;
    cp.moe_cache_size      = 1536*1024;
    cp.moe_cache_host_size = host_size;
    const bool set_direct = getenv("LLAMA_MOE_CACHE_DIRECT_IO") == nullptr;
    if (set_direct) {
        setenv("LLAMA_MOE_CACHE_DIRECT_IO", "1", 1);
    }
    llama_context_ptr ctx(model ? llama_init_from_model(model.get(), cp) : nullptr);
    // An eval callback keeps the reference on the scheduler's copy path.
    cp.cb_eval = [](ggml_tensor *, bool, void *) { return false; };
    llama_context_ptr ref(ctx ? llama_init_from_model(model.get(), cp) : nullptr);
    if (set_direct) {
        unsetenv("LLAMA_MOE_CACHE_DIRECT_IO");
    }
    std::remove(path);
    if (!ref) {
        err = "failed to load model or create context";
        return TEST_FAIL;
    }
    auto lookup_op = [](llama_context * cur) {
        ggml_cgraph * gf = llama_graph_reserve(cur, 1, 1, 1);
        ggml_tensor * slots = gf ? ggml_graph_get_tensor(gf, "ffn_moe_slots-1") : nullptr;
        return slots ? slots->op : GGML_OP_NONE;
    };
    if (lookup_op(ctx.get()) != GGML_OP_CUSTOM || lookup_op(ref.get()) != GGML_OP_GET_ROWS) {
        err = "expected a host map and a reference lookup through the scheduler";
        return TEST_FAIL;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    int pos = 0;
    for (llama_token token : { 3, 7, 1, 3 }) {
        for (llama_context * cur : { ctx.get(), ref.get() }) {
            common_batch batch(cur);
            batch.add(token, pos, 0, true);
            if (llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                err = "failed to decode";
                return TEST_FAIL;
            }
        }
        ++pos;
        const float * out = llama_get_logits_ith(ctx.get(), -1);
        const float * expected = llama_get_logits_ith(ref.get(), -1);
        if (!out || !expected || !std::equal(out, out + n_vocab, expected)) {
            err = "host map logits differ from the reference";
            return TEST_FAIL;
        }
    }
    const auto info = llama_test_get_moe_cache_host_info(ctx.get());
    if (info.device_misses == 0) {
        err = "no cache fills";
        return TEST_FAIL;
    }
    if (host_size > 0 && (info.hits == 0 || info.misses == 0 || info.hits + info.misses != info.device_misses)) {
        err = "expected host hits and misses covering all device misses";
        return TEST_FAIL;
    }
    return TEST_OK;
}
#endif

// host_size > 0: a host tier smaller than the experts, which the borrowed layers share with the layers that they come from
static test_result test_borrow(ggml_backend_dev_t dev, std::string & err, size_t host_size = 0) {
    gguf_context_ptr meta = borrow_model_meta();
    ggml_backend_dev_t cpu[] = { nullptr };
    llama_model_params mp = llama_model_default_params();
    mp.devices  = cpu;
    mp.load_mtp = true;
    llama_model_ptr model_cpu(llama_model_init_from_user(meta.get(), set_borrow_tensor, nullptr, mp));

    ggml_backend_dev_t devs[] = { dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    mp.no_host               = host_size > 0; // pinned host experts have no host tier
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_borrow_tensor, nullptr, mp));
    if (!model_cpu || !model) {
        err = "failed to create model";
        return TEST_FAIL;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.n_ctx           = 256;
    cp.n_ubatch        = 64;
    llama_context_ptr ctx_cpu(llama_init_from_model(model_cpu.get(), cp));

    // the layer that stays in the regular cache has 20 slots, enough for ubatches of 9 tokens
    cp.moe_cache_size = 6144*1024;
    cp.moe_cache_host_size = host_size;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx_cpu || !ctx) {
        err = "failed to create context";
        return TEST_FAIL;
    }

    // every ubatch copies the host experts (GGML_OP_OFFLOAD_MIN_BATCH=1), so no ubatch keeps the banks
    const uint32_t n_small = llama_test_get_moe_cache_borrow_info(ctx.get(), dev).n_tokens;
    if (n_small == 0) {
        return TEST_NOT_SUPPORTED;
    }

    // an MTP context with its own cache never runs the main layers
    {
        llama_context_params cp_mtp = cp;
        cp_mtp.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        llama_context_ptr mtp(llama_init_from_model(model.get(), cp_mtp));
        if (!mtp) {
            err = "failed to create MTP context";
            return TEST_FAIL;
        }
        if (llama_test_get_moe_cache_borrow_info(mtp.get(), dev).n_layers != 0) {
            err = "MTP context borrowed main layers";
            return TEST_FAIL;
        }
    }

    llama_context_params cp_draft = cp;
    cp_draft.moe_cache_size = 0;
    cp_draft.moe_cache_host_size = 0;
    cp_draft.ctx_other      = ctx.get();
    llama_context_ptr draft(llama_init_from_model(model.get(), cp_draft));
    if (!draft) {
        err = "failed to create draft context";
        return TEST_FAIL;
    }

    // 70 splits into 64 + 6, 33 overwrites the banks even when 32 tokens fit
    // the shift before the 9 runs a graph without the banks after lookups within the graph, then the 9 fills the banks and looks up the cache on the host
    const uint32_t chunks[] = { 70, 1, 1, 1, 8, 33, 8, 1, 9, 1 };
    const size_t i_shift = std::size(chunks) - 2;
    const int shift = 3;
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    int pos    = 0;
    int n_fill = 0;
    bool kept = false;
    for (size_t c = 0; c < std::size(chunks); ++c) {
        const uint32_t n = chunks[c];
        if (c == i_shift) {
            llama_memory_seq_add(llama_get_memory(ctx_cpu.get()), 0, 0, -1, shift);
            llama_memory_seq_add(llama_get_memory(ctx.get()), 0, 0, -1, shift);
            kept = false;
        }

        // run a draft step between two small target steps that use the same experts
        if (c == 2 && !common_replay_last_token(draft.get(), 90, 0)) {
            err = "failed to decode draft";
            return TEST_FAIL;
        }
        for (llama_context * cur : { ctx_cpu.get(), ctx.get() }) {
            common_batch batch(cur);
            for (uint32_t i = 0; i < n; ++i) {
                const int idx = pos + i;
                batch.add(idx % n_vocab, idx + (c >= i_shift ? shift : 0), 0, true);
            }
            if (llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                err = "failed to decode at position " + std::to_string(pos);
                return TEST_FAIL;
            }
        }
        for (uint32_t i = 0; i < n; i += cp.n_ubatch) {
            const bool small = std::min(cp.n_ubatch, n - i) <= n_small;
            n_fill += small && !kept;
            kept = small;
        }
        const auto info = llama_test_get_moe_cache_borrow_info(ctx.get(), dev);
        if (info.n_layers == 0 || info.n_fill != n_fill) {
            err = "at position " + std::to_string(pos) + ": borrowed " + std::to_string(info.n_layers) + " layers, expected " +
                std::to_string(n_fill) + " fills, got " + std::to_string(info.n_fill);
            return TEST_FAIL;
        }

        double error = 0.0;
        double norm  = 0.0;
        for (uint32_t i = 0; i < n; ++i) {
            const float * out = llama_get_logits_ith(ctx.get(), i);
            const float * r = llama_get_logits_ith(ctx_cpu.get(), i);
            if (!out || !r) {
                err = "missing logits at position " + std::to_string(pos + i);
                return TEST_FAIL;
            }
            for (int j = 0; j < n_vocab; ++j) {
                error += (out[j] - r[j])*(out[j] - r[j]);
                norm  += r[j]*r[j];
            }
        }
        if (!(error/norm <= 1e-4)) {
            err = "logits at position " + std::to_string(pos) + ": NMSE " + std::to_string(error/norm);
            return TEST_FAIL;
        }
        pos += n;
    }

    // every expert that the lookups on the host upload went through the host tier, also those of the borrowed layers
    if (host_size > 0) {
        const auto info = llama_test_get_moe_cache_host_info(ctx.get());
        if (info.n_slots == 0 || info.hits + info.misses == 0 || info.hits + info.misses + info.fallback != info.device_misses) {
            err = "host tier: " + std::to_string(info.n_slots) + " slots, " + std::to_string(info.device_misses) + " device misses, " +
                std::to_string(info.hits) + " hits, " + std::to_string(info.misses) + " misses, " + std::to_string(info.fallback) + " fallback";
            return TEST_FAIL;
        }
    }
    return TEST_OK;
}

// large batches read and fill a host tier that is smaller than the experts of one layer
// the reference has the same MoE cache without a host tier, so both compute the same experts on the same device
static test_result test_host_large(ggml_backend_dev_t dev, std::string & err) {
    gguf_context_ptr meta = borrow_model_meta();
    ggml_backend_dev_t devs[] = { dev, nullptr };
    const llama_model_tensor_buft_override overrides[] = { llm_ffn_exps_cpu_override(), { nullptr, nullptr } };
    llama_model_params mp = llama_model_default_params();
    mp.devices               = devs;
    mp.tensor_buft_overrides = overrides;
    mp.no_host               = true; // pinned host experts have no host tier
    mp.load_mtp              = true;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_unbiased_tensor, nullptr, mp));
    if (!model) {
        err = "failed to create model";
        return TEST_FAIL;
    }

    llama_context_params cp = llama_context_default_params();
    cp.n_threads       = 4;
    cp.n_threads_batch = 4;
    cp.n_ctx           = 256;
    cp.n_ubatch        = 128;
    cp.moe_cache_size  = 6*1024*1024;
    llama_context_ptr ctx_ref(llama_init_from_model(model.get(), cp));
    cp.moe_cache_host_size = 8*1024*1024;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx_ref || !ctx) {
        err = "failed to create context";
        return TEST_FAIL;
    }
    // every ubatch copies the host experts (GGML_OP_OFFLOAD_MIN_BATCH=1), so none looks up the cache
    if (llama_test_get_moe_cache_borrow_info(ctx.get(), dev).n_tokens == 0) {
        return TEST_NOT_SUPPORTED;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    size_t n_hit  = 0;
    size_t n_miss = 0;
    // decode n tokens from first on in an empty context, n_hit and n_miss are the expert tensors that large batches used
    auto decode = [&](int first, int n) {
        const std::string at = "tokens " + std::to_string(first) + " to " + std::to_string(first + n - 1) + ": ";
        const auto before = llama_test_get_moe_cache_host_info(ctx.get());
        for (llama_context * cur : { ctx_ref.get(), ctx.get() }) {
            llama_memory_clear(llama_get_memory(cur), true);
            common_batch batch(cur);
            for (int i = 0; i < n; ++i) {
                batch.add((first + i) % n_vocab, i, 0, true);
            }
            if (llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
                err = at + "failed to decode";
                return false;
            }
        }
        double error = 0.0;
        double norm  = 0.0;
        for (int i = 0; i < n; ++i) {
            const float * out = llama_get_logits_ith(ctx.get(), i);
            const float * ref = llama_get_logits_ith(ctx_ref.get(), i);
            if (!out || !ref) {
                err = at + "missing logits";
                return false;
            }
            for (int j = 0; j < n_vocab; ++j) {
                error += (out[j] - ref[j])*(out[j] - ref[j]);
                norm  += ref[j]*ref[j];
            }
        }
        if (!(error/norm <= 1e-6)) {
            err = at + "NMSE is too high";
            return false;
        }
        const auto after = llama_test_get_moe_cache_host_info(ctx.get());
        n_hit  = after.large_hits   - before.large_hits;
        n_miss = after.large_misses - before.large_misses;
        return true;
    };

    // the first batch fills the tier, the second one reads it
    // they use nearly all the experts, so the expert in the last slot of the tier is followed by one that is not in the tier
    if (!decode(0, 128) || !decode(0, 128)) {
        return TEST_FAIL;
    }
    if (n_hit == 0 || n_miss == 0) {
        err = "large batch after the fill: " + std::to_string(n_hit) + " hits, " + std::to_string(n_miss) + " misses";
        return TEST_FAIL;
    }

    // the small batches put experts in both caches, the large batch gives their slots in the tier to its misses, so the same batch misses less
    for (int first = 0; first < 32; first += 4) {
        if (!decode(first, 4)) {
            return TEST_FAIL;
        }
    }
    if (!decode(0, 128)) {
        return TEST_FAIL;
    }
    const size_t n_miss_before = n_miss;
    if (!decode(0, 128)) {
        return TEST_FAIL;
    }
    if (n_miss >= n_miss_before) {
        err = "large batch after small batches: " + std::to_string(n_miss_before) + " misses, then " + std::to_string(n_miss);
        return TEST_FAIL;
    }

    // the small batches read the slots that the large batches filled
    return decode(32, 4) && decode(64, 4) ? TEST_OK : TEST_FAIL;
}

struct test_case {
    std::string name;
    std::function<test_result(ggml_backend_t, ggml_backend_dev_t, std::string &)> run;
};

static test_case fill_case(ggml_type type, std::array<int64_t, 3> ne, int dim, int n_src, int n_fill) {
    const std::string name = std::string("fill: type=") + ggml_type_name(type) +
        ", ne=[" + std::to_string(ne[0]) + "," + std::to_string(ne[1]) + "," + std::to_string(ne[2]) + "]" +
        ", dim=" + std::to_string(dim) + ", n_src=" + std::to_string(n_src) + ", n_fill=" + std::to_string(n_fill);
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_fill(backend, dev, err, type, ne, dim, n_src, n_fill);
    } };
}

static test_case cache_case(int n_expert, int n_layer, int n_slots, int n_used, int n_tokens, int n_banks = 1, int n_caches = 1, float share = 0.0f, int n_zero = 0) {
    const uint32_t share_q = (uint32_t) std::lround(share*65536.0f);
    const std::string name = "cache: n_expert=" + std::to_string(n_expert) + ", n_layer=" + std::to_string(n_layer) +
        ", n_slots=" + std::to_string(n_slots) + ", n_used=" + std::to_string(n_used) + ", n_tokens=" + std::to_string(n_tokens) +
        ", n_banks=" + std::to_string(n_banks) + ", n_caches=" + std::to_string(n_caches) +
        (share_q > 0 ? ", share=" + std::to_string(share_q) + "/65536, n_zero=" + std::to_string(n_zero) : "");
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_cache(backend, dev, err, n_expert, n_layer, n_slots, n_used, n_tokens, n_banks, n_caches, share_q, n_zero);
    } };
}

static test_case host_case(int n_per_row, int n_rows, bool use_rows) {
    const std::string name = "host call: n_per_row=" + std::to_string(n_per_row) + ", n_rows=" + std::to_string(n_rows) + ", rows=" + std::to_string(use_rows);
    return { name, [=](ggml_backend_t backend, ggml_backend_dev_t dev, std::string & err) {
        return test_host(backend, dev, err, n_per_row, n_rows, use_rows);
    } };
}

// the room to borrow comes from the host experts that the device copies to its compute buffer for the large ubatches
static bool copies_host_experts(ggml_backend_dev_t dev) {
    ggml_tensor probe = {};
    probe.op    = GGML_OP_MUL_MAT_ID;
    probe.type  = GGML_TYPE_F32;
    probe.ne[0] = 1;
    probe.ne[1] = 2;  // the experts used per token (see borrow_model_meta)
    probe.ne[2] = 64; // the tokens of a large ubatch (see test_borrow)
    probe.ne[3] = 1;
    return ggml_backend_dev_offload_op(dev, &probe);
}

static test_case borrow_case(size_t host_size = 0) {
    return { host_size > 0 ? "borrow, host tier" : "borrow", [=](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
        return test_borrow(dev, err, host_size);
    } };
}

#ifdef __APPLE__
static test_case map_slots_case(size_t host_size = 0) {
    return { host_size > 0 ? "host map cache fills, host tier" : "host map cache fills", [=](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
        return test_map_slots(dev, err, host_size);
    } };
}
#endif

int main(void) {
    ggml_backend_load_all();
    llama_backend_init();
    if (!getenv("LLAMA_TEST_VERBOSE")) {
        llama_log_set([](ggml_log_level level, const char * text, void *) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                fputs(text, stderr);
            }
        }, nullptr);
    }

    const std::vector<test_case> ops = {
        fill_case(GGML_TYPE_F32,  { 10, 3, 12 }, 2, 20, 8),
        fill_case(GGML_TYPE_F32,  { 7, 10, 1 },  1, 5,  4),
        fill_case(GGML_TYPE_F32,  { 3, 5, 9 },   2, 16, 9),
        fill_case(GGML_TYPE_Q4_0, { 64, 6, 9 },  2, 16, 6),
        fill_case(GGML_TYPE_Q8_0, { 32, 3, 9 },  2, 16, 6),

        cache_case(16,  2, 12, 4, 1),
        cache_case(16,  2, 12, 4, 3),
        cache_case(64,  3, 24, 8, 1, 3),
        cache_case(64,  1, 40, 8, 4, 2),
        cache_case(300, 1, 16, 8, 2),
        cache_case(300, 1, 70, 8, 8, 3),
        cache_case(8,   2, 8,  4, 4), // more ids than slots
        cache_case(16,  2, 12, 4, 2, 1, 2),
        cache_case(64,  2, 24, 8, 1, 3, 2),

        // with a share of the misses left to the host
        cache_case(16,  2, 12, 4, 1, 1, 1, 0.5f,  4),
        cache_case(64,  3, 24, 8, 1, 3, 1, 0.25f, 8),
        cache_case(64,  1, 40, 8, 4, 2, 1, 0.5f,  8),
        cache_case(300, 1, 16, 8, 2, 1, 1, 0.9f,  2), // fewer slots for the host than experts per token
        cache_case(300, 1, 70, 8, 8, 3, 1, 1.0f,  8),
        cache_case(16,  2, 12, 4, 2, 1, 2, 0.75f, 4),

        { "host map", test_host_map },
#ifdef __APPLE__
        map_slots_case(),
        map_slots_case(8*1024*1024),
#endif
        host_case(64,   8,  true),
        host_case(301,  5,  true),
        host_case(2048, 16, true),
        host_case(96,   3,  false),
    };

    int n_ok   = 0;
    int n_fail = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        ggml_backend_ptr backend(ggml_backend_dev_init(dev, nullptr));
        if (!backend) {
            printf("%s: failed to init, skipped\n", ggml_backend_dev_name(dev));
            continue;
        }

        auto tests = ops;
        const auto type = ggml_backend_dev_type(dev);
        if ((type == GGML_BACKEND_DEVICE_TYPE_GPU || type == GGML_BACKEND_DEVICE_TYPE_IGPU) &&
                ggml_backend_buft_get_max_size(ggml_backend_dev_buffer_type(dev)) == SIZE_MAX && copies_host_experts(dev)) {
            tests.push_back(borrow_case());
            tests.push_back(borrow_case(8*1024*1024));
            tests.push_back({ "large batches, host tier", [](ggml_backend_t, ggml_backend_dev_t dev, std::string & err) {
                return test_host_large(dev, err);
            } });
        }

        printf("%s (%s)\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));
        int n_skip = 0;
        for (const test_case & test : tests) {
            std::string err;
            switch (test.run(backend.get(), dev, err)) {
                case TEST_OK:
                    printf("  %s: OK\n", test.name.c_str());
                    n_ok++;
                    break;
                case TEST_FAIL:
                    printf("  %s: FAIL\n    %s\n", test.name.c_str(), err.c_str());
                    n_fail++;
                    break;
                case TEST_NOT_SUPPORTED:
                    n_skip++;
                    break;
            }
        }
        if (n_skip > 0) {
            printf("  %d of %d not supported\n", n_skip, (int) tests.size());
        }
    }

    llama_backend_free();
    printf("%d passed, %d failed\n", n_ok, n_fail);

    return n_fail == 0 ? 0 : 1;
}
