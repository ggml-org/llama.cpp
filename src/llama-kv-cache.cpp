#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>

#if defined(__linux__) || defined(__APPLE__)
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer,
               const char * mmap_dir,
    const layer_filter_cb & filter_mmap) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    // keep the K/V of the sparse attention layers in a file in mmap_dir, mapped to host memory
    // a no-alloc load picks the same layers, so --fit sees them in host memory and reserves the same graphs
    const char * file_dir = (other || mmap_dir == nullptr || mmap_dir[0] == '\0') ? nullptr : mmap_dir;
    ggml_context_ptr ctx_file;

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        const bool in_file = file_dir != nullptr && !is_indexer && name_tag[0] == '\0' &&
                             (filter_mmap == nullptr || filter_mmap(il));

        ggml_context * ctx = nullptr;
        if (in_file) {
            if (!ctx_file) {
                ggml_init_params params = {
                    /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                    /*.mem_buffer =*/ NULL,
                    /*.no_alloc   =*/ true,
                };
                ctx_file.reset(ggml_init(params));
            }
            ctx = ctx_file.get();
            kv_file_layers.insert(il);
        } else {
            ctx = ctx_for_buft(buft);
        }
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, model.layers[il].k_cache_s, model.layers[il].v_cache_s, k_stream, v_stream, });
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    if (ctx_file && no_alloc) {
        // no file: an empty buffer of the file's type, so the breakdown counts host memory and the graphs gather as in a real load
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            t->buffer = buf;
        }
        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
    } else if (ctx_file) {
#if !defined(__linux__) && !defined(__APPLE__)
        throw std::runtime_error("kv_offload_dir is only supported on Linux and macOS");
#else
        const size_t page = 4096;

        size_t size = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                size += GGML_PAD(ggml_nbytes(t), page);
            }
        }

        std::string path = std::string(file_dir) + "/llama-kv-XXXXXX";
        kv_file = std::make_unique<kv_file_map>();
        kv_file->fd = mkstemp(path.data());
        if (kv_file->fd < 0) {
            throw std::runtime_error("kv_offload_dir: cannot create " + path);
        }
        unlink(path.c_str());

        // sparse file: reads as zeros, uses no disk space until written
        if (ftruncate(kv_file->fd, size) != 0) {
            throw std::runtime_error("kv_offload_dir: ftruncate failed");
        }
        kv_file->addr = mmap(nullptr, size, PROT_READ | PROT_WRITE, MAP_SHARED, kv_file->fd, 0);
        if (kv_file->addr == MAP_FAILED) {
            kv_file->addr = nullptr;
            throw std::runtime_error("kv_offload_dir: mmap failed");
        }
        kv_file->size = size;

        // decode reads few rows per layer: no readahead
        madvise(kv_file->addr, size, MADV_RANDOM);

        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(kv_file->addr, size);

        size_t offs = 0;
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src == nullptr) {
                ggml_backend_tensor_alloc(buf, t, (char *) kv_file->addr + offs);
                offs += GGML_PAD(ggml_nbytes(t), page);
            }
        }
        for (ggml_tensor * t = ggml_get_first_tensor(ctx_file.get()); t; t = ggml_get_next_tensor(ctx_file.get(), t)) {
            if (t->view_src != nullptr) {
                ggml_backend_view_init(t);
            }
        }

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB (%zu layers, file-backed in %s)\n", __func__,
                "mmap", size/1024.0/1024.0, kv_file_layers.size(), file_dir);

        ctxs_bufs.bufs.emplace_back(std::move(ctx_file), ggml_backend_buffer_ptr(buf));
#endif
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for lightning indexer keys
        if (model.lid_k_hdmd() && hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            // the rotation runs with q/k/v on the device, not with a file-backed cache
            const auto buft = layer_in_file(layer.il) ? ggml_backend_dev_buffer_type(model.dev_layer(layer.il))
                                                      : ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
#if defined(__linux__) || defined(__APPLE__)
            if (kv_file && ggml_backend_buffer_get_base(buf.get()) == kv_file->addr) {
                // drop the pages: the file reads as zeros again and stays sparse, the mapping stays valid
                const bool ok = ftruncate(kv_file->fd, 0) == 0 && ftruncate(kv_file->fd, kv_file->size) == 0;
                GGML_ASSERT(ok && "kv_offload_dir: ftruncate failed");
                continue;
            }
#endif
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

uint32_t llama_kv_cache::n_layers_in_file() const {
    return kv_file_layers.size();
}

// the file is a CPU_Mapped buffer, which a KV cache uses for nothing else
static ggml_backend_buffer_type_t kv_file_buft() {
    static ggml_backend_buffer_type_t buft = [] {
        ggml_backend_buffer_t buf = ggml_backend_cpu_buffer_from_ptr(nullptr, 0);
        ggml_backend_buffer_type_t res = ggml_backend_buffer_get_type(buf);
        ggml_backend_buffer_free(buf);
        return res;
    }();
    return buft;
}

bool llama_kv_cache::tensor_in_file(const ggml_tensor * t) {
    const ggml_tensor * base = t->view_src ? t->view_src : t;
    return base->buffer != nullptr && ggml_backend_buffer_get_type(base->buffer) == kv_file_buft();
}

llama_kv_cache::kv_file_map::~kv_file_map() {
#if defined(__linux__) || defined(__APPLE__)
    if (addr) {
        munmap(addr, size);
    }
    if (fd >= 0) {
        close(fd);
    }
#endif
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        const uint32_t new_head = cells.seq_rm(seq_id, p0, p1);

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont, bool allow_swa_recycle) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                //  - the cell is shared by several sequences (e.g. after llama_memory_seq_cp in a unified cache):
                //    - mask SWA, the cell must be masked for all of its sequences
                bool can_use = cells.is_empty(idx);

                if (allow_swa_recycle && !can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask (never recycle masked cells in a full-size SWA cache)
                        if (!swa_keep_all && llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                } else if (allow_swa_recycle && !can_use && !swa_keep_all && n_swa > 0 && swa_type != LLAMA_SWA_TYPE_NONE) {
                    const llama_pos pos_cell = cells.pos_get(idx);
                    const auto &    seq_set  = cells.seq_get_all(idx);

                    // SWA mask
                    can_use = true;

                    for (uint32_t seq_id_cell = 0; seq_id_cell < LLAMA_MAX_SEQ; ++seq_id_cell) {
                        if (seq_set.test(seq_id_cell) &&
                            !llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = false;
                            break;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                // the cell can be shared by several sequences (see find_slot)
                const auto &    seq_set = cells.seq_get_all(idx);
                const llama_pos pos     = cells.pos_get(idx);

                for (uint32_t seq_id = 0; seq_id < LLAMA_MAX_SEQ; ++seq_id) {
                    if (seq_set.test(seq_id)) {
                        seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);
                    }
                }

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_k_scale(int32_t il) const {
    if (!ggml_needs_scale(type_k())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k_scale;
}

ggml_tensor * llama_kv_cache::get_v_scale(int32_t il) const {
    if (!ggml_needs_scale(type_v())) {
        return nullptr;
    }

    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].v_scale;
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

void llama_kv_cache::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, const slot_info & sinfo, uint32_t kpool, uint32_t n_kv) const {
    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    GGML_ASSERT(pool_idxs->ne[0] == kpool && tail_idxs->ne[0] == kpool);
    GGML_ASSERT(pool_mask->type == GGML_TYPE_F16);
    GGML_ASSERT(sinfo.idxs.size() == 1 && sinfo.idxs[0].size() == ubatch->n_tokens);

    const auto & cells = v_cells[0];

    const int64_t  n_tokens = ubatch->n_tokens;
    const int64_t  n_pool   = pool_idxs->ne[1];
    const uint32_t n_planes = hparams.n_pos_per_embd();
    GGML_ASSERT(pool_mask->ne[0] == n_pool && pool_pos->ne[0] == n_pool*n_planes && n_kv <= cells.size());

    // one pool per kpool consecutive tokens of each sequence of the ubatch, in sequence order
    // the order is the position, then the cell: the tokens of an image share their position with M-RoPE
    // sequences that share a prefix share its pools, a lone sequence has nothing to share
    std::vector<int32_t> idxs;
    std::vector<int32_t> first;
    std::map<std::vector<int32_t>, int32_t> pool_of;
    const bool dedup = ubatch->n_seqs_unq > 1;

    // the pool of each group of each sequence
    std::vector<std::vector<int32_t>> seq_pools(ubatch->n_seqs_unq);

    // the cells of each sequence in order, and the rank of each cell in its sequence
    std::vector<std::vector<int32_t>> order(ubatch->n_seqs_unq);
    std::vector<std::vector<int32_t>> rank (ubatch->n_seqs_unq);

    std::vector<std::pair<llama_pos, int32_t>> seq_cells;
    std::vector<int32_t> members(kpool);
    for (uint32_t s = 0; s < ubatch->n_seqs_unq; ++s) {
        const llama_seq_id seq_id = ubatch->seq_id_unq[s];

        seq_cells.clear();
        for (uint32_t j = 0; j < n_kv; ++j) {
            if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                seq_cells.emplace_back(cells.pos_get(j), (int32_t) j);
            }
        }
        if (!std::is_sorted(seq_cells.begin(), seq_cells.end())) {
            std::sort(seq_cells.begin(), seq_cells.end());
        }

        auto & ord = order[s];
        auto & rnk = rank[s];
        ord.resize(seq_cells.size());
        rnk.assign(n_kv, -1);
        for (size_t r = 0; r < seq_cells.size(); ++r) {
            ord[r] = seq_cells[r].second;
            rnk[ord[r]] = (int32_t) r;
        }

        for (int32_t g = 0; (size_t) (g + 1)*kpool <= ord.size(); ++g) {
            const auto beg = ord.begin() + g*kpool;
            const auto end = beg + kpool;
            int32_t k = (int32_t) first.size();
            if (dedup) {
                members.assign(beg, end);
                k = pool_of.try_emplace(members, k).first->second;
            }
            if (k == (int32_t) first.size()) {
                idxs.insert(idxs.end(), beg, end);
                first.push_back(*beg);
            }
            seq_pools[s].push_back(k);
        }
    }

    if ((int64_t) first.size() > n_pool) {
        GGML_ABORT("the ubatch has %zu pools, the graph has room for %lld", first.size(), (long long) n_pool);
    }

    // an unused pool is never picked, its score is -inf, but its members are still gathered: any cell does
    std::vector<int32_t> pool_idxs_data(kpool*n_pool, 0);
    std::copy(idxs.begin(), idxs.end(), pool_idxs_data.begin());

    // the pooled key is rotated at the position of its first member, the M-RoPE planes are t, y, x, t
    std::vector<int32_t> pool_pos_data(n_pool*n_planes, 0);
    for (size_t k = 0; k < first.size(); ++k) {
        const llama_pos t = cells.pos_get(first[k]);
        pool_pos_data[k] = t;
        if (n_planes == 4) {
            const auto & e = cells.ext_get(first[k]);
            pool_pos_data[1*n_pool + k] = e.y;
            pool_pos_data[2*n_pool + k] = e.x;
            pool_pos_data[3*n_pool + k] = t;
        }
    }

    std::vector<ggml_fp16_t> pool_mask_data(n_pool*n_tokens, ggml_fp32_to_fp16(-INFINITY));
    std::vector<int32_t>     tail_idxs_data(kpool*n_tokens, 0);

    const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
    for (int64_t i = 0; i < n_tokens; ++i) {
        // a token shared by several sequences has the same history in each, so its first one stands for all
        const llama_seq_id seq_id = ubatch->seq_id[i][0];
        const uint32_t     s      = ubatch->seq_idx[seq_id];
        const int32_t      r      = rank[s][sinfo.idxs[0][i]];
        GGML_ASSERT(r >= 0);
        const int32_t      group  = r/kpool;

        // the token sees the full pools of its sequence before its own
        for (int32_t g = 0; g < group; ++g) {
            pool_mask_data[i*n_pool + seq_pools[s][g]] = zero;
        }

        // the token's own pool, up to the token itself, the token's cell again for the members it does not have yet
        for (int32_t m = 0; m < (int32_t) kpool; ++m) {
            const int32_t rm = group*(int32_t) kpool + m;
            tail_idxs_data[i*kpool + m] = rm <= r ? order[s][rm] : (int32_t) sinfo.idxs[0][i];
        }
    }

    ggml_backend_tensor_set(pool_idxs, pool_idxs_data.data(), 0, ggml_nbytes(pool_idxs));
    ggml_backend_tensor_set(pool_pos,  pool_pos_data.data(),  0, ggml_nbytes(pool_pos));
    ggml_backend_tensor_set(pool_mask, pool_mask_data.data(), 0, ggml_nbytes(pool_mask));
    ggml_backend_tensor_set(tail_idxs, tail_idxs_data.data(), 0, ggml_nbytes(tail_idxs));
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    GGML_ASSERT(dst->type == GGML_TYPE_I32);
    const int64_t n_kv = dst->ne[0];
    std::vector<int32_t> data(n_kv * ubatch->n_tokens);
    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const auto & cells = v_cells.at(seq_to_stream.at(ubatch->seq_id[i][0]));
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(ubatch->pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    ggml_backend_tensor_set(dst, data.data(), 0, ggml_nbytes(dst));
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

void llama_kv_cache::get_cells_in_pos_range(
        llama_seq_id seq_id, llama_pos p0, llama_pos p1, uint32_t n_kv, std::vector<uint32_t> & res) const {
    res.clear();
    if (p0 >= p1) {
        return;
    }

    const auto & cells = v_cells.at(seq_to_stream[seq_id]);
    const uint32_t lim = std::min<uint32_t>(n_kv, cells.size());

    for (uint32_t c = 0; c < lim; ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= p0 && p < p1) {
            res.push_back(c);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += ggml_backend_buffer_get_size(buf.get());
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    // the cached K already carries the magnitude factor of its first RoPE, the shift must only rotate it
    // with ext_factor != 0 ggml multiplies by attn_factor*(1 + 0.1*log(1/freq_scale)), so cancel that part
    const float attn_factor = rp.ext_factor != 0.0f ? 1.0f/(1.0f + 0.1f*logf(1.0f/rp.freq_scale)) : 1.0f;

    if (!ggml_is_quantized(k->type) && !ggml_needs_scale(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    if (io.layout_only()) {
        io.write(&n_swa, sizeof(n_swa));
        io.write(&swa_type, sizeof(swa_type));
        state_write_data(io, { 0, {} });
        return;
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked (a full-size SWA cache writes every cell)
            if (add_cell && seq_id != -1 && !swa_keep_all) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

static bool checked_mul_size(uint64_t a, uint64_t b, size_t & out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    const uint64_t prod = a * b;
    if (prod > std::numeric_limits<size_t>::max()) {
        return false;
    }
    out = (size_t) prod;
    return true;
}

static size_t saturating_add_size(size_t a, size_t b) {
    return (b > std::numeric_limits<size_t>::max() - a) ? std::numeric_limits<size_t>::max() : (a + b);
}

static bool kv_convert_from_f32(
        ggml_type dst_type,
        const float * src,
        uint8_t * dst,
        int64_t n_cols,
        int64_t n_rows,
        bool prevalidated = false) {
    if (!src || !dst || n_cols <= 0 || n_rows <= 0) {
        return false;
    }

    size_t total_sz = 0;
    size_t total_f32_bytes = 0;
    if (!checked_mul_size((uint64_t) n_cols, (uint64_t) n_rows, total_sz) ||
        !checked_mul_size(total_sz, sizeof(float), total_f32_bytes) ||
        total_sz > (size_t) std::numeric_limits<int64_t>::max()) {
        return false;
    }
    const int64_t total = (int64_t) total_sz;
    if (!prevalidated) {
        for (int64_t i = 0; i < total; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
        }
    }

    if (dst_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, total_f32_bytes);
        return true;
    }

    if (dst_type == GGML_TYPE_F16) {
        auto * dst_f16 = reinterpret_cast<ggml_fp16_t *>(dst);
        ggml_fp32_to_fp16_row(src, dst_f16, total);
        if (!prevalidated) {
            for (int64_t i = 0; i < total; ++i) {
                if ((dst_f16[i] & 0x7C00u) == 0x7C00u) {
                    return false;
                }
            }
        }
        return true;
    }

    if (dst_type == GGML_TYPE_BF16) {
        auto * dst_bf16 = reinterpret_cast<ggml_bf16_t *>(dst);
        ggml_fp32_to_bf16_row(src, dst_bf16, total);
        if (!prevalidated) {
            for (int64_t i = 0; i < total; ++i) {
                if ((dst_bf16[i].bits & 0x7F80u) == 0x7F80u) {
                    return false;
                }
            }
        }
        return true;
    }

    const auto * traits = ggml_get_type_traits(dst_type);
    if (n_cols > (int64_t) std::numeric_limits<int>::max() ||
        !llama_memory_type_supports_f32_roundtrip(dst_type, (uint32_t) n_cols) ||
        !traits || !traits->from_float_ref || !traits->to_float || traits->blck_size <= 0 || (n_cols % traits->blck_size) != 0) {
        return false;
    }

    const size_t row_bytes = ggml_row_size(dst_type, n_cols);
    if (prevalidated) {
        for (int64_t r = 0; r < n_rows; ++r) {
            uint8_t * row_dst = dst + (size_t) r * row_bytes;
            traits->from_float_ref(src + (size_t) r * (size_t) n_cols, row_dst, n_cols);
        }
        return true;
    }
    std::vector<float> check_row((size_t) n_cols);
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row_src = src + (size_t) r * (size_t) n_cols;
        if (!llama_memory_validate_quant_f32_blocks(dst_type, row_src, n_cols)) {
            return false;
        }
        uint8_t * row_dst = dst + (size_t) r * row_bytes;
        traits->from_float_ref(row_src, row_dst, n_cols);
        if (!ggml_validate_row_data(dst_type, row_dst, row_bytes)) {
            return false;
        }
        traits->to_float(row_dst, check_row.data(), n_cols);
        for (int64_t c = 0; c < n_cols; ++c) {
            if (!std::isfinite(check_row[(size_t) c])) {
                return false;
            }
        }
    }
    return true;
}

static bool kv_convert_to_f32(ggml_type src_type, const uint8_t * src, float * dst, int64_t n_cols, int64_t n_rows) {
    if (n_cols <= 0 || n_rows <= 0) {
        return false;
    }

    const int64_t total = n_cols * n_rows;
    if (src_type == GGML_TYPE_F32) {
        std::memcpy(dst, src, (size_t) total * sizeof(float));
        return true;
    }

    if (src_type == GGML_TYPE_F16) {
        ggml_fp16_to_fp32_row(reinterpret_cast<const ggml_fp16_t *>(src), dst, total);
        return true;
    }

    if (src_type == GGML_TYPE_BF16) {
        ggml_bf16_to_fp32_row(reinterpret_cast<const ggml_bf16_t *>(src), dst, total);
        return true;
    }

    const auto * traits = ggml_get_type_traits(src_type);
    if (!traits || !traits->to_float || traits->blck_size <= 0 || (n_cols % traits->blck_size) != 0) {
        return false;
    }

    const size_t row_bytes = ggml_row_size(src_type, n_cols);
    for (int64_t r = 0; r < n_rows; ++r) {
        traits->to_float(src + (size_t) r * row_bytes, dst + (size_t) r * (size_t) n_cols, n_cols);
    }
    return true;
}

static bool kv_validate_f32_for_type(ggml_type dst_type, const float * src, int64_t n_cols, int64_t n_rows) {
    if (!src || n_cols <= 0 || n_rows <= 0) {
        return false;
    }
    size_t total_sz = 0;
    if (!checked_mul_size((uint64_t) n_cols, (uint64_t) n_rows, total_sz)) {
        return false;
    }
    if (dst_type == GGML_TYPE_F32) {
        for (size_t i = 0; i < total_sz; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
        }
        return true;
    }
    if (dst_type == GGML_TYPE_F16) {
        for (size_t i = 0; i < total_sz; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
            const ggml_fp16_t h = ggml_fp32_to_fp16(src[i]);
            if ((h & 0x7C00u) == 0x7C00u) {
                return false;
            }
        }
        return true;
    }
    if (dst_type == GGML_TYPE_BF16) {
        for (size_t i = 0; i < total_sz; ++i) {
            if (!std::isfinite(src[i])) {
                return false;
            }
            const ggml_bf16_t b = ggml_fp32_to_bf16(src[i]);
            if ((b.bits & 0x7F80u) == 0x7F80u) {
                return false;
            }
        }
        return true;
    }

    const auto * traits = ggml_get_type_traits(dst_type);
    if (n_cols > (int64_t) std::numeric_limits<int>::max() ||
        !llama_memory_type_supports_f32_roundtrip(dst_type, (uint32_t) n_cols) ||
        !traits || !traits->from_float_ref || !traits->to_float || traits->blck_size <= 0 || (n_cols % traits->blck_size) != 0) {
        return false;
    }
    const size_t row_bytes = ggml_row_size(dst_type, n_cols);
    std::vector<uint8_t> row_dst(row_bytes);
    std::vector<float> check_row((size_t) n_cols);
    for (int64_t r = 0; r < n_rows; ++r) {
        const float * row_src = src + (size_t) r * (size_t) n_cols;
        if (!llama_memory_validate_quant_f32_blocks(dst_type, row_src, n_cols)) {
            return false;
        }
        traits->from_float_ref(row_src, row_dst.data(), n_cols);
        if (!ggml_validate_row_data(dst_type, row_dst.data(), row_bytes)) {
            return false;
        }
        traits->to_float(row_dst.data(), check_row.data(), n_cols);
        for (int64_t c = 0; c < n_cols; ++c) {
            if (!std::isfinite(check_row[(size_t) c])) {
                return false;
            }
        }
    }
    return true;
}

static bool kv_type_supports_sparse_f32_roundtrip(ggml_type type, uint32_t n_cols) {
    return llama_memory_type_supports_f32_roundtrip(type, n_cols);
}

static bool kv_raw_type_supported(ggml_type type) {
    return type == GGML_TYPE_F16 || type == GGML_TYPE_BF16 || type == GGML_TYPE_Q8_0;
}

static bool kv_use_raw_k(const llama_kv_layer_view & lv, ggml_type k_type) {
    return lv.k_raw != nullptr && kv_raw_type_supported(lv.k_raw_type) && lv.k_raw_type == k_type;
}

static bool kv_use_raw_v(const llama_kv_layer_view & lv, ggml_type v_type, bool v_trans) {
    return !v_trans && lv.v_raw != nullptr && kv_raw_type_supported(lv.v_raw_type) && lv.v_raw_type == v_type;
}

static bool kv_validate_raw_buffer(ggml_type type, const void * data, size_t nbytes) {
    if (!data || nbytes == 0 || !kv_raw_type_supported(type)) {
        return false;
    }
    const size_t tsz = ggml_type_size(type);
    if (tsz == 0 || (nbytes % tsz) != 0) {
        return false;
    }
    const auto * p = static_cast<const uint8_t *>(data);
    if (type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
        const uint16_t exp_mask = (type == GGML_TYPE_F16) ? 0x7C00u : 0x7F80u;
        // SWAR lane test: adding the exponent LSB to (lane & exp_mask) sets bit 15 iff all exponent bits are 1 (Inf/NaN), without carrying across 16-bit lanes.
        const uint64_t mask64 = (type == GGML_TYPE_F16) ? 0x7C007C007C007C00ULL : 0x7F807F807F807F80ULL;
        const uint64_t lsb64  = (type == GGML_TYPE_F16) ? 0x0400040004000400ULL : 0x0080008000800080ULL;
        constexpr uint64_t hi64 = 0x8000800080008000ULL;

        size_t off = 0;
        for (; off + 32u <= nbytes; off += 32u) {
            uint64_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
            std::memcpy(&w0, p + off +  0u, 8u);
            std::memcpy(&w1, p + off +  8u, 8u);
            std::memcpy(&w2, p + off + 16u, 8u);
            std::memcpy(&w3, p + off + 24u, 8u);
            const uint64_t b0 = ((w0 & mask64) + lsb64) & hi64;
            const uint64_t b1 = ((w1 & mask64) + lsb64) & hi64;
            const uint64_t b2 = ((w2 & mask64) + lsb64) & hi64;
            const uint64_t b3 = ((w3 & mask64) + lsb64) & hi64;
            if ((b0 | b1 | b2 | b3) != 0ULL) {
                return false;
            }
        }
        for (; off < nbytes; off += 2u) {
            uint16_t bits = 0;
            std::memcpy(&bits, p + off, sizeof(bits));
            if ((bits & exp_mask) == exp_mask) {
                return false;
            }
        }
        return true;
    }
    // GGML_TYPE_Q8_0: any finite FP16 block delta guarantees finite decoded values.
    const size_t n_blocks = nbytes / tsz;
    for (size_t b = 0; b < n_blocks; ++b) {
        uint16_t d = 0;
        std::memcpy(&d, p + b * tsz, sizeof(d));
        if ((d & 0x7C00u) == 0x7C00u) {
            return false;
        }
    }
    return true;
}

bool llama_kv_cache::supports_sparse_kv() const {
    return supports_sparse_kv_ex(/*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

bool llama_kv_cache::get_kv_layer_types(
        uint32_t layer_idx,
        ggml_type * out_type_k,
        ggml_type * out_type_v,
        bool * out_v_trans) const {
    if (ctxs_bufs.no_alloc || !owns_layer(layer_idx)) {
        return false;
    }
    const auto & kv_l = layers[map_layer_ids.at((int32_t) layer_idx)];
    const bool is_mla = hparams.is_mla();
    if (kv_l.k_stream.empty() || !kv_l.k_stream[0]) {
        return false;
    }
    if (!is_mla && (kv_l.v_stream.empty() || !kv_l.v_stream[0])) {
        return false;
    }
    if (out_type_k) {
        *out_type_k = kv_l.k_stream[0]->type;
    }
    if (out_type_v) {
        *out_type_v = is_mla ? GGML_TYPE_COUNT : kv_l.v_stream[0]->type;
    }
    if (out_v_trans) {
        *out_v_trans = is_mla ? false : v_trans;
    }
    return true;
}

bool llama_kv_cache::supports_sparse_kv_ex(bool allow_mrope_1d, bool allow_ple_tok_hist) const {
    if (other != nullptr || layers.empty() || kv_file != nullptr || ctxs_bufs.no_alloc) {
        return false;
    }
    const bool is_mla = hparams.is_mla();
    if (!layers[0].k || (!is_mla && !layers[0].v)) {
        return false;
    }
    if (n_rot_k != 0 || n_rot_v != 0) {
        return false;
    }
    if (hparams.n_pos_per_embd() != 1 && !allow_mrope_1d) {
        return false;
    }
    if (has_cell_ext()) {
        if (hparams.ple_n_heads > 0 && !allow_ple_tok_hist) {
            return false;
        }
        if (hparams.n_pos_per_embd() > 1 && !allow_mrope_1d) {
            return false;
        }
    }
    if (!is_mla && v_trans && ggml_is_quantized(type_v())) {
        return false;
    }
    if (ggml_needs_scale(type_k()) || (!is_mla && ggml_needs_scale(type_v()))) {
        return false;
    }
    for (const auto & kv_l : layers) {
        const uint32_t il = kv_l.il;
        const uint32_t n_head_kv = hparams.n_head_kv(il);
        const uint32_t head_dim_k = hparams.n_embd_head_k(il);
        const uint32_t head_dim_v = hparams.n_embd_head_v(il);
        if (n_head_kv == 0 || head_dim_k == 0 || (!is_mla && head_dim_k != head_dim_v)) {
            return false;
        }
        const uint32_t n_embd_gqa = n_head_kv * head_dim_k;
        if (!kv_l.k || kv_l.k_stream.empty() || !kv_l.k_stream[0] || !kv_l.k_stream[0]->data) {
            return false;
        }
        if (!is_mla && (!kv_l.v || kv_l.v_stream.empty() || !kv_l.v_stream[0] || !kv_l.v_stream[0]->data)) {
            return false;
        }
        if (!kv_type_supports_sparse_f32_roundtrip(kv_l.k_stream[0]->type, n_embd_gqa) ||
            (!is_mla && !kv_type_supports_sparse_f32_roundtrip(kv_l.v_stream[0]->type, n_embd_gqa))) {
            return false;
        }
    }
    return true;
}

int32_t llama_kv_cache::validate_sparse_inject(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * req_layers,
        uint32_t n_layers) const {
    return validate_sparse_inject_ex(seq_id, pos_offset, n_tokens, req_layers, n_layers,
            nullptr, 0, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

int32_t llama_kv_cache::validate_sparse_inject_ex(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * req_layers,
        uint32_t n_layers,
        const llama_token * tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist) const {
    sparse_inject_validate_count.fetch_add(1u, std::memory_order_relaxed);
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist)) {
        LLAMA_LOG_ERROR("%s: KV cache configuration does not support sparse KV injection\n", __func__);
        return -1;
    }
    if (has_pending_ops()) {
        LLAMA_LOG_ERROR("%s: cannot inject sparse KV while deferred stream copy or RoPE shift is pending\n", __func__);
        return -1;
    }
    if (!is_valid_sparse_seq_id(seq_id)) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d (n_seq_max=%u)\n", __func__, seq_id, n_seq_max);
        return -1;
    }
    if (pos_offset < 0 || n_tokens == 0 || !req_layers) {
        LLAMA_LOG_ERROR("%s: invalid arguments (pos_offset=%d, n_tokens=%u)\n", __func__, pos_offset, n_tokens);
        return -1;
    }
    if ((int64_t) pos_offset + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        LLAMA_LOG_ERROR("%s: position range overflow\n", __func__);
        return -1;
    }
    if (hparams.ple_n_heads > 0) {
        if (!allow_ple_tok_hist || !tok_hist || n_tok_hist != n_tokens) {
            LLAMA_LOG_ERROR("%s: PLE model requires tok_hist with n_tok_hist == n_tokens (%u)\n", __func__, n_tokens);
            return -1;
        }
        for (uint32_t i = 0; i < n_tokens; ++i) {
            if (tok_hist[i] < 0) {
                LLAMA_LOG_ERROR("%s: invalid negative token id %d in tok_hist[%u]\n", __func__, tok_hist[i], i);
                return -1;
            }
        }
    } else if ((tok_hist != nullptr && n_tok_hist != n_tokens) ||
               (tok_hist == nullptr && n_tok_hist != 0)) {
        LLAMA_LOG_ERROR("%s: inconsistent tok_hist (%p) / n_tok_hist (%u) for n_tokens=%u\n",
                __func__, (const void *) tok_hist, n_tok_hist, n_tokens);
        return -1;
    }
    if (n_layers != layers.size()) {
        LLAMA_LOG_ERROR("%s: layer count mismatch (%u != %zu); sub-cache requires full layer coverage\n",
                __func__, n_layers, layers.size());
        return -1;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (n_tokens > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough KV cells (%u > %u)\n", __func__, n_tokens, cells.size());
        return -2;
    }

    // Check reclaimable capacity BEFORE seq_rm() so full-cache calls preserve existing seq_id state!
    const uint32_t free_cells = cells.size() - cells.get_used();
    uint32_t seq_exclusive_cells = 0;
    for (const auto & pc : cells.seq_pos_get(seq_id)) {
        if (cells.seq_count(pc.second) == 1) {
            ++seq_exclusive_cells;
        }
    }
    if ((uint64_t) n_tokens > (uint64_t) free_cells + (uint64_t) seq_exclusive_cells) {
        LLAMA_LOG_ERROR("%s: insufficient reclaimable KV cells for seq_id=%d (need %u, free=%u, exclusive=%u)\n",
                __func__, seq_id, n_tokens, free_cells, seq_exclusive_cells);
        return -2;
    }

    const bool is_mla = hparams.is_mla();
    constexpr size_t VAL_MIN_PARALLEL_BYTES = 4u * 1024u * 1024u;
    constexpr size_t VAL_CHUNK_BYTES        = 1u * 1024u * 1024u;
    constexpr size_t VAL_CHUNK_ELEMS        = VAL_CHUNK_BYTES / sizeof(float);

    struct kv_val_task {
        bool          is_raw;
        ggml_type     type;
        const void *  raw_ptr;
        size_t        raw_bytes;
        const float * f32_ptr;
        int64_t       n_cols;
        int64_t       n_rows;
        uint32_t      layer_idx;
        bool          is_v;
    };
    std::vector<kv_val_task> val_tasks;
    val_tasks.reserve((size_t) n_layers * (is_mla ? 1u : 2u));
    size_t total_val_bytes = 0u;

    auto enqueue_raw_val = [&](ggml_type type, const void * ptr, size_t nbytes, uint32_t il, bool is_v) -> bool {
        if (!ptr || nbytes == 0u || !kv_raw_type_supported(type)) {
            return false;
        }
        const size_t tsz = ggml_type_size(type);
        if (tsz == 0u || (nbytes % tsz) != 0u) {
            return false;
        }
        const size_t n_units         = nbytes / tsz;
        const size_t units_per_chunk = std::max<size_t>(1u, VAL_CHUNK_BYTES / tsz);
        const auto * base            = static_cast<const uint8_t *>(ptr);
        for (size_t u0 = 0u; u0 < n_units; u0 += units_per_chunk) {
            const size_t cnt = std::min(units_per_chunk, n_units - u0);
            val_tasks.push_back({ true, type, base + u0 * tsz, cnt * tsz, nullptr, 0, 0, il, is_v });
        }
        total_val_bytes = saturating_add_size(total_val_bytes, nbytes);
        return true;
    };

    auto enqueue_f32_val = [&](ggml_type type, const float * ptr, uint32_t n_cols, uint32_t n_rows, uint32_t il, bool is_v) -> bool {
        if (!ptr || n_cols == 0u || n_rows == 0u) {
            return false;
        }
        size_t total_elems = 0u;
        size_t f32_bytes   = 0u;
        if (!checked_mul_size(n_cols, n_rows, total_elems) ||
            !checked_mul_size(total_elems, sizeof(float), f32_bytes)) {
            return false;
        }
        if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
            for (size_t off = 0u; off < total_elems; off += VAL_CHUNK_ELEMS) {
                const size_t cnt = std::min(VAL_CHUNK_ELEMS, total_elems - off);
                val_tasks.push_back({ false, type, nullptr, 0u, ptr + off, (int64_t) cnt, 1, il, is_v });
            }
        } else {
            if (!kv_type_supports_sparse_f32_roundtrip(type, n_cols)) {
                return false;
            }
            const size_t row_f32_bytes = (size_t) n_cols * sizeof(float);
            const uint32_t rows_per_chunk = std::max<uint32_t>(
                    1u, (uint32_t) std::min<size_t>(n_rows, std::max<size_t>(1u, VAL_CHUNK_BYTES / std::max<size_t>(1u, row_f32_bytes))));
            for (uint32_t r0 = 0u; r0 < n_rows; r0 += rows_per_chunk) {
                const uint32_t r_cnt = std::min(rows_per_chunk, n_rows - r0);
                val_tasks.push_back({ false, type, nullptr, 0u, ptr + (size_t) r0 * n_cols, (int64_t) n_cols, (int64_t) r_cnt, il, is_v });
            }
        }
        total_val_bytes = saturating_add_size(total_val_bytes, f32_bytes);
        return true;
    };

    std::unordered_set<uint32_t> seen_layers;
    seen_layers.reserve(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        if ((!lv.k_f32 && !lv.k_raw) ||
            (is_mla ? (lv.v_f32 != nullptr || lv.v_raw != nullptr) : (!lv.v_f32 && !lv.v_raw))) {
            LLAMA_LOG_ERROR("%s: invalid K/V buffer for layer %u\n", __func__, lv.layer_idx);
            return -1;
        }
        auto it = map_layer_ids.find((int32_t) lv.layer_idx);
        if (it == map_layer_ids.end() || layers[it->second].il != lv.layer_idx) {
            LLAMA_LOG_ERROR("%s: layer %u is not a canonical KV owner in this KV cache\n", __func__, lv.layer_idx);
            return -1;
        }
        if (!seen_layers.insert(lv.layer_idx).second) {
            LLAMA_LOG_ERROR("%s: duplicate layer %u\n", __func__, lv.layer_idx);
            return -1;
        }
        const uint32_t il = lv.layer_idx;
        const uint32_t exp_n_head_kv = hparams.n_head_kv(il);
        const uint32_t exp_head_dim_k = hparams.n_embd_head_k(il);
        const uint32_t exp_head_dim_v = hparams.n_embd_head_v(il);
        if (lv.n_kv_heads != exp_n_head_kv || lv.head_dim != exp_head_dim_k || (!is_mla && exp_head_dim_k != exp_head_dim_v)) {
            LLAMA_LOG_ERROR("%s: layer %u geometry mismatch (got heads=%u dim=%u, expected heads=%u dim=%u/%u)\n",
                    __func__, il, lv.n_kv_heads, lv.head_dim, exp_n_head_kv, exp_head_dim_k, exp_head_dim_v);
            return -1;
        }
        const auto & kv_l = layers[it->second];
        if (!kv_l.k_stream[strm] || !kv_l.k_stream[strm]->data ||
            (!is_mla && (!kv_l.v_stream[strm] || !kv_l.v_stream[strm]->data))) {
            LLAMA_LOG_ERROR("%s: layer %u missing allocated K/V stream tensor\n", __func__, il);
            return -1;
        }
        const ggml_type k_type = kv_l.k_stream[strm]->type;
        const ggml_type v_type = is_mla ? GGML_TYPE_F32 : kv_l.v_stream[strm]->type;
        if (!is_mla && v_trans && ggml_is_quantized(v_type)) {
            LLAMA_LOG_ERROR("%s: transposed quantized V cache unsupported\n", __func__);
            return -1;
        }
        const bool use_raw_k = kv_use_raw_k(lv, k_type);
        const bool use_raw_v = !is_mla && kv_use_raw_v(lv, v_type, v_trans);
        if (!use_raw_k && !lv.k_f32) {
            LLAMA_LOG_ERROR("%s: layer %u raw K type mismatch or unsupported without k_f32 fallback\n", __func__, il);
            return -1;
        }
        if (!is_mla && !use_raw_v && !lv.v_f32) {
            LLAMA_LOG_ERROR("%s: layer %u raw V type mismatch/v_trans without v_f32 fallback\n", __func__, il);
            return -1;
        }
        const uint64_t n_embd_gqa64 = (uint64_t) lv.n_kv_heads * (uint64_t) lv.head_dim;
        if (n_embd_gqa64 == 0 || n_embd_gqa64 > std::numeric_limits<uint32_t>::max()) {
            LLAMA_LOG_ERROR("%s: layer %u n_embd_gqa overflow\n", __func__, il);
            return -1;
        }
        const uint32_t n_embd_gqa = (uint32_t) n_embd_gqa64;
        size_t k_stage_bytes = 0;
        size_t v_stage_bytes = 0;
        if (!checked_mul_size(n_tokens, ggml_row_size(k_type, n_embd_gqa), k_stage_bytes) ||
            (!is_mla && !checked_mul_size(n_tokens, v_trans ? ggml_type_size(v_type)
                                                            : ggml_row_size(v_type, n_embd_gqa),
                                          v_stage_bytes))) {
            LLAMA_LOG_ERROR("%s: layer %u staging byte size overflow\n", __func__, il);
            return -1;
        }
        if (use_raw_k) {
            if (!enqueue_raw_val(k_type, lv.k_raw, k_stage_bytes, il, false)) {
                LLAMA_LOG_ERROR("%s: non-finite raw K values for layer %u\n", __func__, il);
                return -1;
            }
        } else if (!enqueue_f32_val(k_type, lv.k_f32, n_embd_gqa, n_tokens, il, false)) {
            LLAMA_LOG_ERROR("%s: non-finite or out-of-range K values for layer %u\n", __func__, il);
            return -1;
        }
        if (!is_mla) {
            if (use_raw_v) {
                if (!enqueue_raw_val(v_type, lv.v_raw, v_stage_bytes, il, true)) {
                    LLAMA_LOG_ERROR("%s: non-finite raw V values for layer %u\n", __func__, il);
                    return -1;
                }
            } else if (!enqueue_f32_val(v_type, lv.v_f32, n_embd_gqa, n_tokens, il, true)) {
                LLAMA_LOG_ERROR("%s: non-finite or out-of-range V values for layer %u\n", __func__, il);
                return -1;
            }
        }
    }

    // Pre-validate K/V finiteness and target-type representability BEFORE seq_rm() so bad inputs never destroy pre-existing sequence state.
    size_t first_fail = 0u;
    const bool numeric_ok = llama_memory_parallel_for(
            val_tasks.size(),
            total_val_bytes,
            VAL_MIN_PARALLEL_BYTES,
            [&](size_t ti) -> bool {
                const auto & tk = val_tasks[ti];
                if (tk.is_raw) {
                    return kv_validate_raw_buffer(tk.type, tk.raw_ptr, tk.raw_bytes);
                }
                return kv_validate_f32_for_type(tk.type, tk.f32_ptr, tk.n_cols, tk.n_rows);
            },
            &first_fail);
    if (!numeric_ok) {
        const auto & tk = val_tasks[first_fail];
        const char * plane = tk.is_v ? "V" : "K";
        if (tk.is_raw) {
            LLAMA_LOG_ERROR("%s: non-finite raw %s values for layer %u\n", __func__, plane, tk.layer_idx);
        } else {
            LLAMA_LOG_ERROR("%s: non-finite or out-of-range %s values for layer %u\n", __func__, plane, tk.layer_idx);
        }
        return -1;
    }
    return 0;
}

static bool kv_pack_v_trans_slab(
        ggml_type v_type,
        const float * v_f32_run,
        uint32_t n_embd_gqa,
        uint32_t rlen,
        uint32_t j0,
        uint32_t j_count,
        uint8_t * dst_slab,
        size_t dst_row_stride,
        bool prevalidated = false) {
    if (ggml_is_quantized(v_type)) {
        return false;
    }
    const size_t v_el_bytes = ggml_type_size(v_type);
    const size_t row_bytes  = (size_t) rlen * v_el_bytes;
    if (dst_row_stride < row_bytes) {
        return false;
    }
    constexpr uint32_t TILE = 32u;
    float tile[TILE][TILE];
    for (uint32_t jb = 0; jb < j_count; jb += TILE) {
        const uint32_t j_lim = std::min(TILE, j_count - jb);
        for (uint32_t tb = 0; tb < rlen; tb += TILE) {
            const uint32_t t_lim = std::min(TILE, rlen - tb);
            for (uint32_t tt = 0; tt < t_lim; ++tt) {
                const float * src_row = v_f32_run + (size_t) (tb + tt) * n_embd_gqa + (j0 + jb);
                for (uint32_t jj = 0; jj < j_lim; ++jj) {
                    tile[jj][tt] = src_row[jj];
                }
            }
            for (uint32_t jj = 0; jj < j_lim; ++jj) {
                uint8_t * dst_row = dst_slab + (size_t) (jb + jj) * dst_row_stride + (size_t) tb * v_el_bytes;
                if (!kv_convert_from_f32(v_type, tile[jj], dst_row, t_lim, 1, prevalidated)) {
                    return false;
                }
            }
        }
    }
    return true;
}

int32_t llama_kv_cache::seq_inject_sparse_kv(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * req_layers,
        uint32_t n_layers) {
    return seq_inject_sparse_kv_ex(seq_id, pos_offset, n_tokens, req_layers, n_layers,
            nullptr, 0, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false, nullptr);
}

llama_kv_cache::~llama_kv_cache() noexcept {
    uploader.abort_and_sync();
    downloader.abort_and_sync();
    if (uploader.has_unconfirmed_dma() || downloader.has_unconfirmed_dma()) {
        release_device_buffers_for_unconfirmed_dma();
    }
}

void llama_kv_cache::release_device_buffers_for_unconfirmed_dma() noexcept {
    ctxs_bufs.release_all_buffers();
    if (kv_file) {
        (void) kv_file.release();
    }
}

bool llama_kv_cache::has_sparse_upload_pinned_ring(uint32_t layer_idx, llama_seq_id seq_id) const {
    if (!is_valid_sparse_seq_id(seq_id)) {
        return false;
    }
    auto it = map_layer_ids.find((int32_t) layer_idx);
    if (it == map_layer_ids.end()) {
        return false;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    ggml_tensor * k_tensor = layers[it->second].k_stream[strm];
    return uploader.has_pinned_ring_for(k_tensor);
}

bool llama_kv_cache::has_sparse_download_pinned_buf(uint32_t layer_idx, llama_seq_id seq_id) const {
    if (!is_valid_sparse_seq_id(seq_id)) {
        return false;
    }
    auto it = map_layer_ids.find((int32_t) layer_idx);
    if (it == map_layer_ids.end()) {
        return false;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    const ggml_tensor * k_tensor = layers[it->second].k_stream[strm];
    return downloader.has_pinned_buf_for(k_tensor);
}

size_t llama_kv_cache::sparse_download_buf_capacity(uint32_t layer_idx, llama_seq_id seq_id) const {
    if (!is_valid_sparse_seq_id(seq_id)) {
        return 0u;
    }
    auto it = map_layer_ids.find((int32_t) layer_idx);
    if (it == map_layer_ids.end()) {
        return 0u;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    const ggml_tensor * k_tensor = layers[it->second].k_stream[strm];
    return downloader.buf_capacity_for(k_tensor);
}

static bool kv_unpack_v_trans_slab(
        ggml_type v_type,
        const uint8_t * src_slab,
        size_t src_row_stride,
        uint32_t n_embd_gqa,
        uint32_t rlen,
        uint32_t j0,
        uint32_t j_count,
        float * v_f32_run) {
    if (ggml_is_quantized(v_type)) {
        return false;
    }
    const size_t v_el_bytes = ggml_type_size(v_type);
    const size_t row_bytes  = (size_t) rlen * v_el_bytes;
    if (src_row_stride < row_bytes) {
        return false;
    }
    constexpr uint32_t TILE = 32u;
    float tile[TILE][TILE];
    for (uint32_t jb = 0; jb < j_count; jb += TILE) {
        const uint32_t j_lim = std::min(TILE, j_count - jb);
        for (uint32_t tb = 0; tb < rlen; tb += TILE) {
            const uint32_t t_lim = std::min(TILE, rlen - tb);
            for (uint32_t jj = 0; jj < j_lim; ++jj) {
                const uint8_t * src_row = src_slab + (size_t) (jb + jj) * src_row_stride + (size_t) tb * v_el_bytes;
                if (!kv_convert_to_f32(v_type, src_row, tile[jj], t_lim, 1)) {
                    return false;
                }
            }
            for (uint32_t tt = 0; tt < t_lim; ++tt) {
                float * dst_row = v_f32_run + (size_t) (tb + tt) * n_embd_gqa + (j0 + jb);
                for (uint32_t jj = 0; jj < j_lim; ++jj) {
                    dst_row[jj] = tile[jj][tt];
                }
            }
        }
    }
    return true;
}

int32_t llama_kv_cache::reserve_sparse_kv_inject_scratch(
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const llama_kv_layer_view * req_layers,
        uint32_t n_layers,
        llama_pinned_upload_ring * ext_uploader) {
    if (!is_valid_sparse_seq_id(seq_id) || !req_layers || n_layers == 0u || n_tokens == 0u) {
        return -1;
    }
    const uint32_t strm     = seq_to_stream[seq_id];
    const uint32_t n_pos_pe = std::max<uint32_t>(1u, hparams.n_pos_per_embd());
    size_t pos_elems = 0u;
    if (!checked_mul_size(n_pos_pe, n_tokens, pos_elems)) {
        return -1;
    }
    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    const bool is_mla = hparams.is_mla();
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        auto it = map_layer_ids.find((int32_t) lv.layer_idx);
        if (it == map_layer_ids.end()) {
            return -1;
        }
        const auto & kv_l = layers[it->second];
        const uint64_t n_embd_gqa64 = (uint64_t) lv.n_kv_heads * (uint64_t) lv.head_dim;
        if (n_embd_gqa64 == 0u || n_embd_gqa64 > std::numeric_limits<uint32_t>::max()) {
            return -1;
        }
        const uint32_t n_embd_gqa = (uint32_t) n_embd_gqa64;
        ggml_tensor * k_tensor = kv_l.k_stream[strm];
        ggml_tensor * v_tensor = kv_l.v_stream[strm];
        if (!k_tensor || (!is_mla && !v_tensor)) {
            return -1;
        }
        const bool use_raw_k = kv_use_raw_k(lv, k_tensor->type);
        const bool use_raw_v = is_mla || kv_use_raw_v(lv, v_tensor->type, v_trans);
        if (!use_raw_k) {
            const size_t k_row_b = ggml_row_size(k_tensor->type, n_embd_gqa);
            if (!ring.prepare_tiled_upload(k_tensor, k_row_b, n_tokens)) {
                LLAMA_LOG_ERROR("%s: failed to prepare tiled K upload for layer %u\n", __func__, lv.layer_idx);
                return -1;
            }
        }
        if (!is_mla && !use_raw_v) {
            if (!v_trans) {
                const size_t v_row_b = ggml_row_size(v_tensor->type, n_embd_gqa);
                if (!ring.prepare_tiled_upload(v_tensor, v_row_b, n_tokens)) {
                    LLAMA_LOG_ERROR("%s: failed to prepare tiled V upload for layer %u\n", __func__, lv.layer_idx);
                    return -1;
                }
            } else {
                size_t row_b = 0;
                if (!checked_mul_size(n_tokens, ggml_type_size(v_tensor->type), row_b) ||
                    !ring.prepare_tiled_upload(v_tensor, row_b, n_embd_gqa)) {
                    LLAMA_LOG_ERROR("%s: failed to prepare tiled transposed V upload for layer %u\n", __func__, lv.layer_idx);
                    return -1;
                }
            }
        }
    }
    try {
        kv_inject_runs.reserve(n_tokens);
        kv_inject_pos.reserve(pos_elems);
        kv_inject_n_seq_id.reserve(n_tokens);
        kv_inject_seq_id.reserve(n_tokens);
        kv_inject_tok.reserve(n_tokens);
    } catch (...) {
        LLAMA_LOG_ERROR("%s: out of memory reserving KV injection scratch\n", __func__);
        return -1;
    }
    return 0;
}

int32_t llama_kv_cache::seq_inject_sparse_kv_ex(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * req_layers,
        uint32_t n_layers,
        const llama_token * tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        slot_info * out_sinfo,
        llama_pinned_upload_ring * ext_uploader,
        llama_inject_validation validation) {
    if (validation != llama_inject_validation::PREVALIDATED) {
        const int32_t vrc = validate_sparse_inject_ex(seq_id, pos_offset, n_tokens, req_layers, n_layers,
                tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist);
        if (vrc != 0) {
            return vrc;
        }
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];

    // Prepare pinned ring / bounded fallback staging & non-owning ubatch storage BEFORE mutating sequence state.
    if (reserve_sparse_kv_inject_scratch(seq_id, n_tokens, req_layers, n_layers, ext_uploader) != 0) {
        return -1;
    }

    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (!ext_uploader) {
        ring.reset_batch_stats();
    }

    const bool is_mla = hparams.is_mla();
    auto & runs = kv_inject_runs;
    runs.clear();

    const uint32_t n_pos_pe = std::max<uint32_t>(1u, hparams.n_pos_per_embd());
    kv_inject_pos.resize((size_t) n_pos_pe * n_tokens);
    kv_inject_n_seq_id.resize(n_tokens);
    kv_inject_seq_id.resize(n_tokens);
    if (tok_hist != nullptr) {
        kv_inject_tok.resize(n_tokens);
        std::memcpy(kv_inject_tok.data(), tok_hist, (size_t) n_tokens * sizeof(llama_token));
    }

    llama_seq_id seq_id_local = seq_id;
    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = 1u;
    ubatch.n_tokens     = n_tokens;
    ubatch.n_seq_tokens = n_tokens;
    ubatch.n_seqs       = 1u;
    ubatch.n_seqs_unq   = 1u;
    ubatch.n_pos        = n_pos_pe;
    ubatch.token        = tok_hist != nullptr ? kv_inject_tok.data() : nullptr;
    ubatch.pos          = kv_inject_pos.data();
    ubatch.n_seq_id     = kv_inject_n_seq_id.data();
    ubatch.seq_id       = kv_inject_seq_id.data();
    ubatch.seq_id_unq   = &seq_id_local;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_pos p = pos_offset + (llama_pos) i;
        for (uint32_t sec = 0; sec < n_pos_pe; ++sec) {
            ubatch.pos[(size_t) sec * n_tokens + i] = p;
        }
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i]   = &seq_id_local;
    }

    // Clear existing sequence state and allocate cells via find_slot() + apply_ubatch()
    seq_rm(seq_id, -1, -1);

    slot_info sinfo = find_slot(ubatch, false, /*allow_swa_recycle=*/false);
    if (sinfo.empty() || sinfo.n_stream() != 1 || sinfo.idxs[0].size() != n_tokens) {
        LLAMA_LOG_ERROR("%s: failed to allocate %u KV cells for seq_id=%d\n", __func__, n_tokens, seq_id);
        return -2;
    }

    apply_ubatch(sinfo, ubatch);

    bool committed = false;
    struct rollback_guard {
        llama_kv_cache           * self;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        uint32_t                   strm;
        const slot_info          & sinfo;
        bool                     & committed;
        ~rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                try {
                    self->state_clear(seq_id, strm, sinfo);
                } catch (...) {
                }
            }
        }
    } guard { this, &ring, seq_id, strm, sinfo, committed };

    {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    const uint32_t kv_size = cells.size();
    constexpr size_t TILE_PAR_MIN_BYTES   = 1u * 1024u * 1024u;
    constexpr size_t TILE_PAR_SLICE_BYTES = 512u * 1024u;

    auto upload_f32_rows = [&](ggml_tensor * dst_tensor, const float * src_f32, uint32_t n_embd_gqa,
                               const idx_cell_run & r, const char * plane_name, uint32_t il) -> bool {
        const uint32_t  rlen      = r.cell_to - r.cell_from;
        const size_t    row_bytes = ggml_row_size(dst_tensor->type, n_embd_gqa);
        const size_t    dst_off   = (size_t) r.cell_from * row_bytes;
        const float *   run_src   = src_f32 + (size_t) r.tok_off * n_embd_gqa;
        const ggml_type dst_type  = dst_tensor->type;

        const bool ok = ring.upload_1d_tiled(
                dst_tensor,
                dst_off,
                row_bytes,
                rlen,
                [&](uint8_t * tile_dst, size_t row_start, size_t row_count) -> bool {
                    const size_t tile_bytes     = row_count * row_bytes;
                    const size_t rows_per_slice = std::max<size_t>(1u, TILE_PAR_SLICE_BYTES / std::max<size_t>(1u, row_bytes));
                    const size_t n_slices       = (row_count + rows_per_slice - 1u) / rows_per_slice;
                    return llama_memory_parallel_for(
                            n_slices,
                            tile_bytes,
                            TILE_PAR_MIN_BYTES,
                            [&](size_t si) -> bool {
                                const size_t lr0 = si * rows_per_slice;
                                const size_t lrc = std::min(rows_per_slice, row_count - lr0);
                                return kv_convert_from_f32(
                                        dst_type,
                                        run_src + (row_start + lr0) * (size_t) n_embd_gqa,
                                        tile_dst + lr0 * row_bytes,
                                        n_embd_gqa,
                                        (int64_t) lrc,
                                        /*prevalidated=*/true);
                            },
                            nullptr,
                            TILE_PAR_SLICE_BYTES);
                });
        if (!ok) {
            LLAMA_LOG_ERROR("%s: failed to convert/validate %s values for layer %u\n", __func__, plane_name, il);
        }
        return ok;
    };

    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        const uint32_t il = lv.layer_idx;
        const auto & kv_l = layers[map_layer_ids.at((int32_t) il)];
        const uint32_t n_embd_gqa = lv.n_kv_heads * lv.head_dim;

        ggml_tensor * k_tensor = kv_l.k_stream[strm];
        ggml_tensor * v_tensor = kv_l.v_stream[strm];

        const size_t k_row_bytes = ggml_row_size(k_tensor->type, n_embd_gqa);
        if (kv_use_raw_k(lv, k_tensor->type)) {
            const auto * k_src = static_cast<const uint8_t *>(lv.k_raw);
            for (const auto & r : runs) {
                const uint32_t rlen = r.cell_to - r.cell_from;
                ring.upload_1d(k_tensor, k_src + (size_t) r.tok_off * k_row_bytes,
                        (size_t) r.cell_from * k_row_bytes, (size_t) rlen * k_row_bytes);
            }
        } else {
            for (const auto & r : runs) {
                if (!upload_f32_rows(k_tensor, lv.k_f32, n_embd_gqa, r, "K", il)) {
                    return -1;
                }
            }
        }

        if (!is_mla) {
            if (!v_trans) {
                const size_t v_row_bytes = ggml_row_size(v_tensor->type, n_embd_gqa);
                if (kv_use_raw_v(lv, v_tensor->type, v_trans)) {
                    const auto * v_src = static_cast<const uint8_t *>(lv.v_raw);
                    for (const auto & r : runs) {
                        const uint32_t rlen = r.cell_to - r.cell_from;
                        ring.upload_1d(v_tensor, v_src + (size_t) r.tok_off * v_row_bytes,
                                (size_t) r.cell_from * v_row_bytes, (size_t) rlen * v_row_bytes);
                    }
                } else {
                    for (const auto & r : runs) {
                        if (!upload_f32_rows(v_tensor, lv.v_f32, n_embd_gqa, r, "V", il)) {
                            return -1;
                        }
                    }
                }
            } else {
                const size_t v_el_bytes    = ggml_type_size(v_tensor->type);
                const size_t stride_tensor = (size_t) kv_size * v_el_bytes;
                const ggml_type v_type     = v_tensor->type;
                for (const auto & r : runs) {
                    const uint32_t rlen      = r.cell_to - r.cell_from;
                    const size_t   row_bytes = (size_t) rlen * v_el_bytes;
                    const float *  v_run_src = lv.v_f32 + (size_t) r.tok_off * n_embd_gqa;

                    // Transpose & convert directly in parallel into bounded pinned 2D upload tiles (or direct CPU tensor storage).
                    const bool ok = ring.upload_2d_tiled(
                            v_tensor,
                            (size_t) r.cell_from * v_el_bytes,
                            row_bytes,
                            n_embd_gqa,
                            stride_tensor,
                            [&](uint8_t * tile_dst, size_t tile_stride, size_t j_start, size_t j_count) -> bool {
                                const size_t tile_bytes      = j_count * row_bytes;
                                const size_t j_per_slice     = std::max<size_t>(1u, TILE_PAR_SLICE_BYTES / std::max<size_t>(1u, row_bytes));
                                const size_t n_slices        = (j_count + j_per_slice - 1u) / j_per_slice;
                                return llama_memory_parallel_for(
                                        n_slices,
                                        tile_bytes,
                                        TILE_PAR_MIN_BYTES,
                                        [&](size_t si) -> bool {
                                            const size_t lj0 = si * j_per_slice;
                                            const size_t ljc = std::min(j_per_slice, j_count - lj0);
                                            return kv_pack_v_trans_slab(
                                                    v_type,
                                                    v_run_src,
                                                    n_embd_gqa,
                                                    rlen,
                                                    (uint32_t) (j_start + lj0),
                                                    (uint32_t) ljc,
                                                    tile_dst + lj0 * tile_stride,
                                                    tile_stride,
                                                    /*prevalidated=*/true);
                                        },
                                        nullptr,
                                        TILE_PAR_SLICE_BYTES);
                            });
                    if (!ok) {
                        LLAMA_LOG_ERROR("%s: failed to convert/validate transposed V values for layer %u\n", __func__, il);
                        return -1;
                    }
                }
            }
        }
    }

    if (!ext_uploader) {
        ring.finish();
    }

    if (out_sinfo) {
        *out_sinfo = std::move(sinfo);
    }
    committed = true;
    return 0;
}

int32_t llama_kv_cache::validate_sparse_extract(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * req_layers,
        uint32_t n_layers,
        std::vector<uint32_t> * out_pos_cells) const {
    return validate_sparse_extract_ex(seq_id, pos_start, n_tokens, req_layers, n_layers,
            nullptr, 0, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false, out_pos_cells);
}

int32_t llama_kv_cache::validate_sparse_extract_ex(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * req_layers,
        uint32_t n_layers,
        llama_token * out_tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        std::vector<uint32_t> * out_pos_cells,
        std::vector<llama_memory_byte_range> * out_dst_ranges) const {
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist)) {
        LLAMA_LOG_ERROR("%s: KV cache configuration does not support sparse KV extraction\n", __func__);
        return -1;
    }
    if (has_pending_ops()) {
        LLAMA_LOG_ERROR("%s: cannot extract sparse KV while deferred stream copy or RoPE shift is pending\n", __func__);
        return -1;
    }
    if (!is_valid_sparse_seq_id(seq_id)) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d (n_seq_max=%u)\n", __func__, seq_id, n_seq_max);
        return -1;
    }
    if (pos_start < 0 || n_tokens == 0) {
        LLAMA_LOG_ERROR("%s: invalid arguments\n", __func__);
        return -1;
    }
    if ((req_layers == nullptr && n_layers != 0) || (req_layers != nullptr && n_layers == 0)) {
        LLAMA_LOG_ERROR("%s: inconsistent layers pointer and count\n", __func__);
        return -1;
    }
    if ((out_tok_hist != nullptr && n_tok_hist != n_tokens) ||
        (out_tok_hist == nullptr && n_tok_hist != 0)) {
        LLAMA_LOG_ERROR("%s: inconsistent tok_hist output pointer and count\n", __func__);
        return -1;
    }
    if (n_layers == 0 && out_tok_hist == nullptr) {
        LLAMA_LOG_ERROR("%s: nothing requested to extract\n", __func__);
        return -1;
    }
    if ((int64_t) pos_start + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        LLAMA_LOG_ERROR("%s: position range overflow\n", __func__);
        return -1;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (n_tokens > cells.size()) {
        LLAMA_LOG_ERROR("%s: requested tokens exceed KV cache capacity (%u > %u)\n",
                __func__, n_tokens, cells.size());
        return -1;
    }

    // Validate all requested layers & disjoint writable output intervals before mutating any caller buffer.
    const bool is_mla = hparams.is_mla();
    std::vector<llama_memory_byte_range> local_ranges;
    auto & dst_ranges = out_dst_ranges ? *out_dst_ranges : local_ranges;
    if (!out_dst_ranges) {
        dst_ranges.reserve(std::min<size_t>(n_layers, 256u) * 2u + (out_tok_hist ? 1u : 0u));
    }
    if (out_tok_hist != nullptr) {
        size_t tok_bytes = 0u;
        if (!checked_mul_size(n_tokens, sizeof(llama_token), tok_bytes) ||
            !llama_memory_append_writable_range(dst_ranges, out_tok_hist, tok_bytes)) {
            LLAMA_LOG_ERROR("%s: tok_hist output range invalid or overflows\n", __func__);
            return -1;
        }
    }
    std::unordered_set<uint32_t> seen_layers;
    seen_layers.reserve(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        if (!lv.k_f32 || (is_mla ? (lv.v_f32 != nullptr) : (!lv.v_f32))) {
            return -1;
        }
        auto it = map_layer_ids.find((int32_t) lv.layer_idx);
        if (it == map_layer_ids.end() || layers[it->second].il != lv.layer_idx) {
            return -1;
        }
        if (!seen_layers.insert(lv.layer_idx).second) {
            return -1;
        }
        const uint32_t il = lv.layer_idx;
        if (lv.n_kv_heads != hparams.n_head_kv(il) ||
            lv.head_dim != hparams.n_embd_head_k(il) ||
            (!is_mla && lv.head_dim != hparams.n_embd_head_v(il))) {
            return -1;
        }
        const auto & kv_l = layers[it->second];
        ggml_tensor * k_tensor = kv_l.k_stream[strm];
        ggml_tensor * v_tensor = kv_l.v_stream[strm];
        if (!k_tensor || !k_tensor->data || (!is_mla && (!v_tensor || !v_tensor->data))) {
            return -1;
        }
        if (!is_mla && v_trans && ggml_is_quantized(v_tensor->type)) {
            return -1;
        }
        const uint64_t n_embd_gqa64 = (uint64_t) lv.n_kv_heads * (uint64_t) lv.head_dim;
        if (n_embd_gqa64 == 0u || n_embd_gqa64 > std::numeric_limits<uint32_t>::max()) {
            return -1;
        }
        const uint32_t n_embd_gqa = (uint32_t) n_embd_gqa64;
        size_t tmp_bytes = 0;
        size_t f32_elems = 0;
        size_t f32_bytes = 0;
        if (!checked_mul_size(n_tokens, ggml_row_size(k_tensor->type, n_embd_gqa), tmp_bytes) ||
            (!is_mla && !checked_mul_size(n_tokens, v_trans ? ggml_type_size(v_tensor->type)
                                                            : ggml_row_size(v_tensor->type, n_embd_gqa),
                                          tmp_bytes)) ||
            !checked_mul_size(n_tokens, n_embd_gqa, f32_elems) ||
            !checked_mul_size(f32_elems, sizeof(float), f32_bytes)) {
            return -1;
        }
        if (!llama_memory_append_writable_range(dst_ranges, lv.k_f32, f32_bytes) ||
            (!is_mla && !llama_memory_append_writable_range(dst_ranges, lv.v_f32, f32_bytes))) {
            LLAMA_LOG_ERROR("%s: layer %u output range invalid or overflows\n", __func__, il);
            return -1;
        }
    }
    if (!out_dst_ranges && !llama_memory_ranges_pairwise_disjoint(dst_ranges)) {
        LLAMA_LOG_ERROR("%s: overlapping caller output buffers are unsupported\n", __func__);
        return -1;
    }

    // Map each position in [pos_start, pos_start + n_tokens) to its cell index
    std::vector<uint32_t> pos_cells(n_tokens, UINT32_MAX);
    uint32_t found = 0;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= pos_start && p < pos_start + (llama_pos) n_tokens) {
            const uint32_t rel = (uint32_t) (p - pos_start);
            if (pos_cells[rel] != UINT32_MAX) {
                LLAMA_LOG_ERROR("%s: duplicate cell for seq_id=%d pos=%d\n", __func__, seq_id, p);
                return -1;
            }
            pos_cells[rel] = c;
            ++found;
        }
    }
    if (found != n_tokens) {
        LLAMA_LOG_ERROR("%s: missing KV positions for seq_id=%d (found %u of %u in [%d, %d))\n",
                __func__, seq_id, found, n_tokens, pos_start, pos_start + (llama_pos) n_tokens);
        return -1;
    }

    if (out_pos_cells) {
        *out_pos_cells = std::move(pos_cells);
    }
    return 0;
}

int32_t llama_kv_cache::seq_extract_sparse_kv(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * req_layers,
        uint32_t n_layers) const {
    return seq_extract_sparse_kv_ex(seq_id, pos_start, n_tokens, req_layers, n_layers,
            nullptr, 0, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

int32_t llama_kv_cache::seq_extract_sparse_kv_ex(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * req_layers,
        uint32_t n_layers,
        llama_token * out_tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        llama_pinned_download_ring * ext_downloader) const {
    std::vector<uint32_t> pos_cells;
    const int32_t vrc = validate_sparse_extract_ex(seq_id, pos_start, n_tokens, req_layers, n_layers,
            out_tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist, &pos_cells);
    if (vrc != 0) {
        return vrc;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];

    struct cell_run {
        uint32_t cell_from;
        uint32_t cell_to;
        uint32_t tok_off;
    };
    std::vector<cell_run> runs;
    if (n_layers > 0) {
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && pos_cells[i1] == pos_cells[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({pos_cells[i0], pos_cells[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    llama_pinned_download_ring & dl = ext_downloader ? *ext_downloader : downloader;
    if (!ext_downloader) {
        dl.reset_batch_stats();
    }

    bool committed = false;
    struct dl_guard {
        llama_pinned_download_ring * dl;
        bool own;
        bool & committed;
        ~dl_guard() noexcept {
            if (own && !committed) {
                dl->abort_and_sync();
            }
        }
    } guard { &dl, !ext_downloader, committed };

    const uint32_t kv_size = cells.size();
    if (!ext_downloader && n_layers > 0u) {
        size_t total_hint_bytes = 0u;
        for (uint32_t i = 0; i < n_layers; ++i) {
            const auto & lv   = req_layers[i];
            const auto & kv_l = layers[map_layer_ids.at((int32_t) lv.layer_idx)];
            const uint32_t n_embd_gqa = lv.n_kv_heads * lv.head_dim;
            size_t k_bytes = 0u;
            if (!checked_mul_size(n_tokens, ggml_row_size(kv_l.k_stream[strm]->type, n_embd_gqa), k_bytes)) {
                total_hint_bytes = llama_pinned_download_ring::MAX_BUF_BYTES;
                break;
            }
            total_hint_bytes = saturating_add_size(total_hint_bytes, k_bytes);
            if (!hparams.is_mla()) {
                size_t v_bytes = 0u;
                if (v_trans) {
                    size_t v_row_b = 0u;
                    if (!checked_mul_size(n_tokens, ggml_type_size(kv_l.v_stream[strm]->type), v_row_b) ||
                        !checked_mul_size(n_embd_gqa, v_row_b, v_bytes)) {
                        total_hint_bytes = llama_pinned_download_ring::MAX_BUF_BYTES;
                        break;
                    }
                } else if (!checked_mul_size(n_tokens, ggml_row_size(kv_l.v_stream[strm]->type, n_embd_gqa), v_bytes)) {
                    total_hint_bytes = llama_pinned_download_ring::MAX_BUF_BYTES;
                    break;
                }
                total_hint_bytes = saturating_add_size(total_hint_bytes, v_bytes);
            }
            if (total_hint_bytes >= llama_pinned_download_ring::MAX_BUF_BYTES) {
                break;
            }
        }
        if (total_hint_bytes > llama_pinned_download_ring::DEFAULT_BUF_BYTES) {
            const auto & kv_l0 = layers[map_layer_ids.at((int32_t) req_layers[0].layer_idx)];
            bool reserve_cb_err = false;
            dl.reserve_for_tensor(kv_l0.k_stream[strm], total_hint_bytes, &reserve_cb_err);
            if (reserve_cb_err) {
                return -1;
            }
        }
    }

    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        const uint32_t il = lv.layer_idx;
        const auto & kv_l = layers[map_layer_ids.at((int32_t) il)];
        ggml_tensor * k_tensor = kv_l.k_stream[strm];
        ggml_tensor * v_tensor = kv_l.v_stream[strm];

        const uint32_t n_embd_gqa = lv.n_kv_heads * lv.head_dim;
        const size_t k_row_bytes = ggml_row_size(k_tensor->type, n_embd_gqa);
        const ggml_type kt = k_tensor->type;
        for (const auto & r : runs) {
            const uint32_t rlen = r.cell_to - r.cell_from;
            float * k_dst = lv.k_f32 + (size_t) r.tok_off * n_embd_gqa;
            if (!dl.download_1d_tiled(
                    k_tensor,
                    (size_t) r.cell_from * k_row_bytes,
                    k_row_bytes,
                    rlen,
                    [kt, k_dst, n_embd_gqa](const uint8_t * tile_src, size_t row_start, size_t row_count) -> bool {
                        return kv_convert_to_f32(kt, tile_src, k_dst + row_start * (size_t) n_embd_gqa, n_embd_gqa, (int64_t) row_count);
                    })) {
                return -1;
            }
        }

        if (!hparams.is_mla()) {
            const ggml_type vt = v_tensor->type;
            if (!v_trans) {
                const size_t v_row_bytes = ggml_row_size(vt, n_embd_gqa);
                for (const auto & r : runs) {
                    const uint32_t rlen = r.cell_to - r.cell_from;
                    float * v_dst = lv.v_f32 + (size_t) r.tok_off * n_embd_gqa;
                    if (!dl.download_1d_tiled(
                            v_tensor,
                            (size_t) r.cell_from * v_row_bytes,
                            v_row_bytes,
                            rlen,
                            [vt, v_dst, n_embd_gqa](const uint8_t * tile_src, size_t row_start, size_t row_count) -> bool {
                                return kv_convert_to_f32(vt, tile_src, v_dst + row_start * (size_t) n_embd_gqa, n_embd_gqa, (int64_t) row_count);
                            })) {
                        return -1;
                    }
                }
            } else {
                const size_t v_el_bytes    = ggml_type_size(vt);
                const size_t stride_tensor = (size_t) kv_size * v_el_bytes;
                for (const auto & r : runs) {
                    const uint32_t rlen      = r.cell_to - r.cell_from;
                    const size_t   row_bytes = (size_t) rlen * v_el_bytes;
                    float * v_run_dst        = lv.v_f32 + (size_t) r.tok_off * n_embd_gqa;
                    if (!dl.download_2d_tiled(
                            v_tensor,
                            (size_t) r.cell_from * v_el_bytes,
                            row_bytes,
                            n_embd_gqa,
                            stride_tensor,
                            [vt, v_run_dst, n_embd_gqa, rlen](const uint8_t * tile_src, size_t src_stride, size_t j_start, size_t j_count) -> bool {
                                return kv_unpack_v_trans_slab(
                                        vt, tile_src, src_stride, n_embd_gqa, rlen,
                                        (uint32_t) j_start, (uint32_t) j_count, v_run_dst);
                            })) {
                        return -1;
                    }
                }
            }
        }
    }

    if (!ext_downloader) {
        if (!dl.finish()) {
            return -1;
        }
    }

    if (out_tok_hist != nullptr) {
        for (uint32_t i = 0; i < n_tokens; ++i) {
            out_tok_hist[i] = cells.ext_get(pos_cells[i]).tok;
        }
    }

    committed = true;
    return 0;
}

bool llama_kv_cache::supports_sparse_idx(uint32_t idx_dim, uint32_t kpool) const {
    if (other != nullptr || layers.empty() || kv_file != nullptr || ctxs_bufs.no_alloc) {
        return false;
    }
    if (idx_dim == 0 || kpool == 0) {
        return false;
    }
    if (n_rot_k != 0 || n_rot_v != 0) {
        return false;
    }
    if (hparams.indexer_kpool != kpool || hparams.indexer_kpool_row != 2 || hparams.indexer_head_size != idx_dim) {
        return false;
    }
    if (!layers[0].k || ggml_needs_scale(layers[0].k->type)) {
        return false;
    }
    for (const auto & kv_l : layers) {
        if (!kv_l.k || kv_l.k_stream.empty() || !kv_l.k_stream[0] || !kv_l.k_stream[0]->data) {
            return false;
        }
        if (kv_l.k_stream[0]->ne[0] != (int64_t) (2u * idx_dim)) {
            return false;
        }
        if (!kv_type_supports_sparse_f32_roundtrip(kv_l.k_stream[0]->type, idx_dim)) {
            return false;
        }
        if (ggml_row_size(kv_l.k_stream[0]->type, 2u * idx_dim) != 2u * ggml_row_size(kv_l.k_stream[0]->type, idx_dim)) {
            return false;
        }
    }
    return true;
}

int32_t llama_kv_cache::validate_sparse_idx_inject(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_idx_layer_view * req_layers,
        uint32_t n_layers,
        uint32_t exp_idx_dim,
        uint32_t exp_kpool,
        bool * out_all_pooled) const {
    sparse_idx_inject_validate_count.fetch_add(1u, std::memory_order_relaxed);
    if (!supports_sparse_idx(exp_idx_dim, exp_kpool)) {
        LLAMA_LOG_ERROR("%s: indexer cache configuration does not support sparse idx injection\n", __func__);
        return -1;
    }
    if (has_pending_ops()) {
        LLAMA_LOG_ERROR("%s: cannot inject sparse idx while deferred ops are pending\n", __func__);
        return -1;
    }
    if (!is_valid_sparse_seq_id(seq_id)) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d\n", __func__, seq_id);
        return -1;
    }
    if (pos_offset < 0 || n_tokens == 0 || !req_layers) {
        LLAMA_LOG_ERROR("%s: invalid arguments (pos_offset=%d, n_tokens=%u)\n", __func__, pos_offset, n_tokens);
        return -1;
    }
    if ((int64_t) pos_offset + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        LLAMA_LOG_ERROR("%s: position range overflow\n", __func__);
        return -1;
    }
    if (n_layers != layers.size()) {
        LLAMA_LOG_ERROR("%s: idx layer count mismatch (%u != %zu)\n", __func__, n_layers, layers.size());
        return -1;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (n_tokens > cells.size()) {
        return -2;
    }
    const uint32_t free_cells = cells.size() - cells.get_used();
    uint32_t seq_exclusive_cells = 0;
    for (const auto & pc : cells.seq_pos_get(seq_id)) {
        if (cells.seq_count(pc.second) == 1) {
            ++seq_exclusive_cells;
        }
    }
    if ((uint64_t) n_tokens > (uint64_t) free_cells + (uint64_t) seq_exclusive_cells) {
        return -2;
    }

    const uint32_t exp_n_pool = n_tokens / exp_kpool;
    bool any_pooled   = false;
    bool any_unpooled = false;

    constexpr size_t VAL_MIN_PARALLEL_BYTES = 4u * 1024u * 1024u;
    constexpr size_t VAL_CHUNK_BYTES        = 1u * 1024u * 1024u;
    constexpr size_t VAL_CHUNK_ELEMS        = VAL_CHUNK_BYTES / sizeof(float);

    struct idx_val_task {
        ggml_type     type;
        const float * f32_ptr;
        int64_t       n_cols;
        int64_t       n_rows;
        uint32_t      layer_idx;
        const char *  field_name;
    };
    std::vector<idx_val_task> val_tasks;
    val_tasks.reserve((size_t) n_layers * 2u);
    size_t total_val_bytes = 0u;

    auto enqueue_idx_val = [&](ggml_type type, const float * ptr, uint32_t n_cols, uint32_t n_rows, uint32_t il, const char * field_name) -> bool {
        if (!ptr || n_cols == 0u || n_rows == 0u) {
            return false;
        }
        size_t total_elems = 0u;
        size_t f32_bytes   = 0u;
        if (!checked_mul_size(n_cols, n_rows, total_elems) ||
            !checked_mul_size(total_elems, sizeof(float), f32_bytes)) {
            return false;
        }
        if (type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16) {
            for (size_t off = 0u; off < total_elems; off += VAL_CHUNK_ELEMS) {
                const size_t cnt = std::min(VAL_CHUNK_ELEMS, total_elems - off);
                val_tasks.push_back({ type, ptr + off, (int64_t) cnt, 1, il, field_name });
            }
        } else {
            if (!kv_type_supports_sparse_f32_roundtrip(type, n_cols)) {
                return false;
            }
            const size_t row_f32_bytes = (size_t) n_cols * sizeof(float);
            const uint32_t rows_per_chunk = std::max<uint32_t>(
                    1u, (uint32_t) std::min<size_t>(n_rows, std::max<size_t>(1u, VAL_CHUNK_BYTES / std::max<size_t>(1u, row_f32_bytes))));
            for (uint32_t r0 = 0u; r0 < n_rows; r0 += rows_per_chunk) {
                const uint32_t r_cnt = std::min(rows_per_chunk, n_rows - r0);
                val_tasks.push_back({ type, ptr + (size_t) r0 * n_cols, (int64_t) n_cols, (int64_t) r_cnt, il, field_name });
            }
        }
        total_val_bytes = saturating_add_size(total_val_bytes, f32_bytes);
        return true;
    };

    std::unordered_set<uint32_t> seen_layers;
    seen_layers.reserve(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        auto it = map_layer_ids.find((int32_t) lv.layer_idx);
        if (it == map_layer_ids.end() || layers[it->second].il != lv.layer_idx) {
            LLAMA_LOG_ERROR("%s: layer %u is not an indexer owner\n", __func__, lv.layer_idx);
            return -1;
        }
        if (!seen_layers.insert(lv.layer_idx).second) {
            LLAMA_LOG_ERROR("%s: duplicate idx layer %u\n", __func__, lv.layer_idx);
            return -1;
        }
        if (lv.idx_dim != exp_idx_dim || lv.kpool != exp_kpool) {
            LLAMA_LOG_ERROR("%s: idx layer %u geometry mismatch (dim=%u/%u, kpool=%u/%u)\n",
                    __func__, lv.layer_idx, lv.idx_dim, exp_idx_dim, lv.kpool, exp_kpool);
            return -1;
        }
        if ((lv.k_raw_f32 == nullptr) == (lv.ring_f32 == nullptr)) {
            LLAMA_LOG_ERROR("%s: idx layer %u must provide exactly one of k_raw_f32 or ring_f32\n",
                    __func__, lv.layer_idx);
            return -1;
        }
        if (lv.ring_f32 != nullptr) {
            if (exp_kpool > 64u) {
                LLAMA_LOG_ERROR("%s: ring_f32 unsupported for kpool=%u > 64\n", __func__, exp_kpool);
                return -1;
            }
            if (exp_n_pool > 0 && lv.pooled_f32 == nullptr) {
                LLAMA_LOG_ERROR("%s: idx layer %u with ring_f32 requires pooled_f32 when n_pool=%u > 0\n",
                        __func__, lv.layer_idx, exp_n_pool);
                return -1;
            }
        }
        if (lv.pooled_f32 != nullptr) {
            if (lv.n_pool != exp_n_pool) {
                LLAMA_LOG_ERROR("%s: idx layer %u n_pool mismatch (%u != %u)\n",
                        __func__, lv.layer_idx, lv.n_pool, exp_n_pool);
                return -1;
            }
            if (exp_n_pool > 0) {
                any_pooled = true;
            }
        } else {
            if (lv.n_pool != 0) {
                LLAMA_LOG_ERROR("%s: idx layer %u has null pooled_f32 with non-zero n_pool=%u\n",
                        __func__, lv.layer_idx, lv.n_pool);
                return -1;
            }
            if (exp_n_pool > 0) {
                any_unpooled = true;
            }
        }

        const auto & kv_l = layers[it->second];
        ggml_tensor * k_tensor = kv_l.k_stream[strm];
        if (!k_tensor || !k_tensor->data || k_tensor->ne[0] != (int64_t) (2u * exp_idx_dim)) {
            return -1;
        }
        size_t stage_bytes = 0;
        if (!checked_mul_size(n_tokens, ggml_row_size(k_tensor->type, 2u * exp_idx_dim), stage_bytes)) {
            return -1;
        }
        if (lv.k_raw_f32 != nullptr) {
            if (!enqueue_idx_val(k_tensor->type, lv.k_raw_f32, exp_idx_dim, n_tokens, lv.layer_idx, "k_raw_f32")) {
                LLAMA_LOG_ERROR("%s: non-finite or out-of-range k_raw_f32 for idx layer %u\n", __func__, lv.layer_idx);
                return -1;
            }
        } else {
            if (!enqueue_idx_val(k_tensor->type, lv.ring_f32, exp_idx_dim, 64u, lv.layer_idx, "ring_f32")) {
                LLAMA_LOG_ERROR("%s: non-finite or out-of-range ring_f32 for idx layer %u\n", __func__, lv.layer_idx);
                return -1;
            }
        }
        if (lv.pooled_f32 != nullptr && exp_n_pool > 0) {
            if (!enqueue_idx_val(k_tensor->type, lv.pooled_f32, exp_idx_dim, exp_n_pool, lv.layer_idx, "pooled_f32")) {
                LLAMA_LOG_ERROR("%s: non-finite or out-of-range pooled_f32 for idx layer %u\n", __func__, lv.layer_idx);
                return -1;
            }
        }
    }

    if (any_pooled && any_unpooled) {
        LLAMA_LOG_ERROR("%s: mixed pooled_f32 presence across idx layers is unsupported\n", __func__);
        return -1;
    }

    size_t first_fail = 0u;
    const bool numeric_ok = llama_memory_parallel_for(
            val_tasks.size(),
            total_val_bytes,
            VAL_MIN_PARALLEL_BYTES,
            [&](size_t ti) -> bool {
                const auto & tk = val_tasks[ti];
                return kv_validate_f32_for_type(tk.type, tk.f32_ptr, tk.n_cols, tk.n_rows);
            },
            &first_fail);
    if (!numeric_ok) {
        const auto & tk = val_tasks[first_fail];
        LLAMA_LOG_ERROR("%s: non-finite or out-of-range %s for idx layer %u\n", __func__, tk.field_name, tk.layer_idx);
        return -1;
    }

    if (out_all_pooled) {
        *out_all_pooled = (exp_n_pool == 0) || !any_unpooled;
    }
    return 0;
}

int32_t llama_kv_cache::reserve_sparse_idx_inject_scratch(
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const llama_idx_layer_view * req_layers,
        uint32_t n_layers,
        uint32_t exp_idx_dim,
        uint32_t n_pos_per_embd_parent,
        llama_pinned_upload_ring * ext_uploader) {
    if (!is_valid_sparse_seq_id(seq_id) || !req_layers || n_tokens == 0u || exp_idx_dim == 0u) {
        return -1;
    }
    const uint32_t strm     = seq_to_stream[seq_id];
    const uint32_t n_pos_pe = std::max<uint32_t>(1u, n_pos_per_embd_parent);
    size_t pos_elems = 0u;
    if (!checked_mul_size(n_pos_pe, n_tokens, pos_elems)) {
        return -1;
    }
    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    size_t max_half_bytes = 0u;
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        auto it = map_layer_ids.find((int32_t) lv.layer_idx);
        if (it == map_layer_ids.end()) {
            return -1;
        }
        ggml_tensor * k_tensor = layers[it->second].k_stream[strm];
        if (!k_tensor) {
            return -1;
        }
        const size_t half_bytes = ggml_row_size(k_tensor->type, exp_idx_dim);
        const size_t row_bytes  = ggml_row_size(k_tensor->type, 2u * exp_idx_dim);
        if (!ring.prepare_tiled_upload(k_tensor, row_bytes, n_tokens)) {
            LLAMA_LOG_ERROR("%s: failed to prepare tiled idx upload for layer %u\n", __func__, lv.layer_idx);
            return -1;
        }
        max_half_bytes = std::max(max_half_bytes, half_bytes);
    }
    try {
        if (idx_inject_zero_f32.size() < exp_idx_dim) {
            idx_inject_zero_f32.assign(exp_idx_dim, 0.0f);
        }
        idx_inject_zero_bytes.reserve(max_half_bytes);
        idx_inject_runs.reserve(n_tokens);
        idx_inject_pos.reserve(pos_elems);
        idx_inject_n_seq_id.reserve(n_tokens);
        idx_inject_seq_id.reserve(n_tokens);
        idx_inject_tok.reserve(n_tokens);
    } catch (...) {
        LLAMA_LOG_ERROR("%s: out of memory reserving idx injection scratch\n", __func__);
        return -1;
    }
    return 0;
}

int32_t llama_kv_cache::seq_inject_sparse_idx_with_sinfo(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_idx_layer_view * req_layers,
        uint32_t n_layers,
        uint32_t exp_idx_dim,
        uint32_t exp_kpool,
        uint32_t n_pos_per_embd_parent,
        const llama_token * tok_hist,
        const slot_info & sinfo_in,
        llama_pinned_upload_ring * ext_uploader,
        llama_inject_validation validation) {
    if (validation != llama_inject_validation::PREVALIDATED) {
        const int32_t vrc = validate_sparse_idx_inject(seq_id, pos_offset, n_tokens, req_layers, n_layers,
                exp_idx_dim, exp_kpool, nullptr);
        if (vrc != 0) {
            return vrc;
        }
    }
    GGML_ASSERT(is_valid_sparse_seq_id(seq_id));
    if (sinfo_in.empty() || sinfo_in.n_stream() != 1 || sinfo_in.idxs[0].size() != n_tokens) {
        LLAMA_LOG_ERROR("%s: mirrored slot layout size mismatch\n", __func__);
        return -1;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    if (sinfo_in.strm[0] != (llama_seq_id) strm) {
        LLAMA_LOG_ERROR("%s: mirrored slot stream mismatch (%d != %u)\n", __func__, sinfo_in.strm[0], strm);
        return -1;
    }

    // Ensure Phase 2 scratch & non-owning ubatch storage are reserved BEFORE seq_rm() (zero Phase 2 heap alloc when pre-reserved).
    const uint32_t exp_n_pool = n_tokens / exp_kpool;
    const uint32_t tail_start = n_tokens > 64u ? (n_tokens - 64u) : 0u;
    const uint32_t n_pos_pe   = std::max<uint32_t>(1u, n_pos_per_embd_parent);
    if (reserve_sparse_idx_inject_scratch(seq_id, n_tokens, req_layers, n_layers, exp_idx_dim, n_pos_pe, ext_uploader) != 0) {
        return -1;
    }

    auto & runs            = idx_inject_runs;
    auto & zero_half_f32   = idx_inject_zero_f32;
    auto & zero_half_bytes = idx_inject_zero_bytes;
    runs.clear();

    idx_inject_pos.resize((size_t) n_pos_pe * n_tokens);
    idx_inject_n_seq_id.resize(n_tokens);
    idx_inject_seq_id.resize(n_tokens);
    if (tok_hist != nullptr) {
        idx_inject_tok.resize(n_tokens);
        std::memcpy(idx_inject_tok.data(), tok_hist, (size_t) n_tokens * sizeof(llama_token));
    }

    llama_seq_id seq_id_local = seq_id;
    llama_ubatch ubatch = {};
    ubatch.b_equal_seqs = 1u;
    ubatch.n_tokens     = n_tokens;
    ubatch.n_seq_tokens = n_tokens;
    ubatch.n_seqs       = 1u;
    ubatch.n_seqs_unq   = 1u;
    ubatch.n_pos        = n_pos_pe;
    ubatch.token        = tok_hist != nullptr ? idx_inject_tok.data() : nullptr;
    ubatch.pos          = idx_inject_pos.data();
    ubatch.n_seq_id     = idx_inject_n_seq_id.data();
    ubatch.seq_id       = idx_inject_seq_id.data();
    ubatch.seq_id_unq   = &seq_id_local;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_pos p = pos_offset + (llama_pos) i;
        for (uint32_t sec = 0; sec < n_pos_pe; ++sec) {
            ubatch.pos[(size_t) sec * n_tokens + i] = p;
        }
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i]   = &seq_id_local;
    }

    // Clear seq_id first so its own cells are freed, then verify every mirrored cell is free
    seq_rm(seq_id, -1, -1);

    const auto & cells = v_cells[strm];
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t idx = sinfo_in.idxs[0][i];
        if (idx >= cells.size() || !cells.is_empty(idx)) {
            LLAMA_LOG_ERROR("%s: mirrored cell %u is not free in idx cache\n", __func__, idx);
            return -1;
        }
    }

    apply_ubatch(sinfo_in, ubatch);

    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (!ext_uploader) {
        ring.reset_batch_stats();
    }

    bool committed = false;
    struct rollback_guard {
        llama_kv_cache           * self;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        uint32_t                   strm;
        const slot_info          & sinfo;
        bool                     & committed;
        ~rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                try {
                    self->state_clear(seq_id, strm, sinfo);
                } catch (...) {
                }
            }
        }
    } guard { this, &ring, seq_id, strm, sinfo_in, committed };

    {
        const auto & idxs = sinfo_in.idxs[0];
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        const auto & kv_l = layers[map_layer_ids.at((int32_t) lv.layer_idx)];
        ggml_tensor * k_tensor = kv_l.k_stream[strm];

        const size_t half_bytes = ggml_row_size(k_tensor->type, exp_idx_dim);
        const size_t row_bytes  = ggml_row_size(k_tensor->type, 2u * exp_idx_dim);
        GGML_ASSERT(row_bytes == 2u * half_bytes);

        zero_half_bytes.resize(half_bytes);
        if (!kv_convert_from_f32(k_tensor->type, zero_half_f32.data(), zero_half_bytes.data(), exp_idx_dim, 1, /*prevalidated=*/true)) {
            return -1;
        }

        for (const auto & r : runs) {
            const uint32_t rlen     = r.cell_to - r.cell_from;
            const ggml_type k_type  = k_tensor->type;
            constexpr size_t IDX_PAR_MIN_BYTES   = 1u * 1024u * 1024u;
            constexpr size_t IDX_PAR_SLICE_BYTES = 512u * 1024u;

            const bool ok = ring.upload_1d_tiled(
                    k_tensor,
                    (size_t) r.cell_from * row_bytes,
                    row_bytes,
                    rlen,
                    [&](uint8_t * tile_dst, size_t row_start, size_t row_count) -> bool {
                        const size_t tile_bytes     = row_count * row_bytes;
                        const size_t rows_per_slice = std::max<size_t>(1u, IDX_PAR_SLICE_BYTES / std::max<size_t>(1u, row_bytes));
                        const size_t n_slices       = (row_count + rows_per_slice - 1u) / rows_per_slice;
                        return llama_memory_parallel_for(
                                n_slices,
                                tile_bytes,
                                IDX_PAR_MIN_BYTES,
                                [&](size_t si) -> bool {
                                    const size_t lt0 = si * rows_per_slice;
                                    const size_t lt1 = std::min(row_count, lt0 + rows_per_slice);
                                    for (size_t lt = lt0; lt < lt1; ++lt) {
                                        const uint32_t  tok_i   = r.tok_off + (uint32_t) (row_start + lt);
                                        const llama_pos p       = pos_offset + (llama_pos) tok_i;
                                        uint8_t *       dst_row = tile_dst + lt * row_bytes;

                                        if (lv.k_raw_f32 != nullptr) {
                                            if (!kv_convert_from_f32(k_type, lv.k_raw_f32 + (size_t) tok_i * exp_idx_dim,
                                                                     dst_row, exp_idx_dim, 1, /*prevalidated=*/true)) {
                                                return false;
                                            }
                                        } else if (tok_i >= tail_start) {
                                            const uint32_t ring_slot = (uint32_t) p & 63u;
                                            if (!kv_convert_from_f32(k_type, lv.ring_f32 + (size_t) ring_slot * exp_idx_dim,
                                                                     dst_row, exp_idx_dim, 1, /*prevalidated=*/true)) {
                                                return false;
                                            }
                                        } else {
                                            std::memcpy(dst_row, zero_half_bytes.data(), half_bytes);
                                        }

                                        if (lv.pooled_f32 != nullptr && exp_n_pool > 0 && ((tok_i + 1u) % exp_kpool == 0u)) {
                                            const uint32_t pool_idx = (tok_i + 1u) / exp_kpool - 1u;
                                            if (!kv_convert_from_f32(k_type, lv.pooled_f32 + (size_t) pool_idx * exp_idx_dim,
                                                                     dst_row + half_bytes, exp_idx_dim, 1, /*prevalidated=*/true)) {
                                                return false;
                                            }
                                        } else {
                                            std::memcpy(dst_row + half_bytes, zero_half_bytes.data(), half_bytes);
                                        }
                                    }
                                    return true;
                                },
                                nullptr,
                                IDX_PAR_SLICE_BYTES);
                    });
            if (!ok) {
                return -1;
            }
        }
    }

    if (!ext_uploader) {
        ring.finish();
    }

    committed = true;
    return 0;
}

int32_t llama_kv_cache::validate_sparse_idx_extract(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_idx_layer_mut_view * req_layers,
        uint32_t n_layers,
        uint32_t exp_idx_dim,
        uint32_t exp_kpool,
        llama_pos seq_stale_pos,
        std::vector<uint32_t> * out_pos_cells,
        std::vector<llama_memory_byte_range> * out_dst_ranges) const {
    if (!supports_sparse_idx(exp_idx_dim, exp_kpool)) {
        LLAMA_LOG_ERROR("%s: indexer cache configuration does not support sparse idx extraction\n", __func__);
        return -1;
    }
    if (has_pending_ops()) {
        LLAMA_LOG_ERROR("%s: cannot extract sparse idx while deferred ops are pending\n", __func__);
        return -1;
    }
    if (!is_valid_sparse_seq_id(seq_id)) {
        return -1;
    }
    if (pos_start < 0 || n_tokens == 0 || !req_layers || n_layers == 0) {
        return -1;
    }
    if ((int64_t) pos_start + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        return -1;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (n_tokens > cells.size()) {
        return -1;
    }

    const uint32_t exp_n_pool = n_tokens / exp_kpool;
    std::vector<llama_memory_byte_range> local_ranges;
    auto & dst_ranges = out_dst_ranges ? *out_dst_ranges : local_ranges;
    if (!out_dst_ranges) {
        dst_ranges.reserve(std::min<size_t>(n_layers, 256u) * 3u);
    }
    std::unordered_set<uint32_t> seen_layers;
    seen_layers.reserve(n_layers);
    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        auto it = map_layer_ids.find((int32_t) lv.layer_idx);
        if (it == map_layer_ids.end() || layers[it->second].il != lv.layer_idx) {
            return -1;
        }
        if (!seen_layers.insert(lv.layer_idx).second) {
            return -1;
        }
        if (lv.idx_dim != exp_idx_dim || lv.kpool != exp_kpool) {
            return -1;
        }
        if (!lv.k_raw_f32 && !lv.ring_f32 && !lv.pooled_f32) {
            return -1;
        }
        if (lv.ring_f32 != nullptr && exp_kpool > 64u) {
            return -1;
        }
        if (lv.pooled_f32 != nullptr) {
            if (lv.n_pool != exp_n_pool) {
                return -1;
            }
            if (exp_n_pool > 0) {
                if (seq_pos_min(seq_id) != pos_start) {
                    LLAMA_LOG_ERROR("%s: pooled idx extraction requires pos_start (%d) == seq_pos_min (%d)\n",
                            __func__, pos_start, seq_pos_min(seq_id));
                    return -1;
                }
                const llama_pos pool_end_pos = pos_start + (llama_pos) (exp_n_pool * exp_kpool);
                if (seq_stale_pos < pool_end_pos) {
                    LLAMA_LOG_ERROR("%s: pooled idx keys for seq_id=%d are stale from pos %d (< %d)\n",
                            __func__, seq_id, seq_stale_pos, pool_end_pos);
                    return -1;
                }
            }
        } else if (lv.n_pool != 0) {
            return -1;
        }

        const auto & kv_l = layers[it->second];
        ggml_tensor * k_tensor = kv_l.k_stream[strm];
        if (!k_tensor || !k_tensor->data || k_tensor->ne[0] != (int64_t) (2u * exp_idx_dim)) {
            return -1;
        }
        size_t tmp_bytes = 0;
        if (!checked_mul_size(n_tokens, ggml_row_size(k_tensor->type, 2u * exp_idx_dim), tmp_bytes)) {
            return -1;
        }
        if (lv.k_raw_f32 != nullptr) {
            size_t raw_elems = 0u, raw_bytes = 0u;
            if (!checked_mul_size(n_tokens, exp_idx_dim, raw_elems) ||
                !checked_mul_size(raw_elems, sizeof(float), raw_bytes) ||
                !llama_memory_append_writable_range(dst_ranges, lv.k_raw_f32, raw_bytes)) {
                return -1;
            }
        }
        if (lv.ring_f32 != nullptr) {
            size_t ring_elems = 0u, ring_bytes = 0u;
            if (!checked_mul_size(64u, exp_idx_dim, ring_elems) ||
                !checked_mul_size(ring_elems, sizeof(float), ring_bytes) ||
                !llama_memory_append_writable_range(dst_ranges, lv.ring_f32, ring_bytes)) {
                return -1;
            }
        }
        if (lv.pooled_f32 != nullptr && exp_n_pool > 0u) {
            size_t pool_elems = 0u, pool_bytes = 0u;
            if (!checked_mul_size(exp_n_pool, exp_idx_dim, pool_elems) ||
                !checked_mul_size(pool_elems, sizeof(float), pool_bytes) ||
                !llama_memory_append_writable_range(dst_ranges, lv.pooled_f32, pool_bytes)) {
                return -1;
            }
        }
    }
    if (!out_dst_ranges && !llama_memory_ranges_pairwise_disjoint(dst_ranges)) {
        LLAMA_LOG_ERROR("%s: overlapping caller idx output buffers are unsupported\n", __func__);
        return -1;
    }

    std::vector<uint32_t> pos_cells(n_tokens, UINT32_MAX);
    uint32_t found = 0;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= pos_start && p < pos_start + (llama_pos) n_tokens) {
            const uint32_t rel = (uint32_t) (p - pos_start);
            if (pos_cells[rel] != UINT32_MAX) {
                return -1;
            }
            pos_cells[rel] = c;
            ++found;
        }
    }
    if (found != n_tokens) {
        return -1;
    }

    if (out_pos_cells) {
        *out_pos_cells = std::move(pos_cells);
    }
    return 0;
}

int32_t llama_kv_cache::seq_extract_sparse_idx(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_idx_layer_mut_view * req_layers,
        uint32_t n_layers,
        uint32_t exp_idx_dim,
        uint32_t exp_kpool,
        llama_pos seq_stale_pos,
        llama_pinned_download_ring * ext_downloader) const {
    std::vector<uint32_t> pos_cells;
    const int32_t vrc = validate_sparse_idx_extract(seq_id, pos_start, n_tokens, req_layers, n_layers,
            exp_idx_dim, exp_kpool, seq_stale_pos, &pos_cells);
    if (vrc != 0) {
        return vrc;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const uint32_t exp_n_pool = n_tokens / exp_kpool;
    const uint32_t tail_start = n_tokens > 64u ? (n_tokens - 64u) : 0u;

    struct cell_run {
        uint32_t cell_from;
        uint32_t cell_to;
        uint32_t tok_off;
    };
    std::vector<cell_run> runs;
    {
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && pos_cells[i1] == pos_cells[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({pos_cells[i0], pos_cells[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    llama_pinned_download_ring & dl = ext_downloader ? *ext_downloader : downloader;
    if (!ext_downloader) {
        dl.reset_batch_stats();
    }

    bool committed = false;
    struct dl_guard {
        llama_pinned_download_ring * dl;
        bool own;
        bool & committed;
        ~dl_guard() noexcept {
            if (own && !committed) {
                dl->abort_and_sync();
            }
        }
    } guard { &dl, !ext_downloader, committed };

    for (uint32_t i = 0; i < n_layers; ++i) {
        const auto & lv = req_layers[i];
        const auto & kv_l = layers[map_layer_ids.at((int32_t) lv.layer_idx)];
        ggml_tensor * k_tensor = kv_l.k_stream[strm];

        const ggml_type kt      = k_tensor->type;
        const size_t half_bytes = ggml_row_size(kt, exp_idx_dim);
        const size_t row_bytes  = ggml_row_size(kt, 2u * exp_idx_dim);
        GGML_ASSERT(row_bytes == 2u * half_bytes);

        if (lv.ring_f32 != nullptr) {
            std::memset(lv.ring_f32, 0, (size_t) 64u * exp_idx_dim * sizeof(float));
        }

        if (lv.k_raw_f32 != nullptr) {
            // Read full contiguous runs once per layer and slice k_raw, ring tail, and pooled keys in parallel.
            for (const auto & r : runs) {
                const uint32_t rlen    = r.cell_to - r.cell_from;
                const size_t   src_off = (size_t) r.cell_from * row_bytes;
                float * k_raw_dst      = lv.k_raw_f32;
                float * ring_dst       = lv.ring_f32;
                float * pooled_dst     = lv.pooled_f32;
                const uint32_t tok_off = r.tok_off;

                if (!dl.download_1d_tiled(
                        k_tensor,
                        src_off,
                        row_bytes,
                        rlen,
                        [kt, half_bytes, row_bytes, exp_idx_dim, exp_kpool, exp_n_pool, pos_start,
                         tail_start, tok_off, k_raw_dst, ring_dst, pooled_dst](
                                const uint8_t * tile_src, size_t row_start, size_t row_count) -> bool {
                            for (size_t lt = 0u; lt < row_count; ++lt) {
                                const uint32_t  tok_i = tok_off + (uint32_t) (row_start + lt);
                                const uint8_t * row_p = tile_src + lt * row_bytes;
                                if (!kv_convert_to_f32(kt, row_p, k_raw_dst + (size_t) tok_i * exp_idx_dim, exp_idx_dim, 1)) {
                                    return false;
                                }
                                if (ring_dst != nullptr && tok_i >= tail_start) {
                                    const llama_pos p         = pos_start + (llama_pos) tok_i;
                                    const uint32_t  ring_slot = (uint32_t) p & 63u;
                                    if (!kv_convert_to_f32(kt, row_p, ring_dst + (size_t) ring_slot * exp_idx_dim, exp_idx_dim, 1)) {
                                        return false;
                                    }
                                }
                                if (pooled_dst != nullptr && exp_n_pool > 0u && ((tok_i + 1u) % exp_kpool == 0u)) {
                                    const uint32_t b = (tok_i + 1u) / exp_kpool - 1u;
                                    if (b < exp_n_pool &&
                                        !kv_convert_to_f32(kt, row_p + half_bytes, pooled_dst + (size_t) b * exp_idx_dim, exp_idx_dim, 1)) {
                                        return false;
                                    }
                                }
                            }
                            return true;
                        })) {
                    return -1;
                }
            }
        } else {
            // Selective strided 2D downloads transfer only the 64-token ring tail and pooled representatives.
            if (lv.ring_f32 != nullptr) {
                for (const auto & r : runs) {
                    const uint32_t rlen       = r.cell_to - r.cell_from;
                    const uint32_t ring_begin = std::max(r.tok_off, tail_start);
                    const uint32_t ring_end   = r.tok_off + rlen;
                    if (ring_begin >= ring_end) {
                        continue;
                    }
                    const uint32_t ring_n     = ring_end - ring_begin;
                    const uint32_t first_cell = r.cell_from + (ring_begin - r.tok_off);
                    const size_t   src_off    = (size_t) first_cell * row_bytes;
                    float * ring_dst          = lv.ring_f32;
                    if (!dl.download_2d_tiled(
                            k_tensor,
                            src_off,
                            half_bytes,
                            ring_n,
                            row_bytes,
                            [kt, exp_idx_dim, pos_start, ring_begin, ring_dst](
                                    const uint8_t * tile_src, size_t src_stride, size_t k_start, size_t k_count) -> bool {
                                for (size_t k = 0u; k < k_count; ++k) {
                                    const llama_pos p         = pos_start + (llama_pos) (ring_begin + k_start + k);
                                    const uint32_t  ring_slot = (uint32_t) p & 63u;
                                    if (!kv_convert_to_f32(kt, tile_src + k * src_stride,
                                                           ring_dst + (size_t) ring_slot * exp_idx_dim, exp_idx_dim, 1)) {
                                        return false;
                                    }
                                }
                                return true;
                            })) {
                        return -1;
                    }
                }
            }

            if (lv.pooled_f32 != nullptr && exp_n_pool > 0) {
                for (const auto & r : runs) {
                    const uint32_t rlen    = r.cell_to - r.cell_from;
                    const uint32_t b_start = r.tok_off / exp_kpool;
                    const uint32_t b_end   = std::min(exp_n_pool, (r.tok_off + rlen) / exp_kpool);
                    if (b_start >= b_end) {
                        continue;
                    }
                    const uint32_t n_b           = b_end - b_start;
                    const uint32_t first_t       = (b_start + 1u) * exp_kpool - 1u - r.tok_off;
                    const uint32_t first_cell    = r.cell_from + first_t;
                    const size_t   src_off       = (size_t) first_cell * row_bytes + half_bytes;
                    const size_t   stride_tensor = (size_t) exp_kpool * row_bytes;
                    float * pooled_dst           = lv.pooled_f32 + (size_t) b_start * exp_idx_dim;
                    if (!dl.download_2d_tiled(
                            k_tensor,
                            src_off,
                            half_bytes,
                            n_b,
                            stride_tensor,
                            [kt, half_bytes, exp_idx_dim, pooled_dst](
                                    const uint8_t * tile_src, size_t src_stride, size_t b_rel_start, size_t b_count) -> bool {
                                if (src_stride == half_bytes) {
                                    return kv_convert_to_f32(kt, tile_src, pooled_dst + b_rel_start * (size_t) exp_idx_dim,
                                                             exp_idx_dim, (int64_t) b_count);
                                }
                                for (size_t k = 0u; k < b_count; ++k) {
                                    if (!kv_convert_to_f32(kt, tile_src + k * src_stride,
                                                           pooled_dst + (b_rel_start + k) * (size_t) exp_idx_dim, exp_idx_dim, 1)) {
                                        return false;
                                    }
                                }
                                return true;
                            })) {
                        return -1;
                    }
                }
            }
        }
    }

    if (!ext_downloader) {
        if (!dl.finish()) {
            return -1;
        }
    }

    committed = true;
    return 0;
}

static ggml_backend_buffer_type_t kv_tensor_buft(const ggml_tensor * t) {
    if (!t) {
        return nullptr;
    }
    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    return buf ? ggml_backend_buffer_get_type(buf) : nullptr;
}

std::unique_ptr<llama_kv_hydrated_part> llama_kv_cache::capture_hydrated_part(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist) const {
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist) || has_pending_ops() ||
        !is_valid_sparse_seq_id(seq_id) || pos_offset < 0 || n_tokens == 0) {
        return nullptr;
    }
    if ((int64_t) pos_offset + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        return nullptr;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (n_tokens > cells.size()) {
        return nullptr;
    }

    std::vector<uint32_t> pos_cells(n_tokens, UINT32_MAX);
    uint32_t found = 0;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= pos_offset && p < pos_offset + (llama_pos) n_tokens) {
            const uint32_t rel = (uint32_t) (p - pos_offset);
            if (pos_cells[rel] != UINT32_MAX) {
                return nullptr;
            }
            pos_cells[rel] = c;
            ++found;
        }
    }
    if (found != n_tokens) {
        return nullptr;
    }

    struct cell_run {
        uint32_t cell_from;
        uint32_t cell_to;
        uint32_t tok_off;
    };
    std::vector<cell_run> runs;
    {
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && pos_cells[i1] == pos_cells[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({pos_cells[i0], pos_cells[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    const bool is_mla = hparams.is_mla();
    constexpr size_t MAX_V_TRANS_D2D_VIEWS = 4096u;
    size_t total_v_rows = 0;
    if (!is_mla) {
        for (const auto & kv_l : layers) {
            total_v_rows += (size_t) hparams.n_embd_v_gqa(kv_l.il);
        }
    }
    const bool v_on_host = !is_mla && v_trans && (total_v_rows * runs.size() > MAX_V_TRANS_D2D_VIEWS);

    auto part = std::make_unique<llama_kv_hydrated_part>();
    part->n_tokens   = n_tokens;
    part->pos_offset = pos_offset;
    part->v_trans    = is_mla ? false : v_trans;
    part->is_mla     = is_mla;
    part->is_indexer = false;
    part->layers.resize(layers.size());

    if (hparams.ple_n_heads > 0) {
        part->has_tok_hist = true;
        part->tok_hist.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            part->tok_hist[i] = cells.ext_get(pos_cells[i]).tok;
        }
        part->nbytes += part->tok_hist.size() * sizeof(llama_token);
    }

    std::map<ggml_backend_buffer_type_t, size_t> buft_tensor_counts;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        const uint32_t il = kv_l.il;
        auto * k_t = kv_l.k_stream[strm];
        auto * v_t = is_mla ? nullptr : kv_l.v_stream[strm];
        auto * buft_k = kv_tensor_buft(k_t);
        auto * buft_v = is_mla ? nullptr : kv_tensor_buft(v_t);
        if (!buft_k || (!is_mla && !buft_v)) {
            return nullptr;
        }
        auto & hl = part->layers[i];
        hl.layer_idx = il;
        hl.n_embd_k  = hparams.n_embd_k_gqa(il);
        hl.n_embd_v  = is_mla ? 0u : hparams.n_embd_v_gqa(il);
        hl.type_k    = k_t->type;
        hl.type_v    = is_mla ? GGML_TYPE_COUNT : v_t->type;
        hl.v_trans   = is_mla ? false : v_trans;
        hl.v_on_host = is_mla ? false : v_on_host;
        hl.buft_k    = buft_k;
        hl.buft_v    = buft_v;

        buft_tensor_counts[buft_k] += 1u;
        if (!is_mla && !v_on_host) {
            buft_tensor_counts[buft_v] += 1u;
        }
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (const auto & [buft, cnt] : buft_tensor_counts) {
        ggml_init_params params = {
            /*.mem_size   =*/ cnt * ggml_tensor_overhead() + 4096u,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return nullptr;
        }
        ctx_map.emplace(buft, std::move(ctx));
    }

    for (size_t i = 0; i < layers.size(); ++i) {
        auto & hl = part->layers[i];
        hl.k_tensor = ggml_new_tensor_1d(ctx_map.at(hl.buft_k).get(), hl.type_k, (int64_t) n_tokens * hl.n_embd_k);
        if (!hl.k_tensor) {
            return nullptr;
        }
        if (!is_mla && !hl.v_on_host) {
            hl.v_tensor = ggml_new_tensor_1d(ctx_map.at(hl.buft_v).get(), hl.type_v, (int64_t) n_tokens * hl.n_embd_v);
            if (!hl.v_tensor) {
                return nullptr;
            }
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            return nullptr;
        }
        part->nbytes += ggml_backend_buffer_get_size(buf.get());
        part->bufs.emplace_back(std::move(ctx), std::move(buf));
    }

    size_t n_copy_pairs = 0;
    for (const auto & hl : part->layers) {
        n_copy_pairs += runs.size(); // K
        if (!is_mla && !hl.v_on_host) {
            n_copy_pairs += hl.v_trans ? (runs.size() * (size_t) hl.n_embd_v) : runs.size();
        }
    }

    ggml_init_params vparams = {
        /*.mem_size   =*/ (2u * n_copy_pairs + 4u) * ggml_tensor_overhead() + 4096u,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr view_ctx(ggml_init(vparams));
    if (!view_ctx) {
        return nullptr;
    }

    std::vector<const ggml_tensor *> srcs;
    std::vector<ggml_tensor *>       dsts;
    srcs.reserve(n_copy_pairs);
    dsts.reserve(n_copy_pairs);

    const uint32_t kv_size = cells.size();

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        auto & hl = part->layers[i];
        ggml_tensor * live_k = kv_l.k_stream[strm];
        ggml_tensor * live_v = is_mla ? nullptr : kv_l.v_stream[strm];

        const size_t k_row_bytes = ggml_row_size(hl.type_k, hl.n_embd_k);
        for (const auto & r : runs) {
            const uint32_t rlen = r.cell_to - r.cell_from;
            const int64_t ne = (int64_t) rlen * hl.n_embd_k;
            ggml_tensor * sv = ggml_view_1d(view_ctx.get(), live_k, ne, (size_t) r.cell_from * k_row_bytes);
            ggml_tensor * dv = ggml_view_1d(view_ctx.get(), hl.k_tensor, ne, (size_t) r.tok_off * k_row_bytes);
            if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            srcs.push_back(sv);
            dsts.push_back(dv);
        }

        if (!is_mla) {
            if (!hl.v_trans) {
                const size_t v_row_bytes = ggml_row_size(hl.type_v, hl.n_embd_v);
                for (const auto & r : runs) {
                    const uint32_t rlen = r.cell_to - r.cell_from;
                    const int64_t ne = (int64_t) rlen * hl.n_embd_v;
                    ggml_tensor * sv = ggml_view_1d(view_ctx.get(), live_v, ne, (size_t) r.cell_from * v_row_bytes);
                    ggml_tensor * dv = ggml_view_1d(view_ctx.get(), hl.v_tensor, ne, (size_t) r.tok_off * v_row_bytes);
                    if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                        return nullptr;
                    }
                    srcs.push_back(sv);
                    dsts.push_back(dv);
                }
            } else if (!hl.v_on_host) {
                const size_t v_el_bytes = ggml_type_size(hl.type_v);
                for (const auto & r : runs) {
                    const uint32_t rlen = r.cell_to - r.cell_from;
                    for (uint32_t j = 0; j < hl.n_embd_v; ++j) {
                        const size_t live_off = ((size_t) r.cell_from + (size_t) j * kv_size) * v_el_bytes;
                        const size_t snap_off = ((size_t) r.tok_off + (size_t) j * n_tokens) * v_el_bytes;
                        ggml_tensor * sv = ggml_view_1d(view_ctx.get(), live_v, (int64_t) rlen, live_off);
                        ggml_tensor * dv = ggml_view_1d(view_ctx.get(), hl.v_tensor, (int64_t) rlen, snap_off);
                        if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                            return nullptr;
                        }
                        srcs.push_back(sv);
                        dsts.push_back(dv);
                    }
                }
            } else {
                const size_t v_el_bytes    = ggml_type_size(hl.type_v);
                const size_t stride_tensor = (size_t) kv_size * v_el_bytes;
                const size_t stride_host   = (size_t) n_tokens * v_el_bytes;
                size_t host_bytes = 0;
                if (!checked_mul_size(hl.n_embd_v, stride_host, host_bytes)) {
                    return nullptr;
                }
                hl.v_host.resize(host_bytes);
                for (const auto & r : runs) {
                    const uint32_t rlen = r.cell_to - r.cell_from;
                    ggml_backend_tensor_get_2d(
                            live_v,
                            hl.v_host.data() + (size_t) r.tok_off * v_el_bytes,
                            (size_t) r.cell_from * v_el_bytes,
                            (size_t) rlen * v_el_bytes,
                            hl.n_embd_v,
                            stride_tensor,
                            stride_host);
                }
                part->nbytes += hl.v_host.size();
            }
        }
    }

    if (!srcs.empty()) {
        llama_memory_copy_tensors_n(srcs.data(), dsts.data(), srcs.size());
    }

    return part;
}

std::unique_ptr<llama_kv_hydrated_part> llama_kv_cache::capture_hydrated_idx_part(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens) const {
    if (other != nullptr || layers.empty() || kv_file != nullptr || ctxs_bufs.no_alloc ||
        has_pending_ops() || !is_valid_sparse_seq_id(seq_id) || pos_offset < 0 || n_tokens == 0) {
        return nullptr;
    }
    if ((int64_t) pos_offset + (int64_t) n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        return nullptr;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (n_tokens > cells.size()) {
        return nullptr;
    }

    std::vector<uint32_t> pos_cells(n_tokens, UINT32_MAX);
    uint32_t found = 0;
    for (uint32_t c = 0; c < cells.size(); ++c) {
        if (cells.is_empty(c) || !cells.seq_has(c, seq_id)) {
            continue;
        }
        const llama_pos p = cells.pos_get(c);
        if (p >= pos_offset && p < pos_offset + (llama_pos) n_tokens) {
            const uint32_t rel = (uint32_t) (p - pos_offset);
            if (pos_cells[rel] != UINT32_MAX) {
                return nullptr;
            }
            pos_cells[rel] = c;
            ++found;
        }
    }
    if (found != n_tokens) {
        return nullptr;
    }

    struct cell_run {
        uint32_t cell_from;
        uint32_t cell_to;
        uint32_t tok_off;
    };
    std::vector<cell_run> runs;
    {
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && pos_cells[i1] == pos_cells[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({pos_cells[i0], pos_cells[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    auto part = std::make_unique<llama_kv_hydrated_part>();
    part->n_tokens   = n_tokens;
    part->pos_offset = pos_offset;
    part->v_trans    = false;
    part->is_indexer = true;
    part->layers.resize(layers.size());

    std::map<ggml_backend_buffer_type_t, size_t> buft_tensor_counts;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        auto * k_t = kv_l.k_stream[strm];
        auto * buft_k = kv_tensor_buft(k_t);
        if (!k_t || !buft_k || k_t->ne[0] <= 0) {
            return nullptr;
        }
        auto & hl = part->layers[i];
        hl.layer_idx = kv_l.il;
        hl.n_embd_k  = (uint32_t) k_t->ne[0];
        hl.type_k    = k_t->type;
        hl.buft_k    = buft_k;
        buft_tensor_counts[buft_k] += 1u;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (const auto & [buft, cnt] : buft_tensor_counts) {
        ggml_init_params params = {
            /*.mem_size   =*/ cnt * ggml_tensor_overhead() + 4096u,
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(params));
        if (!ctx) {
            return nullptr;
        }
        ctx_map.emplace(buft, std::move(ctx));
    }

    for (size_t i = 0; i < layers.size(); ++i) {
        auto & hl = part->layers[i];
        hl.k_tensor = ggml_new_tensor_1d(ctx_map.at(hl.buft_k).get(), hl.type_k, (int64_t) n_tokens * hl.n_embd_k);
        if (!hl.k_tensor) {
            return nullptr;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            return nullptr;
        }
        part->nbytes += ggml_backend_buffer_get_size(buf.get());
        part->bufs.emplace_back(std::move(ctx), std::move(buf));
    }

    const size_t n_copy_pairs = layers.size() * runs.size();
    ggml_init_params vparams = {
        /*.mem_size   =*/ (2u * n_copy_pairs + 4u) * ggml_tensor_overhead() + 4096u,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr view_ctx(ggml_init(vparams));
    if (!view_ctx) {
        return nullptr;
    }

    std::vector<const ggml_tensor *> srcs;
    std::vector<ggml_tensor *>       dsts;
    srcs.reserve(n_copy_pairs);
    dsts.reserve(n_copy_pairs);

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        auto & hl = part->layers[i];
        ggml_tensor * live_k = kv_l.k_stream[strm];
        const size_t k_row_bytes = ggml_row_size(hl.type_k, hl.n_embd_k);
        for (const auto & r : runs) {
            const uint32_t rlen = r.cell_to - r.cell_from;
            const int64_t ne = (int64_t) rlen * hl.n_embd_k;
            ggml_tensor * sv = ggml_view_1d(view_ctx.get(), live_k, ne, (size_t) r.cell_from * k_row_bytes);
            ggml_tensor * dv = ggml_view_1d(view_ctx.get(), hl.k_tensor, ne, (size_t) r.tok_off * k_row_bytes);
            if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                return nullptr;
            }
            srcs.push_back(sv);
            dsts.push_back(dv);
        }
    }

    if (!srcs.empty()) {
        llama_memory_copy_tensors_n(srcs.data(), dsts.data(), srcs.size());
    }
    return part;
}

int32_t llama_kv_cache::validate_restore_hydrated_part(
        llama_seq_id seq_id,
        const llama_kv_hydrated_part & part,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist) const {
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist) || has_pending_ops() ||
        !is_valid_sparse_seq_id(seq_id)) {
        return -1;
    }
    const bool is_mla = hparams.is_mla();
    if (part.is_indexer || part.is_mla != is_mla ||
        part.v_trans != (is_mla ? false : v_trans) ||
        part.pos_offset < 0 || part.n_tokens == 0 ||
        part.layers.size() != layers.size()) {
        return -1;
    }
    if ((int64_t) part.pos_offset + (int64_t) part.n_tokens > (int64_t) std::numeric_limits<llama_pos>::max()) {
        return -1;
    }
    if (hparams.ple_n_heads > 0) {
        if (!allow_ple_tok_hist || !part.has_tok_hist || part.tok_hist.size() != part.n_tokens) {
            return -1;
        }
    } else if (part.has_tok_hist) {
        return -1;
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (part.n_tokens > cells.size()) {
        return -2;
    }
    const uint32_t free_cells = cells.size() - cells.get_used();
    uint32_t seq_exclusive_cells = 0;
    for (const auto & pc : cells.seq_pos_get(seq_id)) {
        if (cells.seq_count(pc.second) == 1) {
            ++seq_exclusive_cells;
        }
    }
    if ((uint64_t) part.n_tokens > (uint64_t) free_cells + (uint64_t) seq_exclusive_cells) {
        return -2;
    }

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        const auto & hl   = part.layers[i];
        auto * live_k = kv_l.k_stream[strm];
        auto * live_v = is_mla ? nullptr : kv_l.v_stream[strm];
        if (!live_k || !hl.k_tensor) {
            return -1;
        }
        if (hl.layer_idx != kv_l.il ||
            hl.n_embd_k != hparams.n_embd_k_gqa(kv_l.il) ||
            hl.type_k != live_k->type ||
            hl.buft_k != kv_tensor_buft(live_k)) {
            return -1;
        }
        if (is_mla) {
            if (hl.v_tensor != nullptr || hl.v_on_host || !hl.v_host.empty() ||
                hl.n_embd_v != 0u || hl.type_v != GGML_TYPE_COUNT || hl.buft_v != nullptr) {
                return -1;
            }
        } else {
            if (!live_v || (!hl.v_on_host && !hl.v_tensor)) {
                return -1;
            }
            if (hl.n_embd_v != hparams.n_embd_v_gqa(kv_l.il) ||
                hl.type_v != live_v->type ||
                hl.buft_v != kv_tensor_buft(live_v)) {
                return -1;
            }
            if (hl.v_on_host) {
                size_t exp_bytes = 0;
                if (!checked_mul_size((uint64_t) hl.n_embd_v * part.n_tokens, ggml_type_size(hl.type_v), exp_bytes) ||
                    hl.v_host.size() != exp_bytes) {
                    return -1;
                }
            }
        }
    }
    return 0;
}

int32_t llama_kv_cache::restore_hydrated_part_ex(
        llama_seq_id seq_id,
        const llama_kv_hydrated_part & part,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        slot_info * out_sinfo,
        bool prevalidated,
        llama_pinned_upload_ring * ext_uploader) {
    if (!prevalidated) {
        const int32_t vrc = validate_restore_hydrated_part(seq_id, part, allow_mrope_1d, allow_ple_tok_hist);
        if (vrc != 0) {
            return vrc;
        }
    }

    const uint32_t strm = seq_to_stream[seq_id];
    const uint32_t n_tokens = part.n_tokens;
    const llama_pos pos_offset = part.pos_offset;

    seq_rm(seq_id, -1, -1);

    const uint32_t n_pos_pe = hparams.n_pos_per_embd();
    llama_batch_allocr balloc(n_pos_pe);
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens, 1);
    ubatch.seq_id_unq[0] = seq_id;
    if (part.has_tok_hist) {
        std::memcpy(ubatch.token, part.tok_hist.data(), (size_t) n_tokens * sizeof(llama_token));
    } else {
        ubatch.token = nullptr;
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_pos p = pos_offset + (llama_pos) i;
        for (uint32_t sec = 0; sec < n_pos_pe; ++sec) {
            ubatch.pos[(size_t) sec * n_tokens + i] = p;
        }
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i]   = &seq_id;
    }

    slot_info sinfo = find_slot(ubatch, false, /*allow_swa_recycle=*/false);
    if (sinfo.empty() || sinfo.n_stream() != 1 || sinfo.idxs[0].size() != n_tokens) {
        return -2;
    }

    apply_ubatch(sinfo, ubatch);

    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (!ext_uploader) {
        ring.reset_batch_stats();
    }

    bool committed = false;
    struct rollback_guard {
        llama_kv_cache           * self;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        uint32_t                   strm;
        const slot_info          & sinfo;
        bool                     & committed;
        ~rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                try {
                    self->state_clear(seq_id, strm, sinfo);
                } catch (...) {
                }
            }
        }
    } guard { this, &ring, seq_id, strm, sinfo, committed };

    struct cell_run {
        uint32_t cell_from;
        uint32_t cell_to;
        uint32_t tok_off;
    };
    std::vector<cell_run> runs;
    {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    const bool is_mla = hparams.is_mla();
    size_t n_copy_pairs = 0;
    bool any_v_on_host = false;
    for (const auto & hl : part.layers) {
        n_copy_pairs += runs.size();
        if (!is_mla) {
            if (!hl.v_on_host) {
                n_copy_pairs += hl.v_trans ? (runs.size() * (size_t) hl.n_embd_v) : runs.size();
            } else {
                any_v_on_host = true;
            }
        }
    }

    ggml_init_params vparams = {
        /*.mem_size   =*/ (2u * n_copy_pairs + 4u) * ggml_tensor_overhead() + 4096u,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr view_ctx(ggml_init(vparams));
    if (!view_ctx) {
        return -1;
    }

    std::vector<const ggml_tensor *> srcs;
    std::vector<ggml_tensor *>       dsts;
    srcs.reserve(n_copy_pairs);
    dsts.reserve(n_copy_pairs);

    const uint32_t kv_size = v_cells[strm].size();

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        const auto & hl   = part.layers[i];
        ggml_tensor * live_k = kv_l.k_stream[strm];
        ggml_tensor * live_v = is_mla ? nullptr : kv_l.v_stream[strm];

        const size_t k_row_bytes = ggml_row_size(hl.type_k, hl.n_embd_k);
        for (const auto & r : runs) {
            const uint32_t rlen = r.cell_to - r.cell_from;
            const int64_t ne = (int64_t) rlen * hl.n_embd_k;
            ggml_tensor * sv = ggml_view_1d(view_ctx.get(), hl.k_tensor, ne, (size_t) r.tok_off * k_row_bytes);
            ggml_tensor * dv = ggml_view_1d(view_ctx.get(), live_k, ne, (size_t) r.cell_from * k_row_bytes);
            if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                return -1;
            }
            srcs.push_back(sv);
            dsts.push_back(dv);
        }

        if (!is_mla) {
            if (!hl.v_trans) {
                const size_t v_row_bytes = ggml_row_size(hl.type_v, hl.n_embd_v);
                for (const auto & r : runs) {
                    const uint32_t rlen = r.cell_to - r.cell_from;
                    const int64_t ne = (int64_t) rlen * hl.n_embd_v;
                    ggml_tensor * sv = ggml_view_1d(view_ctx.get(), hl.v_tensor, ne, (size_t) r.tok_off * v_row_bytes);
                    ggml_tensor * dv = ggml_view_1d(view_ctx.get(), live_v, ne, (size_t) r.cell_from * v_row_bytes);
                    if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                        return -1;
                    }
                    srcs.push_back(sv);
                    dsts.push_back(dv);
                }
            } else if (!hl.v_on_host) {
                const size_t v_el_bytes = ggml_type_size(hl.type_v);
                for (const auto & r : runs) {
                    const uint32_t rlen = r.cell_to - r.cell_from;
                    for (uint32_t j = 0; j < hl.n_embd_v; ++j) {
                        const size_t snap_off = ((size_t) r.tok_off + (size_t) j * n_tokens) * v_el_bytes;
                        const size_t live_off = ((size_t) r.cell_from + (size_t) j * kv_size) * v_el_bytes;
                        ggml_tensor * sv = ggml_view_1d(view_ctx.get(), hl.v_tensor, (int64_t) rlen, snap_off);
                        ggml_tensor * dv = ggml_view_1d(view_ctx.get(), live_v, (int64_t) rlen, live_off);
                        if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                            return -1;
                        }
                        srcs.push_back(sv);
                        dsts.push_back(dv);
                    }
                }
            } else {
                const size_t v_el_bytes    = ggml_type_size(hl.type_v);
                const size_t stride_tensor = (size_t) kv_size * v_el_bytes;
                const size_t stride_host   = (size_t) n_tokens * v_el_bytes;
                for (const auto & r : runs) {
                    const uint32_t rlen = r.cell_to - r.cell_from;
                    ring.upload_2d(
                            live_v,
                            hl.v_host.data() + (size_t) r.tok_off * v_el_bytes,
                            (size_t) r.cell_from * v_el_bytes,
                            (size_t) rlen * v_el_bytes,
                            hl.n_embd_v,
                            stride_tensor,
                            stride_host);
                }
            }
        }
    }

    if (!srcs.empty()) {
        llama_memory_copy_tensors_n(srcs.data(), dsts.data(), srcs.size());
    }
    if (any_v_on_host && !ext_uploader) {
        ring.finish();
    }

    if (out_sinfo) {
        *out_sinfo = std::move(sinfo);
    }
    committed = true;
    return 0;
}

int32_t llama_kv_cache::validate_restore_hydrated_idx_part(
        llama_seq_id seq_id,
        const llama_kv_hydrated_part & part) const {
    if (other != nullptr || layers.empty() || kv_file != nullptr || ctxs_bufs.no_alloc ||
        has_pending_ops() || !is_valid_sparse_seq_id(seq_id)) {
        return -1;
    }
    if (!part.is_indexer || part.pos_offset < 0 || part.n_tokens == 0 || part.layers.size() != layers.size()) {
        return -1;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    const auto & cells = v_cells[strm];
    if (part.n_tokens > cells.size()) {
        return -2;
    }
    const uint32_t free_cells = cells.size() - cells.get_used();
    uint32_t seq_exclusive_cells = 0;
    for (const auto & pc : cells.seq_pos_get(seq_id)) {
        if (cells.seq_count(pc.second) == 1) {
            ++seq_exclusive_cells;
        }
    }
    if ((uint64_t) part.n_tokens > (uint64_t) free_cells + (uint64_t) seq_exclusive_cells) {
        return -2;
    }
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        const auto & hl   = part.layers[i];
        auto * live_k = kv_l.k_stream[strm];
        if (!live_k || !hl.k_tensor ||
            hl.layer_idx != kv_l.il ||
            (int64_t) hl.n_embd_k != live_k->ne[0] ||
            hl.type_k != live_k->type ||
            hl.buft_k != kv_tensor_buft(live_k)) {
            return -1;
        }
    }
    return 0;
}

int32_t llama_kv_cache::restore_hydrated_idx_part_with_sinfo(
        llama_seq_id seq_id,
        const llama_kv_hydrated_part & part,
        uint32_t n_pos_per_embd_parent,
        const llama_token * tok_hist,
        const slot_info & sinfo_in) {
    const int32_t vrc = validate_restore_hydrated_idx_part(seq_id, part);
    if (vrc != 0) {
        return vrc;
    }
    const uint32_t n_tokens = part.n_tokens;
    if (sinfo_in.empty() || sinfo_in.n_stream() != 1 || sinfo_in.idxs[0].size() != n_tokens) {
        return -1;
    }
    const uint32_t strm = seq_to_stream[seq_id];
    if (sinfo_in.strm[0] != (llama_seq_id) strm) {
        return -1;
    }

    seq_rm(seq_id, -1, -1);

    const auto & cells = v_cells[strm];
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const uint32_t idx = sinfo_in.idxs[0][i];
        if (idx >= cells.size() || !cells.is_empty(idx)) {
            return -1;
        }
    }

    const uint32_t n_pos_pe = std::max<uint32_t>(1u, n_pos_per_embd_parent);
    llama_batch_allocr balloc(n_pos_pe);
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens, 1);
    ubatch.seq_id_unq[0] = seq_id;
    if (tok_hist != nullptr) {
        std::memcpy(ubatch.token, tok_hist, (size_t) n_tokens * sizeof(llama_token));
    } else {
        ubatch.token = nullptr;
    }
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_pos p = part.pos_offset + (llama_pos) i;
        for (uint32_t sec = 0; sec < n_pos_pe; ++sec) {
            ubatch.pos[(size_t) sec * n_tokens + i] = p;
        }
        ubatch.n_seq_id[i] = 1;
        ubatch.seq_id[i]   = &seq_id;
    }

    slot_info sinfo = sinfo_in;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.strm[0] = strm;
    apply_ubatch(sinfo, ubatch);

    bool committed = false;
    struct rollback_guard {
        llama_kv_cache  * self;
        llama_seq_id      seq_id;
        uint32_t          strm;
        const slot_info & sinfo;
        bool            & committed;
        ~rollback_guard() noexcept {
            if (!committed) {
                try {
                    self->state_clear(seq_id, strm, sinfo);
                } catch (...) {
                }
            }
        }
    } guard { this, seq_id, strm, sinfo, committed };

    struct cell_run {
        uint32_t cell_from;
        uint32_t cell_to;
        uint32_t tok_off;
    };
    std::vector<cell_run> runs;
    {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < n_tokens) {
            uint32_t i1 = i0 + 1;
            while (i1 < n_tokens && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1, i0});
            i0 = i1;
        }
    }

    const size_t n_copy_pairs = layers.size() * runs.size();
    ggml_init_params vparams = {
        /*.mem_size   =*/ (2u * n_copy_pairs + 4u) * ggml_tensor_overhead() + 4096u,
        /*.mem_buffer =*/ NULL,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr view_ctx(ggml_init(vparams));
    if (!view_ctx) {
        return -1;
    }

    std::vector<const ggml_tensor *> srcs;
    std::vector<ggml_tensor *>       dsts;
    srcs.reserve(n_copy_pairs);
    dsts.reserve(n_copy_pairs);

    for (size_t i = 0; i < layers.size(); ++i) {
        const auto & kv_l = layers[i];
        const auto & hl   = part.layers[i];
        ggml_tensor * live_k = kv_l.k_stream[strm];
        const size_t k_row_bytes = ggml_row_size(hl.type_k, hl.n_embd_k);
        for (const auto & r : runs) {
            const uint32_t rlen = r.cell_to - r.cell_from;
            const int64_t ne = (int64_t) rlen * hl.n_embd_k;
            ggml_tensor * sv = ggml_view_1d(view_ctx.get(), hl.k_tensor, ne, (size_t) r.tok_off * k_row_bytes);
            ggml_tensor * dv = ggml_view_1d(view_ctx.get(), live_k, ne, (size_t) r.cell_from * k_row_bytes);
            if (!sv || !dv || ggml_backend_view_init(sv) != GGML_STATUS_SUCCESS || ggml_backend_view_init(dv) != GGML_STATUS_SUCCESS) {
                return -1;
            }
            srcs.push_back(sv);
            dsts.push_back(dv);
        }
    }

    if (!srcs.empty()) {
        llama_memory_copy_tensors_n(srcs.data(), dsts.data(), srcs.size());
    }
    committed = true;
    return 0;
}

std::unique_ptr<llama_memory_hydrated_snapshot> llama_kv_cache::capture_hydrated_snapshot(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens) const {
    auto part = capture_hydrated_part(seq_id, pos_offset, n_tokens, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
    if (!part) {
        return nullptr;
    }
    auto snap = std::make_unique<llama_memory_hydrated_snapshot>();
    snap->kind        = LLAMA_HYDRATED_KV;
    snap->n_tokens    = n_tokens;
    snap->pos_offset  = pos_offset;
    snap->total_bytes = part->nbytes;
    snap->kv_base     = std::move(part);
    return snap;
}

int32_t llama_kv_cache::restore_hydrated_snapshot(
        llama_seq_id seq_id,
        const llama_memory_hydrated_snapshot & snap) {
    if (snap.kind != LLAMA_HYDRATED_KV || !snap.kv_base) {
        return -1;
    }
    return restore_hydrated_part_ex(seq_id, *snap.kv_base, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    bool any_cells_read = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        any_cells_read = true;

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }

    // For a per-sequence restore where the serialized sub-cache held zero cells across all streams (e.g. a global-only iSWA snapshot restoring over a destination that had SWA cells), clear the destination sequence once so stale sub-cache cells cannot survive restoration.
    if (seq_id != -1 && !any_cells_read) {
        seq_rm(seq_id, -1, -1);
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    // Always drop seq_id cell metadata even if a device memset throws on one layer.
    struct seq_rm_guard {
        llama_kv_cache * self;
        llama_seq_id     seq_id;
        ~seq_rm_guard() noexcept {
            try {
                self->seq_rm(seq_id, -1, -1);
            } catch (...) {
            }
        }
    } rm_guard { this, seq_id };

    // zero exclusively-owned runs directly without heap allocation so rollback destructors never throw
    uint32_t i = 0;
    while (i < cells.size()) {
        if (!cells.seq_has(i, seq_id) || cells.seq_count(i) != 1) {
            ++i;
            continue;
        }
        const uint32_t run_begin = i;
        while (i < cells.size() && cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            ++i;
        }
        const uint32_t run_len = i - run_begin;

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

            auto * k = layer.k_stream[strm];
            if (!k) {
                continue;
            }

            const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

            try {
                ggml_backend_tensor_memset(k, 0, run_begin * k_size_row, run_len * k_size_row);
            } catch (...) {
            }
        }

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            if (!v_trans) {
                const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

                try {
                    ggml_backend_tensor_memset(v, 0, run_begin * v_size_row, run_len * v_size_row);
                } catch (...) {
                }
            } else {
                const size_t v_size_el = ggml_type_size(v->type);

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    try {
                        ggml_backend_tensor_memset(v, 0, (run_begin + j * cells.size()) * v_size_el, run_len * v_size_el);
                    } catch (...) {
                    }
                }
            }
        }
    }
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        try {
            if (is_contiguous) {
                ggml_backend_tensor_memset(k, 0, sinfo.head() * k_size_row, cell_count * k_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    ggml_backend_tensor_memset(k, 0, sinfo.idxs[0][i] * k_size_row, k_size_row);
                }
            }
        } catch (...) {
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        try {
            if (!v_trans) {
                const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

                if (is_contiguous) {
                    ggml_backend_tensor_memset(v, 0, sinfo.head() * v_size_row, cell_count * v_size_row);
                } else {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        ggml_backend_tensor_memset(v, 0, sinfo.idxs[0][i] * v_size_row, v_size_row);
                    }
                }
            } else {
                const size_t v_size_el = ggml_type_size(v->type);

                if (is_contiguous) {
                    const uint32_t h = sinfo.head();

                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        ggml_backend_tensor_memset(v, 0, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                    }
                } else {
                    for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                        for (uint32_t i = 0; i < cell_count; ++i) {
                            ggml_backend_tensor_memset(v, 0, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                        }
                    }
                }
            }
        } catch (...) {
        }
    }
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_k_scale(int32_t il) const {
    return kv->get_k_scale(il);
}

ggml_tensor * llama_kv_cache_context::get_v_scale(int32_t il) const {
    return kv->get_v_scale(il);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::set_input_kpool(ggml_tensor * pool_idxs, ggml_tensor * pool_pos, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        const llama_ubatch * ubatch, uint32_t kpool) const {
    kv->set_input_kpool(pool_idxs, pool_pos, pool_mask, tail_idxs, ubatch, sinfos[i_cur], kpool, n_kv);
}

void llama_kv_cache_context::set_input_relative_pos(ggml_tensor * dst, const llama_ubatch * ubatch, uint32_t extent) const {
    kv->set_input_relative_pos(dst, ubatch, extent);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}
