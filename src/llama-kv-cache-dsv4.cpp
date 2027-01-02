#include "llama-kv-cache-dsv4.h"

#include "ggml-backend.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstring>
#include <map>
#include <stdexcept>

static constexpr uint32_t DSV4_CSA_RATIO = 4;
static constexpr uint32_t DSV4_HCA_RATIO = 128;

static constexpr uint32_t DSV4_STATE_MAGIC        = 0x34565344; // DSV4
static constexpr uint32_t DSV4_STATE_VERSION      = 2;          // 2: k-pools
static constexpr uint32_t DSV4_STATE_MODE_FULL    = 0;
static constexpr uint32_t DSV4_STATE_MODE_PARTIAL = 1;

static constexpr uint32_t DSV4_N_KV_PAD = 256;

static uint32_t dsv4_comp_size(uint32_t kv_size, uint32_t ratio) {
    return std::max<uint32_t>(1, (kv_size + ratio - 1)/ratio);
}

static void dsv4_make_k_only(llama_hparams & hparams) {
    // llama_kv_cache uses hparams.is_mla() to allocate K-only storage.
    hparams.n_embd_head_k_mla_impl = hparams.n_embd_head_k();
    hparams.n_embd_head_v_mla_impl = hparams.n_embd_head_k();
}

static int64_t dsv4_pad_n_kv(int64_t n) {
    return std::max<int64_t>(DSV4_N_KV_PAD, GGML_PAD(n, DSV4_N_KV_PAD));
}

// the graph groups the tokens of an equal split by sequence set, other ubatches are one group
static int64_t dsv4_n_slices(const llama_ubatch & ubatch) {
    if (ubatch.equal_seqs() && ubatch.n_seqs > 0 && ubatch.n_tokens % ubatch.n_seqs == 0) {
        return ubatch.n_seqs;
    }
    return 1;
}

// pools a ubatch can complete, per type: stable across decode steps of the same shape
static uint32_t dsv4_n_pool_bound(const llama_ubatch & ubatch, uint32_t ratio) {
    if (ratio <= 1) {
        return std::max<uint32_t>(1, ubatch.n_tokens);
    }
    const int64_t n_slices = dsv4_n_slices(ubatch);
    const int64_t n_tps    = ubatch.n_tokens/n_slices;
    return std::max<uint32_t>(1, (uint32_t) (n_slices*((n_tps + ratio - 1)/ratio)));
}

// the streams [strm, strm + n), for a view of their cells
static llama_kv_cache::slot_info dsv4_sinfo_stream(uint32_t strm, uint32_t n = 1) {
    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm + n - 1;
    sinfo.resize(n);
    for (uint32_t s = 0; s < n; ++s) {
        sinfo.strm[s] = (llama_seq_id) (strm + s);
        sinfo.idxs[s] = { 0 };
    }
    return sinfo;
}

//
// llama_dsv4_side
//

llama_dsv4_side::llama_dsv4_side(
        const llama_model & model,
                     bool   no_alloc,
                     bool   offload,
                 uint32_t   n_rows,
                 uint32_t   n_embd,
               const char * name,
        const llama_memory_i::layer_filter_cb & filter) :
    n_rows(n_rows),
    n_embd(n_embd),
    ctxs_bufs(no_alloc) {
    const llama_hparams & hparams = model.hparams;

    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*hparams.n_layer()*ggml_tensor_overhead()),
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

    for (uint32_t il = 0; il < hparams.n_layer(); ++il) {
        if (filter && !filter(il)) {
            continue;
        }

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();
        if (offload) {
            buft = ggml_backend_dev_buffer_type(model.dev_layer(il));
        }

        ggml_context * ctx = ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for the DSV4 side rows");
        }

        ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*n_embd, n_rows);
        ggml_format_name(t, "dsv4_%s_side_state_l%d", name, il);

        map_layer_ids[il] = (int32_t) layers.size();
        layers.push_back(t);
    }

    size_t total = 0;
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "DSV4 side rows");
        if (buf) {
            ggml_backend_buffer_clear(buf, 0);
            total += ggml_backend_buffer_get_size(buf);

            LLAMA_LOG_INFO("%s: %10s DSV4 %s side buffer size = %8.2f MiB\n",
                    __func__, ggml_backend_buffer_name(buf), name, ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
        }
    }

    LLAMA_LOG_INFO("%s: %s side rows = %u x 2*%u, layers = %zu, size = %7.2f MiB\n",
            __func__, name, n_rows, n_embd, layers.size(), total/1024.0/1024.0);
}

bool llama_dsv4_side::has_layer(int32_t il) const {
    return map_layer_ids.find(il) != map_layer_ids.end();
}

ggml_tensor * llama_dsv4_side::get(int32_t il) const {
    return layers[map_layer_ids.at(il)];
}

ggml_tensor * llama_dsv4_side::cpy(ggml_context * ctx, ggml_tensor * rows, ggml_tensor * idxs, int32_t il) const {
    ggml_tensor * t = get(il);
    GGML_ASSERT(rows->ne[0] == t->ne[0]);
    return ggml_set_rows(ctx, t, rows, idxs);
}

// runs of consecutive rows: [first, count]
static std::vector<std::pair<uint32_t, uint32_t>> dsv4_row_runs(const std::vector<uint32_t> & rows) {
    std::vector<std::pair<uint32_t, uint32_t>> res;
    for (uint32_t r : rows) {
        if (!res.empty() && res.back().first + res.back().second == r) {
            res.back().second++;
        } else {
            res.emplace_back(r, 1);
        }
    }
    return res;
}

void llama_dsv4_side::state_write_rows(llama_io_write_i & io, const std::vector<uint32_t> & rows) const {
    const uint32_t n_layer = (uint32_t) layers.size();
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_embd,  sizeof(n_embd));

    const auto runs = dsv4_row_runs(rows);
    for (ggml_tensor * t : layers) {
        for (const auto & [r0, n] : runs) {
            io.write_tensor(t, (size_t) r0*t->nb[1], (size_t) n*t->nb[1]);
        }
    }
}

void llama_dsv4_side::state_read_rows(llama_io_read_i & io, const std::vector<uint32_t> & rows) {
    uint32_t n_layer_ref;
    uint32_t n_embd_ref;
    io.read(&n_layer_ref, sizeof(n_layer_ref));
    io.read(&n_embd_ref,  sizeof(n_embd_ref));
    if (n_layer_ref != layers.size() || n_embd_ref != n_embd) {
        throw std::runtime_error("DSV4 side rows layout mismatch");
    }

    const auto runs = dsv4_row_runs(rows);
    for (ggml_tensor * t : layers) {
        for (const auto & [r0, n] : runs) {
            io.read_tensor(t, (size_t) r0*t->nb[1], (size_t) n*t->nb[1]);
        }
    }
}

void llama_dsv4_side::copy_rows(uint32_t src0, uint32_t dst0, uint32_t n) {
    std::vector<uint8_t> buf;
    for (ggml_tensor * t : layers) {
        if (t->buffer == nullptr || t->data == nullptr) {
            continue;
        }
        const size_t size = (size_t) n*t->nb[1];
        buf.resize(size);
        ggml_backend_tensor_get(t, buf.data(), (size_t) src0*t->nb[1], size);
        ggml_backend_tensor_set(t, buf.data(), (size_t) dst0*t->nb[1], size);
    }
}

void llama_dsv4_side::clear() {
    for (auto & [_, buf] : ctxs_bufs) {
        if (buf) {
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_dsv4_side::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [_, buf] : ctxs_bufs) {
        ret[ggml_backend_buffer_get_type(buf.get())] += ggml_backend_buffer_get_size(buf.get());
    }
    return ret;
}

//
// llama_kv_cache_dsv4
//

llama_kv_cache_dsv4::llama_kv_cache_dsv4(
        const llama_model & model,
                     bool   no_alloc,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
                 uint32_t   n_rs_seq,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse) :
    hparams_raw(model.hparams),
    hparams_csa(model.hparams),
    hparams_hca(model.hparams),
    hparams_lid(model.hparams),
    n_seq_max(n_seq_max),
    n_rs_seq(n_rs_seq),
    unified(unified),
    v41(model.arch == LLM_ARCH_DEEPSEEK41) {

    const layer_filter_cb filter_raw = [&](int32_t il) {
        return !filter || filter(il);
    };

    n_swa = model.hparams.n_swa;
    pruned_max.assign(n_seq_max, -1);

    // keep in step with the pruning of llm_build_deepseek41: the last layer that owns its KV, when the top-k
    // source is at or before it and no per-layer-embedding layer follows. disabled under swa_full so full rollback works
    if (v41 && !swa_full) {
        const auto & hp = model.hparams;
        const int32_t n_layer = (int32_t) hp.n_layer();
        int32_t il_last = -1;
        for (int32_t il = 0; il < n_layer; ++il) {
            if (hp.dsv41_kv_src[il] == il) {
                il_last = il;
            }
        }
        bool ok = il_last >= 0 && il_last + 1 < n_layer && hp.dsv41_cand_src <= il_last;
        for (int32_t il = il_last + 1; ok && il < n_layer; ++il) {
            ok = !hp.is_ple(il);
        }
        prune_layer = ok ? il_last : -1;
    }

    hparams_raw.n_layer_nextn = 0;
    hparams_csa.n_layer_nextn = 0;
    hparams_hca.n_layer_nextn = 0;
    hparams_lid.n_layer_nextn = 0;

    LLAMA_LOG_INFO("%s: creating DSV4 raw KV cache (%s)\n", __func__, unified ? "unified" : "one stream per sequence");

    dsv4_make_k_only(hparams_raw);

    // the window cache also holds the side rows: it keeps a cell until no pool can still need it, plus n_rs_seq
    // extra positions so a speculative rollback never loses its window to SWA eviction (including when another
    // sequence fills a unified window in the same batch); the attention mask applies the model's window
    {
        const uint32_t ratio_max = model.arch == LLM_ARCH_DEEPSEEK41 ? 2u : std::max(2*DSV4_CSA_RATIO, DSV4_HCA_RATIO);
        hparams_raw.n_swa = std::max(hparams_raw.n_swa, ratio_max) + n_rs_seq;
    }

    kv_raw = std::make_unique<llama_kv_cache_iswa>(
            model, no_alloc, hparams_raw, type_k, type_v,
            v_trans, offload, swa_full, unified, kv_size, n_seq_max, n_ubatch,
            nullptr, filter_raw, reuse, nullptr);

    // V4.1: CSA slot = ratio 2, HCA slot = ratio 1, no overlap and no indexer compressor; the index K is stored
    // next to the compressed KV ([kv | index K]) and only the KV source layers own rows
    ratio_csa = v41 ? 2u : DSV4_CSA_RATIO;
    ratio_hca = v41 ? 1u : DSV4_HCA_RATIO;

    const uint32_t n_embd_head = model.hparams.n_embd_head_k();

    if (v41) {
        const uint32_t n_embd_comp = n_embd_head + model.hparams.indexer_head_size;
        for (llama_hparams * hp : { &hparams_csa, &hparams_hca }) {
            std::fill(hp->n_head_kv_arr.begin(), hp->n_head_kv_arr.end(), 1);
            hp->n_embd_head_k_full = n_embd_comp;
            hp->n_embd_head_v_full = n_embd_comp;
            hp->n_embd_head_k_swa  = n_embd_comp;
            hp->n_embd_head_v_swa  = n_embd_comp;
        }
    }

    dsv4_make_k_only(hparams_csa);
    dsv4_make_k_only(hparams_hca);

    std::fill(hparams_lid.n_head_kv_arr.begin(), hparams_lid.n_head_kv_arr.end(), 1);
    hparams_lid.n_embd_head_k_full = model.hparams.indexer_head_size;
    hparams_lid.n_embd_head_v_full = model.hparams.indexer_head_size;
    hparams_lid.n_embd_head_k_swa  = model.hparams.indexer_head_size;
    hparams_lid.n_embd_head_v_swa  = model.hparams.indexer_head_size;
    hparams_lid.rope_type          = LLAMA_ROPE_TYPE_NEOX;
    dsv4_make_k_only(hparams_lid);

    // V4.1 cross-layer KV sharing: a compressed layer reads the storage of its kv source or, when the source is on
    // another device (layer split), of a per-device mirror fed with the source's new rows, so the whole cache never
    // crosses devices. no mirrors without offload
    const uint32_t n_layer = model.hparams.n_layer();
    comp_read.assign(n_layer, -1);
    comp_il_src.resize(n_layer);
    for (uint32_t il = 0; il < n_layer; ++il) {
        const int32_t src = v41 ? model.hparams.dsv41_kv_src[il] : (int32_t) il;
        comp_il_src[il] = src >= 0 ? src : (int32_t) il;
        if (model.hparams.dsv4_compress_ratios[il] == 0) {
            continue;
        }
        comp_read[il] = src;
        if (src == (int32_t) il || !offload || model.dev_layer(src) == model.dev_layer(il)) {
            continue;
        }
        // the first layer of this source on this device holds the mirror
        comp_read[il] = il;
        for (int32_t j = src + 1; j < (int32_t) il; ++j) {
            if (comp_read[j] == j && comp_il_src[j] == src && model.dev_layer(j) == model.dev_layer(il)) {
                comp_read[il] = j;
                break;
            }
        }
    }

    // compressed-KV storage: kv sources and mirrors; compressor (side rows): kv sources only
    const auto is_comp_owner = [&](int32_t il, uint32_t ratio) {
        return model.hparams.dsv4_compress_ratios[il] == ratio && comp_read[il] == (int32_t) il;
    };

    const auto is_state_owner = [&](int32_t il, uint32_t ratio) {
        if (model.hparams.dsv4_compress_ratios[il] != ratio) {
            return false;
        }
        return !v41 || model.hparams.dsv41_kv_src[il] == il;
    };

    const layer_filter_cb filter_csa = [&](int32_t il) { return (!filter || filter(il)) && is_comp_owner(il, ratio_csa); };
    const layer_filter_cb filter_hca = [&](int32_t il) { return (!filter || filter(il)) && is_comp_owner(il, ratio_hca); };
    const layer_filter_cb filter_lid = [&](int32_t il) { return !v41 && filter_csa(il); };

    const layer_filter_cb filter_side_csa = [&](int32_t il) { return (!filter || filter(il)) && is_state_owner(il, ratio_csa); };
    const layer_filter_cb filter_side_hca = [&](int32_t il) { return ratio_hca > 1 && (!filter || filter(il)) && is_state_owner(il, ratio_hca); };
    const layer_filter_cb filter_side_lid = [&](int32_t il) { return !v41 && filter_side_csa(il); };

    // a unified cache holds the pools of all sequences in one stream: one per block of the context, plus the
    // blocks a sequence holds alone around the position where it left a shared prefix
    const auto comp_size = [&](uint32_t ratio) {
        const uint32_t n_extra = unified ? 2*n_seq_max + 2 : 2;
        return GGML_PAD(dsv4_comp_size(kv_size, ratio) + n_extra, DSV4_N_KV_PAD);
    };

    LLAMA_LOG_INFO("%s: creating DSV4 CSA pool cache, size = %u cells\n", __func__, comp_size(ratio_csa));
    kv_csa = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_csa, type_k, type_v,
            v_trans, offload, unified, comp_size(ratio_csa), n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter_csa, nullptr, nullptr);

    LLAMA_LOG_INFO("%s: creating DSV4 HCA pool cache, size = %u cells\n", __func__, comp_size(ratio_hca));
    kv_hca = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_hca, type_k, type_v,
            v_trans, offload, unified, comp_size(ratio_hca), n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter_hca, nullptr, nullptr);

    LLAMA_LOG_INFO("%s: creating DSV4 lightning-indexer pool cache, size = %u cells\n", __func__, comp_size(ratio_csa));
    kv_lid = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams_lid, type_k, type_v,
            v_trans, offload, unified, comp_size(ratio_csa), n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, nullptr, filter_lid, nullptr, nullptr);

    // one side row per raw window cell, the same global row as the raw K
    const llama_kv_cache * swa = kv_raw->get_swa();
    const uint32_t n_side_rows = swa->get_size()*swa->get_n_stream();

    side_csa = std::make_unique<llama_dsv4_side>(model, no_alloc, offload, n_side_rows,
            v41 ? n_embd_head : 2*n_embd_head, "csa", filter_side_csa);
    side_hca = std::make_unique<llama_dsv4_side>(model, no_alloc, offload, n_side_rows,
            n_embd_head, "hca", filter_side_hca);
    side_lid = std::make_unique<llama_dsv4_side>(model, no_alloc, offload, n_side_rows,
            2*model.hparams.indexer_head_size, "lid", filter_side_lid);

    // the members of a pool must still be in the window when its last token arrives
    for (const comp_type & t : { get_type_csa(), get_type_hca() }) {
        if (t.side && t.n_members() > hparams_raw.n_swa) {
            throw std::runtime_error("DSV4: pool members span more positions than the attention window");
        }
    }
}

llama_kv_cache_dsv4::comp_type llama_kv_cache_dsv4::get_type_csa() const {
    comp_type res;
    res.ratio   = ratio_csa;
    res.overlap = !v41;
    res.kv      = kv_csa.get();
    res.side    = side_csa.get();
    return res;
}

llama_kv_cache_dsv4::comp_type llama_kv_cache_dsv4::get_type_hca() const {
    comp_type res;
    res.ratio   = ratio_hca;
    res.overlap = false;
    res.kv      = kv_hca.get();
    res.side    = ratio_hca > 1 ? side_hca.get() : nullptr;
    return res;
}

bool llama_kv_cache_dsv4::is_out_of_window(llama_pos p, llama_pos p_min) const {
    return p < p_min && llama_hparams::is_masked_swa(n_swa, hparams_raw.swa_type, p, p_min);
}

uint32_t llama_kv_cache_dsv4::get_span() const {
    uint32_t span = std::max<uint32_t>(1, n_swa);
    for (const comp_type & t : { get_type_csa(), get_type_hca() }) {
        span = std::max(span, t.n_members());
    }
    return span - 1;
}

// Engram hashes the n-gram ending at each token, so a token shared by several sequences (llama-batched prompt)
// is well-defined only if all of them agree on its predecessors; returns false (and logs) otherwise
static bool dsv41_shared_history_ok(const llama_batch & batch, const llama_kv_cache * kv, uint32_t n_hist) {
    if (n_hist == 0 || !batch.token || !batch.n_seq_id) {
        return true;
    }

    bool any_shared = false;
    for (int32_t i = 0; i < batch.n_tokens && !any_shared; ++i) {
        any_shared = batch.n_seq_id[i] > 1;
    }
    if (!any_shared) {
        return true;
    }

    std::map<std::pair<llama_seq_id, llama_pos>, llama_token> in_batch;
    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        for (int32_t s = 0; s < batch.n_seq_id[i]; ++s) {
            in_batch[{ batch.seq_id[i][s], batch.pos[i] }] = batch.token[i];
        }
    }

    const auto tok_at = [&](llama_seq_id seq_id, llama_pos p) -> llama_token {
        // batch first: the batch continues the cache
        auto it = in_batch.upper_bound({ seq_id, p });
        if (it != in_batch.begin()) {
            --it;
            if (it->first.first == seq_id) {
                return it->second;
            }
        }
        return kv ? kv->get_cells(seq_id).seq_pos_tok_le(seq_id, p) : LLAMA_TOKEN_NULL;
    };

    for (int32_t i = 0; i < batch.n_tokens; ++i) {
        if (batch.n_seq_id[i] <= 1) {
            continue;
        }
        for (uint32_t d = 1; d <= n_hist; ++d) {
            const llama_pos p = batch.pos[i] - (llama_pos) d;
            if (p < 0) {
                break;
            }
            const llama_token t0 = tok_at(batch.seq_id[i][0], p);
            for (int32_t s = 1; s < batch.n_seq_id[i]; ++s) {
                const llama_token ts = tok_at(batch.seq_id[i][s], p);
                if (ts != t0) {
                    LLAMA_LOG_ERROR("%s: token %d at pos %d is shared by seq %d and seq %d, whose Engram n-gram histories "
                            "differ at pos %d (%d vs %d); decode such tokens per sequence\n", __func__,
                            i, batch.pos[i], batch.seq_id[i][0], batch.seq_id[i][s], p, t0, ts);
                    return false;
                }
            }
        }
    }

    return true;
}

namespace {

// the global raw row of (seq, pos): the tokens of the batch placed so far, then the cells before the batch.
// pool members are less than n_swa positions behind the token that completes the pool, so their cells are not
// reused by the batch before that token
struct dsv4_raw_lookup {
    const llama_kv_cache * swa;
    std::map<std::pair<llama_seq_id, llama_pos>, int32_t> batch;

    int32_t get(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return -1;
        }
        auto it = batch.find({ seq_id, pos });
        if (it != batch.end()) {
            return it->second;
        }
        const auto & cells = swa->get_cells(seq_id);
        const auto & sp    = cells.seq_pos_get(seq_id);
        auto jt = sp.lower_bound({ pos, 0u });
        if (jt != sp.end() && jt->first == pos) {
            return (int32_t) (swa->get_stream(seq_id)*swa->get_size() + jt->second);
        }
        return -1;
    }
};

// cells of a pool cache that are free before the batch and not taken by the batch so far
struct dsv4_shadow {
    std::vector<std::vector<uint8_t>> used; // [n_stream][size]

    explicit dsv4_shadow(const llama_kv_cache * kv) {
        const uint32_t n_stream = kv->get_n_stream();
        used.resize(n_stream);
        for (uint32_t s = 0; s < n_stream; ++s) {
            // in a split cache sequence s lives in stream s
            const auto & cells = kv->get_cells(n_stream > 1 ? (llama_seq_id) s : 0);
            used[s].resize(cells.size());
            for (uint32_t i = 0; i < cells.size(); ++i) {
                used[s][i] = !cells.is_empty(i);
            }
        }
    }

    // lowest free cell, -1 if none
    int64_t take(uint32_t strm, bool mark) {
        auto & u = used[strm];
        for (uint32_t i = 0; i < u.size(); ++i) {
            if (!u[i]) {
                if (mark) {
                    u[i] = 1;
                }
                return i;
            }
        }
        return -1;
    }
};

}

// pools of one type for one ubatch; false if the pool cache is full
static bool dsv4_plan_pools(
        const llama_ubatch & ubatch,
        const std::vector<int32_t> & token_row, // [n_tokens] raw row of each token
        const dsv4_raw_lookup & lookup,
        const llama_kv_cache_dsv4::comp_type & type,
        dsv4_shadow & shadow,
        llama_kv_cache_dsv4_context::pool_plan & plan) {
    const uint32_t ratio     = type.ratio;
    const uint32_t n_members = type.n_members();
    const bool     from_cur  = type.side == nullptr;

    plan = {};
    plan.state_pos.resize(ubatch.n_tokens);

    struct pool {
        llama_pos b;
        std::vector<int32_t> members;
        std::vector<llama_seq_id> seqs;
    };
    std::vector<pool> pools;
    std::map<std::pair<llama_pos, std::vector<int32_t>>, size_t> pool_of;

    std::vector<int32_t> members(n_members);
    for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
        const llama_pos pos = ubatch.pos[i];
        plan.state_pos[i] = (int32_t) (pos % ratio);

        if ((pos + 1) % ratio != 0) {
            continue;
        }

        const llama_pos b = pos/ratio;
        for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
            const llama_seq_id seq_id = ubatch.seq_id[i][s];
            if (from_cur) {
                members[0] = (int32_t) i;
            } else {
                // a member before position 0 (or not in the window) reads the token's own row, masked out below
                const llama_pos p0 = (b + 1)*ratio - n_members;
                for (uint32_t m = 0; m < n_members; ++m) {
                    members[m] = lookup.get(seq_id, p0 + (llama_pos) m);
                }
                GGML_ASSERT(members[n_members - 1] >= 0);
                for (uint32_t m = 0; m < n_members; ++m) {
                    members[m] = members[m] >= 0 ? members[m] : -1 - members[n_members - 1];
                }
            }

            auto [it, inserted] = pool_of.try_emplace({ b, members }, pools.size());
            if (inserted) {
                pools.push_back({ b, members, {} });
            }
            pools[it->second].seqs.push_back(seq_id);
        }
    }

    const uint32_t n_pool = std::max<uint32_t>((uint32_t) pools.size(), dsv4_n_pool_bound(ubatch, ratio));

    // own halves after all the previous halves (overlap), see build_overlap_compressed_kv
    const uint32_t n_half = type.overlap ? ratio : n_members;
    std::vector<int32_t> reads_prev;
    std::vector<int32_t> reads_own;

    // missing members are stored as -1 - row
    const auto add = [&](std::vector<int32_t> & dst, std::vector<int32_t>::const_iterator b, std::vector<int32_t>::const_iterator e) {
        for (auto it = b; it != e; ++it) {
            dst.push_back(*it);
        }
    };

    const llama_kv_cache * kv = type.kv;
    for (const pool & p : pools) {
        const uint32_t strm = kv->get_stream(p.seqs[0]);
        const int64_t  idx  = shadow.take(strm, true);
        if (idx < 0) {
            LLAMA_LOG_ERROR("%s: the DSV4 pool cache (ratio %u) is full\n", __func__, ratio);
            return false;
        }

        plan.cells.push_back({ strm, (uint32_t) idx, p.b, p.seqs });
        plan.write_idxs.push_back((int64_t) strm*kv->get_size() + idx);
        plan.write_pos .push_back((int32_t) (p.b*ratio));

        if (type.overlap) {
            add(reads_prev, p.members.begin(), p.members.begin() + ratio);
        }
        add(reads_own, p.members.end() - n_half, p.members.end());
    }

    if (pools.size() < n_pool) {
        // padding: computed from a real row (no NaN from an all -inf softmax), written to a free cell, never visible
        const uint32_t strm = ubatch.n_tokens > 0 ? kv->get_stream(ubatch.seq_id[0][0]) : 0;
        const int64_t  idx  = shadow.take(strm, false);
        if (idx < 0) {
            LLAMA_LOG_ERROR("%s: the DSV4 pool cache (ratio %u) has no free cell for the padding\n", __func__, ratio);
            return false;
        }
        const int32_t src = from_cur ? 0 : token_row[0];
        for (size_t k = pools.size(); k < n_pool; ++k) {
            plan.write_idxs.push_back((int64_t) strm*kv->get_size() + idx);
            plan.write_pos .push_back(0);
            if (type.overlap) {
                reads_prev.insert(reads_prev.end(), ratio, src);
            }
            reads_own.insert(reads_own.end(), n_half, src);
        }
    }

    plan.read_idxs = std::move(reads_prev);
    plan.read_idxs.insert(plan.read_idxs.end(), reads_own.begin(), reads_own.end());

    if (!from_cur) {
        plan.read_mask.resize(plan.read_idxs.size());
        for (size_t k = 0; k < plan.read_idxs.size(); ++k) {
            const bool missing = plan.read_idxs[k] < 0;
            plan.read_mask[k] = missing ? -INFINITY : 0.0f;
            if (missing) {
                plan.read_idxs[k] = -1 - plan.read_idxs[k];
            }
        }
    }

    return true;
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    GGML_UNUSED(embd_all);

    if (hparams_raw.ple_n_heads > 0 &&
        !dsv41_shared_history_ok(balloc.get_batch(), kv_raw->get_swa(), hparams_raw.ple_ngram_size - 1)) {
        return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
    }

    do {
        balloc.split_reset();

        // [TAG_RECURRENT_ROLLBACK_SPLITS]
        // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
        std::vector<llama_ubatch> ubatches;
        while (true) {
            llama_ubatch ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            if (ubatch.n_tokens == 0) {
                break;
            }
            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            break;
        }

        auto sinfos_base = kv_raw->get_base()->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        const llama_kv_cache * swa = kv_raw->get_swa();

        auto sinfos_swa = kv_raw->get_swa()->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        dsv4_raw_lookup lookup { swa, {} };
        dsv4_shadow shadow_csa(kv_csa.get());
        dsv4_shadow shadow_hca(kv_hca.get());

        std::vector<llama_kv_cache_dsv4_context::pool_plan> plans_csa(ubatches.size());
        std::vector<llama_kv_cache_dsv4_context::pool_plan> plans_hca(ubatches.size());

        bool ok = true;
        for (size_t u = 0; u < ubatches.size() && ok; ++u) {
            const llama_ubatch & ubatch = ubatches[u];
            const auto & sinfo = sinfos_swa[u];

            std::vector<int32_t> token_row(ubatch.n_tokens);
            for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
                for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
                    const uint32_t i   = s*sinfo.size() + ii;
                    const int32_t  row = (int32_t) (sinfo.strm[s]*swa->get_size() + sinfo.idxs[s][ii]);
                    token_row[i] = row;
                    for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
                        lookup.batch[{ ubatch.seq_id[i][k], ubatch.pos[i] }] = row;
                    }
                }
            }

            ok = ok && dsv4_plan_pools(ubatch, token_row, lookup, get_type_csa(), shadow_csa, plans_csa[u]);
            ok = ok && dsv4_plan_pools(ubatch, token_row, lookup, get_type_hca(), shadow_hca, plans_hca[u]);
        }
        if (!ok) {
            break;
        }

        return std::make_unique<llama_kv_cache_dsv4_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches),
                std::move(plans_csa), std::move(plans_hca));
    } while (false);

    return std::make_unique<llama_kv_cache_dsv4_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_full() {
    return std::make_unique<llama_kv_cache_dsv4_context>(this);
}

llama_memory_context_ptr llama_kv_cache_dsv4::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_dsv4_context>(this, lctx, optimize);
}

bool llama_kv_cache_dsv4::get_can_shift() const {
    // pools are rotated at their block position when computed: no shift
    return false;
}

void llama_kv_cache_dsv4::set_pruned(llama_seq_id seq_id, llama_pos pos) {
    pruned_max[seq_id] = std::max(pruned_max[seq_id], pos);
}

void llama_kv_cache_dsv4::clear(bool data) {
    std::fill(pruned_max.begin(), pruned_max.end(), -1);

    kv_raw->clear(data);
    kv_csa->clear(data);
    kv_hca->clear(data);
    kv_lid->clear(data);

    if (data) {
        side_csa->clear();
        side_hca->clear();
        side_lid->clear();
    }
}

void llama_kv_cache_dsv4::pools_rm(llama_seq_id seq_id, llama_pos p0) {
    // a pool of block b holds positions up to (b + 1)*ratio - 1: it goes when that reaches p0
    const auto rm = [&](llama_kv_cache * kv, uint32_t ratio) {
        kv->seq_rm(seq_id, p0 <= 0 ? -1 : p0/(llama_pos) ratio, -1);
    };
    rm(kv_csa.get(), ratio_csa);
    rm(kv_lid.get(), ratio_csa);
    rm(kv_hca.get(), ratio_hca);
}

bool llama_kv_cache_dsv4::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (p1 >= 0) {
        // only a suffix can go
        if (seq_id < 0 || p1 <= seq_pos_max(seq_id)) {
            return false;
        }
    }

    if (seq_id < 0) {
        if (p0 > 0) {
            bool res = true;
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max; ++s) {
                res = seq_rm(s, p0, -1) && res;
            }
            return res;
        }
        kv_raw->seq_rm(-1, -1, -1);
        pools_rm(-1, -1);
        std::fill(pruned_max.begin(), pruned_max.end(), -1);
        return true;
    }

    if (p0 <= 0) {
        kv_raw->seq_rm(seq_id, -1, -1);
        pools_rm(seq_id, -1);
        pruned_max[seq_id] = -1;
        return true;
    }

    const llama_pos pos_max = kv_raw->seq_pos_max(seq_id);
    if (p0 > pos_max) {
        return true;
    }

    if (p0 < seq_rm_min(seq_id)) {
        return false;
    }

    if (!kv_raw->seq_rm(seq_id, p0, -1)) {
        return false;
    }
    pools_rm(seq_id, p0);

    return true;
}

void llama_kv_cache_dsv4::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "DSV4 only supports full sequence copies");

    if (seq_id_src == seq_id_dst) {
        return;
    }

    pruned_max[seq_id_dst] = std::max(pruned_max[seq_id_dst], pruned_max[seq_id_src]);

    kv_raw->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_csa->seq_cp(seq_id_src, seq_id_dst, -1, -1);
    kv_hca->seq_cp(seq_id_src, seq_id_dst, -1, -1);
    kv_lid->seq_cp(seq_id_src, seq_id_dst, -1, -1);

    // one stream per sequence: the window cells of dst are a copy of src's stream, so are its side rows
    const llama_kv_cache * swa = kv_raw->get_swa();
    if (swa->get_n_stream() > 1) {
        const uint32_t size = swa->get_size();
        const uint32_t s0   = swa->get_stream(seq_id_src);
        const uint32_t s1   = swa->get_stream(seq_id_dst);
        if (s0 != s1) {
            for (llama_dsv4_side * side : { side_csa.get(), side_hca.get(), side_lid.get() }) {
                side->copy_rows(s0*size, s1*size, size);
            }
        }
    }
}

void llama_kv_cache_dsv4::seq_keep(llama_seq_id seq_id) {
    for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max; ++s) {
        if (s != seq_id) {
            pruned_max[s] = -1;
        }
    }

    kv_raw->seq_keep(seq_id);
    kv_csa->seq_keep(seq_id);
    kv_hca->seq_keep(seq_id);
    kv_lid->seq_keep(seq_id);
}

void llama_kv_cache_dsv4::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_raw->seq_add(seq_id, p0, p1, shift);
}

void llama_kv_cache_dsv4::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_raw->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_kv_cache_dsv4::seq_rm_min(llama_seq_id seq_id) const {
    // the next token at p0 attends to the window behind it and may complete a block whose members are there:
    // the window must still hold them, and the attention window must not reach a pruned position
    const llama_pos pos_min = kv_raw->get_swa()->seq_pos_min(seq_id);
    if (pos_min < 0) {
        return pos_min;
    }
    llama_pos res = pos_min > 0 ? pos_min + (llama_pos) get_span() : 0;
    if (pruned_max[seq_id] >= 0) {
        res = std::max(res, pruned_max[seq_id] + (llama_pos) n_swa);
    }
    return res;
}

llama_pos llama_kv_cache_dsv4::seq_pos_min(llama_seq_id seq_id) const {
    // what a rollback can reach, not the oldest cell: the base of the raw cache keeps every position
    const llama_pos res = seq_rm_min(seq_id);
    return res < 0 ? res : std::min(res, kv_raw->seq_pos_max(seq_id));
}

llama_pos llama_kv_cache_dsv4::seq_pos_max(llama_seq_id seq_id) const {
    return kv_raw->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_dsv4::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_raw->memory_breakdown();
    const auto add = [&](const std::map<ggml_backend_buffer_type_t, size_t> & other) {
        for (const auto & [buft, size] : other) {
            mb[buft] += size;
        }
    };
    add(kv_csa->memory_breakdown());
    add(kv_hca->memory_breakdown());
    add(kv_lid->memory_breakdown());
    add(side_csa->memory_breakdown());
    add(side_hca->memory_breakdown());
    add(side_lid->memory_breakdown());
    return mb;
}

std::vector<uint32_t> llama_kv_cache_dsv4::state_rows(llama_seq_id seq_id) const {
    // same cells and order as llama_kv_cache::state_write of the window cache
    const llama_kv_cache * swa = kv_raw->get_swa();

    std::vector<uint32_t> res;
    for (uint32_t s = 0; s < swa->get_n_stream(); ++s) {
        const auto & cells = swa->get_cells(swa->get_n_stream() > 1 ? (llama_seq_id) s : 0);
        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (cells.is_empty(i) || (seq_id != -1 && !cells.seq_has(i, seq_id))) {
                continue;
            }
            if (seq_id != -1 && !swa->get_swa_keep_all() && llama_hparams::is_masked_swa(hparams_raw.n_swa, hparams_raw.swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id))) {
                continue;
            }
            res.push_back(s*swa->get_size() + i);
        }
    }
    return res;
}

void llama_kv_cache_dsv4::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    const bool partial_only = flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

    const uint32_t magic   = DSV4_STATE_MAGIC;
    const uint32_t version = DSV4_STATE_VERSION;
    const uint32_t mode    = partial_only ? DSV4_STATE_MODE_PARTIAL : DSV4_STATE_MODE_FULL;

    io.write(&magic,   sizeof(magic));
    io.write(&version, sizeof(version));
    io.write(&mode,    sizeof(mode));

    for (llama_seq_id s = seq_id < 0 ? 0 : seq_id; s < (seq_id < 0 ? (llama_seq_id) n_seq_max : seq_id + 1); ++s) {
        io.write(&pruned_max[s], sizeof(llama_pos));
    }

    kv_raw->get_base()->state_write(io, seq_id, flags);
    kv_raw->get_swa ()->state_write(io, seq_id, flags);

    const std::vector<uint32_t> rows = io.layout_only() ? std::vector<uint32_t>() : state_rows(seq_id);
    const uint32_t n_rows = (uint32_t) rows.size();
    io.write(&n_rows, sizeof(n_rows));
    side_csa->state_write_rows(io, rows);
    side_hca->state_write_rows(io, rows);
    side_lid->state_write_rows(io, rows);

    if (!partial_only) {
        kv_csa->state_write(io, seq_id, flags);
        kv_hca->state_write(io, seq_id, flags);
        kv_lid->state_write(io, seq_id, flags);
    }
}

void llama_kv_cache_dsv4::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    uint32_t magic;
    uint32_t version;
    uint32_t mode;

    io.read(&magic,   sizeof(magic));
    io.read(&version, sizeof(version));
    if (magic != DSV4_STATE_MAGIC) {
        throw std::runtime_error("DSV4 state magic mismatch");
    }
    if (version != DSV4_STATE_VERSION) {
        throw std::runtime_error("DSV4 state version mismatch");
    }
    io.read(&mode, sizeof(mode));
    if (mode != DSV4_STATE_MODE_FULL && mode != DSV4_STATE_MODE_PARTIAL) {
        throw std::runtime_error("DSV4 state mode mismatch");
    }

    const bool partial_only = mode == DSV4_STATE_MODE_PARTIAL;
    if (partial_only != !!(flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
        throw std::runtime_error("DSV4 state flags mismatch");
    }

    for (llama_seq_id s = seq_id < 0 ? 0 : seq_id; s < (seq_id < 0 ? (llama_seq_id) n_seq_max : seq_id + 1); ++s) {
        io.read(&pruned_max[s], sizeof(llama_pos));
    }

    kv_raw->get_base()->state_read(io, seq_id, flags);

    llama_kv_cache * swa = kv_raw->get_swa();

    llama_kv_cache::slot_info_vec_t sinfos;
    swa->state_read_sinfo(io, seq_id, flags, &sinfos, nullptr);

    std::vector<uint32_t> rows;
    for (const auto & sinfo : sinfos) {
        if (sinfo.empty()) {
            continue;
        }
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            for (uint32_t idx : sinfo.idxs[s]) {
                rows.push_back(sinfo.strm[s]*swa->get_size() + idx);
            }
        }
    }

    uint32_t n_rows;
    io.read(&n_rows, sizeof(n_rows));
    if (n_rows != rows.size()) {
        throw std::runtime_error("DSV4 state side row count mismatch");
    }
    side_csa->state_read_rows(io, rows);
    side_hca->state_read_rows(io, rows);
    side_lid->state_read_rows(io, rows);

    if (!partial_only) {
        kv_csa->state_read(io, seq_id, flags);
        kv_hca->state_read(io, seq_id, flags);
        kv_lid->state_read(io, seq_id, flags);
    } else {
        // the window went back to the checkpoint: trim the base cache and the pools to match
        const auto trim = [&](llama_seq_id s) {
            const llama_pos p_cut = kv_raw->seq_pos_max(s) + 1;
            kv_raw->get_base()->seq_rm(s, p_cut, -1);
            pools_rm(s, p_cut);
        };
        if (seq_id >= 0) {
            trim(seq_id);
        } else {
            for (llama_seq_id s = 0; s < (llama_seq_id) n_seq_max; ++s) {
                trim(s);
            }
        }
    }
}

//
// llama_kv_cache_dsv4_context
//

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(llama_memory_status status) :
    status(status),
    ctx_raw(this),
    ctx_csa(this, 0),
    ctx_hca(this, 1),
    ctx_lid(this, 2) {
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(llama_kv_cache_dsv4 * kv) :
    kv(kv),
    status(LLAMA_MEMORY_STATUS_SUCCESS),
    reserve(true),
    ctx_raw(this),
    ctx_csa(this, 0),
    ctx_hca(this, 1),
    ctx_lid(this, 2) {
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        llama_context * lctx,
        bool optimize) :
    kv(kv),
    status(LLAMA_MEMORY_STATUS_NO_UPDATE),
    ctx_raw(this),
    ctx_csa(this, 0),
    ctx_hca(this, 1),
    ctx_lid(this, 2) {
    ctx_upd.push_back(kv->get_raw()->init_update(lctx, optimize));
    ctx_upd.push_back(kv->get_csa()->init_update(lctx, optimize));
    ctx_upd.push_back(kv->get_hca()->init_update(lctx, optimize));
    ctx_upd.push_back(kv->get_lid()->init_update(lctx, optimize));
    for (const auto & c : ctx_upd) {
        status = llama_memory_status_combine(status, c->get_status());
    }
}

llama_kv_cache_dsv4_context::llama_kv_cache_dsv4_context(
        llama_kv_cache_dsv4 * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_swa,
        std::vector<llama_ubatch> ubatches,
        std::vector<pool_plan> plans_csa,
        std::vector<pool_plan> plans_hca) :
    kv(kv),
    status(LLAMA_MEMORY_STATUS_SUCCESS),
    sinfos_base(std::move(sinfos_base)),
    sinfos_swa(std::move(sinfos_swa)),
    ubatches(std::move(ubatches)),
    plans_csa(std::move(plans_csa)),
    plans_hca(std::move(plans_hca)),
    ctx_raw(this),
    ctx_csa(this, 0),
    ctx_hca(this, 1),
    ctx_lid(this, 2) {
    const uint32_t n_seq_max = kv->get_n_seq_max();
    std::vector<llama_pos> p_min_v(n_seq_max, INT32_MAX);
    std::vector<llama_pos> p_max_v(n_seq_max, -1);
    std::vector<llama_pos> out_v(n_seq_max, INT32_MAX);
    for (const auto & ub : this->ubatches) {
        for (uint32_t j = 0; j < ub.n_tokens; j++) {
            for (int32_t s = 0; s < ub.n_seq_id[j]; s++) {
                const llama_seq_id seq_id = ub.seq_id[j][s];
                p_min_v[seq_id] = std::min(p_min_v[seq_id], ub.pos[j]);
                p_max_v[seq_id] = std::max(p_max_v[seq_id], ub.pos[j]);
                if (ub.output && ub.output[j] != 0) {
                    out_v[seq_id] = std::min(out_v[seq_id], ub.pos[j]);
                }
            }
        }
    }
    for (uint32_t i = 0; i < n_seq_max; i++) {
        if (out_v[i] == INT32_MAX && p_max_v[i] != -1) {
            out_v[i] = p_max_v[i];
        }
    }
    output_pos = std::move(out_v);
    p_min      = std::move(p_min_v);
}

llama_kv_cache_dsv4_context::~llama_kv_cache_dsv4_context() = default;

bool llama_kv_cache_dsv4_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

// put the pools of a plan into a pool cache, one apply per stream
static void dsv4_apply_pools(llama_kv_cache * kv, const llama_kv_cache_dsv4_context::pool_plan & plan) {
    std::map<uint32_t, std::vector<const llama_kv_cache_dsv4_context::pool_plan::cell *>> by_strm;
    for (const auto & c : plan.cells) {
        by_strm[c.strm].push_back(&c);
    }

    for (const auto & [strm, cells] : by_strm) {
        auto data = std::make_shared<llama_ubatch::data_t>();

        const uint32_t n = (uint32_t) cells.size();

        data->pos.resize(n);
        data->n_seq_id.resize(n);
        data->output.assign(n, 0);
        data->seq_idx.assign(LLAMA_MAX_SEQ, -1);

        size_t n_seq_total = 0;
        for (const auto * c : cells) {
            n_seq_total += c->seqs.size();
        }
        data->seq_id_data.reserve(n_seq_total);
        data->seq_id.resize(n);

        std::vector<bool> seen(LLAMA_MAX_SEQ, false);
        for (uint32_t i = 0; i < n; ++i) {
            data->pos[i]      = cells[i]->b;
            data->n_seq_id[i] = (int32_t) cells[i]->seqs.size();
            for (llama_seq_id s : cells[i]->seqs) {
                data->seq_id_data.push_back(s);
                if (!seen[s]) {
                    seen[s] = true;
                    data->seq_idx[s] = (int32_t) data->seq_id_unq.size();
                    data->seq_id_unq.push_back(s);
                }
            }
        }
        size_t off = 0;
        for (uint32_t i = 0; i < n; ++i) {
            data->seq_id[i] = data->seq_id_data.data() + off;
            off += cells[i]->seqs.size();
        }

        llama_ubatch ub {};
        ub.b_equal_seqs = 0;
        ub.n_tokens     = n;
        ub.n_seq_tokens = n;
        ub.n_seqs       = 1;
        ub.n_seqs_unq   = (uint32_t) data->seq_id_unq.size();
        ub.n_pos        = 1;
        ub.pos          = data->pos.data();
        ub.n_seq_id     = data->n_seq_id.data();
        ub.seq_id       = data->seq_id.data();
        ub.seq_id_unq   = data->seq_id_unq.data();
        ub.seq_idx      = data->seq_idx.data();
        ub.output       = data->output.data();
        ub.data         = data;

        llama_kv_cache::slot_info sinfo;
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = (llama_seq_id) strm;
        for (const auto * c : cells) {
            sinfo.idxs[0].push_back(c->idx);
        }

        kv->apply_ubatch(sinfo, ub);
    }
}

bool llama_kv_cache_dsv4_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    if (!ctx_upd.empty()) {
        bool res = true;
        for (auto & c : ctx_upd) {
            if (c->get_status() == LLAMA_MEMORY_STATUS_SUCCESS) {
                res = c->apply() && res;
            }
        }
        return res;
    }

    if (ubatches.empty()) {
        return true;
    }

    const llama_ubatch & ubatch = ubatches[i_next];

    kv->get_raw()->get_base()->apply_ubatch(sinfos_base[i_next], ubatch);
    kv->get_raw()->get_swa ()->apply_ubatch(sinfos_swa [i_next], ubatch);

    dsv4_apply_pools(kv->get_csa(), plans_csa[i_next]);
    dsv4_apply_pools(kv->get_lid(), plans_csa[i_next]);
    dsv4_apply_pools(kv->get_hca(), plans_hca[i_next]);

    // the tokens the graph may prune, see llm_build_deepseek41 (it can keep more, never fewer)
    if (kv->get_prune_layer() >= 0) {
        const int64_t keep = kv->get_prune_keep();
        for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
            bool pruned = true;
            for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
                pruned &= (int64_t) output_pos[ubatch.seq_id[i][s]] - ubatch.pos[i] >= keep;
            }
            if (pruned) {
                for (int32_t s = 0; s < ubatch.n_seq_id[i]; ++s) {
                    kv->set_pruned(ubatch.seq_id[i][s], ubatch.pos[i]);
                }
            }
        }
    }

    build_reads();

    return true;
}

llama_memory_status llama_kv_cache_dsv4_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_dsv4_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache::slot_info & llama_kv_cache_dsv4_context::get_sinfo_swa() const {
    static const llama_kv_cache::slot_info sinfo_reserve = dsv4_sinfo_stream(0);
    if (reserve || sinfos_swa.empty()) {
        return sinfo_reserve;
    }
    return sinfos_swa[i_next];
}

int64_t llama_kv_cache_dsv4_context::get_n_slices(const llama_ubatch & ubatch) const {
    return dsv4_n_slices(ubatch);
}

// the rows a slice reads from one cache, sorted by position: the cells of its first sequence
static void dsv4_seq_rows(const llama_kv_cache * kv, llama_seq_id seq_id, std::vector<std::pair<llama_pos, int32_t>> & res) {
    res.clear();
    const auto & cells = kv->get_cells(seq_id);
    const int64_t off = (int64_t) kv->get_stream(seq_id)*kv->get_size();
    for (const auto & [pos, idx] : cells.seq_pos_get(seq_id)) {
        res.emplace_back(pos, (int32_t) (off + idx));
    }
}

void llama_kv_cache_dsv4_context::build_reads() {
    const llama_ubatch & ubatch = ubatches[i_next];

    const int64_t n_slices = dsv4_n_slices(ubatch);
    const int64_t n_tps    = ubatch.n_tokens/n_slices;

    std::vector<llama_seq_id> slice_seq(n_slices);
    for (int64_t s = 0; s < n_slices; ++s) {
        slice_seq[s] = ubatch.seq_id[s*n_tps][0];
    }

    std::vector<std::vector<std::pair<llama_pos, int32_t>>> lists(n_slices);

    const auto fill_rows = [&](read_info & ri, int64_t n_kv) {
        ri.view = false;
        ri.n_kv = n_kv;
        ri.rows.assign(n_kv*n_slices, 0);
        ri.pos .assign(n_kv*n_slices, -1);
        for (int64_t s = 0; s < n_slices; ++s) {
            const auto & l = lists[s];
            const int32_t pad = l.empty() ? 0 : l[0].second;
            for (int64_t j = 0; j < n_kv; ++j) {
                if (j < (int64_t) l.size()) {
                    ri.rows[s*n_kv + j] = l[j].second;
                    ri.pos [s*n_kv + j] = l[j].first;
                } else {
                    ri.rows[s*n_kv + j] = pad;
                }
            }
        }
    };

    // the read of every ubatch has the same form, so the graph keeps its topology:
    // - one stream per sequence: views of the streams of the slices, the masks pick the cells
    // - a unified stream shared by several sequences: the rows of each slice
    const bool use_view = kv->get_reads_view();

    // the slices of a view are consecutive streams
    const auto streams_of = [&](const llama_kv_cache * kvc) {
        const uint32_t s0 = kvc->get_stream(slice_seq[0]);
        for (int64_t s = 1; s < n_slices; ++s) {
            GGML_ASSERT(kvc->get_stream(slice_seq[s]) == s0 + (uint32_t) s && "DSV4: the slices of a ubatch must be consecutive streams");
        }
        return s0;
    };

    // window
    {
        const llama_kv_cache * swa = kv->get_raw()->get_swa();
        read_info & ri = read_raw;
        ri = {};
        ri.n_slices = n_slices;

        if (use_view) {
            ri.view = true;
            ri.strm = streams_of(swa);
            uint32_t used = 0;
            for (int64_t s = 0; s < n_slices; ++s) {
                used = std::max(used, swa->get_cells(slice_seq[s]).used_max_p1());
            }
            ri.n_kv = std::min<int64_t>(swa->get_size(), dsv4_pad_n_kv(used));
            ri.pos.assign(ri.n_kv*n_slices, -1);
            for (int64_t s = 0; s < n_slices; ++s) {
                const llama_seq_id seq_id = slice_seq[s];
                const auto & cells = swa->get_cells(seq_id);
                for (int64_t j = 0; j < ri.n_kv; ++j) {
                    if (!cells.is_empty(j) && cells.seq_has(j, seq_id)) {
                        ri.pos[s*ri.n_kv + j] = cells.pos_get(j);
                    }
                }
            }
        } else {
            size_t n_max = 0;
            for (int64_t s = 0; s < n_slices; ++s) {
                dsv4_seq_rows(swa, slice_seq[s], lists[s]);
                // only the cells in the window of some token: the cache keeps older ones until it needs their place
                const llama_pos p_min = *std::min_element(ubatch.pos + s*n_tps, ubatch.pos + (s + 1)*n_tps);
                lists[s].erase(std::remove_if(lists[s].begin(), lists[s].end(), [&](const auto & x) {
                    return kv->is_out_of_window(x.first, p_min);
                }), lists[s].end());
                // cell order, as a view of the cache reads them
                std::sort(lists[s].begin(), lists[s].end(), [](const auto & x, const auto & y) { return x.second < y.second; });
                n_max = std::max(n_max, lists[s].size());
            }
            fill_rows(ri, std::min<int64_t>(dsv4_pad_n_kv(n_max), swa->get_size()));
        }
    }

    // pools: in a view every slice holds its blocks in the cells [0, n) of its stream, in block order
    // (always so with one stream per sequence; else rows, and the graph changes)
    const auto build_comp = [&](read_info & ri, const llama_kv_cache * kvc, uint32_t ratio) {
        ri = {};
        ri.n_slices = n_slices;

        // the pools of each slice in block order, and the first row of its stream
        std::vector<const std::vector<std::pair<llama_pos, uint32_t>> *> pools(n_slices);
        std::vector<int64_t> offs(n_slices);

        bool   view  = use_view;
        size_t n_max = 0;
        for (int64_t s = 0; s < n_slices; ++s) {
            const auto & l = kvc->get_cells(slice_seq[s]).seq_pos_get_list(slice_seq[s]);
            pools[s] = &l;
            offs [s] = (int64_t) kvc->get_stream(slice_seq[s])*kvc->get_size();
            n_max = std::max(n_max, l.size());
            for (size_t j = 0; j < l.size() && view; ++j) {
                view = l[j].second == j;
            }
        }

        ri.view = view;
        ri.n_kv = std::min<int64_t>(dsv4_pad_n_kv(n_max), kvc->get_size());
        if (view) {
            ri.strm = streams_of(kvc);
        } else {
            ri.rows.resize(ri.n_kv*n_slices);
            for (int64_t s = 0; s < n_slices; ++s) {
                const auto & l = *pools[s];
                const int64_t n = std::min<int64_t>(l.size(), ri.n_kv);
                int32_t * rows = ri.rows.data() + s*ri.n_kv;
                for (int64_t j = 0; j < n; ++j) {
                    rows[j] = (int32_t) (offs[s] + l[j].second);
                }
                std::fill(rows + n, rows + ri.n_kv, n > 0 ? rows[0] : 0);
            }
        }

        ri.n_visible.assign(ubatch.n_tokens, 0);
        for (int64_t s = 0; s < n_slices; ++s) {
            const auto beg = pools[s]->begin();
            const auto end = beg + std::min<int64_t>(pools[s]->size(), ri.n_kv);
            for (int64_t t = 0; t < n_tps; ++t) {
                const int64_t i = s*n_tps + t;
                const llama_pos p = ubatch.pos[i];
                const llama_pos b_lim = p >= 0 ? (p + 1)/(llama_pos) ratio : 0;
                ri.n_visible[i] = (int32_t) (std::lower_bound(beg, end, std::make_pair(b_lim, 0u)) - beg);
            }
        }
    };

    build_comp(read_csa, kv->get_csa(), kv->get_type_csa().ratio);
    build_comp(read_hca, kv->get_hca(), kv->get_type_hca().ratio);
}

void llama_kv_cache_dsv4_context::build_reserve(const llama_ubatch & ubatch) const {
    if (ubatch.n_tokens == 0 || (res_n_tokens == ubatch.n_tokens && res_n_seqs == ubatch.n_seqs)) {
        return;
    }
    res_n_tokens = ubatch.n_tokens;
    res_n_seqs   = ubatch.n_seqs;

    const int64_t n_slices = dsv4_n_slices(ubatch);

    const auto plan = [&](pool_plan & p, const llama_kv_cache_dsv4::comp_type & t) {
        const uint32_t n_pool = dsv4_n_pool_bound(ubatch, t.ratio);
        p = {};
        p.state_pos .assign(ubatch.n_tokens, 0);
        p.read_idxs .assign((size_t) n_pool*t.n_members(), 0);
        if (t.side) {
            p.read_mask.assign((size_t) n_pool*t.n_members(), 0.0f);
        }
        p.write_idxs.assign(n_pool, 0);
        p.write_pos .assign(n_pool, 0);
    };
    plan(res_plan_csa, kv->get_type_csa());
    plan(res_plan_hca, kv->get_type_hca());

    // worst case: the whole cache, read as every ubatch of this cache reads it
    const auto read = [&](read_info & ri, int64_t n_kv, bool view) {
        ri = {};
        ri.n_slices = n_slices;
        ri.n_kv     = n_kv;
        ri.view     = view;
        ri.pos.assign(n_kv*n_slices, -1);
        if (!ri.view) {
            ri.rows.assign(n_kv*n_slices, 0);
        }
        ri.n_visible.assign(ubatch.n_tokens, 0);
    };
    const bool view = kv->get_reads_view();
    read(res_read_raw, kv->get_raw()->get_swa()->get_size(), view);
    read(res_read_csa, kv->get_csa()->get_size(), view);
    read(res_read_hca, kv->get_hca()->get_size(), view);
}

const llama_kv_cache_dsv4_context::pool_plan & llama_kv_cache_dsv4_context::get_plan_csa(const llama_ubatch & ubatch) const {
    if (reserve) {
        build_reserve(ubatch);
        return res_plan_csa;
    }
    return plans_csa[i_next];
}

const llama_kv_cache_dsv4_context::pool_plan & llama_kv_cache_dsv4_context::get_plan_hca(const llama_ubatch & ubatch) const {
    if (reserve) {
        build_reserve(ubatch);
        return res_plan_hca;
    }
    return plans_hca[i_next];
}

const llama_kv_cache_dsv4_context::read_info & llama_kv_cache_dsv4_context::get_read_raw(const llama_ubatch & ubatch) const {
    if (reserve) {
        build_reserve(ubatch);
        return res_read_raw;
    }
    return read_raw;
}

const llama_kv_cache_dsv4_context::read_info & llama_kv_cache_dsv4_context::get_read_csa(const llama_ubatch & ubatch) const {
    if (reserve) {
        build_reserve(ubatch);
        return res_read_csa;
    }
    return read_csa;
}

const llama_kv_cache_dsv4_context::read_info & llama_kv_cache_dsv4_context::get_read_hca(const llama_ubatch & ubatch) const {
    if (reserve) {
        build_reserve(ubatch);
        return res_read_hca;
    }
    return read_hca;
}

//
// gather helpers
//

// rows of a K storage [n_embd, size(, n_stream)] as [n_embd, 1, n_kv, n_slices], in the storage type
static ggml_tensor * dsv4_gather_k(ggml_context * ctx, ggml_tensor * k, ggml_tensor * rows, int64_t n_kv, int64_t n_slices) {
    const int64_t n_embd = k->ne[0];
    ggml_tensor * k2 = ggml_reshape_2d(ctx, k, n_embd, ggml_nelements(k)/n_embd);
    ggml_tensor * res = ggml_get_rows(ctx, k2, rows);
    if (res->type != k->type) {
        // exact: the rows hold values of the storage type
        res = ggml_cast(ctx, res, k->type);
    }
    return ggml_reshape_4d(ctx, res, n_embd, 1, n_kv, n_slices);
}

//
// llama_kv_cache_dsv4_raw_context
//

uint32_t llama_kv_cache_dsv4_raw_context::get_n_kv() const {
    return (uint32_t) ctx->cur_read_raw().n_kv;
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::get_k(ggml_context * ctx0, int32_t il, ggml_tensor * rows) const {
    const llama_kv_cache * swa = ctx->get_kv()->get_raw()->get_swa();
    const uint32_t n_kv = get_n_kv();
    if (rows == nullptr) {
        // views of the streams of the slices; the mask picks the cells
        const auto & ri = ctx->cur_read_raw();
        return swa->get_k(ctx0, il, n_kv, dsv4_sinfo_stream(ri.strm, (uint32_t) ri.n_slices));
    }
    return dsv4_gather_k(ctx0, swa->get_k_storage(il), rows, n_kv, ggml_nelements(rows)/n_kv);
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::cpy_k(ggml_context * ctx0, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return ctx->get_kv()->get_raw()->get_swa()->cpy_k(ctx0, k_cur, k_idxs, il, ctx->get_sinfo_swa());
}

ggml_tensor * llama_kv_cache_dsv4_raw_context::build_input_k_idxs(ggml_context * ctx0, const llama_ubatch & ubatch) const {
    return ctx->get_kv()->get_raw()->get_swa()->build_input_k_idxs(ctx0, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_dsv4_raw_context::get_k_rot() const {
    return ctx->get_kv()->get_raw()->get_swa()->get_k_rot();
}

void llama_kv_cache_dsv4_raw_context::set_input_k_idxs(ggml_tensor * dst) const {
    ctx->get_kv()->get_raw()->get_swa()->set_input_k_idxs(dst, &ctx->get_ubatch(), ctx->get_sinfo_swa());
}

void llama_kv_cache_dsv4_raw_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    ctx->get_kv()->get_raw()->get_swa()->get_prev_tokens(ubatch, n, res);
}

void llama_kv_cache_dsv4_raw_context::get_cols_in_pos_range(uint32_t slice, llama_seq_id seq_id, llama_pos p0, llama_pos p1, std::vector<uint32_t> & res) const {
    GGML_UNUSED(seq_id); // the columns of a slice are the cells of its first sequence
    res.clear();
    const auto & ri = ctx->get_read_raw(ctx->get_ubatch());
    const int64_t off = (int64_t) slice*ri.n_kv;
    for (int64_t j = 0; j < ri.n_kv; ++j) {
        const llama_pos p = ri.pos[off + j];
        if (p >= p0 && p < p1) {
            res.push_back((uint32_t) j);
        }
    }
}

//
// llama_kv_cache_dsv4_comp_context
//

llama_kv_cache * llama_kv_cache_dsv4_comp_context::get_kv() const {
    switch (type) {
        case 0:  return ctx->get_kv()->get_csa();
        case 1:  return ctx->get_kv()->get_hca();
        default: return ctx->get_kv()->get_lid();
    }
}

uint32_t llama_kv_cache_dsv4_comp_context::get_n_kv() const {
    return (uint32_t) (type == 1 ? ctx->cur_read_hca() : ctx->cur_read_csa()).n_kv;
}

ggml_tensor * llama_kv_cache_dsv4_comp_context::get_k(ggml_context * ctx0, int32_t il, ggml_tensor * rows) const {
    const llama_kv_cache * kv = get_kv();
    const uint32_t n_kv = get_n_kv();
    if (rows == nullptr) {
        const auto & ri = type == 1 ? ctx->cur_read_hca() : ctx->cur_read_csa();
        return kv->get_k(ctx0, il, n_kv, dsv4_sinfo_stream(ri.strm, (uint32_t) ri.n_slices));
    }
    return dsv4_gather_k(ctx0, kv->get_k_storage(il), rows, n_kv, ggml_nelements(rows)/n_kv);
}

ggml_tensor * llama_kv_cache_dsv4_comp_context::get_k_rows(ggml_context * ctx0, int32_t il) const {
    ggml_tensor * k = get_kv()->get_k_storage(il);
    if (k->ne[2] == 1) {
        return k;
    }
    return ggml_reshape_2d(ctx0, k, k->ne[0], ggml_nelements(k)/k->ne[0]);
}

ggml_tensor * llama_kv_cache_dsv4_comp_context::cpy_k(ggml_context * ctx0, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    ggml_tensor * k = get_k_rows(ctx0, il);
    GGML_ASSERT(ggml_is_contiguous(k_cur));
    // as llama_kv_cache::cpy_k: backends fuse ROPE + VIEW + SET_ROWS
    k_cur = ggml_view_2d(ctx0, k_cur, k->ne[0], ggml_nelements(k_cur)/k->ne[0], ggml_row_size(k_cur->type, k->ne[0]), 0);
    return ggml_set_rows(ctx0, k, k_cur, k_idxs);
}

std::vector<ggml_tensor *> llama_kv_cache_dsv4_comp_context::get_k_rot() const {
    return get_kv()->get_k_rot();
}
