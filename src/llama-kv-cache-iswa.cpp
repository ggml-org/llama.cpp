#include "llama-kv-cache-iswa.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-model.h"

#include <algorithm>
#include <cassert>

//
// llama_kv_cache_iswa
//

llama_kv_cache_iswa::llama_kv_cache_iswa(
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
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) :
    llama_kv_cache_iswa(model, no_alloc, model.hparams, type_k, type_v, v_trans, offload, swa_full, unified,
            kv_size, n_seq_max, n_ubatch, mem_other, filter, reuse, share) {
}

llama_kv_cache_iswa::llama_kv_cache_iswa(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   swa_full,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_ubatch,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share) : unified(unified) {

    // chain filters
    const layer_filter_cb filter_base = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return !model.hparams.is_swa(il);
    };

    const layer_filter_cb filter_swa  = [&](int32_t il) {
        if (filter && !filter(il)) {
            return false;
        }

        return  model.hparams.is_swa(il);
    };

    const uint32_t size_base = kv_size;

    // note: the SWA cache is always padded to 256 for performance
    //       https://github.com/ggml-org/llama.cpp/issues/17037
    uint32_t size_swa = GGML_PAD(std::min(size_base, hparams.n_swa*(unified ? n_seq_max : 1) + n_ubatch), 256);

    // when using full-size SWA cache, we set the SWA cache size to be equal to the base cache size
    if (swa_full) {
        LLAMA_LOG_WARN("%s: using full-size SWA cache (ref: %s)\n",
                __func__, "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");

        size_swa = size_base;
    }

    LLAMA_LOG_INFO("%s: creating non-SWA KV cache, size = %u cells\n", __func__, size_base);

    llama_memory_t mem_other_base = nullptr;
    if (mem_other) {
        mem_other_base = static_cast<llama_kv_cache_iswa *>(mem_other)->get_base();
    }

    llama_memory_t mem_other_swa = nullptr;
    if (mem_other) {
        mem_other_swa = static_cast<llama_kv_cache_iswa *>(mem_other)->get_swa();
    }

    kv_base = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            v_trans, offload, unified, size_base, n_seq_max,
            0, LLAMA_SWA_TYPE_NONE, mem_other_base, filter_base, reuse, share);

    LLAMA_LOG_INFO("%s: creating     SWA KV cache, size = %u cells\n", __func__, size_swa);

    kv_swa = std::make_unique<llama_kv_cache>(
            model, no_alloc, hparams, type_k, type_v,
            v_trans, offload, unified, size_swa, n_seq_max,
            hparams.n_swa, hparams.swa_type, mem_other_swa, filter_swa, reuse, share);

    if (swa_full) {
        kv_swa->set_swa_keep_all(true);
    }
}

void llama_kv_cache_iswa::clear(bool data) {
    kv_base->clear(data);
    kv_swa ->clear(data);
}

bool llama_kv_cache_iswa::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    bool res = true;

    res = res & kv_base->seq_rm(seq_id, p0, p1);
    res = res & kv_swa ->seq_rm(seq_id, p0, p1);

    return res;
}

void llama_kv_cache_iswa::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    kv_base->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    kv_swa ->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_kv_cache_iswa::seq_keep(llama_seq_id seq_id) {
    kv_base->seq_keep(seq_id);
    kv_swa ->seq_keep(seq_id);
}

void llama_kv_cache_iswa::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    kv_base->seq_add(seq_id, p0, p1, shift);
    kv_swa ->seq_add(seq_id, p0, p1, shift);
}

void llama_kv_cache_iswa::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    kv_base->seq_div(seq_id, p0, p1, d);
    kv_swa ->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_kv_cache_iswa::seq_pos_min(llama_seq_id seq_id) const {
    // normally the base cache is a superset of the SWA cache; fall back to base when sparse global-only KV injection leaves kv_swa empty for seq_id
    const llama_pos p_swa = kv_swa->seq_pos_min(seq_id);
    return p_swa >= 0 ? p_swa : kv_base->seq_pos_min(seq_id);
}

llama_pos llama_kv_cache_iswa::seq_pos_max(llama_seq_id seq_id) const {
    const llama_pos p_swa = kv_swa->seq_pos_max(seq_id);
    return p_swa >= 0 ? p_swa : kv_base->seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache_iswa::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = kv_base->memory_breakdown();
    for (const auto & buft_size : kv_swa->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

llama_memory_context_ptr llama_kv_cache_iswa::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // first try simple split
    do {
        if (!unified) {
            // requires equal splits, so we skip the simple split
            break;
        }

        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = balloc.split_simple(n_ubatch);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    // if it fails, try equal split
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, !unified, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos_base = kv_base->prepare(ubatches);
        if (sinfos_base.empty()) {
            break;
        }

        auto sinfos_swa = kv_swa->prepare(ubatches);
        if (sinfos_swa.empty()) {
            break;
        }

        assert(sinfos_base.size() == sinfos_swa.size());

        return std::make_unique<llama_kv_cache_iswa_context>(
                this, std::move(sinfos_base), std::move(sinfos_swa), std::move(ubatches));
    } while (false);

    // TODO: if we fail again, we should attempt different splitting strategies
    //       but to do that properly, we first have to refactor the batches to be more flexible

    return std::make_unique<llama_kv_cache_iswa_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_full() {
    return std::make_unique<llama_kv_cache_iswa_context>(this);
}

llama_memory_context_ptr llama_kv_cache_iswa::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_kv_cache_iswa_context>(this, lctx, optimize);
}

bool llama_kv_cache_iswa::get_can_shift() const {
    return kv_base->get_can_shift() &&
           kv_swa->get_can_shift() &&
           kv_base->get_size() == kv_swa->get_size();
}

void llama_kv_cache_iswa::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    kv_base->state_write(io, seq_id, flags);
    kv_swa ->state_write(io, seq_id, flags);
}

void llama_kv_cache_iswa::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    kv_base->state_read(io, seq_id, flags);
    kv_swa ->state_read(io, seq_id, flags);
}

bool llama_kv_cache_iswa::supports_sparse_kv() const {
    return supports_sparse_kv_ex(/*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

bool llama_kv_cache_iswa::get_kv_layer_types(
        uint32_t layer_idx,
        ggml_type * out_type_k,
        ggml_type * out_type_v,
        bool * out_v_trans) const {
    if (kv_base && kv_base->owns_layer(layer_idx)) {
        return kv_base->get_kv_layer_types(layer_idx, out_type_k, out_type_v, out_v_trans);
    }
    if (kv_swa && kv_swa->owns_layer(layer_idx)) {
        return kv_swa->get_kv_layer_types(layer_idx, out_type_k, out_type_v, out_v_trans);
    }
    return false;
}

bool llama_kv_cache_iswa::supports_sparse_kv_ex(bool allow_mrope_1d, bool allow_ple_tok_hist) const {
    return kv_base->supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist) &&
           kv_swa ->supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist);
}

int32_t llama_kv_cache_iswa::validate_sparse_inject_ex(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * layers,
        uint32_t n_layers,
        const llama_token * tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist) const {
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist) || !layers || n_layers == 0 || n_tokens == 0 || pos_offset < 0) {
        return -1;
    }
    if (!kv_base->is_valid_sparse_seq_id(seq_id) || !kv_swa->is_valid_sparse_seq_id(seq_id)) {
        LLAMA_LOG_ERROR("%s: invalid seq_id %d\n", __func__, seq_id);
        return -1;
    }
    if (kv_base->has_pending_ops() || kv_swa->has_pending_ops()) {
        LLAMA_LOG_ERROR("%s: cannot inject sparse KV while deferred stream copy or RoPE shift is pending\n", __func__);
        return -1;
    }

    std::vector<llama_kv_layer_view> base_layers;
    std::vector<llama_kv_layer_view> swa_layers;
    base_layers.reserve(n_layers);
    swa_layers.reserve(n_layers);

    for (uint32_t i = 0; i < n_layers; ++i) {
        const uint32_t il = layers[i].layer_idx;
        if (kv_base->owns_layer(il)) {
            base_layers.push_back(layers[i]);
        } else if (kv_swa->owns_layer(il)) {
            swa_layers.push_back(layers[i]);
        } else {
            LLAMA_LOG_ERROR("%s: layer %u is not a canonical owner in base or SWA KV cache\n", __func__, il);
            return -1;
        }
    }

    // Complete coverage or global-only coverage is supported; SWA-only injection is rejected because base must remain a superset of SWA positions once ordinary decoding appends.
    if (base_layers.empty()) {
        LLAMA_LOG_ERROR("%s: SWA-only sparse KV injection is unsupported; base layers are required\n", __func__);
        return -1;
    }
    if (base_layers.size() != kv_base->get_n_layers()) {
        LLAMA_LOG_ERROR("%s: base KV cache requires all %u layers (got %zu)\n",
                __func__, kv_base->get_n_layers(), base_layers.size());
        return -1;
    }
    if (!swa_layers.empty() && swa_layers.size() != kv_swa->get_n_layers()) {
        LLAMA_LOG_ERROR("%s: SWA KV cache requires all %u layers or 0 (got %zu)\n",
                __func__, kv_swa->get_n_layers(), swa_layers.size());
        return -1;
    }

    {
        const int32_t vrc = kv_base->validate_sparse_inject_ex(seq_id, pos_offset, n_tokens,
                base_layers.data(), (uint32_t) base_layers.size(),
                tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist);
        if (vrc != 0) {
            return vrc;
        }
    }
    if (!swa_layers.empty()) {
        const int32_t vrc = kv_swa->validate_sparse_inject_ex(seq_id, pos_offset, n_tokens,
                swa_layers.data(), (uint32_t) swa_layers.size(),
                tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist);
        if (vrc != 0) {
            return vrc;
        }
    }

    return 0;
}

int32_t llama_kv_cache_iswa::seq_inject_sparse_kv(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * layers,
        uint32_t n_layers) {
    return seq_inject_sparse_kv_ex(seq_id, pos_offset, n_tokens, layers, n_layers,
            nullptr, 0, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

int32_t llama_kv_cache_iswa::reserve_sparse_kv_inject_scratch(
        llama_seq_id seq_id,
        uint32_t n_tokens,
        const llama_kv_layer_view * layers,
        uint32_t n_layers,
        llama_pinned_upload_ring * ext_uploader) {
    if (!layers || n_layers == 0u || n_tokens == 0u) {
        return -1;
    }
    try {
        iswa_base_layers.clear();
        iswa_swa_layers.clear();
        iswa_base_layers.reserve(n_layers);
        iswa_swa_layers.reserve(n_layers);
        for (uint32_t i = 0; i < n_layers; ++i) {
            const uint32_t il = layers[i].layer_idx;
            if (kv_base->owns_layer(il)) {
                iswa_base_layers.push_back(layers[i]);
            } else if (kv_swa->owns_layer(il)) {
                iswa_swa_layers.push_back(layers[i]);
            } else {
                return -1;
            }
        }
    } catch (...) {
        LLAMA_LOG_ERROR("%s: out of memory partitioning iSWA layer views\n", __func__);
        return -1;
    }
    if (iswa_base_layers.empty()) {
        return -1;
    }
    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (kv_base->reserve_sparse_kv_inject_scratch(
                seq_id, n_tokens, iswa_base_layers.data(), (uint32_t) iswa_base_layers.size(), &ring) != 0) {
        return -1;
    }
    if (!iswa_swa_layers.empty() &&
        kv_swa->reserve_sparse_kv_inject_scratch(
                seq_id, n_tokens, iswa_swa_layers.data(), (uint32_t) iswa_swa_layers.size(), &ring) != 0) {
        return -1;
    }
    return 0;
}

int32_t llama_kv_cache_iswa::seq_inject_sparse_kv_ex(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * layers,
        uint32_t n_layers,
        const llama_token * tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        llama_pinned_upload_ring * ext_uploader,
        llama_inject_validation validation) {
    if (validation != llama_inject_validation::PREVALIDATED) {
        const int32_t vrc = validate_sparse_inject_ex(seq_id, pos_offset, n_tokens, layers, n_layers,
                tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist);
        if (vrc != 0) {
            return vrc;
        }
    }

    // Pre-reserve upload staging & ubatch scratch for both sub-caches BEFORE rollback guard / seq_rm().
    if (reserve_sparse_kv_inject_scratch(seq_id, n_tokens, layers, n_layers, ext_uploader) != 0) {
        return -1;
    }

    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (!ext_uploader) {
        ring.reset_batch_stats();
    }

    // Replacement begins here: any failure or exception clears both sub-caches for seq_id.
    bool committed = false;
    struct iswa_rollback_guard {
        llama_kv_cache_iswa      * self;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        bool                     & committed;
        ~iswa_rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                self->state_clear(seq_id);
            }
        }
    } guard { this, &ring, seq_id, committed };

    kv_base->seq_rm(seq_id, -1, -1);
    kv_swa ->seq_rm(seq_id, -1, -1);

    {
        const int32_t rc = kv_base->seq_inject_sparse_kv_ex(seq_id, pos_offset, n_tokens,
                iswa_base_layers.data(), (uint32_t) iswa_base_layers.size(),
                tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist, nullptr, &ring, llama_inject_validation::PREVALIDATED);
        if (rc != 0) {
            return rc;
        }
    }

    if (!iswa_swa_layers.empty()) {
        const int32_t rc = kv_swa->seq_inject_sparse_kv_ex(seq_id, pos_offset, n_tokens,
                iswa_swa_layers.data(), (uint32_t) iswa_swa_layers.size(),
                tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist, nullptr, &ring, llama_inject_validation::PREVALIDATED);
        if (rc != 0) {
            return rc;
        }
    }

    if (!ext_uploader) {
        ring.finish();
    }

    committed = true;
    return 0;
}

llama_kv_cache_iswa::~llama_kv_cache_iswa() noexcept {
    uploader.abort_and_sync();
    downloader.abort_and_sync();
    if (uploader.has_unconfirmed_dma() || downloader.has_unconfirmed_dma()) {
        release_device_buffers_for_unconfirmed_dma();
    }
}

void llama_kv_cache_iswa::release_device_buffers_for_unconfirmed_dma() noexcept {
    if (kv_base) {
        kv_base->release_device_buffers_for_unconfirmed_dma();
    }
    if (kv_swa) {
        kv_swa->release_device_buffers_for_unconfirmed_dma();
    }
}

int32_t llama_kv_cache_iswa::validate_sparse_extract_ex(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * layers,
        uint32_t n_layers,
        llama_token * out_tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        std::vector<llama_memory_byte_range> * out_dst_ranges) const {
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist) || n_tokens == 0 || pos_start < 0) {
        return -1;
    }
    if ((layers == nullptr && n_layers != 0) || (layers != nullptr && n_layers == 0)) {
        return -1;
    }
    if ((out_tok_hist != nullptr && n_tok_hist != n_tokens) ||
        (out_tok_hist == nullptr && n_tok_hist != 0)) {
        return -1;
    }
    if (n_layers == 0 && out_tok_hist == nullptr) {
        return -1;
    }
    if (!kv_base->is_valid_sparse_seq_id(seq_id) || !kv_swa->is_valid_sparse_seq_id(seq_id)) {
        return -1;
    }
    if (kv_base->has_pending_ops() || kv_swa->has_pending_ops()) {
        LLAMA_LOG_ERROR("%s: cannot extract sparse KV while deferred stream copy or RoPE shift is pending\n", __func__);
        return -1;
    }

    std::vector<llama_kv_layer_mut_view> base_layers;
    std::vector<llama_kv_layer_mut_view> swa_layers;
    base_layers.reserve(n_layers);
    swa_layers.reserve(n_layers);

    for (uint32_t i = 0; i < n_layers; ++i) {
        const uint32_t il = layers[i].layer_idx;
        if (kv_base->owns_layer(il)) {
            base_layers.push_back(layers[i]);
        } else if (kv_swa->owns_layer(il)) {
            swa_layers.push_back(layers[i]);
        } else {
            return -1;
        }
    }

    // Preflight-validate both sub-caches & cross-cache disjoint writable outputs before mutating any caller buffer.
    std::vector<llama_memory_byte_range> local_ranges;
    auto & dst_ranges = out_dst_ranges ? *out_dst_ranges : local_ranges;
    if (!out_dst_ranges) {
        dst_ranges.reserve(std::min<size_t>(n_layers, 256u) * 2u + (out_tok_hist ? 1u : 0u));
    }
    if (!base_layers.empty() || out_tok_hist != nullptr) {
        const int32_t vrc = kv_base->validate_sparse_extract_ex(seq_id, pos_start, n_tokens,
                base_layers.empty() ? nullptr : base_layers.data(), (uint32_t) base_layers.size(),
                out_tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist, nullptr, &dst_ranges);
        if (vrc != 0) {
            return vrc;
        }
    }
    if (!swa_layers.empty()) {
        const int32_t vrc = kv_swa->validate_sparse_extract_ex(seq_id, pos_start, n_tokens,
                swa_layers.data(), (uint32_t) swa_layers.size(),
                nullptr, 0, allow_mrope_1d, allow_ple_tok_hist, nullptr, &dst_ranges);
        if (vrc != 0) {
            return vrc;
        }
    }
    if (!out_dst_ranges && !llama_memory_ranges_pairwise_disjoint(dst_ranges)) {
        LLAMA_LOG_ERROR("%s: overlapping caller output buffers across base/SWA caches are unsupported\n", __func__);
        return -1;
    }

    return 0;
}

int32_t llama_kv_cache_iswa::seq_extract_sparse_kv(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * layers,
        uint32_t n_layers) const {
    return seq_extract_sparse_kv_ex(seq_id, pos_start, n_tokens, layers, n_layers,
            nullptr, 0, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

int32_t llama_kv_cache_iswa::seq_extract_sparse_kv_ex(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * layers,
        uint32_t n_layers,
        llama_token * out_tok_hist,
        uint32_t n_tok_hist,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        llama_pinned_download_ring * ext_downloader) const {
    const int32_t vrc = validate_sparse_extract_ex(seq_id, pos_start, n_tokens, layers, n_layers,
            out_tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist);
    if (vrc != 0) {
        return vrc;
    }

    std::vector<llama_kv_layer_mut_view> base_layers;
    std::vector<llama_kv_layer_mut_view> swa_layers;
    base_layers.reserve(n_layers);
    swa_layers.reserve(n_layers);

    for (uint32_t i = 0; i < n_layers; ++i) {
        const uint32_t il = layers[i].layer_idx;
        if (kv_base->owns_layer(il)) {
            base_layers.push_back(layers[i]);
        } else {
            swa_layers.push_back(layers[i]);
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

    if (!base_layers.empty() || out_tok_hist != nullptr) {
        const int32_t rc = kv_base->seq_extract_sparse_kv_ex(seq_id, pos_start, n_tokens,
                base_layers.empty() ? nullptr : base_layers.data(), (uint32_t) base_layers.size(),
                out_tok_hist, n_tok_hist, allow_mrope_1d, allow_ple_tok_hist, &dl);
        if (rc != 0) {
            return rc;
        }
    }

    if (!swa_layers.empty()) {
        const int32_t rc = kv_swa->seq_extract_sparse_kv_ex(seq_id, pos_start, n_tokens,
                swa_layers.data(), (uint32_t) swa_layers.size(),
                nullptr, 0, allow_mrope_1d, allow_ple_tok_hist, &dl);
        if (rc != 0) {
            return rc;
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

bool llama_kv_cache_iswa::capture_hydrated_parts(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        std::unique_ptr<llama_kv_hydrated_part> & out_base,
        std::unique_ptr<llama_kv_hydrated_part> & out_swa,
        bool & out_has_swa) const {
    out_base.reset();
    out_swa.reset();
    out_has_swa = false;
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist) ||
        kv_base->has_pending_ops() || kv_swa->has_pending_ops()) {
        return false;
    }
    auto base = kv_base->capture_hydrated_part(seq_id, pos_offset, n_tokens, allow_mrope_1d, allow_ple_tok_hist);
    if (!base) {
        return false;
    }
    if (kv_swa->seq_pos_max(seq_id) != -1) {
        auto swa = kv_swa->capture_hydrated_part(seq_id, pos_offset, n_tokens, allow_mrope_1d, allow_ple_tok_hist);
        if (!swa) {
            return false;
        }
        out_swa = std::move(swa);
        out_has_swa = true;
    }
    out_base = std::move(base);
    return true;
}

int32_t llama_kv_cache_iswa::validate_restore_hydrated_parts(
        llama_seq_id seq_id,
        const llama_kv_hydrated_part & base_part,
        const llama_kv_hydrated_part * swa_part,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist) const {
    if (!supports_sparse_kv_ex(allow_mrope_1d, allow_ple_tok_hist) ||
        kv_base->has_pending_ops() || kv_swa->has_pending_ops()) {
        return -1;
    }
    const int32_t rc_b = kv_base->validate_restore_hydrated_part(seq_id, base_part, allow_mrope_1d, allow_ple_tok_hist);
    if (rc_b != 0) {
        return rc_b;
    }
    if (swa_part != nullptr) {
        const int32_t rc_s = kv_swa->validate_restore_hydrated_part(seq_id, *swa_part, allow_mrope_1d, allow_ple_tok_hist);
        if (rc_s != 0) {
            return rc_s;
        }
    }
    return 0;
}

int32_t llama_kv_cache_iswa::restore_hydrated_parts_ex(
        llama_seq_id seq_id,
        const llama_kv_hydrated_part & base_part,
        const llama_kv_hydrated_part * swa_part,
        bool allow_mrope_1d,
        bool allow_ple_tok_hist,
        bool prevalidated,
        llama_pinned_upload_ring * ext_uploader) {
    if (!prevalidated) {
        const int32_t vrc = validate_restore_hydrated_parts(seq_id, base_part, swa_part, allow_mrope_1d, allow_ple_tok_hist);
        if (vrc != 0) {
            return vrc;
        }
    }

    llama_pinned_upload_ring & ring = ext_uploader ? *ext_uploader : uploader;
    if (!ext_uploader) {
        ring.reset_batch_stats();
    }

    bool committed = false;
    struct iswa_rollback_guard {
        llama_kv_cache_iswa      * self;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        bool                     & committed;
        ~iswa_rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                self->state_clear(seq_id);
            }
        }
    } guard { this, &ring, seq_id, committed };

    kv_base->seq_rm(seq_id, -1, -1);
    kv_swa ->seq_rm(seq_id, -1, -1);

    {
        const int32_t rc = kv_base->restore_hydrated_part_ex(seq_id, base_part, allow_mrope_1d, allow_ple_tok_hist, nullptr, /*prevalidated=*/true, &ring);
        if (rc != 0) {
            return rc;
        }
    }
    if (swa_part != nullptr) {
        const int32_t rc = kv_swa->restore_hydrated_part_ex(seq_id, *swa_part, allow_mrope_1d, allow_ple_tok_hist, nullptr, /*prevalidated=*/true, &ring);
        if (rc != 0) {
            return rc;
        }
    }

    if (!ext_uploader) {
        ring.finish();
    }
    committed = true;
    return 0;
}

std::unique_ptr<llama_memory_hydrated_snapshot> llama_kv_cache_iswa::capture_hydrated_snapshot(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens) const {
    std::unique_ptr<llama_kv_hydrated_part> base_part;
    std::unique_ptr<llama_kv_hydrated_part> swa_part;
    bool has_swa = false;
    if (!capture_hydrated_parts(seq_id, pos_offset, n_tokens, /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false,
                                base_part, swa_part, has_swa)) {
        return nullptr;
    }
    auto snap = std::make_unique<llama_memory_hydrated_snapshot>();
    snap->kind        = LLAMA_HYDRATED_ISWA;
    snap->n_tokens    = n_tokens;
    snap->pos_offset  = pos_offset;
    snap->has_swa     = has_swa;
    snap->total_bytes = base_part->nbytes + (swa_part ? swa_part->nbytes : 0u);
    snap->kv_base     = std::move(base_part);
    snap->kv_swa      = std::move(swa_part);
    return snap;
}

int32_t llama_kv_cache_iswa::restore_hydrated_snapshot(
        llama_seq_id seq_id,
        const llama_memory_hydrated_snapshot & snap) {
    if (snap.kind != LLAMA_HYDRATED_ISWA || !snap.kv_base || (snap.has_swa && !snap.kv_swa)) {
        return -1;
    }
    return restore_hydrated_parts_ex(seq_id, *snap.kv_base, snap.has_swa ? snap.kv_swa.get() : nullptr,
            /*allow_mrope_1d=*/false, /*allow_ple_tok_hist=*/false);
}

void llama_kv_cache_iswa::state_clear(llama_seq_id seq_id) {
    try {
        kv_base->state_clear(seq_id);
    } catch (...) {
    }
    try {
        kv_swa->state_clear(seq_id);
    } catch (...) {
    }
}

llama_kv_cache * llama_kv_cache_iswa::get_base() const {
    return kv_base.get();
}

llama_kv_cache * llama_kv_cache_iswa::get_swa() const {
    return kv_swa.get();
}

//
// llama_kv_cache_iswa_context
//

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(llama_memory_status status) : status(status) {}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv) :
    ctx_base(kv->get_base()->init_full()),
    ctx_swa (kv->get_swa ()->init_full()),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        llama_context * lctx,
        bool optimize) :
    ctx_base(kv->get_base()->init_update(lctx, optimize)),
    ctx_swa (kv->get_swa ()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context::llama_kv_cache_iswa_context(
        llama_kv_cache_iswa * kv,
        slot_info_vec_t sinfos_base,
        slot_info_vec_t sinfos_swa,
        std::vector<llama_ubatch> ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_base(new llama_kv_cache_context(kv->get_base(), std::move(sinfos_base), this->ubatches)),
    ctx_swa (new llama_kv_cache_context(kv->get_swa (), std::move(sinfos_swa),  this->ubatches)),
    status(llama_memory_status_combine(ctx_base->get_status(), ctx_swa->get_status())) {
}

llama_kv_cache_iswa_context:: ~llama_kv_cache_iswa_context() = default;

bool llama_kv_cache_iswa_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_base->next();
    ctx_swa ->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_iswa_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_base->apply();
    res = res & ctx_swa ->apply();

    return res;
}

llama_memory_status llama_kv_cache_iswa_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_iswa_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_next];
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_base() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_base.get());
}

const llama_kv_cache_context * llama_kv_cache_iswa_context::get_swa()  const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return static_cast<const llama_kv_cache_context *>(ctx_swa.get());
}
