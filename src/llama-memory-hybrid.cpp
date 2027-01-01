#include "llama-memory-hybrid.h"

#include "llama-impl.h"
#include "llama-model.h"
#include "llama-context.h"

//
// llama_memory_hybrid
//

llama_memory_hybrid::llama_memory_hybrid(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   rs_replay,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
               const char * attn_mmap_dir,
    const layer_filter_cb & filter_attn_mmap) :
    hparams(model.hparams),
    mem_attn(new llama_kv_cache(
        model,
        no_alloc,
        model.hparams,
        type_k,
        type_v,
        v_trans,
        offload,
        unified,
        kv_size,
        n_seq_max,
        n_swa,
        swa_type,
        nullptr,
        filter_attn == nullptr ?
            [&](int32_t il) { return !hparams.is_recr(il); }
            : filter_attn,
        nullptr,
        nullptr,
        "",
        false,
        attn_mmap_dir,
        filter_attn_mmap
    )),
    mem_recr(new llama_memory_recurrent(
        model,
        no_alloc,
        type_r,
        type_s,
        offload,
        rs_size,
        n_seq_max,
        n_rs_seq,
        rs_replay,
        filter_recr == nullptr ?
            [&](int32_t il) { return hparams.is_recr(il); }
            : filter_recr
    )) {}

llama_memory_hybrid::~llama_memory_hybrid() noexcept {
    uploader.abort_and_sync();
    downloader.abort_and_sync();
    if (uploader.has_unconfirmed_dma() || downloader.has_unconfirmed_dma()) {
        if (mem_attn) {
            mem_attn->release_device_buffers_for_unconfirmed_dma();
        }
        if (mem_recr) {
            mem_recr->release_device_buffers_for_unconfirmed_dma();
        }
    }
}

llama_memory_context_ptr llama_memory_hybrid::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (mem_attn->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = mem_recr->n_rs_seq;

                ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!mem_recr->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = mem_attn->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        return std::make_unique<llama_memory_hybrid_context>(
                this, std::move(heads_attn), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid::init_full() {
    return std::make_unique<llama_memory_hybrid_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_context>(this, lctx, optimize);
}

bool llama_memory_hybrid::get_can_shift() const {
    // Shifting is trivially supported for recurrent
    return mem_attn->get_can_shift();
}

void llama_memory_hybrid::clear(bool data) {
    mem_attn->clear(data);
    mem_recr->clear(data);
}

bool llama_memory_hybrid::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // Try removing from the recurrent cache first since it may fail. If it does
    // fail, the cache will not have been mutated.
    if (!mem_recr->seq_rm(seq_id, p0, p1)) {
        return false;
    }
    return mem_attn->seq_rm(seq_id, p0, p1);
}

void llama_memory_hybrid::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    mem_attn->seq_cp(seq_id_src, seq_id_dst, p0, p1);
    mem_recr->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_hybrid::seq_keep(llama_seq_id seq_id) {
    mem_attn->seq_keep(seq_id);
    mem_recr->seq_keep(seq_id);
}

void llama_memory_hybrid::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    mem_attn->seq_add(seq_id, p0, p1, shift);
    mem_recr->seq_add(seq_id, p0, p1, shift);
}

void llama_memory_hybrid::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    mem_attn->seq_div(seq_id, p0, p1, d);
    mem_recr->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_hybrid::seq_pos_min(llama_seq_id seq_id) const {
    // the min of the total cache is the max of the two caches' min values
    return std::max(mem_attn->seq_pos_min(seq_id), mem_recr->seq_pos_min(seq_id));
}

llama_pos llama_memory_hybrid::seq_pos_max(llama_seq_id seq_id) const {
    // the max of the total cache is the min of the two caches' max values
    return std::min(mem_attn->seq_pos_max(seq_id), mem_recr->seq_pos_max(seq_id));
}

uint32_t llama_memory_hybrid::n_layers_in_file() const {
    return mem_attn->n_layers_in_file();
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = mem_attn->memory_breakdown();
    for (const auto & buft_size : mem_recr->memory_breakdown()) {
        mb[buft_size.first] += buft_size.second;
    }
    return mb;
}

void llama_memory_hybrid::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    mem_attn->state_write(io, seq_id, flags);
    mem_recr->state_write(io, seq_id, flags);
}

void llama_memory_hybrid::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    mem_attn->state_read(io, seq_id, flags);

    try {
        mem_recr->state_read(io, seq_id, flags);
    } catch (...) {
        // a failed restore leaves the sequence empty in both caches
        mem_attn->state_clear(seq_id);

        throw;
    }
}

bool llama_memory_hybrid::supports_sparse_kv() const {
    return supports_hybrid_state();
}

bool llama_memory_hybrid::supports_hybrid_state() const {
    return mem_attn && mem_recr &&
           mem_attn->supports_sparse_kv_ex(/*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true) &&
           mem_recr->supports_hybrid_recurrent();
}

bool llama_memory_hybrid::has_idx_cache() const {
    return false;
}

bool llama_memory_hybrid::get_kv_layer_types(
        uint32_t layer_idx,
        ggml_type * out_type_k,
        ggml_type * out_type_v,
        bool * out_v_trans) const {
    return mem_attn ? mem_attn->get_kv_layer_types(layer_idx, out_type_k, out_type_v, out_v_trans) : false;
}

int32_t llama_memory_hybrid::seq_inject_sparse_kv(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_kv_layer_view * layers,
        uint32_t n_layers) {
    GGML_UNUSED(seq_id);
    GGML_UNUSED(pos_offset);
    GGML_UNUSED(n_tokens);
    GGML_UNUSED(layers);
    GGML_UNUSED(n_layers);
    LLAMA_LOG_ERROR("%s: attention-only sparse KV injection is unsupported on hybrid memory; use llama_memory_seq_inject_hybrid_state()\n", __func__);
    return -1;
}

int32_t llama_memory_hybrid::seq_extract_sparse_kv(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_kv_layer_mut_view * layers,
        uint32_t n_layers) const {
    if (!supports_hybrid_state()) {
        return -1;
    }
    return mem_attn->seq_extract_sparse_kv_ex(seq_id, pos_start, n_tokens, layers, n_layers,
            nullptr, 0, /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true);
}

int32_t llama_memory_hybrid::seq_inject_hybrid_state(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens,
        const llama_hybrid_state_view * state) {
    if (!supports_hybrid_state() || !state || n_tokens == 0 || pos_offset < 0) {
        return -1;
    }
    if (state->idx_layers != nullptr || state->n_idx_layers != 0) {
        LLAMA_LOG_ERROR("%s: unexpected indexer layers on hybrid memory without idx cache\n", __func__);
        return -1;
    }

    // Phase 1: full preflight across both sub-caches before mutating any state.
    {
        const int32_t rc = mem_attn->validate_sparse_inject_ex(seq_id, pos_offset, n_tokens,
                state->kv_layers, state->n_kv_layers,
                state->tok_hist, state->n_tok_hist,
                /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true);
        if (rc != 0) {
            return rc;
        }
    }
    {
        const int32_t rc = mem_recr->validate_hybrid_inject(seq_id, pos_offset, n_tokens,
                state->recr_layers, state->n_recr_layers);
        if (rc != 0) {
            return rc;
        }
    }
    if (mem_attn->reserve_sparse_kv_inject_scratch(seq_id, n_tokens, state->kv_layers, state->n_kv_layers, &uploader) != 0 ||
        mem_recr->reserve_hybrid_inject_scratch(state->recr_layers, state->n_recr_layers) != 0) {
        return -1;
    }

    // Phase 2: atomic commit with RAII rollback clearing both sub-caches on error.
    uploader.reset_batch_stats();
    bool committed = false;
    struct hybrid_rollback_guard {
        llama_kv_cache           * attn;
        llama_memory_recurrent   * recr;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        bool                     & committed;
        ~hybrid_rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                try {
                    attn->state_clear(seq_id);
                } catch (...) {
                }
                try {
                    recr->clear_seq_state(seq_id);
                } catch (...) {
                }
            }
        }
    } guard { mem_attn.get(), mem_recr.get(), &uploader, seq_id, committed };

    {
        const int32_t rc = mem_attn->seq_inject_sparse_kv_ex(seq_id, pos_offset, n_tokens,
                state->kv_layers, state->n_kv_layers,
                state->tok_hist, state->n_tok_hist,
                /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true, nullptr, &uploader, llama_inject_validation::PREVALIDATED);
        if (rc != 0) {
            return rc;
        }
    }
    {
        const int32_t rc = mem_recr->seq_inject_hybrid(seq_id, pos_offset, n_tokens,
                state->recr_layers, state->n_recr_layers, &uploader, llama_inject_validation::PREVALIDATED);
        if (rc != 0) {
            return rc;
        }
    }

    uploader.finish();
    committed = true;
    return 0;
}

int32_t llama_memory_hybrid::seq_extract_hybrid_state(
        llama_seq_id seq_id,
        llama_pos pos_start,
        uint32_t n_tokens,
        const llama_hybrid_state_mut_view * state) const {
    if (!supports_hybrid_state() || !state || n_tokens == 0 || pos_start < 0) {
        return -1;
    }
    if (state->idx_layers != nullptr || state->n_idx_layers != 0) {
        return -1;
    }
    if ((state->kv_layers == nullptr && state->n_kv_layers != 0) ||
        (state->kv_layers != nullptr && state->n_kv_layers == 0)) {
        return -1;
    }
    if ((state->recr_layers == nullptr && state->n_recr_layers != 0) ||
        (state->recr_layers != nullptr && state->n_recr_layers == 0)) {
        return -1;
    }
    if ((state->tok_hist == nullptr && state->n_tok_hist != 0) ||
        (state->tok_hist != nullptr && state->n_tok_hist != n_tokens)) {
        return -1;
    }
    if (state->n_kv_layers == 0 && state->n_recr_layers == 0 && state->tok_hist == nullptr) {
        return -1;
    }

    // Phase 1: preflight across all requested sub-caches & cross-component writable output disjointness.
    std::vector<llama_memory_byte_range> dst_ranges;
    dst_ranges.reserve(
            std::min<size_t>(state->n_kv_layers, 256u) * 2u +
            std::min<size_t>(state->n_recr_layers, 256u) * 3u +
            (state->tok_hist ? 1u : 0u));
    if (state->n_kv_layers > 0 || state->tok_hist != nullptr) {
        const int32_t rc = mem_attn->validate_sparse_extract_ex(seq_id, pos_start, n_tokens,
                state->kv_layers, state->n_kv_layers,
                state->tok_hist, state->n_tok_hist,
                /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true, nullptr, &dst_ranges);
        if (rc != 0) {
            return rc;
        }
    }
    if (state->n_recr_layers > 0) {
        const int32_t rc = mem_recr->validate_hybrid_extract(seq_id, pos_start, n_tokens,
                state->recr_layers, state->n_recr_layers, nullptr, &dst_ranges);
        if (rc != 0) {
            return rc;
        }
    }
    if (!llama_memory_ranges_pairwise_disjoint(dst_ranges)) {
        LLAMA_LOG_ERROR("%s: overlapping caller output buffers across hybrid components are unsupported\n", __func__);
        return -1;
    }

    // Phase 2: extract requested buffers through a shared pinned download ring with a single synchronize.
    downloader.reset_batch_stats();
    if (state->n_kv_layers > 0 && mem_attn->get_n_layers() > 0) {
        const auto & kv_l0 = mem_attn->layers[0];
        if (!kv_l0.k_stream.empty() && kv_l0.k_stream[0]) {
            bool reserve_cb_err = false;
            downloader.reserve_for_tensor(kv_l0.k_stream[0], llama_pinned_download_ring::MAX_BUF_BYTES, &reserve_cb_err);
            if (reserve_cb_err) {
                return -1;
            }
        }
    }
    bool committed = false;
    struct dl_guard {
        llama_pinned_download_ring * dl;
        bool & committed;
        ~dl_guard() noexcept {
            if (!committed) {
                dl->abort_and_sync();
            }
        }
    } guard { &downloader, committed };

    if (state->n_kv_layers > 0 || state->tok_hist != nullptr) {
        const int32_t rc = mem_attn->seq_extract_sparse_kv_ex(seq_id, pos_start, n_tokens,
                state->kv_layers, state->n_kv_layers,
                state->tok_hist, state->n_tok_hist,
                /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true, &downloader);
        if (rc != 0) {
            return rc;
        }
    }
    if (state->n_recr_layers > 0) {
        const int32_t rc = mem_recr->seq_extract_hybrid(seq_id, pos_start, n_tokens,
                state->recr_layers, state->n_recr_layers, &downloader);
        if (rc != 0) {
            return rc;
        }
    }
    if (!downloader.finish()) {
        return -1;
    }

    committed = true;
    return 0;
}

std::unique_ptr<llama_memory_hydrated_snapshot> llama_memory_hybrid::capture_hydrated_snapshot(
        llama_seq_id seq_id,
        llama_pos pos_offset,
        uint32_t n_tokens) const {
    if (!supports_hybrid_state() || pos_offset != 0 || n_tokens == 0) {
        return nullptr;
    }
    auto kv_part = mem_attn->capture_hydrated_part(seq_id, pos_offset, n_tokens, /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true);
    if (!kv_part) {
        return nullptr;
    }
    auto recr_part = mem_recr->capture_hydrated_part(seq_id, pos_offset, n_tokens);
    if (!recr_part) {
        return nullptr;
    }
    auto snap = std::make_unique<llama_memory_hydrated_snapshot>();
    snap->kind        = LLAMA_HYDRATED_HYBRID;
    snap->n_tokens    = n_tokens;
    snap->pos_offset  = pos_offset;
    snap->total_bytes = kv_part->nbytes + recr_part->nbytes;
    snap->kv_base     = std::move(kv_part);
    snap->recr        = std::move(recr_part);
    return snap;
}

int32_t llama_memory_hybrid::restore_hydrated_snapshot(
        llama_seq_id seq_id,
        const llama_memory_hydrated_snapshot & snap) {
    if (!supports_hybrid_state() || snap.kind != LLAMA_HYDRATED_HYBRID || !snap.kv_base || !snap.recr) {
        return -1;
    }
    {
        const int32_t rc = mem_attn->validate_restore_hydrated_part(seq_id, *snap.kv_base, /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true);
        if (rc != 0) {
            return rc;
        }
    }
    {
        const int32_t rc = mem_recr->validate_restore_hydrated_part(seq_id, *snap.recr);
        if (rc != 0) {
            return rc;
        }
    }

    uploader.reset_batch_stats();
    bool committed = false;
    struct hybrid_rollback_guard {
        llama_kv_cache           * attn;
        llama_memory_recurrent   * recr;
        llama_pinned_upload_ring * ring;
        llama_seq_id               seq_id;
        bool                     & committed;
        ~hybrid_rollback_guard() noexcept {
            if (!committed) {
                ring->abort_and_sync();
                try {
                    attn->state_clear(seq_id);
                } catch (...) {
                }
                try {
                    recr->clear_seq_state(seq_id);
                } catch (...) {
                }
            }
        }
    } guard { mem_attn.get(), mem_recr.get(), &uploader, seq_id, committed };

    {
        const int32_t rc = mem_attn->restore_hydrated_part_ex(seq_id, *snap.kv_base, /*allow_mrope_1d=*/true, /*allow_ple_tok_hist=*/true, nullptr, /*prevalidated=*/true, &uploader);
        if (rc != 0) {
            return rc;
        }
    }
    {
        const int32_t rc = mem_recr->restore_hydrated_part(seq_id, *snap.recr, /*prevalidated=*/true, &uploader);
        if (rc != 0) {
            return rc;
        }
    }

    uploader.finish();
    committed = true;
    return 0;
}

llama_kv_cache * llama_memory_hybrid::get_mem_attn() const {
    return mem_attn.get();
}

llama_memory_recurrent * llama_memory_hybrid::get_mem_recr() const {
    return mem_recr.get();
}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_status status) : status(status) {}

llama_memory_hybrid_context::llama_memory_hybrid_context(llama_memory_hybrid * mem) :
    ctx_attn(mem->get_mem_attn()->init_full()),
    ctx_recr(mem->get_mem_recr()->init_full()),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
        llama_memory_hybrid * mem,
              llama_context * lctx,
                       bool   optimize) :
    ctx_attn(mem->get_mem_attn()->init_update(lctx, optimize)),
    ctx_recr(mem->get_mem_recr()->init_update(lctx, optimize)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

llama_memory_hybrid_context::llama_memory_hybrid_context(
              llama_memory_hybrid * mem,
                  slot_info_vec_t   sinfos_attn,
        std::vector<llama_ubatch>   ubatches) :
    ubatches(std::move(ubatches)),
    // note: here we copy the ubatches. not sure if this is ideal
    ctx_attn(new llama_kv_cache_context(mem->get_mem_attn(), std::move(sinfos_attn), this->ubatches)),
    ctx_recr(new llama_memory_recurrent_context(mem->get_mem_recr(), this->ubatches)),
    status(llama_memory_status_combine(ctx_attn->get_status(), ctx_recr->get_status())) {
}

bool llama_memory_hybrid_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    ctx_attn->next();
    ctx_recr->next();

    if (++i_next >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_memory_hybrid_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    bool res = true;

    res = res & ctx_attn->apply();
    res = res & ctx_recr->apply();

    return res;
}

llama_memory_status llama_memory_hybrid_context::get_status() const {
    return status;
}

const llama_ubatch & llama_memory_hybrid_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);
    return ubatches[i_next];
}

const llama_kv_cache_context * llama_memory_hybrid_context::get_attn() const {
    return static_cast<const llama_kv_cache_context *>(ctx_attn.get());
}

const llama_memory_recurrent_context * llama_memory_hybrid_context::get_recr() const {
    return static_cast<const llama_memory_recurrent_context *>(ctx_recr.get());
}
