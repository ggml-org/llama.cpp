#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <atomic>
#include <cstddef>
#include <limits>
#include <map>
#include <memory>
#include <functional>
#include <type_traits>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    // Relinquish ownership of all ggml contexts and backend buffers without freeing them.
    // Used on teardown only if an async DMA ring failed synchronization persistently,
    // preventing device-side DMA use-after-free.
    void release_all_buffers() noexcept {
        for (auto & [ctx, buf] : bufs) {
            (void) buf.release();
            (void) ctx.release();
        }
        bufs.clear();
    }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    // number of layers whose K/V are in the --kv-offload-dir file
    virtual uint32_t n_layers_in_file() const { return 0; }

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;

    //
    // external sparse-layer KV injection / extraction
    //

    virtual bool supports_sparse_kv() const { return false; }

    virtual bool get_kv_layer_types(
            uint32_t layer_idx,
            ggml_type * out_type_k,
            ggml_type * out_type_v,
            bool * out_v_trans) const {
        GGML_UNUSED(layer_idx);
        GGML_UNUSED(out_type_k);
        GGML_UNUSED(out_type_v);
        GGML_UNUSED(out_v_trans);
        return false;
    }

    virtual int32_t seq_inject_sparse_kv(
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
        return -1;
    }

    virtual int32_t seq_extract_sparse_kv(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_kv_layer_mut_view * layers,
            uint32_t n_layers) const {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(pos_start);
        GGML_UNUSED(n_tokens);
        GGML_UNUSED(layers);
        GGML_UNUSED(n_layers);
        return -1;
    }

    //
    // external hybrid state injection / extraction
    //

    virtual bool supports_hybrid_state() const { return false; }
    virtual bool has_idx_cache()         const { return false; }

    virtual int32_t seq_inject_hybrid_state(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens,
            const llama_hybrid_state_view * state) {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(pos_offset);
        GGML_UNUSED(n_tokens);
        GGML_UNUSED(state);
        return -1;
    }

    virtual int32_t seq_extract_hybrid_state(
            llama_seq_id seq_id,
            llama_pos pos_start,
            uint32_t n_tokens,
            const llama_hybrid_state_mut_view * state) const {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(pos_start);
        GGML_UNUSED(n_tokens);
        GGML_UNUSED(state);
        return -1;
    }

    //
    // device/native hydrated snapshot capture / restore
    //

    virtual std::unique_ptr<llama_memory_hydrated_snapshot> capture_hydrated_snapshot(
            llama_seq_id seq_id,
            llama_pos pos_offset,
            uint32_t n_tokens) const {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(pos_offset);
        GGML_UNUSED(n_tokens);
        return nullptr;
    }

    virtual int32_t restore_hydrated_snapshot(
            llama_seq_id seq_id,
            const llama_memory_hydrated_snapshot & snap) {
        GGML_UNUSED(seq_id);
        GGML_UNUSED(snap);
        return -1;
    }
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;

// Reusable multi-buffered pinned host staging ring for async H2D tensor uploads with a single end-of-batch synchronize.
class llama_pinned_upload_ring {
public:
    static constexpr size_t NUM_SLOTS          = 4u;
    static constexpr size_t DEFAULT_SLOT_BYTES =  8u * 1024u * 1024u;
    static constexpr size_t MAX_SLOT_BYTES     = 32u * 1024u * 1024u;
    static constexpr size_t ALIGN_BYTES        = 64u;

    llama_pinned_upload_ring() = default;
    ~llama_pinned_upload_ring() noexcept;

    llama_pinned_upload_ring(const llama_pinned_upload_ring &) = delete;
    llama_pinned_upload_ring & operator=(const llama_pinned_upload_ring &) = delete;

    void reset_batch_stats();

    // Acquire a contiguous pinned staging slice for direct conversion/packing into tensor's device stream.
    // Returns nullptr for host buffers, non-async devices, or sizes exceeding the ring slot cap.
    void * try_begin_stage(ggml_tensor * tensor, size_t nbytes, ggml_backend_t & out_backend);

    // Enqueue an async 1D/2D H2D transfer from a slice previously obtained via try_begin_stage().
    void commit_staged_1d(ggml_backend_t backend, ggml_tensor * tensor, const void * staged_ptr, size_t dst_offset, size_t nbytes);
    void commit_staged_2d(
            ggml_backend_t backend,
            ggml_tensor * tensor,
            const void * staged_ptr,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            size_t stride_data);

    // Pre-resolve pinned ring or reserve bounded fallback staging before destructive mutations (e.g. seq_rm).
    bool prepare_tiled_upload(ggml_tensor * tensor, size_t row_bytes, size_t n_rows);

    using tile_1d_fn_t = bool (*)(void * ctx, uint8_t * dst, size_t row_start, size_t row_count);
    using tile_2d_fn_t = bool (*)(void * ctx, uint8_t * dst, size_t dst_stride, size_t row_start, size_t row_count);

    // Directly write/convert contiguous 1D rows into bounded pinned upload tiles (without intermediate
    // pageable staging, extra memcpy, or std::function heap allocation) and enqueue async H2D DMA per tile,
    // retaining pinned ownership via event fencing until DMA completion. Falls back safely to direct
    // plain-CPU writes or bounded synchronous staging for non-GPU, non-async, unaligned, or oversized-row layouts.
    bool upload_1d_tiled(
            ggml_tensor * tensor,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_rows,
            tile_1d_fn_t fill_tile,
            void * ctx);

    bool upload_1d_tiled(
            ggml_tensor * tensor,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_rows,
            std::nullptr_t) {
        return upload_1d_tiled(tensor, dst_offset, row_bytes, n_rows, static_cast<tile_1d_fn_t>(nullptr), nullptr);
    }

    template <typename Fn, typename = std::enable_if_t<
            !std::is_same_v<std::decay_t<Fn>, std::nullptr_t> &&
            !std::is_convertible_v<Fn, tile_1d_fn_t>>>
    bool upload_1d_tiled(
            ggml_tensor * tensor,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_rows,
            Fn && fill_tile) {
        auto thunk = [](void * c, uint8_t * dst, size_t row_start, size_t row_count) -> bool {
            return (*static_cast<std::remove_reference_t<Fn> *>(c))(dst, row_start, row_count);
        };
        return upload_1d_tiled(
                tensor, dst_offset, row_bytes, n_rows,
                thunk, const_cast<void *>(static_cast<const void *>(std::addressof(fill_tile))));
    }

    // Directly write/convert 2D strided rows (e.g. transposed V slabs) into bounded pinned upload tiles
    // and enqueue async 2D H2D DMA per tile. `dst_stride` is guaranteed >= `row_bytes` (`row_bytes` for
    // packed GPU/fallback tiles and `n_copies > 1 ? stride_tensor : row_bytes` for direct plain-CPU writes).
    bool upload_2d_tiled(
            ggml_tensor * tensor,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            tile_2d_fn_t fill_tile,
            void * ctx);

    bool upload_2d_tiled(
            ggml_tensor * tensor,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            std::nullptr_t) {
        return upload_2d_tiled(tensor, dst_offset, row_bytes, n_copies, stride_tensor, static_cast<tile_2d_fn_t>(nullptr), nullptr);
    }

    template <typename Fn, typename = std::enable_if_t<
            !std::is_same_v<std::decay_t<Fn>, std::nullptr_t> &&
            !std::is_convertible_v<Fn, tile_2d_fn_t>>>
    bool upload_2d_tiled(
            ggml_tensor * tensor,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            Fn && fill_tile) {
        auto thunk = [](void * c, uint8_t * dst, size_t dst_stride, size_t row_start, size_t row_count) -> bool {
            return (*static_cast<std::remove_reference_t<Fn> *>(c))(dst, dst_stride, row_start, row_count);
        };
        return upload_2d_tiled(
                tensor, dst_offset, row_bytes, n_copies, stride_tensor,
                thunk, const_cast<void *>(static_cast<const void *>(std::addressof(fill_tile))));
    }

    // Copy arbitrary host memory into tensor asynchronously through the pinned ring (chunks automatically if > slot cap).
    void upload_1d(ggml_tensor * tensor, const void * src, size_t dst_offset, size_t nbytes);
    void upload_2d(
            ggml_tensor * tensor,
            const void * src,
            size_t dst_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            size_t stride_data);
    void upload_zeros(ggml_tensor * tensor, size_t dst_offset, size_t nbytes);

    // Synchronize all touched upload backends once at the end of Phase 2.
    void finish();

    // Non-throwing synchronization for rollback paths prior to scrubbing device tensors.
    void abort_and_sync() noexcept;

    size_t last_sync_count()               const { return batch_sync_count; }
    size_t last_async_transfer_count()     const { return batch_async_transfers; }
    size_t last_sync_transfer_count()      const { return batch_sync_transfers; }
    size_t last_direct_pinned_tile_count() const { return batch_direct_pinned_tiles; }
    bool   has_pinned_ring_for(ggml_tensor * tensor);
    size_t slot_capacity_for(ggml_tensor * tensor);
    bool   has_unconfirmed_dma() const noexcept;

private:
    struct ring_slot {
        ggml_backend_buffer_ptr buf;
        uint8_t *               ptr       = nullptr;
        size_t                  cap       = 0;
        size_t                  used      = 0;
        ggml_backend_event_ptr  ev;
        bool                    in_flight = false;
    };

    struct device_ring {
        ggml_backend_dev_t dev     = nullptr;
        ggml_backend_ptr   backend; // destroyed after slots
        ring_slot          slots[NUM_SLOTS];
        size_t             cur               = 0;
        size_t             failed_grow_floor = std::numeric_limits<size_t>::max();
        bool               touched           = false;
        bool               sync_failed       = false;
        bool               usable            = false;
        bool               probed            = false;
    };

    device_ring * resolve_ring(ggml_tensor * tensor);
    bool          ensure_slot_capacity(device_ring & ring, size_t needed);
    uint8_t *     acquire_stage(device_ring & ring, size_t nbytes);
    void          sync_ring(device_ring & ring);

    std::map<ggml_backend_dev_t, std::unique_ptr<device_ring>> rings;
    std::vector<uint8_t> fallback_staging;
    bool in_callback = false;

    size_t batch_sync_count          = 0;
    size_t batch_async_transfers     = 0;
    size_t batch_sync_transfers      = 0;
    size_t batch_direct_pinned_tiles = 0;
};

// Reusable pinned host staging buffer for batched async D2H tensor downloads with a single synchronize per flush
// and byte-aware parallel range-sliced conversion across worker threads.
class llama_pinned_download_ring {
public:
    static constexpr size_t DEFAULT_BUF_BYTES =  16u * 1024u * 1024u;
    static constexpr size_t MAX_BUF_BYTES     = 128u * 1024u * 1024u;
    static constexpr size_t ALIGN_BYTES       =  64u;

    using tiled_1d_fn_t = std::function<bool(const uint8_t * src, size_t row_start, size_t row_count)>;
    using tiled_2d_fn_t = std::function<bool(const uint8_t * src, size_t src_stride, size_t row_start, size_t row_count)>;

    llama_pinned_download_ring() = default;
    ~llama_pinned_download_ring() noexcept;

    llama_pinned_download_ring(const llama_pinned_download_ring &) = delete;
    llama_pinned_download_ring & operator=(const llama_pinned_download_ring &) = delete;

    void reset_batch_stats();

    bool reserve_for_tensor(const ggml_tensor * tensor, size_t total_hint_bytes, bool * out_callback_error = nullptr);

    bool enqueue_1d(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t nbytes,
            std::function<bool(const uint8_t *)> on_complete,
            bool * out_callback_error = nullptr);

    bool enqueue_2d(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            std::function<bool(const uint8_t *)> on_complete,
            bool * out_callback_error = nullptr);

    // Enqueue async 1D/2D D2H transfers whose conversion callbacks can be split across independent
    // row ranges on flush. `src` always points to `row_start`; for 2D, `src_stride >= row_bytes`.
    bool enqueue_1d_tiled(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t row_bytes,
            size_t n_rows,
            tiled_1d_fn_t on_tile,
            bool * out_callback_error = nullptr);

    bool enqueue_2d_tiled(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            tiled_2d_fn_t on_tile,
            bool * out_callback_error = nullptr);

    // Full-path range-splittable 1D/2D download + conversion:
    //   1. Enqueues async D2H into pinned download buffer on async GPU backends (<= MAX_BUF_BYTES).
    //   2. Reads directly in parallel from aligned contiguous plain-CPU tensors with zero staging copy.
    //   3. Falls back safely to tiled synchronous reads + parallel slice conversion using staging
    //      bounded by max(DEFAULT_BUF_BYTES [16 MiB], row_bytes); oversized single-row staging
    //      (> DEFAULT_BUF_BYTES) is released immediately after the call completes.
    bool download_1d_tiled(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t row_bytes,
            size_t n_rows,
            tiled_1d_fn_t on_tile);

    bool download_2d_tiled(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            tiled_2d_fn_t on_tile);

    bool finish();
    void abort_and_sync() noexcept;

    size_t last_sync_count()           const { return batch_sync_count; }
    size_t last_async_transfer_count() const { return batch_async_transfers; }
    size_t last_sync_transfer_count()  const { return batch_sync_transfers; }
    size_t last_flush_max_threads()    const { return batch_flush_max_threads; }
    size_t last_flush_slice_count()    const { return batch_flush_slice_count; }
    bool   has_pinned_buf_for(const ggml_tensor * tensor);
    size_t buf_capacity_for(const ggml_tensor * tensor);
    size_t fallback_staging_capacity() const { return fallback_staging.capacity(); }
    bool   has_unconfirmed_dma() const noexcept;

private:
    struct pending_op {
        const uint8_t *                      ptr       = nullptr;
        size_t                               nbytes    = 0;
        size_t                               row_bytes = 0;
        size_t                               n_rows    = 0;
        bool                                 is_2d     = false;
        std::function<bool(const uint8_t *)> legacy_fn;
        tiled_1d_fn_t                        tiled_1d_fn;
        tiled_2d_fn_t                        tiled_2d_fn;
    };

    struct work_slice {
        size_t op_idx    = 0;
        size_t row_start = 0;
        size_t row_count = 0;
    };

    struct device_buf {
        ggml_backend_dev_t      dev               = nullptr;
        ggml_backend_ptr        backend; // destroyed after buf
        ggml_backend_buffer_ptr buf;
        uint8_t *               ptr               = nullptr;
        size_t                  cap               = 0;
        size_t                  used              = 0;
        size_t                  failed_grow_floor = std::numeric_limits<size_t>::max();
        bool                    probed            = false;
        bool                    usable            = false;
        bool                    touched           = false;
        bool                    sync_failed       = false;
        std::vector<pending_op> ops;
        std::vector<pending_op> flush_ops; // reusable flush buffer preserving capacity
    };

    device_buf * resolve_buf(const ggml_tensor * tensor);
    bool         ensure_capacity(device_buf & db, size_t needed, bool * out_callback_error = nullptr);
    bool         flush_device(device_buf & db);
    bool         enqueue_1d_tiled_impl(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t row_bytes,
            size_t n_rows,
            tiled_1d_fn_t & on_tile,
            bool * out_callback_error);
    bool         enqueue_2d_tiled_impl(
            const ggml_tensor * tensor,
            size_t src_offset,
            size_t row_bytes,
            size_t n_copies,
            size_t stride_tensor,
            tiled_2d_fn_t & on_tile,
            bool * out_callback_error);
    bool         run_1d_tiled_parallel(
            const uint8_t * tile_base,
            size_t row_bytes,
            size_t base_row_start,
            size_t tile_rows,
            const tiled_1d_fn_t & on_tile);
    bool         run_2d_tiled_parallel(
            const uint8_t * tile_base,
            size_t row_bytes,
            size_t src_stride,
            size_t base_row_start,
            size_t tile_rows,
            const tiled_2d_fn_t & on_tile);

    std::map<ggml_backend_dev_t, std::unique_ptr<device_buf>> bufs;
    std::vector<work_slice> flush_slices; // reusable slice buffer preserving capacity
    std::vector<uint8_t> fallback_staging;
    bool in_callback = false;

    size_t batch_sync_count        = 0;
    size_t batch_async_transfers   = 0;
    size_t batch_sync_transfers    = 0;
    size_t batch_flush_max_threads = 0;
    size_t batch_flush_slice_count = 0;
};

struct llama_kv_hydrated_layer {
    uint32_t                   layer_idx = 0;
    uint32_t                   n_embd_k  = 0;
    uint32_t                   n_embd_v  = 0;
    ggml_type                  type_k    = GGML_TYPE_F32;
    ggml_type                  type_v    = GGML_TYPE_F32;
    bool                       v_trans   = false;
    bool                       v_on_host = false;
    ggml_backend_buffer_type_t buft_k    = nullptr;
    ggml_backend_buffer_type_t buft_v    = nullptr;
    ggml_tensor *              k_tensor  = nullptr;
    ggml_tensor *              v_tensor  = nullptr;
    std::vector<uint8_t>       v_host;
};

struct llama_kv_hydrated_part {
    uint32_t                                                          n_tokens     = 0;
    llama_pos                                                         pos_offset   = 0;
    bool                                                              v_trans      = false;
    bool                                                              is_mla       = false;
    bool                                                              is_indexer   = false;
    bool                                                              has_tok_hist = false;
    std::vector<llama_token>                                          tok_hist;
    std::vector<llama_kv_hydrated_layer>                              layers;
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;
    size_t                                                            nbytes       = 0;
};

struct llama_recr_hydrated_layer {
    uint32_t                   layer_idx = 0;
    ggml_type                  type_r    = GGML_TYPE_F32;
    ggml_type                  type_s    = GGML_TYPE_F32;
    ggml_type                  type_p    = GGML_TYPE_F32;
    int64_t                    r_ne0     = 0;
    uint32_t                   s_elems   = 0;
    int64_t                    p_ne0     = 0;
    ggml_backend_buffer_type_t buft_r    = nullptr;
    ggml_backend_buffer_type_t buft_s    = nullptr;
    ggml_backend_buffer_type_t buft_p    = nullptr;
    ggml_tensor *              r_tensor  = nullptr;
    ggml_tensor *              s_tensor  = nullptr;
    ggml_tensor *              p_tensor  = nullptr;
};

struct llama_recr_hydrated_part {
    uint32_t                                                          n_tokens   = 0;
    llama_pos                                                         pos_offset = 0;
    bool                                                              rs_replay  = false;
    std::vector<llama_recr_hydrated_layer>                            layers;
    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;
    size_t                                                            nbytes     = 0;
};

enum llama_memory_hydrated_kind {
    LLAMA_HYDRATED_KV          = 0,
    LLAMA_HYDRATED_ISWA        = 1,
    LLAMA_HYDRATED_HYBRID      = 2,
    LLAMA_HYDRATED_HYBRID_ISWA = 3,
    LLAMA_HYDRATED_HYBRID_IDX  = 4,
};

struct llama_memory_hydrated_snapshot {
    llama_memory_hydrated_kind                kind           = LLAMA_HYDRATED_KV;
    uint32_t                                  n_tokens       = 0;
    llama_pos                                 pos_offset     = 0;
    bool                                      has_swa        = false;
    bool                                      has_idx        = false;
    bool                                      idx_all_pooled = false;
    std::unique_ptr<llama_kv_hydrated_part>   kv_base;
    std::unique_ptr<llama_kv_hydrated_part>   kv_swa;
    std::unique_ptr<llama_kv_hydrated_part>   kv_idx;
    std::unique_ptr<llama_recr_hydrated_part> recr;
    size_t                                    total_bytes    = 0;
};

// Batched tensor copy for hydrated snapshot capture/restore: delegates directly to
// ggml_backend_tensor_copy_n for all non-CPU/device buffers, small copies, and
// cross-pair overlapping batches, and parallelizes large verified-disjoint CPU
// host-to-host copies across worker threads. Individual (srcs[i], dsts[i]) pairs
// must satisfy ggml_backend_tensor_copy_n's non-overlap precondition.
void llama_memory_copy_tensors_n(
        const ggml_tensor * const * srcs,
        ggml_tensor * const * dsts,
        size_t n_tensors);

struct llama_memory_byte_range {
    uintptr_t lo = 0u;
    uintptr_t hi = 0u;
};

// Append a writable destination interval [ptr, ptr + nbytes) with checked non-null and
// uintptr_t wrap validation. Returns false on null non-empty pointer or address overflow.
bool llama_memory_append_writable_range(
        std::vector<llama_memory_byte_range> & ranges,
        const void * ptr,
        size_t nbytes);

// Verify all recorded writable byte ranges are pairwise disjoint (O(N log N) sort + sweep).
bool llama_memory_ranges_pairwise_disjoint(std::vector<llama_memory_byte_range> & ranges);

enum class llama_inject_validation : uint8_t {
    REQUIRED     = 0,
    PREVALIDATED = 1,
};

// Explicit allowlist of non-IQ KV/recurrent storage types supported for sparse/hybrid F32 roundtrip.
bool llama_memory_type_supports_f32_roundtrip(ggml_type type, uint32_t n_cols);

// Pre-quantization per-block numeric bounds check preventing float-to-int UB and FP16 scale/min
// overflow before calling ggml from_float_ref quantizers.
bool llama_memory_validate_quant_f32_blocks(ggml_type dst_type, const float * src, int64_t n_elems);

using llama_memory_parallel_fn_t = bool (*)(void * ctx, size_t task_idx);

// Execute independent work items in parallel when total_bytes >= min_parallel_bytes, stopping early
// on first failure. Worker count is bounded by CPU affinity (up to 16), n_tasks, and
// max(1, total_bytes / min_bytes_per_worker). Returns true iff every task returns true; on failure,
// writes the smallest failing task index to out_first_failed (if non-null).
// Uses non-owning function pointer + context to avoid std::function heap allocations on hot/Phase-2 paths.
bool llama_memory_parallel_for_raw(
        size_t n_tasks,
        size_t total_bytes,
        size_t min_parallel_bytes,
        llama_memory_parallel_fn_t fn,
        void * ctx,
        size_t * out_first_failed = nullptr,
        size_t min_bytes_per_worker = 1u * 1024u * 1024u,
        size_t * out_threads_used = nullptr);

template <typename Fn>
inline bool llama_memory_parallel_for(
        size_t n_tasks,
        size_t total_bytes,
        size_t min_parallel_bytes,
        Fn && fn,
        size_t * out_first_failed = nullptr,
        size_t min_bytes_per_worker = 1u * 1024u * 1024u,
        size_t * out_threads_used = nullptr) {
    auto thunk = [](void * c, size_t task_idx) -> bool {
        return (*static_cast<std::remove_reference_t<Fn> *>(c))(task_idx);
    };
    return llama_memory_parallel_for_raw(
            n_tasks, total_bytes, min_parallel_bytes,
            thunk, const_cast<void *>(static_cast<const void *>(std::addressof(fn))),
            out_first_failed, min_bytes_per_worker, out_threads_used);
}
