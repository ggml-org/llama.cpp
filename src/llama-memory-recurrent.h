#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <string>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
                         bool   rs_replay,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;

    // LLAMA_RS_STRIDE: the largest position p <= p0 for which seq_rm(seq_id, p, -1) is possible with the rollback
    // snapshots of the last ubatch (p == p0: exactly; p < p0: the tokens p..p0-1 have to be decoded again), -1 if none
    llama_pos seq_rm_floor(llama_seq_id seq_id, llama_pos p0) const;
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    // LLAMA_RS_STRIDE=<rows> (opt-in; 0 = unset = off, then nothing below is used). Strided rollback snapshots: a ubatch
    // of n tokens per sequence with K < n <= rows (K = n_rs_seq + 1) keeps, instead of the states after its last K
    // tokens, the final state in plane 0 and the states after the tokens 0, S, 2S, ... in the planes K-1, K-2, ...
    // with S = ceil((n - 1) / (K - 1)). A rollback inside such a ubatch is possible to every kept token (seq_rm), and
    // to any other token by rolling back to the kept one before it and decoding the tokens in between again
    // (seq_rm_floor tells the caller how many). No memory is added: the planes are the n_rs_seq ones. The batch
    // splitter keeps a sequence of up to `rows` tokens in one ubatch (llama_batch_allocr::split_equal n_keep_whole).
    // Only for the model graphs that store their recurrent rows through build_conv_state_store and
    // llm_build_delta_net_base::build_recurrent_attn, and backends whose GATED_DELTA_NET reads the stride (CPU, SYCL).
    uint32_t rs_stride_rows = 0;

    // the stride S of a ubatch with n_seq_tokens tokens per sequence; 1 = the classic layout
    uint32_t rs_stride_for(uint32_t n_seq_tokens) const {
        const uint32_t K = n_rs_seq + 1;
        if (rs_stride_rows == 0 || K < 2 || n_seq_tokens <= K || n_seq_tokens > rs_stride_rows) {
            return 1;
        }
        return (n_seq_tokens - 1 + K - 2) / (K - 1);
    }

    // deferred commit: keep one state plane plus the inputs of the last ubatch, replay the accepted part in the next ubatch
    bool rs_replay = false;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_ssm_scan)
        uint32_t rs_max = 0;

        // LLAMA_RS_STRIDE: the last ubatch had rs_n tokens of this sequence and kept strided snapshots (rs_stride > 1,
        // then rs_max is 0): the state after its token t (t < rs_n - 1, t % rs_stride == 0) is in plane
        // n_rs_seq - t / rs_stride
        uint32_t rs_stride = 1;
        uint32_t rs_n      = 0;

        // rs_replay: valid tokens in the pending rows, and the pending tokens the current ubatch replays
        uint32_t rs_pend = 0;
        uint32_t rs_rep  = 0;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // rs_replay pending gdn inputs: k, v, and the gates then the betas
    std::vector<ggml_tensor *> spk_l;
    std::vector<ggml_tensor *> spv_l;
    std::vector<ggml_tensor *> spgb_l;

    // the rollback slot order {K-1, ..., 0} (I32 [K], K = n_rs_seq + 1) of build_conv_state_store as a constant that lives
    // in the same buffer type as the cache tensors, one per buffer type in use: a store reads it on the device that holds
    // its cache tensors, so the scheduler makes no per-graph copy of it. nullptr without rollback slots or for a buffer
    // type that holds no cache tensor
    ggml_tensor * get_conv_slot_rev(ggml_backend_buffer_type_t buft) const;

    //
    // speculative tape (opt-in, LLAMA_SRV_SPEC_TAPE in the server, see llama_spec_tape_arm in llama.h)
    //
    // While a long draft is verified, the graph copies the inputs of every recurrent layer (the conv inputs of the
    // delta net, its gate and beta, and the PLE conv inputs) into a per-sequence tape. After a partial acceptance the
    // pre-batch state is restored from the checkpoint and only the recurrent layers are run again over the accepted
    // rows (tape_rebuild in llama-context), instead of decoding them again through the whole model.

    struct tape_layer {
        ggml_tensor * x = nullptr; // [rows, conv_channels, n_seq_max]: delta-net conv input columns (qkv before the conv)
        ggml_tensor * g = nullptr; // [H_v, rows, n_seq_max]: gate as fed to GATED_DELTA_NET
        ggml_tensor * b = nullptr; // [H_v, rows, n_seq_max]: beta as fed to GATED_DELTA_NET
        ggml_tensor * p = nullptr; // [rows, hc_dim, n_seq_max]: PLE conv input columns (PLE layers only)

        // device checkpoint (LLAMA_SRV_SPEC_TAPE_DEVCKPT): the recurrent rows of a sequence before the verify batch
        ggml_tensor * save_s = nullptr; // [n_embd_s, n_seq_max]
        ggml_tensor * save_r = nullptr; // [n_embd_r, n_seq_max]
        ggml_tensor * save_p = nullptr; // [ple_conv_state, n_seq_max] (PLE layers only)
    };

    struct tape_seg {
        uint32_t row0; // first tape row written by one ubatch
        uint32_t n;    // rows of this sequence in that ubatch (the n_seq_tokens the conv kernels ran with)
    };

    struct tape_arm_state {
        bool      on     = false;
        bool      bad    = false; // a row fell outside the tape, or the rows did not arrive in order
        llama_pos pos0   = -1;    // position of tape row 0
        uint32_t  n_rows = 0;     // rows announced by tape_arm
        uint32_t  n_seen = 0;     // rows written so far (in order)

        bool      dev_saved = false; // tape_save ran: the state before row 0 is in the save tensors
        uint32_t  save_cell = 0;     // the cell it was read from (and is restored to)
        llama_pos save_pos  = -1;    // its position (pos0 - 1)
        std::vector<tape_seg> segs;
    };

    // fallback codes (negative), shared with llama_spec_tape_* in llama.h
    enum {
        TAPE_OK            =  0,
        TAPE_E_UNSUPPORTED = -1, // not a qwen4exp-style recurrent memory, non-F32 cache, no snapshots, ...
        TAPE_E_ALLOC       = -2, // the tape buffers could not be allocated (also every later call)
        TAPE_E_TOO_LONG    = -3, // more rows than the tape holds
        TAPE_E_NOT_ARMED   = -4,
        TAPE_E_INCOMPLETE  = -5, // rows missing / out of order / outside the tape
        TAPE_E_CELL        = -6, // the sequence's state cell is shared or not where the graph would read it
        TAPE_E_GRAPH       = -7, // the rebuild graph could not be built, allocated or computed
    };

    std::vector<tape_layer> tape;
    std::vector<tape_arm_state> tape_arms;
    int      tape_status = 0; // 0 = not allocated yet, 1 = ready, < 0 = TAPE_E_* (permanent)
    int      tape_save_status = 0; // the same for the device checkpoint tensors
    uint32_t tape_rows   = 0;

    // the ubatch the tape copies of the next graph belong to (set in apply(), see tape_on_apply)
    const llama_pos * tape_plan_pos = nullptr;
    uint32_t          tape_plan_n_tokens = 0;
    bool              tape_plan_any = false;
    std::vector<int64_t> tape_plan_row0; // per sequence index s of that ubatch: first tape row, or -1

    int32_t tape_alloc(uint32_t n_rows);
    int32_t tape_save_alloc();

    // device checkpoint: the row the current state of seq_id is read from (as state_write reads it), its cell and
    // position; TAPE_OK or a TAPE_E_* code
    int32_t tape_save_src(llama_seq_id seq_id, uint32_t & src_row, uint32_t & cell, llama_pos & pos) const;
    void    tape_save_done(llama_seq_id seq_id, uint32_t cell, llama_pos pos);

    // rebuild / restore from the device checkpoint: the cell must still be the saved one, alone, no pending rollback
    int32_t tape_check_saved(llama_seq_id seq_id, uint32_t & cell) const;
    void    tape_restore_done(llama_seq_id seq_id);

    // B70-C30: find_slot's "gather and re-order" swaps cell metadata so that a ubatch's sequences sit in contiguous
    // cells, which can move the tail cell of a sequence that is NOT in that ubatch (e.g. two slots' prompt ubatch while
    // a third slot's verify holds a device checkpoint). The device checkpoint rows are per seq_id, not per cell, so
    // the saved state stays valid: follow the sequence to its current tail cell when that cell holds it alone with no
    // pending copy or rollback plane. Returns TAPE_OK (unchanged), 1 (moved, save_cell updated) or TAPE_E_CELL.
    // LLAMA_SPEC_TAPE_FOLLOW_CELL=0 restores the old refusal (then the server aborts as before).
    int32_t  tape_follow_tail(llama_seq_id seq_id);
    uint64_t tape_n_follow = 0; // moves followed (diagnostics)

    // human-readable tape and device-checkpoint sizes per buffer (per sequence), for the server log
    std::string tape_describe() const;
    int32_t tape_arm(llama_seq_id seq_id, llama_pos pos0, uint32_t n_rows, uint32_t rows_max);
    void    tape_disarm(llama_seq_id seq_id);
    void    tape_on_apply(const llama_ubatch & ubatch);

    // tape row of the first token of sequence index s of this ubatch, or -1 if this ubatch writes no tape for it
    int64_t tape_row0(const llama_ubatch & ubatch, uint32_t s) const;
    bool    tape_plan_active(const llama_ubatch & ubatch) const;

    // checks that rows 0..n_keep-1 of seq_id are on the tape and that its state cell can be rebuilt in place
    int32_t tape_check(llama_seq_id seq_id, uint32_t n_keep, uint32_t & cell) const;

    // after the rebuild graph ran: the cell now holds the state after tape row n_keep - 1
    void    tape_commit(llama_seq_id seq_id, uint32_t cell, uint32_t n_keep, bool keep_armed);

    // copy the recurrent rows (s, r, p of every layer) of the sequence's cell at rollback plane `plane` to dst;
    // returns the number of bytes (dst == nullptr: only the size)
    size_t  tape_read_state(llama_seq_id seq_id, uint32_t plane, uint8_t * dst, size_t n) const;

    size_t  tape_bytes_per_seq(std::map<ggml_backend_buffer_type_t, size_t> * per_buft = nullptr) const;

    const llama_hparams & get_hparams() const { return hparams; }
    uint32_t get_n_seq_max() const { return n_seq_max; }

private:
    llama_memory_bufs tape_bufs { false };

    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // the constants of get_conv_slot_rev (own buffers: clear(true) wipes the cache buffers, not these)
    llama_memory_bufs conv_rev_bufs;
    std::map<ggml_backend_buffer_type_t, ggml_tensor *> conv_slot_rev;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;
    bool     get_rs_in_place() const; // every state of the ubatch is read from its own cell

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_spk_l (int32_t il) const;
    ggml_tensor * get_spv_l (int32_t il) const;
    ggml_tensor * get_spgb_l(int32_t il) const;

    ggml_tensor * get_conv_slot_rev(ggml_backend_buffer_type_t buft) const;

    int32_t s_copy(int i) const;

    // the memory module (for the speculative tape of the graph)
    llama_memory_recurrent * get_mem() const { return mem; }

    bool     get_rs_replay() const;
    bool     get_rs_snapshots() const; // rollback keeps per-seq snapshots: the states are never in place
    uint32_t get_rs_rep(int i) const; // pending tokens replayed by ubatch seq i

private:
    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
