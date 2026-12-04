#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <functional>
#include <map>
#include <set>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;
class llama_memory_recurrent;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    // gen-overlap r2: lanes (llama_set_lanes / llama_set_lane) and direct backend mode (llama_set_backend_direct)
    bool set_lanes(int32_t n_lanes, int32_t n_rows);
    int32_t h_nextn_seq_row0() const;
    bool set_lane(int32_t lane);
    int32_t get_lane() const { return lane_cur; }
    void set_logits_host(bool on) { logits_host = on; } // llama_set_logits_host: the active lane
    void set_backend_direct(bool direct);

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);
    float * get_embeddings_span(int32_t span);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // device argmax read-back, see llama_set_ids_readback() / llama_get_argmax_ith()
    bool        set_ids_readback(int32_t mode, int32_t n_rows);
    llama_token get_argmax_ith(int32_t i);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    void set_nextn_layer_offset(int32_t offset);
    bool set_mtp_chain(int32_t n);
    int32_t get_mtp_chain_fed(int32_t * ids, int32_t n);
    // arc/draft-chain, see llama_mtp_dchain_*
    bool    dchain_init();
    bool    dchain_begin(int32_t n_passes);
    int32_t dchain_end();
    bool    dchain_get(int32_t pass, int32_t i_batch, llama_mtp_dchain_tok * out, const float ** h_row);
    bool    dchain_arm(llm_graph_result * res, const llama_ubatch & ubatch);
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch_ext                & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // copy t_embd_span rows to embd_span, see llama_ubatch_get_spans()
    void output_embd_spans(const llama_ubatch & ubatch, ggml_tensor * t_embd_span);

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    // llama_set_ids_readback: copy row j (an output row after output_reorder) to host memory if it is still on the
    // device; mark it as handed out (LLAMA_HOST_TIMING_N_ROWS_USED); run the mode 2 comparison once per decode
    void ids_fetch_row(int64_t j);
    void ids_check();

public:
    // llama_set_logits_topk
    bool set_logits_topk(int32_t k);
    bool get_logits_topk_ith(int32_t i, int32_t * n, const int32_t ** ids, const float ** vals, float * bound);
private:
    void topk_fetch_full();   // read the last decode's logits back (all rows), placed after output_reorder
    void topk_build();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;
        std::map<llama_seq_id, std::string>     sampler_sigs; // chain structure the last reserve saw, per sequence

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // span embeddings output, see llama_get_embeddings_pool_span()
    std::map<int32_t, std::vector<float>> embd_span;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    // llama_set_ids_readback (mode 0 = off: nothing below is used)
    //   logits_dev: F32 [n_vocab, ids_cap + 1] on the output device; rows 0..ids_cap-1 hold output rows of the last
    //   decode, row ids_cap is a scratch row for ubatches that do not fit (their logits are read back as before)
    int32_t                 ids_mode = 0;
    bool                    logits_host = false; // llama_set_logits_host: per lane (lane_state), off = as before
    int64_t                 ids_cap  = 0;
    ggml_context_ptr        ctx_logits_dev;
    ggml_backend_buffer_ptr buf_logits_dev;
    ggml_tensor *           logits_dev = nullptr;
    int64_t                 ids_row0      = 0; // first output row of the ubatch being prepared (read by the graph input)
    int64_t                 ids_rows_seen = 0; // output rows of the decode counted so far
    bool                    ids_check_pending = false;
    // per output row of the last decode (swapped with the rows by output_reorder):
    std::vector<int32_t> ids_code;    // ggml_argmax_strict code (valid if ids_have)
    std::vector<int32_t> mtp_chain_fed; // llama_set_mtp_chain: read back from res->t_chain_fed
    // arc/draft-chain (llama_mtp_dchain_*)
    static constexpr int32_t DCHAIN_PASSES_MAX = 16;
    struct dchain_t {
        int      state  = 0;       // 0 = not tried, 1 = available, -1 = not available
        bool     active = false;   // between begin and end
        bool     fail   = false;   // a decode of the chain could not be armed
        int32_t  n_passes = 0;     // announced by begin
        int32_t  pass     = 0;     // passes decoded so far
        uint64_t n_warn   = 0;
        ggml_backend_t      backend = nullptr; // the tensor-split backend that holds the chain state
        const ggml_tensor * table_w = nullptr; // the token embedding table copied for the cards
        std::vector<llama_seq_id>         seqs;         // sequence of each row, fixed by pass 0
        std::vector<std::vector<int32_t>> row_of_batch; // per pass: output row of each batch index
    } dchain;
    std::vector<uint8_t> ids_have;    // 1 = a code was read back for this row
    std::vector<int32_t> ids_dev_row; // >= 0: logits_dev row holding the logits, host copy not made yet; -1: on host
    std::vector<uint8_t> ids_used;    // 1 = logits handed out since the decode (LLAMA_HOST_TIMING_N_ROWS_USED)

    // llama_set_logits_topk (LLAMA_DEV_TOPK): state of the last decode's rows when their candidates were listed on the cards
    int32_t                topk_k     = 0;     // 0 = off
    bool                   topk_live  = false; // the last decode listed candidates instead of reading the logits back
    bool                   topk_full  = false; // its logits were read back later (all rows)
    bool                   topk_built = false; // topk_ids / topk_vals / topk_bound built from the parts
    int64_t                topk_nrows = 0;
    int                    topk_nparts = 0;
    void *                 topk_parts[16] = {};
    ggml_tensor *          topk_t_logits = nullptr;
    ggml_backend_t         topk_backend  = nullptr;
    std::vector<int32_t>   topk_src;   // per output row after output_reorder: its row in the card results
    std::vector<int32_t>   topk_off;   // per card result row: first candidate in topk_ids / topk_vals, -1 = none
    std::vector<int32_t>   topk_cnt;
    std::vector<float>     topk_bound;
    std::vector<int32_t>   topk_ids;
    std::vector<float>     topk_vals;

    // LLAMA_HOST_TIMING=1: marker recorded on the output device just before the logits read-back of each ubatch
    ggml_backend_event_ptr ev_ht_out;
    ggml_backend_dev_t     ev_ht_out_dev = nullptr;
    bool                   ev_ht_out_recorded = false;

    ggml_backend_sched_ptr sched;

    sched_params sched_params_cur;
    // G8 lockstep (LLAMA_LOCKSTEP): the second scheduler + graph results for the partner ubatch
    ggml_backend_sched_ptr sched_alt;
    bool ls_defer_compute  = false; // process_ubatch stops before graph_compute
    bool ls_in_alt_reserve = false;
    int64_t n_ls_pairs     = 0;
    void ls_swap();
    ggml_status graph_compute_lockstep(bool batched);

    bool sched_need_reserve = true;
    bool mtp_hdev_log_pending = false; // LLAMA_MTP_HEAD_DEVICE: log the next reserve graph's weight placement

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;
    std::array<llm_graph_result_ptr, 2> gf_res_prev_alt;
    llm_graph_result * gf_res_prev_active_alt = nullptr;

    // arc/graph-reuse: keyed graph results on top of the scheduler graph cache (GGML_SCHED_GRAPH_CACHE=<N>). Used only
    // when the scheduler's cache is on (_size > 0), with one lane and without lockstep; otherwise gf_res_prev as before.
    // Each entry's graph is stored in the scheduler under `key` (unique per build; 0 = nothing stored).
    struct gc_entry {
        llm_graph_result_ptr res;
        uint64_t key      = 0;
        uint64_t last_use = 0;
    };
    std::vector<gc_entry> gc_pool;
    gc_entry gc_scratch; // ubatches that are never stored (tape graphs, more rows than LLAMA_GRAPH_CACHE_MAX_TOKENS)
    uint64_t gc_next_key = 0;
    uint64_t gc_tick     = 0;
    int32_t  gc_n_hit_active = 0; // matched the graph the scheduler already holds (as today's reuse)
    int32_t  gc_n_hit_cache  = 0; // matched another entry, restored by _use
    int32_t  gc_n_use_fail   = 0; // matched, but _use refused (entry dropped by the scheduler): rebuilt
    int32_t  gc_n_build      = 0; // built (miss; includes the unstored ones)
    int32_t  gc_n_nostore    = 0; // built in the scratch entry, not stored (tape graph or large ubatch)
    int  gc_size();               // pool size N (0 = off for this call)
    void gc_clear();              // drop every entry (scheduler side too) and reset the results

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    // gen-overlap r2: the per-lane part of the context (host outputs and h_nextn device rows), swapped with the members
    // above when the active lane changes; lanes[lane_cur] is empty while lane_cur is active
    struct lane_state {
        ggml_backend_buffer_ptr         buf_output;
        buffer_view<float>              logits     = {nullptr, 0};
        buffer_view<float>              embd       = {nullptr, 0};
        buffer_view<float>              embd_nextn = {nullptr, 0};
        std::vector<buffer_view<float>> embd_layer_inp;
        std::vector<int32_t>            embd_batch_idxs;
        buffer_view<float>              s_logits     = {nullptr, 0};
        buffer_view<llama_token>        s_sampled    = {nullptr, 0};
        buffer_view<float>              s_probs      = {nullptr, 0};
        buffer_view<llama_token>        s_candidates = {nullptr, 0};
        std::vector<uint32_t>           s_logits_count, s_probs_count, s_candidates_count;
        uint32_t                        n_outputs = 0;
        std::vector<int32_t>            output_ids;
        std::vector<swap_info>          output_swaps;
        ggml_context_ptr                ctx_h_nextn_dev;
        ggml_backend_buffer_ptr         buf_h_nextn_dev;
        ggml_tensor *                   h_nextn_dev = nullptr;
        ggml_backend_event_ptr          ev_h_nextn_written;
        ggml_backend_event_ptr          ev_h_nextn_read;
        bool                            ev_h_nextn_written_recorded = false;
        bool                            ev_h_nextn_read_recorded    = false;
        int64_t                         n_queued_tokens    = 0;
        int64_t                         t_compute_start_us = 0;
        // stagger-chain (gen-overlap-r3 on the release): the release's device argmax read-back and the host-timing
        // read-back marker are per-decode state too; lanes > 0 get their own logits rows (llama_set_lanes)
        int64_t                         ids_cap = 0;
        ggml_context_ptr                ctx_logits_dev;
        ggml_backend_buffer_ptr         buf_logits_dev;
        ggml_tensor *                   logits_dev = nullptr;
        int64_t                         ids_row0          = 0;
        int64_t                         ids_rows_seen     = 0;
        bool                            ids_check_pending = false;
        std::vector<int32_t>            ids_code;
        std::vector<uint8_t>            ids_have;
        std::vector<int32_t>            ids_dev_row;
        std::vector<uint8_t>            ids_used;
        ggml_backend_event_ptr          ev_ht_out;
        ggml_backend_dev_t              ev_ht_out_dev      = nullptr;
        bool                            ev_ht_out_recorded = false;
        bool                            logits_host        = false; // llama_set_logits_host
    };
    std::vector<lane_state> lanes;  // empty = lanes not in use
    int32_t                 lane_cur = 0;
    int32_t                 lane_rows = 0; // batch rows of the h_nextn buffer of lanes > 0 (0 = n_batch)
    void lane_swap(lane_state & l);
    bool lane_ids_alloc(int32_t n_rows);
    void lane_set_tag(int32_t tag);

    // gen-overlap r2: device work of this context on the calling thread (llama_set_backend_direct)
    bool backend_direct = false;
    std::vector<void (*)(bool)> direct_fns;
    const llama_context * h_nextn_reader = nullptr; // a direct context that reads this context's h_nextn rows
    struct direct_scope {
        const llama_context * c;
        explicit direct_scope(const llama_context * c) : c(c) { if (c->backend_direct) { for (auto f : c->direct_fns) f(true);  } }
        ~direct_scope()                                       { if (c->backend_direct) { for (auto f : c->direct_fns) f(false); } }
    };

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused

public:
    // opt-in host-side phase timing (LLAMA_HOST_TIMING=1), indexed by llama_host_timing_field
    mutable int64_t ht_us[LLAMA_HOST_TIMING_COUNT] = {};
    mutable bool    ht_in_decode = false;

    // opt-in speculative tape (llama_spec_tape_*): the recurrent memory, set on the first arm; nullptr = never used
    llama_memory_recurrent * spec_tape_mr = nullptr;
    std::set<const void *> spec_tape_res; // graph results built with tape copies: never reused

    // rebuild counters (llama_spec_tape_stats, B70-C43): rebuilds done, graph parts run, segments, rebuilds in more
    // than one part, most segments of one rebuild
    uint64_t spec_tape_n_rebuilds = 0;
    uint64_t spec_tape_n_parts    = 0;
    uint64_t spec_tape_n_segs     = 0;
    uint64_t spec_tape_n_split    = 0;
    uint64_t spec_tape_max_segs   = 0;

    llama_memory_recurrent * spec_tape_mem();
    int32_t spec_tape_rebuild(llama_seq_id seq_id, uint32_t n_keep, bool keep_armed);
    int32_t spec_tape_save(llama_seq_id seq_id);
    int32_t spec_tape_restore(llama_seq_id seq_id);
    int32_t spec_tape_run(const std::function<ggml_cgraph * (ggml_context *)> & build);
};
