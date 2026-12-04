#pragma once

#include "server-common.h"
#include "server-task.h"

#include <list>
#include <memory>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

// glibc-only heap diagnostics, off by default (no-ops elsewhere):
//   LLAMA_SRV_MALLOC_STATS=N  log mallinfo2() every N-th slot release
//   LLAMA_SRV_MALLOC_TRIM=N   malloc_trim(0) after the prompt cache evicted an entry, at most once per N slot releases
//   (on the same releases it also logs a "checkpoint stats:" line, built by server_checkpoint_diag())
// returns true when the stats line is due, so that the caller can log the checkpoint stats too
bool server_malloc_diag_on_release();
void server_malloc_diag_after_evict();
// arc/swap-restore: LLAMA_SRV_CACHE_LOG=1 (host-cache park / restore lines at info level)
bool srv_cache_log_on();

// what a cached prompt can give to a new prompt
struct server_prompt_reuse {
    int32_t   n_past   = 0; // tokens to keep
    llama_pos pos_next = 0;

    // restore this checkpoint first, nullptr when the live state is used as it is
    std::shared_ptr<const common_prompt_checkpoint> ckpt;
};

struct server_prompt {
    server_tokens tokens;

    // a checkpoint does not change after it is created, so the prompt cache shares it with the slot instead of a copy
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints;

    // the lora config that the tokens were processed with, it follows the state to the prompt cache and back
    // TODO: slot files do not store it
    std::vector<common_adapter_lora_info> lora;

    void clear() {
        tokens.clear();
        checkpoints.clear();
    }

    int n_tokens() const {
        return tokens.size();
    }

    server_prompt clone() const {
        return server_prompt {
            tokens.clone(),
            checkpoints,
            lora,
        };
    }

    // n_prefix: tokens shared with the new prompt, must be > 0
    // has_new_tokens: the new prompt is longer than n_prefix
    // n_swa: 0 if a state must end right before the next token (no SWA, or recurrent)
    // pos_min: min position of the live state
    // n_past == 0 without a checkpoint means that nothing can be reused
    server_prompt_reuse get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const;
};

struct server_prompt_data {
    common_state_data main;
    common_state_data drft;

    size_t size() const {
        return main.size() + drft.size();
    }
};

struct server_prompt_cache_state {
    server_prompt prompt;
    server_prompt_data data;

    // LLAMA_SRV_CACHE_SPILL_DIR: an entry on disk holds no data or checkpoints in RAM, they are in this file
    std::string spill_path;
    size_t      spill_size = 0;

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // LLAMA_SRV_CACHE_SPILL_DIR (opt-in): entries evicted from RAM, oldest first, their state in a file each
    std::list<server_prompt_cache_state> spilled;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot);

    void update();

    // drops the oldest RAM entry, or moves it to the spill directory when LLAMA_SRV_CACHE_SPILL_DIR is set
    void evict_oldest();

    // bytes held in spill files
    size_t spilled_size() const;
};

// one slot as the checkpoint diagnostics see it
struct server_checkpoint_diag_slot {
    int id = -1;
    const server_prompt * prompt = nullptr;
    const common_prompt_checkpoint * spec_ckpt = nullptr; // the slot's own speculative checkpoint (held by value)
};

// logs the "checkpoint stats:" line (LLAMA_SRV_MALLOC_STATS only); call on the thread that owns the cache and the slots
void server_checkpoint_diag(const server_prompt_cache * cache, const std::vector<server_checkpoint_diag_slot> & slots);

// what the scheduler needs to know about a slot
struct server_slot_info {
    int id = -1;
    const server_task * task = nullptr; // only for logging

    bool is_processing = false;
    int64_t t_last_used = -1;

    const server_prompt * prompt = nullptr;
};

struct server_slot_plan {
    // -1 if no slot is available; a busy slot if the task asks for it by id, the caller defers the task
    int id_slot = -1;

    // save the slot state to the prompt cache, then load the best match for the task
    bool update_cache = false;
};

// decides only, the caller applies the plan
struct server_slot_sched {
    float slot_prompt_similarity = 0.0f;

    // idle slots that lose the least by being reused: empty slots first, then the least recently used ones
    std::vector<int> get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const;

    // lora: the lora config of the task
    // cache: the host prompt cache, consulted when the selected slot keeps >= half of its content (may be null)
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task,
                            const std::vector<common_adapter_lora_info> & lora,
                            const server_prompt_cache * cache = nullptr) const;

    // srv-sched (LLAMA_SRV_SLOT_BESTMATCH_QUEUE): the best prompt similarity this task has with a free slot,
    // by the same rule as select() (LCP / prompt length, above slot_prompt_similarity); 0 if none qualifies.
    // lcp_out: the LCP length of that match (0 if none)
    float best_free_match(const std::vector<server_slot_info> & slots, const server_task & task, size_t & lcp_out) const;
};
