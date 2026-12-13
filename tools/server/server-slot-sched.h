#pragma once

#include "server-common.h"
#include "server-task.h"

#include "file-lock.h"

#include <cstdint>
#include <filesystem>
#include <list>
#include <memory>
#include <string>
#include <vector>

// which prompt goes to which slot: slot prompt state, prompt cache and slot selection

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

    size_t size() const {
        size_t res = data.size();

        for (const auto & ckpt : prompt.checkpoints) {
            res += ckpt->size();
        }

        return res;
    }
};

// prompt cache on disk, one file per prompt in a flat directory: {compat}-{prompt hash}.cache
// file: header | tokens | state | draft state | checkpoints
// the directory can be shared by many servers, every operation holds a lock on it

struct server_prompt_cache_disk_entry {
    std::string name;

    uint64_t size = 0; // in bytes
    std::filesystem::file_time_type t_used;

    // empty for the files of another compat id, such files only count in the size limit
    server_tokens tokens;
};

// result of server_prompt_cache_disk::check_save()
enum server_cache_disk_check {
    SERVER_CACHE_DISK_SKIP,   // the prompt is not saved
    SERVER_CACHE_DISK_EXISTS, // the file is there already, it was touched
    SERVER_CACHE_DISK_WRITE,  // the state is to be written
};

struct server_prompt_cache_disk {
    // compat: 16 hex chars, changes when the saved states can no longer be used (other model, mmproj, etc.)
    // limit_size: in bytes, 0 = no limit
    server_prompt_cache_disk(const std::string & dir, const std::string & compat, uint64_t limit_size, bool has_mtmd);

    // the files as of the last operation, another server can change them at any time
    const std::list<server_prompt_cache_disk_entry> & get_entries() const { return entries; }

    uint64_t size() const;

    server_prompt_cache_disk_stats get_stats() const;

    // decides if a prompt is saved, a skip is counted and logged here, once per save
    // - size_main, size_drft: sizes of the state buffers, their content is not read
    // - lora_ok: false if the prompt was processed with another lora config than the one of the disk cache
    // - the directory is read again, the file of the same prompt is only touched
    server_cache_disk_check check_save(const server_prompt & prompt, size_t size_main, size_t size_drft, bool lora_ok = true);

    // false if a buffer of size_needed bytes does not fit in the available memory, the skip is counted and logged
    bool check_memory(size_t size_needed);

    // writes the state after check_save() returned SERVER_CACHE_DISK_WRITE for it
    bool write(const server_prompt_cache_state & state);

    // removes the saved prompts that are a prefix of this one, then the oldest files if over the limit
    // the checks of check_save() are made first
    bool save(const server_prompt_cache_state & state, bool lora_ok = true);

    // loads the saved prompt that shares the longest prefix with the tokens
    // - n_prefix_min: the saved prompt must share more tokens than this
    // - n_tokens_max: longer saved prompts are skipped
    bool load(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max, server_prompt_cache_state & state);

private:
    using entry_list = std::list<server_prompt_cache_disk_entry>;

    // reads the directory again, the lock must be held
    void refresh();

    // the prompts are compared by their tokens in RAM, no file is read
    entry_list::iterator find(const server_tokens & tokens, size_t n_prefix_min, size_t n_tokens_max);

    // a broken file is removed
    bool read(entry_list::iterator it, server_prompt_cache_state & state);

    entry_list::iterator remove(entry_list::iterator it);

    // marks the entry as the most recently used one
    void touch(entry_list::iterator it);

    // the checks of check_save() that need no lock, tokens_data receives the tokens in the form of the file
    bool check_save_pre(const server_prompt & prompt, size_t size_main, size_t size_drft, bool lora_ok, std::vector<char> & tokens_data);

    // the lock must be held, the directory must have been read again since
    bool write_locked(const server_prompt_cache_state & state, const std::vector<char> & tokens_data);

    std::filesystem::path dir;
    std::string compat;
    uint64_t limit_size;
    bool has_mtmd;

    // oldest first
    entry_list entries;

    common_file_lock lock;

    server_prompt_cache_disk_stats stats;
};

// id of everything that makes a saved state unusable when it changes
std::string server_prompt_cache_disk_compat(const common_params & params);

// true if a prompt state of size_needed bytes can be allocated in size_available bytes
// - when the available size is not known (UINT64_MAX), only the addressable limit is checked
bool server_prompt_cache_disk_fits_memory(uint64_t size_needed, uint64_t size_available);

struct server_prompt_cache {
    server_prompt_cache(int32_t limit_size_mib, size_t limit_tokens) {
        this->limit_size   = 1024ull*1024ull*(limit_size_mib < 0 ? 0 : limit_size_mib);
        this->limit_tokens = limit_tokens;
    }

    std::list<server_prompt_cache_state> states;

    // optional, the states that are dropped from the RAM cache, or do not fit in it, are saved there
    std::unique_ptr<server_prompt_cache_disk> disk;

    // the lora config at startup, the disk only holds the states made with it
    std::vector<common_adapter_lora_info> lora_disk;

    // in bytes, 0 = no limit
    size_t limit_size = 0;

    // in tokens, 0 = no limit
    size_t limit_tokens = 0;

    size_t size() const;

    size_t n_tokens() const;

    // in bytes, the target and draft states of a prompt with its checkpoints, this is what over_limit() compares with the limit
    size_t state_size(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) const;

    // true if a state of this prompt does not fit in the RAM cache
    bool over_limit(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) const;

    server_prompt_cache_state * alloc(const server_prompt & prompt, size_t state_size_main, size_t state_size_drft);

    // the cached state that is a better starting point than `prompt` for `tokens_new`, states.end() if none
    // lcp: the common prefix of that state with `tokens_new`
    // lora_new: the lora config of the new prompt, the states made with another config are skipped
    std::list<server_prompt_cache_state>::const_iterator find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const;

    bool has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const;

    // restore the result of find_better into the slot `id_slot`
    // n_ctx_slot: longer prompts are not loaded from the disk
    bool load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot, int32_t n_ctx_slot);

    void update();

    // saves all the states to disk, they stay in the RAM
    void flush_to_disk();

    // writes the state to the disk cache, it is not added to the RAM cache; false if it was skipped or could not be written
    bool save_to_disk(const server_prompt_cache_state & state);

private:
    void pop_oldest();

    // moves the best match from the disk to the RAM if it beats the slot and the states in RAM
    void load_from_disk(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int32_t n_ctx_slot);
};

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
    // prompt_cache: nullptr if disabled
    server_slot_plan select(const std::vector<server_slot_info> & slots, const server_task & task, const std::vector<common_adapter_lora_info> & lora, const server_prompt_cache * prompt_cache) const;
};
