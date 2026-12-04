#include "server-slot-sched.h"

#include "common.h"
#include "llama.h"
#include "log.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <unordered_set>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

#if defined(__linux__)
#include <fcntl.h>
#include <unistd.h>
#endif

//
// glibc heap diagnostics (off by default)
//

#if defined(__GLIBC__) && defined(__GLIBC_PREREQ)
#if __GLIBC_PREREQ(2, 33)
#define SRV_HAVE_MALLINFO2 1
#endif
#endif

#if defined(SRV_HAVE_MALLINFO2)
static int srv_env_int(const char * name) {
    const char * s = std::getenv(name);
    return s ? std::atoi(s) : 0;
}

static std::atomic<long> g_n_releases{0};
static std::atomic<long> g_last_trim_release{-1};
#endif

bool server_malloc_diag_on_release() {
#if defined(SRV_HAVE_MALLINFO2)
    static const int n_stats = srv_env_int("LLAMA_SRV_MALLOC_STATS");
    static const int n_trim  = srv_env_int("LLAMA_SRV_MALLOC_TRIM");
    if (n_stats <= 0 && n_trim <= 0) {
        return false;
    }

    const long n = ++g_n_releases;

    if (n_stats > 0 && n % n_stats == 0) {
        const struct mallinfo2 mi = mallinfo2();
        constexpr size_t MiB = 1024 * 1024;
        SRV_INF("malloc stats: heap %zu MiB, in use %zu MiB, free %zu MiB, mmapped %zu MiB in %zu blocks, top releasable %zu MiB (slot releases: %ld)\n",
                (size_t) mi.arena / MiB, (size_t) mi.uordblks / MiB, (size_t) mi.fordblks / MiB,
                (size_t) mi.hblkhd / MiB, (size_t) mi.hblks, (size_t) mi.keepcost / MiB, n);
        return true;
    }
#endif
    return false;
}

void server_checkpoint_diag(const server_prompt_cache * cache, const std::vector<server_checkpoint_diag_slot> & slots) {
    constexpr double MiB = 1024.0 * 1024.0;

    std::unordered_set<const common_prompt_checkpoint *> in_cache;
    std::unordered_set<const common_prompt_checkpoint *> reach;

    size_t n_states      = 0;
    size_t size_reported = 0;
    size_t size_unique   = 0;
    size_t size_data     = 0;

    if (cache) {
        for (const auto & state : cache->states) {
            n_states++;
            size_reported += state.size();
            size_data     += state.data.size();
            for (const auto & ckpt : state.prompt.checkpoints) {
                if (in_cache.insert(ckpt.get()).second) {
                    size_unique += ckpt->size();
                }
            }
        }
    }
    reach = in_cache;

    std::string per_slot;
    size_t n_spec = 0;
    for (const auto & s : slots) {
        size_t n = 0, n_shared = 0, bytes = 0;
        if (s.prompt) {
            for (const auto & ckpt : s.prompt->checkpoints) {
                n++;
                bytes += ckpt->size();
                if (in_cache.count(ckpt.get())) {
                    n_shared++;
                }
                reach.insert(ckpt.get());
            }
        }
        if (s.spec_ckpt) {
            n_spec++;
            reach.insert(s.spec_ckpt);
        }
        char buf[160];
        std::snprintf(buf, sizeof(buf), "%s%d: %zu ckpts %.1f MiB (%zu also in cache)", per_slot.empty() ? "" : ", ", s.id, n, bytes / MiB, n_shared);
        per_slot += buf;
    }

    size_t size_reach = 0;
    for (const auto * c : reach) {
        size_reach += c->size();
    }

    const long live = common_prompt_checkpoint_live::count.load();

    SRV_INF("checkpoint stats: live %ld; cache: %zu states, reported %.1f MiB, unique %.1f MiB in %zu unique checkpoints (+ %.1f MiB state data); slots: [%s]; reachable unique total %zu checkpoints / %.1f MiB (incl. %zu slot spec checkpoints); unreachable = %ld\n",
            live, n_states, size_reported / MiB, size_unique / MiB, in_cache.size(), size_data / MiB,
            per_slot.c_str(), reach.size(), size_reach / MiB, n_spec, live - (long) reach.size());
}

void server_malloc_diag_after_evict() {
#if defined(SRV_HAVE_MALLINFO2)
    static const int n_trim = srv_env_int("LLAMA_SRV_MALLOC_TRIM");
    if (n_trim <= 0) {
        return;
    }

    const long n    = g_n_releases.load();
    const long last = g_last_trim_release.load();
    if (last >= 0 && n - last < n_trim) {
        return;
    }
    g_last_trim_release = n;

    const size_t free_before = mallinfo2().fordblks;
    const auto t0 = std::chrono::steady_clock::now();
    const int  rc = malloc_trim(0);
    const auto t1 = std::chrono::steady_clock::now();
    const size_t free_after = mallinfo2().fordblks;

    SRV_INF("malloc_trim(0) after cache eviction: rc = %d, %.2f ms, heap free %zu MiB -> %zu MiB (slot releases: %ld)\n",
            rc, std::chrono::duration<double, std::milli>(t1 - t0).count(),
            free_before / (1024 * 1024), free_after / (1024 * 1024), n);
#endif
}

//
// server_prompt
//

server_prompt_reuse server_prompt::get_reuse(int32_t n_prefix, bool has_new_tokens, int32_t n_swa, llama_pos pos_min) const {
    server_prompt_reuse res;
    res.n_past   = n_prefix;
    res.pos_next = tokens.pos_next(n_prefix);

    // the first evaluated token attends to the positions > pos_eval - n_swa, so a SWA state
    // starting at pos_eval - n_swa + 1 is enough, while a state without SWA must end before pos_eval
    const llama_pos pos_eval = res.pos_next - (has_new_tokens ? 0 : 1);

    // a state or a checkpoint is useful when its pos_min is below this threshold
    const auto pos_min_thold = std::max(0, n_swa > 0 ? pos_eval - n_swa + 2 : pos_eval);

    if (pos_min < pos_min_thold) {
        return res;
    }

    // search for a context checkpoint
    const auto it = std::find_if(
        checkpoints.rbegin(),
        checkpoints.rend(),
        [&](const auto & ckpt) {
            const auto & cur = *ckpt;
            // guarantee that a checkpoint will result in at least one token being processed [TAG_PROMPT_LOGITS]
            SRV_TRC("checking checkpoint with [%d, %d] against %d...\n", cur.pos_min, cur.pos_max, pos_min_thold);
            // workaround for [TAG_CHECKPOINTS_FIX_POS_MIN]
            if (cur.pos_max > res.pos_next) {
                return false;
            }
            return cur.pos_min < pos_min_thold || cur.pos_min == 0;
        }
    );

    if (it == checkpoints.rend()) {
        res.n_past   = 0;
        res.pos_next = 0;
        return res;
    }

    const auto & cur = **it;

    res.pos_next = std::min(res.pos_next, std::max(cur.pos_min + 1, cur.pos_max));
    res.n_past   = std::min(tokens.size_up_to_pos(res.pos_next), (size_t) cur.n_tokens);
    res.ckpt     = *it;

    return res;
}

//
// server_prompt_cache
//

// LLAMA_SRV_CACHE_CKPT_KEEP=<n> (opt-in, unset/0 = all, as before): a prompt stored in the RAM cache keeps only its
// <n> newest checkpoints (by position). A checkpoint is one full recurrent state (Flash Next: 112.6 MiB) and a slot
// holds up to --ctx-checkpoints (32) of them, so they can outweigh the KV of a parked conversation. A parked
// conversation that comes back with the same prefix restores its end state and needs none; one that diverges before
// the oldest kept checkpoint is reprocessed from the nearest older point, as when the 32-checkpoint cap evicted it.
// arc/swap-restore (23 Nov 2026): LLAMA_SRV_SAVE_KEEP=<fraction> (unset = 0.5 = release). A slot that a new task
// would cut back to less than this fraction of its tokens is parked in the host prompt cache first. Claude Code
// subagents share a ~11.4K-token start, so a young subagent (under ~23K tokens) displaced by another one kept >= 0.5
// of itself, was cut without a save and read again from the shared start when it came back (15 Nov production log,
// e.g. task 59317). 0.8 still leaves a rewritten tail of the same conversation (keep 0.9+) unsaved.
static float srv_save_keep() {
    static const float v = [] {
        const char * e = getenv("LLAMA_SRV_SAVE_KEEP");
        const float f = e ? (float) atof(e) : 0.5f;
        return f > 0.0f && f <= 1.0f ? f : 0.5f;
    }();
    return v;
}

// arc/swap-restore: LLAMA_SRV_CACHE_LOG=1 logs each host-cache park and restore at info level (they are trace-only
// otherwise, so a production log at -lv 3 cannot tell a restore from a re-read). Logging only.
bool srv_cache_log_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_CACHE_LOG"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

static size_t srv_cache_ckpt_keep() {
    static const size_t v = [] { const char * e = getenv("LLAMA_SRV_CACHE_CKPT_KEEP"); return e && atoi(e) > 0 ? (size_t) atoi(e) : (size_t) 0; }();
    return v;
}

// LLAMA_SRV_CACHE_SPILL_DIR=<dir> (opt-in, unset = an evicted entry is dropped, as before): an entry that the RAM
// limit (--cache-ram) evicts is written to <dir> with its checkpoints and is read back when a later prompt matches it
// best. LLAMA_SRV_CACHE_SPILL_MIB=<n> (default 65536) caps the files; the oldest file goes first. The bytes on disk are
// the bytes that were in RAM, so a reload restores the same state. The files are named llama-pc-*.bin and are not
// removed at exit: point <dir> at a directory that the start script empties.
static const std::string & srv_cache_spill_dir() {
    static const std::string v = [] { const char * e = getenv("LLAMA_SRV_CACHE_SPILL_DIR"); return std::string(e ? e : ""); }();
    return v;
}

static size_t srv_cache_spill_limit() {
    static const size_t v = [] {
        const char * e = getenv("LLAMA_SRV_CACHE_SPILL_MIB");
        const long long mib = e ? atoll(e) : 65536LL;
        return (size_t) (mib > 0 ? mib : 65536LL) * 1024ull * 1024ull;
    }();
    return v;
}

// keep the <keep> checkpoints with the highest pos_max, in their list order
static void srv_cache_trim_checkpoints(std::list<std::shared_ptr<const common_prompt_checkpoint>> & ckpts, size_t keep) {
    if (keep == 0 || ckpts.size() <= keep) {
        return;
    }

    std::vector<const common_prompt_checkpoint *> by_pos;
    by_pos.reserve(ckpts.size());
    for (const auto & c : ckpts) {
        by_pos.push_back(c.get());
    }
    std::stable_sort(by_pos.begin(), by_pos.end(), [](const common_prompt_checkpoint * a, const common_prompt_checkpoint * b) {
        return a->pos_max > b->pos_max;
    });
    by_pos.resize(keep);

    const std::unordered_set<const common_prompt_checkpoint *> kept(by_pos.begin(), by_pos.end());
    for (auto it = ckpts.begin(); it != ckpts.end();) {
        if (kept.count(it->get()) == 0) {
            it = ckpts.erase(it);
        } else {
            ++it;
        }
    }
}

// after a spill file was written or read, drop its pages from the page cache: the n-gram embedding tables of the
// model live there (file-mapped) and must not be pushed out by a multi-GB state file
static void srv_cache_spill_drop_pages(FILE * f) {
#if defined(__linux__)
    if (f != nullptr) {
        const int fd = fileno(f);
        if (fd >= 0) {
            fdatasync(fd);
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        }
    }
#else
    (void) f;
#endif
}

static bool srv_spill_put(FILE * f, const void * p, size_t n) {
    return n == 0 || fwrite(p, 1, n, f) == n;
}

static bool srv_spill_get(FILE * f, void * p, size_t n) {
    return n == 0 || fread(p, 1, n, f) == n;
}

static constexpr uint32_t SRV_SPILL_MAGIC = 0x4350534cu; // "LSPC"

template <typename V>
static bool srv_spill_put_blob(FILE * f, const V & d) {
    const uint64_t n = d.size();
    return srv_spill_put(f, &n, sizeof(n)) && srv_spill_put(f, d.data(), d.size());
}

template <typename V>
static bool srv_spill_get_blob(FILE * f, V & d) {
    uint64_t n = 0;
    if (!srv_spill_get(f, &n, sizeof(n))) {
        return false;
    }
    d.resize((size_t) n);
    return srv_spill_get(f, d.data(), (size_t) n);
}

// writes the data and the checkpoints of <st> to <path>, returns the file size or 0
static size_t srv_spill_write(const std::string & path, const server_prompt_cache_state & st) {
    FILE * f = fopen(path.c_str(), "wb");
    if (f == nullptr) {
        return 0;
    }

    bool ok = true;
    const uint32_t magic  = SRV_SPILL_MAGIC;
    const uint32_t n_ckpt = (uint32_t) st.prompt.checkpoints.size();
    ok = ok && srv_spill_put(f, &magic, sizeof(magic));
    ok = ok && srv_spill_put_blob(f, st.data.main);
    ok = ok && srv_spill_put_blob(f, st.data.drft);
    ok = ok && srv_spill_put(f, &n_ckpt, sizeof(n_ckpt));
    for (const auto & c : st.prompt.checkpoints) {
        if (!ok) {
            break;
        }
        const int64_t n_tokens = c->n_tokens;
        const int32_t id_task  = c->id_task;
        const int32_t pos_min  = c->pos_min;
        const int32_t pos_max  = c->pos_max;
        ok = ok && srv_spill_put(f, &n_tokens, sizeof(n_tokens));
        ok = ok && srv_spill_put(f, &id_task,  sizeof(id_task));
        ok = ok && srv_spill_put(f, &pos_min,  sizeof(pos_min));
        ok = ok && srv_spill_put(f, &pos_max,  sizeof(pos_max));
        ok = ok && srv_spill_put_blob(f, c->data_tgt);
        ok = ok && srv_spill_put_blob(f, c->data_dft);
        ok = ok && srv_spill_put_blob(f, c->data_spec);
    }

    ok = ok && fflush(f) == 0;
    const long size = ok ? ftell(f) : 0;
    if (ok) {
        srv_cache_spill_drop_pages(f);
    }
    ok = (fclose(f) == 0) && ok;

    if (!ok || size <= 0) {
        std::remove(path.c_str());
        return 0;
    }

    return (size_t) size;
}

// reads a file written by srv_spill_write back into <st>
static bool srv_spill_read(const std::string & path, server_prompt_cache_state & st) {
    FILE * f = fopen(path.c_str(), "rb");
    if (f == nullptr) {
        return false;
    }

    bool ok = true;
    uint32_t magic  = 0;
    uint32_t n_ckpt = 0;
    ok = ok && srv_spill_get(f, &magic, sizeof(magic)) && magic == SRV_SPILL_MAGIC;
    ok = ok && srv_spill_get_blob(f, st.data.main);
    ok = ok && srv_spill_get_blob(f, st.data.drft);
    ok = ok && srv_spill_get(f, &n_ckpt, sizeof(n_ckpt));

    std::list<std::shared_ptr<const common_prompt_checkpoint>> ckpts;
    for (uint32_t i = 0; ok && i < n_ckpt; ++i) {
        auto c = std::make_shared<common_prompt_checkpoint>();
        int64_t n_tokens = 0;
        int32_t id_task  = -1;
        int32_t pos_min  = 0;
        int32_t pos_max  = 0;
        ok = ok && srv_spill_get(f, &n_tokens, sizeof(n_tokens));
        ok = ok && srv_spill_get(f, &id_task,  sizeof(id_task));
        ok = ok && srv_spill_get(f, &pos_min,  sizeof(pos_min));
        ok = ok && srv_spill_get(f, &pos_max,  sizeof(pos_max));
        ok = ok && srv_spill_get_blob(f, c->data_tgt);
        ok = ok && srv_spill_get_blob(f, c->data_dft);
        ok = ok && srv_spill_get_blob(f, c->data_spec);
        c->n_tokens = n_tokens;
        c->id_task  = id_task;
        c->pos_min  = pos_min;
        c->pos_max  = pos_max;
        ckpts.push_back(std::move(c));
    }

    srv_cache_spill_drop_pages(f);
    fclose(f);

    if (!ok) {
        common_state_data().swap(st.data.main);
        common_state_data().swap(st.data.drft);
        return false;
    }

    st.prompt.checkpoints = std::move(ckpts);

    return true;
}

size_t server_prompt_cache::spilled_size() const {
    size_t res = 0;

    for (const auto & state : spilled) {
        res += state.spill_size;
    }

    return res;
}

void server_prompt_cache::evict_oldest() {
    if (states.empty()) {
        return;
    }

    const std::string & dir = srv_cache_spill_dir();
    if (!dir.empty()) {
        static std::atomic<uint64_t> n_files{0};

        auto & st = states.front();

        const std::string path = dir + "/llama-pc-" + std::to_string((long long) ggml_time_us()) + "-" +
                                 std::to_string((unsigned long long) n_files.fetch_add(1)) + ".bin";

        const int64_t t_start = ggml_time_us();
        const size_t  n_bytes = srv_spill_write(path, st);
        if (n_bytes > 0) {
            SRV_WRN(" - prompt cache: spilled the oldest entry (%d tokens, %.3f MiB) to %s in %.2f ms\n",
                    st.prompt.n_tokens(), n_bytes / (1024.0 * 1024.0), path.c_str(), (ggml_time_us() - t_start) / 1000.0);

            spilled.splice(spilled.end(), states, states.begin());

            auto & sp = spilled.back();
            sp.spill_path = path;
            sp.spill_size = n_bytes;
            common_state_data().swap(sp.data.main);
            common_state_data().swap(sp.data.drft);
            sp.prompt.checkpoints.clear();

            while (!spilled.empty() && spilled_size() > srv_cache_spill_limit()) {
                SRV_WRN(" - prompt cache: spill limit reached, removing %s (%.3f MiB)\n",
                        spilled.front().spill_path.c_str(), spilled.front().spill_size / (1024.0 * 1024.0));
                std::remove(spilled.front().spill_path.c_str());
                spilled.pop_front();
            }

            return;
        }

        SRV_WRN(" - prompt cache: could not write %s, dropping the entry\n", path.c_str());
    }

    states.pop_front();
}

size_t server_prompt_cache::size() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.size();
    }

    return res;
}

size_t server_prompt_cache::n_tokens() const {
    size_t res = 0;

    for (const auto & state : states) {
        res += state.prompt.n_tokens();
    }

    return res;
}

server_prompt_cache_state * server_prompt_cache::alloc(const server_prompt & prompt, size_t state_size_tgt, size_t state_size_dft) {
    // first check if the current state is contained fully in the cache
    for (auto it = states.begin(); it != states.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the cache, skipping\n");
            return nullptr;
        }
    }
    for (auto it = spilled.begin(); it != spilled.end(); ++it) {
        const int cur_lcp_len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (cur_lcp_len == (int) prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC("%s", " - prompt is already in the spilled cache, skipping\n");
            return nullptr;
        }
    }

    // LLAMA_SRV_CACHE_CKPT_KEEP: the checkpoints that the new entry keeps
    std::list<std::shared_ptr<const common_prompt_checkpoint>> checkpoints_new = prompt.checkpoints;
    srv_cache_trim_checkpoints(checkpoints_new, srv_cache_ckpt_keep());

    // calculate checkpoints size to see if it will fit with the prompt
    size_t checkpoints_size = 0;
    for (const auto & ckpt : checkpoints_new) {
        checkpoints_size += ckpt->size();
    }

    const size_t state_size_new = state_size_tgt + state_size_dft + checkpoints_size;

    // skip over-limit entries to avoid disturbing the cache
    if (limit_size > 0 && state_size_new > limit_size) {
        SRV_WRN(" - prompt state size %.3f MiB exceeds cache size limit %.3f MiB, skipping\n",
                state_size_new / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0));
        return nullptr;
    }

    // remove any cached prompts that are fully contained in the current prompt
    for (auto it = states.begin(); it != states.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete cached prompt with length %d\n", len);

            it = states.erase(it);
        } else {
            ++it;
        }
    }
    for (auto it = spilled.begin(); it != spilled.end();) {
        const int len = it->prompt.tokens.get_common_prefix(prompt.tokens);

        if (len == (int) it->prompt.tokens.size() && are_lora_equal(it->prompt.lora, prompt.lora)) {
            SRV_TRC(" - removing obsolete spilled prompt with length %d\n", len);

            std::remove(it->spill_path.c_str());
            it = spilled.erase(it);
        } else {
            ++it;
        }
    }

    if (limit_size > 0) {
        // make room before allocating the new vectors to avoid breaching the limit
        while (!states.empty() && size() + state_size_new > limit_size) {
            SRV_WRN(" - making room for prompt cache entry, removing oldest entry (size = %.3f MiB)\n",
                    states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    common_state_data state_data_tgt;
    common_state_data state_data_dft;

    // check if we can allocate enough memory for the new state
    try {
        state_data_tgt.resize(state_size_tgt);
        state_data_dft.resize(state_size_dft);
    } catch (const std::bad_alloc & e) {
        SRV_ERR("failed to allocate memory for prompt cache state: %s\n", e.what());

        limit_size = std::max<size_t>(1, 0.4*size());

        SRV_WRN(" - cache size limit reduced to %.3f MiB\n", limit_size / (1024.0 * 1024.0));

        update();

        return nullptr;
    }

    states.push_back({
        /*.prompt =*/ {
            /*.tokens      =*/ prompt.tokens.clone(),
            /*.checkpoints =*/ std::move(checkpoints_new),
            /*.lora        =*/ prompt.lora,
        },
        /*.data   =*/ {
            /*.main =*/ std::move(state_data_tgt),
            /*.drft =*/ std::move(state_data_dft),
        },
    });

    return &states.back();
}

std::list<server_prompt_cache_state>::const_iterator server_prompt_cache::find_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, int & lcp) const {
    // a prompt made with another lora config is cleared before the new one starts, so it counts as empty
    const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);

    lcp = is_empty ? 0 : prompt.tokens.get_common_prefix(tokens_new);

    float f_keep_best = is_empty ? -1.0f : float(lcp) / prompt.tokens.size(); // empty slot: any cache entry wins
    float f_sim_best  = float(lcp) / tokens_new.size();

    SRV_TRC(" - looking for better prompt, base f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);

    auto it_best = states.cend();

    // find the most similar cached prompt, that would also preserve the most context
    for (auto it = states.cbegin(); it != states.cend(); ++it) {
        if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
            SRV_TRC("   - prompt with length %7zu, skipping, other lora config\n", it->prompt.tokens.size());
            continue;
        }

        const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

        const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
        const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

        SRV_TRC("   - prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

        // don't trash large prompts
        if (f_keep_cur < 0.25f) {
            continue;
        }

        if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
            f_keep_best = f_keep_cur;
            f_sim_best  = f_sim_cur;
            lcp         = lcp_cur;

            it_best = it;
        }
    }

    if (it_best != states.cend()) {
        SRV_TRC(" - found better prompt with f_keep = %.3f, f_sim = %.3f\n", f_keep_best, f_sim_best);
    }

    return it_best;
}

bool server_prompt_cache::has_better(const server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new) const {
    int lcp = 0;

    return find_better(prompt, tokens_new, lora_new, lcp) != states.cend();
}

bool server_prompt_cache::load(server_prompt & prompt, const server_tokens & tokens_new, const std::vector<common_adapter_lora_info> & lora_new, llama_context * ctx_tgt, llama_context * ctx_dft, int32_t id_slot) {
    int lcp_best = 0;

    const auto it_found = find_better(prompt, tokens_new, lora_new, lcp_best);

    // an empty erase gives a mutable iterator to the same entry, its prompt is moved out below
    auto it_best = states.erase(it_found, it_found);

    {
        // the scores find_better() ended with, for the spilled entries below
        const bool is_empty = prompt.tokens.empty() || lora_should_clear_cache(prompt.lora, lora_new);
        float f_keep_best = it_best != states.end() ? float(lcp_best) / it_best->prompt.tokens.size()
                                                    : (is_empty ? -1.0f : float(lcp_best) / prompt.tokens.size());
        float f_sim_best  = float(lcp_best) / tokens_new.size();

        // LLAMA_SRV_CACHE_SPILL_DIR: an entry on disk wins only where it beats every RAM entry, then it is read back
        auto it_spill = spilled.end();
        for (auto it = spilled.begin(); it != spilled.end(); ++it) {
            if (lora_should_clear_cache(it->prompt.lora, lora_new)) {
                continue;
            }

            const int lcp_cur = it->prompt.tokens.get_common_prefix(tokens_new);

            const float f_keep_cur = float(lcp_cur) / it->prompt.tokens.size();
            const float f_sim_cur  = float(lcp_cur) / tokens_new.size();

            SRV_TRC("   - spilled prompt with length %7zu, lcp = %7d, f_keep = %.3f, f_sim = %.3f\n", it->prompt.tokens.size(), lcp_cur, f_keep_cur, f_sim_cur);

            if (f_keep_cur < 0.25f) {
                continue;
            }

            if (f_keep_best < f_keep_cur && f_sim_best < f_sim_cur) {
                f_keep_best = f_keep_cur;
                f_sim_best  = f_sim_cur;
                lcp_best    = lcp_cur;

                it_spill = it;
            }
        }

        if (it_spill != spilled.end()) {
            const int64_t t_read = ggml_time_us();
            const std::string path = it_spill->spill_path;
            const size_t n_bytes = it_spill->spill_size;

            const bool ok = srv_spill_read(path, *it_spill);
            std::remove(path.c_str());

            if (!ok) {
                SRV_WRN(" - prompt cache: could not read %s, the prompt is processed without it\n", path.c_str());
                spilled.erase(it_spill);
                return true;
            }

            SRV_WRN(" - prompt cache: read back %s (%d tokens, %.3f MiB) in %.2f ms\n", path.c_str(),
                    it_spill->prompt.n_tokens(), n_bytes / (1024.0 * 1024.0), (ggml_time_us() - t_read) / 1000.0);

            it_spill->spill_path.clear();
            it_spill->spill_size = 0;

            // the restore below erases it from the RAM list right away
            states.splice(states.end(), spilled, it_spill);
            it_best = std::prev(states.end());
        }

    }

    if (it_best != states.end()) {
        const int64_t t_start = ggml_time_us();

        {
            const auto & data = it_best->data.main;

            const size_t size = data.size();
            const size_t n = llama_state_seq_set_data_ext(ctx_tgt, data.data(), size, id_slot, 0);
            if (n != size) {
                SRV_ERR("failed to restore state with size %zu\n", size);

                return false;
            }
        }

        {
            const auto & data = it_best->data.drft;

            if (!data.empty()) {
                GGML_ASSERT(ctx_dft);

                const size_t size = data.size();
                const size_t n = llama_state_seq_set_data_ext(ctx_dft, data.data(), size, id_slot, 0);
                if (n != size) {
                    SRV_WRN("failed to restore state with size %zu\n", size);

                    return false;
                }
            }
        }

        SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_RESTORE__\n");

        // the whole cached prompt is a prefix of the new one
        if (lcp_best == (int) it_best->prompt.tokens.size()) {
            SRV_DBG("%s", "__TEST_TAG_PROMPT_CACHE_FULL_RESTORE__\n");
        }

        prompt = std::move(it_best->prompt);

        states.erase(it_best);

        SRV_TRC("slot %d: prompt cache restore took %.2f ms\n", id_slot, (ggml_time_us() - t_start) / 1000.0);
        if (srv_cache_log_on()) {
            SRV_INF("slot %d: restored %d tokens from the host cache (lcp %d) in %.2f ms; cache now %zu prompts, %.1f MiB\n",
                    id_slot, prompt.n_tokens(), lcp_best, (ggml_time_us() - t_start) / 1000.0, states.size(),
                    size() / (1024.0 * 1024.0));
        }
    }

    return true;
}

void server_prompt_cache::update() {
    const size_t n_states_before = states.size();

    if (limit_size > 0) {
        while (!states.empty() && size() > limit_size) {
            SRV_WRN(" - cache size limit reached, removing oldest entry (size = %.3f MiB)\n", states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    // average size per token
    const float size_per_token = std::max<float>(1.0f, float(size()) / (std::max<size_t>(1, n_tokens())));

    // dynamically increase the token limit if it can fit in the memory limit
    const size_t limit_tokens_cur = limit_size > 0 ? std::max<size_t>(limit_tokens, limit_size/size_per_token) : limit_tokens;

    if (limit_tokens > 0) {
        while (!states.empty() && n_tokens() > limit_tokens_cur) {
            SRV_WRN(" - cache token limit (%zu, est: %zu) reached, removing oldest entry (size = %.3f MiB)\n",
                    limit_tokens, limit_tokens_cur, states.front().size() / (1024.0 * 1024.0));

            evict_oldest();
        }
    }

    if (states.size() < n_states_before) {
        server_malloc_diag_after_evict();
    }

    SRV_TRC(" - cache state: %zu prompts, %.3f MiB (limits: %.3f MiB, %zu tokens, %zu est)\n",
            states.size(), size() / (1024.0 * 1024.0), limit_size / (1024.0 * 1024.0), limit_tokens, limit_tokens_cur);

    for (const auto & state : states) {
        SRV_TRC("   - prompt %p: %7d tokens, checkpoints: %2zu, %9.3f MiB\n",
                (const void *)&state, state.prompt.n_tokens(), state.prompt.checkpoints.size(), state.size() / (1024.0 * 1024.0));
    }
}

//
// server_slot_sched
//

static std::vector<const server_slot_info *> get_free_slot_infos(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) {
    std::vector<const server_slot_info *> free_slots;
    for (const auto & slot : slots) {
        if (!slot.is_processing && slot.id != exclude_id_slot) {
            free_slots.push_back(&slot);
        }
    }

    std::stable_sort(free_slots.begin(), free_slots.end(), [](const server_slot_info * a, const server_slot_info * b) {
        if ((a->prompt->n_tokens() == 0) != (b->prompt->n_tokens() == 0)) {
            return a->prompt->n_tokens() == 0;
        }
        return a->t_last_used < b->t_last_used;
    });

    free_slots.resize(std::min(free_slots.size(), n_slots_needed));

    return free_slots;
}

std::vector<int> server_slot_sched::get_free_slots(const std::vector<server_slot_info> & slots, size_t n_slots_needed, int exclude_id_slot) const {
    std::vector<int> res;
    for (const auto * slot : get_free_slot_infos(slots, n_slots_needed, exclude_id_slot)) {
        res.push_back(slot->id);
    }

    return res;
}

server_slot_plan server_slot_sched::select(const std::vector<server_slot_info> & slots, const server_task & task,
                                           const std::vector<common_adapter_lora_info> & lora,
                                           const server_prompt_cache * cache) const {
    const server_slot_info * ret = nullptr;

    bool update_cache = false;

    // if a specific slot is requested, use it (still goes through cache update logic below)
    if (task.id_slot != -1 && !slots.empty()) {
        // note: allow id_slot to be out of bounds (wrap around)
        const int id_slot = task.id_slot % slots.size();

        for (const auto & slot : slots) {
            if (slot.id == id_slot) {
                ret = &slot;
                break;
            }
        }

        if (ret) {
            // a busy slot is returned untouched, the caller defers the task
            if (ret->is_processing) {
                return { ret->id, false };
            }

            SLT_INF(*ret, "selected slot by id (%d)\n", task.id_slot);
        }
    }

    // find the slot that has at least n% prompt similarity
    if (slot_prompt_similarity != 0.0f) {
        float f_sim_best = 0;

        for (const auto & slot : slots) {
            if (task.id_slot != -1 && slot.id != task.id_slot) {
                continue;
            }

            // skip the slot if it is not available
            if (slot.is_processing) {
                SLT_TRC(slot, " - skipping, is_processing = %d\n", slot.is_processing);
                continue;
            }

            const auto & tokens = slot.prompt->tokens;

            // skip the slot if it does not contains cached tokens
            if (tokens.empty()) {
                SLT_TRC(slot, "%s", " - skipping, slot is empty\n");
                continue;
            }

            // the task would clear this slot, its state cannot be reused with another lora config
            if (lora_should_clear_cache(slot.prompt->lora, lora)) {
                SLT_TRC(slot, "%s", " - skipping, other lora config\n");
                continue;
            }

            // fraction of the Longest Common Prefix length with respect to the input prompt length
            const size_t lcp_len = tokens.get_common_prefix(task.tokens);
            const float f_sim_cur = float(lcp_len) / task.tokens.size();

            SLT_TRC(slot, " - checking sim = %.3f (%zu/%zu) > %.3f\n", f_sim_cur, lcp_len, task.tokens.size(), slot_prompt_similarity);

            // select the current slot if the criteria match
            if (f_sim_cur > f_sim_best && f_sim_cur > slot_prompt_similarity) {
                f_sim_best = f_sim_cur;

                ret = &slot;
            }
        }

        if (ret != nullptr) {
            // empty slot: nothing to keep, avoid 0/0
            const float f_keep = ret->prompt->tokens.size() > 0 ?
                (f_sim_best*task.tokens.size()) / ret->prompt->tokens.size() : 0.0f;

            if (task.id_slot == -1) {
                SLT_INF(*ret, "selected slot by LCP similarity, f_sim_best = %.3f (> %.3f thold), f_keep = %.3f\n",
                        f_sim_best, slot_prompt_similarity, f_keep);
            }

            // if we are about to lose a large portion of the existing context - save it in the prompt cache
            // (arc/swap-restore: the fraction is LLAMA_SRV_SAVE_KEEP, default 0.5)
            if (f_keep < srv_save_keep()) {
                if (f_keep >= 0.5f && srv_cache_log_on()) {
                    SLT_INF(*ret, "slot keeps %.3f of its %zu tokens (< LLAMA_SRV_SAVE_KEEP %.2f): park it before it is cut\n",
                            f_keep, ret->prompt->tokens.size(), srv_save_keep());
                }
                update_cache = true;
            }

            // fa27-up20: the slot may hold another conversation that shares more than half of itself with
            // this prompt (Claude Code subagents all start with the same ~12K tokens of system prompt and
            // tools; a young one is under 24K). Then f_keep >= 0.5 and the cache was not consulted: the slot
            // was cut back to the shared start, its conversation lost, and a conversation parked in the host
            // cache was read again from scratch (15 Nov 2026: 63K tokens re-read with id_slot; the re-reads
            // in production that morning). If the host cache holds a clearly better match, park and restore.
            if (!update_cache && cache) {
                const size_t lcp_slot = (size_t) (f_sim_best * task.tokens.size() + 0.5f);
                for (const auto & st : cache->states) {
                    const size_t lcp = st.prompt.tokens.get_common_prefix(task.tokens);
                    if (lcp > lcp_slot + 1024 && st.prompt.tokens.size() > 0 && float(lcp) / st.prompt.tokens.size() >= 0.25f) {
                        SLT_INF(*ret, "host cache holds a better match (lcp %zu vs %zu in the slot): park and restore\n", lcp, lcp_slot);
                        update_cache = true;
                        break;
                    }
                }
            }
        }
    }

    // find an empty slot, or the one that has been least recently used
    if (ret == nullptr) {
        const auto free_slots = get_free_slot_infos(slots, 1, -1);

        if (!free_slots.empty()) {
            ret = free_slots[0];

            SLT_INF(*ret, "selected slot by LRU, n_tokens = %d, t_last = %" PRId64 "\n", ret->prompt->n_tokens(), ret->t_last_used);

            update_cache = true;
        }
    }

    if (ret == nullptr) {
        return {};
    }

    // cache prompts only for the tasks that reuse them
    if (cache == nullptr || task.is_stateless()) {
        return { ret->id, false };
    }

    // the checks above only tell if the outgoing state is worth saving
    // the cache can still hold a better start for this task, so ask it
    // MERGE (upstream #28992): upstream parks the slot whenever the host cache holds any better entry; here the
    // fa27-up20 rule above (a match > 1024 tokens longer) stays the default, LLAMA_SRV_CACHE_HAS_BETTER=1 takes upstream's
    static const bool has_better_on = [] { const char * e = getenv("LLAMA_SRV_CACHE_HAS_BETTER"); return e != nullptr && atoi(e) != 0; }();
    if (has_better_on) {
        update_cache = update_cache || cache->has_better(*ret->prompt, task.tokens, lora);
    }

    return { ret->id, update_cache };
}

float server_slot_sched::best_free_match(const std::vector<server_slot_info> & slots, const server_task & task, size_t & lcp_out) const {
    lcp_out = 0;
    if (slot_prompt_similarity == 0.0f || task.tokens.size() == 0) {
        return 0.0f;
    }

    float f_best = 0.0f;
    for (const auto & slot : slots) {
        if (slot.is_processing || slot.prompt->tokens.empty()) {
            continue;
        }
        const size_t lcp = slot.prompt->tokens.get_common_prefix(task.tokens);
        const float  f   = float(lcp) / task.tokens.size();
        if (f > f_best && f > slot_prompt_similarity) {
            f_best  = f;
            lcp_out = lcp;
        }
    }

    return f_best;
}
