#include "server-context.h"
#include <atomic>
#include <thread>
#include "base64.hpp"
#include "server-chat.h"
#include "server-common.h"
#include "server-decision.h"
#include "server-http.h"
#include "server-task.h"
#include "server-queue.h"
#include "server-realtime.h"
#include "server-schema.h"
#include "server-slot-sched.h"
#include "server-stream.h"

#include "build-info.h"
#include "common.h"
#include "fit.h"
#include "llama.h"
#include "../../src/llama-ext.h" // staging API: llama_get_embeddings_pool_span
#include "log.h"
#include "sampling.h"
#include "speculative.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "base64.hpp"

#include <algorithm>
#include <cstddef>
#include <cinttypes>
#include <deque>
#include <exception>
#include <memory>
#include <filesystem>
#include <random>
#include <utility>
#include <fstream>

// fix problem with std::min and std::max
#if defined(_WIN32)
#define WIN32_LEAN_AND_MEAN
#ifndef NOMINMAX
#   define NOMINMAX
#endif
#include <windows.h>
#endif

constexpr int HTTP_POLLING_SECONDS = 1;

// LLAMA_HOST_TIMING=1: host-side time of the server loop by phase (microseconds) and counts, summed over the process;
// each slot prints the difference over its generation phase in one "host-timing" line (see print_timings)
// unset: no clock is read and nothing is printed
enum srv_ht_field {
    SRV_HT_DRAFT = 0,      // common_speculative_draft (all drafting slots of the step)
    SRV_HT_CKPT_SAVE,      // speculative checkpoint before a long draft: target state read-back + draft state
    SRV_HT_DECODE,         // the llama_process() call (host side; the device runs on)
    SRV_HT_SYNC,           // llama_synchronize() after it (device work + read-backs)
    SRV_HT_SPEC_PROCESS,   // common_speculative_process (draft model / MTP catch-up on the batch)
    SRV_HT_SAMPLE,         // sampling: single-token steps and draft verification
    SRV_HT_RESTORE,        // checkpoint restore after a partial acceptance (state write + seq_rm)
    SRV_HT_SEQ_RM,         // seq_rm of the rejected draft tail on the normal path
    SRV_HT_SPEC_ACCEPT,    // common_speculative_accept
    SRV_HT_N_CKPT_SAVE,
    SRV_HT_CKPT_SAVE_BYTES,
    SRV_HT_N_RESTORE,
    SRV_HT_RESTORE_BYTES,
    SRV_HT_N_REPLAY_TOK,   // tokens decoded again by the replays after the restores
    SRV_HT_N_ROLLBACK,     // rejected draft tokens at the restores
    SRV_HT_N_RESTORE_RS,   // restores whose rollback was within n_rs_seq (candidates for LLAMA_SRV_SPEC_RS_TAIL)
    SRV_HT_N_RS_TAIL,      // restores avoided by LLAMA_SRV_SPEC_RS_TAIL
    SRV_HT_N_VERIFY,       // verify steps that reached the acceptance bookkeeping
    SRV_HT_TAPE,           // LLAMA_SRV_SPEC_TAPE: checkpoint load + tape rebuild (+ the self-check work in mode 2)
    SRV_HT_N_TAPE_ARMED,   // long drafts verified with the tape armed
    SRV_HT_N_TAPE,         // restores replaced by a tape rebuild (no replay)
    SRV_HT_N_TAPE_FB_UNSUP,    // fallbacks to restore + replay, by reason (arm or rebuild): unsupported model / memory
    SRV_HT_N_TAPE_FB_ALLOC,    //   the tape could not be allocated
    SRV_HT_N_TAPE_FB_LONG,     //   draft longer than the tape
    SRV_HT_N_TAPE_FB_ROWS,     //   rows missing / out of order / not armed
    SRV_HT_N_TAPE_FB_CELL,     //   state cell not rebuildable in place
    SRV_HT_N_TAPE_FB_GRAPH,    //   rebuild graph failed
    SRV_HT_N_TAPE_CHECK,       // mode 2: rejections checked
    SRV_HT_N_TAPE_CHECK_BAD,   // mode 2: rebuild over all rows not bitwise equal to the verify graph's final state
    SRV_HT_N_TAPE_CHECK_TOKDIFF, // mode 2: tape and replay next-token argmax differ
    SRV_HT_N_DEVCKPT,          // LLAMA_SRV_SPEC_TAPE_DEVCKPT: checkpoints kept on the cards (no host copy)
    SRV_HT_N_DEVCKPT_FB,       //   refused (allocation, cell): the host checkpoint was taken
    SRV_HT_N_DEVCKPT_RESTORE,  //   device checkpoint copied back after a failed rebuild (then restore + replay)
    SRV_HT_N_DEVCKPT_CHECK_BAD, // mode 2: device restore not bitwise equal to the host checkpoint load
    SRV_HT_N_FAST_ROWS,        // LLAMA_SRV_SPEC_GREEDY_FAST: verify rows decided by the raw-logit argmax
    SRV_HT_N_SLOW_ROWS,        //   rows that went through the sampler chain (tie at the top, NaN, chain not greedy)
    SRV_HT_N_IDS_ROWS,         // LLAMA_SRV_SPEC_IDS_ONLY=1: fast rows decided by the device argmax code (no logits read)
    SRV_HT_N_IDS_CHECK,        //   =2: rows whose device code was compared with the token taken
    SRV_HT_N_IDS_TOKDIFF,      //   =2: rows where they differ
    SRV_HT_N_STG_QUEUED,       // LLAMA_SRV_STAGGER: verify steps queued as a slot's own decode (own lane)
    SRV_HT_STG_WAIT,           //   time waiting for a staggered step's result (llama_synchronize on its lane)
    SRV_HT_N_STG_SHARED,       //   loop iterations on the shared batch while the switch is on (fallback), by reason:
    SRV_HT_N_STG_FB_PROMPT,    //     a slot reads a prompt / is not generating
    SRV_HT_N_STG_FB_KIND,      //     a slot of another kind (child / parent task, audio, embedding input)
    SRV_HT_N_STG_FB_ONE,       //     fewer generating slots than LLAMA_SRV_STAGGER_MIN
    SRV_HT_N_STG_FB_MTP,       //     a slot's next step needs the MTP drafter (its last draft was not an n-gram draft)
    SRV_HT_N_STG_DRAIN,        //   in-flight steps collected before a shared-batch iteration
    SRV_HT_N_STG_COUPLED,      //   whole-queue waits (a card's worker drained) while another slot's step was in flight
    SRV_HT_STG_COUPLED_US,     //   time of the queue / collect calls in which those waits happened
    SRV_HT_N_STG_DEPTH,        //   (r4) ready slots held back because LLAMA_SRV_STAGGER_DEPTH steps were in flight
    SRV_HT_STG_DEC_BUSY_US,    //   (r4) decode-call time of steps queued while another step was in flight, of which
    SRV_HT_STG_DEC_OWN_US,     //     backend waits by cause: own-lane synchronize
    SRV_HT_STG_DEC_EVSEQ_US,   //     event = worker queue position
    SRV_HT_STG_DEC_EVQ_US,     //     event = device queue barrier
    SRV_HT_STG_DEC_QUEUE_US,   //     whole device queue (synchronize fallback / direct barrier)
    SRV_HT_STG_DEC_DRAIN_US,   //     drain of a card's worker
    SRV_HT_STG_DEC_FREE_US,    //     buffer free (drain + device wait)
    SRV_HT_STG_DEC_ALONE_US,   //   (r5) decode-call time of staggered steps queued with NO other step in flight
    SRV_HT_STG_SH_DEC_US,      //   (r5) decode-call time on the shared path while the switch is on, of which
    SRV_HT_STG_SH_DEC_OWN_US,  //     own-lane synchronize inside the call (a host wait in the middle of the graph,
                               //     e.g. a CPU split that needs a GPU result: sched "sync site 11")
    SRV_HT_N_STG_MTP_STEPS,    // (stagger-chain) staggered steps whose draft was a chained MTP draft
    SRV_HT_N_STG_MTP_EARLY,    //   of them: the chain ended early (no row / tie / failed), the step loop finished it
    SRV_HT_N_STG_MTP_UNCHAINED,//   staggered steps of an MTP slot whose MTP draft did not chain (cap < 2, refused)
    SRV_HT_STG_MTP_WAIT_BUSY_US,//  chain read-back wait (llama_get_mtp_chain_fed) while another slot's step was in flight
    SRV_HT_STG_MTP_WAIT_ALONE_US,// chain read-back wait with no other step in flight
    SRV_HT_N_STG_FB_MTP_EARLY, //   shared iterations: an MTP slot held back by its recent chain early ends (in "mtp")
    SRV_HT_N_STG_FB_MTP_FEW,   //   shared iterations: chained MTP slots, fewer generating slots than LLAMA_SRV_STAGGER_MTP_MIN
    SRV_HT_N_STG_FB_MTP_MIXED, //   shared iterations: chained MTP slot next to an n-gram slot (LLAMA_SRV_STAGGER_MTP_MIXED=0)
    // LLAMA_SRV_STAGGER2 (stagger2): what a staggered step costs the server thread, and the two new fallbacks
    SRV_HT_N_STG2_ROWS,        // rows (tokens) of the lane decodes queued by stg_queue
    SRV_HT_N_STG2_INFL1,       // lane decodes queued with 1 / 2 / 3 or more steps in flight (this one included)
    SRV_HT_N_STG2_INFL2,
    SRV_HT_N_STG2_INFL3,
    SRV_HT_STG2_PRE_US,        // pre_decode inside stg_queue (draft incl. the chain read-back wait, checkpoint, batch)
    SRV_HT_N_STG2_CKPT,        // host checkpoints taken inside staggered steps (each drains the cards: B70-C29)
    SRV_HT_STG2_CKPT_US,       //   their time
    SRV_HT_STG2_WAIT_BUSY_US,  // collect waits (lane synchronize) while another slot's step was in flight
    SRV_HT_N_STG2_FB_CKPT,     // shared iterations: a generating slot's last step needed a host checkpoint
    SRV_HT_N_STG2_FB_MAXGEN,   // shared iterations: more generating slots than LLAMA_SRV_STAGGER2_MAX_GEN
    SRV_HT_N_TAPE_SPLIT,       // tape rebuilds over more ubatches than one graph holds, run in several parts (B70-C43)
    SRV_HT_N_TAPE_PARTS,       //   graph parts of all rebuilds
    SRV_HT_N_TAPE_SEGS,        //   verify ubatches (segments) of all rebuilds
    SRV_HT_N_STG_HOST_STEPS,   // LLAMA_SRV_STG_HOST_LOGITS: staggered steps queued with their logits copied to the host
    SRV_HT_N_STG_HOST_ROWS,    //   their rows (tokens)
    SRV_HT_N_STG_PROB_STEPS,   // LLAMA_SRV_STAGGER_PROB: staggered steps of a sampled slot (step-by-step probabilistic draft)
    SRV_HT_N_STG_PROB_DRAFT,   //   draft tokens of those steps (one draft-context decode + one host draw each)
    SRV_HT_STG_PROB_PRE_BUSY_US, // pre_decode (draft) time of those steps while another slot's step was in flight
    SRV_HT_STG_PROB_PRE_ALONE_US,//   and with no other step in flight
    SRV_HT_N_STG_FB_PROB,      // shared iterations: a sampled slot without LLAMA_SRV_STAGGER_PROB (counted in "mtp")
    SRV_HT_N_STG_PROB_REPLAY,  // LLAMA_SRV_STAGGER_PROB: staggered replay steps of a sampled slot (after a checkpoint restore)
    SRV_HT_COUNT,
};

static int64_t g_srv_ht[SRV_HT_COUNT] = {};

// count a tape fallback by its llama_spec_tape_* return code
static void srv_ht_tape_fallback(int32_t rc);

static bool srv_ht_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_HOST_TIMING"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// gen-overlap r2: whole-queue waits counted by the backends (SYCL: drains of a card's worker from a host thread)
static uint64_t srv_whole_waits() {
    static const std::vector<uint64_t (*)()> fns = [] {
        std::vector<uint64_t (*)()> v;
        for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
            auto * fn = (uint64_t (*)()) ggml_backend_reg_get_proc_address(ggml_backend_reg_get(i), "ggml_backend_get_whole_wait_count");
            if (fn) {
                v.push_back(fn);
            }
        }
        return v;
    }();
    uint64_t n = 0;
    for (auto * fn : fns) {
        n += fn();
    }
    return n;
}

// gen-overlap r4: backend host waits by cause (SYCL: own sync, event seq, event queue, queue, drain, free), microseconds
static void srv_host_waits(uint64_t us[6]) {
    static const std::vector<void (*)(uint64_t *, uint64_t *, int)> fns = [] {
        std::vector<void (*)(uint64_t *, uint64_t *, int)> v;
        for (size_t i = 0; i < ggml_backend_reg_count(); ++i) {
            auto * fn = (void (*)(uint64_t *, uint64_t *, int)) ggml_backend_reg_get_proc_address(ggml_backend_reg_get(i), "ggml_backend_get_host_waits");
            if (fn) {
                v.push_back(fn);
            }
        }
        return v;
    }();
    for (int i = 0; i < 6; ++i) {
        us[i] = 0;
    }
    for (auto * fn : fns) {
        uint64_t u[6] = {}, n[6] = {};
        fn(u, n, 6);
        for (int i = 0; i < 6; ++i) {
            us[i] += u[i];
        }
    }
}

static void srv_ht_add(srv_ht_field f, int64_t v) {
    if (srv_ht_on()) {
        g_srv_ht[f] += v;
    }
}

struct srv_ht_scope {
    int     f;
    int64_t t0;
    explicit srv_ht_scope(srv_ht_field fld) : f(srv_ht_on() ? (int) fld : -1), t0(f >= 0 ? ggml_time_us() : 0) {}
    ~srv_ht_scope() { if (f >= 0) { g_srv_ht[f] += ggml_time_us() - t0; } }
};

// llama_spec_tape_rebuild, with its part / segment counts added to the host-timing counters
static int32_t srv_spec_tape_rebuild(llama_context * ctx, llama_seq_id seq_id, int32_t n_keep, bool keep_armed) {
    int64_t a[5] = {};
    int64_t b[5] = {};
    llama_spec_tape_stats(ctx, a);
    const int32_t rc = llama_spec_tape_rebuild(ctx, seq_id, n_keep, keep_armed);
    llama_spec_tape_stats(ctx, b);
    srv_ht_add(SRV_HT_N_TAPE_SPLIT, b[3] - a[3]);
    srv_ht_add(SRV_HT_N_TAPE_PARTS, b[1] - a[1]);
    srv_ht_add(SRV_HT_N_TAPE_SEGS,  b[2] - a[2]);
    return rc;
}

static void srv_ht_tape_fallback(int32_t rc) {
    switch (rc) {
        case -1: srv_ht_add(SRV_HT_N_TAPE_FB_UNSUP, 1); break;
        case -2: srv_ht_add(SRV_HT_N_TAPE_FB_ALLOC, 1); break;
        case -3: srv_ht_add(SRV_HT_N_TAPE_FB_LONG,  1); break;
        case -4:
        case -5: srv_ht_add(SRV_HT_N_TAPE_FB_ROWS,  1); break;
        case -6: srv_ht_add(SRV_HT_N_TAPE_FB_CELL,  1); break;
        default: srv_ht_add(SRV_HT_N_TAPE_FB_GRAPH, 1); break;
    }
}

// LLAMA_SRV_STAGGER=1 (gen-overlap r2, 20 Nov 2026; off by default): while every busy slot is generating, each slot's
// step (draft, verify decode, accept, tape) runs as its own decode on its own lane of the target context (llama_set_lane:
// own output buffers and h_nextn rows, shared cache and compute buffers), and the server keeps one step per slot in
// flight: it queues the step of every slot that has none, then collects the oldest. The three cards then work on
// different slots' steps at once instead of passing one shared batch card by card. Needs GGML_SYCL_WORKER=1,
// GGML_SCHED_ORDERED=1 and GGML_SYCL_SYNC_OWN=1. Any slot reading a prompt (or of another kind) sends the server back to
// the shared batch for that iteration, after collecting what is in flight. LLAMA_SRV_STAGGER_MIN = generating slots
// needed (default 2); LLAMA_SRV_STAGGER_DRAFT_DIRECT=0 keeps the draft context on the worker queues (default: direct).
static bool srv_stagger_on() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_STAGGER"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static int srv_stagger_min() {
    static const int v = [] { const char * e = getenv("LLAMA_SRV_STAGGER_MIN"); return e ? std::max(1, atoi(e)) : 2; }();
    return v;
}
// LLAMA_SRV_STAGGER_POLICY (r3): 1 (default) = stagger only while every generating slot's last draft came from an
// n-gram drafter (long verify steps, no MTP drafting: B70-R20 two editing 434.7 -> 522.3 t/s), else the shared batch
// (MTP-drafted steps lose when staggered: code 118.9 -> 97.9); 0 = stagger every generating slot (r2 behaviour).
// LLAMA_SRV_STAGGER_ROWS = largest step a lane > 0 decodes (sizes its h_nextn rows; default max(512, n-gram n_max + 1))
static int srv_stagger_policy() {
    static const int v = [] { const char * e = getenv("LLAMA_SRV_STAGGER_POLICY"); return e ? atoi(e) : 1; }();
    return v;
}
static int srv_stagger_rows() {
    static const int v = [] { const char * e = getenv("LLAMA_SRV_STAGGER_ROWS"); return e ? atoi(e) : 0; }();
    return v;
}
// LLAMA_SRV_STAGGER_DEPTH (r4) = most steps in flight at once (default 2; 0 = one per slot, the r3 behaviour). With
// three slots, a ready slot waits for its turn (oldest collected first) while two steps are in flight. B70-R23b:
// three in flight gave no gain over the shared batch (decode blocked ~300 ms per step), two in flight +17-20 %.
static int srv_stagger_depth();

// LLAMA_SRV_STAGGER2=1 (stagger2, B70-C29, 21 Nov 2026; off by default, needs LLAMA_SRV_STAGGER=1). The
// accounting of B70-C29: at three conversations the default depth 2 kept one conversation waiting on nearly every
// staggered step (held back by depth 435 of 439), so three staggered conversations ran at the two-conversation rate,
// and the host checkpoint of an n-gram step (taken when the tape does not fit, 3 x 151K) drained every lane
// (255 ms per save staggered against 14 ms shared). With the switch:
//   (1) steps in flight default to one per generating slot (LLAMA_SRV_STAGGER_DEPTH still overrides);
//   (2) while any generating slot's last step needed a host checkpoint, the iteration runs on the shared batch;
//   (3) LLAMA_SRV_STAGGER2_MAX_GEN=N (default 0 = no limit): more than N generating slots -> shared batch (the
//       "stagger at <= 2, share at 3" policy);
//   (4) a host-timing line "stagger2" with rows per lane decode, steps in flight, waits by cause.
// Unset: every branch below is skipped and the depth default stays 2.
static bool srv_stagger2() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_STAGGER2"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static int srv_stagger2_max_gen() {
    static const int v = [] { const char * e = getenv("LLAMA_SRV_STAGGER2_MAX_GEN"); return e ? std::max(0, atoi(e)) : 0; }();
    return v;
}

static int srv_stagger_depth() {
    static const int v = [] {
        const char * e = getenv("LLAMA_SRV_STAGGER_DEPTH");
        return e ? atoi(e) : (srv_stagger2() ? 0 : 2);
    }();
    return v;
}

static bool srv_spec_type_is_ngram(common_speculative_type t) {
    return t == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE || t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V || t == COMMON_SPECULATIVE_TYPE_NGRAM_MOD ||
           t == COMMON_SPECULATIVE_TYPE_NGRAM_CACHE;
}

static bool srv_stagger_draft_direct() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_STAGGER_DRAFT_DIRECT"); return e == nullptr || atoi(e) != 0; }();
    return on;
}

// LLAMA_SRV_STAGGER_MTP=1 (stagger-chain, 21 Nov 2026; off by default; needs LLAMA_SRV_STAGGER=1, the adaptive policy
// and LLAMA_MTP_CHAIN=1): a slot whose next draft is an MTP draft that runs as ONE chained decode is staggered too. Its
// step is the catch-up of its last verify (queued at its collect) + the chained draft on card 3 with one read-back (the
// host waits once, while the other slots' steps stay queued), then its verify over cards 1-3 on its own lane, collected
// once. Without the chain each of the 4-5 draft decodes waited behind the other lane's work on card 3 (R20: 38 of
// 46 ms per step). LLAMA_SRV_STAGGER_MTP_MIN = generating slots needed when any of them MTP-drafts (default 3: two
// conversations are marginal by the arithmetic, three are the target); LLAMA_SRV_STAGGER_MTP_MIXED=1 also staggers
// MTP slots next to n-gram slots (default 0: shared batch, as r3); LLAMA_SRV_STAGGER_MTP_EARLY = largest share of a
// slot's recent chains that ended early (no embedding row / tie / failed decode) for it to stay staggered (default
// 0.25, a per-slot moving average; while held back it decays, so the slot is tried again)
static bool srv_stagger_mtp() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_STAGGER_MTP"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
// LLAMA_SRV_STAGGER_MTP_TEMP=1 (stagger-temp; off by default; with LLAMA_SRV_STAGGER_MTP=1): an MTP slot with temperature
// > 0 may be staggered like a temperature-0 slot. Its drafts are greedy and verified by sample-and-match, so the
// temperature does not touch the draft; a slot with a probabilistic draft is not covered by this switch (prose-combo:
// stg_eligible keeps it on the shared batch unless LLAMA_SRV_STAGGER_PROB=1). Unset:
// every slot with temperature > 0 stays on the shared batch (use_spec_rejection()). Effect on speed: to be measured
static bool srv_stagger_mtp_temp() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_STAGGER_MTP_TEMP"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
// LLAMA_SRV_STG_HOST_LOGITS=N (stagger-temp; 0 / unset = off; needs LLAMA_SRV_STAGGER=1 and LLAMA_SRV_SPEC_IDS_ONLY=1): a
// staggered step of at most N rows whose slot does not take the greedy fast path has its logits copied to host memory
// on its own lane with the decode (llama_set_logits_host), instead of each verify row being fetched from the card when
// the sampler asks for it (that fetch waits for the card's whole worker queue, the other slot's step included). Rows
// beyond N keep the lazy fetch. Effect on speed: to be measured
static int srv_stg_host_logits() {
    static const int n = [] { const char * e = getenv("LLAMA_SRV_STG_HOST_LOGITS"); return e ? std::max(0, atoi(e)) : 0; }();
    return n;
}
// LLAMA_SRV_STAGGER_PROB=1 (prose-combo; off by default; needs LLAMA_SRV_STAGGER_MTP=1, --spec-draft-sampling probabilistic
// and LLAMA_SPEC_PROB_AUTO=1): a sampled slot (temperature > 0, probabilistic MTP draft, verified by rejection) is staggered
// like a chained MTP slot. Its draft does not chain (the chain feeds the card's argmax; a sampled draft draws on the host
// from q), so it runs step by step inside the staggered step: per draft step one decode of the draft context (direct, on
// the calling thread, LLAMA_SRV_STAGGER_DRAFT_DIRECT) and one host draw. It is counted apart from the chained steps and
// not held back by the early-chain-end damping. Use it with LLAMA_SRV_STG_HOST_LOGITS >= n-max + 1 so the verify rows
// reach the host with the step's own decode. Unset: a sampled slot whose last draft was an MTP draft (or that has not
// drafted yet) is not staggered, not even with LLAMA_SRV_STAGGER_MTP_TEMP=1: it sends the iteration to the shared batch,
// as on prose-draft. The n-gram test in stg_eligible comes first, though, and with --spec-type
// ngram-mod,draft-mtp a sampled slot whose last draft was an n-gram draft is staggered whatever this switch says (as on
// prose-draft); if the n-gram drafter then finds nothing, the MTP drafter makes a probabilistic draft (step by
// step, q kept, verified by rejection) inside that staggered step (stg_queue), and the slot's next iteration is decided
// by the MTP branch again. The gate order is left as measured
static bool srv_stagger_prob() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_STAGGER_PROB"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static int srv_stagger_mtp_min() {
    static const int v = [] { const char * e = getenv("LLAMA_SRV_STAGGER_MTP_MIN"); return e ? std::max(2, atoi(e)) : 3; }();
    return v;
}
static bool srv_stagger_mtp_mixed() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_STAGGER_MTP_MIXED"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
static double srv_stagger_mtp_early() {
    static const double v = [] { const char * e = getenv("LLAMA_SRV_STAGGER_MTP_EARLY"); return e ? atof(e) : 0.25; }();
    return v;
}

// LLAMA_SRV_SPEC_TAPE: 0 (unset) = checkpoint restore + replay as before, 1 = tape rebuild, 2 = self-check (both paths
// for every rejection, the output follows the restore + replay path); LLAMA_SRV_SPEC_TAPE_ROWS = tape rows (default 256)
static int srv_spec_tape_mode() {
    static const int mode = [] { const char * e = getenv("LLAMA_SRV_SPEC_TAPE"); return e ? atoi(e) : 0; }();
    return mode;
}

// LLAMA_SRV_SPEC_IDS_ONLY: 0 (unset) = logits of every output row read back as before; 1 = for decodes with 2 or more
// outputs the target graph computes each row's argmax code on the card (llama_set_ids_readback) and the logits stay on
// the card until a reader asks for them; verify rows of a greedy-equivalent slot take the code's token when it is
// unique, finite, unmasked and the row is a passthrough row (implies LLAMA_SRV_SPEC_GREEDY_FAST); 2 = self-check (codes
// and logits read back, tokens as with the logits, every difference counted). LLAMA_SRV_SPEC_IDS_ROWS = rows kept on
// the card per decode (default 512; ~0.95 MiB each for a 248K vocab), more outputs are read back as before
static int srv_spec_ids_mode() {
    static const int mode = [] { const char * e = getenv("LLAMA_SRV_SPEC_IDS_ONLY"); return e ? atoi(e) : 0; }();
    return mode;
}

// LLAMA_SRV_SPEC_TAPE_DEVCKPT=1 (with LLAMA_SRV_SPEC_TAPE): keep the speculative checkpoint on the cards
static bool srv_spec_tape_devckpt() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_SPEC_TAPE_DEVCKPT"); return e != nullptr && atoi(e) != 0; }();
    return on;
}

// log the tape / device checkpoint sizes once after each new allocation (server log level: the library logs them at
// a level the default verbosity does not print)
static void srv_spec_tape_log_sizes(const llama_context * ctx) {
    static size_t last_len = 0;
    const size_t len = llama_spec_tape_describe(ctx, nullptr, 0);
    if (len == 0 || len == last_len) {
        return;
    }
    last_len = len;
    std::vector<char> buf(len + 1);
    llama_spec_tape_describe(ctx, buf.data(), buf.size());
    SRV_INF("speculative tape allocated: %s\n", buf.data());
}

static int srv_spec_tape_rows() {
    static const int rows = [] { const char * e = getenv("LLAMA_SRV_SPEC_TAPE_ROWS"); return e ? std::max(1, atoi(e)) : 256; }();
    return rows;
}

static common_speculative_output_limits server_output_limits(const common_params & params) {
    if (!params.mmproj.path.empty()) {
        const auto mcaps = mtmd_get_cap_from_file(params.mmproj.path.c_str());
        if (mcaps.gen_audio) {
            // some TTS models decode with embeddings output for the whole batch
            return { params.n_batch, params.n_batch };
        }
    }

    if (params.embedding ||
            (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED && params.pooling_type != LLAMA_POOLING_TYPE_NONE)) {
        return { params.n_batch, 1 };
    }

    auto result = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));

    result.total   = std::max<int32_t>(1, result.total);
    result.per_seq = std::max<int32_t>(1, result.per_seq);
    return result;
}

// a checkpoint restore dropped tokens the target had accepted - re-accept them rather than verify again
static std::vector<llama_token> server_accept_replay(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    for (size_t i = 0; i < draft.size(); ++i) {
        // the token is discarded - the call is what advances the sampler over this position
        common_sampler_sample(smpl, ctx, idxs[i]);
        common_sampler_accept(smpl, draft[i], true);
        result.push_back(draft[i]);
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// synthetic draft verification for benchmarking - accept draft tokens at random instead of by match with the target
// on replay the draft was already accepted before a context checkpoint restore, so repeat the same decisions
static std::vector<llama_token> server_sample_and_accept_synth(
        common_sampler * smpl,
        llama_context * ctx,
        const std::vector<int32_t> & idxs,
        const llama_tokens & draft,
        const std::vector<double> & synth_probs,
        std::mt19937 & rng,
        bool is_replay) {
    GGML_ASSERT(idxs.size() == draft.size() + 1);
    GGML_ASSERT(synth_probs.size() >= draft.size());

    std::vector<llama_token> result;
    result.reserve(idxs.size());

    const llama_vocab * vocab = llama_model_get_vocab(llama_get_model(ctx));
    std::uniform_real_distribution<double> dist(0.0, 1.0);
    for (size_t i = 0; i < draft.size(); ++i) {
        const llama_token id = common_sampler_sample(smpl, ctx, idxs[i]);
        const bool accept = is_replay || dist(rng) < synth_probs[i];
        // do not accept a drafted EOG token - it would end the generation early
        // on replay the last token is from the target and can be EOG, so skip this check
        if (accept && (is_replay || !llama_vocab_is_eog(vocab, draft[i]))) {
            // synthetic draft tokens do not advance grammar or reasoning state
            // the last replay token is from the target and must advance both
            const bool is_replay_target = is_replay && i + 1 == draft.size();
            common_sampler_accept(smpl, draft[i], is_replay_target);
            result.push_back(draft[i]);
            continue;
        }

        common_sampler_accept(smpl, id, true);
        result.push_back(id);
        return result;
    }

    const llama_token id = common_sampler_sample(smpl, ctx, idxs[draft.size()]);
    common_sampler_accept(smpl, id, true);
    result.push_back(id);

    return result;
}

// state diagram: https://github.com/ggml-org/llama.cpp/pull/9283
enum slot_state {
    SLOT_STATE_IDLE,
    SLOT_STATE_WAIT_OTHER, // after assigning a task, but waiting for parent slot to process prompt
    SLOT_STATE_STARTED,    // after assigning a task and about to process prompt
    SLOT_STATE_PROCESSING_PROMPT,
    SLOT_STATE_DONE_PROMPT,
    SLOT_STATE_GENERATING,
};

struct server_slot; // forward declaration

struct server_batch {
    common_batch view; // the rendered sub-batch [off, off + n_tokens), see render()

    struct token {
        int32_t id_slot;
        llama_token token;
        std::array<llama_pos, GGML_MROPE_SECTIONS> pos; // only pos[0] is used for text tokens
        bool output;
        bool is_prompt; // for stats tracking
        int32_t span = 0;
        int32_t span_type = 0;
        int32_t attn_scope = 0;
        int32_t i_embd = -1; // row in embd, -1 if this is a token
    };
    std::vector<token> tokens;
    int32_t n_tokens_alloc = 0;
    int32_t n_embd = 0;

    // track if given slot can be batched with slots already in the batch
    server_slot * slot_batched = nullptr;

    // embedding entries, they can be mixed with tokens if the context supports it
    std::vector<float> embd; // n_embd per row

    float  alora_scale       = -1.0f;
    size_t alora_disabled_id = 0;

    void init(llama_context * ctx, int32_t n_tokens_alloc, int32_t n_embd) {
        this->n_tokens_alloc = n_tokens_alloc;
        this->n_embd = n_embd;
        view = common_batch(ctx);
        tokens.reserve(n_tokens_alloc);
    }

    bool add(int32_t id_slot, llama_token token, llama_pos pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, token, { pos, 0, 0, 0 }, output, is_prompt });
        return true;
    }

    // embd_in has n_embd values, pos has GGML_MROPE_SECTIONS values
    bool add_embd(int32_t id_slot, const float * embd_in, const llama_pos * pos, bool output, bool is_prompt) {
        if ((int32_t)tokens.size() >= n_tokens_alloc) {
            return false;
        }
        tokens.push_back({ id_slot, LLAMA_TOKEN_NULL, { pos[0], pos[1], pos[2], pos[3] }, output, is_prompt });
        tokens.back().i_embd = (int32_t) (embd.size() / n_embd);
        embd.insert(embd.end(), embd_in, embd_in + n_embd);
        return true;
    }

    bool has_embd() const {
        return !embd.empty();
    }

    void clear() {
        tokens.clear();
        embd.clear();
        view.clear();
        slot_batched      = nullptr;
        alora_scale       = -1.0f;
        alora_disabled_id = 0;
    }

    int32_t size() const {
        return (int32_t)tokens.size();
    }

    // remove the entries after the first n
    void truncate(int32_t n) {
        GGML_ASSERT(n >= 0 && n <= size());
        for (int32_t i = n; i < size(); i++) {
            if (tokens[i].i_embd >= 0) {
                embd.resize((size_t) tokens[i].i_embd * n_embd);
                break;
            }
        }
        tokens.resize(n);
    }

    void set_output(int32_t idx, bool output) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].output = output;
    }

    void set_span(int32_t idx, int32_t span, int32_t type) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].span      = span;
        tokens[idx].span_type = type;
    }

    void set_attn_scope(int32_t idx, int32_t scope) {
        GGML_ASSERT(idx >= 0 && idx < (int32_t)tokens.size());
        tokens[idx].attn_scope = scope;
    }

    // render the sub-batch [off, off + n_tokens) into view, index i in view is index off + i here
    void render(int32_t off, int32_t n_tokens) {
        GGML_ASSERT(off >= 0 && off < size());
        GGML_ASSERT(n_tokens > 0 && off + n_tokens <= size());

        view.clear();
        for (int32_t i = off; i < off + n_tokens; i++) {
            const auto & t = tokens[i];
            if (t.i_embd >= 0) {
                view.add_embd({ embd.data() + (size_t) t.i_embd * n_embd, 1, (size_t) n_embd }, t.pos.data(), t.id_slot, t.output);
            } else {
                view.add(t.token, t.pos[0], t.id_slot, t.output);
            }
            view.tokens.back().span       = t.span;
            view.tokens.back().span_type  = t.span_type;
            view.tokens.back().attn_scope = t.attn_scope;
        }
    }
};

// arc/two-conv-host (26 Nov 2026): LLAMA_SRV_EQ_ROWS=N (unset / 0 = off) and LLAMA_SRV_EQ_ROWS_STATS=1 (count only).
// With a recurrent memory the verify batch is cut into ubatches of equal rows per sequence (split_equal with
// n_keep_tail = n_rs_seq + 1): generating slots whose drafts differ in length are decoded as one graph per slot, each
// reading all weights. With the switch set the shorter slots get padding rows after their draft (at most N per slot),
// so all generating slots have the same number of rows and the step is one graph. A padding row carries no output,
// is never sampled or accepted, and leaves with the rejected draft tail in the seq_rm after the verification (the
// rollback stays inside the recurrent snapshots: rows per slot <= n_rs_seq + 1). Token selection is untouched; only
// the batch shape changes. LLAMA_SRV_EQ_ROWS_OUT=1 (debug) gives the padding rows an output row as well.
enum srv_eq_stat {
    SRV_EQ_STEPS = 0,   // steps with two or more generating slots
    SRV_EQ_EQUAL,       //   rows already equal
    SRV_EQ_PADDED,      //   padded to equal rows
    SRV_EQ_PAD_ROWS,    //     padding rows added
    SRV_EQ_NO_DRAFT,    //   not padded: a slot has no draft this step
    SRV_EQ_KIND,        //   a slot that cannot take padding (replayed draft, embedding / audio input)
    SRV_EQ_READING,     //   another slot is reading a prompt
    SRV_EQ_LONG,        //   longest draft > n_rs_seq (or the memory has no snapshot rollback)
    SRV_EQ_CAP,         //   a slot would need more than N padding rows
    SRV_EQ_CTX,         //   no room left in a slot's context
    SRV_EQ_OFF,         //   LLAMA_SRV_EQ_ROWS_STATS only
    SRV_EQ_COUNT
};
static int64_t g_srv_eq[SRV_EQ_COUNT] = {};
static int srv_eq_rows() {
    static const int n = [] { const char * e = getenv("LLAMA_SRV_EQ_ROWS"); return e ? std::max(0, atoi(e)) : 0; }();
    return n;
}
static bool srv_eq_rows_stats() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_EQ_ROWS_STATS"); return e != nullptr && atoi(e) != 0; }();
    return on || srv_eq_rows() > 0;
}
static bool srv_eq_rows_out() {
    static const bool on = [] { const char * e = getenv("LLAMA_SRV_EQ_ROWS_OUT"); return e != nullptr && atoi(e) != 0; }();
    return on;
}
// LLAMA_SRV_EQ_ROWS_ALIGN=K (unset / 0 / 1 = off): when a step is padded, the rows per slot (1 + draft + padding) are
// rounded up to a multiple of K if the snapshots still cover it (K = 4 keeps each GGML_SYCL_FA_DEC_CHUNK_TPC=4
// attention pass on one conversation)
static int srv_eq_rows_align() {
    static const int n = [] { const char * e = getenv("LLAMA_SRV_EQ_ROWS_ALIGN"); return e ? std::max(0, atoi(e)) : 0; }();
    return n;
}

struct server_slot {
    int id;

    llama_context * ctx_tgt = nullptr;
    llama_context * ctx_dft = nullptr;

    common_memory mem;

    // multimodal
    mtmd_context * mctx = nullptr;
    mtmd::batch_ptr mbatch = nullptr;

    struct tts_ctx {
        mtmd_helper::gen_audio ctx;
        std::vector<float> h_state_prompt; // the first h_state after step_prompt done
        const float * h_state;
        llama_token   sampled;
        int32_t       n_decoded;
        bool          stop;
        bool is_supported() const {
            return ctx.valid();
        }
        void reset() {
            ctx.reset();
            h_state_prompt.clear();
            h_state   = nullptr;
            sampled   = LLAMA_TOKEN_NULL;
            n_decoded = 0;
            stop      = false;
        }
    };
    tts_ctx tts;

    // speculative decoding
    common_speculative * spec;

    llama_tokens spec_draft;

    // draft candidates per token in spec_draft; only draft-simple and draft-mtp fill it
    std::vector<std::vector<llama_token_data>> spec_draft_q;
    // acceptance-adaptive drafting (LLAMA_SPEC_ADAPT)
    float  spec_acc_ema      = -1.0f; // running fraction of draft tokens accepted, < 0 = no data yet
    int    spec_pause        = 0;     // verify steps left without a draft
    size_t spec_last_drafted = 0;     // draft tokens in the step being verified
    size_t spec_adapt_paused_steps = 0;
    int    spec_adapt_fails  = 0;     // failed trials in a row (pause backoff)
    // LLAMA_SPEC_ADAPT=2: measured tokens per second with and without drafts, in windows of verify steps
    int64_t ad_t_last    = 0;
    int64_t ad_n_last    = 0;
    int64_t ad_win_us    = 0;
    int64_t ad_win_tok   = 0;
    int     ad_win_steps = 0;
    int     ad_windows   = 0;
    int     ad_mode      = 1;          // 1 = draft, 0 = no draft
    double  ad_rate[2]   = {0.0, 0.0}; // EMA of tokens per second per mode
    int64_t ad_dr_last   = 0;          // draft tokens / accepted at the last window end
    int64_t ad_ac_last   = 0;
    double  ad_acc       = -1.0;       // acceptance in the last drafted window
    llama_tokens spec_prompt;
    std::vector<int32_t> spec_i_batch;
    common_prompt_checkpoint spec_ckpt;
    bool spec_is_replay = false;
    int32_t spec_n_pad = 0; // LLAMA_SRV_EQ_ROWS: padding rows of this step (set before the batch is filled, then cleared)
    std::mt19937 spec_synth_rng;

    // LLAMA_RS_STRIDE (opt-in, llama_memory_rs_stride_rows > 0): a verify batch longer than n_rs_seq + 1 rows takes no
    // host checkpoint; the recurrent memory keeps a rollback point every few rows of it instead
    bool spec_rs_strided = false;
    // the last spec_replay_n tokens of prompt.tokens are not in the context memory: a rejected long draft was rolled back
    // to the rollback point before them; they are decoded again at the start of the slot's next batch
    int32_t spec_replay_n = 0;
    // per task: verify batches on strided snapshots, their partial rejections, how many of those hit a rollback point,
    // tokens decoded again
    uint64_t n_rs_strided = 0;
    uint64_t n_rs_rollback = 0;
    uint64_t n_rs_rollback_exact = 0;
    uint64_t n_rs_replay_tok = 0;
    // LLAMA_SPEC_COPY_ONLY=N (opt-in, unset / 0 = off): with N or more slots generating, a draft longer than the target's
    // n_rs_seq is allowed only while the slot copies: its last verify was an n-gram draft of at least n_rs_seq tokens,
    // fully accepted. Otherwise the draft is cut to n_rs_seq tokens, so the slot's rows stay within the plain rollback
    // planes (no strided snapshots, no tokens decoded again) and equal to the other slots' MTP rows (one ubatch per step
    // instead of one per slot, see LLAMA_SRV_EQ_ROWS). Token selection is untouched; only the draft length changes.
    bool     spec_copy_run   = false;
    uint64_t n_copy_capped   = 0; // per task: drafts cut to n_rs_seq
    uint64_t n_copy_long     = 0; // per task: steps allowed a long draft because the slot copies
    // LLAMA_SPEC_COPY_STRICT=1 (opt-in, needs LLAMA_SPEC_COPY_ONLY=N; unset / 0 = COPY_ONLY as above): with N or more slots
    // generating, no slot verifies more than n_rs_seq + 1 rows, also not in a copy run: the draft is cut to
    // n_rs_seq - (tokens decoded again in front of it), so every pair step stays on the plain rollback planes (no strided
    // snapshots, no new replay) and can be padded to equal rows. Long drafts resume when fewer than N slots generate.
    // LLAMA_SPEC_COPY_STRICT=2: the same, except in steps where every generating slot is in a copy run (see below).
    uint64_t n_strict_copy   = 0; // per task: copy-run drafts cut (COPY_ONLY alone would have allowed them long)
    uint64_t n_strict_replay = 0; // per task: drafts cut below n_rs_seq because of tokens decoded again

    // LLAMA_SRV_SPEC_GREEDY_FAST: whether the sampler of the current task is greedy-equivalent (and its -inf mask)
    int                  greedy_fast_task = -1;
    bool                 greedy_fast_ok   = false;
    std::vector<uint8_t> greedy_fast_mask;

    // LLAMA_SRV_SPEC_TAPE: the tape is armed for the draft being verified
    bool spec_tape_armed = false;
    // LLAMA_SRV_SPEC_TAPE_DEVCKPT: its checkpoint is on the cards (in mode 1 the host checkpoint is stale)
    bool spec_tape_devsaved = false;

    // LLAMA_SRV_SPEC_TAPE=2: what the tape path gave for the last rejection, compared at the replay that follows
    struct {
        bool                 active = false;
        uint32_t             n_keep = 0;
        std::vector<uint8_t> state;   // recurrent rows after batch row n_keep - 1 (tape rebuild)
        std::vector<float>   logits;  // next-token logits of the tape path (one-token decode of the correction token)
        llama_token          argmax = LLAMA_TOKEN_NULL;
    } spec_tape_chk;

    // LLAMA_HOST_TIMING=1: counters at the start of the generation phase (server loop, library)
    bool    ht_started = false;
    int64_t ht_srv0[SRV_HT_COUNT] = {};
    int64_t ht_lib0[LLAMA_HOST_TIMING_COUNT] = {};
    int64_t ht_dft0[LLAMA_HOST_TIMING_COUNT] = {}; // the draft context's library counters (gen-overlap r2)

    // LLAMA_SAMPLE_PREFILTER=1: sampler row counters at the start of the generation phase (process-wide, so rows of
    // other slots generating at the same time are included)
    int64_t pf0[COMMON_SAMPLER_PF_COUNT] = {};

    void pf_begin() {
        common_sampler_prefilter_counts(pf0, COMMON_SAMPLER_PF_COUNT);
    }

    void eq_print() const {
        if (!srv_eq_rows_stats()) {
            return;
        }
        const int64_t * c = g_srv_eq;
        SLT_INF(*this, "eq-rows (server-wide, LLAMA_SRV_EQ_ROWS=%d): steps with 2+ generating slots %lld | rows equal %lld | padded %lld (padding rows %lld) | "
                "not padded: no draft %lld, slot kind %lld, a slot reads a prompt %lld, draft > n_rs_seq %lld, pad cap %lld, context %lld, switch off %lld\n",
                srv_eq_rows(), (long long) c[SRV_EQ_STEPS], (long long) c[SRV_EQ_EQUAL], (long long) c[SRV_EQ_PADDED], (long long) c[SRV_EQ_PAD_ROWS],
                (long long) c[SRV_EQ_NO_DRAFT], (long long) c[SRV_EQ_KIND], (long long) c[SRV_EQ_READING], (long long) c[SRV_EQ_LONG],
                (long long) c[SRV_EQ_CAP], (long long) c[SRV_EQ_CTX], (long long) c[SRV_EQ_OFF]);
    }

    void pf_print() const {
        int64_t c[COMMON_SAMPLER_PF_COUNT] = {};
        if (!common_sampler_prefilter_counts(c, COMMON_SAMPLER_PF_COUNT)) {
            return;
        }
        const auto d = [&](common_sampler_pf_field f) { return (long long) (c[f] - pf0[f]); };
        SLT_INF(*this, "sample prefilter rows: %lld sampled, %lld prefiltered (grammar live %lld, lazy grammar waiting %lld) | "
                "full: sampler params %lld, grammar first %lld, budget forcing %lld, fallback %lld, other %lld | "
                "grammar resamples after prefilter %lld, after full %lld | device lists used %lld, not used %lld "
                "(server-wide, target + draft)\n",
                d(COMMON_SAMPLER_PF_ROWS), d(COMMON_SAMPLER_PF_DONE), d(COMMON_SAMPLER_PF_DONE_GRAMMAR_LIVE),
                d(COMMON_SAMPLER_PF_DONE_GRAMMAR_WAIT), d(COMMON_SAMPLER_PF_OFF_SAMPLER), d(COMMON_SAMPLER_PF_OFF_GRAMMAR_FIRST),
                d(COMMON_SAMPLER_PF_OFF_FORCING), d(COMMON_SAMPLER_PF_FALLBACK), d(COMMON_SAMPLER_PF_OTHER),
                d(COMMON_SAMPLER_PF_RESAMPLE_AFTER_PF), d(COMMON_SAMPLER_PF_RESAMPLE_OTHER),
                d(COMMON_SAMPLER_PF_DONE_DEV), d(COMMON_SAMPLER_PF_DEV_FALLBACK));
    }

    void ht_begin() {
        if (!srv_ht_on()) {
            return;
        }
        std::copy(std::begin(g_srv_ht), std::end(g_srv_ht), std::begin(ht_srv0));
        if (!llama_host_timing_get(ctx_tgt, ht_lib0, LLAMA_HOST_TIMING_COUNT)) {
            std::fill(std::begin(ht_lib0), std::end(ht_lib0), 0);
        }
        if (ctx_dft == nullptr || !llama_host_timing_get(ctx_dft, ht_dft0, LLAMA_HOST_TIMING_COUNT)) {
            std::fill(std::begin(ht_dft0), std::end(ht_dft0), 0);
        }
        ht_started = true;
    }

    void ht_print() const {
        if (!srv_ht_on() || !ht_started) {
            return;
        }
        int64_t lib[LLAMA_HOST_TIMING_COUNT] = {};
        if (!llama_host_timing_get(ctx_tgt, lib, LLAMA_HOST_TIMING_COUNT)) {
            return;
        }
        const auto s = [&](srv_ht_field f) { return (double) (g_srv_ht[f] - ht_srv0[f]); };
        const auto l = [&](llama_host_timing_field f) { return (double) (lib[f] - ht_lib0[f]); };
        const double ms = 1e-3;
        const double mib = 1.0/(1024.0*1024.0);

        SLT_INF(*this, "host-timing srv (ms): gen %.1f | draft %.1f, ckpt-save %.1f (%.0f x %.1f MiB), decode-call %.1f, sync %.1f, "
                "spec-process %.1f, sample %.1f, restore %.1f (%.0f x %.1f MiB), seq_rm %.1f, spec-accept %.1f | "
                "verify steps %.0f, restores %.0f (rejected %.0f, within n_rs_seq %.0f, avoided %.0f), replay tokens %.0f | "
                "tape %.1f ms: armed %.0f, rebuilt %.0f, fallbacks unsup %.0f alloc %.0f long %.0f rows %.0f cell %.0f graph %.0f, "
                "checks %.0f (not bitwise %.0f, token differs %.0f) | device checkpoints %.0f (refused %.0f, restored %.0f, "
                "check not bitwise %.0f) | greedy rows fast %.0f, slow %.0f | "
                "ids rows %.0f, checked %.0f (token differs %.0f) | stagger: own steps %.0f, wait %.1f ms, "
                "shared iterations %.0f (prompt %.0f, kind %.0f, one slot %.0f, mtp %.0f), drained %.0f, "
                "whole-queue waits with another step in flight %.0f (in calls of %.1f ms), held back by depth %.0f | "
                "decode-call with another step in flight %.1f ms: own-sync %.1f, event-seq %.1f, event-queue %.1f, queue %.1f, "
                "drain %.1f, free %.1f | decode-call alone %.1f ms | shared-path decode-call %.1f ms (own-sync %.1f) | "
                "tape rebuild parts: split %.0f, parts %.0f, segments %.0f\n",
                stats.t_gen_ms(),
                s(SRV_HT_DRAFT)*ms, s(SRV_HT_CKPT_SAVE)*ms,
                s(SRV_HT_N_CKPT_SAVE), s(SRV_HT_N_CKPT_SAVE) > 0 ? s(SRV_HT_CKPT_SAVE_BYTES)*mib/s(SRV_HT_N_CKPT_SAVE) : 0.0,
                s(SRV_HT_DECODE)*ms, s(SRV_HT_SYNC)*ms, s(SRV_HT_SPEC_PROCESS)*ms, s(SRV_HT_SAMPLE)*ms,
                s(SRV_HT_RESTORE)*ms, s(SRV_HT_N_RESTORE), s(SRV_HT_N_RESTORE) > 0 ? s(SRV_HT_RESTORE_BYTES)*mib/s(SRV_HT_N_RESTORE) : 0.0,
                s(SRV_HT_SEQ_RM)*ms, s(SRV_HT_SPEC_ACCEPT)*ms,
                s(SRV_HT_N_VERIFY), s(SRV_HT_N_RESTORE), s(SRV_HT_N_ROLLBACK), s(SRV_HT_N_RESTORE_RS), s(SRV_HT_N_RS_TAIL),
                s(SRV_HT_N_REPLAY_TOK),
                s(SRV_HT_TAPE)*ms, s(SRV_HT_N_TAPE_ARMED), s(SRV_HT_N_TAPE),
                s(SRV_HT_N_TAPE_FB_UNSUP), s(SRV_HT_N_TAPE_FB_ALLOC), s(SRV_HT_N_TAPE_FB_LONG), s(SRV_HT_N_TAPE_FB_ROWS),
                s(SRV_HT_N_TAPE_FB_CELL), s(SRV_HT_N_TAPE_FB_GRAPH),
                s(SRV_HT_N_TAPE_CHECK), s(SRV_HT_N_TAPE_CHECK_BAD), s(SRV_HT_N_TAPE_CHECK_TOKDIFF),
                s(SRV_HT_N_DEVCKPT), s(SRV_HT_N_DEVCKPT_FB), s(SRV_HT_N_DEVCKPT_RESTORE), s(SRV_HT_N_DEVCKPT_CHECK_BAD),
                s(SRV_HT_N_FAST_ROWS), s(SRV_HT_N_SLOW_ROWS),
                s(SRV_HT_N_IDS_ROWS), s(SRV_HT_N_IDS_CHECK), s(SRV_HT_N_IDS_TOKDIFF),
                s(SRV_HT_N_STG_QUEUED), s(SRV_HT_STG_WAIT)*ms, s(SRV_HT_N_STG_SHARED), s(SRV_HT_N_STG_FB_PROMPT),
                s(SRV_HT_N_STG_FB_KIND), s(SRV_HT_N_STG_FB_ONE), s(SRV_HT_N_STG_FB_MTP), s(SRV_HT_N_STG_DRAIN),
                s(SRV_HT_N_STG_COUPLED), s(SRV_HT_STG_COUPLED_US)*ms, s(SRV_HT_N_STG_DEPTH),
                s(SRV_HT_STG_DEC_BUSY_US)*ms, s(SRV_HT_STG_DEC_OWN_US)*ms, s(SRV_HT_STG_DEC_EVSEQ_US)*ms,
                s(SRV_HT_STG_DEC_EVQ_US)*ms, s(SRV_HT_STG_DEC_QUEUE_US)*ms, s(SRV_HT_STG_DEC_DRAIN_US)*ms,
                s(SRV_HT_STG_DEC_FREE_US)*ms, s(SRV_HT_STG_DEC_ALONE_US)*ms, s(SRV_HT_STG_SH_DEC_US)*ms,
                s(SRV_HT_STG_SH_DEC_OWN_US)*ms,
                s(SRV_HT_N_TAPE_SPLIT), s(SRV_HT_N_TAPE_PARTS), s(SRV_HT_N_TAPE_SEGS));
        if (srv_stagger_mtp()) {
            // stagger-chain (LLAMA_SRV_STAGGER_MTP): the chained MTP drafts of staggered steps and the reasons MTP slots
            // stayed on the shared batch (sub-counts of the stagger line's "mtp", plus two reasons of their own)
            SLT_INF(*this, "host-timing stagger-mtp: chained steps %.0f (ended early %.0f), unchained MTP steps %.0f | "
                    "chain read-back wait %.1f ms with another step in flight + %.1f ms alone | "
                    "shared iterations: early ends %.0f, too few slots %.0f, next to n-gram slots %.0f\n",
                    s(SRV_HT_N_STG_MTP_STEPS), s(SRV_HT_N_STG_MTP_EARLY), s(SRV_HT_N_STG_MTP_UNCHAINED),
                    s(SRV_HT_STG_MTP_WAIT_BUSY_US)*ms, s(SRV_HT_STG_MTP_WAIT_ALONE_US)*ms,
                    s(SRV_HT_N_STG_FB_MTP_EARLY), s(SRV_HT_N_STG_FB_MTP_FEW), s(SRV_HT_N_STG_FB_MTP_MIXED));
        }
        if (srv_stg_host_logits() > 0) {
            // stagger-temp (LLAMA_SRV_STG_HOST_LOGITS): steps queued with the logits copied to the host with the decode
            SLT_INF(*this, "host-timing stagger-host-logits: steps %.0f, rows %.0f (library: rows copied %.0f) | "
                    "ids rows fetched later %.0f (%.1f ms)\n",
                    s(SRV_HT_N_STG_HOST_STEPS), s(SRV_HT_N_STG_HOST_ROWS), l(LLAMA_HOST_TIMING_N_HOST_ROWS),
                    l(LLAMA_HOST_TIMING_N_IDS_FETCH), l(LLAMA_HOST_TIMING_IDS_FETCH)*ms);
        }
        if (srv_stagger_prob()) {
            // prose-combo (LLAMA_SRV_STAGGER_PROB): staggered steps of sampled slots, their step-by-step draft
            SLT_INF(*this, "host-timing stagger-prob: sampled steps %.0f (+ %.0f replays), draft tokens %.0f | draft (pre_decode "
                    "without checkpoint) %.1f ms with another step in flight + %.1f ms alone | shared iterations for a sampled slot "
                    "that could not be staggered %.0f\n",
                    s(SRV_HT_N_STG_PROB_STEPS), s(SRV_HT_N_STG_PROB_REPLAY), s(SRV_HT_N_STG_PROB_DRAFT),
                    s(SRV_HT_STG_PROB_PRE_BUSY_US)*ms, s(SRV_HT_STG_PROB_PRE_ALONE_US)*ms, s(SRV_HT_N_STG_FB_PROB));
        }
        if (srv_stagger2()) {
            // LLAMA_SRV_STAGGER2 (B70-C29): per lane decode, where the server thread waits (server-wide counters)
            const double nq = s(SRV_HT_N_STG_QUEUED);
            SLT_INF(*this, "host-timing stagger2: lane decodes %.0f, rows %.0f (%.2f per lane decode) | in flight at queue "
                    "1: %.0f, 2: %.0f, 3+: %.0f (depth %d) | per lane decode: pre_decode %.2f ms (chain read-back wait %.2f), "
                    "collect wait %.2f ms (%.2f with another step in flight), decode-call %.2f ms | host checkpoints in "
                    "staggered steps %.0f (%.1f ms) | shared iterations: host checkpoint %.0f, max-gen %.0f (limit %d)\n",
                    nq, s(SRV_HT_N_STG2_ROWS), nq > 0 ? s(SRV_HT_N_STG2_ROWS)/nq : 0.0,
                    s(SRV_HT_N_STG2_INFL1), s(SRV_HT_N_STG2_INFL2), s(SRV_HT_N_STG2_INFL3), srv_stagger_depth(),
                    nq > 0 ? s(SRV_HT_STG2_PRE_US)*ms/nq : 0.0,
                    nq > 0 ? (s(SRV_HT_STG_MTP_WAIT_BUSY_US) + s(SRV_HT_STG_MTP_WAIT_ALONE_US))*ms/nq : 0.0,
                    nq > 0 ? s(SRV_HT_STG_WAIT)*ms/nq : 0.0, nq > 0 ? s(SRV_HT_STG2_WAIT_BUSY_US)*ms/nq : 0.0,
                    nq > 0 ? (s(SRV_HT_STG_DEC_BUSY_US) + s(SRV_HT_STG_DEC_ALONE_US))*ms/nq : 0.0,
                    s(SRV_HT_N_STG2_CKPT), s(SRV_HT_STG2_CKPT_US)*ms,
                    s(SRV_HT_N_STG2_FB_CKPT), s(SRV_HT_N_STG2_FB_MAXGEN), srv_stagger2_max_gen());
        }
        if (ctx_dft != nullptr) {
            int64_t dl[LLAMA_HOST_TIMING_COUNT] = {};
            if (llama_host_timing_get(ctx_dft, dl, LLAMA_HOST_TIMING_COUNT)) {
                const auto d = [&](llama_host_timing_field f) { return (double) (dl[f] - ht_dft0[f]); };
                SLT_INF(*this, "host-timing dft (ms): decode %.1f (build %.1f in %.0f of %.0f ubatches, compute %.1f, output %.1f), "
                        "sync outside decode %.1f | decodes %.0f, tokens %.0f (draft context: catch-up + drafts, server-wide)\n",
                        d(LLAMA_HOST_TIMING_DECODE)*ms, d(LLAMA_HOST_TIMING_BUILD)*ms, d(LLAMA_HOST_TIMING_N_BUILD),
                        d(LLAMA_HOST_TIMING_N_UBATCH), d(LLAMA_HOST_TIMING_COMPUTE)*ms, d(LLAMA_HOST_TIMING_OUTPUT)*ms,
                        d(LLAMA_HOST_TIMING_SYNC)*ms, d(LLAMA_HOST_TIMING_N_DECODE), d(LLAMA_HOST_TIMING_N_TOKENS));
            }
        }
        SLT_INF(*this, "host-timing lib (ms): decode %.1f = prep %.1f + build %.1f (%.0f of %.0f ubatches) + inputs %.1f + compute %.1f "
                "+ output %.1f (+ rest); sync outside decode %.1f | decodes %.0f, tokens %.0f, outputs %.0f "
                "(server-wide: while other slots generate, their work is included)\n",
                l(LLAMA_HOST_TIMING_DECODE)*ms, l(LLAMA_HOST_TIMING_PREP)*ms, l(LLAMA_HOST_TIMING_BUILD)*ms,
                l(LLAMA_HOST_TIMING_N_BUILD), l(LLAMA_HOST_TIMING_N_UBATCH),
                l(LLAMA_HOST_TIMING_INPUTS)*ms, l(LLAMA_HOST_TIMING_COMPUTE)*ms, l(LLAMA_HOST_TIMING_OUTPUT)*ms,
                l(LLAMA_HOST_TIMING_SYNC)*ms,
                l(LLAMA_HOST_TIMING_N_DECODE), l(LLAMA_HOST_TIMING_N_TOKENS), l(LLAMA_HOST_TIMING_N_OUTPUTS));
        SLT_INF(*this, "host-timing logits: read back %.1f MiB (%.1f MiB per verify step), rows used %.0f of %.0f | "
                "sync split at the read-back marker: compute %.1f ms + copy tail %.1f ms | "
                "ids: rows kept on the card %.0f, fetched later %.0f (%.1f ms), self-check rows %.0f (code differs %.0f)\n",
                l(LLAMA_HOST_TIMING_LOGITS_BYTES)*mib,
                s(SRV_HT_N_VERIFY) > 0 ? l(LLAMA_HOST_TIMING_LOGITS_BYTES)*mib/s(SRV_HT_N_VERIFY) : 0.0,
                l(LLAMA_HOST_TIMING_N_ROWS_USED), l(LLAMA_HOST_TIMING_N_OUTPUTS),
                l(LLAMA_HOST_TIMING_SYNC_COMPUTE)*ms, l(LLAMA_HOST_TIMING_SYNC_COPY)*ms,
                l(LLAMA_HOST_TIMING_N_IDS_ROWS), l(LLAMA_HOST_TIMING_N_IDS_FETCH), l(LLAMA_HOST_TIMING_IDS_FETCH)*ms,
                l(LLAMA_HOST_TIMING_N_IDS_CHECK), l(LLAMA_HOST_TIMING_N_IDS_CHECK_BAD));
    }

    // TODO: move members that belong to the task (such as `generated`, `has_new_line`) to task_results_state
    //       see https://github.com/ggml-org/llama.cpp/pull/18283#issuecomment-3710175837
    std::unique_ptr<const server_task> task;
    std::unique_ptr<const server_task> task_prev; // used for debugging

    // used to determine the slot that has been used the longest
    int64_t t_last_used = -1;

    // generation props
    int32_t n_ctx   = 0;  // context size per slot
    int32_t n_keep  = 0;
    int32_t i_batch = -1;

    // LLAMA_SRV_STAGGER: this slot's step is queued on its lane and not collected yet; its rendered batch is kept here
    bool         stg_inflight = false;
    int64_t      stg_turn     = 0; // r4: sequence number of this slot's last collect (lower = waited longer)
    double       stg_chain_early = 0.0; // stagger-chain: moving share of this slot's staggered chains that ended early
    int          stg_chain_task  = -1;  //   task the share belongs to (a new task starts at 0)
    bool         stg2_host_ckpt  = false; // LLAMA_SRV_STAGGER2: this slot's last drafted step took a host checkpoint
    int          stg2_ckpt_task  = -1;    //   task the flag belongs to (a new task starts with false)
    server_batch stg_batch;
    std::function<void(server_slot &)> stg_on_release; // collects the step in flight before the slot is released

    // effective generation limit for the current task, -1 means unlimited
    int32_t n_predict_max = -1;

    size_t last_nl_pos = 0;

    common_chat_input generated;
    std::string  debug_generated_text;
    llama_tokens generated_tokens;
    size_t n_sent_text = 0; // number of sent text character (i.e. handle partial UTF-8 on streaming)

    std::vector<completion_token_output> generated_token_probs;

    bool has_next_token = true;
    bool has_new_line   = false;
    bool truncated      = false;

    stop_type stop;

    std::string stopping_word;

    // state
    slot_state state = SLOT_STATE_IDLE;

    server_prompt prompt;

    bool prompt_save(server_prompt_cache & prompt_cache) const {
        if (prompt.tokens.size() == 0) {
            return false;
        }

        const int64_t t_start = ggml_time_us();

        const size_t cur_size_tgt =           llama_state_seq_get_size_ext(ctx_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t cur_size_dft = ctx_dft ? llama_state_seq_get_size_ext(ctx_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;

        const size_t cur_size = cur_size_tgt + cur_size_dft;

        SRV_TRC(" - saving prompt with length %d, total state size = %.3f MiB (draft: %.3f MiB)\n",
                (int) prompt.tokens.size(), cur_size / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0));

        auto * cur = prompt_cache.alloc(prompt, cur_size_tgt, cur_size_dft);
        if (cur == nullptr) {
            return false;
        }

        const size_t n_tgt = llama_state_seq_get_data_ext(ctx_tgt, cur->data.main.data(), cur_size_tgt, id, LLAMA_STATE_SEQ_FLAGS_NONE);
        const size_t n_dft = ctx_dft ? llama_state_seq_get_data_ext(ctx_dft, cur->data.drft.data(), cur_size_dft, id, LLAMA_STATE_SEQ_FLAGS_NONE) : 0;
        if (n_tgt != cur_size_tgt || n_dft != cur_size_dft) {
            SLT_ERR(*this, "%s", "failed to save complete prompt state\n");
            prompt_cache.states.pop_back();
            return false;
        }

        SLT_TRC(*this, "prompt cache save took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
        if (srv_cache_log_on()) {
            size_t n_ckpt = 0;
            for (const auto & ck : cur->prompt.checkpoints) {
                n_ckpt += ck->size();
            }
            SLT_INF(*this, "parked %d tokens in the host cache: state %.1f MiB (draft %.1f) + %zu checkpoints %.1f MiB, %.2f ms; cache now %zu prompts, %.1f MiB\n",
                    (int) prompt.tokens.size(), cur_size_tgt / (1024.0 * 1024.0), cur_size_dft / (1024.0 * 1024.0),
                    cur->prompt.checkpoints.size(), n_ckpt / (1024.0 * 1024.0), (ggml_time_us() - t_start) / 1000.0,
                    prompt_cache.states.size(), prompt_cache.size() / (1024.0 * 1024.0));
        }

        return true;
    }

    bool prompt_load(server_prompt_cache & prompt_cache, const server_tokens & tokens, const std::vector<common_adapter_lora_info> & lora_new) {
        bool res = prompt_cache.load(prompt, tokens, lora_new, ctx_tgt, ctx_dft, id);
        if (!res) {
            SLT_WRN(*this, "%s", "failed to load prompt from cache\n");
        }

        return res;
    }

    void prompt_clear() {
        SLT_TRC(*this, "clearing prompt with %zu tokens\n", prompt.tokens.size());

        mem.seq_rm(id, -1, -1);

        prompt.clear();
    }

    std::vector<common_adapter_lora_info> lora;
    int32_t alora_invocation_start = -1;

    // sampling
    json json_schema;

    common_sampler_ptr smpl;

    llama_token sampled; // in speculative mode, this is the last accepted token

    // for TTS models, this is the embd generated from prev step, decode this to generate next hidden state
    // corresponding to one token position (size = n_embd)
    // for realtime transcription, these are the rows from the last audio stream step (size = n_rows * n_embd)
    std::vector<float> inp_embd;

    // realtime transcription, see SERVER_TASK_TYPE_TRANSCRIBE_RT
    mtmd::audio_stream_ptr audio_stream;
    bool audio_wait = false; // the stream needs more audio before it can produce rows
    std::deque<int64_t> audio_commit_rows; // end row of each non-final commit not yet completed

    // realtime conversation, see SERVER_TASK_TYPE_REALTIME
    std::unique_ptr<server_realtime_slot> rt;

    server_slot_stats stats;

    // accepted tokens per draft position
    // not in server_slot_stats to avoid copying to every task result
    std::vector<uint64_t> n_accepted_per_pos;

    std::function<void(int /* id_slot */)>   callback_on_release;
    std::function<void()>                    callback_on_stats; // LLAMA_SRV_MALLOC_STATS only, main loop thread
    std::function<void(const server_slot &)> callback_on_reset; // called before reset()

    // this is for printing timings with slot progress, not part of metrics
    int64_t t_print_last = 0;
    int32_t n_gen_last = 0;

    void reset() {
        SLT_DBG(*this, "%s", "\n");

        spec_is_replay = false;

        if (spec_replay_n > 0) {
            common_speculative_set_replay(spec, id, 0);
        }
        spec_rs_strided = false;
        spec_replay_n   = 0;
        n_rs_strided = n_rs_rollback = n_rs_rollback_exact = n_rs_replay_tok = 0;
        spec_copy_run = false;
        n_copy_capped = n_copy_long = 0;
        n_strict_copy = n_strict_replay = 0;

        if (spec_tape_armed) {
            llama_spec_tape_disarm(ctx_tgt, id);
            spec_tape_armed = false;
        }
        spec_tape_devsaved   = false;
        spec_tape_chk.active = false;

        last_nl_pos    = 0;
        generated      = {};
        has_new_line   = false;
        truncated      = false;
        stop           = STOP_TYPE_NONE;
        stopping_word  = "";
        n_sent_text    = 0;

        if (can_speculate()) {
            spec_draft.clear();
            spec_draft_q.clear(); // probabilistic drafting: q of the last draft belongs to it
            spec_i_batch.clear();
            spec_ckpt.clear();
        }
        generated_tokens.clear();
        generated_token_probs.clear();
        json_schema = json();

        task_prev = std::move(task);
        task.reset();

        // note: callback_on_reset() must have run before this, see release()
        stats = {};
        n_accepted_per_pos.clear();

        n_predict_max = -1;

        llama_set_sampler(ctx_tgt, id, nullptr);

        // clear alora start
        alora_invocation_start = -1;

        // clear multimodal state
        mbatch.reset();

        tts.reset();

        audio_stream.reset();
        audio_wait = false;
        audio_commit_rows.clear();
        inp_embd.clear();
        rt.reset();
    }

    void init_sampler() const {
        common_sampler_reset(smpl.get());

        if (!task->need_sampling()) {
            return;
        }

        const int64_t t_start = ggml_time_us();

        int n_text = 0;

        for (int i = 0; i < (int) prompt.tokens.size(); i++) {
            const llama_token id = prompt.tokens[i];

            if (id != LLAMA_TOKEN_NULL) {
                common_sampler_accept(smpl.get(), id, false);
                n_text++;
            }
        }

        SLT_TRC(*this, "init sampler, took %0.2f ms, tokens: text = %d, total = %d\n",
                (ggml_time_us() - t_start) / 1000.0, n_text, (int) prompt.tokens.size());
    }

    bool need_embd() const {
        GGML_ASSERT(task);
        return task->need_embd();
    }

    bool can_split() const {
        GGML_ASSERT(task);
        // a decision over a non-causal context reads the whole prompt in one batch
        if (task->type == SERVER_TASK_TYPE_DECISION && !llama_get_causal_attn(ctx_tgt)) {
            return false;
        }
        // MTP supports splitting - uses task->need_embd() not need_embd()
        if (!task->need_embd()) {
            return true;
        }
        // if the context does not have a memory module then all embeddings have to be computed within a single ubatch
        if (!llama_get_memory(ctx_tgt)) {
            return false;
        }
        // context can be chunked/split if the pooling type is LAST
        const auto pooling = llama_pooling_type(ctx_tgt);
        if (pooling == LLAMA_POOLING_TYPE_LAST) {
            return true;
        }
        // causal rerankers read the last token and have a KV cache, so they can also be chunked/split.
        if (pooling == LLAMA_POOLING_TYPE_RANK && llama_get_causal_attn(ctx_tgt)) {
            return true;
        }
        // a decision task reads its outputs from the last batch
        if (task->type == SERVER_TASK_TYPE_DECISION) {
            return true;
        }
        return false;
    }

    // set the span and attn scope of the last entry from prompt token i
    void set_batch_decision(server_batch & batch, int32_t i) const {
        const auto & decision = task->decision;
        if (!decision.span.empty() && decision.span[i] != 0) {
            batch.set_span(batch.size() - 1, decision.span[i], decision.span_types[decision.span[i] - 1]);
        }
        if (!decision.attn_scope.empty()) {
            batch.set_attn_scope(batch.size() - 1, decision.attn_scope[i]);
        }
    }

    bool can_batch_with(server_slot & other_slot) const {
        GGML_ASSERT(task);

        // a joint decision head reads the whole batch
        if (!task->decision.span.empty() || !other_slot.task->decision.span.empty()) {
            return false;
        }

        // lfm3 d1 has no memory, its prompt is read as one flat ubatch and the short convs would mix the sequences
        // TODO: batch them along the sequence dimension, this needs ubatches of sequences with unequal lengths
        if (task->decision.no_batching || other_slot.task->decision.no_batching) {
            return false;
        }

        return task->type == other_slot.task->type
            && inp_embd.size() == other_slot.inp_embd.size()
            && are_lora_equal(lora, other_slot.lora);
    }

    // returns -1 if the generation is limitless
    int32_t n_remaining() const {
        return n_predict_max == -1 ? -1 : n_predict_max - (int32_t) stats.n_gen;
    }

    bool has_budget() const {
        return n_predict_max == -1 || n_remaining() > 0;
    }

    bool is_processing() const {
        return state != SLOT_STATE_IDLE;
    }

    bool can_speculate() const {
        return !!spec;
    }

    // LLAMA_SRV_SPEC_GREEDY_FAST: whether the verify rows of the current task take the greedy fast path (a greedy-equivalent
    // sampler, see common_sampler_greedy_equivalent). Decided once per task and cached; the verify site and, with
    // LLAMA_SRV_STG_HOST_LOGITS, the queue site of a staggered step both ask here, so they always agree
    bool greedy_fast_on() {
        // LLAMA_SRV_SPEC_IDS_ONLY=1|2 implies it (the device codes are only used on this path)
        static const bool greedy_fast = [] { const char * e = getenv("LLAMA_SRV_SPEC_GREEDY_FAST"); return (e != nullptr && atoi(e) != 0) || srv_spec_ids_mode() != 0; }();
        if (greedy_fast && greedy_fast_task != task->id) {
            greedy_fast_task = task->id;
            std::string blocker;
            greedy_fast_ok   = common_sampler_greedy_equivalent(smpl.get(),
                    llama_model_get_vocab(llama_get_model(ctx_tgt)), greedy_fast_mask, &blocker);
            if (greedy_fast_ok) {
                SLT_INF(*this, "%s", "greedy fast path: on (greedy-equivalent sampler; grammar / reasoning budget checked per row)\n");
            } else {
                SLT_INF(*this, "greedy fast path: off (first blocking sampler: %s)\n", blocker.c_str());
            }
        }
        return greedy_fast && greedy_fast_ok;
    }

    // at temp 0 both p and q are point masses, so rejection is the same as sample-and-match
    bool use_spec_rejection() const {
        return task && task->params.sampling.temp > 0.0f;
    }

    void add_token(const completion_token_output & token) {
        if (!is_processing()) {
            SLT_WRN(*this, "%s", "slot is not processing\n");
            return;
        }

        generated_token_probs.push_back(token);
    }

    int get_n_draft_max() const {
        GGML_ASSERT(task);

        if (!can_speculate()) {
            return 0;
        }

        // determine the max draft that fits the current slot state
        // note: slot.prompt is not yet expanded with the `id` token sampled above
        //       also, need to leave space for 1 extra token to allow context shifts
        int n_draft_max = n_ctx - prompt.n_tokens() - 2;

        if (n_remaining() > 0) {
            n_draft_max = std::min(n_draft_max, n_remaining() - 1);
        }

        SLT_DBG(*this, "max possible draft: %d\n", n_draft_max);

        return n_draft_max;
    }

    // add sampled token of this slot to the batch, optionally add the speculative draft tokens if any
    void handle_last_sampled_token(server_batch & batch) {
        bool add_ok = true;
        // LLAMA_RS_STRIDE: tokens accepted from a long draft whose rollback point lies before them are decoded again
        // first (no output rows: they are already in prompt.tokens and were sent to the client)
        if (spec_replay_n > 0) {
            const int32_t n_all = prompt.n_tokens();
            GGML_ASSERT(spec_replay_n <= n_all);
            llama_pos p = prompt.tokens.pos_next() - spec_replay_n;
            for (int32_t i = n_all - spec_replay_n; i < n_all; i++) {
                add_ok &= batch.add(id, prompt.tokens[i], p++, false, false);
            }
            spec_replay_n = 0;
        }
        // the audio stream has no token before the first step, track the position with a dummy token
        const llama_token tok_track = sampled == LLAMA_TOKEN_NULL ? 0 : sampled;
        if (spec_draft.empty()) {
            // no speculative decoding
            i_batch = batch.size();

            if (!inp_embd.empty()) {
                const int32_t n_rows = (int32_t) inp_embd.size() / batch.n_embd;
                GGML_ASSERT((int32_t) inp_embd.size() == n_rows * batch.n_embd);
                i_batch = batch.size() + n_rows - 1;
                for (int32_t i = 0; i < n_rows; i++) {
                    // text embeddings broadcast the same position across the M-RoPE sections
                    const llama_pos p = prompt.tokens.pos_next();
                    const llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, 0 };
                    add_ok &= batch.add_embd(id, inp_embd.data() + (size_t) i * batch.n_embd, pos, i == n_rows - 1, false);
                    if (i < n_rows - 1) {
                        prompt.tokens.push_back(tok_track);
                    }
                }
                if (audio_stream) {
                    inp_embd.clear(); // rows are consumed, the next step produces new ones
                }
            } else {
                add_ok &= batch.add(id, sampled, prompt.tokens.pos_next(), true, false);
            }

            SLT_DBG(*this, "slot decode token, id=%d, n_ctx = %d, n_tokens = %d, truncated = %d\n",
                    sampled, n_ctx, prompt.n_tokens(), truncated);
        } else {
            SLT_DBG(*this, "generate_draft: id=%d, #tokens=%zu, #draft=%zu, pos_next=%d\n",
                    sampled, prompt.tokens.size(), spec_draft.size(), prompt.tokens.pos_next());

            GGML_ASSERT(spec_i_batch.empty());

            spec_i_batch.push_back(batch.size());
            for (size_t i = 0; i < spec_draft.size(); i++) {
                spec_i_batch.push_back(batch.size() + i + 1);
            }

            auto pos0 = prompt.tokens.pos_next();

            add_ok &= batch.add(id, sampled, pos0++, true, false);
            for (auto token : spec_draft) {
                add_ok &= batch.add(this->id, token, pos0++, true, false);
            }
            // LLAMA_SRV_EQ_ROWS: padding rows (the last draft token again). Not in spec_i_batch and not in prompt.tokens:
            // nothing reads their logits and the seq_rm after the verification removes their cells
            for (int32_t i = 0; i < spec_n_pad; i++) {
                add_ok &= batch.add(this->id, spec_draft.back(), pos0++, srv_eq_rows_out(), false);
            }
            spec_n_pad = 0;
        }

        GGML_ASSERT(add_ok && "batch must be large enough to hold the sampled and draft tokens");

        prompt.tokens.push_back(tok_track);
        prompt.tokens.insert(spec_draft);
    }

    void release() {
        if (stg_inflight && stg_on_release) {
            // LLAMA_SRV_STAGGER: finish the step in flight first (accept, rollback), so that the cache and the prompt
            // cache see a consistent state; it may release the slot itself
            stg_on_release(*this);
        }
        if (is_processing()) {
            GGML_ASSERT(task);

            // LLAMA_RS_STRIDE: accepted tokens still waiting to be decoded again are not in the target's memory, so the
            // kept prompt must end before them (the next request of the conversation reads them as prompt tokens);
            // the draft context, which kept them, is cut at the same position
            if (spec_replay_n > 0) {
                prompt.tokens.keep_first(prompt.n_tokens() - spec_replay_n);
                spec_replay_n = 0;
                // eldfix1: the MTP head must not skip rows of the next request's first batch
                common_speculative_set_replay(spec, id, 0);
                if (ctx_dft) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), id, prompt.tokens.pos_next(), -1);
                }
            }

            SLT_INF(*this, "stop processing: n_tokens = %d, truncated = %d\n", prompt.n_tokens(), truncated);

            t_last_used = ggml_time_us();

            state = SLOT_STATE_IDLE;

            // do not keep context of the child slots - the parent's context is enough
            // nor of the stateless slots - no task ever reuses it
            if (task->is_child() || task->is_stateless() || audio_stream || task->type == SERVER_TASK_TYPE_REALTIME) {
                prompt_clear();
            }

            // mtmd_helper always re-eval the whole prompt
            if (task->type == SERVER_TASK_TYPE_TTS) {
                prompt_clear();
            }

            callback_on_reset(*this);

            reset();

            if (server_malloc_diag_on_release() && callback_on_stats) {
                callback_on_stats();
            }

            callback_on_release(id);
        }
    }

    size_t find_stopping_strings(const std::string & text, const size_t last_token_size, bool is_full_stop) {
        GGML_ASSERT(task);

        size_t stop_pos = std::string::npos;

        for (const std::string & word : task->params.antiprompt) {
            if (word.empty()) {
                continue;
            }

            size_t pos;

            if (is_full_stop) {
                const size_t tmp      = word.size() + last_token_size;
                const size_t from_pos = text.size() > tmp ? text.size() - tmp : 0;

                pos = text.find(word, from_pos);
            } else {
                // otherwise, partial stop
                pos = string_find_partial_stop(text, word);
            }

            if (pos != std::string::npos && (stop_pos == std::string::npos || pos < stop_pos)) {
                if (is_full_stop) {
                    stop           = STOP_TYPE_WORD;
                    stopping_word  = word;
                    has_next_token = false;
                }
                stop_pos = pos;
            }
        }

        return stop_pos;
    }

    void print_timings_tg() {
        if (stats.n_gen < 100) {
            return;
        }

        const int64_t t_now = ggml_time_us();

        if (t_now - t_print_last < 3*1000*1000) {
            return;
        }

        const double n_gen_second     = stats.n_gen_tps();
        const double n_gen_second_win = 1e6 / (t_now - t_print_last) * (stats.n_gen - n_gen_last);

        t_print_last = t_now;
        n_gen_last = stats.n_gen;

        SLT_INF(*this, "n_gen = %6d, tg = %6.2f t/s, tg_3s = %6.2f t/s\n", (int) stats.n_gen, n_gen_second, n_gen_second_win);
    }

    void print_timings_pp() const {
        const double t_prompt_total = stats.t_prompt_ms();

        if (t_prompt_total < 3000.0) {
            return;
        }

        const double n_prompt_second = stats.n_prompt_tps();
        const double f_progress = task->n_tokens() > 0 ? (double) prompt.n_tokens() / task->n_tokens() : 0.0;

        SLT_INF(*this, "prompt processing, n_tokens = %6d, progress = %.2f, t = %6.2f s / %.2f tokens per second\n",
                (int) stats.n_prompt_processed, f_progress, t_prompt_total / 1e3, n_prompt_second);
    }

    void print_timings() const {
        const double t_prompt_total = stats.t_prompt_ms();
        const double t_gen_total    = stats.t_gen_ms();

        const double t_prompt        = stats.t_prompt_per_token_ms();
        const double n_prompt_second = stats.n_prompt_tps();

        const double t_gen        = stats.t_gen_per_token_ms();
        const double n_gen_second = stats.n_gen_tps();

        SLT_INF(*this,
                "prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_prompt_total, (int) stats.n_prompt_processed, t_prompt, n_prompt_second);

        SLT_INF(*this,
                "       eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
                t_gen_total, (int) stats.n_gen, t_gen, n_gen_second);

        SLT_INF(*this,
                "      total time = %10.2f ms / %5d tokens\n",
                t_prompt_total + t_gen_total, (int) (stats.n_prompt_processed + stats.n_gen));

        SLT_INF(*this,
                "   graphs reused = %10d\n",
                llama_perf_context(ctx_tgt).n_reused);

        SLT_INF(*this,
                "  graph reallocs = %10d    / %5d        (same size) / (changed size)\n",
                llama_perf_context(ctx_tgt).n_reallocs_same, llama_perf_context(ctx_tgt).n_reallocs_diff);

        const int32_t n_draft_total       = stats.n_draft_tokens;
        const int32_t n_draft_accepted    = stats.n_draft_accepted;
        const int32_t n_draft_verif_steps = stats.n_draft_verif_steps;

        if (n_draft_total > 0) {
            const float  draft_ratio  = (float) n_draft_accepted / n_draft_total;
            const double mean_acc_len = n_draft_verif_steps > 0 ? 1.0 + (double) n_draft_accepted / (double) n_draft_verif_steps : 1.0;

            std::string acceptance_rates_per_pos;
            if (n_draft_verif_steps > 0) {
                for (size_t i = 0; i < n_accepted_per_pos.size(); ++i) {
                    if (i > 0) {
                        acceptance_rates_per_pos += ", ";
                    }
                    acceptance_rates_per_pos += string_format("%.3f", (double) n_accepted_per_pos[i] / (double) n_draft_verif_steps);
                }
            }

            SLT_INF(*this,
                    "draft acceptance = %0.5f (%5d accepted / %5d generated), mean len = %5.2f\n",
                    draft_ratio, n_draft_accepted, n_draft_total, mean_acc_len);
            SLT_TRC(*this,
                    "     acc per pos = (%s)\n", acceptance_rates_per_pos.c_str());
        }

        if (n_rs_strided > 0) {
            SLT_INF(*this, "rs-stride: %llu verify batches on strided snapshots, %llu partly rejected "
                    "(%llu at a rollback point, %llu with %llu tokens decoded again)\n",
                    (unsigned long long) n_rs_strided, (unsigned long long) n_rs_rollback,
                    (unsigned long long) n_rs_rollback_exact, (unsigned long long) (n_rs_rollback - n_rs_rollback_exact),
                    (unsigned long long) n_rs_replay_tok);
        }
        if (n_copy_capped + n_copy_long > 0) {
            SLT_INF(*this, "copy-only: %llu drafts cut to n_rs_seq (other slots generating, no copy run), %llu long drafts allowed in a copy run\n",
                    (unsigned long long) n_copy_capped, (unsigned long long) n_copy_long);
        }
        if (n_strict_copy + n_strict_replay > 0) {
            SLT_INF(*this, "copy-strict: %llu copy-run drafts cut to n_rs_seq, %llu drafts cut below n_rs_seq for tokens decoded again\n",
                    (unsigned long long) n_strict_copy, (unsigned long long) n_strict_replay);
        }

        common_speculative_print_stats(spec);

        ht_print();
        pf_print();
        eq_print();
    }

    json to_json(bool only_metrics = false) const {
        json res;

        res = {
            {"id",            id},
            {"n_ctx",         n_ctx},
            {"speculative",   can_speculate()},
            {"is_processing", is_processing()},
        };

        const auto & ptask = task ? task : task_prev;

        if (ptask) {
            res["id_task"] = ptask->id;
            res["n_prompt_tokens"]           = (int32_t) prompt.tokens.size();
            res["n_prompt_tokens_processed"] = stats.n_prompt_processed;
            res["n_prompt_tokens_cache"]     = stats.n_prompt_cached;
            res["params"] = ptask->params.to_json(only_metrics);
            res["next_token"] = json::array({
                {
                    {"has_next_token", has_next_token},
                    {"has_new_line",   has_new_line},
                    {"n_remain",       n_remaining()},
                    {"n_decoded",      stats.n_gen},
                }
            });

            if (!only_metrics) {
                res["prompt"] = ptask->tokens.detokenize(ctx_tgt, true);
                res["generated"] = generated.empty() ? debug_generated_text : generated.text;
            }
        }

        return res;
    }

    // the other slot continues from the tokens processed so far
    void copy_prompt_to(server_slot & other) const {
        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.prompt = prompt.clone();
    }

    void copy_state_to(server_slot & other) const {
        GGML_ASSERT(state == SLOT_STATE_DONE_PROMPT);

        mem.seq_rm(other.id,     -1, -1);
        mem.seq_cp(id, other.id, -1, -1);

        other.i_batch = i_batch;

        other.stats = stats;

        other.prompt = prompt.clone();
        other.init_sampler();
    }
};

// encode the mtmd chunk at idx, batched with as many of the next chunks as possible
// returns 0 on success
static int encode_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx) {
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);

    mbatch.reset(mtmd_batch_init(mctx));
    int32_t res = mtmd_batch_add_chunk(mbatch.get(), chunk.get());
    GGML_ASSERT(res == 0); // we should never have an empty batch

    // try batching as much as possible
    int n_added = 1;
    size_t idx_cur = idx;
    while (res == 0) {
        auto [next_chunk, next_idx] = input_tokens.find_next_media_chunk(idx_cur);
        if (next_chunk == nullptr) {
            break;
        }
        res = mtmd_batch_add_chunk(mbatch.get(), next_chunk->get());
        n_added += (res == 0 ? 1 : 0);
        idx_cur = next_idx;
        SLT_DBG(slot, "try adding media chunk idx = %zu to batch, res = %d\n", next_idx, res);
        // if res != 0, batch is full or chunk is not compatible -> this loop breaks
    }

    // TODO @ngxson : move this log line to debug when it become more stable
    SLT_TRC(slot, "encoding mtmd batch from idx = %zu, n_chunks = %d\n", idx, n_added);

    res = mtmd_batch_encode(mbatch.get());
    if (res != 0) {
        SLT_ERR(slot, "failed to encode mtmd batch for chunk idx = %zu, res = %d\n", idx, res);
        return -1;
    }

    return 0;
}

// returns 0 on success
// caller need to update prompt.tokens after a successful call to keep track of the processing progress
// note: this is not a member of server_slot because we want to run it inside yield_to_queue
//       slot is passed as const to avoid accidental modification of the slot state
//       some pointers are allowed to be used, they are not used by to_json()
static int process_mtmd_chunk(const server_slot & slot, mtmd::batch_ptr & mbatch, size_t idx, size_t & n_tokens_out) {
    GGML_ASSERT(slot.mctx);
    const auto & mctx = slot.mctx;
    const auto & input_tokens = slot.task->tokens;
    const auto & chunk = input_tokens.find_chunk(idx);
    int32_t res = 0;

    auto try_decode = [&]() -> int32_t {
        if (mbatch) {
            float * embd = mtmd_batch_get_output_embd(mbatch.get(), chunk.get());
            if (embd) {
                struct cb_data_t {
                    common_speculative * spec;
                    llama_context * ctx;
                } cb_data = { slot.spec, slot.ctx_tgt };

                static auto cb = [](const mtmd_helper_embd_batch * b, void * user_data) {
                    const auto * data = static_cast<cb_data_t *>(user_data);

                    common_batch batch(data->ctx);
                    for (int32_t i = 0; i < b->n_tokens; ++i) {
                        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
                        for (int32_t j = 0; j < b->n_pos; ++j) {
                            pos[j] = b->pos[j * b->n_tokens + i];
                        }
                        batch.add_embd({ b->embd + (size_t) i * b->n_embd, 1, (size_t) b->n_embd }, pos, b->seq_id, false);
                    }

                    return common_speculative_process(data->spec, batch) ? 0 : 1;
                };

                llama_pos new_n_past; // unused for now
                res = mtmd_helper_decode_image_chunk(
                    mctx,
                    slot.ctx_tgt,
                    chunk.get(),
                    embd,
                    slot.prompt.tokens.pos_next(),
                    slot.id,
                    llama_n_batch(slot.ctx_tgt),
                    &new_n_past,
                    cb,
                    &cb_data
                );
                if (res != 0) {
                    SLT_ERR(slot, "failed to decode mtmd chunk, idx = %zu, res = %d\n", idx, res);
                    return -1;
                }
                n_tokens_out = mtmd_input_chunk_get_n_tokens(chunk.get());
                return 0; // success
            }
        }
        return 1; // (non-error) need to create & encode batch
    };

    // if the batch is already exist, try searching & encode
    res = try_decode();
    if (res == 0) {
        return 0;
    }
    if (res < 0) {
        // fatal error
        return res;
    }

    // otherwise, the batch is either uninitialized or is used up
    // we need to create & encode a new batch
    if (encode_mtmd_chunk(slot, mbatch, idx) != 0) {
        return -1;
    }

    return try_decode();
}

// add an encoded mtmd chunk to the batch of the text tokens, instead of decoding it on its own like process_mtmd_chunk()
// embd is the output of the encoder for this chunk
// returns false if the batch is full
static bool add_mtmd_chunk(const server_slot & slot, const mtmd_input_chunk * chunk, const float * embd, server_batch & batch) {
    // positions are the ones of mtmd_helper_decode_image_chunk()
    const auto * image    = mtmd_input_chunk_get_tokens_image(chunk);
    const bool   is_mrope = mtmd_decode_use_mrope(slot.mctx);
    const size_t n_tokens = mtmd_input_chunk_get_n_tokens(chunk);
    const size_t n_embd   = batch.n_embd;
    const llama_pos pos_0 = slot.prompt.tokens.pos_next();

    for (size_t i = 0; i < n_tokens; i++) {
        const llama_pos p = pos_0 + (llama_pos) i;
        llama_pos pos[GGML_MROPE_SECTIONS] = { p, p, p, p };
        if (is_mrope && image) {
            const mtmd_decoder_pos rel = mtmd_image_tokens_get_decoder_pos(image, pos_0, i);
            pos[0] = rel.t;
            pos[1] = rel.y;
            pos[2] = rel.x;
            pos[3] = rel.z;
        }
        if (!batch.add_embd(slot.id, embd + i * n_embd, pos, slot.need_embd(), /* is_prompt */ true)) {
            return false;
        }
    }
    return true;
}

//
// server_context_impl (private implementation)
//

struct server_context_impl {
    friend struct server_context;

public:
    // only use these pointers outside of this class:
    //  - when not in sleeping state
    //  - and, with thread-safe APIs (e.g., tokenizer calls)
    llama_model * model_tgt = nullptr;

    mtmd_context * mctx = nullptr;
    mtmd_helper_cap mtmd_cap = {};
    // note: video_params.ffmpeg_bin_dir points into params_base, which outlives this struct
    mtmd_helper_init_opt init_opt = mtmd_helper_init_opt_default();
    const llama_vocab * vocab = nullptr;

    // prompt of the "asr" chat template, for live ASR
    llama_tokens asr_prompt;

    bool has_cap_tts() const {
        return mtmd_cap.audio_gen;
    }

    bool has_cap_chat() const {
        return mtmd_cap.chat;
    }

    server_decision_context decision;

    server_queue    queue_tasks;
    server_response queue_results;

    // note: chat_params must not be refreshed upon existing sleeping state
    server_chat_params chat_params;

    server_state_callback_t callback_state = [](server_state, json) -> void {};

    server_context_impl() {
        mtmd_helper_log_set(common_log_default_callback, nullptr);
    }

    ~server_context_impl() {
        if (!sleeping) {
            // destroy() is already called when entering sleeping state
            // we don't call it again here to avoid double free
            destroy();
        }
    }

    server_metrics get_metrics() const {
        return metrics;
    }

    void reset_metrics_bucket() {
        metrics.reset_bucket();
    }

private:
    // note: accessing these fields outside of this class is not thread-safe
    // use server_context methods instead

    common_params params_base;

    // note: keep these alive - they determine the lifetime of the model, context, etc.
    common_init_result_ptr llama_init;

    llama_context * ctx_tgt = nullptr;

    server_batch batch;

    // LLAMA_SRV_STAGGER: on after a successful setup in load_model(); slots allowed in iterate() while one slot's step
    // is built / collected (empty = all); slot ids with a step in flight, oldest first
    bool              stg_ok = false;
    bool              stg_mtp_ok = false; // stagger-chain: LLAMA_SRV_STAGGER_MTP accepted at load
    int               stg_host_rows = 0;  // stagger-temp: LLAMA_SRV_STG_HOST_LOGITS accepted at load (0 = off)
    bool              stg_prob_ok = false; // prose-combo: LLAMA_SRV_STAGGER_PROB accepted at load
    std::vector<bool> stg_allow;
    std::vector<int>  stg_order;

    llama_model   * model_dft = nullptr;
    llama_context * ctx_dft   = nullptr;

    common_speculative_init_result_ptr spec_init;

    common_context_seq_rm_type ctx_tgt_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;
    common_context_seq_rm_type ctx_dft_seq_rm_type = COMMON_CONTEXT_SEQ_RM_TYPE_NO;

    common_speculative_ptr spec;

    bool add_bos_token = true;

    int32_t n_ctx; // total context for all clients / slots

    // set to llama_model_n_swa(model)
    // if swa_full is enabled, this is set to 0 to simulate a non-SWA model
    int32_t n_swa;

    // n_swa for server_prompt::get_reuse(): 0 with a recurrent state, which holds one position only
    int32_t n_swa_reuse;

    // slots / clients
    std::vector<server_slot> slots;

    int trace = 0;        // env: LLAMA_TRACE
    int slots_debug = 0;  // env: LLAMA_SERVER_SLOTS_DEBUG
    int slots_n_diff = 0; // env: LLAMA_SERVER_SLOTS_N_DIFF

    int n_empty_consecutive = 0;

    std::unique_ptr<server_prompt_cache> prompt_cache;

    server_metrics metrics;

    // queued prompt stats - llama_decode() is async, so the timing is only valid after a sync
    // note: kept out of server_metrics, which is copied as-is into the task result
    int64_t  t_decode_start  = 0; // start of the last submitted decode
    int64_t  t_prompt_start  = 0; // start of the oldest queued prompt decode
    uint64_t n_prompt_queued = 0;

    json json_ui_settings = json::object();

    server_slot_sched slot_sched;

    // srv-sched (LLAMA_SRV_SLOT_BESTMATCH_QUEUE=1): completion tasks that need a slot and arrive in one queue
    // drain are held here (main thread only; completion tasks are declined while yielding) and assigned at the start of
    // update_slots() best prompt match first, see bm_flush()
    std::vector<server_task> bm_pending;
    bool bm_flushing = false;

    std::string model_name; // name of the loaded model, to be used by API
    std::set<std::string> model_aliases; // additional names for the model
    std::set<std::string> model_tags;    // informational tags

    bool sleeping = false;

    int64_t t_last_load_progress_ms = 0;

    void destroy() {
        spec.reset();
        spec_init.reset();

        ctx_dft   = nullptr;
        model_dft = nullptr;

        llama_init.reset();

        ctx_tgt = nullptr;
        model_tgt = nullptr;

        mtmd_free(mctx);
        mctx = nullptr;
    }

    void handle_sleeping_state(bool new_state) {
        GGML_ASSERT(sleeping != new_state);
        if (new_state) {
            if (callback_state) {
                callback_state(SERVER_STATE_SLEEPING, {});
                // note: for sleeping == false, event is emitted by load_model()
            }
            SRV_INF("%s", "server is entering sleeping state\n");
            destroy();
        } else {
            SRV_INF("%s", "server is exiting sleeping state\n");
            if (!load_model(params_base)) {
                GGML_ABORT("failed to reload model after sleeping");
            }
        }
        sleeping = new_state;
    }

    struct load_progress_data {
        server_context_impl * ctx;
        std::string stage;
        std::vector<std::string> stages;
        int64_t t_last_load_progress_ms = 0;
        load_progress_data(server_context_impl * ctx, const std::string & stage) : ctx(ctx), stage(stage) {}
    };
    static bool load_progress_callback(float progress, void * user_data) {
        auto * d = static_cast<load_progress_data *>(user_data);
        GGML_ASSERT(d);
        // always emit the first and final sample; throttle the rest to one per 200ms
        {
            auto & t_last = d->t_last_load_progress_ms;
            const int64_t t_now = ggml_time_ms();
            const bool first = t_last == 0;
            const bool done  = progress >= 1.0f;
            const bool throttled = !first && !done && (t_now - t_last) < 200;
            if (throttled) {
                return true;
            }
            t_last = t_now;
        }
        if (d->ctx->callback_state) {
            d->ctx->callback_state(SERVER_STATE_LOADING, {
                {"stages", d->stages},
                {"current", d->stage},
                {"value", progress},
            });
        }
        return true;
    }

    // load the model and initialize llama_context
    // this may also be called to resume from sleeping state
    bool load_model(common_params & params) {
        load_progress_data load_progress_text  (this, "text_model");
        load_progress_data load_progress_mmproj(this, "mmproj_model");
        load_progress_data load_progress_spec  (this, "spec_model");

        const bool is_resume = sleeping;

        params_base = params;
        const auto output_limits = server_output_limits(params_base);
        params_base.n_outputs_max = output_limits.total;
        params_base.n_outputs_max_per_seq = output_limits.per_seq;

        const bool has_mmproj = !params.mmproj.path.empty();
        const bool has_draft = params.speculative.has_dft();
        const bool spec_mtp = std::find(params_base.speculative.types.begin(),
                                        params_base.speculative.types.end(),
                                        COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params_base.speculative.types.end();
        const bool has_spec = has_draft || spec_mtp;

        if (callback_state) {
            std::vector<std::string> stages = {"text_model"};
            if (has_spec) {
                stages.push_back("spec_model");
            }
            if (has_mmproj) {
                stages.push_back("mmproj_model");
            }
            load_progress_text.stages   = stages;
            load_progress_mmproj.stages = stages;
            load_progress_spec.stages   = stages;

            // trigger 0% progress
            load_progress_callback(0.0f, &load_progress_text);
        }


        SRV_INF("loading model '%s'\n", params.model.get_name().c_str());
        SRV_TRC("local path '%s'\n", params.model.path.c_str());

        std::string & mmproj_path = params_base.mmproj.path;
        mtmd_context_params mparams = mtmd_context_params_default();
        if (has_mmproj) {
            mparams.use_gpu          = params_base.mmproj_use_gpu;
            mparams.device           = params_base.mmproj_device;
            mparams.print_timings    = false;
            mparams.n_threads        = params_base.cpuparams.n_threads;
            mparams.flash_attn_type  = params_base.flash_attn_type;
            mparams.warmup           = params_base.warmup;
            mparams.image_min_tokens = params_base.image_min_tokens;
            mparams.image_max_tokens = params_base.image_max_tokens;
            mparams.batch_max_tokens = params_base.mtmd_batch_max_tokens;
            mparams.media_marker     = get_media_marker();
            // progress callback
            mparams.progress_callback           = load_progress_callback;
            mparams.progress_callback_user_data = &load_progress_mmproj;
        }

        // get the memory usage of mmproj, also used to check image_max_tokens against n_ubatch
        mtmd_memory_usage mmproj_usage = {{}, -1, false};
        int64_t mmproj_usage_t_us = 0;
        if (has_mmproj) {
            int64_t t_start = ggml_time_us();
            mmproj_usage = mtmd_get_memory_usage(mmproj_path.c_str(), mparams);
            mmproj_usage_t_us = ggml_time_us() - t_start;
        }

        // optionally fit mmproj memory usage
        // on resume params_base already holds the margin from the first load
        if (has_mmproj && params_base.fit_params && !is_resume) {
            const auto & mmproj_mem = mmproj_usage.backend_mem_usage;
            const int64_t t_elapsed = mmproj_usage_t_us;
            if (!mmproj_mem.empty()) {
                size_t total = 0;
                for (auto & [dev, size] : mmproj_mem) {
                    total += size;
                }
                SRV_TRC("[mtmd] estimated worst-case memory usage of mmproj is %.2f MiB (took %.2f ms)\n", total / (1024.0 * 1024.0), t_elapsed / 1000.0);
                GGML_ASSERT(!params_base.fit_params_target.empty());
                for (auto & [dev, size] : mmproj_mem) {
                    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
                        if (ggml_backend_dev_get(i) == dev) {
                            if (i < params_base.fit_params_target.size()) {
                                SRV_DBG("[mtmd] adding %.2f MiB to fit_params_target for device %s\n", size / (1024.0 * 1024.0), ggml_backend_dev_name(dev));
                                params_base.fit_params_target[i] += size;
                            }
                            break;
                        }
                    }
                }
            } else {
                SRV_ERR("%s", "[mtmd] failed to get memory usage of mmproj\n");
            }
        }

        // note: the draft / MTP context is fitted together with the target model, see common_fit_extra_model

        // attach a progress callback
        {
            params_base.load_progress_callback = load_progress_callback;
            params_base.load_progress_callback_user_data = &load_progress_text;
        }

        llama_init = common_init_from_params(params_base);

        model_tgt = llama_init->model();
        ctx_tgt   = llama_init->context();

        if (model_tgt == nullptr) {
            SRV_ERR("failed to load model, '%s'\n", params_base.model.path.c_str());
            return false;
        }

        if (ctx_tgt == nullptr) {
            SRV_ERR("failed to create_context with model '%s'\n", params_base.model.path.c_str());
            return false;
        }

        vocab = llama_model_get_vocab(model_tgt);

        try {
            decision.init(model_tgt);
        } catch (const std::exception & e) {
            SRV_ERR("failed to init decision model: %s\n", e.what());
            return false;
        }

        n_ctx = llama_n_ctx(ctx_tgt);

        add_bos_token = llama_vocab_get_add_bos(vocab);

        if (has_spec) {
            // spec_mtp doesn't use load a model internally, so we report 0.0 and 1.0 manually
            load_progress_callback(0.0f, &load_progress_spec);
            load_progress_spec.t_last_load_progress_ms = 0;  // reset so internal cbs aren't delayed

            {
                common_params params_dft = common_base_params_to_speculative(params_base);

                // progress callback
                params_dft.load_progress_callback           = load_progress_callback;
                params_dft.load_progress_callback_user_data = &load_progress_spec;

                spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
                model_dft = spec_init->model();
                ctx_dft   = spec_init->context();

                if (has_draft && model_dft == nullptr) {
                    SRV_ERR("failed to load draft model, '%s'\n", params_dft.model.path.c_str());
                    return false;
                }

                if (ctx_dft == nullptr) {
                    SRV_ERR("%s", "failed to create MTP context\n");
                    return false;
                }

                params_base.speculative.draft.ctx_tgt = ctx_tgt;
                params_base.speculative.draft.ctx_dft = ctx_dft;
            }

            load_progress_callback(1.0f, &load_progress_spec);
        }

        if (has_mmproj) {
            if (callback_state) {
                callback_state(SERVER_STATE_LOADING, {{"stage", "mmproj_model"}});
            }

            if (!is_resume) {
                mtmd_helper_log_set(common_log_default_callback, nullptr);
            }

            // the image must fit in one ubatch if the model needs non-causal attention on it
            // a non-causal model also has the text of the prompt in that ubatch, leave half of it to the text
            {
                const int n_ubatch = llama_n_ubatch(ctx_tgt);
                const bool is_mixed = use_mixed_batch();
                if (is_mixed || mmproj_usage.use_non_causal) {
                    const int n_max = is_mixed ? n_ubatch / 2 : n_ubatch;
                    if (mmproj_usage.image_max_tokens > n_max) {
                        SRV_WRN("cap image_max_tokens (original=%d) to %d (n_ubatch = %d) because %s\n", mmproj_usage.image_max_tokens, n_max, n_ubatch,
                                is_mixed ? "the model processes the prompt in one ubatch" : "model needs non-causal attention on image");
                        SRV_WRN("%s\n", "increase n_ubatch (-ub) to increase vision token budget");
                        mparams.image_max_tokens = n_max;
                        mparams.image_min_tokens = std::min(mparams.image_min_tokens, n_max);
                    }
                }
            }

            mctx = mtmd_init_from_file(mmproj_path.c_str(), model_tgt, mparams);
            if (mctx == nullptr) {
                SRV_ERR("failed to load multimodal model, '%s'\n", mmproj_path.c_str());
                return false;
            }
            SRV_INF("loaded multimodal model, '%s'\n", mmproj_path.c_str());

            init_opt.video_params.fps_target = params_base.video_fps;
            init_opt.video_params.timestamp_interval_ms = params_base.video_timestamp_interval_ms;
            init_opt.video_params.ffmpeg_bin_dir = params_base.video_ffmpeg_bin_dir.empty()
                                ? nullptr : params_base.video_ffmpeg_bin_dir.c_str();

            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by multimodal, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by multimodal, it will be disabled");
            }
        }

        mtmd_cap = mtmd_helper_get_capabilities(model_tgt, mctx);
        // the helper only knows about the built-in video decoder
        mtmd_cap.video = mtmd_cap.video || (mtmd_cap.vision && init_opt.video_params.decoder != nullptr);

        if (!llama_memory_can_shift(llama_get_memory(ctx_tgt))) {
            if (params_base.ctx_shift) {
                params_base.ctx_shift = false;
                SRV_WRN("%s\n", "ctx_shift is not supported by this context, it will be disabled");
            }

            if (params_base.n_cache_reuse) {
                params_base.n_cache_reuse = 0;
                SRV_WRN("%s\n", "cache_reuse is not supported by this context, it will be disabled");
            }
        }

        if (llama_model_n_swa(model_tgt) == 0) {
            if (params_base.swa_full) {
                params_base.swa_full = false;
                SRV_WRN("%s\n", "swa_full is not supported by this model, it will be disabled");
            }
        }

        n_swa = params_base.swa_full ? 0 : llama_model_n_swa(model_tgt);

        // the min position of a hybrid memory is the position of its recurrent state, not the start of the SWA window
        n_swa_reuse = llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt) ? 0 : n_swa;

        // Necessary similarity of prompt for slot selection
        slot_sched.slot_prompt_similarity = params_base.slot_prompt_similarity;

        const int n_ctx_train = llama_model_n_ctx_train(model_tgt);

        {
            // note: the capping itself is done in n_ctx_slot(), here we only report it
            const int n_ctx_seq = llama_n_ctx_seq(ctx_tgt);

            if (params_base.kv_unified_per_slot > 0) {
                if (n_ctx_seq > params_base.kv_unified_per_slot) {
                    SRV_INF("capping per-slot context (%d) to --kv-unified-per-slot (%d)\n",
                            n_ctx_seq, params_base.kv_unified_per_slot);
                } else if (params_base.kv_unified_per_slot > n_ctx_seq) {
                    // cap is above the per-slot pool capacity, so it can never bind
                    SRV_WRN(
                        "--kv-unified-per-slot (%d) exceeds the per-slot pool capacity (%d) - cap has no effect, "
                        "slots are limited to %d (raise the KV pool with -c, or unset -c to size it to "
                        "n_parallel * kv_unified_per_slot)\n",
                        params_base.kv_unified_per_slot, n_ctx_seq, n_ctx_seq);
                }
            }

            const int n_ctx_capped = params_base.kv_unified_per_slot > 0 ?
                std::min(n_ctx_seq, params_base.kv_unified_per_slot) : n_ctx_seq;

            if (n_ctx_capped > n_ctx_train) {
                SRV_WRN("the slot context (%d) exceeds the training context of the model (%d) - capping\n",
                        n_ctx_capped, n_ctx_train);
            }
        }

        slots.clear();

        ctx_tgt_seq_rm_type = common_context_can_seq_rm(ctx_tgt);
        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            SRV_WRN("%s", "speculative decoding not supported by this context\n");
        }

        if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
            SRV_TRC("%s", "speculative decoding will use checkpoints\n");
        }

        if (srv_spec_ids_mode() != 0) {
            const char * e    = getenv("LLAMA_SRV_SPEC_IDS_ROWS");
            const int    rows = e ? atoi(e) : 512;
            if (llama_set_ids_readback(ctx_tgt, srv_spec_ids_mode(), rows)) {
                SRV_INF("device argmax read-back: mode %d, %d rows kept on the card\n", srv_spec_ids_mode(), rows);
            } else {
                SRV_WRN("device argmax read-back: mode %d refused, logits are read back as before\n", srv_spec_ids_mode());
            }
        }

        // setup slots
        SRV_INF("initializing, n_slots = %d, n_ctx_slot = %d, kv_unified = '%s'\n",
                params_base.n_parallel, n_ctx_slot(), params_base.kv_unified ? "true" : "false");

        // initialize slots
        for (int i = 0; i < params_base.n_parallel; i++) {
            slots.emplace_back();
        }

        // try speculative decoding
        if (ctx_tgt_seq_rm_type != COMMON_CONTEXT_SEQ_RM_TYPE_NO) {
            try {
                spec.reset(common_speculative_init(params_base.speculative, params_base.n_parallel));
            } catch (const std::exception & e) {
                SRV_ERR("failed to initialize speculative decoding context: %s\n", e.what());
                if (params_base.speculative.has_synth()) {
                    return false;
                }
            }
        }

        if (ctx_dft) {
            ctx_dft_seq_rm_type = common_context_can_seq_rm(ctx_dft);
            ggml_trace("rmt", (int64_t) ctx_tgt_seq_rm_type, (int64_t) ctx_dft_seq_rm_type);
            SRV_INF("G3f: seq_rm types tgt=%d dft=%d (NO/PART/FULL/RS enum order in common.h)\n", (int) ctx_tgt_seq_rm_type, (int) ctx_dft_seq_rm_type);
        }

        if (spec) {
            SRV_TRC("%s", "speculative decoding context initialized\n");
        } else {
            spec_init.reset();
            ctx_dft   = nullptr;
            model_dft = nullptr;
        }

        if (!spec && params_base.speculative.has_synth()) {
            SRV_ERR("%s", "synthetic acceptance requires an initialized speculative decoding context\n");
            return false;
        }

        for (int i = 0; i < params_base.n_parallel; i++) {
            server_slot & slot = slots[i];

            slot.id      = i;
            slot.ctx_tgt = ctx_tgt;
            slot.ctx_dft = ctx_dft;
            slot.mem.init(ctx_tgt, ctx_dft);
            slot.spec    = spec.get();
            slot.n_ctx   = n_ctx_slot();

            slot.mctx                   = mctx;
            slot.prompt.tokens.has_mtmd = mctx != nullptr;

            if (has_cap_tts()) {
                slot.tts.ctx.init(ctx_tgt, mctx);
                if (!slot.tts.is_supported()) {
                    SRV_ERR("%s", "the context cannot run the audio generation of this model\n");
                    return false;
                }
            }

            SLT_TRC(slot, "new slot, n_ctx = %d\n", slot.n_ctx);

            slot.callback_on_release = [this](int id_slot) {
                queue_tasks.pop_deferred_task(id_slot);
            };

            slot.callback_on_stats = [this]() {
                std::vector<server_checkpoint_diag_slot> infos;
                infos.reserve(slots.size());
                for (const auto & s : slots) {
                    infos.push_back({ s.id, &s.prompt, &s.spec_ckpt });
                }
                server_checkpoint_diag(prompt_cache.get(), infos);
            };

            slot.callback_on_reset = [this](const server_slot & slot) {
                // flush the generated token stats before reset()
                if (slot.stats.n_gen > 0) {
                    metrics_on_prediction(slot);
                }
            };

            slot.reset();
        }

        {
            const char * LLAMA_TRACE = getenv("LLAMA_TRACE");
            trace = LLAMA_TRACE ? atoi(LLAMA_TRACE) : 0;

            if (trace) {
                SRV_WRN("LLAMA_TRACE = %d\n", trace);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_DEBUG = getenv("LLAMA_SERVER_SLOTS_DEBUG");
            slots_debug = LLAMA_SERVER_SLOTS_DEBUG ? atoi(LLAMA_SERVER_SLOTS_DEBUG) : 0;

            if (slots_debug) {
                SRV_WRN("LLAMA_SERVER_SLOTS_DEBUG = %d\n", slots_debug);
            }
        }

        {
            const char * LLAMA_SERVER_SLOTS_N_DIFF = getenv("LLAMA_SERVER_SLOTS_N_DIFF");
            slots_n_diff = LLAMA_SERVER_SLOTS_N_DIFF ? atoi(LLAMA_SERVER_SLOTS_N_DIFF) : 0;

            if (slots_n_diff) {
                SRV_WRN("LLAMA_SERVER_SLOTS_N_DIFF = %d\n", slots_n_diff);
            }
        }

        // the update_slots() logic will always submit a maximum of n_batch or n_parallel tokens
        // note that n_batch can be > n_ctx (e.g. for non-causal attention models such as BERT where the KV cache is not used)
        {
            const int32_t n_batch = llama_n_batch(ctx_tgt);
            const int32_t n_embd  = llama_model_n_embd_inp(model_tgt);
            batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);

            // LLAMA_SRV_STAGGER: one lane of the target context per slot, a batch per slot for its step in flight
            if (srv_stagger_on()) {
                const char * why = nullptr;
                if (params_base.n_parallel < 2) {
                    why = "fewer than two slots";
                } else if (mctx != nullptr) {
                    why = "multimodal projector loaded";
                } else if (!llama_set_lanes(ctx_tgt, params_base.n_parallel,
                        srv_stagger_rows() > 0 ? srv_stagger_rows() :
                        std::max({ 512, params_base.speculative.ngram_mod.n_max + 1, params_base.speculative.draft.n_max + 1 }))) {
                    why = "the target context refused the lanes";
                }
                if (why) {
                    SRV_WRN("LLAMA_SRV_STAGGER: off (%s)\n", why);
                } else {
                    for (auto & slot : slots) {
                        slot.stg_batch.init(ctx_tgt, std::max(n_batch, params_base.n_parallel), n_embd);
                        slot.stg_on_release = [this](server_slot & sl) { stg_collect(sl); };
                    }
                    if (ctx_dft && srv_stagger_draft_direct()) {
                        llama_set_backend_direct(ctx_dft, true);
                    }
                    stg_ok = true;
                    SRV_INF("LLAMA_SRV_STAGGER: on, %d lanes, at least %d generating slots, policy %s, draft context %s\n",
                            params_base.n_parallel, srv_stagger_min(),
                            srv_stagger_policy() == 1 ? "n-gram steps only" : "every step",
                            ctx_dft ? (srv_stagger_draft_direct() ? "direct (calling thread)" : "on the worker queues") : "none");
                    // stagger-chain: MTP slots with a chained draft join the staggering (adaptive policy only; policy 0
                    // staggers every step anyway)
                    if (srv_stagger_mtp()) {
                        const char * ec = getenv("LLAMA_MTP_CHAIN");
                        const char * why_mtp = nullptr;
                        if (srv_stagger_policy() != 1) {
                            why_mtp = "LLAMA_SRV_STAGGER_POLICY is not 1 (every step is staggered already)";
                        } else if (ctx_dft == nullptr) {
                            why_mtp = "no draft context";
                        } else if (ec == nullptr || atoi(ec) == 0) {
                            why_mtp = "needs LLAMA_MTP_CHAIN=1";
                        }
                        if (why_mtp) {
                            SRV_WRN("LLAMA_SRV_STAGGER_MTP: off (%s)\n", why_mtp);
                        } else {
                            stg_mtp_ok = true;
                            SRV_INF("LLAMA_SRV_STAGGER_MTP: on, MTP slots with a chained draft are staggered from %d generating slots, "
                                    "next to n-gram slots: %s, held back above %.2f early chain ends\n",
                                    srv_stagger_mtp_min(), srv_stagger_mtp_mixed() ? "yes" : "no", srv_stagger_mtp_early());
                            if (srv_stagger_mtp_temp()) {
                                SRV_INF("%s", "LLAMA_SRV_STAGGER_MTP_TEMP: on, MTP slots with temperature > 0 and greedy drafting are staggered too\n");
                            }
                        }
                    }
                    // stagger-temp: logits of staggered steps that do not take the greedy fast path go to the host with the decode
                    if (srv_stg_host_logits() > 0) {
                        if (srv_spec_ids_mode() != 1) {
                            SRV_WRN("%s", "LLAMA_SRV_STG_HOST_LOGITS: off (needs LLAMA_SRV_SPEC_IDS_ONLY=1)\n");
                        } else {
                            stg_host_rows = srv_stg_host_logits();
                            SRV_INF("LLAMA_SRV_STG_HOST_LOGITS: on, staggered steps of up to %d rows without the greedy fast path copy their logits to the host with the decode\n",
                                    stg_host_rows);
                        }
                    }
                    // prose-combo: sampled (probabilistic-draft) slots join the staggering
                    if (srv_stagger_prob()) {
                        const char * ea = getenv("LLAMA_SPEC_PROB_AUTO");
                        const char * why_prob = nullptr;
                        if (!stg_mtp_ok) {
                            why_prob = "needs LLAMA_SRV_STAGGER_MTP=1 (accepted)";
                        } else if (!params_base.speculative.draft.probabilistic) {
                            why_prob = "needs --spec-draft-sampling probabilistic";
                        } else if (ea == nullptr || atoi(ea) == 0) {
                            why_prob = "needs LLAMA_SPEC_PROB_AUTO=1";
                        }
                        if (why_prob) {
                            SRV_WRN("LLAMA_SRV_STAGGER_PROB: off (%s)\n", why_prob);
                        } else {
                            stg_prob_ok = true;
                            const int n_rows_step = params_base.speculative.draft.n_max + 1;
                            SRV_INF("LLAMA_SRV_STAGGER_PROB: on, sampled slots (probabilistic draft, rejection verify) are staggered, "
                                    "drafting step by step on their lane; verify logits with the decode: %s\n",
                                    stg_host_rows >= n_rows_step ? "yes (LLAMA_SRV_STG_HOST_LOGITS)" : "NO, rows are fetched when sampled");
                            if (stg_host_rows < n_rows_step) {
                                SRV_WRN("LLAMA_SRV_STAGGER_PROB: LLAMA_SRV_STG_HOST_LOGITS=%d < n-max + 1 = %d: a sampled step's verify rows "
                                        "are read back one by one (each read waits for the card's whole worker queue)\n",
                                        stg_host_rows, n_rows_step);
                            }
                        }
                    }
                    if (srv_stagger2()) {
                        SRV_INF("LLAMA_SRV_STAGGER2: on, steps in flight %s, host-checkpoint steps on the shared batch, "
                                "max generating slots staggered %s\n",
                                srv_stagger_depth() == 0 ? "one per generating slot" : std::to_string(srv_stagger_depth()).c_str(),
                                srv_stagger2_max_gen() > 0 ? std::to_string(srv_stagger2_max_gen()).c_str() : "no limit");
                    }
                }
            }
        }

        // decision requests rarely repeat a state, the prompt cache is opt-in for decision models
        if (decision.type != COMMON_DECISION_TYPE_NONE && !params_base.cache_ram_explicit) {
            SRV_INF("%s", "decision model: prompt cache disabled by default, use `--cache-ram N` to enable it\n");
            params_base.cache_ram_mib    = 0;
            params_base.cache_idle_slots = false;
        }

        if (params_base.cache_ram_mib != 0) {
            if (params_base.cache_ram_mib < 0) {
                SRV_TRC("prompt cache is enabled, size limit: %s\n", "no limit");
            } else {
                SRV_TRC("prompt cache is enabled, size limit: %d MiB\n", params_base.cache_ram_mib);
            }
            SRV_TRC("%s", "use `--cache-ram 0` to disable the prompt cache\n");

            prompt_cache = std::make_unique<server_prompt_cache>(params_base.cache_ram_mib, n_ctx);
        } else {
            SRV_TRC("%s", "prompt cache is disabled - use `--cache-ram N` to enable it\n");
        }
        SRV_TRC("%s", "for more info see https://github.com/ggml-org/llama.cpp/pull/16391\n");

        if (params_base.n_ctx_checkpoints > 0) {
            SRV_TRC("context checkpoints enabled, max = %d, min spacing = %d\n",
                    params_base.n_ctx_checkpoints, params_base.checkpoint_min_step);
        } else {
            SRV_TRC("%s", "context checkpoints disabled\n");
        }

        model_name = server_get_model_name(params_base);

        model_aliases = params_base.model_alias;
        model_tags    = params_base.model_tags;

        // propagate new defaults back to caller
        params = params_base;

        if (!is_resume) {
            return init();
        }

        if (callback_state) {
            callback_state(SERVER_STATE_READY, {});
        }

        return true;
    }

    // unlike load_model(), this is only called once during initialization
    bool init() {
        GGML_ASSERT(ctx_tgt   != nullptr);
        GGML_ASSERT(model_tgt != nullptr);

        GGML_ASSERT(!sleeping);

        // wiring up server queues
        queue_tasks.on_new_task([this](server_task && task, bool is_yielding) {
            return process_single_task(std::move(task), is_yielding);
        });
        queue_tasks.on_update_slots([this]() {
            update_slots();
        });
        queue_tasks.on_sleeping_state([this](bool sleeping) {
            handle_sleeping_state(sleeping);
        });

        metrics.init();

        if (params_base.cache_idle_slots) {
            if (params_base.cache_ram_mib == 0) {
                SRV_WRN("%s", "--cache-idle-slots requires --cache-ram, disabling\n");
                params_base.cache_idle_slots = false;
            } else {
                if (params_base.kv_unified) {
                    SRV_TRC("%s", "idle slots will be saved to prompt cache and cleared upon starting a new task\n");
                } else {
                    // without a unified KV cache, clearing a slot frees no reusable room, so we only
                    // publish a RAM-cache copy of idle slots (their KV stays in VRAM) [TAG_IDLE_SLOT_CLEAR]
                    SRV_TRC("%s", "idle slots will be saved to prompt cache upon starting a new task\n");
                }
                SRV_DBG("%s", "__TEST_TAG_CACHE_IDLE_SLOTS_ENABLED__\n");
            }
        }

        {
            const std::string & cfg = params_base.ui_config_json;
            if (!cfg.empty()) {
                try {
                    json json_settings = json::parse(cfg);
                    json_ui_settings = json_settings;
                } catch (const std::exception & e) {
                    SRV_ERR("%s: failed to parse UI config: %s\n", __func__, e.what());
                    return false;
                }
            }
        }

        // populate chat template params
        {
            common_chat_templates_ptr chat_templates;
            bool enable_thinking = false;

            try {
                chat_templates = common_chat_templates_init(model_tgt, params_base.chat_template);

                SRV_TRC("%s: chat template, example_format: '%s'\n", __func__,
                    common_chat_format_example(chat_templates.get(), params_base.use_jinja, params_base.default_template_kwargs).c_str());

                // thinking is enabled if:
                // 1. It's not explicitly disabled via --reasoning off
                // 2. The chat template supports it
                const bool template_supports_thinking = params_base.use_jinja && common_chat_templates_support_enable_thinking(chat_templates.get());
                enable_thinking = params_base.enable_reasoning != 0 && template_supports_thinking;
                SRV_TRC("%s: chat template, thinking = %d\n", __func__, enable_thinking);
            } catch (const std::exception & e) {
                SRV_ERR("%s: chat template parsing error: %s\n", __func__, e.what());
                SRV_ERR("%s: please consider disabling jinja via --no-jinja, or use a custom chat template via --chat-template\n", __func__);
                SRV_ERR("%s: for example: --no-jinja --chat-template chatml\n", __func__);
                return false;
            }

            try {
                asr_prompt = server_chat_get_asr_prompt(model_tgt);
            } catch (const std::exception & e) {
                SRV_ERR("%s: \"asr\" chat template error: %s\n", __func__, e.what());
                return false;
            }

            // IMPORTANT: chat_params is reused across sleeping / resuming states,
            //            never store llama_context/llama_model pointers in chat_params,
            //            as they may be invalidated after sleeping
            chat_params = {
                /* use_jinja             */ params_base.use_jinja,
                /* prefill_assistant     */ params_base.prefill_assistant,
                /* reasoning_format      */ params_base.reasoning_format,
                /* chat_template_kwargs  */ params_base.default_template_kwargs,
                /* tmpls                 */ std::move(chat_templates),
                /* allow_image           */ mtmd_cap.vision,
                /* allow_audio           */ mtmd_cap.audio,
                /* allow_video           */ mtmd_cap.video,
                /* enable_thinking       */ enable_thinking,
                /* reasoning_budget      */ params_base.sampling.reasoning_budget_tokens,
                /* reasoning_budget_msg  */ params_base.sampling.reasoning_budget_message,
                /* media_path            */ params_base.media_path,
                /* media_allow_private   */ params_base.media_allow_private_urls,
                /* force_pure_content    */ params_base.force_pure_content_parser,
                /* json_schema           */ params_base.sampling.json_schema
            };

            {
                auto caps = common_chat_templates_get_caps(chat_params.tmpls.get());
                auto it = params_base.default_template_kwargs.find("preserve_reasoning");
                bool supported = caps.at("supports_preserve_reasoning").get<bool>();
                bool specified = params_base.preserve_reasoning_specified;
                // note: the kwarg is enabled by default if not specified explicitly, so check the value
                bool enabled = it != params_base.default_template_kwargs.end() && it->second == "true";
                if (supported) {
                    SRV_TRC("preserve_reasoning kwarg: %s\n",
                            it == params_base.default_template_kwargs.end() ? "unset (template default)" : it->second.c_str());
                } else {
                    SRV_TRC("%s", "preserve_reasoning kwarg: not supported by template\n");
                }
                if (supported && !specified) {
                    SRV_WRN("%s", "chat template supports preserving reasoning, it is enabled by default (may use more tokens, disable via --no-reasoning-preserve)\n");
                }
                if (supported && !enabled) {
                    SRV_INF("%s", "chat template supports preserving reasoning, consider enabling it via --reasoning-preserve\n");
                }
                if (!supported && specified && enabled) {
                    SRV_WRN("%s", "chat template does NOT support preserving reasoning, --reasoning-preserve has no effect\n");
                }
            }
        }

        return true;
    }

    server_slot * get_slot_by_id(int id_slot) {
        // note: allow id_slot to be out of bounds (wrap around)
        id_slot = id_slot % slots.size();

        for (server_slot & slot : slots) {
            if (slot.id == id_slot) {
                return &slot;
            }
        }

        return nullptr;
    }

    server_slot * get_slot_by_cmpl_id(const std::string & cmpl_id) {
        if (cmpl_id.empty()) {
            return nullptr;
        }

        for (server_slot & slot : slots) {
            if (slot.is_processing() && slot.task && slot.task->params.oaicompat_cmpl_id == cmpl_id) {
                return &slot;
            }
        }

        return nullptr;
    }

    std::vector<server_slot_info> get_slot_infos() const {
        std::vector<server_slot_info> res;
        for (const server_slot & slot : slots) {
            res.push_back({ slot.id, slot.task.get(), slot.is_processing(), slot.t_last_used, &slot.prompt });
        }
        return res;
    }

    // arc/router-return: LLAMA_SRV_COPY_OTHER=<n> (unset / 0 = off). The task's slot (pinned by id_slot, e.g. the
    // router's spare slot for a conversation's second request) may hold far less of the task's prompt than another
    // slot does, which is busy generating that same conversation's turn, or idle: a restore only looks at the slot
    // itself and the host cache, so the conversation was read again from the shared start (swaprr "router":
    // 9,251 tokens in 21.8 s). With the switch, a copy of that other slot is parked in the host cache first (a
    // read of its state; the slot itself is not changed) and the normal load restores it into the task's slot.
    // Only when the copy shares >= n more tokens with the task than the slot and every host-cache entry, the gain
    // is >= 1/8 of the other slot's length (the copy costs ~40 KiB per token in both directions), the load would
    // pick the copy, and the other slot is idle or generating (not in the middle of a prompt).
    static int srv_copy_other_min() {
        static const int v = [] { const char * e = getenv("LLAMA_SRV_COPY_OTHER"); return e ? std::max(0, atoi(e)) : 0; }();
        return v;
    }

    // returns the slot to copy from, or nullptr
    server_slot * copy_other_source(const server_slot & dst, const server_task & task) {
        const int n_min = srv_copy_other_min();
        if (n_min <= 0 || !prompt_cache || task.is_stateless() || task.tokens.size() == 0) {
            return nullptr;
        }
        const auto lora = get_task_lora(task);

        const bool dst_empty = dst.prompt.tokens.empty() || lora_should_clear_cache(dst.prompt.lora, lora);
        const size_t lcp_dst = dst_empty ? 0 : dst.prompt.tokens.get_common_prefix(task.tokens);
        const size_t n_new   = task.tokens.size();

        // the load's choice, as server_prompt_cache::load makes it (strictly better f_keep and f_sim, f_keep >= 0.25)
        float f_keep_best = dst_empty ? -1.0f : float(lcp_dst) / dst.prompt.tokens.size();
        float f_sim_best  = float(lcp_dst) / n_new;
        size_t lcp_cache  = 0;
        auto scan = [&](const std::list<server_prompt_cache_state> & lst) {
            for (const auto & st : lst) {
                if (st.prompt.tokens.empty() || lora_should_clear_cache(st.prompt.lora, lora)) {
                    continue;
                }
                const size_t lcp = st.prompt.tokens.get_common_prefix(task.tokens);
                lcp_cache = std::max(lcp_cache, lcp);
                const float fk = float(lcp) / st.prompt.tokens.size();
                const float fs = float(lcp) / n_new;
                if (fk >= 0.25f && f_keep_best < fk && f_sim_best < fs) {
                    f_keep_best = fk;
                    f_sim_best  = fs;
                }
            }
        };
        scan(prompt_cache->states);
        scan(prompt_cache->spilled);

        server_slot * best = nullptr;
        size_t lcp_best = std::max(lcp_dst, lcp_cache);
        for (auto & other : slots) {
            if (other.id == dst.id || other.prompt.tokens.empty()) {
                continue;
            }
            if (other.is_processing() && other.state != SLOT_STATE_GENERATING) {
                continue;
            }
            if (lora_should_clear_cache(other.prompt.lora, lora)) {
                continue;
            }
            const size_t lcp = other.prompt.tokens.get_common_prefix(task.tokens);
            const size_t n_src = other.prompt.tokens.size();
            if (lcp < lcp_best + (size_t) n_min || (lcp - lcp_best) * 8 < n_src) {
                continue;
            }
            const float fk = float(lcp) / n_src;
            const float fs = float(lcp) / n_new;
            if (fk < 0.25f || !(f_keep_best < fk && f_sim_best < fs)) {
                continue;
            }
            best     = &other;
            lcp_best = lcp;
        }
        if (best) {
            SLT_INF(dst, "LLAMA_SRV_COPY_OTHER: slot %d (%s, %zu tokens) shares %zu tokens with the task, this slot %zu, host cache %zu: park a copy of it\n",
                    best->id, best->is_processing() ? "generating" : "idle", best->prompt.tokens.size(), lcp_best, lcp_dst, lcp_cache);
        }
        return best;
    }

    void park_copy_of(const server_slot & src) {
        const int64_t t0 = ggml_time_us();
        const bool ok = src.prompt_save(*prompt_cache);
        SLT_INF(src, "LLAMA_SRV_COPY_OTHER: copy of %zu tokens %s in %.2f ms\n", src.prompt.tokens.size(),
                ok ? "parked in the host cache" : "NOT parked", (ggml_time_us() - t0) / 1000.0);
    }

    // save idle slots (except id_slot_keep) to the prompt cache; with a unified KV cache, also clear them
    void cache_idle_slots(int32_t id_slot_keep = -1) {
        if (!params_base.cache_idle_slots) {
            return;
        }

        for (auto & slot : slots) {
            if (slot.id != id_slot_keep && !slot.is_processing()) {
                SLT_TRC(slot, "%s", "saving idle slot to prompt cache\n");

                if (slot.prompt_save(*prompt_cache)) {
                    SLT_DBG(slot, "%s", "__TEST_TAG_CACHE_IDLE_SLOT__\n");
                    prompt_cache->update();
                }

                if (params_base.kv_unified) {
                    // [TAG_IDLE_SLOT_CLEAR]
                    slot.prompt_clear();
                }
            }
        }
    }

    // call only when the task is sure to launch on the slot
    void update_prompt_cache(server_slot & slot, const server_task & task) {
        SRV_TRC("%s", "updating prompt cache\n");

        const int64_t t_start = ggml_time_us();

        slot.prompt_save(*prompt_cache);

        const auto lora = get_task_lora(task);

        bool loaded = slot.prompt_load(*prompt_cache, task.tokens, lora);
        // unified pool: the load may need the cells of an idle slot; move those to the cache and retry
        // (upstream #30997 does the same once with cache_idle_slots(), kept below as the last fallback)
        for (int tries = 0; !loaded && params_base.kv_unified && tries < (int) slots.size() && try_clear_idle_slots(); ++tries) {
            prompt_cache->update();
            loaded = slot.prompt_load(*prompt_cache, task.tokens, lora);
            SRV_WRN("prompt cache load after evicting an idle slot: %s\n", loaded ? "ok" : "failed");
        }
        if (!loaded) {
            slot.prompt_clear();

            // with a unified KV cache, the restore can fail because idle slots still hold the cells it needs
            // the cache entry is kept on failure, so free those slots and retry once
            if (params_base.kv_unified && params_base.cache_idle_slots) {
                cache_idle_slots(slot.id);

                SLT_INF(slot, "%s", "retrying prompt restore after clearing idle slots\n");

                if (!slot.prompt_load(*prompt_cache, task.tokens, lora)) {
                    slot.prompt_clear();
                }
            }
        }

        prompt_cache->update();

        SRV_TRC("prompt cache update took %.2f ms\n", (ggml_time_us() - t_start) / 1000.0);
    }

    // return true if at least one slot has been cleared
    // TODO: improve logic
    //       - smarter decision which slot to clear (LRU or longest prompt?)
    //       - move slot to level 2 cache instead of removing?
    //       - instead of purging, try to store and resume later?
    bool try_clear_idle_slots() {
        if (!params_base.kv_unified) {
            return false;
        }

        static const bool evict_save = [] { const char * e = getenv("LLAMA_EVICT_SAVE"); return !e || atoi(e) != 0; }();

        // the least recently used idle slot that holds a prompt
        server_slot * victim = nullptr;
        for (auto & slot : slots) {
            if (slot.is_processing() || slot.prompt.n_tokens() == 0) {
                continue;
            }
            if (!victim || slot.t_last_used < victim->t_last_used) {
                victim = &slot;
            }
        }
        if (!victim) {
            return false;
        }

        if (evict_save && prompt_cache) {
            const int64_t t0 = ggml_time_us();
            if (victim->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }
            SRV_WRN("evicting slot %d with %zu tokens to the prompt cache (%.2f s)\n", victim->id,
                    victim->prompt.tokens.size(), (ggml_time_us() - t0) / 1e6);
        } else {
            SRV_WRN("purging slot %d with %zu tokens\n", victim->id, victim->prompt.tokens.size());
        }

        victim->prompt_clear();

        return true;
    }

    std::vector<common_adapter_lora_info> construct_lora_list(const std::map<int, float> & config) const {
        std::vector<common_adapter_lora_info> output = params_base.lora_adapters; // copy
        for (size_t i = 0; i < output.size(); ++i) {
            auto it = config.find(i);
            if (it != config.end()) {
                output[i].scale = it->second;
            } else {
                output[i].scale = 0.0f;
            }
        }
        return output;
    }

    // per-request lora if given, otherwise the global config
    std::vector<common_adapter_lora_info> get_task_lora(const server_task & task) const {
        return task.params.lora.empty() ? params_base.lora_adapters : construct_lora_list(task.params.lora);
    }

    bool launch_slot_with_task(server_slot & slot, server_task && task) {
        auto task_loras = get_task_lora(task);

        // the state can come from the prompt cache, so it is compared with its own lora config, not with the one of the last task
        if (!are_lora_equal(task_loras, slot.prompt.lora)) {
            // if lora has changed, check to see if the cache should be cleared
            if (lora_should_clear_cache(slot.prompt.lora, task_loras)) {
                SLT_TRC(slot, "clearing cache for lora change. %zu loras -> %zu loras\n", slot.prompt.lora.size(), task_loras.size());
                slot.prompt.clear();
            } else {
                SLT_TRC(slot, "keeping cache for alora. %zu target loras\n", task_loras.size());
            }
        }
        slot.lora = task_loras;

        // if using alora, make sure it's only a single one requested and active
        size_t alora_invocation_start = task.tokens.size();
        if (lora_all_alora(slot.lora)) {
            const auto & enabled_ids = lora_get_enabled_ids(slot.lora);
            // TODO: This will error out if a user requests two aloras, but only
            // provides the activation string for one. We could, instead search
            // for all requested alora activation strings and then either keep
            // only the last one, or reject if multiple are found.
            if (enabled_ids.size() != 1) {
                send_error(task, "Cannot run multiple aLoRAs in a single request", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            const auto & lora = slot.lora[enabled_ids[0]].ptr;

            // get the pointer and count for the invocation tokens
            const uint64_t      n_invocation_tokens = llama_adapter_get_alora_n_invocation_tokens(lora);
            const llama_token * invocation_tokens   = llama_adapter_get_alora_invocation_tokens  (lora);

            // scan backwards through the prompt tokens to find the last
            // occurrence of the invocation sequence
            int match_idx = static_cast<int>(n_invocation_tokens) - 1;
            for (int i = task.tokens.size() - 1; i >= 0; --i) {
                // the token in this position matches the next token to find in
                // the invocation sequence
                if (task.tokens[i] == invocation_tokens[match_idx]) {
                    // if it's a full match, we've found the start
                    if (match_idx == 0) {
                        alora_invocation_start = i;
                        break;
                    }
                    // otherwise, check the next token in the sequence
                    --match_idx;
                } else {
                    // no match in this position, so start looking over again
                    match_idx = static_cast<int>(n_invocation_tokens) - 1;
                }
            }

            // if the activation string is not found, disable the alora
            if (alora_invocation_start == task.tokens.size()) {
                SLT_DBG(slot, "alora %zu requested, but not found. deactivating\n", enabled_ids[0]);
                slot.lora[enabled_ids[0]].scale = 0.0f;
            } else {
                SLT_DBG(slot, "alora %zu activated starting at %zu\n", enabled_ids[0], alora_invocation_start);
                slot.alora_invocation_start = alora_invocation_start;
            }
        }

        slot.prompt.lora = slot.lora;

        if (!task.tokens.validate(ctx_tgt)) {
            send_error(task, "Prompt contains invalid tokens", ERROR_TYPE_INVALID_REQUEST);
            return false;
        }

        SLT_DBG(slot, "launching slot : %s\n", safe_json_to_str(slot.to_json()).c_str());

        if (task.type == SERVER_TASK_TYPE_TTS) {
            GGML_ASSERT(has_cap_tts()); // should already checked in route handler
            if (!slot.tts.is_supported()) {
                slot.tts.ctx.init(ctx_tgt, slot.mctx);
            }
            // mtmd_helper always re-eval the whole prompt
            slot.prompt_clear();
            task.tts_inp.data.seq_id = slot.id;
            const int32_t ret = slot.tts.ctx.set_input(task.tts_inp.get());
            if (ret == 2) {
                send_error(task, "invalid TTS input: the model may not support \"speed\", \"loudness\", \"cfg_scale\" or \"flow_steps\", see the server log", ERROR_TYPE_INVALID_REQUEST);
                return false;
            }
            if (ret != 0) {
                send_error(task, "failed to process TTS prompt", ERROR_TYPE_SERVER);
                return false;
            }
        }

        // realtime transcription: the rows come from the audio stream, the helper may bias some tokens
        if (task.type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            auto sparams = mtmd_audio_stream_params_default();
            sparams.prompt   = asr_prompt.data();
            sparams.n_prompt = asr_prompt.size();
            slot.audio_stream.reset(mtmd_audio_stream_init(mctx, sparams));
            if (!slot.audio_stream) {
                send_error(task, "failed to initialize the audio stream", ERROR_TYPE_SERVER);
                return false;
            }
            if (!asr_prompt.empty()) {
                for (const auto & b : mtmd_helper::audio_stream_logit_bias(mctx, model_tgt)) {
                    task.params.sampling.logit_bias.push_back(b);
                }
            }
        }

        // initialize samplers
        if (task.need_sampling()) {
            try {
                slot.smpl.reset(common_sampler_init(model_tgt, task.params.sampling));
            } catch (std::exception & e) {
                std::string err_msg = std::string("Failed to initialize samplers: ") + e.what();
                send_error(task, err_msg, ERROR_TYPE_INVALID_REQUEST);
                return false;
            }

            const bool need_pre_sample_logits = task.params.sampling.n_probs > 0 && !task.params.post_sampling_probs;

            bool use_backend_sampling = task.params.sampling.backend_sampling;

            // TODO: getting pre sampling logits is not yet supported with backend sampling
            use_backend_sampling &= !need_pre_sample_logits;

            // TODO: check verify if this actually works with TTS
            use_backend_sampling &= task.type != SERVER_TASK_TYPE_TTS;

            // TODO: tmp until backend sampling is fully implemented
            if (use_backend_sampling) {
                llama_set_sampler(ctx_tgt, slot.id, common_sampler_get(slot.smpl.get()));
            } else {
                llama_set_sampler(ctx_tgt, slot.id, nullptr);
            }

            SLT_TRC(slot, "sampler chain: %s\n", common_sampler_print(slot.smpl.get()).c_str());
            SLT_TRC(slot, "sampler params: \n%s\n", task.params.sampling.print().c_str());

            if (spec && !common_speculative_get_synth_probs(spec.get()).empty()) {
                const uint32_t seed = task.params.sampling.seed == LLAMA_DEFAULT_SEED
                    ? std::random_device{}()
                    : task.params.sampling.seed;
                slot.spec_synth_rng.seed(seed);
            }
        } else {
            slot.smpl.reset();
        }

        // the per-request limit takes priority over the global one
        slot.n_predict_max = task.params.n_predict != -1 ? task.params.n_predict : params_base.n_predict;

        slot.task = std::make_unique<const server_task>(std::move(task));

        if (slot.task->type == SERVER_TASK_TYPE_TTS) {
            slot.state = SLOT_STATE_PROCESSING_PROMPT;
        } else {
            slot.state = slot.task->is_child()
                ? SLOT_STATE_WAIT_OTHER // wait for the parent to process prompt
                : SLOT_STATE_STARTED;
        }

        // no prompt, the rows come from the audio stream, which audio controls reach from now on
        if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
            slot.prompt_clear();
            slot.init_sampler();
            slot.sampled = LLAMA_TOKEN_NULL;
            slot.i_batch = -1;
            slot.stats.update_prompt_start();
            slot.state = SLOT_STATE_GENERATING;
            send_partial_response(slot, {}, false, true);
        }

        // no prompt either, the session appends text and audio and asks for responses with its controls
        if (slot.task->type == SERVER_TASK_TYPE_REALTIME) {
            slot.rt = std::make_unique<server_realtime_slot>(ctx_tgt, mctx, slot.id, slot.n_ctx, slot.task->params.sampling,
                                                             queue_results, slot.task->id, slot.task->index);
            slot.prompt_clear();
            slot.stats.update_prompt_start();
            slot.state      = SLOT_STATE_GENERATING;
            slot.audio_wait = true;
            send_partial_response(slot, {}, false, true);
        }

        // reset server kill-switch counter
        n_empty_consecutive = 0;

        SLT_INF(slot, "processing task, is_child = %d\n", slot.task->is_child());
        return true;
    }

    bool process_token(completion_token_output & result, server_slot & slot) {
        // remember which tokens were sampled - used for repetition penalties during sampling
        const std::string token_str = result.text_to_send;
        slot.sampled = result.tok;

        slot.generated.append(token_str, result.tok);
        if (slot.task->params.return_tokens) {
            slot.generated_tokens.push_back(result.tok);
        }
        slot.has_next_token = true;

        // check if there is incomplete UTF-8 character at the end
        bool incomplete = validate_utf8(slot.generated.text) < slot.generated.text.size();

        // search stop word and delete it
        if (!incomplete) {
            size_t pos = std::min(slot.n_sent_text, slot.generated.text.size());

            const std::string str_test = slot.generated.text.substr(pos);
            bool send_text = true;

            size_t stop_pos = slot.find_stopping_strings(str_test, token_str.size(), true);
            if (stop_pos != std::string::npos) {
                slot.generated.truncate(pos + stop_pos);
                pos = std::min(slot.n_sent_text, slot.generated.text.size());
            } else if (slot.has_next_token && !llama_vocab_is_eog(vocab, result.tok) ) {
                stop_pos = slot.find_stopping_strings(str_test, token_str.size(), false);
                send_text = stop_pos == std::string::npos;
            }

            // check if there is any token to predict
            if (send_text) {
                // no send the stop word in the response
                result.text_to_send = slot.generated.text.substr(pos, std::string::npos);
                slot.n_sent_text += result.text_to_send.size();
                // add the token to slot queue and cache
            } else {
                result.text_to_send = "";
            }

            slot.add_token(result);
            if (slot.task->params.stream) {
                send_partial_response(slot, result, false);
            }
        }

        if (incomplete) {
            slot.has_next_token = true;
        }

        // if context shifting is disabled, make sure that we don't run out of context
        if (!params_base.ctx_shift && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
            slot.truncated      = true;
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped due to running out of context capacity, prompt.n_tokens() = %d, task.n_tokens = %d, n_gen = %d, n_ctx = %d\n",
                    slot.prompt.n_tokens(), slot.task->n_tokens(), (int) slot.stats.n_gen, slot.n_ctx);
        }

        // check the limits
        if (slot.stats.n_gen > 0 && slot.has_next_token && !slot.has_budget()) {
            slot.stop           = STOP_TYPE_LIMIT;
            slot.has_next_token = false;

            SLT_DBG(slot, "stopped by limit, n_gen = %d, n_predict = %d\n", (int) slot.stats.n_gen, slot.task->params.n_predict);
        }

        if (slot.has_new_line) {
            // require that each new line has a whitespace prefix (i.e. indentation) of at least slot.params.n_indent
            if (slot.task->params.n_indent > 0) {
                // check the current indentation
                // TODO: improve by not doing it more than once for each new line
                if (slot.last_nl_pos > 0) {
                    size_t pos = slot.last_nl_pos;

                    int n_indent = 0;
                    while (pos < slot.generated.text.size() && (slot.generated.text[pos] == ' ' || slot.generated.text[pos] == '\t')) {
                        n_indent++;
                        pos++;
                    }

                    if (pos < slot.generated.text.size() && n_indent < slot.task->params.n_indent) {
                        slot.stop           = STOP_TYPE_LIMIT;
                        slot.has_next_token = false;

                        // cut the last line
                        slot.generated.truncate(pos);

                        SLT_DBG(slot, "stopped by indentation limit, n_gen = %d, n_indent = %d\n", (int) slot.stats.n_gen, n_indent);
                    }
                }

                // find the next new line
                {
                    const size_t pos = slot.generated.text.find('\n', slot.last_nl_pos);

                    if (pos != std::string::npos) {
                        slot.last_nl_pos = pos + 1;
                    }
                }
            }
        }

        // check if there is a new line in the generated text
        if (result.text_to_send.find('\n') != std::string::npos) {
            slot.has_new_line = true;

            // if we have seen a new line, we stop after a certain time limit, but only upon another new line
            if (slot.task->params.t_max_predict_ms > 0 && slot.stats.t_gen_ms() > slot.task->params.t_max_predict_ms) {
                slot.stop           = STOP_TYPE_LIMIT;
                slot.has_next_token = false;

                SLT_DBG(slot, "stopped by time limit, n_gen = %d, t_max_predict_ms = %d ms\n", (int) slot.stats.n_gen, (int) slot.task->params.t_max_predict_ms);
            }
        }

        if (llama_vocab_is_eog(vocab, result.tok)) {
            slot.stop           = STOP_TYPE_EOS;
            slot.has_next_token = false;

            SLT_DBG(slot, "%s", "stopped by EOS\n");
        }

        SLT_DBG(slot, "n_gen = %d, n_remaining = %d, next token: %5d '%s'\n", (int) slot.stats.n_gen, slot.n_remaining(), result.tok, token_str.c_str());

        return slot.has_next_token; // continue
    }

    void populate_token_probs(const server_slot & slot, completion_token_output & result, bool post_sampling, bool special, int idx) const {
        const size_t n_probs_request = slot.task->params.sampling.n_probs;

        if (post_sampling) {
            const auto * cur_p = common_sampler_get_candidates(slot.smpl.get(), true);
            const size_t max_probs = cur_p->size;
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                if (cur_p->data[i].id == result.tok) {
                    result.prob = cur_p->data[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                // Some samplers do return 0.0 probabilities, others don't.
                // Filter 0.0 probailities, to ensure the behavior is consistent.
                if (cur_p->data[i].p == 0.0) {
                    break;
                }

                result.probs.push_back({
                    cur_p->data[i].id,
                    common_token_to_piece(ctx_tgt, cur_p->data[i].id, special),
                    cur_p->data[i].p
                });
            }
        } else {
            std::vector<llama_token_data> cur = get_token_probabilities(ctx_tgt, idx, n_probs_request);
            const size_t max_probs = cur.size();
            const size_t n_probs = std::min(max_probs, n_probs_request);

            // set probability for sampled token
            for (size_t i = 0; i < max_probs; i++) {
                // set probability for sampled token
                if (cur[i].id == result.tok) {
                    result.prob = cur[i].p;
                    break;
                }
            }

            // set probability for top n_probs tokens
            result.probs.reserve(n_probs);
            for (size_t i = 0; i < n_probs; i++) {
                result.probs.push_back({
                    cur[i].id,
                    common_token_to_piece(ctx_tgt, cur[i].id, special),
                    cur[i].p
                });
            }
        }
    }

    void send_error(const server_task & task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(task.id, error, type);
    }

    void send_error(const server_slot & slot, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER) {
        send_error(slot.task->id, error, type, slot.task->n_tokens(), slot.n_ctx);
    }

    void send_error(const int id_task, const std::string & error, const enum error_type type = ERROR_TYPE_SERVER, const int32_t n_prompt_tokens = 0, const int32_t n_ctx = 0) {
        SRV_ERR("task id = %d, error: %s\n", id_task, error.c_str());

        if (type == ERROR_TYPE_EXCEED_CONTEXT_SIZE) {
            GGML_ASSERT(n_ctx > 0 && n_prompt_tokens > 0);
        }

        auto res = std::make_unique<server_task_result_error>();
        res->id              = id_task;
        res->err_type        = type;
        res->err_msg         = error;
        res->n_prompt_tokens = n_prompt_tokens;
        res->n_ctx           = n_ctx;

        queue_results.send(std::move(res));
    }

    void send_partial_response(server_slot & slot, const completion_token_output & tkn, bool is_progress, bool is_begin = false) {
        auto res = std::make_unique<server_task_result_cmpl_partial>();

        res->id    = slot.task->id;
        res->index = slot.task->index;

        if (is_progress) {
            res->is_progress        = true;
            res->progress.total     = slot.task->n_tokens();
            res->progress.cache     = slot.stats.n_prompt_cached;
            res->progress.processed = slot.prompt.tokens.size();
            res->progress.time_ms   = slot.stats.t_elapsed_us() / 1000;
        }
        if (is_begin) {
            res->is_begin = true;
        } else {
            res->content = slot.generated.substr(slot.n_sent_text - tkn.text_to_send.size(), tkn.text_to_send.size());
            res->tokens.assign(1, tkn.tok);
        }

        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            res->prob_output = tkn; // copy the token probs
        }

        // populate timings if this is final response or timings_per_token is enabled
        if (slot.stop != STOP_TYPE_NONE || slot.task->params.timings_per_token) {
            res->stats = slot.stats;
        }

        queue_results.send(std::move(res));
    }

    void send_tts_result(server_slot & slot, int32_t sample_rate, const char * data, size_t data_len, bool final) {
        auto res = std::make_unique<server_task_result_tts>();

        res->id          = slot.task->id;
        res->index       = slot.task->index;
        res->sample_rate = sample_rate;
        res->audio.assign(data, data_len);
        res->final       = final;

        queue_results.send(std::move(res));
    }

    void send_final_response(server_slot & slot) {
        auto res = std::make_unique<server_task_result_cmpl_final>();

        res->id      = slot.task->id;
        res->id_slot = slot.id;

        res->index = slot.task->index;

        // keep copy of last generated text for debugging purposes
        if (slots_debug) {
            slot.debug_generated_text = slot.generated.text;
        }

        // in stream mode, content and tokens are already in last partial chunk
        if (slot.task->params.stream) {
            res->content     = {};
            res->tokens      = llama_tokens{};
        } else {
            res->content     = std::move(slot.generated);
            res->tokens      = std::move(slot.generated_tokens);
        }
        res->stats           = slot.stats;
        res->prompt          = slot.task->tokens.detokenize(ctx_tgt, true);
        res->response_fields = std::move(slot.task->params.response_fields);

        res->truncated             = slot.truncated;
        res->n_decoded             = slot.stats.n_gen;
        res->n_prompt_tokens       = slot.task->n_tokens();
        res->n_prompt_tokens_cache = slot.stats.n_prompt_cached;
        res->n_tokens_cached       = slot.prompt.n_tokens();
        res->has_new_line          = slot.has_new_line;
        res->stopping_word         = slot.stopping_word;
        res->stop                  = slot.stop;
        res->post_sampling_probs   = slot.task->params.post_sampling_probs;

        res->verbose           = slot.task->params.verbose;
        res->stream            = slot.task->params.stream;
        res->include_usage     = slot.task->params.include_usage;
        res->res_type          = slot.task->params.res_type;
        res->oaicompat_model   = slot.task->params.oaicompat_model;
        res->oaicompat_cmpl_id = slot.task->params.oaicompat_cmpl_id;

        // populate res.probs_output
        if (slot.task->params.sampling.n_probs > 0) {
            if (!slot.task->params.stream && slot.stop == STOP_TYPE_WORD) {
                const llama_tokens stop_word_toks = common_tokenize(ctx_tgt, slot.stopping_word, false);

                size_t safe_offset = std::min(slot.generated_token_probs.size(), stop_word_toks.size());
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end() - safe_offset);
            } else {
                res->probs_output = std::vector<completion_token_output>(
                        slot.generated_token_probs.begin(),
                        slot.generated_token_probs.end());
            }
        }

        res->generation_params = slot.task->params; // copy the parameters

        queue_results.send(std::move(res));
    }

    void send_embedding(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_embd>();
        res->id        = slot.task->id;
        res->index     = slot.task->index;
        res->n_tokens  = slot.task->n_tokens();
        res->res_type  = slot.task->params.res_type;

        const int n_embd_out = llama_model_n_embd_out(model_tgt);

        std::vector<float> embd_res(n_embd_out, 0.0f);

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = nullptr;
            if (llama_pooling_type(slot.ctx_tgt) == LLAMA_POOLING_TYPE_NONE) {
                embd = llama_get_embeddings_ith(slot.ctx_tgt, i);
            } else {
                embd = llama_get_embeddings_seq(slot.ctx_tgt, batch.tokens[i].seq_id);
            }

            if (embd == nullptr) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->embedding.push_back(std::vector<float>(n_embd_out, 0.0f));
                continue;
            }

            // normalize only when there is pooling
            if (llama_pooling_type(slot.ctx_tgt) != LLAMA_POOLING_TYPE_NONE) {
                common_embd_normalize(embd, embd_res.data(), n_embd_out, slot.task->params.embd_normalize);
                res->embedding.push_back(embd_res);
                break;
            }

            res->embedding.emplace_back(embd, embd + n_embd_out);
        }

        SLT_DBG(slot, "%s", "sending embeddings\n");

        queue_results.send(std::move(res));
    }

    void send_decision(const server_slot & slot, const common_batch & batch, int32_t i_batch) {
        auto res = std::make_unique<server_task_result_decision>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        const auto & decision = slot.task->decision;

        if (decision.pooled) {
            const float * embd = llama_get_embeddings_seq(slot.ctx_tgt, slot.id);
            if (embd == nullptr) {
                send_error(slot, "failed to get the class scores", ERROR_TYPE_SERVER);
                return;
            }
            res->scores.assign(embd, embd + llama_model_n_embd_out(model_tgt));
        } else if (!decision.labels.empty()) {
            const int32_t n_vocab = llama_vocab_n_tokens(vocab);
            const size_t  n_out   = decision.label_groups.empty() ? decision.labels.size() : decision.label_groups.size();
            GGML_ASSERT(decision.label_pos.empty() || decision.label_pos.size() == n_out);
            size_t i = 0;
            for (size_t o = 0; o < n_out; o++) {
                const int32_t i_out  = decision.label_pos.empty() ? i_batch : i_batch - (slot.task->n_tokens() - 1 - decision.label_pos[o]);
                const float * logits = llama_get_logits_ith(slot.ctx_tgt, i_out);
                if (logits == nullptr) {
                    send_error(slot, "failed to get logits", ERROR_TYPE_SERVER);
                    return;
                }
                const size_t n = decision.label_groups.empty() ? 1 : decision.label_groups[o];
                GGML_ASSERT(n > 0 && i + n <= decision.labels.size());
                float score = -INFINITY;
                for (size_t j = i; j < i + n; j++) {
                    GGML_ASSERT(decision.labels[j] >= 0 && decision.labels[j] < n_vocab);
                    score = std::max(score, logits[decision.labels[j]]);
                }
                res->scores.push_back(score);
                i += n;
            }
        } else {
            // the outputs of this slot in this batch are the last tokens of the prompt
            std::vector<int32_t> idx;
            for (int i = 0; i < batch.size(); ++i) {
                if (batch.tokens[i].output && batch.tokens[i].seq_id == slot.id) {
                    idx.push_back(i);
                }
            }
            const int32_t pos_first = slot.prompt.n_tokens() - (int32_t) idx.size();
            auto get_embd = [&](int32_t pos) -> const float * {
                const int32_t i = pos - pos_first;
                return i >= 0 && i < (int32_t) idx.size() ? llama_get_embeddings_ith(slot.ctx_tgt, idx[i]) : nullptr;
            };

            // joint head (decision model): one score per option span
            for (size_t i = 0; i < decision.span_types.size(); i++) {
                if (decision.span_types[i] != LLAMA_POOL_SPAN_TYPE_DECISION_OPTION) {
                    continue;
                }
                const float * embd = llama_get_embeddings_pool_span(slot.ctx_tgt, i + 1);
                if (embd == nullptr) {
                    send_error(slot, "failed to get embeddings", ERROR_TYPE_SERVER);
                    return;
                }
                res->scores.push_back(embd[0]);
            }

            const int32_t n_embd_out = llama_model_n_embd_out(model_tgt);
            const int32_t n_pointer  = n_embd_out / 2;
            const float * embd_q = decision.pointer >= 0 ? get_embd(decision.pointer) : nullptr;
            GGML_ASSERT(decision.column >= 0 && decision.column < n_embd_out);

            for (const int32_t marker : decision.markers) {
                const float * embd = get_embd(marker);
                if (embd == nullptr || (decision.pointer >= 0 && embd_q == nullptr)) {
                    send_error(slot, "failed to get embeddings, the question and its options must fit in one batch", ERROR_TYPE_SERVER);
                    return;
                }
                if (decision.pointer < 0) {
                    res->scores.push_back(embd[decision.column]);
                    continue;
                }
                float dot = 0.0f;
                for (int32_t i = 0; i < n_pointer; i++) {
                    dot += embd_q[i] * embd[n_pointer + i];
                }
                res->scores.push_back(dot / sqrtf((float) n_pointer));
            }
        }

        SLT_DBG(slot, "%s", "sending decision result\n");

        queue_results.send(std::move(res));
    }

    void send_rerank(const server_slot & slot, const common_batch & batch) {
        auto res = std::make_unique<server_task_result_rerank>();
        res->id       = slot.task->id;
        res->index    = slot.task->index;
        res->n_tokens = slot.task->n_tokens();

        for (int i = 0; i < batch.size(); ++i) {
            if (!batch.tokens[i].output || batch.tokens[i].seq_id != slot.id) {
                continue;
            }

            const float * embd = llama_get_embeddings_seq(ctx_tgt, batch.tokens[i].seq_id);
            if (embd == NULL) {
                embd = llama_get_embeddings_ith(ctx_tgt, i);
            }

            if (embd == NULL) {
                SLT_ERR(slot, "failed to get embeddings, token = %d, seq_id = %d\n", batch.tokens[i].id, batch.tokens[i].seq_id);

                res->score = -1e6;
                continue;
            }

            res->score = embd[0];
        }

        SLT_DBG(slot, "sending rerank result, res.score = %f\n", res->score);

        queue_results.send(std::move(res));
    }

    //
    // Functions to process the task
    //

    // tokenize the input if it's set by CLI, return false on error
    bool tokenize_cli_input(server_task & task) {
        try {
            auto & prompt = task.cli_prompt;
            if (mctx != nullptr) {
                task.tokens = process_mtmd_prompt(mctx, prompt, task.cli_files, init_opt);
            } else {
                task.tokens = std::move(tokenize_input_prompts(vocab, mctx, prompt, true, true, init_opt)[0]);
            }
            task.cli_prompt.clear();
            task.cli_files.clear();
        } catch (const std::exception & e) {
            send_error(task, std::string("Failed to format input: ") + e.what(), ERROR_TYPE_INVALID_REQUEST);
            return false;
        }
        return true;
    }

    std::vector<server_slot *> get_free_slots(size_t n_slots_needed, int exclude_id_slot) {
        std::vector<server_slot *> free_slots;
        for (int id : slot_sched.get_free_slots(get_slot_infos(), n_slots_needed, exclude_id_slot)) {
            free_slots.push_back(get_slot_by_id(id));
        }
        return free_slots;
    }

    // launch multiple slots for parent + child tasks
    bool launch_slots_with_parent_task(server_slot & parent_slot, std::vector<server_slot *> & child_slots, server_task && parent_task) {
        GGML_ASSERT(!parent_slot.is_processing());
        GGML_ASSERT(parent_task.is_parent());
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());

        int id_parent = parent_task.id;

        SRV_TRC("launching slots for parent task id_task = %d with %zu child tasks\n", id_parent, parent_task.child_tasks.size());

        // to be called in case of failure to release all launched slots
        auto release_slots = [this, id_parent]() {
            for (auto & slot : slots) {
                if (slot.is_processing() && (
                        slot.task->id == id_parent ||
                        slot.task->id_parent == id_parent
                )) {
                    slot.release();
                }
            }
        };

        // launch all child tasks first
        size_t idx = 0;
        GGML_ASSERT(child_slots.size() == parent_task.child_tasks.size());
        for (auto * slot : child_slots) {
            // keep the state that the child task is about to overwrite
            if (prompt_cache && slot->prompt_save(*prompt_cache)) {
                prompt_cache->update();
            }

            int id_child = parent_task.child_tasks[idx].id;
            if (!launch_slot_with_task(*slot, std::move(parent_task.child_tasks[idx]))) {
                SRV_ERR("failed to launch slot with child task, id_task = %d\n", id_child);
                release_slots();
                return false;
            }
            idx++;
        }

        // finally, launch the parent task
        if (!launch_slot_with_task(parent_slot, std::move(parent_task))) {
            SRV_ERR("failed to launch slot with task, id_task = %d\n", id_parent);
            release_slots();
            return false;
        }

        return true;
    }

    // n_tokens_cur: the number of tokens added to the batch for the current slot
    void create_checkpoint(server_slot & slot, const int64_t n_tokens_cur, llama_pos pos_min, llama_pos pos_max) {
        const int id_task = slot.task->id;

        // evict checkpoints within min-step of a previous checkpoint, unless they were
        // created by the current task
        // only when the list is full, otherwise short prompts keep just the oldest checkpoint
        int64_t last = -1;
        for (auto it = slot.prompt.checkpoints.begin();
                slot.prompt.checkpoints.size() + 1 >= (size_t) params_base.n_ctx_checkpoints &&
                it != slot.prompt.checkpoints.end(); ) {
            const auto & cur = **it;
            if (cur.id_task != id_task && last >= 0 && cur.n_tokens <= last + params_base.checkpoint_min_step) {
                SLT_TRC(slot, "erasing context checkpoint too close to an earlier one (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                        cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

                it = slot.prompt.checkpoints.erase(it);
                continue;
            }

            last = cur.n_tokens;
            ++it;
        }

        while (slot.prompt.checkpoints.size() >= (size_t) params_base.n_ctx_checkpoints) {
            // make room for the new checkpoint, if needed
            const auto & cur = *slot.prompt.checkpoints.front();

            SLT_WRN(slot, "erasing old context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                    cur.pos_min, cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);

            slot.prompt.checkpoints.erase(slot.prompt.checkpoints.begin());
        }

        // replace an existing checkpoint at the same n_tokens instead of appending a duplicate
        {
            const int64_t n_tokens_new = slot.prompt.n_tokens() - n_tokens_cur;
            for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end(); ) {
                if ((*it)->n_tokens == n_tokens_new) {
                    SLT_TRC(slot, "superseding context checkpoint at n_tokens = %" PRId64 "\n", (*it)->n_tokens);
                    it = slot.prompt.checkpoints.erase(it);
                } else {
                    ++it;
                }
            }
        }

        auto ckpt = std::make_shared<common_prompt_checkpoint>();
        auto & cur = *ckpt;

        cur.id_task = id_task;

        // [TAG_CHECKPOINTS_FIX_POS_MIN]
        // TODO: here we incorrectly deterimne that the saved checkpoint data covers the [pos_min, pos_max] range
        //       this is not true for SWA models: https://github.com/ggml-org/llama.cpp/pull/24411#issuecomment-4677983225
        cur.update_pos(slot.prompt.n_tokens() - n_tokens_cur, pos_min, pos_max);

        cur.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        cur.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        // stash the draft's speculative state with the checkpoint
        common_speculative_get_state(spec.get(), slot.id, cur.data_spec);

        slot.prompt.checkpoints.push_back(std::move(ckpt));

        SLT_TRC(slot,
                "created context checkpoint %d of %d (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", size = %.3f MiB)\n",
                (int) slot.prompt.checkpoints.size(), params_base.n_ctx_checkpoints, cur.pos_min,
                cur.pos_max, cur.n_tokens, (float) cur.size() / 1024 / 1024);
    }

    // checkpoints are appended to the slot save file, after the llama state payload
    // they cannot be recreated from the final state alone (a recurrent state cannot be rewound)
    static constexpr uint32_t SLOT_CKPT_MAGIC   = 0x504b4353; // "SCKP"
    static constexpr uint32_t SLOT_CKPT_VERSION = 1;

    static bool ckpt_read(std::ifstream & ifs, void * dst, size_t size, size_t & n_read) {
        if (!ifs.read((char *) dst, size)) {
            return false;
        }
        n_read += size;
        return true;
    }

    template <typename Buf>
    static bool ckpt_read_buf(std::ifstream & ifs, Buf & buf, size_t n_avail, size_t & n_read) {
        uint64_t n = 0;
        // check the size against the bytes left in the file before allocating, the size field may be corrupted
        if (!ckpt_read(ifs, &n, sizeof(n), n_read) || n > n_avail - n_read) {
            return false;
        }
        buf.resize(n);
        return n == 0 || ckpt_read(ifs, buf.data(), n, n_read);
    }

    static void ckpt_write(std::ofstream & ofs, const void * src, size_t size, size_t & n_written) {
        ofs.write((const char *) src, size);
        n_written += size;
    }

    template <typename Buf>
    static void ckpt_write_buf(std::ofstream & ofs, const Buf & buf, size_t & n_written) {
        const uint64_t n = buf.size();
        ckpt_write(ofs, &n, sizeof(n), n_written);
        if (n > 0) {
            ckpt_write(ofs, buf.data(), n, n_written);
        }
    }

    // returns false if the appendix could not be written completely
    bool save_slot_checkpoints(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        if (slot.prompt.checkpoints.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_CKPT_MAGIC;
        const uint32_t version = SLOT_CKPT_VERSION;
        const uint32_t count   = (uint32_t) slot.prompt.checkpoints.size();
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write(ofs, &count,   sizeof(count),   n_written);
        for (const auto & ckpt : slot.prompt.checkpoints) {
            const auto & cur = *ckpt;
            ckpt_write(ofs, &cur.n_tokens, sizeof(cur.n_tokens), n_written);
            ckpt_write(ofs, &cur.pos_min,  sizeof(cur.pos_min),  n_written);
            ckpt_write(ofs, &cur.pos_max,  sizeof(cur.pos_max),  n_written);
            ckpt_write_buf(ofs, cur.data_tgt,  n_written);
            ckpt_write_buf(ofs, cur.data_dft,  n_written);
            ckpt_write_buf(ofs, cur.data_spec, n_written);
        }
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append context checkpoints to '%s' - the appendix is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended %u context checkpoint(s) (%.3f MiB) to '%s'\n",
                count, (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable appendix
    size_t load_slot_checkpoints(const std::string & filepath, size_t offset, server_slot & slot) const {
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset; // bytes after the llama state payload
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        uint32_t count   = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_CKPT_MAGIC) {
            return 0;
        }
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_CKPT_VERSION ||
            !ckpt_read(ifs, &count,   sizeof(count),   n_read)) {
            SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        std::list<std::shared_ptr<common_prompt_checkpoint>> checkpoints;
        for (uint32_t i = 0; i < count; ++i) {
            auto ckpt = std::make_shared<common_prompt_checkpoint>();
            auto & cur = *ckpt;
            cur.id_task = -1; // not created by a task - marks a checkpoint restored from a slot file
            if (!ckpt_read(ifs, &cur.n_tokens, sizeof(cur.n_tokens), n_read) ||
                !ckpt_read(ifs, &cur.pos_min,  sizeof(cur.pos_min),  n_read) ||
                !ckpt_read(ifs, &cur.pos_max,  sizeof(cur.pos_max),  n_read) ||
                !ckpt_read_buf(ifs, cur.data_tgt,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_dft,  n_avail, n_read) ||
                !ckpt_read_buf(ifs, cur.data_spec, n_avail, n_read)) {
                SLT_WRN(slot, "truncated context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            // a saved checkpoint always holds a target state - an empty blob would roll back without restoring anything
            if (cur.data_tgt.empty()) {
                SLT_WRN(slot, "invalid context checkpoint appendix in '%s' - ignored\n", filepath.c_str());
                return 0;
            }
            checkpoints.push_back(std::move(ckpt));
            if (checkpoints.size() > (size_t) params_base.n_ctx_checkpoints) {
                checkpoints.pop_front();
            }
        }
        // the slot file does not check the draft context - test-load one draft checkpoint, drop the draft data if it does not fit
        if (ctx_dft != nullptr && !checkpoints.empty() && !checkpoints.back()->data_dft.empty()) {
            const bool ok = checkpoints.back()->load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
            if (!ok) {
                SLT_WRN(slot, "draft context checkpoint data in '%s' does not match the draft context - dropped\n", filepath.c_str());
                for (auto & cur : checkpoints) {
                    cur->clear_dft();
                }
            }
        }
        slot.prompt.checkpoints.assign(checkpoints.begin(), checkpoints.end());
        SLT_INF(slot, "restored %zu context checkpoint(s) from '%s'\n", slot.prompt.checkpoints.size(), filepath.c_str());
        return n_read;
    }

    // the live draft state follows the checkpoints: the full draft context and the speculative state
    // the llama state payload holds the target context only
    static constexpr uint32_t SLOT_DRAFT_MAGIC   = 0x54464453; // "SDFT"
    static constexpr uint32_t SLOT_DRAFT_VERSION = 1;

    // returns false if the draft state could not be written completely
    bool save_slot_draft(const std::string & filepath, const server_slot & slot, size_t & n_written) const {
        n_written = 0;
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (ctx_dft != nullptr) {
            data_dft.resize(llama_state_seq_get_size_ext(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_NONE));
            llama_state_seq_get_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE);
        }
        common_speculative_get_state(spec.get(), slot.id, data_spec);
        if (data_dft.empty() && data_spec.empty()) {
            return true;
        }
        std::ofstream ofs(filepath, std::ios::binary | std::ios::app);
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s'\n", filepath.c_str());
            return false;
        }
        const uint32_t magic   = SLOT_DRAFT_MAGIC;
        const uint32_t version = SLOT_DRAFT_VERSION;
        ckpt_write(ofs, &magic,   sizeof(magic),   n_written);
        ckpt_write(ofs, &version, sizeof(version), n_written);
        ckpt_write_buf(ofs, data_dft,  n_written);
        ckpt_write_buf(ofs, data_spec, n_written);
        ofs.flush();
        if (!ofs) {
            SLT_WRN(slot, "failed to append the draft state to '%s' - the draft state is incomplete\n", filepath.c_str());
            return false;
        }
        SLT_INF(slot, "appended the draft state (%.3f MiB) to '%s'\n", (float) n_written / 1024 / 1024, filepath.c_str());
        return true;
    }

    // returns the number of bytes consumed, 0 if there is no usable draft state
    // the draft starts empty unless the file holds a draft state that fits the draft context
    size_t load_slot_draft(const std::string & filepath, size_t offset, server_slot & slot) const {
        if (ctx_dft != nullptr) {
            llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
        }
        std::ifstream ifs(filepath, std::ios::binary | std::ios::ate);
        const size_t file_size = ifs ? (size_t) ifs.tellg() : 0;
        if (!ifs || file_size < offset || !ifs.seekg(offset)) {
            return 0;
        }
        const size_t n_avail = file_size - offset;
        size_t n_read = 0;
        uint32_t magic   = 0;
        uint32_t version = 0;
        if (!ckpt_read(ifs, &magic, sizeof(magic), n_read) || magic != SLOT_DRAFT_MAGIC) {
            return 0;
        }
        std::vector<uint8_t> data_dft;
        std::vector<uint8_t> data_spec;
        if (!ckpt_read(ifs, &version, sizeof(version), n_read) || version != SLOT_DRAFT_VERSION ||
            !ckpt_read_buf(ifs, data_dft,  n_avail, n_read) ||
            !ckpt_read_buf(ifs, data_spec, n_avail, n_read)) {
            SLT_WRN(slot, "invalid draft state in '%s' - ignored\n", filepath.c_str());
            return 0;
        }
        if (!data_dft.empty()) {
            if (ctx_dft == nullptr ||
                llama_state_seq_set_data_ext(ctx_dft, data_dft.data(), data_dft.size(), slot.id, LLAMA_STATE_SEQ_FLAGS_NONE) != data_dft.size()) {
                if (ctx_dft != nullptr) {
                    llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, -1, -1);
                }
                SLT_WRN(slot, "draft state in '%s' does not match the draft context - dropped\n", filepath.c_str());
                return n_read;
            }
        }
        if (!data_spec.empty()) {
            common_speculative_set_state(spec.get(), slot.id, data_spec);
        }
        SLT_INF(slot, "restored the draft state (%.3f MiB) from '%s'\n", (float) n_read / 1024 / 1024, filepath.c_str());
        return n_read;
    }

    // returns false to decline the task, it is offered again after the decode is done
    bool process_single_task(server_task && task, bool is_yielding) {
        // while yielding, an encode / decode is running and only reading the server state is safe
        if (is_yielding && task.type != SERVER_TASK_TYPE_METRICS && task.type != SERVER_TASK_TYPE_SLOT_GET) {
            SRV_DBG("decoding, decline task, id_task = %d\n", task.id);
            return false;
        }

        switch (task.type) {
            case SERVER_TASK_TYPE_COMPLETION:
            case SERVER_TASK_TYPE_INFILL:
            case SERVER_TASK_TYPE_TRANSCRIBE_RT:
            case SERVER_TASK_TYPE_REALTIME:
            case SERVER_TASK_TYPE_EMBEDDING:
            case SERVER_TASK_TYPE_RERANK:
            case SERVER_TASK_TYPE_TTS:
            case SERVER_TASK_TYPE_DECISION:
                {
                    if (task.need_sampling() && !decision.can_generate()) {
                        send_error(task, "This model is a decision model without text generation, use /v1/systemone", ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    // special case: if input is provided via CLI, tokenize it first
                    // otherwise, no need to tokenize as it's already done inside the HTTP thread
                    if (task.cli) {
                        if (!tokenize_cli_input(task)) {
                            break;
                        }
                    }

                    const int id_task = task.id;

                    // srv-sched: hold it until all tasks of this queue drain are known (bm_flush)
                    if (bm_queue_mode() > 0 && !bm_flushing && task.id_slot == -1 && !task.is_parent() &&
                        (task.type == SERVER_TASK_TYPE_COMPLETION || task.type == SERVER_TASK_TYPE_INFILL)) {
                        bm_pending.push_back(std::move(task));
                        break;
                    }

                    const auto plan = slot_sched.select(get_slot_infos(), task, get_task_lora(task), prompt_cache.get());

                    server_slot * slot = plan.id_slot == -1 ? nullptr : get_slot_by_id(plan.id_slot);

                    //
                    // slot scheduling logic
                    //

                    if (slot == nullptr) {
                        // if no slot is available, we defer this task for processing later
                        SRV_DBG("no slot is available, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", id_task);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    std::vector<server_slot *> child_slots;
                    if (task.is_parent()) {
                        // try getting free slots for all child tasks
                        size_t n_child_tasks = task.child_tasks.size();
                        child_slots = get_free_slots(n_child_tasks, slot->id);
                        if (child_slots.size() < n_child_tasks) {
                            SRV_DBG("not enough free slots for child tasks, n_free = %zu, n_children = %zu, defer task, id_task = %d\n", child_slots.size(), n_child_tasks, id_task);
                            queue_tasks.defer(std::move(task));
                            break;
                        }
                    }

                    // the task is not deferred past this point
                    server_slot * copy_src = srv_copy_other_min() > 0 ? copy_other_source(*slot, task) : nullptr;
                    if (copy_src) {
                        park_copy_of(*copy_src);
                    }
                    if ((plan.update_cache || copy_src) && prompt_cache) {
                        update_prompt_cache(*slot, task);
                    }

                    if (task.is_parent()) {
                        if (!launch_slots_with_parent_task(*slot, child_slots, std::move(task))) {
                            SRV_ERR("failed to launch slot with parent task, id_task = %d\n", id_task);
                            break; // drop the task
                        }
                    } else if (!launch_slot_with_task(*slot, std::move(task))) {
                        SRV_ERR("failed to launch slot with task, id_task = %d\n", id_task);
                        break; // drop the task
                    }

                    cache_idle_slots();
                } break;
            case SERVER_TASK_TYPE_CANCEL:
                {
                    // srv-sched: a task still held for best-match assignment is dropped
                    bm_pending.erase(std::remove_if(bm_pending.begin(), bm_pending.end(),
                        [&](const server_task & t) { return t.id == task.id_target; }), bm_pending.end());

                    // release slot linked with the task id
                    for (auto & slot : slots) {
                        if (slot.task && slot.task->id == task.id_target) {
                            slot.release();
                            break;
                        }
                    }
                } break;
            case SERVER_TASK_TYPE_CONTROL:
                {
                    auto res = std::make_unique<server_task_result_control>();
                    res->id = task.id;

                    server_slot * slot = get_slot_by_cmpl_id(task.params.control_cmpl_id);
                    if (slot == nullptr) {
                        SRV_WRN("control %d on unknown completion id=%s, no live slot\n",
                                (int) task.params.control_action, task.params.control_cmpl_id.c_str());
                        res->success = false;
                        res->message = "no active completion for this id";
                        queue_results.send(std::move(res));
                        break;
                    }

                    if (task.params.control_action == SERVER_CONTROL_ACTION_REASONING_END) {
                        // the budget sampler only exists when reasoning control was armed
                        if (!slot->task->params.sampling.reasoning_control) {
                            res->success = false;
                            res->message = "reasoning control not enabled for this completion";
                            queue_results.send(std::move(res));
                            break;
                        }
                        // act on the live slot mid generation, never defer
                        common_sampler_reasoning_budget_force(slot->smpl.get());
                        res->success = true;
                    } else if (slot->rt) {
                        // a cancel acts now, everything else runs after what is already queued
                        if (task.params.control_action == SERVER_CONTROL_ACTION_RESPONSE_CANCEL) {
                            slot->rt->cancel();
                        } else {
                            slot->rt->push({
                                task.params.control_action,
                                std::move(task.params.control_text),
                                std::move(task.params.control_audio),
                                task.params.control_response,
                            });
                        }
                        slot->audio_wait = false;
                        res->success = true;
                    } else if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT
                            || task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END) {
                        if (!slot->audio_stream) {
                            res->success = false;
                            res->message = "not a realtime transcription slot";
                        } else {
                            auto * stream = slot->audio_stream.get();
                            if (task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_APPEND) {
                                mtmd_audio_stream_push(stream, task.params.control_audio.data(), task.params.control_audio.size());
                            } else {
                                const int32_t ret = mtmd_audio_stream_flush(stream, task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_END);
                                // a non-final commit completes its item once the rows of its audio are decoded
                                if (ret == 0 && task.params.control_action == SERVER_CONTROL_ACTION_AUDIO_COMMIT) {
                                    slot->audio_commit_rows.push_back(mtmd_audio_stream_get_n_rows_flushed(stream));
                                }
                            }
                            slot->audio_wait = false;
                            res->success = true;
                        }
                    } else {
                        res->success = false;
                        res->message = "unknown control action";
                    }

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_NEXT_RESPONSE:
                {
                    // do nothing
                } break;
            case SERVER_TASK_TYPE_METRICS:
                {
                    int n_processing_slots = 0;

                    for (server_slot & slot : slots) {
                        if (slot.is_processing()) {
                            n_processing_slots++;
                        }
                    }
                    SRV_DBG("n_processing_slots = %d\n", n_processing_slots);

                    auto res = std::make_unique<server_task_result_metrics>();
                    res->id                  = task.id;
                    res->n_processing_slots  = n_processing_slots;
                    res->n_tasks_deferred    = queue_tasks.queue_tasks_deferred_size();
                    res->metrics             = metrics;

                    if (task.metrics_reset_bucket) {
                        metrics.reset_bucket();
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_GET:
                {
                    json slots_data = json::array();

                    int n_idle_slots = 0;

                    for (server_slot & slot : slots) {
                        if (!slot.is_processing()) {
                            n_idle_slots++;
                        }

                        slots_data.push_back(slot.to_json(slots_debug == 0));
                    }
                    SRV_DBG("n_idle_slots = %d\n", n_idle_slots);

                    auto res = std::make_unique<server_task_result_slots>();
                    res->id           = task.id;
                    res->slots_data   = std::move(slots_data);
                    res->n_idle_slots = n_idle_slots;

                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_SAVE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    std::vector<char> packed;
                    try {
                        packed = slot->prompt.tokens.serialize();
                    } catch (const std::exception & err) {
                        send_error(task, err.what(), ERROR_TYPE_NOT_SUPPORTED);
                        break;
                    }

                    GGML_ASSERT(packed.size() % sizeof(llama_token) == 0);
                    const size_t nwrite = llama_state_seq_save_file(
                        ctx_tgt, filepath.c_str(), slot->id,
                        reinterpret_cast<const llama_token *>(packed.data()), packed.size() / sizeof(llama_token));
                    if (nwrite == 0) {
                        send_error(task, "Unable to save slot", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_ckpt = 0;
                    if (!save_slot_checkpoints(filepath, *slot, nwrite_ckpt)) {
                        send_error(task, "Unable to save slot: incomplete context checkpoints", ERROR_TYPE_SERVER);
                        break;
                    }

                    size_t nwrite_dft = 0;
                    if (!save_slot_draft(filepath, *slot, nwrite_dft)) {
                        send_error(task, "Unable to save slot: incomplete draft state", ERROR_TYPE_SERVER);
                        break;
                    }

                    const int64_t t_end = ggml_time_us();
                    const double t_save_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = true;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nwrite + nwrite_ckpt + nwrite_dft;
                    res->t_ms     = t_save_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_RESTORE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    const int64_t t_start = ggml_time_us();

                    std::string filename = task.slot_action.filename;
                    std::string filepath = task.slot_action.filepath;

                    size_t nread = 0;
                    try {
                        size_t n_packed = 0;
                        llama_tokens packed;
                        nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, nullptr, 0, &n_packed);
                        if (nread != 0) {
                            packed.resize(std::max<size_t>(1, n_packed));
                            nread = llama_state_seq_load_file(ctx_tgt, filepath.c_str(), slot->id, packed.data(), packed.size(), &n_packed);
                        }
                        if (nread == 0) {
                            throw std::runtime_error("No available space in KV cache or invalid slot save file");
                        }
                        packed.resize(n_packed);

                        server_tokens restored = server_tokens::deserialize(packed, mctx != nullptr);

                        if (restored.size() > (size_t) slot->n_ctx) {
                            throw std::runtime_error("Restored prompt does not fit in the slot context");
                        }

                        if (!restored.validate(ctx_tgt)) {
                            throw std::runtime_error("Invalid tokens in slot save file");
                        }

                        slot->prompt.clear();
                        slot->prompt.tokens = std::move(restored);
                    } catch (const std::exception & err) {
                        slot->prompt_clear();
                        send_error(task, std::string("Unable to restore slot: ") + err.what(), ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }

                    // nread is the end offset of the llama state payload within the file
                    const size_t nread_ckpt = load_slot_checkpoints(filepath, nread, *slot);
                    const size_t nread_dft  = load_slot_draft(filepath, nread + nread_ckpt, *slot);

                    const int64_t t_end = ggml_time_us();
                    const double t_restore_ms = (t_end - t_start) / 1000.0;

                    auto res = std::make_unique<server_task_result_slot_save_load>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->filename = filename;
                    res->is_save  = false;
                    res->n_tokens = slot->prompt.tokens.size();
                    res->n_bytes  = nread + nread_ckpt + nread_dft;
                    res->t_ms     = t_restore_ms;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SLOT_ERASE:
                {
                    const int id_slot = task.slot_action.id_slot;
                    server_slot * slot = get_slot_by_id(id_slot);
                    if (slot == nullptr) {
                        send_error(task, "Invalid slot ID", ERROR_TYPE_INVALID_REQUEST);
                        break;
                    }
                    if (slot->is_processing()) {
                        // if requested slot is unavailable, we defer this task for processing later
                        SRV_DBG("requested slot is unavailable, defer task, id_task = %d\n", task.id);
                        queue_tasks.defer(std::move(task));
                        break;
                    }

                    // Erase token cache
                    const size_t n_erased = slot->prompt.tokens.size();

                    slot->prompt_clear();

                    auto res = std::make_unique<server_task_result_slot_erase>();
                    res->id       = task.id;
                    res->id_slot  = id_slot;
                    res->n_erased = n_erased;
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_GET_LORA:
                {
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    auto & loras = params_base.lora_adapters;
                    auto res = std::make_unique<server_task_result_get_lora>();
                    res->id = task.id;
                    for (size_t i = 0; i < loras.size(); ++i) {
                        auto & lora = loras[i];
                        std::string alora_invocation_string = "";
                        const uint64_t n_alora_tokens = llama_adapter_get_alora_n_invocation_tokens(lora.ptr);
                        llama_tokens alora_invocation_tokens;
                        if (n_alora_tokens) {
                            const llama_token * alora_tokens = llama_adapter_get_alora_invocation_tokens(lora.ptr);
                            for (uint64_t j = 0; j < n_alora_tokens; ++j) {
                                alora_invocation_string += common_token_to_piece(vocab, alora_tokens[j]);
                                alora_invocation_tokens.push_back(alora_tokens[j]);
                            }
                        }
                        res->loras.push_back(server_task_result_get_lora::lora{
                            lora,
                            alora_invocation_string,
                            alora_invocation_tokens,
                        });
                    }
                    queue_results.send(std::move(res));
                } break;
            case SERVER_TASK_TYPE_SET_LORA:
                {
                    auto new_loras = construct_lora_list(task.set_lora);
                    // logging
                    for (size_t i = 0; i < new_loras.size(); ++i) {
                        SRV_TRC("set lora adapter idx=%zu scale=%f\n", i, new_loras[i].scale);
                    }
                    // TODO @ngxson : make lora_adapters a dedicated member of server_context
                    params_base.lora_adapters = new_loras;
                    auto res = std::make_unique<server_task_result_apply_lora>();
                    res->id = task.id;
                    queue_results.send(std::move(res));
                } break;
        }

        return true;
    }

    // srv-sched (20 Nov 2026): LLAMA_SRV_SLOT_BESTMATCH_QUEUE=1 assigns the tasks that arrived in the same queue
    // drain best prompt match first instead of in arrival order. Two requests sent at once to a server whose slot 0
    // still holds the first one's prompt: arrival order decided whether it found its own cache (match 1.000) or the
    // other one took that slot on the shared chat-template start (0.353), so the batch shapes and with them the texts
    // differed from run to run. Off (unset / 0) = release behaviour.
    static int bm_queue_mode() {
        static const int v = [] { const char * e = getenv("LLAMA_SRV_SLOT_BESTMATCH_QUEUE"); return e ? atoi(e) : 0; }();
        return v;
    }

    // order: the task with the highest similarity to any free slot first; ties (equal similarity, incl. 0 = no match
    // above --slot-prompt-similarity) keep arrival order. Each chosen task then goes through the normal path
    // (slot_sched.select, prompt cache, defer when no slot is free), which picks the same best slot for it.
    void bm_flush() {
        if (bm_pending.empty()) {
            return;
        }
        bm_flushing = true;
        while (!bm_pending.empty()) {
            const auto infos = get_slot_infos();
            bool any_free = false;
            for (const auto & si : infos) {
                any_free |= !si.is_processing;
            }
            size_t i_best = 0;
            float  f_best = -1.0f;
            size_t l_best = 0;
            if (any_free && bm_pending.size() > 1) {
                for (size_t i = 0; i < bm_pending.size(); ++i) {
                    size_t lcp = 0;
                    const float f = slot_sched.best_free_match(infos, bm_pending[i], lcp);
                    if (f > f_best) { // strict: the earlier arrival wins a tie
                        f_best = f;
                        i_best = i;
                        l_best = lcp;
                    }
                }
                if (i_best != 0) {
                    SRV_INF("best-match queue: task %d (sim %.3f, lcp %zu) ahead of %zu earlier arrival(s)\n",
                            bm_pending[i_best].id, f_best, l_best, i_best);
                }
            }
            server_task t = std::move(bm_pending[i_best]);
            bm_pending.erase(bm_pending.begin() + i_best);
            process_single_task(std::move(t), false);
        }
        bm_flushing = false;
    }

    void iterate(std::vector<server_slot> & slots, std::function<void(server_slot &)> callback) {
        for (int pass = 0; pass < 2; ++pass) {
            for (auto & slot : slots) {
                // LLAMA_SRV_STAGGER: while one slot's step is built or collected, the loop sees only that slot
                if (!stg_allow.empty() && (slot.id < 0 || slot.id >= (int) stg_allow.size() || !stg_allow[slot.id])) {
                    continue;
                }
                const bool is_child = slot.is_processing() && slot.task->is_child();
                if (is_child != (pass == 1)) {
                    continue;
                }
                try {
                    callback(slot);
                } catch (const std::exception & e) {
                    SLT_ERR(slot, "got exception: %s\n", e.what());
                    send_error(slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                    slot.release();
                }
            }
        }
    }

    void iterate(std::vector<server_slot *> & slots, std::function<void(server_slot &)> callback) {
        for (auto & slot : slots) {
            try {
                callback(*slot);
            } catch (const std::exception & e) {
                SLT_ERR(*slot, "got exception: %s\n", e.what());
                send_error(*slot, std::string("got exception: ") + e.what(), ERROR_TYPE_SERVER);
                slot->release();
            }
        }
    }

    void abort_all_slots(const std::string & reason) {
        for (auto & slot : slots) {
            if (slot.is_processing()) {
                send_error(slot, reason, ERROR_TYPE_SERVER);
                slot.release();
            }
        }
    }

    // @ngxson : for debugging only
    int64_t t_pre_decode  = 0;
    int64_t t_decode      = 0;
    int64_t t_post_decode = 0;
    int64_t t_sampl       = 0;
    int64_t n_pre_decode  = 0;
    int64_t n_decode      = 0;
    int64_t n_post_decode = 0;
    int64_t n_sampl       = 0;
// #define DEBUG_TIMINGS
#ifdef DEBUG_TIMINGS
    struct scoped_timer {
        int64_t & t;
        int64_t & n;
        int64_t t_start;
        scoped_timer(int64_t & t_, int64_t & n_) : t(t_), n(n_) {
            t_start = ggml_time_us();
        }
        ~scoped_timer() {
            t += ggml_time_us() - t_start;
            n++;
        }
    };
#else
    struct scoped_timer {
        scoped_timer(int64_t &, int64_t &) {}
        ~scoped_timer() {}
    };
#endif

    // fill slot.inp_embd with the next rows of the audio stream
    // returns false if the slot has nothing to decode now
    bool slot_audio_step(server_slot & slot) {
        if (!slot.inp_embd.empty()) {
            return true; // rows from a previous step, not decoded yet
        }

        const int32_t n = mtmd_audio_stream_step(slot.audio_stream.get(), slot.sampled);

        // complete the commits whose rows have their text sampled, before the new rows: their text goes to the next item
        const int64_t n_rows = mtmd_audio_stream_get_n_rows(slot.audio_stream.get());
        while (!slot.audio_commit_rows.empty() && slot.audio_commit_rows.front() <= n_rows) {
            slot.audio_commit_rows.pop_front();
            auto res = std::make_unique<server_task_result_cmpl_partial>();
            res->id                   = slot.task->id;
            res->index                = slot.task->index;
            res->n_decoded            = slot.stats.n_gen;
            res->n_prompt_tokens      = slot.task->n_tokens();
            res->res_type             = slot.task->params.res_type;
            res->oaicompat_model      = slot.task->params.oaicompat_model;
            res->oaicompat_cmpl_id    = slot.task->params.oaicompat_cmpl_id;
            res->audio_commit_drained = true;
            queue_results.send(std::move(res));
        }

        if (n > 0) {
            // new sequence (e.g. live ASR restart): drop the old one, the text goes on in a new line
            if (mtmd_audio_stream_is_seq_start(slot.audio_stream.get())) {
                slot.prompt_clear();
                if (slot.n_sent_text > 0) {
                    completion_token_output sep;
                    sep.tok          = LLAMA_TOKEN_NULL;
                    sep.text_to_send = "\n";
                    slot.generated.append(common_chat_input(sep.text_to_send));
                    slot.n_sent_text += sep.text_to_send.size();
                    send_partial_response(slot, sep, false);
                }
            }
            const float * rows = mtmd_audio_stream_get_output_embd(slot.audio_stream.get());
            slot.inp_embd.assign(rows, rows + (size_t) n * batch.n_embd);
            slot.audio_wait = false;
            return true;
        }
        if (n == 0) {
            slot.audio_wait = true;
            return false;
        }
        if (n == -2) {
            send_error(slot, "audio stream error", ERROR_TYPE_SERVER);
            slot.release();
            return false;
        }

        // end of stream
        slot.stop           = STOP_TYPE_EOS;
        slot.has_next_token = false;
        slot.print_timings();
        send_final_response(slot);
        slot.release();
        return false;
    }

    void update_slots() {
#ifdef DEBUG_TIMINGS
        static int64_t t_prev = 0;
        int64_t t_start = ggml_time_us();
        if (t_start - t_prev > 5 * 1000 * 1000) { // every 5 seconds
            t_prev = t_start;
            SRV_INF("n_pre_decode      = %" PRId64 "\n", n_pre_decode);
            SRV_INF("avg t_pre_decode  = %f ms\n", (double) t_pre_decode / n_pre_decode / 1000.0);
            SRV_INF("avg t_decode      = %f ms\n", (double) t_decode / n_decode / 1000.0);
            SRV_INF("avg t_post_decode = %f ms\n", (double) t_post_decode / n_post_decode / 1000.0);
            SRV_INF("avg t_sampl       = %f ms\n", (double) t_sampl / n_sampl / 1000.0);
        }
#endif

        // srv-sched: assign the tasks held in this queue drain (LLAMA_SRV_SLOT_BESTMATCH_QUEUE)
        bm_flush();

        // check if all slots are idle
        // a realtime slot waiting for audio has no work, the next audio control task wakes the loop
        {
            bool all_idle = true;

            for (auto & slot : slots) {
                if (slot.is_processing() && !slot.audio_wait) {
                    all_idle = false;
                    break;
                }
            }

            if (all_idle) {
                SRV_TRC("%s", "all slots are idle\n");

                metrics_flush_idle();

                return; // skip further processing

            } else {
                SRV_DBG("%s", "posting NEXT_RESPONSE\n");

                server_task task(SERVER_TASK_TYPE_NEXT_RESPONSE);
                task.id = queue_tasks.get_new_id();
                queue_tasks.post(std::move(task));
            }
        }

        // LLAMA_SRV_STAGGER: every busy slot is generating -> staggered steps, else collect what is in flight and
        // continue on the shared batch
        if (stg_ok) {
            if (stg_eligible()) {
                stg_step();
                return;
            }
            if (!stg_order.empty()) {
                srv_ht_add(SRV_HT_N_STG_DRAIN, (int64_t) stg_order.size());
            }
            stg_drain();
        }

        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            SRV_ERR("pre_decode() failed: %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));

            // the batch is half-built and not rendered, skip now to avoid UB
            return;
        }

        // note: TTS slots bypass the shared batch entirely
        try {
            process_tts_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_tts_slots() failed: %s\n", e.what());
            abort_all_slots("process_tts_slots() failed: " + std::string(e.what()));
        }

        // so do the realtime conversations
        try {
            process_realtime_slots();
        } catch (const std::exception & e) {
            SRV_ERR("process_realtime_slots() failed: %s\n", e.what());
            abort_all_slots("process_realtime_slots() failed: " + std::string(e.what()));
        }

        GGML_ASSERT(batch.slot_batched || batch.size() == 0);

        if (batch.slot_batched) {
            auto & slot_batched      = batch.slot_batched;
            auto & alora_scale       = batch.alora_scale;
            auto & alora_disabled_id = batch.alora_disabled_id;

            // TODO @ngxson : alora handling is too messy, need to refactor it to be more clear and maintainable
            // apply lora, only need to do it once per batch
            common_set_adapter_lora(ctx_tgt, slot_batched->lora);

            // if the lora is temporarily disabled for an alora, re-enable it
            // for next time
            if (alora_scale > 0.0f) {
                SRV_DBG("re-enabling alora with scale %f\n", alora_scale);
                slot_batched->lora[alora_disabled_id].scale = alora_scale;
            }

            llama_set_embeddings(ctx_tgt, slot_batched->need_embd());
        }

        int32_t off_next = 0;
        int32_t n_batch = llama_n_batch(ctx_tgt);
        for (int32_t off = 0; off < batch.size(); off = off_next) {
            const int32_t n_tokens = std::min(n_batch, batch.size() - off);
            try {
                scoped_timer t(t_decode, n_decode);
                // TODO @ngxson : maybe handle n_batch == 1 here instead of inside decode()

                batch.render(off, n_tokens);
                bool ok = decode(n_batch, off);
#ifdef DEBUG_TIMINGS
                llama_synchronize(ctx_tgt);
#endif

                if (ok) {
                    // move the head of the batch forward with the number of tokens we just processed
                    off_next = off + n_tokens;

                    // on successful decode, restore the original batch size
                    n_batch = llama_n_batch(ctx_tgt);
                } else {
                    // try again with the updated n_batch
                    continue;
                }
            } catch (const std::exception & e) {
                SRV_ERR("decode() failed: %s\n", e.what());
                abort_all_slots("decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }

            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, off);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed: %s\n", e.what());
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                break; // stop any further processing
            }
        }
    }

    // realtime conversations (SERVER_TASK_TYPE_REALTIME) drive their own decode loop, see server_realtime_slot
    void process_realtime_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || !slot.rt) {
                return;
            }
            if (!slot.rt->update()) {
                send_error(slot, slot.rt->error, slot.rt->error_type);
                slot.release();
                return;
            }
            slot.audio_wait = slot.rt->is_idle();
        });
    }

    void process_tts_slots() {
        iterate(slots, [&](server_slot & slot) {
            if (!slot.is_processing() || slot.task->type != SERVER_TASK_TYPE_TTS) {
                return;
            }

            llama_set_embeddings(ctx_tgt, true);

            if (slot.state == SLOT_STATE_PROCESSING_PROMPT) {
                const int32_t ret = slot.tts.ctx.step_prompt(llama_n_batch(ctx_tgt));
                if (ret < 0) {
                    send_error(slot, "TTS prompt processing failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (ret == 0) {
                    // done prompt, do sample and save h_state_prompt
                    slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                    common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
                    const float * h_embd = llama_get_embeddings_ith(ctx_tgt, -1);
                    slot.tts.h_state_prompt.assign(h_embd, h_embd + llama_model_n_embd(model_tgt));
                    slot.tts.h_state = slot.tts.h_state_prompt.data();
                    slot.state = SLOT_STATE_GENERATING;
                }
                return;
            }

            const int32_t n_predict = slot.tts.ctx.max_frames(slot.n_predict_max);
            if (slot.tts.stop || slot.tts.n_decoded >= n_predict) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                // generation truly ends here: force out any sub-window remainder still buffered
                if (slot.tts.ctx.flush() != 0 || slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "failed to finalize TTS output", ERROR_TYPE_SERVER);
                } else {
                    send_tts_result(slot, sample_rate, data, data_len, true);
                }
                slot.release();
                return;
            }

            const float * h_state_next = nullptr;
            bool          stop         = false;
            if (slot.tts.ctx.step_gen(slot.tts.sampled, slot.tts.h_state, &h_state_next, &stop) != 0) {
                send_error(slot, "TTS generation failed", ERROR_TYPE_SERVER);
                slot.release();
                return;
            }
            if (h_state_next == nullptr) {
                // end-of-speech without a new frame (e.g. pocket-tts eos head)
                slot.tts.stop = true;
                return;
            }
            slot.tts.h_state = h_state_next;
            slot.tts.n_decoded++;
            slot.tts.stop = stop;

            if (!stop) {
                slot.tts.sampled = common_sampler_sample(slot.smpl.get(), ctx_tgt, -1);
                common_sampler_accept(slot.smpl.get(), slot.tts.sampled, true);
            }

            if (slot.task->params.stream) {
                int32_t      sample_rate = 0;
                const char * data        = nullptr;
                size_t       data_len    = 0;
                if (slot.tts.ctx.get_output(&sample_rate, &data, &data_len) != 0) {
                    send_error(slot, "TTS streaming output failed", ERROR_TYPE_SERVER);
                    slot.release();
                } else if (data_len > 0) {
                    send_tts_result(slot, sample_rate, data, data_len, false);
                }
            }
        });
    }

    // LLAMA_SRV_STAGGER --------------------------------------------------------------------------------------------

    // true = this iteration runs staggered steps (counted otherwise, by reason)
    bool stg_eligible() {
        int n_gen = 0;
        bool other = false;
        bool kind  = false;
        bool mtp   = false; // r3: a slot whose next step needs the MTP drafter (stagger-chain: and cannot chain it)
        bool mtp_early = false; // stagger-chain: of those, a slot held back by its recent chain early ends
        bool ngram = false;     // stagger-chain: a slot whose last draft was an n-gram draft
        int  n_mtp_chain = 0;   // stagger-chain: MTP slots staggered through the chained draft
        bool host_ckpt = false; // LLAMA_SRV_STAGGER2: a generating slot's last step took a host checkpoint
        for (auto & slot : slots) {
            if (!slot.is_processing()) {
                continue;
            }
            if (slot.state != SLOT_STATE_GENERATING) {
                other = true;
                continue;
            }
            if (!slot.task || slot.task->is_child() || slot.task->is_parent() || slot.audio_stream || !slot.inp_embd.empty() ||
                slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                kind = true;
                continue;
            }
            // r3 policy: the drafter of a slot's last step predicts its next one (n-gram runs and MTP runs are long);
            // a wrong guess costs one step on the other path. Mixed (one slot n-gram, one MTP): shared batch, because
            // the MTP slot's draft decodes would wait behind the n-gram slot's long verify on card 3
            if (srv_stagger_policy() == 1) {
                // prose-combo: a sampled slot (temperature > 0 with --spec-draft-sampling probabilistic) drafts from q
                // step by step and never chains; with LLAMA_SPEC_PROB_AUTO=1 mtp_chain_ready() no longer refuses it, so
                // it is kept off the chained-MTP branch below (and off LLAMA_SRV_STAGGER_MTP_TEMP) unless
                // LLAMA_SRV_STAGGER_PROB=1 was accepted at load. NOTE: the n-gram test comes first, so a sampled slot
                // whose LAST draft was an n-gram draft counts as an n-gram slot and is staggered with or without the
                // switch (as on prose-draft); if the n-gram drafter finds nothing in that step, the MTP drafter
                // makes a probabilistic draft inside stg_queue. Order kept on purpose (the measured behaviour)
                const bool prob_slot = slot.use_spec_rejection() && params_base.speculative.draft.probabilistic;
                if (srv_spec_type_is_ngram(common_speculative_last_type(spec.get(), slot.id))) {
                    ngram = true;
                } else if (prob_slot) {
                    if (stg_prob_ok && common_speculative_mtp_chain_ready(spec.get(), slot.id, 0)) {
                        // LLAMA_SRV_STAGGER_PROB: staggered like a chained MTP slot (MTP_MIN / MIXED apply), but not
                        // held back by the early-chain-end damping (a step-by-step draft is its normal mode)
                        n_mtp_chain++;
                    } else {
                        mtp = true;
                        if (stg_mtp_ok) {
                            srv_ht_add(SRV_HT_N_STG_FB_PROB, 1);
                        }
                    }
                } else if (stg_mtp_ok && (!slot.use_spec_rejection() || srv_stagger_mtp_temp()) &&
                           common_speculative_mtp_chain_ready(spec.get(), slot.id, 0)) {
                    // stagger-chain: the next MTP draft runs as one chained decode (one wait for card 3 per step)
                    if (slot.stg_chain_task != slot.task->id) {
                        slot.stg_chain_task  = slot.task->id;
                        slot.stg_chain_early = 0.0;
                    }
                    if (slot.stg_chain_early > srv_stagger_mtp_early()) {
                        // its chains often end early (then the step loop waits once per remaining step): shared batch;
                        // the share decays while it waits there, so the slot is tried again
                        slot.stg_chain_early *= 0.95;
                        mtp       = true;
                        mtp_early = true;
                    } else {
                        n_mtp_chain++;
                    }
                } else {
                    mtp = true;
                }
            }
            if (srv_stagger2()) {
                if (slot.stg2_ckpt_task != slot.task->id) {
                    slot.stg2_ckpt_task = slot.task->id;
                    slot.stg2_host_ckpt = false;
                }
                host_ckpt |= slot.stg2_host_ckpt;
            }
            n_gen++;
        }
        // stagger-chain: chained MTP slots only from LLAMA_SRV_STAGGER_MTP_MIN generating slots, and next to n-gram slots
        // only with LLAMA_SRV_STAGGER_MTP_MIXED=1
        const bool mtp_few   = n_mtp_chain > 0 && n_gen < srv_stagger_mtp_min();
        const bool mtp_mixed = n_mtp_chain > 0 && ngram && !srv_stagger_mtp_mixed();
        // LLAMA_SRV_STAGGER2: (2) host-checkpoint steps and (3) more generating slots than MAX_GEN go to the shared batch
        const bool s2_maxgen = srv_stagger2() && srv_stagger2_max_gen() > 0 && n_gen > srv_stagger2_max_gen();
        const bool s2_ckpt   = srv_stagger2() && host_ckpt;
        if (!other && !kind && !mtp && !mtp_few && !mtp_mixed && !s2_maxgen && !s2_ckpt && n_gen >= srv_stagger_min()) {
            return true;
        }
        if (n_gen + (other ? 1 : 0) + (kind ? 1 : 0) >= 2) {
            // only iterations where staggering could have run count as fallbacks
            srv_ht_add(SRV_HT_N_STG_SHARED, 1);
            const srv_ht_field why = other ? SRV_HT_N_STG_FB_PROMPT : kind ? SRV_HT_N_STG_FB_KIND :
                                     n_gen < srv_stagger_min() ? SRV_HT_N_STG_FB_ONE :
                                     mtp ? SRV_HT_N_STG_FB_MTP : mtp_few ? SRV_HT_N_STG_FB_MTP_FEW :
                                     mtp_mixed ? SRV_HT_N_STG_FB_MTP_MIXED :
                                     s2_maxgen ? SRV_HT_N_STG2_FB_MAXGEN : SRV_HT_N_STG2_FB_CKPT;
            srv_ht_add(why, 1);
            if (why == SRV_HT_N_STG_FB_MTP && mtp_early) {
                srv_ht_add(SRV_HT_N_STG_FB_MTP_EARLY, 1);
            }
        }
        return false;
    }

    // one staggered iteration: queue a step for every generating slot that has none in flight, collect the oldest
    void stg_step() {
        // ready slots in turn order (the one collected longest ago first), up to LLAMA_SRV_STAGGER_DEPTH in flight
        std::vector<server_slot *> ready;
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_GENERATING && !slot.stg_inflight) {
                ready.push_back(&slot);
            }
        }
        std::stable_sort(ready.begin(), ready.end(), [](const server_slot * a, const server_slot * b) { return a->stg_turn < b->stg_turn; });
        const int depth = srv_stagger_depth();
        for (auto * slot : ready) {
            if (depth > 0 && (int) stg_order.size() >= depth) {
                srv_ht_add(SRV_HT_N_STG_DEPTH, 1);
                continue;
            }
            if (slot->state == SLOT_STATE_GENERATING && !slot->stg_inflight) {
                stg_queue(*slot);
            }
        }
        if (!stg_order.empty()) {
            stg_collect(slots[stg_order.front()]);
        }
    }

    // build this slot's step with the normal code (pre_decode restricted to the slot) and queue it on its lane
    // whole-queue waits during a queue / collect call while another slot's step is in flight (host-timing line)
    struct stg_couple_probe {
        bool     on;
        uint64_t n0;
        int64_t  t0;
        explicit stg_couple_probe(bool other_in_flight) :
            on(srv_ht_on() && other_in_flight), n0(on ? srv_whole_waits() : 0), t0(on ? ggml_time_us() : 0) {}
        ~stg_couple_probe() {
            if (on) {
                const uint64_t n = srv_whole_waits() - n0;
                if (n > 0) {
                    srv_ht_add(SRV_HT_N_STG_COUPLED, (int64_t) n);
                    srv_ht_add(SRV_HT_STG_COUPLED_US, ggml_time_us() - t0);
                }
            }
        }
    };
    bool stg_other_in_flight(const server_slot & slot) const {
        for (int id : stg_order) {
            if (id != slot.id) {
                return true;
            }
        }
        return false;
    }

    void stg_queue(server_slot & slot) {
        stg_couple_probe probe(stg_other_in_flight(slot));
        llama_set_lane(ctx_tgt, slot.id);

        // stagger-chain: the slot's chain counters before its draft (made inside pre_decode)
        common_speculative_chain_stats cs0;
        const bool cs_on      = stg_mtp_ok && common_speculative_mtp_chain_stats(spec.get(), slot.id, &cs0);
        const bool other_busy = stg_other_in_flight(slot);
        // LLAMA_SRV_STAGGER_PROB: a sampled slot's step (its draft time is counted on its own host-timing line)
        const bool    prob_step = stg_prob_ok && slot.use_spec_rejection();
        const int64_t prob_t0   = prob_step && srv_ht_on() ? ggml_time_us() : 0;
        const int64_t prob_ck0  = g_srv_ht[SRV_HT_CKPT_SAVE]; // checkpoint time inside pre_decode, taken out of the draft time

        stg_allow.assign(slots.size(), false);
        stg_allow[slot.id] = true;
        // LLAMA_SRV_STAGGER2: pre_decode time and the host checkpoints taken inside it (counters only)
        const int64_t s2_ck_n0 = g_srv_ht[SRV_HT_N_CKPT_SAVE];
        const int64_t s2_ck_t0 = g_srv_ht[SRV_HT_CKPT_SAVE];
        const int64_t s2_t0    = srv_ht_on() && srv_stagger2() ? ggml_time_us() : 0;
        try {
            scoped_timer t(t_pre_decode, n_pre_decode);
            pre_decode();
        } catch (const std::exception & e) {
            stg_allow.clear();
            SRV_ERR("pre_decode() failed (stagger): %s\n", e.what());
            abort_all_slots("pre_decode() failed: " + std::string(e.what()));
            return;
        }
        stg_allow.clear();
        if (s2_t0 != 0) {
            srv_ht_add(SRV_HT_STG2_PRE_US, ggml_time_us() - s2_t0);
            srv_ht_add(SRV_HT_N_STG2_CKPT, g_srv_ht[SRV_HT_N_CKPT_SAVE] - s2_ck_n0);
            srv_ht_add(SRV_HT_STG2_CKPT_US, g_srv_ht[SRV_HT_CKPT_SAVE] - s2_ck_t0);
        }

        common_speculative_chain_stats cs1;
        if (cs_on && common_speculative_mtp_chain_stats(spec.get(), slot.id, &cs1)) {
            const uint64_t n_chain = cs1.n_chain - cs0.n_chain;
            const uint64_t n_early = cs1.n_early - cs0.n_early;
            if (n_chain > 0) {
                srv_ht_add(SRV_HT_N_STG_MTP_STEPS, (int64_t) n_chain);
                srv_ht_add(SRV_HT_N_STG_MTP_EARLY, (int64_t) n_early);
                srv_ht_add(other_busy ? SRV_HT_STG_MTP_WAIT_BUSY_US : SRV_HT_STG_MTP_WAIT_ALONE_US, cs1.wait_us - cs0.wait_us);
                if (slot.stg_chain_task == (slot.task ? slot.task->id : -1)) {
                    slot.stg_chain_early = 0.9*slot.stg_chain_early + (n_early > 0 ? 0.1 : 0.0);
                }
            } else if (slot.is_processing() && !slot.spec_draft.empty()) {
                const common_speculative_type t = common_speculative_last_type(spec.get(), slot.id);
                if (t != COMMON_SPECULATIVE_TYPE_NONE && !srv_spec_type_is_ngram(t)) {
                    if (prob_step && slot.spec_is_replay) {
                        // LLAMA_SRV_STAGGER_PROB: the replay after a checkpoint restore drafts nothing (its q is empty):
                        // counted on its own, neither as a sampled draft nor as UNCHAINED
                        srv_ht_add(SRV_HT_N_STG_PROB_REPLAY, 1);
                    } else if (prob_step && !slot.spec_draft_q.empty()) {
                        // LLAMA_SRV_STAGGER_PROB: a sampled draft (step by step by design), counted apart from UNCHAINED;
                        // stg_chain_early is left alone, the early-end damping is for chains only. Draft time = pre_decode
                        // time without the checkpoint taken in it
                        srv_ht_add(SRV_HT_N_STG_PROB_STEPS, 1);
                        srv_ht_add(SRV_HT_N_STG_PROB_DRAFT, (int64_t) slot.spec_draft.size());
                        srv_ht_add(other_busy ? SRV_HT_STG_PROB_PRE_BUSY_US : SRV_HT_STG_PROB_PRE_ALONE_US,
                                   ggml_time_us() - prob_t0 - (g_srv_ht[SRV_HT_CKPT_SAVE] - prob_ck0));
                    } else {
                        srv_ht_add(SRV_HT_N_STG_MTP_UNCHAINED, 1);
                    }
                }
            }
        }

        if (batch.size() == 0) {
            return; // the slot was released or has nothing to decode
        }
        if (batch.size() > llama_get_embeddings_nextn_seq_row0(ctx_tgt)) {
            // a generation step is 1 + draft tokens, sized for in llama_set_lanes (LLAMA_SRV_STAGGER_ROWS): not expected
            SLT_ERR(slot, "stagger: step of %d tokens > lane rows %d\n", batch.size(), llama_get_embeddings_nextn_seq_row0(ctx_tgt));
            batch.clear();
            send_error(slot, "step larger than the batch size", ERROR_TYPE_SERVER);
            slot.release();
            return;
        }

        if (batch.slot_batched) {
            common_set_adapter_lora(ctx_tgt, batch.slot_batched->lora);
            llama_set_embeddings(ctx_tgt, batch.slot_batched->need_embd());
        }

        const int32_t n_tokens = batch.size();
        batch.render(0, n_tokens);
        metrics_pre_decode();

        int ret = 0;
        {
            // r4: what the decode call waits for while another step is in flight
            const bool busy = srv_ht_on() && probe.on;
            uint64_t   w0[6] = {}, w1[6] = {};
            const int64_t t0   = busy ? ggml_time_us() : 0;
            const int64_t t_q0 = srv_ht_on() ? ggml_time_us() : 0;
            if (busy) {
                srv_host_waits(w0);
            }
            srv_ht_scope ht_decode(SRV_HT_DECODE);
            // LLAMA_SRV_STG_HOST_LOGITS: a step that will go through the sampler chain (not the greedy fast path) brings its
            // logits to the host with its own decode; the lane of this slot is the active one
            const bool host_logits = stg_host_rows > 0 && n_tokens <= stg_host_rows && slot.task && !slot.greedy_fast_on();
            if (host_logits) {
                llama_set_logits_host(ctx_tgt, true);
            }
            ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
            if (host_logits) {
                llama_set_logits_host(ctx_tgt, false);
                srv_ht_add(SRV_HT_N_STG_HOST_STEPS, 1);
                srv_ht_add(SRV_HT_N_STG_HOST_ROWS, n_tokens);
            }
            if (!busy && srv_ht_on()) {
                srv_ht_add(SRV_HT_STG_DEC_ALONE_US, (int64_t) (ggml_time_us() - t_q0));
            }
            if (busy) {
                srv_host_waits(w1);
                srv_ht_add(SRV_HT_STG_DEC_BUSY_US, ggml_time_us() - t0);
                const srv_ht_field f[6] = { SRV_HT_STG_DEC_OWN_US, SRV_HT_STG_DEC_EVSEQ_US, SRV_HT_STG_DEC_EVQ_US,
                                            SRV_HT_STG_DEC_QUEUE_US, SRV_HT_STG_DEC_DRAIN_US, SRV_HT_STG_DEC_FREE_US };
                for (int i = 0; i < 6; ++i) {
                    srv_ht_add(f[i], (int64_t) (w1[i] - w0[i]));
                }
            }
        }
        if (ret != 0) {
            SLT_ERR(slot, "stagger: decode of the step failed (ret = %d, %d tokens)\n", ret, n_tokens);
            batch.clear();
            send_error(slot, "decode failed", ERROR_TYPE_SERVER);
            slot.release();
            return;
        }

        // the slot keeps its rendered batch until its step is collected; the shared batch stays empty meanwhile
        std::swap(batch, slot.stg_batch);
        batch.clear();
        slot.stg_inflight = true;
        stg_order.push_back(slot.id);
        srv_ht_add(SRV_HT_N_STG_QUEUED, 1);
        if (srv_stagger2()) {
            srv_ht_add(SRV_HT_N_STG2_ROWS, n_tokens);
            const size_t n_fl = stg_order.size();
            srv_ht_add(n_fl <= 1 ? SRV_HT_N_STG2_INFL1 : n_fl == 2 ? SRV_HT_N_STG2_INFL2 : SRV_HT_N_STG2_INFL3, 1);
        }
    }

    // wait for this slot's step (its lane only, GGML_SYCL_SYNC_OWN), then the normal post-decode work for this slot
    void stg_collect(server_slot & slot) {
        if (!slot.stg_inflight) {
            return;
        }
        stg_couple_probe probe(stg_other_in_flight(slot));
        slot.stg_inflight = false;
        stg_order.erase(std::remove(stg_order.begin(), stg_order.end(), slot.id), stg_order.end());
        static int64_t stg_turn_next = 0;
        slot.stg_turn = ++stg_turn_next;

        llama_set_lane(ctx_tgt, slot.id);
        std::swap(batch, slot.stg_batch); // batch = this slot's step, rendered at offset 0

        const int32_t n_tokens = batch.size();
        bool has_output = false;
        for (const auto & t : batch.tokens) {
            has_output |= t.output;
        }
        {
            srv_ht_scope ht_wait(SRV_HT_STG_WAIT);
            srv_ht_scope ht_sync(SRV_HT_SYNC);
            const int64_t s2_w0 = srv_stagger2() && probe.on ? ggml_time_us() : 0;
            if (has_output) {
                llama_synchronize(ctx_tgt);
            }
            if (s2_w0 != 0) {
                srv_ht_add(SRV_HT_STG2_WAIT_BUSY_US, ggml_time_us() - s2_w0);
            }
        }
        metrics_post_decode(0, n_tokens, has_output);

        bool ok = true;
        if (spec && slot.is_processing()) {
            srv_ht_scope ht_spp(SRV_HT_SPEC_PROCESS);
            ok = common_speculative_process(spec.get(), batch.view);
        }
        if (!ok) {
            SLT_ERR(slot, "%s", "stagger: failed to process speculative batch\n");
            std::swap(batch, slot.stg_batch);
            batch.clear();
            slot.stg_batch.clear();
            send_error(slot, "failed to process speculative batch", ERROR_TYPE_SERVER);
            slot.release();
            return;
        }

        if (slot.is_processing()) {
            stg_allow.assign(slots.size(), false);
            stg_allow[slot.id] = true;
            try {
                scoped_timer t(t_post_decode, n_post_decode);
                post_decode(n_tokens, 0);
            } catch (const std::exception & e) {
                SRV_ERR("post_decode() failed (stagger): %s\n", e.what());
                stg_allow.clear();
                std::swap(batch, slot.stg_batch);
                batch.clear();
                slot.stg_batch.clear();
                abort_all_slots("post_decode() failed: " + std::string(e.what()));
                return;
            }
            stg_allow.clear();
        }

        std::swap(batch, slot.stg_batch); // the shared batch (empty) back
        slot.stg_batch.clear();
    }

    // collect every step in flight, oldest first, and return the target context to lane 0 for the shared batch
    void stg_drain() {
        while (!stg_order.empty()) {
            stg_collect(slots[stg_order.front()]);
        }
        llama_set_lane(ctx_tgt, 0);
    }

    void pre_decode() {
        // apply context-shift if needed
        // TODO: simplify and improve
        iterate(slots, [&](server_slot & slot) {
            if (slot.task && (slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME)) {
                // TTS and realtime conversation slots drive their own decode loop, never enter the shared batch
                return;
            }
            if (slot.state == SLOT_STATE_GENERATING && slot.prompt.n_tokens() + 1 >= slot.n_ctx) {
                if (!params_base.ctx_shift) {
                    // this check is redundant (for good)
                    // we should never get here, because generation should already stopped in process_token()
                    send_error(slot, "context shift is disabled", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                if (mctx) {
                    // we should never reach this because params_base.ctx_shift is automatically disabled if mmproj is loaded
                    // we don't support ctx_shift because an image chunk may contains multiple tokens
                    GGML_ABORT("not supported by multimodal");
                }

                if (slot.task->is_parent() || slot.task->is_child()) {
                    send_error(slot, "context shift cannot be used for shared prompt", ERROR_TYPE_SERVER);
                    slot.release();
                    return;
                }

                // Shift context
                int n_keep = slot.task->params.n_keep < 0 ? slot.task->n_tokens() : slot.task->params.n_keep;

                if (add_bos_token) {
                    n_keep += 1;
                }

                n_keep = std::min(slot.n_ctx - 4, n_keep);

                const int n_left    = slot.prompt.n_tokens() - n_keep;
                int       n_discard = slot.task->params.n_discard ? slot.task->params.n_discard : (n_left / 2);

                // ref: https://github.com/ggml-org/llama.cpp/pull/24786
                n_discard = std::clamp(n_discard, 0, std::max(0, n_left - 1));

                SLT_WRN(slot, "slot context shift, n_keep = %d, n_left = %d, n_discard = %d\n", n_keep, n_left, n_discard);

                slot.mem.seq_rm (slot.id, n_keep            , n_keep + n_discard);
                slot.mem.seq_add(slot.id, n_keep + n_discard, slot.prompt.tokens.pos_next(), -n_discard);

                // add generated tokens to cache
                // ref: https://github.com/ggml-org/llama.cpp/pull/16818#discussion_r2473269481
                {
                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                    llama_tokens new_tokens = slot.prompt.tokens.get_tokens(); // copy
                    for (size_t i = n_keep + n_discard; i < new_tokens.size(); i++) {
                        new_tokens[i - n_discard] = new_tokens[i];
                    }

                    new_tokens.resize(slot.prompt.tokens.size() - n_discard);

                    slot.prompt.clear();
                    slot.prompt.tokens.insert(new_tokens);
                }

                slot.truncated = true;
            }
        });

        // start populating the batch for this iteration
        batch.clear();

        // track if given slot can be batched with slots already in the batch
        auto & slot_batched = batch.slot_batched;

        std::vector<server_slot *> generating;
        std::vector<server_slot *> drafting;

        // fa27-up10: draft budget (LLAMA_SPEC_BATCH_BUDGET): slots x (1 + draft) tokens per verify batch
        static const int spec_budget = [] { const char * e = getenv("LLAMA_SPEC_BATCH_BUDGET"); return e ? atoi(e) : 0; }();
        int spec_cap = INT32_MAX;
        // LLAMA_SPEC_COPY_ONLY (see server_slot::spec_copy_run)
        static const int spec_copy_only = [] { const char * e = getenv("LLAMA_SPEC_COPY_ONLY"); return e ? std::max(0, atoi(e)) : 0; }();
        // LLAMA_SPEC_COPY_STRICT (see server_slot::n_strict_copy)
        static const int spec_copy_strict = [] { const char * e = getenv("LLAMA_SPEC_COPY_STRICT"); return e ? std::max(0, atoi(e)) : 0; }();
        int n_gen_copy = 0;
        bool all_copy  = true; // LLAMA_SPEC_COPY_STRICT=2: every generating slot is in a copy run
        if (spec && spec_copy_only > 0) {
            iterate(slots, [&](server_slot & slot) {
                if (slot.state == SLOT_STATE_GENERATING) {
                    n_gen_copy++;
                    all_copy = all_copy && slot.spec_copy_run;
                }
            });
        }
        // LLAMA_SPEC_COPY_STRICT=2: as 1, except that while every generating slot copies, COPY_ONLY applies as without
        // STRICT (long drafts in the copy runs; their rows differ, so such a step is split into one ubatch per slot)
        const bool copy_strict_now = spec_copy_strict == 1 || (spec_copy_strict >= 2 && !all_copy);
        // LLAMA_SPEC_COPY_STRICT_CAP=C (with STRICT; unset / 0 = n_rs_seq): the strict cap is min(n_rs_seq, C) rows of draft,
        // e.g. 3 on the base recipe (9 planes) so that n-gram drafts match the MTP drafts in a pair and need no padding
        static const int spec_copy_strict_cap = [] { const char * e = getenv("LLAMA_SPEC_COPY_STRICT_CAP"); return e ? std::max(0, atoi(e)) : 0; }();
        if (spec && spec_budget > 0) {
            int n_gen = 0;
            iterate(slots, [&](server_slot & slot) {
                if (slot.state == SLOT_STATE_GENERATING) {
                    n_gen++;
                }
            });
            if (n_gen > 0) {
                spec_cap = std::max(0, spec_budget / n_gen - 1);
            }
        }

        // determine which slots are generating and drafting
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                return;
            }

            if (slot.audio_stream && !slot_audio_step(slot)) {
                return; // waiting for audio, or the stream ended
            }

            // check if we can batch this slot with the previous one
            if (!slot_batched) {
                slot_batched = &slot;
            } else if (!slot_batched->can_batch_with(slot)) {
                return;
            }

            generating.push_back(&slot);

            if (spec) {
                common_speculative_get_draft_params(spec.get(), slot.id).drafting = false;

                const bool use_ckpt_tgt = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
                const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

                // A: spec_cap (LLAMA_SPEC_BATCH_BUDGET) limits the draft; B: LLAMA_SPEC_ADAPT below may then set it to 0
                int n_draft_max = std::min(slot.get_n_draft_max(), spec_cap);
                // LLAMA_RS_STRIDE: the rows of the slot in the verify batch (tokens decoded again + the sampled token +
                // the draft) must stay within the rows that keep strided rollback points: no host checkpoint is taken
                if (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                    const int rs_rows = (int) llama_memory_rs_stride_rows(llama_get_memory(ctx_tgt));
                    if (rs_rows > 0) {
                        n_draft_max = std::min(n_draft_max, std::max(0, rs_rows - 1 - slot.spec_replay_n));
                    }
                    if (copy_strict_now && spec_copy_only > 0 && n_gen_copy >= spec_copy_only && slot.spec_draft.empty()) {
                        // rows of this slot = tokens decoded again + the sampled token + the draft <= n_rs_seq + 1
                        const int n_rs  = spec_copy_strict_cap > 0 ? std::min((int) llama_n_rs_seq(ctx_tgt), spec_copy_strict_cap)
                                                                   : (int) llama_n_rs_seq(ctx_tgt);
                        const int n_cap = std::max(0, n_rs - slot.spec_replay_n);
                        if (n_draft_max > n_cap) {
                            if (n_cap < n_rs) {
                                slot.n_strict_replay++;
                            } else if (slot.spec_copy_run) {
                                slot.n_strict_copy++;
                            } else {
                                slot.n_copy_capped++;
                            }
                            n_draft_max = n_cap;
                        }
                    } else if (spec_copy_only > 0 && n_gen_copy >= spec_copy_only && slot.spec_draft.empty()) {
                        const int n_rs = (int) llama_n_rs_seq(ctx_tgt);
                        if (n_draft_max > n_rs) {
                            if (slot.spec_copy_run) {
                                slot.n_copy_long++;
                            } else {
                                n_draft_max = n_rs;
                                slot.n_copy_capped++;
                            }
                        }
                    }
                }
                {
                    static const int spec_adapt = [] { const char * e = getenv("LLAMA_SPEC_ADAPT"); return e ? atoi(e) : 0; }();
                    if (spec_adapt == 1 && n_draft_max > 0 && slot.spec_draft.empty() && slot.spec_pause > 0) {
                        slot.spec_pause--;
                        slot.spec_adapt_paused_steps++;
                        n_draft_max = 0; // low acceptance: this step runs without a draft
                    }
                    if (spec_adapt == 2 && n_draft_max > 0 && slot.spec_draft.empty()) {
                        // rate-based: run windows of steps in one mode, keep the mode that measures more tokens per
                        // second, and re-try the other mode every few windows
                        static const int ad_w       = [] { const char * e = getenv("LLAMA_SPEC_ADAPT_WINDOW");  return e ? std::max(2, atoi(e)) : 16; }();
                        static const int ad_explore = [] { const char * e = getenv("LLAMA_SPEC_ADAPT_EXPLORE"); return e ? std::max(2, atoi(e)) : 8; }();
                        const int64_t now = ggml_time_us();
                        const int64_t n   = slot.stats.n_gen;
                        if (n < slot.ad_n_last) {
                            // a new request: start with drafts, measure both modes again (the text may differ)
                            slot.ad_mode = 1;
                            slot.ad_rate[0] = slot.ad_rate[1] = 0.0;
                            slot.ad_windows = 0;
                            slot.ad_win_tok = slot.ad_win_us = 0;
                            slot.ad_win_steps = 0;
                            slot.ad_t_last = 0;
                            slot.ad_dr_last = (int64_t) slot.stats.n_draft_tokens;
                            slot.ad_ac_last = (int64_t) slot.stats.n_draft_accepted;
                            slot.ad_acc = -1.0;
                        }
                        if (slot.ad_t_last > 0 && n > slot.ad_n_last && now - slot.ad_t_last < 5000000) {
                            slot.ad_win_tok += n - slot.ad_n_last;
                            slot.ad_win_us  += now - slot.ad_t_last;
                            slot.ad_win_steps++;
                        }
                        slot.ad_t_last = now;
                        slot.ad_n_last = n;
                        if (slot.ad_win_steps >= ad_w && slot.ad_win_us > 0) {
                            const double rate = 1e6 * (double) slot.ad_win_tok / (double) slot.ad_win_us;
                            double & e = slot.ad_rate[slot.ad_mode];
                            e = e <= 0.0 ? rate : 0.6 * e + 0.4 * rate;
                            slot.ad_windows++;
                            // drafts stay on unless no-draft measures faster by the margin (window rates are noisy)
                            static const double ad_margin = [] { const char * e = getenv("LLAMA_SPEC_ADAPT_MARGIN"); return e ? atof(e) : 1.10; }();
                            const int best = (slot.ad_rate[0] <= 0.0 || slot.ad_rate[1] * ad_margin >= slot.ad_rate[0]) ? 1 : 0;
                            // acceptance gate: with most draft tokens accepted, drafts pay at every depth measured, so
                            // the no-draft mode is not even tried (its trial windows cost 2-7 % on short replies)
                            static const double ad_gate = [] { const char * e = getenv("LLAMA_SPEC_ADAPT_GATE"); return e ? atof(e) : 0.65; }();
                            const int64_t dr = (int64_t) slot.stats.n_draft_tokens   - slot.ad_dr_last;
                            const int64_t ac = (int64_t) slot.stats.n_draft_accepted - slot.ad_ac_last;
                            slot.ad_dr_last += dr;
                            slot.ad_ac_last += ac;
                            if (slot.ad_mode == 1 && dr > 0) {
                                slot.ad_acc = (double) ac / (double) dr;
                            }
                            if (slot.ad_acc < 0.0 || slot.ad_acc >= ad_gate) {
                                slot.ad_mode = 1;
                            } else if (slot.ad_rate[0] <= 0.0) {
                                slot.ad_mode = 0; // no measurement without drafts yet
                            } else if (slot.ad_rate[1] <= 0.0) {
                                slot.ad_mode = 1;
                            } else {
                                slot.ad_mode = slot.ad_windows % ad_explore == 0 ? 1 - best : best;
                            }
                            slot.ad_win_tok = slot.ad_win_us = 0;
                            slot.ad_win_steps = 0;
                        }
                        if (slot.ad_mode == 0) {
                            slot.spec_adapt_paused_steps++;
                            n_draft_max = 0;
                        }
                    }
                }

                if (n_draft_max > 0) {
                    GGML_ASSERT(slot.can_speculate());

                    // stale candidates: a replay never reads them, a new draft refills them
                    slot.spec_draft_q.clear();

                    if (!slot.spec_draft.empty()) {
                        // we have a previous (partial) draft to reuse
                        if (use_ckpt_tgt) {
                            GGML_ASSERT(!slot.spec_ckpt.empty());
                        }
                    } else {
                        GGML_ASSERT(slot.spec_i_batch.empty());

                        slot.spec_ckpt.update_pos(
                                slot.prompt.n_tokens(),
                                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id),
                                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id));

                        if (use_ckpt_dft) {
                            ggml_trace("ckd0", slot.id, 0);
                            slot.spec_ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                            ggml_trace("ckd1", slot.id, 0);
                        }

                        slot.spec_prompt = slot.prompt.tokens.get_text_tokens();

                        const bool spec_reject = slot.use_spec_rejection();

                        common_speculative_get_draft_params(spec.get(), slot.id) = {
                            /* .drafting = */ true,
                            /* .n_max    = */ n_draft_max,
                            /* .pos0     = */ slot.prompt.tokens.pos_next(),
                            /* .id_last  = */ slot.sampled,
                            /* .prompt   = */ &slot.spec_prompt,
                            /* .result   = */ &slot.spec_draft,
                            /* .result_q = */ spec_reject ? &slot.spec_draft_q : nullptr,
                            /* .temp     = */ slot.task->params.sampling.temp,
                            /* .seed     = */ slot.task->params.sampling.seed,
                            /* .top_k    = */ slot.task->params.sampling.top_k,
                            /* .top_p    = */ slot.task->params.sampling.top_p,
                        };

                        drafting.push_back(&slot);
                    }
                }
            }
        });

        // generate the actual drafts (if any)
        if (!drafting.empty()) {
            queue_tasks.yield_to_queue([&]() {
                srv_ht_scope ht_draft(SRV_HT_DRAFT);
                ggml_trace("spd0", 0, 0);
                common_speculative_draft(spec.get());
                ggml_trace("spd1", 0, 0);
            });
        }

        // make checkpoints if needed
        iterate(drafting, [&](server_slot & slot) {
            auto & draft = slot.spec_draft;
            auto & ckpt  = slot.spec_ckpt;

            srv_ht_scope ht_ckpt(SRV_HT_CKPT_SAVE);

            slot.stats.n_draft_tokens += draft.size();
            slot.spec_last_drafted = draft.size();
            slot.stg2_host_ckpt    = false; // LLAMA_SRV_STAGGER2: set below when this step takes a host checkpoint

            // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
            const bool use_ckpt_dft = ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;

            if (ctx_dft) {
                if (use_ckpt_dft) {
                    ggml_trace("ckl0", slot.id, 0);
                    GGML_ASSERT(ckpt.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                    ggml_trace("ckl1", slot.id, 0);
                }

                // LLAMA_RS_STRIDE: the target lacks the spec_replay_n accepted tokens that it decodes again in this step
                // (0 otherwise); the draft context holds them and loses only what the drafting added after them
                if (!llama_memory_seq_rm(llama_get_memory(ctx_dft), slot.id, ckpt.pos_max + 1 + slot.spec_replay_n, -1)) {
                    GGML_ABORT("failed to remove sequence %d\n", slot.id);
                }
            }

            // LLAMA_RS_STRIDE: a verify batch of more than n_rs_seq + 1 rows of this slot keeps strided rollback points
            // (the draft cap above keeps it within llama_memory_rs_stride_rows), so no host checkpoint is needed
            slot.spec_rs_strided = false;
            if (!draft.empty() && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                const size_t rs_rows = llama_memory_rs_stride_rows(llama_get_memory(ctx_tgt));
                const size_t n_rows  = (size_t) slot.spec_replay_n + 1 + draft.size();
                if (rs_rows > 0 && n_rows > (size_t) llama_n_rs_seq(ctx_tgt) + 1) {
                    GGML_ASSERT(n_rows <= rs_rows);
                    slot.spec_rs_strided = true;
                    slot.n_rs_strided++;
                }
            }

            if (!draft.empty()) {
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                   (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && !slot.spec_rs_strided && draft.size() > llama_n_rs_seq(ctx_tgt));

                const bool use_ckpt_dft =
                   (ctx_dft_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && draft.size() > llama_n_rs_seq(ctx_dft));

                if (use_ckpt_tgt) {
                    //const int64_t t_start = ggml_time_us();

                    // LLAMA_SRV_SPEC_TAPE: tape the recurrent inputs of this verify batch (row 0 = the sampled token
                    // at pos_next, then the draft); refused = the restore + replay path stays, counted
                    slot.spec_tape_armed    = false;
                    slot.spec_tape_devsaved = false;
                    if (srv_spec_tape_mode() > 0 && ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS) {
                        const int32_t rc = llama_spec_tape_arm(ctx_tgt, slot.id, slot.prompt.tokens.pos_next(),
                                (int32_t) draft.size() + 1, srv_spec_tape_rows());
                        if (rc == 0) {
                            slot.spec_tape_armed = true;
                            srv_ht_add(SRV_HT_N_TAPE_ARMED, 1);
                            srv_spec_tape_log_sizes(ctx_tgt);
                        } else {
                            srv_ht_tape_fallback(rc);
                        }
                    }

                    // LLAMA_SRV_SPEC_TAPE_DEVCKPT=1: the checkpoint stays on the cards (a copy of the recurrent rows into
                    // a per-slot buffer); refused = the host checkpoint below, counted
                    if (slot.spec_tape_armed && srv_spec_tape_devckpt()) {
                        const int32_t rc = llama_spec_tape_save(ctx_tgt, slot.id);
                        if (rc == 0) {
                            slot.spec_tape_devsaved = true;
                            srv_ht_add(SRV_HT_N_DEVCKPT, 1);
                            srv_spec_tape_log_sizes(ctx_tgt);
                        } else {
                            srv_ht_add(SRV_HT_N_DEVCKPT_FB, 1);
                        }
                    }

                    // the host checkpoint: always, except with a device checkpoint in mode 1 (mode 2 keeps both to compare)
                    if (!slot.spec_tape_devsaved || srv_spec_tape_mode() == 2) {
                        ggml_trace("ckt0", slot.id, 0);
                        ckpt.update_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                        ggml_trace("ckt1", slot.id, 0);
                        srv_ht_add(SRV_HT_N_CKPT_SAVE, 1);
                        srv_ht_add(SRV_HT_CKPT_SAVE_BYTES, (int64_t) ckpt.data_tgt.size());
                        slot.stg2_host_ckpt = true;
                    }

                    //const int64_t t_total = ggml_time_us() - t_start;
                    //printf("checkpoint total: %f ms\n", t_total / 1000.0);

                    SLT_DBG(slot, "created speculative checkpoint (pos_min = %d, pos_max = %d, n_tokens = %d, size = %.3f MiB, draft = %.3f MiB)\n",
                            ckpt.pos_min, ckpt.pos_max, slot.prompt.n_tokens(),
                            (float) ckpt.size() / 1024 / 1024,
                            (float) ckpt.data_dft.size() / 1024 / 1024);
                }

                if (use_ckpt_dft) {
                    ggml_trace("ckd0", slot.id, 0);
                    ckpt.update_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                    ggml_trace("ckd1", slot.id, 0);
                }
            }
        });

        // LLAMA_SRV_EQ_ROWS (arc/two-conv-host): equal rows for all generating slots, see srv_eq_stat
        for (auto * s : generating) {
            s->spec_n_pad = 0;
        }
        if (srv_eq_rows_stats() && spec && generating.size() > 1) {
            size_t l_min = SIZE_MAX;
            size_t l_max = 0;
            bool   all_draft = true;
            bool   plain     = true;
            bool   room      = true;
            bool   reading   = false;
            for (auto * s : generating) {
                const size_t l = s->spec_draft.size();
                l_min = std::min(l_min, l);
                l_max = std::max(l_max, l);
                all_draft = all_draft && l > 0;
                // arc/stack-1126: not while LLAMA_RS_STRIDE replays accepted tokens in front of this step (the replay rows
                // would push a padded verify over n_rs_seq + 1 rows into the strided snapshots, which the server does not
                // expect for it); spec_replay_n is always 0 with LLAMA_RS_STRIDE unset
                plain     = plain && s->can_speculate() && !s->spec_is_replay && s->spec_replay_n == 0 && s->inp_embd.empty() && !s->audio_stream;
            }
            const size_t n_rs  = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ? (size_t) llama_n_rs_seq(ctx_tgt) : 0;
            size_t       l_tgt = l_max; // draft + padding tokens per slot after the padding
            if (srv_eq_rows_align() > 1 && l_min != l_max) {
                const size_t k = (size_t) srv_eq_rows_align();
                const size_t t = ((l_max + k) / k) * k - 1; // rows = l + 1, rounded up to a multiple of k
                if (t <= n_rs) {
                    l_tgt = t;
                }
            }
            for (auto * s : generating) {
                room = room && s->n_ctx - s->prompt.n_tokens() - 2 >= (int32_t) l_tgt;
            }
            for (auto & s : slots) {
                reading = reading || s.state == SLOT_STATE_PROCESSING_PROMPT || s.state == SLOT_STATE_STARTED;
            }
            g_srv_eq[SRV_EQ_STEPS]++;
            if (l_min == l_max) {
                g_srv_eq[SRV_EQ_EQUAL]++;
            } else if (!all_draft) {
                g_srv_eq[SRV_EQ_NO_DRAFT]++;
            } else if (!plain) {
                g_srv_eq[SRV_EQ_KIND]++;
            } else if (reading) {
                g_srv_eq[SRV_EQ_READING]++;
            } else if (l_max > n_rs) {
                g_srv_eq[SRV_EQ_LONG]++;
            } else if (srv_eq_rows() <= 0) {
                g_srv_eq[SRV_EQ_OFF]++;
            } else if (l_tgt - l_min > (size_t) srv_eq_rows()) {
                g_srv_eq[SRV_EQ_CAP]++;
            } else if (!room) {
                g_srv_eq[SRV_EQ_CTX]++;
            } else {
                g_srv_eq[SRV_EQ_PADDED]++;
                for (auto * s : generating) {
                    s->spec_n_pad = (int32_t) (l_tgt - s->spec_draft.size());
                    g_srv_eq[SRV_EQ_PAD_ROWS] += s->spec_n_pad;
                }
            }
        }

        // update the batch with the sampled/drafted tokens
        iterate(generating, [&](server_slot & slot) {
            slot.handle_last_sampled_token(batch);
        });

        // process in chunks of params.n_batch
        int32_t n_batch  = llama_n_batch(ctx_tgt);
        int32_t n_ubatch = llama_n_ubatch(ctx_tgt);

        auto & alora_scale       = batch.alora_scale;
        auto & alora_disabled_id = batch.alora_disabled_id;

        // fa27-up11: generation-only batches between prompt batches (LLAMA_SRV_GEN_STEPS)
        static const int gen_steps = [] { const char * e = getenv("LLAMA_SRV_GEN_STEPS"); return e ? atoi(e) : 0; }();
        static int gen_steps_done = 0;
        bool skip_prompts = false;
        if (gen_steps > 0 && !generating.empty()) {
            if (gen_steps_done < gen_steps) {
                skip_prompts = true;
                gen_steps_done++;
            } else {
                gen_steps_done = 0;
            }
        } else {
            gen_steps_done = 0;
        }

        // fa27-up11: equal prompt shares per iteration (LLAMA_SRV_PROMPT_FAIR)
        static const int prompt_fair_mode = [] { const char * e = getenv("LLAMA_SRV_PROMPT_FAIR"); return e ? atoi(e) : 0; }();
        const bool prompt_fair = prompt_fair_mode == 1;
        server_slot * srpt_first = nullptr;
        if (prompt_fair_mode == 2) {
            int64_t best = INT64_MAX;
            int n_prompt_slots = 0;
            iterate(slots, [&](server_slot & slot) {
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    n_prompt_slots++;
                    // fa27-up20: a request that has just arrived (STARTED) only has to read what is not already in
                    // its slot. Counting its whole prompt made a short new turn of a deep conversation wait behind
                    // any long read in progress (15 Nov 2026: 65-103 s in deepmix, minutes in production).
                    const int64_t left = slot.state == SLOT_STATE_STARTED
                        ? (int64_t) slot.task->n_tokens() - (slot.task->params.cache_prompt
                              ? (int64_t) slot.prompt.tokens.get_common_prefix(slot.task->tokens) : 0)
                        : (int64_t) slot.task->n_tokens() - (int64_t) slot.prompt.n_tokens();
                    if (left < best) {
                        best = left;
                        srpt_first = &slot;
                    }
                }
            });
            if (n_prompt_slots < 2) {
                srpt_first = nullptr;
            }
        }
        int32_t prompt_quota = INT32_MAX;
        if (prompt_fair) {
            int n_prompt_slots = 0;
            iterate(slots, [&](server_slot & slot) {
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    n_prompt_slots++;
                }
            });
            if (n_prompt_slots > 1) {
                prompt_quota = std::max<int32_t>(64, n_batch / n_prompt_slots);
            }
        }

        // srv-sched (20 Nov 2026): LLAMA_SRV_PROMPT_CAP_BUSY=N caps the prompt tokens of one server
        // pass at N (all prompt slots together) while another slot is generating. Without it the generating slot's
        // token rides along with a full -b 2048 prompt batch, so a stream beside a long read gets one token per whole
        // batch (8-11 s at 60-85K deep on the Ryzen AI Max+ APU). A lone read (nothing generating) is never capped; unset / 0 = off.
        // Prefer multiples of -ub and of the MTP draft ubatch (LLAMA_MTP_UBATCH, 512 on the Ryzen AI Max+ APU): the prompt part of
        // the pass then splits into whole ubatches / draft chunks. Composes with PROMPT_FAIR (mode 2: the shortest
        // remaining prompt is offered the N tokens first; mode 1: its per-slot quota applies inside the N) and with
        // GEN_STEPS (generation-only passes in between; the prompt passes carry N instead of n_batch).
        static const int prompt_cap_busy = [] { const char * e = getenv("LLAMA_SRV_PROMPT_CAP_BUSY"); return e ? atoi(e) : 0; }();
        const int32_t prompt_cap   = (prompt_cap_busy > 0 && !generating.empty()) ? prompt_cap_busy : INT32_MAX;
        const int32_t n_batch_gen  = batch.size(); // the generating slots' tokens, added above

        // next, batch any pending prompts without exceeding n_batch
        if (params_base.cont_batching || batch.size() == 0) {
            bool add_ok = true; // false means the batch is full, skip remaining slots

            for (int srpt_pass = 0; srpt_pass < (srpt_first ? 2 : 1); srpt_pass++) {
            iterate(slots, [&](server_slot & slot) {
                if (srpt_first && ((srpt_pass == 0) != (&slot == srpt_first))) {
                    return; // shortest remaining prompt goes first
                }
                if (!add_ok || batch.size() >= n_batch) {
                    return; // batch is full, skip remaining slots
                }

                if (skip_prompts && (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED)) {
                    return; // this iteration only advances the generating slots
                }

                if (!slot.is_processing() || slot.task->type == SERVER_TASK_TYPE_TTS || slot.task->type == SERVER_TASK_TYPE_REALTIME) {
                    return;
                }

                // check if we can batch this slot with the previous one
                if (slot_batched && !slot_batched->can_batch_with(slot)) {
                    return;
                }

                // check if this is a child slot
                if (slot.state == SLOT_STATE_WAIT_OTHER) {
                    SLT_DBG(slot, "%s", "waiting for parent slot to complete\n");
                    SLT_DBG(slot, "%s", "__TEST_TAG_WAIT_PARENT_SLOT__\n");
                    return;
                }

                // no prompt, the rows come from the audio stream
                if (slot.task->type == SERVER_TASK_TYPE_TRANSCRIBE_RT) {
                    return;
                }

                // this slot still has a prompt to be processed
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_STARTED) {
                    const auto & input_tokens = slot.task->tokens;

                    // LLAMA_SRV_PROMPT_CAP_BUSY: the pass's prompt share is used up, this slot waits for the next one
                    // (checked before the STARTED setup, so a new request is set up in the pass that reads its tokens)
                    const bool cap_this = prompt_cap != INT32_MAX && slot.can_split();
                    if (cap_this && (int32_t) (batch.size() - n_batch_gen) >= prompt_cap) {
                        return;
                    }

                    // used to determine the number of tokens added to the batch for the current slot
                    const auto n_tokens_prev = batch.size();

                    // TODO: maybe move branch to outside of this loop in the future
                    if (slot.state == SLOT_STATE_STARTED) {
                        slot.stats.update_prompt_start();

                        slot.state = SLOT_STATE_PROCESSING_PROMPT;

                        SLT_TRC(slot, "new prompt, n_ctx_slot = %d, n_keep = %d, task.n_tokens = %d\n",
                                slot.n_ctx, slot.task->params.n_keep, slot.task->n_tokens());

                        // print prompt tokens (for debugging)
                        /*if (1) {
                            // first 16 tokens (avoid flooding logs)
                            for (int i = 0; i < std::min<int>(16, input_tokens.size()); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        } else {
                            // all
                            for (int i = 0; i < (int) input_tokens.size(); i++) {
                                SLT_DBG(slot, "prompt token %3d: %6d '%s'\n", i, input_tokens[i], common_token_to_piece(ctx_tgt, input_tokens[i]).c_str());
                            }
                        }*/

                        // keep track how many tokens we can reuse from the previous state
                        int n_past = 0;

                        // empty prompt passed -> release the slot and send empty response
                        if (input_tokens.empty()) {
                            SLT_WRN(slot, "%s", "empty prompt - releasing slot\n");

                            slot.print_timings();
                            send_final_response(slot);
                            slot.release();

                            return;
                        }

                        // TODO: support memory-less logits computation
                        // a decision reads its logits from the one batch of its prompt
                        if (slot.task->need_logits() && !llama_get_memory(ctx_tgt) && slot.task->type != SERVER_TASK_TYPE_DECISION) {
                            send_error(slot, "the current context does not support logits computation. skipping", ERROR_TYPE_SERVER);
                            slot.release();
                            return;
                        }

                        if (!slot.can_split()) {
                            if (slot.task->n_tokens() > n_ubatch) {
                                send_error(slot,
                                           string_format(
                                               "input (%d tokens) is too large to process. increase the physical batch "
                                               "size (current batch size: %d)",
                                               slot.task->n_tokens(), n_ubatch),
                                           ERROR_TYPE_SERVER);
                                slot.release();
                                return;
                            }

                            if (slot.task->n_tokens() > slot.n_ctx) {
                                send_error(
                                    slot,
                                    string_format(
                                        "input (%d tokens) is larger than the max context size (%d tokens). skipping",
                                        slot.task->n_tokens(), slot.n_ctx),
                                    ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }
                        } else {
                            if (slot.task->n_tokens() >= slot.n_ctx) {
                                send_error(slot,
                                           string_format("request (%d tokens) exceeds the available context size (%d "
                                                         "tokens), try increasing it",
                                                         slot.task->n_tokens(), slot.n_ctx),
                                           ERROR_TYPE_EXCEED_CONTEXT_SIZE);
                                slot.release();
                                return;
                            }

                            // the outputs of a decision are read from one batch
                            const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;
                            if (n_decision_first >= 0 && slot.task->n_tokens() - n_decision_first > n_batch) {
                                send_error(slot,
                                           string_format("the question and its options (%d tokens) are too large to process. "
                                                         "increase the batch size (current batch size: %d)",
                                                         slot.task->n_tokens() - n_decision_first, n_batch),
                                           ERROR_TYPE_INVALID_REQUEST);
                                slot.release();
                                return;
                            }

                            if (slot.task->params.cache_prompt && !slot.task->is_stateless()) {
                                // reuse any previously computed tokens that are common with the new prompt
                                n_past = slot.prompt.tokens.get_common_prefix(input_tokens);

                                // the children start from the shared prefix, do not go past it
                                if (slot.task->n_tokens_shared > 0) {
                                    n_past = std::min(n_past, slot.task->n_tokens_shared);
                                }

                                // the outputs of a decision are read from the batch, so its first position must be evaluated
                                if (n_decision_first >= 0) {
                                    n_past = std::min(n_past, n_decision_first);
                                }

                                // if there is an alora invoked, don't cache after the invocation start
                                if (slot.alora_invocation_start > 0) {
                                    SLT_DBG(slot, "only caching to alora invocation start (n_past = %d, alora_invocation_start = %d)\n", n_past, slot.alora_invocation_start);
                                    n_past = std::min(n_past, slot.alora_invocation_start - 1);
                                }

                                const auto n_cache_reuse = slot.task->params.n_cache_reuse;

                                const bool can_cache_reuse =
                                    llama_memory_can_shift(llama_get_memory(ctx_tgt)) &&
                                    !slot.prompt.tokens.has_mtmd;

                                if (!can_cache_reuse && n_cache_reuse > 0) {
                                    SLT_WRN(slot, "cache reuse is not supported - ignoring n_cache_reuse = %d\n", n_cache_reuse);
                                }

                                // reuse chunks from the cached prompt by shifting their KV cache in the new position
                                if (can_cache_reuse && n_cache_reuse > 0) {
                                    GGML_ASSERT(!slot.prompt.tokens.has_mtmd);

                                    size_t head_c = n_past; // cache
                                    size_t head_p = n_past; // current prompt

                                    if (mctx) {
                                        // we should never reach this
                                        GGML_ABORT("not supported by multimodal");
                                    }

                                    SLT_DBG(slot, "trying to reuse chunks with size > %d, n_past = %d\n", n_cache_reuse, n_past);

                                    while (head_c < slot.prompt.tokens.size() &&
                                           head_p < input_tokens.size()) {

                                        size_t n_match = 0;
                                        while (head_c + n_match < slot.prompt.tokens.size() &&
                                               head_p + n_match < input_tokens.size()       &&
                                               slot.prompt.tokens[head_c + n_match] == input_tokens[head_p + n_match]) {
                                            n_match++;
                                        }

                                        if (n_match >= (size_t) n_cache_reuse) {
                                            SLT_TRC(slot, "reusing chunk with size %zu, shifting KV cache [%zu, %zu) -> [%zu, %zu)\n", n_match, head_c, head_c + n_match, head_p, head_p + n_match);
                                            //for (size_t i = head_p; i < head_p + n_match; i++) {
                                            //    SLT_DBG(slot, "cache token %3zu: %6d '%s'\n", i, prompt_tokens[i], common_token_to_piece(ctx_tgt, prompt_tokens[i]).c_str());
                                            //}

                                            const int64_t kv_shift = (int64_t) head_p - (int64_t) head_c;

                                            slot.mem.seq_rm (slot.id, head_p, head_c);
                                            slot.mem.seq_add(slot.id, head_c, head_c + n_match, kv_shift);

                                            for (size_t i = 0; i < n_match; i++) {
                                                slot.prompt.tokens.set_token(head_p + i, slot.prompt.tokens[head_c + i]);
                                                n_past++;
                                            }

                                            head_c += n_match;
                                            head_p += n_match;
                                        } else {
                                            head_c += 1;
                                        }
                                    }

                                    SLT_DBG(slot, "after context reuse, new n_past = %d\n", n_past);
                                }
                            } else {
                                // if we don't cache the prompt, we have to remove all previous tokens
                                n_past = 0;
                            }

                            llama_pos pos_next = slot.prompt.tokens.pos_next(n_past);

                            // number of cached tokens shared with the new prompt, before any checkpoint is restored
                            const int n_prefix = n_past;

                            // ref: https://github.com/ggml-org/llama.cpp/pull/24110
                            const bool has_new_tokens = (n_past < slot.task->n_tokens());

                            if (n_past > 0 && n_past <= slot.prompt.n_tokens()) {
                                const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                                if (pos_min == -1) {
                                    SLT_ERR(slot, "n_past = %d, slot.prompt.tokens.size() = %d, seq_id = %d, pos_min = %d\n", n_past, (int) slot.prompt.tokens.size(), slot.id, pos_min);
                                    GGML_ABORT("pos_min == -1, but n_past > 0 - should not happen: https://github.com/ggml-org/llama.cpp/pull/13833#discussion_r2116181237");
                                }

                                // when the prompt prefix does not match, print the tokens around the mismatch
                                // this is useful for debugging prompt caching
                                if (slots_debug) {
                                    const int np0 = std::max<int>(n_past - slots_n_diff, 0);
                                    const int np1 = std::min<int>(n_past + slots_n_diff + 2, std::min(slot.prompt.tokens.size(), slot.task->tokens.size()));

                                    std::stringstream ss0;
                                    std::stringstream ss1;

                                    std::stringstream st0;
                                    std::stringstream st1;

                                    ss0 << "old: ... ";
                                    ss1 << "new: ... ";

                                    for (int i = np0; i < np1; i++) {
                                        if (i == n_past) {
                                            ss0 << " | ";
                                            ss1 << " | ";
                                        }

                                        {
                                            const auto token = slot.prompt.tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss0 << piece;
                                            st0 << std::setw(8) << token;
                                        }

                                        {
                                            const auto token = slot.task->tokens[i];
                                            const auto piece = token != LLAMA_TOKEN_NULL ? common_token_to_piece(ctx_tgt, token) : "[mtmd]";
                                            ss1 << piece;
                                            st1 << std::setw(8) << token;
                                        }
                                    }

                                    SLT_WRN(slot, "%s\n", ss0.str().c_str());
                                    SLT_WRN(slot, "%s\n", ss1.str().c_str());

                                    SLT_WRN(slot, "%s\n", st0.str().c_str());
                                    SLT_WRN(slot, "%s\n", st1.str().c_str());
                                }

                                auto reuse = slot.prompt.get_reuse(n_past, has_new_tokens, n_swa_reuse, pos_min);

                                if (reuse.ckpt) {
                                    const auto & cur = *reuse.ckpt;

                                    // restore the context checkpoint
                                    if (!cur.load_tgt(ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) ||
                                        !cur.load_dft(ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY)) {
                                        if (cur.id_task != -1) {
                                            GGML_ABORT("failed to restore context checkpoint\n");
                                        }
                                        // restored from a slot file, not guaranteed to load - fall back to full prompt re-processing
                                        SLT_WRN(slot, "%s", "failed to load context checkpoint restored from a slot file\n");
                                        reuse = {};
                                    } else {
                                        // restore the draft's speculative state
                                        common_speculative_set_state(spec.get(), slot.id, cur.data_spec);

                                        SLT_TRC(slot, "restored context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_past = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, reuse.n_past, (float) cur.size() / 1024 / 1024);
                                    }
                                }

                                if (reuse.n_past == 0 && !reuse.ckpt) {
                                    SLT_TRC(slot, "forcing full prompt re-processing due to lack of cache data (likely due to SWA or hybrid/recurrent memory, see %s)\n",
                                            "https://github.com/ggml-org/llama.cpp/pull/13194#issuecomment-2868343055");
                                }

                                pos_next = reuse.pos_next;
                                n_past   = reuse.n_past;
                            }

                            {
                                // erase any checkpoints with pos_max > pos_next, or that cover tokens not shared with the new prompt
                                for (auto it = slot.prompt.checkpoints.begin(); it != slot.prompt.checkpoints.end();) {
                                    const auto & cur = **it;
                                    if (cur.pos_max > pos_next || cur.n_tokens > n_prefix) {
                                        SLT_TRC(slot, "erased invalidated context checkpoint (pos_min = %d, pos_max = %d, n_tokens = %" PRId64 ", n_swa = %d, pos_next = %d, size = %.3f MiB)\n", cur.pos_min, cur.pos_max, cur.n_tokens, n_swa, pos_next, (float) cur.size() / 1024 / 1024);
                                        it = slot.prompt.checkpoints.erase(it);
                                    } else {
                                        ++it;
                                    }
                                }
                            }
                        }

                        // [TAG_PROMPT_LOGITS]
                        if (n_past == slot.task->n_tokens() && n_past > 0) {
                            SLT_WRN(slot, "need to evaluate at least 1 token for each active slot (n_past = %d, task.n_tokens() = %d)\n", n_past, slot.task->n_tokens());
                            n_past--;
                            SLT_WRN(slot, "n_past was set to %d\n", n_past);
                        }

                        slot.stats.n_prompt_cached    = n_past;
                        slot.stats.n_prompt_processed = 0;

                        metrics.add_prompt_cached(n_past);

                        slot.prompt.tokens.keep_first(n_past);

                        // this is to signal the client that the request has started processing
                        if (slot.task->params.stream) {
                            if (slot.task->params.return_progress) {
                                // send initial 0% progress update if needed
                                send_partial_response(slot, {}, true);
                            } else {
                                // otherwise, for streaming without progress, signal HTTP to send the headers (i.e. 200 status)
                                send_partial_response(slot, {}, false, true);
                            }
                        }
                    } // end of SLOT_STATE_STARTED

                    if (!slot.can_split()) {
                        // cannot fit the prompt in the current batch - will try next iter
                        // with non-causal attention the whole batch must fit in one ubatch, see llama_decode
                        const int32_t n_batch_max = llama_get_causal_attn(ctx_tgt) ? n_batch : std::min(n_batch, n_ubatch);
                        if (batch.size() + slot.task->n_tokens() > n_batch_max) {
                            return;
                        }
                    }

                    // note: the prompt timing is advanced in post_decode(), so it does not cover
                    //       the tokens added to the batch below
                    slot.print_timings_pp();

                    // truncate any tokens that are beyond n_past for this slot
                    const llama_pos p0 = slot.prompt.tokens.pos_next();

                    SLT_TRC(slot, "cached n_tokens = %d, memory_seq_rm [%d, end)\n", slot.prompt.n_tokens(), p0);

                    slot.mem.seq_rm(slot.id, p0, -1);

                    // shared prompt prefix: once it is processed, the children continue from it with their own prompt
                    bool wait_shared = false;
                    if (slot.task->n_tokens_shared > 0) {
                        const bool is_shared_done = slot.prompt.n_tokens() == slot.task->n_tokens_shared;
                        for (auto & other : slots) {
                            if (other.state != SLOT_STATE_WAIT_OTHER || other.task->id_parent != slot.task->id) {
                                continue;
                            }
                            if (is_shared_done) {
                                SLT_TRC(slot, " - copying shared prompt (%d tokens) to child %d\n", slot.prompt.n_tokens(), other.id);
                                slot.copy_prompt_to(other);
                                other.state = SLOT_STATE_STARTED;
                            } else {
                                wait_shared = true;
                            }
                        }
                    }

                    // If using an alora, there may be uncached tokens that come
                    // before the invocation sequence. When this happens, the
                    // tokens before the invocation sequence need to be
                    // processed without the adapter in a separate batch, then
                    // the adapter needs to be enabled for the remaining tokens.
                    if (lora_all_alora(slot.lora) && slot.alora_invocation_start - 1 > slot.prompt.n_tokens()) {
                        SLT_DBG(slot, "processing pre-alora tokens without the adapter (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                        const auto & enabled_loras = lora_get_enabled_ids(slot.lora);
                        GGML_ASSERT(enabled_loras.size() == 1);
                        alora_scale = slot.lora[enabled_loras[0]].scale;
                        slot.lora[enabled_loras[0]].scale = 0.0f;
                        alora_disabled_id = enabled_loras[0];
                    }

                    bool do_checkpoint = params_base.n_ctx_checkpoints > 0;

                    // make checkpoints only for completion tasks
                    do_checkpoint = do_checkpoint && slot.task->type == SERVER_TASK_TYPE_COMPLETION;

                    // make a checkpoint of the parts of the memory that cannot be rolled back.
                    // checkpoints are created only if:
                    // - the model does not support partial sequence removal
                    // - the model uses SWA (and we are not using `swa_full`)
                    // - the model supports partial sequence removal but only up to a fixed bound
                    do_checkpoint = do_checkpoint && (
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                            ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS ||
                            n_swa > 0);

                    // TODO: do the same for all models, then remove process_mtmd_chunk()
                    if (use_mixed_batch() && !slot.can_split() && input_tokens.has_mtmd) {
                        if (!add_prompt_mixed(slot)) {
                            return;
                        }
                    }

                    bool has_mtmd = false;

                    // check if we should process the mtmd chunk
                    while (true) {
                        auto cur_token_idx = slot.prompt.n_tokens();
                        if (
                            cur_token_idx >= slot.task->n_tokens() ||
                            input_tokens[cur_token_idx] != LLAMA_TOKEN_NULL // encountered a text token
                        ) {
                            break;
                        }

                        // process the mtmd chunk
                        // note: it submits its own decode, potentially be async
                        //       so the timing is queued and flushed on the next sync
                        metrics_pre_decode();

                        // encode on the worker thread, so we can still handle metrics tasks
                        size_t n_tokens_out = 0;
                        int32_t res = 0;
                        queue_tasks.yield_to_queue([&]() {
                            res = process_mtmd_chunk(slot, slot.mbatch, cur_token_idx, n_tokens_out);
                        });

                        if (res != 0) {
                            SLT_ERR(slot, "failed to process mtmd chunk, res = %d\n", res);
                            send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                            slot.release();
                            return; // the slot is done, skip it entirely
                        }

                        metrics_queue_prompt(n_tokens_out);
                        slot.stats.n_prompt_processed += n_tokens_out;
                        slot.stats.update_prompt_last();

                        // add the mtmd chunk to cache
                        {
                            const auto & chunk = input_tokens.find_chunk(cur_token_idx);
                            // the chunk is already in the KV cache at this point, so we don't need to keep its data around
                            slot.prompt.tokens.push_back_placeholder(chunk.get());
                        }

                        has_mtmd = true;
                    }

                    const auto & spans = slot.task->params.message_spans;
                    const auto last_user_pos = spans.last_user_message_pos();

                    const int32_t n_decision_first = slot.task->type == SERVER_TASK_TYPE_DECISION ? slot.task->decision.pos_first() : -1;

                    // add prompt tokens for processing in the current batch
                    while (slot.prompt.n_tokens() < slot.task->n_tokens() && batch.size() < n_batch &&
                           (int32_t) (batch.size() - n_tokens_prev) < prompt_quota &&
                           (!cap_this || (int32_t) (batch.size() - n_batch_gen) < prompt_cap)) {
                        // get next token to process
                        llama_token cur_tok = input_tokens[slot.prompt.n_tokens()];
                        if (cur_tok == LLAMA_TOKEN_NULL) {
                            break; // end of text chunk
                        }

                        // stop at the end of the shared prefix, the children are started from this state
                        if (wait_shared && slot.prompt.n_tokens() == slot.task->n_tokens_shared) {
                            break;
                        }

                        // the outputs of a decision are read from one batch, do not split them
                        if (slot.prompt.n_tokens() == n_decision_first && batch.size() + slot.task->n_tokens() - n_decision_first > n_batch) {
                            break;
                        }

                        // if this is an alora request with pre-invocation
                        // tokens that are not cached, we need to stop filling
                        // this batch at those pre-invocation tokens.
                        if (alora_scale > 0 && slot.prompt.n_tokens() == slot.alora_invocation_start - 1) {
                            SLT_DBG(slot, "stop prompt batch filling at (n_tokens = %d, alora_invocation_start = %d)\n", slot.prompt.n_tokens(), slot.alora_invocation_start);
                            break;
                        }

                        // embedding requires all tokens in the batch to be output;
                        // MTP also wants logits at every prompt position so the
                        // streaming hook can mirror t_h_nextn into ctx_dft.
                        add_ok &= batch.add(slot.id,
                            cur_tok,
                            /* pos       = */ slot.prompt.tokens.pos_next(),
                            /* output    = */ slot.need_embd(),
                            /* is_prompt = */ true);
                        slot.set_batch_decision(batch, slot.prompt.n_tokens());
                        slot.prompt.tokens.push_back(cur_tok);

                        // break at the last user message, or at user messages at least min step past the last checkpoint
                        if (do_checkpoint && spans.is_user_start(slot.prompt.n_tokens())) {
                            const auto pos = slot.prompt.n_tokens();
                            const auto & checkpoints = slot.prompt.checkpoints;

                            if (pos == last_user_pos || checkpoints.empty() || pos > checkpoints.back()->n_tokens + params_base.checkpoint_min_step) {
                                break;
                            }
                        }

                        // process the last few tokens of the prompt separately in order to allow for a checkpoint to be created.
                        // create checkpoints that many tokens before the end of the prompt:
                        //  - 4 + n_ubatch
                        //  - 4
                        // ref: https://github.com/ggml-org/llama.cpp/pull/20288
                        if (do_checkpoint) {
                            static const int checkpoint_offsets[] = {4 + n_ubatch, 4};

                            bool should_break = false;
                            for (int offset : checkpoint_offsets) {
                                const int n_last = std::min(n_batch, offset);
                                if (slot.task->n_tokens() == slot.prompt.n_tokens() + n_last) {
                                    should_break = true;
                                    break;
                                }
                            }
                            if (should_break) {
                                break;
                            }
                        }
                    }

                    // the number of tokens added to the batch for the current slot
                    const auto n_tokens_cur = batch.size() - n_tokens_prev;

                    const auto n_tokens_start = slot.prompt.n_tokens() - n_tokens_cur;

                    const bool near_prompt_end = slot.task->n_tokens() < slot.prompt.n_tokens() + n_ubatch;

                    const bool is_user_start = spans.is_user_start(n_tokens_start);
                    const bool is_last_user_message = n_tokens_start == last_user_pos;

                    // entire prompt has been processed
                    if (slot.prompt.n_tokens() == slot.task->n_tokens()) {
                        slot.state = SLOT_STATE_DONE_PROMPT;

                        GGML_ASSERT(batch.size() > 0);

                        // extract the logits only for the last token
                        batch.set_output(batch.size() - 1, true);

                        // and at the answer of each packed question
                        for (const int32_t pos : slot.task->decision.label_pos) {
                            batch.set_output(batch.size() - slot.task->n_tokens() + pos, true);
                        }

                        slot.stats.n_gen = 0;
                        slot.i_batch     = batch.size() - 1;

                        slot.init_sampler();
                    } else {
                        // skip ordinary mid-prompt checkpoints, unless the batch starts a user
                        // message or we are near the end of the prompt
                        if (!is_user_start && !near_prompt_end) {
                            do_checkpoint = false;
                        }
                    }

                    const auto pos_min = llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), slot.id);
                    const auto pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), slot.id);

                    // nothing to checkpoint yet
                    // TODO: is this check needed?
                    if (do_checkpoint && pos_min < 0) {
                        do_checkpoint = false;
                    }

                    // do not checkpoint after mtmd chunks
                    do_checkpoint = do_checkpoint && !has_mtmd;

                    // no need to create checkpoints that are too close together, unless it's the last user message
                    do_checkpoint = do_checkpoint && (
                            slot.prompt.checkpoints.empty() ||
                            is_last_user_message || near_prompt_end ||
                            n_tokens_start > slot.prompt.checkpoints.back()->n_tokens + params_base.checkpoint_min_step);
                    SLT_DBG(slot, "main/do_checkpoint = %s, pos_min = %d, pos_max = %d\n", do_checkpoint ? "yes" : "no", pos_min, pos_max);

                    // note: we create the checkpoint before calling llama_decode(), so the current batch is not
                    //       yet processed and therefore it is not part of the checkpoint.
                    if (do_checkpoint) {
                        create_checkpoint(slot, n_tokens_cur, pos_min, pos_max);
                    }
                }

                if (!slot_batched) {
                    slot_batched = &slot;
                }
            });
            }
        }
    }

    // see https://github.com/ggml-org/llama.cpp/pull/29969
    // TODO @ngxson : maybe remove this once we use "mixed" batch everywhere
    bool use_mixed_batch() const {
        return !llama_get_memory(ctx_tgt) || !llama_get_causal_attn(ctx_tgt);
    }

    // add the rest of the prompt to the batch, the mtmd chunks are added as embeddings next to the text tokens
    // the caller makes sure that it fits in the batch
    // returns false on error, the slot is then released
    bool add_prompt_mixed(server_slot & slot) {
        const auto & input_tokens = slot.task->tokens;
        const auto n_tokens_prev = batch.size();

        while (slot.prompt.n_tokens() < slot.task->n_tokens()) {
            const auto cur_token_idx = slot.prompt.n_tokens();
            const llama_token cur_tok = input_tokens[cur_token_idx];

            if (cur_tok != LLAMA_TOKEN_NULL) {
                const bool add_ok = batch.add(slot.id,
                    cur_tok,
                    /* pos       = */ slot.prompt.tokens.pos_next(),
                    /* output    = */ slot.need_embd(),
                    /* is_prompt = */ true);
                GGML_ASSERT(add_ok);
                slot.set_batch_decision(batch, cur_token_idx);
                slot.prompt.tokens.push_back(cur_tok);
                continue;
            }

            const auto & chunk = input_tokens.find_chunk(cur_token_idx);

            float * embd = slot.mbatch ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            if (!embd) {
                // encode on the worker thread, so we can still handle metrics tasks
                int32_t res = 0;
                queue_tasks.yield_to_queue([&]() {
                    res = encode_mtmd_chunk(slot, slot.mbatch, cur_token_idx);
                });
                embd = res == 0 ? mtmd_batch_get_output_embd(slot.mbatch.get(), chunk.get()) : nullptr;
            }

            if (!embd || !add_mtmd_chunk(slot, chunk.get(), embd, batch)) {
                SLT_ERR(slot, "%s", "failed to process mtmd chunk\n");
                // the batch must not keep the entries of a released slot
                batch.truncate(n_tokens_prev);
                send_error(slot, "failed to process mtmd chunk", ERROR_TYPE_SERVER);
                slot.release();
                return false;
            }

            slot.prompt.tokens.push_back_placeholder(chunk.get());
        }

        return true;
    }

    // returns true = success ; false = retry with smaller batch size
    // throw std::runtime_error on fatal error
    bool decode(int32_t & n_batch, int32_t off) {
        SRV_DBG("n_batch (effective) = %d, off = %d\n", n_batch, off);

        metrics_pre_decode();

        if (batch.size() == 0) {
            SRV_WRN("%s", "no tokens to decode\n");

            if (++n_empty_consecutive > 3) {
                GGML_ABORT("fatal error - please provide logs and repro in %s\n", "https://github.com/ggml-org/llama.cpp/pull/20277");
            }

            return true; // nothing to decode
        } else {
            n_empty_consecutive = 0;
        }

        // TODO @ngxson : dft model may have different n_embd than the tgt model, so we check & reject if that's the case
        // this case is not currently used by any models, but may need to be supported in the future
        if (spec && batch.has_embd()) {
            if (llama_model_n_embd_inp(model_dft) != llama_model_n_embd_inp(model_tgt)) {
                SRV_ERR("%s", "unsupported batch.has_embd + spec case\n");
                throw std::runtime_error("unsupported batch.has_embd + spec case");
            }
        }

        bool has_output = false;
        for (int i = off; i < off + batch.view.size(); ++i) {
            has_output |= batch.tokens[i].output;
        }

        // yield to the queue, so we can still handle metrics tasks while decoding
        // note: the sync is done here too, so that the wait is also covered by the yield
        int ret = 0;
        queue_tasks.yield_to_queue([&]() {
            {
                // r5: with LLAMA_SRV_STAGGER on, the shared path's decode-call time and its own-lane waits inside the call
                const bool sh = stg_ok && srv_ht_on();
                uint64_t   w0[6] = {}, w1[6] = {};
                const int64_t t0 = sh ? ggml_time_us() : 0;
                if (sh) {
                    srv_host_waits(w0);
                }
                srv_ht_scope ht_decode(SRV_HT_DECODE);
                ret = llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.view.get());
                if (sh) {
                    srv_host_waits(w1);
                    srv_ht_add(SRV_HT_STG_SH_DEC_US, ggml_time_us() - t0);
                    srv_ht_add(SRV_HT_STG_SH_DEC_OWN_US, (int64_t) (w1[0] - w0[0]));
                }
            }
            if (ret == 0 && has_output) {
                srv_ht_scope ht_sync(SRV_HT_SYNC);
                llama_synchronize(ctx_tgt);
            }
        });

        if (ret != 0) {
            {
                std::string err;

                if (n_batch == 1 && ret == 1) {
                    // TODO: try to terminate only the largest active slot/sequence and continue with the rest
                    //       need to remove the tokens from the current batch too
                    err = "Context size has been exceeded.";
                }

                if (ret == -1) {
                    err = "Invalid input batch.";
                }

                if (ret < -1) {
                    // TODO: update slot state based on llama_memory_seq_pos_min() and llama_memory_seq_pos_max()
                    err = "Compute error.";
                }

                // TODO: handle ret == 2 (abort) when we start aborting

                if (!err.empty()) {
                    SRV_ERR("%s off = %d, n_batch = %d, ret = %d\n", err.c_str(), off, n_batch, ret);

                    for (auto & slot : slots) {
                        if (slot.is_processing()) {
                            send_error(slot, err);
                            slot.release();

                            // note: it's complicated to keep track of how much of the current batch has been
                            //       processed before the error occurred, so we simply clear the entire context
                            slot.prompt_clear();
                        }
                    }

                    // stop, do not retry with smaller batch size
                    throw std::runtime_error(err);
                }
            }

            // retry with half the batch size to try to find a free slot in the KV cache
            if (!try_clear_idle_slots()) {
                n_batch /= 2;
            }

            SRV_WRN("failed to find free space in the KV cache, retrying with smaller batch size, off = %d, n_batch = %d, ret = %d\n", off, n_batch, ret);

            return false; // retry with the updated n_batch
        } else {
            // success, apply batch metrics
            metrics_post_decode(off, batch.view.size(), has_output);
        }

        // TODO: avoid restoring the draft context and re-evaluating the drafted tokens when not needed [TAG_SPEC_AVOID_DRAFT_REEVAL]
        //       for now, always re-evaluate for simplicity
        //       ref: https://github.com/ggml-org/llama.cpp/pull/22728#issuecomment-4400925384
        if (spec) {
            bool ok = true;
            // arc/read-gemm: tell the draft implementations how much prompt each slot still has to read after this
            // batch (0 for a slot that is not reading a prompt); see LLAMA_SPEC_MTP_SKIP_PROMPT
            for (auto & slot : slots) {
                int32_t n_remaining = 0;
                if (slot.state == SLOT_STATE_PROCESSING_PROMPT && slot.task) {
                    n_remaining = std::max<int32_t>(0, (int32_t) slot.task->n_tokens() - (int32_t) slot.prompt.n_tokens());
                }
                common_speculative_set_prompt_remaining(spec.get(), slot.id, n_remaining);
            }
            queue_tasks.yield_to_queue([&]() {
                srv_ht_scope ht_spp(SRV_HT_SPEC_PROCESS);
                ggml_trace("spp0", 0, 0);
                ok = common_speculative_process(spec.get(), batch.view);
                ggml_trace("spp1", 0, 0);
            });

            if (!ok) {
                SRV_ERR("%s", "failed to process speculative batch\n");

                // TODO: handle error
                throw std::runtime_error("failed to process speculative batch");
            }
        }

        // handle `n_cmpl > 1` tasks - when the main prompt is processed, activate all child tasks too
        for (auto & slot : slots) {
            if (slot.state == SLOT_STATE_DONE_PROMPT && slot.task->is_parent()) {
                std::vector<server_slot *> children;
                for (auto & other : slots) {
                    if (other.state == SLOT_STATE_WAIT_OTHER && slot.task->id == other.task->id_parent) {
                        children.push_back(&other);
                    }
                }

                // all children slots should already launched by launch_slots_with_parent_task()
                // copy state to the child slots
                for (auto & child : children) {
                    SLT_TRC(slot, " - copying state to child %d\n", child->id);

                    GGML_ASSERT(child->state == SLOT_STATE_WAIT_OTHER);
                    // children with their own prompt are started at the end of the shared prefix
                    GGML_ASSERT(slot.task->n_tokens_shared == 0);

                    slot.copy_state_to(*child);
                    child->state = SLOT_STATE_DONE_PROMPT;
                }
            }
        }

        return true;
    }

    void post_decode(int32_t n_batch_tokens, int32_t off) {
        // for checking if a given batch index is inside the current sub-batch
        auto is_inside_view = [&](int32_t idx) {
            return idx >= off && idx < off + n_batch_tokens;
        };

        // TODO @ngxson : it's tricky to make sub-batch compatible with common_sampler_sample_and_accept_n,
        // so for now we will throw an error in this case: https://github.com/ggml-org/llama.cpp/issues/24840
        iterate(slots, [&](server_slot & slot) {
            for (auto & i : slot.spec_i_batch) {
                if (!is_inside_view(i)) {
                    throw std::runtime_error(string_format("speculative batch index %d is not inside the current sub-batch [%d, %d)", i, off, off + n_batch_tokens));
                }
            }
        });

        auto accept_special_token = [&](server_slot & slot, llama_token token) {
            return params_base.special ||
                slot.task->params.sampling.preserved_tokens.find(token) != slot.task->params.sampling.preserved_tokens.end();
        };

        iterate(slots, [&](server_slot & slot) {
            // optionally send prompt processing progress
            if (slot.state == SLOT_STATE_PROCESSING_PROMPT || slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->params.stream && slot.task->params.return_progress) {
                    send_partial_response(slot, {}, true);
                }
            }

            if (!is_inside_view(slot.i_batch)) {
                // the required token not in this sub-batch, skip
                return;
            }

            if (slot.state == SLOT_STATE_DONE_PROMPT) {
                if (slot.task->type == SERVER_TASK_TYPE_EMBEDDING) {
                    // prompt evaluated for embedding
                    send_embedding(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_RERANK) {
                    send_rerank(slot, batch.view);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                if (slot.task->type == SERVER_TASK_TYPE_DECISION) {
                    send_decision(slot, batch.view, slot.i_batch - off);
                    slot.release();
                    slot.i_batch = -1;
                    return;
                }

                GGML_ASSERT(slot.task->need_sampling());

                // prompt evaluated for next-token prediction
                slot.state = SLOT_STATE_GENERATING;
                slot.ht_begin();
                slot.pf_begin();

                if (slot.can_speculate()) {
                    common_speculative_begin(spec.get(), slot.id, slot.prompt.tokens.get_text_tokens());
                }
            } else if (slot.state != SLOT_STATE_GENERATING) {
                return;
            }

            if (slot.can_speculate() && !slot.spec_draft.empty()) {
                return; // sample using speculative decoding
            }

            // shifted according to the current sub-batch
            const int tok_idx = slot.i_batch - off;

            llama_token id;
            {
                srv_ht_scope ht_sample(SRV_HT_SAMPLE);
                scoped_timer timer(t_sampl, n_sampl);
                id = common_sampler_sample(slot.smpl.get(), slot.ctx_tgt, tok_idx);
            }

            slot.i_batch = -1;

            common_sampler_accept(slot.smpl.get(), id, true);

            // here we have synchronized the llama_context (due to the sampling above), so we can do time measurement
            const int64_t t_now = ggml_time_us();

            slot.stats.n_gen += 1;

            if (slot.stats.n_gen == 1) {
                slot.stats.update_prompt_last();
                slot.t_print_last = t_now;
                slot.n_gen_last = 0;
            }

            slot.stats.update_gen_last();

            completion_token_output result;
            result.tok          = id;
            result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
            result.prob         = 1.0f; // TODO: set it here instead of doing inside populate_token_probs

            if (slot.task->params.sampling.n_probs > 0) {
                populate_token_probs(slot, result, slot.task->params.post_sampling_probs, params_base.special, tok_idx);
            }

            if (!process_token(result, slot)) {
                // release slot because of stop condition
                slot.print_timings();
                send_final_response(slot);
                slot.release();

                return;
            }

            slot.print_timings_tg();
        });

        // speculative decoding - main model sample and accept
        iterate(slots, [&](server_slot & slot) {
            if (slot.state != SLOT_STATE_GENERATING || !slot.can_speculate() ||
                    slot.spec_draft.empty() || slot.spec_i_batch.empty()) {
                return;
            }

            // save the original draft size
            const size_t n_draft = slot.spec_draft.size();

            GGML_ASSERT(n_draft > 0);

            // batch indices of the draft tokens, used to get the token probabilities below
            auto spec_i_batch = std::move(slot.spec_i_batch);

            // verify and try to accept the draft
            {
                common_sampler_ptr smpl_save(common_sampler_clone(slot.smpl.get()));

                // LLAMA_SRV_SPEC_TAPE: the tape of this verify batch is disarmed when this step is done, whichever path
                struct spec_tape_guard {
                    server_slot & sl;
                    ~spec_tape_guard() {
                        if (sl.spec_tape_armed) {
                            llama_spec_tape_disarm(sl.ctx_tgt, sl.id);
                            sl.spec_tape_armed = false;
                        }
                        sl.spec_tape_devsaved = false;
                    }
                } spec_tape_guard_ { slot };

                // LLAMA_SRV_SPEC_TAPE=2: the replay after a checked rejection: compare its state after the accepted rows
                // (rollback plane 1: one token before the end of the replay batch) and its next-token logits (last row)
                // with what the tape path gave
                if (slot.spec_is_replay && slot.spec_tape_chk.active) {
                    auto & chk = slot.spec_tape_chk;
                    chk.active = false;

                    const llama_vocab * vocab_t = llama_model_get_vocab(llama_get_model(slot.ctx_tgt));
                    const int32_t n_vocab = llama_vocab_n_tokens(vocab_t);

                    std::vector<uint8_t> s_replay(chk.state.size());
                    const bool have_state = !chk.state.empty() && slot.spec_draft.size() == chk.n_keep &&
                        llama_spec_tape_read_state(slot.ctx_tgt, slot.id, 1, s_replay.data(), s_replay.size()) == s_replay.size();

                    double s_max = 0.0;
                    size_t s_ndiff = 0;
                    if (have_state) {
                        const size_t nf = s_replay.size()/sizeof(float);
                        const float * a = (const float *) chk.state.data();
                        const float * b = (const float *) s_replay.data();
                        for (size_t i = 0; i < nf; ++i) {
                            if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                                s_ndiff++;
                                s_max = std::max(s_max, (double) std::fabs(a[i] - b[i]));
                            }
                        }
                    }

                    const float * lr = llama_get_logits_ith(slot.ctx_tgt, spec_i_batch.back());
                    double l_max = 0.0;
                    llama_token arg_replay = LLAMA_TOKEN_NULL;
                    if (lr != nullptr && (int32_t) chk.logits.size() == n_vocab) {
                        float best = -INFINITY;
                        for (int32_t i = 0; i < n_vocab; ++i) {
                            l_max = std::max(l_max, (double) std::fabs(lr[i] - chk.logits[i]));
                            if (lr[i] > best) {
                                best = lr[i];
                                arg_replay = i;
                            }
                        }
                    }
                    if (arg_replay != chk.argmax) {
                        srv_ht_add(SRV_HT_N_TAPE_CHECK_TOKDIFF, 1);
                    }
                    SLT_INF(slot, "tape-check B (k = %u): tape vs replay: state %s (%zu floats differ, max |diff| %g), "
                            "next-token logits max |diff| %g, argmax tape %d replay %d%s\n",
                            chk.n_keep - 1, have_state ? "compared" : "NOT compared", s_ndiff, s_max, l_max,
                            (int) chk.argmax, (int) arg_replay, arg_replay == chk.argmax ? "" : " (DIFFERENT)");
                    chk.state.clear();
                    chk.logits.clear();
                }

                GGML_ASSERT(spec_i_batch.size() == n_draft + 1);
                GGML_ASSERT(slot.spec_draft_q.empty() || (slot.spec_draft_q.size() == slot.spec_draft.size()));
                const auto & synth_probs = common_speculative_get_synth_probs(spec.get());

                // drafters that fill no distribution fall back here
                const bool use_rejection = slot.use_spec_rejection() && !slot.spec_draft_q.empty();
                static const bool replay_verify = [] { const char * e = getenv("LLAMA_SRV_REPLAY_VERIFY"); return e != nullptr && atoi(e) != 0; }();

                std::vector<llama_token> accepted;
                {
                srv_ht_scope ht_sample(SRV_HT_SAMPLE);
                if (!synth_probs.empty()) {
                    // synthetic acceptance replaces verification entirely, so it comes first
                    accepted = server_sample_and_accept_synth(
                            slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft,
                            synth_probs, slot.spec_synth_rng, slot.spec_is_replay);
                } else if (slot.spec_is_replay && (slot.use_spec_rejection() || !replay_verify)) {
                    // a replayed draft holds only tokens the target already chose, so it is accepted whole: verifying it again
                    // (argmax at temp 0) can disagree with the first pass (other batch shape, restored state) and restore the
                    // checkpoint again without end, with no token emitted. LLAMA_SRV_REPLAY_VERIFY=1 restores the re-check
                    accepted = server_accept_replay(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                } else if (use_rejection) {
                    accepted = common_sampler_sample_and_accept_n_rejection(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft, slot.spec_draft_q);
                } else {
                    // LLAMA_SRV_SPEC_GREEDY_FAST=1: for a greedy-equivalent sampler, rows with a unique largest raw logit
                    // take that token without the sampler chain (same tokens, see common_sampler_greedy_equivalent)
                    if (slot.greedy_fast_on()) {
                        common_sampler_fast_stats st;
                        accepted = common_sampler_sample_and_accept_n_greedy_fast(slot.smpl.get(), slot.ctx_tgt, spec_i_batch,
                                slot.spec_draft, slot.greedy_fast_mask, srv_spec_ids_mode(), st);
                        srv_ht_add(SRV_HT_N_FAST_ROWS,   st.n_fast);
                        srv_ht_add(SRV_HT_N_SLOW_ROWS,   st.n_slow);
                        srv_ht_add(SRV_HT_N_IDS_ROWS,    st.n_ids);
                        srv_ht_add(SRV_HT_N_IDS_CHECK,   st.n_ids_check);
                        srv_ht_add(SRV_HT_N_IDS_TOKDIFF, st.n_ids_tokdiff);
                        if (st.n_ids_tokdiff > 0) {
                            SLT_WRN(slot, "device argmax self-check: %lld verify rows where the device token differs\n",
                                    (long long) st.n_ids_tokdiff);
                        }
                    } else {
                        accepted = common_sampler_sample_and_accept_n(slot.smpl.get(), slot.ctx_tgt, spec_i_batch, slot.spec_draft);
                    }
                }
                }

                GGML_ASSERT(accepted.size() >= 1);

                const uint32_t n_rollback = slot.spec_draft.size() + 1 - accepted.size();

                // the recurrent snapshots are only guaranteed for batches of up to n_rs_seq + 1 tokens, so a longer draft uses its checkpoint
                const bool use_ckpt_tgt =
                    ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_FULL ||
                    (ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS && !slot.spec_rs_strided && n_draft > llama_n_rs_seq(ctx_tgt));

                // check for partial draft acceptance
                if (n_rollback > 0 && use_ckpt_tgt) {
                    const bool rollback_in_rs = ctx_tgt_seq_rm_type == COMMON_CONTEXT_SEQ_RM_TYPE_RS &&
                                                n_rollback <= llama_n_rs_seq(ctx_tgt);

                    // LLAMA_SRV_SPEC_RS_TAIL=1: a long draft rejected within its last n_rs_seq tokens is rolled back with the
                    // recurrent snapshots that the verify batch wrote for its last n_rs_seq + 1 tokens, as a short MTP draft
                    // is, instead of restoring the checkpoint and decoding the accepted part again. It takes effect only when
                    // the memory accepts the rollback, which for a ubatch longer than n_rs_seq + 1 needs LLAMA_RS_LONG_TAIL=1
                    // in the library; refused, nothing is changed and the checkpoint is restored as before
                    static const bool rs_tail = [] { const char * e = getenv("LLAMA_SRV_SPEC_RS_TAIL"); return e != nullptr && atoi(e) != 0; }();

                    bool rolled_back = false;
                    if (rs_tail && rollback_in_rs && !slot.spec_is_replay) {
                        srv_ht_scope ht_rm(SRV_HT_SEQ_RM);
                        const llama_pos p0 = slot.prompt.tokens.pos_next() - (llama_pos) n_rollback;
                        rolled_back = llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, p0, -1);
                    }

                    // LLAMA_SRV_SPEC_TAPE: rows 0..k of the verify batch (the sampled token and the k accepted draft
                    // tokens, k = accepted.size() - 1) are kept. Their attention cells stay as the verify batch wrote
                    // them; the recurrent state is restored from the checkpoint and rebuilt over the same rows from the
                    // tape, which gives the verify graph's own state after row k. The normal path below then emits the
                    // accepted tokens and removes the cells of rows k+1..n. Mode 2 runs both paths and keeps the replay
                    bool tape_done = false;
                    if (!rolled_back && slot.spec_tape_armed && !slot.spec_is_replay) {
                        srv_ht_scope ht_tape(SRV_HT_TAPE);

                        const int      mode   = srv_spec_tape_mode();
                        const uint32_t n_keep = (uint32_t) accepted.size();
                        const llama_pos pos_tk = slot.prompt.tokens.pos_next() - (llama_pos) n_rollback; // = pos0 + n_keep

                        if (mode == 1) {
                            if (!slot.spec_tape_devsaved) {
                                GGML_ASSERT(slot.spec_ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                            }
                            // with a device checkpoint the rebuild reads the old state from it; keep it armed until
                            // the rebuild is known to have worked (a failure restores from it below)
                            const int32_t rc = srv_spec_tape_rebuild(slot.ctx_tgt, slot.id, (int32_t) n_keep, slot.spec_tape_devsaved);
                            if (rc == 0) {
                                rolled_back = true;
                                tape_done   = true;
                                srv_ht_add(SRV_HT_N_TAPE, 1);
                                if (trace > 0) {
                                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens (recurrent state rebuilt from the tape)\n", accepted.size() - 1, slot.spec_draft.size());
                                }
                            } else {
                                // the restore below loads the checkpoint again and replays, as without the tape
                                srv_ht_tape_fallback(rc);
                                if (slot.spec_tape_devsaved) {
                                    // the host checkpoint was not taken: copy the device checkpoint back into the cell,
                                    // then take the host checkpoint from it, so the restore path below has a valid one
                                    const int32_t rr = llama_spec_tape_restore(slot.ctx_tgt, slot.id);
                                    if (rr != 0) {
                                        GGML_ABORT("speculative tape: device checkpoint restore failed (%d) after a failed rebuild (%d), slot %d "
                                                   "(see the tape_follow_tail warning above for the cell state)", rr, rc, slot.id);
                                    }
                                    srv_ht_add(SRV_HT_N_DEVCKPT_RESTORE, 1);
                                    slot.spec_ckpt.update_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
                                    slot.spec_tape_devsaved = false;
                                }
                            }
                        } else if (mode == 2) {
                            const size_t n_state = llama_spec_tape_read_state(slot.ctx_tgt, slot.id, 0, nullptr, 0);
                            std::vector<uint8_t> s_verify(n_state);
                            std::vector<uint8_t> s_rebuilt(n_state);

                            int32_t rc = -7;
                            const bool have_verify = n_state > 0 &&
                                llama_spec_tape_read_state(slot.ctx_tgt, slot.id, 0, s_verify.data(), n_state) == n_state;

                            // C: the device checkpoint copied back must equal the host checkpoint loaded, bit for bit
                            if (have_verify && slot.spec_tape_devsaved) {
                                std::vector<uint8_t> s_dev(n_state);
                                std::vector<uint8_t> s_host(n_state);
                                const int32_t rr = llama_spec_tape_restore(slot.ctx_tgt, slot.id);
                                const bool ok_dev = rr == 0 && llama_spec_tape_read_state(slot.ctx_tgt, slot.id, 0, s_dev.data(), n_state) == n_state;
                                GGML_ASSERT(slot.spec_ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                                const bool ok_host = llama_spec_tape_read_state(slot.ctx_tgt, slot.id, 0, s_host.data(), n_state) == n_state;
                                const bool same = ok_dev && ok_host && memcmp(s_dev.data(), s_host.data(), n_state) == 0;
                                if (!same) {
                                    srv_ht_add(SRV_HT_N_DEVCKPT_CHECK_BAD, 1);
                                }
                                SLT_INF(slot, "tape-check C: device checkpoint restore vs host checkpoint load: %s (restore %d)\n",
                                        same ? "bitwise identical" : "DIFFERENT", (int) rr);
                            }

                            if (have_verify) {
                                // A: the rebuild over every row of the batch must give the verify graph's final state, bit for bit
                                GGML_ASSERT(slot.spec_ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                                rc = srv_spec_tape_rebuild(slot.ctx_tgt, slot.id, (int32_t) n_draft + 1, true);
                            }
                            if (rc == 0 && llama_spec_tape_read_state(slot.ctx_tgt, slot.id, 0, s_rebuilt.data(), n_state) == n_state) {
                                size_t n_diff = 0;
                                double d_max  = 0.0;
                                const float * a = (const float *) s_verify.data();
                                const float * b = (const float *) s_rebuilt.data();
                                for (size_t i = 0; i < n_state/sizeof(float); ++i) {
                                    if (memcmp(&a[i], &b[i], sizeof(float)) != 0) {
                                        n_diff++;
                                        d_max = std::max(d_max, (double) std::fabs(a[i] - b[i]));
                                    }
                                }
                                srv_ht_add(SRV_HT_N_TAPE_CHECK, 1);
                                if (n_diff > 0) {
                                    srv_ht_add(SRV_HT_N_TAPE_CHECK_BAD, 1);
                                }
                                SLT_INF(slot, "tape-check A: rebuild over all %zu rows vs the verify graph's state: %s (%zu of %zu floats differ, max |diff| %g)\n",
                                        n_draft + 1, n_diff == 0 ? "bitwise identical" : "DIFFERENT", n_diff, n_state/sizeof(float), d_max);

                                // B: the real rebuild after row k, then the tape path's next-token logits: the correction
                                // token decoded alone on the rebuilt state and the attention cells of rows 0..k
                                GGML_ASSERT(slot.spec_ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                                rc = srv_spec_tape_rebuild(slot.ctx_tgt, slot.id, (int32_t) n_keep, false);
                                // the check decode replaces the context's logits: not while another slot of this batch
                                // still has to read its own
                                bool other_pending = false;
                                for (const auto & other : slots) {
                                    other_pending = other_pending || (other.id != slot.id && !other.spec_i_batch.empty());
                                }
                                if (rc == 0 && other_pending) {
                                    SLT_INF(slot, "%s", "tape-check B skipped: another slot of this batch has not sampled yet\n");
                                } else if (rc == 0) {
                                    auto & chk = slot.spec_tape_chk;
                                    chk.state.resize(n_state);
                                    const bool st_ok = llama_spec_tape_read_state(slot.ctx_tgt, slot.id, 0, chk.state.data(), n_state) == n_state;

                                    llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, pos_tk, -1);

                                    common_batch one(slot.ctx_tgt);
                                    one.add(accepted.back(), pos_tk, slot.id, true);
                                    const int32_t ret = llama_process(slot.ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, one.get());
                                    const float * lt = ret == 0 ? llama_get_logits_ith(slot.ctx_tgt, 0) : nullptr;

                                    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(slot.ctx_tgt)));
                                    if (st_ok && lt != nullptr) {
                                        chk.logits.assign(lt, lt + n_vocab);
                                        chk.argmax = (llama_token) (std::max_element(chk.logits.begin(), chk.logits.end()) - chk.logits.begin());
                                        chk.n_keep = n_keep;
                                        chk.active = true;
                                    } else {
                                        chk.state.clear();
                                        SLT_WRN(slot, "tape-check B not run (state read %d, decode %d)\n", (int) st_ok, (int) ret);
                                    }
                                }
                            }
                            if (rc != 0) {
                                srv_ht_tape_fallback(rc);
                            }
                            // the output follows the restore + replay path below (it loads the checkpoint again and
                            // removes every cell of the batch, the check token's included)
                        }
                    }

                    if (rolled_back) {
                        if (!tape_done) {
                            srv_ht_add(SRV_HT_N_RS_TAIL, 1);
                            if (trace > 0) {
                                SLT_INF(slot, "accepted %2zu/%2zu draft tokens (rolled back with the recurrent snapshots)\n", accepted.size() - 1, slot.spec_draft.size());
                            }
                        }
                        // the normal path below keeps the accepted tokens; its seq_rm removes the attention cells of the
                        // rejected rows (on the recurrent memory it is a no-op now: the state is already at row k)
                    } else {
                        srv_ht_scope ht_restore(SRV_HT_RESTORE);
                        srv_ht_add(SRV_HT_N_RESTORE, 1);
                        srv_ht_add(SRV_HT_RESTORE_BYTES, (int64_t) slot.spec_ckpt.data_tgt.size());
                        srv_ht_add(SRV_HT_N_REPLAY_TOK, (int64_t) accepted.size() + 1); // the sampled token + the accepted tokens
                        srv_ht_add(SRV_HT_N_ROLLBACK, (int64_t) n_rollback);
                        srv_ht_add(SRV_HT_N_RESTORE_RS, rollback_in_rs ? 1 : 0);

                        if (slot.spec_is_replay) {
                            // a replay that is rolled back again: the loop candidate, so it is always logged
                            SLT_WRN(slot, "replayed draft rejected again: accepted %zu of %zu, restoring the checkpoint once more (n_tokens = %d)\n",
                                    accepted.size() - 1, slot.spec_draft.size(), (int) slot.spec_ckpt.n_tokens);
                        }
                        if (trace > 0) {
                            SLT_INF(slot, "accepted %2zu/%2zu draft tokens (restore checkpoint)\n", accepted.size() - 1, slot.spec_draft.size());
                        }

                        // partial acceptance is not supported by the context -> truncate the draft and restore the state
                        slot.spec_is_replay = true;
                        slot.spec_draft = std::move(accepted);
                        // the replay holds k + 1 tokens and never reads q: drop q of the rejected draft here, not only when
                        // the next step may draft (n_draft_max > 0), or a replay with a draft cap of 0 (e.g.
                        // LLAMA_SPEC_BATCH_BUDGET) meets q.size() != spec_draft.size() at the verify assert
                        slot.spec_draft_q.clear();

                        const auto & ckpt = slot.spec_ckpt;

                        SLT_DBG(slot, "restoring speculative checkpoint (pos_min = %d, pos_max = %d, size = %zu)\n", ckpt.pos_min, ckpt.pos_max, ckpt.size());

                        ggml_trace("ckr0", slot.id, 0);
                        GGML_ASSERT(ckpt.load_tgt(slot.ctx_tgt, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        ggml_trace("ckr1", slot.id, 0);

                        if (slot.ctx_dft) {
                            GGML_ASSERT(ckpt.load_dft(slot.ctx_dft, slot.id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
                        }

                        slot.mem.seq_rm(slot.id, ckpt.pos_max + 1, -1);

                        slot.prompt.tokens.keep_first(ckpt.n_tokens);
                        if (use_rejection) {
                            // the replay draws no uniforms: restoring the rng would hand this step's uniforms to the next verify
                            common_sampler_copy_keep_rng(smpl_save.get(), slot.smpl.get());
                        } else {
                            common_sampler_copy(smpl_save.get(), slot.smpl.get());
                        }

                        slot.spec_copy_run = false;
                        return;
                    }
                }

                if (trace > 0) {
                    SLT_INF(slot, "accepted %2zu/%2zu draft tokens\n", accepted.size() - 1, n_draft);
                }

                // LLAMA_SPEC_COPY_ONLY: the slot copies while its n-gram drafts of at least n_rs_seq tokens are fully accepted
                slot.spec_copy_run = n_draft > 0 && accepted.size() - 1 == n_draft &&
                        n_draft >= (size_t) llama_n_rs_seq(slot.ctx_tgt) &&
                        srv_spec_type_is_ngram(common_speculative_last_type(spec.get(), slot.id));

                {
                    srv_ht_scope ht_accept(SRV_HT_SPEC_ACCEPT);
                    ggml_trace("spa0", slot.id, 0);
                    common_speculative_accept(spec.get(), slot.id, accepted.size() - 1);
                    ggml_trace("spa1", slot.id, 0);
                }
                srv_ht_add(SRV_HT_N_VERIFY, 1);

                slot.spec_draft = std::move(accepted);
            }

            const auto ids = std::move(slot.spec_draft);

            size_t n_accepted = ids.size() - 1;
            if (slot.spec_is_replay && n_accepted > 0) {
                n_accepted--;
            }
            slot.spec_is_replay = false;

            slot.stats.update_gen_last();

            // update how many tokens out of those tested were accepted
            slot.stats.n_draft_accepted += n_accepted;
            {
                static const bool  spec_adapt = [] { const char * e = getenv("LLAMA_SPEC_ADAPT"); return e && atoi(e) == 1; }();
                static const float adapt_pmin = [] { const char * e = getenv("LLAMA_SPEC_ADAPT_PMIN"); return e ? (float) atof(e) : 0.6f; }();
                static const int   adapt_pause = [] { const char * e = getenv("LLAMA_SPEC_ADAPT_PAUSE"); return e ? atoi(e) : 16; }();
                if (spec_adapt && slot.spec_last_drafted > 0) {
                    const float f = std::min(1.0f, (float) n_accepted / (float) slot.spec_last_drafted);
                    slot.spec_acc_ema = slot.spec_acc_ema < 0.0f ? f : 0.9f * slot.spec_acc_ema + 0.1f * f;
                    if (slot.spec_acc_ema < adapt_pmin) {
                        // backoff: every failed trial in a row doubles the pause (up to 8x), a good step resets it
                        slot.spec_pause   = adapt_pause << std::min(slot.spec_adapt_fails, 3);
                        slot.spec_adapt_fails++;
                        slot.spec_acc_ema = adapt_pmin; // the next trial step decides again
                    } else if (f >= adapt_pmin) {
                        slot.spec_adapt_fails = 0;
                    }
                }
                slot.spec_last_drafted = 0;
            }
            slot.stats.n_draft_verif_steps += 1;

            auto & n_accepted_per_pos = slot.n_accepted_per_pos;
            if (n_accepted_per_pos.empty()) {
                n_accepted_per_pos.resize(common_speculative_n_max(spec.get()), 0);
            }
            for (size_t i = 0; i < n_accepted && i < n_accepted_per_pos.size(); ++i) {
                n_accepted_per_pos[i]++;
            }

            // add accepted tokens to the prompt
            slot.prompt.tokens.keep_first(slot.prompt.n_tokens() - n_draft);
            slot.prompt.tokens.insert({ids.begin(), ids.end() - 1});

            slot.sampled = ids.back(); // last accepted token
            SLT_DBG(slot, "add accepted tokens: sampled=%d, ids.size=%zu, n_draft=%zu\n", slot.sampled, ids.size(), n_draft);

            {
                srv_ht_scope ht_rm(SRV_HT_SEQ_RM);
                llama_pos p_rm = slot.prompt.tokens.pos_next();
                // LLAMA_RS_STRIDE: a partly rejected long draft. The recurrent state goes back to the rollback point at or
                // before the last accepted token (a plane switch in the memory); the accepted tokens after that point stay
                // in prompt.tokens and are decoded again at the start of the slot's next batch (handle_last_sampled_token)
                if (slot.spec_rs_strided && ids.size() - 1 < n_draft) {
                    const llama_pos p_floor = llama_memory_seq_rm_floor(llama_get_memory(slot.ctx_tgt), slot.id, p_rm);
                    if (p_floor < 0 || p_floor > p_rm || p_rm - p_floor > slot.prompt.n_tokens()) {
                        GGML_ABORT("LLAMA_RS_STRIDE: no rollback point for slot %d at position %d (accepted %zu of %zu draft tokens, floor %d)\n",
                                slot.id, (int) p_rm, ids.size() - 1, n_draft, (int) p_floor);
                    }
                    slot.spec_replay_n = (int32_t) (p_rm - p_floor);
                    slot.n_rs_rollback++;
                    slot.n_rs_rollback_exact += slot.spec_replay_n == 0 ? 1 : 0;
                    slot.n_rs_replay_tok     += (uint64_t) slot.spec_replay_n;
                    if (slot.spec_replay_n > 0) {
                        common_speculative_set_replay(spec.get(), slot.id, slot.spec_replay_n, p_floor);
                    }
                    if (trace > 0) {
                        SLT_INF(slot, "rs-stride: accepted %zu/%zu draft tokens, rolled back to position %d, %d tokens decoded again\n",
                                ids.size() - 1, n_draft, (int) p_floor, (int) slot.spec_replay_n);
                    }
                    // the target goes back to the rollback point; the draft context keeps the accepted tokens (its
                    // catch-up skips the rows decoded again, see common_speculative_set_replay)
                    if (!llama_memory_seq_rm(llama_get_memory(slot.ctx_tgt), slot.id, p_floor, -1)) {
                        GGML_ABORT("LLAMA_RS_STRIDE: failed to roll slot %d back to position %d\n", slot.id, (int) p_floor);
                    }
                    if (slot.ctx_dft && !llama_memory_seq_rm(llama_get_memory(slot.ctx_dft), slot.id, p_rm, -1)) {
                        GGML_ABORT("LLAMA_RS_STRIDE: failed to remove the draft tokens of slot %d from position %d\n", slot.id, (int) p_rm);
                    }
                } else {
                    slot.mem.seq_rm(slot.id, p_rm, -1);
                }
                slot.spec_rs_strided = false;
            }

            for (size_t i = 0; i < ids.size(); ++i) {
                completion_token_output result;

                result.tok          = ids[i];
                result.text_to_send = common_token_to_piece(slot.ctx_tgt, result.tok, accept_special_token(slot, result.tok));
                result.prob         = 1.0f; // set later

                // post_sampling_probs is not supported with speculative decoding
                if (slot.task->params.sampling.n_probs > 0 && !slot.task->params.post_sampling_probs) {
                    populate_token_probs(slot, result, false, params_base.special, spec_i_batch[i]);
                }

                slot.stats.n_gen += 1;

                if (!process_token(result, slot)) {
                    slot.print_timings();
                    send_final_response(slot);
                    slot.release();

                    return;
                }
            }

            slot.print_timings_tg();

            SLT_DBG(slot, "accepted %d/%d draft tokens, new n_tokens = %d\n", (int) n_accepted, (int) n_draft, slot.prompt.n_tokens());
        });
    }

    // context size of a single slot, capped by --kv-unified-per-slot and by the training context of the model
    int n_ctx_slot() const {
        int res = llama_n_ctx_seq(ctx_tgt);

        if (params_base.kv_unified_per_slot > 0) {
            res = std::min(res, params_base.kv_unified_per_slot);
        }

        return std::min(res, llama_model_n_ctx_train(model_tgt));
    }

    server_response_reader get_response_reader() {
        return server_response_reader(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
    }

    //
    // metrics helpers
    //

    // call before submitting a decode, so that the queued prompt stats can be timed
    void metrics_pre_decode() {
        t_decode_start = ggml_time_us();
    }

    // the batch is submitted, but its compute may not be done yet
    void metrics_queue_prompt(uint64_t n_tokens) {
        if (n_tokens == 0) {
            return;
        }
        if (n_prompt_queued == 0) {
            t_prompt_start = t_decode_start;
        }
        n_prompt_queued += n_tokens;
    }

    // call only after the context is synchronized, otherwise the time is meaningless
    void metrics_flush_prompt() {
        if (n_prompt_queued == 0) {
            return;
        }
        metrics.add_prompt(n_prompt_queued, ggml_time_us() - t_prompt_start);
        n_prompt_queued = 0;
    }

    // has_output is computed by the caller, which also already synchronized the context if it is set
    void metrics_post_decode(int32_t off, int32_t n_tokens, bool has_output) {
        metrics.n_decode++;
        for (const auto & slot : slots) {
            if (slot.is_processing()) {
                metrics.n_busy_slots++;
            }
            metrics.n_tokens_max = std::max(metrics.n_tokens_max, (uint64_t) slot.prompt.n_tokens());
        }

        // apply enqueued prompt tokens stats
        // note: a slot can be released before we get here, which clears its stats
        //       the tokens were still computed, counted in the global metrics, not in slot
        uint64_t n_prompt_tokens = 0;

        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];

            if (!t.is_prompt) {
                continue; // generated tokens are handled after sampling
            }

            n_prompt_tokens++;

            auto & slot = slots[t.id_slot];
            if (slot.stats.is_set()) {
                slot.stats.n_prompt_processed++;
            }
        }

        metrics_queue_prompt(n_prompt_tokens);

        if (has_output) {
            // the context is already synchronized, so the timings are correct
            metrics_flush_prompt();
        }

        // advance the prompt timing of the slots that had tokens in this batch
        // note: a second pass, it must run after the sync to reflect the compute
        const int64_t t_now = ggml_time_us();
        for (int i = off; i < off + n_tokens; ++i) {
            const auto & t = batch.tokens[i];
            auto & slot = slots[t.id_slot];
            if (t.is_prompt && slot.stats.is_set()) {
                slot.stats.set_prompt_last(t_now);
            }
        }
    }

    // flush any queued prompt metrics if all slots are now idle
    void metrics_flush_idle() {
        if (n_prompt_queued == 0) {
            return;
        }

        llama_synchronize(ctx_tgt);
        metrics_flush_prompt();
    }

    void metrics_on_prediction(const server_slot & slot) {
        const uint64_t t_us    = slot.stats.t_gen_us();
        const uint64_t n       = slot.stats.n_gen;
        const uint64_t n_steps = slot.stats.n_gen_steps();

        metrics.predict       .add(n, n_steps, t_us);
        metrics.predict_bucket.add(n, n_steps, t_us);

        metrics.n_draft_tokens      += slot.stats.n_draft_tokens;
        metrics.n_draft_accepted    += slot.stats.n_draft_accepted;
        metrics.n_draft_verif_steps += slot.stats.n_draft_verif_steps;

        auto & dst = metrics.n_accepted_per_pos;
        const auto & src = slot.n_accepted_per_pos;

        if (dst.size() < src.size()) {
            dst.resize(src.size(), 0);
        }
        for (size_t i = 0; i < src.size(); i++) {
            dst[i] += src[i];
        }
    }
};

//
// server_context (public API)
//

server_context::server_context() : impl(new server_context_impl()) {}
server_context::~server_context() = default;

bool server_context::load_model(common_params & params) {
    return impl->load_model(params);
}

void server_context::start_loop() {
    auto & params = impl->params_base;
    impl->queue_tasks.start_loop(params.sleep_idle_seconds * 1000);
}

void server_context::terminate() {
    impl->queue_tasks.terminate();
    impl->queue_results.terminate();
}

llama_context * server_context::get_llama_context() const {
    return impl->ctx_tgt;
}

server_response_reader server_context::get_response_reader() {
    return impl->get_response_reader();
}

server_context_meta server_context::get_meta() const {
    auto bos_id = llama_vocab_bos(impl->vocab);
    auto eos_id = llama_vocab_eos(impl->vocab);
    auto bos_token_str = bos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, bos_id, true) : "";
    auto eos_token_str = eos_id != LLAMA_TOKEN_NULL ? common_token_to_piece(impl->ctx_tgt, eos_id, true) : "";

    const char * ftype_name = llama_ftype_name(llama_model_ftype(impl->model_tgt));

    std::vector<std::string> tts_voices;
    if (impl->mctx) {
        for (int32_t i = 0; i < mtmd_gen_audio_get_info(impl->mctx).n_voices; i++) {
            tts_voices.push_back(mtmd_gen_audio_voice_name(impl->mctx, i));
        }
    }

    return server_context_meta {
        /* build_info              */ std::string(llama_build_info()),
        /* model_name              */ impl->model_name,
        /* model_aliases           */ impl->model_aliases,
        /* model_tags              */ impl->model_tags,
        /* model_path              */ impl->params_base.model.path,
        /* model_output_modalities */ server_model_output_modalities(impl->model_tgt, impl->has_cap_chat(), impl->has_cap_tts()),
        /* has_mtmd                */ impl->mctx != nullptr,
        /* has_inp_image           */ impl->chat_params.allow_image,
        /* has_inp_audio           */ impl->chat_params.allow_audio,
        /* has_inp_video           */ impl->chat_params.allow_video,
        /* has_cap_chat            */ impl->has_cap_chat(),
        /* has_cap_tts             */ impl->has_cap_tts(),
        /* has_audio_stream        */ impl->mtmd_cap.audio_stream,
        /* tts_voices              */ std::move(tts_voices),
        /* json_ui_settings        */ impl->json_ui_settings,
        /* slot_n_ctx              */ impl->n_ctx_slot(),
        /* pooling_type            */ llama_pooling_type(impl->ctx_tgt),

        /* chat_params             */ impl->chat_params,
        /* chat_template_caps      */ common_chat_templates_get_caps(impl->chat_params.tmpls.get()),

        /* bos_token_str           */ bos_token_str,
        /* eos_token_str           */ eos_token_str,
        /* fim_pre_token           */ llama_vocab_fim_pre(impl->vocab),
        /* fim_sub_token           */ llama_vocab_fim_suf(impl->vocab),
        /* fim_mid_token           */ llama_vocab_fim_mid(impl->vocab),
        /* fim_pad_token           */ llama_vocab_fim_pad(impl->vocab),
        /* fim_rep_token           */ llama_vocab_fim_rep(impl->vocab),
        /* fim_sep_token           */ llama_vocab_fim_sep(impl->vocab),

        /* logit_bias_eog          */ impl->params_base.sampling.logit_bias_eog,

        /* model_vocab_type        */ llama_vocab_type(impl->vocab),
        /* model_vocab_n_tokens    */ llama_vocab_n_tokens(impl->vocab),
        /* model_n_ctx_train       */ llama_model_n_ctx_train(impl->model_tgt),
        /* model_n_embd_inp        */ llama_model_n_embd(impl->model_tgt),
        /* model_n_params          */ llama_model_n_params(impl->model_tgt),
        /* model_size              */ llama_model_size(impl->model_tgt),
        /* model_ftype             */ ftype_name,
    };
}

// generator-like API for HTTP response generation
// may have bypass_sleep = true if the task does not use ctx_server
struct server_res_generator : server_res_spipe {
    server_response_reader rd;
    server_queue * queue_awake = nullptr; // set while this response keeps the server awake
    server_res_generator(server_queue & queue_tasks, server_response & queue_results, int sleep_idle_seconds, bool bypass_sleep = false)
            : rd(queue_tasks, queue_results, HTTP_POLLING_SECONDS) {
        // fast path in case sleeping is disabled
        bypass_sleep |= sleep_idle_seconds < 0;
        if (!bypass_sleep) {
            queue_tasks.wait_until_no_sleep();
            queue_awake = &queue_tasks;
        }
    }
    ~server_res_generator() {
        if (queue_awake) {
            queue_awake->release_inflight();
        }
    }
    void ok(const json & response_data) {
        status = 200;
        data = safe_json_to_str(response_data);
    }
    void error(const json & error_data) {
        status = json_value(error_data, "code", 500);
        data = safe_json_to_str({{ "error", error_data }});
    }
};

void server_context::set_state_callback(server_state_callback_t callback) {
    impl->callback_state = std::move(callback);
}

void server_context::set_video_decoder(const mtmd_helper_video_decoder * decoder) {
    impl->init_opt.video_params.decoder = decoder;
}

//
// server_routes
//

std::unique_ptr<server_res_generator> server_routes::handle_completions_impl(
            const server_http_req & req,
            server_task_type type,
            const json & data,
            const std::vector<raw_buffer> & files,
            task_response_type res_type,
            const common_chat_session & chat_session) {
    GGML_ASSERT(type == SERVER_TASK_TYPE_COMPLETION || type == SERVER_TASK_TYPE_INFILL);

    auto res = create_response();
    auto completion_id = gen_chatcmplid();
    auto & rd = res->rd;
    auto & params = this->params;

    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_chat()) {
        res->error(format_error_response("this server does not support chat/completions", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    int32_t sse_ping_interval = params.sse_ping_interval;

    try {
        std::vector<server_task> tasks;

        const auto & prompt = data.at("prompt");
        // TODO: this log can become very long, put it behind a flag or think about a more compact format
        //SRV_DBG("Prompt: %s\n", prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());

        if (!params.path_prompts_log_dir.empty()) {
            const auto file_path = std::filesystem::path(params.path_prompts_log_dir) / string_format("%012" PRId64 ".txt", ggml_time_ms());
            std::ofstream f(file_path);
            if (f) {
                f << (prompt.is_string() ? prompt.get<std::string>().c_str() : prompt.dump(2).c_str());
            } else {
                SRV_ERR("failed to create %s\n", file_path.string().c_str());
            }
        }

        // process prompt
        std::vector<server_tokens> inputs;

        if (res_type != TASK_RESPONSE_TYPE_NONE && ctx_server.mctx != nullptr) {
            // This is the case used by OAI compatible chat path with MTMD. TODO It can be moved to the path below.
            inputs.push_back(process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt));
        } else {
            // Everything else, including multimodal completions.
            inputs = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, true, true, ctx_server.init_opt);
        }

        // tasks.reserve(inputs.size()); // TODO: this is inaccurate due to child tasks

        for (size_t i = 0; i < inputs.size(); i++) {
            server_task task = server_task(type);

            task.id = rd.get_new_id();

            task.tokens = std::move(inputs[i]);
            task.params = server_schema::eval_llama_cmpl_schema(
                    ctx_server.vocab,
                    params,
                    meta->logit_bias_eog,
                    data);

            task.apply_chat_session(chat_session);

            task.id_slot = json_value(data, "id_slot", -1);
            sse_ping_interval = task.params.sse_ping_interval;

            // OAI-compat
            task.params.res_type          = res_type;
            task.params.oaicompat_cmpl_id = completion_id;
            task.params.oaicompat_model   = meta->model_name;

            // prepare child tasks
            if (task.params.n_cmpl > 1) {
                int n_children = task.params.n_cmpl - 1;
                for (int j = 0; j < n_children; j++) {
                    task.add_child(task.id, rd.get_new_id());
                }
            }

            tasks.push_back(std::move(task));
        }

        rd.post_tasks(std::move(tasks), chat_session);
    } catch (const std::exception & e) {
        res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool stream = json_value(data, "stream", false);

    if (!stream) {
        // non-stream, wait for the results
        auto all_results = rd.wait_for_all(req.should_stop);
        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        } else {
            json arr = json::array();
            for (auto & res : all_results.results) {
                GGML_ASSERT(dynamic_cast<server_task_result_cmpl_final*>(res.get()) != nullptr);
                arr.push_back(res->to_json());
            }
            GGML_ASSERT(!arr.empty() && "empty results");
            if (arr.size() == 1) {
                // if single request, return single object instead of array
                res->ok(arr[0]);
            } else if (res_type == TASK_RESPONSE_TYPE_OAI_CHAT || res_type == TASK_RESPONSE_TYPE_OAI_CMPL) {
                // if multiple results in OAI format, we need to re-format them
                json & usage   = arr[0]["usage"];
                json & choices = arr[0]["choices"];
                for (size_t i = 1; i < arr.size(); i++) {
                    choices.push_back(std::move(arr[i]["choices"][0]));
                }

                // OAI counts generated tokens across all choices
                int64_t n_completion_tokens = 0;
                for (auto & item : arr) {
                    n_completion_tokens += item["usage"]["completion_tokens"].get<int64_t>();
                }
                usage["completion_tokens"] = n_completion_tokens;
                usage["total_tokens"]      = usage["prompt_tokens"].get<int64_t>() + n_completion_tokens;

                res->ok(arr[0]);
            } else {
                // multi-results, non-OAI compat
                res->ok(arr);
            }
        }
    } else {
        // in streaming mode, the first error must be treated as non-stream response
        // this is to match the OAI API behavior
        // ref: https://github.com/ggml-org/llama.cpp/pull/16486#discussion_r2419657309
        auto first_result = rd.next(req.should_stop);
        if (first_result == nullptr) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }

        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }

        GGML_ASSERT(
            dynamic_cast<server_task_result_cmpl_partial*>(first_result.get()) != nullptr ||
            dynamic_cast<server_task_result_cmpl_final*>  (first_result.get()) != nullptr
        );

        // next responses are streamed
        // to be sent immediately
        json first_result_json = first_result->to_json();
        if (first_result_json == nullptr) {
            res->data = ""; // simply send HTTP headers and status code
        } else if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
            res->data = format_anthropic_sse(first_result_json);
        } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
            res->data = format_oai_resp_sse(first_result_json);
        } else {
            res->data = format_oai_sse(first_result_json);
        }
        res->status = 200;
        res->content_type = "text/event-stream";
        res->set_next([res_this = res.get(), res_type, sse_ping_interval](std::string & output) -> bool {
            static auto format_error = [](task_response_type res_type, const json & res_json) {
                if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                    return format_anthropic_sse({
                        {"event", "error"},
                        {"data", res_json},
                    });
                } else {
                    return format_oai_sse(json {{ "error", res_json }});
                }
            };

            auto effective_should_stop = [&res_this]() {
                return res_this->should_stop();
            };

            try {
                if (effective_should_stop()) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    return false; // should_stop condition met
                }

                if (!res_this->data.empty()) {
                    // flush the first chunk
                    output = std::move(res_this->data);
                    res_this->data.clear();
                    return true;
                }

                server_response_reader & rd = res_this->rd;

                // check if there is more data
                if (!rd.has_next()) {
                    switch (res_type) {
                        case TASK_RESPONSE_TYPE_NONE:
                        case TASK_RESPONSE_TYPE_OAI_RESP:
                        case TASK_RESPONSE_TYPE_ANTHROPIC:
                            output = "";
                            break;

                        default:
                            output = "data: [DONE]\n\n";
                            break;
                    }
                    SRV_DBG("%s", "all results received, terminating stream\n");
                    return false; // no more data, terminate
                }

                // receive subsequent results
                bool timeout = false;
                int64_t start_time = ggml_time_ms();
                auto result = rd.next([&timeout, &start_time, sse_ping_interval, &effective_should_stop]() {
                    if (effective_should_stop()) {
                        return true; // should_stop condition met
                    } else if (sse_ping_interval > 0 && ggml_time_ms() - start_time > (int64_t)sse_ping_interval * 1000) {
                        timeout = true;
                        return true; // timeout
                    }
                    return false;
                });

                if (timeout) {
                    // some clients may time out (e.g. undici) will time out if no data is received for a while, so we need to send a ping to keep the connection alive
                    SRV_DBG("%s", "sending SSE ping\n");
                    output = ":\n\n";
                    return true;
                }

                if (result == nullptr) {
                    SRV_DBG("%s", "stopping streaming due to should_stop condition\n");
                    GGML_ASSERT(effective_should_stop());
                    return false; // should_stop condition met
                }

                // send the results
                if (result->is_error()) {
                    json res_json = result->to_json();
                    output = format_error(res_type, res_json);
                    SRV_DBG("%s", "error received during streaming, terminating stream\n");
                    return false; // terminate on error
                } else {
                    GGML_ASSERT(
                        dynamic_cast<server_task_result_cmpl_partial*>(result.get()) != nullptr
                        || dynamic_cast<server_task_result_cmpl_final*>(result.get()) != nullptr
                    );
                    json res_json = result->to_json();
                    if (res_type == TASK_RESPONSE_TYPE_ANTHROPIC) {
                        output = format_anthropic_sse(res_json);
                    } else if (res_type == TASK_RESPONSE_TYPE_OAI_RESP) {
                        output = format_oai_resp_sse(res_json);
                    } else {
                        output = format_oai_sse(res_json);
                    }
                }

                // has next data, continue
                return true;

            } catch (const std::exception & e) {
                json error_json = format_error_response(e.what(), ERROR_TYPE_SERVER);
                output = format_error(res_type, error_json);

                // terminate on exception
                return false;
            }
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::create_response(bool bypass_sleep) {
    return std::make_unique<server_res_generator>(queue_tasks, queue_results, params.sleep_idle_seconds, bypass_sleep);
}

server_routes::server_routes(const common_params & params, server_context & ctx_server)
        : params(params),
          ctx_server(*ctx_server.impl),
          queue_tasks(ctx_server.impl->queue_tasks),
          queue_results(ctx_server.impl->queue_results) {
    init_routes();

    // note: this must be registered before load_model()
    //       so that on sleep phase, the callback is called before ctx is destroyed
    queue_tasks.on_sleeping_state([this](bool is_sleeping) {
        update_cached_responses(is_sleeping);
    });
}

static json get_res_model_info(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return {
        {"id",       meta.model_name},
        {"aliases",  meta.model_aliases},
        {"tags",     meta.model_tags},
        {"object",   "model"},
        {"architecture", server_model_architecture_json(
            meta.has_inp_image,
            meta.has_inp_audio,
            meta.has_inp_video,
            meta.model_output_modalities)},
        {"created",  std::time(0)},
        {"owned_by", "llamacpp"},
        {"meta",     {
            {"vocab_type",  meta.model_vocab_type},
            {"n_vocab",     meta.model_vocab_n_tokens},
            {"n_ctx",       meta.slot_n_ctx},
            {"n_ctx_train", meta.model_n_ctx_train},
            {"n_embd",      meta.model_n_embd_inp},
            {"n_params",    meta.model_n_params},
            {"size",        meta.model_size},
            {"ftype",       meta.model_ftype},
        }},
    };
}

static json get_res_models(const server_context_meta & meta) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    return json{
        {"models", json::array({
            {
                {"name",  meta.model_name},
                {"model", meta.model_name},
                {"modified_at", ""},
                {"size", ""},
                {"digest", ""}, // dummy value, llama.cpp does not support managing model file's hash
                {"type", "model"},
                {"description", ""},
                {"tags", json::array({""})},
                {"capabilities", meta.has_mtmd ? json::array({"completion","multimodal"}) : json::array({"completion"})},
                {"parameters", ""},
                {"details", {
                    {"parent_model", ""},
                    {"format", "gguf"},
                    {"family", ""},
                    {"families", json::array({""})},
                    {"parameter_size", ""},
                    {"quantization_level", ""}
                }}
            }
        })},
        {"object", "list"},
        {"data", json::array({
            get_res_model_info(meta),
        })}
    };
}

static json get_res_props(const server_context_meta & meta, const common_params & params, bool is_sleeping) {
    // note: do NOT use ctx_server here, otherwise it's not possible to use this during sleep

    task_params tparams;
    tparams.sampling = params.sampling;
    json default_generation_settings_for_props = json {
        { "params", tparams.to_json(true) },
        { "n_ctx",  meta.slot_n_ctx },
    };

    std::string tmpl_default = common_chat_templates_source(meta.chat_params.tmpls.get(), "");
    std::string tmpl_tools   = common_chat_templates_source(meta.chat_params.tmpls.get(), "tool_use");

    json props = {
        { "default_generation_settings", default_generation_settings_for_props },
        { "total_slots",                 params.n_parallel },
        { "model_alias",                 meta.model_name },
        { "model_ftype",                 meta.model_ftype },
        { "model_path",                  meta.model_path },
        { "modalities",                  json {
            {"vision", meta.has_inp_image},
            {"video",  meta.has_inp_video},
            {"audio",  meta.has_inp_audio},
        } },
        { "media_marker",                get_media_marker() },
        { "endpoint_slots",              params.endpoint_slots },
        { "endpoint_props",              params.endpoint_props },
        { "endpoint_metrics",            params.endpoint_metrics },
        { "ui",                          params.ui },
        { "ui_settings",                 meta.json_ui_settings },
        { "chat_template",               tmpl_default },
        { "chat_template_caps",          meta.chat_template_caps },
        { "bos_token",                   meta.bos_token_str },
        { "eos_token",                   meta.eos_token_str },
        { "build_info",                  meta.build_info },
        { "is_sleeping",                 is_sleeping },
        { "cors_proxy_enabled",          params.ui_mcp_proxy },
        { "ui_agent",                    params.ui_agent },
    };

    if (!params.server_connect_code.empty()) {
        props["connect_code"] = params.server_connect_code;
    }
    if (!meta.tts_voices.empty()) {
        props["voices"] = meta.tts_voices;
    }
    if (params.use_jinja) {
        if (!tmpl_tools.empty()) {
            props["chat_template_tool_use"] = tmpl_tools;
        }
    }

    return props;
}

json server_routes::get_model_info() const {
    return get_res_model_info(*meta);
}

// body of /tts and /v1/audio/speech; multipart form fields arrive as strings, the numeric and boolean params get their types back
static json parse_tts_body(const server_http_req & req) {
    json body = json::parse(req.body);
    for (const char * k : { "top_k", "n_predict", "max_tokens", "seed", "flow_steps" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stoll(body[k].get<std::string>());
        }
    }
    for (const char * k : { "top_p", "temperature", "repeat_penalty", "repetition_penalty", "speed", "loudness", "cfg_scale" }) {
        if (body.contains(k) && body[k].is_string()) {
            body[k] = std::stof(body[k].get<std::string>());
        }
    }
    if (body.contains("stream") && body["stream"].is_string()) {
        body["stream"] = body["stream"] == "true";
    }
    return body;
}

void server_routes::init_routes() {
    // IMPORTANT: all lambda functions must start with create_response()
    // this is to ensure that the server_res_generator can handle sleeping case correctly

    this->get_health = [this](const server_http_req &) {
        // error and loading states are handled by middleware
        auto res = create_response(true);

        // this endpoint can be accessed during sleeping
        // the next LOC is to avoid someone accidentally use ctx_server
        bool ctx_server; // do NOT delete this line
        GGML_UNUSED(ctx_server);

        res->ok({{"status", "ok"}});
        return res;
    };

    this->get_metrics = [this](const server_http_req & req) {
        auto res = create_response(true);
        if (!params.endpoint_metrics) {
            res->error(format_error_response("This server does not support metrics endpoint. Start it with `--metrics`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // render response using cached_metrics
        auto use_cached_metrics = [&]() {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->headers["Process-Start-Time-Unix"] = std::to_string(cached_metrics.t_start);
            server_task_result_metrics tmp;
            tmp.metrics = cached_metrics;
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = tmp.to_metrics();
            // the gauges are averaged over the window between two scrapes
            cached_metrics.reset_bucket();
            should_reset_buckets = true;
        };

        if (queue_tasks.is_sleeping()) {
            use_cached_metrics();

        } else {
            // request slots data using task queue
            {
                server_task task(SERVER_TASK_TYPE_METRICS);
                task.id = res->rd.get_new_id();
                // the gauges are averaged over the window between two scrapes
                task.metrics_reset_bucket = true;
                res->rd.post_task(std::move(task), true); // high-priority task
            }

            // a task posted right before sleeping is never processed, do not wait for it
            auto result = res->rd.next([&]{
                return req.should_stop() || queue_tasks.is_sleeping();
            });
            if (!result) {
                if (!req.should_stop()) {
                    use_cached_metrics();
                }
                return res;
            }

            if (result->is_error()) {
                res->error(result->to_json());
                return res;
            }

            auto res_task = dynamic_cast<server_task_result_metrics*>(result.get());
            GGML_ASSERT(res_task != nullptr);

            res->headers["Process-Start-Time-Unix"] = std::to_string(res_task->metrics.t_start);
            res->content_type = "text/plain; version=0.0.4";
            res->status = 200;
            res->data = res_task->to_metrics();
        }

        return res;
    };

    this->get_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (!params.endpoint_slots) {
            res->error(format_error_response("This server does not support slots endpoint. Start it with `--slots`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // request slots data using task queue
        {
            server_task task(SERVER_TASK_TYPE_SLOT_GET);
            task.id = res->rd.get_new_id();
            res->rd.post_task(std::move(task), true); // high-priority task
        }

        // get the result
        auto result = res->rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        auto * res_task = dynamic_cast<server_task_result_slots*>(result.get());
        GGML_ASSERT(res_task != nullptr);

        // optionally return "fail_on_no_slot" error
        if (!req.get_param("fail_on_no_slot").empty()) {
            if (res_task->n_idle_slots == 0) {
                res->error(format_error_response("no slot available", ERROR_TYPE_UNAVAILABLE));
                return res;
            }
        }

        res->ok(res_task->to_json());
        return res;
    };

    this->post_slots = [this](const server_http_req & req) {
        auto res = create_response();
        if (params.slot_save_path.empty()) {
            res->error(format_error_response("This server does not support slots action. Start it with `--slot-save-path`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::string id_slot_str = req.get_param("id_slot");

        int id_slot;
        try {
            id_slot = std::stoi(id_slot_str);
        } catch (const std::exception &) {
            res->error(format_error_response("Invalid slot ID", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        std::string action = req.get_param("action");

        if (action == "save") {
            return handle_slots_save(req, id_slot);
        }
        if (action == "restore") {
            return handle_slots_restore(req, id_slot);
        }
        if (action == "erase") {
            return handle_slots_erase(req, id_slot);
        }

        res->error(format_error_response("Invalid action", ERROR_TYPE_INVALID_REQUEST));
        return res;
    };

    this->get_props = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_props);
        } else {
            res->ok(get_res_props(*meta, params, false));
        }
        return res;
    };

    this->post_props = [this](const server_http_req &) {
        auto res = create_response();
        if (!params.endpoint_props) {
            res->error(format_error_response("This server does not support changing global properties. Start it with `--props`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }
        // update any props here

        res->ok({{ "success", true }});
        return res;
    };

    this->post_infill = [this](const server_http_req & req) {
        auto res = create_response();
        // check model compatibility
        std::string err;
        if (llama_vocab_fim_pre(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "prefix token is missing. ";
        }
        if (llama_vocab_fim_suf(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "suffix token is missing. ";
        }
        if (llama_vocab_fim_mid(ctx_server.vocab) == LLAMA_TOKEN_NULL) {
            err += "middle token is missing. ";
        }
        if (!err.empty()) {
            res->error(format_error_response(string_format("Infill is not supported by this model: %s", err.c_str()), ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // validate input
        json data = json::parse(req.body);
        if (data.contains("prompt") && !data.at("prompt").is_string()) {
            // prompt is optional
            res->error(format_error_response("\"prompt\" must be a string", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_prefix")) {
            res->error(format_error_response("\"input_prefix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (!data.contains("input_suffix")) {
            res->error(format_error_response("\"input_suffix\" is required", ERROR_TYPE_INVALID_REQUEST));
        }

        if (data.contains("input_extra") && !data.at("input_extra").is_array()) {
            // input_extra is optional
            res->error(format_error_response("\"input_extra\" must be an array of {\"filename\": string, \"text\": string}", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        json input_extra = json_value(data, "input_extra", json::array());
        for (const auto & chunk : input_extra) {
            // { "text": string, "filename": string }
            if (!chunk.contains("text") || !chunk.at("text").is_string()) {
                res->error(format_error_response("extra_context chunk must contain a \"text\" field with a string value", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            // filename is optional
            if (chunk.contains("filename") && !chunk.at("filename").is_string()) {
                res->error(format_error_response("extra_context chunk's \"filename\" field must be a string", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
        }
        data["input_extra"] = input_extra; // default to empty array if it's not exist

        std::string prompt = json_value(data, "prompt", std::string());
        std::vector<server_tokens> tokenized_prompts = tokenize_input_prompts(ctx_server.vocab, ctx_server.mctx, prompt, false, true, ctx_server.init_opt);
        SRV_DBG("creating infill tasks, n_prompts = %d\n", (int) tokenized_prompts.size());
        data["prompt"] = format_prompt_infill(
            ctx_server.vocab,
            data.at("input_prefix"),
            data.at("input_suffix"),
            data.at("input_extra"),
            params.n_batch,
            params.n_predict,
            meta->slot_n_ctx,
            params.spm_infill,
            tokenized_prompts[0].get_tokens() // TODO: this could maybe be multimodal.
        );

        std::vector<raw_buffer> files; // dummy
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_INFILL,
            data,
            files,
            TASK_RESPONSE_TYPE_NONE); // infill is not OAI compatible
    };

    this->post_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_NONE);
    };

    this->post_completions_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy
        const json body = json::parse(req.body);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body,
            files,
            TASK_RESPONSE_TYPE_OAI_CMPL);
    };

    this->post_chat_completions = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = json::parse(req.body);
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_CHAT,
            session);
    };

    this->post_chat_completions_tok = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_CHAT);
    };

    this->post_control = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        const std::string cmpl_id = json_value(body, "id", std::string());
        const std::string action  = json_value(body, "action", std::string());
        if (cmpl_id.empty()) {
            res->error(format_error_response("missing completion id", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (action != "reasoning_end") {
            res->error(format_error_response("unknown control action", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id              = rd.get_new_id();
            task.params.control_cmpl_id = cmpl_id;
            task.params.control_action  = SERVER_CONTROL_ACTION_REASONING_END;
            rd.post_task(std::move(task));
        }

        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res;
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        res->ok(result->to_json());
        return res;
    };

    this->post_responses_oai = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_responses_to_chatcmpl(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: OpenAI Responses -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_RESP,
            session);
    };

    this->post_responses_tok_oai = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_OAI_RESP);
    };

    this->post_transcriptions_oai = [this](const server_http_req & req) {
        auto res = create_response();

        if (!meta->has_mtmd || !meta->chat_params.allow_audio) {
            res->error(format_error_response("The current model does not support audio input.", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        std::vector<raw_buffer> files;
        json body = convert_transcriptions_to_chatcmpl(
            json::parse(req.body),
            meta->chat_params.tmpls.get(),
            req.files,
            files);
        SRV_DBG("%s\n", "Request converted: OpenAI Transcriptions -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_OAI_ASR,
            session);
    };

    // realtime transcription over websocket, modeled after the OpenAI realtime API
    // audio is PCM16 mono at the model sample rate, sent as base64 in input_audio_buffer.append events
    // input_audio_buffer.commit with "final": true ends the input, closing the socket also ends it
    this->ws_realtime = [this](const server_http_req & req, server_http_context::ws_conn & conn) {
        // make sure sleep state is handled by create_response()
        auto res = create_response();

        auto send_event = [&conn](json ev) {
            ev["event_id"] = "event_" + random_string();
            conn.send(safe_json_to_str(ev));
        };
        auto send_error_event = [&send_event](const std::string & message, const std::string & type) {
            send_event(json {
                {"type", "error"},
                {"error", {
                    {"type",    type},
                    {"code",    nullptr},
                    {"message", message},
                    {"param",   nullptr},
                }},
            });
        };

        // models that answer after the audio hold a conversation, see server-realtime.h
        // live transcription: Voxtral Realtime (no chat), or an "asr" model in a session opened with ?intent=transcription
        const bool live_asr = !ctx_server.asr_prompt.empty() && req.get_param("intent") == "transcription";
        if (ctx_server.mtmd_cap.audio_duplex || (ctx_server.mtmd_cap.audio_stream && ctx_server.mtmd_cap.chat && !live_asr)) {
            server_realtime_conversation({queue_tasks, queue_results, *meta, params, ctx_server.mctx, ctx_server.mtmd_cap, ctx_server.vocab}, conn);
            return;
        }

        if (!meta->has_audio_stream) {
            send_error_event("The current model does not support realtime transcription.", "invalid_request_error");
            conn.close();
            return;
        }

        const std::string session_id = "sess_" + random_string();
        const int model_rate = mtmd_get_audio_sample_rate(ctx_server.mctx);
        json session_config = json {
            {"id",     session_id},
            {"object", "realtime.transcription_session"},
            {"type",   "transcription"},
            {"audio",  {{"input", {
                {"format",          {{"type", "audio/pcm"}, {"rate", model_rate}}},
                {"transcription",   {{"model", meta->model_name}}},
                {"turn_detection",  nullptr},
                {"noise_reduction", nullptr},
            }}}},
        };

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_TRANSCRIBE_RT);
            task.id = rd.get_new_id();
            task.params.sampling          = params.sampling;
            task.params.stream            = true;
            task.params.oaicompat_cmpl_id = session_id;
            task.params.oaicompat_model   = meta->model_name;
            rd.post_task(std::move(task));
        }

        // the slot answers once its audio stream is live, the session starts there
        {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result || result->is_error()) {
                if (result) {
                    send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                }
                conn.close();
                return;
            }
        }
        send_event(json {{"type", "session.created"}, {"session", session_config}});

        // one item per committed audio buffer, deltas are attributed to the current item
        std::mutex  mutex_item;
        std::string item_id = "item_" + random_string();
        std::string item_prev; // the committed item before item_id, empty for the first one
        std::string item_text;

        // called with mutex_item held
        auto send_completed = [&]() {
            send_event(json {
                {"type",          "conversation.item.input_audio_transcription.completed"},
                {"item_id",       item_id},
                {"content_index", 0},
                {"transcript",    item_text},
            });
            item_text.clear();
        };

        auto post_control = [&](server_control_action action, std::vector<float> && audio) {
            server_response_reader ctl(queue_tasks, queue_results, HTTP_POLLING_SECONDS);
            server_task task(SERVER_TASK_TYPE_CONTROL);
            task.id                     = ctl.get_new_id();
            task.params.control_action  = action;
            task.params.control_cmpl_id = session_id;
            task.params.control_audio   = std::move(audio);
            ctl.post_task(std::move(task));
            auto result = ctl.next([&conn]() { return !conn.is_open(); });
            auto * control = result ? dynamic_cast<server_task_result_control *>(result.get()) : nullptr;
            return control && control->success;
        };

        // client events are read on this thread, the transcript is sent from the thread below
        std::atomic<bool> input_ended{false};
        std::thread reader([&]() {
            int                        input_rate = model_rate;
            mtmd_helper::resampler_ptr resampler; // input_rate -> model_rate
            std::string msg;
            while (conn.read(msg) != 0) {
                json ev;
                try {
                    ev = json::parse(msg);
                } catch (const std::exception &) {
                    send_error_event("invalid JSON", "invalid_request_error");
                    continue;
                }
                const std::string type = json_value(ev, "type", std::string());
                if (type == "session.update" || type == "transcription_session.update") {
                    const json session = json_value(ev, "session", json::object());
                    const json audio   = session.is_object() ? session.value("audio", json::object()) : json::object();
                    const json in      = audio.is_object() ? audio.value("input", json::object()) : json::object();
                    if (in.is_object() && in.contains("format") && in["format"].is_object()) {
                        const int rate = json_value(in["format"], "rate", input_rate);
                        if (rate < 8000 || rate > 192000) {
                            send_error_event("session.update: the input audio rate must be between 8000 and 192000 Hz", "invalid_request_error");
                            continue;
                        }
                        if (rate != input_rate) {
                            input_rate = rate;
                            resampler.reset();
                            session_config["audio"]["input"]["format"]["rate"] = rate;
                        }
                    }
                    send_event(json {{"type", "session.updated"}, {"session", session_config}});
                } else if (type == "input_audio_buffer.append") {
                    std::string pcm;
                    try {
                        pcm = base64::decode(json_value(ev, "audio", std::string()));
                    } catch (const std::exception &) {
                        send_error_event("invalid base64 audio", "invalid_request_error");
                        continue;
                    }
                    std::vector<float> samples(pcm.size() / 2);
                    for (size_t i = 0; i < samples.size(); i++) {
                        int16_t v;
                        memcpy(&v, pcm.data() + 2 * i, sizeof(v));
                        samples[i] = v / 32768.0f;
                    }
                    if (!resampler) {
                        resampler.reset(mtmd_helper_resampler_init(input_rate, model_rate));
                        if (!resampler) {
                            send_error_event("failed to initialize the audio resampler", "server_error");
                            break;
                        }
                    }
                    const float * out = nullptr;
                    const int64_t n   = mtmd_helper_resampler_process(resampler.get(), samples.data(), samples.size(), &out);
                    if (n < 0) {
                        send_error_event("failed to resample the audio", "server_error");
                        break;
                    }
                    if (n == 0) {
                        continue;
                    }
                    if (out != samples.data()) {
                        samples.assign(out, out + n);
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_APPEND, std::move(samples))) {
                        break;
                    }
                } else if (type == "input_audio_buffer.commit") {
                    // "final": true ends the input, the last item is completed when the stream drains
                    if (json_value(ev, "final", false)) {
                        input_ended = true;
                        post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
                        continue;
                    }
                    if (!post_control(SERVER_CONTROL_ACTION_AUDIO_COMMIT, {})) {
                        break;
                    }
                    // completed is sent once the rows of the committed audio are decoded (audio_commit_drained below)
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_event(json {
                        {"type",             "input_audio_buffer.committed"},
                        {"previous_item_id", item_prev.empty() ? json(nullptr) : json(item_prev)},
                        {"item_id",          item_id},
                    });
                } else if (type == "input_audio_buffer.clear") {
                    send_event(json {{"type", "input_audio_buffer.cleared"}});
                } else {
                    send_error_event("unknown event type: " + type, "invalid_request_error");
                }
            }
            if (!input_ended.exchange(true)) {
                post_control(SERVER_CONTROL_ACTION_AUDIO_END, {});
            }
            // the result loop waits on the socket, nobody reads it from here on
            conn.close();
        });

        while (true) {
            auto result = rd.next([&conn]() { return !conn.is_open(); });
            if (!result) {
                break; // connection closed
            }
            if (result->is_error()) {
                send_error_event(json_value(result->to_json(), "message", std::string("server error")), "server_error");
                break;
            }
            if (auto * partial = dynamic_cast<server_task_result_cmpl_partial *>(result.get())) {
                if (partial->audio_commit_drained) {
                    // complete the committed item and open the next one
                    std::lock_guard<std::mutex> lock(mutex_item);
                    send_completed();
                    item_prev = item_id;
                    item_id   = "item_" + random_string();
                } else if (!partial->content.text.empty()) {
                    std::lock_guard<std::mutex> lock(mutex_item);
                    item_text += partial->content.text;
                    send_event(json {
                        {"type",          "conversation.item.input_audio_transcription.delta"},
                        {"item_id",       item_id},
                        {"content_index", 0},
                        {"delta",         partial->content.text},
                    });
                }
            } else if (result->is_stop()) {
                std::lock_guard<std::mutex> lock(mutex_item);
                send_completed();
                break;
            }
        }

        input_ended = true;
        conn.close();
        reader.join();
    };

    this->post_anthropic_messages = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files;
        json body = server_chat_convert_anthropic_to_oai(json::parse(req.body));
        SRV_DBG("%s\n", "Request converted: Anthropic -> OpenAI Chat Completions");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        common_chat_session session;
        json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        return handle_completions_impl(
            req,
            SERVER_TASK_TYPE_COMPLETION,
            body_parsed,
            files,
            TASK_RESPONSE_TYPE_ANTHROPIC,
            session);
    };

    this->post_anthropic_count_tokens = [this](const server_http_req & req) {
        return handle_count_tokens(req, TASK_RESPONSE_TYPE_ANTHROPIC);
    };

    // same with handle_chat_completions, but without inference part
    this->post_apply_template = [this](const server_http_req & req) {
        auto res = create_response();
        std::vector<raw_buffer> files; // dummy, unused
        common_chat_session session;   // dummy, unused
        json body = json::parse(req.body);
        json data = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
        res->ok({{ "prompt", std::move(data.at("prompt")) }});
        return res;
    };

    this->get_models = [this](const server_http_req &) {
        auto res = create_response(true);
        // note: do NOT use ctx_server here, this endpoint must be accessible during sleep
        if (queue_tasks.is_sleeping()) {
            std::unique_lock<std::mutex> lock(mutex_cache);
            res->ok(cached_models);
        } else {
            res->ok(get_res_models(*meta));
        }
        return res;
    };

    this->post_tokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        json tokens_response = json::array();
        if (body.count("content") != 0) {
            const bool add_special = json_value(body, "add_special", false);
            const bool parse_special = json_value(body, "parse_special", true);
            const bool with_pieces = json_value(body, "with_pieces", false);

            llama_tokens tokens = tokenize_mixed(ctx_server.vocab, body.at("content"), add_special, parse_special);

            if (with_pieces) {
                for (const auto& token : tokens) {
                    std::string piece = common_token_to_piece(ctx_server.vocab, token);
                    json piece_json;

                    // Check if the piece is valid UTF-8
                    if (is_valid_utf8(piece)) {
                        piece_json = piece;
                    } else {
                        // If not valid UTF-8, store as array of byte values
                        piece_json = json::array();
                        for (unsigned char c : piece) {
                            piece_json.push_back(static_cast<int>(c));
                        }
                    }

                    tokens_response.push_back({
                        {"id", token},
                        {"piece", piece_json}
                    });
                }
            } else {
                tokens_response = tokens;
            }
        }

        res->ok(json{{"tokens", std::move(tokens_response)}});
        return res;
    };

    this->post_detokenize = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);

        std::string content;
        if (body.count("tokens") != 0) {
            const llama_tokens tokens = body.at("tokens").get<llama_tokens>();
            content = tokens_to_str(ctx_server.vocab, tokens);
        }

        res->ok(json{{"content", std::move(content)}});
        return res;
    };

    this->post_embeddings = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_NONE);
    };

    this->post_embeddings_oai = [this](const server_http_req & req) {
        return handle_embeddings_impl(req, TASK_RESPONSE_TYPE_OAI_EMBD);
    };

    this->post_rerank = [this](const server_http_req & req) {
        return handle_rerank_impl(req);
    };

    this->post_tts = [this](const server_http_req & req) {
        return handle_tts_impl(req, parse_tts_body(req));
    };

    this->post_speech_oai = [this](const server_http_req & req) {
        json body = convert_speech_to_tts(parse_tts_body(req));
        SRV_DBG("%s\n", "Request converted: OpenAI Speech -> TTS");
        SRV_DBG("converted request: %s\n", body.dump().c_str());
        return handle_tts_impl(req, std::move(body));
    };

    this->post_systemone = [this](const server_http_req & req) {
        auto res = create_response();
        const auto & decision = ctx_server.decision;
        if (decision.type == COMMON_DECISION_TYPE_NONE) {
            res->error(format_error_response("This model is not a decision model", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        const json body = json::parse(req.body);
        const auto questions = decision.parse_questions(body, meta->has_inp_audio);
        const size_t set_size = decision.set_size(questions);

        std::vector<raw_buffer> files;
        const json state = decision.prepare_state(decision.parse_state(body, files));
        if (!files.empty() && (!decision.can_use_images() || !meta->has_inp_image)) {
            res->error(format_error_response("This server does not support image input for decisions. For a model that supports it, start it with `--mmproj`", ERROR_TYPE_NOT_SUPPORTED));
            return res;
        }

        // one task per variant of each question, or one task for all the questions, or per packed set
        const bool is_packed = decision.is_joint() || set_size > 0;
        auto & rd = res->rd;
        {
            std::vector<server_task> tasks;
            if (decision.is_joint()) {
                server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                task.id = rd.get_new_id();
                decision.fill_task_joint(state, questions, files, ctx_server.mctx, ctx_server.init_opt, task);
                tasks.push_back(std::move(task));
            } else if (set_size > 0) {
                for (size_t i = 0; i < questions.size(); i += set_size) {
                    const std::vector<server_decision_question> set(questions.begin() + i, questions.begin() + std::min(questions.size(), i + set_size));
                    server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                    task.id = rd.get_new_id();
                    decision.fill_task_set(state, set, files, ctx_server.mctx, ctx_server.init_opt, task);
                    tasks.push_back(std::move(task));
                }
            } else {
                for (const auto & question : questions) {
                    for (size_t variant = 0; variant < decision.n_variants(question); variant++) {
                        server_task task = server_task(SERVER_TASK_TYPE_DECISION);
                        task.id = rd.get_new_id();
                        decision.fill_task(state, questions, question, variant, files, ctx_server.mctx, ctx_server.init_opt, task);
                        tasks.push_back(std::move(task));
                    }
                }
            }
            if (decision.can_share_prompt()) {
                tasks = server_decision_group_tasks(std::move(tasks), params.n_parallel);
            }
            rd.post_tasks(std::move(tasks));
        }

        auto all_results = rd.wait_for_all(req.should_stop);

        if (all_results.is_terminated) {
            return res; // connection is closed
        } else if (all_results.error) {
            res->error(all_results.error->to_json());
            return res;
        }

        json answers = json::object();
        int32_t n_tokens = 0;
        size_t i_result = 0;
        size_t i_score  = 0;
        for (const auto & question : questions) {
            std::vector<std::vector<float>> scores;
            if (is_packed) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result].get());
                GGML_ASSERT(result != nullptr && i_score + question.options.size() <= result->scores.size());
                scores.emplace_back(result->scores.begin() + i_score, result->scores.begin() + i_score + question.options.size());
                if (i_score == 0) {
                    n_tokens += result->n_tokens;
                }
                i_score += question.options.size();
                if (i_score == result->scores.size()) {
                    i_result++;
                    i_score = 0;
                }
            }
            for (size_t variant = 0; !is_packed && variant < decision.n_variants(question); variant++) {
                auto * result = dynamic_cast<server_task_result_decision *>(all_results.results[i_result++].get());
                GGML_ASSERT(result != nullptr);
                scores.push_back(result->scores);
                n_tokens += result->n_tokens;
            }
            answers[question.id] = decision.format_answer(question, scores, !files.empty());
        }

        res->ok(json{
            {"model",   meta->model_name},
            {"answers", answers},
            {"usage",   {
                {"input_tokens",  n_tokens},
                {"output_tokens", 0},
            }},
        });
        return res;
    };

    this->get_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_GET_LORA);
            task.id = rd.get_new_id();
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_get_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };

    this->post_lora_adapters = [this](const server_http_req & req) {
        auto res = create_response();
        const json body = json::parse(req.body);
        if (!body.is_array()) {
            res->error(format_error_response("Request body must be an array", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }

        auto & rd = res->rd;
        {
            server_task task(SERVER_TASK_TYPE_SET_LORA);
            task.id = rd.get_new_id();
            task.set_lora = parse_lora_request(body);
            rd.post_task(std::move(task));
        }

        // get the result
        auto result = rd.next(req.should_stop);
        if (!result) {
            // connection was closed
            GGML_ASSERT(req.should_stop());
            return res;
        }

        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }

        GGML_ASSERT(dynamic_cast<server_task_result_apply_lora*>(result.get()) != nullptr);
        res->ok(result->to_json());
        return res;
    };
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_save(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_SAVE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_restore(const server_http_req & req, int id_slot) {
    auto res = create_response();
    const json request_data = json::parse(req.body);
    std::string filename = request_data.at("filename");
    if (!fs_validate_filename(filename)) {
        res->error(format_error_response("Invalid filename", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }
    std::string filepath = params.slot_save_path + filename;

    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_RESTORE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot  = id_slot;
        task.slot_action.filename = filename;
        task.slot_action.filepath = filepath;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_save_load*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_slots_erase(const server_http_req & req, int id_slot) {
    auto res = create_response();
    auto & rd = res->rd;
    {
        server_task task(SERVER_TASK_TYPE_SLOT_ERASE);
        task.id = rd.get_new_id();
        task.slot_action.id_slot = id_slot;
        rd.post_task(std::move(task));
    }

    auto result = rd.next(req.should_stop);
    if (!result) {
        // connection was closed
        GGML_ASSERT(req.should_stop());
        return res;
    }

    if (result->is_error()) {
        res->error(result->to_json());
        return res;
    }

    GGML_ASSERT(dynamic_cast<server_task_result_slot_erase*>(result.get()) != nullptr);
    res->ok(result->to_json());
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_embeddings_impl(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    if (!params.embedding) {
        res->error(format_error_response("This server does not support embeddings. Start it with `--embeddings`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    if (res_type != TASK_RESPONSE_TYPE_NONE && meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
        res->error(format_error_response("Pooling type 'none' is not OAI compatible. Please use a different pooling type", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const json body = json::parse(req.body);

    // for the shape of input/content, see tokenize_input_prompts()
    json prompt;
    if (body.count("input") != 0) {
        prompt = body.at("input");
    } else if (body.contains("content")) {
        res_type = TASK_RESPONSE_TYPE_NONE; // "content" field is not OAI compatible
        prompt = body.at("content");
    } else {
        res->error(format_error_response("\"input\" or \"content\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    bool use_base64 = false;
    if (body.count("encoding_format") != 0) {
        const std::string & format = body.at("encoding_format");
        if (format == "base64") {
            use_base64 = true;
        } else if (format != "float") {
            res->error(format_error_response("The format to return the embeddings in. Can be either float or base64", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    // same shapes as tokenize_input_prompts(), plus OAI content: { "content": [ { "type": "text"|"image_url"|"input_audio"|"input_video", ... } ] }
    auto tokenize_entry = [&](const json & p) {
        if (p.is_object() && p.contains("content")) {
            return tokenize_oai_content_array(ctx_server.vocab, ctx_server.mctx, meta->chat_params, p.at("content"), true, true, ctx_server.init_opt);
        }
        return tokenize_input_subprompt(ctx_server.vocab, ctx_server.mctx, p, true, true, ctx_server.init_opt);
    };

    // dispatch to the appropriate tokenizer based on the shape of the input
    std::vector<server_tokens> tokenized_prompts;
    if (prompt.is_array() && !json_is_array_and_contains_numbers(prompt)) {
        for (const auto & p : prompt) {
            tokenized_prompts.push_back(tokenize_entry(p));
        }
    } else {
        tokenized_prompts.push_back(tokenize_entry(prompt));
    }
    if (tokenized_prompts.empty()) {
        res->error(format_error_response("\"input\" must not be empty", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    for (const auto & tokens : tokenized_prompts) {
        // this check is necessary for models that do not add BOS token to the input
        if (tokens.empty()) {
            res->error(format_error_response("Input content cannot be empty", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int embd_normalize = params.embd_normalize;
    if (body.count("embd_normalize") != 0) {
        embd_normalize = body.at("embd_normalize").get<int>();
        if (meta->pooling_type == LLAMA_POOLING_TYPE_NONE) {
            SRV_DBG("embd_normalize is not supported by pooling type %d, ignoring it\n", meta->pooling_type);
        }
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        for (size_t i = 0; i < tokenized_prompts.size(); i++) {
            server_task task = server_task(SERVER_TASK_TYPE_EMBEDDING);

            task.id     = rd.get_new_id();
            task.tokens = std::move(tokenized_prompts[i]);

            // OAI-compat
            task.params.res_type = res_type;
            task.params.embd_normalize = embd_normalize;

            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_embd*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = res_type == TASK_RESPONSE_TYPE_OAI_EMBD
        ? format_embeddings_response_oaicompat(body, meta->model_name, responses, use_base64)
        : json(responses);
    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_rerank_impl(const server_http_req & req) {
    auto res = create_response();
    if (!params.embedding || params.pooling_type != LLAMA_POOLING_TYPE_RANK) {
        res->error(format_error_response("This server does not support reranking. Start it with `--reranking`", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const json body = json::parse(req.body);

    // if true, use TEI API format, otherwise use Jina API format
    // Jina: https://jina.ai/reranker/
    // TEI: https://huggingface.github.io/text-embeddings-inference/#/Text%20Embeddings%20Inference/rerank
    bool is_tei_format = body.contains("texts");

    // expand one rerank input item: plain string or {"text": str|[str], "image": url|data-uri|raw-base64|[urls]}
    auto parse_item = [&](const json & item, std::string & out_text, std::vector<raw_buffer> & out_files) {
        if (item.is_string()) {
            out_text = item.get<std::string>();
            return;
        }
        if (!item.is_object()) {
            throw std::invalid_argument("rerank input must be a string or an object of the form {\"text\": ..., \"image\": ...}");
        }
        if (item.contains("video") || item.contains("fps") || item.contains("max_frames")) {
            throw std::invalid_argument("video/fps/max_frames are not supported for rerank input");
        }
        json text = item.value("text", json());
        if (text.is_string()) {
            out_text += text.get<std::string>();
        } else if (text.is_array()) {
            for (const auto & t : text) {
                if (!t.is_string()) {
                    throw std::invalid_argument("\"text\" array elements must be strings");
                }
                out_text += t.get<std::string>();
            }
        } else if (!text.is_null()) {
            throw std::invalid_argument("\"text\" must be a string or an array of strings");
        }
        json image = item.value("image", json());
        auto add_image = [&](const std::string & url) {
            // marker is appended by format_prompt_rerank, one per decoded file
            try {
                handle_media(out_files, url, params.media_path, params.media_allow_private_urls);
            } catch (const std::runtime_error & e) {
                throw std::invalid_argument(e.what());
            }
        };
        if (image.is_string()) {
            add_image(image.get<std::string>());
        } else if (image.is_array()) {
            for (const auto & u : image) {
                if (!u.is_string()) {
                    throw std::invalid_argument("\"image\" array elements must be strings");
                }
                add_image(u.get<std::string>());
            }
        } else if (!image.is_null()) {
            throw std::invalid_argument("\"image\" must be a string or an array of strings");
        }
    };

    // Parse query
    std::string query_str;
    std::vector<raw_buffer> query_files;
    if (body.count("query") == 1) {
        try {
            parse_item(body.at("query"), query_str, query_files);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    } else {
        res->error(format_error_response("\"query\" must be provided", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Resolve Jina/TEI format ambiguity
    json documents_json = json_value(body, "documents",
        json_value(body, "texts", json::array()));
    if (!documents_json.is_array() || documents_json.empty()) {
        res->error(format_error_response("\"documents\" must be a non-empty array of strings or objects", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // Parse documents
    std::vector<std::string>          documents(documents_json.size());
    std::vector<std::vector<raw_buffer>> document_files(documents_json.size());
    for (size_t i = 0; i < documents_json.size(); i++) {
        try {
            parse_item(documents_json[i], documents[i], document_files[i]);
        } catch (const std::invalid_argument & e) {
            res->error(format_error_response(e.what(), ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }

    int top_n = json_value(body, "top_n", (int)documents.size());
    if (top_n < 0) {
        res->error(format_error_response("\"top_n\" must be >= 0", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    // create and queue the task
    json responses = json::array();
    auto & rd = res->rd;
    {
        std::vector<server_task> tasks;
        tasks.reserve(documents.size());
        for (size_t i = 0; i < documents.size(); i++) {
            auto tmp = format_prompt_rerank(ctx_server.model_tgt, ctx_server.vocab, ctx_server.mctx, query_str, documents[i], query_files, document_files[i], ctx_server.init_opt);
            server_task task = server_task(SERVER_TASK_TYPE_RERANK);
            task.id     = rd.get_new_id();
            task.tokens = std::move(tmp);
            tasks.push_back(std::move(task));
        }
        rd.post_tasks(std::move(tasks));
    }

    // wait for the results
    auto all_results = rd.wait_for_all(req.should_stop);

    // collect results
    if (all_results.is_terminated) {
        return res; // connection is closed
    } else if (all_results.error) {
        res->error(all_results.error->to_json());
        return res;
    } else {
        for (auto & res : all_results.results) {
            GGML_ASSERT(dynamic_cast<server_task_result_rerank*>(res.get()) != nullptr);
            responses.push_back(res->to_json());
        }
    }

    // write JSON response
    json root = format_response_rerank(
        body,
        meta->model_name,
        responses,
        is_tei_format,
        documents,
        top_n);

    res->ok(root);
    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_tts_impl(const server_http_req & req, json body) {
    auto res = create_response();
    res->set_req(&req); // will also set spipe if needed

    if (!ctx_server.has_cap_tts()) {
        res->error(format_error_response("this server does not support audio generation", ERROR_TYPE_NOT_SUPPORTED));
        return res;
    }

    const auto info = mtmd_gen_audio_get_info(ctx_server.mctx);

    std::string prompt = json_value(body, "input", json_value(body, "prompt", std::string()));
    if (prompt.empty()) {
        res->error(format_error_response("\"input\" must be a non-empty string", ERROR_TYPE_INVALID_REQUEST));
        return res;
    }

    const std::string response_format = json_value(body, "response_format", std::string("wav"));
    const bool pcm16 = response_format == "pcm16";

    server_task task(SERVER_TASK_TYPE_TTS);
    server_schema::eval_tts_schema(params, task, body);
    const bool stream = task.params.stream;
    // a model with a "tts" chat template (e.g. LFM3-Audio) speaks the prompt rendered from it
    const std::string lang       = json_value(body, "lang", params.tts_lang);
    // speaker_ref in the request overrides the default voice
    const bool has_speaker_ref   = req.files.count("speaker_ref") > 0 || !json_value(body, "speaker_ref_b64", std::string()).empty();
    const std::string voice      = json_value(body, "voice", has_speaker_ref ? std::string() : params.tts_voice);
    // raw_prompt: the input goes to the model as is (e.g. phonemes), the "tts" chat template is skipped
    const bool raw_prompt        = json_value(body, "raw_prompt", false);
    const auto g2p = [this](const std::string & word) {
        char buf[512];
        return mtmd_gen_audio_g2p(ctx_server.mctx, word.c_str(), buf, sizeof(buf)) > 0 ? std::string(buf) : std::string();
    };
    const std::string tts_prompt = raw_prompt ? std::string() : common_chat_get_tts_prompt(meta->chat_params.tmpls.get(), prompt, lang, voice, g2p);
    // a model with predefined voices only speaks with one of them
    mtmd::bitmap_ptr voice_ref;
    if (!voice.empty() && info.n_voices > 0) {
        voice_ref.reset(mtmd_gen_audio_get_voice(ctx_server.mctx, voice.c_str()));
        if (!voice_ref) {
            res->error(format_error_response("unknown voice \"" + voice + "\", see \"voices\" in GET /props", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
    }
    task.tts_inp.set_prompt(tts_prompt.empty() ? prompt : tts_prompt);
    task.tts_inp.set_lang(lang);
    task.tts_inp.set_speaker_ref_text(json_value(body, "speaker_ref_text", std::string()));
    task.tts_inp.data.stream    = stream;
    task.tts_inp.data.out_type  = response_format == "pcm" || pcm16
        ? MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM
        : MTMD_HELPER_GEN_AUDIO_OUTTYPE_WAV;
    // note: -1 is clamped to 0 by the sampler, it will disable the penalty
    task.params.sampling.penalty_last_n = task.params.n_predict > 0 ? task.params.n_predict : 512;
    task.params.sampling.seed = task.tts_inp.data.seed; // same seed for the codec/vocoder RNG
    if (task.tts_inp.data.top_k > 0) {
        task.params.sampling.top_k = task.tts_inp.data.top_k;
    }
    if (task.tts_inp.data.top_p > 0) {
        task.params.sampling.top_p = task.tts_inp.data.top_p;
    }
    if (task.tts_inp.data.temp >= 0) {
        task.params.sampling.temp = task.tts_inp.data.temp;
    }

    // speaker reference: either an uploaded form file ("speaker_ref") or a base64 JSON field ("speaker_ref_b64")
    const unsigned char * speaker_ref_data = nullptr;
    size_t speaker_ref_len  = 0;
    std::string speaker_ref_b64_decoded;

    auto speaker_ref_file = req.files.find("speaker_ref");
    if (speaker_ref_file != req.files.end()) {
        speaker_ref_data = speaker_ref_file->second.data.data();
        speaker_ref_len  = speaker_ref_file->second.data.size();
    } else {
        std::string speaker_ref_b64 = json_value(body, "speaker_ref_b64", std::string());
        if (!speaker_ref_b64.empty()) {
            try {
                speaker_ref_b64_decoded = base64::decode(speaker_ref_b64);
            } catch (const std::exception &) {
                res->error(format_error_response("\"speaker_ref_b64\" is not valid base64", ERROR_TYPE_INVALID_REQUEST));
                return res;
            }
            speaker_ref_data = (const unsigned char *) speaker_ref_b64_decoded.data();
            speaker_ref_len  = speaker_ref_b64_decoded.size();
        }
    }

    if (speaker_ref_len > 0) {
        if (voice_ref) {
            res->error(format_error_response("\"voice\" and \"speaker_ref\" cannot be used together", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        if (!mtmd_support_audio(ctx_server.mctx)) {
            res->error(format_error_response("this model has no voice encoder, \"speaker_ref\" cannot be used", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto wrapper = mtmd_helper_bitmap_init_from_buf(ctx_server.mctx, speaker_ref_data, speaker_ref_len, false, ctx_server.init_opt);
        if (!wrapper.bitmap) {
            res->error(format_error_response("failed to decode \"speaker_ref\"", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(wrapper.bitmap));
    } else if (voice_ref) {
        task.tts_inp.set_speaker_ref(std::move(voice_ref));
    } else if (info.n_voices > 0) {
        // without a voice prompt the model produces near silence: the first voice is the default
        const char * first = mtmd_gen_audio_voice_name(ctx_server.mctx, 0);
        SRV_WRN("no voice given, speaking with \"%s\"\n", first);
        task.tts_inp.set_speaker_ref(mtmd::bitmap_ptr(mtmd_gen_audio_get_voice(ctx_server.mctx, first)));
    } else {
        SRV_WRN("%s", "no speaker reference provided, the model may behave randomly\n");
    }

    auto & rd = res->rd;
    task.id = rd.get_new_id();
    rd.post_task(std::move(task));

    // raw LE samples, channels interleaved; audio/L16 would imply 16-bit big-endian (RFC 2586)
    const std::string pcm_type = "audio/pcm;rate=" + std::to_string(info.sample_rate) +
        (info.n_channels > 1 ? ";channels=" + std::to_string(info.n_channels) : "");
    const std::string content_type = pcm16 ? pcm_type + ";encoding=signed-int;bits=16"
        : response_format == "pcm" ? pcm_type + ";encoding=float;bits=32"
        : "audio/wav";

    // the pipeline outputs float32 samples
    auto take_audio = [pcm16](server_task_result_tts * tts_res) {
        const std::string & audio = tts_res->audio;
        return pcm16 ? pcm_f32_to_s16((const float *) audio.data(), audio.size() / sizeof(float)) : std::move(tts_res->audio);
    };

    if (!stream) {
        auto result = rd.next(req.should_stop);
        if (!result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (result->is_error()) {
            res->error(result->to_json());
            return res;
        }
        auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
        GGML_ASSERT(tts_res != nullptr);
        res->status       = 200;
        res->content_type = content_type;
        res->data         = take_audio(tts_res);
        return res;
    } else {
        auto first_result = rd.next(req.should_stop);
        if (!first_result) {
            GGML_ASSERT(req.should_stop());
            return res; // connection is closed
        }
        if (first_result->is_error()) {
            res->error(first_result->to_json());
            return res;
        }
        auto * first_tts_res = dynamic_cast<server_task_result_tts *>(first_result.get());
        GGML_ASSERT(first_tts_res != nullptr);

        res->status       = 200;
        res->content_type = content_type;
        res->data          = take_audio(first_tts_res);
        bool is_done       = first_tts_res->final;

        res->set_next([res_this = res.get(), is_done, take_audio](std::string & output) mutable -> bool {
            // flush buffered audio before is_done - the first result can already be final
            if (!res_this->data.empty()) {
                output = std::move(res_this->data);
                res_this->data.clear();
                return true;
            }
            if (is_done) {
                return false;
            }
            if (res_this->should_stop()) {
                return false;
            }

            server_response_reader & rd = res_this->rd;
            if (!rd.has_next()) {
                return false;
            }
            auto result = rd.next([&res_this]() { return res_this->should_stop(); });
            if (!result || result->is_error()) {
                return false;
            }
            auto * tts_res = dynamic_cast<server_task_result_tts *>(result.get());
            GGML_ASSERT(tts_res != nullptr);
            output  = take_audio(tts_res);
            is_done = tts_res->final;
            return true;
        });
    }

    return res;
}

std::unique_ptr<server_res_generator> server_routes::handle_count_tokens(const server_http_req & req, task_response_type res_type) {
    auto res = create_response();
    std::vector<raw_buffer> files;
    json body = json::parse(req.body);
    bool is_oai = false;

    switch (res_type) {
        case TASK_RESPONSE_TYPE_OAI_CHAT:
            {
                is_oai = true;
            } break;
        case TASK_RESPONSE_TYPE_OAI_RESP:
            {
                is_oai = true;
                body = server_chat_convert_responses_to_chatcmpl(body);
            } break;
        case TASK_RESPONSE_TYPE_ANTHROPIC:
            {
                body = server_chat_convert_anthropic_to_oai(body);
            } break;
        default:
            res->error(format_error_response("invalid res_type", ERROR_TYPE_INVALID_REQUEST));
            return res;
    }

    common_chat_session session; // dummy, unused
    json body_parsed = oaicompat_chat_params_parse(
            ctx_server.vocab,
            body,
            meta->chat_params,
            files,
            session);
    json prompt = body_parsed.at("prompt");
    // SRV_DBG("prompt = %s\n", prompt.dump().c_str());

    // TODO @ngxson : refactor this code block, move this to server-common and reuse it in other places
    size_t n_tokens;
    if (ctx_server.mctx != nullptr) {
        if (!prompt.is_string()) {
            throw std::runtime_error("for mtmd, input prompt must be a string.");
        }
        n_tokens = process_mtmd_prompt(ctx_server.mctx, prompt.get<std::string>(), files, ctx_server.init_opt, true).size();
    } else {
        n_tokens = tokenize_mixed(ctx_server.vocab, prompt, true, true).size();
    }

    json response = {{"input_tokens", static_cast<int64_t>(n_tokens)}};
    if (is_oai) {
        response["object"] = "response.input_tokens";
    }
    res->ok(response);
    return res;
}

void server_routes::update_cached_responses(bool is_sleeping) {
    // caller is task_queue, so ctx_server can be accessed without holding locks
    std::unique_lock<std::mutex> lock(mutex_cache);

    if (is_sleeping) {
        cached_models  = get_res_models(*meta);
        cached_props   = get_res_props(*meta, params, true);
        cached_metrics = ctx_server.get_metrics();

        should_reset_buckets = false;

        SRV_DBG("%s\n", "cached responses updated");

    } else if (should_reset_buckets) {
        // a scrape during sleep already reported these buckets
        ctx_server.reset_metrics_bucket();

        should_reset_buckets = false;
    }
}
