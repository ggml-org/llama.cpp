// llama-twoctx (12 Nov 2026): N llama contexts on ONE model, one host thread per context, each generating
// greedily at the same time. Measures how much two independent token streams overlap on the GPUs when every stream
// submits its own splits in dependency order (host-side ping-pong), without any graph change.
//   llama-twoctx -m model.gguf -np 2 -n 64 -c 8192 [-dev ... -ts ... -ot ...]
// -np = number of contexts/threads (1 = baseline). Prints per-stream t/s, the aggregate, and a hash of each stream's
// tokens (stream k must produce the same tokens whatever -np is, if the backend is thread-clean).
//
// 20 Nov 2026 (3 x Arc Pro B70, gen-overlap): verify-shaped steps and two more modes, all off by default (with none
// of the variables below set the program does exactly what it did before):
//   TWOCTX_STEP_TOKENS=T  every step decodes T tokens of one stream with all T outputs (the shape of a draft
//                         verification: T = 5 for MTP n-max 4); the next step's first token is the greedy pick at the
//                         step's last output, the other T-1 repeat it; positions advance by T. Default 1.
//   TWOCTX_MODE=threads   (default) one context and one host thread per stream (staggered by the threads)
//   TWOCTX_MODE=rr        one context per stream, ONE host thread, event driven: all streams are queued, then
//                         round robin: wait for stream i's outputs, pick, queue stream i's next step at once. This is
//                         the loop a staggered server would run. Needs GGML_SYCL_WORKER=1 to be asynchronous at all,
//                         and GGML_SYCL_SYNC_OWN=1 so that waiting for stream i does not wait for the others.
//   TWOCTX_MODE=batched   ONE context with -np sequences, one shared batch of np x T tokens per step (today's server
//                         shape for two slots); n_ctx = -c x np so each sequence gets -c
//   TWOCTX_DEPTH=N        prompt repeated to at least N tokens before generation (attention depth), read in -b chunks
//   TWOCTX_RS_SEQ=K       recurrent rollback snapshots per sequence (n_rs_seq, what the server sets for drafts)
//   TWOCTX_WARMUP=W       warm-up steps before the timed part (default 4)
// Output lines start with TWOCTX; "steps" are decode calls per stream, "t/s" counts processed tokens (T per step).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <atomic>
#include <chrono>
#include <clocale>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

static const char * k_prompts[] = {
    "Write a C function that parses an IPv4 address from a string and returns it as a 32-bit integer.\n\n",
    "The history of the Roman aqueducts begins in the fourth century BC, when the city of Rome",
    "def quicksort(items):\n    \"\"\"Sort a list of comparable items in place.\"\"\"\n",
    "In organic chemistry, a nucleophilic substitution reaction is one in which",
};

struct stream {
    llama_context * ctx = nullptr;
    llama_seq_id    seq = 0;
    std::vector<llama_token> prompt;
    std::vector<llama_token> out;
    llama_pos pos = 0;
    llama_token next = LLAMA_TOKEN_NULL;
    llama_sampler * smpl = nullptr;
    common_batch batch;
    double t_gen_ms = 0.0;
    int    n_steps = 0;
    int    rc = 0;
};

static int env_int(const char * name, int def) {
    const char * e = getenv(name);
    return e ? atoi(e) : def;
}

static uint64_t hash_tokens(const std::vector<llama_token> & v, size_t from) {
    uint64_t h = 1469598103934665603ull;
    for (size_t k = from; k < v.size(); k++) { h ^= (uint64_t) v[k]; h *= 1099511628211ull; }
    return h;
}

// read the prompt of stream s into its context (sequence s.seq) in chunks of n_batch; false on failure
static bool prefill(stream & s, llama_context * ctx, int n_batch) {
    common_batch b(ctx);
    const int n = (int) s.prompt.size();
    for (int i0 = 0; i0 < n; i0 += n_batch) {
        b.clear();
        const int i1 = std::min(n, i0 + n_batch);
        for (int k = i0; k < i1; k++) {
            b.add(s.prompt[k], (llama_pos) k, s.seq, k + 1 == n);
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b.get())) {
            return false;
        }
    }
    s.pos = (llama_pos) n;
    return true;
}

// add stream s's next step (T tokens, all outputs) to batch b
static void add_step(stream & s, common_batch & b, int T) {
    for (int k = 0; k < T; k++) {
        b.add(s.next, s.pos + k, s.seq, true);
    }
    s.pos += T;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    params.n_predict = 64;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_BATCHED)) {
        return 1;
    }
    const int n_streams = std::max(1, params.n_parallel);
    const int n_predict = params.n_predict;

    const int T        = std::max(1, env_int("TWOCTX_STEP_TOKENS", 1));
    const int depth    = std::max(0, env_int("TWOCTX_DEPTH", 0));
    const int rs_seq   = env_int("TWOCTX_RS_SEQ", -1);
    const int n_warmup = std::max(1, env_int("TWOCTX_WARMUP", 4));
    const char * mode_e = getenv("TWOCTX_MODE");
    const std::string mode = mode_e ? mode_e : "threads";
    if (mode != "threads" && mode != "rr" && mode != "batched") {
        fprintf(stderr, "twoctx: TWOCTX_MODE must be threads, rr or batched\n");
        return 1;
    }
    const bool batched = mode == "batched";

    llama_backend_init();
    llama_model_params mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (!model) { fprintf(stderr, "twoctx: model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<stream> st(n_streams);
    llama_context * ctx_shared = nullptr;
    for (int i = 0; i < n_streams; i++) {
        if (!batched || i == 0) {
            llama_context_params cp = common_context_params_to_llama(params);
            cp.n_seq_max = batched ? (uint32_t) n_streams : 1;
            if (batched) {
                cp.n_ctx = cp.n_ctx * (uint32_t) n_streams;
            }
            if (rs_seq >= 0) {
                cp.n_rs_seq = (uint32_t) rs_seq;
            }
            llama_context * c = llama_init_from_model(model, cp);
            if (!c) { fprintf(stderr, "twoctx: context %d failed\n", i); return 1; }
            if (batched) {
                ctx_shared = c;
            }
            st[i].ctx = c;
        } else {
            st[i].ctx = ctx_shared;
        }
        st[i].seq    = batched ? (llama_seq_id) i : 0;
        st[i].prompt = common_tokenize(vocab, k_prompts[i % 4], true);
        if (depth > 0) {
            const std::vector<llama_token> more = common_tokenize(vocab, k_prompts[i % 4], false);
            while ((int) st[i].prompt.size() < depth && !more.empty()) {
                st[i].prompt.insert(st[i].prompt.end(), more.begin(), more.end());
            }
        }
        st[i].smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(st[i].smpl, llama_sampler_init_greedy());
    }
    printf("TWOCTX config: mode %s, %d streams, %d tokens per step, %d timed steps, %d warm-up, depth %d, rs_seq %d\n",
           mode.c_str(), n_streams, T, n_predict, n_warmup, (int) st[0].prompt.size(), rs_seq);
    fflush(stdout);

    double wall_ms = 0.0;

    if (mode == "threads" && T == 1 && depth == 0 && rs_seq < 0 && getenv("TWOCTX_WARMUP") == nullptr) {
        // the original program (12 Nov), unchanged
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        auto work = [&](int i) {
            stream & s = st[i];
            common_batch batch(s.ctx);
            std::vector<llama_seq_id> seq = {0};
            for (size_t k = 0; k < s.prompt.size(); k++) batch.add(s.prompt[k], (llama_pos) k, seq, k + 1 == s.prompt.size());
            if (llama_process(s.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { s.rc = 1; ready++; return; }
            llama_sampler * smpl = s.smpl;
            llama_pos pos = (llama_pos) s.prompt.size();
            // 4 warm-up tokens (pipelines, graph reuse), then wait for the common start
            auto step = [&]() -> bool {
                llama_token t = llama_sampler_sample(smpl, s.ctx, -1);
                s.out.push_back(t);
                batch.clear();
                batch.add(t, pos++, seq, true);
                return llama_process(s.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            };
            for (int k = 0; k < 4; k++) if (!step()) { s.rc = 2; ready++; return; }
            ready++;
            while (!go.load()) std::this_thread::yield();
            const int64_t t0 = ggml_time_us();
            for (int k = 0; k < n_predict; k++) { if (!step()) { s.rc = 3; break; } s.n_steps++; }
            s.t_gen_ms = (ggml_time_us() - t0) / 1000.0;
        };

        std::vector<std::thread> th;
        for (int i = 0; i < n_streams; i++) th.emplace_back(work, i);
        while (ready.load() < n_streams) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const int64_t t0 = ggml_time_us();
        printf("TWOCTX GO\n"); fflush(stdout);
        go = true;
        for (auto & t : th) t.join();
        wall_ms = (ggml_time_us() - t0) / 1000.0;
    } else if (mode == "threads") {
        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        auto work = [&](int i) {
            stream & s = st[i];
            s.batch = common_batch(s.ctx);
            if (!prefill(s, s.ctx, params.n_batch)) { s.rc = 1; ready++; return; }
            auto step = [&]() -> bool {
                s.next = llama_sampler_sample(s.smpl, s.ctx, -1);
                s.out.push_back(s.next);
                s.batch.clear();
                add_step(s, s.batch, T);
                return llama_process(s.ctx, LLAMA_PROCESS_TYPE_DECODE, s.batch.get()) == 0;
            };
            for (int k = 0; k < n_warmup; k++) if (!step()) { s.rc = 2; ready++; return; }
            llama_synchronize(s.ctx);
            ready++;
            while (!go.load()) std::this_thread::yield();
            const int64_t t0 = ggml_time_us();
            for (int k = 0; k < n_predict; k++) { if (!step()) { s.rc = 3; break; } s.n_steps++; }
            llama_synchronize(s.ctx);
            s.t_gen_ms = (ggml_time_us() - t0) / 1000.0;
        };
        std::vector<std::thread> th;
        for (int i = 0; i < n_streams; i++) th.emplace_back(work, i);
        while (ready.load() < n_streams) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        const int64_t t0 = ggml_time_us();
        printf("TWOCTX GO\n"); fflush(stdout);
        go = true;
        for (auto & t : th) t.join();
        wall_ms = (ggml_time_us() - t0) / 1000.0;
    } else if (mode == "rr") {
        // one host thread: queue every stream, then pick + re-queue in turn (stream i waits only for its own outputs
        // when GGML_SYCL_SYNC_OWN=1)
        for (auto & s : st) {
            s.batch = common_batch(s.ctx);
            if (!prefill(s, s.ctx, params.n_batch)) { fprintf(stderr, "twoctx: prefill failed\n"); return 1; }
        }
        auto pick_and_queue = [&](stream & s) -> bool {
            s.next = llama_sampler_sample(s.smpl, s.ctx, -1);  // synchronizes s.ctx only
            s.out.push_back(s.next);
            s.batch.clear();
            add_step(s, s.batch, T);
            return llama_process(s.ctx, LLAMA_PROCESS_TYPE_DECODE, s.batch.get()) == 0;
        };
        for (int k = 0; k < n_warmup; k++) {
            for (auto & s : st) if (!pick_and_queue(s)) { fprintf(stderr, "twoctx: warm-up failed\n"); return 1; }
        }
        for (auto & s : st) llama_synchronize(s.ctx);
        printf("TWOCTX GO\n"); fflush(stdout);
        const int64_t t0 = ggml_time_us();
        // the warm-up left every stream with one step queued; keep exactly one step per stream in flight
        for (int k = 0; k < n_predict; k++) {
            for (auto & s : st) {
                if (s.rc == 0 && !pick_and_queue(s)) { s.rc = 3; }
                if (s.rc == 0) { s.n_steps++; }
            }
        }
        for (auto & s : st) llama_synchronize(s.ctx);
        wall_ms = (ggml_time_us() - t0) / 1000.0;
        for (auto & s : st) s.t_gen_ms = wall_ms;
    } else {
        // batched: one context, one shared batch of n_streams x T tokens per step (sequence i = stream i)
        for (auto & s : st) {
            if (!prefill(s, ctx_shared, params.n_batch)) { fprintf(stderr, "twoctx: prefill failed\n"); return 1; }
            s.next = llama_sampler_sample(s.smpl, ctx_shared, -1);
            s.out.push_back(s.next);
        }
        common_batch b(ctx_shared);
        auto step = [&]() -> bool {
            b.clear();
            for (auto & s : st) add_step(s, b, T);
            if (llama_process(ctx_shared, LLAMA_PROCESS_TYPE_DECODE, b.get()) != 0) {
                return false;
            }
            for (int i = 0; i < n_streams; i++) {
                st[i].next = llama_sampler_sample(st[i].smpl, ctx_shared, i * T + T - 1);
                st[i].out.push_back(st[i].next);
            }
            return true;
        };
        // the first pick came from the prompt: n_warmup - 1 more warm-up steps keep the hash offset equal to the
        // other modes (out[0 .. n_warmup-1] are warm-up picks)
        for (int k = 0; k < n_warmup - 1; k++) if (!step()) { fprintf(stderr, "twoctx: warm-up failed\n"); return 1; }
        llama_synchronize(ctx_shared);
        printf("TWOCTX GO\n"); fflush(stdout);
        const int64_t t0 = ggml_time_us();
        for (int k = 0; k < n_predict; k++) {
            if (!step()) { for (auto & s : st) s.rc = 3; break; }
            for (auto & s : st) s.n_steps++;
        }
        wall_ms = (ggml_time_us() - t0) / 1000.0;
        for (auto & s : st) s.t_gen_ms = wall_ms;
    }

    long long total = 0;
    for (int i = 0; i < n_streams; i++) {
        const uint64_t h = hash_tokens(st[i].out, (size_t) n_warmup);
        const long long n = (long long) st[i].n_steps * T;
        total += n;
        printf("TWOCTX stream %d: rc %d, %d steps x %d = %lld tokens in %.1f ms = %.2f t/s, %.2f ms per step, hash %016llx\n",
               i, st[i].rc, st[i].n_steps, T, n, st[i].t_gen_ms,
               st[i].t_gen_ms > 0 ? n * 1000.0 / st[i].t_gen_ms : 0.0,
               st[i].n_steps > 0 ? st[i].t_gen_ms / st[i].n_steps : 0.0, (unsigned long long) h);
    }
    printf("TWOCTX aggregate: mode %s, %d streams, %lld tokens in %.1f ms = %.2f t/s\n", mode.c_str(), n_streams, total,
           wall_ms, total * 1000.0 / wall_ms);
    fflush(stdout);
    for (auto & s : st) llama_sampler_free(s.smpl);
    if (batched) {
        llama_free(ctx_shared);
    } else {
        for (auto & s : st) llama_free(s.ctx);
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
