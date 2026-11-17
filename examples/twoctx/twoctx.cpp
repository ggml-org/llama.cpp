// llama-twoctx (12 Nov 2026): N llama contexts on ONE model, one host thread per context, each generating
// greedily at the same time. Measures how much two independent token streams overlap on the GPUs when every stream
// submits its own splits in dependency order (host-side ping-pong), without any graph change.
//   llama-twoctx -m model.gguf -np 2 -n 64 -c 8192 [-dev ... -ts ... -ot ...]
// -np = number of contexts/threads (1 = baseline). Prints per-stream t/s, the aggregate, and a hash of each stream's
// tokens (stream k must produce the same tokens whatever -np is, if the backend is thread-clean).
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"

#include <atomic>
#include <clocale>
#include <cstdio>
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
    std::vector<llama_token> prompt;
    std::vector<llama_token> out;
    double t_gen_ms = 0.0;
    int    rc = 0;
};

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

    llama_backend_init();
    llama_model_params mparams = common_model_params_to_llama(params);
    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), mparams);
    if (!model) { fprintf(stderr, "twoctx: model load failed\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);

    std::vector<stream> st(n_streams);
    for (int i = 0; i < n_streams; i++) {
        llama_context_params cp = common_context_params_to_llama(params);
        cp.n_seq_max = 1;
        st[i].ctx = llama_init_from_model(model, cp);
        if (!st[i].ctx) { fprintf(stderr, "twoctx: context %d failed\n", i); return 1; }
        st[i].prompt = common_tokenize(vocab, k_prompts[i % 4], true);
    }

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    auto work = [&](int i) {
        stream & s = st[i];
        common_batch batch(s.ctx);
        std::vector<llama_seq_id> seq = {0};
        for (size_t k = 0; k < s.prompt.size(); k++) batch.add(s.prompt[k], (llama_pos) k, seq, k + 1 == s.prompt.size());
        if (llama_process(s.ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get())) { s.rc = 1; ready++; return; }
        llama_sampler * smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
        llama_sampler_chain_add(smpl, llama_sampler_init_greedy());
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
        for (int k = 0; k < n_predict; k++) if (!step()) { s.rc = 3; break; }
        s.t_gen_ms = (ggml_time_us() - t0) / 1000.0;
        llama_sampler_free(smpl);
    };

    std::vector<std::thread> th;
    for (int i = 0; i < n_streams; i++) th.emplace_back(work, i);
    while (ready.load() < n_streams) std::this_thread::sleep_for(std::chrono::milliseconds(5));
    const int64_t t0 = ggml_time_us();
    printf("TWOCTX GO\n"); fflush(stdout);
    go = true;
    for (auto & t : th) t.join();
    const double wall_ms = (ggml_time_us() - t0) / 1000.0;

    int total = 0;
    for (int i = 0; i < n_streams; i++) {
        uint64_t h = 1469598103934665603ull;
        for (size_t k = 4; k < st[i].out.size(); k++) { h ^= (uint64_t) st[i].out[k]; h *= 1099511628211ull; }
        const int n = (int) st[i].out.size() - 4;
        total += n > 0 ? n : 0;
        printf("TWOCTX stream %d: rc %d, %d tokens in %.1f ms = %.2f t/s, hash %016llx\n", i, st[i].rc, n, st[i].t_gen_ms,
               st[i].t_gen_ms > 0 ? n * 1000.0 / st[i].t_gen_ms : 0.0, (unsigned long long) h);
    }
    printf("TWOCTX aggregate: %d streams, %d tokens in %.1f ms = %.2f t/s\n", n_streams, total, wall_ms, total * 1000.0 / wall_ms);
    fflush(stdout);
    for (auto & s : st) llama_free(s.ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
