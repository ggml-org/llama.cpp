#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

struct dump_state {
    std::string outdir;
    int n_chunks = 0;
    int n_tokens = 0;
};

static bool is_target(const char * name) {
    return std::strncmp(name, "ffn_norm-", 9) == 0 || std::strncmp(name, "ffn_out-", 8) == 0;
}

static bool eval_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * st = (dump_state *) user_data;
    if (!is_target(t->name)) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (t->type != GGML_TYPE_F32) {
        std::fprintf(stderr, "unexpected tensor type for %s: %d\n", t->name, (int) t->type);
        return false;
    }
    const size_t nbytes = ggml_nbytes(t);
    std::vector<uint8_t> buf(nbytes);
    ggml_backend_tensor_get(t, buf.data(), 0, nbytes);
    const std::string path = st->outdir + "/" + t->name + ".bin";
    std::ofstream f(path, std::ios::binary | std::ios::app);
    if (!f) {
        std::fprintf(stderr, "failed to open %s\n", path.c_str());
        return false;
    }
    f.write((const char *) buf.data(), (std::streamsize) nbytes);
    return true;
}

static void usage(const char * argv0) {
    std::fprintf(stderr, "usage: %s -m model.gguf -f text.txt -o outdir [--chunks N] [--ctx N] [-ngl N] [-t N]\n", argv0);
}

int main(int argc, char ** argv) {
    std::string model_path, text_path, outdir;
    int chunks = 2;
    int n_ctx = 512;
    int ngl = 99;
    int n_threads = 8;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "-m") == 0 && i + 1 < argc) model_path = argv[++i];
        else if (std::strcmp(argv[i], "-f") == 0 && i + 1 < argc) text_path = argv[++i];
        else if (std::strcmp(argv[i], "-o") == 0 && i + 1 < argc) outdir = argv[++i];
        else if (std::strcmp(argv[i], "--chunks") == 0 && i + 1 < argc) chunks = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "--ctx") == 0 && i + 1 < argc) n_ctx = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) ngl = std::atoi(argv[++i]);
        else if (std::strcmp(argv[i], "-t") == 0 && i + 1 < argc) n_threads = std::atoi(argv[++i]);
        else { usage(argv[0]); return 1; }
    }
    if (model_path.empty() || text_path.empty() || outdir.empty()) {
        usage(argv[0]); return 1;
    }

    std::ifstream tf(text_path, std::ios::binary);
    if (!tf) { std::fprintf(stderr, "cannot read %s\n", text_path.c_str()); return 1; }
    std::string text((std::istreambuf_iterator<char>(tf)), std::istreambuf_iterator<char>());

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path.c_str(), mp);
    if (!model) { std::fprintf(stderr, "failed to load model\n"); return 1; }

    dump_state st{outdir, 0, 0};
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = n_ctx;
    cp.n_ubatch = n_ctx;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.cb_eval = eval_cb;
    cp.cb_eval_user_data = &st;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) { std::fprintf(stderr, "failed to create context\n"); return 1; }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    int n_tok = -llama_tokenize(vocab, text.data(), (int) text.size(), nullptr, 0, true, false);
    if (n_tok <= 0) { std::fprintf(stderr, "tokenization failed\n"); return 1; }
    std::vector<llama_token> tokens(n_tok);
    if (llama_tokenize(vocab, text.data(), (int) text.size(), tokens.data(), n_tok, true, false) < 0) {
        std::fprintf(stderr, "tokenization failed\n"); return 1;
    }
    std::fprintf(stderr, "tokens=%d chunks=%d ctx=%d\n", n_tok, chunks, n_ctx);

    for (int c = 0; c < chunks && (c + 1) * n_ctx <= n_tok; ++c) {
        llama_memory_clear(llama_get_memory(ctx), true);
        llama_batch batch = llama_batch_init(n_ctx, 0, 1);
        for (int i = 0; i < n_ctx; ++i) {
            batch.token[i] = tokens[c * n_ctx + i];
            batch.pos[i] = i;
            batch.n_seq_id[i] = 1;
            batch.seq_id[i][0] = 0;
            batch.logits[i] = 1;
        }
        batch.n_tokens = n_ctx;
        if (llama_decode(ctx, batch) != 0) {
            std::fprintf(stderr, "decode failed at chunk %d\n", c);
            return 1;
        }
        llama_batch_free(batch);
        std::fprintf(stderr, "chunk %d done\n", c);
    }

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
