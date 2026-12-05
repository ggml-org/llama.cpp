// Loader-level test for --dequant-rocmfp4 f16 (engine#3851, PR review point 4).
//
// Builds a minimal GGUF that carries one type-100 tensor and loads its tensor index four ways:
//
//   flag off, mmap on   -> refused by name (engine#3851), nothing else
//   flag off, mmap off  -> refused by name
//   flag on,  mmap on   -> accepted, and the loader turns mmap OFF (a converted tensor needs a buffer)
//   flag on,  mmap off  -> accepted, mmap stays off
//
// The point is the ordering bug the review caught: the refusal lives in the constructor, so the flag has
// to reach the constructor; it cannot be assigned afterwards.

#include "llama.h"
#include "llama-model-loader.h"
#include "ggml.h"
#include "gguf.h"

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static int failures = 0;

static std::string make_gguf(const std::string & path) {
    struct ggml_init_params ip = { 4096 * ggml_tensor_overhead(), nullptr, false };
    struct ggml_context * ctx = ggml_init(ip);

    struct gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.block_count", 1);

    struct ggml_tensor * t = ggml_new_tensor_2d(ctx, GGML_TYPE_Q4_0_ROCMFP4, 32, 4);
    ggml_set_name(t, "blk.0.test.weight");
    gguf_add_tensor(g, t);

    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return path;
}

// returns "refused" or "accepted", and reports whether the loader kept mmap on
static const char * load_once(const std::string & path, llama_load_mode mode, int32_t dequant, bool * mmap_on,
                              std::string * message) {
    std::vector<std::string> splits;
    try {
        llama_model_loader ml(nullptr, nullptr, nullptr, path, splits, nullptr, mode,
                              false, false, false, nullptr, nullptr, dequant);
        if (mmap_on) {
            *mmap_on = ml.use_mmap;
        }
        return "accepted";
    } catch (const std::exception & e) {
        if (message) {
            *message = e.what();
        }
        return "refused";
    }
}

int main() {
    const std::string path = "test-rocmfp4-load.gguf";
    make_gguf(path);

    struct case_t { const char * name; llama_load_mode mode; int32_t flag; bool want_refused; bool want_mmap; };
    const case_t cases[] = {
        { "flag off, mmap on ", LLAMA_LOAD_MODE_MMAP, 0, true,  true  },
        { "flag off, mmap off", LLAMA_LOAD_MODE_NONE, 0, true,  false },
        { "flag on,  mmap on ", LLAMA_LOAD_MODE_MMAP, 1, false, false },
        { "flag on,  mmap off", LLAMA_LOAD_MODE_NONE, 1, false, false },
    };

    for (const auto & c : cases) {
        bool mmap_on = c.mode != LLAMA_LOAD_MODE_NONE;
        std::string msg;
        const char * got = load_once(path, c.mode, c.flag, &mmap_on, &msg);
        const bool refused = std::strcmp(got, "refused") == 0;
        bool ok = refused == c.want_refused;
        if (ok && refused) {
            ok = msg.find("engine#3851") != std::string::npos && msg.find("blk.0.test.weight") != std::string::npos;
        }
        if (ok && !refused && c.flag) {
            ok = mmap_on == c.want_mmap;
        }
        std::printf("%s %s: %s%s%s\n", ok ? "ok  " : "FAIL", c.name, got,
                    refused ? ", named: " : ", mmap ", refused ? msg.substr(0, 60).c_str() : (mmap_on ? "on" : "off"));
        if (!ok) ++failures;
    }

    std::remove(path.c_str());
    std::printf("%d failure(s)\n", failures);
    return failures ? 1 : 0;
}
