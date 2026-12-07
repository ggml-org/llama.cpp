#include "llama-distilled.h"

#include <cstdio>
#include <cstring>
#include <string>

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s -i <input.gguf> [-o <output.gguf> | --in-place] [--plugin <name>] [--options <k=v,...>]\n"
        "  -i, --input <path>     Input GGUF file\n"
        "  -o, --output <path>    Output repacked GGUF file (default: <stem>-repacked-<layout>.gguf)\n"
        "  --in-place             Atomically replace input file after repacking (requires free space for temp file)\n"
        "  -p, --plugin <name>    Optional distilled plugin name or substring (default: auto-detect by model arch)\n"
        "  --options <str>        Optional plugin-specific key=val options (e.g. threads=8)\n",
        prog);
}

int main(int argc, char ** argv) {
    std::string path_in;
    std::string path_out;
    std::string plugin_name;
    std::string options;
    bool        in_place = false;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&]() -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "error: missing value for '%s'\n", arg.c_str());
                print_usage(argv[0]);
                return nullptr;
            }
            return argv[++i];
        };
        if (arg == "-i" || arg == "--input") {
            const char * v = need_val();
            if (!v) {
                return 1;
            }
            path_in = v;
        } else if (arg == "-o" || arg == "--output") {
            const char * v = need_val();
            if (!v) {
                return 1;
            }
            path_out = v;
        } else if (arg == "--in-place") {
            in_place = true;
        } else if (arg == "-p" || arg == "--plugin") {
            const char * v = need_val();
            if (!v) {
                return 1;
            }
            plugin_name = v;
        } else if (arg == "--options") {
            const char * v = need_val();
            if (!v) {
                return 1;
            }
            options = v;
        } else if (arg == "-h" || arg == "--help") {
            print_usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "error: unknown argument '%s'\n", arg.c_str());
            print_usage(argv[0]);
            return 1;
        }
    }

    if (path_in.empty()) {
        print_usage(argv[0]);
        return 1;
    }

    if (in_place && !path_out.empty()) {
        std::fprintf(stderr, "error: -o/--output and --in-place are mutually exclusive\n");
        print_usage(argv[0]);
        return 1;
    }

    llama_backend_init();

    char resolved_out[4096] = {};
    char err[512] = {};
    const int32_t rc = llama_distilled_repack_model(
            path_in.c_str(),
            in_place ? path_in.c_str() : (path_out.empty() ? nullptr : path_out.c_str()),
            plugin_name.empty() ? nullptr : plugin_name.c_str(),
            options.empty() ? nullptr : options.c_str(),
            in_place,
            resolved_out,
            sizeof(resolved_out),
            err,
            sizeof(err));

    int exit_code = 0;
    if (rc == 1) {
        std::fprintf(stdout, "llama-distilled-repack: '%s' is already repacked (no-op)\n", path_in.c_str());
    } else if (rc != 0) {
        std::fprintf(stderr, "llama-distilled-repack: failed: %s\n", err);
        exit_code = 1;
    } else {
        std::fprintf(stdout, "llama-distilled-repack: wrote '%s'%s\n",
                resolved_out[0] ? resolved_out : (in_place ? path_in.c_str() : path_out.c_str()),
                in_place ? " (in-place)" : "");
    }

    llama_backend_free();
    return exit_code;
}
