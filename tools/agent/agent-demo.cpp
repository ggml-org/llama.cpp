#include "agent-native.h"
#include "arg.h"
#include "common.h"
#include "cli-server.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <memory>
#include <string>

using json = nlohmann::json;

int main(int argc, char ** argv) try {
    agent_native_params native;
    native.tools = {"all"};
    int count = 1;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << "agent-demo: --tools-runtime <docker:image|podman:image|docker-container:id|podman-container:id|ssh:target>\n"
                      << "            --mcp-servers-config <file> --mcp-servers-json <json>\n";
        }
        if (arg == "--tools-runtime" || arg == "--mcp-servers-config" || arg == "--mcp-servers-json") {
            if (++i == argc) {
                throw std::invalid_argument("missing value for " + arg);
            }
            if (arg == "--tools-runtime") {
                native.runtime = argv[i];
            } else if (arg == "--mcp-servers-config") {
                native.mcp_servers_config = argv[i];
            } else {
                native.mcp_servers_json = argv[i];
            }
        } else {
            argv[count++] = argv[i];
        }
    }
    argv[count] = nullptr;
    common_params params;
    params.verbosity = LOG_LEVEL_ERROR;
    common_init();
    if (!common_params_parse(count, argv, params, LLAMA_EXAMPLE_CLI)) {
        return 1;
    }
    if (params.model.path.empty() && params.model.url.empty() &&
        params.model.hf_repo.empty() && params.model.docker_repo.empty()) {
        std::cerr << "usage: agent-demo -m model.gguf or -hf user/repo\n";
        return 1;
    }

    llama_backend_init();
    llama_numa_init(params.numa);
    cli_server server;
    if (!server.start(params) || !server.wait_ready([] { return false; })) {
        std::cerr << "failed to start llama-server\n";
        return 1;
    }

    native.base_url = server.address();
    std::unique_ptr<agent_ctx, decltype(&agent_free)> ctx(agent_init(), agent_free);
    agent_native host(ctx.get(), native);
    auto tools = json::parse(host.tools_json());
    json config = {{"tools", tools}, {"ask_permission", true}};
    auto init = json{{"config", config}}.dump();
    int sess = host.push({AGENT_EV_INP_TYPE_SESS_NEW, 0, 0, init.c_str(), nullptr, 0});
    if (!params.system_prompt.empty()) {
        host.set_history(sess, json::array({{{"role", "system"}, {"content", params.system_prompt}}}).dump());
    }

    const bool color = params.use_color && tty_enable_ansi();
    const char * reset  = color ? "\033[0m"    : "";
    const char * dim    = color ? "\033[2m"    : "";
    const char * green  = color ? "\033[1;32m" : "";
    const char * cyan   = color ? "\033[1;36m" : "";
    const char * yellow = color ? "\033[1;33m" : "";
    const char * red    = color ? "\033[1;31m" : "";

    std::cout << dim << "Connected to " << native.base_url << " (/exit to quit)" << reset << '\n';
    std::cout << cyan << "available tools: " << reset;
    for (size_t i = 0; i < tools.size(); ++i) {
        std::cout << (i ? ", " : "") << tools[i]["definition"]["function"]["name"].get<std::string>();
    }
    std::cout << "\n\n";
    std::string line = params.prompt;
    while (server.alive()) {
        if (line.empty()) {
            std::cout << green << "> " << reset;
            if (!std::getline(std::cin, line)) {
                break;
            }
        }
        if (line == "/exit") {
            break;
        }
        if (line.empty()) {
            continue;
        }
        json input = {{"message", {{"role", "user"}, {"content", line}}}};
        host.push({AGENT_EV_INP_TYPE_INBOX_ADD, sess, 0, input.dump().c_str(), nullptr, 0});
        std::cout << '\n';
        bool thinking = false;
        bool speaking = false;
        host.run([&](const agent_ev_out & out) {
            if (out.type == AGENT_EV_OUT_TYPE_REASONING && params.enable_reasoning != 0) {
                if (!thinking) {
                    std::cout << dim << "<think>\n";
                    thinking = true;
                }
                std::cout.write(out.raw, out.n_raw).flush();
            }
            if (thinking && (out.type == AGENT_EV_OUT_TYPE_TEXT || out.type == AGENT_EV_OUT_TYPE_MESSAGE ||
                             out.type == AGENT_EV_OUT_TYPE_ERROR)) {
                std::cout << "\n</think>" << reset << "\n\n";
                thinking = false;
            }
            if (out.type == AGENT_EV_OUT_TYPE_TEXT) {
                speaking = true;
                std::cout.write(out.raw, out.n_raw).flush();
            } else if (out.type == AGENT_EV_OUT_TYPE_MESSAGE && speaking) {
                std::cout << "\n\n";
                speaking = false;
            } else if (out.type == AGENT_EV_OUT_TYPE_TOOL_CALL) {
                auto fn = json::parse(out.json).at("tool_call").at("function");
                auto raw = fn.at("arguments").get<std::string>();
                auto args = json::parse(raw.empty() ? "{}" : raw, nullptr, false);
                std::cout << cyan << "tool: " << fn.at("name").get<std::string>() << reset << '\n'
                          << (args.is_discarded() ? json(raw).dump() : args.dump(2)) << "\n\n" << std::flush;
            } else if (out.type == AGENT_EV_OUT_TYPE_UI_REQ) {
                std::cout << yellow << "Allow this call? [y/N] " << reset;
                std::string answer;
                bool allow = std::getline(std::cin, answer) && answer == "y";
                std::cout << '\n';
                json reply = {{"outcome", "selected"}, {"option_id", allow ? "allow_once" : "reject_once"}};
                host.push({AGENT_EV_INP_TYPE_UI_ANSWER, sess, out.id, reply.dump().c_str(), nullptr, 0});
            } else if (out.type == AGENT_EV_OUT_TYPE_ERROR || out.type == AGENT_EV_OUT_TYPE_INP_ERROR) {
                std::cerr << red << out.json << reset << "\n\n";
            }
        });
        if (speaking) {
            std::cout << "\n\n";
        }
        if (params.single_turn) {
            break;
        }
        line.clear();
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
