#include "agent-native-sessions.h"
#include "arg.h"
#include "common.h"
#include "cli-server.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

using json = nlohmann::json;

int main(int argc, char ** argv) try {
    agent_native_params native;
    native.tools = {"all"};
    std::string directory = (fs_get_config_directory() / "sessions").string();
    std::string sess;
    int count = 1;
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") {
            std::cout << "agent-demo: --tools-runtime <docker:image|podman:image|docker-container:id|podman-container:id|ssh:target>\n"
                      << "            --mcp-servers-config <file> --mcp-servers-json <json>\n"
                      << "            --sessions-dir <path> --resume <id>\n";
        }
        if (arg == "--tools-runtime" || arg == "--mcp-servers-config" || arg == "--mcp-servers-json" ||
            arg == "--sessions-dir" || arg == "--resume") {
            if (++i == argc) {
                throw std::invalid_argument("missing value for " + arg);
            }
            if (arg == "--sessions-dir") {
                directory = argv[i];
            } else if (arg == "--resume") {
                sess = argv[i];
            } else if (arg == "--tools-runtime") {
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
    agent_native_sessions sessions(native, directory);
    auto peer = sessions.connect();
    if (sess.empty()) {
        sess = sessions.request(*peer, "session.create", {{"system", params.system_prompt}}).at("id");
    }
    auto tools = sessions.request(*peer, "session.tools", {{"session", sess}});
    sessions.request(*peer, "session.subscribe", {{"session", sess}});

    const bool color = params.use_color && tty_enable_ansi();
    const char * reset  = color ? "\033[0m"    : "";
    const char * dim    = color ? "\033[2m"    : "";
    const char * green  = color ? "\033[1;32m" : "";
    const char * cyan   = color ? "\033[1;36m" : "";
    const char * yellow = color ? "\033[1;33m" : "";
    const char * red    = color ? "\033[1;31m" : "";

    std::cout << dim << "Connected to " << native.base_url << " (/exit to quit)" << reset << '\n';
    std::cout << dim << "Session: " << sess << reset << '\n';
    std::cout << cyan << "available tools: " << reset;
    for (size_t i = 0; i < tools.size(); ++i) {
        std::cout << (i ? ", " : "") << tools[i]["definition"]["function"]["name"].get<std::string>();
    }
    std::cout << "\n\n";
    json msg;
    while (sessions.receive(*peer, msg)) {
        auto & event = msg.at("params");
        if (event.value("type", "") == "snapshot") {
            break;
        }
        if (event.value("type", "") == "message") {
            auto & m = event.at("data").at("message");
            if (m.at("content").is_string() && (m.at("role") == "user" || m.at("role") == "assistant")) {
                std::cout << (m.at("role") == "user" ? "> " : "") << m.at("content").get<std::string>() << "\n\n";
            }
        }
    }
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
        sessions.request(*peer, "session.send", {{"session", sess}, {"content", line}});
        std::cout << '\n';
        bool thinking = false;
        bool speaking = false;
        while (sessions.receive(*peer, msg)) {
            if (msg.at("method") != "session.event") {
                continue;
            }
            auto & event = msg.at("params");
            auto type = event.at("type").get<std::string>();
            auto & data = event.at("data");
            if (type == "reasoning" && params.enable_reasoning != 0) {
                if (!thinking) {
                    std::cout << dim << "<think>\n";
                    thinking = true;
                }
                std::cout << data.at("delta").get<std::string>() << std::flush;
            }
            if (thinking && (type == "text" || type == "message" || type == "error" || type == "done")) {
                std::cout << "\n</think>" << reset << "\n\n";
                thinking = false;
            }
            if (type == "text") {
                speaking = true;
                std::cout << data.at("delta").get<std::string>() << std::flush;
            } else if (type == "message" && speaking) {
                std::cout << "\n\n";
                speaking = false;
            } else if (type == "tool_call") {
                auto fn = data.at("tool_call").at("function");
                auto raw = fn.at("arguments").get<std::string>();
                auto args = json::parse(raw.empty() ? "{}" : raw, nullptr, false);
                std::cout << cyan << "tool: " << fn.at("name").get<std::string>() << reset << '\n'
                          << (args.is_discarded() ? json(raw).dump() : args.dump(2)) << "\n\n" << std::flush;
            } else if (type == "permission") {
                std::cout << yellow << "Allow this call? [y/N] " << reset;
                std::string answer;
                bool allow = std::getline(std::cin, answer) && answer == "y";
                std::cout << '\n';
                sessions.request(*peer, "session.permission", {{"session", sess}, {"id", data.at("id")}, {"option", allow ? "allow_once" : "reject_once"}});
            } else if (type == "error" || type == "input_error") {
                std::cerr << red << data.dump() << reset << "\n\n";
                break;
            } else if (type == "done") {
                break;
            }
        }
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
