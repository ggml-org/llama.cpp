#include "server-common.h"
#include "server-models.h"
#include "server-service.h"

#include "arg.h"
#include "common.h"
#include "download.h"
#include "preset.h"
#include "subproc.h"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <unistd.h>
#endif

int llama_server(int argc, char ** argv);
int llama_service(int argc, char ** argv);
int llama_serve(int argc, char ** argv);
int llama_agent(int argc, char ** argv);

static void print_usage() {
    printf(
        "Usage: llama service <command> [server options]\n"
        "\n"
        "Commands:\n"
        "  start    Start the service in the background\n"
        "  stop     Stop the service and every model it runs\n"
        "  restart  Stop the service, then start it again with the same options\n"
        "  status   Show whether the service is running\n"
        "  run      Run the service in the foreground\n"
        "\n"
        "Server options such as --port, --host or --models-max are passed to the server.\n");
}

static bool has_arg(const std::vector<std::string> & args, const std::string & name) {
    for (const auto & a : args) {
        if (a == name) {
            return true;
        }
    }
    return false;
}

// the server options of args, nullopt when they do not parse
static std::optional<common_preset> parse_server_args(const std::vector<std::string> & args) {
    std::vector<std::string> argv_s = { "llama-server" };
    argv_s.insert(argv_s.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (auto & a : argv_s) {
        argv.push_back(a.data());
    }
    try {
        return common_preset_context(LLAMA_EXAMPLE_SERVER).load_from_args((int) argv.size(), argv.data());
    } catch (const std::exception &) {
        return std::nullopt;
    }
}

// with_hf = false leaves -hf to the server, as a preset repo makes a router
static bool has_model_args(const std::vector<std::string> & args, bool with_hf) {
    auto parsed = parse_server_args(args);
    if (!parsed.has_value()) {
        return false; // the server reports the bad args
    }
    const common_preset & preset = *parsed;
    std::vector<const char *> keys = { "LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_DOCKER_REPO" };
    if (with_hf) {
        keys.push_back("LLAMA_ARG_HF_REPO");
    }
    for (const char * key : keys) {
        std::string val;
        if (preset.get_option(key, val)) {
            return true;
        }
    }
    return false;
}

// the options that print something and exit
static bool has_print_args(const std::vector<std::string> & args) {
    auto preset = parse_server_args(args);
    if (!preset.has_value()) {
        return false;
    }
    for (const auto & [opt, value] : preset->options) {
        for (const std::string arg : opt.args) {
            if (arg == "--help" || arg == "--version" || arg == "--cache-list" || arg == "--completion-bash" || arg == "--list-devices") {
                return true;
            }
        }
    }
    return false;
}

// a model given only by env (LLAMA_ARG_HF_REPO=... llama serve) takes the same path as on the command line
static std::vector<std::string> with_env_model(std::vector<std::string> args) {
    auto preset = parse_server_args(args);
    if (!preset.has_value()) {
        return args;
    }
    common_preset_context ctx(LLAMA_EXAMPLE_SERVER);
    common_preset from_env;
    for (const char * key : { "LLAMA_ARG_MODEL", "LLAMA_ARG_MODEL_URL", "LLAMA_ARG_HF_REPO", "LLAMA_ARG_DOCKER_REPO" }) {
        std::string val;
        const char * env = std::getenv(key);
        if (env != nullptr && env[0] != '\0' && !preset->get_option(key, val)) {
            from_env.set_option(ctx, key, env);
        }
        // the args carry it now, a service started from this process must not see a model
#if defined(_WIN32)
        _putenv_s(key, "");
#else
        unsetenv(key);
#endif
    }
    const auto extra = from_env.to_args();
    args.insert(args.end(), extra.begin(), extra.end());
    return args;
}

// -hf naming a preset repo makes a router with the presets of the repo, as llama-server does
static bool is_preset_repo(const std::vector<std::string> & args) {
    auto preset = parse_server_args(args);
    if (!preset.has_value()) {
        return false;
    }
    common_params params;
    preset->apply_to_params(params, { "LLAMA_ARG_HF_REPO", "HF_TOKEN", "LLAMA_ARG_OFFLINE" });
    if (params.model.hf_repo.empty() || !common_download_split_repo_tag(params.model.hf_repo).second.empty()) {
        return false; // a tag names a model file
    }
    if (params.hf_token.empty()) {
        const char * token = std::getenv("HF_TOKEN");
        params.hf_token = token != nullptr ? token : "";
    }
    try {
        return common_models_handler_is_preset_repo(common_models_handler_init(params, LLAMA_EXAMPLE_SERVER));
    } catch (const std::exception &) {
        return false; // the spawn reports it
    }
}

static void set_env(const char * key, const char * value) {
#if defined(_WIN32)
    _putenv_s(key, value);
#else
    setenv(key, value, 1);
#endif
}

static int service_run(std::vector<std::string> args, bool detached) {
    if (detached) {
#if !defined(_WIN32)
        setsid(); // the terminal that started the service must not reach it
#endif
        server_service_create_dir();
        const std::string log = server_service_log_path().string();
        // the pipes of the process that started the service go away with it
        if (freopen(log.c_str(), "a", stdout) == nullptr || freopen(log.c_str(), "a", stderr) == nullptr) {
            return 1;
        }
        // the log is read while the service runs, and MSVC has no line buffering
        setvbuf(stdout, nullptr, _IONBF, 0);
        setvbuf(stderr, nullptr, _IONBF, 0);
    }

    if (!has_arg(args, "--service-sock")) {
        args.push_back("--service-sock");
        args.push_back(server_service_default_sock().string());
    }

    // the router re-invokes this binary as 'llama serve-child' for its children
    set_env("LLAMA_APP_CMD", "serve-child");

    std::vector<std::string> argv_s = { "llama-server" };
    argv_s.insert(argv_s.end(), args.begin(), args.end());
    std::vector<char *> argv;
    for (auto & a : argv_s) {
        argv.push_back(a.data());
    }
    return llama_server((int) argv.size(), argv.data());
}

static bool check_no_model_args(const std::vector<std::string> & args) {
    if (has_model_args(args, /* with_hf */ false)) {
        fprintf(stderr, "error: the service runs a router, remove the model options (-m, -mu, -dr) and spawn models through the service\n");
        return false;
    }
    return true;
}

// the lock of the service once it answers, nullopt when it does not in time or alive() turns false
static std::optional<server_service_lock> wait_service(const std::function<bool()> & alive, json * service_status = nullptr) {
    for (int i = 0; i < 300; i++) {
        auto lock = server_service_lock::read();
        if (lock.has_value()) {
            try {
                auto res = server_service_request(lock->sock, "GET", "/service/status");
                // a crashed service leaves its lock, and the next one answers before it writes its own
                const json status = json::parse(res.body);
                if (res.status == 200 && json_value(status, "pid", 0) == lock->pid) {
                    if (service_status) {
                        *service_status = status;
                    }
                    return lock;
                }
            } catch (const std::exception &) {
                // not listening yet
            }
        }
        if (!alive()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return std::nullopt;
}

static int service_start(const std::vector<std::string> & args) {
    if (!check_no_model_args(args)) {
        return 1;
    }

    if (server_service_running()) {
        if (auto lock = wait_service(server_service_running)) {
            printf("service is already running (pid %d) at %s\n", lock->pid, lock->url.c_str());
            return 0;
        }
    }

    std::string exe;
    try {
        exe = get_server_exec_path().string();
    } catch (const std::exception & e) {
        fprintf(stderr, "error: cannot find the llama binary: %s\n", e.what());
        return 1;
    }

    // the part of the log written by this start, to explain a failure
    std::error_code ec;
    const auto log_offset = std::filesystem::file_size(server_service_log_path(), ec);

    std::vector<std::string> cmd = { exe, "service", "run", "--detached" };
    cmd.insert(cmd.end(), args.begin(), args.end());

    common_subproc proc;
    if (!proc.create(cmd, subprocess_option_no_window | subprocess_option_inherit_environment)) {
        fprintf(stderr, "error: failed to start the service\n");
        return 1;
    }

    // when another start wins the race, this process exits and the other service is the one to wait for
    if (auto lock = wait_service([&]() { return proc.alive() || server_service_running(); })) {
        printf("service started (pid %d), listening on %s\n", lock->pid, lock->url.c_str());
        return 0;
    }
    std::ifstream log(server_service_log_path(), std::ios::binary);
    log.seekg(ec ? 0 : (std::streamoff) log_offset);
    for (std::string line; std::getline(log, line);) {
        const size_t pos = line.find("couldn't bind HTTP server socket");
        if (pos != std::string::npos) {
            fprintf(stderr, "error: the service cannot listen (%s), the port may be used by another server, use 'llama service start --port PORT' to pick another one\n",
                string_strip(line.substr(pos)).c_str());
            return 1;
        }
    }
    fprintf(stderr, "error: the service did not start, see %s\n", server_service_log_path().string().c_str());
    return 1;
}

static int service_stop() {
    auto lock = server_service_lock::read();
    if (!lock.has_value() || !server_service_running()) {
        printf("service is not running\n");
        server_service_lock::remove(/* force */ true);
        return 0;
    }

    try {
        server_service_request(lock->sock, "POST", "/service/stop", "{}");
    } catch (const std::exception & e) {
        fprintf(stderr, "warning: %s\n", e.what());
    }

    for (int i = 0; i < 300 && server_service_running(); i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    if (server_service_running()) {
        fprintf(stderr, "service did not stop in time, killing pid %d\n", lock->pid);
        server_service_pid_kill(lock->pid);
    }
    server_service_lock::remove(/* force */ true);
    printf("service stopped\n");
    return 0;
}

static int service_status() {
    auto lock = server_service_lock::read();
    if (!lock.has_value() || !server_service_running()) {
        printf("service is not running\n");
        return 1;
    }
    try {
        auto res = server_service_request(lock->sock, "GET", "/service/status");
        if (res.status != 200) {
            throw std::runtime_error("status " + std::to_string(res.status));
        }
        json status = json::parse(res.body);
        printf("service is running (pid %d)\n", json_value(status, "pid", lock->pid));
        printf("  address: %s\n", lock->url.c_str());
        printf("  socket:  %s\n", lock->sock.c_str());
        printf("  build:   %s\n", json_value(status, "build", std::string()).c_str());
        const auto running = json_value(status, "running", std::vector<std::string>());
        printf("  running: %s\n", running.empty() ? "none" : string_join(running, ", ").c_str());
    } catch (const std::exception & e) {
        printf("service (pid %d) is not responding: %s\n", lock->pid, e.what());
        return 1;
    }
    return 0;
}

int llama_agent(int argc, char ** argv) {
    const std::string arg = argc > 1 ? argv[1] : "";
    const bool reset = arg == "--reset";
    if (argc > 1 && (argc != 2 || !reset)) {
        const bool help = argc == 2 && (arg == "--help" || arg == "-h");
        fprintf(help ? stdout : stderr,
                "Usage: llama agent [--reset]\n\n"
                "Start or reuse the llama service and print a single-use pairing link.\n"
                "  --reset  Revoke all paired browsers and pending links instead.\n");
        return help ? 0 : 1;
    }

    if (!server_service_running() && service_start({"--agent"}) != 0) {
        return 1;
    }
    auto lock = wait_service(server_service_running);
    if (!lock || (!reset && lock->url.empty())) {
        fprintf(stderr, "error: the llama service is not responding or has no HTTP address\n");
        return 1;
    }
    try {
        auto res = server_service_request(lock->sock, reset ? "DELETE" : "POST", "/service/agent");
        if (res.status == 404) {
            fprintf(stderr, "error: agent unavailable, restart the service with 'llama service restart --agent'\n");
            return 1;
        }
        if (res.status != 200) {
            fprintf(stderr, "error: agent request failed (HTTP %d)\n", res.status);
            return 1;
        }
        if (reset) {
            printf("Revoked all paired browsers and pending links. Run 'llama agent' to pair again.\n");
            return 0;
        }
        const auto data = json::parse(res.body);
        const std::string token = json_value(data, "token", std::string());
        const std::string url = json_value(data, "url", std::string());
        if (token.empty() || url.empty()) {
            fprintf(stderr, "error: no pairing code returned by the service\n");
            return 1;
        }
        printf("Agent pairing link (single use, expires in 5 minutes):\n%s#agent-pair=%s\n", url.c_str(), token.c_str());
        return 0;
    } catch (const std::exception & e) {
        fprintf(stderr, "error: cannot contact the agent: %s\n", e.what());
        return 1;
    }
}

int llama_service(int argc, char ** argv) {
    const std::string cmd = argc >= 2 ? argv[1] : "";
    std::vector<std::string> args;
    for (int i = 2; i < argc; i++) {
        args.push_back(argv[i]);
    }

    if (cmd == "start") {
        return service_start(args);
    }
    if (cmd == "stop") {
        return service_stop();
    }
    if (cmd == "restart") {
        const auto prev_dir = server_service_dir();
        auto lock = server_service_lock::read();
        if (args.empty() && lock.has_value()) {
            args = lock->args;
            // drop the old default --service-sock so a migrated service binds in the new data directory
            if (prev_dir != fs_get_data_directory()) {
                const std::string legacy_sock = (prev_dir / "service.sock").string();
                for (size_t i = 0; i < args.size();) {
                    if (args[i] == "--service-sock" && i + 1 < args.size() && args[i + 1] == legacy_sock) {
                        args.erase(args.begin() + i, args.begin() + i + 2);
                    } else if (args[i] == "--service-sock=" + legacy_sock) {
                        args.erase(args.begin() + i);
                    } else {
                        i++;
                    }
                }
            }
        }
        service_stop();
        return service_start(args);
    }
    if (cmd == "status") {
        return service_status();
    }
    if (cmd == "run") {
        bool detached = false;
        for (auto it = args.begin(); it != args.end();) {
            if (*it == "--detached") {
                detached = true;
                it = args.erase(it);
            } else {
                ++it;
            }
        }
        if (!check_no_model_args(args)) {
            return 1;
        }
        return service_run(args, detached);
    }

    print_usage();
    if (!cmd.empty() && cmd != "help" && cmd != "--help" && cmd != "-h") {
        fprintf(stderr, "error: unknown command '%s'\n", cmd.c_str());
        return 1;
    }
    return 0;
}

//
// llama serve: spawn the model through the service
//

static std::atomic<int> serve_interrupted{0};

static void serve_signal_handler(int) {
    serve_interrupted.store(1);
}

static int serve_through_service(const std::vector<std::string> & args) {
    // the router options go to the service, they apply to every model it runs
    const auto preset = parse_server_args(args);
    if (!preset) {
        fprintf(stderr, "error: cannot parse server options\n");
        return 1;
    }
    const common_preset wanted = server_models_router_options(*preset);
    if (!server_service_running()) {
        printf("no llama service is running, starting one\n");
        if (service_start(wanted.to_args()) != 0) {
            return 1;
        }
    }
    json status;
    auto lock = wait_service(server_service_running, &status);
    if (!lock.has_value()) {
        fprintf(stderr, "error: the llama service does not answer, see %s\n", server_service_log_path().string().c_str());
        return 1;
    }
    auto env = server_models_spawn_env();
    for (const char * key : { "LLAMA_API_KEY", "LLAMA_ARG_API_KEY_FILE" }) {
        const char * value = std::getenv(key);
        if (value && *value) {
            if (!json_value(status, "check_api_key_env", false)) {
                fprintf(stderr, "error: the running service cannot check %s, run 'llama service restart'\n", key);
                return 1;
            }
            env[key] = value;
        }
    }
    if (!wanted.options.empty() && !json_value(status, "check_router_options", false)) {
        fprintf(stderr, "error: the running service cannot check router options, run 'llama service restart'\n");
        return 1;
    }

    std::error_code ec;
    json body = {
        {"args", args},
        {"cwd",  std::filesystem::current_path(ec).string()},
        {"env",  env},
        {"check_router_options", true},
    };
    std::string name;
    try {
        auto res = server_service_request(lock->sock, "POST", "/service/spawn", body.dump());
        json data = json::parse(res.body);
        if (res.status != 200) {
            const std::string msg = data.contains("error") ? json_value(data.at("error"), "message", res.body) : res.body;
            fprintf(stderr, "error: %s\n", msg.c_str());
            return 1;
        }
        name = data.at("model").get<std::string>();
    } catch (const std::exception & e) {
        fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }

    printf("loading model %s in the llama service (router mode)\n", name.c_str());
    fflush(stdout);

    // the entry of the model in the router, empty when it is not listed
    auto model_entry = [&]() -> json {
        try {
            json data = json::parse(server_service_request(lock->sock, "GET", "/models").body);
            for (const auto & m : data.at("data")) {
                if (json_value(m, "id", std::string()) == name) {
                    return m;
                }
            }
        } catch (const std::exception &) {
        }
        return json();
    };

    // the download progress the router gets from the model, on one line in a terminal and every 10% otherwise
    const bool tty = common_is_tty(stdout);
    int last_percent = -1;
    auto print_progress = [&](const json & entry) {
        if (!entry.contains("progress")) {
            return;
        }
        size_t done  = 0;
        size_t total = 0;
        for (const auto & [url, p] : entry.at("progress").items()) {
            done  += json_value(p, "done",  (size_t) 0);
            total += json_value(p, "total", (size_t) 0);
        }
        if (total == 0) {
            return;
        }
        const int percent = (int) (100 * done / total);
        if (percent == last_percent || (!tty && percent / 10 == last_percent / 10 && percent != 100)) {
            return;
        }
        last_percent = percent;
        printf("%sdownloading: %3d%% (%zu / %zu MB)%s", tty ? "\r" : "", percent, done >> 20, total >> 20, tty && percent < 100 ? "" : "\n");
        fflush(stdout);
    };

#if defined(_WIN32)
    auto console_ctrl_handler = +[](DWORD ctrl_type) -> BOOL {
        return (ctrl_type == CTRL_C_EVENT || ctrl_type == CTRL_BREAK_EVENT) ? (serve_signal_handler(SIGINT), true) : false;
    };
    SetConsoleCtrlHandler(reinterpret_cast<PHANDLER_ROUTINE>(console_ctrl_handler), true);
#else
    std::signal(SIGINT,  serve_signal_handler);
    std::signal(SIGTERM, serve_signal_handler);
#endif

    // the log stream holds the model (lease=1) and ends when the model exits
    std::atomic<bool> done{false};
    std::string stream_error;
    std::thread th([&]() {
        try {
            server_service_stream(lock->sock, "/service/logs", {{"model", name}, {"follow", "1"}, {"lease", "1"}}, [](const char * data, size_t len) {
                fwrite(data, 1, len, stderr);
            });
        } catch (const std::exception & e) {
            stream_error = e.what();
        }
        done.store(true);
    });

    bool ready = false;
    for (int tick = 0; !done.load(); tick++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        json entry = (!ready && tick % 5 == 0) ? model_entry() : json();
        print_progress(entry);
        if (json_value(json_value(entry, "status", json()), "value", std::string()) == "loaded") {
            if (tty && last_percent >= 0 && last_percent < 100) {
                printf("\n");
            }
            ready = true;
            printf("model %s is ready on %s\n", name.c_str(), lock->url.c_str());
            if (json_value(status, "agent_enabled", false)) {
                printf("to pair a browser with the agent, run 'llama agent'\n");
            }
            printf("for the legacy behavior, use the llama-server command\n");
            printf("press Ctrl+C to release the model, the service keeps running ('llama service stop' stops it)\n");
            fflush(stdout);
        }
        if (serve_interrupted.load() > 0) {
            // exiting closes the stream, which ends the lease: the service unloads the model unless another terminal holds it
            fprintf(stderr, "\nreleasing model %s\n", name.c_str());
            fflush(stderr);
            std::_Exit(0);
        }
    }
    th.join();

    if (!stream_error.empty()) {
        fprintf(stderr, "error: %s\n", stream_error.c_str());
        return 1;
    }
    if (json_value(json_value(model_entry(), "status", json()), "evicted", false)) {
        fprintf(stderr, "model %s was unloaded to make room for another model, the next request to it starts it again\n", name.c_str());
        return 0;
    }
    if (!ready) {
        fprintf(stderr, "error: model %s failed to load, see its log above\n", name.c_str());
        return 1;
    }
    fprintf(stderr, "model %s exited\n", name.c_str());
    return 1;
}

int llama_serve(int argc, char ** argv) {
    std::vector<std::string> args;
    for (int i = 1; i < argc; i++) {
        args.push_back(argv[i]);
    }
    args = with_env_model(args);
    if (has_print_args(args) || !has_model_args(args, /* with_hf */ true) || is_preset_repo(args)) {
        return service_run(args, /* detached */ false);
    }
    return serve_through_service(args);
}
