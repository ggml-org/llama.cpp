#include "server-service.h"
#include "server-common.h"
#include "server-models.h"

#include "build-info.h"
#include "common.h"
#include "log.h"

#include <cpp-httplib/httplib.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <thread>

#if defined(_WIN32)
#include <windows.h>
#else
#include <signal.h>
#include <unistd.h>
#endif

// server_service_running() holds the mutex for an instant, only a service still holds it after the retries
static bool acquire_service_mutex(common_file_lock & mutex) {
    int n_retries = 2;
    return mutex.acquire([&]() { return n_retries-- > 0; });
}

// true only when an existing lock file is held by another process (errors return false)
static bool is_service_mutex_held(const std::filesystem::path & lock_path) {
    std::error_code ec;
    if (!std::filesystem::exists(lock_path, ec)) {
        return false;
    }
    common_file_lock probe(lock_path.string());
    for (int i = 0; i <= 2; i++) {
        switch (probe.try_lock()) {
            case common_file_lock::status::acquired:
            case common_file_lock::status::error:
                return false;
            case common_file_lock::status::busy:
                if (i == 2) {
                    return true;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                break;
        }
    }
    return false;
}

static std::optional<std::filesystem::path> legacy_service_dir() {
    if (!common_get_env("LLAMA_HOME").empty()) {
        return std::nullopt;
    }
    try {
        const auto legacy = fs_get_legacy_config_directory();
        if (is_service_mutex_held(legacy / "service.lock")) {
            return legacy;
        }
    } catch (const std::exception &) {
        // ignore missing $HOME / %APPDATA% and fall through to fs_get_data_directory()
    }
    return std::nullopt;
}

static void create_private_dir(const std::filesystem::path & dir) {
    std::error_code ec;
    const bool existed = std::filesystem::exists(dir, ec);
    ec.clear();
    common_create_directories(dir, ec);
#if !defined(_WIN32)
    if (!existed && !ec) {
        std::filesystem::permissions(dir, std::filesystem::perms::owner_all, std::filesystem::perm_options::replace, ec);
    }
#else
    (void) existed;
#endif
}

std::filesystem::path server_service_dir() {
    // a service of an older build keeps its files in the old config directory until it stops
    if (auto legacy = legacy_service_dir()) {
        return *legacy;
    }
    return fs_get_data_directory();
}

void server_service_create_dir() {
    create_private_dir(server_service_dir());
}

std::filesystem::path server_service_lock_path() {
    return server_service_dir() / "service.json";
}

std::filesystem::path server_service_mutex_path() {
    return server_service_dir() / "service.lock";
}

std::filesystem::path server_service_default_sock() {
    return server_service_dir() / "service.sock";
}

std::filesystem::path server_service_log_path() {
    return server_service_dir() / "service.log";
}

int server_service_current_pid() {
#if defined(_WIN32)
    return (int) GetCurrentProcessId();
#else
    return (int) getpid();
#endif
}

bool server_service_running() {
    if (legacy_service_dir().has_value()) {
        return true;
    }
    return is_service_mutex_held(fs_get_data_directory() / "service.lock");
}

void server_service_pid_kill(int pid) {
    if (pid <= 0) {
        return;
    }
#if defined(_WIN32)
    HANDLE h = OpenProcess(PROCESS_TERMINATE, FALSE, (DWORD) pid);
    if (h != nullptr) {
        TerminateProcess(h, 1);
        CloseHandle(h);
    }
#else
    kill((pid_t) pid, SIGKILL);
#endif
}

std::optional<server_service_lock> server_service_lock::read() {
    std::ifstream in(server_service_lock_path());
    if (!in) {
        return std::nullopt;
    }
    std::string raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    try {
        json data = json::parse(raw);
        server_service_lock lock;
        lock.pid   = json_value(data, "pid",   0);
        lock.port  = json_value(data, "port",  0);
        lock.url   = json_value(data, "url",   std::string());
        lock.sock  = json_value(data, "sock",  std::string());
        lock.build = json_value(data, "build", std::string());
        lock.args  = json_value(data, "args",  std::vector<std::string>());
        return lock;
    } catch (const std::exception & e) {
        LOG_WRN("failed to read the service lock file: %s\n", e.what());
        return std::nullopt;
    }
}

void server_service_lock::write() const {
    server_service_create_dir();
    json data = {
        {"pid",   pid},
        {"port",  port},
        {"url",   url},
        {"sock",  sock},
        {"build", build},
        {"args",  args},
    };
    // the args can hold an API key
    fs_write_atomic(server_service_lock_path(), data.dump(2), /* owner_only */ true);
}

void server_service_lock::remove(bool force) {
    if (!force) {
        auto lock = read();
        if (!lock.has_value() || lock->pid != server_service_current_pid()) {
            return;
        }
    }
    std::error_code ec;
    std::filesystem::remove(server_service_lock_path(), ec);
}

server_service_response server_service_request(const std::string & sock, const std::string & method, const std::string & path, const std::string & body) {
    httplib::Client cli(sock);
    cli.set_address_family(AF_UNIX);
    cli.set_connection_timeout(2, 0);
    cli.set_read_timeout(30, 0);

    httplib::Result res;
    if (method == "GET") {
        res = cli.Get(path);
    } else if (method == "POST") {
        res = cli.Post(path, body, "application/json");
    } else if (method == "DELETE") {
        res = cli.Delete(path);
    } else {
        throw std::invalid_argument("unsupported method: " + method);
    }
    if (!res) {
        throw std::runtime_error("cannot reach the service at " + sock + ": " + httplib::to_string(res.error()));
    }
    return { res->status, res->body };
}

void server_service_stream(const std::string & sock, const std::string & path, const std::map<std::string, std::string> & params,
                           const std::function<void(const char *, size_t)> & on_data) {
    httplib::Client cli(sock);
    cli.set_address_family(AF_UNIX);
    cli.set_connection_timeout(2, 0);
    // a followed stream is quiet while the model idles
    cli.set_read_timeout(std::chrono::hours(24));

    int status = 0;
    std::string error_body;
    auto res = cli.Get(path, httplib::Params(params.begin(), params.end()), httplib::Headers(),
        [&](const httplib::Response & r) {
            status = r.status;
            return true;
        },
        [&](const char * data, size_t len) {
            if (status == 200) {
                on_data(data, len);
            } else {
                error_body.append(data, len);
            }
            return true;
        });
    if (!res) {
        throw std::runtime_error("cannot reach the service at " + sock + ": " + httplib::to_string(res.error()));
    }
    if (status != 200) {
        throw std::runtime_error("status " + std::to_string(status) + ": " + error_body);
    }
}

//
// routes
//

// the end of a lease, see server_service_leases
struct server_service_lease {
    std::function<void()> on_end;
    ~server_service_lease() {
        on_end();
    }
};

static void server_service_lease_end(const std::shared_ptr<server_service_leases> & leases, server_models & models, const std::string & name) {
    {
        std::lock_guard<std::mutex> lk(leases->mutex);
        if (--leases->per_model[name] > 0) {
            return; // another terminal still holds it
        }
        leases->per_model.erase(name);
    }
    // unloading waits for the child, so it runs off the HTTP thread
    std::thread([&models, name]() {
        auto active = [](const server_model_meta & m) {
            return m.is_running() || m.status == SERVER_MODEL_STATUS_DOWNLOADING;
        };
        auto meta = models.get_meta(name);
        if (meta.has_value() && active(*meta)) {
            SRV_INF("no terminal holds model name=%s anymore, unloading it\n", name.c_str());
            const int port = meta->port;
            models.unload(name);
            models.wait(name, [&](const server_model_meta & m) { return !active(m) || m.port != port; });
        }
    }).detach();
}

static void res_ok(std::unique_ptr<server_http_res> & res, const json & response_data) {
    res->status = 200;
    res->data = safe_json_to_str(response_data);
}

static void res_err(std::unique_ptr<server_http_res> & res, const json & error_data) {
    res->status = json_value(error_data, "code", 500);
    res->data = safe_json_to_str({{ "error", error_data }});
}

bool server_service::init(const common_params & params,
                          server_models_routes & models_routes,
                          const std::function<void(server_http_context &)> & register_routes,
                          const wrap_t & wrap,
                          std::function<void()> stop_server) {
    sock = params.service_sock;

    // httplib reports a socket path that does not fit in sockaddr_un as a failed bind
    if (sock.size() > sizeof(sockaddr_un::sun_path)) {
        SRV_ERR("service socket path is %zu bytes, the limit is %zu: %s\n", sock.size(), sizeof(sockaddr_un::sun_path), sock.c_str());
        return false;
    }

    // the mutex makes this process the only service of the data directory before anything binds
    if (legacy_service_dir().has_value()) {
        auto lock = server_service_lock::read();
        SRV_ERR("a service is already running with pid %d\n", lock.has_value() ? lock->pid : 0);
        return false;
    }
    const auto dir = fs_get_data_directory();
    create_private_dir(dir);
    mutex = std::make_unique<common_file_lock>((dir / "service.lock").string());
    if (!acquire_service_mutex(*mutex)) {
        auto lock = server_service_lock::read();
        SRV_ERR("a service is already running with pid %d\n", lock.has_value() ? lock->pid : 0);
        return false;
    }
    std::error_code ec;
    std::filesystem::remove(sock, ec); // left by a service that died

    params_service = params;
    params_service.hostnames = { sock };
    params_service.api_prefix.clear();
    params_service.api_keys.clear();
    params_service.ssl_file_key.clear();
    params_service.ssl_file_cert.clear();
    params_service.n_threads_http = 4;
    ctx.emplace();
    if (!ctx->init(params_service)) {
        SRV_ERR("%s", "failed to initialize the service socket\n");
        return false;
    }

    server_models & models = models_routes.models;

    this->get_status = [&models, &models_routes](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        json running = json::array();
        for (const auto & meta : models.get_all_meta()) {
            if (meta.is_running()) {
                running.push_back(meta.name);
            }
        }
        res_ok(res, {
            {"pid",     server_service_current_pid()},
            {"host",    models_routes.params.hostnames[0]},
            {"port",    models_routes.params.port},
            {"sock",    models_routes.params.service_sock},
            {"build",   std::string(llama_build_info())},
            {"running", running},
            {"agent_enabled", models_routes.params.server_agent},
            {"check_router_options", true},
            {"check_api_key_env", true},
        });
        return res;
    };

    this->post_spawn = [&models](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        json body = json::parse(req.body);

        server_models::spawn_options opts;
        opts.args    = json_value(body, "args",    std::vector<std::string>());
        opts.cwd     = json_value(body, "cwd",     std::string());
        opts.name    = json_value(body, "name",    std::string());
        opts.replace = json_value(body, "replace", false);
        opts.check_router_options = json_value(body, "check_router_options", false);
        if (body.contains("env")) {
            for (const auto & [key, value] : body.at("env").items()) {
                if (!value.is_string()) {
                    throw std::invalid_argument("env values must be strings");
                }
                opts.env[key] = value.get<std::string>();
            }
        }

        std::string name = models.spawn(opts);
        res_ok(res, {{"model", name}});
        return res;
    };

    this->post_stop = [stop_server](const server_http_req &) {
        auto res = std::make_unique<server_http_res>();
        // the answer goes out before the listener stops
        std::thread([stop_server]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(200));
            stop_server();
        }).detach();
        res_ok(res, {{"success", true}});
        return res;
    };

    this->get_logs = [this, &models, &models_routes](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();
        std::string name = req.get_param("model");
        if (name.empty()) {
            res_err(res, format_error_response("model is missing from the request", ERROR_TYPE_INVALID_REQUEST));
            return res;
        }
        auto meta = models.get_meta(name);
        if (!meta.has_value()) {
            res_err(res, format_error_response("model is not found", ERROR_TYPE_NOT_FOUND));
            return res;
        }
        auto ring = models.get_log_ring(meta->name);
        if (ring == nullptr) {
            res_err(res, format_error_response("model has not been started", ERROR_TYPE_NOT_FOUND));
            return res;
        }
        const bool follow = req.get_param("follow") == "1" || req.get_param("follow") == "true";
        const bool lease  = follow && (req.get_param("lease") == "1" || req.get_param("lease") == "true");

        std::shared_ptr<server_service_lease> held;
        if (lease) {
            const std::string model_name = meta->name;
            {
                std::lock_guard<std::mutex> lk(leases->mutex);
                leases->per_model[model_name]++;
            }
            held = std::make_shared<server_service_lease>();
            held->on_end = [leases = leases, &models, model_name]() {
                server_service_lease_end(leases, models, model_name);
            };
        }

        res->status       = 200;
        res->content_type = "text/plain; charset=utf-8";
        auto seq = std::make_shared<uint64_t>(0);
        res->next = [ring, seq, follow, held, &req, &models_routes](std::string & output) -> bool {
            output.clear();
            while (true) {
                std::vector<std::string> lines;
                const bool more = ring->read(*seq, lines, 200);
                for (const auto & line : lines) {
                    output += line;
                }
                if (!output.empty()) {
                    return true;
                }
                if (!more || !follow || req.should_stop() || models_routes.stopping.load(std::memory_order_relaxed)) {
                    return false;
                }
            }
        };
        return res;
    };

    register_routes(*ctx);
    ctx->get ("/service/status", wrap(get_status));
    ctx->post("/service/spawn",  wrap(post_spawn));
    ctx->post("/service/stop",   wrap(post_stop));
    ctx->get ("/service/logs",   wrap(get_logs));
    return true;
}

bool server_service::start() {
    if (!ctx->start(true)) {
        SRV_ERR("%s", "failed to start the service socket\n");
        return false;
    }
    ctx->is_ready.store(true);
    return true;
}

void server_service::stop() {
    ctx->stop();
}

void server_service::write_lock(const server_http_context & ctx_http, int argc, char ** argv) {
    server_service_lock lock;
    lock.pid   = server_service_current_pid();
    lock.port  = ctx_http.port;
    for (const auto & address : ctx_http.listening_addresses) {
        if (!string_starts_with(address, "unix://")) {
            lock.url = address;
            break;
        }
    }
    lock.sock  = sock;
    lock.build = llama_build_info();
    for (int i = 1; i < argc; i++) {
        if (std::string(argv[i]) == "--agent-key") {
            ++i;
            continue;
        }
        if (std::string(argv[i]).compare(0, 12, "--agent-key=") == 0) {
            continue;
        }
        lock.args.push_back(argv[i]);
    }
    lock.write();
    SRV_INF("service listening on unix://%s\n", sock.c_str());
}

void server_service::shutdown() {
    ctx->stop();
    ctx->join();
    std::error_code ec;
    std::filesystem::remove(sock, ec);
    server_service_lock::remove();
}
