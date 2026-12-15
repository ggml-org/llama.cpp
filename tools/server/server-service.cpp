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

std::filesystem::path server_service_dir() {
    return fs_get_config_directory();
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
    common_file_lock probe(server_service_mutex_path().string());
    return !probe.acquire([]() { return false; });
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
        lock.host  = json_value(data, "host",  std::string());
        lock.port  = json_value(data, "port",  0);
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
    std::error_code ec;
    common_create_directories(server_service_dir(), ec);
    json data = {
        {"pid",   pid},
        {"host",  host},
        {"port",  port},
        {"sock",  sock},
        {"build", build},
        {"args",  args},
    };
    fs_write_atomic(server_service_lock_path(), data.dump(2));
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

void server_service_stream_stop::stop() {
    std::lock_guard<std::mutex> lk(mutex);
    stopped = true;
    if (fn) {
        fn();
    }
}

void server_service_stream(const std::string & sock, const std::string & path, const std::map<std::string, std::string> & params,
                           const std::function<void(const char *, size_t)> & on_data, server_service_stream_stop * stop) {
    httplib::Client cli(sock);
    if (stop != nullptr) {
        std::lock_guard<std::mutex> lk(stop->mutex);
        if (stop->stopped) {
            return;
        }
        stop->fn = [&cli]() { cli.stop(); };
    }
    struct stop_reset {
        server_service_stream_stop * stop;
        ~stop_reset() {
            if (stop != nullptr) {
                std::lock_guard<std::mutex> lk(stop->mutex);
                stop->fn = nullptr;
            }
        }
    } reset{stop};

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
    if (stop != nullptr) {
        std::lock_guard<std::mutex> lk(stop->mutex);
        if (stop->stopped) {
            return;
        }
    }
    if (!res) {
        throw std::runtime_error("cannot reach the service at " + sock + ": " + httplib::to_string(res.error()));
    }
    if (status != 200) {
        throw std::runtime_error("status " + std::to_string(status) + ": " + error_body);
    }
}

int64_t server_service_file_time(const std::string & path) {
    std::error_code ec;
    const auto t = std::filesystem::last_write_time(std::filesystem::u8path(path), ec);
    return ec ? 0 : (int64_t) t.time_since_epoch().count();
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

static void server_service_lease_end(const std::shared_ptr<server_service_leases> & leases, server_models & models,
                                     const std::string & name, bool auto_stop, const std::function<void()> & stop_server) {
    bool last_of_model = false;
    bool last          = false;
    {
        std::lock_guard<std::mutex> lk(leases->mutex);
        last_of_model = --leases->per_model[name] == 0;
        if (last_of_model) {
            leases->per_model.erase(name);
            leases->releasing.insert(name);
        }
        last = --leases->total == 0;
    }
    // unloading waits for the child, so it runs off the HTTP thread
    std::thread([leases, &models, name, last_of_model, last, auto_stop, stop_server]() {
        auto active = [](const server_model_meta & m) {
            return m.is_running() || m.status == SERVER_MODEL_STATUS_DOWNLOADING;
        };
        if (last_of_model) {
            auto meta = models.get_meta(name);
            if (meta.has_value() && active(*meta)) {
                SRV_INF("no terminal holds model name=%s anymore, unloading it\n", name.c_str());
                const int port = meta->port;
                models.unload(name);
                models.wait(name, [&](const server_model_meta & m) { return !active(m) || m.port != port; });
            }
            std::lock_guard<std::mutex> lk(leases->mutex);
            leases->releasing.erase(name);
        }
        if (!last || !auto_stop) {
            return;
        }
        {
            std::lock_guard<std::mutex> lk(leases->mutex);
            if (leases->total > 0 || leases->spawning > 0) {
                return; // a terminal came back meanwhile
            }
        }
        for (const auto & m : models.get_all_meta()) {
            if (m.is_spawned() && active(m)) {
                return; // spawned by a terminal that did not follow its logs yet
            }
        }
        SRV_INF("%s", "no terminal is left, stopping the service started by llama serve\n");
        stop_server();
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
    host = params.hostnames.empty() ? "" : params.hostnames[0];

    const char * auto_env = std::getenv("LLAMA_SERVICE_AUTO");
    auto_stop = auto_env != nullptr && std::string(auto_env) == "1";

    // the binary as it was when the service started, so 'llama serve' can tell that an update replaced it
    try {
        exe      = get_server_exec_path().string();
        exe_time = server_service_file_time(exe);
    } catch (const std::exception &) {
        // the status reports no binary
    }

    // httplib reports a socket path that does not fit in sockaddr_un as a failed bind
    if (sock.size() > sizeof(sockaddr_un::sun_path)) {
        SRV_ERR("service socket path is %zu bytes, the limit is %zu: %s\n", sock.size(), sizeof(sockaddr_un::sun_path), sock.c_str());
        return false;
    }

    // the mutex makes this process the only service of the config directory before anything binds
    mutex = std::make_unique<common_file_lock>(server_service_mutex_path().string());
    if (!mutex->acquire([]() { return false; })) {
        auto lock = server_service_lock::read();
        SRV_ERR("a service is already running with pid %d\n", lock.has_value() ? lock->pid : 0);
        return false;
    }
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(sock), ec); // left by a service that died

    params_service = params;
    params_service.hostnames = { sock };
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

    this->get_status = [this, &models, &models_routes](const server_http_req &) {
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
            {"auto_stop", auto_stop},
            {"exe",       exe},
            {"exe_time",  exe_time},
        });
        return res;
    };

    this->post_spawn = [this, &models](const server_http_req & req) {
        auto res = std::make_unique<server_http_res>();

        // keeps a service started by 'llama serve' up until the terminal follows the model, see server_service_lease_end()
        struct spawning_guard {
            std::shared_ptr<server_service_leases> leases;
            explicit spawning_guard(std::shared_ptr<server_service_leases> l) : leases(std::move(l)) {
                std::lock_guard<std::mutex> lk(leases->mutex);
                leases->spawning++;
            }
            ~spawning_guard() {
                std::lock_guard<std::mutex> lk(leases->mutex);
                leases->spawning--;
            }
        } guard(leases);
        json body = json::parse(req.body);

        server_models::spawn_options opts;
        opts.args    = json_value(body, "args",    std::vector<std::string>());
        opts.cwd     = json_value(body, "cwd",     std::string());
        opts.name    = json_value(body, "name",    std::string());
        opts.replace = json_value(body, "replace", false);
        opts.attach  = json_value(body, "attach",  false);
        if (body.contains("env")) {
            for (const auto & [key, value] : body.at("env").items()) {
                if (!value.is_string()) {
                    throw std::invalid_argument("env values must be strings");
                }
                opts.env[key] = value.get<std::string>();
            }
        }

        bool attached = false;
        std::string name = models.spawn(opts, &attached);
        if (attached) {
            bool releasing = false;
            {
                std::lock_guard<std::mutex> lk(leases->mutex);
                releasing = leases->releasing.count(name) > 0;
            }
            if (releasing) {
                // its last terminal just left: start it again once it is gone
                models.wait(name, [](const server_model_meta & m) {
                    return !m.is_running() && m.status != SERVER_MODEL_STATUS_DOWNLOADING;
                });
                opts.attach = false;
                attached    = false;
                name        = models.spawn(opts);
            }
        }
        res_ok(res, {{"model", name}, {"attached", attached}});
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

    this->get_logs = [this, &models, &models_routes, stop_server](const server_http_req & req) {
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
                leases->total++;
            }
            held = std::make_shared<server_service_lease>();
            held->on_end = [leases = leases, &models, model_name, auto_stop = auto_stop, stop_server]() {
                server_service_lease_end(leases, models, model_name, auto_stop, stop_server);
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
    if (!ctx->start()) {
        SRV_ERR("%s", "failed to start the service socket\n");
        return false;
    }
    ctx->is_ready.store(true);
    return true;
}

void server_service::stop() {
    ctx->stop();
}

void server_service::write_lock(int port, int argc, char ** argv) {
    server_service_lock lock;
    lock.pid   = server_service_current_pid();
    lock.host  = host;
    lock.port  = port;
    lock.sock  = sock;
    lock.build = llama_build_info();
    for (int i = 1; i < argc; i++) {
        lock.args.push_back(argv[i]);
    }
    lock.write();
    SRV_INF("service listening on unix://%s\n", sock.c_str());
}

void server_service::shutdown() {
    ctx->stop();
    ctx->join();
    std::error_code ec;
    std::filesystem::remove(std::filesystem::u8path(sock), ec);
    server_service_lock::remove();
}
