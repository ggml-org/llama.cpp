#include "server-agent.h"
#include "server-common.h"
#include "server-http.h"
#include "agent-native-sessions.h"
#include "common.h"
#include "http.h"
#include "hash/hash.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

#ifdef _WIN32
#include <windows.h>
#include <bcrypt.h>
#endif

std::string server_agent_generate_key() {
    unsigned char bytes[32];
#ifdef _WIN32
    if (BCryptGenRandom(nullptr, bytes, sizeof(bytes), BCRYPT_USE_SYSTEM_PREFERRED_RNG) != 0) {
#else
    if (!std::ifstream("/dev/urandom", std::ios::binary).read(reinterpret_cast<char *>(bytes), sizeof(bytes))) {
#endif
        throw std::runtime_error("cannot get random bytes for agent authentication");
    }
    return hash_sha256_hex(bytes, sizeof(bytes));
}

bool server_agent_prepare(common_params & params) {
    const bool default_tools = params.server_tools.empty();
    if (params.server_tools.size() == 1 && params.server_tools.front() == "none") {
        params.server_tools.clear();
    }
    const bool local = !params.server_connect && std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & host) {
        return string_ends_with(host, ".sock") || host == "localhost" || host == "::1" || host == "[::1]" ||
               (string_starts_with(host, "127.") && host.find_first_not_of("0123456789.") == std::string::npos);
    });
    if (params.ui_mcp_proxy && !local && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        SRV_ERR("%s", "MCP proxy requires --api-key on a non-loopback address, or --allow-unauthenticated-tools on a trusted network\n");
        return false;
    }
    if (params.server_agent && params.agent_key.empty()) {
        params.agent_key = server_agent_generate_key();
    }
    if (params.server_agent && default_tools) {
        params.server_tools = {"all"};
    }
    if (params.ui_mcp_proxy && !params.cors_origins_explicit) {
        SRV_WRN("%s", "MCP proxy is enabled, using localhost as default CORS origin (change via --cors-origins)\n");
        params.cors_origins = "localhost";
    }
    return true;
}

namespace {

using message = agent_native_sessions::json;
using namespace std::chrono;

bool matches(const std::string & a, const std::string & b) {
    if (a.size() != b.size()) {
        return false;
    }
    volatile unsigned diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff = diff | (a[i] ^ b[i]);
    }
    return diff == 0;
}

std::string header_value(const server_http_req & req, const std::string & name) {
    for (const auto & header : req.headers) {
        auto field = header.first;
        std::transform(field.begin(), field.end(), field.begin(), [](unsigned char ch) { return std::tolower(ch); });
        if (field == name) {
            return header.second;
        }
    }
    return {};
}

struct agent_auth {
    struct device {
        std::string id;
        std::string user_agent;
        std::string token_hash;
        int64_t created_at;
        std::atomic<int64_t> last_seen{0};
        int64_t expires_at;
        std::atomic<bool> revoked{false};

        message info() const {
            return {{"id", id}, {"user_agent", user_agent}, {"created_at", created_at},
                    {"last_seen", last_seen.load()}, {"expires_at", expires_at}};
        }
    };
    using device_ptr = std::shared_ptr<device>;
    const std::filesystem::path dir = fs_get_config_directory() / "devices";
    std::map<std::string, device_ptr> devices;
    const device_ptr cli = std::make_shared<device>();
    std::string key;
    std::string name;
    std::string path;
    bool secure;
    std::mutex mu;
    std::condition_variable cv;
    std::thread renewal;
    bool stopping = false;
    bool paired = false;
    const std::string startup = server_agent_generate_key().substr(0, 16);
    std::map<std::string, steady_clock::time_point> tokens;

    agent_auth(const common_params & params, const server_http_context & http) :
        key(params.agent_key), name("llama_agent_" + std::to_string(http.port)),
        path(http.path_prefix + "/agent/"), secure(http.is_ssl) {
        if (!std::filesystem::exists(dir)) {
            return;
        }
        for (const auto & entry : std::filesystem::directory_iterator(dir)) {
            const auto file = entry.path();
            if (file.extension() != ".json" || entry.is_symlink() || !entry.is_regular_file()) {
                continue;
            }
            try {
                auto data = message::parse(std::ifstream(file));
                auto d = std::make_shared<device>();
                d->id = data.at("id").get<std::string>();
                if (d->id.size() != 32 || d->id.find_first_not_of("0123456789abcdef") != std::string::npos ||
                        file.stem() != d->id) {
                    throw std::runtime_error("invalid device id");
                }
                d->user_agent = data.at("user_agent").get<std::string>();
                d->token_hash = data.at("token_hash").get<std::string>();
                d->created_at = data.at("created_at").get<int64_t>();
                d->last_seen = data.at("last_seen").get<int64_t>();
                d->expires_at = data.at("expires_at").get<int64_t>();
                if (d->expires_at <= now()) {
                    std::filesystem::remove(file);
                } else {
                    devices.emplace(d->id, d);
                }
            } catch (const std::exception &) {
                SRV_WRN("cannot load paired device: %s\n", file.string().c_str());
            }
        }
    }

    ~agent_auth() {
        {
            std::lock_guard<std::mutex> lock(mu);
            stopping = true;
        }
        cv.notify_all();
        if (renewal.joinable()) {
            renewal.join();
        }
    }

    static int64_t now() {
        return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
    }

    void save(const device & d) {
        auto data = d.info();
        data["token_hash"] = d.token_hash;
        fs_write_atomic(dir / (d.id + ".json"), data.dump(-1, ' ', false, message::error_handler_t::replace));
    }

    device_ptr lookup(const std::string & auth, const std::string & cookies) {
        if (matches(auth, "Bearer " + key)) {
            return cli;
        }
        for (auto part : string_split<std::string>(cookies, ';')) {
            part = string_strip(part);
            if (!string_starts_with(part, name + "=")) {
                continue;
            }
            auto cookie = part.substr(name.size() + 1);
            const auto pos = cookie.find('.');
            if (pos == std::string::npos) {
                return {};
            }
            auto it = devices.find(cookie.substr(0, pos));
            auto secret = cookie.substr(pos + 1);
            if (it == devices.end() || it->second->expires_at <= now() ||
                    !matches(it->second->token_hash, hash_sha256_hex(secret.data(), secret.size()))) {
                return {};
            }
            touch(it->second, now());
            return it->second;
        }
        return {};
    }

    device_ptr authenticate(const std::string & auth, const std::string & cookies) {
        std::lock_guard<std::mutex> lock(mu);
        return lookup(auth, cookies);
    }

    void touch(const device_ptr & d, int64_t time) {
        if (!d->revoked && time - d->last_seen >= 300) {
            d->last_seen = time;
            try {
                save(*d);
            } catch (const std::exception & e) {
                SRV_WRN("cannot update device: %s\n", e.what());
            }
        }
    }

    bool active(const device_ptr & d) {
        if (d == cli) {
            return true;
        }
        const auto time = now();
        if (!d || d->revoked || time >= d->expires_at) {
            return false;
        }
        if (time - d->last_seen >= 300) {
            std::lock_guard<std::mutex> lock(mu);
            touch(d, time);
        }
        return !d->revoked;
    }

    void revoke(device_ptr d) {
        std::filesystem::remove(dir / (d->id + ".json"));
        d->revoked = true;
        devices.erase(d->id);
    }

    void mark_paired() {
        if (!paired) {
            tokens.clear();
            paired = true;
            cv.notify_all();
        }
    }

    std::string issue() {
        const auto time = steady_clock::now();
        for (auto it = tokens.begin(); it != tokens.end();) {
            it = it->second <= time ? tokens.erase(it) : std::next(it);
        }
        if (tokens.size() >= 32) {
            return {};
        }
        auto code = server_agent_generate_key().substr(0, 32);
        tokens.emplace(code, time + minutes(5));
        return code;
    }

    void start(std::string url, int port) {
        std::lock_guard<std::mutex> guard(mu);
        name = "llama_agent_" + std::to_string(port);
        renewal = std::thread([this, url] {
            std::unique_lock<std::mutex> lock(mu);
            while (!stopping && !paired) {
                try {
                    auto code = issue();
                    fprintf(stderr, "Agent pairing link (single use, expires in 5 minutes): %s#agent-pair=%s\n", url.c_str(), code.c_str());
                } catch (const std::exception & e) {
                    SRV_ERR("pairing failed: %s\n", e.what());
                    return;
                }
                if (!cv.wait_for(lock, minutes(4), [&] { return stopping || paired; })) {
                    SRV_INF("%s", "previous agent pairing link expires in 60 seconds\n");
                }
            }
        });
    }

    server_http_res_ptr handle(const server_http_req & req, const std::string & action) try {
        auto res = std::make_unique<server_http_res>();
        res->headers["Cache-Control"] = "no-store";
        std::lock_guard<std::mutex> lock(mu);
        message result;
        auto current = lookup(action == "status" ? "" : header_value(req, "authorization"), header_value(req, "cookie"));
        if (action != "status" && action != "auth" && !current) {
            res->status = 401;
            result = {{"error", "Agent pairing required"}};
        } else if (action == "status") {
            const bool authenticated = current != nullptr;
            if (authenticated) {
                mark_paired();
            }
            result = {{"startup", startup}, {"paired", paired}, {"authenticated", authenticated}};
        } else if (action == "devices") {
            result = message::array();
            for (auto it = devices.begin(); it != devices.end();) {
                auto d = (it++)->second;
                if (d->expires_at <= now()) {
                    revoke(d);
                    continue;
                }
                auto info = d->info();
                info["current"] = d == current;
                result.push_back(std::move(info));
            }
        } else if (action == "revoke" || action == "revoke_all") {
            if (action == "revoke_all") {
                tokens.clear();
                while (!devices.empty()) {
                    revoke(devices.begin()->second);
                }
            } else {
                auto it = devices.find(req.get_param("id"));
                if (it == devices.end()) {
                    res->status = 404;
                    result = {{"error", "Unknown device"}};
                } else {
                    revoke(it->second);
                }
            }
            if (current->revoked) {
                res->headers["Set-Cookie"] = name + "=; Path=" + path + "; Max-Age=0; HttpOnly; SameSite=Strict" + (secure ? "; Secure" : "");
            }
            if (res->status == 200) {
                result = {{"revoked", true}};
            }
        } else if (action == "token") {
            auto token = issue();
            if (token.empty()) {
                res->status = 429;
            }
            result = {{"token", token}};
        } else {
            auto it = tokens.find(req.body);
            if (it == tokens.end() || it->second <= steady_clock::now()) {
                res->status = 401;
                result = {{"error", "Invalid or expired pairing code"}};
            } else {
                constexpr int lifetime = 366 * 24 * 3600;
                auto d = std::make_shared<device>();
                auto secret = server_agent_generate_key();
                d->id = server_agent_generate_key().substr(0, 32);
                d->user_agent = header_value(req, "user-agent");
                d->token_hash = hash_sha256_hex(secret.data(), secret.size());
                d->created_at = d->last_seen = now();
                d->expires_at = d->created_at + lifetime;
                save(*d);
                devices.emplace(d->id, d);
                res->headers["Set-Cookie"] = name + "=" + d->id + "." + secret + "; Path=" + path +
                    "; Max-Age=" + std::to_string(lifetime) + "; HttpOnly; SameSite=Strict" + (secure ? "; Secure" : "");
                tokens.erase(it);
                mark_paired();
                result = {{"authenticated", true}};
            }
        }
        res->data = result.dump(-1, ' ', false, message::error_handler_t::replace);
        return res;
    } catch (const std::exception & e) {
        SRV_ERR("agent authentication failed: %s\n", e.what());
        auto res = std::make_unique<server_http_res>();
        res->status = 500;
        res->data = R"({"error":"Agent authentication failed"})";
        return res;
    }
};

struct server_agent {
    std::once_flag init;
    std::unique_ptr<agent_native_sessions> sessions;

    void start(const server_http_context & http, const common_params & params) {
        agent_native_params native;
        auto host = params.hostnames.front();
        if (string_ends_with(host, ".sock")) {
            native.inference_socket = host;
            host = "localhost";
        } else if (host == "0.0.0.0") {
            host = "127.0.0.1";
        } else if (host == "::" || host == "[::]" || host == "[::1]") {
            host = "::1";
        }
        native.base_url = std::string(http.is_ssl ? "https://" : "http://") +
                          common_http_format_host(host) + ":" + std::to_string(http.port) + http.path_prefix;
        if (!params.api_keys.empty()) {
            native.api_key = params.api_keys.front();
        }
        native.tools = params.server_tools;
        native.runtime = params.server_tools_runtime;
        native.mcp_servers_config = params.mcp_servers_config;
        native.mcp_servers_json = params.mcp_servers_json;
        sessions = std::make_unique<agent_native_sessions>(std::move(native), (fs_get_config_directory() / "sessions").string());
    }

    void serve(const server_http_req & req, server_http_context::ws_conn & conn, agent_auth & auth) {
        auto device = auth.authenticate(header_value(req, "authorization"), header_value(req, "cookie"));
        auto peer = sessions->connect();
        std::string input;
        while (!req.should_stop() && auth.active(device)) {
            message event;
            for (int i = 0; i < 64 && sessions->receive(*peer, event, 0); ++i) {
                if (!conn.send(event.dump(-1, ' ', false, message::error_handler_t::replace))) {
                    sessions->disconnect(*peer);
                    return;
                }
            }
            int type = conn.read(input, 20);
            if (type == -1) {
                continue;
            }
            if (type != 1 || !auth.active(device)) {
                break;
            }
            message reply = {{"id", nullptr}};
            try {
                const auto cmd = message::parse(input);
                reply["id"] = cmd.at("id");
                reply["result"] = sessions->request(*peer, cmd.at("method"), cmd.value("params", message::object()));
            } catch (const std::exception & e) {
                reply["error"] = {{"message", e.what()}};
            }
            if (!conn.send(reply.dump(-1, ' ', false, message::error_handler_t::replace))) {
                break;
            }
        }
        sessions->disconnect(*peer);
        if (conn.is_open()) {
            conn.close();
        }
    }
};

}

void server_agent_register(server_http_context & http, const common_params & params) {
    // TODO @ngxson : let `llama pair` request a fresh pairing token over a private Unix socket
    auto auth = std::make_shared<agent_auth>(params, http);
    http.agent_authorized = [auth](const std::string & header, const std::string & cookies) {
        return auth->authenticate(header, cookies) != nullptr;
    };
    http.start_pairing = [auth, &http, &params] {
        auto host = params.hostnames.front();
        if (host == "0.0.0.0") {
            host = "127.0.0.1";
        } else if (host == "::" || host == "[::]") {
            host = "::1";
        }
        if (!string_ends_with(host, ".sock")) {
            auth->start(std::string(http.is_ssl ? "https://" : "http://") + common_http_format_host(host) +
                        ":" + std::to_string(http.port) + http.path_prefix + "/", http.port);
        }
    };
    http.get("/agent/status", [auth](const server_http_req & req) { return auth->handle(req, "status"); });
    http.post("/agent/auth", [auth](const server_http_req & req) { return auth->handle(req, "auth"); });
    http.post("/agent/token", [auth](const server_http_req & req) { return auth->handle(req, "token"); });
    http.get("/agent/devices", [auth](const server_http_req & req) { return auth->handle(req, "devices"); });
    http.del("/agent/devices/:id", [auth](const server_http_req & req) { return auth->handle(req, "revoke"); });
    http.del("/agent/devices", [auth](const server_http_req & req) { return auth->handle(req, "revoke_all"); });
    auto agent = std::make_shared<server_agent>();
    http.ws("/agent/ws", [agent, auth, &http, &params](const server_http_req & req, server_http_context::ws_conn & conn) {
        try {
            std::call_once(agent->init, [&] { agent->start(http, params); });
            agent->serve(req, conn, *auth);
        } catch (const std::exception & e) {
            SRV_ERR("agent session failed: %s\n", e.what());
            conn.close();
        }
    });
}
