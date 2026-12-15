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

std::string hmac_sha256(std::string key, const std::string & data) {
    if (key.size() > 64) {
        auto digest = hash_sha256(key.data(), key.size());
        key.assign(reinterpret_cast<const char *>(digest.data()), digest.size());
    }
    key.resize(64, 0);
    std::string inner = key, outer = key;
    for (size_t i = 0; i < key.size(); ++i) {
        inner[i] ^= 0x36;
        outer[i] ^= 0x5c;
    }
    inner += data;
    auto digest = hash_sha256(inner.data(), inner.size());
    outer.append(reinterpret_cast<const char *>(digest.data()), digest.size());
    return hash_sha256_hex(outer.data(), outer.size());
}

struct agent_auth {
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
        path(http.path_prefix + "/agent/"), secure(http.is_ssl) {}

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

    std::string sign(const std::string & value) const {
        return hmac_sha256(key, name + ":" + path + ":" + value);
    }

    bool authorized(const std::string & auth, const std::string & cookies) const {
        if (matches(auth, "Bearer " + key)) {
            return true;
        }
        for (auto part : string_split<std::string>(cookies, ';')) {
            part = string_strip(part);
            if (!string_starts_with(part, name + "=")) {
                continue;
            }
            auto cookie = part.substr(name.size() + 1);
            auto pos = cookie.rfind('.');
            if (pos == std::string::npos || !matches(cookie.substr(pos + 1), sign(cookie.substr(0, pos)))) {
                return false;
            }
            return std::stoll(cookie) > now();
        }
        return false;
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

    void start(std::string url) {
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

    server_http_res_ptr handle(const server_http_req & req, const std::string & action) {
        auto res = std::make_unique<server_http_res>();
        res->headers["Cache-Control"] = "no-store";
        std::lock_guard<std::mutex> lock(mu);
        message result;
        if (action == "status") {
            std::string cookie;
            for (const auto & header : req.headers) {
                auto field = header.first;
                std::transform(field.begin(), field.end(), field.begin(), [](unsigned char ch) { return std::tolower(ch); });
                if (field == "cookie") {
                    cookie = header.second;
                }
            }
            const bool authenticated = authorized("", cookie);
            if (authenticated) {
                mark_paired();
            }
            result = {{"startup", startup}, {"paired", paired}, {"authenticated", authenticated}};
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
                constexpr int lifetime = 30 * 24 * 3600;
                auto value = std::to_string(now() + lifetime) + "." + server_agent_generate_key();
                res->headers["Set-Cookie"] = name + "=" + value + "." + sign(value) + "; Path=" + path +
                    "; Max-Age=" + std::to_string(lifetime) + "; HttpOnly; SameSite=Strict" + (secure ? "; Secure" : "");
                tokens.erase(it);
                mark_paired();
                result = {{"authenticated", true}};
            }
        }
        res->data = result.dump();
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

    void serve(const server_http_req & req, server_http_context::ws_conn & conn) {
        auto peer = sessions->connect();
        std::string input;
        while (!req.should_stop()) {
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
            if (type != 1) {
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
    }
};

}

void server_agent_register(server_http_context & http, const common_params & params) {
    // TODO @ngxson : let `llama pair` request a fresh pairing token over a private Unix socket
    auto auth = std::make_shared<agent_auth>(params, http);
    http.agent_authorized = [auth](const std::string & header, const std::string & cookies) {
        return auth->authorized(header, cookies);
    };
    http.start_pairing = [auth, &http, &params] {
        auto host = params.hostnames.front();
        if (host == "0.0.0.0") {
            host = "127.0.0.1";
        } else if (host == "::" || host == "[::]") {
            host = "::1";
        }
        if (!string_ends_with(host, ".sock")) {
            auth->name = "llama_agent_" + std::to_string(http.port);
            auth->start(std::string(http.is_ssl ? "https://" : "http://") + common_http_format_host(host) +
                        ":" + std::to_string(http.port) + http.path_prefix + "/");
        }
    };
    http.get("/agent/status", [auth](const server_http_req & req) { return auth->handle(req, "status"); });
    http.post("/agent/auth", [auth](const server_http_req & req) { return auth->handle(req, "auth"); });
    http.post("/agent/token", [auth](const server_http_req & req) { return auth->handle(req, "token"); });
    auto agent = std::make_shared<server_agent>();
    http.ws("/agent/ws", [agent, &http, &params](const server_http_req & req, server_http_context::ws_conn & conn) {
        try {
            std::call_once(agent->init, [&] { agent->start(http, params); });
            agent->serve(req, conn);
        } catch (const std::exception & e) {
            SRV_ERR("agent session failed: %s\n", e.what());
            conn.close();
        }
    });
}
