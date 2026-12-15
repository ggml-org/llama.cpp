#include "server-agent.h"
#include "server-common.h"
#include "server-http.h"
#include "agent-native-sessions.h"
#include "common.h"
#include "http.h"

#include <algorithm>
#include <mutex>

bool server_agent_prepare(common_params & params) {
    const bool default_tools = params.server_tools.empty();
    if (params.server_tools.size() == 1 && params.server_tools.front() == "none") {
        params.server_tools.clear();
    }
    const bool mcp_enabled = !params.mcp_servers_config.empty() || !params.mcp_servers_json.empty();
    const bool local = !params.server_connect && std::all_of(params.hostnames.begin(), params.hostnames.end(), [](const std::string & host) {
        return string_ends_with(host, ".sock") || host == "localhost" || host == "::1" || host == "[::1]" ||
               (string_starts_with(host, "127.") && host.find_first_not_of("0123456789.") == std::string::npos);
    });
    if (!local && params.api_keys.empty() && !params.server_tools_allow_unauth) {
        if (params.ui_mcp_proxy || (params.server_agent && (!params.server_tools.empty() || mcp_enabled))) {
            SRV_ERR("%s", "server tools, MCP servers or MCP proxy require --api-key on a non-loopback address, or --allow-unauthenticated-tools on a trusted network\n");
            return false;
        }
        if (params.server_agent) {
            SRV_WRN("%s", "disabling agent sessions on a non-loopback address without an API key\n");
            params.server_agent = false;
        }
    }
    if (params.server_agent && default_tools) {
        params.server_tools = {"all"};
    }
    if (((params.server_agent && (!params.server_tools.empty() || mcp_enabled)) || params.ui_mcp_proxy) && !params.cors_origins_explicit) {
        SRV_WRN("%s", "server tools, MCP servers or MCP proxy are enabled, using localhost as default CORS origin (change via --cors-origins)\n");
        params.cors_origins = "localhost";
    }
    return true;
}

namespace {

using message = agent_native_sessions::json;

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
