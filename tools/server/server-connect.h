#pragma once

#include "common.h"
#include "server-http.h"

#include <atomic>
#include <memory>
#include <string>
#include <thread>

struct common_subproc;

// spawns llama-connect, which exposes this server to a remote browser over WebRTC
// core binary is in a separate project: https://github.com/ggml-org/llama-connect
struct server_connect {
    server_connect();
    ~server_connect();

    server_connect(const server_connect &) = delete;
    server_connect & operator=(const server_connect &) = delete;

    // path of the llama-connect binary, empty if not found
    static std::string find_binary();

    // why --connect cannot work here, empty if it can
    static std::string unavailable_reason(const common_params & params);

    static std::string resolve_code(const std::string & code);

    // the share code is what guards the tunnel, so it is only handed out where the caller had to
    // present an API key: with no key configured, no request is authenticated and every endpoint is
    // open to whoever can reach the port (and to any page the operator visits, see --cors-origins)
    static bool serves_code(const common_params & params) {
        return !params.server_connect_code.empty() && !params.api_keys.empty();
    }

    // GET /connect: the share code, so a client can draw a QR code from it or offer it to be copied
    // register it as a non-public route, the API key middleware in front is what authenticates it
    static server_http_context::handler_t make_code_handler(const common_params & params);

    // port is the bound one, it differs from params.port with --port 0 or the GCP override
    bool start(const common_params & params, int port);

    // idempotent, also called by the destructor
    void stop();

private:
    std::unique_ptr<common_subproc> proc;
    std::thread log_thread;
    std::atomic<bool> stopping{false}; // tells the log thread the exit is expected
};
