#pragma once

// native host for agent-core: runs the tools and inference requests on this machine
// (in a browser, the JS host does the same with fetch() and an in-memory fs)

#include "agent-core.h"
#include <nlohmann/json_fwd.hpp>

#include <functional>
#include <memory>
#include <string>
#include <vector>

struct agent_native_params {
    std::string base_url = "http://127.0.0.1:8080"; // OpenAI-compatible server, e.g. llama-server
    std::string inference_socket;
    std::string api_key;
    std::string cwd; // tool paths resolve against it; empty = the process cwd
    std::vector<std::string> tools; // native tool names, {"all"} enables all of them
    std::string runtime; // empty = local, docker:<image>, podman:<image>, <engine>-container:<id>, ssh:<target>
    std::string mcp_servers_config;
    std::string mcp_servers_json;
    std::function<std::string(const std::string &, const std::function<bool()> &)> search_chat;
};

struct agent_native {
    agent_native(agent_ctx * ctx, agent_native_params params);
    ~agent_native(); // stops the running requests and waits for them

    // JSON array for config.tools
    std::string tools_json() const;

    // create a session with its own runtime and MCP processes on the run() thread
    int32_t new_session(const std::string & config, const std::string & runtime, const std::string & cwd = "");

    // replace an idle session's history on the run() thread, before SESS_RUN
    // messages is a serialized OpenAI messages array
    void set_history(int32_t sess, std::string messages);
    void restore_message(int32_t sess, const nlohmann::json & message);
    const std::string & last_message(int32_t sess) const;
    const std::string & last_request(int32_t sess) const;
    void copy_system(int32_t from, int32_t to);

    // agent_push, then wake up run(); can be called from any thread
    int32_t push(const agent_ev_inp & inp);

    // ticks the core and runs its tools and inference requests on worker threads
    // on_output gets session events, ui requests, custom tool requests, their CLOSE and input errors
    // returns when the core waits for nothing that runs here, e.g. the run ended or a ui request waits for an answer
    void run(const std::function<void(const agent_ev_out &)> & on_output);

private:
    struct impl;
    std::unique_ptr<impl> p;
};
