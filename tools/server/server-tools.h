#pragma once

#include "server-common.h"
#include "server-http.h"
#include "server-queue.h"
#include "server-mcp.h"

#include <atomic>
#include <functional>
#include <memory>

struct server_tool {
    std::string name;
    std::string display_name;
    bool permission_write = false;
    bool support_stream = false; // if true, output can be streamed
    bool uses_cwd = false;       // if true, the tool resolves paths and runs against the working directory

    virtual ~server_tool() = default;
    virtual json get_definition() const = 0;
    virtual std::string type() const { return "server"; }

    struct stream {
        server_response & qr;
        int id;
        std::function<bool()> alive;
        void push(const std::string & chunk);
        void push_data(const json & data);
    };
    // should_stop: true once the caller stopped waiting, e.g. the client dropped the connection; a null should_stop means "never stop"
    virtual json invoke(json params, stream * st = nullptr, const std::function<bool()> & should_stop = nullptr) const = 0;

    virtual json to_json() const;
};

struct server_tools_runtime; // impl detail, defined in server-tools.cpp
struct tools_tasks;         // impl detail, defined in server-tools.cpp

struct server_tools {
    std::vector<std::unique_ptr<server_tool>> tools;

    // for streaming
    server_response queue_res;
    std::atomic<int> res_id{0};

    // set when --tools-runtime is configured; routes every tool call through an isolate
    std::unique_ptr<server_tools_runtime> runtime;

    // background tasks started by exec_shell_command, stopped with everything they started when this is destroyed
    std::unique_ptr<tools_tasks> tasks;

    void setup(const std::vector<std::string> & enabled_tools,
               server_mcp & mcp_mgr,
               const std::string & tools_runtime,
               const std::string & runtime_prompt = "");

    std::string get_runtime_instructions() const;

    server_http_context::handler_t handle_get;
    server_http_context::handler_t handle_post;
    server_http_context::handler_t handle_tasks_events; // GET    /tools/tasks/events?conv_ids=a,b
    server_http_context::handler_t handle_tasks_create; // POST   /tools/tasks {"conv_id": c, "from_exec_id": n}
    server_http_context::handler_t handle_tasks_output; // GET    /tools/tasks/output?conv_id=c&id=n&from=offset
    server_http_context::handler_t handle_tasks_stop;   // DELETE /tools/tasks?conv_id=c&id=n

    server_tools();
    ~server_tools();

private:
    std::string runtime_prompt;  // stored from setup(), empty if not configured

    void setup_tasks_routes();
};
