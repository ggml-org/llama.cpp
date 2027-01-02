#pragma once

// TBD: move the MCP protocol logic to agent-core so the frontend can reuse it

#include "json.h"
#include <atomic>
#include <chrono>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

//
// Configuration (Cursor-compatible "mcpServers" JSON)
//

struct agent_mcp_server_config {
    std::string name; // config key, e.g. "filesystem"
    std::string command;
    std::vector<std::string> args;
    std::map<std::string, std::string> env; // merged over the parent env
    std::string cwd;
    int timeout_ms = 30000; // per-tool-call timeout

    // throw on parse errors; missing "mcpServers" yields an empty list; entries without a "command" are skipped
    static std::vector<agent_mcp_server_config> parse_from_json(const std::string & json_str);
    static std::vector<agent_mcp_server_config> parse_cursor_format(const common_json & j);
};

// a tool advertised by an MCP server
struct agent_mcp_tool_def {
    std::string server_name;
    std::string name; // bare tool name, no "<server>_" prefix
    std::string description;
    common_json input_schema; // JSON Schema for the arguments, or null
    std::string full_name() const;
    common_json definition() const;
};

struct agent_mcp_transport;
struct agent_native_params;
using mcp_prepare = std::function<void(agent_mcp_server_config &)>;

class agent_mcp {
public:
    agent_mcp() = default;
    ~agent_mcp();

    // parse the MCP config from params (file and/or inline JSON),
    // then spawn each server once,  list its tools, and shut it down
    // throws on config parse errors; spawn failures are logged.
    void start(const agent_native_params & params, mcp_prepare prepare);

    // true until start() has parsed at least one server from the config
    bool empty() const { return configs.empty(); }

    std::vector<agent_mcp_tool_def> list_tools() const;

    // lazily (re)spawns the transport. returns the MCP result or an {"error": ...}. should_stop is OR-ed with the manager's cancel flag.
    common_json call_tool(const std::string & server_name,
                          const std::string & tool_name,
                          const common_json & arguments,
                          const std::function<bool()> & should_stop = nullptr);

    // flip the cancel flag so in-flight calls return; blocking teardown is in the destructor. call before the HTTP server drains.
    // note: multiple calls are idempotent
    void shutdown();

private:
    mcp_prepare prepare;
    std::vector<agent_mcp_server_config> configs;

    mutable std::mutex mutex; // guards transports, dead_servers, registry

    // shared_ptr: call_tool() hands a transport to the caller and drops the lock for the blocking RPC, so a concurrent evict/respawn must not destroy it mid-call
    std::map<std::string, std::shared_ptr<agent_mcp_transport>> transports;
    std::map<std::string, std::chrono::steady_clock::time_point> dead_servers; // spawn-failure cooldown
    std::vector<agent_mcp_tool_def> registry;

    std::atomic<bool> stopping{false};

    const agent_mcp_server_config * find_config(const std::string & name) const;

    // the only place that names a concrete transport
    std::shared_ptr<agent_mcp_transport> create_transport(const agent_mcp_server_config & cfg);

    // nullptr during cooldown or shutdown
    std::shared_ptr<agent_mcp_transport> get_or_create(const std::string & name);
};
