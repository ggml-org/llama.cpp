#pragma once

#include "agent-native.h"

#include <nlohmann/json.hpp>

struct agent_native_sessions {
    using json = nlohmann::json;
    struct client;

    agent_native_sessions(agent_native_params params, const std::string & directory, int idle_seconds = 300);
    ~agent_native_sessions();

    // one client per connection, with its own subscriptions and event queue
    std::shared_ptr<client> connect();
    void disconnect(client & peer);

    // session.subscribe replays messages after "since", then a snapshot, then live events
    json request(client & peer, const std::string & method, const json & params = json::object());

    // one reader per client; 0 polls, -1 waits, false on timeout or disconnect
    bool receive(client & peer, json & event, int timeout_ms = -1);

private:
    struct impl;
    std::unique_ptr<impl> p;
};
