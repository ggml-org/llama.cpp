#pragma once

#include "cli-client.h"

#include <cstdint>
#include <string>

class common_json;
struct common_params;

struct cli_agent {
    const cli_client & client;
    const common_params & params;
    std::string session;
    uint64_t seq = 0;

    cli_agent(const cli_client & client, const common_params & params) : client(client), params(params) {}

    std::string available_tools() const;
    void reset();
    void compact(const std::string & option);
    bool resume(std::string selection);
    void send(const common_json & content, std::string & text, std::string & reasoning);
};
