#pragma once

#include <string>

struct common_params;
struct server_http_context;

bool server_agent_prepare(common_params & params);
std::string server_agent_generate_key();
void server_agent_register(server_http_context & http, const common_params & params);
