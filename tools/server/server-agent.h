#pragma once

struct common_params;
struct server_http_context;

bool server_agent_prepare(common_params & params);
void server_agent_register(server_http_context & http, const common_params & params);
