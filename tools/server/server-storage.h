#pragma once

#include "server-common.h"
#include "server-http.h"

#include <filesystem>
#include <mutex>

// Llama Chat's settings in ~/.config/llama/ui.json: a flat object of the settings the user
// changed, the shape --ui-config-file takes. Every browser reads it at start and writes it as settings change.
// Read and written only behind the CSRF guard and where nobody else on the network can reach it; elsewhere,
// and in a router's child, GET answers {"writable": false} and the settings stay in each browser.
struct server_ui_settings {
    // reachable_by_owner_only: bound to loopback only, or behind an API key
    void setup(const common_params & params, bool reachable_by_owner_only);

    server_http_context::handler_t handle_get;  // GET  /storage/settings: {"writable", "path"?, "settings"?}, settings null before the file exists
    server_http_context::handler_t handle_post; // POST /storage/settings {settings}: replaces the file, answers as GET

private:
    std::filesystem::path path; // empty where the file is neither read nor written
    std::mutex mtx;

    json to_json();
};
