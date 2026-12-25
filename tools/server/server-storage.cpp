#include "server-storage.h"

#include <cstdlib>
#include <fstream>
#include <sstream>

namespace fs = std::filesystem;

static server_http_res_ptr res_json(int status, const json & data) {
    auto res = std::make_unique<server_http_res>();
    res->status = status;
    res->data   = safe_json_to_str(data);
    return res;
}

//
// server_ui_settings
//

json server_ui_settings::to_json() {
    if (path.empty()) {
        return { { "writable", false } };
    }
    std::lock_guard<std::mutex> lock(mtx);
    json settings = nullptr;
    std::ifstream f(path, std::ios::binary);
    if (f) {
        std::stringstream ss;
        ss << f.rdbuf();
        settings = json::parse(ss.str());
    }
    return { { "writable", true }, { "path", path.string() }, { "settings", settings } };
}

void server_ui_settings::setup(const common_params & params, bool reachable_by_owner_only) {
    if (params.cors_origins != "*" && reachable_by_owner_only && std::getenv(SERVER_ENV_ROUTER_PORT) == nullptr) {
        try {
            path = fs_get_config_directory() / "ui.json";
        } catch (const std::exception & e) {
            SRV_DBG("no user-level UI settings file: %s\n", e.what());
        }
    }

    handle_get = [this](const server_http_req &) {
        return res_json(200, to_json());
    };

    // an invalid body throws, which ex_wrapper turns into a 400
    handle_post = [this](const server_http_req & req) {
        if (path.empty()) {
            return res_json(403, { { "error", format_error_response("the UI settings can't be saved here", ERROR_TYPE_PERMISSION) } });
        }
        const json settings = json::parse(req.body);
        if (!settings.is_object()) {
            throw std::invalid_argument("the UI settings must be a JSON object");
        }
        for (const auto & value : settings) {
            if (value.is_object() || value.is_array()) {
                throw std::invalid_argument("a UI setting must be a string, a number or a boolean");
            }
        }
        {
            std::lock_guard<std::mutex> lock(mtx);
            fs::path target = path;
            std::error_code ec;
            // write through a symlink, so a file linked from elsewhere stays a link
            if (fs::is_symlink(target, ec)) {
                const fs::path link = fs::read_symlink(target, ec);
                if (!ec) {
                    target = link.is_absolute() ? link : path.parent_path() / link;
                }
            }
            fs_write_atomic(target, settings.dump(2) + "\n");
        }
        return res_json(200, to_json());
    };
}
