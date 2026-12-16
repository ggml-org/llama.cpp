#pragma once

#include <string>
#include <unordered_set>

namespace httplib {
    class Server;
}

void agent_native_ui_paths(std::unordered_set<std::string> & paths);
void agent_native_register_ui(httplib::Server & srv, const std::string & prefix, const std::string & entry);
