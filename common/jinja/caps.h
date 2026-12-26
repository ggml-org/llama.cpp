#pragma once

#include "runtime.h"

#include <string>
#include <map>
#include <vector>

namespace jinja {

struct caps {
    bool supports_tools = true;
    bool supports_tool_calls = true;
    bool supports_system_role = true;
    bool supports_parallel_tool_calls = true;

    // supports preserve reasoning trace in the full history, not just the last assistant message
    bool supports_preserve_reasoning = false;

    // supports reasoning effort levels
    bool supports_reasoning_effort = false;

    // reasoning effort levels the template renders distinctly, from lowest to highest
    std::vector<std::string> reasoning_effort_levels;

    // reasoning effort levels the template raises on
    std::vector<std::string> reasoning_effort_rejected;

    // one of the 2 content capabilities must be true
    bool supports_string_content = true;
    bool supports_typed_content = false;

    bool supports_object_arguments = false;

    // renders a {"type": "tool_reference", "name": ...} content part, the result of a tool search
    bool supports_tool_reference = false;

    // for reporting on server
    std::map<std::string, bool> to_map() const;

    // for debugging
    std::string to_string() const;
};

caps caps_get(jinja::program & prog);

void caps_set_reasoning_effort_levels(caps & c, const std::vector<std::string> & levels);

void caps_apply_preserve_reasoning(jinja::context & ctx, bool enabled);
void caps_apply_reasoning_effort(jinja::context & ctx, const std::string & effort);

} // namespace jinja
