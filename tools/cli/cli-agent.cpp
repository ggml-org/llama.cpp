#include "cli-agent.h"
#include "cli-context.h"
#include "cli-ui.h"
#include "json.h"

#include <chrono>
#include <deque>
#include <map>

namespace {

using json = common_json;

std::string agent_url(const std::string & base) {
    auto url = common_http_parse_url(base);
    return std::string(url.scheme == "https" ? "wss://" : "ws://") + common_http_format_host(url.host) +
           ":" + std::to_string(url.port) + (url.path == "/" ? "" : url.path) + "/agent/ws";
}

struct connection {
    httplib::ws::WebSocketClient ws;
    std::deque<json> events;
    int id = 0;

    explicit connection(const cli_client & client) : ws(agent_url(client.server_base)) {
        if (!client.api_key.empty()) {
            ws.set_bearer_token_auth(client.api_key);
        }
        ws.set_connection_timeout(10);
        auto result = ws.connect();
        if (!result) {
            throw std::runtime_error("cannot connect to /agent/ws: " + (result.status() > 0 ?
                "HTTP " + std::to_string(result.status()) : httplib::to_string(result.error())));
        }
        ws.set_read_timeout(std::chrono::milliseconds(100));
    }

    json read() {
        std::string raw;
        auto status = ws.read(raw);
        if (status == httplib::ws::Timeout) {
            return {};
        }
        if (status != httplib::ws::Text) {
            throw std::runtime_error("agent connection closed");
        }
        return json::parse(raw);
    }

    json request(const std::string & method, const json & params = json::object()) {
        json cmd = {{"id", ++id}, {"method", "session." + method}, {"params", params}};
        if (!ws.send(cmd.dump_safe())) {
            throw std::runtime_error("failed to send " + method);
        }
        for (;;) {
            auto msg = read();
            if (msg.is_null()) {
                if (cli_context::interrupted().load()) {
                    throw std::runtime_error("interrupted");
                }
                continue;
            }
            if (msg.value("id", 0) == id) {
                if (msg.contains("error")) {
                    throw std::runtime_error(msg.at("error").value("message", "agent request failed"));
                }
                return std::move(msg.at("result"));
            }
            if (msg.value("method", "") == "session.event") {
                events.push_back(std::move(msg.at("params")));
            }
        }
    }

    json next(const std::string & session) {
        while (events.empty()) {
            if (cli_context::interrupted().exchange(false)) {
                request("cancel", {{"session", session}});
            }
            auto msg = read();
            if (msg.is_null()) {
                continue;
            }
            if (msg.value("method", "") == "session.deleted" && msg.at("params").at("session") == session) {
                throw std::runtime_error("session deleted");
            }
            if (msg.value("method", "") == "session.event") {
                return std::move(msg.at("params"));
            }
        }
        auto event = std::move(events.front());
        events.pop_front();
        return event;
    }

    void permission(const std::string & session, const json & data) {
        auto answer = string_strip(ui::user_turn().read_input(false, "Allow this call? [y/N/always/never] "));
        auto option = answer == "always" ? "allow_always" : answer == "never" ? "reject_always" :
                      answer == "y" ? "allow_once" : "reject_once";
        request("permission", {{"session", session}, {"id", data.at("id")},
                               {"option", option}});
    }

    void stream(cli_agent & agent, std::string & text, std::string & reasoning, const json * snapshot = nullptr) {
        ui::assistant_turn output;
        auto delta = [&](const std::string & type, const std::string & value) {
            if (type == "text") {
                text += value;
                output.push(ui::ASSISTANT_DISPLAY_MODE_CONTENT, value);
            } else if (agent.params.enable_reasoning != 0) {
                reasoning += value;
                output.push(ui::ASSISTANT_DISPLAY_MODE_REASONING, value);
            }
        };
        if (snapshot) {
            const auto & partial = snapshot->at("partial");
            for (auto key : {"reasoning", "text"}) {
                if (partial.contains(key)) {
                    delta(key, partial.at(key).get<std::string>());
                }
            }
            const auto & pending = snapshot->at("permission");
            if (!pending.is_null()) {
                ui::show_info("tool: " + pending.at("tool_call").at("function").value("name", "") + "\n" + pending.at("args").dump_safe(2));
                permission(agent.session, pending);
            }
        }
        for (;;) {
            auto ev = next(agent.session);
            const auto type = ev.at("type").get<std::string>();
            const auto & data = ev.at("data");
            if (type == "text" || type == "reasoning") {
                delta(type, data.at("delta").get<std::string>());
            } else if (type == "message") {
                agent.seq = data.at("seq").get<uint64_t>();
                output.push(ui::ASSISTANT_DISPLAY_MODE_CONTENT, "");
                if (!output.trailing_newline) {
                    output.push(ui::ASSISTANT_DISPLAY_MODE_CONTENT, "\n");
                }
            } else if (type == "tool_call") {
                const auto & fn = data.at("tool_call").at("function");
                auto args = json::parse_no_throw(fn.value("arguments", "{}"));
                ui::show_info("tool: " + fn.value("name", "") + "\n" +
                              (args.is_discarded() ? fn.value("arguments", "") : args.dump_safe(2)));
            } else if (type == "permission") {
                permission(agent.session, data);
            } else if (type == "error" || type == "input_error") {
                throw std::runtime_error(data.value("message", data.dump_safe()));
            } else if (type == "done") {
                return;
            }
        }
    }

    void join(cli_agent & agent, const std::string & session, uint64_t since) {
        if (since == 0) {
            auto tools = request("tools", {{"session", session}});
            std::vector<std::string> names;
            for (const auto & tool : tools) {
                names.push_back(tool.at("definition").at("function").value("name", ""));
            }
            ui::show_info("Session: " + session + "\navailable tools: " + (names.empty() ? "none" : string_join(names, ", ")));
        }
        request("subscribe", {{"session", session}, {"since", since}});
        std::map<std::string, std::pair<std::string, std::string>> history;
        for (;;) {
            auto ev = next(session);
            const auto & data = ev.at("data");
            if (ev.at("type") == "message") {
                const auto & msg = data.at("message");
                std::string line;
                if (msg.at("role") == "user" || msg.at("role") == "assistant") {
                    line = msg.contains("compaction_kept") ? "Summary: " : msg.at("role") == "user" ? "> " : "";
                    const auto & content = msg.at("content");
                    if (content.is_string()) {
                        line += content.get<std::string>();
                    } else if (content.is_array()) {
                        for (const auto & part : content) {
                            line += part.value("text", "");
                        }
                    }
                }
                history[data.value("id", "")] = {data.value("parent", ""), std::move(line)};
            } else if (ev.at("type") == "snapshot") {
                const auto & meta = data.at("metadata");
                std::vector<std::string> branch;
                auto head = meta.value("head", "");
                while (history.count(head)) {
                    auto node = history.extract(head);
                    head = node.mapped().first;
                    if (!node.mapped().second.empty()) {
                        branch.push_back(std::move(node.mapped().second));
                    }
                }
                for (auto it = branch.rbegin(); it != branch.rend(); ++it) {
                    ui::show_message(*it + "\n");
                }
                agent.session = session;
                agent.seq = meta.at("seq").get<uint64_t>();
                if (meta.at("status") == "running") {
                    std::string text, reasoning;
                    stream(agent, text, reasoning, &data);
                }
                return;
            }
        }
    }
};

}

void cli_agent::reset() {
    session.clear();
    seq = 0;
    ui::show_info("New session");
}

void cli_agent::compact(const std::string & option) {
    if (session.empty()) {
        throw std::runtime_error("No active session");
    }
    connection conn(client);
    if (option == "on" || option == "off") {
        conn.request("update", {{"session", session}, {"auto_compact", option == "on"}});
        ui::show_info("Automatic compaction: " + option);
    } else if (option.empty()) {
        conn.join(*this, session, seq);
        conn.request("compact", {{"session", session}});
        std::string text, reasoning;
        conn.stream(*this, text, reasoning);
        ui::show_info("Conversation compacted");
    } else {
        throw std::runtime_error("Usage: /compact [on|off]");
    }
}

bool cli_agent::resume(std::string selection) {
    auto is_index = [&] {
        return !selection.empty() && selection.size() < 10 && selection.find_first_not_of("0123456789") == std::string::npos;
    };
    if (selection.empty() || is_index()) {
        auto list = connection(client).request("list");
        if (list.empty()) {
            ui::show_info("No saved sessions.");
            return false;
        }
        if (selection.empty()) {
            auto now = std::chrono::system_clock::now().time_since_epoch();
            auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(now).count();
            for (size_t i = 0; i < list.size(); ++i) {
                const auto & item = list.at(i);
                auto minutes = (ms - item.at("updated").get<int64_t>()) / 60000;
                auto age = minutes < 1 ? "now" : minutes < 60 ? std::to_string(minutes) + "m ago" :
                           minutes < 1440 ? std::to_string(minutes / 60) + "h ago" : std::to_string(minutes / 1440) + "d ago";
                ui::show_message(std::to_string(i + 1) + ". " + item.value("title", "") + "  " + age + "  " + item.value("id", ""));
            }
            selection = string_strip(ui::user_turn().read_input(false, "Session number or ID (Enter to cancel): "));
            if (selection.empty()) {
                return false;
            }
        }
        if (is_index()) {
            size_t index = std::stoul(selection);
            if (!index || index > list.size()) {
                throw std::runtime_error("invalid session number");
            }
            selection = list.at(index - 1).value("id", "");
        }
    }
    connection(client).join(*this, selection, 0);
    return true;
}

void cli_agent::send(const json & content, std::string & text, std::string & reasoning) {
    connection conn(client);
    if (session.empty()) {
        auto title = content.is_string() ? content.get<std::string>() : "New chat";
        title = title.substr(0, std::min<size_t>(80, title.find_first_of("\r\n")));
        auto meta = conn.request("create", {{"title", title}, {"system", params.system_prompt}, {"model", client.model}});
        session = meta.at("id").get<std::string>();
    }
    conn.join(*this, session, seq);
    conn.request("send", {{"session", session}, {"content", content}});
    conn.stream(*this, text, reasoning);
}
