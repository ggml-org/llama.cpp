#include "agent-native-sessions.h"

#include <cpp-httplib/httplib.h>

#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

namespace fs = std::filesystem;
using json = nlohmann::json;

#define CHECK(cond) do { if (!(cond)) { std::cerr << __LINE__ << ": " #cond << std::endl; std::abort(); } } while (0)

struct test_client {
    agent_native_sessions & sessions;
    std::shared_ptr<agent_native_sessions::client> peer = sessions.connect();

    json read() {
        json msg;
        CHECK(sessions.receive(*peer, msg, 5000));
        return msg;
    }

    json call(const std::string & method, json params = json::object()) {
        return sessions.request(*peer, method, params);
    }

    json next(const std::string & type) {
        for (;;) {
            auto msg = read();
            if (msg.at("method") == "session.event" && msg.at("params").at("type") == type) {
                return msg.at("params").at("data");
            }
        }
    }
};

int main() {
    auto dir = fs::temp_directory_path() / ("agent-sessions-" + std::to_string(std::random_device{}()));
    httplib::Server inference;
    std::mutex mu;
    std::condition_variable cv;
    bool finish = false;
    inference.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        auto body = json::parse(req.body);
        auto msgs = body.at("messages");
        auto call = [&](const std::string & name, const json & args) {
            json tool = {{"index", 0}, {"id", "task"}, {"type", "function"},
                         {"function", {{"name", name}, {"arguments", args.dump()}}}};
            json chunk = {{"choices", {{{"delta", {{"tool_calls", {tool}}}}, {"finish_reason", "tool_calls"}}}}};
            res.set_content("data: " + chunk.dump() + "\n\n", "text/event-stream");
        };
        if (msgs.back()["content"] == "delegate" || msgs.back()["content"] == "edit") {
            const bool explore = msgs.back()["content"] == "delegate";
            call("subagent", {{"type", explore ? "explore" : "general"}, {"prompt", explore ? "inspect" : "change"}});
        } else if (msgs.back()["content"] == "inspect" || msgs.back()["content"] == "change") {
            CHECK(msgs.size() == 2 && msgs.front()["content"] == "system rules");
            CHECK(body.at("model") == "test-model" && body.at("top_k") == 7);
            CHECK(body.at("tools").size() == (msgs.back()["content"] == "inspect" ? 1 : 2));
            for (const auto & tool : body.at("tools")) {
                auto name = tool.at("function").at("name");
                CHECK(name == "get_datetime" || (msgs.back()["content"] == "change" && name == "write_file"));
            }
            call("write_file", {{"path", "forbidden"}, {"content", "never"}});
        } else if (msgs.back()["role"] == "tool" && msgs.back()["tool_call_id"] == "task") {
            const auto result = msgs.back().at("content").get<std::string>();
            if (msgs.at(1)["content"] == "inspect" || msgs.at(1)["content"] == "change") {
                CHECK(result.find(msgs.at(1)["content"] == "inspect" ? "Unknown tool" : "user denied") != std::string::npos);
                res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"child answer\"}}]}\n\n", "text/event-stream");
            } else {
                CHECK(msgs.at(1)["content"] == "delegate" && result == "child answer");
                CHECK(msgs.size() == 4 || (msgs.size() == 8 && msgs.at(5)["content"] == "edit"));
                res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"parent answer\"}}]}\n\n", "text/event-stream");
            }
        } else if (msgs.back().at("content") == "summarize now") {
            CHECK(!body.contains("tools") && msgs.size() == 3 && msgs[0]["role"] == "system");
            res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"saved summary\"}}]}\n\n", "text/event-stream");
        } else if (msgs.back().at("content") == "after summary") {
            CHECK(msgs.size() == 4 && msgs[0]["role"] == "system" && msgs[2]["content"] == "short");
            CHECK(msgs[1]["content"].get<std::string>().find("saved summary") != std::string::npos);
            res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n", "text/event-stream");
        } else if (msgs.back().at("content").is_string() && msgs.back().at("content").get<std::string>().size() == 1000) {
            CHECK(body.at("temperature") == 0.3 && !body.contains("tools"));
            res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"short\"}}],\"timings\":{\"n_ctx\":1000,\"prompt_n\":800,\"predicted_n\":1}}\n\n", "text/event-stream");
        } else if (msgs.back().at("content") == "search") {
            CHECK(body.at("tools").size() == 2 && body.at("top_k") == 8);
            json calls = json::array({
                {{"index", 0}, {"id", "search"}, {"type", "function"},
                 {"function", {{"name", "search_chat"}, {"arguments", R"({"query":"ANSWER"})"}}}},
                {{"index", 1}, {"id", "clock"}, {"type", "function"},
                 {"function", {{"name", "get_datetime"}, {"arguments", "{}"}}}},
            });
            json chunk = {{"choices", {{{"delta", {{"tool_calls", calls}}}, {"finish_reason", "tool_calls"}}}}};
            res.set_content("data: " + chunk.dump() + "\n\n", "text/event-stream");
        } else if (msgs.back().at("role") == "tool" && msgs.back().at("tool_call_id") == "call1") {
            res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"finished\"}}]}\n\n", "text/event-stream");
        } else if (msgs.back().at("role") == "tool") {
            CHECK(body.at("tools").size() == 2 && body.at("top_k") == 8);
            auto matches = json::parse(msgs.at(msgs.size() - 2).at("content").get<std::string>());
            CHECK(matches.size() == 1 && matches[0]["excerpt"] == "new answer");
            auto time = json::parse(msgs.back().at("content").get<std::string>());
            CHECK(time.at("timezone") == "UTC" && time.at("result").get<std::string>().back() == 'Z');
            res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"found\"}}]}\n\n", "text/event-stream");
        } else if (msgs.back().at("content").is_array()) {
            CHECK(msgs.back()["content"][0]["image_url"]["url"] == "data:image/png;base64,AA==");
            json tool = {{"index", 0}, {"id", "call1"}, {"type", "function"},
                         {"function", {{"name", "write_file"}, {"arguments", R"({"path":"no","content":"test"})"}}}};
            json delta = {{"tool_calls", {tool}}};
            json chunk = {{"choices", {{{"delta", delta}, {"finish_reason", "tool_calls"}}}}};
            res.set_content("data: " + chunk.dump() + "\n\n", "text/event-stream");
        } else if (msgs.back().at("content") == "first") {
            res.set_chunked_content_provider("text/event-stream", [&](size_t offset, httplib::DataSink & sink) {
                if (!offset) {
                    sink.os << "data: {\"choices\":[{\"delta\":{\"content\":\"partial\"}}]}\n\n";
                    return true;
                }
                std::unique_lock<std::mutex> guard(mu);
                cv.wait(guard, [&] { return finish; });
                sink.os << "data: {\"choices\":[{\"delta\":{\"content\":\" answer\"}}]}\n\n";
                sink.done();
                return true;
            });
        } else {
            CHECK(msgs.size() == 3 && msgs[0]["role"] == "system" && msgs[1]["content"] == "first");
            CHECK(msgs[2]["content"] == "branch");
            res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"new answer\"}}]}\n\n", "text/event-stream");
        }
    });
    auto port = inference.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    std::thread listener([&] { inference.listen_after_bind(); });
    inference.wait_until_ready();
    agent_native_params params;
    params.base_url = "http://127.0.0.1:" + std::to_string(port);
    params.tools = {"write_file", "search_chat", "get_datetime", "subagent"};
    params.cwd = dir.string();
    std::string id;
    std::string parent;
    std::string other;
    {
        agent_native_sessions sessions(params, dir.string());
        test_client a{sessions};
        test_client b{sessions};
        id = a.call("session.create", {{"system", "test"}}).at("id");
        CHECK(b.read().at("params").at("id") == id);
        a.call("session.subscribe", {{"session", id}});
        CHECK(a.next("message").at("seq") == 1);
        a.next("snapshot");
        a.call("session.send", {{"session", id}, {"content", "first"}});
        parent = a.next("message").at("id");
        CHECK(a.next("text").at("delta") == "partial");
        std::thread reader([&] {
            json msg;
            CHECK(!sessions.receive(*a.peer, msg));
        });
        sessions.disconnect(*a.peer);
        reader.join();
        b.call("session.subscribe", {{"session", id}, {"since", 2}});
        CHECK(b.next("snapshot").at("partial").at("text") == "partial");
        other = b.call("session.create").at("id");
        b.call("session.subscribe", {{"session", other}});
        b.next("snapshot");
        json image = {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AA=="}}}};
        b.call("session.send", {{"session", other}, {"content", {image}}});
        CHECK(b.next("permission").at("args").at("path") == "no");
        CHECK(!fs::exists(dir / "no"));
        {
            std::lock_guard<std::mutex> guard(mu);
            finish = true;
            cv.notify_all();
        }
        auto reply = b.next("message");
        CHECK(reply.at("seq") == 3 && reply.at("message").at("content") == "partial answer");
        b.next("done");
        sessions.disconnect(*b.peer);
        json msg;
        CHECK(!sessions.receive(*b.peer, msg, 0));
    }
    auto log = dir / id / "history.jsonl";
    auto size = fs::file_size(log);
    std::ofstream(log, std::ios::app) << "{\"seq\":";
    {
        agent_native_sessions sessions(params, dir.string(), 0);
        CHECK(fs::file_size(log) == size);
        auto peer = sessions.connect();
        CHECK(sessions.request(*peer, "session.list").size() == 2);
        auto meta = sessions.request(*peer, "session.subscribe", {{"session", other}});
        CHECK(meta.at("status") == "interrupted" && meta.at("seq") == 3);
        json replay;
        CHECK(sessions.receive(*peer, replay, 1000));
        CHECK(replay["params"]["data"]["message"]["content"][0]["image_url"]["url"] == "data:image/png;base64,AA==");
        CHECK(fs::exists(dir / other / "attachments" / "1-0"));
        CHECK(sessions.receive(*peer, replay, 1000));
        CHECK(sessions.receive(*peer, replay, 1000));
        CHECK(replay["params"]["data"]["message"]["tool_call_id"] == "call1");
        sessions.request(*peer, "session.unsubscribe", {{"session", other}});
        sessions.request(*peer, "session.delete", {{"session", other}});
        CHECK(!fs::exists(dir / other));
        sessions.request(*peer, "session.update", {{"session", id}, {"head", parent}, {"title", "test"}});
        sessions.request(*peer, "session.subscribe", {{"session", id}, {"since", 2}});
        sessions.request(*peer, "session.send", {{"session", id}, {"content", "branch"}});
        std::vector<json> records;
        json msg;
        while (sessions.receive(*peer, msg, 5000)) {
            auto data = msg.at("params");
            if (data.value("type", "") == "message") {
                records.push_back(data.at("data"));
            }
            if (data.value("type", "") == "done") {
                break;
            }
        }
        CHECK(records.size() == 3 && records[0]["seq"] == 3 && records[1]["seq"] == 4);
        CHECK(records[0]["parent"] == parent && records[1]["parent"] == parent);
        CHECK(records[2]["message"]["content"] == "new answer");
        test_client reader{sessions};
        auto current = reader.call("session.create", {{"title", "answer"}}).at("id");
        reader.call("session.create", {{"system", "answer"}});
        reader.call("session.subscribe", {{"session", current}});
        reader.call("session.send", {{"session", current}, {"content", "search"}, {"tools", {"search_chat", "get_datetime"}}, {"sampling", {{"top_k", 8}}}});
        CHECK(reader.next("done").at("reason") == "complete");
    }
    json image = {{"type", "image_url"}, {"image_url", {{"url", "data:image/png;base64,AA=="}}}};
    std::string compact;
    {
        agent_native_sessions sessions(params, dir.string());
        test_client a{sessions};
        other = a.call("session.create").at("id");
        a.call("session.subscribe", {{"session", other}});
        a.call("session.send", {{"session", other}, {"content", {image}}});
        auto request = a.next("permission");
        a.call("session.permission", {{"session", other}, {"id", request.at("id")}, {"option", "reject_always"}});
        a.next("done");
        compact = a.call("session.create", {{"system", "test"}, {"compaction_prompt", "summarize now"}}).at("id");
        a.call("session.subscribe", {{"session", compact}});
        a.call("session.send", {{"session", compact}, {"content", std::string(1000, 'x')}, {"sampling", {{"temperature", 0.3}}}, {"tools", json::array()}});
        a.next("done");
        CHECK(json::parse(std::ifstream(dir / compact / "metadata.json")).at("seq") == 4);
    }
    {
        agent_native_sessions sessions(params, dir.string());
        test_client a{sessions};
        a.call("session.subscribe", {{"session", compact}});
        a.call("session.update", {{"session", compact}, {"auto_compact", false}});
        a.call("session.send", {{"session", compact}, {"content", "after summary"}});
        a.next("done");
        a.call("session.subscribe", {{"session", other}});
        a.call("session.send", {{"session", other}, {"content", {image}}});
        a.next("done");
        CHECK(!fs::exists(dir / "no"));
        a.call("session.permissions.reset", {{"session", other}});
        a.call("session.send", {{"session", other}, {"content", {image}}});
        CHECK(a.next("permission").at("args").at("path") == "no");
    }
    {
        agent_native_sessions sessions(params, dir.string());
        test_client a{sessions};
        auto task = a.call("session.create", {{"system", "system rules"}, {"model", "test-model"}}).at("id");
        a.call("session.subscribe", {{"session", task}});
        a.next("snapshot");
        json send = {{"session", task}, {"content", "delegate"}, {"tools", {"subagent", "get_datetime", "write_file"}},
                     {"sampling", {{"top_k", 7}}}};
        a.call("session.send", send);
        CHECK(a.next("message")["message"]["content"] == "delegate");
        CHECK(a.next("message")["message"]["tool_calls"][0]["function"]["name"] == "subagent");
        CHECK(a.next("message")["message"]["content"] == "child answer");
        CHECK(a.next("message")["message"]["content"] == "parent answer");
        CHECK(a.next("done")["reason"] == "complete");
        send["content"] = "edit";
        a.call("session.send", send);
        auto permission = a.next("permission");
        CHECK(permission["args"]["path"] == "forbidden");
        a.call("session.permission", {{"session", task}, {"id", permission.at("id")}, {"option", "reject_once"}});
        CHECK(a.next("done")["reason"] == "complete");
        a.call("session.send", send);
        CHECK(a.next("permission")["args"]["path"] == "forbidden");
        a.call("session.cancel", {{"session", task}});
        CHECK(a.next("done")["reason"] == "aborted");
        CHECK(!fs::exists(dir / "forbidden"));
    }
    inference.stop();
    listener.join();
    fs::remove_all(dir);
    std::cout << "session tests passed\n";
}
