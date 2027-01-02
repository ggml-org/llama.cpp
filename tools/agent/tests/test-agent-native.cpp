#include "agent-native.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <thread>

using json = nlohmann::ordered_json;
namespace fs = std::filesystem;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static int mock_mcp() {
    std::string line;
    bool initialized = false;
    while (std::getline(std::cin, line)) {
        auto msg = json::parse(line);
        auto method = msg.at("method");
        json result = json::object();
        if (method == "notifications/initialized") {
            initialized = true;
            continue;
        }
        if (method == "initialize") {
            result["protocolVersion"] = msg.at("params").at("protocolVersion");
        } else if (method == "tools/list") {
            CHECK(initialized);
            if (!msg.contains("params")) {
                result = {{"tools", json::array()}, {"nextCursor", "page2"}};
            } else {
                CHECK(msg.at("params").at("cursor") == "page2");
                result["tools"] = {{{"name", "echo"}, {"inputSchema", {{"type", "object"}}}}};
            }
        } else {
            CHECK(initialized && method == "tools/call" && msg.at("params").at("name") == "echo");
            auto args = msg.at("params").at("arguments");
            const char * target = std::getenv("TEST_TARGET");
            std::string text = target && args.value("target", false) ? target : args.dump();
            result["content"] = {{{"type", "text"}, {"text", text}}};
            result["isError"] = args.value("fail", false);
        }
        json response = {{"jsonrpc", "2.0"}, {"id", msg.at("id")}, {"result", result}};
        std::cout << response.dump() << std::endl;
    }
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::string(argv[1]) == "--mock-mcp") {
        return mock_mcp();
    }
    auto dir = fs::temp_directory_path() / ("test-agent-" + std::to_string(std::random_device{}()));
    CHECK(fs::create_directory(dir));
    std::unique_ptr<agent_ctx, decltype(&agent_free)> ctx(agent_init(), agent_free);
    agent_native_params params;
#ifndef _WIN32
    httplib::Server server;
    std::atomic<int> steers{0};
    std::atomic<int> completions{0};
    std::atomic<int> initial{0};
    server.Post("/v1/chat/completions", [&](const httplib::Request & req, httplib::Response & res) {
        auto msgs = json::parse(req.body).at("messages");
        if (msgs.front()["role"] == "system") {
            CHECK(msgs.size() == 2 && msgs.back()["content"] == "hello");
            initial++;
            res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"ok\"}}]}\n\n", "text/event-stream");
            return;
        }
        CHECK(msgs.at(1)["role"] == "tool" && msgs.back()["role"] == "user");
        if (msgs.back()["content"] == "new direction") {
            steers++;
        } else {
            CHECK(msgs.back()["content"].get<std::string>().find("finished") != std::string::npos);
            if (msgs.size() > 3) {
                CHECK(msgs.at(3)["content"] == "ack");
            }
            completions++;
        }
        res.set_content("data: {\"choices\":[{\"delta\":{\"content\":\"ack\"},\"finish_reason\":\"stop\"}]}\n\n", "text/event-stream");
    });
    int port = server.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    params.base_url = "http://127.0.0.1:" + std::to_string(port);
    std::thread listener([&] { server.listen_after_bind(); });
    server.wait_until_ready();
#endif
    params.cwd   = dir.string();
    params.tools = {"all"};
    json mcp = {{"command", fs::absolute(argv[0]).string()}, {"args", {"--mock-mcp"}}};
    params.mcp_servers_json = json{{"mcpServers", {{"demo", mcp}}}}.dump();
    agent_native host(ctx.get(), params);
    json cfg = {{"tools", json::parse(host.tools_json())}, {"max_turns", 1}};
    auto push = [&](agent_ev_inp_type type, int re, const json & body) {
        std::string js = body.dump();
        agent_ev_inp inp{type, 0, re, js.c_str(), nullptr, 0};
        CHECK(host.push(inp) >= 0);
    };
    auto create = [&](std::string messages) {
        auto body = json{{"config", cfg}}.dump();
        int sess = host.push({AGENT_EV_INP_TYPE_SESS_NEW, 0, 0, body.c_str(), nullptr, 0});
        CHECK(sess > 0);
        host.set_history(sess, std::move(messages));
        CHECK(host.push({AGENT_EV_INP_TYPE_SESS_RUN, sess, 0, nullptr, nullptr, 0}) == 0);
    };
    create("[]");
    CHECK(agent_tick(ctx.get())->type == AGENT_EV_OUT_TYPE_TURN_START);
    auto req = agent_tick(ctx.get());
    CHECK(req && req->type == AGENT_EV_OUT_TYPE_INF_REQ);
    int id = req->id;
    int index = 0;
    auto call = [&](const char * name, const json & args) {
        json tc = {{"index", index++}, {"function", {{"name", name}, {"arguments", args.dump()}}}};
        json delta = {{"tool_calls", {tc}}};
        push(AGENT_EV_INP_TYPE_INF_CHUNK, id, {{"choices", {{{"delta", delta}}}}});
    };
    call("write_file", {{"path", "a.txt"}, {"content", "abc\nline\n"}, {"cwd", "ignored"}});
    call("edit_file", {{"path", "a.txt"}, {"edits", {{{"old_text", "abc"}, {"new_text", "xyz"}}}}});
    call("read_file", {{"path", "a.txt"}, {"end_line", 1}});
    call("file_glob_search", {{"path", "."}, {"include", "*.txt"}});
    call("grep_search", {{"path", "."}, {"pattern", "xyz"}, {"context_lines", 1}});
    call("exec_shell_command", {{"description", "Print a greeting"}, {"command", "echo hello"}, {"timeout", 5}});
    call("background_task", {{"action", "list"}});
    call("get_info", json::object());
    call("read_file", {{"path", "missing"}});
    json original = {{"cwd", "tool argument"}, {"runtime", "custom"}, {"resp_type", "text"}};
    call("demo_echo", original);
    call("demo_echo", {{"fail", true}});
    push(AGENT_EV_INP_TYPE_INF_END, id, nullptr);
    std::vector<std::string> results;
    bool streamed = false;
    host.run([&](const agent_ev_out & out) {
        CHECK(out.type >= AGENT_EV_OUT_TYPE_TURN_START && out.type != AGENT_EV_OUT_TYPE_ERROR);
        if (out.type == AGENT_EV_OUT_TYPE_TOOL_UPDATE) {
            streamed = true;
        }
        if (out.type == AGENT_EV_OUT_TYPE_TOOL_RESULT) {
            auto result = json::parse(out.json).at("result");
            CHECK(result.at("is_error") == (results.size() == 8 || results.size() == 10));
            results.push_back(result.at("content").get<std::string>());
        }
    });
    CHECK(results.size() == 11);
    CHECK(json::parse(results[0])["bytes"] == 9);
    CHECK(json::parse(results[1])["edits_applied"] == 1);
    CHECK(results[2] == "xyz\n");
    CHECK(results[3].find("a.txt\n") == 0);
    CHECK(results[4].find("a.txt:1:xyz\na.txt-2-line") == 0);
    CHECK(streamed && results[5].find("hello") != std::string::npos && results[5].find("[exit code: 0]") != std::string::npos);
    CHECK(results[6] == "no background task");
    CHECK(json::parse(results[7])["cwd"] == params.cwd);
    CHECK(json::parse(results[9]) == original);
    CHECK(results[10].find("fail") != std::string::npos);
#ifndef _WIN32
    const std::string path = std::getenv("PATH");
    for (auto bin : {"docker", "podman", "ssh"}) {
        std::ofstream(dir / bin) << R"(#!/bin/sh
set -eu
case "$1" in
    run)
        echo owned > "$5"
        cat >/dev/null
        touch "${0%/*}/stopped"
        exit 0 ;;
    exec)
        shift
        if [ "$1" = -i ]; then shift; fi
        export TEST_TARGET="${0##*/}:$1"
        shift
        exec "$@" ;;
    -o)
        while [ "$1" = -o ]; do shift 2; done
        if [ "$1" = -n ]; then shift; fi
        export TEST_TARGET="ssh:$1"
        exec sh -c "$2" ;;
esac
exit 1
)";
        fs::permissions(dir / bin, fs::perms::owner_all);
    }
    CHECK(setenv("PATH", (dir.string() + ":" + path).c_str(), 1) == 0);
    for (auto invalid : {"ssh:-bad", "docker-container:-bad", "podman:", "invalid"}) {
        try {
            host.new_session("{}", invalid);
            CHECK(false);
        } catch (const std::runtime_error &) {
        }
    }
    for (const auto & target : std::vector<std::pair<std::string, std::string>>{
            {"docker:demo", "docker:owned"}, {"podman-container:demo", "podman:demo"}, {"ssh:user@demo", "ssh:user@demo"}}) {
        int sess = host.new_session(R"({"max_turns":1})", target.first, dir.string());
        CHECK(host.push({AGENT_EV_INP_TYPE_SESS_RUN, sess, 0, nullptr, nullptr, 0}) == 0);
        CHECK(agent_tick(ctx.get())->type == AGENT_EV_OUT_TYPE_TURN_START);
        auto inf = agent_tick(ctx.get());
        CHECK(inf && inf->type == AGENT_EV_OUT_TYPE_INF_REQ);
        id = inf->id;
        index = 0;
        call("exec_shell_command", {{"command", "echo \"$TEST_TARGET\""}, {"runtime", ""}});
        call("read_file", {{"path", "a.txt"}});
        call("demo_echo", {{"target", true}});
        push(AGENT_EV_INP_TYPE_INF_END, id, nullptr);
        results.clear();
        host.run([&](const agent_ev_out & out) {
            CHECK(out.type >= AGENT_EV_OUT_TYPE_TURN_START && out.type != AGENT_EV_OUT_TYPE_ERROR);
            if (out.type == AGENT_EV_OUT_TYPE_TOOL_RESULT) {
                auto result = json::parse(out.json).at("result");
                CHECK(!result.at("is_error").get<bool>());
                results.push_back(result.at("content").get<std::string>());
            }
        });
        CHECK(results.size() == 3 && results[0].find(target.second) == 0);
        CHECK(results[1] == "xyz\nline\n" && results[2] == target.second);
        CHECK(host.push({AGENT_EV_INP_TYPE_SESS_FREE, sess, 0, nullptr, nullptr, 0}) == 0);
        host.run([](const agent_ev_out & out) { CHECK(out.type == AGENT_EV_OUT_TYPE_SESS_FREED); });
        CHECK(fs::remove(dir / "stopped") == (target.first == "docker:demo"));
    }
    CHECK(setenv("PATH", path.c_str(), 1) == 0);
    create("  [{\"role\":\"system\",\"content\":\"" + std::string(128 * 1024, 'x') + "\"},{\"role\":\"user\",\"content\":\"hello\"}]  ");
    host.run([](const agent_ev_out & out) { CHECK(out.type != AGENT_EV_OUT_TYPE_ERROR); });
    CHECK(initial == 1);
    for (std::string mode : {"steer", "timeout", "free"}) {
        bool steer = mode == "steer";
        create("[  ]");
        CHECK(agent_tick(ctx.get())->type == AGENT_EV_OUT_TYPE_TURN_START);
        auto inf = agent_tick(ctx.get());
        CHECK(inf && inf->type == AGENT_EV_OUT_TYPE_INF_REQ);
        id = inf->id;
        index = 0;
        call("exec_shell_command", {{"description", "Wait for output"}, {"command", "echo ready; sleep 2; echo finished"},
                                    {"timeout", steer ? 10 : 1}, {"background", mode == "free"}, {"background_after_seconds", 0}});
        push(AGENT_EV_INP_TYPE_INF_END, id, nullptr);
        bool sent = false;
        bool detached = false;
        int reports = 0;
        host.run([&](const agent_ev_out & out) {
            CHECK(out.type >= AGENT_EV_OUT_TYPE_TURN_START && out.type != AGENT_EV_OUT_TYPE_ERROR);
            if (steer && !sent && out.type == AGENT_EV_OUT_TYPE_TOOL_UPDATE) {
                sent = true;
                auto body = R"({"message":{"role":"user","content":"new direction"}})";
                CHECK(host.push({AGENT_EV_INP_TYPE_INBOX_ADD, out.sess, 0, body, nullptr, 0}) > 0);
            }
            if (out.type == AGENT_EV_OUT_TYPE_TOOL_RESULT) {
                auto text = json::parse(out.json)["result"]["content"].get<std::string>();
                CHECK(text.find("moved to the background") != std::string::npos);
                detached = true;
                if (mode == "free") {
                    CHECK(host.push({AGENT_EV_INP_TYPE_SESS_FREE, out.sess, 0, nullptr, nullptr, 0}) == 0);
                }
            }
            if (out.type == AGENT_EV_OUT_TYPE_INBOX_ADDED) {
                auto item = json::parse(out.json);
                if (item["synthetic"] == true) {
                    CHECK(detached);
                    CHECK(item["message"]["content"].get<std::string>().find("finished") != std::string::npos);
                    reports++;
                }
            }
        });
        CHECK(detached && sent == steer && reports == (mode == "free" ? 0 : 1));
    }
    server.stop();
    listener.join();
    CHECK(steers == 1 && completions == 2);
#endif
    fs::remove_all(dir);
    puts("native tools passed");
}
