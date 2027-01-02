// fake host: scripted model responses and an in-memory file system, no server needed

#include "agent-core.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstdlib>
#include <deque>
#include <functional>
#include <map>
#include <string>
#ifndef __EMSCRIPTEN__
#include <thread>
#endif
#include <vector>

using json = nlohmann::ordered_json;

#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: CHECK failed: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)

static json delta(const json & d, const char * finish = nullptr) {
    json choice = {{"index", 0}, {"delta", d}};
    choice["finish_reason"] = finish ? json(finish) : json();
    return {{"id", "cmpl-1"}, {"model", "test-model"}, {"choices", {choice}}};
}

static json tool_call_delta(int index, const char * id, const char * name, const char * args) {
    json tc = {{"index", index}, {"function", {{"arguments", args}}}};
    if (id) {
        tc["id"] = id;
        tc["type"] = "function";
        tc["function"]["name"] = name;
    }
    return delta({{"tool_calls", {tc}}});
}

static const char * const EVENT_NAMES[] = {
    "turn_start", "turn_end", "text", "reasoning", "tool_call_delta", "timings", "model",
    "completion_id", "message", "tool_call", "tool_update", "tool_result", "done", "error",
    "inbox_added", "inbox_delivered", "inbox_cancelled", "inbox_updated", "sess_freed",
};
static int push_msg(agent_ctx * c, agent_ev_inp_type type, int sess, int re, const json & body, const std::string * raw = nullptr) {
    std::string js = body.is_discarded() ? "" : body.dump();
    agent_ev_inp m{};
    m.type = type;
    m.sess = sess;
    m.re   = re;
    m.json = body.is_discarded() ? nullptr : js.c_str();
    if (raw) {
        m.raw   = raw->data();
        m.n_raw = raw->size();
    }
    return agent_push(c, &m);
}

static const json NO_JSON = json(json::value_t::discarded);

// an outgoing message as JSON, so the checks below can read it
static json to_json(const agent_ev_out * m) {
    json j = m->json ? json::parse(m->json) : json::object();
    std::string raw = m->raw ? std::string(m->raw, m->n_raw) : "";
    if (m->type >= AGENT_EV_OUT_TYPE_TURN_START) {
        json ev = j;
        if (m->id) {
            ev["id"] = m->id;
        }
        ev["type"] = EVENT_NAMES[m->type - AGENT_EV_OUT_TYPE_TURN_START];
        if (m->type == AGENT_EV_OUT_TYPE_TEXT || m->type == AGENT_EV_OUT_TYPE_REASONING) {
            ev["delta"] = raw;
        } else if (m->type == AGENT_EV_OUT_TYPE_TOOL_UPDATE) {
            ev["content"] = raw;
        }
        return {{"type", "event"}, {"sess", m->sess}, {"event", ev}};
    }
    switch (m->type) {
        case AGENT_EV_OUT_TYPE_INF_REQ: return {{"type", "inf_req"}, {"sess", m->sess}, {"id", m->id}, {"request", j}};
        case AGENT_EV_OUT_TYPE_TOOL_REQ:
            return {{"type", "tool_req"}, {"sess", m->sess}, {"id", m->id}, {"request", j}};
        case AGENT_EV_OUT_TYPE_UI_REQ: {
            json r = j;
            r["type"] = "ui_req";
            r["sess"] = m->sess;
            r["id"]   = m->id;
            return r;
        }
        case AGENT_EV_OUT_TYPE_CLOSE: return {{"type", "close"}, {"sess", m->sess}, {"id", m->id}};
        default:       return {{"type", "error"}, {"message", j.value("message", "")}};
    }
}

struct fake_host {
    agent_ctx * c;
    bool     own_ctx;
    json     cfg;
    json     history = json::array();
    int      sess = 0;
    int      inf = 0;

    // each model response is a list of chunks, pushed one message each
    // a response {"error": ...} fails the request
    std::deque<std::vector<json>>      responses;
    std::map<std::string, std::string> fs;
    std::string answer = "allow_once";
    int  n_prompts = 0;
    bool stall = false; // keep the stream open after the last chunk

    std::vector<json> events; // inner events of this session
    std::vector<json> requests;
    std::vector<int>  closed;
    std::vector<json> errors;
    std::vector<json> tool_reqs;

    explicit fake_host(const json & cfg, agent_ctx * shared = nullptr)
        : c(shared ? shared : agent_init()), own_ctx(!shared), cfg(cfg) { CHECK(c); }
    ~fake_host() { if (own_ctx) agent_free(c); }

    void push(agent_ev_inp_type type, int id, const json & body, const std::string * raw = nullptr) {
        CHECK(push_msg(c, type, sess, id, body, raw) >= 0);
    }

    void answer_req(const json & req) {
        int id = req["id"];
        std::string type = req["type"];
        if (type == "inf_req") {
            inf = id;
            CHECK(!req["request"].contains("messages"));
            requests.push_back(req["request"]);
            requests.back()["messages"] = history;
            CHECK(!responses.empty());
            auto chunks = responses.front();
            responses.pop_front();
            if (chunks.size() == 1 && chunks[0].contains("error")) {
                push(AGENT_EV_INP_TYPE_INF_END, id, chunks[0]["error"]);
                return;
            }
            for (const auto & ch : chunks) {
                push(AGENT_EV_INP_TYPE_INF_CHUNK, id, ch);
            }
            if (!stall) {
                push(AGENT_EV_INP_TYPE_INF_END, id, NO_JSON);
            }
        } else if (type == "ui_req") {
            CHECK(req["prompt"] == "permission" && req["options"].size() == 4);
            n_prompts++;
            push(AGENT_EV_INP_TYPE_UI_ANSWER, id, {{"outcome", "selected"}, {"option_id", answer}});
        } else if (type == "tool_req") {
            const auto & call = req.at("request");
            tool_reqs.push_back(call);
            const auto & args = call.at("args");
            std::string result;
            if (call["name"] == "read_file") {
                result = fs.at(args.at("path").get<std::string>());
            } else if (call["name"] == "write_file") {
                fs[args.at("path").get<std::string>()] = args.at("content");
            } else if (call["name"] == "edit_file") {
                result = "Applied 1 edit(s)";
            } else {
                CHECK(call["name"] == "js_sandbox");
                std::string a = "4", b = "2";
                push(AGENT_EV_INP_TYPE_TOOL_CHUNK, id, NO_JSON, &a);
                push(AGENT_EV_INP_TYPE_TOOL_CHUNK, id, NO_JSON, &b);
                push(AGENT_EV_INP_TYPE_TOOL_END, id, NO_JSON);
                return;
            }
            push(AGENT_EV_INP_TYPE_TOOL_END, id, NO_JSON, &result);
        }
    }

    // route one outgoing message; returns false if it belongs to another session
    bool on_message(const json & m) {
        if (m.contains("sess") && m["sess"] != sess) {
            return false;
        }
        std::string type = m["type"];
        if (type == "event") {
            const auto & ev = m["event"];
            events.push_back(ev);
            if (ev["type"] == "inbox_delivered") {
                history.push_back(ev["message"]);
            } else if (ev["type"] == "message") {
                json msg = {{"role", "assistant"}, {"content", ev["content"]}};
                if (ev.contains("tool_calls")) {
                    msg["tool_calls"] = ev["tool_calls"];
                }
                if (ev.contains("reasoning")) {
                    msg["reasoning_content"] = ev["reasoning"];
                }
                history.push_back(std::move(msg));
            } else if (ev["type"] == "tool_result") {
                history.push_back({{"role", "tool"}, {"tool_call_id", ev["tool_call"]["id"]}, {"content", ev["result"]["content"]}});
            }
        } else if (type == "close") {
            closed.push_back(m["id"]);
        } else if (type == "error") {
            errors.push_back(m);
        } else {
            answer_req(m);
        }
        return true;
    }

    void drive() {
        while (const agent_ev_out * out = agent_tick(c)) {
            CHECK(on_message(to_json(out)));
        }
    }

    void start(const json & messages) {
        history = messages;
        if (sess == 0) {
            sess = push_msg(c, AGENT_EV_INP_TYPE_SESS_NEW, 0, 0, {{"config", cfg}});
            CHECK(sess > 0);
        }
        push(AGENT_EV_INP_TYPE_SESS_RUN, 0, NO_JSON);
    }

    void run(const json & messages) {
        start(messages);
        drive();
    }

    int add(const char * text, const char * delivery = "steer", bool synthetic = false) {
        return push_msg(c, AGENT_EV_INP_TYPE_INBOX_ADD, sess, 0, {
            {"message", {{"role", "user"}, {"content", text}}}, {"delivery", delivery}, {"synthetic", synthetic},
        });
    }

    std::vector<json> of_type(const std::string & type) const {
        std::vector<json> out;
        for (const auto & e : events) {
            if (e["type"] == type) {
                out.push_back(e);
            }
        }
        return out;
    }

    std::string text() const {
        std::string out;
        for (const auto & e : of_type("text")) {
            out += e["delta"].get<std::string>();
        }
        return out;
    }

    json last() const { return events.back(); }
};

static const json USER_MSG = json::array({{{"role", "user"}, {"content", "hi"}}});
static json tool(const char * name, bool write) {
    json fn = {{"name", name}, {"parameters", {{"type", "object"}}}};
    return {{"definition", {{"type", "function"}, {"function", fn}}}, {"permissions", {{"write", write}}}};
}

static const json CFG_TOOLS = {{"tools", {tool("read_file", false), tool("write_file", true)}}};

static void test_text_only() {
    fake_host h({{"model", "m"}, {"params", {{"temperature", 0.5}}}});
    h.responses.push_back({
        delta({{"reasoning_content", "think"}}),
        delta({{"content", "Hel"}}),
        delta({{"content", "lo"}}, "stop"),
    });
    h.run(USER_MSG);

    CHECK(h.text() == "Hello");
    CHECK(h.of_type("reasoning").size() == 1);
    CHECK(h.of_type("model").size() == 1);
    CHECK(h.requests[0]["model"] == "m");
    CHECK(h.requests[0]["temperature"] == 0.5);
    CHECK(h.requests[0]["stream"] == true);
    CHECK(!h.requests[0].contains("tools"));
    auto msgs = h.of_type("message");
    CHECK(msgs.size() == 1 && msgs[0]["final"] == true && msgs[0]["content"] == "Hello");
    CHECK(h.last()["type"] == "done" && h.last()["reason"] == "complete");
    CHECK(h.closed.empty());
}

static void test_tool_call() {
    fake_host h(CFG_TOOLS);
    h.fs["a.txt"] = "hello\nworld\n";
    // arguments split across chunks
    h.responses.push_back({
        tool_call_delta(0, "call_1", "read_file", "{\"path\":"),
        tool_call_delta(0, nullptr, nullptr, "\"a.txt\"}"),
        delta(json::object(), "tool_calls"),
    });
    h.responses.push_back({delta({{"content", "done"}}, "stop")});
    h.run(USER_MSG);

    CHECK(h.requests.size() == 2);
    CHECK(h.requests[0]["tools"].size() == 2);
    const json & msgs = h.requests[1]["messages"];
    CHECK(msgs.size() == 3);
    CHECK(msgs[1]["role"] == "assistant" && msgs[1]["tool_calls"][0]["function"]["arguments"] == "{\"path\":\"a.txt\"}");
    CHECK(msgs[2]["role"] == "tool" && msgs[2]["tool_call_id"] == "call_1" && msgs[2]["content"] == "hello\nworld\n");
    CHECK(h.of_type("tool_call").size() == 1);
    CHECK(h.of_type("tool_result")[0]["result"]["is_error"] == false);
    CHECK(h.text() == "done");
    CHECK(h.last()["reason"] == "complete");
}

static void test_edit_permission() {
    for (bool allow : {false, true}) {
        json cfg = {{"tools", {tool("edit_file", true)}}, {"ask_permission", true}};
        fake_host h(cfg);
        h.answer = allow ? "allow_once" : "reject_once";
        h.responses.push_back({tool_call_delta(0, "c1", "edit_file", R"({"path":"a.txt","edits":[{"old_text":"1","new_text":"2"}]})")});
        h.responses.push_back({delta({{"content", "ok"}}, "stop")});
        h.run(USER_MSG);

        auto res = h.of_type("tool_result");
        CHECK(res.size() == 1);
        CHECK(res[0]["result"]["is_error"] == !allow);
        CHECK(h.tool_reqs.size() == (allow ? 1u : 0u));
        if (allow) {
            CHECK(h.tool_reqs[0]["args"] == json::parse(R"({"path":"a.txt","edits":[{"old_text":"1","new_text":"2"}]})"));
            CHECK(res[0]["result"]["content"] == "Applied 1 edit(s)");
        }
    }
}

static void test_wrapper_tool() {
    auto js = tool("js_sandbox", true);
    js["definition"]["function"]["parameters"]["properties"] = {{"code", {{"type", "string"}}}};
    fake_host h({{"tools", {js}}, {"ask_permission", true}});
    h.responses.push_back({tool_call_delta(0, "c1", "js_sandbox", R"({"code":"6*7"})")});
    h.responses.push_back({delta({{"content", "ok"}}, "stop")});
    h.run(USER_MSG);
    CHECK(h.requests[0]["tools"] == json::array({js["definition"]}));
    CHECK(h.n_prompts == 1 && h.tool_reqs.size() == 1);
    CHECK(h.tool_reqs[0]["name"] == "js_sandbox" && h.tool_reqs[0]["tool_call_id"] == "c1");
    CHECK(h.tool_reqs[0]["args"]["code"] == "6*7");
    auto updates = h.of_type("tool_update");
    CHECK(updates.size() == 2 && updates[1]["content"] == "42");
    CHECK(h.requests[1]["messages"][2]["content"] == "42");
}

static void test_inbox() {
    fake_host h(CFG_TOOLS);
    h.stall = true;
    h.fs["a"] = "file";
    h.responses.push_back({tool_call_delta(0, "tc", "read_file", R"({"path":"a"})")});
    h.run(USER_MSG);
    int q1 = h.add("later", "queue");
    int a = h.add("first", "queue");
    int b = h.add("second");
    int q2 = h.add("last");
    int drop = h.add("ignore");
    h.push(AGENT_EV_INP_TYPE_INBOX_UPDATE, a, {{"delivery", "steer"}});
    h.push(AGENT_EV_INP_TYPE_INBOX_UPDATE, q2, {{"delivery", "queue"}});
    h.push(AGENT_EV_INP_TYPE_INBOX_CANCEL, drop, NO_JSON);
    h.drive();
    CHECK(h.requests.size() == 1 && h.closed.empty());
    CHECK(h.of_type("inbox_added").size() == 5 && h.of_type("inbox_updated").size() == 2);
    CHECK(h.of_type("inbox_cancelled").at(0)["id"] == drop);
    CHECK(h.of_type("inbox_delivered").empty());
    h.stall = false;
    for (auto text : {"answer", "follow-up", "final"}) {
        h.responses.push_back({delta({{"content", text}}, "stop")});
    }
    h.push(AGENT_EV_INP_TYPE_INF_END, h.inf, NO_JSON);
    h.drive();
    auto delivered = h.of_type("inbox_delivered");
    CHECK(delivered.size() == 4 && delivered[0]["id"] == a && delivered[1]["id"] == b);
    CHECK(delivered[2]["id"] == q1 && delivered[3]["id"] == q2);
    CHECK(h.requests.size() == 4);
    const auto & msgs = h.requests[3]["messages"];
    CHECK(msgs.size() == 9 && msgs[2]["role"] == "tool" && msgs[2]["content"] == "file");
    CHECK(msgs[3]["content"] == "first" && msgs[4]["content"] == "second");
    CHECK(msgs[5]["content"] == "answer" && msgs[6]["content"] == "later");
    CHECK(msgs[7]["content"] == "follow-up" && msgs[8]["content"] == "last");
    h.push(AGENT_EV_INP_TYPE_INBOX_CANCEL, a, NO_JSON);
    h.drive();
    CHECK(h.errors.size() == 1);
}

static void test_inbox_idle() {
    fake_host h({});
    h.responses.push_back({delta({{"content", "done"}}, "stop")});
    h.run(USER_MSG);
    int id = h.add("cancel me");
    h.push(AGENT_EV_INP_TYPE_INBOX_CANCEL, id, NO_JSON);
    h.drive();
    CHECK(h.requests.size() == 1);
    h.responses.push_back({delta({{"content", "resumed"}}, "stop")});
    h.add("job finished", "steer", true);
    h.drive();
    CHECK(h.of_type("inbox_added").back()["synthetic"] == true);
    const auto & msgs = h.requests.at(1)["messages"];
    CHECK(msgs.size() == 3 && msgs[1]["content"] == "done");
    CHECK(msgs[2]["content"] == "job finished" && !msgs[2].contains("synthetic"));
}

static void test_context_overflow() {
    fake_host h({});
    h.responses.push_back({{{"error", {{"type", "exceed_context_size_error"}, {"message", "too long"}}}}});
    h.run(USER_MSG);
    CHECK(h.last()["type"] == "error");
    CHECK(h.last()["code"] == "context_overflow");
    CHECK(h.last()["message"] == "too long");
}

static void test_cancel() {
    fake_host h({});
    h.stall = true;
    h.responses.push_back({delta({{"content", "partial"}})});
    h.run(USER_MSG);
    CHECK(h.text() == "partial");
    CHECK(h.closed.empty());

    h.push(AGENT_EV_INP_TYPE_SESS_CANCEL, 0, NO_JSON);
    h.drive();
    CHECK(h.closed.size() == 1);
    CHECK(h.last()["type"] == "done" && h.last()["reason"] == "aborted");

    // the session can run again
    h.stall = false;
    h.responses.push_back({delta({{"content", "again"}}, "stop")});
    h.events.clear();
    h.run(USER_MSG);
    CHECK(h.text() == "again");
}

// allow_always / reject_always: asked once per tool, kept across runs of the session
static void test_remembered_permission() {
    for (bool allow : {false, true}) {
        json cfg = CFG_TOOLS;
        cfg["ask_permission"] = true;
        fake_host h(cfg);
        h.answer = allow ? "allow_always" : "reject_always";
        for (int run = 0; run < 2; run++) {
            h.responses.push_back({tool_call_delta(0, "c1", "write_file", R"({"path":"a.txt","content":"x"})")});
            h.responses.push_back({delta({{"content", "ok"}}, "stop")});
            h.run(USER_MSG);
        }
        CHECK(h.n_prompts == 1);
        auto res = h.of_type("tool_result");
        CHECK(res.size() == 2);
        CHECK(res[1]["result"]["is_error"] == !allow);
        CHECK(h.fs.count("a.txt") == (allow ? 1u : 0u));
    }
}

static void test_turn_limit_and_unknown_tool() {
    json cfg = CFG_TOOLS;
    cfg["max_turns"] = 1;
    fake_host h(cfg);
    h.responses.push_back({tool_call_delta(0, "c1", "nope", "{}")});
    h.run(USER_MSG);
    auto res = h.of_type("tool_result");
    CHECK(res.size() == 1 && res[0]["result"]["is_error"] == true);
    CHECK(h.last()["reason"] == "turn_limit");
}

static void test_duplicate_tool() {
    fake_host h({{"tools", {tool("x", false), tool("x", true)}}});
    h.sess = push_msg(h.c, AGENT_EV_INP_TYPE_SESS_NEW, 0, 0, {{"config", h.cfg}});
    h.drive();
    CHECK(h.errors.size() == 1 && h.requests.empty());
}

static void test_cancel_tool_history() {
    fake_host h(CFG_TOOLS);
    h.responses.push_back({
        tool_call_delta(0, "a", "read_file", R"({"path":"a"})"),
        tool_call_delta(1, "b", "read_file", R"({"path":"b"})"),
    });
    h.start(USER_MSG);
    while (const auto * out = agent_tick(h.c)) {
        if (out->type == AGENT_EV_OUT_TYPE_TOOL_REQ) {
            h.push(AGENT_EV_INP_TYPE_SESS_CANCEL, 0, NO_JSON);
            break;
        }
        CHECK(h.on_message(to_json(out)));
    }
    h.drive();
    CHECK(h.closed.size() == 1 && h.last()["reason"] == "aborted");
    h.responses.push_back({delta({{"content", "ok"}}, "stop")});
    h.add("continue");
    h.drive();
    const auto & msgs = h.requests.at(1)["messages"];
    CHECK(msgs.size() == 5 && msgs[1]["tool_calls"].size() == 2);
    CHECK(msgs[2]["tool_call_id"] == "a" && msgs[3]["tool_call_id"] == "b");
    CHECK(msgs[4]["content"] == "continue");
}

// two sessions in one context, their requests answered in interleaved order
static void test_two_sessions() {
    agent_ctx * c = agent_init();
    {
        fake_host a({}, c);
        fake_host b({}, c);
        a.stall = b.stall = true;
        a.responses.push_back({delta({{"content", "A1"}})});
        b.responses.push_back({delta({{"content", "B1"}})});
        a.start(USER_MSG);
        b.start(USER_MSG);
        CHECK(a.sess != b.sess);

        std::vector<int> inf_ids;
        while (const agent_ev_out * out = agent_tick(c)) {
            json m = to_json(out);
            if (m["type"] == "inf_req") {
                inf_ids.push_back(m["id"]);
            }
            if (!a.on_message(m)) {
                CHECK(b.on_message(m));
            }
        }
        CHECK(a.text() == "A1" && b.text() == "B1");
        CHECK(inf_ids.size() == 2 && inf_ids[0] != inf_ids[1]);

        // end b first, then a
        a.push(AGENT_EV_INP_TYPE_INF_CHUNK, inf_ids[1], delta({{"content", "B2"}}, "stop"));
        a.push(AGENT_EV_INP_TYPE_INF_END, inf_ids[1], NO_JSON);
        a.push(AGENT_EV_INP_TYPE_INF_END, inf_ids[0], NO_JSON);
        while (const agent_ev_out * out = agent_tick(c)) {
            json m = to_json(out);
            if (!a.on_message(m)) {
                CHECK(b.on_message(m));
            }
        }
        CHECK(a.text() == "A1" && b.text() == "B1B2");
        CHECK(a.last()["reason"] == "complete" && b.last()["reason"] == "complete");

        // a message for an unknown session, an outgoing type pushed in, invalid JSON
        push_msg(c, AGENT_EV_INP_TYPE_SESS_CANCEL, 9999, 0, NO_JSON);
        const agent_ev_out * out = agent_tick(c);
        CHECK(out && out->type == AGENT_EV_OUT_TYPE_INP_ERROR);
        agent_ev_inp bad{};
        bad.type = AGENT_EV_INP_TYPE_SESS_RUN;
        bad.sess = a.sess;
        bad.json = "not json";
        CHECK(agent_push(c, &bad) == 0);
        out = agent_tick(c);
        CHECK(out && out->type == AGENT_EV_OUT_TYPE_INP_ERROR);
        CHECK(agent_tick(c) == nullptr);
    }
    agent_free(c);
}

static void test_request_options() {
    fake_host h(CFG_TOOLS);
    h.sess = push_msg(h.c, AGENT_EV_INP_TYPE_SESS_NEW, 0, 0, {{"config", h.cfg}});
    h.push(AGENT_EV_INP_TYPE_INBOX_ADD, 0, {
        {"message", {{"role", "user"}, {"content", "first"}}}, {"tools", {"read_file"}}, {"sampling", {{"temperature", 0.25}}},
    });
    h.add("second", "queue");
    h.responses.push_back({tool_call_delta(0, "c1", "write_file", R"({"path":"x","content":"bad"})")});
    h.responses.push_back({delta({{"content", "done"}}, "stop")});
    h.responses.push_back({delta({{"content", "next"}}, "stop")});
    h.drive();
    CHECK(h.requests.size() == 3 && h.tool_reqs.empty());
    for (int i = 0; i < 2; ++i) {
        CHECK(h.requests[i]["temperature"] == 0.25 && h.requests[i]["tools"].size() == 1);
    }
    CHECK(h.requests[2]["tools"].size() == CFG_TOOLS.at("tools").size());
    CHECK(h.requests[2] != h.requests[1] && h.requests[2]["temperature"] != 0.25);
}

#ifndef __EMSCRIPTEN__
static void test_producers() {
    auto c = agent_init();
    std::vector<std::thread> producers;
    constexpr int count = 500;
    for (int i = 0; i < 4; ++i) {
        producers.emplace_back([=] {
            for (int j = 0; j < count; ++j) {
                auto id = push_msg(c, AGENT_EV_INP_TYPE_SESS_NEW, 0, 0, NO_JSON);
                push_msg(c, AGENT_EV_INP_TYPE_SESS_FREE, id, 0, NO_JSON);
            }
        });
    }
    int freed = 0;
    while (freed < 4 * count) {
        if (auto out = agent_tick(c)) {
            CHECK(out->type == AGENT_EV_OUT_TYPE_SESS_FREED);
            ++freed;
        }
    }
    for (auto & thread : producers) {
        thread.join();
    }
    CHECK(!agent_tick(c));
    agent_free(c);
}
#endif

int main() {
#ifndef __EMSCRIPTEN__
    test_producers();
#endif
    test_request_options();
    test_text_only();
    test_tool_call();
    test_edit_permission();
    test_wrapper_tool();
    test_inbox();
    test_inbox_idle();
    test_context_overflow();
    test_cancel();
    test_cancel_tool_history();
    test_remembered_permission();
    test_duplicate_tool();
    test_two_sessions();
    test_turn_limit_and_unknown_tool();
    printf("all tests passed\n");
    return 0;
}
