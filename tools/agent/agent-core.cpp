#include "agent-core.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <deque>
#include <iterator>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

// the core has no I/O of its own: the host answers every request (see agent-core.h)
// it must not use platform APIs (files, processes, network, threads); CMakeLists.txt checks the includes

using json = nlohmann::ordered_json;

namespace agent {

struct ctx;

//
// tools
//

struct tool_call {
    std::string id;
    std::string name;
    std::string arguments;

    json to_json() const {
        return {{"id", id}, {"type", "function"}, {"function", {{"name", name}, {"arguments", arguments}}}};
    }
};

struct tool_result {
    std::string content;
    bool        is_error = false;
};

//
// session
//

struct turn_output {
    std::string            content;
    std::string            reasoning;
    std::string            finish_reason;
    std::string            completion_id;
    std::string            model_name;
    std::vector<tool_call> calls;
};

enum class sess_state {
    IDLE,       // no run, or the run ended
    STREAMING,  // waiting for the model (inf request)
    PERMISSION, // waiting for the user (ui request)
    TOOL,       // waiting for the host to finish the tool
    CONTEXT,
    COMPACTING,
};

struct session {
    ctx * c  = nullptr;
    int   id = 0;

    // config
    std::string model;
    json        params = json::object();
    int         max_turns      = 0; // 0 = no limit
    bool        ask_permission = false;
    json        compaction;
    json        plan;
    std::string after_compact;
    bool        retried = false;
    int64_t     context_size = 0;
    int64_t     used = 0;
    json        tools = json::array();
    std::map<std::string, bool> tool_writes;

    // allow_always / reject_always answers, by tool name; kept across runs
    std::map<std::string, bool> remembered;

    // run state
    sess_state                state       = sess_state::IDLE;
    int                       pending     = 0; // id of the open request, 0 = none
    bool                      interrupted = false;
    struct inbox_item {
        int  id;
        bool steer;
        bool synthetic;
        json message;
        json overrides;
    };
    json overrides = json::object();
    std::deque<inbox_item> inbox;
    bool wake = false;
    int                       turn = 0;
    turn_output               out;
    size_t                    call_idx = 0;
    json                      call_args;
    std::string               tool_output;

    bool running() const { return state != sess_state::IDLE; }

    void start();
    void skip_calls();
    void change_inbox(agent_ev_inp_type type, int item_id, json body);
    bool deliver(bool idle);
    void stop(); // close the open request, drop the run state
    void cancel();
    void on_answer(agent_ev_inp_type type, json item);

    // steps of the loop
    void next_turn();
    void infer();
    void check_context(const std::string & action);
    void compact(json stats);
    void resume();
    void on_chunk(const json & chunk);
    void end_turn(const json & error);
    void next_call();
    void start_tool();
    void finish_call(const tool_result & res);
    void fail_run(const std::string & message, const char * code = nullptr);
    void fail_stream(const json & err);

    void emit(json ev, int item_id = 0);
    json message_event(bool final, bool with_calls) const;
    void send(agent_ev_out_type kind, json req);
};

// a pushed message, copied
struct in_msg {
    in_msg * next = nullptr;
    agent_ev_inp_type type;
    int         sess = 0;
    int         re   = 0;
    bool        has_json = false;
    std::string json;
    bool        has_raw = false;
    std::string raw;
};

// a message for agent_tick
struct out_msg {
    agent_ev_out_type type;
    int               sess  = 0;
    int               id    = 0;
    bool              has_json = false;
    std::string       json;
    bool              has_raw = false;
    std::string       raw;
};

// an open request
struct request {
    int               sess = 0;
    agent_ev_out_type kind;
};

struct ctx {
    std::atomic<in_msg *> inbox{nullptr};
    in_msg * ready = nullptr;
    std::atomic<int>   next_id{1};

    ~ctx() {
        while (auto msg = pop()) {}
    }

    std::unique_ptr<in_msg> pop() {
        if (!ready) {
            // only the consumer walks the detached batch, in FIFO order
            auto head = inbox.exchange(nullptr, std::memory_order_acquire);
            while (head) {
                auto next = head->next;
                head->next = ready;
                ready = head;
                head = next;
            }
        }
        std::unique_ptr<in_msg> msg(ready);
        if (msg) {
            ready = msg->next;
        }
        return msg;
    }

    std::deque<out_msg>                     outbox;
    out_msg                                 last;
    agent_ev_out                            last_out{};
    std::map<int, request>                  requests;
    std::map<int, std::unique_ptr<session>> sessions;

    void out(out_msg m) { outbox.push_back(std::move(m)); }
    void out_error(const std::string & message);
    int  open(session & s, agent_ev_out_type kind, json req);
    void close(int id);
    void handle(in_msg msg);
    void new_session(int id, const json & cfg);
    void answer(in_msg msg);
};

static const char * EXCEED_CONTEXT_SIZE_ERROR = "exceed_context_size_error";
static const char * INTERRUPTED_TOOL_RESULT   = "Tool execution was interrupted by a new user message.";
static const char * DENIED_TOOL_RESULT        = "Error: the user denied this tool call";

static const char * const EVENT_TYPES[] = {
    "turn_start", "turn_end", "text", "reasoning", "tool_call_delta", "timings", "model",
    "completion_id", "message", "tool_call", "tool_update", "tool_result", "done", "error",
    "inbox_added", "inbox_delivered", "inbox_cancelled", "inbox_updated", "sess_freed", "compacted",
};
static_assert(std::size(EVENT_TYPES) == AGENT_EV_OUT_TYPE_COMPACTED - AGENT_EV_OUT_TYPE_TURN_START + 1, "EVENT_TYPES must follow agent_ev_out_type");

template <size_t N>
static int index_of(const char * const (&names)[N], const std::string & name) {
    for (size_t i = 0; i < N; i++) {
        if (name == names[i]) {
            return (int) i;
        }
    }
    return -1;
}

static std::string error_text(const json & err) {
    if (err.is_string()) {
        return err.get<std::string>();
    }
    if (err.is_object() && err.contains("message") && err["message"].is_string()) {
        return err["message"];
    }
    return err.dump();
}

//
// requests and outputs
//

int ctx::open(session & s, agent_ev_out_type kind, json req) {
    int id = next_id++;

    out_msg m;
    m.sess     = s.id;
    m.id       = id;
    m.has_json = true;

    m.type = kind;
    m.json = req.dump(-1, ' ', false, json::error_handler_t::replace);
    requests[id] = {s.id, kind};
    out(std::move(m));
    return id;
}

// the core gives up a request before its answer: tell the host to stop it
void ctx::close(int id) {
    auto it = requests.find(id);
    if (it == requests.end()) {
        return;
    }
    out_msg m;
    m.type = AGENT_EV_OUT_TYPE_CLOSE;
    m.sess = it->second.sess;
    m.id   = id;
    requests.erase(it);
    out(std::move(m));
}

void ctx::out_error(const std::string & message) {
    out_msg m;
    m.type     = AGENT_EV_OUT_TYPE_INP_ERROR;
    m.has_json = true;
    m.json     = json{{"message", message}}.dump();
    out(std::move(m));
}

void session::send(agent_ev_out_type kind, json req) {
    pending = c->open(*this, kind, std::move(req));
}

// text deltas and tool output go out as raw bytes, the rest of the event as JSON
void session::emit(json ev, int item_id) {
    out_msg m;
    m.id = item_id;
    m.type = (agent_ev_out_type) (AGENT_EV_OUT_TYPE_TURN_START + index_of(EVENT_TYPES, ev.at("type").get<std::string>()));
    m.sess = id;
    ev.erase("type");
    const char * raw_key = m.type == AGENT_EV_OUT_TYPE_TEXT || m.type == AGENT_EV_OUT_TYPE_REASONING ? "delta"
                         : m.type == AGENT_EV_OUT_TYPE_TOOL_UPDATE ? "content" : nullptr;
    if (raw_key) {
        m.has_raw = true;
        m.raw     = ev.at(raw_key).get<std::string>();
        ev.erase(raw_key);
    }
    if (!ev.empty()) {
        m.has_json = true;
        m.json     = ev.dump(-1, ' ', false, json::error_handler_t::replace);
    }
    c->out(std::move(m));
}

json session::message_event(bool final, bool with_calls) const {
    json ev = {{"type", "message"}, {"content", out.content}, {"final", final}};
    if (!out.reasoning.empty()) {
        ev["reasoning"] = out.reasoning;
    }
    if (with_calls && !out.calls.empty()) {
        json calls = json::array();
        for (const auto & tc : out.calls) {
            calls.push_back(tc.to_json());
        }
        ev["tool_calls"] = calls;
    }
    return ev;
}

//
// the loop: each step sends one request, or ends the run
//
// IDLE -> next_turn -> STREAMING -> end_turn -> next_call -> [PERMISSION] -> TOOL -> finish_call -> next_call ...
//                                            \-> no tool call: done                                      \-> all calls done: next_turn
//

void session::change_inbox(agent_ev_inp_type type, int item_id, json body) {
    if (type != AGENT_EV_INP_TYPE_INBOX_ADD) {
        auto it = std::find_if(inbox.begin(), inbox.end(), [&](const inbox_item & item) { return item.id == item_id; });
        if (it == inbox.end()) {
            c->out_error("no pending inbox item " + std::to_string(item_id) + " in session " + std::to_string(id));
            return;
        }
        if (type == AGENT_EV_INP_TYPE_INBOX_CANCEL) {
            inbox.erase(it);
            emit({{"type", "inbox_cancelled"}}, item_id);
            return;
        }
        const auto & delivery = body.at("delivery");
        if (delivery != "steer" && delivery != "queue") {
            throw std::invalid_argument("invalid inbox delivery");
        }
        it->steer = delivery == "steer";
        emit({{"type", "inbox_updated"}, {"delivery", delivery}, {"synthetic", it->synthetic}}, item_id);
        wake = true;
        return;
    }

    auto & message = body.at("message");
    if (message.value("role", "") != "user" || !message.contains("content") ||
        (!message["content"].is_string() && !message["content"].is_array())) {
        throw std::invalid_argument("expected a user message with content");
    }
    const auto delivery = body.value("delivery", "steer");
    if (delivery != "steer" && delivery != "queue") {
        throw std::invalid_argument("invalid inbox delivery");
    }
    bool synthetic = body.value("synthetic", false);
    json options = json::object();
    if (body.contains("sampling")) {
        options = body.at("sampling");
        if (!options.is_object() || options.contains("messages") || options.contains("tools")) {
            throw std::invalid_argument("invalid sampling options");
        }
    }
    if (body.contains("tools")) {
        const auto & names = body.at("tools");
        if (!names.is_array()) {
            throw std::invalid_argument("expected tool names");
        }
        options["tools"] = json::array();
        for (const auto & def : tools) {
            if (std::find(names.begin(), names.end(), def.at("function").at("name")) != names.end()) {
                options["tools"].push_back(def);
            }
        }
        if (options["tools"].size() != names.size()) {
            throw std::invalid_argument("unknown or duplicate tool");
        }
    }
    emit({{"type", "inbox_added"}, {"message", message}, {"delivery", delivery}, {"synthetic", synthetic}}, item_id);
    inbox.push_back({item_id, delivery == "steer", synthetic, std::move(message), std::move(options)});
    wake = true;
}

bool session::deliver(bool idle) {
    bool delivered = false;
    for (auto it = inbox.begin(); it != inbox.end();) {
        if (!it->steer) {
            ++it;
            continue;
        }
        if (idle && !delivered && !it->synthetic) {
            overrides = std::move(it->overrides);
        }
        emit({{"type", "inbox_delivered"}, {"message", std::move(it->message)}}, it->id);
        it = inbox.erase(it);
        delivered = true;
    }
    if (idle && !delivered && !inbox.empty()) {
        overrides = std::move(inbox.front().overrides);
        emit({{"type", "inbox_delivered"}, {"message", std::move(inbox.front().message)}}, inbox.front().id);
        inbox.pop_front();
        delivered = true;
    }
    wake = !inbox.empty();
    return delivered;
}

void session::start() {
    interrupted = false;
    turn        = 0;
    next_turn();
}

void session::stop() {
    if (pending) {
        c->close(pending);
        pending = 0;
    }
    if (state == sess_state::TOOL || state == sess_state::PERMISSION) {
        skip_calls();
    }
    wake = false;
    tool_output.clear();
    state = sess_state::IDLE;
}

void session::cancel() {
    wake = false;
    if (!running()) {
        return;
    }
    stop();
    emit({{"type", "done"}, {"reason", "aborted"}});
}

void session::fail_run(const std::string & message, const char * code) {
    if (state == sess_state::STREAMING && (!out.content.empty() || !out.reasoning.empty())) {
        emit(message_event(true, false));
    }
    stop();
    json ev = {{"type", "error"}, {"message", message}};
    if (code) {
        ev["code"] = code;
    }
    emit(ev);
}

static json compact_plan(const json & stats) {
    static const char * prompt = R"(Summarize this conversation so it can continue seamlessly in a fresh context, for the assistant that will resume it. If it opens with an earlier summary, carry over everything in it that still holds. Use these sections, leaving out any that would be empty:

## Goal
## Constraints and preferences
## Progress
### Done
### In progress
### Blocked
## Key decisions
## Next steps
## Critical context

Say what was learned from the files that matter and what changed in them. Be brief and concrete. Return ONLY the summary.)";
    const int64_t window = stats.value("context", 0);
    const int64_t limit = stats.value("max_tokens", 0);
    const int budget = stats.value("budget", 80);
    int64_t threshold = window * budget / 100;
    if (limit > 0 && limit < window) {
        threshold = std::min(threshold, window - limit);
    }
    const auto & steps = stats.at("steps");
    const bool overflow = stats.value("overflow", false);
    const int max_keep = overflow ? std::min(1, stats.value("preserve", 10)) : stats.value("preserve", 10);
    int64_t tokens = 0;
    int kept = 0;
    for (auto it = steps.rbegin(); it != steps.rend() && kept < max_keep; ++it) {
        tokens += it->get<int>();
        if (window > 0 && tokens > window / 5) {
            break;
        }
        ++kept;
    }
    if (overflow && kept && steps.size() == 1) {
        kept = 0;
    }
    if (stats.value("pending_user", false)) {
        kept = std::max(kept, 1);
    }
    auto instruction = stats.value("prompt", "");
    bool due = overflow || stats.value("manual", false) ||
               (window > 0 && budget > 0 && stats.value("used", int64_t(0)) >= threshold);
    return {{"kept", kept}, {"threshold", threshold}, {"due", due}, {"compact", due && steps.size() > size_t(kept)},
            {"prompt", instruction.find_first_not_of(" \n\r\t") == std::string::npos ? prompt : instruction}};
}

void session::check_context(const std::string & action) {
    after_compact = action;
    if (action != "manual" && (compaction.is_null() || !compaction.value("enabled", true))) {
        resume();
        return;
    }
    state = sess_state::CONTEXT;
    send(AGENT_EV_OUT_TYPE_CONTEXT_REQ, json::object());
}

void session::compact(json stats) {
    stats.update(compaction);
    stats["context"] = context_size;
    stats["max_tokens"] = overrides.value("max_tokens", params.value("max_tokens", 0));
    stats["manual"] = after_compact == "manual";
    stats["overflow"] = after_compact == "retry";
    if (used > 0) {
        stats["used"] = used + stats.value("extra", int64_t(0));
    }
    plan = compact_plan(stats);
    if (!plan.at("compact").get<bool>()) {
        if (after_compact == "manual" || after_compact == "retry") {
            fail_run("No earlier steps to compact");
        } else {
            resume();
        }
        return;
    }
    state = sess_state::COMPACTING;
    out = turn_output();
    plan["model"] = model;
    send(AGENT_EV_OUT_TYPE_COMPACT_REQ, plan);
}

void session::resume() {
    if (after_compact == "infer" || after_compact == "retry") {
        infer();
    } else {
        state = sess_state::IDLE;
        emit({{"type", "done"}, {"reason", after_compact == "manual" ? "compacted" : after_compact}});
    }
}

void session::fail_stream(const json & err) {
    bool overflow = err.is_object() && err.value("type", "") == EXCEED_CONTEXT_SIZE_ERROR;
    if (overflow && state == sess_state::STREAMING && !retried && !compaction.is_null() && compaction.value("enabled", true)) {
        if (pending) {
            c->close(pending);
        }
        retried = true;
        check_context("retry");
        return;
    }
    fail_run(error_text(err), overflow ? "context_overflow" : nullptr);
}

void session::next_turn() {
    if (deliver(false)) {
        turn = 0;
    }
    if (max_turns > 0 && turn >= max_turns) {
        state = sess_state::IDLE;
        emit({{"type", "done"}, {"reason", "turn_limit"}});
        return;
    }
    turn++;
    emit({{"type", "turn_start"}, {"turn", turn}});
    retried = false;
    check_context("infer");
}

void session::infer() {
    out = turn_output();

    json body = params;
    body.update(overrides);
    body["stream"]   = true;
    if (!model.empty()) {
        body["model"] = model;
    }
    if (overrides.contains("tools")) {
        if (body.at("tools").empty()) {
            body.erase("tools");
        }
    } else if (!tools.empty()) {
        body["tools"] = tools;
    }
    state = sess_state::STREAMING;
    send(AGENT_EV_OUT_TYPE_INF_REQ, std::move(body));
}

void session::on_chunk(const json & chunk) {
    if (chunk.contains("error")) {
        fail_stream(chunk["error"]);
        return;
    }
    if (state == sess_state::COMPACTING) {
        if (chunk.contains("choices") && !chunk.at("choices").empty()) {
            const auto & choice = chunk.at("choices").at(0);
            const auto & delta = choice.at("delta");
            if (delta.contains("content") && delta.at("content").is_string()) {
                out.content += delta.at("content").get<std::string>();
            }
            if (choice.value("finish_reason", json()) == "length" || delta.contains("tool_calls")) {
                fail_run("Incomplete compaction summary");
            }
        }
        return;
    }
    if (chunk.contains("timings") && chunk.at("timings").is_object()) {
        const auto & timings = chunk.at("timings");
        context_size = timings.value("n_ctx", context_size);
        used = timings.value("prompt_n", int64_t(0)) + timings.value("cache_n", int64_t(0)) + timings.value("predicted_n", int64_t(0));
    }
    if (chunk.contains("id") && chunk["id"].is_string() && chunk["id"] != out.completion_id) {
        out.completion_id = chunk["id"];
        emit({{"type", "completion_id"}, {"id", out.completion_id}});
    }
    if (chunk.contains("model") && chunk["model"].is_string() && chunk["model"] != out.model_name) {
        out.model_name = chunk["model"];
        emit({{"type", "model"}, {"model", out.model_name}});
    }
    if (chunk.contains("choices") && !chunk["choices"].empty()) {
        const json & choice = chunk["choices"][0];
        const json   delta  = choice.value("delta", json::object());

        std::string reasoning = delta.contains("reasoning_content") && delta["reasoning_content"].is_string()
            ? delta["reasoning_content"].get<std::string>()
            : (delta.contains("reasoning") && delta["reasoning"].is_string() ? delta["reasoning"].get<std::string>() : "");
        if (!reasoning.empty()) {
            out.reasoning += reasoning;
            emit({{"type", "reasoning"}, {"delta", reasoning}});
        }
        if (delta.contains("content") && delta["content"].is_string()) {
            std::string text = delta["content"];
            if (!text.empty()) {
                out.content += text;
                emit({{"type", "text"}, {"delta", text}});
            }
        }
        if (delta.contains("tool_calls") && delta["tool_calls"].is_array() && !delta["tool_calls"].empty()) {
            for (const auto & d : delta["tool_calls"]) {
                // same rule as ui/lib/harness: without an index, an id opens a new call
                bool has_id = d.contains("id") && d["id"].is_string() && !d["id"].get<std::string>().empty();
                size_t idx = d.contains("index") ? d["index"].get<size_t>()
                           : (has_id || out.calls.empty() ? out.calls.size() : out.calls.size() - 1);
                if (idx >= out.calls.size()) {
                    out.calls.resize(idx + 1);
                }
                tool_call & c = out.calls[idx];
                if (has_id) {
                    c.id = d["id"];
                }
                if (d.contains("function")) {
                    const json & f = d["function"];
                    if (f.contains("name") && f["name"].is_string()) {
                        c.name += f["name"].get<std::string>();
                    }
                    if (f.contains("arguments") && f["arguments"].is_string()) {
                        c.arguments += f["arguments"].get<std::string>();
                    }
                }
            }
            json calls = json::array();
            for (const auto & c : out.calls) {
                calls.push_back(c.to_json());
            }
            emit({{"type", "tool_call_delta"}, {"tool_calls", calls}});
        }
        if (choice.contains("finish_reason") && choice["finish_reason"].is_string()) {
            out.finish_reason = choice["finish_reason"];
        }
    }
    if (chunk.contains("timings") || chunk.contains("prompt_progress")) {
        json ev = {{"type", "timings"}};
        if (chunk.contains("timings")) {
            ev["timings"] = chunk["timings"];
        }
        if (chunk.contains("prompt_progress")) {
            ev["progress"] = chunk["prompt_progress"];
        }
        emit(ev);
    }
}

void session::end_turn(const json & error) {
    if (!error.is_null()) {
        fail_stream(error);
        return;
    }
    if (state == sess_state::COMPACTING) {
        if (out.content.find_first_not_of(" \t\r\n") == std::string::npos) {
            fail_run("Empty compaction summary");
            return;
        }
        emit({{"type", "compacted"}, {"content", out.content}, {"kept", plan.at("kept")}});
        used = 0;
        resume();
        return;
    }
    for (size_t i = 0; i < out.calls.size(); i++) {
        if (out.calls[i].id.empty()) {
            out.calls[i].id = "tool_" + std::to_string(i);
        }
    }

    if (interrupted) {
        wake = false;
        emit(message_event(true, false));
        state = sess_state::IDLE;
        emit({{"type", "done"}, {"reason", "interrupted"}});
        return;
    }

    // a cut-off response has unfinished tool call arguments, so none of its calls runs
    bool cut = out.finish_reason == "length";
    if (out.calls.empty() || cut) {
        emit(message_event(true, false));
        check_context(cut ? "length" : "complete");
        return;
    }

    emit(message_event(false, true));

    call_idx = 0;
    next_call();
}

void session::skip_calls() {
    for (; call_idx < out.calls.size(); ++call_idx) {
        emit({
            {"type", "tool_result"},
            {"tool_call", out.calls[call_idx].to_json()},
            {"result", {{"content", INTERRUPTED_TOOL_RESULT}, {"is_error", false}}},
            {"skipped", true},
        });
    }
}

void session::next_call() {
    if (interrupted) {
        skip_calls();
    }
    if (call_idx >= out.calls.size()) {
        emit({{"type", "turn_end"}, {"turn", turn}});
        if (interrupted) {
            wake = false;
            state = sess_state::IDLE;
            emit({{"type", "done"}, {"reason", "interrupted"}});
            return;
        }
        next_turn();
        return;
    }

    const tool_call & tc = out.calls[call_idx];
    emit({{"type", "tool_call"}, {"tool_call", tc.to_json()}});

    auto t = tool_writes.find(tc.name);
    if (t == tool_writes.end() || (overrides.contains("tools") &&
            std::none_of(overrides.at("tools").begin(), overrides.at("tools").end(), [&](const json & def) {
                return def.at("function").at("name") == tc.name;
            }))) {
        finish_call({"Error: Unknown tool: " + tc.name, true});
        return;
    }
    call_args = json::parse(tc.arguments.empty() ? "{}" : tc.arguments, nullptr, false);
    if (!call_args.is_object()) {
        finish_call({"Error: tool arguments are not a valid JSON object", true});
        return;
    }

    if (ask_permission && t->second) {
        auto it = remembered.find(tc.name);
        if (it == remembered.end()) {
            // option kinds follow ACP session/request_permission
            json options = json::array();
            for (const char * kind : {"allow_once", "allow_always", "reject_once", "reject_always"}) {
                options.push_back({{"id", kind}, {"kind", kind}});
            }
            state = sess_state::PERMISSION;
            send(AGENT_EV_OUT_TYPE_UI_REQ, {{"prompt", "permission"}, {"tool_call", tc.to_json()}, {"args", call_args}, {"options", options}});
            return;
        }
        if (!it->second) {
            finish_call({DENIED_TOOL_RESULT, true});
            return;
        }
    }
    start_tool();
}

void session::start_tool() {
    const auto & tc = out.calls[call_idx];
    state = sess_state::TOOL;
    tool_output.clear();
    send(AGENT_EV_OUT_TYPE_TOOL_REQ, {{"name", tc.name}, {"args", call_args}, {"tool_call_id", tc.id}});
}

void session::finish_call(const tool_result & res) {
    const tool_call & tc = out.calls[call_idx];
    emit({
        {"type", "tool_result"},
        {"tool_call", tc.to_json()},
        {"result", {{"content", res.content}, {"is_error", res.is_error}}},
        {"skipped", false},
    });
    call_idx++;
    next_call();
}

// an answer to the open request
void session::on_answer(agent_ev_inp_type type, json item) {
    switch (type) {
        case AGENT_EV_INP_TYPE_CONTEXT:
            pending = 0;
            compact(std::move(item));
            break;
        case AGENT_EV_INP_TYPE_INF_CHUNK:
            on_chunk(item);
            break;
        case AGENT_EV_INP_TYPE_INF_END:
            pending = 0;
            end_turn(item);
            break;
        case AGENT_EV_INP_TYPE_UI_ANSWER: {
            pending = 0;
            // an answer the core does not know counts as reject
            std::string option = item.value("outcome", "") == "selected" ? item.value("option_id", "") : "";
            if (option == "allow_always" || option == "reject_always") {
                remembered[out.calls[call_idx].name] = option == "allow_always";
            }
            if (option == "allow_once" || option == "allow_always") {
                start_tool();
            } else {
                finish_call({DENIED_TOOL_RESULT, true});
            }
            break;
        }
        case AGENT_EV_INP_TYPE_TOOL_CHUNK:
            tool_output += item.value("data", "");
            emit({{"type", "tool_update"}, {"tool_call", out.calls[call_idx].to_json()}, {"content", tool_output}});
            break;
        case AGENT_EV_INP_TYPE_TOOL_END: {
            pending = 0;
            finish_call({item.contains("content") ? item.at("content").get<std::string>() : std::move(tool_output),
                         item.value("is_error", false)});
            break;
        }
        default:
            break;
    }
}

//
// sessions
//

void ctx::new_session(int id, const json & cfg) {
    auto s = std::make_unique<session>();
    s->c              = this;
    s->id             = id;
    s->model          = cfg.value("model", "");
    s->params         = cfg.value("params", json::object());
    s->max_turns      = cfg.value("max_turns", 0);
    s->ask_permission = cfg.value("ask_permission", false);
    s->remembered = cfg.value("permissions", std::map<std::string, bool>{});
    s->compaction = cfg.value("compaction", json());
    s->context_size = cfg.value("context", 0);

    if (s->params.contains("messages") || cfg.contains("messages")) {
        throw std::invalid_argument("the host must attach messages to INF_REQ");
    }
    s->params.erase("tools");
    const auto tools = cfg.value("tools", json::array());
    if (!tools.is_array()) {
        throw std::invalid_argument("tools must be an array");
    }
    for (const auto & entry : tools) {
        const auto & def = entry.at("definition");
        const auto & fn = def.at("function");
        const auto name = fn.at("name").get<std::string>();
        if (def.at("type") != "function" || name.empty() || (fn.contains("parameters") && !fn.at("parameters").is_object())) {
            throw std::invalid_argument("invalid tool definition: " + name);
        }
        bool write = entry.value("permissions", json::object()).value("write", true);
        if (!s->tool_writes.emplace(name, write).second) {
            throw std::invalid_argument("duplicate tool: " + name);
        }
        s->tools.push_back(def);
    }
    sessions[id] = std::move(s);
}

// an answer to a request: turn it into what the session reads, then pass it on
void ctx::answer(in_msg msg) {
    auto it = requests.find(msg.re);
    if (it == requests.end()) {
        return; // late answer to a closed request
    }
    const request r = it->second;
    auto kind = msg.type <= AGENT_EV_INP_TYPE_INF_END  ? AGENT_EV_OUT_TYPE_INF_REQ
              : msg.type <= AGENT_EV_INP_TYPE_TOOL_END ? AGENT_EV_OUT_TYPE_TOOL_REQ
                                                       : AGENT_EV_OUT_TYPE_UI_REQ;
    if (msg.type == AGENT_EV_INP_TYPE_CONTEXT) {
        kind = AGENT_EV_OUT_TYPE_CONTEXT_REQ;
    }
    if (kind != r.kind && !(kind == AGENT_EV_OUT_TYPE_INF_REQ && r.kind == AGENT_EV_OUT_TYPE_COMPACT_REQ)) {
        out_error("answer to request " + std::to_string(msg.re) + " is of the wrong kind");
        return;
    }
    auto s = sessions.find(r.sess);
    if (s == sessions.end() || s->second->pending != msg.re) {
        requests.erase(it);
        return;
    }

    json body = msg.has_json ? json::parse(msg.json, nullptr, false) : json();
    if (body.is_discarded()) {
        out_error("invalid JSON in the answer to request " + std::to_string(msg.re));
        return;
    }

    bool last = msg.type == AGENT_EV_INP_TYPE_INF_END || msg.type == AGENT_EV_INP_TYPE_TOOL_END ||
                msg.type == AGENT_EV_INP_TYPE_UI_ANSWER || msg.type == AGENT_EV_INP_TYPE_CONTEXT;
    if (last) {
        requests.erase(it); // ended by itself, no close
    }

    json item;
    switch (msg.type) {
        case AGENT_EV_INP_TYPE_TOOL_CHUNK:
            item = {{"data", std::move(msg.raw)}};
            break;
        case AGENT_EV_INP_TYPE_TOOL_END:
            item = body.is_object() ? body : json::object();
            if (msg.has_raw) {
                item["content"] = std::move(msg.raw);
            }
            break;
        case AGENT_EV_INP_TYPE_UI_ANSWER:
            item = body.is_object() ? body : json::object();
            break;
        default: // INF_CHUNK: the chunk, INF_END: null or the error
            item = std::move(body);
            break;
    }

    session & ss = *s->second;
    try {
        ss.on_answer(msg.type, std::move(item));
    } catch (const std::exception & e) {
        ss.fail_run(std::string("internal error: ") + e.what());
    }
}

void ctx::handle(in_msg msg) {
    if ((msg.type >= AGENT_EV_INP_TYPE_INF_CHUNK && msg.type <= AGENT_EV_INP_TYPE_UI_ANSWER) || msg.type == AGENT_EV_INP_TYPE_CONTEXT) {
        answer(std::move(msg));
        return;
    }
    json body = msg.has_json ? json::parse(msg.json) : json();
    if (msg.type == AGENT_EV_INP_TYPE_COMPACT_PLAN) {
        out_msg result{};
        result.type = AGENT_EV_OUT_TYPE_COMPACT_PLAN;
        result.has_json = true;
        result.json = compact_plan(body).dump();
        out(std::move(result));
        return;
    }
    if (msg.type == AGENT_EV_INP_TYPE_SESS_NEW) {
        if (body.contains("messages")) {
            out_error("SESS_NEW no longer accepts messages; attach them to INF_REQ");
            return;
        }
        json cfg = body.is_object() ? body.value("config", json::object()) : json::object();
        new_session(msg.sess, cfg.is_null() ? json::object() : cfg);
        return;
    }
    auto it = sessions.find(msg.sess);
    if (it == sessions.end()) {
        out_error("unknown session " + std::to_string(msg.sess));
        return;
    }
    session & s = *it->second;
    switch (msg.type) {
        case AGENT_EV_INP_TYPE_SESS_RUN:
            if (s.running()) {
                out_error("session " + std::to_string(msg.sess) + " is running");
                return;
            }
            if (msg.has_json || msg.has_raw) {
                out_error("SESS_RUN takes no payload");
                return;
            }
            s.overrides = json::object();
            s.start();
            break;
        case AGENT_EV_INP_TYPE_PERMISSIONS_RESET:
            s.remembered.clear();
            break;
        case AGENT_EV_INP_TYPE_AUTO_COMPACT:
            s.compaction["enabled"] = body.at("enabled").get<bool>();
            break;
        case AGENT_EV_INP_TYPE_COMPACT:
            if (s.running() || s.compaction.is_null()) {
                out_error("cannot compact this session");
                return;
            }
            s.check_context("manual");
            break;
        case AGENT_EV_INP_TYPE_SESS_CANCEL:
            s.cancel();
            break;
        case AGENT_EV_INP_TYPE_SESS_INTERRUPT:
            s.interrupted = true;
            break;
        case AGENT_EV_INP_TYPE_INBOX_ADD:
        case AGENT_EV_INP_TYPE_INBOX_CANCEL:
        case AGENT_EV_INP_TYPE_INBOX_UPDATE:
            s.change_inbox(msg.type, msg.re, std::move(body));
            break;
        case AGENT_EV_INP_TYPE_SESS_FREE:
            s.stop();
            s.emit({{"type", "sess_freed"}});
            sessions.erase(it);
            break;
        default:
            break;
    }
}

} // namespace agent

// C API
//

struct agent_ctx : agent::ctx {};

agent_ctx * agent_init(void) {
    return new agent_ctx();
}

void agent_free(agent_ctx * c) {
    if (!c) {
        return;
    }
    delete c;
}

int32_t agent_push(agent_ctx * c, const agent_ev_inp * inp) {
    if (!c || !inp || inp->type < AGENT_EV_INP_TYPE_SESS_NEW || inp->type > AGENT_EV_INP_TYPE_AUTO_COMPACT) {
        return -1;
    }
    agent::in_msg m;
    m.type = inp->type;
    m.sess = inp->sess;
    m.re   = inp->re;
    if (inp->json) {
        m.has_json = true;
        m.json     = inp->json;
    }
    if (inp->raw) {
        m.has_raw = true;
        m.raw.assign(inp->raw, inp->n_raw);
    }
    int ret = 0;
    if (m.type == AGENT_EV_INP_TYPE_SESS_NEW) {
        ret    = c->next_id++;
        m.sess = ret;
    } else if (m.type == AGENT_EV_INP_TYPE_INBOX_ADD) {
        ret  = c->next_id++;
        m.re = ret;
    }
    auto node = new agent::in_msg(std::move(m));
    node->next = c->inbox.load(std::memory_order_relaxed);
    while (!c->inbox.compare_exchange_weak(node->next, node, std::memory_order_release, std::memory_order_relaxed)) {}
    return ret;
}

const agent_ev_out * agent_tick(agent_ctx * c) {
    while (c->outbox.empty()) {
        auto msg = c->pop();
        if (!msg) {
            for (auto & entry : c->sessions) {
                auto & s = *entry.second;
                if (!s.running() && s.wake && s.deliver(true)) {
                    s.start();
                    break;
                }
            }
            if (c->outbox.empty()) {
                return nullptr;
            }
            break;
        }
        try {
            c->handle(std::move(*msg));
        } catch (const std::exception & e) {
            c->out_error(std::string("invalid message: ") + e.what());
        }
    }
    c->last = std::move(c->outbox.front());
    c->outbox.pop_front();

    const agent::out_msg & o = c->last;
    c->last_out = agent_ev_out{
        o.type, o.sess, o.id,
        o.has_json ? o.json.c_str() : nullptr,
        o.has_raw ? o.raw.data() : nullptr,
        o.has_raw ? o.raw.size() : 0,
    };
    return &c->last_out;
}
