#include "agent-native.h"

#include "server-tools.h"

#include <cpp-httplib/httplib.h>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <thread>

struct agent_native::impl {
    agent_ctx *         ctx;
    agent_native_params params;
    server_mcp          mcp;
    server_tools        tools;

    using history = std::vector<std::shared_ptr<const std::string>>;
    std::map<int, history> histories;

    void append(const agent_ev_out & out) {
        const auto ev = json::parse(out.json);
        json message;
        if (out.type == AGENT_EV_OUT_TYPE_INBOX_DELIVERED) {
            message = ev.at("message");
        } else if (out.type == AGENT_EV_OUT_TYPE_TOOL_RESULT) {
            message = {
                {"role", "tool"},
                {"tool_call_id", ev.at("tool_call").at("id")},
                {"content", ev.at("result").at("content")},
            };
        } else {
            message = {{"role", "assistant"}, {"content", ev.at("content")}};
            if (ev.contains("reasoning")) {
                message["reasoning_content"] = ev.at("reasoning");
            }
            if (ev.contains("tool_calls")) {
                message["tool_calls"] = ev.at("tool_calls");
            }
        }
        histories[out.sess].push_back(std::make_shared<const std::string>(message.dump_safe()));
    }

    std::mutex              mu;
    std::condition_variable cv;
    bool                    wake    = false;
    int                     running = 0;

    struct shell_job {
        int sess;
        int id;
        server_response queue;
        std::atomic<bool> attached{true};

        shell_job(int sess, int id) : sess(sess), id(id) {
            queue.add_waiting_task_id(id);
        }

        void detach() {
            if (!attached) {
                return;
            }
            auto msg = std::make_unique<server_task_result_router>();
            msg->id = id;
            msg->data = {{"detach", true}};
            queue.send(std::move(msg));
        }
    };

    struct worker {
        int                                id;
        std::thread                        t;
        std::shared_ptr<std::atomic<bool>> stop;
        std::shared_ptr<std::atomic<bool>> done;
        std::shared_ptr<shell_job>         shell;
    };
    std::vector<worker> workers;

    int32_t push(const agent_ev_inp & inp, const std::atomic<bool> * stop = nullptr) {
        std::lock_guard<std::mutex> lock(mu);
        if (stop && *stop) {
            return -1;
        }
        if (inp.type == AGENT_EV_INP_TYPE_SESS_FREE || inp.type == AGENT_EV_INP_TYPE_SESS_CANCEL) {
            for (auto & w : workers) {
                if (w.shell && w.shell->sess == inp.sess) {
                    *w.stop = true;
                }
            }
        }
        int32_t r = agent_push(ctx, &inp);
        wake = true;
        cv.notify_all();
        return r;
    }

    void push_answer(agent_ev_inp_type type, int re, const json * body, const std::string * raw = nullptr) {
        std::string js = body ? body->dump_safe() : "";
        agent_ev_inp inp{};
        inp.type = type;
        inp.re   = re;
        inp.json = body ? js.c_str() : nullptr;
        if (raw) {
            inp.raw   = raw->data();
            inp.n_raw = raw->size();
        }
        push(inp);
    }

    void start(int id, std::function<void(const std::atomic<bool> &)> fn, std::shared_ptr<shell_job> shell = nullptr) {
        auto stop = std::make_shared<std::atomic<bool>>(false);
        auto done = std::make_shared<std::atomic<bool>>(false);
        std::lock_guard<std::mutex> lock(mu);
        std::thread t([this, fn = std::move(fn), stop, done]() {
            fn(*stop);
            std::lock_guard<std::mutex> lock(mu);
            running--;
            wake = true;
            *done = true;
            cv.notify_all();
        });
        workers.push_back({id, std::move(t), stop, done, std::move(shell)});
        running++;
    }

    void reap() {
        std::lock_guard<std::mutex> lock(mu);
        for (auto it = workers.begin(); it != workers.end();) {
            if (*it->done) {
                it->t.join();
                it = workers.erase(it);
            } else {
                ++it;
            }
        }
    }

    void inference(int id, std::string body, const history & messages, const std::atomic<bool> & stop) {
        // base_url = scheme://host[:port][/prefix]
        std::string base   = params.base_url;
        size_t      scheme = base.find("://");
        size_t      slash  = base.find('/', scheme == std::string::npos ? 0 : scheme + 3);
        std::string prefix = slash == std::string::npos ? "" : base.substr(slash);
        while (!prefix.empty() && prefix.back() == '/') {
            prefix.pop_back();
        }
        httplib::Client cli(base.substr(0, slash));
        cli.set_read_timeout(600);

        httplib::Request req;
        req.method = "POST";
        req.path   = prefix + "/v1/chat/completions";
        body.pop_back();
        body += ",\"messages\":[";
        req.content_length_ = body.size() + 2;
        for (size_t i = 0; i < messages.size(); ++i) {
            req.content_length_ += messages[i]->size() + (i > 0);
        }
        req.content_provider_ = [&](size_t offset, size_t, httplib::DataSink & sink) {
            if (offset != 0 || stop || !sink.write(body.data(), body.size())) {
                return false;
            }
            for (size_t i = 0; i < messages.size(); ++i) {
                if (i && !sink.write(",", 1)) {
                    return false;
                }
                const auto & msg = *messages[i];
                for (size_t pos = 0; pos < msg.size();) {
                    size_t n = std::min<size_t>(msg.size() - pos, 64 * 1024);
                    if (stop || !sink.write(msg.data() + pos, n)) {
                        return false;
                    }
                    pos += n;
                }
            }
            return sink.write("]}", 2);
        };
        req.set_header("Content-Type", "application/json");
        if (!params.api_key.empty()) {
            req.set_header("Authorization", "Bearer " + params.api_key);
        }

        int         status = 0;
        std::string err_body;
        std::string buf;
        req.response_handler = [&](const httplib::Response & res) {
            status = res.status;
            return true;
        };
        req.content_receiver = [&](const char * data, size_t len, size_t, size_t) {
            if (status != 200) {
                err_body.append(data, len);
                return !stop;
            }
            buf.append(data, len);
            size_t pos;
            while ((pos = buf.find('\n')) != std::string::npos) {
                std::string line = buf.substr(0, pos);
                buf.erase(0, pos + 1);
                if (line.rfind("data:", 0) != 0) {
                    continue;
                }
                std::string payload = line.substr(5);
                payload.erase(0, payload.find_first_not_of(' '));
                json chunk = json::parse_no_throw(payload);
                if (!chunk.is_discarded()) {
                    push_answer(AGENT_EV_INP_TYPE_INF_CHUNK, id, &chunk);
                }
            }
            return !stop;
        };

        auto res = cli.send(req);
        if (stop) {
            return; // the core closed the request, it waits for no answer
        }
        if (!res) {
            json err = {{"message", "request failed: " + httplib::to_string(res.error())}};
            push_answer(AGENT_EV_INP_TYPE_INF_END, id, &err);
        } else if (status != 200) {
            json body_json = json::parse_no_throw(err_body);
            json err = body_json.is_object() && body_json.contains("error") ? body_json["error"]
                                                                            : json{{"message", "HTTP " + std::to_string(status) + ": " + err_body}};
            push_answer(AGENT_EV_INP_TYPE_INF_END, id, &err);
        } else {
            push_answer(AGENT_EV_INP_TYPE_INF_END, id, nullptr);
        }
    }

    void detach_shell(int sess, int exec_id) {
        std::function<bool()> stop = [] { return false; };
        json body = {{"conv_id", std::to_string(sess)}, {"from_exec_id", exec_id}};
        server_http_req req{{}, {}, {}, {}, body.dump(), {}, stop};
        tools.handle_tasks_create(req);
    }

    void stop_shell(int sess, int exec_id) {
        std::function<bool()> stop = [] { return false; };
        server_http_req req{{{"conv_id", std::to_string(sess)}, {"id", std::to_string(exec_id)}}, {}, {}, {}, {}, {}, stop};
        tools.handle_tasks_stop(req);
    }

    void watch_shell(int sess, int exec_id, const std::atomic<bool> & stop) {
        const auto conv = std::to_string(sess);
        std::function<bool()> cancelled = [&]() { return stop.load(); };
        server_http_req req{{{"conv_ids", conv}}, {}, {}, {}, {}, {}, cancelled};
        auto events = tools.handle_tasks_events(req);
        std::string data;
        while (!stop && events->next && events->next(data)) {
            if (data.rfind("data: ", 0) != 0) {
                continue;
            }
            auto ev = json::parse(data.substr(6));
            json task;
            if (ev.at("event") == "snapshot") {
                for (const auto & t : ev.at("tasks")) {
                    if (t.at("id") == exec_id) {
                        task = t;
                        break;
                    }
                }
                if (task.is_null() || task.value("notify", "") == "none") {
                    return;
                }
                if (task.at("status") == "running") {
                    continue;
                }
            } else if (ev.at("event") == "task_exited" && ev.at("task").at("id") == exec_id) {
                task = ev.at("task");
            } else {
                continue;
            }
            if (task.at("status") == "stopped" || stop) {
                return;
            }
            server_http_req read{{{"conv_id", conv}, {"id", std::to_string(exec_id)}}, {}, {}, {}, {}, {}, cancelled};
            auto res = tools.handle_tasks_output(read);
            std::string output;
            if (res->status == 200) {
                output = json::parse(res->data).value("output", "");
                if (output.size() > 16384) {
                    output = "[output truncated]\n" + output.substr(output.size() - 16384);
                }
            }
            std::string text = "<background-result kind=\"shell\" id=\"" + std::to_string(exec_id) +
                               "\" exit_code=\"" + std::to_string(task.at("exit_code").get<int>()) + "\">\n" +
                               output + "\n</background-result>";
            json body = {{"synthetic", true}, {"message", {{"role", "user"}, {"content", text}}}};
            auto js = body.dump_safe();
            push({AGENT_EV_INP_TYPE_INBOX_ADD, sess, 0, js.c_str(), nullptr, 0}, &stop);
            return;
        }
    }

    json invoke(int id, const server_tool & tool, json args, const std::atomic<bool> & stop, shell_job * shell, int & exec_id) {
        auto cancelled = [&stop]() { return stop.load(); };
        if (!shell) {
            return tool.invoke(std::move(args), nullptr, cancelled);
        }

        auto & queue = shell->queue;
        if (!args.value("background", false)) {
            args["background"] = true;
            args["background_after_seconds"] = std::clamp(args.value("timeout", 10), 1, 60);
        }
        server_tool::stream stream{queue, id, [&stop]() { return !stop; }};
        auto reader = std::async(std::launch::async, [&]() {
            bool detach = false;
            while (true) {
                auto result = queue.recv(id);
                if (result->is_error()) {
                    break;
                }
                auto data = result->to_json();
                exec_id = data.value("exec_id", exec_id);
                detach |= data.value("detach", false);
                if (detach && exec_id && !stop) {
                    detach_shell(shell->sess, exec_id);
                    detach = false;
                }
                std::string chunk = data.value("chunk", "");
                if (!stop && !chunk.empty()) {
                    push_answer(AGENT_EV_INP_TYPE_TOOL_CHUNK, id, nullptr, &chunk);
                }
            }
        });
        json result;
        try {
            result = tool.invoke(std::move(args), &stream, cancelled);
        } catch (...) {
            queue.terminate();
            throw;
        }
        queue.terminate();
        reader.get();
        shell->attached = false;
        return result;
    }

    void run_tool(int id, int sess, const server_tool & tool, json args, const std::atomic<bool> & stop, shell_job * shell) {
        json result;
        int exec_id = 0;
        try {
            args.erase("runtime");
            args.erase("resp_type");
            args["cwd"] = params.cwd;
            args["conversation_id"] = std::to_string(sess);
            result = invoke(id, tool, std::move(args), stop, shell, exec_id);
        } catch (const std::exception & e) {
            result = {{"error", e.what()}};
        }
        if (stop) {
            if (exec_id) {
                stop_shell(sess, exec_id);
            }
            return;
        }
        if (result.is_null()) {
            push_answer(AGENT_EV_INP_TYPE_TOOL_END, id, nullptr);
            if (exec_id) {
                watch_shell(sess, exec_id, stop);
                if (stop) {
                    stop_shell(sess, exec_id);
                }
            }
            return;
        }
        const bool error = result.contains("error");
        std::string text = error ? "Error: " + result.at("error").get<std::string>()
                         : result.contains("plain_text_response") ? result.at("plain_text_response").get<std::string>()
                         : result.dump_safe();
        json meta = {{"is_error", error}};
        push_answer(AGENT_EV_INP_TYPE_TOOL_END, id, &meta, &text);
    }
};

agent_native::agent_native(agent_ctx * ctx, agent_native_params params) : p(new impl()) {
    p->ctx    = ctx;
    p->params = std::move(params);
    p->tools.setup(p->params.tools, p->mcp, "");
}

agent_native::~agent_native() {
    for (auto & w : p->workers) {
        *w.stop = true;
    }
    for (auto & w : p->workers) {
        w.t.join();
    }
}

std::string agent_native::tools_json() const {
    json list = json::array();
    for (const auto & t : p->tools.tools) {
        auto entry = t->to_json();
        if (t->name == "exec_shell_command") {
            entry["definition"]["function"]["parameters"]["properties"]["timeout"]["description"] =
                "Seconds to wait before moving a foreground command to the background (default 10, max 60).";
        }
        list.push_back(std::move(entry));
    }
    return list.dump();
}

void agent_native::set_history(int32_t sess, std::string messages) {
    const auto first = messages.find_first_not_of(" \t\r\n");
    const auto last  = messages.find_last_not_of(" \t\r\n");
    if (first == std::string::npos || messages[first] != '[' || messages[last] != ']' || !nlohmann::json::accept(messages)) {
        throw std::invalid_argument("expected a JSON array of messages");
    }
    auto & history = p->histories[sess];
    history.clear();
    if (messages.find_first_not_of(" \t\r\n", first + 1) != last) {
        messages[first] = messages[last] = ' ';
        history.push_back(std::make_shared<const std::string>(std::move(messages)));
    }
}

int32_t agent_native::push(const agent_ev_inp & inp) {
    return p->push(inp);
}

void agent_native::run(const std::function<void(const agent_ev_out &)> & on_output) {
    while (true) {
        p->reap();
        while (const agent_ev_out * o = agent_tick(p->ctx)) {
            switch (o->type) {
                case AGENT_EV_OUT_TYPE_INF_REQ: {
                    p->start(o->id, [this, id = o->id, body = std::string(o->json), messages = p->histories[o->sess]](const std::atomic<bool> & stop) mutable {
                        p->inference(id, std::move(body), messages, stop);
                    });
                    break;
                }
                case AGENT_EV_OUT_TYPE_INBOX_DELIVERED:
                case AGENT_EV_OUT_TYPE_MESSAGE:
                case AGENT_EV_OUT_TYPE_TOOL_RESULT:
                    p->append(*o);
                    on_output(*o);
                    break;
                case AGENT_EV_OUT_TYPE_SESS_FREED:
                    p->histories.erase(o->sess);
                    on_output(*o);
                    break;
                case AGENT_EV_OUT_TYPE_TOOL_REQ: {
                    json req = json::parse(o->json);
                    auto name = req.at("name").get<std::string>();
                    const server_tool * tool = nullptr;
                    for (const auto & t : p->tools.tools) {
                        if (t->name == name) {
                            tool = t.get();
                            break;
                        }
                    }
                    if (!tool) {
                        on_output(*o);
                        break;
                    }
                    auto shell = name == "exec_shell_command" ? std::make_shared<impl::shell_job>(o->sess, o->id) : nullptr;
                    p->start(o->id, [this, id = o->id, sess = o->sess, tool, shell, args = req.at("args")](const std::atomic<bool> & stop) {
                        p->run_tool(id, sess, *tool, args, stop, shell.get());
                    }, shell);
                    break;
                }
                case AGENT_EV_OUT_TYPE_INBOX_ADDED:
                case AGENT_EV_OUT_TYPE_INBOX_UPDATED: {
                    auto item = json::parse(o->json);
                    if (item.at("delivery") == "steer" && !item.at("synthetic").get<bool>()) {
                        for (auto & w : p->workers) {
                            if (w.shell && w.shell->sess == o->sess) {
                                w.shell->detach();
                            }
                        }
                    }
                    on_output(*o);
                    break;
                }
                case AGENT_EV_OUT_TYPE_CLOSE: {
                    bool handled = false;
                    for (auto & w : p->workers) {
                        if (w.id == o->id) {
                            *w.stop = true;
                            handled = true;
                            break;
                        }
                    }
                    if (!handled) {
                        on_output(*o);
                    }
                    break;
                }
                default:
                    on_output(*o);
                    break;
            }
        }
        std::unique_lock<std::mutex> lock(p->mu);
        if (!p->wake && p->running == 0) {
            return;
        }
        p->cv.wait(lock, [this] { return p->wake; });
        p->wake = false;
    }
}
