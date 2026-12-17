#include "agent-native-sessions.h"
#include "file-lock.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <filesystem>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <random>
#include <set>

namespace {

namespace fs = std::filesystem;
using json = nlohmann::json;
using namespace std::chrono;

std::string make_id() {
    std::random_device rng;
    std::string id;
    for (int i = 0; i < 4; ++i) {
        unsigned value = rng();
        for (int j = 0; j < 8; ++j) {
            id += "0123456789abcdef"[value & 15];
            value >>= 4;
        }
    }
    return id;
}

int64_t now_ms() {
    return duration_cast<milliseconds>(system_clock::now().time_since_epoch()).count();
}

void write_file(const fs::path & path, const std::string & data, bool append = false) {
    std::ofstream out;
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out.open(path, std::ios::binary | (append ? std::ios::app : std::ios::trunc));
    out << data;
    out.close();
}

struct conversation {
    fs::path dir;
    json meta;

    fs::path log() const { return dir / "history.jsonl"; }

    void save() {
        write_file(dir / "metadata.tmp", meta.dump(2) + "\n");
        fs::rename(dir / "metadata.tmp", dir / "metadata.json");
    }

    void attachments(json & record, bool store) const {
        auto & content = record.at("message").at("content");
        if (!content.is_array()) {
            return;
        }
        for (size_t i = 0; i < content.size(); ++i) {
            auto & part = content[i];
            if (!part.contains("image_url") || !part.at("image_url").contains("url")) {
                continue;
            }
            auto & url = part.at("image_url").at("url");
            auto path = dir / "attachments" / (record.at("seq").dump() + "-" + std::to_string(i));
            if (store && url.get_ref<const std::string &>().rfind("data:", 0) == 0) {
                fs::create_directories(path.parent_path());
                write_file(path, url.get_ref<const std::string &>());
                url = nullptr;
            } else if (!store && url.is_null()) {
                std::ifstream in(path, std::ios::binary);
                if (!in) {
                    throw std::runtime_error("missing attachment");
                }
                url = std::string(std::istreambuf_iterator<char>(in), {});
            }
        }
    }

    json append(json message, bool synthetic = false) {
        auto seq = meta.at("seq").get<uint64_t>() + 1;
        json record = {{"seq", seq}, {"id", make_id()}, {"parent", meta.at("head")},
                       {"timestamp", now_ms()}, {"message", std::move(message)}, {"synthetic", synthetic}};
        attachments(record, true);
        write_file(log(), record.dump() + "\n", true);
        meta["bytes"] = fs::file_size(log());
        meta["seq"] = seq;
        meta["head"] = record.at("id");
        meta["updated"] = record.at("timestamp");
        save();
        attachments(record, false);
        return record;
    }

    // Keep only offsets and parent links while selecting a branch.
    std::vector<std::streampos> branch_offsets(std::ifstream & in, const std::string & head,
                                               const std::function<bool()> & stop = {}) const {
        struct node {
            std::string parent;
            std::streampos offset;
        };
        std::map<std::string, node> nodes;
        std::string line;
        for (uint64_t i = 0; i < meta.at("seq").get<uint64_t>(); ++i) {
            if (stop && stop()) {
                return {};
            }
            auto offset = in.tellg();
            if (!std::getline(in, line)) {
                throw std::runtime_error("incomplete session history");
            }
            auto item = json::parse(line);
            nodes.emplace(item.at("id").get<std::string>(), node{item.at("parent").get<std::string>(), offset});
        }
        std::vector<std::streampos> branch;
        for (std::string id = head; !id.empty();) {
            auto it = nodes.find(id);
            if (it == nodes.end() || branch.size() >= nodes.size()) {
                throw std::invalid_argument("invalid branch head");
            }
            branch.push_back(it->second.offset);
            id = it->second.parent;
        }
        return branch;
    }

    void history(const std::string & head, std::vector<std::string> & pending, agent_native * host = nullptr, int sess = 0) const {
        std::ifstream in(log(), std::ios::binary);
        const auto branch = branch_offsets(in, head);
        std::string line;
        for (auto it = branch.rbegin(); it != branch.rend(); ++it) {
            in.seekg(*it);
            std::getline(in, line);
            auto item = json::parse(line);
            if (host) {
                attachments(item, false);
            }
            auto & message = item.at("message");
            if (message.contains("tool_calls")) {
                for (const auto & call : message.at("tool_calls")) {
                    pending.push_back(call.at("id").get<std::string>());
                }
            } else if (message.at("role") == "tool") {
                auto pos = std::find(pending.begin(), pending.end(), message.at("tool_call_id").get<std::string>());
                if (pos != pending.end()) {
                    pending.erase(pos);
                }
            }
            if (host) {
                host->restore_message(sess, message);
            }
        }
    }

    json search(const std::string & query, const std::function<bool()> & stop) const {
        auto match = [&](const std::string & text) {
            auto it = std::search(text.begin(), text.end(), query.begin(), query.end(), [](unsigned char a, unsigned char b) {
                return std::tolower(a) == std::tolower(b);
            });
            return it == text.end() ? std::string::npos : size_t(it - text.begin());
        };
        const auto & title = meta.at("title").get_ref<const std::string &>();
        json result = {{"conv_id", meta.at("id")}, {"title", title.substr(0, 160)}, {"updated", meta.at("updated")}};
        if (query.empty()) {
            return result;
        }
        std::ifstream in(log(), std::ios::binary);
        if (!in) {
            return nullptr;
        }
        for (auto offset : branch_offsets(in, meta.at("head"), stop)) {
            if (stop()) {
                return nullptr;
            }
            in.seekg(offset);
            std::string line;
            std::getline(in, line);
            auto record = json::parse(line);
            const auto & message = record.at("message");
            const auto & role = message.at("role");
            if (record.at("synthetic") || (role != "user" && role != "assistant")) {
                continue;
            }
            const auto & content = message.at("content");
            std::string text;
            if (content.is_string()) {
                text = content.get<std::string>();
            } else if (content.is_array()) {
                for (const auto & part : content) {
                    if (part.value("type", "") == "text") {
                        text += part.at("text").get<std::string>();
                    }
                }
            }
            auto pos = match(text);
            if (pos != std::string::npos) {
                result["role"] = role;
                result["excerpt"] = text.substr(pos > 100 ? pos - 100 : 0, 500);
                return result;
            }
        }
        return match(title) == std::string::npos ? json(nullptr) : result;
    }

    void recover() {
        auto bytes = meta.at("bytes").get<uint64_t>();
        auto size = fs::file_size(log());
        if (size == bytes && meta.at("status") != "running") {
            return;
        }
        if (size < bytes) {
            throw std::runtime_error("session history shorter than its checkpoint");
        }
        if (size > bytes) {
            std::ifstream in(log(), std::ios::binary);
            in.seekg(bytes);
            if (!in) {
                throw std::runtime_error("cannot read session checkpoint");
            }
            std::string line;
            while (std::getline(in, line) && !in.eof()) {
                auto item = json::parse(line);
                if (item.at("seq") != meta.at("seq").get<uint64_t>() + 1 || item.at("parent") != meta.at("head")) {
                    throw std::runtime_error("invalid session checkpoint");
                }
                meta["head"] = item.at("id");
                meta["seq"] = item.at("seq");
                meta["updated"] = item.at("timestamp");
                meta["status"] = "running";
                bytes += line.size() + 1;
                meta["bytes"] = bytes;
            }
            if (in.bad()) {
                throw std::runtime_error("failed to read session history");
            }
            in.close();
            fs::resize_file(log(), bytes);
        }
        if (meta.at("status") == "running") {
            std::vector<std::string> pending;
            history(meta.at("head"), pending);
            for (const auto & id : pending) {
                append({{"role", "tool"}, {"tool_call_id", id}, {"content", "Execution interrupted by server restart."}}, true);
            }
            meta["status"] = "interrupted";
        }
        save();
    }
};

struct live_session {
    std::unique_ptr<agent_ctx, decltype(&agent_free)> ctx{agent_init(), agent_free};
    agent_native host;
    int id;
    bool wake = false;
    bool busy = false;
    json partial = json::object();
    json permission;
    int permission_request = 0;
    std::map<int, json> inbox;
    json tools;
    int child = 0;
    int delegation = 0;
    std::string answer;

    int new_session(const json & meta, const json & selected, json cfg = json::object()) {
        cfg["model"] = meta.at("model");
        cfg["ask_permission"] = true;
        cfg["tools"] = selected;
        cfg["context"] = meta.value("context", 0);
        cfg["compaction"] = {{"enabled", meta.value("auto_compact", true)}, {"prompt", meta.value("compaction_prompt", "")}};
        cfg["permissions"] = meta.value("permissions", json::object());
        auto body = json{{"config", std::move(cfg)}}.dump();
        return host.push({AGENT_EV_INP_TYPE_SESS_NEW, 0, 0, body.c_str(), nullptr, 0});
    }

    live_session(const agent_native_params & params, const conversation & conv) : host(ctx.get(), params) {
        tools = json::parse(host.tools_json());
        id = new_session(conv.meta, tools);
        std::vector<std::string> pending;
        conv.history(conv.meta.at("head"), pending, &host, id);
        if (!pending.empty()) {
            throw std::invalid_argument("branch ends inside a tool call");
        }
    }

    int push(agent_ev_inp_type type, int re = 0, const json & body = nullptr) {
        auto text = body.dump();
        wake = true;
        return host.push({type, id, re, body.is_null() ? nullptr : text.c_str(), nullptr, 0});
    }

    void finish_delegation(const std::string & result, bool error) {
        host.push({AGENT_EV_INP_TYPE_TOOL_END, id, delegation, error ? R"({"is_error":true})" : nullptr,
                   result.data(), result.size()});
        delegation = 0;
    }

    void delegate(const json & args, const json & meta) {
        const auto type = args.value("type", json());
        const auto prompt = args.value("prompt", json());
        if ((type != "explore" && type != "general") || !prompt.is_string() ||
                prompt.get_ref<const std::string &>().find_first_not_of(" \t\r\n") == std::string::npos) {
            finish_delegation("Expected a non-empty prompt and type explore or general", true);
            return;
        }
        auto params = json::parse(host.last_request(id));
        std::set<std::string> enabled;
        for (const auto & def : params.at("tools")) {
            enabled.insert(def.at("function").at("name"));
        }
        params.erase("tools");
        json selected = json::array();
        for (const auto & tool : tools) {
            const auto name = tool.at("tool").get<std::string>();
            if (name == "subagent" || !enabled.count(name)) {
                continue;
            }
            static const std::set<std::string> read_only = {
                "read_file", "file_glob_search", "grep_search", "get_info", "get_datetime", "search_chat"
            };
            if (type == "explore" && (tool.at("type") != "server" || !read_only.count(name))) {
                continue;
            }
            selected.push_back(tool);
        }
        child = new_session(meta, selected, {{"params", std::move(params)}, {"max_turns", 12}});
        answer.clear();
        host.copy_system(id, child);
        host.restore_message(child, {{"role", "user"}, {"content", prompt}});
        host.push({AGENT_EV_INP_TYPE_SESS_RUN, child, 0, nullptr, nullptr, 0});
    }

    void free_child() {
        host.push({AGENT_EV_INP_TYPE_SESS_FREE, child, 0, nullptr, nullptr, 0});
        child = 0;
        delegation = 0;
        answer.clear();
    }

    void child_output(const agent_ev_out & out) {
        if (out.sess != child || !child) {
            return;
        }
        if (out.type == AGENT_EV_OUT_TYPE_TOOL_CALL) {
            auto name = json::parse(out.json).at("tool_call").at("function").at("name").get<std::string>() + "\n";
            host.push({AGENT_EV_INP_TYPE_TOOL_CHUNK, id, delegation, nullptr, name.data(), name.size()});
        } else if (out.type == AGENT_EV_OUT_TYPE_MESSAGE) {
            auto msg = json::parse(out.json);
            if (msg.at("final")) {
                answer = msg.at("content").get<std::string>();
            }
        } else if (out.type == AGENT_EV_OUT_TYPE_DONE || out.type == AGENT_EV_OUT_TYPE_ERROR) {
            auto data = json::parse(out.json);
            if (out.type == AGENT_EV_OUT_TYPE_ERROR) {
                finish_delegation(data.at("message"), true);
            } else if (data.at("reason") != "complete" || answer.empty()) {
                finish_delegation("Subagent returned no complete answer: " + data.at("reason").get<std::string>(), true);
            } else {
                finish_delegation(answer, false);
            }
            free_child();
        }
    }
};

struct session : conversation {
    std::unique_ptr<live_session> live;
    std::future<void> worker;
    bool evict = false;
    bool loading = false;
};

json event(const std::string & id, const std::string & type, const json & data) {
    return {{"method", "session.event"}, {"params", {{"session", id}, {"type", type}, {"data", data}}}};
}

struct replay {
    conversation conv;
    std::ifstream in;
    uint64_t since;
    uint64_t seq = 0;

    replay(const conversation & conv, uint64_t since) : conv(conv), in(conv.log(), std::ios::binary), since(since) {}
};

}

struct agent_native_sessions::client {
    std::set<std::string> subscriptions;
    struct item {
        std::shared_ptr<const json> value;
        std::unique_ptr<replay> history;
    };
    std::deque<item> queue;
    bool closed = false;
};

struct agent_native_sessions::impl {
    agent_native_params params;
    fs::path root;
    common_file_lock lock;
    seconds idle;
    std::mutex mu;
    std::condition_variable cv;
    bool stopping = false;
    std::map<std::string, session> sessions;
    std::vector<std::weak_ptr<client>> clients;

    impl(agent_native_params params, const std::string & path, int timeout)
        : params(std::move(params)), root(path), lock((root / ".lock").string()), idle(timeout) {
        fs::create_directories(root);
        if (!lock.acquire([] { return false; })) {
            throw std::runtime_error("cannot lock sessions directory: " + path);
        }
        for (const auto & entry : fs::directory_iterator(root)) {
            auto dir = entry.path();
            if (entry.is_symlink() || !entry.is_directory() || !fs::exists(dir / "metadata.json")) {
                continue;
            }
            auto id = dir.filename().string();
            if (id.size() != 32 || id.find_first_not_of("0123456789abcdef") != std::string::npos) {
                continue;
            }
            auto & s = sessions[id];
            s.dir = dir;
            s.meta = json::parse(std::ifstream(dir / "metadata.json"));
            if (s.meta.at("id") != id || s.meta.at("version") != 1) {
                throw std::runtime_error("invalid session: " + id);
            }
            s.recover();
        }
    }

    agent_native_params session_params(const std::string & id) {
        auto config = params;
        config.search_chat = [this, id](const std::string & query, const std::function<bool()> & stop) {
            return search_chat(id, query, stop);
        };
        return config;
    }

    std::string search_chat(const std::string & current, const std::string & query, const std::function<bool()> & stop) {
        std::vector<conversation> chats;
        {
            std::lock_guard<std::mutex> guard(mu);
            for (const auto & pair : sessions) {
                if (pair.first != current) {
                    chats.push_back(pair.second);
                }
            }
        }
        std::sort(chats.begin(), chats.end(), [](const conversation & a, const conversation & b) {
            return a.meta.at("updated") > b.meta.at("updated");
        });
        json results = json::array();
        for (const auto & chat : chats) {
            if (stop() || results.size() == 10) {
                break;
            }
            auto found = chat.search(query, stop);
            if (!found.is_null()) {
                results.push_back(std::move(found));
            }
        }
        return results.dump(-1, ' ', false, json::error_handler_t::replace);
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> guard(mu);
            stopping = true;
            for (auto & pair : sessions) {
                if (pair.second.live) {
                    pair.second.live->push(AGENT_EV_INP_TYPE_SESS_CANCEL);
                }
            }
            cv.notify_all();
        }
        for (auto & pair : sessions) {
            if (pair.second.worker.valid()) {
                pair.second.worker.wait();
            }
        }
    }

    void broadcast(const json & value, const std::string & id = "") {
        auto shared = std::make_shared<const json>(value);
        for (auto it = clients.begin(); it != clients.end();) {
            auto peer = it->lock();
            if (!peer) {
                it = clients.erase(it);
                continue;
            }
            ++it;
            if (!peer->closed && (id.empty() || peer->subscriptions.count(id))) {
                if (peer->queue.size() >= 4096) {
                    peer->closed = true;
                } else {
                    peer->queue.push_back({shared, nullptr});
                }
            }
        }
        cv.notify_all();
    }

    void changed(const session & s) {
        broadcast({{"method", "session.updated"}, {"params", s.meta}});
    }

    void output(session & s, const agent_ev_out & out) {
        auto & live = *s.live;
        if (out.sess && out.sess != live.id && (out.type != AGENT_EV_OUT_TYPE_UI_REQ || out.sess != live.child)) {
            live.child_output(out);
            return;
        }
        auto id = s.meta.at("id").get<std::string>();
        json data = json::object();
        if (out.json && out.type != AGENT_EV_OUT_TYPE_INBOX_DELIVERED &&
            out.type != AGENT_EV_OUT_TYPE_MESSAGE && out.type != AGENT_EV_OUT_TYPE_TOOL_RESULT) {
            data = json::parse(out.json);
        }
        auto send = [&](const char * name) { broadcast(event(id, name, data), id); };
        switch (out.type) {
            case AGENT_EV_OUT_TYPE_TIMINGS:
                if (data.contains("timings") && data.at("timings").value("n_ctx", 0) > 0) {
                    s.meta["context"] = data.at("timings").at("n_ctx");
                }
                break;
            case AGENT_EV_OUT_TYPE_COMPACTED:
                live.partial.clear();
                data = s.append({{"role", "user"}, {"content", data.at("content")}, {"compaction_kept", data.at("kept")}}, true);
                send("message");
                changed(s);
                break;
            case AGENT_EV_OUT_TYPE_INBOX_ADDED:
            case AGENT_EV_OUT_TYPE_INBOX_UPDATED:
                data["id"] = out.id;
                live.inbox[out.id].update(data);
                send(out.type == AGENT_EV_OUT_TYPE_INBOX_ADDED ? "inbox_added" : "inbox_updated");
                break;
            case AGENT_EV_OUT_TYPE_INBOX_CANCELLED:
                live.inbox.erase(out.id);
                data["id"] = out.id;
                send("inbox_cancelled");
                break;
            case AGENT_EV_OUT_TYPE_INBOX_DELIVERED:
            case AGENT_EV_OUT_TYPE_MESSAGE:
            case AGENT_EV_OUT_TYPE_TOOL_RESULT: {
                bool synthetic = false;
                if (out.type == AGENT_EV_OUT_TYPE_INBOX_DELIVERED) {
                    synthetic = live.inbox.at(out.id).value("synthetic", false);
                    live.inbox.erase(out.id);
                    s.meta["status"] = "running";
                }
                live.partial.clear();
                auto record = s.append(json::parse(live.host.last_message(live.id)), synthetic);
                if (out.id) {
                    record["inbox_id"] = out.id;
                }
                broadcast(event(id, "message", record), id);
                changed(s);
                break;
            }
            case AGENT_EV_OUT_TYPE_TEXT:
            case AGENT_EV_OUT_TYPE_REASONING: {
                auto name = out.type == AGENT_EV_OUT_TYPE_TEXT ? "text" : "reasoning";
                auto & value = live.partial[name];
                if (value.is_null()) {
                    value = "";
                }
                data["delta"] = std::string(out.raw, out.n_raw);
                value.get_ref<std::string &>() += data["delta"].get_ref<const std::string &>();
                send(name);
                break;
            }
            case AGENT_EV_OUT_TYPE_TOOL_CALL:
                live.partial["tool"] = data;
                send("tool_call");
                break;
            case AGENT_EV_OUT_TYPE_TOOL_UPDATE:
                data["content"] = std::string(out.raw, out.n_raw);
                live.partial["tool"] = data;
                send("tool_update");
                break;
            case AGENT_EV_OUT_TYPE_TOOL_REQ:
                if (data.at("name") != "subagent") {
                    throw std::invalid_argument("unsupported session tool");
                }
                live.delegation = out.id;
                live.delegate(data.at("args"), s.meta);
                break;
            case AGENT_EV_OUT_TYPE_UI_REQ: {
                const auto name = data.at("tool_call").at("function").at("name").get<std::string>();
                if (s.meta.contains("permissions") && s.meta.at("permissions").contains(name)) {
                    live.push(AGENT_EV_INP_TYPE_UI_ANSWER, out.id, {{"outcome", "selected"},
                              {"option_id", s.meta.at("permissions").at(name) ? "allow_once" : "reject_once"}});
                    break;
                }
                live.permission_request = out.id;
                data["id"] = make_id();
                live.permission = data;
                send("permission");
                break;
            }
            case AGENT_EV_OUT_TYPE_CLOSE:
                if (live.child && live.delegation == out.id) {
                    live.free_child();
                }
                live.permission = nullptr;
                break;
            case AGENT_EV_OUT_TYPE_INP_ERROR:
                send("input_error");
                break;
            case AGENT_EV_OUT_TYPE_DONE:
            case AGENT_EV_OUT_TYPE_ERROR:
                live.partial.clear();
                live.permission = nullptr;
                s.meta["status"] = out.type == AGENT_EV_OUT_TYPE_DONE ? data.at("reason").get<std::string>() : "error";
                s.save();
                send(out.type == AGENT_EV_OUT_TYPE_DONE ? "done" : "error");
                changed(s);
                break;
            default:
                break;
        }
    }

    void run(session & s) {
        std::unique_lock<std::mutex> guard(mu);
        auto & live = *s.live;
        try {
            while (!stopping && !s.evict) {
                if (live.wake) {
                    live.wake = false;
                    live.busy = true;
                    guard.unlock();
                    live.host.run([&](const agent_ev_out & out) {
                        std::lock_guard<std::mutex> output_lock(mu);
                        output(s, out);
                    });
                    guard.lock();
                    live.busy = false;
                    continue;
                }
                auto ready = [&] { return stopping || s.evict || live.wake; };
                if (!live.permission.is_null() || !live.inbox.empty()) {
                    cv.wait(guard, ready);
                } else if (!cv.wait_for(guard, idle, ready)) {
                    break;
                }
            }
        } catch (const std::exception & e) {
            if (!guard.owns_lock()) {
                guard.lock();
            }
            auto id = s.meta.at("id").get<std::string>();
            broadcast(event(id, "error", {{"message", e.what()}}), id);
        }
        auto expired = std::move(s.live);
        cv.notify_all();
        guard.unlock();
    }
};

agent_native_sessions::agent_native_sessions(agent_native_params params, const std::string & directory, int idle_seconds)
    : p(new impl(std::move(params), directory, idle_seconds)) {}

agent_native_sessions::~agent_native_sessions() {
    p->shutdown();
}

std::shared_ptr<agent_native_sessions::client> agent_native_sessions::connect() {
    std::lock_guard<std::mutex> guard(p->mu);
    auto peer = std::make_shared<client>();
    p->clients.push_back(peer);
    return peer;
}

void agent_native_sessions::disconnect(client & peer) {
    std::lock_guard<std::mutex> guard(p->mu);
    peer.closed = true;
    peer.subscriptions.clear();
    peer.queue.clear();
    p->cv.notify_all();
}

json agent_native_sessions::request(client & peer, const std::string & method, const json & params) {
    std::unique_lock<std::mutex> guard(p->mu);
    if (p->stopping || peer.closed || !params.is_object()) {
        throw std::invalid_argument("invalid session request");
    }
    if (method == "session.list") {
        json list = json::array();
        for (const auto & pair : p->sessions) {
            list.push_back(pair.second.meta);
        }
        std::sort(list.begin(), list.end(), [](const json & a, const json & b) { return a.at("updated") > b.at("updated"); });
        return list;
    }
    if (method == "session.tools" && !params.contains("session")) {
        auto config = p->session_params("");
        guard.unlock();
        if (config.mcp_servers_config.empty() && config.mcp_servers_json.empty()) {
            config.runtime.clear();
        }
        std::unique_ptr<agent_ctx, decltype(&agent_free)> ctx(agent_init(), agent_free);
        agent_native host(ctx.get(), std::move(config));
        return json::parse(host.tools_json());
    }
    if (method == "session.create") {
        auto id = make_id();
        conversation conv;
        conv.dir = p->root / id;
        auto system = params.value("system", "");
        conv.meta = {{"version", 1}, {"id", id}, {"head", ""}, {"seq", 0}, {"bytes", 0}, {"updated", now_ms()},
                     {"auto_compact", params.value("auto_compact", true)}, {"compaction_prompt", params.value("compaction_prompt", "")},
                     {"title", params.value("title", "New chat")}, {"model", params.value("model", "")},
                     {"runtime", p->params.runtime}, {"archived", false}, {"status", "idle"}};
        if (!fs::create_directory(conv.dir)) {
            throw std::runtime_error("session directory already exists");
        }
        write_file(conv.log(), "");
        if (!system.empty()) {
            conv.append({{"role", "system"}, {"content", system}});
        } else {
            conv.save();
        }
        auto & s = p->sessions[id];
        static_cast<conversation &>(s) = std::move(conv);
        p->changed(s);
        return s.meta;
    }
    auto id = params.at("session").get<std::string>();
    auto it = p->sessions.find(id);
    if (it == p->sessions.end()) {
        throw std::invalid_argument("unknown session");
    }
    auto & s = it->second;
    if (method == "session.subscribe") {
        if (peer.subscriptions.count(id)) {
            throw std::invalid_argument("already subscribed to this session");
        }
        uint64_t since = params.value("since", uint64_t(0));
        if (since > s.meta.at("seq").get<uint64_t>()) {
            throw std::invalid_argument("cursor exceeds session history");
        }
        peer.subscriptions.insert(id);
        if (since < s.meta.at("seq").get<uint64_t>()) {
            peer.queue.push_back({nullptr, std::make_unique<replay>(s, since)});
        }
        json snapshot = {{"metadata", s.meta}, {"inbox", json::array()}, {"partial", json::object()}, {"permission", nullptr}};
        if (s.live) {
            snapshot["partial"] = s.live->partial;
            snapshot["permission"] = s.live->permission;
            for (const auto & item : s.live->inbox) {
                snapshot["inbox"].push_back(item.second);
            }
        }
        peer.queue.push_back({std::make_shared<json>(event(id, "snapshot", snapshot)), nullptr});
        p->cv.notify_all();
        return s.meta;
    }
    if (method == "session.unsubscribe") {
        peer.subscriptions.erase(id);
        auto & queue = peer.queue;
        queue.erase(std::remove_if(queue.begin(), queue.end(), [&](const client::item & item) {
            if (item.history) {
                return item.history->conv.meta.at("id") == id;
            }
            return item.value->at("method") == "session.event" && item.value->at("params").at("session") == id;
        }), queue.end());
        return {};
    }
    if (s.loading || s.evict) {
        throw std::runtime_error("session is changing state");
    }
    if (method == "session.delete" || method == "session.update") {
        // TODO @ngxson : allow cwd changes on idle sessions without resetting tool permissions
        auto meta = s.meta;
        for (auto key : {"title", "model", "head", "compaction_prompt"}) {
            if (params.contains(key)) {
                meta[key] = params.at(key).get<std::string>();
            }
        }
        meta["archived"] = params.value("archived", meta.at("archived").get<bool>());
        meta["auto_compact"] = params.value("auto_compact", meta.value("auto_compact", true));
        if (meta.at("model") != s.meta.at("model")) {
            meta.erase("context");
        }
        if (method == "session.delete" || meta.at("head") != s.meta.at("head") || meta.at("model") != s.meta.at("model") ||
                meta.value("compaction_prompt", "") != s.meta.value("compaction_prompt", "")) {
            if (s.live) {
                if (s.live->busy || s.live->wake || !s.live->permission.is_null() || !s.live->inbox.empty()) {
                    throw std::runtime_error("session is active");
                }
                s.evict = true;
                p->cv.notify_all();
                p->cv.wait(guard, [&] { return !s.live; });
                s.evict = false;
            }
            if (method == "session.delete") {
                fs::remove_all(s.dir);
                p->sessions.erase(it);
                p->broadcast({{"method", "session.deleted"}, {"params", {{"session", id}}}});
                return {};
            }
            std::vector<std::string> pending;
            s.history(meta.at("head"), pending);
            if (!pending.empty()) {
                throw std::invalid_argument("branch ends inside a tool call");
            }
        }
        meta["updated"] = now_ms();
        s.meta = std::move(meta);
        s.save();
        if (s.live && params.contains("auto_compact")) {
            s.live->push(AGENT_EV_INP_TYPE_AUTO_COMPACT, 0, {{"enabled", s.meta.at("auto_compact")}});
            p->cv.notify_all();
        }
        p->changed(s);
        return s.meta;
    }
    if (method == "session.permissions.reset") {
        s.meta.erase("permissions");
        s.save();
        if (s.live) {
            s.live->push(AGENT_EV_INP_TYPE_PERMISSIONS_RESET);
            if (s.live->child) {
                s.live->host.push({AGENT_EV_INP_TYPE_PERMISSIONS_RESET, s.live->child, 0, nullptr, nullptr, 0});
            }
            p->cv.notify_all();
        }
        p->changed(s);
        return {};
    }
    if (method == "session.send") {
        if (params.contains("sampling")) {
            static const std::set<std::string> keys = {
                "temperature", "top_k", "top_p", "min_p", "typ_p", "seed", "max_tokens", "repeat_last_n",
                "repeat_penalty", "presence_penalty", "frequency_penalty", "dynatemp_range", "dynatemp_exponent",
                "xtc_probability", "xtc_threshold", "dry_multiplier", "dry_base", "dry_allowed_length", "dry_penalty_last_n",
            };
            const auto & sampling = params.at("sampling");
            if (!sampling.is_object()) {
                throw std::invalid_argument("expected sampling parameters");
            }
            for (const auto & item : sampling.items()) {
                if (!keys.count(item.key()) || !item.value().is_number()) {
                    throw std::invalid_argument("invalid sampling parameter: " + item.key());
                }
            }
        }
        auto delivery = params.value("delivery", "steer");
        const auto & content = params.at("content");
        if ((!content.is_string() && !content.is_array()) || (delivery != "queue" && delivery != "steer")) {
            throw std::invalid_argument("invalid message or delivery");
        }
        if (content.is_array()) {
            for (const auto & part : content) {
                if (!part.is_object() || (part.contains("image_url") && !part.at("image_url").at("url").is_string())) {
                    throw std::invalid_argument("invalid message part");
                }
            }
        }
    }
    if (method == "session.send" || method == "session.tools" || method == "session.compact") {
        if (!s.live) {
            if (s.meta.at("runtime") != p->params.runtime) {
                throw std::runtime_error("session runtime differs from the configured runtime");
            }
            s.loading = true;
            guard.unlock();
            try {
                auto live = std::make_unique<live_session>(p->session_params(id), s);
                guard.lock();
                if (p->stopping || peer.closed) {
                    throw std::runtime_error("session client disconnected");
                }
                s.live = std::move(live);
                s.worker = std::async(std::launch::async, [this, &s] { p->run(s); });
            } catch (...) {
                if (!guard.owns_lock()) {
                    guard.lock();
                }
                s.live.reset();
                s.loading = false;
                throw;
            }
            s.loading = false;
        }
        if (method == "session.tools") {
            return s.live->tools;
        }
        if (method == "session.compact") {
            if (s.live->busy || s.live->wake || !s.live->permission.is_null() || !s.live->inbox.empty()) {
                throw std::invalid_argument("session is busy");
            }
            s.meta["status"] = "running";
            s.save();
            p->changed(s);
            s.live->push(AGENT_EV_INP_TYPE_COMPACT);
            p->cv.notify_all();
            return {};
        }
        json body = {{"message", {{"role", "user"}, {"content", params.at("content")}}}, {"delivery", params.value("delivery", "steer")}};
        if (params.contains("sampling")) {
            body["sampling"] = params.at("sampling");
        }
        if (params.contains("tools")) {
            auto names = params.at("tools").get<std::vector<std::string>>();
            std::set<std::string> available;
            for (const auto & tool : s.live->tools) {
                available.insert(tool.at("definition").at("function").at("name"));
            }
            for (const auto & name : names) {
                if (!available.erase(name)) {
                    throw std::invalid_argument("unknown or duplicate tool: " + name);
                }
            }
            body["tools"] = names;
        }
        auto item = s.live->push(AGENT_EV_INP_TYPE_INBOX_ADD, 0, body);
        p->cv.notify_all();
        return {{"item", item}};
    }
    if (!s.live) {
        throw std::invalid_argument("session is idle");
    }
    auto & live = *s.live;
    if (method == "session.cancel") {
        live.push(AGENT_EV_INP_TYPE_SESS_CANCEL);
    } else if (method == "session.permission") {
        const auto & re = params.at("id");
        if (live.permission.is_null() || live.permission.at("id") != re) {
            throw std::invalid_argument("unknown permission request");
        }
        auto option = params.at("option").get<std::string>();
        if (option != "allow_once" && option != "allow_always" && option != "reject_once" && option != "reject_always") {
            throw std::invalid_argument("invalid permission option");
        }
        if (option == "allow_always" || option == "reject_always") {
            auto name = live.permission.at("tool_call").at("function").at("name").get<std::string>();
            s.meta["permissions"][name] = option == "allow_always";
            s.save();
            p->changed(s);
        }
        live.push(AGENT_EV_INP_TYPE_UI_ANSWER, live.permission_request, {{"outcome", "selected"}, {"option_id", option}});
        live.permission = nullptr;
        p->broadcast(event(id, "permission_answered", {{"id", re}, {"option", option}}), id);
    } else if (method == "session.inbox.cancel" || method == "session.inbox.update") {
        int item = params.at("item").get<int>();
        if (method == "session.inbox.cancel") {
            live.push(AGENT_EV_INP_TYPE_INBOX_CANCEL, item);
        } else {
            live.push(AGENT_EV_INP_TYPE_INBOX_UPDATE, item, {{"delivery", params.at("delivery")}});
        }
    } else {
        throw std::invalid_argument("unknown method");
    }
    p->cv.notify_all();
    return {};
}

bool agent_native_sessions::receive(client & peer, json & value, int timeout_ms) {
    std::unique_lock<std::mutex> guard(p->mu);
    auto ready = [&] { return p->stopping || peer.closed || !peer.queue.empty(); };
    if (timeout_ms < 0) {
        p->cv.wait(guard, ready);
    } else if (!p->cv.wait_for(guard, milliseconds(timeout_ms), ready)) {
        return false;
    }
    if (p->stopping || peer.closed) {
        return false;
    }
    auto item = std::move(peer.queue.front());
    peer.queue.pop_front();
    if (item.history) {
        guard.unlock();
        auto & r = *item.history;
        std::string line;
        do {
            if (!std::getline(r.in, line)) {
                throw std::runtime_error("could not replay history");
            }
        } while (++r.seq <= r.since);
        auto record = json::parse(line);
        r.conv.attachments(record, false);
        value = event(r.conv.meta.at("id"), "message", record);
        if (r.seq < r.conv.meta.at("seq")) {
            guard.lock();
            if (peer.subscriptions.count(r.conv.meta.at("id").get<std::string>())) {
                peer.queue.push_front(std::move(item));
            }
        }
    } else {
        guard.unlock();
        value = *item.value;
    }
    return true;
}
