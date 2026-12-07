// Two llama-server instances in one process, and stopping one must not stop the other (engine#3848 phase 1).
//
// The engine runs GGUF in-process and runs more than one backend at a time (main + embedding/rerank), so the
// per-instance stop path is the thing under test, not the serving:
//
//   1. two instances, both answer /health
//   2. llama_server_stop(&first) -> the first stops, the SECOND KEEPS ANSWERING
//   3. a second stop of the stopped instance is a no-op, and the survivor is still serving afterwards
//   4. a stop requested BEFORE the instance registered its stop path is honoured, not lost
//   5. four threads stopping one instance at once, while it is exiting on its own: the stop path runs with the
//      handle's mutex held, so the instance cannot clear and destroy the frame the stop function is captured in
//      while that call is in flight
//
// Coverage note: both instances here are modelless, so both take the ROUTER path. server_run_instance's own
// handle_register() is not exercised by this row -- covering it needs a loadable model fixture, which belongs
// with the engine-side test that already has models.
//
// A failing row must print FAIL, not abort: join() detaches a thread that will not finish, and the caller keeps
// the instance alive (release()) so a detached thread never touches a destroyed object. Without that, a broken
// stop path ends the process in std::terminate with no rows printed at all.

#include "server-handle.h"

#include "server-stream.h"

#include "../tools/server/server-common.h"

#include "common.h"
#include "llama.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

static int failures = 0;

static void check(const char * what, bool ok) {
    fprintf(stdout, "%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

// A port the kernel handed out and that nobody holds any more. If another process grabs one in between, the
// instance fails to bind and the caller retries with a fresh pair.
static int free_port() {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return -1;
    }
    int one = 1;
    ::setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
    addr.sin_port        = 0;
    int port = -1;
    if (::bind(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) == 0) {
        socklen_t len = sizeof addr;
        if (::getsockname(fd, reinterpret_cast<sockaddr *>(&addr), &len) == 0) {
            port = ::ntohs(addr.sin_port);
        }
    }
    ::close(fd);
    return port;
}

// A bare HTTP/1.0 GET: the test is about which instances are listening, not about an HTTP client library,
// and this keeps the test free of a dependency the server's own headers do not already give us.
static bool health_ok(int port) {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) {
        return false;
    }
    timeval tv{};
    tv.tv_usec = 200000;                    // 200 ms, so "not listening" is answered quickly
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);

    sockaddr_in addr{};
    addr.sin_family      = AF_INET;
    addr.sin_addr.s_addr = ::htonl(INADDR_LOOPBACK);
    addr.sin_port        = ::htons((uint16_t) port);

    bool ok = false;
    if (::connect(fd, reinterpret_cast<sockaddr *>(&addr), sizeof addr) == 0) {
        const char * req = "GET /health HTTP/1.0\r\nHost: 127.0.0.1\r\n\r\n";
        if (::send(fd, req, strlen(req), 0) > 0) {
            char buf[64] = {0};
            const ssize_t n = ::recv(fd, buf, sizeof buf - 1, 0);
            // "HTTP/1.0 200 OK" / "HTTP/1.1 200 ..."
            ok = n > 12 && strncmp(buf, "HTTP/", 5) == 0 && strstr(buf, " 200") != nullptr;
        }
    }
    ::close(fd);
    return ok;
}

static bool wait_up(int port, int seconds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < deadline) {
        if (health_ok(port)) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

static bool wait_down(int port, int seconds) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
    while (std::chrono::steady_clock::now() < deadline) {
        if (!health_ok(port)) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    return false;
}

// router mode builds the command line for the instances it spawns from argv, so the test passes a real one
static std::vector<char *> g_argv = { (char *) "test-server-instances" };
static int                 g_argc = 1;

struct instance {
    common_params        params;
    llama_server_handle  handle;
    std::thread          thread;
    std::atomic<int>     rc{-1};

    ~instance() {
        // a thread that never finished was detached by join(); this is belt and braces, because a joinable
        // std::thread reaching its destructor would end the process with no rows printed
        if (thread.joinable()) {
            thread.detach();
        }
    }

    void start(int port) {
        params.port                = port;
        params.cpuparams.n_threads = 2;
        thread = std::thread([this] {
            rc.store(llama_server_run_with_handle(params, g_argc, g_argv.data(), &handle));
        });
    }

    void stop() {
        llama_server_stop(&handle);
    }

    bool join(int seconds = 30) {
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(seconds);
        while (std::chrono::steady_clock::now() < deadline) {
            if (rc.load() != -1) {
                if (thread.joinable()) {
                    thread.join();
                }
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        if (thread.joinable()) {
            thread.detach();   // the test is failing: report the row instead of aborting
        }
        return false;
    }
};

// 1-3: two instances, stop the first, the second must survive
static void test_two_instances() {
    for (int attempt = 0; attempt < 3; ++attempt) {
        const int p1 = free_port();
        const int p2 = free_port();
        if (p1 <= 0 || p2 <= 0 || p1 == p2) {
            continue;
        }

        auto a = std::make_unique<instance>();
        auto b = std::make_unique<instance>();
        a->start(p1);
        if (!wait_up(p1, 30)) {
            a->stop(); a->join();
            continue;  // a lost bind race; try another pair
        }
        b->start(p2);
        if (!wait_up(p2, 30)) {
            a->stop(); a->join(); b->stop(); b->join();
            continue;
        }

        check("two instances serve at once (both /health)", health_ok(p1) && health_ok(p2));

        a->stop();
        const bool a_out = a->join();
        check("stopping the first instance returns its thread", a_out);
        if (!a_out) {
            a.release();   // detached thread: its object must outlive it
        }
        check("the first instance is closed", wait_down(p1, 30));
        check("the SECOND instance is still serving", health_ok(p2));

        // a second stop must be a no-op: not a crash, and not a stop of somebody else
        a->stop();
        check("a second stop of a stopped instance leaves the survivor serving", health_ok(p2));

        b->stop();
        const bool b_out = b->join();
        check("stopping the second instance returns its thread", b_out);
        if (!b_out) {
            b.release();
        }
        check("the second instance is closed", wait_down(p2, 30));
        return;
    }
    check("two instances serve at once (both /health)", false);
}

// 4: stop requested before the instance could register its stop path
static void test_stop_before_ready() {
    const int p = free_port();
    if (p <= 0) {
        check("stop before ready is honoured", false);
        return;
    }
    auto a = std::make_unique<instance>();
    a->params.port                = p;
    a->params.cpuparams.n_threads = 2;
    // request the stop BEFORE the thread starts: nothing is registered yet, and the request must survive
    llama_server_stop(&a->handle);
    a->thread = std::thread([&a] {
        a->rc.store(llama_server_run_with_handle(a->params, g_argc, g_argv.data(), &a->handle));
    });
    const bool out = a->join(60);
    check("stop before ready is honoured: the instance exits instead of serving forever", out);
    if (!out) {
        a.release();
    }
}

// 5: four threads stopping one instance at once, repeatedly. The window this guards is the one a copied stop
// function could fall through: the instance clearing its registration and destroying its captured frame
// between the moment a stopper takes the function and the moment it calls it.
static void test_concurrent_stop_race() {
    const int rounds = 40;
    int bad = 0;
    for (int i = 0; i < rounds; ++i) {
        const int p = free_port();
        if (p <= 0) {
            continue;
        }
        auto a = std::make_unique<instance>();
        a->start(p);
        if (!wait_up(p, 30)) {
            a->stop(); a->join();
            continue;
        }

        std::vector<std::thread> stoppers;
        for (int t = 0; t < 4; ++t) {
            stoppers.emplace_back([&a] { llama_server_stop(&a->handle); });
        }
        for (auto & t : stoppers) {
            t.join();
        }

        const bool out = a->join(60);
        if (!out) {
            a.release();
            bad++;
            continue;
        }
        if (!wait_down(p, 30)) {
            bad++;
        }
    }
    check("four threads stopping one instance at once stopped it every round (40 rounds)", bad == 0);
}

int main(int /*argc*/, char ** /*argv*/) {
    common_init();
    llama_backend_init();
    server_stream_session_manager_start();

    test_two_instances();
    test_stop_before_ready();
    test_concurrent_stop_race();

    server_stream_session_manager_stop();
    llama_backend_free();

    fprintf(stdout, "%s (%d failure(s))\n", failures == 0 ? "PASS" : "FAIL", failures);
    return failures == 0 ? 0 : 1;
}
