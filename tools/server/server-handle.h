#pragma once

// Per-instance control for callers that run llama-server inside their own process (the engine serves GGUF
// in-process: engine#3948). One handle belongs to one running instance; the caller keeps it alive for as long
// as the instance runs and passes its address to llama_server_run_with_handle().
//
// Why a handle rather than the old file-static std::function: that single global was assigned by whichever
// instance started last, with a capture by reference of that instance's locals. A second instance therefore
// overwrote the first one's stop path, and stopping the first stopped the second (or touched a dead capture).
// A handle is owned by whoever runs the instance and cleared by the instance before it returns, so nothing
// global holds a reference into a frame that has gone away.

#include <functional>
#include <mutex>

struct llama_server_handle {
    llama_server_handle() = default;
    llama_server_handle(const llama_server_handle &) = delete;
    llama_server_handle & operator=(const llama_server_handle &) = delete;

    std::mutex            m;
    std::function<void()> stop;
    bool                  stop_requested = false;   // llama_server_stop() was called
    bool                  stop_invoked   = false;   // the instance's stop path has been called once
};

struct common_params;

// Runs one instance to completion in the calling thread, registering its stop path into `handle` (may be
// nullptr for "no handle", which is what the llama-server binary's signal path does not need).
// Model resolution is the caller's job: this does not fetch -hf repos.
int llama_server_run_with_handle(common_params & params, int argc, char ** argv, llama_server_handle * handle);

// Stops the instance that owns `handle`. Safe from any thread, idempotent, and legal before the instance has
// registered its stop path: the request is remembered and honoured as soon as it registers, so stopping a
// server that is still starting is deterministic instead of a race that silently does nothing.
//
// What it does NOT do: interrupt a model load. Registration happens once the instance is listening (router)
// or has loaded its model (instance), so a stop requested during a long load is recorded and honoured when the
// load finishes, exactly as the caller would get by closing the server's stdin. That differs from killing a
// child process, which returns immediately; a caller that needs a hard deadline must impose it on its side.
//
// A registered stop path runs with the handle's mutex held, so the instance cannot be torn down underneath it.
// A stop path must therefore not call llama_server_stop() or clear the handle it belongs to.
void llama_server_stop(llama_server_handle * handle);
