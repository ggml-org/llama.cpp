#pragma once

// agent-core: a minimal state machine for the agent loop
// we build the same core for wasm (client-side agent mode) and native (server-side agent mode)
//
// no blocking calls or native API calls are allowed in the core
// the core sends a request and returns to the host, which does the work and pushes the result back
//
// the host owns the conversation history, including the initial prompt
// append MESSAGE, TOOL_RESULT and INBOX_DELIVERED in order, then attach messages to INF_REQ
//
// the host drives it with two calls:
//   agent_push(inp) -> add an input to the inbox; it never runs the core
//   agent_tick()    -> run the core until it has an output; NULL = nothing to do, every session waits
//
// typical flow:
//   sess = agent_push(AGENT_EV_INP_TYPE_SESS_NEW)
//   loop: out = agent_tick() until NULL
//     AGENT_EV_OUT_TYPE_*_REQ  -> do the request (async is fine), answer later with agent_push(..., re = out->id)
//     AGENT_EV_OUT_TYPE_CLOSE  -> stop request out->id, do not answer it
//     session events           -> show or store them
//   after each push, tick again until NULL
//
// payloads:
//   json: a JSON document, NUL-terminated; NULL if none
//   raw:  bytes that are not JSON (text deltas, tool output); NULL if none
//
// threads: agent_push can be called from any thread; agent_tick and agent_free must be called from one thread

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

struct agent_ctx;

// host -> core (agent_push)
enum agent_ev_inp_type {
    AGENT_EV_INP_TYPE_SESS_NEW       = 0, // json: {"config": {...}}; agent_push returns the new idle session id
    AGENT_EV_INP_TYPE_SESS_RUN       = 1, // sess; no payload. Start inference on an idle session
    AGENT_EV_INP_TYPE_SESS_CANCEL    = 2, // sess. Stop now -> AGENT_EV_OUT_TYPE_DONE "aborted"
    AGENT_EV_INP_TYPE_SESS_INTERRUPT = 3, // sess. Stop at the next safe point -> AGENT_EV_OUT_TYPE_DONE "interrupted"
    AGENT_EV_INP_TYPE_SESS_FREE      = 4, // sess
    AGENT_EV_INP_TYPE_INF_CHUNK      = 5, // re: the AGENT_EV_OUT_TYPE_INF_REQ; json: one OpenAI stream chunk
    AGENT_EV_INP_TYPE_INF_END        = 6, // re; json: NULL = ok, or the server error object {"type", "message"}
    AGENT_EV_INP_TYPE_TOOL_CHUNK     = 7, // re; raw: tool output delta
    AGENT_EV_INP_TYPE_TOOL_END       = 8, // re; json: optional {"is_error": bool}; raw: final text, defaults to concatenated chunks
    AGENT_EV_INP_TYPE_UI_ANSWER      = 9, // re; json: {"outcome": "selected", "option_id": "..."} or {"outcome": "cancelled"}
    AGENT_EV_INP_TYPE_INBOX_ADD      = 10, // sess; json: {"message": OpenAI user message, "delivery": "steer" (default) or "queue", "synthetic": false}
    AGENT_EV_INP_TYPE_INBOX_CANCEL   = 11, // sess, re: pending item id
    AGENT_EV_INP_TYPE_INBOX_UPDATE   = 12, // sess, re: pending item id; json: {"delivery": "steer" or "queue"}
    AGENT_EV_INP_TYPE_PERMISSIONS_RESET = 13,
    AGENT_EV_INP_TYPE_COMPACT_PLAN = 14,
    AGENT_EV_INP_TYPE_COMPACT = 15,
    AGENT_EV_INP_TYPE_CONTEXT = 16,
    AGENT_EV_INP_TYPE_AUTO_COMPACT = 17,
};

// core -> host (agent_tick)
enum agent_ev_out_type {
    // requests: answer with agent_push(..., re = id)
    AGENT_EV_OUT_TYPE_INF_REQ   = 0, // sess, id; json: OpenAI chat completion parameters without messages, with "stream": true
    AGENT_EV_OUT_TYPE_TOOL_REQ  = 1, // sess, id; json: {"name", "args", "tool_call_id"}
    AGENT_EV_OUT_TYPE_UI_REQ    = 2, // sess, id; json: {"prompt": "permission", "tool_call", "args", "options": [{"id", "kind"}]}
    AGENT_EV_OUT_TYPE_CLOSE     = 3, // sess, id. The core does not need request id anymore: stop it, do not answer it
    AGENT_EV_OUT_TYPE_INP_ERROR = 4, // json: {"message"}. A pushed input the core could not use
    AGENT_EV_OUT_TYPE_COMPACT_PLAN = 5,
    AGENT_EV_OUT_TYPE_CONTEXT_REQ = 6,
    AGENT_EV_OUT_TYPE_COMPACT_REQ = 7,

    // session events: no answer; all values >= AGENT_EV_OUT_TYPE_TURN_START
    AGENT_EV_OUT_TYPE_TURN_START      = 16, // sess; json {"turn"}
    AGENT_EV_OUT_TYPE_TURN_END        = 17, // sess; json {"turn"}
    AGENT_EV_OUT_TYPE_TEXT            = 18, // sess; raw: delta
    AGENT_EV_OUT_TYPE_REASONING       = 19, // sess; raw: delta
    AGENT_EV_OUT_TYPE_TOOL_CALL_DELTA = 20, // sess; json {"tool_calls"}: every call so far, arguments still streaming
    AGENT_EV_OUT_TYPE_TIMINGS         = 21, // sess; json {"timings", "progress"}, as llama-server reports them
    AGENT_EV_OUT_TYPE_MODEL           = 22, // sess; json {"model"}
    AGENT_EV_OUT_TYPE_COMPLETION_ID   = 23, // sess; json {"id"}
    AGENT_EV_OUT_TYPE_MESSAGE         = 24, // sess; json {"content", "reasoning", "tool_calls", "final"}: the assistant message of a turn
    AGENT_EV_OUT_TYPE_TOOL_CALL       = 25, // sess; json {"tool_call"}: a tool starts
    AGENT_EV_OUT_TYPE_TOOL_UPDATE     = 26, // sess; json {"tool_call"}, raw: output so far
    AGENT_EV_OUT_TYPE_TOOL_RESULT     = 27, // sess; json {"tool_call", "result": {"content", "is_error"}, "skipped"}
    AGENT_EV_OUT_TYPE_DONE            = 28, // sess; json {"reason"}: complete, length, turn_limit, interrupted, aborted. Last event of a run
    AGENT_EV_OUT_TYPE_ERROR           = 29, // sess; json {"message", "code"}; code "context_overflow" if the request did not fit. Last event of a run
    AGENT_EV_OUT_TYPE_INBOX_ADDED     = 30, // sess, id; json: message, delivery, synthetic
    AGENT_EV_OUT_TYPE_INBOX_DELIVERED = 31, // sess, id; json: {"message": OpenAI user message}
    AGENT_EV_OUT_TYPE_INBOX_CANCELLED = 32, // sess, id; removed before delivery
    AGENT_EV_OUT_TYPE_INBOX_UPDATED   = 33, // sess, id; json: delivery, synthetic
    AGENT_EV_OUT_TYPE_SESS_FREED      = 34, // sess; the host can release its history
    AGENT_EV_OUT_TYPE_COMPACTED       = 35,
};

struct agent_ev_inp {
    enum agent_ev_inp_type type;
    int32_t                sess; // SESS_* except SESS_NEW, INBOX_*
    int32_t                re;   // request or inbox item id
    const char *           json;
    const char *           raw;
    size_t                 n_raw;
};

struct agent_ev_out {
    enum agent_ev_out_type type;
    int32_t                sess;
    int32_t                id;    // request or inbox item id
    const char *           json;
    const char *           raw;
    size_t                 n_raw;
};

// session config (AGENT_EV_INP_TYPE_SESS_NEW):
//   "model":          string, goes into the request body
//   "params":         object, merged into the request body (temperature, ...)
//   "max_turns":      int, 0 = no limit
//   "ask_permission": bool, send AGENT_EV_OUT_TYPE_UI_REQ before a tool that writes or runs commands
//   "tools":          array of {"definition": OpenAI function tool, "permissions": {"write": bool}}
//                     only definition goes to the model; write defaults to true

struct agent_ctx * agent_init(void);
void               agent_free(struct agent_ctx * ctx); // cancels every session, then frees

// steers arrive together before the next inference, after all tool results
// queued messages start separate runs in order, only when no steers are pending
// inbox delivery starts inference automatically, even on an idle session
// copies the payloads; returns the new id for SESS_NEW or INBOX_ADD, 0 for other inputs, -1 for an invalid input
int32_t agent_push(struct agent_ctx * ctx, const struct agent_ev_inp * inp);

// NULL = nothing to do; the output and its payloads stay valid until the next agent_tick or agent_free
const struct agent_ev_out * agent_tick(struct agent_ctx * ctx);

#ifdef __cplusplus
}
#endif
