// Chat conversion functions for server (Responses API, Anthropic API, OAI streaming diffs)

#pragma once

#include "chat.h"
#include "server-common.h"
#include "server-http.h"

#include "json.h"

#include <map>
#include <set>
#include <utility>

// Maps Responses API tool names to the flat names in the model prompt.
struct server_responses_tool_names {
    using qualified_name = std::pair<std::string, std::string>;

    void reserve(const std::string & name);
    std::string add(const std::string & ns, const std::string & name);
    std::string resolve(const std::string & ns, const std::string & name) const;
    const qualified_name * find(const std::string & alias) const;

private:
    std::set<std::string> used;
    std::map<qualified_name, std::string> forward;
    std::map<std::string, qualified_name> reverse;
};

// Convert OpenAI Responses API format to OpenAI Chat Completions API format
json server_chat_convert_responses_to_chatcmpl(
    const json & body, server_responses_tool_names * tool_names = nullptr);

// Restore names in a Responses API result or batch of SSE events.
void server_chat_restore_responses_tool_names(json & result, const server_responses_tool_names & tool_names);

// Convert OpenAI Responses API tools to OpenAI Chat Completions API tools, non-function tools are skipped
json server_chat_convert_responses_tools(const json & tools);

// Convert Anthropic Messages API format to OpenAI Chat Completions API format
json server_chat_convert_anthropic_to_oai(const json & body);

// convert OpenAI transcriptions API format to OpenAI Chat Completions API format
json convert_transcriptions_to_chatcmpl(
    const json & body,
    const common_chat_templates * tmpls,
    const std::map<std::string, uploaded_file> & in_files,
    std::vector<raw_buffer> & out_files,
    bool force_pure_content = false);

// convert OpenAI speech API format to the /tts format
json convert_speech_to_tts(const json & body);

// prompt of the "asr" chat template, live ASR models (e.g. LFM3-Audio live ASR) transcribe with it
// empty if the model has no such template, throws on a template error
llama_tokens server_chat_get_asr_prompt(const llama_model * model);

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff);
