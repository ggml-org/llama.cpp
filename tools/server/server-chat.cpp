#include "server-chat.h"
#include "server-common.h"

#include <sstream>

// Body key that carries the per-request namespace table from the Responses
// converter to the result formation, which extracts it into task_params. The
// converter owns the key: it erases any client-supplied value before setting
// its own, and the table stays inert for every other endpoint.
static const char * const OAICOMPAT_RESP_NS_MAP_KEY = "oaicompat_resp_ns_map";

// Per-request mapping between Responses namespace tools and the flat Chat
// Completions function names they are expanded to. Built statelessly from one
// request's tools array (plus any namespaced function_call history items in
// the same request); the namespace is only ever recovered from this table,
// never by splitting a flat name.
struct responses_ns_table {
    json by_flat = json::object(); // flat name -> {"namespace": ..., "name": ...}
    std::map<std::pair<std::string, std::string>, std::string> by_pair; // (namespace, name) -> flat name
    std::set<std::string> used_names; // every flat function name emitted for this request

    // register one namespaced tool and return its flat name
    std::string add(const std::string & ns, const std::string & name) {
        const auto key = std::make_pair(ns, name);
        if (auto it = by_pair.find(key); it != by_pair.end()) {
            return it->second;
        }
        const std::string flat = ns + "__" + name;
        bool legal = !flat.empty() && flat.size() <= 64; // Chat Completions function name limit
        for (const char c : flat) {
            legal = legal && ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c == '_' || c == '-');
        }
        if (!legal) {
            throw std::invalid_argument("Responses tool '" + ns + "/" + name + "' does not map to a legal function name ('" + flat + "')");
        }
        if (used_names.count(flat) > 0) {
            throw std::invalid_argument("Responses tool '" + ns + "/" + name + "' maps to function name '" + flat + "', which another tool in this request already uses");
        }
        used_names.insert(flat);
        by_pair[key]  = flat;
        by_flat[flat] = {{"namespace", ns}, {"name", name}};
        return flat;
    }
};

static json convert_responses_tools_impl(const json & tools, responses_ns_table * ns_table, bool strict) {
    if (!tools.is_array()) {
        throw std::invalid_argument("'tools' must be an array of objects");
    }
    json chatcmpl_tools = json::array();
    for (json resp_tool : tools) {
        const std::string type = json_value(resp_tool, "type", std::string());

        if (type == "namespace" && ns_table != nullptr) {
            // expand the namespace into one flat function per member tool
            const std::string ns = json_value(resp_tool, "name", std::string());
            if (ns.empty() || !resp_tool.contains("tools") || !resp_tool.at("tools").is_array()) {
                throw std::invalid_argument("Responses 'namespace' tool requires 'name' and a 'tools' array");
            }
            for (json member : resp_tool.at("tools")) {
                const std::string member_type = json_value(member, "type", std::string());
                if (member_type != "function") {
                    throw std::invalid_argument("unsupported Responses tool type '" + member_type + "' in namespace '" + ns + "'");
                }
                const std::string name = json_value(member, "name", std::string());
                if (name.empty()) {
                    throw std::invalid_argument("Responses 'function' tool in namespace '" + ns + "' requires 'name'");
                }
                member.erase("type");
                member["name"] = ns_table->add(ns, name);
                if (!member.contains("strict")) {
                    member["strict"] = true;
                }
                chatcmpl_tools.push_back({
                    {"type",     "function"},
                    {"function", member},
                });
            }
            continue;
        }

        if (type != "function") {
            // Non-function Responses tools have no Chat Completions equivalent.
            if (strict) {
                throw std::invalid_argument("unsupported Responses tool type '" + type + "'");
            }
            SRV_WRN("unsupported Responses tool type '%s' skipped\n", type.c_str());
            continue;
        }

        if (ns_table != nullptr) {
            const std::string name = json_value(resp_tool, "name", std::string());
            if (ns_table->by_flat.contains(name)) {
                throw std::invalid_argument("Responses tool '" + name + "' collides with a flattened namespace tool of the same name");
            }
            ns_table->used_names.insert(name);
        }

        resp_tool.erase("type");
        json chatcmpl_tool;
        chatcmpl_tool["type"] = "function";

        if (!resp_tool.contains("strict")) {
            resp_tool["strict"] = true;
        }
        chatcmpl_tool["function"] = resp_tool;
        chatcmpl_tools.push_back(chatcmpl_tool);
    }
    return chatcmpl_tools;
}

json server_chat_convert_responses_tools(const json & tools) {
    return convert_responses_tools_impl(tools, nullptr, false);
}

json server_chat_convert_responses_to_chatcmpl(const json & response_body) {
    if (!response_body.contains("input")) {
        throw std::invalid_argument("'input' is required");
    }
    if (!json_value(response_body, "previous_response_id", std::string{}).empty()) {
        throw std::invalid_argument("llama.cpp does not support 'previous_response_id'.");
    }

    // convert the tools first: the namespace table built here is also needed to
    // recombine namespaced function_call items in the input history below
    responses_ns_table ns_table;
    json chatcmpl_tools = json::array();
    if (response_body.contains("tools")) {
        chatcmpl_tools = convert_responses_tools_impl(response_body.at("tools"), &ns_table, true);
    }

    const json input_value = response_body.at("input");
    json chatcmpl_body = response_body;
    chatcmpl_body.erase("input");
    std::vector<json> chatcmpl_messages;

    if (response_body.contains("instructions")) {
        chatcmpl_messages.push_back({
            {"role",    "system"},
            {"content", json_value(response_body, "instructions", std::string())},
        });
        chatcmpl_body.erase("instructions");
    }

    if (input_value.is_string()) {
        // #responses_create-input-text_input
        chatcmpl_messages.push_back({
            {"role",    "user"},
            {"content", input_value},
        });
    } else if (input_value.is_array()) {
        // #responses_create-input-input_item_list

        static auto exists_and_is_array = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_array();
        };
        static auto exists_and_is_string = [](const json & j, const char * key) -> bool {
            return j.contains(key) && j.at(key).is_string();
        };

        for (json item : input_value) {
            bool merge_prev = !chatcmpl_messages.empty() && chatcmpl_messages.back().value("role", "") == "assistant";

            if (exists_and_is_string(item, "content")) {
                // #responses_create-input-input_item_list-input_message-content-text_input
                // Only "Input message" contains item["content"]::string
                // After converting item["content"]::string to item["content"]::array,
                // we can treat "Input message" as sum of "Item-Input message" and "Item-Output message"
                item["content"] = json::array({
                    json {
                        {"text", item.at("content")},
                        {"type", "input_text"}
                    }
                });
            }

            if (exists_and_is_array(item, "content") &&
                exists_and_is_string(item, "role") &&
                (item.at("role") == "user" ||
                    item.at("role") == "system" ||
                    item.at("role") == "developer")
            ) {
                // #responses_create-input-input_item_list-item-input_message
                std::vector<json> chatcmpl_content;

                for (const json & input_item : item.at("content")) {
                    const std::string type = json_value(input_item, "type", std::string());

                    if (type == "input_text") {
                        if (!input_item.contains("text")) {
                            throw std::invalid_argument("'Input text' requires 'text'");
                        }
                        chatcmpl_content.push_back({
                            {"text", input_item.at("text")},
                            {"type", "text"},
                        });
                    } else if (type == "input_image") {
                        // While `detail` is marked as required,
                        // it has default value("auto") and can be omitted.

                        if (!input_item.contains("image_url")) {
                            throw std::invalid_argument("'image_url' is required");
                        }
                        chatcmpl_content.push_back({
                            {"image_url", json {
                                {"url", input_item.at("image_url")}
                            }},
                            {"type", "image_url"},
                        });
                    } else if (type == "input_file") {
                        throw std::invalid_argument("'input_file' is not supported by llamacpp at this moment");
                    } else {
                        throw std::invalid_argument("'type' must be one of 'input_text', 'input_image', or 'input_file'");
                    }
                }

                if (item.contains("type")) {
                    item.erase("type");
                }
                if (item.contains("status")) {
                    item.erase("status");
                }
                item["content"] = chatcmpl_content;

                chatcmpl_messages.push_back(item);
            } else if (exists_and_is_string(item, "role") &&
                item.at("role") == "assistant" &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "message"
            ) {
                // #responses_create-input-input_item_list-item-output_message
                auto chatcmpl_content = json::array();

                // Handle both string content and array content
                if (item.contains("content") && item.at("content").is_string()) {
                    // String content - convert to text content part
                    chatcmpl_content.push_back({
                        {"text", item.at("content")},
                        {"type", "text"},
                    });
                } else if (exists_and_is_array(item, "content")) {
                    // Array content - process each item
                    for (const auto & output_text : item.at("content")) {
                        const std::string type = json_value(output_text, "type", std::string());
                        if (type == "output_text" || type == "input_text") {
                            // Accept both output_text and input_text (string content gets converted to input_text)
                            if (!exists_and_is_string(output_text, "text")) {
                                throw std::invalid_argument("'Output text' requires 'text'");
                            }
                            chatcmpl_content.push_back({
                                {"text", output_text.at("text")},
                                {"type", "text"},
                            });
                        } else if (type == "refusal") {
                            if (!exists_and_is_string(output_text, "refusal")) {
                                throw std::invalid_argument("'Refusal' requires 'refusal'");
                            }
                            chatcmpl_content.push_back({
                                {"refusal", output_text.at("refusal")},
                                {"type", "refusal"},
                            });
                        } else {
                            throw std::invalid_argument("'type' must be one of 'output_text' or 'refusal'");
                        }
                    }
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "content")) {
                        prev_msg["content"] = json::array();
                    }
                    auto & prev_content = prev_msg["content"];
                    prev_content.insert(chatcmpl_content);
                } else {
                    item.erase("status");
                    item.erase("type");
                    item["content"] = chatcmpl_content;
                    chatcmpl_messages.push_back(item);
                }
            } else if (exists_and_is_string(item, "arguments") &&
                exists_and_is_string(item, "call_id") &&
                exists_and_is_string(item, "name") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call"
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call
                std::string name = item.at("name").get<std::string>();
                if (exists_and_is_string(item, "namespace") && !item.at("namespace").get<std::string>().empty()) {
                    // recombine with the namespace through the same mapping used for the tools array
                    name = ns_table.add(item.at("namespace").get<std::string>(), name);
                }
                json tool_call = {
                    {"function", json {
                        {"arguments", item.at("arguments")},
                        {"name",      name},
                    }},
                    {"id",   item.at("call_id")},
                    {"type", "function"},
                };

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    if (!exists_and_is_array(prev_msg, "tool_calls")) {
                        prev_msg["tool_calls"] = json::array();
                    }
                    prev_msg["tool_calls"].push_back(tool_call);
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role",       "assistant"},
                        {"tool_calls", json::array({tool_call})}
                    });
                }
            } else if (exists_and_is_string(item, "call_id") &&
                (exists_and_is_string(item, "output") || exists_and_is_array(item, "output")) &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "function_call_output"
            ) {
                // #responses_create-input-input_item_list-item-function_tool_call_output
                if (item.at("output").is_string()) {
                    chatcmpl_messages.push_back(json {
                        {"content",      item.at("output")},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                } else {
                    json chatcmpl_outputs = item.at("output");
                    for (json & chatcmpl_output : chatcmpl_outputs) {
                        if (!chatcmpl_output.contains("type")) {
                            throw std::invalid_argument("Output of tool call missing 'type' field");
                        }
                        const auto type = chatcmpl_output.at("type");
                        if (type != "input_text" && type != "input_image") {
                            throw std::invalid_argument("Output of tool call should be 'Input text' or 'Input image'");
                        }
                        if (type == "input_text") {
                            chatcmpl_output["type"] = "text";
                        } else if (type == "input_image") {
                            if (!chatcmpl_output.contains("image_url")) {
                                throw std::invalid_argument("'image_url' is required");
                            }
                            chatcmpl_output["type"] = "image_url";
                            chatcmpl_output["image_url"] = json {
                                {"url", chatcmpl_output.at("image_url")}
                            };
                        }
                    }
                    chatcmpl_messages.push_back(json {
                        {"content",      chatcmpl_outputs},
                        {"role",         "tool"},
                        {"tool_call_id", item.at("call_id")},
                    });
                }
            } else if (exists_and_is_array(item, "summary") &&
                exists_and_is_string(item, "type") &&
                item.at("type") == "reasoning") {
                // #responses_create-input-input_item_list-item-reasoning

                if (!exists_and_is_array(item, "content")) {
                    throw std::invalid_argument("item['content'] is not an array");
                }
                if (item.at("content").empty()) {
                    throw std::invalid_argument("item['content'] is empty");
                }
                if (!exists_and_is_string(item.at("content")[0], "text")) {
                    throw std::invalid_argument("item['content']['text'] is not a string");
                }

                if (merge_prev) {
                    auto & prev_msg = chatcmpl_messages.back();
                    prev_msg["reasoning_content"] = item.at("content")[0].at("text");
                } else {
                    chatcmpl_messages.push_back(json {
                        {"role", "assistant"},
                        {"content", json::array()},
                        {"reasoning_content", item.at("content")[0].at("text")},
                    });
                }
            } else {
                throw std::invalid_argument("Cannot determine type of 'item'");
            }
        }
    } else {
        throw std::invalid_argument("'input' must be a string or array of objects");
    }

    chatcmpl_body["messages"] = chatcmpl_messages;

    if (response_body.contains("tools")) {
        chatcmpl_body.erase("tools");
        if (!chatcmpl_tools.empty()) {
            chatcmpl_body["tools"] = chatcmpl_tools;
        }
    }

    if (response_body.contains("max_output_tokens")) {
        chatcmpl_body.erase("max_output_tokens");
        chatcmpl_body["max_tokens"] = response_body["max_output_tokens"];
    }

    if (response_body.contains("reasoning")) {
        // Only "effort" is handled so far
        const json & reasoning = response_body.at("reasoning");
        if (reasoning.contains("effort")) {
            chatcmpl_body["reasoning_effort"] = reasoning.at("effort");
        }
        chatcmpl_body.erase("reasoning");
    }

    if (response_body.contains("text")) {
        const json & text = response_body.at("text");
        if (!text.is_object()) {
            throw std::invalid_argument("'text' must be an object");
        }

        chatcmpl_body.erase("text");
        if (text.contains("format")) {
            const json & format = text.at("format");
            if (!format.is_object()) {
                throw std::invalid_argument("'text.format' must be an object");
            }

            const std::string type = json_value(format, "type", std::string());
            if (type == "json_schema") {
                chatcmpl_body["response_format"] = {
                    {"type", "json_schema"},
                    {"json_schema", format},
                };
                chatcmpl_body["response_format"]["json_schema"].erase("type");
            } else if (type == "json_object" || type == "text") {
                chatcmpl_body["response_format"] = format;
            } else if (!type.empty()) {
                throw std::invalid_argument("'text.format.type' must be one of 'text', 'json_object', or 'json_schema'");
            }
        }
    }

    // llama.cpp params (e.g. seed, min_p) go under extra_params and are merged into the converted body
    if (response_body.contains("extra_params")) {
        chatcmpl_body.erase("extra_params");
        if (response_body.at("extra_params").is_object()) {
            for (const auto & [key, value] : response_body.at("extra_params").items()) {
                chatcmpl_body[key] = value;
            }
        }
    }

    // the namespace table is converter-owned per-request state for the result
    // formation: erase any client-supplied value (top-level, or smuggled in via
    // extra_params above) before setting our own; absent when the table is empty
    chatcmpl_body.erase(OAICOMPAT_RESP_NS_MAP_KEY);
    if (!ns_table.by_flat.empty()) {
        chatcmpl_body[OAICOMPAT_RESP_NS_MAP_KEY] = ns_table.by_flat;
    }

    return chatcmpl_body;
}

// Edits the cch section of an "x-anthropic-billing-header" system prompt.
// Does nothing to any other prompt.
//
// This is a claude message with a "cch=ef01a" attribute that breaks prefix caching.
// The cch stamp is a whitebox end-to-end integrity hint. It's not meaningful as a
// system prompt data, particularly to llama.cpp, but its presence means the prefix
// cache will not get past it: It changes on each request.
//
// Reference: https://github.com/ggml-org/llama.cpp/pull/21793
// Example header:
// ```
// x-anthropic-billing-header: cc_version=2.1.101.e51; cc_entrypoint=cli; cch=a5145;You are Claude Code, Anthropic's official CLI for Claude.
//                                                                            ^^^^^
// ```
static void normalize_anthropic_billing_header(std::string & system_text) {
    if (system_text.rfind("x-anthropic-billing-header:", 0) != 0) {
        return;
    }

    const size_t header_prefix_length = strlen("x-anthropic-billing-header:");
    const size_t cch_length = 5;
    const size_t index_cch = system_text.find("cch=", header_prefix_length);
    if (index_cch == std::string::npos) {
        return;
    }

    const size_t index_replace = index_cch + 4;
    if (index_replace + cch_length < system_text.length() && system_text[index_replace + cch_length] == ';') {
        for (size_t i = 0; i < cch_length; ++i) {
            system_text[index_replace + i] = 'f';
        }
    } else {
        LOG_ERR("anthropic string not as expected: %s", system_text.c_str());
    }
}

json server_chat_convert_anthropic_to_oai(const json & body) {
    json oai_body;

    // Convert system prompt
    json oai_messages = json::array();
    auto system_param = json_value(body, "system", json());
    if (!system_param.is_null()) {
        std::string system_content;

        if (system_param.is_string()) {
            system_content = system_param.get<std::string>();
            normalize_anthropic_billing_header(system_content);
        } else if (system_param.is_array()) {
            for (const auto & block : system_param) {
                if (json_value(block, "type", std::string()) == "text") {
                    auto system_text = json_value(block, "text", std::string());
                    normalize_anthropic_billing_header(system_text);
                    system_content += system_text;
                }
            }
        }

        oai_messages.push_back({
            {"role", "system"},
            {"content", system_content}
        });
    }

    // Convert messages
    if (!body.contains("messages")) {
        throw std::runtime_error("'messages' is required");
    }
    const json & messages = body.at("messages");
    if (messages.is_array()) {
        for (const auto & msg : messages) {
            std::string role = json_value(msg, "role", std::string());

            if (!msg.contains("content")) {
                if (role == "assistant") {
                    continue;
                }
                oai_messages.push_back(msg);
                continue;
            }

            const json & content = msg.at("content");

            if (content.is_string()) {
                oai_messages.push_back(msg);
                continue;
            }

            if (!content.is_array()) {
                oai_messages.push_back(msg);
                continue;
            }

            json tool_calls = json::array();
            json converted_content = json::array();
            json tool_results = json::array();
            std::string reasoning_content;
            bool has_tool_calls = false;

            for (const auto & block : content) {
                std::string type = json_value(block, "type", std::string());

                if (type == "text") {
                    converted_content.push_back({{"type", "text"}, {"text", json_value(block, "text", std::string())}});
                } else if (type == "thinking") {
                    reasoning_content += json_value(block, "thinking", std::string());
                } else if (type == "image") {
                    json source = json_value(block, "source", json::object());
                    std::string source_type = json_value(source, "type", std::string());

                    if (source_type == "base64") {
                        std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                        std::string data = json_value(source, "data", std::string());
                        std::ostringstream ss;
                        ss << "data:" << media_type << ";base64," << data;

                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", ss.str()}
                            }}
                        });
                    } else if (source_type == "url") {
                        std::string url = json_value(source, "url", std::string());
                        converted_content.push_back({
                            {"type", "image_url"},
                            {"image_url", {
                                {"url", url}
                            }}
                        });
                    }
                } else if (type == "tool_use") {
                    tool_calls.push_back({
                        {"id", json_value(block, "id", std::string())},
                        {"type", "function"},
                        {"function", {
                            {"name", json_value(block, "name", std::string())},
                            {"arguments", json_value(block, "input", json::object()).dump()}
                        }}
                    });
                    has_tool_calls = true;
                } else if (type == "tool_result") {
                    std::string tool_use_id = json_value(block, "tool_use_id", std::string());

                    auto result_content = json_value(block, "content", json());
                    if (result_content.is_string()) {
                        tool_results.push_back({
                            {"role", "tool"},
                            {"tool_call_id", tool_use_id},
                            {"content", result_content.get<std::string>()}
                        });
                    } else if (result_content.is_array()) {
                        // Single-pass: build both text and content_parts, decide format at the end
                        std::string result_text;
                        json content_parts = json::array();
                        bool keep_parts = false; // images or tool references

                        for (const auto & c : result_content) {
                            std::string c_type = json_value(c, "type", std::string());
                            if (c_type == "text") {
                                std::string text = json_value(c, "text", std::string());
                                result_text += text;
                                content_parts.push_back({
                                    {"type", "text"},
                                    {"text", text}
                                });
                            } else if (c_type == "image") {
                                keep_parts = true;
                                json source = json_value(c, "source", json::object());
                                std::string source_type = json_value(source, "type", std::string());
                                if (source_type == "base64") {
                                    std::string media_type = json_value(source, "media_type", std::string("image/jpeg"));
                                    std::string data = json_value(source, "data", std::string());
                                    std::string url = "data:" + media_type + ";base64," + data;
                                    content_parts.push_back({
                                        {"type", "image_url"},
                                        {"image_url", {{"url", url}}}
                                    });
                                } else if (source_type == "url") {
                                    content_parts.push_back({
                                        {"type", "image_url"},
                                        {"image_url", {{"url", json_value(source, "url", std::string())}}}
                                    });
                                }
                            } else if (c_type == "tool_reference") {
                                // tool search result naming a deferred tool
                                keep_parts = true;
                                content_parts.push_back({
                                    {"type", "tool_reference"},
                                    {"name", json_value(c, "tool_name", std::string())}
                                });
                            }
                        }

                        if (!keep_parts) {
                            // Text-only: collapse to a plain string for maximum compatibility
                            tool_results.push_back({
                                {"role", "tool"},
                                {"tool_call_id", tool_use_id},
                                {"content", result_text}
                            });
                        } else {
                            // images or tool references: keep array content parts
                            tool_results.push_back({
                                {"role", "tool"},
                                {"tool_call_id", tool_use_id},
                                {"content", content_parts}
                            });
                        }
                    } else {
                        tool_results.push_back({
                            {"role", "tool"},
                            {"tool_call_id", tool_use_id},
                            {"content", ""}
                        });
                    }
                }
            }

            if (!converted_content.empty() || has_tool_calls || !reasoning_content.empty()) {
                json new_msg = {{"role", role}};
                if (converted_content.size() == 1 && json_value(converted_content[0], "type", std::string()) == "text") {
                    new_msg["content"] = converted_content[0].at("text");
                } else if (!converted_content.empty()) {
                    new_msg["content"] = converted_content;
                } else if (has_tool_calls || !reasoning_content.empty()) {
                    new_msg["content"] = "";
                }
                if (!tool_calls.empty()) {
                    new_msg["tool_calls"] = tool_calls;
                }
                if (!reasoning_content.empty()) {
                    new_msg["reasoning_content"] = reasoning_content;
                }
                oai_messages.push_back(new_msg);
            }

            for (const auto & tool_msg : tool_results) {
                oai_messages.push_back(tool_msg);
            }
        }
    }

    oai_body["messages"] = oai_messages;

    // Convert tools
    if (body.contains("tools")) {
        const json & tools = body.at("tools");
        if (tools.is_array()) {
            json oai_tools = json::array();
            for (const auto & tool : tools) {
                oai_tools.push_back({
                    {"type", "function"},
                    {"function", {
                        {"name", json_value(tool, "name", std::string())},
                        {"description", json_value(tool, "description", std::string())},
                        {"parameters", tool.contains("input_schema") ? tool.at("input_schema") : json::object()}
                    }}
                });
                if (tool.contains("defer_loading")) {
                    oai_tools.back()["defer_loading"] = tool.at("defer_loading");
                }
            }
            oai_body["tools"] = oai_tools;
        }
    }

    // Convert tool_choice
    if (body.contains("tool_choice")) {
        const json & tc = body.at("tool_choice");
        if (tc.is_object()) {
            std::string type = json_value(tc, "type", std::string());
            if (type == "auto") {
                oai_body["tool_choice"] = "auto";
            } else if (type == "tool") {
                oai_body["tool_choice"] = {
                    {"type", "function"},
                    {"function", {{"name", tc.at("name")}}},
                };
            } else if (type == "any") {
                oai_body["tool_choice"] = "required";
            }
        }
    }

    // Convert stop_sequences to stop
    if (body.contains("stop_sequences")) {
        oai_body["stop"] = body.at("stop_sequences");
    }

    // Handle max_tokens (required in Anthropic, but we're permissive)
    if (body.contains("max_tokens")) {
        oai_body["max_tokens"] = body.at("max_tokens");
    } else {
        oai_body["max_tokens"] = 4096;
    }

    // Pass through common params
    for (const auto & key : {"temperature", "top_p", "top_k", "stream", "chat_template_kwargs", "id_slot"}) {
        if (body.contains(key)) {
            oai_body[key] = body.at(key);
        }
    }

    // Handle Anthropic-specific thinking param
    if (body.contains("thinking")) {
        json thinking = json_value(body, "thinking", json::object());
        std::string thinking_type = json_value(thinking, "type", std::string());
        if (thinking_type == "enabled") {
            int budget_tokens = json_value(thinking, "budget_tokens", 10000);
            oai_body["thinking_budget_tokens"] = budget_tokens;
        }
    }

    // Handle Anthropic-specific output_config param
    if (body.contains("output_config")) {
        json output_config = json_value(body, "output_config", json::object());
        std::string effort = json_value(output_config, "effort", std::string());
        if (!effort.empty()) {
            oai_body["reasoning_effort"] = effort;
        }
    }

    // Handle Anthropic-specific metadata param
    if (body.contains("metadata")) {
        json metadata = json_value(body, "metadata", json::object());
        std::string user_id = json_value(metadata, "user_id", std::string());
        if (!user_id.empty()) {
            oai_body["__metadata_user_id"] = user_id;
        }
    }

    // llama.cpp params (e.g. seed, min_p) go under extra_params and are merged into the converted body
    if (body.contains("extra_params") && body.at("extra_params").is_object()) {
        for (const auto & [key, value] : body.at("extra_params").items()) {
            oai_body[key] = value;
        }
    }

    return oai_body;
}

json server_chat_msg_diff_to_json_oaicompat(const common_chat_msg_diff & diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call;
        tool_call["index"] = diff.tool_call_index;
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"]   = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = function;
        }
        delta["tool_calls"] = json::array({ tool_call });
    }
    return delta;
}

json convert_transcriptions_to_chatcmpl(
        const json & inp_body,
        const common_chat_templates * tmpls,
        const std::map<std::string, uploaded_file> & in_files,
        std::vector<raw_buffer> & out_files,
        bool force_pure_content) {
    // TODO @ngxson : this function may need to be improved in the future
    // handle input files
    out_files.clear();
    auto it = in_files.find("file");
    if (it != in_files.end()) {
        out_files.push_back(it->second.data);
    } else {
        throw std::invalid_argument("No input file found for transcription");
    }

    // handle input data
    std::string prompt          = json_value(inp_body, "prompt", std::string());
    std::string language        = json_value(inp_body, "language", std::string());
    std::string response_format = json_value(inp_body, "response_format", std::string("json"));
    if (response_format != "json") {
        throw std::invalid_argument("Only 'json' response_format is supported for transcription");
    }
    common_chat_prompt_preset preset = common_chat_get_asr_prompt(tmpls, language, 0.0, prompt);
    if (preset.needs_audio_length) {
        mtmd_helper_media_meta meta;
        if (mtmd_helper_get_media_meta(out_files[0].data(), out_files[0].size(), mtmd_helper_init_opt_default(), &meta) != 0 ||
                meta.type != MTMD_HELPER_MEDIA_TYPE_AUDIO || meta.duration < 0) {
            throw std::invalid_argument("the input file is not a supported audio file");
        }
        preset = common_chat_get_asr_prompt(tmpls, language, meta.duration, prompt);
    }
    if (prompt.empty() || preset.has_context) {
        prompt = preset.user;
    }
    if (!language.empty() && !preset.has_language) {
        prompt += string_format(" (language: %s)", language.c_str());
    }
    // the media marker part is only accepted with allow_media_marker_parts in oaicompat_chat_params_parse()
    json content = json::array();
    auto add_media = [&]() { content.push_back({{"type", "media_marker"}, {"text", get_media_marker()}}); };
    if (preset.media_first) {
        add_media();
    }
    if (!prompt.empty()) {
        content.push_back({{"type", "text"}, {"text", prompt}});
    }
    if (!preset.media_first) {
        add_media();
    }

    json messages = json::array();
    if (!preset.system.empty()) {
        messages.push_back({{"role", "system"}, {"content", preset.system}});
    }
    messages.push_back({{"role", "user"}, {"content", content}});
    // the pure content parser does not continue a prefill, so let the model detect the language
    if (force_pure_content) {
        preset.assistant_prefix.clear();
    }
    if (!preset.assistant_prefix.empty()) {
        messages.push_back({{"role", "assistant"}, {"content", preset.assistant_prefix}});
    }

    json chatcmpl_body = inp_body; // copy all fields
    chatcmpl_body["messages"] = messages;
    if (!preset.assistant_prefix.empty()) {
        // continue the prefix also with --no-prefill-assistant or client fields, and parse it out of the transcript
        chatcmpl_body["continue_final_message"] = true;
        chatcmpl_body["add_generation_prompt"]  = false;
        chatcmpl_body["reasoning_format"]       = "auto";
    }

    // because input from form-data, everything is string, we need to correct the types here
    std::string stream = json_value(inp_body, "stream", std::string("false"));
    chatcmpl_body["stream"] = stream == "true";

    if (inp_body.contains("max_tokens")) {
        std::string inp = inp_body["max_tokens"].get<std::string>();
        chatcmpl_body["max_tokens"] = std::stoul(inp);
    }

    if (inp_body.contains("temperature")) {
        std::string inp = inp_body["temperature"].get<std::string>();
        chatcmpl_body["temperature"] = std::stof(inp);
    }

    return chatcmpl_body;
}

json convert_speech_to_tts(const json & inp_body) {
    json tts_body = inp_body; // copy all fields

    // a custom voice is given as {"id": "..."}
    if (inp_body.contains("voice") && inp_body.at("voice").is_object()) {
        tts_body["voice"] = json_value(inp_body.at("voice"), "id", std::string());
    }

    // the default of the OpenAI API is mp3, we have no encoder for it
    const std::string response_format = json_value(inp_body, "response_format", std::string("wav"));
    if (response_format == "pcm") {
        tts_body["response_format"] = "pcm16"; // "pcm" is float32 in /tts
    } else if (response_format == "wav") {
        tts_body["response_format"] = "wav";
    } else {
        throw std::invalid_argument("Only 'wav' and 'pcm' response_format are supported for speech");
    }

    const std::string stream_format = json_value(inp_body, "stream_format", std::string());
    if (stream_format == "audio") {
        tts_body["stream"] = true;
    } else if (!stream_format.empty()) {
        throw std::invalid_argument("Only 'audio' stream_format is supported for speech");
    }

    if (!json_value(inp_body, "instructions", std::string()).empty()) {
        SRV_WRN("%s", "'instructions' is not supported for speech and is ignored\n");
    }

    return tts_body;
}

llama_tokens server_chat_get_asr_prompt(const llama_model * model) {
    const char * src = llama_model_chat_template(model, "asr");
    if (src == nullptr) {
        return {};
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const llama_token bos = llama_vocab_bos(vocab);
    const common_chat_template tmpl(src, bos == LLAMA_TOKEN_NULL ? "" : common_token_to_piece(vocab, bos, true), "");
    jinja::context ctx(tmpl.source());
    jinja::global_from_json(ctx, json {
        {"bos_token",             tmpl.bos_token()},
        {"messages",              json::array()},
        {"add_generation_prompt", true},
    }, false);
    jinja::runtime runtime(ctx);
    const std::string prompt = jinja::runtime::gather_string_parts(runtime.execute(tmpl.prog))->as_string().str();
    return common_tokenize(vocab, prompt, false, true);
}
