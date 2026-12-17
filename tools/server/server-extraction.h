#pragma once

#include "server-common.h"
#include "server-task.h"

#include <string>
#include <vector>

// typed extraction models (clairic, /v1/extraction API)
// the head of the model reads each field in one forward pass, no token is generated
//
// note: the reference runtime answers the text, number, boolean, enum and object fields by generation, they are not supported here

// a field of the prompt, read by the head
struct server_extraction_query {
    std::string name;
    json        spec;      // "type" is the type written in the prompt: date, time, datetime, number, duration, estimate, list
    int32_t     row = -1;  // index of its row in the result of the task, -1 if the row is not read
};

// a field of the request
struct server_extraction_field {
    std::string         name;
    json                spec;
    std::vector<size_t> queries; // forecast: its steps, list: its items, else the field itself
};

struct server_extraction_request {
    std::string state;
    std::string reference_date;
    bool        include_quantiles = false;
    bool        return_state_text = false;

    std::vector<server_extraction_field> fields;
    std::vector<server_extraction_query> queries; // in the order of the prompt
};

struct server_extraction_context {
    bool supported = false;

    // max spans in one prompt, see llama_n_spans_max(), set after init()
    uint32_t n_spans_max = 0;

    // read the "<arch>.decision.type" metadata, supported stays false if the model has no extraction head
    void init(const llama_model * model);

    // throw std::invalid_argument on bad input
    server_extraction_request parse_request(const json & body) const;

    // set the prompt, and the spans that the head reads
    void fill_task(const server_extraction_request & request, server_task & task) const;

    // rows: the rows of the queries, see llama_extract_row
    json format_answers(const server_extraction_request & request, const std::vector<float> & rows, bool & truncated) const;

    size_t n_state_tokens(const server_extraction_request & request) const;

private:
    const llama_vocab * vocab = nullptr;

    // the prompt of the 9B model has one more sentence in the instructions of a date
    bool date_role_guidance = false;
};
