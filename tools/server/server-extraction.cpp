#include "server-extraction.h"

#include "../../src/llama-ext.h" // staging API: llama_pool_span_type, llama_extract_row

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdlib>
#include <set>
#include <stdexcept>

// prompt and decoding follow clairic_runtime/model.py and clairic_runtime/schema.py of the model repo

static const std::string EXTRACT_SYSTEM_PREFIX =
    "<|im_start|>system\n"
    "Fill each field with a value of its type, following its instructions and the question's scope. "
    "For document-specific extraction, use the supplied input and return not stated when the requested information is missing. "
    "Preserve exact text, names and numbers unless normalization or a derived answer is requested. "
    "General factual questions may use reliable prior knowledge unless the instructions restrict answers to the supplied evidence; "
    "return not stated when the answer cannot be determined reliably. "
    "A list holds every matching item in the requested order, including repeated items. "
    "Estimates and forecasts predict distributions over the declared range and supported below-range or above-range outcomes. "
    "Follow the requested units, time intervals and horizons."
    "\nFields:\n";
static const std::string EXTRACT_USER_PREFIX      = "<|im_end|>\n<|im_start|>user\n";
static const std::string EXTRACT_ASSISTANT_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n";
static const std::string EXTRACT_ANSWER_CUE       = "\nAnswer:";
static const std::string EXTRACT_DATE_ROLE        = "Follow field instructions. Match the requested date role; null if unavailable.";

static const int EXTRACT_N_EXPONENT     = 29;
static const int EXTRACT_MIN_EXPONENT   = -12;
static const int EXTRACT_MAX_EXPONENT   = 15;
static const int EXTRACT_N_DIGIT        = 12; // digits of a number
static const int EXTRACT_N_EDGE_DIGIT   = 4;  // digits of a number that an estimate reads
static const int EXTRACT_N_BIN          = 256;
static const int EXTRACT_N_GROUP        = 10;
static const int EXTRACT_N_GROUP_CLASS  = 1000;
static const int EXTRACT_GROUP_LOW      = -4; // the first group has the digits of 10^-12 to 10^-10
static const int EXTRACT_SLOT_YEAR      = 12;
static const int EXTRACT_SLOT_DAY       = 16;
static const int EXTRACT_SLOT_HOUR      = 18;
static const int EXTRACT_SLOT_MINUTE    = 20;
static const int EXTRACT_SLOT_SECOND    = 22;
static const int EXTRACT_YEAR_LOW       = 1800;
static const int EXTRACT_N_YEAR         = 400;
static const int EXTRACT_N_LIST_ITEM    = 32;
static const int EXTRACT_MAX_DECIMALS   = 6;
static const int EXTRACT_MAX_HORIZON    = 64;
static const double EXTRACT_MASKED      = -1e9;
static const double EXTRACT_NULL_THRESHOLD = 0.5;

static const std::vector<std::string> EXTRACT_DURATION_UNITS = { "seconds", "minutes", "hours", "days", "weeks", "months", "years" };
static const std::vector<std::string> EXTRACT_INTERVALS      = { "step", "minute", "hour", "day", "week", "month", "quarter", "year" };

// answered by generation in the reference runtime
static const std::set<std::string> EXTRACT_GENERATED_TYPES = { "text", "number", "boolean", "enum", "object" };

static std::invalid_argument extraction_error(const std::string & name, const std::string & message) {
    return std::invalid_argument("field " + name + ": " + message);
}

//
// dates
//

static bool extraction_is_leap(int64_t year) {
    return (year % 4 == 0 && year % 100 != 0) || year % 400 == 0;
}

static int extraction_days_in_month(int64_t year, int month) {
    static const int days[12] = { 31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31 };
    return month == 2 && extraction_is_leap(year) ? 29 : days[month - 1];
}

// day 1 is 0001-01-01
static int64_t extraction_date_ordinal(int64_t year, int month, int day) {
    const int64_t y   = year - 1;
    int64_t       res = y * 365 + y / 4 - y / 100 + y / 400;
    for (int m = 1; m < month; m++) {
        res += extraction_days_in_month(year, m);
    }
    return res + day;
}

static std::string extraction_format_date(int64_t year, int month, int day) {
    return string_format("%04d-%02d-%02d", (int) year, month, day);
}

static std::string extraction_ordinal_date(int64_t ordinal) {
    int64_t year = 1 + (ordinal - 1) / 366;
    while (extraction_date_ordinal(year + 1, 1, 1) <= ordinal) {
        year++;
    }
    int month = 1;
    int64_t day = ordinal - extraction_date_ordinal(year, 1, 1) + 1;
    while (day > extraction_days_in_month(year, month)) {
        day -= extraction_days_in_month(year, month);
        month++;
    }
    return extraction_format_date(year, month, (int) day);
}

// YYYY-MM-DD
static bool extraction_parse_date(const std::string & text, int64_t & year, int & month, int & day) {
    if (text.size() != 10 || text[4] != '-' || text[7] != '-') {
        return false;
    }
    int values[3] = { 0, 0, 0 };
    for (size_t i = 0; i < text.size(); i++) {
        if (i == 4 || i == 7) {
            continue;
        }
        if (text[i] < '0' || text[i] > '9') {
            return false;
        }
        int & value = values[i < 4 ? 0 : i < 7 ? 1 : 2];
        value = value * 10 + (text[i] - '0');
    }
    year  = values[0];
    month = values[1];
    day   = values[2];
    return year >= 1 && month >= 1 && month <= 12 && day >= 1 && day <= extraction_days_in_month(year, month);
}

//
// range of an estimate
//

static bool extraction_is_date_estimate(const json & spec) {
    return spec.contains("min") && spec.at("min").is_string();
}

// day, month or year
static std::string extraction_date_granularity(const json & spec) {
    if (spec.contains("step") && spec.at("step").is_string()) {
        const std::string step = spec.at("step");
        if (step == "month" || step == "year") {
            return step;
        }
    }
    return "day";
}

static double extraction_date_index(const std::string & text, const std::string & granularity) {
    int64_t year = 0;
    int month = 0;
    int day = 0;
    if (!extraction_parse_date(text, year, month, day)) {
        throw std::invalid_argument("invalid date: " + text);
    }
    if (granularity == "month") {
        return double(year * 12 + month - 1);
    }
    if (granularity == "year") {
        return double(year);
    }
    return double(extraction_date_ordinal(year, month, day));
}

static std::string extraction_index_date(double index, const std::string & granularity) {
    const int64_t whole = (int64_t) std::nearbyint(index);
    if (granularity == "month") {
        return extraction_format_date(whole / 12, (int) (whole % 12) + 1, 1);
    }
    if (granularity == "year") {
        return extraction_format_date(whole, 1, 1);
    }
    return extraction_ordinal_date(whole);
}

struct extraction_range {
    double low   = 0.0;
    double high  = 0.0;
    bool   log   = false;
    double step  = 0.0;   // 0 if none
    bool   dates = false; // the values are dates
    std::string granularity = "day";
};

static extraction_range extraction_get_range(const json & spec) {
    extraction_range res;
    if (extraction_is_date_estimate(spec)) {
        res.dates       = true;
        res.granularity = extraction_date_granularity(spec);
        res.low         = extraction_date_index(spec.at("min"), res.granularity);
        res.high        = extraction_date_index(spec.at("max"), res.granularity);
        res.step        = 1.0;
        if (res.granularity == "day" && spec.contains("step") && spec.at("step").is_number()) {
            res.step = spec.at("step").get<double>();
        }
        return res;
    }
    res.low  = spec.at("min").get<double>();
    res.high = spec.at("max").get<double>();
    res.log  = spec.value("scale", "linear") == "log";
    if (spec.contains("step") && spec.at("step").is_number()) {
        res.step = spec.at("step").get<double>();
    }
    return res;
}

static double extraction_from_unit(double position, const extraction_range & range) {
    position = std::min(1.0, std::max(0.0, position));
    double value;
    if (range.log) {
        value = std::exp(std::log(range.low) + position * (std::log(range.high) - std::log(range.low)));
    } else {
        value = range.low + position * (range.high - range.low);
    }
    return std::min(range.high, std::max(range.low, value));
}

// same as float(f"{value:.12g}")
static double extraction_round_12(double value) {
    return std::strtod(string_format("%.12g", value).c_str(), nullptr);
}

static double extraction_snap(double value, const extraction_range & range, bool quantile) {
    const double step  = range.step;
    const double first = extraction_round_12(std::ceil(range.low / step - 1e-9) * step);
    const double last  = extraction_round_12(std::floor(range.high / step + 1e-9) * step);
    const double snapped = quantile
        ? std::ceil((value - step / 2) / step - 1e-9) * step
        : std::nearbyint(value / step) * step;
    return extraction_round_12(std::min(last, std::max(first, snapped)));
}

//
// request
//

// an integer option in [low, high]
static bool extraction_is_int(const json & value, int low, int high) {
    return value.is_number_integer() && value.get<double>() >= low && value.get<double>() <= high;
}

static std::string extraction_number_options(const json & spec) {
    if (spec.value("integer", false)) {
        return ", integer";
    }
    if (spec.contains("decimals")) {
        return string_format(", %d decimals", spec.at("decimals").get<int>());
    }
    return "";
}

static std::string extraction_format_bound(double value) {
    if (std::floor(value) == value && std::fabs(value) < 1e15) {
        return string_format("%lld", (long long) value);
    }
    return string_format("%.6g", value);
}

// the line of a field in the prompt
static std::string extraction_field_line(const std::string & name, const json & spec) {
    const std::string type = spec.at("type");
    const std::string unit = string_strip(spec.value("unit", ""));

    std::string head;
    if (type == "estimate" && extraction_is_date_estimate(spec)) {
        head = "estimate date, " + spec.at("min").get<std::string>() + " to " + spec.at("max").get<std::string>();
        const std::string granularity = extraction_date_granularity(spec);
        if (granularity != "day") {
            head += ", by " + granularity;
        } else if (spec.contains("step") && spec.at("step").get<double>() != 1.0) {
            head += ", step " + extraction_format_bound(spec.at("step").get<double>()) + " days";
        }
    } else if (type == "estimate") {
        head = "estimate" + (unit.empty() ? "" : " " + unit)
            + ", " + extraction_format_bound(spec.at("min").get<double>())
            + " to " + extraction_format_bound(spec.at("max").get<double>())
            + ", " + spec.value("scale", "linear") + " scale";
        if (spec.contains("step")) {
            head += ", step " + extraction_format_bound(spec.at("step").get<double>());
        }
    } else if (type == "list") {
        head = "list of " + spec.at("items").get<std::string>() + (unit.empty() ? "" : " (" + unit + ")");
    } else if (type == "duration") {
        head = "duration in " + (unit.empty() ? "seconds" : unit) + extraction_number_options(spec);
    } else {
        head = type + (type == "number" ? extraction_number_options(spec) : "") + (unit.empty() ? "" : " (" + unit + ")");
    }

    const std::string instructions = spec.value("instructions", "");
    return name + ": " + head + "." + (instructions.empty() ? "" : " " + instructions);
}

static void extraction_check_keys(const std::string & name, const json & spec, const std::set<std::string> & allowed) {
    for (const auto & [key, value] : spec.items()) {
        (void) value;
        if (key != "type" && key != "instructions" && key != "nullable" && allowed.count(key) == 0) {
            throw extraction_error(name, "unknown option " + key);
        }
    }
}

static void extraction_check_numeric(const std::string & name, const json & spec) {
    if (spec.contains("integer") && !spec.at("integer").is_boolean()) {
        throw extraction_error(name, "integer must be true or false");
    }
    if (spec.contains("decimals")) {
        const json & decimals = spec.at("decimals");
        if (!extraction_is_int(decimals, 0, EXTRACT_MAX_DECIMALS)) {
            throw extraction_error(name, string_format("decimals must be an integer from 0 to %d", EXTRACT_MAX_DECIMALS));
        }
        if (spec.value("integer", false) && decimals.get<int>() != 0) {
            throw extraction_error(name, "an integer field has 0 decimals");
        }
    }
}

static void extraction_check_estimate(const std::string & name, const json & spec) {
    if (!spec.contains("min") || !spec.contains("max")) {
        throw extraction_error(name, "min and max are required");
    }
    const std::string scale = spec.value("scale", "linear");
    if (extraction_is_date_estimate(spec)) {
        if (!spec.at("max").is_string() || scale != "linear") {
            throw extraction_error(name, "a date estimate has ISO dates as bounds and a linear scale");
        }
        if (spec.contains("step")) {
            const json & step = spec.at("step");
            const bool is_days = step.is_number() && step.get<double>() >= 1.0 && std::floor(step.get<double>()) == step.get<double>();
            const bool is_unit = step.is_string() && (step.get<std::string>() == "month" || step.get<std::string>() == "year");
            if (!is_days && !is_unit) {
                throw extraction_error(name, "the step of a date estimate is a number of days, \"month\" or \"year\"");
            }
        }
        const extraction_range range = extraction_get_range(spec);
        if (!(range.low < range.high) || (range.high - range.low) / range.step < 1.0) {
            throw extraction_error(name, "invalid range");
        }
        return;
    }
    if (!spec.at("min").is_number() || !spec.at("max").is_number() || (scale != "linear" && scale != "log")) {
        throw extraction_error(name, "invalid range");
    }
    if (spec.contains("step") && !spec.at("step").is_number()) {
        throw extraction_error(name, "the step must be a number");
    }
    const extraction_range range = extraction_get_range(spec);
    if (!std::isfinite(range.low) || !std::isfinite(range.high) || !(range.low < range.high)) {
        throw extraction_error(name, "invalid range");
    }
    if (range.log && range.low <= 0.0) {
        throw extraction_error(name, "a log scale needs a positive minimum");
    }
    if (spec.contains("step")) {
        const double n_step = (range.high - range.low) / range.step;
        if (!std::isfinite(range.step) || range.step <= 0.0 || n_step < 1.0 || n_step > 1e6) {
            throw extraction_error(name, "invalid step");
        }
    }
}

void server_extraction_context::init(const llama_model * model) {
    *this = server_extraction_context(); // the model can be reloaded

    if (common_get_decision_type(model) != COMMON_DECISION_TYPE_CLAIRIC) {
        return;
    }

    vocab     = llama_model_get_vocab(model);
    supported = true;

    // the 27B model was trained without this sentence
    date_role_guidance = llama_model_n_embd(model) == 4096;
}

server_extraction_request server_extraction_context::parse_request(const json & body) const {
    // a letter or "_", then letters, digits, "_", "." or "-", 64 characters at most
    auto is_name = [](const std::string & name) {
        if (name.empty() || name.size() > 64 || (!std::isalpha((unsigned char) name[0]) && name[0] != '_')) {
            return false;
        }
        for (const unsigned char c : name) {
            if (!std::isalnum(c) && c != '_' && c != '.' && c != '-') {
                return false;
            }
        }
        return true;
    };

    if (!body.is_object()) {
        throw std::invalid_argument("the request must be an object");
    }
    for (const auto & [key, value] : body.items()) {
        (void) value;
        if (key != "model" && key != "state" && key != "fields" && key != "reference_date" && key != "options" && key != "images" && key != "documents") {
            throw std::invalid_argument("unknown option " + key);
        }
    }
    for (const char * key : { "images", "documents" }) {
        if (body.contains(key) && !body.at(key).empty()) {
            throw std::invalid_argument(std::string(key) + " are not supported");
        }
    }

    server_extraction_request res;

    if (!body.contains("state") || !body.at("state").is_string()) {
        throw std::invalid_argument("\"state\" must be a string");
    }
    res.state = body.at("state").get<std::string>();
    if (string_strip(res.state).empty()) {
        throw std::invalid_argument("\"state\" must not be empty");
    }

    if (body.contains("reference_date") && !body.at("reference_date").is_null()) {
        int64_t year = 0;
        int month = 0;
        int day = 0;
        if (!body.at("reference_date").is_string() || !extraction_parse_date(body.at("reference_date"), year, month, day)) {
            throw std::invalid_argument("\"reference_date\" must be an ISO date");
        }
        res.reference_date = body.at("reference_date").get<std::string>();
    }

    if (body.contains("options")) {
        const json & options = body.at("options");
        if (!options.is_object()) {
            throw std::invalid_argument("\"options\" must be an object");
        }
        for (const auto & [key, value] : options.items()) {
            if ((key != "include_quantiles" && key != "return_state_text") || !value.is_boolean()) {
                throw std::invalid_argument("invalid option " + key);
            }
        }
        res.include_quantiles = options.value("include_quantiles", false);
        res.return_state_text = options.value("return_state_text", false);
    }

    if (!body.contains("fields") || !body.at("fields").is_object() || body.at("fields").empty()) {
        throw std::invalid_argument("\"fields\" must declare at least one field");
    }

    std::set<std::string> names;
    auto add_query = [&](server_extraction_field & field, const std::string & name, const json & spec) {
        if (!names.insert(name).second) {
            throw extraction_error(name, "the name is used twice");
        }
        field.queries.push_back(res.queries.size());
        res.queries.push_back({ name, spec, -1 });
    };

    for (const auto & [name, spec] : body.at("fields").items()) {
        if (!is_name(name)) {
            throw std::invalid_argument("invalid field name: " + name);
        }
        if (!spec.is_object() || !spec.contains("type") || !spec.at("type").is_string()) {
            throw extraction_error(name, "unknown field type");
        }
        const std::string type = spec.at("type");
        if (EXTRACT_GENERATED_TYPES.count(type) > 0) {
            throw extraction_error(name, "the type " + type + " is not supported, only the types read by the head of the model are");
        }
        if (spec.contains("instructions") && !spec.at("instructions").is_string()) {
            throw extraction_error(name, "instructions must be a string");
        }
        if (spec.contains("nullable") && !spec.at("nullable").is_boolean()) {
            throw extraction_error(name, "nullable must be true or false");
        }
        if (spec.value("source_only", false)) {
            throw extraction_error(name, "source_only is not supported");
        }
        if (spec.contains("null_threshold")) {
            const json & threshold = spec.at("null_threshold");
            if (!threshold.is_number() || !(threshold.get<double>() > 0.0) || threshold.get<double>() > 1.0) {
                throw extraction_error(name, "null_threshold must be in (0, 1]");
            }
        }

        server_extraction_field field;
        field.name = name;
        field.spec = spec;

        if (type == "date" || type == "time" || type == "datetime") {
            extraction_check_keys(name, spec, { "null_threshold", "source_only" });
            json query = spec;
            if (type == "date" && date_role_guidance) {
                const std::string instructions = spec.value("instructions", "");
                query["instructions"] = (instructions.empty() ? "" : instructions + "\n") + EXTRACT_DATE_ROLE;
            }
            add_query(field, name, query);
        } else if (type == "compute" || type == "duration") {
            extraction_check_keys(name, spec, { "integer", "decimals", "unit", "null_threshold" });
            extraction_check_numeric(name, spec);
            json query = spec;
            if (type == "compute") {
                if (!spec.value("nullable", true)) {
                    throw extraction_error(name, "a compute field is nullable");
                }
                query["type"] = "number";
            } else {
                const std::string unit = spec.value("unit", "seconds");
                if (std::find(EXTRACT_DURATION_UNITS.begin(), EXTRACT_DURATION_UNITS.end(), unit) == EXTRACT_DURATION_UNITS.end()) {
                    throw extraction_error(name, "unknown unit of a duration");
                }
            }
            add_query(field, name, query);
        } else if (type == "estimate") {
            extraction_check_keys(name, spec, { "min", "max", "scale", "step", "unit" });
            extraction_check_estimate(name, spec);
            add_query(field, name, spec);
        } else if (type == "forecast") {
            extraction_check_keys(name, spec, { "min", "max", "scale", "step", "unit", "horizon", "interval" });
            if (!spec.contains("horizon") || !extraction_is_int(spec.at("horizon"), 1, EXTRACT_MAX_HORIZON)) {
                throw extraction_error(name, string_format("the horizon must be an integer from 1 to %d", EXTRACT_MAX_HORIZON));
            }
            const std::string interval = spec.value("interval", "step");
            if (std::find(EXTRACT_INTERVALS.begin(), EXTRACT_INTERVALS.end(), interval) == EXTRACT_INTERVALS.end()) {
                throw extraction_error(name, "unknown interval");
            }

            // one estimate per step
            json base = json::object();
            base["type"] = "estimate";
            for (const auto & [key, value] : spec.items()) {
                if (key != "type" && key != "horizon" && key != "interval" && key != "instructions") {
                    base[key] = value;
                }
            }
            extraction_check_estimate(name, base);

            // the instructions on one line, without the final period
            std::string what;
            bool is_space = true;
            for (const char c : spec.value("instructions", "")) {
                if (std::isspace((unsigned char) c)) {
                    is_space = true;
                    continue;
                }
                if (is_space && !what.empty()) {
                    what += ' ';
                }
                what += c;
                is_space = false;
            }
            while (!what.empty() && what.back() == '.') {
                what.pop_back();
            }
            if (what.empty()) {
                what = "the series";
            }

            for (int step = 1; step <= spec.at("horizon").get<int>(); step++) {
                json query = base;
                query["instructions"] = string_format("Forecast %s %d %s%s after the last observation.", what.c_str(), step, interval.c_str(), step > 1 ? "s" : "");
                add_query(field, name + "." + std::to_string(step), query);
            }
        } else if (type == "list") {
            extraction_check_keys(name, spec, { "items", "max_items", "unit" });
            if (!spec.contains("items") || !spec.at("items").is_string() || spec.at("items").get<std::string>() != "date") {
                throw extraction_error(name, "only lists of dates are supported, the other lists are answered by generation");
            }
            if (spec.contains("max_items") && !extraction_is_int(spec.at("max_items"), 0, EXTRACT_N_LIST_ITEM)) {
                throw extraction_error(name, string_format("max_items must be an integer from 0 to %d", EXTRACT_N_LIST_ITEM));
            }
            // the list is in the prompt, its value is read from one query per item, they are added after all the fields
        } else {
            throw extraction_error(name, "unknown field type");
        }

        res.fields.push_back(field);
    }

    // the prompt has the fields of the request in order, the steps of a forecast in its place, then the items of the lists
    std::vector<server_extraction_query> queries;
    {
        size_t i_query = 0;
        for (auto & field : res.fields) {
            if (field.spec.at("type") == "list") {
                if (!names.insert(field.name).second) {
                    throw extraction_error(field.name, "the name is used twice");
                }
                queries.push_back({ field.name, field.spec, -1 });
                continue;
            }
            for (size_t & index : field.queries) {
                queries.push_back(res.queries[i_query++]);
                index = queries.size() - 1;
            }
        }
    }
    for (auto & field : res.fields) {
        if (field.spec.at("type") != "list") {
            continue;
        }
        const std::string instructions = field.spec.value("instructions", "");
        // one more query than items, the list ends at the first item without a value
        const int n_items = field.spec.value("max_items", EXTRACT_N_LIST_ITEM);
        for (int index = 1; index <= n_items + 1; index++) {
            const std::string name = field.name + ".item" + std::to_string(index);
            if (name.size() > 64) {
                throw extraction_error(field.name, "the name of a list is too long");
            }
            if (!names.insert(name).second) {
                throw extraction_error(name, "the name is used twice");
            }
            json query = json::object();
            query["type"] = "date";
            if (field.spec.contains("unit")) {
                query["unit"] = field.spec.at("unit");
            }
            query["instructions"] = string_strip(string_format("Item %d of %s, following requested order and duplicate policy. ", index, field.name.c_str())
                    + instructions + " Return null if this item does not exist.");
            field.queries.push_back(queries.size());
            queries.push_back({ name, query, -1 });
        }
    }
    res.queries = queries;

    // the rows of the result are the queries with a value, in order
    int32_t n_rows = 0;
    size_t n_spans = 1; // the input
    for (auto & query : res.queries) {
        if (query.spec.at("type") != "list") {
            query.row = n_rows++;
            n_spans += 1;
        } else {
            n_spans += 1 + EXTRACT_N_LIST_ITEM;
        }
    }

    if (n_spans_max > 0 && n_spans > n_spans_max) {
        throw std::invalid_argument(string_format("too many fields and list items (%zu), the maximum is %u", n_spans - 1, n_spans_max - 1));
    }

    return res;
}

size_t server_extraction_context::n_state_tokens(const server_extraction_request & request) const {
    return common_tokenize(vocab, request.state, false, false).size();
}

void server_extraction_context::fill_task(const server_extraction_request & request, server_task & task) const {
    task.tokens = server_tokens(llama_tokens(), false);
    task.decision.extract = true;

    // the model was trained with the pieces tokenized one by one
    // the text of the request is not parsed for special tokens
    auto add = [&](const std::string & text, bool parse_special) {
        for (const llama_token token : common_tokenize(vocab, text, false, parse_special)) {
            task.tokens.push_back(token);
        }
        task.decision.span.resize(task.tokens.size(), 0);
    };
    auto add_span = [&](llama_pool_span_type type) {
        task.decision.span_types.push_back(type);
        return (int32_t) task.decision.span_types.size();
    };

    add(EXTRACT_SYSTEM_PREFIX, true);
    for (const auto & query : request.queries) {
        add("- " + extraction_field_line(query.name, query.spec) + "\n", false);
    }
    if (!request.reference_date.empty()) {
        add("Reference date: " + request.reference_date + "\n", false);
    }
    add(EXTRACT_USER_PREFIX, true);
    add(request.state, false);

    // the head reads the prompt up to the end of the state
    {
        const int32_t span = add_span(LLAMA_POOL_SPAN_TYPE_EXTRACT_INPUT);
        std::fill(task.decision.span.begin(), task.decision.span.end(), span);
    }

    add(EXTRACT_ASSISTANT_SUFFIX, true);

    for (const auto & query : request.queries) {
        const std::string type = query.spec.at("type");

        llama_pool_span_type span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_NUMBER;
        if (type == "date") {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE;
        } else if (type == "time" || type == "datetime") {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_TIME;
        } else if (type == "estimate") {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_ESTIMATE;
        } else if (type == "list") {
            span_type = LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_LIST;
        }

        // the field is read at the last token of its query
        add("\n" + extraction_field_line(query.name, query.spec), false);
        add(EXTRACT_ANSWER_CUE, false);
        task.decision.span.back() = add_span(span_type);

        if (type == "list") {
            for (int i = 1; i <= EXTRACT_N_LIST_ITEM; i++) {
                add(string_format("\n%d.", i), false);
                task.decision.span.back() = add_span(LLAMA_POOL_SPAN_TYPE_EXTRACT_DATE_ITEM);
            }
        }
    }
}

//
// answers
//

static std::vector<double> extraction_log_softmax(std::vector<double> logits) {
    const double max = *std::max_element(logits.begin(), logits.end());
    double sum = 0.0;
    for (const double logit : logits) {
        sum += std::exp(logit - max);
    }
    const double log_sum = max + std::log(sum);
    for (double & logit : logits) {
        logit -= log_sum;
    }
    return logits;
}

static std::vector<double> extraction_log_softmax(const float * logits, size_t n) {
    return extraction_log_softmax(std::vector<double>(logits, logits + n));
}

static double extraction_logsumexp(const std::vector<double> & values) {
    const double max = *std::max_element(values.begin(), values.end());
    double sum = 0.0;
    for (const double value : values) {
        sum += std::exp(value - max);
    }
    return max + std::log(sum);
}

static int extraction_argmax(const std::vector<double> & values) {
    return std::max_element(values.begin(), values.end()) - values.begin();
}

static double extraction_sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-x));
}

static double extraction_log_sigmoid(double x) {
    return x >= 0.0 ? -std::log1p(std::exp(-x)) : x - std::log1p(std::exp(x));
}

// logits of the values first..first + n - 1, written with the 2 digit slots that start at slot
static std::vector<double> extraction_two_digits(const float * row, int slot, int first, int n) {
    const float * tens = row + LLAMA_EXTRACT_ROW_DIGITS + 10 * slot;
    const float * ones = tens + 10;
    std::vector<double> res(n);
    for (int i = 0; i < n; i++) {
        res[i] = double(tens[(first + i) / 10]) + double(ones[(first + i) % 10]);
    }
    return res;
}

// -1 if the number has no fixed number of decimals
static int extraction_decimals(const json & spec) {
    if (spec.value("integer", false)) {
        return 0;
    }
    return spec.contains("decimals") ? spec.at("decimals").get<int>() : -1;
}

static json extraction_decode_number(const float * row, const json & spec, double & confidence) {
    const int decimals = extraction_decimals(spec);

    const auto exponent_log   = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_EXPONENT, EXTRACT_N_EXPONENT);
    const int  exponent_class = extraction_argmax(exponent_log);
    double log_p = exponent_log[exponent_class];

    confidence = std::exp(log_p);
    if (exponent_class == 0) {
        return 0;
    }
    const int power = exponent_class - 1 + EXTRACT_MIN_EXPONENT;
    int kept = decimals < 0 ? EXTRACT_N_DIGIT : power + decimals + 1;
    if (kept < 0) {
        return 0;
    }
    kept = std::min(kept, EXTRACT_N_DIGIT);

    // the first digit is not 0
    std::vector<std::vector<double>> digit_log(EXTRACT_N_DIGIT);
    std::vector<int> digits(EXTRACT_N_DIGIT);
    for (int slot = 0; slot < EXTRACT_N_DIGIT; slot++) {
        digit_log[slot] = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_DIGITS + 10 * slot, 10);
        if (slot == 0) {
            digit_log[slot][0] = EXTRACT_MASKED;
        }
        digits[slot] = extraction_argmax(digit_log[slot]);
    }

    const auto sign_log = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_SIGNS, 2);
    const int  sign     = extraction_argmax(sign_log);
    log_p += sign_log[sign];

    // the digits are read in groups of 3, aligned on the powers of 1000
    // a place outside of the 12 digits is a 0
    int  slots[EXTRACT_N_GROUP][3];
    bool present[EXTRACT_N_GROUP];
    bool counted[EXTRACT_N_GROUP];
    std::vector<std::vector<double>> group_log(EXTRACT_N_GROUP);
    static const int place_div[3] = { 100, 10, 1 };
    for (int group = 0; group < EXTRACT_N_GROUP; group++) {
        present[group] = false;
        counted[group] = false;
        for (int place = 0; place < 3; place++) {
            const int  slot   = power - ((EXTRACT_GROUP_LOW + group) * 3 + 2 - place);
            const bool inside = slot >= 0 && slot < EXTRACT_N_DIGIT;
            slots[group][place] = inside ? slot : EXTRACT_N_DIGIT;
            present[group] |= inside;
        }
        if (!present[group]) {
            continue;
        }

        std::vector<double> scores(EXTRACT_N_GROUP_CLASS);
        const float * learned = row + LLAMA_EXTRACT_ROW_GROUPS + group * EXTRACT_N_GROUP_CLASS;
        for (int cls = 0; cls < EXTRACT_N_GROUP_CLASS; cls++) {
            double score = learned[cls];
            for (int place = 0; place < 3; place++) {
                const int digit = cls / place_div[place] % 10;
                const int slot  = slots[group][place];
                score += slot < EXTRACT_N_DIGIT ? digit_log[slot][digit] : (digit == 0 ? 0.0 : EXTRACT_MASKED);
            }
            scores[cls] = score;
        }
        group_log[group] = extraction_log_softmax(scores);

        const int best = extraction_argmax(group_log[group]);
        for (int place = 0; place < 3; place++) {
            if (slots[group][place] < EXTRACT_N_DIGIT) {
                digits[slots[group][place]] = best / place_div[place] % 10;
            }
            counted[group] |= slots[group][place] < kept;
        }
        if (counted[group]) {
            log_p += group_log[group][best];
        }
    }

    // probability of the direction of the rounding
    if (kept < EXTRACT_N_DIGIT) {
        const bool up = digits[kept] >= 5;
        bool found = false;
        for (int group = 0; group < EXTRACT_N_GROUP && !found; group++) {
            for (int place = 0; place < 3 && !found; place++) {
                if (slots[group][place] != kept) {
                    continue;
                }
                found = true;
                if (!counted[group]) {
                    std::vector<double> same;
                    for (int cls = 0; cls < EXTRACT_N_GROUP_CLASS; cls++) {
                        if ((cls / place_div[place] % 10 >= 5) == up) {
                            same.push_back(group_log[group][cls]);
                        }
                    }
                    log_p += extraction_logsumexp(same);
                }
            }
        }
        if (!found) {
            log_p += extraction_logsumexp(std::vector<double>(digit_log[kept].begin() + (up ? 5 : 0), digit_log[kept].begin() + (up ? 10 : 5)));
        }
    }
    confidence = std::exp(log_p);

    // the value is mantissa * 10^exponent
    uint64_t mantissa = 0;
    for (const int digit : digits) {
        mantissa = mantissa * 10 + digit;
    }
    int exponent = power - EXTRACT_N_DIGIT + 1;

    // round half up to the decimals of the field
    if (decimals >= 0 && exponent + decimals < 0) {
        const int n_drop = -(exponent + decimals);
        if (n_drop > EXTRACT_N_DIGIT) {
            mantissa = 0;
        } else {
            uint64_t div = 1;
            for (int i = 0; i < n_drop; i++) {
                div *= 10;
            }
            mantissa = (mantissa + div / 2) / div;
        }
        exponent = -decimals;
    }
    if (mantissa == 0) {
        return 0;
    }

    // an integer if the value has no fraction
    while (exponent < 0 && mantissa % 10 == 0) {
        mantissa /= 10;
        exponent++;
    }
    if (exponent >= 0) {
        for (int i = 0; i < exponent; i++) {
            mantissa *= 10;
        }
        const int64_t value = sign ? -(int64_t) mantissa : (int64_t) mantissa;
        if (decimals == 0 || mantissa < (uint64_t(1) << 53)) {
            return value;
        }
        return double(value);
    }
    const double value = std::strtod(string_format("%llue%d", (unsigned long long) mantissa, exponent).c_str(), nullptr);
    return sign ? -value : value;
}

static std::string extraction_decode_date(const float * row, double & confidence) {
    const float * year_slots = row + LLAMA_EXTRACT_ROW_DIGITS + 10 * EXTRACT_SLOT_YEAR;

    // the years from 1800 to 2199, then all the other years
    std::vector<double> year_logits(EXTRACT_N_YEAR + 1);
    for (int i = 0; i < EXTRACT_N_YEAR; i++) {
        const int year = EXTRACT_YEAR_LOW + i;
        static const int div[4] = { 1000, 100, 10, 1 };
        double logit = 0.0;
        for (int pos = 0; pos < 4; pos++) {
            logit += year_slots[10 * pos + year / div[pos] % 10];
        }
        year_logits[i] = logit;
    }
    {
        double total = 0.0;
        for (int pos = 0; pos < 4; pos++) {
            total += extraction_logsumexp(std::vector<double>(year_slots + 10 * pos, year_slots + 10 * pos + 10));
        }
        const std::vector<double> inside(year_logits.begin(), year_logits.begin() + EXTRACT_N_YEAR);
        const double gap = std::min(extraction_logsumexp(inside) - total, -1e-6);
        year_logits[EXTRACT_N_YEAR] = total + std::log(-std::expm1(gap));
    }

    const auto class_log  = extraction_log_softmax(year_logits);
    const int  year_class = extraction_argmax(class_log);
    double log_p = class_log[year_class];

    int year = EXTRACT_YEAR_LOW + year_class;
    if (year_class == EXTRACT_N_YEAR) {
        year = 0;
        int digits[4];
        std::vector<double> digit_log[4];
        for (int pos = 0; pos < 4; pos++) {
            digit_log[pos] = extraction_log_softmax(year_slots + 10 * pos, 10);
            digits[pos]    = extraction_argmax(digit_log[pos]);
        }
        // there is no year 0
        if (digits[0] == 0 && digits[1] == 0 && digits[2] == 0 && digits[3] == 0) {
            std::vector<double> masked = digit_log[3];
            masked[0] = EXTRACT_MASKED;
            digits[3] = extraction_argmax(masked);
        }
        for (int pos = 0; pos < 4; pos++) {
            year = year * 10 + digits[pos];
            log_p += digit_log[pos][digits[pos]];
        }
    }

    // the best day that exists
    const auto month_log = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_MONTHS, 12);
    const auto day_log   = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_DAY, 1, 31));
    int    best_month = 0;
    int    best_day   = 0;
    double best       = -INFINITY;
    for (int month = 0; month < 12; month++) {
        for (int day = 0; day < extraction_days_in_month(year, month + 1); day++) {
            if (month_log[month] + day_log[day] > best) {
                best       = month_log[month] + day_log[day];
                best_month = month;
                best_day   = day;
            }
        }
    }
    confidence = std::exp(log_p + best);
    return extraction_format_date(year, best_month + 1, best_day + 1);
}

static std::string extraction_decode_time(const float * row, double & confidence) {
    const auto hour_log   = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_HOUR,   0, 24));
    const auto minute_log = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_MINUTE, 0, 60));
    const auto second_log = extraction_log_softmax(extraction_two_digits(row, EXTRACT_SLOT_SECOND, 0, 60));
    const int hour   = extraction_argmax(hour_log);
    const int minute = extraction_argmax(minute_log);
    const int second = extraction_argmax(second_log);
    confidence = std::exp(hour_log[hour] + minute_log[minute] + second_log[second]);
    return string_format("%02d:%02d:%02d", hour, minute, second);
}

// log probability of each bin of the range, from the digits of the number
static std::vector<double> extraction_lexical_bins(const float * row, const extraction_range & range) {
    // log temperature of the exponent and of each digit
    const float * spread = row + LLAMA_EXTRACT_ROW_ESTIMATE_SPREAD;
    auto temperature = [&](int i) {
        return std::exp(2.0 * std::tanh(double(spread[i]) / 2.0));
    };

    std::vector<double> sign_probs = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_SIGNS, 2);
    for (double & p : sign_probs) {
        p = std::exp(p);
    }

    std::vector<double> exponent(EXTRACT_N_EXPONENT);
    for (int i = 0; i < EXTRACT_N_EXPONENT; i++) {
        exponent[i] = double(row[LLAMA_EXTRACT_ROW_EXPONENT + i]) / temperature(0);
    }
    exponent = extraction_log_softmax(exponent);
    const double zero = std::exp(exponent[0]);

    // probability of each power of ten, and of the powers below it
    const int n_class = EXTRACT_N_EXPONENT - 1;
    std::vector<double> nonzero(n_class);
    std::vector<double> below_class(n_class);
    {
        double sum = 0.0;
        for (int i = 0; i < n_class; i++) {
            nonzero[i]     = std::exp(exponent[i + 1]) / std::max(1.0 - zero, 1e-300);
            below_class[i] = sum;
            sum += nonzero[i];
        }
    }

    // probability of each digit, and of the digits below it
    double digit_probs[EXTRACT_N_EDGE_DIGIT][10];
    double below_digit[EXTRACT_N_EDGE_DIGIT][10];
    for (int slot = 0; slot < EXTRACT_N_EDGE_DIGIT; slot++) {
        std::vector<double> logits(10);
        for (int digit = 0; digit < 10; digit++) {
            logits[digit] = double(row[LLAMA_EXTRACT_ROW_DIGITS + 10 * slot + digit]) / temperature(1 + slot);
        }
        if (slot == 0) {
            logits[0] = -INFINITY;
        }
        logits = extraction_log_softmax(logits);
        double sum = 0.0;
        for (int digit = 0; digit < 10; digit++) {
            digit_probs[slot][digit] = std::exp(logits[digit]);
            below_digit[slot][digit] = sum;
            sum += digit_probs[slot][digit];
        }
    }

    const double negative = sign_probs[1] * (1.0 - zero);
    const double positive = sign_probs[0] * (1.0 - zero);

    // cumulative probability at each edge of the bins
    std::vector<double> cdf(EXTRACT_N_BIN + 1);
    for (int i = 0; i <= EXTRACT_N_BIN; i++) {
        const double value = extraction_from_unit(double(i) / EXTRACT_N_BIN, range);
        if (value == 0.0 || !std::isfinite(value)) {
            cdf[i] = negative;
            continue;
        }

        // the edge as an exponent, 4 digits and the fraction of the next digit
        const std::string text = string_format("%.12e", std::fabs(value));
        const int power = std::atoi(text.c_str() + text.find('e') + 1);
        int    edge_class = power - EXTRACT_MIN_EXPONENT + 1;
        int    edge_digits[EXTRACT_N_EDGE_DIGIT] = { 0, 0, 0, 0 };
        double within = 0.0;
        if (power < EXTRACT_MIN_EXPONENT) {
            edge_class = 1;
        } else if (power > EXTRACT_MAX_EXPONENT) {
            edge_class = EXTRACT_N_EXPONENT - 1;
            std::fill(edge_digits, edge_digits + EXTRACT_N_EDGE_DIGIT, 9);
            within = 1.0;
        } else {
            // "d.dddddddddddde+xx"
            const std::string mantissa = text.substr(0, 1) + text.substr(2, text.find('e') - 2);
            for (int slot = 0; slot < EXTRACT_N_EDGE_DIGIT; slot++) {
                edge_digits[slot] = mantissa[slot] - '0';
            }
            within = std::strtod(("0." + mantissa.substr(EXTRACT_N_EDGE_DIGIT)).c_str(), nullptr);
        }

        for (int slot = EXTRACT_N_EDGE_DIGIT - 1; slot >= 0; slot--) {
            within = below_digit[slot][edge_digits[slot]] + digit_probs[slot][edge_digits[slot]] * within;
        }
        const int    cls       = std::min(std::max(edge_class - 1, 0), n_class - 1);
        const double magnitude = below_class[cls] + nonzero[cls] * within;

        cdf[i] = value < 0.0 ? negative * (1.0 - magnitude) : negative + zero + positive * magnitude;
    }

    std::vector<double> res(EXTRACT_N_BIN);
    double sum = 0.0;
    for (int i = 0; i < EXTRACT_N_BIN; i++) {
        res[i] = std::max(cdf[i + 1] - cdf[i], 0.0) + 1e-30;
        sum += res[i];
    }
    for (double & mass : res) {
        mass = std::log(mass) - std::log(sum);
    }
    return res;
}

static json extraction_decode_estimate(const float * row, const json & spec) {
    const extraction_range range = extraction_get_range(spec);

    // the bins of the range, mixed with the digits of the number if the values are numbers or years
    std::vector<double> log_probs = extraction_log_softmax(row + LLAMA_EXTRACT_ROW_BINS, EXTRACT_N_BIN);
    if (!range.dates || range.granularity == "year") {
        const std::vector<double> lexical = extraction_lexical_bins(row, range);
        const double gate = row[LLAMA_EXTRACT_ROW_ESTIMATE_GATE];
        for (int i = 0; i < EXTRACT_N_BIN; i++) {
            const double a = extraction_log_sigmoid(gate)  + lexical[i];
            const double b = extraction_log_sigmoid(-gate) + log_probs[i];
            log_probs[i] = std::max(a, b) + std::log1p(std::exp(-std::fabs(a - b)));
        }
    }
    log_probs = extraction_log_softmax(log_probs);

    std::vector<double> probs(EXTRACT_N_BIN);
    std::vector<double> cdf(EXTRACT_N_BIN);
    double mean        = 0.0;
    double mean_center = 0.0;
    {
        double sum = 0.0;
        for (int i = 0; i < EXTRACT_N_BIN; i++) {
            probs[i] = std::exp(log_probs[i]);
            sum += probs[i];
            cdf[i] = sum;

            const double center = (i + extraction_sigmoid(row[LLAMA_EXTRACT_ROW_BIN_OFFSET + i])) / EXTRACT_N_BIN;
            mean        += probs[i] * extraction_from_unit(center, range);
            mean_center += probs[i] * center;
        }
    }

    std::vector<double> quantiles(99);
    for (int i = 0; i < 99; i++) {
        const double fraction = (i + 1) / 100.0;
        const int    index    = std::min<int>(std::lower_bound(cdf.begin(), cdf.end(), fraction) - cdf.begin(), EXTRACT_N_BIN - 1);
        const double previous = index > 0 ? cdf[index - 1] : 0.0;
        const double inside   = probs[index] > 0.0 ? (fraction - previous) / probs[index] : 0.5;
        quantiles[i] = extraction_from_unit((index + std::min(1.0, std::max(0.0, inside))) / EXTRACT_N_BIN, range);
    }

    double value = range.log ? extraction_from_unit(mean_center, range) : mean;
    if (range.step > 0.0) {
        for (double & quantile : quantiles) {
            quantile = extraction_snap(quantile, range, true);
        }
        value = extraction_snap(mean, range, false);
    }

    auto to_json = [&](double number) -> json {
        if (range.dates) {
            return extraction_index_date(std::min(std::max(number, range.low), range.high), range.granularity);
        }
        return number;
    };

    json res = json::object();
    res["value"]  = to_json(value);
    res["mean"]   = to_json(mean);
    res["median"] = to_json(quantiles[49]);
    res["p10"]    = to_json(quantiles[9]);
    res["p90"]    = to_json(quantiles[89]);
    json all = json::array();
    for (const double quantile : quantiles) {
        all.push_back(to_json(quantile));
    }
    res["quantiles"] = all;
    if (!range.dates) {
        const auto sides = extraction_log_softmax({ 0.0, row[LLAMA_EXTRACT_ROW_OVERFLOW], row[LLAMA_EXTRACT_ROW_OVERFLOW + 1] });
        res["p_below"] = std::exp(sides[1]);
        res["p_above"] = std::exp(sides[2]);
    }
    return res;
}

// the answer of one query
static json extraction_decode_query(const float * row, const json & spec) {
    const std::string type = spec.at("type");
    if (type == "estimate") {
        return extraction_decode_estimate(row, spec);
    }

    json res = json::object();
    const double p_null = extraction_sigmoid(row[LLAMA_EXTRACT_ROW_NULL]);
    res["p_null"] = p_null;

    json   value;
    double confidence = 0.0;
    if (type == "number" || type == "duration") {
        value = extraction_decode_number(row, spec, confidence);
        if (type == "duration") {
            res["unit"] = spec.value("unit", "seconds");
        }
    } else if (type == "date") {
        value = extraction_decode_date(row, confidence);
    } else if (type == "time") {
        value = extraction_decode_time(row, confidence);
    } else {
        double confidence_time = 0.0;
        const std::string day   = extraction_decode_date(row, confidence);
        const std::string clock = extraction_decode_time(row, confidence_time);
        value = day + "T" + clock;
        confidence *= confidence_time;
    }

    res["guess"]      = value;
    res["confidence"] = confidence;
    res["value"]      = p_null >= spec.value("null_threshold", EXTRACT_NULL_THRESHOLD) ? json(nullptr) : value;
    return res;
}

json server_extraction_context::format_answers(const server_extraction_request & request, const std::vector<float> & rows, bool & truncated) const {
    truncated = false;

    auto decode = [&](size_t i_query) {
        const auto & query = request.queries[i_query];
        GGML_ASSERT(query.row >= 0 && (size_t) (query.row + 1) * LLAMA_EXTRACT_ROW_SIZE <= rows.size());
        json res = extraction_decode_query(rows.data() + (size_t) query.row * LLAMA_EXTRACT_ROW_SIZE, query.spec);
        if (!request.include_quantiles && res.contains("quantiles")) {
            res.erase("quantiles");
        }
        return res;
    };

    json answers = json::object();
    for (const auto & field : request.fields) {
        const std::string type = field.spec.at("type");

        json answer = json::object();
        answer["type"] = type;

        if (type == "list") {
            // the list ends at the first item without a value
            json   values      = json::array();
            json   confidences = json::array();
            json   p_nulls     = json::array();
            double confidence  = 1.0;
            double p_null      = 0.0;
            bool   complete    = false;
            for (size_t i = 0; i < field.queries.size() && !complete; i++) {
                const json item = decode(field.queries[i]);
                const double item_p_null = item.at("p_null").get<double>();
                if (i == 0) {
                    p_null = item_p_null;
                }
                if (item.at("value").is_null()) {
                    confidence *= item_p_null;
                    complete = true;
                } else {
                    values.push_back(item.at("value"));
                    confidences.push_back(item.at("confidence"));
                    p_nulls.push_back(item.at("p_null"));
                    confidence *= (1.0 - item_p_null) * item.at("confidence").get<double>();
                }
            }
            answer["value"]         = values;
            answer["confidences"]   = confidences;
            answer["confidence"]    = confidence;
            answer["valid"]         = true;
            answer["complete"]      = complete;
            answer["p_null"]        = p_null;
            answer["p_null_method"] = "first_item_null_probability";
            answer["p_nulls"]       = p_nulls;
            truncated |= !complete;
        } else if (type == "forecast") {
            json steps = json::array();
            for (const size_t i_query : field.queries) {
                steps.push_back(decode(i_query));
            }
            for (const char * key : { "value", "median", "p10", "p90" }) {
                json values = json::array();
                for (size_t i = 0; i < steps.size(); i++) {
                    values.push_back(steps.at(i).at(key));
                }
                answer[key] = values;
            }
            answer["steps"] = steps;
        } else {
            const json decoded = decode(field.queries.at(0));
            for (const auto & [key, value] : decoded.items()) {
                answer[key] = value;
            }
        }

        answers[field.name] = answer;
    }
    return answers;
}
