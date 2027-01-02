#include "runtime.h"
#include "unicode.h"
#include "value.h"

// for converting from JSON to jinja values
#include "json.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <locale>
#include <vector>
#include <optional>
#include <algorithm>
#include <cstdint>
#include <limits>

#define FILENAME "jinja-value"

namespace jinja {

// func_args method implementations

value func_args::get_kwarg(const std::string & key, value default_val) const {
    for (const auto & arg : args) {
        if (is_val<value_kwarg>(arg)) {
            auto * kwarg = cast_val<value_kwarg>(arg);
            if (kwarg->key == key) {
                return kwarg->val;
            }
        }
    }
    return default_val;
}

value func_args::get_kwarg_or_pos(const std::string & key, size_t pos) const {
    value val = get_kwarg(key, mk_val<value_undefined>());

    if (val->is_undefined() && pos < count() && !is_val<value_kwarg>(args[pos])) {
        return args[pos];
    }

    return val;
}

value func_args::get_kwarg_or_pos(const std::string & key, size_t pos, value default_val) const {
    for (const auto & arg : args) {
        if (is_val<value_kwarg>(arg)) {
            auto * kwarg = cast_val<value_kwarg>(arg);
            if (kwarg->key == key) {
                return kwarg->val;
            }
        }
    }
    if (pos < count() && !is_val<value_kwarg>(args[pos])) {
        return args[pos];
    }
    return default_val;
}

value func_args::get_pos(size_t pos) const {
    if (count() > pos) {
        return args[pos];
    }
    throw raised_exception("Function '" + func_name + "' expected at least " + std::to_string(pos + 1) + " arguments, got " + std::to_string(count()));
}

value func_args::get_pos(size_t pos, value default_val) const {
    if (count() > pos) {
        return args[pos];
    }
    return default_val;
}

void func_args::push_back(const value & val) {
    args.push_back(val);
}

void func_args::push_front(const value & val) {
    args.insert(args.begin(), val);
}

const std::vector<value> & func_args::get_args() const {
    return args;
}

void func_args::ensure_kwargs(std::initializer_list<const char *> names) const {
    for (const auto & arg : args) {
        if (is_val<value_kwarg>(arg)) {
            auto * kwarg = cast_val<value_kwarg>(arg);
            if (std::find(names.begin(), names.end(), kwarg->key) == names.end()) {
                throw raised_exception("Function '" + func_name + "' got an unexpected keyword argument '" + kwarg->key + "'");
            }
        }
    }
}

static int64_t adjust_slice_bound(
        std::optional<int64_t> bound,
        int64_t default_val,
        int64_t len,
        int64_t min_val,
        int64_t max_val) {
    if (!bound.has_value()) {
        return default_val;
    }
    int64_t val = *bound;
    if (val < 0) {
        val += len;
    }
    return std::clamp(val, min_val, max_val);
}

static std::optional<int64_t> slice_arg_to_int(const value & val) {
    if (val->is_none()) {
        return std::nullopt;
    }
    if (!is_val<value_int>(val) && !is_val<value_bool>(val)) {
        throw raised_exception("slice indices must be integers or None, got " + val->type());
    }
    return val->as_int();
}

/**
 * Function that mimics Python's array slicing.
 */
template<typename T>
static T slice(
        const T & array,
        std::optional<int64_t> start,
        std::optional<int64_t> stop,
        std::optional<int64_t> step = std::nullopt) {
    const int64_t step_val = step.value_or(1);
    if (step_val == 0) {
        throw raised_exception("slice step cannot be zero");
    }
    const int64_t len = static_cast<int64_t>(array.size());
    int64_t start_val = 0;
    int64_t stop_val  = 0;
    if (step_val > 0) {
        start_val = adjust_slice_bound(start, 0, len, 0, len);
        stop_val  = adjust_slice_bound(stop, len, len, 0, len);
    } else {
        start_val = adjust_slice_bound(start, len - 1, len, -1, len - 1);
        stop_val  = adjust_slice_bound(stop, -1, len, -1, len - 1);
    }

    T result;
    // Compute step magnitude and element count in uint64_t so negative steps down to INT64_MIN cannot overflow
    if (step_val > 0 && start_val < stop_val) {
        const uint64_t ustep = static_cast<uint64_t>(step_val);
        const uint64_t count = static_cast<uint64_t>(stop_val - start_val - 1) / ustep + 1;
        result.reserve(static_cast<size_t>(count));
        for (uint64_t k = 0; k < count; k++) {
            result.push_back(array[static_cast<size_t>(static_cast<uint64_t>(start_val) + k * ustep)]);
        }
    } else if (step_val < 0 && start_val > stop_val) {
        const uint64_t ustep = step_val == std::numeric_limits<int64_t>::min()
            ? static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) + 1
            : static_cast<uint64_t>(-step_val);
        const uint64_t count = static_cast<uint64_t>(start_val - stop_val - 1) / ustep + 1;
        result.reserve(static_cast<size_t>(count));
        for (uint64_t k = 0; k < count; k++) {
            result.push_back(array[static_cast<size_t>(static_cast<uint64_t>(start_val) - k * ustep)]);
        }
    }
    return result;
}

template<typename T>
static T slice(const T & array, const func_args & args) {
    args.ensure_kwargs();
    args.ensure_count(2, 4);

    std::optional<int64_t> start;
    std::optional<int64_t> stop;
    std::optional<int64_t> step;

    if (args.count() == 2) {
        stop = slice_arg_to_int(args.get_pos(1));
    } else {
        start = slice_arg_to_int(args.get_pos(1));
        stop  = slice_arg_to_int(args.get_pos(2));
        if (args.count() == 4) {
            step = slice_arg_to_int(args.get_pos(3));
        }
    }
    return slice(array, start, stop, step);
}

template<typename T>
static value empty_value_fn(const func_args &) {
    if constexpr (std::is_same_v<T, value_int>) {
        return mk_val<T>(0);
    } else if constexpr (std::is_same_v<T, value_float>) {
        return mk_val<T>(0.0);
    } else if constexpr (std::is_same_v<T, value_bool>) {
        return mk_val<T>(false);
    } else {
        return mk_val<T>();
    }
}

template<typename T>
static value empty_value_no_args_fn(const func_args & args) {
    args.ensure_kwargs();
    args.ensure_count(1, 1);
    return empty_value_fn<T>(args);
}

template<typename T>
static value test_type_fn(const func_args & args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0));
    JJ_DEBUG("test_type_fn: type=%s result=%d", typeid(T).name(), is_type ? 1 : 0);
    return mk_val<value_bool>(is_type);
}
template<typename T, typename U>
static value test_type_fn(const func_args & args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0)) || is_val<U>(args.get_pos(0));
    JJ_DEBUG("test_type_fn: type=%s or %s result=%d", typeid(T).name(), typeid(U).name(), is_type ? 1 : 0);
    return mk_val<value_bool>(is_type);
}
template<typename T, typename U, typename V>
static value test_type_fn(const func_args & args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0)) || is_val<U>(args.get_pos(0)) || is_val<V>(args.get_pos(0));
    JJ_DEBUG("test_type_fn: type=%s, %s or %s result=%d", typeid(T).name(), typeid(U).name(), typeid(V).name(), is_type ? 1 : 0);
    return mk_val<value_bool>(is_type);
}
template<typename T, typename U, typename V, typename W>
static value test_type_fn(const func_args & args) {
    args.ensure_count(1);
    bool is_type = is_val<T>(args.get_pos(0)) || is_val<U>(args.get_pos(0)) || is_val<V>(args.get_pos(0)) || is_val<W>(args.get_pos(0));
    JJ_DEBUG("test_type_fn: type=%s, %s, %s or %s result=%d", typeid(T).name(), typeid(U).name(), typeid(V).name(), typeid(W).name(), is_type ? 1 : 0);
    return mk_val<value_bool>(is_type);
}
template<value_compare_op op>
static value test_compare_fn(const func_args & args) {
    args.ensure_count(2, 2);
    return mk_val<value_bool>(value_compare(args.get_pos(0), args.get_pos(1), op));
}

static void append_codepoint_as_ascii_json_escape(std::string & out, uint32_t codepoint) {
    auto append_u16 = [&out](uint32_t value) {
        char buf[8];
        snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(value));
        out += buf;
    };

    if (codepoint <= 0xFFFF) {
        append_u16(codepoint);
        return;
    }

    codepoint -= 0x10000;
    append_u16(0xD800 + ((codepoint >> 10) & 0x3FF));
    append_u16(0xDC00 + (codepoint & 0x3FF));
}

static std::string json_ensure_ascii_preserving_format(const std::string & json_str) {
    std::string output;
    output.reserve(json_str.size());

    bool in_string = false;
    bool escaped = false;

    for (size_t pos = 0; pos < json_str.size();) {
        const char ch = json_str[pos];
        if (!in_string) {
            output.push_back(ch);
            if (ch == '"') {
                in_string = true;
            }
            ++pos;
            continue;
        }

        if (escaped) {
            output.push_back(ch);
            escaped = false;
            ++pos;
            continue;
        }

        if (ch == '\\') {
            output.push_back(ch);
            escaped = true;
            ++pos;
            continue;
        }

        if (ch == '"') {
            output.push_back(ch);
            in_string = false;
            ++pos;
            continue;
        }

        const unsigned char uch = static_cast<unsigned char>(ch);
        if (uch < 0x80) {
            output.push_back(ch);
            ++pos;
            continue;
        }

        auto parsed = common_parse_utf8_codepoint(json_str, pos);
        if (parsed.status != utf8_parse_result::SUCCESS) {
            output += "\\ufffd";
            ++pos;
            continue;
        }

        append_codepoint_as_ascii_json_escape(output, parsed.codepoint);
        pos += parsed.bytes_consumed;
    }

    return output;
}

static std::string float_repr(double val);

// unmarked text is structure and is skipped; text with any input part counts like any other string
static void add_input_text_mark(const string & text, uint32_t & mark, bool & has_string) {
    if (std::any_of(text.parts.begin(), text.parts.end(), [](const string_part & p) { return p.is_input(); })) {
        has_string = true;
        mark &= text.common_mark();
    }
}

// many-to-one: keep in mark only the bits common to every string inside val; numbers and other scalars carry no text
// with input_only, unmarked strings are structure and are skipped, as for object keys
static void common_string_mark(const value & val, uint32_t & mark, bool & has_string, bool input_only = false, int depth = 0) {
    if (is_val<value_string>(val)) {
        if (input_only) {
            add_input_text_mark(val->as_string(), mark, has_string);
        } else {
            has_string = true;
            mark &= val->as_string().common_mark();
        }
        return;
    }
    if ((is_val<value_array>(val) || is_val<value_object>(val)) && depth >= JINJA_RECURSIVE_LIMIT) {
        throw std::runtime_error("value is nested more than " + std::to_string(JINJA_RECURSIVE_LIMIT) + " levels deep");
    }
    if (is_val<value_array>(val)) {
        for (const auto & item : val->as_array()) {
            common_string_mark(item, mark, has_string, input_only, depth + 1);
        }
    } else if (is_val<value_object>(val)) {
        for (const auto & pair : val->as_ordered_object()) {
            if (is_val<value_string>(pair.first)) {
                add_input_text_mark(pair.first->as_string(), mark, has_string);
            }
            common_string_mark(pair.second, mark, has_string, input_only, depth + 1);
        }
    }
}

static value tojson(const func_args & args) {
    args.ensure_count(1, 5);
    value val_ascii      = args.get_kwarg_or_pos("ensure_ascii", 1);
    value val_indent     = args.get_kwarg_or_pos("indent",       2);
    value val_separators = args.get_kwarg_or_pos("separators",   3);
    value val_sort       = args.get_kwarg_or_pos("sort_keys",    4);
    int indent = -1;
    if (args.ctx.is_get_stats) {
        // mark as used (recursively) for stats
        auto val_input = args.get_pos(0);
        value_t::stats_t::mark_used(val_input, true);
    }
    if (is_val<value_int>(val_indent)) {
        indent = static_cast<int>(val_indent->as_int());
    }
    const bool sort_keys = val_sort->as_bool(); // undefined == false
    const bool ensure_ascii = val_ascii->as_bool(); // undefined == false
    auto separators = (is_val<value_array>(val_separators) ? val_separators : mk_val<value_array>())->as_array();
    std::string item_sep = separators.size() > 0 ? separators[0]->as_string().str() : (indent < 0 ? ", " : ",");
    std::string key_sep = separators.size() > 1 ? separators[1]->as_string().str() : ": ";
    std::string json_str = value_to_json(args.get_pos(0), indent, item_sep, key_sep, sort_keys);
    if (ensure_ascii) {
        json_str = json_ensure_ascii_preserving_format(json_str);
    }
    auto res = mk_val<value_string>(json_str);
    uint32_t mark = ~0u;
    bool has_string = false;
    common_string_mark(args.get_pos(0), mark, has_string);
    // a separator of any type is written into the result, so input text nested in it counts too
    for (size_t i = 0; i < separators.size() && i < 2; ++i) {
        common_string_mark(separators[i], mark, has_string, /* input_only */ true);
    }
    if (has_string && mark != 0) {
        res->mark_input(mark);
    }
    return res;
}

static value & get_attribute_part(const value & val, const value & attr, value & default_val) {
    if (!attr->is_undefined()) {
        if (is_val<value_array>(val)) {
            value idx = attr;

            if (is_val<value_string>(attr)) {
                const std::string s = attr->as_string().str();
                if (!s.empty() && std::all_of(s.begin(), s.end(), [](unsigned char c) { return std::isdigit(c); })) {
                    try {
                        idx = mk_val<value_int>(std::stoll(s));
                    } catch (...) {
                        idx = mk_val<value_undefined>();
                    }
                }
            }

            return val->at(idx, default_val);
        } else if (is_val<value_object>(val)) {
            return val->at(attr, default_val);
        }
    }
    return default_val;
}

// like in jinja2, a string attribute can be a dotted path
// example: tools | map(attribute="function.name")
static value get_attribute(value val, const value & attr, value & default_val) {
    if (!is_val<value_string>(attr)) {
        return get_attribute_part(val, attr, default_val);
    }
    const std::string path = attr->as_string().str();
    size_t start = 0;
    size_t end;
    do {
        end = path.find('.', start);
        val = get_attribute_part(val, mk_val<value_string>(path.substr(start, end - start)), default_val);
        start = end + 1;
    } while (end != std::string::npos);
    return val;
}

// like in jinja2, a string attribute can be a comma-separated list
// example: items | sort(attribute="age,name")
static std::vector<value> split_attributes(const value & attr) {
    if (!is_val<value_string>(attr)) {
        return { attr };
    }
    std::vector<value> result;
    const std::string list = attr->as_string().str();
    size_t start = 0;
    size_t end;
    do {
        end = list.find(',', start);
        result.push_back(mk_val<value_string>(list.substr(start, end - start)));
        start = end + 1;
    } while (end != std::string::npos);
    return result;
}

template<bool is_reject, bool lookup_attr>
static value select_or_reject(const func_args & args) {
    // example: array | select("odd") -> test_is_odd(item)
    // example: array | selectattr("status", "equalto", "active") -> test_is_equalto(item.status, "active")
    constexpr size_t test_pos = lookup_attr ? 2 : 1;
    args.ensure_count(test_pos);
    args.ensure_val<value_array>(args.get_pos(0));
    value attr;
    if constexpr (lookup_attr) {
        attr = args.get_pos(1);
        if (!is_val<value_string>(attr) && !is_val<value_int>(attr)) {
            throw raised_exception(args.func_name + ": attribute must be a string or integer");
        }
    }

    auto & builtins = global_builtins();
    auto test_it = builtins.end();
    if (args.count() > test_pos) {
        args.ensure_val<value_string>(args.get_pos(test_pos));
        std::string test_name = args.get_pos(test_pos)->as_string().str();
        test_it = builtins.find("test_is_" + test_name);
        if (test_it == builtins.end()) {
            throw raised_exception(args.func_name + ": unknown test '" + test_name + "'");
        }
    }

    auto arr = args.get_pos(0)->as_array();
    auto out = mk_val<value_array>();
    value val_default = mk_val<value_undefined>();

    for (const auto & item : arr) {
        value val = item;
        if constexpr (lookup_attr) {
            val = get_attribute(item, attr, val_default);
        }
        bool is_selected;
        if (test_it == builtins.end()) {
            is_selected = val->as_bool();
        } else {
            func_args test_args(args.ctx);
            test_args.push_back(val);
            for (size_t i = test_pos + 1; i < args.count(); i++) {
                test_args.push_back(args.get_pos(i));
            }
            is_selected = test_it->second(test_args)->as_bool();
        }
        if constexpr (is_reject) is_selected = !is_selected;
        if (is_selected) out->push_back(item);
    }
    return out;
}

static value default_value(const func_args & args) {
    args.ensure_kwargs({"default_value", "boolean"});
    args.ensure_count(1, 3);
    value val         = args.get_pos(0);
    value val_default = args.get_kwarg_or_pos("default_value", 1, mk_val<value_string>(""));
    value val_check   = args.get_kwarg_or_pos("boolean",       2);
    bool check_bool = val_check->as_bool(); // undefined == false
    bool no_value = check_bool
        ? (!val->as_bool())
        : (val->is_undefined() || val->is_none());
    return no_value ? val_default : val;
}

static value toobject(const func_args & args) {
    auto out = mk_val<value_object>();
    value iter = args.get_pos(0, mk_val<value_undefined>());
    bool iter_first = false;
    if (is_val<value_array>(iter)) {
        iter_first = true;
        for (const auto & it : iter->as_array()) {
            if (is_val<value_array>(it) && it->as_array().size() == 2) {
                auto tuple = it->as_array();
                auto key = tuple[0];
                auto val = tuple[1];
                JJ_DEBUG("namespace/dict: adding key '%s'", key->as_string().str().c_str());
                out->insert(key, val);
            } else {
                throw raised_exception("namespace/dict() iterable argument must consist of tuples, not " + it->type());
            }
        }
    } else if (is_val<value_object>(iter)) {
        iter_first = true;
        for (const auto & pair : iter->as_ordered_object()) {
            JJ_DEBUG("namespace/dict: adding key '%s'", pair.first->as_string().str().c_str());
            out->insert(pair.first, pair.second);
        }
    }
    for (const auto & arg : args.get_args()) {
        if (is_val<value_kwarg>(arg)) {
            auto kwarg = cast_val<value_kwarg>(arg);
            JJ_DEBUG("namespace/dict: adding key '%s'", kwarg->key.c_str());
            out->insert(kwarg->key, kwarg->val);
        } else if (!iter_first) {
            throw raised_exception("namespace/dict() arguments must be kwargs, dict and/or iterable of tuples, not " + arg->type());
        }
        iter_first = false;
    }
    return out;
}

const func_builtins & global_builtins() {
    static const func_builtins builtins = {
        {"raise_exception", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            std::string msg = args.get_pos(0)->as_string().str();
            throw raised_exception("Jinja Exception: " + msg);
        }},
        {"dict", toobject},
        {"namespace", [](const func_args & args) -> value {
            // unlike a dict, a namespace has no methods: ns.items is the attribute, as in jinja2
            value out = toobject(args);
            cast_val<value_object>(out)->has_builtins = false;
            return out;
        }},
        {"strftime_now", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            std::string format = args.get_pos(0)->as_string().str();
            // get current time
            // TODO: make sure this is the same behavior as Python's strftime
            char buf[100];
            if (std::strftime(buf, sizeof(buf), format.c_str(), std::localtime(&args.ctx.current_time))) {
                return mk_val<value_string>(std::string(buf));
            } else {
                throw raised_exception("strftime_now: failed to format time");
            }
        }},
        {"range", [](const func_args & args) -> value {
            args.ensure_count(1, 3);
            args.ensure_vals<value_int, value_int, value_int>(true, false, false);

            auto arg0 = args.get_pos(0);
            auto arg1 = args.get_pos(1, mk_val<value_undefined>());
            auto arg2 = args.get_pos(2, mk_val<value_undefined>());

            int64_t start, stop, step;
            if (args.count() == 1) {
                start = 0;
                stop = arg0->as_int();
                step = 1;
            } else if (args.count() == 2) {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = 1;
            } else {
                start = arg0->as_int();
                stop = arg1->as_int();
                step = arg2->as_int();
            }

            auto out = mk_val<value_array>();
            if (step == 0) {
                throw raised_exception("range() step argument must not be zero");
            }
            if (step > 0) {
                for (int64_t i = start; i < stop; i += step) {
                    out->push_back(mk_val<value_int>(i));
                }
            } else {
                for (int64_t i = start; i > stop; i += step) {
                    out->push_back(mk_val<value_int>(i));
                }
            }
            return out;
        }},
        {"tojson", tojson},

        // tests
        {"test_is_boolean", test_type_fn<value_bool>},
        {"test_is_callable", test_type_fn<value_func>},
        {"test_is_odd", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            int64_t val = args.get_pos(0)->as_int();
            return mk_val<value_bool>(val % 2 != 0);
        }},
        {"test_is_even", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            int64_t val = args.get_pos(0)->as_int();
            return mk_val<value_bool>(val % 2 == 0);
        }},
        {"test_is_false", [](const func_args & args) -> value {
            args.ensure_count(1);
            bool val = is_val<value_bool>(args.get_pos(0)) && !args.get_pos(0)->as_bool();
            return mk_val<value_bool>(val);
        }},
        {"test_is_true", [](const func_args & args) -> value {
            args.ensure_count(1);
            bool val = is_val<value_bool>(args.get_pos(0)) && args.get_pos(0)->as_bool();
            return mk_val<value_bool>(val);
        }},
        {"test_is_divisibleby", [](const func_args & args) -> value {
            args.ensure_vals<value_int, value_int>();
            const int64_t a = args.get_pos(0)->as_int();
            const int64_t b = args.get_pos(1)->as_int();
            if (b == 0) {
                throw std::runtime_error("divisibleby: division by zero");
            }
            bool res = b == -1 || a % b == 0; // avoid INT64_MIN % -1 overflow
            return mk_val<value_bool>(res);
        }},
        {"test_is_string", test_type_fn<value_string>},
        {"test_is_integer", test_type_fn<value_int>},
        {"test_is_float", test_type_fn<value_float>},
        {"test_is_number", test_type_fn<value_int, value_float, value_bool>},
        {"test_is_iterable", test_type_fn<value_object, value_array, value_string, value_undefined>},
        {"test_is_sequence", test_type_fn<value_object, value_array, value_string, value_undefined>},
        {"test_is_mapping", test_type_fn<value_object>},
        {"test_is_lower", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            return mk_val<value_bool>(cast_val<value_string>(args.get_pos(0))->val_str.is_lowercase());
        }},
        {"test_is_upper", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            return mk_val<value_bool>(cast_val<value_string>(args.get_pos(0))->val_str.is_uppercase());
        }},
        {"test_is_none", test_type_fn<value_none>},
        {"test_is_defined", [](const func_args & args) -> value {
            args.ensure_count(1);
            bool res = !args.get_pos(0)->is_undefined();
            JJ_DEBUG("test_is_defined: result=%d", res ? 1 : 0);
            return mk_val<value_bool>(res);
        }},
        {"test_is_undefined", test_type_fn<value_undefined>},
        {"test_is_eq", test_compare_fn<value_compare_op::eq>},
        {"test_is_equalto", test_compare_fn<value_compare_op::eq>},
        {"test_is_==", test_compare_fn<value_compare_op::eq>},
        {"test_is_ge", test_compare_fn<value_compare_op::ge>},
        {"test_is_>=", test_compare_fn<value_compare_op::ge>},
        {"test_is_gt", test_compare_fn<value_compare_op::gt>},
        {"test_is_greaterthan", test_compare_fn<value_compare_op::gt>},
        {"test_is_>", test_compare_fn<value_compare_op::gt>},
        {"test_is_le", test_compare_fn<value_compare_op::le>},
        {"test_is_<=", test_compare_fn<value_compare_op::le>},
        {"test_is_lt", test_compare_fn<value_compare_op::lt>},
        {"test_is_lessthan", test_compare_fn<value_compare_op::lt>},
        {"test_is_<", test_compare_fn<value_compare_op::lt>},
        {"test_is_ne", test_compare_fn<value_compare_op::ne>},
        {"test_is_!=", test_compare_fn<value_compare_op::ne>},
        {"test_is_in", [](const func_args & args) -> value {
            args.ensure_count(2);
            auto needle   = args.get_pos(0);
            auto haystack = args.get_pos(1);
            if (is_val<value_undefined>(haystack)) {
                return mk_val<value_bool>(false);
            }
            if (is_val<value_array>(haystack)) {
                for (const auto & item : haystack->as_array()) {
                    if (*needle == *item) {
                        return mk_val<value_bool>(true);
                    }
                }
                return mk_val<value_bool>(false);
            }
            if (is_val<value_string>(haystack)) {
                if (!is_val<value_string>(needle)) {
                    throw raised_exception("'in' test expects args[1] as string when args[0] is string, got args[1] as " + needle->type());
                }
                return mk_val<value_bool>(
                    haystack->as_string().str().find(needle->as_string().str()) != std::string::npos);
            }
            if (is_val<value_object>(haystack)) {
                return mk_val<value_bool>(haystack->has_key(needle));
            }
            throw raised_exception("'in' test expects iterable as first argument, got " + haystack->type());
        }},
        {"test_is_test", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            auto & builtins = global_builtins();
            std::string test_name = cast_val<value_string>(args.get_pos(0))->val_str.str();
            auto it = builtins.find("test_is_" + test_name);
            bool res = it != builtins.end();
            return mk_val<value_bool>(res);
        }},
        {"test_is_sameas", [](const func_args & args) -> value {
            // Check if an object points to the same memory address as another object
            args.ensure_count(2);
            auto a = args.get_pos(0);
            auto b = args.get_pos(1);
            bool res = false;
            if (!is_val<value_undefined>(a) && !is_val<value_undefined>(b)) {
                if (is_val<value_none>(a) && is_val<value_none>(b)) {
                    res = true;
                } else if (is_val<value_bool>(a) && is_val<value_bool>(b)) {
                    if (a->as_bool() == b->as_bool()) {
                        res = true;
                    }
                } else if (is_val<value_int>(a) && is_val<value_int>(b)) {
                    const int64_t x = a->as_int();
                    // Allow comparison within small-int cache range
                    if (x >= -5 && x <= 256 && x == b->as_int()) {
                        res = true;
                    }
                } else if (a == b) {
                    res = true;
                }
            }
            return mk_val<value_bool>(res);
        }},
        {"test_is_escaped", [](const func_args & args) -> value {
            (void)args;
            throw not_implemented_exception("escaped test not implemented");
        }},
        {"test_is_filter", [](const func_args & args) -> value {
            (void)args;
            throw not_implemented_exception("filter test not implemented");
        }},
    };
    return builtins;
}

value find_builtin_func(context & ctx, const std::string & name, value & input) {
    JJ_DEBUG("Trying built-in function '%s' for type %s", name.c_str(), input->type().c_str());
    if (ctx.is_get_stats) {
        value_t::stats_t::mark_used(input);
        input->stats.ops.insert(name);
    }
    const auto & builtins = input->get_builtins();
    auto it = builtins.find(name);
    if (it != builtins.end()) {
        JJ_DEBUG("Binding built-in '%s'", name.c_str());
        return mk_val<value_func>(name, it->second, input);
    }
    return nullptr;
}

value try_builtin_func(context & ctx, const std::string & name, value & input, bool undef_on_missing) {
    value func = find_builtin_func(ctx, name, input);
    if (func) {
        return func;
    }
    if (undef_on_missing) {
        return mk_val<value_undefined>(name);
    }
    throw std::runtime_error("Unknown (built-in) filter '" + name + "' for type " + input->type());
}

value apply_filter_by_name(context & ctx, std::string filter_id, value input, const func_args & args) {
    if (filter_id == "count") {
        filter_id = "length";
    } else if (filter_id == "d") {
        filter_id = "default";
    } else if (filter_id == "e") {
        filter_id = "escape";
    } else if (filter_id == "format") {
        filter_id = "format_printf"; // "%s" fields, unlike the "{}" fields of the str.format() method
    } else if (filter_id == "trim") {
        filter_id = "strip";
    }

    // TODO: Refactor filters so this coercion can be done automatically
    if (!input->is_undefined() && !is_val<value_string>(input) && (
        filter_id == "capitalize" ||
        filter_id == "format_printf" ||
        filter_id == "lower" ||
        filter_id == "replace" ||
        filter_id == "strip" ||
        filter_id == "title" ||
        filter_id == "upper" ||
        filter_id == "wordcount"
    )) {
        JJ_DEBUG("Coercing %s to String for '%s' filter", input->type().c_str(), filter_id.c_str());
        input = mk_val<value_string>(input->as_string());
    } else if (filter_id == "join" && is_val<value_object>(input)) {
        // Iterating a dictionary yields its keys in insertion order.
        input = try_builtin_func(ctx, "list", input)->invoke(func_args(ctx));
    }

    return try_builtin_func(ctx, filter_id, input)->invoke(args);
}


const func_builtins & value_int_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"abs", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            int64_t val = args.get_pos(0)->as_int();
            return mk_val<value_int>(val < 0 ? -val : val);
        }},
        {"int", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            return mk_val<value_int>(args.get_pos(0)->as_int());
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_int>();
            double val = static_cast<double>(args.get_pos(0)->as_int());
            return mk_val<value_float>(val);
        }},
        {"safe", tojson},
        {"string", tojson},
        {"tojson", tojson},
    };
    return builtins;
}


string value_float_t::as_string() const {
    return float_repr(val_flt);
}

const func_builtins & value_float_t::get_builtins() const {
    // Python's str() of a float, nan and inf stay as they are (tojson writes NaN and Infinity)
    static const func_handler tostring = [](const func_args & args) -> value {
        args.ensure_vals<value_float>();
        return mk_val<value_string>(args.get_pos(0)->as_string());
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"abs", [](const func_args & args) -> value {
            args.ensure_vals<value_float>();
            double val = args.get_pos(0)->as_float();
            return mk_val<value_float>(val < 0.0 ? -val : val);
        }},
        {"int", [](const func_args & args) -> value {
            args.ensure_vals<value_float>();
            int64_t val = float_to_int(args.get_pos(0)->as_float());
            return mk_val<value_int>(val);
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_float>();
            return mk_val<value_float>(args.get_pos(0)->as_float());
        }},
        {"safe", tostring},
        {"string", tostring},
        {"tojson", tojson},
    };
    return builtins;
}

static bool string_startswith(const std::string & str, const std::string & prefix) {
    if (str.length() < prefix.length()) return false;
    return str.compare(0, prefix.length(), prefix) == 0;
}

static bool string_endswith(const std::string & str, const std::string & suffix) {
    if (str.length() < suffix.length()) return false;
    return str.compare(str.length() - suffix.length(), suffix.length(), suffix) == 0;
}

[[noreturn]] static value string_join_not_implemented(const func_args &) {
    throw not_implemented_exception("String join builtin not implemented");
}

static value string_strip_impl(const func_args & args, bool left, bool right) {
    args.ensure_kwargs({"chars"});
    args.ensure_count(1, 2);
    const std::string & name = args.func_name;
    value val_input = args.get_pos(0);
    if (!is_val<value_string>(val_input)) {
        throw raised_exception(name + "() first argument must be a string");
    }
    value val_chars = args.get_kwarg_or_pos("chars", 1);
    if (val_chars->is_undefined() || is_val<value_none>(val_chars)) {
        return mk_val<value_string>(val_input->as_string().strip(left, right));
    }
    if (!is_val<value_string>(val_chars)) {
        throw raised_exception(name + "() argument must be None or str");
    }
    return mk_val<value_string>(val_input->as_string().strip(left, right, val_chars->as_string().str()));
}

const func_builtins & value_string_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"upper", [](const func_args & args) -> value {
            args.ensure_kwargs();
            args.ensure_count(1, 1);
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().uppercase();
            return mk_val<value_string>(str);
        }},
        {"lower", [](const func_args & args) -> value {
            args.ensure_kwargs();
            args.ensure_count(1, 1);
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().lowercase();
            return mk_val<value_string>(str);
        }},
        {"strip", [](const func_args & args) -> value {
            return string_strip_impl(args, true, true);
        }},
        {"rstrip", [](const func_args & args) -> value {
            return string_strip_impl(args, false, true);
        }},
        {"lstrip", [](const func_args & args) -> value {
            return string_strip_impl(args, true, false);
        }},
        {"title", [](const func_args & args) -> value {
            args.ensure_kwargs();
            args.ensure_count(1, 1);
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().titlecase();
            return mk_val<value_string>(str);
        }},
        {"capitalize", [](const func_args & args) -> value {
            args.ensure_kwargs();
            args.ensure_count(1, 1);
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string().capitalize();
            return mk_val<value_string>(str);
        }},
        {"isalnum", [](const func_args & args) -> value {
            args.ensure_kwargs();
            args.ensure_count(1, 1);
            args.ensure_vals<value_string>();
            return mk_val<value_bool>(args.get_pos(0)->as_string().is_alphanumeric());
        }},
        {"length", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            jinja::string str = args.get_pos(0)->as_string();
            return mk_val<value_int>(utf8_length(str.str()));
        }},
        {"startswith", [](const func_args & args) -> value {
            args.ensure_vals<value_string, value_string>();
            std::string str = args.get_pos(0)->as_string().str();
            std::string prefix = args.get_pos(1)->as_string().str();
            return mk_val<value_bool>(string_startswith(str, prefix));
        }},
        {"endswith", [](const func_args & args) -> value {
            args.ensure_vals<value_string, value_string>();
            std::string str = args.get_pos(0)->as_string().str();
            std::string suffix = args.get_pos(1)->as_string().str();
            return mk_val<value_bool>(string_endswith(str, suffix));
        }},
        {"split", [](const func_args & args) -> value {
            args.ensure_count(1, 3);
            value val_input = args.get_pos(0);
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("split() first argument must be a string");
            }
            std::string str = val_input->as_string().str();
            // FIXME: Support non-specified delimiter (split on consecutive (no leading or trailing) whitespace)
            std::string delim = (args.count() > 1) ? args.get_pos(1)->as_string().str() : " ";
            if (delim.empty()) {
                throw raised_exception("empty separator");
            }
            int64_t maxsplit = (args.count() > 2) ? args.get_pos(2)->as_int() : -1;
            const auto & input_str = cast_val<value_string>(val_input)->val_str;
            auto mk_token = [&input_str](const std::string & token) {
                auto res = mk_val<value_string>(token);
                res->val_str.mark_input_based_on(input_str);
                return res;
            };
            auto result = mk_val<value_array>();
            size_t pos = 0;
            while ((pos = str.find(delim)) != std::string::npos && maxsplit != 0) {
                result->push_back(mk_token(str.substr(0, pos)));
                str.erase(0, pos + delim.length());
                --maxsplit;
            }
            result->push_back(mk_token(str));
            return result;
        }},
        {"rsplit", [](const func_args & args) -> value {
            args.ensure_count(1, 3);
            value val_input = args.get_pos(0);
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("rsplit() first argument must be a string");
            }
            std::string str = val_input->as_string().str();
            // FIXME: Support non-specified delimiter (split on consecutive (no leading or trailing) whitespace)
            std::string delim = (args.count() > 1) ? args.get_pos(1)->as_string().str() : " ";
            if (delim.empty()) {
                throw raised_exception("empty separator");
            }
            int64_t maxsplit = (args.count() > 2) ? args.get_pos(2)->as_int() : -1;
            const auto & input_str = cast_val<value_string>(val_input)->val_str;
            auto mk_token = [&input_str](const std::string & token) {
                auto res = mk_val<value_string>(token);
                res->val_str.mark_input_based_on(input_str);
                return res;
            };
            auto result = mk_val<value_array>();
            size_t pos = 0;
            while ((pos = str.rfind(delim)) != std::string::npos && maxsplit != 0) {
                result->push_back(mk_token(str.substr(pos + delim.length())));
                str.erase(pos);
                --maxsplit;
            }
            result->push_back(mk_token(str));
            result->reverse();
            return result;
        }},
        {"replace", [](const func_args & args) -> value {
            args.ensure_vals<value_string, value_string, value_string, value_int>(true, true, true, false);
            std::string str = args.get_pos(0)->as_string().str();
            std::string old_str = args.get_pos(1)->as_string().str();
            std::string new_str = args.get_pos(2)->as_string().str();
            int64_t count = args.count() > 3 ? args.get_pos(3)->as_int() : -1;
            // a negative count replaces all
            if (count != 0 && old_str != new_str) {
                size_t pos = 0;
                if (old_str.empty()) {
                    std::string new_res;
                    size_t n_insert = str.length() + 1; // before each char and at the end
                    if (count > 0) {
                        n_insert = (size_t) std::min<uint64_t>(n_insert, count);
                    }
                    new_res.reserve(str.length() + new_str.length() * n_insert);
                    for (size_t i = 0; i < str.length(); ++i) {
                        if (i < n_insert) {
                            new_res += new_str;
                        }
                        new_res.push_back(str[i]);
                    }
                    if (n_insert > str.length()) {
                        new_res += new_str;
                    }
                    str = new_res;
                } else {
                    while (count != 0 && (pos = str.find(old_str, pos)) != std::string::npos) {
                        str.replace(pos, old_str.length(), new_str);
                        pos += new_str.length();
                        if (count > 0) {
                            --count;
                        }
                    }
                }
            }
            auto res = mk_val<value_string>(str);
            res->val_str.mark_input_based_on(cast_val<value_string>(args.get_pos(0))->val_str);
            return res;
        }},
        {"format", [](const func_args & args) -> value {
            value val_input = args.get_pos(0);
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("format() first argument must be a string");
            }
            const jinja::string & fmt = val_input->as_string();
            const uint32_t fmt_mark = fmt.common_mark();

            const std::string str = fmt.str();
            jinja::string result;
            std::string literal;
            auto flush_literal = [&]() {
                if (!literal.empty()) {
                    result.parts.push_back({fmt_mark, literal});
                    literal.clear();
                }
            };

            size_t arg_idx = 1; // positional args follow the format string
            for (size_t i = 0; i < str.size(); ++i) {
                if (str[i] != '{') {
                    literal += str[i];
                    continue;
                }
                if (i + 1 >= str.size() || str[i + 1] != '}') {
                    throw not_implemented_exception("format() only supports simple '{}' placeholders");
                }
                ++i;
                flush_literal();
                const jinja::string arg_str = args.get_pos(arg_idx++)->as_string();
                result.parts.insert(result.parts.end(), arg_str.parts.begin(), arg_str.parts.end());
            }
            flush_literal();
            return mk_val<value_string>(result);
        }},
        {"format_printf", [](const func_args & args) -> value {
            args.ensure_kwargs(); // "%(name)s" fields are not supported
            const jinja::string fmt = args.get_pos(0)->as_string();
            const uint32_t fmt_mark = fmt.common_mark();

            const std::string str = fmt.str();
            jinja::string result;
            std::string literal;
            auto flush_literal = [&]() {
                if (!literal.empty()) {
                    result.parts.push_back({fmt_mark, literal});
                    literal.clear();
                }
            };

            size_t i = 0;
            auto read_number = [&]() {
                int res = 0;
                for (; i < str.size() && str[i] >= '0' && str[i] <= '9'; ++i) {
                    res = res * 10 + (str[i] - '0');
                    if (res > 999) {
                        throw raised_exception("format() width or precision is above 999");
                    }
                }
                return res;
            };

            size_t arg_idx = 1; // positional args follow the format string
            while (i < str.size()) {
                if (str[i] != '%') {
                    literal += str[i++];
                    continue;
                }
                ++i;
                if (i < str.size() && str[i] == '%') {
                    literal += '%';
                    ++i;
                    continue;
                }
                const bool zero_pad = i < str.size() && str[i] == '0';
                const int width = read_number();
                const bool has_precision = i < str.size() && str[i] == '.';
                if (has_precision) {
                    ++i;
                }
                const int precision = has_precision ? read_number() : 6;
                if (i >= str.size()) {
                    throw raised_exception("incomplete format");
                }
                const char type = str[i++];
                if (type == '%') {
                    if (arg_idx >= args.count()) {
                        throw raised_exception("not enough arguments for format string");
                    }
                    throw not_implemented_exception("format() only supports %s, %[0][width]d and %[0][width][.precision]f");
                }
                if (arg_idx >= args.count()) {
                    throw raised_exception("not enough arguments for format string");
                }
                const value arg = args.get_pos(arg_idx++);

                char buf[1536]; // fits DBL_MAX with the highest precision
                if (type == 's' && width == 0 && !has_precision) {
                    flush_literal();
                    if (!arg->is_undefined()) {
                        result.append(arg->as_string());
                    }
                } else if (type == 'd' && !has_precision) {
                    if (is_val<value_float>(arg)) {
                        const double val = arg->as_float();
                        if (std::isnan(val)) {
                            throw raised_exception("cannot convert float NaN to integer");
                        }
                        if (std::isinf(val)) {
                            throw raised_exception("cannot convert float infinity to integer");
                        }
                        const double truncated = std::trunc(val);
                        std::ostringstream oss;
                        oss.imbue(std::locale::classic());
                        oss << std::fixed << std::setprecision(0);
                        if (zero_pad) {
                            oss << std::setfill('0') << std::internal;
                        }
                        oss << std::setw(width) << (truncated == 0.0 ? 0.0 : truncated);
                        literal += oss.str();
                    } else {
                        snprintf(buf, sizeof(buf), zero_pad ? "%0*lld" : "%*lld", width, (long long) arg->as_int());
                        literal += buf;
                    }
                } else if (type == 'f') {
                    const double val = is_val<value_int>(arg) ? static_cast<double>(arg->as_int()) : arg->as_float();
                    std::ostringstream oss;
                    oss.imbue(std::locale::classic());
                    oss << std::fixed << std::setprecision(precision);
                    if (zero_pad && std::isfinite(val)) {
                        oss << std::setfill('0') << std::internal;
                    }
                    oss << std::setw(width) << val;
                    literal += oss.str();
                } else {
                    throw not_implemented_exception("format() only supports %s, %[0][width]d and %[0][width][.precision]f");
                }
            }
            flush_literal();
            if (arg_idx < args.count()) {
                throw raised_exception("not all arguments converted during string formatting");
            }
            return mk_val<value_string>(result);
        }},
        {"int", [](const func_args & args) -> value {
            value val_input = args.get_pos(0);
            value val_base  = args.get_kwarg_or_pos("base", 2);
            const int base = val_base->is_undefined() ? 10 : val_base->as_int();
            if (base != 0 && (base < 2 || base > 36)) {
                // an out-of-range base makes std::stoi fail fast on the MSVC CRT instead of throwing
                throw raised_exception("int() base must be 0 or between 2 and 36");
            }
            if (is_val<value_string>(val_input) == false) {
                throw raised_exception("int() first argument must be a string");
            }
            // remove leading and trailing whitespace so the parsers must use the whole string
            std::string str = val_input->as_string().strip(true, true).str();
            // in base 0, python uses the 0x, 0o and 0b prefixes, and reads a leading 0 as decimal, not octal
            // a matching prefix is also allowed when the base is 16, 8 or 2
            std::string int_str = str;
            int parse_base = base == 0 ? 10 : base;
            size_t prefix_pos = !str.empty() && (str[0] == '+' || str[0] == '-') ? 1 : 0;
            if (prefix_pos + 2 < str.size() && str[prefix_pos] == '0') {
                const char c = str[prefix_pos + 1];
                int prefix_base = 0;
                if (c == 'x' || c == 'X') {
                    prefix_base = 16;
                } else if (c == 'o' || c == 'O') {
                    prefix_base = 8;
                } else if (c == 'b' || c == 'B') {
                    prefix_base = 2;
                }
                if (prefix_base != 0 && (base == 0 || base == prefix_base)) {
                    parse_base = prefix_base;
                    // stoll does not know the 0o prefix, drop "0o" or "0b" and keep the sign
                    // only if a digit or letter follows, else "0o-17" would turn into "-17"
                    if (prefix_base != 16 && std::isalnum(static_cast<unsigned char>(str[prefix_pos + 2]))) {
                        int_str.erase(prefix_pos, 2);
                    }
                }
            }
            try {
                size_t pos = 0;
                const int64_t res = std::stoll(int_str, &pos, parse_base);
                if (pos == int_str.size()) {
                    return mk_val<value_int>(res);
                }
            } catch (...) {
                // try the float parse below
            }
            // like jinja2, fall back to int(float(str)), so "1e3"|int is 1000
            // std::stod accepts hex floats like "0x10", but python does not
            if (str.find_first_of("xX") == std::string::npos) {
                try {
                    size_t pos = 0;
                    const double res = std::stod(str, &pos);
                    // the range check is false for nan, and keeps the cast to int64_t safe
                    if (pos == str.size() && res >= -9223372036854775808.0 && res < 9223372036854775808.0) {
                        return mk_val<value_int>(float_to_int(res));
                    }
                } catch (...) {
                    // fall through to the default
                }
            }
            return args.get_kwarg_or_pos("default", 1, mk_val<value_int>(0));
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_string>();
            value val_default = args.get_kwarg_or_pos("default", 1);
            // remove leading and trailing whitespace so the parser must use the whole string
            const std::string str = args.get_pos(0)->as_string().strip(true, true).str();
            // std::strtod accepts hex floats like "0x10", but python does not
            if (str.find_first_of("xX") == std::string::npos) {
                // strtod is used instead of stod, because stod throws on overflow and underflow
                char * end = nullptr;
                const double res = std::strtod(str.c_str(), &end);
                // python rejects nan payloads like "nan(1)", strtod accepts them
                const bool nan_payload = std::isnan(res) && str.find('(') != std::string::npos;
                // end stays at the start when there is no number, for example an empty string
                if (end != str.c_str() && end == str.c_str() + str.size() && !nan_payload) {
                    return mk_val<value_float>(res);
                }
            }
            // jinja2 returns the default unchanged, whatever its type
            return val_default->is_undefined() ? value(mk_val<value_float>(0.0)) : val_default;
        }},
        {"string", [](const func_args & args) -> value {
            // no-op
            args.ensure_vals<value_string>();
            return mk_val<value_string>(args.get_pos(0)->as_string());
        }},
        {"default", default_value},
        {"slice", [](const func_args & args) -> value {
            auto input = args.get_pos(0);
            args.ensure_val<value_string>(input);

            const std::string str = input->as_string().str();
            std::string sliced;
            if (is_ascii(str)) {
                sliced = slice(str, args);
            } else {
                for (const auto & c : slice(utf8_chars(str), args)) {
                    sliced += c;
                }
            }
            auto res = mk_val<value_string>(sliced);
            res->val_str.mark_input_based_on(input->as_string());
            return res;
        }},
        {"safe", [](const func_args & args) -> value {
            // no-op for now
            args.ensure_vals<value_string>();
            return args.get_pos(0);
        }},
        {"tojson", tojson},
        {"indent", [](const func_args &args) -> value {
            args.ensure_count(1, 4);
            value val_input  = args.get_pos(0);
            value val_width  = args.get_kwarg_or_pos("width", 1);
            const bool first = args.get_kwarg_or_pos("first", 2)->as_bool(); // undefined == false
            const bool blank = args.get_kwarg_or_pos("blank", 3)->as_bool(); // undefined == false
            if (!is_val<value_string>(val_input)) {
                throw raised_exception("indent() first argument must be a string");
            }
            std::string indent;
            if (is_val<value_int>(val_width)) {
                const int64_t width = val_width->as_int();
                if (width > 0) {
                    indent.assign(static_cast<size_t>(width), ' ');
                }
            } else if (is_val<value_string>(val_width)) {
                indent = val_width->as_string().str();
            } else {
                indent = "    ";
            }
            std::string indented;
            std::string input = val_input->as_string().str();
            std::istringstream iss = std::istringstream(input);
            std::string line;
            bool is_first_line = true;
            while (std::getline(iss, line)) {
                if (!is_first_line) {
                    indented.push_back('\n');
                }
                if (is_first_line ? first : (!line.empty() || blank)) {
                    indented += indent;
                }
                indented += line;
                is_first_line = false;
            }
            if (!input.empty() && input.back() == '\n') {
                indented.push_back('\n');
                if (blank) {
                    indented += indent;
                }
            }

            auto res = mk_val<value_string>(indented);
            res->val_str.mark_input_based_on(val_input->as_string());
            return res;
        }},
        {"join", string_join_not_implemented},
    };
    return builtins;
}


const func_builtins & value_bool_t::get_builtins() const {
    static const func_handler tostring = [](const func_args & args) -> value {
        args.ensure_vals<value_bool>();
        bool val = args.get_pos(0)->as_bool();
        return mk_val<value_string>(val ? "True" : "False");
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"int", [](const func_args & args) -> value {
            args.ensure_vals<value_bool>();
            bool val = args.get_pos(0)->as_bool();
            return mk_val<value_int>(val ? 1 : 0);
        }},
        {"float", [](const func_args & args) -> value {
            args.ensure_vals<value_bool>();
            bool val = args.get_pos(0)->as_bool();
            return mk_val<value_float>(val ? 1.0 : 0.0);
        }},
        {"safe", tostring},
        {"string", tostring},
        {"tojson", tojson},
    };
    return builtins;
}

// attribute=none is Jinja2's default for "no attribute lookup"
static bool has_attribute(const value & attr) {
    return !attr->is_undefined() && !attr->is_none();
}

static value array_sum(const func_args & args) {
    args.ensure_kwargs({"attribute", "start"});
    args.ensure_count(1, 3);
    args.ensure_vals<value_array>();
    value undef     = mk_val<value_undefined>();
    value attribute = args.get_kwarg_or_pos("attribute", 1);
    value start     = args.get_kwarg_or_pos("start",     2);
    const auto & arr = args.get_pos(0)->as_array();
    if (arr.empty() && start->is_numeric()) {
        return start;
    }
    // compute in double and return an integer unless a float is present
    bool   is_float = is_val<value_float>(start);
    double sum      = start->is_undefined() ? 0.0 : start->as_float();
    const bool has_attr = has_attribute(attribute);
    for (const auto & item : arr) {
        value v = has_attr ? get_attribute(item, attribute, undef) : item;
        if (v->is_undefined() && has_attr) {
            throw raised_exception("sum: " + item->type() + " has no attribute '" + attribute->as_string().str() + "'");
        }
        if (!v->is_numeric()) {
            throw raised_exception("sum: unsupported operand type " + v->type());
        }
        is_float = is_float || is_val<value_float>(v);
        sum += v->as_float();
    }
    return is_float ? value(mk_val<value_float>(sum)) : value(mk_val<value_int>(float_to_int(sum)));
}

static value normalize_case(const value & val, bool case_sensitive) {
    if (!case_sensitive && is_val<value_string>(val)) {
        return mk_val<value_string>(val->as_string().lowercase());
    }
    return val;
}

template<value_compare_op op>
static value array_extremum(const func_args & args) {
    args.ensure_kwargs({"case_sensitive", "attribute"});
    args.ensure_count(1, 3);
    args.ensure_vals<value_array>();
    value val_case  = args.get_kwarg_or_pos("case_sensitive", 1);
    value attribute = args.get_kwarg_or_pos("attribute",      2);
    const bool case_sensitive = val_case->as_bool(); // undefined == false
    value undef = mk_val<value_undefined>();
    const auto & arr = args.get_pos(0)->as_array();
    if (arr.empty()) {
        return undef;
    }
    const bool has_attr = has_attribute(attribute);
    value result = arr[0];
    for (const auto & item : arr) {
        value val_arr = item;
        value val_cmp = result;
        if (has_attr) {
            val_arr = get_attribute(val_arr, attribute, undef);
            val_cmp = get_attribute(val_cmp, attribute, undef);
        }
        if (value_compare(normalize_case(val_arr, case_sensitive), normalize_case(val_cmp, case_sensitive), op)) {
            result = item;
        }
    }
    return result;
}

const func_builtins & value_array_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"list", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            auto result = mk_val<value_array>();
            for (const auto& v : arr) {
                result->push_back(v);
            }
            return result;
        }},
        {"first", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            if (arr.empty()) {
                return mk_val<value_undefined>();
            }
            return arr[0];
        }},
        {"last", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            if (arr.empty()) {
                return mk_val<value_undefined>();
            }
            return arr[arr.size() - 1];
        }},
        {"length", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            const auto & arr = args.get_pos(0)->as_array();
            return mk_val<value_int>(static_cast<int64_t>(arr.size()));
        }},
        {"slice", [](const func_args & args) -> value {
            auto val = args.get_pos(0);
            args.ensure_val<value_array>(val);

            auto arr = slice(val->as_array(), args);
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr)) : mk_val<value_array>(std::move(arr));
        }},
        {"selectattr", select_or_reject<false, true>},
        {"select", select_or_reject<false, false>},
        {"rejectattr", select_or_reject<true, true>},
        {"reject", select_or_reject<true, false>},
        {"sum", array_sum},
        {"join", [](const func_args & args) -> value {
            args.ensure_kwargs({"d", "attribute"});
            args.ensure_count(1, 3);
            if (!is_val<value_array>(args.get_pos(0))) {
                throw raised_exception("join() first argument must be an array");
            }
            value val_delim = args.get_kwarg_or_pos("d",         1);
            value attribute = args.get_kwarg_or_pos("attribute", 2);
            value undef = mk_val<value_undefined>();
            const auto & arr = args.get_pos(0)->as_array();
            // join is a concatenation, like ~: every item and delimiter keeps the marks of its own parts
            const string delim = val_delim->is_undefined() ? string() : val_delim->as_string();
            const bool has_attr = has_attribute(attribute);
            auto res = mk_val<value_string>();
            for (size_t i = 0; i < arr.size(); ++i) {
                value val_arr = arr[i];
                if (has_attr) {
                    val_arr = get_attribute(val_arr, attribute, undef);
                }
                // like python, an undefined item renders as an empty string
                if (!val_arr->is_undefined()) {
                    res->val_str.append(val_arr->as_string());
                }
                if (i < arr.size() - 1) {
                    res->val_str.append(delim);
                }
            }
            return res;
        }},
        {"string", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            if (args.ctx.is_get_stats) {
                // mark as used (recursively) for stats
                auto val_input = args.get_pos(0);
                value_t::stats_t::mark_used(val_input, true);
            }
            return mk_val<value_string>(args.get_pos(0)->as_string());
        }},
        {"tojson", tojson},
        {"map", [](const func_args & args) -> value {
            args.ensure_count(2);
            value val = args.get_pos(0);
            if (!is_val<value_array>(val)) {
                throw raised_exception("map: first argument must be an array");
            }
            if (!is_val<value_kwarg>(args.get_args().at(1))) {
                value filter = args.get_pos(1);
                if (!is_val<value_string>(filter)) {
                    throw raised_exception("map: filter name must be a string");
                }
                auto out = mk_val<value_array>();
                func_args filter_args(args.ctx);
                const auto & all_args = args.get_args();
                for (size_t i = 2; i < all_args.size(); ++i) {
                    filter_args.push_back(all_args[i]);
                }
                const std::string filter_id = filter->as_string().str();
                auto arr = val->as_array();
                for (const auto & item : arr) {
                    out->push_back(apply_filter_by_name(args.ctx, filter_id, item, filter_args));
                }
                return is_val<value_tuple>(val) ? mk_val<value_tuple>(out->as_array()) : out;
            }
            args.ensure_kwargs({"attribute", "default"});
            args.ensure_count(2, 3);
            value attribute = args.get_kwarg("attribute", value{});
            if (!attribute) {
                throw raised_exception("map: requires a filter or attribute argument");
            }
            value default_val = args.get_kwarg("default", mk_val<value_undefined>());
            auto out = mk_val<value_array>();
            auto arr = val->as_array();
            for (const auto & item : arr) {
                // only attribute=none skips lookup; an undefined attribute keeps lookup with default
                value attr_val = attribute->is_none() ? item : get_attribute(item, attribute, default_val);
                out->push_back(attr_val);
            }
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(out->as_array()) : out;
        }},
        {"append", [](const func_args & args) -> value {
            args.ensure_count(2);
            if (!is_val<value_array>(args.get_pos(0))) {
                throw raised_exception("append: first argument must be an array");
            }
            const value_array_t * arr = cast_val<value_array>(args.get_pos(0));
            // need to use const_cast here to modify the array
            value_array_t * arr_editable = const_cast<value_array_t *>(arr);
            arr_editable->push_back(args.get_pos(1));
            return args.get_pos(0);
        }},
        {"pop", [](const func_args & args) -> value {
            args.ensure_count(1, 2);
            args.ensure_vals<value_array, value_int>(true, false);
            int64_t index = args.count() == 2 ? args.get_pos(1)->as_int() : -1;
            const value_array_t * arr = cast_val<value_array>(args.get_pos(0));
            // need to use const_cast here to modify the array
            value_array_t * arr_editable = const_cast<value_array_t *>(arr);
            return arr_editable->pop_at(index);
        }},
        {"sort", [](const func_args & args) -> value {
            args.ensure_kwargs({"reverse", "case_sensitive", "attribute"});
            args.ensure_count(1, 4);
            if (!is_val<value_array>(args.get_pos(0))) {
                throw raised_exception("sort: first argument must be an array");
            }
            value val         = args.get_pos(0);
            value val_reverse = args.get_kwarg_or_pos("reverse",        1);
            value val_case    = args.get_kwarg_or_pos("case_sensitive", 2);
            value attribute   = args.get_kwarg_or_pos("attribute",      3);
            const bool case_sensitive = val_case->as_bool(); // undefined == false
            const bool reverse = val_reverse->as_bool(); // undefined == false
            value undef = mk_val<value_undefined>();
            std::vector<value> arr = val->as_array(); // copy
            const std::vector<value> attrs = split_attributes(attribute);
            const value_compare_op op = reverse ? value_compare_op::gt : value_compare_op::lt;
            std::stable_sort(arr.begin(), arr.end(), [&](const value & a, const value & b) {
                for (const auto & attr : attrs) {
                    value val_a = a;
                    value val_b = b;
                    if (has_attribute(attr)) {
                        val_a = get_attribute(a, attr, undef);
                        val_b = get_attribute(b, attr, undef);
                    }
                    val_a = normalize_case(val_a, case_sensitive);
                    val_b = normalize_case(val_b, case_sensitive);
                    if (!value_compare(val_a, val_b, value_compare_op::eq)) {
                        return value_compare(val_a, val_b, op);
                    }
                    // equal, try the next attribute
                }
                return false;
            });
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr)) : mk_val<value_array>(std::move(arr));
        }},
        {"reverse", [](const func_args & args) -> value {
            args.ensure_vals<value_array>();
            value val = args.get_pos(0);
            std::vector<value> arr = val->as_array(); // copy
            std::reverse(arr.begin(), arr.end());
            return is_val<value_tuple>(val) ? mk_val<value_tuple>(std::move(arr)) : mk_val<value_array>(std::move(arr));
        }},
        {"min", array_extremum<value_compare_op::lt>},
        {"max", array_extremum<value_compare_op::gt>},
        {"unique", [](const func_args & args) -> value {
            args.ensure_kwargs({"case_sensitive", "attribute"});
            args.ensure_count(1, 3);
            args.ensure_vals<value_array>();
            value val       = args.get_pos(0);
            value val_case  = args.get_kwarg_or_pos("case_sensitive", 1);
            value attribute = args.get_kwarg_or_pos("attribute",      2);
            const bool case_sensitive = val_case->as_bool(); // undefined == false
            const bool has_attr = has_attribute(attribute);
            value undef = mk_val<value_undefined>();
            std::vector<value> result;
            std::vector<value> seen;
            for (const auto & item : val->as_array()) {
                value key = has_attr ? get_attribute(item, attribute, undef) : item;
                key = normalize_case(key, case_sensitive);
                bool dup = false;
                for (const auto & s : seen) {
                    if (value_compare(s, key, value_compare_op::eq)) {
                        dup = true;
                        break;
                    }
                }
                if (!dup) {
                    seen.push_back(key);
                    result.push_back(item);
                }
            }
            return mk_val<value_array>(std::move(result));
        }},
    };
    return builtins;
}

const func_builtins & value_object_t::get_builtins() const {
    if (!has_builtins) {
        static const func_builtins no_builtins = {};
        return no_builtins;
    }

    static const func_builtins builtins = {
        // {"default", default_value}, // cause issue with gpt-oss
        {"get", [](const func_args & args) -> value {
            args.ensure_count(2, 3);
            if (!is_val<value_object>(args.get_pos(0))) {
                throw raised_exception("get: first argument must be an object");
            }
            if (!is_val<value_string>(args.get_pos(1))) {
                throw raised_exception("get: second argument must be a string (key)");
            }
            value default_val = mk_val<value_none>();
            if (args.count() == 3) {
                default_val = args.get_pos(2);
            }
            const value obj = args.get_pos(0);
            const value key = args.get_pos(1);
            return obj->at(key, default_val);
        }},
        {"keys", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            auto result = mk_val<value_array>();
            for (const auto & pair : obj) {
                result->push_back(pair.first);
            }
            return result;
        }},
        {"list", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            auto result = mk_val<value_array>();
            for (const auto & pair : obj) {
                result->push_back(pair.first);
            }
            return result;
        }},
        {"values", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            auto result = mk_val<value_array>();
            for (const auto & pair : obj) {
                result->push_back(pair.second);
            }
            return result;
        }},
        {"items", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            auto result = mk_val<value_array>();
            for (const auto & pair : obj) {
                auto item = mk_val<value_tuple>(pair);
                result->push_back(std::move(item));
            }
            return result;
        }},
        {"tojson", tojson},
        {"string", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            if (args.ctx.is_get_stats) {
                // mark as used (recursively) for stats
                auto val_input = args.get_pos(0);
                value_t::stats_t::mark_used(val_input, true);
            }
            return mk_val<value_string>(args.get_pos(0)->as_string());
        }},
        {"length", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            const auto & obj = args.get_pos(0)->as_ordered_object();
            return mk_val<value_int>(static_cast<int64_t>(obj.size()));
        }},
        {"tojson", [](const func_args & args) -> value {
            args.ensure_vals<value_object>();
            // use global to_json
            return global_builtins().at("tojson")(args);
        }},
        {"dictsort", [](const func_args & args) -> value {
            value val_input   = args.get_pos(0);
            value val_case    = args.get_kwarg_or_pos("case_sensitive", 1);
            value val_by      = args.get_kwarg_or_pos("by",             2);
            value val_reverse = args.get_kwarg_or_pos("reverse",        3);
            const bool case_sensitive = val_case->as_bool(); // undefined == false
            const bool reverse = val_reverse->as_bool(); // undefined == false
            const bool by_value = is_val<value_string>(val_by) && val_by->as_string().str() == "value" ? true : false;
            const auto & obj = val_input->as_ordered_object();
            std::vector<value> arr;
            arr.reserve(obj.size());
            for (const auto & pair : obj) {
                auto item = mk_val<value_tuple>(pair);
                arr.push_back(std::move(item));
            }
            const size_t cmp_idx = by_value ? 1 : 0;
            std::stable_sort(arr.begin(), arr.end(), [&](const value & a, const value & b) {
                return value_compare(
                    normalize_case(a->as_array()[cmp_idx], case_sensitive),
                    normalize_case(b->as_array()[cmp_idx], case_sensitive),
                    reverse ? value_compare_op::gt : value_compare_op::lt);
            });
            return mk_val<value_array>(std::move(arr));
        }},
    };
    return builtins;
}

const func_builtins & value_none_t::get_builtins() const {
    static const func_handler tostring = [](const func_args &) -> value {
        return mk_val<value_string>("None");
    };
    static const func_builtins builtins = {
        {"default", default_value},
        {"tojson", tojson},
        {"string", tostring},
        {"safe", tostring},
        {"items", empty_value_fn<value_array>},
        {"map", empty_value_fn<value_array>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"unique", empty_value_fn<value_array>},
    };
    return builtins;
}


const func_builtins & value_undefined_t::get_builtins() const {
    static const func_builtins builtins = {
        {"default", default_value},
        {"capitalize", empty_value_no_args_fn<value_string>},
        {"first", empty_value_fn<value_undefined>},
        {"items", empty_value_fn<value_array>},
        {"join", [](const func_args & args) -> value {
            args.ensure_kwargs({"d", "attribute"});
            args.ensure_count(1, 3);
            return empty_value_fn<value_string>(args);
        }},
        {"last", empty_value_fn<value_undefined>},
        {"length", empty_value_fn<value_int>},
        {"list", empty_value_fn<value_array>},
        {"lower", empty_value_no_args_fn<value_string>},
        {"map", empty_value_fn<value_array>},
        {"max", empty_value_fn<value_undefined>},
        {"min", empty_value_fn<value_undefined>},
        {"reject", empty_value_fn<value_array>},
        {"rejectattr", empty_value_fn<value_array>},
        {"replace", empty_value_fn<value_string>},
        {"reverse", empty_value_fn<value_array>},
        {"safe", empty_value_fn<value_string>},
        {"select", empty_value_fn<value_array>},
        {"selectattr", empty_value_fn<value_array>},
        {"sort", empty_value_fn<value_array>},
        {"string", empty_value_fn<value_string>},
        {"strip", [](const func_args & args) -> value {
            args.ensure_kwargs({"chars"});
            args.ensure_count(1, 2);
            return empty_value_fn<value_string>(args);
        }},
        {"sum", empty_value_fn<value_int>},
        {"title", empty_value_no_args_fn<value_string>},
        {"truncate", empty_value_fn<value_string>},
        {"unique", empty_value_fn<value_array>},
        {"upper", empty_value_no_args_fn<value_string>},
        {"wordcount", empty_value_fn<value_int>},
    };
    return builtins;
}

const func_builtins & value_func_t::get_builtins() const {
    // no attributes, so func.foo and func['foo'] are undefined
    static const func_builtins no_builtins = {};
    return no_builtins;
}


//////////////////////////////////


// the runtime walks values with recursion, a deeper input overflows the stack
static value from_json(const common_json & j, uint32_t mark, int depth = 0) {
    if (j.is_null()) {
        return mk_val<value_none>();
    } else if (j.is_boolean()) {
        return mk_val<value_bool>(j.get<bool>());
    } else if (j.is_number_integer()) {
        return mk_val<value_int>(j.get<int64_t>());
    } else if (j.is_number_float()) {
        return mk_val<value_float>(j.get<double>());
    } else if (j.is_string()) {
        auto str = mk_val<value_string>(j.get<std::string>());
        str->mark_input(mark);
        return str;
    } else if ((j.is_array() || j.is_object()) && depth >= JINJA_RECURSIVE_LIMIT) {
        throw std::invalid_argument("JSON is nested more than " + std::to_string(JINJA_RECURSIVE_LIMIT) + " levels deep");
    } else if (j.is_array()) {
        auto arr = mk_val<value_array>();
        for (const auto & item : j) {
            arr->push_back(from_json(item, mark, depth + 1));
        }
        return arr;
    } else if (j.is_object()) {
        auto obj = mk_val<value_object>();
        for (auto it = j.begin(); it != j.end(); ++it) {
            obj->insert(it.key(), from_json(it.value(), mark, depth + 1));
        }
        return obj;
    } else {
        throw std::runtime_error("Unsupported JSON value type");
    }
}

// compare operator for value_t
bool value_compare(const value & a, const value & b, value_compare_op op) {
    auto cmp = [&]() {
        // compare numeric types
        if ((is_val<value_int>(a) || is_val<value_float>(a)) &&
            (is_val<value_int>(b) || is_val<value_float>(b))){
            try {
                if (op == value_compare_op::eq) {
                    return a->as_float() == b->as_float();
                } else if (op == value_compare_op::ge) {
                    return a->as_float() >= b->as_float();
                } else if (op == value_compare_op::gt) {
                    return a->as_float() > b->as_float();
                } else if (op == value_compare_op::le) {
                    return a->as_float() <= b->as_float();
                } else if (op == value_compare_op::lt) {
                    return a->as_float() < b->as_float();
                } else if (op == value_compare_op::ne) {
                    return a->as_float() != b->as_float();
                } else {
                    throw std::runtime_error("Unsupported comparison operator for numeric types");
                }
            } catch (...) {}
        }
        // compare string and number
        // TODO: not sure if this is the right behavior
        if ((is_val<value_string>(b) && (is_val<value_int>(a) || is_val<value_float>(a))) ||
            (is_val<value_string>(a) && (is_val<value_int>(b) || is_val<value_float>(b))) ||
            (is_val<value_string>(a) && is_val<value_string>(b))) {
            try {
                if (op == value_compare_op::eq) {
                    return a->as_string().str() == b->as_string().str();
                } else if (op == value_compare_op::ge) {
                    return a->as_string().str() >= b->as_string().str();
                } else if (op == value_compare_op::gt) {
                    return a->as_string().str() > b->as_string().str();
                } else if (op == value_compare_op::le) {
                    return a->as_string().str() <= b->as_string().str();
                } else if (op == value_compare_op::lt) {
                    return a->as_string().str() < b->as_string().str();
                } else if (op == value_compare_op::ne) {
                    return a->as_string().str() != b->as_string().str();
                } else {
                    throw std::runtime_error("Unsupported comparison operator for string/number types");
                }
            } catch (...) {}
        }
        // compare boolean simple
        if (is_val<value_bool>(a) && is_val<value_bool>(b)) {
            if (op == value_compare_op::eq) {
                return a->as_bool() == b->as_bool();
            } else if (op == value_compare_op::ne) {
                return a->as_bool() != b->as_bool();
            } else {
                throw std::runtime_error("Unsupported comparison operator for bool type");
            }
        }
        // any other pair: equality follows the == and != operators, ordering is not defined
        if (op == value_compare_op::eq) {
            return *a == *b;
        }
        if (op == value_compare_op::ne) {
            return !(*a == *b);
        }
        return false;
    };
    auto result = cmp();
    JJ_DEBUG("Comparing types: %s and %s result=%d", a->type().c_str(), b->type().c_str(), result);
    return result;
}

template<>
value value_from_json(const common_json & json_val, uint32_t mark) {
    return from_json(json_val, mark);
}

static void value_mark_input_impl(const value & val, uint32_t mark, int depth) {
    if (is_val<value_string>(val)) {
        std::static_pointer_cast<value_string_t>(val)->mark_input(mark);
        return;
    }
    if ((is_val<value_array>(val) || is_val<value_object>(val)) && depth >= JINJA_RECURSIVE_LIMIT) {
        throw std::invalid_argument("value is nested more than " + std::to_string(JINJA_RECURSIVE_LIMIT) + " levels deep");
    }
    if (is_val<value_array>(val)) {
        for (const auto & item : val->as_array()) {
            value_mark_input_impl(item, mark, depth + 1);
        }
    } else if (is_val<value_object>(val)) {
        for (const auto & kv : val->as_ordered_object()) {
            value_mark_input_impl(kv.second, mark, depth + 1);
        }
    }
}

void value_mark_input(const value & val, uint32_t mark) {
    value_mark_input_impl(val, mark, 0);
}

template<>
void global_from_json(context & ctx, const common_json & json_obj, uint32_t mark) {
    // printf("global_from_json: %s\n" , json_obj.dump(2).c_str());
    if (json_obj.is_null() || !json_obj.is_object()) {
        throw std::runtime_error("global_from_json: input JSON value must be an object");
    }
    for (auto it = json_obj.begin(); it != json_obj.end(); ++it) {
        JJ_DEBUG("global_from_json: setting key '%s'", it.key().c_str());
        ctx.set_val(it.key(), from_json(it.value(), mark));
    }
}

// a float as Python's repr() and str() write it: the shortest digits that read back as the same value
static std::string float_repr(double val) {
    if (!std::isfinite(val)) {
        return std::isnan(val) ? "nan" : val < 0 ? "-inf" : "inf";
    }
    const double mag = std::fabs(val);

    // at a power of 2 the gap to the value below is half the gap above, the nearest digits can miss while the next ones up read back
    int exp2 = 0;
    const bool is_pow2 = std::frexp(mag, &exp2) == 0.5;

    // a normal double has at most one decimal of up to DBL_DIG digits that reads back as it, the search can start at DBL_DIG digits
    // 17 digits always read back
    std::string digits;
    int exp10 = 0;
    for (int prec = mag < DBL_MIN ? 0 : DBL_DIG - 1; digits.empty(); prec++) {
        char buf[32];
        snprintf(buf, sizeof(buf), "%.*e", prec, mag);
        const char * e = std::strchr(buf, 'e');
        // only the digits, the decimal point depends on the locale
        std::string d(buf, e - buf);
        d.erase(std::remove_if(d.begin(), d.end(), [](char c) { return c < '0' || c > '9'; }), d.end());
        exp10 = std::atoi(e + 1);
        const auto reads_back = [&](const std::string & cand) {
            return std::strtod((cand + "e" + std::to_string(exp10 - prec)).c_str(), nullptr) == mag;
        };
        if (prec == 16 || reads_back(d)) {
            digits = d;
        } else if (is_pow2 && d.back() != '9') {
            // a last digit 9 is not bumped (it would carry): no power of 2, from 2^-1074 to 2^1023, needs it
            d.back()++;
            if (reads_back(d)) {
                digits = d;
            }
        }
    }
    while (digits.size() > 1 && digits.back() == '0') {
        digits.pop_back();
    }

    // fixed notation for 1e-4 <= |val| < 1e16, else d.ddde+XX
    const int n     = static_cast<int>(digits.size());
    const int point = exp10 + 1; // number of digits before the decimal point
    std::string out = std::signbit(val) ? "-" : "";
    if (point > -4 && point <= 16) {
        if (point <= 0) {
            out += "0." + std::string(-point, '0') + digits;
        } else if (point >= n) {
            out += digits + std::string(point - n, '0') + ".0";
        } else {
            out += digits.substr(0, point) + "." + digits.substr(point);
        }
    } else {
        char buf[16];
        snprintf(buf, sizeof(buf), "e%c%02d", exp10 < 0 ? '-' : '+', std::abs(exp10));
        out += digits.substr(0, 1) + (n > 1 ? "." + digits.substr(1) : "") + buf;
    }
    return out;
}

// a float as json.dumps writes it: nan and inf as NaN and Infinity, which are not valid JSON
static std::string float_json(double val) {
    if (std::isnan(val)) {
        return "NaN";
    }
    if (std::isinf(val)) {
        return val < 0 ? "-Infinity" : "Infinity";
    }
    return float_repr(val);
}

// recursively convert value to JSON string
// TODO: avoid circular references
static void value_to_json_internal(std::ostringstream & oss, const value & val, int curr_lvl, int indent, const std::string_view item_sep, const std::string_view key_sep, bool sort_keys) {
    auto indent_str = [indent, curr_lvl]() -> std::string {
        return (indent > 0) ? std::string(curr_lvl * indent, ' ') : "";
    };
    auto newline = [indent]() -> std::string {
        return (indent >= 0) ? "\n" : "";
    };

    if (is_val<value_none>(val) || val->is_undefined()) {
        oss << "null";
    } else if (is_val<value_bool>(val)) {
        oss << (val->as_bool() ? "true" : "false");
    } else if (is_val<value_int>(val)) {
        oss << val->as_int();
    } else if (is_val<value_float>(val)) {
        oss << float_json(val->as_float());
    } else if (is_val<value_string>(val)) {
        oss << "\"";
        for (char c : val->as_string().str()) {
            switch (c) {
                case '"': oss << "\\\""; break;
                case '\\': oss << "\\\\"; break;
                case '\b': oss << "\\b"; break;
                case '\f': oss << "\\f"; break;
                case '\n': oss << "\\n"; break;
                case '\r': oss << "\\r"; break;
                case '\t': oss << "\\t"; break;
                default:
                    if (static_cast<unsigned char>(c) < 0x20) {
                        char buf[7];
                        snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned char>(c));
                        oss << buf;
                    } else {
                        oss << c;
                    }
            }
        }
        oss << "\"";
    } else if ((is_val<value_array>(val) || is_val<value_object>(val)) && curr_lvl >= JINJA_RECURSIVE_LIMIT) {
        throw std::runtime_error("value is nested more than " + std::to_string(JINJA_RECURSIVE_LIMIT) + " levels deep");
    } else if (is_val<value_array>(val)) {
        const auto & arr = val->as_array();
        oss << "[";
        if (!arr.empty()) {
            oss << newline();
            for (size_t i = 0; i < arr.size(); ++i) {
                oss << indent_str() << (indent > 0 ? std::string(indent, ' ') : "");
                value_to_json_internal(oss, arr[i], curr_lvl + 1, indent, item_sep, key_sep, sort_keys);
                if (i < arr.size() - 1) {
                    oss << item_sep;
                }
                oss << newline();
            }
            oss << indent_str();
        }
        oss << "]";
    } else if (is_val<value_object>(val)) {
        const auto & obj = val->as_ordered_object(); // IMPORTANT: need to keep exact order
        std::vector<std::pair<std::string, value>> items;
        items.reserve(obj.size());
        for (const auto & pair : obj) {
            items.emplace_back(is_val<value_float>(pair.first) ? float_json(pair.first->as_float()) : pair.first->as_string().str(), pair.second);
        }
        if (sort_keys) {
            // same order as python json.dumps(sort_keys=True): utf-8 byte order is code point order
            std::stable_sort(items.begin(), items.end(), [](const auto & a, const auto & b) { return a.first < b.first; });
        }
        oss << "{";
        if (!items.empty()) {
            oss << newline();
            size_t i = 0;
            for (const auto & [key, item] : items) {
                oss << indent_str() << (indent > 0 ? std::string(indent, ' ') : "");
                value_to_json_internal(oss, mk_val<value_string>(key), curr_lvl + 1, indent, item_sep, key_sep, sort_keys);
                oss << key_sep;
                value_to_json_internal(oss, item, curr_lvl + 1, indent, item_sep, key_sep, sort_keys);
                if (i < items.size() - 1) {
                    oss << item_sep;
                }
                oss << newline();
                ++i;
            }
            oss << indent_str();
        }
        oss << "}";
    } else {
        oss << "null";
    }
}

std::string value_to_json(const value & val, int indent, const std::string_view item_sep, const std::string_view key_sep, bool sort_keys) {
    std::ostringstream oss;
    value_to_json_internal(oss, val, 0, indent, item_sep, key_sep, sort_keys);
    JJ_DEBUG("value_to_json: result=%s", oss.str().c_str());
    return oss.str();
}

// TODO: avoid circular references
std::string value_to_string_repr(const value & val) {
    if (is_val<value_string>(val)) {
        const std::string val_str = val->as_string().str();

        if (val_str.find('\'') != std::string::npos) {
            return value_to_json(val);
        } else {
            return "'" + val_str + "'";
        }
    } else {
        return val->as_repr();
    }
}

// stats utility
void value_t::stats_t::mark_used(const value & val, bool deep, int depth) {
    val->stats.used = true;
    if (deep && (is_val<value_array>(val) || is_val<value_object>(val)) && depth >= JINJA_RECURSIVE_LIMIT) {
        throw std::runtime_error("value is nested more than " + std::to_string(JINJA_RECURSIVE_LIMIT) + " levels deep");
    }
    if (deep) {
        if (is_val<value_array>(val)) {
            for (auto & item : val->as_array()) {
                mark_used(item, deep, depth + 1);
            }
        } else if (is_val<value_object>(val)) {
            for (auto & pair : val->as_ordered_object()) {
                mark_used(pair.first, deep, depth + 1);
                mark_used(pair.second, deep, depth + 1);
            }
        }
    }
}

} // namespace jinja
