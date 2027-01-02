#include <string>
#include <iostream>
#include <random>
#include <cstdlib>
#include <future>
#include <array>
#include <cstdint>
#include <fstream>
#include <iterator>

#include "chat-tts-norm.h"
#include "json.h"
#include "subproc.h"

#include "jinja/runtime.h"
#include "jinja/parser.h"
#include "jinja/lexer.h"
#include "jinja/utils.h"
#include "jinja/caps.h"

#include "testing.h"

using json = common_json;

static void test_template(testing & t, const std::string & name, const std::string & tmpl, const json & vars, const std::string & expect, bool tts_norm = false);
static void test_template_error(testing & t, const std::string & name, const std::string & tmpl, const std::string & expect, bool tts_norm = false);
static void test_template_error_json(testing & t, const std::string & name, const std::string & tmpl, const json & vars, const std::string & expect);

static void test_whitespace_control(testing & t);
static void test_conditionals(testing & t);
static void test_loops(testing & t);
static void test_expressions(testing & t);
static void test_set_statement(testing & t);
static void test_filters(testing & t);
static void test_literals(testing & t);
static void test_hexadecimal_escapes(testing & t);
static void test_comments(testing & t);
static void test_macros(testing & t);
static void test_namespace(testing & t);
static void test_tests(testing & t);
static void test_string_methods(testing & t);
static void test_array_methods(testing & t);
static void test_object_methods(testing & t);
static void test_hasher(testing & t);
static void test_uint64_int_consistency(testing & t);
static void test_stats(testing & t);
static void test_caps(testing & t);
static void test_string_parts(testing & t);
static void test_fuzzing(testing & t);
static void test_tts_norm_patterns(testing & t);
static void test_tts_dict(testing & t);
static void test_tts_template_zonos3(testing & t);
static void test_tts_template_music3(testing & t);
static void test_tts_template_phonon(testing & t);

static void test_shared_render(testing & t);

static bool g_python_mode = false;

// dictionaries given to tts_dict() in tests
static std::shared_ptr<const common_tts_dicts> test_tts_dicts() {
    static const auto dicts = std::make_shared<const common_tts_dicts>(common_tts_dicts{
        {"lex", {
            {"", "Zed", "big", "hello", "list", "null", "read", "w1", "w2", "zoo", "\xc3\xa9t\xc3\xa9", "\xe6\x97\xa5"},
            {"\"empty\"", "\"z3d\"", "123456789012345678901234567890", "\"h@loU\"", "[1,2,null]", "null",
             "{\"DEFAULT\":\"rid\",\"VBD\":\"rEd\"}", "{\"a\":1.5,\"b\":-2}", "{\"a\":0.25}", "\"zu\"", "\"ete\"", "\"ni\""},
        }},
        {"other", {{"hello"}, {"\"bonjour\""}}},
        {"empty", {}},
        // values that must be rejected: nested deeper than the engine allows, and not JSON
        {"bad", {{"deep", "json"}, {std::string(200, '[') + std::string(200, ']'), "{not json"}}},
    });
    return dicts;
}

int main(int argc, char *argv[]) {
    testing t(std::cout);
    t.verbose = true;

    // usage: test-jinja [-py] [filter_regex]
    //  -py : enable python mode (use python jinja2 for rendering expected output)
    //        only use this for cross-checking, not for correctness
    //        note: the implementation of this flag is basic, only intented to be used by maintainers

    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];
        if (arg == "-py") {
            g_python_mode = true;
        } else {
            t.set_filter(arg);
        }
    }

    t.test("whitespace control", test_whitespace_control);
    t.test("conditionals", test_conditionals);
    t.test("loops", test_loops);
    t.test("expressions", test_expressions);
    t.test("set statement", test_set_statement);
    t.test("filters", test_filters);
    t.test("literals", test_literals);
    t.test("hexadecimal escapes", test_hexadecimal_escapes);
    t.test("comments", test_comments);
    t.test("macros", test_macros);
    t.test("namespace", test_namespace);
    t.test("tests", test_tests);
    t.test("string methods", test_string_methods);
    t.test("array methods", test_array_methods);
    t.test("object methods", test_object_methods);
    t.test("tts norm patterns", test_tts_norm_patterns);
    t.test("tts dict", test_tts_dict);
    t.test("tts template zonos3", test_tts_template_zonos3);
    t.test("tts template music3", test_tts_template_music3);
    t.test("tts template phonon", test_tts_template_phonon);
    if (!g_python_mode) {
        t.test("shared render", test_shared_render);
        t.test("hasher", test_hasher);
        t.test("uint64 int consistency", test_uint64_int_consistency);
        t.test("stats", test_stats);
        t.test("caps", test_caps);
        t.test("string parts", test_string_parts);
        t.test("fuzzing", test_fuzzing);
    }

    return t.summary();
}

static void test_shared_render(testing & t) {
    t.test("shared AST with stats and input marking", [](testing & t) {
        const std::string source = "{% macro emit(x) %}{{ x }}{% endmacro %}{% for i in range(2) %}{{ emit(prefix) }}{{ i }}{% endfor %}{% filter upper %}{{ body }}{% endfilter %}|{{ 'literal' is string }}|{{ obj.value }}";
        const auto program = jinja::parse_from_tokens(jinja::lexer().tokenize(source));
        std::vector<std::future<bool>> workers;
        for (int worker = 0; worker < 8; ++worker) {
            workers.push_back(std::async(std::launch::async, [&, worker] {
                const auto prefix = "p" + std::to_string(worker);
                for (int i = 0; i < 25; ++i) {
                    jinja::context ctx(source);
                    ctx.is_get_stats = i % 2 != 0;
                    const json input = {
                        { "prefix", prefix },
                        { "body", "hi" },
                        { "obj", { { "value", "V" } } }
                    };
                    jinja::global_from_json(ctx, input, true);
                    const auto result = jinja::runtime::gather_string_parts(jinja::runtime(ctx).execute(program));
                    if (result->as_string().str() != prefix + "0" + prefix + "1HI|True|V") {
                        return false;
                    }
                    if (ctx.get_val("obj")->at("value")->stats.used != ctx.is_get_stats) {
                        return false;
                    }
                    if (result->val_str.parts.empty() || !result->val_str.parts.front().is_input() ||
                        !result->val_str.parts.back().is_input()) {
                        return false;
                    }
                }
                return true;
            }));
        }
        for (auto & worker : workers) {
            t.assert_true("request-local state", worker.get());
        }
    });

}

static void test_whitespace_control(testing & t) {
    test_template(t, "trim_blocks removes newline after tag",
        "{% if true %}\n"
        "hello\n"
        "{% endif %}\n",
        json::object(),
        "hello\n"
    );

    test_template(t, "lstrip_blocks removes leading whitespace",
        "    {% if true %}\n"
        "    hello\n"
        "    {% endif %}\n",
        json::object(),
        "    hello\n"
    );

    test_template(t, "for loop with trim_blocks",
        "{% for i in items %}\n"
        "{{ i }}\n"
        "{% endfor %}\n",
        {{"items", json::array({1, 2, 3})}},
        "1\n2\n3\n"
    );

    test_template(t, "explicit strip both",
        "  {%- if true -%}  \n"
        "hello\n"
        "  {%- endif -%}  \n",
        json::object(),
        "hello"
    );

    test_template(t, "expression whitespace control",
        "  {{- 'hello' -}}  \n",
        json::object(),
        "hello"
    );

    test_template(t, "inline block no newline",
        "{% if true %}yes{% endif %}",
        json::object(),
        "yes"
    );
}

static void test_conditionals(testing & t) {
    test_template(t, "if true",
        "{% if cond %}yes{% endif %}",
        {{"cond", true}},
        "yes"
    );

    test_template(t, "if false",
        "{% if cond %}yes{% endif %}",
        {{"cond", false}},
        ""
    );

    test_template(t, "if else",
        "{% if cond %}yes{% else %}no{% endif %}",
        {{"cond", false}},
        "no"
    );

    test_template(t, "if elif else",
        "{% if a %}A{% elif b %}B{% else %}C{% endif %}",
        {{"a", false}, {"b", true}},
        "B"
    );

    test_template(t, "nested if",
        "{% if outer %}{% if inner %}both{% endif %}{% endif %}",
        {{"outer", true}, {"inner", true}},
        "both"
    );

    test_template(t, "comparison operators",
        "{% if x > 5 %}big{% endif %}",
        {{"x", 10}},
        "big"
    );

    test_template(t, "chained comparison",
        "{{ 1 <= x <= 100 }},{{ 1 <= y <= 100 }},{{ 1 < 2 < 3 < 2 }},{{ 1 == 1 != 2 }},{{ 'a' in 'apple' == 'apple' }}",
        {{"x", 42}, {"y", 500}},
        "True,False,False,True,True"
    );

    test_template(t, "chained comparison short circuit",
        "{{ 2 < 1 < y }}",
        json::object(),
        "False"
    );

    test_template(t, "object comparison",
        "{% if {0: 1, none: 2, 1.0: 3, '0': 4, true: 5} == {false: 1, none: 2, 1: 5, '0': 4} %}equal{% endif %}",
        json::object(),
        "equal"
    );

    test_template(t, "array comparison",
        "{% if [0, 1.0, false] == [false, 1, 0.0] %}equal{% endif %}",
        json::object(),
        "equal"
    );

    test_template(t, "logical and",
        "{% if a and b %}both{% endif %}",
        {{"a", true}, {"b", true}},
        "both"
    );

    test_template(t, "logical or",
        "{% if a or b %}either{% endif %}",
        {{"a", false}, {"b", true}},
        "either"
    );

    test_template(t, "logical not",
        "{% if not a %}negated{% endif %}",
        {{"a", false}},
        "negated"
    );

    test_template(t, "in operator (element in array)",
        "{% if 'x' in items %}found{% endif %}",
        {{"items", json::array({"x", "y"})}},
        "found"
    );

    test_template(t, "in operator (substring)",
        "{% if 'bc' in 'abcd' %}found{% endif %}",
        json::object(),
        "found"
    );

    test_template(t, "in operator (object key)",
        "{% if 'key' in obj %}found{% endif %}",
        {{"obj", {{"key", 1}, {"other", 2}}}},
        "found"
    );

    test_template(t, "is defined",
        "{% if x is defined %}yes{% else %}no{% endif %}",
        {{"x", 1}},
        "yes"
    );

    test_template(t, "is not defined",
        "{% if y is not defined %}yes{% else %}no{% endif %}",
        json::object(),
        "yes"
    );

    test_template(t, "is undefined falsy",
        "{{ 'yes' if not y else 'no' }}",
        json::object(),
        "yes"
    );

    test_template(t, "is undefined attribute falsy",
        "{{ 'yes' if not y.x else 'no' }}",
        {{"y", true}},
        "yes"
    );

    test_template(t, "is undefined key falsy",
        "{{ 'yes' if not y['x'] else 'no' }}",
        {{"y", json::array({nullptr})}},
        "yes"
    );

    test_template(t, "is empty array falsy",
        "{{ 'yes' if not y else 'no' }}",
        {{"y", json::array()}},
        "yes"
    );

    test_template(t, "is empty object falsy",
        "{{ 'yes' if not y else 'no' }}",
        {{"y", json::object()}},
        "yes"
    );

    test_template(t, "is empty string falsy",
        "{{ 'yes' if not y else 'no' }}",
        {{"y", ""}},
        "yes"
    );

    test_template(t, "is 0 falsy",
        "{{ 'yes' if not y else 'no' }}",
        {{"y", 0}},
        "yes"
    );

    test_template(t, "is 0.0 falsy",
        "{{ 'yes' if not y else 'no' }}",
        {{"y", 0.0}},
        "yes"
    );

    test_template(t, "is non-empty array truthy",
        "{{ 'yes' if y else 'no' }}",
        {{"y", json::array({""})}},
        "yes"
    );

    test_template(t, "is non-empty object truthy",
        "{{ 'yes' if y else 'no' }}",
        {{"y", json::array({"x", false})}},
        "yes"
    );

    test_template(t, "is non-empty string truthy",
        "{{ 'yes' if y else 'no' }}",
        {{"y", "0"}},
        "yes"
    );

    test_template(t, "is 1 truthy",
        "{{ 'yes' if y else 'no' }}",
        {{"y", 1}},
        "yes"
    );

    test_template(t, "is 1.0 truthy",
        "{{ 'yes' if y else 'no' }}",
        {{"y", 1.0}},
        "yes"
    );

    // a missing 'items' key falls back to the dict's items() function, which is truthy
    test_template(t, "function is truthy",
        "{{ 'yes' if p['items'] else 'no' }}",
        {{"p", {{"type", "array"}}}},
        "yes"
    );

    test_template(t, "subscript on a function is undefined",
        "{% if p['items'] %}{{ p['items']['type'] is defined }}{% endif %}",
        {{"p", {{"type", "array"}}}},
        "False"
    );
}

static void test_loops(testing & t) {
    test_template(t, "simple for",
        "{% for i in items %}{{ i }}{% endfor %}",
        {{"items", json::array({1, 2, 3})}},
        "123"
    );

    test_template(t, "loop.index",
        "{% for i in items %}{{ loop.index }}{% endfor %}",
        {{"items", json::array({"a", "b", "c"})}},
        "123"
    );

    test_template(t, "loop.index0",
        "{% for i in items %}{{ loop.index0 }}{% endfor %}",
        {{"items", json::array({"a", "b", "c"})}},
        "012"
    );

    test_template(t, "loop.first and loop.last",
        "{% for i in items %}{% if loop.first %}[{% endif %}{{ i }}{% if loop.last %}]{% endif %}{% endfor %}",
        {{"items", json::array({1, 2, 3})}},
        "[123]"
    );

    test_template(t, "loop.length",
        "{% for i in items %}{{ loop.length }}{% endfor %}",
        {{"items", json::array({"a", "b"})}},
        "22"
    );

    test_template(t, "for over string",
        "{% for c in 'abc' %}{{ c }}{% endfor %}",
        json::object(),
        "abc"
    );

    test_template(t, "for over string with loop metadata",
        "{% for c in 'abc' %}{{ loop.index }}{{ loop.length }}{% endfor %}",
        json::object(),
        "132333"
    );

    test_template(t, "for over empty string",
        "{% for c in '' %}{{ c }}{% else %}empty{% endfor %}",
        json::object(),
        "empty"
    );

    test_template(t, "for over multipart string",
        "{% for c in a + 'bc' %}{{ c }}{% endfor %}",
        {{"a", "a"}},
        "abc"
    );

    test_template(t, "for over string: loop.length and loop.last",
        "{% for c in 'abcd' %}{{ loop.length }}{% if loop.last %}!{% endif %}{% endfor %}",
        json::object(),
        "4444!"
    );

    test_template(t, "for over string: loop.first and revindex",
        "{% for c in 'abc' %}{{ loop.first }}{{ loop.revindex }}{% endfor %}",
        json::object(),
        "True3False2False1"
    );

    test_template(t, "for over multibyte string iterates characters",
        "{% for c in s %}{{ c }}{{ loop.index }}/{{ loop.length }} {% endfor %}",
        {{"s", "aé中😀"}},
        "a1/4 é2/4 中3/4 😀4/4 "
    );

    test_template(t, "for over string: nested loops",
        "{% for a in 'ab' %}{% for b in '12' %}{{ a }}{{ b }}{{ loop.index }}{% endfor %}{% endfor %}",
        json::object(),
        "a11a22b11b22"
    );

    test_template(t, "for over string with filter recomputes length",
        "{% for c in 'abc' if c != 'b' %}{{ c }}{{ loop.length }}{% endfor %}",
        json::object(),
        "a2c2"
    );

    test_template(t, "for over array with prev/nextitem",
        "{% for i in items %}{% if loop.previtem is defined and i > loop.previtem %}>{% endif %}{{ i }}{% if loop.nextitem is defined and loop.nextitem > i %}>{% endif %}|{% endfor %}",
        {{"items", json::array({1, 2, 3, 3})}},
        "1>|>2>|>3|3|"
    );

    test_template(t, "for over array with changed",
        "{% for i in items %}{% if loop.changed(i) %}{{ i }}{% endif %}{% endfor %}",
        {{"items", json::array({1, 2, 3, 3})}},
        "123"
    );

    test_template(t, "for over array with changed (multiple calls)",
        "{% for i in items %}{% if loop.changed(i) %}{{ i }}{% endif %}{% if loop.changed(2) %}{{ i }}{% endif %}{% endfor %}",
        {{"items", json::array({1, 2, 3, 3})}},
        "113333"
    );

    test_template(t, "for over array with changed (nested)",
        "{% for i in items %}{% if loop.changed(i) %}{{ i }}{% endif %}{% for i in items %}{% if loop.changed(i) %}{{ i }}{% endif %}{% endfor %}{% endfor %}",
        {{"items", json::array({1, 2, 3, 3})}},
        "112321233123123"
    );

    test_template(t, "for over array with changed (no args)",
        "{% for i in items %}{% if loop.changed() %}{{ i }}{% endif %}{% endfor %}",
        {{"items", json::array({1, 2, 3})}},
        "1"
    );

    test_template(t, "for over array with changed (multiple args)",
        "{% for i in items %}{% if loop.changed(loop.previtem|string, i) %}{{ i }}{% endif %}{% endfor %}",
        {{"items", json::array({1, 2, 3, 3, 3})}},
        "1233"
    );

    test_template(t, "for over array with changed (mixed args)",
        "{% for i in items %}{% if loop.changed() %}{{ i }}{% endif %}{% if loop.changed(i) %}{{ i }}{% endif %}{% endfor %}",
        {{"items", json::array({1, 2, 3, 3})}},
        "11223333"
    );

    test_template(t, "for over array with changed outside scope",
        "{% set ns = namespace() %}{% for i in items %}{% if not loop.changed(i) %}{% set ns.l = loop %}{% endif %}{% endfor %}{{ ns.l.changed(3) }}{{ ns.l.changed(4) }}{{ ns.l.changed(4) }}",
        {{"items", json::array({1, 2, 3, 3})}},
        "FalseTrueFalse"
    );

    test_template(t, "for over dict items",
        "{% for k, v in data.items() %}{{ k }}={{ v }} {% endfor %}",
        {{"data", {{"x", 1}, {"y", 2}}}},
        "x=1 y=2 "
    );

    test_template(t, "for else empty",
        "{% for i in items %}{{ i }}{% else %}empty{% endfor %}",
        {{"items", json::array()}},
        "empty"
    );

    test_template(t, "for undefined empty",
        "{% for i in items %}{{ i }}{% else %}empty{% endfor %}",
        json::object(),
        "empty"
    );

    test_template(t, "nested for",
        "{% for i in a %}{% for j in b %}{{ i }}{{ j }}{% endfor %}{% endfor %}",
        {{"a", json::array({1, 2})}, {"b", json::array({"x", "y"})}},
        "1x1y2x2y"
    );

    test_template(t, "loop assignments do not persist between iterations",
        "{% for i in [1, 2] %}{% if i == 1 %}{% set x = 7 %}{% endif %}{{ x is defined }};{% endfor %}",
        json::object(),
        "True;False;"
    );

    test_template(t, "loop assignments shadow outer variables",
        "{% set x = 9 %}{% for i in [1, 2] %}{% if i == 1 %}{% set x = 7 %}{% endif %}{{ x }};{% endfor %}{{ x }}",
        json::object(),
        "7;9;9"
    );

    test_template(t, "nested loop assignments do not persist between iterations",
        "{% for i in [1, 2] %}{% for j in [1, 2] %}{% if j == 1 %}{% set x = i %}{% endif %}{{ x is defined }};{% endfor %}{% endfor %}",
        json::object(),
        "True;False;True;False;"
    );

    test_template(t, "reasoning is local to each message",
        "{% for m in messages %}{% if m.reasoning_content is string %}{% set reasoning_content = m.reasoning_content %}{% elif '</think>' in m.content %}{% set reasoning_content = m.content.split('</think>')[0].split('<think>')[-1] %}{% endif %}[{{ reasoning_content is defined }}:{{ reasoning_content if reasoning_content is defined else '' }}]{% endfor %}",
        {{"messages", json::array({
            {{"reasoning_content", "first"}, {"content", "answer"}},
            {{"content", "answer"}},
            {{"reasoning_content", nullptr}, {"content", "answer"}},
            {{"reasoning_content", 1}, {"content", "answer"}},
            {{"reasoning_content", ""}, {"content", "answer"}},
            {{"content", "<think>embedded</think>answer"}},
            {{"content", "answer"}}
        })}},
        "[True:first][False:][False:][False:][True:][True:embedded][False:]"
    );

    test_template(t, "for with range",
        "{% for i in range(3) %}{{ i }}{% endfor %}",
        json::object(),
        "012"
    );
}

static void test_expressions(testing & t) {
    test_template(t, "simple variable",
        "{{ x }}",
        {{"x", 42}},
        "42"
    );

    test_template(t, "none in object",
        "{{ x in {'low': 1, 'high': 2} }}",
        {{"x", nullptr}},
        "False"
    );

    test_template(t, "none not in object",
        "{{ x not in {'low': 1, 'high': 2} }}",
        {{"x", nullptr}},
        "True"
    );

    test_template(t, "none in array",
        "{{ x in [1, none, 3] }}",
        {{"x", nullptr}},
        "True"
    );

    test_template(t, "array in array",
        "{{ x in ['number', 'integer'] }}|{{ x not in ['number', 'integer'] }}|{{ [1] in [[1], [2]] }}",
        {{"x", json::array({"string", "null"})}},
        "False|True|True"
    );

    test_template(t, "dot notation",
        "{{ user.name }}",
        {{"user", {{"name", "Bob"}}}},
        "Bob"
    );

    test_template(t, "dot notation (integer property)",
        "{{ {10: 'Bob'}.10 }}",
        json::object(),
        "Bob"
    );

    test_template(t, "dot notation (array index)",
        "{{ user.10 }}",
        {{"user", json::array({"a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k"})}},
        "k"
    );

    test_template(t, "dot notation (nested index)",
        "{{ user.1.0 }}",
        {{"user", json::array({
            json::array({"a", "b"}),
            json::array({"c", "d"})
        })}},
        "c"
    );

    test_template(t, "negative float (not dot notation)",
        "{{ -1.0 }}",
        json::object(),
        "-1.0"
    );

    test_template(t, "bracket notation",
        "{{ user['name'] }}",
        {{"user", {{"name", "Bob"}}}},
        "Bob"
    );

    test_template(t, "empty computed member defaults to undefined",
        "{{ a[]|default('fallback') }}",
        {{"a", {{"name", "Bob"}}}},
        "fallback"
    );

    test_template(t, "empty computed member is undefined",
        "{{ a[] is undefined }}",
        {{"a", {{"name", "Bob"}}}},
        "True"
    );

    test_template(t, "undefined computed member is undefined",
        "{{ a[undefined] is undefined }}",
        {{"a", {{"name", "Bob"}}}},
        "True"
    );

    test_template(t, "array access",
        "{{ items[1] }}",
        {{"items", json::array({"a", "b", "c"})}},
        "b"
    );

    test_template(t, "array negative access",
        "{{ items[-1] }}",
        {{"items", json::array({"a", "b", "c"})}},
        "c"
    );

    test_template(t, "array index boundaries",
        "{% for items in arrays %}{% for i in indices %}{{ items[i] | default('_') }}|{% endfor %};{% endfor %}",
        {{"arrays", json::array({json::array({"a", "b", "c"}), json::array()})},
         {"indices", json::array({INT64_MIN, -4, -3, -1, 0, 2, 3, INT64_MAX})}},
        "_|_|a|c|a|c|_|_|;_|_|_|_|_|_|_|_|;"
    );

    test_template(t, "array bool access",
        "{{ items[true] }}",
        {{"items", json::array({"a", "b", "c"})}},
        "b"
    );

    test_template(t, "array non-index access",
        "{{ items[1.0] is undefined }}",
        {{"items", json::array({"a", "b", "c"})}},
        "True"
    );

    test_template(t, "array slice",
        "{{ items[1:-1]|string }}",
        {{"items", json::array({"a", "b", "c"})}},
        "['b']"
    );

    test_template(t, "array slice negative variable",
        "{{ items[:-n]|string }}",
        {{"items", json::array({"a", "b", "c"})}, {"n", 1}},
        "['a', 'b']"
    );

    test_template(t, "array slice negative variable indent",
        "{{ indent[:-indent_factor] }}",
        {{"indent", "    "}, {"indent_factor", 2}},
        "  "
    );

    test_template(t, "unary minus variable",
        "{{ -n }}",
        {{"n", 3}},
        "-3"
    );

    test_template(t, "unary plus variable",
        "{{ +n }}",
        {{"n", -3}},
        "-3"
    );

    test_template(t, "unary plus float",
        "{{ +x }}",
        {{"x", -1.5}},
        "-1.5"
    );

    // Unary binds tighter than filter: -n|abs == (-n)|abs, not -(n|abs)
    test_template(t, "unary minus then abs filter",
        "{{ -n|abs }}",
        {{"n", -3}},
        "3"
    );

    test_template(t, "unary minus then number test",
        "{{ -n is number }}",
        {{"n", 3}},
        "True"
    );

    test_template(t, "array slice step",
        "{{ items[::2]|string }}",
        {{"items", json::array({"a", "b", "c"})}},
        "['a', 'c']"
    );

    test_template(t, "tuple slice",
        "{{ ('a', 'b', 'c')[::-1]|string }}",
        json::object(),
        "('c', 'b', 'a')"
    );

    test_template(t, "multipart string comparison and access",
        "{% set left = a + 'bc' %}{% set right = 'ab' + c %}{{ left == right }}|"
        "{{ left[0] }}{{ left[1] }}{{ left[2] }}|{{ right[1:3] }}|"
        "{{ left[3] is undefined }}|{{ empty[0] is undefined }}",
        {{"a", "a"}, {"c", "c"}, {"empty", ""}},
        "True|abc|bc|True|True"
    );

    test_template(t, "string slice negative step",
        "{{ 'abcdef'[::-2] }}",
        json::object(),
        "fdb"
    );

    test_template(t, "string slice negative start and step",
        "{{ 'abcdef'[-1:1:-1] }}",
        json::object(),
        "fedc"
    );

    test_template(t, "string index negative",
        "{{ 'abc'[-1] }}{{ 'abc'[-2] }}{{ 'abc'[-3] }}",
        json::object(),
        "cba"
    );

    test_template(t, "string index negative out of range",
        "{{ 'abc'[-4] is undefined }}{{ 'abc'[3] is undefined }}",
        json::object(),
        "TrueTrue"
    );

    test_template(t, "string index negative on multipart string",
        "{% set s = a + 'bc' %}{{ s[-1] }}{{ s[-3] }}",
        {{"a", "a"}},
        "ca"
    );

    test_template(t, "string index on multibyte string",
        "{{ s[1] }}{{ s[2] }}{{ s[-1] }}{{ s[-4] }}{{ s[4] is undefined }}{{ s[-5] is undefined }}",
        {{"s", "aé中😀"}},
        "é中😀aTrueTrue"
    );

    test_template(t, "string index across parts of a multibyte string",
        "{% set s = a + '中b' %}{{ s[0] }}|{{ s[1] }}|{{ s[2] }}|{{ s[:2] }}|{{ s|length }}",
        {{"a", "é"}},
        "é|中|b|é中|3"
    );

    test_template(t, "string slice on multibyte string",
        "{{ s[:2] }}|{{ s[1:3] }}|{{ s[-2:] }}|{{ s[::-1] }}|{{ s[::2] }}|{{ s[:100] }}|{{ s[9:] }}",
        {{"s", "aé中😀"}},
        "aé|é中|中😀|😀中éa|a中|aé中😀|"
    );

    test_template(t, "string length counts characters",
        "{{ s|length }}{{ s|count }}{{ ''|length }}{{ s[s|length - 1] }}{{ s[:s|length - 1] }}",
        {{"s", "aé中😀"}},
        "440😀aé中"
    );

    test_template(t, "string slice negative start, stop and step",
        "{{ 'abcdef'[-1:-5:-1] }}",
        json::object(),
        "fedc"
    );

    test_template(t, "string slice negative step to -1",
        "{{ 'abcdef'[:-1:-1] }}|{{ 'abcdef'[3:-1:-1] }}|{{ 'abcdef'[1:-1:-1] }}|"
        "{{ 'abcdef'[-1:-1:-1] }}|{{ 'abcdef'[0:-1:-1] }}",
        json::object(),
        "||||"
    );

    test_template(t, "string slice negative step bounds",
        "{{ 'abcdef'[5:0:-1] }}|{{ 'abcdef'[5:-1:-1] }}|{{ 'abcdef'[5:-7:-1] }}|{{ ''[:-1:-1] }}|{{ 'a'[:-1:-1] }}",
        json::object(),
        "fedcb||fedcba||"
    );

    test_template(t, "array slice negative step to -1",
        "{{ [1, 2, 3][:-1:-1]|string }}|{{ [1, 2, 3][1:-1:-1]|string }}|"
        "{{ [1, 2, 3][0:-1:-1]|string }}|{{ [1, 2, 3][::-1]|string }}",
        json::object(),
        "[]|[]|[]|[3, 2, 1]"
    );

    test_template(t, "tuple slice negative step to -1",
        "{{ ('a', 'b', 'c')[:-1:-1]|string }}|{{ ('a', 'b', 'c')[1:-1:-1]|string }}",
        json::object(),
        "()|()"
    );

    test_template(t, "slice with none bounds",
        "{{ 'abcdef'[none:2] }}|{{ 'abcdef'[1:none] }}|{{ 'abcdef'[none:none:-1] }}|"
        "{{ 'abcdef'[::none] }}|{{ [1, 2, 3][none:-1:-1]|string }}",
        json::object(),
        "ab|bcdef|fedcba|abcdef|[]"
    );

    test_template(t, "slice with out-of-bounds and large step",
        "{{ 'abcdef'[-1:-10:-2] }}|{{ 'abcdef'[10:2:-1] }}|{{ 'abcdef'[-10:10:1] }}|"
        "{{ 'abcdef'[::100] }}|{{ 'abcdef'[::-100] }}|{{ ''[::-1] }}|"
        "{{ 'abcdef'[true:3] }}|{{ 'abcdef'[false:true] }}",
        json::object(),
        "fdb|fed|abcdef|a|f||bc|a"
    );

    test_template_error(t, "slice zero step",
        "{{ 'abcdef'[::0] }}",
        "slice step cannot be zero"
    );

    test_template_error(t, "slice undefined bound",
        "{{ 'abcdef'[undefined:2] }}",
        "slice indices must be integers or None"
    );

    test_template_error(t, "slice undefined stop",
        "{{ 'abcdef'[1:undefined] }}",
        "slice indices must be integers or None"
    );

    test_template_error(t, "slice undefined step",
        "{{ 'abcdef'[::undefined] }}",
        "slice indices must be integers or None"
    );

    // for whatever reason these are just silently ignored in Jinja2

    //test_template_error(t, "slice float bound",
    //    "{{ 'abcdef'[1.5:2] }}",
    //    "slice indices must be integers or None"
    //);

    //test_template_error(t, "slice float stop",
    //    "{{ 'abcdef'[1:2.5] }}",
    //    "slice indices must be integers or None"
    //);

    //test_template_error(t, "slice float step",
    //    "{{ 'abcdef'[::1.5] }}",
    //    "slice indices must be integers or None"
    //);

    if (!g_python_mode) {
        test_template(t, "slice builtin direct calls",
            "{{ 'abcdef'.slice(3) }}|{{ 'abcdef'|slice(1, 3) }}|{{ 'abcdef'.slice(none, none, -1) }}|"
            "{{ [1, 2, 3].slice(2)|string }}|{{ [1, 2, 3]|slice(1, 3)|string }}|"
            "{{ [1, 2, 3].slice(none, -1, -1)|string }}",
            json::object(),
            "abc|bc|fedcba|[1, 2]|[2, 3]|[]"
        );
    }

    test_template_error(t, "slice rejects keyword arguments",
        "{{ 'abcdef'.slice(stop=2) }}",
        "unexpected keyword argument 'stop'"
    );

    test_template_error(t, "slice filter rejects keyword step",
        "{{ 'abcdef'|slice(1, step=2) }}",
        "unexpected keyword argument 'step'"
    );

    test_template_error(t, "slice missing arguments",
        "{{ 'abcdef'.slice() }}",
        "expected between 2 and 4 arguments"
    );

    test_template(t, "arithmetic",
        "{{ (a + b) * c }}",
        {{"a", 2}, {"b", 3}, {"c", 4}},
        "20"
    );

    test_template(t, "floor division",
        "{{ 7 // 2 }},{{ -7 // 2 }},{{ 7 // -2 }},{{ 7.5 // 2 }},{{ a // b }}",
        {{"a", 10}, {"b", 3}},
        "3,-4,-4,3.0,3"
    );

    test_template(t, "modulo",
        "{{ 7 % 3 }},{{ a % 3 }},{{ 7 % b }},{{ a % b }},{{ (a // 2) * 2 + a % 2 }},{{ 9007199254740993 % 2 }}",
        {{"a", -7}, {"b", -3}},
        "1,2,-2,-1,-7,1"
    );

    test_template(t, "float modulo",
        "{{ 7.5 % 2 }},{{ c % 2 }},{{ 7.5 % b }},{{ c % 3 }},{{ 6.0 % b }}",
        {{"b", -2}, {"c", -7.5}},
        "1.5,0.5,-0.5,1.5,-0.0"
    );

    test_template(t, "string comparison",
        "{{ 'b' > 'a' }},{{ 'VBD' > 'VB' }},{{ 'a' <= 'a' }},{{ 'Z' < 'a' }},{{ 'ab' >= 'b' }}",
        json::object(),
        "True,True,True,True,False"
    );

    test_template(t, "unary minus after keyword",
        "{{ 1 if false else -1 }},{{ not -1 }},{{ x and -2 }},{{ -3 if x }}",
        {{"x", true}},
        "-1,False,-2,-3"
    );

    test_template(t, "unary minus after elif",
        "{% if false %}a{% elif -1 < 0 %}b{% endif %}",
        json::object(),
        "b"
    );

    test_template(t, "unary and binary sign",
        "{{ -x }},{{ - 1 }},{{ --x }},{{ 1 - -x }},{{ 1 -1 }},{{ x -1 }},{{ [x, -1][-1] }},{{ +x }},{{ -x|abs }}",
        {{"x", 3}},
        "-3,-1,3,4,0,2,-1,3,3"
    );

    test_template(t, "binary minus after keyword attribute",
        "{{ a.else - 1 }}",
        {{"a", {{"else", 3}}}},
        "2"
    );

    test_template(t, "string concat ~",
        "{{ 'hello' ~ ' ' ~ 'world' }}",
        json::object(),
        "hello world"
    );

    test_template(t, "string repetition",
        "{{ 'ab' * 3 }}",
        json::object(),
        "ababab"
    );

    test_template(t, "reversed string repetition",
        "{{ 3 * 'ab' }}",
        json::object(),
        "ababab"
    );

    test_template(t, "ternary",
        "{{ 'yes' if cond else 'no' }}",
        {{"cond", true}},
        "yes"
    );

    test_template(t, "nested parentheses",
        "{{ " + std::string(30, '(') + "1" + std::string(30, ')') + " }}",
        json::object(),
        "1"
    );

    test_template_error(t, "too deeply nested parentheses",
        "{{ " + std::string(1000, '(') + "1" + std::string(1000, ')') + " }}",
        "template is nested more than 128 levels deep"
    );

    test_template_error(t, "undefined hint: missing object key (attr)",
        "{% set m = {'a': 1} %}{{ m.missing_key() }}",
        "Callee is not a function: got Undefined (hint: 'missing_key')"
    );

    test_template_error(t, "undefined hint: missing object key (subscript)",
        "{% set m = {'a': 1} %}{{ m['missing_key']() }}",
        "Callee is not a function: got Undefined (hint: 'missing_key')"
    );

    test_template_error(t, "undefined hint: unknown array attribute",
        "{% set a = [1] %}{{ a.missing_key() }}",
        "Callee is not a function: got Undefined (hint: 'missing_key')"
    );

    test_template_error(t, "undefined hint: unknown string attribute",
        "{% set s = 'x' %}{{ s.missing_key() }}",
        "Callee is not a function: got Undefined (hint: 'missing_key')"
    );

    test_template_error(t, "undefined hint: unknown int attribute",
        "{% set n = 1 %}{{ n.missing_key() }}",
        "Callee is not a function: got Undefined (hint: 'missing_key')"
    );
}

static void test_set_statement(testing & t) {
    test_template(t, "simple set",
        "{% set x = 5 %}{{ x }}",
        json::object(),
        "5"
    );

    test_template(t, "set with expression",
        "{% set x = a + b %}{{ x }}",
        {{"a", 10}, {"b", 20}},
        "30"
    );

    test_template(t, "set list",
        "{% set items = [1, 2, 3] %}{{ items|length }}",
        json::object(),
        "3"
    );

    test_template(t, "set dict",
        "{% set d = {'a': 1} %}{{ d.a }}",
        json::object(),
        "1"
    );

    test_template(t, "set dict with mixed type keys",
        "{% set d = {0: 1, none: 2, 1.0: 3, '0': 4, (0, 0): 5, false: 6, 1: 7} %}{{ d[(0, 0)] + d[0] + d[none] + d['0'] + d[false] + d[1.0] + d[1] }}",
        json::object(),
        "37"
    );

    test_template(t, "print dict with mixed type keys",
        "{% set d = {0: 1, none: 2, 1.0: 3, '0': 4, (0, 0): 5, true: 6} %}{{ d|string }}",
        json::object(),
        "{0: 1, None: 2, 1.0: 6, '0': 4, (0, 0): 5}"
    );

    test_template(t, "print array with mixed types",
        "{% set d = [0, none, 1.0, '0', true, (0, 0)] %}{{ d|string }}",
        json::object(),
        "[0, None, 1.0, '0', True, (0, 0)]"
    );

    test_template(t, "object member assignment with mixed key types",
        "{% set d = namespace() %}{% set d.a = 123 %}{{ d['a'] == 123 }}",
        json::object(),
        "True"
    );

    test_template(t, "tuple unpacking",
        "{% set t = (1, 2, 3) %}{% set a, b, c = t %}{{ a + b + c }}",
        json::object(),
        "6"
    );
}

static void test_filters(testing & t) {
    for (const std::string filter : {"upper", "lower", "title", "capitalize"}) {
        for (const std::string input : {"'hello'", "missing"}) {
            test_template_error(t, filter + " rejects unknown keyword on " + input,
                "{{ " + input + "|" + filter + "(attribute='name') }}",
                "unexpected keyword argument 'attribute'"
            );
            test_template_error(t, filter + " rejects extra positional argument on " + input,
                "{{ " + input + "|" + filter + "('extra') }}",
                "expected between 1 and 1 arguments, got 2"
            );
        }
    }

    test_template_error(t, "string method rejects unknown keyword",
        "{{ 'hello'.upper(attribute='name') }}",
        "unexpected keyword argument 'attribute'"
    );

    test_template(t, "upper",
        "{{ 'hello'|upper }}",
        json::object(),
        "HELLO"
    );

    test_template(t, "lower",
        "{{ 'HELLO'|lower }}",
        json::object(),
        "hello"
    );

    test_template(t, "upper array",
        "{{ items|upper }}",
        {{"items", json::array({"hello", "world"})}},
        "['HELLO', 'WORLD']"
    );

    test_template(t, "upper dict",
        "{{ items|upper }}",
        {{"items", {{"hello", "world"}}}},
        "{'HELLO': 'WORLD'}"
    );

    test_template(t, "capitalize",
        "{{ 'heLlo World'|capitalize }}",
        json::object(),
        "Hello world"
    );

    test_template(t, "capitalize across concatenated string parts",
        "{{ ('heL' ~ 'lo Wo' ~ 'rld')|capitalize }}|{{ ('' ~ 'hELLO')|capitalize }}|{{ ('a' ~ 'b' ~ 'c').capitalize() }}",
        json::object(),
        "Hello world|Hello|Abc"
    );

    test_template(t, "title",
        "{{ 'hello world'|title }}",
        json::object(),
        "Hello World"
    );

    test_template(t, "title across concatenated string parts",
        "{{ ('hel' ~ 'lo wo' ~ 'rld')|title }}|{{ ('hello ' ~ 'world')|title }}|{{ ('a' ~ 'b' ~ 'c').title() }}",
        json::object(),
        "Hello World|Hello World|Abc"
    );

    test_template(t, "trim",
        "{{ '  \r\n\thello\t\n\r  '|trim }}",
        json::object(),
        "hello"
    );

    test_template(t, "trim chars",
        "{{ 'xyxhelloxyx'|trim('xy') }}",
        json::object(),
        "hello"
    );

    test_template(t, "trim chars keyword",
        "{{ 'xyxhelloxyx'|trim(chars='xy') }}|{{ missing|trim(chars='xy') }}",
        json::object(),
        "hello|"
    );

    for (const std::string input : {"'hello'", "missing"}) {
        test_template_error(t, "trim rejects unknown keyword on " + input,
            "{{ " + input + "|trim(attribute='name') }}",
            "unexpected keyword argument 'attribute'"
        );
        test_template_error(t, "trim rejects extra positional argument on " + input,
            "{{ " + input + "|trim('x', 'y') }}",
            "expected between 1 and 2 arguments, got 3"
        );
    }

    test_template(t, "trim and strip unicode whitespace",
        "[{{ s|trim }}]|[{{ s.strip() }}]|[{{ s.lstrip() }}]|[{{ s.rstrip() }}]",
        {{"s", "\u3000\u00a0hello\u2003\u202f"}},
        "[hello]|[hello]|[hello\u2003\u202f]|[\u3000\u00a0hello]"
    );

    test_template(t, "trim and strip multibyte custom chars",
        "[{{ t|trim(c) }}]|[{{ t.strip(c) }}]|[{{ u|trim(c) }}]",
        {{"t", "\u3001hi\u3002"}, {"u", "\u3000\u3001hi\u3000"}, {"c", "\u3000"}},
        "[\u3001hi\u3002]|[\u3001hi\u3002]|[\u3001hi]"
    );

    test_template(t, "trim and strip with none",
        "[{{ s|trim(none) }}]|[{{ s|trim(chars=none) }}]|[{{ s.strip(none) }}]|[{{ s.lstrip(none) }}]|[{{ s.rstrip(none) }}]",
        {{"s", "\u3000hello\u00a0"}},
        "[hello]|[hello]|[hello]|[hello\u00a0]|[\u3000hello]"
    );

    test_template_error(t, "strip rejects non-string non-none chars",
        "{{ 'hello'.strip(123) }}",
        "strip() argument must be None or str"
    );

    test_template(t, "length string",
        "{{ 'hello'|length }}",
        json::object(),
        "5"
    );

    test_template(t, "replace",
        "{{ 'hello world'|replace('world', 'jinja') }}",
        json::object(),
        "hello jinja"
    );

    test_template(t, "replace count 0 is a no-op",
        "{{ 'hello world'|replace('world', 'llama', 0) }}",
        json::object(),
        "hello world"
    );

    test_template(t, "replace count 0 with empty old",
        "{{ 'abc'|replace('', '-', 0) }}",
        json::object(),
        "abc"
    );

    test_template(t, "replace count negative replaces all",
        "{{ 'banana'|replace('a', 'X', -1) }}",
        json::object(),
        "bXnXnX"
    );

    test_template(t, "replace with count",
        "{{ 'banana'|replace('a', 'X', 2) }}",
        json::object(),
        "bXnXna"
    );

    test_template(t, "replace count larger than matches",
        "{{ 'banana'|replace('a', 'X', 10) }}",
        json::object(),
        "bXnXnX"
    );

    test_template(t, "replace with count does not rescan the replacement",
        "{{ 'aaa'|replace('a', 'aa', 2) }}",
        json::object(),
        "aaaaa"
    );

    test_template(t, "replace with count and empty old",
        "{{ 'abc'|replace('', '-', 2) }}",
        json::object(),
        "-a-bc"
    );

    test_template(t, "replace count larger than length with empty old",
        "{{ 'abc'|replace('', '-', 10) }}",
        json::object(),
        "-a-b-c-"
    );

    test_template(t, "length (count alias) list",
        "{{ items|count }}",
        {{"items", json::array({1, 2, 3})}},
        "3"
    );

    test_template(t, "first",
        "{{ items|first }}",
        {{"items", json::array({10, 20, 30})}},
        "10"
    );

    test_template(t, "last",
        "{{ items|last }}",
        {{"items", json::array({10, 20, 30})}},
        "30"
    );

    test_template(t, "reverse",
        "{% for i in items|reverse %}{{ i }}{% endfor %}",
        {{"items", json::array({1, 2, 3})}},
        "321"
    );

    test_template(t, "unique",
        "{{ items|unique|join(',') }}",
        {{"items", json::array({3, 1, 3, 2, 1})}},
        "3,1,2"
    );

    test_template(t, "unique case insensitive default",
        "{{ items|unique|join(',') }}",
        {{"items", json::array({"a", "A", "b", "B", "a"})}},
        "a,b"
    );

    test_template(t, "unique case sensitive",
        "{{ items|unique(case_sensitive=true)|join(',') }}",
        {{"items", json::array({"a", "A", "b", "B", "a"})}},
        "a,A,b,B"
    );

    test_template(t, "unique case sensitive positional",
        "{{ items|unique(true)|list|length }}",
        {{"items", json::array({"a", "A", "a"})}},
        "2"
    );

    test_template(t, "unique with attribute",
        "{{ items|unique(attribute='id')|join(attribute='v') }}",
        {{"items", json::array({
            json({{"id", "x"}, {"v", 1}}),
            json({{"id", "y"}, {"v", 2}}),
            json({{"id", "x"}, {"v", 3}}),
        })}},
        "12"
    );

    test_template(t, "unique with attribute case insensitive",
        "{{ items|unique(attribute='id')|join(attribute='v') }}",
        {{"items", json::array({
            json({{"id", "x"}, {"v", 1}}),
            json({{"id", "X"}, {"v", 2}}),
            json({{"id", "y"}, {"v", 3}}),
        })}},
        "13"
    );

    test_template(t, "unique with attribute case sensitive",
        "{{ items|unique(case_sensitive=true, attribute='id')|join(attribute='v') }}",
        {{"items", json::array({
            json({{"id", "x"}, {"v", 1}}),
            json({{"id", "X"}, {"v", 2}}),
            json({{"id", "x"}, {"v", 3}}),
        })}},
        "12"
    );

    test_template(t, "unique mixed types",
        "{{ items|unique|list|length }}",
        {{"items", json::array({1, 1.0, 2, "a", "a"})}},
        "3"
    );

    test_template(t, "unique empty",
        "{{ items|unique|list|length }}",
        {{"items", json::array()}},
        "0"
    );

    test_template(t, "unique length comparison",
        "{{ (items|unique(case_sensitive=true)|list|length) != (items|length) }}",
        {{"items", json::array({"call_1", "call_2", "call_1"})}},
        "True"
    );

    test_template(t, "sort",
        "{% for i in items|sort %}{{ i }}{% endfor %}",
        {{"items", json::array({3, 1, 2})}},
        "123"
    );

    test_template(t, "sort reverse",
        "{% for i in items|sort(true) %}{{ i }}{% endfor %}",
        {{"items", json::array({3, 1, 2})}},
        "321"
    );

    test_template(t, "sort case insensitive default",
        "{{ items|sort|join(',') }}",
        {{"items", json::array({"b", "A", "a", "B"})}},
        "A,a,b,B"
    );

    test_template(t, "sort case insensitive preserves order on tie",
        "{{ items|sort|join(',') }}",
        {{"items", json::array({"a", "A"})}},
        "a,A"
    );

    test_template(t, "sort case insensitive reverse",
        "{{ items|sort(reverse=true)|join(',') }}",
        {{"items", json::array({"a", "A", "b", "B"})}},
        "b,B,a,A"
    );

    test_template(t, "sort case sensitive",
        "{{ items|sort(case_sensitive=true)|join(',') }}",
        {{"items", json::array({"b", "A", "a", "B"})}},
        "A,B,a,b"
    );

    test_template(t, "sort case sensitive positional",
        "{{ items|sort(false, true)|join(',') }}",
        {{"items", json::array({"b", "A", "a", "B"})}},
        "A,B,a,b"
    );

    test_template(t, "sort with attribute",
        "{{ items|sort(attribute='name')|join(attribute='age') }}",
        {{"items", json::array({
            json({{"name", "c"}, {"age", 3}}),
            json({{"name", "a"}, {"age", 1}}),
            json({{"name", "b"}, {"age", 2}}),
        })}},
        "123"
    );

    test_template(t, "sort with multiple attributes",
        "{{ items|sort(attribute='g,name')|join(attribute='name') }}",
        {{"items", json::array({
            json({{"name", "q"}, {"g", "m"}}),
            json({{"name", "r"}, {"g", "k"}}),
            json({{"name", "p"}, {"g", "m"}}),
        })}},
        "rpq"
    );

    test_template(t, "sort with multiple attributes reverse",
        "{{ items|sort(attribute='g,name', reverse=true)|join(attribute='name') }}",
        {{"items", json::array({
            json({{"name", "p"}, {"g", "m"}}),
            json({{"name", "r"}, {"g", "k"}}),
            json({{"name", "q"}, {"g", "m"}}),
        })}},
        "qpr"
    );

    test_template(t, "sort with multiple dotted attributes",
        "{{ items|sort(attribute='f.g,f.name')|join(attribute='f.name') }}",
        {{"items", json::array({
            json({{"f", {{"name", "r"}, {"g", 2}}}}),
            json({{"f", {{"name", "q"}, {"g", 2}}}}),
            json({{"f", {{"name", "s"}, {"g", 1}}}}),
        })}},
        "sqr"
    );

    test_template(t, "sort with multiple attributes case insensitive",
        "{{ items|sort(attribute='g,name')|join(attribute='name') }}",
        {{"items", json::array({
            json({{"name", "b"}, {"g", "M"}}),
            json({{"name", "a"}, {"g", "m"}}),
            json({{"name", "C"}, {"g", "m"}}),
        })}},
        "abC"
    );

    test_template(t, "sort with multiple attributes case sensitive",
        "{{ items|sort(attribute='g,name', case_sensitive=true)|join(attribute='name') }}",
        {{"items", json::array({
            json({{"name", "b"}, {"g", "M"}}),
            json({{"name", "a"}, {"g", "m"}}),
            json({{"name", "C"}, {"g", "m"}}),
        })}},
        "bCa"
    );

    // g is not equal, so name must not be used
    test_template(t, "sort with multiple attributes not equal",
        "{{ items|sort(attribute='g,name')|join(attribute='name') }}",
        {{"items", json::array({
            json({{"name", "b"}, {"g", json::array({2})}}),
            json({{"name", "a"}, {"g", json::array({3})}}),
        })}},
        "ba"
    );

    test_template(t, "sort with numeric attribute",
        "{{ items|sort(attribute=0)|join(attribute=1) }}",
        {{"items", json::array({
            json::array({3, "z"}),
            json::array({1, "x"}),
            json::array({2, "y"}),
        })}},
        "xyz"
    );

    test_template(t, "sort with numeric-like attribute",
        "{{ items|sort(attribute='01')|join(attribute=1) }}",
        {{"items", json::array({
            json::array({1, "z"}),
            json::array({2, "x"}),
            json::array({3, "y"}),
        })}},
        "xyz"
    );

    test_template(t, "sort with attribute=none",
        "{{ [3, 1, 2]|sort(attribute=none)|join(',') }}|{{ [3, 1, 2]|sort(false, false, none)|join(',') }}|"
        "{{ ['b', 'A', 'a']|sort(reverse=true, attribute=none)|join(',') }}|"
        "{{ ['b', 'A', 'a']|sort(case_sensitive=true, attribute=none)|join(',') }}",
        json::object(),
        "1,2,3|1,2,3|b,A,a|A,a,b"
    );

    test_template(t, "unique with attribute=none",
        "{{ [2, 1, 2]|unique(attribute=none)|join(',') }}|{{ [2, 1, 2]|unique(false, none)|join(',') }}|"
        "{{ ['a', 'A', 'b']|unique(attribute=none)|join(',') }}|"
        "{{ ['a', 'A', 'b']|unique(case_sensitive=true, attribute=none)|join(',') }}",
        json::object(),
        "2,1|2,1|a,b|a,A,b"
    );

    test_template(t, "join with attribute=none",
        "{{ [1, 2, 3]|join(',', attribute=none) }}|{{ [1, 2, 3]|join(',', none) }}",
        json::object(),
        "1,2,3|1,2,3"
    );

    test_template(t, "join",
        "{{ items|join(', ') }}",
        {{"items", json::array({"a", "b", "c"})}},
        "a, b, c"
    );

    test_template(t, "join default separator",
        "{{ items|join }}",
        {{"items", json::array({"x", "y", "z"})}},
        "xyz"
    );

    test_template(t, "join items of all types",
        "{{ ['a', 1, 1.5, true, false, none, [1, 'x'], (1, 'x'), {'k': 1}, missing, 'b']|join(' | ') }}",
        json::object(),
        "a | 1 | 1.5 | True | False | None | [1, 'x'] | (1, 'x') | {'k': 1} |  | b"
    );

    test_template(t, "abs",
        "{{ -5|abs }}",
        json::object(),
        "5"
    );

    test_template(t, "int from string",
        "{{ '42'|int }}",
        json::object(),
        "42"
    );

    test_template(t, "int from string with default",
        "{{ ''|int(1) }}",
        json::object(),
        "1"
    );

    test_template(t, "int from string with non-integer defaults",
        "{{ 'abc'|int('fallback') }} {{ 'abc'|int(default=none) is none }} {{ 'ff'|int('fallback', 16) }}",
        json::object(),
        "fallback True 255"
    );

    test_template(t, "int preserves the default type on conversion failure",
        "{{ 'abc'|int(2.75) }} {{ 'abc'|int(false) is sameas false }}",
        json::object(),
        "2.75 True"
    );

    test_template(t, "int distinguishes an undefined default from an omitted default",
        "{{ 'abc'|int(default=missing) is undefined }} {{ 'abc'|int(base=2) }}",
        json::object(),
        "True 0"
    );

    test_template(t, "int from string with base",
        "{{ '11'|int(base=2) }}",
        json::object(),
        "3"
    );

    test_template(t, "int from string beyond 32 bits",
        "{{ '3000000000'|int }} {{ '-3000000000'|int }} {{ '1733500000000'|int }}",
        json::object(),
        "3000000000 -3000000000 1733500000000"
    );

    test_template(t, "int from string with trailing garbage",
        "{{ '12abc'|int }} {{ '12abc'|int(7) }} {{ '1 2'|int(7) }}",
        json::object(),
        "0 7 7"
    );

    test_template(t, "int from string with surrounding whitespace and sign",
        "{{ ' 42 '|int }} {{ '+5'|int }} {{ '-0'|int }}",
        json::object(),
        "42 5 0"
    );

    test_template(t, "int from string with hex base",
        "{{ 'ff'|int(base=16) }} {{ '0xff'|int(base=16) }} {{ '0xff'|int(base=0) }} {{ 'ffffffffff'|int(base=16) }}",
        json::object(),
        "255 255 255 1099511627775"
    );

    test_template(t, "int from float string",
        "{{ '42.9'|int }} {{ '-42.9'|int }} {{ '1e3'|int }} {{ '1.5e2'|int }} {{ '10000000000.0'|int }}",
        json::object(),
        "42 -42 1000 150 10000000000"
    );

    test_template(t, "int from string that is not a number",
        "{{ 'nan'|int(5) }} {{ 'inf'|int(5) }} {{ '1e400'|int(5) }} {{ '0x10'|int(5) }} {{ '.'|int(5) }}",
        json::object(),
        "5 5 5 5 5"
    );

    test_template(t, "int from string with base 0 and leading zero",
        "{{ '010'|int(base=0) }} {{ '077'|int(base=0) }} {{ '00'|int(base=0) }} {{ '0'|int(base=0) }} {{ '-010'|int(base=0) }}",
        json::object(),
        "10 77 0 0 -10"
    );

    test_template(t, "int from string with base 0 prefixes",
        "{{ '0o17'|int(base=0) }} {{ '0b11'|int(base=0) }} {{ '0x10'|int(base=0) }} {{ '0o17'|int(base=8) }} {{ '0b11'|int(base=2) }}",
        json::object(),
        "15 3 16 15 3"
    );

    test_template(t, "int from string with sign or space after base prefix",
        "{{ '0o-17'|int(5, base=0) }} {{ '0o 17'|int(5, base=0) }} {{ '0b+11'|int(5, base=0) }} "
        "{{ '0x-1f'|int(5, base=0) }} {{ '0x 1f'|int(5, base=0) }} {{ '0x+1f'|int(5, base=0) }} "
        "{{ '-0x1f'|int(5, base=0) }}",
        json::object(),
        "5 5 5 5 5 5 -31"
    );

    test_template(t, "int from float string at int64 min",
        "{{ '-9223372036854775808.0'|int(5) }} {{ '-9223372036854775809.0'|int(5) }}",
        json::object(),
        "-9223372036854775808 -9223372036854775808"
    );

    test_template(t, "int from string with leading unicode whitespace",
        "{{ '\u00A01'|int }} {{ '\u00A042\u00A0'|int }} {{ '\u00A0'|int(5) }}",
        json::object(),
        "1 42 5"
    );

    test_template(t, "float from string",
        "{{ '3.14'|float }}",
        json::object(),
        "3.14"
    );

    test_template(t, "float from string with trailing garbage",
        "{{ '1.5abc'|float }} {{ '12abc'|float(9.5) }} {{ '1 2'|float(9.5) }} {{ '1.5e'|float(9.5) }}",
        json::object(),
        "0.0 9.5 9.5 9.5"
    );

    test_template(t, "float from string with surrounding whitespace",
        "{{ ' 1.5 '|float }} {{ '\t1.5\n'|float }} {{ '\u00A01.5'|float }} {{ '1.5\u00A0'|float }}",
        json::object(),
        "1.5 1.5 1.5 1.5"
    );

    test_template(t, "float from hex float string",
        "{{ '0x1p3'|float(9.5) }} {{ '0x10'|float(9.5) }} {{ '0x1.8p3'|float(9.5) }}",
        json::object(),
        "9.5 9.5 9.5"
    );

    test_template(t, "float from string out of range",
        "{{ '1e400'|float }} {{ '-1e400'|float }} {{ '1e-400'|float(9.5) }} {{ '-1e-400'|float(9.5) }}",
        json::object(),
        "inf -inf 0.0 -0.0"
    );

    test_template(t, "float from inf and nan string",
        "{{ 'inf'|float }} {{ '-Infinity'|float }} {{ 'nan'|float }} "
        "{{ 'nan(1)'|float(9.5) }} {{ 'infinityx'|float(9.5) }}",
        json::object(),
        "inf -inf nan 9.5 9.5"
    );

    test_template(t, "float from invalid string with non-float default",
        "{{ 'abc'|float('x') }} {{ 'abc'|float(default='y') }} {{ 'abc'|float(9) }}",
        json::object(),
        "x y 9"
    );

    test_template(t, "default with value",
        "{{ x|default('fallback') }}",
        {{"x", "actual"}},
        "actual"
    );

    test_template(t, "default without value",
        "{{ y|default('fallback') }}",
        json::object(),
        "fallback"
    );

    test_template(t, "default with undefined fallback",
        "{{ x|default(y) is undefined }}{{ x|default is undefined }}",
        json::object(),
        "TrueFalse"
    );

    test_template(t, "default with keyword argument",
        "{{ y|default(default_value='fallback') }}",
        json::object(),
        "fallback"
    );

    test_template(t, "default without fallback",
        "[{{ y|default }}][{{ y|d }}]",
        json::object(),
        "[][]"
    );

    test_template(t, "default without fallback keeps value",
        "{{ x|default }} {{ n|default }}",
        {{"x", "actual"}, {"n", 0}},
        "actual 0"
    );

    test_template(t, "default (d alias) with falsy value",
        "{{ ''|d('fallback', true) }}",
        json::object(),
        "fallback"
    );

    test_template(t, "default on string with keyword arguments",
        "{{ ''|default(default_value='fallback', boolean=true) }}|{{ ''|default(boolean=true, default_value='fallback') }}|{{ 'actual'|default(default_value='fallback', boolean=true) }}|[{{ ''|default(boolean=true) }}]",
        json::object(),
        "fallback|fallback|actual|[]"
    );

    test_template(t, "default on string with undefined fallback",
        "{{ ''|default(y, true) is undefined }}",
        json::object(),
        "True"
    );

    test_template(t, "default via map with keyword arguments",
        "{{ ['a', '']|map('default', default_value='X', boolean=true)|join(',') }}",
        json::object(),
        "a,X"
    );

    test_template_error(t, "default rejects unexpected keyword argument",
        "{{ 'a'|default('fallback', bogus=true) }}",
        "unexpected keyword argument"
    );

    test_template(t, "tojson ensure_ascii=true",
        "{{ data|tojson(ensure_ascii=true) }}",
        {{"data", "\u2713"}},
        "\"\\u2713\""
    );

    test_template(t, "tojson ensure_ascii=true nested object",
        "{{ data|tojson(ensure_ascii=true) }}",
        {{"data", {
            {"text", "\u2713"},
            {"items", json::array({"é", {{"snowman", "☃"}}})}
        }}},
        "{\"text\": \"\\u2713\", \"items\": [\"\\u00e9\", {\"snowman\": \"\\u2603\"}]}"
    );

    test_template(t, "tojson ensure_ascii=true indent=2",
        "{{ data|tojson(ensure_ascii=true, indent=2) }}",
        {{"data", {
            {"text", "\u2713"},
            {"nested", {{"accent", "é"}}}
        }}},
        "{\n  \"text\": \"\\u2713\",\n  \"nested\": {\n    \"accent\": \"\\u00e9\"\n  }\n}"
    );

    test_template(t, "tojson ensure_ascii=true preserves existing escapes",
        "{{ data|tojson(ensure_ascii=true) }}",
        {{"data", {
            {"emoji", "😀"},
            {"line", "a\nb"}
        }}},
        "{\"emoji\": \"\\ud83d\\ude00\", \"line\": \"a\\nb\"}"
    );

    test_template(t, "tojson sort_keys=true",
        "{{ data|tojson(sort_keys=true) }}",
        {{"data", {{"b", 2}, {"a", 1}}}},
        "{\"a\": 1, \"b\": 2}"
    );

    test_template(t, "tojson sort_keys=true nested with separators",
        "{{ data|tojson(sort_keys=true, separators=(',',':')) }}",
        {{"data", {{"name", "f"}, {"args", {{"z", 1}, {"a", json::array({json{{"y", 2}, {"b", 3}}})}}}}}},
        "{\"args\":{\"a\":[{\"b\":3,\"y\":2}],\"z\":1},\"name\":\"f\"}"
    );

    test_template(t, "tojson",
        "{{ data|tojson }}",
        {{"data", {{"a", 1}, {"b", json::array({1, 2})}}}},
        "{\"a\": 1, \"b\": [1, 2]}"
    );

    test_template(t, "tojson indent=4",
        "{{ data|tojson(indent=4) }}",
        {{"data", {{"a", 1}, {"b", json::array({1, 2})}}}},
        "{\n    \"a\": 1,\n    \"b\": [\n        1,\n        2\n    ]\n}"
    );

    test_template(t, "tojson separators=(',',':')",
        "{{ data|tojson(separators=(',',':')) }}",
        {{"data", {{"a", 1}, {"b", json::array({1, 2})}}}},
        "{\"a\":1,\"b\":[1,2]}"
    );

    test_template(t, "tojson separators=(',',': ') indent=2",
        "{{ data|tojson(separators=(',',': '), indent=2) }}",
        {{"data", {{"a", 1}, {"b", json::array({1, 2})}}}},
        "{\n  \"a\": 1,\n  \"b\": [\n    1,\n    2\n  ]\n}"
    );

    test_template(t, "indent",
        "{{ data|indent(2) }}",
        {{ "data", "foo\nbar" }},
        "foo\n  bar"
    );

    test_template(t, "indent first only",
        "{{ data|indent(width=3,first=true) }}",
        {{ "data", "foo\nbar" }},
        "   foo\n   bar"
    );

    test_template(t, "indent blank lines and first line",
        "{{ data|indent(width=5,blank=true,first=true) }}",
        {{ "data", "foo\n\nbar" }},
        "     foo\n     \n     bar"
    );

    test_template(t, "indent with default width",
        "{{ data|indent() }}",
        {{ "data", "foo\nbar" }},
        "foo\n    bar"
    );

    test_template(t, "indent with no newline",
        "{{ data|indent }}",
        {{ "data", "foo" }},
        "foo"
    );

    test_template(t, "indent with trailing newline",
        "{{ data|indent(blank=true) }}",
        {{ "data", "foo\n" }},
        "foo\n    "
    );

    test_template(t, "indent with leading newline",
        "{{ data|indent(2) }}",
        {{ "data", "\nfoo" }},
        "\n  foo"
    );

    test_template(t, "indent with leading blank lines",
        "{{ data|indent(2) }}",
        {{ "data", "\n\nfoo\nbar" }},
        "\n\n  foo\n  bar"
    );

    test_template(t, "indent blank with leading blank lines",
        "{{ data|indent(2, blank=true) }}",
        {{ "data", "\n\nfoo" }},
        "\n  \n  foo"
    );

    test_template(t, "indent first with leading newline",
        "{{ data|indent(2, first=true) }}",
        {{ "data", "\nfoo" }},
        "  \n  foo"
    );

    test_template(t, "indent first and blank with leading blank lines",
        "{{ data|indent(2, first=true, blank=true) }}",
        {{ "data", "\n\nfoo" }},
        "  \n  \n  foo"
    );

    test_template(t, "indent with only newlines",
        "{{ data|indent(2) }}",
        {{ "data", "\n\n" }},
        "\n\n"
    );

    test_template(t, "indent blank with only newlines",
        "{{ data|indent(2, blank=true) }}",
        {{ "data", "\n\n" }},
        "\n  \n  "
    );

    test_template(t, "indent first with only newlines",
        "{{ data|indent(2, first=true) }}",
        {{ "data", "\n\n" }},
        "  \n\n"
    );

    test_template(t, "indent with string",
        "{{ data|indent(width='>>>>') }}",
        {{ "data", "foo\nbar" }},
        "foo\n>>>>bar"
    );

    test_template(t, "indent with zero and negative width",
        "{{ data|indent(0) }}|{{ data|indent(-1) }}|{{ data|indent(width=-5, first=true, blank=true) }}",
        {{ "data", "foo\n\nbar" }},
        "foo\n\nbar|foo\n\nbar|foo\n\nbar"
    );

    test_template(t, "chained filters",
        "{{ '  HELLO  '|trim|lower }}",
        json::object(),
        "hello"
    );

    test_template(t, "int filter on integer is identity",
        "{{ value|int }}",
        {{"value", 7}},
        "7"
    );

    test_template(t, "none to string",
        "{{ x|string }}",
        {{"x", nullptr}},
        "None"
    );

    test_template_error(t, "tojson of a list that contains itself",
        "{% set arr = [] %}{% set _ = arr.append(arr) %}{{ arr|tojson }}",
        "value is nested more than 128 levels deep"
    );
}

static void test_literals(testing & t) {
    test_template(t, "integer",
        "{{ 42 }}",
        json::object(),
        "42"
    );

    test_template(t, "float",
        "{{ 3.14 }}",
        json::object(),
        "3.14"
    );

    test_template(t, "string",
        "{{ 'hello' }}",
        json::object(),
        "hello"
    );

    test_template(t, "boolean true",
        "{{ true }}",
        json::object(),
        "True"
    );

    test_template(t, "boolean false",
        "{{ false }}",
        json::object(),
        "False"
    );

    test_template(t, "none",
        "{% if x is none %}null{% endif %}",
        {{"x", nullptr}},
        "null"
    );

    test_template(t, "list literal",
        "{% for i in [1, 2, 3] %}{{ i }}{% endfor %}",
        json::object(),
        "123"
    );

    test_template(t, "tuple literals and trailing commas",
        "{{ ()|string }}|{{ ()|length }}|{{ 'a' in () }}|{{ (1,)|string }}|{{ 'medium' in ('medium',) }}|{{ (1, 2,)|string }}",
        json::object(),
        "()|0|False|(1,)|True|(1, 2)"
    );

    test_template(t, "single-element tuple set and unpack",
        "{% set x = 1, %}{% set y = 1, 2, %}{% set (a,) = [42] %}{{ x|string }}|{{ y|string }}|{{ a }}|{% for (v,) in [[7], [8]] %}{{ v }}{% endfor %}",
        json::object(),
        "(1,)|(1, 2)|42|78"
    );

    test_template_error(t, "invalid lone comma tuple",
        "{{ (,) }}",
        "Unexpected token: ,"
    );

    test_template_error(t, "invalid double comma tuple",
        "{{ (1,,) }}",
        "Unexpected token: ,"
    );

    test_template_error(t, "empty expression block",
        "{{ }}",
        "Expected expression"
    );

    test_template(t, "dict literal",
        "{% set d = {'a': 1} %}{{ d.a }}",
        json::object(),
        "1"
    );

    test_template(t, "integer|abs",
        "{{ -42 | abs }}",
        json::object(),
        "42"
    );

    test_template(t, "integer|float",
        "{{ 42 | float }}",
        json::object(),
        "42.0"
    );

    test_template(t, "integer|tojson",
        "{{ 42 | tojson }}",
        json::object(),
        "42"
    );

    // gh-35803: unsigned 64-bit integers must not turn negative
    test_template(t, "uint64 integer",
        "{{ x }}|{{ x|tojson }}|{{ data|tojson }}",
        json::parse(R"({"x": 18446744073709551615, "data": {"maximum": 18446744073709551615}})"),
        "18446744073709551615|18446744073709551615|{\"maximum\": 18446744073709551615}"
    );

    test_template(t, "uint64 integer boundaries",
        "{{ neg }}|{{ zero }}|{{ max_int }}|{{ max_int_p1 }}|{{ max_uint }}|{{ data|tojson }}",
        json::parse(R"({"neg": -1, "zero": 0, "max_int": 9223372036854775807, "max_int_p1": 9223372036854775808, "max_uint": 18446744073709551615, "data": [-1, 0, 9223372036854775807, 9223372036854775808, 18446744073709551615]})"),
        "-1|0|9223372036854775807|9223372036854775808|18446744073709551615|[-1, 0, 9223372036854775807, 9223372036854775808, 18446744073709551615]"
    );

    test_template(t, "uint64 integer comparisons",
        "{{ u == -1 }}|{{ u != -1 }}|{{ u == -1.0 }}|{{ u == true }}|{{ u == false }}|{{ p == n }}|{{ p == nf }}|{{ p != n }}",
        json::parse(R"({"u": 18446744073709551615, "p": 9223372036854775808, "n": -9223372036854775808, "nf": -9223372036854775808.0})"),
        "False|True|False|False|False|False|False|True"
    );

    test_template(t, "uint64 integer ordering",
        "{{ p < q }}|{{ p <= q }}|{{ p > q }}|{{ p >= q }}|{{ q <= p }}|{{ q >= p }}|{{ p == q }}|{{ p != q }}|"
        "{{ a < b }}|{{ a <= b }}|{{ a > b }}|{{ a >= b }}|{{ a == b }}|{{ a != b }}",
        json::parse(R"({"p": 9223372036854775808, "q": 18446744073709551615, "a": 18446744073709551614, "b": 18446744073709551615})"),
        "True|True|False|False|False|True|False|True|True|True|False|False|False|True"
    );

    test_template(t, "uint64 integer ordering mixed",
        "{{ neg < p }}|{{ p > neg }}|{{ neg <= p }}|{{ p >= neg }}|{{ p > max_int }}|{{ max_int < p }}|"
        "{{ neg == p }}|{{ neg != p }}|{{ p == max_int }}|{{ p != max_int }}|"
        "{{ max_int < max_uint }}|{{ max_uint > max_int }}|{{ max_int == max_uint }}|{{ max_uint != max_int }}",
        json::parse(R"({"neg": -9223372036854775808, "max_int": 9223372036854775807, "p": 9223372036854775808, "max_uint": 18446744073709551615})"),
        "True|True|True|True|True|True|False|True|False|True|True|True|False|True"
    );

    test_template(t, "uint64 integer sort and unique",
        "{{ items|sort|join(',') }}|{{ items|sort(reverse=true)|join(',') }}|{{ items|unique|join(',') }}",
        json::parse(R"({"items": [-1, 18446744073709551615, 18446744073709551614, 0, 9223372036854775808, 9223372036854775807]})"),
        "-1,0,9223372036854775807,9223372036854775808,18446744073709551614,18446744073709551615|"
        "18446744073709551615,18446744073709551614,9223372036854775808,9223372036854775807,0,-1|"
        "-1,18446744073709551615,18446744073709551614,0,9223372036854775808,9223372036854775807"
    );

    {
        const json arith_vars = json::parse(R"({"p": 9223372036854775808, "max_uint": 18446744073709551615})");
        const std::string err = "Arithmetic on integers above INT64_MAX is not supported";
        test_template_error_json(t, "uint64 integer arithmetic add", "{{ max_uint + 1 }}", arith_vars, err);
        test_template_error_json(t, "uint64 integer arithmetic sub", "{{ p - 1 }}", arith_vars, err);
        test_template_error_json(t, "uint64 integer arithmetic mul", "{{ p * 2 }}", arith_vars, err);
        test_template_error_json(t, "uint64 integer arithmetic div", "{{ p / 2 }}", arith_vars, err);
        test_template_error_json(t, "uint64 integer arithmetic floordiv", "{{ max_uint // 2 }}", arith_vars, err);
        test_template_error_json(t, "uint64 integer arithmetic mod", "{{ max_uint % 2 }}", arith_vars, err);
        test_template_error_json(t, "uint64 integer arithmetic neg", "{{ -max_uint }}", arith_vars, "Unary - operator is not supported for integers above INT64_MAX");
    }

    test_template(t, "float|abs",
        "{{ -3.14 | abs }}",
        json::object(),
        "3.14"
    );

    test_template(t, "float|int",
        "{{ 3.14 | int }}",
        json::object(),
        "3"
    );

    test_template(t, "float|tojson",
        "{{ 3.14 | tojson }}",
        json::object(),
        "3.14"
    );

    // Python writes the shortest digits that read back as the same value
    test_template(t, "tojson floats",
        "{{ data|tojson }}",
        {{"data", json::array({0.1, 1.0, 100.0, 8.3, 123456789.0, 48.858844, 0.30000000000000004, -0.0, 5.960464477539063e-08})}},
        "[0.1, 1.0, 100.0, 8.3, 123456789.0, 48.858844, 0.30000000000000004, -0.0, 5.960464477539063e-08]"
    );

    test_template(t, "tojson floats, exponent",
        "{{ data|tojson }}",
        {{"data", json::array({1e15, 1e16, 0.0001, 0.00001, 1.5e10, -2.5e-7, 5e-324, 1.7976931348623157e308})}},
        "[1000000000000000.0, 1e+16, 0.0001, 1e-05, 15000000000.0, -2.5e-07, 5e-324, 1.7976931348623157e+308]"
    );

    test_template(t, "tojson floats, nested with indent=2",
        "{{ data|tojson(indent=2) }}",
        {{"data", {{"total", 20.0}, {"items", json::array({{{"price", 9.99}, {"qty", 2}}})}}}},
        "{\n  \"total\": 20.0,\n  \"items\": [\n    {\n      \"price\": 9.99,\n      \"qty\": 2\n    }\n  ]\n}"
    );

    test_template(t, "float|string",
        "{{ a|string }} {{ b|string }} {{ (b * 10)|string }}",
        {{"a", 1.0}, {"b", 1e308}},
        "1.0 1e+308 inf"
    );

    // {{ x }} and ~ write a float as Python's str() does, the same as |string
    test_template(t, "float output",
        "{{ a }} {{ b }} {{ c }} {{ d }} {{ e }} {{ f }} {{ 'x=' ~ b }} {{ [b, a]|string }} {{ [a, b]|join(',') }}",
        {{"a", 5e-07}, {"b", 40.6892494}, {"c", 0.30000000000000004}, {"d", 1e20}, {"e", 1.0}, {"f", -0.0}},
        "5e-07 40.6892494 0.30000000000000004 1e+20 1.0 -0.0 x=40.6892494 [40.6892494, 5e-07] 5e-07,40.6892494"
    );

    // json.dumps writes NaN and Infinity, str() writes nan and inf
    test_template(t, "nan and inf",
        "{{ [p|float, n|float, q|float]|tojson }} {{ {p|float: 1}|tojson }} {{ p|float|string }} {{ n|float|string }} {{ q|float|safe }}",
        {{"p", "inf"}, {"n", "-inf"}, {"q", "nan"}},
        "[Infinity, -Infinity, NaN] {\"Infinity\": 1} inf -inf nan"
    );

    test_template(t, "string|tojson",
        "{{ 'hello' | tojson }}",
        json::object(),
        "\"hello\""
    );

    test_template(t, "boolean|int",
        "{{ true | int }}",
        json::object(),
        "1"
    );

    test_template(t, "boolean|float",
        "{{ true | float }}",
        json::object(),
        "1.0"
    );

    test_template(t, "boolean|tojson",
        "{{ true | tojson }}",
        json::object(),
        "true"
    );
}

static void test_hexadecimal_escapes(testing & t) {
    test_template(t, "remove NUL from message content",
        R"({{ message.content | replace("\x00", "") }})",
        {{"message", {{"content", std::string("\0a\0b\0", 5)}}}},
        "ab"
    );

    test_template(t, "non-ASCII hex escape produces UTF-8",
        R"({{ '\xE9' }})",
        json::object(),
        "\xc3\xa9"
    );

    test_template(t, "consume exactly two hex digits",
        R"({{ '\x414' }})",
        json::object(),
        "A4"
    );

    test_template(t, "escaped backslashes remain literal",
        R"({{ '\\xE9' }})",
        json::object(),
        R"(\xE9)"
    );

    if (!g_python_mode) {
        const char * invalid_templates[] = {
            R"({{ '\x' }})",
            R"({{ '\x0' }})",
            R"({{ '\xG1' }})",
            R"({{ '\x1G' }})",
            R"({{ '\x)",
            R"({{ '\x0)",
        };
        for (const auto * tmpl : invalid_templates) {
            t.test("reject " + json(tmpl).dump(), [&](testing & t) {
                bool rejected = false;
                try {
                    jinja::lexer().tokenize(tmpl);
                } catch (const jinja::lexer_exception &) {
                    rejected = true;
                }
                t.assert_true("malformed hex escape must raise a lexer error", rejected);
            });
        }
    }
}

static void test_comments(testing & t) {
    test_template(t, "inline comment",
        "before{# comment #}after",
        json::object(),
        "beforeafter"
    );

    test_template(t, "comment ignores code",
        "{% set x = 1 %}{# {% set x = 999 %} #}{{ x }}",
        json::object(),
        "1"
    );
}

static void test_macros(testing & t) {
    test_template(t, "simple macro",
        "{% macro greet(name) %}Hello {{ name }}{% endmacro %}{{ greet('World') }}",
        json::object(),
        "Hello World"
    );

    test_template(t, "macro default arg",
        "{% macro greet(name='Guest') %}Hi {{ name }}{% endmacro %}{{ greet() }}",
        json::object(),
        "Hi Guest"
    );

    test_template(t, "macro kwargs input",
        "{% macro my_func(a, b=False) %}{% if b %}{{ a }}{% else %}nope{% endif %}{% endmacro %}{{ my_func(1, b=True) }}",
        json::object(),
        "1"
    );

    test_template(t, "macro with multiple args",
        "{% macro add(a, b, c=0) %}{{ a + b + c }}{% endmacro %}{{ add(1, 2) }},{{ add(1, 2, 3) }},{{ add(1, b=10) }},{{ add(1, 2, c=5) }}",
        json::object(),
        "3,6,11,8"
    );

    test_template(t, "macro with kwarg out-of-order input",
        "{% macro greet(first, last, greeting='Hello') %}{{ greeting }}, {{ first }} {{ last }}{% endmacro %}{{ greet(last='Smith', first='John') }},{{ greet(last='Doe', greeting='Hi', first='Jane') }}",
        json::object(),
        "Hello, John Smith,Hi, Jane Doe"
    );

    test_template(t, "macro with unpacked args",
        "{% macro add(a, b, c=0) %}{{ a + b + c }}{% endmacro %}{{ add(*[1, 2]) }},{{ add(1, **{'b': 2, 'c': 3}) }},{{ add(*xs, **kw) }}",
        {{"xs", json::array({1, 2})}, {"kw", {{"c", 5}}}},
        "3,6,8"
    );

    test_template(t, "filter with unpacked args",
        "{{ 'a-b' | replace(*['-', '+']) }}",
        json::object(),
        "a+b"
    );

    test_template(t, "caller saved and called after its scope ended",
        "{% set ns = namespace(f=none) %}"
        "{% macro keep() %}{% set ns.f = caller %}{% endmacro %}"
        "{% macro outer(p) %}{% call keep() %}[{{ p }}]{% endcall %}{% endmacro %}"
        "{{ outer('a') }}{{ outer('b') }}{{ ns.f() }}{{ ns.f() }}",
        json::object(),
        "[b][b]"
    );

    test_template(t, "macro with caller",
        "\
{%- macro nest_dict(o, i, ff='') %}\n\
  {{- caller(ff) }}\n\
  {%- for k, v in o|items %}\n\
    {{- i + k + ': ' }}\n\
    {%- if v is mapping %}\n\
      {{- '{' }}\n\
      {% call(f) nest_dict(v, i + '    ') %}\n\
        {{- 'fail' if ff is undefined }}\n\
      {%- endcall %}\n\
      {{- i + '}' }}\n\
    {% else %}\n\
      {{- v|string }}\n\
    {% endif %}\n\
  {%- endfor %}\n\
{%- endmacro %}\n\
{%- call(f) nest_dict({'root1': 1, 'root2': {'nest1': 1, 'nest2': {'nest3': 2}}}, '    ', 'Dict') %}\n\
  {{- 'fail' if ff is defined }}\n\
  {{- f + ' {' }}\n\
{% endcall %}\n\
{{- '}' }}",
        json::object(),
        "Dict {\n    root1: 1\n    root2: {\n        nest1: 1\n        nest2: {\n            nest3: 2\n        }\n    }\n}"
    );

    test_template(t, "macro recursion",
        "{% macro f(n) %}{% if n < 100 %}{{ f(n + 1) }}{% else %}{{ n }}{% endif %}{% endmacro %}{{ f(0) }}",
        json::object(),
        "100"
    );

    test_template_error(t, "endless macro recursion",
        "{% macro f(n) %}{{ f(n + 1) }}{% endmacro %}{{ f(0) }}",
        "macro calls are nested more than 128 levels deep"
    );

    test_template(t, "macro keyword argument skipping earlier default",
        "{% macro greet(a='hello', b='world') %}{{ a }} {{ b }}{% endmacro %}{{ greet(b='jinja') }}",
        json::object(),
        "hello jinja"
    );

    test_template(t, "macro mixed positional and keyword arguments skipping default",
        "{% macro f(a, b=1, c=2) %}{{ a }}-{{ b }}-{{ c }}{% endmacro %}{{ f(10, c=30) }}",
        json::object(),
        "10-1-30"
    );

    test_template(t, "call block keyword argument skipping earlier default",
        "{% macro m() %}{{ caller(b='z') }}{% endmacro %}{% call(a='x', b='y') m() %}{{ a }}-{{ b }}{% endcall %}",
        json::object(),
        "x-z"
    );

    test_template(t, "macro keyword argument missing earlier parameter binds undefined",
        "{% macro f(a, b) %}{{ 'undef' if a is undefined else a }}-{{ b }}{% endmacro %}{{ f(b=2) }}",
        json::object(),
        "undef-2"
    );
}

static void test_namespace(testing & t) {
    test_template(t, "namespace counter",
        "{% set ns = namespace(count=0) %}{% for i in range(3) %}{% set ns.count = ns.count + 1 %}{% endfor %}{{ ns.count }}",
        json::object(),
        "3"
    );

    test_template(t, "namespace attribute named like a dict method",
        "{% set ns = namespace(items=[]) %}{{ 'yes' if ns.items else 'no' }}{% set ns.items = ns.items + [1] %}{{ ns.items | length }}{{ 'yes' if ns.items else 'no' }}",
        json::object(),
        "no1yes"
    );

    test_template(t, "dict keeps its methods",
        "{% set d = dict(items=1) %}{% for k, v in d.items() %}{{ k }}={{ v }}{% endfor %}",
        json::object(),
        "items=1"
    );
}

static void test_tests(testing & t) {
    test_template(t, "is odd",
        "{% if 3 is odd %}yes{% endif %}",
        json::object(),
        "yes"
    );

    test_template(t, "is even",
        "{% if 4 is even %}yes{% endif %}",
        json::object(),
        "yes"
    );

    test_template(t, "is false",
        "{{ 'yes' if x is false }}",
        {{"x", false}},
        "yes"
    );

    test_template(t, "is true",
        "{{ 'yes' if x is true }}",
        {{"x", true}},
        "yes"
    );

    test_template(t, "string is false",
        "{{ 'yes' if x is false else 'no' }}",
        {{"x", ""}},
        "no"
    );

    test_template(t, "is divisibleby",
        "{{ 'yes' if x is divisibleby(2) }}",
        {{"x", 2}},
        "yes"
    );

    test_template(t, "is divisibleby -1 with INT64_MIN",
        "{{ x is divisibleby(-1) }}",
        {{"x", INT64_MIN}},
        "True"
    );

    test_template_error(t, "is divisibleby zero",
        "{{ 10 is divisibleby(0) }}",
        "divisibleby: division by zero"
    );

    test_template(t, "is eq",
        "{{ 'yes' if 3 is eq(3) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is not equalto",
        "{{ 'yes' if 3 is not equalto 4 }}",
        json::object(),
        "yes"
    );

    test_template(t, "is ge",
        "{{ 'yes' if 3 is ge(3) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is gt",
        "{{ 'yes' if 3 is gt 2 }}",
        json::object(),
        "yes"
    );

    test_template(t, "is greaterthan",
        "{{ 'yes' if 3 is greaterthan(2) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is le",
        "{{ x is le 2 }} {{ x is le(1) }} {{ 'a' is le 'b' }}",
        {{"x", 2}},
        "True False True"
    );

    test_template(t, "is lt",
        "{{ 'yes' if 2 is lt 3 }}",
        json::object(),
        "yes"
    );

    test_template(t, "is lessthan",
        "{{ 'yes' if 2 is lessthan(3) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is ne",
        "{{ 'yes' if 2 is ne(3) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is eq on none",
        "{{ 'yes' if none is eq(none) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is ne on none",
        "{{ 'yes' if none is ne(1) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is ne on undefined",
        "{{ 'yes' if x is ne(1) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is eq on array",
        "{{ 'yes' if x is eq([1, 2]) }}",
        {{"x", json::array({1, 2})}},
        "yes"
    );

    test_template(t, "is ne on array",
        "{{ 'yes' if x is ne([1]) }}",
        {{"x", json::array()}},
        "yes"
    );

    test_template(t, "is eq on object",
        "{{ 'yes' if x is eq({'a': 1}) }}",
        {{"x", {{"a", 1}}}},
        "yes"
    );

    test_template(t, "is ne on object",
        "{{ 'yes' if x is ne({'a': 1}) }}",
        {{"x", json::object()}},
        "yes"
    );

    test_template(t, "is ne matches is not eq",
        "{{ 'yes' if (x is ne(1)) == (x is not eq(1)) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is ne on boolean",
        "{{ 'yes' if x is ne(2) }}",
        {{"x", true}},
        "yes"
    );

    test_template(t, "is lt and gt",
        "{{ 'yes' if x is lt 3 and x is gt 1 }}",
        {{"x", 2}},
        "yes"
    );

    test_template(t, "is lower",
        "{{ 'yes' if 'lowercase' is lower }}",
        json::object(),
        "yes"
    );

    test_template(t, "is upper",
        "{{ 'yes' if 'UPPERCASE' is upper }}",
        json::object(),
        "yes"
    );

    test_template(t, "is sameas boolean",
        "{{ 'yes' if x is sameas(false) }}",
        {{"x", false}},
        "yes"
    );

    test_template(t, "is sameas integer",
        "{{ 'yes' if x is sameas(1) }}",
        {{"x", 1}},
        "yes"
    );

    test_template(t, "is sameas object",
        "{{ 'yes' if x is sameas(x) }}",
        {{"x", {{"y", false}}}},
        "yes"
    );

    test_template(t, "is sameas ref object",
        "{% set y = x.y %}{{ 'yes' if x.y is sameas(y) and x.y is not sameas(x.z) }}",
        {{"x", {{"y", {{"z", 1}}}, {"z", {{"z", 1}}}}}},
        "yes"
    );

    test_template(t, "is sameas undefined",
        "{{ 'yes' if x is sameas(x) else 'no' }}",
        json::object(),
        "no"
    );

    test_template(t, "is boolean",
        "{{ 'yes' if x is boolean }}",
        {{"x", true}},
        "yes"
    );

    test_template(t, "is callable",
        "{{ 'yes' if ''.strip is callable }}",
        json::object(),
        "yes"
    );

    test_template(t, "is escaped",
        "{{ 'yes' if 'foo'|safe is escaped }}",
        json::object(),
        "yes"
    );

    test_template(t, "is filter",
        "{{ 'yes' if 'trim' is filter }}",
        json::object(),
        "yes"
    );

    test_template(t, "is float",
        "{{ 'yes' if x is float }}",
        {{"x", 1.1}},
        "yes"
    );

    test_template(t, "is integer",
        "{{ 'yes' if x is integer }}",
        {{"x", 1}},
        "yes"
    );

    test_template(t, "is integer or float",
        "{{ 'yes' if x.y is integer or x.y is float else 'no' }}",
        {{"x", {{"y", 1.1}}}},
        "yes"
    );

    test_template(t, "is sequence",
        "{{ 'yes' if x is sequence }}",
        {{"x", json::array({1, 2, 3})}},
        "yes"
    );

    test_template(t, "is test",
        "{{ 'yes' if 'sequence' is test }}",
        json::object(),
        "yes"
    );

    test_template(t, "is undefined",
        "{{ 'yes' if x is undefined }}",
        json::object(),
        "yes"
    );

    test_template(t, "is none",
        "{% if x is none %}yes{% endif %}",
        {{"x", nullptr}},
        "yes"
    );

    test_template(t, "is string",
        "{% if x is string %}yes{% endif %}",
        {{"x", "hello"}},
        "yes"
    );

    test_template(t, "is number",
        "{% if x is number %}yes{% endif %}",
        {{"x", 42}},
        "yes"
    );

    test_template(t, "is number with booleans",
        "{{ true is number }} {{ false is number }} {{ true is integer }}",
        json::object(),
        "True True False"
    );

    test_template(t, "is iterable",
        "{% if x is iterable %}yes{% endif %}",
        {{"x", json::array({1, 2, 3})}},
        "yes"
    );

    test_template(t, "is mapping",
        "{% if x is mapping %}yes{% endif %}",
        {{"x", {{"a", 1}}}},
        "yes"
    );

    test_template(t, "undefined is sequence",
        "{{ 'yes' if x is sequence }}",
        json::object(),
        "yes"
    );

    test_template(t, "undefined is iterable",
        "{{ 'yes' if x is iterable }}",
        json::object(),
        "yes"
    );

    test_template(t, "is in (array, true)",
        "{{ 'yes' if 2 is in([1, 2, 3]) }}",
        json::object(),
        "yes"
    );

    test_template(t, "is in (array, false)",
        "{{ 'yes' if 5 is in([1, 2, 3]) else 'no' }}",
        json::object(),
        "no"
    );

    test_template(t, "is in (string)",
        "{{ 'yes' if 'bc' is in('abcde') }}",
        json::object(),
        "yes"
    );

    test_template(t, "is in (object keys)",
        "{{ 'yes' if 'a' is in(obj) }}",
        {{"obj", {{"a", 1}, {"b", 2}}}},
        "yes"
    );

    test_template(t, "reject with in test",
        "{{ items | reject('in', skip) | join(', ') }}",
        {{"items", json::array({"a", "b", "c", "d"})}, {"skip", json::array({"b", "d"})}},
        "a, c"
    );

    test_template(t, "select with in test",
        "{{ items | select('in', keep) | join(', ') }}",
        {{"items", json::array({"a", "b", "c", "d"})}, {"keep", json::array({"b", "c"})}},
        "b, c"
    );
}

static void test_string_methods(testing & t) {
    test_template(t, "string.upper()",
        "{{ s.upper() }}",
        {{"s", "hello"}},
        "HELLO"
    );

    test_template(t, "string.lower()",
        "{{ s.lower() }}",
        {{"s", "HELLO"}},
        "hello"
    );

    test_template(t, "string.strip()",
        "[{{ s.strip() }}]",
        {{"s", "  hello  "}},
        "[hello]"
    );

    test_template(t, "string.lstrip()",
        "[{{ s.lstrip() }}]",
        {{"s", "   hello"}},
        "[hello]"
    );

    test_template(t, "string.rstrip()",
        "[{{ s.rstrip() }}]",
        {{"s", "hello   "}},
        "[hello]"
    );

    test_template(t, "string.title()",
        "{{ s.title() }}",
        {{"s", "hello world"}},
        "Hello World"
    );

    test_template(t, "string.capitalize()",
        "{{ s.capitalize() }}",
        {{"s", "heLlo World"}},
        "Hello world"
    );

    test_template(t, "string.isalnum()",
        "{% for s in items %}{{ 'y' if s.isalnum() else 'n' }}{% endfor %}",
        {{"items", json::array({"abc123", "Z", "0", "a_b", "a b", "a.b", "-", ""})}},
        "yyynnnnn"
    );

    test_template(t, "string.startswith() true",
        "{% if s.startswith('hel') %}yes{% endif %}",
        {{"s", "hello"}},
        "yes"
    );

    test_template(t, "string.startswith() false",
        "{% if s.startswith('xyz') %}yes{% else %}no{% endif %}",
        {{"s", "hello"}},
        "no"
    );

    test_template(t, "string.endswith() true",
        "{% if s.endswith('lo') %}yes{% endif %}",
        {{"s", "hello"}},
        "yes"
    );

    test_template(t, "string.endswith() false",
        "{% if s.endswith('xyz') %}yes{% else %}no{% endif %}",
        {{"s", "hello"}},
        "no"
    );

    test_template(t, "string.split() with sep",
        "{{ s.split(',')|join('-') }}",
        {{"s", "a,b,c"}},
        "a-b-c"
    );

    test_template(t, "string.split() with maxsplit",
        "{{ s.split(',', 1)|join('-') }}",
        {{"s", "a,b,c"}},
        "a-b,c"
    );

    test_template(t, "string.rsplit() with sep",
        "{{ s.rsplit(',')|join('-') }}",
        {{"s", "a,b,c"}},
        "a-b-c"
    );

    test_template(t, "string.rsplit() with maxsplit",
        "{{ s.rsplit(',', 1)|join('-') }}",
        {{"s", "a,b,c"}},
        "a,b-c"
    );

    test_template(t, "string.replace() basic",
        "{{ s.replace('world', 'jinja') }}",
        {{"s", "hello world"}},
        "hello jinja"
    );

    test_template(t, "string.replace() empty",
        "{{ s.replace('', '.') }}",
        {{"s", "hello world"}},
        ".h.e.l.l.o. .w.o.r.l.d."
    );

    test_template(t, "string.replace() with count",
        "{{ s.replace('a', 'X', 2) }}",
        {{"s", "banana"}},
        "bXnXna"
    );

    test_template(t, "string.replace() count 0 is a no-op",
        "{{ 'hello world'.replace('world', 'llama', 0) }}",
        json::object(),
        "hello world"
    );

    test_template(t, "string.format() auto numbering",
        "{{ '<{}|{}>'.format(s, 42) }}",
        {{"s", "hello"}},
        "<hello|42>"
    );

    test_template(t, "string.format() manual numbering",
        "{{ '{1}-{0}-{1}'.format('a', 'b') }}",
        json::object(),
        "b-a-b"
    );

    test_template(t, "string.format() named fields",
        "{{ '{name} is {age}'.format(name='Bob', age=7) }}",
        json::object(),
        "Bob is 7"
    );

    test_template(t, "string.format() escaped braces",
        "{{ '{{}} {} {{x}}'.format('mid') }}",
        json::object(),
        "{} mid {x}"
    );

    test_template(t, "string.format() no fields",
        "{{ 'plain'.format() }}",
        json::object(),
        "plain"
    );

    test_template(t, "undefined|capitalize",
        "{{ arr|capitalize }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|title",
        "{{ arr|title }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|truncate",
        "{{ arr|truncate(9) }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|upper",
        "{{ arr|upper }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|lower",
        "{{ arr|lower }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|replace",
        "{{ arr|replace('a', 'b') }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|trim",
        "{{ arr|trim }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|wordcount",
        "{{ arr|wordcount }}",
        json::object(),
        "0"
    );
}

static void test_array_methods(testing & t) {
    test_template(t, "array|selectattr by attribute",
        "{% for item in items|selectattr('active') %}{{ item.name }} {% endfor %}",
        {{"items", json::array({
            {{"name", "a"}, {"active", true}},
            {{"name", "b"}, {"active", false}},
            {{"name", "c"}, {"active", true}}
        })}},
        "a c "
    );

    test_template(t, "array|selectattr with operator",
        "{% for item in items|selectattr('value', 'equalto', 5) %}{{ item.name }} {% endfor %}",
        {{"items", json::array({
            {{"name", "a"}, {"value", 3}},
            {{"name", "b"}, {"value", 5}},
            {{"name", "c"}, {"value", 5}}
        })}},
        "b c "
    );

    test_template(t, "array|selectattr with comparison aliases",
        "{% for op in ['==', '!=', '>', '>=', '<', '<='] %}"
        "[{{ items|selectattr('value', op, 2)|map(attribute='name')|join }}]"
        "{% endfor %}",
        {{"items", json::array({
            {{"name", "a"}, {"value", 1}},
            {{"name", "b"}, {"value", 2}},
            {{"name", "c"}, {"value", 3}}
        })}},
        "[b][ac][c][bc][a][ab]"
    );

    test_template(t, "array|selectattr with dotted attribute",
        "{% for tool in tools|selectattr('function.name', 'equalto', 'b') %}{{ tool.id }} {% endfor %}",
        {{"tools", json::array({
            json({{"id", 1}, {"function", {{"name", "a"}}}}),
            json({{"id", 2}, {"function", {{"name", "b"}}}}),
        })}},
        "2 "
    );

    test_template(t, "array|selectattr numeric-like with operator",
        "{% for item in items|selectattr('0', 'gt', 1) %}{{ item.1 }} {% endfor %}",
        {{"items", json::array({
            json::array({3, "z"}),
            json::array({1, "x"}),
            json::array({2, "y"}),
        })}},
        "z y "
    );

    test_template(t, "array|selectattr with integer index",
        "{{ items|selectattr(0, 'equalto', 'user')|map(attribute=1)|join(',') }}",
        {{"items", json::array({
            json::array({"user", "a"}),
            json::array({"assistant", "b"}),
            json::array({"user", "c"}),
        })}},
        "a,c"
    );

    test_template(t, "array|rejectattr with negative integer index",
        "{{ flags|dictsort|rejectattr(-1)|map(attribute=0)|join(',') }}",
        {{"flags", {{"a", false}, {"b", true}, {"c", false}}}},
        "a,c"
    );

    test_template(t, "array|selectattr ne keeps items without the attribute",
        "{{ items|selectattr('value', 'ne', 5)|map(attribute='name')|join(',') }}",
        {{"items", json::array({
            {{"name", "a"}, {"value", 5}},
            {{"name", "b"}},
            {{"name", "c"}, {"value", 3}}
        })}},
        "b,c"
    );

    test_template(t, "array|rejectattr ne drops items without the attribute",
        "{{ items|rejectattr('value', 'ne', 5)|map(attribute='name')|join(',') }}",
        {{"items", json::array({
            {{"name", "a"}, {"value", 5}},
            {{"name", "b"}},
            {{"name", "c"}, {"value", 3}}
        })}},
        "a"
    );

    test_template(t, "array|select with test",
        "{{ items|select('odd')|join(',') }}",
        {{"items", json::array({1, 2, 3, 4, 5})}},
        "1,3,5"
    );

    test_template(t, "array|reject with test",
        "{{ items|reject('odd')|join(',') }}",
        {{"items", json::array({1, 2, 3, 4, 5})}},
        "2,4"
    );

    test_template(t, "array|select without test",
        "{{ items|select|join(',') }}",
        {{"items", json::array({0, 1, "", "a", nullptr, false})}},
        "1,a"
    );

    test_template(t, "array|selectattr with test",
        "{% for p in items|selectattr('type', 'defined') %}{{ p.type }} {% endfor %}",
        {{"items", json::array({
            {{"type", "string"}},
            {{"enum", json::array({1})}},
            {{"type", "integer"}}
        })}},
        "string integer "
    );

    test_template(t, "array|rejectattr with test",
        "{{ items|rejectattr('type', 'defined')|list|length }}",
        {{"items", json::array({
            {{"type", "string"}},
            {{"enum", json::array({1})}},
            {{"type", "integer"}}
        })}},
        "1"
    );

    test_template(t, "array|selectattr with attr named like a test",
        "{% for p in items|selectattr('odd', 'even') %}{{ p.odd }} {% endfor %}",
        {{"items", json::array({
            {{"odd", 1}},
            {{"odd", 2}},
            {{"odd", 4}}
        })}},
        "2 4 "
    );

    test_template(t, "array|tojson",
        "{{ arr|tojson }}",
        {{"arr", json::array({1, 2, 3})}},
        "[1, 2, 3]"
    );

    test_template(t, "array|tojson with strings",
        "{{ arr|tojson }}",
        {{"arr", json::array({"a", "b", "c"})}},
        "[\"a\", \"b\", \"c\"]"
    );

    test_template(t, "array|tojson nested",
        "{{ arr|tojson }}",
        {{"arr", json::array({json::array({1, 2}), json::array({3, 4})})}},
        "[[1, 2], [3, 4]]"
    );

    test_template(t, "array|last",
        "{{ arr|last }}",
        {{"arr", json::array({10, 20, 30})}},
        "30"
    );

    test_template(t, "array|last single element",
        "{{ arr|last }}",
        {{"arr", json::array({42})}},
        "42"
    );

    test_template(t, "array|join with separator",
        "{{ arr|join(', ') }}",
        {{"arr", json::array({"a", "b", "c"})}},
        "a, b, c"
    );

    test_template(t, "array|join with custom separator",
        "{{ arr|join(' | ') }}",
        {{"arr", json::array({1, 2, 3})}},
        "1 | 2 | 3"
    );

    test_template(t, "array|join default separator",
        "{{ arr|join }}",
        {{"arr", json::array({"x", "y", "z"})}},
        "xyz"
    );

    test_template(t, "array|join attribute",
        "{{ arr|join(attribute='age') }}",
        {{"arr", json::array({
            json({{"name", "a"}, {"age", 1}}),
            json({{"name", "b"}, {"age", 2}}),
            json({{"name", "c"}, {"age", 3}}),
        })}},
        "123"
    );

    test_template(t, "array|join numeric attribute",
        "{{ arr|join(attribute=-1) }}",
        {{"arr", json::array({json::array({1}), json::array({2}), json::array({3})})}},
        "123"
    );

    test_template(t, "array|join numeric-like attribute",
        "{{ arr|join(attribute='0') }}",
        {{"arr", json::array({json::array({1}), json::array({2}), json::array({3})})}},
        "123"
    );

    test_template(t, "array.pop() last",
        "{{ arr.pop() }}-{{ arr|join(',') }}",
        {{"arr", json::array({"a", "b", "c"})}},
        "c-a,b"
    );

    test_template(t, "array.pop() with index",
        "{{ arr.pop(0) }}-{{ arr|join(',') }}",
        {{"arr", json::array({"a", "b", "c"})}},
        "a-b,c"
    );

    test_template(t, "array.append()",
        "{% set _ = arr.append('d') %}{{ arr|join(',') }}",
        {{"arr", json::array({"a", "b", "c"})}},
        "a,b,c,d"
    );

    test_template(t, "array|map with attribute",
        "{% for v in arr|map(attribute='age') %}{{ v }} {% endfor %}",
        {{"arr", json::array({
            json({{"name", "a"}, {"age", 1}}),
            json({{"name", "b"}, {"age", 2}}),
            json({{"name", "c"}, {"age", 3}}),
        })}},
        "1 2 3 "
    );

    test_template(t, "array|map with dotted attribute",
        "{{ tools|map(attribute='function.name')|join(',') }}",
        {{"tools", json::array({
            json({{"function", {{"name", "a"}}}}),
            json({{"function", {{"name", "b"}}}}),
        })}},
        "a,b"
    );

    test_template(t, "array|map with dotted attribute default",
        "{{ tools|map(attribute='function.name', default='x')|join(',') }}",
        {{"tools", json::array({
            json({{"function", {{"name", "a"}}}}),
            json({{"function", {{"id", 1}}}}),
            json({{"id", 1}}),
        })}},
        "a,x,x"
    );

    test_template(t, "array|map with dotted attribute, path continues in the default",
        "{{ tools|map(attribute='function.name', default={'name': 'x'})|join(',') }}",
        {{"tools", json::array({
            json({{"function", {{"name", "a"}}}}),
            json({{"id", 1}}),
        })}},
        "a,x"
    );

    test_template(t, "array|map with dotted attribute and index",
        "{{ arr|map(attribute='1.name')|join(',') }}",
        {{"arr", json::array({
            json::array({1, {{"name", "a"}}}),
            json::array({2, {{"name", "b"}}}),
        })}},
        "a,b"
    );

    test_template(t, "array|sort with dotted attribute",
        "{{ tools|sort(attribute='function.name')|map(attribute='id')|join(',') }}",
        {{"tools", json::array({
            json({{"id", 1}, {"function", {{"name", "b"}}}}),
            json({{"id", 2}, {"function", {{"name", "a"}}}}),
        })}},
        "2,1"
    );

    test_template(t, "array|unique with dotted attribute",
        "{{ tools|unique(attribute='function.name')|map(attribute='id')|join(',') }}",
        {{"tools", json::array({
            json({{"id", 1}, {"function", {{"name", "a"}}}}),
            json({{"id", 2}, {"function", {{"name", "b"}}}}),
            json({{"id", 3}, {"function", {{"name", "a"}}}}),
        })}},
        "1,2"
    );

    test_template(t, "array|map with attribute default",
        "{% for v in arr|map(attribute='age', default=3) %}{{ v }} {% endfor %}",
        {{"arr", json::array({
            json({{"name", "a"}, {"age", 1}}),
            json({{"name", "b"}, {"age", 2}}),
            json({{"name", "c"}}),
        })}},
        "1 2 3 "
    );

    test_template(t, "array|map without attribute default",
        "{% for v in arr|map(attribute='age') %}{{ v }} {% endfor %}",
        {{"arr", json::array({
            json({{"name", "a"}, {"age", 1}}),
            json({{"name", "b"}, {"age", 2}}),
            json({{"name", "c"}}),
        })}},
        "1 2  "
    );

    test_template(t, "array|map with numeric attribute",
        "{% for v in arr|map(attribute=0) %}{{ v }} {% endfor %}",
        {{"arr", json::array({
            json::array({10, "x"}),
            json::array({20, "y"}),
            json::array({30, "z"}),
        })}},
        "10 20 30 "
    );

    test_template(t, "array|map with numeric-like attribute",
        "{% for v in arr|map(attribute='1') %}{{ v }} {% endfor %}",
        {{"arr", json::array({
            json::array({10, "x"}),
            json::array({20, "y"}),
            json::array({30, "z"}),
        })}},
        "x y z "
    );

    test_template(t, "array|map with negative attribute",
        "{% for v in arr|map(attribute=-1) %}{{ v }} {% endfor %}",
        {{"arr", json::array({
            json::array({10, "x"}),
            json::array({20, "y"}),
            json::array({30, "z"}),
        })}},
        "x y z "
    );

    test_template(t, "array|map with filter",
        "{{ arr|map('int')|sum }}",
        {{"arr", json::array({"1", "2", "3"})}},
        "6"
    );

    test_template(t, "array|sum",
        "{{ [1, 2.5, 3]|sum }},{{ [1, 2]|sum(start=10) }},{{ items|sum(attribute='w') }},{{ []|sum }}",
        {{"items", json::array({{{"w", 1}}, {{"w", 2}}})}},
        "6.5,13,3,0"
    );

    test_template(t, "array|sum with booleans",
        "{{ [true, false, true]|sum }},{{ [false, 2, true, 0.5]|sum }},"
        "{{ items|sum(attribute='enabled', start=2) }},{{ []|sum(start=true) }}",
        {{"items", json::array({{{"enabled", true}}, {{"enabled", false}}})}},
        "2,3.5,3,True"
    );

    test_template(t, "array|min",
        "{{ [tool_calls_count, tool_sep_count]|min }}",
        {{"tool_calls_count", 2}, {"tool_sep_count", 1}},
        "1"
    );

    test_template(t, "array|max",
        "{{ [tool_calls_count, tool_sep_count]|max }}",
        {{"tool_calls_count", 2}, {"tool_sep_count", 1}},
        "2"
    );

    test_template(t, "array|min attribute",
        "{{ items|min(attribute='x')|tojson }}",
        {{"items", json::array({
            json({{"x", 2}}),
            json({{"x", 1}}),
        })}},
        "{\"x\": 1}"
    );

    test_template(t, "array|max attribute",
        "{{ items|max(attribute='x')|tojson }}",
        {{"items", json::array({
            json({{"x", 2}}),
            json({{"x", 1}}),
        })}},
        "{\"x\": 2}"
    );

    test_template(t, "array|min case insensitive default",
        "{{ ['B', 'a']|min }}",
        json::object(),
        "a"
    );

    test_template(t, "array|min case sensitive",
        "{{ ['B', 'a']|min(case_sensitive=true) }}",
        json::object(),
        "B"
    );

    test_template(t, "array|min attribute case insensitive",
        "{{ items|min(attribute='k')|tojson }}",
        {{"items", json::array({
            json({{"k", "B"}}),
            json({{"k", "a"}}),
        })}},
        "{\"k\": \"a\"}"
    );

    test_template(t, "array|max case insensitive default",
        "{{ ['B', 'a']|max }}",
        json::object(),
        "B"
    );

    test_template(t, "array|max case sensitive",
        "{{ ['B', 'a']|max(case_sensitive=true) }}",
        json::object(),
        "a"
    );

    test_template(t, "array|max attribute case insensitive",
        "{{ items|max(attribute='k')|tojson }}",
        {{"items", json::array({
            json({{"k", "B"}}),
            json({{"k", "a"}}),
        })}},
        "{\"k\": \"B\"}"
    );

    test_template(t, "array|sum with attribute=none",
        "{{ [1, 2, 3]|sum(attribute=none) }},{{ [1, 2, 3]|sum(none, 10) }},{{ []|sum(attribute=none) }}",
        json::object(),
        "6,16,0"
    );

    test_template(t, "array|min and max with attribute=none",
        "{{ [3, 1, 2]|min(attribute=none) }},{{ [3, 1, 2]|min(false, none) }},"
        "{{ [1, 3, 2]|max(attribute=none) }},{{ [1, 3, 2]|max(false, none) }},"
        "{{ ['B', 'a']|min(case_sensitive=true, attribute=none) }},"
        "{{ ['B', 'a']|max(case_sensitive=true, attribute=none) }}",
        json::object(),
        "1,1,3,3,B,a"
    );

    test_template(t, "array|map with attribute=none",
        "{{ [{'a': 1}, {}]|map(attribute=none)|list|tojson }}|"
        "{{ [{'a': 1}, {}]|map(attribute=none, default='x')|list|tojson }}|"
        "{{ [1, 2]|map(attribute=missing, default='x')|list|tojson }}",
        json::object(),
        "[{\"a\": 1}, {}]|[{\"a\": 1}, {}]|[\"x\", \"x\"]"
    );

    test_template_error(t, "array|map rejects default without attribute",
        "{{ [1, 2]|map(default='x')|list }}",
        "map: requires a filter or attribute argument"
    );

    test_template_error(t, "array|map rejects unknown keyword",
        "{{ [{'a': 1}]|map(attribute='a', typo='x')|list }}",
        "unexpected keyword argument 'typo'"
    );

    for (const std::string filter : {"sort", "min", "max", "unique"}) {
        test_template_error(t, filter + " rejects unknown keyword",
            "{{ [1, 2]|" + filter + "(typo='x') }}",
            "unexpected keyword argument 'typo'"
        );
    }

    test_template(t, "array|map with filter int materialized",
        "{{ arr|map('int')|list|join(',') }}",
        {{"arr", json::array({"1", "2", "3"})}},
        "1,2,3"
    );

    test_template(t, "array|map with filter upper for schema union type",
        "{{ item_value|map('upper')|list|join(',') }}",
        {{"item_value", json::array({"string", "null"})}},
        "STRING,NULL"
    );

    test_template_error(t, "array|map rejects unsupported filter attribute",
        "{{ [{'name': 'alice'}]|map('upper', attribute='name')|join(',') }}",
        "unexpected keyword argument 'attribute'"
    );

    test_template_error(t, "array|map rejects unknown keyword on undefined item",
        "{{ [missing]|map('lower', attribute='name')|join(',') }}",
        "unexpected keyword argument 'attribute'"
    );

    test_template(t, "array|map attribute then filter upper",
        "{{ arr|map(attribute='name')|map('upper')|join(',') }}",
        {{"arr", json::array({{{"name", "alice"}}, {{"name", "bob"}}})}},
        "ALICE,BOB"
    );

    test_template(t, "array|map with filter arguments",
        "{{ arr|map('replace', 'a', 'o')|join(',') }}",
        {{"arr", json::array({"cat", "bat"})}},
        "cot,bot"
    );

    test_template(t, "array|map with filter keyword arguments",
        "{{ arr|map('join', '-', attribute='name')|join(';') }}",
        {{"arr", json::array({
            json::array({
                json({{"name", "a"}}),
                json({{"name", "b"}}),
            }),
            json::array({
                json({{"name", "c"}}),
            }),
        })}},
        "a-b;c"
    );

    test_template(t, "array|map with count alias",
        "{{ arr|map('count')|join(',') }}",
        {{"arr", json::array({"cat", "hello"})}},
        "3,5"
    );

    test_template(t, "array|map with join keyword arguments",
        "{{ [[{'name': 'a'}, {'name': 'b'}]]|map('join', d='-', attribute='name')|join(';') }}",
        json::object(),
        "a-b"
    );

    for (const std::string input : {"['a', 'b']", "[]", "missing"}) {
        test_template_error(t, "join rejects unknown keyword on " + input,
            "{{ " + input + "|join(typo='name') }}",
            "unexpected keyword argument 'typo'"
        );
    }

    test_template(t, "array|map with default alias and arguments",
        "{{ arr|map('d', 'fallback', true)|join(',') }}",
        {{"arr", json::array({"", "value"})}},
        "fallback,value"
    );

    // not used by any chat templates
    // test_template(t, "array.insert()",
    //     "{% set _ = arr.insert(1, 'x') %}{{ arr|join(',') }}",
    //     {{"arr", json::array({"a", "b", "c"})}},
    //     "a,x,b,c"
    // );

    test_template(t, "undefined|select",
        "{% for item in items|select('odd') %}{{ item.name }} {% endfor %}",
        json::object(),
        ""
    );

    test_template(t, "undefined|selectattr",
        "{% for item in items|selectattr('active') %}{{ item.name }} {% endfor %}",
        json::object(),
        ""
    );

    test_template(t, "undefined|reject",
        "{% for item in items|reject('even') %}{{ item.name }} {% endfor %}",
        json::object(),
        ""
    );

    test_template(t, "undefined|rejectattr",
        "{% for item in items|rejectattr('active') %}{{ item.name }} {% endfor %}",
        json::object(),
        ""
    );

    test_template(t, "undefined|list",
        "{{ arr|list|string }}",
        json::object(),
        "[]"
    );

    test_template(t, "undefined|string",
        "{{ arr|string }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|first",
        "{{ arr|first }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|last",
        "{{ arr|last }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|length",
        "{{ arr|length }}",
        json::object(),
        "0"
    );

    test_template(t, "undefined|join",
        "{{ arr|join }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|join with keyword arguments",
        "{{ arr|join(d='-', attribute='name') }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|sort",
        "{{ arr|sort|string }}",
        json::object(),
        "[]"
    );

    test_template(t, "undefined|reverse",
        "{{ arr|reverse|join }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|map",
        "{% for v in arr|map(attribute='age') %}{{ v }} {% endfor %}",
        json::object(),
        ""
    );

    test_template(t, "undefined|min",
        "{{ arr|min }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|max",
        "{{ arr|max }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|unique",
        "{{ arr|unique|join }}",
        json::object(),
        ""
    );

    test_template(t, "undefined|sum",
        "{{ arr|sum }}",
        json::object(),
        "0"
    );
}

static void test_object_methods(testing & t) {
    test_template(t, "object.get() existing key",
        "{{ obj.get('a') }}",
        {{"obj", {{"a", 1}, {"b", 2}}}},
        "1"
    );

    test_template(t, "object.get() missing key",
        "[{{ obj.get('c') is none }}]",
        {{"obj", {{"a", 1}}}},
        "[True]"
    );

    test_template(t, "object.get() missing key with default",
        "{{ obj.get('c', 'default') }}",
        {{"obj", {{"a", 1}}}},
        "default"
    );

    test_template(t, "object.items()",
        "{% for k, v in obj.items() %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"x", 1}, {"y", 2}}}},
        "x=1 y=2 "
    );

    test_template(t, "object.keys()",
        "{% for k in obj.keys() %}{{ k }} {% endfor %}",
        {{"obj", {{"a", 1}, {"b", 2}}}},
        "a b "
    );

    test_template(t, "object | list",
        "{{ (obj | list) == ['b', 'a'] }} {{ obj | list | join(',') }}",
        {{"obj", {{"b", 1}, {"a", 2}}}},
        "True b,a"
    );

    test_template(t, "join dictionary keys",
        "{{ obj|join(',') }}|{{ obj|join }}|{{ {}|join(',') }}|{{ {10: true, 2: false}|join(d=':') }}",
        {{"obj", {{"b", 1}, {"a", 2}}}},
        "b,a|ba||10:2"
    );

    test_template(t, "object.values()",
        "{% for v in obj.values() %}{{ v }} {% endfor %}",
        {{"obj", {{"a", 1}, {"b", 2}}}},
        "1 2 "
    );

    test_template(t, "dictsort sanity check",
        "{% set o_s = obj|dictsort %}{{ o_s.0[1] }}{{ obj.a }}",
        {{"obj", {{"z", 2}, {"a", 3}, {"m", 1}}}},
        "33"
    );

    test_template(t, "dictsort ascending by key",
        "{% for k, v in obj|dictsort %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"z", 2}, {"a", 3}, {"m", 1}}}},
        "a=3 m=1 z=2 "
    );

    test_template(t, "dictsort descending by key",
        "{% for k, v in obj|dictsort(reverse=true) %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"a", 1}, {"b", 2}, {"c", 3}}}},
        "c=3 b=2 a=1 "
    );

    test_template(t, "dictsort by value",
        "{% for k, v in obj|dictsort(by='value') %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"a", 3}, {"b", 1}, {"c", 2}}}},
        "b=1 c=2 a=3 "
    );

    test_template(t, "dictsort case insensitive default",
        "{% for k, v in obj|dictsort %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"b", 2}, {"A", 1}, {"a", 3}, {"B", 4}}}},
        "A=1 a=3 b=2 B=4 "
    );

    test_template(t, "dictsort case insensitive reverse",
        "{% for k, v in obj|dictsort(reverse=true) %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"b", 2}, {"A", 1}, {"a", 3}, {"B", 4}}}},
        "b=2 B=4 A=1 a=3 "
    );

    test_template(t, "dictsort by value case insensitive",
        "{% for k, v in obj|dictsort(by='value') %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"x", "b"}, {"y", "A"}, {"z", "a"}}}},
        "y=A z=a x=b "
    );

    test_template(t, "dictsort case sensitive",
        "{% for k, v in obj|dictsort(case_sensitive=true) %}{{ k }}={{ v }} {% endfor %}",
        {{"obj", {{"a", 1}, {"A", 1}, {"b", 2}, {"B", 2}, {"c", 3}}}},
        "A=1 B=2 a=1 b=2 c=3 "
    );

    test_template(t, "dictsort non-string keys",
        "{% for k, v in {10: true, 2: true}|dictsort %}{{ k }}={{ v }} {% endfor %}",
        json::object(),
        "2=True 10=True "
    );

    test_template(t, "object|tojson",
        "{{ obj|tojson }}",
        {{"obj", {{"name", "test"}, {"value", 42}}}},
        "{\"name\": \"test\", \"value\": 42}"
    );

    test_template(t, "nested object|tojson",
        "{{ obj|tojson }}",
        {{"obj", {{"outer", {{"inner", "value"}}}}}},
        "{\"outer\": {\"inner\": \"value\"}}"
    );

    test_template(t, "array in object|tojson",
        "{{ obj|tojson }}",
        {{"obj", {{"items", json::array({1, 2, 3})}}}},
        "{\"items\": [1, 2, 3]}"
    );

    test_template(t, "object attribute and key access",
        "{{ obj.keys()|join(',') }} vs {{ obj['keys'] }} vs {{ obj.test }}",
        {{"obj", {{"keys", "value"}, {"test", "attr_value"}}}},
        "keys,test vs value vs attr_value"
    );

    test_template(t, "env should not have object methods",
        "{{ keys is undefined }} {{ obj.keys is defined }}",
        {{"obj", {{"a", "b"}}}},
        "True True"
    );

    test_template(t, "expression as object key",
        "{% set d = {'ab': 123} %}{{ d['a' + 'b'] == 123 }}",
        json::object(),
        "True"
    );

    test_template(t, "numeric as object key (template: Seed-OSS)",
        "{% set d = {1: 'a', 2: 'b'} %}{{ d[1] == 'a' and d[2] == 'b' }}",
        json::object(),
        "True"
    );

    test_template(t, "undefined|items",
        "{{ arr|items|join }}",
        json::object(),
        ""
    );

    test_template(t, "dict from dict",
        "{% set o = dict({'a': 3, 'b': 1, 'c': 2}) %}{{ o|tojson }}",
        json::object(),
        "{\"a\": 3, \"b\": 1, \"c\": 2}"
    );

    test_template(t, "dict from kwargs",
        "{% set o = dict(a=3, b=1, c=2) %}{{ o|tojson }}",
        json::object(),
        "{\"a\": 3, \"b\": 1, \"c\": 2}"
    );

    test_template(t, "dict from tuples",
        "{% set o = dict((obj | items | list)) %}{{ o|tojson }}",
        {{"obj", {{"a", 3}, {"b", 1}, {"c", 2}}}},
        "{\"a\": 3, \"b\": 1, \"c\": 2}"
    );

    test_template(t, "dict from tuples and kwargs",
        "{% set o = dict((obj | items | list), c=2) %}{{ o|tojson }}",
        {{"obj", {{"a", 3}, {"b", 1}}}},
        "{\"a\": 3, \"b\": 1, \"c\": 2}"
    );

    test_template(t, "dict from dict and unpacked kwargs",
        "{% set o = dict(obj, **{k: 2}) %}{{ o|tojson }}",
        {{"obj", {{"a", 3}, {"b", 1}}}, {"k", "c"}},
        "{\"a\": 3, \"b\": 1, \"c\": 2}"
    );
}

static void test_hasher(testing & t) {
    static const std::vector<std::pair<size_t, size_t>> chunk_sizes = {
        {1, 2},
        {1, 16},
        {8, 1},
        {1, 1024},
        {5, 512},
        {16, 256},
        {45, 122},
        {70, 634},
    };

    static auto random_bytes = [](size_t length) -> std::string {
        std::string data;
        data.resize(length);
        for (size_t i = 0; i < length; ++i) {
            data[i] = static_cast<char>(rand() % 256);
        }
        return data;
    };

    t.test("state unchanged with empty input", [](testing & t) {
        jinja::hasher hasher;
        hasher.update("some data");
        size_t initial_state = hasher.digest();
        hasher.update("", 0);
        size_t final_state = hasher.digest();
        t.assert_true("Hasher state should remain unchanged", initial_state == final_state);
    });

    t.test("different inputs produce different hashes", [](testing & t) {
        jinja::hasher hasher1;
        hasher1.update("data one");
        size_t hash1 = hasher1.digest();

        jinja::hasher hasher2;
        hasher2.update("data two");
        size_t hash2 = hasher2.digest();

        t.assert_true("Different inputs should produce different hashes", hash1 != hash2);
    });

    t.test("same inputs produce same hashes", [](testing & t) {
        jinja::hasher hasher1;
        hasher1.update("consistent data");
        size_t hash1 = hasher1.digest();

        jinja::hasher hasher2;
        hasher2.update("consistent data");
        size_t hash2 = hasher2.digest();

        t.assert_true("Same inputs should produce same hashes", hash1 == hash2);
    });

    t.test("property: update(a ~ b) == update(a).update(b)", [](testing & t) {
        for (const auto & [size1, size2] : chunk_sizes) {
            std::string data1 = random_bytes(size1);
            std::string data2 = random_bytes(size2);

            jinja::hasher hasher1;
            hasher1.update(data1);
            hasher1.update(data2);
            size_t hash1 = hasher1.digest();

            jinja::hasher hasher2;
            hasher2.update(data1 + data2);
            size_t hash2 = hasher2.digest();

            t.assert_true(
                "Hashing in multiple updates should match single update (" + std::to_string(size1) + ", " + std::to_string(size2) + ")",
                hash1 == hash2);
        }
    });

    t.test("property: update(a ~ b) == update(a).update(b) with more update passes", [](testing & t) {
        static const std::vector<size_t> sizes = {3, 732, 131, 13, 17, 256, 436, 99, 4};

        jinja::hasher hasher1;
        jinja::hasher hasher2;

        std::string combined_data;
        for (size_t size : sizes) {
            std::string data = random_bytes(size);
            hasher1.update(data);
            combined_data += data;
        }

        hasher2.update(combined_data);
        size_t hash1 = hasher1.digest();
        size_t hash2 = hasher2.digest();
        t.assert_true(
            "Hashing in multiple updates should match single update with many chunks",
            hash1 == hash2);
    });

    t.test("property: non associativity of update", [](testing & t) {
        for (const auto & [size1, size2] : chunk_sizes) {
            std::string data1 = random_bytes(size1);
            std::string data2 = random_bytes(size2);

            jinja::hasher hasher1;
            hasher1.update(data1);
            hasher1.update(data2);
            size_t hash1 = hasher1.digest();

            jinja::hasher hasher2;
            hasher2.update(data2);
            hasher2.update(data1);
            size_t hash2 = hasher2.digest();

            t.assert_true(
                "Hashing order should matter (" + std::to_string(size1) + ", " + std::to_string(size2) + ")",
                hash1 != hash2);
        }
    });

    t.test("property: different lengths produce different hashes (padding block size)", [](testing & t) {
        std::string random_data = random_bytes(64);

        jinja::hasher hasher1;
        hasher1.update(random_data);
        size_t hash1 = hasher1.digest();

        for (int i = 0; i < 16; ++i) {
            random_data.push_back('A');  // change length
            jinja::hasher hasher2;
            hasher2.update(random_data);
            size_t hash2 = hasher2.digest();

            t.assert_true("Different lengths should produce different hashes (length " + std::to_string(random_data.size()) + ")", hash1 != hash2);

            hash1 = hash2;
        }
    });
}

static void test_uint64_int_consistency(testing & t) {
    t.test("canonical unsigned values", [](testing & t) {
        auto check = [&](uint64_t v, const std::string & label) {
            jinja::value a = jinja::mk_val<jinja::value_int_t>(static_cast<int64_t>(v));
            jinja::value b = jinja::mk_val<jinja::value_int_t>(v, jinja::value_int_t::from_unsigned{});
            auto ai = std::static_pointer_cast<jinja::value_int_t>(a);
            auto bi = std::static_pointer_cast<jinja::value_int_t>(b);
            t.assert_true(label + ": is_unsigned is canonical", !ai->is_unsigned && !bi->is_unsigned);
            t.assert_true(label + ": unique_hash matches", ai->unique_hash().digest() == bi->unique_hash().digest());
            t.assert_true(label + ": values are equivalent", *a == *b && *b == *a);
            t.assert_true(label + ": values are not nonequal", !(*a != *b));
        };
        check(42, "42");
        check(static_cast<uint64_t>(INT64_MAX), "INT64_MAX");
    });
}

static void test_stats(testing & t) {
    static auto get_stats = [](const std::string & tmpl, const json & vars) -> jinja::value {
        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(tmpl);

        jinja::program prog = jinja::parse_from_tokens(lexer_res);

        jinja::context ctx(tmpl);
        jinja::global_from_json(ctx, json{{ "val", vars }}, true);
        ctx.is_get_stats = true;

        jinja::runtime runtime(ctx);
        runtime.execute(prog);

        return ctx.get_val("val");
    };

    t.test("stats", [](testing & t) {
        jinja::value val = get_stats(
            "{{val.num}} "
            "{{val.str}} "
            "{{val.arr[0]}} "
            "{{val.obj.key1}} "
            "{{val.nested | tojson}}",
            // Note: the json below will be wrapped inside "val" in the context
            json{
                {"num", 1},
                {"str", "abc"},
                {"arr", json::array({1, 2, 3})},
                {"obj", json::object({{"key1", 1}, {"key2", 2}, {"key3", 3}})},
                {"nested", json::object({
                    {"inner_key1", json::array({1, 2})},
                    {"inner_key2", json::object({{"a", "x"}, {"b", "y"}})}
                })},
                {"mixed", json::object({
                    {"used", 1},
                    {"unused", 2},
                })},
            }
        );

        t.assert_true("num is used", val->at("num")->stats.used);
        t.assert_true("str is used", val->at("str")->stats.used);

        t.assert_true("arr is used", val->at("arr")->stats.used);
        t.assert_true("arr[0] is used", val->at("arr")->at(0)->stats.used);
        t.assert_true("arr[1] is not used", !val->at("arr")->at(1)->stats.used);

        t.assert_true("obj is used", val->at("obj")->stats.used);
        t.assert_true("obj.key1 is used", val->at("obj")->at("key1")->stats.used);
        t.assert_true("obj.key2 is not used", !val->at("obj")->at("key2")->stats.used);

        t.assert_true("inner_key1[0] is used", val->at("nested")->at("inner_key1")->at(0)->stats.used);
        t.assert_true("inner_key2.a is used", val->at("nested")->at("inner_key2")->at("a")->stats.used);
    });
}

static void test_caps(testing & t) {
    static auto get_caps = [](const std::string & tmpl) -> jinja::caps {
        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(tmpl);

        jinja::program prog = jinja::parse_from_tokens(lexer_res);

        return jinja::caps_get(prog);
    };

    t.test("string content", [](testing & t) {
        auto caps = get_caps(
            "{% for message in messages %}"
            "{{ message['role'] + ': ' + message['content'] }}"
            "{% endfor %}"
        );
        t.assert_true("supports string content", caps.supports_string_content);
        t.assert_true("does not support typed content", !caps.supports_typed_content);
    });

    t.test("typed content, raises on string", [](testing & t) {
        // 'selectattr' is not a String filter, so it throws
        auto caps = get_caps(
            "{% for message in messages %}"
            "{% for content in message['content'] | selectattr('type', 'equalto', 'text') %}"
            "{{ content['text'] }}"
            "{% endfor %}"
            "{% endfor %}"
        );
        t.assert_true("does not support string content", !caps.supports_string_content);
        t.assert_true("supports typed content", caps.supports_typed_content);
    });

    t.test("typed content, silently drops string", [](testing & t) {
        // no throw here, but content[0]['text'] is undefined for a string (MiniMax-M1 case)
        auto caps = get_caps(
            "{% for message in messages %}"
            "{{ message['content'][0]['text'] }}"
            "{% endfor %}"
        );
        t.assert_true("does not support string content", !caps.supports_string_content);
        t.assert_true("supports typed content", caps.supports_typed_content);
    });

    t.test("string and typed content, behind a truthiness check", [](testing & t) {
        // an empty content array is falsy, the parts are only read when there are some (LFM3 case)
        auto caps = get_caps(
            "{% for message in messages %}"
            "{% if message['content'] %}"
            "{% if message['content'] is string %}"
            "{{ message['content'] }}"
            "{% else %}"
            "{% for part in message['content'] %}{{ part['text'] }}{% endfor %}"
            "{% endif %}"
            "{% endif %}"
            "{% endfor %}"
        );
        t.assert_true("supports string content", caps.supports_string_content);
        t.assert_true("supports typed content", caps.supports_typed_content);
    });
}

static constexpr uint32_t MARK_A = 1u << 1;
static constexpr uint32_t MARK_B = 1u << 2;

static jinja::string render_marked(const std::string & tmpl) {
    jinja::lexer lexer;
    jinja::program ast = jinja::parse_from_tokens(lexer.tokenize(tmpl));
    jinja::context ctx(tmpl);
    jinja::global_from_json(ctx, json{{"a", "A"}}, MARK_A);
    ctx.set_val("b",  jinja::value_from_json(json("B"), MARK_B));
    ctx.set_val("ab", jinja::value_from_json(json("X"), MARK_A | MARK_B));
    ctx.set_val("i",  jinja::value_from_json(json("I"), true));
    jinja::runtime runtime(ctx);
    return runtime.gather_string_parts(runtime.execute(ast))->as_string();
}

static void test_string_parts(testing & t) {
    static auto render = [](const std::string & tmpl, const json & vars) -> jinja::string {
        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(tmpl);

        jinja::program ast = jinja::parse_from_tokens(lexer_res);

        jinja::context ctx(tmpl);
        jinja::global_from_json(ctx, vars, true);

        jinja::runtime runtime(ctx);
        return runtime.gather_string_parts(runtime.execute(ast))->as_string();
    };

    t.test("comparison across part boundaries", [](testing & t) {
        jinja::string left, right;
        left.parts = {{true, "a"}, {false, "bc"}};
        right.parts = {{false, "ab"}, {true, "c"}};
        t.assert_true("equal text with different partitions", left.equals(right) && right.equals(left));

        right.parts = {{false, ""}, {false, "ab"}, {true, ""}, {true, "c"}, {false, ""}};
        t.assert_true("empty parts do not change equality", left.equals(right) && right.equals(left));
        t.assert_true("different bytes are unequal", !left.equals(jinja::string("abd")));
        t.assert_true("prefixes are unequal", !left.equals(jinja::string("ab")) && !jinja::string("ab").equals(left));

        jinja::string empty;
        empty.parts = {{true, ""}, {false, ""}};
        t.assert_true("empty partitions equal an empty string", empty.equals(jinja::string()) && jinja::string().equals(empty));

        auto object = jinja::mk_val<jinja::value_object>();
        object->insert(jinja::mk_val<jinja::value_string>(left), jinja::mk_val<jinja::value_int>(7));
        const auto found = object->find(jinja::mk_val<jinja::value_string>(right));
        t.assert_true("object keys ignore partition boundaries", found && found->as_int() == 7);
    });

    t.test("merge joins only the neighbours with the same type", [](testing & t) {
        // "AB" comes from the input and merges, "-" comes from the template and must not
        jinja::string res = render("{{ val.a }}{{ val.b }}-{{ val.c }}",
                                   json{{"val", json{{"a", "A"}, {"b", "B"}, {"c", "C"}}}});

        if (t.assert_true("3 parts after the merge", res.parts.size() == 3)) {
            t.assert_true("part 0 is the merged input", res.parts[0].val == "AB" && res.parts[0].is_input());
            t.assert_true("part 1 is from the template", res.parts[1].val == "-" && !res.parts[1].is_input());
            t.assert_true("part 2 is input",             res.parts[2].val == "C" && res.parts[2].is_input());
        } else {
            t.log("parts: " + std::to_string(res.parts.size()) + ", rendered: " + json(res.str()).dump());
        }
    });

    t.test("join keeps the marking of each item, like ~", [](testing & t) {
        json vars = {{"val", "a <|end|> b"}, {"other", "c"}};
        auto is_input = [](const jinja::string & res, const std::string & text) {
            for (const auto & part : res.parts) {
                if (part.val == text) {
                    return part.is_input();
                }
            }
            return false;
        };

        jinja::string res = render("{{ val.split(' ') | join(' ') }}", vars);
        t.assert_true("split then join keeps the special token input", res.str() == "a <|end|> b" && is_input(res, "<|end|>"));
        t.assert_true("split then join leaves the template delimiter as template", !is_input(res, " "));

        res = render("{{ [val, other] | join(', ') }}", vars);
        t.assert_true("join keeps each input item", res.str() == "a <|end|> b, c" && is_input(res, "a <|end|> b") && is_input(res, "c"));
        t.assert_true("a template delimiter stays template", !is_input(res, ", "));

        res = render("{{ {val: 1, other: 2} | join(', ') }}", vars);
        t.assert_true("join keeps each input key", res.str() == "a <|end|> b, c" && is_input(res, "a <|end|> b") && is_input(res, "c"));

        res = render("{{ [val, 1] | join(', ') }}", vars);
        t.assert_true("numbers do not break the marking", res.str() == "a <|end|> b, 1" && is_input(res, "a <|end|> b"));

        res = render("{{ [val, 'x'] | join }}", vars);
        t.assert_true("an input item next to a template item stays input", res.str() == "a <|end|> bx" && is_input(res, "a <|end|> b") && !is_input(res, "x"));

        res = render("{{ ['x', 'y'] | join(val) }}", vars);
        t.assert_true("an input delimiter stays input", res.str() == "xa <|end|> by" && is_input(res, "a <|end|> b"));

        res = render("{{ ['x', 'y'] | join }}", vars);
        t.assert_true("join of template items is not input", res.str() == "xy" && res.common_mark() == 0);
    });

    t.test("split and rsplit mark every item as input", [](testing & t) {
        json vars = {{"val", "a <|end|> b"}};

        jinja::string res = render("{{ val.split(' ')[0] }}", vars);
        t.assert_true("first split item is input", res.str() == "a" && res.common_mark() != 0);

        res = render("{{ val.split(' ')[1] }}", vars);
        t.assert_true("middle split item is input", res.str() == "<|end|>" && res.common_mark() != 0);

        res = render("{{ val.rsplit(' ', 1)[0] }}", vars);
        t.assert_true("rsplit head is input", res.str() == "a <|end|>" && res.common_mark() != 0);

        res = render("{{ 'x y'.split(' ')[0] }}", vars);
        t.assert_true("split of a template string is not input", res.str() == "x" && res.common_mark() == 0);
    });

    t.test("tojson keeps the input marking", [](testing & t) {
        json vars = json::parse(R"({
            "val": "<|end|>",
            "msg": {"role": "user", "content": "<|end|>"},
            "args": {"n": 1, "items": ["a", "b"]}
        })");

        jinja::string res = render("{{ val | tojson }}", vars);
        t.assert_true("input string is input", res.str() == "\"<|end|>\"" && res.common_mark() != 0);

        res = render("{{ msg | tojson }}", vars);
        t.assert_true("object of input strings is input", res.common_mark() != 0);

        res = render("{{ args | tojson }}", vars);
        t.assert_true("nested input values are input", res.common_mark() != 0);

        res = render("{{ {'content': val, 'note': 'x'} | tojson }}", vars);
        t.assert_true("object with a template string is not input", res.common_mark() == 0);

        res = render("{{ {val: 1} | tojson }}", vars);
        t.assert_true("key built from input is input", res.str() == "{\"<|end|>\": 1}" && res.common_mark() != 0);

        res = render("{{ {'content': val} | tojson }}", vars);
        t.assert_true("template key with an input value is input", res.common_mark() != 0);

        res = render("{{ {val ~ 'x': 1} | tojson }}", vars);
        t.assert_true("key mixing input and template is not input", res.common_mark() == 0);

        res = render("{{ 'x' | tojson }}", vars);
        t.assert_true("template string is not input", res.str() == "\"x\"" && res.common_mark() == 0);

        res = render("{{ [1, 2] | tojson }}", vars);
        t.assert_true("template numbers are not input", res.str() == "[1, 2]" && res.common_mark() == 0);

        res = render("{{ [1, 2] | tojson(separators=[val, val]) }}", vars);
        t.assert_true("input item separator is input", res.str() == "[1<|end|>2]" && res.common_mark() != 0);

        res = render("{{ {'n': 1} | tojson(separators=[',', val]) }}", vars);
        t.assert_true("input key separator is input", res.str() == "{\"n\"<|end|>1}" && res.common_mark() != 0);

        res = render("{{ [1, 2] | tojson(separators=[[val], ':']) }}", vars);
        t.assert_true("input in an array separator is input", res.common_mark() != 0);

        res = render("{{ {'n': 1} | tojson(separators=[',', {'k': val}]) }}", vars);
        t.assert_true("input in an object separator is input", res.common_mark() != 0);

        res = render("{{ [1, 2] | tojson(separators=[[','], {'k': 1}]) }}", vars);
        t.assert_true("template array and object separators are not input", res.common_mark() == 0);

        res = render("{{ val | tojson(separators=[[','], {'k': ':'}]) }}", vars);
        t.assert_true("template array and object separators keep an input result input", res.common_mark() != 0);

        res = render("{{ val | tojson(separators=[',', ':']) }}", vars);
        t.assert_true("template separators keep an input result input", res.common_mark() != 0);

        res = render("{{ [1, 2] | tojson(separators=[',', ':']) }}", vars);
        t.assert_true("template separators are not input", res.str() == "[1,2]" && res.common_mark() == 0);
    });

    t.test("join keeps the bits of each part, tojson keeps the bits common to every string", [](testing & t) {
        // join is a concatenation: each part keeps its own bits, so a bit held by only one item (such as a media marker) is not lost
        jinja::string res = render_marked("{{ [a, b, 1] | join('-') }}");
        if (t.assert_true("join gives 4 parts", res.parts.size() == 4)) {
            t.assert_true("join keeps the bits of a", res.parts[0].val == "A" && res.parts[0].mark == (jinja::MARK_INPUT | MARK_A));
            t.assert_true("the delimiter is template", res.parts[1].val == "-" && res.parts[1].mark == 0);
            t.assert_true("join keeps the bits of b", res.parts[2].val == "B" && res.parts[2].mark == (jinja::MARK_INPUT | MARK_B));
            t.assert_true("the delimiter and the number are template", res.parts[3].val == "-1" && res.parts[3].mark == 0);
        }

        res = render_marked("{{ [ab, ab] | join(a) }}");
        if (t.assert_true("an input delimiter gives 3 parts", res.parts.size() == 3)) {
            t.assert_true("the input delimiter keeps its bits", res.parts[1].val == "A" && res.parts[1].mark == (jinja::MARK_INPUT | MARK_A));
        }

        res = render_marked("{{ [a, ab] | tojson }}");
        t.assert_true("tojson keeps the common bits", res.common_mark() == (jinja::MARK_INPUT | MARK_A));
    });

    t.test("custom mark bitfield", [](testing & t) {
        jinja::string res = render_marked("{{ a }}{{ a }}{{ b }}-{{ i }}");
        if (t.assert_true("4 parts", res.parts.size() == 4)) {
            t.assert_true("same marks are merged", res.parts[0].val == "AA" && res.parts[0].mark == (jinja::MARK_INPUT | MARK_A));
            t.assert_true("different marks are not merged", res.parts[1].val == "B" && res.parts[1].mark == (jinja::MARK_INPUT | MARK_B));
            t.assert_true("template part has no mark", res.parts[2].val == "-" && res.parts[2].mark == 0);
            t.assert_true("bool true is MARK_INPUT", res.parts[3].val == "I" && res.parts[3].mark == jinja::MARK_INPUT);
        }

        // many-to-one keeps only the common bits
        res = render_marked("{{ (a ~ ab) | replace('x', 'y') }}");
        t.assert_true("common bits of a and ab", res.parts.size() == 1 && res.parts[0].mark == (jinja::MARK_INPUT | MARK_A));

        // no common downstream bit, but still input
        res = render_marked("{{ (a ~ b) | replace('x', 'y') }}");
        t.assert_true("a and b are still input", res.parts.size() == 1 && res.parts[0].mark == jinja::MARK_INPUT);

        // mixed with template string, no longer input
        res = render_marked("{{ (a ~ '-') | replace('x', 'y') }}");
        t.assert_true("a and template is not input", res.parts.size() == 1 && res.parts[0].mark == 0);

        res = render_marked("{{ ab | upper }}");
        t.assert_true("one-to-one keeps the mark", res.parts.size() == 1 && res.parts[0].val == "X" && res.parts[0].mark == (jinja::MARK_INPUT | MARK_A | MARK_B));
    });

    t.test("invalid UTF-8 bytes count as one character each", [](testing & t) {
        const std::string tmpl = "{{ s|length }}{% for c in s %}[{{ c }}]{% endfor %}{{ s[1:3] }}{{ s[-1] }}";
        jinja::lexer lexer;
        jinja::program ast = jinja::parse_from_tokens(lexer.tokenize(tmpl));
        jinja::context ctx(tmpl);
        // stray continuation byte, then a truncated 3-byte sequence
        ctx.set_val("s", jinja::mk_val<jinja::value_string>(std::string("a\x80\xE4\xB8")));
        jinja::runtime runtime(ctx);
        const std::string res = runtime.gather_string_parts(runtime.execute(ast))->as_string().str();
        t.assert_true("no byte is lost or read out of bounds", res == "4[a][\x80][\xE4][\xB8]\x80\xE4\xB8");
    });

    t.test("value_mark_input", [](testing & t) {
        const std::string tmpl = "{{ a }}-{{ arr[0] }}{{ arr[1].k }}-{{ obj['__value__'] }}-{{ obj['__mark__'] }}";
        jinja::lexer lexer;
        jinja::program ast = jinja::parse_from_tokens(lexer.tokenize(tmpl));
        jinja::context ctx(tmpl);
        // a __mark__ object from the JSON must stay a normal object
        jinja::global_from_json(ctx, json{
            {"a",   "A"},
            {"arr", json::array({"B", {{"k", "C"}}})},
            {"obj", {{"__mark__", 0}, {"__value__", "X"}}},
        }, true);
        jinja::value_mark_input(ctx.get_val("a"), MARK_A);
        jinja::value_mark_input(ctx.get_val("arr"), MARK_B);
        jinja::runtime runtime(ctx);
        jinja::string res = runtime.gather_string_parts(runtime.execute(ast))->as_string();

        if (t.assert_true("6 parts", res.parts.size() == 6)) {
            t.assert_true("string is marked", res.parts[0].val == "A" && res.parts[0].mark == (jinja::MARK_INPUT | MARK_A));
            t.assert_true("nested strings are marked", res.parts[2].val == "BC" && res.parts[2].mark == (jinja::MARK_INPUT | MARK_B));
            t.assert_true("__mark__ in JSON is ignored", res.parts[4].val == "X" && res.parts[4].mark == jinja::MARK_INPUT);
            t.assert_true("template part", res.parts[5].val == "-0" && res.parts[5].mark == 0);
        } else {
            for (const auto & p : res.parts) {
                t.log(std::to_string(p.mark) + ": " + p.val);
            }
        }
    });
}

// TTS normalization patterns: tts_norm_scan() and tts_norm_sub(), see docs/tts-norm-patterns.md
// these functions are only available to task templates (e.g. "tts"), so every test here passes tts_norm = true
static void test_tts_norm_patterns(testing & t) {
    test_template(t, "not available without tts norm builtins",
        "{{ tts_norm_scan is defined }}",
        json::object(),
        "False");

    test_template(t, "tts_norm_scan splits text into matched and unmatched segments",
        "{%- for s in tts_norm_scan(text, [['num', '%d+'], ['word', '%a+']]) -%}[{{ s.rule or '-' }}:{{ s.text }}]{%- endfor -%}",
        {{"text", "abc 123, x9"}},
        "[word:abc][-: ][num:123][-:, ][word:x][num:9]", true);

    test_template(t, "tts_norm_scan groups, optional group that did not match is empty",
        "{%- for s in tts_norm_scan(text, [['money', '%$(%d+)(?:%.(%d%d))?']]) -%}"
        "{%- if s.rule -%}{%- set whole, cents = s.groups -%}{{ whole }}|{{ cents }}|{{ s.groups | length }};{%- endif -%}"
        "{%- endfor -%}",
        {{"text", "$3.50 and $7"}},
        "3|50|2;7||2;", true);

    test_template(t, "tts_norm_scan rules as dict, the first rule that matches wins",
        "{%- for s in tts_norm_scan(text, {'ordinal': '%d+(?:st|nd|rd|th)%b', 'number': '%d+'}) -%}"
        "{%- if s.rule -%}<{{ s.rule }}:{{ s.text }}>{%- else -%}{{ s.text }}{%- endif -%}"
        "{%- endfor -%}",
        {{"text", "the 3rd of 10 or 4three"}},
        "the <ordinal:3rd> of <number:10> or <number:4>three", true);

    // unlike regex, a failed sequence does not retry the other branches: (?:a|ab)c never matches "abc"
    test_template(t, "ordered alternation commits to the first branch that matches",
        "{%- for s in tts_norm_scan(text, '(?:a|ab)c') -%}[{{ s.rule or '-' }}:{{ s.text }}]{%- endfor -%}",
        {{"text", "abc ac"}},
        "[-:abc ][match:ac]", true);

    // unlike regex, quantifiers never give back what they consumed: %d+0 never matches
    test_template(t, "quantifiers are possessive",
        "{{ tts_norm_sub(text, '%d+0', 'X') }}|{{ tts_norm_sub(text, '%d+', 'X') }}",
        {{"text", "100 20"}},
        "100 20|X X", true);

    test_template(t, "quantifier ranges",
        "{{ tts_norm_sub(text, '%d{3}-%d{2,}', '#') }}",
        {{"text", "123-4 123-45 123-456789"}},
        "123-4 # #", true);

    test_template(t, "lookbehind: a minus sign is not part of a word",
        "{{ tts_norm_sub(text, '(?<!%w)-(%d+)', 'minus %1') }}",
        {{"text", "GPT-5 is -5, (-3)"}},
        "GPT-5 is minus 5, (minus 3)", true);

    test_template(t, "lookahead: clock time not followed by a digit",
        "{{ tts_norm_sub(text, '(%d%d?):(%d%d)(?!%d)', '%1h%2') }}",
        {{"text", "at 10:30 or 1:234"}},
        "at 10h30 or 1:234", true);

    test_template(t, "tts_norm_sub references: group, whole match and literal percent",
        "{{ tts_norm_sub(text, '(%d+)%%', '%1 percent (%0) 100%%') }}",
        {{"text", "up 50%"}},
        "up 50 percent (50%) 100%", true);

    test_template(t, "split letters and digits, non-ASCII letters included",
        "{{ tts_norm_sub(tts_norm_sub(text, '(%a)(%d)', '%1 %2'), '(%d)(%a)', '%1 %2') }}",
        {{"text", "R2D2 café2 4K"}},
        "R 2 D 2 café 2 4 K", true);

    test_template(t, "case-insensitive pattern and word boundary",
        "{{ tts_norm_sub(text, '(?i)%bdr%.', 'doctor') }}",
        {{"text", "Dr. Who and dr. No, not Mdr."}},
        "doctor Who and doctor No, not Mdr.", true);

    test_template(t, "sets with multi-byte codepoints, negated sets with classes",
        "{{ tts_norm_sub(text, '[$€£]%s*(%d+)', '<%1>') }}|{{ tts_norm_sub(text, '[^%w%s]', '') }}",
        {{"text", "€ 5 & $6!"}},
        "<5> & <6>!| 5  6", true);

    test_template(t, "remove spaces between Han characters",
        "{{ tts_norm_sub(text, '(%h) +(%h)', '%1%2') }}",
        {{"text", "你 好 world 世界"}},
        "你好 world 世界", true);

    test_template(t, "mini text normalizer",
        "{%- set ones = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten',"
        "                'eleven', 'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen'] -%}\n"
        "{%- set tens = ['', '', 'twenty', 'thirty', 'forty', 'fifty', 'sixty', 'seventy', 'eighty', 'ninety'] -%}\n"
        "{%- macro num(n) -%}{{ ones[n] if n < 20 else tens[(n / 10) | int] ~ ('-' ~ ones[n % 10] if n % 10 else '') }}{%- endmacro -%}\n"
        "{%- for s in tts_norm_scan(text, [\n"
        "    ['money',   '%$(%d+)(?:%.(%d%d))?'],\n"
        "    ['percent', '(%d+)%%'],\n"
        "    ['time',    '(%d%d?):(%d%d)(?!%d)'],\n"
        "    ['neg',     '(?<!%w)-(%d+)'],\n"
        "    ['number',  '%d+'],\n"
        "]) -%}\n"
        "{%- if s.rule == 'money' -%}{%- set whole, cents = s.groups -%}{{ num(whole | int) }} dollars{{ ' and ' ~ num(cents | int) ~ ' cents' if cents else '' }}\n"
        "{%- elif s.rule == 'percent' -%}{{ num(s.groups[0] | int) }} percent\n"
        "{%- elif s.rule == 'time' -%}{%- set h, m = s.groups -%}{{ num(h | int) }} {{ num(m | int) }}\n"
        "{%- elif s.rule == 'neg' -%}minus {{ num(s.groups[0] | int) }}\n"
        "{%- elif s.rule == 'number' -%}{{ num(s.text | int) }}\n"
        "{%- else -%}{{ s.text }}\n"
        "{%- endif -%}\n"
        "{%- endfor -%}",
        {{"text", "It costs $3.50, 20% off, at 10:45, -5 degrees, 7 cats."}},
        "It costs three dollars and fifty cents, twenty percent off, at ten forty-five, minus five degrees, seven cats.", true);

    if (!g_python_mode) {
        test_template_error(t, "error: unclosed group",               "{{ tts_norm_scan('x', '(a') }}",        "expected ')' to close group", true);
        test_template_error(t, "error: unbalanced parenthesis",       "{{ tts_norm_scan('x', 'a)') }}",        "unbalanced ')'", true);
        test_template_error(t, "error: nothing to repeat",            "{{ tts_norm_scan('x', '*a') }}",        "nothing to repeat", true);
        test_template_error(t, "error: multiple quantifiers",         "{{ tts_norm_scan('x', 'a+?') }}",       "multiple quantifiers", true);
        test_template_error(t, "error: bad quantifier range",         "{{ tts_norm_scan('x', 'a{2,1}') }}",    "quantifier max is smaller than min", true);
        test_template_error(t, "error: repeated assertion",           "{{ tts_norm_scan('x', '%b+') }}",       "zero-width assertion cannot be repeated", true);
        test_template_error(t, "error: unknown class",                "{{ tts_norm_scan('x', '%q') }}",        "unknown escape '%q'", true);
        test_template_error(t, "error: unescaped bracket",            "{{ tts_norm_scan('x', 'a]') }}",        "unescaped ']'", true);
        test_template_error(t, "error: no named groups",              "{{ tts_norm_scan('x', '(?<n>a)') }}",   "unknown group type", true);
        test_template_error(t, "error: wide lookbehind",              "{{ tts_norm_scan('x', '(?<=ab)c') }}",  "lookbehind must contain exactly one codepoint matcher", true);
        test_template_error(t, "error: missing group in replacement", "{{ tts_norm_sub('x', '(a)', '%2') }}",  "group %2 does not exist", true);
        test_template_error(t, "error: bad rules",                    "{{ tts_norm_scan('x', 1) }}",           "rules must be a string, a dict or a list", true);
    }
}

// tts_dict(name, key): dictionaries of the model, see docs/tts-norm-patterns.md
// only available to task templates, like tts_norm_scan(); the dictionaries of test_tts_dicts() stand for the ones of a model
static void test_tts_dict(testing & t) {
    test_template(t, "tts_dict is defined for task templates",
        "{{ tts_dict is defined }}",
        json::object(), "True", true);

    test_template(t, "tts_dict returns the decoded JSON value",
        "{{ tts_dict('lex', 'hello') }}|{{ tts_dict('lex', 'read').VBD }}|{{ tts_dict('lex', 'read') is mapping }}|{{ tts_dict('lex', 'list')[1] + 1 }}",
        json::object(), "h@loU|rEd|True|3", true);

    test_template(t, "tts_dict returns none for a missing key",
        "{{ tts_dict('lex', 'nope') is none }}|{{ tts_dict('lex', 'hell') is none }}|{{ tts_dict('lex', 'hello!') is none }}|{{ tts_dict('lex', 'Hello') is none }}",
        json::object(), "True|True|True|True", true);

    test_template(t, "tts_dict first, last, empty and non-ASCII keys",
        "{{ tts_dict('lex', '') }}|{{ tts_dict('lex', 'Zed') }}|{{ tts_dict('lex', 'zoo') }}|{{ tts_dict('lex', '\xc3\xa9t\xc3\xa9') }}|{{ tts_dict('lex', '\xe6\x97\xa5') }}",
        json::object(), "empty|z3d|zu|ete|ni", true);

    test_template(t, "tts_dict null value is none, like a missing key",
        "{{ tts_dict('lex', 'null') is none }}",
        json::object(), "True", true);

    test_template(t, "tts_dict number outside the int64 range",
        "{{ tts_dict('lex', 'big') > 9000000000000000000 }}|{{ tts_dict('lex', 'big') is number }}",
        json::object(), "True|True", true);

    test_template(t, "tts_dict selects the dictionary by name",
        "{{ tts_dict('other', 'hello') }}|{{ tts_dict('other', 'zoo') is none }}|{{ tts_dict('empty', 'hello') is none }}",
        json::object(), "bonjour|True|True", true);

    test_template(t, "tts_dict perceptron-style score",
        "{%- set ws = [tts_dict('lex', 'w1'), tts_dict('lex', 'w2')] -%}"
        "{{ ws | map(attribute='a', default=0.0) | sum }}|{{ ws | map(attribute='b', default=0.0) | sum }}",
        json::object(), "1.75|-2.0", true);

    if (!g_python_mode) {
        test_template_error(t, "error: unknown dictionary",      "{{ tts_dict('nope', 'a') }}", "unknown dictionary 'nope'", true);
        test_template_error(t, "error: key must be a string",    "{{ tts_dict('lex', 1) }}",    "expected value of type", true);
        test_template_error(t, "error: missing argument",        "{{ tts_dict('lex') }}",       "expected between 2 and 2 arguments", true);
        test_template_error(t, "error: value is not JSON",       "{{ tts_dict('bad', 'json') }}", "parse error", true);
        test_template_error(t, "error: value nested too deep",   "{{ tts_dict('bad', 'deep') }}", "levels deep", true);

        t.test("a key without a value is an error", [](testing & t) {
            std::string value;
            bool thrown = false;
            try {
                common_tts_dict_find(common_tts_dict{{"a", "m"}, {"1"}}, "m", value);
            } catch (const std::exception &) {
                thrown = true;
            }
            t.assert_true("throws", thrown);
            t.assert_true("the first key still has its value", common_tts_dict_find(common_tts_dict{{"a", "m"}, {"1"}}, "a", value) && value == "1");
        });

        t.test("every key of a large dictionary is found", [](testing & t) {
            common_tts_dict dict;
            for (int i = 0; i < 1000; i++) {
                char key[16];
                snprintf(key, sizeof(key), "k%04d", i);
                dict.keys.push_back(key);
                dict.values.push_back(std::to_string(i));
            }
            bool ok = true;
            std::string value;
            for (int i = 0; i < 1000; i++) {
                ok = ok && common_tts_dict_find(dict, dict.keys[i], value) && value == std::to_string(i);
            }
            ok = ok && !common_tts_dict_find(dict, "k", value) && !common_tts_dict_find(dict, "k10000", value) && !common_tts_dict_find(dict, "a", value);
            t.assert_true("all found, none extra", ok);
        });

        // the GGUF is not trusted: with keys in any order, a hit must be an entry of the dictionary
        t.test("random keys in any order", [](testing & t) {
            static const char raw[] = "ab\t\n\xff\"{";
            const std::string alphabet(raw, sizeof(raw) - 1);
            std::mt19937 rng(42);
            auto random_str = [&](size_t max_len) {
                std::string res(rng() % (max_len + 1), '\0');
                for (auto & c : res) {
                    c = alphabet[rng() % alphabet.size()];
                }
                return res;
            };
            bool ok = true;
            for (int i = 0; i < 20000; i++) {
                common_tts_dict dict;
                const size_t n = rng() % 8;
                for (size_t j = 0; j < n; j++) {
                    dict.keys.push_back(random_str(2));
                    dict.values.push_back(std::to_string(j));
                }
                const std::string key = random_str(2);
                std::string value;
                if (common_tts_dict_find(dict, key, value)) {
                    bool found = false;
                    for (size_t j = 0; j < n; j++) {
                        found = found || (dict.keys[j] == key && dict.values[j] == value);
                    }
                    ok = ok && found;
                }
            }
            t.assert_true("every hit is an entry of the dictionary", ok);
        });
    }
}

// the ZONOS3 "tts" template spells out numbers in en, fr, de, es, it, pt, ja and zh, other languages pass through
static void test_tts_template_zonos3(testing & t) {
    std::string path = __FILE__;
    const size_t pos = path.find_last_of("/\\");
    path = (pos == std::string::npos ? std::string(".") : path.substr(0, pos)) + "/../models/templates/Zyphra-ZONOS3-Mini-tts.jinja";
    std::ifstream fs(path, std::ios_base::binary);
    if (!t.assert_true("template file is readable: " + path, fs.is_open())) {
        return;
    }
    const std::string tmpl((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());

    const std::vector<std::array<std::string, 3>> cases = {
        { "en", "I have 3 cats and 21 dogs.",                "I have three cats and twenty-one dogs." },
        { "en", "1,234,567 people, 1,2345 and 12345",        "one million two hundred thirty-four thousand five hundred sixty-seven people, one,two thousand three hundred forty-five and twelve thousand three hundred forty-five" },
        { "en", "$1, $0.99, $5.32 and $2.5 billion",         "one dollar, ninety-nine cents, five dollars and thirty-two cents and two point five billion dollars" },
        { "en", "\xe2\x82\xac" "20 and \xc2\xa3" "3.50",     "twenty euros and three pounds and fifty pence" },
        { "en", "3.5% then 10%",                             "three point five percent then ten percent" },
        { "en", "1st, 22nd, 103rd, 12th",                    "first, twenty-second, one hundred third, twelfth" },
        { "en", "in 1990, since 1905, by 2005, in 2000, from 1900, the 1990s, 1234 people",
                "in nineteen ninety, since nineteen oh five, by two thousand five, in two thousand, from nineteen hundred, the nineteen nineties, one thousand two hundred thirty-four people" },
        { "en", "at 3:30, 10:05 or 7:00, not 25:00",         "at three thirty, ten oh five or seven o'clock, not twenty-five:zero zero" },
        { "en", "pi is 3.14, it hit -5 today, range 10-20",  "pi is three point one four, it hit minus five today, range ten-twenty" },
        { "en", "agent 007 ran 5km with an mp3",             "agent zero zero seven ran five km with an mp three" },
        { "en", "caf\xc3\xa9 42.",                           "caf\xc3\xa9 forty-two." },
        { "",   "no language 42",                            "no language forty-two" },
        { "en", "no digits here",                            "no digits here" },
        { "ko", "3\xea\xb0\x9c",                                 "3\xea\xb0\x9c" },
        // other languages
        { "fr_fr", "J'ai 21 chats, 71 chiens, 80 oiseaux et 91 souris.",
                   "J'ai vingt et un chats, soixante et onze chiens, quatre-vingts oiseaux et quatre-vingt-onze souris." },
        { "fr", "200 ans, 2 345 678 habitants et 80 000 euros.",
                "deux cents ans, deux millions trois cent quarante-cinq mille six cent soixante-dix-huit habitants et quatre-vingt mille euros." },
        { "fr", "Ça coûte 5,32 €, hausse de 12,05 %.",
                "Ça coûte cinq euros et trente-deux centimes, hausse de douze virgule zéro cinq pour cent." },
        { "fr", "Le 1er mai, la 1re fois, le 21e siècle, à 15h30, à 1h ou à 21:05, -5 degrés.",
                "Le premier mai, la première fois, le vingt et unième siècle, à quinze heures trente, à une heure ou à vingt et une heures cinq, moins cinq degrés." },
        { "de", "21 Katzen, 101 Hunde, 1.234 Bücher, 1.000.000 Einwohner, im Jahr 1990.",
                "einundzwanzig Katzen, einhunderteins Hunde, eintausendzweihundertvierunddreißig Bücher, eine Million Einwohner, im Jahr neunzehnhundertneunzig." },
        { "fr", "2 000 000 €, 3 000 000 $ et 2 500 000 €.",
                "deux millions d'euros, trois millions de dollars et deux millions cinq cent mille euros." },
        { "es", "2.000.000 € y 1.000.000 $.", "dos millones de euros y un millón de dólares." },
        { "de", "Im Jahr 1990 waren 1500 Leute da.", "Im Jahr neunzehnhundertneunzig waren eintausendfünfhundert Leute da." },
        { "de", "5,32 € oder 1 €, plus 3,5 % um 15:30 Uhr, am 3.10.2024.",
                "fünf Euro und zweiunddreißig Cent oder ein Euro, plus drei Komma fünf Prozent um fünfzehn Uhr dreißig, am drei zehn zweitausendvierundzwanzig." },
        { "es", "100, 101, 21.000 personas, 2.500.000 habitantes, 21 €, a las 1:00, el 3.º y la 2ª vez.",
                "cien, ciento uno, veintiún mil personas, dos millones quinientos mil habitantes, veintiún euros, a las una en punto, el tercero y la segunda vez." },
        { "it", "21, 23, 28, 180, 3.003, 1.000.000 di euro, 5,32 €, all'1:00, l'11º e il 23º.",
                "ventuno, ventitré, ventotto, centottanta, tremilatré, un milione di euro, cinque euro e trentadue centesimi, all'una, l'undicesimo e il ventitreesimo." },
        { "pt_br", "101, 1.200, 1.234, R$ 5,32, às 2:00, o 1º e a 2ª vez.",
                   "cento e um, mil e duzentos, mil duzentos e trinta e quatro, cinco reais e trinta e dois centavos, às duas horas, o primeiro e a segunda vez." },
        { "ja", "3個、1000円、10000人、123456789人、1.5キロ、30%、$5、午後3:30、-5度、2024年。",
                "三個、千円、一万人、一億二千三百四十五万六千七百八十九人、一点五キロ、三十パーセント、五ドル、午後三時三十分、マイナス五度、二千二十四年。" },
        { "cmn", "10005人，115人，2000人，20000人，316，2:30，2002年，-5度，3.5%，$23。",
                 "一万零五人，一百一十五人，两千人，两万人，三百一十六，两点三十分，二零零二年，负五度，百分之三点五，二十三美元。" },
    };
    for (const auto & c : cases) {
        // same variables as common_chat_get_tts_prompt()
        const json vars = {
            {"messages", json::array({{{"role", "user"}, {"content", c[1]}}})},
            {"language", c[0]},
            {"voice",    ""},
        };
        test_template(t, c[0] + ": " + c[1], tmpl, vars, c[2], true);
    }
}

// the MiniMax Music 3 "tts" template: caption and lyrics cleanup of the diffusers pipeline (encoders.py), then the special-token prompt
static void test_tts_template_music3(testing & t) {
    std::string path = __FILE__;
    const size_t pos = path.find_last_of("/\\");
    path = (pos == std::string::npos ? std::string(".") : path.substr(0, pos)) + "/../models/templates/MiniMaxAI-MiniMax-Music3-tts.jinja";
    std::ifstream fs(path, std::ios_base::binary);
    if (!t.assert_true("template file is readable: " + path, fs.is_open())) {
        return;
    }
    const std::string tmpl((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());

    const std::vector<std::array<std::string, 2>> cases = {
        { "[Tags]\nGenre: acoustic pop. BPM: 96.\nVocals: soft female lead.\n[Lyrics]\n[verse]\nMorning light\n[chorus]\nSoftly",
          "<|im_start|><|caption_start|>Genre: acoustic pop. BPM: 96.\nVocals: soft female lead.<|caption_end|><|lyrics_start|>[start]\n[verse]\nMorning light\n[chorus]\nSoftly<|lyrics_end|><|im_end|><|audio_start|>" },
        // markdown, <|key value|> tags, inline and lowercased section tags
        { "[Tags]\n# Global Metadata\n- **bpm** is 92. *key* is E\n   ### h3 title\n---\n\n\n\xe2\x80\xa2 dot item\n    indented four\n<|genre  Blues Rock|> and <|solo|>\n**a **b** c**\n"
          "[Lyrics]\n[Verse] I'm learning how\n  [Pre-Chorus] [Bass Quartet]  text dropped\nline one [Chorus] line two ^ next",
          "<|im_start|><|caption_start|>Global Metadata\nbpm is 92. key is E\nh3 title\ndot item\nindented four\ngenre is Blues Rock and solo\na b c<|caption_end|>"
          "<|lyrics_start|>[start]\n[verse]\n[pre-chorus]\n[bass quartet]\nline one\n[chorus]\nline two\nnext<|lyrics_end|><|im_end|><|audio_start|>" },
    };
    for (const auto & c : cases) {
        // same variables as common_chat_get_tts_prompt()
        const json vars = {
            {"messages", json::array({{{"role", "user"}, {"content", c[0]}}})},
            {"language", ""},
            {"voice",    ""},
        };
        test_template(t, c[0], tmpl, vars, c[1], true);
    }
}

static void test_tts_template_phonon(testing & t) {
    std::string path = __FILE__;
    const size_t pos = path.find_last_of("/\\");
    path = (pos == std::string::npos ? std::string(".") : path.substr(0, pos)) + "/../models/templates/gradium-Phonon-tts.jinja";
    std::ifstream fs(path, std::ios_base::binary);
    if (!t.assert_true("template file is readable: " + path, fs.is_open())) {
        return;
    }
    const std::string tmpl((std::istreambuf_iterator<char>(fs)), std::istreambuf_iterator<char>());

    // language, text, expected prompt
    const std::vector<std::array<std::string, 3>> cases = {
        // sentence
        { "ja", "\xe5\xa4\xa9\xe6\xb0\x97\xe3\x81\x8c\xe7\xa9\x8f\xe3\x82\x84\xe3\x81\x8b\xe3\x81\xa0\xe3\x81\xa3\xe3\x81\x9f\xe3\x81\xae\xe3\x81\xa7\xe3\x80\x81\xe5\xb0\x8f\xe3\x81\x95\xe3\x81\xaa\xe8\x88\xb9\xe3\x81\xa7\xe5\xb3\xb6\xe3\x81\xb8\xe8\xa1\x8c\xe3\x81\x8d\xe3\x81\xbe\xe3\x81\x97\xe3\x81\x9f\xe3\x80\x82", "\xe5\xa4\xa9 \xe6\xb0\x97 \xe3\x81\x8c \xe7\xa9\x8f \xe3\x82\x84 \xe3\x81\x8b \xe3\x81\xa0 \xe3\x81\xa3 \xe3\x81\x9f \xe3\x81\xae \xe3\x81\xa7 \xe3\x80\x81 \xe5\xb0\x8f \xe3\x81\x95 \xe3\x81\xaa \xe8\x88\xb9 \xe3\x81\xa7 \xe5\xb3\xb6 \xe3\x81\xb8 \xe8\xa1\x8c \xe3\x81\x8d \xe3\x81\xbe \xe3\x81\x97 \xe3\x81\x9f \xe3\x80\x82" },
        // a text ending on a character gets a full stop
        { "ja", "\xe4\xbb\x8a\xe6\x97\xa5\xe3\x81\xaf\xe3\x81\xa8\xe3\x81\xa6\xe3\x82\x82\xe8\x89\xaf\xe3\x81\x84\xe5\xa4\xa9\xe6\xb0\x97\xe3\x81\xa7\xe3\x81\x99\xe3\x81\xad", "\xe4\xbb\x8a \xe6\x97\xa5 \xe3\x81\xaf \xe3\x81\xa8 \xe3\x81\xa6 \xe3\x82\x82 \xe8\x89\xaf \xe3\x81\x84 \xe5\xa4\xa9 \xe6\xb0\x97 \xe3\x81\xa7 \xe3\x81\x99 \xe3\x81\xad \xe3\x80\x82" },
        // spaces are dropped
        { "ja", "\xe6\x9d\xb1\xe4\xba\xac \xe3\x82\xbf\xe3\x83\xaf\xe3\x83\xbc\xe3\x81\xb8\xe8\xa1\x8c\xe3\x81\x93\xe3\x81\x86\xef\xbc\x81", "\xe6\x9d\xb1 \xe4\xba\xac \xe3\x82\xbf \xe3\x83\xaf \xe3\x83\xbc \xe3\x81\xb8 \xe8\xa1\x8c \xe3\x81\x93 \xe3\x81\x86 \xef\xbc\x81" },
        // runs of ASCII letters stay whole
        { "ja", "\xe3\x83\xa1\xe3\x83\xbc\xe3\x83\xab\xe3\x81\xaf" "ABC\xe3\x81\xab\xe9\x80\x81\xe3\x81\xa3\xe3\x81\xa6\xe3\x81\x8f\xe3\x81\xa0\xe3\x81\x95\xe3\x81\x84", "\xe3\x83\xa1 \xe3\x83\xbc \xe3\x83\xab \xe3\x81\xaf ABC \xe3\x81\xab \xe9\x80\x81 \xe3\x81\xa3 \xe3\x81\xa6 \xe3\x81\x8f \xe3\x81\xa0 \xe3\x81\x95 \xe3\x81\x84 \xe3\x80\x82" },
        // a point or comma between digits stays in the run
        { "JA", "\xe4\xbe\xa1\xe6\xa0\xbc\xe3\x81\xaf" "2.5\xe3\x83\x89\xe3\x83\xab\xe3\x81\xa8v1,500\xe3\x81\xa7\xe3\x81\x99", "\xe4\xbe\xa1 \xe6\xa0\xbc \xe3\x81\xaf 2.5 \xe3\x83\x89 \xe3\x83\xab \xe3\x81\xa8 v1,500 \xe3\x81\xa7 \xe3\x81\x99 \xe3\x80\x82" },
        // other languages pass through
        { "", "\xe4\xbb\x8a\xe6\x97\xa5\xe3\x81\xaf", "\xe4\xbb\x8a\xe6\x97\xa5\xe3\x81\xaf" },
        // other languages pass through
        { "en", "Hello there, 2.5 cats.", "Hello there, 2.5 cats." },
    };
    for (const auto & c : cases) {
        // same variables as common_chat_get_tts_prompt()
        const json vars = {
            {"messages", json::array({{{"role", "user"}, {"content", c[1]}}})},
            {"language", c[0]},
            {"voice",    ""},
        };
        test_template(t, c[0] + ": " + c[1], tmpl, vars, c[2], true);
    }
}

static void test_template_error_json(testing & t, const std::string & name, const std::string & tmpl, const json & vars, const std::string & expect) {
    t.test(name, [&tmpl, &vars, &expect](testing & t) {
        std::string error;
        try {
            jinja::lexer lexer;
            jinja::program ast = jinja::parse_from_tokens(lexer.tokenize(tmpl));
            jinja::context ctx(tmpl);
            jinja::global_from_json(ctx, vars, true);
            jinja::runtime runtime(ctx);
            runtime.gather_string_parts(runtime.execute(ast));
        } catch (const std::exception & e) {
            error = e.what();
        }
        t.assert_true("expected error: " + expect + ", got: " + error, error.find(expect) != std::string::npos);
    });
}

static void test_template_cpp(testing & t, const std::string & name, const std::string & tmpl, const json & vars, const std::string & expect, bool tts_norm) {
    t.test(name, [&tmpl, &vars, &expect, tts_norm](testing & t) {
        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(tmpl);

        jinja::program ast = jinja::parse_from_tokens(lexer_res);

        jinja::context ctx(tmpl);
        if (tts_norm) {
            common_chat_tts_norm_add_builtins(ctx, test_tts_dicts());
        }
        jinja::global_from_json(ctx, vars, true);

        jinja::runtime runtime(ctx);

        try {
            const jinja::value results = runtime.execute(ast);
            auto parts = runtime.gather_string_parts(results);

            std::string rendered;
            for (const auto & part : parts->as_string().parts) {
                rendered += part.val;
            }

            if (!t.assert_true("Template render mismatch", expect == rendered)) {
                t.log("Template: " + json(tmpl).dump());
                t.log("Expected: " + json(expect).dump());
                t.log("Actual  : " + json(rendered).dump());
            }
        } catch (const jinja::not_implemented_exception & e) {
            t.skip(e.what());
        }
    });
}

// keep this in-sync with https://github.com/huggingface/transformers/blob/main/src/transformers/utils/chat_template_utils.py
// note: we use SandboxedEnvironment instead of ImmutableSandboxedEnvironment to allow usage of in-place array methods like append() and pop()
static std::string py_script = R"(
import jinja2
import jinja2.ext as jinja2_ext
import json
import sys
from datetime import datetime
from jinja2.sandbox import SandboxedEnvironment

merged_input = json.loads(sys.stdin.buffer.read().decode("utf-8"))
tmpl = merged_input["tmpl"]
vars_json = merged_input["vars"]

env = SandboxedEnvironment(
    trim_blocks=True,
    lstrip_blocks=True,
    extensions=[jinja2_ext.loopcontrols],
)

def raise_exception(message):
    raise jinja2.exceptions.TemplateError(message)

env.filters["tojson"] = lambda x, ensure_ascii=False, indent=None, separators=None, sort_keys=False: json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
env.globals["strftime_now"] = lambda format: datetime.now().strftime(format)
env.globals["raise_exception"] = raise_exception

if merged_input.get("tts_norm_ref"):
    import importlib.util
    spec = importlib.util.spec_from_file_location("chat_tts_norm", merged_input["tts_norm_ref"])
    chat_tts_norm = importlib.util.module_from_spec(spec)
    sys.modules["chat_tts_norm"] = chat_tts_norm # required by dataclasses
    spec.loader.exec_module(chat_tts_norm)
    env.globals["tts_norm_scan"] = chat_tts_norm.tts_norm_scan
    env.globals["tts_norm_sub"] = chat_tts_norm.tts_norm_sub
    env.globals["tts_dict"] = chat_tts_norm.make_tts_dict(merged_input["tts_dicts"])

template = env.from_string(tmpl)
result = template.render(**vars_json)
sys.stdout.buffer.write(result.encode())
)";

// python reference of the TTS normalization patterns, relative to this file
static std::string tts_norm_ref_path() {
    std::string path = __FILE__;
    const size_t pos = path.find_last_of("/\\");
    return (pos == std::string::npos ? std::string(".") : path.substr(0, pos)) + "/../scripts/chat_tts_norm.py";
}

static void test_template_py(testing & t, const std::string & name, const std::string & tmpl, const json & vars, const std::string & expect, bool tts_norm, bool expect_error = false) {
    t.test(name, [&tmpl, &vars, &expect, tts_norm, expect_error](testing & t) {
        // Prepare arguments
        json merged;
        merged["tmpl"] = json(tmpl);
        merged["vars"] = vars;
        if (tts_norm) {
            merged["tts_norm_ref"] = tts_norm_ref_path();
            merged["tts_dicts"]    = json::object();
            for (const auto & d : *test_tts_dicts()) {
                merged["tts_dicts"][d.first] = {{"keys", d.second.keys}, {"values", d.second.values}};
            }
        }

#ifdef _WIN32
        const char * python_executable = "python.exe";
#else
        const char * python_executable = "python3";
#endif

        std::vector<std::string> args = {python_executable, "-c", py_script, };

        common_subproc subprocess;
        int options = subprocess_option_combined_stdout_stderr
                    | subprocess_option_no_window
                    | subprocess_option_inherit_environment
                    | subprocess_option_search_user_path;

        if (!subprocess.create(args, options)) {
            t.log("Failed to create subprocess");
            t.assert_true("subprocess creation", false);
            return;
        }
        FILE * p_stdin = subprocess.stdin_file();

        // Write input
        std::string input = merged.dump();
        auto written = fwrite(input.c_str(), 1, input.size(), p_stdin);
        if (written != input.size()) {
            t.log("Failed to write complete input to subprocess stdin");
            t.assert_true("subprocess stdin write", false);
            subprocess.close_stdin();
            subprocess.join();
            return;
        }
        fflush(p_stdin);
        subprocess.close_stdin(); // Close stdin to signal EOF to the Python process

        // Read output
        std::string output;
        char buffer[1024];
        FILE * p_stdout = subprocess.stdout_file();
        while (fgets(buffer, sizeof(buffer), p_stdout)) {
            output += buffer;
        }

        int process_return = subprocess.join();

        if ((expect_error && process_return == 0) || (!expect_error && process_return != 0)) {
            t.log("Python script failed with exit code: " + std::to_string(process_return));
            t.log("Output: " + output);
            t.assert_true("python execution", false);
            return;
        }

        // Exact output rendering is not important when we expect an error
        if (!expect_error && !t.assert_true("Template render mismatch", expect == output)) {
            t.log("Template: " + json(tmpl).dump());
            t.log("Expected: " + json(expect).dump());
            t.log("Python  : " + json(output).dump());
        }
    });
}

static void test_template(testing & t, const std::string & name, const std::string & tmpl, const json & vars, const std::string & expect, bool tts_norm) {
    if (g_python_mode) {
        test_template_py(t, name, tmpl, vars, expect, tts_norm);
    } else {
        test_template_cpp(t, name, tmpl, vars, expect, tts_norm);
    }
}

static void test_template_error(testing & t, const std::string & name, const std::string & tmpl, const std::string & expect, bool tts_norm) {
    if (g_python_mode) {
        test_template_py(t, name, tmpl, json::object(), expect, tts_norm, /* expect_error */ true);
    } else {
        t.test(name, [&tmpl, &expect, tts_norm](testing & t) {
            std::string error;
            try {
                jinja::lexer lexer;
                jinja::program ast = jinja::parse_from_tokens(lexer.tokenize(tmpl));
                jinja::context ctx(tmpl);
                if (tts_norm) {
                    common_chat_tts_norm_add_builtins(ctx, test_tts_dicts());
                }
                jinja::runtime runtime(ctx);
                runtime.gather_string_parts(runtime.execute(ast));
            } catch (const std::exception & e) {
                error = e.what();
            }
            t.assert_true("expected error: " + expect + ", got: " + error, error.find(expect) != std::string::npos);
        });
    }
}

//
// fuzz tests to ensure no crashes occur on malformed inputs
//

constexpr int JINJA_FUZZ_ITERATIONS = 100;

// Helper to generate random string
static std::string random_string(std::mt19937 & rng, size_t max_len) {
    static const char charset[] = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_";
    std::uniform_int_distribution<size_t> len_dist(0, max_len);
    std::uniform_int_distribution<size_t> char_dist(0, sizeof(charset) - 2);
    size_t len = len_dist(rng);
    std::string result;
    result.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        result += charset[char_dist(rng)];
    }
    return result;
}

// Helper to execute a fuzz test case - returns true if no crash occurred
static bool fuzz_test_template(const std::string & tmpl, const json & vars) {
    try {
        // printf("Fuzz testing template: %s\n", tmpl.c_str());
        jinja::lexer lexer;
        auto lexer_res = lexer.tokenize(tmpl);
        jinja::program ast = jinja::parse_from_tokens(lexer_res);
        jinja::context ctx(tmpl);
        jinja::global_from_json(ctx, vars, true);
        jinja::runtime runtime(ctx);
        const jinja::value results = runtime.execute(ast);
        runtime.gather_string_parts(results);
        return true; // success
    } catch (const std::exception &) {
        return true; // exception is acceptable, not a crash
    } catch (...) {
        return true; // any exception is acceptable, not a crash
    }
}

static void test_fuzzing(testing & t) {
    const int num_iterations = JINJA_FUZZ_ITERATIONS;
    const unsigned int seed = 42; // fixed seed for reproducibility
    std::mt19937 rng(seed);

    // Distribution helpers
    std::uniform_int_distribution<int> choice_dist(0, 100);
    std::uniform_int_distribution<int> int_dist(-1000, 1000);
    std::uniform_int_distribution<size_t> idx_dist(0, 1000);

    // Template fragments for fuzzing
    const std::vector<std::string> var_names = {
        "x", "y", "z", "arr", "obj", "items", "foo", "bar", "undefined_var",
        "none", "true", "false", "None", "True", "False"
    };
    const std::vector<std::string> filters = {
        "length", "first", "last", "reverse", "sort", "unique", "join", "upper", "lower",
        "trim", "default", "tojson", "string", "int", "float", "abs", "list", "dictsort"
    };
    const std::vector<std::string> builtins = {
        "range", "len", "dict", "list", "join", "str", "int", "float", "namespace"
    };

    t.test("out of bound array access", [&](testing & t) {
        for (int i = 0; i < num_iterations; ++i) {
            int idx = int_dist(rng);
            std::string tmpl = "{{ arr[" + std::to_string(idx) + "] }}";
            json vars = {{"arr", json::array({1, 2, 3})}};
            t.assert_true("should not crash", fuzz_test_template(tmpl, vars));
        }
    });

    t.test("non-existing variables", [&](testing & t) {
        for (int i = 0; i < num_iterations; ++i) {
            std::string var = random_string(rng, 20);
            std::string tmpl = "{{ " + var + " }}";
            json vars = json::object(); // empty context
            t.assert_true("should not crash", fuzz_test_template(tmpl, vars));
        }
    });

    t.test("non-existing nested attributes", [&](testing & t) {
        for (int i = 0; i < num_iterations; ++i) {
            std::string var1 = var_names[choice_dist(rng) % var_names.size()];
            std::string var2 = random_string(rng, 10);
            std::string var3 = random_string(rng, 10);
            std::string tmpl = "{{ " + var1 + "." + var2 + "." + var3 + " }}";
            json vars = {{var1, {{"other", 123}}}};
            t.assert_true("should not crash", fuzz_test_template(tmpl, vars));
        }
    });

    t.test("invalid filter arguments", [&](testing & t) {
        for (int i = 0; i < num_iterations; ++i) {
            std::string filter = filters[choice_dist(rng) % filters.size()];
            int val = int_dist(rng);
            std::string tmpl = "{{ " + std::to_string(val) + " | " + filter + " }}";
            json vars = json::object();
            t.assert_true("should not crash", fuzz_test_template(tmpl, vars));
        }
    });

    t.test("chained filters on various types", [&](testing & t) {
        for (int i = 0; i < num_iterations; ++i) {
            std::string f1 = filters[choice_dist(rng) % filters.size()];
            std::string f2 = filters[choice_dist(rng) % filters.size()];
            std::string var = var_names[choice_dist(rng) % var_names.size()];
            std::string tmpl = "{{ " + var + " | " + f1 + " | " + f2 + " }}";
            json vars = {
                {"x", 42},
                {"y", "hello"},
                {"arr", json::array({1, 2, 3})},
                {"obj", {{"a", 1}, {"b", 2}}},
                {"items", json::array({"a", "b", "c"})}
            };
            t.assert_true("should not crash", fuzz_test_template(tmpl, vars));
        }
    });

    t.test("invalid builtin calls", [&](testing & t) {
        for (int i = 0; i < num_iterations; ++i) {
            std::string builtin = builtins[choice_dist(rng) % builtins.size()];
            std::string arg;
            int arg_type = choice_dist(rng) % 4;
            switch (arg_type) {
                case 0: arg = "\"not a number\""; break;
                case 1: arg = "none"; break;
                case 2: arg = std::to_string(int_dist(rng)); break;
                case 3: arg = "[]"; break;
            }
            std::string tmpl = "{{ " + builtin + "(" + arg + ") }}";
            json vars = json::object();
            t.assert_true("should not crash", fuzz_test_template(tmpl, vars));
        }
    });

    t.test("macro edge cases", [&](testing & t) {
        // Macro with no args called with args
        t.assert_true("macro no args with args", fuzz_test_template(
            "{% macro foo() %}hello{% endmacro %}{{ foo(1, 2, 3) }}",
            json::object()
        ));

        // Macro with args called with no args
        t.assert_true("macro with args no args", fuzz_test_template(
            "{% macro foo(a, b, c) %}{{ a }}{{ b }}{{ c }}{% endmacro %}{{ foo() }}",
            json::object()
        ));

        // Recursive macro reference
        t.assert_true("recursive macro", fuzz_test_template(
            "{% macro foo(n) %}{% if n > 0 %}{{ foo(n - 1) }}{% endif %}{% endmacro %}{{ foo(5) }}",
            json::object()
        ));

        // Nested macro definitions
        for (int i = 0; i < num_iterations / 10; ++i) {
            std::string tmpl = "{% macro outer() %}{% macro inner() %}x{% endmacro %}{{ inner() }}{% endmacro %}{{ outer() }}";
            t.assert_true("nested macro", fuzz_test_template(tmpl, json::object()));
        }
    });

    t.test("empty and none operations", [&](testing & t) {
        const std::vector<std::string> empty_tests = {
            "{{ \"\" | first }}",
            "{{ \"\" | last }}",
            "{{ [] | first }}",
            "{{ [] | last }}",
            "{{ none.attr }}",
            "{{ none | length }}",
            "{{ none | default('fallback') }}",
            "{{ {} | first }}",
            "{{ {} | dictsort }}",
        };
        for (const auto & tmpl : empty_tests) {
            t.assert_true("empty/none: " + tmpl, fuzz_test_template(tmpl, json::object()));
        }
    });

    t.test("arithmetic edge cases", [&](testing & t) {
        const std::vector<std::string> arith_tests = {
            "{{ 1 / 0 }}",
            "{{ 1 // 0 }}",
            "{{ 1 % 0 }}",
            "{{ 999999999999999999 * 999999999999999999 }}",
            "{{ -999999999999999999 - 999999999999999999 }}",
            "{{ 1.0 / 0.0 }}",
            "{{ 0.0 / 0.0 }}",
        };
        for (const auto & tmpl : arith_tests) {
            t.assert_true("arith: " + tmpl, fuzz_test_template(tmpl, json::object()));
        }
    });

    t.test("deeply nested structures", [&](testing & t) {
        // Deeply nested loops
        for (int depth = 1; depth <= 10; ++depth) {
            std::string tmpl;
            for (int d = 0; d < depth; ++d) {
                tmpl += "{% for i" + std::to_string(d) + " in arr %}";
            }
            tmpl += "x";
            for (int d = 0; d < depth; ++d) {
                tmpl += "{% endfor %}";
            }
            json vars = {{"arr", json::array({1, 2})}};
            t.assert_true("nested loops depth " + std::to_string(depth), fuzz_test_template(tmpl, vars));
        }

        // Deeply nested conditionals
        for (int depth = 1; depth <= 10; ++depth) {
            std::string tmpl;
            for (int d = 0; d < depth; ++d) {
                tmpl += "{% if true %}";
            }
            tmpl += "x";
            for (int d = 0; d < depth; ++d) {
                tmpl += "{% endif %}";
            }
            t.assert_true("nested ifs depth " + std::to_string(depth), fuzz_test_template(tmpl, json::object()));
        }
    });

    t.test("special characters in strings", [&](testing & t) {
        const std::vector<std::string> special_tests = {
            "{{ \"}{%\" }}",
            "{{ \"}}{{\" }}",
            "{{ \"{%%}\" }}",
            "{{ \"\\n\\t\\r\" }}",
            "{{ \"'\\\"'\" }}",
            "{{ \"hello\\x00world\" }}",
        };
        for (const auto & tmpl : special_tests) {
            t.assert_true("special: " + tmpl, fuzz_test_template(tmpl, json::object()));
        }
    });

    t.test("random template generation", [&](testing & t) {
        const std::vector<std::string> fragments = {
            "{{ x }}", "{{ y }}", "{{ arr }}", "{{ obj }}",
            "{% if true %}a{% endif %}",
            "{% if false %}b{% else %}c{% endif %}",
            "{% for i in arr %}{{ i }}{% endfor %}",
            "{{ x | length }}", "{{ x | first }}", "{{ x | default(0) }}",
            "{{ x + y }}", "{{ x - y }}", "{{ x * y }}",
            "{{ x == y }}", "{{ x != y }}", "{{ x > y }}",
            "{{ range(3) }}", "{{ \"hello\" | upper }}",
            "text", " ", "\n",
        };

        for (int i = 0; i < num_iterations; ++i) {
            std::string tmpl;
            int num_frags = choice_dist(rng) % 10 + 1;
            for (int f = 0; f < num_frags; ++f) {
                tmpl += fragments[choice_dist(rng) % fragments.size()];
            }
            json vars = {
                {"x", int_dist(rng)},
                {"y", int_dist(rng)},
                {"arr", json::array({1, 2, 3})},
                {"obj", {{"a", 1}, {"b", 2}}}
            };
            t.assert_true("random template #" + std::to_string(i), fuzz_test_template(tmpl, vars));
        }
    });

    t.test("malformed templates (should error, not crash)", [&](testing & t) {
        const std::vector<std::string> malformed = {
            "",
            "{{ x",
            "{% if %}",
            "{% for %}",
            "{% for x in %}",
            "{% endfor %}",
            "{% endif %}",
            "{{ | filter }}",
            "{% if x %}", // unclosed
            "{% for i in x %}", // unclosed
            "{{ x | }}",
            "{% macro %}{% endmacro %}",
            "{{{{",
            "}}}}",
            "{%%}",
            "{% set %}",
            "{% set x %}",
        };
        for (const auto & tmpl : malformed) {
            t.assert_true("malformed: " + tmpl, fuzz_test_template(tmpl, json::object()));
        }
        std::string tmpl = "{% for message in messages %}{{ message.role | string }} : {{ message.content if ('content' in message and message.content is not none) }}{% endfor %";
        while (tmpl.length() > 0) {
            t.assert_true("malformed: " + tmpl, fuzz_test_template(tmpl, json::object()));
            tmpl.pop_back();
        }
    });

    t.test("type coercion edge cases", [&](testing & t) {
        for (int i = 0; i < num_iterations; ++i) {
            int op_choice = choice_dist(rng) % 6;
            std::string op;
            switch (op_choice) {
                case 0: op = "+"; break;
                case 1: op = "-"; break;
                case 2: op = "*"; break;
                case 3: op = "/"; break;
                case 4: op = "=="; break;
                case 5: op = "~"; break; // string concat
            }

            std::string left_var = var_names[choice_dist(rng) % var_names.size()];
            std::string right_var = var_names[choice_dist(rng) % var_names.size()];
            std::string tmpl = "{{ " + left_var + " " + op + " " + right_var + " }}";

            json vars = {
                {"x", 42},
                {"y", "hello"},
                {"z", 3.14},
                {"arr", json::array({1, 2, 3})},
                {"obj", {{"a", 1}}},
                {"items", json::array()},
                {"foo", nullptr},
                {"bar", true}
            };
            t.assert_true("type coercion: " + tmpl, fuzz_test_template(tmpl, vars));
        }
    });

    t.test("fuzz builtin functions", [&](testing & t) {
        // pair of (type_name, builtin_name)
        std::vector<std::pair<std::string, std::string>> builtins;
        auto add_fns = [&](std::string type_name, const jinja::func_builtins & added) {
            for (const auto & it : added) {
                builtins.push_back({type_name, it.first});
            }
        };
        add_fns("global", jinja::global_builtins());
        add_fns("int",    jinja::value_int_t(0).get_builtins());
        add_fns("float",  jinja::value_float_t(0.0f).get_builtins());
        add_fns("string", jinja::value_string_t().get_builtins());
        add_fns("array",  jinja::value_array_t().get_builtins());
        add_fns("object", jinja::value_object_t().get_builtins());

        const int max_args = 5;
        const std::vector<std::string> kwarg_names = {
            "base", "attribute", "default", "reverse", "case_sensitive", "by", "safe", "chars", "separators", "sort_keys", "indent", "ensure_ascii",
        };

        // Generate random argument values
        auto gen_random_arg = [&]() -> std::string {
            int type = choice_dist(rng) % 8;
            switch (type) {
                case 0: return std::to_string(int_dist(rng));           // int
                case 1: return std::to_string(int_dist(rng)) + ".5";    // float
                case 2: return "\"" + random_string(rng, 10) + "\"";    // string
                case 3: return "true";                                   // bool true
                case 4: return "false";                                  // bool false
                case 5: return "none";                                   // none
                case 6: return "[1, 2, 3]";                              // array
                case 7: return "{\"a\": 1}";                             // object
                default: return "0";
            }
        };

        for (int i = 0; i < num_iterations; ++i) {
            // Pick a random builtin
            auto & [type_name, fn_name] = builtins[choice_dist(rng) % builtins.size()];

            // Generate random number of args
            int num_args = choice_dist(rng) % (max_args + 1);
            std::string args_str;
            for (int a = 0; a < num_args; ++a) {
                if (a > 0) args_str += ", ";
                // Sometimes use keyword args
                if (choice_dist(rng) % 3 == 0 && !kwarg_names.empty()) {
                    std::string kwarg = kwarg_names[choice_dist(rng) % kwarg_names.size()];
                    args_str += kwarg + "=" + gen_random_arg();
                } else {
                    args_str += gen_random_arg();
                }
            }

            std::string tmpl;
            if (type_name == "global") {
                // Global function call
                tmpl = "{{ " + fn_name + "(" + args_str + ") }}";
            } else {
                // Method call on a value
                std::string base_val;
                if (type_name == "int") {
                    base_val = std::to_string(int_dist(rng));
                } else if (type_name == "float") {
                    base_val = std::to_string(int_dist(rng)) + ".5";
                } else if (type_name == "string") {
                    base_val = "\"test_string\"";
                } else if (type_name == "array") {
                    base_val = "[1, 2, 3, \"a\", \"b\"]";
                } else if (type_name == "object") {
                    base_val = "{\"x\": 1, \"y\": 2}";
                } else {
                    base_val = "x";
                }
                tmpl = "{{ " + base_val + "." + fn_name + "(" + args_str + ") }}";
            }

            json vars = {
                {"x", 42},
                {"y", "hello"},
                {"arr", json::array({1, 2, 3})},
                {"obj", {{"a", 1}, {"b", 2}}}
            };

            t.assert_true("builtin " + type_name + "." + fn_name + " #" + std::to_string(i), fuzz_test_template(tmpl, vars));
        }
    });

    t.test("tojson ensure_ascii=true with invalid utf-8", [&](testing & t) {
        t.assert_true("invalid utf-8 does not crash",
            fuzz_test_template(
                "{{ data|tojson(ensure_ascii=true) }}",
                {{"data", std::string("hello\xfe\xffworld")}}
            ));
    });
}
