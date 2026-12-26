// Test suite for scheduler and backend behavior

// Towards formalized scheduling behavior:
// - a single inference pass can run on several backends. The subset of nodes running on a single backend is a split
// - synchronous backends:
//      - explicit synchronization (ggml_backend_synchronize()) is required between each operation
// - asynchronous backends:
//      - Activations from one split can be copied asynchronously to the next (output of split N -> input of split N+1)
//      - Several scheduling patterns must be supported by async backends. The scheduler may:
//          - not explicitly synchronize between CPU->backend memcpy and graph execution on backend
//          - dispatch several parallel memcpys to the same backend at once
//          - schedule splits without inputs at any point in the graph

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <limits>
#include <map>
#include <random>
#include <set>
#include <string>
#include <vector>



enum test_result {
    TEST_FAIL = 0,
    TEST_OK   = 1,
    TEST_SKIP = 2, // in case a backend does not support a required OP (e.g. OP_SLEEP)
};

// global counters for pass/fail/skip
static int n_ok   = 0;
static int n_skip = 0;
static int n_test = 0;

// default silent on success; --verbose / -v prints progress
static bool print_log = false;

GGML_ATTRIBUTE_FORMAT(1, 2)
static void log_maybe(const char * fmt, ...) {
    if (!print_log) {
        return;
    }

    va_list args;
    va_start(args, fmt);
    vprintf(fmt, args);
    va_end(args);
}

// pretty-print helpers start
static constexpr int status_column = 82; // for ok/fail column alignment
static int  case_len = 0;
static char case_label[256]; // max length of a case label

static void case_end(test_result res) {
    n_ok   += res == TEST_OK;
    n_skip += res == TEST_SKIP;
    n_test++;

    if (res != TEST_FAIL && !print_log) {
        case_len = 0;
        return;
    }

    if (case_len == 0) {
        case_len = printf("  %s", case_label);
    }

    const char * status = "FAIL";
    if (res == TEST_OK) {
        status = "OK";
    } else if (res == TEST_SKIP) {
        status = "SKIP";
    }

    printf("%*s%s\n", std::max(1, status_column - case_len), "", status);
    case_len = 0;
}

static void vnote(const char * fmt, va_list args) {
    if (case_len != 0) {
        printf("\n");
    }
    printf("    ");
    vprintf(fmt, args);
    printf("\n");

    case_len = 0;
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static void note(const char * fmt, ...) {
    if (!print_log) {
        return;
    }

    va_list args;
    va_start(args, fmt);
    vnote(fmt, args);
    va_end(args);
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static test_result fail(const char * fmt, ...) {
    if (case_len == 0) {
        case_len = printf("  %s", case_label);
    }

    va_list args;
    va_start(args, fmt);
    vnote(fmt, args);
    va_end(args);

    return TEST_FAIL;
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static test_result skip(const char * fmt, ...) {
    if (print_log) {
        va_list args;
        va_start(args, fmt);
        vnote(fmt, args);
        va_end(args);
    }

    return TEST_SKIP;
}

GGML_ATTRIBUTE_FORMAT(1, 2)
static void case_begin(const char * fmt, ...) {
    va_list args;
    va_start(args, fmt);
    vsnprintf(case_label, sizeof(case_label), fmt, args);
    va_end(args);

    if (print_log) {
        case_len = printf("  %s", case_label);
        fflush(stdout);
    } else {
        case_len = 0;
    }
}
// pretty-print helpers end


// NB: the last backend passed has to be the CPU backend (cf. ggml_backend_sched_new)
static ggml_backend_sched_ptr create_test_scheduler(std::vector<ggml_backend_t> backends, size_t graph_size,
        bool use_device_host_buft, bool parallel = false) {

    std::vector<ggml_backend_buffer_type_t> bufts(backends.size());
    for (size_t b = 0; b < backends.size(); b++) {
        bufts[b] = ggml_backend_get_default_buffer_type(backends[b]);
    }

    // pinned memory for the CPU backend (always required to be the last backend) enables async copies to other devices
    // the host buffer type comes from the first backend, (cf. llama_context::llama_context())
    if (use_device_host_buft) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[0]));
        if (host != nullptr) {
            bufts.back() = host;
        }
    }

    return ggml_backend_sched_ptr(ggml_backend_sched_new(backends.data(), bufts.data(), (int) backends.size(),
                graph_size, parallel, /*op_offload =*/ false));
}

// the nodes of the graph together with the backend each of them is assigned to
struct helper_graph {
    ggml_cgraph *              gf;
    std::vector<ggml_tensor *> nodes;
    std::vector<int>           backend_id;

    helper_graph(ggml_context * ctx, size_t graph_size) : gf(ggml_new_graph_custom(ctx, graph_size, /*grads =*/ false)) {}

    ggml_tensor * add(ggml_tensor * node, int backend) {
        nodes.push_back(node);
        backend_id.push_back(backend);
        ggml_build_forward_expand(gf, node);

        return node;
    }
};

struct helper_check {
    ggml_tensor * tensor;   // Tensor for which to check the data.
    float         expected; // The expected value that the tensor data should have after graph execution.
};

// asks whether the backend implements the op, independent of where the sources of this node currently live.
static bool backend_supports_op(ggml_backend_t backend, const ggml_tensor * node) {
    ggml_init_params params = {
        /*.mem_size   =*/ GGML_MAX_SRC*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor probe = *node;
    probe.buffer   = nullptr;
    probe.view_src = nullptr;
    probe.data     = nullptr;

    for (ggml_tensor *& src : probe.src) {
        if (src != nullptr) {
            src = ggml_dup_tensor(ctx.get(), src);
        }
    }

    return ggml_backend_supports_op(backend, &probe);
}

// executes the graph, then checks the number of splits and the results
static test_result run_and_check(ggml_backend_sched_t sched, const helper_graph & g,
        const std::vector<ggml_backend_t> & backends, const std::vector<helper_check> & checks, int64_t ne) {

    // ggml_backend_sched_set_tensor_backend does not validate the op, an unsupported one would abort inside the backend
    for (size_t i = 0; i < g.nodes.size(); i++) {
        ggml_backend_t backend = backends[g.backend_id[i]];
        if (!backend_supports_op(backend, g.nodes[i])) {
            return skip("%s does not support %s", ggml_backend_name(backend), ggml_op_name(g.nodes[i]->op));
        }
    }

    // to later check if any further graph logic alters the number of splits
    int n_splits_expected = g.nodes.empty() ? 0 : 1;
    for (size_t i = 1; i < g.backend_id.size(); i++) {
        n_splits_expected += g.backend_id[i] != g.backend_id[i - 1];
    }

    ggml_backend_sched_reset(sched);
    for (size_t i = 0; i < g.nodes.size(); i++) {
        ggml_backend_sched_set_tensor_backend(sched, g.nodes[i], backends[g.backend_id[i]]);
    }

    if (!ggml_backend_sched_alloc_graph(sched, g.gf)) {
        return fail("failed to allocate the graph");
    }

    if (ggml_backend_sched_graph_compute(sched, g.gf) != GGML_STATUS_SUCCESS) {
        return fail("failed to compute the graph");
    }

    const int n_splits = ggml_backend_sched_get_n_splits(sched);
    if (n_splits != n_splits_expected) {
        return fail("n_splits = %d, expected %d, each split consisting of just a single node", n_splits, n_splits_expected);
    }

    std::vector<float> data(ne);
    for (const helper_check & c : checks) {
        ggml_backend_tensor_get(c.tensor, data.data(), 0, ggml_nbytes(c.tensor));
        for (int64_t i = 0; i < ne; i++) {
            if (data[i] != c.expected) {
                return fail("%s[%" PRId64 "] = %f, expected %f", ggml_get_name(c.tensor), i, data[i], c.expected);
            }
        }
    }

    return TEST_OK;
}

// helper struct for inputless splits, and constants like 0 and 1
struct backend_consts {
    // the buffers are declared after the contexts, so that they are released first
    std::vector<ggml_context_ptr>        ctxs;
    std::vector<ggml_backend_buffer_ptr> bufs;
    std::vector<ggml_tensor *>           zero;
    std::vector<ggml_tensor *>           one;

    backend_consts(const std::vector<ggml_backend_t> & backends, int64_t ne) {
        std::vector<float> data(ne);

        for (size_t b = 0; b < backends.size(); b++) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx = ggml_init(params);

            ggml_tensor * z = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
            ggml_format_name(z, "zero_%s", ggml_backend_name(backends[b]));

            ggml_tensor * o = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne);
            ggml_format_name(o, "one_%s", ggml_backend_name(backends[b]));

            ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backends[b]);
            GGML_ASSERT(buf != nullptr);

            std::fill(data.begin(), data.end(), 0.0f);
            ggml_backend_tensor_set(z, data.data(), 0, ggml_nbytes(z));

            std::fill(data.begin(), data.end(), 1.0f);
            ggml_backend_tensor_set(o, data.data(), 0, ggml_nbytes(o));

            ctxs.emplace_back(ctx);
            bufs.emplace_back(buf);
            zero.push_back(z);
            one.push_back(o);
        }
    }
};

// TODO add tests for the auto-assign logic of nodes to backends of the scheduler. Possible tests:
// - test of CPU backend with any other backend. Expectation is that GEMM-nodes (usually the first accelerated components) are assigned to the non-CPU backend
// - test of the property that tensor location influences backend assignment.
// - test of neighbor propagation logic? 3 nodes, with the middle one initially on CPU, moved to the other backend?


static test_result test_inplace_placement(ggml_backend_t gpu, ggml_backend_t cpu, bool use_device_host_buft) {
    const size_t n = 32;
    const size_t graph_size = 16;
    backend_consts inputs({ gpu, cpu }, n);
    auto sched = create_test_scheduler({ gpu, cpu }, graph_size, use_device_host_buft);
    ggml_context_ptr ctx(ggml_init({ ggml_graph_overhead_custom(graph_size, false) + graph_size * ggml_tensor_overhead(), nullptr, true }));
    ggml_cgraph * graph = ggml_new_graph_custom(ctx.get(), graph_size, false);

    ggml_tensor * base = ggml_add(ctx.get(), inputs.one[1], inputs.one[1]);
    ggml_tensor * mask = ggml_add(ctx.get(), inputs.zero[0], inputs.one[0]);
    ggml_tensor * sum  = ggml_add_inplace(ctx.get(), base, mask);
    if (!backend_supports_op(gpu, mask)) {
        return skip("device does not support ADD");
    }
    ggml_build_forward_expand(graph, sum);
    ggml_backend_sched_set_tensor_backend(sched.get(), base, cpu);
    ggml_backend_sched_set_tensor_backend(sched.get(), mask, gpu);
    if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) {
        return fail("failed to allocate the graph");
    }

    ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), sum);
    if (!ggml_backend_supports_buft(backend, ggml_backend_buffer_get_type(sum->buffer))) {
        return fail("%s cannot write the in-place result in %s", ggml_backend_name(backend), ggml_backend_buffer_name(sum->buffer));
    }
    if (ggml_backend_sched_graph_compute(sched.get(), graph) != GGML_STATUS_SUCCESS) {
        return fail("failed to compute the graph");
    }
    float data[n];
    ggml_backend_tensor_get(base, data, 0, sizeof(data));
    for (float value : data) {
        if (value != 3.0f) {
            return fail("expected the in-place result 3, got %f", value);
        }
    }
    return TEST_OK;
}

// stress test: a tensor is incremented and sent back and forth between the backends in a ping-pong pattern.
// One pass pairs every backend a with every other backend b via nested loops.
// The counter is brought to a, then bounced to b and back for every partner in turn.
// So one pass copies an activation across every ordered pair of backends.
// Every lap runs two passes: one where the nodes add the constant 1, one where they add a user input
// from the CPU backend, so that every transition is tested with and without an input next to the activation.
// The input values come from a fixed seed.
static test_result stress_test_linked_list(const std::vector<ggml_backend_t> & backends, int n_laps,
        int64_t tensor_len, bool use_device_host_buft) {
    const int n_backends = (int) backends.size();

    // per pass and backend a: one node to bring the counter to a, then two per partner for the ping-pong
    const int n_nodes_pass = n_backends*(2*n_backends - 1);
    const int n_nodes      = 2*n_laps*n_nodes_pass;
    const int n_inputs     = n_laps*n_nodes_pass; // one per node of the pass that takes user inputs

    // initial pseudo-random value draw so that the expected result is known before graph execution
    std::mt19937                       rng(42);
    std::uniform_int_distribution<int> draw_value(1, 10000);

    std::vector<int> input_value(n_inputs); // random values store
    int64_t          sum_inputs = 0;

    for (int i = 0; i < n_inputs; i++) {
        input_value[i] = draw_value(rng);
        sum_inputs    += input_value[i];
    }

    // see sched->hash_set FIXME, the set has to hold the nodes and the leafs: two constants per backend
    // plus the user inputs
    const size_t graph_size = n_nodes + 2*n_backends + n_inputs;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    // the user inputs all live on the CPU backend, with the same buffer type the scheduler uses for it
    ggml_init_params params_input = {
        /*.mem_size   =*/ n_inputs*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr        ctx_input(ggml_init(params_input));
    ggml_backend_buffer_ptr buf_input;

    std::vector<ggml_tensor *> input(n_inputs);
    for (int i = 0; i < n_inputs; i++) {
        input[i] = ggml_new_tensor_1d(ctx_input.get(), GGML_TYPE_F32, tensor_len);
        ggml_format_name(input[i], "input%d", i);
        ggml_set_input(input[i]);
    }

    // the inputs follow the buffer type the scheduler uses for the CPU backend (cf. create_test_scheduler)
    ggml_backend_buffer_type_t buft = ggml_backend_get_default_buffer_type(backends.back());
    if (use_device_host_buft) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backends[0]));
        if (host != nullptr) {
            buft = host;
        }
    }

    buf_input.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_input.get(), buft));
    GGML_ASSERT(buf_input != nullptr);

    // write inputs before graph execution
    std::vector<float> data(tensor_len);
    for (int i = 0; i < n_inputs; i++) {
        std::fill(data.begin(), data.end(), float(input_value[i]));
        ggml_backend_tensor_set(input[i], data.data(), 0, ggml_nbytes(input[i]));
    }

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (n_nodes + 2)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    int64_t       sum = 0;
    ggml_tensor * out = nullptr;

    int i = 0; // next user input to consume

    // increments the counter on backend b, which makes the scheduler copy it there from the previous backend
    auto step = [&](int b, bool with_input) {
        ggml_tensor * src = out == nullptr ? consts.zero[b] : out;

        if (with_input) {
            out = g.add(ggml_add(ctx_compute.get(), src, input[i]), b);
            i++;
        } else {
            out  = g.add(ggml_add(ctx_compute.get(), src, consts.one[b]), b);
            sum += 1;
        }
    };

    for (int lap = 0; lap < n_laps; lap++) {
        for (bool with_input : { false, true }) { // test each transition with and without input
            for (int a = 0; a < n_backends; a++) {
                step(a, with_input);

                for (int b = 0; b < n_backends; b++) {
                    if (b == a) {
                        continue;
                    }

                    step(b, with_input);
                    step(a, with_input);
                }
            }
        }
    }
    ggml_set_name(out, "out");
    ggml_set_output(out);

    // every node adds either the constant 1 or its drawn user input
    const int64_t expected = sum + sum_inputs;

    note("%d of %d nodes take a user input, they contribute %" PRId64 " of %" PRId64, n_inputs, n_nodes, sum_inputs, expected);

    test_result ok;
    if (expected >= (1 << 24)) { // the counter has to stay exact in f32
        ok = fail("expected result %" PRId64 " does not fit into the f32 mantissa, lower n_laps", expected);
    } else {
        ok = run_and_check(sched.get(), g, backends, {{ out, float(expected) }}, tensor_len);
    }

    return ok;
}

// Same idea as stress_test_linked_list, but with the compute graph being a directed acyclic graph (DAG).
// n_lanes independent counters run through rounds of four shapes, so that one graph covers:
//  - lanes with different histories, so a misrouted copy shows up as a wrong count in a single lane
//  - one split producing two values followed by two splits that each consume one of them and do not depend on each other
//  - splits with no inputs at all, from lanes re-seeded out of constants that already live on the split's backend
//  - splits taking one activation per lane from the previous split, one of them from an older split instead
static test_result stress_test_dag(const std::vector<ggml_backend_t> & backends, int n_lanes, int n_rounds,
        int64_t tensor_len, bool use_device_host_buft) {

    const int n_backends = (int) backends.size();

    GGML_ASSERT(n_lanes % 2 == 0);

    // sized for the worst case
    const size_t graph_size = n_lanes*(2*n_rounds + 1) + 2*n_backends;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    std::vector<ggml_tensor *> lane(n_lanes);
    std::vector<int64_t>       value(n_lanes);
    std::vector<helper_check>  checks;

    // every lane starts at a different value, so that a misrouted copy changes a sum instead of going unnoticed
    auto seed = [&](int b, const char * prefix) {
        for (int l = 0; l < n_lanes; l++) {
            lane[l]  = g.add(ggml_add(ctx_compute.get(), l == 0 ? consts.zero[b] : lane[l - 1], consts.one[b]), b);
            value[l] = l + 1;
            ggml_format_name(lane[l], "%s%d", prefix, l);
        }
    };

    auto check_lanes = [&]() {
        for (int l = 0; l < n_lanes; l++) {
            ggml_set_output(lane[l]);
            checks.push_back({ lane[l], float(value[l]) });
        }
    };

    seed(0, "seed");

    std::vector<ggml_tensor *> older       = lane;
    std::vector<int64_t>       value_older = value;

    for (int round = 0; round < n_rounds; round++) {
        // a backend the previous node did not use, so that the round is not absorbed into the split before it
        const int b = (g.backend_id.back() + 1) % n_backends;

        const std::vector<ggml_tensor *> prev       = lane;
        const std::vector<int64_t>       value_prev = value;

        switch (round % 5) {
            case 0:
                for (int p = 0; p < n_lanes/2; p++) {
                    const int la   = 2*p;
                    const int lb   = 2*p + 1;
                    const int prod = (b + p) % n_backends;
                    const int cons = (prod + 1) % n_backends;

                    // one split producing two values ...
                    for (int l : { la, lb }) {
                        lane[l] = g.add(ggml_add(ctx_compute.get(), lane[l], consts.one[prod]), prod);
                        value[l]++;
                        ggml_format_name(lane[l], "r%d_prod%d", round, l);
                    }

                    // ... and two splits that each consume one of them, with no dependency on each other
                    lane[la] = g.add(ggml_add(ctx_compute.get(), lane[la], consts.one[cons]), cons);
                    value[la]++;
                    ggml_format_name(lane[la], "r%d_cons%d", round, la);

                    lane[lb] = g.add(ggml_add(ctx_compute.get(), lane[lb], consts.one[prod]), prod);
                    value[lb]++;
                    ggml_format_name(lane[lb], "r%d_cons%d", round, lb);
                }
                break;
            case 1:
                check_lanes();
                seed(b, "restart");
                break;
            case 2:
            case 3:
                for (int l = 0; l < n_lanes; l++) {
                    const int  partner    = (l + 1 + round) % n_lanes;
                    const bool reach_back = round >= 2 && l == round % n_lanes;

                    ggml_tensor * a  = reach_back ? older[l]       : prev[l];
                    const int64_t va = reach_back ? value_older[l] : value_prev[l];

                    lane[l]  = g.add(ggml_add(ctx_compute.get(), a, prev[partner]), b);
                    value[l] = va + value_prev[partner];
                    ggml_format_name(lane[l], "r%d_lane%d", round, l);
                }
                break;
            case 4:
                lane[0]  = g.add(ggml_add(ctx_compute.get(), prev[0], consts.one[b]), b);
                value[0] = value_prev[0] + 1;
                ggml_format_name(lane[0], "r%d_single", round);
                break;
            default:
                GGML_ABORT("unexpected round %d", round);
        }

        older       = prev;
        value_older = value_prev;
    }

    check_lanes();

    test_result ok = TEST_OK;
    for (const helper_check & c : checks) {
        if (c.expected >= float(1 << 24)) { // the counts have to stay exact in f32
            ok = fail("expected result %.0f does not fit into the f32 mantissa, lower n_rounds", c.expected);
            break;
        }
    }

    if (ok == TEST_OK) {
        ok = run_and_check(sched.get(), g, backends, checks, tensor_len);
    }

    return ok;
}

// Created in response to https://github.com/ggml-org/llama.cpp/issues/23321
// Currently, input copies to splits synchronize split execution.
// CPU split N+1 could overwrite output of split N if this was not copied to backend in time.
// Mechanism to test: GPU split with long sleep to clog CUDA stream / vk command queue,
// followed by CPU splits without input, provoking a race condition in the current setup.
//   GPU: 100ms sleep to clog stream/queue
//   CPU: produce {55}
//   GPU: request copy of {55} in CUDA stream, ADD {44}; Output should be {99}
//   CPU: produce {66}
//   GPU: increment both {99} and {66} -> {100} and {67}
//   Correct result is thus {100}, incorrect output is {111} when {55} was overwritten by {66} before the copy started.
// Note: currently only reproducible on async H2D copy (=pinned memory).
static test_result test_inputless_splits_scheduling(ggml_backend_t gpu, ggml_backend_t cpu, int64_t tensor_len, int32_t sleep_us, bool use_device_host_buft) {

    const int GPU = 0;
    const int CPU = 1;

    const std::vector<ggml_backend_t> backends = { gpu, cpu };

    const size_t graph_size = 64;

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_static = {
        /*.mem_size   =*/ 4*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_cpu(ggml_init(params_static));

    ggml_tensor * zero_cpu = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(zero_cpu, "zero_cpu");

    ggml_tensor * val55_cpu = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(val55_cpu, "val55_cpu");

    ggml_tensor * val66_cpu = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(val66_cpu, "val66_cpu");

    ggml_backend_buffer_ptr buf_cpu(ggml_backend_alloc_ctx_tensors(ctx_cpu.get(), cpu));
    GGML_ASSERT(buf_cpu != nullptr);

    ggml_context_ptr ctx_gpu(ggml_init(params_static));

    ggml_tensor * zero_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(zero_gpu, "zero_gpu");

    ggml_tensor * one_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(one_gpu, "one_gpu");

    ggml_tensor * val44_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(val44_gpu, "val44_gpu");

    ggml_backend_buffer_ptr buf_gpu(ggml_backend_alloc_ctx_tensors(ctx_gpu.get(), gpu));
    GGML_ASSERT(buf_gpu != nullptr);

    std::vector<float> data(tensor_len);

    std::fill(data.begin(), data.end(), 0.0f);
    ggml_backend_tensor_set(zero_cpu, data.data(), 0, ggml_nbytes(zero_cpu));
    ggml_backend_tensor_set(zero_gpu, data.data(), 0, ggml_nbytes(zero_gpu));

    std::fill(data.begin(), data.end(), 1.0f);
    ggml_backend_tensor_set(one_gpu, data.data(), 0, ggml_nbytes(one_gpu));

    std::fill(data.begin(), data.end(), 44.0f);
    ggml_backend_tensor_set(val44_gpu, data.data(), 0, ggml_nbytes(val44_gpu));

    std::fill(data.begin(), data.end(), 55.0f);
    ggml_backend_tensor_set(val55_cpu, data.data(), 0, ggml_nbytes(val55_cpu));

    std::fill(data.begin(), data.end(), 66.0f);
    ggml_backend_tensor_set(val66_cpu, data.data(), 0, ggml_nbytes(val66_cpu));

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    // GPU: add then sleep - occupies the GPU while later splits run
    ggml_tensor * delayed = g.add(ggml_add(ctx_compute.get(), zero_gpu, one_gpu), GPU);
    ggml_set_name(delayed, "to_delay");
    delayed = g.add(ggml_sleep(ctx_compute.get(), delayed, sleep_us), GPU);
    ggml_set_name(delayed, "delayed");

    // CPU: 0 + 55 -> 55
    ggml_tensor * v55 = g.add(ggml_add(ctx_compute.get(), zero_cpu, val55_cpu), CPU);
    ggml_set_name(v55, "v55");

    // GPU: 55 + 44 -> 99
    ggml_tensor * v99 = g.add(ggml_add(ctx_compute.get(), v55, val44_gpu), GPU);
    ggml_set_name(v99, "v99");

    // CPU: 0 + 66 -> 66
    ggml_tensor * v66 = g.add(ggml_add(ctx_compute.get(), zero_cpu, val66_cpu), CPU);
    ggml_set_name(v66, "v66");

    // GPU: increment both of the previous split outputs
    ggml_tensor * out99 = g.add(ggml_add(ctx_compute.get(), v99, one_gpu), GPU);
    ggml_set_name(out99, "out99");

    ggml_tensor * out66 = g.add(ggml_add(ctx_compute.get(), v66, one_gpu), GPU);
    ggml_set_name(out66, "out66");

    ggml_set_output(delayed);
    ggml_set_output(out99);
    ggml_set_output(out66);

    const test_result ok = run_and_check(sched.get(), g, backends, {
        { delayed, 1.0f   },
        { out99,   100.0f },
        { out66,   67.0f  },
    }, tensor_len);

    // the race needs the allocator to reuse the memory of the first CPU split for the second one
    note("v55 and v66 %s (v55=%p v66=%p)", v55->data == v66->data ? "alias" : "do not alias", v55->data, v66->data);

    return ok;
}

struct copy_cb_state {
    int count = 0;
    std::set<std::string> dst_names;
    std::string bad_name;
};

static bool count_copy_cb(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph *, void * user_data) {
    auto * state = (copy_cb_state *) user_data;
    state->count++;
    state->dst_names.insert(dst->name);
    const std::string prefix = std::string(ggml_backend_name(backend)) + "#" + src->name + "#";
    if (strncmp(dst->name, prefix.c_str(), prefix.size()) != 0) {
        state->bad_name = dst->name;
    }
    return false;
}

// host weights read by every pass, like the weights of a looped layer
// each split must get its own copy: one copy callback per split, and the compute buffer does not grow with the passes
static test_result test_host_weight_read_by_several_splits(ggml_backend_t gpu, ggml_backend_t cpu, int64_t tensor_len) {
    const std::vector<ggml_backend_t> backends = { gpu, cpu };

    ggml_init_params params_static = {
        /*.mem_size   =*/ 2*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };

    ggml_context_ptr ctx_cpu(ggml_init(params_static));

    ggml_tensor * wa = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(wa, "blk.12.ffn_gate_up_exps.weight");

    ggml_tensor * wb = ggml_new_tensor_1d(ctx_cpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(wb, "wb");

    ggml_backend_buffer_ptr buf_cpu(ggml_backend_alloc_ctx_tensors(ctx_cpu.get(), cpu));
    GGML_ASSERT(buf_cpu != nullptr);
    ggml_backend_buffer_set_usage(buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    if (ggml_backend_supports_buft(gpu, ggml_backend_buffer_get_type(buf_cpu.get()))) {
        return skip("%s reads the CPU buffer directly, no copy is made", ggml_backend_name(gpu));
    }

    ggml_context_ptr ctx_gpu(ggml_init(params_static));

    ggml_tensor * zero_gpu = ggml_new_tensor_1d(ctx_gpu.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(zero_gpu, "zero_gpu");

    ggml_backend_buffer_ptr buf_gpu(ggml_backend_alloc_ctx_tensors(ctx_gpu.get(), gpu));
    GGML_ASSERT(buf_gpu != nullptr);

    std::vector<float> data(tensor_len);

    std::fill(data.begin(), data.end(), 0.0f);
    ggml_backend_tensor_set(zero_gpu, data.data(), 0, ggml_nbytes(zero_gpu));

    std::fill(data.begin(), data.end(), 1.0f);
    ggml_backend_tensor_set(wa, data.data(), 0, ggml_nbytes(wa));

    std::fill(data.begin(), data.end(), 2.0f);
    ggml_backend_tensor_set(wb, data.data(), 0, ggml_nbytes(wb));

    const size_t graph_size = 64;

    size_t buf_size_one_pass = 0;

    for (int n_pass : { 1, 3 }) {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        // start from a computed tensor, so that every pass has the same live tensors
        ggml_tensor * cur = ggml_add(ctx_compute.get(), zero_gpu, zero_gpu);
        nodes.push_back(cur);
        // wa + wa reads the same weight twice in one split, it must still get one copy
        for (int p = 0; p < n_pass; p++) {
            ggml_tensor * waa = ggml_add(ctx_compute.get(), wa, wa);
            nodes.push_back(waa);
            cur = ggml_add(ctx_compute.get(), cur, waa);
            nodes.push_back(cur);
            cur = ggml_add(ctx_compute.get(), cur, wb);
            nodes.push_back(cur);
        }
        ggml_set_name(cur, "out");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("n_pass = %d: failed to allocate the graph", n_pass);
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("n_pass = %d: failed to compute the graph", n_pass);
        }

        const float expected = 4.0f*n_pass;
        ggml_backend_tensor_get(cur, data.data(), 0, ggml_nbytes(cur));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != expected) {
                return fail("n_pass = %d: out[%" PRId64 "] = %f, expected %f", n_pass, i, data[i], expected);
            }
        }

        const size_t buf_size = ggml_backend_sched_get_buffer_size(sched.get(), gpu);
        note("n_pass = %d: %s compute buffer = %zu bytes", n_pass, ggml_backend_name(gpu), buf_size);

        if (cb_state.count != 2*n_pass) {
            return fail("n_pass = %d: copy callback ran %d times, expected %d", n_pass, cb_state.count, 2*n_pass);
        }

        if ((int) cb_state.dst_names.size() != 2*n_pass) {
            return fail("n_pass = %d: got %zu distinct copy names, expected %d", n_pass, cb_state.dst_names.size(), 2*n_pass);
        }

        if (!cb_state.bad_name.empty()) {
            return fail("n_pass = %d: copy name '%s' is not <backend>#<weight>#<suffix>", n_pass, cb_state.bad_name.c_str());
        }

        if (n_pass == 1) {
            buf_size_one_pass = buf_size;
        } else if (buf_size > buf_size_one_pass) {
            return fail("n_pass = %d: compute buffer = %zu bytes, %zu bytes with one pass", n_pass, buf_size, buf_size_one_pass);
        }
    }

    // a view of a host weight must also get its own split and copy on each reader
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        ggml_tensor * wa_view = ggml_view_1d(ctx_compute.get(), wa, tensor_len, 0);
        ggml_tensor * cur = ggml_add(ctx_compute.get(), zero_gpu, zero_gpu);
        nodes.push_back(cur);
        // consecutive reads of the same host weight view must each start a new split and copy
        cur = ggml_add(ctx_compute.get(), cur, wa_view);
        nodes.push_back(cur);
        cur = ggml_add(ctx_compute.get(), cur, wa_view);
        nodes.push_back(cur);

        ggml_set_name(cur, "out_view");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("view: failed to allocate the graph");
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("view: failed to compute the graph");
        }

        ggml_backend_tensor_get(cur, data.data(), 0, ggml_nbytes(cur));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 2.0f) {
                return fail("view: out[%" PRId64 "] = %f, expected 2.000000", i, data[i]);
            }
        }

        if (ggml_backend_sched_get_n_splits(sched.get()) != 3) {
            return fail("view: got %d splits, expected 3", ggml_backend_sched_get_n_splits(sched.get()));
        }

        if (cb_state.count != 2) {
            return fail("view: copy callback ran %d times, expected 2", cb_state.count);
        }

        if (cb_state.dst_names.size() != 2) {
            return fail("view: got %zu distinct copy names, expected 2", cb_state.dst_names.size());
        }
    }

    // an active branch must not trigger the copy callback on an unselected branch reading the same host weight
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        ggml_tensor * b0 = ggml_add(ctx_compute.get(), zero_gpu, wa);
        nodes.push_back(b0);

        ggml_tensor * b1 = ggml_add(ctx_compute.get(), wa, wa);
        nodes.push_back(b1);

        ggml_tensor * branches[2] = { b0, b1 };
        ggml_tensor * out = ggml_build_forward_select(gf, branches, 2, 1);
        ggml_set_name(out, "out_select");
        ggml_set_output(out);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("select: failed to allocate the graph");
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("select: failed to compute the graph");
        }

        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 2.0f) {
                return fail("select: out[%" PRId64 "] = %f, expected 2.000000", i, data[i]);
            }
        }

        if (cb_state.count != 1) {
            return fail("select: copy callback ran %d times, expected 1", cb_state.count);
        }
    }

    // with parallel = true (n_copies > 1), host weights keep one shared copy across splits
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false, /*parallel =*/ true);

        copy_cb_state cb_state;
        ggml_backend_sched_set_copy_callback(sched.get(), count_copy_cb, &cb_state);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        std::vector<ggml_tensor *> nodes;

        ggml_tensor * cur = ggml_add(ctx_compute.get(), zero_gpu, zero_gpu);
        nodes.push_back(cur);
        for (int p = 0; p < 2; p++) {
            cur = ggml_add(ctx_compute.get(), cur, wa);
            nodes.push_back(cur);
            cur = ggml_add(ctx_compute.get(), cur, wb);
            nodes.push_back(cur);
        }
        ggml_set_name(cur, "out_parallel");
        ggml_set_output(cur);
        ggml_build_forward_expand(gf, cur);

        ggml_backend_sched_reset(sched.get());
        for (ggml_tensor * node : nodes) {
            ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("parallel: failed to allocate the graph");
        }

        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("parallel: failed to compute the graph");
        }

        ggml_backend_tensor_get(cur, data.data(), 0, ggml_nbytes(cur));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 6.0f) {
                return fail("parallel: out[%" PRId64 "] = %f, expected 6.000000", i, data[i]);
            }
        }

        const int expected_cb = ggml_backend_sched_get_n_copies(sched.get()) > 1 ? 2 : 4;
        if (cb_state.count != expected_cb) {
            return fail("parallel: copy callback ran %d times, expected %d", cb_state.count, expected_cb);
        }
    }

    // changing buffer usage between alloc and recompute must still copy the split-local input
    {
        ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, /*use_device_host_buft =*/ false);

        ggml_init_params params_compute = {
            /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx_compute(ggml_init(params_compute));

        ggml_cgraph * gf = ggml_new_graph_custom(ctx_compute.get(), graph_size, /*grads =*/ false);
        ggml_tensor * out = ggml_add(ctx_compute.get(), wa, wa);
        ggml_set_name(out, "out_usage_change");
        ggml_set_output(out);
        ggml_build_forward_expand(gf, out);

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_tensor_backend(sched.get(), out, gpu);

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            return fail("usage_change: failed to allocate the graph");
        }

        std::fill(data.begin(), data.end(), 2.0f);
        ggml_backend_tensor_set(wa, data.data(), 0, ggml_nbytes(wa));
        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("usage_change: failed first compute");
        }
        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 4.0f) {
                return fail("usage_change: first out[%" PRId64 "] = %f, expected 4.000000", i, data[i]);
            }
        }

        std::fill(data.begin(), data.end(), 5.0f);
        ggml_backend_tensor_set(wa, data.data(), 0, ggml_nbytes(wa));
        ggml_backend_buffer_set_usage(buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_ANY);
        const enum ggml_status st = ggml_backend_sched_graph_compute(sched.get(), gf);
        ggml_backend_buffer_set_usage(buf_cpu.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        if (st != GGML_STATUS_SUCCESS) {
            return fail("usage_change: failed second compute");
        }
        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 10.0f) {
                return fail("usage_change: second out[%" PRId64 "] = %f, expected 10.000000", i, data[i]);
            }
        }
    }

    return TEST_OK;
}

// Test that all async backends transmit their activations to the following async backend correctly. No user inputs tested.
static test_result test_chain_all_backends(const std::vector<ggml_backend_t> & backends, int64_t tensor_len, int32_t sleep_us,
        bool use_device_host_buft) {

    const int n_backends = (int) backends.size();

    std::vector<int> seq;

    auto push = [&](int b) {
        if (seq.empty() || seq.back() != b) {
            seq.push_back(b);
        }
    };

    for (int i = 0; i < n_backends; i++) {
        for (int j = 0; j < n_backends; j++) {
            if (i != j) {
                push(i);
                push(j);
            }
        }
    }

    const size_t n_nodes    = seq.size();
    const size_t n_sleeps   = sleep_us > 0 ? n_nodes : 0; // one sleep per split
    const size_t graph_size = n_nodes + n_sleeps + n_backends + 1; // see sched->hash_set FIXME, one "one" per backend plus the "zero" that starts the chain

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * out = nullptr;
    for (size_t k = 0; k < n_nodes; k++) {
        const int b = seq[k];

        out = g.add(ggml_add(ctx_compute.get(), k == 0 ? consts.zero[b] : out, consts.one[b]), b);

        // the sleep keeps the backend busy, so that the next one has to wait for this split
        if (sleep_us > 0) {
            out = g.add(ggml_sleep(ctx_compute.get(), out, sleep_us), b);
        }
    }
    ggml_set_name(out, "out");
    ggml_set_output(out);

    const test_result ok = run_and_check(sched.get(), g, backends, {{ out, float(n_nodes) }}, tensor_len);

    return ok;
}

// Tests data transfer between all combinations of backend pairs
// The receiving split takes one activation from the sender plus n_inputs user inputs
static test_result test_pair_user_inputs(const std::vector<ggml_backend_t> & backends, int b_send, int b_recv, int64_t tensor_len,
        int n_inputs, bool inputs_on_sender, bool parallel, bool use_device_host_buft) {

    const size_t graph_size = 64;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft, parallel);

    // placing the inputs on the sender makes the receiving split copy all of them, placing them on the
    // receiver leaves the activation as its only input
    const int b_inputs = inputs_on_sender ? b_send : b_recv;

    ggml_init_params params_inputs = {
        /*.mem_size   =*/ n_inputs*ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_inputs(ggml_init(params_inputs));

    std::vector<ggml_tensor *> inputs;
    for (int k = 0; k < n_inputs; k++) {
        ggml_tensor * in = ggml_new_tensor_1d(ctx_inputs.get(), GGML_TYPE_F32, tensor_len);
        ggml_format_name(in, "in%d", k);
        ggml_set_input(in);
        inputs.push_back(in);
    }

    ggml_backend_buffer_ptr buf_inputs(ggml_backend_alloc_ctx_tensors(ctx_inputs.get(), backends[b_inputs]));
    GGML_ASSERT(buf_inputs != nullptr);

    std::vector<float> data(tensor_len);
    std::fill(data.begin(), data.end(), 1.0f);
    for (ggml_tensor * in : inputs) {
        ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));
    }

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * out = g.add(ggml_add(ctx_compute.get(), consts.zero[b_send], consts.one[b_send]), b_send);

    for (ggml_tensor * in : inputs) {
        out = g.add(ggml_add(ctx_compute.get(), out, in), b_recv);
    }
    ggml_set_name(out, "out");
    ggml_set_output(out);

    test_result ok = run_and_check(sched.get(), g, backends, {{ out, float(1 + n_inputs) }}, tensor_len);

    for (ggml_tensor * in : inputs) {
        if (ok != TEST_OK) {
            break;
        }
        ggml_backend_tensor_get(in, data.data(), 0, ggml_nbytes(in));
        for (int64_t i = 0; i < tensor_len; i++) {
            if (data[i] != 1.0f) {
                ok = fail("%s[%" PRId64 "] = %f after compute, expected 1.000000 - the input was modified", ggml_get_name(in), i, data[i]);
                break;
            }
        }
    }

    return ok;
}

// Tests that the user can overwrite an input as soon as ggml_backend_sched_graph_compute_async returns.
// The same graph is computed twice without synchronizing in between:
//   GPU: 0 + 1 -> sleep -> + in
// The first compute keeps the GPU busy, so the copy of the input of the second compute is queued behind the sleep.
// The input is overwritten with {100} right after the second compute is submitted.
// Correct result is {1 + 2} = {3}, incorrect output is {101} when the copy read the input after it was overwritten.
static test_result test_user_input_overwrite_after_async(ggml_backend_t gpu, ggml_backend_t cpu, int64_t tensor_len,
        int32_t sleep_us, bool parallel, bool use_device_host_buft) {

    const int GPU = 0;

    const std::vector<ggml_backend_t> backends = { gpu, cpu };

    const size_t graph_size = 64;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft, parallel);

    ggml_init_params params_input = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_input(ggml_init(params_input));

    ggml_tensor * in = ggml_new_tensor_1d(ctx_input.get(), GGML_TYPE_F32, tensor_len);
    ggml_set_name(in, "in");
    ggml_set_input(in);

    // the same buffer type as the CPU backend of the scheduler, pinned memory makes the copy of the input async
    ggml_backend_buffer_type_t buft_input = ggml_backend_get_default_buffer_type(cpu);
    if (use_device_host_buft) {
        ggml_backend_buffer_type_t host = ggml_backend_dev_host_buffer_type(ggml_backend_get_device(gpu));
        if (host != nullptr) {
            buft_input = host;
        }
    }
    ggml_backend_buffer_ptr buf_input(ggml_backend_alloc_ctx_tensors_from_buft(ctx_input.get(), buft_input));
    GGML_ASSERT(buf_input != nullptr);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * delayed = g.add(ggml_add(ctx_compute.get(), consts.zero[GPU], consts.one[GPU]), GPU);
    delayed = g.add(ggml_sleep(ctx_compute.get(), delayed, sleep_us), GPU);

    ggml_tensor * out = g.add(ggml_add(ctx_compute.get(), delayed, in), GPU);
    ggml_set_name(out, "out");
    ggml_set_output(out);

    for (size_t i = 0; i < g.nodes.size(); i++) {
        if (!backend_supports_op(gpu, g.nodes[i])) {
            return skip("%s does not support %s", ggml_backend_name(gpu), ggml_op_name(g.nodes[i]->op));
        }
    }

    ggml_backend_sched_reset(sched.get());
    for (ggml_tensor * node : g.nodes) {
        ggml_backend_sched_set_tensor_backend(sched.get(), node, gpu);
    }
    if (!ggml_backend_sched_alloc_graph(sched.get(), g.gf)) {
        return fail("failed to allocate the graph");
    }

    std::vector<float> data(tensor_len);

    for (float value : { 1.0f, 2.0f }) {
        std::fill(data.begin(), data.end(), value);
        ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));

        if (ggml_backend_sched_graph_compute_async(sched.get(), g.gf) != GGML_STATUS_SUCCESS) {
            return fail("failed to compute the graph");
        }
    }

    std::fill(data.begin(), data.end(), 100.0f);
    ggml_backend_tensor_set(in, data.data(), 0, ggml_nbytes(in));

    ggml_backend_sched_synchronize(sched.get());

    ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
    for (int64_t i = 0; i < tensor_len; i++) {
        if (data[i] != 3.0f) {
            return fail("%s[%" PRId64 "] = %f, expected 3.000000 - the input was read after it was overwritten", ggml_get_name(out), i, data[i]);
        }
    }

    return TEST_OK;
}

// Tests Y-shaped scheduling: two parallel lanes merging into 1. Lane A and B, merging into a single split.
// The lanes join in a final split on backend_a that receives one activation from each of the two backend_b splits.
static test_result test_y_shaped_graph(const std::vector<ggml_backend_t> & backends, int backend_a, int backend_b, int64_t tensor_len,
        int32_t sleep_us, bool use_device_host_buft) {

    const size_t graph_size = 64;

    backend_consts consts(backends, tensor_len);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_init_params params_compute = {
        /*.mem_size   =*/ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ggml_context_ptr ctx_compute(ggml_init(params_compute));

    helper_graph g(ctx_compute.get(), graph_size);

    ggml_tensor * seed_a = g.add(ggml_add(ctx_compute.get(), consts.zero[backend_a], consts.one[backend_a]), backend_a);
    ggml_set_name(seed_a, "seed_a");

    // only lane a sleeps, so that lane b is scheduled while it is still running
    if (sleep_us > 0) {
        seed_a = g.add(ggml_sleep(ctx_compute.get(), seed_a, sleep_us), backend_a);
        ggml_set_name(seed_a, "seed_a_delayed");
    }

    ggml_tensor * lane_a = g.add(ggml_add(ctx_compute.get(), seed_a, consts.one[backend_b]), backend_b);
    ggml_set_name(lane_a, "lane_a");

    if (sleep_us > 0) {
        lane_a = g.add(ggml_sleep(ctx_compute.get(), lane_a, sleep_us), backend_b);
        ggml_set_name(lane_a, "lane_a_delayed");
    }

    ggml_tensor * seed_b = g.add(ggml_add(ctx_compute.get(), consts.zero[backend_a], consts.one[backend_a]), backend_a);
    ggml_set_name(seed_b, "seed_b");

    ggml_tensor * lane_b = g.add(ggml_add(ctx_compute.get(), seed_b, consts.one[backend_b]), backend_b);
    ggml_set_name(lane_b, "lane_b");

    // neither lane ends on backend_a, so both activations are inputs of the last split
    ggml_tensor * out = g.add(ggml_add(ctx_compute.get(), lane_a, lane_b), backend_a);
    ggml_set_name(out, "out");
    ggml_set_output(out);

    const test_result ok = run_and_check(sched.get(), g, backends, {{ out, 4.0f }}, tensor_len);

    return ok;
}

// on CUDA only mm_moved moves, next to mm_first; the bias MUL_MAT and the MUL_MATs after a write to their src1 stay
static test_result test_mul_mat_shared_src1(ggml_backend_t backend, ggml_backend_t cpu, bool use_device_host_buft) {
    const std::vector<ggml_backend_t> backends = { backend, cpu };

    const int     GPU        = 0;
    const int64_t ne         = 64;
    const size_t  graph_size = 64;

    backend_consts consts(backends, ne);

    ggml_backend_sched_ptr sched = create_test_scheduler(backends, graph_size, use_device_host_buft);

    ggml_context_ptr ctx_static(ggml_init({ 2*ggml_tensor_overhead(), nullptr, true }));
    ggml_tensor * w       = ggml_new_tensor_2d(ctx_static.get(), GGML_TYPE_Q8_0, ne, ne);
    ggml_tensor * row_ids = ggml_new_tensor_1d(ctx_static.get(), GGML_TYPE_I64, 1);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx_static.get(), backend));
    GGML_ASSERT(buf != nullptr);

    // w is 127, row_ids selects row 0
    const std::vector<float> w_f32(ne*ne, 127.0f);
    std::vector<uint8_t> w_q8_0(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, w_f32.data(), w_q8_0.data(), 0, ne, ne, nullptr);
    ggml_backend_tensor_set(w, w_q8_0.data(), 0, ggml_nbytes(w));
    const int64_t row_id = 0;
    ggml_backend_tensor_set(row_ids, &row_id, 0, sizeof(row_id));

    ggml_context_ptr ctx_compute(ggml_init({ (graph_size + 8)*ggml_tensor_overhead() + ggml_graph_overhead_custom(graph_size, false), nullptr, true }));
    ggml_context * ctx = ctx_compute.get();
    helper_graph g(ctx, graph_size);

    ggml_tensor * one = consts.one[GPU];
    ggml_tensor * x   = g.add(ggml_scale(ctx, one, 127.0f), GPU);

    ggml_tensor * mm_first = g.add(ggml_set_name(ggml_mul_mat(ctx, w, x), "mm_first"), GPU);
    g.add(ggml_scale(ctx, one, 3.0f), GPU);
    ggml_tensor * mm_moved = g.add(ggml_set_name(ggml_mul_mat(ctx, w, x), "mm_moved"), GPU);

    ggml_tensor * mm_bias = g.add(ggml_set_name(ggml_add(ctx, g.add(ggml_mul_mat(ctx, w, x), GPU), one), "mm_bias"), GPU);
    g.add(ggml_scale_inplace(ctx, x, 2.0f), GPU);
    ggml_tensor * mm_after_inplace = g.add(ggml_set_name(ggml_mul_mat(ctx, w, x), "mm_after_inplace"), GPU);

    ggml_tensor * base = g.add(ggml_scale(ctx, one, 127.0f), GPU);
    ggml_tensor * view = ggml_view_1d(ctx, base, ne, 0);
    ggml_tensor * mm_view = g.add(ggml_set_name(ggml_mul_mat(ctx, w, view), "mm_view"), GPU);
    g.add(ggml_set_rows(ctx, base, g.add(ggml_scale(ctx, one, 254.0f), GPU), row_ids), GPU);
    ggml_tensor * mm_after_set_rows = g.add(ggml_set_name(ggml_mul_mat(ctx, w, view), "mm_after_set_rows"), GPU);

    // exact in F32
    const float dot = 127.0f*127.0f*(float) ne;
    const std::vector<helper_check> checks = {
        { mm_first, dot }, { mm_moved, dot }, { mm_bias, dot + 1.0f }, { mm_after_inplace, 2.0f*dot }, { mm_view, dot }, { mm_after_set_rows, 2.0f*dot },
    };
    for (const helper_check & c : checks) {
        ggml_set_output(c.tensor);
    }

    const auto graph_nodes = [&]() {
        std::vector<ggml_tensor *> nodes;
        for (int i = 0; i < ggml_graph_n_nodes(g.gf); i++) {
            nodes.push_back(ggml_graph_node(g.gf, i));
        }
        return nodes;
    };
    const std::vector<ggml_tensor *> original = graph_nodes();
    // the expected order after the CUDA reorder: mm_moved right after mm_first, the other nodes in their order
    std::vector<ggml_tensor *> expected = original;
    expected.erase(std::find(expected.begin(), expected.end(), mm_moved));
    expected.insert(std::find(expected.begin(), expected.end(), mm_first) + 1, mm_moved);

    const test_result res = run_and_check(sched.get(), g, backends, checks, ne);
    if (res != TEST_OK || strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(ggml_backend_get_device(backend))), "CUDA") != 0) {
        return res;
    }
    const std::vector<ggml_tensor *> nodes = graph_nodes();
    if (nodes == original) {
        return skip("node order not checked: CUDA did not reorder the graph (no MMVQ groups on this GPU, or fusion disabled)");
    }
    for (size_t i = 0; i < nodes.size(); i++) {
        if (nodes[i] != expected[i]) {
            return fail("node %zu is %s '%s', expected %s '%s'", i, ggml_op_desc(nodes[i]), ggml_get_name(nodes[i]),
                    ggml_op_desc(expected[i]), ggml_get_name(expected[i]));
        }
    }
    return TEST_OK;
}

struct meta_split_table {
    std::map<std::string, ggml_backend_meta_split_state> states;
};

static ggml_backend_meta_split_state meta_test_get_split_state(const ggml_tensor * tensor, void * userdata) {
    const auto & states = ((const meta_split_table *) userdata)->states;
    auto it = states.find(tensor->name);
    return it != states.end() ? it->second : ggml_backend_meta_split_state{ GGML_BACKEND_SPLIT_AXIS_MIRRORED, { 0 }, { 1 }, 1 };
}

static ggml_backend_meta_split_state make_split_state(ggml_backend_meta_split_axis axis, const std::vector<int64_t> & splits) {
    ggml_backend_meta_split_state ss = { axis, { 0 }, { 1 }, 1 };
    for (size_t j = 0; j < splits.size(); j++) {
        ss.ne[j] = splits[j];
    }
    return ss;
}

static std::vector<int64_t> make_balanced_splits(int64_t total, size_t n_devs) {
    std::vector<int64_t> splits(n_devs, 0);
    for (size_t j = 0; j < n_devs; j++) {
        splits[j] = total / (int64_t) n_devs + ((int64_t) j < (total % (int64_t) n_devs) ? 1 : 0);
    }
    return splits;
}

static std::vector<int64_t> make_zero_splits(size_t n_devs) {
    if (n_devs == 2) {
        return { 0, 32 };
    }
    std::vector<int64_t> splits(n_devs, 16);
    splits[1] = 0;
    return splits;
}

static int64_t sum_splits(const std::vector<int64_t> & splits) {
    int64_t total = 0;
    for (int64_t s : splits) {
        total += s;
    }
    return total;
}

static ggml_context_ptr make_meta_ctx(size_t n_tensors, size_t graph_size = 0) {
    const size_t bytes = n_tensors * ggml_tensor_overhead() + (graph_size > 0 ? ggml_graph_overhead_custom(graph_size, false) : 0);
    return ggml_context_ptr(ggml_init({ bytes, nullptr, true }));
}

static ggml_backend_buffer_ptr alloc_meta_buf(ggml_context * ctx, ggml_backend_t backend, bool weights = false) {
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx, backend));
    GGML_ASSERT(buf != nullptr);
    if (weights) {
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    }
    return buf;
}

static bool cand_val_better(float a, float b) {
    return (std::isnan(a) || std::isnan(b)) ? (!std::isnan(a) && std::isnan(b)) : a > b;
}

static test_result test_meta_top_k_axis0(
        ggml_backend_dev_t meta_dev, meta_split_table & split_table, ggml_backend_t cpu,
        const std::vector<int64_t> & splits, int64_t ne1, int64_t ne2, int64_t k, bool special_vals, bool test_nan = false) {
    const int64_t ne0 = sum_splits(splits), n_rows = ne1 * ne2;
    ggml_backend_ptr meta_backend(ggml_backend_dev_init(meta_dev, nullptr));
    GGML_ASSERT(meta_backend != nullptr);
    split_table.states = { { "a", make_split_state(GGML_BACKEND_SPLIT_AXIS_0, splits) } };

    const size_t graph_size = 32;
    ggml_backend_sched_ptr sched = create_test_scheduler({ meta_backend.get(), cpu }, graph_size, false);
    ggml_context_ptr ctx_in = make_meta_ctx(4), ctx_c = make_meta_ctx(graph_size, graph_size);
    ggml_tensor * a = ggml_set_name(ggml_new_tensor_3d(ctx_in.get(), GGML_TYPE_F32, ne0, ne1, ne2), "a");
    ggml_backend_buffer_ptr buf_in = alloc_meta_buf(ctx_in.get(), meta_backend.get());

    ggml_cgraph * gf = ggml_new_graph_custom(ctx_c.get(), graph_size, false);
    ggml_tensor * out = ggml_set_name(ggml_top_k(ctx_c.get(), a, (int) k), "top_k");
    ggml_set_output(out);
    ggml_build_forward_expand(gf, out);
    if (!backend_supports_op(meta_backend.get(), out)) {
        return skip("%s does not support TOP_K", ggml_backend_name(meta_backend.get()));
    }
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), out, meta_backend.get());
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
        return fail("failed to allocate graph");
    }

    std::vector<float> in_data((size_t) ne0 * (size_t) n_rows), ref_row((size_t) ne0), got_vals((size_t) k);
    std::vector<int32_t> out_idx((size_t) k * (size_t) n_rows);
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);

    // run twice on the same cgraph uid to cover graph reuse
    for (int eval = 0; eval < 2; eval++) {
        for (int64_t r = 0; r < n_rows; r++) {
            const size_t base = (size_t) r * (size_t) ne0;
            for (int64_t c = 0; c < ne0; c++) {
                in_data[base + (size_t) c] = dist(rng);
            }
            if (special_vals && ne0 >= 6) {
                in_data[base + 0] = -std::numeric_limits<float>::infinity();
                if (test_nan) {
                    in_data[base + 1] = std::numeric_limits<float>::quiet_NaN();
                }
                in_data[base + 2] = 5.0f;
                in_data[base + ne0 - 1] = 5.0f;
                in_data[base + ne0 / 2] = -std::numeric_limits<float>::infinity();
                if (eval == 1) {
                    in_data[base + ne0 - 2] = std::numeric_limits<float>::infinity();
                }
            }
        }
        ggml_backend_tensor_set(a, in_data.data(), 0, ggml_nbytes(a));
        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS) {
            return fail("eval %d: graph compute failed", eval);
        }
        ggml_backend_tensor_get(out, out_idx.data(), 0, ggml_nbytes(out));

        for (int64_t r = 0; r < n_rows; r++) {
            const float * row_ptr = in_data.data() + (size_t) r * (size_t) ne0;
            std::copy(row_ptr, row_ptr + ne0, ref_row.begin());
            std::sort(ref_row.begin(), ref_row.end(), cand_val_better);
            std::set<int32_t> seen;
            for (int64_t t = 0; t < k; t++) {
                const int32_t idx = out_idx[(size_t) r * (size_t) k + (size_t) t];
                if (idx < 0 || idx >= ne0 || !seen.insert(idx).second) {
                    return fail("eval %d row %" PRId64 " pos %" PRId64 ": bad idx=%d", eval, r, t, idx);
                }
                got_vals[(size_t) t] = row_ptr[idx];
            }
            std::sort(got_vals.begin(), got_vals.end(), cand_val_better);
            for (int64_t t = 0; t < k; t++) {
                const float g = got_vals[(size_t) t], e = ref_row[(size_t) t];
                if (!(std::isnan(g) && std::isnan(e)) && g != e) {
                    return fail("eval %d row %" PRId64 " rank %" PRId64 ": val=%f expected=%f", eval, r, t, g, e);
                }
            }
        }
    }
    return TEST_OK;
}

static test_result test_meta_get_rows_axis1(
        ggml_backend_dev_t meta_dev, meta_split_table & split_table, ggml_backend_t cpu,
        ggml_type w_type, int64_t d0, const std::vector<int64_t> & splits, int64_t n_idx, int64_t ne2, bool single_owner) {
    const int64_t n_rows = sum_splits(splits);
    ggml_backend_ptr meta_backend(ggml_backend_dev_init(meta_dev, nullptr));
    GGML_ASSERT(meta_backend != nullptr);
    split_table.states = { { "w", make_split_state(GGML_BACKEND_SPLIT_AXIS_1, splits) } };

    const size_t graph_size = 32;
    ggml_backend_sched_ptr sched = create_test_scheduler({ meta_backend.get(), cpu }, graph_size, false);
    ggml_backend_sched_ptr sched_ref = create_test_scheduler({ cpu }, graph_size, false);

    ggml_context_ptr ctx_in = make_meta_ctx(8), ctx_ref_in = make_meta_ctx(8);
    ggml_tensor * w = ggml_set_name(ggml_new_tensor_3d(ctx_in.get(), w_type, d0, n_rows, ne2), "w");
    ggml_tensor * idx = ggml_set_name(ggml_new_tensor_2d(ctx_in.get(), GGML_TYPE_I32, n_idx, ne2), "idx");
    ggml_tensor * w_ref = ggml_new_tensor_3d(ctx_ref_in.get(), w_type, d0, n_rows, ne2);
    ggml_tensor * idx_ref = ggml_new_tensor_2d(ctx_ref_in.get(), GGML_TYPE_I32, n_idx, ne2);
    ggml_backend_buffer_ptr buf_in = alloc_meta_buf(ctx_in.get(), meta_backend.get());
    ggml_backend_buffer_ptr buf_ref_in = alloc_meta_buf(ctx_ref_in.get(), cpu);

    ggml_context_ptr ctx_c = make_meta_ctx(graph_size, graph_size), ctx_ref = make_meta_ctx(graph_size, graph_size);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_c.get(), graph_size, false), * gf_ref = ggml_new_graph_custom(ctx_ref.get(), graph_size, false);
    ggml_tensor * out = ggml_set_name(ggml_get_rows(ctx_c.get(), w, idx), "rows");
    ggml_tensor * out_ref = ggml_get_rows(ctx_ref.get(), w_ref, idx_ref);
    ggml_set_output(out);
    ggml_set_output(out_ref);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf_ref, out_ref);
    if (!backend_supports_op(meta_backend.get(), out)) {
        return skip("%s does not support GET_ROWS for %s", ggml_backend_name(meta_backend.get()), ggml_type_name(w_type));
    }
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_set_tensor_backend(sched.get(), out, meta_backend.get());
    ggml_backend_sched_reset(sched_ref.get());
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf) || !ggml_backend_sched_alloc_graph(sched_ref.get(), gf_ref)) {
        return fail("failed to allocate graph");
    }

    std::vector<uint8_t> w_bytes(ggml_nbytes(w));
    std::mt19937 rng(54321);
    if (w_type == GGML_TYPE_I32) {
        auto * p = (int32_t *) w_bytes.data();
        for (int64_t i = 0; i < ggml_nelements(w); i++) {
            p[i] = (int32_t) (i * 17 - 100);
        }
    } else {
        std::vector<float> w_f32((size_t) ggml_nelements(w));
        std::uniform_real_distribution<float> dist(-5.0f, 5.0f);
        for (float & v : w_f32) {
            v = dist(rng);
        }
        if (w_type == GGML_TYPE_F32 && w_f32.size() >= 4) {
            w_f32[0] = -std::numeric_limits<float>::infinity();
            w_f32.back() = std::numeric_limits<float>::quiet_NaN();
        }
        if (w_type == GGML_TYPE_F32) {
            memcpy(w_bytes.data(), w_f32.data(), w_bytes.size());
        } else {
            ggml_quantize_chunk(w_type, w_f32.data(), w_bytes.data(), 0, n_rows * ne2, d0, nullptr);
        }
    }
    ggml_backend_tensor_set(w, w_bytes.data(), 0, w_bytes.size());
    ggml_backend_tensor_set(w_ref, w_bytes.data(), 0, w_bytes.size());

    int64_t single_off = 0, single_len = 0;
    for (int64_t s : splits) {
        if (s > 0) {
            single_len = s;
            break;
        }
        single_off += s;
    }

    std::vector<int32_t> idx_data((size_t) n_idx * (size_t) ne2);
    std::vector<uint8_t> got_bytes(ggml_nbytes(out)), ref_bytes(ggml_nbytes(out_ref));
    for (int eval = 0; eval < 2; eval++) {
        for (int64_t i = 0; i < n_idx * ne2; i++) {
            idx_data[(size_t) i] = single_owner
                ? (int32_t) (single_off + ((i + eval * 3) % single_len))
                : (int32_t) ((i * 7 + eval * 5) % n_rows);
        }
        if (!single_owner && eval == 0 && n_idx * ne2 >= 2) {
            idx_data[0] = 0;
            idx_data[1] = (int32_t) (n_rows - 1);
        }
        ggml_backend_tensor_set(idx, idx_data.data(), 0, ggml_nbytes(idx));
        ggml_backend_tensor_set(idx_ref, idx_data.data(), 0, ggml_nbytes(idx_ref));
        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS ||
                ggml_backend_sched_graph_compute(sched_ref.get(), gf_ref) != GGML_STATUS_SUCCESS) {
            return fail("eval %d: graph compute failed", eval);
        }
        ggml_backend_tensor_get(out, got_bytes.data(), 0, got_bytes.size());
        ggml_backend_tensor_get(out_ref, ref_bytes.data(), 0, ref_bytes.size());

        if (w_type == GGML_TYPE_F32 || w_type == GGML_TYPE_I32) {
            if (memcmp(got_bytes.data(), ref_bytes.data(), got_bytes.size()) != 0) {
                return fail("eval %d: bit-for-bit mismatch for %s", eval, ggml_type_name(w_type));
            }
        } else {
            const float * g = (const float *) got_bytes.data(), * e = (const float *) ref_bytes.data();
            for (int64_t i = 0; i < ggml_nelements(out); i++) {
                if (std::fabs(g[i] - e[i]) > 1e-5f) {
                    return fail("eval %d: elem %" PRId64 " got=%f expected=%f", eval, i, g[i], e[i]);
                }
            }
        }
    }
    return TEST_OK;
}

static test_result test_meta_dflash2_selector_chain(
        ggml_backend_dev_t meta_dev, meta_split_table & split_table,
        ggml_backend_t downstream_backend, ggml_backend_t cpu,
        size_t n_devs, int64_t n_tokens, bool split_downstream) {
    const int64_t n_embd = 32, n_vocab = 67, top_k = 8;
    const size_t graph_size = 64;
    ggml_backend_ptr meta_backend(ggml_backend_dev_init(meta_dev, nullptr));
    GGML_ASSERT(meta_backend != nullptr);
    split_table.states = { { "output.weight", make_split_state(GGML_BACKEND_SPLIT_AXIS_1, make_balanced_splits(n_vocab, n_devs)) } };

    std::vector<ggml_backend_t> sched_backends = { meta_backend.get() };
    if (split_downstream && downstream_backend != cpu) {
        sched_backends.push_back(downstream_backend);
    }
    sched_backends.push_back(cpu);
    ggml_backend_sched_ptr sched = create_test_scheduler(sched_backends, graph_size, false);
    ggml_backend_sched_ptr sched_ref = create_test_scheduler({ cpu }, graph_size, false);

    ggml_backend_t tail_backend = split_downstream ? downstream_backend : meta_backend.get();
    ggml_context_ptr ctx_meta_w = make_meta_ctx(4), ctx_tail_w = make_meta_ctx(8), ctx_ref_w = make_meta_ctx(8);
    ggml_tensor * output_w = ggml_set_name(ggml_new_tensor_2d(ctx_meta_w.get(), GGML_TYPE_F32, n_embd, n_vocab), "output.weight");
    ggml_tensor * hidden_in = ggml_set_name(ggml_new_tensor_2d(ctx_tail_w.get(), GGML_TYPE_F32, n_embd, n_tokens), "hidden_in");
    ggml_tensor * h_zero = ggml_set_name(ggml_new_tensor_2d(ctx_tail_w.get(), GGML_TYPE_F32, n_embd, n_tokens), "h_zero");
    ggml_tensor * bias = ggml_set_name(ggml_new_tensor_2d(ctx_tail_w.get(), GGML_TYPE_F32, top_k, n_tokens), "bias");
    ggml_tensor * output_w_ref = ggml_new_tensor_2d(ctx_ref_w.get(), GGML_TYPE_F32, n_embd, n_vocab);
    ggml_tensor * hidden_in_ref = ggml_new_tensor_2d(ctx_ref_w.get(), GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * h_zero_ref = ggml_new_tensor_2d(ctx_ref_w.get(), GGML_TYPE_F32, n_embd, n_tokens);
    ggml_tensor * bias_ref = ggml_new_tensor_2d(ctx_ref_w.get(), GGML_TYPE_F32, top_k, n_tokens);
    ggml_backend_buffer_ptr buf_meta_w = alloc_meta_buf(ctx_meta_w.get(), meta_backend.get(), true);
    ggml_backend_buffer_ptr buf_tail_w = alloc_meta_buf(ctx_tail_w.get(), tail_backend, true);
    ggml_backend_buffer_ptr buf_ref_w  = alloc_meta_buf(ctx_ref_w.get(), cpu);

    auto build_selector = [&](ggml_context * ctx, ggml_cgraph * gf, ggml_tensor * w, ggml_tensor * h_in, ggml_tensor * hz, ggml_tensor * b,
                              ggml_tensor *& out_cands, ggml_tensor *& out_unary, ggml_tensor *& out_final) {
        ggml_tensor * logits = ggml_mul_mat(ctx, w, ggml_add(ctx, h_in, hz));
        logits = ggml_scale(ctx, ggml_tanh(ctx, ggml_scale(ctx, logits, 1.0f / 30.0f)), 30.0f);
        out_cands = ggml_set_name(ggml_top_k(ctx, logits, (int) top_k), "candidates");
        out_unary = ggml_set_name(ggml_reshape_2d(ctx, ggml_get_rows(ctx, ggml_reshape_3d(ctx, logits, 1, logits->ne[0], n_tokens), out_cands), top_k, n_tokens), "unary");
        out_final = ggml_set_name(ggml_add(ctx, out_unary, b), "final");
        ggml_set_output(out_cands);
        ggml_set_output(out_unary);
        ggml_set_output(out_final);
        ggml_build_forward_expand(gf, out_cands);
        ggml_build_forward_expand(gf, out_final);
    };

    ggml_context_ptr ctx_c = make_meta_ctx(graph_size, graph_size), ctx_ref = make_meta_ctx(graph_size, graph_size);
    ggml_cgraph * gf = ggml_new_graph_custom(ctx_c.get(), graph_size, false), * gf_ref = ggml_new_graph_custom(ctx_ref.get(), graph_size, false);
    ggml_tensor * cands = nullptr, * unary = nullptr, * final_t = nullptr, * cands_ref = nullptr, * unary_ref = nullptr, * final_ref = nullptr;
    build_selector(ctx_c.get(), gf, output_w, hidden_in, h_zero, bias, cands, unary, final_t);
    build_selector(ctx_ref.get(), gf_ref, output_w_ref, hidden_in_ref, h_zero_ref, bias_ref, cands_ref, unary_ref, final_ref);
    if (!backend_supports_op(meta_backend.get(), cands)) {
        return skip("%s does not support TOP_K", ggml_backend_name(meta_backend.get()));
    }
    ggml_backend_sched_reset(sched.get());
    ggml_backend_sched_reset(sched_ref.get());
    if (!ggml_backend_sched_alloc_graph(sched.get(), gf) || !ggml_backend_sched_alloc_graph(sched_ref.get(), gf_ref)) {
        return fail("failed to allocate selector graph");
    }
    if (split_downstream && (ggml_backend_sched_get_tensor_backend(sched.get(), cands) != meta_backend.get() ||
            ggml_backend_sched_get_tensor_backend(sched.get(), unary) != meta_backend.get() ||
            ggml_backend_sched_get_tensor_backend(sched.get(), final_t) != tail_backend ||
            ggml_backend_sched_get_n_splits(sched.get()) < 3)) {
        return fail("unexpected split placement (n_splits=%d)", ggml_backend_sched_get_n_splits(sched.get()));
    }

    std::mt19937 rng(98765);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> w_data((size_t) n_embd * (size_t) n_vocab), h_data((size_t) n_embd * (size_t) n_tokens);
    std::vector<float> hz_data((size_t) n_embd * (size_t) n_tokens, 0.0f), b_data((size_t) top_k * (size_t) n_tokens, 0.25f);
    for (float & v : w_data) {
        v = dist(rng);
    }
    ggml_backend_tensor_set(output_w, w_data.data(), 0, ggml_nbytes(output_w));
    ggml_backend_tensor_set(output_w_ref, w_data.data(), 0, ggml_nbytes(output_w_ref));
    ggml_backend_tensor_set(h_zero, hz_data.data(), 0, ggml_nbytes(h_zero));
    ggml_backend_tensor_set(h_zero_ref, hz_data.data(), 0, ggml_nbytes(h_zero_ref));
    ggml_backend_tensor_set(bias, b_data.data(), 0, ggml_nbytes(bias));
    ggml_backend_tensor_set(bias_ref, b_data.data(), 0, ggml_nbytes(bias_ref));

    const size_t n_out = (size_t) top_k * (size_t) n_tokens;
    std::vector<int32_t> got_cands(n_out), ref_cands(n_out);
    std::vector<float> got_unary(n_out), ref_unary(n_out), got_final(n_out);
    const float tol = ggml_backend_dev_type(ggml_backend_get_device(downstream_backend)) == GGML_BACKEND_DEVICE_TYPE_CPU ? 0.0f : 1e-4f;

    for (int eval = 0; eval < 2; eval++) {
        for (float & v : h_data) {
            v = dist(rng);
        }
        ggml_backend_tensor_set(hidden_in, h_data.data(), 0, ggml_nbytes(hidden_in));
        ggml_backend_tensor_set(hidden_in_ref, h_data.data(), 0, ggml_nbytes(hidden_in_ref));
        if (ggml_backend_sched_graph_compute(sched.get(), gf) != GGML_STATUS_SUCCESS ||
                ggml_backend_sched_graph_compute(sched_ref.get(), gf_ref) != GGML_STATUS_SUCCESS) {
            return fail("eval %d: selector compute failed", eval);
        }
        ggml_backend_tensor_get(cands, got_cands.data(), 0, ggml_nbytes(cands));
        ggml_backend_tensor_get(cands_ref, ref_cands.data(), 0, ggml_nbytes(cands_ref));
        ggml_backend_tensor_get(unary, got_unary.data(), 0, ggml_nbytes(unary));
        ggml_backend_tensor_get(unary_ref, ref_unary.data(), 0, ggml_nbytes(unary_ref));
        ggml_backend_tensor_get(final_t, got_final.data(), 0, ggml_nbytes(final_t));

        for (int64_t tok = 0; tok < n_tokens; tok++) {
            std::vector<std::pair<int32_t, float>> got_pairs, ref_pairs;
            for (int64_t t = 0; t < top_k; t++) {
                const size_t pos = (size_t) tok * (size_t) top_k + (size_t) t;
                got_pairs.emplace_back(got_cands[pos], got_unary[pos]);
                ref_pairs.emplace_back(ref_cands[pos], ref_unary[pos]);
                if (std::fabs(got_final[pos] - (got_unary[pos] + 0.25f)) > 1e-5f) {
                    return fail("eval %d tok %" PRId64 " t %" PRId64 ": final=%f != unary+0.25", eval, tok, t, got_final[pos]);
                }
            }
            std::sort(got_pairs.begin(), got_pairs.end());
            std::sort(ref_pairs.begin(), ref_pairs.end());
            for (int64_t t = 0; t < top_k; t++) {
                if (got_pairs[(size_t) t].first != ref_pairs[(size_t) t].first ||
                        std::fabs(got_pairs[(size_t) t].second - ref_pairs[(size_t) t].second) > tol) {
                    return fail("eval %d tok %" PRId64 " rank %" PRId64 ": got=(%d, %f) ref=(%d, %f)",
                        eval, tok, t, got_pairs[(size_t) t].first, got_pairs[(size_t) t].second,
                        ref_pairs[(size_t) t].first, ref_pairs[(size_t) t].second);
                }
            }
        }
    }
    return TEST_OK;
}

static void run_meta_tests(
        std::vector<ggml_backend_dev_t> devs, ggml_backend_t downstream_backend, ggml_backend_t cpu, const char * label) {
    static meta_split_table split_table;
    ggml_backend_dev_t meta_dev = ggml_backend_meta_device(devs.data(), devs.size(), meta_test_get_split_state, &split_table);
    const size_t n_devs = devs.size();
    const std::vector<int64_t> uneven_splits = make_balanced_splits(37, n_devs), zero_splits = make_zero_splits(n_devs);
    std::vector<int64_t> small_splits(n_devs, 2);
    small_splits[0] = 3;
    small_splits.back() = 29;

    log_maybe("=== Meta backend tests: %s (%s) ===\n\n", label, ggml_backend_dev_name(meta_dev));

    struct topk_case { const char * name; std::vector<int64_t> splits; int64_t ne1, ne2, k; bool special, nan; };
    for (const topk_case & tc : {
        topk_case{ "even 1-row",     make_balanced_splits(32, n_devs), 1, 1, 4, true,  false },
        topk_case{ "uneven 3D",      uneven_splits,                    3, 2, 5, true,  false },
        topk_case{ "small slice <k", small_splits,                     4, 1, 8, true,  true  },
        topk_case{ "zero slice",     zero_splits,                      3, 1, 4, false, false },
    }) {
        case_begin("test_meta_top_k_axis0 %-8s %s", label, tc.name);
        case_end(test_meta_top_k_axis0(meta_dev, split_table, cpu, tc.splits, tc.ne1, tc.ne2, tc.k, tc.special, tc.nan));
    }

    struct gr_case { const char * name; ggml_type type; int64_t d0; std::vector<int64_t> splits; int64_t n_idx, ne2; bool single; };
    for (const gr_case & gc : {
        gr_case{ "F32 d0=1 spread",      GGML_TYPE_F32,  1, uneven_splits, 6, 3, false },
        gr_case{ "F32 d0=8 single",      GGML_TYPE_F32,  8, uneven_splits, 5, 2, true  },
        gr_case{ "F16 d0=8",             GGML_TYPE_F16,  8, uneven_splits, 5, 2, false },
        gr_case{ "Q8_0 d0=32",           GGML_TYPE_Q8_0, 32, uneven_splits, 5, 2, false },
        gr_case{ "I32 d0=4",             GGML_TYPE_I32,  4, uneven_splits, 5, 2, false },
        gr_case{ "F32 zero slice",       GGML_TYPE_F32,  4, zero_splits,   6, 2, false },
    }) {
        case_begin("test_meta_get_rows_axis1 %-8s %s", label, gc.name);
        case_end(test_meta_get_rows_axis1(meta_dev, split_table, cpu, gc.type, gc.d0, gc.splits, gc.n_idx, gc.ne2, gc.single));
    }

    const bool meta_is_host = ggml_backend_buft_is_host(ggml_backend_dev_buffer_type(meta_dev));
    for (bool split_downstream : { false, true }) {
        if (split_downstream && meta_is_host) {
            // host Meta buffers look host-accessible to CPU, so cross-split requires non-host devices
            continue;
        }
        for (int64_t n_tokens : { 1, 16 }) {
            case_begin("test_meta_dflash2_selector %-8s split=%d n_tokens=%" PRId64, label, split_downstream, n_tokens);
            case_end(test_meta_dflash2_selector_chain(meta_dev, split_table, downstream_backend, cpu, n_devs, n_tokens, split_downstream));
        }
    }
    log_maybe("\n");
}

static const char * dev_type_name(enum ggml_backend_dev_type type) {
    switch (type) {
        case GGML_BACKEND_DEVICE_TYPE_CPU:   return "CPU";
        case GGML_BACKEND_DEVICE_TYPE_GPU:   return "GPU";
        case GGML_BACKEND_DEVICE_TYPE_IGPU:  return "IGPU";
        case GGML_BACKEND_DEVICE_TYPE_ACCEL: return "ACCEL";
        case GGML_BACKEND_DEVICE_TYPE_META:  return "META";
    }
    return "UNKNOWN";
}

static bool initialize_backends(std::vector<ggml_backend_ptr> & backends) {

    // cf. GGML_SCHED_MAX_BACKENDS
    const size_t max_backends = 16;

    for (size_t i = 0; i < ggml_backend_dev_count() && backends.size() + 1 < max_backends; i++) {
        ggml_backend_dev_t dev = ggml_backend_dev_get(i);
        log_maybe("device %2zu: %-10s %-5s (%s)\n", i, ggml_backend_dev_name(dev),
                dev_type_name(ggml_backend_dev_type(dev)), ggml_backend_dev_description(dev));

        const enum ggml_backend_dev_type type = ggml_backend_dev_type(dev);
        // Exclude ACCEL devices as they run in tandem with the CPU backend and only implement matmul, the tests here require ADD
        if (type == GGML_BACKEND_DEVICE_TYPE_CPU || type == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
            continue;
        }

        ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
        if (backend == nullptr) {
            printf("failed to initialize %s, skipping it\n", ggml_backend_dev_name(dev));
            continue;
        }

        backends.emplace_back(backend);
    }

    if (backends.empty()) {
        printf("no non-CPU backend found, skipping\n");
        return false;
    }

    // ggml_backend_sched_new requires the CPU backend to be the last one
    backends.emplace_back(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(backends.back() != nullptr);

    for (const ggml_backend_ptr & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());

        log_maybe("backend: %-10s host_buft = %d (%s)\n", ggml_backend_name(backend.get()),
                ggml_backend_dev_host_buffer_type(dev) != nullptr, ggml_backend_dev_description(dev));
    }
    log_maybe("\n");
    return true;
}


int main(int argc, char ** argv) {
    for (int i = 1; i < argc; i++) {
        if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "--verbose") == 0) {
            print_log = true;
        } else if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
            printf("Usage: %s [-v|--verbose]\n", argv[0]);
            return 0;
        } else {
            fprintf(stderr, "unknown argument: %s\n", argv[i]);
            fprintf(stderr, "Usage: %s [-v|--verbose]\n", argv[0]);
            return 1;
        }
    }

    ggml_backend_load_all();

    auto finish_tests = [&]() -> int {
        if (print_log || n_ok + n_skip != n_test) {
            printf("%d/%d tests passed", n_ok, n_test);
            if (n_skip > 0) {
                printf(", %d skipped", n_skip);
            }
            printf("\n");
        }
        return n_ok + n_skip == n_test ? 0 : 1;
    };

    // run CPU Meta tests even when no non-CPU backends exist
    {
        ggml_backend_dev_t cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        if (cpu_dev != nullptr) {
            ggml_backend_ptr cpu_backend(ggml_backend_dev_init(cpu_dev, nullptr));
            GGML_ASSERT(cpu_backend != nullptr);
            run_meta_tests({ cpu_dev, cpu_dev }, cpu_backend.get(), cpu_backend.get(), "CPUx2");
            run_meta_tests({ cpu_dev, cpu_dev, cpu_dev }, cpu_backend.get(), cpu_backend.get(), "CPUx3");
        }
    }

    std::vector<ggml_backend_ptr> backends;

    // nothing else to test with synchronous CPU backend only
    if (!initialize_backends(backends)) {
        return finish_tests();
    }

    // the tests only borrow the backends, the ownership stays with this vector
    std::vector<ggml_backend_t> backend_ptrs;
    for (const ggml_backend_ptr & backend : backends) {
        backend_ptrs.push_back(backend.get());
    }

    ggml_backend_t cpu = backend_ptrs.back();
    const size_t n_non_cpu_backends = backend_ptrs.size() - 1;

    // group homogeneous multi-GPU devices by backend registry for Meta tests
    std::map<ggml_backend_reg_t, std::vector<size_t>> dev_groups;
    for (size_t b_id = 0; b_id < n_non_cpu_backends; b_id++) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[b_id]);
        dev_groups[ggml_backend_dev_backend_reg(dev)].push_back(b_id);
    }
    for (const auto & entry : dev_groups) {
        if (entry.second.size() < 2) {
            continue;
        }
        std::vector<ggml_backend_dev_t> group_devs;
        for (size_t b_id : entry.second) {
            group_devs.push_back(ggml_backend_get_device(backend_ptrs[b_id]));
        }
        run_meta_tests(group_devs, backend_ptrs[entry.second[0]], cpu, ggml_backend_reg_name(entry.first));
    }

    // Test cases for single backends against CPU backend
    for (size_t b_id = 0; b_id < n_non_cpu_backends; b_id++) {
        ggml_backend_t backend      = backend_ptrs[b_id];
        const char *   name_backend = ggml_backend_name(backend);

        for (bool use_device_host_buft : { false, true }) {
            // without a host buffer type this case is a duplicate of the pageable one
            if (use_device_host_buft && ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend)) == nullptr) {
                continue;
            }

            log_maybe("=== Backend: %s, CPU sched buft: %s ===\n\n", name_backend, use_device_host_buft ? "device_host" : "pageable");

            case_begin("test_inplace_placement %-8s", name_backend);
            case_end(test_inplace_placement(backend, cpu, use_device_host_buft));

            case_begin("test_mul_mat_shared_src1              %-8s", name_backend);
            case_end(test_mul_mat_shared_src1(backend, cpu, use_device_host_buft));

            for (int32_t sleep_us : {50, 60, 70, 80,  400, 500, 600, 700, 1000, 10000}) {
                for (int tensor_len : { 2, 2048, 4096, 8192, 1600}) {
                    case_begin("test_inputless_splits_scheduling      %-8s sleep_us = %6d, tensor_len = %4d", name_backend, sleep_us, tensor_len);
                    case_end(test_inputless_splits_scheduling(backend, cpu, tensor_len, sleep_us, use_device_host_buft));
                }
            }

            if (!use_device_host_buft) {
                for (int tensor_len : { 2, 4096 }) {
                    case_begin("test_host_weight_read_by_several_splits %-8s tensor_len = %4d", name_backend, tensor_len);
                    case_end(test_host_weight_read_by_several_splits(backend, cpu, tensor_len));
                }
            }

            for (bool parallel : { false, true }) {
                for (int32_t sleep_us : { 1000, 10000 }) {
                    for (int tensor_len : { 2, 4096 }) {
                        case_begin("test_user_input_overwrite_after_async %-8s parallel = %d, sleep_us = %5d, tensor_len = %4d",
                                name_backend, parallel, sleep_us, tensor_len);
                        case_end(test_user_input_overwrite_after_async(backend, cpu, tensor_len, sleep_us, parallel, use_device_host_buft));
                    }
                }
            }

            log_maybe("\n");
        }
    }

    // Test cases for all present backend subsets
    for (bool use_device_host_buft : { false, true }) {
        // create_test_scheduler takes the host buffer type from the first backend
        if (use_device_host_buft && ggml_backend_dev_host_buffer_type(ggml_backend_get_device(backend_ptrs[0])) == nullptr) {
            continue;
        }

        log_maybe("=== all backends, CPU sched buft: %s ===\n\n", use_device_host_buft ? "device_host" : "pageable");

        for (int n_lanes : { 8, 16 }) {
            for (int n_rounds : { 5, 13, 64 }) {
                for (int tensor_len : { 2, 4096 }) {
                    case_begin("stress_test_dag        n_lanes = %2d, n_rounds = %2d, tensor_len = %4d", n_lanes, n_rounds, tensor_len);
                    case_end(stress_test_dag(backend_ptrs, n_lanes, n_rounds, tensor_len, use_device_host_buft));
                }
            }
        }

        log_maybe("\n");

        for (int tensor_len : { 2, 4096 }) {
            for (int32_t sleep_us : { 0, 80 }) {
                case_begin("test_chain_all_backends sleep_us = %4d, tensor_len = %4d", sleep_us, tensor_len);
                case_end(test_chain_all_backends(backend_ptrs, tensor_len, sleep_us, use_device_host_buft));
            }
        }

        log_maybe("\n");

        for (int n_laps : { 1, 4, 64 }) {
            for (int tensor_len : { 2, 4096 }) {
                case_begin("stress_test_linked_list n_laps = %3d, tensor_len = %4d", n_laps, tensor_len);
                case_end(stress_test_linked_list(backend_ptrs, n_laps, tensor_len, use_device_host_buft));
            }
        }

        log_maybe("\n");

        // every ordered pair of backends is the sender and the receiver of a copy
        for (size_t backend_a = 0; backend_a < backend_ptrs.size(); backend_a++) {
            for (size_t backend_b = 0; backend_b < backend_ptrs.size(); backend_b++) {
                if (backend_a == backend_b) {
                    continue;
                }

                const char * name_a = ggml_backend_name(backend_ptrs[backend_a]);
                const char * name_b = ggml_backend_name(backend_ptrs[backend_b]);

                for (bool inputs_on_sender : { false, true }) {
                    for (bool parallel : { false, true }) {
                        for (int tensor_len : { 1, 4096 }) {
                            case_begin("test_pair_user_inputs     %-8s -> %-8s inputs on %-8s parallel = %d, tensor_len = %4d",
                                    name_a, name_b, inputs_on_sender ? "sender" : "receiver", parallel, tensor_len);
                            case_end(test_pair_user_inputs(backend_ptrs, (int) backend_a, (int) backend_b, tensor_len,
                                    /*n_inputs =*/ 4, inputs_on_sender, parallel, use_device_host_buft));
                        }
                    }
                }

                for (int tensor_len : { 1, 4096 }) {
                    for (int32_t sleep_us : { 0, 80 }) {
                        case_begin("test_y_shaped        %-8s -> %-8s sleep_us = %4d, tensor_len = %4d", name_a, name_b, sleep_us, tensor_len);
                        case_end(test_y_shaped_graph(backend_ptrs, (int) backend_a, (int) backend_b, tensor_len, sleep_us, use_device_host_buft));
                    }
                }
            }
        }

        log_maybe("\n");
    }

    return finish_tests();
}
