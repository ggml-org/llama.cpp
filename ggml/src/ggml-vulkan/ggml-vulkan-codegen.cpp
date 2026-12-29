#include "ggml-vulkan-codegen.h"
#include "ggml-vulkan-common.h"
#include "ggml-impl.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <mutex>
#include <set>
#include <sstream>

bool ggml_vk_codegen_enabled(const vk_device & device) {
    GGML_UNUSED(device);
    static const bool env = getenv("GGML_VK_DISABLE_CODEGEN") == nullptr;
    return env;
}

std::vector<vk_epilogue> & vk_epilogue_cache::get(uint64_t uid, int n_nodes) {
    auto it = graphs.find(uid);
    if (it == graphs.end()) {
        // Over budget, drop the least recently used graphs.
        while (!graphs.empty() && nodes + n_nodes > max_nodes) {
            auto lru = std::min_element(graphs.begin(), graphs.end(),
                [](const auto & a, const auto & b) { return a.second.last_use < b.second.last_use; });
            nodes -= lru->second.epilogues.size();
            graphs.erase(lru);
        }
        it = graphs.emplace(uid, graph{}).first;
    }
    graph & g = it->second;
    if (g.epilogues.size() < (size_t) n_nodes) {
        nodes += n_nodes - g.epilogues.size();
        g.epilogues.resize(n_nodes);
    }
    g.last_use = ++uses;
    return g.epilogues;
}

static bool codegen_verbose() {
    static const bool v = getenv("GGML_VK_CODEGEN_VERBOSE") != nullptr;
    return v;
}

static double ms_since(std::chrono::steady_clock::time_point t) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
}

//
// Epilogue detection
//

// The GLSL function in unary_ops.glsl for a unary op, or nullptr if it isn't supported.
static const char * unary_op_function(ggml_unary_op op) {
    switch (op) {
        case GGML_UNARY_OP_ABS:         return "op_abs";
        case GGML_UNARY_OP_SGN:         return "op_sgn";
        case GGML_UNARY_OP_NEG:         return "op_neg";
        case GGML_UNARY_OP_STEP:        return "op_step";
        case GGML_UNARY_OP_TANH:        return "op_tanh";
        case GGML_UNARY_OP_ELU:         return "op_elu";
        case GGML_UNARY_OP_RELU:        return "op_relu";
        case GGML_UNARY_OP_SIGMOID:     return "op_sigmoid";
        case GGML_UNARY_OP_GELU:        return "op_gelu";
        case GGML_UNARY_OP_GELU_QUICK:  return "op_gelu_quick";
        case GGML_UNARY_OP_SILU:        return "op_silu";
        case GGML_UNARY_OP_HARDSWISH:   return "op_hardswish";
        case GGML_UNARY_OP_HARDSIGMOID: return "op_hardsigmoid";
        case GGML_UNARY_OP_EXP:         return "op_exp";
        case GGML_UNARY_OP_EXPM1:       return "op_expm1";
        case GGML_UNARY_OP_SOFTPLUS:    return "op_softplus";
        case GGML_UNARY_OP_GELU_ERF:    return "op_gelu_erf";
        case GGML_UNARY_OP_FLOOR:       return "op_floor";
        case GGML_UNARY_OP_CEIL:        return "op_ceil";
        case GGML_UNARY_OP_ROUND:       return "op_round";
        case GGML_UNARY_OP_TRUNC:       return "op_trunc";
        default:                        return nullptr;
    }
}

// The activation function of a GLU op (act in act(a) * b), from unary_ops.glsl.
static const char * glu_activation_function(ggml_glu_op op) {
    switch (op) {
        case GGML_GLU_OP_REGLU:       return "op_relu";
        case GGML_GLU_OP_GEGLU:       return "op_gelu";
        case GGML_GLU_OP_SWIGLU:      return "op_silu";
        case GGML_GLU_OP_GEGLU_ERF:   return "op_gelu_erf";
        case GGML_GLU_OP_GEGLU_QUICK: return "op_gelu_quick";
        default:                      return nullptr;
    }
}

// Types the generated code can read and write.
static bool supported_type(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_F16 || type == GGML_TYPE_BF16;
}

// The push constants are the anchor's, followed by an element offset (uint) for each tensor.
static uint32_t epilogue_push_constant_size(uint32_t anchor_size, size_t n_tensors) {
    return (anchor_size + 3) / 4 * 4 + 4 * (uint32_t) n_tensors;
}

size_t ggml_vk_codegen_max_tensors(const vk_device & device, size_t anchor_push_constant_size) {
    // For testing: GGML_VK_CODEGEN_PUSH_LIMIT=128 simulates a device with the minimum push constant size.
    static const char * env = getenv("GGML_VK_CODEGEN_PUSH_LIMIT");
    size_t limit = device->properties.limits.maxPushConstantsSize;
    if (env) {
        limit = std::min<size_t>(limit, strtoul(env, nullptr, 10));
    }
    const size_t base  = epilogue_push_constant_size((uint32_t) anchor_push_constant_size, 0);
    return limit > base ? (limit - base) / 4 : 0;
}

// The part of make_step that depends on the shapes, the layouts and the sizes of the tensors: it
// checks them, and fills in the step's shape and the offsets that depend on them. Only graph_compute
// calls it. graph_optimize plans the order and the allocation dependencies without it, so that the
// plan is the same for every batch (see vk_epilogue_rules::plan). row_size is as for make_step.
static bool step_layout(const ggml_tensor * node, const ggml_tensor * x, int64_t row_size, vk_epilogue & ep,
                        vk_epilogue_step & step) {
    // An empty tensor has nothing to compute, and the shape math would divide by zero.
    if (ggml_is_empty(node) || ggml_is_empty(x)) {
        return false;
    }
    // The shape of a step is that of its result. For SET_ROWS and CONCAT, which store x, it is x's.
    const bool stores_x = node->op == GGML_OP_SET_ROWS || node->op == GGML_OP_CONCAT;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        step.ne[d] = stores_x ? x->ne[d] : node->ne[d];
    }
    // A step's result is only written to memory if it's an output, and then emit_store uses its
    // strides. So the layout doesn't matter, only that the strides are whole elements.
    auto const whole_elements = [](const ggml_tensor * t) {
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            if (t->nb[d] % ggml_type_size(t->type) != 0) {
                return false;
            }
        }
        return true;
    };
    switch (node->op) {
        case GGML_OP_RESHAPE:
            return true;
        case GGML_OP_VIEW:
            // A view that covers all of x in the same layout amounts to a reshape. view_offs is
            // relative to the base tensor, and x may itself be a view of it.
            return node->view_offs == (x->view_src ? x->view_offs : 0) && ggml_nelements(node) == ggml_nelements(x) &&
                   ggml_is_contiguous(node);
        case GGML_OP_SET_ROWS:
            return whole_elements(node->src[2]);
        case GGML_OP_CONCAT: {
            // Each thread also copies some elements of the other input. Only allow a few per thread
            // (e.g. a conv state); for more, a separate dispatch is better. An empty other part would
            // get a binding of size zero.
            const ggml_tensor * other      = node->src[0] == x ? node->src[1] : node->src[0];
            const int           dim        = ggml_get_op_params_i32(node, 0);
            const int64_t       max_copies = 8;
            return whole_elements(node) && whole_elements(other) && !ggml_is_empty(other) &&
                   (other->ne[dim] + x->ne[dim] - 1) / x->ne[dim] <= max_copies;
        }
        case GGML_OP_CONT:
        case GGML_OP_DUP:
        case GGML_OP_CPY:
            return whole_elements(node) && ggml_nelements(node) == ggml_nelements(x);
        case GGML_OP_GLU:
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            // The other input may be broadcast to x's shape, but x itself is never broadcast.
            const bool          x_is_src0 = node->src[0] == x;
            const ggml_tensor * other     = x_is_src0 ? node->src[1] : node->src[0];
            return whole_elements(node) && whole_elements(other) &&
                   (x_is_src0 ? ggml_can_repeat(other, x) : ggml_are_same_shape(other, x));
        }
        case GGML_OP_ROPE: {
            // The row step needs the whole row in shared memory.
            const int mode   = ggml_get_op_params_i32(node, 2);
            const int n_dims = ggml_get_op_params_i32(node, 1);
            const int n_offs = ggml_get_op_params_i32(node, 15);
            if (!whole_elements(node) || x->ne[0] != row_size || n_offs + n_dims > x->ne[0]) {
                return false;
            }
            // The four position components of mrope and imrope are n_tokens apart, in the entries that
            // make_step_ops added after the first.
            if (mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE) {
                for (int i = 1; i < 4; ++i) {
                    ep.tensors[step.operand + i].offset += i * x->ne[2] * node->src[1]->nb[0];
                }
            }
            return true;
        }
        default:
            return whole_elements(node);
    }
}

// The part of make_step that checks the op, its parameters, the types and which tensors the node
// reads, and fills in the step. It must not look at shapes, layouts or sizes, which can depend on the
// batch (see step_layout).
static bool make_step_ops(const ggml_cgraph * cgraph, int anchor_idx, int node_idx, const ggml_tensor * x,
                          int64_t row_size, const std::function<bool(const ggml_tensor *)> & ready,
                          uint64_t max_binding_size, vk_epilogue & ep, vk_epilogue_step & step) {
    const ggml_tensor * node = cgraph->nodes[node_idx];
    memset(&step, 0, sizeof(step)); // the padding too, since the pipeline signature includes the raw bytes
    step.node = node_idx - anchor_idx;
    step.branch = -1;
    step.op = node->op;
    step.type = node->type;
    step.operand = -1;
    step.index = -1;

    if (node->op == GGML_OP_RESHAPE || node->op == GGML_OP_VIEW) {
        return node->src[0] == x;
    }

    // the tensors it reads belong to this step, which will be at this index
    const int step_idx = (int) ep.steps.size();
    auto add_tensor = [&](const ggml_tensor * t) { return ep.add_tensor(t, step_idx, false, 0, max_binding_size); };

    if (node->op == GGML_OP_SET_ROWS) {
        // A store: each row of x goes to the row of dst (src[2]) given by the row ids (src[1]).
        const ggml_tensor * rows = node->src[1];
        const ggml_tensor * dst  = node->src[2];
        if (node->src[0] != x || !supported_type(dst->type) ||
            (rows->type != GGML_TYPE_I32 && rows->type != GGML_TYPE_I64) || !ready(rows)) {
            return false;
        }
        step.index = add_tensor(rows);
        return true;
    }

    if (node->op == GGML_OP_CONCAT) {
        // A store: x is written to its part of the result. The other input must already be computed.
        const bool x_is_src0 = node->src[0] == x;
        const bool x_is_src1 = node->src[1] == x;
        const ggml_tensor * other = x_is_src0 ? node->src[1] : node->src[0];
        if (x_is_src0 == x_is_src1 || !supported_type(node->type) || other->type != node->type || !ready(other)) {
            return false;
        }
        step.operand   = add_tensor(other);
        step.x_is_src1 = x_is_src1;
        step.dim       = ggml_get_op_params_i32(node, 0);
        return true;
    }

    if (!supported_type(node->type)) {
        return false;
    }

    // CONT and DUP don't change the value. CPY is a store, in the layout and type of its destination.
    if (node->op == GGML_OP_CONT || node->op == GGML_OP_DUP || node->op == GGML_OP_CPY) {
        return node->src[0] == x;
    }

    switch (node->op) {
        case GGML_OP_GLU:
            // Only the split form, with two inputs, is elementwise.
            step.glu_op = ggml_get_glu_op(node);
            step.params[0] = ggml_get_op_params_f32(node, 2);
            step.params[1] = ggml_get_op_params_f32(node, 3);
            if (node->src[1] == nullptr || (step.glu_op != GGML_GLU_OP_SWIGLU_OAI && !glu_activation_function(step.glu_op))) {
                return false;
            }
            [[fallthrough]];
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const bool x_is_src0 = node->src[0] == x;
            const bool x_is_src1 = node->src[1] == x;
            if (x_is_src0 == x_is_src1) {
                return false; // x must be exactly one of the inputs
            }
            const ggml_tensor * other = x_is_src0 ? node->src[1] : node->src[0];
            if (!supported_type(other->type)) {
                return false;
            }
            if (!ready(other)) {
                return false;
            }
            step.operand   = ep.add_tensor(other, step_idx, true, 0, max_binding_size);
            step.x_is_src1 = x_is_src1;
            return true;
        }
        case GGML_OP_ADD_ID: {
            // Adds a per-expert bias: x + bias[:, ids[i1, i2]].
            const ggml_tensor * bias = node->src[1];
            const ggml_tensor * ids  = node->src[2];
            if (node->src[0] != x || !supported_type(bias->type) || ids->type != GGML_TYPE_I32 ||
                !ready(bias) || !ready(ids)) {
                return false;
            }
            step.operand = add_tensor(bias);
            step.index   = add_tensor(ids);
            return true;
        }
        case GGML_OP_SCALE:
            step.params[0] = ggml_get_op_params_f32(node, 0);
            step.params[1] = ggml_get_op_params_f32(node, 1);
            return node->src[0] == x;
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
            return node->src[0] == x;
        case GGML_OP_CLAMP:
            step.params[0] = ggml_get_op_params_f32(node, 0);
            step.params[1] = ggml_get_op_params_f32(node, 1);
            return node->src[0] == x;
        case GGML_OP_UNARY:
            step.unary_op = ggml_get_unary_op(node);
            return node->src[0] == x && unary_op_function(step.unary_op) != nullptr;
        case GGML_OP_ROPE: {
            // A row step: each element needs its partner in the pair, from the row in shared memory.
            const int32_t * ip = (const int32_t *) node->op_params;
            const float *   fp = (const float *)   node->op_params;
            const int mode = ip[2], n_dims = ip[1], n_offs = ip[15];
            const ggml_tensor * pos = node->src[1];
            const ggml_tensor * ff  = node->src[2];
            // mrope and imrope have four position components of n_tokens each. Each gets its own entry, and
            // they share one binding. step_layout sets the offsets of the entries after the first.
            const bool multi = mode == GGML_ROPE_TYPE_MROPE || mode == GGML_ROPE_TYPE_IMROPE;
            const size_t n_pos = multi ? 4 : 1;
            if (row_size == 0 || node->src[0] != x ||
                (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX && !multi) || n_dims % 2 != 0 || n_offs % 2 != 0 ||
                pos->type != GGML_TYPE_I32 || !ready(pos) ||
                (ff && (ff->type != GGML_TYPE_F32 || !ready(ff)))) {
                return false;
            }
            float corr[2];
            ggml_rope_yarn_corr_dims(n_dims, ip[4], fp[5], fp[9], fp[10], ggml_rope_get_truncate(node), corr);
            step.rope = { mode, n_dims, n_offs, powf(fp[5], -2.0f / n_dims), fp[6], fp[7], fp[8], corr[0], corr[1], {} };
            if (multi) {
                memcpy(step.rope.sections, ip + 11, sizeof(step.rope.sections));
            }
            step.operand = add_tensor(pos);
            for (size_t i = 1; i < n_pos; ++i) {
                ep.add_tensor(pos, step_idx, false, 0, max_binding_size);
            }
            step.index   = ff ? add_tensor(ff) : -1;
            return true;
        }
        default:
            return false;
    }
}

// Makes a step from node node_idx, which reads x, the current value, and adds the tensors it reads
// to ep. Returns false if the node can't be fused. The node's other inputs must be ready, i.e.
// computed before the anchor. row_size is the row length a row step may use, or 0 if a row step
// isn't allowed here. The caller checks that the tensors fit. max_binding_size is the most bytes a
// binding may cover (see vk_epilogue::add_tensor). In planning mode (graph_optimize), only the op, its
// parameters, the types and which tensors the node reads are checked (make_step_ops); otherwise also
// the shapes and the layouts (step_layout).
static bool make_step(const ggml_cgraph * cgraph, int anchor_idx, int node_idx, const ggml_tensor * x,
                      int64_t row_size, const std::function<bool(const ggml_tensor *)> & ready,
                      uint64_t max_binding_size, bool plan, vk_epilogue & ep, vk_epilogue_step & step) {
    const size_t n_tensors = ep.tensors.size();
    if (!make_step_ops(cgraph, anchor_idx, node_idx, x, row_size, ready, max_binding_size, ep, step) ||
        (!plan && !step_layout(cgraph->nodes[node_idx], x, row_size, ep, step))) {
        ep.truncate_tensors(n_tensors);
        return false;
    }
    return true;
}

// Drops the last step of the trunk, and the tensors it added.
static void drop_last_trunk_step(vk_epilogue & ep) {
    const int last = (int) ep.steps.size() - 1;
    size_t n = ep.tensors.size();
    while (n > 0 && ep.tensors[n - 1].step == last) {
        --n;
    }
    ep.truncate_tensors(n);
    if (ep.row_step == last) {
        ep.row_step = -1;
    }
    ep.n_trunk--;
    ep.steps.pop_back();
}

// Describes v as a view of x. Fails unless x is contiguous, so that an element's position in memory
// is its index in the trunk, and each element of x appears at most once in v. That holds when each
// stride, in increasing order, is larger than the extent covered by the smaller strides.
// In planning mode (graph_optimize), only the type and the base tensor are checked.
static bool view_of(const ggml_tensor * v, const ggml_tensor * x, vk_epilogue_view & view, bool plan = false) {
    const ggml_tensor * base = x->view_src ? x->view_src : x;
    if (v->type != x->type || v->view_src != base) {
        return false;
    }
    if (plan) {
        return true;
    }
    const size_t base_offs = x->view_src ? x->view_offs : 0;
    const size_t esize     = ggml_type_size(x->type);
    if (!ggml_is_contiguous(x) || v->view_offs < base_offs || (v->view_offs - base_offs) % esize != 0 || ggml_is_empty(v)) {
        return false;
    }
    view.offset = (int64_t) ((v->view_offs - base_offs) / esize);
    int order[GGML_MAX_DIMS];
    int n = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (v->nb[d] % esize != 0) {
            return false;
        }
        view.ne[d]     = v->ne[d];
        view.stride[d] = (int64_t) (v->nb[d] / esize);
        if (v->ne[d] > 1) {
            order[n++] = d;
        }
    }
    std::sort(order, order + n, [&](int a, int b) { return view.stride[a] < view.stride[b]; });
    int64_t span = 0; // the largest offset reached by the dimensions checked so far
    for (int k = 0; k < n; ++k) {
        const int d = order[k];
        if (view.stride[d] <= span) {
            return false;
        }
        span += view.stride[d] * (view.ne[d] - 1);
    }
    return view.offset + span < ggml_nelements(x);
}

// The end of the elements of x that its view v contains, as an element index in x.
static int64_t view_end(const ggml_tensor * v, const ggml_tensor * x) {
    const size_t x_offs = x->view_src ? x->view_offs : 0;
    return (int64_t) ((v->view_offs - x_offs + ggml_nbytes(v)) / ggml_type_size(x->type));
}

// State of the epilogue search for one anchor.
struct epilogue_search {
    const ggml_cgraph *       cgraph;
    int                       anchor_idx;
    const vk_epilogue_rules & rules;
    vk_epilogue &             ep;

    const ggml_tensor * node(int i) const { return cgraph->nodes[i]; }
    int use_count(int i) const { return ggml_node_get_use_count(cgraph, i); }
    // the last node the search may look at
    int last() const { return std::min(rules.max_node, cgraph->n_nodes - 1); }
    // the nodes up to last() that read node i
    std::vector<int> readers(int i) const {
        std::vector<int> r;
        for (int j = i + 1; j <= last(); ++j) {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                if (node(j)->src[k] == node(i)) {
                    r.push_back(j);
                    break;
                }
            }
        }
        return r;
    }
    bool may_take(int i) const { return !rules.node_ok || rules.node_ok(i); }
    // Makes a step from node i reading value x. outputs is the number of outputs to leave room for,
    // which are added later: e.g. a new branch reserves its own output and maybe a store of the
    // trunk's result. The tensors the step reads and the reserved outputs must fit, both in the push
    // constants (one offset per entry) and in the bindings (one per distinct tensor). Only the trunk
    // may have a row step, and only one.
    bool make(int i, const ggml_tensor * x, size_t outputs, bool trunk, vk_epilogue_step & step) const {
        const int64_t row_size = trunk && ep.row_step < 0 ? rules.row_size : 0;
        const size_t n_tensors = ep.tensors.size();
        if (!make_step(cgraph, anchor_idx, i, x, row_size, rules.ready, rules.max_binding_size, rules.plan, ep, step)) {
            return false;
        }
        if (ep.tensors.size() + outputs > rules.max_tensors || ep.buffers.size() + outputs > rules.max_buffers) {
            ep.truncate_tensors(n_tensors);
            return false;
        }
        return true;
    }
    // Adds a step made by make(), to the trunk or to branch step.branch.
    void push(const vk_epilogue_step & step) {
        const int idx = (int) ep.steps.size();
        if (step.op == GGML_OP_ROPE) {
            ep.row_step = idx;
        }
        if (step.branch < 0) {
            ep.n_trunk++;
        } else {
            ep.branches[step.branch].last_step = idx;
        }
        ep.steps.push_back(step);
    }
};

static bool is_store(const vk_epilogue_step & s) {
    return s.op == GGML_OP_CPY || s.op == GGML_OP_SET_ROWS || s.op == GGML_OP_CONCAT;
}

// Builds the trunk by following the anchor's result through nodes that each have exactly one
// reader. Returns the index of the trunk's last node, or the anchor's index if the trunk is empty.
static int find_trunk(epilogue_search & s) {
    int x_idx = s.anchor_idx;
    for (;;) {
        const ggml_tensor * x = s.node(x_idx);
        const std::vector<int> readers = s.readers(x_idx);
        vk_epilogue_step step;
        if (readers.size() != 1 || s.use_count(x_idx) != 1 || (x->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            (!s.ep.steps.empty() && is_store(s.ep.steps.back())) || !s.may_take(readers[0]) ||
            !s.make(readers[0], x, 1, true, step)) {
            return x_idx;
        }
        s.push(step);
        x_idx = readers[0];
    }
}

// A value found while building the branches: the trunk's result, a view of it, or the latest result
// of a branch.
struct branch_value {
    const ggml_tensor * t;
    int                 idx;
    int                 branch; // the branch it belongs to, or -1 for the trunk's result and its views
};

// Builds the branches. Each node that reads the trunk's result, or a view of it such as a slice or
// a permutation, starts a branch. A branch continues while its result has exactly one reader.
// Returns all the values visited.
static std::vector<branch_value> find_branches(epilogue_search & s, int x_idx) {
    const ggml_tensor * x = s.node(x_idx);
    std::vector<branch_value> values = { { x, x_idx, -1 } };
    for (size_t v = 0; v < values.size(); ++v) {
        const branch_value cur = values[v];
        if (cur.branch >= 0) {
            // A branch continues from its latest result, unless that has other readers or was a store.
            const vk_epilogue_step & last = s.ep.steps[s.ep.branches[cur.branch].last_step];
            if (s.anchor_idx + last.node != cur.idx || s.use_count(cur.idx) != 1 ||
                (cur.t->flags & GGML_TENSOR_FLAG_OUTPUT) || is_store(last)) {
                continue;
            }
        }
        for (int j : s.readers(cur.idx)) {
            const ggml_tensor * node = s.node(j);
            if (!s.may_take(j)) {
                continue;
            }
            vk_epilogue_step step;
            if (cur.branch < 0 && ggml_op_is_empty(node->op)) {
                // A view of the trunk's result: its readers may start branches.
                vk_epilogue_view view;
                if (view_of(node, x, view, s.rules.plan)) {
                    values.push_back({ node, j, -1 });
                }
                continue;
            }
            if (cur.branch < 0) {
                // A new branch. Leave room for its output, and for storing the trunk's result.
                if (!s.make(j, cur.t, s.ep.branches.size() + 2, false, step)) {
                    continue;
                }
                vk_epilogue_branch branch;
                branch.has_view = cur.t != x;
                if (branch.has_view) {
                    view_of(cur.t, x, branch.view, s.rules.plan);
                }
                step.branch = (int) s.ep.branches.size();
                s.ep.branches.push_back(branch);
            } else {
                if (!s.make(j, cur.t, s.ep.branches.size() + 1, false, step)) {
                    continue;
                }
                step.branch = cur.branch;
            }
            s.push(step);
            values.push_back({ node, j, step.branch });
        }
    }
    return values;
}

// Adds a branch that stores the result of node i as it is.
static void add_store_branch(epilogue_search & s, int i, std::vector<int> & outputs) {
    vk_epilogue_branch branch;
    branch.out      = s.ep.add_tensor(s.node(i), -1);
    branch.out_node = i - s.anchor_idx;
    s.ep.branches.push_back(branch);
    outputs.push_back(i);
}

// Whether these nodes (in ascending order) can be fused: no node outside them may read one of them,
// except the outputs.
static bool can_fuse(const epilogue_search & s, const std::vector<int> & idxs, const std::vector<int> & outputs) {
    std::vector<ggml_op> ops;
    for (int i : idxs) {
        ops.push_back(s.node(i)->op);
    }
    return ggml_can_fuse_subgraph_ext(s.cgraph, idxs.data(), (int) idxs.size(), ops.data(), outputs.data(), (int) outputs.size());
}

// Finishes an epilogue with branches. The fused nodes are the anchor, the steps, and the views that
// only the steps read. Each branch stores the result of its last node. The trunk's result is also
// stored if a node outside the fusion reads it.
static bool finish_branches(epilogue_search & s, int x_idx, const std::vector<branch_value> & values, std::vector<int> & idxs) {
    const ggml_tensor * x = s.node(x_idx);
    idxs = { s.anchor_idx };
    for (const vk_epilogue_step & t : s.ep.steps) {
        idxs.push_back(s.anchor_idx + t.node);
    }
    auto reads_by_fused = [&](const ggml_tensor * t) {
        int reads = 0;
        for (int i : idxs) {
            for (int k = 0; k < GGML_MAX_SRC; ++k) {
                reads += s.node(i)->src[k] == t;
            }
        }
        return reads;
    };
    // Go backwards, so that a view of a view is decided before the view it reads.
    bool    x_needed = (x->flags & GGML_TENSOR_FLAG_OUTPUT) != 0;
    int     x_reads  = 0; // how many of the views of x that nodes outside the fusion read are read from x directly
    int64_t x_end    = 0; // the end of the elements of x that these views contain
    for (auto v = values.rbegin(); v != values.rend(); ++v) {
        if (v->t != x && v->branch < 0) {
            if (reads_by_fused(v->t) == s.use_count(v->idx)) {
                idxs.push_back(v->idx);
            } else {
                x_needed = true; // a node outside the fusion reads the trunk's result through this view
                x_reads += v->t->src[0] == x;
                x_end    = std::max(x_end, view_end(v->t, x));
            }
        }
    }
    x_needed = x_needed || reads_by_fused(x) != s.use_count(x_idx);
    // whether nodes outside the fusion only read x through the views above
    const bool only_views = !(x->flags & GGML_TENSOR_FLAG_OUTPUT) && reads_by_fused(x) + x_reads == s.use_count(x_idx);
    const bool has_view_branch = std::any_of(s.ep.branches.begin(), s.ep.branches.end(), [](const vk_epilogue_branch & b) { return b.has_view; });

    std::vector<int> outputs;
    for (vk_epilogue_branch & branch : s.ep.branches) {
        const int last = s.ep.steps[branch.last_step].node;
        branch.out      = s.ep.add_tensor(s.node(s.anchor_idx + last), -1);
        branch.out_node = last;
        outputs.push_back(s.anchor_idx + last);
    }
    if (x_needed) {
        add_store_branch(s, x_idx, outputs);
        // When a branch stores a part of x elsewhere (e.g. the new state of GATED_DELTA_NET), don't store it twice.
        if (only_views && has_view_branch && !s.rules.plan && x_end < ggml_nelements(x)) {
            s.ep.branches.back().n_stored = x_end;
        }
    }
    std::sort(idxs.begin(), idxs.end()); // can_fuse needs them in graph order
    return s.ep.tensors.size() <= s.rules.max_tensors && s.ep.buffers.size() <= s.rules.max_buffers &&
           (int) idxs.size() - 1 <= VK_EPILOGUE_MAX_NODES && can_fuse(s, idxs, outputs);
}

// Finishes an epilogue without branches, which stores the trunk's result. Steps are dropped from the
// end until no node outside the fusion reads an intermediate result.
static bool finish_trunk(epilogue_search & s, std::vector<int> & idxs) {
    while (!s.ep.steps.empty()) {
        idxs = { s.anchor_idx };
        for (const vk_epilogue_step & t : s.ep.steps) {
            idxs.push_back(s.anchor_idx + t.node);
        }
        const ggml_op last = s.ep.steps.back().op;
        if (last != GGML_OP_RESHAPE && last != GGML_OP_VIEW && can_fuse(s, idxs, { idxs.back() })) {
            std::vector<int> outputs;
            add_store_branch(s, idxs.back(), outputs);
            return true;
        }
        drop_last_trunk_step(s.ep);
    }
    return false;
}

// Checks the in-place nodes, whose result is a view of the memory they overwrite. The generated code
// keeps values in registers and only writes the outputs to memory, so an in-place node's write is
// lost unless it is an output. And a later fused node that reads that memory other than through the
// in-place node would get the old value. Returns true if either happens. In planning mode, views of
// one tensor count as overlapping, because their offsets can depend on the batch.
static bool in_place_lost(const ggml_cgraph * cgraph, const vk_epilogue & ep, const std::vector<int> & nodes, bool plan) {
    auto const shares = [](const ggml_tensor * a, const ggml_tensor * b) {
        return (a->view_src ? a->view_src : a) == (b->view_src ? b->view_src : b);
    };
    for (size_t i = 0; i < nodes.size(); ++i) {
        const ggml_tensor * w = cgraph->nodes[nodes[i]];
        if (ggml_op_is_empty(w->op) || !w->view_src) {
            continue;
        }
        if (!ep.writes(w)) {
            return true;
        }
        for (size_t j = i + 1; j < nodes.size(); ++j) {
            const ggml_tensor * r = cgraph->nodes[nodes[j]];
            for (int s = 0; s < GGML_MAX_SRC && r->src[s]; ++s) {
                const ggml_tensor * t = r->src[s];
                while (ggml_op_is_empty(t->op) && t->src[0] && t != w) {
                    t = t->src[0];
                }
                if (t != w && (plan ? shares(r->src[s], w) : ggml_vk_codegen_views_overlap(r->src[s], w))) {
                    return true;
                }
            }
        }
    }
    return false;
}

bool ggml_vk_codegen_find_epilogue(const ggml_cgraph * cgraph, int anchor_idx, const vk_epilogue_rules & rules,
                                   vk_epilogue & ep, std::vector<int> & nodes) {
    ep.clear();
    nodes.clear();
    const ggml_tensor * anchor = cgraph->nodes[anchor_idx];
    // An empty anchor is never dispatched, and the shape math would divide by zero. In planning mode,
    // the layout isn't checked (see step_layout).
    if ((anchor->type != GGML_TYPE_F32 && anchor->type != GGML_TYPE_BF16) || (!rules.plan && (!ggml_is_contiguous(anchor) || ggml_is_empty(anchor)))) {
        return false;
    }
    ep.plan = rules.plan;
    epilogue_search s = { cgraph, anchor_idx, rules, ep };

    const int x_idx = find_trunk(s);
    const size_t n_trunk_tensors = ep.tensors.size();
    bool ok = false;
    if (ep.n_trunk == 0 || !is_store(ep.steps.back())) {
        const std::vector<branch_value> values = find_branches(s, x_idx);
        ok = !ep.branches.empty() && finish_branches(s, x_idx, values, nodes);
    }
    if (!ok) {
        // without branches
        ep.steps.resize(ep.n_trunk);
        ep.truncate_tensors(n_trunk_tensors);
        ep.branches.clear();
        ok = finish_trunk(s, nodes);
    }

    // There must be something to compute, not just a store.
    const bool computes = std::any_of(ep.steps.begin(), ep.steps.end(),
        [](const vk_epilogue_step & t) { return t.op != GGML_OP_RESHAPE && t.op != GGML_OP_VIEW; });
    if (!ok || !computes || in_place_lost(cgraph, ep, nodes, rules.plan)) {
        ep.clear();
        nodes.clear();
        return false;
    }
    ep.anchor  = anchor;
    ep.n_nodes = nodes.back() - anchor_idx;
    return true;
}

static std::string step_name(const vk_epilogue_step & s) {
    return s.op == GGML_OP_UNARY ? ggml_unary_op_name(s.unary_op) :
           s.op == GGML_OP_GLU   ? ggml_glu_op_name(s.glu_op)     : ggml_op_name(s.op);
}

// The step whose result a branch stores: the branch's last step, or else the trunk's last step, or
// nullptr for the anchor's result.
static const vk_epilogue_step * branch_last_step(const vk_epilogue & ep, int branch) {
    const int last = ep.branches[branch].last_step >= 0 ? ep.branches[branch].last_step : ep.n_trunk - 1;
    return last >= 0 ? &ep.steps[last] : nullptr;
}

std::string ggml_vk_codegen_describe(const ggml_tensor * anchor, const vk_epilogue & ep) {
    std::string desc = ggml_op_name(anchor->op);
    for (const vk_epilogue_step & s : ep.steps) {
        if (s.branch == -1) {
            desc += "+" + step_name(s);
        }
    }
    if (!ggml_vk_codegen_is_chain(ep)) {
        // List the branches, e.g. MUL_MAT+RESHAPE+[CONT+ADD;CONT;x], where x stores the trunk's result. The
        // separator is not a comma, so the labels can go in CSV files like the test-fusion baseline.
        desc += "+[";
        for (size_t b = 0; b < ep.branches.size(); ++b) {
            std::string branch;
            for (const vk_epilogue_step & s : ep.steps) {
                if (s.branch == (int) b) {
                    branch += (branch.empty() ? "" : "+") + step_name(s);
                }
            }
            desc += (b ? ";" : "") + (branch.empty() ? std::string("x") : branch);
        }
        desc += "]";
    }
    return desc;
}

const char * ggml_vk_codegen_name(const ggml_tensor * anchor, const vk_epilogue & ep) {
    static std::mutex mutex;
    static std::set<std::string> names;
    std::lock_guard<std::mutex> guard(mutex);
    return names.insert(ggml_vk_codegen_describe(anchor, ep)).first->c_str();
}

//
// Code generation
//

static const char * glsl_type(ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:  return "float";
        case GGML_TYPE_F16:  return "float16_t";
        case GGML_TYPE_BF16: return "uint16_t";
        default:             return "int";
    }
}

// GLSL expression that converts a stored element of the given type to float.
static std::string to_float(ggml_type type, const std::string & v) {
    return type == GGML_TYPE_BF16 ? "bf16_to_fp32(uint32_t(" + v + "))" : "float(" + v + ")";
}

// GLSL expression that converts a float to a stored element of the given type.
static std::string from_float(ggml_type type, const std::string & v) {
    return std::string(glsl_type(type)) + (type == GGML_TYPE_BF16 ? "(fp32_to_bf16(" + v + "))" : "(" + v + ")");
}

// GLSL expression for an element of entry i of vk_epilogue::tensors, read or written through the
// binding of its buffer. offset is a GLSL expression in elements, relative to the entry's own offset
// from the push constants, or to base, a GLSL expression for another offset in the same binding.
static std::string element(const vk_epilogue & ep, int i, const std::string & offset, const std::string & base = "") {
    return "epilogue_buffer" + std::to_string(ep.tensors[i].buffer) + ".v[" +
           (base.empty() ? "EPILOGUE_OFFS(" + std::to_string(i) + ")" : base) + " + " + offset + "]";
}

static std::string u32(int64_t v) {
    return std::to_string(v) + "u";
}

// A float constant that keeps the exact value.
static std::string float_literal(float f) {
    uint32_t bits;
    memcpy(&bits, &f, sizeof(bits));
    char buf[32];
    snprintf(buf, sizeof(buf), "uintBitsToFloat(0x%08xu)", bits);
    return buf;
}

// One term of an element offset: (idx / below) % modulus * stride, without the modulus if it's 0.
struct offset_term {
    int64_t below;
    int64_t modulus;
    int64_t stride;
};

// The outermost dimension of a shape that has more than one element, or -1 for a single element.
// Its coordinate needs no modulus, so the generated code doesn't depend on its size (e.g. the number
// of tokens) and one pipeline works for any size.
static int outermost_dim(const int64_t ne[GGML_MAX_DIMS]) {
    int outer = -1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (ne[d] > 1) {
            outer = d;
        }
    }
    return outer;
}

// Computes the terms of the offset into t of the element that corresponds to flat index idx in a
// tensor of shape ne. t may be broadcast to ne. Dimensions of size 1 in either shape add nothing.
static int offset_terms(const int64_t ne[GGML_MAX_DIMS], const ggml_tensor * t, offset_term terms[GGML_MAX_DIMS]) {
    const int outer = outermost_dim(ne);
    int n = 0;
    int64_t elements_below = 1; // the number of elements in the dimensions below d
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (ne[d] > 1 && t->ne[d] > 1) {
            // The coordinate in t is (idx / elements_below) % t->ne[d], since t->ne[d] divides ne[d].
            const int64_t modulus = d == outer && t->ne[d] == ne[d] ? 0 : t->ne[d];
            terms[n++] = { elements_below, modulus, (int64_t) (t->nb[d] / ggml_type_size(t->type)) };
        }
        elements_below *= ne[d];
    }
    return n;
}

// GLSL expression for the offset into t of the element at flat index idx of a tensor of shape ne.
static std::string element_offset(const int64_t ne[GGML_MAX_DIMS], const ggml_tensor * t) {
    if (ggml_is_contiguous(t) && t->ne[0] == ne[0] && t->ne[1] == ne[1] && t->ne[2] == ne[2] && t->ne[3] == ne[3]) {
        return "idx"; // the same layout
    }
    offset_term terms[GGML_MAX_DIMS];
    const int n = offset_terms(ne, t, terms);
    std::string offset;
    for (int i = 0; i < n; ++i) {
        const std::string below = terms[i].below == 1 ? "idx" : "(idx / " + u32(terms[i].below) + ")";
        const std::string coord = terms[i].modulus ? "(" + below + " % " + u32(terms[i].modulus) + ")" : below;
        offset += std::string(offset.empty() ? "" : " + ") + coord + (terms[i].stride == 1 ? "" : " * " + u32(terms[i].stride));
    }
    return offset.empty() ? "0u" : offset;
}

// GLSL expression for coordinate d of flat index idx in a tensor of shape ne.
static std::string coordinate(int d, const int64_t ne[GGML_MAX_DIMS]) {
    if (ne[d] == 1) {
        return "0u";
    }
    int64_t elements_below = 1;
    for (int i = 0; i < d; ++i) {
        elements_below *= ne[i];
    }
    const std::string below = elements_below == 1 ? std::string("idx") : "(idx / " + u32(elements_below) + ")";
    return d == outermost_dim(ne) ? below : "(" + below + " % " + u32(ne[d]) + ")";
}

static int64_t element_stride(const ggml_tensor * t, int d) {
    return (int64_t) (t->nb[d] / ggml_type_size(t->type));
}

// GLSL expression for the offset into t of the element at the given coordinates (also GLSL).
static std::string offset_of(const ggml_tensor * t, const std::string coord[GGML_MAX_DIMS]) {
    std::string offset;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (t->ne[d] > 1 && coord[d] != "0u") {
            const int64_t stride = element_stride(t, d);
            offset += std::string(offset.empty() ? "" : " + ") + coord[d] + (stride == 1 ? "" : " * " + u32(stride));
        }
    }
    return offset.empty() ? "0u" : offset;
}

// GLSL expression that loads an index from an I32 tensor, or the low word from an I64 tensor. base
// replaces the tensor's own offset, if given (see element).
static std::string load_index(const vk_epilogue & ep, int tensor, const std::string & offset, const std::string & base = "") {
    const bool i64 = ep.tensors[tensor].tensor->type == GGML_TYPE_I64;
    return element(ep, tensor, i64 ? "(" + offset + ") * 2u" : offset, base);
}

static std::string load(const vk_epilogue & ep, int tensor, const int64_t ne[GGML_MAX_DIMS]) {
    const ggml_tensor * t = ep.tensors[tensor].tensor;
    return to_float(t->type, element(ep, tensor, element_offset(ne, t)));
}

// Emits the GLSL of one step, which updates x, the element at flat index idx of the step's result.
static void emit_step(std::ostringstream & c, const vk_epilogue & ep, const vk_epilogue_step & s, const std::string & in) {
    const std::string other = s.operand >= 0 ? load(ep, s.operand, s.ne) : "";
    switch (s.op) {
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
            c << in << "// reshape\n";
            break;
        case GGML_OP_CONT:
        case GGML_OP_DUP:
            c << in << "// copy\n";
            break;
        case GGML_OP_ADD: c << in << "x = x + " << other << ";\n"; break;
        case GGML_OP_MUL: c << in << "x = x * " << other << ";\n"; break;
        case GGML_OP_SUB: c << in << "x = " << (s.x_is_src1 ? other + " - x" : "x - " + other) << ";\n"; break;
        case GGML_OP_DIV: c << in << "x = " << (s.x_is_src1 ? other + " / x" : "x / " + other) << ";\n"; break;
        case GGML_OP_SCALE:
            c << in << "x = x * " << float_literal(s.params[0]) << " + " << float_literal(s.params[1]) << ";\n";
            break;
        case GGML_OP_SQR:
            c << in << "x = x * x;\n";
            break;
        case GGML_OP_SQRT: c << in << "x = sqrt(x);\n"; break;
        case GGML_OP_SIN:  c << in << "x = sin(x);\n";  break;
        case GGML_OP_COS:  c << in << "x = cos(x);\n";  break;
        case GGML_OP_LOG:  c << in << "x = log(x);\n";  break;
        case GGML_OP_CLAMP:
            c << in << "x = clamp(x, " << float_literal(s.params[0]) << ", " << float_literal(s.params[1]) << ");\n";
            break;
        case GGML_OP_GLU: {
            // act(a) * b, where a is src0
            const std::string a = s.x_is_src1 ? other : "x";
            const std::string b = s.x_is_src1 ? "x" : other;
            if (s.glu_op == GGML_GLU_OP_SWIGLU_OAI) {
                const std::string alpha = float_literal(s.params[0]), limit = float_literal(s.params[1]);
                c << in << "{\n" <<
                     in << "    const float a = min(" << a << ", " << limit << ");\n" <<
                     in << "    const float b = clamp(" << b << ", -" << limit << ", " << limit << ");\n" <<
                     in << "    x = a / (1.0f + exp(-a * " << alpha << ")) * (1.0f + b);\n" <<
                     in << "}\n";
            } else {
                c << in << "x = " << glu_activation_function(s.glu_op) << "(" << a << ") * " << b << ";\n";
            }
            break;
        }
        case GGML_OP_UNARY:
            c << in << "x = " << unary_op_function(s.unary_op) << "(x);\n";
            break;
        case GGML_OP_ADD_ID: {
            // x + bias[c0, ids[c1, c2]]; a skipped expert slot (id -1) gets no bias
            const ggml_tensor * bias = ep.tensors[s.operand].tensor;
            const ggml_tensor * ids  = ep.tensors[s.index].tensor;
            c << in << "{\n" <<
                 in << "    const int id = " << load_index(ep, s.index, coordinate(1, s.ne) + " * " + u32(element_stride(ids, 0)) + " + " +
                                                                  coordinate(2, s.ne) + " * " + u32(element_stride(ids, 1))) << ";\n" <<
                 in << "    if (id >= 0) {\n" <<
                 in << "        x = x + " << to_float(bias->type, element(ep, s.operand, coordinate(0, s.ne) + " * " + u32(element_stride(bias, 0)) +
                                                           " + uint(id) * " + u32(element_stride(bias, 1)))) << ";\n" <<
                 in << "    }\n" <<
                 in << "}\n";
            break;
        }
        case GGML_OP_SET_ROWS:
        case GGML_OP_CPY:
        case GGML_OP_CONCAT:
            return; // a store converts to the destination type itself
        default:
            GGML_ABORT("unexpected epilogue op %s", ggml_op_name(s.op));
    }
}

// Emits the store of x, the element at flat index idx, to output `out`. last is the step that
// produced x.
static void emit_store(std::ostringstream & c, const vk_epilogue & ep, const vk_epilogue_step * last, int out, const std::string & in) {
    const ggml_tensor * dst = ep.tensors[out].tensor;
    std::string dst_offset = ggml_is_contiguous(dst) ? "idx" : element_offset(dst->ne, dst);
    if (last && last->op == GGML_OP_SET_ROWS) {
        // Row c1 of x goes to the row of dst given by rows[c1, c2 % rows->ne[1], c3 % rows->ne[2]].
        const ggml_tensor * rows = ep.tensors[last->index].tensor;
        c << in << "const uint row = uint(" << load_index(ep, last->index,
                 coordinate(1, last->ne) + " * " + u32(element_stride(rows, 0)) + " + " +
                 coordinate(2, last->ne) + " % " + u32(rows->ne[1]) + " * " + u32(element_stride(rows, 1)) + " + " +
                 coordinate(3, last->ne) + " % " + u32(rows->ne[2]) + " * " + u32(element_stride(rows, 2))) << ");\n";
        dst_offset = coordinate(0, last->ne) + " * " + u32(element_stride(dst, 0)) + " + row * " + u32(element_stride(dst, 1)) + " + " +
                     coordinate(2, last->ne) + " * " + u32(element_stride(dst, 2)) + " + " + coordinate(3, last->ne) + " * " + u32(element_stride(dst, 3));
    }
    if (last && last->op == GGML_OP_CONCAT) {
        // Write x to its part of the result. The same thread also copies elements c, c + n, c + 2n, ...
        // of the other input along the concatenated dimension, where c is x's coordinate and n is x's
        // size along that dimension, so each element of the other input is copied once.
        const ggml_tensor * other = ep.tensors[last->operand].tensor;
        const int dim = last->dim;
        const int64_t n = last->ne[dim], n_other = other->ne[dim];
        std::string coord[GGML_MAX_DIMS];
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            coord[d] = coordinate(d, last->ne);
        }
        const std::string c_x = coord[dim];
        coord[dim] = last->x_is_src1 ? "(" + c_x + " + " + u32(n_other) + ")" : c_x;
        c << in << element(ep, out, offset_of(dst, coord)) << " = " << from_float(dst->type, "x") << ";\n" <<
             in << "for (uint k = 0u; k < " << u32((n_other + n - 1) / n) << "; ++k) {\n" <<
             in << "    const uint c = " << c_x << " + k * " << u32(n) << ";\n" <<
             in << "    if (c < " << u32(n_other) << ") {\n";
        coord[dim] = "c";
        const std::string src = element(ep, last->operand, offset_of(other, coord));
        coord[dim] = last->x_is_src1 ? "c" : "(c + " + u32(n) + ")";
        c << in << "        " << element(ep, out, offset_of(dst, coord)) << " = " << glsl_type(dst->type) << "(" << src << ");\n" <<
             in << "    }\n" <<
             in << "}\n";
        return;
    }
    c << in << element(ep, out, dst_offset) << " = " << from_float(dst->type, "x") << ";\n";
}

// Emits an if block that only runs for the elements of the trunk's result that view v contains.
// anchor_element is the element's flat index in the anchor's result (and the trunk's); inside the
// block, idx is its flat index within the view. E.g. for the slice [8, 12) of a row, element 10
// of the anchor's result is element 2 of the view.
static void emit_view_select(std::ostringstream & c, const vk_epilogue_view & v, const std::string & in) {
    int64_t n = 1;
    bool contiguous = true; // whether v is a contiguous slice of the trunk's result
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        contiguous = contiguous && (v.ne[d] == 1 || v.stride[d] == n);
        n *= v.ne[d];
    }
    if (contiguous) {
        c << in << "if (anchor_element - " << u32(v.offset) << " < " << u32(n) << ") {\n" <<
             in << "    const uint idx = anchor_element - " << u32(v.offset) << ";\n";
        return;
    }
    // Split the offset into coordinates of v, largest stride first (view_of checked that this works).
    int order[GGML_MAX_DIMS];
    int dims = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (v.ne[d] > 1) {
            order[dims++] = d;
        }
    }
    std::sort(order, order + dims, [&](int a, int b) { return v.stride[a] > v.stride[b]; });
    c << in << "uint r = anchor_element - " << u32(v.offset) << ";\n";
    std::string cond = "anchor_element >= " + u32(v.offset) + " && ";
    for (int k = 0; k < dims; ++k) {
        const std::string cd = "c" + std::to_string(order[k]);
        c << in << "const uint " << cd << " = r / " << u32(v.stride[order[k]]) << ";\n" <<
             in << "r -= " << cd << " * " << u32(v.stride[order[k]]) << ";\n";
        cond += cd + " < " + u32(v.ne[order[k]]) + " && ";
    }
    std::string local;
    int64_t below = 1;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (v.ne[d] > 1) {
            local += std::string(local.empty() ? "" : " + ") + "c" + std::to_string(d) + (below == 1 ? "" : " * " + u32(below));
        }
        below *= v.ne[d];
    }
    c << in << "if (" << cond << "r == 0u) {\n" <<
         in << "    const uint idx = " << (local.empty() ? "0u" : local) << ";\n";
}

// Emits the second phase of an epilogue with a rope row step. The thread of the first element of a
// pair rotates the pair and passes both results on to epilogue_after_row(); the thread of the second
// element does nothing. Elements outside the rotated range are passed on unchanged. As in
// rope_funcs.glsl, pairs are (i0, i0 + 1) in normal mode and (i0, i0 + n_dims/2) in the other modes.
static void emit_row_phase(std::ostringstream & c, const vk_epilogue & ep, const vk_epilogue_step & s) {
    const auto & r = s.rope;
    const bool neox  = r.mode != GGML_ROPE_TYPE_NORMAL; // mrope and imrope pair elements like neox
    const bool multi = r.mode == GGML_ROPE_TYPE_MROPE || r.mode == GGML_ROPE_TYPE_IMROPE;
    const ggml_tensor * pos = ep.tensors[s.operand].tensor;
    const std::string offs = u32(r.n_offs), half = u32(r.n_dims / 2);
    c << "void epilogue_row_phase(const uint anchor_element) {\n"
         "    const uint idx = anchor_element;\n"
         "    const uint c = idx % " << u32(s.ne[0]) << ";\n"
         "    const uint row = idx - c;\n";
    if (r.n_offs > 0 || r.n_offs + r.n_dims < s.ne[0]) {
        // Elements outside the rotated range pass through.
        c << "    if (c < " << offs << " || c >= " << u32(r.n_offs + r.n_dims) << ") {\n"
             "        epilogue_after_row(idx, epilogue_row[c]);\n"
             "        return;\n"
             "    }\n";
    }
    if (neox) {
        c << "    if (c >= " << u32(r.n_offs + r.n_dims / 2) << ") {\n"
             "        return;\n"
             "    }\n"
             "    const uint j = c - " << offs << ";\n"
             "    const uint i1 = c + " << half << ";\n";
    } else {
        c << "    if (((c - " << offs << ") & 1u) != 0u) {\n"
             "        return;\n"
             "    }\n"
             "    const uint j = (c - " << offs << ") / 2u;\n"
             "    const uint i1 = c + 1u;\n";
    }
    // The four position components of mrope and imrope are consecutive entries.
    const std::string position = load_index(ep, s.operand, coordinate(2, s.ne) + " * " + u32(element_stride(pos, 0)),
                                            multi ? "pos_offs" : "");
    if (multi) {
        // Pick the position component for pair j as rope_multi in rope_funcs.glsl does: by section
        // (mrope) or interleaved (imrope).
        const int * sec = r.sections;
        c << "    const uint sector = j % " << u32(sec[0] + sec[1] + sec[2] + sec[3]) << ";\n";
        if (r.mode == GGML_ROPE_TYPE_IMROPE) {
            c << "    const uint component = sector % 3u == 1u && sector < " << u32(3 * sec[1]) << " ? 1u :\n"
                 "                           sector % 3u == 2u && sector < " << u32(3 * sec[2]) << " ? 2u :\n"
                 "                           sector % 3u == 0u && sector < " << u32(3 * sec[0]) << " ? 0u : 3u;\n";
        } else {
            c << "    const uint component = sector < " << u32(sec[0]) << " ? 0u : sector < " << u32(sec[0] + sec[1]) <<
                 " ? 1u : sector < " << u32(sec[0] + sec[1] + sec[2]) << " ? 2u : 3u;\n";
        }
        // The component differs between lanes, and Vulkan requires a dynamically uniform index into the push
        // constants, so the offset is selected from the four entries instead of indexed.
        c << "    const uint pos_offs = component == 0u ? EPILOGUE_OFFS(" << s.operand << ") : component == 1u ? EPILOGUE_OFFS(" <<
             s.operand + 1 << ") :\n"
             "                          component == 2u ? EPILOGUE_OFFS(" << s.operand + 2 << ") : EPILOGUE_OFFS(" << s.operand + 3 <<
             ");\n";
    }
    c << "    float theta = float(" << position << ") * pow(" << float_literal(r.theta_scale) << ", float(j));\n";
    if (s.index >= 0) {
        c << "    theta /= " << element(ep, s.index, "j * " + u32(element_stride(ep.tensors[s.index].tensor, 0))) << ";\n";
    }
    c << "    float cos_theta, sin_theta;\n"
         "    rope_yarn_rotation(theta, 2u * j, " << float_literal(r.freq_scale) << ", " << float_literal(r.ext_factor) << ", " <<
         float_literal(r.attn_factor) << ", " << float_literal(r.corr_low) << ", " << float_literal(r.corr_high) <<
         ", false, cos_theta, sin_theta);\n"
         "    const float x0 = epilogue_row[c];\n"
         "    const float x1 = epilogue_row[i1];\n"
         "    epilogue_after_row(idx, x0 * cos_theta - x1 * sin_theta);\n"
         "    epilogue_after_row(row + i1, x0 * sin_theta + x1 * cos_theta);\n"
         "}\n";
}

// Generates the GLSL of an epilogue. The text is also a pipeline cache key, so epilogues that only
// differ in things the code doesn't depend on (e.g. the number of tokens) share a pipeline.
// first_binding is the binding of the first buffer, after the anchor's own bindings.
static std::string generate_epilogue_glsl(const vk_epilogue & ep, uint32_t first_binding) {
    // restrict lets the compiler reorder loads and stores, which is wrong when an output is in place
    const std::string in_access  = ep.aliased ? "readonly"  : "restrict readonly";
    const std::string out_access = ep.aliased ? "writeonly" : "restrict writeonly";
    std::ostringstream c;
    // The anchor shader declares the array of element offsets before it includes this code.
    c << "// epilogue_offs[" << ep.tensors.size() << "]\n"
         "#include \"unary_ops.glsl\"\n"
         "\n";
    // one binding per buffer, read only or written only (an output is never read)
    for (size_t b = 0; b < ep.buffers.size(); ++b) {
        const ggml_tensor * t = ep.buffers[b].tensor;
        c << "layout(binding = " << first_binding + b << ") " << (ep.buffers[b].written ? out_access : in_access) <<
             " buffer epilogue_block" << b << " { " << glsl_type(t->type) << " v[]; } epilogue_buffer" << b << ";\n";
    }
    c << "\n";
    // The code is specific to the anchor's row size anyway. rms_norm uses this to compile its loop
    // for this size only, instead of for several sizes.
    c << "#define EPILOGUE_ROW_SIZE " << u32(ep.anchor->ne[0]) << "\n\n";
    // A row step splits the epilogue into two phases (see vk_epilogue_step).
    const vk_epilogue_step * row_step = ep.row_step >= 0 ? &ep.steps[ep.row_step] : nullptr;
    if (row_step) {
        c << "#define EPILOGUE_ROW_PHASE 1\n"
             "#include \"rope_yarn.glsl\"\n"
             "\n"
             "shared float epilogue_row[" << row_step->ne[0] << "];\n"
             "\n";
    }
    // epilogue() returns the trunk's result to the anchor shader (see store_hook.glsl).
    c << "float epilogue(const uint anchor_element, const float value) {\n"
         "    const uint idx = anchor_element;\n"
         "    float x = value;\n";
    for (const vk_epilogue_step & s : ep.steps) {
        if (s.branch != -1) {
            continue;
        }
        if (&s == row_step) {
            // End the first phase. The rest runs after the row step (see emit_row_phase).
            c << "    epilogue_row[idx % " << u32(s.ne[0]) << "] = x;\n"
                 "    return x;\n"
                 "}\n"
                 "\n"
                 "void epilogue_after_row(const uint anchor_element, float x) {\n"
                 "    const uint idx = anchor_element;\n";
            continue;
        }
        emit_step(c, ep, s, "    ");
    }
    if (ggml_vk_codegen_is_chain(ep)) {
        emit_store(c, ep, branch_last_step(ep, 0), ep.branches[0].out, "    ");
        if (!row_step) {
            c << "    return x;\n";
        }
    } else {
        c << "    const float trunk = x;\n";
        for (size_t b = 0; b < ep.branches.size(); ++b) {
            const vk_epilogue_branch & branch = ep.branches[b];
            std::string in = "        ";
            c << "    {\n";
            if (branch.has_view) {
                emit_view_select(c, branch.view, in);
                in += "    ";
            } else if (branch.n_stored) {
                c << in << "if (anchor_element < " << u32(branch.n_stored) << ") {\n";
                in += "    ";
            }
            c << in << "float x = trunk;\n";
            for (const vk_epilogue_step & s : ep.steps) {
                if (s.branch == (int) b) {
                    emit_step(c, ep, s, in);
                }
            }
            emit_store(c, ep, branch_last_step(ep, (int) b), branch.out, in);
            if (branch.has_view || branch.n_stored) {
                c << "        }\n";
            }
            c << "    }\n";
        }
        if (!row_step) {
            c << "    return trunk;\n";
        }
    }
    c << "}\n";
    if (row_step) {
        c << "\n";
        emit_row_phase(c, ep, *row_step);
    }
    return c.str();
}

vk_pipeline ggml_vk_codegen_recompiled_pipeline(vk_device & device, const vk_pipeline & anchor) {
    static const bool enabled = getenv("GGML_VK_CODEGEN_RECOMPILE") != nullptr;
    if (!enabled) {
        return nullptr;
    }
    if (!anchor->compiled) {
        ggml_vk_load_shaders(device, anchor);
    }
    std::lock_guard<std::mutex> guard(device->generated_pipelines_mutex);
    auto & cache = device->generated_pipelines[anchor.get()];
    auto it = cache.find(std::string());
    if (it != cache.end()) {
        return it->second;
    }
    const std::string recipe = ggml_vk_shader_recipe(device, anchor->shader_size, anchor->shader_data);
    auto result = ggml_vk_compile_variant(recipe.size(), recipe.data(), device->spirv_opt);
    if (result.spirv.empty()) {
        GGML_LOG_WARN("ggml_vulkan: using the original pipeline for %s: %s\n", anchor->name.c_str(), result.error.c_str());
        cache[std::string()] = nullptr;
        return nullptr;
    }
    vk_pipeline pipeline = ggml_vk_create_pipeline_variant(device, anchor, anchor->name + "_rc", result.spirv,
                                                           anchor->push_constant_size, anchor->parameter_count);
    cache[std::string()] = pipeline;
    return pipeline;
}

// A byte string of everything the generated code depends on (and a little more). Pipelines are
// looked up by this first, which is much faster than generating the code. That matters for graphs
// that get a new uid every token, whose epilogues are searched for and looked up every token.
static std::string epilogue_signature(const vk_epilogue & ep) {
    std::string sig;
    auto append = [&](const void * data, size_t size) { sig.append((const char *) data, size); };
    const size_t counts[3] = { ep.steps.size(), ep.branches.size(), ep.tensors.size() };
    append(counts, sizeof(counts));
    append(&ep.anchor->ne[0], sizeof(ep.anchor->ne[0]));
    append(&ep.aliased, sizeof(ep.aliased));
    for (const vk_epilogue_step & s : ep.steps) {
        append(&s, sizeof(s)); // make_step zeroes a step, padding included
    }
    for (const vk_epilogue_branch & b : ep.branches) {
        append(&b.has_view, sizeof(b.has_view));
        append(&b.view, sizeof(b.view));
        append(&b.out, sizeof(b.out));
        append(&b.n_stored, sizeof(b.n_stored));
    }
    for (const vk_epilogue_tensor & t : ep.tensors) {
        append(&t.tensor->type, sizeof(t.tensor->type));
        append(t.tensor->ne, sizeof(t.tensor->ne));
        append(t.tensor->nb, sizeof(t.tensor->nb));
        append(&t.buffer, sizeof(t.buffer));
    }
    return sig;
}

static vk_pipeline find_or_compile_pipeline(vk_device & device, const vk_pipeline & anchor, const vk_epilogue & ep) {
    if (!anchor->compiled) {
        ggml_vk_load_shaders(device, anchor);
    }
    const std::string signature = epilogue_signature(ep);
    {
        std::lock_guard<std::mutex> guard(device->generated_pipelines_mutex);
        auto & by_signature = device->generated_pipelines_by_signature[anchor.get()];
        auto it = by_signature.find(signature);
        if (it != by_signature.end()) {
            return it->second;
        }
    }
    // the epilogue's bindings follow the anchor's
    const uint32_t first_binding = anchor->parameter_count;
    GGML_ASSERT(first_binding + ep.buffers.size() <= MAX_PARAMETER_COUNT);
    const std::string epilogue = generate_epilogue_glsl(ep, first_binding);
    std::lock_guard<std::mutex> guard(device->generated_pipelines_mutex);
    auto & by_signature = device->generated_pipelines_by_signature[anchor.get()];
    auto & cache = device->generated_pipelines[anchor.get()];
    auto it = cache.find(epilogue);
    if (it != cache.end()) {
        by_signature[signature] = it->second;
        return it->second;
    }

    const auto t_start = std::chrono::steady_clock::now();
    const std::string recipe = ggml_vk_shader_recipe(device, anchor->shader_size, anchor->shader_data);
    auto result = ggml_vk_compile_variant(recipe.size(), recipe.data(), device->spirv_opt, epilogue, ep.tensors.size());
    if (result.spirv.empty()) {
        GGML_LOG_WARN("ggml_vulkan: skipping fusion for %s: %s\n", anchor->name.c_str(), result.error.c_str());
        if (codegen_verbose()) {
            fprintf(stderr, "%s\n", epilogue.c_str());
        }
        cache[epilogue] = nullptr;
        by_signature[signature] = nullptr;
        return nullptr;
    }

    const double compile_ms = ms_since(t_start);
    const auto   t_driver   = std::chrono::steady_clock::now();
    const std::string name = anchor->name + "_ep" + std::to_string(device->generated_pipeline_count++);
    vk_pipeline pipeline = ggml_vk_create_pipeline_variant(device, anchor, name, result.spirv,
        epilogue_push_constant_size(anchor->push_constant_size, ep.tensors.size()), first_binding + (uint32_t) ep.buffers.size());
    cache[epilogue] = pipeline;
    by_signature[signature] = pipeline;

    if (codegen_verbose()) {
        // print to stderr directly, since some tools filter the ggml log
        fprintf(stderr, "ggml_vulkan: codegen %s from %s in %.1f ms (shaderc %.1f, pipeline %.1f)\n%s",
                name.c_str(), anchor->name.c_str(), ms_since(t_start), compile_ms, ms_since(t_driver), epilogue.c_str());
    }
    return pipeline;
}

vk_pipeline ggml_vk_codegen_epilogue_pipeline(vk_device & device, const vk_pipeline & anchor, vk_epilogue & ep) {
    if (ep.anchor_pipeline != anchor.get()) {
        ep.pipeline = find_or_compile_pipeline(device, anchor, ep);
        ep.anchor_pipeline = anchor.get();
    }
    return ep.pipeline;
}

void ggml_vk_codegen_dispatch_args(const ggml_backend_vk_context * ctx,
    const void * anchor_pc, size_t anchor_pc_size, vk::ArrayProxy<const vk::DescriptorBufferInfo> const & anchor_buffers,
    const vk_epilogue & ep, vk_epilogue_dispatch_args & args) {
    // A descriptor's offset must be aligned, so a buffer may start before its tensor. The distance
    // (in bytes) is added to each element offset.
    args.buffers.assign(anchor_buffers.begin(), anchor_buffers.end());
    args.misalign.clear();
    for (const vk_epilogue_buffer & b : ep.buffers) {
        const vk_subbuffer buf = ggml_vk_tensor_subbuffer(ctx, b.tensor, true);
        args.buffers.push_back(buf);
        args.misalign.push_back(ggml_vk_tensor_buffer_offset(ctx, b.tensor) - buf.offset);
    }

    args.push_constants.assign(epilogue_push_constant_size((uint32_t) anchor_pc_size, 0) / 4, 0);
    memcpy(args.push_constants.data(), anchor_pc, anchor_pc_size);
    for (const vk_epilogue_tensor & t : ep.tensors) {
        // the element size of the binding: 2 bytes (F16, BF16), or 4 bytes (float, int)
        const size_t esize = t.tensor->type == GGML_TYPE_F16 || t.tensor->type == GGML_TYPE_BF16 ? 2 : 4;
        args.push_constants.push_back((uint32_t) ((args.misalign[t.buffer] + t.offset) / esize));
    }
}

// Rules for generated epilogues that graph_optimize and graph_compute share.

// If node i can be an anchor (its shader has the store hook), returns its push constant size and
// binding count, else a size of 0.
struct vk_epilogue_anchor_info {
    size_t   push_constant_size;
    uint32_t bindings;
};
static vk_epilogue_anchor_info ggml_vk_epilogue_anchor(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int i, bool plan = false) {
    const ggml_tensor * node = cgraph->nodes[i];
    const bool f32 = node->src[0] && node->src[0]->type == GGML_TYPE_F32;
    const bool f32_or_bf16 = f32 || (node->src[0] && node->src[0]->type == GGML_TYPE_BF16);
    // A weight scale that the mat-vec doesn't fold is applied after the epilogue, which is too late.
    auto const scale_folded = [](const ggml_tensor * scale) { return !scale || ggml_vk_mat_vec_folds_weight_scale(scale); };
    // When planning, only src0's type is checked, because the mat-vec path depends on the shapes.
    auto const mat_vec_type = [](const ggml_tensor * w) {
        return w->type == GGML_TYPE_F32 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_BF16 ||
               w->type == GGML_TYPE_F8_E4M3 || ggml_is_quantized(w->type);
    };
    switch (node->op) {
        case GGML_OP_MUL_MAT:
            if (plan) {
                if (ggml_vk_can_use_mul_mat_small_k(ctx->device, node)) {
                    return { node->src[2] ? 0 : sizeof(vk_op_mul_mat_small_k_push_constants), 3 };
                }
                return { mat_vec_type(node->src[0]) ? sizeof(vk_mat_vec_push_constants) : 0, 4 };
            }
            switch (ggml_vk_mul_mat_path(ctx, node)) {
                case VK_MUL_MAT_VEC:
                    return { scale_folded(node->src[2]) ? sizeof(vk_mat_vec_push_constants) : 0, 4 };
                // These paths apply weight scales in a later dispatch.
                case VK_MUL_MAT_VEC_P021:
                    return { node->src[2] ? 0 : sizeof(vk_mat_vec_p021_push_constants), 4 };
                case VK_MUL_MAT_VEC_NC:
                    return { node->src[2] ? 0 : sizeof(vk_mat_vec_nc_push_constants), 4 };
                case VK_MUL_MAT_SMALL_K:
                    return { node->src[2] ? 0 : sizeof(vk_op_mul_mat_small_k_push_constants), 3 };
                default:
                    return { 0, 0 };
            }
        case GGML_OP_MUL_MAT_ID:
            if (plan) {
                return { mat_vec_type(node->src[0]) ? sizeof(vk_mat_vec_id_push_constants) : 0, 5 };
            }
            return { ggml_vk_use_mul_mat_vec_id(ctx, cgraph, i) && scale_folded(node->src[3]) ? sizeof(vk_mat_vec_id_push_constants) : 0, 5 };
        case GGML_OP_UNARY:
            return { f32_or_bf16 ? sizeof(vk_op_unary_push_constants) : 0, 2 };
        case GGML_OP_ROPE:
            return { f32_or_bf16 ? sizeof(vk_op_rope_push_constants) : 0, 5 };
        case GGML_OP_RMS_NORM:
            return { f32_or_bf16 ? sizeof(vk_op_binary_push_constants) : 0, 4 };
        case GGML_OP_SSM_CONV:
            return { f32_or_bf16 ? sizeof(vk_op_ssm_conv_push_constants) : 0, 4 };
        case GGML_OP_OUT_PROD:
            return { sizeof(vk_op_binary_push_constants), 3 };
        case GGML_OP_GATED_DELTA_NET: {
            // The state is written once per batch, so storing it directly only matters for a few tokens. Longer batches
            // may use the coopmat shaders, which don't have the hook.
            const bool ok = f32 && ggml_get_op_params_i32(node, 0) == 1 && (plan || node->src[2]->ne[2] <= 8);
            return { ok ? sizeof(vk_op_gated_delta_net_push_constants) : 0, 11 };
        }
        case GGML_OP_SSM_SCAN:
            // From 8 tokens on, the prefill shaders may be used. They don't have the hook.
            return { f32 && (plan || node->src[1]->ne[2] < 8) ? sizeof(vk_op_ssm_scan_push_constants) : 0, 8 };
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV: {
            const bool ok = supported_type(node->src[0]->type) && supported_type(node->src[1]->type);
            return { ok ? sizeof(vk_op_binary_push_constants) : 0, node->op == GGML_OP_ADD ? 4u : 3u };
        }
        default:
            return { 0, 0 };
    }
}

// The node that computes a tensor's data: the tensor itself, or for a view, the node it views.
static const ggml_tensor * ggml_vk_data_source(const ggml_tensor * t) {
    while (ggml_op_is_empty(t->op) && t->src[0]) {
        t = t->src[0];
    }
    return t;
}

// The row length a row step (e.g. rope) may use, or 0. Only RMS_NORM keeps a row in one workgroup,
// and the row must fit in shared memory. A single row right after its producer may instead use
// rms_norm_partials, which splits it. When planning, every RMS_NORM allows a row step.
static int64_t ggml_vk_epilogue_row_size(const vk_device & device, const ggml_cgraph * cgraph, int i, bool plan = false) {
    const ggml_tensor * node = cgraph->nodes[i];
    if (plan) {
        return node->op == GGML_OP_RMS_NORM ? 1 : 0;
    }
    const bool partials = ggml_nrows(node) == 1 && i > 0 && cgraph->nodes[i - 1] == node->src[0];
    const size_t shared = (node->ne[0] + 512) * sizeof(float);
    return node->op == GGML_OP_RMS_NORM && !partials && node->ne[0] <= 4096 &&
           shared <= device->properties.limits.maxComputeSharedMemorySize ? node->ne[0] : 0;
}

// Epilogues leave alone the nodes that start some hand-written fusions, e.g. the MoE routing after
// the router's sigmoid. When planning, only those fusions' nodes and edges are checked.
static bool ggml_vk_epilogue_node_ok(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int i, bool plan = false) {
    // On Intel Arc, a generated ADD_ID can hurt load scheduling in the MoE mat-vec loop.
    if (cgraph->nodes[i]->op == GGML_OP_ADD_ID && ctx->device->vendor_id == VK_VENDOR_ID_INTEL) {
        return false;
    }
    if (plan) {
        return !(ggml_can_fuse_subgraph(cgraph, i, ggml_vk_topk_moe_norm_pattern(cgraph, i, TOPK_MOE_SIGMOID_NORM_BIAS, true), { i + 4, i + 10 }) &&
                 ggml_check_edges(cgraph, i, topk_moe_sigmoid_norm_bias_edges)) &&
               !(ggml_can_fuse_subgraph(cgraph, i, ggml_vk_topk_moe_norm_pattern(cgraph, i, TOPK_MOE_SQRT_SOFTPLUS_NORM_BIAS, true), { i + 5, i + 11 }) &&
                 ggml_check_edges(cgraph, i, topk_moe_sqrt_softplus_norm_bias_edges)) &&
               !(ggml_can_fuse_subgraph(cgraph, i, hc_post_gate_pattern, { i + 3 }) &&
                 ggml_check_edges(cgraph, i, hc_post_gate_edges)) &&
               !(ggml_can_fuse_subgraph(cgraph, i, hc_post_sigmoid_gate_pattern, { i + 2 }) &&
                 ggml_check_edges(cgraph, i, hc_post_sigmoid_gate_edges));
    }
    return !ggml_vk_can_fuse_topk_moe_sigmoid_norm_bias(ctx, cgraph, i) &&
           !ggml_vk_can_fuse_topk_moe_sqrt_softplus_norm_bias(ctx, cgraph, i) &&
           !ggml_vk_can_fuse_hc_post_gate(cgraph, i) &&
           !ggml_vk_can_fuse_hc_post_sigmoid_gate(cgraph, i);
}

// The limits that depend on the anchor and the device. The callers add the readiness rule and node range.
static vk_epilogue_rules ggml_vk_epilogue_limits(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int anchor_idx,
                                                 const vk_epilogue_anchor_info & anchor, bool plan = false) {
    vk_epilogue_rules rules;
    rules.max_tensors = ggml_vk_codegen_max_tensors(ctx->device, anchor.push_constant_size);
    rules.max_buffers = MAX_PARAMETER_COUNT - anchor.bindings;
    rules.max_binding_size = plan ? UINT64_MAX : ctx->device->properties.limits.maxStorageBufferRange;
    rules.row_size    = ggml_vk_epilogue_row_size(ctx->device, cgraph, anchor_idx, plan);
    rules.plan        = plan;
    return rules;
}

// Checks the epilogue's outputs against the memory the dispatch reads, as allocated. An output may
// share memory with an input (in-place ops) only if each element is read before it is overwritten,
// by the same thread: same shape and layout, stored element by element (not by SET_ROWS, CONCAT or
// a view), and read before the store. Branches don't run in graph order, so a sibling branch's read
// may come after the store. Outputs must not overlap each other. Sets ep.aliased for a safe overlap.
static bool ggml_vk_epilogue_overlaps_ok(const ggml_tensor * anchor, vk_epilogue & ep) {
    auto anchor_reads_elementwise = [&](int s) {
        switch (anchor->op) {
            case GGML_OP_UNARY:
            case GGML_OP_RMS_NORM:
            case GGML_OP_ROPE:
                return s == 0;
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_MUL:
            case GGML_OP_DIV:
                return s <= 1;
            default:
                return false;
        }
    };
    // whether a tensor entry is read element by element before the store of branch `branch`
    auto read_before_store = [&](const vk_epilogue_tensor & t, int branch) {
        if (t.step < 0 || !t.elementwise) {
            return false;
        }
        const int reader = ep.steps[t.step].branch;
        return reader == -1 || reader == branch;
    };
    auto in_place = [](const ggml_tensor * in, const ggml_tensor * out) {
        return !ggml_vk_tensors_overlap(in, out, true) && in->type == out->type &&
               ggml_are_same_shape(in, out) && ggml_are_same_stride(in, out);
    };
    // The recurrent ops usually write the new state over the old one. Each invocation reads its part of the old state first
    // and later writes the same elements, so that is safe if the states match.
    auto stores_state_in_place = [&](int s, const vk_epilogue_branch & b, const ggml_tensor * out) {
        const ggml_tensor * state = anchor->src[s];
        if (out->op != GGML_OP_CPY || !b.has_view || state->type != out->type || !ggml_is_contiguous(state)) {
            return false;
        }
        if (anchor->op == GGML_OP_GATED_DELTA_NET && s == 5) {
            return b.view.offset == ggml_nelements(anchor) - ggml_nelements(state) &&
                   !ggml_vk_tensors_overlap(state, out, true) && ggml_is_contiguous(out);
        }
        if (anchor->op == GGML_OP_SSM_SCAN && s == 0) {
            // The op reads one cell of the cache per sequence and writes one or more cells. Only the ids know which cell is
            // read, but with one sequence an invocation accesses the same elements of any cell.
            const size_t cell = state->nb[3];
            return anchor->src[6]->ne[0] == 1 && b.view.offset == ggml_nelements(anchor->src[1]) &&
                   ggml_row_size(out->type, out->ne[0]) == cell && out->nb[1] % cell == 0 && out->nb[2] % cell == 0 &&
                   (vk_tensor_offset(out) + out->view_offs - vk_tensor_offset(state) - state->view_offs) % cell == 0;
        }
        return false;
    };
    for (size_t bi = 0; bi < ep.branches.size(); ++bi) {
        const vk_epilogue_branch & b = ep.branches[bi];
        const ggml_tensor * out = ep.tensors[b.out].tensor;
        const bool elementwise_store = !b.has_view && out->op != GGML_OP_SET_ROWS && out->op != GGML_OP_CONCAT;
        for (size_t i = 0; i < ep.tensors.size(); ++i) {
            const vk_epilogue_tensor & t = ep.tensors[i];
            if ((int) i != b.out && ggml_vk_tensors_overlap(t.tensor, out, false)) {
                if (!elementwise_store || !read_before_store(t, (int) bi) || !in_place(t.tensor, out)) {
                    return false;
                }
                ep.aliased = true;
            }
        }
        for (int s = 0; s < GGML_MAX_SRC && anchor->src[s]; ++s) {
            if (ggml_vk_tensors_overlap(anchor->src[s], out, false)) {
                if (!stores_state_in_place(s, b, out) &&
                    (!anchor_reads_elementwise(s) || !elementwise_store || !in_place(anchor->src[s], out))) {
                    return false;
                }
                ep.aliased = true;
            }
        }
    }
    return true;
}

static bool ggml_vk_find_epilogue(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int node_idx, vk_epilogue & ep) {
    const ggml_tensor * node = cgraph->nodes[node_idx];
    const vk_epilogue_anchor_info anchor = ggml_vk_epilogue_anchor(ctx, cgraph, node_idx);
    if (anchor.push_constant_size == 0 || !ggml_vk_epilogue_node_ok(ctx, cgraph, node_idx)) {
        return false;
    }

    // Reading an operand that an expensive dispatch wrote since the last barrier (e.g. the mat-vecs
    // before a GLU) costs more than the fusion saves, because the anchor can't run next to that
    // dispatch. That's fine if the anchor needs a barrier anyway.
    auto anchor_syncs = [&]() {
        bool syncs = ggml_vk_overlaps_unsynced(node, ctx->unsynced_nodes_read) ||
                     ggml_vk_overlaps_unsynced(node, ctx->unsynced_nodes_written);
        for (int s = 0; s < GGML_MAX_SRC && node->src[s]; ++s) {
            syncs = syncs || ggml_vk_overlaps_unsynced(node->src[s], ctx->unsynced_nodes_written);
        }
        return syncs;
    };
    // An operand must be computed before the anchor, and pass the cost rule above.
    auto computed_after_anchor = [&](const ggml_tensor * t) {
        const ggml_tensor * source = ggml_vk_data_source(t);
        for (int i = node_idx; i < cgraph->n_nodes && i <= node_idx + VK_EPILOGUE_MAX_NODES; ++i) {
            if (cgraph->nodes[i] == source) {
                return true;
            }
        }
        return false;
    };
    vk_epilogue_rules rules = ggml_vk_epilogue_limits(ctx, cgraph, node_idx, anchor);
    rules.ready = [&](const ggml_tensor * t) {
        return !computed_after_anchor(t) &&
               (!ggml_vk_overlaps_unsynced(t, ctx->unsynced_nodes_written_expensive) || anchor_syncs());
    };
    rules.node_ok  = [&](int i) { return ggml_vk_epilogue_node_ok(ctx, cgraph, i); };
    rules.max_node = node_idx + VK_EPILOGUE_MAX_NODES;

    // The fused nodes must be consecutive, apart from views. If another node is in the way, search
    // again for an epilogue that ends before it.
    auto first_gap = [&](const std::vector<int> & fused) {
        for (int i = node_idx + 1; i <= fused.back(); ++i) {
            const ggml_tensor * n = cgraph->nodes[i];
            if (!std::binary_search(fused.begin(), fused.end(), i) && !ggml_op_is_empty(n->op) && !ggml_is_empty(n)) {
                return i;
            }
        }
        return -1;
    };
    std::vector<int> nodes;
    for (;;) {
        if (!ggml_vk_codegen_find_epilogue(cgraph, node_idx, rules, ep, nodes)) {
            return false;
        }
        const int gap = first_gap(nodes);
        if (gap < 0) {
            break;
        }
        rules.max_node = gap - 1;
    }

    if (!ggml_vk_epilogue_overlaps_ok(node, ep)) {
        return false;
    }
    return true;
}

bool ggml_vk_fuse_epilogue(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int node_idx) {
    if (!ggml_vk_codegen_enabled(ctx->device)) {
        return false;
    }
    // The epilogue found for a graph is reused while the graph keeps its uid (e.g. for every token).
    vk_epilogue & ep = (*ctx->graph_epilogues)[node_idx];
    if (cgraph->uid == 0 || ep.graph_uid != cgraph->uid) {
        if (!ggml_vk_find_epilogue(ctx, cgraph, node_idx, ep)) {
            ep.clear();
        }
        ep.graph_uid = cgraph->uid;
    }
    if (!ep.anchor) {
        return false;
    }
    // Compile before skipping graph nodes or recording their memory dependencies.
    const ggml_tensor * node = ep.anchor;
    vk_pipeline anchor;
    const vk_mul_mat_path path = node->op == GGML_OP_MUL_MAT ? ggml_vk_mul_mat_path(ctx, node) : VK_MUL_MAT_VEC;
    if (path == VK_MUL_MAT_VEC_P021) {
        anchor = ggml_vk_mat_vec_p021_pipeline(ctx, node);
    } else if (path == VK_MUL_MAT_VEC_NC) {
        anchor = ggml_vk_mat_vec_nc_pipeline(ctx, node);
    } else if (path == VK_MUL_MAT_SMALL_K) {
        anchor = ctx->device->pipeline_mul_mat_small_k[node->src[0]->type][node->src[1]->type == GGML_TYPE_BF16][node->type == GGML_TYPE_BF16];
    } else if (node->op == GGML_OP_MUL_MAT || node->op == GGML_OP_MUL_MAT_ID) {
        bool quantize_y;
        anchor = ggml_vk_mat_vec_pipeline(ctx, node, false, quantize_y);
    } else {
        bool partials_fit;
        if (ggml_vk_add_rms_partials(ctx, cgraph, node_idx, ep.n_nodes, &ep, partials_fit) && partials_fit) {
            anchor = ggml_vk_add_rms_pipeline(ctx, node->src[0], node->src[1], node);
        } else {
            anchor = ggml_vk_op_get_pipeline(ctx, node->src[0], node->src[1], node->src[2], node, node->op);
        }
    }
    if (!anchor || !ggml_vk_codegen_epilogue_pipeline(ctx->device, anchor, ep)) {
        return false;
    }

    ctx->epilogue = &ep;
    ctx->num_additional_fused_ops = ep.n_nodes;
    return true;
}

vk_epilogue_planner::vk_epilogue_planner(ggml_backend_vk_context * vk_ctx, const ggml_cgraph * cgraph,
                                         std::function<bool(const ggml_tensor *, const ggml_tensor *)> src_of)
    : ctx(vk_ctx), graph(cgraph), is_src_of(std::move(src_of)), enabled(ggml_vk_codegen_enabled(vk_ctx->device)) {
    for (int i = 0; enabled && i < graph->n_nodes; ++i) {
        node_index[graph->nodes[i]] = i;
    }
}

vk_epilogue_planner::result vk_epilogue_planner::plan(int anchor, const placement & p) const {
    result r;
    vk_epilogue_rules rules;
    if (!plan_rules(anchor, p, rules)) {
        return r;
    }
    std::vector<int> fused;
    if (!search(anchor, p, rules, fused)) {
        r.wait = true;
        return r;
    }
    if (!fused.empty()) {
        r.nodes  = nodes_to_place(anchor, p, fused);
        r.inputs = inputs_to_keep(fused);
        r.last   = graph->nodes[fused.back()];
    }
    return r;
}

bool vk_epilogue_planner::in_current_set(const placement & p, int k) {
    return std::find(p.current_set.begin(), p.current_set.end(), k) != p.current_set.end();
}

bool vk_epilogue_planner::plan_rules(int anchor, const placement & p, vk_epilogue_rules & rules) const {
    if (!enabled) {
        return false;
    }
    const vk_epilogue_anchor_info info = ggml_vk_epilogue_anchor(ctx, graph, anchor, true);
    if (info.push_constant_size == 0 || !ggml_vk_epilogue_node_ok(ctx, graph, anchor, true)) {
        return false;
    }
    rules = ggml_vk_epilogue_limits(ctx, graph, anchor, info, true);
    rules.ready = [this, anchor, &p](const ggml_tensor * t) {
        auto it = node_index.find(ggml_vk_data_source(t));
        if (it == node_index.end()) {
            return true;
        }
        const int producer = it->second;
        if (producer == anchor) {
            return false;
        }
        if (in_current_set(p, producer)) {
            switch (graph->nodes[producer]->op) {
                case GGML_OP_MUL_MAT:
                case GGML_OP_MUL_MAT_ID:
                case GGML_OP_CONV_2D:
                case GGML_OP_CONV_TRANSPOSE_2D:
                case GGML_OP_CONV_3D:
                case GGML_OP_FLASH_ATTN_EXT:
                    return false;
                default:
                    return true;
            }
        }
        return (bool) p.used[producer];
    };
    rules.max_node = anchor + 2 * VK_EPILOGUE_MAX_NODES;
    return true;
}

// Returns false if the anchor should wait for a later set.
bool vk_epilogue_planner::search(int anchor, const placement & p, vk_epilogue_rules rules, std::vector<int> & fused) const {
    std::vector<int> excluded;
    rules.node_ok = [&](int i) {
        return !p.used[i] && ggml_vk_epilogue_node_ok(ctx, graph, i, true) &&
               std::find(excluded.begin(), excluded.end(), i) == excluded.end();
    };
    vk_epilogue ep;
    for (;;) {
        if (!ggml_vk_codegen_find_epilogue(graph, anchor, rules, ep, fused)) {
            fused.clear();
            return true;
        }
        int dep = -1;
        const int hazard = first_hazard(anchor, p, fused, dep);
        if (hazard < 0) {
            return true;
        }
        // A recurrent state is written to the cache after the cells of other sequences have been copied. Place those copies
        // with the fused nodes. They have no rows if there are no such cells, and then graph_compute can fuse across them.
        if (graph->nodes[hazard]->op == GGML_OP_CPY) {
            std::vector<int> placed = fused;
            int next = hazard;
            int copy = dep;
            while (next >= 0 && copy > anchor && (graph->nodes[copy]->op == GGML_OP_GET_ROWS || graph->nodes[copy]->op == GGML_OP_CPY)) {
                placed.insert(std::upper_bound(placed.begin(), placed.end(), copy), copy);
                next = first_hazard(anchor, p, placed, copy);
            }
            if (next < 0) {
                fused = placed;
                return true;
            }
        }
        if (dep < anchor && anchor != p.first_unused) {
            return false;
        }
        excluded.push_back(hazard);
    }
}

// Returns the first fused node that depends on an unplaced node, or -1. dep is set to the unplaced node.
int vk_epilogue_planner::first_hazard(int anchor, const placement & p, const std::vector<int> & fused, int & dep) const {
    for (int k : fused) {
        // A view computes nothing, so the nodes that read through it are checked instead.
        if (k == anchor || ggml_op_is_empty(graph->nodes[k]->op)) {
            continue;
        }
        for (int c = p.first_unused; c < k; ++c) {
            if (!p.used[c] && !in_current_set(p, c) && !std::binary_search(fused.begin(), fused.end(), c) &&
                !ggml_op_is_empty(graph->nodes[c]->op) && is_src_of(graph->nodes[k], graph->nodes[c])) {
                dep = c;
                return k;
            }
        }
    }
    return -1;
}

// The views that the fused nodes read are placed with them, so that each view comes before the node that reads it.
// graph_compute and the meta backend rely on this order. This includes views that come before the anchor in the
// graph, since they may not have been placed yet.
std::vector<int> vk_epilogue_planner::nodes_to_place(int anchor, const placement & p, const std::vector<int> & fused) const {
    std::vector<int> pulled = fused;
    for (int k : fused) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            for (const ggml_tensor * v = graph->nodes[k]->src[s]; v && ggml_op_is_empty(v->op); v = v->src[0]) {
                auto it = node_index.find(v);
                if (it == node_index.end() || p.used[it->second] || in_current_set(p, it->second)) {
                    break;
                }
                pulled.push_back(it->second);
            }
        }
    }
    std::sort(pulled.begin(), pulled.end());
    pulled.erase(std::unique(pulled.begin(), pulled.end()), pulled.end());
    pulled.erase(std::remove(pulled.begin(), pulled.end(), anchor), pulled.end());
    return pulled;
}

std::vector<ggml_tensor *> vk_epilogue_planner::inputs_to_keep(const std::vector<int> & fused) const {
    std::set<const ggml_tensor *> fused_tensors;
    for (int k : fused) {
        fused_tensors.insert(graph->nodes[k]);
    }
    std::vector<ggml_tensor *> inputs;
    for (int k : fused) {
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = graph->nodes[k]->src[s];
            if (src && !fused_tensors.count(src)) {
                inputs.push_back(src);
            }
        }
    }
    return inputs;
}
