#pragma once

// Runtime shader generation for fused ops.
//
// Terms used in this file and ggml-vulkan-codegen.cpp:
//
// - The anchor is a node whose op has a hand-written shader, e.g. a mat-vec or RMS_NORM.
// - The epilogue is the chain of elementwise nodes that follow the anchor and consume its result,
//   e.g. a bias ADD and an activation. It is turned into a GLSL function that is spliced into the
//   anchor's shader, so the whole chain runs in one dispatch.
// - The trunk is the part of the epilogue that every element goes through.
// - A branch is a part after the trunk that handles the trunk's value, or a view of it, on its own
//   and stores its own output. An epilogue without branches stores the trunk's value.
//
// The generated code accesses each extra tensor through its own storage buffer binding, after the
// anchor's bindings, and the shapes and strides of the tensors are compiled in as constants. This
// means broadcasting, strides and type conversion need no special cases.
//
// An anchor shader takes part by calling store_result(idx, value) for each element it computes
// (see store_hook.glsl), and by declaring the array of element offsets at the end of its push
// constants.
// Anchors: mat-vecs (MUL_MAT, MUL_MAT_ID), RMS_NORM, UNARY, ROPE, ADD/SUB/MUL/DIV, SSM_CONV.

#include "ggml-vulkan-types.h"

#include <functional>
#include <string>
#include <unordered_map>
#include <vector>

// One node of an epilogue. The generated code keeps the current element's value in a variable
// called x, and each step updates it. In the generated code, anchor_element is the element's flat
// index in the anchor's result and idx its flat index in the step's result (they differ inside a
// branch that reads a view); on the host, anchor_idx is the anchor's index in the graph.
//
// Most steps are elementwise ops. RESHAPE, VIEW, CONT and DUP don't change the value. CPY, SET_ROWS
// and CONCAT store the value and end a branch (or the trunk). ROPE is a "row step": it needs other
// elements of the same row, so the epilogue runs in two phases. The first phase writes each value
// to shared memory, and after a barrier the anchor calls epilogue_row_phase() for each element of
// the row. This only works for an anchor whose workgroup owns a whole row (RMS_NORM), and only one
// row step is allowed, in the trunk.
struct vk_epilogue_step {
    int           node;             // index in the graph, relative to the anchor
    int           branch;           // index into vk_epilogue::branches, or -1 for the trunk
    ggml_op       op;
    ggml_unary_op unary_op;         // for UNARY
    ggml_glu_op   glu_op;           // for GLU (only the split form, act(src0) * src1)
    int           operand;          // the other input of a binary op, GLU, ADD_ID or CONCAT, or the positions
                                    // of ROPE, as an index into vk_epilogue::tensors (-1 if none). For mrope and
                                    // imrope, the four position components use four consecutive indices.
    int           index;            // the expert ids of ADD_ID, the row ids of SET_ROWS, or the frequency
                                    // factors of ROPE, as an index into vk_epilogue::tensors (-1 if none)
    bool          x_is_src1;        // x is the op's second input (binary ops, GLU, CONCAT)
    int           dim;              // for CONCAT: the dimension it concatenates along
    float         params[2];        // SCALE: scale and bias, CLAMP: min and max, swiglu_oai: alpha and limit
    int64_t       ne[GGML_MAX_DIMS]; // shape of the node's result
    ggml_type     type;             // type of the node's result (values stay f32 until they are stored)
    struct {
        int   mode, n_dims, n_offs;
        float theta_scale, freq_scale, ext_factor, attn_factor, corr_low, corr_high;
        int   sections[4];          // for mrope and imrope
    } rope;
};

// The maximum number of nodes after the anchor that an epilogue can cover.
#define VK_EPILOGUE_MAX_NODES 20

// Describes which elements of the trunk's value a view selects. Element (i0, i1, i2, i3) of the
// view is element offset + i0*stride[0] + i1*stride[1] + i2*stride[2] + i3*stride[3] of the
// trunk's value, which is contiguous.
struct vk_epilogue_view {
    int64_t offset;
    int64_t ne[GGML_MAX_DIMS];
    int64_t stride[GGML_MAX_DIMS];
};

// A branch reads the trunk's value, or a view of it such as a slice or a permutation, applies its
// own steps, and stores the result of its last node. A branch with no view and no steps stores the
// trunk's value as it is (e.g. because a node outside the fusion also reads it).
struct vk_epilogue_branch {
    bool             has_view = false;
    vk_epilogue_view view = {};
    int              last_step = -1; // index into vk_epilogue::steps of its last step, -1 if it has none
    int              out = -1;       // the output, as an index into vk_epilogue::tensors
    int              out_node = 0;   // index of the output node in the graph, relative to the anchor
    int64_t          n_stored = 0;   // if not 0, only the first n_stored elements are stored, because
                                     // nothing reads the others
};

// A tensor the generated code reads or writes. Each entry has its own element offset in the push
// constants. Entries for the same tensor share its binding (vk_epilogue_buffer), and so do the
// entries that read views of the same computed tensor, e.g. the expert slices of a MoE sum.
struct vk_epilogue_tensor {
    const ggml_tensor * tensor;
    size_t              offset;      // a byte offset into the binding's tensor: the view's offset for a view
                                     // that shares the binding, and e.g. an mrope position component
    int                 buffer;      // index into vk_epilogue::buffers
    bool                new_buffer;  // the first entry for its buffer (removing it removes the buffer)
    int                 step;        // index into vk_epilogue::steps of the step that reads it, -1 for an output
    bool                elementwise; // read at the element's own position (the operand of a binary op or GLU)
};

// A binding, for all the entries of vk_epilogue::tensors of one tensor (or of views of it).
struct vk_epilogue_buffer {
    const ggml_tensor * tensor;
    bool                written;     // the tensor is an output
};

// The epilogue of one anchor node. Its nodes are consecutive in the graph, apart from views of
// other tensors, which compute nothing. What the code generation and the checks need to know is
// recorded as the epilogue is built, in the entries of steps, tensors, buffers and branches.
struct vk_epilogue {
    const ggml_tensor *              anchor = nullptr;
    int                              n_nodes = 0;     // the number of graph nodes after the anchor that the fusion covers
    std::vector<vk_epilogue_step>    steps;           // the trunk's steps in order, then the branches' steps in
                                                      // the order they were found (each branch's in order)
    int                              n_trunk = 0;     // the number of trunk steps
    int                              row_step = -1;   // index into steps of the row step, -1 if there is none
    std::vector<vk_epilogue_branch>  branches;
    std::vector<vk_epilogue_tensor>  tensors;
    std::vector<vk_epilogue_buffer>  buffers;
    bool                             aliased = false; // an output shares memory with an input, so the
                                                      // generated code can't declare its buffers restrict
    bool                             plan = false;    // built in planning mode (see vk_epilogue_rules::plan)

    // Set by the caller (graph_compute).
    uint64_t                         graph_uid = 0;   // the uid of the graph this was found for
    const vk_pipeline_struct *       anchor_pipeline = nullptr; // the anchor pipeline `pipeline` was made from
    vk_pipeline                      pipeline;

    void clear() {
        *this = vk_epilogue();
    }
    // Adds a tensor that step `step` reads (step -1: an output) and returns its index. A view that is
    // read uses the binding of the tensor it views, if that is a node's result of at most
    // max_binding_size bytes. So a sum over many expert slices needs one binding, not one per slice.
    // In planning mode, the view's offset and size are neither checked nor used.
    int add_tensor(const ggml_tensor * t, int step, bool elementwise = false, size_t offset = 0,
                   uint64_t max_binding_size = 0) {
        const ggml_tensor * bound = t;
        if (step >= 0 && t->view_src && t->view_src->op != GGML_OP_NONE && t->view_src->type == t->type &&
            (plan || (t->view_offs % ggml_type_size(t->type) == 0 && ggml_nbytes(t->view_src) <= max_binding_size))) {
            bound   = t->view_src;
            offset += plan ? 0 : t->view_offs;
        }
        int b = 0;
        while (b < (int) buffers.size() && buffers[b].tensor != bound) {
            ++b;
        }
        const bool new_buffer = b == (int) buffers.size();
        if (new_buffer) {
            buffers.push_back({ bound, false });
        }
        buffers[b].written = buffers[b].written || step < 0;
        tensors.push_back({ t, offset, b, new_buffer, step, elementwise });
        return (int) tensors.size() - 1;
    }
    // Removes the entries from index n on, and the buffers only they used.
    void truncate_tensors(size_t n) {
        while (tensors.size() > n) {
            if (tensors.back().new_buffer) {
                buffers.pop_back();
            }
            tensors.pop_back();
        }
    }
    // Whether the epilogue writes tensor t.
    bool writes(const ggml_tensor * t) const {
        for (const vk_epilogue_buffer & b : buffers) {
            if (b.tensor == t && b.written) {
                return true;
            }
        }
        return false;
    }
};

// Searching for epilogues takes time, so the results are kept per graph and reused when the same
// graph is computed again, e.g. for the next token. Graphs are identified by their uid. A model
// split across several backends computes several graphs per token, so the cache keeps several
// graphs. Before a new graph would take it over max_nodes nodes, the graphs computed least recently
// are dropped.
struct vk_epilogue_cache {
    static constexpr size_t max_nodes = 32768; // ~5 MB

    struct graph {
        uint64_t                 last_use = 0;
        std::vector<vk_epilogue> epilogues;
    };
    std::unordered_map<uint64_t, graph> graphs;
    uint64_t uses  = 0;
    size_t   nodes = 0;

    // Returns the epilogues of the graph, one per node. The reference is valid until the next call.
    std::vector<vk_epilogue> & get(uint64_t uid, int n_nodes);
};

// Codegen is on unless the GGML_VK_DISABLE_CODEGEN environment variable is set.
bool ggml_vk_codegen_enabled(const vk_device & device);

// Limits for the epilogue search, set by the caller.
struct vk_epilogue_rules {
    size_t                                   max_tensors; // how many tensor offsets fit in the push constants
    size_t                                   max_buffers; // how many bindings are left after the anchor's
    uint64_t                                 max_binding_size; // the most bytes a binding may cover
    std::function<bool(const ggml_tensor *)> ready;       // whether the epilogue may read this tensor, i.e. it
                                                          // is computed before the anchor
    std::function<bool(int)>                 node_ok;     // whether the epilogue may include this node
    int                                      max_node;    // the last node index the epilogue may include
    int64_t                                  row_size;    // the length of the row the anchor's workgroup owns,
                                                          // which a row step needs; 0 if there is none
    bool                                     plan;        // planning mode, for graph_optimize: check only the ops,
                                                          // their parameters, the types and which tensors the
                                                          // nodes read, so that the plan is the same for every
                                                          // batch
};

// Finds the epilogue of the anchor at anchor_idx by following the nodes that read its result.
// graph_optimize uses this to move those nodes right after the anchor, and graph_compute uses it to
// fuse them. On success, `nodes` holds the indices of the fused nodes in ascending order: the
// anchor, the steps, and any views that only the steps read. Returns false if nothing can be fused.
bool ggml_vk_codegen_find_epilogue(const ggml_cgraph * cgraph, int anchor_idx, const vk_epilogue_rules & rules,
                                   vk_epilogue & ep, std::vector<int> & nodes);

// How many tensor offsets fit in the push constants after the anchor's own push constants.
size_t ggml_vk_codegen_max_tensors(const vk_device & device, size_t anchor_push_constant_size);

// Returns the anchor's pipeline with the epilogue spliced in. It is compiled the first time and
// cached after that.
vk_pipeline ggml_vk_codegen_epilogue_pipeline(vk_device & device, const vk_pipeline & anchor, vk_epilogue & ep);

// Debugging aid, enabled with GGML_VK_CODEGEN_RECOMPILE: recompiles the anchor's shader at runtime
// without changes, to compare the runtime compiler with the build. Returns nullptr when disabled.
vk_pipeline ggml_vk_codegen_recompiled_pipeline(vk_device & device, const vk_pipeline & anchor);

// Fills args with the arguments of the epilogue's pipeline, given the anchor's push constants and
// buffers (ggml_vk_dispatch_pipeline does this for an epilogue's pipeline).
void ggml_vk_codegen_dispatch_args(const ggml_backend_vk_context * ctx,
    const void * anchor_pc, size_t anchor_pc_size, vk::ArrayProxy<const vk::DescriptorBufferInfo> const & anchor_buffers,
    const vk_epilogue & ep, vk_epilogue_dispatch_args & args);

// Whether two tensors share memory. This works before allocation too: it checks whether they are
// views of the same tensor with intersecting byte ranges.
inline bool ggml_vk_codegen_views_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const ggml_tensor * base_a = a->view_src ? a->view_src : a;
    const ggml_tensor * base_b = b->view_src ? b->view_src : b;
    const size_t        offs_a = a->view_src ? a->view_offs : 0;
    const size_t        offs_b = b->view_src ? b->view_offs : 0;
    return base_a == base_b && offs_a < offs_b + ggml_nbytes(b) && offs_b < offs_a + ggml_nbytes(a);
}

// Whether the epilogue is a simple chain: no branches, and the only output is the trunk's result.
// In that case epilogue() returns the stored value to the anchor shader.
inline bool ggml_vk_codegen_is_chain(const vk_epilogue & ep) {
    return ep.branches.size() == 1 && !ep.branches[0].has_view && (ep.steps.empty() || ep.steps.back().branch == -1);
}

// A short description such as "MUL_MAT+RESHAPE+ADD+SOFTPLUS+MUL", for logs and fusion stats.
std::string ggml_vk_codegen_describe(const ggml_tensor * anchor, const vk_epilogue & ep);
// The same description, as a string that stays valid for the perf logger.
const char * ggml_vk_codegen_name(const ggml_tensor * anchor, const vk_epilogue & ep);

// Fuses the nodes that follow an anchor into it as a generated epilogue, if possible.
bool ggml_vk_fuse_epilogue(ggml_backend_vk_context * ctx, const ggml_cgraph * cgraph, int node_idx);

// Plans the generated epilogues for graph_optimize. For each anchor, it returns the nodes of the
// epilogue that can move to right after the anchor, where graph_compute can fuse them.
//
// Fusing aggressively can hurt concurrency. The fused dispatch can't start until every operand of
// the epilogue is ready, so each operand becomes a dependency of the anchor that the graph didn't
// have. Much of the logic below avoids adding such false dependencies.
//
// - The plan must not depend on the batch size, or the scheduler reallocates. So it uses only the
//   graph's structure, and graph_compute later fuses what the actual batch allows.
//
// - A node that depends on an unplaced node is left out and the search runs again, so the other
//   branches can still fuse. If the unplaced node comes before the anchor, the anchor waits for a
//   later set instead.
//
// - An operand from an expensive node in the same set isn't used, because the anchor would then
//   wait for that node instead of running next to it.
//
// - The fused dispatch reads its inputs while it writes its outputs, so they must stay allocated
//   until the last fused node.
class vk_epilogue_planner {
public:
    struct placement {
        const std::vector<bool> & used;
        const std::vector<int> &  current_set;
        int                       first_unused;
    };

    struct result {
        bool                       wait = false;
        std::vector<int>           nodes;
        std::vector<ggml_tensor *> inputs;
        ggml_tensor *              last = nullptr;
    };

    vk_epilogue_planner(ggml_backend_vk_context * vk_ctx, const ggml_cgraph * cgraph,
                        std::function<bool(const ggml_tensor *, const ggml_tensor *)> src_of);

    result plan(int anchor, const placement & p) const;

private:
    ggml_backend_vk_context *                                     ctx;
    const ggml_cgraph *                                           graph;
    std::function<bool(const ggml_tensor *, const ggml_tensor *)> is_src_of;
    bool                                                          enabled;
    std::unordered_map<const ggml_tensor *, int>                  node_index;

    static bool in_current_set(const placement & p, int k);
    bool plan_rules(int anchor, const placement & p, vk_epilogue_rules & rules) const;
    bool search(int anchor, const placement & p, vk_epilogue_rules rules, std::vector<int> & fused) const;
    int first_hazard(int anchor, const placement & p, const std::vector<int> & fused, int & dep) const;
    std::vector<int> nodes_to_place(int anchor, const placement & p, const std::vector<int> & fused) const;
    std::vector<ggml_tensor *> inputs_to_keep(const std::vector<int> & fused) const;
};
