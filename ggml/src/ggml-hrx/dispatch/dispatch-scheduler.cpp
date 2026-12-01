#include <cinttypes>
#include <cstdio>
#include "dispatch-scheduler.h"
#include "dispatch-shape-log.h"

#include "ggml.h"
#include "graph/graph-traversal.h"

#include <algorithm>
#include <cstddef>
#include <sstream>
#include <cstring>
#include <string>
#include <utility>

namespace ggml::hrx {
namespace {

static bool match_covers_root(const DispatchMatch & match, size_t root_index) {
    return std::find(match.covered_nodes.begin(), match.covered_nodes.end(), root_index) != match.covered_nodes.end();
}

static bool match_overlaps_covered_nodes(const DispatchMatch & match, const std::vector<bool> & covered_nodes) {
    for (const size_t node_index : match.covered_nodes) {
        if (node_index >= covered_nodes.size() || covered_nodes[node_index]) {
            return true;
        }
    }
    return false;
}

static bool try_match_registration(const Graph &              graph,
                                   const GraphNode *          node,
                                   size_t                     node_index,
                                   const std::vector<bool> &  covered_nodes,
                                   const CommandPlan &        plan,
                                   const DispatchRegistry &   registry,
                                   ValueId                    next_plan_value,
                                   DispatchMatch &            match,
                                   DispatchMatchDiagnostics * diagnostics) {
    const DispatchMatchContext context = {
        graph, node, node_index, covered_nodes, plan, next_plan_value,
    };
    return registry.match(context, match, diagnostics);
}

static void clear_plan_results(CommandPlan & plan) {
    plan.initialization_dispatches.clear();
    plan.dispatches.clear();
    plan.transients.clear();
    plan.constant_initializations.clear();
    plan.completion_counter_requests.clear();
    plan.metadata.clear();
    plan.match_records.clear();
}

static void append_value_summary(std::ostringstream & stream, const Graph & graph, ValueId value_id) {
    const Value * value = graph.values().find(value_id);
    if (value == nullptr) {
        stream << value_id.value << ":missing";
        return;
    }
    stream << value_id.value << ":" << ggml_type_name(value->type) << "[" << value->ne[0] << "," << value->ne[1] << ","
           << value->ne[2] << "," << value->ne[3] << "]";
    const GraphNode * producer = graph.index().producer(value_id);
    if (producer != nullptr) {
        stream << "<-" << ggml_op_name(producer->op);
    }
}

static void append_node_summary(std::ostringstream & stream, const Graph & graph, const GraphNode * node) {
    if (node == nullptr) {
        stream << "null";
        return;
    }
    size_t node_index = 0;
    if (graph.index().node_index(node, node_index)) {
        stream << node_index << ":";
    }
    stream << ggml_op_name(node->op);
}

static std::string unsupported_node_message(const Graph & graph, size_t index, const GraphNode & node) {
    std::ostringstream stream;
    stream << "unsupported HRX node " << index << ": " << ggml_op_name(node.op) << " output=";
    append_value_summary(stream, graph, node.output);
    stream << " inputs=[";
    for (size_t i = 0; i < node.inputs.size(); ++i) {
        if (i > 0) {
            stream << ", ";
        }
        append_value_summary(stream, graph, node.inputs[i]);
    }
    stream << "]";
    stream << " consumers=[";
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(node.output);
    for (size_t i = 0; i < consumers.size(); ++i) {
        if (i > 0) {
            stream << ", ";
        }
        append_node_summary(stream, graph, consumers[i]);
    }
    stream << "]";
    // A layout-alias node is refused here for one of two completely different reasons, and the shape cannot tell them
    // apart: it is an alias (one input, same storage) whose input was not available yet, or it is NOT an alias at all
    // (a strided view of the same shape) and therefore needs a dispatch that no registration provides, because no
    // registration names a layout-alias op as its root. engine #1467's projector is refused at
    //   VIEW output=f32[2048,2,1,1] <- f32[2048,2,1,1]
    // and that line alone did not say which case it was, so the next reader had to reproduce it. This costs one line
    // in the message and answers it in the log.
    if (is_layout_alias_op(node.op)) {
        // is_layout_alias_node() is this predicate exactly (graph/graph.cpp): a message that restates the scheduler's rule
        // is a message that will describe a scheduler that no longer exists. Same reasoning as rope-claim-params.h sharing
        // its predicates with the matchers in #257.
        // `aliasing` is the decision; the string is derived from it, never the other way round (review of #262: the
        // first version compared the string it had just built to decide whether to look further).
        const bool   aliasing = is_layout_alias_node(graph, node);
        const char * relation = aliasing ? "same_storage" : "not_aliasing_input";
        // WHICH lookup missed, read from the VALUE, not re-asked of the map. The map has grown since the storage was
        // assigned, so `find_tensor(view_src)` here can succeed where it failed then and this message would name the
        // wrong repair. AliasMiss is recorded at assignment time for exactly this (value-map.h), and it is the half of
        // this PR that the review called blocking.
        const char * why   = "";
        const Value * out  = graph.values().find(node.output);
        if (!aliasing && out != nullptr) {
            switch (out->alias_miss) {
                case AliasMiss::NoAliasSource: why = "(no_alias_source)"; break;
                case AliasMiss::ExactViewSrc:  why = "(aliased_view_src_not_the_input)"; break;
                case AliasMiss::RangeFallback: why = "(aliased_storage_root_fallback_not_the_input)"; break;
                case AliasMiss::None:          break;
            }
        }
        // THE FACTS, on top of the recorded reason: six hypotheses died on this node, so the message also carries the two
        // ValueStorageIds and what layout the view describes (engine #1467). `why` above is the assignment-time reason
        // (AliasMiss), which the pin's version computes and which must not be re-asked of the map here.
        std::string facts;
        if (!aliasing && out != nullptr && out->tensor != nullptr && node.inputs.size() == 1) {
            const Value * in_v = graph.values().find(node.inputs[0]);
            if (in_v != nullptr) {
                char buf[192];
                const ggml_tensor * t = out->tensor;
                std::snprintf(buf, sizeof buf, " storages=out%d/in%d nb=[%" PRId64 ",%" PRId64 ",%" PRId64 ",%" PRId64 "] offs=%zu",
                              out->storage.value, in_v->storage.value, t->nb[0], t->nb[1], t->nb[2], t->nb[3],
                              t->view_offs);
                facts = buf;
            }
        }
        stream << " alias=" << relation << why << facts << " inputs=" << node.inputs.size();
    }
    return stream.str();
}

static bool value_is_available(const Graph & graph, ValueId value, const std::vector<bool> & covered_nodes) {
    const GraphNode * producer = graph.index().producer(value);
    if (producer == nullptr) {
        return true;
    }
    size_t producer_index = 0;
    return graph.index().node_index(producer, producer_index) && producer_index < covered_nodes.size() &&
           covered_nodes[producer_index];
}

// A layout op whose output is a window into storage this graph does not hold: the view llama.cpp takes into the wide
// input embedding of a deepstack model (Qwen3-VL: f32[2048,n] at nb[1] = 4 x the width, one slice in), reached through a
// view whose own node is in another split, so the wide tensor is never a value here (engine #1467). The import already
// classifies such a value External (its storage root is not a node of this graph) and gives it a storage of its own
// (AliasMiss::NoAliasSource), so it is bound from the tensor like any other external input. A layout op writes no bytes
// and no node of this graph produces these, so there is nothing to dispatch and nothing to wait for. It is not an alias
// of its input, which is why is_layout_alias_node() stays false for it.
static bool is_external_window_node(const Graph & graph, const GraphNode & node) {
    if (!is_layout_alias_op(node.op) || node.inputs.size() != 1) {
        return false;
    }
    const Value * output = graph.values().find(node.output);
    return output != nullptr && output->kind == ValueKind::External && output->storage_root == output->id &&
           output->alias_miss == AliasMiss::NoAliasSource;
}

static bool can_elide_layout_alias_node(const Graph &             graph,
                                        const GraphNode &         node,
                                        const std::vector<bool> & covered_nodes) {
    if (is_external_window_node(graph, node)) {
        return true;
    }
    return is_layout_alias_node(graph, node) && value_is_available(graph, node.inputs[0], covered_nodes);
}

static bool node_inputs_are_available(const Graph &             graph,
                                      const GraphNode &         node,
                                      const std::vector<bool> & covered_nodes) {
    for (const ValueId input : node.inputs) {
        // An in-place op lists its own destination as an input (a CPY whose dst is its own output value, which
        // is how llama.cpp builds the empty logits copy). That input is not produced by another node, so it
        // cannot make this node wait: without this, a zero-element in-place CPY can never be elided and the
        // whole graph fails with "unsupported HRX node ... CPY".
        if (input == node.output) {
            continue;
        }
        if (!value_is_available(graph, input, covered_nodes)) {
            return false;
        }
    }
    return true;
}

static bool can_elide_zero_output_node(const Graph &             graph,
                                       const GraphNode &         node,
                                       const std::vector<bool> & covered_nodes) {
    const Value * output = graph.values().find(node.output);
    return output != nullptr && (output->element_count == 0 || output->byte_count == 0) &&
           node_inputs_are_available(graph, node, covered_nodes);
}

static bool can_elide_node(const Graph & graph, const GraphNode & node, const std::vector<bool> & covered_nodes) {
    return can_elide_layout_alias_node(graph, node, covered_nodes) ||
           can_elide_zero_output_node(graph, node, covered_nodes);
}

// A CONT of a value that already carries the copy's layout is a byte-identical duplicate: the copy writes the same
// bytes, in the same order, into a fresh transient, so every reader of the copy would read the same values out of the
// source. Hand the readers the source value (a storage alias) and drop the node, which removes a dispatch and the
// barrier that separated the copy from its readers. A dimension of extent 1 has no layout - its stride is never read -
// so a stride that differs only there still addresses the same elements; that is the case for most of ZAYA's decode
// copies ("QK_dw-0 (view) (permuted) (cont)" is [128,1,1,10] off a wide plane stride, and the deepstack-style
// [n,1,1,1] copies that carry a parent row stride). Copies whose addressed order really differs (a strided view's
// true densify, e.g. the interleaved SSM conv state) are left to the strided-source kernel, and the views a layout
// op (RESHAPE / VIEW / PERMUTE / TRANSPOSE) recorded at import are moved with the alias rather than left behind
// (rebase_storage_views), so a copy that feeds a view is elided too - which is the rest of the "CONT -> RESHAPE ->
// CONT" chains in ZAYA decode. A fused registration that roots at the copy keeps it: the copy is that kernel's anchor
// (see fused_registration_roots_at below).
// A fused registration can take this copy as its anchor: ZAYA's CCA qk-norm matcher roots at the CONT of the
// convolution output's query slice and reads the copy's storage as its input. Eliding the copy deletes the match and
// splits the chain back into the dispatches the fusion exists to remove (measured on ZAYA1-8B decode: 280 fewer copies
// but 200 more dispatches, and the fused kernel's arithmetic order is gone, so the logits move). Probe the fused
// registrations that root at this operator and decline when one of them covers more than the copy itself. The probe
// runs the matcher the scheduler would run next anyway, on a throwaway match/plan value, so it cannot perturb the plan.
static bool fused_registration_roots_at(const Graph &             graph,
                                        const GraphNode &         node,
                                        size_t                    node_index,
                                        const std::vector<bool> & covered_nodes,
                                        const CommandPlan &       plan,
                                        const DispatchRegistry &  registry,
                                        ValueId                   next_plan_value) {
    const std::vector<DispatchRegistration> & registrations = registry.registrations_for_root(node.op);
    for (const DispatchRegistration & registration : registrations) {
        if (registration.kind != DispatchMatchKind::Fused || registration.matcher == nullptr ||
            dispatch_name_disabled(registration.name, registration.kind)) {
            continue;
        }
        const DispatchMatchContext context = {
            graph, &node, node_index, covered_nodes, plan, next_plan_value,
        };
        DispatchMatch probe;
        if (registration.matcher(context, probe) && probe.covered_nodes.size() > 1) {
            return true;
        }
    }
    return false;
}

static bool elide_identity_cont_node(Graph & graph, const GraphNode & node, const std::vector<bool> & covered_nodes,
                                     size_t node_index, const CommandPlan & plan, const DispatchRegistry & registry,
                                     ValueId next_plan_value) {
    if (node.op != GGML_OP_CONT || node.inputs.size() != 1) {
        return false;
    }
    const Value * source = graph.values().find(node.inputs[0]);
    const Value * output = graph.values().find(node.output);
    if (source == nullptr || output == nullptr || output->kind != ValueKind::Transient ||
        source->type != output->type || source->element_count != output->element_count ||
        source->byte_count < output->byte_count) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (source->ne[i] != output->ne[i]) {
            return false;
        }
        if (source->ne[i] > 1 && source->nb[i] != output->nb[i]) {
            return false;
        }
    }
    if (source->storage == output->storage) {
        return true;
    }
    if (!value_is_available(graph, node.inputs[0], covered_nodes)) {
        return false;
    }
    // A layout view of the copy records its storage when the graph is imported, so re-pointing the copy's value
    // alone would leave that view on a storage nothing writes. The alias therefore cascades: every view of the
    // copy's storage is re-based onto the source's, which is sound for the same reason the copy itself is
    // byte-identical (above). A layout-op consumer that is *not* an alias of the copy (a strided window with a
    // storage of its own, is_layout_alias_node() false) still refuses: its storage is not the copy's to move.
    for (const GraphNode * consumer : graph.index().consumers(node.output)) {
        if (consumer != nullptr && is_layout_alias_op(consumer->op) && !is_layout_alias_node(graph, *consumer)) {
            return false;
        }
    }
    if (fused_registration_roots_at(graph, node, node_index, covered_nodes, plan, registry, next_plan_value)) {
        return false;
    }
    const size_t old_offset = output->storage_offset;
    const ValueStorageId old_storage = output->storage;
    if (!graph.values().alias_storage(node.output, node.inputs[0], true).success()) {
        return false;
    }
    const Value * moved = graph.values().find(node.output);
    if (moved == nullptr) {
        return false;
    }
    return graph.values()
        .rebase_storage_views(old_storage, node.output,
                              static_cast<int64_t>(moved->storage_offset) - static_cast<int64_t>(old_offset))
        .success();
}

static bool apply_value_aliases(Graph & graph, const DispatchMatch & match, Status & status) {
    for (const DispatchValueAliasRequest & alias : match.value_aliases) {
        Status alias_status = graph.values().alias_storage(alias.target_value, alias.source_value);
        if (!alias_status.success()) {
            status.append(alias_status);
            return false;
        }
    }
    return true;
}

}  // namespace

bool DispatchScheduler::schedule_graph(Graph & graph, const DispatchTarget & target) {
    return this->schedule_graph(graph, target, nullptr);
}

bool DispatchScheduler::schedule_graph(Graph &                       graph,
                                       const DispatchTarget &        target,
                                       DispatchScheduleDiagnostics * diagnostics) {
    plan_ = {};
    if (diagnostics != nullptr) {
        *diagnostics = {};
    }
    const DispatchRegistry * registry = find_dispatch_registry(target);
    if (registry == nullptr) {
        plan_.status.log("no HRX dispatch registry for target %s", target.architecture.c_str());
        return false;
    }
    const std::vector<GraphNode> & nodes = graph.nodes();
    if (!graph.has_index()) {
        plan_.status.log("HRX graph is missing graph index");
        return false;
    }
    std::vector<bool>         covered_nodes(nodes.size(), false);
    for (size_t i = 0; i < nodes.size(); ++i) {
        covered_nodes[i] = !nodes[i].compute;
    }
    Status                    pending_diagnostics;
    const GraphTraversalOrder traversal = GraphTraversalOrder::build(graph);
    if (traversal.stalled_count() != 0) {
        // Said only if the graph is then refused (pending_diagnostics is printed with the refusal): the nodes below
        // were matched in index order, so "not scheduled yet" or an uncovered pattern root further down can be a
        // consequence of this line rather than a fault of the matcher it names (engine #1925).
        const size_t first = traversal.first_stalled_node();
        pending_diagnostics.log("dependency walk stalled: %zu of %zu nodes were not reached and are matched in index "
                                "order, from node %zu (%s)",
                                traversal.stalled_count(), nodes.size(), first, ggml_op_name(nodes[first].op));
    }
    for (const GraphNode * node : traversal.nodes()) {
        size_t i = 0;
        if (node == nullptr || !graph.index().node_index(node, i)) {
            plan_.status.log("HRX traversal references a node outside the graph");
            clear_plan_results(plan_);
            return false;
        }
        if (covered_nodes[i]) {
            continue;
        }
        // leaf nodes (ggml_build_forward_expand emits them) have no producer command: their storage is bound from outside
        if (node->op == GGML_OP_NONE) {
            covered_nodes[i] = true;
            continue;
        }
        if (can_elide_zero_output_node(graph, *node, covered_nodes)) {
            covered_nodes[i] = true;
            continue;
        }
        if (elide_identity_cont_node(graph, *node, covered_nodes, i, plan_, *registry,
                                     ValueId(static_cast<int32_t>(graph.values().size() + plan_.transients.size() +
                                                                  plan_.completion_counter_requests.size())))) {
            covered_nodes[i] = true;
            continue;
        }
        DispatchMatch            match;
        const ValueId            next_plan_value(static_cast<int32_t>(graph.values().size() + plan_.transients.size() +
                                                                      plan_.completion_counter_requests.size()));
        DispatchMatchDiagnostics match_diagnostics;
        if (!try_match_registration(graph, node, i, covered_nodes, plan_, *registry, next_plan_value, match,
                                    &match_diagnostics)) {
            if (can_elide_node(graph, *node, covered_nodes)) {
                pending_diagnostics.append(match.status);
                covered_nodes[i] = true;
                continue;
            }
            plan_.status.append(pending_diagnostics);
            plan_.status.append(match.status);
            const std::string message = unsupported_node_message(graph, i, *node);
            plan_.status.log("%s", message.c_str());
            if (diagnostics != nullptr) {
                diagnostics->unsupported_node_index = i;
                diagnostics->unsupported_node       = node;
                diagnostics->unsupported_message    = message;
                diagnostics->match                  = std::move(match_diagnostics);
            }
            clear_plan_results(plan_);
            return false;
        }
        if (match.covered_nodes.empty() || match.dispatches.empty() || !match_covers_root(match, i) ||
            match_overlaps_covered_nodes(match, covered_nodes)) {
            plan_.status.log("invalid HRX dispatch match for node %zu: %s", i, ggml_op_name(node->op));
            if (diagnostics != nullptr) {
                diagnostics->unsupported_node_index = i;
                diagnostics->unsupported_node       = node;
                diagnostics->unsupported_message    = "invalid HRX dispatch match";
                diagnostics->match                  = std::move(match_diagnostics);
            }
            clear_plan_results(plan_);
            return false;
        }
        if (!apply_value_aliases(graph, match, plan_.status)) {
            if (diagnostics != nullptr) {
                diagnostics->unsupported_node_index = i;
                diagnostics->unsupported_node       = node;
                diagnostics->unsupported_message    = "invalid HRX value alias";
                diagnostics->match                  = std::move(match_diagnostics);
            }
            clear_plan_results(plan_);
            return false;
        }
        if (dispatch_shape_log_enabled()) {
            plan_.match_records.push_back({ match.covered_nodes, plan_.initialization_dispatches.size(),
                                            match.initialization_dispatches.size(), plan_.dispatches.size(),
                                            match.dispatches.size() });
        }
        for (Dispatch & dispatch : match.initialization_dispatches) {
            plan_.initialization_dispatches.push_back(std::move(dispatch));
        }
        for (Dispatch & dispatch : match.dispatches) {
            plan_.dispatches.push_back(std::move(dispatch));
        }
        for (CommandPlanTransient & transient : match.transients) {
            plan_.transients.push_back(std::move(transient));
        }
        for (CommandPlanConstantInitialization & initialization : match.constant_initializations) {
            plan_.constant_initializations.push_back(std::move(initialization));
        }
        for (CommandPlanCompletionCounterRequest & request : match.completion_counter_requests) {
            plan_.completion_counter_requests.push_back(std::move(request));
        }
        if (!plan_.metadata.append(std::move(match.metadata), plan_.status)) {
            clear_plan_results(plan_);
            return false;
        }
        for (const size_t covered_node : match.covered_nodes) {
            covered_nodes[covered_node] = true;
        }
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        if (!covered_nodes[i]) {
            if (can_elide_node(graph, nodes[i], covered_nodes)) {
                covered_nodes[i] = true;
                continue;
            }
            plan_.status.append(pending_diagnostics);
            const std::string message = unsupported_node_message(graph, i, nodes[i]);
            plan_.status.log("%s", message.c_str());
            if (diagnostics != nullptr) {
                DispatchMatch match;
                const ValueId next_plan_value(static_cast<int32_t>(graph.values().size() + plan_.transients.size() +
                                                                   plan_.completion_counter_requests.size()));
                DispatchMatchDiagnostics match_diagnostics;
                try_match_registration(graph, &nodes[i], i, covered_nodes, plan_, *registry, next_plan_value, match,
                                       &match_diagnostics);
                diagnostics->unsupported_node_index = i;
                diagnostics->unsupported_node       = &nodes[i];
                diagnostics->unsupported_message    = message;
                diagnostics->match                  = std::move(match_diagnostics);
            }
            clear_plan_results(plan_);
            return false;
        }
    }
    return true;
}

bool DispatchScheduler::supports_node(const Graph & graph, const GraphNode * node, const DispatchTarget & target) {
    const DispatchRegistry * registry = find_dispatch_registry(target);
    if (registry == nullptr) {
        return false;
    }
    if (node == nullptr || !graph.has_index()) {
        return false;
    }
    size_t node_index = 0;
    if (!graph.index().node_index(node, node_index)) {
        return false;
    }
    if (!node->compute) {
        return true;
    }
    const std::vector<bool> covered_nodes(graph.nodes().size(), false);
    DispatchMatch           match;
    const ValueId           next_plan_value(static_cast<int32_t>(graph.values().size()));
    const CommandPlan       plan;
    return try_match_registration(graph, node, node_index, covered_nodes, plan, *registry, next_plan_value, match,
                                  nullptr);
}

bool DispatchScheduler::can_schedule_graph(const Graph & graph, const DispatchTarget & target) {
    Graph             graph_copy = graph;
    DispatchScheduler scheduler;
    return scheduler.schedule_graph(graph_copy, target);
}

}  // namespace ggml::hrx
