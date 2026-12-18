// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "gated_delta_net.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/visibility.hpp"
#include "openvino/opsets/opset13.hpp"

#include <cmath>
#include <limits>
#include <numeric>
#include <unordered_set>

namespace ov {
// The runtime exports this transformation attribute even when its header is not installed.
#ifndef OPENVINO_STATIC_LIBRARY
OPENVINO_CORE_IMPORTS
#endif
void disable_conversion(const std::shared_ptr<Node>& node, const element::Type& to);
}

namespace ov::recurrent_replay {
namespace ops = ov::opset13;
using Value = ov::Output<ov::Node>;

struct ActiveReplayInputs {
    Value counts;
    Value commit_live;
};

inline Value scalar(int64_t n, const element::Type & type = element::i64) {
    return ops::Constant::create(type, {}, {n});
}

inline Value commit_enabled(const ActiveReplayInputs & active) {
    // Use an integer parameter so GPU boolean lowering does not change the bound scalar type.
    return std::make_shared<ops::NotEqual>(active.commit_live, scalar(0, element::i32));
}
inline Value vec(std::vector<int64_t> v) { return ops::Constant::create(element::i64, {v.size()}, v); }
inline Value fp(float x) { return ops::Constant::create(element::f32, {}, {x}); }
inline Value f32(Value x) {
    return x.get_element_type() == element::f32 ? x : Value(std::make_shared<ops::Convert>(x, element::f32));
}
inline Value gather(Value x, Value i, int axis, int batch = 0) {
    return std::make_shared<ops::Gather>(x, i, scalar(axis), batch);
}
inline Value unsqueeze(Value x, int axis) { return std::make_shared<ops::Unsqueeze>(x, scalar(axis)); }
inline Value squeeze(Value x, int axis) { return std::make_shared<ops::Squeeze>(x, scalar(axis)); }
inline Value reshape(Value x, std::vector<int64_t> dims) { return std::make_shared<ops::Reshape>(x, vec(dims), true); }
inline Value dim(Value x, int axis, const element::Type & type = element::i64) {
    return gather(std::make_shared<ops::ShapeOf>(x, type), scalar(axis), 0);
}
inline Value cat(OutputVector xs, int axis) { return std::make_shared<ops::Concat>(xs, axis); }
inline Value slice(Value x, Value begin, Value end, int axis) {
    return std::make_shared<ops::Slice>(x, unsqueeze(begin, 0), unsqueeze(end, 0), vec({1}), vec({axis}));
}
inline Value slice_end() { return scalar(std::numeric_limits<int64_t>::max()); }
inline Value add(Value x, Value y) { return std::make_shared<ops::Add>(x, y); }
inline Value mul(Value x, Value y) { return std::make_shared<ops::Multiply>(x, y); }
inline Value swap_time_channels(Value x) { return std::make_shared<ops::Transpose>(x, vec({0, 2, 1})); }
inline Value linear(Value count) {
    const auto type = count.get_element_type();
    return std::make_shared<ops::Range>(scalar(0, type), count, scalar(1, type), type);
}

// The backend binds [1, 1, active_slots, features] slices of the GGML banks.
inline Value bank_rows(Value active, Value bank) {
    return reshape(active, {1, 1, -1, bank.get_partial_shape()[3].get_length()});
}

inline Value padded_pending(Value x, int64_t length) {
    // Gather the prefix and zero-fill positions past the current token axis.
    return gather(f32(x), linear(scalar(length)), 1);
}

inline void keep_replay_fp32(const OutputVector & outputs,
                             const OutputVector & inputs,
                             const OutputVector & banks,
                             const ActiveReplayInputs & active) {
    for (const auto & bank : banks) {
        ov::disable_conversion(bank.get_node_shared_ptr(), element::f16);
    }
    // Stop at the inputs to preserve the upstream precision policy.
    std::unordered_set<const Node *> visited{active.counts.get_node(), active.commit_live.get_node()};
    for (const auto & input : inputs) {
        visited.insert(input.get_node());
    }
    auto pending = outputs;
    while (!pending.empty()) {
        const auto node = pending.back().get_node_shared_ptr();
        pending.pop_back();
        if (!visited.insert(node.get()).second) {
            continue;
        }
        ov::disable_conversion(node, element::f16);
        if (const auto loop = ov::as_type_ptr<ops::Loop>(node)) {
            for (const auto & body_node : loop->get_function()->get_ordered_ops()) {
                ov::disable_conversion(body_node, element::f16);
            }
        }
        for (const auto & input : node->input_values()) {
            pending.push_back(input);
        }
    }
}

inline OutputVector build_conv(const Value & history_bank,
                               const Value & current,
                               const Value & weights,
                               const ActiveReplayInputs & active) {
    auto x = squeeze(current, 0);
    const auto channels = weights.get_partial_shape()[2].get_length();
    const auto taps = weights.get_partial_shape()[3].get_length();
    const auto capacity = history_bank.get_partial_shape()[3].get_length() / channels;
    auto history = reshape(history_bank, {1, -1, capacity, channels});
    auto offsets = linear(scalar(taps - 1, element::i32));
    auto indices = add(unsqueeze(active.counts, 1), unsqueeze(offsets, 0));
    auto window = gather(squeeze(history, 0), indices, 1, 1);
    auto columns = cat({window, f32(x)}, 1);
    // Use a unit spatial axis as in translate_ssm_conv on the GPU.
    auto filter = reshape(f32(weights), {channels, 1, 1, 1, taps});
    auto convolved =
        std::make_shared<ops::GroupConvolution>(unsqueeze(swap_time_channels(columns), 2), filter, Strides{1, 1},
                                                CoordinateDiff{0, 0}, CoordinateDiff{0, 0}, Strides{1, 1});
    auto result = unsqueeze(swap_time_channels(squeeze(convolved, 2)), 0);
    if (current.get_element_type() != element::f32) {
        result = std::make_shared<ops::Convert>(result, current.get_element_type());
    }
    auto begin =
        std::make_shared<ops::Select>(commit_enabled(active), dim(x, 1, element::i32), scalar(0, element::i32));
    auto next_history = gather(columns, add(begin, offsets), 1);
    auto pending = padded_pending(x, capacity - (taps - 1));
    OutputVector outputs{result, bank_rows(cat({next_history, pending}, 1), history_bank)};
    keep_replay_fp32(outputs, {history_bank, current, weights}, {history_bank}, active);
    return outputs;
}

inline Value expand_heads(Value x, int64_t heads, int64_t expanded) {
    if (heads == expanded)
        return x;
    std::vector<int64_t> indices(expanded);
    for (int64_t h = 0; h < expanded; ++h)
        indices[h] = h % heads;
    return gather(x, vec(indices), 2);
}
inline Value dot(Value state, Value key) {
    return std::make_shared<ops::ReduceSum>(mul(state, unsqueeze(key, 2)), scalar(3), false);
}
inline Value step(Value state, Value key, Value value, Value gate, Value beta) {
    auto decayed = mul(state, unsqueeze(std::make_shared<ops::Exp>(gate), 2));
    auto delta = mul(beta, std::make_shared<ops::Subtract>(value, dot(decayed, key)));
    return add(decayed, mul(unsqueeze(delta, 3), unsqueeze(key, 2)));
}
inline OutputVector current_tokens(Value state, Value q, Value k, Value v, Value g, Value beta, float scale) {
    auto idx = std::make_shared<ops::Parameter>(element::i64, PartialShape{});
    auto carried = std::make_shared<ops::Parameter>(element::f32, state.get_partial_shape());
    ParameterVector params{idx, carried};
    OutputVector inputs{q, k, v, g, beta}, token;
    for (const auto& input : inputs) {
        auto p = std::make_shared<ops::Parameter>(input.get_element_type(), input.get_partial_shape());
        params.push_back(p);
        token.push_back(gather(p, idx, 1));
    }
    auto next = step(carried, token[1], token[2], token[3], token[4]);
    auto attention = unsqueeze(mul(dot(next, token[0]), fp(scale)), 1);
    auto yes = ops::Constant::create(element::boolean, {}, {true});
    auto body = std::make_shared<Model>(OutputVector{yes, next, attention}, params);
    auto loop = std::make_shared<ops::Loop>(dim(v, 1), yes);
    loop->set_function(body);
    loop->set_special_body_ports({0, 0});
    loop->set_merged_input(carried, state, next);
    for (size_t i = 0; i < inputs.size(); ++i)
        loop->set_invariant_input(params[i + 2], inputs[i]);
    return {loop->get_concatenated_slices(attention, 0, 1, 1, -1, 1), loop->get_iter_value(next, -1)};
}

struct GdnReplayInputs {
    Value q;
    Value k;
    Value v;
    Value gate;
    Value beta;
    Value state_bank;
    Value pending_k_bank;
    Value pending_v_bank;
    Value pending_gb_bank;
};

inline OutputVector build_gdn(const GdnReplayInputs & inputs, const ActiveReplayInputs & active, bool use_gdn_pair) {
    const auto & [q, k, v, gate, beta, state_bank, pending_k_bank, pending_v_bank, pending_gb_bank] = inputs;
    const auto qshape = q.get_partial_shape(), kshape = k.get_partial_shape(), vshape = v.get_partial_shape();
    const int64_t Hq = qshape[2].get_length(), Hk = kshape[2].get_length(), Hv = vshape[2].get_length();
    const int64_t K = kshape[3].get_length(), V = vshape[3].get_length(), G = gate.get_partial_shape()[3].get_length();
    const int64_t P = pending_k_bank.get_partial_shape()[3].get_length() / (Hk * K);
    Value state = reshape(state_bank, {-1, Hv, V, K});
    auto pk = reshape(pending_k_bank, {-1, P, Hk, K});
    auto pv = reshape(pending_v_bank, {-1, P, Hv, V});
    auto pgb = reshape(pending_gb_bank, {-1, 2 * P, Hv, G});
    Value output, committed;
    if (use_gdn_pair && G == 1 && P > 0) {
        const auto layout = vec({0, 1, 3, 2});
        auto standard_state = std::make_shared<ops::Transpose>(state, layout);
        auto batch_shape = gather(std::make_shared<ops::ShapeOf>(state), vec({0}), 0);
        auto counts = std::make_shared<ops::Reshape>(active.counts, batch_shape, false);
        std::vector<int32_t> indices(P);
        std::iota(indices.begin(), indices.end(), 0);
        auto positions = ops::Constant::create(element::i32, {1, size_t(P)}, indices);
        auto valid = std::make_shared<ops::Less>(positions, unsqueeze(counts, 1));
        auto mask = std::make_shared<ops::Unsqueeze>(valid, vec({2, 3}));
        auto mask_pending = [&](Value x) {
            auto enabled = std::make_shared<ops::Broadcast>(mask, std::make_shared<ops::ShapeOf>(x));
            return std::make_shared<ops::Select>(enabled, x, fp(0.0f));
        };

        auto pending_key = expand_heads(mask_pending(pk), Hk, Hv);
        auto pending_value = mask_pending(pv);
        auto pending_gate = squeeze(mask_pending(slice(pgb, scalar(0), scalar(P), 1)), 3);
        auto pending_beta = squeeze(mask_pending(slice(pgb, scalar(P), slice_end(), 1)), 3);
        auto replay = std::make_shared<op::internal::GatedDeltaNet>(pending_key, pending_key, pending_value,
                                                                    standard_state, pending_gate, pending_beta);
        auto live = std::make_shared<op::internal::GatedDeltaNet>(
            expand_heads(f32(q), Hq, Hv), expand_heads(f32(k), Hk, Hv), f32(v), replay->output(1),
            squeeze(f32(gate), 3), squeeze(f32(beta), 3));
        output = live->output(0);
        auto selected = std::make_shared<ops::Select>(commit_enabled(active), live->output(1), replay->output(1));
        committed = std::make_shared<ops::Transpose>(selected, layout);
    } else {
        pk = expand_heads(pk, Hk, Hv);
        for (int64_t t = 0; t < P; ++t) {
            auto time = scalar(t, element::i32);
            auto b = slice(gather(pgb, scalar(P + t), 1), scalar(0), scalar(1), 2);
            auto next = step(state, gather(pk, time, 1), gather(pv, time, 1), gather(pgb, time, 1), b);
            auto valid = reshape(std::make_shared<ops::Greater>(active.counts, time), {-1, 1, 1, 1});
            state = std::make_shared<ops::Select>(valid, next, state);
        }
        auto expanded_q = expand_heads(f32(q), Hq, Hv);
        auto expanded_k = expand_heads(f32(k), Hk, Hv);
        auto computed =
            current_tokens(state, expanded_q, expanded_k, f32(v), f32(gate), f32(beta), 1.0f / std::sqrt(float(K)));
        output = computed[0];
        committed = std::make_shared<ops::Select>(commit_enabled(active), computed[1], state);
    }
    if (q.get_element_type() != element::f32) {
        output = std::make_shared<ops::Convert>(output, q.get_element_type());
    }
    auto pending_b = padded_pending(beta, P);
    if (G > 1) {
        pending_b = gather(pending_b, linear(scalar(G)), 3);
    }
    auto pending_gb = cat({padded_pending(gate, P), pending_b}, 1);
    OutputVector outputs{output, bank_rows(committed, state_bank), bank_rows(padded_pending(k, P), pending_k_bank),
                         bank_rows(padded_pending(v, P), pending_v_bank), bank_rows(pending_gb, pending_gb_bank)};
    keep_replay_fp32(outputs, {q, k, v, gate, beta, state_bank, pending_k_bank, pending_v_bank, pending_gb_bank},
                     {state_bank, pending_k_bank, pending_v_bank, pending_gb_bank}, active);
    return outputs;
}
}  // namespace ov::recurrent_replay
