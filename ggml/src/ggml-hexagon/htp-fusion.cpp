#include "htp-fusion.h"
#include "htp-kparams.h"
#include "htp-repack.h"
#include "ggml-impl.h"

#include <algorithm>
#include <cstring>

static inline bool htp_same_tensor_data(const ggml_tensor * a, const ggml_tensor * b) {
    return a && b && (a == b || a->data == b->data);
}

static inline bool htp_same_shape_and_contiguity(const ggml_tensor * a, const ggml_tensor * b) {
    return ggml_are_same_shape(a, b) && (ggml_is_contiguous(a) == ggml_is_contiguous(b));
}

static inline bool htp_same_shape_and_stride(const ggml_tensor * a, const ggml_tensor * b) {
    return ggml_are_same_shape(a, b) && ggml_are_same_stride(a, b);
}

static inline bool htp_same_shape_and_layout(const ggml_tensor * a, const ggml_tensor * b) {
    if (!htp_same_shape_and_contiguity(a, b) || ggml_is_permuted(a) || ggml_is_permuted(b)) {
        return false;
    }
    return ggml_is_contiguous(a) || ggml_are_same_stride(a, b);
}

static inline bool htp_inplace_overlap_unsafe(const ggml_tensor * dst, const ggml_tensor * in) {
    return htp_tensors_overlap(dst, in) &&
           (dst->data != in->data || dst->type != in->type ||
            !ggml_are_same_shape(dst, in) || !ggml_are_same_stride(dst, in));
}

static inline size_t htp_mm_act_idx(const htp_opnode & node) {
    if (node.opcode == HTP_OP_MUL_MAT_NX || node.opcode == HTP_OP_MUL_MAT_ID_NX) {
        return node.outputs.size();
    }
    return (node.opcode == HTP_OP_MUL_MAT_NX_GLU) ? 2 : 1;
}

static inline bool htp_inputs_overlap_unsafe(const htp_opnode & prev, const ggml_tensor * dst, const ggml_tensor * extra = nullptr) {
    if (extra && htp_inplace_overlap_unsafe(dst, extra)) return true;
    for (const auto * in : prev.inputs) {
        if (htp_inplace_overlap_unsafe(dst, in)) return true;
    }
    return false;
}

static inline bool htp_match_consumer(
    const htp_opnode & prev,
    const htp_opnode & cur,
    bool commutative,
    const ggml_tensor ** other_src = nullptr
) {
    if (prev.outputs.size() != 1) {
        return false;
    }
    const ggml_tensor * prev_out = prev.dst();
    if (!ggml_hexagon_tensor_is_fuseable(prev_out)) {
        return false;
    }
    auto matches = [&](const ggml_tensor * in) {
        return htp_same_tensor_data(in, prev_out) &&
               in->type == prev_out->type &&
               ggml_are_same_shape(in, prev_out) &&
               ggml_are_same_stride(in, prev_out);
    };
    if (matches(cur.src0())) {
        if (other_src) *other_src = cur.src1();
        return true;
    }
    if (commutative && matches(cur.src1())) {
        if (other_src) *other_src = cur.src0();
        return true;
    }
    return false;
}

// --- Fusion rules ---

static bool fuse_allreduce_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (opt_ar_select != 2 || prev.opcode != HTP_OP_ALLREDUCE) return false;

    const auto * ar_kparams = prev.kparams<htp_allreduce_kernel_params>();
    const uint32_t rank    = (uint32_t) ar_kparams->rank;
    const uint32_t n_ranks = (uint32_t) ar_kparams->n_ranks;

    const ggml_tensor * ar_local = prev.inputs[rank];
    if (!ggml_hexagon_tensor_is_fuseable(ar_local)) return false;

    const ggml_tensor * cur_src0   = cur.inputs[0];
    const ggml_tensor * cur_src1   = cur.inputs[1];
    const ggml_tensor * add_dst    = cur.dst();
    const ggml_tensor * ar_input   = nullptr;
    const ggml_tensor * res_tensor = nullptr;
    if (htp_same_tensor_data(cur_src0, ar_local)) {
        ar_input   = cur_src0;
        res_tensor = cur_src1;
    } else if (htp_same_tensor_data(cur_src1, ar_local)) {
        ar_input   = cur_src1;
        res_tensor = cur_src0;
    } else {
        return false;
    }

    // the fused kernel walks ar_local in its own layout, so the add must read it with the same layout
    if (ar_input->type != ar_local->type || !htp_same_shape_and_stride(ar_input, ar_local)) return false;

    if (ar_local->type != res_tensor->type || ar_local->type != add_dst->type) return false;

    const bool is_same_shape = ggml_are_same_shape(ar_local, res_tensor);
    const bool is_row_bcast  = !is_same_shape && (ar_local->ne[0] == res_tensor->ne[0] && ggml_is_vector(res_tensor));
    if (!is_same_shape && !is_row_bcast) return false;

    if (is_same_shape && !ggml_are_same_stride(ar_local, res_tensor)) {
        return false;
    }
    if (!htp_same_shape_and_layout(ar_local, add_dst)) return false;

    const bool is_shard_ok = n_ranks <= HTP_OP_MAX_OUTPUTS && add_dst->data == ar_local->data;

    struct htp_allreduce_kernel_params kparams;
    if (!htp_kparams_solve_allreduce(sess, add_dst, rank, n_ranks, true, is_row_bcast, is_shard_ok, &kparams)) {
        HEX_VERBOSE("ggml-hex: %s skip ALLREDUCE_ADD fusion: solver failed\n", htp_session_name(sess));
        return false;
    }

    const bool scatter_ok = kparams.n_dsts > 1;

    for (uint32_t r = 0; r < n_ranks; r++) {
        const ggml_tensor * ar_src = prev.inputs[r];
        if (!htp_tensors_overlap(add_dst, ar_src)) continue;
        if (scatter_ok && r == rank) continue;
        HEX_VERBOSE("ggml-hex: %s skip ALLREDUCE_ADD fusion: dst overlaps allreduce src %u\n", htp_session_name(sess), r);
        return false;
    }

    prev.opcode = HTP_OP_ALLREDUCE_ADD;
    prev.inputs.push_back(res_tensor);
    if (!(kparams.flags & HTP_ALLREDUCE_FLAG_SHARDED_FANOUT)) {
        prev.outputs = { add_dst };
    }
    prev.fused.push_back(cur.node);
    prev.set_kparams(kparams);
    return true;
}

static bool fuse_rms_norm_mul(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_RMS_NORM) return false;

    const ggml_tensor * weight = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &weight)) return false;

    const ggml_tensor * src0 = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        (weight->type != GGML_TYPE_F32 && weight->type != GGML_TYPE_F16) ||
        src0->ne[0] != weight->ne[0] || !htp_same_shape_and_layout(prev.dst(), dst)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst, weight)) return false;

    const bool is_row_bcast  = ggml_is_vector(weight);
    const bool is_dim1_bcast = (weight->ne[1] == src0->ne[1] && ggml_is_matrix(weight));
    const bool is_same_shape = ggml_are_same_shape(src0, weight);
    if (!is_row_bcast && !is_dim1_bcast && !is_same_shape) return false;

    htp_opnode cand = prev;
    cand.opcode  = HTP_OP_RMS_NORM_MUL;
    cand.inputs  = { src0, weight };
    cand.outputs = { dst };
    cand.fused.push_back(cur.node);
    if (!htp_kparams_solve(sess, cand)) {
        HEX_VERBOSE("ggml-hex: %s skip RMS_NORM_MUL fusion: solver failed\n", htp_session_name(sess));
        return false;
    }

    prev = std::move(cand);
    return true;
}

// post-norm residual: dst = rms_norm(x) * w + r
static bool fuse_rms_norm_mul_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_RMS_NORM_MUL) return false;

    const ggml_tensor * r = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &r)) return false;

    const ggml_tensor * src0 = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if (r->type != GGML_TYPE_F32 && r->type != GGML_TYPE_F16) return false;
    if (!ggml_are_same_shape(src0, r) || (ggml_is_contiguous(src0) != ggml_is_contiguous(r)) ||
        !htp_same_shape_and_layout(prev.dst(), dst)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst, r)) return false;

    htp_opnode cand = prev;
    cand.opcode = HTP_OP_RMS_NORM_MUL_ADD;
    cand.inputs.push_back(r);
    cand.outputs[0] = dst;
    cand.fused.push_back(cur.node);
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    return true;
}

static bool fuse_rms_norm_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_RMS_NORM && prev.opcode != HTP_OP_RMS_NORM_MUL) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * src0 = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) || !htp_same_shape_and_layout(prev.dst(), dst)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst)) return false;

    float scale = 0.0f;
    float bias  = 0.0f;
    memcpy(&scale, (const float *) cur.params + 0, sizeof(float));
    memcpy(&bias,  (const float *) cur.params + 1, sizeof(float));
    if (bias != 0.0f || scale == 0.0f) return false;

    float prev_scale = 0.0f;
    memcpy(&prev_scale, &prev.params[1], sizeof(float));
    if (prev_scale != 0.0f) {
        scale *= prev_scale;
    }
    memcpy(&prev.params[1], &scale, sizeof(float));

    prev.outputs[0] = dst;
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_mul_mat_add(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT) return false;

    const ggml_tensor * src2 = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &src2)) return false;
    if ((src2->type != GGML_TYPE_F32 && src2->type != GGML_TYPE_F16) ||
        !ggml_is_contiguous_to_2(src2) || ggml_is_permuted(src2)) {
        return false;
    }

    const ggml_tensor * src0 = prev.node->src[0];
    const ggml_tensor * src1 = prev.node->src[1];
    const ggml_tensor * dst  = cur.node;
    if (!htp_same_shape_and_layout(prev.node, dst)) return false;

    // Require matching ne[0], valid broadcast dims (1 or equal), and no unsafe overlap.
    if (src2->ne[0] != dst->ne[0] ||
        (src2->ne[1] != 1 && src2->ne[1] != dst->ne[1]) ||
        (src2->ne[2] != 1 && src2->ne[2] != dst->ne[2]) ||
        (src2->ne[3] != 1 && src2->ne[3] != dst->ne[3])) {
        return false;
    }
    if (htp_tensors_overlap(dst, src0) || htp_tensors_overlap(dst, src1) || htp_inplace_overlap_unsafe(dst, src2)) {
        return false;
    }

    const bool prev_collapsed = htp_matmul_can_collapse(src0, src1, prev.node);
    const bool cur_collapsed  = htp_matmul_add_can_collapse(src0, src1, src2, dst);
    if (prev_collapsed != cur_collapsed) {
        return false;
    }

    const auto * orig_kparams = prev.kparams<htp_mm_kernel_params>();
    const ggml_tensor * scale_w = (orig_kparams->scale_mask != 0) ? prev.inputs[2] : nullptr;
    if (scale_w && htp_tensors_overlap(dst, scale_w)) {
        return false;
    }

    htp_opnode cand = prev;
    cand.opcode  = HTP_OP_MUL_MAT_ADD;
    cand.inputs  = { src0, src1, src2 };
    if (scale_w) {
        cand.inputs.push_back(scale_w);
    }
    cand.outputs = { dst };
    cand.fused.push_back(cur.node);
    if (!htp_kparams_solve(sess, cand)) {
        return false;
    }

    const auto * kparams  = cand.kparams<htp_mm_kernel_params>();
    const int  src1_nrows = (int) ggml_nrows(src1);
    const bool is_batched = (!ggml_is_matrix(src0) || !ggml_is_matrix(src1));
    if (kparams->n_hmx == 0 && (src1_nrows != 1 || is_batched)) return false;

    if (kparams->n_hmx > 0 && orig_kparams->n_hmx > 0) {
        if (kparams->m_chunk < orig_kparams->m_chunk ||
            kparams->n_act_hvx < orig_kparams->n_act_hvx) {
            HEX_VERBOSE("ggml-hex: %s skip MUL_MAT_ADD fusion: HMX efficiency reduced (m %d->%d, n %d->%d, hvx %d->%d)\n",
                        htp_session_name(sess), orig_kparams->m_chunk, kparams->m_chunk,
                        orig_kparams->n_chunk, kparams->n_chunk,
                        orig_kparams->n_act_hvx, kparams->n_act_hvx);
            return false;
        }
    }

    prev = std::move(cand);
    return true;
}

static bool htp_mm_nx_wtypes_compatible(
        const struct htp_mm_kernel_params * orig_kparams,
        ggml_type w0_type,
        ggml_type w_in_type,
        bool is_id) {
    if (w_in_type == w0_type) {
        return true;
    }
    if (is_id || htp_mm_hmx_lut_bytes(w0_type) != htp_mm_hmx_lut_bytes(w_in_type)) {
        return false;
    }
    if (orig_kparams->n_hmx > 0) {
        return orig_kparams->kernel_type == HTP_MM_KERNEL_HMX_W8A8_2D ||
               orig_kparams->kernel_type == HTP_MM_KERNEL_HMX_F16_2D;
    }
    return (orig_kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK ||
            orig_kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) &&
           htp_mm_get_hvx_act_format(w0_type) == htp_mm_get_hvx_act_format(w_in_type);
}

static bool fuse_mm_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur, bool is_id) {
    const htp_op_code base_op = is_id ? HTP_OP_MUL_MAT_ID : HTP_OP_MUL_MAT;
    const htp_op_code nx_op   = is_id ? HTP_OP_MUL_MAT_ID_NX : HTP_OP_MUL_MAT_NX;
    if (prev.opcode != base_op && prev.opcode != nx_op) return false;

    const uint32_t curr_n     = (uint32_t) prev.outputs.size();
    const uint32_t new_n      = curr_n + 1;
    const uint32_t extra_in   = is_id ? 2u : 1u;

    auto * orig_kparams      = prev.kparams<htp_mm_kernel_params>();
    const auto * cur_kparams = cur.kparams<htp_mm_kernel_params>();

    const bool   prev_has_scale = (orig_kparams->scale_mask != 0);
    const bool   w0_has_scale   = ((orig_kparams->scale_mask & 1u) != 0);
    const bool   cur_has_scale  = (cur_kparams->scale_mask != 0);
    const bool   any_scale      = prev_has_scale || cur_has_scale;
    const size_t needed_in      = any_scale ? (2 * new_n + extra_in) : (new_n + extra_in);
    if (curr_n >= HTP_OP_MAX_OUTPUTS || needed_in > HTP_OP_MAX_INPUTS) return false;

    const ggml_tensor * w0   = prev.inputs[0];
    const ggml_tensor * x    = prev.inputs[curr_n];
    const ggml_tensor * ids  = is_id ? prev.inputs[curr_n + 1] : nullptr;
    const ggml_tensor * w_in = cur.src0();
    const ggml_tensor * x_in = cur.src1();
    const ggml_tensor * d_in = cur.dst();

    if (x_in != x || !htp_mm_nx_wtypes_compatible(orig_kparams, w0->type, w_in->type, is_id) ||
        w_in->ne[0] != w0->ne[0] ||
        (w_in->type == w0->type && ggml_needs_scale(w0->type) && w0_has_scale != cur_has_scale) ||
        ggml_hexagon_tensor_is_tiled(w_in) != ggml_hexagon_tensor_is_tiled(w0) ||
        orig_kparams->n_hmx != cur_kparams->n_hmx) {
        return false;
    }
    if (is_id) {
        if (cur.node->src[2] != ids || w_in->ne[2] != w0->ne[2]) return false;
    } else {
        if (!ggml_is_matrix(w0) || !ggml_is_matrix(w_in) ||
            orig_kparams->kernel_type != cur_kparams->kernel_type) {
            return false;
        }
        const bool collapse = htp_matmul_can_collapse(w0, x, prev.node) && htp_matmul_can_collapse(w_in, x_in, d_in);
        if (!ggml_is_matrix(x) && !collapse) return false;
    }

    const ggml_tensor * weights[HTP_OP_MAX_OUTPUTS] = {};
    const ggml_tensor * scales[HTP_OP_MAX_OUTPUTS]  = {};
    uint8_t             smodes[HTP_OP_MAX_OUTPUTS]  = {};
    for (uint32_t i = 0; i < curr_n; ++i) {
        weights[i] = prev.inputs[i];
        if ((orig_kparams->scale_mask >> i) & 1u) {
            scales[i] = prev.inputs[curr_n + extra_in + i];
            smodes[i] = (uint8_t) htp_mm_scale_mode_get(orig_kparams->scale_mode, i);
        }
    }
    weights[curr_n] = w_in;
    if (cur_has_scale) {
        scales[curr_n] = cur.inputs[1 + extra_in];
        smodes[curr_n] = (uint8_t) htp_mm_scale_mode_get(cur_kparams->scale_mode, 0);
    }

    uint8_t  new_scale_mask = 0;
    uint16_t new_scale_mode = 0;
    size_t   hmx_scale_size = 0;
    size_t   hvx_scale_size = 0;
    for (uint32_t i = 0; i < new_n; ++i) {
        if (scales[i]) {
            new_scale_mask |= (uint8_t)  (1u << i);
            new_scale_mode |= (uint16_t) (smodes[i] << (2u * i));
            const size_t sb = htp_mm_fused_scale_vtcm_bytes((uint32_t) weights[i]->ne[1], (uint32_t) weights[i]->ne[2], smodes[i], true);
            if (sb > hmx_scale_size) {
                hmx_scale_size = sb;
            }
            hvx_scale_size += htp_mm_fused_scale_vtcm_bytes((uint32_t) weights[i]->ne[1], (uint32_t) weights[i]->ne[2], smodes[i], false);
        }
    }

    const ggml_tensor * prev_w           = prev.inputs[0];
    ggml_type           prev_dst_type    = prev.outputs[0]->type;
    bool                has_mixed_wtypes = (w_in->type != w0->type);
    for (uint32_t i = 1; i < curr_n; ++i) {
        if (prev.inputs[i]->type != w0->type) has_mixed_wtypes = true;
        if (prev.inputs[i]->ne[1] > prev_w->ne[1]) prev_w = prev.inputs[i];
        if (ggml_type_size(prev.outputs[i]->type) > ggml_type_size(prev_dst_type)) {
            prev_dst_type = prev.outputs[i]->type;
        }
    }
    const ggml_tensor * w_for_solve  = (w_in->ne[1] > prev_w->ne[1]) ? w_in : prev_w;
    const ggml_type     max_dst_type = (ggml_type_size(d_in->type) > ggml_type_size(prev_dst_type)) ? d_in->type : prev_dst_type;
    const size_t        req_scale_sz = orig_kparams->n_hmx ? hmx_scale_size : hvx_scale_size;

    auto append_to = [&](htp_opnode & target) {
        if (any_scale) {
            target.inputs.clear();
            for (uint32_t i = 0; i < new_n; ++i) {
                target.inputs.push_back(weights[i]);
            }
            target.inputs.push_back(x);
            if (is_id) {
                target.inputs.push_back(ids);
            }
            for (uint32_t i = 0; i < new_n; ++i) {
                target.inputs.push_back(scales[i]);
            }
        } else {
            target.inputs.insert(target.inputs.begin() + curr_n, w_in);
        }
        target.outputs.push_back(d_in);
        target.fused.push_back(cur.node);
    };

    if (!has_mixed_wtypes && prev.opcode == nx_op && w_for_solve == prev_w &&
        ggml_type_size(max_dst_type) == ggml_type_size(prev_dst_type) &&
        req_scale_sz <= orig_kparams->vtcm_scale_size) {
        orig_kparams->n_weights  = new_n;
        orig_kparams->scale_mask = new_scale_mask;
        orig_kparams->scale_mode = new_scale_mode;
        append_to(prev);
        return true;
    }

    htp_opnode cand = prev;
    cand.opcode = nx_op;
    append_to(cand);
    auto * kp      = cand.kparams<htp_mm_kernel_params>();
    kp->scale_mask = new_scale_mask;
    kp->scale_mode = new_scale_mode;
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    return true;
}

static bool htp_is_fuseable_mmnx_glu_op(uint32_t op) {
    return op == HTP_OP_GLU_SWIGLU || op == HTP_OP_GLU_GEGLU ||
           op == HTP_OP_GLU_GEGLU_QUICK || op == HTP_OP_GLU_REGLU;
}

static bool fuse_mul_mat_nx_glu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL_MAT_NX || prev.outputs.size() != 2 ||
        !htp_is_fuseable_mmnx_glu_op(cur.opcode) ||
        prev.fused.size() + 1 + cur.fused.size() > HTP_OP_MAX_FUSED) {
        return false;
    }

    const auto * orig_kparams = prev.kparams<htp_mm_kernel_params>();
    if (!orig_kparams->n_hmx || !htp_mm_kernel_is_hmx_2d(orig_kparams->kernel_type)) {
        return false;
    }

    const ggml_tensor * out0 = prev.outputs[0];
    const ggml_tensor * out1 = prev.outputs[1];
    if (!ggml_hexagon_tensor_is_fuseable(out0) || !ggml_hexagon_tensor_is_fuseable(out1) ||
        (out0->flags & GGML_TENSOR_FLAG_OUTPUT) || (out1->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }
    if (ggml_prec_get_acc(out0) == GGML_PREC_F32 || ggml_prec_get_acc(out1) == GGML_PREC_F32) {
        return false;
    }

    const ggml_tensor * w_gate   = nullptr;
    const ggml_tensor * w_up     = nullptr;
    const ggml_tensor * out_gate = nullptr;
    const ggml_tensor * out_up   = nullptr;
    uint32_t            gate_idx = 0;
    uint32_t            up_idx   = 1;
    if (htp_same_tensor_data(cur.src0(), out0) && htp_same_tensor_data(cur.src1(), out1)) {
        w_gate   = prev.inputs[0];
        w_up     = prev.inputs[1];
        out_gate = out0;
        out_up   = out1;
        gate_idx = 0;
        up_idx   = 1;
    } else if (htp_same_tensor_data(cur.src0(), out1) && htp_same_tensor_data(cur.src1(), out0)) {
        w_gate   = prev.inputs[1];
        w_up     = prev.inputs[0];
        out_gate = out1;
        out_up   = out0;
        gate_idx = 1;
        up_idx   = 0;
    } else {
        return false;
    }

    const ggml_tensor * s_gate = ((orig_kparams->scale_mask >> gate_idx) & 1u) ? prev.inputs[3 + gate_idx] : nullptr;
    const ggml_tensor * s_up   = ((orig_kparams->scale_mask >> up_idx) & 1u)   ? prev.inputs[3 + up_idx]   : nullptr;
    const uint32_t smode_gate  = s_gate ? htp_mm_scale_mode_get(orig_kparams->scale_mode, gate_idx) : 0;
    const uint32_t smode_up    = s_up   ? htp_mm_scale_mode_get(orig_kparams->scale_mode, up_idx)   : 0;
    const uint8_t  glu_smask   = (uint8_t) ((s_gate ? 1u : 0u) | (s_up ? 2u : 0u));
    const uint8_t  glu_smode   = (uint8_t) (smode_gate | (smode_up << 2u));

    const ggml_tensor * act = prev.inputs[2];
    const ggml_tensor * dst = cur.dst();
    if (w_gate->ne[1] != w_up->ne[1] || w_gate->ne[0] != w_up->ne[0] ||
        !ggml_is_contiguous(out_gate) || !ggml_is_contiguous(out_up) || !ggml_is_contiguous(dst) ||
        out_gate->type != cur.src0()->type || out_up->type != cur.src1()->type ||
        !ggml_are_same_shape(out_gate, cur.src0()) || !ggml_are_same_stride(out_gate, cur.src0()) ||
        !ggml_are_same_shape(out_up,   cur.src1()) || !ggml_are_same_stride(out_up,   cur.src1()) ||
        !ggml_are_same_shape(out_gate, dst)) {
        return false;
    }
    if (dst->type != GGML_TYPE_F16 && dst->type != GGML_TYPE_F32) {
        return false;
    }
    if (htp_tensors_overlap(dst, w_gate) || htp_tensors_overlap(dst, w_up) || htp_tensors_overlap(dst, act) ||
        (s_gate && htp_tensors_overlap(dst, s_gate)) || (s_up && htp_tensors_overlap(dst, s_up))) {
        return false;
    }

    const bool collapse = htp_matmul_can_collapse(w_gate, act, dst) && htp_matmul_can_collapse(w_up, act, dst);
    if (!ggml_is_matrix(act) && !collapse) {
        return false;
    }

    htp_opnode cand = prev;
    cand.opcode  = HTP_OP_MUL_MAT_NX_GLU;
    cand.inputs  = { w_gate, w_up, act };
    if (glu_smask != 0) {
        cand.inputs.push_back(s_gate);
        cand.inputs.push_back(s_up);
    }
    cand.outputs = { dst };
    cand.fused.push_back(cur.node);
    for (const ggml_tensor * f : cur.fused) {
        cand.fused.push_back(f);
    }
    auto * kp      = cand.kparams<htp_mm_kernel_params>();
    kp->glu_op     = (uint8_t) cur.opcode;
    kp->scale_mask = glu_smask;
    kp->scale_mode = glu_smode;
    if (!htp_kparams_solve(sess, cand)) {
        return false;
    }

    prev = std::move(cand);
    return true;
}

static bool fuse_gdn_cpy(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    GGML_UNUSED(sess);
    if (prev.opcode != HTP_OP_GATED_DELTA_NET || prev.outputs.size() != 1) return false;

    const ggml_tensor * gdn_out  = prev.dst();
    const ggml_tensor * cpy_node = cur.node;
    const ggml_tensor * cpy_src  = cur.src0();
    const ggml_tensor * cpy_dst  = cur.dst();

    if (gdn_out->type != GGML_TYPE_F32 || cpy_src->type != GGML_TYPE_F32 || cpy_dst->type != GGML_TYPE_F32) return false;
    if ((gdn_out->flags & GGML_TENSOR_FLAG_OUTPUT) || (cpy_node->flags & GGML_TENSOR_FLAG_OUTPUT)) return false;

    const ggml_tensor * v = prev.node->src[2];

    const int64_t S_v       = v->ne[0];
    const int64_t H         = v->ne[1];
    const int64_t n_tokens  = v->ne[2];
    const int64_t n_seqs    = v->ne[3];
    const int64_t K         = ggml_get_op_params_i32(prev.node, 0);
    const size_t  tail_off  = (size_t) S_v * H * n_tokens * n_seqs * sizeof(float);
    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    if (cpy_src->op != GGML_OP_VIEW || !htp_same_tensor_data(cpy_src->view_src, gdn_out) ||
        cpy_src->view_offs != tail_off || !ggml_is_contiguous(cpy_src)) {
        return false;
    }

    if (cpy_dst->ne[0] != D || cpy_dst->ne[1] != n_seqs || cpy_dst->ne[2] != n_written || !ggml_is_contiguous(cpy_dst)) {
        return false;
    }

    prev.outputs.push_back(cpy_dst);
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_ssm_conv_silu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_SSM_CONV) return false;

    auto * kparams = prev.kparams<htp_ssm_conv_kernel_params>();
    if (kparams->flags & HTP_SSM_CONV_FLAG_SILU) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * conv_dst = prev.dst();
    const ggml_tensor * dst      = cur.dst();
    if (!ggml_are_same_shape(conv_dst, dst)) return false;
    if (htp_tensors_overlap(dst, prev.src0()) || htp_tensors_overlap(dst, prev.src1())) return false;

    htp_opnode cand = prev;
    cand.outputs[0] = dst;
    cand.fused.push_back(cur.node);
    cand.kparams<htp_ssm_conv_kernel_params>()->flags |= HTP_SSM_CONV_FLAG_SILU;
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    return true;
}

static bool fuse_repeat_get_rows(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_REPEAT) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * repeat_out  = prev.dst();
    const ggml_tensor * repeat_src0 = prev.src0();
    const ggml_tensor * gr_src1     = cur.src1();
    const ggml_tensor * gr_dst      = cur.dst();

    if (repeat_src0->ne[0] != repeat_out->ne[0] || repeat_src0->ne[1] != repeat_out->ne[1]) return false;
    if (repeat_src0->type != repeat_out->type) return false;

    htp_opnode cand = prev;
    cand.opcode  = HTP_OP_GET_ROWS;
    cand.inputs  = { repeat_src0, gr_src1 };
    cand.outputs = { gr_dst };
    cand.fused.push_back(cur.node);
    if (!htp_kparams_solve(sess, cand) || cand.kparams<htp_get_rows_kernel_params>()->vtcm_size == 0) return false;

    prev = std::move(cand);
    return true;
}

static inline bool htp_is_scale_bias_unary(uint32_t opcode) {
    switch (opcode) {
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_SILU:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_TANH:
            return true;
        default:
            return false;
    }
}

static bool fuse_scale_unary(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_SCALE || !prev.fused.empty()) return false;
    if (cur.kparams<htp_unary_kernel_params>()->flags & HTP_UNARY_FLAG_SCALE_BIAS) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * src0 = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        dst->type != src0->type || !htp_same_shape_and_layout(prev.dst(), dst)) {
        return false;
    }
    if (htp_inputs_overlap_unsafe(prev, dst)) return false;

    float in_scale = 0.0f;
    float in_bias  = 0.0f;
    memcpy(&in_scale, (const float *) prev.params + 0, sizeof(float));
    memcpy(&in_bias,  (const float *) prev.params + 1, sizeof(float));

    htp_opnode cand = prev;
    cand.opcode  = cur.opcode;
    cand.outputs = { dst };
    memcpy(cand.params, cur.params, sizeof(cand.params));

    auto * kp     = cand.kparams<htp_unary_kernel_params>();
    kp->flags    |= HTP_UNARY_FLAG_SCALE_BIAS;
    kp->in_scale  = in_scale;
    kp->in_bias   = in_bias;
    kp->out_scale = 1.0f;
    kp->out_bias  = 0.0f;
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_unary_scale(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (!htp_is_scale_bias_unary(prev.opcode)) return false;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false)) return false;

    const ggml_tensor * src0 = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if ((src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_F16) ||
        dst->type != src0->type || !htp_same_shape_and_layout(prev.dst(), dst)) {
        return false;
    }
    if (htp_inputs_overlap_unsafe(prev, dst)) return false;

    float s_out = 0.0f;
    float b_out = 0.0f;
    memcpy(&s_out, (const float *) cur.params + 0, sizeof(float));
    memcpy(&b_out, (const float *) cur.params + 1, sizeof(float));

    const auto * prev_kp  = prev.kparams<htp_unary_kernel_params>();
    const bool   has_sb   = (prev_kp->flags & HTP_UNARY_FLAG_SCALE_BIAS) != 0;
    const float in_scale  = has_sb ? prev_kp->in_scale  : 1.0f;
    const float in_bias   = has_sb ? prev_kp->in_bias   : 0.0f;
    const float out_scale = (has_sb ? prev_kp->out_scale : 1.0f) * s_out;
    const float out_bias  = (has_sb ? prev_kp->out_bias  : 0.0f) * s_out + b_out;

    htp_opnode cand = prev;
    cand.outputs = { dst };

    auto * kp     = cand.kparams<htp_unary_kernel_params>();
    kp->flags    |= HTP_UNARY_FLAG_SCALE_BIAS;
    kp->in_scale  = in_scale;
    kp->in_bias   = in_bias;
    kp->out_scale = out_scale;
    kp->out_bias  = out_bias;
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    prev.fused.push_back(cur.node);
    return true;
}

static bool fuse_unary_mul_glu(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    htp_op_code glu_op = HTP_OP_INVALID;
    switch (prev.opcode) {
        case HTP_OP_UNARY_SILU:       glu_op = HTP_OP_GLU_SWIGLU;      break;
        case HTP_OP_UNARY_GELU:       glu_op = HTP_OP_GLU_GEGLU;       break;
        case HTP_OP_UNARY_GELU_QUICK: glu_op = HTP_OP_GLU_GEGLU_QUICK; break;
        case HTP_OP_UNARY_GELU_ERF:   glu_op = HTP_OP_GLU_GEGLU_ERF;   break;
        case HTP_OP_UNARY_RELU:       glu_op = HTP_OP_GLU_REGLU;       break;
        case HTP_OP_UNARY_SIGMOID:    glu_op = HTP_OP_GLU_SIGMOID;     break;
        default: return false;
    }
    if (prev.kparams<htp_unary_kernel_params>()->flags & HTP_UNARY_FLAG_SCALE_BIAS) return false;

    const ggml_tensor * up = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ true, &up)) return false;

    const ggml_tensor * gate = prev.src0();
    const ggml_tensor * dst  = cur.dst();
    if (htp_inputs_overlap_unsafe(prev, dst, up)) return false;

    htp_opnode cand = prev;
    cand.opcode  = glu_op;
    cand.inputs  = { gate, up };
    cand.outputs = { dst };
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    prev.fused.push_back(cur.node);
    memset(prev.params, 0, sizeof(prev.params));
    return true;
}

static bool fuse_mul_mul_scalar(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != HTP_OP_MUL || prev.inputs.size() != 2) return false;

    const auto * k0 = prev.kparams<htp_binary_kernel_params>();
    const auto * k1 = cur.kparams<htp_binary_kernel_params>();
    if (k0->kernel_type != HTP_BINARY_KERNEL_SCALAR || k1->kernel_type != HTP_BINARY_KERNEL_SCALAR) return false;
    if ((k0->flags & HTP_BINARY_FLAG_SRC1_STRIDED) || (k1->flags & HTP_BINARY_FLAG_SRC1_STRIDED)) return false;

    const ggml_tensor * src2 = nullptr;
    if (!htp_match_consumer(prev, cur, /*commutative=*/ false, &src2)) return false;

    const ggml_tensor * src1 = prev.src1();
    const ggml_tensor * dst  = cur.dst();
    if (prev.src0()->type != src1->type || prev.dst()->type != src1->type || src2->type != src1->type || dst->type != src1->type) return false;
    if (!ggml_are_same_shape(src1, src2) || !htp_same_shape_and_layout(prev.dst(), dst)) return false;
    if (htp_inputs_overlap_unsafe(prev, dst, src2)) return false;

    htp_opnode cand = prev;
    cand.inputs.push_back(src2);
    cand.outputs[0] = dst;
    cand.fused.push_back(cur.node);
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    return true;
}

static bool fuse_binary_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur) {
    if (prev.opcode != cur.opcode) return false;

    const uint32_t curr_n = (uint32_t) prev.inputs.size();
    if (curr_n < 2 || curr_n >= HTP_OP_MAX_INPUTS) return false;

    const auto * k0 = prev.kparams<htp_binary_kernel_params>();
    const auto * k1 = cur.kparams<htp_binary_kernel_params>();
    const bool k0_ok = (k0->kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) ||
                       (k0->kernel_type == HTP_BINARY_KERNEL_CHUNKED && !(k0->flags & HTP_BINARY_FLAG_SCALAR));
    const bool k1_ok = (k1->kernel_type == HTP_BINARY_KERNEL_SAME_SHAPE) ||
                       (k1->kernel_type == HTP_BINARY_KERNEL_CHUNKED && !(k1->flags & HTP_BINARY_FLAG_SCALAR));
    if (!k0_ok || !k1_ok) return false;

    const bool is_comm = (cur.opcode == HTP_OP_ADD || cur.opcode == HTP_OP_MUL);
    const ggml_tensor * new_src = nullptr;
    if (!htp_match_consumer(prev, cur, is_comm, &new_src)) return false;

    const ggml_tensor * src0 = prev.inputs[0];
    const ggml_tensor * dst  = cur.dst();
    if (prev.dst()->type != src0->type || prev.inputs[1]->type != src0->type ||
        new_src->type != src0->type || dst->type != src0->type) {
        return false;
    }
    if (!ggml_are_same_shape(src0, prev.inputs[1]) ||
        !ggml_are_same_shape(src0, new_src) ||
        !htp_same_shape_and_layout(prev.dst(), dst)) {
        return false;
    }
    if (htp_inputs_overlap_unsafe(prev, dst, new_src)) return false;

    htp_opnode cand = prev;
    cand.inputs.push_back(new_src);
    cand.outputs[0] = dst;
    cand.fused.push_back(cur.node);
    cand.kparams<htp_binary_kernel_params>()->n_srcs = (uint8_t) cand.inputs.size();
    if (!htp_kparams_solve(sess, cand)) return false;

    prev = std::move(cand);
    return true;
}

bool htp_fusion_can_stack(const struct ggml_tensor * a) {
    switch (a->op) {
        case GGML_OP_MUL_MAT:
            if (!htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX)) return false;
            if (htp_is_hadamard(a)) return false;
            if (a->src[0]->ne[2] != 1 || a->src[0]->ne[3] != 1) return false;
            return htp_is_quantized_weight_type(a->src[0]->type) ||
                   (a->src[0]->type == GGML_TYPE_F16 && a->src[0]->ne[0] % 32 == 0);
        case GGML_OP_MUL_MAT_ID:
            if (!htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX)) return false;
            return htp_is_quantized_weight_type(a->src[0]->type);
        default:
            return false;
    }
}

bool htp_fusion_can_stack(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    if (!htp_fusion_can_stack(b) || a->op != b->op || a->src[1] != b->src[1]) {
        return false;
    }
    if (a->op == GGML_OP_MUL_MAT_ID && a->src[2] != b->src[2]) {
        return false;
    }
    const ggml_tensor * w0 = a->src[0];
    const ggml_tensor * w1 = b->src[0];
    if (w0->ne[0] != w1->ne[0] || w0->ne[2] != w1->ne[2]) {
        return false;
    }
    if (w0->type != w1->type) {
        if (a->op != GGML_OP_MUL_MAT || htp_mm_hmx_lut_bytes(w0->type) != htp_mm_hmx_lut_bytes(w1->type)) {
            return false;
        }
    }
    const bool a_has_scale = ggml_get_src_scale(a, 0) != nullptr;
    const bool b_has_scale = ggml_get_src_scale(b, 0) != nullptr;
    if (w0->type == w1->type && ggml_needs_scale(w0->type) && a_has_scale != b_has_scale) {
        return false;
    }
    return ggml_hexagon_tensor_is_tiled(w0) == ggml_hexagon_tensor_is_tiled(w1);
}

int htp_fusion_max(const struct ggml_cgraph * graph, int idx) {
    const int n = graph->n_nodes;
    const ggml_op op0 = graph->nodes[idx]->op;
    if (op0 != GGML_OP_ADD && op0 != GGML_OP_NORM && op0 != GGML_OP_RMS_NORM) {
        return 1;
    }

    enum ggml_op ops[HTP_OP_MAX_FUSED];
    ops[0] = op0;

    int f = idx + 1;
    while (f < n && f < idx + HTP_OP_MAX_FUSED) {
        const ggml_op op = graph->nodes[f]->op;
        if (op != GGML_OP_ADD && op != GGML_OP_MUL && op != GGML_OP_SCALE &&
            op != GGML_OP_NORM && op != GGML_OP_RMS_NORM) {
            break;
        }
        ops[f - idx] = op;
        f++;
    }

    f -= idx;
    for (; f > 1; f--) {
        if (ggml_can_fuse(graph, idx, ops, f)) {
            break;
        }
    }
    return f;
}

void htp_fusion_tag_graph(struct ggml_cgraph * graph) {
    for (int i = 0; i < graph->n_nodes; i++) {
        ggml_tensor * node = graph->nodes[i];
        ggml_hexagon_tensor_clear_flags(node, HTP_TENSOR_FUSEABLE);

        const ggml_op op = node->op;
        if ((op == GGML_OP_RMS_NORM || op == GGML_OP_SCALE || op == GGML_OP_REPEAT ||
             op == GGML_OP_UNARY    || op == GGML_OP_ADD   || op == GGML_OP_SUB    ||
             op == GGML_OP_MUL      || op == GGML_OP_DIV   || op == GGML_OP_MUL_MAT_ID ||
             op == GGML_OP_SSM_CONV ||
             (op == GGML_OP_MUL_MAT && !htp_is_hadamard(node))) &&
            ggml_node_has_n_uses(graph, i, 1)) {
            ggml_hexagon_tensor_set_flags(node, HTP_TENSOR_FUSEABLE);
        }
    }
}

bool htp_fusion_try_fuse(const struct ggml_hexagon_session * sess, struct htp_opnode & prev, const struct htp_opnode & cur) {
    if (!opt_opfusion) return false;
    if (!prev.node || !cur.node) return false;
    if (!cur.fused.empty() || prev.fused.size() >= HTP_OP_MAX_FUSED) return false;

    switch (cur.opcode) {
        case HTP_OP_ADD:
            return (htp_fusion_enabled(HTP_FUSE_ALLREDUCE_ADD) && fuse_allreduce_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_MUL_MAT_ADD)   && fuse_mul_mat_add(sess, prev, cur))   ||
                   (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_ADD) && fuse_rms_norm_mul_add(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_BINARY_NX)     && fuse_binary_nx(sess, prev, cur));
        case HTP_OP_MUL:
            return (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL)   && fuse_rms_norm_mul(sess, prev, cur))   ||
                   (htp_fusion_enabled(HTP_FUSE_UNARY_MUL_GLU)  && fuse_unary_mul_glu(sess, prev, cur))  ||
                   (htp_fusion_enabled(HTP_FUSE_MUL_MUL_SCALAR) && fuse_mul_mul_scalar(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_BINARY_NX)      && fuse_binary_nx(sess, prev, cur));
        case HTP_OP_SUB:
        case HTP_OP_DIV:
            return htp_fusion_enabled(HTP_FUSE_BINARY_NX) && fuse_binary_nx(sess, prev, cur);
        case HTP_OP_SCALE:
            return (htp_fusion_enabled(HTP_FUSE_RMS_NORM_SCALE) && fuse_rms_norm_scale(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_UNARY_SCALE)    && fuse_unary_scale(sess, prev, cur));
        case HTP_OP_UNARY_SILU:
            return (htp_fusion_enabled(HTP_FUSE_SSM_CONV_SILU) && fuse_ssm_conv_silu(sess, prev, cur)) ||
                   (htp_fusion_enabled(HTP_FUSE_UNARY_SCALE)   && fuse_scale_unary(sess, prev, cur));
        case HTP_OP_UNARY_EXP:
        case HTP_OP_UNARY_SIGMOID:
        case HTP_OP_UNARY_GELU:
        case HTP_OP_UNARY_GELU_QUICK:
        case HTP_OP_UNARY_GELU_ERF:
        case HTP_OP_UNARY_SOFTPLUS:
        case HTP_OP_UNARY_TANH:
            return htp_fusion_enabled(HTP_FUSE_UNARY_SCALE) && fuse_scale_unary(sess, prev, cur);
        case HTP_OP_GET_ROWS:
            return htp_fusion_enabled(HTP_FUSE_REPEAT_GET_ROWS) && fuse_repeat_get_rows(sess, prev, cur);
        case HTP_OP_CPY:
            return htp_fusion_enabled(HTP_FUSE_GDN_CPY) && fuse_gdn_cpy(sess, prev, cur);
        case HTP_OP_MUL_MAT:
            return htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX) && fuse_mm_nx(sess, prev, cur, false);
        case HTP_OP_MUL_MAT_ID:
            return htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX) && fuse_mm_nx(sess, prev, cur, true);
        case HTP_OP_GLU_SWIGLU:
        case HTP_OP_GLU_GEGLU:
        case HTP_OP_GLU_GEGLU_QUICK:
        case HTP_OP_GLU_REGLU:
            return htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX_GLU) && fuse_mul_mat_nx_glu(sess, prev, cur);
        default:
            return false;
    }
}

static bool htp_tensor_is_view_of(const ggml_tensor * in, const ggml_tensor * target) {
    if (!in || !target) {
        return false;
    }
    for (const ggml_tensor * t = in; t != nullptr; t = t->view_src) {
        if (t == target) {
            return true;
        }
    }
    return false;
}

static bool htp_tensor_reads_from(const ggml_tensor * in, const ggml_tensor * target) {
    if (!in || !target) {
        return false;
    }
    if (htp_tensor_is_view_of(in, target)) {
        return true;
    }
    return htp_tensors_overlap(in, target);
}

static bool htp_has_intervening_write(
    const std::vector<struct htp_opnode> & nodes,
    size_t lo,
    size_t hi,
    size_t skip_idx,
    const ggml_tensor * const * protected_tensors,
    size_t n_protected
) {
    for (size_t k = lo; k < hi; ++k) {
        if (k == skip_idx) {
            continue;
        }
        for (const ggml_tensor * out : nodes[k].outputs) {
            for (size_t i = 0; i < n_protected; ++i) {
                if (protected_tensors[i] && htp_tensors_overlap(out, protected_tensors[i])) {
                    return true;
                }
            }
        }
    }
    return false;
}

struct htp_root_use_map {
    htp_ptr_map counts;

    void build(const std::vector<struct htp_opnode> & nodes) {
        counts.init(std::max<size_t>(nodes.size() * 2, 64));
        for (const auto & n : nodes) {
            add_node(n, 1);
        }
    }

    void add_node(const struct htp_opnode & n, int delta) {
        for (const ggml_tensor * in : n.inputs) {
            if (in) {
                counts.add(htp_tensor_root(in), delta);
            }
        }
    }

    int count(const ggml_tensor * root) const {
        return counts.get(root, 0);
    }
};

// Check that fusing producer p into consumer c has no external consumers of targets
// (checked by view lineage to avoid buffer-reuse false positives) and no intervening writes.
static bool htp_post_fuse_is_safe(
    const std::vector<struct htp_opnode> & nodes,
    const htp_root_use_map & root_uses,
    size_t p,
    size_t c,
    const ggml_tensor * const * targets,
    size_t n_targets,
    const ggml_tensor * const * protected_tensors,
    size_t n_protected,
    uint32_t c_skip_input_mask
) {
    for (size_t i = 0; i < n_targets; ++i) {
        if (ggml_is_view(targets[i])) {
            return false;
        }
    }
    for (size_t j = 0; j < nodes[c].inputs.size(); ++j) {
        if ((c_skip_input_mask >> j) & 1u) {
            continue;
        }
        for (size_t i = 0; i < n_targets; ++i) {
            if (htp_tensor_reads_from(nodes[c].inputs[j], targets[i])) {
                return false;
            }
        }
    }
    for (size_t i = 0; i < n_targets; ++i) {
        int local_uses = 0;
        for (const ggml_tensor * in : nodes[p].inputs) {
            if (in && htp_tensor_root(in) == targets[i]) {
                ++local_uses;
            }
        }
        for (const ggml_tensor * in : nodes[c].inputs) {
            if (in && htp_tensor_root(in) == targets[i]) {
                ++local_uses;
            }
        }
        if (root_uses.count(targets[i]) != local_uses) {
            return false;
        }
    }
    return !htp_has_intervening_write(nodes, p + 1, c, nodes.size(), protected_tensors, n_protected);
}

static void htp_fuse_gdn_state(const struct ggml_hexagon_session * sess, std::vector<struct htp_opnode> & nodes, htp_root_use_map & root_uses) {
    for (size_t c = 0; c < nodes.size(); ++c) {
        if (nodes[c].opcode != HTP_OP_GATED_DELTA_NET || nodes[c].inputs.size() != 6 ||
            nodes[c].fused.size() >= HTP_OP_MAX_FUSED) {
            continue;
        }
        const ggml_tensor * v = nodes[c].inputs[2];
        const ggml_tensor * s = nodes[c].inputs[5];

        const ggml_tensor * base_s = s;
        while (base_s->view_src &&
               (base_s->op == GGML_OP_RESHAPE || (base_s->op == GGML_OP_VIEW && base_s->view_offs == 0)) &&
               ggml_is_contiguous(base_s)) {
            base_s = base_s->view_src;
        }
        if (base_s->flags & GGML_TENSOR_FLAG_OUTPUT) continue;

        size_t p = c;
        for (size_t i = 0; i < c; ++i) {
            if (nodes[i].opcode == HTP_OP_GET_ROWS && nodes[i].fused.empty() &&
                nodes[i].outputs.size() == 1 && nodes[i].dst() == base_s) {
                p = i;
                break;
            }
        }
        if (p == c) continue;

        const ggml_tensor * gr_src0 = nodes[p].src0();
        const ggml_tensor * gr_src1 = nodes[p].src1();
        const int64_t n_seqs = v->ne[3];
        if (htp_tensors_overlap(nodes[c].outputs[0], gr_src0) || htp_tensors_overlap(nodes[c].outputs[0], gr_src1)) {
            continue;
        }
        if (nodes[c].outputs.size() > 1 && nodes[c].outputs[1]) {
            const ggml_tensor * dst_cache = nodes[c].outputs[1];
            if (htp_tensors_overlap(dst_cache, gr_src1)) continue;
            if (htp_tensors_overlap(gr_src0, dst_cache)) {
                const uintptr_t src0_ptr = (uintptr_t) htp_tensor_data_ptr(gr_src0);
                const uintptr_t dst_ptr  = (uintptr_t) htp_tensor_data_ptr(dst_cache);
                const bool slot_aligned  = (n_seqs == 1) &&
                                           (dst_cache->type == gr_src0->type) &&
                                           (dst_ptr >= src0_ptr) &&
                                           (gr_src0->nb[1] > 0) &&
                                           ((dst_ptr - src0_ptr) % gr_src0->nb[1] == 0) &&
                                           (dst_cache->ne[2] == 1 || gr_src0->nb[1] == dst_cache->nb[2]);
                if (!slot_aligned) continue;
            }
        }

        const ggml_tensor * targets[]   = { base_s };
        const ggml_tensor * protected_t[] = { gr_src0, gr_src1, base_s };
        if (!htp_post_fuse_is_safe(nodes, root_uses, p, c, targets, 1, protected_t, 3, 1u << 5)) {
            continue;
        }

        htp_opnode cand = nodes[c];
        cand.inputs[5] = gr_src0;
        cand.inputs.push_back(gr_src1);
        cand.fused.insert(cand.fused.begin(), nodes[p].node);
        if (!htp_kparams_solve(sess, cand)) continue;

        root_uses.add_node(nodes[p], -1);
        root_uses.add_node(nodes[c], -1);
        nodes[c] = std::move(cand);
        root_uses.add_node(nodes[c], 1);
        nodes.erase(nodes.begin() + (ptrdiff_t) p);
        --c;
    }
}

static bool htp_unwrap_transpose_01(const ggml_tensor * t, const ggml_tensor ** out_src) {
    if (!t->view_src || t->view_offs != 0) {
        return false;
    }
    if (t->op == GGML_OP_TRANSPOSE) {
        *out_src = t->view_src;
        return true;
    }
    if (t->op == GGML_OP_PERMUTE) {
        if (ggml_get_op_params_i32(t, 0) == 1 &&
            ggml_get_op_params_i32(t, 1) == 0 &&
            ggml_get_op_params_i32(t, 2) == 2 &&
            ggml_get_op_params_i32(t, 3) == 3) {
            *out_src = t->view_src;
            return true;
        }
    }
    return false;
}

static inline bool htp_op_is_collective(htp_op_code opcode) {
    return opcode == HTP_OP_ALLREDUCE ||
           opcode == HTP_OP_ALLREDUCE_ADD ||
           opcode == HTP_OP_FENCE ||
           opcode == HTP_OP_CPY_FENCE;
}

// Check if intervening ops M = (p+1..c-1) \ {skip_q} can be hoisted before ins (< p)
// so producer p, optional cpy q, and consumer c can fuse without memory-alias hazards.
static bool htp_can_hoist_intervening(
    const std::vector<struct htp_opnode> & nodes,
    size_t ins,
    size_t p,
    size_t c,
    size_t skip_q,
    const ggml_tensor * const * cand_inputs,
    size_t n_cand_inputs,
    const ggml_tensor * conv_x,
    const ggml_tensor * cpy_dst
) {
    for (size_t b = ins; b < p; ++b) {
        if (htp_op_is_collective(nodes[b].opcode)) {
            return false;
        }
    }

    auto produced_in_range = [&](const ggml_tensor * t, size_t lo, size_t hi, size_t skip) {
        for (size_t j = lo; j < hi; ++j) {
            if (j == skip) {
                continue;
            }
            for (const ggml_tensor * out : nodes[j].outputs) {
                if (htp_tensor_is_view_of(t, out)) {
                    return true;
                }
            }
        }
        return false;
    };

    for (size_t m = p + 1; m < c; ++m) {
        if (m == skip_q) {
            continue;
        }
        if (htp_op_is_collective(nodes[m].opcode)) {
            return false;
        }

        for (const ggml_tensor * in_m : nodes[m].inputs) {
            if (!in_m) {
                continue;
            }
            if (htp_tensors_overlap(in_m, conv_x) && !produced_in_range(in_m, p + 1, m, skip_q)) {
                return false;
            }
            for (size_t b = ins; b < p; ++b) {
                for (const ggml_tensor * out_b : nodes[b].outputs) {
                    if (!htp_tensors_overlap(in_m, out_b)) {
                        continue;
                    }
                    if (htp_tensor_is_view_of(in_m, out_b) || !produced_in_range(in_m, p + 1, m, skip_q)) {
                        return false;
                    }
                }
            }
        }

        for (const ggml_tensor * out_m : nodes[m].outputs) {
            if (htp_tensors_overlap(out_m, conv_x) || (cpy_dst && htp_tensors_overlap(out_m, cpy_dst))) {
                return false;
            }
            for (size_t i = 0; i < n_cand_inputs; ++i) {
                if (cand_inputs[i] && htp_tensors_overlap(out_m, cand_inputs[i]) &&
                    !produced_in_range(cand_inputs[i], ins, p, nodes.size())) {
                    return false;
                }
            }

            bool waw_with_b = false;
            for (size_t b = ins; b < p; ++b) {
                for (const ggml_tensor * in_b : nodes[b].inputs) {
                    if (!in_b || !htp_tensors_overlap(out_m, in_b)) {
                        continue;
                    }
                    if (htp_tensor_is_view_of(in_b, out_m) || !produced_in_range(in_b, ins, b, nodes.size())) {
                        return false;
                    }
                }
                for (const ggml_tensor * out_b : nodes[b].outputs) {
                    if (htp_tensors_overlap(out_m, out_b)) {
                        waw_with_b = true;
                    }
                }
            }

            // If B overwrites out_m, out_m must be a standalone scratch tensor with no readers outside M.
            if (waw_with_b) {
                if (ggml_is_view(out_m) || (out_m->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                    return false;
                }
                for (size_t k = 0; k < nodes.size(); ++k) {
                    if (k > p && k < c && k != skip_q) {
                        continue;
                    }
                    for (const ggml_tensor * in_k : nodes[k].inputs) {
                        if (htp_tensor_is_view_of(in_k, out_m)) {
                            return false;
                        }
                    }
                }
            }
        }
    }

    return true;
}

static size_t htp_find_hoist_point(
    const std::vector<struct htp_opnode> & nodes,
    size_t p,
    size_t c,
    size_t skip_q,
    const ggml_tensor * const * cand_inputs,
    size_t n_cand_inputs,
    const ggml_tensor * conv_x,
    const ggml_tensor * cpy_dst
) {
    size_t ins = p;
    for (size_t i = 0; i < n_cand_inputs; ++i) {
        if (!htp_has_intervening_write(nodes, p + 1, c, skip_q, &cand_inputs[i], 1)) {
            continue;
        }
        size_t prod = p;
        for (size_t j = p; j > 0; --j) {
            for (const ggml_tensor * out : nodes[j - 1].outputs) {
                if (htp_tensor_is_view_of(cand_inputs[i], out)) {
                    prod = j - 1;
                    break;
                }
            }
            if (prod < p) {
                break;
            }
        }
        if (prod == p) {
            return p;
        }
        if (prod < ins) {
            ins = prod;
        }
    }
    if (ins == p || !htp_can_hoist_intervening(nodes, ins, p, c, skip_q, cand_inputs, n_cand_inputs, conv_x, cpy_dst)) {
        return p;
    }
    return ins;
}

static void htp_apply_concat_ssm_conv(
    std::vector<struct htp_opnode> & nodes,
    htp_opnode && cand,
    size_t p,
    size_t & c,
    bool has_cpy,
    size_t q,
    size_t hoist_ins
) {
    if (hoist_ins < p) {
        if (has_cpy && q > c) {
            nodes.erase(nodes.begin() + (ptrdiff_t) q);
        }
        nodes[c] = std::move(cand);
        std::vector<htp_opnode> hoisted;
        hoisted.reserve(c - p - 1);
        for (size_t k = p + 1; k < c; ++k) {
            if (has_cpy && k == q) {
                continue;
            }
            hoisted.push_back(std::move(nodes[k]));
        }
        nodes.erase(nodes.begin() + (ptrdiff_t) p, nodes.begin() + (ptrdiff_t) c);
        const size_t n_hoisted = hoisted.size();
        nodes.insert(nodes.begin() + (ptrdiff_t) hoist_ins,
                     std::make_move_iterator(hoisted.begin()),
                     std::make_move_iterator(hoisted.end()));
        c = p + n_hoisted;
    } else {
        nodes[c] = std::move(cand);
        if (has_cpy) {
            nodes.erase(nodes.begin() + (ptrdiff_t) q);
            if (q < c) {
                --c;
            }
        }
        nodes.erase(nodes.begin() + (ptrdiff_t) p);
        --c;
    }
}

static void htp_fuse_concat_ssm_conv(const struct ggml_hexagon_session * sess, std::vector<struct htp_opnode> & nodes) {
    for (size_t c = 0; c < nodes.size(); ++c) {
        if (nodes[c].opcode != HTP_OP_SSM_CONV || nodes[c].inputs.size() != 2 ||
            nodes[c].fused.size() >= HTP_OP_MAX_FUSED) {
            continue;
        }

        const ggml_tensor * conv_x      = nodes[c].src0();
        const ggml_tensor * conv_weight = nodes[c].src1();
        const ggml_tensor * conv_dst    = nodes[c].dst();
        if (conv_x->flags & GGML_TENSOR_FLAG_OUTPUT) {
            continue;
        }

        size_t p = c;
        for (size_t i = 0; i < c; ++i) {
            if (nodes[i].opcode == HTP_OP_CONCAT && nodes[i].fused.empty() &&
                nodes[i].dst() == conv_x && ggml_get_op_params_i32(nodes[i].node, 0) == 0) {
                p = i;
                break;
            }
        }
        if (p == c) {
            continue;
        }

        const ggml_tensor * cat_state = nodes[p].src0();
        const ggml_tensor * cat_xT    = nodes[p].src1();
        const ggml_tensor * cat_x     = nullptr;
        if (!htp_unwrap_transpose_01(cat_xT, &cat_x)) {
            continue;
        }

        const int64_t d_conv  = conv_weight->ne[0];
        const int64_t d_inner = conv_weight->ne[1];
        const int64_t n_t     = conv_dst->ne[1];
        const int64_t n_s     = conv_dst->ne[2];
        const int64_t S       = d_conv - 1;

        size_t q       = nodes.size();
        size_t n_other = 0;
        for (size_t k = 0; k < nodes.size(); ++k) {
            if (k == p || k == c) {
                continue;
            }
            for (const ggml_tensor * in : nodes[k].inputs) {
                if (htp_tensor_is_view_of(in, conv_x)) {
                    q = k;
                    ++n_other;
                    break;
                }
            }
        }
        if (n_other > 1) {
            continue;
        }

        const bool has_cpy = (n_other == 1);
        const ggml_tensor * cpy_dst = nullptr;
        if (has_cpy) {
            if (q <= p || nodes[q].opcode != HTP_OP_CPY || !nodes[q].fused.empty() ||
                (nodes[q].node->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                nodes[c].fused.size() + 2 > HTP_OP_MAX_FUSED) {
                continue;
            }
            const ggml_tensor * cpy_src = nodes[q].src0();
            cpy_dst = nodes[q].dst();
            const size_t conv_x_es = ggml_type_size(conv_x->type);
            if (cpy_src->op != GGML_OP_VIEW ||
                !htp_same_tensor_data(cpy_src->view_src, conv_x) ||
                cpy_src->ne[0] != S || cpy_src->ne[1] != d_inner || cpy_src->ne[2] != n_s || cpy_src->ne[3] != 1 ||
                cpy_src->nb[0] != conv_x_es || cpy_src->nb[1] != conv_x->nb[1] ||
                (n_s > 1 && cpy_src->nb[2] != conv_x->nb[2]) ||
                cpy_src->view_offs != (size_t) n_t * conv_x_es) {
                continue;
            }
        }

        const bool inplace_x_dst = htp_same_tensor_data(conv_dst, cat_x) &&
                                   conv_dst->type == cat_x->type &&
                                   ggml_are_same_shape(conv_dst, cat_x) &&
                                   ggml_are_same_stride(conv_dst, cat_x);
        if (htp_tensors_overlap(conv_dst, cat_state) ||
            (htp_tensors_overlap(conv_dst, cat_x) && !inplace_x_dst) ||
            htp_tensors_overlap(conv_dst, conv_weight)) {
            continue;
        }
        if (has_cpy) {
            if (htp_tensors_overlap(conv_dst, cpy_dst) ||
                htp_tensors_overlap(cpy_dst, cat_x) ||
                htp_tensors_overlap(cpy_dst, conv_weight)) {
                continue;
            }
            if (htp_tensors_overlap(cpy_dst, cat_state)) {
                const bool inplace_state = (n_s == 1) &&
                                           htp_same_tensor_data(cpy_dst, cat_state) &&
                                           cpy_dst->type == cat_state->type;
                if (!inplace_state) {
                    continue;
                }
            }
        }

        const ggml_tensor * protected_t[] = { cat_state, cat_x, conv_x, conv_weight, has_cpy ? cpy_dst : nullptr };
        const size_t skip_q = has_cpy ? q : nodes.size();
        size_t hoist_ins = p;
        if (htp_has_intervening_write(nodes, p + 1, c, skip_q, protected_t, 5)) {
            const ggml_tensor * cand_inputs[] = { cat_state, cat_x, conv_weight };
            hoist_ins = htp_find_hoist_point(nodes, p, c, skip_q, cand_inputs, 3, conv_x, has_cpy ? cpy_dst : nullptr);
            if (hoist_ins == p) {
                continue;
            }
        }

        bool safe = true;
        if (has_cpy) {
            const size_t lo = (q < c) ? (q + 1) : (c + 1);
            const size_t hi = (q < c) ? c       : q;
            for (size_t k = lo; k < hi && safe; ++k) {
                for (const ggml_tensor * in : nodes[k].inputs) {
                    if (htp_tensor_reads_from(in, cpy_dst)) {
                        safe = false;
                        break;
                    }
                }
                for (const ggml_tensor * out : nodes[k].outputs) {
                    if (htp_tensors_overlap(out, cpy_dst) || (q > c && htp_tensors_overlap(out, conv_x))) {
                        safe = false;
                        break;
                    }
                }
            }
        }
        if (!safe) {
            continue;
        }

        htp_opnode cand = nodes[c];
        cand.inputs = { cat_state, conv_weight, cat_x };
        if (has_cpy) {
            cand.outputs = { conv_dst, cpy_dst };
            cand.fused.insert(cand.fused.begin(), nodes[q].node);
        }
        cand.fused.insert(cand.fused.begin(), nodes[p].node);
        if (!htp_kparams_solve(sess, cand)) {
            continue;
        }

        htp_apply_concat_ssm_conv(nodes, std::move(cand), p, c, has_cpy, q, hoist_ins);
    }
}

static void htp_fuse_mul_mat_nx_glu(const struct ggml_hexagon_session * sess, std::vector<struct htp_opnode> & nodes, htp_root_use_map & root_uses) {
    for (size_t c = 0; c < nodes.size(); ++c) {
        if (!htp_is_fuseable_mmnx_glu_op(nodes[c].opcode)) {
            continue;
        }

        const ggml_tensor * s0 = nodes[c].src0();
        const ggml_tensor * s1 = nodes[c].src1();

        size_t p = c;
        for (size_t i = c; i > 0; --i) {
            const size_t idx = i - 1;
            if (nodes[idx].opcode != HTP_OP_MUL_MAT_NX || nodes[idx].outputs.size() != 2) {
                continue;
            }
            const ggml_tensor * o0 = nodes[idx].outputs[0];
            const ggml_tensor * o1 = nodes[idx].outputs[1];
            if ((htp_same_tensor_data(s0, o0) && htp_same_tensor_data(s1, o1)) ||
                (htp_same_tensor_data(s0, o1) && htp_same_tensor_data(s1, o0))) {
                p = idx;
                break;
            }
        }
        if (p == c) {
            continue;
        }

        const ggml_tensor * w0  = nodes[p].inputs[0];
        const ggml_tensor * w1  = nodes[p].inputs[1];
        const ggml_tensor * act = nodes[p].inputs[2];
        const ggml_tensor * sc0 = (nodes[p].inputs.size() == 5) ? nodes[p].inputs[3] : nullptr;
        const ggml_tensor * sc1 = (nodes[p].inputs.size() == 5) ? nodes[p].inputs[4] : nullptr;
        const ggml_tensor * o0  = nodes[p].outputs[0];
        const ggml_tensor * o1  = nodes[p].outputs[1];

        const ggml_tensor * targets[]     = { o0, o1 };
        const ggml_tensor * protected_t[] = { w0, w1, act, sc0, sc1, o0, o1 };
        if (!htp_post_fuse_is_safe(nodes, root_uses, p, c, targets, 2, protected_t, 7, (1u << 0) | (1u << 1))) {
            continue;
        }

        htp_opnode cand = nodes[p];
        if (!fuse_mul_mat_nx_glu(sess, cand, nodes[c])) {
            continue;
        }

        root_uses.add_node(nodes[p], -1);
        root_uses.add_node(nodes[c], -1);
        nodes[c] = std::move(cand);
        root_uses.add_node(nodes[c], 1);
        nodes.erase(nodes.begin() + (ptrdiff_t) p);
        --c;
    }
}

static bool htp_is_fuseable_rms_norm_glu_op(uint32_t op) {
    return op == HTP_OP_GLU_SWIGLU || op == HTP_OP_GLU_SIGMOID ||
           op == HTP_OP_GLU_GEGLU  || op == HTP_OP_GLU_GEGLU_QUICK || op == HTP_OP_GLU_REGLU;
}

static int htp_graph_tensor_uses(const htp_ptr_map & graph_uses, const ggml_tensor * t) {
    return graph_uses.get(t, 0);
}

static int htp_opnode_tensor_uses(const struct htp_opnode & node, const ggml_tensor * t) {
    int uses = 0;
    auto count_in = [&](const ggml_tensor * n) {
        if (!n) return;
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (n->src[j] == t) {
                ++uses;
            }
        }
    };
    count_in(node.node);
    for (const ggml_tensor * f : node.fused) {
        count_in(f);
    }
    return uses;
}

static void htp_fuse_rms_norm_mul_mm(
    const struct ggml_hexagon_session * sess,
    const htp_ptr_map & graph_uses,
    std::vector<struct htp_opnode> & nodes,
    htp_root_use_map & root_uses
) {
    for (size_t c = 0; c < nodes.size(); ++c) {
        const htp_op_code op = nodes[c].opcode;
        if (op != HTP_OP_MUL_MAT && op != HTP_OP_MUL_MAT_ADD &&
            op != HTP_OP_MUL_MAT_NX && op != HTP_OP_MUL_MAT_NX_GLU) {
            continue;
        }
        const auto * cur_kp = nodes[c].kparams<htp_mm_kernel_params>();
        if (cur_kp->norm_w_idx != 0 || cur_kp->norm_glu_op != 0 ||
            nodes[c].inputs.size() >= HTP_OP_MAX_INPUTS) {
            continue;
        }

        const size_t act_idx = htp_mm_act_idx(nodes[c]);
        const ggml_tensor * act = nodes[c].inputs[act_idx];
        if (act->flags & GGML_TENSOR_FLAG_OUTPUT) {
            continue;
        }

        // Unwrap contiguous zero-offset reshape views (e.g. GDN [head_dim, n_heads, T] -> [K, T])
        const ggml_tensor * act_base = act;
        while (act_base->view_src && act_base->view_offs == 0 &&
               ggml_is_contiguous(act_base) &&
               ggml_nelements(act_base) == ggml_nelements(act_base->view_src)) {
            if (act_base->flags & GGML_TENSOR_FLAG_OUTPUT) {
                act_base = nullptr;
                break;
            }
            act_base = act_base->view_src;
        }
        if (!act_base || (act_base->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }

        size_t p = c;
        for (size_t i = c; i > 0; --i) {
            const size_t idx = i - 1;
            if (nodes[idx].opcode == HTP_OP_RMS_NORM_MUL && nodes[idx].outputs[0] == act) {
                p = idx;
                break;
            }
            if (nodes[idx].opcode == HTP_OP_RMS_NORM_MUL_GLU && nodes[idx].outputs[0] == act_base) {
                p = idx;
                break;
            }
        }
        if (p == c) {
            continue;
        }
        if (nodes[c].fused.size() + 1 + nodes[p].fused.size() > HTP_OP_MAX_FUSED) {
            continue;
        }

        const bool is_glu = (nodes[p].opcode == HTP_OP_RMS_NORM_MUL_GLU);
        if (is_glu) {
            if (nodes[c].inputs.size() + 2 > HTP_OP_MAX_INPUTS ||
                nodes[p].inputs.size() != 3) {
                continue;
            }
        }

        float norm_eps   = 0.0f;
        float norm_scale = 0.0f;
        memcpy(&norm_eps,   &nodes[p].params[0], sizeof(float));
        memcpy(&norm_scale, &nodes[p].params[1], sizeof(float));
        if (norm_scale != 0.0f) {
            continue;
        }

        const ggml_tensor * norm_x    = nodes[p].inputs[0];
        const ggml_tensor * norm_w    = nodes[p].inputs[1];
        const ggml_tensor * norm_gate = is_glu ? nodes[p].inputs[2] : nullptr;
        const ggml_tensor * norm_out  = nodes[p].outputs[0];
        if (!ggml_is_vector(norm_w) || (norm_w->type != GGML_TYPE_F32 && norm_w->type != GGML_TYPE_F16)) {
            continue;
        }

        // Verify no graph-level view/reshape outside nodes[c] reads norm_out or its unwrapped chain.
        if (htp_graph_tensor_uses(graph_uses, act) != htp_opnode_tensor_uses(nodes[c], act)) {
            continue;
        }
        bool chain_exclusive = true;
        for (const ggml_tensor * cur_v = act; cur_v != norm_out; cur_v = cur_v->view_src) {
            if (!cur_v->view_src || htp_graph_tensor_uses(graph_uses, cur_v->view_src) != 1) {
                chain_exclusive = false;
                break;
            }
        }
        if (!chain_exclusive) {
            continue;
        }

        uint8_t norm_glu_op = 0;
        if (is_glu) {
            const uint32_t gop = nodes[p].kparams<htp_unary_kernel_params>()->glu_op;
            if (!htp_is_fuseable_rms_norm_glu_op(gop)) {
                continue;
            }
            norm_glu_op = (uint8_t) gop;

            if ((norm_x->type != GGML_TYPE_F16 && norm_x->type != GGML_TYPE_F32) ||
                (norm_gate->type != GGML_TYPE_F16 && norm_gate->type != GGML_TYPE_F32)) {
                continue;
            }
            if (norm_w->ne[0] != norm_x->ne[0] || norm_gate->ne[0] != norm_x->ne[0] ||
                ggml_nelements(norm_x) != ggml_nelements(act) ||
                ggml_nelements(norm_gate) != ggml_nelements(act)) {
                continue;
            }

            const int64_t k_valid = act->ne[0];
            const int64_t gsize   = norm_w->ne[0];
            if (gsize <= 0 || (k_valid % 64) != 0 || (k_valid % gsize) != 0) {
                continue;
            }
            if (gsize != k_valid && (gsize % 64) != 0) {
                continue;
            }

            if (act != norm_out) {
                if (act->ne[2] != 1 || act->ne[3] != 1 ||
                    !ggml_is_contiguous(norm_x) || !ggml_is_contiguous(norm_gate)) {
                    continue;
                }
            } else {
                if (!ggml_is_contiguous_rows(norm_x) || !ggml_is_contiguous_rows(norm_gate) ||
                    norm_gate->ne[1] != norm_x->ne[1] ||
                    norm_gate->ne[2] != norm_x->ne[2] ||
                    norm_gate->ne[3] != norm_x->ne[3]) {
                    continue;
                }
            }
        }

        bool out_overlap = false;
        for (const ggml_tensor * out : nodes[c].outputs) {
            if (htp_tensors_overlap(out, norm_x) || htp_tensors_overlap(out, norm_w) ||
                (norm_gate && htp_tensors_overlap(out, norm_gate))) {
                out_overlap = true;
                break;
            }
        }
        if (out_overlap) {
            continue;
        }

        const ggml_tensor * targets[]     = { norm_out };
        const ggml_tensor * protected_t[] = { norm_x, norm_w, norm_out, norm_gate };
        if (!htp_post_fuse_is_safe(nodes, root_uses, p, c, targets, 1, protected_t, is_glu ? 4 : 3, 1u << act_idx)) {
            continue;
        }

        htp_opnode cand = nodes[c];
        auto make_2d_view = [&](const ggml_tensor * src) -> const ggml_tensor * {
            ggml_tensor v = *src;
            if (!v.view_src) {
                v.view_src  = const_cast<ggml_tensor *>(src);
                v.view_offs = 0;
            }
            for (int d = 0; d < GGML_MAX_DIMS; ++d) {
                v.ne[d] = act->ne[d];
            }
            v.nb[0] = ggml_type_size(src->type);
            for (int d = 1; d < GGML_MAX_DIMS; ++d) {
                v.nb[d] = v.nb[d - 1] * v.ne[d - 1];
            }
            return cand.add_dummy(v);
        };

        const ggml_tensor * norm_x_in    = (is_glu && act != norm_out) ? make_2d_view(norm_x) : norm_x;
        const ggml_tensor * norm_gate_in = (is_glu && act != norm_out) ? make_2d_view(norm_gate) : norm_gate;

        const uint8_t norm_w_idx = (uint8_t) cand.inputs.size();
        cand.inputs[act_idx] = norm_x_in;
        cand.inputs.push_back(norm_w);
        if (is_glu) {
            cand.inputs.push_back(norm_gate_in);
        }
        cand.fused.push_back(nodes[p].node);
        for (const ggml_tensor * f : nodes[p].fused) {
            cand.fused.push_back(f);
        }
        auto * cand_kp       = cand.kparams<htp_mm_kernel_params>();
        cand_kp->norm_eps    = norm_eps;
        cand_kp->norm_w_idx  = norm_w_idx;
        cand_kp->norm_glu_op = norm_glu_op;
        if (!htp_kparams_solve(sess, cand)) {
            continue;
        }

        root_uses.add_node(nodes[p], -1);
        root_uses.add_node(nodes[c], -1);
        nodes[c] = std::move(cand);
        root_uses.add_node(nodes[c], 1);
        nodes.erase(nodes.begin() + (ptrdiff_t) p);
        --c;
    }
}

static uint32_t htp_unary_to_rms_norm_glu_op(uint32_t op) {
    switch (op) {
        case HTP_OP_UNARY_SILU:       return HTP_OP_GLU_SWIGLU;
        case HTP_OP_UNARY_SIGMOID:    return HTP_OP_GLU_SIGMOID;
        case HTP_OP_UNARY_GELU:       return HTP_OP_GLU_GEGLU;
        case HTP_OP_UNARY_GELU_QUICK: return HTP_OP_GLU_GEGLU_QUICK;
        case HTP_OP_UNARY_RELU:       return HTP_OP_GLU_REGLU;
        default:                      return HTP_OP_INVALID;
    }
}

static void htp_fuse_rms_norm_mul_glu(const struct ggml_hexagon_session * sess, std::vector<struct htp_opnode> & nodes, htp_root_use_map & root_uses) {
    for (size_t c = 0; c < nodes.size(); ++c) {
        if (htp_is_fuseable_rms_norm_glu_op(nodes[c].opcode) && nodes[c].inputs.size() == 2) {
            const ggml_tensor * z        = nodes[c].inputs[0];
            const ggml_tensor * norm_out = nodes[c].inputs[1];
            const ggml_tensor * dst      = nodes[c].outputs[0];
            if (!ggml_hexagon_tensor_is_fuseable(norm_out) || (norm_out->flags & GGML_TENSOR_FLAG_OUTPUT)) {
                continue;
            }

            size_t p = c;
            for (size_t i = c; i > 0; --i) {
                const size_t idx = i - 1;
                if (nodes[idx].opcode == HTP_OP_RMS_NORM_MUL && nodes[idx].outputs[0] == norm_out) {
                    p = idx;
                    break;
                }
            }
            if (p == c) {
                continue;
            }
            if (nodes[p].fused.size() + 1 + nodes[c].fused.size() > HTP_OP_MAX_FUSED) {
                continue;
            }

            const ggml_tensor * src0 = nodes[p].inputs[0];
            const ggml_tensor * src1 = nodes[p].inputs[1];
            if (htp_inputs_overlap_unsafe(nodes[p], dst, z) || htp_tensors_overlap(dst, src1)) {
                continue;
            }

            const ggml_tensor * targets[]     = { norm_out };
            const ggml_tensor * protected_t[] = { src0, src1, norm_out };
            if (!htp_post_fuse_is_safe(nodes, root_uses, p, c, targets, 1, protected_t, 3, 1u << 1)) {
                continue;
            }

            htp_opnode cand = nodes[p];
            cand.opcode     = HTP_OP_RMS_NORM_MUL_GLU;
            cand.inputs.push_back(z);
            cand.outputs[0] = dst;
            cand.fused.push_back(nodes[c].node);
            for (const ggml_tensor * f : nodes[c].fused) {
                cand.fused.push_back(f);
            }
            cand.kparams<htp_unary_kernel_params>()->glu_op = nodes[c].opcode;
            if (!htp_kparams_solve(sess, cand)) {
                continue;
            }

            root_uses.add_node(nodes[p], -1);
            root_uses.add_node(nodes[c], -1);
            nodes[c] = std::move(cand);
            root_uses.add_node(nodes[c], 1);
            nodes.erase(nodes.begin() + (ptrdiff_t) p);
            --c;
            continue;
        }

        // Also match unfused RMS_NORM_MUL + UNARY + MUL (e.g. when strided z prevented standalone GLU fusion).
        if (nodes[c].opcode != HTP_OP_MUL || nodes[c].inputs.size() != 2) {
            continue;
        }

        size_t   p        = c;
        size_t   u        = c;
        uint32_t norm_idx = 0;
        uint32_t act_idx  = 0;
        uint32_t glu_op   = HTP_OP_INVALID;

        for (uint32_t side = 0; side < 2; ++side) {
            const ggml_tensor * t_norm = nodes[c].inputs[side];
            const ggml_tensor * t_act  = nodes[c].inputs[1 - side];
            if (!ggml_hexagon_tensor_is_fuseable(t_norm) || (t_norm->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                !ggml_hexagon_tensor_is_fuseable(t_act)  || (t_act->flags  & GGML_TENSOR_FLAG_OUTPUT)) {
                continue;
            }
            size_t   cand_p = c;
            size_t   cand_u = c;
            uint32_t cand_g = HTP_OP_INVALID;
            for (size_t i = c; i > 0; --i) {
                const size_t idx = i - 1;
                if (cand_p == c && nodes[idx].opcode == HTP_OP_RMS_NORM_MUL && nodes[idx].outputs[0] == t_norm) {
                    cand_p = idx;
                }
                if (cand_u == c && nodes[idx].inputs.size() == 1 && nodes[idx].outputs[0] == t_act) {
                    const uint32_t g = htp_unary_to_rms_norm_glu_op(nodes[idx].opcode);
                    if (g != HTP_OP_INVALID && !(nodes[idx].kparams<htp_unary_kernel_params>()->flags & HTP_UNARY_FLAG_SCALE_BIAS)) {
                        cand_u = idx;
                        cand_g = g;
                    }
                }
                if (cand_p != c && cand_u != c) {
                    break;
                }
            }
            if (cand_p != c && cand_u != c) {
                p        = cand_p;
                u        = cand_u;
                norm_idx = side;
                act_idx  = 1 - side;
                glu_op   = cand_g;
                break;
            }
        }
        if (p == c || u == c) {
            continue;
        }
        if (nodes[p].fused.size() + 1 + nodes[u].fused.size() + 1 + nodes[c].fused.size() > HTP_OP_MAX_FUSED) {
            continue;
        }

        const ggml_tensor * src0     = nodes[p].inputs[0];
        const ggml_tensor * src1     = nodes[p].inputs[1];
        const ggml_tensor * norm_out = nodes[p].outputs[0];
        const ggml_tensor * z        = nodes[u].inputs[0];
        const ggml_tensor * act_out  = nodes[u].outputs[0];
        const ggml_tensor * dst      = nodes[c].outputs[0];
        if (htp_inputs_overlap_unsafe(nodes[p], dst, z) || htp_tensors_overlap(dst, src1)) {
            continue;
        }

        const ggml_tensor * targets_p[]   = { norm_out };
        const ggml_tensor * protected_p[] = { src0, src1, norm_out };
        if (!htp_post_fuse_is_safe(nodes, root_uses, p, c, targets_p, 1, protected_p, 3, 1u << norm_idx)) {
            continue;
        }
        const ggml_tensor * targets_u[]   = { act_out };
        const ggml_tensor * protected_u[] = { z, act_out };
        if (!htp_post_fuse_is_safe(nodes, root_uses, u, c, targets_u, 1, protected_u, 2, 1u << act_idx)) {
            continue;
        }

        htp_opnode cand = nodes[p];
        cand.opcode     = HTP_OP_RMS_NORM_MUL_GLU;
        cand.inputs.push_back(z);
        cand.outputs[0] = dst;
        cand.fused.push_back(nodes[u].node);
        for (const ggml_tensor * f : nodes[u].fused) {
            cand.fused.push_back(f);
        }
        cand.fused.push_back(nodes[c].node);
        for (const ggml_tensor * f : nodes[c].fused) {
            cand.fused.push_back(f);
        }
        cand.kparams<htp_unary_kernel_params>()->glu_op = glu_op;
        if (!htp_kparams_solve(sess, cand)) {
            continue;
        }

        root_uses.add_node(nodes[p], -1);
        root_uses.add_node(nodes[u], -1);
        root_uses.add_node(nodes[c], -1);
        nodes[c] = std::move(cand);
        root_uses.add_node(nodes[c], 1);
        const size_t hi = p > u ? p : u;
        const size_t lo = p > u ? u : p;
        nodes.erase(nodes.begin() + (ptrdiff_t) hi);
        nodes.erase(nodes.begin() + (ptrdiff_t) lo);
        c -= 2;
    }
}

static bool htp_ssm_conv_match_l2_view(
        const ggml_tensor * src,
        const ggml_tensor * dst,
        const ggml_tensor * conv_dst,
        uint32_t            d_inner,
        uint32_t            n_t,
        uint32_t            n_s,
        size_t              expected_view_offs,
        uint32_t            expected_head_dim) {
    if (src->op != GGML_OP_VIEW || src->view_src != conv_dst) {
        return false;
    }
    const size_t es = ggml_type_size(conv_dst->type);
    if (src->type != conv_dst->type || dst->type != conv_dst->type) {
        return false;
    }
    const int64_t hd = src->ne[0];
    if (hd < 64 || hd > (int64_t) d_inner || (hd % 64) != 0 || (d_inner % (uint32_t) hd) != 0) {
        return false;
    }
    if (expected_head_dim != 0 && (uint32_t) hd != expected_head_dim) {
        return false;
    }
    if (src->ne[1] <= 0 || src->ne[2] != n_t || src->ne[3] != n_s) {
        return false;
    }
    if (src->nb[0] != es || src->nb[1] != (size_t) hd * es ||
        (n_t > 1 && src->nb[2] != conv_dst->nb[1]) ||
        (n_s > 1 && src->nb[3] != conv_dst->nb[2])) {
        return false;
    }
    if (src->view_offs != expected_view_offs) {
        return false;
    }
    return ggml_are_same_shape(src, dst) && ggml_is_contiguous(dst);
}

static bool htp_ssm_conv_view_in_v_range(
        const ggml_tensor * v,
        const ggml_tensor * conv_dst,
        size_t              k_end_bytes,
        uint32_t            n_t,
        uint32_t            n_s) {
    if (v->op != GGML_OP_VIEW || v->view_src != conv_dst || v->type != conv_dst->type) {
        return false;
    }
    const size_t es = ggml_type_size(conv_dst->type);
    if (v->view_offs < k_end_bytes || v->nb[0] < es) {
        return false;
    }
    size_t intra_span = 0;
    for (int d = 0; d < GGML_MAX_DIMS; ++d) {
        if (v->ne[d] <= 1) {
            continue;
        }
        if (v->nb[d] < conv_dst->nb[1]) {
            intra_span += (size_t) (v->ne[d] - 1) * v->nb[d];
        } else if (n_t > 1 && v->nb[d] == conv_dst->nb[1]) {
            if (v->ne[d] > n_t) {
                return false;
            }
        } else if (n_s > 1 && v->nb[d] == conv_dst->nb[2]) {
            if (v->ne[d] > n_s) {
                return false;
            }
        } else {
            return false;
        }
    }
    return v->view_offs + intra_span + es <= conv_dst->nb[1];
}

static bool htp_opnode_owns_tensor(const htp_opnode & node, const ggml_tensor * t) {
    if (node.node == t) {
        return true;
    }
    for (const ggml_tensor * f : node.fused) {
        if (f == t) {
            return true;
        }
    }
    return false;
}

static void htp_fuse_ssm_conv_l2_norm(
        const struct ggml_hexagon_session * sess,
        const struct ggml_cgraph *          graph,
        const htp_ptr_map &                 graph_uses,
        std::vector<struct htp_opnode> &    nodes) {
    for (size_t p = 0; p < nodes.size(); ++p) {
        if (nodes[p].opcode != HTP_OP_SSM_CONV || nodes[p].inputs.size() != 3 ||
            nodes[p].outputs.empty() || nodes[p].outputs.size() + 2 > HTP_OP_MAX_OUTPUTS) {
            continue;
        }
        const auto * kp = nodes[p].kparams<htp_ssm_conv_kernel_params>();
        if (!(kp->flags & HTP_SSM_CONV_FLAG_TOKEN_MAJOR) || (kp->flags & HTP_SSM_CONV_FLAG_L2_NORM)) {
            continue;
        }

        const ggml_tensor * conv_dst = nodes[p].outputs[0];
        if (conv_dst->flags & GGML_TENSOR_FLAG_OUTPUT) {
            continue;
        }

        const uint32_t d_inner = kp->d_inner;
        const uint32_t n_t     = kp->n_t;
        const uint32_t n_s     = kp->n_s;
        const size_t   es      = ggml_type_size(conv_dst->type);

        const size_t npos     = nodes.size();
        size_t       q_idx    = npos;
        size_t       k_idx    = npos;
        uint32_t     head_dim = 0;
        uint32_t     q_end    = 0;
        uint32_t     k_end    = 0;

        // Match Q (view_offs == 0) and K (view_offs == q_end * es) independently of graph order
        for (size_t i = p + 1; i < nodes.size(); ++i) {
            if (nodes[i].opcode != HTP_OP_RMS_NORM || nodes[i].inputs.size() != 1 || nodes[i].outputs.size() != 1) {
                continue;
            }
            const ggml_tensor * src = nodes[i].src0();
            const ggml_tensor * dst = nodes[i].dst();
            if (htp_ssm_conv_match_l2_view(src, dst, conv_dst, d_inner, n_t, n_s, 0, 0)) {
                const uint64_t hd64   = (uint64_t) src->ne[0];
                const uint64_t qend64 = (uint64_t) src->ne[1] * hd64;
                if (qend64 == 0 || qend64 > d_inner) {
                    continue;
                }
                q_idx    = i;
                head_dim = (uint32_t) hd64;
                q_end    = (uint32_t) qend64;
                break;
            }
        }
        if (q_idx == npos) {
            continue;
        }
        for (size_t i = p + 1; i < nodes.size(); ++i) {
            if (i == q_idx || nodes[i].opcode != HTP_OP_RMS_NORM ||
                nodes[i].inputs.size() != 1 || nodes[i].outputs.size() != 1) {
                continue;
            }
            const ggml_tensor * src = nodes[i].src0();
            const ggml_tensor * dst = nodes[i].dst();
            if (htp_ssm_conv_match_l2_view(src, dst, conv_dst, d_inner, n_t, n_s, (size_t) q_end * es, head_dim)) {
                const uint64_t kend64 = (uint64_t) q_end + (uint64_t) src->ne[1] * (uint64_t) head_dim;
                if (kend64 > d_inner) {
                    continue;
                }
                k_idx = i;
                k_end = (uint32_t) kend64;
                break;
            }
        }
        if (k_idx == npos) {
            continue;
        }

        const size_t add_fused = 1 + nodes[q_idx].fused.size() + 1 + nodes[k_idx].fused.size();
        if (nodes[p].fused.size() + add_fused > HTP_OP_MAX_FUSED) {
            continue;
        }

        float q_eps   = 0.0f;
        float q_scale = 0.0f;
        float k_eps   = 0.0f;
        float k_scale = 0.0f;
        memcpy(&q_eps,   &nodes[q_idx].params[0], sizeof(float));
        memcpy(&q_scale, &nodes[q_idx].params[1], sizeof(float));
        memcpy(&k_eps,   &nodes[k_idx].params[0], sizeof(float));
        memcpy(&k_scale, &nodes[k_idx].params[1], sizeof(float));
        if (q_eps != k_eps) {
            continue;
        }
        if (q_scale == 0.0f) {
            q_scale = 1.0f;
        }
        if (k_scale == 0.0f) {
            k_scale = 1.0f;
        }

        const ggml_tensor * q_view = nodes[q_idx].src0();
        const ggml_tensor * k_view = nodes[k_idx].src0();
        const ggml_tensor * q_dst  = nodes[q_idx].dst();
        const ggml_tensor * k_dst  = nodes[k_idx].dst();
        if ((q_view->flags & GGML_TENSOR_FLAG_OUTPUT) || (k_view->flags & GGML_TENSOR_FLAG_OUTPUT)) {
            continue;
        }
        if (htp_graph_tensor_uses(graph_uses, q_view) != 1 || htp_graph_tensor_uses(graph_uses, k_view) != 1) {
            continue;
        }
        if (htp_tensors_overlap(q_dst, k_dst)) {
            continue;
        }

        bool overlap = false;
        for (const ggml_tensor * in : nodes[p].inputs) {
            if (htp_tensors_overlap(q_dst, in) || htp_tensors_overlap(k_dst, in)) {
                overlap = true;
                break;
            }
        }
        for (const ggml_tensor * out : nodes[p].outputs) {
            if (htp_tensors_overlap(q_dst, out) || htp_tensors_overlap(k_dst, out)) {
                overlap = true;
                break;
            }
        }
        if (overlap) {
            continue;
        }

        // Graph-level check: every other user of conv_dst must be a view strictly in [k_end, d_inner)
        const size_t k_end_bytes = (size_t) k_end * es;
        bool safe = true;
        for (int gi = 0; gi < graph->n_nodes && safe; ++gi) {
            const ggml_tensor * gn = graph->nodes[gi];
            if (gn == q_view || gn == k_view ||
                htp_opnode_owns_tensor(nodes[p], gn) ||
                htp_opnode_owns_tensor(nodes[q_idx], gn) ||
                htp_opnode_owns_tensor(nodes[k_idx], gn)) {
                continue;
            }
            if (gn->view_src == conv_dst) {
                if (!htp_ssm_conv_view_in_v_range(gn, conv_dst, k_end_bytes, n_t, n_s)) {
                    safe = false;
                }
                continue;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                const ggml_tensor * s = gn->src[j];
                if (s == conv_dst) {
                    safe = false;
                    break;
                }
            }
        }
        if (!safe) {
            continue;
        }

        // Check intervening HTP nodes for aliasing with conv_dst, q_dst, k_dst
        const size_t max_idx = (q_idx > k_idx) ? q_idx : k_idx;
        for (size_t m = 0; m < nodes.size() && safe; ++m) {
            if (m == p || m == q_idx || m == k_idx) {
                continue;
            }
            for (const ggml_tensor * in : nodes[m].inputs) {
                if (htp_tensor_is_view_of(in, conv_dst)) {
                    const ggml_tensor * base = in;
                    while (base->view_src && base->view_src != conv_dst) {
                        base = base->view_src;
                    }
                    if (!htp_ssm_conv_view_in_v_range(base, conv_dst, k_end_bytes, n_t, n_s)) {
                        safe = false;
                        break;
                    }
                }
                if (m > p && m < q_idx && htp_tensors_overlap(in, q_dst)) {
                    safe = false;
                    break;
                }
                if (m > p && m < k_idx && htp_tensors_overlap(in, k_dst)) {
                    safe = false;
                    break;
                }
            }
            if (!safe || m <= p || m >= max_idx) {
                continue;
            }
            for (const ggml_tensor * out : nodes[m].outputs) {
                if (htp_tensors_overlap(out, conv_dst) ||
                    (m < q_idx && htp_tensors_overlap(out, q_dst)) ||
                    (m < k_idx && htp_tensors_overlap(out, k_dst))) {
                    safe = false;
                    break;
                }
            }
        }
        if (!safe) {
            continue;
        }

        htp_opnode cand = nodes[p];
        cand.outputs.push_back(q_dst);
        cand.outputs.push_back(k_dst);
        cand.fused.push_back(nodes[q_idx].node);
        for (const ggml_tensor * f : nodes[q_idx].fused) {
            cand.fused.push_back(f);
        }
        cand.fused.push_back(nodes[k_idx].node);
        for (const ggml_tensor * f : nodes[k_idx].fused) {
            cand.fused.push_back(f);
        }

        auto * ckp      = cand.kparams<htp_ssm_conv_kernel_params>();
        ckp->flags     |= HTP_SSM_CONV_FLAG_L2_NORM;
        ckp->l2_rms_eps = q_eps;
        ckp->l2_q_scale = q_scale;
        ckp->l2_k_scale = k_scale;

        if (!htp_kparams_solve(sess, cand)) {
            continue;
        }

        nodes[p] = std::move(cand);
        const size_t hi = (q_idx > k_idx) ? q_idx : k_idx;
        const size_t lo = (q_idx > k_idx) ? k_idx : q_idx;
        nodes.erase(nodes.begin() + (ptrdiff_t) hi);
        nodes.erase(nodes.begin() + (ptrdiff_t) lo);
    }
}

void htp_fusion_optimize_nodes(const struct ggml_hexagon_session * sess, const struct ggml_cgraph * graph, std::vector<struct htp_opnode> & nodes) {
    htp_ptr_map graph_uses;
    if (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_MM) || htp_fusion_enabled(HTP_FUSE_SSM_CONV_L2_NORM)) {
        graph_uses.init(std::max<size_t>((size_t) graph->n_nodes * 2, 64));
        for (int i = 0; i < graph->n_nodes; ++i) {
            const ggml_tensor * n = graph->nodes[i];
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (n->src[j]) {
                    graph_uses.add(n->src[j], 1);
                }
            }
        }
    }

    htp_root_use_map root_uses;
    if (htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX_GLU) ||
        htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_GLU) ||
        htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_MM) ||
        htp_fusion_enabled(HTP_FUSE_GDN_STATE)) {
        root_uses.build(nodes);
    }

    if (htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX_GLU)) {
        htp_fuse_mul_mat_nx_glu(sess, nodes, root_uses);
    }
    if (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_GLU)) {
        htp_fuse_rms_norm_mul_glu(sess, nodes, root_uses);
    }
    if (htp_fusion_enabled(HTP_FUSE_RMS_NORM_MUL_MM)) {
        htp_fuse_rms_norm_mul_mm(sess, graph_uses, nodes, root_uses);
    }
    if (htp_fusion_enabled(HTP_FUSE_GDN_STATE)) {
        htp_fuse_gdn_state(sess, nodes, root_uses);
    }
    if (htp_fusion_enabled(HTP_FUSE_CONCAT_SSM_CONV)) {
        htp_fuse_concat_ssm_conv(sess, nodes);
    }
    if (htp_fusion_enabled(HTP_FUSE_SSM_CONV_L2_NORM)) {
        htp_fuse_ssm_conv_l2_norm(sess, graph, graph_uses, nodes);
    }
}
