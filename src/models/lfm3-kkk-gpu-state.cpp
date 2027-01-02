#include "lfm3-kkk-gpu-state.h"
#include <cmath>
#include <cstring>
#include <map>
#include <vector>

namespace lfm3_kkk {

namespace {

std::map<int, GpuLayerContext> & gpu_layer_registry() {
    static std::map<int, GpuLayerContext> reg;
    return reg;
}

void alloc_poly_tensors(ggml_context * ctx, GpuPolyState & st, int64_t d, int64_t h_kv, int64_t q_dim, ggml_type acc_t, bool with_f16_cache) {
    st.M0     = ggml_new_tensor_3d(ctx, acc_t, 1,     d,     h_kv);
    st.M1     = ggml_new_tensor_3d(ctx, acc_t, d,     d,     h_kv);
    st.M2     = ggml_new_tensor_3d(ctx, acc_t, q_dim, d,     h_kv);
    st.M2_f16 = with_f16_cache ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, q_dim, d, h_kv) : nullptr;
    st.Z0     = ggml_new_tensor_3d(ctx, acc_t, 1,     1,     h_kv);
    st.Z1     = ggml_new_tensor_3d(ctx, acc_t, 1,     d,     h_kv);
    st.Z2     = ggml_new_tensor_3d(ctx, acc_t, 1,     q_dim, h_kv);
    st.Z2_f16 = with_f16_cache ? ggml_new_tensor_3d(ctx, GGML_TYPE_F16, 1, q_dim, h_kv) : nullptr;
}

} // namespace

void GpuLayerContext::init_on_device(
        int           layer_idx,
        ggml_tensor * comp_w,
        ggml_tensor * og_w,
        ggml_tensor * hg_w,
        int64_t       d_head,
        int64_t       h_q,
        int64_t       h_kv) {
    destroy();

    il          = layer_idx;
    n_embd_head = d_head;
    n_head_il   = h_q;
    n_head_kv   = h_kv;
    poly_dim    = comp_w ? comp_w->ne[1] : KKK_POLY_DIM;
    pure_bf16   = is_pure_bf16_mode();
    const char * env_oc  = std::getenv("KKK_NO_OCEAN");
    const char * env_hb  = std::getenv("KKK_NO_HARBOR");
    const char * env_bcn = std::getenv("KKK_NO_BEACONS");
    use_ocean   = !(env_oc  != nullptr && env_oc[0]  == '1');
    use_harbor  = !(env_hb  != nullptr && env_hb[0]  == '1');
    use_beacons = !(env_bcn != nullptr && env_bcn[0] == '1');
    w_compress  = comp_w;
    ocean_gate  = og_w;
    harbor_gate = hg_w;

    const ggml_type acc_t  = pure_bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    const int64_t   q_dim  = (poly_dim * (poly_dim + 1)) / 2;
    const int64_t   M      = KKK_BEACON_QUEUE_SLOTS;
    const int64_t   L      = KKK_BEACON_TOKEN_LEN;
    const int64_t   C      = KKK_BEACON_CANDIDATES;
    const int64_t   D64    = KKK_NOPE_DIM;
    const int64_t   tot_kv = M * L;

    struct ggml_init_params ip = { 128 * ggml_tensor_overhead(), nullptr, true };
    ctx = ggml_init(ip);

    alloc_poly_tensors(ctx, harbor, d_head, h_kv, q_dim, acc_t, !pure_bf16);
    alloc_poly_tensors(ctx, ocean,  d_head, h_kv, q_dim, acc_t, !pure_bf16);

    beacons.Z1_64       = ggml_new_tensor_3d(ctx, acc_t,        1,          D64,    h_kv);
    beacons.beacon_k    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_head,    tot_kv, h_kv);
    beacons.beacon_v    = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_head,    tot_kv, h_kv);
    beacons.beacon_krep = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D64 * h_kv, M);
    beacons.beacon_prom = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, M);
    beacons.red_vec     = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, M);
    beacons.slot_pos    = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, M);
    beacons.attn_mask   = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, tot_kv,    1,      1, 1);

    evict_k             = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_head, h_kv, KKK_EVICT_RING_LEN);
    evict_k_roped       = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_head, KKK_EVICT_RING_LEN, h_kv);
    evict_v             = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, d_head, h_kv, KKK_EVICT_RING_LEN);
    evict_msys          = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, KKK_EVICT_RING_LEN);
    evict_mws           = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, KKK_EVICT_RING_LEN);

    tri_i               = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, q_dim);
    tri_j               = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, q_dim);
    tri_scale           = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q_dim);
    iota64              = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, L);
    anchor_pos          = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, C * L);
    read_anchor_pos     = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 1);
    fw_pos_ring         = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, KKK_EVICT_RING_LEN);
    group_bias          = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, M);
    head_iota16         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h_q);
    kv_head_idx         = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, h_q);
    off_bcn_2d          = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, h_q);
    off_kv_2d           = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 1, h_q);
    gate_oc_3d          = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, h_q, 1);
    gate_hb_3d          = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, h_q, 1);

    inp_m_sys           = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, MAX_BATCH_TOKENS);
    inp_m_ws            = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, MAX_BATCH_TOKENS);

    ggml_backend_buffer_type_t buft = (comp_w && comp_w->buffer)
        ? ggml_backend_buffer_get_type(comp_w->buffer)
        : ggml_backend_cpu_buffer_type();
    buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);

    reset_session();
}

void GpuLayerContext::reset_session() {
    if (!buf) return;
    ggml_backend_buffer_clear(buf, 0);

    const int64_t M      = KKK_BEACON_QUEUE_SLOTS;
    const int64_t L      = KKK_BEACON_TOKEN_LEN;
    const int64_t C      = KKK_BEACON_CANDIDATES;
    const int64_t tot_kv = M * L;

    const int64_t q_dim = (poly_dim * (poly_dim + 1)) / 2;
    std::vector<int32_t> h_tri_i((size_t) q_dim);
    std::vector<int32_t> h_tri_j((size_t) q_dim);
    std::vector<float>   h_tri_s((size_t) q_dim);
    int64_t k_idx = 0;
    const float sqrt2 = std::sqrt(2.0f);
    for (int64_t i = 0; i < poly_dim; ++i) {
        for (int64_t j = i; j < poly_dim; ++j) {
            h_tri_i[k_idx] = int32_t(i);
            h_tri_j[k_idx] = int32_t(j);
            h_tri_s[k_idx] = (i == j) ? 1.0f : sqrt2;
            k_idx++;
        }
    }
    ggml_backend_tensor_set(tri_i,     h_tri_i.data(), 0, h_tri_i.size() * sizeof(int32_t));
    ggml_backend_tensor_set(tri_j,     h_tri_j.data(), 0, h_tri_j.size() * sizeof(int32_t));
    ggml_backend_tensor_set(tri_scale, h_tri_s.data(), 0, h_tri_s.size() * sizeof(float));

    std::vector<int32_t> h_iota64((size_t) L);
    for (int64_t i = 0; i < L; ++i) h_iota64[i] = int32_t(i);
    ggml_backend_tensor_set(iota64, h_iota64.data(), 0, h_iota64.size() * sizeof(int32_t));

    std::vector<int32_t> h_anc((size_t) (C * L));
    for (int64_t c = 0; c < C; ++c) {
        for (int64_t l = 0; l < L; ++l) {
            h_anc[c * L + l] = int32_t(KKK_BEACON_ANCHOR_POS + l);
        }
    }
    ggml_backend_tensor_set(anchor_pos, h_anc.data(), 0, h_anc.size() * sizeof(int32_t));
    int32_t h_read_pos = int32_t(KKK_DEFAULT_N_CTX);
    ggml_backend_tensor_set(read_anchor_pos, &h_read_pos, 0, sizeof(int32_t));
    std::vector<int32_t> h_fw_pos((size_t) KKK_EVICT_RING_LEN);
    for (int64_t i = 0; i < KKK_EVICT_RING_LEN; ++i) h_fw_pos[i] = int32_t(i);
    ggml_backend_tensor_set(fw_pos_ring, h_fw_pos.data(), 0, h_fw_pos.size() * sizeof(int32_t));

    std::vector<float> h_gbias((size_t) M);
    std::vector<float> h_spos((size_t) M, -1.0f);
    for (int64_t m = 0; m < M; ++m) {
        h_gbias[m] = (m < KKK_BEACON_GROUP_A_SIZE) ? KKK_BEACON_GROUP_A_BIAS : 0.0f;
    }
    ggml_backend_tensor_set(group_bias,       h_gbias.data(), 0, h_gbias.size() * sizeof(float));
    ggml_backend_tensor_set(beacons.slot_pos, h_spos.data(),  0, h_spos.size() * sizeof(float));

    const int64_t n_gqa = n_head_il / n_head_kv;
    std::vector<float> h_hiota((size_t) n_head_il);
    std::vector<float> h_kvh((size_t) n_head_il);
    for (int64_t h = 0; h < n_head_il; ++h) {
        h_hiota[h] = float(h);
        h_kvh[h]   = float(h / n_gqa);
    }
    std::vector<float> h_off_bcn((size_t) n_head_il);
    std::vector<float> h_off_kv((size_t) n_head_il);
    for (int64_t h = 0; h < n_head_il; ++h) {
        h_off_bcn[h] = float(h * tot_kv);
        h_off_kv[h]  = float((h / n_gqa) * tot_kv);
    }
    ggml_backend_tensor_set(head_iota16, h_hiota.data(),   0, h_hiota.size() * sizeof(float));
    ggml_backend_tensor_set(kv_head_idx, h_kvh.data(),     0, h_kvh.size() * sizeof(float));
    ggml_backend_tensor_set(off_bcn_2d,  h_off_bcn.data(), 0, h_off_bcn.size() * sizeof(float));
    ggml_backend_tensor_set(off_kv_2d,   h_off_kv.data(),  0, h_off_kv.size() * sizeof(float));

    auto load_sigmoid_gate = [&](ggml_tensor * src, ggml_tensor * dst) {
        if (!src || !src->buffer || !src->data || !dst || !dst->data) return;
        std::vector<float> g(n_head_il, 0.0f);
        if (src->type == GGML_TYPE_F32) {
            ggml_backend_tensor_get(src, g.data(), 0, n_head_il * sizeof(float));
        } else if (src->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> h(n_head_il);
            ggml_backend_tensor_get(src, h.data(), 0, n_head_il * sizeof(ggml_fp16_t));
            for (int64_t i = 0; i < n_head_il; ++i) g[i] = ggml_fp16_to_fp32(h[i]);
        }
        for (int64_t i = 0; i < n_head_il; ++i) {
            g[i] = 1.0f / (1.0f + std::exp(-g[i]));
        }
        ggml_backend_tensor_set(dst, g.data(), 0, n_head_il * sizeof(float));
    };
    load_sigmoid_gate(ocean_gate,  gate_oc_3d);
    load_sigmoid_gate(harbor_gate, gate_hb_3d);

    std::vector<float> h_mask((size_t) tot_kv, -INFINITY);
    ggml_backend_tensor_set(beacons.attn_mask, h_mask.data(), 0, h_mask.size() * sizeof(float));

    evict_head   = 0;
    evict_count  = 0;
    fw_total_pos = 0;
    harbor_seen  = 0.0;
    ocean_seen   = 0.0;
    stream_seen  = 0.0;
    is_seeded    = false;
    m2_dirty        = false;
    harbor_m2_dirty = false;
    last_pos          = -1;
    applied_pos_start = -1;
    applied_pos_end   = -1;
    applied_n_tokens  = -1;
}

void GpuLayerContext::destroy() {
    if (buf) {
        ggml_backend_buffer_free(buf);
        buf = nullptr;
    }
    if (ctx) {
        ggml_free(ctx);
        ctx = nullptr;
    }
}

GpuLayerContext * get_gpu_layer(int il) {
    auto & reg = gpu_layer_registry();
    auto it = reg.find(il);
    return (it != reg.end()) ? &it->second : nullptr;
}

void register_gpu_layer(
        int           il,
        ggml_tensor * comp_w,
        ggml_tensor * og_w,
        ggml_tensor * hg_w,
        int64_t       d_head,
        int64_t       h_q,
        int64_t       h_kv) {
    gpu_layer_registry()[il].init_on_device(il, comp_w, og_w, hg_w, d_head, h_q, h_kv);
}

void free_all_gpu_layers() {
    auto & reg = gpu_layer_registry();
    for (auto & kv : reg) kv.second.destroy();
    reg.clear();
}

} // namespace lfm3_kkk
