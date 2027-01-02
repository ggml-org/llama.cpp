struct Params {
    n_heads: u32,
    n_tokens: u32,
    n_seq_tokens: u32,
    offset_k: u32,
    offset_v: u32,
    offset_r: u32,
    offset_tf: u32,
    offset_td: u32,
    offset_state: u32,
    offset_dst: u32,
};

#include "rwkv_bindings.tmpl"

var<workgroup> shared_k: array<f32, HEAD_SIZE>;
var<workgroup> shared_r: array<f32, HEAD_SIZE>;
var<workgroup> shared_tf: array<f32, HEAD_SIZE>;
var<workgroup> shared_td: array<f32, HEAD_SIZE>;

@compute @workgroup_size(HEAD_SIZE)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let token_stride = params.n_heads * u32(HEAD_SIZE);
    let head_offset = wg.x * u32(HEAD_SIZE);
    // WKV6 stores each lane's state in a column, so adjacent lanes access adjacent values.
    let column = (wg.y * token_stride + head_offset) * u32(HEAD_SIZE) + lane;
    var state: array<f32, HEAD_SIZE>;
    for (var i = 0u; i < u32(HEAD_SIZE); i++) {
        state[i] = STATE_BUF[params.offset_state + column + i * u32(HEAD_SIZE)];
    }
    shared_tf[lane] = TF_BUF[params.offset_tf + head_offset + lane];

    for (var t = 0u; t < params.n_seq_tokens; t++) {
        let idx = (wg.y * params.n_seq_tokens + t) * token_stride + head_offset + lane;
        shared_k[lane] = K_BUF[params.offset_k + idx];
        shared_r[lane] = R_BUF[params.offset_r + idx];
        shared_td[lane] = TD_BUF[params.offset_td + idx];
        let value = V_BUF[params.offset_v + idx];
        workgroupBarrier();

        var out = 0.0;
        for (var i = 0u; i < u32(HEAD_SIZE); i++) {
            let kv = shared_k[i] * value;
            out += shared_r[i] * (state[i] + shared_tf[i] * kv);
            state[i] = state[i] * shared_td[i] + kv;
        }
        DST_BUF[params.offset_dst + idx] = out;
        workgroupBarrier();
    }

    let state_dst = params.offset_dst + params.n_tokens * token_stride + column;
    for (var i = 0u; i < u32(HEAD_SIZE); i++) {
        DST_BUF[state_dst + i * u32(HEAD_SIZE)] = state[i];
    }
}
