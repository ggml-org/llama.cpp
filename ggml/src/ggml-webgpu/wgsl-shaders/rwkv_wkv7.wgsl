struct Params {
    n_heads: u32,
    n_tokens: u32,
    n_seq_tokens: u32,
    offset_r: u32,
    offset_w: u32,
    offset_k: u32,
    offset_v: u32,
    offset_a: u32,
    offset_b: u32,
    offset_state: u32,
    offset_dst: u32,
};

@group(0) @binding(0) var<storage, read_write> storage_0: array<f32>;
#if BINDING_COUNT > 1
@group(0) @binding(1) var<storage, read_write> storage_1: array<f32>;
#endif
#if BINDING_COUNT > 2
@group(0) @binding(2) var<storage, read_write> storage_2: array<f32>;
#endif
#if BINDING_COUNT > 3
@group(0) @binding(3) var<storage, read_write> storage_3: array<f32>;
#endif
#if BINDING_COUNT > 4
@group(0) @binding(4) var<storage, read_write> storage_4: array<f32>;
#endif
#if BINDING_COUNT > 5
@group(0) @binding(5) var<storage, read_write> storage_5: array<f32>;
#endif
#if BINDING_COUNT > 6
@group(0) @binding(6) var<storage, read_write> storage_6: array<f32>;
#endif
#if BINDING_COUNT > 7
@group(0) @binding(7) var<storage, read_write> storage_7: array<f32>;
#endif
@group(0) @binding(BINDING_COUNT) var<uniform> params: Params;

const HEAD_VECS = u32(HEAD_SIZE) / 4u;
var<workgroup> shared_r: array<vec4<f32>, HEAD_VECS>;
var<workgroup> shared_w: array<vec4<f32>, HEAD_VECS>;
var<workgroup> shared_k: array<vec4<f32>, HEAD_VECS>;
var<workgroup> shared_a: array<vec4<f32>, HEAD_VECS>;
var<workgroup> shared_b: array<vec4<f32>, HEAD_VECS>;

@compute @workgroup_size(HEAD_SIZE)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let token_stride = params.n_heads * u32(HEAD_SIZE);
    let head_offset = wg.x * u32(HEAD_SIZE);
    // Each lane owns one state row for this sequence and head.
    let row = (wg.y * token_stride + head_offset + lane) * u32(HEAD_SIZE);
    var state: array<vec4<f32>, HEAD_VECS>;
    for (var i = 0u; i < HEAD_VECS; i++) {
        let j = params.offset_state + row + i * 4u;
        state[i] = vec4<f32>(STATE_BUF[j], STATE_BUF[j + 1u], STATE_BUF[j + 2u], STATE_BUF[j + 3u]);
    }

    for (var t = 0u; t < params.n_seq_tokens; t++) {
        let token = (wg.y * params.n_seq_tokens + t) * token_stride + head_offset;
        if (lane < HEAD_VECS) {
            let j = token + lane * 4u;
            let ri = params.offset_r + j;
            let wi = params.offset_w + j;
            let ki = params.offset_k + j;
            let ai = params.offset_a + j;
            let bi = params.offset_b + j;
            shared_r[lane] = vec4<f32>(R_BUF[ri], R_BUF[ri + 1u], R_BUF[ri + 2u], R_BUF[ri + 3u]);
            shared_w[lane] = vec4<f32>(W_BUF[wi], W_BUF[wi + 1u], W_BUF[wi + 2u], W_BUF[wi + 3u]);
            shared_k[lane] = vec4<f32>(K_BUF[ki], K_BUF[ki + 1u], K_BUF[ki + 2u], K_BUF[ki + 3u]);
            shared_a[lane] = vec4<f32>(A_BUF[ai], A_BUF[ai + 1u], A_BUF[ai + 2u], A_BUF[ai + 3u]);
            shared_b[lane] = vec4<f32>(B_BUF[bi], B_BUF[bi + 1u], B_BUF[bi + 2u], B_BUF[bi + 3u]);
        }
        workgroupBarrier();

        var sa = 0.0;
        for (var i = 0u; i < HEAD_VECS; i++) {
            sa += dot(state[i], shared_a[i]);
        }

        let value = V_BUF[params.offset_v + token + lane];
        var out = 0.0;
        for (var i = 0u; i < HEAD_VECS; i++) {
            state[i] = state[i] * shared_w[i] + value * shared_k[i] + sa * shared_b[i];
            out += dot(state[i], shared_r[i]);
        }
        DST_BUF[params.offset_dst + token + lane] = out;
        workgroupBarrier();
    }

    // The final state follows all token outputs.
    let state_dst = params.offset_dst + params.n_tokens * token_stride + row;
    for (var i = 0u; i < HEAD_VECS; i++) {
        let j = state_dst + i * 4u;
        let value = state[i];
        DST_BUF[j] = value.x;
        DST_BUF[j + 1u] = value.y;
        DST_BUF[j + 2u] = value.z;
        DST_BUF[j + 3u] = value.w;
    }
}
