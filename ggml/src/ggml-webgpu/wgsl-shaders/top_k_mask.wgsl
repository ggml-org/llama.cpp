#ifdef MASK_F16
enable f16;
alias Mask = f16;
#else
alias Mask = u32;
#endif

struct Params {
    mask_ne: vec4<u32>,
    mask_stride: vec4<u32>,
    top_k_ne: vec4<u32>,
    top_k_stride: vec4<u32>,
    offset_mask: u32,
    offset_top_k: u32,
    offset_dst: u32,
    tiles_per_row: u32,
    neg_inf_bits: u32,
};

@group(0) @binding(0) var<storage, read_write> mask: array<Mask>;
@group(0) @binding(1) var<storage, read_write> top_k: array<i32>;
@group(0) @binding(2) var<storage, read_write> dst: array<Mask>;
@group(0) @binding(3) var<uniform> params: Params;

const WG_SIZE = 128u;
var<workgroup> kept: array<atomic<u32>, TILE_SIZE / 32u>;

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wid: vec3<u32>, @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_index) tid: u32) {
    let group = wid.x + wid.y * num_wg.x;
    let row = group / params.tiles_per_row;
    let first = (group % params.tiles_per_row) * TILE_SIZE;
    let ne = params.top_k_ne;
    let coord = vec3<u32>(row % ne.y, row / ne.y % ne.z, row / (ne.y * ne.z));
    if (coord.z >= ne.w) {
        return;
    }

    // The native backend disables workgroup memory initialization.
    for (var word = tid; word < TILE_SIZE / 32u; word += WG_SIZE) {
        atomicStore(&kept[word], 0u);
    }
    workgroupBarrier();

    let top_k_row = params.offset_top_k + dot(coord, params.top_k_stride.yzw);
    for (var j = tid; j < ne.x; j += WG_SIZE) {
        let col = u32(top_k[top_k_row + j * params.top_k_stride.x]);
        let local_col = col - first;
        if (local_col < TILE_SIZE) {
            atomicOr(&kept[local_col / 32u], 1u << (local_col % 32u));
        }
    }
    workgroupBarrier();

    let mask_row = params.offset_mask + dot(coord % params.mask_ne.yzw, params.mask_stride.yzw);
    let dst_row = params.offset_dst + row * params.mask_ne.x;
#ifdef MASK_F16
    let neg_inf = f16(bitcast<f32>(params.neg_inf_bits));
#else
    let neg_inf = params.neg_inf_bits;
#endif
    for (var i = tid; i < min(TILE_SIZE, params.mask_ne.x - first); i += WG_SIZE) {
        let keep = (atomicLoad(&kept[i / 32u]) & (1u << (i % 32u))) != 0u;
        dst[dst_row + first + i] = select(neg_inf, mask[mask_row + first + i], keep);
    }
}
