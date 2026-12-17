struct Params {
    offset_scale: u32,
    offset_ids: u32,
    offset_dst: u32,

    s_nb0: u32,
    s_nb1: u32,
    ids_nb0: u32,
    ids_nb1: u32,

    nb1: u32,
    nb2: u32,
    nb3: u32,

    ne0: u32,
    ne1: u32,
    ne2: u32,
    n_rows: u32,
};

@group(0) @binding(0) var<storage, read_write> scale: array<f32>;

#ifdef USE_IDS

@group(0) @binding(1) var<storage, read_write> ids: array<i32>;
@group(0) @binding(2) var<storage, read_write> dst: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

#else

@group(0) @binding(1) var<storage, read_write> dst: array<f32>;
@group(0) @binding(2) var<uniform> params: Params;

#endif

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wg_id: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_id) local_id: vec3<u32>) {

    let row = wg_id.x + wg_id.y * num_wg.x;
    if (row >= params.n_rows) {
        return;
    }

    let i1 = row % params.ne1;
    let i2 = (row / params.ne1) % params.ne2;
    let i3 = row / (params.ne1 * params.ne2);

    var scale_row = params.offset_scale;

#ifdef USE_IDS
    let expert = ids[params.offset_ids + i1 * params.ids_nb0 + i2 * params.ids_nb1];
    if (expert < 0) {
        return;
    }
    scale_row += u32(expert) * params.s_nb1;
#endif

    let dst_row = params.offset_dst + i1 * params.nb1 + i2 * params.nb2 + i3 * params.nb3;

    for (var i0 = local_id.x; i0 < params.ne0; i0 += WG_SIZE) {
        dst[dst_row + i0] = dst[dst_row + i0] * scale[scale_row + i0 * params.s_nb0];
    }
}
