@group(0) @binding(0)
var<storage, read_write> src: array<f32>;

@group(0) @binding(1)
var<storage, read_write> dst: array<f32>;

struct Params {
    offset_src: u32, // in elements
    offset_dst: u32, // in elements

    // Strides (in elements)
    stride_src1: u32,
    stride_src2: u32,
    stride_src3: u32,
    stride_dst1: u32,
    stride_dst2: u32,
    stride_dst3: u32,

    ne0: u32,
    ne1: u32,
    ne2: u32,
    nrows: u32
};

@group(0) @binding(2)
var<uniform> params: Params;

var<workgroup> shared_sum: array<f32, WG_SIZE>;

@compute @workgroup_size(WG_SIZE)
fn main(@builtin(workgroup_id) wid: vec3<u32>,
        @builtin(num_workgroups) num_wg: vec3<u32>,
        @builtin(local_invocation_id) lid: vec3<u32>) {

    let row = wid.x + wid.y * num_wg.x;
    if (row >= params.nrows) {
        return;
    }
    var i = row;
    let i3 = i / (params.ne2 * params.ne1);
    i = i % (params.ne2 * params.ne1);
    let i2 = i / params.ne1;
    let i1 = i % params.ne1;
    let row_idx = params.offset_src + i1 * params.stride_src1 + i2 * params.stride_src2 + i3 * params.stride_src3;
    let dst_idx = params.offset_dst + i1 * params.stride_dst1 + i2 * params.stride_dst2 + i3 * params.stride_dst3;
    let elems = (params.ne0 + WG_SIZE - 1) / WG_SIZE;
    var local_sum: f32 = 0.0;
    for (var col = lid.x * elems; col < (lid.x + 1) * elems && col < params.ne0; col ++) {
        local_sum += src[row_idx + col];
    }
    shared_sum[lid.x] = local_sum;
    workgroupBarrier();

    // upsweep
    var offset = 1u;
    while (offset < WG_SIZE) {
        let idx = (lid.x + 1) * offset * 2 - 1;
        if (idx < WG_SIZE) {
            shared_sum[idx] = shared_sum[idx] + shared_sum[idx - offset];
        }
        workgroupBarrier();
        offset <<= 1;
    }

    // set last to 0 for exclusive sum
    if (lid.x == 0) {
        shared_sum[WG_SIZE - 1] = 0.0;
    }
    workgroupBarrier();

    // downsweep
    offset = WG_SIZE >> 1;
    while (offset > 0) {
        let idx = (lid.x + 1) * offset * 2 - 1;
        if (idx < WG_SIZE) {
            let t = shared_sum[idx - offset];
            shared_sum[idx - offset] = shared_sum[idx];
            shared_sum[idx] = shared_sum[idx] + t;
        }
        workgroupBarrier();
        offset = offset >> 1;
    }

    // shared_sum[lid] is exclusive prefix sum up to this thread.
    var running_sum = shared_sum[lid.x];
    for (var col = lid.x * elems; col < (lid.x + 1) * elems && col < params.ne0; col ++) {
        running_sum += src[row_idx + col];
        dst[dst_idx + col] = running_sum;
    }
}
