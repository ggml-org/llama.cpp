const uint GROUP_A_BUDGET = 8u * 1024u * 1024u;

uvec2 remap_matmul_tile(uint blocks_m, uint blocks_n, uint a_panel_bytes, uint budget) {
    const uint group_m = clamp(budget / max(a_panel_bytes, 1u), 1u, min(blocks_m, 32u));
    const uint tiles_per_group = group_m * blocks_n;
    const uint lin = gl_WorkGroupID.y * blocks_m + gl_WorkGroupID.x % blocks_m;
    const uint group_id = lin / tiles_per_group;
    const uint first_m = group_id * group_m;
    const uint gsize = min(blocks_m - first_m, group_m);
    const uint in_group = lin - group_id * tiles_per_group;
    return uvec2(first_m + in_group % gsize, in_group / gsize);
}

struct matmul_tile {
    uint m;
    uint n;
    uint batch;
    uint split;
    uint k_begin;
    uint k_end;
};

matmul_tile next_stream_k_tile(uint blocks_m, uint blocks_n, uint k_units_per_tile, inout uint work, uint work_end) {
    const uint tile = work / k_units_per_tile;
    const uint tile_end = min(work_end, (tile + 1) * k_units_per_tile);
    const uint k_begin = (work - tile * k_units_per_tile) * 256;
    const uint k_end = (tile_end - tile * k_units_per_tile) * 256;
    work = tile_end;
    return matmul_tile(tile % blocks_m, tile / blocks_m % blocks_n, tile / blocks_m / blocks_n, 0, k_begin, k_end);
}

matmul_tile split_k_tile(uint blocks_m, uint blocks_n, uint a_panel_bytes, uint k, uint k_split, uint base_work_group_z) {
    uvec2 tile = uvec2(gl_WorkGroupID.x % blocks_m, gl_WorkGroupID.y);
    if (a_panel_bytes != 0 && blocks_n > 1) {
        tile = remap_matmul_tile(blocks_m, blocks_n, a_panel_bytes, GROUP_A_BUDGET);
    }
    const uint split = gl_WorkGroupID.x / blocks_m;
    const uint k_begin = split * k_split;
    return matmul_tile(tile.x, tile.y, gl_WorkGroupID.z + base_work_group_z, split, k_begin, min(k, k_begin + k_split));
}
