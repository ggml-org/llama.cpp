// Per-quant-type data structures and functions for the cm1 int8 coopmat path.
// Each quant type defines:
//   struct block_a_prefetch  — register data for one A-block per thread
//   block_a_load()           — load from global memory into a block_a_prefetch
//   block_a_to_shmem()       — unpack and write to shared memory

#if defined(DATA_A_Q4_0)

struct block_a_prefetch {
    uint32_t qs;
    float16_t d;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = pack32(u16vec2(data_a_packed16[ib].qs[loadr * 2],
                             data_a_packed16[ib].qs[loadr * 2 + 1]));
    blk.d = data_a_packed16[ib].d;
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    uint32_t lo4 = blk.qs & 0x0F0F0F0F;
    uint32_t hi4 = (blk.qs >> 4) & 0x0F0F0F0F;
    lo4 = ((lo4 | 0x80808080) - 0x08080808) ^ 0x80808080;
    hi4 = ((hi4 | 0x80808080) - 0x08080808) ^ 0x80808080;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)    ] = lo4;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr + 4)] = hi4;

    if (loadr == 0) {
        buf_a_d[ks * BM + buf_ib] = in_bounds ? float(blk.d) : 0.0f;
    }
}

#elif defined(DATA_A_Q4_1)

struct block_a_prefetch {
    uint32_t qs;
    f16vec2 dm;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = data_a_packed32[ib].qs[loadr];
    blk.dm = data_a_packed32[ib].dm;
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    // Store raw unsigned nibbles; the -8 offset is absorbed by the min term.
    uint32_t lo4 = blk.qs & 0x0F0F0F0F;
    uint32_t hi4 = (blk.qs >> 4) & 0x0F0F0F0F;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)    ] = lo4;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr + 4)] = hi4;

    if (loadr == 0) {
        buf_a_dm[ks * BM + buf_ib] = in_bounds ? vec2(float(blk.dm.x), float(blk.dm.y)) : vec2(0.0f);
        if (INTEL_XE) {
            buf_a_min[buf_ib * MIN_K + min_slot + ks] = in_bounds ? float16_t(float(blk.dm.y)) : float16_t(0.0);
        }
    }
}

#elif defined(DATA_A_Q5_0)

struct block_a_prefetch {
    uint32_t qs;
    float16_t d;
    uint32_t qh;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = pack32(u16vec2(data_a_packed16[ib].qs[loadr * 2],
                             data_a_packed16[ib].qs[loadr * 2 + 1]));
    blk.d = data_a_packed16[ib].d;
    blk.qh = pack32(u16vec2(data_a_packed16[ib].qh[0], data_a_packed16[ib].qh[1]));
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    uint32_t lo4 = blk.qs & 0x0F0F0F0F;
    uint32_t hi4 = (blk.qs >> 4) & 0x0F0F0F0F;
    lo4 |= ((blk.qh >> (4u * loadr       )) & 0xFu) * 0x02040810u & 0x10101010u;
    hi4 |= ((blk.qh >> (4u * loadr + 16u )) & 0xFu) * 0x02040810u & 0x10101010u;
    lo4 = ((lo4 | 0x80808080) - 0x10101010) ^ 0x80808080;
    hi4 = ((hi4 | 0x80808080) - 0x10101010) ^ 0x80808080;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)    ] = lo4;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr + 4)] = hi4;

    if (loadr == 0) {
        buf_a_d[ks * BM + buf_ib] = in_bounds ? float(blk.d) : 0.0f;
    }
}

#elif defined(DATA_A_Q5_1)

struct block_a_prefetch {
    uint32_t qs;
    f16vec2 dm;
    uint32_t qh;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = data_a_packed32[ib].qs[loadr];
    blk.dm = data_a_packed32[ib].dm;
    blk.qh = data_a_packed32[ib].qh;
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    // Store raw unsigned 5-bit values; the -16 offset is absorbed by the min term.
    uint32_t lo4 = blk.qs & 0x0F0F0F0F;
    uint32_t hi4 = (blk.qs >> 4) & 0x0F0F0F0F;
    lo4 |= ((blk.qh >> (4u * loadr       )) & 0xFu) * 0x02040810u & 0x10101010u;
    hi4 |= ((blk.qh >> (4u * loadr + 16u )) & 0xFu) * 0x02040810u & 0x10101010u;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)    ] = lo4;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr + 4)] = hi4;

    if (loadr == 0) {
        buf_a_dm[ks * BM + buf_ib] = in_bounds ? vec2(float(blk.dm.x), float(blk.dm.y)) : vec2(0.0f);
        if (INTEL_XE) {
            buf_a_min[buf_ib * MIN_K + min_slot + ks] = in_bounds ? float16_t(float(blk.dm.y)) : float16_t(0.0);
        }
    }
}

#elif defined(DATA_A_Q8_0)

struct block_a_prefetch {
    uint32_t qs;
    float16_t d;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = pack32(u16vec2(data_a_packed16[ib].qs[loadr * 2],
                             data_a_packed16[ib].qs[loadr * 2 + 1]));
    blk.d = data_a_packed16[ib].d;
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)] = blk.qs;

    if (loadr == 0) {
        buf_a_d[ks * BM + buf_ib] = in_bounds ? float(blk.d) : 0.0f;
    }
}

#elif defined(DATA_A_IQ4_NL)

struct block_a_prefetch {
    uint32_t qs;
    float16_t d;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = pack32(u16vec2(data_a_packed16[ib].qs[loadr * 2],
                             data_a_packed16[ib].qs[loadr * 2 + 1]));
    blk.d = data_a_packed16[ib].d;
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    const u8vec4 lo_idx = unpack8(blk.qs & 0x0F0F0F0F);
    const u8vec4 hi_idx = unpack8((blk.qs >> 4) & 0x0F0F0F0F);
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)    ] =
        pack32(i8vec4(cm1_kvalues[lo_idx.x], cm1_kvalues[lo_idx.y],
                      cm1_kvalues[lo_idx.z], cm1_kvalues[lo_idx.w]));
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr + 4)] =
        pack32(i8vec4(cm1_kvalues[hi_idx.x], cm1_kvalues[hi_idx.y],
                      cm1_kvalues[hi_idx.z], cm1_kvalues[hi_idx.w]));

    if (loadr == 0) {
        buf_a_d[ks * BM + buf_ib] = in_bounds ? float(blk.d) : 0.0f;
    }
}

#elif defined(DATA_A_IQ4_XS)

struct block_a_prefetch {
    uint32_t qs;
    float d;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint ib32 = ib % 8;
    blk.qs = data_a_packed32[ib_k].qs[4 * ib32 + loadr];
    blk.d = 0.0;
    if (loadr == 0) {
        const uint sl = (data_a_packed32[ib_k].scales_l >> (4 * ib32)) & 0xF;
        const uint sh = (data_a_packed32[ib_k].scales_h >> (2 * ib32)) & 3;
        blk.d = float(data_a_packed32[ib_k].d) * float(int(sl | (sh << 4)) - 32);
    }
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    const u8vec4 lo_idx = unpack8(blk.qs & 0x0F0F0F0F);
    const u8vec4 hi_idx = unpack8((blk.qs >> 4) & 0x0F0F0F0F);
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)    ] =
        pack32(i8vec4(cm1_kvalues[lo_idx.x], cm1_kvalues[lo_idx.y],
                      cm1_kvalues[lo_idx.z], cm1_kvalues[lo_idx.w]));
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr + 4)] =
        pack32(i8vec4(cm1_kvalues[hi_idx.x], cm1_kvalues[hi_idx.y],
                      cm1_kvalues[hi_idx.z], cm1_kvalues[hi_idx.w]));

    if (loadr == 0) {
        buf_a_d[ks * BM + buf_ib] = in_bounds ? blk.d : 0.0f;
    }
}

#elif defined(DATA_A_MXFP4)

struct block_a_prefetch {
    uint32_t qs;
    uint8_t e;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    blk.qs = pack32(u8vec4(data_a[ib].qs[loadr * 4],
                            data_a[ib].qs[loadr * 4 + 1],
                            data_a[ib].qs[loadr * 4 + 2],
                            data_a[ib].qs[loadr * 4 + 3]));
    blk.e = data_a[ib].e;
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    const u8vec4 lo_idx = unpack8(blk.qs & 0x0F0F0F0F);
    const u8vec4 hi_idx = unpack8((blk.qs >> 4) & 0x0F0F0F0F);
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr)    ] =
        pack32(i8vec4(cm1_kvalues[lo_idx.x], cm1_kvalues[lo_idx.y],
                      cm1_kvalues[lo_idx.z], cm1_kvalues[lo_idx.w]));
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr + 4)] =
        pack32(i8vec4(cm1_kvalues[hi_idx.x], cm1_kvalues[hi_idx.y],
                      cm1_kvalues[hi_idx.z], cm1_kvalues[hi_idx.w]));

    if (loadr == 0) {
        buf_a_d[ks * BM + buf_ib] = in_bounds ? e8m0_to_fp32(blk.e) * 0.5 : 0.0f;
    }
}

// LOAD_VEC_A=8 for k-quants and NVFP4: loadr has 4 positions, each writes 2 uint32

#elif defined(DATA_A_Q4_K)

struct block_a_prefetch {
    uint32_t qs0;
    uint32_t qs1;
    uint ib;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint sub = ib % 8;
    const uint qs_base = (sub >> 1) * 8;

    uint32_t raw0 = data_a_packed32[ib_k].qs[qs_base + loadr * 2];
    uint32_t raw1 = data_a_packed32[ib_k].qs[qs_base + loadr * 2 + 1];
    if ((sub & 1u) != 0u) {
        blk.qs0 = (raw0 >> 4) & 0x0F0F0F0F;
        blk.qs1 = (raw1 >> 4) & 0x0F0F0F0F;
    } else {
        blk.qs0 = raw0 & 0x0F0F0F0F;
        blk.qs1 = raw1 & 0x0F0F0F0F;
    }
    blk.ib = ib;

    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    // Store raw unsigned nibbles (blk.qs already masked); no -8 recentering needed.
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2)    ] = blk.qs0;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2 + 1)] = blk.qs1;

    if (loadr == 0) {
        const uint ib_k = blk.ib / 8;
        const uint sub = blk.ib % 8;
        const uint j = sub & 3u;
        const uint s_j  = uint(data_a[ib_k].scales[j]);
        const uint s_j4 = uint(data_a[ib_k].scales[j + 4]);
        const uint s_j8 = uint(data_a[ib_k].scales[j + 8]);
        const uint sc_val = (sub < 4) ? (s_j  & 0x3Fu) : ((s_j8 & 0x0Fu) | ((s_j  >> 6) << 4));
        const uint mn_val = (sub < 4) ? (s_j4 & 0x3Fu) : ((s_j8 >> 4)    | ((s_j4 >> 6) << 4));
        vec2 dm = vec2(data_a_packed32[ib_k].dm);
        float d_scaled = dm.x * float(sc_val);
        buf_a_dm[ks * BM + buf_ib] = in_bounds ? vec2(d_scaled, -(dm.y * float(mn_val))) : vec2(0.0f);
    }
}

#elif defined(DATA_A_Q5_K)

struct block_a_prefetch {
    uint32_t qs0;
    uint32_t qs1;
    uint32_t qh0;
    uint32_t qh1;
    uint ib;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint sub = ib % 8;
    const uint qs_base = (sub >> 1) * 8;

    uint32_t raw0 = data_a_packed32[ib_k].qs[qs_base + loadr * 2];
    uint32_t raw1 = data_a_packed32[ib_k].qs[qs_base + loadr * 2 + 1];
    if ((sub & 1u) != 0u) {
        blk.qs0 = (raw0 >> 4) & 0x0F0F0F0F;
        blk.qs1 = (raw1 >> 4) & 0x0F0F0F0F;
    } else {
        blk.qs0 = raw0 & 0x0F0F0F0F;
        blk.qs1 = raw1 & 0x0F0F0F0F;
    }
    blk.qh0 = ((data_a_packed32[ib_k].qh[loadr * 2    ] >> sub) & 0x01010101) << 4;
    blk.qh1 = ((data_a_packed32[ib_k].qh[loadr * 2 + 1] >> sub) & 0x01010101) << 4;
    blk.ib = ib;

    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    // Store raw unsigned 5-bit values (qs nibble | qh bit); no -16 recentering needed.
    uint32_t v0 = blk.qs0 | blk.qh0;
    uint32_t v1 = blk.qs1 | blk.qh1;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2)    ] = v0;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2 + 1)] = v1;

    if (loadr == 0) {
        const uint ib_k = blk.ib / 8;
        const uint sub = blk.ib % 8;
        const uint j = sub & 3u;
        const uint s_j  = uint(data_a[ib_k].scales[j]);
        const uint s_j4 = uint(data_a[ib_k].scales[j + 4]);
        const uint s_j8 = uint(data_a[ib_k].scales[j + 8]);
        const uint sc_val = (sub < 4) ? (s_j  & 0x3Fu) : ((s_j8 & 0x0Fu) | ((s_j  >> 6) << 4));
        const uint mn_val = (sub < 4) ? (s_j4 & 0x3Fu) : ((s_j8 >> 4)    | ((s_j4 >> 6) << 4));
        vec2 dm = vec2(data_a_packed32[ib_k].dm);
        float d_scaled = dm.x * float(sc_val);
        buf_a_dm[ks * BM + buf_ib] = in_bounds ? vec2(d_scaled, -(dm.y * float(mn_val))) : vec2(0.0f);
    }
}

#elif defined(DATA_A_Q6_K)

struct block_a_prefetch {
    uint32_t qs0;
    uint32_t qs1;
    uint ib;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint sub = ib % 8;
    const uint g = sub / 4;
    const uint j = sub % 4;

    const uint ql_u16 = g * 32 + (j & 1) * 16 + loadr * 4;
    const uint qh_u16 = g * 16 + loadr * 4;
    const uint qh_shift = j * 2;

    uint32_t ql0 = pack32(u16vec2(data_a_packed16[ib_k].ql[ql_u16    ],
                                   data_a_packed16[ib_k].ql[ql_u16 + 1]));
    uint32_t ql1 = pack32(u16vec2(data_a_packed16[ib_k].ql[ql_u16 + 2],
                                   data_a_packed16[ib_k].ql[ql_u16 + 3]));
    if (j >= 2) {
        ql0 = (ql0 >> 4) & 0x0F0F0F0F;
        ql1 = (ql1 >> 4) & 0x0F0F0F0F;
    } else {
        ql0 = ql0 & 0x0F0F0F0F;
        ql1 = ql1 & 0x0F0F0F0F;
    }

    uint32_t qh0 = pack32(u16vec2(data_a_packed16[ib_k].qh[qh_u16    ],
                                   data_a_packed16[ib_k].qh[qh_u16 + 1]));
    uint32_t qh1 = pack32(u16vec2(data_a_packed16[ib_k].qh[qh_u16 + 2],
                                   data_a_packed16[ib_k].qh[qh_u16 + 3]));

    blk.qs0 = ql0 | (((qh0 >> qh_shift) & 0x03030303) << 4);
    blk.qs1 = ql1 | (((qh1 >> qh_shift) & 0x03030303) << 4);
    blk.ib = ib;

    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    uint32_t v0 = ((blk.qs0 | 0x80808080) - 0x20202020) ^ 0x80808080;
    uint32_t v1 = ((blk.qs1 | 0x80808080) - 0x20202020) ^ 0x80808080;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2)    ] = v0;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2 + 1)] = v1;

    if (loadr == 0) {
        const uint ib_k = blk.ib / 8;
        const uint sub = blk.ib % 8;
        i8vec2 sc = unpack8(int32_t(int16_t(data_a_packed16[ib_k].scales[sub]))).xy;
        buf_a_d[(ks * KSCALES    ) * BM + buf_ib] = in_bounds ? float(data_a_packed16[ib_k].d) * float(sc.x) : 0.0f;
        buf_a_d[(ks * KSCALES + 1) * BM + buf_ib] = in_bounds ? float(data_a_packed16[ib_k].d) * float(sc.y) : 0.0f;
    }
}

#elif defined(DATA_A_Q3_K)

struct block_a_prefetch {
    uint32_t qs0;
    uint32_t qs1;
    uint ib;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 8;
    const uint sub = ib % 8;
    const uint g = sub / 4;
    const uint j = sub % 4;
    const uint qs_shift = j * 2;
    const uint hm_bit = j + g * 4;

    const uint qs_u16 = g * 16 + loadr * 4;
    uint32_t qs0 = pack32(u16vec2(data_a_packed16[ib_k].qs[qs_u16    ],
                                   data_a_packed16[ib_k].qs[qs_u16 + 1]));
    uint32_t qs1 = pack32(u16vec2(data_a_packed16[ib_k].qs[qs_u16 + 2],
                                   data_a_packed16[ib_k].qs[qs_u16 + 3]));

    const uint hm_u16 = loadr * 4;
    uint32_t hm0 = pack32(u16vec2(data_a_packed16[ib_k].hmask[hm_u16    ],
                                   data_a_packed16[ib_k].hmask[hm_u16 + 1]));
    uint32_t hm1 = pack32(u16vec2(data_a_packed16[ib_k].hmask[hm_u16 + 2],
                                   data_a_packed16[ib_k].hmask[hm_u16 + 3]));

    blk.qs0 = ((qs0 >> qs_shift) & 0x03030303) | (((hm0 >> hm_bit) & 0x01010101) << 2);
    blk.qs1 = ((qs1 >> qs_shift) & 0x03030303) | (((hm1 >> hm_bit) & 0x01010101) << 2);
    blk.ib = ib;

    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    uint32_t v0 = ((blk.qs0 | 0x80808080) - 0x04040404) ^ 0x80808080;
    uint32_t v1 = ((blk.qs1 | 0x80808080) - 0x04040404) ^ 0x80808080;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2)    ] = v0;
    buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2 + 1)] = v1;

    if (loadr == 0) {
        const uint ib_k = blk.ib / 8;
        const uint sub = blk.ib % 8;
        const uint is = sub * 2;
        uint lo = uint(data_a_packed16[ib_k].scales[(is % 8) / 2]);
        lo = (lo >> (4 * (is / 8))) & 0x0F0Fu;
        uint hi = uint(data_a_packed16[ib_k].scales[(8 + (is % 4)) / 2]);
        hi = (hi >> (2 * (is / 4))) & 0x0303u;
        uint combined = lo | (hi << 4);
        i8vec2 sc = unpack8(int32_t(combined)).xy;
        float d = float(data_a_packed16[ib_k].d);
        buf_a_d[(ks * KSCALES    ) * BM + buf_ib] = in_bounds ? d * float(int(sc.x) - 32) : 0.0f;
        buf_a_d[(ks * KSCALES + 1) * BM + buf_ib] = in_bounds ? d * float(int(sc.y) - 32) : 0.0f;
    }
}

#elif defined(DATA_A_NVFP4)

struct block_a_prefetch {
    uint32_t qs;
    uint8_t d0;
    uint8_t d1;
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    block_a_prefetch blk;
    const uint ib_k = ib / 2;
    const uint ihalf = ib % 2;
    const uint sub = ihalf * 2 + (loadr >> 1);
    const uint byte_group = loadr & 1u;

    blk.qs = pack32(u8vec4(data_a[ib_k].qs[sub * 8 + byte_group * 4],
                            data_a[ib_k].qs[sub * 8 + byte_group * 4 + 1],
                            data_a[ib_k].qs[sub * 8 + byte_group * 4 + 2],
                            data_a[ib_k].qs[sub * 8 + byte_group * 4 + 3]));
    blk.d0 = data_a[ib_k].d[ihalf * 2];
    blk.d1 = data_a[ib_k].d[ihalf * 2 + 1];

    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    const u8vec4 lo_idx = unpack8(blk.qs & 0x0F0F0F0F);
    const u8vec4 hi_idx = unpack8((blk.qs >> 4) & 0x0F0F0F0F);
    const uint sub_base = (loadr >> 1) * 4;
    const uint byte_group = loadr & 1u;
    buf_a_qs[a_shmem_idx(buf_ib, ks, sub_base + byte_group)] =
        pack32(i8vec4(cm1_kvalues[lo_idx.x], cm1_kvalues[lo_idx.y],
                      cm1_kvalues[lo_idx.z], cm1_kvalues[lo_idx.w]));
    buf_a_qs[a_shmem_idx(buf_ib, ks, sub_base + 2 + byte_group)] =
        pack32(i8vec4(cm1_kvalues[hi_idx.x], cm1_kvalues[hi_idx.y],
                      cm1_kvalues[hi_idx.z], cm1_kvalues[hi_idx.w]));

    if (loadr == 0) {
        buf_a_d[(ks * KSCALES    ) * BM + buf_ib] = in_bounds ? ue4m3_to_fp32(blk.d0) * 0.5 : 0.0f;
        buf_a_d[(ks * KSCALES + 1) * BM + buf_ib] = in_bounds ? ue4m3_to_fp32(blk.d1) * 0.5 : 0.0f;
    }
}

#endif

// ===== B-side: load and store =====

#ifdef A_HEADER
// low and high nibbles of two consecutive blocks
struct block_a_pair {
    uvec2 qs;
#if defined(DATA_A_Q5_K)
    uvec2 qh;
#endif
};

block_a_pair block_a_load_pair(uint ib, uint loadr) {
    block_a_pair blk;
    const uint ib_k = ib / SUPERBLOCK_STEP;
    const uint qs_base = ((ib % SUPERBLOCK_STEP) / 2) * 8 + loadr * 2;
    blk.qs = uvec2(data_a_packed32[ib_k].qs[qs_base], data_a_packed32[ib_k].qs[qs_base + 1]);
#if defined(DATA_A_Q5_K)
    blk.qh = uvec2(data_a_packed32[ib_k].qh[loadr * 2], data_a_packed32[ib_k].qh[loadr * 2 + 1]);
#endif
    return blk;
}

void block_a_pair_to_shmem(block_a_pair blk, uint sub, uint buf_ib, uint loadr) {
    [[unroll]] for (uint ks = 0; ks < 2; ks++) {
        uvec2 v = (blk.qs >> (4 * ks)) & 0x0F0F0F0F;
#if defined(DATA_A_Q5_K)
        v |= ((blk.qh >> (sub + ks)) & 0x01010101) << 4;
#endif
        buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2)    ] = v.x;
        buf_a_qs[a_shmem_idx(buf_ib, ks, loadr * 2 + 1)] = v.y;
    }
}

uvec4 block_a_load_header(uint ib) {
    const uint ib_k = ib / SUPERBLOCK_STEP;
    return uvec4(packFloat2x16(data_a_packed32[ib_k].dm), data_a_packed32[ib_k].scales[0], data_a_packed32[ib_k].scales[1], data_a_packed32[ib_k].scales[2]);
}

// each of the 4 loaders of a row decodes 2 of the 8 blocks
void block_a_header_to_shmem(uvec4 header, uint buf_ib, uint loadr) {
    const vec2 dm = vec2(unpackFloat2x16(header.x));
    [[unroll]] for (uint i = 0; i < 2; i++) {
        const uint sub = loadr * 2 + i;
        const uvec3 s = header.yzw >> (8 * (sub & 3));
        const uint sc_val = sub < 4 ? (s.x & 0x3Fu) : ((s.z & 0x0Fu) | ((s.x >> 2) & 0x30u));
        const uint mn_val = sub < 4 ? (s.y & 0x3Fu) : (((s.z >> 4) & 0x0Fu) | ((s.y >> 2) & 0x30u));
        buf_a_ds[sub * BM + buf_ib] = dm.x * float(sc_val);
        buf_a_min[buf_ib * MIN_K + min_slot + sub] = float16_t(-(dm.y * float(mn_val)));
    }
}
#endif

struct block_b_prefetch {
    ivec4 qs;
    float16_t d;
#ifdef HAS_MIN
    float16_t s;
#endif
};

block_b_prefetch block_b_load(uint ib_outer, uint ib_inner, uint loadr) {
    block_b_prefetch blk;
    blk.qs = data_b[ib_outer].qs[ib_inner * 2 + loadr];
    if (!INTEL_XE) {
        blk.d = data_b[ib_outer].ds[ib_inner].x;
#ifdef HAS_MIN
        blk.s = data_b[ib_outer].ds[ib_inner].y;
#endif
    }
    return blk;
}

void block_b_to_shmem(block_b_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    const ivec4 v = in_bounds ? blk.qs : ivec4(0);
    buf_b_qs[b_shmem_idx(buf_ib, ks, loadr)] = uvec4(v);
    if (!INTEL_XE && loadr == 0) {
        buf_b_d[ks * BN + buf_ib] = in_bounds ? float(blk.d) : 0.0f;
#ifdef HAS_MIN
        buf_b_s[ks * BN + buf_ib] = in_bounds ? float(blk.s) : 0.0f;
#endif
    }
}

// each of the 2 loaders of a column stores 2 of the 4 blocks
void block_b_scale_to_shmem(f16vec2 ds, uint buf_ib, uint k, bool in_bounds) {
    buf_b_d[k * BN + buf_ib] = in_bounds ? float(ds.x) : 0.0f;
#ifdef HAS_MIN
    buf_b_min[buf_ib * MIN_K + min_slot + k] = in_bounds ? ds.y : float16_t(0.0);
#endif
}

#ifdef HAS_MIN
// the first B_SCALE_STEP slots are written by block_b_scale_to_shmem
void clear_b_min(uint buf_ib, uint loadr) {
    const uint count = (MIN_K - B_SCALE_STEP) / 2;
    [[unroll]] for (uint i = 0; i < count; i++) {
        buf_b_min[buf_ib * MIN_K + B_SCALE_STEP + loadr * count + i] = float16_t(0.0);
    }
}
#endif

// ===== Framework macros =====

#ifdef MUL_MAT_ID
#define B_IB_CALC                                                                               \
            const u16vec2 row_idx = row_ids[buf_ib];                                            \
            const uint ib = pos_b_ib + row_idx.y * p.batch_stride_b / BK                        \
                          + (row_idx.x % p.ne11) * p.stride_b / BK;
#else
#define B_IB_CALC                                                                               \
            const uint ib = pos_b_ib + buf_ib * p.stride_b / BK;
#endif

#ifdef MUL_MAT_ID
#define B_COL_USED(col) (!INTEL_XE || (col) < _ne1)
#else
#define B_COL_USED(col) true
#endif

#ifdef A_HEADER
const bool A_PAIR = INTEL_XE;
#define PREFETCH_A_PAIR(blk)                                                                    \
            if (A_PAIR) {                                                                       \
                pre_a_pair[li] = block_a_load_pair(ib, loadr_a);                                \
                if (((blk) / BK) % SUPERBLOCK_STEP == 0) {                                      \
                    pre_a_header[li] = block_a_load_header(ib);                                 \
                }                                                                               \
            }
#define STORE_A_PAIR(blk)                                                                       \
            if (A_PAIR) {                                                                       \
                block_a_pair_to_shmem(pre_a_pair[li], ((blk) / BK) % SUPERBLOCK_STEP, buf_ib, loadr_a); \
                if (((blk) / BK) % SUPERBLOCK_STEP == 0) {                                      \
                    block_a_header_to_shmem(pre_a_header[li], buf_ib, loadr_a);                 \
                }                                                                               \
            }
#else
const bool A_PAIR = false;
#define PREFETCH_A_PAIR(blk)
#define STORE_A_PAIR(blk)
#endif

#ifdef HAS_MIN
#define CLEAR_B_MIN if (min_clear) { clear_b_min(buf_ib, loadr_b); }
#else
#define CLEAR_B_MIN
#endif

#define PREFETCH_BLOCK(blk)                                                                     \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            const uint ib = pos_a_ib + buf_ib * p.stride_a / BK;                                \
            PREFETCH_A_PAIR(blk)                                                                \
            [[unroll]] for (uint ks = 0; ks < BK_STEP && !A_PAIR; ks++) {                       \
                /* a k step past end_k re-reads an in-bounds block; its scale is zeroed below */ \
                const uint ib_k = ((blk) + ks * BK < end_k) ? (ib + ks) : ib;                   \
                pre_a[li * BK_STEP + ks] = block_a_load(ib_k, loadr_a);                         \
            }                                                                                   \
        }                                                                                       \
    }                                                                                           \
    [[unroll]] for (uint li = 0; li < B_LOADS; li++) {                                          \
        const uint buf_ib = loadc_b + li * loadstride_b;                                        \
        if (buf_ib < BN && B_COL_USED(buf_ib)) {                                                \
            B_IB_CALC                                                                           \
            [[unroll]] for (uint i = 0; i < 2 && INTEL_XE; i++) {                               \
                const uint k = loadr_b * 2 + i;                                                 \
                const uint ib_k = ((blk) + k * BK < end_k) ? (ib + k) : ib;                     \
                if (((blk) / BK) % B_SCALE_STEP == 0) {                                         \
                    pre_b_ds[li * 2 + i] = data_b[ib_k / 4].ds[ib_k % 4];                       \
                }                                                                               \
            }                                                                                   \
            [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                                  \
                const uint ib_k = ((blk) + ks * BK < end_k) ? (ib + ks) : ib;                   \
                pre_b[li * BK_STEP + ks] = block_b_load(ib_k / 4, ib_k % 4, loadr_b);          \
            }                                                                                   \
        }                                                                                       \
    }

#ifdef A_HEADER
#define LOAD_AND_STORE_A_PAIR(blk)                                                              \
                block_a_pair_to_shmem(block_a_load_pair(ib, loadr_a), ((blk) / BK) % SUPERBLOCK_STEP, buf_ib, loadr_a); \
                if (((blk) / BK) % SUPERBLOCK_STEP == 0) {                                      \
                    block_a_header_to_shmem(block_a_load_header(ib), buf_ib, loadr_a);          \
                }
#else
#define LOAD_AND_STORE_A_PAIR(blk)
#endif

#define LOAD_AND_STORE_BLOCK(blk)                                                               \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            const uint ib = pos_a_ib + buf_ib * p.stride_a / BK;                                \
            if (A_PAIR) {                                                                       \
                LOAD_AND_STORE_A_PAIR(blk)                                                      \
            } else {                                                                            \
                [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                              \
                    const bool in_bounds = (blk) + ks * BK < end_k;                             \
                    const uint ib_k = in_bounds ? (ib + ks) : ib;                               \
                    block_a_to_shmem(block_a_load(ib_k, loadr_a), buf_ib, ks, loadr_a, in_bounds); \
                }                                                                               \
            }                                                                                   \
        }                                                                                       \
    }                                                                                           \
    [[unroll]] for (uint li = 0; li < B_LOADS; li++) {                                          \
        const uint buf_ib = loadc_b + li * loadstride_b;                                        \
        if (buf_ib < BN && B_COL_USED(buf_ib)) {                                                \
            B_IB_CALC                                                                           \
            if (((blk) / BK) % B_SCALE_STEP == 0) {                                             \
                CLEAR_B_MIN                                                                     \
                [[unroll]] for (uint i = 0; i < 2; i++) {                                       \
                    const uint k = loadr_b * 2 + i;                                             \
                    const bool in_bounds = (blk) + k * BK < end_k;                              \
                    const uint ib_k = in_bounds ? (ib + k) : ib;                                \
                    block_b_scale_to_shmem(data_b[ib_k / 4].ds[ib_k % 4], buf_ib, k, in_bounds); \
                }                                                                               \
            }                                                                                   \
            [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                                  \
                const bool in_bounds = (blk) + ks * BK < end_k;                                 \
                const uint ib_k = in_bounds ? (ib + ks) : ib;                                   \
                block_b_to_shmem(block_b_load(ib_k / 4, ib_k % 4, loadr_b), buf_ib, ks, loadr_b, in_bounds); \
            }                                                                                   \
        }                                                                                       \
    }

#define STORE_BLOCK_TO_LDS(blk)                                                                 \
    [[unroll]] for (uint li = 0; li < A_LOADS; li++) {                                          \
        const uint buf_ib = loadc_a + li * loadstride_a;                                        \
        if (buf_ib < BM) {                                                                      \
            STORE_A_PAIR(blk)                                                                   \
            [[unroll]] for (uint ks = 0; ks < BK_STEP && !A_PAIR; ks++) {                       \
                const bool in_bounds = (blk) + ks * BK < end_k;                                 \
                block_a_to_shmem(pre_a[li * BK_STEP + ks], buf_ib, ks, loadr_a, in_bounds);     \
            }                                                                                   \
        }                                                                                       \
    }                                                                                           \
    [[unroll]] for (uint li = 0; li < B_LOADS; li++) {                                          \
        const uint buf_ib = loadc_b + li * loadstride_b;                                        \
        if (buf_ib < BN && B_COL_USED(buf_ib)) {                                                \
            if (INTEL_XE && ((blk) / BK) % B_SCALE_STEP == 0) {                                 \
                CLEAR_B_MIN                                                                     \
                [[unroll]] for (uint i = 0; i < 2; i++) {                                       \
                    const uint k = loadr_b * 2 + i;                                             \
                    block_b_scale_to_shmem(pre_b_ds[li * 2 + i], buf_ib, k, (blk) + k * BK < end_k); \
                }                                                                               \
            }                                                                                   \
            [[unroll]] for (uint ks = 0; ks < BK_STEP; ks++) {                                  \
                const bool in_bounds = (blk) + ks * BK < end_k;                                 \
                block_b_to_shmem(pre_b[li * BK_STEP + ks], buf_ib, ks, loadr_b, in_bounds);     \
            }                                                                                   \
        }                                                                                       \
    }
