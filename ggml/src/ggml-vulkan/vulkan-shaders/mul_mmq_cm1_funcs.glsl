// Loads and stores of the cm1 int8 coopmat path. The weights are decoded when they are loaded, and stored in shared memory as int8
// in their order in the row. See int8_decode.glsl for the types.

// 8 values of an A block per thread, and the scales of the block
struct block_a_prefetch {
    uvec2 qs;
    vec2 scales;    // the scale and the min, or the scales of the first and second 16 values
};

block_a_prefetch block_a_load(uint ib, uint loadr) {
    const uint block = block_of(ib), group = group_of(ib);

    block_a_prefetch blk;
    blk.qs = decode_a(block, group, loadr);
    // Only the threads with loadr == 0 need the scales, but a branch would make them wait here for the loads.
#if defined(SCALES16)
    blk.scales = vec2(scale16_a(block, group * 2), scale16_a(block, group * 2 + 1));
#elif defined(HAS_MIN)
    blk.scales = vec2(scale_a(block, group), min_a(block, group));
#else
    blk.scales = vec2(scale_a(block, group), 0.0);
#endif
    return blk;
}

void block_a_to_shmem(block_a_prefetch blk, uint buf_ib, uint ks, uint loadr, bool in_bounds) {
    buf_a_qs[a_shmem_idx(buf_ib, ks, word_index(loadr, 0))] = blk.qs.x;
    buf_a_qs[a_shmem_idx(buf_ib, ks, word_index(loadr, 1))] = blk.qs.y;

    if (loadr == 0) {
        const vec2 scales = in_bounds ? blk.scales : vec2(0.0);
#if defined(SCALES16)
        buf_a_d[(ks * KSCALES    ) * BM + buf_ib] = scales.x;
        buf_a_d[(ks * KSCALES + 1) * BM + buf_ib] = scales.y;
#elif defined(HAS_MIN)
        buf_a_dm[ks * BM + buf_ib] = scales;
#if !defined(A_HEADER)
        if (XE2) {
            buf_a_min[buf_ib * MIN_K + min_slot + ks] = float16_t(scales.y);
        }
#endif
#else
        buf_a_d[ks * BM + buf_ib] = scales.x;
#endif
    }
}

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
    if (!XE2) {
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
    if (!XE2 && loadr == 0) {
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
#define B_COL_USED(col) (!XE2 || (col) < _ne1)
#else
#define B_COL_USED(col) true
#endif

#ifdef A_HEADER
const bool A_PAIR = XE2;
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
            [[unroll]] for (uint i = 0; i < 2 && XE2; i++) {                                    \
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
            if (XE2 && ((blk) / BK) % B_SCALE_STEP == 0) {                                      \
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
