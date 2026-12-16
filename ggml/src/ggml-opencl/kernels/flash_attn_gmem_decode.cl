// Flash attention for few query rows (decode). One dispatch, no separate merge kernel.
//
// A job is one KV head x one chunk of keys. One subgroup streams whole rows of K and V, so each load covers a contiguous range.
//   KQ:     a lane holds a slice of a K row. Partial sums are folded by shuffles until each lane has its own key.
//   PV:     a lane holds a slice of a V row.
//   merge:  the chunks of a head are the leaves of a tree. The last child that reaches a node takes the others in and goes on, the rest stop.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#pragma OPENCL EXTENSION cl_qcom_reqd_sub_group_size : enable

// Set by the host: DK, DV, R (rows per job, 2 or 4)
#define KIDS  8             // children of a merge node
#define SG    64
#define KL    (DK/8)        // lanes per K row
#define VL    (DV/8)
#define KPL   (SG/KL)       // keys per K load
#define VPL   (SG/VL)
#define EACH_4(F) F(0) F(1) F(2) F(3)
// The compiler assumes that no float is Inf or NaN, so keep them out of the arithmetic.
#define LOWEST (-1e30f)     // start of a maximum
#define HIDDEN (-2e30f)     // score of a hidden cell, its weight is 0 for any maximum
#define WORDS  (R*(DV + 2)) // floats per partial: max, sum, O

// Rows are vector components: a loop over an array of rows ends up in private memory.
#if R == 2
#define rows_t float2
#define EACH_R(F) F(0, .s0) F(1, .s1)
#elif R == 4
#define rows_t float4
#define EACH_R(F) F(0, .s0) F(1, .s1) F(2, .s2) F(3, .s3)
#endif

#define LD(m, i) (half8)(read_imageh(m, i), read_imageh(m, (i) + 1))
#define DOT(a, b) dot((a).lo*(b).lo + (a).hi*(b).hi, (float4)(1.0f))

// Adds the halves of two partial sums. A lane with the distance bit set keeps b, the others keep a.
inline rows_t fold(rows_t a, rows_t b, uint dist) {
    const bool hi = (get_sub_group_local_id() & dist) != 0;
    const rows_t send = hi ? a : b;
    rows_t keep = hi ? b : a;
#define F(r, c) keep c += sub_group_shuffle_xor(send c, dist);
    EACH_R(F)
#undef F
    return keep;
}

// Partial sums of N loads, each folded over N lanes.
#define KQ_ARGS read_only image1d_buffer_t k, int at, int step, int last, int key, const float8 * q
inline rows_t kq4(KQ_ARGS) {
    const int row = get_sub_group_local_id()/KL;
#define F(i) const half8 x##i = LD(k, at + min(key + i*KPL + row, last)*step);
    EACH_4(F)
#undef F
    float8 f;
    rows_t s0, s1, s2, s3;
#define G0(r, c) s0 c = DOT(q[r], f);
#define G1(r, c) s1 c = DOT(q[r], f);
#define G2(r, c) s2 c = DOT(q[r], f);
#define G3(r, c) s3 c = DOT(q[r], f);
    f = convert_float8(x0); EACH_R(G0)
    f = convert_float8(x1); EACH_R(G1)
    f = convert_float8(x2); EACH_R(G2)
    f = convert_float8(x3); EACH_R(G3)
    return fold(fold(s0, s1, 1), fold(s2, s3, 1), 2);
}
#define KQ_N(name, half_, n) inline rows_t name(KQ_ARGS) { \
    const rows_t a = half_(k, at, step, last, key, q); \
    return fold(a, half_(k, at, step, last, key + n/2*KPL, q), n/2); }
KQ_N(kq8,  kq4,  8)
KQ_N(kq16, kq8,  16)
KQ_N(kq32, kq16, 32)
KQ_N(kq64, kq32, 64)
#if KL == 8
#define KQ kq8
#elif KL == 16
#define KQ kq16
#elif KL == 32
#define KQ kq32
#elif KL == 64
#define KQ kq64
#endif

__attribute__((qcom_reqd_sub_group_size("half")))
__attribute__((reqd_work_group_size(SG, 1, 1)))
kernel void kernel_flash_attn_gmem_decode(
        global const char * q_void, ulong q_off, ulong q_row, ulong q_head,
        read_only image1d_buffer_t k, int k_cell, int k_head,
        read_only image1d_buffer_t v, int v_cell, int v_head,
        global const char * m_void, ulong m_off, ulong m_row,
        global const char * s_void, ulong s_off,
        global char * o_void, ulong o_off, ulong o_head, ulong o_row,
        global float * part, global atomic_uint * node,
        int n_q, int n_kv, int hk, int gqa, int chunk_keys, int n_chunk, int slots, float scale, int has_mask, int has_sinks,
        local rows_t * P) {
    const int id    = get_sub_group_local_id();
    const int job   = get_group_id(0);
    const int n_set = (n_q*gqa + R - 1)/R;
    // jobs that read the same cells are next to each other
    const int row0  = job % n_set * R;
    const int head  = job / n_set % hk;
    const int chunk = job / n_set / hk;
    const int set   = head*n_set + job % n_set;
    const int first = chunk*chunk_keys;
    const int keys  = min(chunk_keys, n_kv - first);
    const int last  = keys - 1;

    // A row is (token, head in the group of the KV head).
#define ROW(r) min(row0 + r, n_q*gqa - 1)
#define TOK(r) (ROW(r) / gqa)
#define HD(r)  (head*gqa + ROW(r) % gqa)
    const int kc = id%KL;
    float8 q[R];
#define F(r, c) q[r] = vload8(kc, (global const float *)(q_void + q_off + TOK(r)*q_row + HD(r)*q_head))*scale;
    EACH_R(F)
#undef F

    // Scores. Lane id ends with key (id%KL)*KPL + id/KL of each block.
    const int my  = (id%KL)*KPL + id/KL;
    const int kat = first*k_cell + head*k_head + kc*2;
    rows_t top = LOWEST;
    ulong hidden = 0;   // blocks of 64 keys that no row sees, the first 64 blocks only
    for (int b = 0; b < keys; b += 64) {
        const int key = b + my;
        if (has_mask) {
            bool seen = false;
            if (key <= last) {
#define F(r, c) seen |= ((global const ushort *)(m_void + m_off + TOK(r)*m_row))[first + key] != 0xFC00;
                EACH_R(F)
#undef F
            }
            if (!sub_group_any(seen)) {
                hidden |= b < 64*64 ? 1ul << b/64 : 0;
                if (key <= last) {
                    P[key] = HIDDEN;
                }
                continue;
            }
        }
        rows_t x = KQ(k, kat, k_cell, last, b, q);
        if (key <= last) {
            if (has_mask) {
                // the score of a hidden cell can be anything
#define F(r, c) { const ushort m = ((global const ushort *)(m_void + m_off + TOK(r)*m_row))[first + key]; x c = m == 0xFC00 ? HIDDEN : x c + convert_float(as_half(m)); }
                EACH_R(F)
#undef F
            }
            top = max(top, x);
            P[key] = x;
        }
    }
#define F(r, c) top c = sub_group_reduce_max(top c);
    EACH_R(F)
#undef F
    barrier(CLK_LOCAL_MEM_FENCE);

    // Weighted values. Lane id works on slice id%VL of the rows n*VPL + id/VL.
    const int vc  = id%VL;
    const int vat = first*v_cell + head*v_head + vc*2;
    float8 o[R];
    rows_t sum = 0;
#define F(r, c) o[r] = 0;
    EACH_R(F)
#undef F
    for (int b = 0; b < keys; b += 4*VPL) {
        if (b < 64*64 && hidden >> b/64 & 1) {
            continue;
        }
#define F(i) const int k##i = b + i*VPL + id/VL; const half8 x##i = LD(v, vat + min(k##i, last)*v_cell);
        EACH_4(F)
#undef F
        rows_t w;
        float8 f;
        // a hidden cell can hold NaN: clear it with integer operations, the compiler can undo a float select
#define G(r, c) o[r] = mad(f, (float8)(w c), o[r]);
#define F(i) \
        w    = k##i <= last ? native_exp(P[k##i] - top) : (rows_t)(0.0f); \
        sum += w; \
        f    = convert_float8(as_half8(as_short8(x##i) & (short8)(dot(w, (rows_t)(1.0f)) > 0 ? -1 : 0))); \
        EACH_R(G)
        EACH_4(F)
#undef F
#undef G
    }
    // every key was seen by VL lanes
#define F(r, c) sum c = sub_group_reduce_add(sum c)*(1.0f/VL);
    EACH_R(F)
#undef F
#define S(r, i) o[r].s##i += sub_group_shuffle_xor(o[r].s##i, DIST);
#define G(r, c) S(r, 0) S(r, 1) S(r, 2) S(r, 3) S(r, 4) S(r, 5) S(r, 6) S(r, 7)
#if VL <= 8
#define DIST 8
    EACH_R(G)
#undef DIST
#endif
#if VL <= 16
#define DIST 16
    EACH_R(G)
#undef DIST
#endif
#if VL <= 32
#define DIST 32
    EACH_R(G)
#undef DIST
#endif
#undef G
#undef S

    int at = chunk, width = n_chunk, level = 0;
    while (width > 1) {
        const int up   = at/KIDS;
        const int kids = min(KIDS, width - up*KIDS);
        if (kids > 1) {
            global float * mine = part + (ulong)(set*slots + level + at)*WORDS;
            if (id < VL) {
#define F(r, c) vstore8(o[r], r*VL + vc, mine + R*2);
                EACH_R(F)
#undef F
            }
            if (id == 0) {
#define F(r, c) mine[r] = top c; mine[R + r] = sum c;
                EACH_R(F)
#undef F
            }
            work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
            global atomic_uint * count = node + set*slots + level + up;
            uint seen = 0;
            if (id == 0) {
                seen = atomic_fetch_add_explicit(count, 1, memory_order_acq_rel, memory_scope_device);
                if (seen == kids - 1) {
                    atomic_store_explicit(count, 0, memory_order_relaxed, memory_scope_device);
                }
            }
            seen = sub_group_broadcast(seen, 0);
            if (seen != kids - 1) {
                return;
            }
            work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
            for (int i = up*KIDS; i < up*KIDS + kids; ++i) {
                if (i == at) {
                    continue;
                }
                global const float * kid = part + (ulong)(set*slots + level + i)*WORDS;
                rows_t t, s;
#define F(r, c) t c = kid[r]; s c = kid[R + r];
                EACH_R(F)
#undef F
                const rows_t m  = max(t, top);
                const rows_t wa = native_exp(top - m);
                const rows_t wb = native_exp(t - m);
                sum = sum*wa + s*wb;
#define F(r, c) o[r] = o[r]*wa c + vload8(r*VL + vc, kid + R*2)*wb c;
                EACH_R(F)
#undef F
                top = m;
            }
        }
        level += width;
        width  = (width + KIDS - 1)/KIDS;
        at     = up;
    }

    if (id < VL) {
        rows_t w = 1;
        if (has_sinks) {
            rows_t t;
#define F(r, c) t c = ((global const float *)(s_void + s_off))[HD(r)];
            EACH_R(F)
#undef F
            const rows_t m = max(t, top);
            w   = native_exp(top - m);
            sum = sum*w + native_exp(t - m);
        }
        w = select((rows_t)(0.0f), w/sum, sum > 0);
#define F(r, c) if (row0 + r < n_q*gqa) vstore8(o[r]*w c, vc, (global float *)(o_void + o_off + TOK(r)*o_row + HD(r)*o_head));
        EACH_R(F)
#undef F
    }
}
