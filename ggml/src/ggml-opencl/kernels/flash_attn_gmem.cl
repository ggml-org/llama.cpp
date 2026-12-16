// Flash attention prefill in one kernel. All state between the steps lives in a scratch slot in on-chip global memory.
//
// A row is one (query, head in the KV group) pair. A workgroup owns ROWS rows of one KV head and its own scratch slot.
// Before the tiles: a factor for each channel of Q and its inverse for K, then Q to int8.
// For each tile of 256 keys:
//   scan:    find the keys that any row can see, skip the tile if there are none
//   pack:    K and V to int8, shared by all rows of the workgroup
//   KQ:      a subgroup owns RQ rows, a lane owns 4 keys; the Q words come from other lanes by shuffle
//   softmax: for each block of 32 keys, uint8 P and the block maximum and sum
//   state:   new row maximum and sum, and the weight of each block
//   PV:      a subgroup owns 256 rows x 8 columns, a lane owns 4 rows; the V words come from other lanes by shuffle
//
// With few workgroups, the host splits the keys of each block of rows between n_split workgroups of the same dispatch.
// Each split leaves its row maximum, row sum and sum of P*V in its slot. The last split to finish merges them and writes the output.
// A counter in device memory finds the last split, because atomics on on-chip global memory are not defined.

#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#pragma OPENCL EXTENSION cl_khr_subgroup_shuffle : enable
#pragma OPENCL EXTENSION cl_khr_integer_dot_product : enable

// The host sets DK, DV, GQA (query heads per KV head), ROWS, NSG (subgroups per workgroup) and SLOT (words per slot).

#define RQ    8                         // rows per KQ unit
#define SG    64
#define KEYS  256
#define BLKS  (KEYS/32)
#define KB    ((DK + 31)/32)
#define VB    ((DV + 7)/8)
#define RL    4                         // rows per lane in the PV step
#define PR    (SG*RL)                   // rows per PV unit
#define PARTS (ROWS/PR)
#define UNITS (ROWS/RQ)
#define NEG   (-1.0e30f)

// Scratch slot, in 4 byte words.
// The last index is the lane that reads the item, so one load of a subgroup covers a contiguous range.
#define K8   0                          // [KB][8][64 lanes] uint4, lane = key/4
#define KS   (K8 + KB*SG*32)            // [KB][64 lanes] half4
#define V8   (KS + KB*SG*2)             // [BLKS][VB][8 columns][8 words]
#define VS   (V8 + BLKS*VB*64)          // [BLKS][VB][8 columns]
#define P8   (VS + BLKS*VB*8)           // [PARTS][BLKS][RL][2][64 lanes] uint4, lane = row/RL
#define BM   (P8 + ROWS*SG)             // [PARTS][2][BLKS][64 lanes] float4, block maximum (later block weight), then block sum
#define Q8   (BM + ROWS*BLKS*2)         // [UNITS][KB][RQ rows][8 words]
#define QS   (Q8 + ROWS*KB*8)           // [UNITS][KB][RQ rows]
#define ACC  (QS + ROWS*KB)             // [PARTS][VB][8 columns][64 lanes] float4, sum of P*V
#define ST   (ACC + ROWS*VB*8)          // [3][PARTS][64 lanes] float4, row maximum, row sum, rescale factor of ACC
#define SC   (ST + ROWS*3)              // [ROWS][256 keys] half, scores
#define SEEN (SC + ROWS*KEYS/2)         // [NSG][64 lanes]
#define VIS  (SEEN + NSG*SG)            // [BLKS]
#define EQ   (VIS + 64)                 // [2][KB][8 lanes] float4, channel factors of Q, then of K
#define MK   SC                         // [KB][8][64 lanes] float4, partial channel maxima of K, in a part that is free at that time
#define MQ   P8                         // the same for Q
#if DK > 512
#error the partial maxima do not fit
#endif
#if SLOT != EQ + KB*64
#error the host and the kernel disagree on the slot size
#endif

// Registers are scarce, and the compiler computes the expressions of all steps before the tile loop and keeps them.
// So each step gets its own zero (t is far below 2^20) and derives its indices and addresses from that.
#define STEP_VARS(n) \
    const int zero = t >> (20 + n); \
    const int id   = (get_local_id(0) + zero) % SG; \
    const int sg   = (get_local_id(0) + zero) / SG; \
    const int hk   = hk0 + zero; \
    const int row0 = row00 + zero; \
    global uint  * s  = scratch + (size_t) (job + zero)*SLOT; \
    global float * sf = (global float *) s; \
    global half  * sh = (global half *) s

#define FENCE() barrier(CLK_GLOBAL_MEM_FENCE)
#define SHUFFLE4(x, n) (float4)(sub_group_shuffle_xor(x.s0, n), sub_group_shuffle_xor(x.s1, n), sub_group_shuffle_xor(x.s2, n), sub_group_shuffle_xor(x.s3, n))

inline uint pack4(float4 x) {
    return as_uint(convert_char4_sat_rte(x));
}

inline uint pack4u(float4 x) {
    return as_uint(convert_uchar4_sat_rte(x*255.0f));
}

inline float amax4(float4 x) {
    const float4 a = fabs(x);
    const float2 b = max(a.lo, a.hi);
    return max(b.x, b.y);
}

__attribute__((reqd_work_group_size(SG*NSG, 1, 1)))
kernel void kernel_flash_attn_gmem(
        global const char * q, ulong off_q, ulong q_nb1, ulong q_nb2,
        read_only image1d_buffer_t k, int k_nb1, int k_nb2,    // strides in half4 texels
        read_only image1d_buffer_t v, int v_nb1, int v_nb2,
        global const char * mask, ulong off_mask, ulong mask_nb1,
        global const char * sinks, ulong off_sinks,
        global char * dst, ulong off_dst, ulong dst_nb1, ulong dst_nb2,
        global uint * scratch, int job0,    // the groups of one dispatch have a slot each
        global atomic_uint * done,          // a counter for each job of a dispatch, 0 before and after
        int n_q, int n_kv, int n_head_kv, int n_split, float scale, int has_mask, int has_sinks
) {
    const int job   = get_group_id(0);
    const int split = (job0 + job) % n_split;
    const int hk0   = (job0 + job) / n_split % n_head_kv;
    const int row00 = (job0 + job) / n_split / n_head_kv*ROWS;
    const int nrow  = n_q*GQA;

    // keys of this split, whole tiles
    const int per  = ((n_kv + KEYS - 1)/KEYS + n_split - 1)/n_split*KEYS;
    const int key0 = split*per;
    const int key1 = min(n_kv, key0 + per);

    q    += off_q;
    dst  += off_dst;
    mask += off_mask;

    // Some models have a few channels with very large values in K, and these take the int8 range from the other channels.
    // Move part of the size of each channel from K to Q, so that both use the range well. The dot product stays the same.
    {
        const int t = 0;
        STEP_VARS(0);
        // maxima of 64 keys that the last row can see and of 64 rows: a lane takes 4 channels, 8 lanes make a block of 32
        #pragma unroll 1
        for (int i = sg; i < KB*8; i += NSG) {
            const int b = i / 8;
            const int c = id % 8;
            const int n = i % 8*8 + id/8;
            const int key = n*n_kv/64;
            const int row = min(row0 + n*(ROWS/64), nrow - 1);
            float4 x = 0.0f, y = 0.0f;
            if (b*32 + c*4 < DK) {
                global const ushort * m = (global const ushort *)(mask + min((row0 + ROWS - 1)/GQA, n_q - 1)*mask_nb1);
                if (!has_mask || m[key] != 0xfc00) {
                    x = fabs(read_imagef(k, hk*k_nb2 + key*k_nb1 + b*8 + c));
                }
                y = fabs(((global const float4 *)(q + (row/GQA)*q_nb1 + (hk*GQA + row%GQA)*q_nb2))[b*8 + c]);
            }
            vstore4(x, i*SG + id, sf + MK);
            vstore4(y, i*SG + id, sf + MQ);
        }
        FENCE();
        #pragma unroll 1
        for (int b = sg; b < KB; b += NSG) {
            float4 x = 0.0f, y = 0.0f;
            #pragma unroll 1
            for (int i = 0; i < 8; ++i) {
                x = max(x, vload4((b*8 + i)*SG + id, sf + MK));
                y = max(y, vload4((b*8 + i)*SG + id, sf + MQ));
            }
            x = max(x, SHUFFLE4(x, 8)); x = max(x, SHUFFLE4(x, 16)); x = max(x, SHUFFLE4(x, 32));
            y = max(y, SHUFFLE4(y, 8)); y = max(y, SHUFFLE4(y, 16)); y = max(y, SHUFFLE4(y, 32));
            // the mean keeps the factor of a quiet channel in range
            float2 z = (float2)(x.x + x.y + x.z + x.w, y.x + y.y + y.z + y.w);
            z += (float2)(sub_group_shuffle_xor(z.x, 1), sub_group_shuffle_xor(z.y, 1));
            z += (float2)(sub_group_shuffle_xor(z.x, 2), sub_group_shuffle_xor(z.y, 2));
            z += (float2)(sub_group_shuffle_xor(z.x, 4), sub_group_shuffle_xor(z.y, 4));
            const float4 f = z.x > 0.0f && z.y > 0.0f ? native_sqrt((x + z.x*(0.1f/32.0f))/(y + z.y*(0.1f/32.0f))) : 1.0f;
            if (id < 8) {
                vstore4(f,        b*8 + id, sf + EQ);
                vstore4(1.0f/f,   (KB + b)*8 + id, sf + EQ);
            }
        }
        FENCE();
    }

    {
        const int t = 0;
        STEP_VARS(0);
        // quantize Q, one scale per 32 values: a lane takes 4 values of 4 rows, 8 lanes make a scale
        #pragma unroll 1
        for (int i = sg; i < ROWS/32*KB; i += NSG) {
            const int b = i % KB;
            const int c = id % 8;
            const float4 f = vload4(b*8 + c, sf + EQ);
            #pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const int r   = i/KB*32 + j*8 + id/8;
                const int row = min(row0 + r, nrow - 1);
                global const float4 * src = (global const float4 *)(q + (row/GQA)*q_nb1 + (hk*GQA + row%GQA)*q_nb2);
                const float4 x = b*32 + c*4 < DK ? src[b*8 + c]*f : 0.0f;
                float m = amax4(x);
                m = max(m, sub_group_shuffle_xor(m, 1));
                m = max(m, sub_group_shuffle_xor(m, 2));
                m = max(m, sub_group_shuffle_xor(m, 4));
                const int at = (r/RQ*KB + b)*RQ + r%RQ;
                s[Q8 + at*8 + c] = pack4(x*(m > 0.0f ? 127.0f/m : 0.0f));
                if (c == 0) {
                    sf[QS + at] = m/127.0f*scale;
                }
            }
        }
        #pragma unroll 1
        for (int i = sg; i < PARTS; i += NSG) {
            vstore4(NEG,  i*SG + id,           sf + ST);
            vstore4(0.0f, (PARTS + i)*SG + id, sf + ST);
        }
        #pragma unroll 1
        for (int i = sg; i < PARTS*VB*8; i += NSG) {
            vstore4(0.0f, i*SG + id, sf + ACC);
        }
    }

    for (int t = key0; t < key1; t += KEYS) {
        // scan: 4 keys per lane, bit j is set when any query sees key j
        {
            STEP_VARS(0);
            const int key = t + 4*id;
            uint bits = key < n_kv && !has_mask ? 15 : 0;
            if (key < n_kv && has_mask) {
                const int q1 = min((row0 + ROWS - 1)/GQA, n_q - 1);
                #pragma unroll 1
                for (int i = row0/GQA + sg*4; i <= q1; i += NSG*4) {
                    ushort4 m[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        m[j] = vload4(0, (global const ushort *)(mask + min(i + j, q1)*mask_nb1) + key);
                    }
                    const int4 on = (convert_int4(m[0] != (ushort4)(0xfc00)) | convert_int4(m[1] != (ushort4)(0xfc00)) |
                                     convert_int4(m[2] != (ushort4)(0xfc00)) | convert_int4(m[3] != (ushort4)(0xfc00))) & (int4)(1, 2, 4, 8);
                    bits |= on.x | on.y | on.z | on.w;
                }
            }
            s[SEEN + sg*SG + id] = bits;
            FENCE();
            // keys seen in each block of 32, one nibble per 4 keys
            if (sg == 0 && id < BLKS) {
                uint x = 0;
                #pragma unroll 1
                for (int g = 0; g < NSG; ++g) {
                    const uint8 n = vload8(g*BLKS + id, s + SEEN) << (uint8)(0, 4, 8, 12, 16, 20, 24, 28);
                    const uint4 n4 = n.lo | n.hi;
                    const uint2 n2 = n4.lo | n4.hi;
                    x |= n2.x | n2.y;
                }
                s[VIS + id] = x;
            }
            FENCE();
            const uint8 v8 = vload8(0, s + VIS);
            const uint4 v4 = v8.lo | v8.hi;
            const uint2 v2 = v4.lo | v4.hi;
            if (!(v2.x | v2.y)) {
                continue;
            }
        }

        // pack K: a lane takes 4 values of 4 keys, 8 lanes make a scale
        {
            STEP_VARS(1);
            #pragma unroll 1
            for (int i = sg; i < KB*BLKS; i += NSG) {
                const int b   = i / BLKS;
                const int blk = i % BLKS;
                const int c   = id % 8;
                const uint on = b*32 + c*4 < DK ? s[VIS + blk] >> id/8 : 0;
                const int at = hk*k_nb2 + (t + blk*32 + id/8)*k_nb1 + b*8 + c;
                const float4 f = vload4((KB + b)*8 + c, sf + EQ);
                float4 x[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    x[j] = on >> j*8 & 1 ? read_imagef(k, at + j*8*k_nb1)*f : 0.0f;
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float m = amax4(x[j]);
                    m = max(m, sub_group_shuffle_xor(m, 1));
                    m = max(m, sub_group_shuffle_xor(m, 2));
                    m = max(m, sub_group_shuffle_xor(m, 4));
                    const int key = blk*32 + j*8 + id/8;
                    s[K8 + ((b*8 + key%4*2 + c/4)*SG + key/4)*4 + c%4] = pack4(x[j]*(m > 0.0f ? 127.0f/m : 0.0f));
                    if (c == 0) {
                        vstore_half(m/127.0f, b*KEYS + key, sh + KS*2);
                    }
                }
            }
        }

        // pack V: a lane takes 4 columns of 8 keys, 4 lanes make a scale
        {
            STEP_VARS(2);
            #pragma unroll 1
            for (int i = sg; i < (VB + 7)/8*BLKS; i += NSG) {
                const int  blk = i % BLKS;
                const int  c   = i / BLKS*16 + id%16;
                if (c < VB*2) {
                    const uint on = c*4 < DV ? s[VIS + blk] >> id/16*8 : 0;
                    const int  at = hk*v_nb2 + (t + blk*32 + id/16*8)*v_nb1 + c;
                    float4 x[8];
                    float4 m = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        x[j] = on >> j & 1 ? read_imagef(v, at + j*v_nb1) : 0.0f;
                        m = max(m, fabs(x[j]));
                    }
                    m = max(m, SHUFFLE4(m, 16));
                    m = max(m, SHUFFLE4(m, 32));
                    const float4 f = select((float4)(0.0f), 127.0f/m, m > 0.0f);
                    global uint * to = s + V8 + (blk*VB*2 + c)*32 + id/16*2;
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const char4 a0 = convert_char4_sat_rte(x[j*4 + 0]*f);
                        const char4 a1 = convert_char4_sat_rte(x[j*4 + 1]*f);
                        const char4 a2 = convert_char4_sat_rte(x[j*4 + 2]*f);
                        const char4 a3 = convert_char4_sat_rte(x[j*4 + 3]*f);
                        to[ 0 + j] = as_uint((char4)(a0.x, a1.x, a2.x, a3.x));
                        to[ 8 + j] = as_uint((char4)(a0.y, a1.y, a2.y, a3.y));
                        to[16 + j] = as_uint((char4)(a0.z, a1.z, a2.z, a3.z));
                        to[24 + j] = as_uint((char4)(a0.w, a1.w, a2.w, a3.w));
                    }
                    if (id < 16) {
                        vstore4(m/127.0f, blk*VB*2 + c, sf + VS);
                    }
                }
            }
        }
        FENCE();

        // KQ
        {
            STEP_VARS(3);
            #pragma unroll 1
            for (int u = sg; u < UNITS && row0 + u*RQ < nrow; u += NSG) {
                float4 acc[RQ];
                #pragma unroll
                for (int r = 0; r < RQ; ++r) {
                    acc[r] = 0.0f;
                }
                #pragma unroll 1
                for (int b = 0; b < KB; ++b) {
                    global const uint4 * kw = (global const uint4 *)(s + K8) + b*8*SG + id;
                    const uint16 w0 = (uint16)(kw[0*SG], kw[1*SG], kw[2*SG], kw[3*SG]);
                    const uint16 w1 = (uint16)(kw[4*SG], kw[5*SG], kw[6*SG], kw[7*SG]);
                    const float4 ks = vload_half4(b*SG + id, sh + KS*2);
                    const uint   qw = s[Q8 + (u*KB + b)*SG + id];
                    const float  qs = sf[QS + (u*KB + b)*RQ + id%RQ];
                    #pragma unroll
                    for (int r = 0; r < RQ; ++r) {
                        int4 raw = 0;
                        #define STEP(j) { \
                            const uint a = sub_group_shuffle(qw, r*8 + j); \
                            raw.x = dot_acc_sat_4x8packed_ss_int(w0.lo.s##j, a, raw.x); \
                            raw.y = dot_acc_sat_4x8packed_ss_int(w0.hi.s##j, a, raw.y); \
                            raw.z = dot_acc_sat_4x8packed_ss_int(w1.lo.s##j, a, raw.z); \
                            raw.w = dot_acc_sat_4x8packed_ss_int(w1.hi.s##j, a, raw.w); }
                        STEP(0) STEP(1) STEP(2) STEP(3) STEP(4) STEP(5) STEP(6) STEP(7)
                        acc[r] += convert_float4(raw)*(ks*sub_group_shuffle(qs, r));
                    }
                }
                STEP_VARS(8);
                global half4 * to = (global half4 *)(sh + SC*2) + (u + zero)*RQ*SG + id;
                #pragma unroll
                for (int r = 0; r < RQ; ++r) {
                    to[r*SG] = convert_half4(acc[r]);
                }
            }
        }
        FENCE();

        // softmax of each block of 32 keys: a lane takes 16 keys, 2 lanes make a block, 16 lanes make a row
        {
            STEP_VARS(4);
            const int key = t + id%16*16;
            #pragma unroll 1
            for (int g = sg*4; g < ROWS && row0 + g < nrow; g += NSG*4) {
                const int r = g + id/16;
                float8 x0 = NEG, x1 = NEG;
                if (key < n_kv) {
                    global const uint4 * from = (global const uint4 *)(s + SC) + r*32 + id%16*2;
                    x0 = convert_float8(as_half8(from[0]));
                    x1 = convert_float8(as_half8(from[1]));
                    if (has_mask) {
                        const int row = min(row0 + r, nrow - 1);
                        global const uint * m = (global const uint *)(mask + (row/GQA)*mask_nb1) + key/2;
                        x0 += convert_float8(as_half8(vload4(0, m)));
                        x1 += convert_float8(as_half8(vload4(1, m)));
                    }
                }
                const float8 m8 = max(x0, x1);
                const float4 m4 = max(m8.lo, m8.hi);
                const float2 m2 = max(m4.lo, m4.hi);
                float m = max(max(m2.x, m2.y), NEG);
                m = max(m, sub_group_shuffle_xor(m, 1));
                const float8 p0 = m > NEG ? native_exp(x0 - m) : 0.0f;
                const float8 p1 = m > NEG ? native_exp(x1 - m) : 0.0f;
                const float8 z8 = p0 + p1;
                const float4 z4 = z8.lo + z8.hi;
                float z = z4.x + z4.y + z4.z + z4.w;
                z += sub_group_shuffle_xor(z, 1);
                const int part = r / PR;
                const int blk  = id%16/2;
                const int at   = ((part*BLKS + blk)*RL*2 + r%RL*2 + id%2)*SG + r%PR/RL;
                vstore4((uint4)(pack4u(p0.lo), pack4u(p0.hi), pack4u(p1.lo), pack4u(p1.hi)), at, s + P8);
                if (id % 2 == 0) {
                    sf[BM + (part*2*BLKS + blk)*PR + r%PR]        = m;
                    sf[BM + (part*2*BLKS + BLKS + blk)*PR + r%PR] = z;
                }
            }
        }
        FENCE();

        // state: exponents are relative to the new row maximum
        {
            STEP_VARS(5);
            #pragma unroll 1
            for (int i = sg; i < PARTS && row0 + i*PR < nrow; i += NSG) {
                global float4 * st = (global float4 *)(sf + ST) + i*SG + id;
                global float4 * bm = (global float4 *)(sf + BM) + i*2*BLKS*SG + id;
                const float4 m0 = st[0];
                float4 m = m0;
                #pragma unroll 1
                for (int b = 0; b < BLKS; ++b) {
                    m = max(m, bm[b*SG]);
                }
                const float4 ref = select((float4)(0.0f), m, m > NEG);
                const float4 f   = native_exp(m0 - ref);
                float4 z = st[PARTS*SG]*f;
                #pragma unroll 1
                for (int b = 0; b < BLKS; ++b) {
                    const float4 w = native_exp(bm[b*SG] - ref);
                    z += w*bm[(BLKS + b)*SG];
                    bm[b*SG] = w*(1.0f/255.0f);
                }
                st[0]          = m;
                st[PARTS*SG]   = z;
                st[PARTS*SG*2] = f;
            }
        }
        FENCE();

        // PV
        {
            STEP_VARS(6);
            #pragma unroll 1
            for (int c = sg; c < PARTS*VB && row0 + c/VB*PR < nrow; c += NSG) {
                const int cb   = c % VB;
                const int part = c / VB;
                float4 acc[8];
                {
                    global const float4 * from = (global const float4 *)(sf + ACC) + c*8*SG + id;
                    const float4 f = vload4((2*PARTS + part)*SG + id, sf + ST);
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        acc[j] = from[j*SG]*f;
                    }
                }
                #pragma unroll 1
                for (int b = 0; b < BLKS; ++b) {
                    if (!s[VIS + b]) {
                        continue;
                    }
                    global const uint4 * pw = (global const uint4 *)(s + P8) + (part*BLKS + b)*RL*2*SG + id;
                    const uint16 p0 = (uint16)(pw[0*SG], pw[1*SG], pw[2*SG], pw[3*SG]);
                    const uint16 p1 = (uint16)(pw[4*SG], pw[5*SG], pw[6*SG], pw[7*SG]);
                    const float4 w  = vload4((part*2*BLKS + b)*SG + id, sf + BM);
                    const uint   vw = s[V8 + (b*VB + cb)*SG + id];
                    const float  vs = sf[VS + (b*VB + cb)*8 + id%8];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        int4 raw = 0;
                        #define STEP_PV(i) { \
                            const uint a = sub_group_shuffle(vw, j*8 + i); \
                            raw.x = dot_acc_sat_4x8packed_su_int(a, p0.lo.s##i, raw.x); \
                            raw.y = dot_acc_sat_4x8packed_su_int(a, p0.hi.s##i, raw.y); \
                            raw.z = dot_acc_sat_4x8packed_su_int(a, p1.lo.s##i, raw.z); \
                            raw.w = dot_acc_sat_4x8packed_su_int(a, p1.hi.s##i, raw.w); }
                        STEP_PV(0) STEP_PV(1) STEP_PV(2) STEP_PV(3) STEP_PV(4) STEP_PV(5) STEP_PV(6) STEP_PV(7)
                        acc[j] += convert_float4(raw)*(w*sub_group_shuffle(vs, j));
                    }
                }
                STEP_VARS(7);
                global float4 * to = (global float4 *)(sf + ACC) + (c + zero)*8*SG + id;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    to[j*SG] = acc[j];
                }
            }
        }
        FENCE();
    }

    // the values from before the tile loop are computed again from zero, see STEP_VARS
    if (n_split > 1) {
        const int t = n_kv;
        STEP_VARS(9);
        const uint last = n_split - 1 + zero;
        work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
        if (get_local_id(0) == 0) {
            global atomic_uint * count = done + (job + zero)/n_split;
            const uint seen = atomic_fetch_add_explicit(count, 1, memory_order_acq_rel, memory_scope_device);
            if (seen == last) {
                atomic_store_explicit(count, 0, memory_order_relaxed, memory_scope_device);
            }
            s[VIS] = seen;
        }
        work_group_barrier(CLK_GLOBAL_MEM_FENCE, memory_scope_device);
        if (s[VIS] != last) {
            return;
        }
    }

    // merge the splits, exponents are relative to the largest row maximum
    {
        const int t = n_kv;
        STEP_VARS(9);
        global const float * first = (global const float *)(scratch + (size_t) (job - (job0 + job + zero) % n_split)*SLOT);
        #pragma unroll 1
        for (int c = sg; c < PARTS*VB && row0 + c/VB*PR < nrow; c += NSG) {
            const int cb   = c % VB;
            const int part = c / VB;
            float4 m = NEG;
            #pragma unroll 1
            for (int i = 0; i < n_split; ++i) {
                m = max(m, vload4(part*SG + id, first + (size_t) i*SLOT + ST));
            }
            float4 z = 0.0f;
            float4 x[8];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                x[j] = 0.0f;
            }
            #pragma unroll 1
            for (int i = 0; i < n_split; ++i) {
                global const float * o = first + (size_t) i*SLOT;
                const float4 w = native_exp(vload4(part*SG + id, o + ST) - m);
                z += w*vload4((PARTS + part)*SG + id, o + ST);
                global const float4 * from = (global const float4 *)(o + ACC) + c*8*SG + id;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    x[j] += from[j*SG]*w;
                }
            }
            const float16 x0 = (float16)(x[0], x[1], x[2], x[3]);
            const float16 x1 = (float16)(x[4], x[5], x[6], x[7]);
            const float8 a[RL] = {
                (float8)(x0.s048c, x1.s048c), (float8)(x0.s159d, x1.s159d), (float8)(x0.s26ae, x1.s26ae), (float8)(x0.s37bf, x1.s37bf),
            };
            const float ms[RL] = { m.x, m.y, m.z, m.w };
            const float zs[RL] = { z.x, z.y, z.z, z.w };
            #pragma unroll
            for (int i = 0; i < RL; ++i) {
                const int row = row0 + part*PR + id*RL + i;
                if (row < nrow) {
                    const int h = hk*GQA + row%GQA;
                    const float m0 = ms[i];
                    float f = zs[i];
                    float g = 1.0f;
                    if (has_sinks) {
                        const float sink = ((global const float *)(sinks + off_sinks))[h];
                        const float m = max(m0, sink);
                        g = exp(m0 - m);
                        f = f*g + exp(sink - m);
                    }
                    const float8 y = f > 0.0f ? a[i]*(g/f) : 0.0f;
                    global float * to = (global float *)(dst + (row/GQA)*dst_nb2 + h*dst_nb1) + cb*8;
                    vstore8(y, 0, to);
                }
            }
        }
    }
}
