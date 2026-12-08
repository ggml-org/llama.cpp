constant bool FC_flash_attn_ext_vec_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 0)]];
constant bool FC_flash_attn_ext_vec_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_VEC + 1)]];
constant bool FC_flash_attn_ext_vec_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 2)]];
constant bool FC_flash_attn_ext_vec_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 3)]];
constant bool FC_flash_attn_ext_vec_has_kvpad [[function_constant(FC_FLASH_ATTN_EXT_VEC + 4)]];

//constant float FC_flash_attn_ext_vec_scale         [[function_constant(FC_FLASH_ATTN_EXT_VEC + 10)]];
//constant float FC_flash_attn_ext_vec_max_bias      [[function_constant(FC_FLASH_ATTN_EXT_VEC + 11)]];
//constant float FC_flash_attn_ext_vec_logit_softcap [[function_constant(FC_FLASH_ATTN_EXT_VEC + 12)]];

constant int32_t FC_flash_attn_ext_vec_ns10 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 20)]];
constant int32_t FC_flash_attn_ext_vec_ns20 [[function_constant(FC_FLASH_ATTN_EXT_VEC + 21)]];
constant int32_t FC_flash_attn_ext_vec_nsg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 22)]];
constant int32_t FC_flash_attn_ext_vec_nwg  [[function_constant(FC_FLASH_ATTN_EXT_VEC + 23)]];
constant int32_t FC_flash_attn_ext_vec_type_k [[function_constant(FC_FLASH_ATTN_EXT_VEC + 24)]];
constant int32_t FC_flash_attn_ext_vec_type_v [[function_constant(FC_FLASH_ATTN_EXT_VEC + 25)]];
constant bool    FC_flash_attn_ext_vec_has_sparse [[function_constant(FC_FLASH_ATTN_EXT_VEC + 5)]];
constant bool    FC_flash_attn_ext_vec_has_rows   [[function_constant(FC_FLASH_ATTN_EXT_VEC + 6)]];

struct block_fa_vec_mixed_k { char dummy; };
struct block_fa_vec_mixed_v { char dummy; };

static inline void fa_vec_dequant_dynamic(int32_t type, device const char * row, short i, thread float4 & reg, threadgroup const half * lut) {
    switch (type) {
        case OP_FLASH_ATTN_EXT_TYPE_F32:
            reg = ((device const float4 *) row)[i];
            break;
        case OP_FLASH_ATTN_EXT_TYPE_F16:
            reg = (float4) ((device const half4 *) row)[i];
            break;
#if defined(GGML_METAL_HAS_BF16)
        case OP_FLASH_ATTN_EXT_TYPE_BF16:
            reg = (float4) ((device const bfloat4 *) row)[i];
            break;
#endif
        case OP_FLASH_ATTN_EXT_TYPE_F8_E4M3: {
            device const uint8_t * q = ((device const uint8_t *) row) + 4*i;
            reg = float4(lut[q[0]], lut[q[1]], lut[q[2]], lut[q[3]]);
            break;
        }
        case OP_FLASH_ATTN_EXT_TYPE_Q4_0:
            dequantize_q4_0_t4((device const block_q4_0 *) row + i/8, i%8, reg);
            break;
        case OP_FLASH_ATTN_EXT_TYPE_Q4_1:
            dequantize_q4_1_t4((device const block_q4_1 *) row + i/8, i%8, reg);
            break;
        case OP_FLASH_ATTN_EXT_TYPE_Q5_0:
            dequantize_q5_0_t4((device const block_q5_0 *) row + i/8, i%8, reg);
            break;
        case OP_FLASH_ATTN_EXT_TYPE_Q5_1:
            dequantize_q5_1_t4((device const block_q5_1 *) row + i/8, i%8, reg);
            break;
        case OP_FLASH_ATTN_EXT_TYPE_Q8_0:
            dequantize_q8_0_t4((device const block_q8_0 *) row + i/8, i%8, reg);
            break;
    }
}

template<typename T, typename block_q, short nl, void (*deq_t4)(device const block_q *, short, thread T &)>
struct fa_vec_dequant {
    static inline void apply(device const char * row, short i, thread T & reg, threadgroup const half * lut) {
        (void) lut;
        deq_t4((device const block_q *) row + i/nl, i%nl, reg);
    }
};

template<short nl, void (*deq_t4)(device const block_f8_e4m3 *, short, thread half4 &)>
struct fa_vec_dequant<half4, block_f8_e4m3, nl, deq_t4> {
    static inline void apply(device const char * row, short i, thread half4 & reg, threadgroup const half * lut) {
        device const block_f8_e4m3 * x = (device const block_f8_e4m3 *) row + i/nl;
        device const uint8_t * q = x->qs + 4*(i%nl);
        reg = half4(lut[q[0]], lut[q[1]], lut[q[2]], lut[q[3]]);
    }
};

template<short nl, void (*deq_t4)(device const block_fa_vec_mixed_k *, short, thread float4 &)>
struct fa_vec_dequant<float4, block_fa_vec_mixed_k, nl, deq_t4> {
    static inline void apply(device const char * row, short i, thread float4 & reg, threadgroup const half * lut) {
        fa_vec_dequant_dynamic(FC_flash_attn_ext_vec_type_k, row, i, reg, lut);
    }
};

template<short nl, void (*deq_t4)(device const block_fa_vec_mixed_v *, short, thread float4 &)>
struct fa_vec_dequant<float4, block_fa_vec_mixed_v, nl, deq_t4> {
    static inline void apply(device const char * row, short i, thread float4 & reg, threadgroup const half * lut) {
        fa_vec_dequant_dynamic(FC_flash_attn_ext_vec_type_v, row, i, reg, lut);
    }
};

template<typename block_q, typename elem_t>
struct fa_vec_needs_f8_lut {
    static inline bool check() {
        return is_same<block_q, block_f8_e4m3>::value && is_same<elem_t, half>::value;
    }
};

template<typename elem_t>
struct fa_vec_needs_f8_lut<block_fa_vec_mixed_k, elem_t> {
    static inline bool check() {
        return FC_flash_attn_ext_vec_type_k == OP_FLASH_ATTN_EXT_TYPE_F8_E4M3;
    }
};

template<typename elem_t>
struct fa_vec_needs_f8_lut<block_fa_vec_mixed_v, elem_t> {
    static inline bool check() {
        return FC_flash_attn_ext_vec_type_v == OP_FLASH_ATTN_EXT_TYPE_F8_E4M3;
    }
};

template<typename block_q>
struct fa_vec_mixed_direct {
    static inline bool is_direct() { return false; }
    static inline float4 load(device const char *, int) { return float4(0.0f); }
};

template<>
struct fa_vec_mixed_direct<block_fa_vec_mixed_k> {
    static inline bool is_direct() {
        return FC_flash_attn_ext_vec_type_k == OP_FLASH_ATTN_EXT_TYPE_F16 ||
               FC_flash_attn_ext_vec_type_k == OP_FLASH_ATTN_EXT_TYPE_F32
#if defined(GGML_METAL_HAS_BF16)
            || FC_flash_attn_ext_vec_type_k == OP_FLASH_ATTN_EXT_TYPE_BF16
#endif
        ;
    }
    static inline float4 load(device const char * base, int off) {
        if (FC_flash_attn_ext_vec_type_k == OP_FLASH_ATTN_EXT_TYPE_F16) {
            return (float4) ((device const half4 *) base)[off];
        } else if (FC_flash_attn_ext_vec_type_k == OP_FLASH_ATTN_EXT_TYPE_F32) {
            return ((device const float4 *) base)[off];
        }
#if defined(GGML_METAL_HAS_BF16)
        else {
            return (float4) ((device const bfloat4 *) base)[off];
        }
#endif
        return float4(0.0f);
    }
};

template<>
struct fa_vec_mixed_direct<block_fa_vec_mixed_v> {
    static inline bool is_direct() {
        return FC_flash_attn_ext_vec_type_v == OP_FLASH_ATTN_EXT_TYPE_F16 ||
               FC_flash_attn_ext_vec_type_v == OP_FLASH_ATTN_EXT_TYPE_F32
#if defined(GGML_METAL_HAS_BF16)
            || FC_flash_attn_ext_vec_type_v == OP_FLASH_ATTN_EXT_TYPE_BF16
#endif
        ;
    }
    static inline float4 load(device const char * base, int off) {
        if (FC_flash_attn_ext_vec_type_v == OP_FLASH_ATTN_EXT_TYPE_F16) {
            return (float4) ((device const half4 *) base)[off];
        } else if (FC_flash_attn_ext_vec_type_v == OP_FLASH_ATTN_EXT_TYPE_F32) {
            return ((device const float4 *) base)[off];
        }
#if defined(GGML_METAL_HAS_BF16)
        else {
            return (float4) ((device const bfloat4 *) base)[off];
        }
#endif
        return float4(0.0f);
    }
};

template<
    typename q_t,   // query types in shared memory
    typename k_t,   // key types in shared memory
    typename v_t,   // value types in shared memory
    typename qk_t,  // Q*K types
    typename s_t,   // soft-max types
    typename o_t,   // attention accumulation types
    typename kd4_t, // key type in device memory
    short nl_k,
    void (*deq_k_t4)(device const kd4_t *, short, thread typename value_type_4<k_t>::type &),
    typename vd4_t, // value type in device memory
    short nl_v,
    void (*deq_v_t4)(device const vd4_t *, short, thread typename value_type_4<v_t>::type &),
    short DK,       // K head size
    short DV,       // V head size
    short NE = 4,   // head elements per thread
    short Q  = OP_FLASH_ATTN_EXT_VEC_NQPSG,  // queries per threadgroup
    short C  = OP_FLASH_ATTN_EXT_VEC_NCPSG>  // cache items per threadgroup

kernel void kernel_flash_attn_ext_vec(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * pad,
        device       char * dst,
        device const char * idx,
        threadgroup  half * shmem_f16 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    using q4_t = typename value_type_4<q_t>::type;
    using k4_t = typename value_type_4<k_t>::type;
    using v4_t = typename value_type_4<v_t>::type;
    using s4_t = typename value_type_4<s_t>::type;
    using o4_t = typename value_type_4<o_t>::type;

    static_assert(DK % 32 == 0, "DK must be divisible by 32");
    static_assert(DV % 32 == 0, "DV must be divisible by 32");

#define NWG  (FC_flash_attn_ext_vec_nwg)
#define NSG  (FC_flash_attn_ext_vec_nsg)

#define NS10 (FC_flash_attn_ext_vec_ns10)
#define NS20 (FC_flash_attn_ext_vec_ns20)

    const short iwg = tgpig[2]%NWG;

    const ushort iq3 = tgpig[2]/NWG;
    const ushort iq2 = tgpig[1];
    const ushort iq1 = tgpig[0];

    constexpr short DK4 = DK/4;
    constexpr short DV4 = DV/4;

    constexpr short PK  = PAD2(DK, 128);
    constexpr short PK4 = PK/4;

    constexpr short PV  = PAD2(DV, 128);
    constexpr short PV4 = PV/4;

    constexpr short NW  = N_SIMDWIDTH;
    constexpr short NL  = NW/NE; // note: this can be adjusted to support different head sizes and simdgroup work loads
    constexpr short SH  = 4*Q*C; // shared memory per simdgroup

    const int SMEM_Q = Q*NSG*PK;
    const int SMEM_S = NSG*SH;
    const int SMEM_O = 2*NSG*Q*PV;
    const int SMEM   = SMEM_Q + SMEM_S + SMEM_O;

    static_assert(DK4 % NL == 0, "DK4 must be divisible by NL");
    static_assert(DV4 % NL == 0, "DV4 must be divisible by NL");

    threadgroup q4_t  * sq4 = (threadgroup q4_t  *) shmem_f16; // holds the query data
    threadgroup s_t   * ss  = (threadgroup s_t   *) (shmem_f16 + SMEM_Q + sgitg*SH); // scratch buffer for attention
    threadgroup s4_t  * ss4 = (threadgroup s4_t  *) (shmem_f16 + SMEM_Q + sgitg*SH); // same as above but in s4_t
    threadgroup half  * sm  = (threadgroup half  *) (shmem_f16 + SMEM_Q + sgitg*SH + 2*Q*C); // scratch buffer for mask
    threadgroup o4_t  * so4 = (threadgroup o4_t  *) (shmem_f16 + SMEM_Q + SMEM_S + 2*sgitg*Q*PV); // scratch buffer for the results

    // sparse indices for the current block
    // note: with kv_rows, the buffer holds the row list of the current slice instead
    threadgroup int * spidx = (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows)
        ? (threadgroup int *) (shmem_f16 + SMEM) + sgitg*C
        : nullptr;

    const bool use_f8_lut =
        fa_vec_needs_f8_lut<kd4_t, k_t>::check() ||
        fa_vec_needs_f8_lut<vd4_t, v_t>::check();

    const int SMEM_SPIDX = (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) ? 2*NSG*C : 0;
    threadgroup half * f8_lut = use_f8_lut ? (shmem_f16 + SMEM + SMEM_SPIDX) : nullptr;

    // store the result for all queries in shared memory (the O matrix from the paper)
    so4 += tiisg;

    {
        q += iq1*Q*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

        const short ikv2 = iq2/(args.ne02/args.ne_12_2);
        const short ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // load Q query rows to shared memory
    {
        for (short qq = 0; qq < Q; ++qq) {
            const int iq1_q = iq1*Q + qq;
            device const float4 * q4 = (device const float4 *) ((device const char *) q + qq*args.nb01);
            if (iq1_q < args.ne01) {
                for (short i = tiisg; i < PK4; i += NW) {
                    if (i < DK4) {
                        sq4[qq*PK4 + i] = (q4_t) q4[i];
                    } else {
                        sq4[qq*PK4 + i] = (q4_t) ((float4) 0.0f);
                    }
                }
            } else {
                for (short i = tiisg; i < PK4; i += NW) {
                    sq4[qq*PK4 + i] = (q4_t) ((float4) 0.0f);
                }
            }
        }
    }

    // zero out so
    if ((DV4/NL % NW == 0) || tiisg < NL) {
        for (short qq = 0; qq < Q; ++qq) {
            for (short i = 0; i < DV4/NL; ++i) {
                so4[qq*DV4 + i*NL] = (o4_t) 0.0f;
            }
        }
    }

    // zero out shared memory SH
    for (short i = tiisg; i < SH/4; i += NW) {
        ss4[i] = (s4_t) 0.0f;
    }

    if (use_f8_lut) {
        for (short i = sgitg*NW + tiisg; i < 256; i += NSG*NW) {
            f8_lut[i] = f8_e4m3_to_fp16((uint8_t) i);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    {
        float S[Q];
        float M[Q];
        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            S[qq] = 0.0f;
            M[qq] = -FLT_MAX/2;
        }

        // thread indices inside the simdgroup
        const short tx = tiisg%NL;
        const short ty = tiisg/NL;

        // pointer to the mask
        device const half * pm_base = (device const half *) (mask + iq1*Q*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

        // sparse indices: the list of finite mask entries per query row
        // the sparse path requires Q == 1 (enforced by the host)
        device const int * pidx = nullptr;
        if (FC_flash_attn_ext_vec_has_sparse) {
            pidx = (device const int *) idx +
                ((int64_t)(iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*args.ne31*args.n_kv_max_padded + (iq1%args.ne31)*args.n_kv_max_padded;
        }

        // K/V row list of the current slice (ggml_flash_attn_ext_rows)
        // with kv_rows, the loop below runs over the mask columns (args.ne11) and the K/V cache rows
        // are read indirectly through the list. negative entries are padding, their mask is -INF
        device const int * rows_list = FC_flash_attn_ext_vec_has_rows ?
            (device const int *) idx + (int64_t)(iq3%args.ne33)*args.ne11 : nullptr;

        float slope = 1.0f;

        // ALiBi
        if (FC_flash_attn_ext_vec_has_bias) {
            const short h = iq2;

            const float base = h < args.n_head_log2 ? args.m0 : args.m1;
            const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

            slope = pow(base, exph);
        }

        // loop over the KV cache
        // each simdgroup handles blocks of Q rows and C columns
        for (int ic0 = iwg*NSG + sgitg; ; ic0 += NWG*NSG) {
            int ic = ic0*C;
            if (ic >= args.ne11) {
                break;
            }

            device const half * pm[Q];
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                // padded query rows clamp to row 0 of the mask to avoid OOB; their scores
                // are forced to -inf below, so the values never affect the result.
                pm[qq] = pm_base + ((iq1*Q + qq) < args.ne01 ? qq*(args.nb31/sizeof(half)) : -iq1*Q*(args.nb31/sizeof(half)));
            }

            // the last partial chunk uses the pad buffer as source
            const bool use_pad = FC_flash_attn_ext_vec_has_kvpad && ic + C > args.ne11;

            if (use_pad) {
                k    = pad;
                v    = k + args.nb11*C*args.ne_12_2*args.ne_12_3;
                mask = v + args.nb21*C*args.ne_12_2*args.ne_12_3;

                const short ikv2 = iq2/(args.ne02/args.ne_12_2);
                const short ikv3 = iq3/(args.ne03/args.ne_12_3);

                k += (ikv2 + ikv3*args.ne_12_2)*args.nb11*C;
                v += (ikv2 + ikv3*args.ne_12_2)*args.nb21*C;

                if (!FC_flash_attn_ext_vec_has_mask) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if (ic + tiisg >= args.ne11) {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        pm[qq] = (device const half *) (mask) +
                            (iq1*Q + qq)*C +
                            (iq2%args.ne32)*(C*args.ne31) +
                            (iq3%args.ne33)*(C*args.ne31*args.ne32);
                    }
                }

                ic = 0;
            }

            // load the KV row indices for the current block into shared memory
            // note: with kv_rows the pad buffer holds the gathered rows in column order, so no list is needed
            if (FC_flash_attn_ext_vec_has_sparse || (FC_flash_attn_ext_vec_has_rows && !use_pad)) {
                FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                    const short i = ii*NW + tiisg;

                    spidx[i] = FC_flash_attn_ext_vec_has_rows ? rows_list[ic + i] : pidx[ic + i];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (FC_flash_attn_ext_vec_has_mask) {
                if (FC_flash_attn_ext_vec_has_sparse) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        const int i11 = spidx[tiisg];
                        if ((iq1*Q + qq) < args.ne01 && i11 >= 0) {
                            sm[qq*C + tiisg] = pm[qq][i11];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else if (FC_flash_attn_ext_vec_has_rows) {
                    // the mask is compact: column ic maps to cache row spidx[tiisg]
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if ((iq1*Q + qq) < args.ne01) {
                            sm[qq*C + tiisg] = pm[qq][ic + tiisg];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                } else {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if ((iq1*Q + qq) < args.ne01) {
                            sm[qq*C + tiisg] = pm[qq][ic + tiisg];
                        } else {
                            sm[qq*C + tiisg] = -MAXHALF;
                        }
                    }
                }
            } else {
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if ((iq1*Q + qq) >= args.ne01) {
                        sm[qq*C + tiisg] = -MAXHALF;
                    }
                }
            }

            // skip -INF mask
            {
                bool any_finite = false;
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if (simd_max(sm[qq*C + tiisg]) > -MAXHALF) {
                        any_finite = true;
                    }
                }
                if (!any_finite) {
                    continue;
                }
            }

            // Q*K^T
            {
                device      const k4_t * pk4 = nullptr;

                if (!FC_flash_attn_ext_vec_has_sparse && !FC_flash_attn_ext_vec_has_rows) {
                    pk4 = (device const k4_t *) (k + ic*args.nb11);

                    pk4 += ty*NS10/4 + tx;
                }

                qk_t mqk[Q][C/NE];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        mqk[qq][cc] = 0.0f;
                    }
                }

                // each simdgroup processes Q queries and NE (NW/NL) cache elements
                FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                    if (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) {
                        // the KV rows are gathered from the index list; -1 entries are padding
                        const int i11 = (FC_flash_attn_ext_vec_has_rows && use_pad) ? (ic + NE*cc + ty) : spidx[NE*cc + ty];
                        if (i11 >= 0) {
                            if (is_same<kd4_t, k4_t>::value) {
                                device const k4_t * pk4s = (device const k4_t *) (k + i11*args.nb11) + tx;
                                FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                                    const k4_t k_elem = pk4s[ii*NL];
                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        mqk[qq][cc] += dot((float4) k_elem, (float4) sq4[qq*PK4 + ii*NL + tx]);
                                    }
                                }
                            } else {
                                device const char * pk = k + i11*args.nb11;

                                k4_t mk;

                                FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                                    const short i = ii*NL + tx;

                                    fa_vec_dequant<k4_t, kd4_t, nl_k, deq_k_t4>::apply(pk, i, mk, f8_lut);

                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        mqk[qq][cc] += dot((float4) mk, (float4) sq4[qq*PK4 + i]);
                                    }
                                }
                            }
                        }
                    } else if (is_same<kd4_t, k4_t>::value) {
                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const k4_t k_elem = pk4[cc*NE*NS10/4 + ii*NL];
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                mqk[qq][cc] += dot((float4) k_elem, (float4) sq4[qq*PK4 + ii*NL + tx]);
                            }
                        }
                    } else if (fa_vec_mixed_direct<kd4_t>::is_direct()) {
                        device const char * pk_base = k + ic*args.nb11;
                        const int off = (cc*NE + ty)*NS10/4 + tx;
                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const float4 k_elem = fa_vec_mixed_direct<kd4_t>::load(pk_base, off + ii*NL);
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                mqk[qq][cc] += dot(k_elem, (float4) sq4[qq*PK4 + ii*NL + tx]);
                            }
                        }
                    } else {
                        device const char * pk = k + ((ic + NE*cc + ty)*args.nb11);

                        k4_t mk;

                        FOR_UNROLL (short ii = 0; ii < DK4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            fa_vec_dequant<k4_t, kd4_t, nl_k, deq_k_t4>::apply(pk, i, mk, f8_lut);

                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                mqk[qq][cc] += dot((float4) mk, (float4) sq4[qq*PK4 + i]);
                            }
                        }
                    }

                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        if (NE == 1) {
                            mqk[qq][cc] = simd_sum(mqk[qq][cc]);
                        } else {
                            // simdgroup reduce (NE = 4)
                            // [ 0 ..  7] -> [ 0]
                            // [ 8 .. 15] -> [ 8]
                            // [16 .. 23] -> [16]
                            // [24 .. 31] -> [24]
                            if (NE <= 1) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc], 16);
                            }
                            if (NE <= 2) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  8);
                            }
                            if (NE <= 4) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  4);
                            }
                            if (NE <= 8) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  2);
                            }
                            if (NE <= 16) {
                                mqk[qq][cc] += simd_shuffle_down(mqk[qq][cc],  1);
                            }

                            // broadcast
                            mqk[qq][cc] = simd_shuffle(mqk[qq][cc], NL*ty);
                        }
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    if (FC_flash_attn_ext_vec_has_mask &&
                       !FC_flash_attn_ext_vec_has_scap &&
                       !FC_flash_attn_ext_vec_has_bias) {
                        ss[qq*C + NE*tx + ty] = fma(mqk[qq][tx], args.scale, (qk_t) sm[qq*C + NE*tx + ty]);
                    } else {
                        mqk[qq][tx] *= args.scale;

                        if (FC_flash_attn_ext_vec_has_scap) {
                            mqk[qq][tx] = args.logit_softcap*precise::tanh(mqk[qq][tx]);
                        }

                        if (FC_flash_attn_ext_vec_has_bias) {
                            mqk[qq][tx] += (qk_t) sm[qq*C + NE*tx + ty]*slope;
                        } else {
                            mqk[qq][tx] += (qk_t) sm[qq*C + NE*tx + ty];
                        }

                        ss[qq*C + NE*tx + ty] = mqk[qq][tx];
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // online softmax
            {
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    const float m = M[qq];
                    const float s = ss[qq*C + tiisg];

                    M[qq] = simd_max(max(M[qq], s));

                    const float ms = exp(m - M[qq]);
                    const float vs = exp(s - M[qq]);

                    S[qq] = S[qq]*ms + simd_sum(vs);

                    // the P matrix from the paper (Q rows, C columns)
                    ss[qq*C + tiisg] = vs;

                    // O = diag(ms)*O
                    if ((DV4/NL % NW == 0) || ty == 0) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            so4[qq*DV4 + ii*NL] *= ms;
                        }
                    }
                }
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            // O = O + (Q*K^T)*V
            {
                o4_t lo[Q][DV4/NL];
                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        lo[qq][ii] = 0.0f;
                    }
                }

                if (FC_flash_attn_ext_vec_has_sparse || FC_flash_attn_ext_vec_has_rows) {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        // the KV rows are gathered from the index list; -1 entries are padding
                        const int i11 = (FC_flash_attn_ext_vec_has_rows && use_pad) ? (ic + NE*cc + ty) : spidx[NE*cc + ty];
                        if (i11 >= 0) {
                            if (is_same<vd4_t, v4_t>::value) {
                                device const v4_t * pv4 = (device const v4_t *) (v + i11*args.nb21);

                                pv4 += tx;

                                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                                    const v4_t v_elem = pv4[ii*NL];
                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));
                                    }
                                }
                            } else {
                                device const char * pv = v + i11*args.nb21;

                                FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                                    const short i = ii*NL + tx;

                                    v4_t mv;

                                    fa_vec_dequant<v4_t, vd4_t, nl_v, deq_v_t4>::apply(pv, i, mv, f8_lut);

                                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                        lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + cc*NE + ty]));
                                    }
                                }
                            }
                        }
                    }
                } else if (is_same<vd4_t, v4_t>::value) {
                    device const v4_t * pv4 = (device const v4_t *) (v + ic*args.nb21);

                    pv4 += ty*NS20/4 + tx;

                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const v4_t v_elem = pv4[cc*NE*NS20/4 + ii*NL];
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][ii] += o4_t(float4(v_elem)*float4(ss[qq*C + cc*NE + ty]));
                            }
                        }
                    }
                } else if (fa_vec_mixed_direct<vd4_t>::is_direct()) {
                    device const char * pv_base = v + ic*args.nb21;

                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        const int off = (cc*NE + ty)*NS20/4 + tx;
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const float4 v_elem = fa_vec_mixed_direct<vd4_t>::load(pv_base, off + ii*NL);
                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][ii] += o4_t(v_elem*float4(ss[qq*C + cc*NE + ty]));
                            }
                        }
                    }
                } else {
                    FOR_UNROLL (short cc = 0; cc < C/NE; ++cc) {
                        device const char * pv = v + ((ic + NE*cc + ty)*args.nb21);

                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            const short i = ii*NL + tx;

                            v4_t mv;
                            fa_vec_dequant<v4_t, vd4_t, nl_v, deq_v_t4>::apply(pv, i, mv, f8_lut);

                            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                                lo[qq][ii] += o4_t(float4(mv)*float4(ss[qq*C + NE*cc + ty]));
                            }
                        }
                    }
                }

                FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        if (NE > 1) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0], 16);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1], 16);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2], 16);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3], 16);
                        }

                        if (NE > 2) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  8);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  8);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  8);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  8);
                        }

                        if (NE > 4) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  4);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  4);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  4);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  4);
                        }

                        if (NE > 8) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  2);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  2);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  2);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  2);
                        }

                        if (NE > 16) {
                            lo[qq][ii][0] += simd_shuffle_down(lo[qq][ii][0],  1);
                            lo[qq][ii][1] += simd_shuffle_down(lo[qq][ii][1],  1);
                            lo[qq][ii][2] += simd_shuffle_down(lo[qq][ii][2],  1);
                            lo[qq][ii][3] += simd_shuffle_down(lo[qq][ii][3],  1);
                        }
                    }
                }

                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                        FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                            so4[qq*DV4 + ii*NL] += lo[qq][ii];
                        }
                    }
                }
            }
        }

        if (FC_flash_attn_ext_vec_has_sinks && sgitg == 0 && iwg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float m = M[qq];
                const float s = tiisg == 0 ? ((device const float *) sinks)[iq2] : -FLT_MAX/2;

                M[qq] = simd_max(max(M[qq], s));

                const float ms = exp(m - M[qq]);
                const float vs = exp(s - M[qq]);

                S[qq] = S[qq]*ms + simd_sum(vs);

                if ((DV4/NL % NW == 0) || ty == 0) {
                    FOR_UNROLL (short ii = 0; ii < DV4/NL; ++ii) {
                        so4[qq*DV4 + ii*NL] *= ms;
                    }
                }
            }
        }

        // these are needed for reducing the results from the simdgroups (reuse the ss buffer)
        if (tiisg == 0) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                ss[2*qq + 0] = (s_t) S[qq];
                ss[2*qq + 1] = (s_t) M[qq];
            }
        }
    }

    so4 -= tiisg;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // parallel reduce
    for (short r = NSG/2; r > 0; r >>= 1) {
        if (sgitg < r) {
            FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
                const float S0 = ss[                2*qq + 0];
                const float S1 = ss[r*(SH/2) +      2*qq + 0];

                const float M0 = ss[                2*qq + 1];
                const float M1 = ss[r*(SH/2) +      2*qq + 1];

                const float Mx  = max(M0, M1);

                const float ms0 = exp(M0 - Mx);
                const float ms1 = exp(M1 - Mx);

                const float Sx  = S0*ms0 + S1*ms1;

                if (tiisg == 0) {
                    ss[2*qq + 0] = Sx;
                    ss[2*qq + 1] = Mx;
                }

                // O_0 = diag(ms0)*O_0 + diag(ms1)*O_1
                for (short i = tiisg; i < DV4; i += NW) {
                    so4[qq*DV4 + i] = so4[qq*DV4 + i]*ms0 + so4[qq*DV4 + i + r*Q*PV4]*ms1;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // final rescale with 1/S and store to global memory
    if (sgitg == 0) {
        const int64_t nrows = args.ne3*args.ne2*args.ne1;

        device float4 * dst4 = (device float4 *) dst;
        device float  * dst1 = (device float  *) dst + nrows*DV*NWG; // the S and M are stored after the results

        FOR_UNROLL (short qq = 0; qq < Q; ++qq) {
            const int iq1_q = iq1*Q + qq;
            if (iq1_q >= args.ne01) {
                continue;
            }

            const int64_t rid = iq3*args.ne2*args.ne1 + iq2 + iq1_q*args.ne1;

            const float Sval = NWG == 1 ? (ss[2*qq + 0] == 0.0f ? 0.0f : 1.0f/ss[2*qq + 0]) : 1.0f;

            // interleave the workgroup data
            for (short i = tiisg; i < DV4; i += NW) {
                dst4[rid*DV4*NWG + NWG*i + iwg] = (float4) so4[qq*DV4 + i]*Sval;
            }

            // store S and M
            if (NWG > 1) {
                if (tiisg == 0) {
                    dst1[rid*(2*NWG) + 2*iwg + 0] = ss[2*qq + 0];
                    dst1[rid*(2*NWG) + 2*iwg + 1] = ss[2*qq + 1];
                }
            }
        }
    }

#undef NWG
#undef NSG
#undef NS10
#undef NS20
}
