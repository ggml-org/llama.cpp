
layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;

layout (constant_id =  0) const uint32_t WorkGroupSize = 128;
layout (constant_id =  1) const uint32_t Br = 1;
layout (constant_id =  2) const uint32_t Bc = 32;
layout (constant_id =  3) const uint32_t HSK = 32;
layout (constant_id =  4) const uint32_t HSV = 32;
layout (constant_id =  5) const uint32_t Clamp = 0;
layout (constant_id =  6) const uint32_t D_split = 16;
layout (constant_id =  7) const uint32_t row_split = 1;
layout (constant_id =  8) const uint32_t SubGroupSize = 32;
layout (constant_id =  9) const uint32_t SHMEM_STAGING = 0;
layout (constant_id = 10) const uint32_t Flags = 0;
layout (constant_id = 11) const uint32_t LIMIT_OCCUPANCY_SHMEM = 0;
// ggml_type enumerant for K/V
layout (constant_id = 12) const uint32_t FaTypeK = 0;
layout (constant_id = 13) const uint32_t FaTypeV = 0;
// sizeof(decode buffer): quants -> ggml block size; F32 -> 16 (decodeBufF32 vec4).
layout (constant_id = 14) const uint32_t FaBlockBytesK = 2;
layout (constant_id = 15) const uint32_t FaBlockBytesV = 2;
// Indexed bias: table->ne[0], 0 = no bias
layout (constant_id = 16) const uint32_t BiasBins = 0;
// GQA path: query tokens per row tile; 1 = one token per tile
layout (constant_id = 17) const uint32_t GQA_TOK = 1;
// Native fp8 FA variants: K dimension of the fp8 coopmat MMA (16 or 32)
layout (constant_id = 18) const uint32_t FP8_K = 16;
// Indexed bias index source: 0 = dense I32 [KV, queries], 1 = compact F32 positions [KV + nem1, streams]
layout (constant_id = 19) const uint32_t REL_POS = 0;

const bool USE_MASK_OPT    = (Flags & 1) != 0;
const bool MASK_ENABLE     = (Flags & 2) != 0;
const bool LOGIT_SOFTCAP   = (Flags & 4) != 0;
const bool OLD_AMD_WINDOWS = (Flags & 8) != 0;
// Sparse: gather binding-7 indices instead of scanning [0,KV); p.split_kv = n_kv_max.
const bool USE_SPARSE      = (Flags & 16) != 0;
const bool Q_IN_REGS       = (Flags & 32) != 0;
// coopmat1: subgroups own Q rows, O in coopmat accumulators. K/V staged in LDS, or loaded from global memory with FLIP_DIRECT.
const bool FLIP            = (Flags & 64) != 0;
const bool FLIP_DIRECT     = (Flags & 128) != 0;
const bool USE_BIAS        = BiasBins != 0;
const bool USE_KV_ROWS     = (Flags & 512) != 0;
const bool KV_INTERLEAVE   = (Flags & 1024) != 0;
const bool GATHER_KV       = USE_SPARSE || USE_KV_ROWS;

// Round up head sizes to a multiple of 16, for coopmat1/coopmat2 paths
const uint32_t HSK_pad = (HSK + 15) & ~15;
const uint32_t HSV_pad = (HSV + 15) & ~15;

const bool KV_bounds_check = Clamp != 0;

layout (push_constant) uniform parameter {
    uint32_t N;
    uint32_t KV;

    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;

    uint32_t neq2;
    uint32_t n_kv_cache;
    uint32_t nek2;
    uint32_t nek3;
    uint32_t nev2;
    uint32_t nev3;
    uint32_t nem1;
    uint32_t nem2;
    uint32_t nem3;

    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb03;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb13;
    uint32_t nb21;
    uint32_t nb22;
    uint32_t nb23;

    float scale;
    float max_bias;
    float logit_softcap;

    uint32_t mask_n_head_log2;
    float m0;
    float m1;

    uint32_t gqa_ratio;
    uint32_t split_kv;
    uint32_t k_num;
} p;

#define SINK_ENABLE_BIT (1<<24)
#define N_LOG2_MASK 0xFFFF

layout (binding = 4) readonly buffer S {float data_s[];};

layout (binding = 5) writeonly buffer O {D_TYPE data_o[];};
layout (binding = 5) writeonly buffer OV4 {D_TYPEV4 data_ov4[];};

layout (binding = 6) readonly buffer MO {uint32_t data_mask_opt[];};

layout (binding = 7) readonly buffer KI {int32_t data_kv_indices[];};

layout (binding = 8) readonly buffer BT {float data_bias_table[];};
layout (binding = 9) readonly buffer BI {int32_t data_bias_idx[];};

// Use -FLT_MAX/2 rather than -inf to reduce the possibility of NaNs, e.g. when computing Mold-M.
#define NEG_FLT_MAX_OVER_2 uintBitsToFloat(0xFEFFFFFF)
// Lowest finite f16, mask value for inactive sparse KV slots
#define NEG_FLT16_MAX -65504.0

#define MASK_OPT_ALL_NEG_INF 1
#define MASK_OPT_ALL_ZERO 2

#define BINDING_IDX_K 0
#define BINDING_IDX_V 1

#include "fa_types.glsl"

#if defined(FA_FP8_O_F32)
// Native fp8 PV variant: the PV accumulator runs in f32
#define O_TYPE float
#define O_TYPEV4 vec4
#elif defined(BFLOAT16)
#define O_TYPE float
#define O_TYPEV4 vec4
#else
#define O_TYPE FLOAT_TYPE
#define O_TYPEV4 FLOAT_TYPEV4
#endif

// These can't be `const` globals because GLSL forbids function calls in global
// const initializers, even when the spec constants would let the driver fold
// them. Macros expand at the use site and fold after specialization.
#define BLOCK_SIZE_K fa_block_elems(FaTypeK)
#define BLOCK_SIZE_V fa_block_elems(FaTypeV)
// F16 reads f16 elements directly from the binding; everything else routes
// through dequantize4 / the MMQ helpers to unpack from the packed block layout.
#define USE_DECODE_K (FaTypeK != GGML_TYPE_F16)
#define USE_DECODE_V (FaTypeV != GGML_TYPE_F16)

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))


// Store column zero. This is used to save per-row m and L values for split_k.
ACC_TYPE perElemOpStoreCol0(const in uint32_t r, const in uint32_t c, const in ACC_TYPE elem, const in uint32_t o_offset, const in uint32_t iq2, const in uint32_t N)
{
    if (r < N && c == 0) {
        uint32_t offset = iq2 + r;
        data_o[o_offset + offset] = D_TYPE(elem);
    }
    return elem;
}

// Load the slope matrix, indexed by Q's dimension 2.
ACC_TYPE perElemOpComputeSlope(const in uint32_t r, const in uint32_t c, const in ACC_TYPE elem, const in uint32_t iq2)
{
    const uint32_t h = iq2 + (r % p.gqa_ratio);

    uint32_t n_head_log2 = p.mask_n_head_log2 & N_LOG2_MASK;

    const ACC_TYPE base = ACC_TYPE(h < n_head_log2 ? p.m0 : p.m1);
    const int      exph = int(h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1);

    return ACC_TYPE(pow(base, ACC_TYPE(exph)));
}

// Load the sink value, indexed by Q's dimension 2.
ACC_TYPE perElemOpGetSink(const in uint32_t r, const in uint32_t c, const in ACC_TYPE elem, const in uint32_t iq2)
{
    const uint32_t h = iq2 + (r % p.gqa_ratio);

    return ACC_TYPE(data_s[h]);
}

uint32_t i, N, KV, split_k_index, Tr, start_j, end_j,
         gqa_iq1, iq2, iq3, rk2, rk3, rv2, rv3, ik2, ik3, iv2, iv3,
         q_stride, k_stride, v_stride, m_stride, kv_indices_base;

#ifdef FA_KV_ROWS_SHMEM
const uint32_t kv_rows_sh_size = !USE_KV_ROWS ? 4 : (Bc >= 128 ? Bc : 128);
#ifndef FA_KV_ROWS_SH_EXTRA
#define FA_KV_ROWS_SH_EXTRA 0
#endif
shared uint32_t kv_rows_sh[kv_rows_sh_size + FA_KV_ROWS_SH_EXTRA];
uint32_t kv_rows_sh_base = 0x80000000u;
const uint32_t FA_KV_ROW_INVALID = 0xFFFFFFFFu;
#endif

void init_indices()
{
    N = p.N;
    KV = p.KV;

    if (p.k_num > 1) {
        if (p.gqa_ratio > 1) {
            i = 0;
            // batch and split_k share gl_WorkGroupID.x
            gqa_iq1 = gl_WorkGroupID.x / p.k_num;
            split_k_index = gl_WorkGroupID.x % p.k_num;
        } else {
            gqa_iq1 = 0;
            split_k_index = gl_WorkGroupID.x % p.k_num;
            i = gl_WorkGroupID.x / p.k_num;
        }
    } else if (p.gqa_ratio > 1) {
        i = 0;
        gqa_iq1 = gl_WorkGroupID.x;
        split_k_index = 0;
    } else {
        i = gl_WorkGroupID.x;
        gqa_iq1 = 0;
        split_k_index = 0;
    }

    Tr = CEIL_DIV(N, Br);

    start_j = split_k_index * p.split_kv / Bc;
    end_j = CEIL_DIV(min(KV, (split_k_index + 1) * p.split_kv), Bc);

    // When not using grouped query attention, all rows share the same iq2, equal to gl_WorkGroupID.y.
    // When using grouped query attention, each workgroup does gqa_ratio consecutive values of iq2.
    iq2 = gl_WorkGroupID.y * p.gqa_ratio;
    iq3 = gl_WorkGroupID.z;

    // broadcast factors
    rk2 = p.neq2/p.nek2;
    rk3 = p.ne3/p.nek3;

    rv2 = p.neq2/p.nev2;
    rv3 = p.ne3/p.nev3;

    // k indices
    ik3 = iq3 / rk3;
    ik2 = iq2 / rk2;

    // v indices
    iv3 = iq3 / rv3;
    iv2 = iq2 / rv2;

    // nb?1 are already divided by the type size and are in units of elements.
    // When using grouped query attention, Q is indexed by iq2, so the stride
    // should be nb02 (which is in bytes).
    q_stride = p.gqa_ratio > 1 ? (p.nb02 / 4) : p.nb01;
    k_stride = p.nb11;
    v_stride = p.nb21;
    // When using grouped query attention, all rows use the same mask (stride 0).
    // "p.gqa_ratio >> 16" is just a roundabout way of writing zero
    // that prevents the compiler from folding the "&" through the select
    // and breaking the alignment detection.
    m_stride = (p.gqa_ratio > 1) ? (p.gqa_ratio >> 16) : KV;

    // Sparse: the tile shares one mask row (gqa heads, or Br==1). split_k
    // partitions the n_kv_max blocks.
    if (USE_SPARSE) {
        uint32_t qrow = (p.gqa_ratio > 1) ? gqa_iq1 : (i * Br);
        kv_indices_base = (((iq3 % p.nem3) * p.nem2 + (iq2 % p.nem2)) * p.nem1 + qrow) * p.split_kv;

        uint32_t total_blocks = CEIL_DIV(p.split_kv, Bc);
        uint32_t per_blocks   = CEIL_DIV(total_blocks, p.k_num);
        start_j = min(split_k_index * per_blocks, total_blocks);
        end_j   = min((split_k_index + 1) * per_blocks, total_blocks);
    } else if (USE_KV_ROWS) {
        kv_indices_base = iq3 * KV;
    }
}

// GQA_TOK > 1: tile row r holds token gqa_iq1 * GQA_TOK + r / gqa_ratio and head iq2 + r % gqa_ratio
uint32_t row_tok(const in uint32_t r) {
    return gqa_iq1 * GQA_TOK + r / p.gqa_ratio;
}
uint32_t row_head(const in uint32_t r) {
    return iq2 + r % p.gqa_ratio;
}
bool row_valid(const in uint32_t r) {
    return r < N && row_tok(r) < p.ne2;
}

// Resolve an attention column to a K/V row; false for inactive (padding or out of range).
bool fa_kv_index(uint lin, out uint kv_col) {
#ifdef FA_KV_ROWS_SHMEM
    if (USE_KV_ROWS) {
        const uint row = kv_rows_sh[lin - kv_rows_sh_base];
        kv_col = row != FA_KV_ROW_INVALID ? row : 0;
        return row != FA_KV_ROW_INVALID;
    }
#endif
    if (GATHER_KV) {
        if (lin >= (USE_SPARSE ? p.split_kv : KV)) {
            kv_col = 0;
            return false;
        }
        uint idx = uint(data_kv_indices[kv_indices_base + lin]);
        bool valid = idx < p.n_kv_cache;
        kv_col = valid ? idx : 0;
        return valid;
    }
    kv_col = lin;
    return !KV_bounds_check || lin < KV;
}

// Flattened query and Q head of tile row r. With GQA collapse rows are heads, with GQA_TOK > 1 they are
// GQA_TOK tokens x gqa_ratio heads (row_tok / row_head). False for padding rows.
bool fa_bias_row(const in uint32_t r, out uint32_t query, out uint32_t head) {
    if (p.gqa_ratio > 1) {
        query = iq3 * p.nem1 + (GQA_TOK > 1 ? row_tok(r) : gqa_iq1);
        head  = GQA_TOK > 1 ? row_head(r) : iq2 + r;
        return GQA_TOK > 1 ? row_valid(r) : r < N;
    }
    query = iq3 * p.nem1 + i * Br + r;
    head  = iq2;
    return i * Br + r < N;
}

uint32_t fa_bias_bin(const in uint32_t query, const in uint32_t kv_col) {
    if (REL_POS != 0) {
        // compact positions: one F32 row per stream, KV key positions then nem1 query positions
        // same clamp as ggml_flash_attn_ext_rel_pos_bin in ggml-impl.h
        const uint32_t stream = query / p.nem1;
        const uint32_t base   = stream * (p.KV + p.nem1);
        const float kp = intBitsToFloat(data_bias_idx[base + kv_col]);
        const float qp = intBitsToFloat(data_bias_idx[base + p.KV + (query - stream * p.nem1)]);
        const int dist = int(qp - kp);
        return uint(dist) < (BiasBins - 1) ? uint(dist) : (BiasBins - 1);
    }
    return uint(data_bias_idx[query * p.KV + kv_col]);
}

float fa_bias(const in uint32_t query, const in uint32_t head, const in uint32_t kv_col) {
    const uint32_t bin = fa_bias_bin(query, kv_col);
    return data_bias_table[(query * p.neq2 + head) * BiasBins + bin];
}

#ifdef FA_KV_ROWS_SHMEM
void fa_kv_rows_load(const uint32_t j) {
    if (!USE_KV_ROWS || j * Bc - kv_rows_sh_base <= kv_rows_sh_size - Bc) {
        return;
    }
    kv_rows_sh_base = j * Bc;
    barrier();
    [[unroll]] for (uint32_t c = 0; c < kv_rows_sh_size; c += gl_WorkGroupSize.x) {
        const uint32_t idx = c + gl_LocalInvocationIndex;
        if (idx < kv_rows_sh_size) {
            const uint32_t lin = kv_rows_sh_base + idx;
            const uint32_t row = lin < KV ? uint(data_kv_indices[kv_indices_base + lin]) : FA_KV_ROW_INVALID;
            kv_rows_sh[idx] = row < p.n_kv_cache ? row : FA_KV_ROW_INVALID;
        }
    }
    barrier();
}
#endif

bool fa_mask_index(uint lin, out uint mask_col) {
    if (USE_SPARSE) {
        return fa_kv_index(lin, mask_col);
    }
    mask_col = lin;
    return !KV_bounds_check || lin < KV;
}

// Bias applied to softmax to stay in fp16 range.
// Based on ggml-cuda issue https://github.com/ggml-org/llama.cpp/issues/18606
const float FATTN_KQ_MAX_OFFSET = 3.0f*0.6931f;

const float E4M3_MAX = 448.0f;
// fp8 P: exp(S - M) <= exp(-FATTN_KQ_MAX_OFFSET) = 0.125, so P * FA_FP8_P_SCALE must stay below E4M3_MAX
const float FA_FP8_P_SCALE     = 2048.0f;
const float FA_FP8_P_RSCALE    = 1.0f / FA_FP8_P_SCALE;
const float FA_FP8_P_SCALE_LOG = 7.6246189861593985f; // ln(FA_FP8_P_SCALE)

// Store the output when doing grouped query attention.
// Rows index by Q's dimension 2, and the first N rows are valid.
void gqaStore(const in uint32_t r, const in uint32_t c, const in O_TYPEV4 elems, const in uint32_t o_offset, const in uint32_t iq2, const in uint32_t N)
{
    uint32_t offset = (iq2 + r) * HSV / 4 + c;
    data_ov4[o_offset + offset] = D_TYPEV4(elems);
}
