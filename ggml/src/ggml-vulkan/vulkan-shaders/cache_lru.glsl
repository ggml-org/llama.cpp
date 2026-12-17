// the state of the MoE expert cache, see ggml-cuda/internal-ops.cu for its tensors and tests/test-moe-cache-ops.cpp for a reference
// all of it is read through buffer device addresses

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define BLOCK_SIZE 256
#define MAX_IDS    256

layout(local_size_x = BLOCK_SIZE, local_size_y = 1, local_size_z = 1) in;

layout(buffer_reference, std430, buffer_reference_align = 4) buffer I32 { int     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) buffer F32 { float   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) buffer I64 { int64_t v[]; };

layout(push_constant) uniform parameter {
    I32 ids;      // [n_ids], only for cache_assign
    I32 dst;      // [n_ids, 4], [n_ids, 5] with a share, only for cache_assign
    I32 map;      // only for cache_assign
    I32 lru;
    F32 crf;
    I64 last_use;
    I64 clock;
    F32 decay;
    I32 carry;    // [n_layer], only for cache_assign with a share, else 0
    int layer;
    int n_slots;
    int n_expert;
    int n_layer;
    int n_class;
    int n_decay;
    int n_ids;    // only for cache_assign
    int n_tokens; // only for cache_assign
    int share_q;  // only for cache_assign with a share
    int n_zero;   // only for cache_assign with a share
} p;

// lru: key, prev, next and class of each slot, head and tail of each class list, the slots in use,
// then the log of the last assign: hits, misses, tokens, then (expert, slot) of each hit and of each miss
#define KEY(s)  p.lru.v[(s)]
#define PREV(s) p.lru.v[p.n_slots + (s)]
#define NEXT(s) p.lru.v[2*p.n_slots + (s)]
#define LIST(s) p.lru.v[3*p.n_slots + (s)]
#define HEAD(c) p.lru.v[4*p.n_slots + (c)]
#define TAIL(c) p.lru.v[4*p.n_slots + p.n_class + (c)]
#define NFILL   p.lru.v[4*p.n_slots + 2*p.n_class]
#define LOG(i)  p.lru.v[4*p.n_slots + 2*p.n_class + 1 + (i)]
#define LOG_EXPERT(k) LOG(3 + 2*(k))
#define LOG_SLOT(k)   LOG(3 + 2*(k) + 1)

void cache_move(const int s, const int c) {
    const int from = LIST(s);
    if (from == c && s == TAIL(from)) {
        return;
    }
    const int ps = PREV(s);
    const int ns = NEXT(s);
    if (ps >= 0) {
        NEXT(ps) = ns;
    } else {
        HEAD(from) = ns;
    }
    if (ns >= 0) {
        PREV(ns) = ps;
    } else {
        TAIL(from) = ps;
    }
    const int t = TAIL(c);
    PREV(s) = t;
    NEXT(s) = -1;
    if (t >= 0) {
        NEXT(t) = s;
    } else {
        HEAD(c) = s;
    }
    TAIL(c) = s;
    LIST(s) = c;
}

// returns the new CRF
float cache_use(const int key) {
    const int64_t now = p.clock.v[p.layer];
    const int64_t d   = now - p.last_use.v[key];
    const float   crf = fma(p.crf.v[key], d < int64_t(p.n_decay) ? p.decay.v[int(d)] : 0.0f, 1.0f);
    p.crf.v[key]      = crf;
    p.last_use.v[key] = now;
    return crf;
}

int cache_class(const float crf) {
    int c = 0;
    for (int i = 1; i < p.n_class; ++i) {
        c += crf >= p.decay.v[p.n_decay + i] ? 1 : 0;
    }
    return c;
}
