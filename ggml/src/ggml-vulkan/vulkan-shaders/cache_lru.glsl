// the state of the MoE expert cache, see ggml-cuda/internal-ops.cu for its tensors and tests/test-moe-cache-ops.cpp for a reference
// all of it is read through buffer device addresses

#extension GL_EXT_buffer_reference : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require

#define MAX_CLASS 32

layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer I32 { int     v[]; };
layout(buffer_reference, std430, buffer_reference_align = 4) coherent buffer F32 { float   v[]; };
layout(buffer_reference, std430, buffer_reference_align = 8) coherent buffer I64 { int64_t v[]; };

I32 lru;
F32 crf;
I64 last_use;
I64 clock_;
F32 decay;
int n_slots;
int n_class;
int n_decay;

// lru: key, prev, next and class of each slot, head and tail of each class list, the slots in use,
// then the log of the last assign: hits, misses, tokens, then (expert, slot) of each hit and of each miss
#define KEY(s)  lru.v[(s)]
#define PREV(s) lru.v[n_slots + (s)]
#define NEXT(s) lru.v[2*n_slots + (s)]
#define LIST(s) lru.v[3*n_slots + (s)]
#define HEAD(c) lru.v[4*n_slots + (c)]
#define TAIL(c) lru.v[4*n_slots + n_class + (c)]
#define NFILL   lru.v[4*n_slots + 2*n_class]
#define LOG(i)  lru.v[4*n_slots + 2*n_class + 1 + (i)]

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

void cache_use(const int il, const int key) {
    const int64_t now = clock_.v[il];
    const int64_t d   = now - last_use.v[key];
    precise const float r = fma(crf.v[key], d < int64_t(n_decay) ? decay.v[int(d)] : 0.0f, 1.0f);
    crf.v[key]      = r;
    last_use.v[key] = now;
}

int cache_class_of(const int key) {
    const float r = crf.v[key];
    int c = 0;
    for (int i = 1; i < n_class; ++i) {
        c += r >= decay.v[n_decay + i] ? 1 : 0;
    }
    return c;
}
