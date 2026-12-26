#ifndef HTP_COMMON_H
#define HTP_COMMON_H

#include "htp-opnode.h"
#include "htp-repack.h"

#include <vector>

extern int    opt_arch;
extern size_t opt_ndev;
extern size_t opt_nhvx;
extern int    opt_nhmx;
extern size_t opt_vmem;
extern int    opt_etm;
extern int    opt_verbose;
extern int    opt_profile;
extern bool   opt_hostbuf;
extern bool   opt_dma64;
extern int    opt_power_mode;

extern size_t opt_mbuf_dyn;
extern size_t opt_mbuf_static;
extern size_t opt_mbuf_total;

extern int    opt_mm_select;
extern int    opt_mm_fwht;
extern int    opt_fa_select;
extern int    opt_fa_split;
extern int    opt_li_select;
extern int    opt_gdn_select;
extern int    opt_ssm_select;
extern int    opt_ar_select;
extern int    opt_ar_scatter;

extern int    opt_opbatch;
extern int    opt_opqueue;
extern int    opt_optrace;
extern int    opt_oppoll;
extern int    opt_opfusion;
extern int    opt_oplower;
extern int    opt_rt_repack;

#ifndef HEX_VERBOSE
#define HEX_VERBOSE(...) \
    if (opt_verbose) GGML_LOG_DEBUG(__VA_ARGS__)
#endif

static inline uint32_t ggml_hexagon_tensor_get_flags(const struct ggml_tensor * t) {
    return (uint32_t) (uintptr_t) t->extra;
}

static inline void ggml_hexagon_tensor_set_flags(struct ggml_tensor * t, uint32_t flags) {
    t->extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(t) | flags);
}

static inline void ggml_hexagon_tensor_clear_flags(struct ggml_tensor * t, uint32_t flags) {
    t->extra = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(t) & ~flags);
}

static inline bool ggml_hexagon_tensor_is_fuseable(const struct ggml_tensor * t) {
    return (ggml_hexagon_tensor_get_flags(t) & HTP_TENSOR_FUSEABLE) != 0;
}

static inline bool ggml_hexagon_tensor_is_tiled(const struct ggml_tensor * t) {
    return (ggml_hexagon_tensor_get_flags(t) & HTP_TENSOR_TILED) != 0;
}

static inline const struct ggml_tensor * htp_tensor_root(const struct ggml_tensor * t) {
    while (t && t->view_src) {
        t = t->view_src;
    }
    return t;
}

static inline void ggml_hexagon_tensor_clear_lowered(struct ggml_tensor * t) {
    for (; t != nullptr; t = t->view_src) {
        ggml_hexagon_tensor_clear_flags(t, HTP_TENSOR_LOWERED_F16);
    }
}

static inline bool ggml_hexagon_tensor_is_lowered_f16(const struct ggml_tensor * t) {
    return t && (ggml_hexagon_tensor_get_flags(t) & HTP_TENSOR_LOWERED_F16) != 0;
}

static inline bool htp_tensor_is_stored_f16(const struct ggml_tensor * t) {
    return t && t->type == GGML_TYPE_F32 &&
           (ggml_hexagon_tensor_is_lowered_f16(t) || ggml_hexagon_tensor_is_lowered_f16(htp_tensor_root(t)));
}

static inline enum ggml_type htp_effective_type(const struct ggml_tensor * t) {
    return htp_tensor_is_stored_f16(t) ? GGML_TYPE_F16 : t->type;
}

static inline uint8_t * htp_tensor_data_ptr(const struct ggml_tensor * t) {
    if (!htp_tensor_is_stored_f16(t) || !t->view_src) {
        return (uint8_t *) t->data;
    }
    const struct ggml_tensor * root = htp_tensor_root(t);
    return (uint8_t *) root->data + ((const uint8_t *) t->data - (const uint8_t *) root->data) / 2;
}

static inline size_t htp_tensor_nbytes(const struct ggml_tensor * t) {
    return htp_tensor_is_stored_f16(t) ? (ggml_nbytes(t) / 2) : ggml_nbytes(t);
}

// Lower a tagged F32 tensor to F16 on the stack and clear HTP_TENSOR_LOWERED_F16 so lowering is idempotent.
static inline struct ggml_tensor htp_tensor_lower_f16(const struct ggml_tensor * t) {
    struct ggml_tensor m = *t;
    if (htp_tensor_is_stored_f16(t)) {
        m.type = GGML_TYPE_F16;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            m.nb[d] /= 2;
        }
        m.view_offs /= 2;
        m.data       = htp_tensor_data_ptr(t);
        m.extra      = (void *) (uintptr_t) (ggml_hexagon_tensor_get_flags(t) & ~HTP_TENSOR_LOWERED_F16);
    }
    return m;
}

// true if the buffer type was created by this backend (any HTP device, incl. virtual ones)
bool htp_buft_is_hexagon(ggml_backend_buffer_type_t buft);

static inline bool ggml_hexagon_tensor_can_tile(const struct ggml_tensor * t) {
    if (opt_rt_repack == 0) {
        return false;
    }
    if (!ggml_op_is_empty(t->op)) {
        return false;
    }
    if (t->buffer) {
        if (ggml_backend_buft_is_host(t->buffer->buft) ||
            ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE ||
            !htp_buft_is_hexagon(t->buffer->buft)) {
            return false;
        }
    }
    return htp_is_tiled_weight_tensor(t);
}

static inline bool ggml_hexagon_tensor_will_tile(const struct ggml_tensor * t) {
    return ggml_hexagon_tensor_is_tiled(t) || ggml_hexagon_tensor_can_tile(t);
}

static inline bool htp_tensors_overlap(const struct ggml_tensor * a, const struct ggml_tensor * b) {
    const uintptr_t a0 = (uintptr_t) htp_tensor_data_ptr(a);
    const uintptr_t b0 = (uintptr_t) htp_tensor_data_ptr(b);
    const uintptr_t a1 = a0 + htp_tensor_nbytes(a);
    const uintptr_t b1 = b0 + htp_tensor_nbytes(b);

    return a0 < b1 && b0 < a1;
}

struct ggml_hexagon_session;

const char * htp_session_name(const struct ggml_hexagon_session * sess);
size_t       htp_session_vtcm_size(const struct ggml_hexagon_session * sess);
uint32_t     htp_session_n_hvx(const struct ggml_hexagon_session * sess);
uint32_t     htp_session_n_hmx(const struct ggml_hexagon_session * sess);
uint32_t     htp_session_mdev_count(const struct ggml_hexagon_session * sess);

htp_op_code  htp_op_remap(const struct ggml_tensor * t);

enum htp_mm_scale_mode {
    HTP_MM_SCALE_NONE = 0,
    HTP_MM_SCALE_PER_TENSOR,
    HTP_MM_SCALE_PER_CHANNEL,
    HTP_MM_SCALE_PER_EXPERT,
    HTP_MM_SCALE_PER_CHANNEL_EXPERT,
};

// classify weight scale (src_scale(op, 0)) of GGML_OP_MUL_MAT / GGML_OP_MUL_MAT_ID
static inline enum htp_mm_scale_mode htp_get_mm_scale_mode(const struct ggml_tensor * op) {
    const struct ggml_tensor * scale = ggml_get_src_scale(op, 0);
    if (!scale) {
        return HTP_MM_SCALE_NONE;
    }
    if (ggml_is_scalar(scale)) {
        return HTP_MM_SCALE_PER_TENSOR;
    }
    if (op->op == GGML_OP_MUL_MAT_ID) {
        const int64_t n_out    = op->src[0]->ne[1];
        const int64_t n_expert = op->src[0]->ne[2];
        if (scale->ne[0] == n_out && scale->ne[1] == n_expert && scale->ne[2] == 1 && scale->ne[3] == 1) {
            return HTP_MM_SCALE_PER_CHANNEL_EXPERT;
        }
        if (ggml_is_vector(scale) && scale->ne[0] == n_expert) {
            return HTP_MM_SCALE_PER_EXPERT;
        }
        GGML_ABORT("invalid MUL_MAT_ID weight scale shape");
    }
    if (ggml_is_vector(scale) && scale->ne[0] == op->src[0]->ne[1]) {
        return HTP_MM_SCALE_PER_CHANNEL;
    }
    GGML_ABORT("invalid MUL_MAT weight scale shape");
}

// Flat open-addressed pointer map for per-graph fusion/lowering passes.
struct htp_ptr_map {
    struct slot {
        const ggml_tensor * key;
        int32_t             val;
    };
    std::vector<slot> slots;
    uint32_t          mask  = 0;
    size_t            count = 0;

    void init(size_t expected) {
        size_t cap = 64;
        while (cap < expected * 2) {
            cap <<= 1;
        }
        slots.assign(cap, { nullptr, 0 });
        mask  = (uint32_t) (cap - 1);
        count = 0;
    }

    static uint32_t hash(const ggml_tensor * k) {
        uint64_t x = (uintptr_t) k;
        x ^= x >> 33;
        x *= 0xff51afd7ed558ccdull;
        x ^= x >> 33;
        return (uint32_t) x;
    }

    void grow() {
        std::vector<slot> old = std::move(slots);
        size_t new_cap = old.empty() ? 64 : old.size() * 2;
        slots.assign(new_cap, { nullptr, 0 });
        mask = (uint32_t) (new_cap - 1);
        for (const auto & s : old) {
            if (!s.key) {
                continue;
            }
            uint32_t i = hash(s.key) & mask;
            while (slots[i].key) {
                i = (i + 1) & mask;
            }
            slots[i] = s;
        }
    }

    int find(const ggml_tensor * k) const {
        if (!k || slots.empty()) {
            return -1;
        }
        uint32_t i = hash(k) & mask;
        while (slots[i].key) {
            if (slots[i].key == k) {
                return slots[i].val;
            }
            i = (i + 1) & mask;
        }
        return -1;
    }

    int get(const ggml_tensor * k, int def = 0) const {
        if (!k || slots.empty()) {
            return def;
        }
        uint32_t i = hash(k) & mask;
        while (slots[i].key) {
            if (slots[i].key == k) {
                return slots[i].val;
            }
            i = (i + 1) & mask;
        }
        return def;
    }

    uint32_t find_or_insert(const ggml_tensor * k, uint32_t new_val, bool & inserted) {
        GGML_ASSERT(k != nullptr);
        if (count * 2 >= slots.size()) {
            grow();
        }
        uint32_t i = hash(k) & mask;
        while (slots[i].key) {
            if (slots[i].key == k) {
                inserted = false;
                return (uint32_t) slots[i].val;
            }
            i = (i + 1) & mask;
        }
        slots[i] = { k, (int32_t) new_val };
        ++count;
        inserted = true;
        return new_val;
    }

    void add(const ggml_tensor * k, int32_t delta) {
        GGML_ASSERT(k != nullptr);
        if (count * 2 >= slots.size()) {
            grow();
        }
        uint32_t i = hash(k) & mask;
        while (slots[i].key) {
            if (slots[i].key == k) {
                slots[i].val += delta;
                return;
            }
            i = (i + 1) & mask;
        }
        slots[i] = { k, delta };
        ++count;
    }
};

#endif // HTP_COMMON_H
