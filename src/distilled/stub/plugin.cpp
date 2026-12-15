#include "llama-distilled.h"

#include <algorithm>
#include <cstring>
#include <map>
#include <vector>

struct llama_distilled_model {
    uint32_t n_vocab = 0;
    size_t   model_bytes = 0;
};

struct seq_track {
    llama_pos min_pos           = -1;
    llama_pos max_pos           = -1;
    int32_t   accum             = 0;
    uint32_t  last_mtp_accepted = 0;
};

struct llama_distilled_context {
    llama_distilled_model * model       = nullptr;
    int                     variant_tag = 0;
    uint32_t                n_ctx       = 0;
    std::map<llama_seq_id, seq_track> seqs;
};

namespace {

bool stub_probe_model(
        const llama_distilled_model_sig * sig,
        const gguf_context *,
        const llama_model_params *) {
    return sig != nullptr && sig->n_layer == 2 && sig->n_embd == 32;
}

bool stub_probe_context(
        llama_distilled_model_t model,
        const llama_distilled_exec_sig * sig) {
    return model != nullptr && sig != nullptr;
}

llama_distilled_model_t stub_model_load(
        const llama_distilled_model_sig * sig,
        const gguf_context *,
        const char *,
        const char * const *,
        size_t,
        const llama_model_params *) {
    auto * m = new llama_distilled_model();
    m->n_vocab     = sig->n_vocab;
    m->model_bytes = 131072;
    return m;
}

void stub_model_free(llama_distilled_model_t model) {
    delete model;
}

template <int TAG>
llama_distilled_context_t stub_context_init(
        llama_distilled_model_t          model,
        const llama_distilled_exec_sig * sig,
        const llama_context_params *) {
    auto * c = new llama_distilled_context();
    c->model       = model;
    c->variant_tag = TAG;
    c->n_ctx       = sig->n_ctx;
    return c;
}

void stub_context_free(llama_distilled_context_t ctx) {
    delete ctx;
}

void stub_get_footprint(
        llama_distilled_model_t         model,
        llama_distilled_context_t       ctx,
        llama_distilled_mem_footprint * out) {
    if (!out) {
        return;
    }
    out->host_bytes           = 4096;
    out->device_model_bytes   = model ? model->model_bytes : 0;
    out->device_context_bytes = ctx ? (size_t) ctx->n_ctx * 64 : 0;
    out->device_compute_bytes = ctx ? 32 * 128 : 0;
}

int32_t stub_decode(
        llama_distilled_context_t          ctx,
        const llama_distilled_batch_view * batch,
        float                            * logits_out) {
    if (!ctx || !batch) {
        return -1;
    }
    int32_t out_row = 0;
    for (int32_t i = 0; i < batch->n_tokens; ++i) {
        const llama_token tok = batch->tokens[i];
        const llama_pos   pos = batch->pos[i];
        int32_t seq_accum = 0;
        for (int32_t s = 0; s < batch->n_seq_id[i]; ++s) {
            const llama_seq_id sid = batch->seq_id[i][s];
            auto & st = ctx->seqs[sid];
            if (st.min_pos < 0 || pos < st.min_pos) {
                st.min_pos = pos;
            }
            if (pos > st.max_pos) {
                st.max_pos = pos;
            }
            st.accum += (int32_t) tok + (int32_t) pos + 1;
            seq_accum = st.accum;
        }
        if (batch->output[i] != 0 && logits_out) {
            float * row = logits_out + (size_t) out_row * ctx->model->n_vocab;
            for (uint32_t v = 0; v < ctx->model->n_vocab; ++v) {
                row[v] = (float) (ctx->variant_tag * 1000 + seq_accum * 10 + (int32_t) v);
            }
            ++out_row;
        }
    }
    return 0;
}

void stub_mem_clear(llama_distilled_context_t ctx, bool) {
    if (ctx) {
        ctx->seqs.clear();
    }
}

bool rm_range_from_seq(seq_track & st, llama_pos p0, llama_pos p1, bool & erase_seq, bool dry_run) {
    erase_seq = false;
    if (p0 >= 0 && p1 >= 0 && p0 >= p1) {
        return true;
    }
    if (p0 >= 0 && p0 > st.max_pos) {
        return true;
    }
    if (p1 >= 0 && p1 <= st.min_pos) {
        return true;
    }
    const bool from_start = (p0 < 0 || p0 <= st.min_pos);
    const bool to_end     = (p1 < 0 || p1 > st.max_pos);
    if (from_start && to_end) {
        erase_seq = true;
        return true;
    }
    if (!from_start && to_end) {
        if (!dry_run) {
            st.max_pos = p0 - 1;
        }
        return true;
    }
    if (from_start && !to_end) {
        if (!dry_run) {
            st.min_pos = p1;
        }
        return true;
    }
    return false;
}

bool stub_mem_seq_rm(llama_distilled_context_t ctx, llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    if (!ctx) {
        return false;
    }
    if (seq_id < 0) {
        for (auto & [sid, st] : ctx->seqs) {
            (void) sid;
            bool erase_seq = false;
            if (!rm_range_from_seq(st, p0, p1, erase_seq, true)) {
                return false;
            }
        }
        for (auto it = ctx->seqs.begin(); it != ctx->seqs.end(); ) {
            bool erase_seq = false;
            rm_range_from_seq(it->second, p0, p1, erase_seq, false);
            if (erase_seq) {
                it = ctx->seqs.erase(it);
            } else {
                ++it;
            }
        }
        return true;
    }
    auto it = ctx->seqs.find(seq_id);
    if (it == ctx->seqs.end()) {
        return true;
    }
    bool erase_seq = false;
    if (!rm_range_from_seq(it->second, p0, p1, erase_seq, false)) {
        return false;
    }
    if (erase_seq) {
        ctx->seqs.erase(it);
    }
    return true;
}

void stub_mem_seq_cp(llama_distilled_context_t ctx, llama_seq_id src, llama_seq_id dst, llama_pos, llama_pos) {
    if (!ctx || src == dst) {
        return;
    }
    auto it = ctx->seqs.find(src);
    if (it != ctx->seqs.end()) {
        ctx->seqs[dst] = it->second;
    }
}

void stub_mem_seq_keep(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    if (!ctx) {
        return;
    }
    auto it = ctx->seqs.find(seq_id);
    if (it == ctx->seqs.end()) {
        ctx->seqs.clear();
        return;
    }
    seq_track saved = it->second;
    ctx->seqs.clear();
    ctx->seqs[seq_id] = saved;
}

llama_pos stub_mem_seq_pos_min(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    if (!ctx) {
        return -1;
    }
    auto it = ctx->seqs.find(seq_id);
    return it == ctx->seqs.end() ? -1 : it->second.min_pos;
}

llama_pos stub_mem_seq_pos_max(llama_distilled_context_t ctx, llama_seq_id seq_id) {
    if (!ctx) {
        return -1;
    }
    auto it = ctx->seqs.find(seq_id);
    return it == ctx->seqs.end() ? -1 : it->second.max_pos;
}

size_t stub_state_seq_get_size(llama_distilled_context_t ctx, llama_seq_id seq_id, uint32_t /*flags*/) {
    if (!ctx || ctx->seqs.count(seq_id) == 0) {
        return 0;
    }
    return sizeof(seq_track);
}

size_t stub_state_seq_get_data(llama_distilled_context_t ctx, llama_seq_id seq_id, uint8_t * dst, size_t size, uint32_t /*flags*/) {
    if (!ctx || !dst || size < sizeof(seq_track)) {
        return 0;
    }
    auto it = ctx->seqs.find(seq_id);
    if (it == ctx->seqs.end()) {
        return 0;
    }
    std::memcpy(dst, &it->second, sizeof(seq_track));
    return sizeof(seq_track);
}

size_t stub_state_seq_set_data(llama_distilled_context_t ctx, llama_seq_id seq_id, const uint8_t * src, size_t size, uint32_t /*flags*/) {
    if (!ctx || !src || size != sizeof(seq_track)) {
        return 0;
    }
    seq_track st = {};
    std::memcpy(&st, src, sizeof(seq_track));
    ctx->seqs[seq_id] = st;
    return sizeof(seq_track);
}

bool stub_has_mtp(llama_distilled_context_t ctx) {
    return ctx != nullptr;
}

int32_t stub_mtp_draft(
        llama_distilled_context_t            ctx,
        const llama_distilled_mtp_draft_req * req,
        llama_distilled_mtp_draft_out       * out) {
    if (!ctx || !req || !out || !out->tokens) {
        return -1;
    }
    const uint32_t n_vocab = ctx->model->n_vocab;
    const uint32_t acc_off = ctx->seqs.count(req->seq_id) ? ctx->seqs[req->seq_id].last_mtp_accepted : 0;

    uint32_t drafted = 0;
    for (uint32_t i = 0; i < req->n_draft_max; ++i) {
        const float p = std::max(0.05f, 0.9f - 0.2f * (float) i);
        if (p < req->p_min) {
            break;
        }
        const llama_token tok = (llama_token) (((uint32_t) req->last_token + acc_off + i + 1) % n_vocab);
        out->tokens[drafted] = tok;
        if (out->probs) {
            out->probs[drafted] = p;
        }
        if (req->sample_mode == LLAMA_DISTILLED_MTP_SAMPLE_TOPK &&
            out->topk_stride > 0 && out->topk_tokens && out->topk_probs) {
            const size_t base = (size_t) drafted * out->topk_stride;
            for (uint32_t k = 0; k < out->topk_stride; ++k) {
                out->topk_tokens[base + k] = LLAMA_TOKEN_NULL;
                out->topk_probs[base + k]  = 0.0f;
            }
            out->topk_tokens[base + 0] = tok;
            out->topk_probs[base + 0]  = p;
            if (out->topk_stride > 1) {
                out->topk_tokens[base + 1] = (llama_token) ((uint32_t) (tok + 1) % n_vocab);
                out->topk_probs[base + 1]  = 1.0f - p;
            }
        }
        ++drafted;
    }
    out->n_drafted = drafted;
    return 0;
}

void stub_mtp_accept(llama_distilled_context_t ctx, llama_seq_id seq_id, uint32_t n_accepted) {
    if (!ctx) {
        return;
    }
    ctx->seqs[seq_id].last_mtp_accepted = n_accepted;
}

int32_t stub_repack_model(
        const char * path_in,
        const char * path_out,
        const char * /*options*/,
        char       * err_buf,
        size_t       err_cap) {
    FILE * fin = std::fopen(path_in, "rb");
    if (!fin) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "cannot open input");
        }
        return -1;
    }
    FILE * fout = std::fopen(path_out, "wb");
    if (!fout) {
        std::fclose(fin);
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "cannot open output");
        }
        return -1;
    }
    uint8_t buf[4096];
    size_t n = 0;
    while ((n = std::fread(buf, 1, sizeof(buf), fin)) > 0) {
        if (std::fwrite(buf, 1, n, fout) != n) {
            std::fclose(fin);
            std::fclose(fout);
            if (err_buf && err_cap > 0) {
                std::snprintf(err_buf, err_cap, "write failed");
            }
            return -1;
        }
    }
    const bool read_err = std::ferror(fin) != 0;
    const int close_in  = std::fclose(fin);
    const int close_out = std::fclose(fout);
    if (read_err || close_in != 0 || close_out != 0) {
        if (err_buf && err_cap > 0) {
            std::snprintf(err_buf, err_cap, "I/O error during repack");
        }
        return -1;
    }
    return 0;
}

const llama_distilled_iface VARIANT_WIDE = {
    LLAMA_DISTILLED_ABI_VERSION,
    sizeof(llama_distilled_iface),
    "stub-qwen35-wide",
    "id=stub-qwen35-wide;dev=stub;ver>=81;"
    "arch=qwen35;l=2;e=32;ff=64;hq=4;hkv=2;hd=16;rot=8;gdn=2x4x16c4i2;v=64;tied=1;hdmd=0;w=f32|q4_0|q8_0;"
    "ct=def;causal=1;kv=f16:f16;ctx<=32768;seq<=4;rope=none:10000:1|linear:10000:1;"
    "embd=0;einp=0;mnd=0;nextn=0;linp=0;lora=0;cvec=0;smpl=host;rss=0;trn=0",
    stub_probe_model,
    stub_probe_context,
    stub_model_load,
    stub_model_free,
    stub_context_init<1>,
    stub_context_free,
    stub_get_footprint,
    stub_decode,
    stub_mem_clear,
    stub_mem_seq_rm,
    stub_mem_seq_cp,
    stub_mem_seq_keep,
    stub_mem_seq_pos_min,
    stub_mem_seq_pos_max,
    stub_state_seq_get_size,
    stub_state_seq_get_data,
    stub_state_seq_set_data,
    nullptr,
    nullptr,
    nullptr,
    nullptr,
};

const llama_distilled_iface VARIANT_TIGHT = {
    LLAMA_DISTILLED_ABI_VERSION,
    sizeof(llama_distilled_iface),
    "stub-qwen35-tight",
    "id=stub-qwen35-tight;dev=stub;ver>=81;"
    "arch=qwen35;l=2;e=32;ff=64;hq=4;hkv=2;hd=16;rot=8;gdn=2x4x16c4i2;v=64;tied=1;hdmd=0;w=f32|q4_0;"
    "ct=def;causal=1;kv=f16:f16;ctx<=4096;seq<=4;rope=none:1e4:1|linear:1e4:1;"
    "embd=0;einp=0;mnd=0;nextn=0;linp=0;lora=0;cvec=0;smpl=host;rss=0;trn=0",
    stub_probe_model,
    stub_probe_context,
    stub_model_load,
    stub_model_free,
    stub_context_init<2>,
    stub_context_free,
    stub_get_footprint,
    stub_decode,
    stub_mem_clear,
    stub_mem_seq_rm,
    stub_mem_seq_cp,
    stub_mem_seq_keep,
    stub_mem_seq_pos_min,
    stub_mem_seq_pos_max,
    stub_state_seq_get_size,
    stub_state_seq_get_data,
    stub_state_seq_set_data,
    stub_has_mtp,
    stub_mtp_draft,
    stub_mtp_accept,
    stub_repack_model,
};

} // namespace

extern "C" LLAMA_DISTILLED_EXPORT const llama_distilled_iface * llama_distilled_get_variant(size_t idx) {
    switch (idx) {
        case 0: return &VARIANT_WIDE;
        case 1: return &VARIANT_TIGHT;
        default: return nullptr;
    }
}
