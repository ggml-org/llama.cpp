#include "llama-moe-router.h"

#include "llama-arch.h"
#include "llama-impl.h"
#include "llama-model.h"
#include "moe-router-delta.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <algorithm>
#include <map>
#include <stdexcept>
#include <vector>

struct llama_moe_router::impl {
    moe_router_delta delta;

    // per buffer type: the metadata context and the buffer that owns the data
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr>          ctx;
    std::map<ggml_backend_buffer_type_t, ggml_backend_buffer_ptr>   buf;

    std::vector<ggml_tensor *> a; // dense W [n_embd, n_expert] or low-rank A [n_embd, rank]
    std::vector<ggml_tensor *> b; // low-rank B [rank, n_expert]

    uint64_t bytes = 0;
};

llama_moe_router::llama_moe_router(const llama_model & model, const std::string & path)
        : pimpl(std::make_unique<impl>()) {
    impl & p = *pimpl;
    const llama_hparams & hparams = model.hparams;

    moe_router_delta_model identity;
    identity.architecture = llm_arch_name(model.arch);
    identity.n_layer      = hparams.n_layer_all;
    identity.n_expert     = hparams.n_expert;
    identity.n_embd       = hparams.n_embd;

    std::string error;
    if (!moe_router_delta_load(path, identity, p.delta, &error)) {
        throw std::runtime_error("router delta: " + error);
    }
    if (!p.delta.model.model_sha256.empty()) {
        LLAMA_LOG_INFO("%s: delta is bound to model sha256 %s (not verified against the loaded file)\n",
                __func__, p.delta.model.model_sha256.c_str());
    }

    const uint32_t n_layer  = p.delta.model.n_layer;
    const uint32_t n_expert = p.delta.model.n_expert;
    const uint32_t n_embd   = p.delta.model.n_embd;
    p.a.assign(n_layer, nullptr);
    p.b.assign(n_layer, nullptr);

    // a layer's delta goes on the buffer type of its router weight, so the
    // matmul runs on the device that computes the layer. Inert layers (all
    // weights zero) are skipped: they must not add ops to the graph.
    std::map<ggml_backend_buffer_type_t, std::vector<uint32_t>> groups;
    size_t n_router_layers = 0;
    for (uint32_t il = 0; il < n_layer; ++il) {
        const ggml_tensor * w = il < model.layers.size() ? model.layers[il].ffn_gate_inp : nullptr;
        if (w == nullptr || w->buffer == nullptr) {
            continue;
        }
        n_router_layers++;
        const moe_router_delta_layer & l = p.delta.layers[il];
        const bool nonzero = std::any_of(l.a.begin(), l.a.end(), [](float f) { return f != 0.0f; }) ||
                             std::any_of(l.b.begin(), l.b.end(), [](float f) { return f != 0.0f; });
        if (nonzero) {
            groups[ggml_backend_buffer_get_type(w->buffer)].push_back(il);
        }
    }
    if (n_router_layers == 0) {
        throw std::runtime_error("router delta: the model has no allocated MoE router tensors");
    }
    if (groups.empty()) {
        LLAMA_LOG_INFO("%s: router delta '%s' is inert (every weight is zero)\n", __func__, path.c_str());
        return;
    }

    for (auto & [buft, layers] : groups) {
        size_t n_tensors = 0;
        for (uint32_t il : layers) {
            n_tensors += p.delta.layers[il].rank == 0 ? 1 : 2;
        }
        ggml_init_params ip = {
            /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
            /*.mem_buffer =*/ nullptr,
            /*.no_alloc   =*/ true,
        };
        ggml_context_ptr ctx(ggml_init(ip));
        if (!ctx) {
            throw std::runtime_error("router delta: failed to create the tensor context");
        }
        for (uint32_t il : layers) {
            const moe_router_delta_layer & l = p.delta.layers[il];
            if (l.rank == 0) {
                p.a[il] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, n_expert);
                ggml_format_name(p.a[il], "moe_router_delta.a.%u", il);
            } else {
                p.a[il] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_embd, l.rank);
                p.b[il] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, l.rank, n_expert);
                ggml_format_name(p.a[il], "moe_router_delta.a.%u", il);
                ggml_format_name(p.b[il], "moe_router_delta.b.%u", il);
            }
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            throw std::runtime_error("router delta: failed to allocate " +
                    std::string(ggml_backend_buft_name(buft)));
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (uint32_t il : layers) {
            const moe_router_delta_layer & l = p.delta.layers[il];
            ggml_backend_tensor_set(p.a[il], l.a.data(), 0, l.a.size()*sizeof(float));
            if (p.b[il] != nullptr) {
                ggml_backend_tensor_set(p.b[il], l.b.data(), 0, l.b.size()*sizeof(float));
            }
        }
        p.bytes += ggml_backend_buffer_get_size(buf.get());
        LLAMA_LOG_INFO("%s: %zu layers on %s, %.2f MiB\n", __func__, layers.size(),
                ggml_backend_buft_name(buft), double(ggml_backend_buffer_get_size(buf.get()))/1024.0/1024.0);
        p.ctx[buft] = std::move(ctx);
        p.buf[buft] = std::move(buf);
    }

    LLAMA_LOG_INFO("%s: router delta '%s' loaded: %u layers, %u experts, %u embd, %.2f MiB\n", __func__,
            path.c_str(), n_layer, n_expert, n_embd, double(p.bytes)/1024.0/1024.0);
}

llama_moe_router::~llama_moe_router() = default;

ggml_tensor * llama_moe_router::a(int il) const {
    return il >= 0 && size_t(il) < pimpl->a.size() ? pimpl->a[il] : nullptr;
}

ggml_tensor * llama_moe_router::b(int il) const {
    return il >= 0 && size_t(il) < pimpl->b.size() ? pimpl->b[il] : nullptr;
}

uint64_t llama_moe_router::bytes() const {
    return pimpl->bytes;
}

const std::string & llama_moe_router::model_sha256() const {
    return pimpl->delta.model.model_sha256;
}
