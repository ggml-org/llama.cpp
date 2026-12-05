// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// Looped recurrent depth (--loop-adapter): the virtual layer ids a loop adapter's extra passes run under. Each extra
// pass re-runs the core layers with the same weights and its own caches, so each (pass, layer) gets an id past every
// real and MTP layer, and every per-layer hparam answers for it as for the layer it re-runs.
#include "llama-hparams.h"

#include "ggml.h"

uint32_t llama_hparams::n_layer_mem() const {
    return n_layer_all + n_layer_loop;
}

uint32_t llama_hparams::n_layer_recr_mem() const {
    return n_layer_loop > 0 ? n_layer_all + n_layer_loop : n_layer();
}

uint32_t llama_hparams::loop_base(uint32_t il) const {
    if (n_layer_loop == 0 || il < n_layer_all) {
        return il;
    }
    GGML_ASSERT(loop_core_len > 0 && il < n_layer_all + n_layer_loop);
    return loop_core_start + (il - n_layer_all) % loop_core_len;
}

uint32_t llama_hparams::loop_layer(uint32_t pass, uint32_t il) const {
    GGML_ASSERT(pass >= 1 && il >= loop_core_start && il < loop_core_start + loop_core_len);
    const uint32_t v = n_layer_all + (pass - 1) * loop_core_len + (il - loop_core_start);
    GGML_ASSERT(v < n_layer_all + n_layer_loop && v < LLAMA_MAX_LAYERS);
    return v;
}

void llama_hparams::alias_loop_layers() {
    GGML_ASSERT(n_layer_all + n_layer_loop <= LLAMA_MAX_LAYERS);
    for (uint32_t v = n_layer_all; v < n_layer_all + n_layer_loop; ++v) {
        const uint32_t b = loop_base(v);
        n_head_arr[v]            = n_head_arr[b];
        n_head_kv_arr[v]         = n_head_kv_arr[b];
        n_ff_arr[v]              = n_ff_arr[b];
        n_ff_exp_arr[v]          = n_ff_exp_arr[b];
        n_expert_used_arr[v]     = n_expert_used_arr[b];
        rope_pattern[v]          = rope_pattern[b];
        is_swa_impl[v]           = is_swa_impl[b];
        is_recr_impl[v]          = is_recr_impl[b];
        xielu_alpha_n[v]         = xielu_alpha_n[b];
        xielu_alpha_p[v]         = xielu_alpha_p[b];
        xielu_beta[v]            = xielu_beta[b];
        xielu_eps[v]             = xielu_eps[b];
        is_indexer_full_impl[v]  = is_indexer_full_impl[b];
        dsv4_compress_ratios[v]  = dsv4_compress_ratios[b];
        dsv41_kv_src[v]          = dsv41_kv_src[b];
        dsv41_topk_src[v]        = dsv41_topk_src[b];
        is_ple_impl[v]           = is_ple_impl[b];
        deepstack_mapping_arr[v] = deepstack_mapping_arr[b];
        swiglu_clamp_exp[v]      = swiglu_clamp_exp[b];
        swiglu_clamp_shexp[v]    = swiglu_clamp_shexp[b];
    }
    check_loop_layers();
}

// every per-layer accessor must answer for a virtual id exactly as for the layer it re-runs: an accessor added later
// without loop_base() (or a per-layer array alias_loop_layers() does not copy) would read another layer's value or 0
void llama_hparams::check_loop_layers() const {
    for (uint32_t v = n_layer_all; v < n_layer_all + n_layer_loop; ++v) {
        const uint32_t b = loop_base(v);
        GGML_ASSERT(n_head(v)          == n_head(b));
        GGML_ASSERT(n_head_kv(v)       == n_head_kv(b));
        GGML_ASSERT(n_ff(v)            == n_ff(b));
        GGML_ASSERT(n_ff_exp(v)        == n_ff_exp(b));
        GGML_ASSERT(n_expert_used(v)   == n_expert_used(b));
        GGML_ASSERT(n_rot(v)           == n_rot(b));
        GGML_ASSERT(n_embd_head_k(v)   == n_embd_head_k(b));
        GGML_ASSERT(n_embd_head_v(v)   == n_embd_head_v(b));
        GGML_ASSERT(n_embd_k_gqa(v)    == n_embd_k_gqa(b));
        GGML_ASSERT(n_embd_v_gqa(v)    == n_embd_v_gqa(b));
        GGML_ASSERT(is_recr(v)         == is_recr(b));
        GGML_ASSERT(is_swa(v)          == is_swa(b));
        GGML_ASSERT(is_ple(v)          == is_ple(b));
        GGML_ASSERT(is_indexer_full(v) == is_indexer_full(b));
        GGML_ASSERT(has_rope(v)        == has_rope(b));
    }
}
