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
// Looped recurrent depth for qwen4exp (--loop-adapter): the adapter's tensors and geometry. The loop method and the
// sidecar format it reads come from Jason Titus' looped-qwen work (MIT, github.com/jasontitus/loopedqwen-next); this
// file and qwen4exp-loop.cpp are our own implementation of it in ggml. Tensor names: tools/loop-adapter.
#pragma once

#include "ggml.h"
#include "ggml-cpp.h"

#include <cstdint>
#include <vector>

struct qwen4exp_loop_mixer {
    int           layer = -1;
    ggml_tensor * a     = nullptr;  // [stream, rank]
    ggml_tensor * b     = nullptr;  // [rank, stream]
    ggml_tensor * norm  = nullptr;  // [n_embd, hc]: GroupedRMSNorm weight w, applied as (1 + w)
    std::vector<ggml_tensor *> gamma;  // per extra pass p (index p - 1): tanh(gamma)          [n_embd, hc]
    std::vector<ggml_tensor *> kappa;  // per extra pass p (index p - 1): 1 + tanh(dkappa)     [n_embd, hc]
};

struct qwen4exp_loop_adapter {
    uint32_t n_pass     = 0;  // T: total passes over the core (0 = no adapter loaded)
    uint32_t core_start = 0;
    uint32_t core_end   = 0;  // exclusive
    float    cd_omega   = 0.0f;
    ggml_tensor * entry_a = nullptr;  // [2 * stream, rank]
    ggml_tensor * entry_b = nullptr;  // [rank, stream]
    ggml_tensor * norm_s  = nullptr;
    ggml_tensor * norm_a  = nullptr;
    std::vector<ggml_tensor *> gs;    // per extra pass: tanh(g_state)
    std::vector<ggml_tensor *> gm;    // per extra pass: tanh(g_mix)
    std::vector<qwen4exp_loop_mixer> mixers;
    ggml_context_ptr        ctx;
    ggml_backend_buffer_ptr buf;

    const qwen4exp_loop_mixer * mixer_at(int il) const {
        for (const auto & m : mixers) {
            if (m.layer == il) {
                return &m;
            }
        }
        return nullptr;
    }
};
