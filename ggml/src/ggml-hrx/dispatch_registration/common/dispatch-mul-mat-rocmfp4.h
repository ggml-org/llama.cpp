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

#pragma once

#include "../dispatch-registry.h"

namespace ggml::hrx {

// ROCmFP4 (ggml types 100/101) weight x f32 activation matvec, one workitem per output row.
// Kernel: kernel-corpus/kernels/hrx/mul_mat_vec_rocmfp4_f32.loom (ported from ROCmFPX, MIT).
void register_mul_mat_rocmfp4_dispatch(DispatchRegistryBuilder & registry);

}  // namespace ggml::hrx
