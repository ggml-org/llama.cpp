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

#include <string_view>

namespace ggml::hrx {

// A code publication that outlived its budget is reported by hrx-system as DEADLINE_EXCEEDED from the publication
// wait (code_queue.c, "wait for compute code publication"). The publication is still in flight and the compiled
// kernel is good, so the loader retries that load instead of failing the kernel (engine#3916). A deadline from any
// other wait is a real failure, so both the publication label and the deadline status have to match.
inline bool is_publication_timeout(std::string_view error_message) {
    return error_message.find("wait for compute code publication") != std::string_view::npos &&
           error_message.find("DEADLINE_EXCEEDED") != std::string_view::npos;
}

}  // namespace ggml::hrx
