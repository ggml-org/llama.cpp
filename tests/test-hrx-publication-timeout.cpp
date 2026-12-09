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

// engine#3916: only a code publication that outlived its budget may be retried. Widening the classifier to any
// deadline, or to the publication label alone, would retry a broken kernel forever, so each case below pins one
// half of the match. No device is opened.

#include "runtime/publication-timeout.h"

#include <cstdio>
#include <string>

static int failures = 0;

static void check(const char * what, bool ok) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what);
    if (!ok) {
        failures++;
    }
}

int main() {
    // The field report from the GLM tree, verbatim: hrx-system names the wait and libamdf's deadline status.
    const std::string reported =
        "load hsaco: hrx-ac2023/runtime/src/iree/hal/driver/amd/gpu/code_queue.c:381: DEADLINE_EXCEEDED; "
        "[wait for compute code publication] libamdf API status 0x00000007";
    check("the reported publication timeout is retryable", ggml::hrx::is_publication_timeout(reported));

    check("a publication that failed for another reason is not retried",
          !ggml::hrx::is_publication_timeout(
              "load hsaco: code_queue.c:381: OUT_OF_RESOURCE; [wait for compute code publication]"));
    check("a deadline from another wait is not retried",
          !ggml::hrx::is_publication_timeout("code_queue.c:340: DEADLINE_EXCEEDED; [wait for submission retirement]"));
    check("a deadline with no publication label is not retried",
          !ggml::hrx::is_publication_timeout("code_queue.c:381: DEADLINE_EXCEEDED;"));
    check("a publication label with no status is not retried",
          !ggml::hrx::is_publication_timeout("[wait for compute code publication]"));
    check("an empty message is not retried", !ggml::hrx::is_publication_timeout(""));

    // The loader's own wording around the driver's status must not change the answer: the real error is a prefix
    // ("load <key>: ") that names the kernel, and a key inside it must not decide the match.
    check("a kernel key that mentions the wait does not decide the match",
          ggml::hrx::is_publication_timeout(
              "load gfx1151|abc|ggml_mul_mat_id_decode_f32_wave64: code_queue.c:381: DEADLINE_EXCEEDED; "
              "[wait for compute code publication] libamdf API status 0x00000007"));

    std::printf("test-hrx-publication-timeout: %s\n", failures == 0 ? "ok" : "FAIL");
    return failures == 0 ? 0 : 1;
}
