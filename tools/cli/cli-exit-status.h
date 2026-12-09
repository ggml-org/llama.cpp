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

namespace cli {

// A run is a success only if every turn it started completed.
//
// llama-cli printed "Exiting..." and returned 0 unconditionally, so a server that failed to prepare every kernel and
// produced no token still exited 0. Callers that read the exit code -- CI gates, A/B harnesses, agents -- therefore
// recorded a dead run as a clean one; the fork's own dispatch A/B script did exactly that and published a dispatch
// census taken from a graph that never computed a token (engine #4094).
//
// Two rules, both pinned by tests/test-cli-exit-status.cpp:
//
//   - any failed turn makes the whole run non-zero, including when a later turn succeeds. A script asking "did this
//     work?" must not get a different answer because the model recovered on the second prompt.
//   - an interruption is not a failure. Ctrl-C stops the stream without an error payload, so the turn is recorded as
//     completed and the run still exits 0. Turning every user interrupt into a red exit code would be a worse defect
//     than the one this fixes.
class run_status {
public:
    void record_turn(bool completed) {
        failed_ = failed_ || !completed;
    }

    bool failed() const {
        return failed_;
    }

    int exit_code() const {
        return failed_ ? 1 : 0;
    }

private:
    bool failed_ = false;
};

} // namespace cli
