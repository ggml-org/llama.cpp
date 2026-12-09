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

// Host test for tools/cli/cli-exit-status.h: a llama-cli run reports success only if every turn it started completed.
// Pure -- no server, no model, no device, ~0 s.
//
// The case it exists for (engine #4094): a prefill graph whose kernels all failed to prepare
// ("failed to prepare command N kind=Kernel", 69 reasons, then "Compute error") produced
// "[ Prompt: 0.0 t/s | Generation: 0.0 t/s ]" and the process still exited 0. A harness that checked only $?
// recorded it as a clean run, and the dispatch census it published came from a graph that never computed a token.

#include "cli-exit-status.h"

#include <cstdio>
#include <cstdlib>

#define REQUIRE(condition)                                                                           \
    do {                                                                                             \
        if (!(condition)) {                                                                          \
            std::fprintf(stderr, "%s:%d: requirement failed: %s\n", __FILE__, __LINE__, #condition); \
            std::abort();                                                                            \
        }                                                                                            \
    } while (false)

int main() {
    // A run that started no turn is not a failure: --help, an immediate EOF, and the flags/usage paths all get here.
    {
        cli::run_status status;
        REQUIRE(!status.failed());
        REQUIRE(status.exit_code() == 0);
    }

    // The normal case.
    {
        cli::run_status status;
        status.record_turn(true);
        REQUIRE(!status.failed());
        REQUIRE(status.exit_code() == 0);
    }

    // The defect itself: one turn, and it failed. Before cli-exit-status this exit code was 0 no matter what.
    {
        cli::run_status status;
        status.record_turn(false);
        REQUIRE(status.failed());
        REQUIRE(status.exit_code() == 1);
    }

    // A failure stays a failure when a later turn succeeds -- "it worked on the second try" is not a clean run for a
    // caller that is about to trust the first one's output.
    {
        cli::run_status status;
        status.record_turn(false);
        status.record_turn(true);
        REQUIRE(status.failed());
        REQUIRE(status.exit_code() == 1);
    }

    // ... and in the other order too, so the accumulator cannot be "remember the last turn".
    {
        cli::run_status status;
        status.record_turn(true);
        status.record_turn(false);
        REQUIRE(status.failed());
        REQUIRE(status.exit_code() == 1);
    }

    // Many good turns stay clean (interactive mode).
    {
        cli::run_status status;
        for (int i = 0; i < 100; i++) {
            status.record_turn(true);
        }
        REQUIRE(status.exit_code() == 0);
    }

    // An interruption is not a failure: Ctrl-C ends the request without an error payload, which the CLI records as a
    // completed turn. A run stopped by the user must still exit 0.
    {
        cli::run_status status;
        status.record_turn(true);   // the interrupted turn: no error payload was received
        REQUIRE(status.exit_code() == 0);
    }

    // A failure is sticky across many later good turns.
    {
        cli::run_status status;
        status.record_turn(true);
        status.record_turn(false);
        for (int i = 0; i < 10; i++) {
            status.record_turn(true);
        }
        REQUIRE(status.exit_code() == 1);
    }

    std::printf("cli exit status: all cases passed\n");
    return 0;
}
