# Deterministic draft: how to run the scenarios and the test suites

This runbook covers:

- `external/scripts/run-draft-scenarios.sh`
- the two deterministic-draft test programs

It's here because some of these steps silently fail if run from the wrong directory or with a stale binary. When they fail silently, they look like they passed, so we need an explicit checklist.

Read this file with:

- `external/README.md` -- documents for users: how to build it, per-drafter server commands, throughput tables, and a "Verify the Filter" section that runs the same checks this script runs.
- `external/scripts/run-draft-scenarios.sh` - the harness itself (179 lines, self-contained).
- `external/deterministic-draft-filter.md` - the filter/mode design notes.

All paths below assume you're in `/home/samueldoyle/Projects/GitHub/AI/llama.cpp`, and models live in `/home/samueldoyle/AI_LOCAL/Models`. Any paths not explicitly marked are relative to this repo root.

- [1. Prerequisites](#1-prerequisites)
- [2. Quickstart](#2-quickstart)
- [3. Running the scenarios](#3-running-the-scenarios)
- [4. What a passing run looks like](#4-what-a-passing-run-looks-like)
- [5. Reading the two result lines](#5-reading-the-two-result-lines)
- [6. Default mode vs intercept-all](#6-default-mode-vs-intercept-all)
- [7. The other test suites](#7-the-other-test-suites)
- [8. Traps that waste the most time](#8-traps-that-waste-the-most-time)
- [9. Error strings and fixes](#9-error-strings-and-fixes)
- [10. Which build produced these numbers](#10-which-build-produced-these-numbers)

## 1. Prerequisites

Three build products must exist and be newer than the sources they come from:

| product | path | build target |
|---|---|---|
| server | `build/bin/llama-server` | `llama-server` |
| regex plugin | `external/plugins/lib/libdeterministic_draft_spec_plugin.so` | `deterministic_draft_spec_plugin` |
| unit test | `build/bin/test-deterministic-draft` | `test-deterministic-draft` |

Follow the "## Build" section in `external/README.md` exactly.

The build configuration used here:

- `-DGGML_CUDA=ON`
- `-DLLAMA_OPENSSL=ON`
- `-DDETERMINISTIC_SPEC_ENABLED=ON`
- `-DCMAKE_BUILD_TYPE=Release`
- `-DCMAKE_CUDA_ARCHITECTURES=86`

Note: `DETERMINISTIC_SPEC_ENABLED=ON` is what registers the unit test and the plugin target.

```sh
cd /home/samueldoyle/Projects/GitHub/AI/llama.cpp
cmake -B build -DGGML_CUDA=ON -DLLAMA_OPENSSL=ON -DDETERMINISTIC_SPEC_ENABLED=ON \
      -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
cmake --build build --config Release -j"$(nproc)" --target llama-server test-deterministic-draft
cmake --build build --config Release -j"$(nproc)" --target deterministic_draft_spec_plugin
```

Before trusting any result, check if it's stale. A leftover `.so` plugin or server from an older build may still be running. In the same session, it can reproduce the numbers in `external/README.md` perfectly -- making it look correct, when it's not.

```sh
ls -la --time-style=+%Y-%m-%d_%H:%M:%S build/bin/llama-server build/bin/test-deterministic-draft \
          external/plugins/lib/libdeterministic_draft_spec_plugin.so
```

## 2. Quickstart

```sh
# every scenario: 5 default-mode + 5 intercept-all
external/scripts/run-draft-scenarios.sh

# one scenario
external/scripts/run-draft-scenarios.sh default-dspark

# the five default-mode runs only
external/scripts/run-draft-scenarios.sh default-mtp default-dspark default-eagle3 default-dflash default-dflash2
```

The exit status is 0 only if every scenario it ran started, responded, and shut down cleanly.

## 3. Running the scenarios

Each script is self-contained: it launches `build/bin/llama-server` for each scenario, waits until it's ready, sends one completion request, prints the response text and two result lines, then shuts down the server. It maintains its own copy of the scenario table and request -- mirroring `external/README.md` -- and keeps both in sync by hand.

Scenario names, in table order:

```
default-mtp  default-dspark  default-eagle3  default-dflash  default-dflash2
ia-mtp       ia-dspark       ia-eagle3       ia-dflash       ia-dflash2
```

`default-*` = filter installed, target still verifies every draft token.
`ia-*` = same plus `--det-draft-intercept-all`, and the rule is forced on (see section 6).

Environment variables:

| variable | default | meaning |
|---|---|---|
| `DET_MODELS` | `/home/samueldoyle/AI_LOCAL/Models` | model root |
| `DET_WORK` | `/tmp/det-draft-scenarios` | where `<name>.log` and `<name>.out` are written |
| `DET_PORT_BASE` | `18080` | first port; ports are handed out one per run |
| `DET_TIMEOUT` | `600` | seconds to wait for the readiness line, per run |

Ports are assigned in run order, starting at `DET_PORT_BASE`. So which port a scenario uses depends on which scenarios you run: running `run-draft-scenarios.sh` with all ten scenarios uses ports 18080-18089, while running it with just `default-dspark` uses port 18080. The artifact name identifies a run, not the port. If a port is already in use, the server exits on startup and the script prints the log tail.

Per run it prints:

```
===== <name> =====
<completion text>
<the grep'd result lines, up to 8>
(log: <DET_WORK>/<name>.log)
```

The file `<name>.log` stores the server's full stdout and stderr output, and the file `<name>.out` stores the raw JSON response.

Fixed request, identical for every scenario (`PROMPT` in the script):

```sh
curl -s http://127.0.0.1:$port/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt":"# Write a short story\nOnce upon a time","max_tokens":256}'
```

Fixed server flags appended to every scenario (`FMT` in the script):

```
--reasoning off --temp 0 --top-k 1 --top-p 1.0 -c 8192 -ngl 99 -fa on --jinja
```

The arguments per scenario are:
- `-m` for the target
- `-md` for the draft
- `--spec-type`
- `--spec-draft-n-max 16`
- `--det-draft-model <plugin>`
- Plus `--det-draft-intercept-all` for `ia-*`

Getting the model pairing right is easy to mess up.

| scenario | `-m` (target) | `-md` (draft) | `--spec-type` |
|---|---|---|---|
| `*-mtp` | `MTP/Qwen3.5-4B.Q4_K_M.gguf` | none, the target carries its own MTP head | `draft-mtp` |
| `*-dspark` | `dspark/Qwen3-4B-DSpark-Model-Q8_0.gguf` | `dspark/Qwen3-4B-DSpark-Q8_0.gguf` | `draft-dspark` |
| `*-eagle3` | `eagle3/Qwen3-8B-eagle3-Q4_K_M.gguf` | `eagle3/Qwen3-8B-speculator.eagle3-F16.gguf` | `draft-eagle3` |
| `*-dflash` | `dflash/Qwen3.5-4B.Q4_K_M.gguf` | `dflash/qwen35-4b-dflash-Q8_0.gguf` | `draft-dflash` |
| `*-dflash2` | `dflash2/Nanbeige4.3-3B-Q4_K_M.gguf` | `dflash2/Nanbeige4.3-3B-Dflash2-Q4_K_M.gguf` | `draft-dflash2` |

For DSPARK, the file with "Model" in the name is the TARGET and the other is the draft.
For DFLASH/DFLASH2, the target is the base model of the pair and the `-Dflash`/`-Dflash2` file is the drafter.
MTP and DFlash share one target weights file (`Qwen3.5-4B.Q4_K_M.gguf`).

If you want to run manually and watch it live instead of using the script (default mode):

```sh
./build/bin/llama-server \
  -m /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Model-Q8_0.gguf \
  -md /home/samueldoyle/AI_LOCAL/Models/dspark/Qwen3-4B-DSpark-Q8_0.gguf \
  --spec-type draft-dspark --spec-draft-n-max 16 \
  --det-draft-model external/plugins/lib/libdeterministic_draft_spec_plugin.so \
  --reasoning off --temp 0 --top-k 1 --top-p 1.0 \
  -c 8192 -ngl 99 -fa on --jinja --port 8080
# in another shell:
curl -s http://127.0.0.1:8080/v1/completions -H "Content-Type: application/json" \
  -d '{"prompt":"# Write a short story\nOnce upon a time","max_tokens":256}'
```

Run it from the repo root. The `--det-draft-model` path is relative.

## 4. What a passing run looks like

On this RTX 4070 machine, at commit `3b341658c` (fingerprint `b13637-3b341658c`). Each cell ran once, with one request, `max_tokens=256`, greedy sampling, and `--spec-draft-n-max=16`. The draft acceptance values are in accepted/generated; the remaining values are from statistics draft-deterministic.

| scenario | acceptance | mean len | #drafts | #truncated | #skipped | pre | post | rejected |
|---|---|---|---|---|---|---|---|---|
| `default-mtp`     | 0.08252 (143/1733) | 2.28 | 112 | 0  | 112 | 1733 | 1733 | 1590 |
| `default-dspark`  | 0.35683 (162/454)  | 2.91 | 93  | 43 | 36  | 642  | 454  | 292  |
| `default-eagle3`  | 0.06595 (123/1865) | 1.95 | 131 | 14 | 115 | 2036 | 1865 | 1742 |
| `default-dflash`  | 0.07135 (130/1822) | 2.04 | 125 | 0  | 125 | 1822 | 1822 | 1692 |
| `default-dflash2` | 0.19261 (146/758)  | 2.34 | 109 | 0  | 109 | 758  | 758  | 612  |
| `ia-mtp`          | 1.00000 (214/214)  | 6.22 | 41  | 40 | 0   | 636  | 214  | 0    |
| `ia-dspark`       | 1.00000 (218/218)  | 7.23 | 37  | 9  | 0   | 258  | 218  | 0    |
| `ia-eagle3`       | 1.00000 (237/237)  | 14.17 | 18 | 4  | 0   | 284  | 237  | 0    |
| `ia-dflash`       | 1.00000 (227/227)  | 10.08 | 28 | 16 | 0   | 419  | 227  | 0    |
| `ia-dflash2`      | 1.00000 (219/219)  | 7.64 | 36  | 6  | 0   | 246  | 219  | 0    |

The table above this row comes from commit `9f103257e`, which recorded six scenarios (no dflash/dflash2). Changes from that baseline, using the same method, show:

- default-mtp: matched counters exactly.
- default-dspark: 0.32438 (157/484), 97/47/36 -> 0.35683 (162/454), 93/43/36
- default-eagle3: 0.09456 (146/1544), 108/12/92 -> 0.06595 (123/1865), 131/14/115
- ia-mtp: matched 214/214, 41/40
- ia-dspark: 212/212, 43/22 -> 218/218, 37/9
- ia-eagle3: 232/232, 23/11 -> 237/237, 18/4

Upstream changes between the two commits can cause these shifts. Read them as build-to-build drift, not as filter regressions.

These invariants hold in every cell and are the quickest way to spot a valid run versus a garbled one:

- `#tokens post` equals the `generated` count in the acceptance line (`454` vs `454`).
- `#tokens post = accepted + #target rejected` (`454 = 162 + 292`).
- `ia-*` runs: `#skipped = 0`, `#target rejected = 0`, acceptance exactly `1.00000`.
- `default-*` runs: `#skipped` is high (36 for dspark, 115 for eagle3, 112 for mtp, 125 for dflash, 109 for dflash2). That's just the plugin skipping rounds, not an error -- see section 6.

Small differences between builds, machines, or model files are expected. Check the fingerprint (section 10) before treating a difference as a regression.

This warning appears in both DSPARK scenarios, in both modes. It's pre-existing and harmless:
- DSPARK uses the dflash implementation, and with `--spec-draft-n-max 16`, more tokens are drafted than the trained block size allows.
- DFLASH2 reports the same shape but uses its own block size ("block size 8 -- clamping to 7").

```
common_speculative_impl_draft_dflash: requested draft size (n_max=16, n_min=0) exceeds the trained block size 7 -- clamping to 7
```

## 5. Reading the two result lines

```
slot print_timing: id  0 | task 0 | draft acceptance = 0.35683 (  162 accepted /   454 generated), mean len =  2.91
statistics draft-deterministic: #drafts = 93, #truncated = 43, #skipped = 36, #tokens pre = 642, #tokens post = 454, #target rejected = 292
```

- `draft acceptance` / `mean len` - shows how many drafted tokens were accepted and the average accepted sequence length. This comes from the server's normal timing data, so it's not specific to deterministic drafting.
- `statistics draft-deterministic` - the filter's own counters:
  - `#drafts` - rounds where the filter saw a draft.
  - `#truncated` - drafts cut short at the first token that failed the rule.
  - `#skipped` - rounds the plugin declined, so the round ran as plain speculative decoding.
  - `#tokens pre` / `#tokens post` - draft tokens before and after the filter.
  - `#target rejected` - draft tokens the target refused.

Each counter adds up over the process's lifetime. Every request ends by printing stats from `common_speculative_print_stats()`, using the slot's `print_timings()`, so a log with multiple requests shows cumulative totals. Running one request per process keeps it comparable to the table.

The filter also logs where it came from, once, at startup:

```
common_speculative_init: deterministic draft filter enabled (plugin: /path/to/repo/external/plugins/lib/libdeterministic_draft_spec_plugin.so, n_max: -1)
```

The path is resolved beforehand, so a relative `--det-draft-model` appears absolute.

`n_max: -1` means no explicit `--det-draft-n-max` was provided, so the plugin's own cap is used.

No such line means the plugin wasn't installed, and all counters printed afterward are from plain speculative decoding.

## 6. Default mode vs intercept-all

The reference plugin only allows letters and whitespace. In its default mode, it limits the draft head while the target still checks every surviving token and chooses the bonus/correction token. In intercept-all mode (`--det-draft-intercept-all`), the filter is the only verifier, so the target veto disappears: for the rounds where the rule is enforced, acceptance becomes `1.00000`, `#target rejected` becomes `0`, and the output starts looping with repeated words because the rule, not the model, is choosing.

That `1.00000` assumes no round is declined. With the rule forced, that holds. Without forcing, the declined rounds still go through target verification and show normal numbers. On ia-dspark, without those settings: `draft acceptance = 0.51233 (187 accepted / 365 generated)`, `#skipped = 36`, `#target rejected = 178`.

The plugin also skips a round if its rule doesn't apply, returning `DETERMINISTIC_DRAFT_REST_SKIP`; that round then runs as plain speculative decoding. The regex plugin decides this from its own rolling match rate over `DET_DRAFT_REGEX_WINDOW` (default 256 draft tokens) with `DET_DRAFT_REGEX_MIN_MATCH` (default 0.5) as the threshold, and it enforces only after a window says the rule applies.

On the prose prompt used here, most rounds are declined: measured `#skipped = 112` (mtp), `125` (dflash), `109` (dflash2), `115` (eagle3), and `36` (dspark) of `#drafts = 112`, `125`, `109`, `131`, and `93`. That is the fallback working as designed, and it is why the `ia-*` scenarios in the script force the rule on.

```sh
env DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1 "$SERVER" $args ... --det-draft-intercept-all
```

The `external/README.md` "Run All Scenarios" section repeats that instruction, which is redundant: the script applies the two variables itself for `ia-*`. Passing them on the command line again is harmless. Forgetting them on a manual `intercept-all` run gives an intercept-all run in name only, because the plugin declines the rounds.

## 7. The other test suites

There are three different things called "the tests". You can't use them interchangeably, and two of them run silently without output if you run them from the wrong directory.

### 7.1 `ctest` - the whole repo (73 tests)

```sh
ctest --test-dir build -j8 --output-on-failure --timeout 900
```

73 tests, taking about 25 seconds total. Three of them require Python packages this tree doesn't depend on (`jinja2`, `numpy`, `torch`) and fail without them: `test-jinja-py`, `test-conversion-fp8`, and `test-kv-cache-scales`. The deterministic test (`test-deterministic-draft`) is included. ctest runs it with `WORKING_DIRECTORY .` set to `build/`, so its two regex-plugin tests look for the plugin relative to that directory and print `SKIP (no regex plugin .so found)`, then pass. That's expected, not a failure.

### 7.2 The registered unit suite - 20 tests

```sh
cd /home/samueldoyle/Projects/GitHub/AI/llama.cpp     # cwd must be the repo root
cmake --build build --target test-deterministic-draft
./build/bin/test-deterministic-draft
```

In `tests/test-deterministic-draft.cpp` (registered in `tests/CMakeLists.txt` under the `DETERMINISTIC_SPEC_ENABLED` block), each test prints `<name>... OK` and at the end prints `=== All tests passed ===`.

Successful run:
- 20 lines of `OK`
- No `SKIP` lines

If you see:
- `SKIP (no regex plugin .so found)`
That means the test was run from the wrong directory.

Two of the 20 tests use the regex plugin and therefore skip:
- `test_regex_plugin_filter_whitespace_eog`
- `test_regex_plugin_skip_fallback`

One test:
- `test_intercept_all_compatible_drafters`
Checks for `--det-draft-intercept-all` and verifies support for:
- `draft-mtp`
- `draft-dspark`
- `draft-eagle3`
- `draft-dflash`
- `draft-dflash2`
- `draft-lilicorr`

### 7.3 The XGrammar POC suite - 34 tests, not in CMake

Use the file `tests/test-deterministic-draft-xgrammar-poc.cpp`. It has its own `main()`, is intentionally not listed in `tests/CMakeLists.txt`, and its header calls it an "ARCHIVAL COPY (NOT BUILT, NOT RUN)". It's the per-drafter-type suite and is the only test that uses `filter_draft`, `apply_bitmask`, `commit_tokens`, `rollback`, `state_serialization`, and bootstrap detection against a real plugin. Build and run it manually.

```sh
cd /home/samueldoyle/Projects/GitHub/AI/llama.cpp/build/tests
DEFS=$(grep -oP '(?<=^CXX_DEFINES = ).*' CMakeFiles/test-deterministic-draft.dir/flags.make)
INCS=$(grep -oP '(?<=^CXX_INCLUDES = ).*' CMakeFiles/test-deterministic-draft.dir/flags.make)
FLAGS=$(grep -oP '(?<=^CXX_FLAGS = ).*' CMakeFiles/test-deterministic-draft.dir/flags.make)
/usr/bin/c++ $DEFS $INCS $FLAGS -c ../../tests/test-deterministic-draft-xgrammar-poc.cpp -o /tmp/xpoc.o
sed -e 's|CMakeFiles/test-deterministic-draft.dir/test-deterministic-draft.cpp.o|/tmp/xpoc.o|' \
    -e 's|-o ../bin/test-deterministic-draft|-o /tmp/test-xpoc|' \
    CMakeFiles/test-deterministic-draft.dir/link.txt > /tmp/link-xpoc.sh
bash /tmp/link-xpoc.sh
```

Run it from the plugin's own repository, not from llama.cpp. Its `find_plugin()` checks:
- `deterministic-draft.so`
- `./deterministic-draft.so`
- `../deterministic-draft-model-poc/build/deterministic-draft.so`
- `./build/deterministic-draft.so`

On this machine, the XGrammar plugin is at
`/home/samueldoyle/Projects/GitHub/AI/deterministic-draft-poc/build/deterministic-draft.so`,
so only `./build/deterministic-draft.so` can resolve -- and only when running from that directory.

```sh
cd /home/samueldoyle/Projects/GitHub/AI/deterministic-draft-poc
LLAMA_TEST_MODEL=/home/samueldoyle/AI_LOCAL/Models/MTP/Qwen3.5-4B.Q4_K_M.gguf /tmp/test-xpoc
```

Expected results:
- 34 `OK` lines
- A line saying `=== All tests passed ===`
- Exit code 0
- Startup messages:
  - `--det-draft-intercept-all is enabled for draft-...`
  - `[xgrammar-draft] Reusing cached grammar for 'python'` or `'c'`

When run from the llama.cpp root instead:
- 14 of those 34 tests print `SKIP (no plugin .so found)`
- The suite still exits 0
- This makes it easy to incorrectly think everything passed.

`LLAMA_TEST_MODEL` covers the model-backed tests:
- `test_common_checkpoint_roundtrip`
- `test_accept_all_sample_and_accept`
- `test_standard_mode_constrains_final_token`

## 8. Traps that waste the most time

1. **A silent SKIP is not a pass.** Both test programs print `SKIP (...)` and still exit 0. Check the `SKIP` output; don't rely on the exit status alone.
2. **The unit suite must run from the repo root** and the POC suite from `/home/samueldoyle/Projects/GitHub/AI/deterministic-draft-poc`. Both resolve plugin paths relative to the current directory.
3. **The naming is intercept-all.** Flag: `--det-draft-intercept-all`, struct member: `det_intercept_all`; one accessor carries its own name, `common_speculative_get_det_accept_all`. A file that is only partially renamed (half updated) doesn't compile. The POC suite isn't built with CMake, so the rest of the codebase never sees the problem.
4. **Stale build products still run.** Use `build/bin/llama-server` or the plugin `.so` from an older commit; they'll happily return strings that look like `external/README.md`. Check the file modification times and the fingerprint in the response JSON.
5. - Only `ia-*` runs are true intercept-all tests because the script forces the rule. - Any manual intercept-all run that doesn't set `DET_DRAFT_REGEX_MIN_MATCH=0 DET_DRAFT_REGEX_WINDOW=1` just measures the decline fallback and appears broken.
6. **Ports are assigned in run order, not per scenario name.** Asking for a scenario moves it to `DET_PORT_BASE`. A "port already in use" failure happens because a server is still running from an earlier manual run.
7. **`--det-draft-model` needs a compatible `--spec-type`.** If any one of these drafts is missing -- draft-mtp, draft-eagle3, draft-dspark, draft-dflash, draft-dflash2, or draft-lilicorr -- the server stops at startup instead of running unfiltered. This is the documented hard-fail case in `external/README.md`.
8. **One request per process** The counters stay comparable with the tables. The `statistics draft-deterministic` line is cumulative and printed at the end of each request, from the server's `print_timings()`.
9. The scenario table in the script and the `external/README.md` file both show the same examples, but they're separate. Updating one won't update the other.
10. **The DSPARK and DFLASH2 `clamping to 7` warnings are normal** in both modes; do not chase them.

## 9. Error strings and fixes

| string | cause | fix |
|---|---|---|
| `--det-draft-model requires a compatible drafter type (--spec-type draft-mtp, draft-eagle3, draft-dspark, draft-dflash, draft-dflash2, or draft-lilicorr)` | `--det-draft-model` given without a compatible `--spec-type`; server exits 1 | add the matching `--spec-type`, or drop `--det-draft-model` |
| `'struct common_params_deterministic_draft' has no member named 'det_accept_all'; did you mean 'det_intercept_all'?` | file still uses a stale member name | use the current names: flag `--det-draft-intercept-all`, struct member `det_intercept_all`; leave `common_speculative_get_det_accept_all` alone |
| `SKIP (no regex plugin .so found)` (unit suite) | run from somewhere other than the repo root | `cd` to the repo root and rerun |
| `SKIP (no plugin .so found)` (POC suite) | run from somewhere other than the plugin's repo | `cd /home/samueldoyle/Projects/GitHub/AI/deterministic-draft-poc` and rerun, with `LLAMA_TEST_MODEL` set |
| `load: failed to load plugin '<path>'` | wrong `--det-draft-model` path, or plugin not built | build the `deterministic_draft_spec_plugin` target; pass the path relative to the repo root |
| `error: build/bin/llama-server not built (see README.md Build)` | nothing built yet | build the three products in section 1 |
| `error: external/plugins/lib/libdeterministic_draft_spec_plugin.so not built` | plugin missing | `cmake --build build --target deterministic_draft_spec_plugin` |
| `server exited during startup:` + log tail | bad flags, missing model, or the port is taken | read the tail; check `--port`, the model paths, and `--spec-type` |
| `timed out waiting for server` | readiness probe never matches, or model load slower than `DET_TIMEOUT` | the probe greps `llama_server: listening on`, but this tree's server prints `srv  server_on_li: listening on http://...`, so the wait always expires and no request is issued; lower `DET_TIMEOUT` to fail fast, or fix the grep in `run-draft-scenarios.sh` |
| `common_speculative_init: deterministic draft filter enabled (plugin: ..., n_max: -1)` | not an error | the filter loaded; `n_max: -1` means the plugin's own cap governs |
| `requested draft size (n_max=16, n_min=0) exceeds the trained block size 7 -- clamping to 7` | DSPARK drafts through the dflash impl, block size 7 | ignore, both modes, pre-existing |
| `synthetic speculative acceptance is enabled for benchmarking; generated output is not valid` | a synthetic-acceptance knob got set | unset it; the scenarios do not use it |

## 10. Which build produced these numbers

The response JSON carries the build and commit that produced it:

```sh
python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["system_fingerprint"])' /tmp/det-draft-scenarios/ia-dspark.out
# b13637-3b341658c
```

- Build: `b13637`, Commit: `3b341658c`
- Those fingerprints mean two different binaries, so never compare their counters as if they were the same series.

- The tables in `external/README.md` and in section 4 above were both re-recorded on `3b341658c` (fingerprint `b13637-3b341658c`), so they agree with each other.
- The output text and counters follow the model files named in the commands.
- If you run with different model weights, you get different text at identical counters, and counters from those runs can't be compared at all.

- Earlier local notes:
  - Pre-rebase run log: `/tmp/opencode/detrun/`
  - Post-rebase run log: `/tmp/det-draft-scenarios/`
  - These are scratch files, not part of the repo.
