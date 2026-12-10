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

// 1bit's allocation-safety layer for HRX, kept out of AMD's ggml-hrx.cpp: a real pool budget that the
// planner can see, and a poisoned-device state so the first fault stops the process instead of feeding a
// wedged ring. ggml-hrx.cpp only calls in.

#pragma once

#include <string>

#include <cstddef>
#include <cstdint>

namespace ggml::hrx::onebit {

// The budget every HRX buffer is charged against (engine #680). GGML_HRX_POOL_LIMIT_MB wins when set, otherwise the
// budget is the GTT ceiling (memory_total minus GGML_HRX_GTT_RESERVE_MB, default 16384) less what other processes
// already hold (memory_total - memory_free). A GTT plan past this budget is refused at allocation instead of
// faulting the device: #680 is a gfxhub page fault plus a MODE2 reset at GTT 106.5 of 120 GiB.
// The two terms the budget is the minimum of, and the budget itself. Returned together so a caller can PRINT what the
// decision used instead of recomputing it, and so the log can name the term that bound (engine #1502).
struct pool_budget_terms_t {
    size_t gtt_term       = 0;   // (total - reserve) - in_use, from the driver counters
    size_t host_available = 0;   // MemAvailable as passed in, or kHostUnknown
    size_t budget         = 0;   // min(gtt_term, host_available), or gtt_term when the host figure is unknown
    bool   host_bound     = false;
};

// |memory_available| is the host's MemAvailable. On an APU the GTT ceiling and DRAM are the same pool, so what the allocator
// can serve is bounded by both: this is the term that differs between two loads with identical GTT counters and opposite
// outcomes (engine #1502). kHostUnknown means "could not be read" and only then is the term ignored - a measured zero means the
// host has nothing left, the worst moment to admit a launch, so it must refuse. Defaulted so a diagnostic-only caller keeps
// meaning "GTT arithmetic only" (llama.cpp #255) and every existing call site still compiles.
inline constexpr size_t kHostUnknown = static_cast<size_t>(-1);

pool_budget_terms_t pool_budget_terms(size_t memory_total, size_t memory_free, size_t memory_available = kHostUnknown);
size_t pool_budget(size_t memory_total, size_t memory_free, size_t memory_available = kHostUnknown);
// The refusal line, as text (engine #2069, llama.cpp #259's review). A budget of 0 means "nothing fits", and WHICH term made
// it zero decides what the operator should free: the GTT ceiling leaves GTT and the reserve as the knobs, while a host-bound
// budget leaves host memory, and "free GTT" would send them to the wrong one. Pure, so the two wordings are pinned by
// test-hrx-pool-refusal-budget.cpp without a device -- the whole product of a guardrail is this line.
std::string pool_refusal_note(const pool_budget_terms_t & terms, size_t memory_total, size_t memory_free, const char * device_name);

// true when GGML_HRX_POOL_LIMIT_MB is in force: pool_budget() then returns that fixed limit rather than a
// remainder, so a caller that prints the figure has to word it differently.
bool   pool_budget_is_fixed_limit();

// engine #1502/#259: the host term as the pool arithmetic wants it. `readable` says whether the figure was actually
// taken; a *measured* zero is passed through as 0 (a host with nothing left must refuse), while an unreadable one
// becomes kHostUnknown so the term is dropped rather than refusing everything. The two call sites that used
// `raw == 0 ? kHostUnknown : raw` collapsed those two cases - see tests/test-hrx-pool-refusal-budget.cpp.
size_t pool_host_term(size_t raw, bool readable);

// The same term, READ AND CLASSIFIED IN ONE SEQUENCED STEP (engine #1942). Both call sites used to write
//     pool_host_term(raw, host_memory_available_bytes(raw))
// which hands `raw` to the callee BY VALUE while a sibling argument fills it. C++ leaves the order in which a call's
// arguments are evaluated unspecified, and clang evaluates them left to right: the by-value `raw` is copied (still 0)
// before the reader runs, so the term arrives as (0, readable = true) - a "measured zero" - on a host with tens of
// GiB available. The open-time guardrail then refused the device outright ("leaves nothing under the ceiling", no
// device registered, `--device HRX0` invalid) and the live check refused every allocation. g++ evaluates right to
// left, so the same line was correct there and the fault only showed on the pinned toolchain's own compiler.
// |reader| is host_memory_available_bytes in production; a parameter so the test can drive the three cases without
// a live /proc. |raw| receives the figure the reader took (0 when it took none), for the caller's log line.
size_t pool_host_term_read(bool (*reader)(size_t &), size_t & raw);

// The budget after an allocation the allocator refused, given the size it refused (engine #1502).
//
// The guardrail can only estimate what the pool will serve - ROCr exposes no "available" query, so pool_budget() comes from the
// sysfs GTT counter. When the allocator then refuses a size the budget admitted, that refusal is the only information the process
// ever gets about the provider's real ceiling, so spend it - but spend only what it proves: this size did not fit, so cap the
// budget at size-1 (the largest size still admissible) instead of subtracting the whole refused size, which would compound across
// retries and wedge a retrying process at zero. The next launch of that size is then refused at admission with both numbers,
// instead of failing again at model load. A budget of 0 means "device size unknown, unfettered" and stays 0. The cap is not
// permanent: pool_budget_observe() lifts it as soon as the pool is observed to have grown past the refusal's own figure.
size_t pool_budget_after_refusal(size_t budget, size_t size);

// The admission state: the budget admission uses, the cap recorded at the last refusal (0 = none), and the free figure seen when
// that cap was applied. The cap is evidence about the pool at ONE instant, so it is kept with its evidence rather than on its own.
struct pool_budget_state_t {
    size_t budget   = 0;
    size_t cap      = 0;
    size_t cap_free = 0;
};

// Bytes this process currently holds against the pool (the ledger pool_reserve/pool_release maintain).
size_t pool_allocated();

// Records a refusal of |size| bytes, seen with |free_now| free: that size can no longer be admitted, so the budget is capped at
// size-1, and the free figure is kept so the cap can be refuted later.
pool_budget_state_t pool_budget_note_refusal(pool_budget_state_t state, size_t size, size_t free_now);

// Recomputes the budget from a live observation of the pool (|free_bytes| from the driver's counters, which already contain this
// process's own allocations, and |allocated| = pool_allocated()).
//
// Two properties this exists to keep (engine #1502 review):
//  - the process's own memory is counted ONCE: the counters include it, so the basis for pool_budget() adds it back, because
//    pool_remaining() subtracts the ledger again further down the admission path;
//  - a cap is cleared only when it is LIFTED (the pool grew past the figure the refusal saw). When the pool is smaller the cap and
//    its evidence are kept, and only this call's budget is bounded by it - otherwise one low reading becomes a permanent ceiling.
pool_budget_state_t pool_budget_observe(size_t memory_total, size_t free_bytes, size_t allocated, pool_budget_state_t state,
                                        size_t memory_available = kHostUnknown);

// The reserve the ceiling keeps for the driver and for kernel/transient spikes, in bytes.
//
// engine#2986: the value is a CAP, not a constant. A flat 16 GiB left a 16 GB machine (about 8 GiB of GTT by default) and
// a 32 GB one (about 16 GiB) with a ceiling of zero, so this refused the device at registration for every model -- and
// the owner's direction is machines with 16 GB or less. Pass the device's GTT total to get min(16 GiB, a quarter of
// it) -- the engine's planner uses the same quarter (engine#2995), and the two must not disagree; pass 0 (the default)
// when the total is unknown, which keeps the flat value the #680 measurement established.
size_t pool_reserve_bytes(size_t gtt_total = 0);

// GTT total and currently used bytes, from the driver's own counters (/sys/class/drm/card*/device/mem_info_gtt_*).
// The AMDGPU HAL does not report available memory through hrx_device_memory_info (libhrx returns UNAVAILABLE), and
// these counters are the only cross-process view: the #680 ceiling has to account for what other agents hold too.
bool gtt_counters(size_t & total, size_t & used);

// Charge `size` against `budget`; false (with one log line naming the sizes) when it does not fit.
// True when |size| fits the live pool (|total|, |used| from the driver's counters) with |margin| of headroom. Pure, so the
// test drives it; the underflow and margin-saturation guards live here rather than in the caller.
// The live check takes the host term too (engine #1502): the counters report GTT, but a hsa_amd_memory_pool_allocate on
// this APU is served by host RAM, so `min(GTT free, MemAvailable)` is the honest figure -- the same two-term model the
// open-time budget uses. kHostUnknown disables the term (an unreadable /proc must not refuse anything).
bool pool_live_fits(size_t size, size_t total, size_t used, size_t margin,
                    size_t memory_available = kHostUnknown);

bool pool_reserve(size_t budget, size_t size, const char * what);

// Give bytes back. Every failure path in an allocation must call this.
void pool_release(size_t size);

// What is left of the budget: what the ggml planner is told it may use.
size_t pool_remaining(size_t budget);

// engine #4088: a forecast of what a program is about to ask the pool to hold at once, in bytes.
//
// The per-allocation guard is too late to be useful: a 101 GiB model on a 90 GiB budget materializes weights one at a
// time and the refusal lands on weight 51 of 140, 8.5 s into a load, with a message about that one weight. The sum is
// knowable before the first copy -- every weight the program will materialize is in its binding set, and
// resident_request_bytes() is the same arithmetic acquire() charges -- so the plan is judged once, up front.
//
// Only two figures, not four, because the ledger has one: the KV cache, the activations, the cached programs' staging and
// their transient arenas are all charged allocations on the same pool, so they arrive in `charged`. `weights` is the one
// term that is still in the future. This program's own staging is *not* a third term: it is allocated inside the binding
// loop, after this judgement, so anything read here would be structurally zero (review of #4088).
struct pool_plan_t {
    size_t weights = 0;  // materialized host weights this program is about to copy
    size_t charged = 0;  // everything already on the pool ledger (KV, activations, cached-program staging and arenas)
};

// weights + charged, saturating rather than wrapping.
size_t pool_plan_total(const pool_plan_t & plan);

// engine #4088 review: a warm binding set must not be paid for twice. Growing the host-weight arena is charged to the
// pool as it happens, so `charged` already holds whatever of this set is resident; adding the full set would refuse a
// load that fits. The discount is applied in the only direction that cannot cause a false out-of-memory: give the plan
// the benefit of every resident byte, and refuse only when even that saving is not enough. The per-allocation guard
// still refuses the copy that genuinely cannot be made.
size_t pool_plan_net_weights(size_t weights, size_t resident);

// True when the plan fits |budget|. A zero budget means the device size is unknown, which keeps the unfettered
// behaviour pool_reserve() has, and a zero total is nothing to judge.
bool pool_plan_fits(const pool_plan_t & plan, size_t budget);

// The refusal line: both figures, the shortfall, and which term made it impossible. Names the remedy that fits the term --
// a weight set larger than the budget cannot be fixed by shrinking the batch.
std::string pool_plan_refusal_note(const pool_plan_t & plan, size_t budget);

// True once a device fault has made the device unusable; logs the reason on the first refusal only.
bool device_poisoned(const char * what);

// Record the first fault (access kind and address, as the runtime reported them).
void poison_device(uint32_t access_kind, uint64_t address);

// GGML_HRX_POISON_SELFTEST=1 poisons at the first allocation, so the refusal path is testable without
// faulting the GPU.
void poison_selftest();

}  // namespace ggml::hrx::onebit
