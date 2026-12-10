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

#include "hrx-1bit-safety.h"
#include "runtime/host-memory-available.h"   // MemAvailable for the live check's host term (engine #1502)

#include "ggml-impl.h"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <mutex>
#include <cinttypes>
#include <cstdio>
#include <cstdint>
#include <cstdlib>

namespace ggml::hrx::onebit {

namespace {

std::atomic<size_t>   g_pool_allocated{ 0 };
std::atomic<bool>     g_device_poisoned{ false };
std::atomic<uint64_t> g_fault_address{ 0 };
std::atomic<uint32_t> g_fault_kind{ 0 };

constexpr size_t kMiB = 1024 * 1024;

bool read_counter(const char * path, unsigned long long & value) {
    FILE * file = std::fopen(path, "r");
    if (file == nullptr) {
        return false;
    }
    const bool ok = std::fscanf(file, "%llu", &value) == 1;
    std::fclose(file);
    return ok;
}

}  // namespace

size_t pool_reserve_bytes(size_t gtt_total) {
    // The reserve is what the ceiling keeps free for the driver and for kernel/transient spikes. #680 measured a
    // gfxhub page fault and a MODE2 reset at GTT 106.5 GiB of 120, i.e. 13.5 GiB of headroom was not enough once
    // the runtime's own allocations landed; 16 GiB leaves 104 GiB as the ceiling, 2.5 GiB under the fault point.
    //
    // engine#2986: that figure is a CAP now, not a constant. Applied flat it left a 16 GB machine (about 8 GiB of GTT)
    // and a 32 GB one (about 16 GiB) at a ceiling of zero, so this refused the device at registration for every model --
    // the range the owner's direction is in.
    //
    // A QUARTER of the pool, capped at the measured 16 GiB -- the same number the engine's planner landed on
    // (1bit-MONSTER/engine#2995), because the two are a pair: the planner refuses a load the backstop would allow, or the
    // reverse, if they disagree. The cap takes over from 64 GiB upward, so this box's 120 GiB keeps the ceiling #680
    // measured (104 GiB) bit for bit and only the pools that were at zero change. The explicit knob still wins, and an
    // unknown total keeps the flat value: a caller that cannot measure GTT must not get a smaller reserve than the one
    // that was measured to be safe.
    constexpr size_t kDefaultReserveMiB = 16384;
    constexpr size_t kReservePermille   = 250;
    const char *     env                = std::getenv("GGML_HRX_GTT_RESERVE_MB");
    // engine#2986 follow-up: only a whole, non-negative number of MiB is an override. std::atoll read an empty or mistyped
    // value ("", "abc") as 0, so GGML_HRX_GTT_RESERVE_MB= removed the reserve outright -- failing open, the direction
    // a guardrail must not fail. Anything else is ignored and the default stands. Whitespace around the number is
    // accepted on both ends ("512\n" from a file or a shell substitution is 512), so the knob never half-works.
    // The bound, 2^43 MiB, keeps the MiB-to-bytes product inside 64 bits. The engine's app/mem_admit.h parses it with
    // the same rule and the same bound, written the same way.
    if (env != nullptr) {
        constexpr long long kMaxOverrideMiB = 1LL << 43;
        char *              end             = nullptr;
        const long long     mb              = std::strtoll(env, &end, 10);
        const bool          digits          = end != env;
        while (digits && std::isspace(static_cast<unsigned char>(*end))) {
            ++end;
        }
        if (digits && *end == '\0' && mb >= 0 && mb <= kMaxOverrideMiB) {
            return static_cast<size_t>(mb) * kMiB;
        }
    }
    const size_t flat = kDefaultReserveMiB * kMiB;
    if (gtt_total == 0) {
        return flat;
    }
    const size_t scaled = gtt_total / 1000 * kReservePermille + gtt_total % 1000 * kReservePermille / 1000;
    return scaled < flat ? scaled : flat;
}

bool gtt_counters(size_t & total, size_t & used) {
    // Two reads of the driver's own counters. Cards are probed in order because the render node is not fixed across
    // installs; the first card that answers wins, and a box with no amdgpu simply has no guardrail input.
    for (int card = 0; card < 8; ++card) {
        char total_path[128];
        char used_path[128];
        std::snprintf(total_path, sizeof(total_path), "/sys/class/drm/card%d/device/mem_info_gtt_total", card);
        std::snprintf(used_path, sizeof(used_path), "/sys/class/drm/card%d/device/mem_info_gtt_used", card);
        unsigned long long total_bytes = 0;
        unsigned long long used_bytes  = 0;
        if (read_counter(total_path, total_bytes) && read_counter(used_path, used_bytes)) {
            total = static_cast<size_t>(total_bytes);
            used  = static_cast<size_t>(used_bytes);
            return true;
        }
    }
    return false;
}

size_t pool_host_term(size_t raw, bool readable) {
    return readable ? raw : kHostUnknown;
}

size_t pool_host_term_read(bool (*reader)(size_t &), size_t & raw) {
    raw = 0;
    // A full expression of its own: the read is complete before `raw` is looked at (see the header).
    const bool readable = reader != nullptr && reader(raw);
    if (!readable) {
        raw = 0;  // a reader that failed may have written to its out parameter; that is not a reading
    }
    return pool_host_term(raw, readable);
}

bool pool_budget_is_fixed_limit() {
    const char * env = std::getenv("GGML_HRX_POOL_LIMIT_MB");
    return env != nullptr && std::atoll(env) > 0;
}

pool_budget_terms_t pool_budget_terms(size_t memory_total, size_t memory_free, size_t memory_available) {
    pool_budget_terms_t t;
    const char * env = std::getenv("GGML_HRX_POOL_LIMIT_MB");
    if (env != nullptr) {
        const long long mb = std::atoll(env);
        if (mb > 0) {
            // An operator-set limit is the budget outright, not a min() of terms; keeping it distinguishable is what
            // pool_budget_is_fixed_limit() reports so a caller can word the line correctly (llama.cpp #255).
            t.host_available = memory_available;
            t.gtt_term       = static_cast<size_t>(mb) * kMiB;
            t.budget         = t.gtt_term;
            return t;
        }
    }
    if (memory_total == 0) {
        return t;  // unknown device size: keep the unfettered behaviour
    }
    const size_t reserve = pool_reserve_bytes(memory_total);
    const size_t ceiling = memory_total > reserve ? memory_total - reserve : 0;
    const size_t in_use  = memory_total > memory_free ? memory_total - memory_free : 0;
    t.gtt_term       = ceiling > in_use ? ceiling - in_use : 0;
    t.host_available = memory_available;
    // engine #1502: on an APU the GTT counter is not the allocator's ceiling, so the budget is the smaller of the two terms -
    // the same model the engine's own admission check has always used (app/mem_admit.h).
    if (memory_available != kHostUnknown && memory_available < t.gtt_term) {
        t.budget     = memory_available;
        t.host_bound = true;
    } else {
        t.budget = t.gtt_term;
    }
    return t;
}

// engine #2069 (llama.cpp #259's review): the refusal has to name the term that bound it. `budget == 0` is reached two ways
// that look identical and have opposite remedies -- the GTT ceiling leaving nothing under the reserve, or the host figure
// being the smaller term (a measured zero refuses by design since #1942/#259, and a tiny MemAvailable does the same). The
// numbers printed are the ones the decision used, not the ones that happen to be nearby.
std::string pool_refusal_note(const pool_budget_terms_t & terms, size_t memory_total, size_t memory_free,
                              const char * device_name) {
    char line[512];
    const double gib = 1024.0 * 1024.0 * 1024.0;
    if (terms.host_bound) {
        // The host term was the smaller one and it is what made the budget zero.
        std::snprintf(line, sizeof line,
                      "ggml_hrx: %s: refusing to use the device: the HOST term bound the pool - host MemAvailable %.1f GiB "
                      "against a GTT term of %.1f GiB (GTT total %.1f GiB with %.1f GiB free). This is not the GTT ceiling: "
                      "freeing GTT will not help while host memory is the smaller term%s (engine #1502, #2069)",
                      device_name != nullptr ? device_name : "HRX", terms.host_available / gib, terms.gtt_term / gib,
                      memory_total / gib, memory_free / gib,
                      terms.host_available == 0 ? " -- a measured zero refuses by design, so check that /proc/meminfo is readable (#1942)"
                                                : "");
        return std::string(line);
    }
    const size_t reserve = pool_reserve_bytes(memory_total);
    std::snprintf(line, sizeof line,
                  "ggml_hrx: %s: refusing to use the device: GTT total %.1f GiB with %.1f GiB free leaves nothing under the "
                  "%.1f GiB ceiling (reserve GGML_HRX_GTT_RESERVE_MB, override GGML_HRX_POOL_LIMIT_MB); free GTT or lower the "
                  "reserve (engine #680)",
                  device_name != nullptr ? device_name : "HRX", memory_total / gib, memory_free / gib,
                  (memory_total > reserve ? memory_total - reserve : 0) / gib);
    return std::string(line);
}

size_t pool_budget(size_t memory_total, size_t memory_free, size_t memory_available) {
    return pool_budget_terms(memory_total, memory_free, memory_available).budget;
}

// engine #1417: the budget above is a snapshot taken at device open, and the ledger is per-process, so another process
// growing its model after we opened is invisible to it - the check passes and the allocation reaches a device that is at its
// ceiling, where it fails inside the allocator instead of at admission. A live consult of the driver's own counters closes
// that window, and it is ON BY DEFAULT (engine #1417's report was a 74.8 GiB reading at device open against ~90 GiB when the
// allocation happened; no fixed threshold on those numbers can separate the two).
//
// The trade the old default made is now the operator's opt-OUT rather than opt-in: admission depends on what other processes
// are doing, so a launch that fits an idle box can be refused on a busy one. GGML_HRX_POOL_LIVE_CHECK=0 restores the
// open-time snapshot exactly.
//
// GGML_HRX_POOL_LIVE_MARGIN_MB leaves headroom for growth that happens between the cached counters and the allocation
// (default 256 MiB - irrelevant on a quiet box's 120 GiB pool, enough to absorb the cache window and the rounding in the
// driver's counters).
static bool pool_live_check_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_HRX_POOL_LIVE_CHECK");
        if (env == nullptr || env[0] == '\0') {
            return true;
        }
        // Fail safe: only an explicit 0/false/no turns the guard off. std::atoi would read "true", "yes" or a typo as 0 and
        // silently remove the check, which is the wrong direction for a guardrail.
        const char c = static_cast<char>(std::tolower(static_cast<unsigned char>(env[0])));
        return !(c == '0' || c == 'f' || c == 'n');
    }();
    return enabled;
}

// Two sysfs reads per allocation is fine for a model load and wasteful in a long run, so the live reading is cached for a
// short window: the guardrail only has to be right about the box, not to the millisecond, and a stale-by-50 ms figure can only
// under-refuse by that window's worth of growth.
static bool pool_live_counters(size_t & total, size_t & used) {
    static std::mutex      mutex;
    static size_t          cached_total = 0;
    static size_t          cached_used  = 0;
    static std::chrono::steady_clock::time_point cached_at{};
    static bool            valid        = false;

    std::lock_guard<std::mutex> lock(mutex);
    const auto                  now = std::chrono::steady_clock::now();
    if (!valid || now - cached_at >= std::chrono::milliseconds(50)) {
        size_t t = 0;
        size_t u = 0;
        if (!gtt_counters(t, u)) {
            valid = false;
            return false;
        }
        cached_total = t;
        cached_used  = u;
        cached_at    = now;
        valid        = true;
    }
    total = cached_total;
    used  = cached_used;
    return true;
}

static size_t pool_live_margin_bytes() {
    static const size_t margin = [] {
        const char * env = std::getenv("GGML_HRX_POOL_LIVE_MARGIN_MB");
        if (env == nullptr || env[0] == '\0') {
            return static_cast<size_t>(256) * kMiB;
        }
        const long long mb = std::atoll(env);
        return mb > 0 ? static_cast<size_t>(mb) * 1024u * 1024u : static_cast<size_t>(0);
    }();
    return margin;
}

size_t pool_budget_after_refusal(size_t budget, size_t size) {
    if (budget == 0) {
        return 0;  // unknown device size: keep the unfettered behaviour
    }
    // Evidence-bounded, not deficit-estimated: the one thing this refusal proves is that *this size* did not fit, so the
    // largest size still admissible is size-1. Subtracting the whole refused size would compound across retries - four
    // failures of 5 GiB against a 20 GiB budget would wedge the process at 0 - while proving no more than size-1 does.
    const size_t next = std::min(budget, size > 0 ? size - 1 : 0);
    GGML_LOG_WARN("%s: the allocator refused %.1f MiB that the guardrail had admitted (budget %.1f MiB); the budget is now "
                  "%.1f MiB, so the next launch of that size is refused at admission instead of failing at model load "
                  "(engine #1502; a later observation of a larger free pool lifts it)\n",
                  __func__, size / (double) kMiB, budget / (double) kMiB, next / (double) kMiB);
    return next;
}

size_t pool_allocated() {
    return g_pool_allocated.load();
}

pool_budget_state_t pool_budget_note_refusal(pool_budget_state_t state, size_t size, size_t free_now) {
    state.budget   = pool_budget_after_refusal(state.budget, size);
    state.cap      = state.budget;
    state.cap_free = free_now;
    return state;
}

pool_budget_state_t pool_budget_observe(size_t memory_total, size_t free_bytes, size_t allocated, pool_budget_state_t state,
                                        size_t memory_available) {
    if (state.cap == 0) {
        return state;  // no cap in force: the registration-time budget stands
    }
    if (free_bytes > state.cap_free) {
        // The pool has grown past the figure the refusal saw, so the cap's evidence no longer holds: a transient refusal must not
        // become a permanent ceiling (engine #1502 review). Recompute from the current figures and drop the cap.
        const size_t uncapped = pool_budget(memory_total, free_bytes + allocated, memory_available);
        GGML_LOG_INFO("%s: the pool grew from %.1f MiB to %.1f MiB free since the last refusal; lifting the %.1f MiB cap to "
                      "%.1f MiB\n",
                      __func__, state.cap_free / (double) kMiB, free_bytes / (double) kMiB, state.cap / (double) kMiB,
                      uncapped / (double) kMiB);
        state.budget   = uncapped;
        state.cap      = 0;
        state.cap_free = 0;
        return state;
    }
    // The pool is no larger than it was at the refusal: keep the cap AND its evidence, and bound only this call's budget by it.
    // Clearing it here would freeze the low reading for the rest of the process (engine #1502 review).
    const size_t capped = pool_budget(memory_total, free_bytes + allocated, memory_available);
    state.budget = state.cap < capped ? state.cap : capped;
    return state;
}

// Does |size| fit the live pool with |margin| of headroom? Pure, so the test drives it: the numbers come from the driver's
// counters, and the arithmetic that matters is the underflow guard (|used| can exceed |total| transiently) and the margin
// saturation (|margin| is an operator input and may be absurd).
bool pool_live_fits(size_t size, size_t total, size_t used, size_t margin, size_t memory_available) {
    size_t live_free = used >= total ? 0 : total - used;
    // engine #1502: the GTT counter alone over-promises on this APU, because the pool allocation is served from host RAM.
    // Without this term the live check admits a request the open-time budget would have refused -- the reported shape was
    // a 15.35 GiB request, a GTT counter showing room, and ~15 GiB of host memory available.
    if (memory_available != kHostUnknown && memory_available < live_free) {
        live_free = memory_available;
    }
    const size_t wanted = size + (margin > SIZE_MAX - size ? SIZE_MAX - size : margin);
    return wanted <= live_free;
}

bool pool_reserve(size_t budget, size_t size, const char * what) {
    const size_t used = g_pool_allocated.load();
    if (pool_live_check_enabled()) {
        size_t total = 0;
        size_t in_use = 0;
        if (pool_live_counters(total, in_use)) {
            const size_t margin = pool_live_margin_bytes();
            size_t       host_raw     = 0;
            const size_t host_available = pool_host_term_read(host_memory_available_bytes, host_raw);
            if (!pool_live_fits(size, total, in_use, margin, host_available)) {
                const size_t live_free = in_use >= total ? 0 : total - in_use;
                GGML_LOG_ERROR("%s: HRX pool limit: %s of %.1f MiB does not fit the live device budget "
                               "(%.1f MiB free - %.1f MiB margin of %.1f MiB); this is the live check, on by default since "
                               "engine #1417 - set GGML_HRX_POOL_LIVE_CHECK=0 to use the open-time snapshot instead\n",
                               __func__, what, size / (double) kMiB, live_free / (double) kMiB, margin / (double) kMiB,
                               total / (double) kMiB);
                return false;
            }
        }
    }
    if (budget == 0) {
        return true;  // unknown device size: keep the unfettered behaviour
    }
    if (size > budget || used > budget - size) {
        GGML_LOG_ERROR("%s: HRX pool limit: %s of %.1f MiB does not fit (%.1f MiB of %.1f MiB already in use); "
                       "set GGML_HRX_POOL_LIMIT_MB to change the budget\n",
                       __func__, what, size / (double) kMiB, used / (double) kMiB, budget / (double) kMiB);
        return false;
    }
    g_pool_allocated.fetch_add(size);
    return true;
}

void pool_release(size_t size) {
    const size_t used = g_pool_allocated.load();
    g_pool_allocated.store(used > size ? used - size : 0);
}

size_t pool_remaining(size_t budget) {
    const size_t used = g_pool_allocated.load();
    return used >= budget ? 0 : budget - used;
}

size_t pool_plan_total(const pool_plan_t & plan) {
    // Saturate: this figure is a refusal decision, so an absurd plan must read as "cannot fit", never wrap to a small
    // number that fits. The inputs are sums of driver-reported sizes.
    size_t total = plan.weights;
    for (const size_t term : { plan.charged, plan.staging }) {
        total = term > SIZE_MAX - total ? SIZE_MAX : total + term;
    }
    return total;
}

bool pool_plan_fits(const pool_plan_t & plan, size_t budget) {
    if (budget == 0) {
        return true;  // unknown device size: the unfettered behaviour pool_reserve() keeps
    }
    return pool_plan_total(plan) <= budget;
}

std::string pool_plan_refusal_note(const pool_plan_t & plan, size_t budget) {
    const size_t total     = pool_plan_total(plan);
    const size_t shortfall = total > budget ? total - budget : 0;
    const double gib       = 1024.0 * 1024.0 * 1024.0;
    char line[768];
    if (plan.weights > budget) {
        // The term that cannot be fixed by batching: no -c/-b/-ub value shrinks the weights.
        std::snprintf(line, sizeof line,
                      "ggml_hrx: POOL_EXHAUSTED: the pool cannot hold this model: %.2f GiB of host weights plus %.2f GiB already charged "
                      "(KV, activations, cached programs) is %.2f GiB against a %.2f GiB pool budget, short by %.2f GiB. "
                      "The weight set alone exceeds the budget, so no batch size helps: use a smaller quant or a lower "
                      "-ngl, free the box (GTT and host memory both enter the budget), or raise it with "
                      "GGML_HRX_POOL_LIMIT_MB (engine #4088)",
                      plan.weights / gib, plan.charged / gib, total / gib, budget / gib, shortfall / gib);
        return std::string(line);
    }
    std::snprintf(line, sizeof line,
                  "ggml_hrx: POOL_EXHAUSTED: the pool cannot hold this program: %.2f GiB of host weights plus %.2f GiB already charged "
                  "(KV, activations, cached programs) plus %.2f GiB of staging is %.2f GiB against a %.2f GiB pool "
                  "budget, short by %.2f GiB. A smaller -c/-b/-ub lowers the staging term, a lower -ngl the weight term, "
                  "and freeing the box or GGML_HRX_POOL_LIMIT_MB raises the budget (engine #4088)",
                  plan.weights / gib, plan.charged / gib, plan.staging / gib, total / gib, budget / gib, shortfall / gib);
    return std::string(line);
}

void poison_device(uint32_t access_kind, uint64_t address) {
    g_fault_kind.store(access_kind);
    g_fault_address.store(address);
    g_device_poisoned.store(true);
}

bool device_poisoned(const char * what) {
    if (!g_device_poisoned.load(std::memory_order_relaxed)) {
        return false;
    }
    static std::atomic<bool> reported{ false };
    if (!reported.exchange(true)) {
        GGML_LOG_ERROR("%s: HRX device unusable after a fault (access kind %u, address 0x%016" PRIx64
                       "): refusing further work. Restart the process to recover.\n",
                       what, g_fault_kind.load(), g_fault_address.load());
    }
    return true;
}

void poison_selftest() {
    const char * env = std::getenv("GGML_HRX_POISON_SELFTEST");
    if (env != nullptr && std::atoi(env) != 0) {
        poison_device(7, 0xDEADBEE0ull);
    }
}

}  // namespace ggml::hrx::onebit
