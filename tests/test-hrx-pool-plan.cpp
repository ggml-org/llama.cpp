// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// test-hrx-pool-plan -- engine#4088: the pool is judged against the whole program, not one weight at a time.
//
// The measured failure this replaces: GLM-5.3-Flash-UD-Q2_K_XL is 99.56 GiB of host weights and the open-time budget
// was 90.2 GiB (GTT-bound, a neighbour holding 18.1 GiB), so the run materialized weights for 8.5 s and then refused
// weight 51 of 140 -- a message about one 666 MiB weight when the fact was that 99.56 GiB can never fit 90.2 GiB.
// This test drives the arithmetic of the up-front decision; no device and no HRX runtime are involved.
#include "ggml-hrx/hrx-1bit-safety.h"

#include <cstdint>
#include <cstdio>
#include <string>

namespace {

int failures = 0;
constexpr size_t kGiB = 1ull << 30;

void check(bool ok, const std::string & what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) {
        failures++;
    }
}

bool contains(const std::string & haystack, const char * needle) {
    return haystack.find(needle) != std::string::npos;
}

}  // namespace

int main() {
    using ggml::hrx::onebit::pool_plan_fits;
    using ggml::hrx::onebit::pool_plan_net_weights;
    using ggml::hrx::onebit::pool_plan_refusal_note;
    using ggml::hrx::onebit::pool_plan_t;
    using ggml::hrx::onebit::pool_plan_total;

    // The two terms add up, which is the whole contract. There is no staging term: this program has not allocated its
    // own staging when the plan is judged (review of #4088).
    {
        pool_plan_t plan;
        plan.weights = 99 * kGiB;
        plan.charged = 4 * kGiB;
        check(pool_plan_total(plan) == 103 * kGiB, "weights + charged is the plan total");
    }

    // Exact fit is a fit: the budget is what may be held, not what may be held minus one byte.
    {
        pool_plan_t plan;
        plan.weights = 99 * kGiB;
        plan.charged = 6 * kGiB;
        check(pool_plan_fits(plan, 105 * kGiB), "a plan equal to the budget fits");
        check(!pool_plan_fits(plan, 105 * kGiB - 1), "one byte over the budget does not fit");
    }

    // The measured case: the weight set alone is larger than the budget, so no batch size can save it.
    {
        pool_plan_t plan;
        plan.weights = 99 * kGiB + kGiB / 2;
        plan.charged = 0;
        check(!pool_plan_fits(plan, 90 * kGiB), "99.5 GiB of weights against a 90 GiB budget is refused");
        const std::string note = pool_plan_refusal_note(plan, 90 * kGiB);
        check(contains(note, "host weights"), "the note names the weight term");
        check(contains(note, "99.50 GiB"), "the note carries the weight figure");
        check(contains(note, "90.00 GiB"), "the note carries the budget");
        check(contains(note, "short by 9.50 GiB"), "the note carries the shortfall");
        check(contains(note, "no batch size helps"), "and says the term cannot be batched away");
        check(contains(note, "engine #4088"), "and points at the issue");
        // failure_looks_like_allocation() matches this token, so the graph fails as a RESOURCE failure (llama_decode
        // -2, "out of memory") rather than a compute error (engine #1618).
        check(contains(note, "POOL_EXHAUSTED"), "and carries the pool token the failure classifier keys on");
    }

    // The other shape: the weights fit and the ledger is what tips it over, which is what a busy box produces. That one
    // the note must NOT tell the operator to change quant for.
    {
        pool_plan_t plan;
        plan.weights = 99 * kGiB;
        plan.charged = 7 * kGiB;
        check(!pool_plan_fits(plan, 105 * kGiB), "weights + charged over the budget is refused");
        const std::string note = pool_plan_refusal_note(plan, 105 * kGiB);
        check(contains(note, "already charged"), "the note names the charged term");
        check(contains(note, "-c/-b/-ub"), "and offers the batch lever, since the weights do fit");
        check(contains(note, "-ngl"), "and the offload lever");
        check(!contains(note, "no batch size helps"), "but not the quant lever");
    }

    // engine #4088 review: a warm binding set must not be counted twice. Growing the arena is charged as it happens, so
    // the plan is netted against what is already resident -- and only in the direction that cannot refuse a load that
    // fits, because a false out-of-memory is the worse failure.
    {
        check(pool_plan_net_weights(60 * kGiB, 25 * kGiB) == 35 * kGiB, "resident bytes come off the weight term");
        check(pool_plan_net_weights(60 * kGiB, 60 * kGiB) == 0, "a fully resident set asks for nothing");
        check(pool_plan_net_weights(60 * kGiB, 90 * kGiB) == 0, "a discount larger than the set floors at zero");
        check(pool_plan_net_weights(0, 0) == 0, "and nothing stays nothing");
        pool_plan_t warm;
        warm.charged = 45 * kGiB;
        warm.weights = pool_plan_net_weights(60 * kGiB, 20 * kGiB);
        check(pool_plan_fits(warm, 90 * kGiB), "a 60 GiB set with 20 GiB of it resident fits 40 + 45 of 90");
        pool_plan_t cold;
        cold.charged = 45 * kGiB;
        cold.weights = 60 * kGiB;
        check(!pool_plan_fits(cold, 90 * kGiB), "the same set counted in full, 60 + 45, is refused");
    }

    // Nothing to judge: an unknown device size keeps the old unfettered behaviour, and a program that materializes
    // nothing (every weight already resident, or all of them on the CPU) is not a refusal.
    {
        pool_plan_t plan;
        plan.weights = 99 * kGiB;
        check(pool_plan_fits(plan, 0), "a zero budget (unknown device size) never refuses");
        pool_plan_t empty;
        check(pool_plan_fits(empty, 1), "an empty plan fits any budget");
        check(pool_plan_total(empty) == 0, "an empty plan totals zero");
    }

    // Saturation: the terms are sums of driver-reported sizes, and a wrapped total that fits is the wrong direction for
    // an admission check.
    {
        pool_plan_t plan;
        plan.weights = SIZE_MAX;
        plan.charged = 1;
        check(pool_plan_total(plan) == SIZE_MAX, "an overflowing total saturates instead of wrapping");
        check(!pool_plan_fits(plan, SIZE_MAX - 1), "and a saturated plan does not fit the largest real budget");
    }

    std::printf("%s\n", failures ? "FAILED" : "all cases ok");
    return failures ? 1 : 0;
}
