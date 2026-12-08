// #4036: the per-cycle draft width rule.
//
// The MTP draft loop used to always spend n_max slots. With HRX_MTP_ADAPT=1 the width
// for a cycle comes from common_speculative_adaptive_width(): no history keeps the
// ceiling, and a low acceptance rate narrows the draft. Narrowing only truncates the
// draft - the verifier and the accepted tokens are untouched - so a greedy run must emit
// the same tokens either way; this test pins the rule that decides the width.
//
//   ./tests/test-speculative-width
//
// Exit 0 pass, 1 fail.

#include "speculative.h"

#include <cmath>
#include <cstdio>
#include <limits>

static int n_fail = 0;

static void expect(const char * what, int32_t got, int32_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %d, want %d\n", what, (int) got, (int) want);
        n_fail++;
    }
}

int main() {
    const float nan = std::numeric_limits<float>::quiet_NaN();

    // no history yet -> the ceiling, so the very first cycle drafts like today
    expect("unset (-1)",   common_speculative_adaptive_width(-1.0f, 6), 6);
    expect("nan",          common_speculative_adaptive_width(nan,    6), 6);

    // the two ends
    expect("p=1 keeps n_max", common_speculative_adaptive_width(1.0f, 6), 6);
    expect("p=0 drafts 1",    common_speculative_adaptive_width(0.0f, 6), 1);
    expect("p=0.5 halves",    common_speculative_adaptive_width(0.5f, 6), 3);

    // never outside [1, n_max], never above the ceiling even for a wild rate
    for (int32_t n_max = 1; n_max <= 8; ++n_max) {
        for (int k = 0; k <= 20; ++k) {
            const float p = (float) k / 20.0f;
            const int32_t w = common_speculative_adaptive_width(p, n_max);
            if (w < 1 || w > n_max) {
                fprintf(stderr, "FAIL range p=%f n_max=%d: got %d\n", (double) p, (int) n_max, (int) w);
                n_fail++;
            }
        }
    }
    expect("p>1 clamps", common_speculative_adaptive_width(3.0f, 6), 6);
    expect("n_max=0",    common_speculative_adaptive_width(0.5f, 0), 1);

    // monotone in p: better acceptance never drafts less
    for (int32_t n_max = 2; n_max <= 8; ++n_max) {
        int32_t prev = 0;
        for (int k = 0; k <= 20; ++k) {
            const int32_t w = common_speculative_adaptive_width((float) k / 20.0f, n_max);
            if (w < prev) {
                fprintf(stderr, "FAIL monotone n_max=%d: %d < %d\n", (int) n_max, (int) w, (int) prev);
                n_fail++;
            }
            prev = w;
        }
    }

    if (n_fail != 0) {
        fprintf(stderr, "%d check(s) failed\n", n_fail);
        return 1;
    }
    printf("ok\n");
    return 0;
}
