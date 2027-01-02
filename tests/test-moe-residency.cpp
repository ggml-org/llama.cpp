// regression test for the page rounding of moe-residency expert slices
// unaligned expert addresses broke madvise(MADV_DONTNEED) with EINVAL before

#include "llama-moe-residency.h"

#include <cstdint>
#include <cstdio>

using llama_moe_residency_detail::page_in_start;
using llama_moe_residency_detail::page_in_last;
using llama_moe_residency_detail::page_out_start;
using llama_moe_residency_detail::page_out_last;

static int n_fail = 0;

static void check(const char * name, uintptr_t got, uintptr_t want) {
    if (got != want) {
        printf("FAIL %s: got 0x%lx want 0x%lx\n", name, (unsigned long) got, (unsigned long) want);
        n_fail++;
    }
}

int main() {
    const uintptr_t page = 4096;

    // exactly aligned slice: the whole range is used
    check("in aligned",     page_in_start(0x2000, page), 0x2000);
    check("in aligned 2",   page_in_last(0x2000, 0x3000, page), 0x5000);

    // unaligned slice with one full page in the middle: only the full page is used
    check("in unaligned",   page_in_start(0x1800, page), 0x2000);
    check("in unaligned 2", page_in_last(0x1800, 0x2000, page), 0x3000);

    // sub-page slice: the inward range is empty (last <= start), madvise must be skipped
    check("in subpage",     page_in_start(0x1001, page), 0x2000);
    check("in subpage 2",   page_in_last(0x1001, 0x100, page), 0x1000);

    // outward rounding counts every page the slice touches for mincore
    check("out unaligned",   page_out_start(0x1800, page), 0x1000);
    check("out unaligned 2", page_out_last(0x1800, 0x1000, page), 0x3000);

    if (n_fail == 0) {
        printf("All checks passed\n");
    }
    return n_fail == 0 ? 0 : 1;
}
