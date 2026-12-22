#include "../src/llama-batch.h"
#include "../src/llama-adapter.h"
#include "solospec.h"
#include "speculative.h"

#include <climits>
#include <stdexcept>

static void check(bool result) {
    if (!result) {
        throw std::runtime_error("SoloSpec regression");
    }
}

int main() {
    llama_adapter_lora adapter(nullptr);
    check(common_solospec_mask(&adapter, 1, 3) == 1);
    adapter.gguf_kv["solospec.mask_token_id"] = "0";
    check(common_solospec_mask(&adapter, 1, 3) == 0);
    adapter.gguf_kv["adapter.solospec.mask_token_id"] = "2";
    check(common_solospec_mask(&adapter, LLAMA_TOKEN_NULL, 3) == 2);
    for (const char * invalid : {"", "-1", "3", "1x", "2147483648", "000000000000000000000000000000001"}) {
        adapter.gguf_kv["adapter.solospec.mask_token_id"] = invalid;
        bool rejected = false;
        try {
            common_solospec_mask(&adapter, 1, 3);
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected);
    }

    const float logits[] = { 2, 3, 2 };
    check(common_solospec_pick(logits, 3, 0) == 1);
    check(common_solospec_pick(logits, 3, 1) == 0);
    check(common_solospec_pick(logits, 3, 2) == 1);

    for (int d : { INT_MIN, -1, 0, 65536, INT_MAX }) {
        check(!llama_solo_layout::valid(d));
    }
    for (int d = 1; d <= 16; ++d) {
        llama_solo_layout draft{d, nullptr, true};
        check(draft.rows() == d+1);
        for (int i = 0; i <= d; ++i) {
            check(draft.logical(i) == i && draft.visible(i, d, 0));
            check(!draft.visible(i, i-2048, 2048));
        }
        llama_solo_layout layout{d, nullptr};
        check(layout.valid(d));
        check(layout.rows() == 3*d+2);
        for (int q = 0; q < layout.rows(); ++q) {
            const int pos = q <= d ? q : q-d;
            check(layout.logical(q) == pos);
            for (int k = -2050; k < layout.rows(); ++k) {
                const bool allowed = q > d || k <= q;
                check(layout.visible(q, k, 0) == allowed);
                check(layout.visible(q, k, 2048) == (allowed && (k > d ? k-d : k) > pos-2048));
            }
        }
        // Every possible accepted length must leave d usable draft logits.
        for (int a = 0; a <= d; ++a) {
            check(d+2+a > d && d+2+a+d-1 < layout.rows());
        }
    }
    common_params_speculative p;
    p.draft.mparams.path = "draft.gguf";
    check(p.has_dft());
    p.types = common_speculative_types_from_names({"solospec"});
    check(!p.has_dft());
    p.draft.n_max = 12;
    check(p.solo_rows() == 38);
    p.solo_two_pass = true;
    check(p.solo_rows() == 13);
    p.draft.n_max = INT_MAX;
    check(p.solo_rows() == 0);
    p.draft.n_max = 5;
    check(p.use_solo() && common_speculative_n_max(&p) == 5);
    check(common_speculative_type_to_str(p.types.back()) == "solospec");
    for (int n : { 1, 2 }) {
        bool rejected = false;
        try {
            common_speculative_free(common_speculative_init(p, n));
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        check(rejected);
    }
}
