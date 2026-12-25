#include "common.h"
#include "debug.h"
#include "ggml.h"

#undef NDEBUG
#include <cassert>

static ggml_tensor make_named_tensor(const char * name) {
    ggml_tensor t{};
    ggml_set_name(&t, name);
    return t;
}

int main() {
    ggml_tensor t_attn_norm   = make_named_tensor("attn_norm-0");
    ggml_tensor t_blk_pref    = make_named_tensor("blk.attn_norm-0");
    ggml_tensor t_swiglu      = make_named_tensor("ffn_swiglu-12");
    ggml_tensor t_swiglu_view = make_named_tensor("ffn_swiglu-12 (view)");
    ggml_tensor t_kq          = make_named_tensor("kq-0");
    ggml_tensor t_empty       = make_named_tensor("");

    {
        common_debug_cb_user_data cb_data;
        assert(common_debug_cb_eval(&t_attn_norm, true, &cb_data));
        assert(common_debug_cb_eval(&t_kq,        true, &cb_data));
        assert(common_debug_cb_eval(&t_empty,     true, &cb_data));
    }

    {
        common_params params;
        common_debug_cb_user_data cb_data(params, {});
        assert(params.cb_eval != nullptr);
        assert(params.cb_eval_user_data == &cb_data);
        assert(params.cb_eval(&t_attn_norm, true, params.cb_eval_user_data));
        assert(params.cb_eval(&t_kq,        true, params.cb_eval_user_data));
    }

    {
        common_params params;
        common_debug_cb_user_data cb_data(params, {"attn_norm", "ffn_swiglu-[0-9]+$"});
        assert(params.cb_eval != nullptr);
        assert(params.cb_eval(&t_attn_norm,   true, params.cb_eval_user_data));
        assert(params.cb_eval(&t_swiglu,      true, params.cb_eval_user_data));
        assert(!params.cb_eval(&t_blk_pref,    true, params.cb_eval_user_data));
        assert(!params.cb_eval(&t_swiglu_view, true, params.cb_eval_user_data));
        assert(!params.cb_eval(&t_kq,          true, params.cb_eval_user_data));
        assert(!params.cb_eval(&t_empty,       true, params.cb_eval_user_data));
    }

    return 0;
}
