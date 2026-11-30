// tests for the tensor name helpers in llama-arch.h
#include "../src/llama-arch.h"

#include <cstdio>
#include <string>
#include <vector>

int main() {
    int n_fail = 0;

    auto check = [&](const std::string & name, bool ok, llm_tensor tensor = LLM_TENSOR_TOKEN_EMBD, int bid = -1) {
        llm_tensor tid = LLM_TENSOR_TOKEN_EMBD;
        int      id    = -2;
        const bool res = llm_tensor_from_name(name, tid, id);
        if (res != ok || (ok && (tid != tensor || id != bid))) {
            fprintf(stderr, "FAIL: llm_tensor_from_name('%s') = %d (tid %d, bid %d), expected %d (tid %d, bid %d)\n",
                    name.c_str(), res, (int) tid, id, ok, ok ? (int) tensor : -1, bid);
            n_fail++;
        }
    };

    check("blk.0.attn_q",     true, LLM_TENSOR_ATTN_Q,     0);
    check("blk.37.ffn_down",  true, LLM_TENSOR_FFN_DOWN,  37);
    check("blk.12.attn_qkv",  true, LLM_TENSOR_ATTN_QKV,  12);
    check("blk.3.ssm_alpha",  true, LLM_TENSOR_SSM_ALPHA,  3);
    check("output",           true, LLM_TENSOR_OUTPUT);
    check("token_embd",       true, LLM_TENSOR_TOKEN_EMBD);

    // the base name has no suffix, and the block index is 1 to 9 digits followed by a dot
    check("blk.5.attn_q.weight",    false);
    check("blk..attn_q",            false);
    check("blk.5.attn_q.x",         false);
    check("blk.12345678901.attn_q", false);
    check("blk.5attn_q",            false);
    check("blk.5",                  false);
    check("attn_q",                 false);
    check("",                       false);

    // round trip through LLM_TN_IMPL::str()
    for (llm_tensor tid : { LLM_TENSOR_ATTN_K, LLM_TENSOR_FFN_UP, LLM_TENSOR_FFN_DOWN_EXPS, LLM_TENSOR_SSM_BETA }) {
        check(LLM_TN(LLM_ARCH_QWEN35)(tid, 7), true, tid, 7);
    }

    if (n_fail == 0) {
        printf("%s : OK\n", __func__);
    }
    return n_fail == 0 ? 0 : 1;
}
