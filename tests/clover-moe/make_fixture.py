#!/usr/bin/env python3
"""Write a tiny clover_moe GGUF so the arch can be loaded and run on a CPU box.

The real checkpoint is 35B-A3B; every dimension here is shrunk and the weights
are zeros, so the output is meaningless - it only has to load, build the graph
and decode. The tokenizer is borrowed from models/ggml-vocab-llama-bpe.gguf,
which already ships in the repo, so no download is needed.

What is kept at full structural fidelity: clover is a hybrid, so layer 3 is the
full-attention layer (q/k/v + qk-norm, RoPE, kv cache) and layers 0-2 are
gated-delta-net linear attention (qkv + gate + conv1d + dt/a/beta/alpha + norm
+ out, recurrent state), and every layer is MoE with shared experts on top.
`n_ff_exp` is given per layer, which the loader reads as an array, and
full_attention_interval is left out so the loader takes the explicit
recurrent-layers array instead.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402

ARCH = "clover_moe"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/clover-moe-fixture/tiny.gguf")
VOCAB = Path(__file__).resolve().parents[2] / "models/ggml-vocab-llama-bpe.gguf"

# dims
n_embd, n_layer = 64, 4
n_ff, n_ff_exp, n_ff_shexp = 128, 64, 96
n_head, n_head_kv, head_dim = 2, 1, 32
n_expert, n_expert_shared = 4, 1
# linear-attention half: state 32, 2 k heads, 4 v heads -> inner = 32*4 = 128
d_state, n_group, dt_rank, d_conv = head_dim, 2, 4, 4
# clover: (il+1) % interval == 0 is a full-attention layer
full_attn_interval = 4
is_recr = [(i + 1) % full_attn_interval != 0 for i in range(n_layer)]

key_dim   = d_state * n_group            # 64
value_dim = d_state * dt_rank            # 128 = ssm_inner_size
conv_dim  = key_dim * 2 + value_dim      # 256

OUT.parent.mkdir(parents=True, exist_ok=True)

# the tokenizer, copied verbatim
r = gguf.GGUFReader(str(VOCAB))
tokens = [str(t) for t in r.fields["tokenizer.ggml.tokens"].contents()]
types = [int(t) for t in r.fields["tokenizer.ggml.token_type"].contents()]
n_vocab = len(tokens)
print(f"tokenizer: {n_vocab} tokens from {VOCAB.name}")

w = gguf.GGUFWriter(str(OUT), arch=ARCH)
w.add_name("clover_moe tiny fixture")
w.add_tokenizer_model(str(r.fields["tokenizer.ggml.model"].contents()))
w.add_token_list(tokens)
w.add_token_types(types)
for key, attr in (("tokenizer.ggml.bos_token_id", "add_bos_token_id"),
                  ("tokenizer.ggml.eos_token_id", "add_eos_token_id"),
                  ("tokenizer.ggml.padding_token_id", "add_pad_token_id")):
    if key in r.fields:
        getattr(w, attr)(int(r.fields[key][0]))
if "tokenizer.ggml.merges" in r.fields:
    w.add_token_merges([str(m) for m in r.fields["tokenizer.ggml.merges"].contents()])

# hparams
w.add_context_length(512)
w.add_embedding_length(n_embd)
w.add_block_count(n_layer)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head_kv)
w.add_key_length(head_dim)
w.add_value_length(head_dim)
w.add_rope_dimension_count(head_dim)
w.add_rope_freq_base(10000.0)
w.add_layer_norm_rms_eps(1e-5)
w.add_vocab_size(n_vocab)
w.add_expert_count(n_expert)
w.add_expert_used_count(2)   # loader asserts n_expert_used_max > 0
w.add_expert_feed_forward_length([n_ff_exp] * n_layer)
w.add_expert_shared_count(n_expert_shared)
w.add_expert_shared_feed_forward_length(n_ff_shexp)
w.add_ssm_conv_kernel(d_conv)
w.add_ssm_inner_size(value_dim)
w.add_ssm_state_size(d_state)
w.add_ssm_time_step_rank(dt_rank)
w.add_ssm_group_count(n_group)
w.add_recurrent_layers(is_recr)

# tensors: ggml ne order, so the numpy shape is reversed
def add(name, *ne):
    w.add_tensor(name, np.zeros(tuple(reversed(ne)), dtype=np.float32))

add("token_embd.weight", n_embd, n_vocab)
add("output_norm.weight", n_embd)
add("output.weight", n_embd, n_vocab)

for il in range(n_layer):
    p = f"blk.{il}."
    add(p + "attn_norm.weight", n_embd)
    add(p + "post_attention_norm.weight", n_embd)

    if not is_recr[il]:
        add(p + "attn_q.weight", n_embd, n_head * head_dim * 2)  # q is interleaved with its gate
        add(p + "attn_k.weight", n_embd, n_head_kv * head_dim)
        add(p + "attn_v.weight", n_embd, n_head_kv * head_dim)
        add(p + "attn_output.weight", n_head * head_dim, n_embd)
        add(p + "attn_q_norm.weight", head_dim)
        add(p + "attn_k_norm.weight", head_dim)
    else:
        add(p + "attn_qkv.weight", n_embd, key_dim * 2 + value_dim)
        add(p + "attn_gate.weight", n_embd, value_dim)
        add(p + "ssm_conv1d.weight", d_conv, conv_dim)
        add(p + "ssm_dt.bias", dt_rank)
        add(p + "ssm_a", dt_rank)
        add(p + "ssm_beta.weight", n_embd, dt_rank)
        add(p + "ssm_alpha.weight", n_embd, dt_rank)
        add(p + "ssm_norm.weight", d_state)
        add(p + "ssm_out.weight", value_dim, n_embd)

    add(p + "ffn_gate_inp.weight", n_embd, n_expert)
    add(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_expert)
    add(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_expert)
    add(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_expert)
    if n_expert_shared > 0:
        add(p + "ffn_gate_inp_shexp.weight", n_embd)
        add(p + "ffn_gate_shexp.weight", n_embd, n_ff_shexp)
        add(p + "ffn_up_shexp.weight", n_embd, n_ff_shexp)
        add(p + "ffn_down_shexp.weight", n_ff_shexp, n_embd)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{OUT}: {OUT.stat().st_size/1e6:.1f} MB")
