#!/usr/bin/env python3
"""Write a tiny xing4_0 GGUF so the arch can be loaded and run on a CPU box.

The real checkpoint is 29B-A4B (XingChen-AGI/Xing4.0-29B-A4B-GGUF); every
dimension here is shrunk and the weights are zeros, so the output is
meaningless - it only has to load, build the graph and decode. The tokenizer is
borrowed from models/ggml-vocab-llama-bpe.gguf, which already ships in the repo.

What is kept at full structural fidelity, because the loader asserts it or reads
it as an array:
  * `hyper_connection.count` == 4 - the loader asserts exactly four residual
    streams, which fixes hc_dim = 4*n_embd and hc_mix_dim = (2+4)*4 = 24;
  * the layer split of the real file: two leading dense layers, then MoE with
    one shared expert, then a nextn layer at index n_layer;
  * MLA attention everywhere: a q_lora_rank projection, a kv_lora_rank + rope
    cache row, and split k_b/v_b tensors up-projected per head.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402

ARCH = "xing4_0"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/xing4-fixture/tiny.gguf")
VOCAB = Path(__file__).resolve().parents[2] / "models/ggml-vocab-llama-bpe.gguf"

# dims, shrunk from the real 3584/32-head/41-block file
n_embd, n_layer = 128, 4
n_layer_dense_lead, n_layer_nextn = 2, 1
n_head, head_dim_rope = 2, 16
n_lora_q, n_lora_kv = 96, 64
head_dim_mla_k, head_dim_mla_v = 32, 16          # nope 16 + rope 16, value 16
n_ff = 64
n_ff_exp, n_expert, n_expert_shared = 32, 4, 1
n_hc = 4                                          # loader asserts this
hc_dim, hc_mix_dim = n_hc * n_embd, (2 + n_hc) * n_hc

key_length_mla = head_dim_mla_k
value_length_mla = head_dim_mla_v
n_embd_head_qk_nope = key_length_mla - head_dim_rope
key_length = n_lora_kv + head_dim_rope            # the cache row: latent + rope
value_length = n_lora_kv

OUT.parent.mkdir(parents=True, exist_ok=True)

r = gguf.GGUFReader(str(VOCAB))
tokens = [str(t) for t in r.fields["tokenizer.ggml.tokens"].contents()]
types = [int(t) for t in r.fields["tokenizer.ggml.token_type"].contents()]
scores = [float(s) for s in r.fields["tokenizer.ggml.scores"].contents()] if "tokenizer.ggml.scores" in r.fields else None
# six tensors are vocab-sized, so keep a truncated vocab: enough for the
# tokenizer to work on ASCII, 30x smaller than the real 128k list
VOCAB_KEEP = 8192
tokens, types = tokens[:VOCAB_KEEP], types[:VOCAB_KEEP]
scores = scores[:VOCAB_KEEP] if scores is not None else None
n_vocab = len(tokens)
print(f"tokenizer: {n_vocab} tokens from {VOCAB.name}")

w = gguf.GGUFWriter(str(OUT), arch=ARCH)
w.add_name("xing4_0 tiny fixture")
w.add_tokenizer_model(str(r.fields["tokenizer.ggml.model"].contents()))
w.add_token_list(tokens)
w.add_token_types(types)
if scores is not None:
    w.add_token_scores(scores)
if "tokenizer.ggml.merges" in r.fields:
    w.add_token_merges([str(m) for m in r.fields["tokenizer.ggml.merges"].contents()])
for key, attr in (("tokenizer.ggml.bos_token_id", "add_bos_token_id"),
                  ("tokenizer.ggml.eos_token_id", "add_eos_token_id"),
                  ("tokenizer.ggml.padding_token_id", "add_pad_token_id")):
    if key in r.fields:
        getattr(w, attr)(int(r.fields[key].contents()))

w.add_context_length(256)
w.add_embedding_length(n_embd)
# block_count INCLUDES the nextn block, as in the real file (41 = 40 + 1)
w.add_block_count(n_layer + n_layer_nextn)
w.add_feed_forward_length(n_ff)
w.add_leading_dense_block_count(n_layer_dense_lead)
w.add_head_count(n_head)
w.add_head_count_kv(1)
w.add_layer_norm_rms_eps(1e-6)
w.add_rope_dimension_count(head_dim_rope)
w.add_rope_freq_base(10000.0)

# MLA: latent caches, per-head up-projection widths
w.add_key_length(key_length)
w.add_value_length(value_length)
w.add_key_length_mla(key_length_mla)
w.add_value_length_mla(value_length_mla)
w.add_kv_lora_rank(n_lora_kv)
w.add_q_lora_rank(n_lora_q)

# MoE: 4 experts, 2 used, one shared
w.add_expert_count(n_expert)
w.add_expert_used_count(2)
w.add_expert_shared_count(n_expert_shared)
w.add_expert_feed_forward_length(n_ff_exp)
w.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
w.add_expert_weights_norm(True)
w.add_expert_weights_scale(2.0)
w.add_expert_group_count(1)
w.add_expert_group_used_count(1)

# manifold-constrained hyper-connections
w.add_hyper_connection_count(n_hc)
w.add_hyper_connection_sinkhorn_iterations(20)
w.add_hyper_connection_epsilon(1e-6)

w.add_nextn_predict_layers(n_layer_nextn)


def add(name: str, *ne: int) -> None:
    # gguf-py wants the numpy shape, i.e. the ggml dims reversed
    w.add_tensor(name, np.zeros(tuple(reversed(ne)), dtype=np.float32))


add("token_embd.weight", n_embd, n_vocab)
add("output_norm.weight", n_embd)
add("output.weight", n_embd, n_vocab)

for i in range(n_layer + n_layer_nextn):
    p = f"blk.{i}."
    add(p + "attn_norm.weight", n_embd)
    add(p + "attn_q_a_norm.weight", n_lora_q)
    add(p + "attn_kv_a_norm.weight", n_lora_kv)
    add(p + "attn_q_a.weight", n_embd, n_lora_q)
    add(p + "attn_q_b.weight", n_lora_q, n_head * key_length_mla)
    add(p + "attn_kv_a_mqa.weight", n_embd, n_lora_kv + head_dim_rope)
    add(p + "attn_k_b.weight", n_embd_head_qk_nope, n_lora_kv, n_head)
    add(p + "attn_v_b.weight", n_lora_kv, value_length_mla, n_head)
    add(p + "attn_output.weight", n_head * value_length_mla, n_embd)
    add(p + "ffn_norm.weight", n_embd)

    if i < n_layer:
        add(p + "hc_attn_fn.weight", hc_dim, hc_mix_dim)
        add(p + "hc_attn_base.weight", hc_mix_dim)
        add(p + "hc_attn_scale.weight", 3)
        add(p + "hc_ffn_fn.weight", hc_dim, hc_mix_dim)
        add(p + "hc_ffn_base.weight", hc_mix_dim)
        add(p + "hc_ffn_scale.weight", 3)

    if i < n_layer_dense_lead:
        add(p + "ffn_gate.weight", n_embd, n_ff)
        add(p + "ffn_up.weight", n_embd, n_ff)
        add(p + "ffn_down.weight", n_ff, n_embd)
    else:
        add(p + "ffn_gate_inp.weight", n_embd, n_expert)
        add(p + "exp_probs_b.bias", n_expert)
        add(p + "ffn_gate_exps.weight", n_embd, n_ff_exp, n_expert)
        add(p + "ffn_up_exps.weight", n_embd, n_ff_exp, n_expert)
        add(p + "ffn_down_exps.weight", n_ff_exp, n_embd, n_expert)
        add(p + "ffn_gate_shexp.weight", n_embd, n_ff_exp * n_expert_shared)
        add(p + "ffn_up_shexp.weight", n_embd, n_ff_exp * n_expert_shared)
        add(p + "ffn_down_shexp.weight", n_ff_exp * n_expert_shared, n_embd)

    if i >= n_layer:
        add(p + "nextn.eh_proj.weight", 2 * n_embd, n_embd)
        add(p + "nextn.enorm.weight", n_embd)
        add(p + "nextn.hnorm.weight", n_embd)
        add(p + "nextn.embed_tokens.weight", n_embd, n_vocab)
        add(p + "nextn.shared_head_head.weight", n_embd, n_vocab)
        add(p + "nextn.shared_head_norm.weight", n_embd)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{OUT}: {OUT.stat().st_size/1e6:.1f} MB")
