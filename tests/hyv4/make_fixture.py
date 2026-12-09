#!/usr/bin/env python3
"""Write a tiny hy_v4_flash GGUF so the arch can be loaded and run on a CPU box.

The real checkpoint is 35B; every dimension here is shrunk and the weights are
zeros, so the output is meaningless - it only has to load, build the graph and
decode. The tokenizer is borrowed from models/ggml-vocab-llama-bpe.gguf, which
already ships in the repo, so no download is needed.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402

ARCH = "hy_v4_flash"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/hyv4-fixture/tiny.gguf")
VOCAB = Path(__file__).resolve().parents[2] / "models/ggml-vocab-llama-bpe.gguf"

# dims
n_embd, n_layer, n_dense = 64, 4, 1
hc = 2
heads = [2, 4, 2, 4]          # odd layers are sliding-window with twice the heads
n_lora_q, n_lora_kv = 32, 16
k_mla, v_mla, n_rot = 32, 32, 8   # k_mla is the absorbed q/k width; the cache row is kv_lora_rank + rope
n_head_idx, n_idx, kpool, top_k = 2, 16, 2, 8
n_expert, n_used, n_ff_exp, n_shared = 4, 2, 64, 1
n_latent, n_ff = 32, 128

OUT.parent.mkdir(parents=True, exist_ok=True)

# the tokenizer, copied verbatim
r = gguf.GGUFReader(str(VOCAB))
tok_keys = [k for k in r.fields if k.startswith("tokenizer.")]
tokens = [str(t) for t in r.fields["tokenizer.ggml.tokens"].contents()]
types = [int(t) for t in r.fields["tokenizer.ggml.token_type"].contents()]
n_vocab = len(tokens)
print(f"tokenizer: {n_vocab} tokens from {VOCAB.name}, {len(tok_keys)} keys")

w = gguf.GGUFWriter(str(OUT), arch=ARCH)
w.add_name("hy_v4_flash tiny fixture")
w.add_tokenizer_model(str(r.fields["tokenizer.ggml.model"].contents()))
w.add_token_list(tokens)
w.add_token_types(types)
for key, attr in (("tokenizer.ggml.bos_token_id", "add_bos_token_id"),
                  ("tokenizer.ggml.eos_token_id", "add_eos_token_id"),
                  ("tokenizer.ggml.padding_token_id", "add_pad_token_id")):
    if key in r.fields:
        getattr(w, attr)(int(r.fields[key][0]))
if "tokenizer.ggml.merges" in r.fields:
    merges = [str(m) for m in r.fields["tokenizer.ggml.merges"].contents()]
    w.add_token_merges(merges)

# hparams
w.add_context_length(512)
w.add_embedding_length(n_embd)
w.add_block_count(n_layer)
w.add_feed_forward_length([n_ff if il < n_dense else 0 for il in range(n_layer)])
w.add_head_count(heads)
w.add_head_count_kv(1)
w.add_layer_norm_rms_eps(1e-5)
w.add_key_length_mla(k_mla)
w.add_value_length_mla(v_mla)
# the KV cache row is the compressed latent plus the rotary part, which is narrower than
# key_length_mla (the absorbed Q/K width); without these two the default n_embd/n_head is
# used and cpy_k writes a row of the wrong width
w.add_key_length(n_lora_kv + n_rot)
w.add_value_length(v_mla)
w.add_rope_dimension_count(n_rot)
w.add_rope_freq_base(10000.0)
w.add_q_lora_rank(n_lora_q)
w.add_kv_lora_rank(n_lora_kv)
w.add_sliding_window(64)
w.add_sliding_window_pattern([0, 1, 0, 1])
w.add_rope_freq_base_swa(10000.0)
w.add_expert_count(n_expert)
w.add_expert_used_count(n_used)
w.add_expert_feed_forward_length(n_ff_exp)
w.add_expert_shared_count(n_shared)
w.add_expert_latent_length(n_latent)

kv = lambda k, v: w.add_key_value(k, v, gguf.GGUFValueType.UINT32)  # noqa: E731
kv(f"{ARCH}.hyper_connection.count", hc)
w.add_key_value(f"{ARCH}.hyper_connection.epsilon", np.float32(1e-5), gguf.GGUFValueType.FLOAT32)
w.add_key_value(f"{ARCH}.hyper_connection.magnitude", np.float32(1.0), gguf.GGUFValueType.FLOAT32)
w.add_key_value(f"{ARCH}.leading_dense_block_count", n_dense, gguf.GGUFValueType.UINT32)
kv(f"{ARCH}.attention.indexer.top_k", top_k)
kv(f"{ARCH}.attention.indexer.head_count", n_head_idx)
kv(f"{ARCH}.attention.indexer.key_length", n_idx)
kv(f"{ARCH}.attention.indexer.kpool", kpool)
w.add_key_value(f"{ARCH}.attention.indexer.types", [0 if il % 2 else 1 for il in range(n_layer)],
                gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT32)

# tensors: ggml ne order, so the numpy shape is reversed
def add(name, *ne):
    w.add_tensor(name, np.zeros(tuple(reversed(ne)), dtype=np.float32))

add("token_embd.weight", n_embd, n_vocab)
add("output_norm.weight", n_embd)
add("output.weight", n_embd, n_vocab)
add("output_hc_fn.weight", hc * n_embd, hc)
add("output_hc_base.weight", hc)
add("output_hc_scale.weight", 1)

for il in range(n_layer):
    nh = heads[il]
    p = f"blk.{il}."
    for n, shape in (
        ("attn_norm.weight", (n_embd,)),
        ("post_attention_norm.weight", (n_embd,)),
        ("ffn_norm.weight", (n_embd,)),
        ("post_ffw_norm.weight", (n_embd,)),
        ("attn_sinks.weight", (nh,)),
        ("attn_q_a.weight", (n_embd, n_lora_q)),
        ("attn_q_a_norm.weight", (n_lora_q,)),
        ("attn_q_b.weight", (n_lora_q, nh * k_mla)),
        ("attn_kv_a_mqa.weight", (n_embd, n_lora_kv + n_rot)),
        ("attn_kv_a_norm.weight", (n_lora_kv,)),
        ("attn_k_b.weight", (k_mla - n_rot, n_lora_kv, nh)),
        ("attn_v_b.weight", (n_lora_kv, v_mla, nh)),
        ("attn_output.weight", (nh * v_mla, n_embd)),
        ("attn_gate.weight", (n_embd, nh * v_mla)),
        ("hc_attn_fn.weight", (hc * n_embd, 2 * hc)),
        ("hc_attn_base.weight", (2 * hc,)),
        ("hc_attn_scale.weight", (2,)),
        ("hc_ffn_fn.weight", (hc * n_embd, 2 * hc)),
        ("hc_ffn_base.weight", (2 * hc,)),
        ("hc_ffn_scale.weight", (2,)),
    ):
        add(p + n, *shape)
    # the k-pool indexer owns no tensors on a sliding-window layer
    if il % 2 == 0:
        for n, shape in (
            ("indexer.attn_k.weight", (n_embd, n_idx)),
            ("indexer.k_norm.weight", (n_idx,)),
            ("indexer_compressor_value.weight", (n_idx, n_idx)),
            ("indexer_compressor_gate.weight", (n_idx, n_idx)),
            ("indexer_compressor_ape.weight", (n_idx, kpool)),
            ("indexer_compressor_norm.weight", (n_idx,)),
            ("indexer.attn_q_b.weight", (n_lora_q, n_idx * n_head_idx)),
            ("indexer.proj.weight", (n_embd, n_head_idx)),
        ):
            add(p + n, *shape)
    if il < n_dense:
        for n, shape in (("ffn_gate.weight", (n_embd, n_ff)),
                         ("ffn_down.weight", (n_ff, n_embd)),
                         ("ffn_up.weight", (n_embd, n_ff))):
            add(p + n, *shape)
    else:
        for n, shape in (
            ("ffn_gate_inp.weight", (n_embd, n_expert)),
            ("exp_probs_b.bias", (n_expert,)),
            ("ffn_routed_down.weight", (n_embd, n_latent)),
            ("ffn_routed_up.weight", (n_latent, n_embd)),
            ("ffn_gate_exps.weight", (n_latent, n_ff_exp, n_expert)),
            ("ffn_up_exps.weight", (n_latent, n_ff_exp, n_expert)),
            ("ffn_down_exps.weight", (n_ff_exp, n_latent, n_expert)),
            ("ffn_gate_shexp.weight", (n_embd, n_ff_exp * n_shared)),
            ("ffn_down_shexp.weight", (n_ff_exp * n_shared, n_embd)),
            ("ffn_up_shexp.weight", (n_embd, n_ff_exp * n_shared)),
        ):
            add(p + n, *shape)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{OUT}: {OUT.stat().st_size/1e6:.1f} MB")
