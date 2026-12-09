#!/usr/bin/env python3
"""Write a tiny ricursive (Ripple) GGUF so the arch can be loaded and run on a CPU box.

The real checkpoint is 65B; every dimension here is shrunk and the weights are
zeros, so the output is meaningless - it only has to load, build the graph and
decode. The tokenizer is borrowed from models/ggml-vocab-llama-bpe.gguf, which
already ships in the repo, so no download is needed.

The layer pattern keeps the property the arch exists for: layer 4 is
full_attention and therefore the only NoPE layer, the other four are
sliding_attention and carry RoPE. attn_gate and attn_vres_lambda are present in
every layer, and swiglu_clamp is per layer with a 0.0 "no clamp" entry, which is
what the loader validates.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402

ARCH = "ricursive"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/ricursive-fixture/tiny.gguf")
VOCAB = Path(__file__).resolve().parents[2] / "models/ggml-vocab-llama-bpe.gguf"

# dims
n_embd, n_layer, n_ff = 64, 5, 128
n_head, n_head_kv, head_dim = 4, 2, 32
n_swa = 64
# i % 5 == 4 is full attention in RicursiveConfig; only the sliding layers get RoPE
is_swa = [i % 5 != 4 for i in range(n_layer)]
swiglu_clamp = [20.0, 0.0, 20.0, 20.0, 20.0]  # 0.0 = no clamp, exercised per layer

OUT.parent.mkdir(parents=True, exist_ok=True)

# the tokenizer, copied verbatim
r = gguf.GGUFReader(str(VOCAB))
tokens = [str(t) for t in r.fields["tokenizer.ggml.tokens"].contents()]
types = [int(t) for t in r.fields["tokenizer.ggml.token_type"].contents()]
n_vocab = len(tokens)
print(f"tokenizer: {n_vocab} tokens from {VOCAB.name}")

w = gguf.GGUFWriter(str(OUT), arch=ARCH)
w.add_name("ricursive tiny fixture")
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
w.add_layer_norm_rms_eps(1e-6)
w.add_vocab_size(n_vocab)
w.add_sliding_window(n_swa)
w.add_sliding_window_pattern(is_swa)
w.add_rope_pattern(is_swa)
w.add_embedding_scale(1.0)
w.add_swiglu_clamp(swiglu_clamp)

# tensors: ggml ne order, so the numpy shape is reversed
def add(name, *ne):
    w.add_tensor(name, np.zeros(tuple(reversed(ne)), dtype=np.float32))

add("token_embd.weight", n_embd, n_vocab)
add("output_norm.weight", n_embd)
add("output.weight", n_embd, n_vocab)

for il in range(n_layer):
    p = f"blk.{il}."
    for n, shape in (
        ("attn_norm.weight", (n_embd,)),
        ("attn_q.weight", (n_embd, n_head * head_dim)),
        ("attn_k.weight", (n_embd, n_head_kv * head_dim)),
        ("attn_v.weight", (n_embd, n_head_kv * head_dim)),
        ("attn_output.weight", (n_head * head_dim, n_embd)),
        ("attn_q_norm.weight", (head_dim,)),
        ("attn_k_norm.weight", (head_dim,)),
        ("attn_gate.weight", (n_embd, n_head * head_dim)),
        ("attn_vres_lambda.weight", (1,)),
        ("post_attention_norm.weight", (n_embd,)),
        ("ffn_norm.weight", (n_embd,)),
        ("ffn_gate.weight", (n_embd, n_ff)),
        ("ffn_up.weight", (n_embd, n_ff)),
        ("ffn_down.weight", (n_ff, n_embd)),
        ("post_ffw_norm.weight", (n_embd,)),
    ):
        add(p + n, *shape)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()
print(f"{OUT}: {OUT.stat().st_size/1e6:.1f} MB")
