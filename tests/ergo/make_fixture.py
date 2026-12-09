#!/usr/bin/env python3
"""Build a tiny Ergo checkpoint with the real Amazon-FMR/Ergo tensor names.

The point is a *load and generate* test of the backported arquitecture on a box
that cannot hold the real 1.3T checkpoint (smallest published quant: 368 GB).
Tensor names and the tokenizer are the real ones; every dimension is shrunk.
Weights are random, so the output is meaningless text - it only has to decode.
"""
import json, os, shutil, sys

import torch

src = "/tmp/ergo-real"
dst = sys.argv[1] if len(sys.argv) > 1 else "/tmp/ergo-fixture/tiny"
os.makedirs(dst, exist_ok=True)

h, head_dim, n_head, n_kv = 128, 64, 2, 1
n_layer, n_dense, n_expert, n_expert_used = 4, 1, 4, 2
ff_exp, ff_dense, ff_shared = 64, 64, 64
vocab = 262144

cfg = json.load(open(f"{src}/config.json"))
cfg.pop("quantization_config", None)          # take the bf16 conversion path
cfg.update(
    hidden_size=h, head_dim=head_dim, num_attention_heads=n_head, num_key_value_heads=n_kv,
    num_hidden_layers=n_layer, num_dense_blocks=n_dense,
    num_experts=n_expert, num_experts_per_tok=n_expert_used,
    moe_intermediate_size=ff_exp, first_dense_intermediate_size=ff_dense,
    shared_intermediate_size=ff_shared, vocab_size=vocab, torch_dtype="bfloat16",
)
for f in ("tokenizer.model", "tokenizer_config.json", "chat_template.jinja"):
    if os.path.exists(f"{src}/{f}"):
        shutil.copy(f"{src}/{f}", f"{dst}/{f}")
json.dump(cfg, open(f"{dst}/config.json", "w"), indent=1)

torch.manual_seed(1234)
w = {}
def add(name, *shape):
    # small deterministic values: std 0.02 keeps every activation finite
    w[name] = (torch.randn(*shape, dtype=torch.float32) * 0.02).to(torch.bfloat16)

add("tok_embeddings.weight",          vocab, h)
add("norm.weight",                    h)
add("output.weight",                  vocab, h)
for i in range(n_layer):
    p = f"layers.{i}."
    add(p + "attention_norm.weight",  h)
    add(p + "ffn_norm.weight",        h)
    add(p + "post_attention_norm.weight",   h)
    add(p + "post_ffn_norm.weight",         h)
    add(p + "post_attention_residual.scale", h)
    add(p + "post_ffn_residual.scale",       h)
    add(p + "attention.wqkv.weight", (n_head + 2 * n_kv) * head_dim, h)
    add(p + "attention.wo.weight",    h, n_head * head_dim)
    add(p + "attention.q_norm.weight", head_dim)
    add(p + "attention.k_norm.weight", head_dim)
    if i < n_dense:
        add(p + "feed_forward.up.weight",   ff_dense, h)
        add(p + "feed_forward.down.weight", h, ff_dense)
    else:
        # names and layouts as published: experts stacked, [n_expert, in, out]
        add(p + "feed_forward.gate_kernel",  h, n_expert)
        add(p + "feed_forward.router_bias",  n_expert)
        add(p + "feed_forward.up_proj",      n_expert, h, ff_exp)
        add(p + "feed_forward.down_proj",    n_expert, ff_exp, h)
        add(p + "feed_forward.expert_output_norm.scale", n_expert, h)
        add(p + "feed_forward.shared_up_proj",   h, ff_shared)
        add(p + "feed_forward.shared_down_proj", ff_shared, h)
        add(p + "feed_forward.shared_expert_output_norm.scale", h)

from safetensors.torch import save_file
save_file({k: v.contiguous() for k, v in w.items()}, f"{dst}/model.safetensors")
print(f"{dst}: {len(w)} tensors, {sum(t.numel() for t in w.values())/1e6:.1f}M params")
