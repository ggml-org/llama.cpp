#!/usr/bin/env python3
"""Write a tiny `dflash` GGUF so the T1-conditioned DMTP loader can be exercised on any box.

The real draft is 392 MB and is not in the repo; every dimension here is shrunk and the
weights are zeros, so the file only has to load, not compute anything. It carries the same
KV types as the shipped artifact (a UINT32 `known_prefix_tokens`, an INT32 `target_layers`
array), because the loader reads them by C++ type and a wrong type is a load failure.

    make_fixture.py <out.gguf> [--hc-low-rank N]

`--hc-low-rank 0` writes the rank-less variant whose only correct outcome is the
"hc_count without hc_low_rank" throw, before any tensor is created.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "gguf-py"))
import gguf  # noqa: E402

ARCH = "dflash"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/dflash-fixture/tiny.gguf")
HC_LOW_RANK = int(sys.argv[sys.argv.index("--hc-low-rank") + 1]) if "--hc-low-rank" in sys.argv else 16
VOCAB = Path(__file__).resolve().parents[2] / "models/ggml-vocab-llama-bpe.gguf"

# dims: the shipped draft's ratios kept, the magnitudes small
n_embd, n_layer, n_ff = 64, 2, 32
n_head, n_head_kv = 2, 1
key_len, value_len, n_rot = 16, 16, 8          # attention.key_length / value_length / rope.dimension_count
hc, hc_lr = 2, HC_LOW_RANK                     # hc_dim = hc * n_embd
sel_rank, sel_top_k = 8, 4
block_size, conv_kernel, conv_group = 8, 2, 8  # groups = n_embd / conv_group, projected = 2 * kernel * groups
target_layers = [0, 1]
mtp_rank, mtp_slot, known_prefix = 16, 1, 2

hc_dim = hc * n_embd
groups = n_embd // conv_group
projected = 2 * conv_kernel * groups
n_embd_inp = len(target_layers) * n_embd

OUT.parent.mkdir(parents=True, exist_ok=True)

r = gguf.GGUFReader(str(VOCAB))
tokens = [str(t) for t in r.fields["tokenizer.ggml.tokens"].contents()]
types = [int(t) for t in r.fields["tokenizer.ggml.token_type"].contents()]
n_vocab = len(tokens)

w = gguf.GGUFWriter(str(OUT), arch=ARCH)
w.add_name("dflash dmtp tiny fixture")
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

U32, I32, F32, BOOL, STR = (gguf.GGUFValueType.UINT32, gguf.GGUFValueType.INT32,
                            gguf.GGUFValueType.FLOAT32, gguf.GGUFValueType.BOOL,
                            gguf.GGUFValueType.STRING)
kv = lambda k, v, t=U32: w.add_key_value(f"{ARCH}.{k}", v, t)  # noqa: E731

w.add_context_length(512)
w.add_block_count(n_layer)
w.add_embedding_length(n_embd)
w.add_feed_forward_length(n_ff)
w.add_head_count(n_head)
w.add_head_count_kv(n_head_kv)
w.add_key_length(key_len)
w.add_value_length(value_len)
w.add_rope_dimension_count(n_rot)
w.add_rope_freq_base(10000000.0)
w.add_layer_norm_rms_eps(1e-6)
w.add_sliding_window(64)
w.add_key_value(f"{ARCH}.attention.causal", False, BOOL)
w.add_key_value(f"{ARCH}.attention.sliding_window_pattern", [True] * n_layer, gguf.GGUFValueType.ARRAY,
                sub_type=BOOL)
kv("block_size", block_size)
kv("conv_kernel_size", conv_kernel)
kv("conv_group_size", conv_group)
kv("selector_rank", sel_rank)
kv("selector_top_k", sel_top_k)
w.add_key_value(f"{ARCH}.target_layers", target_layers, gguf.GGUFValueType.ARRAY, sub_type=I32)
kv("hc_count", hc)
kv("hc_low_rank", hc_lr)
w.add_key_value(f"{ARCH}.hc_per_layer_combine", True, BOOL)
w.add_key_value(f"{ARCH}.attn_output_gate", True, BOOL)
w.add_key_value(f"{ARCH}.clip_mlp_output", np.float32(1000.0), F32)
kv("mask_mode", "consecutive", STR)
w.add_key_value(f"{ARCH}.mtp_t1_residual", True, BOOL)
kv("mtp_t1_residual_rank", mtp_rank)
kv("mtp_t1_residual_type", "frozen_t1_lowrank_rmsnorm", STR)
kv("target_hidden_source", "post_next_hc_mix", STR)
kv("mtp_t1_input_slot", mtp_slot)
kv("known_prefix_tokens", known_prefix)


# ggml ne order, so the numpy shape is reversed
def add(name, *ne):
    w.add_tensor(name, np.zeros(tuple(reversed(ne)), dtype=np.float32))


# model level: the encoder tail, the t1 prefix, the hyper-connection head, the selector.
# An encoder-only draft ships no tok_embd/output_norm/output - that absence is the thing under test.
add("enc.output_norm.weight", n_embd)
add("fc.weight", n_embd_inp, n_embd)
add("mtp_prefix_norm.weight", n_embd)
add("mtp_prefix_down.weight", n_embd, mtp_rank)
add("mtp_prefix_up.weight", mtp_rank, n_embd)
add("output_hc_norm.weight", hc_dim)
add("output_hc_down.weight", hc_dim, hc_lr)
add("output_hc_up.weight", hc_lr, hc_dim)
add("selector_hidden.weight", n_embd, sel_rank)
add("selector_predecessor.weight", sel_rank, n_vocab)
add("selector_successor.weight", sel_rank, n_vocab)

for il in range(n_layer):
    p = f"blk.{il}."
    add(p + "attn_conv_base", n_embd, conv_kernel, 2)
    add(p + "attn_conv_proj.weight", n_embd, projected)
    add(p + "attn_q.weight", n_embd, n_head * key_len)
    add(p + "attn_q_norm.weight", key_len)
    add(p + "attn_k.weight", n_embd, n_head_kv * key_len)
    add(p + "attn_k_norm.weight", key_len)
    add(p + "attn_v.weight", n_embd, n_head_kv * value_len)
    add(p + "attn_output.weight", n_head * key_len, n_embd)
    add(p + "attn_output_gate.weight", n_embd, n_head * key_len)
    add(p + "ffn_conv_base", n_embd, conv_kernel, 2)
    add(p + "ffn_conv_proj.weight", n_embd, projected)
    add(p + "ffn_gate.weight", n_embd, n_ff)
    add(p + "ffn_up.weight", n_embd, n_ff)
    add(p + "ffn_down.weight", n_ff, n_embd)
    # the DMTP variant folds the pre-attn/pre-ffn norms into the hyper-connection mix, so these
    # eight replace attn_norm/ffn_norm, which the file deliberately does not carry
    add(p + "hc_attn_norm.weight", hc_dim)
    add(p + "hc_attn_down.weight", hc_dim, hc_lr)
    add(p + "hc_attn_up.weight", hc_lr, hc_dim)
    add(p + "hc_attn_inject.weight", hc_dim, hc)
    add(p + "hc_ffn_norm.weight", hc_dim)
    add(p + "hc_ffn_down.weight", hc_dim, hc_lr)
    add(p + "hc_ffn_up.weight", hc_lr, hc_dim)
    add(p + "hc_ffn_inject.weight", hc_dim, hc)

w.write_header_to_file()
w.write_kv_data_to_file()
w.write_tensors_to_file()
w.close()

n_tensors = 11 + 22 * n_layer
print(f"wrote {OUT} ({OUT.stat().st_size} bytes): {n_tensors} tensors, hc_low_rank={hc_lr}, vocab={n_vocab}")
