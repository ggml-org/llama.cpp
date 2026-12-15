#!/usr/bin/env python3
"""
Export the ERNIE 5.5 DFlash sidecar draft GGUF (f16, 3 stages).

The official checkpoint ships a 3-stage draft pipeline (vllm_dspark.py
num_dspark_layers=3), while the previous draft GGUF (v2) only carried mtp.0.
This script reads model.mtp.0/1/2.* directly from the official safetensors
directory (read-only) and writes blk.0/1/2.* by applying the same per-tensor
transforms as conversion/ernie5.py modify_tensors:
  - plain rename bf16 -> f16 (memory order unchanged, ne = torch shape reversed,
    same as the GGUF conversion path)
  - norm family bf16 -> f32 (v2 stores all blk.0 norms as F32; the dtype roster
    follows the v2 artifact)
  - attn_vha = eye(64) + V @ U.T (fp32 math, ernie5.py:285)
  - ffn_gate_inp = cat([gate.weight, gate.weight_1], dim=0) (ernie5.py:301-307)
  - ffn_*_exps = stack(experts.x.w1/w3/w2, dim=0) (ernie5.py:309-320;
    fc1 -> ROUTED_DOWN, fc2 -> ROUTED_UP, ernie5.py:357-361)
  - hc_*_fn = mapping_proj.weight.T().contiguous() (official stores [in,out], ernie5.py:262)
  - hc_*_scale = cat([alpha_pre, alpha_post, alpha_res].reshape(1)) (ernie5.py:266-272)
  - attn_sinks/routers/bias/scale are already F32 in the official checkpoint, copied as-is
Model-level tensors: fc/enc.output_norm/output_norm/output_hc_* from
model.mtp.{feature_projection,feature_norm,norm,mhc_contract}.* (hc_head_fn is
official [16384,4] stored [in,out] -> transposed, ernie5.py:224-226);
markov_w1/w2/conf_proj from model.mtp.{markov_head,confidence_head}.* (same
directions as v2: w1 truly transposed, w2/conf as-is); token_embd/output copied
byte-for-byte from v2 (source: draft-only-f16 GGUF, whose output.weight is the
official lm_head.weight converted to f16).

Metadata matches v2 except: block_count=3, and the per-layer arrays
(expert_feed_forward_length / swiglu_clamp_exp / attention_compress_ratios)
have length 3 instead of 1. llama-model-loader.cpp get_key_or_arr requires
array length == n_layer_all and only broadcasts scalars, so v2's length-1
arrays would hard-fail under block_count=3.

Constraints: the official checkpoint and the draft-only/trunk GGUFs are
read-only; output is written to <out>.part and atomically renamed to <out>.
"""
import argparse
import json
import os
import sys
import time

GGUF_PY = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gguf-py"))
sys.path.insert(0, GGUF_PY)
import numpy as np  # noqa: E402
from gguf import GGUFWriter, GGUFValueType, RopeScalingType, ExpertGatingFuncType  # noqa: E402
from gguf.constants import Keys, GGUF_DEFAULT_ALIGNMENT  # noqa: E402
from gguf.gguf_reader import GGUFReader  # noqa: E402

N_STAGES = 3
N_EXPERTS = 512

# 30-item per-layer roster, verbatim copy of the v2 blk.0 roster (frozen naming contract)
BLK_RENAMES = [
    "attn_norm.weight", "attn_sinks.weight", "attn_gate.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
    "attn_q_b.weight", "attn_kv.weight", "attn_kv_a_norm.weight", "attn_output_a.weight", "attn_output_b.weight",
    "attn_vha.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "exp_scale.weight",
    "ffn_routed_norm.weight", "ffn_routed_up.weight", "ffn_routed_down.weight",
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
    "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
]

# official key suffix -> (gguf suffix, transform). Transforms:
#   f16   bf16 -> f16, memory order unchanged
#   f32   bf16 -> f32, memory order unchanged (norm family, per v2 dtype observation)
#   c32   already F32 in the official checkpoint, copied as-is
#   Tf32  official F32 transposed and made contiguous (hc fn, official stores [in,out])
LAYER_MAP = {
    "input_layernorm.weight":          ("attn_norm.weight", "f32"),
    "post_attention_layernorm.weight": ("ffn_norm.weight", "f32"),
    "self_attn.gate_proj.weight":      ("attn_gate.weight", "f16"),
    "self_attn.linear_q_down_proj.weight": ("attn_q_a.weight", "f16"),
    "self_attn.q_layernorm.weight":        ("attn_q_a_norm.weight", "f32"),
    "self_attn.linear_q_up_proj.weight":   ("attn_q_b.weight", "f16"),
    "self_attn.linear_kv_proj.weight":     ("attn_kv.weight", "f16"),
    "self_attn.kv_layernorm.weight":       ("attn_kv_a_norm.weight", "f32"),
    "self_attn.linear_o_group_proj":       ("attn_output_a.weight", "f16"),  # official key has no .weight suffix
    "self_attn.o_proj.weight":             ("attn_output_b.weight", "f16"),
    "self_attn.core_attention.attn_sink":  ("attn_sinks.weight", "c32"),
    "block_sparse_moe.e_score_correction_bias": ("exp_probs_b.bias", "c32"),
    "block_sparse_moe.gate.routed_scaling_factor_param": ("exp_scale.weight", "c32"),
    "block_sparse_moe.fc2_latent_proj.weight": ("ffn_routed_up.weight", "f16"),    # fc2=latent->hidden=UP
    "block_sparse_moe.fc1_latent_proj.weight": ("ffn_routed_down.weight", "f16"),  # fc1=hidden->latent=DOWN
    "block_sparse_moe.latent_norm.weight":     ("ffn_routed_norm.weight", "f32"),
    "block_sparse_moe.shared_experts.w1.weight": ("ffn_gate_shexp.weight", "f16"),
    "block_sparse_moe.shared_experts.w3.weight": ("ffn_up_shexp.weight", "f16"),
    "block_sparse_moe.shared_experts.w2.weight": ("ffn_down_shexp.weight", "f16"),
    "self_attention_hyper_connection.mapping_proj.weight": ("hc_attn_fn.weight", "Tf32"),
    "self_attention_hyper_connection.bias":                ("hc_attn_base.weight", "c32"),
    "mlp_hyper_connection.mapping_proj.weight":            ("hc_ffn_fn.weight", "Tf32"),
    "mlp_hyper_connection.bias":                           ("hc_ffn_base.weight", "c32"),
}
# synthesized entries: vha / router / hc scale (1 each per layer) + expert stacks (3 per layer)
SPECIAL_OUT = {"attn_vha.weight", "ffn_gate_inp.weight", "hc_attn_scale.weight", "hc_ffn_scale.weight",
               "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight"}


class Official:
    """Read-only access to the official safetensors: index.json + shard header cache + tensor reads."""

    def __init__(self, root):
        self.root = root
        idx = json.load(open(os.path.join(root, "model.safetensors.index.json")))
        self.wm = idx["weight_map"]
        self._hdr = {}

    def header(self, shard):
        if shard not in self._hdr:
            with open(os.path.join(self.root, shard), "rb") as f:
                hlen = int.from_bytes(f.read(8), "little")
                self._hdr[shard] = (8 + hlen, json.loads(f.read(hlen)))
        return self._hdr[shard]

    def meta(self, key):
        shard = self.wm[key]
        base, hdr = self.header(shard)
        m = hdr[key]
        return shard, base + m["data_offsets"][0], base + m["data_offsets"][1], m["dtype"], list(m["shape"])

    def read(self, key, want):
        """Return numpy array in torch memory order. want in {f16,f32}: BF16 is bit-converted; F32 sources only allow f32."""
        shard, b0, b1, dt, shape = self.meta(key)
        n = int(np.prod(shape))
        with open(os.path.join(self.root, shard), "rb") as f:
            f.seek(b0)
            raw = np.frombuffer(f.read(b1 - b0), dtype=np.uint16 if dt == "BF16" else np.float32)
        assert raw.size == n, (key, raw.size, n)
        if dt == "F32":
            assert want == "f32", (key, want)
            return raw.reshape(shape).copy()
        f32 = (raw.astype(np.uint32) << 16).view(np.float32)
        return (f32.astype(np.float16) if want == "f16" else f32).reshape(shape)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export the ERNIE 5.5 DFlash sidecar draft GGUF (f16, 3 stages) "
                    "from the official safetensors checkpoint.")
    parser.add_argument("--official", required=True,
                        help="directory of the official safetensors checkpoint (read-only)")
    parser.add_argument("--draft-gguf", required=True,
                        help="draft-only f16 GGUF: embeddings/tokenizer source (read-only)")
    parser.add_argument("--trunk-gguf", required=True,
                        help="trunk GGUF: metadata-only read of ernie5_5.* ground truth")
    parser.add_argument("--out", required=True,
                        help="output GGUF path (written as <out>.part, then renamed)")
    return parser.parse_args()


def main():
    args = parse_args()
    SRC_DRAFT = args.draft_gguf
    SRC_TRUNK = args.trunk_gguf
    OFFICIAL = args.official
    OUT_FINAL = args.out
    OUT_PART = args.out + ".part"

    assert not os.path.exists(OUT_FINAL), f"refusing to overwrite existing {OUT_FINAL}"
    assert not os.path.exists(OUT_PART), f"stale part exists: {OUT_PART}"

    # ernie-specific ground truth read from trunk GGUF metadata (same source, no hardcoding)
    trunk = GGUFReader(SRC_TRUNK, mode="r")
    def trunk_md(k):
        return trunk.fields["ernie5_5." + k].contents()
    n_expert_latent = trunk_md("expert_latent_length")
    situ_beta = trunk_md("activation.situ_beta")
    situ_linear_beta = trunk_md("activation.situ_linear_beta")
    trunk_target_layers = list(trunk_md("target_layers"))
    trunk_ff_exp = int(trunk_md("expert_feed_forward_length"))
    MULTIMAX_FIELD = trunk.fields["ernie5_5.logit_multimax"]
    assert MULTIMAX_FIELD.types[0] == GGUFValueType.ARRAY and MULTIMAX_FIELD.types[-1] == GGUFValueType.FLOAT32, \
        f"trunk logit_multimax is {MULTIMAX_FIELD.types}, expected a float32 array"
    MULTIMAX = [float(x) for x in MULTIMAX_FIELD.contents()]
    assert len(MULTIMAX) == 8, f"trunk logit_multimax has {len(MULTIMAX)} elements, expected 8"
    print(f"[trunk-md] expert_latent_length={n_expert_latent} situ_beta={situ_beta} "
          f"situ_linear_beta={situ_linear_beta} multimax_n={len(MULTIMAX)}", flush=True)

    reader = GGUFReader(SRC_DRAFT, mode="r")
    src = {t.name: t for t in reader.tensors}
    src_dt = {t.name: t.tensor_type.name for t in reader.tensors}
    src_shape = {t.name: list(t.shape) for t in reader.tensors}  # reader .shape is in GGUF ne order

    off = Official(OFFICIAL)

    plan = []  # (out_name, np_shape in numpy order, np_dtype, nbytes, src_tuple)

    def add_gguf(out_name, name):
        ne = src_shape[name][::-1]  # reader ne -> numpy order
        dt = "f32" if src_dt[name] == "F32" else "f16"
        npx = np.dtype(np.float32 if dt == "f32" else np.float16)
        nb = int(np.prod(ne)) * npx.itemsize
        assert nb == src[name].n_bytes, (out_name, name, ne, nb, src[name].n_bytes)
        plan.append((out_name, ne, npx, nb, ("draft", name)))

    def add_off(out_name, key, mode):
        # mode: f16 bf16->f16 | f32 bf16->f32 | c32 official F32 as-is | Tf32 official F32 transposed contiguous | Tf16 bf16->f16 transposed
        want = "f16" if mode in ("f16", "Tf16") else "f32"
        transpose = mode in ("Tf32", "Tf16")
        shard, b0, b1, dt, shape = off.meta(key)
        if dt == "F32":
            assert want == "f32", (key, mode)
        else:
            assert dt == "BF16", (key, dt)
        np_shape = list(reversed(shape)) if transpose else list(shape)
        npx = np.dtype(np.float32 if want == "f32" else np.float16)
        nb = int(np.prod(np_shape)) * npx.itemsize
        assert int(np.prod(shape)) * (2 if dt == "BF16" else 4) == b1 - b0, (out_name, key, shape, b1 - b0)
        plan.append((out_name, np_shape, npx, nb, ("off", key, want, transpose)))

    # ---- model-level, 11 tensors ----
    add_gguf("token_embd.weight", "token_embd.weight")   # same as v2
    add_gguf("output.weight", "output.weight")           # same as v2 (= official lm_head.weight as f16, cross-checked on export)
    add_off("fc.weight", "model.mtp.feature_projection.weight", "f16")
    add_off("enc.output_norm.weight", "model.mtp.feature_norm.weight", "f32")
    add_off("output_norm.weight", "model.mtp.norm.weight", "f32")
    add_off("output_hc_fn.weight", "model.mtp.mhc_contract.hc_head_fn", "Tf32")
    add_off("output_hc_base.weight", "model.mtp.mhc_contract.hc_head_base", "c32")
    add_off("output_hc_scale.weight", "model.mtp.mhc_contract.hc_head_scale", "c32")
    # markov/conf: same directions as v2. w1 official [256,201216] truly transposed -> numpy [201216,256]; w2 [201216,256] as-is; conf [1,4352] as-is
    add_off("markov_w1.weight", "model.mtp.markov_head.markov_w1.weight", "Tf16")
    add_off("markov_w2.weight", "model.mtp.markov_head.markov_w2.weight", "f16")
    add_off("conf_proj.weight", "model.mtp.confidence_head.projection.weight", "f16")

    # ---- 30 tensors per layer x 3 ----
    for n in range(N_STAGES):
        pfx = f"model.mtp.{n}."
        seen = set()
        for sfx, (out_sfx, mode) in LAYER_MAP.items():
            add_off(f"blk.{n}.{out_sfx}", pfx + sfx, mode)
            seen.add(out_sfx)
        # attn_vha = eye + V@U.T (f32)
        plan.append((f"blk.{n}.attn_vha.weight", [64, 64], np.dtype(np.float32), 64 * 64 * 4,
                     ("vha", n)))
        seen.add("attn_vha.weight")
        # router cat [2E, H] f32 -> numpy [1024,4096]
        plan.append((f"blk.{n}.ffn_gate_inp.weight", [2 * N_EXPERTS, 4096], np.dtype(np.float32),
                     2 * N_EXPERTS * 4096 * 4, ("router", n)))
        seen.add("ffn_gate_inp.weight")
        # hc scale cat 3xf32
        for kind in ("attn", "ffn"):
            plan.append((f"blk.{n}.hc_{kind}_scale.weight", [3], np.dtype(np.float32), 12,
                         ("hcscale", n, kind)))
            seen.add(f"hc_{kind}_scale.weight")
        # expert stack: w1->gate, w3->up, w2->down; numpy [512,2048,2048] -> ne [2048,2048,512]
        for wname, out_sfx in (("w1", "ffn_gate_exps.weight"), ("w3", "ffn_up_exps.weight"),
                               ("w2", "ffn_down_exps.weight")):
            plan.append((f"blk.{n}.{out_sfx}", [N_EXPERTS, 2048, 2048], np.dtype(np.float16),
                         N_EXPERTS * 2048 * 2048 * 2, ("experts", n, wname)))
            seen.add(out_sfx)
        assert seen == set(BLK_RENAMES), (n, set(BLK_RENAMES) ^ seen)

    assert len(plan) == 11 + 30 * N_STAGES, len(plan)
    assert len({p[0] for p in plan}) == len(plan)

    w = GGUFWriter(OUT_PART, "dflash")
    # ---- metadata (REQUIRED roster = dflash.cpp dsv41 branch :36-160) ----
    w.add_name("ERNIE 5.5 DFlash Draft (f16)")
    w.add_description("DFlash/DSpark 3-stage sidecar draft for ERNIE 5.5; sources: official mtp.0/1/2 safetensors "
                      "+ draft-only-f16 embeddings; transforms per conversion/ernie5.py")
    w.add_file_type(1)  # ALL_F16
    w.add_quantization_version(2)
    w.add_block_count(N_STAGES)
    w.add_context_length(1048576)
    w.add_embedding_length(4096)
    w.add_vocab_size(201216)
    w.add_feed_forward_length(trunk_ff_exp)  # stages are MoE blocks, their dense ff == trunk expert ff
    w.add_head_count(64)
    w.add_head_count_kv(1)
    w.add_key_length(512)   # draft head is [nope 448 | rope 64], not the trunk MLA row of 576
    w.add_value_length(512)
    w.add_rope_dimension_count(64)
    w.add_rope_freq_base(8000000.0)
    w.add_rope_scaling_type(RopeScalingType.NONE)
    w.add_layer_norm_rms_eps(9.999999974752427e-07)
    w.add_expert_count(N_EXPERTS)
    w.add_expert_used_count(10)
    w.add_expert_feed_forward_length([trunk_ff_exp] * N_STAGES)   # array length must == n_layer_all (get_key_or_arr)
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(3.0)          # official config routed_scaling_factor (trunk GGUF has no such key)
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(ExpertGatingFuncType.SIGMOID)  # =2 (trunk GGUF=2; the SQRTSOFTPLUS assertion in the dsv41 branch is relaxed by the stage branch)
    w.add_swiglu_clamp_exp([0.0] * N_STAGES)  # trunk has no clamp semantics
    w.add_sliding_window(int(trunk_md("attention.sliding_window")))
    w.add_q_lora_rank(int(trunk_md("attention.q_lora_rank")))
    w.add_attention_output_group_count(int(trunk_md("attention.output_group_count")))
    w.add_attention_output_lora_rank(int(trunk_md("attention.output_lora_rank")))
    w.add_attention_compress_ratios([0] * N_STAGES)
    w.add_hyper_connection_count(int(trunk_md("hyper_connection.count")))
    w.add_hyper_connection_sinkhorn_iterations(int(trunk_md("hyper_connection.sinkhorn_iterations")))
    w.add_hyper_connection_epsilon(float(trunk_md("hyper_connection.epsilon")))  # f32(1e-6), same as trunk
    w.add_hyper_connection_single_pass(True)
    w.add_expert_latent_length(n_expert_latent)  # stage_ernie REQUIRED (dflash.cpp:102); trunk truth 2048
    w.add_target_layers([t + 1 for t in trunk_target_layers])  # shifted by +1 (V4 convention); trunk feature-extraction layers, not per-stage
    w.add_block_size(7)
    w.add_sample_from_anchor(True)
    w.add_has_confidence_head(True)
    w.add_activation_situ_beta(situ_beta)
    w.add_activation_situ_linear_beta(situ_linear_beta)
    w.add_string("dflash.stage_variant", "ernie5_5")  # LLM_KV_DFLASH_STAGE_VARIANT = "%s.stage_variant"
    w.add_key_value(Keys.LLM.LOGIT_MULTIMAX.format(arch="dflash"), MULTIMAX,
                    GGUFValueType.ARRAY, GGUFValueType.FLOAT32)
    # copy all tokenizer keys from the draft-only-f16 GGUF
    n_tok_keys = 0
    for key, field in reader.fields.items():
        if not key.startswith("tokenizer.ggml."):
            continue
        vals = field.contents()
        if field.types[0] == GGUFValueType.ARRAY:
            w.add_key_value(key, vals, GGUFValueType.ARRAY, field.types[-1])
        else:
            w.add_key_value(key, vals, field.types[0])
        n_tok_keys += 1
    w.add_mask_token_id(1024)  # dspark_noise_token_id
    print(f"[meta] tokenizer keys copied: {n_tok_keys} + mask_token_id=1024", flush=True)

    for out_name, ne, npx, nb, _ in plan:
        w.add_tensor_info(out_name, ne, npx, nb)

    # ---- stream ----
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_ti_data_to_file()
    fout = w.fout[0]

    def pad():
        pos = fout.tell()
        padn = (GGUF_DEFAULT_ALIGNMENT - pos % GGUF_DEFAULT_ALIGNMENT) % GGUF_DEFAULT_ALIGNMENT
        if padn:
            fout.write(b"\0" * padn)

    def write_arr(arr):
        assert arr.nbytes == arr.size * arr.dtype.itemsize
        arr.tofile(fout)

    src_f = open(SRC_DRAFT, "rb")
    t0 = time.time()
    cum = 0
    for out_name, ne, npx, nb, s in plan:
        pad()
        kind = s[0]
        if kind == "draft":
            name = s[1]
            so = src[name].data_offset
            assert src[name].n_bytes == nb
            src_f.seek(so)
            remaining = nb
            while remaining > 0:
                chunk = src_f.read(min(remaining, 128 << 20))
                fout.write(chunk)
                remaining -= len(chunk)
        elif kind == "off":
            _, key, want, transpose = s
            arr = off.read(key, want)
            if transpose:
                arr = np.ascontiguousarray(arr.T)
            assert arr.nbytes == nb, (out_name, arr.nbytes, nb)
            write_arr(arr)
        elif kind == "vha":
            n = s[1]
            u = off.read(f"model.mtp.{n}.self_attn.vha_postmix_U", "f32")
            v = off.read(f"model.mtp.{n}.self_attn.vha_postmix_V", "f32")
            m = np.eye(u.shape[0], dtype=np.float32) + v @ u.T
            assert m.nbytes == nb
            write_arr(np.ascontiguousarray(m, dtype=np.float32))
        elif kind == "router":
            n = s[1]
            r0 = off.read(f"model.mtp.{n}.block_sparse_moe.gate.weight", "f32")
            r1 = off.read(f"model.mtp.{n}.block_sparse_moe.gate.weight_1", "f32")
            m = np.concatenate([r0, r1], axis=0)
            assert m.nbytes == nb
            write_arr(m)
        elif kind == "hcscale":
            n, hc = s[1], s[2]
            pfx = f"model.mtp.{n}." + ("self_attention" if hc == "attn" else "mlp") + "_hyper_connection."
            m = np.concatenate([off.read(pfx + a, "f32").reshape(1)
                                for a in ("alpha_pre", "alpha_post", "alpha_res")])
            assert m.nbytes == nb
            write_arr(m)
        elif kind == "experts":
            n, wname = s[1], s[2]
            pfx = f"model.mtp.{n}.block_sparse_moe.experts."
            stack = np.empty((N_EXPERTS, 2048, 2048), dtype=np.float16)
            for e in range(N_EXPERTS):
                stack[e] = off.read(f"{pfx}{e}.{wname}.weight", "f16")
            assert stack.nbytes == nb
            write_arr(stack)
            del stack
        else:
            raise AssertionError(kind)
        cum += nb
        if cum % (4 << 30) < nb or out_name == plan[-1][0]:
            print(f"[stream] {out_name:34s} cum={cum / (1 << 30):7.2f} GiB "
                  f"elapsed={time.time() - t0:6.1f}s", flush=True)

    src_f.close()
    w.close()
    dt_all = time.time() - t0
    size = os.path.getsize(OUT_PART)
    os.replace(OUT_PART, OUT_FINAL)
    print(f"[done] {OUT_FINAL} size={size} elapsed={dt_all:.1f}s", flush=True)


if __name__ == "__main__":
    main()
