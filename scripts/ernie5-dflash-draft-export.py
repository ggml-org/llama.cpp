#!/usr/bin/env python3
"""
M1 export: ernie-5.5 dflash sidecar draft GGUF (f16).

检索证书（AGENTS.md 总闸第 3 条）——已查既有方案：
  1. llama.cpp/conversion/ernie5.py（M0 未提交改动在位）：完整 HF→GGUF 路径，输入是 HF safetensors 全量目录
     （74 分片），输出 ernie5_5 主干/草稿。不适用理由：本任务源已是转换好的 GGUF（draft-only-f16），
     走框架会重读 559G 源且无法做 blk.43→blk.0 重命名 + 官方 markov 头注入的映射组合。
  2. llama.cpp/conversion/deepseek.py DeepseekV4DSparkModel（:932-1032）：根映射先例
     main_proj→FC / main_norm→ENC_OUTPUT_NORM / markov_w1/w2→DSPARK_* / confidence_head.proj→DSPARK_CONF_PROJ，
     add_mask_token_id(dspark_noise_token_id)。已按此语义采用（映射表见下）。
  3. llama.cpp/conversion/deepseek41.py DeepseekV41DSparkModel（:296-425）：dflash 元数据名册先例
     （single_pass=True、sample_from_anchor、has_confidence_head、compress_ratios=[0]、expert_* 全家）。已按此名册写。
  框架 ModelBase 假设 HF 输入 + 全张量入内存；本任务 16.6G 流式搬运必须绕过框架直接 GGUFWriter，故独立脚本。

映射（M1-CONTRACT.md §3）：
  draft-only-f16 的 blk.43.* → blk.0.*（30 个逐字节搬运）；
  blk.43.nextn.feature_proj → fc.weight {12288,4096}（零转置，dflash 期望 n_embd_inp=3*4096=12288）；
  blk.43.nextn.feature_norm → enc.output_norm.weight；blk.43.nextn.shared_head_norm → output_norm.weight；
  blk.43.nextn.hc_head_fn/base/scale → output_hc_fn/base/scale.weight（llama-arch.cpp:682-684 规范名）；
  token_embd/output 原样；丢弃 draft 自带 output_norm/output_hc_*（被 nextn 版替换）；
  官方分片 74：markov_w1 [256,201216] BF16 vocab 连续 → GGUF {256,201216} 真转置（get_rows 需 ne[0]=rank 连续，
  lead 定案）；markov_w2 [201216,256] → {256,201216} 零转置仅翻声明；conf_proj [1,4352] → {4352,1} 零转置。
  三件 BF16→F16。

红线：三个源文件只读；产物只写 gguf/ernie-5.5-dflash-draft-f16.gguf.part → 原子改名；不跑 llama-*。
"""
import json
import os
import sys
import time

W = "/Users/agent/deepseek/ernie-metal-20261201"
sys.path.insert(0, os.path.join(W, "llama.cpp", "gguf-py"))
import numpy as np  # noqa: E402
from gguf import GGUFWriter, GGUFValueType, RopeScalingType, ExpertGatingFuncType  # noqa: E402
from gguf.constants import Keys, GGUF_DEFAULT_ALIGNMENT  # noqa: E402
from gguf.gguf_reader import GGUFReader  # noqa: E402

SRC_DRAFT = os.path.join(W, "gguf", "ernie-5.5-draft-only-f16.gguf")
SRC_TRUNK = os.path.join(W, "gguf", "ERNIE-5.5-IQ2_XXS-mtp.gguf")  # metadata-only read (ernie5_5.* ground truth)
SHARD74 = "/Volumes/Downloads/ernie/model-00074-of-00074.safetensors"
OUT_PART = os.path.join(W, "gguf", "ernie-5.5-dflash-draft-f16.gguf.part")
OUT_FINAL = os.path.join(W, "gguf", "ernie-5.5-dflash-draft-f16.gguf")

# (out_name, gguf_shape(list, ne[0] first), dtype 'f16'/'f32', src)
# src = ("gguf", src_tensor_name) 逐字节搬运 | ("official", key, mode) mode∈{transpose,asis}
BLK43_RENAMES = [
    "attn_norm.weight", "attn_sinks.weight", "attn_gate.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
    "attn_q_b.weight", "attn_kv.weight", "attn_kv_a_norm.weight", "attn_output_a.weight", "attn_output_b.weight",
    "attn_vha.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "exp_scale.weight",
    "ffn_routed_norm.weight", "ffn_routed_up.weight", "ffn_routed_down.weight",
    "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
    "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
    "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
    "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
]

def main():
    assert not os.path.exists(OUT_FINAL), f"refusing to overwrite existing {OUT_FINAL}"
    assert not os.path.exists(OUT_PART), f"stale part exists: {OUT_PART}"

    # ernie-specific ground truth read from trunk GGUF metadata (same source, no hardcoding)
    trunk = GGUFReader(SRC_TRUNK, mode="r")
    def trunk_md(k):
        return trunk.fields["ernie5_5." + k].contents()
    n_expert_latent = trunk_md("expert_latent_length")
    situ_beta = trunk_md("activation.situ_beta")
    situ_linear_beta = trunk_md("activation.situ_linear_beta")
    MULTIMAX = trunk_md("logit_multimax")
    print(f"[trunk-md] expert_latent_length={n_expert_latent} situ_beta={situ_beta} "
          f"situ_linear_beta={situ_linear_beta} multimax_n={len(MULTIMAX)}", flush=True)

    reader = GGUFReader(SRC_DRAFT, mode="r")
    src = {t.name: t for t in reader.tensors}
    src_dt = {t.name: t.tensor_type.name for t in reader.tensors}
    src_shape = {t.name: list(t.shape) for t in reader.tensors}  # reader .shape = ne reversed? verify below
    # GGUFReader ReaderTensor.shape is ne in GGUF order reversed (numpy order). We take nbytes from t.n_bytes and
    # declare shapes explicitly from the known roster; cross-check nbytes here.
    def nbytes_of(name):
        return src[name].n_bytes

    plan = []  # (out_name, np_shape(numpy order), np_dtype, nbytes, src_tuple)
    def add_gguf(out_name, name):
        # ReaderTensor.shape = GGUF ne order (raw TI dims); writer writes reversed(tensor_shape) →
        # add_tensor_info must receive numpy order = reversed(reader .shape).
        ne = src_shape[name][::-1]
        dt = "f32" if src_dt[name] == "F32" else "f16"
        npx = np.dtype(np.float32 if dt == "f32" else np.float16)
        nb = int(np.prod(ne)) * npx.itemsize
        assert nb == nbytes_of(name), (out_name, name, ne, nb, nbytes_of(name))
        plan.append((out_name, ne, npx, nb, ("gguf", name)))

    add_gguf("token_embd.weight", "token_embd.weight")
    add_gguf("output.weight", "output.weight")
    add_gguf("fc.weight", "blk.43.nextn.feature_proj.weight")
    add_gguf("enc.output_norm.weight", "blk.43.nextn.feature_norm.weight")
    add_gguf("output_norm.weight", "blk.43.nextn.shared_head_norm.weight")
    add_gguf("output_hc_fn.weight", "blk.43.nextn.hc_head_fn.weight")
    add_gguf("output_hc_base.weight", "blk.43.nextn.hc_head_base.weight")
    add_gguf("output_hc_scale.weight", "blk.43.nextn.hc_head_scale.weight")
    for rest in BLK43_RENAMES:
        add_gguf(f"blk.0.{rest}", f"blk.43.{rest}")

    # official markov/conf from shard 74 (BF16 → F16)
    with open(SHARD74, "rb") as f:
        hlen = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(hlen))
    base = 8 + hlen
    OFF = {
        "model.mtp.markov_head.markov_w1.weight": "transpose",
        "model.mtp.markov_head.markov_w2.weight": "asis",
        "model.mtp.confidence_head.projection.weight": "asis",
    }
    for key, mode in OFF.items():
        meta = header[key]
        assert meta["dtype"] == "BF16", (key, meta["dtype"])
        shape = meta["shape"]
        b0, b1 = meta["data_offsets"]
        # writer packs dims reversed(tensor_shape) → tensor_shape here = numpy order.
        # w1 target GGUF ne {256,201216} (ne[0]=rank, get_rows rows contiguous) → numpy [201216,256] after transpose.
        # w2 official [201216,256] row-major memory already matches ne {256,201216} → numpy [201216,256], zero transpose.
        # conf official [1,4352] memory matches ne {4352,1} → numpy [1,4352], zero transpose.
        if key.endswith("markov_w1.weight"):
            assert shape == [256, 201216], shape
            np_shape = [201216, 256]
        elif key.endswith("markov_w2.weight"):
            assert shape == [201216, 256], shape
            np_shape = [201216, 256]
        else:
            assert shape == [1, 4352], shape
            np_shape = [1, 4352]
        nb = int(np.prod(np_shape)) * 2
        out = {"model.mtp.markov_head.markov_w1.weight": "markov_w1.weight",
               "model.mtp.markov_head.markov_w2.weight": "markov_w2.weight",
               "model.mtp.confidence_head.projection.weight": "conf_proj.weight"}[key]
        plan.append((out, np_shape, np.dtype(np.float16), nb,
                     ("official", key, mode, base + b0, base + b1)))

    assert len(plan) == 41, len(plan)
    assert len({p[0] for p in plan}) == 41

    w = GGUFWriter(OUT_PART, "dflash")
    # ---- metadata (M1-CONTRACT §2; REQUIRED 名册 = dflash.cpp dsv41 分支 :36-160) ----
    w.add_name("ERNIE 5.5 DFlash Draft (f16)")
    w.add_description("DFlash/DSpark sidecar draft for ERNIE 5.5; sources: ernie-5.5-draft-only-f16 + official mtp markov/conf")
    w.add_file_type(1)  # ALL_F16
    w.add_quantization_version(2)
    w.add_block_count(1)
    w.add_context_length(1048576)
    w.add_embedding_length(4096)
    w.add_vocab_size(201216)
    w.add_feed_forward_length(2048)
    w.add_head_count(64)
    w.add_head_count_kv(1)
    w.add_key_length(512)
    w.add_value_length(512)
    w.add_rope_dimension_count(64)
    w.add_rope_freq_base(8000000.0)
    w.add_rope_scaling_type(RopeScalingType.NONE)
    w.add_layer_norm_rms_eps(9.999999974752427e-07)
    w.add_expert_count(512)
    w.add_expert_used_count(10)
    w.add_expert_feed_forward_length([2048])
    w.add_expert_shared_count(1)
    w.add_expert_weights_scale(3.0)          # official config routed_scaling_factor（主干 GGUF 无此键）
    w.add_expert_weights_norm(True)
    w.add_expert_gating_func(ExpertGatingFuncType.SIGMOID)  # =2 真值（主干 GGUF=2；dsv41 分支的 SQRTSOFTPLUS 断言由 R 的 stage 分支放行）
    w.add_swiglu_clamp_exp([0.0])            # 主干无 clamp 语义
    w.add_sliding_window(128)
    w.add_q_lora_rank(1024)
    w.add_attention_output_group_count(8)
    w.add_attention_output_lora_rank(1024)
    w.add_attention_compress_ratios([0])
    w.add_hyper_connection_count(4)
    w.add_hyper_connection_sinkhorn_iterations(20)
    w.add_hyper_connection_epsilon(9.999999974752427e-07)  # f32(1e-6)，与主干一致
    w.add_hyper_connection_single_pass(True)
    w.add_expert_latent_length(n_expert_latent)  # stage_ernie REQUIRED (dflash.cpp:102); trunk truth 2048
    w.add_target_layers([41, 42, 43])        # +1 平移后（V4 惯例，RECON）
    w.add_block_size(7)
    w.add_sample_from_anchor(True)
    w.add_has_confidence_head(True)
    w.add_activation_situ_beta(situ_beta)
    w.add_activation_situ_linear_beta(situ_linear_beta)
    w.add_string("dflash.stage_variant", "ernie5_5")  # LLM_KV_DFLASH_STAGE_VARIANT = "%s.stage_variant"
    w.add_key_value(Keys.LLM.LOGIT_MULTIMAX.format(arch="dflash"), MULTIMAX,
                    GGUFValueType.ARRAY, GGUFValueType.FLOAT32)
    # tokenizer 全量复制自 draft-only-f16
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

    def bf16_to_f16(u16):
        f32 = (u16.astype(np.uint32) << 16).view(np.float32)
        return f32.astype(np.float16)

    src_f = open(SRC_DRAFT, "rb")
    off_f = open(SHARD74, "rb")
    t0 = time.time()
    cum = 0
    for out_name, ne, npx, nb, s in plan:
        pad()
        if s[0] == "gguf":
            _, name = s
            so = src[name].data_offset
            assert src[name].n_bytes == nb
            src_f.seek(so)
            remaining = nb
            while remaining > 0:
                chunk = src_f.read(min(remaining, 128 << 20))
                fout.write(chunk)
                remaining -= len(chunk)
        else:
            _, key, mode, b0, b1 = s
            assert b1 - b0 == nb // 2 * 2
            off_f.seek(b0)
            raw = np.frombuffer(off_f.read(b1 - b0), dtype=np.uint16)
            if mode == "transpose":
                arr = bf16_to_f16(raw.reshape(256, 201216).T)  # → vocab-major memory
                arr = np.ascontiguousarray(arr)
            else:
                arr = bf16_to_f16(raw)
            assert arr.nbytes == nb, (out_name, arr.nbytes, nb)
            arr.tofile(fout)
        cum += nb
        print(f"[{time.time()-t0:7.1f}s] {out_name:32s} {nb:14,d} B  cum={cum/1e9:6.2f} GB", flush=True)
    src_f.close()
    off_f.close()
    w.flush()
    w.close()
    os.replace(OUT_PART, OUT_FINAL)
    print(f"[done] {OUT_FINAL} {os.path.getsize(OUT_FINAL):,d} B in {time.time()-t0:.1f}s", flush=True)

if __name__ == "__main__":
    main()
