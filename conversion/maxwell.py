from __future__ import annotations

import re

from pathlib import Path

from typing import Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf, logger


@ModelBase.register("MaxwellMoeForCausalLM")
@ModelBase.example("maxwell-model/Maxwell-V1-Flash")
class MaxwellMoeModel(TextModel):
    """Maxwell-V1.0-Flash.

    MoE backbone (256 routed / 12 active + 2 shared experts) with manifold
    constrained hyper-connections (4 residual streams, Sinkhorn-Knopp) and
    block sparse GQA with a learned indexer (prefix + local + top-k remote
    128 token blocks).
    """

    model_arch = gguf.MODEL_ARCH.MAXWELL_MOE

    _experts: list[dict[str, Tensor]] | None = None
    _alphas: list[dict[str, Tensor]] | None = None
    _mtp_proj: dict[str, Tensor] | None = None


    def get_vocab_base_pre(self, tokenizer) -> str:
        # tokenizer.json splits newline, Han and SEA script runs before the o200k rule; llama.cpp has a
        # dedicated pre type for that sequence (LLAMA_VOCAB_PRE_TYPE_MAXWELL_MOE)
        return "maxwell-moe"

    def set_vocab(self):
        self._set_vocab_gpt2()
        # the reference tokenizer prepends BOS (<s>) to every prompt
        self.gguf_writer.add_add_bos_token(True)
        # turns end on <|maxwell_end|> (generation_config eos is [2, 200001]);
        # llama.cpp maps tokenizer.ggml.eot_token_id to a stop token
        self.gguf_writer.add_eot_token_id(200001)
        # the checkpoint ships a vision template (image/video tokens this model does not have)
        tpl = (Path(__file__).resolve().parents[1] / "models" / "templates" / "Maxwell-V1-Flash.jinja")
        self.gguf_writer.add_chat_template(tpl.read_text(encoding="utf-8"))

    def set_gguf_parameters(self):
        n_nextn = self.hparams.get("mtp_num_layers", 0) or 0
        self.block_count = self.hparams["num_hidden_layers"] + n_nextn
        super().set_gguf_parameters()
        if n_nextn:
            self.gguf_writer.add_nextn_predict_layers(n_nextn)

        hp = self.hparams

        self.gguf_writer.add_key_length(hp["attention_head_size"])
        self.gguf_writer.add_value_length(hp["attention_head_size"])
        self.gguf_writer.add_layer_norm_rms_eps(hp["rms_norm_eps"])
        self.gguf_writer.add_vocab_size(hp["vocab_size"])

        # MoE
        self.gguf_writer.add_expert_count(hp["num_experts"])
        self.gguf_writer.add_expert_used_count(hp["num_experts_per_tok"])
        self.gguf_writer.add_expert_feed_forward_length(hp["moe_intermediate_size"])
        self.gguf_writer.add_expert_shared_feed_forward_length(hp["shared_expert_intermediate_size"])
        # the reference builds one shared expert (modeling_maxwell_moe.py, num_shared_experts = 1)
        self.gguf_writer.add_expert_shared_count(hp.get("num_shared_experts", 1))
        self.gguf_writer.add_leading_dense_block_count(len(hp["mlp_only_layers"]))
        self.gguf_writer.add_expert_gating_func(gguf.ExpertGatingFuncType.SIGMOID)
        # the reference renormalizes the selected sigmoid scores and applies no scale
        self.gguf_writer.add_expert_weights_norm(True)
        self.gguf_writer.add_expert_weights_scale(1.0)

        # block sparse GQA indexer
        self.gguf_writer.add_indexer_head_count(hp["block_sparse_gqa_indexer_n_heads"])
        self.gguf_writer.add_indexer_key_length(hp["block_sparse_gqa_indexer_head_dim"])
        self.gguf_writer.add_indexer_top_k(hp["block_sparse_gqa_topk_blocks"])
        self.gguf_writer.add_indexer_block_size(hp["block_sparse_gqa_block_size"])
        self.gguf_writer.add_indexer_local_blocks(
            hp["block_sparse_gqa_local_window_size"] // hp["block_sparse_gqa_block_size"])
        self.gguf_writer.add_indexer_prefix_blocks(
            hp["block_sparse_gqa_prefix_window_size"] // hp["block_sparse_gqa_block_size"])
        # query positions below this attend dense (model card: dense-GQA prefix); not in config.json
        self.gguf_writer.add_indexer_dense_prefix_tokens(hp.get("block_sparse_gqa_dense_prefix_tokens", 16384))
        self.gguf_writer.add_indexer_types([True] * hp["num_hidden_layers"])

        # mHC
        self.gguf_writer.add_hyper_connection_count(hp["num_residual_streams"])
        self.gguf_writer.add_hyper_connection_sinkhorn_iterations(hp["mhc_sinkhorn_iterations"])
        self.gguf_writer.add_hyper_connection_epsilon(1e-6)

    def _hc_scale(self, bid: int, kind: str, alpha: str, data: Tensor) -> Iterable[tuple[str, Tensor]]:
        assert bid is not None
        if self._alphas is None:
            self._alphas = [{} for _ in range(self.hparams["num_hidden_layers"] + (self.hparams.get("mtp_num_layers", 0) or 0))]
        slot = f"{kind}.{alpha}"
        self._alphas[bid][slot] = data.reshape(1)
        if len([k for k in self._alphas[bid] if k.startswith(kind)]) == 3:
            parts = [self._alphas[bid].pop(f"{kind}.{a}") for a in ("alpha_pre", "alpha_post", "alpha_res")]
            scale = torch.cat(parts).to(torch.float32)
            t = gguf.MODEL_TENSOR.HC_ATTN_SCALE if kind == "attn" else gguf.MODEL_TENSOR.HC_FFN_SCALE
            yield (self.format_tensor_name(t, bid), scale)
        return

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # normalize MTP layer names onto model.layers.{n_layer + i}.* so tensor_mapping handles them
        mtp = re.match(r"mtp_layers\.(\d+)\.(.+)", name)
        if mtp is not None:
            il = self.hparams["num_hidden_layers"] + int(mtp.group(1))
            rest = mtp.group(2)
            if rest.startswith("decoder_layer."):
                rest = rest[len("decoder_layer."):]
            if rest in ("e_proj.weight", "h_proj.weight"):
                assert self.hparams.get("mtp_num_layers", 1) == 1, "MTP e/h projection fusion assumes one MTP layer"
                if self._mtp_proj is None:
                    self._mtp_proj = {}
                self._mtp_proj[rest] = data_torch
                if len(self._mtp_proj) < 2:
                    return
                # the MTP block adds e_proj(embed) and h_proj(hidden) per stream: one [2*in, out] matmul
                fused = torch.cat([self._mtp_proj.pop("e_proj.weight"), self._mtp_proj.pop("h_proj.weight")], dim=1)
                yield (self.format_tensor_name(gguf.MODEL_TENSOR.NEXTN_EH_PROJ, il), fused.contiguous())
                return
            name = f"model.layers.{il}.{rest}"
            bid = il

        # bare hc_head parameters have no .weight suffix and stay F32
        if re.search(r"(?:^model\.|^model\.layers\.\d+\.)hc_head\.hc_head_(?:fn|base|scale)$", name):
            yield (self.map_tensor_name(f"{name}.weight"), data_torch.to(torch.float32))
            return

        m = re.match(r"model\.layers\.(\d+)\.(.+)", name)
        if m is not None:
            il, rest = int(m.group(1)), m.group(2)
            assert bid == il

            hc_alpha = re.match(r"(self_attn_hyper_connection|mlp_hyper_connection)\.(alpha_pre|alpha_post|alpha_res)$", rest)
            if hc_alpha is not None:
                kind = "attn" if hc_alpha.group(1) == "self_attn_hyper_connection" else "ffn"
                yield from self._hc_scale(il, kind, hc_alpha.group(2), data_torch)
                return

            if rest in ("self_attn_hyper_connection.bias", "mlp_hyper_connection.bias"):
                # GGUF stores hc_*_base as .weight in F32
                base_name = name[:-len(".bias")] + ".base.weight"
                yield (self.map_tensor_name(base_name), data_torch.to(torch.float32))
                return

            if rest == "block_sparse_moe.expert_bias":
                yield (self.map_tensor_name(f"{name}.bias"), data_torch.to(torch.float32))
                return

            mexp = re.match(r"block_sparse_moe\.experts\.(\d+)\.(w1|w2|w3)\.weight$", rest)
            if mexp is not None:
                n_experts = self.hparams["num_experts"]
                if self._experts is None:
                    self._experts = [{} for _ in range(self.hparams["num_hidden_layers"] + (self.hparams.get("mtp_num_layers", 0) or 0))]
                self._experts[il][rest] = data_torch
                if len(self._experts[il]) < n_experts * 3:
                    return
                if self.fuse_gate_up_exps:
                    gate_up = torch.stack([
                        torch.cat([
                            self._experts[il].pop(f"block_sparse_moe.experts.{e}.w1.weight"),
                            self._experts[il].pop(f"block_sparse_moe.experts.{e}.w3.weight"),
                        ], dim=0)
                        for e in range(n_experts)
                    ], dim=0)  # [n_expert, 2*n_out, n_in]
                    yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_GATE_UP_EXP, il), gate_up.contiguous())
                    down = torch.stack([
                        self._experts[il].pop(f"block_sparse_moe.experts.{e}.w2.weight")
                        for e in range(n_experts)
                    ], dim=0)  # [n_expert, n_out, n_in]
                    yield (self.format_tensor_name(gguf.MODEL_TENSOR.FFN_DOWN_EXP, il), down.contiguous())
                else:
                    for proj, tn in (("w1", gguf.MODEL_TENSOR.FFN_GATE_EXP),
                                     ("w3", gguf.MODEL_TENSOR.FFN_UP_EXP),
                                     ("w2", gguf.MODEL_TENSOR.FFN_DOWN_EXP)):
                        stacked = torch.stack([
                            self._experts[il].pop(f"block_sparse_moe.experts.{e}.{proj}.weight")
                            for e in range(n_experts)
                        ], dim=0)  # [n_expert, n_out, n_in]
                        # llama.cpp layout is [n_in, n_out, n_expert]
                        yield (self.format_tensor_name(tn, il), stacked.contiguous())
                return

        yield (self.map_tensor_name(name), data_torch)

    def prepare_tensors(self):
        super().prepare_tensors()
        if self._experts is not None:
            left = [n for layer in self._experts for n in layer]
            if left:
                raise ValueError(f"unprocessed experts: {left[:4]}")
        if self._alphas is not None:
            left = [n for layer in self._alphas for n in layer]
            if left:
                raise ValueError(f"unprocessed hyper-connection alphas: {left[:4]}")
