from __future__ import annotations

import json

import torch

from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, TextModel, gguf, logger

# matches gamma01.data.format_chat_example: <|bos|> then one <|role|>\ncontent<|end|>\n segment per message,
# generation prompt ends with <|assistant|>\n, a finished conversation ends with <|eos|>
CHAT_TEMPLATE = """<|bos|>{%- for message in messages -%}
{%- if message.role == 'system' %}<|system|>
{{ message.content }}<|end|>
{% elif message.role == 'user' %}<|user|>
{{ message.content }}<|end|>
{% elif message.role == 'assistant' %}<|assistant|>
{{ message.content }}<|end|>
{% endif -%}
{%- endfor -%}
{%- if add_generation_prompt %}<|assistant|>
{% else %}<|eos|>{% endif -%}"""


@ModelBase.register("Gamma01ForCausalLM")
@ModelBase.example("cobwebAI/gamma-edge-32k-sft")
class Gamma01Model(TextModel):
    model_arch = gguf.MODEL_ARCH.GAMMA01

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        # default chat template; overridden if the tokenizer ships one
        self.gguf_writer.add_chat_template(CHAT_TEMPLATE)

        hparams = self.hparams
        if hparams.get("router_score_func", "sigmoid") != "sigmoid":
            raise ValueError("gamma01 conversion only supports sigmoid expert gating")
        if hparams.get("qk_rope_head_dim") is None or hparams["qk_rope_head_dim"] % 2:
            raise ValueError("gamma01 requires an even qk_rope_head_dim")

    def _is_swa_layer(self, bid: int) -> bool:
        hparams = self.hparams
        sliding_window = hparams.get("sliding_window", 0)
        interval = hparams.get("global_layer_interval", 1)
        if sliding_window <= 0 or interval <= 1:
            return False
        # mirror Gamma01Config.layer_schedule: every interval-th layer and the final layer are global
        is_global = ((bid + 1) % interval == 0) or (bid == hparams.get("n_layers", 0) - 1)
        return not is_global

    def get_vocab_base_pre(self, tokenizer) -> str:
        # gamma01 ships the qwen2 regex (single digits included) plus a redundant Digits stage,
        # so pin the pre-tokenizer to qwen2 instead of the hash table in base.py
        with open(self.dir_model / "tokenizer.json", encoding="utf-8") as f:
            pre_tokenizer = json.load(f).get("pre_tokenizer", {})
        stages = pre_tokenizer.get("pretokenizers", [pre_tokenizer])
        pattern = next((stage.get("pattern", {}).get("Regex") for stage in stages if stage.get("pattern")), None)
        expected = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
        assert pattern == expected, f"gamma01 conversion expects the qwen2 pre-tokenizer regex, got {pattern!r}"
        return "qwen2"

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        hparams = self.hparams

        # translate gamma01 config keys to the names the base class understands
        hparams["hidden_size"] = hparams["d_model"]
        # dense layers run (n_shared_experts + top_k) expert-sized SwiGLU blocks fused into one
        hparams["intermediate_size"] = (hparams["n_shared_experts"] + hparams["top_k"]) * hparams["d_ff"]
        hparams["max_position_embeddings"] = hparams["max_seq_len"]
        # MLA caches one latent KV head shared by all query heads
        hparams["num_key_value_heads"] = 1
        hparams["num_experts_per_tok"] = hparams["top_k"]
        hparams.pop("head_dim", None)

        super().set_gguf_parameters()

        kv_lora_rank = hparams["kv_lora_rank"]
        self.gguf_writer.add_leading_dense_block_count(hparams["first_k_dense_layers"])
        self.gguf_writer.add_vocab_size(hparams["vocab_size"])
        # note: gamma01 using MLA converts into MQA with larger heads, then decompresses to MHA
        self.gguf_writer.add_kv_lora_rank(kv_lora_rank)
        self.gguf_writer.add_key_length(kv_lora_rank + hparams["qk_rope_head_dim"])
        self.gguf_writer.add_value_length(kv_lora_rank)
        self.gguf_writer.add_key_length_mla(hparams["qk_nope_head_dim"] + hparams["qk_rope_head_dim"])
        self.gguf_writer.add_value_length_mla(hparams["v_head_dim"])
        self.gguf_writer.add_rope_dimension_count(hparams["qk_rope_head_dim"])

        self.gguf_writer.add_expert_feed_forward_length(hparams["d_ff"])
        self.gguf_writer.add_expert_shared_count(hparams["n_shared_experts"])
        self.gguf_writer.add_expert_weights_scale(hparams["routed_scaling_factor"])
        # top-k sigmoid scores are renormalized before the routed scaling factor is applied
        self.gguf_writer.add_expert_weights_norm(True)

        if hparams.get("sliding_window", 0) > 0:
            self.gguf_writer.add_sliding_window(hparams["sliding_window"])
            self.gguf_writer.add_sliding_window_pattern(
                [self._is_swa_layer(il) for il in range(hparams["n_layers"])]
            )

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # skip lm_head.weight if tie_word_embeddings is True
        if self.hparams.get("tie_word_embeddings", False) and name == "lm_head.weight":
            logger.info("Skipping tied output layer 'lm_head.weight' (will use embed_tokens.weight)")
            return

        if name == "embed_tokens.weight":
            yield from super().modify_tensors(data_torch, "model.embed_tokens.weight", bid)
            return
        if name == "norm.weight":
            yield from super().modify_tensors(data_torch, "model.norm.weight", bid)
            return

        # routed expert weights are stored transposed per expert: [expert, in, out]
        if name.endswith(".moe.w_gate_up"):
            assert bid is not None
            gate_up = data_torch.transpose(1, 2)
            gate, up = gate_up.chunk(2, dim=1)
            yield from super().modify_tensors(gate.contiguous(), f"model.layers.{bid}.mlp.experts.gate_proj.weight", bid)
            yield from super().modify_tensors(up.contiguous(), f"model.layers.{bid}.mlp.experts.up_proj.weight", bid)
            return
        if name.endswith(".moe.w_down"):
            assert bid is not None
            yield from super().modify_tensors(
                data_torch.transpose(1, 2).contiguous(), f"model.layers.{bid}.mlp.experts.down_proj.weight", bid
            )
            return

        # fused SwiGLU gate/up projections on the dense leading layers and the shared expert
        if name.endswith(".mlp.gate_up_proj.weight"):
            assert bid is not None
            gate, up = data_torch.chunk(2, dim=0)
            yield from super().modify_tensors(gate, f"model.layers.{bid}.mlp.gate_proj.weight", bid)
            yield from super().modify_tensors(up, f"model.layers.{bid}.mlp.up_proj.weight", bid)
            return
        if name.endswith(".moe.expert_bias"):
            assert bid is not None
            # the checkpoint name has no .bias suffix, add it so the mapped tensor keeps it
            yield from super().modify_tensors(data_torch, f"model.layers.{bid}.mlp.gate.expert_bias.bias", bid)
            return
        if name.endswith(".moe.shared_expert.gate_up_proj.weight"):
            assert bid is not None
            gate, up = data_torch.chunk(2, dim=0)
            yield from super().modify_tensors(gate, f"model.layers.{bid}.mlp.shared_experts.gate_proj.weight", bid)
            yield from super().modify_tensors(up, f"model.layers.{bid}.mlp.shared_experts.up_proj.weight", bid)
            return
        if name.endswith(".moe.shared_expert.down_proj.weight"):
            assert bid is not None
            yield from super().modify_tensors(data_torch, f"model.layers.{bid}.mlp.shared_experts.down_proj.weight", bid)
            return
        if name.endswith(".moe.gate.weight"):
            assert bid is not None
            yield from super().modify_tensors(data_torch, f"model.layers.{bid}.mlp.gate.weight", bid)
            return

        # MLA absorption: split kv_b_proj into k_b (transposed) and v_b
        if name.endswith(".self_attn.kv_b_proj.weight"):
            assert bid is not None
            n_head = self.hparams["n_heads"]
            v_head_dim = self.hparams["v_head_dim"]
            qk_nope_head_dim = self.hparams["qk_nope_head_dim"]

            assert data_torch.shape[0] == n_head * (v_head_dim + qk_nope_head_dim)

            kv_b = data_torch.view(n_head, v_head_dim + qk_nope_head_dim, data_torch.shape[-1])
            k_b, v_b = torch.split(kv_b, [qk_nope_head_dim, v_head_dim], dim=1)
            k_b = k_b.transpose(1, 2)

            yield from super().modify_tensors(k_b.contiguous(), f"model.layers.{bid}.self_attn.k_b_proj.weight", bid)
            yield from super().modify_tensors(v_b.contiguous(), f"model.layers.{bid}.self_attn.v_b_proj.weight", bid)
            return

        # remaining tensors keep their names, just move under the canonical model. prefix
        if name.startswith("layers."):
            name = "model." + name

        yield from super().modify_tensors(data_torch, name, bid)
