from __future__ import annotations

# Adapted from the Xylolabs Aion port; attribution and MIT notice: src/models/aion.cpp.

import math

from .base import ModelBase, TextModel, gguf, logger


@ModelBase.register("AionInstructForCausalLM")
@ModelBase.example("microsoft/Aion-1.0-Instruct-2.3B")
class AionModel(TextModel):
    model_arch = gguf.MODEL_ARCH.AION

    def set_gguf_parameters(self) -> None:
        hparams = self.hparams
        if not isinstance(hparams.get("sliding_window"), int) or hparams["sliding_window"] <= 0:
            raise ValueError("aion: sliding_window must be a positive integer")
        if hparams.get("attention_bias", False):
            raise ValueError("aion: attention_bias is not supported")
        if hparams.get("hidden_act", "silu") != "silu":
            raise ValueError("aion: hidden_act must be silu")

        layer_types: list[str] = hparams["layer_types"]
        if len(layer_types) != hparams["num_hidden_layers"]:
            raise ValueError("aion: layer_types must name every layer")
        if set(layer_types) - {"sliding_attention", "full_attention"}:
            raise ValueError(f"aion: unknown layer type in {sorted(set(layer_types))}")
        if "sliding_attention" not in layer_types:
            raise ValueError("aion: at least one sliding_attention layer is required")

        # the base writes the YaRN keys from rope_parameters.full_attention and
        # rope.freq_base_swa from rope_parameters.sliding_attention; the runtime applies
        # plain RoPE to the sliding layers, so nothing else may be configured for them
        swa_rope = self.rope_parameters.get("sliding_attention", {})
        if swa_rope.get("rope_type", "default") != "default":
            raise ValueError("aion: only plain RoPE is supported on the sliding-window layers")
        full_rope = self.rope_parameters.get("full_attention", {})
        if full_rope.get("rope_type") not in ("default", "yarn"):
            raise ValueError("aion: full_attention requires default or yarn RoPE")
        for layer, rope in (("sliding_attention", swa_rope), ("full_attention", full_rope)):
            if "rope_theta" not in rope:
                raise ValueError(f"aion: {layer} requires an explicit rope_theta")
            theta = rope["rope_theta"]
            if not math.isfinite(theta) or theta <= 0:
                raise ValueError("aion: rope_theta must be finite and positive")
        if full_rope.get("rope_type") == "yarn":
            if (full_rope.get("truncate", True) is not True
                    or full_rope.get("attention_factor") is not None
                    or full_rope.get("attn_factor") is not None):
                raise ValueError("aion: YaRN with truncate=false or an explicit attention_factor is not supported")
            factor = full_rope.get("factor", 0.0)
            if not math.isfinite(factor) or factor < 1.0:
                raise ValueError("aion: YaRN factor must be finite and at least 1")
            orig_ctx = full_rope.get("original_max_position_embeddings", 0)
            if not isinstance(orig_ctx, int) or orig_ctx <= 0:
                raise ValueError("aion: original_max_position_embeddings must be a positive integer")

        super().set_gguf_parameters()
        self.gguf_writer.add_sliding_window(hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([t == "sliding_attention" for t in layer_types])
        logger.info(f"gguf: {layer_types.count('sliding_attention')} of {len(layer_types)} layers use the sliding window")
