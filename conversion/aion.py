from __future__ import annotations

from .base import ModelBase, gguf
from .qwen import Qwen3Model


@ModelBase.register("AionInstructForCausalLM", "Y2kSwaForCausalLM")
@ModelBase.example("microsoft/Aion-1.0-Instruct-2.3B", "GeneralReasoning/Relic-Y2K-20B-Chat")
class AionModel(Qwen3Model):
    model_arch = gguf.MODEL_ARCH.AION

    def set_vocab(self):
        self._set_vocab_gpt2()

    def set_gguf_parameters(self):
        super().set_gguf_parameters()

        layer_types = self.hparams["layer_types"]
        if any(layer_type not in ("full_attention", "sliding_attention") for layer_type in layer_types):
            raise ValueError("Unsupported Aion attention layer type")
        if self.rope_parameters["sliding_attention"].get("rope_type", "default") != "default":
            raise ValueError("Aion sliding attention requires unscaled RoPE")

        self.gguf_writer.add_sliding_window(self.hparams["sliding_window"])
        self.gguf_writer.add_sliding_window_pattern([layer_type == "sliding_attention" for layer_type in layer_types])
