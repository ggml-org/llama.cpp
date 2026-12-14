from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf, logger
from .qwen import Qwen3_5MoeTextModel
from .qwen3vl import Qwen3ASRMmprojModel
from .qwenvl import Qwen25AudioModel

# Fish Audio Realtime1-Mini thinker: speech in, text out
# same arch name as Drama 3 (FishOmniModel), but it has an audio encoder and no audio decoder
# text model: Qwen3.5-MoE with MTP
# mmproj: Qwen3-Omni audio tower, with RoPE and a causal sliding window instead of the position embedding


def _is_fish_realtime_thinker(dir_model: Path) -> bool:
    if not (dir_model / "config.json").is_file():
        return False
    with open(dir_model / "config.json", encoding="utf-8") as f:
        cfg = json.load(f)
    return (
        cfg.get("model_type") == "fish_omni"
        and cfg.get("audio_decoder_config") is None
        and (cfg.get("audio_encoder_config") or {}).get("model_type") == "fish_qwen3_audio_encoder"
    )


@ModelBase.register_hparams_loader(_is_fish_realtime_thinker)
def _load_fish_realtime_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected Fish Realtime1 thinker checkpoint")
    hparams = ModelBase.load_hparams(dir_model, False, guess=False)
    hparams["architectures"] = ["FishRealtimeThinkerModel"]
    return hparams


@ModelBase.register("FishRealtimeThinkerModel")
@ModelBase.example("fishaudio/realtime1-mini-thinker")
class FishRealtimeThinkerTextModel(Qwen3_5MoeTextModel):
    model_arch = gguf.MODEL_ARCH.QWEN35MOE

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        if item[0].startswith("audio_encoder."):
            return None
        return super().filter_tensors(item)


@ModelBase.register("FishRealtimeThinkerModel")
@ModelBase.example("fishaudio/realtime1-mini-thinker")
class FishRealtimeThinkerMmprojModel(Qwen3ASRMmprojModel):
    def get_audio_config(self) -> dict[str, Any] | None:
        return self.global_config["audio_encoder_config"]

    def set_gguf_parameters(self):
        Qwen25AudioModel.set_gguf_parameters(self)
        assert self.hparams_audio is not None
        cfg = self.hparams_audio
        if cfg["pe_mode"] != "rope" or cfg["attention_segment_mode"] != "sample" or cfg.get("first_layer_attention_window_size") is not None:
            raise ValueError("Fish Realtime1: unsupported audio encoder config")
        left, right = cfg["attention_window_size"]
        if right != 0 or left <= 0:
            raise ValueError(f"Fish Realtime1: expected a causal attention window, got {cfg['attention_window_size']}")
        self.gguf_writer.add_clip_audio_projector_type(gguf.VisionProjectorType.FISH_RT_A)
        # the window counts the current token too
        self.gguf_writer.add_audio_window_size(left + 1)

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # RoPE, no position embedding
        return iter(())

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if not name.startswith("audio_encoder."):
            return None
        return super().filter_tensors((name.replace("audio_encoder.", "audio_tower.", 1), gen))
