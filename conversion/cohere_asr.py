from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, gguf


def _is_cohere_asr_v2_checkpoint(dir_model: Path) -> bool:
    if not (dir_model / "config.json").is_file():
        return False
    with open(dir_model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    return config.get("model_type") == "cohere_asr_v2"


# the decoder is the text model, its width is the mmproj output width
@ModelBase.register_hparams_loader(_is_cohere_asr_v2_checkpoint)
def _load_cohere_asr_v2_hparams(dir_model: Path) -> dict[str, Any]:
    with open(dir_model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    config["text_config"] = config["decoder_config"]
    return config


@ModelBase.register("CohereAsrV2ForConditionalGeneration")
@ModelBase.example("CohereLabs/cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0")
class CohereAsrV2AudioModel(MmprojModel):
    has_vision_encoder = False
    has_audio_encoder = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._batch_norm_tensors: dict[int, dict[str, Tensor]] = {}

    def get_audio_config(self) -> dict[str, Any] | None:
        return self.global_config["encoder_config"]

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        enc = self.hparams_audio
        assert enc is not None
        assert enc["subsampling_factor"] == 8 and enc["subsampling_conv_kernel_size"] == 3 and enc["subsampling_conv_stride"] == 2
        assert enc["hidden_act"] == "silu" and enc["subsampling_act"] == "silu" and enc["qk_norm"]
        assert enc["rope_parameters"]["rope_type"] == "default" and enc["rope_parameters"]["rope_theta"] == 10000.0
        assert enc["feed_forward_residual_scale"] == 0.5

        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.COHERE_ASR_V2)
        self.gguf_writer.add_audio_num_mel_bins(enc["num_mel_bins"])
        self.gguf_writer.add_audio_attention_layernorm_eps(enc["rms_norm_eps"])
        self.gguf_writer.add_audio_subsampling_factor(enc["subsampling_factor"])
        self.gguf_writer.add_audio_conv_kernel_size(enc["conv_kernel_size"])

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # the checkpoint stores fb and window in bf16, the reference recomputes them in f32
        from transformers.audio_utils import mel_filter_bank
        fe = self.preprocessor_config["feature_extractor"]
        sr, n_fft = fe["sampling_rate"], fe["n_fft"]
        fb = mel_filter_bank(num_frequency_bins=n_fft // 2 + 1, num_mel_filters=fe["feature_size"], min_frequency=0.0,
                             max_frequency=sr / 2, sampling_rate=sr, norm="slaney", mel_scale="slaney", dtype=np.float32)
        yield self.format_tensor_name(gguf.MODEL_TENSOR.A_ENC_MEL_FILTERS, suffix=""), torch.from_numpy(np.ascontiguousarray(fb.T))
        yield self.format_tensor_name(gguf.MODEL_TENSOR.A_ENC_WINDOW, suffix=""), torch.hann_window(fe["win_length"], periodic=False)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if new_name.startswith(("a.conv1d.", "a.mel_filters", "a.window")) or ".conv_dw." in new_name or new_name.endswith(".bias"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        # the decoder goes to the text model, aux_ctc is the word timestamp head (not supported)
        if name == "transf_decoder._decoder.encoder_bridge.weight":
            return name, gen
        if not name.startswith("encoder.") or name.endswith(".num_batches_tracked"):
            return None
        return name, gen

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # fold running_mean, running_var and eps into weight and bias
        if ".conv.batch_norm." in name:
            assert bid is not None
            bn = self._batch_norm_tensors.setdefault(bid, {})
            bn[name.rsplit(".", 1)[-1]] = data_torch
            if len(bn) < 4:
                return
            a = bn["weight"] / torch.sqrt(bn["running_var"] + 1e-5)
            b = bn["bias"] - bn["running_mean"] * a
            del self._batch_norm_tensors[bid]
            prefix = f"encoder.layers.{bid}.conv.batch_norm"
            yield from super().modify_tensors(a, f"{prefix}.weight", bid)
            yield from super().modify_tensors(b, f"{prefix}.bias", bid)
            return

        if name.startswith("encoder.pre_encode.conv.") and name.endswith(".bias"):
            data_torch = data_torch.reshape(1, -1, 1, 1)
        if ".conv.depthwise_conv.weight" in name:
            assert data_torch.shape[1] == 1
            data_torch = data_torch.squeeze(1)
        if ".conv.pointwise_conv" in name and name.endswith(".weight"):
            assert data_torch.shape[2] == 1
            data_torch = data_torch.squeeze(2)

        yield from super().modify_tensors(data_torch, name, bid)
