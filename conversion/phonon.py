from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf, logger
from .pockettts import PocketTTSMmprojModel, PocketTTSModel, _load_safetensors

# Phonon (Gradium) is built on pocket-tts, the pocket-tts code paths are reused.
# Differences with pocket-tts:
# - the checkpoint has a config.json, and the conditioners have longer tensor names
# - a constant condition (num_speakers + duration_delta) is added to every audio latent row (audio BOS and generated latents)
#   it is folded into the <|audio_bos|> row, and into a bias of input_linear for the generated latents
# - there is no voice encoder, a voice is a precomputed speaker_wavs, projected by speaker_wavs.output_proj
# - the time embedding of the flow net ends with a real RMSNorm, not the variance one of pocket-tts
# - the end-of-speech threshold is different

_ARCH = "GradiumPhononTTSForConditionalGeneration"
_COND = "flow_lm.condition_provider.conditioners."


def _read_config(dir_model: Path) -> dict[str, Any] | None:
    path = dir_model / "config.json"
    if not path.is_file():
        return None
    with open(path, "r", encoding="utf-8") as f:
        config = json.load(f)
    return config if isinstance(config, dict) and _ARCH in (config.get("architectures") or []) else None


@ModelBase.register_hparams_loader(lambda dir_model: _read_config(dir_model) is not None)
def _load_hparams(dir_model: Path) -> dict[str, Any]:
    config = _read_config(dir_model)
    assert config is not None
    logger.info("gguf: detected a phonon checkpoint")

    # mtmd hardcodes the mimi decoder of pocket-tts
    mimi = config["mimi"]
    if mimi["ratios"] != [6, 5, 4] or mimi["transformer_context"] != 250 or mimi["frame_rate"] != 12.5:
        raise NotImplementedError("unsupported mimi decoder")
    if config["flow_head_config"].get("flow_type", "lsd") != "lsd":
        raise NotImplementedError(f"unsupported flow head {config['flow_head_config']['flow_type']!r}")

    return {
        **config,
        # extra row for <|audio_bos|>, see PocketTTSModel._embd_table()
        "vocab_size": config["vocab_size"] + 1,
        "audio_config": {
            "num_hidden_layers": mimi["transformer_num_layers"],
            "hidden_size": mimi["transformer_d_model"],
            "intermediate_size": mimi["transformer_dim_feedforward"],
            "num_attention_heads": mimi["transformer_num_heads"],
        },
    }


def _condition(tensors: dict[str, Callable[[], Tensor]], config: dict[str, Any]) -> Tensor:
    # sum of the conditions, see get_condition_embeds() in the reference
    def w(name: str) -> Tensor:
        return tensors[_COND + name]().float()

    cond = w("num_speakers.embed.weight")[config["num_speakers"]] @ w("num_speakers.output_proj.weight").T
    half = config["duration_delta_embedding_dim"] // 2
    exponents = torch.arange(half, dtype=torch.float32) / (half - 1)
    phases = config["duration_delta_scale"] * config["duration_delta"] / config["duration_delta_max_period"] ** exponents
    return cond + torch.cat([phases.cos(), phases.sin()]) @ w("duration_delta.output_proj.weight").T


class _PhononTensors(ModelBase):
    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if name.startswith("flow_lm.flow.w_s_t.") or name.endswith(".learnt_padding"):
            return None # training only
        if name == _COND + "transcript_in_segment.embed.weight":
            name = "flow_lm.conditioner.embed.weight"
        return super().filter_tensors((name, gen))


@ModelBase.register(_ARCH)
@ModelBase.example("gradium/phonon-31m-en")
class PhononTTSModel(_PhononTensors, PocketTTSModel):
    model_arch = gguf.MODEL_ARCH.POCKETTTS

    def set_vocab(self):
        super().set_vocab()
        # the text preparation of the checkpoint, its language is the default of a single-language checkpoint
        template_path = Path(__file__).parent.parent / "models" / "templates" / "gradium-Phonon-tts.jinja"
        with open(template_path, "r", encoding="utf-8") as f:
            template = f.read()
        languages = self.hparams.get("languages") or []
        if len(languages) == 1:
            default = '{%- set default_language = "" -%}'
            assert default in template
            template = template.replace(default, f'{{%- set default_language = "{languages[0]}" -%}}')
        self.gguf_writer.add_chat_template([{"name": "tts", "template": template}])

    def _embd_table(self, embed: Tensor) -> Tensor:
        table = super()._embd_table(embed)
        # the last row is <|audio_bos|>, it gets the condition like the generated latents
        cond = _condition(self.model_tensors, self.hparams).to(table.dtype)
        return torch.cat([table[:-1], table[-1:] + cond], dim=0)


@ModelBase.register(_ARCH)
@ModelBase.example("gradium/phonon-31m-en")
class PhononTTSMmprojModel(_PhononTensors, PocketTTSMmprojModel):
    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_gen_audio_eos_threshold(self.global_config["eos_threshold"])
        self.gguf_writer.add_gen_audio_flow_time_rms_norm(self.global_config["flow_lm"].get("time_rms_norm") == "rms")
        self.gguf_writer.add_gen_audio_default_voice("default")

    def gen_model_variant(self) -> str:
        return "phonon"

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # a voice is speaker_wavs [1, n_embd_spk, n_frames], the backbone takes it through speaker_wavs.output_proj
        paths = {"default": self.dir_model / "default-voice.safetensors"}
        paths.update({path.stem: path for path in sorted((self.dir_model / "voices").glob("*.safetensors"))})
        paths = {name: path for name, path in paths.items() if path.is_file()}
        if not paths:
            return
        proj_name = _COND + "speaker_wavs.output_proj.weight"
        proj = _load_safetensors(self.dir_model / "model.safetensors", (proj_name,))[proj_name].float()
        for name, path in paths.items():
            wavs = _load_safetensors(path, ("speaker_wavs",))["speaker_wavs"].float()
            logger.info(f"voice {name}: {wavs.shape[-1]} frames")
            yield (f"voice.{name}", wavs[0].T @ proj.T)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "flow_lm.input_linear.weight":
            cond = _condition(self.model_tensors, self.global_config)
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_GEN_INPUT_LINEAR, suffix=".bias"), cond)
        yield from super().modify_tensors(data_torch, name, bid)
