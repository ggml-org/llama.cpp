from __future__ import annotations

import json
import math

from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf, logger
from .qwen import Qwen3_5TextModel
from .qwen3vl import Qwen3OmniMmprojModel, Qwen3OmniMoeTextModel, Qwen3VLVisionModel
from .qwen4exp import Qwen4ExpTextModel, Qwen4ExpVisionModel


def _is_clef_checkpoint(dir_model: Path) -> bool:
    return (dir_model / "joint_head_config.json").is_file() and (dir_model / "config.json").is_file()


@ModelBase.register_hparams_loader(_is_clef_checkpoint)
def _load_clef_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected Clef checkpoint")
    hparams = ModelBase.load_hparams(dir_model, False, guess=False)
    # clef-omni has the same head on the Qwen3-Omni thinker, clef-2 on Qwen4 MoE
    arch = (hparams.get("architectures") or [""])[0]
    if "thinker_config" in hparams:
        hparams["architectures"] = ["ClefOmniModel"]
    elif arch.startswith("Qwen4"):
        hparams["architectures"] = ["Clef2Model"]
    else:
        hparams["architectures"] = ["ClefModel"]
    with open(dir_model / "joint_head_config.json", encoding="utf-8") as f:
        hparams["decision"] = json.load(f)
    return hparams


class _ClefHeadMixin:
    # the joint schema head, on top of the text model of the class that uses this mixin

    # prompt follows joint_schema_model.py of the model repo
    _SYSTEM_PROMPT = (
        "Read the complete state and schema. Decide every field jointly. Each answer "
        "must be exactly one of that field's allowed options."
    )
    # torch.nn.LayerNorm default, used by the head
    _HEAD_NORM_EPS = 1e-5
    # clef-omni puts a newline after each image, clef after all of them
    _NEWLINE_PER_IMAGE = False
    _DECISION_TYPE = gguf.DecisionType.CLEF

    model_arch: gguf.MODEL_ARCH
    hparams: dict[str, Any]
    block_count: int
    gguf_writer: gguf.GGUFWriter
    dir_model: Path
    format_tensor_name: Callable[..., str]
    map_tensor_name: Callable[..., str]

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        head = self.hparams["decision"]
        self._n_routing = head["routing_layers"]
        # the head blocks are named dec.blk.N, routing blocks first
        self.tensor_map = gguf.get_tensor_name_map(self.model_arch, max(self.block_count, self._n_routing + head["layers"]))
        self._scales: dict[str, float] = {}

    def set_vocab(self):
        super().set_vocab()  # ty: ignore[missing-attribute]
        self.gguf_writer.add_chat_template([{"name": "systemone", "template": self._systemone_template()}])

    @classmethod
    def _systemone_template(cls) -> str:
        def text(value: str) -> str:
            return "{{ " + json.dumps(value) + " }}"

        def render(name: str) -> str:
            # strings are used as is, other values are compact JSON
            return "{{ " + name + " if " + name + " is string else " + name + " | tojson(separators=[',', ':']) }}"

        # the pieces of the prompt are tokenized one by one, the server gives the text that separates them (sep)
        # and the text that starts the span of a question or of an option (mark_question, mark_option)
        # images is one media marker per image, the vision start and end tokens are added by the server
        # the keys of JSON objects are given in sorted order
        option = (
            "{% set d = o.description %}"
            "{% if q.type == 'noul' and d is none %}"
            "{% set d = 'The proposition is true or the answer is yes.' if o.key == 'true' else 'The proposition is false or the answer is no.' %}"
            "{% endif %}"
            "{{ ({'option_id': o.key} if d is none else {'description': d, 'option_id': o.key}) | tojson(separators=[',', ':']) }}"
        )
        if cls._NEWLINE_PER_IMAGE:
            images = "{% for image in images %}{{ image }}" + text("\n") + "{% endfor %}"
        else:
            images = "{% for image in images %}{{ image }}{% endfor %}" + text("\n")
        return (
            text(f"<|im_start|>system\n{cls._SYSTEM_PROMPT}<|im_end|>\n<|im_start|>user\nSTATE:\n")
            + "{% if images %}{{ sep }}" + images + "{% endif %}"
            + "{{ sep }}" + render("state")
            + "{{ sep }}" + text("\n\nSCHEMA FIELDS:\n")
            + "{% for q in questions %}"
            + "{{ sep }}" + text("\nFIELD ") + "{{ loop.index }}" + text("\nID: ") + "{{ q.id }}"
            + text("\nTYPE: ") + "{{ q.type }}" + text("\nINSTRUCTION: ")
            + "{{ sep }}{{ mark_question }}" + render("q.instructions")
            + "{{ sep }}" + text("\nALLOWED OPTIONS:\n")
            + "{% for o in q.options %}"
            + "{{ sep }}" + text("OPTION ") + "{{ loop.index }}" + text(": ")
            + "{{ sep }}{{ mark_option }}" + option
            + "{{ sep }}" + text("\n")
            + "{% endfor %}"
            + "{{ sep }}" + text("END FIELD\n")
            + "{% endfor %}"
            + "{{ sep }}" + text("\n<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nJOINT SCHEMA DECISIONS:")
        )

    def set_gguf_parameters(self):
        super().set_gguf_parameters()  # ty: ignore[missing-attribute]
        head = self.hparams["decision"]
        self.gguf_writer.add_decision_type(self._DECISION_TYPE)
        self.gguf_writer.add_decision_routing_block_count(head["routing_layers"])
        self.gguf_writer.add_decision_block_count(head["layers"])
        self.gguf_writer.add_decision_head_count(head["heads"])
        self.gguf_writer.add_layer_norm_eps(self._HEAD_NORM_EPS)

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        yield from super().get_tensors()  # ty: ignore[missing-attribute]
        from safetensors.torch import load_file
        for name, data in load_file(self.dir_model / "joint_head.safetensors").items():
            yield "joint_head." + name, data

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if not name.startswith("joint_head."):
            yield from super().modify_tensors(data_torch, name, bid)  # ty: ignore[missing-attribute]
            return

        parts = name.split(".")

        # learned scalars, stored as the values used at inference
        if len(parts) == 2 and data_torch.ndim == 0:
            value = float(data_torch)
            if parts[1] == "residual_gate":
                self._scales[parts[1]] = 1.0 / (1.0 + math.exp(-value))
            else:
                self._scales[parts[1]] = math.exp(min(value, math.log(100.0)))
            if len(self._scales) == 3:
                scales = [self._scales[k] for k in ("prior_logit_scale", "joint_logit_scale", "residual_gate")]
                yield self.format_tensor_name(gguf.MODEL_TENSOR.DECISION_SCALES, suffix=""), torch.tensor(scales, dtype=torch.float32)
            return

        # routing blocks come first
        if parts[1] == "layers":
            parts[2] = str(int(parts[2]) + self._n_routing)
        name = ".".join(parts)

        # nn.MultiheadAttention keeps q, k, v in one tensor
        for suffix in ("weight", "bias"):
            if name.endswith(".in_proj_" + suffix):
                prefix = name[:-len("in_proj_" + suffix)]
                for x, data in zip("qkv", data_torch.chunk(3, dim=0)):
                    yield self.map_tensor_name(prefix + x + "." + suffix), data
                return

        yield self.map_tensor_name(name), data_torch


@ModelBase.register("ClefModel")
class ClefModel(_ClefHeadMixin, Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.CLEF
    no_mtp = True  # the checkpoint has no MTP head


@ModelBase.register("ClefModel")
class ClefVisionModel(Qwen3VLVisionModel):
    pass


@ModelBase.register("ClefOmniModel")
class ClefOmniModel(_ClefHeadMixin, Qwen3OmniMoeTextModel):
    model_arch = gguf.MODEL_ARCH.CLEF_OMNI
    _NEWLINE_PER_IMAGE = True
    _DECISION_TYPE = gguf.DecisionType.CLEF_OMNI


@ModelBase.register("ClefOmniModel")
class ClefOmniMmprojModel(Qwen3OmniMmprojModel):
    # IMAGE_SIZE of joint_schema_model.py, the image budget is set there and not in the processor config
    _IMAGE_MIN_PIXELS = 65_536
    _IMAGE_MAX_PIXELS = 1_048_576

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_vision_min_pixels(self._IMAGE_MIN_PIXELS)
        self.gguf_writer.add_vision_max_pixels(self._IMAGE_MAX_PIXELS)


@ModelBase.register("Clef2Model")
class Clef2Model(_ClefHeadMixin, Qwen4ExpTextModel):
    model_arch = gguf.MODEL_ARCH.CLEF2
    no_mtp = True  # the head does not use the MTP block

    def set_vocab(self):
        # the repo has tiktoken.model only, the same as Qwen/Qwen4-35B-A3B
        if not (self.dir_model / "tokenizer.json").is_file() and not (self.dir_model / "tokenizer-compat" / "tokenizer.json").is_file():
            raise FileNotFoundError("tokenizer.json not found, copy the tokenizer-compat directory of Qwen/Qwen4-35B-A3B into the model directory")
        super().set_vocab()


@ModelBase.register("Clef2Model")
class Clef2VisionModel(Qwen4ExpVisionModel):
    pass
