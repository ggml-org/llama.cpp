from __future__ import annotations

import json

from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf, logger
from .qwen import Qwen3_5TextModel
from .qwen3vl import Qwen3VLVisionModel


def _is_thx03_checkpoint(dir_model: Path) -> bool:
    if not (dir_model / "config.json").is_file():
        return False
    with open(dir_model / "config.json", encoding="utf-8") as f:
        return json.load(f).get("model_type") == "thx03"


@ModelBase.register_hparams_loader(_is_thx03_checkpoint)
def _load_thx03_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected THX-03 checkpoint")
    with open(dir_model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    hparams = config["backbone_config"]
    hparams["architectures"] = ["THXDecisionModel"]
    hparams["decision"] = {k: config[k] for k in ("execution", "attention_mask", "decision_head", "media")}
    return hparams


@ModelBase.register("THXDecisionModel")
@ModelBase.example("HAL-X-AI/THX-03-Lite")
class THX03Model(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.THX03
    no_mtp = True  # the checkpoint has no MTP head

    # torch.nn.LayerNorm default, used by the head
    _HEAD_NORM_EPS = 1e-5

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        decision = self.hparams["decision"]
        if decision["execution"] != "shared_state" or decision["attention_mask"] != "bbox_blocks" or decision["decision_head"]["head_type"] != "mixer":
            raise ValueError("unsupported THX-03 configuration")

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        # the box head and the Engram table are not supported, the model runs without them
        if name.startswith(("grounding.", "backbone.visual.")) or ".memory." in name:
            return None
        return super().filter_tensors((name.replace("backbone.language_model.", "model."), gen))

    def tensor_force_quant(self, name: str, new_name: str, bid: int | None, n_dims: int) -> gguf.GGMLQuantizationType | bool:
        # the head is computed in F32
        if new_name.startswith(("decision.", "dec.blk.")):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if name == "head.roles":
            yield self.format_tensor_name(gguf.MODEL_TENSOR.DECISION_ROLE_EMBD), data_torch.squeeze(0)
        elif name.startswith("head."):
            yield self.map_tensor_name(name), data_torch
        else:
            yield from super().modify_tensors(data_torch, name, bid)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        self.gguf_writer.add_decision_type(gguf.DecisionType.THX03)
        self.gguf_writer.add_decision_block_count(self.hparams["decision"]["decision_head"]["head_layers"])
        self.gguf_writer.add_layer_norm_eps(self._HEAD_NORM_EPS)

    def get_vocab_base_pre(self, tokenizer) -> str:
        del tokenizer  # unused
        with open(self.dir_model / "tokenizer.json", encoding="utf-8") as f:
            split = json.load(f)["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
        # the split is the one of qwen35, with an NFC normalizer
        if "\\p{M}" not in split:
            raise ValueError(f"unexpected pre-tokenizer: {split}")
        return "thx03"

    def set_vocab(self):
        super().set_vocab()
        self.gguf_writer.add_chat_template([{"name": "systemone", "template": self._systemone_template()}])

    @classmethod
    def _systemone_template(cls) -> str:
        # prompt follows thx03/protocol.py and thx03/core/compiler.py of the model repo
        # the pieces of the prompt are tokenized one by one, the server gives the text that separates them (sep)
        # and the marks of the spans: a span goes from its mark to mark_end, or to the end of the piece
        # images is one media marker per image, the vision start and end tokens are added by the server
        def text(value: str) -> str:
            return "{{ " + json.dumps(value, ensure_ascii=False) + " }}"

        return (
            # control tokens written in the input must stay text
            "{%- macro plain(v) -%}"
            "{{ (v if v is string else v | tojson) | replace('<|', '＜|') | replace('<think>', '＜think>') | replace('</think>', '＜/think>')"
            " | replace('<tool_call>', '＜tool_call>') | replace('</tool_call>', '＜/tool_call>') }}"
            "{%- endmacro -%}"
            "{%- set text = plain(state) | trim -%}"
            "{{ mark_state }}" + text("<|im_start|>user\n") + "{% for image in images %}{{ image }}{% endfor %}{{ text }}" + text("<|im_end|>\n")
            + "{{ sep }}{{ mark_shared }}" + text("<|im_start|>user\n")
            + "{% for q in questions %}"
            "{%- set instructions = plain(q.instructions) -%}"
            "{%- if not instructions | trim -%}{%- set instructions = 'Choose the best matching option.' -%}{%- endif -%}"
            "{%- if q.type == 'noul' and (q.options[0].description is not none or q.options[1].description is not none) -%}"
            "{%- set instructions = instructions ~ '\\nTrue criterion: ' ~ plain(q.options[0].description or 'Yes') ~ '\\nFalse criterion: ' ~ plain(q.options[1].description or 'No') -%}"
            "{%- endif -%}"
            "{{ sep }}" + text("Question ") + "{{ loop.index }}" + text("\nTask: ") + "{{ q.type }}" + text("\nQuestion: ")
            + "{{ mark_question }}{{ instructions }}{{ mark_end }}" + text("\nCandidates:\n")
            + "{% for o in q.options %}"
            "{{ sep }}{% if q.type != 'score' %}{{ plain(o.key) }}" + text(": ") + "{% endif %}{{ mark_option }}"
            "{% if q.type == 'noul' %}{{ 'True / 是：满足问题中的条件。' if o.key == 'true' else 'False / 否：不满足问题中的条件。' }}"
            "{% elif o.description is none or o.description == '' %}{{ plain(o.key) }}{% else %}{{ plain(o.description) }}{% endif %}"
            "{{ sep }}" + text("\n")
            + "{% endfor %}"
            "{% endfor %}"
            "{{ sep }}{{ mark_shared }}" + text("<|im_end|>\n<|im_start|>assistant\n")
            + "{% for q in questions %}{{ sep }}{{ mark_readout }}" + text("Question ") + "{{ loop.index }}" + text(" Decision:") + "{{ sep }}" + text("\n") + "{% endfor %}"
        )


@ModelBase.register("THXDecisionModel")
class THX03VisionModel(Qwen3VLVisionModel):
    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        return super().filter_tensors((name.replace("backbone.visual.", "visual."), gen))

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        # the image budget is set in config.json and not in the processor config
        size = self.global_config["decision"]["media"]["images_kwargs"]["size"]
        self.gguf_writer.add_vision_min_pixels(size["shortest_edge"])
        self.gguf_writer.add_vision_max_pixels(size["longest_edge"])
