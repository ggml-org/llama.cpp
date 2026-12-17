from __future__ import annotations

import json
import math

from pathlib import Path
from typing import Any, Iterable, Iterator, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, gguf, logger
from .qwen import Qwen3_5TextModel
from .qwen3vl import Qwen3VLVisionModel


def _is_clairic_checkpoint(dir_model: Path) -> bool:
    return (dir_model / "clair_head_config.json").is_file() and (dir_model / "config.json").is_file()


@ModelBase.register_hparams_loader(_is_clairic_checkpoint)
def _load_clairic_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected Clairic checkpoint")
    hparams = ModelBase.load_hparams(dir_model, False, guess=False)
    hparams["architectures"] = ["ClairicModel"]
    with open(dir_model / "clair_head_config.json", encoding="utf-8") as f:
        hparams["decision"] = json.load(f)
    return hparams


# linear readouts of the state of a field, stored as one matrix, in this order
# ref: ClairicHead in clairic_runtime/model.py of the model repo
CLAIRIC_READOUT = ("null", "exponent", "bins", "offset", "overflow", "estimate_gate", "estimate_spread", "number_group_down")

CLAIRIC_UNUSED = (
    # only read for text fields, which the runtime of the model answers by generation
    "span_query", "tag_query", "tag_key", "tag_bias", "trim", "slot_route_scale",
    # a list is read from one query per item
    "item_end",
    # copy pointer of a number, not supported
    "copy_query", "copy_gate", "span_key", "length_bias",
)


def clairic_pack_head(state: dict[str, Tensor]) -> Iterator[tuple[str, Tensor]]:
    # the products are computed with more precision than the weights
    state = {name: data.double() for name, data in state.items()}
    used = set()

    def take(name: str) -> Tensor:
        used.add(name)
        return state[name]

    yield "readout.weight", torch.cat([take(name + ".weight") for name in CLAIRIC_READOUT])
    yield "readout.bias",   torch.cat([take(name + ".bias") for name in CLAIRIC_READOUT])

    # learned gates, merged into the weights that they scale
    route_gate    = torch.sigmoid(take("route_gate"))
    residual_gate = torch.sigmoid(take("residual_gate"))
    yield "route_out.weight",     take("route_out.weight") * route_gate
    yield "route_out.bias",       take("route_out.bias") * route_gate
    yield "slot_residual.weight", take("slot_residual.weight") * residual_gate
    yield "slot_residual.bias",   take("slot_residual.bias") * residual_gate

    # the digits, the month and the sign of a field are read from its hidden state in 3 ways
    # each one is stored as one matrix with the same rows: 10 classes per digit slot, then the months, then the signs
    slot_up   = take("slot_up")  # [slot, rank, class]
    n_slot    = slot_up.shape[0]
    slot_down = take("slot_down.weight").view(n_slot + 2, slot_up.shape[1], -1)  # [slot, rank, n_embd]

    # low rank readout, with its two factors multiplied
    yield "slot.weight", torch.cat([
        torch.einsum("srd,srh->sdh", slot_up, slot_down[:n_slot]).flatten(0, 1),
        take("month_up").t() @ slot_down[n_slot],
        take("sign_up").t() @ slot_down[n_slot + 1],
    ])

    # cosine similarity with the output embeddings of the classes, the digit rows are the same for all the slots
    scales = take("lexical_scale").clamp(max=math.log(100.0)).exp()
    rows   = [torch.nn.functional.normalize(take(name), dim=-1) * scale for name, scale in zip(("digit_rows", "month_rows", "sign_rows"), scales)]
    yield "lexical.weight", torch.cat([rows[0].repeat(n_slot, 1), rows[1], rows[2]])

    for name, data in state.items():
        if name not in used and not name.startswith(CLAIRIC_UNUSED):
            yield name, data


@ModelBase.register("ClairicModel")
class ClairicModel(Qwen3_5TextModel):
    model_arch = gguf.MODEL_ARCH.CLAIRIC
    no_mtp = True  # the MTP block of the checkpoint is not used

    # torch.nn.LayerNorm default, used by the head
    _HEAD_NORM_EPS = 1e-5

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        head = self.hparams["decision"]
        self.gguf_writer.add_decision_type(gguf.DecisionType.CLAIRIC)
        self.gguf_writer.add_decision_block_count(head["route_layers"])
        self.gguf_writer.add_decision_head_count(head["route_heads"])
        self.gguf_writer.add_layer_norm_eps(self._HEAD_NORM_EPS)

    def get_tensors(self) -> Iterator[tuple[str, Tensor]]:
        yield from super().get_tensors()
        from safetensors.torch import load_file
        for name, data in clairic_pack_head(load_file(self.dir_model / "clair_head.safetensors")):
            yield "clair_head." + name, data.float()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        if not name.startswith("clair_head."):
            yield from super().modify_tensors(data_torch, name, bid)
            return

        # nn.MultiheadAttention keeps q, k, v in one tensor
        for suffix in ("weight", "bias"):
            if name.endswith(".in_proj_" + suffix):
                prefix = name[:-len("in_proj_" + suffix)]
                for x, data in zip("qkv", data_torch.chunk(3, dim=0)):
                    yield self.map_tensor_name(prefix + x + "." + suffix), data
                return

        yield self.map_tensor_name(name), data_torch


@ModelBase.register("ClairicModel")
class ClairicVisionModel(Qwen3VLVisionModel):
    pass
