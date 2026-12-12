import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from conversion.granite import GraniteDoclingV2Model, GraniteDoclingV2MmprojModel, GraniteModel
from gguf import MODEL_ARCH, TokenType, get_tensor_name_map


def test_mtp_layer_tensors_map_into_nextn_namespace(monkeypatch):
    model = object.__new__(GraniteDoclingV2Model)
    model.n_main_layers = 28
    model.hparams = {}
    model.tensor_map = get_tensor_name_map(MODEL_ARCH.GRANITE, 31)
    monkeypatch.setattr(
        GraniteModel,
        "modify_tensors",
        lambda self, data, name, bid: [(self.map_tensor_name(name), data)],
    )

    converted = list(model.modify_tensors(
        torch.zeros((1024, 2048)),
        "mtp.layers.0.eh_proj.weight",
        0,
    ))

    assert [name for name, _ in converted] == ["blk.28.nextn.eh_proj.weight"]


def test_density_router_tensors_are_kept_in_mmproj():
    item = ("model.density_router.fc1.weight", lambda: torch.zeros((128, 768)))

    assert GraniteDoclingV2MmprojModel.filter_tensors(item) == item

    converted = list(GraniteDoclingV2MmprojModel.modify_tensors(
        object(),
        item[1](),
        item[0],
        None,
    ))
    assert [name for name, _ in converted] == ["v.density_router.fc1.weight"]


def test_doclang_markup_is_not_a_hidden_control_token():
    control = int(TokenType.CONTROL)
    user_defined = int(TokenType.USER_DEFINED)

    assert GraniteDoclingV2Model._output_token_type("</doclang>", control) == user_defined
    assert GraniteDoclingV2Model._output_token_type("]]>", control) == user_defined
    assert GraniteDoclingV2Model._output_token_type('<location value="42"/>', control) == user_defined
    assert GraniteDoclingV2Model._output_token_type("<|start_of_role|>", control) == control
    assert GraniteDoclingV2Model._output_token_type("<end_of_utterance>", control) == control
