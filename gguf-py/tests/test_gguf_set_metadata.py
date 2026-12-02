import argparse

import pytest

from gguf import GGUFReader, GGUFWriter
from gguf.scripts.gguf_set_metadata import set_metadata


def write_bool_model(path, value):
    writer = GGUFWriter(path, "llama")
    writer.add_add_bos_token(value)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def set_value(path, value):
    args = argparse.Namespace(key="tokenizer.ggml.add_bos_token", value=value, dry_run=False, force=True)
    reader = GGUFReader(path, "r+")
    try:
        set_metadata(reader, args)
    except SystemExit:
        pass
    del reader


@pytest.mark.parametrize("value, expected", [("false", False), ("False", False), ("0", False), ("true", True), ("1", True)])
def test_set_bool_field(tmp_path, value, expected):
    path = tmp_path / "model.gguf"
    write_bool_model(path, not expected)
    set_value(path, value)
    assert GGUFReader(path).get_field("tokenizer.ggml.add_bos_token").contents() is expected


def test_set_bool_field_rejects_unknown_value(tmp_path):
    path = tmp_path / "model.gguf"
    write_bool_model(path, True)
    args = argparse.Namespace(key="tokenizer.ggml.add_bos_token", value="maybe", dry_run=False, force=True)
    with pytest.raises(SystemExit) as exc:
        set_metadata(GGUFReader(path, "r+"), args)
    assert exc.value.code == 1
    assert GGUFReader(path).get_field("tokenizer.ggml.add_bos_token").contents() is True
