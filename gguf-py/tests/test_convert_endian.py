import argparse

import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter
from gguf.scripts.gguf_convert_endian import convert_byteorder


def convert(path, order, monkeypatch):
    monkeypatch.setattr("builtins.input", lambda _: "YES")
    args = argparse.Namespace(order=order, dry_run=False)
    convert_byteorder(GGUFReader(path, "r+"), args)


@pytest.mark.parametrize("dtype", [np.float64, np.int8, np.int16, np.int32, np.int64])
def test_convert_endian_round_trip(tmp_path, monkeypatch, dtype):
    path = tmp_path / "model.gguf"
    data = (np.arange(12) - 6).astype(dtype).reshape(3, 4)
    writer = GGUFWriter(path, "llama")
    writer.add_tensor("t", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    original = path.read_bytes()

    convert(path, "big", monkeypatch)
    reader = GGUFReader(path)
    assert reader.endianess.name == "BIG"
    np.testing.assert_array_equal(reader.tensors[0].data, data)

    convert(path, "little", monkeypatch)
    assert path.read_bytes() == original
