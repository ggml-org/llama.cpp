import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter, GGUFEndian
from gguf.constants import GGUF_MAGIC, GGUF_MAGIC_BIG_ENDIAN


def _magic_bytes(path):
    with open(path, "rb") as f:
        return f.read(4)


@pytest.mark.parametrize("endian,expected_magic", [
    (GGUFEndian.LITTLE, GGUF_MAGIC),
    (GGUFEndian.BIG, GGUF_MAGIC_BIG_ENDIAN),
])
def test_endianness_magic_written(tmp_path, endian, expected_magic):
    path = tmp_path / "endian.gguf"
    writer = GGUFWriter(path, "test", endianess=endian)
    writer.add_uint32("answer", 42)
    writer.add_string("name", "hello")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # The magic is always serialized little-endian, so the on-disk bytes are
    # "GGUF" for little-endian files and "FUGG" for big-endian files.
    assert int.from_bytes(_magic_bytes(path), "little") == expected_magic


@pytest.mark.parametrize("endian", [GGUFEndian.LITTLE, GGUFEndian.BIG])
def test_endianness_roundtrip(tmp_path, endian):
    path = tmp_path / "roundtrip.gguf"
    data = np.arange(6, dtype=np.float32).reshape(2, 3)
    writer = GGUFWriter(path, "test", endianess=endian)
    writer.add_uint32("answer", 42)
    writer.add_string("name", "hello")
    writer.add_tensor("t", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    reader = GGUFReader(path)
    assert reader.endianess == endian
    assert int(reader.get_field("answer").contents()) == 42
    np.testing.assert_array_equal(reader.tensors[0].data, data)