import numpy as np
import pytest

from gguf import GGUFReader, GGUFValueType, GGUFWriter


@pytest.mark.parametrize("use_temp_file", [False, True])
def test_tensor_filter_preserves_data_offsets(tmp_path, use_temp_file):
    path = tmp_path / "filtered.gguf"
    data = np.arange(32, dtype=np.float32).reshape(1, 32)
    writer = GGUFWriter(path, "qwen4exp", use_temp_file=use_temp_file,
                        tensor_filter=lambda name: name != "excluded")
    writer.add_tensor("first", data)
    writer.add_tensor("excluded", data + 100)
    writer.add_tensor("last", data + 200)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tensors = GGUFReader(path).tensors
    assert [t.name for t in tensors] == ["first", "last"]
    np.testing.assert_array_equal(tensors[0].data, data)
    np.testing.assert_array_equal(tensors[1].data, data + 200)


@pytest.mark.parametrize("sub_type", [GGUFValueType.STRING, GGUFValueType.INT32])
def test_empty_array_round_trip(tmp_path, sub_type):
    src = tmp_path / "src.gguf"
    writer = GGUFWriter(src, "llama")
    writer.add_key_value("test.empty", [], GGUFValueType.ARRAY, sub_type=sub_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()

    field = GGUFReader(src).fields["test.empty"]
    assert field.types == [GGUFValueType.ARRAY, sub_type]
    assert field.contents() == []

    dst = tmp_path / "dst.gguf"
    writer = GGUFWriter(dst, "llama")
    writer.add_key_value(field.name, field.contents(), field.types[0], sub_type=field.types[-1])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()
    assert dst.read_bytes() == src.read_bytes()


def test_empty_array_without_sub_type_is_rejected(tmp_path):
    writer = GGUFWriter(tmp_path / "x.gguf", "llama")
    writer.add_key_value("test.empty", [], GGUFValueType.ARRAY)
    writer.write_header_to_file()
    with pytest.raises(ValueError, match="Empty array"):
        writer.write_kv_data_to_file()
    writer.close()
