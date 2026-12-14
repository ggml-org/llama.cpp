import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter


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


@pytest.mark.parametrize("expert_count,expert_used_count", [
    (8, 2),
    ([0, 8, 12], [0, 2, 4]),
])
def test_expert_count_scalar_and_sequence(tmp_path, expert_count, expert_used_count):
    path = tmp_path / "experts.gguf"
    writer = GGUFWriter(path, "ergo")
    writer.add_expert_count(expert_count)
    writer.add_expert_used_count(expert_used_count)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.close()

    reader = GGUFReader(path)
    got_count = reader.get_field("ergo.expert_count").contents()
    got_used = reader.get_field("ergo.expert_used_count").contents()
    assert got_count == expert_count
    assert got_used == expert_used_count
