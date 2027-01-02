import os
import subprocess

import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, quantize, dequantize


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


def test_split_size_resets_after_each_shard(tmp_path):
    path = tmp_path / "split.gguf"
    writer = GGUFWriter(path, "llama", split_max_tensors=2, split_max_size=16)
    tensors = {f"t{i}": np.full(size, i, dtype=np.float32) for i, size in enumerate([1, 1, 2, 2, 5, 2, 3, 1])}
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    # Count limit, exact fit, oversized tensor, then a byte limit split.
    expected = [["t0", "t1"], ["t2", "t3"], ["t4"], ["t5"], ["t6", "t7"]]
    for i, names in enumerate(expected, 1):
        reader = GGUFReader(tmp_path / f"split-{i:05d}-of-00005.gguf")
        assert [t.name for t in reader.tensors] == names
        for t in reader.tensors:
            np.testing.assert_array_equal(t.data, tensors[t.name])


def test_shard_plan_uses_registered_tensors(tmp_path):
    path = tmp_path / "resume.gguf"
    writer = GGUFWriter(path, "llama", split_max_size=16, small_first_shard=True)
    data = np.arange(2, dtype=np.float32)
    for name in ("a", "b", "c"):
        writer.add_tensor(name, data)
    shards = writer.tensors
    assert [list(shard) for shard in shards] == [[], ["a", "b"], ["c"]]

    # Inspecting a plan does not finish registration. Only the current entries count.
    shards[-1].pop("c")
    for name in ("d", "e", "f"):
        writer.add_tensor(name, data)
    assert [list(shard) for shard in shards] == [[], ["a", "b"], ["d", "e"], ["f"]]
    assert len(writer.format_shard_names(path)) == len(shards)
    with pytest.raises(ValueError, match="Duplicated tensor name"):
        writer.add_tensor("a", data)


@pytest.mark.parametrize("alignment", [16, 256])
def test_custom_alignment_in_split_files(tmp_path, alignment):
    path = tmp_path / "split.gguf"
    writer = GGUFWriter(path, "llama", split_max_tensors=2)
    writer.add_custom_alignment(alignment)
    data = np.arange(1, 17, dtype=np.float32).reshape(4, 4)
    for i, row in enumerate(data):
        writer.add_tensor(f"t{i}", row)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    shards = writer.format_shard_names(path)
    assert len(shards) == 2
    for shard, expected in zip(shards, np.split(data, 2)):
        reader = GGUFReader(shard)
        np.testing.assert_array_equal([t.data for t in reader.tensors], expected)
        assert reader.alignment == alignment


@pytest.mark.parametrize("qtype", [GGMLQuantizationType.PTQ1_0, GGMLQuantizationType.TQ1_0])
def test_ternary_tensor_payload_roundtrip(tmp_path, qtype):
    path = tmp_path / "ternary.gguf"
    data = (np.arange(512, dtype=np.int32) % 3 - 1).astype(np.float32).reshape(2, 256)
    payload = quantize(data, qtype)
    writer = GGUFWriter(path, "llama")
    writer.add_tensor("blk.0.ffn_down.weight", payload, raw_dtype=qtype)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tensors = GGUFReader(path).tensors
    assert len(tensors) == 1
    tensor = tensors[0]
    assert tensor.tensor_type == qtype
    np.testing.assert_array_equal(tensor.shape, [256, 2])
    np.testing.assert_array_equal(tensor.data, payload)
    np.testing.assert_array_equal(dequantize(tensor.data, qtype), data)


@pytest.mark.parametrize("width,qtype", [
    (256, GGMLQuantizationType.PTQ1_0),
    (96, GGMLQuantizationType.Q4_0),
    (127, GGMLQuantizationType.F16),
])
def test_ptq1_quantize_cli_roundtrip(tmp_path, width, qtype):
    binary = os.environ.get("LLAMA_TEST_QUANTIZE_BIN")
    if binary is None:
        pytest.skip("set LLAMA_TEST_QUANTIZE_BIN to a CPU llama-quantize executable")  # ty: ignore[too-many-positional-arguments]
    source = tmp_path / "source.gguf"
    target = tmp_path / "ptq1.gguf"
    copied = tmp_path / "copied.gguf"
    data = (np.arange(128 * width, dtype=np.int32) % 3 - 1).astype(np.float32).reshape(128, width)
    data[:, :128] *= 0.5
    writer = GGUFWriter(source, "llama")
    writer.add_context_length(32)
    writer.add_embedding_length(128)
    writer.add_feed_forward_length(width)
    writer.add_block_count(1)
    writer.add_head_count(4)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_tensor("blk.0.ffn_down.weight", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    subprocess.run([binary, "--pure", str(source), str(target), "PTQ1_0", "1"], check=True, capture_output=True)
    subprocess.run([binary, str(target), str(copied), "COPY", "1"], check=True, capture_output=True)
    # The C++ GGUF writer stores all four dimensions, including trailing ones.
    expected_data = data[None, None, :, :]
    expected = quantize(expected_data, qtype)
    for path in (target, copied):
        reader = GGUFReader(path)
        assert reader.fields["general.file_type"].contents() == 143
        assert reader.tensors[0].tensor_type == qtype
        np.testing.assert_array_equal(reader.tensors[0].shape, [width, 128, 1, 1])
        np.testing.assert_array_equal(reader.tensors[0].data, expected)
        np.testing.assert_array_equal(dequantize(reader.tensors[0].data, qtype), dequantize(expected, qtype))
        if qtype == GGMLQuantizationType.PTQ1_0:
            np.testing.assert_array_equal(dequantize(reader.tensors[0].data, qtype), expected_data)
