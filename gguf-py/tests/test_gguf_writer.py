import os
import struct
import subprocess
import sys

import numpy as np
import pytest

from gguf import (
    GGUFEndian,
    GGUFReader,
    GGUFWriter,
    GGMLQuantizationType,
    quants,
    quantize,
    dequantize,
    quant_shape_from_byte_shape,
    quant_shape_to_byte_shape,
)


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


@pytest.mark.parametrize("use_temp_file", [False, True])
def test_q4_f_tensor_payload_roundtrip(tmp_path, use_temp_file):
    path = tmp_path / "q4_f.gguf"
    data = np.random.default_rng(144).standard_normal((2, 2048)).astype(np.float32)
    payload = quantize(data, GGMLQuantizationType.Q4_F)
    writer = GGUFWriter(path, "llama", use_temp_file=use_temp_file)
    writer.add_tensor("blk.0.ffn_down.weight", payload, raw_dtype=GGMLQuantizationType.Q4_F)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tensor = GGUFReader(path).tensors[0]
    assert tensor.tensor_type == GGMLQuantizationType.Q4_F
    np.testing.assert_array_equal(tensor.shape, [2048, 2])
    np.testing.assert_array_equal(tensor.data, payload)
    np.testing.assert_array_equal(dequantize(tensor.data, GGMLQuantizationType.Q4_F), dequantize(payload, GGMLQuantizationType.Q4_F))


def test_q4_f_golden_block_bytes():
    codes = np.arange(256, dtype=np.uint8) % 16
    packed = bytes((int(codes[2 * j]) | (int(codes[2 * j + 1]) << 4)) for j in range(128))
    for offset, expected_metadata in ((-2.5, struct.pack("=ee", 0.5, -2.5)), (2.5, struct.pack("=ee", 0.5, 2.5))):
        data = (np.float32(0.5) * (codes.astype(np.float32) + np.float32(offset))).reshape(1, 256)
        payload = quantize(data, GGMLQuantizationType.Q4_F)
        assert payload.tobytes() == expected_metadata + packed
        np.testing.assert_array_equal(dequantize(payload, GGMLQuantizationType.Q4_F), data)


def test_q4_f_shapes_and_invalid_widths():
    assert quant_shape_to_byte_shape((2, 2048), GGMLQuantizationType.Q4_F) == (2, 8 * 132)
    assert quant_shape_from_byte_shape((2, 8 * 132), GGMLQuantizationType.Q4_F) == (2, 2048)
    for width in (128, 255, 257):
        with pytest.raises(ValueError):
            quant_shape_to_byte_shape((1, width), GGMLQuantizationType.Q4_F)
        with pytest.raises(quants.QuantError):
            quantize(np.zeros((1, width), dtype=np.float32), GGMLQuantizationType.Q4_F)
    for nbytes in (131, 133):
        with pytest.raises(ValueError):
            quant_shape_from_byte_shape((1, nbytes), GGMLQuantizationType.Q4_F)


def test_q4_f_byteswap_only_metadata():
    payload = np.arange(4 * 132, dtype=np.uint8).reshape(4, 132)
    swapped = quants.byteswap(payload, GGMLQuantizationType.Q4_F)
    np.testing.assert_array_equal(swapped[:, 4:], payload[:, 4:])
    for i in range(4):
        assert swapped[i, 0:2].tobytes() == payload[i, 0:2].tobytes()[::-1]
        assert swapped[i, 2:4].tobytes() == payload[i, 2:4].tobytes()[::-1]
    np.testing.assert_array_equal(quants.byteswap(swapped, GGMLQuantizationType.Q4_F), payload)


@pytest.mark.parametrize("endianess", [GGUFEndian.LITTLE, GGUFEndian.BIG])
def test_q4_f_endian_serialization(tmp_path, endianess):
    path = tmp_path / f"q4_f_{endianess.name.lower()}.gguf"
    data = np.random.default_rng(145).standard_normal((3, 512)).astype(np.float32)
    payload = quantize(data, GGMLQuantizationType.Q4_F)
    writer = GGUFWriter(path, "llama", endianess=endianess)
    writer.add_tensor("blk.0.ffn_down.weight", payload, raw_dtype=GGMLQuantizationType.Q4_F)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    reader = GGUFReader(path)
    assert reader.endianess == endianess
    tensor = reader.tensors[0]
    assert tensor.tensor_type == GGMLQuantizationType.Q4_F
    np.testing.assert_array_equal(tensor.shape, [512, 3])
    host_endian = GGUFEndian.BIG if sys.byteorder == "big" else GGUFEndian.LITTLE
    expected = payload if endianess == host_endian else quants.byteswap(payload, GGMLQuantizationType.Q4_F)
    np.testing.assert_array_equal(tensor.data, expected)
    stored = np.fromfile(path, dtype=np.uint8, count=tensor.n_bytes, offset=tensor.data_offset)
    assert stored.tobytes() == expected.tobytes()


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
    expected = quantize(data, qtype)
    for path in (target, copied):
        reader = GGUFReader(path)
        assert reader.fields["general.file_type"].contents() == 143
        assert reader.tensors[0].tensor_type == qtype
        actual = reader.tensors[0].data.reshape(expected.shape)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(dequantize(actual, qtype), dequantize(expected, qtype))
        if qtype == GGMLQuantizationType.PTQ1_0:
            np.testing.assert_array_equal(dequantize(actual, qtype), data)


def test_q4_f_quantize_and_copy_cli(tmp_path):
    binary = os.environ.get("LLAMA_TEST_QUANTIZE_BIN")
    if binary is None:
        pytest.skip("set LLAMA_TEST_QUANTIZE_BIN to a CPU llama-quantize executable")  # ty: ignore[too-many-positional-arguments]
    source = tmp_path / "source.gguf"
    target = tmp_path / "q4_f.gguf"
    copied = tmp_path / "q4_f_copy.gguf"
    data = np.random.default_rng(144).standard_normal((128, 256)).astype(np.float32)

    writer = GGUFWriter(source, "llama")
    writer.add_context_length(32)
    writer.add_embedding_length(256)
    writer.add_feed_forward_length(256)
    writer.add_block_count(1)
    writer.add_head_count(4)
    writer.add_layer_norm_rms_eps(1e-6)
    writer.add_tensor("blk.0.ffn_down.weight", data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    subprocess.run([binary, "--pure", str(source), str(target), "Q4_F", "1"], check=True, capture_output=True)
    subprocess.run([binary, str(target), str(copied), "COPY", "1"], check=True, capture_output=True)
    expected = quantize(data, GGMLQuantizationType.Q4_F)
    payloads = []
    for path in (target, copied):
        reader = GGUFReader(path)
        assert reader.fields["general.file_type"].contents() == 144
        assert reader.tensors[0].tensor_type == GGMLQuantizationType.Q4_F
        actual = reader.tensors[0].data.reshape(expected.shape)
        np.testing.assert_array_equal(actual, expected)
        payloads.append(np.fromfile(path, dtype=np.uint8, count=reader.tensors[0].n_bytes, offset=reader.tensors[0].data_offset).tobytes())
    assert payloads[0] == payloads[1]


def test_q4_f_quantize_cli_fallback(tmp_path):
    binary = os.environ.get("LLAMA_TEST_QUANTIZE_BIN")
    if binary is None:
        pytest.skip("set LLAMA_TEST_QUANTIZE_BIN to a CPU llama-quantize executable")  # ty: ignore[too-many-positional-arguments]
    source = tmp_path / "source.gguf"
    target = tmp_path / "q4_f_fallback.gguf"
    rng = np.random.default_rng(146)
    tensors = {
        "blk.0.ffn_down.weight": rng.standard_normal((16, 256)).astype(np.float32),
        "blk.0.ffn_gate.weight": rng.standard_normal((16, 128)).astype(np.float32),
        "blk.0.ffn_up.weight":   rng.standard_normal((16, 127)).astype(np.float32),
    }

    writer = GGUFWriter(source, "llama")
    writer.add_context_length(32)
    writer.add_embedding_length(256)
    writer.add_feed_forward_length(256)
    writer.add_block_count(1)
    writer.add_head_count(4)
    writer.add_layer_norm_rms_eps(1e-6)
    for name, data in tensors.items():
        writer.add_tensor(name, data)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    subprocess.run([binary, str(source), str(target), "Q4_F", "1"], check=True, capture_output=True)
    reader = GGUFReader(target)
    assert reader.fields["general.file_type"].contents() == 144
    actual = {tensor.name: tensor.tensor_type for tensor in reader.tensors}
    assert actual == {
        "blk.0.ffn_down.weight": GGMLQuantizationType.Q4_F,
        "blk.0.ffn_gate.weight": GGMLQuantizationType.Q4_0,
        "blk.0.ffn_up.weight":   GGMLQuantizationType.F16,
    }
