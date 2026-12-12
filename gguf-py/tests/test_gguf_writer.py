import numpy as np
import pytest

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, dequantize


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


@pytest.mark.parametrize("width", [32, 96, 256, 288, 640])
def test_mxfp8_e4m3_gguf_roundtrip(tmp_path, width):
    n_rows = 3
    n_blocks = width // 32
    exps = ((np.arange(n_rows * n_blocks, dtype=np.uint8).reshape(n_rows, n_blocks, 1) * 7) % 41 + 110).astype(np.uint8)
    exps[0, 0, 0] = 0
    qs = (np.arange(n_rows * n_blocks * 32, dtype=np.uint8).reshape(n_rows, n_blocks, 32) * 13) & 0xFF
    qs[(qs & 0x7F) == 0x7F] = 0x7E
    raw = np.concatenate([exps, qs], axis=-1).reshape(n_rows, n_blocks * 33)

    path = tmp_path / f"mxfp8_{width}.gguf"
    writer = GGUFWriter(path, "llama")
    writer.add_tensor("w.weight", raw, raw_dtype=GGMLQuantizationType.MXFP8_E4M3)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    tensors = GGUFReader(path).tensors
    assert len(tensors) == 1
    t = tensors[0]
    assert t.tensor_type == GGMLQuantizationType.MXFP8_E4M3
    assert list(t.shape) == [width, n_rows]
    np.testing.assert_array_equal(t.data, raw)

    dq = dequantize(t.data, GGMLQuantizationType.MXFP8_E4M3)
    expected = dequantize(qs.reshape(n_rows, width), GGMLQuantizationType.F8_E4M3) * np.repeat(np.exp2(exps.astype(np.float32) - 127.0), 32, axis=-1).reshape(n_rows, width)
    np.testing.assert_array_equal(dq.view(np.uint32), expected.view(np.uint32))
