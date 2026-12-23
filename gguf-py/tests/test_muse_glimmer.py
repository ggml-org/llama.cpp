import importlib.util
from pathlib import Path

import numpy as np

from gguf import GGUFReader, GGUFWriter, GGMLQuantizationType, dequantize, quantize


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "muse-glimmer" / "repack_tq1_0.py"


def load_repacker():
    spec = importlib.util.spec_from_file_location("repack_tq1_0", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_tq1_58_tq1_0_lossless_gguf_roundtrip(tmp_path):
    repack = load_repacker()
    rng = np.random.default_rng(1234)
    data = rng.standard_normal((2, 512)).astype(np.float32)
    source_payload = quantize(data, GGMLQuantizationType.TQ1_58)

    source = tmp_path / "source.gguf"
    writer = GGUFWriter(source, "llama")
    writer.add_file_type(144)
    writer.add_tensor("blk.0.ffn_gate.weight", source_payload, raw_dtype=GGMLQuantizationType.TQ1_58)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    converted = tmp_path / "converted.gguf"
    repack.convert(str(source), str(converted), "tq1_0", verify=True)
    reader = GGUFReader(converted)
    assert reader.fields["general.file_type"].contents() == 36
    assert reader.tensors[0].tensor_type == GGMLQuantizationType.TQ1_0
    np.testing.assert_array_equal(dequantize(reader.tensors[0].data, GGMLQuantizationType.TQ1_0),
                                  dequantize(source_payload, GGMLQuantizationType.TQ1_58))

    restored = tmp_path / "restored.gguf"
    repack.convert(str(converted), str(restored), "tq1_58", verify=True)
    reader2 = GGUFReader(restored)
    assert reader2.fields["general.file_type"].contents() == 144
    assert reader2.tensors[0].tensor_type == GGMLQuantizationType.TQ1_58
    np.testing.assert_array_equal(np.asarray(reader2.tensors[0].data).reshape(source_payload.shape), source_payload)


def test_repacker_uses_gguf_quant_sizes():
    repack = load_repacker()
    assert repack.nbytes_for([256], 12) == 144  # Q4_K
    assert repack.nbytes_for([256], 14) == 210  # Q6_K
    assert repack.nbytes_for([32], 8) == 34  # Q8_0
