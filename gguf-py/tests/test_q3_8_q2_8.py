from __future__ import annotations

import numpy as np
import pytest

import gguf
from gguf.constants import GGMLQuantizationType, GGML_QUANT_SIZES, LlamaFileType


Q_SPECS = [
    (GGMLQuantizationType.Q3_8,  44, LlamaFileType.MOSTLY_Q3_8,  43, 256, 114),
    (GGMLQuantizationType.Q2_8,  45, LlamaFileType.MOSTLY_Q2_8,  44, 256, 82),
    (GGMLQuantizationType.Q2_16, 46, LlamaFileType.MOSTLY_Q2_16, 45, 256, 74),
    (GGMLQuantizationType.Q3_16, 47, LlamaFileType.MOSTLY_Q3_16, 46, 256, 106),
]


@pytest.mark.parametrize("qtype,qval,ftype,fval,block_size,type_size", Q_SPECS)
def test_enum_and_quant_sizes(
    qtype: GGMLQuantizationType,
    qval: int,
    ftype: LlamaFileType,
    fval: int,
    block_size: int,
    type_size: int,
) -> None:
    assert qtype.value == qval
    assert ftype.value == fval
    assert GGML_QUANT_SIZES[qtype] == (block_size, type_size)
    assert gguf.quant_shape_to_byte_shape((4, 512), qtype) == (4, 2 * type_size)
    assert gguf.quant_shape_from_byte_shape((4, 2 * type_size), qtype) == (4, 512)


@pytest.mark.parametrize("qtype,qval,ftype,fval,block_size,type_size", Q_SPECS)
def test_zero_and_all_ue4m4_blocks_finite(
    qtype: GGMLQuantizationType,
    qval: int,
    ftype: LlamaFileType,
    fval: int,
    block_size: int,
    type_size: int,
) -> None:
    zeros = np.zeros((2, type_size), dtype=np.uint8)
    dq_zero = gguf.dequantize(zeros, qtype)
    assert dq_zero.shape == (2, block_size)
    assert dq_zero.dtype == np.float32
    assert np.all(dq_zero == 0.0)

    # Sweep all 256 UE4M4 super-scale encodings with non-zero scales & payload
    blocks = np.full((256, type_size), 0x77, dtype=np.uint8)
    ue = np.arange(256, dtype=np.uint8)
    blocks[:, 0] = ue
    blocks[:, 1] = ue
    dq = gguf.dequantize(blocks, qtype)
    assert dq.shape == (256, block_size)
    assert np.isfinite(dq).all()
    assert np.all(dq[0] == 0.0)
    assert np.max(np.abs(dq[-1])) > 0.0


@pytest.mark.parametrize("qtype,qval,ftype,fval,block_size,type_size", Q_SPECS)
def test_flip_bit_mirror_negation(
    qtype: GGMLQuantizationType,
    qval: int,
    ftype: LlamaFileType,
    fval: int,
    block_size: int,
    type_size: int,
) -> None:
    rng = np.random.default_rng(42)
    b0 = rng.integers(0, 256, size=(8, type_size), dtype=np.uint8)
    b0[:, 0:2] = 0x50  # fixed positive UE4M4 super-scale
    n_sc = 16 if qtype in (GGMLQuantizationType.Q3_8, GGMLQuantizationType.Q2_8) else 8
    # Clear flip bits (bit 3 and bit 7 of each packed scale byte)
    b0[:, 2:2 + n_sc] &= np.uint8(0x77)

    b1 = b0.copy()
    # Set all flip bits and bitwise-invert all packed codebook indices (7 - idx for 3-bit, 3 - idx for 2-bit)
    b1[:, 2:2 + n_sc] |= np.uint8(0x88)
    b1[:, 2 + n_sc:] = ~b1[:, 2 + n_sc:]

    dq0 = gguf.dequantize(b0, qtype)
    dq1 = gguf.dequantize(b1, qtype)
    np.testing.assert_allclose(dq1, -dq0, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("qtype,qval,ftype,fval,block_size,type_size", Q_SPECS)
def test_invalid_byte_width_raises(
    qtype: GGMLQuantizationType,
    qval: int,
    ftype: LlamaFileType,
    fval: int,
    block_size: int,
    type_size: int,
) -> None:
    with pytest.raises(ValueError):
        gguf.dequantize(np.zeros((1, type_size - 1), dtype=np.uint8), qtype)
