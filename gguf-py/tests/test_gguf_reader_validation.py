import json
import struct
import numpy as np
import pytest

from gguf.gguf_reader import GGUFReader
from gguf.utility import SafetensorsLocal


def _write_gguf(path, n_dims_field, dims, offset=0):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)  # version 3, 1 tensor, 0 kv
    name = b'bad_tensor'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', n_dims_field)
    for d in dims:
        buf += struct.pack('<Q', d)
    buf += struct.pack('<I', 0)  # dtype F32
    buf += struct.pack('<Q', offset)  # tensor offset
    buf += b'\x00' * 64
    path.write_bytes(buf)


def test_n_dims_upper_bound(tmp_path):
    # crafted file claims 1_000_000 dims; must be rejected, not read past EOF
    p = tmp_path / 'evil_ndims.gguf'
    _write_gguf(p, 1_000_000, [1] * 8)
    with pytest.raises(ValueError, match='exceeds GGML_MAX_DIMS'):
        GGUFReader(p)


def test_dims_product_no_uint64_wraparound(tmp_path):
    # dims whose true product overflows uint64; np.prod would wrap to 4 and
    # silently pass an undersized read. The reader must not accept it.
    dims = [4194305, 4194305, 211106198978564]
    assert int(np.prod(np.array(dims, dtype=np.uint64))) == 4  # the wrap bug
    p = tmp_path / 'evil_overflow.gguf'
    _write_gguf(p, len(dims), dims)
    with pytest.raises(ValueError):
        GGUFReader(p)


def test_tensor_offset_no_uint64_wraparound(tmp_path):
    # offset 2**64 - 1 must be rejected, not wrap around
    p = tmp_path / 'evil_offset.gguf'
    _write_gguf(p, 1, [4], offset=2**64 - 1)
    with pytest.raises(ValueError, match='exceeds file size'):
        GGUFReader(p)


def _write_safetensors(path, header, data_size=0):
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack('<Q', len(raw)) + raw + bytes(data_size))


def _st(shape, begin, end, dtype='F32'):
    return {'dtype': dtype, 'shape': shape, 'data_offsets': [begin, end]}


@pytest.mark.parametrize('header, data_size', [
    ({}, 0),
    ({'b': _st([4], 0, 16), 'a': _st([], 16, 20)}, 20),  # scalar, names not in offset order
    ({'e0': _st([2, 0], 0, 0), 'a': _st([4], 0, 16), 'e1': _st([0], 16, 16)}, 16),  # empty tensors at both ends
    ({'a': _st([2], 0, 8), 'e': _st([0], 8, 8), 'b': _st([2], 8, 16)}, 16),  # empty tensor between tensors
    ({'a': _st([2**61 - 1, 0], 0, 0, 'U8')}, 0),  # huge dimension, still within the bound
    ({'a': _st([2], 0, 1, 'F4'), 'b': _st([4], 1, 4, 'F6_E2M3')}, 4),  # sub-byte dtypes that fill whole bytes
])
def test_safetensors_valid_header(tmp_path, header, data_size):
    p = tmp_path / 'ok.safetensors'
    _write_safetensors(p, header, data_size)
    tensors = SafetensorsLocal(p).tensors
    expected = {k: (tuple(m['shape']), m['data_offsets'][1] - m['data_offsets'][0]) for k, m in header.items()}
    assert {k: (t.shape, t.data_range.size) for k, t in tensors.items()} == expected


@pytest.mark.parametrize('header, data_size, error', [
    # layout
    ({'a': _st([4], 0, 16), 'b': _st([4], 32, 48)}, 48, 'starts at 32, expected 16'),  # gap
    ({'a': _st([4], 0, 16), 'b': _st([4], 0, 16)}, 16, 'starts at 0, expected 16'),  # overlap
    ({'a': _st([2], 0, 8), 'z': _st([0], 4, 4)}, 8, 'starts at 4, expected 8'),  # empty tensor inside another tensor
    ({'a': _st([4], 0, 16)}, 20, 'cover 16 bytes but the data section has 20'),  # trailing bytes
    ({'a': _st([4], 0, 16)}, 8, 'cover 16 bytes but the data section has 8'),  # range ends past the end
    ({'a': _st([4], 16, 0)}, 16, 'do not match'),  # reversed
    # range size against dtype and shape
    ({'a': _st([100], 0, 4)}, 4, 'do not match'),  # range too small
    ({'a': _st([1], 0, 16)}, 16, 'do not match'),  # range too big
    ({'a': _st([0], 0, 4)}, 4, 'do not match'),  # empty tensor with data
    ({'a': _st([3], 0, 2, 'F4')}, 2, 'do not match'),  # 12 bits
    # overflow, the non-zero dimensions are bounded even if another one is zero
    ({'a': _st([2**40, 2**40, 0], 0, 0)}, 0, 'too large'),
    ({'a': _st([2**61], 0, 0, 'U8')}, 0, 'too large'),  # exactly 2**64 bits
    # malformed fields
    ({'a': _st([4], 0, 16, 'F33')}, 16, 'unknown dtype'),
    ({'a': _st([-2, -2], 0, 16)}, 16, 'shape must be'),
    ({'a': _st([4], 0.0, 16)}, 16, 'data_offsets must be'),
    ({'a': _st([1], 0, True, 'U8')}, 1, 'data_offsets must be'),
    ({'a': {'dtype': 'F32', 'shape': [4], 'data_offsets': [0]}}, 16, 'data_offsets must be'),
])
def test_safetensors_invalid_header(tmp_path, header, data_size, error):
    p = tmp_path / 'bad.safetensors'
    _write_safetensors(p, header, data_size)
    with pytest.raises(ValueError, match=error):
        SafetensorsLocal(p)
