import struct
import numpy as np
import pytest

from gguf.constants import GGUFValueType
from gguf.gguf_reader import GGUFReader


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


def _write_gguf_kv(path, key, vtype, payload):
    buf = b'GGUF' + struct.pack('<IQQ', 3, 0, 1)  # version 3, 0 tensors, 1 kv
    buf += struct.pack('<Q', len(key)) + key
    buf += struct.pack('<I', vtype) + payload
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


def test_truncated_header_rejected(tmp_path):
    for raw in (b'GG', b'GGUF' + struct.pack('<I', 3), b'GGUF' + struct.pack('<IQ', 3, 0)):
        p = tmp_path / f'trunc_{len(raw)}.gguf'
        p.write_bytes(raw)
        with pytest.raises(ValueError, match='exceeds file size'):
            GGUFReader(p)


def test_truncated_scalar_kv_rejected(tmp_path):
    # UINT32 value missing at EOF must raise ValueError instead of storing an empty slice
    p = tmp_path / 'trunc_scalar.gguf'
    _write_gguf_kv(p, b'k', GGUFValueType.UINT32, b'')
    with pytest.raises(ValueError, match='exceeds file size'):
        GGUFReader(p)


def test_truncated_array_kv_rejected(tmp_path):
    # array claiming 4 FLOAT32 values with only 2 present must not silently truncate
    p = tmp_path / 'trunc_array.gguf'
    payload = struct.pack('<IQff', GGUFValueType.FLOAT32, 4, 1.0, 2.0)
    _write_gguf_kv(p, b'k', GGUFValueType.ARRAY, payload)
    with pytest.raises(ValueError, match='exceeds remaining file size'):
        GGUFReader(p)


@pytest.mark.parametrize(
    'elem_type',
    [GGUFValueType.UINT8, GGUFValueType.FLOAT64, GGUFValueType.STRING, GGUFValueType.ARRAY],
)
def test_oversized_array_count_rejected_in_o1(tmp_path, elem_type):
    # count below GGUF_MAX_ARRAY_ELEMENTS but larger than remaining file bytes
    p = tmp_path / f'oversized_{elem_type.name.lower()}.gguf'
    payload = struct.pack('<IQ', elem_type, 100_000_000)
    _write_gguf_kv(p, b'k', GGUFValueType.ARRAY, payload)
    with pytest.raises(ValueError, match='exceeds remaining file size'):
        GGUFReader(p)


def test_truncated_tensor_dims_rejected(tmp_path):
    # tensor declares 4 dims but file ends after 2 dims
    p = tmp_path / 'trunc_dims.gguf'
    buf = b'GGUF' + struct.pack('<IQQ', 3, 1, 0)
    name = b't'
    buf += struct.pack('<Q', len(name)) + name
    buf += struct.pack('<I', 4) + struct.pack('<QQ', 2, 2)
    p.write_bytes(buf)
    with pytest.raises(ValueError, match='exceeds file size'):
        GGUFReader(p)
