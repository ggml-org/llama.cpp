import struct
import numpy as np
import pytest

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


from gguf.constants import GGUFValueType, GGUFEndian


# Build a minimal, tensorless GGUF holding one or more key/value fields, with
# full control over element type and byte order, so the array fast paths in
# GGUFReader can be exercised directly.
_SCALAR_FMT = {
    GGUFValueType.UINT8:   'B', GGUFValueType.INT8:    'b',
    GGUFValueType.UINT16:  'H', GGUFValueType.INT16:   'h',
    GGUFValueType.UINT32:  'I', GGUFValueType.INT32:   'i',
    GGUFValueType.UINT64:  'Q', GGUFValueType.INT64:   'q',
    GGUFValueType.FLOAT32: 'f', GGUFValueType.FLOAT64: 'd',
    GGUFValueType.BOOL:    'B',
}


def _pack_scalar(end, vtype, val):
    if vtype == GGUFValueType.STRING:
        b = val.encode('utf-8')
        return struct.pack(end + 'Q', len(b)) + b
    return struct.pack(end + _SCALAR_FMT[vtype], val)


def _build_gguf(fields, big_endian=False):
    # fields: list of (key, elem_type, [values]); each is written as an ARRAY
    end = '>' if big_endian else '<'
    buf = b'GGUF' + struct.pack(end + 'IQQ', 3, 0, len(fields))  # ver 3, 0 tensors
    for key, etype, vals in fields:
        kb = key.encode('utf-8')
        buf += struct.pack(end + 'Q', len(kb)) + kb
        buf += struct.pack(end + 'I', GGUFValueType.ARRAY)
        buf += struct.pack(end + 'I', etype)
        buf += struct.pack(end + 'Q', len(vals))
        for v in vals:
            buf += _pack_scalar(end, etype, v)
    return buf


_STRINGS = ['alpha', '', 'a longer value', '\u03b4\u03b5']  # last is 4 UTF-8 bytes
_U32S = [0, 1, 1000, 4294967295]
_I16S = [-32768, -1, 0, 1, 32767]
_F32S = [1.5, -2.25, 0.0, 3.5]


@pytest.mark.parametrize('big_endian', [False, True], ids=['le', 'be'])
def test_string_array_fast_path(tmp_path, big_endian):
    p = tmp_path / 'strs.gguf'
    p.write_bytes(_build_gguf([('s', GGUFValueType.STRING, _STRINGS)], big_endian))
    f = GGUFReader(p).fields['s']
    assert f.types == [GGUFValueType.ARRAY, GGUFValueType.STRING]
    assert f.contents() == _STRINGS
    assert [f.contents(i) for i in range(len(_STRINGS))] == _STRINGS
    assert f.contents(slice(1, 3)) == _STRINGS[1:3]
    # one (length, data) pair per element, data index points at the bytes
    assert len(f.data) == len(_STRINGS)
    for idx, s in zip(f.data, _STRINGS):
        assert bytes(f.parts[idx].tobytes()) == s.encode('utf-8')


@pytest.mark.parametrize('big_endian', [False, True], ids=['le', 'be'])
@pytest.mark.parametrize('etype,vals', [
    (GGUFValueType.UINT32, _U32S),
    (GGUFValueType.INT16, _I16S),
    (GGUFValueType.FLOAT32, _F32S),
], ids=['u32', 'i16', 'f32'])
def test_numeric_array_fast_path(tmp_path, big_endian, etype, vals):
    p = tmp_path / 'nums.gguf'
    p.write_bytes(_build_gguf([('a', etype, vals)], big_endian))
    f = GGUFReader(p).fields['a']
    assert f.types == [GGUFValueType.ARRAY, etype]
    got = f.contents()
    if etype == GGUFValueType.FLOAT32:
        np.testing.assert_allclose(got, vals, rtol=1e-6)
    else:
        assert got == vals
    # one data index per element, each a single-element view
    assert len(f.data) == len(vals)
    assert all(len(f.parts[i]) == 1 for i in f.data)
    assert f.contents(2) == pytest.approx(vals[2]) if etype == GGUFValueType.FLOAT32 else f.contents(2) == vals[2]


def test_multiple_arrays_offsets_stay_aligned(tmp_path):
    # reading one array must leave the offset exactly at the next field
    p = tmp_path / 'multi.gguf'
    p.write_bytes(_build_gguf([
        ('s', GGUFValueType.STRING, _STRINGS),
        ('a', GGUFValueType.UINT32, _U32S),
        ('b', GGUFValueType.FLOAT32, _F32S),
    ]))
    r = GGUFReader(p)
    assert r.fields['s'].contents() == _STRINGS
    assert r.fields['a'].contents() == _U32S
    np.testing.assert_allclose(r.fields['b'].contents(), _F32S, rtol=1e-6)


def test_truncated_string_array_raises(tmp_path):
    p = tmp_path / 'trunc_s.gguf'
    full = _build_gguf([('s', GGUFValueType.STRING, ['ok', 'this one is cut off'])])
    p.write_bytes(full[:-6])  # chop into the last string's data
    with pytest.raises(ValueError, match='exceeds'):
        GGUFReader(p)


def test_truncated_numeric_array_raises(tmp_path):
    p = tmp_path / 'trunc_n.gguf'
    full = _build_gguf([('a', GGUFValueType.UINT32, [1, 2, 3, 4, 5])])
    p.write_bytes(full[:-6])  # chop into the trailing elements
    with pytest.raises(ValueError, match='exceeds remaining file size'):
        GGUFReader(p)


def test_metadata_array_write_through(tmp_path):
    # ReaderField.parts are plain ndarray views of the mmap; editing one and
    # flushing must persist, since in-tree scripts edit metadata this way
    p = tmp_path / 'wt.gguf'
    p.write_bytes(_build_gguf([('a', GGUFValueType.UINT32, [10, 20, 30, 40])]))
    r = GGUFReader(p, 'r+')
    f = r.fields['a']
    f.parts[f.data[1]][0] = 999
    f.parts[f.data[3]][0] = 7
    r.data.flush()
    del r
    assert GGUFReader(p).fields['a'].contents() == [10, 999, 30, 7]


def test_string_array_write_through(tmp_path):
    # same string length, edited in place through the part view
    p = tmp_path / 'wts.gguf'
    p.write_bytes(_build_gguf([('s', GGUFValueType.STRING, ['aaaa', 'bbbb'])]))
    r = GGUFReader(p, 'r+')
    f = r.fields['s']
    f.parts[f.data[0]][:] = np.frombuffer(b'cccc', dtype=np.uint8)
    r.data.flush()
    del r
    assert GGUFReader(p).fields['s'].contents() == ['cccc', 'bbbb']
