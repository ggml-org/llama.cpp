import numpy as np
import pytest

from gguf.lazy import LazyNumpyTensor


def test_from_eager_invalid_type_raises():
    with pytest.raises(TypeError, match="is not compatible with"):
        LazyNumpyTensor.from_eager("not_an_ndarray")


def test_from_eager_valid_and_already_lazy():
    arr = np.zeros((2, 3), dtype=np.float32)
    lazy = LazyNumpyTensor.from_eager(arr)
    assert isinstance(lazy, LazyNumpyTensor)
    assert LazyNumpyTensor.from_eager(lazy) is lazy
    assert np.array_equal(LazyNumpyTensor.to_eager(lazy), arr)
