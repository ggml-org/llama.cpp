from gguf.constants import MODEL_ARCH
from gguf.tensor_mapping import TensorNameMap


def test_granite_mapping_does_not_mutate_shared_block_mappings():
    key = "layers.0.attention.wq"
    expected = "blk.0.attn_q"

    assert TensorNameMap(MODEL_ARCH.LLAMA, 1).get_name(key) == expected
    TensorNameMap(MODEL_ARCH.GRANITE, 1)
    assert TensorNameMap(MODEL_ARCH.LLAMA, 1).get_name(key) == expected
