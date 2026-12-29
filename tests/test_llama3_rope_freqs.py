"""Test llama3 rope_freqs generation for converter classes; no model downloads required.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_llama3_rope_freqs.py' -v
"""

import unittest

import torch

from conversion.base import ModelBase, TextModel
from conversion.llama import LlamaModel
from conversion.qwen import Qwen2Model, Qwen3Model
import gguf


LLAMA3 = {"rope_type": "llama3", "rope_theta": 500000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0, "original_max_position_embeddings": 8192}


def make_model(cls: type[TextModel], rope_parameters: dict) -> TextModel:
    model = object.__new__(cls)
    model.hparams = {"hidden_size": 2048, "num_attention_heads": 16, "head_dim": 128}
    model.rope_parameters = dict(rope_parameters)
    return model


def rope_freqs(model: TextModel) -> list[tuple[str, torch.Tensor]]:
    name = gguf.TENSOR_NAMES[gguf.MODEL_TENSOR.ROPE_FREQS] + ".weight"
    return [(n, t) for n, t in model.generate_extra_tensors() if n == name]


class TestLlama3RopeFreqs(unittest.TestCase):
    def test_qwen3_matches_llama(self):
        qwen3 = rope_freqs(make_model(Qwen3Model, LLAMA3))
        llama = rope_freqs(make_model(LlamaModel, LLAMA3))
        self.assertEqual(len(qwen3), 1)
        self.assertEqual(qwen3[0][1].shape, (64,))
        self.assertTrue(torch.equal(qwen3[0][1], llama[0][1]))
        # high-frequency dims are unscaled, low-frequency dims get the full factor
        self.assertEqual(float(qwen3[0][1][0]), 1.0)
        self.assertEqual(float(qwen3[0][1][-1]), 8.0)

    def test_no_rope_freqs_without_llama3(self):
        for rope_parameters in ({}, {"rope_theta": 1000000.0}, {"rope_type": "linear", "factor": 2.0}):
            with self.subTest(rope_parameters=rope_parameters):
                self.assertEqual(rope_freqs(make_model(Qwen3Model, rope_parameters)), [])

    def test_unsupported_arch_fails(self):
        model = make_model(Qwen2Model, LLAMA3)
        model.gguf_writer = gguf.GGUFWriter(None, gguf.MODEL_ARCH_NAMES[gguf.MODEL_ARCH.QWEN2])
        original = ModelBase.prepare_tensors
        ModelBase.prepare_tensors = lambda self: None
        try:
            with self.assertRaises(NotImplementedError):
                model.prepare_tensors()
        finally:
            ModelBase.prepare_tensors = original


if __name__ == "__main__":
    unittest.main()
