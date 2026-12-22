"""Run with: python -m unittest discover -s tests -p 'test_conversion_shards.py' -v."""

import itertools
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from conversion.base import LazyTorchTensor, ModelBase


class TestShardIndexing(unittest.TestCase):
    def check_shards(self, safetensors, indexed, lazy, duplicate):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            prefix = "model" if safetensors else "pytorch_model"
            suffix = "safetensors" if safetensors else "bin"
            parts = [f"{prefix}-{i:05d}-of-00002.{suffix}" for i in (1, 2)]
            first = {"a.weight": torch.tensor([1.0, 2.0])}
            second = {"b.weight": torch.tensor([3.0, 4.0])}
            if duplicate:
                second["a.weight"] = torch.tensor([5.0, 6.0])
            for part, tensors in zip(parts, (first, second)):
                if safetensors:
                    save_file(tensors, str(path / part))
                else:
                    torch.save(tensors, path / part)
            if indexed:
                index = {"weight_map": {"a.weight": parts[0], "b.weight": parts[1]}}
                (path / f"{prefix}.{suffix}.index.json").write_text(json.dumps(index), encoding="utf-8")

            model = object.__new__(ModelBase)
            model.dir_model = path
            model.lazy = lazy
            model._source_tensor_names = {}
            if duplicate:
                with self.assertRaises(ValueError) as raised:
                    model.index_local_tensors("model")
                self.assertIn("Duplicate tensor 'a.weight'", str(raised.exception))
                self.assertIn(parts[1], str(raised.exception))
            else:
                tensors = model.index_local_tensors("model")
                self.assertEqual(set(tensors), {"a.weight", "b.weight"})
                for name, expected in {**first, **second}.items():
                    actual = tensors[name]()
                    if lazy:
                        actual = LazyTorchTensor.to_eager(actual)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                del actual, tensors

    def test_valid_shards(self):
        for safetensors, indexed, lazy in itertools.product((False, True), repeat=3):
            with self.subTest(safetensors=safetensors, indexed=indexed, lazy=lazy):
                self.check_shards(safetensors, indexed, lazy, duplicate=False)

    def test_duplicate_shards(self):
        for safetensors, indexed, lazy in itertools.product((False, True), repeat=3):
            with self.subTest(safetensors=safetensors, indexed=indexed, lazy=lazy):
                self.check_shards(safetensors, indexed, lazy, duplicate=True)
