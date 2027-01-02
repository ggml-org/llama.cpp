"""Run with python -m unittest discover -s tests -p test_conversion_river1.py."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.torch import save_file
import torch

from conversion.base import gguf
from conversion.river1 import River1Model


class TestRiver1Conversion(unittest.TestCase):
    def test_tensor_layout(self):
        # Non-square matrices expose a transpose on the wrong axis.
        gate = torch.arange(24, dtype=torch.bfloat16).reshape(2, 4, 3)
        table = torch.arange(20, dtype=torch.bfloat16).reshape(5, 4)
        tensors = {
            "layers.0.mlp.expert_mlp.w_gate": gate,
            "layers.0.mlp.expert_mlp.w_up": gate + 50,
            "layers.0.mlp.expert_mlp.w_down": gate.transpose(1, 2).contiguous(),
            "layers.0.engram.table": table,
            "layers.0.engram.q": table + 1,
            "layers.0.engram.k": table + 2,
            **{f"layers.0.attn.sconv_k.weight.{i}": table[i].clone() for i in range(4)},
        }
        hparams = {"architectures": ["River1ForCausalLM"], "num_hidden_layers": 1, "short_conv_kernel": 4}
        for fuse in (False, True):
            with self.subTest(fuse=fuse), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                save_file(tensors, str(root / "model.safetensors"))
                model = River1Model(root, gguf.LlamaFileType.ALL_F32, root / "test.gguf",
                                    hparams=hparams, fuse_gate_up_exps=fuse)
                model.prepare_tensors()
                w = model.gguf_writer
                self.assertIsInstance(w.tensors[0]["blk.0.engram_table.weight"].tensor, gguf.LazyChunkedTensor)
                w.write_header_to_file(path=model.fname_out)
                w.write_kv_data_to_file()
                w.write_tensors_to_file()
                w.close()
                actual = {t.name: t.data.copy() for t in gguf.GGUFReader(model.fname_out).tensors}

                expected = {
                    "blk.0.engram_table.weight": table,
                    "blk.0.engram_gate.weight": (table.float() + 1) * (table.float() + 2),
                    "blk.0.attn_k_conv.weight": table[:4].flip(0).T,
                    "blk.0.ffn_down_exps.weight": gate,
                }
                transposed = gate.transpose(1, 2)
                if fuse:
                    expected["blk.0.ffn_gate_up_exps.weight"] = torch.cat([transposed, transposed + 50], dim=1)
                else:
                    expected["blk.0.ffn_gate_exps.weight"] = transposed
                    expected["blk.0.ffn_up_exps.weight"] = transposed + 50
                self.assertEqual(actual.keys(), expected.keys())
                for name, tensor in expected.items():
                    np.testing.assert_array_equal(actual[name], tensor.float().numpy(), err_msg=name)
