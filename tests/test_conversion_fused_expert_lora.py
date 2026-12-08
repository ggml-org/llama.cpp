"""Run with python -m unittest discover -s tests -p test_conversion_lora.py."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from conversion.base import gguf


class TestLoraConversion(unittest.TestCase):
    def test_unsloth_fused_experts(self):
        experts, rank, hidden, intermediate = 3, 2, 4, 3
        config = {
            "model_type": "qwen2_moe",
            "architectures": ["Qwen2MoeForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": hidden,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_experts": experts,
            "moe_intermediate_size": intermediate,
        }
        adapter = {
            "r": rank,
            "lora_alpha": 2 * rank,
            "unsloth_fused_expert_lora": {
                "lora_A_layout": "grouped_by_expert",
                "lora_B_layout": "rank_major",
                "parameters": {p: {"num_experts": experts} for p in ("gate_up_proj", "down_proj")},
            },
        }
        weights = {}
        expected = {}
        prefix = "base_model.model.model.layers.0.mlp.experts"
        for wrapper, inputs, outputs in ((".base_layer", hidden, 2 * intermediate), ("", intermediate, hidden)):
            a = torch.arange(experts * rank * inputs, dtype=torch.float32).reshape(experts, rank, inputs)
            b = torch.arange(experts * outputs * rank, dtype=torch.float32).reshape(experts, outputs, rank)
            weights[f"{prefix}{wrapper}.lora_A.weight"] = a.flatten(0, 1)
            weights[f"{prefix}{wrapper}.lora_B.weight"] = b.permute(1, 2, 0).reshape(outputs, rank * experts)
            if wrapper:
                expected["gate"], expected["up"] = (b @ a).split(intermediate, dim=1)
            else:
                expected["down"] = b @ a

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps(config), encoding="utf-8")
            (path / "adapter_config.json").write_text(json.dumps(adapter), encoding="utf-8")
            save_file(weights, str(path / "adapter_model.safetensors"))
            converter = Path(__file__).resolve().parents[1] / "convert_lora_to_gguf.py"
            for flags in ([], ["--no-lazy"]):
                with self.subTest(flags=flags):
                    output = path / "adapter.gguf"
                    result = subprocess.run(
                        [sys.executable, str(converter), str(path), "--base", str(path), "--outfile", str(output), *flags],
                        capture_output=True, text=True,
                    )
                    self.assertEqual(result.returncode, 0, result.stderr)
                    reader = gguf.GGUFReader(output)
                    tensors = {t.name: torch.tensor(t.data.copy()) for t in reader.tensors}
                    del reader
                    self.assertEqual(len(tensors), 6)
                    for projection, delta in expected.items():
                        name = f"blk.0.ffn_{projection}_exps.weight"
                        torch.testing.assert_close(tensors[f"{name}.lora_b"] @ tensors[f"{name}.lora_a"], delta)
