"""Test fused-expert LoRA conversion with small synthetic PEFT adapters.

Run from the repository root:
    python -m unittest discover -s tests -p 'test_conversion_fused_expert_lora.py' -v
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from conversion.base import gguf

EXPERTS, RANK, HIDDEN, INTERMEDIATE = 3, 2, 4, 3


class TestFusedExpertLoraConversion(unittest.TestCase):
    def _config(self):
        return {
            "model_type": "qwen2_moe",
            "architectures": ["Qwen2MoeForCausalLM"],
            "num_hidden_layers": 1,
            "hidden_size": HIDDEN,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "num_experts": EXPERTS,
            "moe_intermediate_size": INTERMEDIATE,
        }

    def _pack_b(self, b, layout: str):
        if layout == "rank_major":
            return b.permute(1, 2, 0).reshape(b.shape[1], RANK * EXPERTS)
        if layout == "grouped_by_expert":
            return b.permute(1, 0, 2).reshape(b.shape[1], EXPERTS * RANK)
        raise ValueError(f"unknown test layout: {layout}")

    def _weights(self, gate_up=True, down=True, b_layout="rank_major"):
        prefix = "base_model.model.model.layers.0.mlp.experts"
        weights = {}
        expected = {}

        if gate_up:
            a = torch.arange(EXPERTS * RANK * HIDDEN, dtype=torch.float32).reshape(EXPERTS, RANK, HIDDEN)
            b = torch.arange(EXPERTS * 2 * INTERMEDIATE * RANK, dtype=torch.float32).reshape(EXPERTS, 2 * INTERMEDIATE, RANK)
            weights[f"{prefix}.base_layer.lora_A.weight"] = a.flatten(0, 1)
            weights[f"{prefix}.base_layer.lora_B.weight"] = self._pack_b(b, b_layout)
            expected["gate"], expected["up"] = (b @ a).split(INTERMEDIATE, dim=1)

        if down:
            a = torch.arange(EXPERTS * RANK * INTERMEDIATE, dtype=torch.float32).reshape(EXPERTS, RANK, INTERMEDIATE)
            b = torch.arange(EXPERTS * HIDDEN * RANK, dtype=torch.float32).reshape(EXPERTS, HIDDEN, RANK)
            weights[f"{prefix}.lora_A.weight"] = a.flatten(0, 1)
            weights[f"{prefix}.lora_B.weight"] = self._pack_b(b, b_layout)
            expected["down"] = b @ a

        return weights, expected

    def _convert(self, adapter_config, weights, flags=()):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path / "config.json").write_text(json.dumps(self._config()), encoding="utf-8")
            (path / "adapter_config.json").write_text(json.dumps(adapter_config), encoding="utf-8")
            save_file(weights, str(path / "adapter_model.safetensors"))

            converter = Path(__file__).resolve().parents[1] / "convert_lora_to_gguf.py"
            output = path / "adapter.gguf"
            result = subprocess.run(
                [sys.executable, str(converter), str(path), "--base", str(path), "--outfile", str(output), *flags],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)

            reader = gguf.GGUFReader(output)
            tensors = {t.name: torch.from_numpy(t.data.copy()) for t in reader.tensors}
            del reader
            return tensors

    def _assert_projection_deltas(self, tensors, expected):
        self.assertEqual(len(tensors), 2 * len(expected))
        for projection, delta in expected.items():
            name = f"blk.0.ffn_{projection}_exps.weight"
            torch.testing.assert_close(tensors[f"{name}.lora_b"] @ tensors[f"{name}.lora_a"], delta)

    def test_unsloth_fused_experts(self):
        weights, expected = self._weights()
        adapter_config = {
            "r": RANK,
            "lora_alpha": 2 * RANK,
            "unsloth_fused_expert_lora": {
                "lora_A_layout": "grouped_by_expert",
                "lora_B_layout": "rank_major",
                "parameters": {p: {"num_experts": EXPERTS} for p in ("gate_up_proj", "down_proj")},
            },
        }
        self._assert_projection_deltas(self._convert(adapter_config, weights), expected)

    def test_unsloth_grouped_b_layout(self):
        weights, expected = self._weights(b_layout="grouped_by_expert")
        adapter_config = {
            "r": RANK,
            "lora_alpha": 2 * RANK,
            "unsloth_fused_expert_lora": {
                "lora_A_layout": "grouped_by_expert",
                "lora_B_layout": "grouped_by_expert",
                "parameters": {p: {"num_experts": EXPERTS} for p in ("gate_up_proj", "down_proj")},
            },
        }
        self._assert_projection_deltas(self._convert(adapter_config, weights, ("--no-lazy",)), expected)

    def test_peft_target_parameters(self):
        weights, expected = self._weights()
        adapter_config = {
            "r": RANK,
            "lora_alpha": 2 * RANK,
            "target_parameters": [
                "model.layers.0.mlp.experts.gate_up_proj",
                "model.layers.0.mlp.experts.down_proj",
            ],
        }
        self._assert_projection_deltas(self._convert(adapter_config, weights), expected)

    def test_peft_target_parameters_down_only(self):
        weights, expected = self._weights(gate_up=False)
        adapter_config = {
            "r": RANK,
            "lora_alpha": 2 * RANK,
            "target_parameters": ["model.layers.0.mlp.experts.down_proj"],
        }
        self._assert_projection_deltas(self._convert(adapter_config, weights), expected)


if __name__ == "__main__":
    unittest.main()
