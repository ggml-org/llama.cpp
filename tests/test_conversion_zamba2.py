"""Test Zamba2 converter adapter validation with synthetic checkpoints.

No GPU or model downloads required. Run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_zamba2.py' -v

Covers:
  1. Valid attention adapter pair
  2. Valid MLP adapter pair
  3. Missing up projection
  4. Missing down projection
  5. Disabled adapters (use_shared_*_adapter=False)
  6. Unknown adapter names
  7. Malformed .weight.extra suffix
  8. Duplicate normalized visit indices (0 vs 00)
  9. Reversed dictionary insertion order
  10. Multiple shared transformer blocks (num_mem_blocks=2)
  11. Real checkpoint tensor inventory validation
  12. Adapter merge numerical verification (modify_tensors)
  13. Two shared blocks with four hybrid visits
  14. Complete tensor preparation (no duplicate GGUF names)
"""

from __future__ import annotations

import json
import re
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors.torch import save_file

from conversion.base import gguf
from conversion.zamba2 import Zamba2Model


# Minimal Zamba2 1.2B-like config: 6 layers, 1 hybrid at layer 2
_BASE_HPARAMS = {
    "model_type": "zamba2",
    "architectures": ["Zamba2ForCausalLM"],
    "num_hidden_layers": 6,
    "hidden_size": 16,
    "intermediate_size": 32,
    "num_attention_heads": 2,
    "num_key_value_heads": 2,
    "attention_head_dim": 16,
    "mamba_expand": 2,
    "mamba_d_conv": 4,
    "mamba_d_state": 16,
    "mamba_headdim": 16,
    "num_mem_blocks": 1,
    "vocab_size": 64,
    "use_shared_attention_adapter": True,
    "use_shared_mlp_adapter": True,
    "use_mem_rope": False,
    "layers_block_type": ["mamba", "mamba", "hybrid", "mamba", "mamba", "mamba"],
}

# Shared block is on layer 2 (the first hybrid layer with num_mem_blocks=1).
_SRC_LAYER = 2


def _dim(value: object) -> int:
    """Extract an integer dimension from a config value, or raise TypeError."""
    if type(value) is not int:
        raise TypeError(f"Expected an integer dimension, got {value!r}")
    return value


def _adapter_name(layer: int, adapter_type: str, visit: int, seq: int) -> str:
    """Build a canonical adapter tensor name."""
    if adapter_type.startswith("linear_"):
        section = f"self_attn.{adapter_type}"
    else:
        section = f"feed_forward.{adapter_type}"
    return f"model.layers.{layer}.shared_transformer.{section}.{visit}.{seq}.weight"


def _make_adapter_pair(layer: int, adapter_type: str, visit: int,
                       in_dim: int, rank: int, out_dim: int) -> dict[str, torch.Tensor]:
    """Create a down (seq=0) + up (seq=1) adapter pair.

    down: (rank, in_dim)  — projects base weight input dim down to rank
    up:   (out_dim, rank) — projects rank back up to base weight output dim
    merge: weight + up @ down = (out_dim, in_dim)
    """
    return {
        _adapter_name(layer, adapter_type, visit, 0): torch.randn(rank, in_dim),
        _adapter_name(layer, adapter_type, visit, 1): torch.randn(out_dim, rank),
    }


def _adapter_dims(hp: dict) -> dict[str, tuple[int, int]]:
    """Return (in_dim, out_dim) per adapter type for given hparams.

    Attention adapters match Q/K/V projections: input is 2*h (concat), output is n*head_dim.
    MLP adapter matches gate_up_proj: input is h, output is 2*ff.
    """
    h = _dim(hp["hidden_size"])
    n_attn = _dim(hp["num_attention_heads"])
    n_kv = _dim(hp.get("num_key_value_heads", n_attn))
    head_dim = _dim(hp.get("attention_head_dim", 2 * h // n_attn))
    ff = _dim(hp.get("intermediate_size", 2 * h))
    return {
        "linear_q_adapter_list": (2 * h, n_attn * head_dim),
        "linear_k_adapter_list": (2 * h, n_kv * head_dim),
        "linear_v_adapter_list": (2 * h, n_kv * head_dim),
        "gate_up_proj_adapter_list": (h, 2 * ff),
    }


def _make_all_adapters(src_layer: int, visit: int, hp: dict,
                       rank: int = 4) -> dict[str, torch.Tensor]:
    """Create all adapter pairs for one visit on one source layer."""
    dims = _adapter_dims(hp)
    tensors: dict[str, torch.Tensor] = {}
    for atype, (in_dim, out_dim) in dims.items():
        tensors.update(_make_adapter_pair(src_layer, atype, visit, in_dim, rank, out_dim))
    return tensors


def _minimal_tensors(hparams: dict | None = None) -> dict[str, torch.Tensor]:
    """Create the minimal set of non-adapter tensors for a valid Zamba2 checkpoint.

    Tensor naming follows the actual Zyphra checkpoint conventions:
      - Pure Mamba layers:  model.layers.{i}.mamba.*
      - Hybrid Mamba:       model.layers.{i}.mamba_decoder.mamba.*
      - Hybrid input norm:  model.layers.{i}.mamba_decoder.input_layernorm.weight
      - Pure input norm:    model.layers.{i}.input_layernorm.weight
      - Shared transformer: model.layers.{i}.shared_transformer.*
      - Linear mixing:      model.layers.{i}.linear.weight  shape (h, h)
    """
    hp = hparams or _BASE_HPARAMS
    h = _dim(hp["hidden_size"])
    n_attn = _dim(hp["num_attention_heads"])
    ff = _dim(hp.get("intermediate_size", 2 * h))
    n_layers = _dim(hp["num_hidden_layers"])
    vocab = _dim(hp["vocab_size"])
    d_inner = _dim(hp.get("mamba_expand", 2)) * h
    headdim = _dim(hp.get("mamba_headdim", 64))
    n_heads = d_inner // headdim
    d_state = _dim(hp.get("mamba_d_state", 16))
    d_conv = _dim(hp.get("mamba_d_conv", 4))
    n_group = _dim(hp.get("n_groups", hp.get("mamba_ngroups", 1)))
    n_kv = _dim(hp.get("num_key_value_heads", n_attn))
    head_dim = _dim(hp.get("attention_head_dim", 2 * h // n_attn))

    tensors: dict[str, torch.Tensor] = {
        "model.embed_tokens.weight": torch.randn(vocab, h),
        "model.final_layernorm.weight": torch.ones(h),
        "lm_head.weight": torch.randn(vocab, h),
    }

    block_types_raw = hp.get("layers_block_type", ["mamba"] * n_layers)
    if not isinstance(block_types_raw, list):
        raise TypeError(f"Expected a list for layers_block_type, got {block_types_raw!r}")
    block_types: list[str] = block_types_raw
    hybrid_indices = [i for i, t in enumerate(block_types) if t == "hybrid"]
    num_mem = _dim(hp.get("num_mem_blocks", 1))
    src_layers = hybrid_indices[:num_mem]

    for i in range(n_layers):
        pfx = f"model.layers.{i}"
        is_hybrid = block_types[i] == "hybrid"

        # SSM tensor prefix differs between pure Mamba and hybrid layers
        if is_hybrid:
            ssm_pfx = f"{pfx}.mamba_decoder.mamba"
        else:
            ssm_pfx = f"{pfx}.mamba"

        # SSM tensors (all layers have Mamba-2)
        tensors[f"{ssm_pfx}.in_proj.weight"] = torch.randn(2 * d_inner + 2 * n_group * d_state + n_heads, h)
        tensors[f"{ssm_pfx}.conv1d.weight"] = torch.randn(d_inner + 2 * n_group * d_state, 1, d_conv)
        tensors[f"{ssm_pfx}.conv1d.bias"] = torch.randn(d_inner + 2 * n_group * d_state)
        tensors[f"{ssm_pfx}.out_proj.weight"] = torch.randn(h, d_inner)
        tensors[f"{ssm_pfx}.dt_bias"] = torch.randn(n_heads)
        tensors[f"{ssm_pfx}.A_log"] = torch.randn(n_heads)
        tensors[f"{ssm_pfx}.D"] = torch.randn(n_heads)
        tensors[f"{ssm_pfx}.norm.weight"] = torch.ones(d_inner)

        # Input layernorm: at layer root for pure Mamba, under mamba_decoder for hybrid
        if is_hybrid:
            tensors[f"{pfx}.mamba_decoder.input_layernorm.weight"] = torch.ones(h)
        else:
            tensors[f"{pfx}.input_layernorm.weight"] = torch.ones(h)

        if is_hybrid:
            # Linear mixing weight: (h, h)
            tensors[f"{pfx}.linear.weight"] = torch.randn(h, h)

            if i in src_layers:
                # Shared transformer tensors (only on source layers)
                tensors[f"{pfx}.shared_transformer.input_layernorm.weight"] = torch.ones(2 * h)
                tensors[f"{pfx}.shared_transformer.self_attn.q_proj.weight"] = torch.randn(n_attn * head_dim, 2 * h)
                tensors[f"{pfx}.shared_transformer.self_attn.k_proj.weight"] = torch.randn(n_kv * head_dim, 2 * h)
                tensors[f"{pfx}.shared_transformer.self_attn.v_proj.weight"] = torch.randn(n_kv * head_dim, 2 * h)
                tensors[f"{pfx}.shared_transformer.self_attn.o_proj.weight"] = torch.randn(h, n_attn * head_dim)
                # FFN input is h, NOT 2*h (only attention gets the concatenated input)
                tensors[f"{pfx}.shared_transformer.feed_forward.gate_up_proj.weight"] = torch.randn(2 * ff, h)
                tensors[f"{pfx}.shared_transformer.feed_forward.down_proj.weight"] = torch.randn(h, ff)
                # pre_ff_layernorm is inside shared_transformer
                tensors[f"{pfx}.shared_transformer.pre_ff_layernorm.weight"] = torch.ones(h)

    return tensors


def _build_model(tensors: dict[str, torch.Tensor], hparams: dict | None = None) -> Zamba2Model:
    """Construct a Zamba2Model from synthetic tensors. Does NOT run conversion."""
    hp = dict(hparams or _BASE_HPARAMS)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d)
        (path / "config.json").write_text(json.dumps(hp))
        save_file(tensors, str(path / "model.safetensors"))
        return Zamba2Model(
            path,
            gguf.LlamaFileType.ALL_F32,
            path / "out.gguf",
            hparams=hp,
            eager=True,
        )


class TestZamba2AdapterValidation(unittest.TestCase):
    """Test adapter parsing and validation in Zamba2Model.__init__."""

    def test_valid_attention_adapter_pair(self):
        """Test 1: Valid q/k/v attention adapter pairs are accepted."""
        tensors = _minimal_tensors()
        dims = _adapter_dims(_BASE_HPARAMS)
        for atype in ("linear_q_adapter_list", "linear_k_adapter_list", "linear_v_adapter_list"):
            in_dim, out_dim = dims[atype]
            tensors.update(_make_adapter_pair(_SRC_LAYER, atype, 0, in_dim, 4, out_dim))
        # MLP adapters also needed to avoid missing-adapter errors during modify_tensors
        in_dim, out_dim = dims["gate_up_proj_adapter_list"]
        tensors.update(_make_adapter_pair(_SRC_LAYER, "gate_up_proj_adapter_list", 0, in_dim, 4, out_dim))
        model = _build_model(tensors)
        for atype in ("linear_q_adapter_list", "linear_k_adapter_list", "linear_v_adapter_list"):
            self.assertIn(f"{_SRC_LAYER}.{atype}.0.0", model._adapter_cache)
            self.assertIn(f"{_SRC_LAYER}.{atype}.0.1", model._adapter_cache)

    def test_valid_mlp_adapter_pair(self):
        """Test 2: Valid gate_up_proj MLP adapter pair is accepted."""
        tensors = _minimal_tensors()
        dims = _adapter_dims(_BASE_HPARAMS)
        in_dim, out_dim = dims["gate_up_proj_adapter_list"]
        tensors.update(_make_adapter_pair(_SRC_LAYER, "gate_up_proj_adapter_list", 0, in_dim, 4, out_dim))
        model = _build_model(tensors)
        self.assertIn(f"{_SRC_LAYER}.gate_up_proj_adapter_list.0.0", model._adapter_cache)
        self.assertIn(f"{_SRC_LAYER}.gate_up_proj_adapter_list.0.1", model._adapter_cache)

    def test_missing_up_projection(self):
        """Test 3: Missing up projection (seq=1) causes ValueError during modify_tensors."""
        hp = dict(_BASE_HPARAMS)
        tensors = _minimal_tensors(hp)
        dims = _adapter_dims(hp)
        # Only add down projection (seq=0), no up (seq=1)
        in_dim, _ = dims["linear_q_adapter_list"]
        tensors[_adapter_name(_SRC_LAYER, "linear_q_adapter_list", 0, 0)] = torch.randn(4, in_dim)
        # Also add adapters for k, v, and mlp to avoid unrelated failures
        for atype in ("linear_k_adapter_list", "linear_v_adapter_list"):
            ad_in, ad_out = dims[atype]
            tensors.update(_make_adapter_pair(_SRC_LAYER, atype, 0, ad_in, 4, ad_out))
        mlp_in, mlp_out = dims["gate_up_proj_adapter_list"]
        tensors.update(_make_adapter_pair(_SRC_LAYER, "gate_up_proj_adapter_list", 0, mlp_in, 4, mlp_out))
        model = _build_model(tensors)
        # The missing up projection manifests at merge time in modify_tensors
        q_weight_name = f"model.layers.{_SRC_LAYER}.shared_transformer.self_attn.q_proj.weight"
        with self.assertRaises(ValueError):
            list(model.modify_tensors(tensors[q_weight_name], q_weight_name, _SRC_LAYER))

    def test_missing_down_projection(self):
        """Test 4: Missing down projection (seq=0) causes ValueError during modify_tensors."""
        hp = dict(_BASE_HPARAMS)
        tensors = _minimal_tensors(hp)
        dims = _adapter_dims(hp)
        # Only add up projection (seq=1), no down (seq=0)
        _, out_dim = dims["linear_q_adapter_list"]
        tensors[_adapter_name(_SRC_LAYER, "linear_q_adapter_list", 0, 1)] = torch.randn(out_dim, 4)
        for atype in ("linear_k_adapter_list", "linear_v_adapter_list"):
            ad_in, ad_out = dims[atype]
            tensors.update(_make_adapter_pair(_SRC_LAYER, atype, 0, ad_in, 4, ad_out))
        mlp_in, mlp_out = dims["gate_up_proj_adapter_list"]
        tensors.update(_make_adapter_pair(_SRC_LAYER, "gate_up_proj_adapter_list", 0, mlp_in, 4, mlp_out))
        model = _build_model(tensors)
        q_weight_name = f"model.layers.{_SRC_LAYER}.shared_transformer.self_attn.q_proj.weight"
        with self.assertRaises(ValueError):
            list(model.modify_tensors(tensors[q_weight_name], q_weight_name, _SRC_LAYER))

    def test_disabled_adapters(self):
        """Test 5: Disabled adapters (use_shared_*_adapter=False) work without adapter tensors."""
        hp = dict(_BASE_HPARAMS)
        hp["use_shared_attention_adapter"] = False
        hp["use_shared_mlp_adapter"] = False
        tensors = _minimal_tensors(hp)
        model = _build_model(tensors, hp)
        self.assertEqual(len(model._adapter_cache), 0)

    def test_unknown_adapter_names_rejected(self):
        """Test 6: Unknown adapter tensor names are rejected."""
        tensors = _minimal_tensors()
        # Add a tensor with 'adapter' in the name but not matching the pattern
        tensors[f"model.layers.{_SRC_LAYER}.shared_transformer.self_attn.mystery_adapter.0.weight"] = torch.randn(4, 16)
        with self.assertRaisesRegex(ValueError, "Unrecognized Zamba2 adapter tensor"):
            _build_model(tensors)

    def test_malformed_weight_extra_suffix_rejected(self):
        """Test 7: Malformed .weight.extra suffix is rejected."""
        tensors = _minimal_tensors()
        tensors.update(_make_all_adapters(_SRC_LAYER, 0, _BASE_HPARAMS))
        # Add malformed tensor with trailing .extra
        malformed = (
            f"model.layers.{_SRC_LAYER}.shared_transformer."
            f"self_attn.linear_q_adapter_list.0.0.weight.extra"
        )
        tensors[malformed] = torch.randn(4, 16)
        with self.assertRaisesRegex(ValueError, "Unrecognized Zamba2 adapter tensor"):
            _build_model(tensors)

    def test_duplicate_visit_indices_0_and_00(self):
        """Test 8: Visit indices '0' and '00' both normalize to int 0, causing duplicate slot."""
        hp = dict(_BASE_HPARAMS)
        hp["layers_block_type"] = ["mamba", "mamba", "hybrid", "mamba", "mamba", "hybrid"]
        tensors = _minimal_tensors(hp)
        dims = _adapter_dims(hp)
        # Add adapters using string "0" visit (normal)
        tensors.update(_make_all_adapters(_SRC_LAYER, 0, hp))
        # Manually add an adapter with "00" visit index — should collide with "0"
        in_dim, out_dim = dims["linear_q_adapter_list"]
        # Inject raw names with "00" that the int() normalization maps to 0
        name_00_down = f"model.layers.{_SRC_LAYER}.shared_transformer.self_attn.linear_q_adapter_list.00.0.weight"
        tensors[name_00_down] = torch.randn(4, in_dim)
        name_00_up = f"model.layers.{_SRC_LAYER}.shared_transformer.self_attn.linear_q_adapter_list.00.1.weight"
        tensors[name_00_up] = torch.randn(out_dim, 4)
        with self.assertRaisesRegex(ValueError, "Duplicate Zamba2 adapter slot"):
            _build_model(tensors, hp)

    def test_reversed_dictionary_order(self):
        """Test 9: Adapter parsing works regardless of tensor insertion order."""
        tensors = _minimal_tensors()
        dims = _adapter_dims(_BASE_HPARAMS)
        # Add adapters in reverse visit order (up first, then down)
        for atype in ("linear_q_adapter_list", "linear_k_adapter_list",
                      "linear_v_adapter_list", "gate_up_proj_adapter_list"):
            in_dim, out_dim = dims[atype]
            tensors[_adapter_name(_SRC_LAYER, atype, 0, 1)] = torch.randn(out_dim, 4)
            tensors[_adapter_name(_SRC_LAYER, atype, 0, 0)] = torch.randn(4, in_dim)
        model = _build_model(tensors)
        self.assertEqual(len(model._adapter_cache), 8)

    def test_multiple_shared_blocks(self):
        """Test 10: num_mem_blocks=2 with two separate source layers."""
        hp = dict(_BASE_HPARAMS)
        hp["num_mem_blocks"] = 2
        hp["layers_block_type"] = ["mamba", "hybrid", "mamba", "hybrid", "mamba", "mamba"]
        # Hybrid indices: [1, 3]. With num_mem_blocks=2, both are source layers.
        # Layer 1 is block 0 (global visit 0), layer 3 is block 1 (global visit 1).
        tensors = _minimal_tensors(hp)
        for visit, src_layer in enumerate((1, 3)):
            tensors.update(_make_all_adapters(src_layer, visit, hp))
        model = _build_model(tensors, hp)
        # Source layer 1 caches visit 0, source layer 3 caches visit 1
        self.assertIn("1.linear_q_adapter_list.0.0", model._adapter_cache)
        self.assertIn("3.linear_q_adapter_list.1.0", model._adapter_cache)

    def test_adapter_names_set_populated(self):
        """Verify _adapter_names tracks all recognized adapter tensor names."""
        tensors = _minimal_tensors()
        tensors.update(_make_all_adapters(_SRC_LAYER, 0, _BASE_HPARAMS))
        model = _build_model(tensors)
        self.assertEqual(len(model._adapter_names), 8)
        for name in model._adapter_names:
            self.assertIn("adapter", name)

    def test_modify_tensors_skips_recognized_adapters(self):
        """Verify modify_tensors returns nothing for recognized adapter names."""
        tensors = _minimal_tensors()
        tensors.update(_make_all_adapters(_SRC_LAYER, 0, _BASE_HPARAMS))
        model = _build_model(tensors)
        dims = _adapter_dims(_BASE_HPARAMS)
        in_dim, _ = dims["linear_q_adapter_list"]
        adapter_name = _adapter_name(_SRC_LAYER, "linear_q_adapter_list", 0, 0)
        result = list(model.modify_tensors(torch.randn(4, in_dim), adapter_name, _SRC_LAYER))
        self.assertEqual(result, [])

    def test_non_adapter_tensor_not_skipped(self):
        """Verify non-adapter tensors with 'adapter' as substring are NOT silently skipped."""
        tensors = _minimal_tensors()
        # A hypothetical tensor name containing "adapter" that is NOT an adapter
        bad_name = f"model.layers.{_SRC_LAYER}.shared_transformer.self_attn.adapter_config.weight"
        tensors[bad_name] = torch.randn(16)
        with self.assertRaisesRegex(ValueError, "Unrecognized Zamba2 adapter tensor"):
            _build_model(tensors)

    def test_modify_tensors_merges_adapters(self):
        """Verify modify_tensors produces weight + up @ down with exact FP32 equality."""
        hp = dict(_BASE_HPARAMS)
        tensors = _minimal_tensors(hp)
        dims = _adapter_dims(hp)
        rank = 4

        # Use deterministic adapter values for verification
        torch.manual_seed(42)
        tensors.update(_make_all_adapters(_SRC_LAYER, 0, hp, rank=rank))
        model = _build_model(tensors, hp)

        # Verify Q projection adapter merge
        q_name = f"model.layers.{_SRC_LAYER}.shared_transformer.self_attn.q_proj.weight"
        q_weight = tensors[q_name]
        in_dim, out_dim = dims["linear_q_adapter_list"]
        down = tensors[_adapter_name(_SRC_LAYER, "linear_q_adapter_list", 0, 0)]
        up = tensors[_adapter_name(_SRC_LAYER, "linear_q_adapter_list", 0, 1)]
        expected = q_weight.float() + up.float() @ down.float()

        results = list(model.modify_tensors(q_weight, q_name, _SRC_LAYER))
        self.assertEqual(len(results), 1)
        _, merged = results[0]
        self.assertTrue(torch.equal(merged.float(), expected),
                        f"Merged Q weight does not match expected.\n"
                        f"Max diff: {(merged.float() - expected).abs().max().item()}")

        # Verify MLP (gate_up_proj) adapter merge
        mlp_name = f"model.layers.{_SRC_LAYER}.shared_transformer.feed_forward.gate_up_proj.weight"
        mlp_weight = tensors[mlp_name]
        mlp_in, mlp_out = dims["gate_up_proj_adapter_list"]
        mlp_down = tensors[_adapter_name(_SRC_LAYER, "gate_up_proj_adapter_list", 0, 0)]
        mlp_up = tensors[_adapter_name(_SRC_LAYER, "gate_up_proj_adapter_list", 0, 1)]
        mlp_expected = mlp_weight.float() + mlp_up.float() @ mlp_down.float()

        mlp_results = list(model.modify_tensors(mlp_weight, mlp_name, _SRC_LAYER))
        self.assertEqual(len(mlp_results), 1)
        _, mlp_merged = mlp_results[0]
        self.assertTrue(torch.equal(mlp_merged.float(), mlp_expected),
                        f"Merged MLP weight does not match expected.\n"
                        f"Max diff: {(mlp_merged.float() - mlp_expected).abs().max().item()}")

    def test_two_shared_blocks_four_hybrid_visits(self):
        """Test 13: Two shared blocks across four hybrid layers (global visits 0,1,2,3).

        Block 0 (source=layer 1) serves visits 0 and 2 (layers 1 and 4).
        Block 1 (source=layer 2) serves visits 1 and 3 (layers 2 and 5).

        Numerically verifies all 16 merged matrices (4 projections × 4 destinations).
        """
        hp = dict(_BASE_HPARAMS)
        hp["num_mem_blocks"] = 2
        hp["num_hidden_layers"] = 8
        hp["layers_block_type"] = ["mamba", "hybrid", "hybrid", "mamba", "hybrid", "hybrid", "mamba", "mamba"]
        # Hybrid indices: [1, 2, 4, 5]
        # Block 0 (src=1): serves layers 1 (visit 0), 4 (visit 2)
        # Block 1 (src=2): serves layers 2 (visit 1), 5 (visit 3)

        torch.manual_seed(99)
        tensors = _minimal_tensors(hp)
        rank = 4

        # Adapters on source layer 1 for visits 0, 2
        for visit in (0, 2):
            tensors.update(_make_all_adapters(1, visit, hp, rank=rank))
        # Adapters on source layer 2 for visits 1, 3
        for visit in (1, 3):
            tensors.update(_make_all_adapters(2, visit, hp, rank=rank))

        model = _build_model(tensors, hp)

        # Verify adapter cache has entries for both source layers and all visits
        for visit in (0, 2):
            self.assertIn(f"1.linear_q_adapter_list.{visit}.0", model._adapter_cache)
            self.assertIn(f"1.gate_up_proj_adapter_list.{visit}.1", model._adapter_cache)
        for visit in (1, 3):
            self.assertIn(f"2.linear_q_adapter_list.{visit}.0", model._adapter_cache)
            self.assertIn(f"2.gate_up_proj_adapter_list.{visit}.1", model._adapter_cache)

        # Projection tail → (adapter_type, expected GGUF prefix)
        projections = {
            "self_attn.q_proj.weight": ("linear_q_adapter_list", "attn_q"),
            "self_attn.k_proj.weight": ("linear_k_adapter_list", "attn_k"),
            "self_attn.v_proj.weight": ("linear_v_adapter_list", "attn_v"),
            "feed_forward.gate_up_proj.weight": ("gate_up_proj_adapter_list", "ffn_up"),
        }

        # (source_layer, target_layers, global_visits_per_target)
        blocks = [
            (1, [1, 4], [0, 2]),
            (2, [2, 5], [1, 3]),
        ]

        for src, targets, visits in blocks:
            for tail, (adapter_type, gguf_prefix) in projections.items():
                hf_name = f"model.layers.{src}.shared_transformer.{tail}"
                weight = tensors[hf_name]
                results = list(model.modify_tensors(weight, hf_name, src))
                self.assertEqual(len(results), len(targets),
                                 f"src={src} {tail}: expected {len(targets)} outputs, got {len(results)}")

                for (gguf_name, merged), tgt, gv in zip(results, targets, visits):
                    # Verify exact GGUF destination name
                    expected_gguf = f"blk.{tgt}.{gguf_prefix}.weight"
                    self.assertEqual(gguf_name, expected_gguf,
                                     f"src={src} {tail} → layer {tgt}")

                    # Verify numerical merge: weight + up @ down
                    down = tensors[_adapter_name(src, adapter_type, gv, 0)]
                    up = tensors[_adapter_name(src, adapter_type, gv, 1)]
                    expected_data = weight.float() + up.float() @ down.float()
                    torch.testing.assert_close(
                        merged.float(), expected_data,
                        rtol=0, atol=0,
                        msg=f"src={src} {adapter_type} visit={gv} → layer {tgt}",
                    )

    def test_prepare_tensors_no_duplicate_gguf_names(self):
        """Test 14: Complete tensor preparation produces no duplicate GGUF names.

        Uses the full prepare_tensors pipeline which calls modify_tensors for
        every tensor and adds them to gguf_writer. The writer itself rejects
        duplicates via add_tensor_info().
        """
        hp = dict(_BASE_HPARAMS)
        tensors = _minimal_tensors(hp)
        tensors.update(_make_all_adapters(_SRC_LAYER, 0, hp))

        with tempfile.TemporaryDirectory() as d:
            path = Path(d)
            (path / "config.json").write_text(json.dumps(hp))
            save_file(tensors, str(path / "model.safetensors"))
            model = Zamba2Model(
                path,
                gguf.LlamaFileType.ALL_F32,
                path / "out.gguf",
                hparams=hp,
                eager=True,
            )

            model.set_gguf_parameters()
            model.prepare_tensors()
            seen_names = set(model.gguf_writer.tensors[0])

            # Verify key tensors are present
            self.assertIn("token_embd.weight", seen_names)
            self.assertIn("output_norm.weight", seen_names)
            # Hybrid layer 2 should have both attn_norm and post_attention_norm
            self.assertIn("blk.2.attn_norm.weight", seen_names)
            self.assertIn("blk.2.post_attention_norm.weight", seen_names)
            self.assertIn("blk.2.ffn_norm.weight", seen_names)
            # Pure Mamba layer 0 should have attn_norm but not post_attention_norm
            self.assertIn("blk.0.attn_norm.weight", seen_names)
            self.assertNotIn("blk.0.post_attention_norm.weight", seen_names)


class TestZamba2NGroupsDimensions(unittest.TestCase):
    """Regression test for mamba_ngroups config key and SSM dimensions.

    Zyphra configs use ``mamba_ngroups`` (no underscore between n and groups).
    The production converter reads this via find_hparam(["n_groups", "mamba_ngroups"]).
    The test fixture must use the same key precedence so that synthetic tensors
    have correct shapes when mamba_ngroups > 1 (e.g. 7B with ngroups=2).
    """

    def test_ngroups_affects_ssm_dimensions(self):
        """Verify mamba_ngroups=2 produces correct conv1d and in_proj dimensions."""
        hp = dict(_BASE_HPARAMS)
        hp["mamba_ngroups"] = 2
        # Base: h=16, mamba_expand=2 => d_inner=32
        #        mamba_headdim=16   => n_heads=2
        #        mamba_d_state=16
        # With n_group=2:
        #   conv1d_width  = d_inner + 2*n_group*d_state = 32 + 2*2*16 = 96
        #   in_proj_width = 2*d_inner + 2*n_group*d_state + n_heads = 64 + 64 + 2 = 130
        # With WRONG n_group=1 (bug):
        #   conv1d_width  = 32 + 2*1*16 = 64
        #   in_proj_width = 64 + 32 + 2 = 98
        tensors = _minimal_tensors(hp)

        # Layer 0 is pure Mamba, uses .mamba. prefix
        conv1d = tensors["model.layers.0.mamba.conv1d.weight"]
        in_proj = tensors["model.layers.0.mamba.in_proj.weight"]

        self.assertEqual(conv1d.shape, (96, 1, 4),
                         f"conv1d shape {conv1d.shape} indicates n_group=1 fallback; expected n_group=2")
        self.assertEqual(in_proj.shape, (130, 16),
                         f"in_proj shape {in_proj.shape} indicates n_group=1 fallback; expected n_group=2")

    def test_ngroups_model_metadata(self):
        """Verify the converter reads mamba_ngroups=2 from config."""
        hp = dict(_BASE_HPARAMS)
        hp["mamba_ngroups"] = 2
        tensors = _minimal_tensors(hp)
        tensors.update(_make_all_adapters(_SRC_LAYER, 0, hp))
        model = _build_model(tensors, hp)
        self.assertEqual(model.n_group, 2)

    def test_default_ngroups_is_one(self):
        """Verify default n_group=1 when no ngroups key is present."""
        tensors = _minimal_tensors()
        # Layer 0 is pure Mamba
        conv1d = tensors["model.layers.0.mamba.conv1d.weight"]
        # d_inner=32, n_group=1, d_state=16 => conv1d_width = 32 + 2*1*16 = 64
        self.assertEqual(conv1d.shape[0], 64)


class TestZamba2RealCheckpointInventory(unittest.TestCase):
    """Validate adapter pattern against real checkpoint tensor inventories.

    These tests only verify tensor name matching, not weight values.
    They require local HuggingFace cache.
    """

    _EXPECTED = {
        "Zamba2-1.2B": {"total": 406, "adapters": 48},
        "Zamba2-1.2B-instruct": {"total": 406, "adapters": 48},
    }

    def _get_checkpoint_names(self, model_name: str) -> list[str] | None:
        cache = Path.home() / f".cache/huggingface/hub/models--Zyphra--{model_name}/snapshots"
        if not cache.exists():
            return None
        snap = next(cache.iterdir())
        st = snap / "model.safetensors"
        idx = snap / "model.safetensors.index.json"
        if st.exists():
            from safetensors import safe_open
            with safe_open(str(st), framework="pt") as f:
                return sorted(f.keys())
        elif idx.exists():
            data = json.loads(idx.read_text())
            return sorted(data["weight_map"].keys())
        return None

    def test_checkpoint_tensor_counts(self):
        """Verify tensor/adapter counts match independent expectations."""
        pattern = re.compile(
            r"model\.layers\.(\d+)\.shared_transformer\."
            r"(?:self_attn\.(?:linear_[qkv]_adapter_list)|feed_forward\.(?:gate_up_proj_adapter_list))"
            r"\.(\d+)\.([01])\.weight"
        )
        tested = 0
        for model_name, expected in self._EXPECTED.items():
            names = self._get_checkpoint_names(model_name)
            if names is None:
                continue
            tested += 1
            adapter_names = [n for n in names if "adapter" in n.lower()]
            self.assertEqual(
                len(names), expected["total"],
                f"{model_name}: expected {expected['total']} tensors, got {len(names)}"
            )
            self.assertEqual(
                len(adapter_names), expected["adapters"],
                f"{model_name}: expected {expected['adapters']} adapters, got {len(adapter_names)}"
            )
            # Every adapter name must match the pattern exactly
            for name in adapter_names:
                self.assertIsNotNone(
                    pattern.fullmatch(name),
                    f"{model_name}: adapter name does not match pattern: {name}"
                )
        if tested == 0:
            self.skipTest("No local Zamba2 checkpoints available")


if __name__ == "__main__":
    unittest.main()
