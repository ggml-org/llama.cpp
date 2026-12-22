"""Test NemotronH Omni/Puzzle conversion with small synthetic checkpoints; no GPU or model downloads required.

Install dependencies and run from the repository root:
    python -m pip install -r requirements/requirements-convert_hf_to_gguf.txt
    python -m unittest discover -s tests -p 'test_conversion_nemotron_h.py' -v

Use unittest discovery so the repository root is available for imports.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import tempfile
import traceback
import unittest
from unittest import mock

import numpy as np
import torch
from safetensors.torch import save_file

from conversion.base import ModelBase, gguf
from conversion.nemotron import NemotronHPuzzleModel, NemotronOmniVLModel

E2M1 = np.array([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
N_EMBD, N_HEAD_SSM, D_HEAD_SSM, D_STATE, N_FF, N_VOCAB = 128, 2, 64, 16, 128, 128
D_INNER = N_HEAD_SSM * D_HEAD_SSM
ROOT = "language_model.backbone.layers"
T = gguf.GGMLQuantizationType


def e4m3(rng, shape):
    """Random finite E4M3 scales of both signs."""
    scales = rng.integers(0, 256, shape, dtype=np.uint8)
    scales[(scales & 0x7F) == 0x7F] ^= 0x01
    return torch.from_numpy(scales).view(torch.float8_e4m3fn)


def nvfp4(rng, rows, cols):
    """A ModelOpt NVFP4 weight (low nibble first, positive E4M3 scales per 16 values) and its values without weight_scale_2."""
    codes = rng.integers(0, 16, (rows, cols), dtype=np.uint8)
    scales = torch.from_numpy(rng.integers(1, 0x7F, (rows, cols // 16), dtype=np.uint8)).view(torch.float8_e4m3fn)
    decoded = E2M1[codes] * np.repeat(scales.float().numpy(), 16, axis=1)
    return torch.from_numpy(codes[:, 0::2] | (codes[:, 1::2] << 4)), scales, decoded


def write_checkpoint(path, dt_scale2=0.5):
    """A NemotronH Omni (VLM) checkpoint with a Mamba, a MoE and an attention block in the formats of a ModelOpt export."""
    rng = np.random.default_rng(0)
    tensors: dict[str, torch.Tensor] = {}
    layers: dict[str, dict] = {}
    expected: dict[str, np.ndarray] = {}

    def add_nvfp4(module, rows, cols, scale2=0.5):
        tensors[module + ".weight"], tensors[module + ".weight_scale"], decoded = nvfp4(rng, rows, cols)
        tensors[module + ".weight_scale_2"] = torch.tensor(scale2)
        layers[module] = {"quant_algo": "W4A16_NVFP4", "group_size": 16}
        return decoded

    def add_prq(module, algo, group, bits, rows, cols, n_expert=0):
        for name in ([f"{module}.{e}" for e in range(n_expert)] if n_expert else [module]):
            for proj, (n_row, n_col) in ((".up_proj", (rows, cols)), (".down_proj", (cols, rows))) if n_expert else (("", (rows, cols)),):
                tensors[name + proj + ".weight"] = torch.from_numpy(rng.integers(0, 256, (n_row, n_col * bits // 8), dtype=np.uint8))
                tensors[name + proj + ".weight_scale"] = e4m3(rng, (n_row, n_col // group))
                tensors[name + proj + ".weight_scale_2"] = torch.tensor(0.25)
        layers[module] = {"quant_algo": algo, "group_size": group}

    def add_q8_0(module, rows, cols):
        tensors[module + ".weight"] = torch.from_numpy(rng.integers(0, 256, (rows, cols // 32, 34), dtype=np.uint8))
        layers[module] = {"quant_algo": "Q8_0", "group_size": 32, "block_payload_bytes": 34, "packing": "ggml"}

    # Mamba block, the input projection in slices
    mixer = f"{ROOT}.0.mixer"
    add_prq(mixer + ".z_proj", "PRQ2", 16, 2, D_INNER, N_EMBD)
    expected["xbcdt"] = np.concatenate([
        add_nvfp4(f"{mixer}.{proj}_proj", rows, N_EMBD, dt_scale2 if proj == "dt" else 0.5)
        for proj, rows in (("x", D_INNER), ("B", D_STATE), ("C", D_STATE), ("dt", N_HEAD_SSM))
    ])
    add_nvfp4(mixer + ".out_proj", N_EMBD, D_INNER)
    for name, shape in (("A_log", [N_HEAD_SSM]), ("D", [N_HEAD_SSM]), ("dt_bias", [N_HEAD_SSM]), ("norm.weight", [D_INNER]),
                        ("conv1d.weight", [D_INNER + 2 * D_STATE, 1, 4]), ("conv1d.bias", [D_INNER + 2 * D_STATE])):
        tensors[f"{mixer}.{name}"] = torch.ones(shape, dtype=torch.bfloat16)

    # MoE block with a latent projection
    mixer = f"{ROOT}.1.mixer"
    tensors[mixer + ".gate.weight"] = torch.ones(2, N_EMBD)
    tensors[mixer + ".gate.e_score_correction_bias"] = torch.zeros(2)
    add_prq(mixer + ".experts", "PRQ2", 128, 2, N_FF, N_EMBD, n_expert=2)
    add_prq(mixer + ".shared_experts.up_proj", "PRQ3", 16, 3, N_FF, N_EMBD)
    add_prq(mixer + ".shared_experts.down_proj", "PRQ3", 16, 3, N_EMBD, N_FF)
    add_q8_0(mixer + ".fc1_latent_proj", N_EMBD, N_EMBD)
    add_q8_0(mixer + ".fc2_latent_proj", N_EMBD, N_EMBD)

    # attention block
    mixer = f"{ROOT}.2.mixer"
    for proj, rows in (("q", 128), ("k", 64), ("v", 64), ("o", N_EMBD)):
        add_q8_0(f"{mixer}.{proj}_proj", rows, 128 if proj == "o" else N_EMBD)

    for bid in range(3):
        tensors[f"{ROOT}.{bid}.norm.weight"] = torch.ones(N_EMBD, dtype=torch.bfloat16)
    expected["token_embd"] = add_nvfp4("language_model.backbone.embeddings", N_VOCAB, N_EMBD)
    add_nvfp4("language_model.lm_head", N_VOCAB, N_EMBD)
    tensors["language_model.backbone.norm_f.weight"] = torch.ones(N_EMBD, dtype=torch.bfloat16)

    llm_config = {
        "architectures": ["NemotronHPuzzleForCausalLM"], "model_type": "nemotron_h_puzzle",
        "block_configs": [
            {"block_type": "mamba"},
            {"block_type": "moe", "moe_intermediate_size": N_FF, "n_routed_experts": 2, "num_experts_per_tok": 1},
            {"block_type": "attention"},
        ],
        "hidden_size": N_EMBD, "head_dim": 64, "num_attention_heads": 2, "num_key_value_heads": 1,
        "mamba_num_heads": N_HEAD_SSM, "mamba_head_dim": D_HEAD_SSM, "n_groups": 1, "ssm_state_size": D_STATE,
        "conv_kernel": 4, "expand": 2, "hidden_act": "relu2", "mamba_hidden_act": "silu",
        "layer_norm_epsilon": 1e-5, "rms_norm_eps": 1e-5, "max_position_embeddings": 4096, "vocab_size": N_VOCAB,
        "moe_latent_size": N_EMBD, "moe_shared_expert_intermediate_size": N_FF, "n_shared_experts": 1,
        "norm_topk_prob": True, "routed_scaling_factor": 5.0, "n_group": 1, "rope_theta": 10000.0,
        "tie_word_embeddings": False,
    }
    config = {"architectures": ["NemotronH_Omni_Reasoning_V3"], "model_type": "nemotron_h_omni", "llm_config": llm_config}
    (path / "config.json").write_text(json.dumps(config))
    quant_config = {"producer": {"name": "modelopt"}, "quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": layers}}
    (path / "hf_quant_config.json").write_text(json.dumps(quant_config))
    save_file(tensors, str(path / "model.safetensors"))
    return tensors, expected


def convert(path):
    model = NemotronHPuzzleModel(path, gguf.LlamaFileType.MOSTLY_BF16, path / "out.gguf", hparams=ModelBase.load_hparams(path, False))
    model.set_gguf_parameters()
    model.prepare_tensors()
    result = {
        name: (info.dtype, np.asarray(gguf.LazyNumpyTensor.to_eager(info.tensor)).copy())
        for name, info in model.gguf_writer.tensors[0].items()
    }
    expert_count = model.gguf_writer.kv_data[0]["nemotron_h_moe.expert_count"].value
    return result, dict(model._prec_a4), expert_count


class TestNemotronHOmniPuzzle(unittest.TestCase):
    def convert(self, **kwargs):
        with tempfile.TemporaryDirectory() as directory:
            try:
                path = Path(directory)
                tensors, expected = write_checkpoint(path, **kwargs)
                result = convert(path), tensors, expected
                # release the mmapped checkpoint before the directory is removed
                gc.collect()
                return result
            except Exception as e:
                # traceback locals keep the safetensors mmap open, which blocks cleanup on Windows
                traceback.clear_frames(e.__traceback__)
                raise

    def test_checkpoint(self):
        (result, prec_a4, expert_count), tensors, expected = self.convert()
        self.assertEqual(expert_count, 2)

        # the input projection: z rows and the merged x, B, C and dt rows in their own types
        dtype, data = result["blk.0.ssm_in_z.weight"]
        self.assertEqual(dtype, T.PRQ2_G16)
        self.assertEqual(gguf.dequantize(data, dtype).shape, (D_INNER, N_EMBD))
        np.testing.assert_array_equal(result["blk.0.ssm_in_z.scale"][1], [0.25])
        dtype, data = result["blk.0.ssm_in_xbcdt.weight"]
        self.assertEqual(dtype, T.NVFP4)
        np.testing.assert_array_equal(gguf.dequantize(data, dtype), expected["xbcdt"])
        np.testing.assert_array_equal(result["blk.0.ssm_in_xbcdt.scale"][1], [0.5])

        for name, qtype, shape in (("blk.1.ffn_up_exps", T.PRQ2, (2, N_FF, N_EMBD)), ("blk.1.ffn_down_exps", T.PRQ2, (2, N_EMBD, N_FF)),
                                   ("blk.1.ffn_up_shexp", T.PRQ3_G16, (N_FF, N_EMBD)), ("blk.1.ffn_down_shexp", T.PRQ3_G16, (N_EMBD, N_FF))):
            dtype, data = result[name + ".weight"]
            self.assertEqual(dtype, qtype)
            self.assertEqual(gguf.dequantize(data, dtype).shape, shape)

        # ggml packed weights are copied
        for name, source in (("blk.1.ffn_latent_down", "1.mixer.fc1_latent_proj"), ("blk.1.ffn_latent_up", "1.mixer.fc2_latent_proj"),
                             ("blk.2.attn_q", "2.mixer.q_proj"), ("blk.2.attn_output", "2.mixer.o_proj")):
            dtype, data = result[name + ".weight"]
            self.assertEqual(dtype, T.Q8_0)
            source_bytes = tensors[f"{ROOT}.{source}.weight"].numpy()
            np.testing.assert_array_equal(data, source_bytes.reshape(source_bytes.shape[0], -1))

        dtype, data = result["token_embd.weight"]
        self.assertEqual(dtype, T.NVFP4)
        np.testing.assert_array_equal(gguf.dequantize(data, dtype), expected["token_embd"])
        np.testing.assert_array_equal(result["token_embd.scale"][1], [0.5])
        self.assertEqual(result["output.weight"][0], T.NVFP4)

        # W4A16 weights keep 8-bit activations, also the merged projection
        self.assertEqual(prec_a4, {name: False for name in ("blk.0.ssm_in_xbcdt.weight", "blk.0.ssm_out.weight", "token_embd.weight", "output.weight")})

    def test_different_slice_scales(self):
        with self.assertRaisesRegex(ValueError, "different weight_scale_2"):
            self.convert(dt_scale2=0.25)


class TestNemotronOmniVision(unittest.TestCase):
    def test_fp8_projection_scales(self):
        block = "vision_model.radio_model.model.blocks.0."
        names = {
            block + "attn.qkv": "v.blk.0.attn_qkv",
            block + "attn.proj": "v.blk.0.attn_out",
            block + "mlp.fc1": "v.blk.0.ffn_up",
            block + "mlp.fc2": "v.blk.0.ffn_down",
            "mlp1.1": "mm.model.mlp.1",
            "mlp1.3": "mm.model.mlp.3",
        }
        weight = torch.arange(32, dtype=torch.float32).repeat(32, 1).to(torch.float8_e4m3fn)
        tensors = {}
        for i, name in enumerate(names):
            tensors[name + ".weight"] = weight.clone()
            tensors[name + ".weight_scale"] = torch.tensor((i + 1) / 16)

        # The source checkpoint also has NVFP4 text weights, excluded from the projector.
        text = "language_model.lm_head"
        tensors[text + ".weight"], tensors[text + ".weight_scale"], _ = nvfp4(np.random.default_rng(0), 32, 64)
        tensors[text + ".weight_scale_2"] = torch.tensor(0.5)
        quant = {"quant_algo": "MIXED_PRECISION", "quantized_layers": {text: {"quant_algo": "W4A16_NVFP4", "group_size": 16}}}

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            save_file(tensors, str(path / "model.safetensors"))
            (path / "hf_quant_config.json").write_text(json.dumps({"producer": {"name": "modelopt"}, "quantization": quant}))
            preprocessor = {"norm_mean": [0.5] * 3, "norm_std": [0.5] * 3, "min_num_patches": 1, "max_num_patches": 4}
            (path / "preprocessor_config.json").write_text(json.dumps(preprocessor))
            config = {"hidden_size": 32, "vision_config": {"hidden_size": 32, "mlp_ratio": 2, "num_hidden_layers": 4,
                                                          "num_attention_heads": 4, "patch_size": 16}}
            model = NemotronOmniVLModel(path, gguf.LlamaFileType.GUESSED, path / "out.gguf", eager=True, hparams=config)
            model.prepare_tensors()
            model.prepare_metadata(vocab_only=False)
            self.assertEqual(model.gguf_writer.kv_data[0][gguf.Keys.General.FILE_TYPE].value, gguf.LlamaFileType.MOSTLY_F8_E4M3)
            output = model.gguf_writer.tensors[0]
            for source, target in names.items():
                self.assertEqual(output[target + ".weight"].dtype, T.F8_E4M3)
                np.testing.assert_array_equal(output[target + ".weight"].tensor, weight.view(torch.uint8).numpy())
                np.testing.assert_array_equal(output[target + ".scale"].tensor, [tensors[source + ".weight_scale"].item()])
            del model, output
            gc.collect()


class TestNemotronTokenizer(unittest.TestCase):
    def test_generic_tokenizer_vocab(self):
        from tokenizers import Tokenizer
        from tokenizers.models import BPE

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            tokenizer = Tokenizer(BPE({"a": 0, "b": 1, "ab": 2, "<eos>": 3}, [("a", "b")]))
            tokenizer.add_special_tokens(["<eos>"])
            tokenizer.save(str(path / "tokenizer.json"))
            (path / "tokenizer_config.json").write_text(json.dumps({"tokenizer_class": "TokenizersBackend", "eos_token": "<eos>"}))

            def get_pre(model, loaded):
                self.assertEqual(loaded.encode("ab", add_special_tokens=False), [2])
                return "gpt-2"

            model = object.__new__(NemotronHPuzzleModel)
            model.dir_model = path
            model.hparams = {"vocab_size": 8}
            model.gguf_writer = gguf.GGUFWriter(path / "vocab.gguf", "nemotron_h_moe")
            with mock.patch.object(NemotronHPuzzleModel, "get_vocab_base_pre", get_pre):
                model.set_vocab()
            model.gguf_writer.write_header_to_file()
            model.gguf_writer.write_kv_data_to_file()
            model.gguf_writer.write_tensors_to_file()
            model.gguf_writer.close()
            fields = gguf.GGUFReader(path / "vocab.gguf").fields
            tokens = fields["tokenizer.ggml.tokens"].contents()[:4]
            eos = fields["tokenizer.ggml.eos_token_id"].contents()
            del fields
            gc.collect()
        self.assertEqual(tokens, ["a", "b", "ab", "<eos>"])
        self.assertEqual(eos, 3)


if __name__ == "__main__":
    unittest.main()
