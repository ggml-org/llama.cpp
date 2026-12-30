from __future__ import annotations

import json
import re

from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import MmprojModel, ModelBase, TextModel, gguf


# the user turn holds the media marker, the system turn selects the task, e.g. <|clean|><|fr|>
_CHAT_TEMPLATE = (
    "{%- set ns = namespace(task='<|verbatim|><|unklang|>') -%}"
    "{%- for message in messages -%}"
    "{%- if message['role'] == 'system' -%}{%- set ns.task = message['content'] -%}"
    "{%- elif message['role'] == 'user' -%}{{- message['content'] -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{{- '<|startofcontext|><|startoftranscript|><|pnc|>' ~ ns.task -}}"
)


def _is_cohere_asr_v2_checkpoint(dir_model: Path) -> bool:
    if not (dir_model / "config.json").is_file():
        return False
    with open(dir_model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    return config.get("model_type") == "cohere_asr_v2"


# the decoder is the text model, its width is the mmproj output width
@ModelBase.register_hparams_loader(_is_cohere_asr_v2_checkpoint)
def _load_cohere_asr_v2_hparams(dir_model: Path) -> dict[str, Any]:
    with open(dir_model / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    config["text_config"] = config["decoder_config"]
    return config


@ModelBase.register("CohereAsrV2ForConditionalGeneration")
@ModelBase.example("CohereLabs/cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0")
class CohereAsrV2Model(TextModel):
    model_arch = gguf.MODEL_ARCH.COHERE_ASR_V2

    def set_vocab(self):
        # sentencepiece-style BPE with byte fallback, the llama tokenizer merges by score
        # tokenizer.json has byte_fallback=True and decoder=Sequence, so we parse directly
        with open(self.dir_model / "tokenizer.json", encoding="utf-8") as f:
            tokenizer_json = json.load(f)

        vocab_dict = tokenizer_json["model"]["vocab"]
        merges = tokenizer_json["model"]["merges"]
        added_tokens = {item["content"]: item["id"] for item in tokenizer_json.get("added_tokens", [])}

        # Build rank dict for merge scores
        rank: dict[str, int] = {}
        for i, m in enumerate(merges):
            a, b = m.split(" ", 1) if isinstance(m, str) else m
            rank.setdefault(a + b, i)

        # Build token list in vocab order
        tokens = [None] * len(vocab_dict)
        for text, idx in vocab_dict.items():
            tokens[idx] = text

        # Add special tokens at their IDs
        for text, idx in added_tokens.items():
            if idx >= len(tokens):
                tokens.extend([None] * (idx - len(tokens) + 1))
            tokens[idx] = text

        # Compute scores from merge ranks
        scores = []
        toktypes = []
        for i, text in enumerate(tokens):
            if text is None:
                # shouldn't happen, but handle gracefully
                scores.append(0.0)
                toktypes.append(gguf.TokenType.NORMAL)
                continue
            r = rank.get(text)
            scores.append(-float(r + 1) if r is not None else 0.0)
            # determine token type
            if re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", text):
                toktypes.append(gguf.TokenType.BYTE)
            elif i in added_tokens.values():
                toktypes.append(gguf.TokenType.CONTROL)
            else:
                toktypes.append(gguf.TokenType.NORMAL)

        assert toktypes.count(gguf.TokenType.BYTE) == 256
        self.gguf_writer.add_tokenizer_model("llama")
        self.gguf_writer.add_tokenizer_pre("default")
        self.gguf_writer.add_token_list(tokens)
        self.gguf_writer.add_token_scores(scores)
        self.gguf_writer.add_token_types(toktypes)
        self.gguf_writer.add_add_space_prefix(True)
        # the prompt is built from special tokens, no bos
        self.gguf_writer.add_add_bos_token(False)
        self.gguf_writer.add_add_eos_token(False)
        special_vocab = gguf.SpecialVocab(self.dir_model, n_vocab=len(tokens))
        # the reference template reads language and transcript_mode from fields of a content block, which llama.cpp does not pass
        special_vocab.chat_template = _CHAT_TEMPLATE
        special_vocab.add_to_gguf(self.gguf_writer)

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        assert self.hparams["tie_word_embeddings"] and not self.hparams["attention_bias"] and not self.hparams["mlp_bias"]
        self.gguf_writer.add_decoder_start_token_id(self.hparams["decoder_start_token_id"])

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, _ = item
        # the bridge to the encoder width belongs to the mmproj
        if not name.startswith("transf_decoder._decoder.") or name == "transf_decoder._decoder.encoder_bridge.weight":
            return None
        return super().filter_tensors(item)


@ModelBase.register("CohereAsrV2ForConditionalGeneration")
@ModelBase.example("CohereLabs/cohere-transcribe-2.0-nano", "CohereLabs/cohere-transcribe-2.0")
class CohereAsrV2AudioModel(MmprojModel):
    has_vision_encoder = False
    has_audio_encoder = True

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._batch_norm_tensors: dict[int, dict[str, Tensor]] = {}

    def get_audio_config(self) -> dict[str, Any] | None:
        return self.global_config["encoder_config"]

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        enc = self.hparams_audio
        assert enc is not None
        assert enc["subsampling_factor"] == 8 and enc["subsampling_conv_kernel_size"] == 3 and enc["subsampling_conv_stride"] == 2
        assert self.global_config["alignment_head_config"]["word_timestamp_layer"] == 8
        assert enc["hidden_act"] == "silu" and enc["subsampling_act"] == "silu" and enc["qk_norm"]
        assert enc["rope_parameters"]["rope_type"] == "default" and enc["rope_parameters"]["rope_theta"] == 10000.0
        assert enc["feed_forward_residual_scale"] == 0.5

        self.gguf_writer.add_clip_projector_type(gguf.VisionProjectorType.COHERE_ASR_V2)
        self.gguf_writer.add_audio_num_mel_bins(enc["num_mel_bins"])
        self.gguf_writer.add_audio_attention_layernorm_eps(enc["rms_norm_eps"])
        self.gguf_writer.add_audio_subsampling_factor(enc["subsampling_factor"])
        self.gguf_writer.add_audio_conv_kernel_size(enc["conv_kernel_size"])

        with open(self.dir_model / "alignment_tokenizer" / "tokenizer.json", encoding="utf-8") as f:
            tokenizer_json = f.read()
        tokenizer = json.loads(tokenizer_json)
        n_vocab_align = self.global_config["alignment_head_config"]["vocab_size"]
        assert tokenizer["model"]["vocab"]["\u2581"] == n_vocab_align - 1
        self.gguf_writer.add_key_value("clip.audio.alignment_tokenizer", tokenizer_json, gguf.GGUFValueType.STRING)

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # the checkpoint stores fb and window in bf16, the reference recomputes them in f32
        from transformers.audio_utils import mel_filter_bank
        fe = self.preprocessor_config["feature_extractor"]
        sr, n_fft = fe["sampling_rate"], fe["n_fft"]
        fb = mel_filter_bank(num_frequency_bins=n_fft // 2 + 1, num_mel_filters=fe["feature_size"], min_frequency=0.0,
                             max_frequency=sr / 2, sampling_rate=sr, norm="slaney", mel_scale="slaney").astype(np.float32)
        yield self.format_tensor_name(gguf.MODEL_TENSOR.A_ENC_MEL_FILTERS, suffix=""), torch.from_numpy(np.ascontiguousarray(fb.T))
        yield self.format_tensor_name(gguf.MODEL_TENSOR.A_ENC_WINDOW, suffix=""), torch.hann_window(fe["win_length"], periodic=False)

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        if new_name.startswith(("a.conv1d.", "a.mel_filters", "a.window", "a.enc_ctc_out.")) or ".conv_dw." in new_name or new_name.endswith(".bias"):
            return gguf.GGMLQuantizationType.F32
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        # the decoder goes to the text model
        if name == "transf_decoder._decoder.encoder_bridge.weight":
            return name, gen
        if name.startswith("aux_ctc.heads."):
            return name, gen
        if not name.startswith("encoder.") or name.endswith(".num_batches_tracked"):
            return None
        return name, gen

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # fold running_mean, running_var and eps into weight and bias
        if ".conv.batch_norm." in name:
            assert bid is not None
            bn = self._batch_norm_tensors.setdefault(bid, {})
            bn[name.rsplit(".", 1)[-1]] = data_torch
            if len(bn) < 4:
                return
            a = bn["weight"] / torch.sqrt(bn["running_var"] + 1e-5)
            b = bn["bias"] - bn["running_mean"] * a
            del self._batch_norm_tensors[bid]
            prefix = f"encoder.layers.{bid}.conv.batch_norm"
            yield from super().modify_tensors(a, f"{prefix}.weight", bid)
            yield from super().modify_tensors(b, f"{prefix}.bias", bid)
            return

        if name.startswith("encoder.pre_encode.conv.") and name.endswith(".bias"):
            data_torch = data_torch.reshape(1, -1, 1, 1)
        if name.startswith("aux_ctc.heads.") and name.endswith(".weight"):
            assert data_torch.shape[2] == 1
            data_torch = data_torch.squeeze(2)
        if ".conv.depthwise_conv.weight" in name:
            assert data_torch.shape[1] == 1
            data_torch = data_torch.squeeze(1)
        if ".conv.pointwise_conv" in name and name.endswith(".weight"):
            assert data_torch.shape[2] == 1
            data_torch = data_torch.squeeze(2)

        yield from super().modify_tensors(data_torch, name, bid)
