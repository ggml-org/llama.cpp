from __future__ import annotations

import json
import math
import re
from functools import cache
from pathlib import Path
from typing import Any, Callable, Iterable, TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

from .base import ModelBase, MmprojModel, LazyTorchTensor, gguf, logger
from .drama3 import fold_snake
from .qwen import Qwen3Model

# Reverb-TTS: masked diffusion on a pruned OmniVoice (Qwen3), 8 codebooks of the Higgs Audio v2 codec
# text model: the backbone, as a non-causal Qwen3
# mmproj: code tables and heads, codec decoder (gen), codec encoder for voice cloning (audio)

# the codec is not part of the release, pinned like the reference package
CODEC_REPO = "eustlb/higgs-audio-v2-tokenizer"
CODEC_REVISION = "0e3a9177c2991016b8e5e17d23aa474ee665bef2"

# the quantized variants need the dequantization of the reference
VARIANTS = ("fp32", "fp16")

N_CODEBOOKS = 8
N_CODES = 1025  # 1024 codes and the mask
DEFAULT_VOICE = "en_male_narrator_1"


def _variant_dir(dir_model: Path) -> Path | None:
    for variant in VARIANTS:
        path = dir_model / "model" / "safetensors" / variant
        if (path / "config.json").is_file():
            return path
    return None


def _load_config(dir_model: Path) -> dict[str, Any] | None:
    path = _variant_dir(dir_model)
    if path is None:
        return None
    with open(path / "config.json", encoding="utf-8") as f:
        config = json.load(f)
    return config if config.get("model_type") == "omnivoice" and "reverb" in config else None


@ModelBase.register_hparams_loader(lambda dir_model: _load_config(dir_model) is not None)
def _load_reverb_hparams(dir_model: Path) -> dict[str, Any]:
    logger.info("gguf: detected Reverb-TTS checkpoint")
    config = _load_config(dir_model)
    assert config is not None
    if config["num_audio_codebook"] != N_CODEBOOKS or config["audio_vocab_size"] != N_CODES:
        raise NotImplementedError("Reverb: unexpected codebook layout")
    text_config = {k: v for k, v in config["llm_config"].items() if k != "architectures"}
    return {**config, "architectures": ["ReverbModel"], "text_config": text_config}


@cache
def _codec_dir() -> Path:
    from huggingface_hub import snapshot_download
    logger.info(f"gguf: downloading the codec {CODEC_REPO}")
    return Path(snapshot_download(CODEC_REPO, revision=CODEC_REVISION, allow_patterns=["config.json", "model.safetensors"]))


def _index_dir(model: ModelBase, path: Path) -> dict[str, Callable[[], Tensor]]:
    root = model.dir_model
    model.dir_model = path
    try:
        return model.index_local_tensors("model")
    finally:
        model.dir_model = root


def _resample_kernel(orig: int, new: int, lowpass_filter_width: int = 6, rolloff: float = 0.99) -> Tensor:
    # torchaudio.functional.resample(), sinc_interp_hann in F32: [new, 1, 2 * width + orig]
    base_freq = min(orig, new) * rolloff
    width = math.ceil(lowpass_filter_width * orig / base_freq)
    idx = torch.arange(-width, width + orig, dtype=torch.float32)[None, None] / orig
    t = torch.arange(0, -new, -1, dtype=torch.float32)[:, None, None] / new + idx
    t = (t * base_freq).clamp(-lowpass_filter_width, lowpass_filter_width)
    window = torch.cos(t * math.pi / lowpass_filter_width / 2) ** 2
    t = t * math.pi
    kernel = torch.where(t == 0, torch.tensor(1.0), t.sin() / t)
    return kernel * window * (base_freq / orig)


# the encoder runs a conv as one matmul per tap: [OC, IC, K] -> [K, OC, IC]
def _taps(w: Tensor) -> Tensor:
    return w.permute(2, 0, 1).contiguous()


@ModelBase.register("ReverbModel")
@ModelBase.example("software-mansion/Reverb-TTS")
class ReverbTextModel(Qwen3Model):
    model_arch = gguf.MODEL_ARCH.QWEN3

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        variant = _variant_dir(self.dir_model)
        assert variant is not None
        return _index_dir(self, variant)

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name, gen = item
        if not name.startswith("llm."):
            return None
        return super().filter_tensors(("model." + name.removeprefix("llm."), gen))

    def set_gguf_parameters(self):
        super().set_gguf_parameters()
        # the target frames see each other and the prompt, the prompt never sees the target
        self.gguf_writer.add_causal_attention(False)

    def set_vocab(self):
        root = self.dir_model
        self.dir_model = root / "model"
        try:
            self._set_vocab_gpt2()
        finally:
            self.dir_model = root

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # factorized embedding, merged into one table
        if name == "model.embed_tokens.project.weight":
            return
        if name == "model.embed_tokens.table.weight":
            project = self.model_tensors["model.embed_tokens.project.weight"]()
            data_torch = data_torch.float() @ project.float().T
            name = "model.embed_tokens.weight"
        yield from super().modify_tensors(data_torch, name, bid)


@ModelBase.register("ReverbModel")
@ModelBase.example("software-mansion/Reverb-TTS")
class ReverbMmprojModel(MmprojModel):
    has_vision_encoder = False
    has_audio_encoder = True  # codec encoder, for voice cloning

    # codec names -> mmproj names, the HuBERT layers go through tensor_mapping.py
    # decoder: the a.gen.vae.* layout of mtmd_snake_vae
    _RENAMES = (
        (r"^acoustic_decoder\.conv1\.",                          "a.gen.vae.conv_in."),
        (r"^acoustic_decoder\.block\.(\d+)\.snake1\.",           r"a.gen.vae.blk.\1.snake."),
        (r"^acoustic_decoder\.block\.(\d+)\.conv_t1\.",          r"a.gen.vae.blk.\1.up."),
        (r"^acoustic_decoder\.block\.(\d+)\.res_unit(\d)\.",     r"a.gen.vae.blk.\1.res.R\2."),
        (r"^acoustic_decoder\.snake1\.",                         "a.gen.vae.post_snake."),
        (r"^acoustic_decoder\.conv2\.",                          "a.gen.vae.conv_out."),
        (r"^acoustic_encoder\.conv1\.",                          "a.vae.enc.conv_in."),
        (r"^acoustic_encoder\.block\.(\d+)\.res_unit(\d)\.",     r"a.vae.enc.blk.\1.res.R\2."),
        (r"^acoustic_encoder\.block\.(\d+)\.snake1\.",           r"a.vae.enc.blk.\1.snake."),
        (r"^acoustic_encoder\.block\.(\d+)\.conv1\.",            r"a.vae.enc.blk.\1.down."),
        (r"^acoustic_encoder\.snake1\.",                         "a.vae.enc.post_snake."),
        (r"^acoustic_encoder\.conv2\.",                          "a.vae.enc.conv_out."),
        (r"^semantic_model\.feature_extractor\.conv_layers\.(\d+)\.conv\.", r"a.hub.fe.\1."),
        (r"^semantic_model\.feature_extractor\.conv_layers\.0\.layer_norm\.", "a.hub.fe.0.norm."),
        (r"^semantic_model\.feature_projection\.layer_norm\.",   "a.hub.fp.norm."),
        (r"^semantic_model\.feature_projection\.projection\.",   "a.hub.fp.proj."),
        (r"^semantic_model\.encoder\.pos_conv_embed\.conv\.",    "a.hub.pos_conv."),
        (r"^semantic_model\.encoder\.layer_norm\.",              "a.hub.norm."),
        (r"^encoder_semantic\.conv\.",                           "a.sem.conv_in."),
        (r"^encoder_semantic\.conv_blocks\.(\d+)\.res_units\.",  r"a.sem.blk.\1.res."),
        (r"^encoder_semantic\.conv_blocks\.(\d+)\.conv\.",       r"a.sem.blk.\1.conv."),
        (r"^fc\.",                                               "a.fc."),
        (r"^quantizer\.quantizers\.(\d+)\.project_in\.",         r"a.rvq.\1.in."),
    )

    def __init__(self, dir_model: Path, *args, **kwargs):
        hparams = kwargs.pop("hparams", None) or ModelBase.load_hparams(dir_model, is_mistral_format=False)
        with open(_codec_dir() / "config.json", encoding="utf-8") as f:
            hparams["codec_config"] = json.load(f)
        super().__init__(dir_model, *args, hparams=hparams, **kwargs)
        self.codec = self.global_config["codec_config"]

    def get_audio_config(self) -> dict[str, Any] | None:
        # the generic audio layers are the HuBERT ones
        return self.global_config["codec_config"]["semantic_model_config"]

    def index_tensors(self, remote_hf_model_id: str | None = None) -> dict[str, Callable[[], Tensor]]:
        variant = _variant_dir(self.dir_model)
        assert variant is not None
        return {**_index_dir(self, variant), **_index_dir(self, _codec_dir())}

    @classmethod
    def filter_tensors(cls, item: tuple[str, Callable[[], Tensor]]) -> tuple[str, Callable[[], Tensor]] | None:
        name = item[0]
        if name in ("audio_embeddings.weight", "audio_heads.weight"):
            return item
        # the backbone, and the parts of the codec used by training only
        if name.startswith(("llm.", "codebook_layer_offsets", "decoder_semantic.", "fc1.", "semantic_model.masked_spec_embed")):
            return None
        m = re.match(r"quantizer\.quantizers\.(\d+)\.(.*)", name)
        if m and (int(m[1]) >= N_CODEBOOKS or m[2] not in ("codebook.embed", "project_in.weight", "project_in.bias", "project_out.weight", "project_out.bias")):
            return None
        return item

    def set_gguf_parameters(self):
        n_embd = self.n_embd_text
        self.gguf_writer.add_file_type(self.ftype)

        # code tables and heads, codec decoder
        self.gguf_writer.add_clip_has_gen_audio_encoder(True)
        self.gguf_writer.add_clip_gen_audio_projector_type(gguf.VisionProjectorType.REVERB_GEN)
        self.gguf_writer.add_gen_audio_projection_dim(n_embd)
        self.gguf_writer.add_gen_audio_embedding_length(n_embd)
        self.gguf_writer.add_gen_audio_feed_forward_length(n_embd)
        self.gguf_writer.add_gen_audio_block_count(0)
        self.gguf_writer.add_gen_audio_head_count(1)
        self.gguf_writer.add_gen_audio_attention_layernorm_eps(1e-5)
        self.gguf_writer.add_gen_audio_default_voice(DEFAULT_VOICE)

        # codec encoder: 24 kHz waveform -> codes -> backbone rows, the codec layout is hard-coded in tools/mtmd
        self.gguf_writer.add_clip_has_audio_encoder(True)
        self.gguf_writer.add_clip_audio_projector_type(gguf.VisionProjectorType.REVERB_SPKENC)
        self.gguf_writer.add_audio_projection_dim(n_embd)
        self.gguf_writer.add_audio_num_mel_bins(1)
        self.gguf_writer.add_audio_block_count(self.find_aparam(["num_hidden_layers"]))
        self.gguf_writer.add_audio_embedding_length(self.find_aparam(["hidden_size"]))
        self.gguf_writer.add_audio_feed_forward_length(self.find_aparam(["intermediate_size"]))
        self.gguf_writer.add_audio_head_count(self.find_aparam(["num_attention_heads"]))
        self.gguf_writer.add_audio_attention_layernorm_eps(self.find_aparam(["layer_norm_eps"]))

        codec, hubert = self.codec, self.hparams
        if (codec["sample_rate"], codec["semantic_sample_rate"]) != (24000, 16000) or codec["codebook_size"] != N_CODES - 1:
            raise NotImplementedError("Reverb: unexpected codec layout")
        if any(s != 1 for s in codec["strides"]) or any(d != 1 for d in codec["block_dilations"]):
            raise NotImplementedError("Reverb: unexpected semantic encoder layout")
        if hubert["feat_extract_norm"] != "group" or hubert["do_stable_layer_norm"] or hubert["conv_bias"]:
            raise NotImplementedError("Reverb: unexpected HuBERT layout")

    def tensor_force_quant(self, name, new_name, bid, n_dims):
        # codec and VQ stay F32: the encoder picks the nearest codebook entry
        if new_name.startswith(("a.hub.", "a.sem.", "a.vae.", "a.fc.", "a.rvq.", "a.gen.vae.", "a.gen.rvq.", "voice.")) or n_dims < 2:
            return gguf.GGMLQuantizationType.F32
        # HuBERT: not below F16, the codes drift from the reference
        if new_name.startswith("a.blk.") and self.ftype != gguf.LlamaFileType.ALL_F32:
            return gguf.GGMLQuantizationType.F16
        return super().tensor_force_quant(name, new_name, bid, n_dims)

    def _tensor(self, name: str) -> Tensor:
        return self.model_tensors[name]().float()

    def modify_tensors(self, data_torch: Tensor, name: str, bid: int | None) -> Iterable[tuple[str, Tensor]]:
        # already named by generate_extra_tensors()
        if name.startswith(("a.", "voice.")):
            yield (name, data_torch)
            return
        if name == "audio_embeddings.weight":
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_GEN_CODE_EMBD, suffix=".weight"), data_torch.view(N_CODEBOOKS, N_CODES, -1))
            return
        if name == "audio_heads.weight":
            # same as Network.load(): center the rows of each codebook, softmax is unchanged
            heads = data_torch.float().view(N_CODEBOOKS, N_CODES, -1)
            yield (self.format_tensor_name(gguf.MODEL_TENSOR.A_GEN_CODE_HEAD, suffix=".weight"), heads - heads.mean(1, keepdim=True))
            return

        if name.startswith("semantic_model.encoder.layers."):
            yield (self.map_tensor_name(name), data_torch)
            return
        if name == "semantic_model.encoder.pos_conv_embed.conv.parametrizations.weight.original0":
            return
        if name == "semantic_model.encoder.pos_conv_embed.conv.parametrizations.weight.original1":
            # weight norm over every dim but the kernel one
            g = self._tensor("semantic_model.encoder.pos_conv_embed.conv.parametrizations.weight.original0")
            w = data_torch.float() * (g / data_torch.float().norm(dim=(0, 1), keepdim=True))
            # grouped conv, one batched matmul per tap: [OC, IC / G, K] -> [K, G, OC / G, IC / G]
            n_group = self.hparams["num_conv_pos_embedding_groups"]
            w = w.view(n_group, w.shape[0] // n_group, w.shape[1], w.shape[2]).permute(3, 0, 1, 2).contiguous()
            yield ("a.hub.pos_conv.weight", w)
            return

        # RVQ: an entry through out_proj is removed from the residual (encoder),
        # out_proj and fc2 fold into one table per codebook for the decoder
        m = re.match(r"quantizer\.quantizers\.(\d+)\.(codebook\.embed|project_out\.weight|project_out\.bias)$", name)
        if m:
            if m[2] == "codebook.embed":
                q = f"quantizer.quantizers.{m[1]}"
                out = data_torch.float() @ self._tensor(f"{q}.project_out.weight").T + self._tensor(f"{q}.project_out.bias")
                yield (f"a.rvq.{m[1]}.codebook", data_torch)
                yield (f"a.rvq.{m[1]}.out", out)
            return
        if name in ("fc2.weight", "fc2.bias"):
            fc2_w, fc2_b = self._tensor("fc2.weight"), self._tensor("fc2.bias")
            if name == "fc2.weight":
                tables = []
                for c in range(N_CODEBOOKS):
                    q = f"quantizer.quantizers.{c}"
                    tables.append(self._tensor(f"{q}.codebook.embed") @ self._tensor(f"{q}.project_out.weight").T @ fc2_w.T)
                yield ("a.gen.rvq.weight", torch.cat(tables))
            else:
                bias = fc2_b + sum(fc2_w @ self._tensor(f"quantizer.quantizers.{c}.project_out.bias") for c in range(N_CODEBOOKS))
                yield ("a.gen.rvq.bias", bias)
            return

        new_name = name
        for src, dst in self._RENAMES:
            new_name, n = re.subn(src, dst, name)
            if n:
                break
        else:
            raise ValueError(f"Reverb: unexpected tensor {name}")
        # res_unit1..3 -> res.0..2
        new_name = re.sub(r"\.R(\d)\.", lambda r: f".{int(r[1]) - 1}.", new_name)

        if new_name.endswith(".alpha"):
            alpha, beta = fold_snake(data_torch)
            yield (new_name, alpha)
            yield (new_name.removesuffix(".alpha") + ".beta", beta)
            return
        # the encoder convs are taps-major
        if new_name.startswith(("a.vae.enc.", "a.hub.fe.", "a.sem.")) and data_torch.dim() == 3:
            data_torch = _taps(data_torch)
        yield (new_name, data_torch)

    def generate_extra_tensors(self) -> Iterable[tuple[str, Tensor]]:
        # 24 kHz -> 16 kHz for HuBERT, a conv of stride 3 with 2 outputs
        yield ("a.hub.resample.weight", _taps(_resample_kernel(3, 2)))
        yield from self._voices()

    def _voices(self) -> Iterable[tuple[str, Tensor]]:
        # preset voices: rows of the codes, transcript ids, speaking time in frames
        from transformers import AutoTokenizer
        voices = sorted((self.dir_model / "voices").glob("*.json"))
        if not voices:
            logger.warning("Reverb: no voices/*.json, the GGUF has no preset voice")
            return
        tokenizer = AutoTokenizer.from_pretrained(self.dir_model / "model")
        assert tokenizer is not None
        embd = LazyTorchTensor.to_eager(self.model_tensors["audio_embeddings.weight"]()).float()
        offsets = N_CODES * torch.arange(N_CODEBOOKS)[:, None]
        for path in voices:
            with open(path, encoding="utf-8") as f:
                voice = json.load(f)
            codes = torch.tensor(voice["codes"], dtype=torch.long).view(N_CODEBOOKS, -1)
            assert int(codes.min()) >= 0 and int(codes.max()) < N_CODES - 1, path
            ids = tokenizer(voice["transcript"]).input_ids
            speech = min(voice.get("speech_frames") or codes.shape[1], codes.shape[1])
            yield (f"voice.{path.stem}", embd[codes + offsets].sum(0))
            yield (f"voice.{path.stem}.text", torch.tensor(ids, dtype=torch.float32))
            yield (f"voice.{path.stem}.speech", torch.tensor([speech], dtype=torch.float32))
        logger.info(f"gguf: {len(voices)} preset voices")
