import argparse
import json
import struct
import unicodedata
from pathlib import Path

import gguf
import numpy as np
from gguf import MODEL_TENSOR as T


def format_tensor_name(tensor: T, bid: int | None = None, suffix: str = ".weight") -> str:
    return gguf.TENSOR_NAMES[tensor].format(bid=bid) + suffix


def japanese(path):
    readings = {chr(i): chr(i - 96) for i in range(0x30a1, 0x30f7)}
    if not path.exists():
        return readings
    buf = path.read_bytes()
    _, version, _, count, _, _, trie, tokens, features, _ = struct.unpack_from("<10I", buf)
    if version != 102 or tokens != count * 16 or trie % 8 or 72 + trie + tokens + features != len(buf):
        raise ValueError("invalid Open JTalk dictionary")
    nodes = np.frombuffer(buf, "<i4", trie // 4, 72).reshape(-1, 2)
    base, check = nodes.T
    arcs = np.flatnonzero(base > 0)
    back = np.zeros(len(base), dtype=np.int32)
    if base.max() >= len(base) or check.min() < 0 or check.max() >= len(base):
        raise ValueError("invalid Open JTalk trie")
    back[base[arcs]] = arcs
    start = 72 + trie
    for leaf in np.flatnonzero(base < 0).tolist():
        node = leaf
        key = bytearray()
        while node != 1 and len(key) < 24:
            arc = int(back[node])
            node = int(check[arc])
            key.append(arc - node - 1)
        if node != 1:
            continue
        surface = key[::-1].decode()
        if len(surface) > 6 or surface.isascii():
            continue
        index = -1 - int(base[leaf])
        best = 32768
        for i in range(index >> 8, (index >> 8) + (index & 255)):
            cost, off = struct.unpack_from("<hI", buf, start + 16 * i + 6)
            if cost >= best:
                continue
            at = start + tokens + off
            fields = buf[at:buf.index(b"\0", at)].decode().split(",")
            if len(fields) < 9 or fields[8] == "*" or (fields[1] == "固有名詞" and cost > 6000):
                continue
            reading = fields[8].replace("’", "")
            readings[surface] = "".join(chr(ord(c) - 96) if 0x30a1 <= ord(c) <= 0x30f6 else c for c in reading)
            best = cost
    return readings


def frontend(text, src, manifest):
    try:
        from pypinyin import Style, lazy_pinyin  # ty: ignore[import-not-found]
        from pypinyin.constants import PHRASES_DICT, PINYIN_DICT  # ty: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError("NeuTTS conversion requires pypinyin. Run: python3 -m pip install pypinyin") from exc

    def pinyin(s):
        return " ".join(lazy_pinyin(s, style=Style.TONE3))

    zh = {chr(c): pinyin(chr(c)) for c in PINYIN_DICT if 0x3400 <= c < 0xa000}
    for key in PHRASES_DICT:
        if 2 <= len(key) <= 4 and all(c in zh for c in key):
            value = pinyin(key)
            if value != " ".join(zh[c] for c in key):
                zh[key] = value
    ja = japanese(src / "japanese" / "sys.dic")
    ko = {}
    for i in range(11172):
        lead, rest = divmod(i, 588)
        vowel, tail = divmod(rest, 28)
        ko[chr(0xac00 + i)] = chr(0xe000 + lead) + chr(0xe100 + vowel) + (chr(0xe200 + tail) if tail else "")
    text.add_tts_dicts({"ja": ja, "zh": zh, "ko": ko, "langs": {k: v["language"] for k, v in manifest.items()}})
    templates = Path(__file__).resolve().parents[1] / "models" / "templates"
    norm = (templates / "Zyphra-ZONOS3-Mini-tts.jinja").read_text(encoding="utf-8")
    template = (templates / "neuphonic-neutts-mini-1-tts.jinja").read_text(encoding="utf-8")
    text.add_chat_template([{"name": "tts", "template": template.replace("{# numbers #}", norm)}])
    for info in manifest.values():
        lang = info["language"]
        s = unicodedata.normalize("NFKC", info["transcript"])
        if lang == "zh":
            s = pinyin(s).replace(" ,", ",").replace(" .", ".").replace(" :", ":")
        elif lang == "ja":
            units = []
            while s:
                word = next((s[:n] for n in range(min(6, len(s)), 0, -1) if s[:n] in ja), s[0])
                units.append(ja.get(word, word))
                s = s[len(word):]
            s = " ".join(units) + "。"
        elif lang == "ko":
            s = "".join(ko.get(c, c) for c in s)
        info["transcript"] = s


def save(writer):
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def add_encoder(mm, path, projection, bias):
    reader = gguf.GGUFReader(path)
    if reader.fields["general.architecture"].contents() != "voiceenc":
        raise ValueError("expected NeuTTS voice encoder")
    mm.add_clip_has_audio_encoder(True)
    mm.add_clip_audio_projector_type("neutts_spkenc")
    mm.add_audio_projection_dim(512)
    mm.add_audio_embedding_length(512)
    mm.add_audio_feed_forward_length(2048)
    mm.add_audio_block_count(8)
    mm.add_audio_head_count(8)
    mm.add_audio_attention_layernorm_eps(1e-5)
    mm.add_audio_num_mel_bins(1)
    mm.add_tensor(format_tensor_name(T.A_ENC_SPEAKER_PROJ), projection.astype(np.float32))
    mm.add_tensor(format_tensor_name(T.A_ENC_SPEAKER_PROJ, suffix=".bias"), bias.astype(np.float32))
    convs = {
        "conv0": (T.A_ENC_SEANET_CONV_IN, None, 7),
        "last":  (T.A_ENC_SEANET_CONV_OUT, None, 3),
        "down":  (T.A_ENC_DOWNSAMPLE_CONV, None, 4),
    }
    for i, stride in enumerate((4, 5, 6, 8)):
        convs[f"st{i}.res1"] = (T.A_ENC_SEANET_RES_CONV1, i, 3)
        convs[f"st{i}.res2"] = (T.A_ENC_SEANET_RES_CONV2, i, 1)
        convs[f"st{i}.down"] = (T.A_ENC_SEANET_SCALE_CONV, i, 2 * stride)
    tf = {
        "n1":  T.A_ENC_INPUT_NORM,
        "n2":  T.A_ENC_OUTPUT_NORM,
        "ls1": T.A_ENC_ATTN_SCALE,
        "ls2": T.A_ENC_FFN_SCALE_LS,
        "o":   T.A_ENC_OUTPUT,
        "fc1": T.A_ENC_FFN_UP,
        "fc2": T.A_ENC_FFN_DOWN,
    }
    for t in reader.tensors:
        if t.name.startswith("tf."):
            _, idx, key = t.name.split(".")
            if key == "qkv":
                for part, arr in zip((T.A_ENC_ATTN_Q, T.A_ENC_ATTN_K, T.A_ENC_ATTN_V), np.split(t.data, 3)):
                    mm.add_tensor(format_tensor_name(part, int(idx)), arr, raw_dtype=t.tensor_type)
            else:
                suffix = ".bias" if key.endswith("b") else ".weight"
                mm.add_tensor(format_tensor_name(tf[key.removesuffix("b")], int(idx), suffix), t.data, raw_dtype=t.tensor_type)
        else:
            key, suffix = t.name.rsplit(".", 1)
            tensor, bid, width = convs[key]
            arr = t.data
            if suffix == "weight":
                w = gguf.dequantize(arr, t.tensor_type)
                arr = w.reshape(len(w), width, -1).transpose(0, 2, 1).astype(np.float16)
            mm.add_tensor(format_tensor_name(tensor, bid, "." + suffix), np.ascontiguousarray(arr))


def convert(src: Path, voices: Path, dst: Path):
    reader = gguf.GGUFReader(src / "neutts-backbone-q8_0.gguf")
    decoder = gguf.GGUFReader(src / "neutts-decoder-q8_0.gguf")
    tensors = {t.name: t for t in reader.tensors}

    def field(name):
        return reader.fields["minitts." + name].contents()

    def data(name):
        return tensors[name].data

    if [field(k) for k in ("d", "layers", "heads", "xdim", "loop.mode", "loop.use")] != [512, 9, 8, 96, "range", 1]:
        raise ValueError("expected NeuTTS Mini 1")
    dst.mkdir(parents=True, exist_ok=True)
    text = gguf.GGUFWriter(dst / "neutts.gguf", "pockettts")
    mm = gguf.GGUFWriter(dst / "mmproj-neutts.gguf", "clip")
    for writer in (text, mm):
        writer.add_name("NeuTTS Mini 1")
        writer.add_license("neutts-open-license-1.1")
        writer.add_quantization_version(gguf.GGML_QUANT_VERSION)
    a, b = field("loop.a"), field("loop.b")
    layers = list(range(b)) + list(range(a, field("layers")))
    text.add_context_length(2048)
    text.add_embedding_length(512)
    text.add_block_count(len(layers))
    text.add_head_count(8)
    text.add_feed_forward_length(2048)
    text.add_layer_norm_eps(1e-5)
    text.add_loop_start(b)
    text.add_loop_end(2 * b - a)
    text.add_residual_scale(float(data("loop_gate")[0]))
    text.add_classifier_free_guidance(True)
    text.add_tokenizer_model("t5")
    text.add_tokenizer_pre("default")
    tokens = ["<|audio_bos|>", *field("spm.pieces")]
    extra = [f"<|{lang}|>" for lang in field("languages")] + ["<|unit|>", "<|timestamps|>"]
    extra += [f"<|event_{i}|>" if i != 1 else "<|endoftext|>" for i in range(111)]
    extra += [f"<|ipa_{i}|>" for i in range(field("ids.n_ipa"))]
    text.add_token_list(tokens + extra)
    text.add_token_scores([0., *field("spm.scores")] + [0.] * len(extra))
    text.add_token_types([3, *field("spm.types")] + [3] * len(extra))
    text.add_unk_token_id(1)
    text.add_bos_token_id(0)
    text.add_eos_token_id(field("ids.ev0") + 1)
    text.add_add_bos_token(False)
    text.add_add_eos_token(False)
    text.add_add_space_prefix(False)
    text.add_remove_extra_whitespaces(False)
    emb = data("emb.weight").copy()
    emb[0] += data("bos")
    text.add_tensor(format_tensor_name(T.TOKEN_EMBD), emb)
    for suffix in ("weight", "bias"):
        text.add_tensor(format_tensor_name(T.OUTPUT_NORM, suffix="." + suffix), data("ln." + suffix))
    for i, block in enumerate(layers):
        for key, tensor in (("ln1", T.ATTN_NORM), ("ln2", T.FFN_NORM), ("qkv", T.ATTN_QKV),
                            ("o", T.ATTN_OUT), ("w1", T.FFN_UP), ("w2", T.FFN_DOWN)):
            for suffix in ("weight", "bias") if key.startswith("ln") else ("weight",):
                t = tensors[f"blocks.{block}.{key}.{suffix}"]
                arr = t.data
                if key == "qkv":
                    arr = arr.copy()
                    arr[:1024] = t.data[:1024].reshape(16, 2, 32, -1).swapaxes(1, 2).reshape(1024, -1)
                text.add_tensor(format_tensor_name(tensor, i, "." + suffix), arr, raw_dtype=t.tensor_type)

    mm.add_clip_has_gen_audio_encoder(True)
    mm.add_clip_gen_audio_projector_type("neutts_gen")
    mm.add_gen_audio_projection_dim(512)
    mm.add_gen_audio_embedding_length(512)
    mm.add_gen_audio_feed_forward_length(1280)
    mm.add_gen_audio_block_count(2)
    mm.add_gen_audio_head_count(8)
    mm.add_gen_audio_attention_layernorm_eps(1e-6)
    mm.add_gen_audio_model_variant("neutts-mini-1")
    flow = {
        "inp":           (T.A_GEN_FLOW_INPUT_PROJ, None),
        "cond":          (T.A_GEN_FLOW_COND_EMBD, None),
        "out":           (T.A_GEN_FLOW_FINAL_PROJ, None),
        "fada.1":        (T.A_GEN_FLOW_FINAL_ADA, None),
        "times.0.mlp.0": (T.A_GEN_FLOW_TIME_UP, 0),
        "times.0.mlp.2": (T.A_GEN_FLOW_TIME_DOWN, 0),
    }
    for i in range(field("head_depth")):
        flow[f"blocks.{i}.ln"] = (T.A_GEN_FLOW_BLK_NORM, i)
        flow[f"blocks.{i}.mlp.0"] = (T.A_GEN_FLOW_BLK_UP, i)
        flow[f"blocks.{i}.mlp.2"] = (T.A_GEN_FLOW_BLK_DOWN, i)
        flow[f"blocks.{i}.ada.1"] = (T.A_GEN_FLOW_BLK_ADA, i)
    for key, (tensor, bid) in flow.items():
        for suffix in ("weight", "bias"):
            t = tensors[f"head.{key}.{suffix}"]
            mm.add_tensor(format_tensor_name(tensor, bid, "." + suffix), t.data, raw_dtype=t.tensor_type)
    mm.add_tensor(format_tensor_name(T.A_GEN_FLOW_TIME_FREQS, 0, suffix=""), data("head.times.0.freq"))
    mm.add_tensor(format_tensor_name(T.A_GEN_FLOW_TIME_NORM, 0, suffix=""), data("head.times.0.mlp.3.alpha"))
    mm.add_tensor(format_tensor_name(T.A_GEN_INPUT_LINEAR), data("inp.weight"))
    mm.add_tensor(format_tensor_name(T.A_GEN_INPUT_LINEAR, suffix=".bias"), data("emb.weight")[0])
    for key in ("zproj.weight", "ev.weight", "ev.bias"):
        mm.add_tensor("a.gen." + key, data(key))

    scale = field("frames.scale")
    down = data("frames.down_t").astype(np.float64)
    up = data("frames.up_t").astype(np.float64)
    mean = data("frames.mean")
    encoder = src / "neutts-voice-encoder-q8_0.gguf"
    if encoder.exists():
        projection = data("inp.weight") @ down / scale
        add_encoder(mm, encoder, projection, data("emb.weight")[0] - projection @ mean)
    dec = {t.name: t.data for t in decoder.tensors}
    proj = dec["latent.w_rvq"].astype(np.float64) @ dec["latent.winv"]
    proj /= dec["norm.std"][:, None]
    post = np.array(field("post.a")) - 1
    wav_w = proj @ up @ (np.eye(96) + post[:, None] * (down @ up)) * scale
    wav_b = proj @ (mean + up @ field("post.b")) - dec["norm.mean"] / dec["norm.std"]
    mm.add_tensor("a.gen.wav.proj.weight", wav_w.astype(np.float32))
    mm.add_tensor("a.gen.wav.proj.bias", wav_b.astype(np.float32))
    for t in decoder.tensors:
        if t.name.endswith(".qkv"):
            for name, arr in zip(("q", "k", "v"), np.split(t.data, 3)):
                if name != "v":
                    arr = arr.reshape(8, 2, 32, -1).swapaxes(1, 2).reshape(512, -1)
                mm.add_tensor("a.gen.wav." + t.name[:-3] + name, arr, raw_dtype=t.tensor_type)
        elif not t.name.startswith(("latent.", "norm.")):
            mm.add_tensor("a.gen.wav." + t.name, t.data, raw_dtype=t.tensor_type)

    manifest = json.loads((voices / "voices.json").read_text(encoding="utf-8"))
    frontend(text, src, manifest)
    for name, info in manifest.items():
        if not name.isalnum() or len(name.encode()) > 57 or info["language"] not in field("languages"):
            raise ValueError(name)
        buf = (voices / f"{name}.mtv").read_bytes()
        magic, n, dim, count = struct.unpack_from("<4sIII", buf)
        if magic != b"MTV1" or dim != 512 or not 0 < n <= 375 or not 0 < count <= 1500:
            raise ValueError(name)
        y = np.frombuffer(buf, "<f4", n * dim, 16).reshape(n, dim)
        events = np.frombuffer(buf, "<i4", count, 16 + 4 * n * dim)
        if not np.isfinite(y).all() or np.max(np.abs(y)) > 10000:
            raise ValueError(f"invalid frames in {name}")
        ends = np.flatnonzero((events >= 6) & (events < 10))
        if not len(ends) or (events == -1).sum() != n or not np.all((events == -1) | ((events >= 2) & (events < 111))):
            raise ValueError(name)
        x = ((y - mean) @ down.T / scale).astype(np.float16).astype(np.float32)
        frames = x @ data("inp.weight").T + data("emb.weight")[0]
        rows = emb[events + field("ids.ev0")]
        rows[events == -1] = frames
        end = int(ends[-1])
        tail = rows[end + 1:][events[end + 1:] == -1]
        mm.add_tensor("voice." + name, np.concatenate([rows[:end + 1], tail]))
        text.add_uint32("neutts.tail." + name, len(tail) * 4 + int(events[end]) - 6)
        text.add_string("neutts.voice." + name, info["transcript"])
        text.add_string("neutts.lang." + name, info["language"])
    mm.add_gen_audio_default_voice(next(iter(manifest)))
    save(text)
    save(mm)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("voices", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    convert(args.model, args.voices, args.output)
