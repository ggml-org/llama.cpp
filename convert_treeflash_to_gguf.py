#!/usr/bin/env python3
"""Convert a TreeFlash head, optionally embedding it in a compatible LiLiCorr draft GGUF."""

import argparse
import hashlib
import sys
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "gguf-py"))
import gguf


def check_output(outfile: Path, *sources: Path) -> None:
    for source in sources:
        if outfile.resolve() == source.resolve() or (outfile.exists() and outfile.samefile(source)):
            raise ValueError(f"Output must be a separate file from input {source}")


def convert(head: Path, target: Path, outfile: Path, device: str) -> None:
    import torch
    import torch.nn.functional as F

    check_output(outfile, head, target)
    checkpoint = torch.load(head, map_location="cpu", weights_only=True)
    state, cfg = checkpoint["state"], checkpoint["cfg"]
    if not (cfg.get("parent") and cfg.get("use_h") and cfg.get("mkfeat") and cfg.get("nl") == 1):
        raise ValueError("Expected a parent-conditioned TreeFlash head with one hidden layer and Markov features")
    depth, slots, candidates = state["T"].shape
    if (depth, slots, candidates) != (7, 21, 20):
        raise ValueError("Expected 7 draft positions and 20 candidates per position")

    reader = gguf.GGUFReader(target)
    emb = next((tensor for tensor in reader.tensors if tensor.name == "token_embd.weight"), None)
    if emb is None:
        raise ValueError(f"No token_embd.weight in {target}; pass the target GGUF containing its embeddings")
    width, vocab = map(int, emb.shape)
    if width != cfg["d_embed"]:
        raise ValueError(f"Target embedding width {width} differs from trained head width {cfg['d_embed']}")

    # The target GGUF may store embeddings in a quantized format. Use the exact table
    # that is served; projecting all vocabulary rows here avoids doing it at decode time.
    def project_weight(name):
        return state[name].to(device=device, dtype=torch.bfloat16)

    wv = project_weight("Wv.weight")
    wu = project_weight("Wu.weight")
    ws = project_weight("w.weight")
    vtable = np.empty((vocab, wv.shape[0]), dtype=np.float16)
    utable = np.empty_like(vtable)
    scalar = np.empty(vocab, dtype=np.float32)
    chunk_size = 256
    with torch.inference_mode():
        for start in range(0, vocab, chunk_size):
            stop = min(start + chunk_size, vocab)
            values = gguf.dequantize(emb.data[start:stop], emb.tensor_type)
            x = torch.from_numpy(np.array(values, dtype=np.float32, copy=True)).to(device)
            x = (x * torch.rsqrt(x.square().mean(dim=-1, keepdim=True) + 1e-5)).bfloat16()
            vtable[start:stop] = F.linear(x, wv).half().cpu().numpy()
            u = F.linear(x, wu).float()
            utable[start:stop] = F.layer_norm(u, [u.shape[-1]]).half().cpu().numpy()
            scalar[start:stop] = F.linear(x, ws).float().flatten().cpu().numpy()

    with tempfile.TemporaryDirectory(dir=outfile.parent, prefix=".treeflash-") as staging_dir:
        staged = Path(staging_dir) / outfile.name
        with closing(gguf.GGUFWriter(staged, "treeflash")) as writer:
            writer.add_string("treeflash.checkpoint_sha256", hashlib.sha256(head.read_bytes()).hexdigest())
            writer.add_string("treeflash.target_file", target.name)
            writer.add_tensor("embedding.value", vtable)
            writer.add_tensor("embedding.parent", utable)
            writer.add_tensor("embedding.bias", scalar)
            for key, tensor in state.items():
                if key in ("Wv.weight", "Wu.weight", "w.weight"):
                    continue
                writer.add_tensor(key, tensor.float().contiguous().numpy())
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        staged.replace(outfile)


def embed(draft: Path, head: Path, outfile: Path) -> None:
    check_output(outfile, draft, head)
    backbone = gguf.GGUFReader(draft)
    scorer = gguf.GGUFReader(head)
    if backbone.fields["general.architecture"].contents() != "dflash" or "lilicorr.hidden_size" not in backbone.fields:
        raise ValueError("Expected a DFlash-family LiLiCorr draft GGUF")
    if scorer.fields["general.architecture"].contents() != "treeflash":
        raise ValueError("Expected a projected TreeFlash head GGUF")
    for reader in (backbone, scorer):
        shards = reader.get_field(gguf.Keys.Split.LLM_KV_SPLIT_COUNT)
        if shards and shards.contents() > 1:
            raise ValueError("Merge the GGUF shards before embedding a TreeFlash head")

    weights = {t.name: t for t in scorer.tensors}
    width = backbone.fields["dflash.embedding_length"].contents()
    block = backbone.fields["dflash.block_size"].contents()
    if list(weights["T"].shape) != [20, 21, 7] or block != 8 or weights["Wh.weight"].shape[0] != width:
        raise ValueError("Incompatible TreeFlash depth, block size, or draft hidden width")
    tokens = backbone.get_field(gguf.Keys.Tokenizer.LIST)
    if tokens and weights["embedding.value"].shape[1] != len(tokens.data):
        raise ValueError("Draft and projected TreeFlash head have different vocabularies")

    # LiLiCorr's scorer transformer and feature MLP also use blk.N.* names
    # after the backbone's dflash.block_count. Its input projections use lilicorr.*.
    n_layers = backbone.fields["dflash.block_count"].contents()
    retained = {}
    for t in backbone.tensors:
        if t.name.startswith("lilicorr."):
            continue
        if t.name.startswith("blk.") and int(t.name.split(".")[1]) >= n_layers:
            continue
        retained[t.name] = t

    names = backbone.get_field(gguf.Keys.General.TENSOR_EXTRA_NAME)
    extra_names = names.contents() if names else []
    with tempfile.TemporaryDirectory(dir=outfile.parent, prefix=".treeflash-") as staging_dir:
        staged = Path(staging_dir) / outfile.name
        with closing(gguf.GGUFWriter(staged, "dflash", endianess=backbone.endianess)) as writer:
            for key, field in backbone.fields.items():
                if key.startswith(("GGUF.", "split.", "lilicorr.")) or key in (
                    gguf.Keys.General.ARCHITECTURE, gguf.Keys.General.NAME, gguf.Keys.General.SIZE_LABEL,
                ):
                    continue
                value = field.contents()
                if key == gguf.Keys.General.ALIGNMENT:
                    writer.add_custom_alignment(value)
                    continue
                if key.startswith("general.tensor_extra."):
                    if len(value) != len(extra_names):
                        raise ValueError(f"{key} must have one entry per tensor_extra name")
                    value = [v for name, v in zip(extra_names, value) if name in retained]
                    if not value:
                        continue
                writer.add_key_value(key, value, field.types[0], sub_type=field.types[-1])
            writer.add_name(outfile.stem)
            for key, field in scorer.fields.items():
                if key.startswith("treeflash."):
                    writer.add_key_value(key, field.contents(), field.types[0], sub_type=field.types[-1])
            for t in retained.values():
                writer.add_tensor(t.name, t.data, raw_dtype=t.tensor_type, tensor_endianess=backbone.endianess)
            for t in scorer.tensors:
                writer.add_tensor("treeflash." + t.name, t.data, raw_dtype=t.tensor_type, tensor_endianess=scorer.endianess)
            writer.add_size_label(gguf.size_label(*writer.get_total_parameter_count()))
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
        staged.replace(outfile)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--head", type=Path, help="TreeFlash PyTorch checkpoint to project")
    inputs.add_argument("--head-gguf", type=Path, help="Existing projected TreeFlash head GGUF to embed")
    parser.add_argument("--target", type=Path, help="Target model GGUF with token embeddings (for --head)")
    parser.add_argument("--draft", type=Path, help="LiLiCorr draft GGUF whose scorer will be replaced")
    parser.add_argument("--outfile", type=Path, required=True, help="Destination GGUF")
    parser.add_argument("--device", default="cpu", help="Device used to precompute embedding projections, e.g. cuda")
    args = parser.parse_args()
    if args.head_gguf:
        if not args.draft or args.target:
            parser.error("--head-gguf requires --draft and already contains the target embedding projections")
        embed(args.draft, args.head_gguf, args.outfile)
    elif not args.target:
        parser.error("--head requires --target")
    elif args.draft:
        check_output(args.outfile, args.head, args.target, args.draft)
        with tempfile.TemporaryDirectory(dir=args.outfile.parent, prefix=".treeflash-") as staging_dir:
            projected = Path(staging_dir) / "projected.gguf"
            convert(args.head, args.target, projected, args.device)
            embed(args.draft, projected, args.outfile)
    else:
        convert(args.head, args.target, args.outfile, args.device)
