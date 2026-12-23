#!/usr/bin/env python3
"""Layer-wise QAT of gate/up ternary scales with down_proj fixed to exact Q4_1."""
import argparse
import importlib.util
import os
import shutil
import time

import numpy as np
import torch
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
ROOT = os.environ.get("MUSE_SOURCE_DIR", os.path.join(PROJECT_DIR, "Muse-Glimmer-1.5-30B-INT4"))
WORK_DIR = os.environ.get("MUSE_WORK_DIR", os.path.join(PROJECT_DIR, "work"))
spec = importlib.util.spec_from_file_location("qgen", os.path.join(SCRIPT_DIR, "quantize_ffn_ternary_gguf.py"))
q = importlib.util.module_from_spec(spec)
spec.loader.exec_module(q)

from qat_ffn_scales import load_imatrix, load_proj_gpu, write_projection


class HybridFFN(torch.nn.Module):
    def __init__(self, gate, up, fixed_down):
        super().__init__()
        self.register_buffer("T_gate", gate[0])
        self.register_buffer("T_up", up[0])
        self.log_gate = torch.nn.Parameter(torch.log(gate[1].clamp_min(1e-8)).contiguous())
        self.log_up = torch.nn.Parameter(torch.log(up[1].clamp_min(1e-8)).contiguous())
        self.fixed_down = fixed_down

    def weights(self, mod):
        if mod == "down_proj":
            return self.fixed_down
        T = self.T_gate if mod == "gate_proj" else self.T_up
        a = torch.exp(self.log_gate if mod == "gate_proj" else self.log_up)
        N, G, _ = T.shape
        return (T * a[..., None]).reshape(N, G * 256)

    def forward(self, x):
        def mm(a, w):
            return (a.to(torch.bfloat16) @ w.to(torch.bfloat16).T).float()
        g = mm(x, self.weights("gate_proj"))
        u = mm(x, self.weights("up_proj"))
        h = F.silu(g) * u
        return mm(h, self.fixed_down)


def eval_rel(net, x, y):
    with torch.no_grad():
        pred = net(x)
        return float(((pred - y) ** 2).sum().item() / (y ** 2).sum().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-text", required=True, help="hybrid text GGUF (down_proj already Q4_1)")
    ap.add_argument("--src-vl", required=True, help="hybrid VL GGUF (down_proj already Q4_1)")
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--out-vl", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--calib-dir", default=os.path.join(WORK_DIR, "calib_official"))
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--train-tokens", type=int, default=1536)
    ap.add_argument("--layers", default="0-51")
    ap.add_argument("--skip-copy", action="store_true")
    args = ap.parse_args()

    l0, l1 = [int(x) for x in args.layers.split("-")]
    torch.cuda.set_device(0)
    imatrix = load_imatrix(args.imatrix)
    t0 = time.time()
    if not args.skip_copy:
        for src, dst in ((args.src_text, args.out_text), (args.src_vl, args.out_vl)):
            if os.path.exists(dst):
                os.remove(dst)
            shutil.copyfile(src, dst)
        print(f"copied hybrid GGUFs in {time.time()-t0:.1f}s", flush=True)

    files = {}
    for path in (args.out_text, args.out_vl):
        with open(path, "rb") as f:
            hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        for inf in hdr["infos"]:
            if inf["name"].startswith("blk.") and (".ffn_gate.weight" in inf["name"] or ".ffn_up.weight" in inf["name"]):
                files.setdefault(inf["name"], []).append((path, hdr["data_start"] + inf["offset"]))

    shards = q.Shards()
    for layer in range(l0, l1 + 1):
        tl = time.time()
        gate = load_proj_gpu(shards, layer, "gate_proj", imatrix[f"blk.{layer}.ffn_gate.weight"])
        up = load_proj_gpu(shards, layer, "up_proj", imatrix[f"blk.{layer}.ffn_up.weight"])
        down = load_proj_gpu(shards, layer, "down_proj", None)
        fixed_down = down[2].reshape(6656, 19968).contiguous()
        x_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_norm-{layer}.bin"), dtype=np.float32).reshape(-1, 6656)
        y_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_out-{layer}.bin"), dtype=np.float32).reshape(-1, 6656)
        ntr = args.train_tokens
        x_tr = torch.from_numpy(x_all[:ntr].copy()).cuda()
        y_tr = torch.from_numpy(y_all[:ntr].copy()).cuda()
        x_va = torch.from_numpy(x_all[ntr:].copy()).cuda()
        y_va = torch.from_numpy(y_all[ntr:].copy()).cuda()
        net = HybridFFN(gate, up, fixed_down).cuda()
        init_va = eval_rel(net, x_va, y_va)
        opt = torch.optim.Adam([net.log_gate, net.log_up], lr=args.lr)
        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)
            pred = net(x_tr)
            loss = ((pred - y_tr) ** 2).mean()
            loss.backward()
            opt.step()
        final_va = eval_rel(net, x_va, y_va)
        for mod, T, loga in (("gate_proj", gate[0], net.log_gate), ("up_proj", up[0], net.log_up)):
            key = f"blk.{layer}.ffn_{'gate' if mod == 'gate_proj' else 'up'}.weight"
            a16 = torch.exp(loga).detach().half().float()
            write_projection(files, key, T, a16)
        print(f"layer {layer:2d}: val rel {init_va:.4f} -> {final_va:.4f}  {time.time()-tl:.1f}s", flush=True)
        del gate, up, down, fixed_down, net, x_tr, y_tr, x_va, y_va, x_all, y_all
        torch.cuda.empty_cache()
    shards.close()
    print(f"all done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
