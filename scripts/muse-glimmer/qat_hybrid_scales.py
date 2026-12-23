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
    def __init__(self, gate, up, fixed_down, gate_trits=None, up_trits=None):
        super().__init__()
        self.register_buffer("T_gate", gate[0] if gate_trits is None else gate_trits)
        self.register_buffer("T_up", up[0] if up_trits is None else up_trits)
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
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--train-tokens", type=int, default=1536)
    ap.add_argument("--layers", default="0-51")
    ap.add_argument("--auto-recompute-trits", action="store_true",
                    help="recompute gate/up trits after training and keep them only if validation MSE improves")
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
        scheduler = None
        if args.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
        for _ in range(args.steps):
            opt.zero_grad(set_to_none=True)
            pred = net(x_tr)
            loss = ((pred - y_tr) ** 2).mean()
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_([net.log_gate, net.log_up], args.grad_clip)
            opt.step()
            if scheduler is not None:
                scheduler.step()
        final_va = eval_rel(net, x_va, y_va)
        out_gate = gate[0]
        out_up = up[0]
        out_va = final_va
        use_recomputed = False
        if args.auto_recompute_trits:
            a_gate = torch.exp(net.log_gate).detach().half().float()
            a_up = torch.exp(net.log_up).detach().half().float()
            T_gate_new = torch.clamp(torch.round(gate[2] * torch.where(a_gate > 0, 1.0 / a_gate, torch.zeros_like(a_gate))[..., None]), -1.0, 1.0)
            T_up_new = torch.clamp(torch.round(up[2] * torch.where(a_up > 0, 1.0 / a_up, torch.zeros_like(a_up))[..., None]), -1.0, 1.0)
            net_re = HybridFFN(gate, up, fixed_down, gate_trits=T_gate_new, up_trits=T_up_new).cuda()
            net_re.log_gate.data.copy_(net.log_gate.data)
            net_re.log_up.data.copy_(net.log_up.data)
            out_va = eval_rel(net_re, x_va, y_va)
            if out_va < final_va:
                out_gate = T_gate_new
                out_up = T_up_new
                use_recomputed = True
            else:
                out_va = final_va
            del net_re, T_gate_new, T_up_new, a_gate, a_up
        for mod, T, loga in (("gate_proj", out_gate, net.log_gate), ("up_proj", out_up, net.log_up)):
            key = f"blk.{layer}.ffn_{'gate' if mod == 'gate_proj' else 'up'}.weight"
            a16 = torch.exp(loga).detach().half().float()
            write_projection(files, key, T, a16)
        print(f"layer {layer:2d}: val rel {init_va:.4f} -> {final_va:.4f}" + (f" (recomputed {out_va:.4f}, used={use_recomputed})" if args.auto_recompute_trits else "") + f"  {time.time()-tl:.1f}s", flush=True)
        del gate, up, down, fixed_down, net, x_tr, y_tr, x_va, y_va, x_all, y_all
        torch.cuda.empty_cache()
    shards.close()
    print(f"all done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
