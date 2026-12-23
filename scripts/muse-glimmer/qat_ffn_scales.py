#!/usr/bin/env python3
"""Layer-wise QAT of ternary FFN scales for all 52 layers, writing new text and VL GGUFs."""
import argparse
import importlib.util
import math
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


def load_imatrix(path):
    with open(path, "rb") as f:
        hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        f.seek(hdr["data_start"])
        data = f.read()
    out = {}
    for inf in hdr["infos"]:
        if inf["name"].endswith(".in_sum2"):
            out[inf["name"][:-8]] = np.frombuffer(
                data, dtype=np.float32, count=inf["dims"][0], offset=inf["offset"]
            ).copy()
    return out


def load_proj_gpu(shards, layer, mod, s=None):
    prefix = f"model.language_model.layers.{layer}.mlp.{mod}"
    packed = torch.from_numpy(shards.get(prefix + ".weight_packed", np.uint8)).cuda()
    scale = torch.from_numpy(shards.get(prefix + ".weight_scale", np.float16)).cuda().float()
    offset = torch.from_numpy(shards.get(prefix + ".weight_offset", np.float16)).cuda().float()
    N, K2 = packed.shape
    K = K2 * 2
    G = scale.shape[1]
    qq = torch.empty((N, K), dtype=torch.uint8, device="cuda")
    qq[:, 0::2] = packed & 0x0F
    qq[:, 1::2] = packed >> 4
    w = (qq.view(N, G, 256).float() + offset[..., None]) * scale[..., None]
    w = w.to(torch.bfloat16).float().contiguous()
    del qq, packed, scale, offset
    aw = w.abs()
    if s is None:
        alpha = aw.mean(dim=-1)
    else:
        sw = torch.from_numpy(s.astype(np.float32)).cuda().view(1, G, 256)
        alpha = (aw * sw).sum(dim=-1) / sw.sum(dim=-1)
    for _ in range(3):
        inv = torch.where(alpha > 0, 1.0 / alpha, torch.zeros_like(alpha))
        t = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0)
        mask = t != 0
        if s is None:
            num = torch.where(mask, aw, torch.zeros_like(aw)).sum(dim=-1)
            den = mask.sum(dim=-1).float()
        else:
            num = (torch.where(mask, aw, torch.zeros_like(aw)) * sw).sum(dim=-1)
            den = (mask.float() * sw).sum(dim=-1)
        alpha = torch.where(den > 0, num / den, torch.zeros_like(alpha))
    a16 = alpha.half().float()
    inv = torch.where(a16 > 0, 1.0 / a16, torch.zeros_like(a16))
    t = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0).contiguous()
    return t, a16.contiguous(), w


class LayerFFN(torch.nn.Module):
    def __init__(self, params, trit_ste=False):
        super().__init__()
        self.log_alpha = torch.nn.ParameterDict()
        self.trit_float = torch.nn.ParameterDict() if trit_ste else None
        for mod, (T, a, _) in params.items():
            if trit_ste:
                self.register_buffer("T_" + mod, T.round().to(torch.int8))
                self.trit_float[mod] = torch.nn.Parameter(T.float().contiguous())
            else:
                self.register_buffer("T_" + mod, T)
            self.log_alpha[mod] = torch.nn.Parameter(torch.log(a.clamp_min(1e-8)).contiguous())

    def weights(self, mod):
        if self.trit_float is not None:
            Tf = self.trit_float[mod]
            Tq = torch.clamp(torch.round(Tf), -1.0, 1.0)
            T = Tq + (Tf - Tf.detach())
        else:
            T = getattr(self, "T_" + mod)
        a = torch.exp(self.log_alpha[mod])
        N, G, _ = T.shape
        return (T * a[..., None]).reshape(N, G * 256)

    def forward(self, x):
        def mm(a, w):
            return (a.to(torch.bfloat16) @ w.to(torch.bfloat16).T).float()
        g = mm(x, self.weights("gate_proj"))
        u = mm(x, self.weights("up_proj"))
        h = F.silu(g) * u
        return mm(h, self.weights("down_proj"))


def eval_mse(net, x, y, params=None, alpha_override=None):
    with torch.no_grad():
        if params is None:
            pred = net(x)
        else:
            def mm(a, w):
                return (a.to(torch.bfloat16) @ w.to(torch.bfloat16).T).float()
            g = mm(x, (params["gate_proj"][0].float() * params["gate_proj"][1][..., None]).reshape(19968, -1))
            u = mm(x, (params["up_proj"][0].float() * params["up_proj"][1][..., None]).reshape(19968, -1))
            h = F.silu(g) * u
            pred = mm(h, (params["down_proj"][0].float() * params["down_proj"][1][..., None]).reshape(6656, -1))
        return float(((pred - y) ** 2).mean().item()), float(((pred - y) ** 2).sum().item() / (y ** 2).sum().item())


def write_projection(files, name, T, alpha16):
    N, G, _ = T.shape
    codes = (T.clamp(-1, 1).round().to(torch.int8).cpu().numpy() + 1).astype(np.uint8).reshape(-1, 256)
    packed = q.encode_base3(codes)
    scale_bytes = alpha16.cpu().numpy().astype(np.float16).view(np.uint8).reshape(-1, 2)
    blocks = np.concatenate([packed, scale_bytes], axis=1).reshape(N, G * 53)
    for path, offset in files[name]:
        with open(path, "r+b") as f:
            f.seek(offset)
            f.write(blocks.tobytes())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src-text", required=True)
    ap.add_argument("--src-vl", required=True)
    ap.add_argument("--out-text", required=True)
    ap.add_argument("--out-vl", required=True)
    ap.add_argument("--imatrix", required=True)
    ap.add_argument("--calib-dir", default=os.path.join(WORK_DIR, "calib_official"))
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--lr", type=float, default=0.02)
    ap.add_argument("--lr-schedule", choices=("constant", "cosine"), default="constant")
    ap.add_argument("--grad-clip", type=float, default=0.0)
    ap.add_argument("--train-tokens", type=int, default=1536)
    ap.add_argument("--layers", default="0-51")
    ap.add_argument("--recompute-trits", action="store_true")
    ap.add_argument("--auto-recompute-trits", action="store_true",
                    help="recompute trits after training and keep them only if validation MSE improves")
    ap.add_argument("--trit-ste", action="store_true",
                    help="also update ternary weights with straight-through sign steps")
    ap.add_argument("--trit-lr", type=float, default=0.02,
                    help="step size for --trit-ste sign updates")
    ap.add_argument("--trit-freeze-zeros", action="store_true",
                    help="with --trit-ste, keep originally zero trits fixed")
    ap.add_argument("--skip-copy", action="store_true")
    args = ap.parse_args()
    if args.auto_recompute_trits:
        args.recompute_trits = True

    l0, l1 = [int(x) for x in args.layers.split("-")]
    torch.cuda.set_device(0)
    imatrix = load_imatrix(args.imatrix)

    t0 = time.time()
    if not args.skip_copy:
        for path in (args.out_text, args.out_vl):
            if os.path.exists(path):
                os.remove(path)
        print(f"copying GGUFs ...", flush=True)
        shutil.copyfile(args.src_text, args.out_text)
        shutil.copyfile(args.src_vl, args.out_vl)
        print(f"copied in {time.time()-t0:.1f}s", flush=True)

    files = {}
    for path in (args.out_text, args.out_vl):
        with open(path, "rb") as f:
            hdr = q.parse_gguf_header(f.read(16 * 1024 * 1024))
        for inf in hdr["infos"]:
            if inf["name"].startswith("blk.") and (".ffn_gate.weight" in inf["name"] or ".ffn_up.weight" in inf["name"] or ".ffn_down.weight" in inf["name"]):
                files.setdefault(inf["name"], []).append((path, hdr["data_start"] + inf["offset"]))

    shards = q.Shards()
    for layer in range(l0, l1 + 1):
        tl = time.time()
        params = {}
        for mod in ("gate_proj", "up_proj", "down_proj"):
            key = f"blk.{layer}.ffn_{ {'gate_proj':'gate','up_proj':'up','down_proj':'down'}[mod] }.weight"
            params[mod] = load_proj_gpu(shards, layer, mod, imatrix[key])
        x_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_norm-{layer}.bin"), dtype=np.float32).reshape(-1, 6656)
        y_all = np.fromfile(os.path.join(args.calib_dir, f"ffn_out-{layer}.bin"), dtype=np.float32).reshape(-1, 6656)
        ntr = args.train_tokens
        x_tr = torch.from_numpy(x_all[:ntr].copy()).cuda()
        y_tr = torch.from_numpy(y_all[:ntr].copy()).cuda()
        x_va = torch.from_numpy(x_all[ntr:].copy()).cuda()
        y_va = torch.from_numpy(y_all[ntr:].copy()).cuda()
        net = LayerFFN(params, trit_ste=args.trit_ste).cuda()
        if args.trit_ste:
            for mod in params:
                T, a, w = params[mod]
                params[mod] = (T.round().to(torch.int8), a, w)
        init_tr = eval_mse(net, x_tr, y_tr)
        init_va = eval_mse(net, x_va, y_va)
        opt = torch.optim.Adam(net.log_alpha.parameters(), lr=args.lr)
        trit_params = list(net.trit_float.parameters()) if args.trit_ste else []
        scheduler = None
        if args.lr_schedule == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, args.steps), eta_min=args.lr * 0.05)
        for step in range(args.steps):
            net.zero_grad(set_to_none=True)
            pred = net(x_tr)
            loss = ((pred - y_tr) ** 2).mean()
            loss.backward()
            if args.grad_clip > 0.0:
                torch.nn.utils.clip_grad_norm_(net.log_alpha.parameters(), args.grad_clip)
            opt.step()
            if trit_params:
                trit_lr_now = args.trit_lr
                if args.lr_schedule == "cosine" and args.steps > 1:
                    eta_min = args.trit_lr * 0.05
                    trit_lr_now = eta_min + 0.5 * (args.trit_lr - eta_min) * (1.0 + math.cos(math.pi * step / (args.steps - 1)))
                with torch.no_grad():
                    for mod, p in net.trit_float.items():
                        if p.grad is not None:
                            if args.trit_freeze_zeros:
                                p.grad.mul_((getattr(net, "T_" + mod) != 0).to(p.grad.dtype))
                            p.add_(p.grad.sign(), alpha=-trit_lr_now)
            if scheduler is not None:
                scheduler.step()
        final_tr = eval_mse(net, x_tr, y_tr)
        final_va = eval_mse(net, x_va, y_va)

        learned_params = {}
        out_params = {}
        for mod in ("gate_proj", "up_proj", "down_proj"):
            T, _, w = params[mod]
            a16 = torch.exp(net.log_alpha[mod]).detach().half().float()
            if args.trit_ste:
                T = torch.clamp(torch.round(net.trit_float[mod].detach()), -1.0, 1.0)
            learned_params[mod] = (T, a16, w)
            if args.recompute_trits:
                inv = torch.where(a16 > 0, 1.0 / a16, torch.zeros_like(a16))
                T_new = torch.clamp(torch.round(w * inv[..., None]), -1.0, 1.0)
                T = T_new
            out_params[mod] = (T, a16, w)
        use_recomputed = args.recompute_trits
        if args.recompute_trits:
            rt = eval_mse(net, x_tr, y_tr, params=out_params)
            rv = eval_mse(net, x_va, y_va, params=out_params)
            if args.auto_recompute_trits and rv[1] >= final_va[1]:
                use_recomputed = False
                rt, rv = final_tr, final_va
                out_params = learned_params
        else:
            rt, rv = final_tr, final_va

        for mod in ("gate_proj", "up_proj", "down_proj"):
            key = f"blk.{layer}.ffn_{ {'gate_proj':'gate','up_proj':'up','down_proj':'down'}[mod] }.weight"
            write_projection(files, key, out_params[mod][0], out_params[mod][1])
        print(
            f"layer {layer:2d}: val rel {init_va[1]:.4f} -> {final_va[1]:.4f}"
            + (f" (recomputed {rv[1]:.4f}, used={use_recomputed})" if args.recompute_trits else "")
            + f"  {time.time()-tl:.1f}s",
            flush=True,
        )
        del params, out_params, net, x_tr, y_tr, x_va, y_va, x_all, y_all
        torch.cuda.empty_cache()
    shards.close()
    print(f"all done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
