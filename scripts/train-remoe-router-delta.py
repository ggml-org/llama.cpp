"""Train a low-rank ReMoE router delta from captured ffn_gate_inp inputs.

Reads the capture produced by tmp/b3-capture-router.cpp (router input x, base
logits, base gating probabilities, base top-k ids per layer) and learns, per MoE
layer, A [rank, n_embd] and B [n_expert, rank] so that

    logits' = logits + x A^T B^T

minimizes  anchor_weight * KL(normalize(base) || normalize(gated(logits')))
           + balance_weight * n_expert * sum(f_i q_i)
           + l1_weight * mean(sum(relu(logits')))

The anchor keeps the router output close to the base model (both sides
normalized, so it is a true KL for sigmoid or softmax gating). The ReMoE terms
(relu then L1-normalize) push probability mass onto fewer, reusable experts,
and the Switch-style balance term prevents collapse onto a handful of them.
Writes the factors for tmp/b3-write-delta.cpp:

    "B2AB0001", u32 n_layer, u32 rank, per layer A [rank*n_embd], B [n_expert*rank]

Usage: python b3-train-remoe.py --capture base.bin --out deltas.bin
       [--rank 8] [--steps 300] [--lr 0.01] [--anchor 1.0] [--balance 0.5] [--l1 0.01]
"""
import argparse
import struct

import numpy as np
import torch


def read_capture(path):
    with open(path, 'rb') as f:
        data = f.read()
    if data[:8] != b'B2RCAP01':
        raise SystemExit('bad capture magic')
    version, n_layer, n_expert, n_embd, n_used = struct.unpack_from('<5I', data, 8)
    (n_tokens,) = struct.unpack_from('<Q', data, 28)
    if version != 2:
        raise SystemExit('unsupported capture version')
    offset = 36
    layers = []
    for il in range(n_layer):
        (present,) = struct.unpack_from('<I', data, offset)
        offset += 4
        if not present:
            layers.append({'x': np.zeros((0, n_embd), np.float32), 'logits': np.zeros((0, n_expert), np.float32),
                           'probs': np.zeros((0, n_expert), np.float32), 'ids': np.zeros((0, n_used), np.int32)})
            continue

        def take(count, dtype):
            nonlocal offset
            arr = np.frombuffer(data, dtype=dtype, count=count, offset=offset).copy()
            offset += count * np.dtype(dtype).itemsize
            return arr
        x = take(n_tokens * n_embd, np.float32).reshape(n_tokens, n_embd)
        logits = take(n_tokens * n_expert, np.float32).reshape(n_tokens, n_expert)
        probs = take(n_tokens * n_expert, np.float32).reshape(n_tokens, n_expert)
        ids = take(n_tokens * n_used, np.int32).reshape(n_tokens, n_used)
        layers.append({'x': x, 'logits': logits, 'probs': probs, 'ids': ids})
    return {'n_layer': n_layer, 'n_expert': n_expert, 'n_embd': n_embd,
            'n_expert_used': n_used, 'n_tokens': n_tokens, 'layers': layers}


def routing_stats(ids, n_expert, n_used):
    """Mirror of moe_routing_stats_from_ids in common/moe-routing.h."""
    ids = np.asarray(ids, dtype=np.int64).reshape(-1, n_used)
    counts = np.bincount(ids.reshape(-1), minlength=n_expert).astype(np.float64)
    selections = int(counts.sum())
    seen = np.zeros(n_expert, dtype=bool)
    reused = 0
    for row in ids:
        for expert in row:
            if seen[expert]:
                reused += 1
            seen[expert] = True
    mean = counts.mean()
    return {
        'reuse_ratio': reused / selections if selections else 0.0,
        'load_cv': float(counts.std() / mean) if mean > 0 else 0.0,
        'max_share': float(counts.max() / selections) if selections else 0.0,
        'active_experts': int((counts > 0).sum()),
    }


def normalize(values, eps=1e-12):
    return values / values.sum(dim=-1, keepdim=True).clamp_min(eps)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--capture', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--rank', type=int, default=8)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--anchor', type=float, default=1.0)
    parser.add_argument('--balance', type=float, default=0.5)
    parser.add_argument('--l1', type=float, default=0.01)
    parser.add_argument('--seed', type=int, default=1234)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    capture = read_capture(args.capture)
    n_expert, n_embd, n_used = capture['n_expert'], capture['n_embd'], capture['n_expert_used']
    sample = next(layer['probs'] for layer in capture['layers'] if layer['probs'].size)
    kind = 'softmax' if abs(float(sample.sum(axis=1).mean()) - 1.0) < 1e-3 else 'sigmoid'
    print(f"capture: tokens={capture['n_tokens']} layers={capture['n_layer']} experts={n_expert} "
          f"embd={n_embd} used={n_used} gating={kind}")

    factors = []
    for index, layer in enumerate(capture['layers']):
        if layer['ids'].size == 0:
            factors.append((torch.zeros(0), torch.zeros(0)))
            continue
        x = torch.from_numpy(layer['x'])
        logits = torch.from_numpy(layer['logits'])
        base = torch.from_numpy(layer['probs'])
        base_dist = normalize(base)
        # start from the identity: B = 0 makes the delta exactly zero
        a = (torch.randn(args.rank, n_embd) / n_embd ** 0.5) * 0.01
        b = torch.zeros(n_expert, args.rank)
        a.requires_grad_(True)
        b.requires_grad_(True)
        optimizer = torch.optim.Adam([a, b], lr=args.lr)
        before = routing_stats(layer['ids'], n_expert, n_used)
        for step in range(args.steps):
            optimizer.zero_grad()
            corrected = logits + (x @ a.T) @ b.T
            q_dist = normalize(torch.sigmoid(corrected) if kind == 'sigmoid' else torch.softmax(corrected, dim=-1))
            anchor = torch.sum(base_dist * (torch.log(base_dist.clamp_min(1e-12)) - torch.log(q_dist.clamp_min(1e-12))), dim=-1).mean()
            relu = torch.relu(corrected)
            total = relu.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            remoe = relu / total
            topk = torch.topk(remoe, n_used, dim=-1).indices
            counts = torch.zeros(n_expert)
            counts.scatter_add_(0, topk.reshape(-1), torch.ones(topk.numel()))
            f = counts / topk.shape[0]
            q_mean = remoe.mean(dim=0)
            balance = n_expert * torch.sum(f * q_mean)
            l1 = total.mean()
            loss = args.anchor * anchor + args.balance * balance + args.l1 * l1
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            corrected = logits + (x @ a.T) @ b.T
            q_dist = normalize(torch.sigmoid(corrected) if kind == 'sigmoid' else torch.softmax(corrected, dim=-1))
            kl = torch.sum(base_dist * (torch.log(base_dist.clamp_min(1e-12)) - torch.log(q_dist.clamp_min(1e-12))), dim=-1).mean()
            # ReMoE proxy (relu + L1 normalize) and the runtime gating, both top-k
            relu = torch.relu(corrected)
            remoe = relu / relu.sum(dim=-1, keepdim=True).clamp_min(1e-12)
            remoe_stats = routing_stats(torch.topk(remoe, n_used, dim=-1).indices.numpy().astype(np.int32), n_expert, n_used)
            runtime_stats = routing_stats(torch.topk(q_dist, n_used, dim=-1).indices.numpy().astype(np.int32), n_expert, n_used)
        print(f"layer {index:2d}: KL={float(kl):.6f} | runtime load_cv {before['load_cv']:.4f}->{runtime_stats['load_cv']:.4f} "
              f"max_share {before['max_share']:.4f}->{runtime_stats['max_share']:.4f} active {before['active_experts']}->{runtime_stats['active_experts']} "
              f"| ReMoE load_cv={remoe_stats['load_cv']:.4f} active={remoe_stats['active_experts']}")
        factors.append((a.detach(), b.detach()))

    with open(args.out, 'wb') as out:
        out.write(b'B2AB0001')
        out.write(struct.pack('<II', capture['n_layer'], args.rank))
        for a, b in factors:
            if a.numel() == 0:
                out.write(np.zeros(args.rank * n_embd, dtype=np.float32).tobytes())
                out.write(np.zeros(n_expert * args.rank, dtype=np.float32).tobytes())
            else:
                out.write(a.to(torch.float32).contiguous().numpy().tobytes())
                out.write(b.to(torch.float32).contiguous().numpy().tobytes())
    print(f"wrote {args.out}: layers={capture['n_layer']} rank={args.rank}")


if __name__ == '__main__':
    main()
