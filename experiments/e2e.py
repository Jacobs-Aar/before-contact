"""End-to-end student: the two cameras' pixels and the object positions -> probability over the objects at every frame.

    PYTHONPATH=experiments python experiments/e2e.py train [objectives...]   # seeds from BC_E2E_SEEDS (default 0)
    PYTHONPATH=experiments python experiments/e2e.py table                   # summary of every saved run

No pose estimator, no keypoints, no hand-written features: one small network (a CNN per frame and camera,
attention pooling around each candidate object, then the same recurrent head as the Part 1 model) trained
jointly from pixels. Two objectives, each run with the same starting weights and data order:
    label     no teacher: cross-entropy with the layout model in the loss (the Part 1 recipe)
    logit_kl  plus KL to the full two-camera pipeline's probabilities (results/teacher/full/tri3d_s0.pt)
    and the other distill.py losses: logit_l2, feat_l2 / feat_ln / feat_cos / feat_l1 (the student's per-object
    state after GRU 1 and into the head, mapped by a learned linear layer to the teacher's two hand states side
    by side, 256 numbers), relation (pairwise object similarity at the head), combinations with '+', and
    kl_only (KL to the teacher alone, no right-answer loss)
Same test as everything else: unseen subjects, hard samples, onset axis (distill.score).
Needs data/cache/e2e_frames.npy and e2e_meta.npz (experiments/e2e_frames.py).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import evalkit as ek
from common import dataset, dev_set
from distill import ALPHA, BETA, GAMMA, TEMP, Taps, atomic_write, feature_distance, masked_mean, n_params, score
from teacher import load
from before_contact import dev, stream

KEY = "tri3d"
OUT = Path("results/e2e")
FRAMES, META = Path("data/cache/e2e_frames.npy"), Path("data/cache/e2e_meta.npz")
SEEDS = tuple(int(s) for s in os.environ.get("BC_E2E_SEEDS", "0").split(","))
EPOCHS, BATCH, LR, WD = int(os.environ.get("BC_E2E_EPOCHS", "30")), 8, 2e-3, 1e-2


def block(i: int, o: int, s: int) -> nn.Module:
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Student(nn.Module):
    """frames uint8 [B, T+2, 2, H, W, 3], uv [B, 2, N, 2] in [-1, 1], omask [B, N] -> logits [B, T, N]."""

    def __init__(self, heads: int = 4, tok: int = 48, hidden: int = 32):
        super().__init__()
        self.cnn = nn.Sequential(block(8, 24, 2), block(24, 32, 2), block(32, 48, 2), block(48, 64, 1))
        D = 64
        self.att_f, self.att_r = nn.Conv2d(D, heads, 1), nn.Linear(3, heads)
        self.tok = nn.Sequential(nn.Linear(heads * D + 2 * D + 2, tok), nn.ReLU())
        self.temporal = stream.StreamModel(2 * tok, hidden, "pool", 0.2, 1, False, 0, "gru", 8)

    def forward(self, frames: torch.Tensor, uv: torch.Tensor, omask: torch.Tensor, aug: torch.Tensor | None = None):
        B, T2, C, Hh, Ww, _ = frames.shape
        T, N = T2 - 2, uv.shape[2]
        x = frames.float() / 255.0
        if aug is not None:                                                   # per-sequence brightness / contrast
            x = (x * aug[:, 0].view(B, 1, 1, 1, 1, 1) + aug[:, 1].view(B, 1, 1, 1, 1, 1)).clamp(0, 1)
        cur, prev = x[:, 2:], x[:, :-2]
        inp = torch.cat([cur - 0.5, cur - prev], -1).permute(0, 1, 2, 5, 3, 4).reshape(B * T * C, 6, Hh, Ww)
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, Hh, device=x.device), torch.linspace(-1, 1, Ww, device=x.device), indexing="ij")
        f = self.cnn(torch.cat([inp, torch.stack([gx, gy]).expand(B * T * C, 2, Hh, Ww)], 1))   # [BTC, D, h, w]
        D, h, w = f.shape[1:]
        gy, gx = torch.meshgrid(torch.linspace(-1, 1, h, device=x.device), torch.linspace(-1, 1, w, device=x.device), indexing="ij")
        rx = gx.view(1, 1, 1, h, w) - uv[..., 0].view(B, C, N, 1, 1)
        ry = gy.view(1, 1, 1, h, w) - uv[..., 1].view(B, C, N, 1, 1)
        rel = torch.stack([rx, ry, (rx ** 2 + ry ** 2).sqrt()], -1)                      # [B, C, N, h, w, 3]
        a = self.att_f(f).view(B, T, C, 1, -1, h * w) + self.att_r(rel).permute(0, 1, 2, 5, 3, 4).reshape(B, 1, C, N, -1, h * w)
        a = a.softmax(-1)                                                                # [B, T, C, N, K, hw]
        fv = f.view(B, T, C, D, h * w)
        pooled = torch.einsum("btcnkp,btcdp->btcnkd", a, fv).flatten(-2)                # [B, T, C, N, K*D]
        grid = uv.view(B, 1, C, N, 1, 2).expand(B, T, C, N, 1, 2).reshape(B * T * C, N, 1, 2)
        local = F.grid_sample(f, grid, align_corners=True).view(B, T, C, D, N).permute(0, 1, 2, 4, 3)
        glob = fv.mean(-1).view(B, T, C, 1, D).expand(B, T, C, N, D)
        uvx = uv.view(B, 1, C, N, 2).expand(B, T, C, N, 2)
        t = self.tok(torch.cat([pooled, local, glob, uvx], -1))                          # [B, T, C, N, tok]
        t = t.permute(0, 1, 3, 2, 4).reshape(B, T, 1, N, -1)                             # cameras side by side
        logits, _ = self.temporal(t, omask)
        return logits


def batches(frames, uv, idx, data, device, aug_gen=None):
    fr = torch.from_numpy(frames[idx]).to(device, non_blocking=True)
    aug = None
    if aug_gen is not None:
        aug = torch.stack([0.8 + 0.4 * torch.rand(len(idx), generator=aug_gen), 0.2 * torch.rand(len(idx), generator=aug_gen) - 0.1], 1).to(device)
    return fr, torch.from_numpy(uv[idx]).to(device), aug


def train(obj: str, seed: int, frames, uv, rows, d, logp, tout, device):
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Student().to(device)
    parts = set(obj.split("+")) - {"label"}
    feats = [p for p in parts if p.startswith("feat_")]
    Ht, Hs = tout["final"].shape[-1], model.temporal.head[1].in_features
    proj = nn.ModuleDict({k: nn.Linear(Hs, Ht) for k in ("gru", "final")}).to(device) if feats else nn.ModuleDict()
    taps = Taps(model.temporal) if (feats or "relation" in parts) else None
    params = list(model.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD)
    steps = EPOCHS * ((d.M + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.15)
    y, length = torch.from_numpy(d.y).long().to(device), torch.from_numpy(d.length).long().to(device)
    om_all, bias = torch.from_numpy(d.omask).to(device), torch.from_numpy(logp).float().to(device)
    tl = tout["logp"]
    T = d.T
    for ep in range(EPOCHS):
        model.train()
        t0, tot = time.time(), 0.0
        perm = torch.randperm(d.M, generator=gen).numpy()
        for i in range(0, d.M, BATCH):
            idx = perm[i:i + BATCH]
            fr, u, aug = batches(frames, uv, rows[idx], None, device, gen)
            om = om_all[idx]
            logits = model(fr, u, om, aug)
            fm = stream.frame_mask(length[idx], T)
            biased = logits + bias[idx].unsqueeze(1).masked_fill(~om.unsqueeze(1), 0)
            tgt = y[idx].unsqueeze(1).expand(-1, T)
            loss = masked_mean(F.cross_entropy(biased.reshape(-1, biased.shape[-1]), tgt.reshape(-1), reduction="none").view(-1, T), fm)
            ti = torch.from_numpy(idx).to(device)
            if "logit_kl" in parts or "kl_only" in parts:
                ls = F.log_softmax(logits / TEMP, -1).masked_fill(~om.unsqueeze(1), 0)
                lt = F.log_softmax(tl[ti].masked_fill(~om.unsqueeze(1), float("-inf")) / TEMP, -1).masked_fill(~om.unsqueeze(1), 0)
                kl = TEMP ** 2 * masked_mean((lt.exp() * (lt - ls)).sum(-1), fm)
                loss = kl if "kl_only" in parts else (1 - ALPHA) * loss + ALPHA * kl
            elif "logit_l2" in parts:
                m = om.unsqueeze(1).float()
                zt = tl[ti].masked_fill(m == 0, 0)
                centre = lambda z: (z.masked_fill(m == 0, 0) - (z.masked_fill(m == 0, 0) * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True)) * m
                loss = (1 - ALPHA) * loss + ALPHA * masked_mean((centre(logits) - centre(zt)).pow(2).sum(-1) / m.sum(-1), fm)
            B, N = om.shape
            if feats:
                wmask = (fm.view(B, 1, T) & om.view(B, N, 1)).unsqueeze(-1)                       # [B, N, T, 1]
                hint = 0.0
                for k in ("gru", "final"):
                    hs = taps.out[k].reshape(B, N, T, -1)
                    ht = tout[k][ti].float()
                    hint = hint + sum(masked_mean(feature_distance(f, proj[k](hs), ht), wmask) for f in feats) / 2
                loss = loss + BETA * hint
            if "relation" in parts:
                gs = F.normalize(taps.out["final"].reshape(B, N, T, -1), dim=-1).permute(0, 2, 1, 3)   # [B, T, N, H]
                gt = F.normalize(tout["final"][ti].float(), dim=-1).permute(0, 2, 1, 3)
                dd = (gs @ gs.transpose(-1, -2) - gt @ gt.transpose(-1, -2)).pow(2)
                pair = (om.unsqueeze(2) & om.unsqueeze(1)).view(B, 1, N, N) & fm.view(B, T, 1, 1)
                loss = loss + GAMMA * masked_mean(dd, pair)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step(); sched.step()
            tot += float(loss.detach()) * len(idx)
        print(f"  {obj} s{seed} epoch {ep + 1}/{EPOCHS} loss {tot / d.M:.3f} ({time.time() - t0:.0f} s)", flush=True)
    if taps is not None:
        taps.remove()
    return model.eval()


@torch.no_grad()
def teacher_outputs(teacher, d, device) -> dict:
    """The teacher on the (unaugmented) training samples: log-probabilities [M, T, N] and its per-object states at
    the two taps, both hands side by side [M, N, T, 2H] (float16)."""
    data = stream.to_device(d, device)
    taps = Taps(teacher)
    out = {"logp": [], "gru": [], "final": []}
    for i in range(0, d.M, 64):
        sl = slice(i, i + 64)
        x = stream.featurize(data["pts"][sl], data["val"][sl], data["obj"][sl], data["osize"][sl], data["omask"][sl], tuple(teacher.hp["groups"]), data["up"][sl])
        logits, _ = teacher(x, data["omask"][sl], data["ocls"][sl])
        B, T, N = logits.shape
        out["logp"].append(F.log_softmax(logits, -1).clamp(min=-30))
        for k in ("gru", "final"):
            h = taps.out[k].reshape(B, -1, N, T, taps.out[k].shape[-1])                      # [B, S, N, T, H]
            out[k].append(h.permute(0, 2, 3, 1, 4).reshape(B, N, T, -1).half())
    taps.remove()
    return {k: torch.cat(v) for k, v in out.items()}


@torch.no_grad()
def predict(model, frames, uv, rows, ds, device) -> np.ndarray:
    out = np.zeros((ds.M, ds.T, stream.MAX_OBJ), np.float32)
    om_all = torch.from_numpy(ds.omask).to(device)
    for i in range(0, ds.M, BATCH):
        idx = np.arange(i, min(i + BATCH, ds.M))
        fr, u, _ = batches(frames, uv, rows[idx], None, device)
        out[idx] = model(fr, u, om_all[idx]).softmax(-1).cpu().numpy()
    return out


def main(objectives: list[str]) -> None:
    device = dev.DEVICE
    OUT.mkdir(parents=True, exist_ok=True)
    ds = dataset(KEY)
    d, _, logp = dev_set(KEY)
    test = ds.subset(ds.split == "test")
    meta = np.load(META)
    assert (meta["key"] == ds.key).all()
    row = {k: i for i, k in enumerate(ds.key)}
    t0 = time.time()
    frames = np.load(FRAMES)                                                  # into memory
    print(f"frames {frames.shape} loaded in {time.time() - t0:.0f} s", flush=True)
    uv = meta["uv"]
    teacher = load(Path("results/teacher/full") / f"{KEY}_s0.pt", device)
    tout = teacher_outputs(teacher, d, device)                                # teacher on the training samples
    ctx = ek.Context("test")
    rows_d, rows_t = np.array([row[k] for k in d.key]), np.array([row[k] for k in test.key])
    for s in SEEDS:
        for obj in objectives:
            path = OUT / f"{obj.replace('+', '_')}_s{s}.json"
            if path.exists():
                continue
            t1 = time.time()
            m = train(obj, s, frames, uv, rows_d, d, logp, tout, device)
            p = predict(m, frames, uv, rows_t, test, device)
            r = score(p[None], KEY, ctx)
            res = {"objective": obj, "seed": s, "params": n_params(m), "epochs": EPOCHS, "minutes": round((time.time() - t1) / 60, 1),
                   **r, "hard_mean": round(float(np.mean(r["hard"])), 4)}
            torch.save({"state": {k: v.cpu() for k, v in m.state_dict().items()}, "objective": obj, "seed": s}, OUT / f"{obj.replace('+', '_')}_s{s}.pt")
            np.savez_compressed(OUT / f"probs_{obj.replace('+', '_')}_s{s}.npz", test=p)
            atomic_write(path, json.dumps(res))
            print(f"[{res['minutes']} min] {obj} s{s}: hard mean {100 * res['hard_mean']:.1f}, curve " + " ".join(f"{100 * x:.0f}" for x in r["hard"]), flush=True)


def table() -> None:
    runs = [json.loads(p.read_text()) for p in sorted(OUT.glob("*_s*.json"))]
    t = json.loads(Path("results/distill/tri3d/teacher.json").read_text())
    print(f"teacher (pose pipeline + {t['params']:,}-parameter model): hard mean {100 * np.mean(t['hard']):.1f}")
    for obj in dict.fromkeys(r["objective"] for r in runs):
        rs = [r for r in runs if r["objective"] == obj]
        if rs:
            v = 100 * np.array([r["hard_mean"] for r in rs])
            print(f"{obj:9s} {rs[0]['params']:,} params, {len(rs)} runs: mean {v.mean():.1f} sd {v.std():.1f} runs {np.round(v, 1)}")


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table()
    else:
        main(sys.argv[2:] or ["label", "logit_kl"])
