"""Training and evaluation of one configuration."""
from __future__ import annotations

import csv
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import baselines
from .data import ReachDataset, collate, horizon_frames, sample_frames, split_records, usable_records
from .models import build_model
from .preprocess import load_records


def run_name(cfg: dict) -> str:
    m, s = cfg["model"], cfg["sample"]
    return (f"{m['modality']}_{m['kp_dim']}d_{m['temporal']}_k{s['num_frames']:02d}"
            f"_h{s['horizon_ms']:03d}_s{cfg['train']['seed']}")


def load_splits(cfg: dict) -> dict[str, list[dict]]:
    records = load_records(cfg["data"]["processed_dir"], [str(s) for s in cfg["data"]["serials"]])
    return split_records(usable_records(records, cfg), cfg["split"]["protocol"])


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, loader: DataLoader, device: str) -> dict:
    """Top-1 accuracy over candidates, plus per-sample outcomes for bootstrapping."""
    model.eval()
    correct, seen, n_cand, loss = [], [], [], 0.0
    for batch in loader:
        batch = _to(batch, device)
        logits = model(batch)
        loss += F.cross_entropy(logits, batch["label"], reduction="sum").item()
        correct += (logits.argmax(1) == batch["label"]).float().tolist()
        seen += batch["hand_seen"].tolist()
        n_cand += batch["mask"].sum(1).tolist()
    correct, seen, n_cand = np.array(correct), np.array(seen, bool), np.array(n_cand)
    return {
        "acc": float(correct.mean()),
        "loss": loss / len(correct),
        "n": len(correct),
        "chance": float(np.mean(1.0 / n_cand)),
        "acc_hand_seen": float(correct[seen].mean()) if seen.any() else None,
        "frac_hand_seen": float(seen.mean()),
        "correct": correct.astype(int).tolist(),
    }


def train_one(cfg: dict, splits: dict[str, list[dict]] | None = None, verbose: bool = True) -> dict:
    """Train one model, select the epoch by validation accuracy, report test accuracy at that epoch."""
    out_dir = Path(cfg["out_dir"]) / run_name(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["train"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = cfg["device"] if torch.cuda.is_available() else "cpu"

    splits = splits or load_splits(cfg)
    for name, recs in splits.items():
        if not recs:
            raise RuntimeError(f"split '{name}' is empty under protocol '{cfg['split']['protocol']}'; "
                               "are all subjects downloaded and preprocessed?")
    sets = {name: ReachDataset(recs, cfg, train=name == "train") for name, recs in splits.items()}
    bs = cfg["train"]["batch_size"]
    gen = torch.Generator().manual_seed(seed)
    loaders = {
        "train": DataLoader(sets["train"], bs, shuffle=True, collate_fn=collate, generator=gen),
        "val": DataLoader(sets["val"], 256, collate_fn=collate),
        "test": DataLoader(sets["test"], 256, collate_fn=collate),
    }

    model = build_model(cfg).to(device)
    epochs = cfg["train"]["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["train"]["lr"], total_steps=epochs * len(loaders["train"]))

    best, log, start = None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loaders["train"]:
            batch = _to(batch, device)
            loss = F.cross_entropy(model(batch), batch["label"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(batch["label"])
            count += len(batch["label"])
        val = evaluate(model, loaders["val"], device)
        log.append({"epoch": epoch, "train_loss": total / count, "val_loss": val["loss"], "val_acc": val["acc"]})
        if best is None or (val["acc"], -val["loss"]) > (best["val"]["acc"], -best["val"]["loss"]):
            best = {"epoch": epoch, "val": val, "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}  train loss {total / count:.3f}  val loss {val['loss']:.3f}  val acc {val['acc']:.3f}")

    model.load_state_dict(best["state"])
    test = evaluate(model, loaders["test"], device)
    metrics = {
        "name": run_name(cfg),
        "modality": cfg["model"]["modality"],
        "kp_dim": cfg["model"]["kp_dim"],
        "temporal": cfg["model"]["temporal"],
        "num_frames": cfg["sample"]["num_frames"],
        "horizon_ms": cfg["sample"]["horizon_ms"],
        "seed": seed,
        "best_epoch": best["epoch"],
        "params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(time.time() - start, 1),
        "n_train": len(sets["train"]),
        "val": best["val"],
        "test": test,
    }
    torch.save(best["state"], out_dir / "model.pt")
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f)
    with open(out_dir / "log.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log[0]))
        w.writeheader()
        w.writerows(log)
    with open(out_dir / "metrics.json", "w") as f:
        json.dump(metrics, f)
    if verbose:
        print(f"  -> {metrics['name']}: test acc {test['acc']:.3f} (chance {test['chance']:.3f}, "
              f"n={test['n']}), best epoch {best['epoch']}, {metrics['train_seconds']}s")
    return metrics


def run_baselines(cfg: dict, records: list[dict], split: str = "test") -> list[dict]:
    """Evaluate every training-free baseline on one split for the configured K and horizon."""
    s = cfg["sample"]
    hf = horizon_frames(s["horizon_ms"])
    rows = []
    for kind in baselines.BASELINES:
        for dim in (2, 3):
            if kind in ("chance", "nearest_surface") and dim == 2:
                continue
            probs = []
            for rec in records:
                frames = sample_frames(rec["contact"] - hf, s["window_frames"], s["num_frames"])
                probs.append(baselines.predict(rec, frames, kind, dim, hf)[rec["target"]])
            name = kind if kind in ("chance", "nearest_surface") else f"{kind}_{dim}d"
            rows.append({"name": name, "split": split, "num_frames": s["num_frames"], "horizon_ms": s["horizon_ms"],
                         "acc": float(np.mean(probs)), "n": len(probs), "correct": [float(p) for p in probs]})
    return rows
