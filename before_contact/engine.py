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
from .data import (ReachDataset, attach_pose, collate, cutoff_frame, sample_frames, split_records, usable_records)
from .models import build_model
from .preprocess import load_records

EVAL_SPLITS = ("val", "test_seen", "test")


def run_name(cfg: dict) -> str:
    m = cfg["model"]
    hand = f"{m['hand_dim']}d" if "hand" in m["modality"] else ""
    return f"{m['modality']}{hand}_{m['temporal']}_k{cfg['sample']['num_frames']:02d}_s{cfg['train']['seed']}"


def load_splits(cfg: dict) -> dict[str, list[dict]]:
    records = load_records(cfg["data"]["processed_dir"], [str(s) for s in cfg["data"]["serials"]])
    records = usable_records(attach_pose(records, cfg["data"]["pose_dir"]), cfg)
    return split_records(records, cfg["split"])


def describe(splits: dict[str, list[dict]]) -> str:
    return ", ".join(f"{k} {len(v)}" for k, v in splits.items())


def _to(batch: dict, device: str) -> dict:
    return {k: v.to(device) for k, v in batch.items()}


@torch.no_grad()
def evaluate(model: torch.nn.Module, records: list[dict], cfg: dict, progress: float, device: str) -> dict:
    """Top-1 accuracy over candidates with every recording cut off at the same reach completion."""
    model.eval()
    loader = DataLoader(ReachDataset(records, cfg, progress=progress), 256, collate_fn=collate)
    correct, loss = [], 0.0
    for batch in loader:
        batch = _to(batch, device)
        logits = model(batch)
        loss += F.cross_entropy(logits, batch["label"], reduction="sum").item()
        correct += (logits.argmax(1) == batch["label"]).int().tolist()
    return {"acc": float(np.mean(correct)), "loss": loss / len(correct), "correct": correct}


def evaluate_curve(model: torch.nn.Module, records: list[dict], cfg: dict, device: str) -> dict:
    """Accuracy at every reach completion in eval.progress, overall and per camera."""
    serials = sorted({r["serial"] for r in records})
    out = {"n": len(records), "chance": float(np.mean([1 / len(r["ycb_ids"]) for r in records])),
           "progress": list(cfg["eval"]["progress"]), "acc": [], "correct": [], "by_camera": {s: [] for s in serials}}
    for q in cfg["eval"]["progress"]:
        res = evaluate(model, records, cfg, q, device)
        out["acc"].append(res["acc"])
        out["correct"].append(res["correct"])
        for s in serials:
            out["by_camera"][s].append(float(np.mean([c for c, r in zip(res["correct"], records) if r["serial"] == s])))
    return out


def train_one(cfg: dict, splits: dict[str, list[dict]] | None = None, verbose: bool = True) -> dict:
    """Train one model on random cutoffs, pick the epoch on validation, then test at every reach completion."""
    out_dir = Path(cfg["out_dir"]) / run_name(cfg)
    out_dir.mkdir(parents=True, exist_ok=True)
    seed = cfg["train"]["seed"]
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = cfg["device"] if torch.cuda.is_available() else "cpu"

    splits = splits or load_splits(cfg)
    for name in ("train", "val"):
        if not splits[name]:
            raise RuntimeError(f"split '{name}' is empty under protocol '{cfg['split']['protocol']}'; "
                               "are all subjects downloaded and preprocessed?")
    train_set = ReachDataset(splits["train"], cfg, progress=None, mirror=cfg["train"]["mirror"], augment=True)
    loader = DataLoader(train_set, cfg["train"]["batch_size"], shuffle=True, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed))

    model = build_model(cfg).to(device)
    epochs = cfg["train"]["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"], weight_decay=cfg["train"]["weight_decay"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, cfg["train"]["lr"], total_steps=epochs * len(loader))

    best, log, start = None, [], time.time()
    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for batch in loader:
            batch = _to(batch, device)
            loss = F.cross_entropy(model(batch), batch["label"])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item() * len(batch["label"])
            count += len(batch["label"])
        val = [evaluate(model, splits["val"], cfg, q, device) for q in cfg["eval"]["select_on"]]
        val_acc, val_loss = float(np.mean([v["acc"] for v in val])), float(np.mean([v["loss"] for v in val]))
        log.append({"epoch": epoch, "train_loss": total / count, "val_loss": val_loss, "val_acc": val_acc})
        if best is None or (val_acc, -val_loss) > (best["val_acc"], -best["val_loss"]):
            best = {"epoch": epoch, "val_acc": val_acc, "val_loss": val_loss,
                    "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(f"  epoch {epoch:3d}  train loss {total / count:.3f}  val loss {val_loss:.3f}  val acc {val_acc:.3f}")

    model.load_state_dict(best["state"])
    metrics = {
        "name": run_name(cfg),
        "modality": cfg["model"]["modality"],
        "hand_dim": cfg["model"]["hand_dim"],
        "temporal": cfg["model"]["temporal"],
        "num_frames": cfg["sample"]["num_frames"],
        "seed": seed,
        "best_epoch": best["epoch"],
        "params": sum(p.numel() for p in model.parameters()),
        "train_seconds": round(time.time() - start, 1),
        "n_train": len(train_set),
    }
    for name in EVAL_SPLITS:
        if splits[name]:
            metrics[name] = evaluate_curve(model, splits[name], cfg, device)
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
        print("  -> " + summary_line(metrics))
    return metrics


def summary_line(metrics: dict) -> str:
    parts = [metrics["name"]]
    for name in ("test_seen", "test"):
        if name in metrics:
            m = metrics[name]
            parts.append(f"{name} " + " ".join(f"{100 * a:.0f}" for a in m["acc"]))
    return "  |  ".join(parts) + f"  ({metrics['train_seconds']}s)"


def run_baselines(cfg: dict, splits: dict[str, list[dict]]) -> list[dict]:
    """Every training-free baseline, on every evaluation split, frame budget and reach completion."""
    rows = []
    for split in EVAL_SPLITS:
        records = splits[split]
        if not records:
            continue
        for k in cfg["sweep"]["num_frames"]:
            for kind in baselines.BASELINES:
                acc, correct = [], []
                for q in cfg["eval"]["progress"]:
                    p = [baselines.predict(r, sample_frames(r["start"], cutoff_frame(r["start"], r["contact"], q), k), kind)[r["target"]]
                         for r in records]
                    acc.append(float(np.mean(p)))
                    correct.append([round(float(x), 4) for x in p])
                rows.append({"name": kind, "split": split, "num_frames": k, "n": len(records),
                             "progress": list(cfg["eval"]["progress"]), "acc": acc, "correct": correct})
    return rows


def timing_table(cfg: dict, records: list[dict]) -> list[dict]:
    """What each reach completion means in real time, for reporting."""
    rows = []
    for q in cfg["eval"]["progress"]:
        t = np.array([cutoff_frame(r["start"], r["contact"], q) for r in records])
        c = np.array([r["contact"] for r in records])
        rows.append({"progress": q, "ms_before_contact_median": float(np.median(c - t) * 1000 / 30),
                     "hand_annotated": float(np.mean([r["hand_valid"][ti] for r, ti in zip(records, t)])),
                     "observed_frames_median": float(np.median(t - np.array([r["start"] for r in records]) + 1))})
    return rows
