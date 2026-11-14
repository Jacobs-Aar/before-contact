#!/usr/bin/env python
"""Run the full experiment grid: modality x frame budget x horizon x seed, plus baselines.

Finished runs are skipped, so the sweep can be interrupted and restarted.

    python scripts/run_sweep.py
    python scripts/run_sweep.py sweep.modalities='[kp]' sweep.seeds='[0]'     # a smaller grid
    python scripts/run_sweep.py model.kp_dim=3 out_dir=runs/kp3d results_dir=results/kp3d

Afterwards: python scripts/summarize.py
"""
import itertools
import json
import sys
from pathlib import Path

from before_contact.config import load_config, with_overrides
from before_contact.engine import load_splits, run_baselines, run_name, train_one


def main() -> None:
    cfg = load_config(sys.argv[1:])
    sw = cfg["sweep"]
    splits = load_splits(cfg)
    print("sequences: " + ", ".join(f"{k} {len(v)}" for k, v in splits.items()))

    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, h in itertools.product(sw["num_frames"], sw["horizons_ms"]):
        rows += run_baselines(with_overrides(cfg, **{"sample.num_frames": k, "sample.horizon_ms": h}), splits["test"])
    with open(results_dir / "baselines.json", "w") as f:
        json.dump(rows, f)

    grid = list(itertools.product(sw["modalities"], sw["num_frames"], sw["horizons_ms"], sw["seeds"]))
    for i, (modality, k, h, seed) in enumerate(grid, 1):
        run = with_overrides(cfg, **{"model.modality": modality, "sample.num_frames": k,
                                     "sample.horizon_ms": h, "train.seed": seed})
        if (Path(run["out_dir"]) / run_name(run) / "metrics.json").exists():
            continue
        m = train_one(run, splits, verbose=False)
        print(f"[{i}/{len(grid)}] {m['name']}: test acc {m['test']['acc']:.3f}  ({m['train_seconds']}s)", flush=True)
    print(f"sweep complete; run: python scripts/summarize.py out_dir={cfg['out_dir']} results_dir={cfg['results_dir']}")


if __name__ == "__main__":
    main()
