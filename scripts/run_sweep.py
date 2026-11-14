#!/usr/bin/env python
"""Run the experiment grid: input modality x frame budget x seed, plus the baselines.

Each model is trained once on random cutoffs and then tested at every reach
completion in eval.progress, so one run yields a whole accuracy curve.
Finished runs are skipped, so the sweep can be interrupted and restarted.

    python scripts/run_sweep.py
    python scripts/run_sweep.py sweep.modalities='[arm]' sweep.seeds='[0]'       # a smaller grid
    python scripts/run_sweep.py model.temporal=transformer out_dir=runs/tf results_dir=results/tf

Afterwards: python scripts/summarize.py
"""
import itertools
import json
import sys
from pathlib import Path

from before_contact.config import load_config, with_overrides
from before_contact.engine import (describe, load_splits, run_baselines, run_name, summary_line, timing_table,
                                   train_one)


def main() -> None:
    cfg = load_config(sys.argv[1:])
    sw = cfg["sweep"]
    splits = load_splits(cfg)
    print("recordings: " + describe(splits))

    results_dir = Path(cfg["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "baselines.json", "w") as f:
        json.dump(run_baselines(cfg, splits), f)
    with open(results_dir / "timing.json", "w") as f:
        json.dump(timing_table(cfg, splits["val"] + splits["test_seen"] + splits["test"]), f)

    grid = list(itertools.product(sw["modalities"], sw["num_frames"], sw["seeds"]))
    for i, (modality, k, seed) in enumerate(grid, 1):
        run = with_overrides(cfg, **{"model.modality": modality, "sample.num_frames": k, "train.seed": seed})
        if (Path(run["out_dir"]) / run_name(run) / "metrics.json").exists():
            continue
        metrics = train_one(run, splits, verbose=False)
        print(f"[{i}/{len(grid)}] {summary_line(metrics)}", flush=True)
    print(f"sweep complete; run: python scripts/summarize.py out_dir={cfg['out_dir']} results_dir={cfg['results_dir']}")


if __name__ == "__main__":
    main()
