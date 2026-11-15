"""Frame budget on the test subjects for the final configuration.

    PYTHONPATH=experiments python experiments/final_framerate.py <generation> [within]

One model per input is trained with the frame rate varied per sample (every 1st, 2nd, 4th or 8th
frame) and tested at each rate; between observed frames the model holds its last observation.
Mixed-rate training was chosen on the development folds (experiments/g12_framerate.py).
Writes results/<generation>/frame_rate.{json,md}.
"""
import json
import sys
from pathlib import Path

import numpy as np

import evalkit as ek
from common import dataset, dev, dev_set
from before_contact import stream
from before_contact.stream import PROGRESS

gen, within = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "")
SEEDS, STRIDES = (0, 1, 2, 3, 4), (1, 2, 4, 8, 16)
HP = dict(groups=("dyn", "rel", "shape"), aux_side=0.5, resample=1.0, resample_within=within, strides=(1, 2, 4, 8))
ctx = ek.Context("test")
out = {}
lines = ["# Frame budget (unseen subjects)", "",
         "The model is shown every s-th frame and holds its last observation in between. One model per input, trained with the rate varied "
         f"per sample and tested at each rate. Top-1 accuracy (%), mean of {len(SEEDS)} seeds, onset axis, bias remedy: resampled distractors.", ""]
for name, level, title in (("wb2d", "cam", "One RGB camera, estimated 2D keypoints"), ("tri3d", "rec", "Two RGB cameras, triangulated 3D keypoints")):
    d, _, _ = dev_set(name)
    ds, g, on, _ = ctx.view(level)
    models = [stream.train_model(d, HP, s, device=dev.DEVICE) for s in SEEDS]
    cut = ek.cut_onset(ds.length, on)
    out[name] = {}
    lines += [f"## {title}", "", "| frames per second | samples | " + " | ".join(f"{100 * q:.0f}%" for q in PROGRESS) + " |", "|---|---|" + "---|" * len(PROGRESS)]
    for s in STRIDES:
        c = ek.credit(np.stack([stream.predict(m, ds, device=dev.DEVICE, stride=s) for m in models]), ds, cut).mean(0)
        out[name][str(s)] = {"hard": c[~g].mean(0).tolist(), "predictable": c[g].mean(0).tolist(), "all": c.mean(0).tolist()}
        for key, mask in (("hard", ~g), ("all", np.ones(ds.M, bool))):
            lines.append(f"| {30 / s:g} | {key} ({int(mask.sum())}) | " + " | ".join(f"{100 * v:.1f}" for v in c[mask].mean(0)) + " |")
        print(f"{name} {30 / s:5.2f} fps hard " + " ".join(f"{100 * v:5.1f}" for v in c[~g].mean(0)), flush=True)
    lines.append("")
p = Path("results") / gen
(p / "frame_rate.json").write_text(json.dumps(out, indent=1))
(p / "frame_rate.md").write_text("\n".join(lines))
