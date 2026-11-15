"""Frame budget on the test subjects: one model per input trained with mixed frame rates, tested at each rate.

Writes notes/results/<generation>/frame_rate.md. The configuration (mixed-rate training) was
fixed on the development folds (experiments/g12_framerate.py).
"""
import sys
from pathlib import Path
import numpy as np
from common import dataset, dev, dev_set
from final import layout_test_groups
from before_contact import stream
from before_contact.stream import PROGRESS

gen = sys.argv[1]
STRIDES = (1, 2, 4, 8, 16)
G = ("dyn", "rel", "shape")
lines = ["# Frame budget (unseen subjects)", "",
         "The model is shown every s-th frame and holds its last observation in between. Models are trained once, "
         "with the rate varied per sample (every 1st, 2nd, 4th or 8th frame), and tested at each rate. "
         "The median reach is 28 frames, so by half-reach a camera at 30 / 15 / 7.5 / 3.75 / 1.9 frames per second "
         "has delivered about 14 / 7 / 3-4 / 2 / 1 frames. Top-1 accuracy (%), mean of 3 seeds.", ""]
for name, title in (("wb2d", "One RGB camera, estimated 2D keypoints"), ("tri3d", "Two RGB cameras, triangulated 3D keypoints")):
    ds = dataset(name)
    d, _, logp = dev_set(name)
    t = ds.subset(ds.split == "test")
    g = layout_test_groups(name)["test"]
    models = [stream.train_model(d, dict(groups=G, bias_weight=1.0, aux_side=0.5, strides=(1, 2, 4, 8)), s, device=dev.DEVICE, bias=logp) for s in (0, 1, 2)]
    full = [stream.train_model(d, dict(groups=G, bias_weight=1.0, aux_side=0.5), s, device=dev.DEVICE, bias=logp) for s in (0, 1, 2)]
    lines += [f"## {title}", "", "| frames per second | training | samples | " + " | ".join(f"{100 * q:.0f}%" for q in PROGRESS) + " |", "|---|---|---|" + "---|" * len(PROGRESS)]
    for label, ms, strides in (("mixed rates", models, STRIDES), ("30 fps only", full, (1, 2, 4))):
        for s in strides:
            c = np.mean([stream.correct_at_progress(stream.predict(m, t, device=dev.DEVICE, stride=s), t) for m in ms], 0)
            for key, mask in (("hard", ~g), ("all", np.ones(t.M, bool))):
                lines.append(f"| {30 / s:g} | {label} | {key} ({int(mask.sum())}) | " + " | ".join(f"{100 * v:.1f}" for v in c[mask].mean(0)) + " |")
            print(f"{name} {label:12s} {30 / s:5.2f} fps hard " + " ".join(f"{100 * v:5.1f}" for v in c[~g].mean(0)), flush=True)
    lines.append("")
out = Path("notes/results") / gen
out.mkdir(parents=True, exist_ok=True)
(out / "frame_rate.md").write_text("\n".join(lines))
print("written", out / "frame_rate.md")
