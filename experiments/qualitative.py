"""Qualitative examples: frames with the estimated keypoints and the model's belief over the candidates.

    PYTHONPATH=experiments python experiments/qualitative.py <generation> [--clips N]

For a fixed, rule-based selection of test recordings (unseen subjects) it writes

    docs/figures/qualitative/storyboard_<tag>_<subject>_<sequence>.{png,pdf}
        six frames (0 / 20 / 40 / 60 / 80% of the reach from motion onset, then contact, which the
        model never sees) with the keypoints and candidates drawn in, and under every frame the
        probability each model gives every candidate
    docs/figures/qualitative/clip_<tag>_<subject>_<sequence>.mp4       (with --clips)
        the same as a video, one output frame per camera frame
    docs/figures/qualitative/index.md
        what each file shows and why it was selected

Selection uses the saved predictions only to sort examples into "read early", "read late" and
"missed"; nothing is tuned on them.
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

import evalkit as ek
from common import cfg, recs
from before_contact import dexycb, stream

OUT = Path("docs/figures/qualitative")
OBJ_COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#6250d6"]
INK, MUTED, SURFACE = "#0b0b0b", "#6b6a66", "#ffffff"
MODELS = (("two_tri_2d", "two RGB cameras"), ("rgbd_all", "one RGB-D camera"), ("rgb_2d_lift", "one RGB camera"))
LETTERS = "ABCDE"
ARM = [(0, 1), (1, 2)]                       # shoulder-elbow-wrist inside one side's 24 points
FINGERS = [[3, 4, 5, 6, 7], [3, 8, 9, 10, 11], [3, 12, 13, 14, 15], [3, 16, 17, 18, 19], [3, 20, 21, 22, 23]]


def object_name(ycb_id: int) -> str:
    return dexycb.YCB_CLASSES[int(ycb_id)].split("_", 1)[1].replace("_", " ")


class Example:
    """One test recording seen from one camera, with every model's seed-averaged per-frame probabilities."""

    def __init__(self, ctx: ek.Context, probs: dict, i: int, rec: dict):
        self.rec, self.i = rec, i
        ds = ctx.cam
        self.length, self.onset, self.y = int(ds.length[i]), int(ctx.on_cam[i]), int(ds.y[i])
        self.n = int(ds.omask[i].sum())
        self.hard = not bool(ctx.g_cam[i])
        j = int(np.flatnonzero(ctx.rec_rec == ctx.rec_cam[i])[0])
        self.p = {k: (v[j] if lvl == "rec" else v[i]) for k, (v, lvl) in probs.items()}
        pts, val = stream.wb_points(rec)
        self.pts, self.val = pts, stream.clean_identity(pts, val)
        self.names = [object_name(c) for c in rec["ycb_ids"]]

    def frame_at(self, q: float) -> int:
        return min(self.onset + int(np.floor(q * (self.length - self.onset))), self.length - 1)

    def image(self, t: int) -> Image.Image:
        r = self.rec
        return Image.open(dexycb.color_path(cfg["data"]["root"], r["subject"], r["sequence"], r["serial"], r["start"] + t)).convert("RGB")


def draw_scene(ax, ex: Example, t: int, observed: bool = True) -> None:
    ax.imshow(ex.image(t))
    r = ex.rec
    for n, box in enumerate(r["obj_box"][r["start"] + min(t, ex.length - 1)][: ex.n]):
        x0, y0, x1, y1 = box
        c = OBJ_COLORS[n]
        ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, edgecolor=c, linewidth=1.6))
        ax.text(x0 + 2, y0 - 4, LETTERS[n], color="white", fontsize=7, fontweight="bold", va="bottom",
                bbox=dict(boxstyle="round,pad=0.15", facecolor=c, edgecolor="none"))
    if observed and t < len(ex.pts):
        for side in (0, 1):
            p, v = ex.pts[t, side], ex.val[t, side]
            for chain in [[0, 1, 2]] + FINGERS:
                for a, b in zip(chain[:-1], chain[1:]):
                    if v[a] and v[b]:
                        ax.plot([p[a, 0], p[b, 0]], [p[a, 1], p[b, 1]], color="white", linewidth=1.1, alpha=0.95, solid_capstyle="round")
            ax.scatter(p[v, 0], p[v, 1], s=5, color="white", edgecolors=INK, linewidths=0.3, zorder=3)
    ax.set_xlim(0, dexycb.IMG_W); ax.set_ylim(dexycb.IMG_H, 0); ax.axis("off")


def draw_bars(ax, ex: Example, t: int | None, labels: bool) -> None:
    """Probability of each candidate for each model at frame t (None = empty panel for the unseen contact frame)."""
    ax.set_xlim(0, 1); ax.set_ylim(-0.6, ex.n - 0.4); ax.invert_yaxis()
    for sp in ax.spines.values():
        sp.set_visible(False)
    ax.tick_params(length=0, labelsize=6, colors=MUTED)
    ax.set_xticks([0, 0.5, 1]); ax.set_xticklabels(["0", "", "1"])
    ax.set_yticks(range(ex.n))
    ax.set_yticklabels([f"{LETTERS[n]}{'  (target)' if n == ex.y else ''}" for n in range(ex.n)] if labels else [LETTERS[n] for n in range(ex.n)], fontsize=6.5, color=INK)
    if t is None:
        ax.text(0.5, (ex.n - 1) / 2, "not shown\nto the model", ha="center", va="center", fontsize=7, color=MUTED)
        return
    h = 0.8 / len(MODELS)
    for m, (key, _) in enumerate(MODELS):
        p = ex.p[key][t][: ex.n]
        for n in range(ex.n):
            ax.barh(n - 0.4 + h * (m + 0.5), p[n], height=h * 0.86, color=OBJ_COLORS[n], alpha=(1.0, 0.62, 0.34)[m], linewidth=0)
    ax.axvline(1 / ex.n, color=MUTED, linewidth=0.6, linestyle=(0, (2, 2)))


def storyboard(ex: Example, tag: str, title: str) -> Path:
    qs = (0.0, 0.2, 0.4, 0.6, 0.8)
    fig = plt.figure(figsize=(13.6, 3.55), facecolor=SURFACE)
    gs = fig.add_gridspec(2, 6, height_ratios=[1.75, 1.0], hspace=0.10, wspace=0.12, left=0.06, right=0.995, top=0.80, bottom=0.11)
    for k, q in enumerate(qs):
        t = ex.frame_at(q)
        ax = fig.add_subplot(gs[0, k]); draw_scene(ax, ex, t)
        ms = round((ex.length - t) * 1000 / dexycb.FPS)
        ax.set_title(f"{100 * q:.0f}% of the reach\n{ms} ms before contact", fontsize=7.5, color=INK, pad=3)
        draw_bars(fig.add_subplot(gs[1, k]), ex, t, labels=(k == 0))
    ax = fig.add_subplot(gs[0, 5]); draw_scene(ax, ex, ex.length, observed=False)
    ax.set_title("contact\n(never observed)", fontsize=7.5, color=MUTED, pad=3)
    draw_bars(fig.add_subplot(gs[1, 5]), ex, None, labels=False)
    legend = ",  ".join(f"{'dark' if m == 0 else 'medium' if m == 1 else 'light'} bar = {name}" for m, (_, name) in enumerate(MODELS))
    fig.text(0.06, 0.955, title, fontsize=9.5, color=INK, fontweight="bold", va="center")
    fig.text(0.06, 0.025, f"Bars: probability the model gives each lettered object.  {legend};  dotted line = chance.  White skeleton: estimated keypoints.", fontsize=7, color=MUTED, ha="left", va="center")
    name = f"storyboard_{tag}_{ex.rec['subject'][-2:]}_{ex.rec['sequence']}_{ex.rec['serial'][-4:]}"
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200)
    plt.close(fig)
    return OUT / f"{name}.png"


def clip(ex: Example, tag: str, title: str) -> Path:
    tmp = OUT / "_frames"
    tmp.mkdir(exist_ok=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    last = ex.length + 6
    for k, t in enumerate(range(0, last)):
        seen = t < ex.length
        fig = plt.figure(figsize=(8.0, 3.6), facecolor=SURFACE)
        gs = fig.add_gridspec(1, 2, width_ratios=[1.55, 1], wspace=0.14, left=0.01, right=0.98, top=0.86, bottom=0.12)
        draw_scene(fig.add_subplot(gs[0, 0]), ex, min(t, ex.length + 5), observed=seen)
        ax = fig.add_subplot(gs[0, 1]); draw_bars(ax, ex, min(t, ex.length - 1), labels=True)
        ax.tick_params(labelsize=8); ax.set_xlabel("probability  (dark: two RGB cameras, medium: one RGB-D, light: one RGB)", fontsize=6.5, color=MUTED)
        if seen:
            q = max(0.0, (t - ex.onset) / max(1, ex.length - ex.onset))
            state = "before the hand moves" if t < ex.onset else f"{100 * q:.0f}% of the reach"
            head = f"{state}  ·  {round((ex.length - t) * 1000 / dexycb.FPS)} ms before contact"
        else:
            head = "contact  (prediction frozen at the last frame before contact)"
        fig.text(0.01, 0.94, title, fontsize=9, color=INK, fontweight="bold", va="center")
        fig.text(0.98, 0.94, head, fontsize=8, color=MUTED, ha="right", va="center")
        fig.savefig(tmp / f"{k:04d}.png", dpi=160); plt.close(fig)
    path = OUT / f"clip_{tag}_{ex.rec['subject'][-2:]}_{ex.rec['sequence']}_{ex.rec['serial'][-4:]}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "10", "-i", str(tmp / "%04d.png"), "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", str(path)], check=True)
    for f in tmp.glob("*.png"):
        f.unlink()
    tmp.rmdir()
    return path


def main(gen: str, n_clips: int) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ctx = ek.Context("test")
    P = ek.load_probs(gen, ek.HEADLINE, "test")
    probs = {rid: (ek.gm(*p), level) for rid, _, _, p, level in ek.rows(P, ctx) if rid in dict(MODELS)}
    by_key = {stream.sample_key(r): r for r in recs()}
    ds = ctx.cam
    exs = [Example(ctx, probs, i, by_key[ds.key[i]]) for i in range(ds.M) if ds.key[i].startswith(str(cfg["data"]["serials"][0]))]
    # The frame (as a share of the reach from onset) from which the two-camera model stays on the target.
    def settled(ex: Example, key: str = "two_tri_2d") -> float:
        ok = ex.p[key][ex.onset: ex.length, : ex.n].argmax(-1) == ex.y
        wrong = np.flatnonzero(~ok)
        return 0.0 if len(wrong) == 0 else (wrong[-1] + 1) / len(ok)
    s = np.array([settled(e) for e in exs])
    hard = np.array([e.hard for e in exs]); many = np.array([e.n >= 3 for e in exs])
    order = np.argsort(s, kind="stable")
    picks = [("early_hard", "Read early although the layout points elsewhere", [i for i in order if hard[i] and many[i]][:5]),
             ("early_predictable", "Read early, layout agrees", [i for i in order if not hard[i] and many[i]][:2]),
             ("typical", "A typical reach: settled around mid-reach", [i for i in order if many[i] and 0.35 <= s[i] <= 0.55][:4]),
             ("late", "Read late: the hand commits only near the end", [i for i in order if many[i] and 0.7 <= s[i] < 1.0][:3]),
             ("missed", "Missed: wrong at the last frame before contact", [i for i in order[::-1] if many[i] and s[i] >= 1.0][:3])]
    lines = ["# Qualitative examples", "",
             "Unseen subjects, camera 1. Candidates are lettered; the target is marked in the first bar panel. Under every frame the bars give the "
             "probability each model puts on each candidate (dark: two RGB cameras, triangulated 3D + both 2D; medium: one RGB-D camera, combined; "
             "light: one RGB camera, 2D + learned lift). White skeleton: estimated arm and hand keypoints the model receives.", "",
             "\"Settled at\" is the share of the reach (from motion onset) after which the two-camera model never leaves the target.", "",
             "| file | group | subject / recording | target | candidates | layout group | settled at |", "|---|---|---|---|---|---|---|"]
    clips = 0
    for tag, title, idx in picks:
        for i in idx:
            ex = exs[i]
            head = f"{title}  —  target: {ex.names[ex.y]} ({LETTERS[ex.y]})"
            path = storyboard(ex, tag, head)
            lines.append(f"| `{path.name}` (+ .pdf) | {title} | {ex.rec['subject']} / {ex.rec['sequence']} | {ex.names[ex.y]} | "
                         f"{', '.join(f'{LETTERS[n]} {ex.names[n]}' for n in range(ex.n))} | {'hard' if ex.hard else 'predictable'} | {100 * s[i]:.0f}% |")
            print(path, flush=True)
            if clips < n_clips and i == idx[0]:
                c = clip(ex, tag, head); clips += 1
                lines.append(f"| `{c.name}` | {title} (video, 10 fps = one third of real time) | {ex.rec['subject']} / {ex.rec['sequence']} | {ex.names[ex.y]} | | | |")
                print(c, flush=True)
    (OUT / "index.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[sys.argv.index("--clips") + 1]) if "--clips" in sys.argv else 0)
