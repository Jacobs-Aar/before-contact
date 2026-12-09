"""Numbers, table and figure for the distillation section of the report (final.tex).

    BC_DEVICE=cpu PYTHONPATH=experiments python experiments/distill_paper.py

Per-recording credit of every run (unseen subjects, two-camera recordings, onset axis) is cached in
results/distill/paper_credit.npz; intervals are 95% recording-level bootstrap intervals (2,000 draws), as in
the rest of the report. Writes docs/figures/e2e_over_reach.{png,pdf}, docs/figures/tables/distill_students.tex
and prints every number quoted in the text.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import evalkit as ek
import figures as F
from figures import GREY, INK, ORANGE, line, chance_line, style
import matplotlib.pyplot as plt

R, E = Path("results/distill"), Path("results/e2e")
KEY = "tri3d"
CACHE = R / "paper_credit.npz"
SMALL = ("label", "logit_kl", "logit_l2", "feat_l2", "feat_cos", "logit_kl+feat_l2")      # the losses run with five seeds
E2E = ("label", "kl_only", "logit_kl", "logit_l2", "feat_l2", "feat_ln", "feat_cos", "feat_l1", "relation", "logit_kl+feat_l2", "logit_kl+relation")


def credit_all() -> dict:
    """{name: credit [seeds, R, K]} for the teacher, the 4- and 8-unit students and the image student."""
    if CACHE.exists():
        with np.load(CACHE) as z:
            return dict(z)
    from common import dataset
    from final3 import CONFIGS
    from teacher import load
    from before_contact import dev, stream
    ctx = ek.Context("test")
    ds, g, on, cl = ctx.view("rec")
    cut = ek.cut_onset(ds.length, on)
    out = {}
    with np.load(Path("results/teacher") / f"probs_{KEY}_loss.npz") as z:
        out["teacher"] = ek.credit(z["test"][:1], ds, cut)
    feat = dataset(CONFIGS[KEY][0]); test = feat.subset(feat.split == "test")
    assert list(test.key) == list(ds.key)
    for h in (4, 8):
        for obj in SMALL:
            ps = [stream.predict(load(R / f"{KEY}_5seeds" / "students" / f"{obj.replace('+', '_')}_h{h}_s{s}.pt", dev.DEVICE), test, device=dev.DEVICE) for s in range(5)]
            out[f"h{h}|{obj}"] = ek.credit(np.stack(ps), ds, cut)
    for obj in E2E:
        ps = [np.load(E / f"probs_{obj.replace('+', '_')}_s{s}.npz")["test"] for s in range(5)]
        out[f"e2e|{obj}"] = ek.credit(np.stack(ps), ds, cut)
    np.savez_compressed(CACHE, **out)
    return out


def check(c: dict) -> None:
    """Cached credit reproduces the saved run means."""
    small = {(r["hidden"], r["objective"]): r for h in (4, 8) for r in json.loads((R / f"{KEY}_5seeds" / f"rows_h{h}.json").read_text())}
    _, g, _, _ = ek.Context("test").view("rec")
    for k, v in c.items():
        got = 100 * v[:, ~g].mean((1, 2))
        if k == "teacher":
            want = [100 * np.mean(json.loads((R / KEY / "teacher.json").read_text())["hard"])]
        elif k.startswith("e2e|"):
            o = k.split("|")[1]
            want = [100 * json.loads((E / f"{o.replace('+', '_')}_s{s}.json").read_text())["hard_mean"] for s in range(5)]
        else:
            h, o = k.split("|"); want = 100 * np.array(small[int(h[1:]), o]["per_seed_mean"]["hard"])
        assert np.allclose(got, want, atol=0.06), (k, got, want)


def main() -> None:
    c = credit_all(); check(c)
    ds, g, on, cl = ek.Context("test").view("rec")
    hard = ~g
    rec = {k: v.mean(0) for k, v in c.items()}                                   # 5-seed mean per recording [R, K]
    mean = lambda k: 100 * rec[k][hard].mean()
    seeds = lambda k: 100 * c[k][:, hard].mean((1, 2))
    def diff(a, b):
        m, (lo, hi) = 100 * (rec[a] - rec[b])[hard].mean(), 100 * ek.bootstrap(rec[a].mean(1, keepdims=True) - rec[b].mean(1, keepdims=True), hard, cl)[:, 0]
        wins = int((c[a][:, hard].mean((1, 2)) > c[b][:, hard].mean((1, 2))).sum())
        return f"{m:+.1f} [{lo:+.1f}, {hi:+.1f}], seeds better {wins}/5"
    print(f"hard recordings {hard.sum()} of {len(hard)}; teacher {mean('teacher'):.1f}")
    for k in sorted(c):
        if k != "teacher":
            s = seeds(k); print(f"{k:24s} {mean(k):5.1f}  range {s.min():.1f}-{s.max():.1f}")
    for a, b in [("h4|logit_kl", "h4|label"), ("h4|feat_cos", "h4|label"), ("h4|logit_l2", "h4|label"), ("h8|logit_kl", "h8|label"),
                 ("e2e|logit_l2", "e2e|label"), ("e2e|kl_only", "e2e|label"), ("e2e|logit_kl", "e2e|label"), ("e2e|feat_ln", "e2e|label"),
                 ("e2e|feat_l2", "e2e|label"), ("e2e|logit_kl+feat_l2", "e2e|logit_kl"), ("e2e|logit_kl+relation", "e2e|logit_kl"), ("teacher", "e2e|logit_l2")]:
        print(f"{a} - {b}: {diff(a, b)}")
    for k in ("teacher", "e2e|logit_l2", "e2e|logit_kl", "e2e|label"):
        print(k, "by completion", " ".join(f"{100 * x:.1f}" for x in rec[k][hard].mean(0)))

    # figure: accuracy over the reach, image student with and without a teacher, and the teacher
    chance = float((1 / ds.omask[hard].sum(1)).mean())
    with plt.rc_context({"font.size": 10}):
        fig, ax = plt.subplots(figsize=(5.0, 3.3))
        for k, col, lab, kw in [("teacher", INK, "teacher", {"linestyle": (0, (4, 2))}),
                                ("e2e|logit_l2", ORANGE, "student, logit L2", {}),
                                ("e2e|label", GREY, "student, no teacher", {}),
                                ("e2e|logit_kl", "#f3a27f", "student, KL", {})]:
            lo, hi = (None, None) if k == "teacher" else ek.bootstrap(rec[k], hard, cl)
            line(ax, rec[k][hard].mean(0), col, lab, lo, hi, **kw)
        ax.axhline(100 * chance, color=F.MUTED, linestyle=(0, (5, 3)), linewidth=1, zorder=1)
        ax.text(90, 100 * chance + 1.2, "chance", ha="right", va="bottom", fontsize=8, color=F.MUTED)
        style(ax, "Reach completed (%), from motion onset", "Hard-sample accuracy (%)", ylim=(15, 102)); ax.set_xticks(F.X[::2])
        ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, fontsize=8.5, frameon=False, handlelength=2.2, columnspacing=1.5)
        F.save(fig, "e2e_over_reach", "Image student over the reach: hard samples, unseen subjects, five-seed means with recording-level 95% bootstrap intervals.",
               "results/e2e, results/distill/paper_credit.npz")

    # table: every loss, three students
    name = {"plain": "None, plain cross-entropy", "label": "None (layout-aware loss)", "kl_only": "KL only (no label loss)", "logit_kl": "KL", "logit_l2": "Logit L2",
            "feat_l2": "Feature L2", "feat_ln": "Feature, layer-norm", "feat_cos": "Feature cosine", "feat_l1": "Feature L1", "relation": "Relational",
            "logit_kl+feat_l2": "KL + feature L2", "logit_kl+relation": "KL + relational"}
    order = ("label", "logit_kl", "kl_only", "logit_l2", "feat_l2", "feat_ln", "feat_cos", "feat_l1", "relation", "logit_kl+feat_l2", "logit_kl+relation")
    cols = ("h4", "h8", "e2e")
    best = {col: max((round(mean(f"{col}|{o}"), 1) for o in order if f"{col}|{o}" in c)) for col in cols}
    L = [r"\begin{tabular}{lrrr}", r"\toprule", r" & \multicolumn{2}{c}{Predictor} & Image \\", r"\cmidrule(lr){2-3}",
         r"Teacher term & 782 & 2,106 & 90,325 \\", r"\midrule"]
    for o in order:
        cells = []
        for col in cols:
            k = f"{col}|{o}"
            if k not in c:
                cells.append("--"); continue
            v = f"{mean(k):.1f}"
            cells.append(rf"\textbf{{{v}}}" if round(mean(k), 1) == best[col] else v)
        L.append(f"{name[o]} & " + " & ".join(cells) + r" \\")
        if o == "label":
            L.append(r"\midrule")
    L += [r"\midrule", f"Teacher & \\multicolumn{{3}}{{c}}{{{mean('teacher'):.1f}}} \\\\", r"\bottomrule", r"\end{tabular}"]
    out = Path("docs/figures/tables/distill_students.tex"); out.write_text("\n".join(L) + "\n"); print("written", out)


if __name__ == "__main__":
    main()
