"""Distil a final teacher into progressively smaller students, comparing distillation objectives.

    PYTHONPATH=experiments python experiments/distill.py [input | best] [objective ...]
    BC_STUDENT_HIDDEN=16 ...        student width (default 32); one width per process / GPU job
    PYTHONPATH=experiments python experiments/distill.py table [input | best]      # rebuild the tables only
    PYTHONPATH=experiments python experiments/distill.py readme [input | best]     # print the README tables
    PYTHONPATH=experiments python experiments/distill.py summary                   # one row per teacher, all teachers

    input       rgb2d | lift3d | depth3d | tri3d, or "best" (default): the teacher with the highest mean
                hard-sample accuracy in results/teacher/check.json (written by experiments/teacher.py check)
    objective   any of OBJECTIVES (default: all)

Teacher: results/teacher/full/<input>_s0.pt. Student: the same StreamModel architecture on the same input
with a smaller hidden size (teacher: 128, about 290K parameters; 64 / 32 / 16 / 8 / 4 give about
76K / 21K / 6K / 2K / 0.7K). Student and teacher read the same features of the same augmented batch: the
teacher runs online in eval mode, so the student keeps every augmentation of the teacher's configuration
(the earlier imitation study, g15/g16, used precomputed targets and had to switch mirroring and time
augmentation off).

Baselines (no teacher):
    plain       raw student training: plain cross-entropy on the labels, no layout model in the loss
    label       raw student trained with the teacher's recipe: label loss with the layout model in the logits

Every distillation objective keeps the label loss with the layout model added to the logits, exactly as the teacher
was trained. Distillation terms compare the raw outputs (the teacher was trained with the layout remedy,
so its raw output is the debiased model). Objectives combine terms with "+":

  output (response) distillation
    logit_kl    KL(teacher || student) over the candidates at every frame, temperature 2 (Hinton et al.);
                mixed (1 - a) * label + a * T^2 * KL with a = 0.5
    logit_l2    L2 between the logits, each centred over the valid candidates (softmax ignores a shift);
                mixed (1 - a) * label + a * L2
  feature (hint) distillation: the student's hidden states pass through a learned linear projection to the
  teacher's width and are compared with the teacher's, after the first GRU and the final per-candidate state
  before the scoring head (FitNets); the projections are used only in training
    feat_l2     mean squared error
    feat_ln     mean squared error after layer normalisation of both (insensitive to the two networks' scales)
    feat_cos    1 - cosine similarity
    feat_l1     mean absolute error
  relation distillation
    relation    at every frame the cosine-similarity matrix between the candidates' final states must match
                the teacher's (structure only, no projection)

Training uses all training subjects; the test sets are scored once per student (the final-only protocol
chosen for this study, no dev folds). Seeds: BC_DISTILL_SEEDS (default 0).

Output (results/distill/<input>/): rows_h<hidden>.json per width, teacher.json, summary.md (all widths),
students/<objective>_h<hidden>_s<seed>.pt
"""
from __future__ import annotations

import copy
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
from common import dataset, dev, dev_set
from final3 import CONFIGS
from teacher import LEVEL, load
from before_contact import stream
from before_contact.stream import PROGRESS

TERMS = ("logit_kl", "logit_l2", "feat_l2", "feat_ln", "feat_cos", "feat_l1", "relation")
OBJECTIVES = ("plain", "label", "logit_kl", "logit_l2", "feat_l2", "feat_ln", "feat_cos", "feat_l1", "relation",
              "logit_kl+feat_l2", "logit_kl+relation")
HIDDEN = int(os.environ.get("BC_STUDENT_HIDDEN", "32"))
SEEDS = tuple(int(s) for s in os.environ.get("BC_DISTILL_SEEDS", "0").split(","))
TAG = os.environ.get("BC_DISTILL_TAG", "")           # output folder suffix, e.g. "_5seeds" -> results/distill/<input>_5seeds
TEMP, ALPHA, BETA, GAMMA = 2.0, 0.5, 1.0, 1.0      # KD temperature, output-term share of the label mix, feature weight, relation weight
# How the two no-teacher baselines are shown in tables (their keys stay "plain" and "label")
DISPLAY = {"plain": "no teacher: plain CE (`plain`)", "label": "no teacher: CE + layout model (`label`)"}


class Taps:
    """Forward hooks keeping a model's recurrent state after the first GRU and its final per-candidate state."""

    def __init__(self, model: stream.StreamModel):
        self.out = {}
        self.handles = [model.gru.register_forward_hook(lambda m, i, o: self.out.__setitem__("gru", o[0])),          # [B*S*N, T, H]
                        model.head.register_forward_pre_hook(lambda m, i: self.out.__setitem__("final", i[0]))]      # [B, S, N, T, H]

    def remove(self) -> None:
        for h in self.handles:
            h.remove()


def masked_mean(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    w = w.expand_as(x).float()
    return (x * w).sum() / w.sum().clamp(min=1)


def feature_distance(kind: str, s: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Per-position distance [..., 1] between projected student features s and teacher features t."""
    if kind == "feat_l2":
        return (s - t).pow(2).mean(-1, keepdim=True)
    if kind == "feat_ln":
        H = t.shape[-1]
        return (F.layer_norm(s, (H,)) - F.layer_norm(t, (H,))).pow(2).mean(-1, keepdim=True)
    if kind == "feat_cos":
        return 1 - F.cosine_similarity(s, t, dim=-1, eps=1e-6).unsqueeze(-1)
    if kind == "feat_l1":
        return (s - t).abs().mean(-1, keepdim=True)
    raise ValueError(kind)


def train_student(train: stream.ReachSet, teacher: stream.StreamModel, objective: str, seed: int, bias: np.ndarray,
                  hidden: int = HIDDEN, device: str = dev.DEVICE) -> stream.StreamModel:
    hp = {**stream.DEFAULTS, **teacher.hp, "hidden": hidden}
    assert hp["resample"] == 0 and hp["fake_distractors"] == 0, "distractor resampling is not supported here"
    parts = set() if objective in ("plain", "label") else set(objective.split("+"))
    if objective == "plain":          # raw training: plain cross-entropy, no teacher and no layout model in the loss
        hp["bias_weight"] = 0.0
    assert parts <= set(TERMS), objective
    feats = [p for p in parts if p.startswith("feat_")]
    torch.manual_seed(seed)
    gen = torch.Generator(device=device).manual_seed(seed)
    data = stream.to_device(train, device)
    bias_t = torch.from_numpy(bias).float().to(device)
    with torch.no_grad():
        probe = stream.featurize(data["pts"][:2], data["val"][:2], data["obj"][:2], data["osize"][:2], data["omask"][:2], tuple(hp["groups"]), data["up"][:2])
    student = stream.StreamModel(probe.shape[-1], hidden, hp["sides"], hp["dropout"], hp["layers"], hp["aux_side"] > 0,
                                 hp["class_dim"], hp["history"], hp["hist_k"]).to(device)
    teacher = teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    ts, tt = Taps(student), Taps(teacher)
    Ht = teacher.head[1].in_features
    proj = nn.ModuleDict({k: nn.Linear(hidden, Ht) for k in ("gru", "final")}).to(device) if feats else nn.ModuleDict()
    params = list(student.parameters()) + list(proj.parameters())
    opt = torch.optim.AdamW(params, lr=hp["lr"], weight_decay=hp["wd"])
    steps = hp["epochs"] * ((train.M + hp["batch"] - 1) // hp["batch"])
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=hp["lr"], total_steps=steps, pct_start=0.15)
    aug_hp = {**hp, "fake_distractors": 0.0, "drop_distractors": 0.0, "resample": 0.0}   # as stream.train_model with the layout model in the loss
    T = train.T
    for _ in range(hp["epochs"]):
        perm = torch.randperm(train.M, generator=gen, device=device)
        student.train()
        for i in range(0, train.M, hp["batch"]):
            idx = perm[i:i + hp["batch"]]
            b = stream.augment({k: v[idx] for k, v in data.items()}, aug_hp, gen)
            x = stream.featurize(b["pts"], b["val"], b["obj"], b["osize"], b["omask"], tuple(hp["groups"]), b["up"])
            logits, side = student(x, b["omask"], b["ocls"])
            if parts:
                with torch.no_grad():
                    t_logits, _ = teacher(x, b["omask"], b["ocls"])
            fm = stream.frame_mask(b["length"], T)                                           # [B, T]
            om = b["omask"]                                                                   # [B, N]
            B, N = om.shape
            # label loss with the layout model in the logits (identical to the teacher's training)
            real = om & data["omask"][idx]
            biased = logits + hp["bias_weight"] * bias_t[idx].unsqueeze(1).masked_fill(~real.unsqueeze(1), 0)
            tgt = b["y"].unsqueeze(1).expand(-1, T)
            loss = masked_mean(F.cross_entropy(biased.reshape(-1, biased.shape[-1]), tgt.reshape(-1), reduction="none").view(-1, T), fm)
            if "logit_kl" in parts:
                ls = F.log_softmax(logits / TEMP, -1).masked_fill(~om.unsqueeze(1), 0)
                lt = F.log_softmax(t_logits / TEMP, -1).masked_fill(~om.unsqueeze(1), 0)
                loss = (1 - ALPHA) * loss + ALPHA * TEMP ** 2 * masked_mean((lt.exp() * (lt - ls)).sum(-1), fm)
            elif "logit_l2" in parts:
                m = om.unsqueeze(1).float()
                centre = lambda z: (z.masked_fill(m == 0, 0) - (z.masked_fill(m == 0, 0) * m).sum(-1, keepdim=True) / m.sum(-1, keepdim=True)) * m
                loss = (1 - ALPHA) * loss + ALPHA * masked_mean((centre(logits) - centre(t_logits)).pow(2).sum(-1) / m.sum(-1), fm)
            if feats:
                w = (fm.view(B, 1, 1, T) & om.view(B, 1, N, 1)).unsqueeze(-1)                 # [B, 1, N, T, 1]
                hint = 0.0
                for k in ("gru", "final"):
                    hs, ht = ts.out[k], tt.out[k]
                    hs, ht = hs.reshape(B, -1, N, T, hs.shape[-1]), ht.reshape(B, -1, N, T, ht.shape[-1])
                    hint = hint + sum(masked_mean(feature_distance(f, proj[k](hs), ht), w) for f in feats) / 2
                loss = loss + BETA * hint
            if "relation" in parts:
                gs = F.normalize(ts.out["final"], dim=-1).permute(0, 1, 3, 2, 4)               # [B, S, T, N, H]
                gt = F.normalize(tt.out["final"], dim=-1).permute(0, 1, 3, 2, 4)
                d = (gs @ gs.transpose(-1, -2) - gt @ gt.transpose(-1, -2)).pow(2)             # [B, S, T, N, N]
                pair = (om.unsqueeze(2) & om.unsqueeze(1)).view(B, 1, 1, N, N) & fm.view(B, 1, T, 1, 1)
                loss = loss + GAMMA * masked_mean(d, pair)
            if side is not None:
                st = b["is_right"].unsqueeze(1).expand(-1, T)
                loss = loss + hp["aux_side"] * masked_mean(F.cross_entropy(side.reshape(-1, 2), st.reshape(-1), reduction="none").view(-1, T), fm)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
    ts.remove(); tt.remove()
    student.hp = {**hp, "distill": objective}
    return student.eval()


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


def cpu_ms_per_sequence(m: stream.StreamModel, ds: stream.ReachSet) -> float:
    m = copy.deepcopy(m).cpu()
    torch.set_num_threads(1)
    sub = ds.subset(np.arange(ds.M) < min(64, ds.M))
    stream.predict(m, sub, device="cpu")
    t0 = time.perf_counter()
    stream.predict(m, sub, device="cpu")
    return round(1000 * (time.perf_counter() - t0) / sub.M, 2)


def score(p: np.ndarray, key: str, ctx: ek.Context) -> dict:
    """Unseen subjects, onset axis: hard / predictable / all curves for probabilities [seeds, M, T, 5]."""
    if LEVEL[key] == "rec" and p.shape[1] == ctx.cam.M:
        p = ctx.per_rec(p)
    ds, g, on, _ = ctx.view(LEVEL[key])
    c = ek.credit(p, ds, ek.cut_onset(ds.length, on))
    return {grp: [round(float(x), 4) for x in c[:, m].mean((0, 1))] for grp, m in (("hard", ~g), ("predictable", g), ("all", np.ones(ds.M, bool)))}


def atomic_write(path: Path, text: str) -> None:
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    os.replace(tmp, path)


def resolve(key: str) -> str:
    return json.loads(Path("results/teacher/check.json").read_text())["best"] if key == "best" else key


def main(key: str, objectives: list[str]) -> None:
    key = resolve(key)
    name, _ = CONFIGS[key]
    out = Path("results/distill") / f"{key}{TAG}"
    (out / "students").mkdir(parents=True, exist_ok=True)
    ds = dataset(name)
    d, _, logp = dev_set(name)
    test = ds.subset(ds.split == "test")
    teacher = load(Path("results/teacher/full") / f"{key}_s0.pt")
    ctx = ek.Context("test")
    print(f"teacher {key} ({n_params(teacher):,} parameters), student hidden {HIDDEN}, seeds {SEEDS}, objectives {objectives}", flush=True)
    if not (out / "teacher.json").exists():
        with np.load(Path("results/teacher") / f"probs_{key}_loss.npz") as z:
            atomic_write(out / "teacher.json", json.dumps({"objective": "teacher", "hidden": teacher.head[1].in_features, "params": n_params(teacher),
                                                           "cpu_ms_per_seq": cpu_ms_per_sequence(teacher, test), **score(z["test"][:1], key, ctx)}))
    rows_path = out / f"rows_h{HIDDEN}.json"
    rows = json.loads(rows_path.read_text()) if rows_path.exists() else []
    for obj in objectives:
        if any(r["objective"] == obj for r in rows):
            continue
        t0 = time.time()
        probs = []
        for s in SEEDS:
            st = train_student(d, teacher, obj, s, logp)
            torch.save({"state": {k: v.cpu() for k, v in st.state_dict().items()}, "hp": st.hp, "feat_dim": st.enc[0].in_features - st.hp["class_dim"],
                        "teacher": key, "objective": obj, "seed": s}, out / "students" / f"{obj.replace('+', '_')}_h{HIDDEN}_s{s}.pt")
            probs.append(stream.predict(st, test, device=dev.DEVICE))
        rows.append({"objective": obj, "hidden": HIDDEN, "params": n_params(st), "cpu_ms_per_seq": cpu_ms_per_sequence(st, test),
                     "seeds": list(SEEDS), **score(np.stack(probs), key, ctx),
                     "per_seed_mean": {g: [round(float(np.mean(score(p[None], key, ctx)[g])), 4) for p in probs] for g in ("hard", "all")}})
        atomic_write(rows_path, json.dumps(rows, indent=1))
        print(f"[{(time.time() - t0) / 60:4.1f} min] h{HIDDEN} {obj}: hard " + " ".join(f"{100 * x:4.1f}" for x in rows[-1]["hard"]), flush=True)
    write_table(key)


def fmt_cell(r: dict) -> str:
    """Hard-sample mean, with the seed-to-seed standard deviation when there are several seeds."""
    v = r.get("per_seed_mean", {}).get("hard", [])
    m = 100 * float(np.mean(r["hard"]))
    return f"{m:.1f} ± {100 * float(np.std(v)):.1f}" if len(v) > 1 else f"{m:.1f}"


def marked(vals: list, labels: list[str]) -> list[str]:
    """Bold the best and underline (<ins>) the second-best value; ties (to 0.1) share the mark; None stays empty."""
    ranks = sorted({round(v, 1) for v in vals if v is not None}, reverse=True)
    out = []
    for v, s in zip(vals, labels):
        if v is None:
            out.append("")
        elif round(v, 1) == ranks[0]:
            out.append(f"**{s}**")
        elif len(ranks) > 1 and round(v, 1) == ranks[1]:
            out.append(f"<ins>{s}</ins>")
        else:
            out.append(s)
    return out


def width_table(rows: list[dict], teacher: dict | None = None, per_seed_width: int | None = None) -> list[str]:
    """Hard-sample mean (rows: objectives, columns: widths) plus the mean over widths; per column the best is bold and
    the second best underlined. per_seed_width adds an unranked column with that width's per-seed values."""
    widths = sorted({r["hidden"] for r in rows}, reverse=True)
    objs = [o for o in OBJECTIVES if any(r["objective"] == o for r in rows)]
    cell = {(r["hidden"], r["objective"]): r for r in rows}
    params = {w: next(r["params"] for r in rows if r["hidden"] == w) for w in widths}
    hm = lambda r: 100 * float(np.mean(r["hard"]))
    cols = [marked([hm(cell[w, o]) if (w, o) in cell else None for o in objs],
                   [fmt_cell(cell[w, o]) if (w, o) in cell else "" for o in objs]) for w in widths]
    avg = [float(np.mean([hm(cell[w, o]) for w in widths])) if all((w, o) in cell for w in widths) else None for o in objs]
    cols.append(marked(avg, [f"{v:.1f}" if v is not None else "" for v in avg]))
    head = ["objective"] + [f"h{w} ({params[w]:,})" for w in widths] + ["mean over sizes"]
    if per_seed_width is not None:
        cols.append([" ".join(f"{100 * x:.0f}" for x in cell[per_seed_width, o]["per_seed_mean"]["hard"])
                     if (per_seed_width, o) in cell and "per_seed_mean" in cell[per_seed_width, o] else "" for o in objs])
        head.append(f"h{per_seed_width}, each seed")
    lines = ["| " + " | ".join(head) + " |", "|---|" + "---|" * (len(head) - 1)]
    if teacher is not None:
        lines.append(f"| *teacher (h{teacher['hidden']}, {teacher['params']:,}): {hm(teacher):.1f}* |" + " |" * (len(head) - 1))
    lines += ["| " + DISPLAY.get(o, f"`{o}`") + " | " + " | ".join(c[i] for c in cols) + " |" for i, o in enumerate(objs)]
    return lines


def readme_tables(key: str) -> str:
    """The README tables for one teacher: the one-seed sweep and, if it exists, the five-seed confirmation."""
    def load(tag):
        out = Path("results/distill") / f"{key}{tag}"
        return [r for p in sorted(out.glob("rows_h*.json"), key=lambda p: -int(p.stem[6:])) for r in json.loads(p.read_text())]
    base = Path("results/distill") / key
    teacher = json.loads((base / "teacher.json").read_text())
    parts = [f"One seed per cell (teacher `{key}`):", ""] + width_table(load(""), teacher)
    five = load("_5seeds")
    if five:
        smallest = min(r["hidden"] for r in five)
        parts += ["", "Five seeds, mean ± standard deviation:", ""] + width_table(five, per_seed_width=smallest)
    return "\n".join(parts)


def cross_teacher_summary(keys=("tri3d", "depth3d", "lift3d", "rgb2d")) -> str:
    """One row per teacher: how small a student can get, what the layout model in the loss is worth,
    and what distillation does at the smallest size (five seeds)."""
    names = {"rgb2d": "one RGB camera, 2D", "lift3d": "one RGB camera, learned 3D lift", "depth3d": "one RGB-D camera", "tri3d": "two RGB cameras"}
    hm = lambda r: 100 * float(np.mean(r["hard"]))
    seeds = lambda r: 100 * np.array(r["per_seed_mean"]["hard"])
    best_obj = ("logit_kl", "logit_l2", "feat_l2", "feat_cos", "logit_kl+feat_l2")
    lines = ["| teacher | teacher score | no teacher (CE + layout model): h64 / h32 / h16, 1 seed | "
             "plain CE minus CE + layout model: h16-h4, 5 seeds | h4, no teacher (CE + layout model), 5 seeds | "
             "h4, best distillation, 5 seeds |", "|---|---|---|---|---|---|"]
    for key in keys:
        base, five = Path("results/distill") / key, Path("results/distill") / f"{key}_5seeds"
        if not (base / "teacher.json").exists() or not list(five.glob("rows_h*.json")):
            continue
        teacher = json.loads((base / "teacher.json").read_text())
        one = {(r["hidden"], r["objective"]): r for p in base.glob("rows_h*.json") for r in json.loads(p.read_text())}
        fv = {(r["hidden"], r["objective"]): r for p in five.glob("rows_h*.json") for r in json.loads(p.read_text())}
        lab = " / ".join(f"{hm(one[w, 'label']):.1f}" if (w, "label") in one else "-" for w in (64, 32, 16))
        small = [w for w in (16, 8, 4) if (w, "plain") in fv and (w, "label") in fv]
        pl = np.mean([seeds(fv[w, "plain"]).mean() - seeds(fv[w, "label"]).mean() for w in small]) if small else float("nan")
        if (4, "label") in fv:
            s = seeds(fv[4, "label"])
            h4 = f"{s.mean():.1f} ± {s.std():.1f} (lowest {s.min():.0f})"
        else:
            h4 = "-"
        cands = [(seeds(fv[4, o]).mean(), o) for o in best_obj if (4, o) in fv]
        if cands:
            m, o = max(cands)
            s = seeds(fv[4, o])
            bd = f"`{o}` {s.mean():.1f} ± {s.std():.1f} (lowest {s.min():.0f})"
        else:
            bd = "-"
        lines.append(f"| `{key}` ({names[key]}) | {hm(teacher):.1f} | {lab} | {pl:+.1f} | {h4} | {bd} |")
    return "\n".join(lines)


def write_table(key: str) -> None:
    """One table over every width trained so far (safe to call from several jobs: the last writer has the most rows)."""
    out = Path("results/distill") / f"{key}{TAG}"
    teacher = json.loads((out / "teacher.json").read_text())
    rows = [r for p in sorted(out.glob("rows_h*.json"), key=lambda p: -int(p.stem[6:])) for r in json.loads(p.read_text())]
    mean = lambda r, g: 100 * float(np.mean(r[g]))
    head = " | ".join(f"{100 * q:.0f}%" for q in PROGRESS)
    lines = [f"# Distillation: teacher {key} (hidden {teacher['hidden']}, {teacher['params']:,} parameters), unseen subjects, onset axis", "",
             "Mean = average over 10-90% of the reach. Gap = predictable minus hard (reliance on the table layout; nearer 0 is better). "
             "One seed per row unless stated: differences of a few points are within seed-to-seed noise "
             "(the published 5-seed intervals are about +-7 points for one camera, +-9 for two).", "",
             "Baselines without a teacher: **plain** = raw student training (plain cross-entropy, no layout model in the loss); "
             "**label** = raw student with the teacher's recipe (layout model in the loss). Every other row adds a distillation term to *label*.", "",
             "## Hard-sample mean accuracy (%) by student width and objective", ""]
    lines += ["Best value in each column in **bold**, second best <ins>underlined</ins> (ties share the mark; the teacher is not ranked).", ""]
    lines += width_table(rows, teacher)
    widths = sorted({r["hidden"] for r in rows}, reverse=True)
    objs = [o for o in OBJECTIVES if any(r["objective"] == o for r in rows)]
    cell = {(r["hidden"], r["objective"]): r for r in rows}
    if any(len(r.get("seeds", [0])) > 1 for r in rows) and any(r["objective"] == "label" for r in rows):
        lines += ["", "## Paired against *label* (same seeds: same initialisation and data order)", "",
                  "Mean difference in hard-sample mean accuracy (points) and the number of seeds on which the objective beats *label*.", "",
                  "| objective | " + " | ".join(f"h{w}" for w in widths) + " |", "|---|" + "---|" * len(widths)]
        for o in objs:
            if o == "label":
                continue
            cells = []
            for w in widths:
                a, b = cell.get((w, o)), cell.get((w, "label"))
                if a is None or b is None or "per_seed_mean" not in a:
                    cells.append("")
                    continue
                dlt = 100 * (np.array(a["per_seed_mean"]["hard"]) - np.array(b["per_seed_mean"]["hard"]))
                cells.append(f"{dlt.mean():+.1f} ({int((dlt > 0).sum())}/{len(dlt)})")
            lines.append(f"| {o} | " + " | ".join(cells) + " |")
    lines += ["", "## All rows", "", "| objective | hidden | params | CPU ms / seq | hard mean | all mean | gap |", "|---|---|---|---|---|---|---|"]
    for r in [teacher] + rows:
        lines.append(f"| {r['objective']} | {r['hidden']} | {r['params']:,} | {r['cpu_ms_per_seq']} | {mean(r, 'hard'):.1f} | {mean(r, 'all'):.1f} | "
                     f"{mean(r, 'predictable') - mean(r, 'hard'):+.1f} |")
    lines += ["", "## Hard samples over the reach", "", f"| objective | hidden | {head} |", "|---|---|" + "---|" * len(PROGRESS)]
    lines += [f"| {r['objective']} | {r['hidden']} | " + " | ".join(f"{100 * x:.1f}" for x in r["hard"]) + " |" for r in [teacher] + rows]
    atomic_write(out / "summary.md", "\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args and args[0] == "table":
        write_table(resolve(args[1] if len(args) > 1 else "best"))
        sys.exit(0)
    if args and args[0] == "readme":
        print(readme_tables(resolve(args[1] if len(args) > 1 else "best")))
        sys.exit(0)
    if args and args[0] == "summary":
        print(cross_teacher_summary())
        sys.exit(0)
    key = args[0] if args else "best"
    objectives = args[1:] or list(OBJECTIVES)
    assert all(o in OBJECTIVES for o in objectives), f"objectives must be among {OBJECTIVES}"
    main(key, objectives)
    print(f"DISTILL COMPLETE h{HIDDEN}", flush=True)
