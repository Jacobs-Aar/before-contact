"""Does the recording start before the reach does? Onset of hand motion, and accuracy on an onset-based axis.

The official axis puts 0% at the first recorded frame. Here a second axis puts 0% at the frame the
reaching hand starts to move (last frame before its peak speed at which it is slower than 10% of
that peak; reaching hand taken from the dataset handedness, for evaluation only). Models are
unchanged: they still run causally from the first recorded frame.
"""
from pathlib import Path
import numpy as np
from common import dev, dev_set, dataset
from before_contact import stream
from before_contact.stream import PROGRESS, HAND0

row = lambda x: " ".join(f"{100 * v:5.1f}" for v in x)
H = dict(groups=("dyn", "rel", "shape"), bias_weight=1.0, aux_side=0.5)


def onset_frames(ds, frac=0.10):
    out = np.zeros(ds.M, int)
    for i in range(ds.M):
        s, L = int(ds.is_right[i]), ds.length[i]
        v = ds.val[i, :L, s, HAND0:]
        ok = v.sum(-1) >= 8
        if ok.sum() < 4:
            continue
        c = np.full((L, ds.dim), np.nan)
        for t in np.flatnonzero(ok):
            c[t] = ds.pts[i, t, s, HAND0:][v[t]].mean(0)
        idx = np.arange(L)
        for d in range(ds.dim):   # fill gaps so that speed is defined everywhere
            c[:, d] = np.interp(idx, idx[ok], c[ok, d])
        sp = np.linalg.norm(np.diff(c, axis=0), axis=1)
        sp = np.convolve(sp, np.ones(3) / 3, mode="same")
        peak = int(np.argmax(sp))
        slow = np.flatnonzero(sp[:peak] < frac * sp[peak])
        out[i] = int(slow[-1]) + 1 if len(slow) else 0
    return out


def full(name):
    path = Path(f"data/cache/cvfull_{name}.npy")
    ds, pred, logp = dev_set(name)
    if not path.exists():
        np.save(path, dev.cv_predict(ds, H, (0, 1), bias=logp))
    return ds, pred, np.load(path)


def score_at(prob, ds, cut):
    """prob [M, T, 5], cut [M, 9] -> credit [M, 9]."""
    idx = np.arange(ds.M)
    out = []
    for j in range(cut.shape[1]):
        p = prob[idx, cut[:, j]]
        top = p >= p.max(-1, keepdims=True) - 1e-6
        out.append(top[idx, ds.y] / top.sum(-1))
    return np.stack(out, 1)


def main():
    gm = lambda *ps: np.exp(np.mean([np.log(p.clip(1e-6)) for p in ps], 0))
    wb, pred, P_wb = full("wb2d")
    on = onset_frames(wb)
    rel_on = on / wb.length
    gt = dev.dev_part(dataset("gt2d"))
    first = np.array([int(np.argmax(gt.val[i, :, :, 2].any(-1))) if gt.val[i, :, :, 2].any() else 99 for i in range(gt.M)]) / gt.length
    print("motion onset as a share of the recording-to-contact timeline: median %.2f, quartiles %.2f-%.2f, 90th pct %.2f; frames from onset to contact: median %d (from recording start: %d)" % (
        np.median(rel_on), *np.percentile(rel_on, [25, 75]), np.percentile(rel_on, 90), np.median(wb.length - on), np.median(wb.length)))
    for label, m in (("hand in annotated volume from start", first <= 0.05), ("enters by 20-50%", (first > 0.2) & (first <= 0.5)), ("enters after 50%", first > 0.5)):
        print(f"   {label:38s} n={m.sum():4d}  onset median {np.median(rel_on[m]):.2f}  (quartiles {np.percentile(rel_on[m], 25):.2f}-{np.percentile(rel_on[m], 75):.2f})")
    cut_on = np.stack([np.minimum(on + np.floor(q * (wb.length - on)).astype(int), wb.length - 1) for q in PROGRESS], 1)
    sets = {"wb2d": (wb, pred, P_wb)}
    for n in ("ref3d", "depth3d"):
        sets[n] = full(n)
    print(f"\n{'hard samples, dev':58s} {row(PROGRESS)}")
    def both(label, p):
        a = score_at(p, wb, wb.cut)[~pred].mean(0); b = score_at(p, wb, cut_on)[~pred].mean(0)
        print(f"{label:44s} from recording {row(a)}\n{'':44s} from onset     {row(b)}", flush=True)
        dev.log(f"onset axis | {label}", {"hard_recording_axis": a.tolist(), "hard_onset_axis": b.tolist()})
    m = lambda n: gm(*sets[n][2])
    both("one RGB camera: estimated 2D", m("wb2d"))
    both("one RGB camera: 2D + learned 3D lift", gm(m("wb2d"), m("ref3d")))
    both("one RGB-D camera: depth lift", m("depth3d"))
    both("one RGB-D camera: depth + 2D + learned lift", gm(m("depth3d"), m("wb2d"), m("ref3d")))
    t, tpred, P_t = full("tri3d")
    rec = np.array(["/".join(k.split("/")[1:]) for k in wb.key]); trec = np.array(["/".join(k.split("/")[1:]) for k in t.key])
    on_t = np.array([int(np.round(on[rec == r].mean())) for r in trec])
    cut_t = np.stack([np.minimum(on_t + np.floor(q * (t.length - on_t)).astype(int), t.length - 1) for q in PROGRESS], 1)
    def per_rec(p):
        return np.stack([gm(*p[rec == r]) for r in trec])
    def both_t(label, p):
        a = score_at(p, t, t.cut)[~tpred].mean(0); b = score_at(p, t, cut_t)[~tpred].mean(0)
        print(f"{label:44s} from recording {row(a)}\n{'':44s} from onset     {row(b)}", flush=True)
        dev.log(f"onset axis | {label}", {"hard_recording_axis": a.tolist(), "hard_onset_axis": b.tolist()})
    both_t("two RGB cameras: triangulated 3D", gm(*P_t))
    both_t("two RGB cameras: 3D + both cameras' 2D", gm(gm(*P_t), per_rec(m("wb2d"))))
    np.save("data/cache/onset_wb2d_dev.npy", on)


if __name__ == "__main__":
    main()
