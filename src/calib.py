"""Calibration of the stress probability: Brier score and expected calibration error (ECE, 10 equal-width bins)
on stress-session windows (rest vs stress), pooled over participants, mean over seeds.
Usage: python calib.py ../results/main ../results/noacc ../results/twostage"""
import glob, json, os, sys
import numpy as np
from run import load

dirs = sys.argv[1:] or ["../results/main"]
pn = load("../data/physionet.npz"); wz = load("../data/wesad.npz")
N = len(pn["y"])


def ece(y, p, bins=10):
    e = np.clip((p * bins).astype(int), 0, bins - 1)
    return float(sum(abs(y[e == b].mean() - p[e == b].mean()) * (e == b).mean() for b in range(bins) if (e == b).any()))


def calib(y, p, ctx):
    t = np.isin(ctx, [0, 1, 4, 5]) & ~np.isnan(p)
    return {"brier": float(np.mean((p[t] - y[t]) ** 2)), "ece": ece(y[t], p[t]),
            "mean_p_stress": float(p[t][y[t] == 1].mean()), "mean_p_nonstress": float(p[t][y[t] == 0].mean()),
            "prevalence": float(y[t].mean())}


P = {}
for d in dirs:
    for fp in sorted(glob.glob(os.path.join(d, "cv_fold*.npz"))):
        z = np.load(fp); te = z["te"]
        for k in z.files:
            if k == "te" or k.endswith("|w") or not k.endswith("|full"):
                continue
            P.setdefault(k, np.full(N, np.nan))[te] = z[k]
out = {"cv": {}, "xd": {}}
for k, p in P.items():
    name = k.split("|")[0]
    out["cv"].setdefault(name, []).append(calib(pn["y"], p, pn["ctx"]))
for d in dirs:
    fp = os.path.join(d, "xd_preds.npz")
    if os.path.exists(fp):
        z = np.load(fp)
        for k in z.files:
            if k.endswith("|full"):
                out["xd"].setdefault(k.split("|")[0], []).append(calib(wz["y"], z[k], wz["ctx"]))
for part in out:
    out[part] = {m: {s: float(np.mean([r[s] for r in v])) for s in v[0]} for m, v in out[part].items()}
json.dump(out, open(os.path.join(dirs[0], "calibration.json"), "w"), indent=1)
for part in out:
    for m, v in out[part].items():
        print(part, f"{m:26s}", " ".join(f"{s}={x:.3f}" for s, x in v.items()))
