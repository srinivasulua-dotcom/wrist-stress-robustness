"""Aggregate saved predictions into tables (per-subject means over seeds) and paired tests."""
import glob, json, os, sys
import numpy as np
from scipy.stats import wilcoxon
from run import load, metrics, CONDS

res = sys.argv[1] if len(sys.argv) > 1 else "../results/main"
pn = load("../data/physionet.npz")
wz = load("../data/wesad.npz")
N = len(pn["y"])
P = {}
extra = sys.argv[2:]  # additional result dirs to merge
for fp in sorted(glob.glob(os.path.join(res, "cv_fold*.npz")) + [g for e in extra for g in glob.glob(os.path.join(e, "cv_fold*.npz"))]):
    d = np.load(fp)
    te = d["te"]
    for k in d.files:
        if k == "te" or k.endswith("|w"):
            continue
        P.setdefault(k, np.full(N, np.nan))[te] = d[k]
models = sorted({k.split("|")[0] for k in P}, key=lambda m: list(json.load(open(os.path.join(res, "order.json")))).index(m) if os.path.exists(os.path.join(res, "order.json")) else 0)
seeds = sorted({int(k.split("|")[1]) for k in P})
subj = pn["subj"]
eval_subj = [s for s in np.unique(subj) if (pn["ctx"][subj == s] == 1).any()]
ex_subj = [s for s in eval_subj if np.isin(pn["ctx"][subj == s], [2, 3]).any()]


def per_subject(p):
    rows = {}
    for s in eval_subj:
        m = subj == s
        if np.isnan(p[m]).any():
            rows[s] = {}
            continue
        rows[s] = metrics(pn["y"][m], p[m], pn["ctx"][m])
    return rows


table = {}
for name in models:
    for c in CONDS:
        ks = [f"{name}|{s}|{c}" for s in seeds if f"{name}|{s}|{c}" in P]
        if not ks:
            continue
        per = [per_subject(P[k]) for k in ks]
        agg = {}
        for met in ["auroc", "bacc", "f1", "ex_false_stress", "rest_false_stress"]:
            vals = np.array([[per[i][s].get(met, np.nan) for s in eval_subj] for i in range(len(per))])
            subj_mean = np.nanmean(vals, 0)  # mean over seeds, per subject
            agg[met] = {"mean": float(np.nanmean(subj_mean)), "sd": float(np.nanstd(subj_mean)),
                        "seed_sd": float(np.nanstd(np.nanmean(vals, 1))), "per_subject": subj_mean.tolist()}
        table[(name, c)] = agg

out = {"n_eval_subjects": len(eval_subj), "n_exercise_subjects": len(ex_subj), "subjects": eval_subj,
       "cv": {f"{k[0]}|{k[1]}": v for k, v in table.items()}}


def paired(a, b, cond, met):
    x = np.array(table[(a, cond)][met]["per_subject"]); y = np.array(table[(b, cond)][met]["per_subject"])
    ok = ~np.isnan(x) & ~np.isnan(y)
    if ok.sum() < 5 or np.allclose(x[ok], y[ok]):
        return None
    st = wilcoxon(x[ok], y[ok])
    return {"a": a, "b": b, "cond": cond, "metric": met, "n": int(ok.sum()),
            "median_diff": float(np.median(x[ok] - y[ok])), "p": float(st.pvalue)}

tests = []
pairs = [("HGB", "TwoStage-HGB"), ("HGB+EX", "TwoStage-HGB"), ("F-Concat+MD", "TwoStage-F-Concat+MD"), ("F-Concat+MD+EX", "TwoStage-F-Concat+MD"), ("HGB+EX", "HGB+EX-noACC"), ("F-Concat+MD+EX", "F-Concat+MD+EX-noACC"), ("HGB", "HGB-noACC"),
         ("F-QGate+SQI+MD+EX", "F-QGate+SQI+MD+EX-noACC"), ("F-Concat", "F-Concat+EX"), ("HGB", "HGB+EX"), ("F-Concat", "F-Concat+MD"),
         ("F-Concat+MD+EX", "F-QGate+SQI+MD+EX"), ("F-QGate-noSQI+MD+EX", "F-QGate+SQI+MD+EX"),
         ("Concat+MD+EX", "F-Concat+MD+EX"), ("HGB+EX", "F-Concat+MD+EX")]
for a, b in pairs:
    if (a, "full") not in table or (b, "full") not in table:
        continue
    for c in CONDS:
        for met in ["auroc", "bacc", "ex_false_stress"]:
            r = paired(a, b, c, met)
            if r:
                tests.append(r)
# Holm-Bonferroni adjustment over the whole family of paired tests that were run
if tests:
    pv = np.array([t["p"] for t in tests]); order = np.argsort(pv); m = len(pv); running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * pv[i]))
        tests[i]["p_holm"] = float(running)
out["tests"] = tests
out["n_tests"] = len(tests)

# cross-dataset
xd = {}
for fp in [os.path.join(r, "xd_preds.npz") for r in [res] + extra]:
    if not os.path.exists(fp):
        continue
    d = np.load(fp)
    for k in d.files:
        name, s, c = k.split("|")
        xd.setdefault(f"{name}|{c}", []).append(metrics(wz["y"], d[k], wz["ctx"]))
if xd:
    out["xd"] = {k: {m: [float(np.mean([r[m] for r in v])), float(np.std([r[m] for r in v]))] for m in v[0]} for k, v in xd.items()}
json.dump(out, open(os.path.join(res, "summary.json"), "w"), indent=1)
print("subjects", len(eval_subj), "exercise subjects", len(ex_subj))
for (name, c), agg in table.items():
    if c in ("full", "no_eda", "no_bvp", "eda_contact_loss", "bvp_motion"):
        print(f"{name:24s} {c:17s} " + " ".join(f"{m}={agg[m]['mean']:.3f}±{agg[m]['sd']:.3f}" for m in ["auroc", "bacc", "ex_false_stress", "rest_false_stress"]))
for t in tests:
    if t["cond"] in ("full",):
        print(t)
if "xd" in out:
    for k, v in out["xd"].items():
        if k.endswith("|full") or "eda_contact" in k:
            print("XD", k, {m: round(x[0], 3) for m, x in v.items()})
