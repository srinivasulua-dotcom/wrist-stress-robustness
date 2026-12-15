"""Experiments: subject-wise CV on the PhysioNet stress/exercise set, cross-dataset
transfer to WESAD, and robustness to absent/degraded sensors."""
import argparse, json, os, time
import numpy as np, torch, torch.nn.functional as F
from scipy.signal import butter, sosfiltfilt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, balanced_accuracy_score, f1_score
from sklearn.model_selection import GroupKFold
from model import WristNet, FeatNet
from sqi import all_sqi
from features import features

torch.set_num_threads(4)
CONDS = ["full", "no_bvp", "no_eda", "no_temp", "eda_acc_only", "bvp_acc_only",
         "eda_contact_loss", "bvp_motion"]


def load(p):
    d = dict(np.load(p, allow_pickle=False))
    return d


def subset(d, idx):
    return {k: v[idx] for k, v in d.items()}


_SOS_MA = butter(2, [0.3, 5.0], btype="band", fs=32, output="sos")


def corrupt(d, cond, rng):
    d = {k: v.copy() for k, v in d.items()}
    n = len(d["y"])
    if cond in ("no_bvp", "eda_acc_only"):
        d["bvp"][:] = np.nan
    if cond in ("no_eda", "bvp_acc_only"):
        d["eda"][:] = np.nan
    if cond in ("no_temp", "eda_acc_only", "bvp_acc_only"):
        d["temp"][:] = np.nan
    if cond == "eda_contact_loss":  # electrode lifts: near-zero conductance with sensor noise
        d["eda"] = (0.01 + np.abs(rng.normal(0, 0.005, d["eda"].shape))).astype(np.float32)
    if cond == "bvp_motion":  # band-limited motion artifact at SNR = -3 dB
        art = sosfiltfilt(_SOS_MA, rng.normal(size=d["bvp"].shape), axis=1)
        s = np.nanstd(d["bvp"], 1, keepdims=True)
        art = art / (art.std(1, keepdims=True) + 1e-9) * s * np.sqrt(2.0)
        d["bvp"] = (d["bvp"] + art).astype(np.float32)
    return d


def tensors(d, q):
    avail = np.stack([~np.isnan(d["bvp"]).any(1), ~np.isnan(d["eda"]).any(1),
                      ~np.isnan(d["temp"]).any(1)], 1).astype(np.float32)
    b = np.nan_to_num(d["bvp"])
    b = (b - b.mean(1, keepdims=True)) / (b.std(1, keepdims=True) + 1e-6)
    e = np.log1p(np.clip(np.nan_to_num(d["eda"]), 0, None))
    e2 = np.stack([e, e - e.mean(1, keepdims=True)], 1)
    t = ((np.nan_to_num(d["temp"], nan=32.0) - 32.0) / 3.0)[:, None]
    t = t * avail[:, 2, None, None]
    a = d["acc"]
    T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    return [T(b[:, None]), T(e2), T(t), T(a), T(avail), T(q)]


def ctx3(ctx):
    # 0 rest-like (rest, amusement, meditation), 1 stress, 2 exercise
    return np.where(ctx == 1, 1, np.where((ctx == 2) | (ctx == 3), 2, 0))


def train_net(dtr, cfg, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    if not cfg["exercise"]:
        keep = ~np.isin(dtr["ctx"], [2, 3])
        dtr = subset(dtr, keep)
    q = all_sqi(dtr) if cfg["fusion"] in ("gated", "qgate") and cfg["sqi"] else np.ones((len(dtr["y"]), 3), np.float32)
    X = tensors(dtr, q)
    y = torch.tensor(dtr["y"], dtype=torch.float32)
    c = torch.tensor(ctx3(dtr["ctx"]))
    pos_w = torch.tensor((y == 0).sum().item() / max(1, (y == 1).sum().item()))
    net = WristNet(cfg["fusion"], use_sqi=cfg["sqi"])
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-3)
    n = len(y)
    for ep in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            xb = [x[idx].clone() for x in X]
            if cfg["mdrop"] > 0:  # modality dropout on BVP/EDA/TEMP
                drop = torch.rand(len(idx), 3) < cfg["mdrop"]
                xb[4] = xb[4] * (~drop)
                xb[0] *= xb[4][:, 0, None, None]
                xb[1] *= xb[4][:, 1, None, None]
                xb[2] *= xb[4][:, 2, None, None]
                xb[5] = xb[5] * xb[4]
            logit, aux, _ = net(*xb)
            loss = F.binary_cross_entropy_with_logits(logit, y[idx], pos_weight=pos_w)
            if cfg["aux"]:
                loss = loss + 0.5 * F.cross_entropy(aux, c[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net


@torch.no_grad()
def predict_net(net, d, cfg):
    q = all_sqi(d) if cfg["fusion"] in ("gated", "qgate") and cfg["sqi"] else np.ones((len(d["y"]), 3), np.float32)
    X = tensors(d, q)
    ps, ws = [], []
    for i in range(0, len(d["y"]), 1024):
        lo, _, w = net(*[x[i:i + 1024] for x in X])
        ps.append(torch.sigmoid(lo).numpy())
        if w is not None:
            ws.append(w.numpy())
    return np.concatenate(ps), (np.concatenate(ws) if ws else None)


def feat_inputs(d, q, stats):
    mu, sd = stats
    f = (d["_F"] - mu) / sd
    avail = np.stack([~np.isnan(d["bvp"]).any(1), ~np.isnan(d["eda"]).any(1),
                      ~np.isnan(d["temp"]).any(1)], 1).astype(np.float32)
    f = np.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0).clip(-6, 6)
    T = lambda x: torch.tensor(np.ascontiguousarray(x), dtype=torch.float32)
    return [T(f), T(avail), T(q)]


def train_feat(dtr, cfg, seed):
    torch.manual_seed(seed)
    if not cfg["exercise"]:
        dtr = subset(dtr, ~np.isin(dtr["ctx"], [2, 3]))
    stats = (np.nanmean(dtr["_F"], 0), np.nanstd(dtr["_F"], 0) + 1e-6)
    q = all_sqi(dtr) if cfg["fusion"] in ("gated", "qgate") and cfg["sqi"] else np.ones((len(dtr["y"]), 3), np.float32)
    X = feat_inputs(dtr, q, stats)
    y = torch.tensor(dtr["y"], dtype=torch.float32)
    c = torch.tensor(ctx3(dtr["ctx"]))
    pos_w = torch.tensor((y == 0).sum().item() / max(1, (y == 1).sum().item()))
    net = FeatNet(cfg["fusion"], use_sqi=cfg["sqi"])
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    n = len(y)
    for ep in range(cfg["epochs"]):
        net.train()
        perm = torch.randperm(n)
        for i in range(0, n, 128):
            idx = perm[i:i + 128]
            f, av, q_ = [x[idx].clone() for x in X]
            if cfg["mdrop"] > 0:
                drop = torch.rand(len(idx), 3) < cfg["mdrop"]
                av = av * (~drop)
                q_ = q_ * av
            logit, aux, _ = net(f, av, q_)
            loss = F.binary_cross_entropy_with_logits(logit, y[idx], pos_weight=pos_w)
            if cfg["aux"]:
                loss = loss + 0.5 * F.cross_entropy(aux, c[idx])
            opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    net._stats = stats
    return net


@torch.no_grad()
def predict_feat(net, d, cfg):
    q = all_sqi(d) if cfg["fusion"] in ("gated", "qgate") and cfg["sqi"] else np.ones((len(d["y"]), 3), np.float32)
    lo, _, w = net(*feat_inputs(d, q, net._stats))
    return torch.sigmoid(lo).numpy(), (w.numpy() if w is not None else None)


def train_hgb(dtr, cfg, seed):
    if not cfg["exercise"]:
        dtr = subset(dtr, ~np.isin(dtr["ctx"], [2, 3]))
    Xf = dtr["_F"]
    w = np.where(dtr["y"] == 1, (dtr["y"] == 0).sum() / max(1, (dtr["y"] == 1).sum()), 1.0)
    m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.05, random_state=seed)
    m.fit(Xf, dtr["y"], sample_weight=w)
    return m


def metrics(y, p, ctx, thr=0.5):
    task = np.isin(ctx, [0, 1, 4, 5])
    out = {}
    yt, pt = y[task], p[task]
    if len(np.unique(yt)) == 2:
        out["auroc"] = float(roc_auc_score(yt, pt))
        out["bacc"] = float(balanced_accuracy_score(yt, pt >= thr))
        out["f1"] = float(f1_score(yt, pt >= thr, average="macro"))
    ex = np.isin(ctx, [2, 3])
    if ex.any():
        out["ex_false_stress"] = float((p[ex] >= thr).mean())
        rest = ctx == 0
        out["rest_false_stress"] = float((p[rest] >= thr).mean())
    return out


MODELS = {
    "TwoStage-HGB": dict(kind="two", two_stage=True, base="HGB"),
    "TwoStage-F-Concat+MD": dict(kind="two", two_stage=True, base="F-Concat+MD"),
    "HGB+EX-noACC": dict(kind="hgb", exercise=True, no_acc=True),
    "HGB-noACC": dict(kind="hgb", exercise=False, no_acc=True),
    "F-Concat+MD+EX-noACC": dict(kind="feat", fusion="concat", sqi=False, mdrop=0.3, exercise=True, aux=True, no_acc=True),
    "F-QGate+SQI+MD+EX-noACC": dict(kind="feat", fusion="qgate", sqi=True, mdrop=0.3, exercise=True, aux=True, no_acc=True),
    "F-Concat": dict(kind="feat", fusion="concat", sqi=False, mdrop=0.0, exercise=False, aux=False),
    "F-Concat+MD": dict(kind="feat", fusion="concat", sqi=False, mdrop=0.3, exercise=False, aux=False),
    "F-Concat+EX": dict(kind="feat", fusion="concat", sqi=False, mdrop=0.0, exercise=True, aux=True),
    "F-Concat+MD+EX": dict(kind="feat", fusion="concat", sqi=False, mdrop=0.3, exercise=True, aux=True),
    "F-Gated-noSQI+MD+EX": dict(kind="feat", fusion="gated", sqi=False, mdrop=0.3, exercise=True, aux=True),
    "F-Gated+SQI+MD (no EX)": dict(kind="feat", fusion="gated", sqi=True, mdrop=0.3, exercise=False, aux=False),
    "F-QGate+SQI+MD+EX": dict(kind="feat", fusion="qgate", sqi=True, mdrop=0.3, exercise=True, aux=True),
    "F-QGate-noSQI+MD+EX": dict(kind="feat", fusion="qgate", sqi=False, mdrop=0.3, exercise=True, aux=True),
    "F-Proposed": dict(kind="feat", fusion="gated", sqi=True, mdrop=0.3, exercise=True, aux=True),
    "HGB": dict(kind="hgb", exercise=False),
    "HGB+EX": dict(kind="hgb", exercise=True),
    "Concat": dict(kind="net", fusion="concat", sqi=False, mdrop=0.0, exercise=False, aux=False),
    "Concat+MD": dict(kind="net", fusion="concat", sqi=False, mdrop=0.3, exercise=False, aux=False),
    "Concat+MD+EX": dict(kind="net", fusion="concat", sqi=False, mdrop=0.3, exercise=True, aux=True),
    "Gated-noSQI+MD+EX": dict(kind="net", fusion="gated", sqi=False, mdrop=0.3, exercise=True, aux=True),
    "Gated+MD (no EX)": dict(kind="net", fusion="gated", sqi=True, mdrop=0.3, exercise=False, aux=False),
    "Proposed (Gated+SQI+MD+EX)": dict(kind="net", fusion="gated", sqi=True, mdrop=0.3, exercise=True, aux=True),
}


def drop_acc(d):
    d = dict(d)
    F_ = d["_F"].copy(); F_[:, 15:18] = np.nan; d["_F"] = F_
    d["acc"] = np.zeros_like(d["acc"])
    return d


def fit_predict(name, cfg, dtr, dte_by_cond, seed):
    res = {}
    if cfg.get("no_acc"):
        dtr = drop_acc(dtr)
        dte_by_cond = {c: drop_acc(v) for c, v in dte_by_cond.items()}
    if cfg.get("two_stage"):
        # stage 2: motion-only exercise detector (ACC features), trained on all training windows
        ex = np.isin(dtr["ctx"], [2, 3]).astype(int)
        A = dtr["_F"][:, 15:18]
        w = np.where(ex == 1, (ex == 0).sum() / max(1, ex.sum()), 1.0)
        g = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, random_state=seed).fit(A, ex, sample_weight=w)
        base = dict(MODELS[cfg["base"]]); base["epochs"] = cfg.get("epochs", 30)
        r = fit_predict(cfg["base"], base, dtr, dte_by_cond, seed)
        for cond, dte in dte_by_cond.items():
            pe = g.predict_proba(dte["_F"][:, 15:18])[:, 1]
            res[cond] = (r[cond][0] * (1 - pe), None)
        return res
    if cfg["kind"] == "hgb":
        m = train_hgb(dtr, cfg, seed)
        for cond, dte in dte_by_cond.items():
            res[cond] = (m.predict_proba(dte["_F"])[:, 1], None)
    elif cfg["kind"] == "feat":
        net = train_feat(dtr, cfg, seed)
        for cond, dte in dte_by_cond.items():
            res[cond] = predict_feat(net, dte, cfg)
    else:
        net = train_net(dtr, cfg, seed)
        for cond, dte in dte_by_cond.items():
            res[cond] = predict_net(net, dte, cfg)
    return res


def with_feats(d, cache=None):
    d["_F"] = features(d)
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--folds", type=int, default=9)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--exp", default="cv,xd")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(0)
    pn = load(os.path.join(a.data, "physionet.npz"))
    wz = load(os.path.join(a.data, "wesad.npz"))
    models = a.models.split(",")
    t0 = time.time()
    # precompute corrupted copies + features once
    def conds_for(d, seed=0, tag=""):
        r = np.random.default_rng(seed)
        out = {}
        for c in CONDS:
            dc = corrupt(d, c, r)
            fp = os.path.join(a.data, f"feat_{tag}_{c}.npy")
            if os.path.exists(fp):
                dc["_F"] = np.load(fp)
            else:
                dc["_F"] = features(dc)
                np.save(fp, dc["_F"])
            out[c] = dc
        return out
    pnC = conds_for(pn, 0, "pn")
    pn["_F"] = pnC["full"]["_F"]
    print("features ready", round(time.time() - t0), "s", flush=True)
    if "cv" in a.exp:
        subj = pn["subj"]
        gkf = GroupKFold(n_splits=a.folds)
        for f, (tr, te) in enumerate(gkf.split(subj, groups=subj)):
            fp = os.path.join(a.out, f"cv_fold{f}.npz")
            if os.path.exists(fp):
                continue
            preds = {"te": te}
            dtr = subset(pn, tr)
            dte = {c: subset(pnC[c], te) for c in CONDS}
            for name in models:
                cfg = dict(MODELS[name]); cfg["epochs"] = a.epochs
                for s in range(a.seeds):
                    r = fit_predict(name, cfg, dtr, dte, s)
                    for c, (p, w) in r.items():
                        preds[f"{name}|{s}|{c}"] = p
                        if w is not None:
                            preds[f"{name}|{s}|{c}|w"] = w
            np.savez_compressed(fp + ".tmp.npz", **preds)
            os.replace(fp + ".tmp.npz", fp)
            print("fold", f, "done", round(time.time() - t0), "s", flush=True)
    if "xd" in a.exp:
        wzC = conds_for(wz, 1, "wz")
        fp = os.path.join(a.out, "xd_preds.npz")
        out = dict(np.load(fp)) if os.path.exists(fp) else {}
        for name in models:
            if f"{name}|0|full" in out:
                continue
            cfg = dict(MODELS[name]); cfg["epochs"] = a.epochs
            for s in range(a.seeds):
                r = fit_predict(name, cfg, pn, wzC, s)
                for c, (p, w) in r.items():
                    out[f"{name}|{s}|{c}"] = p
            np.savez_compressed(fp + ".tmp.npz", **out)
            os.replace(fp + ".tmp.npz", fp)
            print("xd", name, round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
