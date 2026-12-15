"""Window extraction for the PhysioNet stress/exercise dataset (Hongn et al., 2025)
and WESAD (Schmidt et al., 2018), wrist Empatica E4 signals only.

Output per dataset: an .npz with arrays
  bvp  (N, 960)   BVP resampled to 32 Hz, 30 s
  eda  (N, 120)   EDA 4 Hz (uS)
  temp (N, 120)   skin temperature 4 Hz (C)
  acc  (N, 3, 960) accelerometer 32 Hz (g)
  y    (N,)  1 = stress, 0 = non-stress
  ctx  (N,)  0 = rest/baseline, 1 = stress task, 2 = aerobic, 3 = anaerobic, 4 = amusement, 5 = meditation
  subj (N,)  subject id string
"""
import argparse, os, pickle
import numpy as np, pandas as pd
from scipy.signal import resample_poly

WIN_S = 30
FS = {"bvp": 32, "eda": 4, "temp": 4, "acc": 32}


def read_e4(path):
    df = pd.read_csv(path, header=None)
    start = pd.Timestamp(df.iloc[0, 0])
    fs = float(df.iloc[1, 0])
    x = df.iloc[2:].to_numpy(dtype=float)
    return start, fs, x


def read_tags(path, start):
    try:
        t = pd.read_csv(path, header=None)[0]
    except pd.errors.EmptyDataError:
        return []
    return [(pd.Timestamp(v) - start).total_seconds() for v in t]


def windows_from_session(sig, segs, step_s):
    """sig: dict of arrays at FS rates; segs: list of (t0, t1, y, ctx)."""
    out = []
    for t0, t1, y, ctx in segs:
        t = t0
        while t + WIN_S <= t1:
            w = {}
            ok = True
            for k, fs in FS.items():
                a, b = int(round(t * fs)), int(round(t * fs)) + WIN_S * fs
                if b > len(sig[k]):
                    ok = False
                    break
                w[k] = sig[k][a:b]
            if ok:
                out.append((w, y, ctx))
            t += step_s
    return out


# ---------------- PhysioNet wearable-device-dataset ----------------
# Tag rows (0-based, as in tags.csv). Task spans follow the dataset's own
# notebook (Wearable_Dataset.ipynb, which prepends the start time, so its
# index k corresponds to row k-1 here).
V1_STRESS = [(2, 3), (4, 5), (6, 7), (8, 9), (10, 11)]  # Stroop, TMCT, real op., opposite op., subtract
V1_REST = [(0, 1), (3, 4), (5, 6)]                      # baseline, first rest, second rest
V2_STRESS = [(1, 2), (3, 4), (5, 6), (7, 8)]            # TMCT, real op., opposite op., subtract
V2_REST = [(0, 1), (2, 3), (6, 7)]                      # baseline, first rest, second rest
# Recordings with known invalid channels (data_constraints.txt)
INVALID = {("STRESS", "f07"): ["bvp", "temp"]}


def load_pn_session(folder):
    sig, start0 = {}, None
    for name, key in [("BVP", "bvp"), ("EDA", "eda"), ("TEMP", "temp"), ("ACC", "acc")]:
        start, fs, x = read_e4(os.path.join(folder, name + ".csv"))
        start0 = start0 or start
        if key == "acc":
            x = x / 64.0  # 1/64 g units
            x = x.T
        else:
            x = x[:, 0]
        target = FS[key]
        if fs != target:
            x = resample_poly(x, int(target), int(fs), axis=-1)
        sig[key] = x
    sig["acc"] = sig["acc"]
    return sig, start0


def acc_len_fix(sig):
    sig["acc"] = sig["acc"].T  # (T,3) for slicing
    return sig


def prep_physionet(root):
    base = os.path.join(root, "Wearable_Dataset")
    rows = []
    for sess in ["STRESS", "AEROBIC", "ANAEROBIC"]:
        for sid in sorted(os.listdir(os.path.join(base, sess))):
            folder = os.path.join(base, sess, sid)
            subj = sid.split("_")[0]
            if sess == "STRESS" and subj == "S02":
                # duplicated samples; truncate at the documented duplication start
                pass
            sig, start = load_pn_session(folder)
            if sess == "STRESS" and subj == "S02":
                sig["bvp"] = sig["bvp"][: (99091 - 3) // 2]
                sig["eda"] = sig["eda"][: 6195 - 3]
                sig["temp"] = sig["temp"][: 6195 - 3]
                sig["acc"] = sig["acc"][:, : (49545 - 3) // 1]
            sig = acc_len_fix(sig)
            tags = read_tags(os.path.join(folder, "tags.csv"), start)
            dur = len(sig["eda"]) / 4.0
            segs = []
            if sess == "STRESS":
                if subj == "f14":
                    continue  # split recording; tag alignment across files is ambiguous -> excluded
                v1 = subj.startswith("S")
                need = 12 if v1 else 9
                if len(tags) < need:
                    print("skip (tags)", sess, sid, len(tags))
                    continue
                for a, b in (V1_STRESS if v1 else V2_STRESS):
                    segs.append((tags[a], tags[b], 1, 1))
                for a, b in (V1_REST if v1 else V2_REST):
                    segs.append((tags[a], tags[b], 0, 0))
                step = 5
            else:
                # whole exercise session after the first tag (or 60 s), labelled non-stress
                t0 = tags[0] if tags else 60.0
                segs.append((t0, dur, 0, 2 if sess == "AEROBIC" else 3))
                step = 15
            for w, y, ctx in windows_from_session(sig, segs, step):
                if (sess, subj) in INVALID:
                    for k in INVALID[(sess, subj)]:
                        w[k] = np.full_like(w[k], np.nan)
                rows.append((w, y, ctx, subj, sess))
    return rows


# ---------------- WESAD ----------------
WESAD_CTX = {1: (0, 0), 2: (1, 1), 3: (0, 4), 4: (0, 5)}


def prep_wesad(root):
    rows = []
    for sid in sorted(os.listdir(root)):
        p = os.path.join(root, sid, sid + ".pkl")
        if not os.path.exists(p):
            continue
        d = pickle.load(open(p, "rb"), encoding="latin1")
        wr = d["signal"]["wrist"]
        sig = {
            "bvp": resample_poly(wr["BVP"][:, 0], 1, 2),
            "eda": wr["EDA"][:, 0],
            "temp": wr["TEMP"][:, 0],
            "acc": (wr["ACC"] / 64.0),  # (T,3), 32 Hz, 1/64 g
        }
        lab = d["label"]  # 700 Hz
        # contiguous label segments
        segs = []
        change = np.flatnonzero(np.diff(lab)) + 1
        starts = np.r_[0, change]
        ends = np.r_[change, len(lab)]
        for s, e in zip(starts, ends):
            l = int(lab[s])
            if l in WESAD_CTX:
                y, ctx = WESAD_CTX[l]
                segs.append((s / 700.0, e / 700.0, y, ctx))
        for w, y, ctx in windows_from_session(sig, segs, 5):
            rows.append((w, y, ctx, sid, "WESAD"))
    return rows


def save(rows, out):
    bvp = np.stack([r[0]["bvp"] for r in rows]).astype(np.float32)
    eda = np.stack([r[0]["eda"] for r in rows]).astype(np.float32)
    temp = np.stack([r[0]["temp"] for r in rows]).astype(np.float32)
    acc = np.stack([r[0]["acc"].T for r in rows]).astype(np.float32)
    y = np.array([r[1] for r in rows], dtype=np.int64)
    ctx = np.array([r[2] for r in rows], dtype=np.int64)
    subj = np.array([r[3] for r in rows])
    sess = np.array([r[4] for r in rows])
    np.savez_compressed(out, bvp=bvp, eda=eda, temp=temp, acc=acc, y=y, ctx=ctx, subj=subj, sess=sess)
    print(out, len(y), "windows;", "subjects", len(set(subj)), "ctx counts", np.bincount(ctx))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--physionet")
    ap.add_argument("--wesad")
    ap.add_argument("--out", default="data")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if a.physionet:
        save(prep_physionet(a.physionet), os.path.join(a.out, "physionet.npz"))
    if a.wesad:
        save(prep_wesad(a.wesad), os.path.join(a.out, "wesad.npz"))
