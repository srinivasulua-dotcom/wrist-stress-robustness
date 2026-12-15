"""Handcrafted wrist features for the feature-based baselines."""
import numpy as np
from scipy.signal import butter, sosfiltfilt, find_peaks
from scipy.stats import linregress

_SOS = butter(3, [0.5, 4.0], btype="band", fs=32, output="sos")
_SOS_EDA = butter(2, 1.0, btype="low", fs=4, output="sos")


def _bvp_feats(x):
    if np.isnan(x).any() or np.std(x) < 1e-6:
        return [np.nan] * 6
    y = sosfiltfilt(_SOS, x)
    pk, _ = find_peaks(y, distance=32 * 0.33, prominence=0.3 * np.std(y))
    if len(pk) < 4:
        return [np.nan] * 4 + [np.std(y), np.nan]
    ibi = np.diff(pk) / 32.0
    ibi = ibi[(ibi > 0.3) & (ibi < 1.6)]
    if len(ibi) < 3:
        return [np.nan] * 4 + [np.std(y), np.nan]
    hr = 60 / ibi.mean()
    sdnn = ibi.std()
    rmssd = np.sqrt(np.mean(np.diff(ibi) ** 2))
    pnn50 = np.mean(np.abs(np.diff(ibi)) > 0.05)
    amp = np.median(y[pk])
    return [hr, sdnn, rmssd, pnn50, np.std(y), amp]


def _eda_feats(x):
    if np.isnan(x).any():
        return [np.nan] * 6
    y = sosfiltfilt(_SOS_EDA, x) if len(x) > 15 else x
    slope = linregress(np.arange(len(y)) / 4.0, y).slope
    d = np.diff(y)
    pk, _ = find_peaks(y, prominence=0.01)
    return [y.mean(), y.std(), slope, y.max() - y.min(), len(pk), np.mean(d > 0)]


def _temp_feats(x):
    if np.isnan(x).any():
        return [np.nan] * 3
    return [x.mean(), x.std(), linregress(np.arange(len(x)) / 4.0, x).slope]


def _acc_feats(a):
    m = np.sqrt((a ** 2).sum(0))
    return [m.mean(), m.std(), np.abs(np.diff(m)).mean()]


NAMES = (["hr", "sdnn", "rmssd", "pnn50", "bvp_std", "bvp_amp"]
         + ["eda_mean", "eda_std", "eda_slope", "eda_range", "eda_npk", "eda_rise"]
         + ["temp_mean", "temp_std", "temp_slope"]
         + ["acc_mean", "acc_std", "acc_jerk"])


def features(d, use_acc=True):
    F = []
    for i in range(len(d["y"]) if "y" in d else len(d["bvp"])):
        f = _bvp_feats(d["bvp"][i]) + _eda_feats(d["eda"][i]) + _temp_feats(d["temp"][i])
        if use_acc:
            f += _acc_feats(d["acc"][i])
        F.append(f)
    return np.asarray(F, dtype=np.float32)
