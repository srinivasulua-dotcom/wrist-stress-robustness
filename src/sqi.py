"""Signal quality indices (SQI) for wrist E4 windows, computed only from the signals.

q in [0, 1]; 0 = unusable / absent.
"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

_SOS_BVP = butter(3, [0.5, 4.0], btype="band", fs=32, output="sos")


def bvp_sqi(bvp):
    """Spectral concentration of the cardiac component (0.7-3.5 Hz peak +/- 0.2 Hz
    and its 2nd harmonic) relative to 0.5-8 Hz power. bvp: (N, 960) at 32 Hz."""
    q = np.zeros(len(bvp), dtype=np.float32)
    ok = ~np.isnan(bvp).any(1) & (np.nanstd(bvp, 1) > 1e-6)
    if ok.any():
        f, p = welch(bvp[ok], fs=32, nperseg=256, axis=-1)
        band = (f >= 0.5) & (f <= 8)
        hr = (f >= 0.7) & (f <= 3.5)
        tot = p[:, band].sum(1) + 1e-12
        fpk = f[hr][np.argmax(p[:, hr], 1)]
        num = np.zeros_like(tot)
        for h in (1, 2):
            m = np.abs(f[None, :] - h * fpk[:, None]) <= 0.2
            num += (p * m).sum(1)
        conc = num / tot
        q[ok] = np.clip((conc - 0.2) / 0.5, 0, 1)
    return q


def eda_sqi(eda):
    """Contact and artifact check. eda: (N, 120) at 4 Hz in uS."""
    q = np.zeros(len(eda), dtype=np.float32)
    ok = ~np.isnan(eda).any(1)
    e = eda[ok]
    med = np.median(e, 1)
    contact = med > 0.05
    jumps = (np.abs(np.diff(e, axis=1)) > 0.5).mean(1)  # >0.5 uS in 0.25 s is non-physiological
    out_of_range = (e.max(1) > 60) | (e.min(1) < 0)
    qq = np.clip(1 - 10 * jumps, 0, 1) * contact * (~out_of_range)
    q[ok] = qq
    return q


def temp_sqi(temp):
    q = np.zeros(len(temp), dtype=np.float32)
    ok = ~np.isnan(temp).any(1)
    t = temp[ok]
    med = np.median(t, 1)
    q[ok] = ((med >= 25) & (med <= 40) & (np.std(t, 1) < 1.0)).astype(np.float32)
    return q


def all_sqi(d):
    return np.stack([bvp_sqi(d["bvp"]), eda_sqi(d["eda"]), temp_sqi(d["temp"])], 1)
