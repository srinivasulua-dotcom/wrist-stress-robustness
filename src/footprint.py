"""Parameter count and single-window CPU latency (1 thread) for each network."""
import time, json, numpy as np, torch
from model import WristNet, FeatNet
from features import features
from sqi import all_sqi
from run import load, subset

torch.set_num_threads(1)
d = load("../data/physionet.npz")
one = subset(d, np.arange(200))
out = {}
t = time.perf_counter(); F = features(one); out["feature_extraction_ms_per_window"] = (time.perf_counter() - t) / 200 * 1e3
t = time.perf_counter(); all_sqi(one); out["sqi_ms_per_window"] = (time.perf_counter() - t) / 200 * 1e3
for name, net, inp in [
    ("FeatNet-qgate", FeatNet("qgate"), (torch.zeros(1, 18), torch.ones(1, 3), torch.ones(1, 3))),
    ("FeatNet-concat", FeatNet("concat"), (torch.zeros(1, 18), torch.ones(1, 3), torch.ones(1, 3))),
    ("CNN-concat", WristNet("concat"), (torch.zeros(1, 1, 960), torch.zeros(1, 2, 120), torch.zeros(1, 1, 120), torch.zeros(1, 3, 960), torch.ones(1, 3), torch.ones(1, 3))),
]:
    net.eval()
    with torch.no_grad():
        for _ in range(20): net(*inp)
        t = time.perf_counter()
        for _ in range(500): net(*inp)
        lat = (time.perf_counter() - t) / 500 * 1e3
    out[name] = {"params": int(sum(p.numel() for p in net.parameters())), "cpu_ms_per_window": lat}
print(json.dumps(out, indent=1))
json.dump(out, open("../results/footprint.json", "w"), indent=1)
