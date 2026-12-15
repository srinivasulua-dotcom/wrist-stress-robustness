"""Write manuscript tables (markdown) from summary.json and footprint."""
import json, sys
import numpy as np
import torch
from model import FeatNet, WristNet

res = sys.argv[1] if len(sys.argv) > 1 else "../results/main"
S = json.load(open(f"{res}/summary.json"))
cv, xd = S["cv"], S["xd"]
L = {"HGB": "HGB", "HGB-noACC": "HGB, no ACC", "HGB+EX": "HGB +EX", "HGB+EX-noACC": "HGB +EX, no ACC",
     "TwoStage-HGB": "HGB + motion veto", "F-Concat": "F-Concat", "F-Concat+MD": "F-Concat +MD",
     "F-Concat+EX": "F-Concat +EX", "F-Concat+MD+EX": "F-Concat +MD +EX", "F-Concat+MD+EX-noACC": "F-Concat +MD +EX, no ACC",
     "TwoStage-F-Concat+MD": "F-Concat +MD + motion veto", "F-QGate-noSQI+MD+EX": "F-QGate (no SQI) +MD +EX",
     "F-QGate+SQI+MD+EX": "F-QGate (SQI) +MD +EX", "F-QGate+SQI+MD+EX-noACC": "F-QGate (SQI) +MD +EX, no ACC",
     "Concat": "CNN-Concat", "Concat+MD+EX": "CNN-Concat +MD +EX"}
f = lambda v: f"{v['mean']:.2f} ± {v['sd']:.2f}"
out = []
out.append("**Table 1.** Subject-wise cross-validation on the PhysioNet data with all sensors present. Values are mean ± SD across participants (35 for the task metrics, 31 for exercise). Rest and exercise false-stress rates are the fractions of windows classified as stress at a threshold of 0.5.\n")
out.append("| Model | AUROC | Balanced acc. | Macro-F1 | Rest false-stress | Exercise false-stress |")
out.append("|---|---|---|---|---|---|")
for m in L:
    if f"{m}|full" in cv:
        v = cv[f"{m}|full"]
        out.append(f"| {L[m]} | {f(v['auroc'])} | {f(v['bacc'])} | {f(v['f1'])} | {f(v['rest_false_stress'])} | {f(v['ex_false_stress'])} |")
conds = ["full", "no_temp", "no_eda", "eda_contact_loss", "no_bvp", "bvp_motion", "eda_acc_only", "bvp_acc_only"]
cn = ["All", "No TEMP", "No EDA", "EDA contact loss", "No BVP", "BVP motion", "EDA + ACC", "BVP + ACC"]
out.append("\n**Table 2.** Mean AUROC across participants under each sensor condition (PhysioNet cross-validation).\n")
out.append("| Model | " + " | ".join(cn) + " |")
out.append("|---|" + "---|" * len(cn))
for m in L:
    if f"{m}|full" in cv:
        out.append(f"| {L[m]} | " + " | ".join(f"{cv[f'{m}|{c}']['auroc']['mean']:.2f}" for c in conds) + " |")
out.append("\n**Table 3.** Transfer to WESAD (trained on all PhysioNet participants). AUROC, mean ± SD over three seeds (HGB is deterministic apart from its seed).\n")
out.append("| Model | " + " | ".join(cn) + " | Balanced acc. (all) |")
out.append("|---|" + "---|" * (len(cn) + 1))
for m in L:
    if f"{m}|full" in xd:
        out.append(f"| {L[m]} | " + " | ".join(f"{xd[f'{m}|{c}']['auroc'][0]:.2f}" for c in conds) + f" | {xd[f'{m}|full']['bacc'][0]:.2f} |")


def nparams(net, skip):
    return sum(p.numel() for n, p in net.named_parameters() if not any(n.startswith(s) for s in skip))

fp = json.load(open("../results/footprint.json"))
out.append("\n**Table 4.** Model size and single-window inference time on one CPU thread (training-only auxiliary head excluded).\n")
out.append("| Component | Parameters | Time per 30 s window |")
out.append("|---|---|---|")
out.append(f"| Feature extraction (18 features) | – | {fp['feature_extraction_ms_per_window']:.2f} ms |")
out.append(f"| Signal quality indices | – | {fp['sqi_ms_per_window']:.3f} ms |")
out.append(f"| F-Concat network | {nparams(FeatNet('concat'), ['gate', 'score', 'mod_emb', 'aux'])} | {fp['FeatNet-concat']['cpu_ms_per_window']:.2f} ms |")
out.append(f"| F-QGate network | {nparams(FeatNet('qgate'), ['score', 'mod_emb', 'aux'])} | {fp['FeatNet-qgate']['cpu_ms_per_window']:.2f} ms |")
out.append(f"| CNN-Concat network | {nparams(WristNet('concat'), ['score', 'mod_emb', 'aux'])} | {fp['CNN-concat']['cpu_ms_per_window']:.2f} ms |")
open(f"{res}/tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
