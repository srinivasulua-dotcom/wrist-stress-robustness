"""LaTeX tables for the manuscript, generated from summary.json and footprint.json."""
import json, sys
from tables import L, nparams
from model import FeatNet, WristNet
res = sys.argv[1] if len(sys.argv) > 1 else "../results/main"
S = json.load(open(f"{res}/summary.json")); cv, xd = S["cv"], S["xd"]
fp = json.load(open("../results/footprint.json"))
f = lambda v: f"{v['mean']:.2f} $\\pm$ {v['sd']:.2f}"
lab = lambda m: L[m].replace("+", "+\\allowbreak ")
conds = ["full", "no_temp", "no_eda", "eda_contact_loss", "no_bvp", "bvp_motion", "eda_acc_only", "bvp_acc_only"]
cn = ["All", "No TEMP", "No EDA", "EDA contact loss", "No BVP", "BVP motion", "EDA + ACC", "BVP + ACC"]
groups = [["HGB", "HGB-noACC", "HGB+EX", "HGB+EX-noACC", "TwoStage-HGB"],
          ["F-Concat", "F-Concat+MD", "F-Concat+EX", "F-Concat+MD+EX", "F-Concat+MD+EX-noACC", "TwoStage-F-Concat+MD"],
          ["F-QGate-noSQI+MD+EX", "F-QGate+SQI+MD+EX", "F-QGate+SQI+MD+EX-noACC"], ["Concat", "Concat+MD+EX"]]
o = []
o.append(r"""\begin{table}[htbp]
\caption{\label{tab:main}Subject-wise cross-validation on the PhysioNet data with all sensors present. Values are mean $\pm$ SD across participants (35 for the task metrics, 31 for exercise). False-stress rates are the fractions of rest or exercise windows classified as stress at a threshold of 0.5.}
\begin{tabular}{@{}p{42mm}ccccc@{}}
\hline
Model & AUROC & Balanced acc. & Macro-F1 & Rest false-stress & Exercise false-stress \\
\hline""")
for gi, g in enumerate(groups):
    for m in g:
        v = cv[f"{m}|full"]
        o.append(f"{L[m]} & {f(v['auroc'])} & {f(v['bacc'])} & {f(v['f1'])} & {f(v['rest_false_stress'])} & {f(v['ex_false_stress'])} \\\\")
    if gi < len(groups) - 1:
        o.append(r"\hline")
o.append(r"""\hline
\end{tabular}
\end{table}
""")
for name, src, cap, extra in [
    ("cond", cv, r"Mean AUROC across participants under each sensor condition (PhysioNet cross-validation).", False),
    ("xd", xd, r"Transfer to WESAD after training on all PhysioNet participants: mean AUROC over three seeds for each sensor condition, and balanced accuracy with all sensors.", True)]:
    o.append(r"\begin{table}[htbp]" + "\n" + r"\caption{\label{tab:" + name + "}" + cap + "}")
    o.append(r"\begin{tabular}{@{}p{40mm}" + "c" * (len(cn) + (1 if extra else 0)) + "@{}}\n\\hline")
    hdr = ["\\shortstack{" + c.replace(" ", "\\\\") + "}" for c in cn]
    o.append("Model & " + " & ".join(hdr) + (" & \\shortstack{Bal.\\\\acc.}" if extra else "") + " \\\\\n\\hline")
    for gi, g in enumerate(groups):
        for m in g:
            get = (lambda c: cv[f"{m}|{c}"]["auroc"]["mean"]) if not extra else (lambda c: xd[f"{m}|{c}"]["auroc"][0])
            row = f"{L[m]} & " + " & ".join(f"{get(c):.2f}" for c in conds)
            if extra:
                row += f" & {xd[f'{m}|full']['bacc'][0]:.2f}"
            o.append(row + " \\\\")
        if gi < len(groups) - 1:
            o.append(r"\hline")
    o.append("\\hline\n\\end{tabular}\n\\end{table}\n")
o.append(r"""\begin{table}[htbp]
\caption{\label{tab:fp}Model size and single-window inference time on one CPU thread (the training-only auxiliary head is excluded).}
\begin{tabular}{@{}lcc@{}}
\hline
Component & Parameters & Time per 30 s window \\
\hline""")
o.append(f"Feature extraction (18 features) & -- & {fp['feature_extraction_ms_per_window']:.2f} ms \\\\")
o.append(f"Signal quality indices & -- & {fp['sqi_ms_per_window']:.3f} ms \\\\")
o.append(f"F-Concat network & {nparams(FeatNet('concat'), ['gate','score','mod_emb','aux']):,} & {fp['FeatNet-concat']['cpu_ms_per_window']:.2f} ms \\\\".replace(",", "\\,"))
o.append(f"F-QGate network & {nparams(FeatNet('qgate'), ['score','mod_emb','aux']):,} & {fp['FeatNet-qgate']['cpu_ms_per_window']:.2f} ms \\\\".replace(",", "\\,"))
o.append(f"CNN-Concat network & {nparams(WristNet('concat'), ['score','mod_emb','aux']):,} & {fp['CNN-concat']['cpu_ms_per_window']:.2f} ms \\\\".replace(",", "\\,"))
o.append("\\hline\n\\end{tabular}\n\\end{table}\n")
open(f"{res}/tables.tex", "w").write("\n".join(o))
print("ok")
