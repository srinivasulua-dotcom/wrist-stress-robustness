**Table 1.** Subject-wise cross-validation on the PhysioNet data with all sensors present. Values are mean ± SD across participants (35 for the task metrics, 31 for exercise). Rest and exercise false-stress rates are the fractions of windows classified as stress at a threshold of 0.5.

| Model | AUROC | Balanced acc. | Macro-F1 | Rest false-stress | Exercise false-stress |
|---|---|---|---|---|---|
| HGB | 0.80 ± 0.16 | 0.67 ± 0.16 | 0.65 ± 0.17 | 0.08 ± 0.09 | 0.72 ± 0.17 |
| HGB, no ACC | 0.77 ± 0.20 | 0.67 ± 0.15 | 0.65 ± 0.17 | 0.09 ± 0.11 | 0.74 ± 0.15 |
| HGB +EX | 0.74 ± 0.17 | 0.63 ± 0.14 | 0.61 ± 0.16 | 0.06 ± 0.09 | 0.01 ± 0.01 |
| HGB +EX, no ACC | 0.69 ± 0.19 | 0.58 ± 0.11 | 0.57 ± 0.13 | 0.06 ± 0.07 | 0.05 ± 0.09 |
| HGB + motion veto | 0.79 ± 0.16 | 0.67 ± 0.17 | 0.65 ± 0.18 | 0.06 ± 0.07 | 0.05 ± 0.04 |
| F-Concat | 0.79 ± 0.16 | 0.69 ± 0.14 | 0.63 ± 0.15 | 0.21 ± 0.18 | 0.75 ± 0.14 |
| F-Concat +MD | 0.79 ± 0.16 | 0.68 ± 0.14 | 0.62 ± 0.15 | 0.23 ± 0.20 | 0.80 ± 0.13 |
| F-Concat +EX | 0.75 ± 0.20 | 0.66 ± 0.15 | 0.59 ± 0.17 | 0.28 ± 0.23 | 0.04 ± 0.04 |
| F-Concat +MD +EX | 0.78 ± 0.18 | 0.68 ± 0.14 | 0.59 ± 0.16 | 0.31 ± 0.23 | 0.04 ± 0.06 |
| F-Concat +MD +EX, no ACC | 0.74 ± 0.19 | 0.66 ± 0.13 | 0.57 ± 0.16 | 0.32 ± 0.23 | 0.13 ± 0.15 |
| F-Concat +MD + motion veto | 0.78 ± 0.17 | 0.69 ± 0.14 | 0.64 ± 0.14 | 0.17 ± 0.15 | 0.05 ± 0.04 |
| F-QGate (no SQI) +MD +EX | 0.76 ± 0.19 | 0.67 ± 0.14 | 0.58 ± 0.15 | 0.32 ± 0.22 | 0.04 ± 0.05 |
| F-QGate (SQI) +MD +EX | 0.76 ± 0.19 | 0.66 ± 0.14 | 0.57 ± 0.15 | 0.33 ± 0.23 | 0.05 ± 0.05 |
| F-QGate (SQI) +MD +EX, no ACC | 0.74 ± 0.20 | 0.65 ± 0.13 | 0.56 ± 0.16 | 0.33 ± 0.21 | 0.14 ± 0.15 |
| CNN-Concat | 0.78 ± 0.15 | 0.66 ± 0.12 | 0.61 ± 0.14 | 0.21 ± 0.20 | 0.40 ± 0.20 |
| CNN-Concat +MD +EX | 0.77 ± 0.13 | 0.66 ± 0.11 | 0.60 ± 0.13 | 0.20 ± 0.20 | 0.04 ± 0.06 |

**Table 2.** Mean AUROC across participants under each sensor condition (PhysioNet cross-validation).

| Model | All | No TEMP | No EDA | EDA contact loss | No BVP | BVP motion | EDA + ACC | BVP + ACC |
|---|---|---|---|---|---|---|---|---|
| HGB | 0.80 | 0.78 | 0.75 | 0.69 | 0.72 | 0.69 | 0.72 | 0.70 |
| HGB, no ACC | 0.77 | 0.74 | 0.74 | 0.63 | 0.65 | 0.65 | 0.69 | 0.67 |
| HGB +EX | 0.74 | 0.71 | 0.72 | 0.65 | 0.63 | 0.63 | 0.65 | 0.67 |
| HGB +EX, no ACC | 0.69 | 0.68 | 0.65 | 0.54 | 0.58 | 0.56 | 0.62 | 0.63 |
| HGB + motion veto | 0.79 | 0.76 | 0.74 | 0.67 | 0.70 | 0.68 | 0.71 | 0.69 |
| F-Concat | 0.79 | 0.80 | 0.75 | 0.72 | 0.68 | 0.72 | 0.71 | 0.74 |
| F-Concat +MD | 0.79 | 0.79 | 0.72 | 0.70 | 0.69 | 0.73 | 0.70 | 0.71 |
| F-Concat +EX | 0.75 | 0.73 | 0.70 | 0.68 | 0.68 | 0.67 | 0.69 | 0.67 |
| F-Concat +MD +EX | 0.78 | 0.77 | 0.71 | 0.69 | 0.69 | 0.66 | 0.70 | 0.70 |
| F-Concat +MD +EX, no ACC | 0.74 | 0.73 | 0.67 | 0.66 | 0.67 | 0.56 | 0.67 | 0.64 |
| F-Concat +MD + motion veto | 0.78 | 0.78 | 0.71 | 0.68 | 0.69 | 0.71 | 0.69 | 0.70 |
| F-QGate (no SQI) +MD +EX | 0.76 | 0.76 | 0.70 | 0.68 | 0.69 | 0.67 | 0.70 | 0.68 |
| F-QGate (SQI) +MD +EX | 0.76 | 0.75 | 0.70 | 0.70 | 0.68 | 0.68 | 0.69 | 0.69 |
| F-QGate (SQI) +MD +EX, no ACC | 0.74 | 0.73 | 0.65 | 0.65 | 0.66 | 0.58 | 0.66 | 0.62 |
| CNN-Concat | 0.78 | 0.79 | 0.77 | 0.76 | 0.67 | 0.62 | 0.67 | 0.78 |
| CNN-Concat +MD +EX | 0.77 | 0.77 | 0.75 | 0.75 | 0.73 | 0.57 | 0.72 | 0.75 |

**Table 3.** Transfer to WESAD (trained on all PhysioNet participants). AUROC, mean ± SD over three seeds (HGB is deterministic apart from its seed).

| Model | All | No TEMP | No EDA | EDA contact loss | No BVP | BVP motion | EDA + ACC | BVP + ACC | Balanced acc. (all) |
|---|---|---|---|---|---|---|---|---|---|
| HGB | 0.87 | 0.74 | 0.73 | 0.60 | 0.71 | 0.80 | 0.54 | 0.60 | 0.74 |
| HGB, no ACC | 0.84 | 0.72 | 0.72 | 0.65 | 0.73 | 0.76 | 0.60 | 0.59 | 0.72 |
| HGB +EX | 0.58 | 0.36 | 0.49 | 0.50 | 0.29 | 0.30 | 0.22 | 0.27 | 0.55 |
| HGB +EX, no ACC | 0.64 | 0.54 | 0.49 | 0.55 | 0.54 | 0.42 | 0.40 | 0.39 | 0.56 |
| HGB + motion veto | 0.66 | 0.52 | 0.52 | 0.45 | 0.46 | 0.47 | 0.33 | 0.41 | 0.58 |
| F-Concat | 0.79 | 0.83 | 0.67 | 0.61 | 0.54 | 0.66 | 0.54 | 0.68 | 0.71 |
| F-Concat +MD | 0.86 | 0.85 | 0.76 | 0.71 | 0.72 | 0.72 | 0.69 | 0.76 | 0.77 |
| F-Concat +EX | 0.62 | 0.59 | 0.53 | 0.54 | 0.41 | 0.30 | 0.42 | 0.52 | 0.63 |
| F-Concat +MD +EX | 0.60 | 0.57 | 0.49 | 0.50 | 0.47 | 0.27 | 0.42 | 0.46 | 0.60 |
| F-Concat +MD +EX, no ACC | 0.63 | 0.60 | 0.53 | 0.56 | 0.66 | 0.26 | 0.62 | 0.51 | 0.62 |
| F-Concat +MD + motion veto | 0.58 | 0.57 | 0.46 | 0.45 | 0.44 | 0.40 | 0.40 | 0.44 | 0.60 |
| F-QGate (no SQI) +MD +EX | 0.62 | 0.57 | 0.50 | 0.55 | 0.49 | 0.28 | 0.44 | 0.45 | 0.61 |
| F-QGate (SQI) +MD +EX | 0.60 | 0.56 | 0.47 | 0.47 | 0.46 | 0.30 | 0.42 | 0.42 | 0.60 |
| F-QGate (SQI) +MD +EX, no ACC | 0.59 | 0.56 | 0.48 | 0.48 | 0.67 | 0.42 | 0.62 | 0.44 | 0.59 |
| CNN-Concat | 0.67 | 0.66 | 0.66 | 0.65 | 0.42 | 0.45 | 0.39 | 0.65 | 0.60 |
| CNN-Concat +MD +EX | 0.50 | 0.49 | 0.48 | 0.49 | 0.37 | 0.36 | 0.37 | 0.47 | 0.53 |

**Table 4.** Model size and single-window inference time on one CPU thread (training-only auxiliary head excluded).

| Component | Parameters | Time per 30 s window |
|---|---|---|
| Feature extraction (18 features) | – | 1.49 ms |
| Signal quality indices | – | 0.045 ms |
| F-Concat network | 3553 | 0.08 ms |
| F-QGate network | 4114 | 0.12 ms |
| CNN-Concat network | 28681 | 0.37 ms |
