# Exercise-aware, missing-sensor-robust wrist stress detection

Code to reproduce all results of the manuscript *Removing exercise false alarms from wrist-worn stress detection does not transfer to other stressors: a subject-independent, cross-dataset evaluation with missing and degraded sensors* (submitted to Physiological Measurement).

## Authors
- A Srinivasulu, VNR Vignana Jyothi Institute of Engineering and Technology, Hyderabad, India. srinivasulu_a@vnrvjiet.in, ORCID [0000-0002-8909-0836](https://orcid.org/0000-0002-8909-0836)
- Srinivasulu Boyineni, Malla Reddy Engineering College for Women, Hyderabad, India. ORCID [0000-0003-4958-0803](https://orcid.org/0000-0003-4958-0803)
- G Anjali (corresponding author), Malla Reddy Engineering College for Women, Hyderabad, India. anjalig_cse@mrecw.co.in, ORCID [0009-0003-2837-4952](https://orcid.org/0009-0003-2837-4952)

Code maintainer: A Srinivasulu (srinivasulu_a@vnrvjiet.in)

## Data (public, not redistributed here)
1. PhysioNet *Wearable Device Dataset from Induced Stress and Structured Exercise Sessions* v1.0.1
   (Hongn et al., 2025, https://doi.org/10.13026/he0v-tf17, ODC-By 1.0).
2. WESAD (Schmidt et al., 2018), academic non-commercial use, from the authors' site.

## Steps
```bash
python -m venv venv && source venv/bin/activate && pip install -r requirements.txt
cd src
python prep.py --physionet /path/to/wearable-device-dataset-...-1.0.1 --wesad /path/to/WESAD --out ../data
cd .. && ./run_all.sh            # all experiments, tables and figures (~1.5 h on 4 CPU cores)

```
Each stage is resumable; folds already saved are skipped.

## Files
- `src/prep.py` windowing and labels (task/rest/exercise), documented data fixes
- `src/sqi.py` signal-quality indices (BVP spectral concentration, EDA contact/artifact, temperature range)
- `src/features.py` 18 handcrafted features
- `src/model.py` feature-token networks (concat / quality-gated) and raw-signal CNN
- `src/run.py` training, sensor-condition tests, cross-validation and transfer
- `src/summarize.py` per-participant metrics and Wilcoxon tests with Holm correction; `src/calib.py` Brier score and expected calibration error; `src/footprint.py` size and latency; `src/tables.py`, `src/tables_tex.py`, `src/figures.py` manuscript tables and figures
- `results/` the summary, tables and figures reported in the manuscript

## Licence
MIT (code). Data remain under their original licences.
