#!/bin/bash
# Reproduces all results. Resumable: completed folds are skipped on re-run.
set -e
cd "$(dirname "$0")/src"
[ -f ../venv/bin/activate ] && source ../venv/bin/activate
COMMON="--data ../data --seeds 3 --folds 9 --epochs 30 --exp cv,xd"
python -W ignore run.py $COMMON --out ../results/main \
  --models "HGB,HGB+EX,F-Concat,F-Concat+MD,F-Concat+EX,F-Concat+MD+EX,F-QGate-noSQI+MD+EX,F-QGate+SQI+MD+EX,Concat,Concat+MD+EX"
# secondary analyses (added after the first transfer results)
python -W ignore run.py $COMMON --out ../results/noacc \
  --models "HGB-noACC,HGB+EX-noACC,F-Concat+MD+EX-noACC,F-QGate+SQI+MD+EX-noACC"
python -W ignore run.py $COMMON --out ../results/twostage --models "TwoStage-HGB,TwoStage-F-Concat+MD"
cp ../results_order.json ../results/main/order.json
python -W ignore summarize.py ../results/main ../results/noacc ../results/twostage
python -W ignore calib.py ../results/main ../results/noacc ../results/twostage
python -W ignore footprint.py
python -W ignore tables.py ../results/main
python -W ignore figures.py ../results/main
