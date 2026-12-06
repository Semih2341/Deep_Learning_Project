#!/usr/bin/env bash
# Runs every Milestone 3 experiment. Finished subjects are skipped, so the script can be restarted.
# Usage: bash run_m3.sh [python] [data_npz] [model_dir]
PY=${1:-python}
DATA=${2:-../data_npz}
MODELS=${3:-../models_m3}
mkdir -p results_m3/logs
log() { tee -a results_m3/logs/run_m3.log; }
cal() { "$PY" -W ignore src/calibrate.py --data-npz "$DATA" --pretrained "$MODELS" "$@" 2>&1 | log; }

# 1) LOSO pretraining = M2 setting L1 (ShallowFBCSPNet + EA), now with the weights saved
for seed in 20200220 1 2; do
  "$PY" -W ignore src/improve.py --protocol loso --model shallow --ea --seed $seed --data-npz "$DATA" \
    --out-dir results_m3/pretrain --save-model "$MODELS" 2>&1 | log
done

# 2) tuning on the VALIDATION set (seed 20200220, realistic alignment): learning rate and fine-tuning scope
cal --method scratch --lr 6.25e-4 --seed 20200220
cal --method scratch --lr 2e-3 --seed 20200220
cal --method finetune --scope full --lr 1e-4 --seed 20200220
cal --method finetune --scope full --lr 6.25e-4 --seed 20200220
cal --method finetune --scope head --lr 6.25e-4 --seed 20200220
cal --method finetune --scope head --lr 2e-3 --seed 20200220
"$PY" src/summarize_m3.py --select | log     # writes results_m3/selected.json (validation only)

# 3) main experiment with the selected settings: 3 seeds, both alignment references
SCRATCH=$("$PY" -c "import json; print(json.load(open('results_m3/selected.json'))['scratch']['args'])")
FINETUNE=$("$PY" -c "import json; print(json.load(open('results_m3/selected.json'))['finetune']['args'])")
for seed in 20200220 1 2; do
  for ref in calib session; do
    cal --method align --ea-ref $ref --seed $seed
    cal --method scratch $SCRATCH --ea-ref $ref --seed $seed
    cal --method finetune $FINETUNE --ea-ref $ref --seed $seed
  done
done
"$PY" src/summarize_m3.py | log
"$PY" src/stats_m3.py | log                     # Wilcoxon tests over the 9 subjects

# 4) which channels / frequency bands do the pretrained models use (occlusion analysis)
"$PY" -W ignore src/analyze_m3.py --data-npz "$DATA" --pretrained "$MODELS" 2>&1 | log
