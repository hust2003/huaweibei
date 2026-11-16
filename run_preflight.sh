#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONUNBUFFERED=1
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
experiment_python="${EXPP_PYTHON:-.venv/bin/python}"
"$experiment_python" scripts/run_recorded.py --name data_preflight \
  --data data/competition_aligned_50.pkl -- \
  "$experiment_python" scripts/preflight.py --require-competition-full --output '{run_dir}/preflight.json'
# Forward-only smoke check. This does not start training or fit any calibration.
"$experiment_python" scripts/run_recorded.py --name legacy_forward_smoke_seed1111 \
  --seed 1111 --split valid --evaluation-object single_checkpoint_smoke \
  --data data/competition_aligned_50.pkl \
  --checkpoint legacy_inference/weights/seed_1111/best_joint.pt -- \
  "$experiment_python" scripts/evaluate_legacy.py --limit 8 --device cuda --output '{run_dir}'
