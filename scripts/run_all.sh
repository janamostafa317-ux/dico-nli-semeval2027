#!/usr/bin/env bash
# CPU-only reproduction of every dev number from the saved logits (no GPU needed).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/get_data.sh
python -m pytest -q tests
python scripts/run_baselines.py
python scripts/evaluate_variants.py
python scripts/trial_format_check.py
# To retrain from scratch (GPU): python scripts/train_variants.py --seeds 42 43 44 --out results/runs_v2
