#!/usr/bin/env bash
# CPU-only reproduction of every dev number from the saved logits (no GPU needed).
set -euo pipefail
cd "$(dirname "$0")/.."
bash scripts/get_data.sh
python -m pytest -q tests
python scripts/run_baselines.py
python scripts/evaluate_variants.py
python scripts/evaluate_ensemble.py
python scripts/analyze_lambda.py
python scripts/error_analysis.py
python scripts/trial_format_check.py