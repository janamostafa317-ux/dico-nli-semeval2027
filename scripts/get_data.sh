#!/usr/bin/env bash
# Clone the organizers' repository (data, scorer, starter kit) at the exact commit used in our experiments.
set -euo pipefail
cd "$(dirname "$0")/.."
DEST=external/SemEval-2027-Task-2-DiCo-NLI
COMMIT=2c3e909bfa263a583976d30e2f3fcfc43fedff20
if [ ! -d "$DEST/.git" ] && [ ! -d "$DEST/final_data" ]; then
  mkdir -p external
  git clone https://github.com/ilopezgazpio/SemEval-2027-Task-2-DiCo-NLI.git "$DEST"
  git -C "$DEST" checkout "$COMMIT"
fi
echo "official repo ready at $DEST"
