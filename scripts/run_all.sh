#!/usr/bin/env bash
# Full pipeline from downloaded data to tables and figures.
# Extra arguments are passed to every step, e.g.  bash scripts/run_all.sh --config configs/one_subject.yaml
set -euo pipefail
cd "$(dirname "$0")/.."

python scripts/preprocess.py "$@"
python scripts/extract_pose.py "$@"
python scripts/extract_features.py "$@"
python scripts/run_sweep.py "$@"
python scripts/summarize.py "$@"
