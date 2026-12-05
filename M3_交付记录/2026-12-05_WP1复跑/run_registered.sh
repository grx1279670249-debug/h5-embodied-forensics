#!/usr/bin/env bash
# Run from the project root with the frozen files. Each repetition uses a fresh directory.
set -euo pipefail
pack='M3_交付记录/2026-12-05_WP1复跑'
python_bin=${WP1_PYTHON:-python}
workers=${WP1_WORKERS:-7}
export PYTHONPATH=code OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
sha256sum --quiet -c "$pack/protocol.sha256"
sha256sum --quiet -c "$pack/prep/frozen_runtime.sha256"
protocol_digest='9754f912f43c90ae8d785fb3df20ca2e61f5e7bb89d86983b8199e117c30845d'
label=${1:?provide a new run directory name}
[[ "$label" =~ ^[a-zA-Z0-9_-]+$ ]]
dest="$pack/runs/$label"
mkdir -p "$pack/runs"
mkdir "$dest"
date -u --iso-8601=seconds > "$dest/start_utc.txt"
"$python_bin" -B -m forensics.scripts.run_progression_rerun --formal \
    --protocol "$pack/protocol.json" --protocol-sha256 "$protocol_digest" --output "$dest" --workers "$workers"
"$python_bin" -B -m forensics.scripts.summarize_progression_rerun --protocol "$pack/protocol.json" --run "$dest"
date -u --iso-8601=seconds > "$dest/end_utc.txt"
