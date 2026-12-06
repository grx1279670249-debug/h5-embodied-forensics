#!/usr/bin/env bash
# Run once on the compute host. Read state and return immediately.
set -euo pipefail
pack=$(cd "$(dirname "$0")" && pwd)
release=$(cat "$pack/job/freeze_commit.txt")
export PYTHONPATH="$pack/runtime/$release/code" OPENBLAS_NUM_THREADS=1
exec "${WP1_PYTHON:-/root/autodl-tmp/forensics-dev-venv/bin/python}" -B \
  -m forensics.scripts.wp1b_job status --pack "$pack"
