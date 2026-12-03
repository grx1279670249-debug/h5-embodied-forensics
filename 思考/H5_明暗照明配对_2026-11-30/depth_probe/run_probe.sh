#!/usr/bin/env bash
set -euo pipefail
project=${1:?project}
base=${2:?reference sensor/noisy/H5}
light=${3:?illumination package}
probe="$light/depth_probe"
cd "$probe"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="/root/autodl-tmp/forensics-dev-venv/lib/python3.12/site-packages:$project/code"
test ! -f front/reports.jsonl
sha256sum '探索分支预登记.md' depth_shape.py run_probe.sh > prereg.sha256
/root/miniconda3/bin/python depth_shape.py "$base" "$light" "$probe/front/reports.jsonl"
sha256sum front/reports.jsonl > signed_reports.sha256
/root/autodl-tmp/forensics-dev-venv/bin/python "$base/h5/replay.py" --root "$project" \
    --reports "$probe/front/reports.jsonl" --output "$probe/h5/out" --expected-cases 36
cmp "$probe/h5/out/checkpoint.json" "$base/h5/out/checkpoint.json"
cmp "$probe/h5/out/two_eye_envelope.json" "$base/h5/out/two_eye_envelope.json"
sha256sum h5/out/prefixes.jsonl > signed_h5.sha256
# Open private per-pixel identity masks and the prior geometry labels only after sealing.
/root/autodl-tmp/forensics-dev-venv/bin/python - "$base" "$probe" <<'PY'
import importlib.util
import sys
from pathlib import Path
base, probe = map(Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location("prior_evaluator", base / "evaluate.py")
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)
ev.ROOT, ev.EVAL, ev.OUT = probe, base / "sensor/evaluation", probe / "evaluation"
ev.main()
PY
