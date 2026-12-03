#!/usr/bin/env bash
set -euo pipefail
project=${1:?project root}
base=${2:?November 29 bundle}
trial=${3:?November 30 bundle}
sim_python=/root/autodl-tmp/forensics-dev-venv/bin/python
vision_python=/root/miniconda3/bin/python
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTHONPATH="/root/autodl-tmp/forensics-dev-venv/lib/python3.12/site-packages:$project/code"
# Hashes of 216 acquired range arrays and the frozen front end are recorded by the prior run.
(cd "$base/front" && sha256sum --status -c noisy_files.sha256 && sha256sum --status -c frozen.sha256)
test "$(sha256sum "$base/h5/replay.py" | cut -d' ' -f1)" = "4f21896e4a80f48e7445049d5925ad42a1c89e8b447ca3763e8179d5af612ed2"
"$vision_python" "$trial/check_light.py" "$base" "$trial" > "$trial/light-audit.log"
mkdir -p "$trial/reference_check"
"$vision_python" "$base/front/observe.py" "$base/sensor/public" "$base/front/noisy" "$trial/reference_check/reports.jsonl"
cmp "$trial/reference_check/reports.jsonl" "$base/front/reports.jsonl"
for light in ev_minus2 ev_minus4; do
    out="$trial/$light"
    mkdir -p "$out/front" "$out/h5/out"
    "$vision_python" "$base/front/observe.py" "$out/public" "$base/front/noisy" "$out/front/reports.jsonl"
    "$sim_python" "$base/h5/replay.py" --root "$project" --expected-cases 36 \
        --reports "$out/front/reports.jsonl" --output "$out/h5/out"
    cmp "$out/h5/out/checkpoint.json" "$base/h5/out/checkpoint.json"
    cmp "$out/h5/out/two_eye_envelope.json" "$base/h5/out/two_eye_envelope.json"
    test "$(wc -l < "$out/h5/out/prefixes.jsonl")" -eq 324
    test "$(wc -l < "$out/front/reports.jsonl")" -eq 324
done
