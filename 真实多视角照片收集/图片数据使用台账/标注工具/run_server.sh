#!/usr/bin/env bash
set -eu
cd /root/autodl-tmp/final_embodied_AI/photo_annotation_20261203
runtime=/root/autodl-tmp/forensics-models/qwen25-7b-q4km
weights=/root/autodl-tmp/forensics-models/photo-prelabel-qwen25vl3b
export PYTHONPATH="$runtime/python-cu124:$runtime/python"
export LD_LIBRARY_PATH="/usr/local/cuda-12.4/lib64:$runtime/python-cu124/llama_cpp/lib:${LD_LIBRARY_PATH:-}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
args=(--jobs 盲标作业.jsonl --out out_v2 --input-root input --model-dir "$weights")
case "$1" in
    P10|P11)
        exec /root/miniconda3/bin/python -u run_blind.py "${args[@]}" --kind P1 --partition "${1:2:1}" --out out_p1_json
        ;;
    P3)
        exec /root/miniconda3/bin/python -u run_blind.py "${args[@]}" --kind P3 --out out_p3_json
        ;;
    *) exit 2 ;;
esac
