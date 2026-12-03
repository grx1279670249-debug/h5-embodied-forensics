#!/usr/bin/env python3
"""Demonstrate five synthetic prior conditions; optionally export public/eval files.

Run from code: python -m forensics.scripts.run_structural_prior_demo --out-dir /tmp/new_prior_demo
The output directory must not exist. This is an interface demo, not H5 evidence.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from forensics.evidence.bridge_adapter import defect_counts_by_component
from forensics.evidence.schema import component_region_map_for_task
from forensics.evidence.replay import write_task
from forensics.evidence.structural_prior import region_attention_weights, region_check_requirement_scales
from forensics.sim.bridge_surface import (
    BridgeSurfaceConfig, BridgeSurfaceEnv, ComponentSurfaceSpec, SurfaceDefect,
)
from forensics.sim.structural_prior_generator import generate_prior_table, generation_protocol


def _build_env() -> BridgeSurfaceEnv:
    deck = ComponentSurfaceSpec(
        "deck_face", "deck_01", orientation="horizontal_down", world_offset_x=20,
        target_categories=("pavement_crack", "pothole"), accessible_agents=("ground",),
    )
    pier = ComponentSurfaceSpec("pier_face", "pier_01", world_offset_x=40, accessible_agents=("spatial",))
    cfg = BridgeSurfaceConfig(extra_components=(deck, pier), max_actions=12)
    return BridgeSurfaceEnv(cfg, defects=(
        SurfaceDefect("truth_0", 0.30, 0.30, "crack"),
        SurfaceDefect("truth_1", 0.30, 0.30, "crack", surface_id="pier_face"),
        SurfaceDefect("truth_2", 0.60, 0.30, "spall", surface_id="pier_face"),
        SurfaceDefect("truth_3", 0.30, 0.60, "crack", surface_id="pier_face"),
        SurfaceDefect("truth_4", 0.60, 0.60, "spall", surface_id="pier_face"),
    ))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.out_dir is not None:
        args.out_dir.mkdir(parents=True, exist_ok=False)

    env = _build_env()
    env.reset(seed=args.seed, episode_id="prior_development")
    task = env.task_spec
    # Only generation/evaluation accesses oracle/config. Consumers need task and prior.
    truth = env.oracle()
    counts = defect_counts_by_component(truth, env.cfg)
    mapping = component_region_map_for_task(task)
    modes = ("disabled", "uninformative", "informative", "miscalibrated", "oracle_upper_bound")
    evaluation = []
    if args.out_dir is not None:
        write_task(args.out_dir / "task.json", task)

    for index, mode in enumerate(modes):
        sample_id = f"sample_{index:03d}"
        table = generate_prior_table(task.task_id, counts, bias_mode=mode, seed=args.seed)
        attention = region_attention_weights(table, mapping)
        severity = region_check_requirement_scales(table, mapping)
        diagnostics = {}
        print(f"\n{sample_id} ({mode}; evaluation label)")
        for component_id, region_ids in mapping.items():
            prior = table.for_component(component_id)
            probs = prior.damage_state_probs if prior is not None else None
            top = (probs.index(max(probs)) if probs and probs.count(max(probs)) == 1 else None)
            diagnostics[component_id] = {
                "predicted_nominal_state": top,
                "true_nominal_state": min(counts[component_id], 4),
                "top1_correct": top == min(counts[component_id], 4) if top is not None else None,
            }
            r = region_ids[0]
            print(f"  {component_id}: attention={attention[r]}, expected_severity={severity[r]}, top1={top}")
        evaluation.append({
            "sample_id": sample_id,
            "public_prior_path": f"{sample_id}.prior.json",
            "protocol": generation_protocol(bias_mode=mode, seed=args.seed),
            "diagnostics": diagnostics,
        })
        if args.out_dir is not None:
            (args.out_dir / f"{sample_id}.prior.json").write_text(
                json.dumps(table.to_dict(), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                encoding="utf-8",
            )

    if args.out_dir is not None:
        (args.out_dir / "evaluation.json").write_text(json.dumps({
            "note": "evaluation only; not a policy input",
            "config": asdict(env.cfg), "oracle": truth, "true_defect_counts": counts,
            "samples": evaluation,
        }, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("\n关闭先验与均匀先验不同；有噪声条件不保证单个样本正确；理想上限含特权真值。")
    print("两个代理来自同一概率表，不表示统计独立；预期严重度不是停止阈值。")
    print("病害数到DS仅为占位，参数未标定；本演示不证明H5效果或真实上游接通。")


if __name__ == "__main__":
    main()
