#!/usr/bin/env python3
"""跑N个随机策略回合，打印汇总统计。用于M1验收的手动抽查，非自动化测试。

用法：
    cd code && python3 -m forensics.scripts.run_random_policy_demo --episodes 20
"""

from __future__ import annotations

import argparse
import random
import statistics

from forensics.sim.config import SimConfig
from forensics.sim.env import ForensicsSimEnv


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=20)
    parser.add_argument("--max-steps", type=int, default=15)
    args = parser.parse_args()

    cfg = SimConfig(max_steps=args.max_steps)
    env = ForensicsSimEnv(cfg)

    steps_per_ep = []
    detections_per_ep = []
    failures_per_ep = []

    for seed in range(args.episodes):
        rng = random.Random(seed + 1000)
        obs = env.reset(seed=seed)
        n_steps = 0
        n_det = len(obs.detections)
        n_fail = 0
        while True:
            vp = rng.randrange(env.n_viewpoints)
            result = env.step(vp)
            n_steps += 1
            n_det += len(result.detections)
            n_fail += int(result.action_failed)
            if result.done:
                break
        steps_per_ep.append(n_steps)
        detections_per_ep.append(n_det)
        failures_per_ep.append(n_fail)

        layout = env.oracle()  # 仅demo脚本用于打印对照，策略代码不得这样调用
        print(
            f"[seed={seed}] steps={n_steps} targets(真值)={len(layout.targets)} "
            f"obstacles={len(layout.obstacles)} detections_total={n_det} action_failures={n_fail}"
        )

    print("\n=== 汇总（占位仿真，数值不作为标定结论）===")
    print(f"episodes={args.episodes}")
    print(f"steps: mean={statistics.mean(steps_per_ep):.2f} stdev={statistics.pstdev(steps_per_ep):.2f}")
    print(f"detections per episode: mean={statistics.mean(detections_per_ep):.2f}")
    print(f"action failures per episode: mean={statistics.mean(failures_per_ep):.2f}")


if __name__ == "__main__":
    main()
