"""M1 验收测试：随机策略可运行100个回合。"""

from __future__ import annotations

import random

from forensics.sim.config import SimConfig
from forensics.sim.env import ForensicsSimEnv


def _run_random_episode(env: ForensicsSimEnv, seed: int) -> int:
    rng = random.Random(seed + 1000)
    env.reset(seed=seed)
    steps = 0
    while True:
        vp = rng.randrange(env.n_viewpoints)
        result = env.step(vp)
        steps += 1
        if result.done:
            break
    return steps


def test_random_policy_runs_100_episodes():
    cfg = SimConfig(max_steps=15)
    env = ForensicsSimEnv(cfg)
    for seed in range(100):
        steps = _run_random_episode(env, seed)
        assert steps <= cfg.max_steps
        assert steps >= 1


def test_episode_terminates_and_can_reset_again():
    cfg = SimConfig(max_steps=5)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    for _ in range(cfg.max_steps):
        result = env.step(0)
    assert result.done is True
    assert result.truncated is True
    # 结束后应能重新reset，不应遗留状态
    obs = env.reset(seed=1)
    assert obs.step_index == 0
    assert obs.done is False


def test_step_before_reset_raises():
    env = ForensicsSimEnv(SimConfig())
    try:
        env.step(0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("应在未reset时调用step()抛出RuntimeError")


def test_step_after_done_raises():
    cfg = SimConfig(max_steps=2)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    env.step(0)
    result = env.step(0)
    assert result.done
    try:
        env.step(0)
    except RuntimeError:
        pass
    else:
        raise AssertionError("回合结束后继续step()应抛出RuntimeError")


def test_invalid_viewpoint_id_raises():
    env = ForensicsSimEnv(SimConfig())
    env.reset(seed=0)
    try:
        env.step(env.n_viewpoints)  # 越界
    except ValueError:
        pass
    else:
        raise AssertionError("越界viewpoint_id应抛出ValueError")
