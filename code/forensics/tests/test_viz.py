"""可视化模块的最小回归测试：只测"能不能正常出图、不崩"，不测图像内容
（图像内容的合理性靠人工用 scripts/run_visual_demo.py 抽查，不适合断言）。
"""

from __future__ import annotations

from pathlib import Path

from forensics.evidence.placeholder_detector import detections_to_evidence
from forensics.sim.config import SimConfig
from forensics.sim.env import ForensicsSimEnv
from forensics.viz.plot import plot_evidence_snapshot, plot_oracle_snapshot, save_side_by_side


def test_plot_oracle_snapshot_runs(tmp_path: Path):
    cfg = SimConfig(seed=0, max_steps=3)
    env = ForensicsSimEnv(cfg)
    env.reset(seed=0)
    layout = env.oracle()
    fig, ax = plot_oracle_snapshot(layout, current_viewpoint_id=0)
    fig.savefig(tmp_path / "oracle.png")
    assert (tmp_path / "oracle.png").exists()


def test_plot_evidence_snapshot_runs(tmp_path: Path):
    cfg = SimConfig(seed=0, max_steps=3)
    env = ForensicsSimEnv(cfg)
    obs = env.reset(seed=0)
    layout = env.oracle()
    units = detections_to_evidence(obs.detections, obs.step_index, obs.viewpoint_id)
    fig, ax = plot_evidence_snapshot(
        (layout.region.width, layout.region.height), layout.viewpoints, units,
        current_viewpoint_id=obs.viewpoint_id,
    )
    fig.savefig(tmp_path / "evidence.png")
    assert (tmp_path / "evidence.png").exists()


def test_save_side_by_side_runs(tmp_path: Path):
    cfg = SimConfig(seed=1, max_steps=3)
    env = ForensicsSimEnv(cfg)
    obs = env.reset(seed=1)
    layout = env.oracle()
    units = detections_to_evidence(obs.detections, obs.step_index, obs.viewpoint_id)
    out_path = tmp_path / "combined.png"
    save_side_by_side(layout, units, obs.viewpoint_id, out_path)
    assert out_path.exists()
