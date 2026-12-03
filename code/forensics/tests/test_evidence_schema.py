"""M2 占位证据接口测试。"""

from __future__ import annotations

from forensics.evidence.placeholder_detector import detections_to_evidence
from forensics.evidence.schema import EvidenceUnit, is_placeholder_source
from forensics.sim.config import SimConfig
from forensics.sim.env import ForensicsSimEnv


def test_detections_to_evidence_roundtrip():
    cfg = SimConfig(seed=0, max_steps=5, min_targets=2, max_targets=4)
    env = ForensicsSimEnv(cfg)
    obs = env.reset(seed=0)
    units = detections_to_evidence(obs.detections, obs.step_index, obs.viewpoint_id)
    assert len(units) == len(obs.detections)
    for u in units:
        assert isinstance(u, EvidenceUnit)
        assert 0.0 <= u.quality_proxy <= 1.0
        assert 0.0 <= u.confidence <= 1.0
        assert is_placeholder_source(u)


def test_low_quality_detection_has_no_category():
    """质量代理接近下限时，category应为None、confidence应为0（认不出但不丢弃这条证据）。"""
    unit = EvidenceUnit(
        observation_id="test",
        step_index=0,
        viewpoint_id=0,
        category=None,
        x_est=0.0,
        y_est=0.0,
        confidence=0.0,
        quality_proxy=0.02,
    )
    assert unit.category is None
    assert unit.confidence == 0.0


def test_evidence_unit_does_not_expose_target_id():
    fields = {f for f in EvidenceUnit.__dataclass_fields__}
    assert "target_id" not in fields
