"""A retained execution fault must not be mistaken for successful delivery."""
import json
from pathlib import Path

from forensics.scripts.h5_sequential_delivery import run_episode
from forensics.sim.h5_reference_world import ReferenceWorld


def test_unexpected_natural_observer_error_fails_delivery_but_preserves_logs(monkeypatch, tmp_path):
    fixture = Path(__file__).resolve().parents[1] / "fixtures/h5_offline_v1/public/case_0001.json"
    payload = json.loads(fixture.read_text())
    payload["reports"] = []

    def broken_observer(*args, **kwargs):
        raise RuntimeError("PRIVATE_FAULT_DETAIL_MUST_NOT_BE_PUBLIC")

    monkeypatch.setattr(ReferenceWorld, "observe", broken_observer)
    plan = {
        "id": "episode_test", "seed": 771122, "kind": "natural_development",
        "actions": ["visual_action_0004"] * 3, "config": {},
        "reset": {"execution_uniform_overrides": {1: {"route": .999, "acquisition": .999}}},
    }
    summary, data = run_episode(plan, payload, tmp_path / "retained_fault")
    assert summary["passed"] is False
    assert summary["end_reason"] == "execution_error"
    assert summary["successful_captures"] == 1
    assert summary["delivered_target_reports"] == 0
    assert summary["blocked_prefixes"] == ["prefix_0001"]
    assert any(check["name"] == "no_unexpected_interface_or_analysis_failure" and not check["passed"]
               for check in summary["checks"])
    assert (tmp_path / "retained_fault/public/end.json").is_file()
    public_text = "".join(p.read_text() for p in (tmp_path / "retained_fault/public").rglob("*.json"))
    assert "PRIVATE_FAULT_DETAIL_MUST_NOT_BE_PUBLIC" not in public_text
    assert data["end"]["provenance_snapshot"]["posterior"] is None
