"""Development case labels stay on the evaluation side, including file names."""

import json
import sys

from forensics.evidence.replay import read_task, read_events, summarize
from forensics.scripts import run_bridge_demo


def test_new_bridge_demo_uses_opaque_public_names(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["run_bridge_demo", "--out-dir", str(tmp_path)])
    run_bridge_demo.main()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest) == 4
    for item in manifest:
        sample_id = item["sample_id"]
        assert sample_id.startswith("sample_")
        public_text = ""
        for suffix in ("task.json", "events.jsonl"):
            path = tmp_path / f"{sample_id}.{suffix}"
            public_text += path.read_text()
        for forbidden in run_bridge_demo._CASES:
            assert forbidden not in public_text
            assert forbidden not in sample_id
        assert '"case_name"' not in public_text
        assert '"oracle"' not in public_text
        task = read_task(tmp_path / f"{sample_id}.task.json")
        events = read_events(tmp_path / f"{sample_id}.events.jsonl")
        assert all(event.episode_id == sample_id for event in events)
        assert summarize(task, events)["task_completion_assessed"] is False
        truth = json.loads((tmp_path / f"{sample_id}.eval_truth.json").read_text())
        assert truth["case_name"] == item["case_name"]
