"""Fault injection for resource limits and restart accounting, not model tests."""
import json
import time

import pytest

from forensics.scripts import h5_model_a_checks as checks_module
from forensics.scripts.h5_model_a_design import base_payload


def test_hard_interruption_must_be_reconciled_before_resume(tmp_path):
    (tmp_path/'inflight.json').write_text('{"name":"interrupted"}')
    with pytest.raises(RuntimeError,match='reconciliation'):
        checks_module.NumericalChecks(tmp_path)


def test_saved_cpu_usage_is_not_reset_by_restart(tmp_path):
    first=checks_module.NumericalChecks(tmp_path,cpu_budget_s=30)
    first._save()
    path=tmp_path/'index.json'; data=json.loads(path.read_text())
    data['used_cpu_s']=12.5
    path.write_text(json.dumps(data))
    resumed=checks_module.NumericalChecks(tmp_path,cpu_budget_s=30)
    assert resumed.used_cpu_s>=12.5
    with pytest.raises(ValueError,match='allocation'):
        checks_module.NumericalChecks(tmp_path,cpu_budget_s=60)


def test_changed_implementation_cannot_reuse_a_cached_pass(tmp_path):
    first=checks_module.NumericalChecks(tmp_path)
    first._save()
    path=tmp_path/'index.json'; data=json.loads(path.read_text())
    data['implementation_signature']='different-source'
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='source/dependency'):
        checks_module.NumericalChecks(tmp_path)


def test_reference_timeout_is_failed_and_charged_not_silently_skipped(tmp_path,monkeypatch):
    def busy(*args,**kwargs):
        while True:
            pass
    monkeypatch.setattr(checks_module,'reference_routes',busy)
    check=checks_module.NumericalChecks(tmp_path,input_timeout_s=.03)
    before=time.monotonic()
    row=check.check('intentional_timeout',base_payload())
    assert time.monotonic()-before<2
    assert row['status']=='input_resource_limit'
    assert check.used_cpu_s>0
    assert not (tmp_path/'inflight.json').exists()
    assert json.loads((tmp_path/'index.json').read_text())['passed'] is False
