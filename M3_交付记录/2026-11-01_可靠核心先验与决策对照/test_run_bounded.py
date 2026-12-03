"""Pure accounting tests; never launch a worker or connect to a server."""
import copy
import importlib.util
from pathlib import Path

import pytest


spec = importlib.util.spec_from_file_location(
    'reliable_bounded_launcher', Path(__file__).with_name('run_bounded.py'))
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


def completed(ledger, group, worker_cpu, status='PASS'):
    entry = {'status': status, 'phase_group': group,
             'charged_cpu_s': worker_cpu+launcher.PARENT_RESERVE_CPU_S}
    ledger['entries'].append(entry)
    launcher.add_charge(ledger, entry)
    return entry


def test_new_ledger_preserves_fixed_group_budgets():
    ledger = launcher.new_ledger()
    totals, total = launcher.validate_ledger(ledger)
    assert totals == {'preparation': 0., 'main': 0., 'review': 0.}
    assert total == 0
    assert sum(ledger['phase_group_cpu_budgets_s'].values()) == 7200


def test_failed_runs_and_parent_reserves_remain_charged_across_copy():
    ledger = launcher.new_ledger()
    completed(ledger, 'preparation', 8.25, 'FAIL')
    completed(ledger, 'preparation', 10.5)
    completed(ledger, 'main', 80.)
    copied = copy.deepcopy(ledger)
    totals, total = launcher.validate_ledger(copied)
    assert totals['preparation'] == 78.75
    assert totals['main'] == 110.
    assert total == 188.75
    assert copied['entries'][0]['status'] == 'FAIL'


@pytest.mark.parametrize('state', ['STARTING', 'RUNNING'])
def test_inflight_cannot_be_silently_cleared(state):
    ledger = launcher.new_ledger()
    ledger['entries'].append({'status': state, 'phase_group': 'main'})
    with pytest.raises(RuntimeError, match='inflight'):
        launcher.validate_ledger(ledger)


def test_resetting_totals_does_not_erase_history():
    ledger = launcher.new_ledger()
    completed(ledger, 'preparation', 8.)
    ledger['charged_cpu_s'] = 0
    with pytest.raises(ValueError, match='totals disagree'):
        launcher.validate_ledger(ledger)


def test_phase_cannot_borrow_unapproved_extra_budget():
    ledger = launcher.new_ledger()
    completed(ledger, 'preparation', 1170.5)
    with pytest.raises(RuntimeError, match='exhausted or exceeded'):
        launcher.validate_ledger(ledger)


def test_budget_configuration_cannot_be_expanded():
    ledger = launcher.new_ledger()
    ledger['total_cpu_budget_s'] = 14400
    with pytest.raises(ValueError, match='budget/schema'):
        launcher.validate_ledger(ledger)


def test_nonfinite_charge_is_rejected():
    ledger = launcher.new_ledger()
    ledger['entries'].append({'status': 'FAIL', 'phase_group': 'main',
                              'charged_cpu_s': float('nan')})
    with pytest.raises(ValueError, match='invalid completed'):
        launcher.validate_ledger(ledger)
