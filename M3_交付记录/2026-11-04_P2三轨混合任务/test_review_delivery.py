from copy import deepcopy
from pathlib import Path
import importlib.util,sys
import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('tested_mixed_review',HERE/'review_delivery.py')
review=importlib.util.module_from_spec(spec);sys.modules[spec.name]=review;spec.loader.exec_module(review)

@pytest.fixture(scope='module')
def records():
    paths=sorted((HERE/'preflight_v2/mechanisms').glob('*/result.json'))
    paths.append(HERE/'preflight_v2/smoke/full_budget_smoke/result.json')
    assert len(paths)==9 and all(p.is_file() for p in paths)
    rows=[]
    for p in paths:
        r=review.read(p)
        a={k:review.load_artifact(r['artifacts'][k]) for k in ('public','private','facts','typed_audit')}
        rows.append((r,a))
    return rows

def test_new_source_chain_checks_accept_all_archived_fixed_and_full_cases(records):
    g=review.MixedGeometry();plan=review.read(HERE/'experiment_plan.json')
    for r,a in records:
        mode='smoke' if r['mode']=='policy' else 'mechanisms'
        expected=review.expected_specs(mode,plan,g)[r['spec']['episode_id']]
        review.check_spec(r,a['public'],a['private'],expected,mode)
        result=review.check_source_chains(a['public'],a['facts'],a['typed_audit'])
        assert result['physical_observations']==len(a['facts']['observations'])
        assert review.static_truth(a['private'])

@pytest.mark.parametrize('fault',['frozen_output','consumer_delivery','coverage_event'])
def test_forged_or_dropped_retained_source_is_rejected(records,fault):
    _,original=next((r,a) for r,a in records if r['spec']['episode_id']=='all_eight_tasks')
    a=deepcopy(original)
    if fault=='frozen_output':a['facts']['frozen_outputs'].pop(next(iter(a['facts']['frozen_outputs'])))
    elif fault=='consumer_delivery':a['typed_audit']['deliveries'].pop()
    else:
        cells=a['typed_audit']['tasks']['inventory:P2_C1']['coverage']
        next(c for c in cells.values() if c['events'])['events'].pop()
    with pytest.raises(ValueError):review.check_source_chains(a['public'],a['facts'],a['typed_audit'])
