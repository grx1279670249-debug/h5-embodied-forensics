from copy import deepcopy
import json
import pytest

from forensics.inference.h5_contract import InputError
from forensics.inference.h5_model_a import infer
from forensics.inference.h5_paired_belief import PairedBeliefView
from forensics.inference.h5_spatial_prior_controls import build_variant
from forensics.sim.h5_reliable_core_world import make_reliable_payload
from forensics.sim.h5_reliable_core_env import ReliableCoreEnv,ReliableCoreGeometry


@pytest.fixture(scope='module')
def evidence():
    base=make_reliable_payload();g=ReliableCoreGeometry()
    env=ReliableCoreEnv(world_base_payload=base,agent_base_payload=base,geometry=g)
    start=env.reset(34981374271,episode_id='paired_fixture',execution_uniform_overrides={1:{'acquisition':.999}})
    aid=next(a for a in sorted(g.actions) if any(r['model_scope_supported'] for r in g.quality_rows(a)))
    step=env.step({'action_id':aid});env.finish()
    return base,start['provenance_snapshot'],step['provenance_snapshot']


def test_same_prior_reuses_current_snapshot_without_mutation(evidence):
    base,start,step=evidence;before=deepcopy(step)
    assert PairedBeliefView(base).project(step) is step
    assert step==before


def test_alternate_prior_uses_exactly_current_reports_and_matches_direct_inference(evidence):
    base,start,step=evidence;alternate,_=build_variant(base,'risk_reversed')
    view=PairedBeliefView(alternate);before=deepcopy(step)
    first=view.project(start);later=view.project(step)
    assert first['projection']['payload']['reports']==[]
    assert later['projection']['payload']['reports']==step['projection']['payload']['reports']
    assert later['projection']['selected']==step['projection']['selected']
    target=deepcopy(alternate);target['reports']=deepcopy(step['projection']['payload']['reports'])
    assert later['posterior']==json.loads(json.dumps(infer(target)))
    assert later['inference_assumption_binding']['created_reports']==0
    assert later['projection']['source_projection_id']==step['projection']['projection_id']
    assert step==before
    later['projection']['payload']['reports'].clear()
    assert view.project(step)['projection']['payload']['reports']==before['projection']['payload']['reports']


@pytest.mark.parametrize('change',['stale','pending','likelihood','selected_report'])
def test_invalid_or_incompatible_view_is_rejected(evidence,change):
    base,start,step=evidence;source=deepcopy(step);target,_=build_variant(base,'area_neutral')
    if change=='stale':source['current']=False
    elif change=='pending':source['execution_gate']={'status':'pending'}
    elif change=='likelihood':target['observation_model']['illumination']='0.6'
    else:source['projection']['selected'][0]['report']['id']+=':altered'
    with pytest.raises(InputError):PairedBeliefView(target).project(source)


@pytest.mark.parametrize('change',['duplicate_root','payload_and_selected','projection_id'])
def test_source_binding_is_checked_even_for_same_prior_alias(evidence,change):
    from forensics.inference.h5_paired_belief import _sha
    from forensics.evidence.h5_model_a_provenance import VERSION,make_profile
    base,start,step=evidence;source=deepcopy(step);p=source['projection']
    if change=='duplicate_root':
        report=deepcopy(p['payload']['reports'][0]);report['id']+=':duplicate'
        item=deepcopy(p['selected'][0]);item['report']=report
        p['payload']['reports'].append(report);p['selected'].append(item)
        p['projection_id']=_sha(dict(schema=VERSION,scope_ref='P2_C1:grid.v1',profile=make_profile(p['payload']),payload=p['payload']))
    elif change=='payload_and_selected':
        p['payload']['reports'][0]['quality']='0.99'
        p['selected'][0]['report']['quality']='0.99'
    else:p['projection_id']='invalid'
    with pytest.raises(InputError):PairedBeliefView(base).project(source)
