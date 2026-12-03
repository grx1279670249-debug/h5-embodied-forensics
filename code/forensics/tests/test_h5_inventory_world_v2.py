from copy import deepcopy
from pathlib import Path
import json
import pytest
from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_mixed_world import MixedWorld as OldWorld
from forensics.sim.h5_inventory_world_v2 import MixedWorld,MixedWorldConfig,public_observation_contract
from forensics.state.h5_inventory_state_v2 import MixedEvidenceState

@pytest.fixture(scope='module')
def g():
    value=MixedGeometry()
    for entry in value.tasks.values():
        if entry['task_kind']=='inventory':entry.update(qualification_basis='continuous_instance_centre',registered_support_required=False)
    return value

@pytest.fixture(scope='module')
def public_gap(g):
    root=Path(__file__).resolve().parents[3]
    data=json.loads((root/'M3_交付记录/2026-11-05_P2连续覆盖与候选复核/public_surface_audit_v1.json').read_text())
    for cid,column in data['columns'].items():
        for grid in column['grids'].values():
            for point in grid['points']:
                counts=point['thresholds']['0.80']
                if counts['quality_only'] and not counts['frozen_v1_registered_gate']:
                    for aid in g.tasks['inventory:'+cid]['action_ids']:
                        status,q=g.inventory_point_quality(aid,point['uv_m'])
                        if status=='observed' and q>=.8 and not g.actions[aid]['qualified_patch_ids']:
                            return cid,aid,point['uv_m']
    pytest.fail('public-only audit must contain its declared registration-gate example')

def test_true_continuous_instance_does_not_require_an_unrelated_registered_sample(g,public_gap):
    cid,aid,uv=public_gap;instance=dict(truth_id='fixed_private',category='crack',uv_m=uv,attributes=dict(length_m=.2,width_m=.001))
    fixtures=dict(inventory_overrides={c:[instance] if c==cid else [] for c in g.components})
    old=OldWorld(g,2026110450,**fixtures);new=MixedWorld(g,2026110450,config=MixedWorldConfig(),**fixtures)
    controls=dict(uniform_overrides={'detection':{'fixed_private':0.},'classification':{'fixed_private':0.},'false_positive':0.})
    a=old.observe(aid,'fixed_capture',slot_index=1,**controls);b=new.observe(aid,'fixed_capture',slot_index=1,**controls)
    assert not a['detections'] and len(b['detections'])==1
    assert not any(row['status']=='observed' for row in b['coverage'])
    assert new.private_snapshot()['observation_audits'][0]['eligible_truth_ids']==['fixed_private']
    assert new.private_snapshot()['observation_audits'][0]['false_instance_generated'] is False
    task=g.tasks['inventory:'+cid]
    observation=dict(schema_version='h5.mixed_observation.v1',id='fixed_obs',task_id=task['task_id'],task_kind='inventory',component_id=cid,
        scope_ref=task['scope_ref'],source_id='visual_0',execution_id='fixed_exec',capture_root='fixed_capture',processing_id='fixed_processing',
        processing_profile='declared_fixed_profile',reports=[],**b)
    state=MixedEvidenceState(g.tasks,surfaces=g.surfaces,patches=g.patches)
    assert state.apply(observation)['new_evidence'] is True
    assert len(state.snapshot()['tasks'][task['task_id']]['tracks'])==1
    assert state.apply(observation)['new_evidence'] is False

@pytest.mark.parametrize('q',[.6,.7,.75,.8])
def test_new_quality_contract_is_explicit_and_does_not_claim_field_calibration(q):
    c=MixedWorldConfig(inventory_quality_min=q);contract=public_observation_contract(c)
    assert contract['quality_gates']['inventory']==q and contract['quality_gates']['bearing']==.6
    assert contract['detection_probability_given_qualified_instance']==.95 and not contract['field_calibration']
    assert contract['inventory_qualification_basis']=='continuous_instance_centre'

def test_world_rejects_undeclared_geometry_observer_mismatch(g):
    with pytest.raises(ValueError,match='contract differs'):
        MixedWorld(g,2,config=MixedWorldConfig(inventory_quality_min=.75))
    with pytest.raises(ValueError):MixedWorldConfig(inventory_quality_min=.72)
