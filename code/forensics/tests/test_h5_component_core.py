"""Global identity/capture invariants and canonical numerical equivalence."""
from copy import deepcopy
from decimal import Decimal,localcontext
import json

import pytest

from forensics.inference.h5_contract import InputError,OutOfScope
from forensics.inference.h5_component_core import ComponentBinding,ComponentBelief,build_component_priors
from forensics.inference.h5_model_a import infer
from forensics.sim.h5_component_world import ComponentWorld,derive_component_seed
from forensics.sim.h5_multi_geometry import P2MultiGeometry


@pytest.fixture(scope='module')
def geometry():return P2MultiGeometry()


@pytest.fixture(scope='module')
def bindings(geometry):return {cid:ComponentBinding(row) for cid,row in geometry.components.items()}


def report(binding,*,rid='actual_report_1',root='bridge_capture_1',pid=None,outcome='buckling_cue',source='visual_0'):
    pid=binding.global_patch_ids[0] if pid is None else pid
    return dict(id=rid,component_id=binding.component_id,patch_id=pid,capture_root=root,
        source_group=source,repeat_group=source+':'+pid,modality='visual',quality='0.9',
        qualification=outcome!='indeterminate',outcome=outcome)


def test_identity_mapping_is_bijective_global_and_canonical_views_are_distinct(bindings):
    a,b=bindings['P2_C1'],bindings['P2_C2']
    assert len(a.global_patch_ids)==len(b.global_patch_ids)==144
    assert not set(a.global_patch_ids)&set(b.global_patch_ids)
    assert set(a.canonical_to_global)==set(b.canonical_to_global)
    assert all(b.global_to_canonical[g]==p for p,g in b.canonical_to_global.items())
    assert a.binding_id!=b.binding_id
    copy=b.public();copy['patches'].clear()
    assert len(b.public()['patches'])==144
    assert b.public()['canonical_component_id']=='P2_C1'
    assert b.public()['component_id']=='P2_C2'
    with pytest.raises(AttributeError):b.component_id='P2_C1'


def test_component_prior_preserves_half_column_risk_and_equal_area_misalignment(bindings):
    for binding in bindings.values():
        package=build_component_priors(binding)
        assert package['audit']['world_or_observation_used_for_prior'] is False
        assert package['audit']['same_area_changed_count']==24
        with localcontext() as ctx:
            ctx.prec=140
            sums=[]
            for name,payload in package['agent_payloads'].items():
                no=Decimal(1);expected_area=Decimal(0);count=Decimal(0)
                areas={p['id']:Decimal(p['area_m2']) for p in payload['scope']['patches']}
                for pid,value in payload['prior']['structural_probabilities'].items():
                    p=Decimal(value);no*=1-p;count+=p;expected_area+=areas[pid]*p
                assert abs(no-Decimal('.5'))<Decimal('1e-100')
                if name in ('structural','same_area_misaligned'):sums.append((count,expected_area))
            assert all(abs(x-y)<Decimal('1e-100') for x,y in zip(*sums))
        assert set(package['public_priors']['structural']['prior']['structural_probabilities'])==set(binding.global_patch_ids)


def test_actual_c1_pointwise_mapping_matches_existing_single_column_prior(geometry,bindings):
    from forensics.inference.h5_engineering_prior import build_engineering_priors
    old=build_engineering_priors()
    new=build_component_priors(bindings['P2_C1'])
    assert new['world_payload']==old['world_payload']
    for name in new['agent_payloads']:assert new['agent_payloads'][name]==old['agent_payloads'][name]


def test_prior_binding_rejects_foreign_topology_or_areas(geometry):
    value=deepcopy(geometry.components['P2_C2']);value['patches'].pop(next(iter(value['patches'])))
    with pytest.raises(InputError):ComponentBinding(value)
    value=deepcopy(geometry.components['P2_C2']);value['patches'][next(iter(value['patches']))]['area_m2']=999.
    with pytest.raises(InputError):ComponentBinding(value)


def test_component_namespaces_differ_without_requiring_realised_damage_to_differ(bindings):
    a,b=bindings['P2_C1'],bindings['P2_C2'];seed=871234
    assert derive_component_seed(seed,a.component_id)!=derive_component_seed(seed,b.component_id)
    left=ComponentWorld(a,seed).snapshot();right=ComponentWorld(b,seed).snapshot()
    assert left['global_world_seed']==right['global_world_seed']==seed
    assert left['component_seed']!=right['component_seed']
    assert left['world_draw_audit']['branch']['uniform']!=right['world_draw_audit']['branch']['uniform']
    assert set(left['cells'])==set(a.global_patch_ids) and set(right['cells'])==set(b.global_patch_ids)
    assert left['source_degraded'] is right['source_degraded'] is False
    # Both worlds may legitimately have no damage; never require different B vectors.
    assert left['bridge_event_probability_reported'] is right['bridge_event_probability_reported'] is False


def test_world_capture_is_cached_and_observer_keeps_global_proposition(bindings):
    b=bindings['P2_C2'];pid=b.global_patch_ids[0]
    w=ComponentWorld(b,871234,cell_overrides={pid:{'b':True}})
    r=w.observe('one_global_capture',pid,'.9',slot_index=17,
                uniform_overrides={'qualification':.999,'classification':0.})
    assert r=={'qualification':True,'outcome':'buckling_cue'}
    assert w.observe('one_global_capture',pid,'.9',slot_index=17,
                uniform_overrides={'qualification':.999,'classification':0.})==r
    assert len(w.snapshot()['observation_audits'])==1
    assert w.snapshot()['observation_audits'][0]['patch_id']==pid
    with pytest.raises(InputError):w.observe('one_global_capture',bindings['P2_C1'].global_patch_ids[0],'.9',slot_index=17)
    with pytest.raises(OutOfScope):w.observe('other_capture',pid,'.7',slot_index=18)


def test_global_reports_restore_global_posterior_and_match_unmodified_kernel(bindings):
    b=bindings['P2_C2'];view=ComponentBelief(b)
    initial=view.snapshot();r=report(b);view.receive(r)
    result=view.snapshot()
    assert set(result['posterior']['patches'])==set(b.global_patch_ids)
    assert result['posterior']['global_probability_scope']=='P2_C2'
    assert result['projection']['payload']['scope']['component_id']=='P2_C1'
    assert result['reports'][0]['id']==r['id'] and result['reports'][0]['capture_root']==r['capture_root']
    assert result['projection']['created_observations']==0 and not result['projection']['execution_cost_charged']
    expected=json.loads(json.dumps(infer(result['projection']['payload'])))
    assert result['canonical_posterior']==expected
    for local,gid in b.canonical_to_global.items():assert result['posterior']['patches'][gid]==expected['patches'][local]
    assert result['posterior']['patches'][r['patch_id']]['event']>initial['posterior']['patches'][r['patch_id']]['event']
    assert result['numerical_validation']['comparison']['status']=='PASS'
    assert result['numerical_validation']['comparison']['probability_leaf_count']==439


def test_shared_capture_across_components_does_not_move_or_duplicate_evidence(bindings):
    a,b=bindings['P2_C1'],bindings['P2_C2'];va,vb=ComponentBelief(a),ComponentBelief(b)
    ra,rb=report(a),report(b)
    va.receive(ra);vb.receive(rb)
    sa,sb=va.snapshot(),vb.snapshot()
    assert sa['source_group']==sb['source_group']=='visual_0'
    assert sa['reports'][0]['capture_root']==sb['reports'][0]['capture_root']
    assert sum(sa['report_counts'].values())==sum(sb['report_counts'].values())==1
    assert sa['projection']['payload']['reports'][0]['id']!=sb['projection']['payload']['reports'][0]['id']
    with pytest.raises(InputError):va.receive(rb)


def test_retransmission_and_reprocessing_alias_do_not_add_evidence(bindings):
    b=bindings['P2_C2'];view=ComponentBelief(b);r=report(b);view.receive(r)
    first=view.snapshot();alias=dict(r,id='another_delivery_alias',quality='0.90')
    assert view.receive(alias)['new_evidence'] is False
    second=view.snapshot()
    assert second['posterior']==first['posterior']
    assert second['numerical_validation']['cache_hit']
    assert len(second['reports'])==sum(second['report_counts'].values())==1
    assert second['report_aliases'][r['id']]==[r['id'],alias['id']]


def test_conflicting_report_blocks_current_inference_instead_of_returning_old_belief(bindings):
    b=bindings['P2_C2'];view=ComponentBelief(b);r=report(b);view.receive(r);view.snapshot()
    with pytest.raises(InputError):view.receive(dict(r,id='conflicting_alias',outcome='local_no_detection'))
    result=view.snapshot();assert not result['current'] and result['status']=='conflict'
    assert result['posterior'] is result['canonical_posterior'] is None


def test_capacity_is_per_global_position_and_failure_blocks_current(bindings):
    b=bindings['P2_C2'];view=ComponentBelief(b)
    for i in range(32):view.receive(report(b,rid=f'r{i}',root=f'c{i}',outcome='indeterminate'))
    with pytest.raises(OutOfScope):view.receive(report(b,rid='r32',root='c32'))
    assert view.snapshot()['posterior'] is None


@pytest.mark.parametrize('field,value',[('source_group','other_source'),('repeat_group','bad'),('quality','.79'),
    ('component_id','P2_C1'),('world_seed',1),('capture_root','wrong')])
def test_component_view_rejects_unbound_or_private_inputs(bindings,field,value):
    b=bindings['P2_C2'];view=ComponentBelief(b);r=report(b);r[field]=value
    with pytest.raises(InputError):view.receive(r,capture_root='bridge_capture_1')
