"""Pure synthetic graph checks; no world, observation or posterior execution."""
from copy import deepcopy
import importlib.util
from pathlib import Path
import math,sys
import pytest


@pytest.fixture(scope='module')
def coverage():
    path=Path(__file__).with_name('public_coverage.py')
    spec=importlib.util.spec_from_file_location('public_coverage_under_test',path)
    module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    return module


def fixture(m,*,nodes=None,edges=None,assignments=None):
    nodes=nodes or {'start':[0.,0.,0.]}
    edges=[] if edges is None else edges
    assignments=assignments or [
        ('C1::a','C1','start',('p1','p2')),
        ('C1::b','C1','start',('p2','p3')),
        ('C2::c','C2','start',('p4',)),
    ]
    owners={p:cid for _,cid,_,support in assignments for p in support}
    # Explicit no-opportunity position stays in the registered scope.
    owners['blind']='C2'
    patches={p:dict(component_id=cid,area_m2=1.,area_fraction=1/len(owners)) for p,cid in owners.items()}
    components={cid:dict(patch_ids=sorted(p for p,c in owners.items() if c==cid),
        supported_patch_ids=sorted(p for p,c in owners.items() if c==cid and p!='blind')) for cid in sorted(set(owners.values()))}
    actions=[];geometric=[]
    for aid,cid,node,support in assignments:
        camera=[float(x) for x in nodes[node]];forward=[1.,0.,0.]
        pose='pose:'+m.digest(dict(camera_position_m=camera,forward=forward))
        a=dict(action_id=aid,component_id=cid,local_action_id=aid.split('::',1)[1],node_id=node,
            camera_position_m=camera,forward=forward,pose_group_id=pose,
            support=[dict(patch_id=p,quality=.9) for p in support])
        actions.append(a)
        geometric.append({**{k:v for k,v in a.items() if k not in ('pose_group_id','support')},'platform_position_m':camera})
    catalog=dict(schema_version=m.CATALOG_VERSION,components=components,patches=patches,actions=actions)
    catalog['catalog_sha256']=m.digest(catalog)
    graph_edges=[]
    for a,b in edges:
        for u,v in ((a,b),(b,a)):
            graph_edges.append(dict(id=u+'>'+v,start=u,end=v,length_m=math.dist(nodes[u],nodes[v])))
    geometry=dict(schema_version=m.GEOMETRY_VERSION,component_ids=sorted(components),actions=geometric,
        full_scope_patch_count=len(patches),full_scope_patch_ids=sorted(patches),
        supported_patch_ids=sorted(p for p in patches if p!='blind'),unsupported_patch_ids=['blind'],
        nominal_graph=dict(one_start=True,hidden_obstacles_used=False,weight='physical_length_m',start='start',
            nodes=[dict(id=k,position_m=v) for k,v in nodes.items()],edges=graph_edges))
    return catalog,geometry


def planner(m,**kwargs):
    catalog,geometry=fixture(m,**kwargs)
    return m.PublicCoverage(catalog,geometry,m.CostProfile(1.))


def test_full_nominal_scope_counts_overlap_and_preserves_blind_position(coverage):
    p=planner(coverage);result=p.plan();s=result['summary']
    assert [r['action_id'] for r in result['steps']]==['C1::a','C1::b','C2::c']
    assert s['distinct_nominally_targeted_positions']==4
    assert s['total_qualified_position_occurrences']==5
    assert s['repeated_qualified_position_occurrences']==1
    assert s['nominal_total_cost_s']==pytest.approx(9.6)
    assert s['full_supported_nominal_coverage'] is True
    assert p.unsupported=={'blind'} and s['nominal_full_scope_area_fraction']==pytest.approx(.8)
    assert s['guaranteed_informative_reports'] is False and s['engineering_completion_claim'] is False


def test_route_uses_declared_detour_edges_and_pays_from_previous_component(coverage):
    nodes={'start':[0.,0.,0.],'bend':[0.,2.,0.],'A':[2.,2.,0.],'B':[3.,2.,0.]}
    p=planner(coverage,nodes=nodes,edges=[('start','bend'),('bend','A'),('A','B')],
        assignments=[('C1::a','C1','A',('p1',)),('C2::b','C2','B',('p2',))])
    result=p.plan(component_order=('C1','C2'));first,second=result['steps']
    assert first['distance_m']==4. and first['distance_m']>math.dist(nodes['start'],nodes['A'])
    assert [e['edge_id'] for e in first['route_edges']]==['start>bend','bend>A']
    assert second['from_node']=='A' and second['distance_m']==1.
    assert result['summary']['nominal_total_cost_s']==pytest.approx(11.4)
    assert result['summary']['cross_component_movement_s']==1.
    assert result['summary']['global_start_reset_count']==0


def test_budgeted_plan_filters_unaffordable_views_without_partial_charge(coverage):
    nodes={'start':[0.,0.,0.],'far':[10.,0.,0.]}
    p=planner(coverage,nodes=nodes,edges=[('start','far')],
        assignments=[('C1::a','C1','far',('p1','p2','p3','p4','p5')),
                     ('C2::b','C2','start',('p6',))])
    full=p.plan();assert full['steps'][0]['action_id']=='C1::a'
    prefix=p.prefix(full,3.2)
    assert prefix['summary']['actions']==0 and prefix['summary']['nominal_total_cost_s']==0.
    budgeted=p.plan(budget_s=3.2)
    assert [r['action_id'] for r in budgeted['steps']]==['C2::b']
    assert budgeted['summary']['nominal_total_cost_s']==pytest.approx(3.2)
    assert budgeted['summary']['remaining_budget_s']==pytest.approx(0.)
    assert budgeted['summary']['final_node']=='start'


def test_reference_prefix_and_budgeted_replan_are_explicitly_distinct(coverage):
    p=planner(coverage);r=p.diagnose(6.4)
    assert set(r['plans'])=={'global_new_position_cost','column_order_forward','column_order_reverse'}
    s=r['plans']['global_new_position_cost']['reference_budget_prefix']['summary']
    assert s['actions']==2 and s['next_script_action_cost_s']==pytest.approx(3.2)
    assert s['prefix_is_not_a_maximum_budgeted_coverage_claim'] is True
    assert r['shortest_constructed_full_nominal_plan']['within_budget'] is False
    assert r['conclusions']['absence_of_within_budget_witness_is_not_infeasibility_proof'] is True
    assert r['conclusions']['global_optimality_claimed'] is False
    assert r['contract']['worlds_drawn']==r['contract']['reports_generated']==r['contract']['posteriors_computed']==0


def test_component_order_is_respected_with_one_global_cost_account(coverage):
    p=planner(coverage)
    forward=p.plan(component_order=('C1','C2'));reverse=p.plan(component_order=('C2','C1'))
    assert [s['component_id'] for s in forward['steps']]==['C1','C1','C2']
    assert [s['component_id'] for s in reverse['steps']]==['C2','C1','C1']
    assert forward['summary']['nominal_total_cost_s']==reverse['summary']['nominal_total_cost_s']
    with pytest.raises(ValueError):p.plan(component_order=('C1','C1'))


def test_complete_budgeted_replan_is_not_lost_from_best_witness_summary(coverage):
    # The distant three-position action has better initial gain/cost than
    # each near singleton. Once it is unaffordable, three colocated singleton
    # actions share the first movement and provide a cheaper full witness.
    p=planner(coverage,nodes={'start':[0.,0.,0.],'near':[1.8,0.,0.],'far':[10.,0.,0.]},
        edges=[('start','near'),('near','far')],assignments=[
            ('C1::far','C1','far',('p1','p2','p3')),
            ('C1::near1','C1','near',('p1',)),
            ('C1::near2','C1','near',('p2',)),
            ('C1::near3','C1','near',('p3',)),
            ('C2::start','C2','start',('p4',)),
        ])
    result=p.diagnose(14.6)
    assert all(v['reference_full_nominal']['summary']['nominal_total_cost_s']>14.6 for v in result['plans'].values())
    witness=result['shortest_constructed_full_nominal_plan']
    assert witness['plan_variant']=='budgeted_replanning'
    assert witness['nominal_cost_s']==pytest.approx(14.6) and witness['within_budget'] is True
    assert result['conclusions']['public_full_nominal_coverage_within_budget_demonstrated'] is True


def test_global_pose_cap_can_block_other_component_even_without_its_own_attempt(coverage):
    c,g=fixture(coverage)
    p=coverage.PublicCoverage(c,g,coverage.CostProfile(1.,pose_cap=1))
    r=p.plan()
    assert r['summary']['actions']==1 and r['summary']['max_global_pose_attempts']==1
    assert 'p4' in r['summary']['nominally_unvisited_supported_patch_ids']
    assert not r['summary']['full_supported_nominal_coverage']


def test_report_cap_applies_to_all_support_not_just_new_positions(coverage):
    c,g=fixture(coverage)
    p=coverage.PublicCoverage(c,g,coverage.CostProfile(1.,report_cap=1))
    r=p.plan()
    assert [s['action_id'] for s in r['steps']]==['C1::a','C2::c']
    assert r['summary']['nominally_unvisited_supported_patch_ids']==['p3']
    assert r['summary']['max_nominal_position_report_occurrences']==1


def test_request_cap_preserves_unvisited_scope(coverage):
    c,g=fixture(coverage)
    p=coverage.PublicCoverage(c,g,coverage.CostProfile(1.,request_cap=1))
    r=p.plan();assert r['summary']['end_reason']=='request_cap_reached'
    assert r['summary']['actions']==1 and not r['summary']['full_supported_nominal_coverage']


def test_disconnected_support_cannot_be_teleported_to(coverage):
    p=planner(coverage,nodes={'start':[0.,0.,0.],'isolated':[1.,0.,0.]},
        assignments=[('C1::a','C1','start',('p1',)),('C2::b','C2','isolated',('p2',))])
    r=p.plan();assert r['summary']['nominally_unvisited_supported_patch_ids']==['p2']
    bounds=p.lower_bounds();assert bounds['unreachable_supported_patch_ids']==['p2']
    assert bounds['nominal_total_cost_lower_bound_s'] is None


def test_disjoint_support_group_bound_is_valid_without_claiming_optimum(coverage):
    p=planner(coverage);bounds=p.lower_bounds()
    assert bounds['minimum_actions_lower_bound']==3
    assert bounds['fixed_phase_cost_lower_bound_s']==pytest.approx(9.6)
    assert bounds['lower_bound_is_not_route_witness'] is True
    assert bounds['route_optimality_claimed'] is False


@pytest.mark.parametrize('fault',['catalog_hash','scope','edge_length','wrong_owner','pose_id'])
def test_frozen_public_binding_corruption_is_rejected(coverage,fault):
    c,g=fixture(coverage,nodes={'start':[0.,0.,0.],'A':[1.,0.,0.]},edges=[('start','A')])
    if fault=='catalog_hash':c['actions'][0]['support'][0]['quality']=.8
    elif fault=='scope':g['supported_patch_ids'].remove('p1')
    elif fault=='edge_length':g['nominal_graph']['edges'][0]['length_m']=.1
    elif fault=='wrong_owner':c['actions'][0]['support'].append(dict(patch_id='p4',quality=.9))
    elif fault=='pose_id':c['actions'][0]['pose_group_id']='pose:invented'
    if fault in ('wrong_owner','pose_id'):c['catalog_sha256']=coverage.digest({k:v for k,v in c.items() if k!='catalog_sha256'})
    with pytest.raises(ValueError):coverage.PublicCoverage(c,g,coverage.CostProfile(1.))


def test_input_order_does_not_change_global_tie_break_or_result(coverage):
    c,g=fixture(coverage);before=coverage.PublicCoverage(c,g,coverage.CostProfile(1.)).diagnose(20.)
    c['actions'].reverse();g['actions'].reverse();g['nominal_graph']['nodes'].reverse()
    c['catalog_sha256']=coverage.digest({k:v for k,v in c.items() if k!='catalog_sha256'})
    after=coverage.PublicCoverage(c,g,coverage.CostProfile(1.)).diagnose(20.)
    assert before['plans']==after['plans']


@pytest.mark.parametrize('value',[0.,-1.,float('inf'),float('nan'),True])
def test_travel_conversion_requires_explicit_positive_finite_number(coverage,value):
    with pytest.raises(ValueError):coverage.CostProfile(value)
