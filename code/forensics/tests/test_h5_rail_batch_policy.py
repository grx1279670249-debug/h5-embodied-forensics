"""Public fixed-state scheduler tests; no world reset or private outcomes."""
from copy import deepcopy
from pathlib import Path
import ast
import pytest
from forensics.tests.test_h5_column_location_policy import public_fixture,accepted_failure
from forensics.policies.h5_column_location_policy import ColumnLocationPolicy
from forensics.policies.h5_column_prior_policy import ColumnPriorPolicy
from forensics.policies.h5_rail_batch_policy import RailBatchPolicy,_RailBlockCore,strip_scheduler_metadata,RAILS
from forensics.inference.h5_column_location_controls import digest


def rail_fixture(public_fixture,pointer=0):
    start,_,controls,quotes=public_fixture
    policy=RailBatchPolicy(start['task'],controls,'N-S','rail_block4')
    # White-box public selector fixture; not a claimed physical trajectory.
    policy._delegate._core._zone=1;policy._delegate._core._pointers[1]=pointer
    return policy,deepcopy(start['snapshot']),dict(quotes),start['task']


def take_failed_request(policy,snapshot,quotes,task):
    before=deepcopy(snapshot)
    decision=policy.choose(snapshot,quotes,snapshot['review_state'],[])
    assert snapshot==before
    step=accepted_failure(snapshot,decision,task)
    state=policy.observe(step,decision)
    return decision,step['snapshot'],state


@pytest.mark.parametrize('arm',['N-S','P-S','M-S'])
def test_baseline_exact_old_location_records_after_metadata_removal(public_fixture,arm):
    start,_,controls,quotes=public_fixture;t=start['task'];s=start['snapshot']
    old=ColumnLocationPolicy(t,controls,arm);new=RailBatchPolicy(t,controls,arm,'baseline')
    assert strip_scheduler_metadata(new.snapshot())==old.snapshot()
    a=old.choose(s,quotes,s['review_state'],[]);b=new.choose(s,quotes,s['review_state'],[])
    assert strip_scheduler_metadata(b)==a
    step=accepted_failure(s,a,t)
    assert strip_scheduler_metadata(new.observe(step,b))==old.observe(step,a)


@pytest.mark.parametrize('arm',['N-S','P-S','M-S'])
def test_station_same_input_full_location_output_unchanged(public_fixture,arm):
    start,_,controls,quotes=public_fixture;t=start['task'];s=start['snapshot']
    old=ColumnLocationPolicy(t,controls,arm);new=RailBatchPolicy(t,controls,arm,'rail_block4')
    a=old.choose(s,quotes,s['review_state'],[]);b=new.choose(s,quotes,s['review_state'],[])
    assert b['scheduler_trace']['applies_to_rail'] is False
    assert strip_scheduler_metadata(b)==a
    step=accepted_failure(s,a,t)
    assert strip_scheduler_metadata(new.observe(step,b))==old.observe(step,a)
    assert new.snapshot()['scheduler_state']['last_accepted_rail_visit']['visit_index'] is None


@pytest.mark.parametrize('pointer',[0,1])
def test_four_plus_four_when_both_sides_available_and_region_eight_preserved(public_fixture,pointer):
    p,s,q,t=rail_fixture(public_fixture,pointer);first=p._delegate._core._zones[1]['task_ids'][pointer]
    other=next(x for x in RAILS if x!=first);sequence=[]
    for n in range(8):
        d,s,state=take_failed_request(p,s,q,t);sequence.append(d['task_id'])
        assert state['accepted_requests_in_visit']==n+1
        assert state['scheduler_state']['last_accepted_rail_visit']['consecutive_run']==n%4+1
        assert d['scheduler_trace']['preferred_feasible'] is True
    assert sequence==[first]*4+[other]*4
    assert state['scheduler_state']['last_accepted_rail_visit']['accepted_by_task']==dict.fromkeys(RAILS,4)
    last_history=deepcopy(state['scheduler_state'])
    d=p.choose(s,q,s['review_state'],[])
    assert d['zone_id']=='station:P1' and not d['scheduler_trace']['applies_to_rail']
    assert p.snapshot()['scheduler_state']==last_history


def test_other_side_unavailable_keeps_true_run_five_to_eight(public_fixture):
    p,s,q,t=rail_fixture(public_fixture);left=RAILS[0];right=RAILS[1]
    for aid,a in t['actions'].items():
        if a['task_id']==right:q[aid]=None
    for n in range(8):
        d,s,state=take_failed_request(p,s,q,t)
        assert d['task_id']==left
        history=state['scheduler_state']['last_accepted_rail_visit']
        assert history['consecutive_run']==n+1 and history['accepted_by_task']=={left:n+1,right:0}
        if n>=4:
            trace=d['scheduler_trace'];assert trace['preferred_task_id']==right and trace['preferred_feasible'] is False
            assert trace['fallback_reason']=='preferred_side_unavailable_other_selected'
            assert trace['effective_consecutive_before']==n


def test_early_fallback_switch_resets_only_after_acceptance(public_fixture):
    p,s,q,t=rail_fixture(public_fixture)
    d,s,state=take_failed_request(p,s,q,t);assert d['task_id']==RAILS[0]
    for aid,a in t['actions'].items():
        if a['task_id']==RAILS[0]:q[aid]=None
    before=p.snapshot();d=p.choose(s,q,s['review_state'],[])
    assert d['scheduler_trace']['preferred_task_id']==RAILS[0] and d['task_id']==RAILS[1]
    assert p.snapshot()['scheduler_state']==before['scheduler_state']
    p.observe({'status':'rejected'},d)
    assert p.snapshot()['scheduler_state']==before['scheduler_state']
    d,s,state=take_failed_request(p,s,q,t)
    assert state['scheduler_state']['last_accepted_rail_visit']['consecutive_run']==1
    assert state['scheduler_state']['last_accepted_rail_visit']['accepted_by_task']==dict.fromkeys(RAILS,1)


def test_outer_hash_binding_and_no_factual_state_mutation(public_fixture):
    p,s,q,t=rail_fixture(public_fixture);original=deepcopy(s);d=p.choose(s,q,s['review_state'],[])
    assert s==original
    assert d['scheduler_decision_sha256']==digest({k:v for k,v in d.items() if k!='scheduler_decision_sha256'})
    bad=deepcopy(d);bad['scheduler_trace']['preferred_task_id']=RAILS[1]
    with pytest.raises(ValueError):p.observe({'status':'rejected'},bad)
    p.observe({'status':'rejected'},d);state=p.snapshot()
    assert state['scheduler_sidecar_sha256']==digest({k:v for k,v in state.items() if k!='scheduler_sidecar_sha256'})
    assert state['scheduler_state']['last_accepted_rail_visit']['consecutive_run']==0


def test_core_choose_ast_diff_is_only_scan_hook_and_trace():
    import forensics.policies.h5_column_prior_policy as old
    import forensics.policies.h5_rail_batch_policy as new
    def method(path,classname):
        t=ast.parse(Path(path).read_text());c=next(x for x in t.body if isinstance(x,ast.ClassDef) and x.name==classname)
        return next(x for x in c.body if isinstance(x,ast.FunctionDef) and x.name=='choose')
    left=method(old.__file__,'ColumnPriorPolicy');right=method(new.__file__,'_RailBlockCore')
    class Normalize(ast.NodeTransformer):
        def visit_Assign(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='_scan':node.value=node.value.args[1]
            return self.generic_visit(node)
        def visit_Expr(self,node):
            if isinstance(node.value,ast.Call) and isinstance(node.value.func,ast.Attribute) and node.value.func.attr=='_record_choice':return None
            return self.generic_visit(node)
    assert ast.dump(left)==ast.dump(Normalize().visit(right))
    assert new.VERSION==old.VERSION and new.search_best is old.search_best
    assert new._review_decision is old._review_decision and new._reject_private is old._reject_private
    assert _RailBlockCore.snapshot is ColumnPriorPolicy.snapshot
