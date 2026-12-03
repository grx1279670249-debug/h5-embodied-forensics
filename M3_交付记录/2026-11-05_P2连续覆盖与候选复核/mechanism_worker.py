"""Archive finite controlled mechanisms, separate from natural trajectories."""
from copy import deepcopy
from pathlib import Path
import argparse,json,time
import continuous_runner as runner
from forensics.sim.h5_inventory_env_v2 import MixedEnv,MixedConfig
from forensics.evaluation.h5_inventory_review_evaluation import score_review_episode

def nearest(g,tid,node):
    ids=[a for a in g.tasks[tid]['action_ids'] if g.actions[a]['qualified_patch_ids'] and
         (g.tasks[tid]['task_kind']!='bearing' or g.actions[a]['reference_visibility']['measurement_qualified'])]
    return min(ids,key=lambda a:(g.nominal_action_costs(a,node)['total'],a))
def clean_observation(slot,truth_id='controlled_instance'):
    return dict(uniform={'detection':{truth_id:0.},'classification':{truth_id:0.},'false_positive':.999},
        normal={'position':{truth_id:[0.,0.]},'attributes':{truth_id:{'length_m':0.,'width_m':0.}}})
def run_case(g,wc,output,name,callback,*,budget=1500.,extra=None):
    directory=output/name;directory.mkdir();env=MixedEnv(config=MixedConfig(budget,20),geometry=g,world_config=wc)
    fixtures=dict(inventory_overrides={'P2_C1':[],'P2_C2':[]},
        execution_uniform_overrides={i:{'acquisition':.999} for i in range(1,21)},
        observation_overrides={i:{'uniform':{'false_positive':.999}} for i in range(1,21)})
    fixtures.update(extra or {});steps=[];start=None;started=time.process_time()
    def step(request):
        runner.journal(directory/'execution_journal.jsonl.gz',dict(kind='request',request=request))
        result=env.step(request);steps.append(result)
        runner.journal(directory/'execution_journal.jsonl.gz',dict(kind='completed_execution',step=result))
        if result['end_reason']=='analysis_blocked':raise RuntimeError(str(result['execution']))
        return result
    try:
        start=env.reset(2026110450,episode_id=name,**fixtures)
        runner.save(directory/'initial_private.json.gz',env.private_snapshot(),compressed=True)
        runner.journal(directory/'execution_journal.jsonl.gz',dict(kind='start',start=start))
        callback(env,step)
        public=dict(run_status='PASS',episode_id=name,start=start,actions=steps,end=env.finish(),external_events=env.external_events())
        private=env.private_snapshot();review=env.candidate_review_audit();score=runner.score_episode(public,private)
        verification=score_review_episode(public,review,geometry=g,geometry_audits=private['review_geometry_audits'])
        artifacts={}
        for key,value in [('public',public),('private',private),('scores',score),('facts',env.ledger.audit()),
            ('typed_audit',env.typed_state.audit()),('numerical',env.numerical_audit()),('review_audit',review)]:
            artifacts[key]=runner.save(directory/(key+'.json.gz'),value,compressed=True)
        record=dict(status='PASS',case_id=name,role='controlled_mechanism_not_natural_world',global_seed=2026110450,
            actions=len(steps),total_cost_s=score['total_cost_s'],review_verification=verification,
            review_outcomes=[e['outcome'] for e in review['events']],artifacts=artifacts,cpu_s=time.process_time()-started)
        runner.save(directory/'result.json',record);return record
    except Exception:
        import traceback
        partial=dict(status='FAIL',traceback=traceback.format_exc(),start=start,actions=steps)
        runner.save(directory/'failure.json',partial)
        if start is not None:
            for name,value in [('facts_partial',env.ledger.audit()),('private_partial',env.private_snapshot()),('review_partial',env.candidate_review_audit())]:
                runner.save(directory/(name+'.json.gz'),value,compressed=True)
        raise
    finally:g.clear_route_cache()
def review_choice(env):
    state=env.snapshot();rows=[r for r in env.public_review_opportunities(state) if r['opportunity']['template_all_qualified']]
    if not rows:raise RuntimeError('controlled clue has no finite-template review opportunity')
    chosen=min(rows,key=lambda r:(env.geometry.nominal_action_costs(r['opportunity']['action_id'],state['agent']['node_id'])['total'],r['opportunity']['action_id']))
    return dict(action_id=chosen['opportunity']['action_id'],review_target_track_id=chosen['target_track_id'])
def main():
    p=argparse.ArgumentParser();p.add_argument('--prepared',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    inputs=runner.load_inputs(a.prepared,a.prepared/'selection.json',a.prepared/'route_budget.json');runner.check_old_protections()
    before=runner.sources(a.prepared,a.prepared/'selection.json',a.prepared/'route_budget.json')
    g=runner.make_geometry(inputs);wc=inputs['world_config'];a.output.mkdir(parents=True,exist_ok=False);results=[]
    def run(name,callback,**kwargs):
        row=run_case(g,wc,a.output,name,callback,**kwargs);results.append(row);print(json.dumps(dict(case=name,status='PASS',actions=row['actions'])),flush=True)
    def eight(env,step):
        for tid in env.public_task()['scheduler_task_order']:step({'action_id':nearest(g,tid,env.snapshot()['agent']['node_id'])})
    run('eight_task_continuation',eight)
    tid='inventory:P2_C1';aid=nearest(g,tid,g.start);uv=g.patches[g.actions[aid]['qualified_patch_ids'][0]]['uv_m']
    true=dict(truth_id='controlled_instance',category='crack',uv_m=uv,attributes=dict(length_m=.2,width_m=.001))
    positive=dict(inventory_overrides={'P2_C1':[true],'P2_C2':[]},
        fixed_bias_overrides=dict(inventory_position=[0.,0.],inventory_attributes=dict(length_m=0.,width_m=0.,area_m2=0.)),
        observation_overrides={i:clean_observation(i) for i in (1,2,3)})
    def support(env,step):
        step({'action_id':aid});result=step(review_choice(env));assert result['review_receipt']['outcome']=='support'
    run('true_clue_new_capture_support',support,extra=positive)
    negative=dict(inventory_overrides={'P2_C1':[],'P2_C2':[]},fixed_bias_overrides={'inventory_position':[0.,0.]},
        observation_overrides={1:{'uniform':{'false_positive':0.},'normal':{'position':{'__false__':[0.,0.]}}},2:{'uniform':{'false_positive':.999}}})
    def refute(env,step):
        step({'action_id':aid});result=step(review_choice(env));assert result['review_receipt']['outcome']=='refutation'
        assert len(result['snapshot']['typed_state']['tasks'][tid]['tracks'])==1
    run('false_clue_counterevidence_without_deletion',refute,extra=negative)
    conflict=deepcopy(positive);conflict['observation_overrides'][3]['uniform']['detection']['controlled_instance']=.999
    def conflicted(env,step):
        step({'action_id':aid});x=step(review_choice(env));y=step(review_choice(env))
        assert x['review_receipt']['outcome']=='support' and y['review_receipt']['outcome']=='refutation'
        states=y['snapshot']['review_state']['tasks'][tid]['candidates'].values();assert any(s['review_evidence_status']=='conflict' for s in states)
    run('support_counterevidence_conflict',conflicted,extra=conflict)
    ambiguity=deepcopy(positive);ambiguity['observation_overrides'][2]['uniform']['classification']['controlled_instance']=.999
    ambiguity['observation_overrides'][2]['uniform']['classification_choice']={'controlled_instance':0.}
    def ambiguous(env,step):
        step({'action_id':aid});r=step(review_choice(env));assert r['review_receipt']['outcome']=='unknown'
        assert r['review_receipt']['reason']=='nearby_detection_or_track_association_ambiguous'
    run('category_association_ambiguity',ambiguous,extra=ambiguity)
    failure=deepcopy(negative);failure['execution_uniform_overrides']={1:{'acquisition':.999},2:{'acquisition':0.}}
    def failed(env,step):
        step({'action_id':aid});r=step(review_choice(env));assert r['review_receipt']['outcome']=='unknown' and not r['observations']
    run('failed_review_capture_is_unknown',failed,extra=failure)
    def duplicate(env,step):
        r=step({'action_id':aid});cost=env.ledger.cost_s
        assert env.receive_observation(r['observations'][0],'controlled_duplicate')['status']=='duplicate'
        assert env.ledger.cost_s==cost
    run('duplicate_source_no_extra_evidence',duplicate,extra=positive)
    bearing=nearest(g,'bearing:P2_B_G1',g.start);quote=g.nominal_action_costs(bearing,g.start)
    ref=g.tasks['bearing:P2_B_G1']['property_contracts']['offset_m']['nominal_reference_position_m']
    def missing(env,step):
        r=step({'action_id':bearing});assert all(v['value'] is None for v in r['observations'][0]['measurements'].values())
    run('bearing_missing_reference_stays_missing',missing,extra=dict(visibility_occluders=[dict(lower_m=[v-.003 for v in ref],upper_m=[v+.003 for v in ref])]))
    def pending(env,step):
        r=step({'action_id':bearing});assert r['end_reason']=='processing_pending' and not r['observations']
    run('paid_capture_pending_processing',pending,budget=quote['total']-.4)
    def partial(env,step):
        r=step({'action_id':bearing});assert r['end_reason']=='budget_exhausted' and not r['observations'] and r['execution']['travelled_distance_m']>0
    run('partial_movement_budget_exit',partial,budget=.5+quote['movement']/2)
    runner.assert_hashes(before);runner.check_old_protections()
    runner.save(a.output/'completion.json',dict(status='PASS',cases=results,expected_cases=10,completed_cases=len(results),
        role='controlled_mechanisms',new_natural_worlds=0,source_hashes=before,scientific_comparison=False))
if __name__=='__main__':main()
