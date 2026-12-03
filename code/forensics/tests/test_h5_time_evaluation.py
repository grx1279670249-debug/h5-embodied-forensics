"""Literal dual-belief execution fixtures; no inference or generated worlds."""
from copy import deepcopy
import pytest

from forensics.evaluation.h5_time_evaluation import (
    EvaluationError, compact_score, score_episode, summarize,
)


PIDS=tuple(f'p{i:03d}' for i in range(144))
SUPPORTED=PIDS[:132]
ARMS={
    'neutral':dict(policy_id='hybrid',selection_prior_variant='area_neutral',reporting_prior_variant='area_neutral'),
    'select_only':dict(policy_id='hybrid',selection_prior_variant='structural',reporting_prior_variant='area_neutral'),
    'report_only':dict(policy_id='hybrid',selection_prior_variant='area_neutral',reporting_prior_variant='structural'),
    'both':dict(policy_id='hybrid',selection_prior_variant='structural',reporting_prior_variant='structural'),
    'hq':dict(policy_id='high_quality',selection_prior_variant='structural',reporting_prior_variant='structural'),
}


def posterior(positive=.01,any_probability=.5):
    values={pid:dict(event=.01,eligible=1.,mimic=0.) for pid in PIDS}
    values[PIDS[0]]['event']=positive
    return dict(status='ok',patches=values,**{'global':dict(any_event=any_probability)})


def report(outcome='buckling_cue',rid='r0',pid=PIDS[0]):
    return dict(id=rid,patch_id=pid,source_group='visual_0',quality=.8,
                qualification=outcome!='indeterminate',outcome=outcome)


def snapshot(reports,prior,probability=.01):
    return dict(status='ready',current=True,execution_gate=None,
        projection=dict(status='ready',payload=dict(reports=deepcopy(reports),prior=dict(tag=prior))),
        posterior=posterior(probability,.8 if probability>.1 else .5))


def fixture(*,requests=1,world=0,arm_id='both',damage=True,unsupported_damage=True,
            outcome='buckling_cue',report_at=1,cost=3.2,report_probability=.8,selection_probability=.2):
    arm=ARMS[arm_id];eid=f'world_{world:03d}_{arm_id}'
    base=dict(reports=[],scope=dict(patches=[dict(id=pid,area_m2='3' if i==0 else '1') for i,pid in enumerate(PIDS)]))
    def pair(reports):
        return dict(provenance_snapshot=snapshot(reports,arm['reporting_prior_variant'],report_probability if reports else .01),
            selection_provenance_snapshot=snapshot(reports,arm['selection_prior_variant'],selection_probability if reports else .01))
    start=dict(episode_id=eid,base_payload=base,**pair([]));actions=[]
    for i in range(1,requests+1):
        reports=[report(outcome)] if report_at is not None and i>=report_at else []
        actions.append(dict(execution=dict(episode_id=eid,step_index=i,action_id=f'a{i}',
            cost_s=dict(request_checks=0.,movement=0.,preparation=0.,acquisition=cost,processing=0.),
            elapsed_s=cost,cumulative_s=i*cost,nominal_camera_pose=dict(position_m=[float(i),0.,1.],forward=[-1.,0.,0.]),
            acquisition_success=True,processing_completed=True,failure_reason=None),**pair(reports)))
    final=actions[-1] if actions else start
    end=dict(episode_id=eid,actions=requests,simulated_s=requests*cost,completion_claim=None,full_task_complete=False,
        driver_end_reason='no_feasible_candidate',**{name:deepcopy(final[name]) for name in ('provenance_snapshot','selection_provenance_snapshot')})
    public=dict(episode_id=eid,arm_id=arm_id,**arm,illumination=1.,run_status='PASS',start=start,actions=actions,end=end)
    cells={pid:dict(b=(damage and i==0) or (unsupported_damage and i==143),e=True,m=False) for i,pid in enumerate(PIDS)}
    private=dict(meta=dict(episode_id=eid,arm_id=arm_id,**arm,world_index=world),
        environment=dict(world=dict(cells=cells,branch='S' if world==0 else 'F',source_degraded=False,
                                    **{'lambda':None if world==0 else .5})))
    catalog=dict(patches={pid:dict(area_fraction=(3 if i==0 else 1)/146) for i,pid in enumerate(PIDS)},
        actions=[dict(action_id=f'a{i}',support=[dict(patch_id=p,quality=.8) for p in sorted({PIDS[0],PIDS[(i-1)%132]})]) for i in range(1,403)])
    return public,private,catalog


def scored(**kwargs):
    public,private,catalog=fixture(**kwargs)
    return score_episode(public,private,SUPPORTED,catalog=catalog,expected_arm=dict(arm_id=public['arm_id'],**ARMS[public['arm_id']]))


def test_reporting_stream_is_scored_and_selection_stream_is_separate():
    s=scored(arm_id='select_only')
    expected=(3*(.8-1)**2+(.01-1)**2+142*.01**2)/146
    assert s['terminal']['metrics']['full_scope.area_brier']==pytest.approx(expected)
    assert s['terminal']['selection_metrics']['full_scope.area_brier']!=s['terminal']['metrics']['full_scope.area_brier']
    assert s['selection_prior_variant']=='structural' and s['reporting_prior_variant']=='area_neutral'
    assert s['same_acquired_evidence_in_both_streams']


def test_extended_request_tape_preserves_8_16_32_prefixes():
    s=scored(requests=40,report_at=40)
    assert s['action_count']==40 and len(s['checkpoints'])==41
    assert [r['actual_prefix'] for r in s['requested_prefixes']]==[0,8,16,32]
    assert s['requested_prefixes'][-1]['metrics']['informative_positions']==0
    assert s['first_true_b_informative']['prefix']==40
    assert s['first_true_b_informative']['time_s']==pytest.approx(128.)


def test_time_curve_uses_only_completed_evidence_and_labels_early_end():
    s=scored(requests=2,report_at=2,cost=60.)
    before,after=s['time_points'][:2]
    assert before['requested_time_s']==100 and before['source_prefix']==1 and before['source_time_s']==60
    assert before['action_in_progress'] and before['next_publication_time_s']==120
    assert before['metrics']['informative_positions']==0
    assert after['source_prefix']==2 and after['metrics']['informative_positions']==1
    assert after['post_termination_extension'] and not after['reached_requested_time']
    assert not after['new_evidence_imputed']
    assert s['total_cost_s']==120 and s['remaining_budget_s']==480


def test_exact_publication_time_uses_that_report_without_future():
    s=scored(requests=2,report_at=2,cost=50.)
    p=s['time_points'][0]
    assert p['source_prefix']==2 and p['source_time_s']==100
    assert p['reached_requested_time'] and not p['action_in_progress']
    assert not p['post_termination_extension']


def test_nominal_targeting_distinguishes_capture_failure_from_never_selected():
    public,private,catalog=fixture(requests=1,report_at=None)
    public['actions'][0]['execution'].update(acquisition_success=False,processing_completed=False,failure_reason='acquisition_failure')
    s=score_episode(public,private,SUPPORTED,catalog=catalog)
    f=s['evidence_funnel']
    assert f['unsupported_true_b']==[PIDS[-1]]
    assert f['targeted_without_report_true_b']==[PIDS[0]]
    assert f['supported_never_targeted_true_b']==[]
    assert s['acquisition_failures']==1


def test_no_catalog_does_not_invent_a_zero_targeting_loss():
    public,private,_=fixture(report_at=None)
    s=score_episode(public,private,SUPPORTED)
    assert s['evidence_funnel'] is None
    assert s['terminal']['metrics']['nominally_targeted_positions'] is None


@pytest.mark.parametrize('outcome,informative',[('indeterminate',False),('suspected',False),('buckling_cue',True),('local_no_detection',True)])
def test_funnel_qualification_information_and_truth_are_distinct(outcome,informative):
    s=scored(outcome=outcome)
    f=s['evidence_funnel']
    assert f['informative_true_b']==([PIDS[0]] if informative else [])
    assert f['reported_without_information_true_b']==([] if informative else [PIDS[0]])
    if outcome=='local_no_detection':assert s['first_true_b_cue_time_s'] is None


def test_absent_positive_denominators_and_missing_first_event_stay_undefined():
    s=scored(damage=False,unsupported_damage=False,report_at=None)
    assert s['terminal']['metrics']['truth_positive.area_brier'] is None
    assert s['first_true_b_informative']['time_s'] is None
    assert s['first_true_b_informative']['no_event_reason']=='no_true_damage_in_world'


@pytest.mark.parametrize('mutation,match',[
    ('missing_selection','explicit reporting'),('selection_future','same acquired'),
    ('report_future','same acquired'),('selection_stale','blocked/stale'),
    ('prior_changed','prior changed'),('arm_changed','arm identity'),
    ('failed','failed/incomplete'),('too_many_requests','request envelope'),
    ('unsupported','unsupported'),('capture_failed','successful acquisition'),
    ('pose_cap','geometry request cap'),('time_overflow','simulation budget'),
    ('extra_end_evidence','end adds/removes'),('missing_action','absent from frozen'),
])
def test_invalid_tapes_fail_closed(mutation,match):
    public,private,catalog=fixture(requests=4 if mutation=='pose_cap' else 2)
    if mutation=='missing_selection':public['actions'][0].pop('selection_provenance_snapshot')
    elif mutation in ('selection_future','report_future'):
        name='selection_provenance_snapshot' if mutation=='selection_future' else 'provenance_snapshot'
        public['actions'][0][name]['projection']['payload']['reports'].append(report(rid='future'))
    elif mutation=='selection_stale':public['actions'][0]['selection_provenance_snapshot']['current']=False
    elif mutation=='prior_changed':public['actions'][0]['provenance_snapshot']['projection']['payload']['prior']['tag']='changed'
    elif mutation=='arm_changed':public['selection_prior_variant']='different'
    elif mutation=='failed':public['run_status']='FAIL'
    elif mutation=='too_many_requests':public['actions']=[{}]*433;public['end']['actions']=433
    elif mutation=='unsupported':
        for n in ('provenance_snapshot','selection_provenance_snapshot'):
            public['actions'][0][n]['projection']['payload']['reports'][0]['patch_id']=PIDS[-1]
    elif mutation=='capture_failed':public['actions'][0]['execution']['acquisition_success']=False
    elif mutation=='pose_cap':
        for x in public['actions']:x['execution']['nominal_camera_pose']['position_m']=[1.,0.,1.]
    elif mutation=='time_overflow':
        public,private,catalog=fixture(requests=2,cost=301.)
    elif mutation=='extra_end_evidence':
        for n in ('provenance_snapshot','selection_provenance_snapshot'):
            public['end'][n]['projection']['payload']['reports'].append(report(rid='new_end'))
    elif mutation=='missing_action':public['actions'][0]['execution']['action_id']='absent'
    with pytest.raises(EvaluationError,match=match):score_episode(public,private,SUPPORTED,catalog=catalog)


def test_33_unique_reports_at_one_position_are_rejected():
    public,private,catalog=fixture(requests=33)
    for i,action in enumerate(public['actions'],1):
        for n in ('provenance_snapshot','selection_provenance_snapshot'):
            action[n]['projection']['payload']['reports']=[report(rid=f'r{j}') for j in range(i)]
    for n in ('provenance_snapshot','selection_provenance_snapshot'):
        public['end'][n]=deepcopy(public['actions'][-1][n])
    with pytest.raises(EvaluationError,match='report cap'):score_episode(public,private,SUPPORTED,catalog=catalog)


def test_stream_aliases_may_differ_but_scientific_reports_must_match():
    public,private,catalog=fixture(requests=2)
    for record in [*public['actions'],public['end']]:
        record['selection_provenance_snapshot']['projection']['payload']['reports'][0]['id']='selection_alias'
    s=score_episode(public,private,SUPPORTED,catalog=catalog)
    assert s['same_acquired_evidence_in_both_streams']


def all_scores():
    rows=[]
    for w in range(2):
        for arm in ARMS:
            rows.append(scored(world=w,arm_id=arm,damage=w==0,unsupported_damage=False,
                report_at=None if arm=='hq' else 1,cost=60. if arm=='hq' else 120.))
    return rows


def test_summary_has_explicit_five_arm_world_design_and_dual_diagnostics():
    s=summarize(all_scores(),expected_arms=ARMS,expected_worlds=2,bootstrap_replicates=10,
        comparisons=[dict(left='both',right='neutral',label='complete prior route')])
    assert s['episodes']==10 and s['independent_worlds']==2 and len(s['groups'])==5
    assert len(s['paired_comparisons'])==1 and len(s['strata'])==20
    assert s['groups'][0]['metrics']['terminal']['truth_positive.area_brier']['defined_worlds']==1
    assert s['groups'][0]['metrics']['terminal']['truth_positive.area_brier']['undefined_worlds']==1
    assert s['groups'][-1]['first_true_b_informative']['censored_worlds']==1
    assert s['groups'][-1]['first_true_b_cue']['censored_worlds']==1
    assert s['groups'][0]['first_true_b_cue']['event_worlds']==1
    assert s['groups'][-1]['funnel_counts']['targeted_without_report_true_b']==1
    assert s==summarize([compact_score(x) for x in all_scores()],expected_arms=ARMS,expected_worlds=2,
        bootstrap_replicates=10,comparisons=[dict(left='both',right='neutral',label='complete prior route')])


def test_summary_time_points_keep_initial_belief_until_publication():
    s=summarize(all_scores(),expected_arms=ARMS,expected_worlds=2,bootstrap_replicates=5,comparisons=[])
    first=s['groups'][0]['time_points'][0]
    assert first['requested_time_s']==100 and first['in_progress_worlds']==2
    assert first['metrics']['informative_positions']['mean']==0
    assert s['groups'][0]['time_points'][1]['ended_earlier_worlds']==2
    assert s['groups'][0]['time_points'][1]['metrics']['informative_positions']['mean']==1


def test_pooled_conditional_difference_has_its_own_area_ratio_interval():
    rows=[]
    arms={k:ARMS[k] for k in ('neutral','both')}
    for w in range(2):
        for arm in arms:
            public,private,catalog=fixture(world=w,arm_id=arm,unsupported_damage=False,
                report_probability=.8 if arm=='both' and w==0 else .2)
            # Different positive areas across worlds make ratio and world means
            # distinct; the geometry remains identical across each paired arm.
            if w==1:
                for pid in PIDS[1:4]:private['environment']['world']['cells'][pid]['b']=True
            rows.append(score_episode(public,private,SUPPORTED,catalog=catalog))
    s=summarize(rows,expected_arms=arms,expected_worlds=2,
        comparisons=[dict(left='both',right='neutral')],bootstrap_replicates=100)
    pair=s['paired_comparisons'][0]
    pooled=pair['conditional_area_pooled']['truth_positive']['terminal']
    assert pooled['mean']==pytest.approx(-.6*3/9)
    assert pair['metrics']['terminal.truth_positive.area_brier']['mean']==pytest.approx(-.3)
    assert pooled['defined_resamples']==100 and pooled['undefined_resamples']==0
    assert pooled['ci95_world_bootstrap'] is not None


def test_all_negative_worlds_keep_conditional_pooled_interval_undefined():
    arms={k:ARMS[k] for k in ('neutral','both')}
    rows=[scored(world=w,arm_id=arm,damage=False,unsupported_damage=False,report_at=None)
          for w in range(2) for arm in arms]
    result=summarize(rows,expected_arms=arms,expected_worlds=2,bootstrap_replicates=10)
    pooled=result['paired_comparisons'][0]['conditional_area_pooled']['truth_positive']['terminal']
    assert pooled['mean'] is None and pooled['ci95_world_bootstrap'] is None
    assert pooled['defined_resamples']==0 and pooled['undefined_resamples']==10


@pytest.mark.parametrize('mutation,match',[('missing','missing'),('duplicate','duplicate'),
    ('truth','different private worlds'),('failed','failed or foreign'),('arm','declared arm'),
    ('budget','different declared scope'),('unknown_pair','unknown comparison')])
def test_summary_cannot_silently_skip_or_relabel_arms(mutation,match):
    rows=all_scores();comparisons=[]
    if mutation=='missing':rows.pop()
    elif mutation=='duplicate':rows.append(deepcopy(rows[-1]))
    elif mutation=='truth':rows[-1]['static_world_sha256']='changed'
    elif mutation=='failed':rows[-1]['status']='FAIL'
    elif mutation=='arm':rows[-1]['policy_id']='different'
    elif mutation=='budget':rows[-1]['request_cap']=32
    elif mutation=='unknown_pair':comparisons=[dict(left='unknown',right='both')]
    with pytest.raises(EvaluationError,match=match):
        summarize(rows,expected_arms=ARMS,expected_worlds=2,comparisons=comparisons,bootstrap_replicates=5)
