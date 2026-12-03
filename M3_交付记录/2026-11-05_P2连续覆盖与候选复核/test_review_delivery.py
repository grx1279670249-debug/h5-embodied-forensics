"""Pure artifact/seed audits; no world, observation or numerical inference."""
from copy import deepcopy
from pathlib import Path
import gzip,hashlib,importlib.util,json
import pytest

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('tested_continuous_delivery_review',HERE/'review_delivery.py')
review=importlib.util.module_from_spec(spec);spec.loader.exec_module(review)


def private_seed_fixture(seed=2026110560):
    # Authoritative public derivation only; it never samples a world.
    from forensics.sim.h5_component_world import derive_component_seed
    return dict(global_world_seed=seed,mixed_world=dict(global_world_seed=seed),
        worlds={cid:dict(component_id=cid,global_world_seed=seed,
            component_seed=derive_component_seed(seed,cid),seed=derive_component_seed(seed,cid))
            for cid in ('P2_C1','P2_C2')})


def test_seed_metadata_uses_the_frozen_128_bit_component_derivation():
    private=private_seed_fixture();review._check_seed(private,2026110560)
    assert all(0<=w['component_seed']<2**128 for w in private['worlds'].values())


def test_untruncated_sha256_component_seed_is_rejected():
    private=private_seed_fixture();cid='P2_C1'
    wrong=int.from_bytes(hashlib.sha256(json.dumps(['h5_component_latent_world_v1',2026110560,cid],
        ensure_ascii=False,separators=(',',':')).encode()).digest(),'big')
    private['worlds'][cid].update(component_seed=wrong,seed=wrong)
    with pytest.raises(ValueError,match='component seed derivation differs'):review._check_seed(private,2026110560)


@pytest.mark.parametrize('fault',['global','component_global','component_identity','component_seed','boolean'])
def test_seed_scope_or_identity_changes_are_not_silently_accepted(fault):
    private=private_seed_fixture();expected=2026110560
    if fault=='global':private['global_world_seed']=2026110561
    elif fault=='component_global':private['worlds']['P2_C2']['global_world_seed']=2026110561
    elif fault=='component_identity':private['worlds']['P2_C1']['component_id']='P2_C2'
    elif fault=='component_seed':private['worlds']['P2_C1']['seed']+=1
    else:expected=True
    with pytest.raises(ValueError):review._check_seed(private,expected)


def test_static_world_ignores_observation_logs_but_keeps_truth_and_configuration():
    initial=dict(global_world_seed=1,worlds={'C':dict(cells={'p':{'b':True}},observation_audits=[])},
        inventory={'C':{'instances':[]}},bearings={'B':{'gap_m':.001}},
        mixed_world=dict(config={'q':.75},fixed_bias={'offset':.001},observation_audits=[]),fixture_overrides={})
    final=deepcopy(initial);final['worlds']['C']['observation_audits']=[{'actual':'event'}]
    final['mixed_world']['observation_audits']=[{'actual':'event'}]
    assert review.static_world(initial)==review.static_world(final)
    final['bearings']['B']['gap_m']=.002
    assert review.static_world(initial)!=review.static_world(final)


def public_reader_fixture(tmp_path,termination='terminated'):
    start=dict(episode_id='reader_fixture',task={'说明':'中文\n公共任务'},snapshot={'ready':True})
    decision=dict(status='chosen',action_id='a0',review_target_track_id=None,context_sha256='preserved_hash')
    step=dict(execution=dict(id='reader_fixture:exec0001',episode_id='reader_fixture',step_index=1,action_id='a0'),
              request_intent=None,snapshot={'values':[1,2.5,-0.0]})
    end=dict(episode_id='reader_fixture',actions=1,end_reason='controller_stopped',snapshot={'execution_ready':False})
    terminal=(dict(status='terminated',action_id=None,reason='no_feasible_reference_action') if termination=='terminated' else
              dict(status='external_smoke_step_limit',reason='explicit seen-world truncation',max_steps=1,full_task_complete=False)
              if termination=='step_limit' else None)
    decisions=[decision]+([terminal] if termination=='terminated' else [])
    public=dict(schema_version='h5.continuous_inventory_public_episode.v2',run_status='PASS',episode_id='reader_fixture',
        start=start,actions=[step],end=end,external_events=[],decisions=decisions,controller_termination=terminal,
        nominal_review_opportunity_inputs_archived=False,
        nominal_review_opportunity_replay='pure public ReviewOpportunityProvider.query(snapshot)',
        full_task_complete=False,formal_effectiveness_claim=False)
    records=[dict(kind='start',start=start),dict(kind='request',step_index=1,request={'action_id':'a0'},decision=decision),
             dict(kind='completed_execution',step=step),dict(kind='end',end=end,controller_termination=terminal)]
    return public,records


def write_reader_files(tmp_path,public,records):
    logical=review.raw(public);physical=gzip.compress(logical,mtime=0)
    (tmp_path/'public.json.gz').write_bytes(physical)
    artifact=dict(path='public.json.gz',bytes=len(physical),sha256=hashlib.sha256(physical).hexdigest(),
        uncompressed_sha256=hashlib.sha256(logical).hexdigest(),logical_bytes=len(logical))
    journal=b''.join(gzip.compress(review.raw(r)+b'\n',mtime=0) for r in records)
    (tmp_path/'journal.jsonl.gz').write_bytes(journal)
    descriptor=dict(path='journal.jsonl.gz',bytes=len(journal),sha256=hashlib.sha256(journal).hexdigest(),is_complete=True)
    return artifact,descriptor


@pytest.mark.parametrize('termination',['terminated','step_limit',None])
def test_completed_reader_keeps_terminal_decision_or_explicit_smoke_boundary(tmp_path,monkeypatch,termination):
    monkeypatch.setattr(review,'HERE',tmp_path)
    public,records=public_reader_fixture(tmp_path,termination);artifact,journal=write_reader_files(tmp_path,public,records)
    def no_bulk(*args,**kwargs):raise AssertionError('public reader must not bulk-decompress its artifact')
    monkeypatch.setattr(review.gzip,'decompress',no_bulk)
    reconstructed,count=review.load_public_from_journal(artifact,journal,episode_id='reader_fixture')
    assert reconstructed==public and count==4
    assert len(reconstructed['decisions'])==(2 if termination=='terminated' else 1)


def test_failed_prefix_without_end_is_never_promoted_to_completed_public_tape(tmp_path,monkeypatch):
    monkeypatch.setattr(review,'HERE',tmp_path)
    public,records=public_reader_fixture(tmp_path);artifact,journal=write_reader_files(tmp_path,public,records[:-1])
    with pytest.raises(ValueError,match='no complete end record'):
        review.load_public_from_journal(artifact,journal,episode_id='reader_fixture')


@pytest.mark.parametrize('fault',['missing_terminal','unfinished_request','duplicate_execution','changed_request_target',
    'unindexed_public_field','logical_hash','trailing_record'])
def test_public_reconstruction_rejects_lost_decisions_or_unrecorded_content(tmp_path,monkeypatch,fault):
    monkeypatch.setattr(review,'HERE',tmp_path);public,records=public_reader_fixture(tmp_path)
    if fault=='missing_terminal':records[-1]['controller_termination']=None
    elif fault=='unfinished_request':records.pop(2)
    elif fault=='duplicate_execution':records.insert(3,deepcopy(records[2]))
    elif fault=='changed_request_target':records[1]['request']['review_target_track_id']='unselected_target'
    elif fault=='unindexed_public_field':public['unrecorded_field']='must not silently disappear'
    elif fault=='trailing_record':records.append({'kind':'unindexed','value':1})
    artifact,journal=write_reader_files(tmp_path,public,records)
    if fault=='logical_hash':artifact['uncompressed_sha256']='0'*64
    with pytest.raises(ValueError):review.load_public_from_journal(artifact,journal,episode_id='reader_fixture')
