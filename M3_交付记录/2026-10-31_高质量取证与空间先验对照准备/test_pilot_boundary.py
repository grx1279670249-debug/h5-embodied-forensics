"""Real engine public snapshot boundary and one complete HQ driver fixture."""
import importlib.util
import json
from pathlib import Path

from forensics.scripts.h5_model_a_design import base_payload
from forensics.sim.h5_model_a_geometry import get_geometry
from forensics.sim.h5_separated_env import SeparatedModelAEnv


HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('h5_pilot_boundary',HERE/'pilot_runner.py')
pilot=importlib.util.module_from_spec(spec)
spec.loader.exec_module(pilot)


def test_actual_snapshot_serialization_after_capture_preserves_report_counts():
    geometry=get_geometry();base=base_payload()
    env=SeparatedModelAEnv(world_base_payload=base,agent_base_payload=base,geometry=geometry)
    start=env.reset(9921,episode_id='boundary_fixture',execution_uniform_overrides={1:{'acquisition':.999}})
    initial=pilot.public_high_quality_counts(start['provenance_snapshot'],geometry.patches)
    assert sum(initial['counts'].values())==0
    step=env.step({'action_id':geometry.fixed_sequence()[0]})
    snapshot=step['provenance_snapshot']
    before=pilot.digest(snapshot)
    counts=pilot.public_high_quality_counts(snapshot,geometry.patches)
    reports=snapshot['projection']['payload']['reports']
    assert reports
    expected={p:sum(r['patch_id']==p and float(r['quality'])>=.8 for r in reports)
              for p in geometry.patches}
    assert counts['counts']==expected
    assert pilot.digest(snapshot)==before
    env.finish()


def test_complete_real_quality_driver_regression(tmp_path):
    manifest=json.loads((HERE/'run_v2/manifest.json').read_text())
    world=manifest['worlds'][0]
    base=base_payload()
    geometry=get_geometry();catalog=pilot.build_public_catalog(geometry)
    specification=dict(episode_id='boundary_hq',policy_id=pilot.HQ_POLICY,
                       prior_variant='center',illumination='1',world_index=world['world_index'])
    result=pilot.run_episode(specification,world,base,base,geometry,catalog,tmp_path/'episode')
    assert result['status']=='PASS' and result['requests']==8
    assert len(result['action_ids'])==8
    receipt=json.loads((tmp_path/'episode/receipt.json').read_text())
    assert receipt['static_world_match'] and len(receipt['files'])==5
