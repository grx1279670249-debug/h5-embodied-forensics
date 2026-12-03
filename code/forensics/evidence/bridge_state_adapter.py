"""Typed M2 v2 observation projection plus versioned, lossless side records.

The old M2 schema/readers are used, not replicated. The outer execution tape is
required for time budgets and steps without acquisition; old summarize() is not
a reader for the new tape. M2 truncated retains its action-budget meaning.
"""
from forensics.evidence.schema import (EvidenceUnit,ObservationEvent,RegionObservation,
    SampleObservation,SensorPose,observation_to_dict)


def acquisition_to_event(task:dict, execution:dict, candidate:dict, capture:dict) -> dict:
    event_id=execution['id']+':obs0';detector='synthetic_bridge_sensor_v1';aid=execution['agent_id']
    detections=[];details={}
    for i,d in enumerate(capture['detections']):
        oid=event_id+f':d{i}'
        detections.append(EvidenceUnit(oid,execution['step_index'],candidate['viewpoint_id'],
            d['category'],*d['uv_m'],d['confidence'],d['quality_proxy'],source=f'{detector}:{aid}',
            event_id=event_id,agent_id=aid,coordinate_frame=d['surface_id']+':uv',length_unit='m',
            position_std=tuple(d['position_std_m']),confidence_basis='synthetic_uncalibrated_proxy'))
        details[oid]={k:v for k,v in d.items() if k not in {'uv_m','category','confidence','quality_proxy','position_std_m'}}
    pose=capture['pose_estimate']
    base=ObservationEvent(event_id,execution['episode_id'],task['id'],execution['step_index'],aid,detector,
        candidate['viewpoint_id'],candidate['viewpoint_id'],
        SensorPose('bridge_world',tuple(pose['position_m']),tuple(pose['forward']),basis=pose['basis']),
        'captured',False,execution['elapsed_s'],'s',execution['cumulative_s'],execution['remaining_actions'],
        execution['remaining_actions']==0,tuple(detections),
        tuple(RegionObservation(r['region_id'],tuple(SampleObservation(**p) for p in r['samples']),r['measurement_basis']) for r in capture['regions']))
    return dict(schema_version='bridge_observation.v1',action_execution_id=execution['id'],
        timestamp_sim_s=execution['cumulative_s'],observation_kind='synthetic_state',image=None,
        m2_event=observation_to_dict(base),pose_uncertainty=pose['position_std_m'],
        detection_details=details,current_visibility_basis='ideal_geometric_sensor_proxy')
