"""Versioned ideal x metrology functional branch, outside the prior trial.

The physical WholeBridgeEnv.step body and factual ledger remain unchanged.
Only reset's local world factory is rebound, before any world or fact exists.
"""
from collections import OrderedDict
from copy import deepcopy
from dataclasses import asdict
import math
from types import FunctionType

from forensics.evidence.h5_mixed_ledger import sha, need
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry, WholeBridgeGeometryConfig
from forensics.sim.h5_bridge_env import WholeBridgeEnv, WholeBridgeConfig
from forensics.sim.h5_bridge_world import WholeBridgeWorld, MixedWorldConfig
from forensics.evaluation.h5_mixed_evaluation import _property_view, _source_reading

VERSION='h5.bearing_x_ideal_functional.v1'
X='bearing_to_pedestal_offset_x_m'
YZ=('offset_m','gap_m')
PROPERTIES=(*YZ,X)


def finite(value):
    need(type(value) in (int,float) and math.isfinite(value),'finite x fixture required')
    return float(value)


class BearingXGeometry(WholeBridgeGeometry):
    def __init__(self, base=None, *, depth_capable=True, registration_valid=True):
        need(type(depth_capable) is bool and type(registration_valid) is bool,'explicit x capability flags required')
        if base is None:base=WholeBridgeGeometry(WholeBridgeGeometryConfig(column_inventory_extra_limit=128))
        need(type(base) is WholeBridgeGeometry,'unchanged base geometry required')
        self.__dict__.update(base.__dict__)
        self.tasks=deepcopy(base.tasks);self.actions=deepcopy(base.actions)
        self._quality_arrays=dict(base._quality_arrays);self._bearing_visibility=deepcopy(base._bearing_visibility)
        self._trees=OrderedDict();self.column_geometry=self
        self.x_action_by_component={};self.yz_action_by_component={}
        for tid,task in self.tasks.items():
            if task['task_kind']!='bearing':continue
            cid=task['component_id'];old=task['property_contracts']['offset_m']
            target=old['nominal_target_position_m'];reference=old['nominal_reference_position_m']
            nominal=target[0]-reference[0]
            task['required_properties']=list(PROPERTIES)
            task['engineering_bearing_type']='ordinary_plate_elastomeric'
            task['property_contracts'][X]=dict(unit='m',axis='world_x_positive',axis_vector_world=[1.,0.,0.],
                reference_id=task['reference_id'],nominal_value=0.,nominal_feature_difference_m=nominal,
                target_feature='registered_bearing_front_centre',reference_feature='registered_pedestal_front_centre',
                nominal_target_position_m=list(target),nominal_reference_position_m=list(reference),
                definition='current signed target-minus-reference x difference minus its own nominal difference',
                measurement_basis='ideal_synthetic_registered_three_dimensional_geometry',
                ideal_fixture_only=True,fixed_bias_m=0.,random_residual_std_m=0.,
                actual_pixel_metrology_or_field_calibration=False,not_rubber_shear=True,not_interface_sliding=True,
                latent_attribute_does_not_deform_collision_geometry=True)
            old_ids=list(task['action_ids'])
            for aid in old_ids:self.actions[aid]['supported_measurement_properties']=list(YZ)
            base_id=sorted(old_ids)[0];new_id=base_id+'::measure_x'
            action=deepcopy(self.actions[base_id]);action.update(action_id=new_id,mode='measure_x',
                supported_measurement_properties=[X],x_measurement_profile=dict(
                    depth_capable=depth_capable,registration_valid=registration_valid,
                    basis='explicit_ideal_3d_geometry_capability_not_monocular_depth',
                    field_calibrated=False,source_id='visual_0'))
            action['phase_costs']=dict(action['phase_costs'],acquisition=4.,processing=.8)
            self.actions[new_id]=action;task['action_ids']=sorted([*old_ids,new_id])
            self._quality_arrays[new_id]=self._quality_arrays[base_id]
            self._bearing_visibility[new_id]=deepcopy(self._bearing_visibility[base_id])
            self.x_action_by_component[cid]=new_id;self.yz_action_by_component[cid]=base_id

    def public_catalog(self):
        catalog=super().public_catalog()
        catalog.pop('catalog_sha256')
        catalog.update(schema_version=VERSION+'.catalog',bearing_property_obligations=60,
            bearing_x_ideal_function_only=True,main_trial_uses_this_catalog=False)
        # Production catalog uses compact sorted JSON, not ledger pretty JSON.
        from forensics.sim.h5_bridge_geometry import _digest
        catalog['catalog_sha256']=_digest(catalog)
        return catalog


def x_qualification(action,visibility):
    profile=action['x_measurement_profile']
    if not visibility['target_qualified']:return False,'target_not_qualified'
    if not visibility['reference_qualified']:return False,'reference_not_qualified'
    if not profile['depth_capable']:return False,'three_dimensional_capability_unavailable'
    if not profile['registration_valid']:return False,'registered_feature_transform_unavailable'
    return True,'ideal_registered_3d_target_and_reference'


class BearingXWorld(WholeBridgeWorld):
    def __init__(self,geometry,global_seed,*,x_values,**kwargs):
        super().__init__(geometry,global_seed,**kwargs)
        need(isinstance(x_values,dict) and set(x_values)==set(self._bearings),'all twenty private x fixtures required')
        self._x_values={cid:finite(v) for cid,v in x_values.items()}
        self._x_fixture_sha=sha(self._x_values)

    def _bearing_body(self,action_id,capture_root,slot,occluders,uniforms,normals):
        action=self.geometry.actions[action_id]
        if action.get('mode')!='measure_x':
            return super()._bearing_body(action_id,capture_root,slot,occluders,uniforms,normals)
        need(sha(self._x_values)==self._x_fixture_sha,'x fixture changed within episode')
        task=self.geometry.tasks[action['task_id']];contract=task['property_contracts'][X]
        coverage=self._coverage(action_id,occluders)
        visibility=self.geometry.bearing_reference_visibility(action_id,occluders)
        qualified,reason=x_qualification(action,visibility)
        cid=action['component_id'];delta=self._x_values[cid]
        current_target=contract['nominal_target_position_m'][0]+delta
        current_reference=contract['nominal_reference_position_m'][0]
        estimate=(current_target-current_reference)-contract['nominal_feature_difference_m']
        value=dict(status='not_observable',value=None,std=None,unit='m',reference_id=contract['reference_id'],
            reference_observed=visibility['reference_qualified'],reason=reason,axis='world_x_positive',nominal_value=0.)
        if qualified:value.update(status='estimated',value=estimate,std=0.)
        details=dict(qualified_patch_ids=[r['patch_id'] for r in coverage if r['status']=='observed'],
            eligible_truth_ids=[],detection_bindings=[],reference_visibility=visibility,
            measurement_statuses={X:dict(truth=delta,estimated=qualified,reference_observed=visibility['reference_qualified'],
                current_target_feature_x_m=current_target,current_reference_feature_x_m=current_reference,
                nominal_feature_difference_m=contract['nominal_feature_difference_m'],
                estimate=estimate if qualified else None,fixed_calibration_residual=0.,residual=0.,reported_std=0.)},
            ideal_x_fixture_only=True,x_public_profile=deepcopy(action['x_measurement_profile']))
        return dict(status='completed',coverage=coverage,detections=[],measurements={X:value}),details

    def private_snapshot(self):
        result=super().private_snapshot()
        for cid,row in result['bearings'].items():row[X]=self._x_values[cid]
        result.update(schema_version=VERSION+'.private',x_fixture=deepcopy(self._x_values),
                      x_fixture_sha256=self._x_fixture_sha,x_fixture_only=True,x_random_error_calibration=False)
        return result


class BearingXEnv(WholeBridgeEnv):
    def __init__(self,*,config,geometry,world_config):
        need(type(geometry) is BearingXGeometry,'explicit x geometry version required')
        super().__init__(config=config,geometry=geometry,world_config=world_config)
        self._task.pop('task_sha256')
        self._task.update(schema_version=VERSION+'.task',bearing_x_contract=dict(
            property_id=X,bearing_type='ordinary_plate_elastomeric',properties_per_asset=3,total_properties=60,
            ideal_functional_only=True,main_comparison=False,zero_x_error_is_not_actual_precision=True,
            shear_strain_assessed=False,interface_sliding_assessed=False))
        self._task['task_sha256']=sha(self._task)
        self._configuration_sha=sha(dict(task=self._task,config=asdict(config)))
        self.profile=sha(dict(task_registry=self.tasks,observation_contract=asdict(self.world_config),
            severe_observation_contract=self._task['severe_observation_contract'],source_id='visual_0',kind='typed_current_capture_only'))

    def reset(self,seed=2026110702,*,x_values,**kwargs):
        need(seed not in range(2026111201,2026111207),'main-trial seeds excluded from x functional branch')
        values=deepcopy(x_values)
        def factory(geometry,global_seed,**kw):
            return BearingXWorld(geometry,global_seed,x_values=values,**kw)
        globals_copy=dict(WholeBridgeEnv.reset.__globals__,WholeBridgeWorld=factory)
        fn=FunctionType(WholeBridgeEnv.reset.__code__,globals_copy,WholeBridgeEnv.reset.__name__,
                        WholeBridgeEnv.reset.__defaults__,WholeBridgeEnv.reset.__closure__)
        fn.__kwdefaults__=WholeBridgeEnv.reset.__kwdefaults__
        return fn(self,seed,**kwargs)


def action_property_gain(task,snapshot,action_id):
    """Public property opportunity count only; never sees private x values."""
    action=task['actions'][action_id];entry=task['registry'][action['task_id']]
    need(entry['task_kind']=='bearing','bearing action required')
    visible=action['reference_visibility']['measurement_qualified']
    if action.get('mode')=='measure_x':visible=x_qualification(action,action['reference_visibility'])[0]
    supported=action['supported_measurement_properties'] if visible else []
    state=snapshot['typed_state']['tasks'][action['task_id']]
    return sum(not state['properties'][p]['current'] for p in supported)


def score_bearing_x(start,steps,end,private,facts):
    """Independent functional checks on actually archived paid executions."""
    task=start['task'];registry=task['registry'];actions=task['actions']
    bearings={tid:t for tid,t in registry.items() if t['task_kind']=='bearing'}
    need(len(bearings)==20 and all(t['required_properties']==list(PROPERTIES) for t in bearings.values()),'60 explicit obligations required')
    nodes={r['id']:r['position_m'] for r in task['nominal_graph']['nodes']}
    edges={(r['start'],r['end']):r['length_m'] for r in task['nominal_graph']['edges']}
    obs={tid:[] for tid in bearings};executions=[];captures=[];seen=set();elapsed=0.;previous=start['snapshot']
    audit_by_capture={a['capture_root']:a for a in private['observation_audits']}
    for i,step in enumerate(steps,1):
        ex=step['execution'];action=actions[ex['action_id']];tid=ex['task_id']
        need(tid in bearings and ex['step_index']==i and ex['id'] not in seen,'invalid executed request sequence')
        seen.add(ex['id']);phase=ex['cost_s'];elapsed+=math.fsum(phase.values())
        need(math.isclose(elapsed,ex['cumulative_s'],abs_tol=1e-9),'actual cost accumulation differs')
        need(all(v>=0 for v in phase.values()) and elapsed<=task['time_budget_s']+1e-8,'cost/budget invalid')
        for k,v in action['phase_costs'].items():need(phase[k] in (0.,v),'unpaid/invented acquisition phase')
        path=ex['traversed_nodes'];distance=ex['travelled_distance_m']
        if path:
            need(path[0]==previous['agent']['node_id'] and all((a,b) in edges for a,b in zip(path,path[1:])),'path teleport/unregistered edge')
            complete=math.fsum(edges[a,b] for a,b in zip(path,path[1:]))
            need(distance>=complete-1e-8,'path length exceeds paid distance')
            if ex['actual_node'] is not None:need(ex['actual_position_m']==nodes[ex['actual_node']],'actual position differs from node')
        else:need(distance==0 and ex['actual_position_m']==previous['agent']['actual_position_m'],'unpaid teleport')
        rate=task['execution_parameters']['time_multiplier']/task['execution_parameters']['speed_m_s']
        need(math.isclose(phase['movement'],distance*rate,abs_tol=1e-9),'movement cost differs')
        acq=step['acquisition'];records=step['observations']
        if acq is not None:
            need(acq['id']==ex['id']+':capture' and phase['acquisition']==action['phase_costs']['acquisition'],'capture lacks paid source')
            captures.append(acq)
        need(bool(records)==ex['processing_completed'],'processing/output mismatch')
        for o in records:
            need(acq is not None and acq['status']=='captured' and phase['processing']==action['phase_costs']['processing'],'measurement before capture/processing')
            need(o['execution_id']==ex['id'] and o['capture_root']==acq['id'] and o['processing_profile']==ex['processing_profile'],'measurement source differs')
            need(set(o['measurements'])==set(action['supported_measurement_properties']),'action returned unsupported properties')
            raw=audit_by_capture[o['capture_root']]
            if action['mode']=='measure_x':
                ok,reason=x_qualification(action,raw['reference_visibility']);reading=o['measurements'][X]
                need(reading['reason']==reason and (reading['status']=='estimated')==ok,'x qualification differs')
                contract=bearings[tid]['property_contracts'][X];truth=raw['measurement_statuses'][X]
                need(math.isclose(contract['nominal_feature_difference_m'],contract['nominal_target_position_m'][0]-contract['nominal_reference_position_m'][0],abs_tol=1e-12),'nominal x feature difference missing')
                if ok:
                    expected=(truth['current_target_feature_x_m']-truth['current_reference_feature_x_m'])-contract['nominal_feature_difference_m']
                    need(math.isclose(reading['value'],expected,abs_tol=1e-12) and reading['std']==0.,'ideal x value/error differs')
                    need(math.isclose(reading['value'],private['bearings'][ex['component_id']][X],abs_tol=1e-12),'x delta disagrees with private functional fixture')
                else:need(reading['value'] is None and reading['std'] is None,'unavailable x fabricated a value')
            obs[tid].append(o)
        executions.append(dict(ex,frozen_observation_sha256=sha(records[0]) if records else None))
        previous=step['snapshot']
    need(facts['executions']==executions and facts['acquisitions']==captures,'factual physical stream differs')
    need(math.isclose(facts['cost_s'] if 'cost_s' in facts else facts['projection']['cost_s'],elapsed,abs_tol=1e-9),'factual cost differs')
    need(facts['projection']==end['snapshot']['factual_projection'],'final source projection differs')
    rows=[]
    for tid,entry in bearings.items():
        state=end['snapshot']['typed_state']['tasks'][tid]
        for prop in PROPERTIES:
            history=[_source_reading(o,o['measurements'][prop]) for o in obs[tid] if prop in o['measurements']]
            value=_property_view(state['properties'][prop],history,frozen=not state['current'])
            rows.append(dict(task_id=tid,property_id=prop,actual_observations=len(history),current=value is not None,
                value=None if value is None else value['value'],truth=private['bearings'][entry['component_id']][prop],
                error=None if value is None else value['value']-private['bearings'][entry['component_id']][prop]))
    return dict(schema_version=VERSION+'.evaluation',status='PASS',required_properties=60,
        current_properties=sum(r['current'] for r in rows),x_current=sum(r['current'] for r in rows if r['property_id']==X),
        actual_requests=len(executions),actual_captures=len(captures),actual_processed_observations=sum(map(len,obs.values())),
        actual_cost_s=elapsed,properties=rows,ideal_functional_only=True,actual_precision_claim=False,
        engineering_damage_grade_assessed=False,shear_assessed=False,main_trial_result=False)
