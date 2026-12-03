"""Versioned registry-driven whole-bridge inventory/bearing private observer.

This module never constructs a severe-event world. Numeric values and error
rates are declared synthetic development settings, not engineering thresholds
or field calibration. Public reports contain local detection identities only;
true instance identity, number, biases and random draws stay in private audit.
"""
from __future__ import annotations

from dataclasses import asdict
import copy,hashlib,json,math,random

from forensics.sim.h5_mixed_geometry import INVENTORY_PROPERTIES
from forensics.sim.h5_bridge_geometry import WholeBridgeGeometry
from forensics.sim.h5_bridge_surface_scope import classify_surface_point, VERSION as SURFACE_SCOPE_VERSION
from forensics.sim.h5_inventory_world_v2 import MixedWorldConfig
from forensics.sim.h5_model_a_geometry import boxes_from_records

VERSION='h5.whole_bridge_inventory_world.v1'
RNG_NAMESPACE='whole_bridge_private_world_and_observation_v1'
SURFACE_SCOPE_TOLERANCE_M=1e-6
CATEGORIES=('crack','spall','rust')
ATTRIBUTE_UNITS={'length_m':'m','width_m':'m','area_m2':'m2','exposed_rebar':'bool'}


def _need(value,message):
    if not value:raise ValueError(message)


def _copy(value):return json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))


def _digest(value):
    return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()


def _number(value,label,minimum=None):
    _need(type(value) in (int,float) and math.isfinite(value),label+': finite number required')
    if minimum is not None:_need(value>=minimum,label+': value below bound')
    return float(value)


def _identity(value,label):
    _need(isinstance(value,str) and bool(value) and value.strip()==value and len(value)<=512,label+': nonempty identifier required')
    return value


def _attribute_sigmas(config):
    return dict(length_m=config.length_total_std_m,width_m=config.width_total_std_m,area_m2=config.area_total_std_m2)


def public_observation_contract(config):
    """Task-before-observation contract; no geometry, world or RNG is created."""
    _need(type(config) is MixedWorldConfig,'explicit MixedWorldConfig required')
    c=config;sigmas=_attribute_sigmas(c)
    return dict(schema_version=VERSION+'.public_observation_contract',source_id='visual_0',
        source_changes_on_task_switch=False,per_capture_one_task=True,field_calibration=False,
        quality_gates=dict(inventory=c.inventory_quality_min,bearing=.6),detection_probability_given_qualified_instance=c.detection_probability,
        inventory_qualification_basis='continuous_instance_centre',
        reliability_assumption='synthetic relatively reliable detector inside the newly declared admissible range; not transferred field calibration',
        inventory_registered_support_prerequisite='none for a real instance; its own continuous centre must be visible and meet the declared inventory quality gate',
        registered_sample_coverage_is_not_continuous_surface_coverage=True,
        classification_correct_probability=c.classification_correct_probability,
        false_instance_probability_per_capture=c.false_instance_probability_per_capture,
        no_persistent_clutter_or_extra_difficulty_stack=True,
        noise_contract=dict(
            inventory_position=dict(fixed_std_m=c.inventory_position_fixed_std_m,residual_std_m=c.inventory_position_residual_std_m,
                reported_std_m_per_uv_axis=c.inventory_position_total_std_m,shared_bias_scope='visual_0 synthetic local UV coordinate channel shared across registered inventory surfaces',
                shared_bias_coordinate_basis='local surface metres; not one physical world-frame translation',
                u_projection='periodic wrap for cylinders; clamp to known bounds for planes',v_projection='clamp to known surface bounds',
                reported_std_is_before_boundary_projection=True,calibrated_interval=False),
            inventory_attributes={name:dict(total_std=value,fixed_std=value/math.sqrt(2),residual_std=value/math.sqrt(2),unit=ATTRIBUTE_UNITS[name],
                nonnegative_estimate_projection='clamp at zero',reported_std_is_before_projection=True,
                uncertainty_conditional_on_reported_class=True,calibrated_interval=False) for name,value in sigmas.items()},
            exposed_rebar=dict(correct_probability=c.exposed_rebar_correct_probability,std=None,unit='bool'),
            false_instance_location='uniform choice of a currently qualified public inventory sampling centre, then the same public position-noise channel; absence of such a centre suppresses only the false-instance generator, not real-instance qualification',
            bearing=dict(fixed_std_m=c.bearing_fixed_std_m,residual_std_m=c.bearing_residual_std_m,
                reported_total_std_m=c.bearing_total_std_m,
                fixed_bias_semantics='common relative-measurement calibration residual per property across all bearings; not a cancellable rigid translation',
                repeated_observations_do_not_remove_fixed_bias=True,negative_estimates_retained=True,
                calibrated_interval=False)),
        simulated_values_do_not_deform_large_scale_geometry=True,
        realized_truth_or_instance_count_exposed=False,engineering_thresholds_defined=False,
        inventory_truth_scope=dict(truth_domain='public_external_centres',classification='external',basis='public_analytic_other_component_solids',
            candidate_support_conditioned=False,external_centres_only=True,
            footprint_fully_external_claimed=False,nonexternal_task_scope_retained=True,
            nonexternal_condition_status='NOT_DIAGNOSED',no_external_witness_status='UNRESOLVED_ERROR',
            bounded_sampling_failure_status='UNRESOLVED_ERROR',nonexternal_fixtures_allowed=False,
            count_model_area_scaled=False,tolerance_m=SURFACE_SCOPE_TOLERANCE_M,classifier_version=SURFACE_SCOPE_VERSION))


class WholeBridgeWorld:
    def __init__(self,geometry,global_seed,*,config,inventory_overrides=None,bearing_overrides=None,fixed_bias_overrides=None):
        _need(isinstance(geometry,WholeBridgeGeometry),'registered whole-bridge public geometry required')
        _need(type(global_seed) is int,'private integer world seed required')
        self.geometry=geometry;self._seed=global_seed;self.config=config
        _need(type(self.config) is MixedWorldConfig,'explicit MixedWorldConfig required')
        for tid,entry in geometry.tasks.items():
            if entry['task_kind']=='inventory':
                _need(entry.get('qualification_basis')=='continuous_instance_centre' and
                      entry.get('registered_support_required') is False and
                      entry['quality_min_inclusive']==self.config.inventory_quality_min,
                      'explicit continuous inventory geometry/observer contract differs')
        self._inventory_tasks={};self._bearing_tasks={}
        for tid,entry in sorted(geometry.tasks.items()):
            kind=entry['task_kind'];cid=entry['component_id']
            if kind not in ('inventory','bearing'):continue
            target=self._inventory_tasks if kind=='inventory' else self._bearing_tasks
            _need(cid not in target,'one '+kind+' task/surface per component is required; multi-surface storage is not supported')
            surface=geometry.geometry.surface(entry['surface_id'])
            _need(surface.component_id==cid and surface.kind in ('plane','cylinder'),'registered task surface owner/type differs')
            target[cid]=entry
        self._config_hash=_digest(asdict(self.config));self._audits=[];self._captures={}
        inv={} if inventory_overrides is None else copy.deepcopy(inventory_overrides)
        bearings={} if bearing_overrides is None else copy.deepcopy(bearing_overrides)
        _need(isinstance(inv,dict) and set(inv)<=set(self._inventory_tasks),'inventory fixture has unknown component')
        _need(isinstance(bearings,dict) and set(bearings)<=set(self._bearing_tasks),'bearing fixture has unknown asset')
        self._inventory={};self._bearings={};truth_ids=set()
        for cid,task in self._inventory_tasks.items():
            surface=self.geometry.geometry.surface(task['surface_id'])
            if cid in inv:
                _need(isinstance(inv[cid],list),'inventory fixture must provide an explicit instance list')
                instances=[self._validate_instance(cid,row) for row in inv[cid]]
                generation=dict(mode='explicit_private_fixture',natural_spacing_constraint_applied=False,
                    surface_scope_checked=True,nonexternal_fixture_exceptions_allowed=False)
            else:
                # This establishes one public external witness only. Neither a
                # candidate view nor registered support gates the truth draw.
                # Failure is unresolved exposure, never proof of no damage.
                witness=self._external_surface_witness(task,surface)
                count=self._draw_count(cid);instances=[];placement_audits=[]
                for index in range(count):
                    rng=self._rng('inventory_truth_position',cid,index)
                    rejected={};accepted_scope=None
                    for attempt in range(1024):
                        uv=(rng.random()*surface.width,rng.random()*surface.height)
                        scope=classify_surface_point(self.geometry.geometry,surface,uv,tolerance_m=SURFACE_SCOPE_TOLERANCE_M)
                        classification=scope['classification']
                        if classification!='external':
                            rejected[classification]=rejected.get(classification,0)+1
                            continue
                        if all(surface.distance_uv(uv,r['uv_m'])>=self.config.inventory_min_centroid_separation_m for r in instances):
                            accepted_scope=scope
                            break
                        rejected['centroid_separation']=rejected.get('centroid_separation',0)+1
                    else:
                        raise ValueError('external inventory placement unresolved after 1024 attempts for '+cid+
                                         '; declared count is not reduced and this is not an empty-world result')
                    category=self._rng('inventory_truth_category',cid,index).choice(CATEGORIES)
                    instances.append(dict(truth_id=cid+f':private_instance_{index:03d}',component_id=cid,
                        surface_id=surface.surface_id,category=category,uv_m=list(uv),
                        attributes=self._draw_attributes(category,'inventory_truth_attributes',cid,index),
                        surface_scope=accepted_scope))
                    placement_audits.append(dict(instance_index=index,proposal_count=attempt+1,rejections=rejected))
                generation=dict(mode='independent_component_hurdle_truncated_positive_poisson',
                    nonempty_probability=self.config.inventory_nonempty_probability,
                    positive_poisson_rate=self.config.inventory_positive_poisson_rate,
                    max_instances=self.config.inventory_max_instances,
                    positive_rate_is_not_the_truncated_conditional_mean=True,
                    spatial_distribution='uniform nominal surface proposals rejected only by public nonexternal scope and declared centroid separation',
                    natural_spacing_constraint_applied=True,external_witness=witness,
                    external_filter_basis='public_analytic_other_component_solids',
                    catalogue_support_used=False,private_truth_labels_used=False,count_model_area_scaled=False,
                    classifier_version=SURFACE_SCOPE_VERSION,tolerance_m=SURFACE_SCOPE_TOLERANCE_M,
                    placement_audits=placement_audits,declared_count=count,
                    nonexternal_surface_condition='NOT_DIAGNOSED; full public task obligation retained')
            for row in instances:
                _need(row['truth_id'] not in truth_ids,'private truth identities must be globally unique')
                truth_ids.add(row['truth_id'])
            self._inventory[cid]=dict(component_id=cid,surface_id=surface.surface_id,instances=instances,generation=generation)
        for cid,task in self._bearing_tasks.items():
            if cid in bearings:
                row=bearings[cid];_need(isinstance(row,dict) and set(row)=={'offset_m','gap_m'},'bearing fixture requires exactly two true values')
                offset=_number(row['offset_m'],'true offset');gap=_number(row['gap_m'],'true gap',0.)
            else:
                offset=self._rng('bearing_truth',cid,'offset_m').uniform(*self.config.bearing_offset_range_m)
                gap=self._rng('bearing_truth',cid,'gap_m').uniform(*self.config.bearing_gap_range_m)
            self._bearings[cid]=dict(component_id=cid,offset_m=offset,gap_m=gap,reference_id=task['reference_id'],
                property_contracts=copy.deepcopy(task['property_contracts']),
                origin='explicit_private_fixture' if cid in bearings else 'declared_synthetic_uniform_values',
                collision_geometry_deformed=False,engineering_anomaly_label_assigned=False)
        sigma=self._attribute_sigmas()
        self._fixed_bias=dict(inventory_position=[self._rng('inventory_common_position_bias',i).gauss(0,self.config.inventory_position_fixed_std_m) for i in range(2)],
            inventory_attributes={name:self._rng('inventory_common_attribute_bias',name).gauss(0,value/math.sqrt(2)) for name,value in sigma.items()},
            bearing={name:self._rng('relative_measurement_common_calibration_residual',name).gauss(0,self.config.bearing_fixed_std_m)
                     for name in ('offset_m','gap_m')})
        bias={} if fixed_bias_overrides is None else copy.deepcopy(fixed_bias_overrides)
        self._apply_bias_overrides(bias)
        self._fixtures=dict(inventory=inv,bearings=bearings,fixed_bias=bias)

    def _assert_config(self):
        _need(_digest(asdict(self.config))==self._config_hash,'frozen mixed world configuration changed')

    def _rng(self,*parts):
        material=json.dumps([RNG_NAMESPACE,self._seed,*parts],ensure_ascii=False,separators=(',',':')).encode()
        return random.Random(int.from_bytes(hashlib.sha256(material).digest()[:16],'big'))

    def _draw_count(self,cid):
        rng=self._rng('inventory_truth_count',cid)
        if rng.random()>=self.config.inventory_nonempty_probability:return 0
        weights=[self.config.inventory_positive_poisson_rate**n/math.factorial(n) for n in range(1,self.config.inventory_max_instances+1)]
        threshold=rng.random()*math.fsum(weights);partial=0.
        for n,w in enumerate(weights,1):
            partial+=w
            if threshold<partial:return n
        return self.config.inventory_max_instances

    def _draw_attributes(self,category,*namespace):
        rng=self._rng(*namespace,category)
        if category=='crack':return dict(length_m=rng.uniform(*self.config.crack_length_range_m),width_m=rng.uniform(*self.config.crack_width_range_m))
        if category=='spall':return dict(area_m2=rng.uniform(*self.config.spall_area_range_m2),
                                        exposed_rebar=rng.random()<self.config.spall_exposed_rebar_probability)
        return dict(area_m2=rng.uniform(*self.config.rust_area_range_m2))

    def _external_surface_witness(self,task,surface):
        """A public quadrature witness; absence remains explicitly unresolved.

        All nominal sample centres are eligible for this check, including those
        with no supported camera. It neither narrows the truth draw to a grid
        nor claims that a finite grid proves continuous exposure or its absence.
        """
        for pid,patch in sorted(task['patches'].items()):
            scope=classify_surface_point(self.geometry.geometry,surface,patch['uv_m'],tolerance_m=SURFACE_SCOPE_TOLERANCE_M)
            if scope['classification']=='external':
                return dict(patch_id=pid,uv_m=list(patch['uv_m']),classification='external',
                    candidate_support_consulted=False,continuous_exposure_area_assessed=False)
        raise ValueError('external inventory opportunity unresolved for '+task['component_id']+
                         ': public quadrature has no external witness; no empty world is generated')

    def _validate_instance(self,cid,row):
        _need(isinstance(row,dict) and {'truth_id','category','uv_m','attributes'}<=set(row)
              and set(row)<={'truth_id','component_id','surface_id','category','uv_m','attributes'},'invalid private inventory fixture fields')
        surface=self.geometry.geometry.surface(self._inventory_tasks[cid]['surface_id'])
        _need(row.get('component_id',cid)==cid and row.get('surface_id',surface.surface_id)==surface.surface_id,'private instance belongs to another component')
        identity=_identity(row['truth_id'],'private truth identity');category=row['category']
        _need(category in CATEGORIES,'unknown private category')
        uv=row['uv_m'];_need(isinstance(uv,(tuple,list)) and len(uv)==2,'private UV pair required')
        u,v=(_number(x,'private UV') for x in uv)
        _need(0<=u<=surface.width and (surface.kind!='cylinder' or u<surface.width) and 0<=v<=surface.height,
              'private instance outside registered surface')
        scope=classify_surface_point(self.geometry.geometry,surface,(u,v),tolerance_m=SURFACE_SCOPE_TOLERANCE_M)
        _need(scope['classification']=='external','private inventory fixture centre must be public external; nonexternal fixtures are not allowed')
        attrs=row['attributes'];_need(isinstance(attrs,dict) and set(attrs)==set(INVENTORY_PROPERTIES[category]),'private attributes do not match category')
        for name,value in attrs.items():
            if name=='exposed_rebar':_need(type(value) is bool,'true exposed_rebar must be Boolean')
            else:_need(_number(value,'true '+name,0.)>0,'true physical dimensions must be positive')
        return dict(truth_id=identity,component_id=cid,surface_id=surface.surface_id,category=category,uv_m=[u,v],attributes=copy.deepcopy(attrs),
                    surface_scope=scope)

    def _attribute_sigmas(self):
        return _attribute_sigmas(self.config)

    def _apply_bias_overrides(self,bias):
        _need(isinstance(bias,dict) and set(bias)<=set(self._fixed_bias),'unknown fixed-bias fixture channel')
        for key,value in bias.items():
            if key=='inventory_position':
                _need(isinstance(value,(tuple,list)) and len(value)==2,'position bias fixture requires UV pair')
                self._fixed_bias[key]=[_number(x,'fixed position bias') for x in value]
            else:
                _need(isinstance(value,dict) and set(value)<=set(self._fixed_bias[key]),'fixed bias fixture has unknown property')
                for prop,x in value.items():self._fixed_bias[key][prop]=_number(x,'fixed property bias')

    def public_observation_contract(self):
        """Only observer assumptions, never realized counts, values or biases."""
        self._assert_config();return public_observation_contract(self.config)

    def _fixtures_for_observation(self,action,uniforms,normals):
        u={} if uniforms is None else copy.deepcopy(uniforms);n={} if normals is None else copy.deepcopy(normals)
        _need(isinstance(u,dict) and set(u)<={'detection','classification','classification_choice','false_positive','rebar'},'unknown uniform fixture channel')
        _need(isinstance(n,dict) and set(n)<={'position','attributes','bearing'},'unknown normal fixture channel')
        known={x['truth_id'] for x in self._inventory.get(action['component_id'],{}).get('instances',[])}|{'__false__'}
        for key,value in u.items():
            if key=='false_positive':
                value=_number(value,'false-positive uniform');_need(0<=value<1,'uniform fixture must lie in [0,1)')
            else:
                _need(isinstance(value,dict) and set(value)<=known,'uniform fixture has unknown private instance')
                for x in value.values():_need(0<=_number(x,'private uniform')<1,'uniform fixture must lie in [0,1)')
        for key,value in n.items():
            _need(isinstance(value,dict),'normal fixture channel must be a mapping')
            if key=='bearing':
                _need(set(value)<={'offset_m','gap_m'},'unknown bearing residual property')
                for x in value.values():_number(x,'normal residual fixture')
            elif key=='position':
                _need(set(value)<=known,'position fixture has unknown private instance')
                for xy in value.values():
                    _need(isinstance(xy,(tuple,list)) and len(xy)==2,'position standard-normal pair required')
                    for x in xy:_number(x,'normal position fixture')
            else:
                _need(set(value)<=known,'attribute fixture has unknown private instance')
                for props in value.values():
                    _need(isinstance(props,dict) and set(props)<=set(self._attribute_sigmas()),'unknown residual attribute')
                    for x in props.values():_number(x,'attribute residual fixture')
        return u,n

    def _u(self,fixtures,channel,key,task_id,slot):
        if channel=='false_positive':override=fixtures.get(channel)
        else:override=fixtures.get(channel,{}).get(key)
        return float(override) if override is not None else self._rng('observation_uniform',task_id,slot,channel,key).random()

    def _normal(self,fixtures,channel,key,axis,task_id,slot):
        values=fixtures.get(channel,{})
        if channel=='bearing':override=values.get(axis)
        elif channel=='position':override=values.get(key,[None,None])[axis]
        else:override=values.get(key,{}).get(axis)
        return float(override) if override is not None else self._rng('observation_normal',task_id,slot,channel,key,axis).gauss(0.,1.)

    def _coverage(self,action_id,occluders):
        return self.geometry.coverage_rows(action_id,occluders)

    def _reported_instance(self,instance,category,truth_id,task,slot,uniforms,normals,*,false=False):
        surface=self.geometry.geometry.surface(task['surface_id']);uv=instance['uv_m']
        residual=[self.config.inventory_position_residual_std_m*self._normal(normals,'position',truth_id,i,task['task_id'],slot) for i in range(2)]
        raw=[uv[i]+self._fixed_bias['inventory_position'][i]+residual[i] for i in range(2)]
        estimate=[raw[0]%surface.width if surface.kind=='cylinder' else min(surface.width,max(0.,raw[0])),
                  min(surface.height,max(0.,raw[1]))]
        same_class=category==instance['category']
        nominal=(instance['attributes'] if same_class else
                 self._draw_attributes(category,'misclassified_attribute_proxy',task['task_id'],slot,truth_id))
        attributes={};attribute_audit={};sigmas=self._attribute_sigmas()
        for name in INVENTORY_PROPERTIES[category]:
            if name=='exposed_rebar':
                draw=self._u(uniforms,'rebar',truth_id,task['task_id'],slot)
                value=bool(nominal[name]) if draw<self.config.exposed_rebar_correct_probability else not bool(nominal[name])
                attributes[name]=dict(status='estimated',value=value,std=None,unit='bool')
                attribute_audit[name]=dict(nominal=nominal[name],uniform=draw,reported=value)
            else:
                z=self._normal(normals,'attributes',truth_id,name,task['task_id'],slot)
                error=self._fixed_bias['inventory_attributes'][name]+sigmas[name]/math.sqrt(2)*z
                raw_value=nominal[name]+error;value=max(0.,raw_value)
                attributes[name]=dict(status='estimated',value=value,std=sigmas[name],unit=ATTRIBUTE_UNITS[name])
                attribute_audit[name]=dict(nominal=nominal[name],fixed_bias=self._fixed_bias['inventory_attributes'][name],
                    standardized_residual=z,unprojected_estimate=raw_value,reported=value)
        public=dict(surface_id=surface.surface_id,uv_m=estimate,category=category,
            position_std_m=[self.config.inventory_position_total_std_m]*2,attributes=attributes)
        audit=dict(truth_id=None if false else truth_id,is_false_positive=false,true_uv_m=uv,
            position_fixed_bias_m=self._fixed_bias['inventory_position'],position_residual_m=residual,
            unprojected_uv_m=raw,reported_uv_m=estimate,reported_category=category,
            attribute_truth_applies=not false and same_class,attribute_draws=attribute_audit)
        return public,audit

    def _inventory_body(self,action_id,capture_root,slot,occluders,uniforms,normals):
        action=self.geometry.actions[action_id];task=self.geometry.tasks[action['task_id']]
        coverage=self._coverage(action_id,occluders);qualified=[r['patch_id'] for r in coverage if r['status']=='observed']
        generated=[];decisions=[];eligible=[]
        for instance in self._inventory[action['component_id']]['instances']:
            identity=instance['truth_id']
            status,q=self.geometry.inventory_point_quality(action_id,instance['uv_m'],occluders)
            qualifies=status=='observed' and q is not None and q>=self.config.inventory_quality_min
            decision=dict(truth_id=identity,geometric_status=status,quality=q,qualified=qualifies,detected=False)
            if qualifies:
                eligible.append(identity);draw=self._u(uniforms,'detection',identity,task['task_id'],slot)
                decision['detection_uniform']=draw;decision['detected']=draw<self.config.detection_probability
                if decision['detected']:
                    class_draw=self._u(uniforms,'classification',identity,task['task_id'],slot)
                    correct=class_draw<self.config.classification_correct_probability;category=instance['category']
                    if not correct:
                        alternatives=[c for c in CATEGORIES if c!=category]
                        choice=self._u(uniforms,'classification_choice',identity,task['task_id'],slot)
                        category=alternatives[min(len(alternatives)-1,int(choice*len(alternatives)))];decision['class_choice_uniform']=choice
                    decision.update(classification_uniform=class_draw,classification_correct=correct)
                    generated.append(self._reported_instance(instance,category,identity,task,slot,uniforms,normals))
            decisions.append(decision)
        false_draw=self._u(uniforms,'false_positive','__false__',task['task_id'],slot)
        false_trigger=bool(qualified) and false_draw<self.config.false_instance_probability_per_capture
        if false_trigger:
            rng=self._rng('false_instance',task['task_id'],slot);pid=rng.choice(sorted(qualified))
            category=rng.choice(CATEGORIES);uv=list(self.geometry.patches[pid]['uv_m'])
            pseudo=dict(category=category,uv_m=uv,attributes=self._draw_attributes(category,'false_attribute_proxy',task['task_id'],slot))
            generated.append(self._reported_instance(pseudo,category,'__false__',task,slot,uniforms,normals,false=True))
        self._rng('reported_detection_order',task['task_id'],slot).shuffle(generated)
        detections=[];bindings=[]
        for index,(d,audit) in enumerate(generated):
            identity=capture_root+f':d{index:03d}';d=dict(id=identity,**d);audit=dict(detection_id=identity,**audit)
            detections.append(d);bindings.append(audit)
        body=dict(status='completed',coverage=coverage,detections=detections,measurements={})
        audit=dict(qualified_patch_ids=qualified,eligible_truth_ids=eligible,instance_draws=decisions,
            detection_bindings=bindings,false_instance_uniform=false_draw,false_instance_generated=false_trigger,
            reference_visibility=None,measurement_statuses={})
        return body,audit

    def _bearing_body(self,action_id,capture_root,slot,occluders,uniforms,normals):
        action=self.geometry.actions[action_id];task=self.geometry.tasks[action['task_id']]
        coverage=self._coverage(action_id,occluders);visibility=self.geometry.bearing_reference_visibility(action_id,occluders)
        values={};audit_values={};truth=self._bearings[action['component_id']]
        for name in ('offset_m','gap_m'):
            contract=task['property_contracts'][name]
            value=dict(status='not_observable',value=None,std=None,unit='m',reference_id=contract['reference_id'],
                reference_observed=visibility['reference_qualified'],reason=visibility['reason'],
                axis=contract['axis'],nominal_value=contract['nominal_value'])
            entry=dict(truth=truth[name],estimated=False,reference_observed=visibility['reference_qualified'])
            if visibility['measurement_qualified']:
                z=self._normal(normals,'bearing','bearing',name,task['task_id'],slot)
                residual=self.config.bearing_residual_std_m*z
                estimate=truth[name]+self._fixed_bias['bearing'][name]+residual
                value.update(status='estimated',value=estimate,std=self.config.bearing_total_std_m)
                entry.update(estimated=True,fixed_calibration_residual=self._fixed_bias['bearing'][name],
                    standardized_residual=z,residual=residual,estimate=estimate,reported_std=self.config.bearing_total_std_m)
            values[name]=value;audit_values[name]=entry
        return dict(status='completed',coverage=coverage,detections=[],measurements=values),dict(
            qualified_patch_ids=[r['patch_id'] for r in coverage if r['status']=='observed'],eligible_truth_ids=[],
            detection_bindings=[],reference_visibility=visibility,measurement_statuses=audit_values)

    def observe(self,action_id,capture_root,*,slot_index,occluders=(),uniform_overrides=None,normal_overrides=None):
        self._assert_config();_identity(capture_root,'capture root')
        _need(type(slot_index) is int and slot_index>=1,'positive global capture slot required')
        _need(action_id in self.geometry.actions,'unknown mixed action')
        action=self.geometry.actions[action_id];_need(action['task_kind'] in ('inventory','bearing'),'severe event world is routed separately')
        boxes=boxes_from_records(occluders);u,n=self._fixtures_for_observation(action,uniform_overrides,normal_overrides)
        inputs=dict(action_id=action_id,task_id=action['task_id'],slot_index=slot_index,
            occluders=[asdict(b) for b in boxes],uniform_overrides=u,normal_overrides=n,configuration=self._config_hash)
        identity=_digest(inputs)
        if capture_root in self._captures:
            old=self._captures[capture_root];_need(old['input_sha256']==identity,'one capture root cannot be reused for another task or processing input')
            return copy.deepcopy(old['body'])
        if action['task_kind']=='inventory':body,details=self._inventory_body(action_id,capture_root,slot_index,boxes,u,n)
        else:body,details=self._bearing_body(action_id,capture_root,slot_index,boxes,u,n)
        audit=dict(capture_root=capture_root,task_id=action['task_id'],task_kind=action['task_kind'],component_id=action['component_id'],
            action_id=action_id,slot_index=slot_index,source_id='visual_0',input_sha256=identity,
            fixture_overrides=dict(uniform=u,normal=n,occluders=[asdict(b) for b in boxes]),**details)
        audit['public_body_sha256']=_digest(body);self._audits.append(audit)
        self._captures[capture_root]=dict(input_sha256=identity,body=copy.deepcopy(body))
        return copy.deepcopy(body)

    def observe_inventory(self,action_id,capture_root,**kwargs):
        _need(action_id in self.geometry.actions and self.geometry.actions[action_id]['task_kind']=='inventory','inventory action required')
        return self.observe(action_id,capture_root,**kwargs)

    def observe_bearing(self,action_id,capture_root,**kwargs):
        _need(action_id in self.geometry.actions and self.geometry.actions[action_id]['task_kind']=='bearing','bearing action required')
        return self.observe(action_id,capture_root,**kwargs)

    def private_snapshot(self):
        self._assert_config()
        return _copy(dict(schema_version=VERSION,global_world_seed=self._seed,random_namespace=RNG_NAMESPACE,
            config=asdict(self.config),config_sha256=self._config_hash,source_id='visual_0',
            inventory_truth_scope=public_observation_contract(self.config)['inventory_truth_scope'],
            inventory=self._inventory,bearings=self._bearings,fixed_bias=self._fixed_bias,fixture_overrides=self._fixtures,
            observation_audits=self._audits,engineering_calibration=False,bridge_event_probability_reported=False,
            generation_relation='inventory and bearing latents are declared independent of severe-event worlds; no damage equivalence assumed'))


BridgeWorld=WholeBridgeWorld
MixedWorld=WholeBridgeWorld
