"""Current acquisition only. Geometry, category and attribute accuracy are distinct.

Shared sensor/pose offsets and persistent clutter survive repeated acquisitions.
Visibility is an explicitly ideal current geometric proxy. No pixel images or
real detector calibration are claimed. Private support is never exported.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from forensics.sim.bridge_geometry import BridgeGeometry,Surface,Solid,add,sub,dot,unit,mul
from forensics.sim.bridge_damage import PrivateDefect,rng_for
from forensics.sim.bridge_agents import AgentConfig,MODES


@dataclass(frozen=True)
class ObservationConfig:
    family: str = 'rational'
    recall: float = .95
    confusion: float = .06
    transient_false_positive: float = .03
    persistent_clutter: float = .05  # per region, fixed within episode
    quality_scale: float = 1.
    difficult_region_probability: float = .15
    ideal: bool = False

    def __post_init__(self):
        if self.family not in {'rational','exponential'}:
            raise ValueError('unknown observation model family')
        for k,v in self.__dict__.items():
            if k not in {'family','ideal'} and (not math.isfinite(v) or not 0<=v<=1):
                raise ValueError('observation parameter must be in [0,1]: '+k)


class ObservationModel:
    def __init__(self,geometry:BridgeGeometry,config:ObservationConfig,seed:int,
                 agents:tuple[AgentConfig,...],regions:list[dict],occluders:tuple[Solid,...]=()):
        self.geometry,self.config,self.seed=geometry,config,seed
        self.occluders=occluders
        self.agents={a.agent_id:a for a in agents}
        self.pose_bias={a.agent_id:tuple(rng_for(seed,'pose',a.agent_id,i).gauss(0,a.pose_bias_std_m) for i in range(3)) for a in agents}
        self.actual_offset={a.agent_id:tuple(max(-.02,min(.02,rng_for(seed,'actual_pose',a.agent_id,i).gauss(0,a.pose_bias_std_m/2))) for i in range(3)) for a in agents}
        self.sensor_bias={a.agent_id:tuple(rng_for(seed,'sensor_bias',a.agent_id,i).gauss(0,a.sensor_bias_std_m) for i in range(2)) for a in agents}
        self.difficulty={r['id']:(.25 if rng_for(seed,'difficulty',r['id']).random()<config.difficult_region_probability else 1.) for r in regions}
        self.clutter={r['id']:rng_for(seed,'clutter',r['id']).random()<config.persistent_clutter for r in regions}

    def point_quality(self,camera,forward,surface:Surface,u,v,agent:AgentConfig):
        point=surface.point(u,v);delta=sub(point,camera);distance=math.sqrt(dot(delta,delta))
        if distance<=1e-9 or distance>agent.max_range_m:
            return 'out_of_view',None
        cosine=dot(unit(delta),forward)
        incidence=dot(unit(sub(camera,point)),surface.normal(u,v))
        if cosine<math.cos(math.radians(agent.fov_deg/2)) or incidence<=0:
            return 'out_of_view',None
        if self.geometry.blocked(camera,point) or any(o.intersects(camera,point) for o in self.occluders):
            return 'occluded',None
        attenuation=(1/(1+(distance/5.)**2) if self.config.family=='rational' else math.exp(-distance/7.))
        quality=min(1.,max(0.,self.config.quality_scale*agent.quality_multiplier*incidence*attenuation))
        return 'observed',quality

    def detect_probability(self,defect,quality,visible_fraction,distance,mode,difficulty):
        if quality<=0 or visible_fraction<=0:
            return 0.
        if self.config.ideal:
            return 1.
        scale=defect.attributes.get('width_m',math.sqrt(defect.attributes.get('area_m2',.04)))
        resolution=scale/(scale+.0005*max(.1,distance))
        return min(1.,self.config.recall*quality*visible_fraction*resolution*MODES[mode]['gain']*difficulty)

    def capture(self,task:dict,candidate:dict,defects:tuple[PrivateDefect,...],agent_occurrence:int):
        aid=candidate['agent_id'];agent=self.agents[aid];mode=candidate['mode']
        camera=add(tuple(candidate['camera_position_m']),self.actual_offset[aid]);forward=tuple(candidate['forward'])
        # Actual position stays at the node/workspace; estimate has an episode bias.
        estimate=add(camera,self.pose_bias[aid]);rng=rng_for(self.seed,'sensor',aid,agent_occurrence)
        region_obs=[];visible=[];private_coverage={};samples_by_surface={}
        for region in task['regions']:
            s=self.geometry.surface(region['surface_id']);readings=[]
            for p in region['samples']:
                status,q=self.point_quality(camera,forward,s,*p['uv_m'],agent)
                readings.append(dict(sample_id=p['id'],status=status,quality_proxy=q))
                if status=='observed':
                    visible.append((region,s,p,q))
                    private_coverage[p['id']]=q
                samples_by_surface.setdefault(s.surface_id,[]).append((p,region))
            region_obs.append(dict(region_id=region['id'],samples=readings,measurement_basis='ideal_geometric_sensor_proxy'))

        def emitted(s,u,v,category,q,attrs,labels,reference_ok=True):
            # Preserve shared pose-registration and sensor bias in surface coordinates.
            point_est=add(s.point(u,v),self.pose_bias[aid]);base_uv=s.uv(point_est)
            bias=self.sensor_bias[aid];noise=agent.position_noise_std_m/max(.25,q)
            uv=(base_uv[0]+bias[0]+rng.gauss(0,noise),base_uv[1]+bias[1]+rng.gauss(0,noise))
            if s.kind=='cylinder':
                uv=(uv[0]%s.width,uv[1])
            shared=math.hypot(agent.sensor_bias_std_m,agent.pose_bias_std_m)
            std=math.hypot(noise,shared)
            estimates={}
            for name,value in attrs.items():
                unit_name='m2' if name.endswith('m2') else 'rad' if name.endswith('rad') else 'm' if name.endswith('_m') else 'unitless'
                # Surface RGB proxy cannot measure hidden depth, even in ideal mode.
                observable=reference_ok and name!='depth_m'
                status='not_observable' if not observable else 'estimated' if MODES[mode]['measure'] and q>=.25 else 'unknown'
                if status=='estimated':
                    sigma=0. if self.config.ideal else max(abs(value)*.1, .00015 if name=='width_m' else .002)/max(.2,q)
                    # Fixed property bias plus independent residual, both reported.
                    b=rng_for(self.seed,'property_bias',aid,s.surface_id,name).gauss(0,sigma*.6)
                    measured=value+b+rng.gauss(0,sigma*.8)
                    if name not in {'offset_m','rotation_rad','orientation_rad'}:
                        measured=max(0.,measured)
                    estimates[name]=dict(status=status,value=measured,std=sigma,unit=unit_name,basis='synthetic_uncalibrated_conditional_error')
                else:
                    estimates[name]=dict(status=status,value=None,std=None,unit=unit_name,basis='declared_modality_or_reference_limit')
            return dict(surface_id=s.surface_id,uv_m=list(uv),category=category,
                confidence=None if category is None else min(.99,.5+.45*q),quality_proxy=q,
                position_std_m=[std,std],shared_position_std_m=shared,
                labels=labels if category is not None else [],attributes=estimates,
                surface_assignment_basis='ideal_nominal_surface_registration_proxy',
                source_condition=dict(sensor_id='camera_'+aid,surface_id=s.surface_id,
                    direction_bin=[round(x*4) for x in forward],mode=mode),reference_observed=reference_ok)

        detections=[];audit=[]
        for defect in defects:
            s=self.geometry.surface(defect.surface_id)
            support=[]
            for u,v in defect.support_uv_m:
                status,q=self.point_quality(camera,forward,s,u,v,agent)
                if status=='observed':
                    support.append((u,v,q))
            if not support:
                continue
            q=sum(x[2] for x in support)/len(support);fraction=len(support)/len(defect.support_uv_m)
            distance=math.dist(camera,s.point(defect.u_m,defect.v_m))
            related=[r for r in task['regions'] if r['surface_id']==s.surface_id and r['bounds_uv_m'][0]<=defect.u_m<=r['bounds_uv_m'][1] and r['bounds_uv_m'][2]<=defect.v_m<=r['bounds_uv_m'][3]]
            difficulty=min((self.difficulty[r['id']] for r in related),default=1.)
            p=self.detect_probability(defect,q,fraction,distance,mode,difficulty)
            if rng.random()>=p:
                continue
            category=defect.category if q>=.2 else None
            if category and not self.config.ideal and rng.random()<self.config.confusion:
                alternatives=[x for x in s.categories if x!=category]
                category=rng.choice(alternatives) if alternatives else None
            reference_ok=True
            if s.reference_surface:
                ref=self.geometry.surface(s.reference_surface)
                state,rq=self.point_quality(camera,forward,ref,ref.width/2,ref.height/2,agent)
                reference_ok=state=='observed' and rq>=.25
            # Representative visible point, not an unseen true centroid.
            u,v,_=support[len(support)//2]
            labels=list(defect.labels) if self.config.ideal and category==defect.category else ([category] if category else [])
            attrs=defect.attributes
            if category!=defect.category and s.task_kind!='known_asset':
                # A mistaken class cannot reveal the true class through the names
                # of returned attributes. Produce estimates in the observed class.
                extent=max(.01, max(x[0] for x in support)-min(x[0] for x in support))
                attrs=({'width_m':.001,'length_m':extent} if category in {'crack','pavement_crack'} else
                       {'area_m2':extent**2,'exposed_rebar':0.} if category=='spall' else
                       {'area_m2':extent**2,'surface_intensity':.3} if category=='rust' else {})
            record=emitted(s,u,v,category,q,attrs,labels,reference_ok)
            detections.append(record);audit.append(defect.truth_id)
        # Persistent false cues recur in the same region; transient FP stays in
        # the currently visible support. Neither carries a truth/false tag.
        by_region={}
        for item in visible:
            by_region.setdefault(item[0]['id'],[]).append(item)
        false_items=[]
        if not self.config.ideal:
            for rid,items in by_region.items():
                if self.clutter[rid]:
                    false_items.append(items[len(items)//2])
            if visible and rng.random()<self.config.transient_false_positive:
                false_items.append(rng.choice(visible))
        for region,s,p,q in false_items:
            category=rng.choice(s.categories)
            attrs={'width_m':.001,'length_m':.1} if category=='crack' else {'area_m2':.02} if category=='spall' else {}
            detections.append(emitted(s,*p['uv_m'],category,q,attrs,[category]));audit.append(None)
        order=list(range(len(detections)));rng.shuffle(order)
        return dict(pose_estimate=dict(position_m=list(estimate),forward=list(forward),position_std_m=agent.pose_bias_std_m,
                        basis='synthetic_pose_estimate'),regions=region_obs,detections=[detections[i] for i in order],
                    observation_kind='synthetic_state',image=None), dict(coverage=private_coverage,
                        detection_truth_ids=[audit[i] for i in order],actual_camera_position_m=list(camera),
                        attribute_evidence=[dict(truth_id=audit[i],measured_properties=[k for k,v in detections[i]['attributes'].items() if v['status']=='estimated'],
                            emitted_category=detections[i]['category']) for i in order])
