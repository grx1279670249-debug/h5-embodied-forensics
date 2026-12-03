"""Private versioned column crack/spall position generator.

Counts, categories, attributes, rail/bearing laws and observation kernels are
inherited unchanged. Density acceptance uses a new independent RNG stream;
uniform reproduces the old placement exactly, including separation rejections.
No candidate support, quality, or detector response participates in sampling.
"""
from __future__ import annotations
import copy,hashlib,json,random
from forensics.sim.h5_bridge_world import (
    WholeBridgeWorld,MixedWorldConfig,CATEGORIES,SURFACE_SCOPE_TOLERANCE_M,
    SURFACE_SCOPE_VERSION,classify_surface_point,_need)

VERSION='h5.column_crack_spall_position_generation.v1'
CONDITIONS={'aligned':(3.,1.),'uniform':(1.,1.),'reversed':(1.,3.)}
BOTTOM_M=1.0
TOP_M=.5

def in_priority_band(v,height):
    return 0<=v<=min(BOTTOM_M,height) or max(0.,height-TOP_M)<=v<=height

def position_weight(category,v,height,condition):
    _need(condition in CONDITIONS,'unknown private position condition')
    if category not in ('crack','spall'):return 1.
    inside,outside=CONDITIONS[condition]
    return inside if in_priority_band(v,height) else outside

class ColumnPriorWorld(WholeBridgeWorld):
    def __init__(self,geometry,global_seed,*,config,condition,inventory_overrides=None,
                 bearing_overrides=None,fixed_bias_overrides=None):
        _need(condition in CONDITIONS,'explicit private position condition required')
        _need(type(global_seed) is int and type(config) is MixedWorldConfig,'frozen seed/config required')
        self.geometry=geometry;self._seed=global_seed;self.config=config
        supplied=copy.deepcopy(inventory_overrides or {})
        overrides=copy.deepcopy(supplied);generations={}
        column_tasks={t['component_id']:t for t in geometry.tasks.values()
                      if t['task_kind']=='inventory' and geometry.geometry.surface(t['surface_id']).kind=='cylinder'}
        _need(len(column_tasks)==6,'exactly six column inventory surfaces required')
        for cid,task in sorted(column_tasks.items()):
            if cid in supplied:continue
            surface=geometry.geometry.surface(task['surface_id'])
            witness=self._external_surface_witness(task,surface)
            count=self._draw_count(cid);instances=[];audits=[]
            for index in range(count):
                category=self._rng('inventory_truth_category',cid,index).choice(CATEGORIES)
                rng=self._rng('inventory_truth_position',cid,index)
                material=json.dumps([VERSION,global_seed,cid,index],separators=(',',':')).encode()
                density_rng=random.Random(int.from_bytes(hashlib.sha256(material).digest()[:16],'big'))
                maximum=max(CONDITIONS[condition]) if category in ('crack','spall') else 1.
                rejected={};accepted_scope=None;draw=None
                for attempt in range(1024):
                    uv=(rng.random()*surface.width,rng.random()*surface.height)
                    scope=classify_surface_point(geometry.geometry,surface,uv,tolerance_m=SURFACE_SCOPE_TOLERANCE_M)
                    if scope['classification']!='external':
                        key=scope['classification'];rejected[key]=rejected.get(key,0)+1;continue
                    weight=position_weight(category,uv[1],surface.height,condition)
                    probability=weight/maximum
                    draw=density_rng.random() if probability<1 else None
                    if draw is not None and draw>=probability:
                        rejected['position_density']=rejected.get('position_density',0)+1;continue
                    if not all(surface.distance_uv(uv,r['uv_m'])>=config.inventory_min_centroid_separation_m for r in instances):
                        rejected['centroid_separation']=rejected.get('centroid_separation',0)+1;continue
                    accepted_scope=scope;break
                else:raise ValueError('column position generation unresolved after 1024 proposals: '+cid)
                instances.append(dict(truth_id=cid+f':private_instance_{index:03d}',component_id=cid,
                    surface_id=surface.surface_id,category=category,uv_m=list(uv),
                    attributes=self._draw_attributes(category,'inventory_truth_attributes',cid,index)))
                audits.append(dict(instance_index=index,category=category,proposal_count=attempt+1,
                    rejections=rejected,accepted_weight=weight,acceptance_probability=probability,
                    acceptance_uniform=draw,in_priority_band=in_priority_band(uv[1],surface.height),
                    accepted_external_scope=accepted_scope))
            overrides[cid]=instances
            generations[cid]=dict(mode='hurdle_count_with_constrained_continuous_position_density',
                generator_version=VERSION,private_condition=condition,
                nonempty_probability=config.inventory_nonempty_probability,
                positive_poisson_rate=config.inventory_positive_poisson_rate,max_instances=config.inventory_max_instances,
                declared_count=count,count_model_area_scaled=False,
                positive_rate_is_not_the_truncated_conditional_mean=True,
                spatial_distribution='class-conditional bounded density rejection on public external surface; then sequential centroid separation',
                priority_band=dict(bottom_m=BOTTOM_M,top_m=TOP_M,azimuth_bias=False),
                targeted_categories=['crack','spall'],inside_outside_ratio=list(CONDITIONS[condition]),
                natural_spacing_constraint_applied=True,instances_independent_given_spacing=False,
                rust_proposal_law='uniform; accepted locations may reflect shared separation constraints',
                external_witness=witness,external_filter_basis='public_analytic_other_component_solids',
                catalogue_support_used=False,private_truth_labels_used=False,
                classifier_version=SURFACE_SCOPE_VERSION,tolerance_m=SURFACE_SCOPE_TOLERANCE_M,
                placement_audits=audits,nonexternal_surface_condition='NOT_DIAGNOSED; full public task obligation retained')
        super().__init__(geometry,global_seed,config=config,inventory_overrides=overrides,
                         bearing_overrides=bearing_overrides,fixed_bias_overrides=fixed_bias_overrides)
        for cid,generation in generations.items():self._inventory[cid]['generation']=generation
        # Generated positions are not falsely described as user-supplied fixtures.
        self._fixtures['inventory']=copy.deepcopy(supplied)
        self._position_condition=condition

    def private_snapshot(self):
        value=super().private_snapshot()
        value['position_generation_contract']=dict(version=VERSION,condition=self._position_condition,
            changed_law='column crack/spall positions only',other_random_namespaces_preserved=True,
            condition_exposed_to_policy=False,calibrated_engineering_probability=False)
        return value
