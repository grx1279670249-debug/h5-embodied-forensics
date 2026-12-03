"""Component identities and SH views over globally identified real reports.

The legacy numerical kernel still operates on its frozen P2_C1 partition.
That name is an explicit mathematical coordinate system, never a claim that
a P2_C2 observation belongs to P2_C1. Global facts, capture roots and source
identities are retained alongside the bijection. This module charges no cost,
executes no movement, and returns no bridge-wide probability or completion.
"""
from __future__ import annotations
from collections import Counter
import copy
from decimal import Decimal
from functools import lru_cache
import hashlib
import json
import math
from types import MappingProxyType

from forensics.inference.h5_contract import InputError, OutOfScope
from forensics.inference.h5_model_a_contract import validate_payload, MAX_REPORTS_PER_POSITION
from forensics.inference.h5_model_a import infer
from forensics.inference.h5_engineering_prior import _hazard_probabilities, _statistics
from forensics.sim.h5_reliable_core_world import make_reliable_payload


VERSION='h5.component_probability_view.v1'
BINDING_VERSION='h5.registered_column_binding.v1'
VARIANTS=('structural','area_neutral','same_area_misaligned')
CANONICAL_COMPONENT='P2_C1'
PROPERTY='buckling_presence'
REFINEMENT_TOLERANCE=1e-9


def canonical(value):
    return (json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()


def digest(value):return hashlib.sha256(canonical(value)).hexdigest()


def _need(value,message):
    if not value:raise InputError(message)


def _text(value,label):
    _need(type(value) is str and bool(value) and value.strip()==value,label+': nonempty unpadded text required')
    return value


def _number(value,label):
    _need(type(value) in (int,float,str,Decimal) and type(value) is not bool,label+': numeric value required')
    try:result=Decimal(str(value))
    except Exception as exc:raise InputError(label+': invalid decimal') from exc
    _need(result.is_finite(),label+': finite value required')
    return result


def _decimal_text(value):
    sign,digits,exponent=value.as_tuple();digits=list(digits)
    while len(digits)>1 and digits[-1]==0:digits.pop();exponent+=1
    return str(Decimal((sign,tuple(digits),exponent))) if value else '0'


class ComponentBinding:
    """A frozen public registry entry for one existing 144-position column.

    Only supported geometry fields are copied. No seed, sampled B, world
    object, observations or posterior is accepted as a prior input.
    """
    __slots__=('_public_bytes','component_id','surface_id','scope_ref','binding_id',
               'canonical_to_global','global_to_canonical','global_patch_ids','_frozen')

    def __setattr__(self,name,value):
        if getattr(self,'_frozen',False):raise AttributeError('component binding is immutable')
        object.__setattr__(self,name,value)

    def __init__(self,entry):
        _need(type(entry) is dict,'public registry entry required')
        cid=_text(entry.get('component_id'),'component ID')
        _need(':' not in cid,'component ID cannot contain a scope separator')
        surface=_text(entry.get('surface_id',cid+':shell'),'surface ID')
        _need(surface==cid+':shell','registered column shell required')
        scope=_text(entry.get('scope_ref',cid+':grid.v1'),'scope reference')
        _need(scope==cid+':grid.v1','component-local grid scope required')
        raw=entry.get('patches');_need(type(raw) is dict,'registered patches required')
        source=make_reliable_payload()
        canonical_areas={p['id']:Decimal(p['area_m2']) for p in source['scope']['patches']}
        forward={pid:cid+pid[len(CANONICAL_COMPONENT):] for pid in canonical_areas}
        reverse={global_id:local_id for local_id,global_id in forward.items()}
        _need(len(raw)==144 and set(raw)==set(reverse),'unchanged canonical column topology required')
        patches={}
        for gid in sorted(raw):
            row=raw[gid];_need(type(row) is dict,'patch record required')
            _need(row.get('id',gid)==gid,'patch key/identity differs')
            area=_number(row.get('area_m2'),'represented patch area')
            _need(area==canonical_areas[reverse[gid]],'canonical kernel requires the frozen represented areas')
            uv=row.get('uv_m');_need(type(uv) in (tuple,list) and len(uv)==2,'two public sample coordinates required')
            point=[float(_number(x,'sample coordinate')) for x in uv]
            _need(all(math.isfinite(x) and x>=0 for x in point),'nonnegative finite sample coordinates required')
            region=_text(row.get('region_id',gid.split(':s',1)[0]),'region ID')
            _need(region.startswith(cid+':'),'region belongs to another component')
            patches[gid]=dict(id=gid,component_id=cid,region_id=region,uv_m=point,area_m2=str(area))
        zones=entry.get('priority_zones');_need(type(zones) in (list,tuple) and zones,'declared public priority zones required')
        public_zones=[]
        for zone in zones:
            _need(type(zone) is dict and zone.get('component_id')==cid
                and zone.get('surface_id')==surface and zone.get('source_kind')=='synthetic_geometric_priority',
                'priority zones must be declared public geometry for this component')
            bounds=zone.get('bounds_uv_m');_need(type(bounds) in (list,tuple) and len(bounds)==4,'four priority bounds required')
            values=[float(_number(x,'priority bound')) for x in bounds]
            _need(all(math.isfinite(x) for x in values) and values[0]<values[1] and values[2]<values[3],
                  'finite ordered priority bounds required')
            public_zones.append(dict(id=_text(zone.get('id'),'priority ID'),component_id=cid,surface_id=surface,
                bounds_uv_m=values,source_kind='synthetic_geometric_priority'))
        for key,expected in (('canonical_to_global_patch_ids',forward),('global_to_canonical_patch_ids',reverse)):
            if key in entry:_need(dict(entry[key])==expected,'registry '+key+' differs from declared bijection')
        public=dict(schema_version=BINDING_VERSION,component_id=cid,surface_id=surface,scope_ref=scope,
            patches=patches,priority_zones=public_zones,canonical_component_id=CANONICAL_COMPONENT,
            canonical_to_global_patch_ids=forward,global_to_canonical_patch_ids=reverse,
            meaning='canonical IDs are numerical coordinates, not factual component identities')
        self._public_bytes=canonical(public)
        self.component_id=cid;self.surface_id=surface;self.scope_ref=scope
        self.binding_id=digest(public)
        self.canonical_to_global=MappingProxyType(forward)
        self.global_to_canonical=MappingProxyType(reverse)
        self.global_patch_ids=tuple(sorted(reverse))
        self._frozen=True

    def public(self):return json.loads(self._public_bytes)

    @property
    def patches(self):return self.public()['patches']

    @property
    def priority_zones(self):return self.public()['priority_zones']


@lru_cache(maxsize=16)
def _prior_bundle(public_bytes):
    entry=json.loads(public_bytes);cid=entry['component_id'];mapping=entry['global_to_canonical_patch_ids']
    base=make_reliable_payload();areas={p['id']:Decimal(p['area_m2']) for p in base['scope']['patches']}
    risks={};point_rows=[]
    for gid,row in sorted(entry['patches'].items()):
        u,v=(Decimal(str(x)) for x in row['uv_m']);inside=[]
        for zone in entry['priority_zones']:
            u0,u1,v0,v1=(Decimal(str(x)) for x in zone['bounds_uv_m'])
            if u0<=u<=u1 and v0<=v<=v1:inside.append(zone['id'])
        risks[mapping[gid]]=Decimal(2 if inside else 1)
        point_rows.append(dict(patch_id=gid,point_in_priority_union=bool(inside),priority_zone_ids=inside,
                               relative_risk_density='2' if inside else '1'))
    structural=copy.deepcopy(base);structural['prior']['structural_probabilities']=_hazard_probabilities(areas,risks)
    neutral=copy.deepcopy(base);neutral['prior']['structural_probabilities']=_hazard_probabilities(areas,dict.fromkeys(areas,Decimal(1)))
    misaligned=copy.deepcopy(structural);groups={}
    for pid,area in areas.items():groups.setdefault(area,[]).append(pid)
    probabilities=structural['prior']['structural_probabilities'];changed=[]
    for _,ids in sorted(groups.items()):
        ordered=sorted(ids,key=lambda pid:(Decimal(probabilities[pid]),pid))
        for dst,src in zip(ordered,reversed(ordered)):
            misaligned['prior']['structural_probabilities'][dst]=probabilities[src]
            if probabilities[dst]!=probabilities[src]:changed.append(entry['canonical_to_global_patch_ids'][dst])
    agents=dict(structural=structural,area_neutral=neutral,same_area_misaligned=misaligned)
    for payload in agents.values():validate_payload(payload)
    public_priors={}
    for name,payload in agents.items():
        prior=copy.deepcopy(payload['prior'])
        prior['structural_probabilities']={entry['canonical_to_global_patch_ids'][p]:v
                                          for p,v in prior['structural_probabilities'].items()}
        public_priors[name]=dict(component_id=cid,scope_ref=entry['scope_ref'],prior=prior,
            source_kind='engineering_inspired_synthetic_point_priority',field_calibrated=False,
            probability_scope='this_component_only')
    result=dict(component_id=cid,binding_id=digest(entry),world_payload=copy.deepcopy(structural),
        agent_payloads=agents,public_priors=public_priors,
        audit=dict(schema_version=VERSION+'.prior_audit',component_id=cid,
            priority_point_count=sum(v==2 for v in risks.values()),point_mapping=point_rows,
            same_area_changed_patch_ids=sorted(changed),same_area_changed_count=len(changed),
            statistics={name:_statistics(p) for name,p in agents.items()},
            world_probability_model='component independent S/F and Gamma for this functional prototype',
            shared_observation_source_condition='known normal; global source identity retained',
            bridge_event_probability_reported=False,world_or_observation_used_for_prior=False,
            world_payload_sha256=digest(structural),agent_payload_sha256={k:digest(v) for k,v in agents.items()}))
    return canonical(result)


def build_component_priors(binding):
    _need(isinstance(binding,ComponentBinding),'registered component binding required')
    return json.loads(_prior_bundle(binding._public_bytes))


def _probability_leaves(posterior):
    _need(posterior.get('status')=='ok','SH posterior unavailable')
    result={}
    for key in ('any_event','branch_structural','source_degraded'):
        result['component/'+key]=posterior['global'][key]
    for key,value in posterior['global']['branch_source'].items():result['branch_source/'+key]=value
    for pid,row in posterior['patches'].items():
        for name in ('event','eligible','mimic'):result[pid+'/'+name]=row[name]
    _need(len(result)==439,'complete canonical 439 probabilities required')
    _need(all(type(v) in (int,float) and math.isfinite(v) and 0<=v<=1 for v in result.values()),
          'finite bounded SH probabilities required')
    return result


def _map_posterior(posterior,binding):
    result=copy.deepcopy(posterior)
    result['patches']={binding.canonical_to_global[p]:v for p,v in result['patches'].items()}
    result['component_id']=binding.component_id
    result['global_probability_scope']=binding.component_id
    result['canonical_diagnostic_coordinate_system']=CANONICAL_COMPONENT
    return result


class ComponentBelief:
    """Inference over deduplicated executed reports supplied by the global ledger.

    The caller must validate actual execution and the complete processing
    lineage before receive(). This component view validates proposition/root
    identity and report consistency; it does not replace that global ledger.
    """
    def __init__(self,binding,variant='structural',*,source_group='visual_0',verify_refined=True):
        _need(isinstance(binding,ComponentBinding),'registered component binding required')
        _need(variant in VARIANTS,'unknown component prior variant')
        _need(type(verify_refined) is bool,'explicit refinement switch required')
        self.binding=binding;self.variant=variant;self.source_group=_text(source_group,'shared source group')
        self.verify_refined=verify_refined
        self._base_bytes=canonical(build_component_priors(binding)['agent_payloads'][variant])
        self._by_id={};self._units={};self._aliases={};self._deliveries=[];self._conflicts=[];self._cache={}

    def _normalize(self,report,capture_root):
        _need(type(report) is dict,'executed global report required')
        allowed={'kind','id','component_id','patch_id','capture_root','acquisition_id','source_group','repeat_group',
                 'modality','quality','qualification','outcome','processing_id','scope_ref','property_id','assessment'}
        _need(set(report)<=allowed,'report contains unsupported/private fields')
        for name in ('id','component_id','patch_id','source_group','repeat_group','modality','quality','qualification','outcome'):
            _need(name in report,'missing report field '+name)
        _text(report['id'],'report ID')
        _need(report['component_id']==self.binding.component_id and report['patch_id'] in self.binding.global_to_canonical,
              'report belongs to another component or patch')
        root=report.get('capture_root',report.get('acquisition_id')) if capture_root is None else capture_root
        _text(root,'capture root')
        for name in ('capture_root','acquisition_id'):
            if name in report:_need(report[name]==root,'capture identity arguments disagree')
        _need(report['source_group']==self.source_group,'global shared observation source changed')
        _need(report['repeat_group']==self.source_group+':'+report['patch_id'],'global repeat group differs')
        _need(report['modality']=='visual','visual core report required')
        _need(report.get('kind','report')=='report' and report.get('assessment','assessed')=='assessed',
              'only actual assessed reports enter component inference')
        _need(report.get('scope_ref',self.binding.scope_ref)==self.binding.scope_ref
            and report.get('property_id',PROPERTY)==PROPERTY,'report scope/property differs')
        q=_number(report['quality'],'quality')
        _need(Decimal('.8')<=q<=1 and type(report['qualification']) is bool,'reliable core qualification/quality invalid')
        outcomes=('buckling_cue','suspected','local_no_detection') if report['qualification'] else ('indeterminate',)
        _need(report['outcome'] in outcomes,'inconsistent qualification/outcome')
        normalized={k:copy.deepcopy(report[k]) for k in ('id','component_id','patch_id','source_group','repeat_group',
            'modality','quality','qualification','outcome')}
        normalized['quality']=_decimal_text(q);normalized['capture_root']=root
        return normalized

    def receive(self,report,*,capture_root=None):
        row=self._normalize(report,capture_root)
        rid=row['id'];unit=(row['capture_root'],row['patch_id'],row['source_group'])
        scientific={k:v for k,v in row.items() if k!='id'}
        self._deliveries.append(dict(sequence=len(self._deliveries)+1,report_id=rid,
                                     capture_root=row['capture_root'],component_id=self.binding.component_id))
        if rid in self._by_id and self._by_id[rid]!=row:
            self._conflicts.append(dict(code='report_identity_conflict',report_id=rid))
            raise InputError('same global report ID changed content; component view blocked')
        if unit in self._units:
            primary=self._units[unit];previous={k:v for k,v in primary.items() if k!='id'}
            if scientific!=previous:
                self._conflicts.append(dict(code='capture_proposition_conflict',capture_root=row['capture_root'],patch_id=row['patch_id']))
                raise InputError('one capture/proposition returned conflicting reports; component view blocked')
            self._by_id[rid]=copy.deepcopy(row)
            aliases=self._aliases[unit]
            if rid not in aliases:aliases.append(rid)
            return dict(status='duplicate',new_evidence=False,primary_report_id=primary['id'],report_id=rid)
        count=sum(patch==row['patch_id'] for _,patch,_ in self._units)
        if count>=MAX_REPORTS_PER_POSITION:
            self._conflicts.append(dict(code='mathematical_report_capacity_exceeded',report_id=rid,patch_id=row['patch_id']))
            raise OutOfScope('new actual report exceeds component numerical capacity; current inference blocked')
        self._by_id[rid]=copy.deepcopy(row);self._units[unit]=copy.deepcopy(row);self._aliases[unit]=[rid]
        return dict(status='accepted',new_evidence=True,primary_report_id=rid,report_id=rid)

    def snapshot(self):
        reports=[copy.deepcopy(r) for r in self._units.values()]
        counts=Counter(r['patch_id'] for r in reports)
        full_counts={p:counts.get(p,0) for p in self.binding.global_patch_ids}
        payload=json.loads(self._base_bytes);selected=[]
        for unit,row in self._units.items():
            pid=self.binding.global_to_canonical[row['patch_id']]
            identity='component_view:'+digest(dict(binding_id=self.binding.binding_id,capture_root=row['capture_root'],
                                                   patch_id=row['patch_id'],source_group=row['source_group']))
            item=dict(id=identity,patch_id=pid,source_group='visual_0',repeat_group='visual_0:'+pid,
                      modality='visual',quality=row['quality'],qualification=row['qualification'],outcome=row['outcome'])
            payload['reports'].append(item)
            selected.append(dict(global_report_id=row['id'],report_aliases=list(self._aliases[unit]),
                capture_root=row['capture_root'],global_patch_id=row['patch_id'],global_source_group=row['source_group'],
                global_repeat_group=row['repeat_group'],canonical_report=copy.deepcopy(item),
                interpretation='identity normalization only, no new observation or independence claim'))
        validate_payload(payload)
        identity=digest(payload)
        projection=dict(schema_version=VERSION+'.canonical_projection',status='conflict' if self._conflicts else 'ready',
            component_id=self.binding.component_id,source_scope_ref=self.binding.scope_ref,
            canonical_scope_ref='P2_C1:grid.v1',binding_id=self.binding.binding_id,
            payload=payload,selected=selected,projection_id='component_projection:'+identity,
            created_observations=0,execution_cost_charged=False,
            global_source_group=self.source_group,normalization_is_not_source_independence=True)
        result=dict(schema_version=VERSION,component_id=self.binding.component_id,scope_ref=self.binding.scope_ref,
            binding_id=self.binding.binding_id,prior_sha256=digest(payload['prior']),
            status='conflict' if self._conflicts else 'ready',current=not self._conflicts,
            reports=reports,report_counts=full_counts,projection=projection,
            report_aliases={r['id']:list(self._aliases[unit]) for unit,r in self._units.items()},
            delivery_count=len(self._deliveries),conflicts=copy.deepcopy(self._conflicts),
            source_group=self.source_group,source_condition='shared declared normal core source',
            component_task_complete=False,completion_claim=None,sufficiency_evaluated=False,
            bridge_probability_evaluated=False,bridge_completion_claim=None)
        if self._conflicts:
            result.update(posterior=None,numerical_validation=None,canonical_posterior=None)
            return result
        reused=identity in self._cache
        if not reused:
            main=json.loads(canonical(infer(payload)))
            left=_probability_leaves(main)
            refined=json.loads(canonical(infer(payload,refined=True))) if self.verify_refined else None
            if refined is not None:
                right=_probability_leaves(refined);_need(set(left)==set(right),'probability leaves differ')
                differences={k:abs(left[k]-right[k]) for k in left};worst=max(differences,key=differences.get)
                check=dict(status='PASS' if differences[worst]<=REFINEMENT_TOLERANCE else 'FAIL',
                    probability_leaf_count=439,max_probability_absolute_difference=differences[worst],
                    worst_probability_path=worst,threshold=REFINEMENT_TOLERANCE,
                    interpretation='archivable main/refined numerical agreement, not engineering calibration')
                _need(check['status']=='PASS','component main/refined probabilities disagree')
            else:check=dict(status='NOT_ASSESSED',probability_leaf_count=439)
            self._cache[identity]=dict(main=main,refined=refined,comparison=check)
        saved=self._cache[identity]
        result.update(snapshot_id='component_snapshot:'+identity,canonical_posterior=copy.deepcopy(saved['main']),
            posterior=_map_posterior(saved['main'],self.binding),
            numerical_validation=dict(input_sha256=identity,cache_hit=reused,
                comparison=copy.deepcopy(saved['comparison']),refined=copy.deepcopy(saved['refined'])))
        return result
