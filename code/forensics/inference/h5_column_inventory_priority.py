"""Public column crack/spall location priority; not a calibrated probability.

Only public surface coordinates/areas and geometry classifications are accepted.
No world, observation, condition label or posterior is an input.
"""
from __future__ import annotations
import hashlib
import json
import math

VERSION='h5.column_inventory_location_priority.v1'
CLASSES={'external','solid_contact_or_covered','boundary_unknown'}


def digest(value):
    return hashlib.sha256((json.dumps(value,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n').encode()).hexdigest()


def need(ok,message):
    if not ok:raise ValueError(message)


def _number(x,label,positive=False):
    need(type(x) in (int,float) and math.isfinite(x) and (not positive or x>0),label)
    return float(x)


def in_hotspot(v,height):
    h=_number(height,'positive column height required',True);z=_number(v,'finite local height required')
    need(0<=z<=h,'point outside column height')
    return z<=min(1.,h) or z>=max(0.,h-.5)


def location_weight(v,height,inside=3.,outside=1.):
    a=_number(inside,'positive inside weight required',True);b=_number(outside,'positive outside weight required',True)
    return a if in_hotspot(v,height) else b


def _reject_private(value):
    if isinstance(value,dict):
        need(not (set(value)&{'seed','global_seed','global_world_seed','world_seed','component_seed','worlds','private','truth','truth_id',
            'world_condition','condition_label','location_condition','generation_condition','private_condition','remaining_instances'}),
             'private state/identity/condition is not a priority input')
        for child in value.values():_reject_private(child)
    elif isinstance(value,(tuple,list)):
        for child in value:_reject_private(child)


def build_priority_table(task,classifications):
    """classifications: {column_inventory_task_id: {patch_id: public class}}."""
    _reject_private(task);_reject_private(classifications)
    registry=task['registry'];columns=set(task['column_component_ids'])
    entries={tid:e for tid,e in registry.items() if e['task_kind']=='inventory' and e['component_id'] in columns}
    need(len(entries)==len(columns) and {e['component_id'] for e in entries.values()}==columns,'one inventory task per column required')
    need(set(classifications)==set(entries),'classification tasks differ from column inventory')
    output={}
    for tid,entry in sorted(entries.items()):
        surface=task['surfaces'][entry['surface_id']];need(surface['kind']=='cylinder','registered column cylinder required')
        height=_number(surface['height_m'],'positive column height required',True)
        patches=entry['patches'];classes=classifications[tid]
        need(set(classes)==set(patches)==set(entry['full_scope_patch_ids']),'full public scope classification required')
        rows={};area=0.;weighted=0.
        for pid,p in sorted(patches.items()):
            need(classes[pid] in CLASSES,'unknown public surface classification')
            a=_number(p['area_m2'],'positive patch area required',True);v=p['uv_m'][1]
            hot=in_hotspot(v,height);external=classes[pid]=='external';w=3. if hot else 1.
            rows[pid]=dict(area_m2=a,uv_m=list(p['uv_m']),classification=classes[pid],hotspot=hot,
                          location_weight_neutral=1.,location_weight_engineering=w,
                          scoring_domain=external)
            if external:area+=a;weighted+=a*w
        need(area>0 and weighted>0,'column has no positive external scoring area')
        for row in rows.values():
            row['pi_N']=row['area_m2']/area if row['scoring_domain'] else 0.
            row['pi_P']=row['area_m2']*row['location_weight_engineering']/weighted if row['scoring_domain'] else 0.
        output[tid]=dict(task_id=tid,component_id=entry['component_id'],surface_id=entry['surface_id'],
            height_m=height,external_area_m2=area,weighted_external_area_m2=weighted,patches=rows)
    result=dict(schema_version=VERSION,geometry_catalog_sha256=task['geometry_catalog_sha256'],
        tasks=output,categories=['crack','spall'],categories_share_one_area=True,
        bottom_width_m=1.,top_width_m=.5,combination='union',mid_connection_band_included=False,
        engineering_ratio=[3,1],neutral_ratio=[1,1],normalization='per-column public external sample area',
        scope_classification_sha256=digest(classifications),source_support='PWRI4287 printed pp23-25; widths and weights are synthetic assumptions',
        calibrated_probability=False,nonexternal_obligations_retained=True,continuous_surface_complete=False)
    result['priority_sha256']=digest(result)
    return result


def priority_from_geometry(task,geometry):
    """Convenience at task preparation: public analytic geometry only, no reset."""
    from forensics.sim.h5_bridge_surface_scope import classify_surface_point
    classes={}
    columns=set(task['column_component_ids'])
    for tid,e in task['registry'].items():
        if e['task_kind']=='inventory' and e['component_id'] in columns:
            surface=geometry.geometry.surface(e['surface_id'])
            classes[tid]={pid:classify_surface_point(geometry.geometry,surface,p['uv_m'])['classification']
                          for pid,p in e['patches'].items()}
    return build_priority_table(task,classes)


def validate_priority_table(task,table):
    need(table.get('schema_version')==VERSION,'priority schema differs')
    need(table.get('priority_sha256')==digest({k:v for k,v in table.items() if k!='priority_sha256'}),'priority hash differs')
    classes={tid:{pid:r['classification'] for pid,r in entry['patches'].items()} for tid,entry in table['tasks'].items()}
    need(build_priority_table(task,classes)==table,'priority content differs from public task and frozen rule')
    return True
