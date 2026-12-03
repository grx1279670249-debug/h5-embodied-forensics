from copy import deepcopy
import math
import pytest
from forensics.inference.h5_column_inventory_priority import (
    build_priority_table,in_hotspot,location_weight,validate_priority_table,digest)


def small_task():
    patches={str(i):dict(area_m2=a,uv_m=[0.,v]) for i,(a,v) in enumerate([(1.,.5),(2.,3.5),(1.,6.75),(1.,3.)])}
    return dict(column_component_ids=['C'],geometry_catalog_sha256='public-geometry',
        registry={'inventory:C':dict(task_id='inventory:C',task_kind='inventory',component_id='C',surface_id='C:shell',
                                    patches=patches,full_scope_patch_ids=list(patches))},
        surfaces={'C:shell':dict(kind='cylinder',height_m=7.)})


def test_frozen_bands_clipped_union_and_no_mid_band():
    assert in_hotspot(0.,7.) and in_hotspot(1.,7.) and in_hotspot(6.5,7.) and in_hotspot(7.,7.)
    assert not in_hotspot(3.5,7.) and not in_hotspot(1.0001,7.)
    assert all(in_hotspot(v,1.2) for v in [0.,.6,1.2])
    assert location_weight(3.5,7.)==1. and location_weight(.5,7.)==3.
    with pytest.raises(ValueError):in_hotspot(7.1,7.)


def test_area_normalization_and_nonexternal_scope_retained():
    t=small_task();classes={'inventory:C':{'0':'external','1':'external','2':'external','3':'solid_contact_or_covered'}}
    r=build_priority_table(t,classes);p=r['tasks']['inventory:C']['patches']
    assert p['0']['pi_N']==.25 and p['1']['pi_N']==.5
    assert p['0']['pi_P']==3/8 and p['1']['pi_P']==2/8 and p['2']['pi_P']==3/8
    assert p['3']['pi_N']==p['3']['pi_P']==0 and len(p)==4
    assert math.isclose(sum(x['pi_N'] for x in p.values()),1.)
    assert math.isclose(sum(x['pi_P'] for x in p.values()),1.)
    assert r['categories']==['crack','spall'] and r['categories_share_one_area']
    assert validate_priority_table(t,r)


def test_missing_class_private_input_and_rehashed_weight_tamper_rejected():
    t=small_task();c={'inventory:C':{k:'external' for k in t['registry']['inventory:C']['patches']}}
    r=build_priority_table(t,c);bad=deepcopy(r);bad['tasks']['inventory:C']['patches']['0']['pi_P']+=.1
    bad['priority_sha256']=digest({k:v for k,v in bad.items() if k!='priority_sha256'})
    with pytest.raises(ValueError):validate_priority_table(t,bad)
    with pytest.raises(ValueError):build_priority_table(t,{'inventory:C':{'0':'external'}})
    with pytest.raises(ValueError):build_priority_table(dict(t,global_world_seed=123),c)


def test_observation_and_action_support_not_used_for_priority():
    t=small_task();c={'inventory:C':{k:'external' for k in t['registry']['inventory:C']['patches']}}
    one=build_priority_table(t,c);other=deepcopy(t);other['actions']={'unrelated':{'qualified_patch_ids':[]}}
    assert build_priority_table(other,c)==one
