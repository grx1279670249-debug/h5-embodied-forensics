"""Pure public-input tests: no world sampling or probability inference."""
from copy import deepcopy
import math
import pytest
from forensics.inference.h5_column_inventory_priority import build_priority_table
from forensics.inference.h5_column_location_controls import (
    build_location_controls,validate_location_controls,variant_sha256s,digest)


def task():
    # Two exact area groups, each containing both high and low P weights.
    points=[('a',1.,.5),('b',1.,3.),('c',1.,6.8),('d',1.,4.),('e',2.,.7),('f',2.,2.),('g',1.,2.5)]
    patches={pid:dict(area_m2=a,uv_m=[0.,v]) for pid,a,v in points}
    return dict(column_component_ids=['C'],geometry_catalog_sha256='public_fixture',
        registry={'inventory:C':dict(task_id='inventory:C',component_id='C',surface_id='C:shell',task_kind='inventory',patches=patches,full_scope_patch_ids=list(patches))},
        surfaces={'C:shell':dict(kind='cylinder',height_m=7.)})


def classes(t):
    return {'inventory:C':{pid:'solid_contact_or_covered' if pid=='g' else 'external' for pid in t['registry']['inventory:C']['patches']}}


def test_P_and_N_are_exactly_preserved_and_M_conserves_area_group_multisets():
    t=task();c=classes(t);old=build_priority_table(t,c);new=build_location_controls(t,c)
    assert new['legacy_priority_sha256']==old['priority_sha256']
    rows=new['tasks']['inventory:C']['patches'];audit=new['tasks']['inventory:C']['permutation']
    for pid,row in rows.items():
        for name,value in old['tasks']['inventory:C']['patches'][pid].items():assert row[name]==value
        donor=rows[row['donor_patch_id']]
        assert donor['area_m2']==row['area_m2']
        assert row['pi_M']==donor['pi_P'] and row['location_weight_permuted']==donor['location_weight_engineering']
    assert rows['g']['pi_M']==0 and rows['g']['donor_patch_id']=='g'
    for group in audit['groups']:
        ids=group['ordered_target_ids'];donors=group['donor_ids']
        assert len(ids)==len(set(ids)) and set(ids)==set(donors)
        assert sorted(rows[p]['pi_P'] for p in ids)==sorted(rows[p]['pi_M'] for p in ids)
        assert sorted(rows[p]['location_weight_engineering'] for p in ids)==sorted(rows[p]['location_weight_permuted'] for p in ids)
    assert audit['diagnostics']['changed_weight_points']==6
    assert audit['diagnostics']['high_weight_overlap_area_m2']==0
    assert audit['diagnostics']['mass_in_original_hotspot']['M']<audit['diagnostics']['mass_in_original_hotspot']['P']
    assert all(math.isclose(sum(r['pi_'+v] for r in rows.values()),1.) for v in ['N','P','M'])
    assert variant_sha256s(new)==new['variant_sha256s']
    assert validate_location_controls(t,new)


def test_exact_area_grouping_does_not_merge_close_unequal_areas():
    t=task();t['registry']['inventory:C']['patches']['f']['area_m2']=2.0000000000000004
    result=build_location_controls(t,classes(t));rows=result['tasks']['inventory:C']['patches']
    assert rows['e']['donor_patch_id']=='e' and rows['f']['donor_patch_id']=='f'
    assert len(result['tasks']['inventory:C']['permutation']['groups'])==3


def test_rehashed_donor_or_pi_tamper_and_private_inputs_rejected():
    t=task();r=build_location_controls(t,classes(t))
    for field,value in [('donor_patch_id','e'),('pi_M',.25)]:
        bad=deepcopy(r);bad['tasks']['inventory:C']['patches']['a'][field]=value
        bad['priority_sha256']=digest({k:v for k,v in bad.items() if k!='priority_sha256'})
        with pytest.raises(ValueError):validate_location_controls(t,bad)
    with pytest.raises(ValueError):build_location_controls(dict(t,seed=1),classes(t))
    with pytest.raises(ValueError):build_location_controls(dict(t,private_condition='aligned'),classes(t))


def test_candidate_order_and_observation_opportunities_do_not_define_map():
    t=task();r=build_location_controls(t,classes(t));modified=deepcopy(t)
    modified['actions']={'not-used':{'qualified_patch_ids':['a'],'candidate_count':99}}
    assert build_location_controls(modified,classes(t))==r
    permuted=deepcopy(t);permuted['registry']['inventory:C']['patches']=dict(reversed(list(t['registry']['inventory:C']['patches'].items())))
    assert build_location_controls(permuted,classes(permuted))==r


def test_degenerate_group_is_reported_without_fake_contrast():
    t=task();t['surfaces']['C:shell']['height_m']=1.
    for p in t['registry']['inventory:C']['patches'].values():p['uv_m'][1]=.5
    r=build_location_controls(t,classes(t))
    assert r['tasks']['inventory:C']['permutation']['diagnostics']['M_equals_P']
