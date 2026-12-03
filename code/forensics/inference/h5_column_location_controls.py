"""Public N/P/M location controls with an auditable equal-area permutation.

The M map is not a rigid geometric translation and is not inferred from damage.
All three maps are constructed from public registered geometry before reset.
"""
from __future__ import annotations
from collections import Counter,defaultdict
from copy import deepcopy
import math

from forensics.inference.h5_column_inventory_priority import (
    VERSION as LEGACY_VERSION,build_priority_table as _build_legacy,
    priority_from_geometry as _legacy_from_geometry,in_hotspot,digest,need,_reject_private)

VERSION='h5.column_location_controls.v1'
VARIANTS=('N','P','M')


def _extend_legacy(base):
    result=deepcopy(base)
    result['legacy_schema_version']=LEGACY_VERSION
    result['legacy_priority_sha256']=result.pop('priority_sha256')
    result['schema_version']=VERSION
    for tid,entry in result['tasks'].items():
        rows=entry['patches'];groups=defaultdict(list);donor_map={}
        for pid,row in rows.items():
            if row['scoring_domain']:groups[float(row['area_m2']).hex()].append(pid)
            else:donor_map[pid]=pid
        group_records=[]
        for area_hex,ids in sorted(groups.items()):
            ordered=sorted(ids,key=lambda pid:(rows[pid]['location_weight_engineering'],pid))
            donors=list(reversed(ordered))
            for target,donor in zip(ordered,donors):
                need(rows[target]['area_m2']==rows[donor]['area_m2'],'equal-area group changed exact area')
                donor_map[target]=donor
            group_records.append(dict(area_hex=area_hex,area_m2=float.fromhex(area_hex),
                ordered_target_ids=ordered,donor_ids=donors,
                order_rule='ascending original P raw weight, then stable patch ID; donor list reversed',
                weight_multiset_P=dict(sorted(Counter(str(rows[p]['location_weight_engineering']) for p in ids).items()))))
        for pid,row in rows.items():
            donor=donor_map[pid];source=rows[donor]
            row['donor_patch_id']=donor
            row['location_weight_permuted']=source['location_weight_engineering']
            # Copy, rather than renormalize, so the old P numeric multiset is exact.
            row['pi_M']=source['pi_P'] if row['scoring_domain'] else 0.
        external={pid for pid,row in rows.items() if row['scoring_domain']}
        need(set(donor_map)==set(rows),'donor map omitted a registered point')
        need({donor_map[p] for p in external}==external,'external donors are not a bijection')
        need(sorted(rows[p]['pi_P'] for p in external)==sorted(rows[p]['pi_M'] for p in external),
             'permuted normalized mass multiset differs')
        need(sorted(rows[p]['location_weight_engineering'] for p in external)==sorted(rows[p]['location_weight_permuted'] for p in external),
             'permuted raw-weight multiset differs')
        for variant in VARIANTS:
            need(math.isclose(math.fsum(r['pi_'+variant] for r in rows.values()),1.,rel_tol=0.,abs_tol=1e-12),
                 'normalized control mass differs from one')
        hot={p for p in external if rows[p]['hotspot']}
        p_high={p for p in external if rows[p]['location_weight_engineering']>1.}
        m_high={p for p in external if rows[p]['location_weight_permuted']>1.}
        area=lambda ids:math.fsum(rows[p]['area_m2'] for p in ids)
        overlap=area(p_high&m_high);union=area(p_high|m_high)
        changed=[p for p in sorted(external) if rows[p]['pi_M']!=rows[p]['pi_P']]
        diagnostics=dict(external_points=len(external),equal_area_groups=len(groups),
            changed_weight_points=len(changed),changed_patch_ids=changed,
            donor_identity_points=sum(donor_map[p]==p for p in external),
            total_mass={v:math.fsum(r['pi_'+v] for r in rows.values()) for v in VARIANTS},
            mass_in_original_hotspot={v:math.fsum(rows[p]['pi_'+v] for p in hot) for v in VARIANTS},
            mass_outside_original_hotspot={v:math.fsum(rows[p]['pi_'+v] for p in external-hot) for v in VARIANTS},
            original_hotspot_area_m2=area(hot),outside_hotspot_area_m2=area(external-hot),
            high_weight_P_area_m2=area(p_high),high_weight_M_area_m2=area(m_high),
            high_weight_overlap_area_m2=overlap,high_weight_overlap_points=len(p_high&m_high),
            high_weight_jaccard_area=overlap/union if union else None,
            positive_external_mass_all_variants=all(rows[p]['pi_'+v]>0 for p in external for v in VARIANTS),
            nonexternal_mass_zero_all_variants=all(r['pi_'+v]==0 for r in rows.values() if not r['scoring_domain'] for v in VARIANTS),
            normalized_mass_multiset_preserved=True,raw_weight_multiset_preserved=True,
            M_equals_P=not bool(changed))
        entry['permutation']=dict(method='equal-area group stable weight-rank reversal',
            area_group_equality='exact binary64 value via float.hex; no tolerance merging',
            scope='external registered samples within this column only',
            donor_map=donor_map,groups=group_records,diagnostics=diagnostics,
            rigid_geometric_translation=False,azimuthal_symmetry_guaranteed=False,
            candidate_support_used=False,world_or_seed_used=False)
    result['location_control_contract']=dict(variants=list(VARIANTS),all_maps_built_together=True,
        M_definition='equal-area permutation of P; not a rigid geometric shift',
        N_P_values_preserved_from_legacy=True,nonexternal_points_fixed=True,
        original_hotspot_definition_unchanged=True,calibrated_probability=False,
        world_seed_or_truth_input=False,observation_or_candidate_opportunity_input=False)
    result['variant_sha256s']=variant_sha256s(result)
    result['priority_sha256']=digest(result)
    return result


def variant_sha256s(table):
    """Hash exactly {task_id: {patch_id: pi_variant}}, with canonical digest."""
    return {v:digest({tid:{pid:r['pi_'+v] for pid,r in e['patches'].items()}
                       for tid,e in table['tasks'].items()}) for v in VARIANTS}


def build_location_controls(task,classifications):
    _reject_private(task);_reject_private(classifications)
    return _extend_legacy(_build_legacy(task,classifications))


def location_controls_from_geometry(task,geometry):
    return _extend_legacy(_legacy_from_geometry(task,geometry))


def legacy_priority_table(task,table):
    classes={tid:{pid:r['classification'] for pid,r in e['patches'].items()} for tid,e in table['tasks'].items()}
    return _build_legacy(task,classes)


def validate_location_controls(task,table):
    _reject_private(table)
    need(table.get('schema_version')==VERSION,'location controls schema differs')
    need(table.get('priority_sha256')==digest({k:v for k,v in table.items() if k!='priority_sha256'}),'controls hash differs')
    base=legacy_priority_table(task,table)
    need(base['priority_sha256']==table.get('legacy_priority_sha256'),'legacy priority binding differs')
    need(_extend_legacy(base)==table,'control donor mapping, weights or diagnostics differ from frozen public rule')
    return True


# Explicit compatibility aliases for archived evaluation helpers only.
validate_priority_table=validate_location_controls
