"""Public inspection extents and synthetic priority zones, never event labels.

Required-area accounting uses disjoint task regions. Priority zones can overlap
and only affect planning; their displayed area is an interval union.
"""
import math
from forensics.sim.bridge_reference import (GEOMETRY_REVISION,
    BURIED_PILE_REVISION,MIDPOINT_TIE_REVISION,FULL_COLUMN_GEOMETRY_REVISIONS,
    BURIED_GEOMETRY_REVISIONS)


# Keep the first full-column revision named for historical callers; capability
# checks must include the later full-column and buried-pile revisions.
NEW_GEOMETRY = GEOMETRY_REVISION
CURRENT_GEOMETRY = MIDPOINT_TIE_REVISION
FULL_COLUMN_REVISIONS = FULL_COLUMN_GEOMETRY_REVISIONS
BURIED_MOTION_REVISIONS = BURIED_GEOMETRY_REVISIONS
TASK_REVISIONS = {GEOMETRY_REVISION:'v2',BURIED_PILE_REVISION:'v3',MIDPOINT_TIE_REVISION:'v4'}


def full_column_partitions(surface, cfg):
    bottom=surface.frame.origin[2]
    # Four bands for the confirmed default; clip/deduplicate for variants.
    upper_center=max(cfg.tie_beam_levels_m)
    cuts=sorted({0.,surface.height,
        *(max(0.,min(surface.height,z-bottom)) for z in
          (bottom+1.,upper_center-cfg.tie_beam_height_m/2,
           upper_center+cfg.tie_beam_height_m/2))})
    return [(i*surface.width/4,(i+1)*surface.width/4,a,b)
            for i in range(4) for a,b in zip(cuts,cuts[1:]) if b>a]


def column_priority_zones(surface,cfg,*,bottom_m=1.,top_m=.5,connection_margin_m=.25):
    bottom=surface.frame.origin[2];top=bottom+surface.height
    center=max(cfg.tie_beam_levels_m)
    requested=(('bottom',bottom,bottom+bottom_m),('top',top-top_m,top),
        ('upper_tie_connection',center-cfg.tie_beam_height_m/2-connection_margin_m,
         center+cfg.tie_beam_height_m/2+connection_margin_m))
    zones=[]
    for name,a,b in requested:
        a,b=max(bottom,a),min(top,b)
        if b<=a:
            continue
        zones.append(dict(id=surface.component_id+':priority:'+name,
            component_id=surface.component_id,surface_id=surface.surface_id,
            kind=name,bounds_z_m=[a,b],bounds_uv_m=[0.,surface.width,a-bottom,b-bottom],
            source_kind='synthetic_geometric_priority',
            meaning='planning_priority_only',exempts_other_regions=False,
            calibrated_event_probability=False))
    merged=[]
    for a,b in sorted(z['bounds_z_m'] for z in zones):
        if merged and a<=merged[-1][1]:
            merged[-1][1]=max(merged[-1][1],b)
        else:
            merged.append([a,b])
    return zones,surface.width*sum(b-a for a,b in merged)


def rail_partitions(surface,max_length_m):
    count=math.ceil(surface.width/max_length_m)
    return [(i*surface.width/count,(i+1)*surface.width/count,0.,surface.height)
            for i in range(count)]


def validate_scope_parameters(railing_region_max_length_m,bottom_m,top_m,connection_margin_m):
    if not math.isfinite(railing_region_max_length_m) or not .25<=railing_region_max_length_m<=100.:
        raise ValueError('rail region length must be between .25 and 100 m')
    if any(not math.isfinite(x) or x<0 for x in (bottom_m,top_m,connection_margin_m)):
        raise ValueError('priority lengths must be finite and nonnegative')
