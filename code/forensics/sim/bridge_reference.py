"""Four precast box girders constrained by the three user reference drawings.

D1: 4x20 m single-unit bearing layout (reaction values are not used).
D2: XXL-20-0-2 section, mm. D3: substructure, cm except h/L in m.
Explicitly unprovided dimensions stay named/configurable assumptions.
The 2026-10-14 ground/tie anchors are a user-approved synthetic geometry
convention, not surveyed elevations or a finite-element calibration.
"""
from __future__ import annotations

import math
from dataclasses import dataclass,asdict
from forensics.sim.bridge_geometry import (Frame,Solid,Surface,BridgeGeometry,IDENTITY,finite,unit)

GEOMETRY_REVISION = 'ground_tie_2026_10_14'
LEGACY_GEOMETRY_REVISION = 'legacy_2026_10_02'
BURIED_PILE_REVISION = 'buried_pile_column7_2026_10_14'
MIDPOINT_TIE_REVISION = 'mid_tie_column7_2026_10_14'
BURIED_GEOMETRY_REVISIONS = frozenset((BURIED_PILE_REVISION,MIDPOINT_TIE_REVISION))
FULL_COLUMN_GEOMETRY_REVISIONS = BURIED_GEOMETRY_REVISIONS|{GEOMETRY_REVISION}


@dataclass(frozen=True)
class DrawingBridgeConfig:
    prototype: str = 'four_box_reference_v1'
    geometry_revision: str = MIDPOINT_TIE_REVISION
    spans_m: tuple[float,...] = (20.,20.,20.,20.)
    width_m: float = 12.75
    girder_count: int = 4
    girder_depth_m: float = 1.20
    outer_girder_edge_offset_m: float = 1.65
    inner_flange_width_m: float = 2.40
    midspan_top_thickness_m: float = .18
    midspan_bottom_thickness_m: float = .18
    midspan_web_thickness_m: float = .20
    support_bottom_thickness_m: float = .25
    support_web_thickness_m: float = .25
    wet_joint_thickness_m: float = .18
    cast_topping_m: float = .10
    pavement_m: float = .10
    crossfall: float = 0.0  # user override 2026-10-02: flat deck; source drawing is 2%
    barrier_width_m: float = .50
    cap_width_m: float = 11.35       # transverse length, D3
    cap_height_m: float = 1.40
    cap_chamfer_width_m: float = .75
    cap_chamfer_height_m: float = .65
    cap_length_m: float = 1.70      # longitudinal, D3 h < 10 m row
    column_y_m: float = 3.55
    column_radius_m: float = .60
    pile_radius_m: float = .70
    tie_beam_width_m: float = .90
    tie_beam_height_m: float = 1.20
    seismic_block_width_m: float = .30
    seismic_block_height_m: float = .60
    # Not explicitly dimensioned in the supplied cropped drawings:
    # Historical revisions use absolute deck/ground defaults (8/0 m). The new
    # revision derives the deck from an explicitly defined clear column height.
    deck_top_m: float | None = None
    ground_top_m: float | None = None
    pier_height_definition: str | None = None
    pier_height_m: float | None = None
    upper_tie_top_clearance_m: float | None = None
    soil_depth_margin_m: float | None = None
    # Retained in serialized configurations for historical replay. In the new
    # revision this is derived from the lower tie top; a conflicting input fails.
    column_bottom_m: float | None = None
    overhang_m: float = .60
    box_outer_top_width_m: float = 1.50
    box_bottom_width_m: float = 1.00
    bearing_height_m: float = .15
    bearing_width_m: float = .35
    bearing_length_m: float = .45
    pedestal_height_m: float = .20
    pedestal_width_m: float = .65
    pedestal_length_m: float = .70
    longitudinal_joint_m: float = .10
    diaphragm_length_m: float = .80
    thickened_end_zone_m: float = 1.00
    railing_height_m: float = 1.10
    pile_length_m: float = 8.00
    tie_beam_levels_m: tuple[float,...] | None = None

    def __post_init__(self):
        object.__setattr__(self,'spans_m',tuple(self.spans_m))
        if self.geometry_revision not in FULL_COLUMN_GEOMETRY_REVISIONS|{LEGACY_GEOMETRY_REVISION}:
            raise ValueError('unknown reference geometry revision')
        tied=self.geometry_revision in FULL_COLUMN_GEOMETRY_REVISIONS
        buried=self.geometry_revision in BURIED_GEOMETRY_REVISIONS
        midpoint=self.geometry_revision==MIDPOINT_TIE_REVISION
        finite((self.tie_beam_height_m,),positive=True)
        ground=(.80 if buried else 0.) if self.ground_top_m is None else self.ground_top_m
        finite((ground,));object.__setattr__(self,'ground_top_m',ground)
        height_fields=('pier_height_definition','pier_height_m','upper_tie_top_clearance_m','soil_depth_margin_m')
        if buried:
            definition='clear_column' if self.pier_height_definition is None else self.pier_height_definition
            if definition!='clear_column':
                raise ValueError('this revision defines pier_height_m as clear_column only')
            height=7. if self.pier_height_m is None else self.pier_height_m
            finite((height,),positive=True)
            if midpoint:
                # Match beam centre to the column midpoint. The top clearance
                # is a derived serialization field, not a second free input.
                clearance=(height-self.tie_beam_height_m)/2
                if self.upper_tie_top_clearance_m is not None:
                    finite((self.upper_tie_top_clearance_m,))
                    if not math.isclose(self.upper_tie_top_clearance_m,clearance,rel_tol=0.,abs_tol=1e-9):
                        raise ValueError('upper_tie_top_clearance_m conflicts with column_midpoint placement')
            else:
                clearance=.85 if self.upper_tie_top_clearance_m is None else self.upper_tie_top_clearance_m
            soil_margin=1. if self.soil_depth_margin_m is None else self.soil_depth_margin_m
            finite((height,clearance,soil_margin),positive=True)
            object.__setattr__(self,'pier_height_definition',definition)
            object.__setattr__(self,'pier_height_m',height)
            object.__setattr__(self,'upper_tie_top_clearance_m',clearance)
            object.__setattr__(self,'soil_depth_margin_m',soil_margin)
            upper_center=(ground+height/2 if midpoint else
                          ground+height-clearance-self.tie_beam_height_m/2)
            expected_levels=(ground-self.tie_beam_height_m/2,upper_center)
            deck=(ground+height+self.cap_height_m+self.pedestal_height_m+
                  self.bearing_height_m+self.girder_depth_m+self.cast_topping_m)
            if self.deck_top_m is not None:
                finite((self.deck_top_m,))
                if not math.isclose(self.deck_top_m,deck,rel_tol=0.,abs_tol=1e-9):
                    raise ValueError('deck_top_m conflicts with the declared clear column height')
        else:
            if any(getattr(self,k) is not None for k in height_fields):
                raise ValueError('height/soil parameters require the buried-pile revision')
            expected_levels=(.20,3.50) if tied else (.80,2.80)
            deck=8. if self.deck_top_m is None else self.deck_top_m
        object.__setattr__(self,'deck_top_m',deck)
        levels=self.tie_beam_levels_m
        if levels is None:
            levels=expected_levels
        levels=tuple(levels)
        if len(levels)!=2:
            raise ValueError('reference geometry requires lower and upper tie centers')
        finite(levels)
        if buried and any(not math.isclose(a,b,rel_tol=0.,abs_tol=1e-9) for a,b in zip(levels,expected_levels)):
            raise ValueError('tie_beam_levels_m conflicts with ground/height/clearance anchors')
        if buried:
            levels=expected_levels
        object.__setattr__(self,'tie_beam_levels_m',levels)
        bottom=ground if buried else levels[0]+self.tie_beam_height_m/2 if tied else .20
        if self.column_bottom_m is not None:
            finite((self.column_bottom_m,))
            if tied and not math.isclose(self.column_bottom_m,bottom,rel_tol=0.,abs_tol=1e-9):
                raise ValueError('column/pile interface must equal the lower tie top in this revision')
            if not tied:
                bottom=self.column_bottom_m
        object.__setattr__(self,'column_bottom_m',bottom)
        if self.prototype!='four_box_reference_v1' or self.girder_count!=4 or len(self.spans_m)!=4:
            raise ValueError('drawing prototype requires four girders and four spans')
        finite(self.spans_m,positive=True)
        for k,v in asdict(self).items():
            if k in {'prototype','geometry_revision','spans_m','tie_beam_levels_m',*height_fields}:continue
            # Absolute elevations may be zero or negative; dimensions may not.
            finite((v,),positive=k not in {'crossfall','ground_top_m','deck_top_m','column_bottom_m'})
        if levels[0]+self.tie_beam_height_m/2>=levels[1]-self.tie_beam_height_m/2:
            raise ValueError('lower and upper tie envelopes must be separated')
        if buried and self.column_bottom_m>self.ground_top_m:
            raise ValueError('pile top must not protrude above the declared ground')
        if not buried and self.column_bottom_m<=self.ground_top_m:
            raise ValueError('column/pile interface must remain above the declared ground')
        if self.column_bottom_m-self.pile_length_m>=self.ground_top_m:
            raise ValueError('pile must extend below the declared ground')
        if self.geometry_revision==GEOMETRY_REVISION and not self.lower_tie_bottom_m<self.ground_top_m<self.lower_tie_top_m:
            raise ValueError('lower tie must be partially buried at the declared ground')
        if abs(self.crossfall)>.06:raise ValueError('crossfall outside declared geometric support')
        if self.wet_joint_width_m<=0 or self.box_bottom_width_m>=self.box_outer_top_width_m:
            raise ValueError('invalid girder spacing or box proportions')
        if self.girder_depth_m<=self.midspan_top_thickness_m+self.support_bottom_thickness_m:
            raise ValueError('no box cavity remains')
        if self.cap_height_m<=self.cap_chamfer_height_m or self.cap_width_m<=2*self.cap_chamfer_width_m:
            raise ValueError('invalid cap chamfers')
        if max(abs(y) for y in self.girder_centers_y)+self.pedestal_width_m/2>self.cap_width_m/2:
            raise ValueError('bearing pedestal exceeds cap')
        if self.bearing_width_m>self.box_bottom_width_m or self.bearing_length_m>self.diaphragm_length_m:
            raise ValueError('bearing cannot fit beneath solid girder support region')
        if self.pedestal_width_m<self.bearing_width_m or self.pedestal_length_m<self.bearing_length_m:
            raise ValueError('bearing exceeds its pedestal')
        if self.cap_length_m<self.pedestal_length_m or self.cap_length_m<self.bearing_length_m:
            raise ValueError('support footprint exceeds longitudinal cap width')
        lowest_column_top=self.column_top-abs(self.crossfall)*self.column_y_m+abs(self.crossfall)*self.column_radius_m
        if lowest_column_top<=max(self.column_bottom_m,self.upper_tie_top_m):
            raise ValueError('tie beam intersects cap or no column height remains')
        if min(self.spans_m)<=2*self.thickened_end_zone_m+self.longitudinal_joint_m:
            raise ValueError('span too short for end regions')
        if self.diaphragm_length_m>2*self.overhang_m:
            raise ValueError('end overhang cannot contain the support diaphragm')
        if self.column_y_m+self.column_radius_m>self.cap_width_m/2-self.cap_chamfer_width_m:
            raise ValueError('column must lie beneath full-depth cap')
        h=self.column_top+abs(self.crossfall)*self.column_y_m-self.column_bottom_m
        if not 0<h<10 and self.cap_length_m<1.9:
            raise ValueError('D3 requires 1.90 m cap longitudinal width for h >= 10 m')

    @property
    def axes_x(self):return tuple(sum(self.spans_m[:i]) for i in range(5))

    @property
    def girder_spacing_m(self):return (self.width_m-2*self.outer_girder_edge_offset_m)/(self.girder_count-1)

    @property
    def wet_joint_width_m(self):return self.girder_spacing_m-self.inner_flange_width_m

    @property
    def girder_centers_y(self):
        return tuple(-self.width_m/2+self.outer_girder_edge_offset_m+i*self.girder_spacing_m for i in range(4))

    @property
    def precast_top(self):return self.deck_top_m-self.cast_topping_m

    @property
    def girder_bottom(self):return self.precast_top-self.girder_depth_m

    @property
    def cap_top(self):return self.girder_bottom-self.bearing_height_m-self.pedestal_height_m

    @property
    def column_top(self):return self.cap_top-self.cap_height_m

    @property
    def lower_tie_center_m(self):return self.tie_beam_levels_m[0]

    @property
    def lower_tie_bottom_m(self):return self.lower_tie_center_m-self.tie_beam_height_m/2

    @property
    def lower_tie_top_m(self):return self.lower_tie_center_m+self.tie_beam_height_m/2

    @property
    def upper_tie_center_m(self):return self.tie_beam_levels_m[1]

    @property
    def upper_tie_bottom_m(self):return self.upper_tie_center_m-self.tie_beam_height_m/2

    @property
    def upper_tie_top_m(self):return self.upper_tie_center_m+self.tie_beam_height_m/2

    @property
    def upper_tie_position_rule(self):
        if self.geometry_revision==MIDPOINT_TIE_REVISION:return 'column_midpoint'
        if self.geometry_revision==BURIED_PILE_REVISION:return 'column_top_clearance'
        return 'explicit_tie_centers'

    @property
    def column_pile_interface_m(self):return self.column_bottom_m

    @property
    def ground_bottom_m(self):
        # This opaque soil envelope is a visibility/collision proxy, not a soil
        # mechanics model. Historical revisions retain their exact thin slab.
        if self.geometry_revision in BURIED_GEOMETRY_REVISIONS:
            return self.column_bottom_m-self.pile_length_m-self.soil_depth_margin_m
        return self.ground_top_m-.30

    @property
    def ground_thickness_m(self):return self.ground_top_m-self.ground_bottom_m

    def deck_elevation(self,y):return self.deck_top_m+self.pavement_m+self.crossfall*y


def _prism(sid,cid,x0,x1,section,*,z_reference=0.):
    """World y/z polygon -> canonical centred analytic prism."""
    section=list(section)
    area=sum(a[0]*b[1]-b[0]*a[1] for a,b in zip(section,section[1:]+section[:1]))
    if area<0:section.reverse()
    ys,zs=zip(*section);ym=(min(ys)+max(ys))/2;zm=(min(zs)+max(zs))/2
    frame=Frame(((x0+x1)/2,ym,zm+z_reference))
    return Solid(sid,cid,'prism',frame,(x1-x0,max(ys)-min(ys),max(zs)-min(zs)),
                 tuple((y-ym,z-zm) for y,z in section))


def build_drawing_bridge(cfg:DrawingBridgeConfig|None=None) -> BridgeGeometry:
    cfg=cfg or DrawingBridgeConfig();solids=[];surfaces=[];components=[]
    length=sum(cfg.spans_m);x0=-cfg.overhang_m;x1=length+cfg.overhang_m

    def component(cid,kind,parent=None,**extra):
        components.append(dict(component_id=cid,kind=kind,parent_id=parent,**extra))

    def prism(sid,cid,xa,xb,section):
        solids.append(_prism(sid,cid,xa,xb,[(y,z+cfg.crossfall*y) for y,z in section]))

    def layer(sid,cid,xa,xb,ya,yb,bottom,top):
        prism(sid,cid,xa,xb,((ya,bottom),(yb,bottom),(yb,top),(ya,top)))

    def face(sid,cid,xa,ya,za,ux,vx,width,height,categories,**kwargs):
        ux=unit(ux);vx=unit(vx)
        normal=(ux[1]*vx[2]-ux[2]*vx[1],ux[2]*vx[0]-ux[0]*vx[2],ux[0]*vx[1]-ux[1]*vx[0])
        surfaces.append(Surface(sid,cid,'plane',Frame((xa,ya,za),(ux,vx,normal)),width,height,categories,**kwargs))

    component('U01','assembled_four_box_continuous_unit',source='D1+D2')
    girder_ids=[]
    for gi,yg in enumerate(cfg.girder_centers_y):
        cid=f'G{gi+1}';girder_ids.append(cid)
        component(cid,'precast_box_girder_line','U01',center_y_m=yg,
                  spans=list(cfg.spans_m),inspection_role='girder',drawing='D2')
        flange_left=yg-(cfg.outer_girder_edge_offset_m if gi==0 else cfg.inner_flange_width_m/2)
        flange_right=yg+(cfg.outer_girder_edge_offset_m if gi==3 else cfg.inner_flange_width_m/2)
        for span in range(4):
            xa=cfg.axes_x[span]+(cfg.longitudinal_joint_m/2 if span else -cfg.overhang_m)
            xb=cfg.axes_x[span+1]-(cfg.longitudinal_joint_m/2 if span<3 else -cfg.overhang_m)
            piece=f'{cid}:span{span+1}'
            component(piece,'precast_girder_piece',cid,span_index=span+1)
            layer(piece+':top',piece,xa,xb,flange_left,flange_right,cfg.precast_top-cfg.midspan_top_thickness_m,cfg.precast_top)
            # Three longitudinal zones retain the specified 200/180 midspan and
            # 250/250 support web/bottom thicknesses; zone length is an assumption.
            ends=cfg.thickened_end_zone_m
            zones=[(xa,xa+ends,True),(xa+ends,xb-ends,False),(xb-ends,xb,True)]
            for zi,(a,b,support) in enumerate(zones):
                tb=cfg.support_bottom_thickness_m if support else cfg.midspan_bottom_thickness_m
                tw=cfg.support_web_thickness_m if support else cfg.midspan_web_thickness_m
                h=cfg.girder_depth_m-cfg.midspan_top_thickness_m
                slope=(cfg.box_outer_top_width_m-cfg.box_bottom_width_m)/2/h
                shift=tw*math.sqrt(1+slope*slope)
                width_at_slab=cfg.box_bottom_width_m/2+slope*tb
                # Sloping outer boundaries: no rectangular side protrusion.
                prism(piece+f':bottom{zi}',piece,a,b,
                    ((yg-cfg.box_bottom_width_m/2,cfg.girder_bottom),
                     (yg+cfg.box_bottom_width_m/2,cfg.girder_bottom),
                     (yg+width_at_slab,cfg.girder_bottom+tb),
                     (yg-width_at_slab,cfg.girder_bottom+tb)))
                for sign in (-1,1):
                    top=cfg.precast_top-cfg.midspan_top_thickness_m;bottom=cfg.girder_bottom+tb
                    inner_bottom=width_at_slab-shift;inner_top=cfg.box_outer_top_width_m/2-shift
                    if inner_bottom<=0:raise ValueError('web thickness removes cavity')
                    prism(piece+f':web{zi}_{sign}',piece,a,b,
                        ((yg+sign*width_at_slab,bottom),(yg+sign*cfg.box_outer_top_width_m/2,top),
                         (yg+sign*inner_top,top),(yg+sign*inner_bottom,bottom)))
        # Solid support diaphragms; the cavities remain open between supports.
        for support,x in enumerate(cfg.axes_x):
            cid_d=f'{cid}:diaphragm{support}'
            component(cid_d,'support_diaphragm',cid,source='D2; longitudinal extent assumed')
            prism(cid_d,cid_d,x-cfg.diaphragm_length_m/2,x+cfg.diaphragm_length_m/2,
                ((yg-cfg.box_bottom_width_m/2,cfg.girder_bottom),
                 (yg+cfg.box_bottom_width_m/2,cfg.girder_bottom),
                 (yg+cfg.box_outer_top_width_m/2,cfg.precast_top-cfg.midspan_top_thickness_m),
                 (yg-cfg.box_outer_top_width_m/2,cfg.precast_top-cfg.midspan_top_thickness_m)))
        for support,x in enumerate(cfg.axes_x[1:-1],1):
            layer(f'{cid}:longitudinal_joint{support}',cid,x-cfg.longitudinal_joint_m/2,x+cfg.longitudinal_joint_m/2,
                  flange_left,flange_right,cfg.precast_top-cfg.midspan_top_thickness_m,cfg.precast_top)
        # Soffit surface: metre coordinates on the sloped surface, outward -z.
        cy=yg+cfg.box_bottom_width_m/2;scale=math.sqrt(1+cfg.crossfall**2)
        face(cid+':soffit',cid,x0,cy,cfg.girder_bottom+cfg.crossfall*cy,
            (1.,0.,0.),(0.,-1.,-cfg.crossfall),x1-x0,cfg.box_bottom_width_m*scale,('crack','spall','rust'))
    # Longitudinal wet joints between adjacent flanges, not four fused boxes.
    for i in range(3):
        cid=f'WET_JOINT_{i+1}';component(cid,'transverse_wet_connection','U01',width_m=cfg.wet_joint_width_m)
        ya=cfg.girder_centers_y[i]+cfg.inner_flange_width_m/2
        yb=cfg.girder_centers_y[i+1]-cfg.inner_flange_width_m/2
        layer(cid,cid,x0,x1,ya,yb,cfg.precast_top-cfg.wet_joint_thickness_m,cfg.precast_top)
        for si,x in enumerate(cfg.axes_x):
            # End/cast support crossbeams shown in D2; depth/length proxy disclosed.
            layer(cid+f':support_crossbeam{si}',cid,x-cfg.diaphragm_length_m/2,x+cfg.diaphragm_length_m/2,
                  cfg.girder_centers_y[i]+cfg.box_bottom_width_m/2,
                  cfg.girder_centers_y[i+1]-cfg.box_bottom_width_m/2,
                  cfg.girder_bottom+.15,cfg.precast_top-cfg.wet_joint_thickness_m)
    component('TOPPING','cast_concrete_topping','U01',thickness_m=cfg.cast_topping_m)
    component('DECK','asphalt_pavement','U01',thickness_m=cfg.pavement_m)
    layer('TOPPING','TOPPING',x0,x1,-cfg.width_m/2,cfg.width_m/2,cfg.precast_top,cfg.deck_top_m)
    layer('DECK','DECK',x0,x1,-cfg.width_m/2,cfg.width_m/2,cfg.deck_top_m,cfg.deck_top_m+cfg.pavement_m)
    scale=math.sqrt(1+cfg.crossfall**2)
    face('DECK:top','DECK',x0,-cfg.width_m/2,cfg.deck_elevation(-cfg.width_m/2),
         (1.,0.,0.),(0.,1.,cfg.crossfall),x1-x0,cfg.width_m*scale,('pavement_crack',))
    for sign,label in ((-1,'L'),(1,'R')):
        cid='RAIL_'+label;component(cid,'barrier','U01',inspection_role='railing')
        ya,yb=sorted((sign*cfg.width_m/2,sign*(cfg.width_m/2-cfg.barrier_width_m)))
        layer(cid,cid,x0,x1,ya,yb,cfg.deck_top_m+cfg.pavement_m,cfg.deck_top_m+cfg.pavement_m+cfg.railing_height_m)
        inner=sign*(cfg.width_m/2-cfg.barrier_width_m)
        face(cid+':inner',cid,x0 if sign==1 else x1,inner,cfg.deck_elevation(inner),
             (float(sign),0.,0.),(0.,0.,1.),x1-x0,cfg.railing_height_m,('crack','spall','rust'))
    for si,x in enumerate(cfg.axes_x):
        support=f'P{si}' if si in (1,2,3) else f'A{si}'
        component(support,'pier' if si in (1,2,3) else 'abutment',source='D3' if si in (1,2,3) else 'geometric abutment proxy')
        cap=support+'_CAP';component(cap,'cap',support,source='D3')
        half=cfg.cap_width_m/2;a=cfg.cap_chamfer_width_m;h1=cfg.cap_chamfer_height_m
        prism(cap,cap,x-cfg.cap_length_m/2,x+cfg.cap_length_m/2,
            ((-half,cfg.cap_top),(half,cfg.cap_top),(half,cfg.column_top+h1),
             (half-a,cfg.column_top),(-half+a,cfg.column_top),(-half,cfg.column_top+h1)))
        for sign in (-1,1):
            ya,yb=sorted((sign*half,sign*(half-cfg.seismic_block_width_m)))
            layer(f'{support}:seismic_block{sign}',cap,x-cfg.cap_length_m/2,x+cfg.cap_length_m/2,
                  ya,yb,cfg.cap_top,cfg.cap_top+cfg.seismic_block_height_m)
        if si in (1,2,3):
            for j,sign in enumerate((-1,1),1):
                cid=f'{support}_C{j}';y=sign*cfg.column_y_m
                top=cfg.column_top+cfg.crossfall*y+abs(cfg.crossfall)*cfg.column_radius_m
                height=top-cfg.column_bottom_m
                component(cid,'column',support,inspection_role='column',support_id=support,source='D3')
                solids.append(Solid(cid,cid,'cylinder',Frame((x,y,(top+cfg.column_bottom_m)/2)),(cfg.column_radius_m,cfg.column_radius_m,height)))
                surfaces.append(Surface(cid+':shell',cid,'cylinder',Frame((x,y,cfg.column_bottom_m)),2*math.pi*cfg.column_radius_m,height,('crack','spall','rust'),cfg.column_radius_m))
                pid=cid+'_PILE';component(pid,'pile',cid,source='D3 diameter; assumed buried length')
                solids.append(Solid(pid,pid,'cylinder',Frame((x,y,cfg.column_bottom_m-cfg.pile_length_m/2)),(cfg.pile_radius_m,cfg.pile_radius_m,cfg.pile_length_m)))
            for ti,z in enumerate(cfg.tie_beam_levels_m):
                cid=f'{support}_TIE{ti+1}';component(cid,'column_tie_beam',support,source='D3 section; assumed elevations')
                solids.append(Solid(cid,cid,'box',Frame((x,0.,z)),(cfg.tie_beam_width_m,2*cfg.column_y_m,cfg.tie_beam_height_m)))
        else:
            # Cropped references do not define abutments; retain a disclosed
            # geometric wall under the cap, not a new claimed design drawing.
            solids.append(Solid(support,support,'box',Frame((x,0.,(cfg.column_top+cfg.ground_top_m)/2)),
                                (1.5,cfg.cap_width_m,cfg.column_top-cfg.ground_top_m)))
        for gi,y in enumerate(cfg.girder_centers_y):
            cid=f'{support}_B_G{gi+1}';ped=cid+'_PED'
            component(ped,'pedestal',support,source='position from D1/D3; proxy dimensions')
            component(cid,'generic_bearing',support,inspection_role='bearing',support_id=support,
                girder_id=f'G{gi+1}',position_m=[x,y,cfg.girder_bottom+cfg.crossfall*y-cfg.bearing_height_m/2],
                source='D1 longitudinal axes + D2/D3 transverse axes')
            layer(ped,ped,x-cfg.pedestal_length_m/2,x+cfg.pedestal_length_m/2,y-cfg.pedestal_width_m/2,y+cfg.pedestal_width_m/2,
                  cfg.cap_top,cfg.cap_top+cfg.pedestal_height_m)
            layer(cid,cid,x-cfg.bearing_length_m/2,x+cfg.bearing_length_m/2,y-cfg.bearing_width_m/2,y+cfg.bearing_width_m/2,
                  cfg.girder_bottom-cfg.bearing_height_m,cfg.girder_bottom)
            # Side faces in the x=constant plane; uv remains orthonormal metres.
            axis_u=(0.,-1./scale,-cfg.crossfall/scale);axis_v=(0.,-cfg.crossfall/scale,1./scale)
            for obj,w,l,z,h,cats,ref in (
                (ped,cfg.pedestal_width_m,cfg.pedestal_length_m,cfg.cap_top,cfg.pedestal_height_m,('reference',),None),
                (cid,cfg.bearing_width_m,cfg.bearing_length_m,cfg.girder_bottom-cfg.bearing_height_m,cfg.bearing_height_m,('bearing_anomaly',),ped+':front')):
                # An inscribed planar rectangle avoids claiming samples outside
                # the slanted proxy's real face near its edges.
                margin=abs(cfg.crossfall)*h+1e-4;inner_w=w-2*margin
                corner_y=y+inner_w/2;corner_z=z+cfg.crossfall*corner_y+.001
                face(obj+':front',obj,x-l/2,corner_y,corner_z,axis_u,axis_v,
                     inner_w*scale,(h-.003)/scale,cats,task_kind='known_asset',reference_surface=ref)
    source=('declared synthetic opaque soil envelope; not surveyed terrain or a geotechnical model'
            if cfg.geometry_revision in BURIED_GEOMETRY_REVISIONS else
            'declared synthetic ground datum; not a surveyed surface')
    component('GROUND','ground',source=source)
    solids.append(Solid('GROUND','GROUND','box',Frame((length/2,0.,(cfg.ground_top_m+cfg.ground_bottom_m)/2)),
                        (length+2*cfg.overhang_m+20.,cfg.width_m+20.,cfg.ground_thickness_m)))
    for i,xa,xb in ((0,x0-4.05,x0-.05),(4,x1+.05,x1+4.05)):
        cid=f'APPROACH_{i}';component(cid,'disconnected_level_approach')
        layer(cid,cid,xa,xb,-cfg.width_m/2,cfg.width_m/2,cfg.deck_top_m-.4,cfg.deck_top_m+cfg.pavement_m)
    return BridgeGeometry(cfg,tuple(solids),tuple(surfaces),tuple(components))


def reference_parameters(cfg:DrawingBridgeConfig) -> dict:
    return dict(prototype=cfg.prototype,geometry_revision=cfg.geometry_revision,
        position_rule=cfg.upper_tie_position_rule,units='m',bridge_width=cfg.width_m,girders=4,
        girder_centers_y=list(cfg.girder_centers_y),girder_spacing=cfg.girder_spacing_m,
        wet_joint_width=cfg.wet_joint_width_m,bearing_rows_x=list(cfg.axes_x),bearings=20,
        columns=6,column_centers_y=[-cfg.column_y_m,cfg.column_y_m],cap_length_transverse=cfg.cap_width_m,
        cap_width_longitudinal=cfg.cap_length_m,cap_height=cfg.cap_height_m,
        vertical_anchors=dict(ground_top_m=cfg.ground_top_m,ground_bottom_m=cfg.ground_bottom_m,
            ground_thickness_m=cfg.ground_thickness_m,pier_height_definition=cfg.pier_height_definition,
            pier_height_m=cfg.pier_height_m,upper_tie_top_clearance_m=cfg.upper_tie_top_clearance_m,
            position_rule=cfg.upper_tie_position_rule,
            upper_tie_center_derivation=('column_bottom_m + pier_height_m / 2'
                if cfg.geometry_revision==MIDPOINT_TIE_REVISION else
                'column_top_m - upper_tie_top_clearance_m - tie_beam_height_m / 2'
                if cfg.geometry_revision==BURIED_PILE_REVISION else 'explicit tie_beam_levels_m[1]'),
            upper_tie_lower_clearance_m=cfg.upper_tie_bottom_m-cfg.column_bottom_m,
            soil_depth_margin_m=cfg.soil_depth_margin_m,
            lower_tie_center_m=cfg.lower_tie_center_m,lower_tie_bottom_m=cfg.lower_tie_bottom_m,
            lower_tie_top_m=cfg.lower_tie_top_m,column_pile_interface_m=cfg.column_pile_interface_m,
            upper_tie_center_m=cfg.upper_tie_center_m,upper_tie_bottom_m=cfg.upper_tie_bottom_m,
            upper_tie_top_m=cfg.upper_tie_top_m,column_top_m=cfg.column_top,
            cap_top_m=cfg.cap_top,ground_to_cap_top_m=cfg.cap_top-cfg.ground_top_m,
            concrete_deck_top_m=cfg.deck_top_m,pavement_top_m=cfg.deck_elevation(0.),
            nominal_column_height_m=cfg.column_top-cfg.column_bottom_m,
            pile_bottom_m=cfg.column_bottom_m-cfg.pile_length_m,
            basis='declared_synthetic_geometry_not_surveyed_or_calibrated',
            interface_rule='ground_equals_lower_tie_top' if cfg.geometry_revision in BURIED_GEOMETRY_REVISIONS else
                           'lower_tie_top' if cfg.geometry_revision==GEOMETRY_REVISION else 'legacy_explicit_column_bottom'),
        dimension_sources=dict(D1='4x20 support axes; 4 bearing positions per axis; reactions unused',
            D2='four-box cross-section; 12.25/12.50/12.75 width variants; mm',
            D3='11.35m cap, 7.10m columns, 3.15m bearing spacing; cm; transition-pier detail'),
        interpretation='single 4x20 continuous unit: one permanent bearing row per support axis; D3 double-row transition detail is not duplicated at internal supports',
        assumptions=['vertical datum/column height','longitudinal diaphragm and thickened-zone lengths',
            'box upper/lower body widths where not fully dimensioned','bearing/pedestal proxy dimensions',
            'tie-beam elevations and buried pile length','abutment geometry'])
