"""Engineering QA views of the current geometry and declared task.

These are geometry/scope checks, not paper figures, structural ratings or sensor
coverage results. Every coordinate and displayed dimension comes from the input
geometry/task. No private damage, hidden occluders or evaluation labels are used.
"""
from __future__ import annotations

import math
from pathlib import Path


def _hull(points):
    points=sorted(set(tuple(p) for p in points))
    if len(points)<3:
        return points
    def turn(a,b,c):
        return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    halves=[]
    for sequence in (points,list(reversed(points))):
        half=[]
        for p in sequence:
            while len(half)>1 and turn(half[-2],half[-1],p)<=1e-10:
                half.pop()
            half.append(p)
        halves.append(half[:-1])
    return halves[0]+halves[1]


def _section(solid,axis,value):
    """Intersect the supplied world mesh with a coordinate plane."""
    mesh=solid.mesh();vertices=mesh['vertices_world_m'];points=[]
    remaining=[i for i in range(3) if i!=axis]
    for face in mesh['faces']:
        for ia,ib in zip(face,face[1:]+face[:1]):
            a,b=vertices[ia],vertices[ib];da,db=a[axis]-value,b[axis]-value
            if abs(da)<1e-8:
                points.append(tuple(a[i] for i in remaining))
            if da*db<0:
                weight=da/(da-db)
                points.append(tuple(a[i]+weight*(b[i]-a[i]) for i in remaining))
    return _hull(points)


def _bounds(solid,axis):
    values=[p[axis] for p in solid.mesh()['vertices_world_m']]
    return min(values),max(values)


def previews(geometry,task:dict,out:Path):
    """Write four PNG/SVG pairs to a fresh preview destination.

    ``geometry`` is a BridgeGeometry; ``task`` is its public task dictionary,
    normally ``BridgeStateEnv(...)._task``. Existing named images are protected.
    Returns the written paths; importing this module creates no output.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Rectangle,Circle,Patch
    from matplotlib.lines import Line2D

    out=Path(out)
    names=('01_p2_elevations','02_bridge_task_plan','03_p2_c1_surface_scope',
           '04_above_ground_elevation')
    paths=[out/(name+suffix) for name in names for suffix in ('.png','.svg')]
    if any(p.exists() for p in paths):
        raise FileExistsError('preview images already exist; choose a fresh directory')
    cfg=geometry.config;surface=geometry.surface('P2_C1:shell')
    task_surface=next((s for s in task['surfaces'] if s['id']==surface.surface_id),None)
    if task_surface is None:
        raise ValueError('P2_C1 must belong to the supplied task')
    if (not math.isclose(task_surface['height_m'],surface.height,abs_tol=1e-8)
            or any(not math.isclose(a,b,abs_tol=1e-8)
                   for a,b in zip(task_surface['frame']['origin'],surface.frame.origin))):
        raise ValueError('geometry and task use different P2_C1 coordinates')
    out.mkdir(parents=True,exist_ok=True)
    solids={s.solid_id:s for s in geometry.solids}
    component_info={c['component_id']:c for c in geometry.components}
    colors=dict(column='#517e9c',pile='#a2adba',tie='#d2aa67',cap='#9b8b7a',
                bearing='#bb544c',superstructure='#dce3e8',scope='#237a66')
    def color(solid):
        sid=solid.solid_id
        if '_PILE' in sid:return colors['pile']
        if '_TIE' in sid:return colors['tie']
        if component_info.get(solid.component_id,{}).get('kind')=='column':return colors['column']
        if '_B_G' in sid:return colors['bearing']
        if 'CAP' in sid or 'seismic_block' in sid:return colors['cap']
        return colors['superstructure']
    def save(fig,index):
        fig.savefig(paths[index*2],dpi=180,facecolor='white')
        fig.savefig(paths[index*2+1],facecolor='white')
        plt.close(fig)
    notice='Synthetic elevations and geometric task scope; not an engineering damage rating or observed coverage.'
    revision=getattr(cfg,'geometry_revision','legacy / unversioned')

    with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                         'axes.titleweight':'bold','axes.spines.top':False,
                         'axes.spines.right':False,'svg.fonttype':'none'}):
        # 1. Two true coordinate-plane cuts and a separately spaced anchor table.
        c1=solids['P2_C1'];pile=solids['P2_C1_PILE'];lower=solids['P2_TIE1'];upper=solids['P2_TIE2']
        ground=_bounds(solids['GROUND'],2)[1]
        cz=_bounds(c1,2);pz=_bounds(pile,2);lz=_bounds(lower,2);uz=_bounds(upper,2)
        focus=c1.frame.origin[0];ycut=c1.frame.origin[1]
        top=max(_bounds(s,2)[1] for s in geometry.solids if s.solid_id.startswith('RAIL'))
        low=pz[0]-.65;high=top+.45
        fig=plt.figure(figsize=(16,10.2));grid=fig.add_gridspec(1,3,width_ratios=(1.18,.54,.88),wspace=.12)
        front=fig.add_subplot(grid[0,0]);side=fig.add_subplot(grid[0,1]);table=fig.add_subplot(grid[0,2]);table.axis('off')
        for ax,axis,value,shift in ((front,0,focus,0.),(side,1,ycut,focus)):
            ax.axhspan(low,ground,color='#edece5',zorder=-5)
            for solid in geometry.solids:
                if solid.solid_id=='GROUND':continue
                polygon=_section(solid,axis,value)
                if len(polygon)<3:continue
                ax.add_patch(Polygon([(a-shift,b) for a,b in polygon],closed=True,
                    facecolor=color(solid),edgecolor='#455360',linewidth=.6,zorder=2))
            ax.axhline(ground,color='#436e4e',linewidth=1.7,zorder=4)
            ax.set_ylim(low,high);ax.set_aspect('equal');ax.grid(alpha=.17,zorder=-10)
        front.set_xlim(-cfg.width_m/2-.7,cfg.width_m/2+.7)
        side.set_xlim(-cfg.cap_length_m/2-.65,cfg.cap_length_m/2+.65)
        front.set(xlabel='Transverse y [m]',ylabel='World elevation z [m]',title=f'CUTAWAY: P2 at x = {focus:g} m')
        side.set(xlabel='x - P2 axis [m]',title=f'CUTAWAY: C1\ny = {ycut:g} m')
        front.text(0.,pz[0]+.4,'UNDERGROUND\nPiles shown only in this cutaway',
                   ha='center',va='bottom',fontsize=9,color='#665943',
                   bbox=dict(facecolor='#edece5',edgecolor='none',pad=3))
        for cid in ('P2_C1','P2_C2'):
            member=solids[cid]
            front.text(member.frame.origin[1],pz[0]-.3,cid,ha='center',fontsize=9)
        table.text(0.,1.,'READ-BACK OF GEOMETRY',transform=table.transAxes,
                   fontsize=12,weight='bold',va='top',color='#24394b')
        rows=[('Ground datum',f'z = {ground:.2f} m'),
              ('Lower tie beam',f'z = [{lz[0]:.2f}, {lz[1]:.2f}] m\ncenter = {lower.frame.origin[2]:.2f} m'),
              ('Column / pile interface',f'z = {cz[0]:.2f} m\nlower tie top = {lz[1]:.2f} m'),
              ('Column clear height',f'{cz[1]-cz[0]:.2f} m; z = [{cz[0]:.2f}, {cz[1]:.2f}] m'),
              ('Pier including cap',f'{cfg.cap_top-cz[0]:.2f} m; cap top z = {cfg.cap_top:.2f} m'),
              ('Upper tie beam',f'z = [{uz[0]:.2f}, {uz[1]:.2f}] m\ncenter = {upper.frame.origin[2]:.2f} m'),
              ('Piles',f'z = [{pz[0]:.2f}, {pz[1]:.2f}] m\nlength = {pz[1]-pz[0]:.2f} m'),
              ('Below-ground portions',f'lower tie: {max(0.,min(ground,lz[1])-lz[0]):.2f} m\npile: {max(0.,min(ground,pz[1])-pz[0]):.2f} m')]
        for i,(label,body) in enumerate(rows):
            y=.93-i*.112
            table.text(0.,y,label,transform=table.transAxes,fontsize=10.5,weight='bold',va='top')
            table.text(0.,y-.029,body,transform=table.transAxes,fontsize=10.5,va='top',linespacing=1.5,color='#435263')
        fig.suptitle('CUTAWAY geometry check | P2 column, tie beams and buried piles',x=.055,ha='left',fontsize=17,weight='bold')
        handles=[Patch(facecolor=colors[k],edgecolor='#455360',label=label) for k,label in
                 (('column','Columns'),('pile','Piles'),('tie','Tie beams'),('bearing','Bearings / pedestals'))]
        fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.05,.035),ncol=4,frameon=False)
        fig.text(.055,.02,notice,fontsize=9,color='#526171')
        fig.text(.055,.947,f'Revision: {revision} | Soil is sectioned here to reveal underground geometry.',fontsize=10,color='#526171')
        fig.subplots_adjust(left=.055,right=.97,top=.9,bottom=.105)
        save(fig,0)

        # 2. The complete bridge footprint with the actual declared task subset.
        fig,ax=plt.subplots(figsize=(16,5.9))
        deck=solids['DECK'];footprint=_hull([(p[0],p[1]) for p in deck.mesh()['vertices_world_m']])
        ax.add_patch(Polygon(footprint,closed=True,facecolor='#f0f3f5',edgecolor='#8895a0',lw=.8))
        task_ids={r['component_id'] for r in task['regions']}
        columns=[c for c in geometry.components if c.get('inspection_role')=='column']
        bearings=[c for c in geometry.components if c.get('inspection_role')=='bearing']
        for component in columns:
            solid=solids[component['component_id']]
            ax.add_patch(Circle(solid.frame.origin[:2],solid.size[0],
                facecolor=colors['column'] if component['component_id'] in task_ids else 'white',
                edgecolor=colors['column'],lw=1.1,zorder=5))
        for component in bearings:
            solid=solids[component['component_id']];xx,yy=solid.frame.origin[:2]
            exact=_hull([(p[0],p[1]) for p in solid.mesh()['vertices_world_m']])
            ax.add_patch(Polygon(exact,closed=True,facecolor=colors['bearing'],edgecolor='none',alpha=.4,zorder=3))
            ax.scatter([xx],[yy],s=26,marker='s',c=colors['bearing'] if component['component_id'] in task_ids else 'white',
                       edgecolors=colors['bearing'],linewidths=.9,zorder=6)
        rails=[s for s in geometry.surfaces if s.component_id.startswith('RAIL')]
        for rail in rails:
            p,q=rail.point(0.,0.),rail.point(rail.width,0.)
            ax.plot([p[0],q[0]],[p[1],q[1]],color='#aab5bc',lw=1.1,zorder=3)
            for region in task['regions']:
                if region['surface_id']!=rail.surface_id:continue
                u0,u1,v0,_=region['bounds_uv_m'];a,b=rail.point(u0,v0),rail.point(u1,v0)
                ax.plot([a[0],b[0]],[a[1],b[1]],color=colors['scope'],lw=3.2,zorder=4,solid_capstyle='butt')
        left,right=_bounds(deck,0);half=max(abs(p[1]) for p in footprint)
        for index,x in enumerate(cfg.axes_x):
            support=f'P{index}' if index in range(1,len(cfg.axes_x)-1) else f'A{index}'
            ax.axvline(x,color='#94a0ac',lw=.7,ls='--',alpha=.65,zorder=1)
            ax.text(x,half+1.35,f'{support}\nx={x:g} m',ha='center',va='bottom',fontsize=9)
        covered_columns=sum(c['component_id'] in task_ids for c in columns)
        covered_bearings=sum(c['component_id'] in task_ids for c in bearings)
        rail_summary=[]
        for rail in rails:
            regions=[r for r in task['regions'] if r['surface_id']==rail.surface_id]
            # Partitions are disjoint in the public task; display declared length.
            length=sum(r['bounds_uv_m'][1]-r['bounds_uv_m'][0] for r in regions)
            rail_summary.append(f'{rail.component_id}: {length:.1f}/{rail.width:.1f} m')
        legend=[Line2D([],[],color=colors['scope'],lw=3,label='Declared railing extent'),
                Line2D([],[],marker='o',linestyle='none',markerfacecolor=colors['column'],markeredgecolor=colors['column'],label='Task column'),
                Line2D([],[],marker='s',linestyle='none',color=colors['bearing'],label='Task bearing (marker enlarged)')]
        ax.legend(handles=legend,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=3,frameon=False)
        ax.set(xlim=(left-3.,right+3.),ylim=(-half-1.8,half+3.1),xlabel='Along-bridge x [m]',ylabel='Transverse y [m]')
        ax.set_aspect('equal');ax.grid(alpha=.13)
        title='Whole-bridge declared task' if task['scope']=='whole_bridge' else f'Declared task: {task["scope"]}'
        fig.suptitle(title,x=.055,ha='left',fontsize=17,weight='bold')
        fig.text(.055,.9,f'Columns {covered_columns}/{len(columns)} | Bearings {covered_bearings}/{len(bearings)} | '+ ' | '.join(rail_summary),fontsize=11,color='#435263')
        fig.text(.055,.035,notice,fontsize=9,color='#526171')
        fig.text(.055,.066,'Filled markers and green lines show obligations, not completed inspection. No P2-only highlight is applied.',fontsize=9,color='#526171')
        fig.subplots_adjust(left=.055,right=.98,top=.81,bottom=.25)
        save(fig,1)

        # 3. Disjoint accounting regions and overlapping planning-only bands.
        regions=[r for r in task['regions'] if r['surface_id']==surface.surface_id]
        zones=[z for z in task.get('priority_zones',[]) if z['surface_id']==surface.surface_id]
        fig=plt.figure(figsize=(12,7.5));grid=fig.add_gridspec(1,2,width_ratios=(1.1,.9),wspace=.3)
        ax=fig.add_subplot(grid[0,0]);info=fig.add_subplot(grid[0,1]);info.axis('off')
        ax.add_patch(Rectangle((0.,0.),surface.width,surface.height,facecolor='#eef4f8',edgecolor='#24394b',lw=1.5))
        zone_colors={'bottom':'#dbb75f','top':'#82b7a6','upper_tie_connection':'#ba9dc7'}
        for zone in zones:
            u0,u1,v0,v1=zone['bounds_uv_m']
            ax.add_patch(Rectangle((u0,v0),u1-u0,v1-v0,facecolor=zone_colors.get(zone['kind'],'#bcbcbc'),alpha=.35,edgecolor='none'))
        for region in regions:
            u0,u1,v0,v1=region['bounds_uv_m']
            ax.add_patch(Rectangle((u0,v0),u1-u0,v1-v0,fill=False,edgecolor='#4b6273',lw=.8))
            if v1-v0>.2:
                ax.text((u0+u1)/2,(v0+v1)/2,region['id'].rsplit(':',1)[-1],ha='center',va='center',fontsize=8,color='#334a5d')
        ax.set(xlim=(0.,surface.width),ylim=(0.,surface.height),xlabel='Circumferential arc length u [m]',ylabel='Height v above column bottom [m]')
        ax.set_aspect('equal');ax.set_xticks([i*surface.width/4 for i in range(5)])
        ax.set_xticklabels([f'{i*surface.width/4:.3f}' for i in range(5)])
        right_axis=ax.secondary_yaxis('right',functions=(lambda v:v+surface.frame.origin[2],lambda z:z-surface.frame.origin[2]))
        right_axis.set_ylabel('World z [m]');right_axis.tick_params(labelsize=9)
        info.text(0.,1.,'RANGE AND ACCOUNTING',va='top',weight='bold',fontsize=12)
        area=sum(r['area_m2'] for r in regions)
        items=[f'Component: {surface.component_id}',f'Radius: {surface.radius:.2f} m',
               f'Column height: {surface.height:.2f} m',f'Circumference: {surface.width:.3f} m',
               f'Regions: {len(regions)}; declared area: {area:.3f} m²',
               f'Full cylindrical shell: {surface.width*surface.height:.3f} m²',
               'u = 0 and u = circumference share one seam.',
               'Increasing u: +x toward +y; v increases upward.']
        info.text(0.,.93,'\n'.join(items),va='top',fontsize=10.2,linespacing=1.8,color='#435263')
        info.text(0.,.47,'SYNTHETIC PLANNING PRIORITIES',va='top',weight='bold',fontsize=11)
        for index,zone in enumerate(zones):
            z0,z1=zone['bounds_z_m'];yy=.405-index*.082
            info.add_patch(Rectangle((0.,yy-.02),.045,.035,transform=info.transAxes,
                facecolor=zone_colors.get(zone['kind'],'#bcbcbc'),alpha=.7,edgecolor='none'))
            info.text(.065,yy+.008,f'{zone["kind"].replace("_"," ")}\nz = [{z0:.2f}, {z1:.2f}] m',
                      transform=info.transAxes,va='top',fontsize=10,color='#435263')
        info.text(0.,.09,'Bands may overlap; no area is counted twice.\nPriorities do not remove ordinary regions.\nThey are not calibrated damage probabilities.',
                  va='top',fontsize=9.5,linespacing=1.5,color='#526171')
        fig.suptitle('P2_C1 | Full cylindrical scope and task partitions',x=.055,ha='left',fontsize=16,weight='bold')
        fig.text(.055,.024,notice,fontsize=9,color='#526171')
        fig.subplots_adjust(left=.08,right=.97,top=.88,bottom=.13)
        save(fig,2)

        # 4. Ordinary above-ground support elevation. All structural solids,
        # including piles, are projected first. The opaque physical soil then
        # occludes the underground part; no geometry or task data are removed.
        fig=plt.figure(figsize=(15.5,9.0))
        grid=fig.add_gridspec(1,2,width_ratios=(1.7,1.),wspace=.13)
        ax=fig.add_subplot(grid[0,0]);info=fig.add_subplot(grid[0,1]);info.axis('off')
        view_left=-cfg.width_m/2-2.35;view_right=cfg.width_m/2+2.35
        view_low=ground-1.1;view_high=top+.55
        for solid in geometry.solids:
            if solid.solid_id=='GROUND':continue
            xa,xb=_bounds(solid,0)
            if not xa<=focus<=xb:continue
            polygon=_hull([(p[1],p[2]) for p in solid.mesh()['vertices_world_m']])
            ax.add_patch(Polygon(polygon,closed=True,facecolor=color(solid),
                                 edgecolor='#455360',linewidth=.65,zorder=2))
        soil_polygon=_section(solids['GROUND'],0,focus)
        ax.add_patch(Polygon(soil_polygon,closed=True,facecolor='#d8ceba',
                             edgecolor='none',alpha=1.,zorder=10))
        ax.axhline(ground,color='#436e4e',linewidth=1.8,zorder=11)
        ax.text(0.,ground-.48,'OPAQUE SOIL — buried piles are not visible',
                color='#574e40',ha='center',va='center',fontsize=10,zorder=12)
        clear_height=cz[1]-cz[0];including_cap=cfg.cap_top-cz[0]
        for x,z_top,text in ((-cfg.width_m/2-1.,cz[1],f'Clear column = {clear_height:g} m'),
                             (cfg.width_m/2+1.,cfg.cap_top,f'Including cap = {including_cap:g} m')):
            ax.annotate('',xy=(x,z_top),xytext=(x,cz[0]),
                arrowprops=dict(arrowstyle='<->',color='#334a5d',lw=1.),zorder=15)
            side=-1 if x<0 else 1
            ax.text(x+.25*side,(z_top+cz[0])/2,text,rotation=90,ha='center',va='center',
                    fontsize=10,color='#334a5d',zorder=15)
        ax.set(xlim=(view_left,view_right),ylim=(view_low,view_high),
            xlabel='Transverse y [m]',ylabel='World elevation z [m]')
        ax.set_aspect('equal');ax.grid(alpha=.13,zorder=-10)
        info.text(0.,.97,'ABOVE-GROUND APPEARANCE',va='top',fontsize=12,weight='bold',color='#24394b')
        info_rows=[('Column clear height',f'{clear_height:.2f} m'),
                   ('Pier including cap',f'{including_cap:.2f} m'),
                   ('Ground / column bottom / pile top',f'z = {ground:.2f} / {cz[0]:.2f} / {pz[1]:.2f} m'),
                   ('Column top / cap top',f'z = {cz[1]:.2f} / {cfg.cap_top:.2f} m'),
                   ('Upper tie / gap to cap underside',
                    f'z = [{uz[0]:.2f}, {uz[1]:.2f}] m; gap = {cz[1]-uz[1]:.2f} m'),
                   ('Concrete deck / pavement top',f'z = {cfg.deck_top_m:.2f} / {cfg.deck_elevation(0.):.2f} m')]
        for i,(label,value) in enumerate(info_rows):
            y=.88-i*.113
            info.text(0.,y,label,va='top',fontsize=10.5,weight='bold')
            info.text(0.,y-.034,value,va='top',fontsize=10.5,color='#435263')
        info.text(0.,.16,'Ordinary elevation: soil is opaque.\nUnderground solids remain in the physical model.\nUse view 01 to inspect the cutaway geometry.',
                  va='top',fontsize=10,linespacing=1.6,color='#526171')
        fig.suptitle('Above-ground P2 elevation | Ground masks the buried foundation',
                     x=.055,ha='left',fontsize=17,weight='bold')
        fig.text(.055,.931,f'Revision: {revision} | Orthographic support projection; no underground transparency.',
                 fontsize=10,color='#526171')
        fig.text(.055,.035,notice,fontsize=9,color='#526171')
        fig.subplots_adjust(left=.065,right=.98,top=.87,bottom=.12)
        save(fig,3)
    return paths
