"""Drawing-based geometry audit, replay examples and optional QA previews.

PNG/SVG previews are dimension/relationship checks, not publication figures or
Blender renders. The same analytic solids export their exact world meshes.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
from dataclasses import asdict

from forensics.sim.bridge_reference import DrawingBridgeConfig,build_drawing_bridge,reference_parameters
from forensics.sim.bridge_state_env import BridgeStateEnv,BridgeStateConfig
from forensics.sim.bridge_observation import ObservationConfig
from forensics.sim.bridge_geometry import Solid,Frame
from forensics.sim.bridge_damage import PrivateDefect
from forensics.scripts.bridge_state import run_episode,code_hash
from forensics.evidence.bridge_state_contract import write_json


def export_geometry(geometry):
    return dict(schema_version='blender_geometry_handoff.v2',prototype=geometry.config.prototype,
        length_unit='m',angle_unit='rad',coordinate_system='right handed; x along bridge, y transverse, z up',
        frame_axes_semantics='columns of local-to-world rotation',
        bridge_config=asdict(geometry.config),derived_parameters=reference_parameters(geometry.config),
        components=list(geometry.components),surfaces=[asdict(s) for s in geometry.surfaces],
        solids=[dict(**asdict(s),mesh=s.mesh()) for s in geometry.solids],
        mesh_note='world vertices/faces supplied for every solid; cylinders have 32 render segments; analytic collision unchanged')


def previews(geometry,out:Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon,Rectangle
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10})
    cfg=geometry.config
    colors={'G1':'#478fbb','G2':'#75b7d4','G3':'#69aa93','G4':'#a2c894'}
    def color(sid):
        if sid.startswith('G'):return colors[sid.split(':')[0]]
        if '_B_G' in sid:return '#d88c41' if '_PED' in sid else '#cc514b'
        if 'CAP' in sid or 'seismic_block' in sid:return '#b0a9a0'
        if 'TIE' in sid or '_C' in sid:return '#c2b6a7'
        if sid=='DECK':return '#484d54'
        if sid=='TOPPING':return '#929ca6'
        return '#b9bdc3'

    def section(ax,x,substructure=False):
        for s in geometry.solids:
            if s.component_id in {'GROUND','APPROACH_0','APPROACH_4','A0','A4'}:continue
            if not substructure and not (s.solid_id.startswith(('G','WET_JOINT','RAIL')) or s.solid_id in {'DECK','TOPPING'}):continue
            if s.kind=='cylinder':
                d=abs(x-s.frame.origin[0]);radius=s.size[0]
                if d>=radius:continue
                half=(radius*radius-d*d)**.5;y=s.frame.origin[1];z=s.frame.origin[2]
                points=[(y-half,z-s.size[2]/2),(y+half,z-s.size[2]/2),(y+half,z+s.size[2]/2),(y-half,z+s.size[2]/2)]
            else:
                if not s.frame.origin[0]-s.size[0]/2-1e-6<=x<=s.frame.origin[0]+s.size[0]/2+1e-6:continue
                mesh=s.mesh();n=len(mesh['vertices_world_m'])//2
                points=[p[1:] for p in mesh['vertices_world_m'][:n]]
            ax.add_patch(Polygon(points,closed=True,facecolor=color(s.solid_id),edgecolor='#343a40',lw=.5))
        ax.set_aspect('equal');ax.set_xlabel('y [m]');ax.set_ylabel('z [m]')
        ax.set_xlim(-7.1,7.1);ax.set_ylim(-.8,10.1) if substructure else ax.set_ylim(6.25,10.1)
        ax.grid(alpha=.2,zorder=-10)
        ax.annotate('',xy=(-cfg.width_m/2,9.75),xytext=(cfg.width_m/2,9.75),arrowprops={'arrowstyle':'<->','lw':1})
        ax.text(0,9.83,f'B = {cfg.width_m:.2f} m; 4 girders; spacing {cfg.girder_spacing_m:.2f} m',ha='center')

    fig,ax=plt.subplots(figsize=(13.8,4.8));section(ax,10)
    ax.set_title(f'Drawing prototype: midspan cross-section (x = 10 m), {cfg.crossfall*100:g}% crossfall',pad=28)
    for gi,y in enumerate(cfg.girder_centers_y):ax.text(y,6.37,f'G{gi+1}',ha='center',weight='bold')
    fig.tight_layout();fig.savefig(out/'01_cross_section.png',dpi=180);fig.savefig(out/'01_cross_section.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(12.6,9.6));section(ax,40,True)
    ax.set_title('P2 support section: cap, 4 bearings, twin columns and tie beams',pad=26)
    for y in cfg.girder_centers_y:ax.axvline(y,color='#a12f30',lw=.7,ls='--',alpha=.7)
    ax.text(0,4.1,'Column centres: 7.10 m\nCap: 11.35 m x 1.70 m x 1.40 m',ha='center',bbox={'facecolor':'white','alpha':.8,'edgecolor':'none'})
    ax.axhline(0,color='#5b7451',lw=1);fig.tight_layout();fig.savefig(out/'02_support_section.png',dpi=170);fig.savefig(out/'02_support_section.svg');plt.close(fig)
    fig,ax=plt.subplots(figsize=(14,4.6))
    ax.add_patch(Rectangle((-cfg.overhang_m,-cfg.width_m/2),sum(cfg.spans_m)+2*cfg.overhang_m,cfg.width_m,facecolor='#eef1f4',edgecolor='#465364'))
    for gi,y in enumerate(cfg.girder_centers_y):
        ax.plot([-cfg.overhang_m,sum(cfg.spans_m)+cfg.overhang_m],[y,y],color=colors[f'G{gi+1}'],lw=2,label=f'G{gi+1}')
    for x in cfg.axes_x:
        ax.axvline(x,color='#79848b',ls='--',lw=.8)
        ax.scatter([x]*4,cfg.girder_centers_y,marker='s',c='#cc514b',s=32,zorder=5)
        ax.text(x,-7.1,f'{x:g}',ha='center')
    for x in cfg.axes_x[1:-1]:
        ax.scatter([x,x],[-cfg.column_y_m,cfg.column_y_m],s=130,facecolors='none',edgecolors='#a47745',lw=1.3)
    ax.add_patch(Rectangle((38,-cfg.width_m/2),4,cfg.width_m,facecolor='#f4cc67',alpha=.22))
    ax.set(xlim=(-4,84),ylim=(-8.2,8.3),xlabel='x [m]',ylabel='y [m]',title='Bearing plan: 5 support axes x 4 girder lines = 20 permanent support positions')
    ax.legend(loc='upper center',ncol=4);ax.set_aspect('equal');fig.tight_layout();fig.savefig(out/'03_bearing_plan.png',dpi=190);fig.savefig(out/'03_bearing_plan.svg');plt.close(fig)


def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--previews',action='store_true');p.add_argument('--width',type=float,default=12.75)
    args=p.parse_args();out=args.out
    if out.exists():raise FileExistsError('preserve previous delivery; choose a new directory')
    out.mkdir(parents=True);cfg=DrawingBridgeConfig(width_m=args.width);geometry=build_drawing_bridge(cfg)
    write_json(out/'bridge_geometry.json',export_geometry(geometry));write_json(out/'parameters.json',reference_parameters(cfg))
    write_json(out/'environment_config.json',asdict(BridgeStateConfig(bridge=cfg)))
    if args.previews:
        (out/'previews').mkdir();previews(geometry,out/'previews')
    # New episodes are generated against the new geometry, never relabelled old tapes.
    specs=[('ground_core',('ground',),'empty_ground'),('p2_mixed',('ground','spatial'),'shared_crack'),
           ('spatial_core',('spatial',),'four_bearings'),('p2_mixed',('ground',),'inaccessible_bearings')]
    index=[]
    for i,(scope,agents,label) in enumerate(specs):
        base_cfg=BridgeStateConfig(bridge=cfg,agent_ids=agents,scope=scope,platform_profile='ideal',
            observation=ObservationConfig(ideal=True),max_actions=48,time_budget_s=800.)
        e=BridgeStateEnv(base_cfg)
        known=[r for r in e._task['regions'] if r['task_kind']=='known_asset']
        defects=[]
        for j,r in enumerate(known):
            s=geometry.surface(r['surface_id']);u,v=s.width/2,s.height/2
            defects.append(PrivateDefect(f'private_asset_{j}',s.surface_id,'bearing_anomaly',u,v,((u,v),),
                {'offset_m':(.0,.04,.01,-.03)[j],'gap_m':.015},('bearing_anomaly',),task_kind='known_asset'))
        if label=='shared_crack':
            u=cfg.axes_x[2]+cfg.overhang_m
            defects.append(PrivateDefect('private_crack','RAIL_R:inner','crack',u,.55,((u-.05,.55),(u,.55),(u+.05,.55)),
                {'width_m':.002,'length_m':.1},('crack',)))
        e._provided_defects=tuple(defects)
        candidates=[c for c in e._task['candidates'] if c['mode']=='measure']
        if label=='shared_crack':
            candidates=[next(c for c in candidates if c['component_id']=='RAIL_R' and c['agent_id']==a) for a in agents]
        elif label=='four_bearings':
            candidates=[next(c for c in candidates if c['component_id']==r['component_id']) for r in known]
        else:candidates=candidates[:6]
        actions=[dict(action_id=c['id'],agent_id=c['agent_id']) for c in candidates]
        eid=f'episode_{i:03d}';result=run_episode(e,200+i,eid,actions=actions,out=out/'episodes'/eid)
        world=[]
        for d in defects:
            s=geometry.surface(d.surface_id)
            world.append(dict(truth_id=d.truth_id,surface_id=d.surface_id,category=d.category,task_kind=d.task_kind,
                attributes=d.attributes,center_world_m=list(s.point(d.u_m,d.v_m)),support_world_m=[list(s.point(u,v)) for u,v in d.support_uv_m]))
        write_json(out/'episodes'/eid/'visualization_only.json',dict(access='renderer_and_human_only_not_policy_input',world_defects=world))
        index.append(dict(episode_id=eid,purpose=label,actions=len(actions),end_reason=result['end']['end_reason'],
            detected_asset_ids=[x['surface_id'] for x in result['end']['report']['assets']],
            hypotheses=len(result['end']['report']['targets']),source_hash=code_hash()))
    write_json(out/'episode_index.json',dict(access='renderer_and_human_only',episodes=index))
    print(json.dumps(dict(solids=len(geometry.solids),surfaces=len(geometry.surfaces),episodes=len(index),source_hash=code_hash()),ensure_ascii=False))


if __name__=='__main__':main()
