"""S01-S18 controlled functional fixtures. Names/conditions stay runner-private."""
from __future__ import annotations

from dataclasses import replace
from forensics.sim.bridge_state_env import BridgeStateEnv,BridgeStateConfig
from forensics.sim.bridge_geometry import build_bridge,Frame,Solid,BridgeConfig
from forensics.sim.bridge_damage import PrivateDefect,make_prior,generate_damage,latent_risks
from forensics.sim.bridge_observation import ObservationConfig
from forensics.sim.bridge_agents import platforms

SCENARIOS={
 'S01':'zero instances with qualified observations', 'S02':'one extended crack',
 'S03':'same crack across viewpoints', 'S04':'two nearby cracks',
 'S05':'spall with exposed rebar as one instance', 'S06':'bearing visible, reference occluded',
 'S07':'cap occlusion and alternate viewpoint', 'S08':'distance and measurement mode',
 'S09':'ground-only task retains inaccessible pier regions', 'S10':'two-platform overlap and separate cost',
 'S11':'hidden edge blocking discovered during execution', 'S12':'arrival followed by failed capture',
 'S13':'low prior with a real crack', 'S14':'high prior without surface damage',
 'S15':'all observations insufficient', 'S16':'budget ends before acquisition',
 'S17':'persistent false cues and shared error', 'S18':'nearby disconnected bridge layers',
}


def railing_defect(name='private',*,u=40.6,v=.55,category='crack'):
    attrs={'width_m':.002,'length_m':.1} if category=='crack' else {'area_m2':.02,'depth_m':.01,'exposed_rebar':1.}
    support=((u-.05,v),(u,v),(u+.05,v))
    return PrivateDefect(name,'RAIL_R:inner',category,u,v,support,attrs,
        (category,'exposed_rebar') if category=='spall' else (category,))


def fixed_scenario(sid:str):
    if sid not in SCENARIOS:raise ValueError('unknown functional scenario')
    config=BridgeStateConfig(bridge=BridgeConfig(),agent_ids=('ground',),platform_profile='ideal',scope='ground_core',
        max_actions=48,time_budget_s=500.,observation=ObservationConfig(ideal=True))
    defects=();occluders=();overrides=None;prior_mode='uniform'
    if sid in {'S02','S03','S08','S13'}:defects=(railing_defect(),)
    if sid=='S04':defects=(railing_defect('private1',u=40.55),railing_defect('private2',u=40.67))
    if sid=='S05':defects=(railing_defect(category='spall'),)
    if sid in {'S06','S07','S09','S10'}:
        config=replace(config,scope='p2_mixed',agent_ids=('ground',) if sid=='S09' else ('ground','spatial'))
        # Known bearings always have a state, including healthy bearings.
        geo=build_bridge(config.bridge)
        defects=tuple(PrivateDefect('private_'+s.surface_id,s.surface_id,'bearing_anomaly',s.width/2,s.height/2,
            ((s.width/2,s.height/2),),{'offset_m':.04,'gap_m':.015},('bearing_anomaly',),task_kind='known_asset')
            for s in geo.surfaces if s.component_id in {'P2_B_L','P2_B_R'})
        if sid=='S10':defects=(*defects,railing_defect())
    if sid=='S06':
        occluders=(Solid('private_ref_block','private_obstacle','box',Frame((39.48,-2.5,6.20)),(.05,1.,.22)),)
    if sid=='S12':overrides=(replace(platforms(('ground',),'ideal')[0],acquisition_failure=1.),)
    if sid=='S15':config=replace(config,observation=ObservationConfig(quality_scale=0.))
    if sid=='S16':config=replace(config,time_budget_s=.01)
    if sid=='S17':config=replace(config,observation=ObservationConfig(persistent_clutter=1.,transient_false_positive=0.,confusion=0.,difficult_region_probability=0.))
    env=BridgeStateEnv(config,defects=defects,occluders=occluders,agent_overrides=overrides)
    if sid=='S11':
        c=next(c for c in env._task['candidates'] if env._graphs[c['agent_id']].shortest_path(env._graphs[c['agent_id']].start,c['node_id']))
        path=env._graphs[c['agent_id']].shortest_path(env._graphs[c['agent_id']].start,c['node_id'])
        env._hidden_blocked={path[min(1,len(path)-1)].edge_id}
    candidates=env._task['candidates']
    selected=[c for c in candidates if c['mode']=='measure']
    if sid in {'S03','S17'}:
        candidates_region=[c for c in selected if c['region_id']=='RAIL_R:inner:r00']
        selected=(candidates_region[:2] if sid=='S03' else candidates_region[:1]*3)
    if sid=='S06':selected=[c for c in selected if c['component_id']=='P2_B_L']
    if sid=='S07':selected=[c for c in selected if c['component_id']=='P2_B_R']
    if sid=='S08':selected=sorted(selected,key=lambda c:-c['nominal_distance_m'])
    if sid=='S10':
        selected=[next(c for c in selected if c['agent_id']==aid and c['component_id']=='RAIL_R') for aid in ('ground','spatial')]
    if sid=='S11':selected=[c]
    if sid in {'S12','S16'}:selected=selected[:1]
    if sid=='S18':selected=[]
    overrides_prior=None
    if sid in {'S13','S14'}:
        p=.02 if sid=='S13' else .98
        overrides_prior=make_prior(10,{'RAIL_R':p},'uniform')
        from forensics.sim.bridge_damage import count_distribution
        entry=overrides_prior['entries'][0];dist=count_distribution(p)
        entry.update(p_anomaly=p,count_probabilities=list(dist),count_given_positive=[x/p for x in dist[1:]])
    return env,[dict(type='inspect',action_id=c['id'],agent_id=c['agent_id']) for c in selected],dict(prior_mode=prior_mode,prior_override=overrides_prior)
