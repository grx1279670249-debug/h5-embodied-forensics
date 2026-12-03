"""Reproducible fixed counterexamples; not a sampled effectiveness benchmark."""
import argparse
from dataclasses import replace
from pathlib import Path

from forensics.sim.buckling_env import BucklingEnv, BucklingConfig
from forensics.sim.buckling_world import WorldConfig
from forensics.scripts.buckling import run_episode
from forensics.evidence.bridge_state_contract import write_json
from forensics.evaluation.buckling_eval import aggregate


def deliver(out):
    out=Path(out)
    if out.exists(): raise FileExistsError('refuse overwrite: '+str(out))
    cfg=BucklingConfig(samples_per_axis=2,max_actions=8,time_budget_s=240.,
        navigation_failure_per_m=0.,acquisition_failure=0.,
        world=WorldConfig(visual_sensitivity=1.,visual_false_positive=0.,
                          source_degraded_probability=0.,ultrasound_sensitivity=1.,ultrasound_false_positive=0.))
    env=BucklingEnv(cfg)
    visual=next(a for a in env._task['actions'] if a['modality']=='visual' and a['nominal_target_visible'])
    ultrasound=next(a for a in env._task['actions'] if a['modality']=='ultrasound'
                    and a['nominal_contact_available'] and a['method']=='current_local_anomaly')
    high=next(a for a in env._task['actions'] if a['modality']=='ultrasound' and not a['nominal_contact_available'])
    relative=next(a for a in env._task['actions'] if a['modality']=='ultrasound'
                  and a['nominal_contact_available'] and a['method']=='relative_change')
    cases=[
        ('visible_buckling',dict(buckled=True),[visual], 'first_cue',{},'informative'),
        ('exposure_without_buckling',{},[visual], 'visual_sequence',{},'informative'),
        ('concealed_buckling',dict(buckled=True,exposed=False),[visual], 'first_cue',{},'informative'),
        ('persistent_false_cue',dict(persistent_mimic=True),[visual], 'first_cue',{},'informative'),
        ('repeated_correlated_cues',dict(persistent_mimic=True),[visual]*3, 'visual_sequence',{},'informative'),
        ('internal_damage_without_buckling',dict(internal_damage=True),[ultrasound], 'visual_sequence',{},'informative'),
        ('concealed_buckling_without_internal_signal',dict(buckled=True,exposed=False),[ultrasound], 'visual_sequence',{},'informative'),
        ('contact_unavailable',{},[high], 'visual_sequence',{},'informative'),
        ('baseline_unavailable',{},[relative], 'visual_sequence',{},'informative'),
        ('poor_contact_quality',dict(contact_ok=False),[ultrasound], 'visual_sequence',{},'informative'),
        ('capture_failure',dict(buckled=True),[visual], 'visual_sequence',{'acquisition_failure':1.},'informative'),
        ('budget_before_acquisition',dict(buckled=True),[visual], 'first_cue',{'time_budget_s':.1},'informative'),
        ('miscalibrated_prior',dict(buckled=True),[visual], 'first_cue',{},'miscalibrated'),
        ('ordinary_stochastic_world',None,[visual]*3+[ultrasound], 'visual_sequence',{},'informative'),
    ]
    out.mkdir(parents=True); manifest=[]; metrics=[]
    for index,(name,changes,actions,policy,config_changes,prior) in enumerate(cases):
        current=env if not config_changes else BucklingEnv(replace(cfg,**config_changes))
        if name=='ordinary_stochastic_world': current=BucklingEnv(BucklingConfig(samples_per_axis=2,max_actions=8,time_budget_s=240.))
        values=dict(buckled=False,exposed=True,internal_damage=False,persistent_mimic=False,contact_ok=True)
        if changes is not None: values.update(changes)
        overrides=None if changes is None else {pid:dict(values) for pid in current._patches}
        eid=f'episode_{index:03d}'
        result=run_episode(current,31000+index,eid,policy=policy,actions=[{'action_id':a['id']} for a in actions],
            reset_kwargs=dict(cell_overrides=overrides,prior_mode=prior),out=out/eid)
        metrics.append(result['metrics'])
        manifest.append(dict(public_id=eid,scenario=name,seed=31000+index,forced_fixture=changes is not None))
    write_json(out/'private_manifest.json',manifest)
    summary=aggregate(metrics)
    summary['sampling']='purpose-built functional fixtures; ratios are not performance estimates'
    write_json(out/'aggregate.json',summary)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--out',required=True)
    print(deliver(parser.parse_args().out))
