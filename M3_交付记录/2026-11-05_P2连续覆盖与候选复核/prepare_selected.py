"""Freeze the public-only option and derive its executable reference budget."""
from dataclasses import asdict
from pathlib import Path
import argparse,hashlib,importlib.util,json,math,shutil,sys,time
from forensics.sim.h5_inventory_geometry_v2 import InventoryGeometryV2,InventoryGeometryV2Config
from forensics.sim.h5_inventory_world_v2 import MixedWorldConfig,public_observation_contract
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[1]
def read(path):return json.loads(path.read_text())
def save(path,value):
    with path.open('x') as f:json.dump(value,f,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False);f.write('\n')
def satisfies(path,q):
    report=read(path);rows=[]
    for cid,column in report['columns'].items():
        for name,grid in column['grids'].items():
            visible=grid['visibility']['at_least_1']['area_fraction']
            x=grid['threshold_sensitivity'][format(q,'.2f')]['quality_only']['distinct_pose_coverage']
            one=x['at_least_1']['area_fraction']/visible;three=x['at_least_3']['area_fraction']/visible
            rows.append(dict(component_id=cid,grid=name,single_of_visible=one,three_of_visible=three,meets=one>=.95 and three>=.90))
    return all(r['meets'] for r in rows),rows
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args();started=time.process_time()
    assert not a.output.exists();rule=read(HERE/'公开候选方案比较规则.json')
    assert rule['observation_min_quality_candidates']==[.8,.75] and rule['private_worlds_generated_before_rule']==0
    options={};selected=None
    for q,label in ((.8,'q80'),(.75,'q75')):
        ok,rows=satisfies(HERE/('public_candidate_'+label+'_v1')/'coverage_audit.json',q);options[label]=dict(meets=ok,grids=rows)
        if ok and selected is None:selected=q
    assert selected==.75,'new public decision needs a versioned explanation before any world draw'
    held=read(HERE/'public_holdout_v1.json')
    assert held['historical_private_positions_read'] is False and held['candidate_placement_or_ranking_changed'] is False
    for column in held['columns'].values():
        coverage=column['options']['candidate_q75']['operative_coverage']
        assert coverage['1']['within_catalog_visible']['area_fraction']>=.95
        assert coverage['3']['within_catalog_visible']['area_fraction']>=.90
    gc=InventoryGeometryV2Config(.2,.75,False,800,3);wc=MixedWorldConfig(inventory_quality_min=.75)
    g=InventoryGeometryV2(gc);catalog=g.public_catalog();frozen=read(HERE/'public_candidate_q75_v1/catalog.json')
    assert catalog==frozen,'reconstructed selected geometry differs'
    module_path=ROOT/'M3_交付记录/2026-11-04_P2三轨混合任务/public_prepare.py'
    spec=importlib.util.spec_from_file_location('frozen_public_reference_route',module_path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    reference=module.reference_plan(g)
    budget_s=math.ceil(1.5*reference['reference_cost_s'])
    budget=dict(time_budget_s=float(budget_s),max_actions=math.ceil(budget_s/2.8)+1)
    a.output.mkdir(parents=True)
    save(a.output/'catalog.json',catalog)
    save(a.output/'selection.json',dict(schema_version='h5.continuous_inventory_selection.v1',geometry_config=asdict(gc),world_config=asdict(wc),
        catalog_sha256=catalog['catalog_sha256'],selection_basis='predeclared public coverage/redundancy rule and unused public holdout grid',
        candidates_compared=options,private_worlds_sampled_before_selection=0,old_severe_quality_min=.8,old_bearing_quality_min=.6,
        detector_assumption='the relatively reliable synthetic observer is explicitly extended to q>=.75; this is a new channel assumption, not measured calibration',
        observed_detection_probability_claim=False,engineering_quality_threshold=False))
    save(a.output/'observation_contract.json',public_observation_contract(wc))
    save(a.output/'route_budget.json',dict(schema_version='h5.continuous_inventory_route_budget.v1',budget=budget,
        derivation='ceil(1.5 * public nominal reference-route cost), allowing a declared supplementary-observation margin',
        factor=1.5,reference_plan=reference,reference_planner_sha256=hashlib.sha256(module_path.read_bytes()).hexdigest(),
        budget_is_not_guaranteed_completeness_or_field_duration=True,new_worlds_sampled=0,new_observations=0))
    save(a.output/'public_input_evidence.json',dict(public_holdout=held,public_comparison_rule=rule,
        input_sha256={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in
            (HERE/'public_surface_audit_v1.json',HERE/'public_holdout_v1.json',HERE/'公开候选方案比较规则.json',module_path)}))
    save(a.output/'preparation.json',dict(status='PASS',cpu_s=time.process_time()-started,worlds_generated=0,observations_generated=0,
        selected_quality_min=.75,inventory_actions_per_column={cid:len(g.tasks['inventory:'+cid]['action_ids']) for cid in ('P2_C1','P2_C2')},
        public_reference_cost_s=reference['reference_cost_s'],budget=budget))
    print(json.dumps(dict(status='PASS',cpu_s=time.process_time()-started,reference_cost_s=reference['reference_cost_s'],budget=budget)),flush=True)
if __name__=='__main__':main()
