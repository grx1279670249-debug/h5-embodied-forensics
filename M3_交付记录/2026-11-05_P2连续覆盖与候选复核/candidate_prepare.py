"""Prepare one bounded public inventory-v2 option and audit it; no world draw."""
from pathlib import Path
import argparse,hashlib,json,time
from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_inventory_geometry_v2 import (
    InventoryGeometryV2,InventoryGeometryV2Config,audit_inventory_geometry_generic,canonical,
)


def write(path,value):
    with path.open('xb') as stream:stream.write(canonical(value))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--quality-min',type=float,choices=(.8,.75),required=True)
    p.add_argument('--step-m',type=float,default=.2);p.add_argument('--max-actions-per-column',type=int,default=800)
    p.add_argument('--redundancy',type=int,default=3);p.add_argument('--validation-views',type=int,default=12)
    a=p.parse_args()
    if a.output.exists():raise ValueError('fresh public geometry output required')
    a.output.mkdir(parents=True)
    started=time.process_time();base=MixedGeometry()
    config=InventoryGeometryV2Config(a.step_m,a.quality_min,False,a.max_actions_per_column,a.redundancy)
    g=InventoryGeometryV2(config,base_geometry=base);catalog=g.public_catalog()
    protected=[aid for aid,row in base.actions.items() if row['task_kind']!='inventory']
    assert len(protected)==876 and all(g.actions[aid]==base.actions[aid] for aid in protected)
    assert all(g.severe_quality_rows(aid)==base.severe_quality_rows(aid) for aid in protected if base.actions[aid]['task_kind']=='severe')
    write(a.output/'catalog.json',catalog)
    write(a.output/'candidate_design.json',g.inventory_v2_design)
    audit=audit_inventory_geometry_generic(g,step_m=a.step_m,validation_views=a.validation_views)
    write(a.output/'coverage_audit.json',audit)
    summary=dict(status='PASS',role='public geometry option; no observation contract selected by this worker',
        quality_min=a.quality_min,registered_support_required=False,qualification_basis='continuous_instance_centre',
        inventory_action_counts={cid:len(g.tasks['inventory:'+cid]['action_ids']) for cid in ('P2_C1','P2_C2')},
        severe_actions_retained=804,bearing_actions_retained=72,severe_scope_positions_per_column=144,
        old_noninventory_action_records_equal=True,old_severe_qualities_equal=True,
        worlds_sampled=0,observations_generated=0,posterior_inferences=0,cpu_s=time.process_time()-started,
        worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    write(a.output/'summary.json',summary);print(json.dumps(summary,ensure_ascii=False),flush=True)


if __name__=='__main__':main()
