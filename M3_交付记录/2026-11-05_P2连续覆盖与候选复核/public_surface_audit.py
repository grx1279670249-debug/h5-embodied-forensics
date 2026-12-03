"""Bounded worker: public grids and frozen poses only, without private inputs."""
from pathlib import Path
import argparse,hashlib,json,time
from forensics.sim.h5_mixed_geometry import MixedGeometry
from forensics.sim.h5_inventory_geometry_v2 import audit_inventory_geometry,canonical


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output',type=Path,required=True);p.add_argument('--step-m',type=float,default=.2)
    p.add_argument('--validation-views',type=int,default=12);a=p.parse_args()
    if a.output.exists():raise ValueError('fresh output required; preserve previous public diagnostics')
    if a.validation_views<1:raise ValueError('scalar validation cannot be disabled')
    start=time.process_time();g=MixedGeometry()
    result=audit_inventory_geometry(g,step_m=a.step_m,validation_views=a.validation_views)
    result.update(cpu_s=time.process_time()-start,worker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with a.output.open('xb') as stream:stream.write(canonical(result))
    print(json.dumps({'status':'PASS','columns':list(result['columns']),'cpu_s':result['cpu_s'],
        'worlds_sampled':0,'observations_generated':0,'posterior_inferences':0},ensure_ascii=False),flush=True)


if __name__=='__main__':main()
