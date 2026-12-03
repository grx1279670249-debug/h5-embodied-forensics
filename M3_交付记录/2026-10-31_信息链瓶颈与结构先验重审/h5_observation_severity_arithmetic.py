from pathlib import Path
from decimal import Decimal as D
import json, math
p=Path('/home/gu/大论文/final_embodied_AI/code/forensics/fixtures/h5_offline_v1/public/case_0001.json')
x=json.loads(p.read_text());m=x['model'];N=list(map(D,['.50','.05','.40','.05']))
def ref(b,e,mimic,c):
 if e:
  adm=1-D(m['false_rejection']);t=D(m['eligible_mimic_trigger']) if mimic else D(0)
  z=list(map(D,m['visual_table']['degraded' if c else 'normal']['present' if b else 'absent']))
  classes=[adm*(1-t)*v for v in z];classes[0]+=adm*t
  return [1-adm,*classes]
 t=D(m['joint_mimic_trigger']) if mimic else D(0);a=(1-t)*D(m['false_admission'])
 classes=[a*D(v) for v in m['background']];classes[0]+=t
 return [(1-t)*(1-D(m['false_admission'])),*classes]
rows=[]
for e,mi,c in [(1,0,0),(1,0,1),(1,1,0),(1,1,1),(0,0,0),(0,1,0)]:
 for q,g in [('.8','1'),('.6','1'),('.8','.2'),('.6','.2')]:
  rho=min(D(1),(D(q)-D('.3'))/D('.5'))*D(g)
  obs=[[rho*v+(1-rho)*n for v,n in zip(ref(b,e,mi,c),N)] for b in (0,1)]
  assert all(sum(r)==1 for r in obs)
  rows.append(dict(e=e,m=mi,c=c,q=q,g=g,rho=str(rho),p_cue_b0=str(obs[0][1]),p_cue_b1=str(obs[1][1]),joint_RY_TV_B0_B1=str(sum(abs(a-b) for a,b in zip(*obs))/2)))
areas={r['id']:float(r['area_m2']) for r in x['scope']['patches']};total=math.fsum(areas.values());ps={k:float(v) for k,v in x['prior']['structural_probabilities'].items()}
h=[-math.log1p(-ps[k])/(a/total) for k,a in areas.items()]
result=dict(scope='deterministic path-sum arithmetic only; no inference, random draws, simulator or model calls',source=str(p),joint_outcomes=['unqualified_indeterminate','qualified_buckling_cue','qualified_suspected','qualified_local_no_detection'],model=m,noise_distribution=[str(n) for n in N],rows=rows,structural_prior_summary=dict(min_probability=min(ps.values()),max_probability=max(ps.values()),column_any_probability=1-math.prod(1-v for v in ps.values()),hazard_per_area_share_min=min(h),hazard_per_area_share_max=max(h),hazard_contrast=max(h)/min(h),world_S_probability=.5,world_F_probability=.5))
Path(__file__).with_suffix('.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(result['structural_prior_summary'],ensure_ascii=False))
print(json.dumps([r for r in rows if (r['q'],r['g']) in [('.8','1'),('.6','.2')]],ensure_ascii=False))
