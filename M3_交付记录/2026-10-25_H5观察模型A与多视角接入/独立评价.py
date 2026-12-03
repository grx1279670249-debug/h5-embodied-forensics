"""Post-execution scoring only: never imported by a policy or updater."""
from pathlib import Path
from collections import Counter
import hashlib
import json
import math

HERE=Path(__file__).resolve().parent
SCORING={'event':'b','eligible':'e','mimic':'m'}


def evaluate(folder):
    folder=Path(folder)
    plan=json.loads((folder/'private/frozen_plan.json').read_text())
    lookup={r['id']:r for key in ('natural','mechanisms','execution_fixtures') for r in plan[key]}
    result=[]
    for path in sorted(folder.rglob('public/episode.json')):
        d=json.loads(path.read_text()); eid=d['start']['episode_id']
        private=json.loads((path.parents[1]/'private/audit.json').read_text())
        truth=private['world']['cells']
        areas={p['id']:float(p['area_m2']) for p in d['start']['provenance_snapshot']['projection']['payload']['scope']['patches']}
        metadata=lookup.get(eid,{})
        quality=Counter(); reports=Counter(); execution=Counter()
        for action in d['actions']:
            ex=action['execution']; execution[ex['failure_reason'] or 'successful_request']+=1
            for report in action['reports']:
                q=float(report['quality'])
                quality['reference_geometry' if q>=.8 else 'supported_low_quality']+=1
                reports[report['outcome']]+=1
        checkpoints=[]
        for index,cp in enumerate([d['start'],*d['actions']]):
            snap=cp['provenance_snapshot']
            if not snap['current']:
                checkpoints.append({'prefix':index,'status':snap['status'],'scores':None})
                continue
            posterior=snap['posterior']; observed={r['patch_id'] for r in snap['projection']['payload']['reports']}
            scores={}
            for subset,ids in [('full_scope',set(areas)),('observed_positions',observed)]:
                if not ids:
                    scores[subset]=None
                    continue
                total_area=math.fsum(areas[i] for i in ids)
                scores[subset]={name:{'position_mean':math.fsum((float(posterior['patches'][i][name])-bool(truth[i][key]))**2 for i in ids)/len(ids),
                                     'area_weighted':math.fsum(areas[i]*(float(posterior['patches'][i][name])-bool(truth[i][key]))**2 for i in ids)/total_area}
                                for name,key in SCORING.items()}
            checkpoints.append({'prefix':index,'status':'ok','scores':scores,
                                'log_evidence':posterior['log_evidence'],
                                'observed_positions':len(observed),
                                'observed_area_fraction':math.fsum(areas[i] for i in observed)/math.fsum(areas.values())})
        result.append({'id':eid,'kind':metadata.get('kind','directed_execution_subcase'),
                       'base_scene_id':metadata.get('base_scene_id'),'pair_group':metadata.get('pair_group'),
                       'illumination':d['start']['task']['observation_model']['illumination'] if 'task' in d['start'] else None,
                       'noise':metadata.get('noise'), 'quality_report_counts':dict(quality),
                       'outcome_counts':dict(reports),'execution_outcomes':dict(execution),
                       'checkpoints':checkpoints,'simulated_s':d['end']['simulated_s']})
    output={'schema_version':'h5.model_a.private_evaluation.v1',
            'evaluator_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'role':'post_execution_private_scoring_not_policy_input',
            'statistical_unit':'base_scene; derived light/noise arms are paired, not independent samples',
            'interpretation':'descriptive synthetic development only; no efficacy, calibration or stopping-risk claim',
            'episodes':result}
    destination=folder/'private_evaluation/complete_scores.json'
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(output,ensure_ascii=False,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(folder.name,len(result),'episodes scored')


if __name__=='__main__':
    for name in ('执行结果_最终','独立复跑'):
        evaluate(HERE/name)
