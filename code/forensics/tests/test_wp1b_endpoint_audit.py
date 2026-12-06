"""Check the sealed-study tables using artificial trajectories; no formal seed is generated."""
import json
from pathlib import Path

import numpy as np
import pytest

from forensics.scripts.audit_wp1b import METRICS, check_primary
from forensics.scripts.summarize_wp1b import describe, paired


ROOT=Path(__file__).resolve().parents[3]
DESIGN=ROOT/'M3_交付记录/2026-12-06_WP1b/design.json'


@pytest.fixture(scope='module')
def artificial():
    p=json.loads(DESIGN.read_text())
    arms=p['groups']+p['sensitivity_groups']
    rows, independent=[],[]
    for world in range(24):
        positive=world%8!=0
        reachable=positive and world%5!=0
        candidates={}
        measured={}
        for ai,arm in enumerate(arms):
            records=[]
            for k in range(5 if arm in ('RL','RL-gen') else 1):
                step=(ai*3+k+world)%13+1 if reachable else 13
                frozen=(ai*2+world+k)%120+1 if reachable else None
                time_far=3.*(ai%11)
                correct=int(positive and step<7)
                wrong=int(not correct and ai%4==0)
                site=dict(S1=step,S2=int(step==1),S3=time_far+2.75*min(12,step),
                          frozen_first=frozen,frozen_hit1=int(frozen==1),correct=correct,
                          wrong=wrong,wrong_location=wrong,total_seconds=33.+time_far,
                          survey_seconds=time_far,greedy_agreement=(ai%5)/4,
                          far_weights={'h00':.5,'F':.5},end_weights={'h00':.75,'F':.25})
                records.append(site)
            candidates[arm]=records
            measured[arm]=np.mean([[r[m] if r[m] is not None else np.nan for m in METRICS]
                                   for r in records],axis=0)
        rows.append((positive,reachable,candidates,'h00'))
        independent.append((positive,reachable,measured,None))
    return p,arms,rows,independent


@pytest.mark.parametrize('setting',('W1','W2','W3','W4','W5','W6'))
def test_all_registered_primary_families_and_no_primary_world(artificial,setting):
    p,arms,rows,points=artificial
    i=p['worlds'].index(setting)
    prim,_=paired(rows,p,i)
    summary=describe(rows,arms)
    study={'primary':prim,'settings':{setting:dict(worlds=len(points),groups=summary,
           positive=sum(r[0] for r in points),reachable_positive=sum(r[1] for r in points),
           p_any=np.mean([r[0] for r in points]))}}
    result=check_primary(points,arms,p,i,study)
    assert set(prim)==set(result)
    if setting=='W4':
        assert result=={}
    if setting=='W1':
        assert result['Q1']['S1']['n']==sum(r[1] for r in points)
        summary['RL']['S1']['sum'] += 1
        with pytest.raises(ValueError,match='endpoint S1'):
            check_primary(points,arms,p,i,study)
