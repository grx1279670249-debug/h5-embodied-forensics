"""Independent checks of WP1b sealed trajectories, finite decisions and registered primary endpoints."""
import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import random
from pathlib import Path

import numpy as np

from forensics.inference.h5_hypothesis_set import HypothesisSetBelief, make_hypotheses
from forensics.inference.h5_progression_physics import p2_geometry, load_config
from forensics.inference.h5_progression_prior import ProgressionPriorTrust, create_progression_belief
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.policies.h5_view_allocation import as_recipe
from forensics.policies.wp1b_ppo import load_policy
from forensics.scripts.check_progression_search import PANEL, load_channel
from forensics.sim.h5_wp1b_survey import ImageSurvey, angular_difference
from forensics.sim.h5_wp1b_world import WP1bWorldFactory

CONTEXT = None
BUDGET = 12
BRANCHES = ('h00','h01','h10','h11','F')
METRICS = ('S1','S2','S3','frozen_first','frozen_hit1','correct','wrong',
           'wrong_location','total_seconds','survey_seconds')
REACHABLE = frozenset(METRICS[:5])


def check(condition, description):
    if not condition:
        raise ValueError(description)


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':'),
                                     allow_nan=False).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def close(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-11,abs_tol=1e-12)


def check_values(actual, registered, description):
    check(actual.keys()==registered.keys(),description)
    check(all(close(v,registered[k]) for k,v in actual.items()),description)


class Inputs:
    def __init__(self, execution, protocol, arm_names, policies):
        self.protocol, self.arm_names, self.policies = protocol,arm_names,policies
        self.protocol_hash, self.registry_hash = execution['protocol_sha256'],execution['registry_sha256']
        self.zones = p2_geometry()
        self.cfg,self.channel = load_config('agent'),load_channel()
        self.survey = ImageSurvey(self.zones,self.cfg)
        self.by_id = {r.patch_id:r for r in self.zones}
        with gzip.open(PANEL, 'rt') as stream:
            panel = json.load(stream)['actions']
        grouped = {}
        for aid,row in panel.items():
            if row['column']=='P2_C1':
                grouped.setdefault(row['patch'],[]).append((aid,row))
        self.ids = tuple(sorted(grouped))
        self.actions = [min(grouped[p],key=lambda item:(-item[1]['recipe'][1],item[0])) for p in self.ids]
        self.positions = {p:i for i,p in enumerate(self.ids)}
        self.fees = [r['fixed_s'] for _,r in self.actions]
        check(list(self.ids)==execution['patch_ids'] and len(self.ids)==120,'camera scope mismatch')
        check(execution['actions']==[[a,r['fixed_s']] for a,r in self.actions],'camera choice or fee mismatch')
        self.features = np.array([((z.v0+z.v1)/2,math.sin((z.angle0+z.angle1)/2),
                                   math.cos((z.angle0+z.angle1)/2)) for z in (self.by_id[p] for p in self.ids)])
        rings = {}
        for zone in self.zones:
            rings.setdefault(round(zone.v0,9),[]).append(zone)
        self.legacy_far = []
        for _,ring in sorted(rings.items()):
            for axis in (0.,math.pi/2,math.pi,3*math.pi/2):
                def gap(z):
                    return round(abs(math.remainder((z.angle0+z.angle1)/2-axis,2*math.pi)),12), z.patch_id
                self.legacy_far.append(min(ring,key=gap).patch_id)
        self.tables={k:make_hypotheses(self.zones,self.cfg,mode=k) for k in ('single','conservative')}
        self.tables['set'] = make_hypotheses(self.zones,self.cfg)

    def belief(self,name):
        base = name.split('/')[0]
        weight = float(name.split('/wF')[1]) if '/wF' in name else .2
        if base=='L':
            return create_progression_belief(self.zones,dict(self.cfg,propagation=False),self.channel)
        if base=='R0':
            return ProgressionPriorTrust(self.tables['single'][0][1],self.channel)
        model = 'single' if base=='R0-img' else 'conservative' if base=='R2' else 'set'
        return HypothesisSetBelief(self.tables[model],weight if model=='set' else .5,self.channel,
                                   mode='fixed' if base=='R1-fixed' else 'adaptive')


def summarize_belief(belief,arm,mode):
    if hasattr(belief,'features'):
        return belief.features(mode)
    post = belief.snapshot()
    s = post[mode]
    return dict(patch=s['patch'], spall=s.get('spall',np.zeros(len(belief.ids))),
                joint_exposed=s.get('joint_exposed',.55*s['patch']),direction=post.get('direction',{}),
                hypothesis_weights={'legacy':1.} if arm=='L' else {'h00':s['trust'],'F':1-s['trust']})


def readouts(far, arm):
    """Recover the acquisition bill independently of the recorded clock."""
    if arm=='R0':
        check(len(far['records'])==48 and not far['bearing_records'], 'v1 survey count')
        return 48.
    if arm=='R1-nofar':
        check(not any(far[k] for k in ('records','bearing_records','image_ids','relooks')), 'nofar intake')
        return 0.
    relook = arm in ('R1+B+K','G-pb','RL','RL-gen')
    bearing = relook or arm=='R1+B'
    names = [pose['id'] for pose in CONTEXT.survey.initial_poses]
    check(far['image_ids'][:8]==names and len(set(far['image_ids']))==len(far['image_ids']), 'initial poses')
    check(len(far['bearing_records'])==int(bearing), 'wrong bearing count')
    check(len(far['relooks']) <= (2 if relook else 0), 'wrong number of relooks')
    check(far['image_ids'][8:]==[r['new_image'] for r in far['relooks']], 'extra pose registration')
    expected = [(image,p) for image in far['image_ids'] for p in CONTEXT.survey.catalog.coverage[image]]
    check([(r['image_id'],r['patch_id']) for r in far['records']]==expected,'image coverage/ordering')
    return 3.*(len(far['image_ids'])+int(bearing))


def replay_far(belief, far, arm, world):
    c = CONTEXT
    mode = 'fixed' if arm=='R1-fixed' else 'adaptive'
    if arm=='R0':
        expected = [world.observe_far(f'far-{i}',p,.75) for i,p in enumerate(c.legacy_far)]
        check(expected==far['records'],'legacy survey vs seed')
        for rec in expected:
            belief.apply_far_record(rec)
        return
    if arm=='R1-nofar':
        return
    seen = []
    extra = arm in ('R1+B+K','G-pb','RL','RL-gen')
    offset = 0
    for j,pid in enumerate(far['image_ids']):
        pose = c.survey.catalog.poses[pid]
        rows = c.survey.agent_records(world.observe_image(pose))
        check(rows==far['records'][offset:offset+len(rows)],'image reports vs seed')
        offset+=len(rows)
        for row in rows:
            if j < 8 and extra and row['report']=='seen' and row['quality']>=.3:
                prior = belief.spall_probability(row['patch_id'],mode=mode)
                if prior < c.survey.params['surprise_threshold']:
                    seen.append(dict(prior_spall=float(prior),patch_id=row['patch_id'],
                                     image_id=pid, capture_id=row['capture_id']))
            if arm!='L':
                belief.apply_far_record(row)
    check(seen==far.get('surprises',[]),'surprise pre-update probability')
    choice = []
    used = set()
    for item in sorted(seen,key=lambda r:(r['prior_spall'],r['patch_id'],r['image_id'])):
        prior = c.survey.catalog.poses[item['image_id']]
        options = []
        if item['patch_id'] in used:
            continue
        for pose in c.survey.relook_poses:
            key = pose['id'],item['patch_id']
            if (pose['id'] not in choice and c.survey.catalog.cosines.get(key,0.) > .5
                    and angular_difference(prior['azimuth_deg'],pose['azimuth_deg'])>=45.):
                options.append((-c.survey.catalog.qualities[key],pose['id']))
        if options:
            choice.append(min(options)[1])
            used.add(item['patch_id'])
        if len(choice)==2:
            break
    check(choice==far['image_ids'][8:],'relook decision')
    for r in far['bearing_records']:
        check(world.observe_bearing(r['capture_id'],r['column_id'],r['quality'])==r,'bearing report vs seed')
        belief.apply_bearing_record(r)


def public_scores(local,mode,visited,clock,policy):
    c = CONTEXT
    mask = ~visited
    if policy is None:
        scores = local['patch'] if mode=='G-pb' else local['joint_exposed']
    else:
        w,d = local['hypothesis_weights'],local.get('direction') or {}
        x = np.column_stack((local['joint_exposed'], local['patch'], local['spall'], visited, c.features))
        g = [w.get(k,0.) for k in BRANCHES]+[d.get(k,0.) for k in ('T','B','L')]
        g.extend((BUDGET-int(visited.sum()),clock))
        scores = policy.scores(x,np.asarray(g),mask)
    return np.where(mask,scores,-np.inf)


def trajectory(name,record,ep,world,policy):
    c = CONTEXT
    base = name.split('/')[0]
    mode = 'fixed' if base=='R1-fixed' else 'adaptive'
    belief = c.belief(name)
    index = np.array([belief.positions[p] for p in c.ids])
    far = ep['far'][record['far_ref']]
    replay_far(belief,far,base,world)
    seen = np.zeros(len(c.ids),bool)
    clock = float(far['seconds'])
    claim = None
    cues = set()
    agreement = 0
    for step,j in enumerate(record['visits']):
        summary = summarize_belief(belief,base,mode)
        if step==0:
            check_values(summary['hypothesis_weights'],record['far_weights'],'post-survey branch weights')
        local = {k:(summary[k][index] if k in ('spall','patch','joint_exposed') else summary[k]) for k in summary}
        scores = public_scores(local,base,seen,clock,policy)
        if step==0:
            initial = np.argsort(-scores,kind='stable').tolist()
            check(initial==record['initial_order'],'pre-near frozen scores')
        check(int(np.argmax(scores))==j,'sequential policy decision')
        greedy = int(np.argmax(np.where(~seen,local['joint_exposed'],-np.inf)))
        agreement += int(j==greedy)
        aid, row = c.actions[j]
        patch = c.ids[j]
        recipe = as_recipe(row['recipe'])
        observation = ep['near'][str(j)]
        check(world.observe_near(aid,patch,recipe).to_wire()==observation,'shared near readout vs seed')
        reading = SurfaceReport.from_wire(observation)
        belief.apply(aid,patch,recipe,reading)
        if reading.shape=='cue':
            check(reading.exposure=='seen' and reading.contour_mask==7,'cue eligibility')
            cues.add(patch)
        if cues and claim is None:
            probs = (belief.patch_probabilities(mode) if hasattr(belief,'patch_probabilities')
                     else belief.snapshot()[mode]['patch'])
            best = min(cues,key=lambda p:(-probs[belief.positions[p]],p))
            if probs[belief.positions[best]] >= .40:
                claim = best
        seen[j] = True
        clock += row['fixed_s']
    check(claim==record['claim'],'first qualified positive at registered cutoff')
    check(close(agreement/BUDGET,record['greedy_agreement']), 'same-state greedy agreement')
    end = summarize_belief(belief,base,mode)
    check_values(end['hypothesis_weights'],record['end_weights'],'final branch weights')


def inspect_seed(job):
    path,seed,replay = job
    c=CONTEXT
    with gzip.open(path,'rt') as stream:
        e=json.load(stream)
    check(e['seed']==seed and e['setting']==c.setting and e['protocol_sha256']==c.protocol_hash
          and e['registry_sha256']==c.registry_hash, 'sealed trajectory identity')
    check(set(e['arms'])==set(c.arm_names), 'arm completeness')
    cells=e['truth']['columns'][0]['cells']
    check(len(cells)==144 and all(not v['b'] or v['s'] for v in cells.values()), 'buckling nesting')
    world = None
    if replay:
        world = c.world_factory.draw(seed)
        check(digest(world.private_snapshot())==digest(e['truth']), 'world regeneration')
    for ref,far in e['far'].items():
        check(digest(far)==ref,'far trace digest')
    positive={p for p,v in cells.items() if v['b']}
    eligible=bool(positive.intersection(c.ids))
    results, executed = {},0
    cached_cost = {}
    for name, records in e['arms'].items():
        base = name.split('/')[0]
        ntrain = 5 if base in ('RL','RL-gen') else 1
        check(len(records)==ntrain,'registered training-seed multiplicity')
        scores = []
        for k,r in enumerate(records):
            visits,initial=r['visits'],r['initial_order']
            check(len(visits)==BUDGET and len(set(visits))==BUDGET
                  and set(initial)==set(range(len(c.ids))) and len(initial)==len(c.ids)
                  and set(visits)<=set(initial),'position mask or budget')
            ref=r['far_ref']
            far=e['far'][ref]
            bill_key=(base,ref)
            if bill_key not in cached_cost:
                cached_cost[bill_key] = readouts(far,base)
            clock=cached_cost[bill_key]
            check(close(clock,far['seconds']) and close(clock,r['survey_seconds']),'survey billing')
            true_steps = [i for i,j in enumerate(visits,1) if c.ids[j] in positive]
            first = min(true_steps,default=BUDGET+1)
            fees = [c.fees[j] for j in visits]
            check(first==r['S1'] and int(first==1)==r['S2'] and close(clock+sum(fees[:first]),r['S3'])
                  and close(clock+sum(fees),r['total_seconds']),'S1/S2/S3/total time')
            position=next((i for i,j in enumerate(initial,1) if c.ids[j] in positive),None)
            check(position==r['frozen_first'] and int(position==1)==r['frozen_hit1'],'frozen ranking')
            claim=r['claim']
            if claim is not None:
                check(c.positions[claim] in visits and
                      e['near'][str(c.positions[claim])]['shape']=='cue','claim lacks near cue')
                justified=cells[claim]['b'] and cells[claim]['e'] and cells[claim]['m']!=2
            else:
                justified=False
            check(r['correct']==int(justified) and r['wrong']==int(claim is not None and not justified)
                  and r['wrong_location']==int(claim is not None and claim not in positive),'claim truth')
            if replay:
                trajectory(name,r,e,world,c.policies[name][k] if name in c.policies else None)
                executed+=1
            scores.append((first,int(first==1),clock+sum(fees[:first]),
                           float(position) if position is not None else np.nan,
                           int(position==1),int(justified),int(claim is not None and not justified),
                           int(claim is not None and claim not in positive),clock+sum(fees),clock))
        results[name]=np.mean(scores,axis=0)
    return bool(positive),eligible,results,executed


def load_models(pack,protocol_sha):
    reg=json.loads((pack/'checkpoints.json').read_text())
    check(reg['protocol_sha256']==protocol_sha,'checkpoint protocol mismatch')
    models={}
    for a in ('RL','RL-gen'):
        entries=reg['policies'][a]
        check([r['seed_index'] for r in entries]==list(range(5)),'checkpoint seed order')
        models[a]=[]
        for r in entries:
            fp=pack/r['path']
            check(sha(fp)==r['sha256'], 'checkpoint SHA')
            models[a].append(load_policy(fp))
    return models


def check_primary(points, arms, p, i, study):
    world = p['worlds'][i]
    pos = np.array([r[0] for r in points],bool)
    reach = np.array([r[1] for r in points],bool)
    group = study['settings'][world]
    check((group['worlds'],group['positive'],group['reachable_positive'])==
          (len(points),int(pos.sum()),int(reach.sum())) and close(group['p_any'],pos.mean()),
          'setting sample or empirical prevalence')
    check(set(arms)==set(group['groups']),'registered summary arms')
    measurements = {a:np.stack([r[2][a] for r in points]) for a in arms}
    for a, values in measurements.items():
        for k,metric in enumerate(METRICS):
            v = values[reach,k] if metric in REACHABLE else values[:,k]
            out = group['groups'][a][metric]
            check_values(dict(n=len(v),sum=math.fsum(v),mean=math.fsum(v)/len(v)),out,
                         a+' endpoint '+metric)
    regs = [c for c in p['primary'] if c[1]==world]
    if not regs:
        return {}
    d = []
    for _,_,a,b in regs:
        d.extend([measurements[a][reach,k]-measurements[b][reach,k] for k in range(3)])
    # Resample raw paired physical worlds directly; the five policy replicates
    # were already averaged within each world. Cross-arm dependence is retained.
    rng = np.random.default_rng(np.random.SeedSequence([p['bootstrap_seed'],i]))
    n = int(reach.sum())
    samples=[]
    count=p['bootstrap_draws']
    for start in range(0,count,100):
        idx = rng.integers(n,size=(min(100,count-start),n))
        samples.append(np.column_stack([diff[idx].mean(axis=1) for diff in d]))
    intervals=np.percentile(np.vstack(samples),[2.5,97.5,.3125,99.6875,.625,99.375],axis=0)
    audited = {}
    for j,(label,_,a,b) in enumerate(regs):
        reported=study['primary'][label]
        check((reported['world'],reported['left'],reported['right'])==(world,a,b),'primary registration')
        item={}
        for k,metric in enumerate(('S1','S2','S3')):
            column=3*j+k
            ci95=intervals[:2,column]
            ci=intervals[4:,column] if label.startswith('Q') else intervals[2:4,column]
            result=reported[metric]
            real=dict(n=n,left_sum=math.fsum(measurements[a][reach,k]),
                      right_sum=math.fsum(measurements[b][reach,k]),difference=math.fsum(d[column])/n)
            check_values(real,{key:result[key] for key in real},label+'/'+metric)
            check(np.allclose(result['ci95'],ci95,rtol=1e-11,atol=2e-12) and
                  np.allclose(result['ci_adjusted'],ci,rtol=1e-11,atol=2e-12),'paired interval '+label+'/'+metric)
            item[metric]=dict(real,ci95=ci95.tolist(),ci_adjusted=ci.tolist())
        lo,hi=item['S1']['ci_adjusted']
        if label=='P3':
            decision='noninferior' if hi<=.30 else 'noninferiority_not_established'
        elif hi<0:
            decision='earlier'
        elif lo>0:
            decision='later'
        elif label.startswith('Q') and lo>=-.30 and hi<=.30:
            decision='equivalent'
        else:
            decision='no_detected_difference'
        low2,high2=item['S2']['ci95']
        reversal=bool((lo>0 and low2>0) or (hi<0 and high2<0))
        check(decision==reported['decision'] and reversal==reported['reverse_S2_at_95'], 'primary interpretation')
        audited[label]=dict(item,decision=decision,significant_S2_reversal=reversal)
    return audited


def run(args):
    global CONTEXT
    p=json.loads(args.protocol.read_text())
    execution=json.loads((args.run/'execution.json').read_text())
    proto_hash=sha(args.protocol)
    check(execution['protocol_sha256']==proto_hash and execution['public_catalog']==sha(PANEL)
          and execution['smoke']==args.smoke, 'unregistered protocol, camera panel or mode')
    pack=args.protocol.resolve().parent
    if args.smoke:
        check(not args.study and execution['registry_sha256'] is None,'smoke has no numerical study/registry')
        policies, study = {},None
    else:
        check(execution['registry_sha256']==sha(pack/'checkpoints.json'), 'checkpoint registry mismatch')
        policies=load_models(pack,proto_hash)
        study=json.loads(args.study.read_text())
        check(study['protocol_sha256']==proto_hash and study['registry_sha256']==execution['registry_sha256'],
              'study binding')
    arm_names=[a for a in p['groups']+p['sensitivity_groups'] if not args.smoke or a not in ('RL','RL-gen')]
    CTX=Inputs(execution,p,arm_names,policies)
    receipts,primary={},{}
    for i,w in enumerate(p['worlds']):
        start=(p['smoke_first'] if args.smoke else p['first_seed'])+i*p['stride']
        count=p['smoke_count'] if args.smoke else p['per_world']
        expected=set(range(start,start+count))
        directory=args.run/'private'/w
        check({f.name for f in directory.iterdir()}=={f'{s}.json.gz' for s in expected}, 'world count or seeds')
        selected=expected if args.smoke else set(random.Random(p['audit_seed']+i).sample(
            range(start,start+count),math.ceil(p['audit_fraction']*count)))
        check(args.smoke or len(selected)>=math.ceil(.05*count), 'audit fraction')
        info=execution['settings'][w]
        check(info['first_seed']==start and info['count']==count and set(arm_names)==set(info['arms']),
              'setting receipt')
        CTX.setting=w
        CTX.world_factory=WP1bWorldFactory(CTX.zones,w,CTX.channel)
        CONTEXT=CTX
        jobs=[(directory/f'{s}.json.gz',s,s in selected) for s in sorted(expected)]
        with mp.get_context('fork').Pool(args.workers) as pool:
            outcomes=pool.map(inspect_seed,jobs,chunksize=1)
        receipts[w]=dict(worlds=count,independently_replayed=len(selected),
                         selected_sha256=digest(sorted(selected)),
                         policy_trajectories_replayed=sum(o[3] for o in outcomes))
        if not args.smoke:
            primary.update(check_primary(outcomes,arm_names,p,i,study))
        print(w, 'trace checks passed', flush=True)
    out=dict(schema='h5.wp1b.independent-audit.v1',passed=True,smoke=args.smoke,settings=receipts,
             auditor_sha256=sha(Path(__file__)),protocol_sha256=proto_hash,panel_sha256=sha(PANEL),
             execution_sha256=sha(args.run/'execution.json'))
    if not args.smoke:
        check(set(primary)=={reg[0] for reg in p['primary']},'missing primary intervals')
        out.update(study_sha256=sha(args.study),primary=primary)
    return out


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol',type=Path,required=True)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--study',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=6)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args()
    if not args.smoke and not args.study:
        parser.error('a sealed formal study is required')
    out=run(args)
    args.output.parent.mkdir(exist_ok=True,parents=True)
    tmp=args.output.with_suffix('.partial')
    tmp.write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    tmp.replace(args.output)
