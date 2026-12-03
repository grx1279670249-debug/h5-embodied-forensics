"""Reference consumer pws.bridge.v1, not a calibrated H5 completion method.

Only public M2 observations and typed bridge side records enter this module.
Related measurements are retained, never treated as independent by view count.
The conservative reference retains the best single uncertainty (no 1/sqrt(n)).
"""
from __future__ import annotations

import copy
import heapq
import math
from collections import Counter
from forensics.evidence.bridge_state_contract import validate_task,validate_result,surface_distance,public_copy


class BridgeEvidenceState:
    def __init__(self,start:dict,*,association_radius_m=.07,sample_attribution_radius_m=.1):
        if min(association_radius_m,sample_attribution_radius_m)<=0:
            raise ValueError('positive independently defined radii required')
        self.task=public_copy(start['task']);validate_task(self.task)
        self.episode_id=start['episode_id']
        self.prior=public_copy(start['prior']);self.agents=public_copy(start['agents'])
        self.association_radius=association_radius_m;self.sample_radius=sample_attribution_radius_m
        self.surfaces={s['id']:s for s in self.task['surfaces']}
        self.sample_state={p['id']:dict(status='unobserved',quality=None,sources=[],positive=False)
            for r in self.task['regions'] for p in r['samples']}
        self.targets=[];self.assets={};self.conflicts=[];self.events=[];self.executions=[]
        self.predictions=[];self.cost_s=0.;self.ended=False
        # The task is a detached, fixed episode specification. Cache only
        # public computations, never predicted evidence or simulator state.
        self._candidates={c['id']:c for c in self.task['candidates']}
        self._regions={r['id']:r for r in self.task['regions']}
        self._region_summary_cache=None
        self._route_cache={}
        self._visits=Counter()

    def add_prediction(self,record:dict) -> None:
        self.predictions.append(public_copy(record))  # no updates to evidence facts

    def apply(self,result:dict) -> None:
        validate_result(self.task,result)
        ex=result['execution']
        if ex['step_index']!=len(self.executions)+1 or self.ended or ex['episode_id']!=self.episode_id:
            raise ValueError('consumer requires complete ordered execution tape')
        self._region_summary_cache=None
        self._visits[ex['action_id']]+=1
        self.executions.append(public_copy(ex));self.cost_s=ex['cumulative_s']
        self.ended=result['ended'];self.agents=public_copy(result['agents'])
        for obs in result['observations']:
            base=obs['m2_event'];self.events.append(base['observation_id'])
            for region in base['regions']:
                for reading in region['samples']:
                    state=self.sample_state[reading['sample_id']]
                    if reading['status']=='observed' and reading['quality_proxy']>=self.task['quality_threshold']:
                        state['status']='qualified_detection' if state['positive'] else 'qualified_no_detection'
                        state['quality']=max(state['quality'] or 0.,reading['quality_proxy'])
                        state['sources'].append(base['observation_id'])
                    elif state['status']=='unobserved' and reading['status'] not in {'unknown','not_acquired'}:
                        state['status']='indeterminate'
            incoming=[]
            for det in base['detections']:
                detail=obs['detection_details'][det['observation_id']];sid=detail['surface_id']
                incoming.append((det,detail,sid))
                for r in self.task['regions']:
                    if r['surface_id']!=sid:
                        continue
                    for p in r['samples']:
                        if surface_distance(self.surfaces[sid],p['uv_m'],(det['x_est'],det['y_est']))<=self.sample_radius:
                            self.sample_state[p['id']]['positive']=True
                            if self.sample_state[p['id']]['quality'] is not None:
                                self.sample_state[p['id']]['status']='qualified_detection'
            # Mutual-nearest matching only among the same declared surface.
            pairs=[]
            for i,(det,detail,sid) in enumerate(incoming):
                if self.surfaces[sid]['task_kind']=='known_asset':
                    continue
                for j,target in enumerate(self.targets):
                    if target['surface_id']==sid:
                        d=surface_distance(self.surfaces[sid],target['uv_m'],(det['x_est'],det['y_est']))
                        if d<=self.association_radius:
                            pairs.append((d,i,j))
            best_d={};best_t={}
            for distance,i,j in sorted(pairs):
                best_d.setdefault(i,j);best_t.setdefault(j,i)
            for i,(det,detail,sid) in enumerate(incoming):
                condition=detail['source_condition']
                report=dict(hypothesis_id=f'h{len(self.targets):05d}',surface_id=sid,
                    uv_m=[det['x_est'],det['y_est']],category=det['category'],attributes=copy.deepcopy(detail['attributes']),
                    position_std_m=det['position_std'],shared_position_std_m=detail['shared_position_std_m'],
                    sources=[det['observation_id']],conditions=[condition],labels=detail['labels'],
                    status='candidate',quality=det['quality_proxy'])
                if self.surfaces[sid]['task_kind']=='known_asset':
                    old=self.assets.get(sid)
                    if old is None:
                        self.assets[sid]=report
                    else:
                        self._merge(old,report)
                    continue
                j=best_d.get(i)
                if j is not None and best_t.get(j)==i:
                    old=self.targets[j]
                    if old['category'] and report['category'] and old['category']!=report['category']:
                        self.conflicts.append(dict(kind='category_disagreement',hypothesis_id=old['hypothesis_id'],sources=[*old['sources'],*report['sources']]))
                    self._merge(old,report)
                else:
                    self.targets.append(report)
            # Negative evidence conflicts use current quality and surface identity,
            # not historical max quality or a nearest target on another surface.
            for target in self.targets:
                if any(surface_distance(self.surfaces[sid],target['uv_m'],(d['x_est'],d['y_est']))<=self.association_radius
                       for d,_,sid in incoming if sid==target['surface_id']):
                    continue
                by_region={r['region_id']:r for r in base['regions']}
                for r in self.task['regions']:
                    observed=by_region[r['id']]
                    if r['surface_id']!=target['surface_id']:
                        continue
                    readings={p['sample_id']:p for p in observed['samples']}
                    if any(surface_distance(self.surfaces[r['surface_id']],p['uv_m'],target['uv_m'])<=self.sample_radius
                           and readings[p['id']]['status']=='observed'
                           and readings[p['id']]['quality_proxy']>=self.task['quality_threshold'] for p in r['samples']):
                        self.conflicts.append(dict(kind='presence_disagreement',hypothesis_id=target['hypothesis_id'],sources=[base['observation_id']]))

    def _merge(self,old:dict,new:dict) -> None:
        old['sources'].extend(new['sources'])
        if new['conditions'][0] not in old['conditions']:
            old['conditions'].append(new['conditions'][0])
        # Selecting one estimate avoids unmodelled correlated precision gain.
        if sum(new['position_std_m'])<sum(old['position_std_m']):
            old['uv_m']=new['uv_m'];old['position_std_m']=new['position_std_m']
            old['shared_position_std_m']=new['shared_position_std_m']
        for k,value in new['attributes'].items():
            previous=old['attributes'].get(k)
            if value['status']=='estimated' and (previous is None or previous['status']!='estimated' or value['std']<previous['std']):
                old['attributes'][k]=copy.deepcopy(value)
        if new['quality']>old['quality']:
            old['quality']=new['quality'];old['category']=new['category']

    def region_summary(self) -> list[dict]:
        # Callers receive detached records so editing a report cannot poison
        # the next policy decision. apply() invalidates after every execution,
        # including failed captures and movement without new observations.
        return copy.deepcopy(list(self._region_summaries().values()))

    def _region_summaries(self) -> dict:
        if self._region_summary_cache is not None:
            return self._region_summary_cache
        result=[]
        for r in self.task['regions']:
            area=sum(p['area_m2'] for p in r['samples'])
            good=sum(p['area_m2'] for p in r['samples'] if self.sample_state[p['id']]['quality'] is not None
                     and self.sample_state[p['id']]['quality']>=self.task['quality_threshold'])
            result.append(dict(region_id=r['id'],qualified_fraction=good/area,
                insufficient=good/area+1e-9<r['min_qualified_fraction'],
                states={kind:sum(self.sample_state[p['id']]['status']==kind for p in r['samples'])
                        for kind in ('unobserved','indeterminate','qualified_no_detection','qualified_detection')}))
        self._region_summary_cache={r['region_id']:r for r in result}
        return self._region_summary_cache

    def report(self) -> dict:
        gaps=[r['region_id'] for r in self.region_summary() if r['insufficient']]
        asset_gaps=[r['surface_id'] for r in self.task['regions'] if r['task_kind']=='known_asset' and
            any(self.assets.get(r['surface_id'],{}).get('attributes',{}).get(k,{}).get('status')!='estimated' for k in r['required_attributes'])]
        targets=public_copy(self.targets)
        for t in targets:
            t['status']='measured_proxy' if self._attributes_ready(t) else 'candidate'
        return public_copy(dict(schema_version='pws.bridge.v1',targets=targets,assets=list(self.assets.values()),
            region_evidence=self.region_summary(),region_gaps=gaps,attribute_gaps=asset_gaps,
            conflicts=self.conflicts,evidence_events=list(self.events),cost_s=self.cost_s,
            calibrated=False,completion_assessed=False,uncertainty_rule='best_single_measurement_no_independence_claim'))

    def _attributes_ready(self,target):
        keys=self.task['attribute_requirements'].get(target['category'],[])
        return target['category'] is not None and all(target['attributes'].get(k,{}).get('status')=='estimated' for k in keys)

    def rule_can_declare(self) -> bool:
        r=self.report()
        return not r['region_gaps'] and not r['attribute_gaps'] and not r['conflicts'] and all(self._attributes_ready(t) for t in self.targets)

    def _nominal_path_costs(self,agent:dict) -> dict:
        key=(agent['node_id'],frozenset(agent['known_blocked_edges']))
        cached=self._route_cache.get(agent['id'])
        if cached is not None and cached[0]==key:
            return cached[1]
        graph=self.task['nominal_graphs'][agent['id']]
        edges={}
        for e in graph['edges']:
            if e['edge_id'] not in agent['known_blocked_edges']:
                edges.setdefault(e['start'],[]).append(e)
        best={agent['node_id']:0.};queue=[(0.,agent['node_id'])]
        while queue:
            cost,node=heapq.heappop(queue)
            if cost>best[node]:continue
            for e in edges.get(node,[]):
                new=cost+e['time_s']
                if new<best.get(e['end'],float('inf')):
                    best[e['end']]=new;heapq.heappush(queue,(new,e['end']))
        self._route_cache[agent['id']]=(key,best)
        return best

    def action_features(self,action_id:str) -> dict:
        action=self._candidates.get(action_id)
        if action is None:
            raise ValueError('unknown public candidate')
        region=self._region_summaries()[action['region_id']]
        prior=next((p for p in self.prior['entries'] if p['component_id']==action['component_id']),None)
        agent=next(a for a in self.agents if a['id']==action['agent_id'])
        best=self._nominal_path_costs(agent)
        features=dict(schema_version='pws.bridge_features.v1',agent_id=action['agent_id'],component_id=action['component_id'],
            region_id=action['region_id'],mode=action['mode'],forward=action['forward'],
            nominal_distance_m=action['nominal_distance_m'],nominal_path_s=best.get(action['node_id']),
            region_qualified_fraction=region['qualified_fraction'],region_gap=region['insufficient'],
            prior_available=prior is not None,p_anomaly=None if prior is None else prior['p_anomaly'],
            miss_consequence_weight=None if prior is None else prior['miss_consequence_weight'],
            visits=self._visits[action_id],
            remaining_time_s=self.task['time_budget_s']-self.cost_s)
        priority=action.get('synthetic_priority',self._regions[action['region_id']].get('synthetic_priority'))
        if priority is not None:
            features['synthetic_priority']=copy.deepcopy(priority)
        return features

    def action_features_batch(self,action_ids=None) -> list[dict]:
        """Same features/order as scalar calls; shared routes run once per agent."""
        return [self.action_features(aid) for aid in (self._candidates if action_ids is None else action_ids)]
