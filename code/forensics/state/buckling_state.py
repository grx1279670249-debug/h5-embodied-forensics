"""Fact ledger for buckling observations; not the H5 probability update model."""
from collections import Counter
from forensics.evidence.buckling_contract import validate_start, validate_result
from forensics.evidence.bridge_state_contract import public_copy


class BucklingEvidenceLedger:
    def __init__(self, start):
        validate_start(start)
        self.start = public_copy(start)
        self.records = []; self.readings = {}; self.ended = False; self.cost_s = 0.

    def apply(self, result):
        validate_result(self.start['task'], result)
        ex = result['execution']
        if self.ended or ex['step_index'] != len(self.records)+1 or ex['episode_id'] != self.start['episode_id']:
            raise ValueError('complete ordered execution history required')
        if abs(self.cost_s+ex['elapsed_s']-ex['cumulative_s']) > 1e-7:
            raise ValueError('missing execution cost')
        for obs in result['observations']:
            for reading in obs['readings']:
                if reading['id'] in self.readings:
                    raise ValueError('duplicate evidence identity')
                self.readings[reading['id']] = public_copy(dict(reading,
                    modality=obs['modality'], source_record_id=obs['source_record_id']))
        self.records.append(public_copy(result)); self.ended = result['ended']; self.cost_s = ex['cumulative_s']

    def positive_cue_ids(self):
        return [key for key, r in self.readings.items()
                if r['modality']=='visual' and r['eligible'] and r['outcome']=='buckling_cue']

    def report(self, support_ids=()):
        qualified = set(); outcomes = {}; groups = Counter(); attempted = set()
        for r in self.readings.values():
            groups[r['repeat_group']] += 1
            if r['modality']=='visual' and r['geometric_status']!='out_of_view':
                attempted.add(r['patch_id'])
            if r['modality']=='visual' and r['eligible']:
                qualified.add(r['patch_id'])
                outcomes.setdefault(r['patch_id'], set()).add(r['outcome'])
        return dict(component_id='P2_C1', statement='buckling_presence',
            judgment='positive_claim' if support_ids else 'undetermined',
            support_reading_ids=list(support_ids),
            patch_evidence={p['id']:dict(
                status='qualified_local_observation' if p['id'] in qualified else
                       'indeterminate' if p['id'] in attempted else 'unobserved',
                direct_outcomes=sorted(outcomes.get(p['id'],set()))) for p in self.start['task']['patches']},
            unresolved_patch_ids=[p['id'] for p in self.start['task']['patches'] if p['id'] not in qualified],
            conflicts=[pid for pid, values in outcomes.items() if {'buckling_cue','local_no_detection'} <= values],
            internal_anomaly_reading_ids=[k for k,r in self.readings.items() if r['outcome']=='internal_abnormality'],
            evidence_reading_ids=list(self.readings), repeat_group_counts=dict(groups),
            source_groups=sorted({r['source_group'] for r in self.readings.values()}),
            interpretation='raw_evidence_ledger_no_bayesian_or_independence_claim',
            calibrated=False, posterior_assessed=False, cost_s=self.cost_s)
