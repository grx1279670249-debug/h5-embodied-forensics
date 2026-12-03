"""N-S/P-S/M-S wrapper over the unchanged, versioned bounded prior policy.

Only the instance-owned search weights differ.  No old module or global is
patched.  The old core records remain verbatim for N/P after stripping the
three new location metadata fields; the new hashes bind the selected map.
"""
from __future__ import annotations
from copy import deepcopy

from forensics.inference.h5_column_location_controls import (
    validate_location_controls,legacy_priority_table,variant_sha256s,digest,need)
from forensics.policies.h5_column_prior_policy import ColumnPriorPolicy,VERSION as CORE_VERSION

VERSION='h5.column_location_policy.v1'
ARMS=('N-S','P-S','M-S')
DECISION_FIELDS=('location_policy_version','location_control','location_decision_sha256')
SIDECAR_FIELDS=('location_policy_version','location_control','location_sidecar_sha256')


def strip_location_metadata(record):
    """Return the exact inherited-core record (useful for N/P equivalence QA)."""
    return {k:deepcopy(v) for k,v in record.items() if k not in set(DECISION_FIELDS)|set(SIDECAR_FIELDS)}


class ColumnLocationPolicy:
    policy_id=VERSION

    def __init__(self,task,priority_table,arm='N-S'):
        need(arm in ARMS,'location experiment accepts N-S/P-S/M-S only')
        validate_location_controls(task,priority_table)
        self.arm=arm;self._controls=deepcopy(priority_table)
        legacy=legacy_priority_table(task,priority_table)
        self._core=ColumnPriorPolicy(task,legacy,'N-S' if arm=='N-S' else 'P-S')
        # Version-locked instance adaptation: the whole choose/observe algorithm
        # and all factual/review/scheduler state remain in the inherited core.
        need(CORE_VERSION=='h5.column_inventory_bounded_prior_policy.v1','inherited core version changed')
        if arm=='M-S':
            self._core.arm=arm
            self._core._weights={tid:{pid:r['pi_M'] for pid,r in e['patches'].items()}
                                 for tid,e in priority_table['tasks'].items()}
        self._metadata=dict(schema_version=VERSION+'.control_binding',arm=arm,variant=arm[0],
            controls_sha256=priority_table['priority_sha256'],legacy_priority_sha256=legacy['priority_sha256'],
            variant_sha256=variant_sha256s(priority_table)[arm[0]],
            coverage_mode='requested_nominal_plan',inherited_policy_version=CORE_VERSION,
            control_semantics='equal-area permutation of P, not rigid translation' if arm=='M-S' else
                              'neutral location weights' if arm=='N-S' else 'engineering location weights',
            world_or_seed_inputs=False,inventory_bayes_posterior_used=False)
        self._pending_external=None;self._pending_core=None

    def _wrap(self,record,kind):
        out=deepcopy(record)
        need(out['arm']==self.arm,'inherited arm does not identify the actual control')
        out['location_policy_version']=VERSION
        out['location_control']=deepcopy(self._metadata)
        out['location_'+kind+'_sha256']=digest(out)
        return out

    def snapshot(self):return self._wrap(self._core.snapshot(),'sidecar')
    export_state=snapshot

    def choose(self,snapshot,quotes,review_state,opportunities):
        need(self._pending_external is None,'observe the accepted/rejected result before choosing again')
        core=self._core.choose(snapshot,quotes,review_state,opportunities)
        out=self._wrap(core,'decision')
        if out['status']=='chosen':
            self._pending_core=deepcopy(core);self._pending_external=deepcopy(out)
        return out

    def observe(self,step,decision):
        need(self._pending_external is not None and decision==self._pending_external,'observe must bind the complete location-control decision')
        core=self._core.observe(step,self._pending_core)
        self._pending_external=None;self._pending_core=None
        return self._wrap(core,'sidecar')
