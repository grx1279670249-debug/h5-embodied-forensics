"""Reuse the frozen executor with a private per-instance world factory.

Function globals are copied, never monkey-patched in the original module.
Only the reset constructor binding is changed; physical step and observation
admission code remain the previously frozen implementation.
"""
from __future__ import annotations
import copy,types
from forensics.sim.h5_bridge_env import WholeBridgeEnv,WholeBridgeConfig
from forensics.sim.h5_column_prior_world import ColumnPriorWorld,CONDITIONS,VERSION as WORLD_VERSION
from forensics.evidence.h5_mixed_ledger import sha,need
from dataclasses import asdict

VERSION='h5.column_inventory_prior_execution.v1'

class ColumnPriorEnv(WholeBridgeEnv):
    def __init__(self,*,condition,**kwargs):
        need(condition in CONDITIONS,'explicit private condition required')
        super().__init__(**kwargs)
        self._private_position_condition=condition
        # Identical public metadata for all private conditions and policy arms.
        self._task['position_priority_study_contract']=dict(version=VERSION,
            private_position_generation_version=WORLD_VERSION,private_condition_disclosed=False,
            weights_are_planning_priorities_not_calibrated_probabilities=True,
            base_observation_and_severe_reporting_contracts_unchanged=True)
        self._task.pop('task_sha256');self._task['task_sha256']=sha(self._task)
        self._configuration_sha=sha(dict(task=self._task,config=asdict(self.config)))

    def reset(self,*args,**kwargs):
        def world_factory(*a,**k):
            return ColumnPriorWorld(*a,condition=self._private_position_condition,**k)
        original=WholeBridgeEnv.reset
        namespace=dict(original.__globals__);namespace['WholeBridgeWorld']=world_factory
        reset=types.FunctionType(original.__code__,namespace,original.__name__,original.__defaults__,original.__closure__)
        reset.__kwdefaults__=copy.copy(original.__kwdefaults__)
        return reset(self,*args,**kwargs)
