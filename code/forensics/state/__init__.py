"""M3 Persistent World State（``pws.v1``）。

跨次观测把 M2 证据累积成目标级与区域级状态。本包只消费 M2 公开接口，
不 import ``forensics.sim``、不读取评估真值——与 ``evidence/replay.py``
同一条边界，由 ``tests/test_pws_guardrails.py`` 锁定。

**这是 M3-a，不等于 M3 完成。** 尚未完成：关联阈值的正反例标定与 split/merge
权衡曲线（M3-b）、System Two 翻译器与人工表对照（M3-c）。停止规则属于 M4，
本包只负责如实累积证据，不判断"够不够"。
"""

from forensics.state.config import ABLATION_SWITCHES, StateConfig
from forensics.state.features import (
    FEATURE_NAMES, FEATURE_SCHEMA_VERSION, FeatureSpec, feature_dict, feature_vector,
)
from forensics.state.schema import (
    SCHEMA_VERSION, ConflictRecord, PersistentWorldState, RegionEvidence, SampleState,
    TargetHypothesis, UpdateRecord,
)
from forensics.state.update import PersistentWorldStateUpdater

__all__ = [
    "ABLATION_SWITCHES", "StateConfig",
    "SCHEMA_VERSION", "ConflictRecord", "PersistentWorldState", "RegionEvidence",
    "SampleState", "TargetHypothesis", "UpdateRecord",
    "PersistentWorldStateUpdater",
    "FEATURE_NAMES", "FEATURE_SCHEMA_VERSION", "FeatureSpec", "feature_dict", "feature_vector",
]
