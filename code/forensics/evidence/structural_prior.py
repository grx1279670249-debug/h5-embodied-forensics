"""结构先验输入契约，版本 structural_prior.v1（2026-09-27新增）。

**这个模块是什么**：一份"外部结构响应/损伤预测模块"与本研究之间的**输入契
约**。地震动输入经结构响应快速预测得到的分部件损伤状态概率（论文其他章节
的产出），在进入 H5 之前必须先落成这里的 ``StructuralPriorTable``——H5 只
认这个格式，不关心外部模块内部怎么算的。

**为什么需要它**：框架文档 §4.2 区分三类来源和作用（发生/数量/
位置先验、遗漏后果、检出能力），不能把同一个数字重复计入多份证据。本模块把
其中**前两条**做成显式接口：

1. ``attention_weight()``——发生概率代理 ``1-P(DS0)``，不表示目标数量。
2. ``check_requirement_scale()``——兼容方法名，实际返回归一化预期严重度代理；
   它还不是遗漏后果损失、检查门槛或停止规则。

**第三条通道（检出能力先验）明确不在本模块范围内**：那是关于传感器/现场条件
（光照、遮挡、成像质量）的先验，不是结构响应预测模型自然产出的东西。把它硬
塞进同一个数据结构，会把"结构上可能有问题"和"这里天生拍不清楚"两种来源不同
的不确定性混成一个数字，违反 §4.2 "不能把同一信息当成多份独立证据"的原则。
将来若真要引入检出能力先验，应当由传感器/前端侧单独提供，另立接口。

两个函数用于分清用途，但都派生自同一概率表，**不具有由函数拆分而来的统计
独立性**。后续M3/M4必须验证融合和决策不把同一先验重复当成独立证据，保持最低
取证要求。当前仅实现输入契约和数值代理，没有实现先验融合或停止。

**护栏**：本模块不 import 任何 ``forensics.sim`` 内容，也不持有任何真值。先验
是"任务开始前可得、允许错误的猜测"，不是观测结果；它能被后续证据推翻，但不
能替代证据（"墩底可能有损伤"不等于"墩底有损伤"）。
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

SCHEMA_VERSION = "structural_prior.v1"

# 占位损伤状态标签约定。**不是**已核实的统一标准——不同文献/规范对损伤状态
# 分级（DS）的定义和数量不一致，真实接入时必须按外部模块实际使用的分级体系
# 替换本元组，并显式声明来源。这里的五个标签只是让接口能跑起来的占位。
DAMAGE_STATE_LABELS = ("DS0", "DS1", "DS2", "DS3", "DS4")

# 占位严重度权重：DS0=无损伤到DS4=严重，线性递增。用来把"损伤状态概率分布"
# 压成一个标量式的"这个构件有多值得严格检查"。**数值是占位**，真实接入时应由
# 土木侧按后果严重度（可修复性、对通行能力的影响等）重新标定，不能沿用这里的
# 线性假设。
DEFAULT_SEVERITY_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _finite(value: float, name: str) -> None:
    import math

    if not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")


@dataclass(frozen=True)
class ComponentDamageStatePrior:
    """单个构件的损伤状态概率先验（外部预测模块产出的一份记录）。

    粒度是**构件**（墩底/支座/梁端/护栏…），不是 M2 接口里的子区域
    （``InspectionRegion``）。构件→子区域的映射由使用场景显式声明（例如
    ``evidence/schema.py::component_region_map_for_task``），本模块
    不知道也不假设这条映射规则——把映射放在场景层，是为了让"先验颗粒度粗于
    检查颗粒度"这件事在代码里可见，而不是被悄悄抹平。

    ``source`` 必须如实标注这份先验是谁给的、怎么来的（例如
    ``"placeholder_synthetic_v2"`` 或将来
    ``"chapterN_response_prediction:v2"``），便于论文里追溯每条先验的证据链。
    """

    component_id: str
    damage_state_probs: tuple[float, ...]
    damage_state_labels: tuple[str, ...] = DAMAGE_STATE_LABELS
    source: str = "placeholder_synthetic_v2"
    severity_weights: tuple[float, ...] | None = None

    def __post_init__(self) -> None:
        if not self.component_id or not self.source:
            raise ValueError("component identity and provenance are required")
        labels, probs = self.damage_state_labels, self.damage_state_probs
        if not labels or len(labels) != len(probs):
            raise ValueError("damage_state_probs must match damage_state_labels one-to-one")
        if len(set(labels)) != len(labels):
            raise ValueError("damage state labels must be unique")
        if "DS0" not in labels:
            raise ValueError("the no-damage state must be explicitly labeled DS0")
        if self.severity_weights is None and labels[0] != "DS0":
            raise ValueError("reordered states require explicit severity_weights")
        for value in probs:
            _finite(value, "damage_state_probs")
            if not 0.0 <= value <= 1.0:
                raise ValueError("every damage state probability must lie in [0, 1]")
        if not abs(sum(probs) - 1.0) < 1e-6:
            raise ValueError("damage state probabilities must sum to 1")
        weights = self.effective_severity_weights()
        if len(weights) != len(probs):
            raise ValueError("severity_weights must match the damage state distribution")
        for value in weights:
            _finite(value, "severity_weights")
            if value < 0:
                raise ValueError("severity weights must be nonnegative")
        if max(weights) <= 0:
            raise ValueError("at least one severity weight must be positive")

    def effective_severity_weights(self) -> tuple[float, ...]:
        """返回实际使用的严重度权重：未显式提供时按标签数量线性生成占位权重。"""
        if self.severity_weights is not None:
            return self.severity_weights
        n = len(self.damage_state_probs)
        if n == len(DEFAULT_SEVERITY_WEIGHTS):
            return DEFAULT_SEVERITY_WEIGHTS
        if n == 1:
            return (1.0,)
        return tuple(i / (n - 1) for i in range(n))

    def attention_weight(self) -> float:
        """发生概率代理：这个构件存在名义损伤的概率，不是目标数量。

        定义为 ``1 - P(无损伤)``，即"至少存在某种程度损伤"的边际概率。取值
        [0,1]，越大表示越该优先去看。**它只影响注意力分配**（先去哪里），不
        改变任何观测结果，也不能被当作"这里有损伤"的结论。
        """
        return 1.0 - self.damage_state_probs[self.damage_state_labels.index("DS0")]

    def check_requirement_scale(self) -> float:
        """兼容方法名：归一化预期严重度代理，范围[0,1]。

        不等于工程遗漏损失、必检要求或停止阈值；到这些量的映射尚未实现。
        与attention使用同一分布，不能将两者相乘当作独立证据。低值不能自动
        减免最低取证要求，实际融合和停止由后续M3/M4处理。
        """
        weights = self.effective_severity_weights()
        total = sum(p * w for p, w in zip(self.damage_state_probs, weights))
        return total / max(weights)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ComponentDamageStatePrior":
        values = dict(data)
        values["damage_state_probs"] = tuple(values["damage_state_probs"])
        values["damage_state_labels"] = tuple(values["damage_state_labels"])
        if values.get("severity_weights") is not None:
            values["severity_weights"] = tuple(values["severity_weights"])
        return cls(**values)


@dataclass(frozen=True)
class StructuralPriorTable:
    """一个任务的全部构件级先验，任务开始前由 System Two 翻译后冻结。"""

    task_id: str
    priors: tuple[ComponentDamageStatePrior, ...] = field(default_factory=tuple)
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != SCHEMA_VERSION or not self.task_id:
            raise ValueError("unsupported schema version or missing task identity")
        ids = [p.component_id for p in self.priors]
        if len(ids) != len(set(ids)):
            raise ValueError("component priors must be unique within a task")

    def for_component(self, component_id: str) -> ComponentDamageStatePrior | None:
        """按构件id取先验；没有这个构件的先验时返回 None（不是默认值）。

        返回 None 而不是填一个中性默认值，是为了让调用方**显式**决定"没有先验
        时怎么办"（跳过？转人工？用人工表对照？），而不是被静默塞进一个看起来
        合理、实际未经声明的数字。
        """
        for prior in self.priors:
            if prior.component_id == component_id:
                return prior
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "task_id": self.task_id,
            "priors": [p.to_dict() for p in self.priors],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "StructuralPriorTable":
        values = dict(data)
        values["priors"] = tuple(
            ComponentDamageStatePrior.from_dict(p) for p in values["priors"]
        )
        return cls(**values)


def region_attention_weights(
    table: StructuralPriorTable,
    component_region_map: dict[str, tuple[str, ...]],
) -> dict[str, float | None]:
    """把构件级"注意力先验"扇出到子区域级（通道一）。

    ``component_region_map`` 由**调用方显式声明**（哪个构件对应哪些子区域），
    本模块不推断、不假设一条通用映射规则。未在此表中出现的构件（即没有先验）
    对应 ``None``——如实表示"这里没有先验"，而不是 0.0（0.0 会被误读成
    "先验认为这里没损伤"，两者含义完全不同）。
    """
    return {
        region_id: (
            prior.attention_weight() if (prior := table.for_component(component_id)) else None
        )
        for component_id, region_ids in component_region_map.items()
        for region_id in region_ids
    }


def region_check_requirement_scales(
    table: StructuralPriorTable,
    component_region_map: dict[str, tuple[str, ...]],
) -> dict[str, float | None]:
    """把构件级"检查要求先验"扇出到子区域级（通道二）。

    与 ``region_attention_weights`` 分别表达用途，不表示统计独立；当前返回
    预期严重度代理而不是已经实现的停止门槛。缺先验同样返回 ``None``。
    """
    return {
        region_id: (
            prior.check_requirement_scale() if (prior := table.for_component(component_id)) else None
        )
        for component_id, region_ids in component_region_map.items()
        for region_id in region_ids
    }
