"""M1 状态级仿真环境：POMDP 循环。

护栏（对应 M1 验收 + 项目护栏，写在这里作为强制约束，不是注释建议）：
- ``step()`` 每次动作只返回从**当前视角**能获得的观测，不允许跳转到最佳视角、
  不允许读取真值、不允许返回未来视角的信息。
- 观测里不包含 ``target_id``（那是仿真内部真值编号）；跨视角"这是不是同一个
  目标"的关联判断是 M3（Persistent World State）的职责，不是 M1 的职责——
  M1 只负责老实地按当前视角几何计算能看到什么。
- 真值只能通过 ``oracle()`` 访问，且该方法明确不用于策略决策，只用于评估/
  测试/调试核对（对应护栏"隐藏真值与训练奖励单独保存，部署策略不可读取"）。
- 每回合有预算（``cfg.max_steps``），超预算截断，不视为失败，只是"弱阴性"
  语境下的正常终止方式之一（强弱阴性判断本身是 M4 的职责）。

2026-09-23新增（第5章多智能体协同巡检仿真扩展实验，见方案调整决策记录对应
条目 + 里程碑清单）：当 ``cfg.enable_spatial_agent=True`` 时，动作空间从
"选一个 viewpoint_id"扩展为"选一个 (agent_type, viewpoint_id) 对"——
``step(viewpoint_id, agent_type="spatial")`` 操作第二类空间移动智能体
（无人机/爬壁机器人等，感知更弱、换视角更贵、失败概率更高，见
config.py::spatial_* 系列参数）。``agent_type`` 默认 ``"ground"``，因此
2026-09-23之前所有 ``env.step(vp)`` 调用点行为完全不变；``enable_spatial_agent``
默认 ``False`` 时 ``step(vp, agent_type="spatial")`` 会自然因为该智能体视角
集合为空而抛出与越界视角相同的 ``ValueError``，无需额外的特殊分支。
这是**独立扩展实验**，不进入 M5 核心⚑判断点（该判断点固定用单智能体、单
证据流设定，即本开关为 ``False`` 时的行为）。空间智能体永不做真机验证。
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

from forensics.sim.config import SimConfig
from forensics.sim.entities import AGENT_TYPES, Layout
from forensics.sim.generator import generate_layout
from forensics.sim.visibility import compute_visibility


@dataclass
class RawDetection:
    """单次观测中，对单个目标的原始探测结果（未做跨视角身份关联）。

    这是 evidence.placeholder_detector 的输入，也是将来第4章真实检测器
    应该产出的最小字段集合的占位版本。
    """

    x_est: float
    y_est: float
    color: str | None  # 质量太低时可能探测不到颜色/形状，置 None
    shape: str | None
    quality: float
    distance: float
    angle_off_center_deg: float


@dataclass
class StepResult:
    detections: list[RawDetection]
    viewpoint_id: int
    step_index: int
    cost: float
    action_failed: bool
    done: bool
    truncated: bool  # True = 因预算耗尽截断（弱阴性语境），不是"失败"
    info: dict[str, Any] = field(default_factory=dict)
    # 2026-09-23新增：本次观测来自哪一类智能体。默认"ground"，2026-09-23之前
    # 构造的StepResult语义不变（当时只有一类智能体，不需要这个字段区分）。
    agent_type: str = "ground"
    requested_viewpoint_id: int | None = None  # None表示reset初始观测


class ForensicsSimEnv:
    """最小可回放仿真环境。

    用法::

        env = ForensicsSimEnv(cfg)
        obs = env.reset(seed=0)
        result = env.step(viewpoint_id=3)
    """

    def __init__(self, cfg: SimConfig | None = None):
        self.cfg = cfg or SimConfig()
        self._layout: Layout | None = None
        self._rng: random.Random | None = None
        self._current_viewpoint_id: int | None = None  # 地面（"ground"）智能体当前所在视角
        # 2026-09-23新增：空间（"spatial"）智能体当前所在视角。未启用
        # enable_spatial_agent 时恒为 None，不影响任何2026-09-23之前的行为。
        self._current_spatial_viewpoint_id: int | None = None
        self._step_index: int = 0
        self._done: bool = False

    # ------------------------------------------------------------------
    # 公开接口
    # ------------------------------------------------------------------

    def reset(self, seed: int | None = None) -> StepResult:
        """开始新回合，返回初始观测（视角固定为0号视角，即"进入区域时的默认朝向"）。

        占位设定：初始视角固定为 viewpoints[0]，不代表任何标定结论，
        待手动演示确定"进入区域时默认朝向"是否需要单独定义。
        """
        self._layout = generate_layout(self.cfg, seed=seed)
        self._rng = random.Random(seed if seed is not None else self.cfg.seed)
        self._step_index = 0
        self._done = False
        self._current_viewpoint_id = 0
        # 2026-09-23新增：空间智能体若启用，同样从0号视角开始（同样是占位设定，
        # 不代表标定结论）；未启用时该智能体视角集合为空，此处保持None。
        self._current_spatial_viewpoint_id = 0 if self._layout.spatial_viewpoints else None
        detections = self._observe(self._current_viewpoint_id, agent_type="ground")
        return StepResult(
            detections=detections,
            viewpoint_id=self._current_viewpoint_id,
            step_index=self._step_index,
            cost=0.0,
            action_failed=False,
            done=False,
            truncated=False,
            info={
                "n_viewpoints": len(self._layout.viewpoints),
                "n_spatial_viewpoints": len(self._layout.spatial_viewpoints),
            },
            agent_type="ground",
        )

    def step(self, viewpoint_id: int, agent_type: str = "ground") -> StepResult:
        """执行"切换到 viewpoint_id 并观测"这一个动作。

        动作空间就是"预设视角集合中的一个视角编号"（M4 会在此基础上固定为
        "按预设视角顺序访问"，M6/M7 才引入更智能的动作选择，这里的 env 本身
        对动作选择方式不作任何假设）。

        2026-09-23新增 ``agent_type`` 参数（第5章多智能体协同巡检仿真扩展
        实验）：默认 ``"ground"``，与2026-09-23之前完全一致；传
        ``"spatial"`` 时操作第二类空间移动智能体，其视角编号独立计数（不与
        ``"ground"`` 共享同一个 viewpoint_id 空间），代价/失败概率/质量衰减
        使用 config.py 里独立的 spatial_* 参数。两类智能体的"当前所在视角"
        分别独立跟踪（各自的换视角代价只看自己上一次所在的视角），因为
        它们是物理上不同的实体，不会互相影响对方的位置。
        """
        if self._done:
            raise RuntimeError("回合已结束（done=True），请先调用 reset()")
        if self._layout is None:
            raise RuntimeError("尚未调用 reset()")
        if agent_type not in AGENT_TYPES:
            raise ValueError(f"agent_type={agent_type!r} 不合法，须为 {sorted(AGENT_TYPES)} 之一")

        viewpoints = self._layout.viewpoints_for(agent_type)
        n_vp = len(viewpoints)
        if not (0 <= viewpoint_id < n_vp):
            raise ValueError(
                f"viewpoint_id={viewpoint_id} 超出范围 [0, {n_vp})（agent_type={agent_type!r}）"
            )

        current_id = self._current_viewpoint_id if agent_type == "ground" else self._current_spatial_viewpoint_id
        assert current_id is not None  # reset()已为两类智能体各自初始化，只要其视角集合非空
        prev_vp = viewpoints[current_id]
        next_vp = viewpoints[viewpoint_id]
        cost = self._switch_cost(prev_vp.heading_rad, next_vp.heading_rad, agent_type=agent_type)

        failure_prob = self.cfg.switch_failure_prob if agent_type == "ground" else self.cfg.spatial_switch_failure_prob
        action_failed = self._rng.random() < failure_prob
        self._step_index += 1

        if action_failed:
            # 失败：停留在原视角，仍消耗预算和代价，返回原视角的观测（不是空观测，
            # 因为"移动失败"不等于"什么都看不到"——机器人仍站在原地）。
            detections = self._observe(current_id, agent_type=agent_type)
            new_current_id = current_id
        else:
            new_current_id = viewpoint_id
            detections = self._observe(new_current_id, agent_type=agent_type)

        if agent_type == "ground":
            self._current_viewpoint_id = new_current_id
        else:
            self._current_spatial_viewpoint_id = new_current_id

        truncated = self._step_index >= self.cfg.max_steps
        self._done = truncated  # M1 不定义"任务完成"这个语义，完成判断是 M4 的职责；
        # 这里 done 只表示"预算耗尽被迫结束"，避免和 M4 未来定义的"策略主动宣布完成"混淆。
        # 2026-09-23注：多智能体扩展下，两类智能体共享同一个回合步数预算
        # （_step_index一起计数），不是各自独立的预算——这是占位设计选择，
        # 若扩展实验发现应该分开算预算，需要回来改，不只是改参数。

        return StepResult(
            detections=detections,
            viewpoint_id=new_current_id,
            step_index=self._step_index,
            cost=cost,
            action_failed=action_failed,
            done=self._done,
            truncated=truncated,
            info={},
            agent_type=agent_type,
            requested_viewpoint_id=viewpoint_id,
        )

    def oracle(self) -> Layout:
        """仅供评估/测试使用的真值访问入口。

        任何策略实现都不应该调用这个方法——调用方需自行保证隔离
        （对应护栏：隐藏真值与训练奖励单独保存，部署策略不可读取）。
        """
        if self._layout is None:
            raise RuntimeError("尚未调用 reset()")
        return self._layout

    @property
    def n_viewpoints(self) -> int:
        if self._layout is None:
            raise RuntimeError("尚未调用 reset()")
        return len(self._layout.viewpoints)

    @property
    def n_spatial_viewpoints(self) -> int:
        """2026-09-23新增：空间智能体的预设视角数量。未启用
        enable_spatial_agent 时为0（该智能体本回合没有可用视角，调用
        ``step(vp, agent_type="spatial")`` 会因越界抛出ValueError）。"""
        if self._layout is None:
            raise RuntimeError("尚未调用 reset()")
        return len(self._layout.spatial_viewpoints)

    # ------------------------------------------------------------------
    # 内部
    # ------------------------------------------------------------------

    def _switch_cost(self, from_heading: float, to_heading: float, agent_type: str = "ground") -> float:
        diff = abs((to_heading - from_heading + math.pi) % (2 * math.pi) - math.pi)
        # 2026-09-23新增agent_type参数：空间智能体使用独立的、显式更高的
        # spatial_switch_cost_base/spatial_switch_cost_per_radian（见config.py），
        # 体现"移动/悬停/附着切换比地面移动更慢或更耗能"。默认"ground"分支
        # 与2026-09-23之前完全一致。
        if agent_type == "ground":
            return self.cfg.switch_cost_base + self.cfg.switch_cost_per_radian * diff
        return self.cfg.spatial_switch_cost_base + self.cfg.spatial_switch_cost_per_radian * diff

    def _observe(self, viewpoint_id: int, agent_type: str = "ground") -> list[RawDetection]:
        assert self._layout is not None
        # 2026-09-23新增agent_type参数：默认"ground"，行为与2026-09-23之前
        # 完全一致（白盒测试 test_no_leakage.py 直接位置调用 _observe(vp)
        # 时仍只传一个参数，落到这个默认值上）。
        vp = self._layout.viewpoints_for(agent_type)[viewpoint_id]
        detections: list[RawDetection] = []
        for target in self._layout.targets:
            others = [t for t in self._layout.targets if t.target_id != target.target_id]
            vis = compute_visibility(vp, target, others, self._layout.obstacles, self.cfg)
            if not vis.visible:
                continue
            # 质量低于此地板时，连颜色/形状都探测不到（只知道"这里有个模糊的东西"），
            # 具体地板值待手动演示标定，这里先复用 occlusion_quality_floor 作占位。
            can_classify = vis.quality > self.cfg.occlusion_quality_floor
            # 位置估计加噪：质量越低，估计误差越大。避免直接把真值位置当作"探测
            # 结果"返回——否则M3将来做"跨视角位置重合阈值关联"时会因为输入是
            # 精确真值而变得无意义（阈值判断在完美坐标下总是能对，掩盖了真实
            # 传感器噪声下该规则的实际难度）。噪声幅度是占位，待手动演示/M3 Pro
            # 实测坐标变换误差后修正。
            noise_scale = self.cfg.position_noise_base * (1.0 - vis.quality)
            x_est = target.x + self._rng.gauss(0.0, noise_scale)
            y_est = target.y + self._rng.gauss(0.0, noise_scale)
            detections.append(
                RawDetection(
                    x_est=x_est,
                    y_est=y_est,
                    color=target.color if can_classify else None,
                    shape=target.shape if can_classify else None,
                    quality=vis.quality,
                    distance=vis.distance,
                    angle_off_center_deg=vis.angle_off_center_deg,
                )
            )
        return detections
