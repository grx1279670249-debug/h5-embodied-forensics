"""M3 Persistent World State 的配置：消融开关与三个语义不同的半径。

**消融开关为什么在这里**：M5 的验收标准要求"把提升归因到具体状态维度
（覆盖/质量/冲突/先验）"。如果这些维度写死在更新逻辑里，到 M5 才想做消融
就必须改架构并重跑全部实验。因此每一维在 M3 就必须能单独关掉，且关掉后
系统仍能跑完整回合（退化成一个更笨但可运行的基线）。

**三个半径为什么必须分开**：框架§2 已经声明"评价匹配容差与策略关联阈值不混
为一个参数"。实现时发现实际需要**三个**语义不同的距离，任意两个混用都会让
统计量互相污染：

1. ``association_*``          —— 两条检测是不是同一个目标（策略侧）
2. ``sample_attribution_radius`` —— 一条检测归属到哪个采样点（策略侧，
   用于判定"合格无检出"）
3. ``eval_match_tolerance``   —— 输出与隐藏真值配对（**评估侧，不在本文件**）

第 3 个刻意不出现在 ``StateConfig`` 里：它属于评估程序，策略不得访问。若将来
有人想把它加进来，那本身就是护栏被破坏的信号。
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class StateConfig:
    """证据状态的行为开关与阈值。默认全开 = 完整 H5 状态。"""

    # ---------- 消融开关（M5 归因用）----------
    enable_coverage: bool = True
    """关闭后：区域只记"测到/没测到"，不区分未观察/不可判定/合格无检出，
    不计算有效覆盖。用于检验"三态覆盖"这一维贡献多少。"""

    enable_quality: bool = True
    """关闭后：忽略 ``quality_proxy``，任何 ``observed`` 采样点都算合格。
    用于检验"质量门槛"这一维贡献多少。"""

    enable_conflict: bool = True
    """关闭后：不记录冲突，类别直接取最近一次观测。
    用于检验"冲突显式化"这一维贡献多少。"""

    enable_cross_view: bool = True
    """关闭后：不区分"同一视角重复观测"与"不同视角各观测一次"，
    证据计数退化为检测条数。用于检验"跨视角依赖"这一维贡献多少——
    这一维正是 H5 相对朴素历史投票基线的核心差异。"""

    enable_prior: bool = True
    """关闭后：不注入结构先验（区域的 prior_* 字段保持 None）。
    注意：关闭先验 ≠ 均匀先验，两者在 M5 必须分列（见先验契约 v2）。"""

    # ---------- 半径与阈值 ----------
    association_k_sigma: float = 3.0
    """关联阈值 = k × 检测自带的 ``position_std``。

    为什么用 k·σ 而不是裸常数：框架§4.1 要求"物理目标间距、传感器位置误差和
    关联阈值分别定义"。k·σ 形式让"传感器误差"留在数据里、"关联决策"留在配置里，
    两者天然分离；看得清的观测自动用更严的阈值。标定时扫的是 k。
    **该值尚未标定**，3.0 只是让 M3-a 能跑的占位，正反例标定是 M3-b 的任务。"""

    association_floor: float = 0.02
    """关联阈值的下限（长度单位同任务）。防止 ``position_std`` 极小时阈值退化为
    0 导致同一目标必然被拆开。同样是**未标定的占位**。"""

    sample_attribution_radius: float = 0.08
    """检测归属到采样点的半径。判定"这个采样点虽然看清了但附近没有检出"时使用。

    **绝不可与 association_* 复用**：一旦复用，"合格无检出"的统计就会随关联
    阈值的选择一起漂移，M5 的先验消融与覆盖消融将无法解释。同样**未标定**。"""

    # ---------- 回合内假设 ----------
    monotone_within_episode: bool = True
    """采样点状态在回合内只升不降（step0 遮挡、step3 看清 → 记为看清）。

    依据框架§4.1"回合内跨次观测为核心，跨会话对象移动、证据过期与身份恢复仍为
    后续可选扩展"。**这是一条显式假设，不是事实**：真机上有人走过挡住相机就会
    违反它，M8 需专门核对。设为 False 时以最近一次观测为准。"""

    def describe(self) -> dict[str, object]:
        """导出配置摘要，用于实验记录——消融组必须能追溯到具体开关组合。"""
        return {
            "enable_coverage": self.enable_coverage,
            "enable_quality": self.enable_quality,
            "enable_conflict": self.enable_conflict,
            "enable_cross_view": self.enable_cross_view,
            "enable_prior": self.enable_prior,
            "association_k_sigma": self.association_k_sigma,
            "association_floor": self.association_floor,
            "sample_attribution_radius": self.sample_attribution_radius,
            "monotone_within_episode": self.monotone_within_episode,
            "calibrated": False,
        }


ABLATION_SWITCHES = (
    "enable_coverage", "enable_quality", "enable_conflict", "enable_cross_view", "enable_prior",
)
"""M5 消融实验的开关名清单。测试会遍历它逐个关闭，确保每一维都能单独停用
且系统仍可跑完整回合——这是"可归因"的前提条件。"""
