"""M1 仿真的全部可调参数。

按用户 2026-09-22 决定：手动演示（本应现场标定可达视角集合、位置重合阈值、
最低成像质量标准、覆盖率口径这四项，见 `第一周/主任务确定与设计决策.md` §4）
往后顺延，M1 先用参数化占位跑起来。

**本文件里每一个数值都是占位（PLACEHOLDER），不是标定结果。** 之后若做了手动
演示或接入 M3 Pro 真机，应当只需要改这一个文件，不需要动 generator/env/
visibility 的逻辑——这是把占位和实现分离的唯一目的。

对应关系（占位 -> 将来替换为什么）：
- viewpoints_per_region      -> 手动演示/M3 Pro 现场枚举的"可达视角集合"实际数量
- position_match_threshold   -> 手动演示正反例标定出的空间位置重合阈值
- min_quality_for_coverage   -> 手动演示场景A/C对比标定出的最低成像质量标准
- switch_cost / failure_prob -> M3 Pro 实测的换视角耗时与失败率

2026-09-23新增 `spatial_*` 系列参数（第5章多智能体协同巡检仿真扩展实验，见
方案调整决策记录对应条目）：这一类参数**不会有对应的真机标定**——空间智能体
（无人机/爬壁机器人等）永不做真机验证（M8只验证地面智能体），因此它们不在
上面"占位 -> 将来替换为什么"的对应关系中，会长期停留在"仿真假设"状态，论文
中须显著标注这一点，不得与地面智能体的（哪怕仍是占位的）参数并列表述为同等
可信。默认 `enable_spatial_agent=False`，不影响现有单智能体行为。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SimConfig:
    # ------------------------------------------------------------------
    # 区域与目标生成
    # ------------------------------------------------------------------
    region_size: tuple[float, float] = (4.0, 4.0)  # PLACEHOLDER: 有限区域的长宽（抽象单位，非米）
    min_targets: int = 1  # PLACEHOLDER
    max_targets: int = 6  # PLACEHOLDER: 手动演示执行方案建议先用2-5个方块
    min_obstacles: int = 0  # PLACEHOLDER
    max_obstacles: int = 3  # PLACEHOLDER: 制造"必须换视角才能确认"的遮挡

    target_radius: float = 0.15  # PLACEHOLDER: 目标外接圆半径，用于遮挡/可见性判定
    obstacle_radius_range: tuple[float, float] = (0.2, 0.6)  # PLACEHOLDER

    # ------------------------------------------------------------------
    # 预设视角集合
    # ------------------------------------------------------------------
    # 手动演示执行方案 §4.1 明确要求现场判断"预先枚举一套离散视角"是否可行、
    # 具体到 M3 Pro 要换成机械臂姿态+底盘位组合。本占位版本只用
    # "围绕区域一圈/沿一段弧度取点"这一种最简单的枚举方式，
    # 不假设机械臂姿态离散化的具体粒度。
    viewpoints_per_region: int = 8  # PLACEHOLDER: 视角集合的点数
    viewpoint_radius_factor: float = 1.6  # PLACEHOLDER: 视角距区域中心的距离 = region对角线/2 * 此系数
    fov_deg: float = 70.0  # PLACEHOLDER: 相机水平视场角
    max_range: float = 8.0  # PLACEHOLDER: 相机有效探测距离

    # 2026-09-22 新增：非"planar"表面类型下，视角集合只能覆盖区域中心到视角连线
    # 方向的一段弧度范围（模拟"机器人只能在地面沿墙面/顶面一侧移动，不能绕到
    # 背面"这条真实约束），不再是360°整圈。具体角度是占位，待手动演示/M3 Pro
    # 实测可达移动范围后修正。90°是一个粗略起点：假设机器人能在墙面正对方向
    # 左右各45°范围内找到落脚点，超出这个范围通常已经绕到结构侧面/背面。
    restricted_arc_deg: float = 90.0  # PLACEHOLDER: vertical/overhead 表面的可达视角弧度范围

    # ------------------------------------------------------------------
    # 跨视角身份关联（M3/M4 会用到，这里先只生成"真值位置"供未来关联规则消费）
    # ------------------------------------------------------------------
    position_match_threshold: float = 0.25  # PLACEHOLDER: 待手动演示正/反例标定，见设计决策§2.2
    # 2026-09-26: 生成布局与量测噪声不再依赖方法关联阈值。
    # 默认值保持旧默认配置的数值；调关联阈值不再改变数据。
    min_target_gap: float = 0.5  # PLACEHOLDER: 两目标边缘的最小间距
    position_noise_base: float = 0.125  # PLACEHOLDER: 标准差=本值*(1-quality)

    # ------------------------------------------------------------------
    # 成像质量代理指标与覆盖判据
    # ------------------------------------------------------------------
    # 质量代理 = 1 - 遮挡比例，再按距离和偏离视场中心角度做衰减；
    # 具体函数形式和阈值都是占位，见 sim/visibility.py。
    min_quality_for_coverage: float = 0.6  # PLACEHOLDER: 达到此质量才计入"该子区域已覆盖"
    occlusion_quality_floor: float = 0.05  # PLACEHOLDER: 严重遮挡时质量代理的下限（非0，避免除零/log问题）

    # ------------------------------------------------------------------
    # 动作代价与失败模型（模拟"相邻视角切换的模拟成本"，M1 行动项要求记录）
    # ------------------------------------------------------------------
    switch_cost_base: float = 1.0  # PLACEHOLDER: 换视角基础耗时（抽象时间单位）
    switch_cost_per_radian: float = 0.5  # PLACEHOLDER: 每弧度角度差额外耗时
    switch_failure_prob: float = 0.05  # PLACEHOLDER: 每次换视角动作失败概率（如到位失败）

    # ------------------------------------------------------------------
    # 回合与预算
    # ------------------------------------------------------------------
    max_steps: int = 20  # PLACEHOLDER: 每回合预算（动作次数上限）

    # ------------------------------------------------------------------
    # 表面类型（2026-09-22 新增，见 entities.py::SURFACE_TYPES 的说明）
    # ------------------------------------------------------------------
    surface_type: str = "planar"  # "planar" | "vertical" | "overhead"

    # ------------------------------------------------------------------
    # 目标空间分布（2026-09-22 新增）
    # ------------------------------------------------------------------
    # 默认 "uniform"：目标在区域内均匀随机分布（现有行为不变）。
    # "hotspot"：目标位置按到若干"热点中心"的距离加权采样，热点位置权重更高
    # ——用于测试 M3 结构先验注入机制（先验说"这一片区域风险更高"，能否真的
    # 改善停止判断），**不代表复现了任何真实桥梁的病害分布统计**。是否使用
    # 热点分布、热点具体怎么定义，都应该在写作中明确注明"合成分布，用于测试
    # 先验融合机制本身，不是对真实病害空间统计的建模"。
    target_distribution: str = "uniform"  # PLACEHOLDER: "uniform" | "hotspot"
    n_hotspots: int = 1  # PLACEHOLDER: hotspot模式下热点数量
    hotspot_radius_factor: float = 0.25  # PLACEHOLDER: 热点有效半径 = region对角线 * 此系数
    hotspot_weight: float = 4.0  # PLACEHOLDER: 热点内被采样到的相对权重（越大越集中）

    # ------------------------------------------------------------------
    # 多智能体协同巡检扩展（2026-09-23新增，见方案调整决策记录对应条目 +
    # 里程碑清单"第5章多智能体协同巡检仿真扩展实验"）
    # ------------------------------------------------------------------
    # 默认关闭（False）：不改变现有行为，env 仍只生成单一"ground"智能体的视角
    # 集合，M1/M2/M3现有测试与代码路径完全不受影响。仅当显式设为 True 时，
    # env 才额外生成第二类"spatial"智能体的视角集合，动作空间随之从
    # "选一个 viewpoint_id" 扩展为 "选一个 (agent_type, viewpoint_id) 对"。
    #
    # 这是**第5章独立扩展实验**的开关，不进入 M5 核心⚑判断点（H5 vs
    # SB2G/ActiveInspect 的对比固定用单智能体、单证据流设定，即本开关为
    # False 时的行为）；空间智能体**永不做真机验证**（M8只验证ground）。
    enable_spatial_agent: bool = False  # PLACEHOLDER: 第5章扩展实验开关

    # 空间智能体的视角集合规模，独立于地面智能体的 viewpoints_per_region。
    # 占位理由同上：具体数量待第5章扩展实验设计时再定，不代表任何工程结论。
    spatial_viewpoints_per_region: int = 6  # PLACEHOLDER

    # 空间智能体视角距区域中心的距离系数，与 viewpoint_radius_factor 同义但
    # 独立配置——无人机/爬壁机器人的合理观测距离与地面机器人不必相同。
    spatial_viewpoint_radius_factor: float = 1.2  # PLACEHOLDER

    # 空间智能体的可达视角弧度范围（度）。默认仍按非360°处理（无人机/爬壁
    # 机器人同样受限于"只能从结构一侧接近"这类真实约束），具体角度占位，
    # 待扩展实验设计阶段/若有真实场地条件参考时再定。与地面智能体的
    # restricted_arc_deg 独立配置，两者不必相同。
    spatial_restricted_arc_deg: float = 120.0  # PLACEHOLDER

    # 空间智能体的相机参数：占位假设视场角与量程和地面智能体不同（例如无人机
    # 悬停抖动导致有效视场角更小、爬壁机器人近距离作业导致量程更短）。具体
    # 数值不代表任何真实无人机/爬壁机器人型号的参数，纯粹用于制造"空间智能体
    # 感知能力有限"这一方向性效果，供扩展实验测试"System One 是否学会只在
    # 必要时才派更贵的空间智能体去"。
    spatial_fov_deg: float = 55.0  # PLACEHOLDER：显式小于地面智能体的 fov_deg(70)
    spatial_max_range: float = 5.0  # PLACEHOLDER：显式小于地面智能体的 max_range(8)

    # 空间智能体的质量代理衰减：在 visibility.py 计算出的基础质量之上，再乘以
    # 一个 <1 的系数，体现"同样几何条件下空间智能体成像更不稳定"（如无人机
    # 悬停抖动、爬壁机器人贴近结构表面的视角畸变）。是否需要更精细的建模
    # （例如按距离/角度分别衰减）留给扩展实验阶段评估，这里先用一个整体乘法
    # 因子占位，接口简单、易于替换。
    spatial_quality_penalty: float = 0.7  # PLACEHOLDER：<1.0，越小表示质量衰减越明显

    # 空间智能体的换视角代价：显式更高，体现"移动/悬停/附着切换比地面移动
    # 更慢或更耗能"。与地面智能体的 switch_cost_base/switch_cost_per_radian
    # 同义但独立配置。
    spatial_switch_cost_base: float = 2.5  # PLACEHOLDER：显式大于地面的 switch_cost_base(1.0)
    spatial_switch_cost_per_radian: float = 1.2  # PLACEHOLDER：显式大于地面的 switch_cost_per_radian(0.5)

    # 空间智能体的动作失败概率：显式更高（无人机定位/悬停失败、爬壁机器人
    # 附着失败等），体现"为什么不能所有区域都无脑派空间智能体去"。
    spatial_switch_failure_prob: float = 0.15  # PLACEHOLDER：显式大于地面的 switch_failure_prob(0.05)

    # ------------------------------------------------------------------
    # 随机性
    # ------------------------------------------------------------------
    seed: int | None = None

    extra: dict = field(default_factory=dict)  # 供实验脚本临时挂载而不改动此类定义
