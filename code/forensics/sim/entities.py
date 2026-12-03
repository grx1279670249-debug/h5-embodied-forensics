"""M1 仿真的实体定义：区域、目标、遮挡物、视角。

这些是"真值"意义上的实体（位置、属性都是生成时确定的）。策略永远不能直接
读取本模块构造出的 Target/Obstacle 列表——只能通过 `env.ForensicsSimEnv.step()`
返回的、经过可见性/遮挡/质量衰减处理后的观测获取信息。真值只能由测试代码或
评估代码在回合结束后用于核对（对应护栏："隐藏真值与训练奖励单独保存，部署
策略不可读取"）。
"""

from __future__ import annotations

from dataclasses import dataclass, field

# 2026-09-22 新增（用户提出震后桥梁场景 vs 平面移动约束的讨论后）：区域的"表面
# 类型"标签。当前抽象层面（2D俯视几何，不做三维渲染/网格）里，三者的区别**只是
# 视角集合的生成方式不同**：
# - "planar"：目标铺在一个水平面上（桌面式），机器人可以围绕区域走一整圈
#   （360°环视）。对应颜色方块桌面实验。
# - "vertical"：目标分布在一个竖直面上（如梁腹板/桥墩面），机器人只能在地面上
#   沿这个面的一侧移动，从一段有限弧度范围内观察，不能绕到"面后方"。
# - "overhead"：目标分布在一个头顶面上（如桥面板底面），机器人同样只能在地面
#   一侧、仰视观察，弧度范围同样受限。
#
# **诚实声明**：在当前实现里，"vertical"和"overhead"只是语义标签，几何计算
# （FOV/遮挡/质量代理，见 visibility.py）完全相同，仅仅是视角生成时的弧度范围
# 和圆心角不同（见 generator.py::_generate_viewpoints）。这不是对真实三维遮挡
# 关系（比如仰视时的自遮挡、光照条件差异）的建模，只是把"机器人只能从地面某一
# 侧有限弧度范围内观察，不能360°包围"这条真实物理约束加入视角集合的生成规则。
# 如果将来发现这个区别本身也需要影响遮挡计算，需要回来改 visibility.py，不能
# 只在这里调参数——那种情况说明当前抽象层面本身选得不够。
SURFACE_TYPES = frozenset({"planar", "vertical", "overhead"})

# 2026-09-22新增（见上方注释）：机器人只能地面移动、视角弧度收窄的近似方式，
# 本身是"单一地面智能体够不到垂直/顶面"这个问题的一种权宜解法。
# 2026-09-23新增：按方案调整决策记录"第5章引入多智能体协同巡检仿真扩展实验"，
# 改为更诚实的建模——新增第二类"空间移动"智能体（无人机/爬壁机器人等，具体
# 是哪一种由使用者在写作时自行认领，占位参数不区分二者），与地面智能体
# （麦轮+机械臂，第6章实体验证对象）协同。"ground"是现有唯一路径，默认行为
# 不变；"spatial"是本次新增的第二类，默认关闭（见 config.py::enable_spatial_agent），
# 且**永不做真机验证**（M8只验证ground）。
AGENT_TYPES = frozenset({"ground", "spatial"})


@dataclass(frozen=True)
class Region:
    """任务开始时给定的、边界明确的有限区域（设计决策 §2.1）。

    ``surface_type`` 决定预设视角集合的生成方式，见上方模块级注释。
    """

    width: float
    height: float
    surface_type: str = "planar"

    def __post_init__(self) -> None:
        if self.surface_type not in SURFACE_TYPES:
            raise ValueError(
                f"surface_type={self.surface_type!r} 不合法，须为 {sorted(SURFACE_TYPES)} 之一"
            )

    @property
    def center(self) -> tuple[float, float]:
        return (self.width / 2.0, self.height / 2.0)

    @property
    def diagonal(self) -> float:
        return (self.width**2 + self.height**2) ** 0.5


@dataclass(frozen=True)
class Target:
    """一个待发现目标的真值。

    ``target_id`` 是仿真生成时的真值编号，仅用于评估/测试核对身份关联是否
    正确，不得作为观测的一部分返回给策略（策略只能看到按位置重合阈值关联出的
    观测编号，见 evidence 模块）。
    """

    target_id: int
    x: float
    y: float
    color: str
    shape: str
    radius: float


@dataclass(frozen=True)
class Obstacle:
    """制造遮挡关系的障碍物真值（用于场景B"必须换视角才能确认"）。"""

    obstacle_id: int
    x: float
    y: float
    radius: float


@dataclass(frozen=True)
class Viewpoint:
    """预设视角集合中的一个视角。

    占位版本用"围绕区域一圈的等角度环视点"生成（见 config.viewpoints_per_region
    的注释），不代表真实机械臂姿态离散化方式，待手动演示/M3 Pro 重新设计。

    ``agent_type``（2026-09-23新增）标注这个视角属于哪一类智能体：
    - ``"ground"``：地面智能体（麦轮+机械臂），H5/H6主线、第6章实体验证对象。
    - ``"spatial"``：空间移动智能体（无人机/爬壁机器人等），仅第5章独立扩展
      实验使用，参数显式更弱/更贵（见 config.py 对应字段），永不做真机验证。
    动作空间因此从"选一个 viewpoint_id"扩展为"选一个 (agent_type, viewpoint_id)
    对"——但 viewpoint_id 本身仍在各自智能体的视角列表内部编号，不跨智能体
    唯一，调用方按 agent_type 区分列表（见 Layout.viewpoints_by_agent）。
    """

    viewpoint_id: int
    x: float
    y: float
    heading_rad: float  # 朝向区域中心的角度（弧度）
    fov_deg: float
    max_range: float
    agent_type: str = "ground"


@dataclass
class Layout:
    """一次回合的完整真值布局：区域 + 目标 + 障碍物 + 预设视角集合。

    这是"随机布局"的最小单位，对应 M1 交付要求的"开发数据清单（若干种随机
    布局）"——每次调用 generator.generate_layout() 产出一个 Layout。
    """

    region: Region
    targets: list[Target]
    obstacles: list[Obstacle]
    viewpoints: list[Viewpoint]  # 地面（"ground"）智能体的预设视角集合，2026-09-23前的唯一路径
    rng_seed: int | None = field(default=None)
    # 2026-09-22 新增：hotspot分布模式下的热点中心真值（uniform模式下为空列表）。
    # 这是真值的一部分——只用于评估/测试核对"先验陈述的热点位置"和"实际热点
    # 位置"是否一致，未来做 M3 先验注入实验时可能会用到；策略/System Two 不应
    # 该读取这个字段，只能读取用户提供的、可能不准确的"先验材料"。
    hotspot_centers: list[tuple[float, float]] = field(default_factory=list)
    # 2026-09-23新增：空间移动智能体（"spatial"）的预设视角集合。默认为空
    # 列表——仅当 SimConfig.enable_spatial_agent=True 时由 generator 填充
    # （第5章独立扩展实验，不影响现有单智能体行为，见方案调整决策记录对应
    # 条目）。为空代表"本回合未启用多智能体扩展"，不代表空间智能体本回合
    # 无可用视角。
    spatial_viewpoints: list[Viewpoint] = field(default_factory=list)

    def viewpoints_for(self, agent_type: str) -> list[Viewpoint]:
        """按 agent_type 取对应的预设视角集合。

        供 env/评估代码统一按 (agent_type, viewpoint_id) 寻址，不必各处重复
        写 `if agent_type == "ground": layout.viewpoints else: layout.spatial_viewpoints`
        这种分支。``agent_type`` 必须是 entities.AGENT_TYPES 之一。
        """
        if agent_type == "ground":
            return self.viewpoints
        if agent_type == "spatial":
            return self.spatial_viewpoints
        raise ValueError(f"agent_type={agent_type!r} 不合法，须为 {sorted(AGENT_TYPES)} 之一")
