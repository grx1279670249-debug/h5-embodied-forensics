# forensics — M1 状态级仿真环境 + M2 证据接口 + M3 证据状态（进行中）

> **2026-10-21当前进度入口**：除下述早期M3-a基础外，[来源账本与V/Q顺序执行、联合更新](docs/h5_condition.md)及[受控机制验证](docs/h5_controlled.md)已交付。[人工任务与工程规则入口](docs/task_entry.md)（A包首包）已交付；最近完整回归1109项通过（在装有ROS的shell中运行需先`env -u PYTHONPATH`）。M3整体未完成，剩余工程任务/规则、身份关联、鲁棒方法定型及任务前System Two见[M3收口清单](../../M3收口清单与验收边界_v0.1.md)。下文旧实现命令和阶段描述保留历史/兼容语境，进度以[里程碑清单](../../具身主动取证研究里程碑计划清单.md)为准。

当前默认几何为`mid_tie_column7_2026_10_14`：桩全埋、净柱高7 m，上系梁中心对齐柱中点4.30 m（范围3.70–4.90 m）。整桥6柱＋20支座＋两侧全长护栏使用`configs/bridge_state/whole_bridge.json`，无配置CLI仍保留P2开发入口。参见[当前系梁居中说明](docs/bridge_state/midpoint_tie.md)；前三个几何版本均显式保留。

2026-10-02用户确认的平桥面保持0%横坡；当前可视化使用“埋桩_净柱高7m_系梁居中_2026-10-14”交接包。前版交接包全部保留历史，不混用其位置/回放。

2026-10-01批准的桥梁仿真重建采用独立模块，入口见 [桥梁状态级环境说明](docs/bridge_state/README.md)。新环境支持4×20 m空心连续箱梁骨架、P2有限任务、三维遮挡、分平台图、属性与相关误差、执行事件及独立评价。下文旧环境与命令保留作历史兼容说明；新环境的边界和验收以新文档及数值模拟/重建交付/2026-10-01/实际报告为准。

对应《具身主动取证研究里程碑计划清单.md》M1、M2（均已勾选），以及 M3 的两个已完成
子任务：结构先验输入契约（2026-09-27）与 Persistent World State 主体（M3-a，
2026-09-29）。进度以该清单勾选为准，本 README 不代表任何里程碑已完成——
**M3 仍未勾选**：关联阈值的正反例标定与 split/merge 权衡曲线（M3-b）、
System Two 翻译器与人工表对照（M3-c）尚未开始。

## 这是什么，不是什么

- **是**：一个状态级（非照片级渲染）的抽象仿真：给定区域内随机生成目标/障碍物/
  预设视角集合，按几何可见性+遮挡计算每次观测能看到什么，输出一份占位的
  "可靠证据单元"（EvidenceUnit）供 M3 起的 H5 模块消费。
- **不是**：不做图像渲染、不做真实检测器训练、不代表任何标定完成的数值、
  不是第4章证据接口的最终版本。

## 目录

```
forensics/
  sim/            M1：仿真环境
    config.py        全部占位参数（见下）
    entities.py       Region/Target/Obstacle/Viewpoint/Layout 真值实体
    visibility.py     FOV+遮挡几何计算 + 质量代理
    generator.py      随机布局生成器
    env.py            ForensicsSimEnv：reset()/step()/oracle()（旧M1方块场景）
    bridge_surface.py 多构件表面场景：BridgeSurfaceEnv，独立于旧M1方块场景
    structural_prior_generator.py  结构先验的占位生成器（生成阶段专用，见下）
  state/          M3-a：Persistent World State（pws.v1）
    config.py                 消融开关 + 三个语义不同的半径
    schema.py                 目标级/区域级证据状态、三态派生量、推演分支
    update.py                 更新器：M2观测事件 -> 证据状态（互为最近邻关联）
    features.py               World Model钩子1：定长特征导出（pws_features.v1）
  evidence/       M2：证据接口（m2.v2，兼容读取m2.v1单表面历史文件）
    schema.py                 ObservationEvent/TaskSpec/EvidenceUnit等——H5应依赖的唯一接口
    placeholder_detector.py   旧M1 RawDetection -> M2接口 的适配
    bridge_adapter.py         场景胶水：SurfaceStep -> M2接口；构件↔子区域映射
    replay.py                 只读回放消费者：JSON往返、任务校验、汇总统计
    structural_prior.py       结构先验输入契约（structural_prior.v1，场景无关）
  docs/
    pws_contract.md               证据状态数据字典、三态、三个半径、消融开关、WM钩子
    evidence_contract.md          公开字段语义、构件归属、旧版兼容与H5只读用法
    bridge_surface_scenario.md     多构件表面场景规格、朝向/可达性设计与四类开发样例
    structural_prior_contract.md   结构先验契约、两条通道边界、占位生成器说明
  tests/          pytest，含M1验收（100回合随机策略）、M2桥面场景与护栏回归测试
  scripts/
    run_random_policy_demo.py      手动跑几十回合看汇总统计（旧M1方块场景），非自动化测试
    run_bridge_demo.py             生成M2四类开发样例（JSONL事件+任务+单独存放的评估真值）
    run_structural_prior_demo.py   演示五种先验条件，策略输入与评估协议分开保存
```

## 多智能体协同巡检扩展（2026-09-23新增，第5章独立扩展实验）

对应方案调整决策记录"第5章引入多智能体协同巡检仿真扩展实验（集中式，地面+
空间智能体）"。默认 **关闭**（`SimConfig.enable_spatial_agent=False`），
不影响上面描述的任何现有行为。

启用后（`enable_spatial_agent=True`），`generate_layout()` 额外生成第二类
"spatial"智能体（无人机/爬壁机器人等，具体是哪一种由使用者写作时自行认领）
的预设视角集合（`Layout.spatial_viewpoints`），与地面智能体（"ground"，
`Layout.viewpoints`）的视角集合各自独立编号。`ForensicsSimEnv.step()` 新增
`agent_type` 参数（默认 `"ground"`），传 `"spatial"` 时操作空间智能体：

```python
cfg = SimConfig(enable_spatial_agent=True, spatial_viewpoints_per_region=6)
env = ForensicsSimEnv(cfg)
env.reset(seed=0)
env.step(3)                          # 地面智能体，行为与2026-09-23之前完全一致
env.step(2, agent_type="spatial")    # 空间智能体
```

空间智能体的参数（`config.py` 中 `spatial_*` 系列）**显式更弱/更贵**：更小
的视场角/量程、更高的换视角成本、更高的失败概率、观测质量额外乘以
`spatial_quality_penalty`（<1.0）的衰减系数——这是刻意设计，用来测试
"System One 是否学会只在必要时才派更贵的空间智能体去"，不代表任何真实无
人机/爬壁机器人的参数。

**边界（务必遵守）**：这是第5章**独立扩展实验**，不进入 M5 核心⚑判断点
（该判断点固定用单智能体、单证据流设定，即 `enable_spatial_agent=False`
时的行为，与 SB2G/ActiveInspect 的对比不受此扩展影响）。空间智能体
**永不做真机验证**（M8只验证地面智能体），其所有参数长期停留在"仿真假设"
状态，论文中必须显著标注，不得与地面智能体（哪怕仍是占位的）结论并列表述
为同等可信。

## 关于占位参数（重要）

用户在2026-09-22决定：**手动演示（本应现场标定可达视角集合、位置重合阈值、
最低成像质量标准、覆盖率口径这四项，见 `第一周/主任务确定与设计决策.md` §4）
往后顺延**，M1先用参数化占位跑起来。

所有占位数值集中在 `sim/config.py::SimConfig` 一个文件里，每个字段都标了
`# PLACEHOLDER` 注释并说明将来该用什么真实数据替换。**这些数值现在不代表
任何标定结论**，只是让仿真能跑起来、让M3/M4/M5的算法逻辑先有输入可用。

将来做了手动演示或接入M3 Pro真机后，预期只需要改 `config.py` 里的数值，
不需要改 `generator.py`/`visibility.py`/`env.py` 的逻辑结构。如果发现某个
占位假设的函数形式本身（不只是数值）也需要跟着换（例如遮挡计算方式），
那说明当初这里的抽象方式定错了，需要回来改逻辑，不只是改参数——这种情况
应该在手动演示后单独评估。

## M2 证据接口的定位

`evidence/schema.py`（`SCHEMA_VERSION = "m2.v2"`）是当前用户已确认"第4章格式
还没定/会变"情况下的**占位格式**，覆盖公开任务描述（`TaskSpec`）、单次观测
事件（`ObservationEvent`，含请求视角vs实际视角、执行反馈、区域采样覆盖）与
单条证据（`EvidenceUnit`）。H5（M3起）的所有代码应该只 `import` 这些类，不
直接处理 `sim/` 模块的原始输出或图像。等第4章格式确定后，预期新增一个平行
的真实检测器模块（产出同样的接口对象），H5侧代码不需要改。

2026-09-28补齐公开构件归属：每个区域带`component_id`，H5用
`component_region_map_for_task(task)`聚合同一构件的多个表面，不再依赖仿真配置。
历史v1单表面文件仍可读取，缺归属的多表面v1明确报错。详见[接口说明](docs/evidence_contract.md)。

`evidence/replay.py` 是这份接口目前唯一的"消费者参照实现"：只做 JSON 往返
与任务一致性校验（`validate_for_task`）、生成非结论性的观测汇总
（`summarize`，显式标注 `task_completion_assessed=False`），不 import 任何
`sim/` 模块、不读取 `oracle()`——这是验收条件"消费者不导入仿真模块或读取
评估真值"的落地，也是将来 M3 Persistent World State 应该复用而不是绕开的
参照边界。

### 两条并存的场景实现

- `sim/env.py::ForensicsSimEnv`（M1旧路径）：俯视方块场景，围绕区域的2D
  预设视角集合，`evidence/placeholder_detector.py` 负责适配到 M2 接口。
- `sim/bridge_surface.py::BridgeSurfaceEnv`（M2新增，2026-09-27扩展为多构件）：
  震后桥梁多构件表面场景，见 `docs/bridge_surface_scenario.md`——3D平面表面、
  离散相机位姿、独立平面遮挡物（病害之间不互相遮挡）、区域采样覆盖。
  `evidence/bridge_adapter.py` 负责适配。与旧M1方块场景互不影响、互不替代。

### 多构件、表面朝向与智能体可达性（2026-09-27新增）

每个构件由 `ComponentSurfaceSpec` 声明四件事：表面几何、**朝向**
（`vertical` 竖直面 / `horizontal_down` 水平俯拍）、**类别域**、
**哪类智能体能够到**（`accessible_agents`）。

可达性是**当前合成场景显式声明的约束**：地面车限定在桥面作业，护栏/路面由
地面智能体采集，墩身等由空间智能体采集；具体真机可达视角仍待标定。
候选生成、动作归属和当前采集三处执行该声明，防止邻近构件仅因几何可见就越权
产生证据。各智能体分别保留当前位置与运动/传感器随机流，失败保留该智能体原位；
切换调用智能体不等于从另一台机器的位置移动。空间智能体使用显式较低质量和
较高成本/失败率的合成参数，独立扩展实验边界不变。

`horizontal_down` 朝向**本轮不支持独立遮挡物**（现有遮挡求交算法写死在竖直面
的深度轴上），绑定会报错而非静默失效——这是已知缺口，见场景文档。

### 结构先验输入契约（2026-09-27新增，属M3子任务）

`evidence/structural_prior.py`（`structural_prior.v1`）+ `sim/structural_prior_generator.py`
定义了"外部结构响应/损伤预测模块"与 H5 之间的输入契约：构件级 DS0–DS4 概率
分布，扇出到子区域级的**两个用途接口**——`attention_weight()`（发生概率代理）
与 `check_requirement_scale()`（预期严重度代理，兼容方法名）。两者来自同一概率表，
函数分离不表示统计独立，也不自动证明后续融合没有重复计入。后者目前不是遗漏
损失、检查阈值或停止器。框架 §4.2 的第三条通道
（检出能力先验）**显式不在本契约范围内**，理由见
`docs/structural_prior_contract.md`。

占位生成器修订为五种条件：关闭先验、固定均匀、有噪声有效、错误先验、理想上限。
随机条件受种子控制；理想上限可编码名义真值，必须单列，不能冒充真实上游预测。
先验模式和种子留在评估侧，策略表的来源标签不提示正误。病害数映射DS仍是占位
约定，无土木损伤等级或概率校准保证。协议与限制见[先验契约](docs/structural_prior_contract.md)。

**这是 M3 的一个子任务，不等于 M3 完成**：Persistent World State 主体、
System Two 翻译器、先验融入证据状态的逻辑都尚未开始。

### Persistent World State（M3-a，2026-09-29新增）

`state/` 把 M2 观测事件跨次累积成证据状态，是 H5 的核心数据结构。完整数据字典见
[PWS契约](docs/pws_contract.md)。三件事值得单独强调：

1. **三态分离**：未观察 / 不可判定 / **合格无检出**。只有第三类是阴性证据。
   派生量按采样点逐个算，`coverage_profile()` 必须同时给 min/mean/max。
2. **`distinct_view_count`**：同一视角看 10 次仍是 1 份独立证据，10 个视角各看
   1 次才是 10 份。朴素历史投票基线分不出这两种情况。
3. **三个半径永不复用**：关联阈值 / 采样归属半径（策略侧）/ 评价匹配容差
   （评估侧，刻意不在 `StateConfig` 里）。

`state/` 与 `evidence/replay.py` 同一条边界：不 import `sim/`、不读评估真值，
由 `tests/test_pws.py` 用 AST 解析锁定（不是文本搜索——那会把文档里的说明本身
判成违规）。

为 M6 预留两个钩子，**当前无消费者**：`feature_vector()` 定长导出（27维，
全局段 21 + 动作段 6）与 `fork_hypothetical()` 推演分支（更新器拒绝把真实观测
写入分支）。动作段刻意不手算"这个动作能新覆盖多少"——那是 M6 要学的目标量。

## 护栏（本包内的具体落地）

- `env.step()` 只返回当前视角的观测，不能"偷看"其它视角（无 `peek()`/
  `preview_step()` 类接口）。
- 探测到的位置带质量相关噪声，不是真值坐标的精确透传（否则M3的位置重合
  阈值关联规则会在"完美坐标"下失去测试意义）。
- `env.oracle()` 是唯一的真值访问入口，明确注释"策略不应调用"，仅供测试/
  评估/调试脚本使用。
- 每回合有预算截断（`truncated=True`），环境本身不判断"强/弱阴性"——
  那是M4的职责，M1只负责老实生成观测。

## 运行

系统全局的 matplotlib（apt装）和本机 `~/.local` 下的 numpy 2.x 版本不兼容，
`import matplotlib` 会直接报错。为不触碰你系统/ROS环境的包版本，本目录下建了
独立虚拟环境 `.venv`（已装好 numpy/matplotlib/shapely/pytest，未纳入版本控制）。

不需要可视化时（纯sim/evidence逻辑），系统python3即可：

```bash
cd code
python3 -m pytest forensics/tests -v --ignore=forensics/tests/test_viz.py
python3 -m forensics.scripts.run_random_policy_demo --episodes 20
python3 -m forensics.scripts.run_bridge_demo --out-dir /tmp/bridge_demo
python3 -m forensics.scripts.run_structural_prior_demo
```

需要可视化时，用 `.venv` 里的python，并清空 `PYTHONPATH`（本机ROS环境变量会
污染venv的pytest插件加载，导致 `ModuleNotFoundError: No module named 'yaml'`）：

```bash
cd code/forensics
PYTHONPATH="" .venv/bin/python -m pytest ../forensics/tests -v
PYTHONPATH="" .venv/bin/python -m forensics.scripts.run_visual_demo --seed 0 --out-dir /tmp/forensics_viz
```

若 `.venv` 不存在或需要重建：

```bash
cd code/forensics
python3 -m venv .venv
.venv/bin/pip install matplotlib numpy shapely pytest
```
# 2026-10-14 当前整桥任务入口

模型已按确认的合成锚点修复，整桥6柱＋20支座＋两侧全长护栏使用`configs/bridge_state/whole_bridge.json`；默认P2开发入口保留。参见[模型修复与运行](docs/bridge_state/ground_tie_repair.md)。下面既有README中的旧几何/局部任务说明，按相应历史版本解释。

