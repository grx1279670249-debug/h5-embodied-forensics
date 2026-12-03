# 2026-10-14 模型修复与整桥工单

用户在核对具体几何参数、合成优先区和两侧全长护栏范围后回复“确认，动手”。本轮交付属于状态级仿真基础设施及M3任务范围落实，不是屈曲判定、风险校准或H5/H6效果实验。

## 几何版本

默认`DrawingBridgeConfig()`采用`geometry_revision="ground_tie_2026_10_14"`。地面0、下系梁中心0.2/底-0.4/顶0.8、柱底与桩顶0.8、上系梁中心3.5/底2.9/顶4.1、柱顶4.95、柱高4.15、桩底-7.2 m。柱底由下梁顶派生；显式传入冲突值会报错。地面与柱—桩界面分开，地面实体参与视线遮挡和导航碰撞。

绝对高程、埋深、关键区长度和感知/行动参数均是明确的仿真假设。图纸仅提供相应构造及截面依据，没有给出这些实测高程。图中波浪/阴影不能被当作已核实的地面线。

旧版可用`DrawingBridgeConfig(geometry_revision="legacy_2026_10_02")`，恢复柱底0.2、柱高4.75及系梁中心0.8/2.8。配置文件含显式四片梁`bridge`但没有`geometry_revision`时，CLI按历史版本加载；新增配置须写明版本。历史JSON回放使用文件内任务，不重生成旧场景。修复前另保存了Claude将柱底改成1.4的未完成状态，不能将其称为验收版。

## 任务版本及范围

- `bridge_whole_four_box_v2` / `scope="whole_bridge"`：6柱、20支座、两侧全长护栏内表面。
- 新版P2：`bridge_p2_four_box_v2`，完整柱段，共38区。
- 旧版P2：`bridge_p2_four_box_v1`，局部高度带，共22区；保留历史含义。

单柱全高四高度带×四扇区=16区。默认整桥96柱区＋20支座区＋42护栏区=158区；两侧护栏各81.2 m。每区默认3×3面积样点，1422点。不可达/遮挡区域仍保留，不能删去后宣布完整。

`task.priority_zones`及区域/候选的`synthetic_priority`记录柱底上1 m、柱顶下0.5 m、上系梁连接高度带上下各外扩0.25 m。标签只供规划，不是事件真值、后验概率或停止许可；重叠面积取并集。范围参数在`BridgeStateConfig`中可调整。

整桥运动图横跨各支承轴线；地面平台仍在桥面，不虚构到桥下的连接。空间平台仅作仿真。保留轴向离散与每边计费/失败假设；公开记录运动密度，并检查密度变化。这个检查不能替代后续M5/M7行动成本模型验证。

## 运行

在项目根运行，输出目录必须是新的：

```bash
code/forensics/.venv/bin/python -B code/run_bridge_state.py run --config code/forensics/configs/bridge_state/whole_bridge.json --policy random --seed 8100 --out /tmp/whole_bridge_new_run
code/forensics/.venv/bin/python -B code/run_bridge_state.py replay --input /tmp/whole_bridge_new_run
```

无配置CLI及默认类scope仍为P2，以保留开发入口；最终整桥工单通过上面的配置明确选择。整桥配置512动作/2400模拟秒为合成开发预算，尚未做风险校准。完整性、支座量测与整单仍分别评价；新增`per_component`、`task_tracks`、`work_order`及明确分母。评价根据私有真实执行记录与真值重新计算，不能由消费者完成标记自证；空分母为null。

## 可复现交付

源码脚本`forensics.scripts.ground_tie_delivery`提供`model/cases/smoke/sensitivity`四个阶段。进入`code/`后例如：

```bash
forensics/.venv/bin/python -B -m forensics.scripts.ground_tie_delivery model --config forensics/configs/bridge_state/whole_bridge.json --out /tmp/repair_model_new
forensics/.venv/bin/python -B -m forensics.scripts.ground_tie_delivery cases --config forensics/configs/bridge_state/whole_bridge.json --out /tmp/repair_cases_new
forensics/.venv/bin/python -B -m forensics.scripts.ground_tie_delivery smoke --config forensics/configs/bridge_state/whole_bridge.json --episodes 100 --out /tmp/repair_smoke_new
forensics/.venv/bin/python -B -m forensics.scripts.ground_tie_delivery sensitivity --config forensics/configs/bridge_state/whole_bridge.json --out /tmp/repair_sensitivity_new
```

随机短回合阶段使用8动作/240秒、每区2×2样点，旨在核对100个独立开发布局的执行、截断及回放。其预算和样点密度与正式整桥开发配置不同，结果不得作为完整工单性能或校准保证。固定理想案例用于确认跨桥实际移动与支座取得证据；未完成柱/护栏义务时仍保留移交或截断。

`repair_previews.py`从同一几何/任务生成PNG、SVG核对图。Blender交接使用每个实体的世界坐标网格，不能再重复施加frame变换。`private/`及`visualization_only.json`只供评价与人类展示，不可作为策略输入。

交付根为`数值模拟/模型修复交付/2026-10-14/`，包含before快照、SHA-256、测试XML、模型、功能回放、随机短回合与敏感性结果；历史10月2日目录保持不变。实际验证结果以该目录的交付与验收报告和结构化文件为准。
