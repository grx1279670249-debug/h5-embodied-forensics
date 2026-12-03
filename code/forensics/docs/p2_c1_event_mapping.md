# P2_C1事件映射首包

依据：[首包确认版](../../../任务协议/P2_C1事件映射与最小工程约束_首包确认版_v0.1.md)。仅实现确定性的空间映射与契约图例，未接入旧世界生成器、相机观察模型或H5推断。

## 输入与输出

`sim/p2_c1_event_mapping.py`为独立标准库模块。`build_public_partition`接收旧`BucklingEnv`构造阶段的公共task；不调用reset，不抽取损伤。默认保留16区域、144个小区的ID、中心及原面积元数据。

| 类型/入口 | 关键内容 | 使用边界 |
|---|---|---|
| `PublicPartition` / `PublicCell` | 检查时刻、范围、构件、周期周长、净高、小区边界/中心/面积 | 公共几何，不含事件答案 |
| `PrivateEvent` | 合成event_id、当前有效标签、标签依据、有限矩形投影代理；bar_id固定未知 | 仅生成与评价侧；不等同真实钢筋三维形状 |
| `map_private_events` / `PrivateMapping` | 逐事件正面积交叠、小区存在B、当前有效事件数、整柱存在命题 | 私有评价；不是机器人报告或停止依据 |
| `ActualFootprint` / `evaluate_actual_overlap` | 独立给定的符号实际采集范围与事件交叠 | 私有几何核查；不产生E、报告或检出概率 |
| `EstimatedFootprint.to_dict()` | 名义/估计范围、来源、误差说明、无实际覆盖保证 | 公共示意；类型不能直接替代实际足迹 |
| `locate_public_cell` | 周期u、半开边界及柱顶边缘的唯一点归属 | 公共点位查询，不代替区域存在判据 |

u是柱面周向弧长，v从柱底计0—7 m；原表面frame给出世界坐标柱底z=0.80 m。精确边界与面积输出为有理数字符串，`*_approx_m`只供绘图。原公共浮点几何中的约1e−15 m减法误差按同一已确认参数规范化，原边界在1e−12 m内核对；这不是最小损伤尺度。事件交叠不使用面积阈值，小正面积不会被删除。

同一事件跨多格仍计一次；两个私有事件同区保持两例；重复event_id直接拒绝，不能通过重复引用增加事件数。错构件、错时刻、错范围和退化/越界支撑拒绝，不悄悄裁剪。历史非当前有效事件可保留几何记录，但不增加当前存在B。`provided_event_count`与有效`event_count`分别解释。

这些类型是输入契约，不是进程安全隔离。生产策略入口仍须只接受公共字段；不得导入私有事件映射作关联真值。

## 八例与复现

在项目根运行：

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=code python3 -m forensics.scripts.p2_c1_event_mapping_delivery --output /tmp/p2_c1_mapping_examples
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 PYTHONPATH=code python3 -m pytest -q -p no:cacheprovider code/forensics/tests/test_p2_c1_event_mapping.py
```

- `public/`：公共几何及手工指定的报告示意，带名义覆盖字段。
- `private/`：事件答案、映射、实际足迹和E示意。
- `review_only/`：八例核对、SVG和HTML，**含答案，仅供审阅**。

八例/九份报告均是确定性契约示意，没有机器人采集、随机世界或传感器概率调用。示例编号可指向答案，不能将它们作为方法比较数据。整周矩形、投影完全重叠等边界检查不证明对应自然损伤在本桥可发生；矩形范围不是已批准的屈曲长度分布。

## 冻结和下一步

本包完成后以当前版本保留接口。比较准备转向共同公开历史、方法输入输出和预先声明的有限失配条件。事件尺度、位置及观测关系若需要新数值，应在一份场景/观察合同中集中定稿，不继续扩大本映射包。旧模型A仍按旧定义运行；不能把新区域B直接送入旧中心点似然并声称已经适配。
