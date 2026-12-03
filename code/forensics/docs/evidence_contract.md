# M2 公开证据接口与版本兼容

2026-09-28，当前写入版本 `m2.v2`；保留 `m2.v1` 单表面历史样例的读取和回放。
本契约是占位前端的输入边界，尚未验证第4章真实前端接入。

## 数据与用途

| 对象 | 关键字段 | 语义与边界 |
|---|---|---|
| `TaskSpec` | `task_id`, `regions`, `candidates`, 类别域、长度单位、动作预算、开发质量门槛 | 任务前已知信息；不包含目标数量、目标坐标、完整遮挡地图或未来观测 |
| `InspectionRegion` | `component_id`, `surface_id`, `region_id`, `coordinate_frame`, `samples`, `required` | 显式公开构件—表面—子区域归属；一构件允许多个表面，表面只能归属一个构件及坐标系 |
| `CandidateView` | `agent_id`, `viewpoint_id`, `pose` | 公开允许动作；智能体与视角共同标识动作 |
| `ObservationEvent` | 回合/步骤/观测编号、智能体/前端、请求与实际视角、实际位姿、采集状态、执行失败、成本及剩余预算 | 每次实际采集保留事件；空检测不丢事件；失败后观测来自被请求智能体的实际原位置 |
| `EvidenceUnit` | 类别、位置/坐标系/误差、分类置信度、质量代理、来源与事件编号 | 单次候选目标证据，不表示跨视角身份确认；不携带真值ID或调试旁路 |
| `RegionObservation` / `SampleObservation` | 区域/采样编号、状态、质量及量测依据 | `observed` 必须带质量，其余状态无质量数值；质量达标的空检测仍不等于已证明无目标 |

采样状态为 `observed`、`occluded`、`out_of_view`、`unknown`、`not_acquired`。
旧M1没有区域量测，适配器只产生 `unknown`（有声明采样点时），不依据检测结果推测覆盖。
无法由当前智能体采集的构件在新桥梁环境中保持未知；具体环境行为见[场景规格](bridge_surface_scenario.md)。

## H5 侧只读用法

```python
from forensics.evidence.replay import read_task, read_events, summarize
from forensics.evidence.schema import component_region_map_for_task

task = read_task("task.json")
mapping = component_region_map_for_task(task)
events = read_events("events.jsonl")
summary = summarize(task, events)
```

这一路径不需要 `sim/`、`BridgeSurfaceConfig` 或评估真值。映射遍历全部公开区域，
同一构件的多个表面会聚合，不能用字典覆盖前一表面，也不解析名称猜测构件归属。
`bridge_adapter.component_region_map(cfg)` 仅为生成侧旧调用保留的包装。
v2的每个局部坐标系只对应一个表面，因此检测的`coordinate_frame`也能唯一确定表面
和构件。将来若需要多个表面共享世界坐标系，应为检测补显式归属，不能直接复用此假设。

`summarize` 的 `task_completion_assessed=False`、`unique_target_count=None` 是明确边界。
检测条目数含重复观测，采样质量比例只针对离散点，不是连续覆盖、阴性证明或H5完成判定。

## v1 与 v2

- v2 每个区域必须显式带 `component_id`。`TaskSpec` 顶层的 `component_id`/`surface_id`
  仅保留旧调用兼容，不代表多构件任务的完整归属。
- v1 历史文件若只有一个表面，且与任务顶层 `surface_id` 一致，可由顶层公开
  `component_id` 唯一恢复归属；读取不会改写原文件或伪装成v2产物。
- 多表面v1记录若缺少显式归属，加载时报错，须由生成侧提供明确映射后再迁移。
  不能让H5通过导入仿真配置或猜测字符串绕过缺失信息。
- 事件可读v1/v2，已有字段的语义不变；不支持的版本报错。
- `demo_output_bridge/` 保留9月26日原样例，本轮新产物存放于9月28日交付目录。

## 实验信息隔离

公开任务、事件和先验表可进入未来H5；布局真值、先验条件名、生成种子、真实错误与
生成协议检查结果进入独立评估文件，不作为策略输入。来源标签用于追溯前端或上游模块，
不应把“这次先验是准确还是错误”提示给策略。字段检查不能替代输出可解码性与因果来源检查。

当前没有实现H5状态融合、身份关联、最低取证要求或停止规则。这些应继续由M3/M4
按计划完成，并验证先验派生量没有在更新与停止中被重复视为独立证据。
