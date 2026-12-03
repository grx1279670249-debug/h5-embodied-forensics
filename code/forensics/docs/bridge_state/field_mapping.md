# 公开契约与M2迁移

采用版本化复合契约 bridge_state.v1 和 bridge_observation.v1，内嵌真正的m2.v2对象序列化。没有创建假schema或改变旧字段。新消费者与回放器读取完整复合契约；旧M2工具仍可读取单条投影，旧summarize不适用于新执行带。

| 新含义 | M2投影或侧记录 |
|---|---|
| 类别、表面局部估计位置、误差、置信度与来源 | EvidenceUnit；原类及验证器 |
| 实际采集时可得位姿 | SensorPose，basis明确估计代理 |
| 采样点当前遮挡/质量，包括零检测 | RegionObservation/SampleObservation |
| 量测属性、未知状态、复合标签、共享误差 | detection_details按真实observation_id关联 |
| 导航、采集、证据准入三态 | execution内三个独立字段 |
| 无采集行动 | execution存在，observations=[] |
| 移动/检查/姿态/采集/处理成本 | execution.cost_s，单位s |
| 时间预算和实际终止 | execution与外层ended/end_reason |
| M2.truncated | 仅保留旧动作数耗尽语义；不能单看它推断新时间预算 |
| M2.action_cost/cumulative_cost | 本次执行总秒数/累计秒数，包括过去未采集动作的成本 |
| 新重置 | 只发task、prior、agent state；没有step0观测 |
| 区域面积与曲面拓扑 | 公开task.regions/surfaces；旧SurfacePoint的uv保持米制 |
| 已知支座的属性记录 | task_kind=known_asset，独立assets报告与评价 |

新replay从execution第1步核验连续前缀，不要求每一步有观测，并核对每条M2事件的任务、来源和成本。没有候选的任务仍可保持必检区域；因为旧TaskSpec不允许空候选，此时m2_task=null且不得产生采集事件，新契约负责不足/转人工记录。

新先验bridge_prior.v1明确p_anomaly、数量分布和遗漏后果。旧DS适配只保留1-P(DS0)代理及来源，数量、空间分布和遗漏后果输出为未知，不伪造等价转换。旧损伤严重度不能直接当作遗漏后果。传入新环境的完整先验需补足已声明的新协议。

旧pws.v1与pws_features.v1保持可复现。新pws.bridge.v1是开发消费者：逐点覆盖、同表面与圆柱接缝关联、属性记录、当前阴性冲突与预测分离。新动作特征含模式、朝向、区域缺口、公开路径和先验；不调用私有sim模块。
