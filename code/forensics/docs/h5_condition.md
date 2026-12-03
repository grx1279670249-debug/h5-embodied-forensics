# 条件补证最小比较原型

此分支实现已批准的P2_C1固定VV/VQ比较：同一静态参考世界中，普通视觉报告V与专项条件报告Q进入同一个概率模型。动作事前固定，没有后验选动作或取证完成声明。参数是合成开发设置。

## 模块与公开契约

- `inference/h5_condition.py`：`h5.condition_joint.v1`契约、Q概率与浮点联合推断。
- `inference/h5_condition_reference.py`：独立Decimal解析、联合支持检查及Gamma解析参照。
- `evidence/h5_condition_provenance.py`：`ConditionLedger`，V/Q独立命题与处理profile，共享一个来源状态。
- `sim/h5_condition_world.py`：静态世界上的有误差Q采样、采集通道锁和重处理缓存；不调用推断似然。
- `sim/h5_condition_env.py`：两步执行、配对随机键、完整几何质量日志与分阶段费用/失败。
- `scripts/h5_condition_delivery.py`：20组固定配对、17个定向夹具、独立数值检查、公开回放及私有描述评分。
- `scripts/h5_condition_math_checks.py`、`h5_condition_contract_checks.py`：数学边界和来源故障核查。

联合输入包含`schema_version`、`visual`（原h5.offline.v1输入）、`condition_model`及`condition_reports`。Q推断报告字段为`id/patch_id/source_group/repeat_group/modality/quality/outcome`；`modality=visual_condition`，`outcome`取`supports_condition/opposes_condition/unresolved`。Q不冒充旧qualification或屈曲报告。

账本Q报告使用命题`direct_morphology_eligibility`及`condition_outcome`字段，V沿用`buckling_presence`及R/Y。两类报告分别投影；同采集不能混用V/Q，重传、别名、重处理不会增加似然。完整目标批次未到齐时无新当前后验。

## 使用与复现

```python
from forensics.sim.h5_condition_env import ConditionSequentialEnv

env = ConditionSequentialEnv(base_visual_payload)  # 原公开基线，reports=[]
start = env.reset(seed=21000, episode_id="example")  # 仅私有仿真运行方调用
for action in ["visual_action_0004", "condition_action_0004"]:
    row = env.step({"action_id": action})
    if row["ended"]:
        break
end = env.finish()
```

同一seed、不同分支ID的首V通过私有配对键保持一致，分支账本各自隔离；后续V/Q使用不同通道命名空间。执行失败不重试，仍按预定槽位推进；私有夹具uniform覆盖以**动作槽位**为索引，不以成功捕获次数为索引。

从项目根运行，输出目录必须不存在：

```bash
PYTHONPATH=code code/forensics/.venv/bin/python -B -m forensics.scripts.h5_condition_delivery --output /tmp/h5_condition_reproduction
code/forensics/.venv/bin/python -B -m pytest -p no:cacheprovider code/forensics/tests -q
```

正式交付入口：`M3_交付记录/2026-10-21_条件补证最小比较原型/执行结果_最终/`。`独立复跑/`是完整复现；`执行结果_初次/`保留检查器误报的历史。交付目录的`复现核查.py`比较全部JSON，只排除计算墙钟时间和环境记录时间。

`natural/`与`fixtures/`分别保存public/private；`private_evaluation/`保存真值评分。推断与执行策略不读取私有评价。无图像和分项材料，不把条件报告当成直接屈曲证据；未定可能含信息，失败不是未定测量。

## 结果边界

20组是功能开发场景，未覆盖真实工程分布，也没有停止校准。此次两个观测目标在自然场景中没有真实B或M，相关机制由定向夹具检查。Brier和费用只描述这组预定输入，不用于选最优参数或宣称专项检查有效。

首次执行检查器将合法公开后验`posterior/global/source_degraded`误判为私有真值；修正为允许该数值概率、仍拒绝私有布尔状态及错误位置后完整重跑。还核对了缺失配对分母、真假夹具实际私有状态和运行器哈希。旧算法、旧输入及已交付结果均保持。
