# 实验规则与准备接口

2026-10-24首批交付。运行范围是确定性准备计算，不是已集成的巡检环境v2。完整规则见[参数表](../../../任务协议/实验规则与参数表_首批准备接口_v0.1.md)。

| 模块 | 能力 | 边界 |
|---|---|---|
| `evidence/experiment_contract.py` | 校验当前准备合同、参数单位/来源和内容摘要 | 只开放motion_math、nominal_observation；内容摘要不认证用户授权或采集真实性 |
| `sim/motion_protocol.py` | 物理折线路长、成功报价、弧长定位、连续预算截断、显式风险参数的数学查询 | 无碰撞检测、随机采样和执行环境；压力失败位置/费用/恢复未由概率接口定义 |
| `evidence/observation_conditions.py` | 候选几何条件、当前q参考支持范围、缺失状态和严格JSON校验 | 非已采集证据；光照未建模、标定/GSD缺失；不进入旧来源账本 |
| `scripts/preparation_delivery.py` | 在现有公共桥图和单柱候选上集成核查并导出 | 禁止reset/step；不生成损伤世界、报告或后验；输出必须是新目录 |

机器合同为`configs/experiment_contract/p2_c1_preparation_v1.json`。核心额外随机导航失效为0；采集错误和成像参数没有通过`ideal`开关一起清除。当前准备器不执行采集，相关参数仅保留来源和未来接口含义。

从项目根运行：

```bash
env PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1 code/forensics/.venv/bin/python -B -m forensics.scripts.preparation_delivery --output /tmp/forensics_preparation_new
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 code/forensics/.venv/bin/python -B -m pytest -p no:cacheprovider code/forensics/tests -q
```

第一个命令需要本批`protected_before.json`及合同引用的本地来源文件，缺失或哈希变化时明确报错。准备计算对整桥图使用新数学报价，并不修改旧`BridgeStateEnv.step`的逐边协议。名义参考质量支持位置仍为14/144，新的字段并未创造更多观察机会。

实际验证和剩余义务见[交付报告](../../../M3_交付记录/2026-10-24_实验规则与准备接口/交付与验收报告.md)。
