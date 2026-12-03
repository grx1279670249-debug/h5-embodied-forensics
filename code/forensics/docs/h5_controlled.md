# 两目标受控机制验证

本分支是成功取得两目标参考质量报告后的有限数学诊断。它不运行机器人或模拟执行器，不抽取新世界，不创建采集根，也不估计成本、停止风险或整柱Brier。

## 固定范围

完整144位置先验保留，目标为`r00:s1_1`与`r00:s2_1`。共享S/F和Gamma导致的两目标B关联、两处E/M以及一个共同C，共同构成128状态的理论边缘分布。面积始终相对于完整144位置归一化。

空历史1份、首V16份、VV256份、VQ144份，共417个数学历史。每份历史分别给I0（中心）、IM（整柱M先验为0）、IC（来源退化先验为0），共1251输入。V/Q观测表、损伤先验和E先验不变。评价权重始终为原中心G，错设参照不能按自己的权重评分。

## 模块

- `inference/h5_controlled_design.py`：冻结历史、三设置、128状态及独立Decimal生成核；`build_histories`、`profile_payload`、`build_measure`、`build_likelihoods`。
- `inference/h5_controlled_oracle.py`：`infer_finite`，用B联合正项公式和128状态直接求和，不调用Gamma积分或主推断概率核。
- `scripts/h5_controlled_risk.py`：逐态B/E损失、真实权重汇总、16类条件摘要、错误方向分解、信息增益与超额风险恒等式。
- `scripts/h5_controlled_delivery.py`：冻结输入、执行主/细化/Decimal60/80及独立有限参照，保存检查与环境。

I0的总体风险可以用后验方差计算；IM/IC及逐真状态风险必须按真实G平方损失计算。完整匹配模型在自身分布下的Brier最优性属于数学核查，不作为新算法胜出。

## 运行

从项目根运行，输出目录必须不存在：

```bash
PYTHONPATH=code code/forensics/.venv/bin/python -B -m forensics.scripts.h5_controlled_delivery --output /tmp/h5_controlled_reproduction
code/forensics/.venv/bin/python -B -m pytest -p no:cacheprovider code/forensics/tests -q
```

主交付为`M3_交付记录/2026-10-21_受控机制验证/执行结果_最终/`。首次完整运行即通过，归档为最终主运行；`独立复跑/`为同源码新目录复现。交付目录`复现核查.py`比较全部JSON，只规范化数值计算墙钟时间和环境记录时间。

## 产物

- `inputs/`：1251份仅含公开数学历史的推断输入，不含状态标签。
- `posteriors/`：每输入的四条完整计算路径及一个有限状态参照，所有异常原样保留。
- `evaluation/true_measure_*.json`与`true_likelihoods_*.json`：仅用于评价的理论状态权重和报告概率。
- `evaluation/risks_decimal*.json`：全部128逐态风险、按真实权重汇总、16类条件摘要、损失分解与风险恒等式。
- `checks/`：数值、状态/历史归一化、E=0盲区、真实证据绑定、空历史与浮点风险核对。

`action_executed=false`、`new_worlds_generated=0`是本分支的实际语义。数学历史不能回灌到已完成原型的事实账本。旧包含正常执行失败的20组均值与本次成功条件风险属于不同评价对象，不能直接相减作因果归因。
