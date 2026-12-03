# 第5章顺序采集与概率更新试点

此分支把真实执行的模拟动作、采集身份、主处理选择与原概率基线连接起来。动作序列固定，后验不控制动作，结束不代表完成声明。仍是状态级模拟，没有照片、实机或工程标定。

## 模块与API

- `sim/h5_reference_world.py::ReferenceWorld`：按已确认中心先验生成静态S/F、Gamma强度、B/E/M/C；显式采样资格与分类通路。`observe()`只返回公开R/Y；`snapshot()`是私有审计入口。
- `sim/h5_sequential_env.py::SequentialEnv`：复用旧公开几何、移动图和费用模型，不调用旧世界生成器或旧观察器。按执行阶段即时向原`ProvenanceLedger`发送记录。
- `scripts/h5_sequential_delivery.py`：固定输入及方案，执行10个自然开发回合、10个定向执行夹具和10个来源合同变体，保存公私记录及独立重算。

```python
from forensics.sim.h5_sequential_env import SequentialEnv

env = SequentialEnv(base_payload)  # 原中心模型，reports必须为空
start = env.reset(seed, episode_id="episode_0000")
for _ in range(3):
    record = env.step({"action_id": "visual_action_0004"})
    if record["ended"]:
        break
end = env.finish()
```

正式试点输入绑定旧公开fixture的SHA，结构先验不由新世界真值生成。环境支持完整144位置和两个声明动作0004/0001，中心模型参数保持。`SequentialConfig`仅允许32动作/600秒内的动作或预算上限，用于明确的边界夹具。reset的真值/均匀随机数覆盖仅供私有runner测试，step不接受这些字段。

## 顺序与范围

成功捕获后创建一个采集根与data，计算全部144位置的公开几何质量，冻结全部`observed且q≥0.80`目标，登记request和全部selection，随后才调用私有观察器。处理完成记录在目标报告之前交付；一次采集的全部目标报告到齐后才发布动作快照。

默认0004的目标是`r00:s1_1`与`r00:s2_1`，实际q约0.80773和0.81412，保持原数值。其余142位置保留质量/几何日志和缺口，不送入当前参考质量似然。0001没有模型内目标，不建立空targets请求或伪造R0。

执行ID预分配，阶段日志即时记账；原来源契约中的最终execution费用只登记一次。早期采集根引用尚待登记的执行ID时允许pending。捕获前失败没有成功采集根；采集尝试失败有failed根但无有效data；捕获成功后处理预算不足保留采集、data、主请求及selection，无报告、无新的当前后验。

来源使用回合局部别名`visual_0`，完整原来源ID映射保留。新capture不重置E/M/C，不证明无条件独立。重传或同capture同位置的同流程重处理不重抽观察随机数。

`step().provenance_snapshot`是该动作结束时返回的历史视图。后续发生冲突时，当前性以`ledger.snapshots()`或`infer_snapshot()`为准；旧文件中的当时current标记不回写。全部完整日志和有限分析视图分别保留，ready只说明当前投影可计算，不说明整柱已充分检查。

## 复现与产物

从项目根执行，输出目录必须不存在：

```bash
PYTHONPATH=code code/forensics/.venv/bin/python -m forensics.scripts.h5_sequential_delivery --output /tmp/h5_sequential_reproduction
code/forensics/.venv/bin/python -m pytest code/forensics/tests -q
```

自然开发种子固定为20000—20009，每回合预定0004三次。夹具与自然运行分开，故障注入不构成误差率样本。所有方案先落盘，再生成世界；无结果择优、无自动补跑。

- `natural/`和`fixtures/`：各回合`public/`保存初始任务、动作记录、质量、公开报告、来源投递带、历史快照和结束信息；`private/`保存真值、随机/通路审计和夹具声明。
- `checks/`：公开日志回放、时序/费用/信息隔离，以及每个可用动作前缀的主/细化/Decimal60/80核对。
- `contract_variants/`：重传、别名、备用结果、主运行失败、缺报告、晚选择、身份冲突、未评估和低质量等明确故障变体。
- `summary.json`：动作/采集/报告计数、所有验收状态及数值差异；不输出有效确认率或停止风险。

最终交付入口为项目根`M3_交付记录/2026-10-20_第5章顺序采集接入/执行结果_最终/`。初次`执行结果/`因环境元数据误沿用离线标记而保留为历史；修正后完整重跑，公开记录与数值汇总一致。
