# H5来源记录与去重层 v1

本模块在公开来源日志与冻结的h5.offline.v1计算器之间生成报告投影。它核对声明的来源关系、主运行选择和重复记录；不验证设备实际上是否拍过图，也不从新采集ID推导统计独立性。旧计算器、参数和15例输入保持不变。

## API

```python
from forensics.evidence.h5_provenance import ProvenanceLedger

ledger = ProvenanceLedger(base_payload, scope_ref="P2_C1:grid.v1", profile=profile)
receipt = ledger.receive(message_id, record)
projection = ledger.project()
snapshot = ledger.infer_snapshot()
history = ledger.snapshots()
audit = ledger.audit()
```

base_payload是合法的旧h5.offline.v1公开输入，reports必须为空。profile完整包含id、processor_id、version、config_ref、quality_basis，组合起来定义指定处理流程。接收数据采用深拷贝，调用者不能通过修改原对象覆盖已存记录。

## 记录与顺序

七类不可变记录为execution、acquisition、data、processing_request、selection、processing_result、report。具体严格字段见`evidence/h5_provenance.py`中的FIELDS与校验器；可运行实例见`fixtures/h5_provenance_v1/`。

- acquisition区分sensor/simulated/offline_assumed/unknown及captured/failed/unknown。只有明确sensor或simulated的captured记录可作为本版已声明采集根；没有像素的模拟记录不伪称保存了图像。
- 原始data连接采集；派生data连接所有父数据。缺父记录保持pending，循环记conflict，多采集根融合在本版为out_of_scope。摘要可选；相同摘要不合并两个明确不同的采集。
- processing_request先登记输入、完整profile及可选targets。targets未给时表示该请求可能产生当前任务的全部命题；给出时按scope_ref、patch_id、property_id准确限定。这样一个位置的早期处理不会阻止另一位置明确单独登记的处理。
- selection在候选处理结果/报告返回前指定同采集、同命题、指定profile下最早登记的请求。结果先后不改选。处理结果和报告不能先于其请求登记；本版依据日志登记序号约束，不借后来补填的时间戳回写先后关系。
- R/Y来自主运行的一份完整报告，不拼接跨运行结果。主运行失败或缺结果为pending，不切换到先返回或更阳性的副运行。not_assessed不是R=0；q<0.80、其他模态或不支持来源按范围外处理。

同图不同patch保留不同命题，但共享采集祖先。source_group/repeat_group原样送入旧计算器；没有新增帧级误差状态或修改E/M/C关系。

## 去重、冲突与快照

相同记录ID与相同规范内容重传，不增加记录或似然项。字段顺序及数值文本的无意义尾零不导致新身份；数值规范化不舍入。不同报告ID但同运行、同命题、同内容记作别名，不增加第二份似然。若内容不同则记逻辑报告冲突。

同记录ID或消息ID对应不同内容，保留双方及关联，不覆盖旧记录。涉及已使用记录的冲突使旧快照current=False、needs_review=True；原来的valid_at_creation及结果仍保留，不能当作当前已核实判断。

project可能返回ready、pending、conflict或out_of_scope。payload字段是可检查的候选投影，只有ready时infer_snapshot才调用概率计算器；存在阻断问题时不发布新的当前后验。没有目标报告的单纯采集失败可以保持ready空投影，但会记录失败notice；这只表示先验仍可计算，不表示取证任务完成。

相同投影复用后验缓存，重传不产生新的数值更新。缓存返回当前投影/投递计数的视图，原存储快照不改写。失败的数值结果不会因缓存命中变成current=True。

执行费用按唯一execution记录汇总，重传不重复计费。known_execution_cost_s仅是已提供费用的合计，unknown_cost_executions另列；不能把它冒充未知部分已测得的实际总成本。

## 复现

在项目根运行，输出目录必须尚不存在：

```bash
PYTHONPATH=code code/forensics/.venv/bin/python -m forensics.scripts.h5_provenance_delivery --output /tmp/h5_provenance_reproduction
code/forensics/.venv/bin/python -m pytest code/forensics/tests -q
```

2026-10-20交付包含18个明确合成的来源案例、150条记录、23个检查点和8个后验对照点；27项新测试与原438项共465项通过。案例覆盖重传、别名、同图重跑/换流程、派生、多根、主运行时序、失败、R0、低质量、真实新采集语义以及冲突快照。该结果不证明传感器真实性、相关误差校准或H5效果。

当前没有自动迁移旧M2/buckling实机流，没有向冻结15例补造采集ID，也没有自动切换处理流程、重试或修复冲突。后续批准新流程时可利用保留的完整记录设计显式重算，但新分析不能回写当时已执行的判断。残余相关模型及假象敏感性继续单独讨论。
