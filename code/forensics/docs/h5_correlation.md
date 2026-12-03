# H5残余相关离线敏感性试点

此分支按2026-10-20用户确认的规格，固定旧公开输入，比较全四类联合报告的Dirichlet组效应。它是数学分析入口，不能作为真实/模拟采集通过来源核查的凭证。原`h5_offline`、`h5_reference`、`h5_provenance`和15例输入均保持。

## API与边界

```python
from forensics.inference.h5_correlation import infer_correlated
from forensics.inference.h5_correlation_reference import infer_correlated_reference

main = infer_correlated(full_payload, grouping, r="0.2", prefix_length=2)
reference = infer_correlated_reference(full_payload, grouping, r="0.2",
                                      prefix_length=2, precision=80)
```

完整原`h5.offline.v1`输入和完整旁置映射必须先验证，然后才截取前缀。支持r十进制字符串0、0.2、0.5、0.8及等值写法，固定q=0.80、每组最多3条、原Gamma形状1；独立参照最多两个被观测位置。r=0主路径精确调用旧推断器。其他档位局部log似然使用有序预测概率乘积，整柱聚合复用原一维积分。参照不导入主相关性模块，使用计数上升阶乘及原独立Decimal Laplace方法。

旁置对象字段：

| 字段 | 约束 |
|---|---|
| schema_version | h5.correlation.grouping.v1 |
| origin | offline_assumed_reports |
| public_input_sha256 | 原公开文件字节SHA-256；运行器对文件验证，推断器仅校验格式 |
| public_payload_sha256 | 完整payload按UTF-8、ensure_ascii=False、sort_keys=True、separators=(',', ':')、allow_nan=False的JSON内容SHA-256 |
| view | same_condition或singleton |
| reference_condition | offline_reference_q80，离线假定而非实测条件 |
| report_groups | 完整report_id→group_id映射 |

分组不得跨来源或位置；same_condition必须合并同来源同位置的全部报告，singleton必须逐条独立分组。分组名称可改变，但组划分不可依据结果改变。组的作用域限于一个完整输入，原共享B/E/M/C仍共享。严格零支持保留；非法输入、范围外、全模型零支持和数值失败分列，不重置历史或加入ε。

## 复现

从项目根执行，输出路径必须尚不存在。沿用`requirements-h5-offline.txt`的现有环境，无新增依赖。

```bash
PYTHONPATH=code code/forensics/.venv/bin/python -m forensics.scripts.h5_correlation_delivery --output /tmp/h5_correlation_reproduction
code/forensics/.venv/bin/python -m pytest code/forensics/tests -q
```

运行器先冻结30份分组旁置文件和8个配置，再计算15例×37前缀口径下的全部配置：37是15例前缀总数，每配置148次数值调用，8配置共1184次。另重新计算旧基线主路径/80位参照74次，核对基线复原和三连同类报告的未归一化多项式恒等式。

`local_kernel_checks.json`只检查85种短序列×16状态×4强度及两个额外零支持面；不构成随机场景样本。`results/`保存全部后验与数值诊断，`baseline_deltas.json`保存全部后验差，`invariants.json`记录预期不变性及D组证据平移，`pair_checks.json`核对公开配对，`summary.json`汇总失败与数值门槛。

原私有标签只由交付驱动读取配对关系，不传入推断器。后验下降不是通过条件；本试点不能估计实测相关性、错误率、停止风险或真实取证效果。
