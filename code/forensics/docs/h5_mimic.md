# H5假象先验敏感性分支

该离线分析分支只改变M的整柱总率和空间权重。原B的几何面积、结构概率、Gamma分支及条件观测表保持；原离线推断器、相关性分支、来源准入和冻结15例保持。

## 调用

```python
from forensics.inference.h5_mimic import infer_mimic
from forensics.inference.h5_mimic_reference import infer_mimic_reference

main = infer_mimic(full_payload, scenario, prefix_length=2)
reference = infer_mimic_reference(full_payload, scenario, prefix_length=2, precision=80)
```

输入为完整原`h5.offline.v1`与`h5.mimic.scenario.v1`旁置对象；完整历史和旁置对象验证后才截取前缀。公开入口绑定批准的144位置几何、q=0.80、Gamma形状1、最多两个被观测位置、每位置最多3条报告。原payload中的`column_mimic_probability=0.10`仍代表中心设置，本次生效的M先验明确由旁置对象规定并输出诊断，不能静默覆盖。

旁置字段包括`origin=offline_assumed_reports`、原文件/完整内容SHA-256、几何原文件/提取字段SHA-256、按ID排序的公开几何字段、候选`column_mimic_probability`、`profile`、全范围`weights`、`extra_residual_correlation="0"`。总率限定0.01/0.10/0.30，形状限定area/priority_tilt/inverse_priority_tilt。完整权重根据原几何按80位Decimal核查，再用于独立于B面积的M先验。

原文件字节哈希由运行器验证；无文件读取的推断器校验其格式，并验证完整payload与固定几何内容哈希。哈希和离线入口均不证明发生了新采集，不提供来源准入例外。

主路径在10%＋面积时精确调用旧推断器；其他配置仅替换局部M先验，使用原式的离散求和和一维积分。独立参照不导入主模块，按调用精度从原几何重新计算权重，以独立Decimal局部枚举和Gamma Laplace方法计算。没有新增依赖。

`calculate_with_mimic_probabilities`和`calculate_reference_with_mimic_probabilities`是显式标注的内部数学探针，消费完整位置→严格正M概率映射，用于未观测重分配和数值支持核查，不作为真实证据接入方式。

## 复现

从项目根运行，输出目录必须尚不存在：

```bash
PYTHONPATH=code code/forensics/.venv/bin/python -m forensics.scripts.h5_mimic_delivery --output /tmp/h5_mimic_reproduction
code/forensics/.venv/bin/python -m pytest code/forensics/tests -q
```

现有虚拟环境沿用`requirements-h5-offline.txt`。运行器先保存9配置与135份旁置对象，再进行1332次核心调用；另有74次旧基线复算及8次未观测权重交换探针调用。

`prior_math_checks.json`保存完整144位置的M权重/先验、四类几何分组、总率与数量分布检查；`comparisons.json`核查主/细化/60位/80位；`invariants.json`核对中心、空历史和D组；`pair_checks.json`核对六组公开配对；`effects.json`保存全部结果相对中心、固定形状总率效应、固定总率形状效应及差中之差。概率差与log证据差分列，不使用随机样本显著性语言。

旁置权重不读取R/Y、私有标签或后验。私有文件只由交付驱动检查配对关系，不传入推断器。失败保留，原严格零支持和数值失败分别记录。此试点不估计真实假象率，不选择正式r/M设置，也不评价整柱取证成功、停止风险或算法优越性。
