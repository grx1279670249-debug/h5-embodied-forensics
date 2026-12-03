# H5参考质量离线概率原型

此模块按已确认的简化模型计算给定公开报告历史下的后验，使用局部离散求和与一维自适应积分。它不执行动作、不生成观测、不作停止声明，也不读取私有世界。当前支持单来源visual_0、q≥0.80、Gamma形状1；独立Decimal参照限最多两个被观察位置。

## 输入与调用

`forensics.inference.h5_offline.infer(payload, refined=False)`从完整公开历史计算；`OfflineUpdater(payload).append(report)`缓存同一位置条件下的log似然，保留跨次E/M及同源C。`infer_reference(payload, precision=60或80)`由独立实现给出十进制解析参照。

输入契约见`inference/h5_contract.py`；实例在`fixtures/h5_offline_v1/public/`。数值以原始十进制字符串保存。公开范围完整覆盖144个patch；资格报告、质量和读数来自已声明的离线输入。`private/`、manifest的案例信息及来源记录仅核查驱动程序读取，不传入推断函数。

输出含局部B/E/M边缘、整柱事件概率、Z/C联合及边缘、log证据与计算诊断。数据不合法、模型范围外、数学零支持和数值失败分别返回状态；失败不删除历史或注入ε。长期极小分支可能落到浮点表示范围外，诊断保留局部下溢计数；当前绝对误差核查不提供任意尾部相对精度保证。

## 复现

在项目根运行，输出路径必须尚不存在：

```bash
code/forensics/.venv/bin/python -m pip install -r code/forensics/requirements-h5-offline.txt
PYTHONPATH=code code/forensics/.venv/bin/python -m forensics.scripts.h5_offline_delivery --output /tmp/h5_offline_reproduction
code/forensics/.venv/bin/python -m pytest code/forensics/tests -q
```

运行器不覆盖已有目录。每例每个前缀分别调用主积分、细化积分、Decimal60和Decimal80；私有标签不参与计算。保存原始结果、误差表、六组配对核查、冻结输入和源码/环境哈希。构造案例不是独立抽样样本；公开历史相同的设计允许得到完全相同的概率结果。

主积分epsabs=1e-12、epsrel=1e-10、limit=200；细化为1e-13/1e-11/400。两级后验及log证据差≤1e-9；两者分别与80位参照差≤1e-8；60/80位参照差≤1e-30。积分器误差估计与这些独立差异检查分列，不当作严格误差界或工程风险界。

## 当前交付

2026-10-19最终运行：15个设计变体、37个含空历史的前缀、148次数值路径调用，四类比较全部通过；六组配对公开输入字节相同，数值输出相同。新40项加旧398项，共438项测试通过。最终结果以项目根`M3_交付记录/2026-10-19_H5离线数值原型/数值结果_最终/`为准。

单位置连续三次阳性仍能将局部事件后验提高到约0.872，即使该公开历史对应私有无屈曲假象案例。这是模型与参数下的输出，不是识破假象的成功证据；未校准停止阈值，不能据此发布确认声明。后续需先讨论参数敏感性与可辨识性，再补齐低质量资格关系和动作/审计接入。
