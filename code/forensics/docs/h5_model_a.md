# H5观察模型A与多视角执行

本分支按2026-10-25获批协议实现。既有合成结构先验与共享Gamma备选先验继续参与推断；新增的是低质量/受控照明下的完整R/Y报告，以及多视角连续运动、采集来源和多位置更新。

## 组成

| 模块 | 职责 |
|---|---|
| inference/h5_model_a_contract.py | 独立A版本、公开输入校验、四组噪声与质量/照明范围 |
| inference/h5_model_a.py | 主/加严浮点推断，保留静态E/M、共享C、混合先验与全部144位置输出 |
| inference/h5_model_a_reference.py | 不调用生产似然的60/80位正积分和最多4观测位置的解析参照 |
| sim/h5_model_a_geometry.py | 402动作、公共增广图、物理长度寻路、固定8步序列、几何检查 |
| sim/h5_model_a_world.py | 私有静态世界与逐采集/位置的参考或噪声通路，保留随机审计 |
| sim/h5_model_a_env.py | 距离计费、执行阶段、预算/障碍停点、报告批次及pending |
| evidence/h5_model_a_provenance.py | 不可变采集来源、完整主批次、非主重处理去重、配置绑定 |
| scripts/h5_model_a_design.py | 预声明场景、噪声/照明派生、数学输入与旧输入适配 |
| scripts/h5_model_a_checks.py | 隔离高精度核查、实现签名缓存、CPU/内存/单输入时间上限 |
| scripts/h5_model_a_math_delivery.py | 全联合核、无信息端点和数学恒等式验收 |
| scripts/h5_model_a_delivery.py | 冻结执行清单、开发运行、私有评价、公开回放与逐前缀核对 |

## 语义

- 模型A的rho=f(q)g同时退化资格和分类；q≤0.30或不可见不生成R/Y。g=0仅作数学检查，不是可执行照明档位。
- 同一来源C整回合共享，同位置B/E/M不因换动作而重采样。给定这些状态后，额外随机项按采集—位置独立，是已声明的合成近似。
- 原42与新增360候选只是公开机会。执行时实际可见且q>0.30的全部位置先冻结，处理后完整报告批次才发布后验。
- 移动以实际弧长计费；途中预算/障碍截断以actual_position_m为准。请求、准备、采集、处理按实际阶段收费，不按位置重复收费。
- 后续同数据重处理留在审计但不增加证据；主处理目标必须事前完整选定，后续请求不能扩大冻结目标。身份关联仍为理想离散patch绑定，尚不代表关联已标定。
- 捕获后处理不足保留pending，无新当前后验；无目标的处理检查pending由执行层单列，不伪造空targets请求。
- 所有行动事先固定，输出不是工程确认。预算/序列结束不等于任务完成，完整反馈选择、停止校准和H5效果仍按后续计划完成。

## 运行

依赖列于`requirements-h5-model-a.txt`。推荐固定线程和字节码设置；输出目录必须不存在，原输入哈希必须匹配。

```bash
env PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 code/forensics/.venv/bin/python -B -m forensics.scripts.h5_model_a_delivery --phase execution --output /tmp/h5_model_a_reproduction
env PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 code/forensics/.venv/bin/python -B -m forensics.scripts.h5_model_a_delivery --phase numerics --output /tmp/h5_model_a_reproduction
```

第一阶段先冻结全部计划再生成世界；第二阶段要求128个顶层开发/夹具项已完成，且源码/依赖保持冻结。独立数值比较包括空历史和全部完整动作前缀；合法输入计算失败不能被当作普通pending跳过。

数值核查的8 CPU小时是开发审核预算，不是在线决策时限。60/80位及细分参照不要求部署逐步运行。每输入全部参照路径共享300秒墙钟上限，数值进程设4 GiB硬内存上限；独立参照模块常驻，仅复用按精度隔离的纯数学节点/面积幂，不复用不同输入的似然或后验。硬中断留下inflight标记时，先核对未落账CPU，不自动从零重计预算。浮点尾概率显示下溢保留log支撑和贡献上界，不能把显示的0回灌为数学零支持。`--cpu-budget-s`可在8 CPU小时总限额内分配主批和复跑预算，不能增加总额度。

主路径修复后，可用`--reference-cache-from`读取本条运行谱系既有的完整独立参照：须逐项验证相同公开输入、相同参照源码/依赖、完整60/80/细分及所需解析结果均符合原门槛。主批与复跑不得交叉借用参照。新主/加严路径及全部比较重新运行，缓存来源摘要单列，旧CPU保留在资源总账；缓存读取不能计作一次新高精度积分。不同输入的后验不复用。

## 交付入口

[获批实施协议](../../../任务协议/H5观察模型A与多视角接入_首批实施与验收协议_确认版_v0.1.md)

[交付目录](../../../M3_交付记录/2026-10-25_H5观察模型A与多视角接入/)

实际通过状态、运行统计、失败保留与复现证据，以交付目录的验收报告和verification.json为准，不能仅凭本说明或模块存在认定完成。
