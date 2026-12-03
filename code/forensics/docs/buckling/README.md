# 单柱屈曲三层仿真运行说明

本模块为 M3 的开发基础设施，复用当前四片小箱梁桥和 P2_C1 完整柱段。它生成私有事件、获取条件和当前观测，保存事实账本并独立评价支撑证据。协议见[三层生成与独立评价](../../../../任务协议/单柱屈曲三层生成与独立评价_v0.1.md)。

在项目根执行；输出目录必须不存在，历史记录不会覆盖。

```bash
code/forensics/.venv/bin/python -B code/run_buckling.py generate --out /tmp/buckling_world
code/forensics/.venv/bin/python -B code/run_buckling.py run --policy first_cue --out /tmp/buckling_run
code/forensics/.venv/bin/python -B code/run_buckling.py replay --input /tmp/buckling_run
code/forensics/.venv/bin/python -B code/run_buckling.py evaluate --input /tmp/buckling_run
code/forensics/.venv/bin/python -B code/run_buckling.py fixed-suite --out /tmp/buckling_fixed
code/forensics/.venv/bin/python -B code/run_buckling.py smoke --config code/forensics/configs/buckling/smoke.json --episodes 20 --policy random --out /tmp/buckling_smoke
code/forensics/.venv/bin/python -B -m pytest code/forensics/tests/test_buckling.py -q -p no:cacheprovider
```

默认配置在 `configs/buckling/default.json`。`--prior informative|uniform|miscalibrated` 改变公开先验，保持相同种子的物理世界；改变模态机会时，同动作重复编号的随机残差仍使用稳定分流。新单柱任务采用单个抽象空间平台，相机不自主操作探头；超声请求由另列的辅助执行方完成。

## P2 双柱工程参数

P2_C1 和 P2_C2 共用一组名义工况。两柱的柱径均为 1.20 m，净高 7.00 m，柱脚轴压比 0.15，地上全柱的体积配箍率为 0.567%（配置中的无量纲值为 0.00567）。[工程参数 JSON](../../configs/buckling/p2_column_engineering.json) · [取值与复算说明](../../../../数值模拟/P2墩柱仿真参数说明.docx)

单柱默认与短测配置、桥梁状态级默认与整桥配置通过 `p2_column_engineering` 引用同一个文件，路径相对于所选配置。启动时核对两根实际柱面的尺寸，并按材料和配筋计算单柱轴压力、螺旋箍中心线直径与实配体积配箍率。`generate`、`run` 和 `smoke` 会将当次使用的参数与派生量写入每个回合的 `private/p2_column_engineering.json`。这些参数描述仿真工况；屈曲事件生成和停止推断仍采用各自已登记的模型。旧预设省略该字段时沿用原工况。

## 模块职责

| 模块 | 职责 |
|---|---|
| `sim/buckling_world.py` | 静态事件、外露/内部异常/接触状态、共同误差与带噪观测 |
| `sim/buckling_env.py` | 几何、动作、预算、获取条件与实际观测释放 |
| `evidence/buckling_contract.py` | 公开版本接口、来源/语义校验与有序回放 |
| `state/buckling_state.py` | 事实、局部缺口、来源关系和冲突记录；无后验或停止校准 |
| `evaluation/buckling_eval.py` | 从私有事件及实际采集审计核对声明；不依赖消费者评分 |
| `scripts/buckling.py` | 启动器、公开策略输入、数据隔离与配置/哈希记录 |

`public/` 可以提供给策略。`private/` 包含标签、种子、条件、采集审计和评价，不属于部署输入；批次 `private_manifest.json` 也只供评价。回放消费完整执行带，包括失败和零采集步骤。

## 当前限制

首版为固定桥型、离散小区及理想位置配准的合成机制环境；没有连续钢筋几何、真实探测器、超声波场、工程阈值或风险保证。`first_cue` 仅演示首次视觉线索声明，错误声明会被评价器识别；`random` 和 `visual_sequence` 只用于工程运行。固定反例的标签覆盖是有意的功能夹具，不可将其汇总比例当算法性能。

新分支按距离计算路线中止概率；旧桥梁分支仍保持历史逐边失败协议。两套数据不能混作同一运动协议。读取当前任务和来源版本，不以旧 `pws.v1` 中视角数量的说明推定观测统计独立。

下一步是联合概率模型与更新器基线；M4 校准、M5 效果、H6 预测与规划均未由本模块完成。
