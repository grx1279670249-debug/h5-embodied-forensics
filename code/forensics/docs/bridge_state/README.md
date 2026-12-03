# 桥梁状态级取证环境

本环境落实2026-10-01用户批准的基础设施重建。采用4×20 m连续箱梁桥骨架、P2局部有限任务、地面与抽象空间平台，产生无图像的模拟证据。它用于开发与检验H5/H6，不是实桥、传感器精度或校准停止算法的验证。

2026-10-02晚，按用户提供图纸切换为四片小箱梁原型，默认单幅宽12.75 m、梁距3.15 m、20个支座位置。图纸尺寸、差异解释与未标注假设详见 [参考图纸原型](reference_drawings.md)。旧10 m单箱梁可用configs/bridge_state/legacy_single_cell.json运行；旧S01–S18固定回归仍使用历史几何，新示例另列，不能混用。

同日用户要求取消横坡，当前默认crossfall=0.0（平桥面），其余尺寸保留。请使用“四片小箱梁_平桥面”新版交接包及新回放；原2%版本保留为历史。

## 运行

在项目根执行，Python使用已有的 forensics/.venv。启动器根据自己的文件位置定位模块，因此也可从其他工作目录使用启动器绝对路径。

    code/forensics/.venv/bin/python code/run_bridge_state.py generate --out /tmp/bridge_generated
    code/forensics/.venv/bin/python code/run_bridge_state.py run --policy random --out /tmp/bridge_random
    code/forensics/.venv/bin/python code/run_bridge_state.py run --policy coverage --config code/forensics/configs/bridge_state/ground_core.json --out /tmp/bridge_ground
    code/forensics/.venv/bin/python code/run_bridge_state.py replay --input /tmp/bridge_random
    code/forensics/.venv/bin/python code/run_bridge_state.py evaluate --input /tmp/bridge_random
    code/forensics/.venv/bin/python code/run_bridge_state.py fixed-suite --out /tmp/bridge_fixed
    code/forensics/.venv/bin/python code/run_bridge_state.py smoke --episodes 100 --out /tmp/bridge_smoke
    PYTHONDONTWRITEBYTECODE=1 code/forensics/.venv/bin/python -m pytest code/forensics/tests -q -p no:cacheprovider

输出目录必须不存在，拒绝覆盖历史记录。generate只生成任务和私有世界；run执行完整回合；fixed-suite执行S01–S18脚本；smoke是工程冒烟测试。coverage是公开几何与历史缺口驱动的开发规则，可能错误完成，没有风险保证。

## 数据边界

每个回合的 public/ 包含 start.json、executions.jsonl、end.json；private/ 包含 truth.json、evaluation.json、supervision.jsonl、run_metadata.json。后者包含种子、误差条件和真值，不传给策略。批处理的 private_manifest.json 是私有场景清单，公开回合名仅为中性编号。

策略函数接收公开任务、先验和证据状态；runner持有环境。Python命名和白名单不构成恶意代码安全沙箱。预测只能存入 predictions，不修改证据事实。公开观测为 synthetic_state，image=null。

## 接口与模块

- sim/bridge_geometry.py：三维刚体变换、实体射线相交、连续空心箱梁、圆柱表面坐标。
- sim/bridge_tasks.py：任务范围、面积采样、公开候选与实际M2任务投影。
- sim/bridge_damage.py：私有实例、共享潜在风险、带数量分布的先验。
- sim/bridge_motion.py、bridge_agents.py：分平台图、整路径包络检查和能力参数。
- sim/bridge_observation.py：当前视场、遮挡、检测、属性及持续误差。
- sim/bridge_state_env.py：预算、执行状态、零到一条采集事件和结束语义。
- evidence/bridge_state_contract.py、bridge_state_adapter.py：版本化公开复合契约和真正M2对象的适配。
- state/bridge_state.py：只读公开契约的参考消费者、保守不确定性合并与动作特征。
- evaluation/bridge_state_eval.py：独立匹配、证据审核和分母明确的指标。

详细字段迁移见 field_mapping.md，假设见 assumptions.md，尚未实现事项见 known_limitations.md。完整验收结果保存在项目根数值模拟/重建交付/2026-10-01/，以实际生成报告为准。

## 实验使用

ground_core在任务开始前限定桥面护栏；spatial_core限定P2柱和支座；p2_mixed同时包含两类。仅地面运行p2_mixed时，无法检查的柱和支座仍保留缺口。两种任务的完成率不能直接用来声称协作算法收益。

真实病害实例与已知支座属性分别评价。支座数量已知，不加入未知裂缝计数。累计证据采用静态场景假设。先验关闭与均匀分列；数量模型独立说明；理想上限只在私有条件表中单列。

新增训练/模型选择/校准/测试清单按基础场景ID的稳定哈希划分，同一场景派生条件须沿用同一个基础ID。默认80 m原型的不同损伤布局仍共享名义几何，不得称为未见桥型泛化。模型族变化和几何变化应另建清单。
