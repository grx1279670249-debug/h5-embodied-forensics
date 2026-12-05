# H5 单柱纵筋屈曲主动取证

给定一根桥墩柱，H5 根据已经取得的观测，判断能否指出一处有直接形态证据支持的纵筋屈曲。这个仓库保存第 5 章现有的状态级仿真、证据更新与停止判断实现，以及合成多视角回放和实拍标注工具。2026 年 12 月的新研究方案与已有原型共存，正式独立校准与留出验证仍待开展。

## 损伤演化先验

**预登记复跑（2026-12-05）。** 3,000 个新世界上，默认工况中仅力学相对旧优先带平均提前 5.17 区。读远景的首区命中率提高 4.00 个百分点，首次真区平均名次却由 2.72 变为 2.89。五个预登记主要比较、修订后的 T3/T5、独立重算和 AI 盲读共位计数见[一页结论](M3_交付记录/2026-12-05_WP1复跑/一页结论.md)及[复现与验收](M3_交付记录/2026-12-05_WP1复跑/复现与验收.md)。

2026 年 12 月 5 日，WP1 将位移需求、主导方向和已取得的远景剥落接入 H5。在默认支座滑移工况，首次碰到真屈曲区的平均排序为旧优先带 5.84、仅力学先验 2.28、力学加远景 2.21。结果覆盖三个工况的 576 个配对开发世界，另有独立积分、百万世界复算、同分排序敏感性和两条规格反例。真实试验柱图版的人工核验分母为零。[实施与结果](M3_交付记录/2026-12-05_WP1损伤演化先验/实施与结果.md) · [复现与图版接口](M3_交付记录/2026-12-05_WP1损伤演化先验/复现说明.md)

## 从一组已登记的公开观测复算

在仓库根目录使用 Python 3.12。下面的回放读取 36 个合成构型的公开前端报告，按首次观测、原位复拍、侧视复拍比较冻结的 H5 判断器。每个构型含三种模态组合与三种观测分支，共输出 324 条记录。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

study='思考/H5_有噪点云与换角对照_2026-11-29'
python "$study/h5/replay.py" --root "$PWD" --reports "$study/front/reports.jsonl" --output /tmp/h5-replay-output
sha256sum /tmp/h5-replay-output/prefixes.jsonl
```

登记的输出 SHA-256 为 `c82461a135dddb66f2a6ddd5ba43b1d5a08d8307332a9719325861e0466df5e9`。冻结阈值 0.40 仅对应这套历史模型及其测区、观测配方与先验。项目的采集和计算按服务器环境执行。

```bash
PYTHONPATH=code python -m pytest -q code/forensics/tests/test_h5_column_stop.py code/forensics/tests/test_h5_prior_trust.py
```

## 代码入口

| 工作内容 | 入口 |
|---|---|
| P2 几何、损伤世界与观测执行 | [桥梁几何](code/forensics/sim/bridge_reference.py)、[公共视角与检查环境](code/forensics/sim/h5_view_inspection.py)、[仿真设置](code/forensics/configs/) |
| 实得证据、来源身份与状态 | [证据接口](code/forensics/evidence/)、[持久证据状态](code/forensics/state/) |
| 观测似然、共享误差与先验信任 | [形态证据](code/forensics/inference/h5_surface_evidence.py)、[先验更新](code/forensics/inference/h5_prior_trust.py)、[固定历史基线](code/forensics/inference/h5_fixed_history_baselines.py) |
| 阳性声明、继续、移交及截断 | [逐步更新与停止判据](code/forensics/policies/h5_column_stop.py)、[在线执行](code/forensics/policies/h5_stopped_inspection.py) |
| 采集、同历史比较、独立评分与复核 | [单柱停止试验](M3_交付记录/2026-11-22_P2_C1单柱H5停止判断/)、[同历史先验纠偏](M3_交付记录/2026-11-21_H5同历史先验纠偏/)、[评价库](code/forensics/evaluation/) |
| 合成筋形、RGB 与点云前端、光照与扬尘 | [点云与换角](思考/H5_有噪点云与换角对照_2026-11-29/)、[照明](思考/H5_明暗照明配对_2026-11-30/)、[光照与扬尘](思考/H5_光照与扬尘配对_2026-12-01/) |
| 实拍材料与人工盲标 | [图片台账及标注工具](真实多视角照片收集/图片数据使用台账/)、[实拍标注协议](任务协议/公开实拍图片的标注与验证_2026-12-03.md) |
| P2 双柱工程工况 | [仿真配置](code/forensics/configs/buckling/p2_column_engineering.json)、[P2 墩柱参数与计算依据（Word）](数值模拟/P2墩柱仿真参数说明.docx)、[运行与参数导出](code/forensics/docs/buckling/README.md) |
| 当前研究范围与工程参数 | [第 5–6 章研究方案](任务协议/第5–6章纵筋屈曲取证研究方案_2026-12-02.md)、[P2 几何范围表](任务协议/P2_C1范围与区域表_v0.4_系梁居中.md) |

## 实验材料

仓库附有模型所需的公共几何、先验、冻结阈值、匿名合成读数、小型单元测试夹具和基础 Blender 场景。完整重算旧批次的校准曲线与留出评分还需原项目保存的逐世界历史和私有评价数据。对应文件及哈希见[历史停止试验冻结清单](M3_交付记录/2026-11-22_P2_C1单柱H5停止判断/freeze.json)。离线数值夹具的 `private/` 保存人工构造的测试设计说明，推断入口只接收公开输入。

重新生成图像使用 Blender 4.5.3 / Cycles。历史光照、扬尘及实拍工具中的解释器、照片目录和外部权重路径按各自运行环境配置。照片原件、第三方模型权重及完整运行归档另行保管。各阶段文件保留原项目相对路径，部分历史文档中的项目内链接指向完整工作区。
