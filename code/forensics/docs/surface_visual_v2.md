# 单柱视觉报告 surface_visual.v2

一次成功采集在每个涉及的位置最多产生一条联合报告。执行事件保存采集根、动作、耗时和成败。公开报告使用下列字段。

| 字段 | 取值与用途 |
|---|---|
| schema | 标识 surface_visual.v2。旧版字符串报告按原模型读取。 |
| surface_mask / surface_extent | 九个已登记表面点的位图及 none、partial、full。登记点为小区柱面坐标范围内九个等分子区的中心，按纵向行、周向列排序。511 表示本次采集九点都通过视野、遮挡与质量检查。 |
| exposure | unknown 表示露筋未判，not_seen 表示在可判范围未见露筋，seen 表示发现露筋候选。只有 full + not_seen 产生整个登记测区的一条局部阴性观察。 |
| contour_mask / shape | 表观候选轮廓左、中、右三个登记点的可辨位图。首版保守地要求三个点全可读，才产生 cue、suspected 或 clear。clear 表示所见轮廓未给屈曲线索。其余情况是 unassessed。一个类似钢筋的假象也可能得到可读的候选轮廓，需用独立真值评价误判。 |

一条典型的“表面看全且未见露筋”记录如下。这里的零轮廓表示本次未报告可供判读的候选轮廓。

~~~json
{"schema":"surface_visual.v2","surface_mask":511,"surface_extent":"full","exposure":"not_seen","contour_mask":0,"shape":"unassessed"}
~~~

几何使用桥体、机位和指定质量门槛对九个表面点与三个轮廓点分别求视线。局部挡边保持跨次固定；候选动作的配方列出可能挡边下的可见掩码，观测服务在动作成功后才发布实现值。注册点的可见范围是状态级几何代理。一次采集的前端拒判抽一次，跨同一采集根共享。拒判仍留下已有表面掩码。实际采集失败仅留执行记录。

真实外露是位置属性。生成端通过两种条件概率描述屈曲与外露的关系，判读器另行设置假定的条件概率。表面、露筋、形态统一按一条联合似然进入 H5，重传只记一次，新增的矛盾报告保留来源。发生露筋误报时，可见轮廓由同样的光路决定。埋在混凝土里的真实屈曲不会驱动地表假轮廓的弯曲读数。超声继续使用已有局部内部异常模型。

## 正常执行入口

以下片段使用既有桥梁目录、路线、公开先验、已保存的动作读数和世界作为输入。生成端只有观察服务与独立评价可见。示例特意把实际关联与判读器假定分开。所有数字均为合成开发设置。

~~~python
from forensics.sim.h5_view_inspection import Inspection, ObservationService, make_surface_world
from forensics.sim.h5_view_opportunities import Access

column = "P2_C1"
model = dict(schema="surface_visual.v2", components=[column],
             exposure_if_buckled=0.55, exposure_if_not_buckled=0.55,
             exposure_sensitivity=0.90, exposure_specificity=0.95)
settings = dict(base_config, surface_observation=model)
world = make_surface_world(legacy_world, [column], relation=(0.70, 0.40))
access = Access(catalog, route_steps, settings, archived_options)
sensor = ObservationService(world, action_tape, settings)
run = Inspection(access, sensor, public_position_prior, settings, "B", 12663)
summary = run.run()
ledger = summary["surface_observation"]
~~~

账本分别给出每个小区的表面掩码并集、单次完整观察、发现露筋候选、完整未见、部分未见、露筋冲突和形态判读。多个部分掩码拼出的并集不会自动计作一次完整阴性。部分范围出现的露筋候选可以记为局部阳性线索。有矛盾的小区同时保留两类观察，局部露筋义务保持待复核。桥级最低巡查见证按当次成功采集且指定表面中心可见登记。局部露筋检查与屈曲形态证据各有自己的分母，整柱健康及整单完成须遵循单独的任务规则。

[观测模型](../inference/h5_surface_evidence.py) · [几何实现](../sim/h5_surface_geometry.py) · [配对试验和集成结果](../../../M3_交付记录/2026-11-20_P2_C1表面与露筋报告修复/修复结果与验收.md)
