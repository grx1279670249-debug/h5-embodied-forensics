# 单柱公共候选与观察机会

本模块落实2026-10-25批准的先模型/候选设计、再全面执行接入顺序。当前交付仅设计公开几何机会，概率模型和旧执行器不变。

| 模块 | 作用 |
|---|---|
| `sim/column_view_candidates.py` | 对完整公共位置生成法向候选，检查平台包络、视线和至旧可达图的六轴序连接；保留拒绝原因 |
| `evidence/view_opportunity.py` | 严格校验全范围动作描述，区分参考/中等/弱/不可见候选，按位置并集与原面积统计 |
| `scripts/view_opportunity_delivery.py` | 重建旧目录、生成新候选、独立复查全部连接、输出机会表与柱面展开SVG |

配置`configs/view_opportunity/column_normal_offsets_v1.json`锁定本批公开几何搜索：0.5/1/1.5 m法向偏移、当前q公式及0.80参考门槛、0.30诊断分界。这些距离不是标定或最优工作距离。

正常目录表示至少有一个名义参考质量位置；不表示真实资格E满足或必定成功检测。范围外和不可见动作保留为诊断，未知障碍和隐藏状态从未参与筛选。所有144位置和原面积分母保留。

运行：

```bash
env PYTHONPATH=code PYTHONDONTWRITEBYTECODE=1 code/forensics/.venv/bin/python -B -m forensics.scripts.view_opportunity_delivery --output /tmp/column_views_new
env -u PYTHONPATH PYTHONDONTWRITEBYTECODE=1 code/forensics/.venv/bin/python -B -m pytest -p no:cacheprovider code/forensics/tests -q
```

输出目录必须不存在；运行器需要本批保护清单并拒绝原文件哈希变化。过程禁止reset/step，不生成私有损伤世界、报告或后验。新连接尚未送入旧执行器，未来必须与声明的距离计费协议一起接入。

验收依据见[交付报告](../../../M3_交付记录/2026-10-25_观察机会与候选设计/交付与验收报告.md)，未启用的模型提案见[低质量与光照联合模型](../../../任务协议/低质量与光照联合观察模型_讨论稿_v0.1.md)。
