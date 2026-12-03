# 桩全埋与净柱高7 m：当前模型入口

用户确认地面抬至桩顶，并明确选B：地面/柱底到盖梁底7 m。当前默认几何版本为`buried_pile_column7_2026_10_14`；上轮`ground_tie_2026_10_14`和10月2日`legacy_2026_10_02`保留可显式构造。

## 几何定义

地面、柱底、桩顶和下系梁顶同为0.80 m；桩[-7.20,0.80] m全在地下；下梁[-0.40,0.80] m全埋顶齐地。柱净高7.00 m，柱顶7.80、盖梁顶9.20、混凝土桥面顶10.85、铺装顶10.95 m。含盖梁的墩总高8.40 m。

上系梁保持距柱顶0.85 m的净距，其范围为[5.75,6.95] m，中心6.35 m。所有高程和位置关系均为经用户确认的合成原型；图03并未提供这些绝对高程或真实地面。

新版本使用显式净柱高度定义派生上部高程，不以多处相互独立的数字间接表示7 m。重复指定的锚点须自洽。土体为顶面0.80、底面-8.20 m的实心包络，参与解析射线遮挡与导航碰撞；正常显示不能把地下桩误作外露，工程剖视则标明地下部分。

## 任务与运动

整桥配置仍为`configs/bridge_state/whole_bridge.json`，6柱、20支座和两侧81.2 m全长护栏内表面。新版单柱16区完整覆盖7 m净高，单柱侧面积26.3893782902 m²；默认整桥158区、1422样点。面积分母随高度正确改变，合成优先区则保持原长度并随柱顶/上梁位置联动。

高度层由公共几何派生，保留支座和垫石双可视的实际量测机会及遮挡负例。断开桥下层以地面为基准，仍无桥面到桥下的传送边。运动密度、误差、512动作/2400模拟秒等仍为开发设定，非经风险校准的研究协议。

无配置CLI默认P2开发任务；整桥显式加载配置：

```bash
code/forensics/.venv/bin/python -B code/run_bridge_state.py run --config code/forensics/configs/bridge_state/whole_bridge.json --policy random --seed 8100 --out /tmp/column7_new_run
code/forensics/.venv/bin/python -B code/run_bridge_state.py replay --input /tmp/column7_new_run
```

旧JSON含明确历史`geometry_revision`时保持旧含义；更早没有该字段的显式四片梁配置仍按10月2日版本读取。不要删除版本字段来“升级”归档。

## 交付和复现

交付根为`数值模拟/地面与墩高修订/2026-10-14/`，保护107份修订前文件及上轮全部交付。新版模型、4个功能例、随机短回合、敏感性结果及验证记录写入新目录。

生成仍使用`forensics.scripts.ground_tie_delivery`的`model/cases/smoke/sensitivity`阶段。各输出目录必须不存在，例如从`code/`运行：

```bash
forensics/.venv/bin/python -B -m forensics.scripts.ground_tie_delivery model --config forensics/configs/bridge_state/whole_bridge.json --out /tmp/column7_model_new
forensics/.venv/bin/python -B -m forensics.scripts.ground_tie_delivery cases --config forensics/configs/bridge_state/whole_bridge.json --out /tmp/column7_cases_new
```

随机短回合仍用8动作/240秒和每区2×2样点，只检验执行/退出/回放；不作为完整工单效果或风险结论。理想功能例必须通过实际采集凭证核对20处支座的40项量测。未查、不可见、参照缺失均保留，不以新高度自动保证整单完成。

Blender交接包含完整地下结构、实心土体和明确区分普通视图/剖视的导入脚本。PNG/SVG为Python工程核对图；若未实际运行Blender，不声称已生成.blend或渲染。当前三层屈曲事件规范、响应样例和停止校准仍待M3/M4后续工作。
