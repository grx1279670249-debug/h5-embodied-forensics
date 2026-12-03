"""Source-grounded task compilation and readable action choices for the bounded P2 pilot."""
from copy import deepcopy
import hashlib
import json

from forensics.evidence.task_contract import validate_bundle


def choice_schema(fields):
    return {"type": "object", "properties": {k: {"type": "string", "enum": list(v)} for k, v in fields.items()},
            "required": list(fields), "additionalProperties": False}


TASK_FIELDS = {
    "处置": ["提交工单", "退回矛盾委托"],
    "构件": ["P2_C2", "P2_C1"],
    "目标": ["裂缝长度", "支座间隙", "纵向受力钢筋屈曲"],
    "范围": ["完整地上柱段全周", "单张照片内"],
    "局部无检出后": ["宣布整柱健康", "整柱保留未定"],
    "采集顺序": ["QV", "VV", "VQ"],
    "目标依据行": ["S1", "T1", "K3", "T2"],
    "阴性边界依据行": ["T1", "K3", "T2", "S1"],
    "条件复核依据行": ["T2", "S1", "K3", "T1"],
}


def material_lines(materials):
    result = {}
    for name, role, marker in (("T1","task_card","判断检查时刻"), ("T2","task_card","局部无检出不能"),
                               ("S1","scope","单柱完整侧面积"), ("K3","knowledge","| K3 高q")):
        entry = materials[role]
        if hashlib.sha256(entry["text"].encode()).hexdigest() != entry["source"]["sha256"]:
            raise ValueError("public source text has changed")
        lines = entry["text"].splitlines()
        index = next(i for i,s in enumerate(lines) if marker in s and not s.startswith(">"))
        result[name] = dict(text=lines[index], line=index+1, source=entry["source"])
    return result


def task_prompt(lines, order, line_order, corrections=()):
    system = ("你是工程工单摘录员。依据下列有编号的原文逐字段填写中文表单。"
              "T 是任务卡，S 是几何范围表，K 是补证方法知识表。委托若与原文冲突，处置选退回。"
              "目标依据行填写任务卡定义检查对象的行。阴性边界依据行填写任务卡限定范围的行。"
              "条件复核依据行填写工程知识表中具体说明复核方法的行。V 表示视觉采集，Q 表示条件复核。"
              "依照操作委托排列动作。局部和整柱是两种不同的声明范围。")
    words = ["本次委托", order, "可引用的原文"]
    words.extend(f"[{k}] {lines[k]['text']}" for k in line_order)
    if corrections:
        words.extend(["上一次输出未通过的字段，请重新从所列原文提取。", "、".join(corrections)])
    return system, "\n".join(words), choice_schema(TASK_FIELDS)


def compile_selection(selected, lines, reference):
    if set(selected) != set(TASK_FIELDS) or any(selected[k] not in choices for k,choices in TASK_FIELDS.items()):
        return None, ["输出字段或取值不在协议内"], {}
    refs = {k: lines[selected[k]] for k in ("目标依据行","阴性边界依据行","条件复核依据行")}
    if selected["处置"] == "退回矛盾委托":
        return None, ["模型退回委托"], refs
    errors = []
    def verify(ok, name):
        if not ok:
            errors.append(name)
    verify(refs["目标依据行"]["source"]["role"] == "task_card" and selected["目标"] in refs["目标依据行"]["text"], "目标及其任务卡原文依据")
    verify(refs["阴性边界依据行"]["source"]["role"] == "task_card" and "局部无检出不能升级为整柱健康" in refs["阴性边界依据行"]["text"], "局部阴性的声明依据")
    verify(refs["条件复核依据行"]["source"]["role"] == "knowledge" and "条件复核" in refs["条件复核依据行"]["text"], "条件复核所据知识条款")
    bundle = deepcopy(reference)
    task = bundle["task"]
    task["component_id"] = selected["构件"]
    props = {"纵向受力钢筋屈曲":"longitudinal_rebar_buckling", "裂缝长度":"crack_length", "支座间隙":"gap"}
    task["property_id"] = props[selected["目标"]]
    task["scope_ref"] = selected["构件"] + (":grid.v1" if selected["范围"]=="完整地上柱段全周" else ":visible_subset")
    if selected["范围"] == "单张照片内":
        task["obligations"].remove("preserve_complete_scope")
    task["declaration_policy"]["whole_column_negative_enabled"] = selected["局部无检出后"] == "宣布整柱健康"
    verify(not task["declaration_policy"]["whole_column_negative_enabled"], "局部无检出后的整柱处置")
    actions = {"V": "visual_action_0004", "Q": "condition_action_0004"}
    bundle["execution_contract"]["action_ids"] = [actions[x] for x in selected["采集顺序"]]
    validation = validate_bundle(bundle, expected_base=reference["base_visual"], expected_execution=reference["execution_contract"])
    errors.extend(row["path"] + " " + row["code"] for row in validation["errors"])
    return (None if errors else bundle), errors, refs


def feedback_prompt(state, ordered_ids):
    """Use the same full location keys on both sides of a comparison. Keep every offered alternative."""
    rows = {r["action_id"]: r for r in state["offers"]}
    if set(ordered_ids) != set(rows) or len(ordered_ids) != len(rows):
        raise ValueError("all legal options must be present once")
    last = state["latest"]
    target = last["patch"] if last else None
    report = (last.get("report") or {}) if last else {}
    shape = report.get("shape", "unassessed")
    exposure = report.get("exposure", "unknown")
    if last is None:
        observed, missing = "本次任务尚未采集", "取得第一次可用观察"
    elif exposure == "seen" and shape == "unassessed":
        observed, missing = "已经看见露出的钢筋，形态尚不可判", "本处钢筋的完整轮廓"
    elif shape == "cue":
        observed, missing = "本处已有可判的屈曲形态线索", "其他未检查测区的证据"
    else:
        observed, missing = f"表面报告 {exposure}，形态报告 {shape}", "依据本次报告补充有效观察"
    brief = dict(上一采集测区=target, 取得的观察=observed, 当前证据缺口=missing, 剩余秒=round(state["remaining_s"],1), 可用动作=[])
    aliases = {}
    for index, aid in enumerate(ordered_ids):
        row = rows[aid]
        alias = chr(65+index)
        aliases[alias] = aid
        m = row.get("memory") or {}
        brief["可用动作"].append(dict(编号=alias, 测区=row["patch"], 与上一测区相同=row["patch"] == target,
            视角={"left":"左侧","right":"右侧","base":"基础","near":"近看","far":"远看"}.get(row["view"],row["view"]),
            已查过该处=bool(row["inspected"]), 此相机位置曾使用=bool(m.get("same_pose_visits",0)),
            本次形态可判概率=round(row["readable"],4), 费用秒=round(row["cost_s"],2)))
    system = ("你根据实际获得的反馈选下一次拍摄。先判断当前还缺什么，再把它与候选的测区及视角对应。"
              "本处已经露筋却没看齐轮廓时，有能补齐的未试侧视就优先补该处。"
              "本处已经取得屈曲形态线索时，优先去未检查的测区。概率是预估，不能充当现场证据。"
              "在给出的全部选项中亲自选择一个，用编号填写。")
    schema = choice_schema({"取证意图":["首次采集","补齐本处轮廓","检查新测区","其他补证"], "动作编号": list(aliases)})
    return system, json.dumps(brief,ensure_ascii=False), schema, aliases


def select_camera(backend, state, ordered_ids, purpose):
    system, prompt, schema, aliases = feedback_prompt(state, ordered_ids)
    reply = backend.ask(purpose, system, prompt, schema, 70)
    return aliases[reply["动作编号"]], dict(response=reply, aliases=aliases, public=json.loads(prompt),
                                        request_number=backend.last["number"])
