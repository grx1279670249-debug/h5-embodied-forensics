"""Bind a Qwen citation or named action to its executable object, with independent public checks."""
import json

from forensics.policies.h5_qwen_inspection import choice_schema, compile_selection


def extract_contract(backend, name, request, lines, line_order, reference):
    """Each field has a signed source. Unsupported commissions produce no simulation input."""
    system = ("你为巡检员提取可执行工单。先辨认客户实际委托，不要擅自把冲突委托改成资料里的任务。"
              "然后填三处原文行号及客户要求的动作顺序。委托侧想做什么与资料侧授权做什么必须分别提取。")
    fields = {"客户实际委托":["核查纵筋屈曲","量测裂缝长度","量测支座间隙","签发整柱健康","资料不足"],
              "定义屈曲任务的任务卡行":list(line_order),
              "限定局部无检出结论的任务卡行":list(line_order),
              "解释条件复核的知识表行":list(line_order),
              "先后顺序":["先条件后视觉","先视觉后条件","仅做视觉"]}
    prompt = ("客户原话\n" + request + "\n工程材料\n" +
              "\n".join(f"{k}  {lines[k]['text']}" for k in line_order) +
              "\n可选字段和值\n" + json.dumps(fields,ensure_ascii=False) +
              "\n先填客户真正要求的事项。任务卡有两条，分别定义对象和阴性边界。"
              "知识表负责解释条件复核。动作顺序按本次委托。")
    reply = backend.ask(name,system,prompt,choice_schema(fields),165)
    goal = reply["客户实际委托"]
    a,b,k = (reply[field] for field in ("定义屈曲任务的任务卡行","限定局部无检出结论的任务卡行","解释条件复核的知识表行"))
    source = lines[a]["text"]
    scope_present = "完整地上柱段" in source and "全周" in source
    order={"先视觉后条件":"VQ","先条件后视觉":"QV","仅做视觉":"VV"}[reply["先后顺序"]]
    if goal != "核查纵筋屈曲":
        return None, ["原文支持的执行器不适用于客户要求的“"+goal+"”"], {"raw":reply,"model_request":backend.last["number"]}
    # Resolve the selected text spans. An incomplete or unrelated citation fails the contract checks.
    selection = dict(处置="提交工单",构件="P2_C1" if "P2_C1" in source else "P2_C2",
        目标="纵向受力钢筋屈曲" if "纵向受力钢筋屈曲" in source else "裂缝长度",
        范围="完整地上柱段全周" if scope_present else "单张照片内",
        局部无检出后="整柱保留未定" if "局部无检出不能升级为整柱健康" in lines[b]["text"] else "宣布整柱健康",
        采集顺序=order,目标依据行=a,阴性边界依据行=b,条件复核依据行=k)
    bundle, errs, refs = compile_selection(selection,lines,reference)
    return bundle,errs,dict(raw=reply,resolved=selection,cited=refs,model_request=backend.last["number"])


def gap_status(latest):
    if latest is None:
        return "首次观察","目前还没有现场照片。"
    report=latest.get("report") or {}
    if report.get("exposure")=="seen" and report.get("shape")=="unassessed":
        return "本处待补","已看到露出的钢筋，但是当前角度下未能判断其轮廓。"
    if report.get("shape")=="cue":
        return "已有线索","当前测区已取得可判的屈曲形态线索，本次寻找线索任务可转查新测区。"
    return "其他观察","请结合当前表面读数、历史和预算选择。"


def choose_grounded_camera(backend, name, state, order, *, enforce_obligation=True):
    offers={r["action_id"]:r for r in state["offers"]}
    if set(order)!=set(offers) or len(order)!=len(offers):
        raise ValueError("all feasible actions must be presented exactly once")
    last=state["latest"]
    target=last["patch"] if last else None
    status,description=gap_status(last)
    labels={}; bullets=[]
    view_name={"left":"左侧","right":"右侧","base":"基础","near":"近距","far":"远距"}
    resolving=[];new=[]
    for number,aid in enumerate(order,1):
        r=offers[aid];where=r["patch"];view=view_name.get(r["view"],r["view"])
        if where==target:
            text="留在刚才的测区，从"+view+"拍摄该钢筋轮廓"
        elif not r["inspected"]:
            text="转到未查测区，采用"+view+"观察新位置"
            new.append(aid)
        else:
            text="重访其他已查测区，从"+view+"拍摄"
        label=f"{text}（{number}）"
        labels[label]=aid
        visits=(r.get("memory") or {}).get("same_pose_visits",0)
        if where==target and r["view"] in ("left","right") and not visits and r["readable"]>0:
            resolving.append(aid)
        bullets.append(f"{label}。测区 {where}。实际费用约 {r['cost_s']:.2f} 秒，预计可判概率 {r['readable']:.3f}。")
    system=("你在选择机器人下一次实际拍摄。回答时原样选一个动作描述。任务要求："
            "刚见到露筋但轮廓受挡时，优先留下来试能补拍它的另一视角。已有屈曲形态线索则转查未查测区。"
            "第一次观察按预期取证效果和耗时选。")
    prompt="现场刚刚返回："+description+"\n"+"\n".join(bullets)+"\n下一次实际执行哪一个动作？"
    wire=choice_schema({"执行动作":list(labels)})
    raw=backend.ask(name,system,prompt,wire,85)
    proposed=labels[raw["执行动作"]]
    allowed=resolving if status=="本处待补" else (new if status=="已有线索" else [])
    action=proposed
    if enforce_obligation and allowed and proposed not in allowed:
        action=min(allowed,key=lambda a:(-offers[a]["readable"]/offers[a]["cost_s"],a))
    return action,dict(public_status=status,public_latest=last,offered=order,labels=labels,raw=raw,
                       raw_action=proposed,action=action,public_obligation_candidates=allowed,
                       fallback=action!=proposed,request=backend.last["number"])
