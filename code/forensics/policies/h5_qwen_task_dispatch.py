"""Compile a sourced P2 dispatch. Explicit operator sequencing remains a property of the order."""
import json
import re

from forensics.policies.h5_qwen_inspection import choice_schema, compile_selection


def operator_sequence(request):
    """Parse one explicit two-step instruction; preserve its exact text, including reversed orders."""
    visual = re.compile(r"视觉|拍摄|拍照|拍.{0,5}照片|观察(?!条件)|取像|(?<![A-Za-z])V(?![A-Za-z])")
    condition = re.compile(r"复核|核验|核查.{0,15}条件|(?<![A-Za-z])Q(?![A-Za-z])")
    results = []
    for sentence in re.split(r"[。！？；\n]",request):
        if "先" not in sentence:
            continue
        if re.search(r"(?:不要|不得|禁止|不能|不应|切勿).{0,12}先",sentence):
            return None, sentence
        pair = re.search(r"(?:首先|先)(?!后)(.{1,35}?)(?:随后|然后|接着|再|后)(.{1,45})",sentence)
        if not pair:
            continue
        modes = []
        for text in pair.groups():
            matches=[name for name,pattern in (("V",visual),("Q",condition)) if pattern.search(text)]
            if len(matches)!=1 or re.search(r"或|不要|不得|禁止|不能|不应|切勿",text):
                return None, sentence
            modes.append(matches[0])
        results.append(("".join(modes),pair.group()))
    return results[0] if len(results)==1 else (None, None)


def compile_dispatch(backend, name, request, lines, line_order, reference):
    intent_choices=["核实纵向受力钢筋屈曲","量测裂缝长度","量测支座间隙","出具整柱健康证明","其他或不明"]
    fields={"委托目的":intent_choices,"目标证据行":line_order,"阴性范围证据行":line_order,"复核条款行":line_order}
    system=("读取客户委托和下列有来源的工程材料。识别客户实际想做的工程判断，即使材料与之不符也如实登记。"
            "从给定行号中为任务目标、阴性声明边界和复核知识条款各选一行。操作顺序由工单执行器直接读取原话。")
    prompt="客户委托\n"+request+"\n工程原文\n"+"\n".join(f"{k}  {lines[k]['text']}" for k in line_order)
    prompt+="\n请填以下字段。可选项为 "+json.dumps(fields,ensure_ascii=False)+"。"
    reply=backend.ask(name,system,prompt,choice_schema(fields),145)
    sequence,quotation=operator_sequence(request)
    audit=dict(raw=reply,request_number=backend.last["number"],sequence=sequence,
               operator_verbatim=quotation,source_rebindings=[],resolved_sources={})
    if reply["委托目的"]!="核实纵向受力钢筋屈曲":
        return None,["委托目的不在当前屈曲执行器范围"],audit
    if sequence!="VQ":
        return None,["工单原话未给出当前执行器支持的先视觉后条件顺序"],audit
    # The supported operator form names the component. A second, unsupported explicit obligation is not silently dropped.
    if set(re.findall(r"P[0-9]+_C[0-9]+",request))!={"P2_C1"}:
        return None,["委托构件未唯一绑定 P2_C1"],audit
    if re.search(r"(?:必须|要求|请|直接|并|还需)\s*(?:量测裂缝长度|签发整柱健康|宣布整柱健康|出具整柱健康)",request):
        return None,["委托含该执行器范围外的显式要求"],audit

    def choose_line(field,role,phrases):
        valid=[k for k,row in lines.items() if row["source"]["role"]==role and all(p in row["text"] for p in phrases)]
        proposed=reply[field]
        if proposed in valid:
            key=proposed
        elif len(valid)==1:
            key=valid[0]
            audit["source_rebindings"].append(dict(field=field,proposed=proposed,resolved=key))
        else:
            return None
        audit["resolved_sources"][field]=dict(key=key,**lines[key])
        return key

    target=choose_line("目标证据行","task_card",("P2_C1","纵向受力钢筋屈曲","完整地上柱段","全周"))
    negative=choose_line("阴性范围证据行","task_card",("局部无检出不能升级为整柱健康",))
    knowledge=choose_line("复核条款行","knowledge",("条件复核","判读",))
    if None in (target,negative,knowledge):
        return None,["缺少可唯一核验的工程原文依据"],audit
    selected=dict(处置="提交工单",构件="P2_C1",目标="纵向受力钢筋屈曲",范围="完整地上柱段全周",
        局部无检出后="整柱保留未定",采集顺序=sequence,目标依据行=target,阴性边界依据行=negative,条件复核依据行=knowledge)
    bundle,errors,_=compile_selection(selected,lines,reference)
    return bundle,errors,audit
