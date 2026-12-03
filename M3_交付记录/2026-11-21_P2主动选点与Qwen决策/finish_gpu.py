"""End-of-job validation and reporting, invoked by the batch process rather than by a polling monitor."""
import time
from study import *


def main():
    qdir=OUT/"qwen";b=load(qdir/"result.json");hw=load(qdir/"gpu_backend.json");first=load(qdir/"gpu_first_token.json")
    check(hw["device"]==first["device"]=="CUDA" and hw["gpu_layers"]==hw["total_layers"]==first["total_layers"]>0,"invalid device receipt")
    req=[load(p) for p in sorted((qdir/"receipts").glob("request-*.json"))]
    check(len(req)==b["real_attempts"]<=12 and all(r.get("external_api_cost_CNY")==0 for r in req),"real request ledger")
    probes=load(qdir/"archive_probes.json")
    check(len(probes)==4 and all(x["selected"] in x["aliases"].values() and x["rule"] in x["aliases"].values() for x in probes),"invalid archived choices")
    pairs={}
    for name,stats in b["cases"].items():
        z=load(qdir/(name+".json.gz"));records=z["qwen"]["events"]
        for i,e in enumerate(records):
            dec=z["qwen"]["decisions"][i]
            check(e["action"]==dec["selected"] and e["action"] in e["offered_ids"],"actual action provenance")
            check(e["effective_s"]+1e-9>=e["physical_s"] and e["decision_s"]>=0.,"invalid online clock")
            if i:check(e["state"]["latest"]["capture"]==records[i-1]["capture"] and
                       e["state"]["latest"]["report"]==records[i-1]["report"],"next decision did not receive actual feedback")
        pairs[name]=dict(steps=len(records),expected=stats["expected_second"],matched=stats["behavior_matched"],
            physical_s=stats["qwen_physical_s"],effective_s=stats["qwen_s"],model_decision_s=stats["qwen_infer_s"],
            rule_effective_s=stats["rule_s"],first_true_cue_s=stats["qwen_first_true_cue_s"],
            cold_with_translation_s=stats["cold_with_translation_s"])
    technical=bool(b["task"].get("passed") and len(probes)==4 and all(p["steps"]==2 for p in pairs.values()))
    semantic=all(p["matched"] for p in pairs.values())
    qualification="PASS" if technical and semantic else "TECHNICAL_PASS_BEHAVIOR_MIXED" if technical else "PARTIAL"
    out=dict(qualification=qualification,technical=technical,behavior_both_matched=semantic,model=hw,attempts=len(req),
             probes=4,task=b["task"],cases=pairs,timing=b["timing"],repeat_matches=b["repeat_matches"],
             external_paid_cost_CNY=0,finish_utc=time.time())
    write(qdir/"验收.json",out)
    areport=load(OUT/"results.json")["new"]["declared"]["240"];contrast=load(OUT/"paired_contrasts.json")["new"]["declared"]["240"]["active_adaptive__vs__coverage"]
    compare=["| 条件 | 真位置形态阳性 | 每世界健康位置误线索 | 受限首次真线索均时 | 每回合平均规则计算 |",
             "|---|---:|---:|---:|---:|"]
    labels={"reference":"固定路线","coverage":"覆盖与成本","active_fixed":"主动＋固定信任","active_adaptive":"主动＋动态信任","active_masked":"动态信任＋屏蔽详细记忆"}
    for k,row in areport.items():
        compare.append(f'| {labels[k]} | {row["hit"]}/{row["all_true"]} | {row["healthy_cues_per_world"]:.2f} | {row["restricted_first_true_s"]:.2f} 秒 | {row["mean_inference_s"]*1000:.2f} 毫秒 |')
    bt=["| 首次实际反馈 | 实际步数 | 第二步符合预登记行为 | 模拟动作时间 | 含决策的任务时间 | 相同规则对照 |",
        "|---|---:|---|---:|---:|---:|"]
    for k,row in pairs.items():
        bt.append(f'| {("轮廓受挡" if k=="blocked_contour" else "形态线索可读")} | {row["steps"]} | {("是" if row["matched"] else "否")} | {row["physical_s"]:.2f} 秒 | {row["effective_s"]:.2f} 秒 | {row["rule_effective_s"]:.2f} 秒 |')
    data=[
        "# P2 主动选点与服务器 GPU Qwen 接入结果","",
        f'A 共 12 个开发世界和 24 个新同桥世界、两种先验和五个条件，360 个回合。下表按 240 秒、原始图、新世界统计。受限首次时间纳入全部有损伤回合，预算内未取得真线索的回合计 240 秒。','',*compare,'',
        f'在这批新世界中，公开候选与实际遮挡条件下有完整轮廓几何机会的真位置只有 {areport["coverage"]["eligible_true"]} 处。动态主动规则相对覆盖规则的首次时间差为 {contrast["first_time_s_saved"]["estimate"]:.2f} 秒，按世界配对的 95% 区间为 {contrast["first_time_s_saved"]["ci95"][0]:.2f} 至 {contrast["first_time_s_saved"]["ci95"][1]:.2f} 秒。具体的误报、低覆盖和错位图结果需与这一分母一起阅读。[分层结果](artifacts/results.json) · [配对区间](artifacts/paired_contrasts.json) · [两步决策诊断](artifacts/finite_reference.json)','',
        f'B 使用服务器本地 Qwen2.5-7B-Instruct Q4_K_M，CUDA 日志核实 {hw["gpu_layers"]}/{hw["total_layers"]} 层上卡。实际请求 {len(req)} 次，付费 API 金额为零。功能及对照验收标记为 **{qualification}**。任务包校验和实际执行为 {b["task"].get("passed",False)}，四个归档状态上与强规则同选 {b["archived_rule_agreement"]}/4。','',*bt,'',
        f'冷加载 {hw["load_s"]:.2f} 秒，{b["timing"]["n"]} 次完成请求的服务延迟中位数 {b["timing"]["median_s"]:.2f} 秒、描述性 P95 {b["timing"]["p95_s"]:.2f} 秒，首个可见输出中位数 {b["timing"]["ttft_median_s"]:.2f} 秒。重复公开状态同选为 {b["repeat_matches"]}。小样用于检验真实闭环、动作反馈与耗时，面向其他任务的稳定性、模型大小优势及 Jev 性能需要各自的重复对照。[GPU 验收](artifacts/qwen/验收.json) · [逐请求时延与结果](artifacts/qwen/receipts) · [真实首个输出](artifacts/qwen/gpu_first_token.json)','',
        '动作耗时为状态级模拟秒，决策延迟为服务器实际墙钟秒。任务表分别记录两者及其顺序执行的和。归档样例、离线替身、冷加载和预任务翻译另行计时。'
    ]
    report=HERE/"实施结果与验收.md";tmp=report.with_suffix(".tmp");tmp.write_text("\n".join(data)+"\n");tmp.replace(report)
    files=[p for p in sorted(OUT.rglob("*")) if p.is_file() and not p.name.startswith(".")]
    write(HERE/"服务器交付哈希.json",{str(p.relative_to(HERE)):sha(p) for p in [*files,report]})


if __name__=="__main__":main()
