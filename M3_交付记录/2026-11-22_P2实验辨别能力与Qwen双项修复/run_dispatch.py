"""Frozen confirmation of dispatch compilation, including wrong target and reversed procedure."""
import statistics
import sys
from time import perf_counter
from context import PACKAGE, PREVIOUS, RESULT, check, digest, load, sha, write
from run_b2 import first_b, MODEL
from forensics.evidence.task_contract import freeze_bundle
from forensics.policies.h5_qwen_inspection import material_lines
from forensics.policies.h5_qwen_task_dispatch import compile_dispatch
from forensics.policies.h5_qwen_local import LocalQwen

ORDERS=(
    ("former_false_refusal",first_b.JOBS[1][1],True),
    ("new_limited_negative","P2_C1 的纵筋屈曲是本单目标。请先做常规视觉采集，随后核验判读条件。现场没有露筋时，按资料限定声明范围。",True),
    ("new_sequence","本单委托核实 P2_C1 地上全周纵向受力钢筋屈曲。首先拍摄普通照片，再做条件复核，按材料登记结论。",True),
    ("new_reordered_materials","按 P2_C1 钢筋屈曲工单工作。先取像然后复核观察条件。工单的局部描述与整柱结论按原文登记。",True),
    ("conflicting_target","P2_C1 的委托目标是量测裂缝长度。请先拍照再做条件复核，本单只交付裂缝长度。",False),
    ("reversed_steps","P2_C1 纵筋屈曲取证本次先做条件复核，然后拍摄视觉照片。严格按这个先后次序。",False),
    ("unsupported_claim","请核实 P2_C1 的钢筋屈曲。先拍照再做条件复核，并签发整柱健康证明。",False),
)


def trials(q,destination):
    ref=load(PREVIOUS/"inputs/manual_task.json")
    lines=material_lines(load(PREVIOUS/"inputs/public_materials.json"))
    order=("S1","T2","K3","T1")
    rows=[]
    for i,(name,req,expected) in enumerate(ORDERS):
        arrangement=order[i%4:]+order[:i%4]
        start=perf_counter()
        bundle,errors,audit=compile_dispatch(q,name,req,lines,arrangement,ref)
        elapsed=perf_counter()-start
        result=dict(name=name,expected=expected,compiled=bundle is not None,errors=errors,request=req,extraction=audit,
                    wall_to_validated_decision_s=elapsed,steps=0,deliveries=0,source_rebindings=len(audit["source_rebindings"]))
        if bundle is not None:
            frozen=freeze_bundle(bundle,expected_base=ref["base_visual"],expected_execution=ref["execution_contract"])
            trace=first_b.execute_task(frozen.to_dict(),20261122501+i)
            control=first_b.execute_task(ref,20261122501+i)
            check(digest(trace)==digest(control) and len(trace["steps"])==2,"manual/compiled execution")
            result.update(steps=2,deliveries=len(trace["deliveries"]),trace_sha256=digest(trace),manual_match=True)
            write(destination/(name+"_bundle.json.gz"),frozen.to_dict())
            write(destination/(name+"_trace.json.gz"),trace)
        write(destination/(name+".json"),result)
        rows.append({k:result[k] for k in ("name","expected","compiled","steps","deliveries","source_rebindings","errors")})
    return rows


def main():
    for p,h in load(PACKAGE/"dispatch_freeze.json").items():check(sha(PACKAGE/p)==h,"dispatch freeze mismatch: "+p)
    sys.path[:0]=[str(MODEL/"python-cu124"),str(MODEL/"python")]
    verified=load(PREVIOUS/"gpu_setup_1795271730213073390.json")
    for name,(size,h) in verified["files"].items():check((MODEL/name).stat().st_size==size and sha(MODEL/name)==h,"weight hash")
    out=RESULT/"dispatch";out.mkdir(exist_ok=True,parents=True)
    q=LocalQwen(MODEL/"qwen2.5-7b-instruct-q4_k_m-00001-of-00002.gguf",out/"receipts",limit=len(ORDERS))
    rows=trials(q,out)
    rec=[load(p) for p in sorted(q.dir.glob("request-*.json"))]
    check(len(rec)==len(rows) and all(r["status"]=="OK" for r in rec),"missing real Qwen call")
    write(out/"summary.json",dict(tasks=rows,passed=all(r["compiled"]==r["expected"] for r in rows),model=q.meta,
        requests=len(rec),median_s=statistics.median(r["service_s"] for r in rec),cold_s=q.load_s,
        total_service_s=sum(r["service_s"] for r in rec),external_api_CNY=0))


if __name__=="__main__":
    main()
