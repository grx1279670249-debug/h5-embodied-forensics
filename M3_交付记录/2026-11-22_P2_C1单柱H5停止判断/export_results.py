"""Human-readable per-order export and prespecified-risk interpretation on the sealed sample."""
import csv
import math
from collections import Counter
from statistics import mean

from scipy.stats import beta
from stop_common import HERE,OUT,METHODS,load,world_folder,write

NAMES={"first":"首条即停","vote":"两视角投票","independent":"普通贝叶斯","h5":"完整H5","fixed":"固定信任H5"}


def main():
    count=0
    with (HERE/"逐工单停止决定.csv").open("w",encoding="utf-8-sig",newline="") as stream:
        out=csv.writer(stream)
        out.writerow(["批次","基础场景序号","先验输入","方法","阈值","柱内真有屈曲","终态","所指测区","支持采集ID",
                      "正确且有支撑","错误确认","错误类型","首次终态总动作数","C1动作数","物理秒","判断推理秒","终态总秒","本场景原始轨迹"])
        for split in ("historical","calibration","holdout"):
            summary=load(OUT/split/"summary.json");dec=load(OUT/split/"decisions.json.gz")
            for var,methods in dec.items():
                for method,rows in methods.items():
                    cutoff=summary["cutoffs"][method]
                    for i,r in enumerate(rows):
                        out.writerow([split,i+1,var,NAMES[method],("规则" if method in ("first","vote") else
                            ("全程未定" if cutoff is None else cutoff/100)),int(r["positive_world"]),r["terminal"],r["patch"] or "",
                            ",".join(r["support"]),r["correct"],r["error"],r["error_kind"] or "",r["steps"],r["c1_steps"],
                            r["physical_s"],r["model_s"],r["time_s"],str((world_folder(split,i)/"public.json.gz").relative_to(HERE))])
                        count+=1
    hold=load(OUT/"holdout/summary.json");n=hold["worlds"];g=hold["groups"]["declared"]["h5"]
    minimum=None;width=None
    for sample in range(2,200):
        half=sample//2
        lower=beta.ppf(.025,half,sample-half+1)
        upper=beta.ppf(.975,half+1,sample-half)
        if (upper-lower)/2<=.10:
            minimum=sample;width=(upper-lower)/2;break
    outcomes=load(OUT/"holdout/decisions.json.gz")["declared"]
    pairs=Counter((a["correct"],b["correct"]) for a,b in zip(outcomes["h5"],outcomes["independent"]))
    assert sum(pairs.values())==n
    out=dict(exported_order_method_rows=count,conditional_precision_example=dict(target_two_sided_95_halfwidth=.10,
          worst_central_exact_binomial_declarations=minimum,halfwidth=width,observed_claims=g["claims"],worlds=n,
          total_orders_at_observed_rate=math.ceil(minimum*n/g["claims"]),
          additional_if_pooled=math.ceil((minimum-g["claims"])*n/g["claims"]),
          note="illustrative precision of conditional error, not a power calculation for paired method improvement"),
          paired_correct_world_counts={f"H5_{a}_ordinary_{b}":z for (a,b),z in pairs.items()},
          zero_discordant_worlds_upper_95_two_sided=float(beta.ppf(.975,1,n)))
    write(OUT/"precision_and_pairs.json",out)


if __name__=="__main__":main()
