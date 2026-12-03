"""Trace missed true locations to archived opportunities, executions and observations."""
import csv
from collections import Counter, defaultdict
from common import COMP, OUTPUT, PACKAGE, WORKFLOW, history_rows, read, require, save, source_file

def main():
    manifest=read(PACKAGE/"inputs/sources.json.gz")["episodes"]
    with (OUTPUT/"true_position_evidence.csv").open(encoding="utf-8-sig",newline="") as f:
        initial={(r["episode_id"],r["true_patch"]):r for r in csv.DictReader(f)}
    rows=[];summary=defaultdict(Counter)
    for record in history_rows():
        eid=record["episode_id"];ep=WORKFLOW/record["public_history_directory"];h=manifest[eid]
        task=source_file(ep/"start.json.gz",h["start.json.gz"])["task"]
        facts=source_file(ep/"facts.json.gz",h["facts.json.gz"])
        pub=read(OUTPUT/"public_alerts"/(eid+".json.gz"))
        private=source_file(ep/"initial_private.json.gz",h["initial_private.json.gz"])
        truth={p for p,x in private["worlds"][COMP]["cells"].items() if x["b"]}
        reg=task["registry"]["severe:"+COMP]; options=defaultdict(list)
        for aid in reg["action_ids"]:
            a=task["actions"][aid]
            for p in a["qualified_patch_ids"]:
                options[p].append(a)
        require(set(options)==set(reg["supported_patch_ids"]),"catalogue support mismatch")
        exposures=defaultdict(list)
        for ex in facts["executions"]:
            if ex["task_id"]=="severe:"+COMP:
                for patch in task["actions"][ex["action_id"]]["qualified_patch_ids"]:
                    exposures[patch].append(ex)
        reports=defaultdict(list)
        for o in facts["observations"]:
            if o["task_id"]=="severe:"+COMP:
                for r in o["reports"]:
                    reports[r["patch_id"]].append(r)
        totals=summary[record["policy"],record["budget_s"]]
        for p in pub["cue_patches"]:
            totals["cue_patches"]+=1
            poses={a["pose_group_id"] for a in options[p]}
            # Full 3-D forward vector, rounded only to discard representation noise.
            directions={tuple(round(x,8) for x in a["forward"]) for a in options[p]}
            totals["cue_patches_with_multiple_catalogue_poses"]+=len(poses)>=2
            totals["cue_patches_with_multiple_pointing_directions"]+=len(directions)>=2
        for patch in sorted(truth):
            rs=reports[patch];opts=options.get(patch,[]);ex=exposures.get(patch,[])
            cues=[r for r in rs if r["qualification"] and r["assessment"]=="assessed" and r["outcome"]=="buckling_cue"]
            if cues:reason="取得合格屈曲线索"
            elif not opts:reason="现有目录没有合格视角"
            elif not ex:reason="有合格视角但本路线未选"
            elif not rs and all(not v["acquisition_success"] for v in ex):reason="已选择合格机会但采集均失败"
            elif not rs:reason="选择后未返回该位置的报告"
            elif not any(r["qualification"] for r in rs):reason="取得报告但均不可判读"
            else:reason="有合格判读但未见屈曲线索"
            item=initial.pop((eid,patch))
            require((len(rs),len(cues))==(int(item["reports"]),int(item["true_location_cues"])),"inconsistent true patch counts")
            totals[reason]+=1
            rows.append(dict(world=private["global_world_seed"],episode_id=eid,policy=record["policy"],budget_s=record["budget_s"],
                true_patch=patch,catalogue_actions=len(opts),catalogue_poses=len({a["pose_group_id"] for a in opts}),opportunities_selected=len(ex),
                capture_failures=sum(not x["acquisition_success"] for x in ex),reports=len(rs),cues=len(cues),
                observed_outcomes="|".join(r["outcome"] for r in rs),reason=reason))
    require(not initial and len(rows)==32,"all 8 actual locations in four paired arms")
    with (OUTPUT/"acquisition_funnel.csv").open("w",encoding="utf-8-sig",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    save(OUTPUT/"acquisition_funnel.json",dict(status="PASS",rows=len(rows),independent_true_positions=8,
        groups=[dict(policy=p,budget_s=b,counts=counts) for (p,b),counts in sorted(summary.items())],
        note="nominal catalogue pose/direction alternatives, not guarantees of access, independence, benefit or affordability"))
if __name__=="__main__":
    main()
