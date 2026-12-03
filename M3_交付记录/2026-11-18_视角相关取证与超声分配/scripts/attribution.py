"""Check the B carrier against original executions and isolate visual and internal support."""
from collections import defaultdict
import json
from io_study import OUT,OLD,PREP,load,save,csvout,check

def main():
    base_errors=[];rows=[]
    for wid in load(PREP/"receipt.json")["worlds"]:
        priv=load(PREP/"private"/(wid+".json.gz")); cells=priv["cells"]
        bset={p for p,s in cells.items() if s[0]};hidden={p for p in bset if not cells[p][1]};dset={p for p,s in cells.items() if s[4]}
        ep=OLD/"workflow_v1/main/episodes"/priv["source_episode"];facts=load(ep/"facts.json.gz")["executions"]
        for f in sorted((OUT/"runs"/wid).glob("*.json.gz")):
            run=load(f);s=run["summary"]
            if run["arm"]=="B" and run["budget"]==12663 and not run["frames"]:
                check(len(run["actions"])==len(facts)==1729,"B length regression")
                error=0.
                for a,e in zip(run["actions"],facts):
                    check(a["action"]==e["action_id"] and a["success"]==e["acquisition_success"],"B base action and capture")
                    error=max(error,abs(a["time"]-e["cumulative_s"]))
                check(error<1e-6,"B global clock drift")
                base_errors.append(error)
            alerts=set(s["public_internal_referrals"])
            row=dict(episode=run["episode_id"],world=wid,arm=run["arm"],budget=run["budget"],frames=run["frames"],prior=run["prior"],
                     true_locations=len(bset),hidden_buckling=len(hidden),hidden_b_and_d_referrals=len(alerts&hidden&dset),
                     hidden_b_incidental_referrals=len((alerts&hidden)-dset),internal_only_correct_referrals=len((alerts&dset)-bset),
                     false_internal_referrals=len(alerts-dset))
            for index,name in [(0,"shared"),(1,"naive")]:
                for truth_group,positions in (("all",cells),("positive",bset),("negative",set(cells)-bset)):
                    row[name+"_brier_"+truth_group]=sum((s["terminal"][p][index]-int(p in bset))**2 for p in positions)/len(positions) if positions else None
            rows.append(row)
    check(len(base_errors)==24 and len(rows)==432,"B reference pairing")
    csvout(OUT/"evidence_attribution.csv",rows)
    save(OUT/"carrier_and_evidence_verification.json",dict(status="PASS",full_budget_B_arms=24,paired_independent_worlds=12,
         archived_B_actions_per_world=1729,maximum_global_clock_difference_s=max(base_errors),all_same_history_brier_rows=len(rows)))
    print("PASS",len(rows),max(base_errors))
if __name__=="__main__":main()
