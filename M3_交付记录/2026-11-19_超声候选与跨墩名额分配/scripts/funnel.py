"""Join hidden labels to sealed public choices for post-execution attribution only."""
from collections import Counter, defaultdict
from forensics.policies.h5_ultrasound_quotas import Exclusion as X

COST = int(X.NO_PUBLIC_PATH | X.ACTION_UNAFFORDABLE | X.NEXT_ACTION_UNAFFORDABLE)
QUOTAS = int(X.EXTRA_LIMIT | X.COLUMN_LIMIT | X.US_LIMIT | X.RESERVED_FOR_OTHER_PIERS)
ATTEMPTS = int(X.TARGET_REPEAT_LIMIT | X.POSE_LIMIT)


def joined_funnel(run, windows, options, truth):
    prefix=dict(world=run["world"],prior=run["prior"],budget=run["budget"],arm=run["arm"],
                episode=run["episode_id"])
    by_col=defaultdict(list)
    summaries=[]
    for w in windows:
        cid=w["column"];by_col[cid].append(w)
        candidates=options[cid];rows=w["rows"];quota=w["quota_before"]
        idx=candidates.index(w["selected"]) if w["selected"] else None
        us=[r for aid,r in zip(candidates,rows) if aid.endswith("@us")]
        ex=w["execution"]
        summaries.append(dict(**prefix,window=w["index"],prefix_steps=w["after_step"],column=cid,time_s=w["clock_s"],
            remaining_s=w["remaining_s"],extra_before=quota["extra_used"],us_before=quota["total_used"],
            dedicated_before="/".join(map(str,quota["dedicated_remaining"])),shared_before=quota["shared_remaining"],
            token_available_here=w["offered_token"],nominal_us=len(us),listed_us=sum(not r[0]&X.OUTSIDE_LIST for r in us),
            listed_and_affordable_us=sum(not r[0]&(int(X.OUTSIDE_LIST)|COST) for r in us),
            selectable_us=sum(r[0]==0 for r in us),selectable_visual=sum(r[0]==0 for r in rows)-sum(r[0]==0 for r in us),
            selected=w["selected"],selected_score=rows[idx][2] if idx is not None else None,
            root=ex["root"] if ex else None,actual_fee_s=sum(ex["fees"].values()) if ex else 0.,
            capture_success=ex["success"] if ex else None,
            reading=ex["readings"][0][2] if ex and ex["readings"] else None,
            quota_used_after=w["quota_after"]["total_used"],shared_after=w["quota_after"]["shared_remaining"]))
    cells=[];details=[]
    for p,state in sorted(truth.items()):
        b,exposed,lip,mimic,d,contact=state
        if not b or exposed:continue
        aid=p+"@us";cid=p.split(":")[0];available=aid in options[cid]
        ix=options[cid].index(aid) if available else None
        cnt=Counter();best_rank=None;best_shadow=None;closest=None;actual=[]
        for w in by_col[cid]:
            cnt["windows"]+=1
            if not available:continue
            flags,gain,rate,rank,shadow=w["rows"][ix]
            listed=not flags&X.OUTSIDE_LIST; payable=not flags&COST
            quota_open=not flags&QUOTAS; under_attempts=not flags&ATTEMPTS
            cnt["listed"]+=listed;cnt["payable"]+=payable
            cnt["quota_open"]+=quota_open
            cnt["listed_payable"]+=listed and payable
            cnt["listed_before_limits"]+=listed and quota_open
            cnt["listed_payable_open"]+=listed and payable and quota_open
            cnt["under_attempts_also"]+=listed and payable and quota_open and under_attempts
            cnt["selectable"]+=bool(rank)
            if rank and (best_rank is None or rank<best_rank):
                best_rank=rank;closest=(w["index"],w["selected"])
            if shadow and (best_shadow is None or shadow<best_shadow):best_shadow=shadow
            chosen=w["selected"]==aid
            if chosen:
                ex=w["execution"]
                obs=ex["readings"][0][2] if ex["readings"] else "acquisition_failed"
                actual.append((obs,ex["time"],ex["root"]))
            details.append(dict(**prefix,true_site=p,window=w["index"],time_s=w["clock_s"],remaining_s=w["remaining_s"],
                listed=listed,payable_including_continuation=payable,quota_open=quota_open,available_token=w["offered_token"],
                flags=flags,score=rate,rank=rank or None,shadow_us_rank=shadow or None,selected_action=w["selected"],
                selected_this_site=chosen,observed=actual[-1][0] if chosen else None))
        outcomes=[a[0] for a in actual]
        if not available:reason="没有公开接触机会"
        elif not cnt["windows"]:reason="该柱没有决策窗口"
        elif not cnt["listed"]:reason="所有窗口均未进候选名单"
        elif not cnt["listed_payable"]:reason="进入名单后没有可付且可衔接的机会"
        elif not cnt["listed_payable_open"]:reason="进入名单且可付时名额或复查上限已限制"
        elif not cnt["under_attempts_also"]:reason="测点或位姿次数已达上限"
        elif not cnt["selectable"]:reason="可付且有名额但没有正分"
        elif not actual:reason="已参加排序，其他动作得分更高或同分先选"
        elif "us:abnormal" in outcomes:reason="报内部异常且真有内部异常" if d else "报内部异常但内部标签为阴性"
        elif "us:clear" in outcomes:reason="完成扫描，局部未见异常"
        elif "us:unknown" in outcomes:reason="到点采集后接触质量不足"
        else:reason="已选但采集失败"
        cues=[]
        for level in (.25,.5,.75):
            cues.append(any(x[0]==p and x[1]==level for x in run["summary"]["prompts"]))
        cells.append(dict(**prefix,true_site=p,column=cid,pier=cid.split("_")[0],nominal_contact=available,
            internal_truth=bool(d),latent_contact_ok_if_called=bool(contact),column_windows=cnt["windows"],
            windows_listed=cnt["listed"],windows_payable=cnt["payable"],windows_quota_open=cnt["quota_open"],
            windows_listed_payable=cnt["listed_payable"],windows_listed_with_open_quota=cnt["listed_before_limits"],
            windows_listed_payable_open=cnt["listed_payable_open"],windows_selectable=cnt["selectable"],
            best_rank_all_modes=best_rank,best_us_rank_before_policy_filters=best_shadow,
            best_rank_window=closest[0] if closest else None,winning_action_there=closest[1] if closest else None,
            requested=len(actual),successful_acquisitions=sum(x!="acquisition_failed" for x in outcomes),
            readable_scans=sum(x in ("us:clear","us:abnormal") for x in outcomes),
            reported_abnormal="us:abnormal" in outcomes,actual_returns="|".join(outcomes),
            capture_roots="|".join(x[2] for x in actual),visual_supported_prompt_25=cues[0],
            visual_supported_prompt_50=cues[1],visual_supported_prompt_75=cues[2],stage=reason))
    return cells,details,summaries


def score_piers(run,truth):
    summaries=[]
    for pier in ("P1","P2","P3"):
        events=[a for a in run["actions"] if a["mode"]=="us" and a["task"].split(":")[1].split("_")[0]==pier]
        abnormal={a["reason"]["target"] for a in events if a["readings"] and a["readings"][0][2]=="us:abnormal"}
        dedicated=int(bool(events)) if run["factors"]["reserve"] else 0
        summaries.append(dict(world=run["world"],prior=run["prior"],budget=run["budget"],arm=run["arm"],pier=pier,
            us_requests=len(events),dedicated_used=dedicated if run["factors"]["reserve"] else None,
            unused_dedicated=1-dedicated if run["factors"]["reserve"] else None,shared_spent=len(events)-dedicated,
            failed_capture=sum(not a["success"] for a in events),
            poor_contact=sum(a["success"] and a["readings"][0][2]=="us:unknown" for a in events),
            nominal_sites_selected=len({a["reason"]["target"] for a in events}),
            true_internal_referrals=sum(bool(truth[p][4]) for p in abnormal),
            false_internal_referrals=sum(not truth[p][4] for p in abnormal),
            scan_action_seconds=sum(sum(a["fees"].values()) for a in events)))
    return summaries
