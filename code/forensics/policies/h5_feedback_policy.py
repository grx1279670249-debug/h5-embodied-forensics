"""Pure fixed/static-belief/current-belief policies for the bounded H5 pilot.

Only whitelisted JSON public inputs are accepted. No file/network access,
randomness, simulator, geometry object, private state or future observation is
used. The score is a declared heuristic, not expected information gain or a
calibrated decision risk. CompiledCatalog copies public data into immutable
tuples; it contains no episode state or mutable input references.

The production driver must additionally require the frozen 144 patches and
402 actions. Smaller complete public catalogs are allowed for deterministic
unit fixtures, without changing the 8-request/600-second/3-repeat rules.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from types import MappingProxyType


CATALOG_VERSION="h5.feedback.catalog.v1"
CONTEXT_VERSION="h5.feedback.context.v1"
DECISION_VERSION="h5.feedback.decision.v1"
POLICIES=("fixed8","static_belief_greedy","feedback_belief_greedy")
MAX_REQUESTS=8
MAX_BUDGET_S=600.
MAX_POSE_REQUESTS=3
TIME_TOLERANCE_S=1e-9
MIN_COMPLETE_COST_S=3.2


class PolicyInputError(ValueError):
    """Invalid or unsupported public input; no action has been selected."""


class PolicyNumericalError(ArithmeticError):
    """A finite reliable ranking could not be computed; never silently clip."""


def _require(value,message):
    if not value:raise PolicyInputError(message)


def _json(value,label="input"):
    if value is None or type(value) in (str,bool,int):return
    if type(value) is float:
        _require(math.isfinite(value),label+": nonfinite JSON number")
        return
    if type(value) is list:
        for child in value:_json(child,label)
        return
    if type(value) is dict:
        _require(all(type(key) is str for key in value),label+": JSON keys must be strings")
        for child in value.values():_json(child,label)
        return
    raise PolicyInputError(label+": only plain JSON values are accepted")


def _keys(value,fields,label):
    _require(type(value) is dict and set(value)==set(fields),label+": unexpected or missing fields")


def _identifier(value,label):
    _require(type(value) is str and bool(value) and value==value.strip(),label+": nonempty unpadded string required")
    return value


def _number(value,label,minimum=None,maximum=None):
    _require(type(value) in (int,float),label+": JSON number required")
    try:answer=float(value)
    except (OverflowError,ValueError) as exc:raise PolicyInputError(label+": unrepresentable number") from exc
    _require(math.isfinite(answer),label+": finite number required")
    if minimum is not None:_require(answer>=minimum,label+": below allowed range")
    if maximum is not None:_require(answer<=maximum,label+": above allowed range")
    return answer


def _integer(value,label,minimum=0,maximum=MAX_REQUESTS):
    _require(type(value) is int and minimum<=value<=maximum,label+": bounded integer required")
    return value


def _vector(value,label):
    _require(type(value) in (list,tuple) and len(value)==3,label+": three numeric coordinates required")
    result=tuple(_number(v,label) for v in value)
    # Numeric tuple equality treats +0 and -0 as the same geometry.
    return tuple(0. if v==0 else v for v in result)


def json_sha256(value):
    """Stable JSON identity, with the project's sorted/indented convention."""
    _json(value)
    return hashlib.sha256((json.dumps(value,sort_keys=True,ensure_ascii=False,
                         indent=2,allow_nan=False)+"\n").encode()).hexdigest()


def pose_group_id(camera_position_m,forward):
    """Exact public numeric pose/direction grouping; no proximity tolerance."""
    position=_vector(camera_position_m,"camera position")
    direction=_vector(forward,"camera forward")
    length=math.hypot(*direction)
    _require(math.isclose(length,1.,rel_tol=0.,abs_tol=1e-12),"public forward vector must be unit length")
    return "pose:"+json_sha256(dict(camera_position_m=list(position),forward=list(direction)))


@dataclass(frozen=True,slots=True)
class _Action:
    action_id:str
    pose_group_id:str
    node_id:str
    support:tuple  # (patch index, min(1,(q-.30)/.50)) for nominal q>.30


def build_catalog(patches,actions,fixed8):
    """Copy, canonically order, validate and hash public catalog JSON.

    patches={id:{area_fraction:...}}; actions contain action_id, pose_group_id,
    node_id, camera_position_m, forward and support[{patch_id,quality}].
    Every listed support row represents a nominally visible public sample;
    q<=.30 is retained as input metadata but never scored as supported.
    """
    value=dict(schema_version=CATALOG_VERSION,patches=patches,actions=actions,fixed8=fixed8)
    _json(value,"catalog")
    _require(type(patches) is dict and type(actions) is list and type(fixed8) is list,
             "catalog requires patch dictionary and action/script lists")
    # JSON round-trip detaches all references; no caller-owned dictionary is kept.
    value=json.loads(json.dumps(value,ensure_ascii=False,allow_nan=False))
    for action in value["actions"]:
        _require(type(action) is dict and "action_id" in action and "support" in action,"incomplete public action")
        _identifier(action["action_id"],"action ID")
        _require(type(action["support"]) is list,"support list required")
        for row in action["support"]:
            _require(type(row) is dict and "patch_id" in row,"incomplete public support row")
            _identifier(row["patch_id"],"patch ID")
        action["support"].sort(key=lambda row:row["patch_id"])
    value["actions"].sort(key=lambda action:action["action_id"])
    value["catalog_sha256"]=json_sha256(value)
    CompiledCatalog(value)
    return value


@dataclass(frozen=True,slots=True,init=False)
class CompiledCatalog:
    catalog_sha256:str
    patch_ids:tuple
    area_fractions:tuple
    actions:tuple
    fixed8:tuple
    pose_groups:frozenset
    _patch_index:MappingProxyType
    _action_lookup:MappingProxyType

    def __init__(self,catalog):
        _json(catalog,"catalog")
        _keys(catalog,("schema_version","patches","actions","fixed8","catalog_sha256"),"catalog")
        _require(catalog["schema_version"]==CATALOG_VERSION,"unsupported catalog schema")
        unsigned={key:value for key,value in catalog.items() if key!="catalog_sha256"}
        _require(catalog["catalog_sha256"]==json_sha256(unsigned),"catalog SHA256 differs from public content")
        patches=catalog["patches"]
        _require(type(patches) is dict and 1<=len(patches)<=144,"one to 144 complete-scope patches required")
        ids=tuple(sorted(patches))
        areas=[]
        for pid in ids:
            _identifier(pid,"patch ID")
            _keys(patches[pid],("area_fraction",),"patch")
            area=_number(patches[pid]["area_fraction"],"area fraction",maximum=1.)
            _require(area>0,"area fraction must be positive")
            areas.append(area)
        _require(abs(math.fsum(areas)-1.)<=1e-12,"area fractions must use the full scope and sum to one")
        patch_index={pid:i for i,pid in enumerate(ids)}
        source=catalog["actions"]
        _require(type(source) is list and 1<=len(source)<=402,"one to 402 public actions required")
        actions=[];action_ids=set();groups=set()
        for action in source:
            _keys(action,("action_id","pose_group_id","node_id","camera_position_m","forward","support"),"action")
            aid=_identifier(action["action_id"],"action ID")
            _require(aid not in action_ids,"duplicate public action ID");action_ids.add(aid)
            nid=_identifier(action["node_id"],"action node")
            group=pose_group_id(action["camera_position_m"],action["forward"])
            _require(action["pose_group_id"]==group,"pose-group ID does not match public pose/direction")
            groups.add(group)
            _require(type(action["support"]) is list,"nominal support must be a list")
            support=[];seen=set()
            for row in action["support"]:
                _keys(row,("patch_id","quality"),"nominal support")
                pid=row["patch_id"]
                _require(type(pid) is str and pid in patch_index and pid not in seen,
                         "unknown or repeated nominal support patch")
                seen.add(pid)
                q=_number(row["quality"],"nominal quality",0.,1.)
                if q>.30:support.append((patch_index[pid],min(1.,(q-.30)/.50)))
            actions.append(_Action(aid,group,nid,tuple(sorted(support))))
        script=catalog["fixed8"]
        _require(type(script) is list and len(script)==MAX_REQUESTS and
                 all(type(aid) is str and aid in action_ids for aid in script),"fixed8 must contain eight known actions")
        actions=tuple(sorted(actions,key=lambda action:action.action_id))
        for key,value in dict(catalog_sha256=catalog["catalog_sha256"],patch_ids=ids,
            area_fractions=tuple(areas),actions=actions,fixed8=tuple(script),pose_groups=frozenset(groups),
            _patch_index=MappingProxyType(patch_index),
            _action_lookup=MappingProxyType({a.action_id:a for a in actions})).items():
            object.__setattr__(self,key,value)

    def _context(self,context):
        _json(context,"context")
        _keys(context,("schema_version","initial_belief","current_belief","illumination",
            "remaining_budget_s","remaining_requests","requests_used","current_node","current_position_m",
            "report_counts","pose_attempts","action_costs","snapshot_ready"),"context")
        _require(context["schema_version"]==CONTEXT_VERSION,"unsupported context schema")
        used=_integer(context["requests_used"],"requests used")
        remaining=_integer(context["remaining_requests"],"remaining requests")
        _require(used+remaining==MAX_REQUESTS,"request counters do not sum to the fixed limit")
        budget=_number(context["remaining_budget_s"],"remaining budget",
                       -TIME_TOLERANCE_S,MAX_BUDGET_S+TIME_TOLERANCE_S)
        light=_number(context["illumination"],"illumination")
        _require(light in (1.,.20),"this pilot permits illumination 1 or .20")
        _require(type(context["snapshot_ready"]) is bool,"snapshot_ready must be Boolean")
        node=context["current_node"]
        if node is not None:_identifier(node,"current node")
        _vector(context["current_position_m"],"current position")

        def belief(raw,label,nullable=False):
            if raw is None and nullable:return None
            _require(type(raw) is dict and set(raw)==set(self.patch_ids),label+": complete patch scope required")
            return tuple(_number(raw[pid],label,0.,1.) for pid in self.patch_ids)

        initial=belief(context["initial_belief"],"initial belief")
        current=belief(context["current_belief"],"current belief",nullable=not context["snapshot_ready"])
        reports=context["report_counts"]
        _require(type(reports) is dict and set(reports)<=set(self.patch_ids),"report counts contain unknown patches")
        for count in reports.values():_integer(count,"valid report count",maximum=used)
        counts=tuple(reports.get(pid,0) for pid in self.patch_ids)
        attempts=context["pose_attempts"]
        _require(type(attempts) is dict and set(attempts)<=self.pose_groups,"pose counts contain unknown groups")
        for count in attempts.values():_integer(count,"pose request count",maximum=used)
        _require(sum(attempts.values())==used,"every attempted request, including failures, must count once")
        costs=context["action_costs"]
        _require(type(costs) is dict and set(costs)==set(self._action_lookup),"costs must describe every action")
        parsed_costs={}
        for aid,value in costs.items():
            parsed_costs[aid]=None if value is None else _number(value,"nominal complete cost",MIN_COMPLETE_COST_S)
        return dict(used=used,remaining=remaining,budget=budget,light=light,node=node,
                    ready=context["snapshot_ready"],initial=initial,current=current,
                    counts=counts,attempts=dict(attempts),costs=parsed_costs)

    def choose(self,context,policy):
        """Select deterministically; never mutate context, catalog or history."""
        _require(type(policy) is str and policy in POLICIES,"unknown policy ID")
        state=self._context(context)
        rows=[]
        result=dict(schema_version=DECISION_VERSION,policy_id=policy,
            catalog_sha256=self.catalog_sha256,context_sha256=json_sha256(context),
            status=None,action_id=None,pose_group_id=None,termination_reason=None,
            decision_rows=rows,tie_break=None,selected_score=None,selected_nominal_cost_s=None,
            belief_used="none" if policy=="fixed8" else "initial" if policy=="static_belief_greedy" else "current",
            score_interpretation="declared_uncertainty_quality_repetition_cost_heuristic_not_information_gain",
            request_cap=MAX_REQUESTS,pose_request_cap=MAX_POSE_REQUESTS,
            time_tolerance_s=TIME_TOLERANCE_S)
        early=("belief_not_ready" if not state["ready"] else "no_current_node" if state["node"] is None
               else "request_cap_reached" if state["remaining"]==0 else None)
        ps=state["initial"] if policy=="static_belief_greedy" else state["current"]
        for action in self.actions:
            cost=state["costs"][action.action_id]
            attempts=state["attempts"].get(action.pose_group_id,0)
            reasons=[]
            if early:reasons.append(early)
            if cost is None:reasons.append("no_public_path")
            if not action.support:reasons.append("no_nominal_support")
            if attempts>=MAX_POSE_REQUESTS:reasons.append("geometry_request_cap")
            if cost is not None and cost>state["budget"]+TIME_TOLERANCE_S:reasons.append("nominal_budget_exceeded")
            row=dict(action_id=action.action_id,pose_group_id=action.pose_group_id,node_id=action.node_id,
                     eligible=not reasons,reasons=reasons,nominal_cost_s=cost,
                     nominal_support_count=len(action.support),pose_requests_used=attempts,
                     numerator=None,score=None)
            if row["eligible"] and policy!="fixed8":
                terms=[]
                for index,fraction in action.support:
                    p=ps[index]
                    variance=p*(1-p)
                    rho=fraction*state["light"]
                    term=self.area_fractions[index]*variance*rho*rho/(1+state["counts"][index])
                    if not math.isfinite(term) or term<0:
                        raise PolicyNumericalError("nonfinite or negative score contribution")
                    if variance>0 and rho>0 and term==0:
                        raise PolicyNumericalError("positive score contribution underflowed")
                    terms.append(term)
                numerator=math.fsum(terms);score=numerator/cost
                if not math.isfinite(score) or score<0 or (numerator>0 and score==0):
                    raise PolicyNumericalError("score cannot be reliably represented")
                row.update(numerator=numerator,score=score)
            rows.append(row)
        feasible=[row for row in rows if row["eligible"]]
        result["eligible_candidates"]=len(feasible)
        if early:
            result.update(status="terminated" if early=="request_cap_reached" else "blocked",termination_reason=early)
            return result
        if policy=="fixed8":
            wanted=self.fixed8[state["used"]]
            chosen=next(row for row in rows if row["action_id"]==wanted)
            result["tie_break"]=dict(rule="fixed_sequence_next_only",fixed_index=state["used"],candidate_ids=[wanted],fallback=False)
            if not chosen["eligible"]:
                result.update(status="terminated",termination_reason="fixed_next_infeasible")
                return result
        else:
            if not feasible:
                result.update(status="terminated",termination_reason="no_feasible_candidate")
                return result
            best=max(row["score"] for row in feasible)
            if best==0:
                cheapest=min(row["nominal_cost_s"] for row in feasible)
                tied=[row for row in feasible if row["nominal_cost_s"]==cheapest]
                rule="all_zero_min_nominal_cost_then_lexicographic_action_id"
            else:
                tied=[row for row in feasible if row["score"]==best]
                rule="max_score_then_lexicographic_action_id"
            chosen=min(tied,key=lambda row:row["action_id"])
            result["tie_break"]=dict(rule=rule,candidate_ids=sorted(row["action_id"] for row in tied),fallback=best==0)
        result.update(status="chosen",action_id=chosen["action_id"],pose_group_id=chosen["pose_group_id"],
                      selected_score=chosen["score"],selected_nominal_cost_s=chosen["nominal_cost_s"])
        return result


def choose_action(context,catalog,policy):
    """Strict JSON convenience entry; compile the immutable catalog once for loops."""
    return CompiledCatalog(catalog).choose(context,policy)


def choose(policy,context,catalog):
    """Argument-order alias for driver code; same implementation and contract."""
    return choose_action(context,catalog,policy)
