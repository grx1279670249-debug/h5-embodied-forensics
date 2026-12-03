"""Public first-report coverage and a first-pass mask for the frozen risk rule.

These selectors change only action selection. A received report, including an
indeterminate one, satisfies the first-report requirement; it does not establish
information, sufficiency or task completion. Failed capture without a report
does not satisfy it. The guard's all-zero-risk fallback is declared in advance
so a zero prior cannot silently disable the first-pass requirement.

No simulator, world, random source, file or network is read. The existing
CompiledMultiCatalog performs the exact public-context and physical gate checks.
Legacy policy IDs pass straight through, retaining their original output.
"""
from __future__ import annotations

import math

from forensics.policies.h5_feedback_policy import _require,PolicyNumericalError
from forensics.policies.h5_multi_policy import CompiledMultiCatalog,POLICIES as LEGACY_POLICIES

VERSION='h5.search_guard.decision.v1'
POLICIES=('coverage_count_cost','first_pass_risk')
ALL_POLICIES=LEGACY_POLICIES+POLICIES
RISK='search_review_risk_greedy'
COVERAGE_REFERENCE='high_quality_area_cost_greedy'
_EARLY_REASONS=frozenset(('execution_not_ready','no_current_node','request_cap_reached'))
_CHOICE_FIELDS=('action_id','component_id','local_action_id','pose_group_id',
                'selected_score','selected_nominal_cost_s')


def _clear_choice(result):
    for key in _CHOICE_FIELDS:result[key]=None
    result.pop('tie_break',None)


def _select(result,rows,*,rule):
    """Select only from the passed admissible rows, with an explicit stable tie."""
    _require(bool(rows),'selection requires a nonempty admissible set')
    best=max(row['score'] for row in rows)
    if not math.isfinite(best) or best<=0:
        raise PolicyNumericalError('a positive finite first-pass selection score is required')
    tied=[row for row in rows if row['score']==best]
    chosen=min(tied,key=lambda row:row['action_id'])
    result.update(status='chosen',termination_reason=None,
        **{key:chosen[key] for key in ('action_id','component_id','local_action_id','pose_group_id')},
        selected_score=chosen['score'],selected_nominal_cost_s=chosen['nominal_cost_s'],
        tie_break=dict(rule=rule,candidate_ids=sorted(row['action_id'] for row in tied)))
    return result


def _count_score(row):
    numerator=float(row['first_pass_new_report_count'])
    score=numerator/row['nominal_cost_s']
    if not math.isfinite(score) or score<=0:
        raise PolicyNumericalError('invalid new-report-position count/cost score')
    row.update(numerator=numerator,score=score,search_numerator=numerator,review_numerator=0.)


def choose_search_action(compiled_catalog,context,policy):
    """Choose using the unchanged public context and globally registered actions.

    ``coverage_count_cost`` stops when no currently feasible action can provide
    a first report. It distinguishes all supported positions having a report
    from remaining scope blocked by budget, routing, component readiness or caps.

    ``first_pass_risk`` masks pure repeat actions while any first-report action
    is feasible. Risk numerators/scores are unchanged inside that set. If all
    such risk scores are zero, new-report-position count/cost supplies the
    explicitly marked fallback; original risk values remain in reference fields.
    If no first-report action is currently feasible, the original risk behavior
    is retained, including its termination and physical gate behavior.

    The caller may reuse the same CompiledMultiCatalog for public_context and
    all old/new selectors. Inputs are never changed and no episode state is kept.
    """
    _require(type(compiled_catalog) is CompiledMultiCatalog,'frozen CompiledMultiCatalog required')
    _require(type(policy) is str and policy in ALL_POLICIES,'undeclared search-guard policy')
    if policy in LEGACY_POLICIES:return compiled_catalog.choose(context,policy)

    risk=policy=='first_pass_risk'
    base_policy=RISK if risk else COVERAGE_REFERENCE
    result=compiled_catalog.choose(context,base_policy)
    original_status=result['status'];original_reason=result['termination_reason']
    original_choice=result['action_id']
    # The delegated selector has validated the entire public context. These are
    # actual received-report counts, never hidden truth or predicted outcomes.
    counts=context['report_counts']
    supported={compiled_catalog.patch_ids[i] for action in compiled_catalog.actions for i in action.support}
    unreported={pid for pid in supported if counts[pid]==0}
    unsupported=set(compiled_catalog.patch_ids)-supported
    feasible_first=[]
    for row in result['decision_rows']:
        action=compiled_catalog.action_lookup[row['action_id']]
        fresh=sorted(compiled_catalog.patch_ids[i] for i in action.support if compiled_catalog.patch_ids[i] in unreported)
        row.update(base_eligible=row['eligible'],first_pass_new_report_patch_ids=fresh,
                   first_pass_new_report_count=len(fresh),first_pass_masked=False)
        if risk:
            # Retain the frozen objective even when the declared zero-score
            # fallback supplies a different selection numerator and score.
            for key in ('numerator','score','search_numerator','review_numerator'):
                row['reference_risk_'+key]=row[key]
        if row['eligible'] and fresh:feasible_first.append(row)

    result.update(schema_version=VERSION,policy_id=policy,base_policy_id=base_policy,
        base_decision_status=original_status,base_termination_reason=original_reason,
        base_choice_action_id=original_choice,base_eligible_candidates=result['eligible_candidates'],
        first_pass=dict(requirement='at_least_one_actual_report_per_nominally_supported_position',
            reported_is_not_necessarily_informative=True,failed_capture_is_not_a_report=True,
            supported_position_count=len(supported),unreported_supported_position_count=len(unreported),
            unreported_supported_patch_ids=sorted(unreported),unsupported_patch_ids=sorted(unsupported),
            feasible_first_report_candidate_count=len(feasible_first),
            blocked_component_ids=sorted(cid for cid,ready in context['components_ready'].items() if not ready),
            first_report_scope_satisfied=not unreported,phase=None,
            zero_risk_count_cost_fallback=False,risk_fallback_reason=None,
            physical_or_engineering_completion_guaranteed=False),
        objective_is_global_voi=False)
    first=result['first_pass']

    # A first-pass rule cannot bypass the global executor, node or request gate.
    if original_reason in _EARLY_REASONS:
        first['phase']='inherited_execution_gate'
        return result

    if not risk:
        result['score_interpretation']='currently_unreported_supported_position_count_per_nominal_cost'
        result['area_weight_basis']='not_used; count_basis_is_the_frozen_registered_positions'
        _clear_choice(result)
        for row in result['decision_rows']:
            if row['base_eligible'] and row['first_pass_new_report_count']:
                _count_score(row)
            elif row['base_eligible']:
                row.update(eligible=False,first_pass_masked=True,numerator=0.,score=0.,
                           search_numerator=0.,review_numerator=0.)
                row['reasons'].append('no_first_report_gain')
        result['eligible_candidates']=len(feasible_first)
        if feasible_first:
            first['phase']='first_report_coverage'
            return _select(result,feasible_first,rule='max_new_report_count_per_cost_then_global_action_id')
        first['phase']='coverage_terminated'
        if original_status=='blocked':
            # In particular, preserve all-components-blocked rather than
            # treating a provenance failure as successful coverage completion.
            result.update(status='blocked',termination_reason=original_reason)
        else:
            result.update(status='terminated',termination_reason=(
                'all_supported_scope_has_a_report' if not unreported
                else 'uncovered_scope_has_no_feasible_action'))
        return result

    if not feasible_first:
        first['phase']='original_risk_fallback'
        first['risk_fallback_reason']=('all_supported_scope_has_a_report' if not unreported
            else 'unreported_scope_has_no_currently_feasible_action')
        return result

    first['phase']='first_report_risk_mask'
    _clear_choice(result)
    for row in result['decision_rows']:
        if row['base_eligible'] and not row['first_pass_new_report_count']:
            row['eligible']=False;row['first_pass_masked']=True
            row['reasons'].append('first_pass_search_required')
    result['eligible_candidates']=len(feasible_first)
    if max(row['score'] for row in feasible_first)==0.:
        first['phase']='first_report_zero_risk_count_cost_fallback'
        first['zero_risk_count_cost_fallback']=True
        result['score_interpretation']='new_report_count_per_cost_only_when_all_feasible_first_report_risks_are_zero'
        for row in feasible_first:_count_score(row)
        return _select(result,feasible_first,rule='zero_risk_max_new_report_count_per_cost_then_global_action_id')
    return _select(result,feasible_first,rule='max_frozen_risk_score_with_first_report_mask_then_global_action_id')
