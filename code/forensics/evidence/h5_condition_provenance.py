"""Typed V/Q provenance for the approved condition-acquisition prototype.

This separate version preserves immutable capture/processing lineage without
encoding condition reports as buckling reports. It does not modify or relax
the frozen visual ledger. Declared provenance never proves independence.
"""
from __future__ import annotations

import copy
from decimal import Decimal, InvalidOperation
import hashlib
import json
import math

from forensics.inference.h5_contract import validate_payload, InputError, OutOfScope
from forensics.inference.h5_condition import (
    CENTRE_CONDITION_MODEL, validate_payload as validate_joint_payload,
)


VERSION = 'h5.condition_provenance.v1'
PROPERTY = 'buckling_presence'
CONDITION_PROPERTY = 'direct_morphology_eligibility'
VISUAL_PROFILE = {
    'id': 'h5_reference_visual.v1', 'processor_id': 'h5_reference_joint_observer',
    'version': '1', 'config_ref': 'h5_centre_reference_q_ge_080.v1',
    'quality_basis': 'public_nominal_geometric_proxy',
}
CONDITION_PROFILE = {
    'id': 'h5_condition_visual.v1', 'processor_id': 'h5_condition_reference_observer',
    'version': '1', 'config_ref': 'h5_condition_centre_q_ge_080.v1',
    'quality_basis': 'public_nominal_geometric_proxy',
}
PROFILE_KEYS = {'id', 'processor_id', 'version', 'config_ref', 'quality_basis'}
FIELDS = {
    'execution': {'id', 'action_ref', 'cost_s'},
    'acquisition': {'id', 'producer_id', 'basis', 'status', 'execution_ref', 'captured_at', 'pose'},
    'data': {'id', 'acquisition_id', 'parents', 'digest'},
    'processing_request': {'id', 'inputs', 'profile', 'requested_at'},
    'selection': {'id', 'processing_id', 'scope_ref', 'patch_id', 'property_id'},
    'processing_result': {'id', 'processing_id', 'status', 'completed_at'},
    'report': {'id', 'processing_id', 'scope_ref', 'patch_id', 'property_id', 'source_group',
               'repeat_group', 'modality', 'quality', 'assessment', 'qualification', 'outcome'},
}
CONDITION_REPORT_FIELDS = (FIELDS['report'] - {'qualification', 'outcome'}) | {'condition_outcome'}


def _json(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)


def _digest(value):
    return hashlib.sha256(_json(value).encode('utf-8')).hexdigest()


def _text(value, name, nullable=False):
    if nullable and value is None:
        return
    if not isinstance(value, str) or not value:
        raise ValueError(f'{name}: nonempty text required')


def _decimal(value, name):
    if not isinstance(value, str):
        raise ValueError(f'{name}: decimal text required')
    try:
        result = Decimal(value)
    except InvalidOperation as exc:
        raise ValueError(f'{name}: invalid decimal') from exc
    if not result.is_finite():
        raise ValueError(f'{name}: finite value required')
    return result


def _profile(value):
    if not isinstance(value, dict) or set(value) != PROFILE_KEYS:
        raise ValueError('complete processing profile required')
    for name, item in value.items():
        _text(item, 'profile.' + name)


def _target(value):
    if not isinstance(value, dict) or set(value) != {'scope_ref', 'patch_id', 'property_id'}:
        raise ValueError('complete target identity required')
    for name, item in value.items():
        _text(item, name)


def _validate(record):
    if not isinstance(record, dict) or record.get('kind') not in FIELDS:
        raise ValueError('unknown record kind')
    kind = record['kind']
    fields = CONDITION_REPORT_FIELDS if kind == 'report' and record.get('property_id') == CONDITION_PROPERTY else FIELDS[kind]
    required = fields | {'kind'}
    allowed = required | ({'targets'} if kind == 'processing_request' else set())
    if not required <= set(record) <= allowed:
        raise ValueError(f'{kind}: unexpected or missing fields')
    _text(record['id'], 'record id')
    for name in ('producer_id', 'processing_id', 'scope_ref', 'patch_id', 'property_id',
                 'source_group', 'repeat_group', 'modality'):
        if name in record:
            _text(record[name], name)
    for name in ('action_ref', 'execution_ref', 'acquisition_id', 'captured_at', 'requested_at', 'completed_at'):
        if name in record:
            _text(record[name], name, nullable=True)
    if kind == 'execution' and record['cost_s'] is not None:
        if _decimal(record['cost_s'], 'cost_s') < 0:
            raise ValueError('negative execution cost')
    if kind == 'acquisition':
        if record['basis'] not in {'sensor', 'simulated', 'offline_assumed', 'unknown'}:
            raise ValueError('unknown acquisition basis')
        if record['status'] not in {'captured', 'failed', 'unknown'}:
            raise ValueError('invalid acquisition status')
        pose = record['pose']
        if pose is not None:
            if not isinstance(pose, dict) or set(pose) != {'frame_id', 'position', 'forward'}:
                raise ValueError('pose must name its coordinate frame and vectors')
            _text(pose['frame_id'], 'coordinate frame')
            for name in ('position', 'forward'):
                if not isinstance(pose[name], list) or len(pose[name]) != 3 or any(
                        type(x) not in (int, float) or not math.isfinite(x) for x in pose[name]):
                    raise ValueError('finite three-dimensional pose required')
    if kind in {'data', 'processing_request'}:
        name = 'parents' if kind == 'data' else 'inputs'
        items = record[name]
        if not isinstance(items, list) or any(not isinstance(x, str) or not x for x in items) or len(set(items)) != len(items):
            raise ValueError(f'{name}: unique object references required')
        if kind == 'processing_request':
            if not items:
                raise ValueError('processing requires declared input data')
            _profile(record['profile'])
            if 'targets' in record:
                if not isinstance(record['targets'], list) or not record['targets']:
                    raise ValueError('targets must be a nonempty list')
                for target in record['targets']:
                    _target(target)
        else:
            if record['acquisition_id'] is not None and items:
                raise ValueError('derived objects reference parents, not a new acquisition')
            digest = record['digest']
            if digest is not None:
                if not isinstance(digest, dict) or set(digest) != {'algorithm', 'value', 'scope'}:
                    raise ValueError('digest needs algorithm, value, and content scope')
                if digest['algorithm'] != 'sha256' or not isinstance(digest['value'], str) or len(digest['value']) != 64 or any(
                        c not in '0123456789abcdef' for c in digest['value']):
                    raise ValueError('invalid SHA256 digest')
                _text(digest['scope'], 'digest scope')
    if kind == 'processing_result' and record['status'] not in {'completed', 'failed'}:
        raise ValueError('invalid processing result status')
    if kind == 'report':
        quality = _decimal(record['quality'], 'quality')
        if not 0 <= quality <= 1:
            raise ValueError('quality outside [0,1]')
        if record['property_id'] == CONDITION_PROPERTY:
            if record['assessment'] == 'not_assessed':
                if record['condition_outcome'] is not None:
                    raise ValueError('unassessed conditions do not produce a Q measurement')
            elif record['assessment'] == 'assessed':
                if record['condition_outcome'] not in {'supports_condition', 'opposes_condition', 'unresolved'}:
                    raise ValueError('invalid condition outcome')
            else:
                raise ValueError('invalid assessment status')
        elif record['assessment'] == 'not_assessed':
            if record['qualification'] is not None or record['outcome'] != 'indeterminate':
                raise ValueError('unassessed is not a reported qualification rejection')
        elif record['assessment'] == 'assessed':
            if type(record['qualification']) is not bool:
                raise ValueError('assessed qualification must be boolean')
            allowed_outcomes = {'buckling_cue', 'suspected', 'local_no_detection'} if record['qualification'] else {'indeterminate'}
            if record['outcome'] not in allowed_outcomes:
                raise ValueError('inconsistent joint R/Y report')
        else:
            raise ValueError('invalid assessment status')
    _json(record)


def _normalized(record):
    result = copy.deepcopy(record)
    for name in ('quality', 'cost_s'):
        if name in result and result[name] is not None:
            # Equal numeric text does not create a different immutable record.
            value = Decimal(result[name])
            sign, digits, exponent = value.as_tuple()
            digits = list(digits)
            while len(digits) > 1 and digits[-1] == 0:
                digits.pop(); exponent += 1
            result[name] = str(Decimal((sign, tuple(digits), exponent))) if value else '0'
    return result


def _key(kind, identity):
    return kind + ':' + identity


class _LineageIssue(Exception):
    def __init__(self, severity, code, keys, message):
        self.issue = {'severity': severity, 'code': code, 'record_keys': sorted(set(keys)), 'message': message}
        super().__init__(message)


class ConditionLedger:
    """Immutable public records; projection is a separate, versioned view."""
    def __init__(self, base_visual_payload, *, condition_model=None, scope_ref='P2_C1:grid.v1',
                 visual_profile=None, condition_profile=None):
        validate_payload(base_visual_payload)
        if base_visual_payload['reports']:
            raise ValueError('base payload must have an empty report history')
        visual_profile = VISUAL_PROFILE if visual_profile is None else visual_profile
        condition_profile = CONDITION_PROFILE if condition_profile is None else condition_profile
        _profile(visual_profile)
        _profile(condition_profile)
        if visual_profile == condition_profile:
            raise ValueError('visual and condition processing profiles must differ')
        _text(scope_ref, 'scope_ref')
        self._base = copy.deepcopy(base_visual_payload)
        self._condition_model = copy.deepcopy(CENTRE_CONDITION_MODEL if condition_model is None else condition_model)
        self._profiles = {PROPERTY: copy.deepcopy(visual_profile),
                          CONDITION_PROPERTY: copy.deepcopy(condition_profile)}
        self._scope_ref = scope_ref
        self._patches = {p['id'] for p in base_visual_payload['scope']['patches']}
        validate_joint_payload(self._joint_payload())
        self._items = {}
        self._messages = {}
        self._deliveries = []
        self._conflicts = []
        self._invalid = []
        self._snapshot_store = []

    def _joint_payload(self):
        return {'schema_version': 'h5.condition_joint.v1',
                'visual': copy.deepcopy(self._base),
                'condition_model': copy.deepcopy(self._condition_model),
                'condition_reports': []}

    def receive(self, message_id, record):
        """Record deliveries separately; never overwrite an existing entity."""
        sequence = len(self._deliveries) + 1
        delivery = {'sequence': sequence, 'message_id': message_id, 'record': copy.deepcopy(record)}
        self._deliveries.append(delivery)
        try:
            _text(message_id, 'message_id')
            _validate(record)
            canonical = _normalized(record)
        except (ValueError, TypeError, InvalidOperation) as exc:
            issue = {'severity': 'pending', 'code': 'invalid_record', 'record_keys': [], 'message': str(exc)}
            self._invalid.append(issue)
            delivery['status'] = 'input_error'
            return {'status': 'input_error', 'sequence': sequence, 'reason': str(exc)}
        identity = _key(record['kind'], record['id'])
        if message_id in self._messages and self._messages[message_id] != canonical:
            original = self._messages[message_id]
            original_identity = _key(original['kind'], original['id'])
            self._conflicts.append({'severity':'conflict', 'code':'message_identity_conflict',
                                    'record_keys':sorted({original_identity,identity}), 'message':'message ID reused with different content',
                                    'first':copy.deepcopy(self._messages[message_id]), 'second':copy.deepcopy(record)})
            delivery['status'] = 'conflict'
            return {'status':'conflict','sequence':sequence}
        self._messages.setdefault(message_id, canonical)
        if identity in self._items:
            first = self._items[identity]
            if first['normalized'] == canonical:
                delivery['status'] = 'duplicate'
                return {'status':'duplicate','sequence':sequence,'record_key':identity}
            self._conflicts.append({'severity':'conflict', 'code':'record_identity_conflict',
                                    'record_keys':[identity], 'message':'immutable record ID has different content',
                                    'first':copy.deepcopy(first['record']), 'second':copy.deepcopy(record)})
            delivery['status'] = 'conflict'
            return {'status':'conflict','sequence':sequence,'record_key':identity}
        self._items[identity] = {'record':copy.deepcopy(record), 'normalized':canonical, 'sequence':sequence}
        delivery['status'] = 'accepted'
        return {'status':'accepted','sequence':sequence,'record_key':identity}

    def audit(self):
        return copy.deepcopy({'schema_version':VERSION, 'deliveries':self._deliveries,
                              'records':list(self._items.values()), 'conflicts':self._conflicts,
                              'invalid_records':self._invalid})

    def project(self):
        issues = copy.deepcopy(self._invalid + self._conflicts)
        by_kind = {kind:{} for kind in FIELDS}
        for entry in self._items.values():
            by_kind[entry['record']['kind']][entry['record']['id']] = entry
        conflicted = {k for issue in self._conflicts for k in issue['record_keys']}
        trace_cache = {}

        def add(severity, code, keys, message):
            issue = {'severity':severity, 'code':code, 'record_keys':sorted(set(keys)), 'message':message}
            if issue not in issues:
                issues.append(issue)

        def lookup(kind, identity):
            key = _key(kind,identity)
            if key in conflicted:
                raise _LineageIssue('conflict','conflicted_parent',[key],'referenced identity has conflicting contents')
            if identity not in by_kind[kind]:
                raise _LineageIssue('pending','missing_parent',[key],'required parent record has not arrived')
            return by_kind[kind][identity]

        def data_roots(identity, visiting=()):
            if identity in trace_cache:
                roots,deps=trace_cache[identity]
                return set(roots),set(deps)
            key=_key('data',identity)
            if identity in visiting:
                raise _LineageIssue('conflict','data_cycle',[key],'data derivation has a cycle')
            row=lookup('data',identity)['record']
            roots=set();deps={key}
            if row['parents']:
                for parent in row['parents']:
                    r,d=data_roots(parent,visiting+(identity,));roots.update(r);deps.update(d)
            elif row['acquisition_id'] is not None:
                aid=row['acquisition_id'];acq=lookup('acquisition',aid)['record']
                deps.add(_key('acquisition',aid))
                if acq['execution_ref'] is not None:
                    lookup('execution',acq['execution_ref']);deps.add(_key('execution',acq['execution_ref']))
                if acq['status']=='failed':
                    raise _LineageIssue('conflict','data_from_failed_acquisition',deps,'failed acquisition cannot generate captured input')
                if acq['status']!='captured' or acq['basis'] not in {'sensor','simulated'}:
                    raise _LineageIssue('pending','unverified_acquisition',deps,'offline assumptions or unknown acquisition are not capture records')
                roots.add(aid)
            else:
                raise _LineageIssue('pending','unknown_data_origin',deps,'raw data has no acquisition or derivation reference')
            trace_cache[identity]=(set(roots),set(deps))
            return roots,deps

        requests={}
        for identity,entry in by_kind['processing_request'].items():
            roots=set();deps={_key('processing_request',identity)}
            try:
                for data_id in entry['record']['inputs']:
                    r,d=data_roots(data_id);roots.update(r);deps.update(d)
                requests[identity]={'roots':roots,'deps':deps,'entry':entry,'error':None}
            except _LineageIssue as exc:
                requests[identity]={'roots':set(),'deps':deps,'entry':entry,'error':exc.issue}

        def request(identity):
            lookup('processing_request',identity)
            data=requests[identity]
            if data['error']:
                error=data['error']
                raise _LineageIssue(error['severity'],error['code'],error['record_keys'],error['message'])
            return data

        def target(row):
            return row['scope_ref'],row['patch_id'],row['property_id']

        def allowed_target(t):
            return t[0]==self._scope_ref and t[1] in self._patches and t[2] in self._profiles

        def covers(req,t):
            targets=req['entry']['record'].get('targets')
            return t in [target(x) for x in targets] if targets is not None else allowed_target(t)

        results={}
        for identity,entry in by_kind['processing_result'].items():
            pid=entry['record']['processing_id']
            results.setdefault(pid,[]).append(entry)
            keys={_key('processing_result',identity),_key('processing_request',pid)}
            if pid not in requests:
                add('pending','result_missing_request',keys,'processing completion has no registered request')
            elif requests[pid]['entry']['sequence']>=entry['sequence']:
                add('conflict','result_before_request',keys,'processing result preceded registration of its request')
            elif requests[pid]['error'] and requests[pid]['error'] not in issues:
                issues.append(copy.deepcopy(requests[pid]['error']))
        for pid,entries in results.items():
            signatures={_json({k:v for k,v in e['normalized'].items() if k!='id'}) for e in entries}
            if len(signatures)>1:
                add('conflict','processing_result_conflict',[_key('processing_result',e['record']['id']) for e in entries],
                    'one processing run has incompatible completion records')

        # All report candidates remain auditable, including nonprimary runs.
        report_groups={};resolved_reports=[]
        for rid,entry in by_kind['report'].items():
            row=entry['record'];pid=row['processing_id'];t=target(row)
            try:
                req=request(pid)
                if req['entry']['sequence']>=entry['sequence']:
                    add('conflict','report_before_request',[_key('report',rid),_key('processing_request',pid)],
                        'report preceded registration of its processing request')
                    continue
                if not covers(req,t):
                    add('conflict','report_outside_requested_targets',[_key('report',rid),_key('processing_request',pid)],
                        'report target was not in the processing request')
                    continue
                if not allowed_target(t):
                    add('out_of_scope','unsupported_target',[_key('report',rid)],'scope/mapping/property does not match this analysis')
                    continue
                if len(req['roots'])!=1:
                    add('out_of_scope','multiple_acquisition_roots',req['deps']|{_key('report',rid)},
                        'multi-acquisition fusion has no approved likelihood in this prototype')
                    continue
                info={'entry':entry,'request':req,'unit':(tuple(sorted(req['roots'])),)+t}
                resolved_reports.append(info)
                report_groups.setdefault((pid,t),[]).append(info)
            except _LineageIssue as exc:
                if exc.issue not in issues:issues.append(exc.issue)
        for infos in report_groups.values():
            signatures={_json({k:v for k,v in x['entry']['normalized'].items() if k!='id'}) for x in infos}
            if len(signatures)>1:
                add('conflict','logical_report_conflict',[_key('report',x['entry']['record']['id']) for x in infos],
                    'one processing run and proposition have incompatible reported results')

        # A captured data root cannot be counted once as V and again as Q.
        # Detect this even before either selected run has returned a report.
        root_properties = {}
        root_keys = {}
        for req in requests.values():
            if req['error'] or len(req['roots']) != 1:
                continue
            row = req['entry']['record']
            properties = {t['property_id'] for t in row.get('targets', [])}
            properties.update(prop for prop, profile in self._profiles.items() if row['profile'] == profile)
            for root in req['roots']:
                root_properties.setdefault(root, set()).update(properties & set(self._profiles))
                root_keys.setdefault(root, set()).update(req['deps'])
        for info in resolved_reports:
            for root in info['request']['roots']:
                root_properties.setdefault(root, set()).add(info['entry']['record']['property_id'])
                root_keys.setdefault(root, set()).update(info['request']['deps'] | {_key('report', info['entry']['record']['id'])})
        for root, properties in root_properties.items():
            if len(properties) > 1:
                add('out_of_scope', 'mixed_capture_channels', root_keys[root],
                    'one capture cannot supply both visual and condition measurements in this prototype')

        selection_groups={}
        for sid,entry in by_kind['selection'].items():
            row=entry['record'];pid=row['processing_id'];t=target(row)
            try:
                req=request(pid)
                deps=req['deps']|{_key('selection',sid)}
                if not allowed_target(t):
                    add('out_of_scope','unsupported_selection_target',deps,'selection targets another scope or property');continue
                if not covers(req,t):
                    add('conflict','selection_outside_request',deps,'selection target is absent from request');continue
                if len(req['roots'])!=1:
                    add('out_of_scope','multiple_acquisition_roots',deps,'fused inputs cannot be treated as one fresh acquisition');continue
                expected_profile = self._profiles[t[2]]
                if req['entry']['record']['profile']!=expected_profile:
                    add('out_of_scope','unapproved_processing_profile',deps,'selected processing profile differs from the predeclared one');continue
                if req['entry']['sequence']>=entry['sequence']:
                    add('conflict','selection_before_request',deps,'main request must be registered before selection');continue
                candidates=[x for x in requests.values() if not x['error'] and x['roots']==req['roots'] and covers(x,t)]
                primary_candidates=[x for x in candidates if x['entry']['record']['profile']==expected_profile]
                first=min(primary_candidates,key=lambda x:x['entry']['sequence'])
                if first['entry']['record']['id']!=pid:
                    add('conflict','not_first_registered_request',deps,'a later request cannot replace the first designated-profile request');continue
                candidate_ids={x['entry']['record']['id'] for x in candidates}
                returned=[e for candidate in candidate_ids for e in results.get(candidate,[])]
                returned += [x['entry'] for x in resolved_reports if x['request']['roots']==req['roots'] and target(x['entry']['record'])==t]
                if any(e['sequence']<=entry['sequence'] for e in returned):
                    add('conflict','late_selection',deps,'a candidate result was already available before selection');continue
                unit=(tuple(sorted(req['roots'])),)+t
                selection_groups.setdefault(unit,[]).append({'entry':entry,'request':req,'deps':deps})
            except _LineageIssue as exc:
                if exc.issue not in issues:issues.append(exc.issue)

        # Explicit targets are an obligation of the first designated-profile
        # request. A missing selection cannot silently shrink its batch.
        for req in requests.values():
            if req['error'] or len(req['roots']) != 1:
                continue
            row = req['entry']['record']
            for declared in row.get('targets', []):
                t = target(declared)
                if not allowed_target(t) or row['profile'] != self._profiles[t[2]]:
                    continue
                candidates = [x for x in requests.values() if not x['error'] and x['roots'] == req['roots']
                              and covers(x, t) and x['entry']['record']['profile'] == self._profiles[t[2]]]
                first = min(candidates, key=lambda x: x['entry']['sequence'])
                unit = (tuple(sorted(req['roots'])),) + t
                if first is req and unit not in selection_groups:
                    add('pending', 'declared_target_not_preselected', req['deps'],
                        'a declared main target has no valid pre-result selection')

        selected=[];chosen_units=set();used_keys=set()
        for unit,selections in selection_groups.items():
            processing_ids={x['entry']['record']['processing_id'] for x in selections}
            if len(processing_ids)>1:
                add('conflict','multiple_main_runs',[k for x in selections for k in x['deps']],
                    'one acquisition/proposition cannot have multiple main processing runs');continue
            selection=min(selections,key=lambda x:x['entry']['sequence'])
            pid=selection['entry']['record']['processing_id'];deps=set(selection['deps'])
            completion=results.get(pid,[])
            if not completion:
                add('pending','main_processing_pending',deps,'the designated run has not completed');continue
            if any(x['record']['status']=='failed' for x in completion):
                add('pending','main_processing_failed',deps,'designated run failed; no automatic fallback');continue
            completed=min(completion,key=lambda x:x['sequence'])
            deps.add(_key('processing_result',completed['record']['id']))
            candidates=report_groups.get((pid,unit[1:]),[])
            if not candidates:
                add('pending','main_report_missing',deps,'completed designated run has no report for this proposition');continue
            first=min(candidates,key=lambda x:x['entry']['sequence'])
            row=first['entry']['record'];deps.add(_key('report',row['id']))
            if completed['sequence']>first['entry']['sequence']:
                add('conflict','report_before_completion',deps,'report arrived before the run completion record');continue
            if row['assessment']!='assessed':
                add('out_of_scope','assessment_not_performed',deps,'unassessed preconditions are not a qualification rejection');continue
            report={'id':'prov:'+_digest(unit), 'patch_id':row['patch_id'], 'source_group':row['source_group'],
                    'repeat_group':row['repeat_group'], 'modality':row['modality'], 'quality':row['quality']}
            probe = self._joint_payload()
            if row['property_id'] == CONDITION_PROPERTY:
                report['outcome'] = row['condition_outcome']
                probe['condition_reports'] = [report]
            else:
                report.update(qualification=row['qualification'], outcome=row['outcome'])
                probe['visual']['reports'] = [report]
            try:
                validate_joint_payload(probe)
            except OutOfScope as exc:
                add('out_of_scope','report_model_scope',deps,str(exc));continue
            except InputError as exc:
                add('conflict','invalid_projected_report',deps,str(exc));continue
            selected.append({'unit':unit,'report':report,'report_id':row['id'],
                             'property_id':row['property_id'],
                             'report_aliases':[x['entry']['record']['id'] for x in candidates],
                             'processing_id':pid,'selection_id':selection['entry']['record']['id'],
                             'sequence':first['entry']['sequence'],'record_keys':sorted(deps)})
            chosen_units.add(unit);used_keys.update(deps)
        for info in resolved_reports:
            if info['unit'] not in selection_groups:
                add('pending','no_predeclared_main_run',info['request']['deps']|{_key('report',info['entry']['record']['id'])},
                    'this acquisition/proposition has no valid predeclared main run')
        selected.sort(key=lambda x:(x['sequence'],x['report']['patch_id']))
        payload = self._joint_payload()
        payload['visual']['reports'] = [copy.deepcopy(x['report']) for x in selected if x['property_id'] == PROPERTY]
        payload['condition_reports'] = [copy.deepcopy(x['report']) for x in selected if x['property_id'] == CONDITION_PROPERTY]
        try:
            validate_joint_payload(payload)
        except OutOfScope as exc:
            add('out_of_scope', 'joint_model_scope', used_keys, str(exc))
        except InputError as exc:
            add('conflict', 'invalid_joint_projection', used_keys, str(exc))
        for aid,entry in by_kind['acquisition'].items():
            if entry['record']['status']=='failed':
                add('notice','acquisition_failed',[_key('acquisition',aid)],'failed attempt retained without a target report')
        severity={x['severity'] for x in issues}
        status='conflict' if 'conflict' in severity else 'out_of_scope' if 'out_of_scope' in severity else 'pending' if 'pending' in severity else 'ready'
        costs=[e['record']['cost_s'] for e in by_kind['execution'].values()]
        counts={'deliveries':len(self._deliveries),'unique_records':len(self._items),
                'acquisitions':len(by_kind['acquisition']),
                'captured_acquisitions':sum(e['record']['status']=='captured' for e in by_kind['acquisition'].values()),
                'acquisition_failures':sum(e['record']['status']=='failed' for e in by_kind['acquisition'].values()),
                'data_objects':len(by_kind['data']),'processing_requests':len(requests),
                'reports':len(by_kind['report']),'projected_reports':len(selected),
                'projected_visual_reports':len(payload['visual']['reports']),
                'projected_condition_reports':len(payload['condition_reports']),
                'known_execution_cost_s':str(sum((Decimal(x) for x in costs if x is not None),Decimal(0))),
                'unknown_cost_executions':sum(x is None for x in costs)}
        projection_id=_digest({'schema':VERSION,'scope_ref':self._scope_ref,'profiles':self._profiles,'payload':payload})
        return {'schema_version':VERSION,'status':status,'payload':payload,'selected':selected,
                'issues':issues,'projection_id':projection_id,'counts':counts,'record_keys':sorted(used_keys),
                'independence_established':False,'complete_received_history_supported':status=='ready'}

    def infer_snapshot(self):
        """Only an entirely usable projection is presented as current."""
        projection=self.project()
        if projection['status']!='ready':
            return {'status':projection['status'],'projection':projection,'posterior':None,
                    'snapshot_id':None,'current':False,'needs_review':projection['status']=='conflict'}
        for stored in self._snapshot_store:
            if stored['projection']['projection_id']==projection['projection_id']:
                result=copy.deepcopy(stored)
                valid = stored['valid_at_creation'] and stored['posterior']['status']=='ok'
                result.update(current=valid,needs_review=False,cache_hit=True)
                # Reuse the numerical posterior, but expose today's audit view.
                # The originally stored snapshot remains immutable.
                result['projection']=projection
                result['view_at_delivery_sequence']=len(self._deliveries)
                return result
        from forensics.inference.h5_condition import infer
        posterior=infer(copy.deepcopy(projection['payload']))
        result={'status':'ready' if posterior['status']=='ok' else posterior['status'],
                'projection':projection,'posterior':posterior,
                'snapshot_id':'snapshot:'+projection['projection_id'],'current':posterior['status']=='ok',
                'valid_at_creation':posterior['status']=='ok','needs_review':False,'cache_hit':False,
                'view_at_delivery_sequence':len(self._deliveries)}
        self._snapshot_store.append(copy.deepcopy(result))
        return copy.deepcopy(result)

    def snapshots(self):
        projection=self.project()
        conflict_keys={k for issue in projection['issues'] if issue['severity']=='conflict' for k in issue['record_keys']}
        output=[]
        for stored in self._snapshot_store:
            row=copy.deepcopy(stored)
            affected=bool(set(row['projection']['record_keys']) & conflict_keys)
            row['needs_review']=affected
            row['current']=(row['valid_at_creation'] and not affected and projection['status']=='ready'
                            and row['projection']['projection_id']==projection['projection_id'])
            output.append(row)
        return output
