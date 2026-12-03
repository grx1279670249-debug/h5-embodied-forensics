"""Private evaluation of the P2 mixed work order, independent of controllers.

This module does not import the simulator, selector, belief updater or public
state consumer. Event probability, unknown-instance inventory and continuous
measurement are scored on their own declared scopes and denominators.
"""
from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import asdict, dataclass
import hashlib
import json
import math

VERSION = 'h5.p2_mixed_evaluation.v1'
COST_KEYS = ('request_checks', 'movement', 'preparation', 'acquisition', 'processing')
TOL = 1e-9


class EvaluationError(ValueError):
    pass


def _need(value, message):
    if not value:
        raise EvaluationError(message)


def _number(value, label, *, minimum=None):
    _need(type(value) in (int, float) and math.isfinite(value), label + ': finite number required')
    result = float(value)
    _need(minimum is None or result >= minimum, label + ': below minimum')
    return result


def _probability(value, label):
    result = _number(value, label, minimum=0.)
    _need(result <= 1., label + ': probability exceeds one')
    return result


def _same(left, right, label):
    _need(abs(_number(left, label) - _number(right, label)) <= TOL, label + ': values differ')


def _fraction(numerator, denominator):
    return numerator / denominator if denominator else None


def _hash(value):
    try:
        text = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise EvaluationError('finite JSON record required') from exc
    return hashlib.sha256(text.encode()).hexdigest()


@dataclass(frozen=True)
class EvaluationConfig:
    # Evaluation matching has its own declared tolerance. It is not a sensor
    # precision claim, consumer association setting, or engineering threshold.
    inventory_match_tolerance_m: float = .05

    def __post_init__(self):
        _need(_number(self.inventory_match_tolerance_m, 'inventory match tolerance') > 0.,
              'inventory matching requires a positive tolerance')


def surface_distance(surface, left, right):
    """Independent UV distance with a periodic horizontal cylinder coordinate."""
    _need(isinstance(left, (list, tuple)) and isinstance(right, (list, tuple))
          and len(left) == len(right) == 2, 'two finite UV coordinates required')
    lu, lv = (_number(x, 'UV coordinate') for x in left)
    ru, rv = (_number(x, 'UV coordinate') for x in right)
    width = _number(surface['width_m'], 'surface width', minimum=0.)
    _need(width > 0., 'positive surface width required')
    periodic = surface.get('periodic_u', surface.get('kind') == 'cylinder')
    _need(type(periodic) is bool, 'explicit Boolean periodic-U declaration required')
    _need(surface.get('kind') in ('plane', 'cylinder') and periodic == (surface['kind'] == 'cylinder'),
          'surface kind and periodic coordinate declaration differ')
    du = abs(lu - ru)
    if periodic:
        du %= width
        du = min(du, width - du)
    return math.hypot(du, lv - rv)


def match_inventory_instances(truth, predictions, surfaces, tolerance_m=.05):
    """Maximum-cardinality category-aware one-to-one matching.

    Distance and stable IDs order augmenting paths. This is a deterministic
    matching convention, not a claim that the total matched distance is minimal.
    """
    _need(_number(tolerance_m, 'matching tolerance') > 0., 'positive matching tolerance required')
    _need(isinstance(truth, list) and isinstance(predictions, list), 'instance lists required')
    for rows, key in ((truth, 'truth_id'), (predictions, 'track_id')):
        ids = [r.get(key) for r in rows]
        _need(all(isinstance(x, str) and x for x in ids) and len(ids) == len(set(ids)),
              'distinct nonempty instance IDs required')
        for row in rows:
            _need(row.get('surface_id') in surfaces and isinstance(row.get('category'), str) and row['category'],
                  'registered instance surface and category required')
            surface_distance(surfaces[row['surface_id']], row['uv_m'], row['uv_m'])
    adjacency = {}
    for i, prediction in enumerate(predictions):
        choices = []
        for j, target in enumerate(truth):
            if prediction['surface_id'] != target['surface_id'] or prediction['category'] != target['category']:
                continue
            distance = surface_distance(surfaces[target['surface_id']], prediction['uv_m'], target['uv_m'])
            if distance <= tolerance_m:
                choices.append((distance, target['truth_id'], j))
        adjacency[i] = sorted(choices)
    owner = {}

    def augment(i, visited):
        for _, _, j in adjacency[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owner or augment(owner[j], visited):
                owner[j] = i
                return True
        return False

    for i in sorted(adjacency, key=lambda n: predictions[n]['track_id']):
        augment(i, set())
    return {i: j for j, i in owner.items()}


def _position_loss(ids, probabilities, cells, areas):
    ids = sorted(ids)
    total = math.fsum(areas[p] for p in ids)
    squared = {p: (probabilities[p] - int(cells[p]['b'])) ** 2 for p in ids}
    return dict(positions=len(ids), area_m2=total,
                area_brier=_fraction(math.fsum(areas[p] * squared[p] for p in ids), total),
                position_brier=_fraction(math.fsum(squared.values()), len(ids)),
                mean_probability=_fraction(math.fsum(probabilities[p] for p in ids), len(ids)))


def _residual_summary(errors):
    return dict(compared_values=len(errors),
                signed_bias=math.fsum(errors) / len(errors) if errors else None,
                mae=math.fsum(abs(x) for x in errors) / len(errors) if errors else None,
                rmse=math.sqrt(math.fsum(x*x for x in errors) / len(errors)) if errors else None)


ATTRIBUTE_UNITS = {'length_m': 'm', 'width_m': 'm', 'area_m2': 'm2', 'exposed_rebar': 'bool'}
OBSERVATION_FIELDS = {'schema_version', 'id', 'task_id', 'task_kind', 'component_id', 'scope_ref', 'source_id',
                      'execution_id', 'capture_root', 'processing_id', 'processing_profile', 'status',
                      'coverage', 'detections', 'measurements', 'reports'}


def _map(records, key, label):
    if isinstance(records, dict):
        result = dict(records)
        _need(all(isinstance(k, str) and k and isinstance(v, dict) and v.get(key, k) == k
                  for k, v in result.items()), label + ': mapping identities differ')
        return result
    _need(isinstance(records, list), label + ': list or mapping required')
    result = {v[key]: v for v in records}
    _need(len(result) == len(records), label + ': duplicate identity')
    return result


def _registry(task):
    _need(isinstance(task, dict) and isinstance(task.get('registry'), dict), 'complete public task registry required')
    registry = task['registry']
    _need(bool(registry), 'nonempty mixed registry required')
    for tid, entry in registry.items():
        _need(entry.get('task_id') == tid and entry.get('task_kind') in ('severe', 'inventory', 'bearing'),
              'registered task identity/kind differs')
        _need(isinstance(entry.get('component_id'), str) and isinstance(entry.get('scope_ref'), str),
              'registered component and scope required')
        patches = entry.get('patches')
        _need(isinstance(patches, dict) and patches, 'complete task patch mapping required')
        declared = set(entry.get('full_scope_patch_ids', patches))
        _need(declared == set(patches), 'task full scope differs from its patch mapping')
        supported = set(entry['supported_patch_ids'])
        _need(supported <= declared and set(entry['unsupported_patch_ids']) == declared - supported,
              'task opportunity partition differs')
        surface = entry['surface']
        _need(surface.get('surface_id', surface.get('id')) is not None, 'task surface identity required')
        for pid, patch in patches.items():
            _need(patch.get('id', pid) == pid and _number(patch['area_m2'], 'patch area') > 0.,
                  'positive registered patch area required')
    return registry


def _reading(reading, unit, *, signed=False):
    _need(isinstance(reading, dict) and reading.get('status') in ('estimated', 'unknown', 'not_observable'),
          'typed property reading required')
    _need(reading.get('unit') == unit, 'property unit differs from contract')
    if reading['status'] == 'estimated':
        if unit == 'bool':
            _need(type(reading.get('value')) is bool and reading.get('std') is None,
                  'Boolean property must not invent Gaussian uncertainty')
        else:
            _number(reading.get('value'), 'property value', minimum=None if signed else 0.)
            _number(reading.get('std'), 'property uncertainty', minimum=0.)
    else:
        _need(reading.get('value') is None and reading.get('std') is None, 'unavailable property must retain null value/std')


def _observation_sources(entry, observations):
    _need(isinstance(observations, list), 'actual typed observation list required')
    ids = set(); roots = set(); by_id = {}
    for obs in observations:
        _need(isinstance(obs, dict) and isinstance(obs.get('id'), str) and obs['id'] not in ids,
              'unique actual typed observation ID required')
        _need(set(obs) == OBSERVATION_FIELDS, 'typed observation envelope has missing or extra fields')
        _need(obs.get('schema_version') == 'h5.mixed_observation.v1', 'unsupported typed observation schema')
        _need(obs.get('task_id') == entry['task_id'] and obs.get('task_kind') == entry['task_kind']
              and obs.get('component_id') == entry['component_id'] and obs.get('scope_ref') == entry['scope_ref'],
              'typed observation assigned to another task')
        root = obs.get('capture_root')
        _need(isinstance(root, str) and root and root not in roots and obs.get('source_id') == 'visual_0',
              'one actual shared-source capture per observation required')
        _need(obs.get('status') == 'completed' and isinstance(obs.get('processing_id'), str)
              and isinstance(obs.get('execution_id'), str) and bool(obs.get('processing_profile')),
              'completed processing and physical source references required')
        ids.add(obs['id']); roots.add(root); by_id[obs['id']] = obs
    return by_id


def _coverage(entry, observations, state):
    ids = set(entry['patches']); supported = set(entry['supported_patch_ids'])
    observed = set(); no_information = set(); zero = set(); clues = set(); events = Counter()
    observed_counts = Counter(); no_information_counts = Counter(); observed_ids = {p: [] for p in ids}
    last_events = {}; best_events = {}; best_quality = {}
    quality_min = _number(entry['quality_min_inclusive'], 'task quality gate', minimum=0.)
    _need(quality_min <= 1., 'task quality gate exceeds one')
    for obs in observations:
        seen = set()
        _need(isinstance(obs.get('coverage'), list), 'typed coverage list required')
        for row in obs['coverage']:
            pid = row.get('patch_id')
            _need(pid in ids and pid not in seen, 'coverage row outside task or duplicated')
            seen.add(pid); events[pid] += 1
            status = row.get('status'); q = row.get('quality')
            _need(status in ('observed', 'no_information', 'not_observed'), 'unknown coverage status')
            if q is not None:
                _need(0. <= _number(q, 'coverage quality') <= 1., 'coverage quality outside unit interval')
            event = dict(row, observation_id=obs['id'], capture_root=obs['capture_root'], source_id=obs['source_id'],
                         processing_id=obs['processing_id'], clue_bearing_capture=bool(obs['detections']),
                         zero_detection_capture=(not obs['detections']) if entry['task_kind'] == 'inventory' else None)
            last_events[pid] = event
            if status == 'observed':
                _need(pid in supported and q is not None and q + TOL >= quality_min,
                      'observed scope lacks declared quality-qualified opportunity')
                observed.add(pid)
                observed_counts[pid] += 1; observed_ids[pid].append(obs['id'])
                if pid not in best_quality or q > best_quality[pid]:
                    best_quality[pid] = q; best_events[pid] = event
                if entry['task_kind'] == 'inventory' and not obs['detections']: zero.add(pid)
                if obs['detections']: clues.add(pid)
            elif status == 'no_information':
                no_information.add(pid)
                no_information_counts[pid] += 1
    coverage = state.get('coverage')
    _need(isinstance(coverage, dict) and set(coverage) == ids, 'state omitted registered coverage cells')
    for pid, cell in coverage.items():
        _need(cell.get('has_observed_report') is (pid in observed), 'state coverage invents or omits an observed report')
        _need(cell.get('has_zero_detection_evidence') is (pid in zero), 'zero detections improperly expanded beyond processed scope')
        _need(cell.get('has_clue_bearing_capture') is (pid in clues), 'capture clue coverage differs')
        if 'events' in cell:
            _need(len(cell['events']) == events[pid], 'coverage event count differs from actual observations')
        else:
            _need(cell.get('observed_report_count') == observed_counts[pid]
                  and cell.get('no_information_count') == no_information_counts[pid]
                  and cell.get('observed_observation_ids') == observed_ids[pid],
                  'compact coverage counts differ from actual observations')
        _need(cell.get('processed_entry_count', events[pid]) == events[pid]
              and cell.get('best_observed_quality') == best_quality.get(pid), 'coverage quality or processing count was invented')
        for key, expected in (('last_event', last_events.get(pid)), ('best_observed_source', best_events.get(pid))):
            if key not in cell: continue  # Full audit views may use only their explicit event history.
            actual = cell[key]
            _need(actual is None if expected is None else isinstance(actual, dict) and all(actual.get(k) == v for k, v in expected.items()),
                  'coverage summary has no matching actual event: '+key)
    _need(state.get('observed_patch_ids') == sorted(observed)
          and state.get('unsearched_patch_ids') == sorted(ids - observed), 'state coverage summary differs')
    area = {pid: float(entry['patches'][pid]['area_m2']) for pid in ids}
    total = math.fsum(area.values()); observed_area = math.fsum(area[p] for p in observed)
    return dict(full_positions=len(ids), supported_positions=len(supported), observed_positions=len(observed),
                no_observed_report_positions=len(ids-observed), unobserved_supported_positions=len(supported-observed),
                unsupported_positions=len(ids-supported), no_observed_report_patch_ids=sorted(ids-observed),
                unobserved_supported_patch_ids=sorted(supported-observed), unsupported_patch_ids=sorted(ids-supported),
                full_area_m2=total, observed_area_m2=observed_area,
                observed_area_fraction=_fraction(observed_area, total),
                observed_supported_area_fraction=_fraction(observed_area, math.fsum(area[p] for p in supported)),
                zero_detection_positions=len(zero), clue_bearing_capture_positions=len(clues),
                only_no_information_positions=len(no_information-observed),
                coverage_is_not_completeness_or_engineering_sufficiency=True)


def _source_reading(observation, reading, detection_id=None):
    out = dict(reading)
    out.update(observation_id=observation['id'], capture_root=observation['capture_root'],
               source_id=observation['source_id'], execution_id=observation['execution_id'],
               processing_id=observation['processing_id'])
    if detection_id is not None: out['detection_id'] = detection_id
    return out


def _property_view(view, expected, *, frozen=False):
    _need(isinstance(view, dict), 'property view required')
    if 'estimates' in view:
        _need(view['estimates'] == expected, 'property history differs from actual typed observations')
    else:
        refs = [{k: r[k] for k in ('observation_id', 'capture_root', 'source_id', 'status')}
                | ({'detection_id': r['detection_id']} if 'detection_id' in r else {}) for r in expected]
        _need(view.get('estimate_count') == len(expected) and view.get('estimate_refs') == refs,
              'compact property references differ from actual observations')
    valid = [r for r in expected if r['status'] == 'estimated']
    _need(view.get('valid_estimate_count') == len(valid), 'property valid count differs')
    _need(view.get('capture_roots') == sorted({r['capture_root'] for r in expected}), 'property sources differ')
    best = view.get('best_single')
    if view.get('current'):
        _need(not frozen and view.get('status') == 'estimated' and not view.get('conflicts')
              and best in valid, 'current estimate has no conflict-free actual source')
        _need(best == (valid[0] if best['unit'] == 'bool' else min(valid, key=lambda r: r['std'])),
              'best-single estimate invented precision or changed selection')
    else:
        _need(best is None, 'noncurrent property must not publish its historical best as current')
    if frozen or view.get('status') in ('conflict', 'provenance_conflict'):
        _need(view.get('current') is False and best is None, 'conflicted property retained a current answer')
    return best


def _task_evidence(entry, state, observations):
    by_id = _observation_sources(entry, observations)
    _need(state.get('task_id') == entry['task_id'] and state.get('task_kind') == entry['task_kind']
          and state.get('component_id') == entry['component_id'] and state.get('scope_ref') == entry['scope_ref'],
          'typed state belongs to another task')
    _need(state.get('required_properties') == entry['required_properties']
          and state.get('property_contracts') == entry.get('property_contracts', {})
          and state.get('reference_id') == entry.get('reference_id', entry.get('reference_surface_id'))
          and state.get('semantic_declaration') == entry.get('semantic_declaration'),
          'typed state changed registered property semantics')
    if 'accepted_observations' in state:
        _need(state['accepted_observations'] == observations, 'state evidence differs from actual executed observations')
    else:
        _need(state.get('accepted_observation_ids') == [o['id'] for o in observations]
              and state.get('accepted_observation_count') == len(observations), 'compact accepted observations differ')
    _need(state.get('accepted_capture_roots') == [o['capture_root'] for o in observations], 'accepted capture roots differ')
    _need(state.get('full_task_complete') is False and state.get('completion_claim') is None,
          'typed task cannot claim uncalibrated completion')
    _need(type(state.get('current')) is bool, 'explicit typed-state currency required')
    _need(state.get('current') is (state.get('status') == 'ready'), 'typed-state readiness differs')
    return by_id, _coverage(entry, observations, state)


def _inventory_task(entry, state, truths, observations, config):
    by_id, coverage = _task_evidence(entry, state, observations)
    surface = entry['surface']; sid = surface.get('surface_id', surface.get('id'))
    _need(isinstance(truths, list), 'complete private inventory instance list required')
    requirements = entry['required_properties']
    for target in truths:
        _need(target.get('surface_id') == sid and target.get('component_id') == entry['component_id']
              and target.get('category') in requirements, 'private inventory instance outside requested scope')
        _need(isinstance(target.get('attributes'), dict), 'private instance attributes required')
    current = state['current']
    predictions = state.get('tracks')
    _need(isinstance(predictions, list) and isinstance(state.get('ambiguous_detections'), list), 'tracks and ambiguities required')
    seen_detection_sources = set(); missing_properties = 0
    for track in predictions:
        _need(track.get('surface_id') == sid and track.get('category') in requirements, 'inventory track outside its task')
        if 'observations' in track:
            references = track['observations']
        else:
            references = track.get('observation_refs')
            _need(isinstance(references, list) and track.get('observation_count') == len(references),
                  'compact track observations omitted')
        _need(bool(references), 'inventory track has no actual detection source')
        source_readings = {name: [] for name in requirements[track['category']]}
        position_sources = []
        for reference in references:
            oid, did = reference.get('observation_id'), reference.get('detection_id')
            _need(oid in by_id, 'track refers to an unexecuted observation')
            obs = by_id[oid]
            matches = [d for d in obs['detections'] if d['id'] == did]
            _need(len(matches) == 1 and (oid, did) not in seen_detection_sources,
                  'one capture detection was omitted or duplicated across tracks')
            seen_detection_sources.add((oid, did)); detection = matches[0]
            _need(reference.get('capture_root') == obs['capture_root'] and reference.get('source_id') == obs['source_id'],
                  'track capture/source reference differs')
            _need(detection['surface_id'] == track['surface_id'] and detection['category'] == track['category'],
                  'track category or surface differs from its actual detections')
            if 'uv_m' in reference:
                _need(all(reference[k] == detection[k] for k in ('surface_id', 'uv_m', 'position_std_m', 'attributes')),
                      'track rewrote source detection content')
            position_sources.append(detection)
            for name, reading in detection['attributes'].items():
                _need(name in source_readings, 'detection property outside category requirements')
                _reading(reading, ATTRIBUTE_UNITS[name])
                source_readings[name].append(_source_reading(obs, reading, did))
        for source in position_sources:
            std = source['position_std_m']
            _need(isinstance(std, list) and len(std) == 2 and all(_number(x, 'position std', minimum=0.) >= 0 for x in std),
                  'two nonnegative positional uncertainties required')
        best_position = min(position_sources, key=lambda d: math.fsum(s*s for s in d['position_std_m']))
        _need(track['uv_m'] == best_position['uv_m'] and track['position_std_m'] == best_position['position_std_m'],
              'track position is not its declared single observed reference')
        _need(set(track['attributes']) == set(source_readings), 'track omitted required property states')
        for name, expected in source_readings.items():
            best = _property_view(track['attributes'][name], expected, frozen=not current)
            missing_properties += best is None
    ambiguous_sources = set()
    for item in state['ambiguous_detections']:
        oid = item.get('observation_id'); detection = item.get('detection', {})
        key = (oid, detection.get('id'))
        _need(oid in by_id and key not in seen_detection_sources and key not in ambiguous_sources,
              'ambiguous detection source duplicated or absent')
        obs = by_id[oid]
        _need(detection in obs['detections'] and item.get('capture_root') == obs['capture_root']
              and item.get('source_id') == obs['source_id'], 'ambiguous detection content was rewritten')
        ambiguous_sources.add(key)
    actual_detection_sources = {(o['id'], d['id']) for o in observations for d in o['detections']}
    _need(actual_detection_sources == seen_detection_sources | ambiguous_sources,
          'state silently omitted or invented an actual inventory detection')
    result = dict(task_id=entry['task_id'], component_id=entry['component_id'], scope_ref=entry['scope_ref'],
        status='ASSESSED' if current else 'NOT_ASSESSED', unassessed_reason=None if current else 'task_provenance_not_current',
        true_instance_count=len(truths), reported_track_count=len(predictions) if current else None,
        historical_track_count=len(predictions), ambiguous_detection_count=len(state['ambiguous_detections']),
        coverage=coverage, instance_metrics=None, attribute_metrics=None,
        unresolved_obligation=True, engineering_completeness_assessed=False, engineering_completion_claim=False)
    if not current:
        return result
    matches = match_inventory_instances(truths, predictions, {sid: surface}, config.inventory_match_tolerance_m)
    omitted = set(range(len(truths))) - set(matches.values())
    extra = set(range(len(predictions))) - set(matches)
    nearby = {i: {j for j, target in enumerate(truths)
                 if prediction['category'] == target['category'] and
                 surface_distance(surface, prediction['uv_m'], target['uv_m']) <= config.inventory_match_tolerance_m}
              for i, prediction in enumerate(predictions)}
    duplicate = {i for i in extra if nearby[i] & set(matches.values())}
    merge = {j for j in omitted if any(j in nearby[i] for i in matches)}
    wrong_category = {i for i in extra if any(predictions[i]['category'] != t['category'] and
        surface_distance(surface, predictions[i]['uv_m'], t['uv_m']) <= config.inventory_match_tolerance_m for t in truths)}
    match_rows = []; attributes = []; errors = {}; boolean = Counter(); required_attributes = 0
    by_truth = {j: i for i, j in matches.items()}
    for j, target in enumerate(truths):
        predicted = predictions[by_truth[j]] if j in by_truth else None
        for name in requirements[target['category']]:
            required_attributes += 1
            reading = None if predicted is None else predicted['attributes'][name]['best_single']
            reason = ('instance_not_matched' if predicted is None else 'current_attribute_unavailable' if reading is None else
                      'private_reference_missing' if name not in target['attributes'] else None)
            error = None; exact = None
            if reason is None:
                truth_value = target['attributes'][name]
                if ATTRIBUTE_UNITS[name] == 'bool':
                    _need(type(truth_value) is bool, 'Boolean private property required')
                    exact = reading['value'] is truth_value; boolean['compared'] += 1; boolean['correct'] += exact
                else:
                    error = reading['value'] - _number(truth_value, 'private inventory property', minimum=0.)
                    errors.setdefault(name, []).append(error)
            attributes.append(dict(truth_id=target['truth_id'], track_id=None if predicted is None else predicted['track_id'],
                property_id=name, unit=ATTRIBUTE_UNITS[name], compared=reason is None, unavailable_reason=reason,
                signed_error=error, boolean_correct=exact))
    for i, j in sorted(matches.items()):
        match_rows.append(dict(track_id=predictions[i]['track_id'], truth_id=truths[j]['truth_id'],
            distance_m=surface_distance(surface, predictions[i]['uv_m'], truths[j]['uv_m'])))
    result.update(instance_metrics=dict(matches=match_rows, matched_instances=len(matches), omissions=len(omitted),
        extra_predictions=len(extra), false_positive_predictions=len(extra),
        duplicate_or_split_prediction_count=len(duplicate), spurious_prediction_count=len(extra-duplicate),
        merge_candidate_omission_count=len(merge), nearby_wrong_category_prediction_count=len(wrong_category),
        precision=_fraction(len(matches), len(predictions)), recall=_fraction(len(matches), len(truths)),
        split_merge_are_spatial_diagnostics_not_identified_causes=True,
        omitted_truth_ids=sorted(truths[j]['truth_id'] for j in omitted),
        unmatched_track_ids=sorted(predictions[i]['track_id'] for i in extra)),
        attribute_metrics=dict(required_truth_properties=required_attributes,
            compared_truth_properties=sum(r['compared'] for r in attributes),
            current_reported_track_property_gaps=missing_properties, per_property=attributes,
            numeric_errors={name: _residual_summary(values) for name, values in errors.items()},
            exposed_rebar=dict(compared_values=boolean['compared'], correct_values=boolean['correct'],
                               disagreement_rate=_fraction(boolean['compared']-boolean['correct'], boolean['compared'])),
            engineering_accuracy_tolerance_assessed=False))
    return result


def _bearing_task(entry, state, truth, observations):
    _, coverage = _task_evidence(entry, state, observations)
    required = entry['required_properties']
    _need(isinstance(required, list) and set(required) == {'offset_m', 'gap_m'} and len(required) == 2,
          'declared bearing must retain both offset and gap obligations')
    _need(isinstance(truth, dict), 'private known-bearing reference required')
    reference = entry.get('reference_id', entry.get('reference_surface_id'))
    _need(truth.get('reference_id', truth.get('reference_surface_id')) == reference,
          'private bearing reference differs from public task')
    _need(set(state.get('properties', {})) == set(required), 'state omitted a known-bearing property obligation')
    rows = []; raw_errors = {}; current_errors = {}
    for name in required:
        contract = entry['property_contracts'][name]
        _need(contract['unit'] == 'm' and contract['axis'] == ('world_y_positive' if name == 'offset_m' else 'world_z_positive')
              and contract['nominal_value'] == 0., 'unsupported first mixed-package measurement semantics')
        records = []
        for obs in observations:
            if name not in obs['measurements']: continue
            reading = obs['measurements'][name]
            _reading(reading, 'm', signed=True)
            _need(reading.get('axis') == contract['axis'] and reading.get('nominal_value') == contract['nominal_value'],
                  'bearing axis or nominal value changed')
            _need(reading.get('reference_id') in (None, reference) and type(reading.get('reference_observed')) is bool,
                  'bearing reference identity/observation flag invalid')
            if reading['status'] == 'estimated':
                _need(reading['reference_id'] == reference and reading['reference_observed'] is True,
                      'numeric bearing estimate lacks the actually observed registered reference')
                _need(any(c['status'] == 'observed' for c in obs['coverage']), 'numeric estimate lacks observed target scope')
            records.append(_source_reading(obs, reading))
        view = state['properties'][name]
        best = _property_view(view, records, frozen=not state['current'])
        valid = [r for r in records if r['status'] == 'estimated']
        truth_available = name in truth and truth[name] is not None
        truth_value = _number(truth[name], 'private bearing truth') if truth_available else None
        if name == 'gap_m' and truth_available:
            _need(truth_value >= 0., 'true geometric opening cannot be negative')
        errors = [] if not truth_available else [r['value'] - truth_value for r in valid]
        raw_errors[name] = errors
        error = None if best is None or not truth_available else best['value'] - truth_value
        current_errors[name] = [] if error is None else [error]
        rows.append(dict(component_id=entry['component_id'], task_id=entry['task_id'], property_id=name,
            unit='m', axis=contract['axis'], nominal_value=contract['nominal_value'], reference_id=reference,
            obligation_count=1, actual_property_status_received=bool(records), received_status_count=len(records),
            ever_valid_numeric_observation=bool(valid), valid_numeric_observation_count=len(valid),
            current_estimate_available=best is not None, current_state_status=view['status'],
            current_estimate=None if best is None else best['value'],
            current_std=None if best is None else best['std'], private_truth_available=truth_available,
            signed_current_error=error, absolute_current_error=None if error is None else abs(error),
            raw_observation_errors=_residual_summary(errors),
            negative_estimates_are_retained_without_clipping=True,
            engineering_tolerance_assessed=False, within_engineering_tolerance=None))
    return dict(task_id=entry['task_id'], component_id=entry['component_id'], scope_ref=entry['scope_ref'],
        status='ASSESSED' if state['current'] else 'NOT_ASSESSED',
        unassessed_reason=None if state['current'] else 'task_provenance_not_current',
        required_property_count=len(required), actual_status_observed_properties=sum(r['actual_property_status_received'] for r in rows),
        properties_with_valid_numeric_observation=sum(r['ever_valid_numeric_observation'] for r in rows),
        current_estimated_properties=sum(r['current_estimate_available'] for r in rows),
        private_reference_missing_properties=sum(not r['private_truth_available'] for r in rows),
        property_results=rows, current_errors={p: _residual_summary(e) for p, e in current_errors.items()},
        raw_observation_errors={p: _residual_summary(e) for p, e in raw_errors.items()}, coverage=coverage,
        unresolved_obligation=True, qualified_completion_rate=None, engineering_tolerance_assessed=False,
        engineering_completion_claim=False)


def _severe_scores(registry, snapshot, private, expected_reports, nominal_targets):
    entries = {r['component_id']: r for r in registry.values() if r['task_kind'] == 'severe'}
    _need(len(entries) == sum(r['task_kind'] == 'severe' for r in registry.values()), 'duplicate severe component task')
    components = snapshot.get('components'); worlds = private.get('worlds')
    _need(isinstance(components, dict) and set(components) == set(entries)
          and isinstance(worlds, dict) and set(worlds) == set(entries), 'complete severe component state and truth required')
    results = {}; allp = {}; allcells = {}; allareas = {}; unavailable = []
    for cid, entry in entries.items():
        state = components[cid]; ids = set(entry['patches']); supported = set(entry['supported_patch_ids'])
        truth = worlds[cid]['cells']
        _need(set(truth) == ids and all(type(c.get('b')) is bool and c.get('e') is True and c.get('m') is False for c in truth.values()),
              'severe true scope or reliable-channel semantics changed')
        reports = expected_reports.get(cid, [])
        _need(state.get('reports') == reports, 'column evidence differs from actual severe-report history')
        counts = Counter(r['patch_id'] for r in reports)
        _need(state.get('report_counts') == {p: counts[p] for p in ids} and max(counts.values(), default=0) <= 32,
              'column counts are not rooted in actual reports')
        seen = set(counts); info = {r['patch_id'] for r in reports if r['qualification'] and r['outcome'] in ('buckling_cue', 'local_no_detection')}
        cue = {r['patch_id'] for r in reports if r['outcome'] == 'buckling_cue'}
        positive = {p for p in ids if truth[p]['b']}; targeted = set(nominal_targets.get(entry['task_id'], ()))
        _need(targeted <= ids and seen <= supported, 'severe target/report scope differs')
        result = dict(component_id=cid, task_id=entry['task_id'], status='ASSESSED',
            true_b_positions=len(positive), supported_true_b_positions=len(positive & supported),
            reported_positions=len(seen), informative_positions=len(info), true_b_informative_positions=len(positive & info),
            true_b_cue_positions=len(positive & cue), false_b_cue_positions=len(cue-positive),
            evidence_funnel=dict(unsupported_true_b=len(positive-supported),
                supported_never_targeted_true_b=len((positive & supported)-targeted),
                targeted_without_report_true_b=len((positive & targeted)-seen),
                reported_without_information_true_b=len((positive & seen)-info), informative_true_b=len(positive & info)),
            no_report_patch_ids=sorted(ids-seen), no_informative_patch_ids=sorted(ids-info),
            unsupported_patch_ids=sorted(ids-supported), full_scope=None, truth_positive=None, truth_negative=None,
            component_any_event=None, engineering_completion_assessed=False)
        _need(sum(result['evidence_funnel'].values()) == len(positive), 'severe evidence funnel does not partition truth')
        if state.get('current') is not True or state.get('status') != 'ready':
            unavailable.append(cid); result.update(status='NOT_ASSESSED', reason='component_probability_not_current')
        else:
            posterior = state.get('posterior')
            _need(isinstance(posterior, dict) and posterior.get('status') == 'ok' and set(posterior['patches']) == ids,
                  'current severe posterior omitted scope')
            probabilities = {p: _probability(posterior['patches'][p]['event'], 'severe event probability') for p in ids}
            anyp = _probability(posterior['global']['any_event'], 'component event probability')
            areas = {p: _number(entry['patches'][p]['area_m2'], 'represented area') for p in ids}
            result.update(full_scope=_position_loss(ids, probabilities, truth, areas),
                truth_positive=_position_loss(positive, probabilities, truth, areas),
                truth_negative=_position_loss(ids-positive, probabilities, truth, areas),
                component_any_event=dict(truth=bool(positive), probability=anyp, brier=(anyp-int(bool(positive)))**2))
            _need(not (set(allp) & ids), 'severe component scopes overlap')
            allp.update(probabilities); allcells.update(truth); allareas.update(areas)
        results[cid] = result
    overall = None
    if not unavailable:
        ids = set(allp); positive = {p for p in ids if allcells[p]['b']}
        overall = dict(full_scope=_position_loss(ids, allp, allcells, allareas),
            truth_positive=_position_loss(positive, allp, allcells, allareas),
            truth_negative=_position_loss(ids-positive, allp, allcells, allareas),
            component_count=len(entries), true_b_positions=len(positive),
            reported_positions=sum(v['reported_positions'] for v in results.values()),
            informative_positions=sum(v['informative_positions'] for v in results.values()),
            bridge_event_probability=None, bridge_event_brier=None)
    return dict(status='ASSESSED' if not unavailable else 'NOT_ASSESSED', components=results,
                overall=overall, unavailable_component_ids=unavailable, bridge_probability_evaluated=False)


def score_snapshot(snapshot, private, task, *, observations_by_task=None, reports_by_component=None,
                   nominal_targets_by_task=None, config=None):
    """Score a current prefix using explicitly supplied, already executed facts.

    Compact state references are not treated as missing observations. Their
    actual bodies must be supplied from the public step tape by score_episode.
    This helper does not by itself prove that those facts were physically paid.
    """
    cfg = EvaluationConfig() if config is None else config
    _need(isinstance(cfg, EvaluationConfig), 'explicit mixed evaluation configuration required')
    registry = _registry(task)
    observations = {} if observations_by_task is None else observations_by_task
    reports = {} if reports_by_component is None else reports_by_component
    targets = {} if nominal_targets_by_task is None else nominal_targets_by_task
    _need(set(observations) <= set(registry) and set(targets) <= set(registry), 'evidence mapped outside the task registry')
    typed = snapshot.get('typed_state', {}).get('tasks')
    typed_ids = {tid for tid, entry in registry.items() if entry['task_kind'] != 'severe'}
    _need(isinstance(typed, dict) and set(typed) == typed_ids, 'typed state omitted registered inventory/bearing tasks')
    inventory = {}; bearings = {}
    inventory_truth = private.get('inventory'); bearing_truth = private.get('bearings')
    _need(isinstance(inventory_truth, dict) and isinstance(bearing_truth, dict), 'separate inventory and bearing truth required')
    for tid, entry in registry.items():
        cid = entry['component_id']; kind = entry['task_kind']
        if kind == 'inventory':
            _need(cid in inventory_truth and isinstance(inventory_truth[cid], dict), 'private inventory surface omitted')
            inventory[tid] = _inventory_task(entry, typed[tid], inventory_truth[cid]['instances'],
                                              observations.get(tid, []), cfg)
        elif kind == 'bearing':
            _need(cid in bearing_truth, 'private known-bearing asset omitted')
            bearings[tid] = _bearing_task(entry, typed[tid], bearing_truth[cid], observations.get(tid, []))
    severe = _severe_scores(registry, snapshot, private, reports, targets)
    inventory_unavailable = [tid for tid, value in inventory.items() if value['status'] != 'ASSESSED']
    inventory_overall = None
    if not inventory_unavailable:
        true_count = sum(v['true_instance_count'] for v in inventory.values())
        reported = sum(v['reported_track_count'] for v in inventory.values())
        matched = sum(v['instance_metrics']['matched_instances'] for v in inventory.values())
        inventory_overall = dict(true_instance_count=true_count, reported_instance_count=reported,
            matched_instances=matched, omissions=sum(v['instance_metrics']['omissions'] for v in inventory.values()),
            false_positive_predictions=sum(v['instance_metrics']['false_positive_predictions'] for v in inventory.values()),
            duplicate_or_split_prediction_count=sum(v['instance_metrics']['duplicate_or_split_prediction_count'] for v in inventory.values()),
            merge_candidate_omission_count=sum(v['instance_metrics']['merge_candidate_omission_count'] for v in inventory.values()),
            precision=_fraction(matched, reported), recall=_fraction(matched, true_count),
            required_truth_properties=sum(v['attribute_metrics']['required_truth_properties'] for v in inventory.values()),
            compared_truth_properties=sum(v['attribute_metrics']['compared_truth_properties'] for v in inventory.values()))
    properties = [r for value in bearings.values() for r in value['property_results']]
    known_assets = {entry['component_id'] for entry in registry.values() if entry['task_kind'] == 'bearing'}
    _need(len(known_assets) == len(bearings), 'duplicate known-bearing task would multiply obligation denominators')
    property_count = len(properties)
    observed = sum(r['actual_property_status_received'] for r in properties)
    valid = sum(r['ever_valid_numeric_observation'] for r in properties)
    current = sum(r['current_estimate_available'] for r in properties)
    bearing_overall = dict(registered_asset_count=len(known_assets), required_property_count=property_count,
        expected_properties_per_asset=2, actual_status_observed_properties=observed,
        properties_with_valid_numeric_observation=valid, current_estimated_properties=current,
        property_status_observation_rate=_fraction(observed, property_count),
        numeric_observation_rate=_fraction(valid, property_count), current_estimate_rate=_fraction(current, property_count),
        current_unavailable_property_count=property_count-current,
        current_errors={name: _residual_summary([r['signed_current_error'] for r in properties
                       if r['property_id'] == name and r['signed_current_error'] is not None]) for name in ('offset_m', 'gap_m')},
        error_statistics_are_conditional_on_current_estimate_and_private_reference=True,
        full_asset_and_property_denominators_retained=True,
        engineering_tolerance_assessed=False, within_tolerance_rate=None, all_bearings_qualified_rate=None)
    ex = snapshot['execution']
    return dict(schema_version=VERSION+'.snapshot', role='private_evaluation_only',
        prefix=ex['requests_used'], time_s=ex['elapsed_s'], severe=severe,
        inventory=dict(status='ASSESSED' if not inventory_unavailable else 'NOT_ASSESSED',
            tasks=inventory, overall=inventory_overall, unavailable_task_ids=inventory_unavailable),
        bearings=dict(tasks=bearings, overall=bearing_overall),
        work_order=dict(registered_task_count=len(registry),
            provenance_unavailable_typed_task_ids=sorted(tid for tid in typed if not typed[tid]['current']),
            engineering_completion_assessed=False, full_task_complete=False, completion_claim=None,
            task_track_metrics_are_not_combined_into_a_scalar_risk=True),
        evaluation_protocol=asdict(cfg), unknown_inventory_truth_exposed_to_selector=False)


def _canonical_hash(value):
    return hashlib.sha256((json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)+'\n').encode()).hexdigest()


def _pose_key(action):
    camera = action['camera_position_m']; forward = action['forward']
    _need(len(camera) == len(forward) == 3, '3D nominal camera pose required')
    p = [0. if _number(x, 'camera coordinate') == 0. else float(x) for x in camera]
    f = [0. if _number(x, 'camera direction') == 0. else float(x) for x in forward]
    _need(abs(math.hypot(*f)-1.) <= 1e-12, 'unit nominal camera direction required')
    return 'pose:'+_canonical_hash(dict(camera_position_m=p, forward=f))


def _invalidated_task(previous, current, entry):
    """A rejected source delivery may invalidate currency, never rewrite facts."""
    _need(current.get('current') is False and current.get('status') != 'ready', 'source conflict did not invalidate its task')
    if entry['task_kind'] == 'severe':
        _need(current.get('posterior') is None and current.get('numerical_ref') is None
              and current.get('numerical_validation') is None, 'invalid severe source retained a current probability')
        ignored = {'current', 'status', 'posterior', 'numerical_ref', 'numerical_validation'}
        _need({k: v for k, v in previous.items() if k not in ignored} ==
              {k: v for k, v in current.items() if k not in ignored}, 'source conflict rewrote severe evidence or prior')
        return
    old, new = deepcopy(previous), deepcopy(current)
    _need(current.get('needs_review') is True, 'source-invalid task omitted review requirement')
    _need(set(current.get('missing_required_properties', [])) == set(current['properties']),
          'source-invalid task retained a completed property obligation')
    for value in (old, new):
        for key in ('current', 'status', 'evidence_status', 'needs_review', 'missing_required_properties'): value.pop(key, None)
        for prop in value['properties'].values():
            for key in ('current', 'best_single', 'status'): prop.pop(key, None)
        for track in value['tracks']:
            for key in ('current', 'status'): track.pop(key, None)
            for prop in track['attributes'].values():
                for key in ('current', 'best_single', 'status'): prop.pop(key, None)
    _need(old == new, 'source invalidation changed historical typed evidence, coverage or estimates')
    for prop in current['properties'].values():
        _need(prop['current'] is False and prop['best_single'] is None, 'source-invalid property retained a current estimate')
    for track in current['tracks']:
        _need(track['current'] is False, 'source-invalid inventory track remained current')
        for prop in track['attributes'].values():
            _need(prop['current'] is False and prop['best_single'] is None, 'source-invalid track retained current attributes')


def _source_event(event, previous, registry, captured_observations, message_hashes):
    _need(event.get('event_kind') == 'observation_delivery' and event.get('added_cost_s') == 0.,
          'external source event cannot execute or charge a physical action')
    _need(isinstance(previous.get('snapshot_id'), str) and event.get('before_snapshot_id') == previous['snapshot_id'],
          'external event is not bound to its actual prior state')
    obs = event.get('observation'); receipt = event.get('receipt'); message = event.get('message_id')
    _need(isinstance(obs, dict) and isinstance(receipt, dict) and isinstance(message, str) and message,
          'complete external observation/receipt/message record required')
    capture = obs.get('capture_root')
    _need(capture in captured_observations, 'external delivery has no previously executed completed capture')
    original = captured_observations[capture]; tid = original['task_id']; entry = registry[tid]
    _need(obs.get('task_id') == tid, 'external capture reassignment to another task is not an accepted evidence event')
    _observation_sources(entry, [obs])
    _need(all(obs.get(k) == original[k] for k in ('id', 'execution_id', 'capture_root', 'processing_id', 'processing_profile')),
          'external delivery changed its physical capture/processing identity')
    identity = _canonical_hash(obs); existing = message_hashes.get(message)
    if existing is not None and existing != identity:
        status, code = 'conflict', 'message_identity_conflict'
    else:
        message_hashes[message] = identity
        status, code = ('duplicate', None) if identity == _canonical_hash(original) else ('conflict', 'actual_processor_output_conflict')
    _need(receipt.get('status') == status and receipt.get('new_evidence') is False,
          'external receipt admitted invented evidence or changed duplicate/conflict semantics')
    _need(event.get('status', status) == status, 'external event status differs from its receipt')
    if code is not None: _need(receipt.get('code') == code, 'source-conflict cause differs from actual message/body binding')
    current = event.get('snapshot')
    _need(isinstance(current, dict) and current.get('episode_id') == previous.get('episode_id')
          and current.get('agent') == previous.get('agent') and current.get('execution') == previous.get('execution'),
          'external message changed physical time, pose, budget or request counters')
    before = previous.get('factual_projection'); after = current.get('factual_projection')
    _need(isinstance(before, dict) and isinstance(after, dict), 'source event needs actual factual-ledger projections')
    expected = deepcopy(before)
    if code is not None:
        expected['blocked_task_ids'] = sorted(set(before['blocked_task_ids']) | {tid})
        expected['issues'].append(dict(task_id=tid, observation_id=obs['id'], code=code))
    _need(after == expected, 'external event introduced or removed factual-ledger effects')
    expected_blocked = set(previous.get('blocked_task_ids', ())) | ({tid} if code is not None else set())
    _need(current.get('blocked_task_ids') == sorted(expected_blocked), 'external event invalidated an unrelated task')
    for cid, old in previous['components'].items():
        if code is not None and entry['task_kind'] == 'severe' and cid == entry['component_id']:
            _invalidated_task(old, current['components'][cid], entry)
        else:
            _need(current['components'][cid] == old, 'external delivery changed an unrelated severe task')
    for other, old in previous['typed_state']['tasks'].items():
        if code is not None and other == tid:
            _invalidated_task(old, current['typed_state']['tasks'][other], entry)
        else:
            _need(current['typed_state']['tasks'][other] == old, 'external delivery changed an unrelated typed task')
    _need({k: v for k, v in current['typed_state'].items() if k != 'tasks'} ==
          {k: v for k, v in previous['typed_state'].items() if k != 'tasks'}, 'external delivery created typed consumer evidence')
    return current, dict(event_index=event['event_index'], after_step=event['after_step'], task_id=tid,
                         status=status, conflict_code=code, new_physical_observations=0, added_cost_s=0.)


def _clock(snapshot, task, step, elapsed, poses, task_poses, last_task_id=None, observations=()):
    ex = snapshot.get('execution', {})
    _need(ex.get('requests_used') == step and ex.get('max_requests') == task['max_actions']
          and ex.get('remaining_requests') == task['max_actions']-step, 'global request account reset or changed')
    _same(ex.get('time_budget_s'), task['time_budget_s'], 'global time budget')
    _same(ex.get('elapsed_s'), elapsed, 'global elapsed time')
    _same(ex.get('remaining_budget_s'), max(0., task['time_budget_s']-elapsed), 'remaining time budget')
    _need(ex.get('pose_attempts') == dict(poses) and ex.get('task_pose_attempts') == dict(task_poses),
          'global or per-task pose attempts omitted')
    if 'last_task_id' in ex:
        _need(ex['last_task_id'] == last_task_id, 'last task differs from actual global execution history')
    if 'factual_projection' in snapshot:
        factual = snapshot['factual_projection']
        _same(factual.get('cost_s'), elapsed, 'global factual ledger expense')
        _need(factual.get('executions') == step and factual.get('global_execution_blocked') is False,
              'global factual execution identity is blocked or inconsistent')
        _need(factual.get('accepted_observation_ids') == [o['id'] for o in observations]
              and factual.get('accepted_capture_roots') == [o['capture_root'] for o in observations]
              and factual.get('observation_counts_by_task') == dict(Counter(o['task_id'] for o in observations)),
              'factual ledger introduced or lost an executed observation')
    status = snapshot.get('task_status', {})
    _need(status.get('full_task_complete') is False and status.get('completion_claim') is None
          and status.get('bridge_event_probability') is None, 'uncalibrated mixed task made a completion/risk claim')


def _path(execution, previous_agent, nodes, edge_lengths):
    before = previous_agent['actual_position_m']; after = execution['actual_position_m']
    _need(len(before) == len(after) == 3, 'three physical position coordinates required')
    before = tuple(_number(x, 'physical position') for x in before)
    after = tuple(_number(x, 'physical position') for x in after)
    travelled = _number(execution['travelled_distance_m'], 'travelled distance', minimum=0.)
    traversed = execution.get('traversed_nodes')
    _need(isinstance(traversed, list), 'actual traversed-node record required')
    if not traversed:
        _need(after == before and travelled == 0., 'movement without a registered route')
    else:
        _need(traversed[0] == previous_agent['node_id'] and all(n in nodes for n in traversed),
              'actual route reset or includes an unknown node')
        _need(tuple(nodes[traversed[0]]) == before, 'route does not start from actual position')
        distances = []
        for a, b in zip(traversed, traversed[1:]):
            _need((a, b) in edge_lengths, 'actual movement used an unregistered directed edge')
            distances.append(edge_lengths[a, b])
        last = tuple(nodes[traversed[-1]]); partial = math.dist(last, after)
        if partial > TOL:
            # A budget/obstacle stop may lie inside the final registered edge.
            fits = False
            for (a, b), length in edge_lengths.items():
                if a != traversed[-1] or length <= 0.: continue
                endpoint = tuple(nodes[b]); remaining = math.dist(after, endpoint)
                if abs(partial+remaining-length) <= TOL and partial <= length+TOL:
                    fits = True; break
            _need(fits, 'partial stop lies outside every outgoing registered edge')
        _same(travelled, math.fsum(distances)+partial, 'registered actual path length')
    _need(travelled+TOL >= math.dist(before, after), 'actual position teleported beyond travelled distance')
    node = execution.get('actual_node')
    if node is not None:
        _need(node in nodes and tuple(nodes[node]) == after, 'actual node does not match actual position')


def _observation_contract(obs, execution, acquisition, action, entry, private_audits, private, all_obs_ids,
                          all_captures, all_processing):
    _need(obs.get('id') not in all_obs_ids and isinstance(obs.get('id'), str), 'duplicate observation identity')
    capture = obs.get('capture_root'); processing = obs.get('processing_id')
    _need(capture == acquisition['id'] and capture not in all_captures,
          'one capture cannot create observations for multiple tasks or executions')
    _need(isinstance(processing, str) and processing and processing not in all_processing, 'processing identity reused')
    _need(obs.get('execution_id') == execution['id'] and obs.get('processing_profile') == execution.get('processing_profile'),
          'observation is not bound to this actual processing execution')
    _need(capture == execution['id']+':capture' and processing == capture+':processing'
          and obs['id'] == processing+':observation', 'typed observation lineage identifiers differ')
    _observation_sources(entry, [obs])
    _need(obs.get('coverage') == execution.get('frozen_coverage'), 'observation changed the actually frozen target coverage')
    support = set(action['qualified_patch_ids']); observed = set()
    ids = set(entry['patches']); seen = set()
    for row in obs['coverage']:
        pid = row['patch_id']
        _need(pid in ids and pid not in seen, 'duplicate or out-of-scope observed position')
        seen.add(pid)
        _need(row['status'] in ('observed', 'no_information', 'not_observed'), 'unknown observed-scope status')
        if row['quality'] is not None:
            _need(0 <= _number(row['quality'], 'actual quality') <= 1., 'invalid quality')
        if row['status'] == 'observed':
            _need(pid in support and row['quality'] is not None
                  and row['quality']+TOL >= entry['quality_min_inclusive'], 'actual coverage exceeds qualified public support')
            observed.add(pid)
    _need(isinstance(obs['detections'], list) and isinstance(obs['measurements'], dict) and isinstance(obs['reports'], list),
          'typed observation containers required')
    kind = entry['task_kind']
    if kind == 'severe':
        _need(not obs['detections'] and not obs['measurements'], 'severe event report cannot fabricate other task evidence')
        reports = obs['reports']; cid = entry['component_id']
        _need({r['patch_id'] for r in reports} == observed and len(reports) == len(observed),
              'severe processing did not publish exactly its actual qualified scope')
        by_patch = {(r['acquisition_id'], r['patch_id']): r for r in private['worlds'][cid]['observation_audits']}
        quality_by_patch = {r['patch_id']: r['quality'] for r in obs['coverage']}
        for report in reports:
            pid = report['patch_id']; key = (capture, pid)
            _need(key in by_patch, 'severe report has no actual observer record')
            audited = by_patch[key]
            _need(audited['slot_index'] == execution['step_index']
                  and audited['report'] == {k: report[k] for k in ('qualification', 'outcome')}, 'severe observer/report binding differs')
            _same(float(report['quality']), float(audited['quality']), 'severe observer quality')
            _same(float(report['quality']), quality_by_patch[pid], 'severe report/frozen coverage quality')
            _need(report.get('component_id') == cid and report.get('scope_ref') == entry['scope_ref']
                  and report.get('processing_id') == processing and report.get('capture_root') == capture
                  and report.get('source_group') == 'visual_0' and report.get('repeat_group') == 'visual_0:'+pid
                  and report.get('property_id') == 'buckling_presence' and report.get('modality') == 'visual'
                  and report.get('kind') == 'report' and type(report.get('qualification')) is bool,
                  'severe report source/identity differs')
    else:
        _need(not obs['reports'], 'typed inventory/bearing observation cannot create column-event evidence')
        key = (entry['task_id'], capture)
        _need(key in private_audits, 'typed observation has no actually executed observer audit')
        audit = private_audits[key]
        _need(audit['action_id'] == action['action_id'] and audit['slot_index'] == execution['step_index']
              and audit['component_id'] == entry['component_id'] and audit['task_kind'] == kind
              and audit['source_id'] == obs['source_id'], 'typed observer identity changed')
        body = {k: obs[k] for k in ('status', 'coverage', 'detections', 'measurements')}
        _need(audit['public_body_sha256'] == _canonical_hash(body), 'published typed body differs from actual observer output')
        _need(set(audit['qualified_patch_ids']) == observed, 'private actual acquisition mask differs from public coverage')
        if kind == 'inventory':
            _need(not obs['measurements'], 'inventory observation contains bearing measurements')
            _need(not obs['detections'] or observed, 'inventory detections require observed scope')
            bindings = {r['detection_id']: r for r in audit['detection_bindings']}
            detection_ids = [d['id'] for d in obs['detections']]
            _need(len(detection_ids) == len(set(detection_ids)) and set(bindings) == set(detection_ids),
                  'inventory local detection/source binding differs')
        else:
            _need(not obs['detections'], 'bearing measurement fabricated unknown inventory instances')
            _need(set(obs['measurements']) <= set(entry['required_properties']), 'bearing observation adds unregistered properties')
            for name, reading in obs['measurements'].items():
                source = audit['measurement_statuses'][name]
                _need((reading['status'] == 'estimated') is source['estimated']
                      and reading['reference_observed'] is source['reference_observed'], 'bearing measurement/observer status differs')
                if reading['status'] == 'estimated':
                    _need(audit['reference_visibility']['measurement_qualified'] is True,
                          'numeric measurement has no actually qualified target/reference pair')
                    _same(reading['value'], source['estimate'], 'raw bearing measurement')
                    _same(reading['std'], source['reported_std'], 'raw bearing uncertainty')
    all_obs_ids.add(obs['id']); all_captures[capture] = entry['task_id']; all_processing.add(processing)


def score_episode(public, private, task=None, *, config=None):
    """Validate one actual shared execution tape, then score its three tracks."""
    _need(isinstance(public, dict) and isinstance(private, dict), 'public episode and private evaluator truth required')
    _need(public.get('run_status') == 'PASS', 'completed technical run status required for episode scores')
    start, actions, end = public.get('start'), public.get('actions'), public.get('end')
    _need(isinstance(start, dict) and isinstance(actions, list) and isinstance(end, dict), 'complete public episode tape required')
    task = start.get('task') if task is None else task
    _need(start.get('task') == task and public.get('task', task) == task,
          'evaluation task differs from the actual initial public contract')
    if 'task_sha256' in task:
        _need(task['task_sha256'] == _canonical_hash({k: v for k, v in task.items() if k != 'task_sha256'}),
              'complete task contract hash differs')
    registry = _registry(task); candidates = _map(task['actions'], 'action_id', 'public actions')
    _need(type(task.get('max_actions')) is int and task['max_actions'] > 0
          and _number(task.get('time_budget_s'), 'time budget') > 0., 'explicit mixed task budget required')
    params = task['execution_parameters']
    speed = _number(params['speed_m_s'], 'speed'); multiplier = _number(params['time_multiplier'], 'time multiplier')
    _need(speed > 0. and multiplier > 0., 'positive movement conversion required')
    movement_rate = multiplier/speed
    profile = _canonical_hash(dict(task_registry=registry, observation_contract=task['observation_contract'],
                                   severe_observation_contract=task['severe_observation_contract'],
                                   source_id='visual_0', kind='typed_current_capture_only'))
    _need(private.get('mixed_world', {}).get('config') == task['observation_contract'],
          'private observer configuration differs from the declared public contract')
    graph = task['nominal_graph']; nodes = {n['id']: n['position_m'] for n in graph['nodes']}
    edges = {}
    _need(len(nodes) == len(graph['nodes']) and graph['one_start'] is True, 'one complete registered graph required')
    for edge in graph['edges']:
        a, b = edge['start'], edge['end']
        _need(a in nodes and b in nodes, 'graph edge endpoint missing')
        distance = _number(edge['length_m'], 'edge distance', minimum=0.)
        _same(distance, math.dist(nodes[a], nodes[b]), 'straight graph edge distance')
        if (a, b) in edges: _same(edges[a, b], distance, 'parallel physical graph edges')
        edges[a, b] = distance
    initial = start['snapshot']; previous = initial
    eid = public.get('episode_id', start.get('episode_id'))
    _need(isinstance(eid, str) and initial.get('episode_id') == end['snapshot'].get('episode_id') == eid,
          'global episode identity differs')
    _need(initial['agent']['node_id'] in nodes
          and initial['agent']['actual_position_m'] == nodes[initial['agent']['node_id']], 'initial physical pose outside registered graph')
    observations = {tid: [] for tid in registry}; reports = {e['component_id']: [] for e in registry.values() if e['task_kind'] == 'severe'}
    targets = {tid: set() for tid in registry}; poses = Counter(); task_poses = Counter()
    seen_executions = set(); seen_observations = set(); seen_captures = {}; seen_processing = set(); raw_report_ids = set()
    observation_order = []
    captured_observations = {}; message_hashes = {}
    external = public.get('external_events', [])
    _need(isinstance(external, list), 'external source events must be explicit records')
    previous_prefix = -1
    for i, event in enumerate(external, 1):
        _need(isinstance(event, dict) and type(event.get('event_index')) is int and event['event_index'] == i,
              'external event identities must form a unique chronological sequence')
        prefix = event.get('after_step')
        _need(type(prefix) is int and previous_prefix <= prefix <= len(actions), 'external event is outside the actual action prefix')
        _need(prefix >= 0, 'external event prefix cannot be negative'); previous_prefix = prefix
    private_audits = {}
    for audit in private.get('observation_audits', []):
        key = (audit['task_id'], audit['capture_root'])
        _need(key not in private_audits, 'duplicate private capture/task audit')
        private_audits[key] = audit
    elapsed = 0.; totals = dict.fromkeys(COST_KEYS, 0.); producer = None; failures = Counter()
    _clock(initial, task, 0, 0., poses, task_poses)
    initial_score = score_snapshot(initial, private, task, observations_by_task=observations,
        reports_by_component=reports, nominal_targets_by_task=targets, config=config)
    checkpoints = [initial_score]; details = []; last_task = None; switches = 0; switch_movement = 0.
    latest_score = initial_score; event_cursor = 0; source_events = []; source_event_checkpoints = []

    def apply_external(prefix, state):
        nonlocal event_cursor, latest_score
        while event_cursor < len(external) and external[event_cursor]['after_step'] == prefix:
            state, event_result = _source_event(external[event_cursor], state, registry, captured_observations, message_hashes)
            _clock(state, task, prefix, elapsed, poses, task_poses, last_task, observation_order)
            latest_score = score_snapshot(state, private, task, observations_by_task=observations,
                reports_by_component=reports, nominal_targets_by_task=targets, config=config)
            source_events.append(event_result)
            source_event_checkpoints.append(dict(event_index=external[event_cursor]['event_index'],
                after_step=prefix, added_cost_s=0., score=latest_score))
            event_cursor += 1
        return state

    previous = apply_external(0, previous)
    for index, step in enumerate(actions, 1):
        ex = step.get('execution', {}); aid = ex.get('action_id')
        _need(aid in candidates and ex.get('id') not in seen_executions and isinstance(ex.get('id'), str),
              'unregistered or duplicate physical execution')
        seen_executions.add(ex['id']); action = candidates[aid]; tid = action['task_id']; entry = registry[tid]
        _need(ex.get('episode_id') == eid and ex.get('step_index') == index and ex.get('task_id') == tid
              and ex.get('task_kind') == entry['task_kind'] and ex.get('component_id') == entry['component_id'],
              'global execution sequence/task identity differs')
        _need(ex.get('processing_profile') == profile, 'execution processor differs from the frozen public task')
        _need(index <= task['max_actions'], 'request envelope exceeded')
        pose = _pose_key(action); task_pose = tid+'|'+pose
        _need(action.get('pose_group_id') == pose, 'declared action pose identity differs')
        poses[pose] += 1; task_poses[task_pose] += 1
        _need(task_poses[task_pose] <= task['request_caps']['per_task_camera_pose'], 'per-task physical pose cap exceeded')
        costs = ex.get('cost_s'); phases = action['phase_costs']
        _need(isinstance(costs, dict) and set(costs) == set(COST_KEYS)
              and set(phases) == set(COST_KEYS)-{'movement'}, 'physical phase cost fields differ')
        for name in COST_KEYS:
            amount = _number(costs[name], 'actual paid '+name, minimum=0.); totals[name] += amount
            if name != 'movement':
                _need(amount <= _number(phases[name], 'declared phase cost', minimum=0.)+TOL, 'phase charged above declared cost')
                _need(amount == 0. or abs(amount-phases[name]) <= TOL, 'discrete phase payment must be zero or fully paid')
        delta = math.fsum(costs.values()); elapsed += delta
        _same(ex.get('elapsed_s'), delta, 'actual action phases'); _same(ex.get('cumulative_s'), elapsed, 'shared cumulative time')
        _need(elapsed <= task['time_budget_s']+TOL, 'global task budget exceeded')
        _path(ex, previous['agent'], nodes, edges)
        _same(costs['movement'], ex['travelled_distance_m']*movement_rate, 'distance-based movement charge')
        if costs['movement'] or ex['traversed_nodes']:
            _same(costs['request_checks'], phases['request_checks'], 'request checks paid before movement')
        _need(ex.get('nominal_camera_pose', {}).get('position_m') == action['camera_position_m']
              and ex.get('nominal_camera_pose', {}).get('forward') == action['forward'], 'executed camera pose differs from chosen view')
        if costs['preparation'] or costs['acquisition'] or costs['processing']:
            _need(ex['actual_node'] == action['node_id'], 'capture phases started before the destination was reached')
            _same(costs['request_checks'], phases['request_checks'], 'request checks paid before capture phases')
        if costs['acquisition'] or costs['processing']:
            _same(costs['preparation'], phases['preparation'], 'preparation paid before acquisition')
        obs_batch = step.get('observations'); raw_reports = step.get('reports'); acquisition = step.get('acquisition')
        _need(isinstance(obs_batch, list) and len(obs_batch) <= 1 and isinstance(raw_reports, list), 'one task/processing observation per capture required')
        _need(type(ex.get('acquisition_success')) is bool and type(ex.get('processing_completed')) is bool,
              'explicit acquisition/processing status required')
        if acquisition is not None:
            _need(acquisition.get('execution_ref') == ex['id'] and acquisition.get('task_id') == tid
                  and acquisition.get('status') in ('captured', 'failed') and acquisition.get('basis') == 'simulated',
                  'actual acquisition/execution binding differs')
            _same(costs['acquisition'], phases['acquisition'], 'actual acquisition payment')
            _need(ex['acquisition_success'] is (acquisition['status'] == 'captured'), 'acquisition success flag differs')
            camera = acquisition.get('pose', {})
            _need(camera.get('frame_id') == 'world' and camera.get('position') == action['camera_position_m']
                  and camera.get('forward') == action['forward'], 'actual capture pose differs from executed view')
            current_producer = acquisition.get('producer_id')
            _need(isinstance(current_producer, str) and current_producer, 'actual visual producer identity required')
            if producer is None: producer = current_producer
            _need(current_producer == producer, 'task switch silently changed the actual visual source')
        else:
            _need(not ex['acquisition_success'] and not ex['processing_completed'] and not obs_batch and not raw_reports,
                  'observation or capture success without an acquisition')
        if costs['processing'] or ex['processing_completed'] or obs_batch or raw_reports:
            _need(ex['acquisition_success'] and acquisition is not None, 'processing/observation without successful paid capture')
        if ex['processing_completed']:
            _same(costs['processing'], phases['processing'], 'completed actual processing payment')
            _need(len(obs_batch) == 1, 'completed typed processing omitted its observation event')
        if obs_batch:
            _need(ex['processing_completed'], 'uncompleted processing published an observation')
            obs = obs_batch[0]
            _observation_contract(obs, ex, acquisition, action, entry, private_audits, private,
                                  seen_observations, seen_captures, seen_processing)
            _need(obs['reports'] == raw_reports, 'severe report list differs from its one typed processing event')
            observations[tid].append(obs)
            observation_order.append(obs)
            captured_observations[obs['capture_root']] = obs
            message_hashes[ex['id']+':delivery'] = _canonical_hash(obs)
        else:
            _need(not raw_reports, 'raw severe reports have no typed processing/capture source')
        if entry['task_kind'] == 'severe':
            for report in raw_reports:
                _need(report['id'] not in raw_report_ids, 'severe report identity duplicated')
                raw_report_ids.add(report['id'])
            reports[entry['component_id']].extend(raw_reports)
        else:
            _need(not raw_reports, 'nonsevere action updated a severe column belief')
        targets[tid].update(action['qualified_patch_ids'])
        state = step.get('snapshot')
        _need(isinstance(state, dict) and state.get('episode_id') == eid, 'execution snapshot episode differs')
        _need(state['agent']['node_id'] == ex['actual_node'] and state['agent']['actual_position_m'] == ex['actual_position_m'],
              'published state moved independently of the paid execution')
        _clock(state, task, index, elapsed, poses, task_poses, tid, observation_order)
        _need(all(c['prior_sha256'] == initial['components'][cid]['prior_sha256'] for cid, c in state['components'].items()),
              'severe prior changed during mixed execution')
        for cid, old in previous['components'].items():
            if entry['task_kind'] == 'severe' and cid == entry['component_id']: continue
            current = state['components'][cid]
            _need(all(current.get(k) == old.get(k) for k in ('posterior', 'reports', 'report_counts', 'prior_sha256', 'current', 'status')),
                  'unobserved severe component changed without its own evidence')
        for other, old in previous['typed_state']['tasks'].items():
            if other != tid:
                _need(state['typed_state']['tasks'][other] == old, 'unobserved typed task changed or lost history')
        current_score = score_snapshot(state, private, task, observations_by_task=observations,
            reports_by_component=reports, nominal_targets_by_task=targets, config=config)
        checkpoints.append(current_score)
        latest_score = current_score
        if last_task is not None and last_task != tid:
            switches += 1; switch_movement += costs['movement']
        last_task = tid
        if ex.get('failure_reason') is not None: failures[ex['failure_reason']] += 1
        details.append(dict(prefix=index, action_id=aid, task_id=tid, task_kind=entry['task_kind'],
            component_id=entry['component_id'], time_s=elapsed, cost_s=delta, movement_s=costs['movement'],
            observations=len(obs_batch), severe_reports=len(raw_reports)))
        previous = apply_external(index, state)
    _need(event_cursor == len(external), 'unhandled external source event')
    _need(end.get('full_task_complete') is False and end.get('completion_claim') is None, 'mixed ending claimed uncalibrated completion')
    terminal_state = end['snapshot']; _clock(terminal_state, task, len(actions), elapsed, poses, task_poses, last_task, observation_order)
    _need(terminal_state['agent'] == previous['agent'], 'ending reset the physical position')
    for cid, old in previous['components'].items():
        _need(all(terminal_state['components'][cid].get(k) == old.get(k)
                  for k in ('posterior', 'reports', 'report_counts', 'prior_sha256', 'current', 'status')),
              'ending changed severe evidence or beliefs')
    _need(terminal_state['typed_state']['tasks'] == previous['typed_state']['tasks'], 'ending changed typed evidence or estimates')
    terminal = score_snapshot(terminal_state, private, task, observations_by_task=observations,
        reports_by_component=reports, nominal_targets_by_task=targets, config=config)
    _need(terminal == latest_score, 'ending introduced an unrecorded evidence or source-status change')
    _same(math.fsum(totals.values()), elapsed, 'single shared episode expense account')
    return dict(schema_version=VERSION, status='PASS', role='private_evaluation_only', episode_id=eid,
        initial=initial_score, terminal=terminal, checkpoints=checkpoints, action_diagnostics=details,
        action_count=len(actions), total_cost_s=elapsed, remaining_budget_s=max(0., task['time_budget_s']-elapsed),
        cost_by_stage_s=totals, task_switches=switches, cross_task_movement_cost_s=switch_movement,
        task_action_counts=dict(Counter(r['task_id'] for r in details)), action_failure_counts=dict(failures),
        typed_observations=len(seen_observations), global_cost_counted_once=True,
        external_source_events=source_events, source_event_checkpoints=source_event_checkpoints,
        external_source_events_are_zero_cost_not_new_observations=True,
        unobserved_task_states_preserved=True, engineering_completion_assessed=False,
        full_task_complete=False, bridge_probability_evaluated=False)
