"""Strict public-only input contract for the approved H5 offline prototype."""
from decimal import Decimal, InvalidOperation, localcontext


class InputError(ValueError):
    pass


class OutOfScope(ValueError):
    pass


def _keys(value, expected, name):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise InputError(f'{name}: unexpected or missing fields')


def decimal_value(value, name='number'):
    if not isinstance(value, str):
        raise InputError(f'{name}: canonical decimal text required')
    try:
        number = Decimal(value)
    except InvalidOperation as exc:
        raise InputError(f'{name}: invalid decimal') from exc
    if not number.is_finite():
        raise InputError(f'{name}: finite value required')
    return number


def _prob(value, name):
    number = decimal_value(value, name)
    if not 0 <= number <= 1:
        raise InputError(f'{name}: probability outside [0,1]')
    return number


def validate_payload(data):
    """Validate without reading files or mutating the caller's input.

    Boundary probabilities are allowed for explicitly separate mathematical
    support probes. The frozen 15-case fixture uses the approved centre only.
    """
    _keys(data, ('schema_version', 'scope', 'prior', 'model', 'reports'), 'input')
    if data['schema_version'] != 'h5.offline.v1':
        raise InputError('unsupported schema version')
    scope = data['scope']
    _keys(scope, ('component_id', 'patches'), 'scope')
    if scope['component_id'] != 'P2_C1':
        raise OutOfScope('only the declared P2_C1 scope is supported')
    if not isinstance(scope['patches'], list) or not scope['patches']:
        raise InputError('nonempty complete partition required')
    ids = set()
    for patch in scope['patches']:
        _keys(patch, ('id', 'area_m2'), 'patch')
        pid = patch['id']
        if not isinstance(pid, str) or not pid or pid in ids:
            raise InputError('invalid or duplicate patch ID')
        ids.add(pid)
        if decimal_value(patch['area_m2'], 'area') <= 0:
            raise InputError('positive patch area required')
    prior = data['prior']
    _keys(prior, ('structural_probabilities', 'mixture_weight', 'gamma_shape', 'gamma_rate'), 'prior')
    if not isinstance(prior['structural_probabilities'], dict) or set(prior['structural_probabilities']) != ids:
        raise InputError('structural prior must cover the complete partition exactly')
    for value in prior['structural_probabilities'].values():
        _prob(value, 'structural probability')
    _prob(prior['mixture_weight'], 'mixture weight')
    if decimal_value(prior['gamma_shape']) != 1:
        raise OutOfScope('this prototype supports Gamma shape 1 only')
    if decimal_value(prior['gamma_rate']) <= 0:
        raise InputError('positive Gamma rate required')
    model = data['model']
    scalars = ('exposure_probability', 'column_mimic_probability', 'source_degraded_probability',
               'false_admission', 'false_rejection', 'joint_mimic_trigger', 'eligible_mimic_trigger')
    _keys(model, (*scalars, 'visual_table', 'background'), 'model')
    for key in scalars:
        _prob(model[key], key)
    _keys(model['visual_table'], ('normal', 'degraded'), 'visual table')
    rows = [model['background']]
    for name in ('normal', 'degraded'):
        _keys(model['visual_table'][name], ('absent', 'present'), name)
        rows.extend(model['visual_table'][name].values())
    with localcontext() as ctx:
        ctx.prec = 100
        for row in rows:
            if not isinstance(row, list) or len(row) != 3:
                raise InputError('three outcome probabilities required')
            if sum(_prob(p, 'outcome probability') for p in row) != 1:
                raise InputError('outcome probabilities must sum to 1')
    if not isinstance(data['reports'], list):
        raise InputError('reports must be a list')
    report_ids, sources = set(), set()
    for report in data['reports']:
        _keys(report, ('id', 'patch_id', 'source_group', 'repeat_group', 'modality', 'quality',
                       'qualification', 'outcome'), 'report')
        rid, pid, source = report['id'], report['patch_id'], report['source_group']
        if not isinstance(rid, str) or not rid or rid in report_ids:
            raise InputError('invalid or duplicate report ID')
        if not isinstance(pid, str) or pid not in ids:
            raise InputError('unknown patch ID')
        if not isinstance(source, str) or not source:
            raise InputError('source group required')
        if source != 'visual_0':
            raise OutOfScope('this prototype uses the declared visual_0 source group')
        report_ids.add(rid)
        sources.add(source)
        if len(sources) > 1:
            raise OutOfScope('one shared visual source group is supported')
        if report['repeat_group'] != source + ':' + pid:
            raise InputError('repeat group must identify this source and location')
        if report['modality'] != 'visual':
            raise OutOfScope('visual reports only')
        quality = _prob(report['quality'], 'quality')
        if quality < Decimal('0.80'):
            raise OutOfScope('qualification model is defined only for q>=0.80')
        if type(report['qualification']) is not bool:
            raise InputError('qualification must be a reported boolean')
        allowed = ('buckling_cue', 'suspected', 'local_no_detection') if report['qualification'] else ('indeterminate',)
        if report['outcome'] not in allowed:
            raise InputError('inconsistent joint qualification/outcome report')
