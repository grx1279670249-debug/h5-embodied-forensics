"""The diagnostic runner must preserve failures and compare actual routes."""
import copy
import json

from forensics.scripts import h5_controlled_delivery as delivery
from forensics.inference.h5_controlled_design import build_histories, profile_payload


def test_independent_finite_comparison_rejects_bad_query_or_log_evidence():
    payload=build_histories(delivery.load_base())[22]['payload']
    full=delivery.infer_reference(payload,precision=80)
    finite=delivery.infer_finite(payload,precision=80)
    assert delivery.finite_comparison(full,finite,'1e-30')['passed']
    changed=copy.deepcopy(finite)
    changed['targets'][delivery.TARGETS[0]]['event']='0.9'
    assert not delivery.finite_comparison(full,changed,'1e-30')['passed']
    changed=copy.deepcopy(finite);changed['log_evidence']='0'
    assert not delivery.finite_comparison(full,changed,'1e-30')['passed']


def test_failed_numeric_route_is_recorded_not_skipped(monkeypatch,tmp_path):
    payload=build_histories(delivery.load_base())[18]['payload']
    def faulty(*args,**kw):raise RuntimeError('controlled numeric test failure')
    monkeypatch.setattr(delivery,'infer',faulty)
    path=tmp_path/'result.json'
    check,views=delivery._numerical_input(payload,'I0','example',path)
    stored=json.loads(path.read_text())
    assert not check['passed'] and check['route_calls']==4
    assert stored['routes']['main']['result']['status']=='runner_exception'
    assert stored['routes']['refined']['result']['status']=='runner_exception'
    assert set(views)=={'decimal60','decimal80'}
    assert stored['finite80']['result']['status']=='ok'


def test_correct_omission_input_has_zero_posterior_mass(tmp_path):
    history=next(h for h in build_histories(delivery.load_base()) if h['scheme']=='VQ')
    for profile in ('IM','IC'):
        check,views=delivery._numerical_input(profile_payload(history['payload'],profile),profile,
                                             history['id'],tmp_path/(profile+'.json'))
        assert check['passed']
        for view in views.values():
            if profile=='IM':assert all(float(row['mimic'])==0 for row in view['targets'].values())
            else:assert float(view['source_degraded'])==0


def test_precision_compare_catches_small_state_risk_corruption():
    a={'profiles':{'I0':{'risk':'0.001'}},'comparisons':{'difference':'0.00001'}}
    b=copy.deepcopy(a)
    assert delivery._risk_precision_compare(a,b)['passed']
    b['profiles']['I0']['risk']='0.00100000001'
    assert not delivery._risk_precision_compare(a,b)['passed']
