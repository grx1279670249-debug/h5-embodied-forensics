"""Independent checks of scoring denominators and paired base-scene weighting."""
import pytest

from forensics.scripts.h5_fixed_history_comparison import (
    aggregate, aggregate_differences, compare_predictions, score_result,
)


def prediction(global_p=.6):
    return {'status':'ok','global':{'any_event':global_p,'branch_structural':.5},
            'patches':{'a':{'event':.9},'b':{'event':.2}}}


def score(global_p=.6,observed=frozenset({'a'})):
    return score_result(prediction(global_p),{'a':True,'b':False},{'a':1.,'b':3.},observed)


def test_area_weighting_and_positive_negative_support():
    result=score()
    full=result['local']['full_scope']
    assert full['position_brier']==pytest.approx(.025)
    assert full['area_brier']==pytest.approx(.0325)
    assert full['truth_positive']['positions']==1
    assert full['truth_positive']['position_brier']==pytest.approx(.01)
    assert full['truth_negative']['mean_probability']==pytest.approx(.2)
    assert result['local']['observed_positions']['position_brier']==pytest.approx(.01)
    assert result['local']['unobserved_positions']['position_brier']==pytest.approx(.04)
    assert result['global_event']['brier']==pytest.approx(.16)


def test_empty_subset_and_absent_truth_class_remain_undefined():
    result=score(observed=frozenset())
    assert result['local']['observed_positions'] is None
    result=score()
    assert result['local']['observed_positions']['truth_negative']['positions']==0
    assert result['local']['observed_positions']['truth_negative']['position_brier'] is None


def test_equal_base_weighting_not_derivative_pooling():
    rows=[{'base_scene_id':'A','score':score(.2)},
          {'base_scene_id':'A','score':score(.4)},
          {'base_scene_id':'B','score':score(.8)}]
    result=aggregate(rows)
    # A: mean(.64,.36)=.5; B:.04; equal base mean=.27, not pooled .34666...
    assert result['metrics']['global_event.brier']['mean']==pytest.approx(.27)
    assert result['base_scene_count']==2
    assert result['support_totals']['full_scope']['truth_positive']['base_position_pairs']==2
    assert result['support_totals']['full_scope']['truth_positive']['base_scenes_with_support']==2


def test_paired_difference_direction_and_undefined_metric():
    rows=[{'base_scene_id':'A','differences':{'brier':.1,'absent':None}},
          {'base_scene_id':'A','differences':{'brier':.3,'absent':None}},
          {'base_scene_id':'B','differences':{'brier':-.4,'absent':None}}]
    result=aggregate_differences(rows)
    assert result['direction']=='left minus right'
    assert result['mean_differences']['brier']['mean']==pytest.approx(-.1)
    assert result['mean_differences']['absent']['mean'] is None
    assert not result['significance_test_performed']


def test_invalid_probabilities_and_changed_support_fail_closed():
    bad=prediction(1.1)
    with pytest.raises(ValueError):
        score_result(bad,{'a':True,'b':False},{'a':1.,'b':3.},{'a'})
    with pytest.raises(ValueError):
        aggregate([{'base_scene_id':'A','score':score()},
                   {'base_scene_id':'A','score':score(observed=frozenset())}])
    left,right=prediction(),prediction(.61)
    assert not compare_predictions(left,right,['a','b'])['passed']
