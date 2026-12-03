import pytest

from forensics.policies.h5_qwen_grounded_decision import choose_grounded_camera
from forensics.policies.h5_qwen_task_dispatch import operator_sequence


@pytest.mark.parametrize("order,expected", [
    ("P2_C1 先观察再核验其判读条件。","VQ"),
    ("请首先拍摄普通照片，随后做条件复核。","VQ"),
    ("先取像然后复核观察条件。","VQ"),
    ("先做条件复核，再拍照。","QV"),
    ("不要先拍照再复核条件。",None),
    ("先拍照或做条件复核，再拍照。",None),
    ("拍照与条件复核按情况确定。",None),
    ("先拍照再做条件复核。先做条件复核再拍照。",None),
])
def test_sequence_extracts_or_abstains(order, expected):
    actual, quoted=operator_sequence(order)
    assert actual==expected
    if actual is not None:
        assert quoted in order


class ChooseOtherSite:
    last={"number":1}
    def ask(self, name, system, user, schema, max_tokens):
        labels=schema["properties"]["执行动作"]["enum"]
        return {"执行动作":next(label for label in labels if "未查测区" in label)}


def state(shape):
    return {"latest":{"patch":"P2_C2:shell:origin","report":{"exposure":"seen","shape":shape}},
            "offers":[dict(action_id="side",patch="P2_C2:shell:origin",inspected=True,
                           view="right",memory={"same_pose_visits":0},cost_s=5.,readable=.8),
                      dict(action_id="new",patch="P2_C1:shell:origin",inspected=False,
                           view="near",memory={},cost_s=4.,readable=.4)]}


@pytest.mark.parametrize("ids",[["new","side"],["side","new"]])
def test_same_suffix_across_columns_and_option_order(ids):
    blocked=state("unassessed")
    aid,detail=choose_grounded_camera(ChooseOtherSite(),"blocked",blocked,ids)
    assert (aid,detail["raw_action"],detail["fallback"])==("side","new",True)
    assert set(detail["offered"])=={"new","side"}
    aid,detail=choose_grounded_camera(ChooseOtherSite(),"cue",state("cue"),ids)
    assert (aid,detail["fallback"])==("new",False)


def test_no_usable_side_does_not_invent_a_camera():
    s=state("unassessed");s["offers"][0]["readable"]=0.
    aid,detail=choose_grounded_camera(ChooseOtherSite(),"blocked",s,["new","side"])
    assert (aid,detail["public_obligation_candidates"],detail["fallback"])==("new",[],False)
