import pytest

from forensics.inference.h5_surface_evidence import SurfaceChannel,SurfaceReport
from forensics.policies.h5_column_stop import ColumnStopper,decision
from forensics.policies.h5_stopped_inspection import StoppedInspection


@pytest.fixture
def channel():
    return SurfaceChannel(visual_sensitivity=.85,visual_fp=.02,visual_reject=.03,
        mimic=.01,mimic_global_fraction=.4,exposure=.5,lip_probability=.4,
        internal_if_buckled=.6,internal_if_not_buckled=.2,contact_failure=.1,
        us_sensitivity=.8,us_fp=.1,us_quality=.95,
        exposure_if_buckled=.7,exposure_if_not_buckled=.4,exposure_sensitivity=.9,exposure_specificity=.95)


NEAR=("surface_visual.v2",.90,(7,1,4),(511,73,292))
SIDE=("surface_visual.v2",.87,(7,7,0),(219,219,0))


def make(method,channel):
    return ColumnStopper(method,{"p":.01,"q":.006},{"p":1.,"q":1.},channel)


def offer(model,root,side=False,label="cue"):
    recipe=SIDE if side else NEAR
    report=SurfaceReport(recipe[3][0],"seen",7,label).to_wire()
    return model.observe(root,"p","left" if side else "near",recipe,report)


def test_vote_needs_two_actual_poses_and_chargeable_roots(channel):
    s=make("vote",channel)
    assert offer(s,"a") is None
    assert offer(s,"a") is None
    assert offer(s,"b") is None
    assert offer(s,"c",True)["support"]==["a","c"]


def test_independent_matches_one_read_but_differs_on_reobservation(channel):
    a,b=make("h5",channel),make("independent",channel)
    p,q=offer(a,"a"),offer(b,"a")
    assert p["score"]==pytest.approx(q["score"])
    assert offer(a,"a")==p
    assert offer(a,"b")["score"]!=pytest.approx(offer(b,"b")["score"])


def test_capture_id_conflict_is_absorbing(channel):
    s=make("h5",channel)
    offer(s,"a")
    invalid=offer(s,"a",True)
    assert decision(invalid,None)=="transferred"
    assert offer(s,"another")==invalid


def test_missing_shape_and_failed_acquisition_do_not_enable_claim(channel):
    for method in ("first","vote","independent","h5","fixed"):
        s=make(method,channel)
        assert s.observe("a","p","near",NEAR,None) is None
        assert make(method,channel).observe("full","p","near",NEAR,SurfaceReport(511,"not_seen").to_wire()) is None
        assert s.observe("b","p","near",NEAR,SurfaceReport(73,"not_seen").to_wire()) is None
        assert s.observe("c","p","near",NEAR,SurfaceReport(73,"seen",1).to_wire()) is None


def test_controller_rejects_future_actions_when_positive():
    class Stub:
        calls=0
        def step(self,extra_s=0):
            self.calls+=1
            return {"common_s":12.}
    stub=Stub()
    live=StoppedInspection(stub,lambda e:{"score":.7,"patch":"p","support":["a"]},70,240)
    live.step()
    assert live.terminal=="positive"
    with pytest.raises(RuntimeError):live.step()
    assert stub.calls==1


def test_impossible_fixed_geometry_history_transfers_with_a_reason(channel):
    model=make("h5",channel)
    model.observe("a","p","near",NEAR,SurfaceReport(511,"not_seen").to_wire())
    class Stub:
        def step(self,extra_s=0):return {"common_s":9.}
    def incompatible(_):
        return model.observe("b","p","near",NEAR,SurfaceReport(73,"seen",1).to_wire())
    session=StoppedInspection(Stub(),incompatible,0,240)
    session.step()
    assert session.terminal=="transferred"
    assert "outside the declared model" in session.proposal["detail"]
    with pytest.raises(RuntimeError):session.step()
