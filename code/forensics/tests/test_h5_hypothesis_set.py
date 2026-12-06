"""WP1b T11, T12, T14 and T16. T13 is the separate continuous Monte Carlo check."""
import numpy as np
import pytest

from forensics.inference.h5_hypothesis_set import HypothesisSetBelief, make_hypotheses, slip_nodes
from forensics.inference.h5_progression_physics import derive_parameters, load_config, p2_geometry
from forensics.inference.h5_progression_prior import ProgressionPriorTrust
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.scripts.run_progression_study import channel
from forensics.sim.h5_agent_prior_world import AgentPriorSampler


@pytest.fixture(scope="module")
def selection():
    return make_hypotheses(p2_geometry())


def image(cap,patch,az,q,report):
    return dict(schema="far_spall.v2", capture_id=cap, image_id="image-"+cap, patch_id=patch,
                pose=dict(azimuth_deg=az),quality=q,report=report)


def test_t11_single_compatibility():
    hypotheses=make_hypotheses(p2_geometry(),mode="single")
    ch=channel()
    a=HypothesisSetBelief(hypotheses,.5,ch)
    b=ProgressionPriorTrust(hypotheses[0][1],ch)
    p = a.ids[0]
    for state in (a,b):
        state.apply_far("f",p,.75,"seen")
        state.apply("n",p,("surface_visual.v2",.87,(7,7,0),(219,219,0)),SurfaceReport(219,"seen",7,"cue"))
    snap=a.snapshot()
    expected=b.snapshot()
    for mode in ("fixed","adaptive"):
        for key in ("patch","spall","joint_exposed","any","trust"):
            np.testing.assert_array_equal(snap[mode][key],expected[mode][key])
        for key in ("patch","joint_exposed","spall"):
            np.testing.assert_allclose(a.features(mode)[key],expected[mode][key],rtol=0,atol=1e-12)


def test_t12_evidence_weights(selection):
    state=HypothesisSetBelief(selection,.2,channel())
    priors=state.features("fixed")["hypothesis_weights"]
    assert list(priors)==["h00","h01","h10","h11","F"]
    assert np.allclose(list(priors.values()),[.32,.32,.08,.08,.2])
    state.apply_far_record(image("A",state.ids[0],0,.75,"seen"))
    state.apply_bearing("bearing","P2_C1",.75,"seen")
    for mode in ("fixed","adaptive"):
        w=list(state.features(mode)["hypothesis_weights"].values())
        assert min(w)>=0 and sum(w)==pytest.approx(1)
    assert state.features("fixed")["hypothesis_weights"]==priors
    assert state.features("adaptive")["hypothesis_weights"]!=priors
    assert all(t.mu_z == selection[0][1].mu_z for _,t,_ in selection)


def test_t12_shared_pier_model():
    cfg=load_config("agent")
    cfg["quad_order"]=10
    a=HypothesisSetBelief(make_hypotheses(p2_geometry(("P2_C1","P2_C2")),cfg),.2)
    p1=a.snapshot()
    a.apply_bearing("b","P2_C1",.86,"seen")
    p2=a.snapshot()
    assert p1["hypothesis_weights"]["adaptive"]!=p2["hypothesis_weights"]["adaptive"]
    assert set(p2["adaptive"]["column_any"])=={"P2_C1","P2_C2"}
    assert p2["adaptive"]["column_any"]["P2_C2"]!=p1["adaptive"]["column_any"]["P2_C2"]


def test_t14_bayes_factor_and_ignored_bearing(selection):
    a=HypothesisSetBelief(selection,.2)
    a.apply_far_record(image("A",a.ids[0],0,.75,"seen"))
    baseline=a.features()
    for report,q in (("unknown",.9),("seen",.29)):
        a.apply_bearing(f"u{q}","P2_C1",q,report)
        after=a.features()
        np.testing.assert_array_equal(after["patch"],baseline["patch"])
        assert after["hypothesis_weights"]==baseline["hypothesis_weights"]
    for _,t,_ in selection:
        if t.cfg["bearing_mu_d"]==.25:
            assert np.count_nonzero(slip_nodes(t))==0
    node_mass, prior = a._posterior("adaptive")
    low = np.isin(a.grid.node_group,[0,2])
    mean_slip=(node_mass[low] @ a.grid.slip[0,low])/node_mass[low].sum()
    expected_bf = (.05 + (.8-.05)*mean_slip)/.05
    assert expected_bf>=1
    a.apply_bearing("b","P2_C1",.8,"seen")
    _,posterior=a._posterior("adaptive")
    def odds(w):
        return (w[0]+w[2])/(w[1]+w[3])
    assert odds(posterior)/odds(prior)==pytest.approx(expected_bf,abs=1e-12)
    assert a.apply_bearing("b","P2_C1",.8,"seen") is False
    with pytest.raises(ValueError):
        a.apply_bearing("b","P2_C1",.8,"not_seen")


def test_t14_invalid_bearing_settings():
    for bad in ({},{"bearing_detection":.8},{"bearing_detection":.8,"bearing_false_alarm":.95}):
        with pytest.raises(ValueError):
            derive_parameters(dict(load_config("agent"),bearing_evidence=True,**bad))


def test_t16_grouping_and_independent_product(selection):
    a=HypothesisSetBelief(selection,.2); p=a.ids[0]
    a.apply_far_record(image("one",p,350.,.75,"seen"))
    first=a.features()
    for cap,angle,q in (("repeat",10.,.75),("inferior",355.,.5)):
        assert not a.apply_far_record(image(cap,p,angle,q,"not_seen"))
        np.testing.assert_array_equal(a.features()["patch"],first["patch"])
    assert a.apply_far_record(image("better",p,0.,.85,"not_seen"))
    assert a.apply_far_record(image("side",p,30.,.8,"seen"))
    b=HypothesisSetBelief(selection,.2)
    b.apply_far("r",p,.85,"not_seen")
    b.apply_far("s",p,.8,"seen")
    for key in ("patch","spall","joint_exposed"):
        np.testing.assert_allclose(a.features()[key],b.features()[key],atol=1e-12,rtol=0)


def test_agent_prior_deterministic_and_independent_exposure(selection):
    sampler=AgentPriorSampler(selection,.2,channel())
    w=sampler.draw(12345)
    assert w.private_snapshot()==sampler.draw(12345).private_snapshot()
    assert all(not c["b"] or c["s"] for c in w._cells.values())
    assert any(c["e"] and not c["s"] for c in w._cells.values())
