import unittest
from types import SimpleNamespace
import numpy as np

from forensics.inference.h5_prior_trust import ColumnPriorTrust, SiteFactors, local_relation_estimates
from forensics.inference.h5_surface_evidence import SurfaceChannel, SurfaceReport, VERSION
from forensics.sim.h5_view_inspection import Inspection


def sensor(relation):
    return SurfaceChannel(.55,.5,.04,.5,.75,.18,.1,.9,.02,.1,.8,.1,.85,*relation,.9,.95)


class PriorTrustTest(unittest.TestCase):
    def setUp(self):
        self.ch=sensor((.7,.4));self.clear=(VERSION,.9,(7,1,4),(511,73,292))
        self.state=ColumnPriorTrust({"a":.8,"b":.3},{"a":1,"b":3},self.ch)

    def test_single_observed_site_matches_local_bayes_under_shared_prior(self):
        start=self.state.snapshot();self.state.apply("1","a",self.clear,SurfaceReport(511,"seen",7,"cue"))
        end=self.state.snapshot()
        self.assertAlmostEqual(end["adaptive"]["patch"][0],end["local"]["patch"][0],places=12)
        self.assertNotEqual(start["adaptive"]["patch"][1],end["adaptive"]["patch"][1])
        self.assertAlmostEqual(start["local"]["patch"][1],end["local"]["patch"][1],places=14)

    def test_physical_block_and_source_identity(self):
        blocked=(VERSION,0.,(0,0,0),(0,0,0));r=SurfaceReport(0,"unknown")
        start=self.state.snapshot()
        self.state.apply("a","a",blocked,r)
        self.assertFalse(self.state.apply("a","a",blocked,r))
        with self.assertRaises(ValueError):self.state.apply("a","b",blocked,r)
        np.testing.assert_allclose(self.state.snapshot()["adaptive"]["patch"],start["fixed"]["patch"],rtol=0,atol=1e-13)
        self.assertAlmostEqual(self.state.snapshot()["adaptive"]["trust"],.5)

    def test_relationships_with_equal_distributions_are_indistinguishable(self):
        factors=SiteFactors();factors.include(self.ch,self.clear,SurfaceReport(511,"not_seen"))
        out=local_relation_estimates(factors,[self.ch,self.ch],.3,.6)
        self.assertAlmostEqual(out["trust"],.6);self.assertAlmostEqual(out["fixed"],out["adaptive"])

    def test_inconsistent_lip_history_is_atomic(self):
        self.state.apply("1","a",self.clear,SurfaceReport(511,"not_seen"))
        before=self.state.snapshot()
        with self.assertRaises(ValueError):self.state.apply("2","a",self.clear,SurfaceReport(73,"unknown"))
        self.assertNotIn("2",self.state.captures)
        np.testing.assert_array_equal(self.state.snapshot()["adaptive"]["patch"],before["adaptive"]["patch"])

    def test_visual_only_registered_work_order(self):
        g=SimpleNamespace(start="origin",tasks={"severe:C":{"task_kind":"severe","component_id":"C"}},
                          actions={"a":{"task_id":"severe:C"}}, options={}, route=[{"action_id":"a"}],
                          catalog={"column_component_ids":["C"]}, templates={}, ids=[], mandatory={})
        conf=dict(vars(self.ch),work_order={"severe:C":["a"]},max_action_occurrences=2)
        run=Inspection(g,SimpleNamespace(mixed_source=None),{},conf,"B",600)
        self.assertEqual(run.summary()["missing_tasks"],["severe:C"])
        self.assertNotIn("mixed_evidence",run.summary())
