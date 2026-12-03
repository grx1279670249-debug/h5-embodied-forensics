import random
import unittest

import numpy as np

from forensics.inference.h5_surface_evidence import ALL_SURFACE, VERSION, SurfaceChannel, SurfaceEvidence, SurfaceReport, sample_surface
from forensics.inference.h5_view_evidence import Channel, Evidence, US_RECIPE, generate_reading
from forensics.policies.h5_view_allocation import as_recipe


LEGACY = Channel(.55,.5,.04,.5,.75,.18,.1,.9,.02,.1,.8,.1,.85)
PID = "P2_C1:check"
FULL = (VERSION,.85,(7,7,7),(511,511,511))
PART = (VERSION,.85,(1,1,1),(73,73,73))
BLIND = (VERSION,0.,(0,0,0),(0,0,0))
READ = (.5,.5,.5,.5)


def config(pair):
    return dict(vars(LEGACY), surface_observation=dict(schema=VERSION, components=["P2_C1"],
                exposure_if_buckled=pair[0], exposure_if_not_buckled=pair[1],
                exposure_sensitivity=.90,exposure_specificity=.95))


class SurfaceReportTests(unittest.TestCase):
    def test_optical_outcomes(self):
        channel = SurfaceChannel.from_protocol(config((.7,.4)))
        hidden = (1,0,0,0,1,1)
        straight = (0,1,0,0,0,1)
        def see(cell, recipe, draws=READ):
            return sample_surface(cell,recipe,channel,draws)
        self.assertEqual(see(hidden,FULL), SurfaceReport(511,"not_seen"))
        self.assertEqual(see(hidden,PART), SurfaceReport(73,"not_seen"))
        self.assertFalse(see(hidden,PART).local_negative)
        self.assertEqual(see(hidden,BLIND),SurfaceReport(0,"unknown"))
        self.assertEqual(see(straight,FULL,(.01,.5,.5,.5)),SurfaceReport(511,"unknown"))
        self.assertEqual(see(straight,PART),SurfaceReport(73,"seen",1))
        self.assertEqual(see(straight,FULL),SurfaceReport(511,"seen",7,"clear"))
        self.assertTrue(see(straight,FULL,(.5,.99,.5,.5)).local_negative)
        spurious = see(hidden,FULL,(.5,.01,.5,.5))
        self.assertEqual(spurious, SurfaceReport(511,"seen",7,"clear"))
        self.assertEqual(spurious, see(straight,FULL,(.5,.01,.5,.5)))
        self.assertEqual(see(hidden,FULL,(.5,.01,.01,.5)),see((0,0,0,0,0,1),FULL,(.5,.01,.01,.5)))
        # A persistent misleading visible contour can still give a false buckling cue.
        self.assertEqual(see((0,1,0,2,0,1),FULL).shape,"cue")

    def test_distinct_scope_single_source_and_conflicts(self):
        state = SurfaceEvidence({PID:.5},config((.7,.4)))
        r = SurfaceReport(73,"not_seen")
        state.update(PID,"capture-A",PART,r)
        self.assertFalse(state.exposure_negative or state.qualified)
        full = SurfaceReport(ALL_SURFACE,"not_seen")
        state.update(PID,"capture-B",FULL,full)
        before = state.probability(PID)
        self.assertFalse(state.update(PID,"capture-B",FULL,full))
        self.assertEqual(before,state.probability(PID))
        self.assertEqual(state.surface_summary()["local_exposure_checked"],[PID])
        self.assertFalse(state.direct_candidates or state.qualified)
        with self.assertRaises(ValueError):
            state.update(PID,"capture-B",FULL,SurfaceReport(511,"unknown"))
        state.update(PID,"capture-C",FULL,SurfaceReport(511,"seen",7,"clear"))
        self.assertEqual(state.surface_summary()["exposure_conflicts"],[PID])
        self.assertEqual(state.surface_summary()["local_exposure_checked"],[])
        self.assertEqual(len(state.sources),3)
        self.assertFalse(state.direct_candidates)

    def test_known_posteriors_and_joint_marginalization(self):
        for pars, target in [((.55,.55),.5), ((.7,.4),.355/(.355+.610))]:
            state = SurfaceEvidence({PID:.5},config(pars))
            state.update(PID,"dark",BLIND,SurfaceReport(0,"unknown"))
            self.assertAlmostEqual(state.probability(PID),.5)
            self.assertLess(state.gain(PID,BLIND,4,.01),1e-12)
            self.assertGreater(state.gain(PID,FULL,4,.01),0)
            state.update(PID,"surface",FULL,SurfaceReport(511,"not_seen"))
            self.assertAlmostEqual(state.probability(PID),target)
            channel = state.visual_channel
            rec=(VERSION,.84,(7,1,0),(511,73,0))
            labels,matrix=channel.law(rec)
            reduced,grouped=channel.coarsened_law(rec)
            np.testing.assert_allclose(matrix.sum(axis=0),1,atol=1e-12,rtol=0)
            for key,prob in zip(reduced,grouped):
                np.testing.assert_allclose(prob,sum(row for l,row in zip(labels,matrix) if l.coarsen()==key))
            self.assertEqual(as_recipe([VERSION,.84,[7,1,0],[511,73,0]]),rec)
            self.assertEqual(SurfaceReport.from_wire(SurfaceReport(73,"seen",1).to_wire()),SurfaceReport(73,"seen",1))
            with self.assertRaises(ValueError):
                SurfaceReport(73,"seen",1,"clear")

    def test_version_isolation_and_internal_modality(self):
        state=SurfaceEvidence({PID:.5,"P1_C1:legacy":.5},config((.7,.4)))
        original=("visual",.85,(7,1,4))
        reading=generate_reading((1,0,0,0,0,1),original,LEGACY,random.Random(0))[0]
        self.assertEqual(reading,"v:0:unknown")
        with self.assertRaises(ValueError):
            state.update(PID,"old",original,reading)
        state.update("P1_C1:legacy","c",original,reading)
        old=Evidence({PID:.5},LEGACY)
        old.update(PID,"us",US_RECIPE,"us:abnormal")
        state.update(PID,"us",US_RECIPE,"us:abnormal")
        self.assertAlmostEqual(state.probability(PID),old.probability(PID))
        self.assertIn(PID,state.internal_flags)
        self.assertFalse(state.exposure_seen or state.direct_candidates or state.full_views)
