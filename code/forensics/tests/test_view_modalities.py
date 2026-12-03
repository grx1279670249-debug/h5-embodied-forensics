"""Regression tests for shared-source evidence, feature geometry and physical import."""
import hashlib
import json
import random
import tempfile
import unittest
from pathlib import Path

from forensics.inference.h5_view_evidence import Channel,Evidence,US_RECIPE,generate_reading,ray_recipe
from forensics.scripts.h5_calibrate_repeat_views import reduce_manifest

CFG=dict(visual_q=.8,lip_depth_m=.08,lip_edge_m=.002,witness_offsets_m=[-.012,0.,.012])
CHANNEL=Channel(.55,.5,.04,.5,.75,.18,.10,.90,.02,.10,.80,.10,.85)

class ViewEvidenceTests(unittest.TestCase):
    def test_rays_and_hidden_buckling(self):
        def rec(camera):
            return ray_recipe(camera,(0.,0.,0.),(1.,0.,0.),(0.,1.,0.),.85,CFG)
        a,b,c=rec((.5,0.,0.)),rec((1.5,0.,0.)),rec((.55,-.2,0.))
        self.assertEqual(a[2],b[2]);self.assertNotEqual(a[2][1],7);self.assertEqual(c[2][1],7)
        self.assertEqual(generate_reading((1,0,1,0,1,1),c,CHANNEL,random.Random(2))[0],"v:0:unknown")

    def test_source_identity_and_support(self):
        state=Evidence({"p":.01},CHANNEL)
        state.update("p","ultrasound_request_1",US_RECIPE,"us:abnormal")
        self.assertIn("p",state.internal_flags);self.assertFalse(state.direct_candidates)
        p=state.probability("p")
        self.assertFalse(state.update("p","ultrasound_request_1",US_RECIPE,"us:abnormal"))
        self.assertEqual(p,state.probability("p"))
        with self.assertRaises(ValueError):
            state.update("p","ultrasound_request_1",US_RECIPE,"us:clear")
        a=("visual",.85,(7,4,1));state.update("p","capture_1",a,"v:4:cue")
        self.assertFalse(state.direct_candidates)

    def test_measurement_import_and_duplicate_pairs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)
            def item(name):
                p=root/name;p.write_text("format fixture "+name)
                return dict(path=name,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
            ref=dict(**item("reference"),kind="independent_adjudicated_label")
            def measurement(i,x):
                return dict(**item("raw"+str(i)),kind="measured",capture_id="c"+str(i),t_s=i,
                    camera_xyz_m=[x,0,0],forward=[-1,0,0],outcome="cue",visible_features=["centre"])
            pair=dict(specimen="format_fixture",target="point",load_state="fixed",target_xyz_m=[0,0,0],
                buckled=False,independent_reference=ref,first=measurement(1,1.),second=measurement(2,1.5))
            p=root/"m.json";pack=dict(schema="physical_repeat_views.v1",pairs=[pair]);p.write_text(json.dumps(pack))
            result=reduce_manifest(p);self.assertEqual(result["groups"][0]["geometry"],"distance_only")
            self.assertEqual(result["groups"][0]["repeat_given_first_cue"],1)
            pack["pairs"].append(pair);p.write_text(json.dumps(pack))
            with self.assertRaises(ValueError):reduce_manifest(p)
