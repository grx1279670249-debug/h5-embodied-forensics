import copy
import json
import unittest

from forensics.evidence.h5_public_history import read_legacy_pair, validate_paired_history
from forensics.inference.h5_surface_evidence import SurfaceReport
from forensics.sim.h5_surface_world import content_digest, make_surface_world, state_identity


class WorkOrderContracts(unittest.TestCase):
    def test_state_bit_and_provenance(self):
        original = {"P2_C1:a": [1, 0, 0, 1, 1, 1], "P2_C2:b": [0, 0, 2, 0, 0, 1]}
        base = dict(cells=original, environment_seed=42, source_episode="episode-1", truth_digest=content_digest(original))
        first = make_surface_world(base, ["P2_C1"], (1, 0))
        second = make_surface_world(base, ["P2_C1"], (0, 0))
        self.assertEqual(first["surface_provenance"]["pair_id"], second["surface_provenance"]["pair_id"])
        self.assertNotEqual(first["truth_digest"], second["truth_digest"])
        self.assertEqual(first["cells"]["P2_C2:b"], tuple(original["P2_C2:b"]))
        self.assertEqual(original["P2_C1:a"][1], 0)
        altered = copy.deepcopy(first)
        altered["cells"]["P2_C1:a"] = second["cells"]["P2_C1:a"]
        with self.assertRaises(ValueError):
            state_identity(altered)
        with self.assertRaises(ValueError):
            make_surface_world(first, ["P2_C1"], (1, 0))

    def test_stale_legacy_overlay_can_be_read_from_actual_cells(self):
        legacy = dict(cells={"C:a": [1,0,0,0,0,1]}, environment_seed=7, source_episode="old",
                      surface_world_version="surface_visual.v2", surface_components=["C"], truth_digest="stale")
        altered = copy.deepcopy(legacy); altered["cells"]["C:a"][1] = 1
        self.assertNotEqual(state_identity(legacy), state_identity(altered))

    def test_paired_public_projection(self):
        wire = json.dumps(SurfaceReport(511,"not_seen").to_wire())
        row = dict(first=wire,second=wire,view="left",stream="positive",sample="paired-004",first_root="private-id")
        args = dict(archive_version="surface_exposure_study.v2",component="C",patch="C:a",prior=.2)
        public = read_legacy_pair(row,**args)
        self.assertEqual(public, read_legacy_pair(dict(row,stream="independent",sample="other"),**args))
        self.assertEqual(public, validate_paired_history(public))
        for wrong in (dict(public,stream="positive"), dict(public,observations=[dict(public["observations"][0],seed=4),
                                                                                public["observations"][1]])):
            with self.assertRaises(ValueError):
                validate_paired_history(wrong)
