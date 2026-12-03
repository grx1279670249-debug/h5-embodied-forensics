"""Invariants of the public candidate and pier-token switches."""
from collections import Counter
from types import SimpleNamespace
import unittest

from forensics.policies.h5_ultrasound_quotas import CandidateQuotaAllocation, Exclusion


def inputs():
    cols=["P1_C1","P1_C2","P2_C1","P2_C2","P3_C1","P3_C2"]
    points=[f"{c}:{i:02d}" for c in cols for i in range(12)]
    options={p+"@"+m:dict(pid=p,cid=p.split(":")[0],mode="us" if m=="us" else "visual",pose=p+m,
             recipe=("us" if m=="us" else "visual",1.,(0,0,0))) for p in points for m in ("near","us")}
    access=SimpleNamespace(ids=points,catalog={"column_component_ids":cols},patches={p:{"component_id":p.split(":")[0]} for p in points},
        options=options, templates={p:{m:p+"@"+m for m in ("near","us")} for p in points})
    weights=object()
    state=SimpleNamespace(cues={},qualified=set(),unknown=set(),weights=lambda p:weights,probability=lambda p:.1,
        gain=lambda p,rec,loss,tie:1. if rec[0]=="visual" else 2.+int(p[-2:]))
    conf=dict(failure=.02,coverage_camera_poses_limit=3,extra_limit_per_bridge=12,
              extra_limit_per_column=2,us_limit_per_bridge=6,miss_to_false_referral_loss=4,loss_tie_weight=.01)
    book=SimpleNamespace(options={c:sorted(a for a in options if options[a]["cid"]==c) for c in cols})
    return access,state,conf,book


class UltrasoundQuotaTests(unittest.TestCase):
    def setUp(self):
        self.access,self.state,self.conf,self.book=inputs()
        self.prior=dict.fromkeys(self.access.ids,.1)

    def policy(self,wide=False,reserve=False):
        return CandidateQuotaAllocation(self.access,self.prior,self.conf,expand=wide,reserve=reserve)

    def choose(self,rule,c="P1_C1",budget=20.,poses=None):
        ids=self.book.options[c]
        choice,w=rule.select(c,self.state,dict(clock=0.,budget=budget,pose_counts=poses or {}),
                     self.book,dict(next_action="next",prices=[[5.,5.,5.] for _ in ids]))
        return choice, dict(zip(ids,w["rows"]))

    def test_legacy_choice_and_visual_controls(self):
        old=self.policy()
        chosen,rows=self.choose(old)
        expected=old.choose("P1_C1",self.state,lambda aid:True,lambda aid:5.,{})
        self.assertEqual(expected,chosen)
        larger,wide_rows=self.choose(self.policy(wide=True))
        self.assertEqual(larger["action"],"P1_C1:11@us")
        self.assertTrue(rows["P1_C1:11@us"][0]&Exclusion.OUTSIDE_LIST)
        self.assertFalse(wide_rows["P1_C1:11@us"][0]&Exclusion.OUTSIDE_LIST)
        self.assertTrue(wide_rows["P1_C1:11@near"][0]&Exclusion.OUTSIDE_LIST)
        self.assertEqual(old.quota()["total_used"],0)

    def test_reserved_tokens_are_charged_on_request(self):
        rule=self.policy(wide=True,reserve=True)
        for c in ("P1_C1","P1_C1","P1_C2","P1_C2","P2_C1"):
            ch,_=self.choose(rule,c)
            self.assertTrue(ch["action"].endswith("@us"))
            rule.accept(ch)  # Capture failure and bad contact receive the same charge.
        self.assertEqual(rule.quota()["dedicated_remaining"],[0,0,1])
        self.assertEqual(rule.quota()["shared_remaining"],0)
        ch,rows=self.choose(rule,"P2_C2")
        self.assertTrue(ch["action"].endswith("@near"))
        self.assertTrue(rows["P2_C2:01@us"][0]&Exclusion.RESERVED_FOR_OTHER_PIERS)
        ch,_=self.choose(rule,"P3_C2");rule.accept(ch)
        self.assertEqual(rule.quota()["total_used"],6)
        _,rows=self.choose(rule,"P3_C1")
        self.assertTrue(rows["P3_C1:01@us"][0]&Exclusion.US_LIMIT)

    def test_price_and_physical_limits(self):
        rule=self.policy(wide=True)
        ch,rows=self.choose(rule,budget=8.)
        self.assertIsNone(ch)
        self.assertTrue(all(r[0]&Exclusion.NEXT_ACTION_UNAFFORDABLE for r in rows.values()))
        self.assertFalse(any(r[0]&Exclusion.ACTION_UNAFFORDABLE for r in rows.values()))
        pose=self.access.options["P1_C1:11@us"]["pose"]
        ch,rows=self.choose(rule,poses={("severe:P1_C1",pose):3})
        self.assertNotEqual(ch["action"],"P1_C1:11@us")
        self.assertTrue(rows["P1_C1:11@us"][0]&Exclusion.POSE_LIMIT)

if __name__=="__main__":
    unittest.main()
