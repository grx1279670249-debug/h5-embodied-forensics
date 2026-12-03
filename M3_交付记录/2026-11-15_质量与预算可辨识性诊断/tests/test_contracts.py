import copy,sys,unittest,tempfile
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from contracts import verify_pairing,normalized_task,protection_count,reject_private
from policy_adapter import verify_r2_choice,ROUTE
from contracts import file_sha
from workflow_controller import Workflow
from argparse import Namespace

class ContractTests(unittest.TestCase):
    def rows(self):
        return [dict(status='PASS',contract=dict(seed=100,study_policy=p,budget_s=b,public_task_sha256='task'+str(b),normalized_public_task_sha256='normalized'),truth=dict(static_private_object_sha256='static')) for p in ('A','B') for b in (6332,12663)]
    def test_pairing(self):self.assertEqual(verify_pairing(self.rows(),1,4)['episodes'],4)
    def test_each_forbidden_pairing_change(self):
        for section,key in [('truth','static_private_object_sha256'),('contract','normalized_public_task_sha256'),('contract','public_task_sha256')]:
            rows=self.rows();rows[-1][section][key]='changed'
            with self.assertRaises(ValueError):verify_pairing(rows,1,4)
    def test_duplicate_cell(self):
        rows=self.rows();rows[-1]=rows[0]
        with self.assertRaises(ValueError):verify_pairing(rows,1,4)
    def test_budget_whitelist(self):
        a=dict(time_budget_s=6332,max_actions=2263,task_sha256='a',registry={'x':1})
        b=dict(a,time_budget_s=12663,max_actions=4524,task_sha256='b')
        self.assertEqual(normalized_task(a),normalized_task(b));b['registry']={'x':2};self.assertNotEqual(normalized_task(a),normalized_task(b))
    def test_old_and_new_protection_receipts(self):
        for key in ('count','checked_files'):self.assertEqual(protection_count(dict(status='PASS',**{key:2},protected_files={'a':'x','b':'y'})),2)
        with self.assertRaises(ValueError):protection_count(dict(status='PASS',count=2,checked_files=3))
    def test_private_input_rejected(self):
        for bad in ({'private_condition':'aligned'},{'state':{'truth_id':'x'}},{'id':'ep_2026111501'}):
            with self.assertRaises(ValueError):reject_private(bad,(2026111501,))
    def test_r2_skips_unaffordable_but_does_not_retry(self):
        before=dict(next_route_index=0,skipped=[],route_sha256=file_sha(ROUTE))
        snapshot=dict(current=True,execution_ready=True,agent={'node_id':'n'},execution=dict(requests_used=0,max_requests=10,remaining_budget_s=5))
        route=[{'action_id':'a'},{'action_id':'b'}];task={'actions':{'a':{'task_id':'t'},'b':{'task_id':'t'}}}
        after=dict(before,next_route_index=2,skipped=[dict(route_index=0,action_id='a',reason='exceeds_remaining_budget')])
        d=dict(status='chosen',action_id='b',route_index=1,nominal_cost_s=2,skipped_unaffordable_or_unreachable=1,task_id='t',review_target_track_id=None)
        self.assertTrue(verify_r2_choice(before,d,after,snapshot,{'a':10,'b':2},route,task))
        bad=dict(after,next_route_index=1)
        with self.assertRaises(ValueError):verify_r2_choice(before,d,bad,snapshot,{'a':10,'b':2},route,task)
    def test_existing_claim_prevents_constructor_work(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'main_registration.json').write_text('partial claim')
            with self.assertRaises(ValueError):Workflow(Namespace(package_root=p,source_manifest=p/'absent.json'))
            self.assertFalse((p/'workflow_v1').exists())
if __name__=='__main__':unittest.main()
