"""Controller-only adversarial tests; no scientific modules or worlds run."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import resource
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

HERE=Path(__file__).resolve();sys.path.insert(0,str(HERE.parent))
spec=importlib.util.spec_from_file_location('rail_controller_gates_under_test',HERE.parent/'workflow_controller.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)


def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');return path


class GateTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(prefix='rail_controller_gate_');self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)/'project';self.pkg=self.root/'M3_交付记录/test_package';self.pkg.mkdir(parents=True)
        self.script=self.pkg/'scripts/workflow_controller.py';self.script.parent.mkdir()
        self.stack=[]
        for name,value in [('ROOT',self.root),('PKG',self.pkg),('HERE',self.script)]:
            obj=patch.object(m,name,value);obj.start();self.addCleanup(obj.stop)
        self.proposal=dict(base_world_config={'fixed_observer':1},base_geometry_config={'fixed_geometry':1},
            public_controls_path='public/controls.json',baseline_reuse={'index':{'path':'baseline_evidence/index.json'}},
            runs=[dict(private_condition='uniform',seed=100+i//3,arm=m.ARMS[i%3]) for i in range(36)])
        self.proposal_path=write(self.pkg/'proposal.json',self.proposal)
        self.index=write(self.pkg/'baseline_evidence/index.json',{'test_only':True})
        controls=write(self.root/'public/controls.json',{'public_only':True})
        files={'code/forensics/policies/frozen_core.py':'a'*64,
            str((self.script.parent/'episode_runner.py').relative_to(self.root)):'b'*64,
            str((self.script.parent/'audit_prior_episode.py').relative_to(self.root)):'c'*64,
            str(self.proposal_path.relative_to(self.root)):m.sha(self.proposal_path),
            str(self.index.relative_to(self.root)):m.sha(self.index),'public/controls.json':m.sha(controls)}
        self.manifest={'files':files};self.manifest_path=write(self.root/'source_manifest.json',self.manifest)
        self.workflow=self.pkg/'workflow';self.workflow.mkdir()
        self.gate_path=write(self.workflow/'main_gate.json',dict(status='PASS',main_authorized=True,
            proposal_sha256=m.sha(self.proposal_path),source_manifest_sha256=m.sha(self.manifest_path)))

    def claim(self):
        return m.create_main_registration(self.pkg,self.workflow,self.proposal_path,self.gate_path,self.manifest_path)

    def short_fixture(self):
        directory=self.pkg/'short';entries=[]
        for i,arm in enumerate(m.ARMS):
            d=directory/arm
            binding=dict(files=self.manifest['files'],before_world_generation=True)
            write(d/'source_binding.json',binding)
            common=dict(episode_id='ep_short_'+str(i),arm=arm,execution_role='probe',scheduler_mode='rail_block4',
                        private_condition='uniform',seed=2026110702)
            write(d/'declared_plan.json',dict(common,proposal_sha256=m.sha(self.proposal_path),
                world_config=self.proposal['base_world_config'],geometry_config=self.proposal['base_geometry_config'],
                config=dict(time_budget_s=600,max_actions=60),source_binding_sha256=m.sha(d/'source_binding.json')))
            write(d/'result.json',dict(common,status='PASS',source_binding_unchanged=True,
                time_budget_s=600,max_actions=60,actions=20,simulated_s=599.9))
            entries.append(dict(status='PASS',arm=arm,cpu_s=1.,actions=20,simulated_s=599.9))
        summary=dict(status='PASS',entries=entries,seed=2026110702,condition='uniform',main_worlds_generated=0,total_cpu_s=3.)
        return directory,summary

    def alter_probe(self,directory,field,value):
        for name in ('declared_plan.json','result.json'):
            path=directory/'N-S'/name;data=m.load(path);data[field]=value;write(path,data)

    def test_baseline_and_frozen_matrices_do_not_claim_new_main(self):
        write(self.pkg/'baseline_evidence/registered_matrix.json',{'historical':True})
        write(self.pkg/'freeze/project/package/workflow/registered_matrix.json',{'frozen_copy':True})
        ref=self.claim();record=m.load(ref['path'])
        self.assertEqual(record['workflow_path'],str(self.workflow))
        self.assertEqual(record['proposal_sha256'],m.sha(self.proposal_path))
        self.assertEqual(record['gate_sha256'],m.sha(self.gate_path))
        self.assertEqual(record['source_manifest_sha256'],m.sha(self.manifest_path))
        self.assertEqual(ref['sha256'],m.sha(ref['path']))

    def test_second_claim_refused_and_first_bytes_unchanged(self):
        ref=self.claim();original=Path(ref['path']).read_bytes()
        with self.assertRaises(RuntimeError):self.claim()
        self.assertEqual(Path(ref['path']).read_bytes(),original)

    def test_any_partial_claim_refuses_initialization_before_new_output(self):
        (self.pkg/'main_registration.json').write_text('{partial claim')
        output=self.pkg/'second_workflow'
        with self.assertRaisesRegex(RuntimeError,'registration already exists'):
            m.Workflow(types.SimpleNamespace(package_root=self.pkg,output=output))
        self.assertFalse(output.exists())

    def test_two_competing_claimers_have_exactly_one_owner(self):
        def attempt(_):
            try:self.claim();return True
            except (RuntimeError,FileExistsError):return False
        with ThreadPoolExecutor(max_workers=2) as pool:answers=list(pool.map(attempt,range(2)))
        self.assertEqual(sorted(answers),[False,True])
        self.assertEqual(m.load(self.pkg/'main_registration.json')['status'],'CLAIMED_BEFORE_MAIN_WORLD_GENERATION')

    def test_failed_gate_creates_no_claim(self):
        gate=m.load(self.gate_path);gate['status']='FAIL';gate['main_authorized']=False;write(self.gate_path,gate)
        with self.assertRaises(AssertionError):self.claim()
        self.assertFalse((self.pkg/'main_registration.json').exists())

    def test_gate_from_other_freeze_creates_no_claim(self):
        gate=m.load(self.gate_path);gate['source_manifest_sha256']='0'*64;write(self.gate_path,gate)
        with self.assertRaises(AssertionError):self.claim()
        self.assertFalse((self.pkg/'main_registration.json').exists())

    def test_claim_cannot_bind_external_workflow(self):
        with self.assertRaises(AssertionError):
            m.create_main_registration(self.pkg,self.root/'other',self.proposal_path,self.gate_path,self.manifest_path)

    def test_three_short_probes_accept_exact_identity(self):
        d,s=self.short_fixture();r=m.validate_short_probes(d,s,self.manifest,self.proposal)
        self.assertEqual(r['status'],'PASS');self.assertEqual(len(r['records']),3)

    def test_short_duplicate_arm_refused(self):
        d,s=self.short_fixture();s['entries'][1]['arm']='N-S'
        with self.assertRaises(AssertionError):m.validate_short_probes(d,s,self.manifest,self.proposal)

    def test_short_old_scheduler_mode_refused_even_with_same_sources(self):
        d,s=self.short_fixture();self.alter_probe(d,'scheduler_mode','baseline')
        with self.assertRaises(AssertionError):m.validate_short_probes(d,s,self.manifest,self.proposal)

    def test_short_wrong_role_refused(self):
        d,s=self.short_fixture();self.alter_probe(d,'execution_role','fixture')
        with self.assertRaises(AssertionError):m.validate_short_probes(d,s,self.manifest,self.proposal)

    def test_short_wrong_seed_refused(self):
        d,s=self.short_fixture();self.alter_probe(d,'seed',2026110703)
        with self.assertRaises(AssertionError):m.validate_short_probes(d,s,self.manifest,self.proposal)

    def test_short_wrong_condition_refused(self):
        d,s=self.short_fixture();self.alter_probe(d,'private_condition','aligned')
        with self.assertRaises(AssertionError):m.validate_short_probes(d,s,self.manifest,self.proposal)

    def test_short_rehashed_source_corruption_refused(self):
        d,s=self.short_fixture();path=d/'N-S/source_binding.json';binding=m.load(path)
        binding['files']['code/forensics/policies/frozen_core.py']='0'*64;write(path,binding)
        plan=m.load(d/'N-S/declared_plan.json');plan['source_binding_sha256']=m.sha(path);write(d/'N-S/declared_plan.json',plan)
        with self.assertRaises(AssertionError):m.validate_short_probes(d,s,self.manifest,self.proposal)

    def test_short_child_cpu_cannot_be_omitted(self):
        d,s=self.short_fixture();s['total_cpu_s']=2.
        with self.assertRaises(AssertionError):m.validate_short_probes(d,s,self.manifest,self.proposal)

    @staticmethod
    def audit_record(role='probe'):
        return dict(status='PASS',episode_id='ep_fixed',audit_script_sha256='a'*64,missing_required_checks=[],
            scoring={'status':'PASS'},policy={'status':'PASS'},scheduler={'status':'PASS','mode':'rail_block4'},
            contract=dict(scheduler_mode='rail_block4',execution_role=role,arm='N-S'),
            runtime_sources={'complete_manifest_sha256':'b'*64})

    def check_audit(self,record,role='probe'):
        return m.audit_identity_ok(record,script_sha256='a'*64,manifest_sha256='b'*64,
                                   episode_id='ep_fixed',role=role,arm='N-S')

    def test_full_probe_and_main_audit_identity_both_accepted(self):
        self.assertTrue(self.check_audit(self.audit_record()))
        self.assertTrue(self.check_audit(self.audit_record('main'),'main'))

    def test_audit_mode_and_script_source_mutations_refused(self):
        changes=[('audit_script_sha256','0'*64),('episode_id','ep_other'),('missing_required_checks',['numerical'])]
        for key,value in changes:
            with self.subTest(key=key):
                record=self.audit_record();record[key]=value;self.assertFalse(self.check_audit(record))
        for section,key,value in [('scheduler','mode','baseline'),('contract','scheduler_mode','baseline'),
                                  ('contract','arm','P-S'),('contract','execution_role','main'),
                                  ('runtime_sources','complete_manifest_sha256','0'*64)]:
            with self.subTest(section=section,key=key):
                record=self.audit_record();record[section][key]=value;self.assertFalse(self.check_audit(record))

    def fake_preparation(self,cpu=1.):
        w=m.Workflow.__new__(m.Workflow);w.out=self.workflow;w.a=types.SimpleNamespace(package_root=self.pkg,source_manifest=self.manifest_path)
        w.proposal=self.proposal;w.manifest=self.manifest;w.ledger={'preparation_charged_cpu_s':0}
        w.short={'entries':[dict(arm=a,cpu_s=1.,simulated_s=600,actions=20) for a in m.ARMS]}
        def run_one(label,cmd,limit,memory,path,expected_key='status',result_validator=None):
            if label=='full_probe':
                eid=cmd[cmd.index('--episode-id')+1];arm=cmd[cmd.index('--arm')+1];w.test_identity=(eid,arm)
                result=dict(status='PASS',scheduler_mode='rail_block4',time_budget_s=6332,max_actions=2263,
                    simulated_s=6331,actions=24,task_action_counts={'inventory:P1_C1':1},peak_vmsize_kib=1024**2,output_bytes=4096)
            elif label=='full_probe_audit':
                eid,arm=w.test_identity;result=self.audit_record()
                result.update(episode_id=eid,audit_script_sha256='c'*64,numerical={'all_prefix_views':7},peak_vmsize_kib=1024**2)
                result['contract']['arm']=arm;result['runtime_sources']['complete_manifest_sha256']=m.sha(self.manifest_path)
            else:result=dict(status='PASS',resources={'peak_vmsize_kib':1024**2})
            write(path,result)
            if result_validator is not None:self.assertTrue(result_validator(result))
            return dict(cpu_s=cpu,peak_rss_kib=1024),result
        w.run_one=run_one;return w

    @contextmanager
    def fake_capacity(self):
        with patch.object(m,'resources',return_value=dict(cpu_slots=2,cpu_quota=2,memory_cap_bytes=64*1024**3,memory_current_bytes=1024**3)),patch.object(m,'can_admit',return_value=True):
            yield

    def test_prepare_claim_is_written_before_main_matrix(self):
        w=self.fake_preparation();original=m.save;observed=[]
        def inspect_save(path,data):
            if Path(path).name=='registered_matrix.json':
                observed.append(m.load(self.pkg/'main_registration.json'))
                self.assertEqual(data['main_registration']['sha256'],m.sha(self.pkg/'main_registration.json'))
            original(path,data)
        with self.fake_capacity(),patch.object(m,'save',side_effect=inspect_save):rows=w.prepare()
        self.assertEqual(len(rows),36);self.assertEqual(len(observed),1)

    def test_matrix_write_failure_keeps_permanent_claim(self):
        w=self.fake_preparation();original=m.save
        def fail_matrix(path,data):
            if Path(path).name=='registered_matrix.json':raise OSError('intentional matrix write failure')
            original(path,data)
        with self.fake_capacity(),patch.object(m,'save',side_effect=fail_matrix),self.assertRaises(OSError):w.prepare()
        self.assertTrue((self.pkg/'main_registration.json').is_file())
        with self.assertRaises(RuntimeError):m.assert_registration_available(self.pkg)

    def test_forecast_failure_never_claims_main(self):
        w=self.fake_preparation(cpu=100000.)
        with self.fake_capacity(),self.assertRaisesRegex(RuntimeError,'resource gate failed'):w.prepare()
        self.assertFalse((self.pkg/'main_registration.json').exists())
        self.assertFalse((self.workflow/'registered_matrix.json').exists())

    def test_failed_identity_is_charged_and_rejected_by_run_one(self):
        w=m.Workflow.__new__(m.Workflow);w.out=self.workflow;(w.out/'logs').mkdir();w.owned={}
        w.ledger=dict(preparation_charged_cpu_s=0.,charged_cpu_s=7200.,preparation_entries=[])
        output=w.out/'fake_audit.json';record=self.audit_record();record['scheduler']['mode']='baseline'
        code='from pathlib import Path;import json;Path('+repr(str(output))+').write_text('+repr(json.dumps(record))+')'
        with self.assertRaisesRegex(RuntimeError,'preparation check failed'):
            w.run_one('identity_only',[sys.executable,'-c',code],2,1,output,result_validator=self.check_audit)
        row=w.ledger['preparation_entries'][0]
        self.assertEqual(row['status'],'FAIL');self.assertEqual(row['exit_code'],0)
        self.assertEqual(w.ledger['charged_cpu_s'],7200.+row['cpu_s']);self.assertFalse(w.owned)


def main():
    output=Path(sys.argv[1]);assert not output.exists()
    cpu=time.process_time();children=resource.getrusage(resource.RUSAGE_CHILDREN)
    suite=unittest.defaultTestLoader.loadTestsFromTestCase(GateTests)
    result=unittest.TextTestRunner(verbosity=2).run(suite)
    used=resource.getrusage(resource.RUSAGE_CHILDREN)
    receipt=dict(status='PASS' if result.wasSuccessful() else 'FAIL',tests=result.testsRun,
        failures=[dict(test=str(case),traceback=error) for case,error in result.failures+result.errors],
        cpu_s=time.process_time()-cpu+(used.ru_utime-children.ru_utime)+(used.ru_stime-children.ru_stime),
        new_worlds=0,new_observations=0,new_posteriors=0,
        scope='synthetic controller records, temporary exclusive-registration files, and one trivial subprocess; no science runner',
        source_sha256={str(HERE):m.sha(HERE),str(HERE.parent/'workflow_controller.py'):m.sha(HERE.parent/'workflow_controller.py')})
    output.parent.mkdir(parents=True,exist_ok=True)
    with output.open('x') as f:json.dump(receipt,f,ensure_ascii=False,indent=2);f.write('\n')
    print(json.dumps({k:receipt[k] for k in ('status','tests','cpu_s','failures')},ensure_ascii=False))
    return 0 if result.wasSuccessful() else 1


if __name__=='__main__':raise SystemExit(main())
