"""Synthetic child-lifecycle tests; no scientific imports or worlds."""
import importlib.util,json,sys,tempfile,time,types
from pathlib import Path
HERE=Path(__file__).resolve();sys.path.insert(0,str(HERE.parent))
s=importlib.util.spec_from_file_location('controller_under_test',HERE.parent/'workflow_controller.py');m=importlib.util.module_from_spec(s);s.loader.exec_module(m)
def make(directory):
    w=m.Workflow.__new__(m.Workflow);w.out=directory;w.out.mkdir();(directory/'logs').mkdir();w.owned={}
    w.ledger=dict(status='PASS',charged_cpu_s=7200.,preparation_charged_cpu_s=0.,preparation_entries=[],entries=[])
    w.a=types.SimpleNamespace(package_root=directory);w.manifest={'files':{}};w.proposal={'old_source_protection':{}}
    return w
def main():
    t=time.process_time();cases=[]
    with tempfile.TemporaryDirectory(prefix='location_cleanup_') as tmp:
        w=make(Path(tmp)/'prep');original=m.save
        def broken(p,d):
            if Path(p).name=='active_preparation.json':raise RuntimeError('intentional pre-wait I/O failure')
            original(p,d)
        m.save=broken
        try:w.run_one('test_only',[sys.executable,'-c','import time;time.sleep(2)'],2,1,w.out/'unused.json')
        except RuntimeError:pass
        else:raise AssertionError('intentional preparation error was ignored')
        finally:m.save=original
        assert len(w.owned)==1;w.stop_and_account_children();assert not w.owned
        row=w.ledger['preparation_entries'][0];assert row['status']=='FAIL' and row['exit_code']!=0
        assert w.ledger['charged_cpu_s']==7200+row['cpu_s'] and w.ledger['preparation_charged_cpu_s']==row['cpu_s']
        cases.append(dict(case='preparation_exception_kills_owned_child_and_retains_cpu',status='PASS',cpu_s=row['cpu_s']))
        w=make(Path(tmp)/'final')
        def fake(*args):
            p=w.out/'report/finalization_receipt.json'
            code='from pathlib import Path;import json,sys;p=Path('+repr(str(p))+');p.parent.mkdir();p.write_text(json.dumps({"technical_verdict":"FAIL"}));sys.exit(2)'
            return [sys.executable,'-c',code]
        w.command=fake;assert w.finish()==2;assert not w.owned
        receipt=json.loads((w.out/'workflow_completion.json').read_text());assert receipt['status']=='FAIL' and receipt['report_exit']==2
        cases.append(dict(case='finalizer_nonzero_propagates',status='PASS',cpu_s=receipt['report_cpu_s']))
    data=dict(status='PASS',cases=cases,cpu_s=time.process_time()-t+sum(x['cpu_s'] for x in cases),new_worlds=0,new_observations=0)
    with Path(sys.argv[1]).open('x') as f:json.dump(data,f,indent=2)
    print(json.dumps(data))
if __name__=='__main__':main()
