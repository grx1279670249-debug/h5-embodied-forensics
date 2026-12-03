import importlib.util,json,subprocess,sys
from pathlib import Path
import pytest

HERE=Path(__file__).resolve().parent

def load(name):
    path=HERE/(name+'.py');spec=importlib.util.spec_from_file_location('test_'+name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

def test_control_and_shard_allocations_cannot_double_spend_main():
    parent=load('run_bounded');shard=load('run_shard_bounded').module
    assert parent.GROUP_LIMITS['preparation']+parent.GROUP_LIMITS['review']+4*shard.TOTAL_CPU_S==parent.TOTAL_CPU_S==10800
    assert shard.GROUP_LIMITS=={'preparation':0,'main':2160,'review':0}
    with pytest.raises(SystemExit):
        parent.main(['--phase','main','--output-dir','unused','--ledger','unused','--cpu-limit-s','1','--',sys.executable,'-c','pass'])

def test_four_gib_worker_limit_is_installed_after_fork_without_expanding_parent(tmp_path):
    output=tmp_path/'check';ledger=tmp_path/'ledger.json'
    command=[sys.executable,'-B',str(HERE/'run_bounded.py'),'--phase','test','--output-dir',str(output),
        '--ledger',str(ledger),'--cpu-limit-s','5','--memory-limit-mib','4096','--',sys.executable,'-B','-c',
        'import json,resource; print(json.dumps(list(resource.getrlimit(resource.RLIMIT_AS))))']
    result=subprocess.run(command,text=True,capture_output=True,timeout=20)
    assert result.returncode==0,result.stderr+result.stdout
    assert json.loads((output/'worker.log').read_text())==[4*1024**3,4*1024**3]
    receipt=json.loads((output/'receipt.json').read_text())
    assert receipt['memory_address_space_limit_bytes']==4*1024**3 and receipt['effective_worker_cpu_limit_s']==5
    assert receipt['parent_address_space_limits']==[1024**3,1024**3]
    assert receipt['charged_cpu_s']==pytest.approx(receipt['worker_cpu_s']+30)

def test_supervisor_wrapper_child_chain_preserves_worker_headroom(tmp_path):
    output=tmp_path/'chain';ledger=tmp_path/'ledger.json'
    command=[sys.executable,'-B',str(HERE/'run_bounded.py'),'--phase','test','--output-dir',str(output),
        '--ledger',str(ledger),'--cpu-limit-s','5','--memory-limit-mib','4096','--',sys.executable,'-B','-c',
        'import json,resource; print(json.dumps(dict(cpu=resource.getrlimit(resource.RLIMIT_CPU),memory=resource.getrlimit(resource.RLIMIT_AS))))']
    code="""import json,resource,subprocess,sys
sys.path.insert(0,sys.argv[1])
from launch_batch import supervisor_soft_limits,lock_supervisor_limits
supervisor_soft_limits(child_cpu_limit_s=5,child_memory_mib=4096)
process=subprocess.Popen(json.loads(sys.argv[2]),stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True)
lock_supervisor_limits()
stdout,stderr=process.communicate(timeout=20)
assert process.returncode==0,stderr+stdout
print(json.dumps(dict(cpu=resource.getrlimit(resource.RLIMIT_CPU),memory=resource.getrlimit(resource.RLIMIT_AS))))
"""
    result=subprocess.run([sys.executable,'-B','-c',code,str(HERE),json.dumps(command)],capture_output=True,text=True,timeout=25)
    assert result.returncode==0,result.stderr+result.stdout
    assert json.loads(result.stdout)==dict(cpu=[20,20],memory=[1024**3,1024**3])
    assert json.loads((output/'worker.log').read_text())==dict(cpu=[5,5],memory=[4*1024**3,4*1024**3])
