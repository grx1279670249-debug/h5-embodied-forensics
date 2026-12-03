"""Admission using CPU quota and conservative address-space reservations."""
import math
import os
from pathlib import Path

GIB=1024**3
RESERVE=4*GIB

def resources():
    membership=Path('/proc/self/cgroup').read_text().strip()
    if membership!='0::/':
        raise RuntimeError('this launcher requires the verified cgroup-v2 namespace root; resolve nested limits before deployment')
    cpu=Path('/sys/fs/cgroup/cpu.max').read_text().split()
    quota=len(os.sched_getaffinity(0)) if cpu[0]=='max' else int(cpu[0])/int(cpu[1])
    raw=Path('/sys/fs/cgroup/memory.max').read_text().strip()
    host=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemTotal:')))*1024
    cap=host if raw=='max' else min(host,int(raw))
    return dict(cpu_quota=quota,affinity_cpus=len(os.sched_getaffinity(0)),
                cpu_slots=max(1,min(16,int(quota),len(os.sched_getaffinity(0)))),
                memory_cap_bytes=cap,memory_current_bytes=int(Path('/sys/fs/cgroup/memory.current').read_text()),
                memory_reserve_bytes=RESERVE,cgroup_path=membership)

def memory_limit_gib(peak_vmsize_kib,maximum):
    if not isinstance(peak_vmsize_kib,(int,float)) or peak_vmsize_kib<=0:
        raise ValueError('full resource probe must report VmPeak')
    requested=math.ceil((peak_vmsize_kib*1024*1.2+256*1024**2)/(GIB/2))/2
    if requested>maximum:
        raise ValueError('required VmPeak safety margin exceeds the permitted address-space ceiling')
    limit=max(1.0,requested)
    if peak_vmsize_kib*1024>=limit*GIB:
        raise ValueError('probe already reaches the proposed address-space envelope')
    return limit

def can_admit(memory_gib,running,snapshot=None):
    r=resources() if snapshot is None else snapshot
    if len(running)>=r['cpu_slots']:return False
    future=0
    for pid,v in running.items():
        ceiling=int(v['memory_gib']*GIB)
        try:
            lines=Path('/proc',str(pid),'status').read_text().splitlines()
            rss=int(next(x.split()[1] for x in lines if x.startswith('VmRSS:')))*1024
        except (OSError,StopIteration,ValueError):rss=0
        future+=max(0,ceiling-rss)
    return r['memory_current_bytes']+future+int(memory_gib*GIB)+r['memory_reserve_bytes']<=r['memory_cap_bytes']
