"""Export deterministic public opportunities; no world/report/inference calls."""
from pathlib import Path
from collections import Counter
import argparse
import datetime
import hashlib
import json
import math
import os
import resource
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
PYTHON = Path('/home/gu/大论文/第4章/比赛/project3/.venv/bin/python')
OVERLAY = ROOT/'M3_交付记录/2026-10-30_世界与智能体配置分离/test_dependency_overlay'
ARCHIVE = ROOT/'M3_交付记录/2026-10-30_共同决策接口与离线接入/offline_v1/catalog_full.json'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(name, obj):
    with (OUT/name).open('x', encoding='utf-8') as stream:
        json.dump(obj, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


def worker():
    sys.modules['readline'] = None
    from forensics.sim.h5_model_a_geometry import get_geometry
    from forensics.sim.h5_feedback_driver import build_public_catalog
    import numpy, scipy, mpmath

    forbidden = {'reset', 'step', 'observe', 'observe_cell', 'generate_world', 'infer'}
    prohibited_calls = []
    def profile(frame, event, arg):
        if event == 'call' and frame.f_globals.get('__name__', '').startswith('forensics.'):
            if frame.f_code.co_name in forbidden:
                prohibited_calls.append(frame.f_globals['__name__']+'.'+frame.f_code.co_name)
                raise RuntimeError('prohibited world/execution/inference call: '+prohibited_calls[-1])
    sys.setprofile(profile)
    started = time.process_time()
    geometry = get_geometry()
    catalog = build_public_catalog(geometry)
    archived = json.loads(ARCHIVE.read_text())
    assert catalog == archived, 'new public catalog differs from archived full 402 contract'
    assert len(geometry.patches) == 144 and len(geometry.actions) == 402
    quality_by_action = {}
    routes = {}
    status_counts = Counter()
    for aid in sorted(geometry.actions):
        rows = geometry.quality_rows(aid)
        assert len(rows) == 144 and {r['patch_id'] for r in rows} == set(geometry.patches)
        quality_by_action[aid] = rows
        status_counts.update(r['geometric_status'] for r in rows)
        nodes = geometry.route_nodes(geometry.start, aid)
        path = geometry.route(geometry.start, aid)
        costs = geometry.nominal_action_costs(aid, geometry.start)
        assert (nodes is None) == (path is None) == (costs is None)
        clear = None if path is None else geometry.route_is_publicly_clear(path)
        if costs is not None:
            assert clear and costs['total'] <= 600
        routes[aid] = dict(start_node=geometry.start,
            destination_node=geometry.actions[aid]['node_id'], reachable=nodes is not None,
            route_nodes=None if nodes is None else list(nodes),
            route_points_m=None if path is None else [list(p) for p in path.points],
            route_publicly_clear=clear, nominal_costs=costs,
            individually_affordable_at_600_s=costs is not None and costs['total'] <= 600)

    total_area = math.fsum(float(p['area_m2']) for p in geometry.patches.values())
    patches = {}
    for pid, patch in sorted(geometry.patches.items()):
        rows = [(aid, next(r for r in rs if r['patch_id'] == pid))
                for aid, rs in quality_by_action.items()]
        supported = [(aid,r['quality_proxy']) for aid,r in rows if r['model_scope_supported']]
        reachable = [(aid,q) for aid,q in supported if routes[aid]['reachable']]
        high = [(aid,q) for aid,q in reachable if q >= .8]
        seen_q = [r['quality_proxy'] for _,r in rows
                  if r['geometric_status']=='observed' and r['quality_proxy'] is not None]
        patches[pid] = dict(area_m2=float(patch['area_m2']),
            area_fraction=float(patch['area_m2'])/total_area,
            patch_public_metadata=patch,
            any_nominal_q_gt_030=bool(supported),
            any_reachable_q_gt_030=bool(reachable),
            max_nominal_q=max(seen_q) if seen_q else None,
            max_reachable_supported_q=max((q for _,q in reachable), default=None),
            any_reachable_q_ge_080=bool(high),
            supported_action_count=len(supported), reachable_supported_action_count=len(reachable),
            high_q_action_count=len(high),
            supported_action_ids=[a for a,_ in supported], high_q_action_ids=[a for a,_ in high],
            min_start_nominal_cost_s=min((routes[a]['nominal_costs']['total'] for a,_ in reachable), default=None),
            min_start_high_q_nominal_cost_s=min((routes[a]['nominal_costs']['total'] for a,_ in high), default=None))
    sys.setprofile(None)
    assert not prohibited_calls
    save('geometry_catalog.json', catalog)
    save('action_start_routes.json', routes)
    save('quality_by_action.json', quality_by_action)
    save('patch_opportunities.json', patches)
    science_sources = {}
    for name, module in sorted(sys.modules.items()):
        if name.startswith('forensics.') and getattr(module, '__file__', None):
            path = Path(module.__file__)
            if path.is_file() and path.suffix == '.py' and ROOT in path.parents:
                science_sources[str(path.relative_to(ROOT))] = sha(path)
    save('source_hashes.json', science_sources)
    unsupported = [p for p,v in patches.items() if not v['any_reachable_q_gt_030']]
    high_missing = [p for p,v in patches.items() if not v['any_reachable_q_ge_080']]
    result = dict(status='PASS', scope='public geometry only; no world, private truth, observation or inference',
        schema_version='h5.public_geometry_funnel.v1', geometry_revision=geometry.geometry.config.geometry_revision,
        start_node=geometry.start, start_position_m=list(geometry.nodes[geometry.start]),
        actions=402, patches=144, matrix_rows=402*144, total_area_m2=total_area,
        all_actions_start_reachable=all(r['reachable'] for r in routes.values()),
        all_actions_start_individually_affordable_600_s=all(r['individually_affordable_at_600_s'] for r in routes.values()),
        supported_patches=sum(v['any_reachable_q_gt_030'] for v in patches.values()),
        high_quality_opportunity_patches=sum(v['any_reachable_q_ge_080'] for v in patches.values()),
        unsupported_patch_ids=unsupported, no_high_quality_opportunity_patch_ids=high_missing,
        supported_area_fraction=math.fsum(v['area_fraction'] for v in patches.values() if v['any_reachable_q_gt_030']),
        geometric_status_counts=dict(status_counts),
        catalog_equal_to_archive=True, catalog_sha256=catalog['catalog_sha256'],
        archive_path=str(ARCHIVE.relative_to(ROOT)), archive_file_sha256=sha(ARCHIVE),
        prohibited_calls=prohibited_calls, computation_cpu_s=time.process_time()-started,
        initial_route_cost_range_s=[min(v['nominal_costs']['total'] for v in routes.values()),max(v['nominal_costs']['total'] for v in routes.values())],
        caveats=['Opportunity is not acquired evidence or detection probability.',
                 'Individually affordable from start does not establish all can be visited in eight requests.',
                 'Uses public obstacles only; not an oracle route or hidden-world audit.',
                 'q >= .8 is a geometric reference threshold, not hidden E or qualification R.'])
    save('summary.json', result)
    save('environment.json', dict(python=sys.version, executable=sys.executable,
        versions={m.__name__:m.__version__ for m in (numpy,scipy,mpmath)},
        overlay=str(OVERLAY), threads=1, no_network=True))
    print(json.dumps(result, ensure_ascii=False))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.worker:
        worker()
        return
    env = dict(os.environ, PYTHONPATH=str(ROOT/'code')+':'+str(OVERLAY),
        PYTHONDONTWRITEBYTECODE='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1', NUMEXPR_NUM_THREADS='1')
    def limits():
        resource.setrlimit(resource.RLIMIT_CPU,(180,180))
        resource.setrlimit(resource.RLIMIT_AS,(4*1024**3,4*1024**3))
    command = [str(PYTHON),'-B',str(Path(__file__).resolve()),'--worker']
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    wall = time.monotonic()
    with (OUT/'build.log').open('xb') as log:
        child = subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,
            stdout=log,stderr=subprocess.STDOUT,preexec_fn=limits)
        _, status, usage = os.wait4(child.pid,0)
        child.returncode = os.waitstatus_to_exitcode(status)
    save('receipt.json',dict(started_at=started,exit_code=child.returncode,
        cpu_s=usage.ru_utime+usage.ru_stime,wall_s=time.monotonic()-wall,
        peak_rss_kib=usage.ru_maxrss,cpu_hard_limit_s=180,memory_limit_bytes=4*1024**3,
        command=command,script_sha256=sha(Path(__file__)),
        output_sha256={p.name:sha(p) for p in sorted(OUT.glob('*.json'))},
        no_remote_or_network=True))
    print((OUT/'build.log').read_text()[-7000:])
    raise SystemExit(child.returncode)


if __name__ == '__main__':
    main()
