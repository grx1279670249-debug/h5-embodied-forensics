#!/usr/bin/env python3
"""Public executed-trajectory cost audit. Never opens private/scoring files.

Every accepted request keeps its original chronological position. No alternative
trajectory cost or scientific outcome is manufactured by reordering observations.
"""
from pathlib import Path
from collections import Counter,defaultdict
import argparse,gzip,hashlib,json,math,resource,time

CATEGORIES=('initial_action','same_task','opposite_rails_same_zone','other_task_same_zone','cross_zone')
LABELS={'initial_action':'首动作','same_task':'同task','opposite_rails_same_zone':'同区左右护栏切换','other_task_same_zone':'同区其他task切换','cross_zone':'跨zone'}

def load(p):
    with (gzip.open(p,'rt',encoding='utf8') if str(p).endswith('.gz') else open(p,encoding='utf8')) as f:return json.load(f)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def execution_projection(text):
    """Project only execution from the frozen canonical delta serialization.

    The known root has schema_version, snapshot_delta, then step. We require
    unambiguous delimiters; any unfamiliar shape falls back to full JSON.
    Coverage is explicitly omitted, never treated as a negative observation.
    """
    prefix='{"schema_version":"h5.whole_bridge_step_delta.v1","snapshot_delta":'
    try:
        if not text.startswith(prefix) or text.count(',"step":')!=1:raise ValueError('noncanonical root')
        step_start=text.index(',"step":')+len(',"step":')
        begin=text.index('"execution":',step_start)+len('"execution":')
        end=text.index(',"observations":',begin)
        segment=text[begin:end]
        if not segment.startswith('{') or not segment.endswith('}'):raise ValueError('noncanonical execution boundary')
        marker='"frozen_coverage":'
        if segment.count(marker)!=1:raise ValueError('noncanonical coverage')
        a=segment.index(marker)+len(marker);b=segment.index('],"id":',a)+1
        if segment[a]!='[':raise ValueError('non-array coverage')
        record=json.loads(segment[:a]+'[]'+segment[b:])
    except (ValueError,KeyError):record=json.loads(text)['step']['execution']
    record.pop('frozen_coverage',None)
    return record
def mean(values):return math.fsum(values)/len(values) if values else None
def summary(values):return dict(n=len(values),mean=mean(values),minimum=min(values) if values else None,maximum=max(values) if values else None)
def near(a,b,label):
    if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-6):raise ValueError(label+f': {a} != {b}')
def rail_side(tid):
    return 'L' if tid=='inventory:RAIL_L' else 'R' if tid=='inventory:RAIL_R' else None
def segment_stats(total,cat):
    values={key:cat.get(key,0) for key in ('requests','movement_s','action_cost_s','distance_m')}
    return dict(values,movement_share_of_all=values['movement_s']/total['movement_s'] if total['movement_s'] else None,
        action_cost_share_of_all=values['action_cost_s']/total['action_cost_s'] if total['action_cost_s'] else None,
        average_movement_s_per_request=values['movement_s']/values['requests'] if values['requests'] else None)


def run(episodes,checkpoint_dir,resume=False):
    start_cpu=time.process_time();wall=time.monotonic();source_files=[];output=[]
    reused=[]
    cached=load(checkpoint_dir.parent/'checkpoint_manifest_v3.json')['files'] if resume else {}
    dirs=sorted(p for p in Path(episodes).iterdir() if p.is_dir());assert len(dirs)==36,'36 archived main episode directories required'
    def read_public(p):
        source_files.append(dict(path=str(p.relative_to(episodes)),sha256=sha(p)))
        return load(p)
    for directory in dirs:
        cp=checkpoint_dir/(directory.name+'.json')
        if cp.exists():
            assert resume and cp.name in cached and sha(cp)==cached[cp.name],'unbound or changed checkpoint'
            prior=load(cp);assert prior['status']=='PASS_PUBLIC_EXECUTION_DIAGNOSIS'
            for item in prior['source_files']:
                relative=Path(item['path']);assert not relative.is_absolute() and '..' not in relative.parts
                assert sha(Path(episodes)/relative)==item['sha256'],'cached public input changed'
            source_files.extend(prior['source_files']);output.append(prior['episode']);reused.append(directory.name)
            continue
        episode_cpu=time.process_time();manifest_begin=len(source_files)
        meta=read_public(directory/'episode_meta.json');start=read_public(directory/'start.json.gz')
        task=start['task'];snapshot=start['snapshot'];graph=task['nominal_graph'];nodes={n['id']:n['position_m'] for n in graph['nodes']}
        rate=task['execution_parameters']['time_multiplier']/task['execution_parameters']['speed_m_s']
        actual_position=snapshot['agent']['actual_position_m'];last_task=None;last_zone=None;last_visit=None
        total=Counter();parts={k:Counter() for k in CATEGORIES};visits={};stages=Counter();moves=[];arm=None
        for index in range(1,meta['steps']+1):
            delta_path=directory/'steps'/f'{index:04d}.delta.json.gz'
            compressed=delta_path.read_bytes()
            source_files.append(dict(path=str(delta_path.relative_to(episodes)),sha256=hashlib.sha256(compressed).hexdigest()))
            # Do not materialize or inspect observations/reports/snapshot_delta.
            execution=execution_projection(gzip.decompress(compressed).decode('utf8'))
            decision=read_public(directory/'steps'/f'{index:04d}.decision.json.gz')
            tid=decision['task_id'];zone=decision['zone_id'];visit=decision['visit_index'];side=rail_side(tid)
            assert decision['status']=='chosen' and execution['action_id']==decision['action_id'] and execution['task_id']==tid
            assert execution['step_index']==index
            if arm is None:arm=decision['arm']
            assert arm==decision['arm'] and arm in ('N-S','P-S','M-S')
            cost=math.fsum(execution['cost_s'].values());movement=execution['cost_s']['movement']
            near(cost,execution['elapsed_s'],'action phase sum')
            near(movement,execution['travelled_distance_m']*rate,'distance-based cost')
            walked=execution['traversed_nodes'];path=[]
            if walked:
                path=[nodes[n] for n in walked]
                near(math.dist(path[0],actual_position),0.,'path starts at actual preceding position')
                path_distance=math.fsum(math.dist(a,b) for a,b in zip(path,path[1:]))
                path_distance+=math.dist(path[-1],execution['actual_position_m'])
            else:path_distance=math.dist(actual_position,execution['actual_position_m'])
            near(path_distance,execution['travelled_distance_m'],'actual recorded path length')
            category=('initial_action' if last_task is None else 'cross_zone' if zone!=last_zone else
                'same_task' if tid==last_task else 'opposite_rails_same_zone' if side and rail_side(last_task) and side!=rail_side(last_task) else 'other_task_same_zone')
            values=dict(requests=1,movement_s=movement,action_cost_s=cost,distance_m=execution['travelled_distance_m'])
            total.update(values);parts[category].update(values);stages.update(execution['cost_s'])
            if execution.get('failure_reason'):total['failed_accepted_requests']+=1
            v=visits.setdefault(visit,dict(zone_id=zone,visit_index=visit,start_step=index,end_step=index,requests=0,
                movement_s=0.,action_cost_s=0.,first_incoming_movement_s=movement,task_sequence=[],side_sequence=[],within_visit_side_switches=0,
                within_visit_opposite_rail_movement_s=0.,side_requests={'L':0,'R':0}))
            assert v['zone_id']==zone;v['requests']+=1;v['end_step']=index;v['movement_s']+=movement;v['action_cost_s']+=cost;v['task_sequence'].append(tid)
            if side:
                if last_visit==visit and rail_side(last_task) and side!=rail_side(last_task):
                    v['within_visit_side_switches']+=1;v['within_visit_opposite_rail_movement_s']+=movement
                v['side_sequence'].append(side);v['side_requests'][side]+=1
            if zone==last_zone and last_visit is not None and visit!=last_visit:total['same_zone_new_visit_actions']+=1
            moves.append(dict(step=index,category=category,from_task=last_task,to_task=tid,from_zone=last_zone,to_zone=zone,
                same_visit=visit==last_visit,movement_s=movement,action_cost_s=cost,distance_m=execution['travelled_distance_m']))
            actual_position=execution['actual_position_m'];last_task=tid;last_zone=zone;last_visit=visit
        near(total['movement_s'],math.fsum(p['movement_s'] for p in parts.values()),'partitioned movement')
        near(total['action_cost_s'],math.fsum(stages.values()),'all stage costs')
        assert all(v['requests']<=8 for v in visits.values())
        rails=[v for v in visits.values() if v['zone_id'].startswith('rail_span:')]
        for v in rails:
            assert len(v['side_sequence'])==v['requests'];v['pattern']=''.join(v['side_sequence'])
        output.append(dict(episode_id=meta['episode_id'],arm=arm,totals=dict(total),stage_costs=dict(stages),
            movement_partition={k:segment_stats(total,parts[k]) for k in CATEGORIES},
            visits=list(visits.values()),rail_visit_patterns=dict(Counter(v['pattern'] for v in rails)),
            highest_movement_examples=sorted(moves,key=lambda r:(-r['movement_s'],r['step']))[:5]))
        checkpoint=dict(status='PASS_PUBLIC_EXECUTION_DIAGNOSIS',episode=output[-1],source_files=source_files[manifest_begin:],cpu_s=time.process_time()-episode_cpu)
        (checkpoint_dir/(directory.name+'.json')).write_text(json.dumps(checkpoint,ensure_ascii=False,indent=2)+'\n')
        if time.process_time()-start_cpu>180:raise RuntimeError('diagnosis CPU reserve reached')
    all_total=sum((Counter(r['totals']) for r in output),Counter())
    all_parts={k:sum((Counter({f:r['movement_partition'][k].get(f,0) for f in ('requests','movement_s','action_cost_s','distance_m')}) for r in output),Counter()) for k in CATEGORIES}
    visits=[v for r in output for v in r['visits']];rails=[v for v in visits if v['zone_id'].startswith('rail_span:')]
    full=[v for v in rails if v['requests']==8];unbalanced=[v for v in full if v['side_requests']!={'L':4,'R':4}]
    any_over=[dict(episode_id=r['episode_id'],**v) for r in output for v in r['visits'] if v['zone_id'].startswith('rail_span:') and max(v['side_requests'].values())>4]
    groups={}
    for arm in ('N-S','P-S','M-S'):
        rs=[r for r in output if r['arm']==arm]
        groups[arm]=dict(episodes=len(rs),movement_partition={k:dict(total_movement_s=math.fsum(r['movement_partition'][k]['movement_s'] for r in rs),
            world_mean_movement_s=mean([r['movement_partition'][k]['movement_s'] for r in rs]),world_mean_share=mean([r['movement_partition'][k]['movement_share_of_all'] for r in rs])) for k in CATEGORIES})
    zone_groups=defaultdict(list)
    for v in visits:zone_groups[v['zone_id']].append(v)
    zone_stats={z:dict(accepted_visits=len(vs),requests=sum(v['requests'] for v in vs),total_movement_s=math.fsum(v['movement_s'] for v in vs),
        total_action_cost_s=math.fsum(v['action_cost_s'] for v in vs),visit_requests=summary([v['requests'] for v in vs]),
        visit_cost_s=summary([v['action_cost_s'] for v in vs]),cost_per_accepted_request_s=math.fsum(v['action_cost_s'] for v in vs)/sum(v['requests'] for v in vs)) for z,vs in sorted(zone_groups.items())}
    source_hash=hashlib.sha256(json.dumps(source_files,sort_keys=True,separators=(',',':')).encode()).hexdigest()
    result=dict(schema_version='public_trajectory_movement_diagnosis.v1',status='PASS',episodes=36,
        source_scope='prior accepted 36 development trajectories; public task/decision/execution only',
        forbidden_inputs_opened=[],allowed_files=['start.json.gz','episode_meta.json','steps/*.delta.json.gz','steps/*.decision.json.gz'],
        fields_used=['public task graph and motion rate','neutral episode id and step count','decision arm/zone_id/visit_index/task_id/action_id',
                     'execution task/action/index/actual position/traversed nodes/travelled distance/cost phases/acceptance failure'],
        parser='canonical public execution projection; snapshot_delta/observations/reports/frozen_coverage omitted; unfamiliar encoding falls back to full JSON projection',
        classification_precedence=list(CATEGORIES),classification_note='cross_zone uses consecutive accepted-action zone IDs; empty skipped regions are not physical movement; different visits in the same zone remain same-zone categories',
        totals=dict(all_total),movement_partition={k:segment_stats(all_total,v) for k,v in all_parts.items()},by_public_arm=groups,by_zone=zone_stats,
        rail_visits=dict(total=len(rails),full_eight_request_visits=len(full),full_eight_with_four_per_side=sum(v['side_requests']=={'L':4,'R':4} for v in full),
            unbalanced_full_eight_count=len(unbalanced),any_visit_side_above_four=len(any_over),side_cap_counterexamples=any_over,
            pattern_histogram=dict(Counter(v['pattern'] for v in rails)),full_visit_side_switches=summary([v['within_visit_side_switches'] for v in full]),
            all_within_visit_side_switches=sum(v['within_visit_side_switches'] for v in rails),
            all_within_visit_opposite_rail_movement_s=math.fsum(v['within_visit_opposite_rail_movement_s'] for v in rails)),
        episodes_detail=output,source_manifest_sha256=source_hash,
        limitations=['descriptive public development-trajectory diagnosis, no damage-conditioned policy selection','event-attributed path costs are not isolated pure lateral-axis costs',
            'no scientific outcomes read, no existing observations reordered, no counterfactual savings computed','8 requests is not a time quota; no guarantee of revisit without budget and feasible actions'],
        resources=dict(cpu_s=time.process_time()-start_cpu,wall_s=time.monotonic()-wall,peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,cpu_limit_s=resource.getrlimit(resource.RLIMIT_CPU)[0],
            reused_complete_episode_checkpoints=reused,newly_processed_episodes=36-len(reused),prior_attempts_accounted_separately=True))
    return result,source_files


def report(d):
    rows=[]
    for k in CATEGORIES:
        v=d['movement_partition'][k];rows.append([LABELS[k],v['requests'],f"{v['movement_s']:.3f}",f"{100*v['movement_share_of_all']:.2f}%",f"{v['action_cost_s']:.3f}"])
    table=lambda head,rs:'\n'.join(['| '+' | '.join(head)+' |','|'+'|'.join(['---']*len(head))+'|']+['| '+' | '.join(map(str,r))+' |' for r in rs])
    r=d['rail_visits'];opp=d['movement_partition']['opposite_rails_same_zone']
    lines=['# 公共轨迹费用诊断',
        '**诊断PASS：仅使用已验收开发轨迹的公开任务、决策和实际执行费用，未读取private损伤、评分或评价真值来选择调度方案。**',
        f"覆盖36条轨迹、{d['totals']['requests']}个环境接受请求。按原顺序核对路径长度、距离费用换算、动作分项费用与互斥分解，未重排观测或计算新策略效果。总实际移动为{d['totals']['movement_s']:.3f}模拟秒，占全部费用{100*d['totals']['movement_s']/d['totals']['action_cost_s']:.2f}%。",
        '## 1 互斥移动分解',table(['相邻接受动作关系','请求数','实际移动/s','占总移动','相关动作全费用/s'],rows),
        '跨zone优先分类；同一zone的新visit不会虚构跨区运动。表中移动是发生在该类动作上的完整执行路径费用，不是单独的横向或纵向分量，也不能被当作可全部消除的浪费。',
        '## 2 护栏访问的实际分配',
        f"护栏共{r['total']}个有实际请求的visit，其中{r['full_eight_request_visits']}个满8请求；{r['full_eight_with_four_per_side']}个满额访问恰为L4/R4，另{r['unbalanced_full_eight_count']}个不平衡。存在单侧超过4请求的visit数：{r['any_visit_side_above_four']}。",
        f"护栏visit内部实际左右切换共{r['all_within_visit_side_switches']}次，对应完整移动费用{r['all_within_visit_opposite_rail_movement_s']:.3f}模拟秒；满8请求访问的内部切换次数均值为{r['full_visit_side_switches']['mean']:.3f}。",
        table(['原始左右顺序','visit数量'],sorted(r['pattern_histogram'].items())),
        '## 3 区域访问费用',
        table(['区域','有请求visit数','总请求','每访费用均值/s','每访费用最小/s','每访费用最大/s','每请求费用均值/s'],
            [[z,v['accepted_visits'],v['requests'],f"{v['visit_cost_s']['mean']:.3f}",f"{v['visit_cost_s']['minimum']:.3f}",f"{v['visit_cost_s']['maximum']:.3f}",f"{v['cost_per_accepted_request_s']:.3f}"] for z,v in d['by_zone'].items()]),
        '每访费用含进入该区域第一动作的移动费用；它不是区域内纯驻留时间。相同8请求配额不保证相同耗时或相同任务价值。',
        '## 4 对最小共同改动的判断',
        f"同区左右护栏切换占总移动的{100*opp['movement_share_of_all']:.2f}%，且实际访问呈高频交替，支持将护栏同侧小块执行作为优先的最小公开调度诊断对象。此判断只根据移动和请求结构，不依赖损伤分布或检测成绩。",
        ('本批满额访问均已有每侧4请求的分配，但旧实现只有区域8请求硬上限，数据中未出现单侧超额不能证明该情况永不发生。' if r['any_visit_side_above_four']==0 else
         '本批已存在单侧超过4请求的访问，因此不应新增每侧4硬配额并把它描述为纯顺序修改。'),
        '建议4只作换侧偏好阈值：按同一visit内已接受的rail task计算真实连续run，未满4时偏好原侧、满4优先另一侧；偏好侧没有可执行动作则尝试另一侧。若另一侧不可用而原侧继续执行，真实run可以5到8，不因尝试但未执行换侧而清零。区域总上限仍为8。这里记录的是已接受任务，不假称机器人实际位姿已到某侧；事实pose和last_task_id不变。',
        '一个理想的双侧均有动作、完整8请求访问，交替序列有7次内部左右切换，4+4块序列有1次；这只是序列结构对比，不是费用节省或科学收益估计。改变顺序会改变后续位置、报价、候选、采集与复核状态，因此不能重排这批已有观测冒充新结果。',
        '建议只冻结护栏visit内批处理，起始侧沿用原区域持久pointer、不加最近侧启发；保留region≤8、station选择、公开评分、搜索/复核状态及实际费用语义。比较仍需在相同世界、预算、观察与N/P/M先验下真实独立执行新旧调度。诊断不证明这种改动已经有效，也不选择最有利的损伤子集或参数。',
        '## 5 可复现性和范围',
        '脚本diagnose_public_movement.py默认指向已验收36回合的公开归档；可用--episodes和--output指定路径。公共输入SHA清单单列；所有private.json、scores.json及analysis结果未被打开。原始文件不改写。',
        f"本次完成段CPU {d['resources']['cpu_s']:.3f}秒，复用{len(d['resources'].get('reused_complete_episode_checkpoints',[]))}个已验证回合checkpoint。此前失败和中断另记，不能把完成段CPU当全部耗时；合计见diagnosis_retry_v4_receipt.json。诊断与政策实现共用重新分配后的500秒总界，失败保守计费不清零。这是当前开发数据的探索性费用诊断，不是独立测试集结论。"]
    return '\n\n'.join(lines)+'\n'


def main():
    here=Path(__file__).resolve();root=here.parents[3]
    ap=argparse.ArgumentParser();ap.add_argument('--episodes',type=Path,default=root/'M3_交付记录/2026-11-14_合成损伤与位置先验归因/结果验收_2026-11-14/recovered/workflow_v1/episodes')
    ap.add_argument('--output',type=Path,default=here.parent);ap.add_argument('--resume',action='store_true');args=ap.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    for name in ['公共轨迹费用诊断.json','公共轨迹费用诊断.md','public_input_manifest.json']:
        if (args.output/name).exists():raise FileExistsError(args.output/name)
    soft,hard=resource.getrlimit(resource.RLIMIT_CPU)
    limit=min([200]+[v for v in (soft,hard) if v!=resource.RLIM_INFINITY])
    resource.setrlimit(resource.RLIMIT_CPU,(limit,hard))
    checkpoints=args.output/'episode_checkpoints_v3';checkpoints.mkdir(exist_ok=args.resume)
    d,files=run(args.episodes,checkpoints,args.resume)
    (args.output/'公共轨迹费用诊断.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
    (args.output/'公共轨迹费用诊断.md').write_text(report(d))
    (args.output/'public_input_manifest.json').write_text(json.dumps(dict(files=files,manifest_sha256=d['source_manifest_sha256']),ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(dict(status=d['status'],cpu_s=d['resources']['cpu_s'],movement_partition=d['movement_partition'],
        rail_visits={k:v for k,v in d['rail_visits'].items() if k not in ['side_cap_counterexamples','pattern_histogram']}),ensure_ascii=False))


if __name__=='__main__':main()
