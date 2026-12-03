from pathlib import Path
import argparse,time
import mixed_runner as run
import review_delivery as review

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();args.output.mkdir(parents=True,exist_ok=False);started=time.process_time()
    run.assert_hashes(run.read(run.HERE/'旧冻结源码输入保护.json'))
    source=run.sources();manifest=dict(schema_version='h5.mixed_manifest.v1',sources=source,
        plan_sha256=run.file_hash(run.HERE/'experiment_plan.json'),worlds_generated=0)
    run.save(args.output/'manifest.json',manifest)
    g=run.MixedGeometry()
    if g.public_catalog()!=run.read(run.HERE/'public_prepared_v1/catalog.json'):raise RuntimeError('geometry/budget source changed')
    plan=run.read(run.HERE/'experiment_plan.json')
    run.mechanisms(g,args.output/'mechanisms')
    expected=review.expected_specs('mechanisms',plan,g)
    paths=sorted((args.output/'mechanisms').glob('*/result.json'))
    review.require({p.parent.name for p in paths}==set(expected),'fixed mechanism case set incomplete')
    checked=[review.review_result(p,g,expected[p.parent.name],'mechanisms') for p in paths]
    run.save(args.output/'mechanism_review.json',dict(status='PASS',episodes=checked))
    spec=dict(episode_id='full_budget_smoke',global_seed=2026110450,role='seen_development_resource_preflight',
              budget=plan['budget_contract']['review_room'])
    row=run.run_episode(g,spec,args.output/'smoke'/spec['episode_id'])
    check=review.review_result(args.output/'smoke'/spec['episode_id']/'result.json',g,
        review.expected_specs('smoke',plan,g)[spec['episode_id']],'smoke')
    baseline=run.HERE/'preflight_v2/smoke/full_budget_smoke/result.json'
    comparison=None
    if baseline.exists() and baseline.resolve()!=(args.output/'smoke'/spec['episode_id']/'result.json').resolve():
        old=run.read(baseline)
        comparison={name:row['artifacts'][name]['uncompressed_sha256']==old['artifacts'][name]['uncompressed_sha256'] for name in row['artifacts']}
        if not all(comparison.values()):raise RuntimeError('resource/retention revision changed scientific smoke records: '+repr(comparison))
    run.assert_hashes(source)
    run.save(args.output/'preflight.json',dict(status='PASS',mechanisms=len(checked),smoke=row,smoke_review=check,
        cpu_s=time.process_time()-started,main_worlds_sampled=0,source_hashes=source,previous_smoke_scientific_content_equal=comparison))
    print({'status':'PASS','cpu_s':time.process_time()-started,'smoke_actions':row['actions']},flush=True)
if __name__=='__main__':main()
