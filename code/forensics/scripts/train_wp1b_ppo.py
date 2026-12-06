"""Develop and train the WP1b masked PPO policies on disjoint registered seeds."""
import argparse
from contextlib import contextmanager
import fcntl
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
from time import monotonic, time

import numpy as np

from forensics.policies.wp1b_ppo import (FEATURE_SCHEMA, PARAMETERS, Optimizer, act, advantages,
                                         initial_parameters, update)


ROOT = Path(__file__).resolve().parents[3]
DEV_FIRST = 202612300000
TRAIN_FIRST = 202612400000
STREAM_WIDTH = 100_000_000
BUDGET = 5_000_000
SOURCES = ("agent", "generator")
RATES = (.0003, .001)
BASE = dict(width=32, clip_ratio=.2, gamma=1., gae_lambda=.95, entropy_coef=.01,
            value_coef=.5, max_grad_norm=.5, epochs=4, minibatch=64, rollout_steps=512)
FIELDS = ("local","shared","valid","action","logp","adv","target")
FACTORY = None
ACCESS = None


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def atomic_json(path, value):
    tmp = path.with_name(path.name+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n")
    os.replace(tmp,path)


def atomic_npz(path, values):
    tmp = path.with_name(path.name+".tmp")
    with tmp.open("wb") as f:
        np.savez(f,**values)
    os.replace(tmp,path)


@contextmanager
def exclusive(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory/"job.lock").open("a") as f:
        fcntl.flock(f,fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def stream(source, index):
    if source not in SOURCES or index not in range(5):
        raise ValueError("invalid policy source/seed")
    return TRAIN_FIRST+(SOURCES.index(source)*5+index)*STREAM_WIDTH


class ConfigAccess:
    """Retain paths of actual config opens and refuse world-side/private inputs in main PPO."""
    def __init__(self,source):
        self.source=source
        self.paths=set()

    def hook(self,event,args):
        if event != "open" or not isinstance(args[0],(str,bytes)):
            return
        path=os.fsdecode(args[0])
        if not path.lower().endswith((".json",".json.gz",".jsonl",".npz")):
            return
        path=Path(os.path.abspath(path))
        if not path.is_relative_to(ROOT):
            return
        rel=path.relative_to(ROOT)
        if self.source=="agent" and ("private" in rel.parts or (
                "configs" in rel.parts and ("world" in rel.name.lower() or "worlds" in rel.parts))):
            raise PermissionError(f"main PPO attempted to read generator-only input {rel}")
        mode=args[1]
        if isinstance(mode,str) and mode.startswith("r") and path.suffix==".json" and (
                "configs" in rel.parts or "inputs" in rel.parts or rel.name=="protocol.json"):
            self.paths.add(str(rel))

    def receipt(self):
        return {p:sha(ROOT/p) for p in sorted(self.paths)}


def init_factory(source):
    global FACTORY,ACCESS
    ACCESS=ConfigAccess(source)
    sys.addaudithook(ACCESS.hook)
    from forensics.sim.wp1b_episode import EpisodeFactory
    FACTORY=EpisodeFactory(source)


def cursor(seed):
    return dict(next_candidate=0, live_seed=None, actions=[], rng=np.random.default_rng(seed).bit_generator.state)


def stack(records, next_value, cfg):
    x,g,mask,action,lp,reward,terminal,value=zip(*records)
    adv,target=advantages(reward,np.asarray(value,dtype="float32"),terminal,next_value,cfg["gae_lambda"])
    return dict(local=np.asarray(x,dtype="float32"),shared=np.asarray(g,dtype="float32"),
                valid=np.asarray(mask,dtype=bool),action=np.asarray(action,dtype="int64"),
                logp=np.asarray(lp,dtype="float32"),adv=adv,target=target)


def join(batches):
    return {k:np.concatenate([b[k] for b in batches]) for k in FIELDS}


def transition(episode,params,rng):
    x,g,mask=episode.features()
    chosen,lp,value=act(params,(x,g,mask),rng)
    # Environments may retain mutable arrays for their next state.
    observation=(x.copy(),g.copy(),mask.copy())
    reward,terminal=episode.step_train(chosen)
    return (*observation,chosen,lp,float(reward),bool(terminal),value)


def collect(task):
    params,cfg,start,actors,slot,steps,state=task
    rng=np.random.default_rng()
    rng.bit_generator.state=state["rng"]
    records=[]
    episode=None
    if state["live_seed"] is not None:
        episode=FACTORY.training_episode(state["live_seed"])
        if episode is None:
            raise ValueError("checkpoint no longer produces a reachable positive world")
        for action in state["actions"]:
            _,done=episode.step_train(action)
            if done:
                raise ValueError("checkpoint has actions beyond terminal")
    finished=missed=attempts=0
    for _ in range(steps):
        while episode is None:
            ordinal=slot+actors*state["next_candidate"]
            if ordinal>=STREAM_WIDTH:
                raise ValueError("training stream exhausted")
            seed=start+ordinal
            episode=FACTORY.training_episode(seed)
            attempts+=1
            state["next_candidate"]+=1
            if episode is not None:
                state.update(live_seed=seed,actions=[])
        row=transition(episode,params,rng)
        records.append(row)
        state["actions"].append(row[3])
        if row[6]:
            finished+=1
            missed+=int(row[5] == -2.)
            episode=None
            state.update(live_seed=None,actions=[])
    next_v=act(params,episode.features())[2] if episode is not None else 0.
    state["rng"]=rng.bit_generator.state
    return stack(records,next_v,cfg),state,finished,missed,attempts,ACCESS.receipt()


def dev_episode(task):
    params,seed,cfg,fit=task
    episode=FACTORY.training_episode(seed)
    if episode is None:
        return None, tuple(ACCESS.paths)
    rng=np.random.default_rng(np.random.SeedSequence([seed,813])) if fit else None
    transitions=[]
    for _ in range(12):
        row=transition(episode,params,rng)
        transitions.append(row)
        if row[6]:
            break
    else:
        raise ArithmeticError("training environment exceeded budget")
    s1=-sum(row[5] for row in transitions)
    if s1 != (13 if transitions[-1][5]==-2. else len(transitions)):
        raise ArithmeticError("episode return differs from negative S1")
    return (stack(transitions,0.,cfg) if fit else int(s1)), tuple(ACCESS.paths)


def discover(pool, cfg):
    seed=82571
    params=initial_parameters(seed,cfg["width"])
    opt=Optimizer(params)
    shuffler=np.random.default_rng(seed)
    fit_worlds=fit_steps=0
    def eligible(jobs):
        values=[]
        for sample,paths in pool.map(dev_episode,jobs,chunksize=2):
            ACCESS.paths.update(paths)
            if sample is not None:
                values.append(sample)
        return values
    for begin in range(0,1000,64):
        jobs=[(params,DEV_FIRST+i,cfg,True) for i in range(begin,min(begin+64,1000))]
        batches=eligible(jobs)
        fit_worlds += len(batches)
        if batches:
            sample=join(batches)
            fit_steps+=len(sample["action"])
            update(params,opt,sample,cfg,shuffler)
    jobs=[(params,DEV_FIRST+i,cfg,False) for i in range(1000,2000)]
    ranks=eligible(jobs)
    if not ranks or not fit_worlds:
        raise RuntimeError("empty positive development split")
    return dict(learning_rate=cfg["learning_rate"],fit_eligible=fit_worlds,fit_transitions=fit_steps,
                validation_eligible=len(ranks),validation_sum_s1=sum(ranks),validation_mean_s1=sum(ranks)/len(ranks),
                validation_histogram=np.bincount(ranks,minlength=14)[1:].tolist())


def develop(args):
    out=args.output
    with exclusive(out):
        if (out/"selection.json").exists():
            raise FileExistsError("development decision already sealed")
        init_factory("agent")
        runtime=monotonic()
        results=[]
        with mp.get_context("fork").Pool(args.workers) as pool:
            for lr in RATES:
                record=discover(pool,dict(BASE,learning_rate=lr))
                results.append(record)
                atomic_json(out/"development_status.json",dict(completed_candidates=len(results),total=len(RATES)))
        if len({r["validation_eligible"] for r in results}) != 1:
            raise ArithmeticError("development candidate populations disagree")
        selected=min(results,key=lambda r:(r["validation_mean_s1"],r["learning_rate"]))
        selection=dict(schema="wp1b.ppo-selection.v1",feature_schema=FEATURE_SCHEMA,
                       tuning="Paired deterministic S1 on held development split, tie -> smaller learning rate",
                       raw_development_worlds=2000, fit_first=DEV_FIRST,fit_raw=1000, validation_first=DEV_FIRST+1000,
                       validation_raw=1000,source="agent",eligible="reachable positive only",
                       pilot_optimizer_and_model_seed=82571,candidates=results,
                       selected=dict(BASE,learning_rate=selected["learning_rate"]),
                       training_step_budget_each=BUDGET,stream_width=STREAM_WIDTH,
                       training_first={s:[stream(s,i) for i in range(5)] for s in SOURCES},
                       model_seed_rule="optimizer permutation/RNG and initialization = 91000 + 100*source_index + seed_index",
                       library={"implementation":"NumPy masked clipped PPO with Adam",
                                "numpy":np.__version__,"python":platform.python_version()},
                       main_configuration_access=ACCESS.receipt(),duration_s=monotonic()-runtime)
        atomic_json(out/"selection.json",selection)
        print(json.dumps(dict(development_complete=True,selected_learning_rate=selected["learning_rate"],
                              selection_sha256=sha(out/"selection.json"))),flush=True)


def save_progress(path,params,opt,meta):
    arrays=dict(params,schema=np.asarray(FEATURE_SCHEMA),metadata=np.asarray(json.dumps(meta,allow_nan=False)))
    arrays.update({"m_"+k:v for k,v in opt.m.items()})
    arrays.update({"v_"+k:v for k,v in opt.v.items()})
    arrays["adam_t"]=np.array(opt.t)
    atomic_npz(path,arrays)


def restore(path,registration):
    with np.load(path,allow_pickle=False) as state:
        meta=json.loads(str(state["metadata"]))
        if meta["registration"]!=registration or str(state["schema"])!=FEATURE_SCHEMA:
            raise ValueError("checkpoint registration mismatch")
        params={k:state[k] for k in PARAMETERS}
        opt=Optimizer(params)
        opt.t=int(state["adam_t"])
        opt.m={k:state["m_"+k] for k in params}
        opt.v={k:state["v_"+k] for k in params}
    return params,opt,meta


def train(args):
    if sha(args.selection)!=args.selection_sha256 or sha(args.protocol)!=args.protocol_sha256:
        raise ValueError("selection or protocol digest mismatch")
    frozen=json.loads(args.protocol.read_text())
    if args.selection_sha256 not in json.dumps(frozen):
        raise ValueError("protocol must bind development selection digest")
    selection=json.loads(args.selection.read_text())
    if selection["training_step_budget_each"]!=BUDGET or selection["feature_schema"]!=FEATURE_SCHEMA:
        raise ValueError("unregistered training budget or feature schema")
    cfg=selection["selected"]
    start=stream(args.source,args.seed_index)
    if selection["training_first"][args.source][args.seed_index]!=start:
        raise ValueError("seed stream mismatch")
    registration=dict(source=args.source,seed_index=args.seed_index,first_world_candidate=start,
                      workers=args.workers,protocol_sha256=args.protocol_sha256,selection_sha256=args.selection_sha256,
                      budget=BUDGET,features=FEATURE_SCHEMA)
    out=args.output
    with exclusive(out):
        if (out/"receipt.json").exists():
            receipt=json.loads((out/"receipt.json").read_text())
            if (receipt["registration"]!=registration or sha(out/"final.npz")!=receipt["checkpoint_sha256"]
                    or receipt["transitions"]!=BUDGET):
                raise ValueError("completed seed registration mismatch")
            print("completed seed checkpoint verified",flush=True)
            return
        init_factory(args.source)
        model_seed=91000+100*SOURCES.index(args.source)+args.seed_index
        shuffler=np.random.default_rng(model_seed)
        progress=out/"progress.npz"
        if progress.exists():
            params,opt,meta=restore(progress,registration)
            shuffler.bit_generator.state=meta["shuffle_rng"]
        else:
            params=initial_parameters(model_seed,cfg["width"])
            opt=Optimizer(params)
            meta=dict(registration=registration,steps=0,updates=0,episodes=0,misses=0,attempts=0,
                      cursors=[cursor(model_seed*100+i) for i in range(args.workers)],
                      configuration_access=ACCESS.receipt())
        initial=meta["steps"]
        start_t=monotonic()
        atomic_json(out/"status.json",dict(stage="training",steps=initial,start_epoch=time(),**registration))
        pool=mp.get_context("fork").Pool(args.workers) if args.workers>1 else None
        try:
            while meta["steps"]<BUDGET:
                size=min(cfg["rollout_steps"],BUDGET-meta["steps"])
                jobs=[(params,cfg,start,args.workers,i,size//args.workers+int(i<size%args.workers),c)
                      for i,c in enumerate(meta["cursors"]) if size//args.workers+int(i<size%args.workers)>0]
                results=list(map(collect,jobs)) if pool is None else pool.map(collect,jobs,chunksize=1)
                batch=join([r[0] for r in results])
                if len(batch["action"])!=size:
                    raise ValueError("collected transition count differs from quota")
                loss=update(params,opt,batch,cfg,shuffler)
                for i,(_,state,episodes,misses,attempts,reads) in enumerate(results):
                    meta["cursors"][i]=state
                    meta["episodes"]+=episodes
                    meta["misses"]+=misses
                    meta["attempts"]+=attempts
                    meta["configuration_access"].update(reads)
                meta["steps"]+=size
                meta["updates"]+=1
                meta["shuffle_rng"]=shuffler.bit_generator.state
                save_progress(progress,params,opt,meta)
                speed=(meta["steps"]-initial)/max(.001,monotonic()-start_t)
                status=dict(stage="training",steps=meta["steps"],budget=BUDGET,updates=meta["updates"],
                            complete_episodes=meta["episodes"],budget_misses=meta["misses"],ppo_loss=loss,
                            transitions_per_s=speed,eta_s=(BUDGET-meta["steps"])/speed,epoch=time(),
                            source=args.source,seed_index=args.seed_index)
                atomic_json(out/"status.json",status)
                with (out/"metrics.jsonl").open("a") as f:
                    f.write(json.dumps(status,allow_nan=False)+"\n")
        finally:
            if pool is not None:
                pool.close()
                pool.join()
        atomic_npz(out/"final.npz",dict(params,schema=np.asarray(FEATURE_SCHEMA)))
        receipt=dict(registration=registration,transitions=meta["steps"],updates=meta["updates"],
                     complete_episodes=meta["episodes"],candidate_attempts=meta["attempts"],
                     checkpoint_sha256=sha(out/"final.npz"),progress_sha256=sha(progress),
                     configuration_access=meta["configuration_access"],numpy=np.__version__)
        atomic_json(out/"receipt.json",receipt)
        atomic_json(out/"status.json",dict(stage="complete",steps=BUDGET,budget=BUDGET,epoch=time(),
                                           checkpoint_sha256=receipt["checkpoint_sha256"]))
        print(json.dumps(receipt),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    dev=modes.add_parser("develop")
    official=modes.add_parser("train")
    for command in (dev,official):
        command.add_argument("--output",type=Path,required=True)
        command.add_argument("--workers",type=int,default=1)
    official.add_argument("--selection",type=Path,required=True)
    official.add_argument("--selection-sha256",required=True)
    official.add_argument("--protocol",type=Path,required=True)
    official.add_argument("--protocol-sha256",required=True)
    official.add_argument("--source",choices=SOURCES,required=True)
    official.add_argument("--seed-index",type=int,choices=range(5),required=True)
    args=parser.parse_args()
    if args.workers <1 or args.workers>32:
        parser.error("workers must be in [1,32]")
    (develop if args.mode=="develop" else train)(args)


if __name__=="__main__":
    main()
