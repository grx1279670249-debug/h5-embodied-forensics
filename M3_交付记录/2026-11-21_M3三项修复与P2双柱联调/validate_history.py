"""Blinded legacy import, posterior equivalence, private identities, and offline System Two fixture."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import random

from forensics.evidence.h5_public_history import read_legacy_pair, validate_paired_history
from forensics.evidence.task_contract import freeze_bundle, validate_bundle
from forensics.inference.h5_surface_evidence import SurfaceChannel, SurfaceEvidence, SurfaceReport
from forensics.inference.h5_view_evidence import B_MASK, EXPOSED
from forensics.policies.h5_view_allocation import as_recipe
from forensics.sim.h5_surface_world import make_surface_world, state_identity, content_digest
from study import COLS, PID, PREV, REL, SINGLE, TASK, bind, configuration, load, pretask_path, require, rows, write


def evaluator_digest(value):
    raw = json.dumps(value, separators=(",", ":"), ensure_ascii=False, sort_keys=True, allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def worlds():
    results = []
    for row in load(PREV/"prepared/receipt.json")["receipts"]:
        base = load(PREV/"prepared/private"/(row["world"]+".json.gz"))
        require(evaluator_digest(base["cells"]) == row["truth_sha"] == base["truth_digest"], "legacy cell signature")
        versions = {}
        for name, pair in REL.items():
            world = make_surface_world(base, COLS, pair)
            prov = world["surface_provenance"]
            cell_sha = evaluator_digest(world["cells"])
            bits = {k: v[0] for k,v in world["cells"].items()}
            want = evaluator_digest([prov, base["source_episode"], base["environment_seed"],
                                     world["surface_world_version"], sorted(COLS), cell_sha])
            require(cell_sha == world["truth_digest"] and want == state_identity(world) == world["private_state_id"],
                    "recompute derived state identity")
            require(evaluator_digest(bits) == prov["buckling_sha256"] and
                    bits == {k: v[0] for k,v in base["cells"].items()}, "shared buckling")
            again = make_surface_world(base, list(reversed(COLS)), pair)
            require(again["private_state_id"] == want and again["cells"] == world["cells"], "reconstruction")
            versions[name] = world
        a,b = versions.values()
        changes = sum(a["cells"][k][1] != b["cells"][k][1] for k in a["cells"])
        require(changes and a["truth_digest"] != b["truth_digest"] and a["private_state_id"] != b["private_state_id"]
                and a["surface_provenance"]["pair_id"] == b["surface_provenance"]["pair_id"], "world pairing")
        results.append(dict(world=row["world"], changed_exposures=changes, base=base["truth_digest"],
                            paired_buckling=a["surface_provenance"]["buckling_sha256"],
                            pair_id=a["surface_provenance"]["pair_id"],
                            state_ids={k:v["private_state_id"] for k,v in versions.items()},
                            cell_digests={k:v["truth_digest"] for k,v in versions.items()}))
    require(len(results)==12 and len({r["pair_id"] for r in results})==12, "twelve independent archived identities")
    write("private/world_identities.json",results)
    return dict(base_worlds=len(results), derived_states=2*len(results),
                changed_exposures=[r["changed_exposures"] for r in results])


def paired():
    rec = {v: as_recipe(r["recipe"]) for v,r in load(SINGLE/"results/geometry.json")["views"].items()}
    configs = {k: configuration(k, [COLS[0]]) for k in REL}
    @lru_cache(None)
    def predict(assumed, history_key):
        history = validate_paired_history(json.loads(history_key))
        p = history["prior"]; pid = history["patch"]
        conf = configs[assumed]; channel = SurfaceChannel.from_protocol(conf)
        full = SurfaceEvidence({pid:p}, conf); coarse = channel.initial(p)
        trace = {"full": [[p, float(coarse[EXPOSED.astype(bool)].sum())]], "coarsened": [[p,float(coarse[EXPOSED.astype(bool)].sum())]]}
        for obs in history["observations"]:
            recipe=rec[obs["view"]]; report=SurfaceReport.from_wire(obs["report"])
            full.update(pid, obs["capture"], recipe, report)
            labels, law=channel.coarsened_law(recipe)
            coarse = coarse * law[labels.index(report.coarsen())]; coarse /= coarse.sum()
            for name,weights in (("full",full.weights(pid)),("coarsened",coarse)):
                trace[name].append([float(weights[B_MASK].sum()),float(weights[EXPOSED.astype(bool)].sum())])
        return trace
    original = list(rows(SINGLE/"results/public_pairs.csv.gz"))
    expected = {(r["sample"],r["stream"],r["view"],r["assumed_relation"],r["format"]):
                [float(r[f"p{var}{i}"]) for i in range(3) for var in ("B","E")]
                for r in rows(SINGLE/"results/predictions.csv.gz")}
    index = list(range(len(original))); random.Random(21112026).shuffle(index)
    streams = [r["stream"] for r in original]; random.Random(11212026).shuffle(streams)
    public = []; sidecar = []; max_diff=0.; scalar_count=0
    def project(r):
        return read_legacy_pair(r, archive_version="surface_exposure_study.v2",
                                component=COLS[0], patch=PID, prior=.5)
    def key(obj):
        return json.dumps(obj,ensure_ascii=False,sort_keys=True,separators=(",",":"))
    baseline = [key(project(r)) for r in original]
    for ordinal, i in enumerate(index):
        r = original[i]; history = project(r)
        # Replace the entire evaluator identity family, not just the readable group label.
        altered = dict(r, stream=streams[i], sample=f"relabel-{ordinal}", first_root="X", second_root="Y")
        blind = key(project(altered))
        require(baseline[i] == blind, "evaluation metadata changes the deployed history")
        for assumed in REL:
            observed = predict(assumed, baseline[i])
            require(observed == predict(assumed, blind), "permutation changed prediction")
            for fmt, trace in observed.items():
                ref=expected[(r["sample"],r["stream"],r["view"],assumed,fmt)]
                got=[x for pair in trace for x in pair]
                max_diff=max(max_diff,max(abs(a-b) for a,b in zip(got,ref,strict=True)))
                scalar_count+=len(ref)
        public.append(history)
        sidecar.append(dict(public_row=ordinal,sample=r["sample"],stream=r["stream"],view=r["view"],
                            public_sha256=content_digest(history)))
    require(len(original)==16384 and len(expected)==65536 and len(set(index))==16384 and max_diff<=1e-10, "pair batch regression")
    try:
        validate_paired_history(dict(public[0],stream="test"))
    except ValueError:
        pass
    else:
        raise ValueError("unlisted model input accepted")
    write("public/paired_histories.jsonl.gz", public, lines=True)
    write("private/pair_index.jsonl.gz", sidecar, lines=True)
    return dict(paired_branches=len(public), independent_specimens=len({r["sample"] for r in original}),
                model_rows=len(expected), scalar_probabilities=scalar_count,max_abs_error=max_diff,
                relabeled=len(public), changed_group_labels=sum(r["stream"]!=s for r,s in zip(original,streams)),
                unique_observed_histories=len(set(baseline)), extra_public_field_rejected=True)


def offline_translation():
    reference=load(TASK)
    materials={}
    for source in reference["provenance"]:
        if source["role"] in {"scope","knowledge","task_card"}:
            path=bind(pretask_path(source["path"]))
            require(hashlib.sha256(path.read_bytes()).hexdigest()==source["sha256"],"engineering source mismatch")
            materials[source["role"]]=dict(source=source, text=path.read_text())
    require(set(materials)=={"scope","knowledge","task_card"},"source completeness")
    # Deterministic example response from a task translator, applied to the approved manual baseline.
    response={k:deepcopy(reference[k]) for k in ("task","rules")}
    missing=deepcopy(response);missing["task"]["obligations"].remove("preserve_complete_scope")
    invented=deepcopy(response);invented["rules"][0]["engineering_threshold"]=.9
    results={}
    for name,reply in (("canonical",response),("omitted_scope",missing),("invented_threshold",invented)):
        bundle=dict(reference,**reply)
        check=validate_bundle(bundle,expected_base=reference["base_visual"],expected_execution=reference["execution_contract"])
        codes=[r["code"] for r in check["errors"]]
        require((check["valid"] if name=="canonical" else ("task_semantics" if name=="omitted_scope" else "unapproved_rule") in codes),
                f"translation guard {name}: {codes}")
        results[name]=dict(valid=check["valid"],errors=codes,translation=reply)
    frozen=freeze_bundle(dict(reference,**response))
    write("public/pretask_example.json",dict(mode="offline_fixture",materials=materials,cases=results,
                        accepted_manual_bundle_sha256=frozen.digest,paid_api_calls=0))
    return {k:dict(valid=v["valid"],errors=v["errors"]) for k,v in results.items()}
