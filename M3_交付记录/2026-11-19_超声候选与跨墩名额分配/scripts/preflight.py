"""Verify the signed authorization, source code and original paired observations before a run."""
import os
import platform
from collections import Counter
import numpy
import scipy
from io19 import APPROVAL, CAT, ROUTE, OLD, SPEC, PKG, ROOT, PARENT, PREP, OUT, NEW_POLICY, OLD_CONF, MODELS
from io19 import check, digest, fhash, load, save, reference_path
from forensics.policies.h5_ultrasound_quotas import Exclusion, ROW_FIELDS, PRICE_FIELDS

def main():
    spec = load(SPEC)
    check(fhash(APPROVAL)==spec["authorized_scope_sha256"],"approval document changed")
    check(fhash(PARENT/"delivery_manifest.json")==spec["parent_manifest_sha256"],"previous verified manifest")
    manifest=load(PARENT/"delivery_manifest.json")["files"]
    check(fhash(OLD_CONF)==spec["parent_protocol_sha256"],"sensor configuration changed")
    bindings=load(PARENT/"source_bindings.json")
    check(fhash(CAT)==bindings["catalogue"] and fhash(ROUTE)==bindings["route"],"public map or base route changed")
    required=["protocol.json","source_bindings.json","prepared/view_catalogue.json.gz","prepared/public_prior.json",
              "prepared/receipt.json","prepared/geometry_receipt.json","results/matrix_status.json","results/all_episode_scores.csv",
              "results/legacy_source_binding.json","scripts/evaluate.py","scripts/io_study.py","scripts/matrix.py"]
    for w in spec["worlds"]:
        required.extend([f"prepared/observations/{w}.json.gz",f"prepared/private/{w}.json.gz"])
        for p in spec["priors"]:
            for b in spec["budgets"]:
                required.append(str(reference_path(w,p,b).relative_to(PARENT)))
    provenance={}
    for name in required:
        f=PARENT/name
        check([f.stat().st_size,fhash(f)]==manifest[name],name)
        provenance[name]=manifest[name][1]
    for name in MODELS:
        check(fhash(ROOT/name)==manifest["frozen_source/"+name][1],"parent method changed "+name)
    old_code=digest({name:fhash(ROOT/name) for name in MODELS})
    check(old_code==load(PARENT/"results/matrix_status.json")["code_hash"],"prior matrix code binding")
    covered=load(PARENT/"results/legacy_source_binding.json")
    for name in covered["runtime_legacy"]:
        check(fhash(ROOT/"code/forensics"/name)==covered["frozen_files"][name],"legacy dependency "+name)
    conf=load(OLD_CONF); receipts=load(PREP/"receipt.json")
    check(receipts["worlds"]==spec["worlds"] and conf["budgets_s"]==spec["budgets"] and conf["priors"]==spec["priors"],"paired design")
    check(conf["us_limit_per_bridge"]==6 and conf["extra_limit_per_column"]==2 and conf["extra_limit_per_bridge"]==12,"inherited limits")
    options=load(PREP/"view_catalogue.json.gz"); prior=load(PREP/"public_prior.json")
    columns=sorted({p.split(":")[0] for p in prior})
    legend={}
    for cid in columns:
        aids=sorted(a for a,v in options.items() if v["cid"]==cid)
        pids=sorted(p for p in prior if p.split(":")[0]==cid)
        absent=[p for p in pids if p+"@us" not in options]
        check(len(pids)==144 and len(pids)-len(absent)==48,"physical scope")
        legend[cid]=dict(option_ids=aids,all_cells=pids,without_nominal_contact=absent)
    save(OUT/"catalogue_legend.json",dict(columns=legend,row_fields=ROW_FIELDS,price_fields=PRICE_FIELDS,
              flags={f.name:int(f) for f in Exclusion},piers=["P1","P2","P3"],
              ranks="zero marks exclusion; actual rank compares all selectable modes; pre-list/pre-quota rank compares physically feasible positive-value options within one mode"))
    check(len(os.sched_getaffinity(0))<=spec["max_cores"],"CPU affinity not bounded")
    save(OUT/"input_verification.json",dict(status="PASS",approval_sha256=fhash(APPROVAL),spec_sha256=fhash(SPEC),
         parent_manifest_sha256=fhash(PARENT/"delivery_manifest.json"),public_catalogue_sha256=fhash(CAT),route_sha256=fhash(ROUTE),
         bound_parent_files=provenance,parent_code_hash=old_code,policy_sha256=fhash(NEW_POLICY),source_protocol_sha256=fhash(OLD_CONF),
         original_reference_count=48,worlds=12,nominal_contact_sites=288,affinity=sorted(os.sched_getaffinity(0)),
         python=platform.python_version(),numpy=numpy.__version__,scipy=scipy.__version__))
    print("PASS paired inputs, 48 references, 288 nominal contact sites",flush=True)

if __name__=="__main__":
    main()
