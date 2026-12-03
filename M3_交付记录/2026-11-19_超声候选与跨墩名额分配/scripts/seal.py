"""Seal recovered-ready research data and source, and meter final postprocessing."""
import os
import shutil
import tarfile
from pathlib import Path
from datetime import datetime,timezone
from io19 import PKG,ROOT,OUT,SPEC,APPROVAL,NEW_POLICY,check,fhash,load,save
from control import spent, AUXILIARY, RECEIPTS


def main():
    start=os.times()
    result=load(OUT/"summary.json")
    check(result["status"]=="PASS" and result["factorial_settings"]==192,"study not signed off")
    check(load(RECEIPTS/"summarize.json")["status"]=="PASS","summary receipt")
    for group in ("registered_sources","verification_sources"):
        for name,h in load(PKG/(group+".json")).items():
            check(fhash(ROOT/name)==h,"source drift "+name)
    for f in (APPROVAL,NEW_POLICY,ROOT/"code/forensics/tests/test_h5_ultrasound_quotas.py"):
        dest=PKG/"frozen_source"/f.relative_to(ROOT)
        dest.parent.mkdir(exist_ok=True,parents=True)
        if dest.exists():check(fhash(f)==fhash(dest),"existing source snapshot differs")
        else:shutil.copyfile(f,dest)
    used=spent();limit=load(SPEC)["cpu_limit_s"]
    check(used+AUXILIARY<=limit,"CPU budget exceeded")
    receipts=[load(f) for f in sorted(RECEIPTS.glob("*.json"))]
    save(OUT/"resource_accounting.json",dict(status="PASS",worker_and_wrapper_cpu_s=used,
        local_preparation_controller_seal_copy_allowance_s=AUXILIARY,conservative_cpu_s=used+AUXILIARY,
        cap_cpu_s=limit,max_cores=2,gpu_count=0,recorded_jobs=len(receipts),
        failed_jobs=[r["label"] for r in receipts if r["status"]!="PASS"],
        finished_utc=datetime.now(timezone.utc).isoformat()))
    files={}
    for file in sorted(PKG.rglob("*")):
        if file.is_file() and file.name!="delivery_manifest.json" and file.suffix!=".lock" and "__pycache__" not in file.parts:
            files[str(file.relative_to(PKG))]=[file.stat().st_size,fhash(file)]
    save(PKG/"delivery_manifest.json",dict(status="PASS",files=files,count=len(files),bytes=sum(v[0] for v in files.values())))
    archive=Path("/tmp/forensics-us-quota-20261119-v1.tar")
    temp=archive.with_suffix(".tar.incomplete")
    with tarfile.open(temp,"w") as tar:
        for name in [*files,"delivery_manifest.json"]:
            f=PKG/name
            tar.add(f,arcname=str(f.relative_to(ROOT)),recursive=False)
    temp.replace(archive)
    print("PASS",result["execution"],"budget",used+AUXILIARY,"files",len(files),"bytes",archive.stat().st_size,
          "tar SHA256",fhash(archive),flush=True)

if __name__=="__main__":main()
