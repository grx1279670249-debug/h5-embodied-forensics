"""Create a compact input manifest from the independently recovered development archive."""
import shutil
from common import ARCHIVE, PACKAGE, PREVIOUS, ROOT, WORKFLOW, file_hash, history_rows, read, require, save

def main():
    acceptance=PREVIOUS/"结果验收_2026-11-17"
    inputs=PACKAGE/"inputs"
    inputs.mkdir(exist_ok=True)
    manifest=acceptance/"remote_manifest.json"
    entries={r["path"]:r["sha256"] for r in read(manifest)["files"]}
    paths=["workflow_v1/report/H5_fixed_history_index.json","workflow_v1/registered_matrix.json","proposal.json","diagnosis/public_quality.json"]
    episodes={}
    for row in history_rows():
        prefix="workflow_v1/"+row["public_history_directory"]+"/"
        fixed=("start.json.gz","end.json.gz","numerical.json.gz","facts.json.gz","initial_private.json.gz","source_binding.json")
        names={k:entries[prefix+k] for k in fixed}
        names["steps"]={k[len(prefix+"steps/"):]:v for k,v in entries.items() if k.startswith(prefix+"steps/") and k.endswith(".delta.json.gz")}
        require(names["source_binding.json"]==row["source_binding_sha256"] and names["steps"],"history index source binding")
        episodes[row["episode_id"]]=names
    frozen={k:v for k,v in entries.items() if k.startswith("freeze_execution_v1/project/") and (k.endswith(".py") or k.endswith("route_C-pier.json") or k.endswith("proposal.json"))}
    require(frozen and len(episodes)==48,"incomplete freeze")
    statement=ROOT/"任务协议/下一包_P2_C1单柱屈曲判断回放_待审批_v0.1.md"
    require(file_hash(statement)=="64545fbcac25fb48757fbd2b9b36c5d3d053ce17454166afaf83163fd4f1b6a0","approval source")
    shutil.copyfile(statement,inputs/"approved_scope.md")
    shutil.copyfile(acceptance/"remote_checks/quality_rebuild.json",inputs/"quality_reference.json")
    ref=ROOT/"M3_交付记录/2026-10-28_先验失配机制对照/结果核对/结果说明与独立核对.md"
    shutil.copyfile(ref,inputs/"controlled_reference.md")
    save(inputs/"sources.json.gz",dict(historical_manifest_sha256=file_hash(manifest),approval_sha256=file_hash(statement),quality_reference_sha256=file_hash(inputs/"quality_reference.json"),controlled_reference_sha256=file_hash(ref),archive_files={p:entries[p] for p in paths},frozen_sources=frozen,episodes=episodes))
    print(len(episodes),sum(len(e["steps"]) for e in episodes.values()),"bound inputs")
if __name__=="__main__":
    main()
