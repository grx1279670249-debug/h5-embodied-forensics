"""Seal the source and actual input artifacts before the server runs the new worlds."""
import os
from stop_common import HERE,PRE,ROOT,PUBLIC_PANEL,PUBLIC_PRIORS,study,load,sha,write

def main():
    paths={HERE/n for n in ("stop_common.py","score_stop.py","run_study.py","protocol.json","acquire.py","获批方案.md")}
    paths.update((ROOT/"code/forensics/policies/h5_column_stop.py",PUBLIC_PANEL,PUBLIC_PRIORS,PRE/"context.py",PRE/"A_freeze.json"))
    for name,expected in load(PRE/"A_freeze.json").items():
        file=(PRE/name).resolve()
        if sha(file)!=expected:raise ValueError("parent input drift: "+name)
        paths.add(file)
    for directory in sorted((PRE/"results/holdout").glob("world_*")):
        paths.update(directory/n for n in ("private.json.gz","declared_coverage.json.gz"))
    inp=study.PREV/"inputs"
    paths.update(inp/n for n in ("public/fixture.json","public/paired_histories.jsonl.gz","private/pair_index.jsonl.gz","private/specimens.json.gz"))
    return {os.path.relpath(p,HERE):sha(p) for p in sorted(paths)}

if __name__=="__main__":
    target=HERE/"freeze.json"
    reg=main()
    if target.exists():
        assert load(target)==reg
    else:write(target,reg)
    print(len(reg),"registered inputs and sources")
