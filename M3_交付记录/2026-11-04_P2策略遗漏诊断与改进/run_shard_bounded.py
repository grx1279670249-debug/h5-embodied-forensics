"""One immutable quarter of the 8640-second main budget; no shared lock race."""
import importlib.util
from pathlib import Path

path=Path(__file__).with_name('run_bounded.py')
spec=importlib.util.spec_from_file_location('omission_shard_budget',path)
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
module.SCHEMA='h5.p2_omission_main_shard.v1'
module.TOTAL_CPU_S=2160
module.GROUP_LIMITS={'preparation':0,'main':2160,'review':0}
if __name__=='__main__':raise SystemExit(module.main())
