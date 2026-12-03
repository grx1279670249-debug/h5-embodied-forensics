"""Headless pytest entry: avoid the host's crashing optional readline extension."""
import sys,json,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
readline=importlib.util.find_spec('readline')
sys.modules['readline']=None
import pytest,numpy,scipy,mpmath,shapely,matplotlib
record={'workaround':'disable optional interactive readline before pytest capture setup',
        'reason':'Original and collect-only attempts segfaulted in _pytest.capture._readline_workaround importing the host extension, before test collection.',
        'readline_extension':readline.origin if readline else None,
        'test_assertions_disabled':False,'test_selection_changed':False,
        'python':sys.version,'packages':{m.__name__:{'version':m.__version__,'path':m.__file__} for m in [pytest,numpy,scipy,mpmath,shapely,matplotlib]}}
path=here/'results_v2/test_environment.json'
assert not path.exists()
path.write_text(json.dumps(record,ensure_ascii=False,indent=2)+'\n')
raise SystemExit(pytest.main(sys.argv[1:]))
