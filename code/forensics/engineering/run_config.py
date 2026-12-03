"""Read a simulation preset and preserve its optional engineering inputs with the run."""

import json
from pathlib import Path

from forensics.evidence.bridge_state_contract import write_json


def read_run_settings(path, default_path):
    source = Path(default_path if path is None else path)
    data = json.loads(source.read_text(encoding='utf-8'))
    reference = data.pop('p2_column_engineering', None)
    if reference is None:
        return data, None
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError('p2_column_engineering must name a JSON profile')
    return data, (source.parent / reference).resolve()


def write_run_engineering(out_dir, profile):
    if profile is not None:
        write_json(Path(out_dir) / 'private' / 'p2_column_engineering.json', profile)
