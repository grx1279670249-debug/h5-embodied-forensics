"""Frozen local inputs for the approved manual-task integration delivery.

The expected manifest digest is an external trust anchor, not a value accepted
from an episode. This establishes file provenance, not physical authenticity.
"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path, PurePosixPath


APPROVED_MANIFEST_SHA256 = '192655b8d5e0a288e753801c2969fce14096cc53584172c007df493917516fcb'
MANIFEST_REL = 'M3_交付记录/2026-10-21_人工任务与工程规则入口/冻结输入清单.json'
OLD_DELIVERY = 'M3_交付记录/2026-10-21_条件补证最小比较原型'
BASE_REL = 'code/forensics/fixtures/h5_offline_v1/public/case_0001.json'
OLD_RUNNER_REL = 'code/forensics/scripts/h5_condition_delivery.py'


class ArchiveError(ValueError):
    pass


def file_sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _strict_json(data):
    def pairs(rows):
        result = {}
        for key, value in rows:
            if key in result:
                raise ArchiveError('duplicate JSON key')
            result[key] = value
        return result
    def bad_constant(value):
        raise ArchiveError('nonfinite JSON constant')
    return json.loads(data, object_pairs_hook=pairs, parse_constant=bad_constant)


class TrustedArchive:
    def __init__(self, root, manifest_path=None, *, expected_sha256=APPROVED_MANIFEST_SHA256):
        self.root = Path(root).resolve()
        path = Path(manifest_path) if manifest_path is not None else self.root / MANIFEST_REL
        data = path.read_bytes()
        if file_sha256(data) != expected_sha256:
            raise ArchiveError('archive manifest does not match the external frozen digest')
        manifest = _strict_json(data)
        if manifest.get('schema_version') != 'task_entry.trusted_archive.v1':
            raise ArchiveError('unsupported trusted archive manifest')
        self.manifest_sha256 = expected_sha256
        self._files = copy.deepcopy(manifest['files'])
        if not isinstance(self._files, dict) or not self._files:
            raise ArchiveError('nonempty trusted file list required')
        for relative, digest in self._files.items():
            self._path(relative)
            if not isinstance(digest, str) or len(digest) != 64 or any(c not in '0123456789abcdef' for c in digest):
                raise ArchiveError('invalid file digest')
        previous = (self.root / OLD_DELIVERY / 'SHA256SUMS.txt').read_bytes()
        if file_sha256(previous) != manifest['previous_delivery_manifest_sha256']:
            raise ArchiveError('earlier delivery manifest changed')

    def _path(self, relative):
        if not isinstance(relative, str):
            raise ArchiveError('relative path required')
        parts = PurePosixPath(relative)
        if parts.is_absolute() or '..' in parts.parts or '\\' in relative:
            raise ArchiveError('archive path outside root')
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ArchiveError('archive symlink outside root')
        return path

    def paths(self):
        return tuple(sorted(self._files))

    def read_bytes(self, relative, *, allow_private=False):
        if relative not in self._files:
            raise ArchiveError('file not in frozen allowlist')
        if 'private' in PurePosixPath(relative).parts and not allow_private:
            raise ArchiveError('private fixture plan belongs only to the runner')
        data = self._path(relative).read_bytes()
        if file_sha256(data) != self._files[relative]:
            raise ArchiveError('frozen input bytes changed: ' + relative)
        return data

    def read_json(self, relative, *, allow_private=False):
        # Parse exactly the bytes that were checked, with no second file read.
        return _strict_json(self.read_bytes(relative, allow_private=allow_private))

    def digest(self, relative):
        self.read_bytes(relative, allow_private='private' in PurePosixPath(relative).parts)
        return self._files[relative]

    def public_episodes(self):
        prefix = OLD_DELIVERY + '/执行结果_最终/'
        starts = [p for p in self.paths() if p.startswith(prefix) and p.endswith('/public/start.json')]
        result = []
        for path in starts:
            directory = path.removesuffix('/start.json')
            kind, episode_id = path[len(prefix):].split('/')[:2]
            if kind not in {'natural', 'fixtures'}:
                raise ArchiveError('unexpected episode collection')
            result.append({'kind': kind, 'episode_id': episode_id, 'public_dir': directory})
        if len(result) != 57 or sum(r['kind'] == 'natural' for r in result) != 40:
            raise ArchiveError('approved 40 natural and 17 fixture episodes required')
        return result

    def load_episode(self, public_dir):
        if public_dir not in {r['public_dir'] for r in self.public_episodes()}:
            raise ArchiveError('unknown public episode')
        action_paths = [p for p in self.paths() if p.startswith(public_dir + '/actions/')]
        return {
            'start': self.read_json(public_dir + '/start.json'),
            'actions': [self.read_json(p) for p in sorted(action_paths)],
            'action_paths': sorted(action_paths),
            'end': self.read_json(public_dir + '/end.json'),
            'deliveries': self.read_json(public_dir + '/provenance_deliveries.json'),
            'snapshots': self.read_json(public_dir + '/snapshots.json'),
            'audit': self.read_json(public_dir + '/provenance_audit.json'),
        }
