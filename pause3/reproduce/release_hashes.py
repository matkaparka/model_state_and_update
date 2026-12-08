"""Verify the published projections of the original revision freezes."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]


def lf_digest(path):
    return hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest()


def verify_projection(here, *, historical_only=False):
    data = json.loads((here / 'public_freeze.json').read_text(encoding='utf-8'))
    source = data['source_freezes']
    files = data['files']
    local = here.relative_to(ROOT).as_posix() + '/'
    if not source or not files:
        raise ValueError(f'Empty publication freeze: {here.name}')
    for relative, expected in (source | files).items():
        if historical_only and relative.startswith(local):
            continue
        if lf_digest(ROOT / relative) != expected:
            raise ValueError(f'Publication freeze digest mismatch: {relative}')
    return {name: digest for name, digest in source.items()
            if not historical_only or not name.startswith(local)}


def record_checksums(study):
    prefix = f'pause3/mir/runs/{study}/'
    checksums = {}
    for row in (ROOT / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        digest, relative = row.split('  ', 1)
        if relative.startswith(prefix) and relative.endswith('.json.gz'):
            relative = relative.removeprefix(prefix)
            if relative in checksums:
                raise ValueError(f'Duplicate record checksum: {relative}')
            checksums[relative] = digest
    return checksums
