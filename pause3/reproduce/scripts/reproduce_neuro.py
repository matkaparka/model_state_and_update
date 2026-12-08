"""Verify and aggregate the released continual replay records without training."""
from __future__ import annotations

import json
from pathlib import Path
import sys

REPRODUCE = Path(__file__).resolve().parents[1]
PAUSE3 = REPRODUCE.parent
MIR = PAUSE3 / 'mir'
sys.path.insert(0, str(MIR / 'c100'))

import c100_analysis as analysis
from c100_run import lf_digest


def verify_science(freeze):
    internal = {'PROTOCOL_C100.md', 'c100_host.sh', 'c100_vast.py'}
    files = json.loads(freeze.read_bytes())['files']
    root = PAUSE3.parent
    for rel, expected in files.items():
        path = root / rel
        if path.name in internal and path.parent == MIR / 'c100' and not path.exists():
            continue
        if lf_digest(path) != expected:
            raise ValueError(f'Freeze digest mismatch: {rel}')
    return lf_digest(freeze)


def c10_blocks(out):
    """Join the independently derived class histograms to the original forks."""
    archived = MIR / 'runs' / 'addon_a4' / 'a4b_c10'
    coverage = analysis.a4.read_json_gz(out / 'c10_coverage_records.json.gz')
    result = []
    for index, stream in zip(analysis.IDS, coverage, strict=True):
        path = analysis.a4.job_path(archived, 'a4b', index)
        record = analysis.a4.read_json_gz(path)
        for checkpoint, derived in zip(record['checkpoints'], stream, strict=True):
            if any(checkpoint[key] != derived[key] for key in ('task', 'step')):
                raise ValueError(f'CIFAR-10 checkpoint mismatch in {path.name}')
            for future, counts in zip(checkpoint['futures'], derived['futures'], strict=True):
                if future['sha256'] != counts['sha256']:
                    raise ValueError(f'CIFAR-10 future digest mismatch in {path.name}')
                future['coverage'] = counts['coverage']
        result.append(record['checkpoints'])
    return result


def main():
    analysis.verify_freeze = verify_science
    analysis.c10_blocks = c10_blocks
    reference = REPRODUCE / 'expected' / 'neuro_numbers.json'
    actual = json.loads(json.dumps(analysis.make_numbers(analysis.RUNS)))
    if actual != json.loads(reference.read_bytes()):
        raise SystemExit('Statistics differ from the reference')
    print('IDENTICAL: all three benchmarks, stream-level intervals, and recorded invariants')


if __name__ == '__main__':
    main()
