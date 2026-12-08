"""Recompute both sets of revision statistics from the released stream records."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
MIR = HERE.parent / 'mir'
EXPECTED = HERE / 'expected'
sys.path[:0] = [str(MIR / 'rev_addon'), str(MIR / 'rev_fix')]


def compare(label, actual):
    expected = json.loads((EXPECTED / f'numbers_{label}.json').read_text(encoding='utf-8'))
    canonical = dict(allow_nan=False, sort_keys=True, separators=(',', ':'))
    if json.dumps(actual, **canonical) != json.dumps(expected, **canonical):
        raise SystemExit(f'{label}: computed statistics differ from the reference')
    if not actual['all_pass']:
        raise SystemExit(f'{label}: one or more recorded checks failed')
    print(f'IDENTICAL: {label} statistics and recorded invariants')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--addon-only', action='store_true', help='Recompute the first set of revision results only')
    args = parser.parse_args()
    import rev_analysis

    compare('rev_addon', rev_analysis.make_numbers(MIR / 'runs/rev_addon'))
    if not args.addon_only:
        import fix_analysis

        compare('rev_fix', fix_analysis.make_numbers(MIR / 'runs/rev_fix'))


if __name__ == '__main__':
    main()
