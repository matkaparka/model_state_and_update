"""Recompute every number reported in the manuscript from the archived records, on the CPU, and draw its data figures.

  python pause3/reproduce/run_all.py

Writes pause3/reproduce/out/numbers.json and out/figures/*.pdf, then compares out/numbers.json with
expected/numbers.json (the file the manuscript was built from) and prints IDENTICAL or the differing fields.
No training is run: the scripts read the per-stream, per-family and per-prefix records under pause3/*/runs and call the
frozen analysis code of each study. Run from any directory.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = ('make_numbers.py', 'addon_figures.py', 'fig_mir_factorial.py', 'fig_replay_block.py')


def differences(a, b, path='$', out=None):
    """Exact structural comparison (floats must be equal, not just close)."""
    out = [] if out is None else out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append((f'{path}.{k}', a.get(k, '<missing>'), b.get(k, '<missing>')))
            else:
                differences(a[k], b[k], f'{path}.{k}', out)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            out.append((f'{path}[len]', len(a), len(b)))
        for i, (x, y) in enumerate(zip(a, b)):
            differences(x, y, f'{path}[{i}]', out)
    elif a != b:
        out.append((path, a, b))
    return out


def main():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='-1')
    (HERE / 'out' / 'figures').mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    for script in SCRIPTS:
        print('>', script, flush=True)
        r = subprocess.run([sys.executable, '-X', 'utf8', '-B', str(HERE / 'scripts' / script)], cwd=HERE, env=env)
        if r.returncode != 0:
            sys.exit(f'failed: {script} (exit {r.returncode})')
    got = json.loads((HERE / 'out' / 'numbers.json').read_text(encoding='utf-8'))
    want = json.loads((HERE / 'expected' / 'numbers.json').read_text(encoding='utf-8'))
    diff = differences(want, got)
    print(f'{time.time() - t0:.0f} s')
    if diff:
        print(f'{len(diff)} fields differ from expected/numbers.json:')
        for p, x, y in diff[:40]:
            print(f'  {p}: {json.dumps(x)[:100]} -> {json.dumps(y)[:100]}')
        sys.exit(1)
    print('IDENTICAL: out/numbers.json equals expected/numbers.json')


if __name__ == '__main__':
    main()
