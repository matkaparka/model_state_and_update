"""Recompute the manuscript's MIR contrasts from the recorded streams, with no training."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

MIR = Path(__file__).resolve().parents[2] / 'mir'
sys.path.insert(0, str(MIR))
import mir_analysis as frozen  # noqa: E402
import mir_confirm as frozen_confirm  # noqa: E402

if not (MIR / 'PLAN_CONFIRM.md').exists():
    # Public release: the internal protocol document PLAN_CONFIRM.md is not published. The confirmation analysis
    # hashes it together with the code; its digest is taken from the registered freeze (confirm_freeze.json)
    # and every published protocol file is hashed as before.
    _registered = json.loads(frozen_confirm.REGISTERED_FREEZE.read_bytes().replace(b'\r\n', b'\n'))['files']

    def _protocol_digests():
        out = {}
        for name in frozen_confirm.PROTOCOL_FILES:
            path = frozen_confirm.HERE / name
            out[name] = (hashlib.sha256(path.read_bytes().replace(b'\r\n', b'\n')).hexdigest() if path.exists()
                         else _registered[f'pause3/mir/{name}'])
        return out

    frozen_confirm.protocol_digests = _protocol_digests


def checkpoint_contrasts(checkpoint):
    # Rows are twins. Each column is one distinct replay batch in their common menu.
    cells = np.array([[[future['main'] for future in batch] for batch in twin]
                      for twin in checkpoint['window']]).mean(axis=2)
    roles = checkpoint['role_index']
    pick0, pick1 = roles['pick0'], roles['pick1']
    own = (cells[0, pick0] + cells[1, pick1]) / 2
    swap = (cells[0, pick1] + cells[1, pick0]) / 2
    common = cells.mean(axis=0)
    contrasts = {
        'own_minus_swap': own - swap,
        'own_minus_public': own - common[roles['public']],
        'own_minus_best_common': own - common.max(),
        'swap_minus_random': swap - common[roles['random']],
        'menu_upper_post_hoc': np.ptp(cells[0] - cells[1]) / 4,
    }
    for score in ('old', 'cur'):
        contrasts[f'immediate_{score}_own_minus_random'] = np.mean([
            twin[pick][score] - twin[roles['random']][score]
            for twin, pick in zip(checkpoint['immediate'], (pick0, pick1))])
    return contrasts


def arm_scores(arm):
    accuracy = np.asarray(arm['acc_matrix'])
    # Forgetting in the frozen implementation includes the final row in each maximum
    # and excludes the last task. Overall final accuracy includes every task.
    peak = np.mean([accuracy[task:, task].max() for task in range(len(accuracy) - 1)])
    final_old = accuracy[-1, :-1].mean()
    forgetting = peak - final_old
    final_all = accuracy[-1].mean()
    np.testing.assert_allclose([forgetting, final_all], [arm['forgetting'], arm['final_acc']],
                               rtol=0, atol=1e-12)
    return dict(peak_old=peak, final_old=final_old, forgetting=forgetting, final_all=final_all)


def summarize_pp(stream_scores):
    stats = frozen.summary(100 * np.asarray(stream_scores))
    return {k: stats[k] for k in ('mean', 'boot95', 'boot_upper_one_sided95', 't95')}


def mir():
    out = dict(units='percentage points', bootstrap_unit='stream', seed=frozen.SEED, n_boot=frozen.N_BOOT)
    for run in ('c10_dev1', 'mini_confirm'):
        directory = MIR / 'runs' / run
        streams = frozen.load_for_analysis(directory, run == 'mini_confirm')
        per_stream = []
        arms = []
        timecourse = []
        for record in streams:
            checkpoints = [checkpoint_contrasts(c) for c in record['forks']]
            per_stream.append({k: np.mean([c[k] for c in checkpoints]) for k in checkpoints[0]})
            arms.append({k: arm_scores(v) for k, v in record['arms'].items()})
            if run == 'mini_confirm':
                components = [frozen.checkpoint_values(c) for c in record['forks']]
                timecourse.append({(time, score): np.mean([c[f'{prefix}{score}:own-swap'] for c in components])
                                   for time, prefix in [(0, 'immediate_'), (10, 'after10_'), (32, '')]
                                   for score in ('main', 'old', 'cur')})

        forks = {k: summarize_pp([s[k] for s in per_stream]) for k in per_stream[0]}
        # This independent own/swap calculation must agree in every stream with the frozen analysis.
        archived = json.loads((directory / 'analysis.json').read_text(encoding='utf-8'))
        np.testing.assert_allclose([s['own_minus_swap'] for s in per_stream],
                                   archived['forks']['per_stream']['main:own-swap'], rtol=0, atol=1e-12)
        whole = {}
        for score in arms[0]['ER']:
            by_arm = {a: np.array([s[a][score] for s in arms]) for a in arms[0]}
            whole[score] = {a: float(100 * x.mean()) for a, x in by_arm.items()}
            for a, b in (('MIR', 'ER'), ('MIR', 'ER-C'), ('ER-C', 'ER')):
                whole[score][f'{a} minus {b}'] = summarize_pp(by_arm[a] - by_arm[b])

        different = sum(not c['identical'] for s in streams for c in s['forks'])
        out[run] = dict(streams=len(streams), checkpoints=sum(len(s['forks']) for s in streams),
                        distinct_mir_picks=different,
                        subsequent_updates=streams[0]['forks'][0]['updates_per_branch'] - 1,
                        forks=forks, whole_stream=whole)
        if timecourse:
            out[run]['timecourse'] = {
                str(time): {score: summarize_pp([s[time, score] for s in timecourse])
                            for score in ('main', 'old', 'cur')}
                for time in (0, 10, 32)}
    return out
