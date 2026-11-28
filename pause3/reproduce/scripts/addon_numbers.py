"""Recompute the writing and replay follow-ups from archived records, using the frozen CPU analyses."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from mir_numbers import summarize_pp

ROOT = Path(__file__).resolve().parents[2]
for project in ('mlp', 'capacity', 'mir'):
    sys.path.insert(0, str(ROOT / project / 'addon'))
import a1_run as mlp
import a4_analysis as replay
import cap_a23_analysis as memory

# GPU time of the cloud sessions by purpose. The manuscript sums it from the author's private cloud records; the public
# release ships only the totals in reproduce/gpu_hours.json.
GPU_HOURS = ROOT / 'reproduce' / 'gpu_hours.json'


def compute():
    g = json.loads(GPU_HOURS.read_text(encoding='utf-8'))
    return dict(hours=g['hours'], total=g['total'], sessions=g['sessions'], hosts=g['hosts'])


def verify_archived_fields(computed, archived, fields):
    for field in fields:
        np.testing.assert_allclose(computed[field], archived[field], rtol=0, atol=1e-12,
                                   err_msg=f'Archived figure data differ for {field}')


def verify_manifest(folder, pattern):
    if not replay.check_manifest(folder, {p.name for p in folder.glob(pattern)}):
        raise ValueError(f'Missing archive manifest for {folder}')


def check_a1_freeze():
    """a1_run.check_freeze() hashes every frozen A1 file. Public release: the internal protocol document
    PLAN_A1.md is not published; when it is absent, its digest is taken from a1_freeze.json and every other
    entry is checked."""
    if (mlp.HERE / 'PLAN_A1.md').exists():
        return mlp.check_freeze()
    raw = mlp.FREEZE.read_bytes().replace(b'\r\n', b'\n')
    for name, digest in json.loads(raw)['files'].items():
        if name != 'PLAN_A1.md' and mlp.lf_sha(mlp.HERE / name) != digest:
            raise SystemExit(f'a1_freeze.json does not match the checkout: {name}')
    return hashlib.sha256(raw).hexdigest()


def writing():
    run = ROOT / 'mlp/addon/runs/a1'
    check_a1_freeze()
    archive = json.loads((run / 'a1_analysis.json').read_text(encoding='utf-8'))
    a1 = {}
    for setting in ('S1-W8', 'S3-W4'):
        families = [json.loads(line) for line in (run / f'confirm_{setting}.jsonl').read_text().splitlines()]
        if len(families) != 64 or len({f['fid'] for f in families}) != 64:
            raise ValueError(f'Incomplete confirmation families for {setting}')
        cells = {}
        for horizon in mlp.E.LS:
            stats = mlp.cell_stats(families, horizon)
            verify_archived_fields(stats, archive['confirm'][setting]['cells'][str(horizon)]['0.001'],
                                   ('plug_in_mean', 'plug_in_boot95'))
            cells[str(horizon)] = {k: stats[k] for k in (
                'plug_in_mean', 'plug_in_boot95', 'UB', 'LB', 'reversal_rate', 'verdict',
                'reversal_found_halves', 'reversal_confirmed_halves')}
        a1[setting] = cells

    run = ROOT / 'capacity/runs/addon'
    recs = memory.load_dir(run / 'a2')
    a3_recs = memory.load_dir(run / 'a3')
    if set(recs) != {f'dev-{i:02}' for i in range(48, 64)} or set(a3_recs) != {f'conf-{i:02}' for i in range(32)}:
        raise ValueError('Incomplete A2/A3 prefix records')
    for folder in ('a2', 'a3'):
        verify_manifest(run / folder, 'prefix_*.json.gz')
    e1 = {}
    for condition, records in [('disjoint', recs), ('targeted', recs), ('original', a3_recs)]:
        stats = memory.e1_summary(records, None if condition == 'original' else condition)
        e1[condition] = {k: stats[k] for k in ('verdict', 'M_hat', 'M_hat_boot95', 'UB', 'UB_upper95',
                                               'LB_lower95', 'max_prefix_UB', 'best_common',
                                               'verified_reversals', 'unsettled', 'eligibility')}
    e2 = memory.e2(recs)
    archived_reader = json.loads((run / 'a23_analysis.json').read_text(encoding='utf-8'))['a2']['e2']
    for contrast in ('real_minus_public', 'real_minus_swapped'):
        verify_archived_fields(e2[contrast], archived_reader[contrast], ('est', 'lo', 'hi'))
    cal = json.loads((run / 'calibration.json').read_text())
    factor = str(cal['factor'])
    drop = np.mean([row['drop'][factor] for row in cal['per_prefix'].values()])
    # timings of the confirmation run (third host), as summarised by the frozen analysis
    a3_costs = json.loads((run / 'a23_analysis.json').read_text(encoding='utf-8'))['a3']['costs']
    return dict(a1=a1, e1=e1, e2={k: e2[k] for k in ('means', 'e2_holds', 'real_minus_swapped', 'real_minus_public')},
                calibration=dict(factor=cal['factor'], drop=drop, band=cal['band']), a3_costs=a3_costs)


def addon():
    out = writing()
    run = ROOT / 'mir/runs/addon_a4'
    freeze = replay.registered_freeze_sha()
    for dataset, previous in [('c10', 'c10_dev1'), ('mini', 'mini_confirm')]:
        folder = run / f'a4a_{dataset}'
        records = replay.load_a4a(folder, dataset, freeze)
        verify_manifest(folder, '*_s*.json.gz')
        same = replay.old_record_checks(records, run.parent / previous)
        if not replay.a4a_checks(records)['all_pass'] or any(arm['identical_streams'] != 15 for arm in same.values()):
            raise ValueError(f'A4a replay, weights, or historical records differ for {dataset}')
        values = replay.a4a_values(records)
        contrasts = {name: summarize_pp(fn(values, 'final_acc')) for name, fn in replay.A4A_CONTRASTS.items()}
        # This simple effect with candidate forwards enabled was not in the registered contrasts.
        contrasts['MIR-orig - ER-BN (post hoc)'] = summarize_pp(
            values['MIR-orig:final_acc'] - values['ER-BN:final_acc'])
        out[f'a4a_{dataset}'] = contrasts
        for metric in ('forgetting', 'peak_old', 'end_old'):
            mc = {name: summarize_pp(fn(values, metric)) for name, fn in replay.A4A_CONTRASTS.items()}
            mc['MIR-orig - ER-BN (post hoc)'] = summarize_pp(
                values[f'MIR-orig:{metric}'] - values[f'ER-BN:{metric}'])
            out[f'a4a_{dataset}_{metric}'] = mc

    folder = run / 'a4b_c10'
    blocks = replay.load_a4b(folder, freeze)
    verify_manifest(folder, 'stream_*.json.gz')
    block = replay.analyze_a4b(blocks)
    course = {}
    archived = json.loads((run / 'a4_analysis.json').read_text())['a4b']['summary']
    for time in replay.READS:
        scores = {}
        for name in ('delta_mir', 'delta_match'):
            for metric in ('main', 'old', 'cur'):
                key = f'{name}:{time}:{metric}'
                verify_archived_fields(block['summary'][key], archived[key], ('mean', 'boot95'))
        for name in replay.NAMES.values():
            key = f'{name}:{time}:main'
            scores[name] = summarize_pp(block['summary'][key]['per_stream'])
        for metric in ('old', 'cur'):  # verified against the archive above; percentage points
            cell = block['summary'][f'delta_mir:{time}:{metric}']
            scores[f'delta_mir_{metric}'] = dict(mean=100 * cell['mean'], boot95=[100 * v for v in cell['boot95']])
        course[str(time)] = scores
    out['a4b'] = dict(timecourse=course, case=block['case_table']['case'],
                      checkpoints=block['checkpoints'], mode=block['mode'])
    out['compute'] = compute()
    return out
