"""Print the manuscript's main tables from the recomputed numbers, formatted as in the manuscript.

  python pause3/reproduce/tables.py [NUMBERS_JSON]

Default input: out/numbers.json (written by run_all.py), else expected/numbers.json. Tables: the E1 stopping tests, the
memory follow-up, the single-batch MIR margin, the whole-stream BN factorial with its forgetting breakdown, and the blind
known-truth test at a true mean margin of 0.012.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load():
    if len(sys.argv) > 1:
        path = Path(sys.argv[1])
    else:
        path = HERE / 'out' / 'numbers.json'
        if not path.exists():
            path = HERE / 'expected' / 'numbers.json'
    print(f'numbers: {path}\n')
    return json.loads(path.read_text(encoding='utf-8'))


def table(title, header, rows):
    widths = [max(len(str(r[i])) for r in [header, *rows]) for i in range(len(header))]
    line = lambda r: '  '.join(str(c).ljust(w) if i == 0 else str(c).rjust(w) for i, (c, w) in enumerate(zip(r, widths)))
    print(title)
    print(line(header))
    print('  '.join('-' * w for w in widths))
    for r in rows:
        print(line(r))
    print()


def main():
    N = load()
    m, c, b, mir, add = N['mlp'], N['capacity'], N['blind'], N['mir'], N['addon']

    rows = []
    for label, stage, size, r in [('MLP, main', 'dev', '16x8', m['e1_dev']), ('MLP, main', 'confirm', '64x16', m['e1_confirm']),
                                  ('MLP, V1', 'dev', '16x8', m['e1_dev_v1']), ('MLP, V1', 'confirm', '64x16', m['e1_confirm_v1'])]:
        rows.append([label, stage, size, f"{r['plug_in']:.6f}", f"{r['LB']:.4f}", f"{r['upper_mean']:.4f} ({r['UB']:.4f})",
                     f"{r['confirmed']}/{r['found']}", r['verdict'].lower()])
    for stage, size, r, ver, uns in [('dev (8)', '8x4', c['first'], 'verified', 'unsettled'),
                                     ('dev (24)', '24x4', c['new'], 'verified', 'unsettled'),
                                     ('dev (32)', '32x4', c['all'], 'verified', 'unsettled'),
                                     ('confirm', '32x8', add['e1']['original'], 'verified_reversals', 'unsettled')]:
        rows.append(['Memory', stage, size, f"{r['M_hat']:.5f}", f"{r['LB_lower95']:.5f}",
                     f"{r['UB']:.5f} ({r['UB_upper95']:.5f})", f"{r[ver]}/{r[ver] + r[uns]}", r['verdict'].lower()])
    table('E1 stopping tests (task writing and ordinary fact admission)',
          ['Learner', 'Stage', 'Units x futures', 'M_hat', 'LB limit', 'UB (limit)', 'Verified/found', 'Verdict'], rows)

    rows = []
    for cond, title, n in [('disjoint', 'Disjoint, two compilations', 16), ('targeted', 'Disjoint, weakened halves', 16),
                           ('original', 'Original, two compilations', 32)]:
        s = add['e1'][cond]
        rows.append([title, f"{s['M_hat']:.5f}", f"{s['LB_lower95']:.5f}", f"{s['UB_upper95']:.5f}",
                     f"{s['verified_reversals']}/{n}", s['verdict'].title()])
    table('State-information margin for Qwen fact admission (memory follow-up)',
          ['Offers and states', 'M_hat', 'Lower limit', 'Upper limit', 'Verified', 'Decision'], rows)
    e2 = add['e2']
    print('Pre-write reader (weakened halves): real minus swapped '
          f"{e2['real_minus_swapped']['est']:.4f} [{e2['real_minus_swapped']['lo']:.4f}, {e2['real_minus_swapped']['hi']:.4f}], "
          f"real minus public {e2['real_minus_public']['est']:.4f} "
          f"[{e2['real_minus_public']['lo']:.4f}, {e2['real_minus_public']['hi']:.4f}] (simultaneous 95%)\n")

    rows = []
    for label, key in [('CIFAR-10 (development)', 'c10_dev1'), ('miniImageNet (confirmation)', 'mini_confirm')]:
        d = mir[key]
        own, bound = d['forks']['own_minus_swap'], d['forks']['menu_upper_post_hoc']
        rows.append([label, d['subsequent_updates'], f"{own['mean']:+.3f} [{own['boot95'][0]:+.3f},{own['boot95'][1]:+.3f}]",
                     f"{own['boot_upper_one_sided95']:.3f}", f"{bound['mean']:.3f}", f"{bound['boot_upper_one_sided95']:.3f}"])
    table('Single-batch MIR: own minus swapped ranking and post hoc menu bound (percentage points)',
          ['Dataset', 'Further updates', 'Own minus swapped [95%]', 'Upper limit', 'Menu bound', 'Upper limit'], rows)

    rows = []
    for key, label in [('ER-BN - ER', 'Retain candidate statistics, uniform replay'),
                       ('MIR-orig - MIR-clean', 'Retain candidate statistics, MIR replay'),
                       ('MIR-clean - ER', 'MIR minus uniform, statistics unchanged'),
                       ('MIR-orig - ER-BN (post hoc)', 'MIR minus uniform, statistics retained (post hoc)'),
                       ('interaction', 'Interaction'),
                       ('ER+recal - ER', 'Recalibrated uniform minus uniform'),
                       ('MIR-clean+recal - MIR-orig', 'Recalibrated MIR minus original MIR')]:
        cells = [label]
        for ds in ('a4a_c10', 'a4a_mini'):
            s = add[ds][key]
            cells.append(f"{s['mean']:+.2f} [{s['t95'][0]:.2f},{s['t95'][1]:.2f}]")
        rows.append(cells)
    table('Whole-stream BN factorial: change in final mean accuracy (percentage points, paired t, 15 streams)',
          ['Change', 'Split CIFAR-10', 'miniImageNet variant'], rows)

    rows = []
    for key in ('ER-BN - ER', 'MIR-orig - MIR-clean', 'MIR-clean - ER', 'ER+recal - ER', 'MIR-clean+recal - MIR-orig'):
        cells = [key]
        for ds in ('c10', 'mini'):
            for metric in ('peak_old', 'end_old', 'forgetting'):
                cells.append(f"{add[f'a4a_{ds}_{metric}'][key]['mean']:+.2f}")
        rows.append(cells)
    table('BN factorial: old-task peak, final old-task accuracy and forgetting (percentage points)',
          ['Contrast', 'C10 peak', 'C10 final old', 'C10 forgetting', 'mini peak', 'mini final old', 'mini forgetting'],
          rows)

    rows = []
    for f, label in [('0.8', '80%, small reversals'), ('0.3', '30%, medium reversals'), ('0.1', '10%, large reversals')]:
        cells = [label]
        for scale in ('mlp', 'qwen', 'qwen32'):
            cell = b['at_0012'][f'{scale}|{f}']
            cells += [f"{100 * cell['stop']:.1f}%", f"{100 * cell['cover']:.1f}%"]
        rows.append(cells)
    table('Blind test, primary design, true mean margin 0.012 (2,000 repetitions per cell)',
          ['Reversed units', 'MLP 64x16 stop', 'cover', 'Memory 8x4 stop', 'cover', 'Memory 32x4 stop', 'cover'], rows)

    g = add['compute']
    print(f"GPU time: {g['total']:.1f} GPU-hours over {g['sessions']} billed sessions on {g['hosts']} hosts; "
          + ', '.join(f'{k} {v:.2f}' for k, v in g['hours'].items()))


if __name__ == '__main__':
    main()
