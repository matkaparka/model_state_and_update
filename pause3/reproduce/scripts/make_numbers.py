"""Numbers and figures for the Pause3 manuscript. CPU only.

Reads the run records of mlp/, capacity/, e1_blind/ and mir/, recomputes what the text reports, and writes
out/numbers.json and out/figures/fig_state_effects.pdf, out/figures/fig_stop_curves.pdf.

  python scripts/make_numbers.py

The three selection rules of the out-of-plan analysis (paper.md section 3.1) are recomputed here from the raw
capacity branch records; the pre-registered E1 statistics are read from the analysis files the original code wrote.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from addon_numbers import addon
from mir_numbers import mir

HERE = Path(__file__).resolve().parent
MS = HERE.parent
P3 = MS.parent
sys.path.insert(0, str(P3 / 'capacity'))
import cap_analysis as CA  # noqa: E402

BUILD, FIG = MS / 'out', MS / 'out' / 'figures'
N_BOOT, SEED = 10000, 20261127

# palette and ink from the dataviz reference instance (the same one the blind-test figures use)
INK1, INK2, MUTED, GRID, AXIS = '#0b0b0b', '#52514e', '#898781', '#e1e0d9', '#c3c2b7'
BLUE, ORANGE, GREEN = '#2a78d6', '#eb6834', '#1baf7a'


def jl(path: Path):
    with open(path, encoding='utf-8') as f:
        return [json.loads(x) for x in f if x.strip()]


def js(path: Path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


# ---- MLP ------------------------------------------------------------------------------------------------------------
A_, B_, K_ = 0, 1, 2          # p3m_core: A, B, K = 0, 1, 2


def j_value(ev: dict, p: float) -> float:
    """J without the cost term: p q_A + (1-p) q_B - (d_A + d_B)/2."""
    return p * ev['q_A'] + (1 - p) * ev['q_B'] - (ev['d_A'] + ev['d_B']) / 2


def mlp_steps(run: str) -> dict:
    """Within-state spread of the three step-8 actions, max - min over actions of the future-averaged J_t,
    for t = 8 (right after the action) to 24. Dev runs only: they are the runs that saved per-step curves."""
    fams = jl(P3 / 'mlp' / 'runs' / run / 'families.jsonl')
    spreads, inter, check = [], [], []
    for fm in fams:
        p = fm['p']
        nk = max(r['k'] for r in fm['rows']) + 1
        J = np.zeros((2, 3, nk, 17))
        for r in fm['rows']:
            J[r['s'], r['a'], r['k'], 0] = j_value(r['post8'], p)
            check.append(abs(j_value(r, p) - (r['G']['0.0'])))
        for c in fm['curves']:
            for i, (qa, qb, da, db) in enumerate(c['curve']):
                J[c['s'], c['a'], c['k'], i + 1] = p * qa + (1 - p) * qb - (da + db) / 2
        last = {(r['s'], r['a'], r['k']): j_value(r, p) for r in fm['rows']}
        for (s, a, k), v in last.items():
            check.append(abs(J[s, a, k, 16] - v))
        mu = J.mean(axis=2)                                   # 2 x 3 x 17
        spreads += list(mu.max(axis=1) - mu.min(axis=1))       # per state
        D = mu - mu[:, [K_], :]                                # contrasts with KEEP
        inter.append(np.abs(D[0] - D[1]).max(axis=0))          # per family, over steps
    S, I = np.array(spreads), np.array(inter)
    return dict(steps=list(range(8, 25)), spread_median=np.median(S, 0).tolist(),
                spread_q25=np.quantile(S, 0.25, 0).tolist(), spread_q75=np.quantile(S, 0.75, 0).tolist(),
                inter_median=np.median(I, 0).tolist(), units=int(S.shape[0]), max_consistency_error=float(max(check)))


def mlp_spread_8_24(run: str) -> dict:
    """Within-state spread of the three actions' J (no cost term), future-averaged, right after the step-8 action
    and at step 24; one value per family and twin."""
    fams = jl(P3 / 'mlp' / 'runs' / run / 'families.jsonl')
    s8, s24 = [], []
    for fm in fams:
        p = fm['p']
        nk = max(r['k'] for r in fm['rows']) + 1
        J8, J24 = np.zeros((2, 3, nk)), np.zeros((2, 3, nk))
        for r in fm['rows']:
            J8[r['s'], r['a'], r['k']] = j_value(r['post8'], p)
            J24[r['s'], r['a'], r['k']] = j_value(r, p)
        for J, out in ((J8, s8), (J24, s24)):
            mu = J.mean(-1)
            out += list(mu.max(1) - mu.min(1))
    return dict(step8_median=float(np.median(s8)), step24_median=float(np.median(s24)),
                step24_p90=float(np.quantile(s24, 0.9)), units=len(s8))


def mlp_contrasts(run: str) -> dict:
    """Future-averaged G (lambda = 0.001) contrasts with KEEP in each twin: x = twin 0, y = twin 1."""
    fams = jl(P3 / 'mlp' / 'runs' / run / 'families.jsonl')
    pts = {'A': [], 'B': []}
    for fm in fams:
        nk = max(r['k'] for r in fm['rows']) + 1
        G = np.zeros((2, 3, nk))
        for r in fm['rows']:
            G[r['s'], r['a'], r['k']] = r['G']['0.001']
        mu = G.mean(-1)
        for a, name in ((A_, 'A'), (B_, 'B')):
            pts[name].append([mu[0, a] - mu[0, K_], mu[1, a] - mu[1, K_]])
    return pts


def mlp() -> dict:
    R = js(P3 / 'mlp' / 'runs' / 'report_numbers.json')
    out = dict(plan_sha16=R['plan_v1_sha16'])
    for run in ('e1_dev', 'e1_confirm', 'e1_dev_v1', 'e1_confirm_v1', 'diag_pseudo_twins'):
        v = R[run]
        out[run] = dict(
            families=v['n_families'], futures=v['n_futures'], continuations=v['n_continuations'],
            plug_in=v['plug_in_mean'], crossfit=v['crossfit_selectable_mean'], LB=v['LB'], UB=v['UB'],
            UB_lam0=v['lam_sensitivity']['0.0']['UB'], UB_lam2=v['lam_sensitivity']['0.002']['UB'],
            verdicts_by_lam={k: x['verdict'].split(':')[0] for k, x in v['lam_sensitivity'].items()},
            verdict=v['verdict'].split(':')[0], reversal_rate=v['reversal_rate'],
            found=v['reversal_found_halves'], confirmed=v['reversal_confirmed_halves'],
            keep_best=v['keep_best_rate'], best_counts=v['best_action_counts'],
            winner_margin_median=v['winner_margin_median'], sd_future_median=v['sd_future_median'],
            twin_l2_median=v['twin_param_l2_median'], matched_1pp_share=v['matched_1pp_share'],
            leverage=v['leverage'])
    acc = R['accept_dev']['by_lr']
    out['accept'] = {lr: dict(warm=x['warm'], gain_A=x['criteria']['gain_A'], gain_B=x['criteria']['gain_B'],
                              warm_ok=x['criteria']['warm_ok'], damage_holders=x['criteria']['damage_holders'],
                              J_alt=x['policies']['alt']['J'])
                     for lr, x in acc.items()}
    out['accept']['selected'] = R['accept_dev']['selection']['selected']
    v1 = R['accept_dev_v1']['by_lr']['0.1']
    out['accept_v1'] = dict(warm=v1['warm'], gain_A=v1['criteria']['gain_A'], gain_B=v1['criteria']['gain_B'])
    for name in ('rules_confirm', 'rules_confirm_v1'):
        out[name] = {k: dict(J=r['J'], vs_alt=r['vs_alt'], ci=r['vs_alt_boot95'])
                     for k, r in R[name]['rules'].items()}
        out[name]['best'] = R[name]['best']
    out['spread_confirm_main'] = mlp_spread_8_24('e1_confirm')
    out['spread_confirm_v1'] = mlp_spread_8_24('e1_confirm_v1')
    for run in ('e1_dev', 'e1_confirm', 'e1_dev_v1', 'e1_confirm_v1'):
        out[run]['upper_mean'] = R[run]['upper_mean']
    out['steps_main'] = mlp_steps('e1_dev')
    out['steps_v1'] = mlp_steps('e1_dev_v1')
    out['contrasts_main'] = mlp_contrasts('e1_confirm')
    out['contrasts_v1'] = mlp_contrasts('e1_confirm_v1')
    return out


# ---- capacity -----------------------------------------------------------------------------------------------------
SPLITS = (((0, 1), (2, 3)), ((2, 3), (0, 1)))


def three_rules(G: np.ndarray) -> dict:
    """G: prefixes x 2 states x 3 actions (KEEP, A, B) x 4 futures. Select on two futures, score on the other two,
    swap and average. Rule 1: one action for all prefixes and states. Rule 2: one action per prefix, shared by
    its two states. Rule 3: one action per prefix and state. Ties go to the first action in KEEP, A, B order."""
    P = G.shape[0]
    per = {1: np.zeros(P), 2: np.zeros(P), 3: np.zeros(P)}
    picks = []
    for D, S in SPLITS:
        gD, gS = G[..., list(D)].mean(-1), G[..., list(S)].mean(-1)        # P x 2 x 3
        a1 = int(np.argmax(gD.mean(axis=(0, 1))))
        a2 = np.argmax(gD.mean(axis=1), axis=1)
        a3 = np.argmax(gD, axis=2)
        per[1] += gS[:, :, a1].mean(1) / 2
        per[2] += np.array([gS[p, :, a2[p]].mean() for p in range(P)]) / 2
        per[3] += np.array([(gS[p, 0, a3[p, 0]] + gS[p, 1, a3[p, 1]]) / 2 for p in range(P)]) / 2
        picks.append(dict(rule1=CA.ACTIONS[a1], rule2=[CA.ACTIONS[i] for i in a2],
                          rule3=[[CA.ACTIONS[i] for i in row] for row in a3]))
    return dict(per_prefix={k: v for k, v in per.items()}, picks=picks)


def three_rules_boot(G: np.ndarray, n_boot: int, seed: int) -> dict:
    """Prefix-cluster bootstrap of the two differences; the global action of rule 1 is re-selected in each
    resample (rules 2 and 3 select within a prefix, so their per-prefix scores do not change)."""
    rng = np.random.default_rng(seed)
    P = G.shape[0]
    base = three_rules(G)['per_prefix']
    d21, d32 = [], []
    gDs = [G[..., list(D)].mean(-1) for D, _ in SPLITS]
    gSs = [G[..., list(S)].mean(-1) for _, S in SPLITS]
    for _ in range(n_boot):
        idx = rng.integers(0, P, P)
        r1 = 0.0
        for gD, gS in zip(gDs, gSs):
            a1 = int(np.argmax(gD[idx].mean(axis=(0, 1))))
            r1 += gS[idx][:, :, a1].mean() / 2
        r2, r3 = base[2][idx].mean(), base[3][idx].mean()
        d21.append(r2 - r1)
        d32.append(r3 - r2)
    q = lambda x: [float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975))]
    return dict(d21_ci=q(d21), d32_ci=q(d32))


def capacity() -> dict:
    run1, run2 = P3 / 'capacity' / 'runs' / 'cap_dev1', P3 / 'capacity' / 'runs' / 'cap_dev2'
    recs = {**CA.load(run1), **CA.load(run2)}
    names = sorted(recs)
    st = {n: CA.prefix_stats(recs[n], 0.001) for n in names}
    G = np.stack([st[n]['G'] for n in names])                             # 32 x 2 x 3 x 4
    out = dict(prefixes=len(names), first=len(CA.load(run1)), new=len(CA.load(run2)))

    # pre-registered E1, as written by the original analysis code
    for key, path in (('all', run1.parent / 'cap_dev32_analysis.json'), ('first', run1 / 'analysis.json'),
                      ('new', run2 / 'analysis.json')):
        R = js(path)
        e = R['e1']['0.001']
        el = R['eligibility']
        out[key] = dict(
            n=len(R['prefixes']), eligibility=el['verdict'],
            gain=[el['immediate_gain'][x] for x in ('est', 'lo', 'hi')],
            dA=[el['d_base_fixed_A'][x] for x in ('est', 'lo', 'hi')],
            dB=[el['d_base_fixed_B'][x] for x in ('est', 'lo', 'hi')],
            LB=e['LB'], LB_lower95=e['LB_lower95'], UB=e['UB'], UB_upper95=e['UB_upper95'], M_hat=e['M_hat'],
            verdict=e['verdict'], verified=e['verified_reversals'], unsettled=e['unsettled'],
            best_common=e['best_common'],
            verdict_by_weight={w: (v['UB_upper95'], v['verdict']) for w, v in R['e1'].items()},
            per_prefix_UB=[e['per_prefix'][n]['UB'] for n in R['prefixes']],
            unsettled_prefixes=[n for n in R['prefixes'] if e['per_prefix'][n]['unsettled']],
            descriptives={k: R['descriptives'][k] for k in ('q_old', 'q_offer', 'd_base', 'U', 'retention_of_evicted')},
            immediate=R['descriptives']['immediate'],
            pre_write_diff=list(R['descriptives']['pre_write_diff'].values()),
            small=R['descriptives']['pre_write_small_diff'],
            protection=[v['n'] for v in R['descriptives']['protection'].values()],
            protection_checked=[v['checked'] for v in R['descriptives']['protection'].values()],
            evict_overlap=list(R['descriptives']['evict_overlap'].values()),
            twin_identical=any(R['descriptives']['twin_identical'].values()),
            checks_all_ok=R['checks_all_ok'], costs=R['costs'])

    # contrasts with KEEP and state shifts (figure and text)
    mu = G.mean(-1)                                                         # 32 x 2 x 3
    dcon = {a: (mu[:, :, i] - mu[:, :, 0]).tolist() for i, a in ((1, 'A'), (2, 'B'))}
    d = mu[:, 0, :] - mu[:, 1, :]                                           # state differences d(a)
    common = mu.mean(1)
    srt = np.sort(common, axis=1)
    out['contrasts'] = dcon
    out['state_shift'] = dict(d_keep_min=float(d[:, 0].min()), d_keep_max=float(d[:, 0].max()),
                              d_spread_max=float((d.max(1) - d.min(1)).max()),
                              best_gap_min=float((srt[:, 2] - srt[:, 1]).min()),
                              best_gap_max=float((srt[:, 2] - srt[:, 1]).max()),
                              statewise_best_differs=[names[i] for i in range(len(names))
                                                      if int(np.argmax(mu[i, 0])) != int(np.argmax(mu[i, 1]))])
    m_hat = [(mu[i, 0].max() + mu[i, 1].max()) / 2 - common[i].max() for i in range(len(names))]
    out['m_hat_dev25'] = float(m_hat[names.index('dev-25')])

    # out-of-plan: three selection rules, cross-fitted over futures
    tr = three_rules(G)
    per = tr['per_prefix']
    r = {k: float(v.mean()) for k, v in per.items()}
    c21, c32 = per[2] - per[1], per[3] - per[2]
    boot = three_rules_boot(G, N_BOOT, SEED)
    out['three_rules'] = dict(
        rule1=r[1], rule2=r[2], rule3=r[3], d21=r[2] - r[1], d32=r[3] - r[2], **boot,
        rule1_picks=[p['rule1'] for p in tr['picks']],
        d21_pos=int((c21 > 1e-12).sum()), d21_zero=int((np.abs(c21) <= 1e-12).sum()), d21_neg=int((c21 < -1e-12).sum()),
        d32_pos=int((c32 > 1e-12).sum()), d32_zero=int((np.abs(c32) <= 1e-12).sum()), d32_neg=int((c32 < -1e-12).sum()),
        d32_nonzero={names[i]: float(c32[i]) for i in range(len(names)) if abs(c32[i]) > 1e-12},
        rule2_A_share=[float(np.mean([a == 'A' for a in p['rule2']])) for p in tr['picks']],
        rule2_B_both=[names[i] for i in range(len(names))
                      if all(p['rule2'][i] == 'B' for p in tr['picks'])],
        rule3_differs=[names[i] for i in range(len(names))
                       if any(p['rule3'][i][s] != p['rule2'][i] for p in tr['picks'] for s in (0, 1))],
        n_boot=N_BOOT, seed=SEED)

    man = js(P3 / 'capacity' / 'data' / 'roles' / 'manifest.json')
    out['data'] = dict(rows=man['rows'], windows=man['windows'], exposed_subjects=man['exposure']['subjects'],
                       exposed_keys=man['exposure']['keys'], exposed_texts=man['exposure']['texts'],
                       kept=man['eligibility']['kept'], components=man['components'],
                       pool_min=man['prefix_pool_rows']['dev']['min'], pool_max=man['prefix_pool_rows']['dev']['max'])
    return out


# ---- blind known-truth test ------------------------------------------------------------------------------------------
def blind() -> dict:
    r1 = js(P3 / 'e1_blind' / 'runs' / 'blind_001' / 'results.json')
    r2 = js(P3 / 'e1_blind' / 'runs' / 'blind_002' / 'results.json')
    x2 = js(P3 / 'e1_blind' / 'runs' / 'blind_002' / 'extra.json')
    rows = r1['conditions'] + r2['conditions']

    def find(scale, design, f, t):
        for c in rows:
            if c['scale'] == scale and c['design'] == design and c['f'] == f and abs(c['target'] - t) < 1e-12:
                return c
        raise KeyError((scale, design, f, t))

    out = dict(checks=dict(first=r1['checks'], second=r2['checks']),
               scales={k: dict(n_prefix=v['n_prefix'], n_fut=v['n_fut'], pool_size=v['pool_size'])
                       for k, v in {**r1['scales'], **r2['scales']}.items()})
    out['at_0012'] = {f'{s}|{f}': dict(stop=find(s, 'sym', f, 0.012)['stop']['p'],
                                        stop_lo=find(s, 'sym', f, 0.012)['stop']['lo'],
                                        stop_hi=find(s, 'sym', f, 0.012)['stop']['hi'],
                                        cover=find(s, 'sym', f, 0.012)['cover']['p'])
                      for s in ('mlp', 'qwen', 'qwen32') for f in (0.8, 0.3, 0.1)}
    above = (0.012, 0.015, 0.02)
    rng = {}
    for s in ('mlp', 'qwen', 'qwen32'):
        for f in (0.8, 0.3, 0.1):
            for design in ('sym', 'main', 'both'):
                ds = ('sym', 'main') if design == 'both' else (design,)
                v = [find(s, d_, f, t)['stop']['p'] for d_ in ds for t in above]
                c = [find(s, d_, f, t)['cover']['p'] for d_ in ds for t in above]
                rng[f'{s}|{f}|{design}'] = dict(stop_min=min(v), stop_max=max(v), cover_min=min(c), cover_max=max(c))
        allv = [find(s, d_, f, t)['stop']['p'] for d_ in ('sym', 'main') for f in (0.8, 0.3, 0.1) for t in above]
        allc = [find(s, d_, f, t)['cover']['p'] for d_ in ('sym', 'main') for f in (0.8, 0.3, 0.1) for t in above]
        rng[f'{s}|all'] = dict(stop_max=max(allv), cover_min=min(allc))
    out['ranges'] = rng
    ex = find('qwen', 'sym', 0.1, 0.012)
    out['example_8'] = dict(miss=ex['miss']['k'], reps=ex['reps'], stop_given_miss=ex['stop_given_miss']['p'],
                            stop_given_hit=ex['stop_given_hit']['p'], hits=ex['stop_given_hit']['n'])
    out['short_cover_32'] = [(c['design'], c['f'], c['target'], c['cover']['p']) for c in r2['conditions']
                             if c['target'] > 0.01 and c['cover']['hi'] < 0.95]
    out['mlp_boundary'] = {f: dict(undecided=find('mlp', 'sym', f, 0.0075)['undecided']['p'],
                                   stop=find('mlp', 'sym', f, 0.0075)['stop']['p']) for f in (0.8, 0.3, 0.1)}
    null32 = [c for c in x2['conditions'] if c['scale'] == 'qwen32' and c['design'] == 'null'][0]
    out['null32_upper'] = null32['upper_all']
    out['binomial'] = x2['binomial_upper_reversal_share_if_none_seen']
    out['miss'] = {n: 0.9 ** n for n in (8, 32, 64)}
    out['miss30_8'] = 0.7 ** 8
    out['n_conditions'] = dict(first=len(r1['conditions']), second=len(r2['conditions']))
    return out


# ---- figures --------------------------------------------------------------------------------------------------------
def style(ax):
    ax.grid(color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    for side in ('left', 'bottom'):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=MUTED, labelcolor=INK2, labelsize=7, length=0)


def fig_state_effects(m: dict, c: dict, path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.75), gridspec_kw=dict(width_ratios=[1.2, 1, 1]))
    # (a) MLP spread of the three actions after the step-8 choice
    for key, col, lab in (('steps_main', BLUE, 'Main environment'), ('steps_v1', ORANGE, 'Variant V1')):
        s = m[key]
        x = np.array(s['steps'])
        ax[0].fill_between(x, s['spread_q25'], s['spread_q75'], color=col, alpha=0.15, lw=0)
        ax[0].plot(x, s['spread_median'], color=col, lw=2, label=lab)
    ax[0].set_xlabel('Step after the choice at step 8', color=INK2, fontsize=7.5)
    ax[0].set_ylabel('Spread of the three actions (max − min)', color=INK2, fontsize=7.5)
    ax[0].set_title('(a) MLP: action spread fades', color=INK1, fontsize=8.5, loc='left')
    ax[0].set_xticks([8, 12, 16, 20, 24])
    ax[0].set_ylim(bottom=0)
    ax[0].legend(frameon=False, fontsize=7, labelcolor=INK2, loc='upper right')
    style(ax[0])

    from matplotlib.ticker import MaxNLocator

    def scatter(axis, pts_a, pts_b, title, lim):
        a, b = np.array(pts_a), np.array(pts_b)
        lo, hi = lim
        axis.plot([lo, hi], [lo, hi], color=AXIS, lw=1, zorder=1)
        axis.axhline(0, color=GRID, lw=0.8, zorder=0)
        axis.axvline(0, color=GRID, lw=0.8, zorder=0)
        axis.scatter(a[:, 0], a[:, 1], s=11, color=BLUE, edgecolors='white', linewidths=0.5, zorder=3, label='Write A')
        axis.scatter(b[:, 0], b[:, 1], s=11, color=ORANGE, marker='s', edgecolors='white', linewidths=0.5, zorder=3,
                     label='Write B')
        axis.set_xlim(lo, hi)
        axis.set_ylim(lo, hi)
        axis.set_aspect('equal')
        axis.xaxis.set_major_locator(MaxNLocator(4))
        axis.yaxis.set_major_locator(MaxNLocator(4))
        axis.set_title(title, color=INK1, fontsize=8.5, loc='left')
        axis.set_xlabel('Effect vs keep, state 0', color=INK2, fontsize=7.5)
        axis.set_ylabel('Effect vs keep, state 1', color=INK2, fontsize=7.5)
        style(axis)

    def lims(*arrs):
        v = np.concatenate([np.array(x).ravel() for x in arrs])
        pad = 0.08 * (v.max() - v.min())
        return v.min() - pad, v.max() + pad

    lim_m = lims(m['contrasts_main']['A'], m['contrasts_main']['B'])
    scatter(ax[1], m['contrasts_main']['A'], m['contrasts_main']['B'], '(b) MLP, 64 confirm families', lim_m)
    cA = np.array(c['contrasts']['A']); cB = np.array(c['contrasts']['B'])
    scatter(ax[2], cA, cB, '(c) Memory, 32 dev prefixes', lims(cA, cB))
    ax[2].legend(frameon=False, fontsize=7, labelcolor=INK2, loc='lower right')
    fig.tight_layout(w_pad=1.5)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(BUILD / (path.stem + '.png'), dpi=150, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def fig_stop_curves(path: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'pdf.fonttype': 42})
    r1 = js(P3 / 'e1_blind' / 'runs' / 'blind_001' / 'results.json')
    r2 = js(P3 / 'e1_blind' / 'runs' / 'blind_002' / 'results.json')
    rows = r1['conditions'] + r2['conditions']
    scales = {**r1['scales'], **r2['scales']}
    targets = (0.0025, 0.005, 0.0075, 0.010, 0.012, 0.015, 0.020)
    series = {0.8: (BLUE, 'o', '80% of prefixes, small reversals'),
              0.3: (ORANGE, 's', '30% of prefixes, medium reversals'),
              0.1: (GREEN, '^', '10% of prefixes, large reversals')}
    titles = dict(mlp='MLP: 64 families \u00d7 16 futures', qwen='Memory: 8 prefixes \u00d7 4 futures',
                  qwen32='Memory: 32 prefixes \u00d7 4 futures')

    def find(scale, design, f, t):
        for c in rows:
            if c['scale'] == scale and c['design'] == design and c['f'] == f and abs(c['target'] - t) < 1e-12:
                return c
        raise KeyError

    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True)
    for ax, scale in zip(axes, ('mlp', 'qwen', 'qwen32')):
        null = find(scale, 'null', 0.0, 0.0)
        n = scales[scale]['n_prefix']
        for f, (col, mk, lab) in series.items():
            pts = [null] + [find(scale, 'sym', f, t) for t in targets]
            x = np.array((0.0,) + targets)
            y = np.array([p['stop']['p'] for p in pts])
            ax.plot(x, y, color=col, lw=1.8, label=lab, zorder=3)
            ax.vlines(x, [p['stop']['lo'] for p in pts], [p['stop']['hi'] for p in pts], color=col, lw=0.9, zorder=2)
            ax.scatter(x[1:], y[1:], s=18, marker=mk, color=col, edgecolors='white', linewidths=1, zorder=4)
            miss = (1 - f) ** n
            if miss >= 0.01:
                ax.hlines(miss, targets[0], targets[-1], color=col, lw=0.9, linestyles=(0, (1, 2)), zorder=1)
                label = f'miss probability ${1 - f:g}^{{{n}}}$ = {miss:.2f}'
                if miss < 0.1:
                    label = label.replace(' $', '\n$')
                ax.text(targets[-1], miss + (0.025 if miss > 0.1 else 0.045), label, color=INK2,
                        fontsize=6.5, ha='right', va='bottom')
        ax.scatter([0.0], [null['stop']['p']], s=20, marker='D', color=MUTED, edgecolors='white', linewidths=1,
                   zorder=5, label='Null control (margin 0)')
        ax.axvline(0.01, color=AXIS, lw=1, zorder=1)
        ax.text(0.0102, 1.03, 'threshold 0.01', color=INK2, fontsize=6.5, ha='left', va='bottom')
        ax.set_title(titles[scale], color=INK1, fontsize=8.5, loc='left')
        ax.set_xlim(-0.0008, 0.0208)
        ax.set_ylim(-0.02, 1.1)
        ax.set_xticks([0, 0.005, 0.01, 0.015, 0.02])
        ax.set_xticklabels(['0', '0.005', '0.010', '0.015', '0.020'])
        ax.set_xlabel('True mean margin (net-utility units)', color=INK2, fontsize=7.5)
        style(ax)
        ax.grid(axis='x', visible=False)
    axes[0].set_ylabel('Probability of a STOP verdict', color=INK2, fontsize=7.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='upper center', ncol=2, frameon=False, fontsize=7, labelcolor=INK2,
               bbox_to_anchor=(0.5, 1.0), columnspacing=1.5, handlelength=1.8)
    fig.tight_layout(rect=(0, 0, 1, 0.86), w_pad=1.0)
    fig.savefig(path, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(BUILD / (path.stem + '.png'), dpi=150, bbox_inches='tight', pad_inches=0.04)
    plt.close(fig)


def main():
    BUILD.mkdir(parents=True, exist_ok=True)
    FIG.mkdir(parents=True, exist_ok=True)
    m, c, b = mlp(), capacity(), blind()
    out = dict(mlp=m, capacity=c, blind=b, mir=mir(), addon=addon())
    (BUILD / 'numbers.json').write_text(json.dumps(CA.jsonable(out), indent=1, ensure_ascii=False) + '\n',
                                        encoding='utf-8', newline='\n')
    fig_state_effects(m, c, FIG / 'fig_state_effects.pdf')
    fig_stop_curves(FIG / 'fig_stop_curves.pdf')
    t = c['three_rules']
    print('three rules', round(t['rule1'], 5), round(t['rule2'], 5), round(t['rule3'], 5),
          'd21', round(t['d21'], 5), [round(x, 5) for x in t['d21_ci']],
          'd32', round(t['d32'], 5), [round(x, 5) for x in t['d32_ci']])
    print('d21 pos/zero/neg', t['d21_pos'], t['d21_zero'], t['d21_neg'], 'd32 pos/zero/neg', t['d32_pos'],
          t['d32_zero'], t['d32_neg'], t['d32_nonzero'])
    print('mlp consistency', m['steps_main']['max_consistency_error'], m['steps_v1']['max_consistency_error'])
    print('mlp spread main', [round(x, 4) for x in m['steps_main']['spread_median']])
    print('mlp spread v1', [round(x, 4) for x in m['steps_v1']['spread_median']])
    print('mlp inter main', [round(x, 5) for x in m['steps_main']['inter_median']])
    print('state shift', c['state_shift'])


if __name__ == '__main__':
    main()
