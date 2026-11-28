"""A1 E2 (mlp/addon/PLAN_A1.md §6): the two-level ridge selector of 实验设计.md §5 E2, fitted on E2 development
families and frozen on the confirmation families; four arms scored on the evaluator's counterfactual matrix.

Level 1 (one model per write action): features -> the action's immediate change in (q_A, q_B) at step 8.
Level 2 (one model per action): (level-1 prediction, priority) -> (q_A, q_B, d_A, d_B) at step 8 + L*; trained on
family-out cross-fitted level-1 predictions. The selector takes the action with the largest predicted J (ties: keep,
A, B). Ridge penalties from {0.1, 1, 10, 100} by family-grouped cross-validation; features standardised on the
development families.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import a1_env as E  # noqa: E402
import p3m_core as C  # noqa: E402

ALPHAS = (0.1, 1.0, 10.0, 100.0)
FOLDS = 8
LAM = 0.001
TIE = (C.K, C.A, C.B)
ARMS = ('real', 'swapped', 'output_only', 'public')
FEATURE_OF = dict(real='readout', swapped='readout', output_only='readout_out', public='public')


class Ridge:
    """Standardised multi-output ridge with an unpenalised intercept."""

    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, Y):
        X, Y = np.asarray(X, float), np.asarray(Y, float)
        self.mx, self.sx = X.mean(0), X.std(0)
        self.sx[self.sx == 0] = 1.0
        Z = (X - self.mx) / self.sx
        self.my = Y.mean(0)
        A = Z.T @ Z + self.alpha * np.eye(Z.shape[1])
        self.w = np.linalg.solve(A, Z.T @ (Y - self.my))
        return self

    def predict(self, X):
        return self.my + ((np.asarray(X, float) - self.mx) / self.sx) @ self.w


def folds_of(groups):
    return np.asarray(groups) % FOLDS


def choose_alpha(X, Y, groups) -> float:
    f = folds_of(groups)
    best, best_err = None, np.inf
    for alpha in ALPHAS:
        err = 0.0
        for k in range(FOLDS):
            tr, te = f != k, f == k
            if not te.any() or not tr.any():
                continue
            err += float(((Ridge(alpha).fit(X[tr], Y[tr]).predict(X[te]) - Y[te]) ** 2).sum())
        if err < best_err - 1e-15:
            best, best_err = alpha, err
    return best


def crossfit(X, Y, groups, alpha):
    f = folds_of(groups)
    out = np.zeros_like(np.asarray(Y, float))
    for k in range(FOLDS):
        tr, te = f != k, f == k
        if te.any():
            out[te] = Ridge(alpha).fit(X[tr], Y[tr]).predict(X[te])
    return out


def state_table(fams: list, L: int, feature: str) -> dict:
    """One row per (family, state): features, the partner's features, priority, immediate changes, end values."""
    rows = dict(fid=[], s=[], X=[], X_partner=[], p=[], imm=[], end=[])
    for fm in fams:
        feats = fm[feature] if feature != 'public' else [fm['public'], fm['public']]
        for s in (0, 1):
            rows['fid'].append(fm['fid'])
            rows['s'].append(s)
            rows['X'].append(feats[s])
            rows['X_partner'].append(feats[1 - s])
            rows['p'].append(fm['p'])
            rows['imm'].append(fm['immediate'][s])
            rows['end'].append(fm['end'][str(L)][s])
    return {k: np.asarray(v, float) for k, v in rows.items()}


class Selector:
    def fit(self, tab: dict):
        g = tab['fid'].astype(int)
        self.l1, self.l2, self.alpha = {}, {}, {}
        cross = {}
        for a in (C.A, C.B):
            Y = tab['imm'][:, a, :]
            al = choose_alpha(tab['X'], Y, g)
            self.l1[a] = Ridge(al).fit(tab['X'], Y)
            self.alpha[f'l1_{a}'] = al
            cross[a] = crossfit(tab['X'], Y, g, al)
        for a in C.ACTIONS:
            X2 = self.l2_inputs(cross.get(a), tab['p'])
            Y = tab['end'][:, a, :]
            al = choose_alpha(X2, Y, g)
            self.l2[a] = Ridge(al).fit(X2, Y)
            self.alpha[f'l2_{a}'] = al
        return self

    @staticmethod
    def l2_inputs(imm_pred, p):
        if imm_pred is None:                                 # keep: no immediate change
            imm_pred = np.zeros((len(p), 2))
        return np.column_stack([imm_pred, p])

    def predict_J(self, X, p, L) -> np.ndarray:
        """Predicted J for each action (columns K order: A, B, K as in C.ACTIONS)."""
        out = np.zeros((len(p), 3))
        for a in C.ACTIONS:
            imm = self.l1[a].predict(X) if a != C.K else None
            q_a, q_b, d_a, d_b = self.l2[a].predict(self.l2_inputs(imm, p)).T
            n_w = 7 + (a != C.K) + L
            out[:, a] = p * q_a + (1 - p) * q_b - (d_a + d_b) / 2 - LAM * n_w
        return out

    def choose(self, X, p, L) -> np.ndarray:
        J = self.predict_J(X, p, L)
        out = []
        for row in J:
            best = None
            for a in TIE:
                if best is None or row[a] > row[best]:
                    best = a
            out.append(best)
        return np.asarray(out, int)


def realized(fams: list, L: int) -> dict:
    """Evaluator's matrix at L: mean over futures of G (lambda 0.001) and of d_A, d_B per (family, state, action)."""
    out = {}
    for fm in fams:
        rows = fm['rows'][str(L)]
        nk = max(r['k'] for r in rows) + 1
        G = np.zeros((2, 3))
        D = np.zeros((2, 3, 2))
        for r in rows:
            G[r['s'], r['a']] += r['G'][str(LAM)] / nk
            D[r['s'], r['a']] += np.array([r['d_A'], r['d_B']]) / nk
        out[fm['fid']] = (G, D)
    return out


def readout_cost_units(fam_split=E.SPLIT['e2dev'], fid=0, source='S3', width=8, reps=2000) -> dict:
    """PLAN §6.2: one anchor-batch forward in units of one standard write, timed on this CPU."""
    fam = E.make_fam(fam_split, fid, E.Learner(source, width))
    th = E.init_theta(fam, 0)
    X, y = E.stream_batch(fam, C.PREFIX, 1, C.A)
    t0 = time.perf_counter()
    for _ in range(reps):
        E.readout(fam, th)
    t_read = (time.perf_counter() - t0) / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        E.write(fam, th, C.A, X, y, bit=0)
    t_write = (time.perf_counter() - t0) / reps
    return dict(read_s=t_read, write_s=t_write, units=t_read / t_write)


def t_lower(x, level):
    x = np.asarray(x, float)
    q = stats.t.ppf(level, len(x) - 1)
    return float(x.mean() - q * x.std(ddof=1) / np.sqrt(len(x)))


def t_two_sided(x, level):
    x = np.asarray(x, float)
    q = stats.t.ppf(1 - (1 - level) / 2, len(x) - 1)
    m, se = float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x)))
    return [m - q * se, m + q * se]


def run_e2(dev: list, conf: list, L: int, m_hat: float, cost_units: float) -> dict:
    """Fit the three selectors on the development families; score the four arms on the confirmation families."""
    fitted, choices = {}, {}
    for arm, feat in (('real', 'readout'), ('output_only', 'readout_out'), ('public', 'public')):
        fitted[arm] = Selector().fit(state_table(dev, L, feat))
    fitted['swapped'] = fitted['real']
    mats = realized(conf, L)
    per_family = {arm: [] for arm in ARMS}
    dmg = []
    changed = []
    action_counts = {arm: [0, 0, 0] for arm in ARMS}
    for arm in ARMS:
        tab = state_table(conf, L, FEATURE_OF[arm])
        X = tab['X_partner'] if arm == 'swapped' else tab['X']
        ch = fitted[arm].choose(X, tab['p'], L)
        choices[arm] = ch
        cost = 0.0 if arm == 'public' else LAM * cost_units
        for i in range(0, len(ch), 2):
            fid = int(tab['fid'][i])
            G, D = mats[fid]
            per_family[arm].append(np.mean([G[s, ch[i + s]] for s in (0, 1)]) - cost)
            if arm == 'real':
                dmg.append(np.mean([D[s, ch[i + s]] for s in (0, 1)], axis=0))
        for a in ch:
            action_counts[arm][a] += 1
    changed = float(np.mean(choices['real'] != choices['swapped']))
    best_common = [float(np.max(mats[fm['fid']][0].mean(0))) for fm in conf]
    oracle = [float(np.mean(mats[fm['fid']][0].max(1))) for fm in conf]
    v = {a: np.asarray(x) for a, x in per_family.items()}
    d = dict(real_minus_swapped=v['real'] - v['swapped'], real_minus_public=v['real'] - v['public'],
             real_minus_output_only=v['real'] - v['output_only'])
    simult = {k: t_two_sided(d[k], 1 - 0.05 / 2) for k in ('real_minus_swapped', 'real_minus_public')}
    dmg = np.asarray(dmg)
    dmg_upper = [float(dmg[:, j].mean() + stats.t.ppf(0.95, len(dmg) - 1) * dmg[:, j].std(ddof=1) / np.sqrt(len(dmg)))
                 for j in (0, 1)]
    holds = (simult['real_minus_swapped'][0] > 0 and simult['real_minus_public'][0] > 0.01 and
             max(dmg_upper) <= 0.05)
    return dict(L=L, cost_units=cost_units, alphas={a: fitted[a].alpha for a in ('real', 'output_only', 'public')},
                means={a: float(x.mean()) for a, x in v.items()},
                diffs={k: dict(mean=float(x.mean()), t95=t_two_sided(x, 0.95)) for k, x in d.items()},
                simultaneous95=simult, real_damage_upper=dmg_upper, e2_holds=bool(holds),
                choice_changed_by_swap=changed, action_counts=action_counts,
                best_common_mean=float(np.mean(best_common)), oracle_mean=float(np.mean(oracle)),
                realization=float((v['real'].mean() - np.mean(best_common)) / m_hat) if m_hat else None,
                per_family={a: x.tolist() for a, x in v.items()})
