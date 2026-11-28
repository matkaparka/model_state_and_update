"""Synthetic miniImageNet result contracts. No external images or GPU are used."""
import gzip
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mir_analysis as analysis  # noqa: E402
import mir_confirm as cf  # noqa: E402
import mir_data as md  # noqa: E402


def write_json(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def registered(tmp_path, monkeypatch):
    anchor = tmp_path / 'registry' / 'original.json'
    anchor.parent.mkdir()
    files = {f'pause3/mir/{f}': digest for f, digest in cf.protocol_digests().items()}
    # The full registered freeze also covers files outside the analysis module's scientific subset.
    files['pause3/cloud/mirc_host_run.sh'] = 'a' * 64
    write_json(anchor, {'files': files})
    monkeypatch.setattr(cf, 'REGISTERED_FREEZE', anchor)
    return anchor


def sample_provenance(root):
    source = json.loads(md.MINI_SOURCE.read_text(encoding='utf-8'))
    npz = root / 'mini.npz'
    npz.write_bytes(b'synthetic processed data')
    files = [{k: f[k] for k in ('path', 'sha256')} for f in source['files']]
    info = dict(source={k: source[k] for k in ('repo', 'revision')}, files_checked=files,
                classes=sorted(c for part in ('train', 'val', 'test') for c in source['ravi_larochelle_classes'][part]),
                per_class={'train': 480, 'test': 120}, test_counts=[120] * 100,
                dedup=dict(rule=md.DEDUP_RULE, within_class=[], cross_class=[], removed_per_class={}),
                npz_sha256=md.sha256_file(npz),
                arrays={k: '1' * 64 for k in ('x_train', 'y_train', 'x_test', 'y_test')})
    write_json(root / 'mini_info.json', info)
    return cf.confirmation_provenance(root / 'mini_info.json', npz)


def checkpoint(t, j):
    batches = [list(range(n, n + 10)) for n in range(4)]
    def score(s, d, diff):
        old, cur = (0.4, 0.6) if s != d else (0.4 + diff, 0.6 + diff)
        return dict(old=old, cur=cur, main=(old + cur) / 2)
    def window(diff):
        return [[[score(s, d, diff) for _ in range(4)] for d in range(4)] for s in range(2)]
    return dict(task=t, step=j, record_sha256='a' * 64, cand=list(range(25)), batches=batches,
                picks=batches[:2], public=batches[2], random=batches[3], role_index=dict(pick0=0, pick1=1, public=2, random=3),
                pre=[score(0, 0, 0), score(1, 1, 0)], immediate=[[score(s, d, .02) for d in range(4)] for s in range(2)],
                after10=window(.01), window=window(.001), mir_ms=[1., 2.], public_ms=.1, jaccard=.2,
                identical=False, spearman=.4, twin_disagreement=.03, twin_main_gap=.01, updates_per_branch=33)


def record(i, provenance):
    cfg = cf.CONFIRM_CONFIG
    name = f'mini-confirm-{i}'
    arms = {a: dict(final_acc=acc, forgetting=.2, select_ms={'mean': 1.}, seconds=.5, memory_sha256='c' * 64)
            for a, acc in [('MIR', .5), ('ER', .48), ('ER-C', .49)]}
    return dict(stream=i, name=name, init_seed=md.seed_int(name, 'init'), tasks=md.stream_tasks(md.MINI, name),
                config=dict(cfg), provenance=provenance, arms=arms,
                forks=[checkpoint(t, j) for t in cfg['fork_tasks'] for j in cfg['ckpts']])


def make_manifest(root):
    names = [*cf.STREAM_NAMES, 'mini_info.json', 'confirm_freeze.json', 'run_times.json']
    write_json(root / 'manifest.json', {f: md.sha256_file(root / f) for f in names})


@pytest.fixture
def complete(tmp_path, registered):
    run_dir = tmp_path / 'run'
    run_dir.mkdir()
    provenance = sample_provenance(run_dir)
    (run_dir / 'confirm_freeze.json').write_bytes(registered.read_bytes())
    write_json(run_dir / 'run_times.json', {'run_seconds': 30})
    for i, name in enumerate(cf.STREAM_NAMES):
        with gzip.open(run_dir / name, 'wt', encoding='utf-8') as f:
            json.dump(record(i, provenance), f)
    make_manifest(run_dir)
    return run_dir


def test_complete_input_reports_three_fixed_horizons(complete):
    out = analysis.analyze(complete, confirmation=True)
    assert out['endpoints']['primary']['updates'] == 32
    assert out['forks']['checkpoints'] == 180
    for key, expected in [('immediate_main', .02), ('after10_old', .01), ('after10_cur', .01), ('main', .001)]:
        assert out['forks']['summary'][key + ':own-swap']['mean'] == pytest.approx(expected)


def test_confirmation_refuses_partial_input(complete):
    (complete / cf.STREAM_NAMES[-1]).unlink()
    for explicit in (True, False):
        with pytest.raises(ValueError, match='expected stream_00'):
            analysis.analyze(complete, confirmation=explicit)
    assert not (complete / 'analysis.json').exists()


def test_mislabeled_mini_record_does_not_fall_through_to_development(tmp_path):
    row = record(0, {'test': True})
    row['config']['spec'] = 'c10'
    with gzip.open(tmp_path / cf.STREAM_NAMES[0], 'wt', encoding='utf-8') as f:
        json.dump(row, f)
    with pytest.raises(ValueError, match='expected stream_00'):
        analysis.analyze(tmp_path)


def test_confirmation_rejects_stale_manifest_and_freeze(complete):
    path = complete / 'confirm_freeze.json'
    frozen = json.loads(path.read_text(encoding='utf-8'))
    frozen['files']['pause3/cloud/mirc_host_run.sh'] = '0' * 64
    write_json(path, frozen)
    with pytest.raises(ValueError, match='manifest mismatch'):
        cf.validated_streams(complete)
    make_manifest(complete)
    with pytest.raises(ValueError, match='independently registered freeze'):
        cf.validated_streams(complete)


def test_worker_rejects_missing_or_divergent_registered_code(tmp_path, registered):
    anchor = json.loads(registered.read_bytes())
    anchor['files']['pause3/mir/mir_run.py'] = '0' * 64
    write_json(registered, anchor)
    with pytest.raises(ValueError, match='frozen protocol differs'):
        sample_provenance(tmp_path)
    registered.unlink()
    with pytest.raises(ValueError, match='missing registered'):
        sample_provenance(tmp_path)


def test_archive_requires_independent_anchor(complete, registered, monkeypatch):
    monkeypatch.setattr(cf, 'REGISTERED_FREEZE', registered.with_name('absent'))
    with pytest.raises(ValueError, match='missing registered'):
        cf.validated_streams(complete)
    assert len(cf.validated_streams(complete, registered_freeze=registered)) == 15
    with pytest.raises(ValueError, match='held independently'):
        cf.validated_streams(complete, registered_freeze=complete / 'confirm_freeze.json')


@pytest.mark.parametrize('fault', ['wrong_id', 'data', 'config', 'checkpoint', 'missing_twin', 'future', 'role', 'missing_after10'])
def test_individual_result_contract(fault):
    provenance = {'test': True}
    row = record(0, provenance)
    c = row['forks'][0]
    if fault == 'wrong_id':
        row['stream'] = 1
    elif fault == 'data':
        row['provenance'] = {'test': False}
    elif fault == 'config':
        row['config']['window'] = 1
    elif fault == 'checkpoint':
        row['forks'][1] = c
    elif fault == 'missing_twin':
        c['immediate'].pop()
    elif fault == 'future':
        c['after10'][0][1].pop()
    elif fault == 'role':
        c['role_index']['swap'] = 3
    elif fault == 'missing_after10':
        del c['after10']
    with pytest.raises((ValueError, KeyError)):
        cf.validate_stream(row, 0, provenance, cf.CONFIRM_CONFIG)


def test_worker_rejects_wrong_npz(tmp_path, registered):
    sample_provenance(tmp_path)
    (tmp_path / 'mini.npz').write_bytes(b'other data')
    with pytest.raises(ValueError, match='actual mini.npz'):
        cf.confirmation_provenance(tmp_path / 'mini_info.json', tmp_path / 'mini.npz')


def test_component_inferences_do_not_disappear_in_row_three():
    def stats(lo, hi):
        return dict(boot95=[lo, hi], boot_lower_one_sided95=lo, boot_upper_one_sided95=hi)
    forks = {'main:own-public': stats(-.002, .004), 'main:swap-random': stats(-.004, .009),
             'delta_sep': stats(.001, .002), 'main:own-swap': stats(.001, .003)}
    baseline = {'diff': {'MIR-ER': {'t95': [-.001, .004]}}}
    out = analysis.outcome_table(baseline, forks)
    comp = out['components']
    assert out['row'] == 3
    assert comp['own_swap']['practical'] == 'positive_gain_at_threshold_excluded'
    assert comp['own_swap']['direction'] == 'own_higher'
    assert comp['own_best_common']['advantage_detected']
    assert not comp['whole_stream_mir_er']['advantage_detected']
    forks['main:own-swap'] = stats(-.015, -.004)
    forks['delta_sep'] = stats(-.014, -.005)
    comp = analysis.outcome_table(baseline, forks)['components']
    assert comp['own_swap']['direction'] == 'swapped_higher'


def test_provenance_checks_the_deduplication_record(tmp_path, registered):
    """PLAN_CONFIRM §1 amendment: removed images and test counts must follow from the recorded duplicates."""
    sample_provenance(tmp_path)
    info_path = tmp_path / 'mini_info.json'
    info = json.loads(info_path.read_text(encoding='utf-8'))
    info['dedup'] = dict(rule=md.DEDUP_RULE, within_class=[dict(cls=13, sha256='1' * 64, copies=2)],
                         cross_class=[dict(sha256='2' * 64, copies={'59': 1, '68': 1})],
                         removed_per_class={'13': 1, '59': 1, '68': 1})
    counts = [120] * 100
    counts[13] = counts[59] = counts[68] = 119
    info['test_counts'] = counts
    write_json(info_path, info)
    cf.confirmation_provenance(info_path, tmp_path / 'mini.npz')
    info['test_counts'][59] = 120
    write_json(info_path, info)
    with pytest.raises(ValueError, match='test counts'):
        cf.confirmation_provenance(info_path, tmp_path / 'mini.npz')
    info['test_counts'][59] = 119
    info['dedup']['removed_per_class']['68'] = 2
    write_json(info_path, info)
    with pytest.raises(ValueError, match='removed images'):
        cf.confirmation_provenance(info_path, tmp_path / 'mini.npz')
