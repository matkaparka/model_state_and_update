"""Integrity checks shared by miniImageNet workers and the locked confirmation analysis."""
from __future__ import annotations

import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import mir_data as md

HERE = Path(__file__).resolve().parent
REGISTERED_FREEZE = HERE / 'confirm_freeze.json'
CONFIRM_CONFIG = dict(set='mini-confirm', spec='mini', lr=0.1, nf=20, batch=10, replay=10,
                      cand=25, mem=10000, updates=3, flip_p=0.5, fork_tasks=[4, 9, 14, 19],
                      ckpts=[40, 110, 180], futures=4, window=10, eval_batch=500,
                      secondary_updates=10, public_order='checkpoint_permutation')
PROTOCOL_FILES = ('PLAN_CONFIRM.md', 'mir_run.py', 'mir_core.py', 'mir_data.py', 'mir_analysis.py',
                  'mir_confirm.py', 'data/mini_source.json')
STREAM_NAMES = tuple(f'stream_{i:02d}.json.gz' for i in range(15))
SHA256 = re.compile(r'[0-9a-f]{64}')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_stream(path: Path) -> dict:
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        return json.load(stream)


def protocol_digests() -> dict:
    return {f: hashlib.sha256((HERE / f).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
            for f in PROTOCOL_FILES}


def confirmation_provenance(info_path: Path, npz_path: Path | None = None, *, registered_freeze: Path | None = None,
                            run_freeze: Path | None = None) -> dict:
    """Bind the processed data to the pinned source records and, on each worker, the actual binary input."""
    anchor = REGISTERED_FREEZE if registered_freeze is None else registered_freeze
    require(anchor.is_file(), f'missing registered confirmation freeze: {anchor}')
    anchor_bytes = anchor.read_bytes().replace(b'\r\n', b'\n')
    if run_freeze is not None:
        require(not anchor.resolve().is_relative_to(run_freeze.parent.resolve()) and not anchor.samefile(run_freeze),
                'the registered freeze must be held independently of the result directory')
        require(run_freeze.read_bytes().replace(b'\r\n', b'\n') == anchor_bytes,
                'result freeze differs from the independently registered freeze')
    frozen = json.loads(anchor_bytes)['files']
    protocol = protocol_digests()
    for f, digest in protocol.items():
        require(frozen.get(f'pause3/mir/{f}') == digest, f'frozen protocol differs from local checkout: {f}')
    info = json.loads(info_path.read_text(encoding='utf-8'))
    source = json.loads(md.MINI_SOURCE.read_text(encoding='utf-8'))
    require(info['source'] == {k: source[k] for k in ('repo', 'revision')}, 'unexpected miniImageNet source')
    require(info['files_checked'] == [{k: f[k] for k in ('path', 'sha256')} for f in source['files']],
            'prepared parquet digests differ from the pinned source')
    require(info['per_class'] == {'train': 480, 'test': 120}, 'incorrect miniImageNet split')
    classes = sorted(c for part in ('train', 'val', 'test') for c in source['ravi_larochelle_classes'][part])
    require(info['classes'] == classes, 'prepared classes differ from the pinned source')
    # PLAN_CONFIRM §1 amendment: exact duplicates are removed before the 480/rest split; recompute each class's loss.
    dd = info['dedup']
    require(dd['rule'] == md.DEDUP_RULE, 'unexpected de-duplication rule')
    expected = {c: 0 for c in range(len(classes))}
    for w in dd['within_class']:
        require(SHA256.fullmatch(w['sha256']) and w['copies'] >= 2, 'invalid within-class duplicate record')
        expected[w['cls']] += w['copies'] - 1
    for x in dd['cross_class']:
        require(SHA256.fullmatch(x['sha256']) and len(x['copies']) >= 2, 'invalid cross-class duplicate record')
        for c, n in x['copies'].items():
            expected[int(c)] += n
    require({str(c): n for c, n in expected.items() if n} == dd['removed_per_class'],
            'removed images disagree with the duplicate records')
    require(info['test_counts'] == [120 - expected[c] for c in range(len(classes))] and
            all(0 < n <= 120 for n in info['test_counts']), 'test counts disagree with the de-duplication record')
    arrays = info['arrays']
    require(set(arrays) == {'x_train', 'y_train', 'x_test', 'y_test'}, 'incomplete prepared array digests')
    require(all(SHA256.fullmatch(v) for v in [info['npz_sha256'], *arrays.values()]), 'invalid data digest')
    if npz_path is not None:
        require(md.sha256_file(npz_path) == info['npz_sha256'], 'actual mini.npz digest differs from mini_info.json')
    return dict(registered_freeze_sha256=hashlib.sha256(anchor_bytes).hexdigest(), protocol_sha256=protocol,
                data_npz_sha256=info['npz_sha256'], data_arrays_sha256=arrays)


def validate_scores(scores):
    for score in scores:
        require(all(isinstance(score[k], (float, int)) and 0 <= score[k] <= 1 for k in ('main', 'old', 'cur')),
                'invalid or missing endpoint accuracy')
        require(math.isclose(score['main'], (score['old'] + score['cur']) / 2, abs_tol=1e-12),
                'main score disagrees with the two class scores')


def validate_checkpoint(c, cfg):
    batches, roles = c['batches'], c['role_index']
    n = len(batches)
    expected_roles = {'pick0': c['picks'][0], 'pick1': c['picks'][1], 'public': c['public'], 'random': c['random']}
    require(set(roles) == set(expected_roles) and set(roles.values()) == set(range(n)),
            'incomplete replay roles or unmapped batch')
    require(len(set(c['cand'])) == len(c['cand']) == cfg['cand'], 'incorrect candidate pool')
    require(all(len(set(batch)) == len(batch) == cfg['replay'] and set(batch) <= set(c['cand']) for batch in batches)
            and len({tuple(sorted(batch)) for batch in batches}) == n, 'incorrect or duplicate replay batch')
    for role, batch in expected_roles.items():
        require(sorted(batch) == sorted(batches[roles[role]]), 'role points to the wrong replay batch')
    expected_updates = cfg['updates'] * (cfg['window'] + 1)
    require(c['updates_per_branch'] == expected_updates, 'incorrect follow-up horizon')
    require(SHA256.fullmatch(c['record_sha256']), 'invalid public history digest')
    require(len(c['mir_ms']) == 2 and all(math.isfinite(ms) and ms >= 0 for ms in [*c['mir_ms'], c['public_ms']]),
            'invalid per-checkpoint retrieval times')
    require(all(0 <= c[k] <= 1 for k in ('twin_disagreement', 'jaccard')) and
            all(-1 <= c[k] <= 1 for k in ('twin_main_gap', 'spearman')) and isinstance(c['identical'], bool),
            'invalid paired state diagnostics')
    require(len(c['pre']) == 2, 'missing twin before decision')
    validate_scores(c['pre'])
    for field in ('immediate', 'after10', 'window'):
        matrix = c[field]
        require(len(matrix) == 2 and all(len(row) == n for row in matrix), f'{field}: missing state or batch')
        for row in matrix:
            if field == 'immediate':
                validate_scores(row)
            else:
                for futures in row:
                    require(len(futures) == cfg['futures'], f'{field}: incorrect future count')
                    validate_scores(futures)


def validate_stream(record: dict, expected_id: int, provenance: dict, expected_config: dict) -> None:
    """A completed stream is reusable only for its own frozen protocol, data and full checkpoint grid."""
    name = f'mini-confirm-{expected_id}'
    require(expected_id in range(15) and record['stream'] == expected_id and record['name'] == name,
            f'incorrect confirmation stream identity: expected {name}')
    require(record['config'] == expected_config, f'{name}: stream config differs from frozen settings')
    require(record['provenance'] == provenance, f'{name}: protocol or data fingerprint mismatch')
    require(record['init_seed'] == md.seed_int(name, 'init') and record['tasks'] == md.stream_tasks(md.MINI, name),
            f'{name}: incorrect initialization seed or task order')
    arms = record['arms']
    require(set(arms) == {'ER', 'ER-C', 'MIR'}, f'{name}: missing full-stream arms')
    require(len({a['memory_sha256'] for a in arms.values()}) == 1 and
            SHA256.fullmatch(arms['MIR']['memory_sha256']), f'{name}: inconsistent final reservoirs')
    for a in arms.values():
        require(all(0 <= a[k] <= 1 for k in ('final_acc', 'forgetting')), f'{name}: invalid arm summary')
        require(all(math.isfinite(v) and v >= 0 for v in (a['seconds'], a['select_ms']['mean'])),
                f'{name}: invalid full-stream timing')
    expected = {(t, j) for t in expected_config['fork_tasks'] for j in expected_config['ckpts']}
    actual = [(c['task'], c['step']) for c in record['forks']]
    require(len(actual) == len(expected) and set(actual) == expected, f'{name}: incomplete or duplicate checkpoints')
    for c in record['forks']:
        validate_checkpoint(c, expected_config)


def validated_streams(run_dir: Path, registered_freeze: Path | None = None) -> list:
    """Fail before calculating any estimate if a stream, digest or planned measurement is missing."""
    paths = {p.name for p in run_dir.glob('stream_*.json.gz')}
    require(paths == set(STREAM_NAMES), f'expected stream_00 through stream_14; found {len(paths)} file(s), '
            f'missing {sorted(set(STREAM_NAMES) - paths)}, unexpected {sorted(paths - set(STREAM_NAMES))}')
    manifest = json.loads((run_dir / 'manifest.json').read_text(encoding='utf-8'))
    required = {*STREAM_NAMES, 'mini_info.json', 'confirm_freeze.json', 'run_times.json'}
    require(set(manifest) == required, 'incomplete or unexpected confirmation manifest entries')
    for f in sorted(required):
        require(md.sha256_file(run_dir / f) == manifest[f], f'manifest mismatch: {f}')
    provenance = confirmation_provenance(run_dir / 'mini_info.json', registered_freeze=registered_freeze,
                                         run_freeze=run_dir / 'confirm_freeze.json')
    records = []
    for i, f in enumerate(STREAM_NAMES):
        record = read_stream(run_dir / f)
        validate_stream(record, i, provenance, CONFIRM_CONFIG)
        records.append(record)
    return records
