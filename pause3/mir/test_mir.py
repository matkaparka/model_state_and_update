"""CPU tests for the Pause3 MIR experiment (mir/PLAN.md). Synthetic data and a narrow network; run with
CUDA_VISIBLE_DEVICES=-1 on the laptop.

  python -m pytest -q test_mir.py
"""
from __future__ import annotations

import copy
import gzip
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import mir_core as mc  # noqa: E402
import mir_data as md  # noqa: E402
import mir_run as mr  # noqa: E402

SPEC = dict(name='syn', n_classes=6, tasks=[[0, 1], [2, 3], [4, 5]], n_valid_per_class=4, input_size=(3, 32, 32))
TINY = dict(set='test', spec=SPEC, lr=0.05, nf=4, batch=4, replay=4, cand=8, mem=48, flip_p=0.5, fork_tasks=[1, 2],
            ckpts=[3, 6], futures=2, window=2)


@pytest.fixture(scope='module')
def world():
    mr.numerics()
    d = md.synthetic(n_classes=6, n_train=40, n_test=12, size=32, seed=1)
    return d, mc.Data(d, 'cpu'), md.split_train(SPEC, d['y_train'])


@pytest.fixture(scope='module')
def stream_result(world):
    d, data, split = world
    return mr.run_stream(TINY, data, split, 0, 'cpu')


def author_reservoir(size, batches, us):
    """Direct transcription of buffer.add_reservoir (numpy; sequential overwrite, so the last write wins)."""
    bx = np.full(size, -1)
    cur = seen = 0
    for ids, u in zip(batches, us):
        n = len(ids)
        place_left = max(0, size - cur)
        if place_left:
            off = min(place_left, n)
            bx[cur:cur + off] = ids[:off]
            cur += off
            seen += off
            if off == n:
                continue
        rest, ur = ids[place_left:], u[place_left:]
        idx = np.floor(ur * seen).astype(int)
        for i, j in zip(rest, idx):
            if j < size:
                bx[j] = i
        seen += len(rest)
    return bx, cur, seen


def test_reservoir_matches_author():
    g = np.random.default_rng(3)
    batches = [np.arange(k * 3, k * 3 + 3) for k in range(40)]
    us = [g.random(3) for _ in batches]
    m = mc.Memory(7)
    for k, (b, u) in enumerate(zip(batches, us)):
        m.add(b, k // 10, u)
    bx, cur, seen = author_reservoir(7, batches, us)
    assert m.slot_id.tolist() == bx.tolist() and m.current == cur and m.n_seen == seen


def test_memory_replica_from_writes():
    g = np.random.default_rng(5)
    m, r = mc.Memory(9), mc.Memory(9)
    for k in range(30):
        ids = np.arange(k * 4, k * 4 + 4)
        w = m.add(ids, k // 10, g.random(4))
        r.apply(w, k // 10, 4)
    assert m.digest() == r.digest()


def test_split_and_order(world):
    d, data, split = world
    assert len(split['valid']) == 6 * 4
    for t, cl in enumerate(SPEC['tasks']):
        assert set(d['y_train'][split['train'][t]].tolist()) == set(cl)
        assert len(split['train'][t]) == 2 * (40 - 4)
    assert not set(split['valid'].tolist()) & set(np.concatenate(list(split['train'].values())).tolist())
    order = md.stream_order(SPEC, 'x', split['train'], 4)
    for t in range(3):
        assert sorted(order[t].reshape(-1).tolist()) == split['train'][t].tolist()
    assert not np.array_equal(order[1], md.stream_order(SPEC, 'y', split['train'], 4)[1])


def test_parse_cifar_binary(tmp_path):
    g = np.random.default_rng(0)
    recs = {}
    for name in [f'data_batch_{i}.bin' for i in range(1, 6)] + ['test_batch.bin']:
        x = g.integers(0, 256, size=(3, 3, 32, 32), dtype=np.uint8)
        y = g.integers(0, 10, size=3).astype(np.uint8)
        recs[name] = (x, y)
    tp = tmp_path / 'c.tar.gz'
    with tarfile.open(tp, 'w:gz') as tar:
        for name, (x, y) in recs.items():
            raw = np.concatenate([y[:, None], x.reshape(3, -1)], axis=1).tobytes()
            ti = tarfile.TarInfo(f'cifar-10-batches-bin/{name}')
            ti.size = len(raw)
            tar.addfile(ti, io.BytesIO(raw))
    out = md.parse_cifar_binary(tp)
    assert np.array_equal(out['x_train'][:3], recs['data_batch_1.bin'][0])
    assert np.array_equal(out['x_test'], recs['test_batch.bin'][0])
    assert out['y_train'].tolist()[:3] == recs['data_batch_1.bin'][1].tolist()


def small_model(seed=0):
    torch.manual_seed(seed)
    return mc.ResNet18(6, nf=4, input_size=(3, 32, 32)).train()


def test_mir_scores_match_authors_deepcopy(world):
    d, data, split = world
    model = small_model()
    x, y = data.batch(np.arange(8))
    xc, yc = data.batch(np.arange(100, 116))
    mc.new_batch_grads(model, x, y)
    ref = copy.deepcopy(model)
    virt = copy.deepcopy(model)
    with torch.no_grad():   # get_future_step_parameters: the copy gets the gradient vector, then theta - lr * grad
        for p, q in zip(virt.parameters(), model.parameters()):
            p.data = p.data - 0.1 * q.grad.data
        pre = F.cross_entropy(ref(xc), yc, reduction='none')
        post = F.cross_entropy(virt(xc), yc, reduction='none')
    bn_before = model.bn1.running_mean.clone()
    sc = mc.mir_scores(model, 0.1, xc, yc)
    assert np.allclose(sc, (post - pre).numpy(), atol=1e-6)
    # the before pass moves the real network's running statistics exactly as the authors' model(bx) does
    assert torch.allclose(model.bn1.running_mean, ref.bn1.running_mean)
    assert not torch.allclose(model.bn1.running_mean, bn_before)


def test_virtual_pass_has_no_side_effect(world):
    d, data, split = world
    model = small_model()
    x, y = data.batch(np.arange(8))
    mc.new_batch_grads(model, x, y)
    before = mc.get_state(model)
    mc.virtual_pass(model, 0.1, *data.batch(np.arange(20, 36)))
    assert all(torch.equal(a, b) for a, b in zip(before, mc.get_state(model)))


def test_step_is_sum_of_two_mean_losses(world):
    d, data, split = world
    a, b = small_model(1), small_model(1)
    x, y = data.batch(np.arange(4))
    xr, yr = data.batch(np.arange(50, 54))
    mc.new_batch_grads(a, x, y)
    mc.replay_and_step(a, 0.05, xr, yr)
    for p in b.parameters():
        p.grad = None
    (F.cross_entropy(b(x), y) + F.cross_entropy(b(xr), yr)).backward()
    with torch.no_grad():
        for p in b.parameters():
            p -= 0.05 * p.grad
    assert all(torch.allclose(p, q, atol=1e-6) for p, q in zip(a.parameters(), b.parameters()))


def test_public_rule():
    cand = np.array([10, 11, 12, 13, 14, 15, 16])
    labels = np.array([2, 0, 0, 1, 2, 0, 1])
    counts = np.zeros(20, int)
    counts[11], counts[12] = 3, 1
    out = mc.public_rule(cand, labels, counts, 5)
    # class 0: 15 (0 replays), 12 (1), 11 (3); class 1: 13, 16; class 2: 10, 14
    assert out.tolist() == [15, 13, 10, 12, 16]
    assert mc.public_rule(cand, labels, counts, 7).tolist() == [15, 13, 10, 12, 16, 14, 11]


def test_arms_share_memory_and_differ_in_selection(stream_result):
    arms = stream_result['arms']
    assert len({a['memory_sha256'] for a in arms.values()}) == 1
    assert len({a['replays'] for a in arms.values()}) == 1
    assert len({a['param_fingerprint'] for a in arms.values()}) == 3


def test_fork_records(stream_result):
    forks = stream_result['forks']
    assert [(c['task'], c['step']) for c in forks] == [(1, 3), (1, 6), (2, 3), (2, 6)]
    for c in forks:
        nb = len(c['batches'])
        assert set(c['role_index']) == {'pick0', 'pick1', 'public', 'random'}
        assert max(c['role_index'].values()) == nb - 1
        assert len(c['window']) == 2 and all(len(w) == nb for w in c['window'])
        assert all(len(wd) == TINY['futures'] for w in c['window'] for wd in w)
        assert sorted(c['batches'][c['role_index']['pick0']]) == sorted(c['picks'][0])
        assert set(c['picks'][0]) <= set(c['cand']) and set(c['public']) <= set(c['cand'])
        assert c['updates_per_branch'] == 1 + TINY['window']
        for s in (0, 1):
            for w in c['window'][s]:
                for r in w:
                    assert 0 <= r['main'] <= 1 and abs(r['main'] - (r['old'] + r['cur']) / 2) < 1e-12


def test_result_is_deterministic(world, stream_result):
    d, data, split = world
    again = mr.run_stream(TINY, data, split, 0, 'cpu')
    strip = lambda r: json.dumps({k: v for k, v in r.items() if k != 'seconds'} | dict(
        arms={a: {k: v for k, v in x.items() if k not in ('seconds', 'select_ms')} for a, x in r['arms'].items()},
        forks=[{k: v for k, v in c.items() if k not in ('mir_ms', 'public_ms')} for c in r['forks']]), sort_keys=True)
    assert strip(again) == strip(stream_result)


def test_twins_identical_without_flips(world):
    d, data, split = world
    res = mr.run_stream(TINY | dict(flip_p=0.0), data, split, 0, 'cpu')
    for c in res['forks']:
        assert c['identical'] and c['twin_disagreement'] == 0.0 and c['twin_main_gap'] == 0.0
        i = c['role_index']
        assert i['pick0'] == i['pick1']
        for f in range(TINY['futures']):
            assert c['window'][0][i['pick0']][f] == c['window'][1][i['pick0']][f]


def test_twins_differ_with_flips(stream_result):
    assert any(c['mir_scores'][0] != c['mir_scores'][1] for c in stream_result['forks'])


@pytest.mark.parametrize('which', ['TINY', 'TINY3'])
def test_record_mismatch_stops(world, which):
    d, data, split = world
    cfg = dict(TINY=TINY, TINY3=TINY3)[which]
    stream = f"{cfg['set']}-0"
    tasks = md.stream_tasks(cfg['spec'], stream)
    order = md.stream_order(cfg['spec'], stream, md.task_train(split['by_class'], tasks), cfg['batch'])
    rec = dict(model={}, mem_start={}, counts_start={}, cand={}, rep={}, writes={}, mem_ckpt={}, counts_ckpt={})
    mr.run_arm(cfg, data, order, tasks, stream, 'MIR', 'cpu', rec)
    first = min(cfg['ckpts'])
    w = rec['writes'][1]
    # a write before the first checkpoint whose slot is not written again before it (so the change cannot be masked)
    k, e = next((k, e) for k in range(first - 1, -1, -1) for e in range(len(w[k]) - 1, -1, -1)
                if all(s != w[k][e][0] for s, _ in w[k][e + 1:]) and
                all(s != w[k][e][0] for kk in range(k + 1, first) for s, _ in w[kk]))
    slot, sid = w[k][e]
    w[k][e] = (slot, sid + 1)
    with pytest.raises(RuntimeError, match='public record mismatch'):
        mr.run_forks(cfg, data, order, tasks, stream, rec, 'cpu')


# --- the refactor for the confirmation keeps the CIFAR-10 path bit for bit ------------------------------------------
GOLDEN = {0: '9fd59671b573d8a2a2cb356bc15bcc976808c4ab210f9ddaaab7af906ba01d3a',   # mir_run.py as run on 2026-11-27
          1: 'c372072b8655b9bf2a2ed121dc90b8ddd54f68390d49342b33fe7ffda2c635a2'}   # (CIFAR-10 dev), tiny config, CPU


def outcome_digest(r):
    import hashlib
    arms = {a: {k: v for k, v in x.items() if k not in ('seconds', 'select_ms')} for a, x in r['arms'].items()}
    forks = [{k: v for k, v in c.items() if k not in ('mir_ms', 'public_ms')} for c in r['forks']]
    return hashlib.sha256(json.dumps(dict(arms=arms, forks=forks), sort_keys=True).encode()).hexdigest()


@pytest.mark.skipif(sys.platform != 'win32', reason='the golden digests were recorded on the laptop CPU (Windows); CPU '
                    'floating point differs across platforms, so this bit-for-bit check runs on the laptop only')
def test_single_update_path_unchanged(world, stream_result):
    d, data, split = world
    assert outcome_digest(stream_result) == GOLDEN[0]
    assert outcome_digest(mr.run_stream(TINY, data, split, 1, 'cpu')) == GOLDEN[1]


# --- miniImageNet confirmation path (PLAN_CONFIRM): random class order per stream, 3 updates per batch -------------
SPEC3 = dict(name='syn3', n_classes=6, tasks=None, n_tasks=3, classes_per_task=2, n_valid_per_class=4,
             input_size=(3, 32, 32))
TINY3 = TINY | dict(set='test3', spec=SPEC3, updates=3, eval_batch=50)


@pytest.fixture(scope='module')
def stream3(world):
    d, data, split = world
    return mr.run_stream(TINY3, data, md.split_by_class(SPEC3, d['y_train']), 0, 'cpu')


def test_stream_tasks():
    a, b = md.stream_tasks(SPEC3, 's-0'), md.stream_tasks(SPEC3, 's-1')
    assert sorted(c for t in a for c in t) == list(range(6)) and all(len(t) == 2 for t in a)
    assert a != b and md.stream_tasks(SPEC3, 's-0') == a
    assert md.stream_tasks(SPEC, 'anything') == SPEC['tasks']
    m = md.stream_tasks(md.MINI, 'mini-confirm-0')
    assert len(m) == 20 and sorted(c for t in m for c in t) == list(range(100))


def test_three_updates_stream(stream3):
    r = stream3
    assert r['tasks'] == md.stream_tasks(SPEC3, 'test3-0')
    assert len({a['memory_sha256'] for a in r['arms'].values()}) == 1
    n_batches = 2 * (40 - 4) // 4                       # per task: 2 classes x 36 training images, batches of 4
    assert r['arms']['ER']['replays'] == 2 * n_batches * 3 * TINY3['replay']   # tasks 2-3, 3 updates per batch
    assert r['arms']['MIR']['select_ms']['n'] == 2 * n_batches * 3
    for c in r['forks']:
        assert c['updates_per_branch'] == 1 + 2 + TINY3['window'] * 3
        assert len(c['window'][0][0]) == TINY3['futures']
        assert set(c['picks'][0]) <= set(c['cand']) and len(c['cand']) == TINY3['cand']


def test_three_updates_deterministic(world, stream3):
    d, data, split = world
    again = mr.run_stream(TINY3, data, md.split_by_class(SPEC3, d['y_train']), 0, 'cpu')
    assert outcome_digest(again) == outcome_digest(stream3)


def test_three_updates_twins_identical_without_flips(world):
    d, data, split = world
    res = mr.run_stream(TINY3 | dict(flip_p=0.0), data, md.split_by_class(SPEC3, d['y_train']), 0, 'cpu')
    for c in res['forks']:
        assert c['identical'] and c['twin_disagreement'] == 0.0
        i = c['role_index']
        for f in range(TINY3['futures']):
            assert c['window'][0][i['pick0']][f] == c['window'][1][i['pick0']][f]


def test_resize_crop_84():
    pytest.importorskip('PIL')
    from PIL import Image
    g = np.random.default_rng(0)
    arr = g.integers(0, 256, size=(60, 100, 3), dtype=np.uint8)            # h = 60, w = 100
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format='PNG')
    out = md.resize_crop_84(buf.getvalue())
    ref = Image.fromarray(arr).resize((140, 84), Image.BILINEAR).crop((28, 0, 112, 84))   # int(84*100/60) = 140
    assert out.shape == (3, 84, 84) and np.array_equal(out, np.asarray(ref).transpose(2, 0, 1))
    sq = g.integers(0, 256, size=(84, 90, 3), dtype=np.uint8)              # shorter side already 84: no resize
    buf = io.BytesIO()
    Image.fromarray(sq).save(buf, format='PNG')
    assert np.array_equal(md.resize_crop_84(buf.getvalue()), sq[:, 3:87].transpose(2, 0, 1))


def test_prepare_mini_on_fake_parquet(tmp_path):
    pytest.importorskip('pyarrow')
    pytest.importorskip('PIL')
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    classes = ['n01', 'n02', 'n03']
    g = np.random.default_rng(1)
    src = tmp_path / 'src'
    src.mkdir()
    files = []
    for part in range(2):
        imgs, labels = [], []
        for c in range(3):
            for _ in range(3 if part == 0 else 2):                          # 5 images per class over two files
                buf = io.BytesIO()
                Image.fromarray(g.integers(0, 256, size=(90, 120, 3), dtype=np.uint8)).save(buf, format='JPEG')
                imgs.append({'bytes': buf.getvalue(), 'path': None})
                labels.append(c)
        hf = json.dumps({'info': {'features': {'image': {'_type': 'Image'},
                                               'label': {'names': classes, '_type': 'ClassLabel'}}}})
        table = pa.table({'image': pa.array(imgs, type=pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
                          'label': pa.array(labels, type=pa.int64())}).replace_schema_metadata({'huggingface': hf})
        name = f'train-0000{part}-of-00002.parquet'
        pq.write_table(table, src / name)
        files.append(dict(path=f'data/{name}', size=(src / name).stat().st_size,
                          sha256=hashlib.sha256((src / name).read_bytes()).hexdigest()))
    meta = dict(repo='fake', revision='0', files=files,
                ravi_larochelle_classes=dict(train=['n02'], val=['n01'], test=['n03']))
    sj = tmp_path / 'source.json'
    sj.write_text(json.dumps(meta))
    md.cmd_prepare_mini(src, tmp_path / 'out', workers=2, source_json=sj, n_train=3, n_test=2)
    d = md.load_npz(tmp_path / 'out' / 'mini.npz')
    assert d['x_train'].shape == (9, 3, 84, 84) and d['x_test'].shape == (6, 3, 84, 84)
    assert d['y_train'].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2] and d['y_test'].tolist() == [0, 0, 1, 1, 2, 2]
    info = json.loads((tmp_path / 'out' / 'mini_info.json').read_text())
    assert info['classes'] == classes and len(info['files_checked']) == 2
    # a file that does not match its recorded hash stops the preparation
    meta['files'][0]['sha256'] = '0' * 64
    sj.write_text(json.dumps(meta))
    with pytest.raises(SystemExit):
        md.cmd_prepare_mini(src, tmp_path / 'out2', workers=2, source_json=sj, n_train=3, n_test=2)


def test_prepare_mini_removes_exact_duplicates(tmp_path):
    """PLAN_CONFIRM §1 amendment: a same-label duplicate keeps one copy; a cross-label duplicate loses every copy."""
    pytest.importorskip('pyarrow')
    pytest.importorskip('PIL')
    import hashlib
    import pyarrow as pa
    import pyarrow.parquet as pq
    from PIL import Image
    classes = ['n01', 'n02', 'n03']
    g = np.random.default_rng(2)

    def jpeg():
        buf = io.BytesIO()
        Image.fromarray(g.integers(0, 256, size=(90, 120, 3), dtype=np.uint8)).save(buf, format='JPEG')
        return buf.getvalue()
    u = {(c, k): jpeg() for c in range(3) for k in range(4)}
    shared = jpeg()
    rows = [(0, u[0, k]) for k in range(4)] + [(0, u[0, 0])]                      # within class 0
    rows += [(1, u[1, k]) for k in range(4)] + [(1, shared)]                       # the same image in class 1 ...
    rows += [(2, u[2, k]) for k in range(4)] + [(2, shared)]                       # ... and in class 2
    src = tmp_path / 'src'
    src.mkdir()
    hf = json.dumps({'info': {'features': {'image': {'_type': 'Image'},
                                           'label': {'names': classes, '_type': 'ClassLabel'}}}})
    table = pa.table({'image': pa.array([{'bytes': b, 'path': None} for _, b in rows],
                                        type=pa.struct([('bytes', pa.binary()), ('path', pa.string())])),
                      'label': pa.array([c for c, _ in rows], type=pa.int64())}).replace_schema_metadata(
        {'huggingface': hf})
    pq.write_table(table, src / 'train-00000-of-00001.parquet')
    p = src / 'train-00000-of-00001.parquet'
    meta = dict(repo='fake', revision='0', files=[dict(path='data/' + p.name, size=p.stat().st_size,
                                                       sha256=hashlib.sha256(p.read_bytes()).hexdigest())],
                ravi_larochelle_classes=dict(train=['n02'], val=['n01'], test=['n03']))
    sj = tmp_path / 'source.json'
    sj.write_text(json.dumps(meta))
    md.cmd_prepare_mini(src, tmp_path / 'out', workers=2, source_json=sj, n_train=3, n_test=2)
    d = md.load_npz(tmp_path / 'out' / 'mini.npz')
    info = json.loads((tmp_path / 'out' / 'mini_info.json').read_text())
    assert d['x_train'].shape == (9, 3, 84, 84) and d['y_test'].tolist() == [0, 1, 2]
    assert info['test_counts'] == [1, 1, 1]
    dd = info['dedup']
    assert dd['rule'] == md.DEDUP_RULE and dd['removed_per_class'] == {'0': 1, '1': 1, '2': 1}
    assert dd['within_class'] == [dict(cls=0, sha256=hashlib.sha256(u[0, 0]).hexdigest(), copies=2)]
    assert dd['cross_class'] == [dict(sha256=hashlib.sha256(shared).hexdigest(), copies={'1': 1, '2': 1})]
    content = json.loads(gzip.open(tmp_path / 'out' / 'mini_content_sha256.json.gz', 'rt').read())
    assert hashlib.sha256(shared).hexdigest() not in content['train'] + content['test']
    assert len(set(content['train'] + content['test'])) == 12


def test_mini_model_shape():
    m = mc.ResNet18(100, nf=20, input_size=(3, 84, 84)).eval()
    with torch.no_grad():
        assert m(torch.zeros(2, 3, 84, 84)).shape == (2, 100)


def test_mini_source_record():
    meta = json.loads(md.MINI_SOURCE.read_text(encoding='utf-8'))
    assert meta['revision'] == 'bd8779f9d33c061ea6e75fdd3bce4e43dd679060' and len(meta['files']) == 16
    assert sum(len(v) for k, v in meta['ravi_larochelle_classes'].items() if k in ('train', 'val', 'test')) == 100


def test_outcome_table():
    import mir_analysis as ma

    def s(lo, hi, low1=None, up1=None):
        return dict(boot95=[lo, hi], boot_lower_one_sided95=lo if low1 is None else low1,
                    boot_upper_one_sided95=hi if up1 is None else up1)
    elig = dict(diff={'MIR-ER': dict(t95=[0.01, 0.05])})
    base = {'main:own-public': s(0.001, 0.01), 'main:swap-random': s(0.001, 0.01), 'delta_sep': s(0.001, 0.01)}
    assert ma.outcome_table(elig, base | {'main:own-swap': s(0.006, 0.02)})['row'] == 1
    assert ma.outcome_table(elig, base | {'main:own-swap': s(-0.001, 0.003)})['row'] == 2
    no_sr = base | {'main:swap-random': s(-0.001, 0.002), 'main:own-swap': s(-0.001, 0.003)}
    out = ma.outcome_table(elig, no_sr)
    assert out['row'] == 3 and any('not detected' in n for n in out['notes'])
    out = ma.outcome_table(dict(diff={'MIR-ER': dict(t95=[-0.01, 0.02])}), base | {'main:own-swap': s(0.002, 0.008)})
    assert out['row'] == 3 and any('baseline' in n for n in out['notes']) and any('matching' in n for n in out['notes'])


def fake_checkpoint():
    mains = [[0.50, 0.48, 0.47, 0.46], [0.40, 0.43, 0.41, 0.39]]     # state x (pick0, pick1, public, random)
    win = [[[dict(old=m - 0.1, cur=m + 0.1, main=m) for _ in range(3)] for m in row] for row in mains]
    imm = [[dict(old=m, cur=m, main=m) for m in row] for row in mains]
    return dict(window=win, immediate=imm, batches=[[1], [2], [3], [4]],
                role_index=dict(pick0=0, pick1=1, public=2, random=3), pre=[dict(old=0.3, main=0.4)] * 2,
                jaccard=0.5, identical=False, spearman=0.7, twin_disagreement=0.1, twin_main_gap=-0.02,
                mir_ms=[2.0, 4.0], public_ms=0.1)


def test_checkpoint_contrasts():
    import mir_analysis as ma
    v = ma.checkpoint_values(fake_checkpoint())
    assert v['main:own-swap'] == pytest.approx(0.025)          # (0.50-0.48 + 0.43-0.40) / 2
    assert v['main:own-public'] == pytest.approx((0.03 + 0.02) / 2)
    assert v['main:swap-random'] == pytest.approx((0.02 + 0.01) / 2)
    assert v['delta_sep'] == pytest.approx(0.465 - 0.455)       # best common batch is pick1 (0.455)
    assert v['best_common_is'] == ['pick1']
    assert v['old:own-swap'] == pytest.approx(0.025)
    assert v['old_change:own'] == pytest.approx((0.40 - 0.3 + 0.33 - 0.3) / 2)
    assert v['mir_ms'] == 3.0


def test_n_star_and_components():
    import mir_analysis as ma
    assert ma.n_star(0.001) == 3 and ma.n_star(0.004) > ma.n_star(0.002)
    g = np.random.default_rng(0)
    cube = (g.normal(0, 0.02, (60, 1, 1)) + g.normal(0, 0.01, (60, 20, 1)) + g.normal(0, 0.03, (60, 20, 8)))
    vc = ma.variance_components(cube)
    assert vc['stream'] == pytest.approx(0.02 ** 2, rel=0.5) and vc['future'] == pytest.approx(0.03 ** 2, rel=0.1)


def test_analysis_end_to_end(world, stream_result, tmp_path):
    import mir_analysis as ma
    d, data, split = world
    mr.write_json_gz(tmp_path / 'stream_00.json.gz', stream_result)
    for i in (1, 2):
        mr.write_json_gz(tmp_path / f'stream_{i:02d}.json.gz', mr.run_stream(TINY, data, split, i, 'cpu'))
    (tmp_path / 'run_times.json').write_text(json.dumps(dict(run_seconds=30.0)))
    out = ma.analyze(tmp_path)
    assert out['eligibility']['verdict'] in ('PASS', 'FAIL') and out['forks']['checkpoints'] == 12
    assert out['gate']['T_hours_per_stream'] == pytest.approx(10 / 3600)
    assert set(out['forks']['own_swap_by_position']) == {'task2_step3', 'task2_step6', 'task3_step3', 'task3_step6'}
    vc = out['forks']['variance_components_own_swap']['design']
    assert vc == dict(streams=3, checkpoints=4, futures=2)


def test_write_json_gz(tmp_path):
    p = tmp_path / 's.json.gz'
    mr.write_json_gz(p, dict(a=1))
    assert json.loads(gzip.open(p, 'rt').read()) == dict(a=1) and not list(tmp_path.glob('*.tmp'))
