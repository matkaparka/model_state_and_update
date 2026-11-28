"""Data for the Pause3 MIR continual-learning experiment (mir/PLAN.md §1, mir/PLAN_CONFIRM.md §1).

CIFAR-10 comes from the official binary package (fixed-size records: 1 label byte + 3,072 image bytes), so nothing
downloaded is unpickled. `prepare` checks the package MD5 against the value on the official page, parses the records
and writes an uncompressed .npz plus a JSON of SHA-256 digests.

miniImageNet (confirmation) comes from the parquet files listed in data/mini_source.json (each checked against its
SHA-256 before use). `prepare-mini` applies the authors' transform (shorter side to 84, bilinear; centre crop 84),
removes exact byte duplicates (one copy kept when the labels agree, every copy removed when they differ; PLAN_CONFIRM
§1 amendment), orders each class's remaining images by the SHA-256 of their encoded bytes, and keeps the first 480
for training and the rest (at most 120) for testing.

Seeds: every random source is a numpy PCG64 generator seeded from SHA-256 of 'p3mir|<keys>', so streams, splits and
draws are fixed by their names and do not depend on torch's global state.

  python mir_data.py prepare <cifar-10-binary.tar.gz> <out_dir>
  python mir_data.py prepare-mini <parquet_dir> <out_dir>
"""
from __future__ import annotations

import gzip
import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CIFAR_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz'
CIFAR_MD5 = 'c32a1d4ab5d03f1284b67883e8d87530'   # listed on the official CIFAR page (binary version), read 2026-11-27

C10 = dict(name='c10', n_classes=10, tasks=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], n_valid_per_class=250,
           input_size=(3, 32, 32))
# tasks=None: each stream draws its own class order (PLAN_CONFIRM §2)
MINI = dict(name='mini', n_classes=100, tasks=None, n_tasks=20, classes_per_task=5, n_valid_per_class=24,
            input_size=(3, 84, 84), n_train_per_class=480, n_test_per_class=120)
MINI_SOURCE = HERE / 'data' / 'mini_source.json'
DEDUP_RULE = ('exact byte duplicates (SHA-256 of the encoded image): one copy kept when every copy has the same label; '
              'every copy removed when the labels differ; the 480/rest split is taken after de-duplication')


def seed_int(*keys) -> int:
    h = hashlib.sha256('|'.join(['p3mir', *map(str, keys)]).encode()).digest()
    return int.from_bytes(h[:8], 'little')


def rng(*keys) -> np.random.Generator:
    return np.random.default_rng(seed_int(*keys))


def md5(path) -> str:
    h = hashlib.md5()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def parse_cifar_binary(tar_path) -> dict:
    """Read the five training batches and the test batch from the tarball without extracting it."""
    def read(tar, name):
        data = tar.extractfile(tar.getmember(f'cifar-10-batches-bin/{name}')).read()
        rec = np.frombuffer(data, dtype=np.uint8).reshape(-1, 3073)
        return rec[:, 1:].reshape(-1, 3, 32, 32).copy(), rec[:, 0].astype(np.int64)
    with tarfile.open(tar_path, 'r:gz') as tar:
        parts = [read(tar, f'data_batch_{i}.bin') for i in range(1, 6)]
        xt, yt = read(tar, 'test_batch.bin')
    return dict(x_train=np.concatenate([p[0] for p in parts]), y_train=np.concatenate([p[1] for p in parts]),
                x_test=xt, y_test=yt)


def digests(d: dict) -> dict:
    return {k: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() for k, v in sorted(d.items())}


def load_npz(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def synthetic(n_classes=10, n_train=60, n_test=20, size=32, seed=0) -> dict:
    """Small learnable images for CPU tests: a class-specific colour pattern plus noise, stored as uint8."""
    g = np.random.default_rng(seed)
    proto = g.integers(40, 216, size=(n_classes, 3, 1, 1))
    stripe = g.integers(0, size, size=n_classes)

    def make(n):
        y = np.repeat(np.arange(n_classes), n)
        x = proto[y] + g.normal(0, 25, size=(len(y), 3, size, size))
        for c in range(n_classes):
            x[y == c, :, :, stripe[c]] += 60
        return np.clip(x, 0, 255).astype(np.uint8), y.astype(np.int64)
    xtr, ytr = make(n_train)
    xte, yte = make(n_test)
    return dict(x_train=xtr, y_train=ytr, x_test=xte, y_test=yte)


def split_by_class(spec: dict, y_train: np.ndarray) -> dict:
    """Per class, a fixed hash permutation; the first n_valid_per_class go to validation (unused by the plans).
    Returns class -> sorted training ids, and all validation ids."""
    by_class, valid = {}, []
    for c in range(spec['n_classes']):
        cid = np.flatnonzero(y_train == c)
        perm = rng(spec['name'], 'valsplit', c).permutation(len(cid))
        valid.extend(cid[perm[:spec['n_valid_per_class']]].tolist())
        by_class[c] = np.sort(cid[perm[spec['n_valid_per_class']:]])
    return dict(by_class=by_class, valid=np.sort(np.asarray(valid, dtype=np.int64)))


def stream_tasks(spec: dict, stream: str) -> list:
    """The fixed task list (CIFAR-10, the authors' order), or a per-stream uniform class order cut into tasks."""
    if spec['tasks'] is not None:
        return [list(t) for t in spec['tasks']]
    perm = rng(stream, 'classes').permutation(spec['n_classes'])
    k = spec['classes_per_task']
    return [sorted(int(c) for c in perm[i * k:(i + 1) * k]) for i in range(spec['n_tasks'])]


def task_train(by_class: dict, tasks: list) -> dict:
    return {t: np.sort(np.concatenate([by_class[c] for c in cl])) for t, cl in enumerate(tasks)}


def split_train(spec: dict, y_train: np.ndarray) -> dict:
    """Fixed-task datasets (CIFAR-10): task -> sorted training ids, the validation ids, and the per-class split."""
    s = split_by_class(spec, y_train)
    return dict(train=task_train(s['by_class'], spec['tasks']), valid=s['valid'], by_class=s['by_class'])


def stream_order(spec: dict, stream: str, train: dict, batch: int) -> list:
    """For each task, an independent uniform permutation of its training ids, cut into batches (drop_last)."""
    out = []
    for t in range(len(train)):
        perm = rng(stream, 'order', t).permutation(train[t])
        n = len(perm) // batch
        out.append(perm[:n * batch].reshape(n, batch))
    return out


def resize_crop_84(data: bytes) -> np.ndarray:
    """The authors' transform with torchvision 0.4: Resize(84) on a PIL image (shorter side to 84, bilinear, the longer
    side int(84 * long / short), no resize if the shorter side is already 84), then CenterCrop(84) with offsets
    int(round((side - 84) / 2)). Returns uint8, channels first."""
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert('RGB')
    w, h = im.size
    if not ((w <= h and w == 84) or (h <= w and h == 84)):
        if w < h:
            im = im.resize((84, int(84 * h / w)), Image.BILINEAR)
        else:
            im = im.resize((int(84 * w / h), 84), Image.BILINEAR)
    w, h = im.size
    i, j = int(round((h - 84) / 2.)), int(round((w - 84) / 2.))
    im = im.crop((j, i, j + 84, i + 84))
    return np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy()


def _decode(item):
    return item[0], resize_crop_84(item[1])


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 22), b''):
            h.update(chunk)
    return h.hexdigest()


def cmd_prepare_mini(src_dir: str, out_dir: str, workers: int = 8, source_json=MINI_SOURCE, n_train=480,
                     n_test=120):
    """PLAN_CONFIRM §1: check every parquet file, decode and transform, split each class 480/120 by content hash."""
    import pyarrow.parquet as pq
    from multiprocessing import Pool
    src, out = Path(src_dir), Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads(Path(source_json).read_text(encoding='utf-8'))
    classes = sorted(c for s in ('train', 'val', 'test') for c in meta['ravi_larochelle_classes'][s])
    assert len(set(classes)) == len(classes)
    nc, n_all = len(classes), n_train + n_test
    per_class = {c: [] for c in range(nc)}            # class -> [(content sha256, image)]
    checked = []
    for f in meta['files']:                             # check every file before decoding any image
        p = src / Path(f['path']).name
        got = sha256_file(p)
        if got != f['sha256'] or p.stat().st_size != f['size']:
            sys.exit(f'{p.name}: sha256 {got} / size {p.stat().st_size} do not match the recorded file')
        checked.append(dict(path=f['path'], sha256=got))
    with Pool(workers) as pool:
        for f in meta['files']:
            p = src / Path(f['path']).name
            pf = pq.ParquetFile(p)
            hf = json.loads(pf.schema_arrow.metadata[b'huggingface'])
            names = hf['info']['features']['label']['names']
            assert names == classes, f'{p.name}: class names differ from the Ravi-Larochelle list'
            for batch in pf.iter_batches(batch_size=512, columns=['image', 'label']):
                imgs = batch.column('image').to_pylist()
                labels = batch.column('label').to_pylist()
                items = [(lab, im['bytes']) for lab, im in zip(labels, imgs)]
                hashes = [hashlib.sha256(b).hexdigest() for _, b in items]
                for hx, (lab, arr) in zip(hashes, pool.map(_decode, items, chunksize=16)):
                    per_class[lab].append((hx, arr))
            print(p.name, 'ok', flush=True)
    counts = {c: len(v) for c, v in per_class.items()}
    assert set(counts.values()) == {n_all}, counts
    # PLAN_CONFIRM §1 amendment (2026-11-27, Liam, after download and before any training): exact byte duplicates.
    labels_of, copies = {}, {}
    for c, items in per_class.items():
        for h, _ in items:
            labels_of.setdefault(h, set()).add(c)
            copies[(h, c)] = copies.get((h, c), 0) + 1
    conflict = {h for h, ls in labels_of.items() if len(ls) > 1}
    within = sorted((c, h, n) for (h, c), n in copies.items() if n > 1 and h not in conflict)
    removed = {c: 0 for c in range(nc)}
    xs = {'train': [], 'test': []}
    ys = {'train': [], 'test': []}
    content = {'train': [], 'test': []}
    for c in range(nc):
        kept, seen = [], set()
        for h, a in sorted(per_class[c], key=lambda t: t[0]):
            if h in conflict or h in seen:
                removed[c] += 1
                continue
            seen.add(h)
            kept.append((h, a))
        assert len(kept) > n_train, f'class {c}: only {len(kept)} images left after de-duplication'
        for part, sl in (('train', kept[:n_train]), ('test', kept[n_train:])):
            xs[part].extend(a for _, a in sl)
            ys[part].extend([c] * len(sl))
            content[part].extend(h for h, _ in sl)
    test_counts = [n_all - n_train - removed[c] for c in range(nc)]
    d = dict(x_train=np.stack(xs['train']), y_train=np.asarray(ys['train'], np.int64),
             x_test=np.stack(xs['test']), y_test=np.asarray(ys['test'], np.int64))
    assert d['x_train'].shape == (nc * n_train, 3, 84, 84) and d['x_test'].shape == (sum(test_counts), 3, 84, 84)
    np.savez(out / 'mini.npz', **d)
    with gzip.open(out / 'mini_content_sha256.json.gz', 'wt', encoding='utf-8') as fh:
        json.dump(content, fh)
    dedup = dict(rule=DEDUP_RULE,
                 within_class=[dict(cls=c, sha256=h, copies=n) for c, h, n in within],
                 cross_class=[dict(sha256=h, copies={str(c): copies[(h, c)] for c in sorted(labels_of[h])})
                              for h in sorted(conflict)],
                 removed_per_class={str(c): n for c, n in removed.items() if n})
    info = dict(source=dict(repo=meta['repo'], revision=meta['revision']), files_checked=checked, classes=classes,
                arrays=digests(d), npz_sha256=sha256_file(out / 'mini.npz'),
                per_class=dict(train=n_train, test=n_test), test_counts=test_counts, dedup=dedup,
                transform='Resize(84) bilinear + CenterCrop(84), torchvision 0.4 rule')
    (out / 'mini_info.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps({k: v for k, v in info.items() if k != 'files_checked'}, indent=1)[:2000])


def cmd_prepare(tar_path: str, out_dir: str):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    got = md5(tar_path)
    if got != CIFAR_MD5:
        sys.exit(f'MD5 mismatch: {got} != {CIFAR_MD5}')
    d = parse_cifar_binary(tar_path)
    assert d['x_train'].shape == (50000, 3, 32, 32) and d['x_test'].shape == (10000, 3, 32, 32)
    assert np.bincount(d['y_train'], minlength=10).tolist() == [5000] * 10
    assert np.bincount(d['y_test'], minlength=10).tolist() == [1000] * 10
    np.savez(out / 'cifar10.npz', **d)
    info = dict(source=CIFAR_URL, md5=got, sha256_tar=hashlib.sha256(Path(tar_path).read_bytes()).hexdigest(),
                arrays=digests(d), npz_sha256=hashlib.sha256((out / 'cifar10.npz').read_bytes()).hexdigest())
    (out / 'cifar10_info.json').write_text(json.dumps(info, indent=1) + '\n')
    print(json.dumps(info, indent=1))


if __name__ == '__main__':
    if len(sys.argv) == 4 and sys.argv[1] == 'prepare':
        cmd_prepare(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 4 and sys.argv[1] == 'prepare-mini':
        cmd_prepare_mini(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)
