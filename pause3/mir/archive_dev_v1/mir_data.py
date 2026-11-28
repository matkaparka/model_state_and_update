"""Data for the Pause3 MIR continual-learning experiment (mir/PLAN.md §1).

CIFAR-10 comes from the official binary package (fixed-size records: 1 label byte + 3,072 image bytes), so nothing
downloaded is unpickled. `prepare` checks the package MD5 against the value on the official page, parses the records
and writes an uncompressed .npz plus a JSON of SHA-256 digests.

Seeds: every random source is a numpy PCG64 generator seeded from SHA-256 of 'p3mir|<keys>', so streams, splits and
draws are fixed by their names and do not depend on torch's global state.

  python mir_data.py prepare <cifar-10-binary.tar.gz> <out_dir>
"""
from __future__ import annotations

import hashlib
import json
import sys
import tarfile
from pathlib import Path

import numpy as np

CIFAR_URL = 'https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz'
CIFAR_MD5 = 'c32a1d4ab5d03f1284b67883e8d87530'   # listed on the official CIFAR page (binary version), read 2026-11-27

C10 = dict(name='c10', n_classes=10, tasks=[[0, 1], [2, 3], [4, 5], [6, 7], [8, 9]], n_valid_per_class=250,
           input_size=(3, 32, 32))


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


def split_train(spec: dict, y_train: np.ndarray) -> dict:
    """Per class, a fixed hash permutation; the first n_valid_per_class go to validation (unused by the plan).
    Returns task -> sorted training ids, and the validation ids."""
    train, valid = {}, []
    for t, classes in enumerate(spec['tasks']):
        ids = []
        for c in classes:
            cid = np.flatnonzero(y_train == c)
            perm = rng(spec['name'], 'valsplit', c).permutation(len(cid))
            valid.extend(cid[perm[:spec['n_valid_per_class']]].tolist())
            ids.extend(cid[perm[spec['n_valid_per_class']:]].tolist())
        train[t] = np.sort(np.asarray(ids, dtype=np.int64))
    return dict(train=train, valid=np.sort(np.asarray(valid, dtype=np.int64)))


def stream_order(spec: dict, stream: str, train: dict, batch: int) -> list:
    """For each task, an independent uniform permutation of its training ids, cut into batches (drop_last)."""
    out = []
    for t in range(len(spec['tasks'])):
        perm = rng(stream, 'order', t).permutation(train[t])
        n = len(perm) // batch
        out.append(perm[:n * batch].reshape(n, batch))
    return out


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
    else:
        sys.exit(__doc__)
