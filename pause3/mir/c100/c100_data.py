"""Load the official CIFAR-100 binary archive and record array digests."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import tarfile
import urllib.request

import numpy as np

HERE = Path(__file__).resolve().parent
MIR = HERE.parent
ROOT = MIR.parent.parent
RUNS = MIR / 'runs' / 'c100_neurocom'
sys.path.insert(0, str(MIR))
sys.path.insert(0, str(MIR / 'addon'))
import mir_data as md

CIFAR100_URL = 'https://www.cs.toronto.edu/~kriz/cifar-100-binary.tar.gz'
CIFAR100_MD5 = '03b5dce01913d631647c71ecec9e9cb8'
C100_SPEC = dict(name='c100', n_classes=100, tasks=None, n_tasks=20,
                 classes_per_task=5, n_valid_per_class=25, input_size=(3, 32, 32))


def parse_records(raw: bytes, expected: int):
    if len(raw) != 3074 * expected:
        raise ValueError(f'Expected {expected} records of 3074 bytes, got {len(raw)} bytes')
    rec = np.frombuffer(raw, dtype=np.uint8).reshape(expected, 3074)
    if np.any(rec[:, 0] >= 20) or np.any(rec[:, 1] >= 100):
        raise ValueError('Invalid coarse or fine label')
    return rec[:, 2:].reshape(expected, 3, 32, 32).copy(), rec[:, 1].astype(np.int64)


def prepare(archive: Path, out: Path) -> dict:
    if md.md5(archive) != CIFAR100_MD5:
        raise ValueError('CIFAR-100 archive MD5 does not match the official binary archive')
    with tarfile.open(archive, 'r:gz') as tar:
        x_train, y_train = parse_records(tar.extractfile('cifar-100-binary/train.bin').read(), 50_000)
        x_test, y_test = parse_records(tar.extractfile('cifar-100-binary/test.bin').read(), 10_000)
    if not (np.all(np.bincount(y_train, minlength=100) == 500)
            and np.all(np.bincount(y_test, minlength=100) == 100)):
        raise ValueError('Unexpected CIFAR-100 class counts')
    data = dict(x_train=x_train, y_train=y_train, x_test=x_test, y_test=y_test)
    info = dict(source=CIFAR100_URL, md5=CIFAR100_MD5, sha256_tar=md.sha256_file(archive),
                arrays=md.digests(data), shape={k: list(v.shape) for k, v in data.items()})
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / 'cifar100.npz', **data)
    write_json(out / 'cifar100_info.json', info)
    return info


def write_json(path: Path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf-8', newline='\n')
    tmp.replace(path)


def checked_arrays(path: Path, info_path: Path):
    arrays = md.load_npz(path)
    if md.digests(arrays) != json.loads(info_path.read_text(encoding='utf-8'))['arrays']:
        raise ValueError(f'Dataset array checksums differ: {path.name}')
    return arrays


def fetch(archive: Path, url: str):
    archive.parent.mkdir(parents=True, exist_ok=True)
    tmp = archive.with_suffix('.gz.download')
    with urllib.request.urlopen(url, timeout=90) as source, tmp.open('wb') as dest:
        while chunk := source.read(1 << 20):
            dest.write(chunk)
    if md.md5(tmp) != CIFAR100_MD5:
        raise ValueError(f'Download from {url} does not match CIFAR-100 archive MD5')
    tmp.replace(archive)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive', type=Path)
    parser.add_argument('--out', type=Path, default=RUNS / 'data')
    parser.add_argument('--url', default=CIFAR100_URL)
    args = parser.parse_args()
    if not args.archive.is_file():
        fetch(args.archive, args.url)
    print(json.dumps(prepare(args.archive, args.out)))
