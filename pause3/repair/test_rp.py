"""局部修复回放的快速 CPU 单测：FP-12 的区域/本槽编码、单槽变体只动一个条目、对转错计数，以及（数据与记录都在时）
复算数字与 Liam 的 1,831 / 2 / 26 / 46 / 9 一致。不加载模型。"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rp_replay as R  # noqa: E402


def test_fp12_codes():
    assert R.codes([(5, 1), (9, 2)], 5, False) == ('6', '3')
    assert R.codes([(5, 1)], 5, False) == ('2', '1')
    assert R.codes([(9, 1)], 5, False) == ('2', '2')
    assert R.codes([], 5, False) == ('0', '0')
    assert R.codes([(9, 2)], None, True) == ('4', '-')


def test_variants_change_one_slot_only():
    v = torch.tensor([0.9, 0.95, 2.0, 0.9, 0.91])
    u = torch.where(v < 2.0, torch.full_like(v, 0.92), v)
    vecs = R.variant_vectors(v, u, [3, 4], 2.0)
    assert list(vecs) == ['matched', 'uniform092', 'c3:092', 'c3:off', 'c4:092', 'c4:off']
    for name, c, val in (('c3:092', 3, 0.92), ('c3:off', 3, 2.0), ('c4:092', 4, 0.92), ('c4:off', 4, 2.0)):
        d = (vecs[name] != v).nonzero().flatten().tolist()
        assert d == [c] and abs(float(vecs[name][c]) - val) < 1e-6
    assert torch.equal(vecs['matched'], v)


def test_compare_counts():
    base = dict(ok='1101')
    other = dict(ok='0111')
    c = R.compare(base, other, [0, 1, 2, 3])
    assert c['right_to_wrong'] == 1 and c['wrong_to_right'] == 1 and c['rw_items'] == [0] and c['wr_items'] == [2]
    assert R.compare(base, other, [1, 3])['right_to_wrong'] == 0


def test_find_reproduces_the_reported_counts():
    import rp_find
    data = os.environ.get('RV_DATA_DIR') or 'E:/research/pause2/data/wikibigedit'
    if not Path(data).exists() or not (rp_find.records_dir() / 'stream_D0.json.gz').exists():
        pytest.skip('WikiBigEdit or the FP-12 records are not available')
    res = rp_find.find('corr/off', data)
    t = res['totals']
    assert (t['eligible'], t['degraded'], t['kept_right_turned_wrong_under_092'], t['protection'],
            t['protection_right_to_wrong'], t['protection_wrong_to_right'], t['degraded_repaired_by_092']) == \
        (1831, 2, 26, 1632, 46, 9, 2)
    assert {(d['stream'], d['uid']) for d in res['degraded']} == set(R.TARGETS.items())
