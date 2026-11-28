"""限容量补到 32 个前缀的 CPU 单测（RUN_PLAN_EXT.md §1）：新前缀的保护题桶、角色清单审计，以及微型随机 Qwen3 上用新清单
跑一个新前缀的整前缀冒烟（需要真实 tokenizer；CAP_SKIP_SLOW=1 时跳过）。"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cap_analysis as A  # noqa: E402
import cap_data as CD  # noqa: E402
import cap_roles_ext as X  # noqa: E402

EXT = HERE / 'data' / 'roles_ext'


def test_extension_buckets_are_disjoint_and_unreserved():
    pairs = [X.ext_bucket(n) for n in X.PREFIXES]
    assert len(X.PREFIXES) == 24 and X.PREFIXES[0] == 'dev-24' and X.PREFIXES[-1] == 'dev-47'
    assert len(set(pairs)) == 24
    assert {s for s, _ in pairs} == set(range(24, 32)) and {b for _, b in pairs} == {0, 1, 2}
    for bad in ('dev-23', 'dev-48', 'conf-24'):
        with pytest.raises(ValueError):
            X.ext_bucket(bad)


@pytest.mark.skipif(not (EXT / 'manifest.json').exists(), reason='extension role list not built')
def test_extension_role_list_audit():
    m = json.loads((EXT / 'manifest.json').read_text(encoding='utf-8'))
    for n, h in m['files'].items():
        assert CD.sha(EXT / n) == h, n
    e = m['extension']
    assert e['prefixes'] == X.PREFIXES
    assert all(v == 0 for v in e['shared_with_first_batch'].values())
    assert e['protection_in_reserved_buckets'] == 0 and e['protection_outside_24_31'] == 0
    assert e['protection_sub_bucket_rule_holds'] and e['protection_repeated'] == 0 and e['public_same_as_first_batch']
    assert all(v == 0 for v in m['overlaps'].values())
    assert min(e['protection_candidates'].values()) >= 600
    for p in m['prefixes'].values():
        assert len(p['preload_groups']) == 8 and all(v == 8 for v in p['preload_groups'].values())


def real_model_dir():
    for p in (os.environ.get('CAP_MODEL'), 'E:/research/pause2/models/qwen3_0.6b_base', '/workspace/models/qwen3_0.6b_base'):
        if p and (Path(p) / 'tokenizer.json').exists():
            return Path(p)
    return None


@pytest.mark.skipif(os.environ.get('CAP_SKIP_SLOW') == '1', reason='slow test skipped')
def test_tiny_extension_prefix_end_to_end(tmp_path, monkeypatch):
    src = real_model_dir()
    if src is None or not (EXT / 'roles_dev.json.gz').exists():
        pytest.skip('real tokenizer or extension role list not available')
    from transformers import Qwen3Config, Qwen3ForCausalLM
    torch.manual_seed(0)
    cfg = Qwen3Config(vocab_size=151936, hidden_size=32, intermediate_size=48, num_hidden_layers=10,
                      num_attention_heads=2, num_key_value_heads=1, head_dim=16, max_position_embeddings=512,
                      tie_word_embeddings=True)
    tiny = tmp_path / 'tiny'
    Qwen3ForCausalLM(cfg).to(torch.bfloat16).save_pretrained(tiny)
    for n in ('tokenizer.json', 'tokenizer_config.json', 'vocab.json', 'merges.txt'):
        if (src / n).exists():
            shutil.copy(src / n, tiny / n)
    import cap_run as R
    monkeypatch.setenv('CAP_SCREEN_MAX', '96')
    env = R.Env(tiny, EXT, 'cpu', small=64)
    assert sorted(env.roles) == X.PREFIXES
    env.roles = {'dev-24': dict(env.roles['dev-24'])}
    env.roles['dev-24']['futures'] = env.roles['dev-24']['futures'][:2]
    rec = R.run_prefix(env, 'dev-24', checks_all_branches=False, log=lambda *a, **k: None)
    c = rec['checks']
    assert c['empty_table_equals_base'] and c['public_history_identical']
    assert all(v['bytes_equal'] and v['rerun_identical'] for v in c['keep'].values())
    assert all(x['digest_equal'] and x['eval_identical'] for x in c['reload_reproduces_next_write'])
    assert c['compile_reproducible']['bitwise']
    assert rec['protection']['pool'] == len(env.roles['dev-24']['protection']) and rec['protection']['checked'] <= 96
    stats = A.prefix_stats(rec)
    assert stats['G'].shape == (2, 3, 2)
