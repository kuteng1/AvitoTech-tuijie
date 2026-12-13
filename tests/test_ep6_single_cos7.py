from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import torch

from avito_5090.config import config_from_dict, load_config
from avito_5090.data import build_vocab
from avito_5090.diagnostics import ValidationDiagnostics, analyze_run, feature_names
from avito_5090.engine import dataset
from avito_5090.model import MutualRanker
from tests.fixtures import make_competition

CONFIGS = Path(__file__).resolve().parents[1] / 'configs'
RAW5 = CONFIGS / 'ep6_single_raw5.yaml'
COS7 = CONFIGS / 'ep6_single_cos7.yaml'
COLS = [0, 1, 2, 3, 4, 11, 16]
NAMES = [f'f{i}' for i in range(1, 6)] + ['cosine', 'history_max_cosine']


def test_config_diff_and_single_peer_shapes():
    assert COS7.is_file(), 'seven-column config has not been added'
    raw, cfg = load_config(RAW5), load_config(COS7)
    assert cfg.model == replace(raw.model, keep_candidate_cosines=True)
    assert cfg.train == raw.train and cfg.train.epochs == 1
    assert cfg.model.explicit_dim == 7
    assert config_from_dict(cfg.to_dict()) == cfg
    vocab = {'category': {}, 'event_type': {}, 'event_source': {}}
    model = MutualRanker(replace(cfg.model, user_buckets=16, item_buckets=16), vocab)
    assert len(model.peers) == 1 and len(model.peers[0].blocks) == 6
    peer = model.peers[0]
    assert peer.item_projection_w[0].in_features == peer.item_projection_h[0].in_features == 167
    assert peer.head[0].in_features == 255


def test_exact_original_subset_in_all_splits(tmp_path):
    assert hasattr(load_config(RAW5).model, 'keep_candidate_cosines'), 'seven-column collation has not been wired'
    data = make_competition(tmp_path / 'data', feeds_per_split=5)
    vocab = build_vocab(data)
    cfg = load_config(COS7)
    legacy = replace(cfg.model, raw_candidate_features=False, keep_candidate_cosines=False)
    for split in ('train', 'val', 'test'):
        old = list(dataset(data, split, vocab, cfg.train, model_config=legacy))
        new = list(dataset(data, split, vocab, cfg.train, model_config=cfg.model))
        assert len(old) == len(new) and new
        for a, b in zip(old, new, strict=True):
            torch.testing.assert_close(b['candidate_features'], a['candidate_features'][..., COLS], atol=0., rtol=0.)
            assert b['candidate_features'].shape[-1] == 7
            for k in a.keys() - {'candidate_features'}:
                torch.testing.assert_close(b[k], a[k], atol=0., rtol=0.)
            valid = b['candidate_valid']
            hist = b['history_valid'].any(1)
            assert torch.all(b['candidate_features'][~hist, :, 6] == 0.)
            assert torch.all(b['candidate_features'][~valid] == 0.)
        assert any(torch.count_nonzero(b['candidate_features'][..., 6]) for b in new)


def test_validation_writes_only_exact_seven_named_columns(tmp_path):
    assert COS7.is_file(), 'seven-column config has not been added'
    data = make_competition(tmp_path / 'data', feeds_per_split=5)
    vocab = build_vocab(data)
    cfg = load_config(COS7)
    batch = next(iter(dataset(data, 'val', vocab, cfg.train, model_config=cfg.model)))
    scores = torch.zeros_like(batch['target'])
    directory = tmp_path / 'diagnostics/epoch_0001'
    with ValidationDiagnostics(directory, 1, 1, 1, vocab, raw_candidate_features=True, keep_candidate_cosines=True) as writer:
        writer.add(batch, [scores], serve_mode='single')
        summary = writer.finish()
    analysis = analyze_run(tmp_path)
    assert summary['metrics']['served']['ndcg'] == pytest.approx(analysis['epochs'][0]['ndcg'])
    assert summary['metrics']['cosine_baseline'] is not None
    assert not any(s['dimension'] == 'missing_embedding' for s in summary['slices'])
    assert feature_names(raw_candidate_features=True, keep_candidate_cosines=True) == NAMES
    assert pq.read_schema(directory / 'candidates.parquet').names[-7:] == NAMES
