from dataclasses import replace
from pathlib import Path

import pyarrow.parquet as pq
import pytest
import torch

from avito_5090.config import config_from_dict, load_config
from avito_5090.data import build_vocab
from avito_5090.diagnostics import ValidationDiagnostics, analyze_run
from avito_5090.engine import dataset
from avito_5090.model import MutualRanker
from tests.fixtures import make_competition


CONFIGS = Path(__file__).resolve().parents[1] / 'configs'


def test_run_config_changes_only_requested_settings():
    baseline = load_config(CONFIGS / 'full_5090_listwise.yaml')
    config_path = CONFIGS / 'ep6_single_raw5.yaml'
    assert config_path.is_file(), 'missing single-Peer raw5 experiment config'
    cfg = load_config(config_path)
    assert cfg.model == replace(baseline.model, peers=1, raw_candidate_features=True)
    assert cfg.train == replace(baseline.train, epochs=1, serve_mode='single')
    assert cfg.model.explicit_dim == 5
    assert config_from_dict(cfg.to_dict()) == cfg


def test_official_fields_are_the_only_candidate_scalars_in_every_split(tmp_path):
    data = make_competition(tmp_path / 'data', feeds_per_split=3)
    vocab = build_vocab(data)
    base = load_config(CONFIGS / 'full_5090_listwise.yaml')
    assert hasattr(base.model, 'raw_candidate_features'), 'raw-only collation has not been wired'
    raw = replace(base.model, raw_candidate_features=True)
    for split in ('train', 'val', 'test'):
        old = list(dataset(data, split, vocab, base.train, model_config=base.model))
        new = list(dataset(data, split, vocab, base.train, model_config=raw))
        assert len(old) == len(new) and old
        for a, b in zip(old, new, strict=True):
            torch.testing.assert_close(b['candidate_features'], a['candidate_features'][..., :5])
            torch.testing.assert_close(b['candidate_features'][~b['candidate_valid']], torch.zeros_like(b['candidate_features'][~b['candidate_valid']]))
            for k in a.keys() - {'candidate_features'}:
                torch.testing.assert_close(b[k], a[k])
    example = next(iter(dataset(data, 'val', vocab, base.train, model_config=raw)))
    by_feed = {int(v): i for i, v in enumerate(example['feed_id'])}
    row = example['candidate_features'][by_feed[1000]]
    assert row[0].tolist() == [1., 2., 3., 4., 5.]
    assert row[1].tolist() == [0.] * 5


def test_one_peer_and_all_candidate_entry_widths():
    cfg = load_config(CONFIGS / 'ep6_single_raw5.yaml')
    vocab = {'category': {}, 'event_type': {}, 'event_source': {}}
    model = MutualRanker(replace(cfg.model, user_buckets=16, item_buckets=16), vocab)
    assert len(model.peers) == 1
    peer = model.peers[0]
    assert len(peer.blocks) == 6
    for projection in (peer.item_projection_w, peer.item_projection_h):
        assert next(layer for layer in projection if isinstance(layer, torch.nn.Linear)).in_features == 165
    assert peer.head[0].in_features == 253


def test_raw_validation_keeps_primary_metrics_without_derived_columns(tmp_path):
    data = make_competition(tmp_path / 'data', feeds_per_split=3)
    vocab = build_vocab(data)
    cfg = load_config(CONFIGS / 'full_5090_listwise.yaml')
    batch = next(iter(dataset(data, 'val', vocab, cfg.train, model_config=cfg.model)))
    batch['candidate_features'] = batch['candidate_features'][..., :5].contiguous()
    scores = torch.zeros_like(batch['target'])
    directory = tmp_path / 'diagnostics/epoch_0001'
    with ValidationDiagnostics(directory, 1, 1, 1, vocab, raw_candidate_features=True) as writer:
        writer.add(batch, [scores], serve_mode='single')
        summary = writer.finish()
    analysis = analyze_run(tmp_path)
    assert summary['metrics']['served']['ndcg'] == pytest.approx(analysis['epochs'][0]['ndcg'])
    assert summary['metrics']['cosine_baseline'] is None
    assert not any(s['dimension'] == 'missing_embedding' for s in summary['slices'])
    columns = pq.read_schema(directory / 'candidates.parquet').names
    assert columns[-5:] == ['f1', 'f2', 'f3', 'f4', 'f5']
    assert 'f1_missing' not in columns and 'cosine' not in columns
