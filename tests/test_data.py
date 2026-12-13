import importlib.util
import json
import copy

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest
import torch

from tests.fixtures import make_competition


def data_api():
    assert importlib.util.find_spec("avito_5090.data") is not None, "Avito data pipeline is missing"
    from avito_5090 import data
    return data


def test_real_parquet_pipeline_and_features(tmp_path):
    api = data_api()
    root = make_competition(tmp_path)
    vocab = api.build_vocab(root)
    assert "40" in vocab["category"] and "90" not in vocab["category"]
    assert vocab["event_type"]["0"] > 1
    json.dumps(vocab)
    batches = list(api.FeedDataset(root, "train", vocab, batch_size=3))
    assert sum(len(b["feed_id"]) for b in batches) == 5
    first = batches[0]
    assert first["candidate_features"].shape[-1] == 18
    assert first["candidate_vector"].shape[-1] == 128
    assert first["history_valid"].dtype == torch.bool
    assert not first["history_valid"][0].any()
    assert first["candidate_features"][0, 1, 5:10].tolist() == [1.] * 5
    assert first["candidate_features"][0, 1, 13] == 1
    assert first["candidate_features"][0, 0, 10] == pytest.approx(np.log1p(6))
    assert torch.isfinite(first["candidate_features"]).all()
    assert first['worker_id'] == 0
    assert all(t.device.type == "cpu" for name, t in first.items() if name != 'worker_id')
    test_batches = list(api.FeedDataset(root, "test", vocab))
    assert "target" not in test_batches[0]
    assert test_batches[0]["category"][0, 1] == 1
    assert test_batches[0]["candidate_vector"][0, 0, 2] == 1


def test_memmap_missing_and_bounds(tmp_path):
    data_api()
    from avito_5090.data.embeddings import EmbeddingStore
    root = make_competition(tmp_path)
    store = EmbeddingStore(root / "train")
    assert np.array_equal(store.gather([-1]), np.zeros((1, 128), np.float32))
    for invalid in ([-2], [6]):
        with pytest.raises(ValueError, match="index|indices"):
            store.gather(invalid)
    meta = root / "train/item_embeddings/data.meta"
    metadata = json.loads(meta.read_text())
    metadata["shape"] = [7, 128]
    meta.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="bytes|size"):
        EmbeddingStore(root / "train")


def test_workers_cap_shuffle_and_dynamic_budget(tmp_path):
    api = data_api()
    root = make_competition(tmp_path, feeds_per_split=9)
    vocab = api.build_vocab(root)
    dataset = api.FeedDataset(root, "train", vocab, batch_size=4, max_feeds=7,
                              shuffle=True, buffer_size=4, max_pair_cells=32)
    def ids(loader):
        return [int(x) for batch in loader for x in batch["feed_id"]]
    baseline = ids(dataset)
    assert baseline == ids(dataset)
    assert sorted(baseline) == list(range(7))
    # The default CPU tensor handoff requires a local socket on POSIX.
    import socket
    if hasattr(socket, "AF_UNIX"):
        try:
            with socket.socket(socket.AF_UNIX):
                pass
        except PermissionError:
            pytest.skip("local multiprocessing sockets unavailable")
    loader = torch.utils.data.DataLoader(dataset, batch_size=None, num_workers=2,
                                         multiprocessing_context="spawn")
    assert sorted(ids(loader)) == list(range(7))
    for batch in dataset:
        b, m = batch["candidate_valid"].shape
        assert b * m * m <= 32
    with pytest.raises(ValueError, match="budget"):
        list(api.FeedDataset(root, "train", vocab, max_candidates=1))


def test_validation_and_metadata_report(tmp_path):
    api = data_api()
    root = make_competition(tmp_path)
    vocab = api.build_vocab(root)
    before = api.data_fingerprint(root)
    (root / "test/item_embeddings/data.meta").write_text("irrelevant")
    assert api.data_fingerprint(root) == before
    report = api.inspect_data(root, splits=("train", "val"), max_feeds=2)
    json.dumps(report)
    assert report["splits"]["train"]["feeds_scanned"] == 2
    path = root / "train/impressions/part-0.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["target"] = [2, 0]
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match="train.*feed.*0|feed.*0.*train"):
        list(api.FeedDataset(root, "train", vocab))


def test_batch_gather_deduplicated_features_and_no_label_leakage(tmp_path):
    api = data_api()
    root = make_competition(tmp_path)
    vocab = api.build_vocab(root)
    feeds = pq.read_table(root / "train/impressions/part-0.parquet").to_pylist()[1:3]
    class CountingStore:
        def __init__(self):
            self.store = api.EmbeddingStore(root / "train")
            self.calls = []
        def gather(self, indices):
            self.calls.append(indices.copy())
            return self.store.gather(indices)
    store = CountingStore()
    first = api.collate_feeds(feeds, vocab, store)
    assert len(store.calls) == 1
    assert len(store.calls[0]) == len(np.unique(store.calls[0]))
    # 第一个历史向量与候选余弦为 4/5，缺失历史不进入 mean 分母。
    assert first["candidate_features"][0, 0, 14] == .5
    assert first["candidate_features"][0, 0, 15] == 1
    assert first["candidate_features"][0, 0, 16] == pytest.approx(.8)
    assert first["candidate_features"][0, 0, 17] == pytest.approx(.8)
    changed = copy.deepcopy(feeds)
    for feed in changed:
        feed["feed_id"] += 10000
        feed["target"] = [1 - x for x in feed["target"]]
        feed["pos"] = [999] * len(feed["item_id"])
    second = api.collate_feeds(changed, vocab, store)
    for name in first:
        if name not in ("feed_id", "target"):
            assert torch.equal(first[name], second[name]), name
    permuted = copy.deepcopy(feeds)
    for feed in permuted:
        for name in ("item_id", "category_id", "item_id__embedding_idx", "target", "pos", *[f"f{k}" for k in range(1, 6)]):
            feed[name].reverse()
    third = api.collate_feeds(permuted, vocab, store)
    for i, feed in enumerate(feeds):
        n = len(feed["item_id"])
        assert torch.equal(first["candidate_features"][i, :n].flip(0), third["candidate_features"][i, :n])


@pytest.mark.parametrize("field,value,match", [
    ("f1", [1.], "aligned"), ("history__event_source", [], "aligned"),
    ("item_id", [100, 100, 100], "duplicate"), ("user_embedding", [0], "128"),
    ("item_id__embedding_idx", [0, -2, 0], "indices|index"),
])
def test_corrupt_feed_locates_context(tmp_path, field, value, match):
    api = data_api()
    root = make_competition(tmp_path)
    vocab = api.build_vocab(root)
    split = "val" if field == "item_id" and match == "duplicate" else "train"
    path = root / split / "impressions/part-0.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[1][field] = value
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match=match) as error:
        list(api.FeedDataset(root, split, vocab))
    assert f"feed_id={1001 if split == 'val' else 1}" in str(error.value)
    assert split in str(error.value)
    assert "part-0.parquet" in str(error.value)


def test_duplicate_feed_across_rowgroups_rejected_before_workers(tmp_path):
    api = data_api()
    root = make_competition(tmp_path)
    vocab = api.build_vocab(root)
    path = root / "train/impressions/part-0.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[-1]["feed_id"] = rows[0]["feed_id"]
    pq.write_table(pa.Table.from_pylist(rows), path, row_group_size=2)
    with pytest.raises(ValueError, match="duplicate feed"):
        api.FeedDataset(root, "train", vocab)
def test_infinity_is_rejected_with_field_context(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from tests.fixtures import make_competition
    from avito_5090.data import inspect_data
    root = make_competition(tmp_path / "infinite")
    path = root / "train/impressions/part-0.parquet"
    table = pq.read_table(path)
    rows = table.to_pylist()
    rows[0]["f1"][0] = float("inf")
    pq.write_table(pa.Table.from_pylist(rows, schema=table.schema), path)
    import pytest
    with pytest.raises(ValueError, match="feed_id=.*f1.*inf"):
        inspect_data(root, max_feeds=1, splits=("train",))

