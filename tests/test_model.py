import importlib.util

import torch


def example_batch():
    torch.manual_seed(123)
    b, m, h = 2, 3, 4
    return {
        "user_id": torch.tensor([5, 0]), "feed_id": torch.tensor([10, 11]),
        "user_vector": torch.randn(b, 128), "user_aux": torch.zeros(b, 2),
        "time_features": torch.zeros(b, 4),
        "item_id": torch.tensor([[7, 8, 9], [4, 6, 0]]),
        "category": torch.ones(b, m, dtype=torch.long),
        "candidate_vector": torch.randn(b, m, 128),
        "candidate_features": torch.randn(b, m, 18),
        "candidate_valid": torch.tensor([[1, 1, 1], [1, 1, 0]], dtype=torch.bool),
        "history_item_id": torch.ones(b, h, dtype=torch.long),
        "history_category": torch.ones(b, h, dtype=torch.long),
        "history_event_type": torch.ones(b, h, dtype=torch.long),
        "history_event_source": torch.ones(b, h, dtype=torch.long),
        "history_vector": torch.randn(b, h, 128), "history_aux": torch.zeros(b, h, 2),
        "history_valid": torch.tensor([[1, 1, 0, 0], [0, 0, 0, 0]], dtype=torch.bool),
        "target": torch.tensor([[1., 0., 1.], [0., 1., 0.]]),
    }


def build_model(checkpoint=False):
    assert importlib.util.find_spec("avito_5090.model") is not None, "missing model"
    from avito_5090.config import ModelConfig
    from avito_5090.model import MutualRanker
    cfg = ModelConfig(width=16, layers=2, history_layers=1, set_layers=1, heads=4,
                      user_buckets=32, item_buckets=64, id_dim=8, fmb_rank=4,
                      dropout=0., checkpoint_blocks=checkpoint)
    return MutualRanker(cfg, {"category": {"1": 2}, "event_type": {"1": 2}, "event_source": {"1": 2}})


def test_candidate_permutation_equivariance_and_history_encoded_once():
    model = build_model().eval()
    batch = example_batch()
    calls = []
    hook = model.peers[0].history_encoder.register_forward_hook(lambda *args: calls.append(1))
    with torch.no_grad():
        original = model(batch)
    hook.remove()
    assert len(calls) == 1
    perm = torch.tensor([2, 0, 1])
    other = dict(batch)
    for key in ("item_id", "category", "candidate_vector", "candidate_features", "candidate_valid", "target"):
        other[key] = batch[key][:, perm]
    with torch.no_grad():
        reordered = model(other)
    assert len(original) == 2
    for a, b in zip(original, reordered):
        torch.testing.assert_close(a[:, perm], b, atol=2e-5, rtol=2e-5)
        assert torch.isfinite(a).all()


def test_empty_history_backward_checkpoint_and_padding_invariance():
    model = build_model(checkpoint=True)
    batch = example_batch()
    outputs = model(batch)
    sum(x[batch["candidate_valid"]].sum() for x in outputs).backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()
    model.eval()
    padded = dict(batch)
    for key in ("item_id", "category", "candidate_vector", "candidate_features", "candidate_valid", "target"):
        shape = list(batch[key].shape)
        shape[1] = 2
        padded[key] = torch.cat([batch[key], batch[key].new_zeros(shape)], dim=1)
    with torch.no_grad():
        a, b = model(batch), model(padded)
    for x, y in zip(a, b):
        torch.testing.assert_close(x, y[:, :3], atol=2e-5, rtol=2e-5)


def test_empty_history_explicit_highway_dots_are_zero():
    model = build_model().eval()
    batch = example_batch()
    collected = []
    handle = model.peers[0].blocks[0].register_forward_hook(lambda _m, _i, out: collected.append(out[2]))
    with torch.no_grad():
        model(batch)
    handle.remove()
    # null-memory 可参与可学习分支，但不能被当成真实历史产生显式 query×history dots。
    assert collected[0][1, :, -4:].eq(0).all()
