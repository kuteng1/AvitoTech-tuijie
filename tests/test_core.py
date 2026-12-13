import importlib
import importlib.util

import numpy as np
import pytest
import torch


def load(name):
    assert importlib.util.find_spec(f"avito_5090.{name}") is not None, f"missing implementation: {name}"
    return importlib.import_module(f"avito_5090.{name}")


def test_official_ndcg_ties_empty_and_feed_weighting():
    metric = load("metrics")
    labels = [np.array([1, 0, 1]), np.array([0, 0]), np.array([0, 1])]
    scores = [np.zeros(3), np.ones(2), np.array([0., 1.])]
    expected = ((1 / np.log2(3) + 1 / np.log2(4)) / (1 + 1 / np.log2(3)) + 2) / 3
    result = metric.compute_metrics(labels, scores)
    assert result["ndcg"] == pytest.approx(expected, abs=1e-12)
    assert result["ndcg_at_10"] == pytest.approx(expected, abs=1e-12)
    assert result["groups"] == 3
    assert result["groups_without_positives"] == 1


def test_masked_ranking_losses_are_finite_and_feed_independent():
    module = load("losses")
    logits = torch.tensor([[1., 0., 777.], [0., 0., 999.]], requires_grad=True)
    target = torch.tensor([[1., 0., 0.], [0., 0., 0.]])
    valid = torch.tensor([[True, True, False], [True, True, False]])
    per_feed, _ = module.ranking_loss(logits, target, valid)
    assert per_feed.shape == (2,)
    assert torch.isfinite(per_feed).all()
    per_feed.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[:, 2].eq(0).all()
    alone, _ = module.ranking_loss(logits[:1, :2], target[:1, :2], valid[:1, :2])
    torch.testing.assert_close(alone, per_feed[:1])


def test_distillation_detaches_teacher():
    module = load("losses")
    student = torch.tensor([[1., 0., 7.]], requires_grad=True)
    teacher = torch.tensor([[0., 2., 8.]], requires_grad=True)
    valid = torch.tensor([[True, True, False]])
    module.distillation_loss(student, teacher, valid, 2.).sum().backward()
    assert teacher.grad is None
    assert student.grad[0, 2] == 0
    assert torch.isfinite(student.grad).all()


def test_config_rejects_unknown_and_invalid_shapes(tmp_path):
    module = load("config")
    path = tmp_path / "bad.yaml"
    path.write_text("model:\n  widht: 8\n")
    with pytest.raises(ValueError, match="widht"):
        module.load_config(path)
    with pytest.raises(ValueError):
        module.ModelConfig(width=15, heads=4)
