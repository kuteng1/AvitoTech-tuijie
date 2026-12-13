"""Objective/gradient and no-dynamic-index tests for batched ranking loss."""
import pytest
import torch
from torch.nn import functional as F

from avito_5090.losses import ranking_loss, mutual_ranking_loss
from avito_5090.config import TrainConfig


def reference(logits, target, valid, lw=1., pw=.5, bw=.1):
    """Small-fixture scalar reference, independent of the batched implementation."""
    results, lists, pairs, bces = [], [], [], []
    for score, y, keep in zip(logits, target, valid):
        s, labels = score[keep].float(), y[keep].float()
        positive = torch.nonzero(labels > 0).flatten()
        negative = torch.nonzero(labels == 0).flatten()
        ll = -(F.log_softmax(s, 0)*labels).sum()/labels.sum().clamp_min(1)
        bc = F.binary_cross_entropy_with_logits(s, labels)
        pl = s.sum()*0
        if positive.numel() and negative.numel() and pw:
            with torch.no_grad():
                order = torch.argsort(s.detach(), descending=True, stable=True)
                ranks = torch.argsort(order)
                discounts = torch.reciprocal(torch.log2(ranks.float()+2))
                idcg = torch.reciprocal(torch.log2(torch.arange(len(positive), device=s.device).float()+2)).sum()
                weights = (discounts[positive,None]-discounts[negative][None,:]).abs()/idcg
            pl = (F.softplus(s[negative][None,:]-s[positive,None])*weights).sum()/weights.sum().clamp_min(1e-12)
        results.append(lw*ll+pw*pl+bw*bc)
        lists.append(ll); pairs.append(pl); bces.append(bc)
    return torch.stack(results), {'list':torch.stack(lists), 'lambda':torch.stack(pairs), 'bce':torch.stack(bces)}


def inputs(m, device):
    generator = torch.Generator().manual_seed(33+m)
    logits = torch.randn(6,m,generator=generator)
    target = (torch.rand(6,m,generator=generator)>.65).float()
    valid = torch.rand(6,m,generator=generator)>.3
    valid[:,0] = True
    target[0] = 0
    target[1] = 1
    logits[2] = 0  # ties must preserve the original stable ranking semantics
    logits[3] *= 20
    target[~valid] = 0
    logits[~valid] = 777
    return logits.to(device), target.to(device), valid.to(device)


@pytest.mark.parametrize('device', ['cpu','cuda'])
@pytest.mark.parametrize('m', [1,7,129,300])
@pytest.mark.parametrize('pair_weight', [.5,0.])
def test_vectorized_matches_reference_values_and_gradients(device,m,pair_weight):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA not installed')
    scores, target, valid = inputs(m, device)
    a = scores.clone().requires_grad_(True)
    b = scores.clone().requires_grad_(True)
    actual, parts = ranking_loss(a,target,valid,lambda_weight=pair_weight,pair_chunk=31,check_valid=False)
    expected, ref_parts = reference(b,target,valid,pw=pair_weight)
    torch.testing.assert_close(actual,expected,atol=2e-6,rtol=2e-6)
    for name in parts:
        torch.testing.assert_close(parts[name],ref_parts[name],atol=2e-6,rtol=2e-6)
    weights = torch.arange(1,7,device=device).float()
    (actual*weights).sum().backward()
    (expected*weights).sum().backward()
    torch.testing.assert_close(a.grad,b.grad,atol=2e-6,rtol=2e-6)
    assert torch.equal(a.grad[~valid], torch.zeros_like(a.grad[~valid]))


def test_validated_hot_path_has_no_nonzero_or_scalar_extraction():
    logits,target,valid = inputs(7,'cpu')
    logits.requires_grad_(True)
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU], acc_events=True) as prof:
        value,_ = ranking_loss(logits,target,valid,check_valid=False)
        value.sum().backward()
    names = {e.key for e in prof.key_averages()}
    assert 'aten::nonzero' not in names
    assert 'aten::_local_scalar_dense' not in names


@pytest.mark.parametrize('device',['cpu','cuda'])
@pytest.mark.parametrize('pair_weight',[.5,0.])
@pytest.mark.parametrize('padding', [[3e38,3e38],[3e38,-3e38]])
def test_extreme_finite_padding_cannot_overflow_pair_loss(padding,pair_weight,device):
    if device == 'cuda' and not torch.cuda.is_available(): pytest.skip('CUDA not installed')
    logits = torch.tensor([[0.,*padding]],requires_grad=True,device=device)
    target = torch.zeros_like(logits)
    valid = torch.tensor([[True,False,False]],device=device)
    actual,_ = ranking_loss(logits,target,valid,lambda_weight=pair_weight,check_valid=False)
    expected,_ = reference(logits,target,valid,pw=pair_weight)
    torch.testing.assert_close(actual,expected)
    actual.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0,1:].eq(0).all()


def test_public_api_still_rejects_empty_feed():
    logits = torch.zeros(2,3)
    valid = torch.tensor([[True,False,False],[False,False,False]])
    with pytest.raises(ValueError,match='empty candidate'):
        ranking_loss(logits,logits,valid)


def test_mutual_validated_hot_path_matches_default_and_keeps_teacher_detach():
    logits,target,valid = inputs(7,'cpu')
    cfg = TrainConfig()
    first = [logits.clone().requires_grad_(True), (-logits/2).clone().requires_grad_(True)]
    second = [t.detach().clone().requires_grad_(True) for t in first]
    a, _ = mutual_ranking_loss(first,target,valid,cfg,check_valid=False)
    b, _ = mutual_ranking_loss(second,target,valid,cfg)
    a.sum().backward(); b.sum().backward()
    torch.testing.assert_close(a,b)
    for x,y in zip(first,second): torch.testing.assert_close(x.grad,y.grad)
