"""Feed-balanced legacy ranking objective or BCE + hard-pair ablation."""
import math

import torch
from torch.nn import functional as F


def ranking_loss(logits, target, valid, list_weight=1., lambda_weight=.5, bce_weight=.1, pair_chunk=128, *, check_valid=True):
    # 输入 logits/target/valid 都按 [B,M] 排列：B 是推荐组，M 是组内候选。
    # 在组内合并 Listwise、可选配对和 BCE。返回每组损失与诊断项；外层再按实际组数归一。
    # Listwise 和配对损失是排序代理，不能据训练损失直接断言 NDCG 提升。
    logits, target = logits.float(), target.float()
    if check_valid and not valid.any(dim=1).all():
        raise ValueError("empty candidate feed")
    if pair_chunk < 1:
        raise ValueError("pair_chunk must be positive")
    # padding 采用有限的 log-prob 再乘标签，避免 0 * -inf 导致 NaN。
    masked = logits.masked_fill(~valid, -torch.inf)
    log_prob = F.log_softmax(masked, dim=1).masked_fill(~valid, 0.)
    positive = (target * valid).sum(1)
    list_loss = -(log_prob * target * valid).sum(1) / positive.clamp_min(1.)
    bce = (F.binary_cross_entropy_with_logits(logits, target, reduction="none") * valid).sum(1) / valid.sum(1)
    # 零锚点不能对整行（含padding）求和：多个有限极值相加也可能溢出。
    pair_loss = logits[:, 0] * 0.
    if lambda_weight:
        # 旧版逐 feed 的 s[mask]/nonzero 必须回主机获取动态长度，且每个 peer 都重复。
        # 现在排序、rank、pair 沿 batch 并行；padding 排在有效候选后，stable 保留同分原顺序。
        # 仍按单 feed 计算全量正负 pair，未改为跨 feed 比较或负例抽样。
        m = logits.shape[1]
        with torch.no_grad():
            positions = torch.arange(m, device=logits.device)
            order = torch.argsort(masked.detach(), dim=1, descending=True, stable=True)
            ranks = torch.zeros_like(order).scatter_(1, order, positions.expand_as(order))
            discounts = 1. / torch.log2(ranks.float() + 2.)
            ideal_discounts = 1. / torch.log2(positions.float() + 2.)
            idcg = (ideal_discounts[None] * (positions[None] < positive[:, None])).sum(1).clamp_min(1e-12)
            pos_mask = (target > 0) & valid
            neg_mask = (target == 0) & valid
        numerator, denominator = pair_loss, torch.zeros_like(pair_loss)
        # 单次临时张量 [B,pair_chunk,M]；autograd保存的各tile总量仍为 O(B*M²)，
        # 受装批pair预算约束；不是整个训练集的 N×N 矩阵。
        # 不按动态正例数量分块，因此循环次数只取决于静态候选桶 M，可用于后续图重放。
        for start in range(0, m, pair_chunk):
            end = min(start + pair_chunk, m)
            keep = pos_mask[:, start:end, None] & neg_mask[:, None, :]
            weight = (discounts[:, start:end, None] - discounts[:, None, :]).abs() / idcg[:, None, None]
            weight = weight.masked_fill(~keep, 0.)
            difference = (logits[:, None, :] - logits[:, start:end, None]).masked_fill(~keep, 0.)
            numerator = numerator + (F.softplus(difference) * weight).sum((1, 2))
            denominator = denominator + weight.sum((1, 2))
        pair_loss = numerator / denominator.clamp_min(1e-12)
    result = list_weight * list_loss + lambda_weight * pair_loss + bce_weight * bce
    return result, {"list": list_loss.detach(), "lambda": pair_loss.detach(), "bce": bce.detach()}


def distillation_loss(student, teacher, valid, temperature=2.):
    # 教师分数从计算图分离；在同一组的有效候选上对温度缩放后的 softmax 做 KL。
    # 这是相对排序蒸馏，不是逐条转化概率蒸馏。
    s = F.log_softmax((student.float() / temperature).masked_fill(~valid, -torch.inf), dim=1)
    t = F.log_softmax((teacher.detach().float() / temperature).masked_fill(~valid, -torch.inf), dim=1)
    safe_s, safe_t = s.masked_fill(~valid, 0.), t.masked_fill(~valid, 0.)
    return (safe_t.exp() * (safe_t - safe_s) * valid).sum(1) * temperature ** 2


def bce_hard_pair_loss(logits, target, valid, hard_weight=.25, k=20, margin=.2, *, check_valid=True):
    """Per-feed BCE + hard_weight * mean softplus(margin + top-negative - positive).

    All valid positives are paired only with the highest-scoring at most k valid
    negatives in their own feed. Feeds with no positive-negative pair have zero
    hard-pair loss. Padding is removed before arithmetic, not merely afterwards.
    """
    if (isinstance(k, bool) or not isinstance(k, int) or k < 1
            or isinstance(hard_weight, bool) or not isinstance(hard_weight, (int, float))
            or not math.isfinite(hard_weight) or hard_weight < 0
            or isinstance(margin, bool) or not isinstance(margin, (int, float))
            or not math.isfinite(margin) or margin < 0):
        raise ValueError("hard_weight/margin must be finite and nonnegative; k must be a positive integer")
    if check_valid and not valid.any(dim=1).all():
        raise ValueError("empty candidate feed")
    scores = logits.float().masked_fill(~valid, 0.)
    labels = target.float().masked_fill(~valid, 0.)
    bce = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
    bce = bce.masked_fill(~valid, 0.).sum(1) / valid.sum(1)
    positive, negative = (labels > 0) & valid, (labels == 0) & valid
    indices = scores.detach().masked_fill(~negative, -torch.inf).topk(min(k, scores.shape[1]), dim=1).indices
    top_scores, present = scores.gather(1, indices), negative.gather(1, indices)
    keep = positive[:, :, None] & present[:, None, :]
    # B x M x k within a microbatch, never an all-dataset pair matrix.
    difference = (margin + top_scores[:, None, :] - scores[:, :, None]).masked_fill(~keep, 0.)
    hard = (F.softplus(difference) * keep).sum((1, 2)) / keep.sum((1, 2)).clamp_min(1)
    return bce + hard_weight * hard, {"bce": bce.detach(), "hard": hard.detach()}


def mutual_ranking_loss(outputs, target, valid, config, *, check_valid=True):
    # 各模型分别计算组内损失，再取模型均值。输出仍按组保留，由训练器负责跨批累积。
    terms, logs = [], {}
    for i, output in enumerate(outputs):
        loss_type = getattr(config, "loss_type", "legacy")
        if loss_type in ("listwise", "bce", "bce_hard_pair"):
            if loss_type == "listwise":
                if check_valid and not valid.any(dim=1).all():
                    raise ValueError("empty candidate feed")
                masked = output.float().masked_fill(~valid, -torch.inf)
                log_prob = F.log_softmax(masked, dim=1).masked_fill(~valid, 0.)
                labels = target.float()
                positive = (labels * valid).sum(1)
                value = -(log_prob * labels * valid).sum(1) / positive.clamp_min(1.)
                parts = {"list": value.detach()}
            elif loss_type == "bce":
                if check_valid and not valid.any(dim=1).all():
                    raise ValueError("empty candidate feed")
                scores = output.float().masked_fill(~valid, 0.)
                labels = target.float().masked_fill(~valid, 0.)
                bce = F.binary_cross_entropy_with_logits(scores, labels, reduction="none")
                value = bce.masked_fill(~valid, 0.).sum(1) / valid.sum(1)
                parts = {"bce": value.detach()}
            else:
                value, parts = bce_hard_pair_loss(output, target, valid, config.hard_weight,
                                                  config.hard_negative_k, config.hard_margin,
                                                  check_valid=check_valid)
            parts.update(total=value.detach())
            terms.append(value)
            for name, part in parts.items():
                logs[f"peer{i}_{name}"] = part.mean()
            continue
        value, parts = ranking_loss(output, target, valid, config.list_weight, config.lambda_weight, config.bce_weight, check_valid=check_valid)
        dml = torch.zeros_like(value)
        if len(outputs) > 1 and config.dml_weight:
            teachers = [distillation_loss(output, other, valid, config.temperature)
                        for j, other in enumerate(outputs) if j != i]
            dml = torch.stack(teachers).mean(0)
            value = value + config.dml_weight * dml
        # 此前 engine 丢弃分项；现在保留未乘权重的 DML 与加权 total，便于定位谁主导目标。
        parts.update(dml=dml.detach(), total=value.detach())
        terms.append(value)
        for name, part in parts.items():
            # 诊断值先保留为 detach tensor；每个 peer/损失项都 float() 会触发频繁 GPU→CPU 同步。
            logs[f"peer{i}_{name}"] = part.mean()
    return torch.stack(terms).mean(0), logs
