"""Feed-balanced legacy ranking objective or BCE + hard-pair ablation."""
import math

import torch
from torch.nn import functional as F


def ranking_loss(logits, target, valid, list_weight=1., lambda_weight=.5, bce_weight=.1, pair_chunk=128, *, check_valid=True):
    # 原版实现：trainer.py:_train_step 对 label_type==2 的逐条标签做 BCE；pair_loss_value=0 仅留兼容接口。
    # 原版目的：拟合 pCVR 二分类概率，按 AUC/Logloss 评估，不直接优化每个 feed 的候选次序。
    # 本版改动：改读 Avito target[B,M]，组合多正例 listwise、NDCG 交换权重的 pairwise 和辅助 BCE。
    # 适配目的：监督信号对应 feed 内排序；先在每个 feed 内归约，再由外层按 feed 等权求平均。
    # 边界：这是目标函数重写；listwise/LambdaRank 是 NDCG 的代理目标，不保证实际 NDCG 必然提高。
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
    # 原版实现：dml.py 在逐条 sigmoid 转化概率上做 MSE 或 binary KL，教师预测 detach。
    # 原版目的：让各 peer 学习其他模型的转化预测，同时阻断教师方向的反传。
    # 本版改动：在同一 feed 的有效候选上形成 softmax 排序分布，计算带温度/T² 的 KL；仍 detach 教师。
    # 适配目的：互学习的对象变成候选间相对偏好，而非把每个候选当互不相关的二分类概率。
    # 教师 detach，且在有效候选内计算，防止 KL 中 0 * (-inf - -inf)。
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
    # 原版实现：DMLTrainer 对各 peer 的监督 BCE 求和，再加互学习项。
    # 原版目的：一次 backward 更新所有 peer；detach 保证每个 peer 只接收其学生损失的梯度。
    # 本版改动：每个 peer 使用上述 feed 排序目标，最后对 peer 求平均，并保留每 feed 的 loss 向量。
    # 适配目的：peer 数和动态 microbatch 大小不会直接放大损失尺度；engine 再按真实 feed 数累积。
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
