"""Official Avito binary-gain NDCG, with streaming equal-feed aggregation."""
import numpy as np


class MetricAccumulator:
    # 原版实现：trainer.py:_compute_binary_auc 汇集逐条预测计算 ROC AUC，trainer 按 AUC 选 checkpoint。
    # 原版目的：衡量 pCVR 样本总体的正负区分能力；这种全局指标不对应 Avito 的 feed 等权评价。
    # 本版改动：对每个 feed 独立计算完整 NDCG/@10/@30，只累计三个和与计数。
    # 适配目的：严格对齐 baseline/calculate_metrics.py 的同分/无正例规则，并避免保留全部 val 预测。
    # 来源边界：这里的 NDCG 语义来自 Avito 官方 baseline，不是从 UniDot 的 AUC 公式改名而来。
    def __init__(self):
        self.sums = np.zeros(3, dtype=np.float64)
        self.groups = self.rows = self.positives = self.empty = 0

    def update(self, labels, scores):
        for label, score in zip(labels, scores, strict=True):
            y, s = np.asarray(label), np.asarray(score, dtype=np.float32).astype(np.float64)
            if y.ndim != 1 or y.shape != s.shape or len(y) == 0:
                raise ValueError("each feed must have aligned nonempty 1-D labels/scores")
            if not np.isin(y, [0, 1]).all() or not np.isfinite(s).all():
                raise ValueError("binary labels and finite float32 scores required")
            # 针对官方规则：同分时负例在前；按 feed 等权，而非按候选数加权。
            ranked = y[np.lexsort((y, -s))]
            discounts = 1. / np.log2(np.arange(len(y), dtype=np.float64) + 2)
            positives = int(y.sum())
            for j, cutoff in enumerate((len(y), 10, 30)):
                denominator = discounts[:min(positives, cutoff)].sum()
                self.sums[j] += float(np.dot(ranked[:cutoff], discounts[:cutoff]) / denominator) if denominator else 1.
            self.groups += 1
            self.rows += len(y)
            self.positives += positives
            self.empty += positives == 0

    def result(self):
        if not self.groups:
            raise ValueError("no feeds available for evaluation")
        return dict(zip(("ndcg", "ndcg_at_10", "ndcg_at_30"), (self.sums / self.groups).tolist())) | {
            "groups": self.groups, "rows": self.rows, "positives": self.positives,
            "groups_without_positives": self.empty,
        }


def compute_metrics(labels, scores):
    accumulator = MetricAccumulator()
    accumulator.update(labels, scores)
    return accumulator.result()
