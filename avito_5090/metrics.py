"""Official Avito binary-gain NDCG, with streaming equal-feed aggregation."""
import numpy as np


class MetricAccumulator:
    # 只累计完整 NDCG、@10、@30 的组级和及分母，不在内存保存全量预测。
    # 这是 Avito 官方的按组等权口径；不沿用 UniDot 的整表 AUC 选模。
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
