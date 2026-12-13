"""PΔNDCG@30 and Rescue@30 against an EP6 reference ranking.

Definitions:
    DCG@30(r) = 1/log2(r+1) if r <= 30 else 0      (1-based rank)
    g_i       = max(0, DCG@30(r_i^new) - DCG@30(r_i^ref))
    IDCG@30_f = sum_{j=1..min(m,30)} 1/log2(j+1)
    PΔNDCG@30_f = sum_i g_i / IDCG@30_f
    PΔNDCG@30   = mean over feeds
    Rescue@30   = positives ranked > 30 by ref and <= 30 by new
Ties follow the project's official NDCG order: at equal score the lower label
first (negatives before positives), i.e. np.lexsort((labels, -scores)).
"""
import numpy as np


def ranks(labels, scores):
    """1-based rank per candidate, matching the official tie-break."""
    labels = np.asarray(labels)
    scores = np.asarray(scores, dtype=np.float64)
    if labels.shape != scores.shape or labels.ndim != 1 or len(labels) == 0:
        raise ValueError("aligned nonempty 1-D labels and scores required")
    if not np.isfinite(scores).all():
        raise ValueError("finite scores required")
    order = np.lexsort((labels, -scores))
    out = np.empty(len(scores), dtype=np.int64)
    out[order] = np.arange(1, len(scores) + 1)
    return out


def dcg30(rank):
    """1/log2(rank+1) inside the top 30, else 0."""
    rank = np.asarray(rank, dtype=np.float64)
    return np.where(rank <= 30, 1.0 / np.log2(np.minimum(rank, 30) + 1.0), 0.0)


def idcg30(positives):
    if positives <= 0:
        return 0.0
    j = np.arange(1, min(positives, 30) + 1, dtype=np.float64)
    return float((1.0 / np.log2(j + 1.0)).sum())


def feed_metrics(labels, ref_scores, new_scores):
    """Per-feed PΔNDCG@30 numerator/denominator plus rescue counts."""
    labels = np.asarray(labels)
    if labels.ndim != 1 or labels.shape != np.shape(ref_scores) or labels.shape != np.shape(new_scores):
        raise ValueError("per feed: aligned 1-D labels, ref scores and new scores required")
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("binary labels only")
    positive = labels == 1
    m = int(positive.sum())
    r_ref = ranks(labels, ref_scores)[positive]
    r_new = ranks(labels, new_scores)[positive]
    gain = np.maximum(0.0, dcg30(r_new) - dcg30(r_ref))
    denominator = idcg30(m)
    blind = int((r_ref > 30).sum())
    rescued = int(((r_ref > 30) & (r_new <= 30)).sum())
    return {
        "positives": m,
        "gain": float(gain.sum()),
        "idcg": denominator,
        "p_delta": float(gain.sum() / denominator) if denominator > 0 else None,
        "blind": blind,
        "rescued": rescued,
        "ref_top30_positives": int((r_ref <= 30).sum()),
        "new_top30_positives": int((r_new <= 30).sum()),
        "rank_ref": r_ref.tolist(),
        "rank_new": r_new.tolist(),
        "gain_each": gain.tolist(),
    }


def aggregate(feeds, bootstrap=1000, seed=0):
    """Feed-equal means; Rescue@30 over positives that ref left outside top 30."""
    usable = [f for f in feeds if f["p_delta"] is not None]
    if not usable:
        raise ValueError("no feed with positives")
    values = np.asarray([f["p_delta"] for f in usable], dtype=np.float64)
    empty = len(feeds) - len(usable)
    blind = sum(f["blind"] for f in usable)
    rescued = sum(f["rescued"] for f in usable)
    ref_top = sum(f["ref_top30_positives"] for f in usable)
    new_top = sum(f["new_top30_positives"] for f in usable)
    positive_total = sum(f["positives"] for f in usable)
    result = {
        "p_delta_ndcg30": float(values.mean()),
        "feed_std": float(values.std(ddof=1)) if len(values) > 1 else None,
        "feeds": len(usable),
        "feeds_without_positives": empty,
        "positives": positive_total,
        "positives_in_ref_top30": ref_top,
        "positives_in_new_top30": new_top,
        "blind_positives": blind,
        "rescued_positives": rescued,
        "rescue_at_30": (rescued / blind) if blind else None,
        "feeds_with_any_rescue": int(sum(1 for f in usable if f["rescued"] > 0)),
        "gain_sum": float(sum(f["gain"] for f in usable)),
    }
    if bootstrap and len(values) > 1:
        rng = np.random.default_rng(seed)
        draws = rng.integers(0, len(values), size=(bootstrap, len(values)))
        means = values[draws].mean(1)
        result["bootstrap_95ci"] = [float(np.quantile(means, .025)), float(np.quantile(means, .975))]
        result["bootstrap_draws"] = bootstrap
    return result
