"""Compute PΔNDCG@30 / Rescue@30 between two saved validation score dumps.

A dump is a parquet with (feed_id, item_id, target, score) per candidate, e.g.
the diagnostics `candidates.parquet` that each experiment already writes.
Both dumps must cover the same validation feeds; coverage is verified.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from avito_5090.pdndcg import aggregate, feed_metrics

COLUMNS = ("feed_id", "item_id", "target", "score")


def load_dump(path, limit=0):
    table = pq.read_table(path, columns=list(COLUMNS))
    frame = table.to_pandas()
    if frame.duplicated(subset=["feed_id", "item_id"]).any():
        raise ValueError("duplicate feed_id/item_id in validation dump")
    feeds = sorted(frame["feed_id"].unique())
    if limit:
        feeds = feeds[:limit]
        frame = frame[frame["feed_id"].isin(feeds)]
    return frame.sort_values(["feed_id", "item_id"], kind="mergesort"), feeds


def align(reference, candidate):
    merged = reference.merge(candidate, on=["feed_id", "item_id"], how="inner",
                             suffixes=("_ref", "_new"), validate="one_to_one")
    only_ref = len(reference) - len(merged)
    only_new = len(candidate) - len(merged)
    if only_ref or only_new:
        raise ValueError(f"candidate sets differ: {only_ref} ref-only, {only_new} new-only rows")
    if not (merged["target_ref"].to_numpy() == merged["target_new"].to_numpy()).all():
        raise ValueError("targets disagree between the two dumps")
    return merged


def compute(reference_path, candidate_path, limit=0, bootstrap=1000, seed=0):
    # 逐候选键与标签严格对齐。若参照没有漏出的正例，Rescue@30 为 null。
    reference, ref_feeds = load_dump(reference_path, limit)
    candidate, new_feeds = load_dump(candidate_path, limit)
    if ref_feeds != new_feeds:
        raise ValueError(f"validation feed coverage differs: {len(ref_feeds)} vs {len(new_feeds)}")
    merged = align(reference, candidate)
    per_feed = []
    for feed_id, group in merged.groupby("feed_id", sort=True):
        labels = group["target_ref"].to_numpy()
        per_feed.append(feed_metrics(labels, group["score_ref"].to_numpy(), group["score_new"].to_numpy()) | {"feed_id": int(feed_id)})
    summary = aggregate(per_feed, bootstrap=bootstrap, seed=seed)
    summary.update({"reference": "reference", "candidate": "candidate",
                    "feeds_compared": len(per_feed), "candidate_rows": int(len(merged))})
    return summary, per_feed


def markdown(summary):
    def pct(value):
        return "n/a" if value is None else f"{value:.6f}"
    lines = ["# Positive-ΔNDCG@30", "",
             f"- reference: `{summary['reference']}`",
             f"- candidate: `{summary['candidate']}`",
             f"- feeds: **{summary['feeds']}**（无正例 {summary['feeds_without_positives']} 组已排除），候选行 {summary['candidate_rows']:,}",
             "", "| 指标 | 值 |", "|---|---:|",
             f"| **PΔNDCG@30** | **{pct(summary['p_delta_ndcg30'])}** |",
             f"| 逐 feed 标准差 | {pct(summary['feed_std'])} |",
             f"| bootstrap 95% CI | {summary.get('bootstrap_95ci')} |",
             f"| Rescue@30 | {pct(summary['rescue_at_30'])}（{summary['rescued_positives']}/{summary['blind_positives']} 个原 top30 外正例被拉回） |",
             f"| 含至少一次救回的 feed | {summary['feeds_with_any_rescue']} |",
             f"| 正例数（参考 top30 内 / 新 top30 内） | {summary['positives']}（{summary['positives_in_ref_top30']} / {summary['positives_in_new_top30']}） |",
             "", "口径：DCG@30(r)=1/log2(r+1) 且 r>30 记 0；g_i=max(0, 新−参考)；按 feed 内 IDCG@30 归一后对 feed 等权平均；同分时负例在前，与官方 NDCG 一致。只统计提升，下降记 0。"]
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, type=Path, help="EP6 baseline candidates.parquet")
    parser.add_argument("--candidate", required=True, type=Path, help="new model candidates.parquet")
    parser.add_argument("--output", required=True, type=Path, help="json output path")
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--per-feed", type=Path, help="optional per-feed jsonl")
    args = parser.parse_args()
    summary, per_feed = compute(args.reference, args.candidate, args.limit, args.bootstrap)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if args.markdown:
        args.markdown.write_text(markdown(summary), encoding="utf-8")
    if args.per_feed:
        with args.per_feed.open("w", encoding="utf-8") as handle:
            for row in per_feed:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(json.dumps({k: summary[k] for k in ("p_delta_ndcg30", "rescue_at_30", "feeds", "rescued_positives", "blind_positives")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
