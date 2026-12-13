"""Build only the two train-side feed indices used by --tier-index-dir."""
import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch

from .data.tiers import FILES, load_tier_ids
from .engine import autocast, dataset, load_for_inference, loader, to_device
from .metrics import compute_metrics


def select_tiers(values):
    """Keep score zero and the lowest third of nonzero NDCG@30, ties included."""
    # 并列分数整体保留，最低非零档不是硬截成恰好三分之一。
    if not len(values) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1 + 1e-9)):
        raise ValueError("expected nonempty, finite per-feed NDCG@30 values")
    positive = values[values > 0]
    k = (len(positive) - 1) // 3
    cut = float(np.partition(positive, k)[k]) if len(positive) else 0.
    return cut, (values == 0, (values > 0) & (values <= cut))


@torch.inference_mode()
def build(data, checkpoint, output, device=None):
    # 只在带标签的训练集上选档，不从验证或测试挑选训练组。
    if output.exists():
        raise FileExistsError(output)
    model, cfg, vocab, device, precision = load_for_inference(checkpoint, device)
    source = dataset(data, "train", vocab, cfg.train, model_config=cfg.model)
    source.shuffle = False
    count = sum(pq.ParquetFile(p).metadata.num_rows for p in (data / "train/impressions").glob("*.parquet"))
    keys = np.empty(count, dtype=np.int64)
    values = np.empty(count, dtype=np.float64)
    seen = 0
    model.eval()
    for cpu in loader(source, cfg.train, device):
        batch = to_device(cpu, device)
        with autocast(device, precision):
            peers = model(batch)
        scores = [x.float().cpu().numpy() for x in peers]
        scores = np.stack(scores).mean(0) if cfg.train.serve_mode == "mean" else scores[cfg.train.serve_peer]
        for key, y, valid, score in zip(cpu["feed_id"].numpy(), cpu["target"].numpy(),
                                        cpu["candidate_valid"].numpy(), scores, strict=True):
            keys[seen] = key
            values[seen] = compute_metrics([y[valid]], [score[valid]])["ndcg_at_30"]
            seen += 1
    if seen != count or len(np.unique(keys)) != count:
        raise ValueError("train coverage mismatch or duplicate feed_id")
    cut, masks = select_tiers(values)
    output.mkdir(parents=True)
    meta = {"split": "train", "total_feeds": seen, "cut": cut, "tiers": []}
    for tier, (name, mask) in enumerate(zip(FILES, masks, strict=True), 1):
        pq.write_table(pa.table({"feed_id": keys[mask], "ndcg_at_30": values[mask]}), output / name)
        meta["tiers"].append({"tier": tier, "feeds": int(mask.sum())})
    (output / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    load_tier_ids(output)
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("data", "checkpoint", "output"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    print(json.dumps(build(**vars(parser.parse_args()))))
