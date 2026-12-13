"""Restrict training to the offline two-tier feed set (train split only)."""
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

FILES = ("tier1_top30_miss.parquet", "tier2_low.parquet")


def load_tier_ids(directory):
    directory = Path(directory)
    ids = []
    for name in FILES:
        path = directory / name
        if not path.is_file():
            raise ValueError(f"tier index missing: {path}")
        column = pq.read_table(path, columns=["feed_id"]).column("feed_id")
        values = np.asarray(column.to_numpy(zero_copy_only=False), dtype=np.int64)
        ids.append(values)
    merged = np.concatenate(ids)
    if len(np.unique(merged)) != len(merged):
        raise ValueError("tier indices overlap")
    manifest = directory / "manifest.json"
    if manifest.is_file():
        meta = json.loads(manifest.read_text(encoding="utf-8"))
        expected = {spec["tier"]: spec["feeds"] for spec in meta["tiers"]}
        for tier, values in enumerate(ids, 1):
            if expected.get(tier) != len(values):
                raise ValueError(f"tier {tier} feed count differs from manifest")
    return merged
