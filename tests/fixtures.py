"""Small on-disk competition fixture shared by integration tests."""
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def make_competition(root, feeds_per_split=5):
    root = Path(root)
    keys = []
    for split_number, split in enumerate(("train", "val", "test")):
        directory = root / split
        (directory / "impressions").mkdir(parents=True, exist_ok=True)
        (directory / "item_embeddings").mkdir(exist_ok=True)
        vectors = np.zeros((6, 128), dtype=np.int8)
        vectors[0, split_number] = 3
        vectors[1, split_number] = 4
        vectors[1, (split_number + 1) % 128] = 3
        vectors[2, (split_number + 1) % 128] = -2
        vectors[4, split_number] = -3
        vectors.tofile(directory / "item_embeddings/data.memmap")
        (directory / "item_embeddings/data.meta").write_text(
            json.dumps({"dtype": "int8", "shape": [6, 128], "order": "C"}), encoding="utf-8")
        rows = []
        for i in range(feeds_per_split):
            m = 2 + i % 3
            h = 0 if i % 3 == 0 else 2
            user = [0] * 128
            user[split_number] = 2
            row = {"feed_id": split_number * 1000 + i, "timestamp": 1704067200 + i * 3600,
                   "user_id": i + 1, "user_embedding": user,
                   "item_id": [100 + j for j in range(m)],
                   "category_id": ([10, 20, 10, 30] if split == "train" else [10, 90, 10, 90])[:m],
                   "item_id__embedding_idx": [0, -1, 1, 3][:m],
                   "history__item_id": [100, 200][:h], "history__category_id": [10, 40][:h],
                   "history__event_type": [0, 2][:h], "history__event_source": [0, 3][:h],
                   "history__item_id__embedding_idx": [1, -1][:h]}
            for k in range(1, 6):
                row[f"f{k}"] = [float(k), None, 0.0, -1.0][:m]
            if split != "test":
                row["target"] = [1] + [0] * (m - 1)
            if split == "train":
                row["pos"] = list(range(m))
            rows.append(row)
            if split == "test":
                keys.extend({"feed_id": row["feed_id"], "item_id": item, "score": 0.0}
                            for item in row["item_id"])
        # 使用真正的 list/int8 schema，避免全空历史被 Arrow 推断为 null 而掩盖读取错误。
        fields = [pa.field("feed_id", pa.int32()), pa.field("timestamp", pa.int32()),
                  pa.field("user_id", pa.int32()), pa.field("user_embedding", pa.list_(pa.int8()))]
        for name in rows[0]:
            if name in {f.name for f in fields}:
                continue
            typ = pa.float32() if name.startswith("f") and name[1:].isdigit() else (
                pa.int8() if "category" in name or "event_" in name or name == "target" else pa.int32())
            fields.append(pa.field(name, pa.list_(typ)))
        pq.write_table(pa.Table.from_pylist(rows, schema=pa.schema(fields)),
                       directory / "impressions/part-0.parquet", row_group_size=2)
    pq.write_table(pa.Table.from_pylist(keys, schema=pa.schema([
        pa.field("feed_id", pa.int32()), pa.field("item_id", pa.int32()), pa.field("score", pa.float32())])),
        root / "sample_submission.parquet")
    return root
