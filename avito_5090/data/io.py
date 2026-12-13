"""Bounded Arrow reads and strict feed contracts."""
import hashlib
import json
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path

import numpy as np
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .embeddings import EmbeddingStore

CANDIDATE_COLUMNS = ["item_id", "category_id", "item_id__embedding_idx", *[f"f{i}" for i in range(1, 6)]]
HISTORY_COLUMNS = ["history__item_id", "history__category_id", "history__event_type",
                   "history__event_source", "history__item_id__embedding_idx"]
BASE_COLUMNS = ["feed_id", "timestamp", "user_id", "user_embedding", *CANDIDATE_COLUMNS, *HISTORY_COLUMNS]

# 原版实现：dataset.py 使用 TAAC fid schema，label 从 label_type==2 派生，可按比例/时间划分验证集。
# 原版目的：在原比赛逐条转化数据上统一字段解释和本地验证切分。
# 本版改动：明确读取 Avito 固定 train/val/test 目录及 target 列；BASE_COLUMNS 不含 pos/target，
# target 仅为有标签 split 单独追加，feed_id 保留作键而不参与模型特征。
# 适配目的：沿用官方时间切分，避免 train-only 位置或标签进入输入，也不从 test 计算训练词表。


def validate_unique_feed_ids(groups, split):
    """Reject duplicates across row groups before independent workers can hide them."""
    # 仅预扫描 feed_id；磁盘 UNIQUE 索引保证跨 worker 全局唯一，内存不随完整历史/候选或 feed 数增长。
    with tempfile.TemporaryDirectory(prefix="avito-feed-ids-") as directory:
        with closing(sqlite3.connect(str(Path(directory) / "ids.sqlite"))) as connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA cache_size=-2048")
            connection.execute("CREATE TABLE ids (id INTEGER PRIMARY KEY)")
            for path, group, count in groups:
                consumed = 0
                parquet = pq.ParquetFile(path)
                for batch in parquet.iter_batches(batch_size=1024, row_groups=[group], columns=["feed_id"]):
                    ids = batch.column(0).to_pylist()[:count - consumed]
                    for feed_id in ids:
                        if not isinstance(feed_id, int):
                            raise ValueError(f"split={split} file={path} row_group={group} feed_id={feed_id}: feed_id must be integer")
                        try:
                            connection.execute("INSERT INTO ids VALUES (?)", (feed_id,))
                        except sqlite3.IntegrityError as exc:
                            raise ValueError(f"split={split} file={path} row_group={group} feed_id={feed_id}: duplicate feed") from exc
                    consumed += len(ids)
                    if consumed >= count:
                        break


def manifest(root, split, max_feeds=0):
    paths = sorted((Path(root) / split / "impressions").glob("*.parquet"))
    if not paths:
        raise ValueError(f"{split}: no impressions Parquet files under {root}")
    groups, count = [], 0
    required = BASE_COLUMNS + (["target"] if split in ("train", "val") else [])
    for path in paths:
        parquet = pq.ParquetFile(path)
        missing = set(required) - set(parquet.schema_arrow.names)
        if missing:
            raise ValueError(f"{split} file={path}: missing columns {sorted(missing)}")
        for group in range(parquet.num_row_groups):
            n = parquet.metadata.row_group(group).num_rows
            take = n if not max_feeds else min(n, max_feeds - count)
            if take > 0:
                groups.append((str(path), group, take))
                count += take
            if max_feeds and count >= max_feeds:
                return groups
    return groups


def validate_feed(row, context="feed", *, allow_duplicate_candidates=False):
    # Official training is positional: repeated item IDs are NOT merged or dropped.
    # Evaluation and submission keys remain strict; never infer this from context text.
    if not isinstance(allow_duplicate_candidates, bool):
        raise ValueError("allow_duplicate_candidates must be bool")
    context = f"{context} feed_id={row.get('feed_id')}"
    def fail(message):
        raise ValueError(f"{context}: {message}")
    for name in ("feed_id", "timestamp", "user_id"):
        if not isinstance(row.get(name), int):
            fail(f"{name} must be an integer")
    candidates = row.get("item_id")
    if not isinstance(candidates, list) or not candidates:
        fail("nonempty candidate item_id list required")
    m = len(candidates)
    if any(not isinstance(row.get(name), list) or len(row[name]) != m for name in CANDIDATE_COLUMNS):
        fail("candidate arrays must be aligned")
    if any(not isinstance(item, int) for item in candidates):
        fail("candidate item IDs must be integers")
    for name in (f"f{k}" for k in range(1, 6)):
        try:
            values = np.asarray(row[name], dtype=np.float32)
        except (ValueError, TypeError) as exc:
            fail(f"{name}: invalid numeric values: {exc}")
        # null/NaN 允许作为缺失值并有独立 missing flag；inf 是异常数据，必须定位而非静默填零。
        if np.isinf(values).any():
            fail(f"{name}: infinite numeric value")
    if not allow_duplicate_candidates and len(set(candidates)) != m:
        fail("duplicate candidate item IDs")
    history = row.get("history__item_id")
    if not isinstance(history, list) or len(history) > 256:
        fail("history length must be between 0 and 256")
    h = len(history)
    if any(not isinstance(row.get(name), list) or len(row[name]) != h for name in HISTORY_COLUMNS):
        fail("history arrays must be aligned")
    for name in ("item_id__embedding_idx", "history__item_id__embedding_idx", "history__item_id"):
        if any(not isinstance(x, int) for x in row[name]):
            fail(f"{name} must contain integers")
    user = row.get("user_embedding")
    if not isinstance(user, list) or len(user) != 128:
        fail("user_embedding must have length 128")
    try:
        if not np.isfinite(np.asarray(user, dtype=np.float32)).all():
            fail("user_embedding must be finite")
    except (TypeError, ValueError) as exc:
        fail(f"invalid user_embedding: {exc}")
    if "target" in row and (not isinstance(row["target"], list) or len(row["target"]) != m or
                            any(x not in (0, 1) for x in row["target"])):
        fail("target must be aligned and binary")
    return row


def rows_from_groups(groups, split):
    columns = BASE_COLUMNS + (["target"] if split in ("train", "val") else [])
    for path, group, count in groups:
        emitted = 0
        parquet = pq.ParquetFile(path)
        # 按小 RecordBatch 转 Python 行，避免大 row-group 的全部候选和历史同时驻留内存。
        for batch in parquet.iter_batches(batch_size=32, row_groups=[group], columns=columns):
            for row in batch.to_pylist():
                if emitted >= count:
                    break
                context = f"split={split} file={path} row_group={group}"
                row["_context"] = context
                yield validate_feed(row, context, allow_duplicate_candidates=split == "train")
                emitted += 1
            if emitted >= count:
                break


def build_vocab(data_root, max_feeds=0):
    # 原版实现：FeatureSchema/fid cardinality 等文件定义原赛事各字段的词表空间。
    # 原版目的：让可学习表大小、保留槽和每个 fid 的语义一致。
    # 本版改动：只从 train 候选及历史构建 category/event_type/event_source 小词表，val/test 不扩表；
    # 0 专供 padding、1 为未见/缺失，原始码 0 仍是有效事件位置中的“未知码”，不能删掉整条事件。
    # 适配目的：保持候选/历史类别共享和真实长度语义，不把 val/test 的出现情况泄漏进训练字典。
    # 性能：只用这四列并逐批取唯一值。旧实现逐条物化全部18列并跑validate_feed，
    codes = {"category": set(), "event_type": set(), "event_source": set()}
    columns = ["category_id", "history__category_id", "history__event_type", "history__event_source"]
    targets = (("category", "category_id"), ("category", "history__category_id"),
               ("event_type", "history__event_type"), ("event_source", "history__event_source"))
    for path, group, count in manifest(data_root, "train", max_feeds):
        remaining = count
        for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, row_groups=[group], columns=columns):
            if remaining <= 0:
                break
            batch = batch.slice(0, remaining)
            remaining -= batch.num_rows
            for target, column in targets:
                flat = pc.list_flatten(batch.column(column)).drop_null()
                if len(flat):
                    # 每批先归约到至多256个不同int8，避免把上亿元素转成Python对象。
                    codes[target].update(str(value) for value in pc.unique(flat).to_pylist())
    # 0 专供 padding，1 专供未知/缺失；原始事件码 0 仍获得独立可学习索引。
    return {name: {code: index + 2 for index, code in enumerate(sorted(values))}
            for name, values in codes.items()}


def data_fingerprint(data_root, splits=("train", "val")):
    root = Path(data_root)
    entries = []
    for split in splits:
        paths = sorted((root / split / "impressions").glob("*.parquet"))
        paths += [root / split / "item_embeddings" / name for name in ("data.meta", "data.memmap")]
        for path in paths:
            stat = path.stat()
            entry = {"path": path.relative_to(root).as_posix(), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}
            if path.name == "data.meta":
                entry["metadata"] = json.loads(path.read_text(encoding="utf-8"))
            entries.append(entry)
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def inspect_data(data_root, max_feeds=1000, splits=("train", "val", "test")):
    report = {"splits": {}}
    for split in splits:
        groups = manifest(data_root, split, max_feeds)
        validate_unique_feed_ids(groups, split)
        store = EmbeddingStore(Path(data_root) / split)
        count = candidates = histories = 0
        for row in rows_from_groups(groups, split):
            for name in ("item_id__embedding_idx", "history__item_id__embedding_idx"):
                values = np.asarray(row[name], dtype=np.int64)
                if np.any(values < -1) or np.any(values >= store.shape[0]):
                    raise ValueError(f"{row['_context']} feed_id={row['feed_id']}: invalid embedding indices")
            count += 1
            candidates += len(row["item_id"])
            histories += len(row["history__item_id"])
        all_paths = sorted((Path(data_root) / split / "impressions").glob("*.parquet"))
        report["splits"][split] = {"feeds_scanned": count, "candidates_scanned": candidates,
                                    "history_events_scanned": histories, "files": len(all_paths),
                                    "total_feeds": sum(pq.ParquetFile(p).metadata.num_rows for p in all_paths),
                                    "schema": str(pq.ParquetFile(all_paths[0]).schema_arrow),
                                    "embedding_metadata": store.metadata}
    return report
