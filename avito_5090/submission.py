"""Strict submission validation with a disk-backed, bounded-cache key index."""
from contextlib import closing
from pathlib import Path
import sqlite3
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq


def check_submission(predictions: Path | str, template: Path | str, memory_mb=64):
    # 原版实现：UniDot infer.py 输出其赛事要求的 user_id→概率 JSON，没有 Avito 模板键核验接口。
    # 原版目的：完成 TAAC 的逐样本提交；不能直接验证 Avito 的 (feed_id,item_id) 覆盖和 dtype。
    # 本版改动【新增】：按 Avito 模板做双向完整键匹配、唯一性、dtype、null/finite 校验；键索引放磁盘。
    # 适配目的：避免错位、漏预测、重复键或额外候选使提交无效，且不让数百万键的 hash 状态常驻 RAM。
    # 来源说明：键规则来自 Avito 官方 baseline；SQLite 是本版在内存约束下的核验实现选择。
    if not isinstance(memory_mb, int) or memory_mb < 8:
        raise ValueError("submission memory_mb must be an integer >= 8")
    files = {"predictions": pq.ParquetFile(predictions), "template": pq.ParquetFile(template)}
    expected = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())])
    if not files["predictions"].schema_arrow.equals(expected, check_metadata=False):
        raise ValueError("submission schema must be exactly feed_id:int32, item_id:int32, score:float32")
    counts = {}
    # 约 290 万候选的全局唯一性/anti join 会持有大量 hash 状态；改用磁盘 B-tree，cache 显式限额。
    # memory_mb 管理 SQLite cache 和 Arrow 批次，并非对整个 Python/PyTorch 进程的 OS 硬限制。
    batch_rows = min(32768, memory_mb * 256)
    with tempfile.TemporaryDirectory(prefix="avito-submission-") as directory:
        with closing(sqlite3.connect(str(Path(directory) / "keys.sqlite"))) as connection:
            connection.execute("PRAGMA journal_mode=OFF")
            connection.execute("PRAGMA synchronous=OFF")
            connection.execute("PRAGMA temp_store=FILE")
            connection.execute(f"PRAGMA cache_size=-{memory_mb * 512}")
            for name, file in files.items():
                schema = file.schema_arrow
                if any(schema.field(key).type != pa.int32() for key in ("feed_id", "item_id")):
                    raise ValueError(f"{name}: int32 keys required")
                connection.execute(f"CREATE TABLE {name} (feed INTEGER NOT NULL, item INTEGER NOT NULL, PRIMARY KEY(feed,item)) WITHOUT ROWID")
                count = 0
                columns = ["feed_id", "item_id"] + (["score"] if name == "predictions" else [])
                for batch in file.iter_batches(batch_size=batch_rows, columns=columns):
                    if any(column.null_count for column in batch.columns):
                        raise ValueError(f"{name}: null values are not allowed")
                    if name == "predictions" and not np.isfinite(batch.column(2).to_numpy()).all():
                        raise ValueError("scores must be finite")
                    feed, item = batch.column(0).to_pylist(), batch.column(1).to_pylist()
                    try:
                        connection.executemany(f"INSERT INTO {name} VALUES (?,?)", zip(feed, item))
                    except sqlite3.IntegrityError as exc:
                        raise ValueError(f"{name}: duplicate keys") from exc
                    count += batch.num_rows
                if not count:
                    raise ValueError(f"{name}: empty data")
                counts[name] = count
            # 双向检查与原始顺序无关，同时检测缺失和额外键；索引保存完整键而非有碰撞的 hash。
            for left, right, message in (("template", "predictions", "missing keys"), ("predictions", "template", "extra keys")):
                row = connection.execute(f"SELECT 1 FROM {left} a WHERE NOT EXISTS (SELECT 1 FROM {right} b WHERE a.feed=b.feed AND a.item=b.item) LIMIT 1").fetchone()
                if row:
                    raise ValueError(message)
            groups = connection.execute("SELECT COUNT(DISTINCT feed) FROM predictions").fetchone()[0]
    return {"valid": True, "rows": counts["predictions"], "groups": groups,
            "predictions": str(predictions), "template": str(template), "memory_budget_mb": memory_mb,
            "key_index": "disk-backed SQLite B-tree"}
