"""Feed-native collation with batch-scoped vector reads."""
from datetime import datetime, timezone

import numpy as np
import torch

from .io import validate_feed


def _normalize(vectors):
    norms = np.linalg.norm(vectors, axis=-1).astype(np.float32)
    return vectors / np.maximum(norms[..., None], 1e-12), norms


def _code(values, vocab):
    return np.asarray([vocab.get(str(x), 1) if x is not None else 1 for x in values], dtype=np.int64)


def _history_similarities(items, valid_history):
    if len(valid_history):
        for start in range(0, len(items), 256):
            yield start, items[start:start + 256] @ valid_history.T


EXPLICIT_WIDTH = 18


def explicit_columns(drop_features=(), *, raw_candidate_features=False, keep_candidate_cosines=False):
    """Choose source columns in official-field order or the legacy block order."""
    dropped = {int(f) - 1 for f in drop_features}
    if raw_candidate_features:
        return [i for i in range(5) if i not in dropped] + ([11, 16] if keep_candidate_cosines else [])
    dropped |= {5 + i for i in dropped}
    return [i for i in range(EXPLICIT_WIDTH) if i not in dropped]


def collate_feeds(feeds, vocab, embeddings, *, allow_duplicate_candidates=False, drop_features=(),
                  raw_candidate_features=False, keep_candidate_cosines=False):
    # 原版实现：PCVRParquetDataset 按 TAAC FeatureSchema 输出逐样本的 user/item fid、dense 和多域 seq tensor。
    # 原版目的：为 UnifiedModel 的固定字段 tokenizer 准备连续 buffer，并非把一个 Avito feed 展开/恢复。
    # 本版改动：以整份 feed 为元素，候选和历史分别 padding，附带显式 valid mask 与原始提交键。
    # 适配目的：保留 NDCG 分组、候选字段一一对齐和变长历史，避免拆散 feed 导致排序目标发生变化。
    if not feeds:
        raise ValueError("Cannot collate empty feed batch")
    for feed in feeds:
        validate_feed(feed, feed.get("_context", "collate"),
                      allow_duplicate_candidates=allow_duplicate_candidates)
    labelled = ["target" in feed for feed in feeds]
    if any(labelled) and not all(labelled):
        raise ValueError("Cannot mix labelled and unlabelled feeds")
    b = len(feeds)
    m = max(len(f["item_id"]) for f in feeds)
    h = max(1, max(len(f["history__item_id"]) for f in feeds))
    columns = explicit_columns(drop_features, raw_candidate_features=raw_candidate_features,
                               keep_candidate_cosines=keep_candidate_cosines)
    out = {"feed_id": np.zeros(b, np.int64), "user_id": np.zeros(b, np.int64), "timestamp": np.zeros(b, np.int64),
           "raw_category": np.zeros((b, m), np.int64), "raw_category_valid": np.zeros((b, m), bool),
           "time_features": np.zeros((b, 4), np.float32), "user_vector": np.zeros((b, 128), np.float32),
           "user_aux": np.zeros((b, 2), np.float32), "item_id": np.zeros((b, m), np.int64),
           "category": np.zeros((b, m), np.int64), "candidate_vector": np.zeros((b, m, 128), np.float32),
           "candidate_features": np.zeros((b, m, len(columns)), np.float32),
           "candidate_valid": np.zeros((b, m), bool),
           "history_vector": np.zeros((b, h, 128), np.float32), "history_aux": np.zeros((b, h, 2), np.float32),
           "history_valid": np.zeros((b, h), bool)}
    for name in ("item_id", "category", "event_type", "event_source"):
        out[f"history_{name}"] = np.zeros((b, h), np.int64)
    if all(labelled):
        out["target"] = np.zeros((b, m), np.float32)
    indices = np.concatenate([np.asarray(feed[name], np.int64) for feed in feeds
                              for name in ("item_id__embedding_idx", "history__item_id__embedding_idx")])
    # 原版实现：可学习 ID 的 lookup 已能在 DML peer 间共享，但没有此 Avito 外部 int8 表的 batch gather。
    # 本版改动【新增】：把本 batch 候选和历史行号合并，unique 后读取一次，再按 inverse 还原各自位置。
    # 适配目的：重复热门 item 只读一遍；去重不改变候选/事件顺序，也不把整张 128 维表搬到内存。
    # 当前 batch 的候选/历史统一去重，热门 item 不重复读盘；不建立全表 float32 缓存。
    unique, inverse = np.unique(indices, return_inverse=True)
    try:
        vectors = embeddings.gather(unique)[inverse]
    except ValueError as exc:
        contexts = "; ".join(f"{f.get('_context', 'collate')} feed_id={f['feed_id']}" for f in feeds)
        raise ValueError(f"{contexts}: {exc}") from exc
    cursor = 0
    for i, feed in enumerate(feeds):
        n, nh = len(feed["item_id"]), len(feed["history__item_id"])
        raw_items = vectors[cursor:cursor + n]
        raw_history = vectors[cursor + n:cursor + n + nh]
        cursor += n + nh
        items, item_norm = _normalize(raw_items)
        history, history_norm = _normalize(raw_history)
        raw_user = np.asarray(feed["user_embedding"], dtype=np.float32)
        user, user_norm = _normalize(raw_user)
        history_missing = np.asarray(feed["history__item_id__embedding_idx"]) == -1
        out["feed_id"][i], out["user_id"][i] = feed["feed_id"], feed["user_id"]
        # 此前时间只编码为周期特征、类别只留词表索引；新增原值仅供诊断，不加入模型输入。
        out["timestamp"][i] = feed["timestamp"]
        out["raw_category"][i, :n] = [x if x is not None else 0 for x in feed["category_id"]]
        out["raw_category_valid"][i, :n] = [x is not None for x in feed["category_id"]]
        out["user_vector"][i] = user
        out["user_aux"][i] = np.log1p(user_norm), float(user_norm == 0)
        timestamp = datetime.fromtimestamp(feed["timestamp"], timezone.utc)
        hour = timestamp.hour + timestamp.minute / 60 + timestamp.second / 3600
        out["time_features"][i] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24), \
            np.sin(2 * np.pi * timestamp.weekday() / 7), np.cos(2 * np.pi * timestamp.weekday() / 7)
        out["item_id"][i, :n] = feed["item_id"]
        out["category"][i, :n] = _code(feed["category_id"], vocab["category"])
        out["candidate_vector"][i, :n] = items
        out["candidate_valid"][i, :n] = True
        raw_features = np.column_stack([np.asarray(feed[f"f{k}"], np.float32) for k in range(1, 6)])
        missing = ~np.isfinite(raw_features)
        official = np.where(missing, 0, raw_features)
        if raw_candidate_features:
            selected = official[:, [i for i in columns if i < 5]]
            out["candidate_features"][i, :n, :selected.shape[1]] = selected
            if keep_candidate_cosines:
                out["candidate_features"][i, :n, -2] = items @ user
                valid_history = history[(~history_missing) & (history_norm > 0)]
                for start, values in _history_similarities(items, valid_history):
                    out["candidate_features"][i, start:start + len(values), -1] = values.max(axis=1)
        else:
            # Legacy feature generation is isolated from the raw-only path.
            features = np.zeros((n, EXPLICIT_WIDTH), np.float32)
            features[:, :5] = official
            features[:, 5:10] = missing
            dot = raw_items @ raw_user
            features[:, 10] = np.sign(dot) * np.log1p(np.abs(dot))
            features[:, 11] = items @ user
            features[:, 12] = np.log1p(item_norm)
            features[:, 13] = np.asarray(feed["item_id__embedding_idx"]) == -1
            if nh:
                categories = feed["history__category_id"]
                category_counts = {}
                for category in categories:
                    if category is not None:
                        category_counts[category] = category_counts.get(category, 0) + 1
                features[:, 14] = [category_counts.get(category, 0) / nh if category is not None else 0
                                   for category in feed["category_id"]]
                history_ids = set(feed["history__item_id"])
                features[:, 15] = [float(item in history_ids) for item in feed["item_id"]]
                valid_history = history[(~history_missing) & (history_norm > 0)]
                if len(valid_history):
                    # 相似度只在单 feed 上按候选分块；排除缺失/零历史向量，不扩大成全数据笛卡尔积。
                    for start, similarity in _history_similarities(items, valid_history):
                        features[start:start + 256, 16] = similarity.max(axis=1)
                        features[start:start + 256, 17] = similarity.mean(axis=1)
            out["candidate_features"][i, :n] = features[:, columns]
        out["history_item_id"][i, :nh] = feed["history__item_id"]
        for name, vocabulary in (("category", "category"), ("event_type", "event_type"), ("event_source", "event_source")):
            raw_name = "history__category_id" if name == "category" else f"history__{name}"
            out[f"history_{name}"][i, :nh] = _code(feed[raw_name], vocab[vocabulary])
        out["history_vector"][i, :nh] = history
        out["history_aux"][i, :nh, 0] = np.log1p(history_norm)
        out["history_aux"][i, :nh, 1] = history_missing
        out["history_valid"][i, :nh] = True
        if all(labelled):
            out["target"][i, :n] = feed["target"]
    # 候选布局在 CPU collate 时已经确定；只生成一次静态整数索引，跨层/peer复用。
    # 旧版每层在 GPU 上做 [valid] 会重复 nonzero 并同步主机获取动态长度。
    out["candidate_indices"] = np.flatnonzero(out["candidate_valid"].reshape(-1))
    return {name: torch.from_numpy(values) for name, values in out.items()}
