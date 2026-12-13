"""Persistent evidence for ranking errors; observations are kept separate from causes.

此前适配版 engine 只保留 epoch loss/NDCG，并丢弃 losses 返回的分项。
原目的：低开销判断训练能否完成、据总指标选 best；不足是不能还原具体错排。
本次新增：流式保存候选/标签/peer 分数/特征、feed 指标、支持度切片和有界坏例；
按实际 feed 数归约训练分项，并保留阶段权重、来源与配对退步样本。
目的：让后续分析有可复查证据；原因判断需对照实验，日志不能自动证明模块因果。
代价：每个 epoch 增加验证计算、压缩写盘与一个可选权重文件，见 DIAGNOSTICS.md。
"""
from datetime import datetime, timezone
from contextlib import closing
import hashlib
import heapq
import json
from pathlib import Path
import traceback
import time
import sqlite3
import tempfile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .checkpoint import write_json
from .data.features import explicit_columns
from .metrics import compute_metrics

FEATURE_NAMES = [*[f"f{i}" for i in range(1, 6)], *[f"f{i}_missing" for i in range(1, 6)],
                 "signed_log_dot", "cosine", "log_item_norm", "embedding_missing",
                 "history_category_fraction", "history_item_seen", "history_max_cosine", "history_mean_cosine"]


def feature_names(drop_features=(), *, raw_candidate_features=False, keep_candidate_cosines=False):
    """Names in the exact order used by collation."""
    columns = explicit_columns(drop_features, raw_candidate_features=raw_candidate_features,
                               keep_candidate_cosines=keep_candidate_cosines)
    return [FEATURE_NAMES[i] for i in columns]


def _format_optional(value, spec):
    return "n/a" if value is None else format(value, spec)


def numpy(value):
    return value.detach().float().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)


def safe_json(value):
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, np.integer):
        return int(value)
    return value


def append_jsonl(path, row):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(safe_json(row), ensure_ascii=False, allow_nan=False) + "\n")


def ranking(y, s):
    order = np.lexsort((y, -s))
    rank = np.empty(len(y), dtype=np.int32)
    rank[order] = np.arange(1, len(y) + 1)
    return order, rank


def single_metrics(y, s):
    result = compute_metrics([y], [s])
    return {key: result[key] for key in ("ndcg", "ndcg_at_10", "ndcg_at_30")}


class Moments:
    def __init__(self):
        self.values = {}

    def add(self, name, array):
        array = np.asarray(array, dtype=np.float64).reshape(-1)
        if not len(array):
            return
        finite = array[np.isfinite(array)]
        state = self.values.setdefault(name, {"count": 0, "nonfinite": 0, "sum": 0., "sum_sq": 0., "min": None, "max": None})
        state["nonfinite"] += int(len(array) - len(finite))
        if len(finite):
            state["count"] += len(finite)
            state["sum"] += float(finite.sum())
            state["sum_sq"] += float(np.square(finite).sum())
            state["min"] = min(state["min"], float(finite.min())) if state["min"] is not None else float(finite.min())
            state["max"] = max(state["max"], float(finite.max())) if state["max"] is not None else float(finite.max())

    def result(self):
        result = {}
        for key, state in self.values.items():
            count = state["count"]
            mean = state["sum"] / count if count else None
            std = float(np.sqrt(max(0., state["sum_sq"] / count - mean ** 2))) if count else None
            result[key] = {"count": count, "nonfinite": state["nonfinite"], "mean": mean, "std": std,
                           "min": state["min"], "max": state["max"]}
        return result


class TrainingDiagnostics:
    """Bounded window accumulators; losses are weighted by actual feeds, not microbatches."""
    def __init__(self, directory, epoch, config):
        self.directory, self.epoch, self.config = Path(directory), epoch, config
        self.epoch_components = {}
        self.epoch_feeds = self.updates = 0
        self.reset()

    def reset(self):
        self.components = {}
        self.feeds = self.candidates = self.slots = self.history = self.history_slots = 0
        self.wait = 0.
        self.feed_ids = []
        self.started = time.perf_counter()
        self.last = None
        self.window_updates = self.overflows = self.clipped = self.nonfinite = 0
        self.norm_min, self.norm_max = None, None

    def state_dict(self):
        # Bounded window and epoch aggregates, never the complete feed history.
        names = ('epoch_feeds', 'updates', 'feeds', 'candidates', 'slots', 'history', 'history_slots',
                 'wait', 'feed_ids', 'last', 'window_updates', 'overflows', 'clipped', 'nonfinite',
                 'norm_min', 'norm_max')
        state = {name: getattr(self, name) for name in names}
        for name in ('components', 'epoch_components'):
            state[name] = {key: value.detach().cpu().clone() for key, value in getattr(self, name).items()}
        state['window_elapsed_seconds'] = time.perf_counter() - self.started
        return state

    def load_state_dict(self, state, device):
        for name, value in state.items():
            if name in ('components', 'epoch_components'):
                setattr(self, name, {key: tensor.to(device) for key, tensor in value.items()})
            elif name != 'window_elapsed_seconds':
                setattr(self, name, value)
        self.started = time.perf_counter() - state['window_elapsed_seconds']

    def observe(self, batch, parts, wait):
        count = len(batch["feed_id"])
        self.feeds += count
        self.epoch_feeds += count
        for key, value in parts.items():
            value = value.detach() * count
            self.components[key] = self.components.get(key, 0.) + value
            self.epoch_components[key] = self.epoch_components.get(key, 0.) + value
        self.candidates += int(batch["candidate_valid"].sum())
        self.slots += batch["candidate_valid"].numel()
        self.history += int(batch["history_valid"].sum())
        self.history_slots += batch["history_valid"].numel()
        self.wait += wait
        self.feed_ids.extend(batch["feed_id"].tolist()[:max(0, 32 - len(self.feed_ids))])

    def update(self, step, lr, norm, overflow, scale, peak_allocated=0, peak_reserved=0):
        self.updates += 1
        norm = float(norm)
        self.window_updates += 1
        self.overflows += int(overflow)
        self.nonfinite += int(not np.isfinite(norm))
        if np.isfinite(norm):
            self.clipped += int(norm > self.config.grad_clip)
            self.norm_min = min(self.norm_min, norm) if self.norm_min is not None else norm
            self.norm_max = max(self.norm_max, norm) if self.norm_max is not None else norm
        self.last = {"epoch": self.epoch, "optimizer_step": step, "attempted_updates": self.updates, "lr": lr,
                     "gradient_norm_before_clip": float(norm), "overflow_last_update": overflow, "grad_scaler_scale": scale,
                     "peak_gpu_allocated_bytes": peak_allocated, "peak_gpu_reserved_bytes": peak_reserved}
        if self.updates == 1 or self.updates % self.config.diagnostics_log_interval == 0 or overflow:
            self.flush()

    def flush(self):
        if not self.feeds or self.last is None:
            return
        wall = time.perf_counter() - self.started
        row = {**self.last, "feeds": self.feeds, "candidates": self.candidates,
               "created_utc": datetime.now(timezone.utc).isoformat(),
               "window_attempted_updates": self.window_updates, "overflow_updates": self.overflows,
               "clipped_updates": self.clipped, "nonfinite_gradient_updates": self.nonfinite,
               "window_gradient_norm_min": self.norm_min, "window_gradient_norm_max": self.norm_max,
               "loss_components": {key: float(value / self.feeds) for key, value in self.components.items()},
               "candidate_padding_fraction": 1. - self.candidates / self.slots,
               "history_padding_fraction": 1. - self.history / self.history_slots,
               "mean_history_length": self.history / self.feeds, "data_wait_seconds": self.wait,
               "window_wall_seconds": wall, "host_non_data_seconds": max(0., wall - self.wait),
               "feeds_per_second": self.feeds / max(wall, 1e-9), "example_feed_ids": self.feed_ids,
               "timing_scope": "host wall including transfer/compute/synchronization/logging; not isolated CUDA kernel timing",
               "gradient_scope": "last optimizer attempt; losses/padding cover the whole logged window"}
        append_jsonl(self.directory / "train_steps.jsonl", row)
        write_json(safe_json(row), self.directory / "progress.json")
        self.reset()

    def finish(self):
        self.flush()
        return {key: float(value / self.epoch_feeds) for key, value in self.epoch_components.items()}


class ValidationDiagnostics:
    def __init__(self, directory, epoch, step, peer_count, vocab, min_slice_feeds=20, worst_feeds=20, metadata=None,
                 drop_features=(), *, raw_candidate_features=False, keep_candidate_cosines=False):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.feature_names = feature_names(drop_features, raw_candidate_features=raw_candidate_features,
                                           keep_candidate_cosines=keep_candidate_cosines)
        indices = {name: i for i, name in enumerate(self.feature_names)}
        self.embedding_missing_index = indices.get("embedding_missing")
        self.cosine_index = indices.get("cosine")
        self.epoch, self.step, self.peer_count = epoch, step, peer_count
        self.minimum, self.worst_limit = min_slice_feeds, worst_feeds
        self.metadata = metadata or {}
        self.created = datetime.now(timezone.utc).isoformat()
        self.reverse_categories = {int(value): int(key) for key, value in vocab["category"].items()}
        self.writers, self.slices, self.metric_sums, self.worst = {}, {}, {}, []
        self.feed_count = self.candidate_count = 0
        self.distributions = Moments()
        candidate_fields = [("epoch", pa.int32()), ("optimizer_step", pa.int64()), ("feed_id", pa.int64()),
                            ("item_id", pa.int64()), ("user_id", pa.int64()), ("timestamp", pa.int64()),
                            ("category_id", pa.int64()), ("category_index", pa.int32()), ("target", pa.int8()),
                            ("rank", pa.int32()), ("score", pa.float32()), ("mean_score", pa.float32()),
                            *[(f"peer_{i}_score", pa.float32()) for i in range(peer_count)],
                            *[(name, pa.float32()) for name in self.feature_names]]
        feed_fields = [("epoch", pa.int32()), ("optimizer_step", pa.int64()), ("feed_id", pa.int64()),
                       ("user_id", pa.int64()), ("timestamp", pa.int64()), ("candidate_count", pa.int32()),
                       ("history_length", pa.int32()), ("positives", pa.int32()), ("missing_embedding_fraction", pa.float64()),
                       ("best_positive_rank", pa.int32()), ("positive_recall_at_10", pa.float64()),
                       ("positive_probability_mass", pa.float64()), ("bce", pa.float64()), ("list_loss", pa.float64()),
                       ("pair_error_rate_pessimistic", pa.float64()), ("positive_negative_margin", pa.float64()),
                       ("history_item_ids", pa.list_(pa.int64())),
                       *[(key, pa.float64()) for key in ("ndcg", "ndcg_at_10", "ndcg_at_30", "cosine_ndcg", "mean_ndcg")],
                       *[(f"peer_{i}_ndcg", pa.float64()) for i in range(peer_count)],
                       *[(f"peer_{i}_best_positive_rank", pa.int32()) for i in range(peer_count)]]
        self.schemas = {"candidates": pa.schema(candidate_fields), "feeds": pa.schema(feed_fields)}
        self.finished = False

    def __enter__(self):
        return self

    def __exit__(self, kind, error, tb):
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()
        if kind is not None:
            write_json({"status": "failed", "error": str(error), "traceback": "".join(traceback.format_exception(kind, error, tb))},
                       self.directory / "failure.json")
        if not self.finished:
            for name in self.schemas:
                (self.directory / f"{name}.parquet.tmp").unlink(missing_ok=True)

    def _write(self, name, rows):
        if not rows:
            return
        if name not in self.writers:
            self.writers[name] = pq.ParquetWriter(self.directory / f"{name}.parquet.tmp", self.schemas[name], compression="zstd")
        self.writers[name].write_table(pa.Table.from_pylist(rows, schema=self.schemas[name]))

    def _slice(self, dimension, bucket, metrics, candidates, positives):
        state = self.slices.setdefault((dimension, str(bucket)), {"feeds": 0, "candidates": 0, "positives": 0, "sums": {}})
        state["feeds"] += 1
        state["candidates"] += candidates
        state["positives"] += positives
        for key, value in metrics.items():
            state["sums"][key] = state["sums"].get(key, 0.) + value

    def add(self, batch, outputs, serve_mode="mean", serve_peer=0):
        if len(outputs) != self.peer_count:
            raise ValueError("diagnostic peer count mismatch")
        self.metadata.update(serve_mode=serve_mode, serve_peer=serve_peer)
        scores = [numpy(x) for x in outputs]
        average = np.stack(scores).mean(0)
        served = average if serve_mode == "mean" else scores[serve_peer]
        valid = numpy(batch["candidate_valid"]).astype(bool)
        features = numpy(batch["candidate_features"])
        if features.shape[-1] != len(self.feature_names):
            raise ValueError("diagnostic candidate feature width mismatch")
        labels = numpy(batch["target"])
        candidate_rows, feed_rows = [], []
        for i, mask in enumerate(valid):
            y, s = labels[i, mask].astype(np.int8), served[i, mask].astype(np.float32)
            if not np.isfinite(s).all() or any(not np.isfinite(x[i, mask]).all() for x in scores):
                raise ValueError(f"nonfinite validation scores for feed {int(batch['feed_id'][i])}")
            f = features[i, mask]
            local_mean = average[i, mask]
            local_peers = [x[i, mask] for x in scores]
            ids = batch["item_id"][i][batch["candidate_valid"][i]].tolist()
            categories = batch["category"][i][batch["candidate_valid"][i]].tolist()
            raw_categories = [self.reverse_categories.get(code) for code in categories]
            if "raw_category" in batch:
                raw = batch["raw_category"][i][batch["candidate_valid"][i]].tolist()
                present = batch["raw_category_valid"][i][batch["candidate_valid"][i]].tolist()
                raw_categories = [x if ok else None for x, ok in zip(raw, present)]
            feed_id, user_id = int(batch["feed_id"][i]), int(batch["user_id"][i])
            stamp = int(batch["timestamp"][i]) if "timestamp" in batch else None
            hmask = batch["history_valid"][i]
            history = batch["history_item_id"][i][hmask].tolist()
            order, ranks = ranking(y, s)
            result = single_metrics(y, s)
            if self.cosine_index is not None:
                result["cosine_ndcg"] = single_metrics(y, f[:, self.cosine_index])["ndcg"]
            result["mean_ndcg"] = single_metrics(y, average[i, mask])["ndcg"]
            peer_ranks = []
            for peer, score in enumerate(scores):
                result[f"peer_{peer}_ndcg"] = single_metrics(y, score[i, mask])["ndcg"]
                peer_ranks.append(ranking(y, score[i, mask])[1])
            for key, value in result.items():
                self.metric_sums[key] = self.metric_sums.get(key, 0.) + value
            positives, n = int(y.sum()), len(y)
            p, negative = s[y == 1].astype(np.float64), s[y == 0].astype(np.float64)
            log_z = float(np.logaddexp.reduce(s.astype(np.float64)))
            row = {"epoch": self.epoch, "optimizer_step": self.step, "feed_id": feed_id, "user_id": user_id,
                   "timestamp": stamp, "candidate_count": n, "history_length": len(history), "positives": positives,
                   "missing_embedding_fraction": (float((f[:, self.embedding_missing_index] > .5).mean())
                                                   if self.embedding_missing_index is not None else None),
                   "best_positive_rank": int(ranks[y == 1].min()) if positives else None,
                   "positive_recall_at_10": float((ranks[y == 1] <= 10).mean()) if positives else None,
                   "positive_probability_mass": float(np.exp(p - log_z).sum()),
                   "bce": float((np.logaddexp(0., s.astype(np.float64)) - y * s).mean()),
                   "list_loss": float(log_z - p.mean()) if positives else 0.,
                   "pair_error_rate_pessimistic": float((p[:, None] <= negative).mean()) if len(p) and len(negative) else None,
                   "positive_negative_margin": float(p.mean() - negative.mean()) if len(p) and len(negative) else None,
                   "history_item_ids": history, **result,
                   **{f"peer_{j}_best_positive_rank": int(rank[y == 1].min()) if positives else None for j, rank in enumerate(peer_ranks)}}
            feed_rows.append(row)
            for j in range(n):
                candidate_rows.append({"epoch": self.epoch, "optimizer_step": self.step, "feed_id": feed_id,
                                       "item_id": ids[j], "user_id": user_id, "timestamp": stamp,
                                       "category_id": raw_categories[j], "category_index": categories[j],
                                       "target": int(y[j]), "rank": int(ranks[j]), "score": float(s[j]),
                                       "mean_score": float(local_mean[j]),
                                       **{f"peer_{k}_score": float(x[j]) for k, x in enumerate(local_peers)},
                                       **{name: float(value) for name, value in zip(self.feature_names, f[j])}})
            dimensions = {"candidate_count": "<30" if n < 30 else "30-99" if n < 100 else "100-199" if n < 200 else ">=200",
                          "history_length": "empty" if not history else "1-31" if len(history) < 32 else "32-127" if len(history) < 128 else "128-256",
                          "positive_count": "0" if not positives else "1" if positives == 1 else "2-3" if positives < 4 else ">=4",
                          "user_vector": "zero" if float(batch["user_aux"][i, 1]) > .5 else "present"}
            fraction = row["missing_embedding_fraction"]
            if fraction is not None:
                dimensions["missing_embedding"] = "none" if fraction == 0 else "<=50%" if fraction <= .5 else ">50%"
            if stamp is not None:
                moment = datetime.fromtimestamp(stamp, timezone.utc)
                dimensions.update(day_utc=moment.date().isoformat(), hour_utc=str(moment.hour))
            for dimension, bucket in dimensions.items():
                self._slice(dimension, bucket, result, n, positives)
            # 按“含某类别正例的 feed”分组，而非重排类别子集，避免全负类别 NDCG=1 造成虚假好成绩。
            for category in {raw_categories[j] for j in np.flatnonzero(y)}:
                self._slice("positive_category", category if category is not None else "unknown", result, n, positives)
            for name, array in {"served_score": s, "positive_score": p, "negative_score": negative,
                                **{f"peer_{k}_score": x[i, mask] for k, x in enumerate(scores)},
                                **{name: f[:, j] for j, name in enumerate(self.feature_names)}}.items():
                self.distributions.add(name, array)
            self.feed_count += 1
            self.candidate_count += n
            if self.worst_limit:
                local = candidate_rows[-n:]
                case = {**row, "top_candidates": [local[j] for j in order[:20]],
                        "positive_candidates": [local[j] for j in order if y[j]],
                        "interpretation_status": "hypotheses_not_causal_proof",
                        "observations": {"missed_positive_items_at10": [ids[j] for j in range(n) if y[j] and ranks[j] > 10],
                                         "peer_best_positive_ranks": [row[f"peer_{k}_best_positive_rank"] for k in range(self.peer_count)]},
                        "next_check": "Inspect saved feature/peer scores, then test a matched control or ablation; one failure does not identify a causal module."}
                entry = (-result["ndcg"], self.feed_count, case)
                if len(self.worst) < self.worst_limit:
                    heapq.heappush(self.worst, entry)
                elif entry[:2] > self.worst[0][:2]:
                    heapq.heapreplace(self.worst, entry)
        self._write("candidates", candidate_rows)
        self._write("feeds", feed_rows)

    def finish(self):
        if self.finished or not self.feed_count:
            raise ValueError("diagnostics already finalized or contain no feeds")
        for name, writer in self.writers.items():
            writer.close()
            (self.directory / f"{name}.parquet.tmp").rename(self.directory / f"{name}.parquet")
        self.writers.clear()
        metrics = {"served": {key: self.metric_sums[key] / self.feed_count for key in ("ndcg", "ndcg_at_10", "ndcg_at_30")} | {"groups": self.feed_count},
                   "mean": {"ndcg": self.metric_sums["mean_ndcg"] / self.feed_count},
                   "cosine_baseline": ({"ndcg": self.metric_sums["cosine_ndcg"] / self.feed_count, "groups": self.feed_count}
                                        if self.cosine_index is not None else None),
                   "peers": [{"ndcg": self.metric_sums[f"peer_{k}_ndcg"] / self.feed_count} for k in range(self.peer_count)]}
        slices = [{"dimension": dimension, "bucket": bucket, "feeds": state["feeds"], "candidates": state["candidates"],
                   "positives": state["positives"], "support_status": "sufficient_for_descriptive_slice" if state["feeds"] >= self.minimum else "small_sample",
                   **{key: value / state["feeds"] for key, value in state["sums"].items()},
                   "delta_vs_cosine": ((state["sums"]["ndcg"] - state["sums"]["cosine_ndcg"]) / state["feeds"]
                                        if self.cosine_index is not None else None)}
                  for (dimension, bucket), state in sorted(self.slices.items())]
        summary = {"diagnostics_version": 1, "created_utc": self.created, "epoch": self.epoch, "optimizer_step": self.step,
                   "feeds": self.feed_count, "candidates": self.candidate_count, "metrics": metrics, "slices": slices,
                   "distributions": self.distributions.result(), "metadata": self.metadata,
                   "coverage": "all feeds/candidates yielded by the configured validation loader; no additional diagnostic sampling",
                   "limitations": "One run/slice gives descriptive associations, not causal proof or multi-seed significance. Cosine is an untrained reference, not the official trained baseline."}
        write_json(summary, self.directory / "summary.json")
        write_json([entry[2] for entry in sorted(self.worst, key=lambda e: (-e[0], e[1]))], self.directory / "worst_feeds.json")
        lines = [f"# Validation diagnostics — epoch {self.epoch}", "", f"Feeds: {self.feed_count}; candidates: {self.candidate_count}.", "",
                 "| predictor | NDCG |", "|---|---:|",
                 f"| served | {metrics['served']['ndcg']:.8f} |", f"| mean logits | {metrics['mean']['ndcg']:.8f} |",
                 *[f"| peer {k} | {value['ndcg']:.8f} |" for k, value in enumerate(metrics["peers"])],
                 f"| untrained cosine reference | {_format_optional((metrics['cosine_baseline'] or {}).get('ndcg'), '.8f')} |", "",
                 "## Slice observations", "", "| dimension | bucket | feeds | NDCG | delta vs cosine | support |", "|---|---|---:|---:|---:|---|",
                 *[f"| {s['dimension']} | {s['bucket']} | {s['feeds']} | {s['ndcg']:.6f} | {_format_optional(s['delta_vs_cosine'], '+.6f')} | {s['support_status']} |" for s in slices], "",
                 "Raw evidence: candidates.parquet (keys/targets/ranks/each peer/features), feeds.parquet, worst_feeds.json, summary.json.", "",
                 "Small slices cannot establish why a module failed. The positive_category slice means full feeds containing a positive of that category; slices can overlap."]
        (self.directory / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
        self.finished = True
        return summary


def _summaries(run):
    chosen = {}
    for path in sorted((Path(run) / "diagnostics").glob("epoch_*/summary.json")):
        value = json.loads(path.read_text(encoding="utf-8"))
        value["artifact_directory"] = str(path.parent)
        old = chosen.get(value["epoch"])
        if old is None or value["created_utc"] > old["created_utc"]:
            chosen[value["epoch"]] = value
    return [chosen[k] for k in sorted(chosen)]


def _paired(left, right):
    # 新增配对分析按 feed_id 对齐，用磁盘表避免将全量结果转成两个 Python 大字典。
    # 目的：除了平均变化，还返回实际退步/进步最大的 feed，能继续追到候选级证据。
    with tempfile.TemporaryDirectory(prefix="avito-analysis-") as temporary:
        # sqlite 的事务 context 不会 close；Windows 必须先显式关闭句柄再清理临时目录。
        with closing(sqlite3.connect(str(Path(temporary) / "paired.sqlite"))) as connection:
            connection.execute("PRAGMA cache_size=-8192")
            for name, path in (("a", left), ("b", right)):
                connection.execute(f"CREATE TABLE {name}(feed_id INTEGER PRIMARY KEY, ndcg REAL NOT NULL)")
                for batch in pq.ParquetFile(path).iter_batches(batch_size=2048, columns=["feed_id", "ndcg"]):
                    values = batch.to_pydict()
                    connection.executemany(f"INSERT INTO {name} VALUES (?,?)", zip(values["feed_id"], values["ndcg"]))
            connection.execute("CREATE VIEW paired AS SELECT a.feed_id,a.ndcg AS left_ndcg,b.ndcg AS right_ndcg,b.ndcg-a.ndcg AS delta FROM a JOIN b USING(feed_id)")
            count, mean, improved, worsened, unchanged = connection.execute(
                "SELECT COUNT(*),AVG(delta),SUM(delta>1e-12),SUM(delta< -1e-12),SUM(ABS(delta)<=1e-12) FROM paired").fetchone()
            if not count:
                raise ValueError("no common validation feeds")
            def extremes(direction):
                return [dict(zip(("feed_id", "left_ndcg", "right_ndcg", "delta"), row)) for row in connection.execute(
                    f"SELECT * FROM paired WHERE delta {'< -' if direction == 'ASC' else '>'}1e-12 ORDER BY delta {direction},feed_id LIMIT 20")]
            return {"paired_feeds": count, "left_only": connection.execute("SELECT COUNT(*) FROM a").fetchone()[0] - count,
                    "right_only": connection.execute("SELECT COUNT(*) FROM b").fetchone()[0] - count,
                    "mean_delta": mean, "improved": improved, "worsened": worsened, "unchanged": unchanged,
                    "most_regressed": extremes("ASC"), "most_improved": extremes("DESC"),
                    "inference_limit": "paired descriptive change, not proof of a causal component or independent-seed reproducibility"}


def analyze_run(run, output=None):
    run = Path(run)
    summaries = _summaries(run)
    if not summaries:
        raise ValueError("no completed validation diagnostics; evaluate with --diagnostics to create them")
    epochs, findings, comparisons = [], [], []
    for summary in summaries:
        metrics = summary["metrics"]
        best_peer = max(range(len(metrics["peers"])), key=lambda i: metrics["peers"][i]["ndcg"])
        peer_value = metrics["peers"][best_peer]["ndcg"]
        cosine = (metrics.get("cosine_baseline") or {}).get("ndcg")
        record = {"epoch": summary["epoch"], "ndcg": metrics["served"]["ndcg"], "mean_ndcg": metrics["mean"]["ndcg"],
                  "cosine_ndcg": cosine, "feeds": summary["feeds"],
                  "best_peer_on_this_validation": best_peer, "best_peer_ndcg": peer_value,
                  "mean_minus_best_peer": metrics["mean"]["ndcg"] - peer_value,
                  "delta_vs_cosine": metrics["served"]["ndcg"] - cosine if cosine is not None else None,
                  "evidence": summary["artifact_directory"]}
        epochs.append(record)
        if record["mean_minus_best_peer"] < -1e-12:
            findings.append({"observation": f"epoch {summary['epoch']}: mean logits underperform validation-selected peer {best_peer} by {-record['mean_minus_best_peer']:.8f} NDCG",
                             "interpretation": "Peer scale/disagreement or sampling variation are hypotheses; this alone does not show DML is harmful.",
                             "next_test": "Inspect score distributions and failed feed peer ranks; compare fixed serving rules on a separate validation fold.",
                             "evidence": summary["artifact_directory"]})
        if record["delta_vs_cosine"] is not None and record["delta_vs_cosine"] < 0:
            findings.append({"observation": f"epoch {summary['epoch']}: served NDCG is below untrained cosine by {-record['delta_vs_cosine']:.8f}",
                             "interpretation": "Could reflect undertraining, rank distortion or sample composition; cosine is not a trained baseline and causality is unproven.",
                             "next_test": "Check training component curves, positive ranks and slice support before a matched full-training comparison.",
                             "evidence": summary["artifact_directory"]})
    for left, right in zip(summaries[:-1], summaries[1:]):
        paired = _paired(Path(left["artifact_directory"]) / "feeds.parquet", Path(right["artifact_directory"]) / "feeds.parquet")
        comparisons.append({"from_epoch": left["epoch"], "to_epoch": right["epoch"], **paired})
    result = {"run": str(run), "epochs": epochs, "epoch_comparisons": comparisons, "findings": findings,
              "limitations": "Validation-limited descriptive evidence; no automatic causal claims, no test labels, no invented multi-seed statistics."}
    output = Path(output) if output else run / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    write_json(result, output / "summary.json")
    lines = ["# Run diagnosis", "", f"Run: {run}", "", "| epoch | feeds | served NDCG | cosine | delta | mean - best peer |", "|---:|---:|---:|---:|---:|---:|",
             *[f"| {v['epoch']} | {v['feeds']} | {v['ndcg']:.8f} | {_format_optional(v['cosine_ndcg'], '.8f')} | {_format_optional(v['delta_vs_cosine'], '+.8f')} | {v['mean_minus_best_peer']:+.8f} |" for v in epochs], "",
             "## Findings: observation / interpretation / next verification", ""]
    for number, finding in enumerate(findings, 1):
        lines += [f"{number}. **Observation:** {finding['observation']}", f"   **Interpretation (unproven):** {finding['interpretation']}",
                  f"   **Next test:** {finding['next_test']}", f"   **Evidence:** {finding['evidence']}", ""]
    lines += ["## Epoch comparisons", "", *[json.dumps(v, ensure_ascii=False) for v in comparisons], "", result["limitations"]]
    (output / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return result


def compare_runs(left, right, output=None):
    left, right = Path(left), Path(right)
    a = json.loads((left / "run_manifest.json").read_text(encoding="utf-8"))
    b = json.loads((right / "run_manifest.json").read_text(encoding="utf-8"))
    if a["data_fingerprint"] != b["data_fingerprint"]:
        raise ValueError("data fingerprint mismatch; these runs are not a matched comparison")
    la, rb = _summaries(left), _summaries(right)
    if not la or not rb:
        raise ValueError("both runs need completed diagnostics")
    result = _paired(Path(la[-1]["artifact_directory"]) / "feeds.parquet", Path(rb[-1]["artifact_directory"]) / "feeds.parquet")
    if result["left_only"] or result["right_only"]:
        raise ValueError("validation feed coverage mismatch")
    result.update(left_run=str(left), right_run=str(right), left_epoch=la[-1]["epoch"], right_epoch=rb[-1]["epoch"])
    if output:
        write_json(result, output)
    return result


def code_fingerprint():
    root = Path(__file__).parent
    digest = hashlib.sha256()
    for path in sorted(root.rglob("*.py")):
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()
