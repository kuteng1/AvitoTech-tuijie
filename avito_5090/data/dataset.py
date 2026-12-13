"""Whole-feed batches with deterministic logical-worker resume cursors."""
import random
from pathlib import Path

from torch.utils.data import IterableDataset, get_worker_info

from .embeddings import EmbeddingStore
from .features import collate_feeds
from .io import manifest, rows_from_groups, validate_unique_feed_ids


class FeedDataset(IterableDataset):
    def __init__(self, data_root, split, vocab, batch_size=4, max_feeds=0, shuffle=False,
                 seed=42, epoch=0, buffer_size=64, max_candidates=2048,
                 max_pair_cells=1_000_000, max_cross_cells=1_000_000,
                 skip_batches=None, skip_worker_feeds=None, next_worker=0, drop_features=(),
                 raw_candidate_features=False, keep_candidate_cosines=False, allow_feed_ids=None):
        super().__init__()
        self.data_root, self.split, self.vocab = Path(data_root), split, vocab
        for name, value in (("batch_size", batch_size), ("buffer_size", buffer_size),
                            ("max_candidates", max_candidates), ("max_pair_cells", max_pair_cells),
                            ("max_cross_cells", max_cross_cells)):
            if not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if max_feeds < 0:
            raise ValueError("max_feeds must be nonnegative")
        self.batch_size, self.shuffle = batch_size, shuffle
        self.seed, self.epoch, self.buffer_size = seed, epoch, buffer_size
        self.max_candidates = max_candidates
        self.max_pair_cells, self.max_cross_cells = max_pair_cells, max_cross_cells
        self.skip_batches = dict(skip_batches) if isinstance(skip_batches, dict) else skip_batches
        self.skip_worker_feeds = dict(skip_worker_feeds) if isinstance(skip_worker_feeds, dict) else skip_worker_feeds
        if self.skip_batches is None:
            self.skip_batches = {}
        if self.skip_worker_feeds is None:
            self.skip_worker_feeds = {}
        self.next_worker = next_worker
        self.drop_features = tuple(drop_features)
        self.raw_candidate_features = raw_candidate_features
        self.keep_candidate_cosines = keep_candidate_cosines
        self.allow_feed_ids = set(int(x) for x in allow_feed_ids) if allow_feed_ids is not None else None
        self.validate_cursor()
        # Global limits and duplicate-feed detection precede worker sharding.
        self.groups = manifest(self.data_root, split, max_feeds)
        validate_unique_feed_ids(self.groups, split)
        self.embeddings = EmbeddingStore(self.data_root / split)

    def validate_cursor(self, workers=None):
        if type(self.next_worker) is not int or self.next_worker < 0:
            raise ValueError('next_worker must be a nonnegative integer logical worker id')
        for name in ('skip_batches', 'skip_worker_feeds'):
            values = getattr(self, name)
            if not isinstance(values, dict) or any(
                    type(k) is not int or k < 0 or type(v) is not int or v < 0
                    for k, v in values.items()):
                raise ValueError(f'{name} must map logical worker ids to nonnegative integers')
        if self.skip_batches.keys() != self.skip_worker_feeds.keys():
            raise ValueError('skip_batches and skip_worker_feeds must cover the same workers')
        for key, batches in self.skip_batches.items():
            feeds = self.skip_worker_feeds[key]
            if feeds < batches or feeds > batches * self.batch_size:
                raise ValueError('inconsistent skip_batches and skip_worker_feeds cursor')
        if workers is not None:
            count = max(1, workers)
            if self.next_worker >= count or any(k >= count for k in self.skip_batches):
                raise ValueError('resume cursor contains an out-of-range logical worker')

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def _fits(self, b, m, h):
        return (b <= self.batch_size and b * m <= self.max_candidates and
                b * m * m <= self.max_pair_cells and b * m * max(1, h) <= self.max_cross_cells)

    def __iter__(self):
        rng = random.Random(self.seed + self.epoch * 1_000_003)
        groups = list(self.groups)
        if self.shuffle:
            rng.shuffle(groups)
        worker = get_worker_info()
        count = worker.num_workers if worker is not None else 1
        self.validate_cursor(count)
        # A fresh DataLoader starts at physical worker 0. Rotate its logical
        # ownership so the first merged batch continues after the consumed one.
        worker_id = ((worker.id if worker is not None else 0) + self.next_worker) % count
        groups = groups[worker_id::count]
        rows = rows_from_groups(groups, self.split)
        if self.allow_feed_ids is not None:
            rows = (row for row in rows if row['feed_id'] in self.allow_feed_ids)

        def ordered_rows():
            if not self.shuffle:
                yield from rows
                return
            buffer = []
            for row in rows:
                buffer.append(row)
                if len(buffer) >= self.buffer_size:
                    rng.shuffle(buffer)
                    buffer.sort(key=lambda f: (len(f["item_id"]), len(f["history__item_id"])))
                    yield from buffer
                    buffer.clear()
            rng.shuffle(buffer)
            buffer.sort(key=lambda f: (len(f["item_id"]), len(f["history__item_id"])))
            yield from buffer

        skip = self.skip_batches.get(worker_id, 0)
        expected_feeds = self.skip_worker_feeds.get(worker_id, 0)
        skipped_batches = skipped_feeds = 0

        def emit(rows):
            nonlocal skipped_batches, skipped_feeds
            if skipped_batches < skip:
                # Replay greedy boundaries, without feature/vector gathering.
                skipped_batches += 1
                skipped_feeds += len(rows)
                if skipped_batches == skip and skipped_feeds != expected_feeds:
                    raise ValueError(f'worker {worker_id}: skipped feed count differs from checkpoint')
                return None
            batch = collate_feeds(rows, self.vocab, self.embeddings,
                                  allow_duplicate_candidates=(self.split == 'train'),
                                  drop_features=self.drop_features,
                                  raw_candidate_features=self.raw_candidate_features,
                                  keep_candidate_cosines=self.keep_candidate_cosines)
            batch['worker_id'] = worker_id
            return batch

        pending, max_m, max_h = [], 0, 0
        for row in ordered_rows():
            m, h = len(row["item_id"]), len(row["history__item_id"])
            if not self._fits(1, m, h):
                raise ValueError(f"{row['_context']} feed_id={row['feed_id']}: single feed exceeds batch budget (M={m}, H={h})")
            next_m, next_h = max(max_m, m), max(max_h, h)
            if pending and not self._fits(len(pending) + 1, next_m, next_h):
                batch = emit(pending)
                if batch is not None:
                    yield batch
                pending, max_m, max_h = [], 0, 0
            pending.append(row)
            max_m, max_h = max(max_m, m), max(max_h, h)
        if pending:
            batch = emit(pending)
            if batch is not None:
                yield batch
        if skipped_batches < skip:
            raise ValueError(f'worker {worker_id}: skip_batches={skip} exceeds available batches ({skipped_batches})')
