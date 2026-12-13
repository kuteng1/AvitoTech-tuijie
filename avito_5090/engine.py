"""Training, evaluation and streaming prediction for complete Avito feeds."""
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import time
import uuid
import hashlib
import traceback
from datetime import datetime, timezone

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader

from .checkpoint import EMA, capture_rng, load_checkpoint, restore_rng, save_atomic, write_json
from .config import config_from_dict
from .data import FeedDataset, build_vocab, data_fingerprint
from .data.tiers import load_tier_ids
from .losses import mutual_ranking_loss
from .metrics import MetricAccumulator
from .model import MutualRanker
from .submission import check_submission
from .diagnostics import ValidationDiagnostics, TrainingDiagnostics, analyze_run, code_fingerprint
from .training_control import PauseControl


def runtime(config, device_override=None):
    # 原版实现：trainer 的 CUDA 训练主要使用 bf16 autocast，推理精度在 config.py 独立设置。
    # 原版目的：利用 bf16 的范围和吞吐，不需要 fp16 GradScaler。
    # 本版改动：提供显式 auto/fp32/bf16/fp16 选择，训练和推理配置随 checkpoint 保存；CPU override 用 fp32。
    # 适配目的：让当前单 GPU 与 CPU 都能使用同一项目；fp16 的溢出回退是新增路径的职责，不是原版缺陷。
    device = device_override or config.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA requested but unavailable")
    precision = config.precision
    if precision == "auto":
        precision = "bf16" if device == "cuda" and torch.cuda.is_bf16_supported() else "fp32"
    if device_override == "cpu":
        # checkpoint 的训练精度不应阻止 CPU 部署；权重保存为 float32，显式 CPU 推理统一回退 fp32。
        precision = "fp32"
    if device == "cpu" and precision == "fp16":
        raise ValueError("fp16 requires CUDA; use fp32 on CPU")
    if device == "cuda" and precision == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("bf16 unsupported on this device")
    return torch.device(device), precision


def autocast(device, precision):
    return torch.autocast(device.type, dtype={"bf16": torch.bfloat16, "fp16": torch.float16}[precision]) if precision != "fp32" else nullcontext()


def to_device(batch, device):
    return {key: value.to(device, non_blocking=device.type == "cuda") if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def dataset(root, split, vocab, config, limit=0, epoch=0, model_config=None, allow_feed_ids=None):
    # 原版实现：参考 launcher 按逐样本 batch_size 和固定的各域 seq_max_lens 控制工作量。
    # 原版目的：在其已知样本形状下管理训练吞吐和显存。
    # 本版改动：除动态 M/H 外，把 peer、macro-layer、head、query/pool token 倍率折进预算。
    # 适配目的：同样 B*M*H 在不同 full/资源配置下不被错误视为相同开销；这是工作量估计，不是显存硬保证。
    pair_budget, cross_budget = config.max_pair_cells, config.max_cross_cells
    if model_config is not None:
        # full 的 peer/层/head/query 数进入预算；同一 B*M*H 不代表不同模型占用相同资源。
        c = model_config
        cross_factor = c.peers * c.layers * c.heads * (c.tokens + (c.pool_channels if c.use_pool else 0))
        pair_factor = c.peers * c.heads * c.set_layers
        cross_budget = min(cross_budget, max(1, config.max_attention_cells // cross_factor))
        pair_budget = min(pair_budget, max(1, config.max_attention_cells // pair_factor))
    return FeedDataset(Path(root), split, vocab, batch_size=config.batch_size, max_feeds=limit,
                        allow_feed_ids=allow_feed_ids,
                       shuffle=split == "train", seed=config.seed, epoch=epoch,
                       buffer_size=config.buffer_size, max_candidates=config.max_candidates,
                       max_pair_cells=pair_budget, max_cross_cells=cross_budget,
                       drop_features=(model_config.drop_features if model_config is not None else ()),
                        raw_candidate_features=(model_config.raw_candidate_features if model_config is not None else False),
                        keep_candidate_cosines=(model_config.keep_candidate_cosines if model_config is not None else False))


def loader(source, config, device):
    # Iterator construction draws a base seed even with zero workers. Isolate
    # this draw from the model/dropout RNG restored by a resume checkpoint.
    generator = torch.Generator().manual_seed(config.seed + getattr(source, 'epoch', 0) * 1_000_003)
    if isinstance(source, FeedDataset):
        source.validate_cursor(config.workers)
    kwargs = {"batch_size": None, "num_workers": config.workers, "pin_memory": device.type == "cuda",
              "generator": generator, "in_order": True}
    if config.workers:
        kwargs.update(multiprocessing_context="spawn", prefetch_factor=1)
    return DataLoader(source, **kwargs)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.inference_mode()
def evaluate_model(model, source, config, device, precision, diagnostics=None):
    model.eval()
    main = MetricAccumulator()
    peers = [MetricAccumulator() for _ in model.peers]
    start = time.perf_counter()
    for cpu_batch in loader(source, config, device):
        batch = to_device(cpu_batch, device)
        with autocast(device, precision):
            outputs = model(batch)
        scores = [x.float().cpu().numpy() for x in outputs]
        if diagnostics is not None:
            diagnostics.add(cpu_batch, scores, config.serve_mode, config.serve_peer)
        labels, valid = cpu_batch["target"].numpy(), cpu_batch["candidate_valid"].numpy()
        targets = [y[v] for y, v in zip(labels, valid)]
        for acc, score in zip(peers, scores):
            acc.update(targets, [s[v] for s, v in zip(score, valid)])
        served = np.stack(scores).mean(0) if config.serve_mode == "mean" else scores[config.serve_peer]
        main.update(targets, [s[v] for s, v in zip(served, valid)])
    return main.result() | {"peers": [acc.result() for acc in peers], "seconds": time.perf_counter() - start,
                            "serve_mode": config.serve_mode, "serve_peer": config.serve_peer}


def _base_checkpoint(cfg, vocab, fingerprint, epoch, step):
    return {"version": 1, "config": cfg.to_dict(), "vocab": vocab, "fingerprint": fingerprint,
            "epoch": epoch, "step": step, "preprocessing_version": 1,
            "upstream_commit": "1399702006a1fc2f86329c8c6133f3f3ac1e6d0d"}


def _validate_mid_epoch(mid, config, epoch):
    if mid is None:
        return
    required = {'version', 'epoch', 'feeds', 'candidates', 'epoch_loss', 'skipped_overflow',
                'train_seconds', 'peak_gpu_bytes', 'diagnostics', 'workers',
                'worker_batches', 'worker_feeds', 'next_worker'}
    if (not isinstance(mid, dict) or not required.issubset(mid)
            or type(mid['version']) is not int or mid['version'] != 3):
        raise ValueError('incomplete or unsupported mid-epoch checkpoint; logical-worker v3 is required')
    integers = ('epoch', 'feeds', 'candidates', 'skipped_overflow', 'peak_gpu_bytes', 'workers', 'next_worker')
    if any(type(mid[name]) is not int or mid[name] < 0 for name in integers) or mid['epoch'] != epoch:
        raise ValueError('invalid mid-epoch cursor counters')
    if mid['workers'] != config.workers:
        raise ValueError(f"resume requires workers={mid['workers']} to keep the exact data order")
    count = max(1, config.workers)
    if mid['next_worker'] >= count:
        raise ValueError('invalid mid-epoch next_worker cursor')
    batches, feeds = mid['worker_batches'], mid['worker_feeds']
    for mapping in (batches, feeds):
        if not isinstance(mapping, dict) or any(
                type(k) is not int or not 0 <= k < count or type(v) is not int or v < 0
                for k, v in mapping.items()):
            raise ValueError('invalid mid-epoch per-worker cursor')
    if batches.keys() != feeds.keys() or sum(feeds.values()) != mid['feeds']:
        raise ValueError('invalid mid-epoch per-worker feed totals')
    if any(not batches[k] <= feeds[k] <= batches[k] * config.batch_size for k in batches):
        raise ValueError('invalid mid-epoch batch/feed cursor relationship')
    for name in ('epoch_loss', 'train_seconds'):
        value = mid[name]
        if (isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
                or (name == 'train_seconds' and value < 0)):
            raise ValueError(f'invalid mid-epoch {name}')
    diagnostic = mid['diagnostics']
    names = {'epoch_feeds', 'updates', 'feeds', 'candidates', 'slots', 'history', 'history_slots',
             'wait', 'feed_ids', 'last', 'window_updates', 'overflows', 'clipped', 'nonfinite',
             'norm_min', 'norm_max', 'components', 'epoch_components', 'window_elapsed_seconds'}
    if not isinstance(diagnostic, dict) or not names.issubset(diagnostic):
        raise ValueError('incomplete mid-epoch diagnostics state')
    for name in ('epoch_feeds', 'updates', 'feeds', 'candidates', 'slots', 'history', 'history_slots',
                 'window_updates', 'overflows', 'clipped', 'nonfinite'):
        if type(diagnostic[name]) is not int or diagnostic[name] < 0:
            raise ValueError('invalid mid-epoch diagnostics counters')
    if (diagnostic['epoch_feeds'] != mid['feeds'] or diagnostic['feeds'] > mid['feeds']
            or diagnostic['candidates'] > diagnostic['slots']
            or diagnostic['history'] > diagnostic['history_slots']):
        raise ValueError('mid-epoch diagnostics and feed cursor disagree')
    for name in ('wait', 'window_elapsed_seconds'):
        value = diagnostic[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
            raise ValueError('invalid mid-epoch diagnostics timing')
    if (not isinstance(diagnostic['feed_ids'], list) or len(diagnostic['feed_ids']) > 32
            or any(type(value) is not int for value in diagnostic['feed_ids'])
            or (diagnostic['last'] is not None and not isinstance(diagnostic['last'], dict))):
        raise ValueError('invalid bounded mid-epoch diagnostics window')
    for name in ('components', 'epoch_components'):
        values = diagnostic[name]
        if not isinstance(values, dict) or any(
                not isinstance(key, str) or not isinstance(value, torch.Tensor)
                or value.numel() != 1 or not bool(torch.isfinite(value).all())
                for key, value in values.items()):
            raise ValueError('invalid mid-epoch diagnostic loss components')


def train(data, output, cfg, resume=None, epochs=None, init_from=None, tier_index_dir=None):
    if cfg is not None and cfg.train.graph:
        raise ValueError("graph=True is experimental; use graph=False for the production engine")
    if resume and init_from:
        raise ValueError("resume continues one run; init_from starts a fresh run from weights")
    # 此前失败只抛异常；现在留存失败栈与最近一次已完成日志，避免下次仅凭记忆解释。
    directory = Path(output)
    failure_context = {}
    owned = not directory.exists() or (resume and Path(resume).is_file() and Path(resume).resolve().parent == directory.resolve())
    try:
        with PauseControl(directory) as pause:
            return _train_impl(data, output, cfg, resume, epochs, failure_context, pause=pause, init_from=init_from, tier_index_dir=tier_index_dir)
    except Exception as exc:
        if owned and directory.exists():
            write_json({"status": "failed", "created_utc": datetime.now(timezone.utc).isoformat(),
                        "error_type": type(exc).__name__, "error": str(exc), "traceback": traceback.format_exc(),
                        "active_context": failure_context,
                        "last_progress": str(directory / "progress.json")},
                       directory / f"failure-{uuid.uuid4().hex[:8]}.json")
        raise


def _train_impl(data, output, cfg, resume=None, epochs=None, failure_context=None, pause=None, init_from=None, tier_index_dir=None):
    failure_context = failure_context if failure_context is not None else {}
    data, output = Path(data), Path(output)
    pause = pause if pause is not None else PauseControl(output)
    checkpoint_data = load_checkpoint(resume) if resume else None
    # init_from starts a NEW run (fresh optimizer/scheduler/epoch counters) but keeps the
    # parent's weights and vocabulary, so a subset of the original data cannot shrink the
    # embedding tables and break load_state_dict.
    parent = load_checkpoint(init_from) if init_from else None
    if checkpoint_data:
        if checkpoint_data.get("kind") != "resume":
            raise ValueError("resume requires last.pt, not an inference checkpoint")
        if Path(resume).resolve().parent != output.resolve():
            raise ValueError("resume output must be the checkpoint's run directory")
        saved_cfg = config_from_dict(checkpoint_data["config"])
        if cfg is not None and cfg.to_dict() != saved_cfg.to_dict():
            raise ValueError("resume configuration mismatch; use --epochs for extending training")
        cfg = saved_cfg
    elif output.exists():
        raise FileExistsError(f"run directory already exists: {output}")
    if cfg is None:
        raise ValueError("configuration is required for new training")
    if epochs is not None:
        cfg.train.epochs = int(epochs)
        cfg.train.__post_init__()
    if cfg.train.graph:
        raise ValueError('graph=True is experimental; use graph=False for the production engine')
    mid_epoch = checkpoint_data.get('mid_epoch') if checkpoint_data else None
    _validate_mid_epoch(mid_epoch, cfg.train, checkpoint_data['epoch'] if checkpoint_data else 0)
    device, precision = runtime(cfg.train)
    torch.set_num_threads(cfg.train.threads)
    seed_all(cfg.train.seed)
    # fingerprint 仅包含训练/验证来源；test 不参与词表、选模、损失或训练统计。
    fingerprint = data_fingerprint(data, splits=("train", "val"))
    if checkpoint_data and checkpoint_data["fingerprint"] != fingerprint:
        raise ValueError("training/validation data fingerprint changed")
    vocab = (checkpoint_data["vocab"] if checkpoint_data
             else parent["vocab"] if parent else build_vocab(data, max_feeds=cfg.train.max_train_feeds))
    model = MutualRanker(cfg.model, vocab).to(device)
    compiled = False
    if cfg.train.compile_peers:
        if device.type != "cuda":
            raise ValueError("compile_peers requires CUDA in the 5090 execution path")
        from .device import has_triton
        from .model import compile_peers
        if not has_triton():
            raise RuntimeError("compile_peers requested but Triton is unavailable")
        # Real batches vary in M/H; dynamic kernels avoid one compile per length.
        compile_peers(model, dynamic=True)
        compiled = True
    # 原版实现：trainer.py 将 embedding 交给 Adagrad，dense 支持 Muon+辅助 AdamW 或 AdamW，
    # 并有大表 cold restart 等配套策略；这是其巨型稀疏参数规模下的优化器设计。
    # 本版改动：当前 Avito 有界哈希表和 dense 参数统一使用标准 AdamW，不移植 cold restart/Muon 依赖。
    # 适配目的：简化安装、CPU/CUDA 运行与完整恢复状态；并非断言 AdamW 的收敛质量优于原优化器。
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.train.learning_rate,
                                  weight_decay=cfg.train.weight_decay, fused=device.type == "cuda")
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and precision == "fp16")
    ema = EMA(model, cfg.train.ema_decay)
    start_epoch = step = stale = 0
    best = -1.
    history = []
    if checkpoint_data:
        model.load_state_dict(checkpoint_data["state_dict"], strict=True)
        optimizer.load_state_dict(checkpoint_data["optimizer"])
        scaler.load_state_dict(checkpoint_data["scaler"])
        ema.shadow = {name: value.to(device) for name, value in checkpoint_data["ema"].items()}
        start_epoch, step = checkpoint_data["epoch"], checkpoint_data["step"]
        best, stale, history = checkpoint_data["best"], checkpoint_data["stale"], checkpoint_data["history"]
        restore_rng(checkpoint_data["rng"])
    elif parent:
        # Parent weights only: optimizer state, scheduler position and epoch counters stay fresh.
        state = parent.get("ema") or parent["state_dict"]
        model.load_state_dict({k: v.to(device) for k, v in state.items()}, strict=True)
        ema.shadow = {name: value.detach().clone() for name, value in model.state_dict().items()}
    pause.enabled = True
    if cfg.train.epochs <= start_epoch:
        raise ValueError(f"epochs must exceed completed epoch {start_epoch}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(cfg.to_dict(), output / "config.json")
    write_json(vocab, output / "vocab.json")
    allow = load_tier_ids(tier_index_dir) if tier_index_dir else None
    train_data = dataset(data, "train", vocab, cfg.train, cfg.train.max_train_feeds, model_config=cfg.model, allow_feed_ids=allow)
    val_data = dataset(data, "val", vocab, cfg.train, cfg.train.max_val_feeds, model_config=cfg.model)
    total_feeds = sum(pq.ParquetFile(file).metadata.num_rows for file in sorted((data / "train/impressions").glob("*.parquet")))
    if cfg.train.max_train_feeds:
        total_feeds = min(total_feeds, cfg.train.max_train_feeds)
    planned_steps = max(1, math.ceil(total_feeds / cfg.train.accumulate_feeds) * cfg.train.epochs)
    parameter_count = sum(p.numel() for p in model.parameters())
    environment = {"torch": str(torch.__version__), "numpy": np.__version__, "device": str(device),
                   "precision": precision, "parameters": parameter_count, "compiled": compiled,
                   "optimizer_fused": device.type == "cuda", "data_fingerprint": fingerprint,
                   "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None}
    write_json(environment, output / "environment.json")
    manifest_path = output / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {"sessions": []}
    manifest.update(data_root=str(data.resolve()), data_fingerprint=fingerprint,
                    coverage={"max_train_feeds": cfg.train.max_train_feeds, "max_val_feeds": cfg.train.max_val_feeds,
                              "planned_train_feeds_per_epoch": total_feeds},
                    diagnostic_schema_version=1)
    manifest["sessions"].append({"created_utc": datetime.now(timezone.utc).isoformat(), "resume": str(resume) if resume else None,
                                 "code_sha256": code_fingerprint(), "config": cfg.to_dict(), "environment": environment,
                                 "config_sha256": hashlib.sha256(json.dumps(cfg.to_dict(), sort_keys=True).encode()).hexdigest()})
    write_json(manifest, manifest_path)
    print(json.dumps({"event": "start", **environment}), flush=True)
    began = time.perf_counter()
    for epoch in range(start_epoch, cfg.train.epochs):
        failure_context.update(epoch=epoch + 1, optimizer_step=step, stage="loading_train")
        model.train()
        train_data.epoch = epoch
        active_mid = mid_epoch if mid_epoch is not None and epoch == start_epoch else None
        train_data.skip_batches = dict(active_mid['worker_batches']) if active_mid else {}
        train_data.skip_worker_feeds = dict(active_mid['worker_feeds']) if active_mid else {}
        train_data.next_worker = active_mid['next_worker'] if active_mid else 0
        train_data.validate_cursor(cfg.train.workers)
        optimizer.zero_grad(set_to_none=True)
        pending = 0
        worker_batches = dict(active_mid['worker_batches']) if active_mid else {}
        worker_feeds = dict(active_mid['worker_feeds']) if active_mid else {}
        next_worker = train_data.next_worker
        epoch_loss = active_mid['epoch_loss'] if active_mid else 0.
        feeds = active_mid['feeds'] if active_mid else 0
        candidates = active_mid['candidates'] if active_mid else 0
        skipped_overflow = active_mid['skipped_overflow'] if active_mid else 0
        carried_seconds = active_mid['train_seconds'] if active_mid else 0.
        carried_peak = active_mid['peak_gpu_bytes'] if active_mid else 0
        epoch_start = time.perf_counter()
        diagnostics = TrainingDiagnostics(output, epoch + 1, cfg.train)
        if active_mid:
            diagnostics.load_state_dict(active_mid['diagnostics'], device)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        last_save = time.perf_counter()

        def save_resume(mid=None):
            if pending:
                raise RuntimeError('resume checkpoint requires a complete accumulation/update window')
            value = _base_checkpoint(cfg, vocab, fingerprint, epoch if mid is not None else epoch + 1, step)
            value.update(kind='resume', state_dict=model.state_dict(), optimizer=optimizer.state_dict(),
                         scaler=scaler.state_dict(), ema=ema.shadow, rng=capture_rng(),
                         best=best, stale=stale, history=history,
                         scheduler={'step': step, 'planned_steps': planned_steps})
            if mid is not None:
                value['mid_epoch'] = mid
            began_save = time.perf_counter()
            save_atomic(value, output / 'last.pt')
            write_json({'saved_utc': datetime.now(timezone.utc).isoformat(), 'epoch': value['epoch'],
                        'optimizer_step': step, 'mid_epoch': mid is not None, 'feeds': feeds,
                        'checkpoint_seconds': time.perf_counter() - began_save,
                        'bytes': (output / 'last.pt').stat().st_size}, output / 'checkpoint_status.json')

        def epoch_state():
            return {'version': 3, 'epoch': epoch, 'feeds': feeds, 'candidates': candidates,
                    'epoch_loss': epoch_loss, 'skipped_overflow': skipped_overflow,
                    'workers': cfg.train.workers, 'next_worker': next_worker,
                    'worker_batches': dict(worker_batches), 'worker_feeds': dict(worker_feeds),
                    'train_seconds': carried_seconds + time.perf_counter() - epoch_start,
                    'peak_gpu_bytes': max(carried_peak, torch.cuda.max_memory_allocated(device)
                                          if device.type == 'cuda' else 0),
                    'diagnostics': diagnostics.state_dict()}

        def paused_result(at_epoch_boundary=False):
            if pending:
                raise RuntimeError('pause checkpoint requires a complete accumulation/update window')
            if not at_epoch_boundary:
                save_resume(epoch_state())
            result = {'status': 'paused', 'epochs_completed': epoch + int(at_epoch_boundary),
                      'active_epoch': epoch + 1, 'optimizer_step': step, 'feeds_in_epoch': feeds,
                      'checkpoint': str((output / 'last.pt').resolve()),
                      'best_val_ndcg': best if best >= 0 else None, 'history': history}
            pause.acknowledge(result)
            print(json.dumps(result, allow_nan=False), flush=True)
            return result

        def update():
            nonlocal step, pending, skipped_overflow, last_save
            scaler.unscale_(optimizer)
            # 原版实现：_train_step 按 accum_steps 缩放逐样本 BCE 后累积，服务其原有 microbatch 协议。
            # 原版目的：获得较大的有效样本 batch，降低单次显存需求。
            # 本版改动：先累积每 feed loss.sum()，unscale 后按实际 pending feed 数归一，再裁剪/更新。
            # 适配目的：动态装批和最后不足窗口的尾批也保持 feed 等权，不能把不同大小 microbatch 简单等权。
            grads = [p.grad for p in model.parameters() if p.grad is not None]
            if device.type == "cuda":
                torch._foreach_div_(grads, float(pending))
            else:
                for grad in grads:
                    grad.div_(pending)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.train.grad_clip,
                                           error_if_nonfinite=not scaler.is_enabled(),
                                           foreach=device.type == "cuda")
            warm = min(1., (step + 1) / max(1, cfg.train.warmup_steps))
            progress = max(0., min(1., (step - cfg.train.warmup_steps) / max(1, planned_steps - cfg.train.warmup_steps)))
            lr = cfg.train.learning_rate * warm * (.1 + .9 * .5 * (1. + math.cos(math.pi * progress)))
            for group in optimizer.param_groups:
                group["lr"] = lr
            previous_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            # fp16 初始 scale 可能正常溢出：让 GradScaler 跳过并回退，不能把跳过计作更新或更新 EMA。
            if scaler.get_scale() < previous_scale:
                skipped_overflow += 1
            else:
                ema.update(model)
                step += 1
            if cfg.train.diagnostics:
                diagnostics.update(step, lr, norm, scaler.get_scale() < previous_scale, scaler.get_scale(),
                                   torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
                                   torch.cuda.max_memory_reserved(device) if device.type == "cuda" else 0)
            pending = 0
            if (not pause.requested() and cfg.train.checkpoint_every_seconds
                    and time.perf_counter() - last_save >= cfg.train.checkpoint_every_seconds):
                save_resume(epoch_state())
                last_save = time.perf_counter()
            return pause.requested()

        ready = time.perf_counter()
        for cpu_batch in loader(train_data, cfg.train, device):
            wait = time.perf_counter() - ready
            # 只在内存保留当前 batch 的键/形状；异常时落盘，避免每个 microbatch 同步写文件。
            failure_context.update(stage="forward_backward", optimizer_step=step,
                                   feed_ids=cpu_batch["feed_id"].tolist(),
                                   candidate_counts=cpu_batch["candidate_valid"].sum(1).tolist(),
                                   history_lengths=cpu_batch["history_valid"].sum(1).tolist(),
                                   padded_candidate_shape=list(cpu_batch["candidate_valid"].shape),
                                   device=str(device), precision=precision)
            batch = to_device(cpu_batch, device)
            with autocast(device, precision):
                outputs = model(batch)
            # 排序损失在 float32 下计算；AMP 只作用于模型计算。
            # collate 已验证每个 feed 非空；不在 GPU 上为同一结构契约反复取标量同步。
            per_feed, parts = mutual_ranking_loss(outputs, batch["target"], batch["candidate_valid"], cfg.train, check_valid=False)
            if not torch.isfinite(per_feed).all():
                raise FloatingPointError(f"nonfinite loss at epoch={epoch + 1}, feed_ids={cpu_batch['feed_id'].tolist()}")
            scaler.scale(per_feed.sum()).backward()
            count = len(per_feed)
            pending += count
            feeds += count
            candidates += int(cpu_batch["candidate_valid"].sum())
            worker_id = int(cpu_batch['worker_id'])
            worker_batches[worker_id] = worker_batches.get(worker_id, 0) + 1
            worker_feeds[worker_id] = worker_feeds.get(worker_id, 0) + count
            next_worker = (worker_id + 1) % max(1, cfg.train.workers)
            epoch_loss += float(per_feed.detach().sum())
            diagnostics.observe(cpu_batch, parts, wait)
            if pending >= cfg.train.accumulate_feeds and update():
                return paused_result()
            ready = time.perf_counter()
        if not feeds:
            raise ValueError("no training feeds")
        if pending and update():
            return paused_result()
        if pause.requested():
            return paused_result()
        loss_components = diagnostics.finish() if cfg.train.diagnostics else {
            key: float(value / diagnostics.epoch_feeds) for key, value in diagnostics.epoch_components.items()}
        train_seconds = carried_seconds + time.perf_counter() - epoch_start
        # Preserve completed training even if validation subsequently fails.
        save_resume(epoch_state())
        with ema.apply(model):
            failure_context.update(stage="validation", optimizer_step=step)
            # 此前只返回聚合 NDCG，无法还原错排；新增整份 val 的原始候选、peer 分数、切片与坏例。
            # 目的：以后“哪里差”由原始结果回答；“为什么差”必须进一步对照验证，不能把相关性写成因果。
            diag_name = f"epoch_{epoch + 1:04d}"
            if (output / "diagnostics" / diag_name).exists():
                diag_name += f"_attempt_{uuid.uuid4().hex[:8]}"
            epoch_checkpoint = output / "checkpoints" / f"{diag_name}.pt"
            metadata = {"split": "val", "weight_kind": "EMA" if ema.shadow else "raw", "data_fingerprint": fingerprint,
                        "max_val_feeds": cfg.train.max_val_feeds, "device": str(device), "precision": precision,
                        "checkpoint": str(epoch_checkpoint.resolve()) if cfg.train.diagnostics_save_epoch_weights else None}
            if cfg.train.diagnostics:
                with ValidationDiagnostics(output / "diagnostics" / diag_name, epoch + 1, step, len(model.peers), vocab,
                                           cfg.train.diagnostics_min_slice_feeds, cfg.train.diagnostics_worst_feeds, metadata,
                                           drop_features=cfg.model.drop_features,
                                           raw_candidate_features=cfg.model.raw_candidate_features,
                                           keep_candidate_cosines=cfg.model.keep_candidate_cosines) as writer:
                    validation = evaluate_model(model, val_data, cfg.train, device, precision, writer)
                    writer.finish()
                if cfg.train.diagnostics_save_epoch_weights:
                    snapshot = _base_checkpoint(cfg, vocab, fingerprint, epoch + 1, step)
                    snapshot.update(kind="inference", state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, metrics=validation)
                    save_atomic(snapshot, epoch_checkpoint)
            else:
                validation = evaluate_model(model, val_data, cfg.train, device, precision)
            # 原版实现：trainer.py 按验证 AUC 维护 best/top-N checkpoint 池。
            # 原版目的：保存最能区分转化正负例的模型；Avito 则按 feed 内 NDCG 评价。
            # 本版改动：依据部署模式（mean/single）对应的完整 val NDCG 保存 best.pt，@10/@30 只报告。
            # 适配目的：选模与最终评分定义一致，不能沿用原 AUC，也不照搬 baseline 的 @30/Logloss 选模。
            improved = validation["ndcg"] > best
            if improved:
                best, stale = validation["ndcg"], 0
                value = _base_checkpoint(cfg, vocab, fingerprint, epoch + 1, step)
                value.update(kind="inference", state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}, metrics=validation)
                save_atomic(value, output / "best.pt")
            else:
                stale += 1
        record = {"epoch": epoch + 1, "step": step, "loss": epoch_loss / feeds, "feeds": feeds,
                  "candidates": candidates, "train_seconds": train_seconds, "feeds_per_second": feeds / train_seconds,
                  "candidates_per_second": candidates / train_seconds, "val": validation,
                  "skipped_overflow_updates": skipped_overflow,
                  "loss_components": loss_components,
                  "peak_gpu_bytes": max(carried_peak, torch.cuda.max_memory_allocated(device)
                                         if device.type == 'cuda' else 0)}
        history.append(record)
        failure_context.update(stage="checkpoint_and_analysis", optimizer_step=step)
        save_resume()
        with (output / "metrics.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, allow_nan=False) + "\n")
        print(json.dumps(record, allow_nan=False), flush=True)
        if cfg.train.diagnostics:
            analyze_run(output)
        if stale >= cfg.train.patience:
            break
        if pause.requested() and epoch + 1 < cfg.train.epochs:
            return paused_result(at_epoch_boundary=True)
    result = {"status": "completed", "epochs_completed": history[-1]["epoch"], "best_val_ndcg": best, "history": history,
              "seconds": time.perf_counter() - began, "environment": environment}
    if pause.requested():
        pause.acknowledge(result)
    write_json(result, output / "run.json")
    return result


def load_for_inference(path, device_override=None, fp32_head=False):
    state = load_checkpoint(path)
    if state.get("preprocessing_version") != 1:
        raise ValueError("unsupported preprocessing version")
    cfg = config_from_dict(state["config"])
    # Evaluation-only precision override; the trained weights are untouched.
    cfg.model.fp32_head = bool(fp32_head)
    device, precision = runtime(cfg.train, device_override)
    torch.set_num_threads(cfg.train.threads)
    model = MutualRanker(cfg.model, state["vocab"]).to(device)
    model.load_state_dict(state["state_dict"], strict=True)
    if state.get("kind") == "resume" and state.get("ema"):
        model.load_state_dict(state["ema"], strict=True)
    model.eval()
    model.checkpoint_metadata = {"epoch": state["epoch"], "step": state["step"], "fingerprint": state["fingerprint"]}
    return model, cfg, state["vocab"], device, precision


def evaluate(data, checkpoint, split="val", device=None, max_feeds=0, diagnostics=None, fp32_head=False):
    if split not in ("train", "val"):
        raise ValueError("evaluation requires a labeled train/val split")
    model, cfg, vocab, device, precision = load_for_inference(checkpoint, device, fp32_head=fp32_head)
    source = dataset(data, split, vocab, cfg.train, max_feeds, model_config=cfg.model)
    source.shuffle = False
    if diagnostics is None:
        return evaluate_model(model, source, cfg.train, device, precision)
    meta = model.checkpoint_metadata
    with ValidationDiagnostics(diagnostics, meta["epoch"], meta["step"], len(model.peers), vocab,
                               cfg.train.diagnostics_min_slice_feeds, cfg.train.diagnostics_worst_feeds,
                               {"split": split, "checkpoint": str(Path(checkpoint).resolve()), "max_feeds": max_feeds,
                                "data_fingerprint": data_fingerprint(data, splits=(split,)),
                                "weight_kind": "EMA" if cfg.train.ema_decay else "raw"},
                               drop_features=cfg.model.drop_features,
                                raw_candidate_features=cfg.model.raw_candidate_features,
                                keep_candidate_cosines=cfg.model.keep_candidate_cosines) as writer:
        result = evaluate_model(model, source, cfg.train, device, precision, writer)
        writer.finish()
    return result


@torch.inference_mode()
def predict(data, checkpoint, output, template, device=None, max_feeds=0, fp32_head=False):
    # 原版实现：infer.py 累积 sigmoid 概率和 user_ids，再写 predictions.json 的 predictions 字典。
    # 原版目的：满足 TAAC 原预测接口；它不是 Avito 每个 (feed_id,item_id) 一行的 Parquet 模板。
    # 本版改动：按批写 float32 raw logits 与两个 int32 键到临时 Parquet，通过模板检查才生成正式文件。
    # 适配目的：同一用户多次 feed 不丢键，预测可流式写出；raw logits 避免 sigmoid 饱和造成额外同分。
    # 边界：这是输出/排序协议改变，不代表得到了校准后的转化概率。
    output = Path(output)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_name(output.name + f".{uuid.uuid4().hex}.tmp")
    model, cfg, vocab, device, precision = load_for_inference(checkpoint, device, fp32_head=fp32_head)
    source = dataset(data, "test", vocab, cfg.train, max_feeds, model_config=cfg.model)
    schema = pa.schema([("feed_id", pa.int32()), ("item_id", pa.int32()), ("score", pa.float32())])
    try:
        with pq.ParquetWriter(temporary, schema, compression="zstd") as writer:
            for cpu_batch in loader(source, cfg.train, device):
                batch = to_device(cpu_batch, device)
                with autocast(device, precision):
                    scores = model.serve(batch, cfg.train.serve_mode, cfg.train.serve_peer)
                valid = cpu_batch["candidate_valid"].numpy()
                scores = scores.float().cpu().numpy()[valid]
                if not np.isfinite(scores).all():
                    raise FloatingPointError("nonfinite inference scores")
                feed_ids = cpu_batch["feed_id"].numpy()[:, None].repeat(valid.shape[1], axis=1)[valid]
                item_ids = cpu_batch["item_id"].numpy()[valid]
                writer.write_table(pa.Table.from_arrays([pa.array(feed_ids, pa.int32()), pa.array(item_ids, pa.int32()),
                                                        pa.array(scores, pa.float32())], schema=schema))
        # 键集合验证通过才发布正式文件；max_feeds 测试必须配对应的子集模板。
        report = check_submission(temporary, template, cfg.train.submission_memory_mb)
        os.rename(temporary, output)
        report["predictions"] = str(output)
        return report
    finally:
        temporary.unlink(missing_ok=True)
