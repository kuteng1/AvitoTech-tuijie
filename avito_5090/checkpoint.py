"""Atomic versioned checkpoints; no custom pickled classes required."""
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import uuid

import numpy as np
import torch


def save_atomic(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        torch.save(value, temp)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def write_json(value, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{uuid.uuid4().hex}.tmp")
    try:
        temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)


def load_checkpoint(path):
    result = torch.load(path, map_location="cpu", weights_only=True)
    if result.get("version") != 1:
        raise ValueError("unsupported checkpoint version")
    return result


def capture_rng():
    state = np.random.get_state()
    return {"python": random.getstate(), "numpy": [state[0], state[1].tolist(), state[2], state[3], state[4]],
            "torch": torch.get_rng_state(), "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    n = state["numpy"]
    np.random.set_state((n[0], np.asarray(n[1], dtype=np.uint32), n[2], n[3], n[4]))
    torch.set_rng_state(state["torch"])
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


class EMA:
    # 原版实现：trainer.py:ModelEMA 只平均 dense 参数，刻意排除巨型 embedding，配合 Adagrad/cold restart。
    # 原版目的：平滑 dense 更新，同时避免为巨大稀疏表复制状态及把陈旧行持续混入平均。
    # 本版改动：当前较小的 Avito 哈希表也纳入 EMA；验证时原始权重备份到 CPU，engine 另保存 epoch 恢复状态。
    # 适配目的：验证和部署用同一整套权重、恢复契约清晰；代价是多存一套表并增加更新/CPU拷贝开销。
    # 边界：这是为当前规模选择的工程取舍，未证明全参数 EMA 的质量优于原 dense-only EMA。
    def __init__(self, model, decay):
        self.decay = decay
        self.shadow = {name: p.detach().clone() for name, p in model.named_parameters()} if decay else {}

    @torch.no_grad()
    def update(self, model):
        pairs = [(self.shadow[name], param.detach()) for name, param in model.named_parameters()
                 if name in self.shadow]
        if pairs and pairs[0][1].device.type == "cuda":
            torch._foreach_lerp_([a for a, _ in pairs], [b for _, b in pairs], 1. - self.decay)
        else:
            for shadow, param in pairs:
                shadow.lerp_(param, 1. - self.decay)

    @contextmanager
    def apply(self, model):
        # EMA 验证与部署使用同一套权重；备份放 CPU，避免验证阶段额外复制一整套 GPU ID 表。
        backup = {}
        try:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in self.shadow:
                        backup[name] = param.detach().cpu().clone()
                        param.copy_(self.shadow[name])
            yield
        finally:
            with torch.no_grad():
                for name, param in model.named_parameters():
                    if name in backup:
                        param.copy_(backup[name])
