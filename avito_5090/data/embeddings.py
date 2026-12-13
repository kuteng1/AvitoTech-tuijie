"""Validated, split-local lazy read-only item embeddings."""
import json
import os
from pathlib import Path

import numpy as np


class EmbeddingStore:
    # 原版实现：UniDot 的 dataset.py 读取 TAAC Parquet 中的 fid/预训练向量字段，模型再做可学习 ID lookup；
    # 没有 Avito 这种“每个 split 独立 data.memmap + 行号索引”的输入协议，本类属于新增数据适配。
    # 原版目的：把其赛事现成的字段直接组装成 ModelInput，而不是通过 Avito embedding_idx 找外部向量。
    # 本版改动：按当前 split 的 metadata 打开只读 int8 memmap，校验形状/字节数，worker 内惰性映射。
    # 适配目的：正确解释 Avito 的独立索引、-1 缺失以及 128 维向量，并避免整表转 float32 常驻 RAM。
    # 来源说明：Avito 官方 baseline 也已使用 memmap；本版增加边界/进程校验及 batch 统一去重，不冒充首创。
    def __init__(self, split_path):
        directory = Path(split_path)
        if directory.name != "item_embeddings":
            directory = directory / "item_embeddings"
        self.path = directory / "data.memmap"
        self.meta_path = directory / "data.meta"
        try:
            self.metadata = json.loads(self.meta_path.read_text(encoding="utf-8"))
            dtype = np.dtype(self.metadata["dtype"])
            self.shape = tuple(self.metadata["shape"])
            self.order = self.metadata["order"]
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid embedding metadata {self.meta_path}: {exc}") from exc
        if dtype != np.dtype("int8"):
            raise ValueError(f"{self.meta_path}: embedding dtype must be int8")
        if (len(self.shape) != 2 or self.shape[1] != 128 or
                any(type(x) is not int or x < 0 for x in self.shape)):
            raise ValueError(f"{self.meta_path}: embedding shape must be [N, 128]")
        if self.order not in ("C", "F"):
            raise ValueError(f"{self.meta_path}: embedding order must be C or F")
        expected = self.shape[0] * 128
        if self.path.stat().st_size != expected:
            raise ValueError(f"{self.path}: byte size mismatch; expected {expected} bytes")
        self._map = None
        self._pid = None

    def __getstate__(self):
        state = self.__dict__.copy()
        state.update(_map=None, _pid=None)
        return state

    def gather(self, indices):
        # 原版无本方法：此处不是修复 UniDot 的负索引错误，而是满足 Avito 新增的 -1 sentinel 契约。
        # 本版做法/目的：先拒绝非法索引，再只读取 index>=0 的行；缺失返回零，避免 NumPy 把 -1 当最后一行。
        index = np.asarray(indices)
        if index.size and not np.issubdtype(index.dtype, np.integer):
            raise ValueError(f"{self.path}: embedding indices must be integers")
        index = index.astype(np.int64, copy=False)
        if np.any(index < -1) or np.any(index >= self.shape[0]):
            raise ValueError(f"{self.path}: embedding index outside [-1, {self.shape[0]})")
        output = np.zeros((*index.shape, 128), dtype=np.float32)
        valid = index >= 0
        if valid.any():
            # Windows spawn 下每个 worker 惰性建立只读映射；只把当前批次需要的行转为 float32。
            if self._map is None or self._pid != os.getpid():
                self._map = np.memmap(self.path, mode="r", dtype=np.int8,
                                      shape=self.shape, order=self.order)
                self._pid = os.getpid()
            output[valid] = self._map[index[valid]].astype(np.float32)
        return output
