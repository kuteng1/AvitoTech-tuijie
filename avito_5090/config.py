"""Validated, checkpoint-serializable configuration."""
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
import math

import yaml


@dataclass
class ModelConfig:
    width: int = 128
    layers: int = 6
    mixer_depth: int = 2
    heads: int = 4
    history_layers: int = 2
    set_layers: int = 2
    dropout: float = 0.1
    user_buckets: int = 65536
    item_buckets: int = 262144
    id_dim: int = 16
    tokens: int = 4
    pool_channels: int = 4
    fmb_rank: int = 32
    query_chunk: int = 128
    checkpoint_blocks: bool = False
    peers: int = 2
    highway: bool = True
    use_pool: bool = True
    use_history: bool = True
    use_fusion: bool = True
    use_context: bool = True
    use_explicit: bool = True
    # 固定B*M槽位为静态图复用服务；默认仍打包真实候选，兼容旧配置/权重。
    pack_candidates: bool = True
    # [5090] 点积读出快路径（bf16 matmul，省掉每层两份 fp32 副本）。
    # 这一版的默认值是 True：本包的目标就是 5090 吞吐；需要逐位对照原实现时显式设 False。
    fast_dots: bool = True
    # 读出层是否强制 fp32：True 时 head 在 autocast(enabled=False) 内用 float32 计算。
    # 默认 False 完全保留历史行为（head 在 bf16 autocast 内算完再 .float()）。
    fp32_head: bool = False
    # 消融：从 18 维显式候选特征中整列移除指定 f 字段（1..5）。每个被删字段同时
    # 移除它的 missing 指示位，因此输入维度 = 18 - 2*len(drop_features)。
    # 默认空元组，完全保留历史行为与既有 checkpoint。
    drop_features: tuple = ()
    # Official f1–f5 only; skip the 13 extra candidate columns.
    raw_candidate_features: bool = False
    keep_candidate_cosines: bool = False

    @property
    def explicit_dim(self):
        if self.raw_candidate_features:
            return 5 - len(self.drop_features) + 2 * self.keep_candidate_cosines
        return 18 - 2 * len(self.drop_features)

    def __post_init__(self):
        if not isinstance(self.raw_candidate_features, bool):
            raise ValueError("model.raw_candidate_features must be bool")
        if type(self.keep_candidate_cosines) is not bool or (self.keep_candidate_cosines and not self.raw_candidate_features):
            raise ValueError("model.keep_candidate_cosines must be bool and requires raw_candidate_features")
        if not isinstance(self.drop_features, tuple):
            raise ValueError("model.drop_features must be a tuple of feature ids")
        if len(set(self.drop_features)) != len(self.drop_features):
            raise ValueError("model.drop_features has duplicates")
        for value in self.drop_features:
            if type(value) is not int or not 1 <= value <= 5:
                raise ValueError("model.drop_features ids must be integers in 1..5")
        if not isinstance(self.pack_candidates, bool):
            raise ValueError("model.pack_candidates must be bool")
        if not isinstance(self.fast_dots, bool):
            raise ValueError("model.fast_dots must be bool")
        if not isinstance(self.fp32_head, bool):
            raise ValueError("model.fp32_head must be bool")
        for key in ("width", "layers", "mixer_depth", "heads", "history_layers", "set_layers",
                    "user_buckets", "item_buckets", "id_dim", "tokens", "pool_channels", "fmb_rank", "query_chunk", "peers"):
            if getattr(self, key) <= 0:
                raise ValueError(f"model.{key} must be positive")
        if self.width % self.heads or not 0 <= self.dropout < 1:
            raise ValueError("width must divide heads; dropout must be in [0,1)")


@dataclass
class TrainConfig:
    epochs: int = 5
    batch_size: int = 4
    accumulate_feeds: int = 32
    learning_rate: float = 0.0003
    weight_decay: float = 0.0001
    warmup_steps: int = 100
    grad_clip: float = 1.0
    ema_decay: float = 0.999
    patience: int = 5
    workers: int = 0
    threads: int = 4
    buffer_size: int = 64
    max_candidates: int = 2048
    max_pair_cells: int = 500000
    max_cross_cells: int = 500000
    max_attention_cells: int = 64000000
    submission_memory_mb: int = 64
    max_train_feeds: int = 0
    max_val_feeds: int = 0
    device: str = "auto"
    precision: str = "auto"
    seed: int = 42
    list_weight: float = 1.0
    lambda_weight: float = 0.5
    bce_weight: float = 0.1
    dml_weight: float = 0.1
    temperature: float = 2.0
    # Loss-only ablation; legacy remains the default for existing configurations.
    loss_type: str = "legacy"
    hard_weight: float = 0.25
    hard_negative_k: int = 20
    hard_margin: float = 0.2
    serve_mode: str = "mean"
    serve_peer: int = 0
    # 此前只保留 epoch 总指标；新增默认诊断和逐 epoch EMA 快照，供失败回放与配对分析。
    diagnostics: bool = True
    diagnostics_log_interval: int = 10
    diagnostics_min_slice_feeds: int = 20
    diagnostics_worst_feeds: int = 20
    diagnostics_save_epoch_weights: bool = True
    # Wall-clock cadence; saves only after an entire accumulation/update window.
    # Zero explicitly disables periodic saves; graceful pause remains available.
    checkpoint_every_seconds: float = 600.0
    # ---- [5090] 执行层 ----
    # CUDA Graph保留为实验API；正式engine明确拒绝graph=True，不静默忽略开关。
    # 真实端到端收益与多桶显存预算未验收前，正式配置保持False。
    graph: bool = False
    graph_m_grid: int = 32          # 候选维桶粒度：M 补齐到该值的整数倍（0 表示不补齐）
    graph_h_grid: int = 32          # 历史维桶粒度
    graph_warmup: int = 3           # 构图前暖机次数（不进训练统计、不动 RNG/梯度）
    graph_pool_factor: float = 1.55  # 图私有池相对暖机工作区的系数（5090 独占显存，无需 2.25）
    graph_margin_gb: float = 1.0     # 构图前要求保留的显存余量
    graph_log_interval: int = 20     # 每多少次更新做一次主机同步取值（不是每步）
    compile_peers: bool = False      # torch.compile 融合逐元素链，需要 triton

    def __post_init__(self):
        for key in ("epochs", "batch_size", "accumulate_feeds", "patience", "threads", "buffer_size",
                    "max_candidates", "max_pair_cells", "max_cross_cells", "max_attention_cells", "submission_memory_mb",
                    "diagnostics_log_interval", "diagnostics_min_slice_feeds", "diagnostics_worst_feeds"):
            if getattr(self, key) <= 0:
                raise ValueError(f"train.{key} must be positive")
        if self.workers < 0 or min(self.max_train_feeds, self.max_val_feeds, self.warmup_steps) < 0:
            raise ValueError("workers, warmup_steps and sample limits must be nonnegative")
        interval = self.checkpoint_every_seconds
        if isinstance(interval, bool) or not isinstance(interval, (int, float)) or not math.isfinite(interval) or interval < 0:
            raise ValueError('train.checkpoint_every_seconds must be a finite nonnegative number')
        if self.learning_rate <= 0 or self.weight_decay < 0 or self.grad_clip <= 0:
            raise ValueError("invalid optimizer configuration")
        if self.submission_memory_mb < 8:
            raise ValueError("submission_memory_mb must be >= 8")
        if not 0 <= self.ema_decay < 1 or self.temperature <= 0:
            raise ValueError("invalid EMA/temperature")
        if self.device not in ("auto", "cpu", "cuda") or self.precision not in ("auto", "fp32", "bf16", "fp16"):
            raise ValueError("invalid device/precision")
        if self.serve_mode not in ("mean", "single") or self.serve_peer < 0:
            raise ValueError("invalid serving mode")
        if min(self.list_weight, self.lambda_weight, self.bce_weight, self.dml_weight) < 0:
            raise ValueError("loss weights must be nonnegative")
        if self.loss_type not in ("legacy", "listwise", "bce", "bce_hard_pair"):
            raise ValueError("train.loss_type must be legacy, listwise, bce or bce_hard_pair")
        for key in ("hard_weight", "hard_margin"):
            value = getattr(self, key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError(f"train.{key} must be finite and nonnegative")
        if isinstance(self.hard_negative_k, bool) or not isinstance(self.hard_negative_k, int) or self.hard_negative_k < 1:
            raise ValueError("train.hard_negative_k must be a positive integer")
        if (self.loss_type == "bce_hard_pair"
                and (self.list_weight, self.lambda_weight, self.bce_weight, self.dml_weight) != (0., 0., 1., 0.)):
            raise ValueError("bce_hard_pair requires list_weight=lambda_weight=dml_weight=0 and bce_weight=1")
        if (self.loss_type == "bce"
                and (self.list_weight, self.lambda_weight, self.bce_weight, self.dml_weight) != (0., 0., 1., 0.)):
            raise ValueError("bce requires list_weight=lambda_weight=dml_weight=0 and bce_weight=1")
        if (self.loss_type == "listwise"
                and (self.list_weight, self.lambda_weight, self.bce_weight, self.dml_weight) != (1., 0., 0., 0.)):
            raise ValueError("listwise requires lambda_weight=bce_weight=dml_weight=0 and list_weight=1")
        for key in ("graph", "compile_peers"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"train.{key} must be bool")
        if self.graph_m_grid < 0 or self.graph_h_grid < 0:
            raise ValueError("graph bucket grids must be nonnegative")
        if self.graph_warmup < 1 or self.graph_log_interval < 1:
            raise ValueError("graph_warmup / graph_log_interval must be positive")
        if self.graph_pool_factor < 1 or self.graph_margin_gb <= 0:
            raise ValueError("graph_pool_factor must be >= 1 and graph_margin_gb > 0")


@dataclass
class Config:
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def __post_init__(self):
        if self.train.serve_peer >= self.model.peers:
            raise ValueError("serve_peer must be less than peers")

    def to_dict(self):
        return asdict(self)


def config_from_dict(raw):
    if not isinstance(raw, dict) or set(raw) - {"model", "train"}:
        raise ValueError("configuration must contain only model/train sections")
    sections = {}
    for name, cls in (("model", ModelConfig), ("train", TrainConfig)):
        value = raw.get(name, {})
        if not isinstance(value, dict):
            raise ValueError(f"{name} must be a mapping")
        unknown = set(value) - {f.name for f in fields(cls)}
        if unknown:
            raise ValueError(f"unknown {name} keys: {sorted(unknown)}")
        if name == "model" and "drop_features" in value and isinstance(value["drop_features"], list):
            value = {**value, "drop_features": tuple(value["drop_features"])}
        sections[name] = cls(**value)
    return Config(**sections)


def load_config(path: Path | str | None):
    return config_from_dict(yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}) if path else Config()
