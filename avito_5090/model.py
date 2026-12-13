"""Feed-native UniDot: shared history retrieval + fixed feature-token mixing.

[5090 版说明]
本文件是 `code/avito_unidot/avito_unidot/model.py` 的**完整副本**，改动全部用 `# [5090]` 标注。
复制的目的：原目录保持 8 GB 卡上已验证的行为不变，5090 版的实验只发生在这份副本里。
改动只有两类，都不触碰模型数学：
1. `fast_dots`：每层点积读出不再先 `.float()` 生成两份 fp32 副本再做 fp32 矩阵乘，
   而是用 autocast 的 bf16 张量直接 matmul（输入本来就是 bf16，转 fp32 并没有多保留精度）。
   点积之后仍按原式除以 sqrt(d)、乘历史存在性与候选 mask，语义不变。
2. `compile_peers`：把 `peer.forward` 交给 torch.compile 融合 LayerNorm/GELU 逐元素链。
   用「编译绑定方法」而不是「包裹 Module」，因此 `state_dict()` 键名与原版完全一致，
   两边的权重可以互载做对照。
其余（打包/稠密两条路径、损失、掩码、空历史语义）逐字保留。
"""
from contextlib import nullcontext
from dataclasses import asdict

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint

from .config import ModelConfig
from .vendor.unidot.blocks import FuseFFN, WukongLayer

# 本文件把逐条预测适配为 Avito 的整组候选排序。字段投影、历史编排和组内输出在此实现。
# WukongLayer 与 FuseFFN 保留 UniDot 原始计算；固定来源见 vendor/unidot/UPSTREAM.md。


def hash_ids(ids, buckets):
    # 匿名 ID 用固定大小哈希表：真实 ID 映射到 2 以上，0 对应缺失槽 1。
    # 候选和历史共用 item 映射；填充位置由掩码处理。
    return torch.where(ids > 0, (ids * 2654435761).remainder(buckets) + 2, 1)


def projector(input_dim, output_dim):
    return nn.Sequential(nn.Linear(input_dim, output_dim), nn.GELU(), nn.LayerNorm(output_dim))


def encoder(width, heads, depth, dropout):
    layer = nn.TransformerEncoderLayer(width, heads, width * 4, dropout, batch_first=True, norm_first=True)
    return nn.TransformerEncoder(layer, depth, enable_nested_tensor=False, norm=nn.LayerNorm(width))


class SharedRetrieval(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads, self.width, self.chunk = cfg.heads, cfg.width, cfg.query_chunk
        self.q = nn.Linear(cfg.width, cfg.width)
        self.kv = nn.Linear(cfg.width, cfg.width * 2)
        self.out = nn.Linear(cfg.width, cfg.width)
        self.dropout = cfg.dropout

    def forward(self, query, memory, memory_valid):
        b, m, t, d = query.shape
        # K/V 按组保存为 [B,H,D]，同组 M 个候选只分块发送自己的 query。
        # 候选条件移到查询/池化而不进入历史编码器，不等价于逐候选编码历史。
        k, v = self.kv(memory).chunk(2, -1)
        k = k.view(b, -1, self.heads, d // self.heads).transpose(1, 2)
        v = v.view(b, -1, self.heads, d // self.heads).transpose(1, 2)
        keep = memory_valid[:, None, None, :]
        chunks = []
        for start in range(0, m, self.chunk):
            part = query[:, start:start + self.chunk]
            q = self.q(part).reshape(b, -1, self.heads, d // self.heads).transpose(1, 2)
            # SDPA 的 bool=True 表示允许关注；和 Transformer key_padding_mask 语义相反。
            response = F.scaled_dot_product_attention(q, k, v, attn_mask=keep,
                                                      dropout_p=self.dropout if self.training else 0.)
            response = response.transpose(1, 2).reshape(b, part.shape[1], t, d)
            chunks.append(self.out(response))
        return torch.cat(chunks, 1)


class AvitoUniDotBlock(nn.Module):
    def __init__(self, cfg, fast_dots=None):
        super().__init__()
        self.cfg = cfg
        # [5090] None 表示跟随配置；显式传参只给单元测试做逐位对照用。
        self.fast_dots = cfg.fast_dots if fast_dots is None else bool(fast_dots)
        t, d, c = cfg.tokens, cfg.width, cfg.pool_channels if cfg.use_pool else 0
        self.pool_query = nn.Linear(d, c * d) if c else None
        self.retrieval = SharedRetrieval(cfg)
        self.history_fuse = nn.Sequential(nn.LayerNorm(d * 2), nn.Linear(d * 2, d * 2), nn.GELU(), nn.Linear(d * 2, d))
        width = t * 2 + c
        # 两个模块原样来自 UniDot。Wukong 混合固定字段 token，FuseFFN 交换交互路和检索路的残差。
        self.mixers = nn.ModuleList([WukongLayer(width, width // 2, width - width // 2, d,
                                                fmb_rank=cfg.fmb_rank, fmb_hidden_mult=1,
                                                dropout=cfg.dropout) for _ in range(cfg.mixer_depth)])
        self.fuse = FuseFFN(t, t, c, d, hidden_mult=4, dropout=cfg.dropout, T_ih=t,
                            ffn_type="swiglu", scaler_type="sigmoid", scaler_init=.5) if cfg.use_fusion else None
        self.norm_dot = nn.LayerNorm(d)

    def forward(self, w, h, memory, memory_valid, candidate_valid, candidate_indices=None):
        cfg = self.cfg
        b, m, _, d = h.shape
        pool_count = cfg.pool_channels if cfg.use_pool else 0
        queries = [h]
        if pool_count:
            # 用当前候选的交互状态生成多个池化查询，对同一份 Avito 历史取摘要。
            # 这里没有构造上游多域输入；各查询只在这条历史上工作。
            queries.append(self.pool_query(w.mean(-2)).reshape(b, m, pool_count, d))
        if cfg.use_history:
            response = self.retrieval(torch.cat(queries, -2), memory, memory_valid)
            item_response = response[:, :, :cfg.tokens]
            h_out = h + self.history_fuse(torch.cat([h, item_response], -1))
            pool = response[:, :, cfg.tokens:] if pool_count else None
        else:
            item_response, h_out = torch.zeros_like(h), h
            pool = w.new_zeros(b, m, pool_count, d) if pool_count else None
        # 将真实候选移到批轴，token 轴仍是固定字段。这样不会把随机候选位置当成字段。
        # 常规路径复用 CPU 预制索引；单独调用时保留现场构造的兼容路径。
        packed_w = w.reshape(b * m, cfg.tokens * 2, d)
        packed_h = h_out.reshape(b * m, cfg.tokens, d)
        packed_pool = pool.reshape(b * m, pool_count, d) if pool is not None else None
        if cfg.pack_candidates:
            if candidate_indices is None:
                candidate_indices = candidate_valid.reshape(-1).nonzero().flatten()
            packed_w = packed_w.index_select(0, candidate_indices)
            packed_h = packed_h.index_select(0, candidate_indices)
            packed_pool = packed_pool.index_select(0, candidate_indices) if packed_pool is not None else None
        # 固定槽位路径只多算padding；Wukong/Fuse均逐候选独立，T轴仍是字段而非候选。
        # 因此有效候选公式/梯度不变，图形状不再依赖batch里真实候选数量N。
        mixed = torch.cat([packed_w, packed_pool], 1) if packed_pool is not None else packed_w
        for layer in self.mixers:
            mixed = layer(mixed)
        packed_w = mixed[:, :cfg.tokens * 2]
        packed_pool = mixed[:, cfg.tokens * 2:] if pool_count else None
        if self.fuse is not None:
            packed_w, packed_h = self.fuse(packed_w, packed_h, packed_pool)
        if cfg.pack_candidates:
            new_w = torch.zeros_like(w).reshape(b * m, cfg.tokens * 2, d)
            new_h = torch.zeros_like(h).reshape(b * m, cfg.tokens, d)
            new_w.index_copy_(0, candidate_indices, packed_w)
            new_h.index_copy_(0, candidate_indices, packed_h)
            new_w, new_h = new_w.reshape_as(w), new_h.reshape_as(h)
        else:
            keep = candidate_valid[:, :, None, None]
            new_w = packed_w.reshape_as(w) * keep
            new_h = packed_h.reshape_as(h) * keep
        # Highway 保留 U×I 与检索响应的点积，送入最终评分头。
        # Avito 只对现有单历史流产生这些信号，不沿用上游多域维度。
        u = self.norm_dot(new_w[:, :, :cfg.tokens])
        i = self.norm_dot(new_h)
        if self.fast_dots:
            # BF16 快速路径省去输入的 FP32 拷贝，点积定义不变；不要假定不同精度逐位一致。
            ui = torch.matmul(u, i.transpose(-1, -2)).flatten(-2) / d ** .5
            hist_dot = (self.norm_dot(h) * self.norm_dot(item_response)).sum(-1) / d ** .5
        else:
            ui = torch.matmul(u.float(), i.float().transpose(-1, -2)).flatten(-2) / d ** .5
            hist_dot = (self.norm_dot(h).float() * self.norm_dot(item_response).float()).sum(-1) / d ** .5
        # null-memory 只保证空历史分支可学习，不应伪装成真实历史产生显式相似度。
        history_present = ~memory_valid[:, -1]
        hist_dot = hist_dot * history_present[:, None, None]
        dots = torch.cat([ui, hist_dot], -1) * candidate_valid[:, :, None]
        return new_w, new_h, dots


class AvitoUniDotRanker(nn.Module):
    def __init__(self, cfg, vocab, fast_dots=None):
        super().__init__()
        self.cfg = cfg
        d, e, t = cfg.width, cfg.id_dim, cfg.tokens
        self.user_ids = nn.Embedding(cfg.user_buckets + 2, e, padding_idx=0)
        # 两条交互路保留独立 item 投影；候选与历史共享同一模型内的 item/category 词表。
        # 行号只用于定位向量，标签和候选展示位不作为输入字段。
        self.item_ids = nn.Embedding(cfg.item_buckets + 2, e, padding_idx=0)
        def vocab_size(name):
            return max([1, *map(int, vocab[name].values())]) + 1
        self.categories = nn.Embedding(vocab_size("category"), e, padding_idx=0)
        self.event_types = nn.Embedding(vocab_size("event_type"), e, padding_idx=0)
        self.event_sources = nn.Embedding(vocab_size("event_source"), e, padding_idx=0)
        self.user_projection = projector(128 + e + 2 + 4 + 1, t * d)
        self.item_projection_w = projector(128 + e * 2 + cfg.explicit_dim, t * d)
        self.item_projection_h = projector(128 + e * 2 + cfg.explicit_dim, t * d)
        self.history_projection = projector(128 + e * 4 + 2, d)
        self.recency = nn.Embedding(256, d)
        self.null_history = nn.Parameter(torch.zeros(1, 1, d))
        self.history_encoder = encoder(d, cfg.heads, cfg.history_layers, cfg.dropout)
        self.blocks = nn.ModuleList([AvitoUniDotBlock(cfg, fast_dots=fast_dots) for _ in range(cfg.layers)])
        self.summary = projector(t * 3 * d, d)
        self.context = encoder(d, cfg.heads, cfg.set_layers, cfg.dropout) if cfg.use_context else None
        highway_dim = cfg.layers * (t * t + t) if cfg.highway else 0
        self.highway_norm = nn.LayerNorm(highway_dim) if highway_dim else None
        extra = cfg.explicit_dim if cfg.use_explicit else 0
        # 原版实现：ClassifierHead 可额外预测 log1p(label_time-timestamp)，trainer 加 delay MSE 辅助监督。
        # 原版目的：利用原比赛可见的反馈延迟信号约束转化预测表示。
        # 本版改动：只输出候选相关性 logit，不建立 delay head，也不制造对应辅助标签。
        # 适配目的：Avito 没有 label_time；保留不可监督的原版 head 不属于有效的“最全配置”。
        self.head = nn.Sequential(nn.Linear(d + highway_dim + extra, d * 2), nn.GELU(),
                                  nn.Dropout(cfg.dropout), nn.Linear(d * 2, 1))

    def encode_history(self, batch):
        c = self.cfg
        valid = batch["history_valid"]
        h = valid.shape[1]
        if h > 256:
            raise ValueError("history longer than Avito's 256 events")
        features = torch.cat([
            batch["history_vector"], self.item_ids(hash_ids(batch["history_item_id"], c.item_buckets)),
            self.categories(batch["history_category"]), self.event_types(batch["history_event_type"]),
            self.event_sources(batch["history_event_source"]), batch["history_aux"],
        ], -1)
        history = self.history_projection(features) + self.recency(torch.arange(h, device=valid.device))[None]
        # 历史按新近位置编码；数据里没有每个历史事件的真实时间戳，不用请求时间补造。
        # 空历史给一个有效的 null key，避免注意力所有键都被屏蔽；它不算真实事件。
        history = torch.cat([history, self.null_history.expand(len(valid), -1, -1)], 1)
        memory_valid = torch.cat([valid, ~valid.any(1, keepdim=True)], 1)
        return self.history_encoder(history, src_key_padding_mask=~memory_valid), memory_valid

    def encode_readout(self, batch):
        """Original context summary, Highway and explicit parts, before Head.

        Parameter names and the original operation order are unchanged. The
        multi-view model replaces only readout[0] after this method returns.
        """
        c = self.cfg
        valid = batch["candidate_valid"]
        b, m = valid.shape
        candidate_indices = batch.get("candidate_indices")
        if c.pack_candidates and candidate_indices is None:
            # 旧调用者可不传预制索引；只在层循环前生成一次，而非每层重复。
            candidate_indices = valid.reshape(-1).nonzero().flatten()
        user = self.user_projection(torch.cat([
            batch["user_vector"], self.user_ids(hash_ids(batch["user_id"], c.user_buckets)),
            batch["user_aux"], batch["time_features"],
            (~batch["history_valid"].any(1)).float()[:, None],
        ], -1)).reshape(b, c.tokens, c.width)
        candidates = torch.cat([batch["candidate_vector"], self.item_ids(hash_ids(batch["item_id"], c.item_buckets)),
                                self.categories(batch["category"]), batch["candidate_features"]], -1)
        item_w = self.item_projection_w(candidates).reshape(b, m, c.tokens, c.width)
        h = self.item_projection_h(candidates).reshape(b, m, c.tokens, c.width)
        w = torch.cat([user[:, None].expand(-1, m, -1, -1), item_w], -2)
        # 历史为每个模型的每个推荐组编码一次，给组内各候选和各层共用。
        # 上游也跨层复用历史；这里新增的是跨同组候选复用。候选差异仍随各层 query 和 pool 注入。
        memory, memory_valid = self.encode_history(batch)
        all_dots = []
        for block in self.blocks:
            if c.checkpoint_blocks and self.training:
                w, h, dots = checkpoint(block, w, h, memory, memory_valid, valid, candidate_indices, use_reentrant=False)
            else:
                w, h, dots = block(w, h, memory, memory_valid, valid, candidate_indices)
            all_dots.append(dots)
        summary = self.summary(torch.cat([w, h], -2).flatten(-2))
        if self.context is not None:
            # 对组内候选状态 [B,M,D] 做集合自注意力，不加候选位置编码。
            # 屏蔽填充键；对候选换序时，每个候选的分数也随同一顺序换位。
            summary = self.context(summary, src_key_padding_mask=~valid)
        readout = [summary]
        if self.highway_norm is not None:
            readout.append(self.highway_norm(torch.cat(all_dots, -1)))
        if c.use_explicit:
            readout.append(batch["candidate_features"])
        return readout

    def forward(self, batch):
        logits = self._score(self.encode_readout(batch))
        return logits.masked_fill(~batch['candidate_valid'], 0.)

    def _score(self, readout):
        """Candidate logits from the readout tensors.

        fp32_head=True leaves autocast and computes the head in float32, which
        removes the bf16 rounding that collapses near-tied candidates. The
        default keeps the historical path (head under autocast, then .float()).
        """
        with torch.autocast(readout[0].device.type, enabled=False) if self.cfg.fp32_head else nullcontext():
            if self.cfg.fp32_head:
                readout = [part.float() for part in readout]
            return self.head(torch.cat(readout, -1)).squeeze(-1).float()


class MutualRanker(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab):
        super().__init__()
        self.model_config = asdict(cfg)
        # 原版实现：dml.py:DMLModel 强制共享 ID embedding，peer0 lookup 一次供各 peer 使用；dense 塔独立。
        # 原版目的：在巨型稀疏表下节省多模型内存，同时进行互学习；共享表会接收所有 peer 的梯度。
        # 本版改动：每个 peer 的可学习参数（包括 ID 表）独立；只共享 batch 输入与固定向量的读取结果。
        # 适配目的：简化 Avito 的参数/恢复契约、保留独立 peer；当前小哈希表已通过 8GB GPU 测试。
        # 代价与边界：相对原版稀疏共表会多占内存；没有实验证明独立表或从零训练 DML 的质量更好。
        self.peers = nn.ModuleList([AvitoUniDotRanker(cfg, vocab) for _ in range(cfg.peers)])

    def forward(self, batch):
        return [peer(batch) for peer in self.peers]

    def serve(self, batch, mode="mean", peer=0):
        if mode == "single":
            return self.peers[peer](batch)
        if mode != "mean":
            raise ValueError(f"invalid serving mode: {mode}")
        # logits 均值避免 sigmoid 饱和制造额外同分；最终以 float32 存储和评估。
        return torch.stack(self(batch)).mean(0)


def compile_peers(model, mode="default", fullgraph=False, dynamic=False):
    """[5090] 用 torch.compile 融合逐元素链，且不改变 state_dict 键名。

    编译的是 `peer.forward` 这个**绑定方法**：参数仍然挂在 peer 自己身上，
    所以 `model.state_dict()` 与原版逐键相同，5090 版与原版 checkpoint 可以互载。
    必须在 CUDA Graph 捕获之前编译：图捕获的是编译后实际执行的内核序列。
    没有 triton 的环境（例如没装 triton-windows 的 Windows）会在第一次前向时报错，
    因此调用方要先探测 `import triton`，失败就退回未编译路径。
    """
    if not hasattr(torch, "compile"):
        raise RuntimeError("当前 torch 没有 torch.compile")
    for peer in model.peers:
        peer.forward = torch.compile(peer.forward, mode=mode, fullgraph=fullgraph, dynamic=dynamic)
    return model
