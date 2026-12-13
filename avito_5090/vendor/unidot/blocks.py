"""MIT UniDot modules extracted verbatim; see UPSTREAM.md and LICENSE."""

import math
from typing import Optional, Tuple
import torch
from torch import nn
from torch.nn import functional as F

class SwiGLU(nn.Module):
    """SwiGLU 2-layer FFN: ``Linear(in, 2h) → split → x1 * SiLU(x2) → Linear(h, out)``.

    By default ``in == out == d_model`` and ``h == d_model * hidden_mult``
    (the standard transformer-FFN shape). ``hidden_dim`` and ``out_dim``
    can be set explicitly to build asymmetric variants — e.g. a trunk that
    takes a wide concat input and outputs at a narrower hidden width.
    """

    def __init__(
        self,
        d_model: int,
        hidden_mult: int = 4,
        hidden_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        hidden_dim = hidden_dim if hidden_dim is not None else d_model * hidden_mult
        out_dim = out_dim if out_dim is not None else d_model
        self.fc = nn.Linear(d_model, 2 * hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc(x)
        x1, x2 = x.chunk(2, dim=-1)
        x = x1 * F.silu(x2)
        x = self.fc_out(x)
        return x

class pSwiGLU(nn.Module):
    """Per-token-position SwiGLU (TokenMixer-Large §3.3.2 Eq. 17-18).

    Each of the ``n_tokens`` positions has its own ``(W_up, W_gate, W_down)``
    matrices. Mathematically equivalent to ``n_tokens`` independent
    :class:`SwiGLU` modules but stored as 3-D parameter tensors so the
    forward is a single batched einsum that keeps GPU utilization high.

    Forward (input ``x ∈ (B, T, D)``):

        up_t   = x_t @ W_up_t   + b_up_t       # (B, T, hidden)
        gate_t = x_t @ W_gate_t + b_gate_t
        h_t    = silu(gate_t) * up_t
        y_t    = h_t @ W_down_t + b_down_t     # (B, T, D)

    Params: ``W_up, W_gate ∈ ℝ^(T, D, h)``; ``W_down ∈ ℝ^(T, h, D)``.
    Total ≈ ``3 · T · D · h``.

    Init:
    - ``W_up``, ``W_gate``: Xavier-uniform per (D, h) slice.
    - ``W_down``: Xavier-uniform per (h, D) slice scaled by
      ``down_init_scale`` (paper Appendix A.7 recommends 0.01 — small-init
      so each pSwiGLU starts close to a small-magnitude residual delta;
      complements ReZero-style alphas without forcing exact zero).
    """

    def __init__(
        self,
        n_tokens: int,
        d_model: int,
        hidden_mult: int = 4,
        hidden_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
        down_init_scale: float = 0.01,
        # When True, share ONE (W_up, W_gate, W_down) across all token
        # positions (a standard SwiGLU) — T× fewer params/FLOPs than the
        # per-token form. When False, per-token weights (TokenMixer-Large §3.3.2).
        share_tokens: bool = False,
    ) -> None:
        super().__init__()
        h = hidden_dim if hidden_dim is not None else d_model * hidden_mult
        d_out = out_dim if out_dim is not None else d_model
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.hidden_dim = h
        self.out_dim = d_out
        self.share_tokens = bool(share_tokens)

        if self.share_tokens:
            # Shared across positions: 2-D weights (params ≈ 3·D·h).
            self.W_up = nn.Parameter(torch.empty(d_model, h))
            self.W_gate = nn.Parameter(torch.empty(d_model, h))
            self.W_down = nn.Parameter(torch.empty(h, d_out))
            self.b_up = nn.Parameter(torch.zeros(h))
            self.b_gate = nn.Parameter(torch.zeros(h))
            self.b_down = nn.Parameter(torch.zeros(d_out))
            with torch.no_grad():
                nn.init.xavier_uniform_(self.W_up)
                nn.init.xavier_uniform_(self.W_gate)
                nn.init.xavier_uniform_(self.W_down)
                self.W_down.mul_(down_init_scale)
        else:
            # Per-token weight tensors (params ≈ 3·T·D·h).
            self.W_up = nn.Parameter(torch.empty(n_tokens, d_model, h))
            self.W_gate = nn.Parameter(torch.empty(n_tokens, d_model, h))
            self.W_down = nn.Parameter(torch.empty(n_tokens, h, d_out))
            self.b_up = nn.Parameter(torch.zeros(n_tokens, h))
            self.b_gate = nn.Parameter(torch.zeros(n_tokens, h))
            self.b_down = nn.Parameter(torch.zeros(n_tokens, d_out))
            # Init: Xavier per-slice on up/gate; small-init on down (ReZero-style).
            with torch.no_grad():
                for t in range(n_tokens):
                    nn.init.xavier_uniform_(self.W_up[t])
                    nn.init.xavier_uniform_(self.W_gate[t])
                    nn.init.xavier_uniform_(self.W_down[t])
                self.W_down.mul_(down_init_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.share_tokens:
            # x: (B, T, D) → (B, T, h), weights shared across T.
            up = torch.matmul(x, self.W_up) + self.b_up
            gate = torch.matmul(x, self.W_gate) + self.b_gate
            h = F.silu(gate) * up
            return torch.matmul(h, self.W_down) + self.b_down
        # Per-token: x: (B, T, D) → (B, T, h)
        up = torch.einsum('btd,tdh->bth', x, self.W_up) + self.b_up
        gate = torch.einsum('btd,tdh->bth', x, self.W_gate) + self.b_gate
        h = F.silu(gate) * up
        # (B, T, h) → (B, T, D_out)
        return torch.einsum('bth,thd->btd', h, self.W_down) + self.b_down

def _pack_token_heads(x: torch.Tensor, num_heads: int, head_dim: int) -> torch.Tensor:
    """Pack ``(B, n_in, D)`` → ``(H, B*d_h, n_in)`` for per-head token-axis matmuls.

    Splits the channel axis ``D = H · d_h`` so each head's ``d_h`` slice can be
    mixed independently along the token axis by a single batched matmul. Inverse
    is :func:`_unpack_token_heads`. Shared by the multi-head paths of
    :class:`LinearCompressionBlock` and :class:`NonlinearCompressionBlock` so the
    non-obvious permute lives in exactly one place.
    """
    B, n_in, _ = x.shape
    return (
        x.view(B, n_in, num_heads, head_dim)
         .permute(2, 0, 3, 1).contiguous()
         .view(num_heads, B * head_dim, n_in)
    )

def _unpack_token_heads(
    y_h: torch.Tensor, B: int, num_heads: int, head_dim: int, n_out: int
) -> torch.Tensor:
    """Inverse of :func:`_pack_token_heads`: ``(H, B*d_h, n_out)`` → ``(B, n_out, D)``."""
    return (
        y_h.view(num_heads, B, head_dim, n_out)
           .permute(1, 3, 0, 2).contiguous()
           .view(B, n_out, num_heads * head_dim)
    )

class NonlinearCompressionBlock(nn.Module):
    """2-layer non-linear compression along the token axis.

    Drop-in replacement for :class:`LinearCompressionBlock` that adds a
    GELU non-linearity between two token-axis projections.

    Single-head (default, ``num_heads=1``): the two Linears are shared
    across the channel dimension (they only touch the token axis), so the
    parameter cost is ``n_in*hidden + hidden*n_out`` plus biases —
    independent of D.

    Multi-head (``num_heads=H > 1``): split D into H slices of
    ``d_h = d_model / H``; each head h has its own ``(fc1_h, fc2_h)``
    pair. Param cost scales linearly with H. ``num_heads=1`` keeps the
    parameter shape identical to the prior implementation so old
    checkpoints load unchanged.

    ``hidden = max(hidden_mult * n_anchor, n_anchor)`` where ``n_anchor``
    is selected by ``hidden_anchor``:

    - ``'output'`` (default): ``n_anchor = n_out``. Compact bottleneck for
      compressors. Param cost bounded by ``n_in × n_out × hidden_mult``.
    - ``'input'``: ``n_anchor = n_in``. Wide bottleneck proportional to
      input width. Useful when the per-position MLP needs capacity matched
      to what it consumes (e.g. UserTokenizer NCB on n_in=624).
    - ``'mean'``: ``n_anchor = (n_in + n_out) // 2``. Balanced — sits
      between input and output. For UserTokenizer (n_in=624, n_out=8):
      hidden=316, ~half the input-anchor cost.

    Constraint when ``num_heads > 1``: ``d_model % num_heads == 0``.
    """

    def __init__(
        self,
        n_in: int,
        n_out: int,
        d_model: int,
        hidden_mult: int = 1,
        dropout: float = 0.0,
        num_heads: int = 1,
        # ``'output'`` (default, legacy): hidden scales with n_out.
        # ``'input'``: hidden scales with n_in. Cost grows when n_in >> n_out.
        # ``'mean'``: hidden scales with (n_in + n_out) // 2 — balanced.
        hidden_anchor: str = 'output',
        # Number of caller-supplied tokens concatenated at the HIDDEN stage —
        # i.e. AFTER fc1+GELU, BEFORE fc2 — so fc2 maps (hidden + n_mid_extra)
        # -> n_out. 0 (default) = legacy (fc2 in = hidden). When > 0, forward()
        # REQUIRES ``mid_extra`` of shape (B, n_mid_extra, D). Lets a caller mix
        # extra tokens into the compression at the intermediate representation.
        n_mid_extra: int = 0,
    ) -> None:
        super().__init__()
        self.n_in = n_in
        self.n_out = n_out
        self.d_model = d_model
        self.num_heads = num_heads
        self.n_mid_extra = int(n_mid_extra)
        if hidden_anchor not in ('output', 'input', 'mean'):
            raise ValueError(
                f"hidden_anchor={hidden_anchor!r} must be 'output', 'input', or 'mean'."
            )
        self.hidden_anchor: str = hidden_anchor
        if hidden_anchor == 'output':
            n_anchor = n_out
        elif hidden_anchor == 'input':
            n_anchor = n_in
        else:  # 'mean'
            n_anchor = (n_in + n_out) // 2
        hidden = max(hidden_mult * n_anchor, n_anchor)
        self.hidden = hidden
        # fc2 reads the hidden tokens plus any mid-stage extra tokens.
        fc2_in = hidden + self.n_mid_extra
        if num_heads == 1:
            self.fc1: nn.Module = nn.Linear(n_in, hidden, bias=True)
            self.fc2: nn.Module = nn.Linear(fc2_in, n_out, bias=False)
        else:
            if d_model % num_heads != 0:
                raise ValueError(
                    f"NonlinearCompressionBlock multi-head requires d_model "
                    f"({d_model}) divisible by num_heads ({num_heads})"
                )
            self.head_dim = d_model // num_heads
            fc1_w = torch.empty(num_heads, n_in, hidden)
            fc2_w = torch.empty(num_heads, fc2_in, n_out)
            for h in range(num_heads):
                nn.init.kaiming_uniform_(fc1_w[h], a=math.sqrt(5))
                nn.init.kaiming_uniform_(fc2_w[h], a=math.sqrt(5))
            self.fc1_weight = nn.Parameter(fc1_w)
            self.fc1_bias = nn.Parameter(torch.zeros(num_heads, hidden))
            self.fc2_weight = nn.Parameter(fc2_w)
            # fc2 has no bias in the single-head version; mirror that.
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.norm = nn.LayerNorm(d_model)

    def forward(
        self, x: torch.Tensor, mid_extra: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # mid_extra: (B, n_mid_extra, D) concatenated at the hidden stage
        # (after fc1+GELU, before fc2). Required iff built with n_mid_extra>0.
        if (self.n_mid_extra > 0) != (mid_extra is not None):
            raise ValueError(
                f"NonlinearCompressionBlock built with n_mid_extra="
                f"{self.n_mid_extra} but forward() got "
                f"mid_extra={'a tensor' if mid_extra is not None else None}"
            )
        if self.num_heads == 1:
            # x: (B, n_in, D) -> (B, D, n_in) → fc1 → [+mid] → fc2 → transpose back
            x_t = x.transpose(-1, -2)
            h = self.fc1(x_t)                      # (B, D, hidden)
            h = self.act(h)
            h = self.drop(h)
            if mid_extra is not None:
                # (B, n_mid_extra, D) -> (B, D, n_mid_extra), concat on token axis
                h = torch.cat([h, mid_extra.transpose(-1, -2)], dim=-1)
            y = self.fc2(h)                        # (B, D, n_out)
            y = y.transpose(-1, -2)                # (B, n_out, D)
            return self.norm(y)
        B = x.shape[0]
        x_h = _pack_token_heads(x, self.num_heads, self.head_dim)
        # fc1: (H, B*d_h, n_in) @ (H, n_in, hidden) + (H, 1, hidden)
        h_h = torch.bmm(x_h, self.fc1_weight) + self.fc1_bias.unsqueeze(1)
        h_h = self.act(h_h)
        h_h = self.drop(h_h)
        if mid_extra is not None:
            # pack the extra tokens the same way, concat on the token axis.
            me_h = _pack_token_heads(mid_extra, self.num_heads, self.head_dim)
            h_h = torch.cat([h_h, me_h], dim=-1)   # (H, B*d_h, hidden+n_mid_extra)
        # fc2: (H, B*d_h, hidden[+mid]) @ (H, hidden[+mid], n_out)
        y_h = torch.bmm(h_h, self.fc2_weight)
        y = _unpack_token_heads(y_h, B, self.num_heads, self.head_dim, self.n_out)
        return self.norm(y)

class WukongLCB(nn.Module):
    """Wukong-paper Linear Compression Block (no LayerNorm tail).

    Single-head (default, ``num_heads=1``): one learnable matrix
    ``W ∈ R^{n_in × n_out}`` mixes the token axis (shared across D).
    Multi-head (``num_heads=H > 1``): split D into H slices of
    ``d_h = d_model / H``; each head has its own ``W_h ∈ R^{n_in × n_out}``.

    Distinct from :class:`LinearCompressionBlock` (which appends a
    ``LayerNorm`` over the d_model axis) — the paper's WukongLayer applies
    a single LayerNorm at the end of the layer over the *concatenated*
    bus, so the per-branch LCB itself stays norm-free.

    Param count: ``H · n_in · n_out``. ``num_heads=1`` matches the prior
    parameter shape so checkpoints load unchanged.

    Constraint when ``num_heads > 1``: ``d_model % num_heads == 0``.
    """

    def __init__(
        self,
        num_emb_in: int,
        num_emb_out: int,
        d_model: Optional[int] = None,
        num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.num_emb_in = num_emb_in
        self.num_emb_out = num_emb_out
        self.num_heads = num_heads
        if num_heads == 1:
            self.weight = nn.Parameter(torch.empty(num_emb_in, num_emb_out))
            nn.init.kaiming_uniform_(self.weight)
        else:
            if d_model is None or d_model % num_heads != 0:
                raise ValueError(
                    f"WukongLCB multi-head requires d_model divisible by "
                    f"num_heads; got d_model={d_model}, num_heads={num_heads}"
                )
            self.d_model = d_model
            self.head_dim = d_model // num_heads
            weight = torch.empty(num_heads, num_emb_in, num_emb_out)
            for h in range(num_heads):
                nn.init.kaiming_uniform_(weight[h], a=math.sqrt(5))
            self.weight = nn.Parameter(weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.num_heads == 1:
            # (B, n_in, D) -> (B, D, n_in) @ (n_in, n_out) -> (B, D, n_out) -> (B, n_out, D)
            out = x.permute(0, 2, 1) @ self.weight
            return out.permute(0, 2, 1)
        B, n_in, D = x.shape
        H, d_h = self.num_heads, self.head_dim
        n_out = self.num_emb_out
        x_h = (
            x.view(B, n_in, H, d_h)
             .permute(2, 0, 3, 1).contiguous()
             .view(H, B * d_h, n_in)
        )
        y_h = torch.bmm(x_h, self.weight)            # (H, B*d_h, n_out)
        return (
            y_h.view(H, B, d_h, n_out)
               .permute(1, 3, 0, 2).contiguous()
               .view(B, n_out, D)
        )

class FMBlock(nn.Module):
    """Wukong Factorization Machine Block (paper-faithful).

    Captures pairwise feature interactions via a low-rank decomposition,
    then projects the flat interaction matrix to a configurable number of
    output tokens via an MLP:

        proj    = (x.permute(0,2,1) @ W_low)             # (B, D, rank)
        fm      = bmm(x, proj)                           # (B, n_in, rank)
        flat    = LayerNorm(fm.reshape(B, n_in*rank))
        out     = MLP(flat)                              # (B, n_out * D)
        out     = out.view(B, n_out, D)

    The ``W_low`` of shape ``(n_in, rank)`` is the "factorization machine"
    factor — it produces a token-axis-compressed view, which is then
    contracted with the original x to produce a (n_in, rank) bilinear
    interaction matrix. The MLP that follows is what gives the FMB its
    nonlinearity and lets the output token count differ from the input.

    No internal residual — the residual lives at the :class:`WukongLayer`
    level, after concatenating with the LCB branch.
    """

    def __init__(
        self,
        num_emb_in: int,
        num_emb_out: int,
        dim_emb: int,
        rank: Optional[int] = None,
        hidden_mult: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        rank = rank if rank is not None else dim_emb
        self.num_emb_in = num_emb_in
        self.num_emb_out = num_emb_out
        self.dim_emb = dim_emb
        self.rank = rank

        # Low-rank factor that compresses the token axis for the FM step.
        self.weight = nn.Parameter(torch.empty(num_emb_in, rank))
        nn.init.kaiming_uniform_(self.weight)

        flat_in = num_emb_in * rank
        flat_out = num_emb_out * dim_emb
        hidden = max(hidden_mult * dim_emb, dim_emb)
        self.norm = nn.LayerNorm(flat_in)
        self.mlp = nn.Sequential(
            nn.Linear(flat_in, hidden),
            nn.GELU(),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden, flat_out),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B = x.shape[0]
        # (B, n_in, D) -> (B, D, n_in) @ (n_in, rank) -> (B, D, rank)
        proj = x.permute(0, 2, 1) @ self.weight
        # bilinear interaction: (B, n_in, D) @ (B, D, rank) -> (B, n_in, rank)
        fm = torch.bmm(x, proj)
        flat = fm.reshape(B, self.num_emb_in * self.rank)
        flat = self.norm(flat)
        out = self.mlp(flat)
        return out.view(B, self.num_emb_out, self.dim_emb)

class WukongLayer(nn.Module):
    """Wukong layer: LCB and FMB run in parallel with residual + LayerNorm.

    Post-norm (paper-faithful — Wukong 2024 Eq. defining the layer, and
    inherited by Kunlun 2026 §4.4.3 which uses the Wukong module unchanged
    inside its Global Interaction MoE)::

        lcb_out = LCB(x)                                   # (B, n_lcb, D)
        fmb_out = FMB(x)                                   # (B, n_fmb, D)
        out     = LayerNorm(concat(fmb_out, lcb_out)
                            + residual_projection(x))

    By default ``num_emb_lcb = num_emb_fmb = num_emb_in // 2`` so the
    output token count matches the input (residual_projection is then
    :class:`Identity`); pass other values to compress / expand the bus
    across layers.
    """

    def __init__(
        self,
        num_emb_in: int,
        num_emb_lcb: int,
        num_emb_fmb: int,
        dim_emb: int,
        fmb_rank: Optional[int] = None,
        hidden_mult: int = 4,
        # Optional override for the FMB MLP's middle width. 0 (default)
        # means "inherit ``hidden_mult``" (legacy behavior). Any positive
        # value overrides — useful for regularizing the FMB-dominant param
        # bucket without touching HyFormer's per-token fusion FFN (which
        # still uses ``hidden_mult``). Most impactful knob for FMB-side
        # capacity at the wukong block (1.34M params/layer × 12 layers
        # ≈ 16M dense in run.sh, dominated by FMB's MLP).
        fmb_hidden_mult: int = 0,
        dropout: float = 0.0,
        lcb_num_heads: int = 1,
    ) -> None:
        super().__init__()
        self.lcb = WukongLCB(
            num_emb_in, num_emb_lcb, d_model=dim_emb, num_heads=lcb_num_heads,
        )
        # Resolve FMB hidden_mult: explicit override wins, else inherit from
        # the WukongLayer-level hidden_mult so legacy configs are byte-identical.
        _fmb_hm = int(fmb_hidden_mult) if fmb_hidden_mult and fmb_hidden_mult > 0 else int(hidden_mult)
        self.fmb_hidden_mult: int = _fmb_hm
        self.fmb = FMBlock(
            num_emb_in=num_emb_in,
            num_emb_out=num_emb_fmb,
            dim_emb=dim_emb,
            rank=fmb_rank,
            hidden_mult=_fmb_hm,
            dropout=dropout,
        )
        n_out = num_emb_lcb + num_emb_fmb
        self.norm = nn.LayerNorm(dim_emb)
        if num_emb_in == n_out:
            self.residual_projection: nn.Module = nn.Identity()
        else:
            self.residual_projection = WukongLCB(
                num_emb_in, n_out, d_model=dim_emb, num_heads=lcb_num_heads,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Post-norm (Wukong/Kunlun paper-faithful default).
        lcb_out = self.lcb(x)                           # (B, n_lcb, D)
        fmb_out = self.fmb(x)                           # (B, n_fmb, D)
        out = torch.cat([fmb_out, lcb_out], dim=1)      # (B, n_lcb+n_fmb, D)
        return self.norm(out + self.residual_projection(x))

class FuseFFN(nn.Module):
    """NCB-mixing + per-token FFN fusion module (Mixer-style, Design B).

    Given ``w_out (B, T_u + T_i, D)`` from Wukong, ``h_out (B, T_i, D)``
    from HyFormer, and ``pooled (B, S·C, D)`` from the per-layer
    multi-channel sequence pool, this module:

    1. concatenates them along the token axis as
       ``[w_out, pooled, h_out]`` of shape ``(B, T_total, D)`` where
       ``T_total = T_u + T_i + S·C + T_i``;
    2. ``NCB(T_total → T_total)`` mixes the token axis (2-layer non-linear
       MLP-Mixer token-mixing, channel-shared); its tail LayerNorm doubles
       as the pre-LN for step 3, so no separate initial LN is needed;
    3. per-token ``Linear(D, hidden·D) → GELU → Linear(hidden·D, D)``
       provides per-token nonlinearity;
    4. per-side ``Linear(D, D)`` projection on the corresponding slice of
       the fused signal produces a same-shape delta for each path. The
       pooled slice in the middle is consumed by the mix+FFN (so its
       content shapes the deltas) but is NOT written back, since pooled
       is recomputed fresh from wukong_state at every layer;
    5. ``proj_w`` / ``proj_h`` are zero-initialized so each block starts
       as a clean residual (delta=0) and has to earn its contribution.

    This replaces the previous flatten-then-MLP design which had
    ~``2·(T_total·D)²`` dense params per layer (e.g. 13M at T=40, D=64).
    The Mixer-style design is ~``T_total² + 2·hidden·D²`` per layer
    (e.g. 10K), trading nonlinear cross-(token,channel) mixing for the
    standard token-mix + per-token-FFN decomposition that powers
    MLP-Mixer / FNet / Wukong's own LCB stack.

    When ``n_pool_tokens == 0`` the layout collapses to ``[w_out, h_out]``.
    """

    def __init__(
        self,
        T_u: int,
        T_i: int,
        n_pool_tokens: int,
        d_model: int,
        hidden_mult: int = 4,
        dropout: float = 0.0,
        mixer_ncb_hidden_mult: int = 1,
        mixer_ncb_hidden_anchor: str = 'output',
        # If None, mirrors T_i (wukong-side). Otherwise the HyFormer slice
        # of the bus has its own token count.
        T_ih: Optional[int] = None,
        # Channel-mix FFN variant (the per-token nonlinearity in step 3):
        #   'gelu'      (default, legacy): shared Linear(D,hD)→GELU→Linear(hD,D).
        #   'swiglu'    : shared SwiGLU (the old --swiglu_fuse_ffn).
        #   'per_token' : pSwiGLU(share_tokens=False) — each of the n_total bus
        #                 tokens gets its OWN (W_up,W_gate,W_down) (per-token
        #                 SwiGLU). Params scale with the bus token count.
        # State-dict keys per variant: gelu→fc1/fc2, swiglu→swiglu,
        # per_token→ptoken_ffn (so existing swiglu checkpoints still load).
        ffn_type: str = 'gelu',
        # Number of heads for the NCB token-axis mixer. 1 = shared weights
        # across all D channels (default). H > 1 splits D into H slices
        # and gives each its own (n_in, hidden, n_out) NCB; param cost
        # scales linearly with H. Requires d_model % num_heads == 0.
        mixer_ncb_num_heads: int = 1,
        # Initial value for the learnable per-side scalar gates on the
        # residual delta (``scaler_w`` / ``scaler_h``). 1.0 (default) =
        # full-strength delta from step 0 — the proj_w/proj_h zero-init
        # already makes delta=0 at step 0, so this only affects how
        # aggressively the model can scale up delta once proj has learned
        # a useful direction. ReZero-style values (~0.1, ~0.01) damp the
        # contribution of each block early and let the optimizer ramp them
        # up over training; useful when block stacking produces unstable
        # residual variance in the first few epochs.
        scaler_init: float = 1.0,
        # Parameterization of the per-side scalar gates. 'raw' (default,
        # legacy): the parameter IS the gate — unbounded, gradient flows
        # 1:1. 'sigmoid': the gate is sigmoid(param) — bounded to (0, 1),
        # init = logit(scaler_init) so the gate starts at exactly
        # ``scaler_init`` (0.5 -> logit 0), gradient damped by s·(1-s) ≤ 0.25
        # near init and vanishing at the bounds. Motivated by raw gates
        # drifting to very different magnitudes between small-data and
        # large-data runs; the bounded form keeps the delta a convex blend.
        # 'none': no learnable gates at all — the delta is added at fixed
        # strength 1.0 (``scaler_init`` ignored, no scaler_w/scaler_h
        # params, so TB Scaler/ logging is naturally empty). The plain
        # pre-activation-residual baseline for A/B against the gated forms.
        scaler_type: str = 'raw',
    ) -> None:
        super().__init__()
        self.T_u = T_u
        self.T_i = T_i
        self.T_ih = T_ih if T_ih is not None else T_i
        self.n_pool_tokens = n_pool_tokens
        self.d_model = d_model
        n_total_tokens = T_u + T_i + n_pool_tokens + self.T_ih
        self.n_total_tokens = n_total_tokens

        # Token-axis mixer: 2-layer non-linear MLP (NCB) along the token
        # axis with shared weights across channels — canonical MLP-Mixer
        # token-mixing block. NCB's tail LayerNorm doubles as pre-LN for
        # the channel-mix below, so we don't need a separate initial LN.
        self.token_mix = NonlinearCompressionBlock(
            n_in=n_total_tokens,
            n_out=n_total_tokens,
            d_model=d_model,
            hidden_mult=mixer_ncb_hidden_mult,
            num_heads=mixer_ncb_num_heads,
            hidden_anchor=mixer_ncb_hidden_anchor,
        )

        # Per-token FFN for channel-axis nonlinearity (the channel-mix MLP).
        # GELU branch keeps fc1/fc2 attributes; SwiGLU branch lives in self.swiglu
        # and skips fc1/fc2. Mutually exclusive.
        if ffn_type not in ('gelu', 'swiglu', 'per_token'):
            raise ValueError(
                f"FuseFFN ffn_type={ffn_type!r} must be gelu|swiglu|per_token."
            )
        self.ffn_type = ffn_type
        if ffn_type == 'per_token':
            # Per-token SwiGLU: one (W_up, W_gate, W_down) per bus token.
            self.ptoken_ffn = pSwiGLU(
                n_tokens=n_total_tokens, d_model=d_model,
                hidden_mult=hidden_mult, share_tokens=False,
            )
        elif ffn_type == 'swiglu':
            self.swiglu = SwiGLU(d_model=d_model, hidden_mult=hidden_mult)
        else:  # 'gelu'
            hidden = max(hidden_mult * d_model, d_model)
            self.fc1 = nn.Linear(d_model, hidden)
            self.fc2 = nn.Linear(hidden, d_model)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

        # Per-side projections that produce same-shape residual deltas.
        # Zero-init so each block starts as a clean residual (delta=0).
        self.proj_w = nn.Linear(d_model, d_model)
        self.proj_h = nn.Linear(d_model, d_model)
        nn.init.zeros_(self.proj_w.weight)
        nn.init.zeros_(self.proj_w.bias)
        nn.init.zeros_(self.proj_h.weight)
        nn.init.zeros_(self.proj_h.bias)
        # Per-layer learnable scalar gates on the residual deltas, init
        # to ``scaler_init`` (default 1.0 = full-strength delta from step
        # 0). proj_w / proj_h are zero-init'd, so delta = 0 at step 0
        # regardless; ``scaler_init`` controls how aggressively the model
        # CAN scale up delta once proj has a non-zero direction. The
        # scaler-side gradient is ``proj(out) · dL/d_delta``, so lowering
        # init slows the proj's effective learning rate proportionally
        # (ReZero-style cold start). With scaler_type='sigmoid' the stored
        # parameter is the LOGIT of the gate (state_dict keys unchanged).
        if scaler_type not in ('raw', 'sigmoid', 'none'):
            raise ValueError(f"Unknown scaler_type: {scaler_type!r}")
        self.scaler_type = scaler_type
        if scaler_type == 'none':
            # Fixed gate of 1.0: no params (state_dict carries no scaler
            # keys; the forward adds delta unscaled).
            self.scaler_w: Optional[nn.Parameter] = None
            self.scaler_h: Optional[nn.Parameter] = None
        else:
            if scaler_type == 'sigmoid':
                # Gate = sigmoid(param) ∈ (0, 1): the stored parameter is the
                # LOGIT, initialized to logit(scaler_init) so the effective
                # gate starts at exactly ``scaler_init`` (0.5 -> 0).
                eps = 1e-4
                p = min(max(float(scaler_init), eps), 1.0 - eps)
                init_val = math.log(p / (1.0 - p))
            else:
                init_val = float(scaler_init)
            self.scaler_w = nn.Parameter(torch.tensor(init_val))
            self.scaler_h = nn.Parameter(torch.tensor(init_val))

        # Per-side post-residual norms: identity (legacy: residual deltas
        # drift unnormed until the final ``self.bus_norm`` before the
        # classifier flatten).
        self.post_norm_w: nn.Module = nn.Identity()
        self.post_norm_h: nn.Module = nn.Identity()

    def forward(
        self,
        w_out: torch.Tensor,
        h_out: torch.Tensor,
        pooled: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns ``(new_wukong_state, new_hyformer_state)``.

        When ``pooled`` is ``None`` and ``n_pool_tokens == 0`` the layout
        is just ``[w_out, h_out]``. Otherwise the layout is
        ``[w_out, pooled, h_out]``; ``pooled`` must have shape
        ``(B, n_pool_tokens, D)``.
        """
        if self.n_pool_tokens > 0:
            assert pooled is not None and pooled.shape[1] == self.n_pool_tokens, (
                f"FuseFFN expects pooled with {self.n_pool_tokens} tokens, "
                f"got shape {tuple(pooled.shape) if pooled is not None else None}"
            )
            bus = torch.cat([w_out, pooled, h_out], dim=1)
        else:
            bus = torch.cat([w_out, h_out], dim=1)

        # 1. NCB token mix (2-layer + GELU, with tail LN), 2. per-token FFN.
        x = self.token_mix(bus)                                  # (B, T_total, D)
        if self.ffn_type == 'per_token':
            fused = self.ptoken_ffn(x)                           # (B, T_total, D) per-token
        elif self.ffn_type == 'swiglu':
            fused = self.swiglu(x)                               # (B, T_total, D)
        else:
            fused = self.fc2(F.gelu(self.fc1(x)))                # (B, T_total, D)
        fused = self.drop(fused)

        # Slice: pool portion sits between w and h, no residual write-back.
        w_end = self.T_u + self.T_i
        h_start = w_end + self.n_pool_tokens
        delta_w = self.proj_w(fused[:, : w_end, :])              # (B, T_u+T_i, D)
        delta_h = self.proj_h(fused[:, h_start :, :])            # (B, T_i, D)
        if self.scaler_type == 'none':
            # Fixed gate 1.0 — plain residual add, no scalar multiply.
            return (
                self.post_norm_w(w_out + delta_w),
                self.post_norm_h(h_out + delta_h),
            )
        if self.scaler_type == 'sigmoid':
            s_w = torch.sigmoid(self.scaler_w)
            s_h = torch.sigmoid(self.scaler_h)
        else:
            s_w, s_h = self.scaler_w, self.scaler_h
        return (
            self.post_norm_w(w_out + s_w * delta_w),
            self.post_norm_h(h_out + s_h * delta_h),
        )
