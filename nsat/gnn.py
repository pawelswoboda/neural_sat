"""Formula GNN (shared by all trails) and cheap per-trail literal features.

FormulaGNN: NeuroSAT-style message passing on the literal-clause graph of the whole clause DB
(original + learned clauses, with separate message types), plus the x <-> -x flip message.
With heads > 0 the mean aggregation is replaced by GATv2-style attention over the incoming
edges of every node. Run once per refresh for all trails; per-trail information enters only through
trail_literal_features, which are exact symbolic quantities computed with scatter ops.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch

from .ragged import expand
import torch.nn as nn

from .clausedb import ClauseDB


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, o))


def _scatter_mean(src, index, size):
    out = torch.zeros((size, src.shape[1]), dtype=src.dtype, device=src.device).index_add_(0, index, src)
    cnt = torch.zeros(size, dtype=src.dtype, device=src.device).index_add_(
        0, index, torch.ones_like(index, dtype=src.dtype))
    return out / cnt.clamp_min(1)[:, None]


class EdgeAttention(nn.Module):
    """GATv2 aggregation: every destination node attends over its incoming edges,
    score = a_h . LeakyReLU(W_s h_src + W_d h_dst + edge type), softmax per node and head."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        assert dim % heads == 0
        self.heads = heads
        self.src, self.dst = nn.Linear(dim, dim), nn.Linear(dim, dim, bias=False)
        self.a = nn.Parameter(torch.randn(heads, dim // heads) * (dim // heads) ** -0.5)

    def forward(self, h_src, h_dst, src, dst, te, size):
        H, E, D = self.heads, src.numel(), h_src.shape[1]
        xs = self.src(h_src)[src] + te                                         # [E, D]
        z = nn.functional.leaky_relu(xs + self.dst(h_dst)[dst], 0.2).view(E, H, D // H)
        e = (z * self.a).sum(-1)                                               # [E, H]
        idx = dst[:, None].expand(-1, H)
        mx = torch.full((size, H), -torch.inf, dtype=e.dtype, device=e.device)
        mx = mx.scatter_reduce(0, idx, e.detach(), "amax")
        w = torch.exp(e - mx[dst])
        alpha = w / torch.zeros((size, H), dtype=e.dtype, device=e.device).index_add_(0, dst, w)[dst]
        msg = (alpha[:, :, None] * xs.view(E, H, D // H)).reshape(E, D)
        return torch.zeros((size, D), dtype=msg.dtype, device=msg.device).index_add_(0, dst, msg)


N_LIT_FEAT = 8   # occurrence counts by width bucket {1,2,3,>=4} x {original, learned}
N_CL_FEAT = 3    # 1/width, log width, learned


def formula_graph(db: ClauseDB):
    """Edges (literal, clause), edge type (0 original / 1 learned) and node features."""
    dev = db.device
    m = db.m
    cl = torch.repeat_interleave(torch.arange(m, device=dev), db.width)
    lit = db.lits
    learned = (cl >= db.num_original).long()
    w = db.width.float()
    bucket = (db.width.clamp(1, 4) - 1)[cl] + 4 * learned
    lf = torch.zeros((2 * db.n, N_LIT_FEAT), device=dev)
    lf.index_put_((lit, bucket), torch.ones_like(w[cl]), accumulate=True)
    lf = torch.log1p(lf)
    cf = torch.stack([1 / w, torch.log(w), (torch.arange(m, device=dev) >= db.num_original).float()], 1)
    return lit, cl, learned, lf, cf


class FormulaGNN(nn.Module):
    def __init__(self, dim: int = 64, layers: int = 4, heads: int = 0):
        super().__init__()
        self.dim, self.layers, self.heads = dim, layers, heads
        self.lit_in = _mlp(N_LIT_FEAT, dim, dim)
        self.cl_in = _mlp(N_CL_FEAT, dim, dim)
        self.edge_type = nn.Embedding(2, dim)
        if heads:                # attention over the edges instead of the mean
            self.l2c = nn.ModuleList(EdgeAttention(dim, heads) for _ in range(layers))
            self.c2l = nn.ModuleList(EdgeAttention(dim, heads) for _ in range(layers))
        else:
            self.l2c = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
            self.c2l = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))
        self.cl_up = nn.ModuleList(_mlp(2 * dim, dim, dim) for _ in range(layers))
        self.lit_up = nn.ModuleList(_mlp(3 * dim, dim, dim) for _ in range(layers))
        self.ln_c = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))
        self.ln_l = nn.ModuleList(nn.LayerNorm(dim) for _ in range(layers))

    def forward(self, db: ClauseDB, warm: Optional[Tuple[torch.Tensor, torch.Tensor]] = None):
        """Returns (h_lit [2n, D], h_clause [m, D]). warm = previous output; clauses added since
        then start from their features only."""
        lit, cl, et, lf, cf = formula_graph(db)
        n2, m = 2 * db.n, db.m
        hl, hc = self.lit_in(lf), self.cl_in(cf)
        if warm is not None:
            pl, pc = warm
            hl = hl + pl
            k = min(pc.shape[0], m)
            hc = torch.cat([hc[:k] + pc[:k], hc[k:]])
        te = self.edge_type(et)
        flip = torch.arange(n2, device=lit.device) ^ 1
        for i in range(self.layers):
            if self.heads:
                mc = self.l2c[i](hl, hc, lit, cl, te, m)
            else:
                mc = _scatter_mean(self.l2c[i](hl)[lit] + te, cl, m)
            hc = self.ln_c[i](hc + self.cl_up[i](torch.cat([hc, mc], 1)))
            if self.heads:
                ml = self.c2l[i](hc, hl, cl, lit, te, n2)
            else:
                ml = _scatter_mean(self.c2l[i](hc)[cl] + te, lit, n2)
            hl = self.ln_l[i](hl + self.lit_up[i](torch.cat([hl, ml, hl[flip]], 1)))
        return hl, hc


N_TRAIL_FEAT = 8


def trail_literal_features(eng, trails: torch.Tensor, clause_feats: bool = True, near_k: int = 0) -> torch.Tensor:
    """Per (trail, literal) features [R, 2n, N_TRAIL_FEAT], all exact:
    true / false / free, Jeroslow-Wang on the trail's residual formula (open clauses weighted
    by 2^-#free), #open binary clauses (i.e. how much the literal propagates), saved phase,
    normalised level of the variable, fraction of all trails in which the literal is true.

    clause_feats=False leaves the two clause features at zero. They are the only ones that read
    the clause DB (every literal occurrence, for every trail); without them the cost is
    O(trails x variables), whatever the number of learned clauses.

    near_k > 0 computes them from the trail's near-unit clauses only: those with at most near_k
    literals that are not false. A clause left out is open with more than near_k free literals,
    so it would add less than 2^-near_k to Jeroslow-Wang; the open-binary count stays exact for
    near_k >= 2. With the engine's false-literal counters (eng.fcnt) these clauses are found
    without reading the DB and only their literals are read; an engine view without counters
    (stored training states) gets the same values from a dense pass."""
    db = eng.db
    R, n2, dev = trails.numel(), 2 * eng.n, eng.device
    a = eng.assign[trails].long()                                  # [R, n]
    lit_ar = torch.arange(n2, device=dev)
    sgn = lit_ar & 1
    al = a[:, lit_ar >> 1]                                         # [R, 2n] value of the var
    is_true = ((al >= 0) & (al == 1 - sgn)).float()
    is_false = ((al >= 0) & (al == sgn)).float()
    free = 1 - is_true - is_false

    if clause_feats and near_k > 0 and getattr(eng, "fcnt", None) is not None:
        r, c = (eng.fcnt[trails, : db.m] >= (db.width - near_k)[None]).nonzero(as_tuple=True)
        seg, idx = expand(db.start[c], db.width[c])                # the literals of the (trail, clause) pairs
        l, rr = db.lits[idx], r[seg]
        lt, lfree = is_true[rr, l], free[rr, l]
        sat = torch.zeros(r.numel(), device=dev).index_add_(0, seg, lt) > 0
        nfree = torch.zeros(r.numel(), device=dev).index_add_(0, seg, lfree)
        open_ = (~sat).float()
        flat = rr * n2 + l
        jw_l = torch.zeros(R * n2, device=dev).index_add_(0, flat, (open_ * torch.exp2(-nfree))[seg] * lfree)
        bin_l = torch.zeros(R * n2, device=dev).index_add_(0, flat, (open_ * (nfree == 2))[seg] * lfree)
        jw_l, bin_l = jw_l.view(R, n2), bin_l.view(R, n2)
    elif clause_feats:
        cl = torch.repeat_interleave(torch.arange(db.m, device=dev), db.width)
        lt, lfree = is_true[:, db.lits], free[:, db.lits]          # [R, E]
        sat = torch.zeros((R, db.m), device=dev).index_add_(1, cl, lt) > 0
        nfree = torch.zeros((R, db.m), device=dev).index_add_(1, cl, lfree)
        open_ = (~sat).float()
        if near_k > 0:
            nfalse = torch.zeros((R, db.m), device=dev).index_add_(1, cl, is_false[:, db.lits])
            open_ = open_ * (nfalse >= (db.width - near_k)[None])
        jw = open_ * torch.exp2(-nfree)                            # [R, m]
        jw_l = torch.zeros((R, n2), device=dev).index_add_(1, db.lits, jw[:, cl] * lfree)
        bin_l = torch.zeros((R, n2), device=dev).index_add_(1, db.lits, (open_ * (nfree == 2))[:, cl] * lfree)
    else:
        jw_l = bin_l = torch.zeros((R, n2), device=dev)

    ph = eng.phase[trails].long()[:, lit_ar >> 1]
    ph_match = (ph == 1 - sgn).float()
    lvl = eng.level[trails].float()[:, lit_ar >> 1]
    lvl = torch.where(lvl >= 0, lvl / eng.dl[trails, None].float().clamp_min(1), torch.zeros_like(lvl))
    av = eng.assign.long()[:, lit_ar >> 1]
    frac_true = ((av >= 0) & (av == 1 - sgn)).float().mean(0, keepdim=True).expand(R, -1)
    return torch.stack([is_true, is_false, free, torch.log1p(jw_l), torch.log1p(bin_l),
                        ph_match, lvl, frac_true], -1)
