"""Lightweight message passing on the clause DB: survey / belief propagation with a few learned
scalars, as a cheap replacement of the formula GNN for large formulas.

Every (clause, literal) edge carries k scalars instead of a D-dimensional vector. Channel j runs
the SP(rho_j) update (rho = 0: belief propagation, rho = 1: survey propagation; Braunstein,
Mezard, Zecchina 2005; Maneva, Mossel, Wainwright 2007; Knuth, TAOCP 7.2.2.2):

    eta[C -> l]  = prod over the other literals l' of C of  Pu / (Pu + Ps + P0)      "C warns l"
    Pu = (1 - rho * P[~l']) * P_C[l'],  Ps = (1 - rho * P_C[l']) * P[~l'],  P0 = rho * P_C[l'] * P[~l']
    P[l] = prod over the clauses C' with l of (1 - eta[C' -> l]),  P_C: without C itself

One iteration is two segment sums in the log domain, O(k * nnz). Learned per channel: rho, the
damping, and an exponent on the clause product that depends on the clause type (original or
learned) and its width. The output per literal is its bias (forced true / forced false / free)
in every channel; a small readout turns biases and per-trail features into decision scores.
"""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .clausedb import ClauseDB

EPS = 1e-12


class SurveyMP(nn.Module):
    def __init__(self, channels: int = 4, iters: int = 20):
        super().__init__()
        self.k, self.iters = channels, iters
        self.rho = nn.Parameter(torch.linspace(-2.0, 5.0, channels))   # logits: from near BP to near SP
        self.damp = nn.Parameter(torch.full((channels,), -1.0))        # logit of the weight of the old message
        self.beta = nn.Parameter(torch.zeros(2, channels))             # log exponent: original / learned
        self.wbeta = nn.Parameter(torch.zeros(channels))               # ... times log(width / 3)

    def init(self, db: ClauseDB, seed: int = 0) -> torch.Tensor:
        g = torch.Generator(device=db.device).manual_seed(seed)
        return torch.rand((db.nnz, self.k), generator=g, device=db.device)

    def forward(self, db: ClauseDB, eta: Optional[torch.Tensor] = None, iters: Optional[int] = None):
        """Returns (bias [2n, 3k]: literal forced true / forced false / free per channel,
        eta [nnz, k] for a warm start after clauses were added, last change of eta)."""
        lit, m, n2, dev = db.lits, db.m, 2 * db.n, db.device
        cl = torch.repeat_interleave(torch.arange(m, device=dev), db.width, output_size=db.nnz)
        if eta is None:
            eta = self.init(db)
        elif eta.shape[0] < db.nnz:  # new clauses start from random messages
            eta = torch.cat([eta, self.init(db, eta.shape[0])[eta.shape[0]:]])
        rho, damp = torch.sigmoid(self.rho), torch.sigmoid(self.damp)
        learned = (torch.arange(m, device=dev) >= db.num_original).long()
        beta = torch.exp(self.beta[learned] + self.wbeta * torch.log(db.width.float() / 3)[:, None])[cl]
        delta = torch.zeros((), device=dev)
        for _ in range(self.iters if iters is None else iters):
            l1 = torch.log1p(-eta.clamp(max=1 - 1e-6))
            S = torch.zeros((n2, self.k), device=dev).index_add_(0, lit, l1)
            ps, po = torch.exp(S[lit] - l1), torch.exp(S[lit ^ 1])
            pu = (1 - rho * po) * ps
            lq = torch.log(pu.clamp_min(EPS)) - torch.log((pu + (1 - rho * ps) * po + rho * ps * po).clamp_min(EPS))
            C = torch.zeros((m, self.k), device=dev).index_add_(0, cl, lq)
            new = torch.exp(beta * (C[cl] - lq))
            delta = (new - eta).abs().max()
            eta = damp * eta + (1 - damp) * new
        P = torch.exp(torch.zeros((n2, self.k), device=dev).index_add_(0, lit, torch.log1p(-eta.clamp(max=1 - 1e-6))))
        flip = torch.arange(n2, device=dev) ^ 1
        wt, wf, w0 = (1 - rho * P) * P[flip], (1 - rho * P[flip]) * P, rho * P * P[flip]
        z = (wt + wf + w0).clamp_min(EPS)
        return torch.cat([wt / z, wf / z, w0 / z], 1), eta, delta
