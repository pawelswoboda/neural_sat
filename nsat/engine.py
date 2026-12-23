"""Batched CDCL engine: B independent trails over one shared clause DB.

Block decisions: a trail places d decisions at once (all in the same propagation wave);
decision i of the block gets its own *virtual* decision level dl+1+i. An implied literal gets

    level(v) = max(level(u) for u in antecedents of reason(v))

(= highest set bit of the OR of decision dependency masks). Ordering nodes by (level, wave)
is then a topological order of the implication graph, decision L is a UIP of level L, and
standard conflict analysis / backjumping apply unchanged.

Every step below is a ragged expansion, an atomic counter update, a scatter-min/max or a
sorted search -- the operations the CUDA kernels implement. backend="cuda" runs propagation,
conflict analysis, backjumping and clause adding in the fused kernels of nsat/cuda (same
results; the torch code stays the oracle, and analysis with a uip_fn / expand_fn hook still uses
it after a BFS kernel). The default backend comes from $NSAT_BACKEND (else "torch").
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

import torch

from .clausedb import ClauseDB
from .ragged import expand, seg_all, seg_any, seg_max, seg_min

INF_WAVE = (1 << 40) - 1  # wave stamp of the conflict "node"
BIG = 1 << 62


@dataclass
class Analysis:
    trails: torch.Tensor       # [K] trails that were analysed
    unsat: bool                # some conflict was at level 0 -> formula UNSAT
    flat: torch.Tensor         # learned clause literals, asserting literal first per clause
    lengths: torch.Tensor      # [K]
    backjump: torch.Tensor     # [K] backjump level (= assertion level)
    conflict_level: torch.Tensor  # [K]
    expanded_reasons: torch.Tensor  # reasons resolved on (for stats / proof hints), flat
    expanded_seg: torch.Tensor      # [len(expanded_reasons)] -> index in 0..K-1


class BatchedCDCL:
    def __init__(self, db: ClauseDB, B: int, backend: Optional[str] = None,
                 cuda_mode: Optional[int] = None):
        """backend: "torch" (reference, any device) or "cuda" (fused kernels; moves the DB to
        the GPU if needed). cuda_mode: 0 = all waves of a propagate in one cooperative kernel,
        k > 0 = one launch per phase from a host loop that checks for the fixpoint every k waves
        (defaults: $NSAT_BACKEND, $NSAT_CUDA_MODE)."""
        self.backend = backend or os.environ.get("NSAT_BACKEND", "torch")
        assert self.backend in ("torch", "cuda"), self.backend
        if self.backend == "cuda" and db.device.type != "cuda":
            db = db.to("cuda")
        self.cuda_mode = int(os.environ.get("NSAT_CUDA_MODE", 0)) if cuda_mode is None else cuda_mode
        self.db = db
        self.B = B
        n, dev = db.n, db.device
        self.n, self.device = n, dev
        self.assign = torch.full((B, n), -1, dtype=torch.int8, device=dev)  # -1 / 0 / 1
        self.level = torch.full((B, n), -1, dtype=torch.long, device=dev)
        self.reason = torch.full((B, n), -1, dtype=torch.long, device=dev)  # -1: decision
        self.wave = torch.full((B, n), -1, dtype=torch.long, device=dev)
        self.phase = torch.zeros((B, n), dtype=torch.int8, device=dev)      # saved phases
        self.dl = torch.zeros(B, dtype=torch.long, device=dev)              # highest level used
        self.conflict = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.m_cap = max(1024, 2 * db.m)
        self.fcnt = torch.zeros((B, self.m_cap), dtype=torch.int32, device=dev)  # false-literal counts
        self.wave_ctr = 0
        self._claim = torch.full((B * n,), BIG, dtype=torch.long, device=dev)
        self._stamp = torch.zeros((B, n), dtype=torch.long, device=dev)
        self._nid = torch.zeros((B, n), dtype=torch.long, device=dev)
        self._epoch = 0
        # clauses that became unit/falsified in a trail while it was stopped by a conflict;
        # rechecked after the backjump so no implication is lost
        self._pend_b = torch.empty(0, dtype=torch.long, device=dev)
        self._pend_c = torch.empty(0, dtype=torch.long, device=dev)
        self.stats = dict(waves=0, props=0, decisions=0, conflicts=0, learned=0, resolutions=0)
        self._cu = None  # CUDA work buffers, allocated on the first propagate
        self.pend_overflows = 0  # propagates whose pending list overflowed (superset fallback)

    # ------------------------------------------------------------------ helpers
    def _lit_value(self, b, lits):
        """Returns (is_true, is_false) for literals lits in trails b."""
        a = self.assign[b, lits >> 1].long()
        s = lits & 1
        return (a >= 0) & (a == 1 - s), (a >= 0) & (a == s)

    def false_lit(self, b, v):
        """The literal over v that is currently false in trail b (used in learned clauses)."""
        return 2 * v + self.assign[b, v].long()

    def _next_epoch(self):
        self._epoch += 1
        return self._epoch

    def _grow(self, need: int):
        if need <= self.m_cap:
            return
        cap = self.m_cap
        while cap < need:
            cap *= 2
        f = torch.zeros((self.B, cap), dtype=torch.int32, device=self.device)
        f[:, : self.m_cap] = self.fcnt
        self.fcnt, self.m_cap = f, cap

    def _count(self, b, c, delta: int):
        # atomic scatter-add on the flat view (index_put_(accumulate=True) sorts on CUDA)
        self.fcnt.view(-1).index_add_(0, b * self.m_cap + c, torch.full_like(c, delta, dtype=torch.int32))

    def _assign(self, b, lits, reasons, levels):
        v = lits >> 1
        self.assign[b, v] = (1 - (lits & 1)).to(torch.int8)
        self.reason[b, v] = reasons
        self.level[b, v] = levels
        self.wave[b, v] = self.wave_ctr

    # ------------------------------------------------------------------ propagation
    def _check(self, b, c):
        """Classify clauses (b, c) by their counters: returns implications and conflicts."""
        db = self.db
        w = db.width[c]
        f = self.fcnt[b, c].long()
        conf = f >= w
        unit = f == w - 1
        ub, uc = b[unit], c[unit]
        seg, idx = expand(db.start[uc], db.width[uc])
        L = db.lits[idx]
        bb = ub[seg]
        is_true, is_false = self._lit_value(bb, L)
        sat = seg_any(is_true, seg, uc.numel())
        pick = ~is_false & ~is_true & ~sat[seg]
        return (bb[pick], L[pick], uc[seg[pick]]), (b[conf], c[conf])

    def _clause_level(self, b, c):
        """max level over the literals of clauses c in trails b (all assigned)."""
        seg, idx = expand(self.db.start[c], self.db.width[c])
        return seg_max(self.level[b[seg], self.db.lits[idx] >> 1], seg, c.numel(), 0)

    def _record_conflicts(self, cb, cc):
        """Per trail keep the falsified clause with the lowest conflict level."""
        lvl = self._clause_level(cb, cc)
        key = lvl * self.m_cap + cc
        best = torch.full((self.B,), BIG, dtype=torch.long, device=self.device)
        best.scatter_reduce_(0, cb, key, "amin", include_self=True)
        hit = best < BIG
        self.conflict[hit] = best[hit] % self.m_cap
        lose = best[cb] != key
        self._pend_b = torch.cat([self._pend_b, cb[lose]])
        self._pend_c = torch.cat([self._pend_c, cc[lose]])
        self.stats["conflicts"] += int(hit.sum())

    def propagate(self, fb, fl, cand_b=None, cand_c=None):
        """Unit propagation in waves for all trails at once.

        fb, fl: newly true literals whose falsified negations are not yet counted.
        cand_b, cand_c: extra (trail, clause) pairs to re-examine in the first wave.
        Stops a trail at its first conflicting wave (recorded in self.conflict).
        """
        if self.backend == "cuda":
            return self._propagate_cuda(fb, fl, cand_b, cand_c)
        db, n = self.db, self.n
        while True:
            parts_b, parts_c = [], []
            if fb.numel():
                neg = fl ^ 1
                seg, idx = expand(db.occ_start[neg], db.occ_len[neg])
                b, c = fb[seg], db.occ_buf[idx]
                self._count(b, c, 1)
                parts_b.append(b)
                parts_c.append(c)
            if cand_b is not None and cand_b.numel():
                parts_b.append(cand_b)
                parts_c.append(cand_c)
            cand_b = None
            if not parts_b:
                break
            # (b, c) may repeat; checks are idempotent and implications are deduplicated below
            b, c = torch.cat(parts_b), torch.cat(parts_c)
            ok = self.conflict[b] < 0
            b, c = b[ok], c[ok]
            (ib, il, ic), (cb, cc) = self._check(b, c)
            if cb.numel():
                self._record_conflicts(cb, cc)
                stop = self.conflict[ib] >= 0
                self._pend_b = torch.cat([self._pend_b, ib[stop]])
                self._pend_c = torch.cat([self._pend_c, ic[stop]])
                ib, il, ic = ib[~stop], il[~stop], ic[~stop]
            # one reason per (trail, var): smallest clause id wins; a clause implying the
            # opposite literal becomes falsified and is caught as a conflict next wave
            key = ib * n + (il >> 1)
            self._claim.scatter_reduce_(0, key, ic, "amin", include_self=True)
            win = self._claim[key] == ic
            self._claim[key] = BIG
            ar = torch.arange(key.numel(), device=key.device)
            self._claim.scatter_reduce_(0, key[win], ar[win], "amin", include_self=True)
            win &= self._claim[key] == ar  # first occurrence of each (b, var, clause)
            self._claim[key] = BIG
            ib, il, ic = ib[win], il[win], ic[win]
            if ib.numel() == 0:
                break
            seg, idx = expand(db.start[ic], db.width[ic])
            L = db.lits[idx]
            lv = self.level[ib[seg], L >> 1]
            lv = torch.where((L >> 1) == (il[seg] >> 1), torch.zeros_like(lv), lv)
            self.wave_ctr += 1
            self._assign(ib, il, ic, seg_max(lv, seg, ib.numel(), 0))
            self.stats["waves"] += 1
            self.stats["props"] += ib.numel()
            fb, fl = ib, il

    # ------------------------------------------------------------------ decisions
    def decide(self, trails, lits):
        """Place a block of decisions. lits: [R, d] literals, -1 = padding; vars must be
        unassigned and distinct per row. Decision i (among valid ones) gets level dl+1+i."""
        valid = lits >= 0
        rank = torch.cumsum(valid.long(), 1)
        b = trails[:, None].expand_as(lits)[valid]
        L = lits[valid]
        lvl = (self.dl[trails][:, None] + rank)[valid]
        assert bool((self.assign[b, L >> 1] < 0).all()), "decision on an assigned variable"
        self.wave_ctr += 1
        self._assign(b, L, torch.full_like(L, -1), lvl)
        self.dl[trails] += rank[:, -1] if lits.shape[1] else 0
        self.stats["decisions"] += L.numel()
        return b, L

    # ------------------------------------------------------------------ backjump
    def backjump(self, trails, targets):
        """Unassign everything above targets[k] in trails[k]. Returns candidate (b, c) pairs
        that may have become unit: clauses of the unassigned literals whose count is still
        >= w-1. (The others cannot be unit or falsified, and these trails' counts don't change
        before propagate rechecks the candidates, so filtering here loses nothing.)"""
        if self.backend == "cuda":
            return self._backjump_cuda(trails, targets)
        db = self.db
        r, v = (self.level[trails] > targets[:, None]).nonzero(as_tuple=True)
        b = trails[r]
        t = 2 * v + 1 - self.assign[b, v].long()  # true literal
        neg = t ^ 1
        seg, idx = expand(db.occ_start[neg], db.occ_len[neg])
        bb, c = b[seg], db.occ_buf[idx]
        self._count(bb, c, -1)
        seg2, idx2 = expand(db.occ_start[t], db.occ_len[t])
        cb, cc = torch.cat([bb, b[seg2]]), torch.cat([c, db.occ_buf[idx2]])
        near = self.fcnt[cb, cc] >= db.width[cc] - 1
        cb, cc = cb[near], cc[near]
        self.phase[b, v] = self.assign[b, v]
        self.assign[b, v] = -1
        self.level[b, v] = -1
        self.reason[b, v] = -1
        self.wave[b, v] = -1
        self.dl[trails] = targets
        return cb, cc

    def take_pending(self):
        pb, pc = self._pend_b, self._pend_c
        self._pend_b = self._pend_b[:0]
        self._pend_c = self._pend_c[:0]
        return pb, pc

    # ------------------------------------------------------------------ learned clauses
    def add_clauses(self, flat, lengths, owners):
        """Add learned clauses to the shared DB; initialise counters for all trails.
        Returns (ids, cand_b, cand_c)."""
        db = self.db
        if self.backend == "cuda":
            return self._add_clauses_cuda(flat, lengths, owners)
        nnz0 = db.nnz
        ids, new = db.add(flat, lengths)
        self._grow(db.m)
        cb, cc = [owners], [ids]
        if new.numel():
            self.stats["learned"] += new.numel()
            L = db.lits[nnz0:]  # the new clauses are the tail of the literal array
            seg = torch.repeat_interleave(torch.arange(new.numel(), device=self.device), db.width[new],
                                          output_size=L.numel())
            a = self.assign[:, L >> 1].long()                       # [B, total]
            fal = ((a >= 0) & (a == (L & 1))).long()
            cnt = torch.zeros((self.B, new.numel()), dtype=torch.long, device=self.device)
            cnt.index_add_(1, seg, fal)
            self.fcnt[:, new] = cnt.to(torch.int32)
            near = cnt >= (db.width[new] - 1)[None]
            r, k = near.nonzero(as_tuple=True)
            cb.append(r)
            cc.append(new[k])
        return ids, torch.cat(cb), torch.cat(cc)

    # ------------------------------------------------------------------ conflict analysis
    def analyze(
        self,
        trails: torch.Tensor,
        uip_fn: Optional[Callable] = None,
        expand_fn: Optional[Callable] = None,
        minimize: bool = True,
        max_expand_rounds: int = 32,
    ) -> Analysis:
        """Batched conflict analysis for the conflicts of `trails`.

        1. backward BFS over the conflict level -> involved level-L nodes
        2. all UIPs at once by an interval-count scan
        3. cut: chosen UIP (default 1UIP) + lower-level antecedents, optionally expanded
           further by expand_fn (the neural cut policy)
        4. local minimisation (MiniSat 'basic'), output clauses + backjump levels
        """
        db, n, dev = self.db, self.n, self.device
        K = trails.numel()
        if self.backend == "cuda" and uip_fn is None and expand_fn is None and K:
            return self._analyze_cuda(trails, minimize)
        cc = self.conflict[trails]
        seg, idx = expand(db.start[cc], db.width[cc])
        v0 = db.lits[idx] >> 1
        lv0 = self.level[trails[seg], v0]
        Lc = seg_max(lv0, seg, K, 0)
        if bool((Lc == 0).any()):
            e = torch.empty(0, dtype=torch.long, device=dev)
            return Analysis(trails, True, e, e, e, Lc, e, e)

        ep = self._next_epoch()
        # --- 1. level-L closure; record edges (antecedent u -> successor wave s)
        isL = lv0 == Lc[seg]
        low = (lv0 < Lc[seg]) & (lv0 > 0)
        lo_i, lo_v, lo_s = [seg[low]], [v0[low]], [torch.full_like(v0[low], INF_WAVE)]
        fi, fv = seg[isL], v0[isL]
        e_i, e_v, e_s = [fi], [fv], [torch.full_like(fv, INF_WAVE)]
        node_i, node_v = [fi], [fv]
        nn_ = fi.numel()
        self._stamp[trails[fi], fv] = ep
        self._nid[trails[fi], fv] = torch.arange(nn_, device=dev)
        exp_r, exp_i, exp_w = [], [], []
        if self.backend == "cuda":  # the whole loop below in one kernel
            node_i, node_v, exp_r, exp_i, exp_w = self._bfs_cuda(trails, fi, fv, Lc, ep, (e_i, e_v, e_s),
                                                                 (lo_i, lo_v, lo_s))
            nn_ = node_i.numel()
            self._nid[trails[node_i], node_v] = torch.arange(nn_, device=dev)
            fi = fi[:0]
        while fi.numel():
            fb = trails[fi]
            r = self.reason[fb, fv]
            has = r >= 0
            fi, fv, fb, r = fi[has], fv[has], fb[has], r[has]
            sw = self.wave[fb, fv]
            exp_r.append(r)
            exp_i.append(fi)
            exp_w.append(sw)
            sg, ix = expand(db.start[r], db.width[r])
            u = db.lits[ix] >> 1
            i, b, s = fi[sg], fb[sg], sw[sg]
            notself = u != fv[sg]
            lu = self.level[b, u]
            mL = (lu == Lc[i]) & notself
            e_i.append(i[mL]); e_v.append(u[mL]); e_s.append(s[mL])
            ml = (lu < Lc[i]) & (lu > 0) & notself
            lo_i.append(i[ml]); lo_v.append(u[ml]); lo_s.append(s[ml])
            new = mL & (self._stamp[b, u] != ep)
            key = torch.unique(i[new] * n + u[new])
            fi, fv = key // n, key % n
            self._stamp[trails[fi], fv] = ep
            self._nid[trails[fi], fv] = torch.arange(nn_, nn_ + fi.numel(), device=dev)
            nn_ += fi.numel()
            node_i.append(fi)
            node_v.append(fv)
        if isinstance(node_i, list):
            node_i, node_v = torch.cat(node_i), torch.cat(node_v)
        node_w = self.wave[trails[node_i], node_v]
        e_i, e_v, e_s = torch.cat(e_i), torch.cat(e_v), torch.cat(e_s)
        last = seg_max(e_s, self._nid[trails[e_i], e_v], nn_, -1)

        # --- 2. UIPs: #nodes open at wave p = #starts<=p - #ends<=p ; UIP iff == 1
        STRIDE = 1 << 41
        gs = node_i * STRIDE + node_w
        ge = node_i * STRIDE + last
        S, _ = torch.sort(gs)
        E, _ = torch.sort(ge)
        cnt = torch.searchsorted(S, gs, right=True) - torch.searchsorted(E, gs, right=True)
        is_uip = cnt == 1
        if uip_fn is None:
            best = seg_max(torch.where(is_uip, node_w, torch.full_like(node_w, -1)), node_i, K, -1)
            chosen = torch.zeros(K, dtype=torch.long, device=dev)
            sel = is_uip & (node_w == best[node_i])
            chosen[node_i[sel]] = sel.nonzero(as_tuple=True)[0]
        else:
            chosen = uip_fn(self, trails, node_i, node_v, node_w, is_uip)
        u_star, p_star = node_v[chosen], node_w[chosen]

        # expanded level-L nodes = involved nodes after the UIP
        lvlL_exp = node_w > p_star[node_i]
        n_res = int(lvlL_exp.sum())

        # --- 3. lower-level part of the cut
        lo_i, lo_v, lo_s = torch.cat(lo_i), torch.cat(lo_v), torch.cat(lo_s)
        keep = lo_s > p_star[lo_i]
        key = torch.unique(lo_i[keep] * n + lo_v[keep])
        ci, cv = key // n, key % n
        exp_r, exp_i, exp_w = torch.cat(exp_r), torch.cat(exp_i), torch.cat(exp_w)
        # keep only reasons of level-L nodes that were actually resolved on (after the UIP)
        exp_keep = exp_w > p_star[exp_i]
        exp_r, exp_i = exp_r[exp_keep], exp_i[exp_keep]

        if expand_fn is not None:
            ci, cv, xr, xi = self._expand_lower(trails, ci, cv, expand_fn, max_expand_rounds)
            exp_r, exp_i = torch.cat([exp_r, xr]), torch.cat([exp_i, xi])
            n_res += xr.numel()

        # --- 4. minimisation: drop u if all antecedents of reason(u) are in the clause
        if minimize and ci.numel():
            ep2 = self._next_epoch()
            cb = trails[ci]
            self._stamp[cb, cv] = ep2
            r = self.reason[cb, cv]
            has = r >= 0
            hi = has.nonzero(as_tuple=True)[0]
            sg, ix = expand(db.start[r[hi]], db.width[r[hi]])
            u = db.lits[ix] >> 1
            bb = cb[hi][sg]
            ok = (u == cv[hi][sg]) | (self._stamp[bb, u] == ep2) | (self.level[bb, u] == 0)
            rem = torch.zeros_like(has)
            rem[hi] = seg_all(ok, sg, hi.numel())
            exp_r, exp_i = torch.cat([exp_r, r[rem]]), torch.cat([exp_i, ci[rem]])
            n_res += int(rem.sum())
            ci, cv = ci[~rem], cv[~rem]

        # --- output: asserting literal first
        K_ar = torch.arange(K, device=dev)
        out_i = torch.cat([K_ar, ci])
        out_l = torch.cat([self.false_lit(trails, u_star), self.false_lit(trails[ci], cv)])
        order = torch.argsort(out_i, stable=True)
        lengths = torch.bincount(ci, minlength=K) + 1
        bj = seg_max(self.level[trails[ci], cv], ci, K, 0)
        self.stats["resolutions"] += n_res
        return Analysis(trails, False, out_l[order], lengths, bj, Lc, exp_r, exp_i)

    def _expand_lower(self, trails, ci, cv, expand_fn, max_rounds):
        """Neural cut below the conflict level: expand_fn decides per clause node whether to
        resolve it away (replace it by the antecedents of its reason). Keeps assertiveness."""
        db, n, dev = self.db, self.n, self.device
        xr, xi = [], []
        frontier = torch.ones_like(ci, dtype=torch.bool)
        for _ in range(max_rounds):
            b = trails[ci]
            r = self.reason[b, cv]
            want = frontier & (r >= 0) & expand_fn(self, trails, ci, cv).to(dev)
            if not bool(want.any()):
                break
            wi, wv, wr = ci[want], cv[want], r[want]
            xr.append(wr)
            xi.append(wi)
            sg, ix = expand(db.start[wr], db.width[wr])
            u = db.lits[ix] >> 1
            i = wi[sg]
            ok = (u != wv[sg]) & (self.level[trails[i], u] > 0)
            old = ci * n + cv
            keep_old = old[~want]
            added = torch.unique(i[ok] * n + u[ok])
            is_new = ~torch.isin(added, keep_old)
            allk = torch.cat([keep_old, added])
            frontier = torch.cat([torch.zeros_like(keep_old, dtype=torch.bool), is_new])
            allk, inv = torch.unique(allk, return_inverse=True)
            fr = torch.zeros_like(allk)
            fr.scatter_reduce_(0, inv, frontier.long(), "amax")
            ci, cv, frontier = allk // n, allk % n, fr.bool()
        e = torch.empty(0, dtype=torch.long, device=dev)
        return ci, cv, (torch.cat(xr) if xr else e), (torch.cat(xi) if xi else e)

    # ------------------------------------------------------------------ CUDA backend
    def _cu_bufs(self):
        """Work buffers shared by the propagation and backjump kernels."""
        if self._cu is None:
            from . import cuda as C
            B, n, dev = self.B, self.n, self.device
            G = C.ext().coop_grid() if self.cuda_mode == 0 else 4 * torch.cuda.get_device_properties(dev).multi_processor_count
            i32 = dict(dtype=torch.int32, device=dev)
            self._cu = dict(fr0=torch.empty(B * n, **i32), fr1=torch.empty(B * n, **i32),
                            off=torch.empty(B * n, dtype=torch.long, device=dev),
                            bsum=torch.empty(1 << 16, dtype=torch.long, device=dev),  # >= blocks of any kernel
                            pend=torch.empty(2 * max(1 << 16, 4 * B), dtype=torch.long, device=dev),
                            best=torch.full((B,), BIG, dtype=torch.long, device=dev), grid=G)
        return self._cu

    def _propagate_cuda(self, fb, fl, cand_b, cand_c):
        """propagate() with the fused wave kernels (nsat/cuda/kernels.cu). Same final state as the
        reference; the pending list holds the same (trail, clause) multiset in another order."""
        from . import cuda as C
        ext, db, B, n, dev = C.ext(), self.db, self.B, self.n, self.device
        assert B * 2 * n < 2 ** 31 and db.m < 2 ** 30, "frontier keys / packed claims overflow"
        w = self._cu_bufs()
        e = torch.empty(0, dtype=torch.long, device=dev)
        if cand_b is None or cand_b.numel() == 0:
            cand_b, cand_c = e, e
        F = fb.numel()
        w["fr0"][:F] = fb * (2 * n) + fl
        ctr = torch.zeros(C.C_NUM, dtype=torch.long)
        ctr[C.C_F], ctr[C.C_NCAND], ctr[C.C_WAVE] = F, cand_b.numel(), self.wave_ctr
        ctr = ctr.to(dev)
        before = self.conflict.clone()
        ext.propagate([db.lits, db.start, db.width, db.occ_buf, db.occ_start, db.occ_len],
                      [self.assign, self.level, self.reason, self.wave, self.conflict, self._claim,
                       w["best"], self.fcnt],
                      [w["fr0"], w["fr1"], w["off"], w["bsum"], w["pend"], ctr],
                      cand_b.contiguous(), cand_c.contiguous(), n, self.m_cap, self.cuda_mode, w["grid"])
        c = ctr.tolist()
        self.wave_ctr = c[C.C_WAVE]
        self.stats["waves"] += c[C.C_WAVES]
        self.stats["props"] += c[C.C_PROPS]
        self.stats["conflicts"] += c[C.C_CONFL]
        P = c[C.C_PEND]
        if P <= w["pend"].numel() // 2:
            pend = w["pend"][: 2 * P].view(P, 2)
            pb, pc = pend[:, 0].clone(), pend[:, 1].clone()
        else:
            # overflow: recheck every clause at count >= w-1 in the trails stopped by this call
            # (a superset of the reference's pending pairs; only adds sound implications)
            self.pend_overflows += 1
            w["pend"] = torch.empty(4 * P, dtype=torch.long, device=dev)
            t = ((before < 0) & (self.conflict >= 0)).nonzero(as_tuple=True)[0]
            r, pc = (self.fcnt[t, : db.m] >= (db.width - 1)[None]).nonzero(as_tuple=True)
            pb = t[r]
        self._pend_b = torch.cat([self._pend_b, pb])
        self._pend_c = torch.cat([self._pend_c, pc])

    def _bfs_cuda(self, trails, fi, fv, Lc, ep, edges, lows):
        """Step 1 of analyze() (level-L closure) in one kernel. Edges and lower-level antecedents
        come back unordered (their consumers are order-free); nodes are sorted back into the
        reference order -- BFS depth, then conflict-clause order at depth 0 and (i, var) below --
        and the expanded reasons are the nodes with a reason, in that order."""
        from . import cuda as C
        db, dev, n, K = self.db, self.device, self.n, trails.numel()
        F0 = fi.numel()
        z = getattr(self, "_bfs_buf", None)
        if z is None or z[0].numel() < 2 * F0:
            cap = max(4096, 4 * F0)
            z = [torch.empty(c, dtype=torch.long, device=dev) for c in [cap] * 3 + [4 * cap] * 6]
        while True:
            z[0][:F0], z[1][:F0], z[2][:F0] = fi, fv, 0
            ctr = torch.tensor([0, F0, F0, 0, 0, 0, 0], device=dev)
            C.ext().bfs([db.lits, db.start, db.width], [trails, Lc, self.level, self.reason, self.wave, self._stamp],
                        z + [ctr], ep, n)
            _, _, nn_, ne, nl, ovf, _ = ctr.tolist()
            if not ovf:
                break
            # overflow: grow and redo with a fresh epoch (the kernel only wrote stamps)
            for j, used in ((0, nn_), (3, ne), (6, nl)):
                if used >= z[j].numel():
                    z[j : j + 3] = [torch.empty(4 * z[j].numel(), dtype=torch.long, device=dev) for _ in range(3)]
            ep = self._next_epoch()
            self._stamp[trails[fi], fv] = ep
        self._bfs_buf = z
        for lst, t in zip(edges, z[3:6]):
            lst.append(t[:ne])
        for lst, t in zip(lows, z[6:9]):
            lst.append(t[:nl])
        ni, nv, nd = z[0][:nn_], z[1][:nn_], z[2][:nn_]
        pos = torch.arange(nn_, device=dev)
        o = torch.argsort(nd * (K * n + F0) + torch.where(nd == 0, pos, ni * n + nv))
        ni, nv = ni[o], nv[o]
        b = trails[ni]
        r = self.reason[b, nv]
        has = r >= 0
        return ni, nv, [r[has]], [ni[has]], [self.wave[b, nv][has]]

    def _backjump_cuda(self, trails, targets):
        """backjump() in one cooperative kernel (dense scan of the trails, counter decrements,
        candidate selection). The candidates are the reference's as a multiset."""
        from . import cuda as C
        db, dev, w = self.db, self.device, self._cu_bufs()
        e = torch.empty(0, dtype=torch.long, device=dev)
        if trails.numel() == 0:
            return e, e
        assert self.B * 2 * self.n < 2 ** 31, "frontier keys overflow"
        out = getattr(self, "_bj_buf", None)
        if out is None:
            out = [torch.empty(1 << 16, dtype=torch.long, device=dev) for _ in range(2)]
        ctr = torch.zeros(C.J_NUM, dtype=torch.long, device=dev)
        sel = 0
        while True:
            C.ext().backjump([db.occ_buf, db.occ_start, db.occ_len, db.width],
                             [self.assign, self.phase, self.level, self.reason, self.wave, self.dl, self.fcnt],
                             [w["fr0"], w["off"], w["bsum"]] + out + [ctr],
                             trails.contiguous(), targets.contiguous(), self.n, self.m_cap, sel)
            k = int(ctr[C.J_NC])
            if k <= out[0].numel():
                break
            out = [torch.empty(2 * k, dtype=torch.long, device=dev) for _ in range(2)]  # selection only again
            ctr[C.J_NC] = 0
            sel = 1
        self._bj_buf = out
        return out[0][:k].clone(), out[1][:k].clone()

    def _add_clauses_cuda(self, flat, lengths, owners):
        """add_clauses() with the kernels: deduplicating append (ClauseDB.add_cuda), then the
        counters of the new clauses in all trails and the candidates in one launch."""
        from . import cuda as C
        db, dev = self.db, self.device
        e = torch.empty(0, dtype=torch.long, device=dev)
        if lengths.numel() == 0:
            return e, e, e
        m0 = db.m
        ids, new = db.add_cuda(flat, lengths)
        self._grow(db.m)
        self.stats["learned"] += db.m - m0
        out = getattr(self, "_ac_buf", None)
        if out is None:
            out = [torch.empty(1 << 16, dtype=torch.long, device=dev) for _ in range(2)]
        while True:  # the kernel is idempotent: rerun with larger buffers on overflow
            cnt = torch.zeros(1, dtype=torch.long, device=dev)
            C.ext().init_counts([db._lits, db._start, db._width], self.assign, self.fcnt, owners.contiguous(), ids,
                                self.n, self.m_cap, m0, db.m, out + [cnt])
            k = int(cnt)
            if k <= out[0].numel():
                break
            out = [torch.empty(2 * k, dtype=torch.long, device=dev) for _ in range(2)]
        self._ac_buf = out
        return ids, out[0][:k].clone(), out[1][:k].clone()

    def _analyze_cuda(self, trails, minimize):
        """analyze() without hooks in one cooperative kernel (first UIP, minimisation, clauses).
        Same Analysis as the reference, except that the expanded reasons come in arbitrary order."""
        from . import cuda as C
        db, dev, n, K = self.db, self.device, self.n, trails.numel()
        trails = trails.contiguous()
        cap = getattr(self, "_an_cap", None) or [max(4096, 8 * K)] * 4  # open nodes, cut, reasons, literals
        buf = getattr(self, "_an_buf", None)
        e = torch.empty(0, dtype=torch.long, device=dev)
        while True:
            if buf is None or [t.numel() for t in buf] != [cap[0], cap[0], cap[1], cap[2], cap[2], cap[3]]:
                buf = [torch.empty(c, dtype=torch.long, device=dev) for c in (cap[0], cap[0], cap[1], cap[2], cap[2], cap[3])]
            ep = self._next_epoch()
            self._next_epoch()  # the kernel stamps open nodes with ep and clause literals with ep + 1
            pc = torch.empty(C.P_NUM * K, dtype=torch.long, device=dev)
            ctr = torch.zeros(C.A_NUM, dtype=torch.long, device=dev)
            C.ext().analyze([db.lits, db.start, db.width],
                            [trails, self.conflict, self.level, self.reason, self.wave, self.assign, self._stamp],
                            buf + [pc, ctr], ep, n, int(minimize))
            c = ctr.tolist()
            Lc = pc[C.P_LC * K : (C.P_LC + 1) * K]
            if c[C.A_UNSAT]:
                return Analysis(trails, True, e, e, e, Lc, e, e)
            if not c[C.A_OVF]:
                break
            cap = [4 * x for x in cap]
        self._an_cap, self._an_buf = cap, buf
        self.stats["resolutions"] += c[C.A_NRES]
        nl, ne = c[C.A_NLIT], c[C.A_NEXP]
        return Analysis(trails, False, buf[5][:nl].clone(), pc[C.P_LEN * K : (C.P_LEN + 1) * K],
                        pc[C.P_BJ * K : (C.P_BJ + 1) * K], Lc, buf[3][:ne].clone(), buf[4][:ne].clone())
