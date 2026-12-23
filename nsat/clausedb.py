"""Clause database shared by all trails: flat literal array + literal->clause occurrence lists.

Everything lives on the device and grows in place (no host dict, no global argsort per round):
  * literals / widths / starts are capacity buffers (doubled when full);
  * occurrence lists are per-literal slices [occ_start[l], occ_start[l] + occ_len[l]) of
    occ_buf with slack; a batch of new clauses is scattered into the slack, and only when some
    list overflows the whole layout is rebuilt with doubled capacities (amortised O(1));
  * deduplication: literals are sorted per clause, hashed, looked up by searchsorted in a sorted
    hash index of the DB and sort-uniqued within the batch; every hash hit is verified literal
    by literal, so a collision only costs a duplicate clause, never a wrong id.
add_cuda does the same in two kernel launches (nsat/cuda/kernels.cu) with an open-addressing hash
table instead of the sorted index; each index is brought up to date lazily, so the two can be mixed.
"""
from __future__ import annotations

from typing import List

import torch

from .ragged import expand, seg_all

# odd 64-bit constants (as signed int64; torch integer arithmetic wraps)
_K1, _K2, _K3 = -7046029254386353131, -4658895280553007687, -7723592293110705685


def _mix(x: torch.Tensor) -> torch.Tensor:
    x = (x ^ (x >> 31)) * _K2
    x = (x ^ (x >> 29)) * _K3
    return x ^ (x >> 32)


class ClauseDB:
    def __init__(self, n_vars: int, clauses: List[List[int]], device="cpu"):
        self.n = n_vars
        self.device = dev = torch.device(device)
        e = torch.empty(0, dtype=torch.long, device=dev)
        self._lits, self._width, self._start = e, e, e
        self.nnz, self._m = 0, 0
        self._hkey, self._hid = e, e  # sorted clause hashes and their clause ids
        self._hk_m = 0                # number of clauses the sorted index covers
        self._ht, self._ht_m = None, 0  # hash table of add_cuda and the clauses it covers
        self._ocnt = None             # add_cuda: new occurrences per literal (zero between calls)
        self.occ_buf = e
        self.occ_start = torch.zeros(2 * n_vars, dtype=torch.long, device=dev)
        self.occ_len = torch.zeros_like(self.occ_start)
        self.occ_cap = torch.zeros_like(self.occ_start)
        self._csr = None
        self.version = 0  # bumped on every change (lets backends refresh derived buffers)
        flat = [l for c in clauses for l in c]
        self.add(torch.tensor(flat, dtype=torch.long, device=dev),
                 torch.tensor([len(c) for c in clauses], dtype=torch.long, device=dev))
        self.num_original = self.m

    # ------------------------------------------------------------------ views
    @property
    def m(self) -> int:
        return self._m

    @property
    def lits(self) -> torch.Tensor:
        return self._lits[: self.nnz]

    @property
    def width(self) -> torch.Tensor:
        return self._width[: self._m]

    @property
    def start(self) -> torch.Tensor:
        return self._start[: self._m]

    @property
    def occ(self) -> torch.Tensor:
        """Compact CSR (occ, occ_ptr) for consumers that want gap-free lists; built lazily."""
        return self._compact()[0]

    @property
    def occ_ptr(self) -> torch.Tensor:
        return self._compact()[1]

    def _compact(self):
        if self._csr is None or self._csr[2] != self.version:
            _, idx = expand(self.occ_start, self.occ_len)
            ptr = torch.zeros(2 * self.n + 1, dtype=torch.long, device=self.device)
            ptr[1:] = torch.cumsum(self.occ_len, 0)
            self._csr = (self.occ_buf[idx], ptr, self.version)
        return self._csr[0], self._csr[1]

    def to(self, device) -> "ClauseDB":
        """Copy of the DB on another device."""
        out = ClauseDB.__new__(ClauseDB)
        out.__dict__.update({k: (v.to(device) if torch.is_tensor(v) else v) for k, v in self.__dict__.items()})
        out.device, out._csr = torch.device(device), None
        return out

    def clause(self, c: int) -> List[int]:
        s = int(self._start[c])
        return self._lits[s : s + int(self._width[c])].tolist()

    # ------------------------------------------------------------------ growth helpers
    @staticmethod
    def _fit(buf: torch.Tensor, need: int) -> torch.Tensor:
        if need <= buf.numel():
            return buf
        cap = max(16, buf.numel())
        while cap < need:
            cap *= 2
        out = torch.zeros(cap, dtype=buf.dtype, device=buf.device)
        out[: buf.numel()] = buf
        return out

    def _relayout(self, need: torch.Tensor):
        """Rebuild occ_buf with capacity >= 2*need for every literal (all lists grow together, so
        a rebuild is due only when some list has doubled: amortised O(1) per occurrence)."""
        cap = torch.maximum(self.occ_cap, (2 * need).clamp_min(4))
        start = torch.cumsum(cap, 0) - cap
        seg, idx = expand(self.occ_start, self.occ_len)
        buf = torch.empty(int(cap.sum()), dtype=torch.long, device=self.device)
        buf[start[seg] + idx - self.occ_start[seg]] = self.occ_buf[idx]
        self.occ_buf, self.occ_start, self.occ_cap = buf, start, cap

    def _append_occ(self, L: torch.Tensor, C: torch.Tensor, cnt: torch.Tensor, overflow: bool):
        """Scatter new occurrences (literal L in clause C; cnt = per-literal counts) into the slack."""
        need = self.occ_len + cnt
        if overflow:
            self._relayout(need)
        order = torch.argsort(L, stable=True)  # only the new occurrences are sorted
        L, C = L[order], C[order]
        rank = torch.arange(L.numel(), device=self.device) - (torch.cumsum(cnt, 0) - cnt)[L]
        self.occ_buf[self.occ_start[L] + self.occ_len[L] + rank] = C
        self.occ_len = need

    # ------------------------------------------------------------------ dedup + add
    def _hash(self, L, seg, pos, k):
        h = torch.zeros(k, dtype=torch.long, device=self.device)
        h.index_add_(0, seg, _mix(L * _K1 + pos * _K2 + 1))
        return _mix(h)

    def add(self, flat: torch.Tensor, lengths: torch.Tensor):
        """Append clauses (deduplicated against the DB and each other), all on device with a
        single host sync (for the sizes of the new data).

        Returns (ids, new_ids): ids[k] is the clause id of input clause k (existing or new);
        new clauses get consecutive ids in order of first occurrence.
        """
        dev, n2, m = self.device, 2 * self.n, self._m
        k, tot = lengths.numel(), flat.numel()
        if k == 0:
            e = torch.empty(0, dtype=torch.long, device=dev)
            return e, e
        if self._hk_m != m:  # clauses were added by add_cuda: rebuild the sorted index
            sg = torch.repeat_interleave(torch.arange(m, device=dev), self.width, output_size=self.nnz)
            hk = self._hash(self.lits, sg, torch.arange(self.nnz, device=dev) - self.start[sg], m)
            self._hkey, self._hid = torch.sort(hk)
        ar = torch.arange(k, device=dev)
        seg = torch.repeat_interleave(ar, lengths, output_size=tot)
        offs = torch.cumsum(lengths, 0) - lengths
        pos = torch.arange(tot, device=dev) - offs[seg]
        L = torch.sort(seg * n2 + flat)[0] - seg * n2  # literals sorted within each clause
        h = self._hash(L, seg, pos, k)

        # 1. lookup in the DB: searchsorted in the sorted hash index, then verify the literals
        eid = torch.full((k,), -1, dtype=torch.long, device=dev)
        if m:
            p = torch.searchsorted(self._hkey, h).clamp_max(m - 1)
            eid = torch.where(self._hkey[p] == h, self._hid[p], eid)
            e = eid.clamp_min(0)
            we = self._width[e]
            same_w = (eid >= 0) & (we == lengths)
            q = self._start[e][seg] + torch.minimum(pos, (we - 1).clamp_min(0)[seg])
            eid = torch.where(same_w & seg_all(self._lits[q] == L, seg, k), eid, -1)

        # 2. dedup within the batch (sort-unique): representative = first clause with the same
        # hash, verified literal by literal
        hs, o = torch.sort(h, stable=True)
        first = torch.ones(k, dtype=torch.bool, device=dev)
        first[1:] = hs[1:] != hs[:-1]
        grp = torch.cumsum(first.long(), 0) - 1
        rep = torch.empty_like(ar)
        rep[o] = torch.full((k,), k, dtype=torch.long, device=dev).scatter_reduce_(0, grp, o, "amin")[grp]
        q = offs[rep][seg] + torch.minimum(pos, (lengths[rep] - 1)[seg])
        ok = (lengths[rep] == lengths) & seg_all(L[q] == L, seg, k)
        rep = torch.where(ok, rep, ar)  # hash collision -> own representative
        eid = torch.where(eid >= 0, eid, eid[rep])
        is_new = (eid < 0) & (rep == ar)
        new_id = m + torch.cumsum(is_new.long(), 0) - 1
        ids = torch.where(eid >= 0, eid, new_id[rep])

        # 3. append the new clauses; the one host sync: sizes + occurrence-list overflow
        newlit = is_new[seg]
        cnt = torch.zeros(n2, dtype=torch.long, device=dev).index_add_(0, L, newlit.long())
        sizes = torch.stack([is_new.sum(), newlit.sum(), (self.occ_len + cnt > self.occ_cap).any().long()])
        kn, nl, overflow = sizes.tolist()
        if kn:
            # stable compaction without boolean masks (those would sync again)
            ni = torch.argsort((~is_new).int(), stable=True)[:kn]
            Ln = L[torch.argsort((~newlit).int(), stable=True)[:nl]]
            nw = lengths[ni]
            self._lits = self._fit(self._lits, self.nnz + nl)
            self._width = self._fit(self._width, m + kn)
            self._start = self._fit(self._start, m + kn)
            self._lits[self.nnz : self.nnz + nl] = Ln
            self._width[m : m + kn] = nw
            self._start[m : m + kn] = self.nnz + torch.cumsum(nw, 0) - nw
            cids = torch.arange(m, m + kn, device=dev)
            self._append_occ(Ln, torch.repeat_interleave(cids, nw, output_size=nl), cnt, bool(overflow))
            # merge the new hashes into the sorted index without re-sorting it
            hn, o = torch.sort(h[ni])
            hid = cids[o]
            pn = torch.searchsorted(self._hkey, hn) + torch.arange(kn, device=dev)
            po = torch.arange(m, device=dev) + torch.searchsorted(hn, self._hkey, right=True)
            key = torch.empty(m + kn, dtype=torch.long, device=dev)
            idv = torch.empty_like(key)
            key[pn], idv[pn] = hn, hid
            key[po], idv[po] = self._hkey, self._hid
            self._hkey, self._hid = key, idv
            self.nnz += nl
            self._m += kn
            self.version += 1
        self._hk_m = self._m
        return ids, torch.arange(m, self._m, device=dev)

    def add_cuda(self, flat: torch.Tensor, lengths: torch.Tensor):
        """add() with the kernels of nsat/cuda: same ids, same literal / width / start arrays;
        the new occurrences of a literal are appended in arbitrary order."""
        from . import cuda as C
        ext, dev, m = C.ext(), self.device, self._m
        k, tot = lengths.numel(), flat.numel()
        e = torch.empty(0, dtype=torch.long, device=dev)
        if k == 0:
            return e, e
        # capacity for the worst case (every clause new), so the kernels never reallocate
        self._lits = self._fit(self._lits, self.nnz + tot)
        self._width = self._fit(self._width, m + k)
        self._start = self._fit(self._start, m + k)
        if self._ht is None or self._ht.numel() < 2 * (m + k):
            self._ht = torch.zeros(max(1024, 1 << (4 * (m + k) - 1).bit_length()), dtype=torch.long, device=dev)
            self._ht_m = 0
        ext.ht_build(self._lits, self._start, self._width, self._ht, self._ht_m, m)
        if self._ocnt is None:
            self._ocnt = torch.zeros(2 * self.n, dtype=torch.long, device=dev)
        ctr = torch.zeros(C.D_NUM, dtype=torch.long, device=dev)
        work = [torch.empty(s, dtype=torch.long, device=dev) for s in (k, tot, k, k, k, k, k)] + [ctr]
        inp = [flat.contiguous(), lengths.contiguous()]

        def dbl():
            return [self._lits, self._start, self._width, self.occ_buf, self.occ_start, self.occ_len, self.occ_cap,
                    self._ocnt, self._ht]

        ext.add_prepare(inp, work, dbl(), m, self.nnz)
        kn, nl, relay = ctr.tolist()
        if kn:
            if relay:
                self._relayout(self.occ_len + self._ocnt)
            ext.add_commit(inp, work, dbl(), m, self.nnz)
            self.nnz += nl
            self._m += kn
            self.version += 1
        self._ht_m = self._m
        return work[5], torch.arange(m, self._m, device=dev)
