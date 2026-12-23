"""Ragged-array primitives. Each one maps to a standard GPU kernel pattern
(load-balanced expansion, segmented reduction), so the CUDA port can swap them 1:1."""
from __future__ import annotations

import torch


def expand(starts: torch.Tensor, lengths: torch.Tensor):
    """Flatten segments [starts[i], starts[i] + lengths[i]).

    Returns (seg, idx): seg[k] is the segment of flat element k, idx[k] its position.
    """
    device = lengths.device
    n = lengths.numel()
    if n == 0:
        e = torch.empty(0, dtype=torch.long, device=device)
        return e, e
    seg = torch.repeat_interleave(torch.arange(n, device=device), lengths)
    offs = torch.cumsum(lengths, 0) - lengths
    idx = starts[seg] + torch.arange(seg.numel(), device=device) - offs[seg]
    return seg, idx


def seg_reduce(values: torch.Tensor, seg: torch.Tensor, nseg: int, op: str, init) -> torch.Tensor:
    out = torch.full((nseg,), init, dtype=values.dtype, device=values.device)
    if seg.numel():
        out.scatter_reduce_(0, seg, values, op, include_self=True)
    return out


def seg_max(values, seg, nseg, init=-1):
    return seg_reduce(values, seg, nseg, "amax", init)


def seg_min(values, seg, nseg, init):
    return seg_reduce(values, seg, nseg, "amin", init)


def seg_any(mask: torch.Tensor, seg, nseg) -> torch.Tensor:
    return seg_max(mask.long(), seg, nseg, 0).bool()


def seg_all(mask: torch.Tensor, seg, nseg) -> torch.Tensor:
    return seg_min(mask.long(), seg, nseg, 1).bool()
