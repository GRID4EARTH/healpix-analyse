"""Compute backends of the graph layers of :mod:`healpix_analyse.graph`.

The graph
---------
The neighbourhood of a cell is the cell itself and its immediate NESTED
neighbours (8, or 7 at the 8 cells that touch a vertex of the base
pixels), as returned by ``healpix_geo.nested.neighbours``: no stencil, no
interpolation.  On a regional domain the neighbours outside the domain are
dropped.  The relation is symmetrised (an edge ``p - q`` exists when ``q`` is
a neighbour of ``p`` or ``p`` a neighbour of ``q``), duplicates and
self-references are removed, and the result is packed into dense ``[N, 9]``
tables:

``idx``    ``idx[p, 0] = p`` (self loop), then the neighbours of ``p`` in the
           ``healpix_geo`` direction order; a missing slot points to ``p``.
``valid``  False on the missing slots.  Since a valid neighbour is never the
           cell itself, ``valid[p, k] = (k == 0) | (idx[p, k] != p)``: the
           kernels derive it from ``idx`` and read no mask.
``rev``    ``rev[p, k]`` is the slot of ``p`` in the row of ``idx[p, k]``.
           The graph is symmetric, so the cells that read ``q`` are exactly
           the neighbours of ``q``: every backward is a gather over the same
           9 slots, with no atomics and no transposed map.

GCN aggregation (:class:`~healpix_analyse.graph.HealPixGCN`)
-----------------------------------------------------------
``(A_hat x)[p] = sum_k w[p, k] x[idx[p, k]]`` with
``w[p, k] = 1 / sqrt(d_p d_q)`` (``d`` = 1 + the number of neighbours on the
domain graph) and 0 on the missing slots.  ``A_hat`` is symmetric, so the
backward is the same operator applied to the output gradient (and a double
backward works).

``"triton"`` (CUDA, float32 / float16 / bfloat16, fp32 accumulation)
    One program per (block of cells, block of ``B*C`` rows): the 9 gathers
    and the weighted sum in registers.
``"torch"``
    On CPU (float32 / float64): ``A_hat`` as a sparse CSR matrix and one
    ``torch.sparse.mm`` (multithreaded); other dtypes run in float32.
    On other devices: 9 weighted ``index_select``.

GAT aggregation (:class:`~healpix_analyse.graph.HealPixGAT`)
-----------------------------------------------------------
With ``wh [B, N, H, D]`` (the projected features), the attention scores
``s_src = a_src . wh`` and ``s_dst = a_dst . wh`` (``[B, N, H]``, float32) and
an optional logit bias ``eb [N, 9, H]`` (the oriented variant)::

    z[p, k]  = s_src[idx[p, k]] + s_dst[p] + eb[p, k]
    e[p, k]  = LeakyReLU(z[p, k])                    (-inf on a missing slot)
    out[p]   = sum_k softmax_k(e[p])_k wh[idx[p, k]]

Neither backend materialises a per-edge feature tensor (``[B, N, 9, H, D]``).

``"triton"`` (CUDA, float32 / float16 / bfloat16, fp32 accumulation)
    Forward: one program per (block of cells, batch), all heads at once: the
    9 logits, an online softmax and the weighted sum in registers; it stores
    the output and the log-sum-exp ``[B, N, H]``.
    Backward: one program per (block of cells ``c``, batch) loops over the 9
    slots of ``c`` and handles each edge in both roles: as a target
    (``c <- j``: gradient of ``s_dst[c]``) and as a source (``j <- c``, read
    through ``rev``: gradients of ``s_src[c]`` and of ``wh[c]``).  The
    probabilities are recomputed from the log-sum-exp; ``delta = g . out`` is
    a PyTorch reduction.  With a logit bias, its per-batch gradient
    ``[B, N, 9, H]`` (9 scalars per cell and head) is written and summed over
    the batch.
``"torch"`` (CPU, and the reference for float64)
    The attention matrix is block-diagonal over (batch, head): a CSR matrix
    with 9 entries per row, rows ``(b, h, n)``.  Forward: the 9 logits and
    the softmax on ``[B, H, N, 9]`` scalars, then one ``torch.sparse.mm``.
    Backward, hand-written: ``g_p . wh_q`` on the 9 slots by one sampled
    product (``torch.sparse.sampled_addmm``), ``dwh`` by one sparse product
    with the transposed weights (read through ``rev``).  The products run in
    float32 (float64 for float64 data) outside autocast.  Per-edge
    *scalars* (``[B, H, N, 9]``) are materialised, per-edge features are not.

The output of both backends is a ``[B, N, H, D]`` view of a channel-first
``[B, H*D, N]`` tensor, the layout of the layers.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import torch

from healpix_analyse._conv_backend import _HAS_TRITON, BACKENDS, triton_available
from healpix_analyse._topology import nested_neighbours

if _HAS_TRITON:
    import triton
    import triton.language as tl

__all__ = [
    "BACKENDS",
    "triton_available",
    "HealPixGraph",
    "build_graph",
    "edge_list",
    "gcn_aggregate",
    "gat_aggregate",
    "gcn_reference",
    "gat_reference",
]

_TRITON_DTYPES = (torch.float32, torch.float16, torch.bfloat16)
_CSR_DTYPES = (torch.float32, torch.float64)
K9 = 9

# Tests only: TRITON_INTERPRET=1 runs the kernels on CPU tensors with backend="triton".
_INTERPRET_CPU = _HAS_TRITON and os.environ.get("TRITON_INTERPRET") == "1"


# ===========================================================================
# Graph construction
# ===========================================================================


class HealPixGraph:
    """The symmetrised 9-cell HEALPix neighbourhood of a domain (NumPy arrays).

    Attributes
    ----------
    level : int
    cell_ids : ndarray [N] int64
        The domain, in the order of the data.
    idx : ndarray [N, 9] int64
        Positions (in ``cell_ids``) of the cell and its neighbours; a missing
        slot points to the cell.
    valid : ndarray [N, 9] bool
    rev : ndarray [N, 9] int64
        Slot of ``p`` in the row of ``idx[p, k]`` (0 on missing slots).
    degree : ndarray [N] int64
        1 + the number of neighbours on the domain graph.
    """

    def __init__(self, level, cell_ids, idx, valid, rev):
        self.level = int(level)
        self.cell_ids = cell_ids
        self.idx = idx
        self.valid = valid
        self.rev = rev
        self.degree = valid.sum(1).astype(np.int64)

    @property
    def N(self):
        return self.idx.shape[0]

    def gcn_weights(self):
        """``w [N, 9]`` (float64): ``1 / sqrt(d_p d_q)`` on the valid slots, 0 elsewhere."""
        d = self.degree.astype(np.float64)
        w = 1.0 / np.sqrt(d[:, None] * d[self.idx])
        return np.where(self.valid, w, 0.0)

    def edges(self):
        """``(dst, src)`` int64 arrays of the valid slots (self loops included)."""
        p = np.broadcast_to(np.arange(self.N)[:, None], self.idx.shape)
        return p[self.valid].copy(), self.idx[self.valid].copy()


def _domain_ids(level, cell_ids):
    npix = 12 * 4**level
    if cell_ids is None:
        return np.arange(npix, dtype=np.int64)
    ids = np.asarray(cell_ids, dtype=np.int64).ravel()
    if ids.size == 0:
        raise ValueError("cell_ids must not be empty.")
    if np.unique(ids).size != ids.size:
        raise ValueError("cell_ids must contain unique identifiers.")
    if np.any(ids < 0) or np.any(ids >= npix):
        raise ValueError(f"cell_ids contain identifiers outside level={level}.")
    return ids


def build_graph(level: int, cell_ids=None) -> HealPixGraph:
    """The 9-cell neighbourhood graph of a full sphere or a regional domain.

    Parameters
    ----------
    level : int
        HEALPix level (``nside = 2**level``), NESTED indexing.
    cell_ids : array-like of int, optional
        Regional domain, in the order of the data (any order).  ``None``: the
        full sphere in NESTED order.
    """
    if isinstance(level, bool) or int(level) != level or int(level) < 0:
        raise ValueError("level must be an integer >= 0.")
    level = int(level)
    ids = _domain_ids(level, cell_ids)
    N = ids.size
    nb = nested_neighbours(ids, level)  # [N, 8], -1 when missing
    # global ids -> positions in the domain (-1 outside)
    order = np.argsort(ids, kind="stable")
    sid = ids[order]
    flat = nb.ravel()
    loc = np.searchsorted(sid, np.clip(flat, 0, None))
    loc = np.clip(loc, 0, N - 1)
    pos = np.where((flat >= 0) & (sid[loc] == flat), order[loc], -1).reshape(N, 8)

    # directed edges p -> q with the slot of q in the row of p (0..7), plus the
    # reversed edges (slot 8: added by the symmetrisation)
    p0 = np.repeat(np.arange(N, dtype=np.int64), 8)
    q0 = pos.ravel()
    s0 = np.tile(np.arange(8, dtype=np.int64), N)
    keep = (q0 >= 0) & (q0 != p0)
    p0, q0, s0 = p0[keep], q0[keep], s0[keep]
    p = np.concatenate([p0, q0])
    q = np.concatenate([q0, p0])
    s = np.concatenate([s0, np.full_like(s0, 8)])
    key = p * N + q
    o = np.lexsort((s, key))  # by edge, then by slot
    key, s = key[o], s[o]
    first = np.ones(key.size, dtype=bool)
    first[1:] = key[1:] != key[:-1]
    key, s = key[first], s[first]  # unique edges, original slot when there is one
    p, q = key // N, key % N
    o = np.lexsort((s, p))  # rows in the healpix_geo direction order
    p, q = p[o], q[o]
    counts = np.bincount(p, minlength=N)
    if counts.size and counts.max() > 8:
        raise RuntimeError("HEALPix cell with more than 8 neighbours after symmetrisation.")
    start = np.zeros(N + 1, dtype=np.int64)
    start[1:] = np.cumsum(counts)
    col = 1 + np.arange(p.size, dtype=np.int64) - start[p]

    idx = np.repeat(np.arange(N, dtype=np.int64)[:, None], K9, 1)
    valid = np.zeros((N, K9), dtype=bool)
    valid[:, 0] = True
    idx[p, col] = q
    valid[p, col] = True

    # rev: slot of p in the row of q (the edge q -> p exists by symmetry)
    rkey = p * N + q  # sorted by p only; sort for the lookup
    ro = np.argsort(rkey, kind="stable")
    rkey_s, col_s = rkey[ro], col[ro]
    look = np.searchsorted(rkey_s, q * N + p)
    rev = np.zeros((N, K9), dtype=np.int64)
    rev[p, col] = col_s[look]
    return HealPixGraph(level, ids, idx, valid, rev)


def edge_list(level: int, cell_ids=None):
    """``(dst, src, N)``: the symmetrised edge list with self loops, built directly.

    Independent of the ``[N, 9]`` packing (a Python set of edges): the plain
    reference of the tests and of the benchmark.
    """
    ids = _domain_ids(int(level), cell_ids)
    where = {int(c): i for i, c in enumerate(ids)}
    nb = nested_neighbours(ids, int(level))
    edges = set()
    for pi in range(ids.size):
        edges.add((pi, pi))
        for g in nb[pi]:
            qi = where.get(int(g), -1) if g >= 0 else -1
            if qi >= 0 and qi != pi:
                edges.add((pi, qi))
                edges.add((qi, pi))
    e = np.array(sorted(edges), dtype=np.int64)
    return e[:, 0], e[:, 1], ids.size


# ===========================================================================
# Plain PyTorch edge-list references (autograd)
# ===========================================================================


def gcn_reference(x, dst, src, N, weight, bias=None):
    """Kipf GCN on an edge list: ``W (D^-1/2 (A+I) D^-1/2 x) + b``, x [B, C, N]."""
    deg = torch.bincount(dst, minlength=N).to(x.dtype)
    norm = deg.rsqrt()[dst] * deg.rsqrt()[src]
    agg = torch.zeros_like(x).index_add_(2, dst, x[:, :, src] * norm)
    y = torch.matmul(weight.to(x.dtype), agg)
    if bias is not None:
        y = y + bias.to(x.dtype)[:, None]
    return y


def gat_reference(x, dst, src, N, weight, a_src, a_dst, bias=None, slope=0.2, eb=None):
    """GAT on an edge list (PyG-like scatter softmax), x [B, C, N] -> [B, H*D, N].

    ``weight [H, C, D]``, ``a_src, a_dst [H, D]``, ``eb [E, H]`` an optional
    per-edge logit bias.
    """
    B, C, _ = x.shape
    H, _, D = weight.shape
    wh = torch.einsum("bcn,hcd->bnhd", x, weight.to(x.dtype))
    s_src = torch.einsum("bnhd,hd->bnh", wh, a_src.to(x.dtype))
    s_dst = torch.einsum("bnhd,hd->bnh", wh, a_dst.to(x.dtype))
    z = s_src[:, src] + s_dst[:, dst]  # [B, E, H]
    if eb is not None:
        z = z + eb.to(z.dtype)
    e = torch.nn.functional.leaky_relu(z, slope)
    emax = torch.full((B, N, H), float("-inf"), dtype=e.dtype, device=e.device)
    emax = emax.scatter_reduce(1, dst[None, :, None].expand_as(e), e, "amax")
    ex = torch.exp(e - emax[:, dst])
    den = torch.zeros(B, N, H, dtype=e.dtype, device=e.device).index_add_(1, dst, ex)
    alpha = ex / den[:, dst]
    out = torch.zeros_like(wh).index_add_(1, dst, alpha[..., None] * wh[:, src])
    out = out.reshape(B, N, H * D).transpose(1, 2)
    if bias is not None:
        out = out + bias.to(out.dtype)[:, None]
    return out


# ===========================================================================
# Backend selection
# ===========================================================================


def _use_triton(x, backend):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}.")
    if backend == "torch":
        return False
    ok = _HAS_TRITON and (x.is_cuda or _INTERPRET_CPU) and x.dtype in _TRITON_DTYPES
    if backend == "triton" and not ok:
        raise RuntimeError(
            "backend='triton' needs Triton, CUDA tensors and float32, float16 "
            "or bfloat16 data (float64 runs on backend='torch')."
        )
    return ok


# ===========================================================================
# GCN aggregation
# ===========================================================================


class GCNOperator:
    """``A_hat`` on one device: ``idx [N, 9]`` (int32), ``w [N, 9]`` (float64).

    The float32 weights (Triton) and the CSR form (CPU, per dtype) are built on
    first use.
    """

    def __init__(self, idx, w):
        self.idx = idx
        self.w = w
        self._csr = {}
        self._w32 = None

    @property
    def w32(self):
        if self._w32 is None:
            self._w32 = self.w.float().contiguous()
        return self._w32

    @property
    def N(self):
        return self.idx.shape[0]

    def csr(self, dtype):
        if dtype not in self._csr:
            N = self.N
            crow = torch.arange(0, 9 * N + 1, 9, dtype=torch.int64)
            col = self.idx.reshape(-1).to("cpu", torch.int64)
            val = self.w.reshape(-1).to("cpu", dtype)
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
                self._csr[dtype] = torch.sparse_csr_tensor(
                    crow, col, val, size=(N, N), check_invariants=False
                )
        return self._csr[dtype]


def _gcn_torch(x, op):
    B, C, N = x.shape
    if x.device.type == "cpu":
        dt = x.dtype if x.dtype in _CSR_DTYPES else torch.float32
        with torch.autocast("cpu", enabled=False):
            x2 = x.to(dt).permute(2, 0, 1).reshape(N, B * C)
            y = torch.sparse.mm(op.csr(dt), x2)
        return y.view(N, B, C).permute(1, 2, 0).to(x.dtype).contiguous()
    idx = op.idx.long()
    w = op.w.to(x.dtype)
    y = x.index_select(2, idx[:, 0]) * w[:, 0]
    for k in range(1, K9):
        y.addcmul_(x.index_select(2, idx[:, k]), w[:, k])
    return y


def _gcn_apply(x, op, triton_ok):
    if triton_ok:
        return _gcn_triton(x, op)
    return _gcn_torch(x, op)


class GCNAggregateFunction(torch.autograd.Function):
    """``A_hat x`` on the last axis; backward: ``A_hat g`` (``A_hat`` is symmetric)."""

    @staticmethod
    def forward(ctx, x, op, triton_ok):
        ctx.op = op
        ctx.triton_ok = triton_ok
        return _gcn_apply(x, op, triton_ok)

    @staticmethod
    def backward(ctx, g):
        return GCNAggregateFunction.apply(g.contiguous(), ctx.op, ctx.triton_ok), None, None


def gcn_aggregate(x, op: GCNOperator, backend="auto"):
    """``A_hat x`` for ``x [B, C, N]`` (the GCN propagation, symmetric normalisation)."""
    if x.shape[-1] != op.N:
        raise ValueError(f"expected {op.N} cells on the last axis, got {x.shape[-1]}.")
    return GCNAggregateFunction.apply(x.contiguous(), op, _use_triton(x, backend))


# ===========================================================================
# GAT aggregation
# ===========================================================================


def _out_view(B, N, H, D, dtype, device):
    """A [B, N, H, D] view of a channel-first [B, H*D, N] tensor."""
    return torch.empty(B, H, D, N, dtype=dtype, device=device).permute(0, 3, 1, 2)


def _lrelu(z, slope):
    return torch.where(z > 0, z, z * slope)


def _dlrelu(z, slope):
    """Derivative of the LeakyReLU, in the dtype of ``z`` (a scalar ``where`` gives float32)."""
    return (z > 0).to(z.dtype) * (1.0 - slope) + slope


def _acc_dtype(t):
    """Accumulation dtype: float64 for float64 data, float32 otherwise."""
    return torch.float64 if t.dtype == torch.float64 else torch.float32


def _gat_pattern(idx, BH):
    """CSR pattern of the block-diagonal attention matrix, rows ``(b, h, n)``.

    Row ``r*N + n`` (``r = b*H + h``) holds the 9 slots of cell ``n``: columns
    ``r*N + idx[n, k]``.  Cached on the ``idx`` tensor (the buffer of the
    layer), per ``B*H``.
    """
    cache = idx.__dict__.setdefault("_gat_patterns", {})
    if BH not in cache:
        if len(cache) > 8:
            cache.clear()
        N = idx.shape[0]
        r = torch.arange(BH, device=idx.device)[:, None, None]
        col = (r * N + idx.long()[None]).reshape(-1)
        M = BH * N
        crow = torch.arange(0, K9 * M + 1, K9, device=idx.device)
        cache[BH] = (crow, col, M)
    return cache[BH]


def _csr(pattern, values):
    crow, col, M = pattern
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message="Sparse CSR tensor support is in beta")
        return torch.sparse_csr_tensor(
            crow, col, values.reshape(-1), size=(M, M), check_invariants=False
        )


def _cols(t, cols):
    """``t[:, cols]`` for a 2-D ``t`` (``torch.gather``: multithreaded on CPU, unlike
    ``index_select`` along the last axis)."""
    return torch.gather(t, 1, cols.long()[None].expand(t.shape[0], -1))


def _gat_scores(s_src, s_dst, idx, eb, slope):
    """Scores in the head-major layout.

    ``s_src, s_dst [B, H, N]`` and ``eb [H, N, 9]`` (contiguous) ->
    ``z, a [B, H, N, 9]`` (logits before the LeakyReLU; probabilities, 0 on
    the missing slots) and ``lse [B, H, N]``.
    """
    B, H, N = s_src.shape
    z = _cols(s_src.reshape(B * H, N), idx.reshape(-1)).view(B, H, N, K9)
    z = z + s_dst[..., None]
    if eb is not None:
        z = z + eb
    e = _lrelu(z, slope).masked_fill(~_valid(idx), float("-inf"))
    lse = torch.logsumexp(e, dim=-1)
    return z, torch.exp(e - lse[..., None]), lse


def _head_major(s_src, s_dst, eb):
    s_src = s_src.permute(0, 2, 1).contiguous()
    s_dst = s_dst.permute(0, 2, 1).contiguous()
    eb = eb.permute(2, 0, 1).contiguous() if eb is not None else None
    return s_src, s_dst, eb


def _gat_fwd_torch(wh, s_src, s_dst, idx, eb, slope):
    """Softmax over the 9 slots, then one sparse product (rows ``(b, h, n)``)."""
    B, N, H, D = wh.shape
    at = _acc_dtype(wh)
    with torch.autocast(wh.device.type, enabled=False):
        sh, dh, ebh = _head_major(s_src, s_dst, eb)
        _, a, lse = _gat_scores(sh, dh, idx, ebh, slope)
        whh = wh.to(at).permute(0, 2, 1, 3).reshape(B * H * N, D)
        y = torch.sparse.mm(_csr(_gat_pattern(idx, B * H), a), whh)
    out = _out_view(B, N, H, D, wh.dtype, wh.device)
    out.copy_(y.view(B, H, N, D).permute(0, 2, 1, 3))
    return out, lse.permute(0, 2, 1)


def _gat_bwd_torch(g, wh, out, s_src, s_dst, lse, idx, rev, eb, slope, need_eb):
    """Sampled product for ``g . wh_j`` (SDDMM), sparse product with the transposed weights."""
    B, N, H, D = wh.shape
    at = _acc_dtype(wh)
    with torch.autocast(wh.device.type, enabled=False):
        sh, dh, ebh = _head_major(s_src, s_dst, eb)
        z, a, _ = _gat_scores(sh, dh, idx, ebh, slope)
        pat = _gat_pattern(idx, B * H)
        M = B * H * N
        g2 = g.to(at).permute(0, 2, 1, 3).reshape(M, D)
        wh2 = wh.to(at).permute(0, 2, 1, 3).reshape(M, D)
        o2 = out.to(at).permute(0, 2, 1, 3).reshape(M, D)
        delta = (g2 * o2).sum(-1).view(B, H, N)
        dalpha = torch.sparse.sampled_addmm(_csr(pat, torch.zeros_like(a)), g2, wh2.T)
        dalpha = dalpha.values().view(B, H, N, K9)
        dz = a * (dalpha - delta[..., None]) * _dlrelu(z, slope)  # 0 on the missing slots
        ds_dst = dz.sum(-1).permute(0, 2, 1)
        # transposed weights: slot k of the row of c holds the edge j -> c, j = idx[c, k],
        # stored at slot rev[c, k] of the row of j
        lin = (idx.long() * K9 + rev.long()).reshape(-1)
        valid = _valid(idx)
        aT = _cols(a.view(B * H, N * K9), lin).view(B, H, N, K9) * valid
        dzT = _cols(dz.view(B * H, N * K9), lin).view(B, H, N, K9) * valid
        ds_src = dzT.sum(-1).permute(0, 2, 1)
        dwh = torch.sparse.mm(_csr(pat, aT), g2).view(B, H, N, D).permute(0, 2, 1, 3)
        deb = dz.sum(0).permute(1, 2, 0) if need_eb else None
    return dwh.to(wh.dtype), ds_src, ds_dst, deb


def _valid(idx):
    ar = torch.arange(idx.shape[0], device=idx.device)[:, None]
    v = idx != ar
    v[:, 0] = True
    return v


class GATAggregateFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, wh, s_src, s_dst, eb, idx, rev, slope, triton_ok):
        if triton_ok:
            out, lse = _gat_fwd_triton(wh, s_src, s_dst, idx, eb, slope)
        else:
            out, lse = _gat_fwd_torch(wh, s_src, s_dst, idx, eb, slope)
        ctx.save_for_backward(wh, out, s_src, s_dst, lse, eb, idx, rev)
        ctx.slope = slope
        ctx.triton_ok = triton_ok
        return out

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, g):
        wh, out, s_src, s_dst, lse, eb, idx, rev = ctx.saved_tensors
        need_eb = eb is not None and ctx.needs_input_grad[3]
        if ctx.triton_ok:
            dwh, ds_src, ds_dst, deb = _gat_bwd_triton(
                g, wh, out, s_src, s_dst, lse, idx, rev, eb, ctx.slope, need_eb
            )
        else:
            dwh, ds_src, ds_dst, deb = _gat_bwd_torch(
                g, wh, out, s_src, s_dst, lse, idx, rev, eb, ctx.slope, need_eb
            )
        return dwh, ds_src, ds_dst, deb, None, None, None, None


def gat_aggregate(wh, s_src, s_dst, idx, rev, eb=None, negative_slope=0.2, backend="auto"):
    """Attention-weighted sum over the 9-cell neighbourhood.

    Parameters
    ----------
    wh : Tensor [B, N, H, D]
        Projected features (any strides; the last axis need not be contiguous).
    s_src, s_dst : Tensor [B, N, H]
        ``a_src . wh`` and ``a_dst . wh`` (float32; float64 for float64 data).
    idx, rev : Tensor [N, 9] int32
        The tables of :class:`HealPixGraph`.
    eb : Tensor [N, 9, H], optional
        Additive logit bias (cast to the dtype of the scores).

    Returns
    -------
    Tensor [B, N, H, D]
        A view of a channel-first ``[B, H*D, N]`` tensor, dtype of ``wh``.
    """
    at = _acc_dtype(wh)
    s_src = s_src.to(at).contiguous()
    s_dst = s_dst.to(at).contiguous()
    if eb is not None:
        eb = eb.to(at).contiguous()
    return GATAggregateFunction.apply(
        wh,
        s_src,
        s_dst,
        eb,
        idx,
        rev,
        float(negative_slope),
        _use_triton(wh, backend),
    )


# ===========================================================================
# Triton kernels
# ===========================================================================

if _HAS_TRITON:

    @triton.jit
    def _gcn_kernel(
        x_ptr,
        y_ptr,
        idx_ptr,
        w_ptr,
        R,
        N,
        BLOCK_R: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_r = tl.program_id(1)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_r = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        mn = offs_n < N
        mr = offs_r < R
        m2 = mr[:, None] & mn[None, :]
        rows = offs_r.to(tl.int64)[:, None] * N
        acc = tl.zeros((BLOCK_R, BLOCK_N), dtype=tl.float32)
        for k in tl.static_range(9):
            j = tl.load(idx_ptr + offs_n * 9 + k, mask=mn, other=0)
            w = tl.load(w_ptr + offs_n * 9 + k, mask=mn, other=0.0)
            v = tl.load(x_ptr + rows + j[None, :], mask=m2, other=0.0)
            acc += v.to(tl.float32) * w[None, :]
        tl.store(y_ptr + rows + offs_n[None, :], acc.to(y_ptr.dtype.element_ty), mask=m2)

    @triton.jit
    def _gat_fwd_kernel(
        wh_ptr,
        ssrc_ptr,
        sdst_ptr,
        eb_ptr,
        idx_ptr,
        out_ptr,
        lse_ptr,
        N,
        H,
        D,
        swb,
        swn,
        swh,
        swd,
        sob,
        son,
        soh,
        sod,
        slope,
        HAS_EB: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        h = tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        mn = n < N
        mh = h < H
        m2 = mn[:, None] & mh[None, :]
        m3 = m2[:, :, None] & (d < D)[None, None, :]
        n64 = n.to(tl.int64)
        s_off = b * N * H  # s_src / s_dst / lse: contiguous [B, N, H]
        s_dst = tl.load(sdst_ptr + s_off + n64[:, None] * H + h[None, :], mask=m2, other=0.0)
        hd = h[None, :, None] * swh + d[None, None, :] * swd
        m_i = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
        l_i = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
        acc = tl.zeros((BLOCK_N, BLOCK_H, BLOCK_D), dtype=tl.float32)
        for k in tl.static_range(9):
            j = tl.load(idx_ptr + n * 9 + k, mask=mn, other=0).to(tl.int64)
            s_src = tl.load(ssrc_ptr + s_off + j[:, None] * H + h[None, :], mask=m2, other=0.0)
            z = s_src + s_dst
            if HAS_EB:
                z += tl.load(eb_ptr + (n64[:, None] * 9 + k) * H + h[None, :], mask=m2, other=0.0)
            e = tl.where(z > 0, z, z * slope)
            v = tl.load(wh_ptr + b * swb + j[:, None, None] * swn + hd, mask=m3, other=0.0)
            v = v.to(tl.float32)
            if k == 0:  # the self loop: always valid
                m_i = e
                l_i = tl.full((BLOCK_N, BLOCK_H), 1.0, dtype=tl.float32)
                acc = v
            else:
                ok = (j != n64)[:, None]
                e = tl.where(ok, e, float("-inf"))
                m_new = tl.maximum(m_i, e)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(e - m_new)
                l_i = l_i * alpha + p
                acc = acc * alpha[:, :, None] + p[:, :, None] * v
                m_i = m_new
        acc = acc / l_i[:, :, None]
        o_ptr = out_ptr + b * sob + n64[:, None, None] * son + h[None, :, None] * soh
        tl.store(o_ptr + d[None, None, :] * sod, acc.to(out_ptr.dtype.element_ty), mask=m3)
        tl.store(lse_ptr + s_off + n64[:, None] * H + h[None, :], m_i + tl.log(l_i), mask=m2)

    @triton.jit
    def _gat_bwd_kernel(
        wh_ptr,
        g_ptr,
        ssrc_ptr,
        sdst_ptr,
        lse_ptr,
        delta_ptr,
        eb_ptr,
        idx_ptr,
        rev_ptr,
        dwh_ptr,
        dsrc_ptr,
        ddst_ptr,
        deb_ptr,
        N,
        H,
        D,
        swb,
        swn,
        swh,
        swd,
        sgb,
        sgn,
        sgh,
        sgd,
        slope,
        HAS_EB: tl.constexpr,
        NEED_EB: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_H: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        b = tl.program_id(1).to(tl.int64)
        n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        h = tl.arange(0, BLOCK_H)
        d = tl.arange(0, BLOCK_D)
        mn = n < N
        mh = h < H
        m2 = mn[:, None] & mh[None, :]
        m3 = m2[:, :, None] & (d < D)[None, None, :]
        n64 = n.to(tl.int64)
        s_off = b * N * H
        sc = s_off + n64[:, None] * H + h[None, :]
        s_src_c = tl.load(ssrc_ptr + sc, mask=m2, other=0.0)
        s_dst_c = tl.load(sdst_ptr + sc, mask=m2, other=0.0)
        lse_c = tl.load(lse_ptr + sc, mask=m2, other=0.0)
        delta_c = tl.load(delta_ptr + sc, mask=m2, other=0.0)
        whd = h[None, :, None] * swh + d[None, None, :] * swd
        ghd = h[None, :, None] * sgh + d[None, None, :] * sgd
        wh_c = tl.load(wh_ptr + b * swb + n64[:, None, None] * swn + whd, mask=m3, other=0.0)
        wh_c = wh_c.to(tl.float32)
        g_c = tl.load(g_ptr + b * sgb + n64[:, None, None] * sgn + ghd, mask=m3, other=0.0)
        g_c = g_c.to(tl.float32)
        dwh = tl.zeros((BLOCK_N, BLOCK_H, BLOCK_D), dtype=tl.float32)
        dsrc = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
        ddst = tl.zeros((BLOCK_N, BLOCK_H), dtype=tl.float32)
        for k in tl.static_range(9):
            j = tl.load(idx_ptr + n * 9 + k, mask=mn, other=0).to(tl.int64)
            if k == 0:
                ok = m2
            else:
                ok = m2 & (j != n64)[:, None]
            sj = s_off + j[:, None] * H + h[None, :]
            s_src_j = tl.load(ssrc_ptr + sj, mask=m2, other=0.0)
            s_dst_j = tl.load(sdst_ptr + sj, mask=m2, other=0.0)
            lse_j = tl.load(lse_ptr + sj, mask=m2, other=0.0)
            delta_j = tl.load(delta_ptr + sj, mask=m2, other=0.0)
            wh_j = tl.load(wh_ptr + b * swb + j[:, None, None] * swn + whd, mask=m3, other=0.0)
            wh_j = wh_j.to(tl.float32)
            g_j = tl.load(g_ptr + b * sgb + j[:, None, None] * sgn + ghd, mask=m3, other=0.0)
            g_j = g_j.to(tl.float32)
            # c is the target, j the source
            z = s_src_j + s_dst_c
            if HAS_EB:
                z += tl.load(eb_ptr + (n64[:, None] * 9 + k) * H + h[None, :], mask=m2, other=0.0)
            e = tl.where(z > 0, z, z * slope)
            a = tl.where(ok, tl.exp(e - lse_c), 0.0)
            dz = a * (tl.sum(g_c * wh_j, axis=2) - delta_c) * tl.where(z > 0, 1.0, slope)
            ddst += dz
            if NEED_EB:
                deb_off = ((b * N + n64[:, None]) * 9 + k) * H + h[None, :]
                tl.store(deb_ptr + deb_off, dz, mask=m2)
            # j is the target, c the source (slot rev[c, k] of the row of j)
            z = s_src_c + s_dst_j
            if HAS_EB:
                r = tl.load(rev_ptr + n * 9 + k, mask=mn, other=0).to(tl.int64)
                z += tl.load(
                    eb_ptr + (j[:, None] * 9 + r[:, None]) * H + h[None, :], mask=m2, other=0.0
                )
            e = tl.where(z > 0, z, z * slope)
            a = tl.where(ok, tl.exp(e - lse_j), 0.0)
            dz = a * (tl.sum(g_j * wh_c, axis=2) - delta_j) * tl.where(z > 0, 1.0, slope)
            dsrc += dz
            dwh += a[:, :, None] * g_j
        tl.store(dsrc_ptr + sc, dsrc, mask=m2)
        tl.store(ddst_ptr + sc, ddst, mask=m2)
        o = b * N * H * D + n64[:, None, None] * (H * D) + h[None, :, None] * D + d[None, None, :]
        tl.store(dwh_ptr + o, dwh.to(dwh_ptr.dtype.element_ty), mask=m3)


def _np2(v):
    return max(1, triton.next_power_of_2(int(v)))


def _gcn_triton(x, op):
    B, C, N = x.shape
    R = B * C
    y = torch.empty_like(x)
    idx = op.idx if op.idx.device == x.device else op.idx.to(x.device)
    w = op.w32 if op.w.device == x.device else op.w32.to(x.device)
    BLOCK_R, BLOCK_N = 8, 128
    grid = (triton.cdiv(N, BLOCK_N), triton.cdiv(R, BLOCK_R))
    _gcn_kernel[grid](x, y, idx, w, R, N, BLOCK_R=BLOCK_R, BLOCK_N=BLOCK_N, num_warps=4)
    return y


def _gat_block_n(H, D):
    # keep the [BLOCK_N, H, D] fp32 tiles near 4k elements per program
    return int(min(128, max(16, 4096 // (_np2(H) * _np2(D)))))


def _gat_fwd_triton(wh, s_src, s_dst, idx, eb, slope):
    B, N, H, D = wh.shape
    out = _out_view(B, N, H, D, wh.dtype, wh.device)
    lse = torch.empty(B, N, H, dtype=torch.float32, device=wh.device)
    BN = _gat_block_n(H, D)
    grid = (triton.cdiv(N, BN), B)
    _gat_fwd_kernel[grid](
        wh,
        s_src,
        s_dst,
        eb if eb is not None else s_src,
        idx,
        out,
        lse,
        N,
        H,
        D,
        *wh.stride(),
        *out.stride(),
        slope,
        HAS_EB=eb is not None,
        BLOCK_N=BN,
        BLOCK_H=_np2(H),
        BLOCK_D=_np2(D),
        num_warps=4,
    )
    return out, lse


def _gat_bwd_triton(g, wh, out, s_src, s_dst, lse, idx, rev, eb, slope, need_eb):
    B, N, H, D = wh.shape
    delta = (g.float() * out.float()).sum(-1).contiguous()
    dwh = torch.empty(B, N, H, D, dtype=wh.dtype, device=wh.device)
    ds_src = torch.empty(B, N, H, dtype=torch.float32, device=wh.device)
    ds_dst = torch.empty_like(ds_src)
    deb_b = torch.empty(B, N, K9, H, dtype=torch.float32, device=wh.device) if need_eb else None
    BN = _gat_block_n(H, D)
    grid = (triton.cdiv(N, BN), B)
    _gat_bwd_kernel[grid](
        wh,
        g,
        s_src,
        s_dst,
        lse,
        delta,
        eb if eb is not None else s_src,
        idx,
        rev,
        dwh,
        ds_src,
        ds_dst,
        deb_b if need_eb else ds_src,
        N,
        H,
        D,
        *wh.stride(),
        *g.stride(),
        slope,
        HAS_EB=eb is not None,
        NEED_EB=need_eb,
        BLOCK_N=BN,
        BLOCK_H=_np2(H),
        BLOCK_D=_np2(D),
        num_warps=4,
    )
    deb = deb_b.sum(0) if need_eb else None
    return dwh, ds_src, ds_dst, deb
