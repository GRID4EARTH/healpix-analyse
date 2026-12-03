"""
graph.py
========
Graph layers on the HEALPix neighbour graph.

``HealPixGCN``
    Isotropic graph convolution (Kipf & Welling):
    ``Y = W (D^-1/2 (A + I) D^-1/2 X) + b``.
``HealPixGAT``
    Graph attention (Velickovic et al.), multi-head, attention from the node
    features; optionally *oriented*: the logits also see the direction of each
    neighbour in the local frame of the cell, through a learned Fourier series
    of the angle.

The graph is the true HEALPix neighbourhood: each cell, its 8 NESTED
neighbours (7 at the 8 cells that touch a vertex of the base pixels), as
returned by ``healpix_geo.nested.neighbours``.  No stencil, no interpolation:
unlike :class:`~healpix_analyse.convol.HealPixConv` or
:class:`~healpix_analyse.attention.HealPixNeighbourhoodAttention`, these
layers read the cells themselves.  On a regional domain the neighbours
outside the domain are dropped and the degrees are those of the domain graph.

Tensors are ``[B, C, N]`` (batch, channels, cells); ``N`` follows the order of
``cell_ids`` (full sphere: NESTED).  Fused Triton kernels on CUDA, a PyTorch
path elsewhere (sparse CSR product for the GCN on CPU); see
``healpix_analyse._graph_backend``.
"""

from __future__ import annotations

import math

import healpix_geo
import numpy as np
import torch
import torch.nn as nn

from healpix_analyse._graph_backend import (
    BACKENDS,
    GCNOperator,
    build_graph,
    gat_aggregate,
    gcn_aggregate,
)

__all__ = ["HealPixGCN", "HealPixGAT", "default_gat_heads"]


def default_gat_heads(out_channels: int, max_heads: int = 4) -> int:
    """The largest divisor of ``out_channels`` that is at most ``max_heads``."""
    for h in range(min(max_heads, out_channels), 0, -1):
        if out_channels % h == 0:
            return h
    return 1


def _check_backend(backend):
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}.")
    return backend


class _GraphLayer(nn.Module):
    """Graph buffers shared by the two layers."""

    def _init_graph(self, level, cell_ids, device):
        self.level = int(level)
        self.graph = build_graph(level, cell_ids)
        self.partial = cell_ids is not None
        self.N = self.graph.N
        self.register_buffer(
            "idx", torch.as_tensor(self.graph.idx, dtype=torch.int32, device=device), False
        )
        self.register_buffer(
            "rev", torch.as_tensor(self.graph.rev, dtype=torch.int32, device=device), False
        )
        self._cache = {}

    def _apply(self, fn, *args, **kwargs):
        self._cache = {}
        return super()._apply(fn, *args, **kwargs)

    def _cached(self, name, make):
        """Per-device float64 tensors kept out of the buffers (``.to(dtype)`` must not cast them)."""
        key = (name, str(self.idx.device))
        if key not in self._cache:
            self._cache[key] = make(self.idx.device)
        return self._cache[key]

    def _check_input(self, x):
        if x.dim() != 3 or x.shape[1] != self.in_channels or x.shape[2] != self.N:
            raise ValueError(
                f"expected x of shape [B, {self.in_channels}, {self.N}], got {list(x.shape)}."
            )


class HealPixGCN(_GraphLayer):
    """Isotropic graph convolution on the 9-cell HEALPix neighbourhood (Kipf).

    ``Y = W (A_hat X) + b`` with ``A_hat = D^-1/2 (A + I) D^-1/2``: ``A`` is
    the symmetrised 8-neighbour graph of the domain, ``D`` its degree with the
    self loop.  One weight matrix ``[out_channels, in_channels]`` and a bias:
    the same weight for every neighbour (isotropic).

    The propagation ``A_hat`` is applied on the side with fewer channels
    (before the channel mixing when ``in_channels <= out_channels``, after it
    otherwise): the two orders are equal.

    Parameters
    ----------
    level : int
        HEALPix level (``nside = 2**level``), NESTED indexing.
    in_channels, out_channels : int
    cell_ids : array-like of int, optional
        Regional domain in the order of the data; ``None``: full sphere.
    bias : bool, default True
    backend : {"auto", "triton", "torch"}, default "auto"
        ``"auto"``: the fused Triton kernel for CUDA tensors (float32,
        float16, bfloat16), PyTorch otherwise (a sparse CSR product on CPU).
    device, dtype
        Of the parameters.

    Shapes: ``[B, in_channels, N] -> [B, out_channels, N]``.
    """

    def __init__(
        self,
        level: int,
        in_channels: int,
        out_channels: int,
        *,
        cell_ids=None,
        bias: bool = True,
        backend: str = "auto",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.backend = _check_backend(backend)
        self._init_graph(level, cell_ids, device)
        fk = {"device": device, "dtype": dtype}
        self.weight = nn.Parameter(torch.empty(self.out_channels, self.in_channels, **fk))
        self.bias = nn.Parameter(torch.empty(self.out_channels, **fk)) if bias else None
        self.reset_parameters()

    def reset_parameters(self):
        # as nn.Linear
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_channels) if self.in_channels > 0 else 0.0
            nn.init.uniform_(self.bias, -bound, bound)

    def operator(self) -> GCNOperator:
        """``A_hat`` (``idx``, float64 ``w``, cached CSR form) on the device of the layer."""

        def make(device):
            w = torch.as_tensor(self.graph.gcn_weights(), dtype=torch.float64, device=device)
            return GCNOperator(self.idx, w)

        return self._cached("operator", make)

    def propagate(self, x: torch.Tensor) -> torch.Tensor:
        """``A_hat x`` for ``x [B, C, N]`` (any C)."""
        return gcn_aggregate(x, self.operator(), self.backend)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        if self.in_channels <= self.out_channels:
            y = torch.matmul(self.weight, self.propagate(x))
        else:
            y = self.propagate(torch.matmul(self.weight, x))
        if self.bias is not None:
            y = y + self.bias[:, None]
        return y

    def extra_repr(self):
        return (
            f"level={self.level}, {self.in_channels}->{self.out_channels}, cells={self.N}, "
            f"bias={self.bias is not None}, backend={self.backend!r}"
        )


def _neighbour_angles(graph):
    """``theta [N, 9]``: direction of each neighbour from the local east, towards north."""
    lon, lat = healpix_geo.nested.healpix_to_lonlat(
        np.asarray(graph.cell_ids, dtype=np.uint64), graph.level, ellipsoid="sphere"
    )
    lon = np.deg2rad(np.asarray(lon, dtype=np.float64))
    lat = np.deg2rad(np.asarray(lat, dtype=np.float64))
    r = np.stack([np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)], -1)
    east = np.stack([-np.sin(lon), np.cos(lon), np.zeros_like(lon)], -1)
    north = np.stack([-np.sin(lat) * np.cos(lon), -np.sin(lat) * np.sin(lon), np.cos(lat)], -1)
    dv = r[graph.idx] - r[:, None, :]  # [N, 9, 3]
    th = np.arctan2((dv * north[:, None]).sum(-1), (dv * east[:, None]).sum(-1))
    return np.where(graph.valid, th, 0.0)


def _angle_features(graph, n_harmonics):
    """``[N, 9, 1 + 2M]``: self-loop indicator, then cos(m theta), sin(m theta) on the neighbours."""
    th = _neighbour_angles(graph)
    nbr = graph.valid.copy()
    nbr[:, 0] = False
    feats = [np.zeros_like(th)]
    feats[0][:, 0] = 1.0
    for m in range(1, n_harmonics + 1):
        feats.append(np.where(nbr, np.cos(m * th), 0.0))
        feats.append(np.where(nbr, np.sin(m * th), 0.0))
    return np.stack(feats, -1)


class HealPixGAT(_GraphLayer):
    """Graph attention on the 9-cell HEALPix neighbourhood (Velickovic).

    ``Wh = x W`` with ``W [heads, in_channels, head_dim]``, then for each cell
    ``p`` and each cell ``q`` of its neighbourhood (itself and its neighbours)::

        e_pq   = LeakyReLU(a_src . Wh_q + a_dst . Wh_p [+ f_h(theta_pq)])
        out_p  = sum_q softmax_q(e_p)_q Wh_q + bias

    The heads are concatenated: ``out_channels = heads * head_dim``.

    Parameters
    ----------
    level : int
        HEALPix level (``nside = 2**level``), NESTED indexing.
    in_channels, out_channels : int
    heads : int, optional
        Default: the largest divisor of ``out_channels`` that is at most 4.
    cell_ids : array-like of int, optional
        Regional domain in the order of the data; ``None``: full sphere.
    negative_slope : float, default 0.2
        Of the LeakyReLU.
    oriented : bool, default False
        Add to the logits a learned function of the direction ``theta_pq`` of
        the neighbour in the local frame of ``p`` (angle from the local east,
        towards north): ``f_h(theta) = sum_m c_hm cos(m theta) + s_hm sin(m
        theta)`` for ``m = 1..n_harmonics``, plus a learned logit for the self
        loop.  The coefficients start at zero (the plain GAT).
    n_harmonics : int, default 2
    bias : bool, default True
    backend : {"auto", "triton", "torch"}, default "auto"
        ``"auto"``: the fused Triton kernels for CUDA tensors (float32,
        float16, bfloat16), PyTorch otherwise.
    device, dtype
        Of the parameters.

    Shapes: ``[B, in_channels, N] -> [B, out_channels, N]``.
    """

    def __init__(
        self,
        level: int,
        in_channels: int,
        out_channels: int,
        *,
        heads: int | None = None,
        cell_ids=None,
        negative_slope: float = 0.2,
        oriented: bool = False,
        n_harmonics: int = 2,
        bias: bool = True,
        backend: str = "auto",
        device=None,
        dtype=None,
    ):
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        heads = default_gat_heads(self.out_channels) if heads is None else int(heads)
        if heads < 1 or self.out_channels % heads:
            raise ValueError(f"heads={heads} must divide out_channels={self.out_channels}.")
        self.heads = heads
        self.head_dim = self.out_channels // heads
        self.negative_slope = float(negative_slope)
        self.oriented = bool(oriented)
        self.backend = _check_backend(backend)
        self._init_graph(level, cell_ids, device)
        fk = {"device": device, "dtype": dtype}
        H, D = self.heads, self.head_dim
        self.weight = nn.Parameter(torch.empty(H, self.in_channels, D, **fk))
        self.a_src = nn.Parameter(torch.empty(H, D, **fk))
        self.a_dst = nn.Parameter(torch.empty(H, D, **fk))
        self.bias = nn.Parameter(torch.empty(self.out_channels, **fk)) if bias else None
        if self.oriented:
            self.n_harmonics = int(n_harmonics)
            feats = _angle_features(self.graph, self.n_harmonics)
            self._angle_features = feats
            self.angle_coef = nn.Parameter(torch.zeros(feats.shape[-1], H, **fk))
        else:
            self.n_harmonics = 0
            self.angle_coef = None
        self.reset_parameters()

    def reset_parameters(self):
        bound = 1.0 / math.sqrt(self.in_channels) if self.in_channels > 0 else 0.0
        nn.init.uniform_(self.weight, -bound, bound)  # as nn.Linear(in, out)
        with torch.no_grad():
            self.a_src.normal_().div_(math.sqrt(self.head_dim))
            self.a_dst.normal_().div_(math.sqrt(self.head_dim))
        if self.bias is not None:
            nn.init.zeros_(self.bias)
        if self.angle_coef is not None:
            nn.init.zeros_(self.angle_coef)

    def edge_bias(self) -> torch.Tensor | None:
        """The oriented logit bias ``[N, 9, heads]`` (float32; float64 weights: float64), or None."""
        if not self.oriented:
            return None
        dt = torch.float64 if self.angle_coef.dtype == torch.float64 else torch.float32
        return torch.matmul(self.angle_features.to(dt), self.angle_coef.to(dt))

    @property
    def angle_features(self) -> torch.Tensor | None:
        """``[N, 9, 1 + 2 n_harmonics]`` (float64): self-loop indicator, cos / sin harmonics."""
        if not self.oriented:
            return None
        return self._cached(
            "angle_features",
            lambda dev: torch.as_tensor(self._angle_features, dtype=torch.float64, device=dev),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self._check_input(x)
        B, _, N = x.shape
        H, D = self.heads, self.head_dim
        wflat = self.weight.permute(1, 0, 2).reshape(self.in_channels, H * D)
        wh = torch.matmul(x.transpose(1, 2), wflat).view(B, N, H, D)
        dt = torch.float64 if wh.dtype == torch.float64 else torch.float32
        s_src = torch.einsum("bnhd,hd->bnh", wh.to(dt), self.a_src.to(dt))
        s_dst = torch.einsum("bnhd,hd->bnh", wh.to(dt), self.a_dst.to(dt))
        out = gat_aggregate(
            wh,
            s_src,
            s_dst,
            self.idx,
            self.rev,
            self.edge_bias(),
            self.negative_slope,
            self.backend,
        )
        y = out.permute(0, 2, 3, 1).reshape(B, H * D, N)  # channel-first: no copy
        if self.bias is not None:
            y = y + self.bias[:, None].to(y.dtype)
        return y

    def extra_repr(self):
        return (
            f"level={self.level}, {self.in_channels}->{self.out_channels}, heads={self.heads}, "
            f"cells={self.N}, oriented={self.oriented}, backend={self.backend!r}"
        )

