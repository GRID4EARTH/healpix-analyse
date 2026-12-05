"""PyTorch reference models of hpx-unet (used by the tests and the benchmark only).

* ``UNetHA`` -- the U-Net of the EGU reconstruction runs (``unet_ha.py`` of
  Healpix_UNET): SharedGaugeConv (HealPixConv geometry and ``gauge_conv``, ONE
  kernel shared by the G gauges) or the fused HealPixGCN / HealPixGAT layers,
  GroupNorm and ReLU, HealPixDown / HealPixUp between levels.
* ``FlatRecon`` -- ``Recon(UNetSST_FlatRect)`` of ``egu_recon.py``: the flat
  U-Net of Healpix_UNET on the ``(4 nside - 1) x 8 nside`` ring grid, with the
  HEALPix <-> grid transforms of ``Healpix2grid.py`` (needs healpy).  The
  layers are copied from Healpix_UNET/src (same state_dict names); only the
  forecasting head is reduced to what the reconstruction task uses
  (one time step, gate 1).
"""

import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:  # the current healpix-analyse; the "hgnn" family runs on the older one of healpix-ai
    from healpix_analyse import HealPixConv, HealPixDown, HealPixGAT, HealPixGCN, HealPixUp
    from healpix_analyse._conv_backend import gauge_conv
except ImportError:  # pragma: no cover - healpix-ai environment
    pass


def _groups(c, gmax):
    g = min(gmax, c)
    while c % g:
        g -= 1
    return g


class SharedGaugeConv(nn.Module):
    """HealPixConv with one kernel shared by its G gauges, no bias: [B,Cin,K] -> [B,G*Cout,K]."""

    def __init__(self, level, cin, cout, kernel_sz=3, n_gauges=1, gauge_type="phi", device=None):
        super().__init__()
        self.G = int(n_gauges)
        geo = HealPixConv(
            level,
            cin,
            cout,
            kernel_sz=kernel_sz,
            n_gauges=self.G,
            gauge_type=gauge_type,
            device=device,
        )
        self.weight = nn.Parameter(geo.weight.detach()[:1].clone())  # [1, Cin, Cout, P]
        geo.weight.requires_grad_(False)
        geo.bias.requires_grad_(False)
        self.geo = geo

    def forward(self, x):
        W = self.weight.expand(self.G, -1, -1, -1).contiguous()
        return gauge_conv(
            x.contiguous(),
            W,
            None,
            self.geo._tap_idx,
            self.geo._tap_w,
            **self.geo._backend_kwargs(),
        )


class GaugeDoubleConv(nn.Module):
    def __init__(self, level, cin, cout, kernel_sz, n_gauges, gauge_type, device):
        super().__init__()
        G = n_gauges
        self.c1 = SharedGaugeConv(level, cin, cout, kernel_sz, G, gauge_type, device)
        self.c2 = SharedGaugeConv(level, cout * G, cout, kernel_sz, G, gauge_type, device)
        self.n1 = nn.GroupNorm(_groups(cout * G, 8), cout * G)
        self.n2 = nn.GroupNorm(_groups(cout * G, 8), cout * G)

    def forward(self, x):
        x = F.relu(self.n1(self.c1(x)))
        return F.relu(self.n2(self.c2(x)))


class FusedGraphDoubleConv(nn.Module):
    def __init__(self, kind, level, cin, cout, device, heads=None):
        super().__init__()
        if kind == "gcn":
            mk = lambda a, b: HealPixGCN(level, a, b)  # noqa: E731
        else:
            mk = lambda a, b: HealPixGAT(level, a, b, heads=heads)  # noqa: E731
        self.l1, self.l2 = mk(cin, cout).to(device), mk(cout, cout).to(device)
        g = 4
        while g > 1 and cout % g:
            g //= 2
        self.n1, self.n2 = nn.GroupNorm(g, cout), nn.GroupNorm(g, cout)

    def forward(self, x):
        x = F.relu(self.n1(self.l1(x)))
        return F.relu(self.n2(self.l2(x)))


class UNetHA(nn.Module):
    def __init__(
        self,
        family,
        in_channels,
        out_channels,
        features,
        level=5,
        kernel_sz=3,
        n_gauges=1,
        gauge_type="phi",
        down_mode="smooth",
        weight_norm="l2",
        gat_heads=None,
        device=None,
    ):
        super().__init__()
        G = n_gauges if family == "heal" else 1
        f = list(features)
        n_levels = len(f)
        lv = [level - i for i in range(n_levels)]

        def block(i, cin, cout):
            if family == "heal":
                return GaugeDoubleConv(lv[i], cin, cout, kernel_sz, G, gauge_type, device)
            return FusedGraphDoubleConv(family, lv[i], cin, cout, device, gat_heads)

        self.enc = nn.ModuleList(
            [block(0, in_channels, f[0])]
            + [block(i + 1, f[i] * G, f[i + 1]) for i in range(n_levels - 1)]
        )
        self.down = nn.ModuleList(
            [
                HealPixDown(lv[i], mode=down_mode, weight_norm=weight_norm, device=device)
                for i in range(n_levels - 1)
            ]
        )
        self.up = nn.ModuleList(
            [
                HealPixUp(lv[i + 1], weight_norm=weight_norm, device=device)
                for i in reversed(range(n_levels - 1))
            ]
        )
        self.dec = nn.ModuleList(
            [block(i, (f[i + 1] + f[i]) * G, f[i]) for i in reversed(range(n_levels - 1))]
        )
        self.head = nn.Conv1d(f[0] * G, out_channels, kernel_size=1)
        self.to(device)

    def forward(self, x):
        skips = [self.enc[0](x)]
        for i, down in enumerate(self.down):
            skips.append(self.enc[i + 1](down(skips[-1])[0]))
        y = skips[-1]
        for j, (up, dec) in enumerate(zip(self.up, self.dec)):
            y = dec(torch.cat([up(y)[0], skips[-2 - j]], dim=1))
        return self.head(y)


# ---------------------------------------------------------------------------
# Flat U-Net (Healpix_UNET/src/UNetSST_FlatRect.py) and the ring-grid transforms
# (Healpix_UNET/src/Healpix2grid.py)
# ---------------------------------------------------------------------------
def ring_nphi(iring, nside):
    if iring < nside:
        return 4 * iring
    if iring <= 3 * nside:
        return 4 * nside
    return 4 * (4 * nside - iring)


def _rings(nside):
    starts, nphis, p = [], [], 0
    for iring in range(1, 4 * nside):
        n = ring_nphi(iring, nside)
        starts.append(p)
        nphis.append(n)
        p += n
    return starts, nphis


def _make_phase(delta, k):
    ang = delta[..., None] * k[None, ...]
    return torch.complex(torch.cos(ang), torch.sin(ang))


class HealpixNestToRingGrid(nn.Module):
    """HEALPix NESTED [..., K] -> ring grid [..., 4 nside - 1, W] (FFT interpolation in longitude)."""

    def __init__(self, nside, W=None, phi_ref=0.0, flip_lon=True):
        super().__init__()
        import healpy as hp

        self.nside, self.H, self.K = nside, 4 * nside - 1, 12 * nside * nside
        self.W = int(8 * nside if W is None else W)
        self.phi_ref, self.flip_lon = float(phi_ref), bool(flip_lon)
        self.register_buffer(
            "n2r_idx", torch.from_numpy(hp.reorder(np.arange(self.K), n2r=True).astype(np.int64))
        )
        starts, nphis = _rings(nside)
        self.phi0 = torch.tensor(
            [hp.pix2ang(nside, int(s), nest=False)[1] for s in starts], dtype=torch.float64
        )
        self.groups = []
        for N in sorted(set(nphis)):
            rids = [r for r in range(self.H) if nphis[r] == N]
            idx = np.stack([np.arange(starts[r], starts[r] + N) for r in rids])
            self.groups.append((torch.tensor(rids), torch.from_numpy(idx), N))

    def forward(self, m):
        bs = m.shape[:-1]
        x = m.reshape(-1, self.K)
        B = x.shape[0]
        xr = x.index_select(1, self.n2r_idx.to(x.device))
        out = torch.empty((B, self.H, self.W), device=x.device, dtype=x.dtype)
        for rids, idx, N in self.groups:
            X = torch.fft.rfft(xr[:, idx.to(x.device)].to(torch.float64), dim=-1)
            k = torch.arange(0, N // 2 + 1, dtype=torch.float64, device=x.device)
            X = X * _make_phase(self.phi_ref - self.phi0[rids].to(x.device), k).unsqueeze(0)
            FW, L = self.W // 2 + 1, min(N // 2 + 1, self.W // 2 + 1)
            Y = torch.zeros((B, len(rids), FW), dtype=X.dtype, device=x.device)
            Y[..., :L] = X[..., :L]
            out[:, rids.to(x.device), :] = (torch.fft.irfft(Y, n=self.W, dim=-1) * (self.W / N)).to(
                x.dtype
            )
        if self.flip_lon:
            out = torch.flip(out, dims=[-1])
        return out.reshape(*bs, self.H, self.W)


class RingGridToHealpixNest(nn.Module):
    """Ring grid [..., 4 nside - 1, W] -> HEALPix NESTED [..., K]."""

    def __init__(self, nside, W=None, phi_ref=0.0, flip_lon=True):
        super().__init__()
        import healpy as hp

        self.nside, self.H, self.K = nside, 4 * nside - 1, 12 * nside * nside
        self.W = int(8 * nside if W is None else W)
        self.phi_ref, self.flip_lon = float(phi_ref), bool(flip_lon)
        self.register_buffer(
            "r2n_idx", torch.from_numpy(hp.reorder(np.arange(self.K), r2n=True).astype(np.int64))
        )
        starts, nphis = _rings(nside)
        self.phi0 = torch.tensor(
            [hp.pix2ang(nside, int(s), nest=False)[1] for s in starts], dtype=torch.float64
        )
        self.groups = []
        for N in sorted(set(nphis)):
            rids = [r for r in range(self.H) if nphis[r] == N]
            idx = np.stack([np.arange(starts[r], starts[r] + N) for r in rids])
            self.groups.append((torch.tensor(rids), torch.from_numpy(idx), N))

    def forward(self, grid):
        bs = grid.shape[:-2]
        g = grid.reshape(-1, self.H, self.W)
        B = g.shape[0]
        if self.flip_lon:
            g = torch.flip(g, dims=[-1])
        m_ring = torch.empty((B, self.K), device=g.device, dtype=g.dtype)
        kW = torch.arange(0, self.W // 2 + 1, dtype=torch.float64, device=g.device)
        for rids, idx, N in self.groups:
            XW = torch.fft.rfft(g[:, rids.to(g.device), :].to(torch.float64), dim=-1)
            XW = XW * _make_phase(self.phi0[rids].to(g.device) - self.phi_ref, kW).unsqueeze(0)
            FN, L = N // 2 + 1, min(N // 2 + 1, self.W // 2 + 1)
            Y = torch.zeros((B, len(rids), FN), dtype=XW.dtype, device=g.device)
            Y[..., :L] = XW[..., :L]
            xr = torch.fft.irfft(Y, n=N, dim=-1) * (N / self.W)
            fl = idx.reshape(-1).to(g.device)
            m_ring.scatter_(1, fl.unsqueeze(0).expand(B, -1), xr.to(g.dtype).reshape(B, -1))
        return m_ring.index_select(1, self.r2n_idx.to(g.device)).reshape(*bs, self.K)


class PeriodicLonConv2d(nn.Module):
    def __init__(self, cin, cout, kernel_size=3, bias=True):
        super().__init__()
        self.ks, self.pad = int(kernel_size), int(kernel_size) // 2
        self.conv = nn.Conv2d(cin, cout, kernel_size=self.ks, padding=0, bias=bias)

    def forward(self, x):
        p = self.pad
        if p == 0:
            return self.conv(x)
        x = F.pad(x, (p, p, 0, 0), mode="circular")
        x = F.pad(x, (0, 0, p, p), mode="constant", value=0.0)
        return self.conv(x)


class DoubleConv2D(nn.Module):
    def __init__(self, cin, cout, kernel_size=3, gn_groups=8):
        super().__init__()
        g = min(gn_groups, cout)
        while g > 1 and cout % g:
            g //= 2
        self.net = nn.Sequential(
            PeriodicLonConv2d(cin, cout, kernel_size, bias=False),
            nn.GroupNorm(g, cout),
            nn.ReLU(),
            PeriodicLonConv2d(cout, cout, kernel_size, bias=False),
            nn.GroupNorm(g, cout),
            nn.ReLU(),
        )

    def forward(self, x):
        return self.net(x)


class Down2D(nn.Module):
    def __init__(self, cin, cout, kernel_size=3):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv2D(cin, cout, kernel_size)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up2D(nn.Module):
    def __init__(self, cin, cskip, cout, kernel_size=3):
        super().__init__()
        self.conv = DoubleConv2D(cin + cskip, cout, kernel_size)

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat([skip, x], dim=1))


class FlatRectInner(nn.Module):
    """UNetSST_FlatRect with time_steps=1, gate_scale=1 (state_dict names kept)."""

    def __init__(
        self,
        in_channels,
        out_channels,
        features,
        kernel_size=3,
        identity_channel=5,
        residual_clip=1e4,
    ):
        super().__init__()
        f = list(features)
        self.inc = DoubleConv2D(in_channels, f[0], kernel_size)
        self.downs = nn.ModuleList([Down2D(f[i], f[i + 1], kernel_size) for i in range(len(f) - 1)])
        self.ups = nn.ModuleList(
            [Up2D(f[i], f[i - 1], f[i - 1], kernel_size) for i in range(len(f) - 1, 0, -1)]
        )
        self.outc = nn.Conv2d(f[0], out_channels, kernel_size=1)
        self.identity_channel, self.clip = identity_channel, residual_clip

    def forward(self, x):
        feats = [self.inc(x)]
        for d in self.downs:
            feats.append(d(feats[-1]))
        z = feats[-1]
        for up, skip in zip(self.ups, reversed(feats[:-1])):
            z = up(z, skip)
        r = torch.clamp(self.outc(z), -self.clip, self.clip)
        if self.identity_channel is None:
            return r
        return x[:, self.identity_channel : self.identity_channel + 1] + r


class FlatRecon(nn.Module):
    """egu_recon.Recon around the flat U-Net: grid in, HEALPix out, minus the identity channel."""

    def __init__(
        self, nside, in_channels, out_channels, features, kernel_size=3, identity_channel=5
    ):
        super().__init__()
        self.inner = FlatRectInner(
            in_channels, out_channels, features, kernel_size, identity_channel
        )
        self.to_grid = HealpixNestToRingGrid(nside, W=8 * nside, flip_lon=True)
        self.to_nest = RingGridToHealpixNest(nside, W=8 * nside, flip_lon=True)
        self.identity_channel = identity_channel

    def forward(self, x):
        y = self.to_nest(self.inner(self.to_grid(x)))
        if self.identity_channel is None:
            return y
        c = self.identity_channel
        return y - x[:, c : c + 1]


def build(cfg, device="cpu"):
    """The reference model of an hpx-unet ``model`` JSON block."""
    fam = cfg["family"]
    if fam == "hgnn":
        return build_hgnn(cfg, device)
    nside = cfg["nside"]
    levels = cfg.get("levels", 5)
    f = cfg["features"]
    f = [f] * levels if isinstance(f, int) else list(f)
    cin, cout = cfg.get("in_channels", 7), cfg.get("out_channels", 1)
    if fam == "flat":
        return FlatRecon(
            nside, cin, cout, f, cfg.get("kernel", 3), cfg.get("flat_identity_channel")
        ).to(device)
    return UNetHA(
        fam,
        cin,
        cout,
        f,
        level=int(round(math.log2(nside))),
        kernel_sz=cfg.get("kernel", 3),
        n_gauges=cfg.get("gauges", 1),
        gauge_type=cfg.get("gauge_type", "phi"),
        down_mode=cfg.get("down", "smooth"),
        weight_norm=cfg.get("weight_norm", "l2"),
        gat_heads=cfg.get("gat_heads"),
        device=device,
    )


def build_hgnn(cfg, device="cpu"):
    """healpix-ai ``HealPixGNNAutoEncoder`` in U-Net mode (``latent_dim=-1``), the EGU26 GNN.

    healpix-ai is imported from ``$HEALPIX_AI`` (default ``~/healpix-ai``) and needs the
    healpix-analyse it was written for (``PYTHONPATH=~/ha_hai`` on Pangeo).
    """
    sys.path.insert(0, os.path.expanduser(os.environ.get("HEALPIX_AI", "~/healpix-ai")))
    from healpix_ai.autoencoder_healpix_gnn import HealPixGNNAutoEncoder

    levels = cfg.get("levels", 5)
    f = cfg["features"]
    f = [f] * levels if isinstance(f, int) else list(f)
    g = dict(
        operator="gcn",
        aggregation="max",
        second_order=True,
        orientation="discrete",
        orientation_bins=8,
        edge_distance=True,
    )
    g.update(cfg.get("gnn") or {})
    return HealPixGNNAutoEncoder(
        nside=cfg["nside"],
        in_channels=cfg.get("in_channels", 7),
        out_channels=cfg.get("out_channels", 1),
        feature_channels=f,
        latent_dim=-1,
        n_gauges=1,
        down_mode=cfg.get("down", "smooth"),
        weight_norm=cfg.get("weight_norm", "l1"),
        gnn_operator=g["operator"],
        aggregation=g["aggregation"],
        use_second_order=g["second_order"],
        orientation_mode=g["orientation"],
        n_orientation_bins=g["orientation_bins"],
        use_edge_distance=g["edge_distance"],
        nest=True,
        device=device,
    )
