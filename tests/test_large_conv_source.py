"""``LargeConv(normalization="source")``: the weights leaving each cell sum to one (#65)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from healpix_analyse import LargeConv

LEVEL = 6
# a 16 x 16 block of NESTED cells inside base cell 4
IDS = 4 * 4**LEVEL + np.arange(4**4)


def _gauss(k, s):
    x = np.arange(k) - k // 2
    w = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2 * s**2))
    return (w / w.sum()).reshape(1, 1, k * k)


def _layer(normalization, n_levels=1, **kw):
    f = LargeConv(
        level=LEVEL,
        in_channels=1,
        out_channels=1,
        kernel_sz=7,
        n_levels=n_levels,
        cell_ids=IDS,
        ellipsoid="WGS84",
        normalization=normalization,
        device="cpu",
        dtype=torch.float64,
        cache_dir=None,
        **kw,
    )
    k = f.compact_kernel_sz
    f.set_compact_kernel(_gauss(k, max(k // 2, 1) / 3))
    return f


def _columns(f):
    eye = torch.eye(IDS.size, dtype=torch.float64).reshape(-1, 1, IDS.size)
    return f(eye).reshape(IDS.size, IDS.size).sum(1)  # response total per source


@pytest.mark.parametrize("n_levels", [0, 1, 2])
def test_source_columns_sum_to_one(n_levels):
    tgt = _layer("target", n_levels)
    src = _layer("source", n_levels)
    col_t = _columns(tgt)
    col_s = _columns(src)
    torch.testing.assert_close(col_s, torch.ones_like(col_s), atol=1e-10, rtol=0)
    if n_levels:
        # the target operator does not conserve the total (the #65 report)
        assert float((col_t - 1).abs().max()) > 1e-3
    # the target operator keeps a constant field away from the domain edge
    one = torch.ones(1, 1, IDS.size, dtype=torch.float64)
    out = tgt(one)[0, 0]
    x = np.array([sum(((i >> (2 * b)) & 1) << b for b in range(4)) for i in range(IDS.size)])
    y = np.array([sum(((i >> (2 * b + 1)) & 1) << b for b in range(4)) for i in range(IDS.size)])
    inner = torch.as_tensor((x >= 6) & (x < 10) & (y >= 6) & (y < 10))
    torch.testing.assert_close(out[inner], torch.ones_like(out[inner]), atol=1e-6, rtol=0)


def test_source_conserves_the_total_of_any_field():
    f = _layer("source", 2)
    x = torch.rand(3, 1, IDS.size, dtype=torch.float64)
    y = f(x)
    torch.testing.assert_close(y.sum(-1), x.sum(-1), atol=1e-10, rtol=0)


def test_source_cache_follows_the_kernel():
    f = _layer("source", 1)
    x = torch.rand(1, 1, IDS.size, dtype=torch.float64)
    f(x)
    first = f._source_cache[2].clone()
    k = f.compact_kernel_sz
    f.set_compact_kernel(_gauss(k, max(k // 2, 1) / 2))  # a wider kernel
    y = f(x)
    assert not torch.allclose(f._source_cache[2], first)
    torch.testing.assert_close(y.sum(), x.sum(), atol=1e-10, rtol=0)


def test_source_trains_through_the_normalisation():
    f = _layer("source", 1)
    f.conv.weight.requires_grad_(True)
    x = torch.rand(2, 1, IDS.size, dtype=torch.float64)
    y = f(x)
    torch.testing.assert_close(y.sum(-1), x.sum(-1), atol=1e-10, rtol=0)
    # the total does not depend on the kernel any more: its gradient vanishes
    (g,) = torch.autograd.grad(y.sum(), f.conv.weight)
    assert float(g.abs().max()) < 1e-8
    # a loss that depends on the shape still trains
    (g2,) = torch.autograd.grad((f(x) ** 2).sum(), f.conv.weight)
    assert torch.isfinite(g2).all() and float(g2.abs().max()) > 0


def test_source_in_inference_mode():
    f = _layer("source", 1)
    x = torch.rand(1, 1, IDS.size, dtype=torch.float64)
    with torch.inference_mode():
        y = f(x)
    torch.testing.assert_close(y.sum(), x.sum(), atol=1e-10, rtol=0)


def test_normalization_errors_and_repr():
    with pytest.raises(ValueError):
        LargeConv(
            level=LEVEL,
            in_channels=1,
            out_channels=1,
            kernel_sz=7,
            cell_ids=IDS,
            normalization="column",
            device="cpu",
        )
    assert "normalization='source'" in repr(_layer("source", 0))


def test_source_cache_sees_a_new_weight_tensor():
    f = _layer("source", 1)
    x = torch.rand(1, 1, IDS.size, dtype=torch.float64)
    f(x)
    k = f.compact_kernel_sz
    with torch.no_grad():
        f.conv.weight.data = (
            torch.as_tensor(_gauss(k, max(k // 2, 1) / 2))
            .reshape(f.conv.weight.shape)
            .to(f.conv.weight)
        )
    y = f(x)
    torch.testing.assert_close(y.sum(), x.sum(), atol=1e-10, rtol=0)
