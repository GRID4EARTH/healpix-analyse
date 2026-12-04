//! Geometry of the layers.
//!
//! The HEALPix operators (HealPixConv tap stencils, HealPixDown smooth /
//! HealPixUp matrices, the 9-cell neighbour graph, the HEALPix <-> lat-lon
//! ring-grid transforms of the flat family) are exported once from
//! healpix-analyse by `python/export_geometry.py` into a directory of .npy
//! files, so that they are those of the PyTorch layers bit for bit.  The
//! regular-grid operators (flat convolution stencils, 2x2 max pooling,
//! bilinear upsampling) and the NESTED max pooling are built here.

use crate::nn::{EllHost, Stencil};
use crate::npy::Npy;
use std::path::{Path, PathBuf};

pub struct Geometry {
    pub dir: PathBuf,
}

fn need(p: &Path) -> Result<Npy, String> {
    Npy::read(p).map_err(|e| format!("{e}\n(geometry missing? run python/export_geometry.py for this configuration)"))
}

impl Geometry {
    pub fn new(dir: &Path) -> Self {
        Geometry { dir: dir.to_path_buf() }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.dir.join(name)
    }

    /// HealPixConv(level, kernel_sz, n_gauges=G, gauge_type) stencil, `[P, 4, G, K]`.
    pub fn conv(&self, level: usize, kernel: usize, g: usize, gauge: &str) -> Result<Stencil, String> {
        let stem = format!("conv_L{level}_k{kernel}_G{g}_{gauge}");
        let idx = need(&self.file(&format!("{stem}_idx.npy")))?;
        let w = need(&self.file(&format!("{stem}_w.npy")))?;
        if idx.shape.len() != 4 || idx.shape != w.shape {
            return Err(format!("{stem}: expected [P, 4, G, K] arrays"));
        }
        let (p, j, gg, k) = (idx.shape[0], idx.shape[1], idx.shape[2], idx.shape[3]);
        if gg != g || k != 12 << (2 * level) {
            return Err(format!("{stem}: shape {:?}", idx.shape));
        }
        Ok(Stencil { p, j, g, k, k_in: k, idx: idx.to_i32(), w: w.to_f32() })
    }

    fn coo(&self, stem: &str, n_out: usize, n_in: usize) -> Result<EllHost, String> {
        let r = need(&self.file(&format!("{stem}_rows.npy")))?.to_i32();
        let c = need(&self.file(&format!("{stem}_cols.npy")))?.to_i32();
        let v = need(&self.file(&format!("{stem}_vals.npy")))?.to_f32();
        if r.len() != c.len() || r.len() != v.len() {
            return Err(format!("{stem}: inconsistent COO arrays"));
        }
        let rows: Vec<usize> = r.iter().map(|&x| x as usize).collect();
        let cols: Vec<usize> = c.iter().map(|&x| x as usize).collect();
        if rows.iter().any(|&x| x >= n_out) || cols.iter().any(|&x| x >= n_in) {
            return Err(format!("{stem}: index out of range"));
        }
        Ok(EllHost::from_triplets(n_out, n_in, &rows, &cols, &v))
    }

    /// HealPixDown(level, mode="smooth", weight_norm): level -> level - 1.
    pub fn down_smooth(&self, level: usize, norm: &str) -> Result<EllHost, String> {
        self.coo(&format!("down_L{level}_{norm}"), 12 << (2 * (level - 1)), 12 << (2 * level))
    }

    /// HealPixUp(level, weight_norm): level -> level + 1.
    pub fn up(&self, level: usize, norm: &str) -> Result<EllHost, String> {
        self.coo(&format!("up_L{level}_{norm}"), 12 << (2 * (level + 1)), 12 << (2 * level))
    }

    /// The 9-slot neighbourhood `idx`, `rev` `[N, 9]` of HealPixGCN / HealPixGAT.
    pub fn graph(&self, level: usize) -> Result<(Vec<i32>, Vec<i32>), String> {
        let idx = need(&self.file(&format!("graph_L{level}_idx.npy")))?;
        let rev = need(&self.file(&format!("graph_L{level}_rev.npy")))?;
        let n = 12 << (2 * level);
        if idx.shape != vec![n, 9] || rev.shape != vec![n, 9] {
            return Err(format!("graph_L{level}: expected [{n}, 9]"));
        }
        Ok((idx.to_i32(), rev.to_i32()))
    }

    /// NESTED HEALPix -> ring grid `[4 nside - 1, 8 nside]` and back
    /// (HealpixNestToRingGrid / RingGridToHealpixNest of Healpix_UNET).
    pub fn flat_transforms(&self, nside: usize) -> Result<(EllHost, EllHost), String> {
        let k = 12 * nside * nside;
        let hw = (4 * nside - 1) * 8 * nside;
        Ok((self.coo(&format!("flat_ns{nside}_togrid"), hw, k)?, self.coo(&format!("flat_ns{nside}_tonest"), k, hw)?))
    }
}

/// GCN weights `1 / sqrt(d_p d_q)` on the valid slots, `-1` index on the others.
pub fn gcn_ell(idx: &[i32]) -> EllHost {
    let n = idx.len() / 9;
    let valid = |p: usize, k: usize| k == 0 || idx[p * 9 + k] as usize != p;
    let deg: Vec<f64> = (0..n).map(|p| (0..9).filter(|&k| valid(p, k)).count() as f64).collect();
    let mut eidx = vec![-1i32; n * 9];
    let mut w = vec![0f32; n * 9];
    for p in 0..n {
        for k in 0..9 {
            if valid(p, k) {
                let q = idx[p * 9 + k] as usize;
                eidx[p * 9 + k] = q as i32;
                w[p * 9 + k] = (1.0 / (deg[p] * deg[q]).sqrt()) as f32;
            }
        }
    }
    EllHost { n_out: n, n_in: n, width: 9, idx: eidx, w }
}

/// NESTED children `4p .. 4p+3` of each parent at `level - 1`.
pub fn nested_children(level: usize) -> Vec<i32> {
    let n = 12usize << (2 * (level - 1));
    (0..4 * n as i32).collect()
}

/// Grid sizes of the flat U-Net: `(4 nside - 1, 8 nside)` halved (floor) per level.
pub fn flat_sizes(nside: usize, levels: usize) -> Vec<(usize, usize)> {
    let mut v = vec![(4 * nside - 1, 8 * nside)];
    for _ in 1..levels {
        let (h, w) = *v.last().unwrap();
        v.push((h / 2, w / 2));
    }
    v
}

/// Stencil of a k x k Conv2d on an `h x w` grid: circular in longitude
/// (columns), zero padding in latitude (rows); `p = dh * k + dw`.
pub fn flat_stencil(h: usize, w: usize, k: usize) -> Stencil {
    let p = k * k;
    let n = h * w;
    let pad = (k / 2) as isize;
    let mut idx = vec![0i32; p * n];
    let mut wt = vec![0f32; p * n];
    for dh in 0..k {
        for dw in 0..k {
            let pp = dh * k + dw;
            for i in 0..h {
                for j in 0..w {
                    let ii = i as isize + dh as isize - pad;
                    let jj = (j as isize + dw as isize - pad).rem_euclid(w as isize);
                    let e = pp * n + i * w + j;
                    if ii >= 0 && (ii as usize) < h {
                        idx[e] = (ii as usize * w + jj as usize) as i32;
                        wt[e] = 1.0;
                    } else {
                        idx[e] = (i * w + j) as i32;
                        wt[e] = 0.0;
                    }
                }
            }
        }
    }
    Stencil { p, j: 1, g: 1, k: n, k_in: n, idx, w: wt }
}

/// MaxPool2d(2) (floor) children on an `h x w` grid.
pub fn flat_pool_children(h: usize, w: usize) -> Vec<i32> {
    let (ho, wo) = (h / 2, w / 2);
    let mut c = Vec::with_capacity(ho * wo * 4);
    for i in 0..ho {
        for j in 0..wo {
            for (di, dj) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                c.push(((2 * i + di) * w + 2 * j + dj) as i32);
            }
        }
    }
    c
}

/// `F.interpolate(mode="bilinear", align_corners=False)` from `(hi, wi)` to `(ho, wo)`.
pub fn bilinear(hi: usize, wi: usize, ho: usize, wo: usize) -> EllHost {
    let axis = |n_in: usize, n_out: usize| -> Vec<(usize, usize, f32, f32)> {
        let scale = n_in as f32 / n_out as f32;
        (0..n_out)
            .map(|d| {
                let mut s = (d as f32 + 0.5) * scale - 0.5;
                if s < 0.0 {
                    s = 0.0;
                }
                let i0 = s as usize;
                let i1 = if i0 < n_in - 1 { i0 + 1 } else { i0 };
                let l1 = s - i0 as f32;
                (i0, i1, 1.0 - l1, l1)
            })
            .collect()
    };
    let ay = axis(hi, ho);
    let ax = axis(wi, wo);
    let (mut rows, mut cols, mut vals) = (Vec::new(), Vec::new(), Vec::new());
    for (i, &(y0, y1, wy0, wy1)) in ay.iter().enumerate() {
        for (j, &(x0, x1, wx0, wx1)) in ax.iter().enumerate() {
            let r = i * wo + j;
            for (yy, wy) in [(y0, wy0), (y1, wy1)] {
                for (xx, wx) in [(x0, wx0), (x1, wx1)] {
                    rows.push(r);
                    cols.push(yy * wi + xx);
                    vals.push(wy * wx);
                }
            }
        }
    }
    EllHost::from_triplets(ho * wo, hi * wi, &rows, &cols, &vals)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bilinear_rows_sum_to_one() {
        let e = bilinear(7, 16, 15, 32);
        for i in 0..e.n_out {
            let s: f32 = (0..e.width).filter(|&q| e.idx[i * e.width + q] >= 0).map(|q| e.w[i * e.width + q]).sum();
            assert!((s - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn flat_sizes_and_pool() {
        assert_eq!(flat_sizes(32, 5), vec![(127, 256), (63, 128), (31, 64), (15, 32), (7, 16)]);
        let c = flat_pool_children(5, 4);
        assert_eq!(c.len(), 2 * 2 * 4);
        assert_eq!(&c[..4], &[0, 1, 4, 5]);
    }

    #[test]
    fn gcn_weights_symmetric_on_a_ring() {
        // 3 cells, each the neighbour of the two others (slots 1, 2), padding elsewhere
        let mut idx = vec![0i32; 27];
        for p in 0..3 {
            for k in 0..9 {
                idx[p * 9 + k] = p as i32;
            }
            idx[p * 9 + 1] = ((p + 1) % 3) as i32;
            idx[p * 9 + 2] = ((p + 2) % 3) as i32;
        }
        let e = gcn_ell(&idx);
        for p in 0..3 {
            for k in 0..3 {
                assert!((e.w[p * 9 + k] - 1.0 / 3.0).abs() < 1e-7);
            }
            assert_eq!(e.idx[p * 9 + 5], -1);
        }
    }
}
