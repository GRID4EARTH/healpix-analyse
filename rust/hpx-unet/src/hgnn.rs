//! Family "hgnn": the oriented HEALPix graph U-Net of healpix-ai
//! (`HealPixGNNAutoEncoder` with `latent_dim < 0`, the EGU26 GNN runs).
//!
//! * `HealPixGraphConv`: `out = (lin_self(x) + max_m msg_m) / (deg + 1)` ("gcn"
//!   operator; "sage": no division), with `msg_m = lin_neigh(x)[idx_m] *
//!   ew_m`, `ew = 1 / (1 + d) * sigmoid(orientation_embedding[bin]) *
//!   sigmoid(hop_embedding[hop])` over the first and second-order HEALPix
//!   neighbours.  `lin_neigh` is linear per source node, so it is one GEMM
//!   over the nodes (PyTorch applies it to every edge, ~20x the work).
//! * `HealPixGraphDoubleConv`: conv -> GroupNorm -> GELU -> conv -> GroupNorm
//!   -> GELU(. + shortcut(x)), shortcut a 1x1 convolution when the widths differ.
//! * U-Net: encoder blocks and HealPixDown (smooth); decoder: HealPixUp ->
//!   block -> + the encoder map of that level (additive skip); 1x1 head.
//!
//! The graphs and the resampling matrices are exported from the PyTorch model
//! itself (`python/export_hgnn.py`).

use crate::config::{GnnCfg, ModelCfg};
use crate::geometry::Geometry;
use crate::gpu::{Arg, Buf, Gpu, NULL};
use crate::model::Net;
use crate::nn::{Builder, EllHost, Env, GnRelu, Head, Init, Layout, Linear};
use crate::npy::Npy;
use std::rc::Rc;

/// The neighbourhood of one level.
pub struct HGraph {
    n: usize,
    m: usize,
    idx: Buf<i32>,
    hop: Buf<i32>,
    bin: Buf<i32>,
    rd: Buf<f32>,
    nrm: Buf<f32>,
    tptr: Buf<i32>,
    tn: Buf<i32>,
    tm: Buf<i32>,
}

fn stem(level: usize, g: &GnnCfg) -> String {
    format!("hgnn_L{level}_s{}_b{}", if g.second_order { 2 } else { 1 }, g.orientation_bins)
}

impl HGraph {
    fn load(gpu: &Gpu, geo: &Geometry, level: usize, g: &GnnCfg) -> Result<Self, String> {
        let s = stem(level, g);
        let rd = |name: &str| Npy::read(geo.dir.join(format!("{s}_{name}.npy"))).map_err(|e| format!("{e}\n(run python/export_hgnn.py)"));
        let idx_a = rd("idx")?;
        let (n, m) = (idx_a.shape[0], idx_a.shape[1]);
        if n != 12 << (2 * level) {
            return Err(format!("{s}: {n} cells"));
        }
        let idx = idx_a.to_i32();
        let hop = rd("hop")?.to_i32();
        let bin = rd("bin")?.to_i32();
        let dist = rd("dist")?.to_f32();
        let mut rdv = vec![0f32; n * m];
        let mut nrm = vec![1f32; n];
        for p in 0..n {
            let mut deg = 0;
            for q in 0..m {
                let e = p * m + q;
                if idx[e] >= 0 {
                    deg += 1;
                    rdv[e] = if g.edge_distance { 1.0 / (1.0 + dist[e]) } else { 1.0 };
                }
            }
            if g.operator == "gcn" {
                nrm[p] = 1.0 / (deg as f32 + 1.0).max(1.0);
            }
        }
        // transposed neighbourhood: for each source j, the (n, m) with idx[n, m] = j
        let mut cnt = vec![0i32; n + 1];
        for &j in &idx {
            if j >= 0 {
                cnt[j as usize + 1] += 1;
            }
        }
        for j in 0..n {
            cnt[j + 1] += cnt[j];
        }
        let mut fill = cnt.clone();
        let nnz = cnt[n] as usize;
        let (mut tn, mut tm) = (vec![0i32; nnz], vec![0i32; nnz]);
        for p in 0..n {
            for q in 0..m {
                let j = idx[p * m + q];
                if j >= 0 {
                    let s = fill[j as usize] as usize;
                    tn[s] = p as i32;
                    tm[s] = q as i32;
                    fill[j as usize] += 1;
                }
            }
        }
        if bin.iter().any(|&b| b < 0 || b as usize >= g.orientation_bins.max(1)) || hop.iter().any(|&h| !(0..3).contains(&h)) {
            return Err(format!("{s}: orientation bin or hop out of range"));
        }
        Ok(HGraph {
            n,
            m,
            idx: gpu.upload(&idx),
            hop: gpu.upload(&hop),
            bin: gpu.upload(&bin),
            rd: gpu.upload(&rdv),
            nrm: gpu.upload(&nrm),
            tptr: gpu.upload(&cnt),
            tn: gpu.upload(&tn),
            tm: gpu.upload(&tm),
        })
    }
}

/// Rows per chunk of the embedding-gradient reduction.
const ECHUNK: usize = 256;

/// HealPixGraphConv (max aggregation).
pub struct OConv {
    cin: usize,
    cout: usize,
    ws: usize,
    bs: usize,
    wn: usize,
    bn: usize,
    oe: Option<usize>,
    he: Option<usize>,
    nb: usize,
    g: Rc<HGraph>,
    z: Buf<f32>,
    am: Buf<u8>,
    gbuf: Buf<f32>,
    gz: Buf<f32>,
    pub out: Buf<f32>,
}

impl OConv {
    fn new(b: &mut Builder, name: &str, cin: usize, cout: usize, g: Rc<HGraph>, cfg: &GnnCfg) -> Self {
        let bound = 1.0 / (cin as f32).sqrt();
        let lin = |b: &mut Builder, nm: &str| {
            let w = b.param(&format!("{name}.{nm}.weight"), &[cout, cin, 1], Layout::Same, Init::Uniform(bound));
            let bb = b.param(&format!("{name}.{nm}.bias"), &[cout], Layout::Same, Init::Uniform(bound));
            (w, bb)
        };
        let (ws, bs) = lin(b, "lin_self");
        let (wn, bn) = lin(b, "lin_neigh");
        let nb = cfg.orientation_bins;
        let oe = (cfg.orientation == "discrete").then(|| b.param(&format!("{name}.orientation_embedding.weight"), &[nb, cout], Layout::Same, Init::Normal(1.0)));
        let he = cfg.second_order.then(|| b.param(&format!("{name}.hop_embedding.weight"), &[3, cout], Layout::Same, Init::Normal(1.0)));
        let rows = b.bmax * g.n;
        b.part = b.part.max(rows.div_ceil(ECHUNK) * (nb + 3) * cout).max(rows.div_ceil(128) * cout);
        OConv { cin, cout, ws, bs, wn, bn, oe, he, nb, g, z: b.act(rows * cout), am: b.gpu.zeros(rows * cout), gbuf: b.act(rows * cout), gz: b.act(rows * cout), out: b.act(rows * cout) }
    }

    fn emb(&self, env: &Env, o: Option<usize>) -> Arg {
        o.map_or(NULL, |o| Arg::Ptr(env.p(o)))
    }

    fn lin_fwd(&self, env: &Env, rows: usize, x: u64, w: usize, bias: usize, out: u64) {
        env.gpu.gemm(false, true, rows, self.cout, self.cin, 1.0, x, self.cin, env.p(w), self.cin, 0.0, out, self.cout);
        env.gpu.launch1("add_bias", rows * self.cout, &[Arg::Ptr(out), Arg::Ptr(env.p(bias)), Arg::I64(rows as i64), (self.cout as i32).into(), (self.cout as i32).into()]);
    }

    fn forward(&self, env: &Env, bsz: usize, x: u64) {
        let rows = bsz * self.g.n;
        self.lin_fwd(env, rows, x, self.ws, self.bs, self.out.ptr);
        self.lin_fwd(env, rows, x, self.wn, self.bn, self.z.ptr);
        let g = &self.g;
        env.gpu.launch1(
            "hg_agg",
            rows * self.cout,
            &[
                self.z.a(),
                g.idx.a(),
                g.hop.a(),
                g.bin.a(),
                g.rd.a(),
                self.emb(env, self.oe),
                self.emb(env, self.he),
                g.nrm.a(),
                self.out.a(),
                self.am.a(),
                (bsz as i32).into(),
                (g.n as i32).into(),
                (g.m as i32).into(),
                (self.cout as i32).into(),
            ],
        );
    }

    /// `gout`: gradient of the output; `dx`: (address, accumulate) or None.
    fn backward(&self, env: &Env, bsz: usize, x: u64, gout: u64, dx: Option<(u64, bool)>) {
        let gpu = &env.gpu;
        let g = &self.g;
        let rows = bsz * g.n;
        let (cin, cout) = (self.cin, self.cout);
        let (bi, ni, mi, ci): (Arg, Arg, Arg, Arg) = ((bsz as i32).into(), (g.n as i32).into(), (g.m as i32).into(), (cout as i32).into());
        // G = gout / (deg + 1): the gradient of lin_self(x) and of the max
        gpu.launch1("scale_rows", rows * cout, &[Arg::Ptr(gout), g.nrm.a(), self.gbuf.a(), Arg::I64(rows as i64), ni, ci]);
        gpu.launch1(
            "hg_back_dz",
            rows * cout,
            &[self.gbuf.a(), self.am.a(), g.tptr.a(), g.tn.a(), g.tm.a(), g.hop.a(), g.bin.a(), g.rd.a(), self.emb(env, self.oe), self.emb(env, self.he), self.gz.a(), bi, ni, mi, ci],
        );
        if self.oe.is_some() || self.he.is_some() {
            let nch = rows.div_ceil(ECHUNK);
            gpu.launch3(
                "hg_back_emb",
                (nch as u32, 1, 1),
                256,
                &[
                    self.gbuf.a(),
                    self.z.a(),
                    self.am.a(),
                    g.idx.a(),
                    g.hop.a(),
                    g.bin.a(),
                    g.rd.a(),
                    self.emb(env, self.oe),
                    self.emb(env, self.he),
                    env.part.a(),
                    Arg::I64(rows as i64),
                    ni,
                    mi,
                    ci,
                    (self.nb as i32).into(),
                    (ECHUNK as i32).into(),
                ],
            );
            gpu.launch1(
                "hg_emb_finish",
                (self.nb + 3) * cout,
                &[env.part.a(), (nch as i32).into(), (self.nb as i32).into(), ci, self.oe.map_or(NULL, |o| Arg::Ptr(env.g(o))), self.he.map_or(NULL, |o| Arg::Ptr(env.g(o)))],
            );
        }
        for (w, bias, d) in [(self.ws, self.bs, self.gbuf.ptr), (self.wn, self.bn, self.gz.ptr)] {
            gpu.gemm(true, false, cout, cin, rows, 1.0, d, cout, x, cin, 0.0, env.g(w), cin);
            crate::nn::colsum(env, d, None, rows, cout, 1, 1, env.g(bias), false);
        }
        if let Some((dx, acc)) = dx {
            gpu.gemm(false, false, rows, cin, cout, 1.0, self.gbuf.ptr, cout, env.p(self.ws), cin, if acc { 1.0 } else { 0.0 }, dx, cin);
            gpu.gemm(false, false, rows, cin, cout, 1.0, self.gz.ptr, cout, env.p(self.wn), cin, 1.0, dx, cin);
        }
    }
}

/// GELU with an optional residual added before it.
struct Gelu {
    p: Buf<f32>,
    y: Buf<f32>,
    gy: Buf<f32>,
    n_per: usize,
}

impl Gelu {
    fn new(b: &mut Builder, n_per: usize) -> Self {
        Gelu { p: b.act(b.bmax * n_per), y: b.act(b.bmax * n_per), gy: b.act(b.bmax * n_per), n_per }
    }
    fn forward(&self, env: &Env, bsz: usize, a: u64, res: Option<u64>) {
        let n = bsz * self.n_per;
        env.gpu.launch1("gelu_fwd", n, &[Arg::Ptr(a), res.map_or(NULL, Arg::Ptr), self.p.a(), self.y.a(), Arg::I64(n as i64)]);
    }
    /// Writes the gradient of `a` (and of the residual) into `out`.
    fn backward(&self, env: &Env, bsz: usize, out: u64) {
        let n = bsz * self.n_per;
        env.gpu.launch1("gelu_back", n, &[self.gy.a(), self.p.a(), Arg::Ptr(out), Arg::I64(n as i64)]);
    }
}

/// HealPixGraphDoubleConv.
pub struct HBlock {
    k: usize,
    cin: usize,
    cout: usize,
    sc: Option<Head>,
    c1: OConv,
    n1: GnRelu,
    g1: Gelu,
    c2: OConv,
    n2: GnRelu,
    g2: Gelu,
    /// Gradient of the residual branch (identity shortcut).
    dres: Buf<f32>,
}

fn find_groups(c: usize) -> usize {
    let mut g = c.min(8);
    while c % g != 0 {
        g -= 1;
    }
    g.max(1)
}

impl HBlock {
    fn new(b: &mut Builder, name: &str, cin: usize, cout: usize, g: Rc<HGraph>, cfg: &GnnCfg) -> Self {
        let k = g.n;
        let c1 = OConv::new(b, &format!("{name}.conv1"), cin, cout, g.clone(), cfg);
        let c2 = OConv::new(b, &format!("{name}.conv2"), cout, cout, g, cfg);
        let n1 = GnRelu::plain(b, &format!("{name}.norm1"), cout, find_groups(cout), k);
        let n2 = GnRelu::plain(b, &format!("{name}.norm2"), cout, find_groups(cout), k);
        let sc = (cin != cout).then(|| Head::new(b, &format!("{name}.shortcut"), cin, cout, k, false));
        let g1 = Gelu::new(b, k * cout);
        let g2 = Gelu::new(b, k * cout);
        let dres = b.act(if sc.is_none() { b.bmax * k * cout } else { 0 });
        HBlock { k, cin, cout, sc, c1, n1, g1, c2, n2, g2, dres }
    }

    pub fn y(&self) -> &Buf<f32> {
        &self.g2.y
    }
    pub fn gy(&self) -> &Buf<f32> {
        &self.g2.gy
    }

    fn forward(&self, env: &Env, bsz: usize, x: u64) {
        let res = match &self.sc {
            Some(s) => {
                s.forward(env, bsz, x);
                s.out.ptr
            }
            None => x,
        };
        self.c1.forward(env, bsz, x);
        self.n1.forward(env, bsz, self.c1.out.ptr);
        self.g1.forward(env, bsz, self.n1.y.ptr, None);
        self.c2.forward(env, bsz, self.g1.y.ptr);
        self.n2.forward(env, bsz, self.c2.out.ptr);
        self.g2.forward(env, bsz, self.n2.y.ptr, Some(res));
    }

    /// `gy()` holds the gradient of the output.
    fn backward(&self, env: &Env, bsz: usize, x: u64, dx: Option<(u64, bool)>) {
        let gpu = &env.gpu;
        let n = bsz * self.k * self.cout;
        // d(a2 + res) -> n2.gy, and a copy for the residual branch
        self.g2.backward(env, bsz, self.n2.gy.ptr);
        let dres = match &self.sc {
            Some(s) => s.gout.ptr,
            None => self.dres.ptr,
        };
        gpu.copy::<f32>(dres, self.n2.gy.ptr, n);
        self.n2.backward(env, bsz, self.c2.out.ptr);
        self.c2.backward(env, bsz, self.g1.y.ptr, self.n2.gy.ptr, Some((self.g1.gy.ptr, false)));
        self.g1.backward(env, bsz, self.n1.gy.ptr);
        self.n1.backward(env, bsz, self.c1.out.ptr);
        self.c1.backward(env, bsz, x, self.n1.gy.ptr, dx);
        if let Some((dxp, _)) = dx {
            match &self.sc {
                Some(s) => s.backward(env, bsz, x, Some((dxp, true))),
                None => gpu.launch1("add_into", n, &[Arg::Ptr(dxp), Arg::Ptr(dres), Arg::I64(n as i64), Arg::F32(1.0)]),
            }
        } else if let Some(s) = &self.sc {
            s.backward(env, bsz, x, None);
        }
        let _ = self.cin;
    }
}

pub struct HgnnNet {
    pub k0: usize,
    enc: Vec<HBlock>,
    down: Vec<Linear>,
    up: Vec<Linear>,
    dec: Vec<HBlock>,
    /// Decoder outputs plus the skip: value and gradient.
    sums: Vec<(Buf<f32>, Buf<f32>)>,
    sum_n: Vec<usize>,
    head: Head,
}

fn coo(geo: &Geometry, stem: &str, n_out: usize, n_in: usize) -> Result<EllHost, String> {
    let rd = |s: &str| Npy::read(geo.dir.join(format!("{stem}_{s}.npy"))).map_err(|e| format!("{e}\n(run python/export_hgnn.py)"));
    let r: Vec<usize> = rd("rows")?.to_i32().iter().map(|&v| v as usize).collect();
    let c: Vec<usize> = rd("cols")?.to_i32().iter().map(|&v| v as usize).collect();
    let v = rd("vals")?.to_f32();
    if r.iter().any(|&x| x >= n_out) || c.iter().any(|&x| x >= n_in) {
        return Err(format!("{stem}: index out of range"));
    }
    Ok(EllHost::from_triplets(n_out, n_in, &r, &c, &v))
}

pub fn build(gpu: Gpu, cfg: &ModelCfg, geo: &Geometry, bmax: usize) -> Result<(Net, Env), String> {
    let gcfg = cfg.gnn.clone().unwrap_or_else(|| serde_json::from_str("{}").unwrap());
    if gcfg.aggregation != "max" {
        return Err(format!("hgnn: aggregation {:?} is not implemented (max only)", gcfg.aggregation));
    }
    if !["gcn", "sage"].contains(&gcfg.operator.as_str()) || !["discrete", "none"].contains(&gcfg.orientation.as_str()) {
        return Err("hgnn: operator gcn|sage, orientation discrete|none".into());
    }
    if gcfg.orientation_bins == 0 || gcfg.orientation_bins > 32 {
        return Err("hgnn: 1 to 32 orientation bins".into());
    }
    let gpu_ref: &Gpu = &gpu;
    let mut b = Builder::new(gpu_ref, bmax);
    let l0 = cfg.level();
    let nl = cfg.levels;
    let f = cfg.widths();
    let mut graphs = Vec::new();
    for i in 0..nl {
        graphs.push(Rc::new(HGraph::load(gpu_ref, geo, l0 - i, &gcfg)?));
    }
    let cells: Vec<usize> = (0..nl).map(|i| 12 << (2 * (l0 - i))).collect();
    let mut enc = vec![HBlock::new(&mut b, "enc_convs.0", cfg.in_channels, f[0], graphs[0].clone(), &gcfg)];
    let mut down = Vec::new();
    for i in 0..nl - 1 {
        if cfg.down != "smooth" {
            return Err("hgnn: down \"smooth\" only".into());
        }
        let h = coo(geo, &format!("hdown_L{}_{}", l0 - i, cfg.weight_norm), cells[i + 1], cells[i])?;
        down.push(Linear::new(&mut b, &h, f[i]));
        enc.push(HBlock::new(&mut b, &format!("enc_convs.{}", i + 1), f[i], f[i + 1], graphs[i + 1].clone(), &gcfg));
    }
    let mut up = Vec::new();
    let mut dec = Vec::new();
    let mut sums = Vec::new();
    let mut sum_n = Vec::new();
    for j in 0..nl - 1 {
        let e = nl - 2 - j;
        let h = coo(geo, &format!("hup_L{}", l0 - e - 1), cells[e], cells[e + 1])?;
        up.push(Linear::new(&mut b, &h, f[e + 1]));
        dec.push(HBlock::new(&mut b, &format!("dec_convs.{j}"), f[e + 1], f[e], graphs[e].clone(), &gcfg));
        let n = cells[e] * f[e];
        sums.push((b.act(bmax * n), b.act(bmax * n)));
        sum_n.push(n);
    }
    let head = Head::new(&mut b, "out_conv", f[0], cfg.out_channels, cells[0], false);
    let specs = b.specs.clone();
    let total = b.total;
    let (scratch, scratch2, part, stat) = (b.scratch.max(1), b.scratch2.max(1), b.part.max(1024), b.stat);
    let n_params = specs.iter().map(|s| s.len).sum();
    let env = Env {
        params: gpu_ref.zeros(total),
        grads: gpu_ref.zeros(total),
        scratch: gpu_ref.zeros(scratch),
        scratch2: gpu_ref.zeros(scratch2),
        part: gpu_ref.zeros(part),
        stat: gpu_ref.zeros(stat),
        specs,
        n_params,
        gpu,
    };
    let net = HgnnNet { k0: cells[0], enc, down, up, dec, sums, sum_n, head };
    Ok((Net::hgnn(net, cfg), env))
}

impl HgnnNet {
    pub fn pred(&self) -> &Buf<f32> {
        &self.head.out
    }
    pub fn gpred(&self) -> &Buf<f32> {
        &self.head.gout
    }

    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        let nl = self.enc.len();
        self.enc[0].forward(env, bsz, x);
        for i in 0..nl - 1 {
            self.down[i].forward(env, bsz, self.enc[i].y().ptr);
            self.enc[i + 1].forward(env, bsz, self.down[i].out.ptr);
        }
        let mut y = self.enc[nl - 1].y().ptr;
        for j in 0..nl - 1 {
            let e = nl - 2 - j;
            self.up[j].forward(env, bsz, y);
            self.dec[j].forward(env, bsz, self.up[j].out.ptr);
            let n = bsz * self.sum_n[j];
            env.gpu.launch1("add2", n, &[self.dec[j].y().a(), self.enc[e].y().a(), self.sums[j].0.a(), Arg::I64(n as i64)]);
            y = self.sums[j].0.ptr;
        }
        self.head.forward(env, bsz, y);
    }

    pub fn backward(&self, env: &Env, bsz: usize, x: u64) {
        let gpu = &env.gpu;
        let nl = self.enc.len();
        let (y_last, gy_last) = if nl > 1 { (self.sums[nl - 2].0.ptr, self.sums[nl - 2].1.ptr) } else { (self.enc[0].y().ptr, self.enc[0].gy().ptr) };
        self.head.backward(env, bsz, y_last, Some((gy_last, false)));
        for j in (0..nl - 1).rev() {
            let e = nl - 2 - j;
            let n = bsz * self.sum_n[j];
            // the sum's gradient goes to the decoder block and to the skip (first contribution: copy)
            gpu.copy::<f32>(self.dec[j].gy().ptr, self.sums[j].1.ptr, n);
            gpu.copy::<f32>(self.enc[e].gy().ptr, self.sums[j].1.ptr, n);
            self.dec[j].backward(env, bsz, self.up[j].out.ptr, Some((self.up[j].gout.ptr, false)));
            let gy_in = if j == 0 { self.enc[nl - 1].gy().ptr } else { self.sums[j - 1].1.ptr };
            self.up[j].backward(env, bsz, gy_in, false);
        }
        for i in (0..nl - 1).rev() {
            self.enc[i + 1].backward(env, bsz, self.down[i].out.ptr, Some((self.down[i].gout.ptr, false)));
            self.down[i].backward(env, bsz, self.enc[i].gy().ptr, true);
        }
        self.enc[0].backward(env, bsz, x, None);
    }
}
