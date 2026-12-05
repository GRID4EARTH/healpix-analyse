//! The U-Nets: one skeleton (encoder of double blocks and down-sampling,
//! decoder of up-sampling, concatenation with the skip and double blocks,
//! 1x1 head) for the four families.
//!
//! * heal: `UNetHA` of egu_recon.py / unet_ha.py: SharedGaugeConv (HealPixConv
//!   geometry, one kernel shared by the G gauges) -> GroupNorm -> ReLU, twice;
//!   HealPixDown (smooth / maxpool) and HealPixUp; decoder input
//!   `cat([up(y), skip])`.
//! * gcn, gat: the same skeleton with HealPixGCN / HealPixGAT double blocks
//!   (`FusedGraphDoubleConv`, GroupNorm with 4 groups).
//! * flat: `UNetSST_FlatRect` (Healpix_UNET) on the `(4 nside - 1) x 8 nside`
//!   ring grid: periodic-longitude Conv2d (no bias) -> GroupNorm -> ReLU,
//!   twice; MaxPool2d(2); bilinear upsampling to the skip size; decoder input
//!   `cat([skip, up(y)])`; HEALPix <-> grid transforms around it.

use crate::config::ModelCfg;
use crate::geometry::{self, Geometry};
use crate::gpu::{Arg, Buf, Gpu};
use crate::nn::{Builder, Down, EllDev, Env, Gat, Gcn, GnRelu, Head, Linear, MaxPool, TapConv};
use std::rc::Rc;

pub enum Op {
    Tap(TapConv),
    Gcn(Gcn),
    Gat(Gat),
}

impl Op {
    fn out(&self) -> &Buf<f32> {
        match self {
            Op::Tap(o) => &o.out,
            Op::Gcn(o) => &o.out,
            Op::Gat(o) => &o.out,
        }
    }
    fn forward(&self, env: &Env, bsz: usize, inputs: &[u64]) {
        match self {
            Op::Tap(o) => o.forward(env, bsz, inputs),
            Op::Gcn(o) => o.forward(env, bsz, inputs),
            Op::Gat(o) => o.forward(env, bsz, inputs),
        }
    }
    fn backward(&self, env: &Env, bsz: usize, inputs: &[u64], g_out: u64, dinputs: &[Option<(u64, bool)>]) {
        match self {
            Op::Tap(o) => o.backward(env, bsz, inputs, g_out, dinputs),
            Op::Gcn(o) => o.backward(env, bsz, inputs, g_out, dinputs),
            Op::Gat(o) => o.backward(env, bsz, inputs, g_out, dinputs),
        }
    }
}

/// (op -> GroupNorm -> ReLU) x 2.
pub struct Block {
    op1: Op,
    n1: GnRelu,
    op2: Op,
    n2: GnRelu,
}

impl Block {
    pub fn y(&self) -> &Buf<f32> {
        &self.n2.y
    }
    pub fn gy(&self) -> &Buf<f32> {
        &self.n2.gy
    }
    pub fn c_out(&self) -> usize {
        self.n2.c
    }
    fn forward(&self, env: &Env, bsz: usize, inputs: &[u64]) {
        self.op1.forward(env, bsz, inputs);
        self.n1.forward(env, bsz, self.op1.out().ptr);
        self.op2.forward(env, bsz, &[self.n1.y.ptr]);
        self.n2.forward(env, bsz, self.op2.out().ptr);
    }
    /// `gy()` holds the gradient of the output.
    fn backward(&self, env: &Env, bsz: usize, inputs: &[u64], dinputs: &[Option<(u64, bool)>]) {
        self.n2.backward(env, bsz, self.op2.out().ptr);
        self.op2.backward(env, bsz, &[self.n1.y.ptr], self.n2.gy.ptr, &[Some((self.n1.gy.ptr, false))]);
        self.n1.backward(env, bsz, self.op1.out().ptr);
        self.op1.backward(env, bsz, inputs, self.n1.gy.ptr, dinputs);
    }
}

/// healpix-analyse `unet_ha._groups`: the largest divisor of c that is <= 8.
fn groups_heal(c: usize) -> usize {
    let mut g = c.min(8);
    while c % g != 0 {
        g -= 1;
    }
    g
}

/// 4, halved until it divides c (FusedGraphDoubleConv).
fn groups_graph(c: usize) -> usize {
    let mut g = 4;
    while g > 1 && c % g != 0 {
        g /= 2;
    }
    g
}

/// min(8, c), halved until it divides c (DoubleConv2D).
fn groups_flat(c: usize) -> usize {
    let mut g = 8.min(c);
    while g > 1 && c % g != 0 {
        g /= 2;
    }
    g.max(1)
}

fn default_heads(c: usize) -> usize {
    (1..=4.min(c)).rev().find(|h| c % h == 0).unwrap_or(1)
}

pub struct UNet {
    pub family: String,
    pub cfg: ModelCfg,
    /// Cells of the input / output maps (12 nside^2).
    pub k0: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    enc: Vec<Block>,
    down: Vec<Down>,
    up: Vec<Linear>,
    dec: Vec<Block>,
    head: Head,
    /// Flat family: HEALPix -> grid (inputs) and grid -> HEALPix (output).
    to_grid: Option<Linear>,
    to_nest: Option<Linear>,
}

/// Builds the model, its parameters and the shared buffers.
pub fn build_unet(gpu: Gpu, cfg: &ModelCfg, geo: &Geometry, bmax: usize) -> Result<(Net, Env), String> {
    let gpu_ref: &Gpu = &gpu;
    let mut b = Builder::new(gpu_ref, bmax);
    let fam = cfg.family.as_str();
    let l0 = cfg.level();
    let nl = cfg.levels;
    if nl < 1 || nl > l0 + 1 {
        return Err(format!("levels = {nl} does not fit nside = {}", cfg.nside));
    }
    let f = cfg.widths();
    let cin = cfg.in_channels;
    let k0 = 12 * cfg.nside * cfg.nside;
    let flat = fam == "flat";
    let g = if fam == "heal" { cfg.gauges } else { 1 };
    if !["heal", "gcn", "gat", "flat"].contains(&fam) {
        return Err(format!("unknown family {fam}"));
    }
    if !["smooth", "maxpool"].contains(&cfg.down.as_str()) {
        return Err(format!("unknown down mode {}", cfg.down));
    }
    let sizes = geometry::flat_sizes(cfg.nside, nl);
    // cells per level
    let cells: Vec<usize> = (0..nl).map(|i| if flat { sizes[i].0 * sizes[i].1 } else { 12 << (2 * (l0 - i)) }).collect();

    // shared graph buffers per level
    let mut graphs: Vec<Option<(Rc<EllDev>, Rc<Buf<i32>>, Rc<Buf<i32>>)>> = Vec::new();
    for i in 0..nl {
        if fam == "gcn" || fam == "gat" {
            let (idx, rev) = geo.graph(l0 - i)?;
            let a = Rc::new(EllDev::new(gpu_ref, &geometry::gcn_ell(&idx)));
            graphs.push(Some((a, Rc::new(gpu_ref.upload(&idx)), Rc::new(gpu_ref.upload(&rev)))));
        } else {
            graphs.push(None);
        }
    }

    let block = |b: &mut Builder, name: &str, i: usize, parts: &[usize], cout: usize| -> Result<Block, String> {
        let k = cells[i];
        match fam {
            "heal" => {
                let st = geo.conv(l0 - i, cfg.kernel, g, &cfg.gauge_type)?;
                let c1 = TapConv::new(b, &format!("{name}.c1.weight"), parts, cout, &st, None);
                let n1 = GnRelu::new(b, &format!("{name}.n1"), g * cout, groups_heal(g * cout), k);
                let c2 = TapConv::new(b, &format!("{name}.c2.weight"), &[g * cout], cout, &st, None);
                let n2 = GnRelu::new(b, &format!("{name}.n2"), g * cout, groups_heal(g * cout), k);
                Ok(Block { op1: Op::Tap(c1), n1, op2: Op::Tap(c2), n2 })
            }
            "gcn" => {
                let (a, _, _) = graphs[i].clone().unwrap();
                let l1 = Gcn::new(b, &format!("{name}.l1"), parts, cout, k, a.clone());
                let n1 = GnRelu::new(b, &format!("{name}.n1"), cout, groups_graph(cout), k);
                let l2 = Gcn::new(b, &format!("{name}.l2"), &[cout], cout, k, a);
                let n2 = GnRelu::new(b, &format!("{name}.n2"), cout, groups_graph(cout), k);
                Ok(Block { op1: Op::Gcn(l1), n1, op2: Op::Gcn(l2), n2 })
            }
            "gat" => {
                let (_, idx, rev) = graphs[i].clone().unwrap();
                let heads = cfg.gat_heads.unwrap_or_else(|| default_heads(cout));
                if cout % heads != 0 {
                    return Err(format!("gat_heads = {heads} must divide {cout}"));
                }
                let l1 = Gat::new(b, &format!("{name}.l1"), parts, cout, heads, k, idx.clone(), rev.clone());
                let n1 = GnRelu::new(b, &format!("{name}.n1"), cout, groups_graph(cout), k);
                let l2 = Gat::new(b, &format!("{name}.l2"), &[cout], cout, heads, k, idx, rev);
                let n2 = GnRelu::new(b, &format!("{name}.n2"), cout, groups_graph(cout), k);
                Ok(Block { op1: Op::Gat(l1), n1, op2: Op::Gat(l2), n2 })
            }
            _ => {
                let (h, w) = sizes[i];
                let st = geometry::flat_stencil(h, w, cfg.kernel);
                let c1 = TapConv::new(b, &format!("{name}.net.0.conv.weight"), parts, cout, &st, Some(cfg.kernel));
                let n1 = GnRelu::new(b, &format!("{name}.net.1"), cout, groups_flat(cout), k);
                let c2 = TapConv::new(b, &format!("{name}.net.3.conv.weight"), &[cout], cout, &st, Some(cfg.kernel));
                let n2 = GnRelu::new(b, &format!("{name}.net.4"), cout, groups_flat(cout), k);
                Ok(Block { op1: Op::Tap(c1), n1, op2: Op::Tap(c2), n2 })
            }
        }
    };

    // the state_dict names of the PyTorch models
    let (enc_name, dec_name): (Box<dyn Fn(usize) -> String>, Box<dyn Fn(usize) -> String>) = if flat {
        (Box::new(|i| if i == 0 { "inner.inc".to_string() } else { format!("inner.downs.{}.conv", i - 1) }), Box::new(|j| format!("inner.ups.{j}.conv")))
    } else {
        (Box::new(|i| format!("enc.{i}")), Box::new(|j| format!("dec.{j}")))
    };

    let to_grid = if flat {
        let (tg, _) = geo.flat_transforms(cfg.nside)?;
        Some(Linear::new(&mut b, &tg, cin))
    } else {
        None
    };

    // encoder
    let mut enc = Vec::new();
    let mut down = Vec::new();
    enc.push(block(&mut b, &enc_name(0), 0, &[cin], f[0])?);
    for i in 0..nl - 1 {
        let c = enc[i].c_out();
        let d = if flat {
            let (h, w) = sizes[i];
            Down::Max(MaxPool::new(&mut b, &geometry::flat_pool_children(h, w), h * w, c))
        } else if cfg.down == "maxpool" {
            Down::Max(MaxPool::new(&mut b, &geometry::nested_children(l0 - i), cells[i], c))
        } else {
            Down::Smooth(Linear::new(&mut b, &geo.down_smooth(l0 - i, &cfg.weight_norm)?, c))
        };
        down.push(d);
        enc.push(block(&mut b, &enc_name(i + 1), i + 1, &[c], f[i + 1])?);
    }
    // decoder
    let mut up = Vec::new();
    let mut dec = Vec::new();
    let mut cy = enc[nl - 1].c_out();
    for j in 0..nl - 1 {
        let i = nl - 2 - j;
        let op = if flat {
            let (hi, wi) = sizes[i + 1];
            let (ho, wo) = sizes[i];
            geometry::bilinear(hi, wi, ho, wo)
        } else {
            geo.up(l0 - i - 1, &cfg.weight_norm)?
        };
        up.push(Linear::new(&mut b, &op, cy));
        let cs = enc[i].c_out();
        let parts = if flat { vec![cs, cy] } else { vec![cy, cs] };
        let blk = block(&mut b, &dec_name(j), i, &parts, f[i])?;
        cy = blk.c_out();
        dec.push(blk);
    }
    let head = Head::new(&mut b, if flat { "inner.outc" } else { "head" }, cy, cfg.out_channels, cells[0], flat);
    let to_nest = if flat {
        let (_, tn) = geo.flat_transforms(cfg.nside)?;
        Some(Linear::new(&mut b, &tn, cfg.out_channels))
    } else {
        None
    };

    let specs = b.specs.clone();
    let total = b.total;
    let (scratch, scratch2, part, stat) = (b.scratch, b.scratch2, b.part.max(1024), b.stat);
    let n_params = specs.iter().map(|s| s.len).sum();
    let params = gpu_ref.zeros::<f32>(total);
    let grads = gpu_ref.zeros::<f32>(total);
    let scratch = gpu_ref.zeros::<f32>(scratch);
    let scratch2 = gpu_ref.zeros::<f32>(scratch2);
    let part = gpu_ref.zeros::<f32>(part);
    let stat = gpu_ref.zeros::<f32>(stat);
    let net = UNet { family: fam.to_string(), cfg: cfg.clone(), k0, in_channels: cin, out_channels: cfg.out_channels, enc, down, up, dec, head, to_grid, to_nest };
    let env = Env { gpu, params, grads, scratch, scratch2, part, stat, specs, n_params };
    Ok((Net::unet(net), env))
}

impl UNet {
    /// Prediction buffer `[B*K0, O]`.
    pub fn pred(&self) -> &Buf<f32> {
        match &self.to_nest {
            Some(t) => &t.out,
            None => &self.head.out,
        }
    }

    /// Gradient of the prediction (filled by the loss).
    pub fn gpred(&self) -> &Buf<f32> {
        match &self.to_nest {
            Some(t) => &t.gout,
            None => &self.head.gout,
        }
    }

    /// x: `[B*K0, Cin]` channel-last.
    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        let gpu = &env.gpu;
        let x0 = match &self.to_grid {
            Some(t) => {
                t.forward(env, bsz, x);
                t.out.ptr
            }
            None => x,
        };
        let nl = self.enc.len();
        self.enc[0].forward(env, bsz, &[x0]);
        for i in 0..nl - 1 {
            self.down[i].forward(env, bsz, self.enc[i].y().ptr);
            self.enc[i + 1].forward(env, bsz, &[self.down[i].out().ptr]);
        }
        let flat = self.to_nest.is_some();
        let mut y = self.enc[nl - 1].y().ptr;
        for j in 0..nl - 1 {
            let i = nl - 2 - j;
            self.up[j].forward(env, bsz, y);
            let (u, s) = (self.up[j].out.ptr, self.enc[i].y().ptr);
            self.dec[j].forward(env, bsz, &if flat { [s, u] } else { [u, s] });
            y = self.dec[j].y().ptr;
        }
        self.head.forward(env, bsz, y);
        if let (Some(tn), Some(tg)) = (&self.to_nest, &self.to_grid) {
            let rows_grid = bsz * tg.fwd.n_out;
            if let Some(ch) = self.cfg.flat_identity_channel {
                gpu.launch1("axpy_col", rows_grid, &[self.head.out.a(), (self.out_channels as i32).into(), tg.out.a(), (self.in_channels as i32).into(), (ch as i32).into(), Arg::I64(rows_grid as i64), Arg::F32(1.0)]);
            }
            tn.forward(env, bsz, self.head.out.ptr);
            if let Some(ch) = self.cfg.flat_identity_channel {
                let rows = bsz * self.k0;
                gpu.launch1("axpy_col", rows, &[tn.out.a(), (self.out_channels as i32).into(), Arg::Ptr(x), (self.in_channels as i32).into(), (ch as i32).into(), Arg::I64(rows as i64), Arg::F32(-1.0)]);
            }
        }
    }

    /// Gradients of every parameter from `gpred()`; the forward must have run
    /// on the same batch.
    pub fn backward(&self, env: &Env, bsz: usize, x: u64) {
        if let Some(tn) = &self.to_nest {
            tn.backward(env, bsz, self.head.gout.ptr, false);
        }
        let nl = self.enc.len();
        let flat = self.to_nest.is_some();
        let x0 = self.to_grid.as_ref().map_or(x, |t| t.out.ptr);
        let y_last = if nl > 1 { self.dec[nl - 2].y().ptr } else { self.enc[0].y().ptr };
        let gy_last = if nl > 1 { self.dec[nl - 2].gy().ptr } else { self.enc[0].gy().ptr };
        self.head.backward(env, bsz, y_last, Some((gy_last, false)));
        for j in (0..nl - 1).rev() {
            let i = nl - 2 - j;
            let (u, s) = (self.up[j].out.ptr, self.enc[i].y().ptr);
            let (gu, gs) = (Some((self.up[j].gout.ptr, false)), Some((self.enc[i].gy().ptr, false)));
            if flat {
                self.dec[j].backward(env, bsz, &[s, u], &[gs, gu]);
            } else {
                self.dec[j].backward(env, bsz, &[u, s], &[gu, gs]);
            }
            let gy_in = if j == 0 { self.enc[nl - 1].gy().ptr } else { self.dec[j - 1].gy().ptr };
            self.up[j].backward(env, bsz, gy_in, false);
        }
        for i in (0..nl - 1).rev() {
            self.enc[i + 1].backward(env, bsz, &[self.down[i].out().ptr], &[Some((self.down[i].gout().ptr, false))]);
            self.down[i].backward(env, bsz, self.enc[i].gy().ptr, true);
        }
        self.enc[0].backward(env, bsz, &[x0], &[None]);
    }
}

enum Body {
    UNet(UNet),
    Hgnn(crate::hgnn::HgnnNet),
}

/// Any of the models, with what the training loop needs.
pub struct Net {
    pub family: String,
    pub cfg: ModelCfg,
    pub k0: usize,
    pub in_channels: usize,
    pub out_channels: usize,
    body: Body,
}

impl Net {
    fn unet(u: UNet) -> Self {
        Net { family: u.family.clone(), cfg: u.cfg.clone(), k0: u.k0, in_channels: u.in_channels, out_channels: u.out_channels, body: Body::UNet(u) }
    }

    pub fn hgnn(h: crate::hgnn::HgnnNet, cfg: &ModelCfg) -> Self {
        Net { family: "hgnn".into(), cfg: cfg.clone(), k0: h.k0, in_channels: cfg.in_channels, out_channels: cfg.out_channels, body: Body::Hgnn(h) }
    }

    pub fn pred(&self) -> &Buf<f32> {
        match &self.body {
            Body::UNet(u) => u.pred(),
            Body::Hgnn(h) => h.pred(),
        }
    }

    pub fn gpred(&self) -> &Buf<f32> {
        match &self.body {
            Body::UNet(u) => u.gpred(),
            Body::Hgnn(h) => h.gpred(),
        }
    }

    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        match &self.body {
            Body::UNet(u) => u.forward(env, bsz, x),
            Body::Hgnn(h) => h.forward(env, bsz, x),
        }
    }

    pub fn backward(&self, env: &Env, bsz: usize, x: u64) {
        match &self.body {
            Body::UNet(u) => u.backward(env, bsz, x),
            Body::Hgnn(h) => h.backward(env, bsz, x),
        }
    }
}

/// Builds the model, its parameters and the shared buffers.
pub fn build(gpu: Gpu, cfg: &ModelCfg, geo: &Geometry, bmax: usize) -> Result<(Net, Env), String> {
    if cfg.family == "hgnn" {
        crate::hgnn::build(gpu, cfg, geo, bmax)
    } else {
        build_unet(gpu, cfg, geo, bmax)
    }
}
