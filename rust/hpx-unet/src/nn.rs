//! Layers with hand-written forward and backward passes.
//!
//! Activations are channel-last `[B * K, C]` (see `kernels.cu`).  Every layer
//! allocates, once, the buffers of its outputs (and of their gradients) for
//! the largest batch; the parameters and their gradients live in two flat
//! buffers (one fused Adam kernel), addressed by offsets.

use crate::gpu::{Arg, Buf, Gpu, NULL};

/// Torch layout of a parameter, and how it maps to the layout used here.
#[derive(Clone, Debug)]
pub enum Layout {
    /// Same memory order.
    Same,
    /// Torch `[G=1, Cin, Cout, P]` (HealPixConv) -> `[Cin, P * Cout]`.
    TapHeal { cin: usize, cout: usize, p: usize },
    /// Torch `[Cout, Cin, k, k]` (Conv2d) -> `[Cin, P * Cout]`, `p = dh * k + dw`.
    TapFlat { cin: usize, cout: usize, k: usize },
    /// Torch `[H, Cin, D]` (HealPixGAT.weight) -> `[Cin, H * D]`.
    Gat { h: usize, cin: usize, d: usize },
}

impl Layout {
    /// Torch-ordered values -> internal order.
    pub fn to_internal(&self, t: &[f32]) -> Vec<f32> {
        match *self {
            Layout::Same => t.to_vec(),
            Layout::TapHeal { cin, cout, p } => {
                let mut o = vec![0.0; t.len()];
                for c in 0..cin {
                    for co in 0..cout {
                        for q in 0..p {
                            o[c * p * cout + q * cout + co] = t[(c * cout + co) * p + q];
                        }
                    }
                }
                o
            }
            Layout::TapFlat { cin, cout, k } => {
                let p = k * k;
                let mut o = vec![0.0; t.len()];
                for co in 0..cout {
                    for c in 0..cin {
                        for q in 0..p {
                            o[c * p * cout + q * cout + co] = t[(co * cin + c) * p + q];
                        }
                    }
                }
                o
            }
            Layout::Gat { h, cin, d } => {
                let mut o = vec![0.0; t.len()];
                for hh in 0..h {
                    for c in 0..cin {
                        for dd in 0..d {
                            o[c * h * d + hh * d + dd] = t[(hh * cin + c) * d + dd];
                        }
                    }
                }
                o
            }
        }
    }

    /// Internal order -> torch order.
    pub fn to_torch(&self, v: &[f32]) -> Vec<f32> {
        match *self {
            Layout::Same => v.to_vec(),
            Layout::TapHeal { cin, cout, p } => {
                let mut o = vec![0.0; v.len()];
                for c in 0..cin {
                    for co in 0..cout {
                        for q in 0..p {
                            o[(c * cout + co) * p + q] = v[c * p * cout + q * cout + co];
                        }
                    }
                }
                o
            }
            Layout::TapFlat { cin, cout, k } => {
                let p = k * k;
                let mut o = vec![0.0; v.len()];
                for co in 0..cout {
                    for c in 0..cin {
                        for q in 0..p {
                            o[(co * cin + c) * p + q] = v[c * p * cout + q * cout + co];
                        }
                    }
                }
                o
            }
            Layout::Gat { h, cin, d } => {
                let mut o = vec![0.0; v.len()];
                for hh in 0..h {
                    for c in 0..cin {
                        for dd in 0..d {
                            o[(hh * cin + c) * d + dd] = v[c * h * d + hh * d + dd];
                        }
                    }
                }
                o
            }
        }
    }
}

/// Initial distribution of a parameter (torch's defaults of each layer).
#[derive(Clone, Debug)]
pub enum Init {
    Uniform(f32),
    Normal(f32),
    Const(f32),
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    /// The `state_dict` key of the PyTorch model.
    pub name: String,
    /// Torch shape.
    pub shape: Vec<usize>,
    pub layout: Layout,
    pub init: Init,
    pub offset: usize,
    pub len: usize,
}

/// Collects parameters and scratch needs while the model is built.
pub struct Builder<'a> {
    pub gpu: &'a Gpu,
    pub bmax: usize,
    pub specs: Vec<ParamSpec>,
    pub total: usize,
    pub scratch: usize,
    pub scratch2: usize,
    pub part: usize,
    pub stat: usize,
}

impl<'a> Builder<'a> {
    pub fn new(gpu: &'a Gpu, bmax: usize) -> Self {
        Builder { gpu, bmax, specs: Vec::new(), total: 0, scratch: 0, scratch2: 0, part: 0, stat: 0 }
    }

    pub fn param(&mut self, name: &str, shape: &[usize], layout: Layout, init: Init) -> usize {
        let len: usize = shape.iter().product();
        // 16-float alignment (64 bytes) for every parameter
        let off = self.total.div_ceil(16) * 16;
        self.total = off + len;
        self.specs.push(ParamSpec { name: name.to_string(), shape: shape.to_vec(), layout, init, offset: off, len });
        off
    }

    pub fn act(&self, n: usize) -> Buf<f32> {
        self.gpu.zeros(n)
    }
}

/// Parameters, gradients and shared scratch buffers.
pub struct Env {
    pub gpu: Gpu,
    pub params: Buf<f32>,
    pub grads: Buf<f32>,
    pub scratch: Buf<f32>,
    pub scratch2: Buf<f32>,
    pub part: Buf<f32>,
    pub stat: Buf<f32>,
    pub specs: Vec<ParamSpec>,
    pub n_params: usize,
}

impl Env {
    pub fn p(&self, off: usize) -> u64 {
        self.params.at(off)
    }
    pub fn g(&self, off: usize) -> u64 {
        self.grads.at(off)
    }
}

/// Rows per partial-sum chunk of the channel reductions.
const CHUNK: usize = 128;

fn n_chunks(k: usize) -> usize {
    k.div_ceil(CHUNK)
}

/// `out[c] (+)= sum_r A[r, c] (* S[r, c / D])`.
#[allow(clippy::too_many_arguments)]
pub fn colsum(env: &Env, a: u64, s: Option<u64>, rows: usize, c: usize, h: usize, d: usize, out: u64, accumulate: bool) {
    let nch = n_chunks(rows);
    let gpu = &env.gpu;
    gpu.launch3(
        "colsum_partial",
        (nch as u32, 1, 1),
        256,
        &[Arg::Ptr(a), s.map_or(NULL, Arg::Ptr), env.part.a(), Arg::I64(rows as i64), (c as i32).into(), (h as i32).into(), (d as i32).into(), (CHUNK as i32).into()],
    );
    gpu.launch1("colsum_finish", c, &[env.part.a(), Arg::Ptr(out), (nch as i32).into(), (c as i32).into(), (accumulate as i32).into()]);
}

fn colsum_need(rows: usize, c: usize) -> usize {
    n_chunks(rows) * c
}

// ---------------------------------------------------------------------------
// Tap convolution: x [B*Kin, Cin] -> [B*K, G*Cout]
// ---------------------------------------------------------------------------

/// Stencil of a tap convolution: `idx, w [P, J, G, K]`.
pub struct Stencil {
    pub p: usize,
    pub j: usize,
    pub g: usize,
    pub k: usize,
    pub k_in: usize,
    pub idx: Vec<i32>,
    pub w: Vec<f32>,
}

impl Stencil {
    /// The transposed map (CSR, rows `(p, j)`, columns `k * G + g`).
    fn transpose(&self) -> (Vec<i32>, Vec<i32>, Vec<f32>) {
        let (p, jj, g, k, kin) = (self.p, self.j, self.g, self.k, self.k_in);
        let rows = p * kin;
        let mut count = vec![0i32; rows + 1];
        for pp in 0..p {
            for q in 0..jj {
                for gg in 0..g {
                    for kk in 0..k {
                        let e = ((pp * jj + q) * g + gg) * k + kk;
                        if self.w[e] != 0.0 {
                            count[pp * kin + self.idx[e] as usize + 1] += 1;
                        }
                    }
                }
            }
        }
        for r in 0..rows {
            count[r + 1] += count[r];
        }
        let nnz = count[rows] as usize;
        let mut fill = count.clone();
        let mut col = vec![0i32; nnz];
        let mut val = vec![0f32; nnz];
        for pp in 0..p {
            for kk in 0..k {
                for gg in 0..g {
                    for q in 0..jj {
                        let e = ((pp * jj + q) * g + gg) * k + kk;
                        if self.w[e] != 0.0 {
                            let r = pp * kin + self.idx[e] as usize;
                            let s = fill[r] as usize;
                            col[s] = (kk * g + gg) as i32;
                            val[s] = self.w[e];
                            fill[r] += 1;
                        }
                    }
                }
            }
        }
        (count, col, val)
    }
}

pub struct TapConv {
    pub parts: Vec<usize>,
    pub cin: usize,
    pub cout: usize,
    p: usize,
    j: usize,
    pub g: usize,
    pub k: usize,
    k_in: usize,
    pub w_off: usize,
    idx: Buf<i32>,
    w: Buf<f32>,
    t_ptr: Buf<i32>,
    t_col: Buf<i32>,
    t_val: Buf<f32>,
    /// Output `[Bmax*K, G*Cout]`.
    pub out: Buf<f32>,
}

impl TapConv {
    /// `parts`: channel counts of the concatenated inputs.
    pub fn new(b: &mut Builder, name: &str, parts: &[usize], cout: usize, st: &Stencil, layout_flat: Option<usize>) -> Self {
        let cin: usize = parts.iter().sum();
        let (p, j, g, k, k_in) = (st.p, st.j, st.g, st.k, st.k_in);
        let (shape, layout, bound) = match layout_flat {
            None => {
                // HealPixConv: kaiming_uniform_(a=0, fan_in, relu) on the [G*Cin, Cout*P] view
                (vec![1, cin, cout, p], Layout::TapHeal { cin, cout, p }, (6.0 / (cout * p) as f32).sqrt())
            }
            Some(ks) => {
                // nn.Conv2d default: kaiming_uniform_(a=sqrt 5) -> bound 1/sqrt(fan_in)
                (vec![cout, cin, ks, ks], Layout::TapFlat { cin, cout, k: ks }, 1.0 / ((cin * p) as f32).sqrt())
            }
        };
        let w_off = b.param(name, &shape, layout, Init::Uniform(bound));
        let (tp, tc, tv) = st.transpose();
        let gpu = b.gpu;
        b.scratch = b.scratch.max(b.bmax * k_in * p * cout);
        TapConv {
            parts: parts.to_vec(),
            cin,
            cout,
            p,
            j,
            g,
            k,
            k_in,
            w_off,
            idx: gpu.upload(&st.idx),
            w: gpu.upload(&st.w),
            t_ptr: gpu.upload(&tp),
            t_col: gpu.upload(&tc),
            t_val: gpu.upload(&tv),
            out: b.act(b.bmax * k * g * cout),
        }
    }

    pub fn c_out(&self) -> usize {
        self.g * self.cout
    }

    /// `inputs`: addresses of the parts (`[B*Kin, C_i]` each).
    pub fn forward(&self, env: &Env, bsz: usize, inputs: &[u64]) {
        let gpu = &env.gpu;
        let pc = self.p * self.cout;
        let rows = bsz * self.k_in;
        let mut c0 = 0;
        for (i, (&x, &ci)) in inputs.iter().zip(&self.parts).enumerate() {
            gpu.gemm(false, false, rows, pc, ci, 1.0, x, ci, env.p(self.w_off + c0 * pc), pc, if i == 0 { 0.0 } else { 1.0 }, env.scratch.ptr, pc);
            c0 += ci;
        }
        let v4 = self.cout % 4 == 0;
        let n = bsz * self.k * self.g * self.cout / if v4 { 4 } else { 1 };
        gpu.launch1(
            if v4 { "tap_gather4" } else { "tap_gather" },
            n,
            &[env.scratch.a(), self.idx.a(), self.w.a(), self.out.a(), (bsz as i32).into(), (self.k as i32).into(), (self.k_in as i32).into(), (self.p as i32).into(), (self.j as i32).into(), (self.g as i32).into(), (self.cout as i32).into()],
        );
    }

    /// `g_out`: gradient of the output; `dinputs[i]`: (address, accumulate) or None.
    pub fn backward(&self, env: &Env, bsz: usize, inputs: &[u64], g_out: u64, dinputs: &[Option<(u64, bool)>]) {
        let gpu = &env.gpu;
        let pc = self.p * self.cout;
        let rows = bsz * self.k_in;
        let v4 = self.cout % 4 == 0;
        gpu.launch1(
            if v4 { "tap_scatter4" } else { "tap_scatter" },
            rows * pc / if v4 { 4 } else { 1 },
            &[Arg::Ptr(g_out), self.t_ptr.a(), self.t_col.a(), self.t_val.a(), env.scratch.a(), (bsz as i32).into(), (self.k as i32).into(), (self.k_in as i32).into(), (self.p as i32).into(), (self.g as i32).into(), (self.cout as i32).into()],
        );
        let mut c0 = 0;
        for (i, (&x, &ci)) in inputs.iter().zip(&self.parts).enumerate() {
            let woff = self.w_off + c0 * pc;
            gpu.gemm(true, false, ci, pc, rows, 1.0, x, ci, env.scratch.ptr, pc, 0.0, env.g(woff), pc);
            if let Some((dx, acc)) = dinputs[i] {
                gpu.gemm(false, true, rows, ci, pc, 1.0, env.scratch.ptr, pc, env.p(woff), pc, if acc { 1.0 } else { 0.0 }, dx, ci);
            }
            c0 += ci;
        }
    }
}

// ---------------------------------------------------------------------------
// GroupNorm + ReLU (in the double blocks)
// ---------------------------------------------------------------------------
pub struct GnRelu {
    pub c: usize,
    pub groups: usize,
    pub k: usize,
    gamma: usize,
    beta: usize,
    mean: Buf<f32>,
    rstd: Buf<f32>,
    pub y: Buf<f32>,
    /// Gradient of `y`, turned in place into the gradient of the input.
    pub gy: Buf<f32>,
    /// ReLU after the affine map (false: plain GroupNorm).
    pub relu: bool,
}

impl GnRelu {
    /// GroupNorm without activation.
    pub fn plain(b: &mut Builder, name: &str, c: usize, groups: usize, k: usize) -> Self {
        let mut g = Self::new(b, name, c, groups, k);
        g.relu = false;
        g
    }

    pub fn new(b: &mut Builder, name: &str, c: usize, groups: usize, k: usize) -> Self {
        let gamma = b.param(&format!("{name}.weight"), &[c], Layout::Same, Init::Const(1.0));
        let beta = b.param(&format!("{name}.bias"), &[c], Layout::Same, Init::Const(0.0));
        b.part = b.part.max(b.bmax * n_chunks(k) * c * 2);
        b.stat = b.stat.max(b.bmax * c * 2 + b.bmax * groups * 2);
        GnRelu {
            c,
            groups,
            k,
            gamma,
            beta,
            mean: b.act(b.bmax * groups),
            rstd: b.act(b.bmax * groups),
            y: b.act(b.bmax * k * c),
            gy: b.act(b.bmax * k * c),
            relu: true,
        }
    }

    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        let gpu = &env.gpu;
        let nch = n_chunks(self.k);
        let (k, c, g): (Arg, Arg, Arg) = ((self.k as i32).into(), (self.c as i32).into(), (self.groups as i32).into());
        gpu.launch3("gn_partial", (nch as u32, bsz as u32, 1), 256, &[Arg::Ptr(x), env.part.a(), k.into(), c.into(), (CHUNK as i32).into()]);
        gpu.launch3("gn_finalize_blk", ((bsz * self.groups) as u32, 1, 1), 256, &[env.part.a(), self.mean.a(), self.rstd.a(), (nch as i32).into(), c, g, k, Arg::F32(1e-5)]);
        gpu.launch1(
            "gn_apply_relu",
            bsz * self.k * self.c,
            &[Arg::Ptr(x), Arg::Ptr(env.p(self.gamma)), Arg::Ptr(env.p(self.beta)), self.mean.a(), self.rstd.a(), self.y.a(), (bsz as i32).into(), k, c, g, (self.relu as i32).into()],
        );
    }

    /// Turns `gy` (gradient of the output) into the gradient of the input `x`.
    pub fn backward(&self, env: &Env, bsz: usize, x: u64) {
        let gpu = &env.gpu;
        let nch = n_chunks(self.k);
        let (k, c, g): (Arg, Arg, Arg) = ((self.k as i32).into(), (self.c as i32).into(), (self.groups as i32).into());
        gpu.launch3(
            "gn_back_partial",
            (nch as u32, bsz as u32, 1),
            256,
            &[self.gy.a(), self.y.a(), Arg::Ptr(x), self.mean.a(), self.rstd.a(), env.part.a(), k, c, g, (CHUNK as i32).into(), (self.relu as i32).into()],
        );
        let s = env.stat.ptr;
        let coef = env.stat.at(bsz * self.c * 2);
        gpu.launch1("gn_back_reduce", bsz * self.c, &[env.part.a(), Arg::Ptr(s), (bsz as i32).into(), (nch as i32).into(), c]);
        gpu.launch1(
            "gn_back_coef",
            self.c + bsz * self.groups,
            &[Arg::Ptr(s), Arg::Ptr(env.p(self.gamma)), Arg::Ptr(env.g(self.gamma)), Arg::Ptr(env.g(self.beta)), Arg::Ptr(coef), (bsz as i32).into(), c, g],
        );
        gpu.launch1(
            "gn_back_apply",
            bsz * self.k * self.c,
            &[self.gy.a(), self.y.a(), Arg::Ptr(x), Arg::Ptr(env.p(self.gamma)), self.mean.a(), self.rstd.a(), Arg::Ptr(coef), self.gy.a(), (bsz as i32).into(), k, c, g, (self.relu as i32).into()],
        );
    }
}

// ---------------------------------------------------------------------------
// Fixed fan-in sparse operator (ELL) and its transpose
// ---------------------------------------------------------------------------

/// `[n_out, width]` index (-1: padding) and weight arrays.
#[derive(Clone)]
pub struct EllHost {
    pub n_out: usize,
    pub n_in: usize,
    pub width: usize,
    pub idx: Vec<i32>,
    pub w: Vec<f32>,
}

impl EllHost {
    pub fn from_triplets(n_out: usize, n_in: usize, rows: &[usize], cols: &[usize], vals: &[f32]) -> Self {
        let mut cnt = vec![0usize; n_out];
        for &r in rows {
            cnt[r] += 1;
        }
        let width = cnt.iter().copied().max().unwrap_or(0).max(1);
        let mut idx = vec![-1i32; n_out * width];
        let mut w = vec![0f32; n_out * width];
        let mut fill = vec![0usize; n_out];
        // keep the column order within a row
        let mut order: Vec<usize> = (0..rows.len()).collect();
        order.sort_by_key(|&e| (rows[e], cols[e]));
        for e in order {
            let r = rows[e];
            let s = r * width + fill[r];
            idx[s] = cols[e] as i32;
            w[s] = vals[e];
            fill[r] += 1;
        }
        EllHost { n_out, n_in, width, idx, w }
    }

    pub fn transpose(&self) -> Self {
        let mut rows = Vec::new();
        let mut cols = Vec::new();
        let mut vals = Vec::new();
        for i in 0..self.n_out {
            for q in 0..self.width {
                let s = self.idx[i * self.width + q];
                if s >= 0 {
                    rows.push(s as usize);
                    cols.push(i);
                    vals.push(self.w[i * self.width + q]);
                }
            }
        }
        EllHost::from_triplets(self.n_in, self.n_out, &rows, &cols, &vals)
    }
}

pub struct EllDev {
    pub n_out: usize,
    pub n_in: usize,
    width: usize,
    idx: Buf<i32>,
    w: Buf<f32>,
}

impl EllDev {
    pub fn new(gpu: &Gpu, h: &EllHost) -> Self {
        EllDev { n_out: h.n_out, n_in: h.n_in, width: h.width, idx: gpu.upload(&h.idx), w: gpu.upload(&h.w) }
    }

    /// `y[b] (= or +=) M x[b]` on `c` channels, leading dimensions `ldx`, `ldy`.
    #[allow(clippy::too_many_arguments)]
    pub fn apply(&self, gpu: &Gpu, bsz: usize, x: u64, ldx: usize, y: u64, ldy: usize, c: usize, accumulate: bool) {
        gpu.launch1(
            "ell_gather",
            bsz * self.n_out * c,
            &[
                Arg::Ptr(x),
                self.idx.a(),
                self.w.a(),
                Arg::Ptr(y),
                (bsz as i32).into(),
                (self.n_in as i32).into(),
                (self.n_out as i32).into(),
                (self.width as i32).into(),
                (c as i32).into(),
                (ldx as i32).into(),
                (ldy as i32).into(),
                Arg::F32(if accumulate { 1.0 } else { 0.0 }),
            ],
        );
    }
}

/// A linear resampling `y = M x` with its adjoint.
pub struct Linear {
    pub fwd: EllDev,
    pub bwd: EllDev,
    pub c: usize,
    pub out: Buf<f32>,
    pub gout: Buf<f32>,
}

impl Linear {
    pub fn new(b: &mut Builder, h: &EllHost, c: usize) -> Self {
        let t = h.transpose();
        Linear { fwd: EllDev::new(b.gpu, h), bwd: EllDev::new(b.gpu, &t), c, out: b.act(b.bmax * h.n_out * c), gout: b.act(b.bmax * h.n_out * c) }
    }
    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        self.fwd.apply(&env.gpu, bsz, x, self.c, self.out.ptr, self.c, self.c, false);
    }
    pub fn backward(&self, env: &Env, bsz: usize, dx: u64, accumulate: bool) {
        self.bwd.apply(&env.gpu, bsz, self.gout.ptr, self.c, dx, self.c, self.c, accumulate);
    }
}

/// Max pooling over a children table `[n_out, 4]`.
pub struct MaxPool {
    pub n_out: usize,
    pub n_in: usize,
    pub c: usize,
    child: Buf<i32>,
    arg: Buf<u8>,
    pub out: Buf<f32>,
    pub gout: Buf<f32>,
}

impl MaxPool {
    pub fn new(b: &mut Builder, child: &[i32], n_in: usize, c: usize) -> Self {
        let n_out = child.len() / 4;
        MaxPool { n_out, n_in, c, child: b.gpu.upload(child), arg: b.gpu.zeros(b.bmax * n_out * c), out: b.act(b.bmax * n_out * c), gout: b.act(b.bmax * n_out * c) }
    }
    fn args(&self, bsz: usize) -> [Arg; 4] {
        [(bsz as i32).into(), (self.n_in as i32).into(), (self.n_out as i32).into(), (self.c as i32).into()]
    }
    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        let a = self.args(bsz);
        env.gpu.launch1("pool_max", bsz * self.n_out * self.c, &[Arg::Ptr(x), self.child.a(), self.out.a(), self.arg.a(), a[0], a[1], a[2], a[3]]);
    }
    pub fn backward(&self, env: &Env, bsz: usize, dx: u64, accumulate: bool) {
        if !accumulate {
            env.gpu.memzero(dx, bsz * self.n_in * self.c * 4);
        }
        let a = self.args(bsz);
        env.gpu.launch1("pool_max_back", bsz * self.n_out * self.c, &[self.gout.a(), self.child.a(), self.arg.a(), Arg::Ptr(dx), a[0], a[1], a[2], a[3]]);
    }
}

/// Down-sampling between two levels.
pub enum Down {
    Smooth(Linear),
    Max(MaxPool),
}

impl Down {
    pub fn out(&self) -> &Buf<f32> {
        match self {
            Down::Smooth(l) => &l.out,
            Down::Max(m) => &m.out,
        }
    }
    pub fn gout(&self) -> &Buf<f32> {
        match self {
            Down::Smooth(l) => &l.gout,
            Down::Max(m) => &m.gout,
        }
    }
    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        match self {
            Down::Smooth(l) => l.forward(env, bsz, x),
            Down::Max(m) => m.forward(env, bsz, x),
        }
    }
    pub fn backward(&self, env: &Env, bsz: usize, dx: u64, accumulate: bool) {
        match self {
            Down::Smooth(l) => l.backward(env, bsz, dx, accumulate),
            Down::Max(m) => m.backward(env, bsz, dx, accumulate),
        }
    }
}

// ---------------------------------------------------------------------------
// 1x1 convolution with bias (output head): y [B*K, O] = x W^T + b
// ---------------------------------------------------------------------------
pub struct Head {
    pub cin: usize,
    pub cout: usize,
    w: usize,
    bias: usize,
    pub out: Buf<f32>,
    pub gout: Buf<f32>,
    k: usize,
}

impl Head {
    pub fn new(b: &mut Builder, name: &str, cin: usize, cout: usize, k: usize, conv2d: bool) -> Self {
        let bound = 1.0 / (cin as f32).sqrt();
        let shape: Vec<usize> = if conv2d { vec![cout, cin, 1, 1] } else { vec![cout, cin, 1] };
        let w = b.param(&format!("{name}.weight"), &shape, Layout::Same, Init::Uniform(bound));
        let bias = b.param(&format!("{name}.bias"), &[cout], Layout::Same, Init::Uniform(bound));
        b.part = b.part.max(colsum_need(b.bmax * k, cout));
        Head { cin, cout, w, bias, out: b.act(b.bmax * k * cout), gout: b.act(b.bmax * k * cout), k }
    }
    pub fn forward(&self, env: &Env, bsz: usize, x: u64) {
        let rows = bsz * self.k;
        env.gpu.gemm(false, true, rows, self.cout, self.cin, 1.0, x, self.cin, env.p(self.w), self.cin, 0.0, self.out.ptr, self.cout);
        env.gpu.launch1("add_bias", rows * self.cout, &[self.out.a(), Arg::Ptr(env.p(self.bias)), Arg::I64(rows as i64), (self.cout as i32).into(), (self.cout as i32).into()]);
    }
    /// `dx`: (address, accumulate) of the input gradient, or None.
    pub fn backward(&self, env: &Env, bsz: usize, x: u64, dx: Option<(u64, bool)>) {
        let rows = bsz * self.k;
        let gpu = &env.gpu;
        gpu.gemm(true, false, self.cout, self.cin, rows, 1.0, self.gout.ptr, self.cout, x, self.cin, 0.0, env.g(self.w), self.cin);
        colsum(env, self.gout.ptr, None, rows, self.cout, 1, 1, env.g(self.bias), false);
        if let Some((dx, acc)) = dx {
            gpu.gemm(false, false, rows, self.cin, self.cout, 1.0, self.gout.ptr, self.cout, env.p(self.w), self.cin, if acc { 1.0 } else { 0.0 }, dx, self.cin);
        }
    }
}

// ---------------------------------------------------------------------------
// HealPixGCN: y = W (A_hat x) + b  (A_hat symmetric: its adjoint is itself)
// ---------------------------------------------------------------------------
pub struct Gcn {
    pub parts: Vec<usize>,
    pub cin: usize,
    pub cout: usize,
    k: usize,
    w: usize,
    bias: usize,
    a: std::rc::Rc<EllDev>,
    /// Propagation first (cin <= cout): A x_i kept for the weight gradient.
    prop: Vec<Buf<f32>>,
    pub out: Buf<f32>,
}

impl Gcn {
    pub fn new(b: &mut Builder, name: &str, parts: &[usize], cout: usize, k: usize, a: std::rc::Rc<EllDev>) -> Self {
        let cin: usize = parts.iter().sum();
        let bound = 1.0 / (cin as f32).sqrt();
        let w = b.param(&format!("{name}.weight"), &[cout, cin], Layout::Same, Init::Uniform(bound));
        let bias = b.param(&format!("{name}.bias"), &[cout], Layout::Same, Init::Uniform(bound));
        let prop_first = cin <= cout;
        let prop = if prop_first { parts.iter().map(|&c| b.act(b.bmax * k * c)).collect() } else { Vec::new() };
        b.scratch = b.scratch.max(b.bmax * k * cout.max(cin));
        b.part = b.part.max(colsum_need(b.bmax * k, cout));
        Gcn { parts: parts.to_vec(), cin, cout, k, w, bias, a, prop, out: b.act(b.bmax * k * cout) }
    }

    pub fn forward(&self, env: &Env, bsz: usize, inputs: &[u64]) {
        let gpu = &env.gpu;
        let rows = bsz * self.k;
        let mut c0 = 0;
        if !self.prop.is_empty() {
            for (i, (&x, &ci)) in inputs.iter().zip(&self.parts).enumerate() {
                self.a.apply(gpu, bsz, x, ci, self.prop[i].ptr, ci, ci, false);
                gpu.gemm(false, true, rows, self.cout, ci, 1.0, self.prop[i].ptr, ci, env.p(self.w + c0), self.cin, if i == 0 { 0.0 } else { 1.0 }, self.out.ptr, self.cout);
                c0 += ci;
            }
        } else {
            for (i, (&x, &ci)) in inputs.iter().zip(&self.parts).enumerate() {
                gpu.gemm(false, true, rows, self.cout, ci, 1.0, x, ci, env.p(self.w + c0), self.cin, if i == 0 { 0.0 } else { 1.0 }, env.scratch.ptr, self.cout);
                c0 += ci;
            }
            self.a.apply(gpu, bsz, env.scratch.ptr, self.cout, self.out.ptr, self.cout, self.cout, false);
        }
        gpu.launch1("add_bias", rows * self.cout, &[self.out.a(), Arg::Ptr(env.p(self.bias)), Arg::I64(rows as i64), (self.cout as i32).into(), (self.cout as i32).into()]);
    }

    pub fn backward(&self, env: &Env, bsz: usize, inputs: &[u64], g_out: u64, dinputs: &[Option<(u64, bool)>]) {
        let gpu = &env.gpu;
        let rows = bsz * self.k;
        colsum(env, g_out, None, rows, self.cout, 1, 1, env.g(self.bias), false);
        let mut c0 = 0;
        if !self.prop.is_empty() {
            for (i, &ci) in self.parts.iter().enumerate() {
                // dW[:, c0..] = g_out^T P_i ; dP_i = g_out W[:, c0..] ; dx_i = A dP_i
                gpu.gemm(true, false, self.cout, ci, rows, 1.0, g_out, self.cout, self.prop[i].ptr, ci, 0.0, env.g(self.w + c0), self.cin);
                if let Some((dx, acc)) = dinputs[i] {
                    gpu.gemm(false, false, rows, ci, self.cout, 1.0, g_out, self.cout, env.p(self.w + c0), self.cin, 0.0, env.scratch.ptr, ci);
                    self.a.apply(gpu, bsz, env.scratch.ptr, ci, dx, ci, ci, acc);
                }
                c0 += ci;
            }
        } else {
            // dT = A g_out ; dW[:, c0..] = dT^T x_i ; dx_i = dT W[:, c0..]
            self.a.apply(gpu, bsz, g_out, self.cout, env.scratch.ptr, self.cout, self.cout, false);
            for (i, (&x, &ci)) in inputs.iter().zip(&self.parts).enumerate() {
                gpu.gemm(true, false, self.cout, ci, rows, 1.0, env.scratch.ptr, self.cout, x, ci, 0.0, env.g(self.w + c0), self.cin);
                if let Some((dx, acc)) = dinputs[i] {
                    gpu.gemm(false, false, rows, ci, self.cout, 1.0, env.scratch.ptr, self.cout, env.p(self.w + c0), self.cin, if acc { 1.0 } else { 0.0 }, dx, ci);
                }
                c0 += ci;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// HealPixGAT (not oriented): heads H, head_dim D
// ---------------------------------------------------------------------------
pub struct Gat {
    pub parts: Vec<usize>,
    pub cin: usize,
    pub h: usize,
    pub d: usize,
    k: usize,
    w: usize,
    a_src: usize,
    a_dst: usize,
    bias: usize,
    idx: std::rc::Rc<Buf<i32>>,
    rev: std::rc::Rc<Buf<i32>>,
    wh: Buf<f32>,
    ss: Buf<f32>,
    sd: Buf<f32>,
    alpha: Buf<f32>,
    pub out: Buf<f32>,
}

const SLOPE: f32 = 0.2;

impl Gat {
    #[allow(clippy::too_many_arguments)]
    pub fn new(b: &mut Builder, name: &str, parts: &[usize], cout: usize, heads: usize, k: usize, idx: std::rc::Rc<Buf<i32>>, rev: std::rc::Rc<Buf<i32>>) -> Self {
        let cin: usize = parts.iter().sum();
        let (h, d) = (heads, cout / heads);
        let bound = 1.0 / (cin as f32).sqrt();
        let w = b.param(&format!("{name}.weight"), &[h, cin, d], Layout::Gat { h, cin, d }, Init::Uniform(bound));
        let a_src = b.param(&format!("{name}.a_src"), &[h, d], Layout::Same, Init::Normal(1.0 / (d as f32).sqrt()));
        let a_dst = b.param(&format!("{name}.a_dst"), &[h, d], Layout::Same, Init::Normal(1.0 / (d as f32).sqrt()));
        let bias = b.param(&format!("{name}.bias"), &[cout], Layout::Same, Init::Const(0.0));
        let n = b.bmax * k;
        // backward scratch: dz [n*H*9] in scratch, dss/dsd [n*H] and dwh [n*HD] in scratch2
        b.scratch = b.scratch.max(n * h * 9);
        b.scratch2 = b.scratch2.max(2 * n * h + n * cout);
        b.part = b.part.max(colsum_need(n, cout));
        Gat {
            parts: parts.to_vec(),
            cin,
            h,
            d,
            k,
            w,
            a_src,
            a_dst,
            bias,
            idx,
            rev,
            wh: b.act(n * cout),
            ss: b.act(n * h),
            sd: b.act(n * h),
            alpha: b.act(n * h * 9),
            out: b.act(n * cout),
        }
    }

    pub fn forward(&self, env: &Env, bsz: usize, inputs: &[u64]) {
        let gpu = &env.gpu;
        let rows = bsz * self.k;
        let hd = self.h * self.d;
        let mut c0 = 0;
        for (i, (&x, &ci)) in inputs.iter().zip(&self.parts).enumerate() {
            gpu.gemm(false, false, rows, hd, ci, 1.0, x, ci, env.p(self.w + c0 * hd), hd, if i == 0 { 0.0 } else { 1.0 }, self.wh.ptr, hd);
            c0 += ci;
        }
        let (bi, ni, hi, di) = ((bsz as i32).into(), (self.k as i32).into(), (self.h as i32).into(), (self.d as i32).into());
        let warp = self.d >= 16; // one warp per (cell, head) only when the head is wide enough
        gpu.launch1(if warp { "gat_scores_w" } else { "gat_scores" }, rows * self.h * if warp { 32 } else { 1 }, &[self.wh.a(), Arg::Ptr(env.p(self.a_src)), Arg::Ptr(env.p(self.a_dst)), self.ss.a(), self.sd.a(), Arg::I64(rows as i64), hi, di]);
        gpu.launch1("gat_softmax", rows * self.h, &[self.ss.a(), self.sd.a(), self.idx.a(), self.alpha.a(), bi, ni, hi, Arg::F32(SLOPE)]);
        gpu.launch1("gat_agg", rows * hd, &[self.wh.a(), self.alpha.a(), self.idx.a(), Arg::Ptr(env.p(self.bias)), self.out.a(), bi, ni, hi, di]);
    }

    pub fn backward(&self, env: &Env, bsz: usize, inputs: &[u64], g_out: u64, dinputs: &[Option<(u64, bool)>]) {
        let gpu = &env.gpu;
        let rows = bsz * self.k;
        let hd = self.h * self.d;
        let (bi, ni, hi, di): (Arg, Arg, Arg, Arg) = ((bsz as i32).into(), (self.k as i32).into(), (self.h as i32).into(), (self.d as i32).into());
        let dz = env.scratch.ptr;
        let dss = env.scratch2.ptr;
        let dsd = env.scratch2.at(rows * self.h);
        let dwh = env.scratch2.at(2 * rows * self.h);
        colsum(env, g_out, None, rows, hd, 1, 1, env.g(self.bias), false);
        gpu.launch1(
            if self.d >= 16 { "gat_delta_dz_w" } else { "gat_delta_dz" },
            rows * self.h * if self.d >= 16 { 32 } else { 1 },
            &[Arg::Ptr(g_out), self.out.a(), Arg::Ptr(env.p(self.bias)), self.wh.a(), self.ss.a(), self.sd.a(), self.alpha.a(), self.idx.a(), Arg::Ptr(dz), Arg::Ptr(dsd), bi, ni, hi, di, Arg::F32(SLOPE)],
        );
        gpu.launch1("gat_ds_src", rows * self.h, &[Arg::Ptr(dz), self.idx.a(), self.rev.a(), Arg::Ptr(dss), bi, ni, hi]);
        // attention vectors: da_src[c] = sum_r dss[r, h] wh[r, c]
        colsum(env, self.wh.ptr, Some(dss), rows, hd, self.h, self.d, env.g(self.a_src), false);
        colsum(env, self.wh.ptr, Some(dsd), rows, hd, self.h, self.d, env.g(self.a_dst), false);
        gpu.launch1(
            "gat_dwh",
            rows * hd,
            &[Arg::Ptr(g_out), self.alpha.a(), self.idx.a(), self.rev.a(), Arg::Ptr(dss), Arg::Ptr(dsd), Arg::Ptr(env.p(self.a_src)), Arg::Ptr(env.p(self.a_dst)), Arg::Ptr(dwh), bi, ni, hi, di],
        );
        let mut c0 = 0;
        for (i, (&x, &ci)) in inputs.iter().zip(&self.parts).enumerate() {
            gpu.gemm(true, false, ci, hd, rows, 1.0, x, ci, dwh, hd, 0.0, env.g(self.w + c0 * hd), hd);
            if let Some((dx, acc)) = dinputs[i] {
                gpu.gemm(false, true, rows, ci, hd, 1.0, dwh, hd, env.p(self.w + c0 * hd), hd, if acc { 1.0 } else { 0.0 }, dx, ci);
            }
            c0 += ci;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_round_trip() {
        let n = 2 * 3 * 4 * 5;
        let t: Vec<f32> = (0..n).map(|i| i as f32).collect();
        for l in [Layout::TapHeal { cin: 2, cout: 3, p: 20 }, Layout::Gat { h: 2, cin: 3, d: 20 }, Layout::Same] {
            assert_eq!(l.to_torch(&l.to_internal(&t)), t);
        }
        let l = Layout::TapFlat { cin: 2, cout: 3, k: 3 };
        let t: Vec<f32> = (0..2 * 3 * 9).map(|i| i as f32).collect();
        assert_eq!(l.to_torch(&l.to_internal(&t)), t);
        // HealPixConv [1, Cin, Cout, P] -> [Cin, P*Cout]: W[c][p*Cout + o] = t[(c*Cout + o)*P + p]
        let l = Layout::TapHeal { cin: 2, cout: 3, p: 4 };
        let t: Vec<f32> = (0..24).map(|i| i as f32).collect();
        let w = l.to_internal(&t);
        assert_eq!(w[1 * 12 + 2 * 3 + 1], t[(1 * 3 + 1) * 4 + 2]);
    }

    #[test]
    fn ell_transpose() {
        let h = EllHost::from_triplets(3, 4, &[0, 0, 1, 2, 2], &[1, 3, 0, 1, 2], &[1.0, 2.0, 3.0, 4.0, 5.0]);
        let t = h.transpose();
        assert_eq!((t.n_out, t.n_in), (4, 3));
        let dense = |e: &EllHost| {
            let mut d = vec![0f32; e.n_out * e.n_in];
            for i in 0..e.n_out {
                for q in 0..e.width {
                    let s = e.idx[i * e.width + q];
                    if s >= 0 {
                        d[i * e.n_in + s as usize] += e.w[i * e.width + q];
                    }
                }
            }
            d
        };
        let (a, b) = (dense(&h), dense(&t));
        for i in 0..3 {
            for j in 0..4 {
                assert_eq!(a[i * 4 + j], b[j * 3 + i]);
            }
        }
    }

    #[test]
    fn stencil_transpose_conserves_weights() {
        let st = crate::geometry::flat_stencil(5, 8, 3);
        let (ptr, _col, val) = st.transpose();
        let total: f32 = st.w.iter().sum();
        assert_eq!(*ptr.last().unwrap() as usize, val.len());
        assert!((val.iter().sum::<f32>() - total).abs() < 1e-3);
    }
}
