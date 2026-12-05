//! Training loop: shuffled mini-batches, masked MSE, Adam with L2 weight
//! decay (torch.optim.Adam), linear warm-up then cosine LR schedule, the
//! validation loss after every epoch, best-epoch weights, test predictions.

use crate::config::{Config, Split};
use crate::gpu::{Arg, Buf, Gpu, NULL};
use crate::model::{self, Net};
use crate::nn::{Env, Init};
use crate::npy::{self, Npy};
use serde_json::json;
use std::path::Path;
use std::time::Instant;

/// SplitMix64 + Box-Muller (initialisation and shuffling).
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.uniform() * n as f64) as usize % n.max(1)
    }
}

/// `[n, C, K]` (channel first) -> `[n, K, C]` (channel last).
pub fn to_channel_last(v: &[f32], n: usize, c: usize, k: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for s in 0..n {
        for ch in 0..c {
            let src = &v[(s * c + ch) * k..(s * c + ch + 1) * k];
            for (kk, &x) in src.iter().enumerate() {
                o[(s * k + kk) * c + ch] = x;
            }
        }
    }
    o
}

pub fn to_channel_first(v: &[f32], n: usize, c: usize, k: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for s in 0..n {
        for kk in 0..k {
            for ch in 0..c {
                o[(s * c + ch) * k + kk] = v[(s * k + kk) * c + ch];
            }
        }
    }
    o
}

/// One split on the device, channel last.
pub struct DevSplit {
    pub n: usize,
    pub x: Buf<f32>,
    pub y: Buf<f32>,
    pub y_host: Vec<f32>,
}

fn load_array(path: &Path, c: usize, k: usize, range: Option<[usize; 2]>) -> Result<(usize, Vec<f32>), String> {
    let a = Npy::read(path)?;
    let (n, cc, kk) = match a.shape.as_slice() {
        [n, cc, kk] => (*n, *cc, *kk),
        [n, kk] if c == 1 => (*n, 1, *kk),
        s => return Err(format!("{}: expected [n, C, K], got {s:?}", path.display())),
    };
    if cc != c || kk != k {
        return Err(format!("{}: expected [n, {c}, {k}], got {:?}", path.display(), a.shape));
    }
    let v = a.to_f32();
    let (s0, s1) = match range {
        Some([s0, s1]) if s0 < s1 && s1 <= n => (s0, s1),
        Some(r) => return Err(format!("{}: bad range {r:?} for {n} samples", path.display())),
        None => (0, n),
    };
    let m = s1 - s0;
    let mut v = v[s0 * c * k..s1 * c * k].to_vec();
    for x in v.iter_mut() {
        if !x.is_finite() {
            *x = 0.0;
        }
    }
    Ok((m, to_channel_last(&v, m, c, k)))
}

pub fn load_split(gpu: &Gpu, s: &Split, cin: usize, cout: usize, k: usize) -> Result<DevSplit, String> {
    let (n, x) = load_array(&s.x, cin, k, s.range)?;
    let (ny, y) = load_array(&s.y, cout, k, s.range)?;
    if n != ny {
        return Err(format!("{} and {}: {n} vs {ny} samples", s.x.display(), s.y.display()));
    }
    Ok(DevSplit { n, x: gpu.upload(&x), y: gpu.upload(&y), y_host: y })
}

/// Initial parameters (torch's default distributions; not torch's RNG).
pub fn init_params(env: &Env, seed: u64) -> Vec<f32> {
    let mut rng = Rng::new(seed);
    let mut host = vec![0f32; env.params.len];
    for s in &env.specs {
        let t: Vec<f32> = (0..s.len)
            .map(|_| match s.init {
                Init::Uniform(b) => ((2.0 * rng.uniform() - 1.0) * b as f64) as f32,
                Init::Normal(sd) => (rng.normal() * sd as f64) as f32,
                Init::Const(c) => c,
            })
            .collect();
        host[s.offset..s.offset + s.len].copy_from_slice(&s.layout.to_internal(&t));
    }
    host
}

/// Parameters from a directory of `<state_dict key>.npy` (torch layout).
pub fn load_params(env: &Env, dir: &Path, host: &mut [f32]) -> Result<(), String> {
    for s in &env.specs {
        let a = Npy::read(dir.join(format!("{}.npy", s.name)))?;
        if a.len() != s.len {
            return Err(format!("{}: {} values, expected {:?}", s.name, a.len(), s.shape));
        }
        host[s.offset..s.offset + s.len].copy_from_slice(&s.layout.to_internal(&a.to_f32()));
    }
    Ok(())
}

pub fn save_params(env: &Env, host: &[f32], dir: &Path, suffix: &str) -> Result<(), String> {
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    for s in &env.specs {
        let t = s.layout.to_torch(&host[s.offset..s.offset + s.len]);
        npy::write_f32(dir.join(format!("{}{suffix}.npy", s.name)), &s.shape, &t)?;
    }
    Ok(())
}

/// The loss machinery of one model.
pub struct Trainer {
    pub xb: Buf<f32>,
    pub yb: Buf<f32>,
    pub mask: Buf<f32>,
    pub n_mask: usize,
    pub part: Buf<f32>,
    pub acc: Buf<f64>,
    pub perm: Buf<i32>,
    /// Gradient clipping: max norm (0: off), partial sums, coefficient.
    pub clip: f32,
    pub clip_part: Buf<f32>,
    pub clip_coef: Buf<f32>,
    pub bmax: usize,
}

impl Trainer {
    pub fn new(gpu: &Gpu, net: &Net, bmax: usize, mask: &[f32], nperm: usize) -> Self {
        let k = net.k0;
        let n_mask = mask.iter().filter(|&&m| m != 0.0).count();
        Trainer {
            xb: gpu.zeros(bmax * k * net.in_channels),
            yb: gpu.zeros(bmax * k * net.out_channels),
            mask: gpu.upload(mask),
            n_mask,
            part: gpu.zeros((bmax * k * net.out_channels).div_ceil(256)),
            acc: gpu.zeros(4096),
            perm: gpu.zeros(nperm.max(1)),
            clip: 0.0,
            clip_part: gpu.zeros(1024),
            clip_coef: gpu.zeros(1),
            bmax,
        }
    }

    /// Copies samples `perm[off .. off + n]` of `split` into the batch buffers.
    pub fn gather(&self, gpu: &Gpu, net: &Net, split: &DevSplit, off: usize, n: usize) {
        let k = net.k0;
        let sx = k * net.in_channels;
        let sy = k * net.out_channels;
        gpu.launch1("gather_samples", n * sx, &[split.x.a(), self.perm.a(), (off as i32).into(), self.xb.a(), Arg::I64(n as i64), Arg::I64(sx as i64)]);
        gpu.launch1("gather_samples", n * sy, &[split.y.a(), self.perm.a(), (off as i32).into(), self.yb.a(), Arg::I64(n as i64), Arg::I64(sy as i64)]);
    }

    /// Masked squared error of the batch: with `grad`, writes the gradient of
    /// the batch mean into `net.gpred()`; adds `scale * sum` to `acc[slot]`
    /// (or overwrites it).
    pub fn loss(&self, gpu: &Gpu, net: &Net, bsz: usize, grad: bool, slot: usize, scale: f64, accumulate: bool) {
        let r = bsz * net.k0 * net.out_channels;
        assert_eq!(net.out_channels, 1, "the masked MSE handles one output channel");
        let gscale = 1.0 / (bsz * self.n_mask) as f32;
        let nb = r.div_ceil(256);
        gpu.launch1(
            "mse_mask",
            r,
            &[net.pred().a(), self.yb.a(), self.mask.a(), if grad { net.gpred().a() } else { NULL }, self.part.a(), Arg::I64(r as i64), (net.k0 as i32).into(), Arg::F32(gscale)],
        );
        gpu.launch3("loss_finish", (1, 1, 1), 256, &[self.part.a(), (nb as i32).into(), self.acc.off(slot), Arg::F64(scale), (accumulate as i32).into()]);
    }

    /// One training step of `bsz` samples, driven by the device state `st`
    /// (batch index, Adam step) so that it can be captured once in a CUDA
    /// graph and replayed: batch gather, forward, loss (into `acc[st[0]]`),
    /// backward, Adam with `lr_tab[st[1]]`, state advance.
    #[allow(clippy::too_many_arguments)]
    pub fn step_dev(&self, env: &Env, net: &Net, split: &DevSplit, bsz: usize, bs: usize, st: &Buf<i32>, lr_tab: &Buf<f32>, adam: &Adam, wd: f64) {
        let gpu = &env.gpu;
        let k = net.k0;
        for (src, dst, c) in [(&split.x, &self.xb, net.in_channels), (&split.y, &self.yb, net.out_channels)] {
            let s = k * c;
            gpu.launch1("gather_samples_st", bsz * s, &[src.a(), self.perm.a(), st.a(), (bs as i32).into(), dst.a(), Arg::I64(bsz as i64), Arg::I64(s as i64)]);
        }
        net.forward(env, bsz, self.xb.ptr);
        let r = bsz * k * net.out_channels;
        let gscale = 1.0 / (bsz * self.n_mask) as f32;
        gpu.launch1("mse_mask", r, &[net.pred().a(), self.yb.a(), self.mask.a(), net.gpred().a(), self.part.a(), Arg::I64(r as i64), (k as i32).into(), Arg::F32(gscale)]);
        gpu.launch3("loss_finish_st", (1, 1, 1), 256, &[self.part.a(), (r.div_ceil(256) as i32).into(), self.acc.a(), st.a(), Arg::F64(1.0 / (bsz * self.n_mask) as f64)]);
        net.backward(env, bsz, self.xb.ptr);
        if self.clip > 0.0 {
            let n = env.grads.len;
            let nb = n.div_ceil(256).min(1024);
            gpu.launch3("sumsq_partial", (nb as u32, 1, 1), 256, &[env.grads.a(), Arg::I64(n as i64), self.clip_part.a()]);
            gpu.launch3("clip_coef", (1, 1, 1), 256, &[self.clip_part.a(), (nb as i32).into(), Arg::F32(self.clip), self.clip_coef.a()]);
            gpu.launch1("scale_by", n, &[env.grads.a(), self.clip_coef.a(), Arg::I64(n as i64)]);
        }
        gpu.launch1(
            "adam_step_st",
            env.params.len,
            &[
                env.params.a(),
                env.grads.a(),
                adam.m.a(),
                adam.v.a(),
                Arg::I64(env.params.len as i64),
                lr_tab.a(),
                st.a(),
                Arg::F32(0.9),
                Arg::F32(0.999),
                Arg::F32(1e-8),
                Arg::F32(wd as f32),
                Arg::F64(0.9),
                Arg::F64(0.999),
            ],
        );
        gpu.launch3("step_advance", (1, 1, 1), 32, &[st.a()]);
    }
}

fn lr_at(step: usize, base: f64, warm: usize, steps: usize) -> f64 {
    let w = ((step + 1) as f64 / warm.max(1) as f64).min(1.0);
    let c = 0.5 * (1.0 + (std::f64::consts::PI * (step as f64 / steps as f64).min(1.0)).cos());
    base * w * c
}

/// Adam state.
pub struct Adam {
    pub m: Buf<f32>,
    pub v: Buf<f32>,
    pub t: usize,
}

impl Adam {
    pub fn new(gpu: &Gpu, n: usize) -> Self {
        Adam { m: gpu.zeros(n), v: gpu.zeros(n), t: 0 }
    }
    pub fn step(&mut self, env: &Env, lr: f64, wd: f64) {
        self.t += 1;
        let (b1, b2, eps) = (0.9f64, 0.999f64, 1e-8f64);
        let bc1 = 1.0 - b1.powi(self.t as i32);
        let bc2 = 1.0 - b2.powi(self.t as i32);
        env.gpu.launch1(
            "adam_step",
            env.params.len,
            &[
                env.params.a(),
                env.grads.a(),
                self.m.a(),
                self.v.a(),
                Arg::I64(env.params.len as i64),
                Arg::F32(lr as f32),
                Arg::F32(b1 as f32),
                Arg::F32(b2 as f32),
                Arg::F32(eps as f32),
                Arg::F32(wd as f32),
                Arg::F32(bc1 as f32),
                Arg::F32(bc2.sqrt() as f32),
            ],
        );
    }
}

fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(|a, b| a.partial_cmp(b).unwrap());
    if s.is_empty() {
        0.0
    } else if s.len() % 2 == 1 {
        s[s.len() / 2]
    } else {
        0.5 * (s[s.len() / 2 - 1] + s[s.len() / 2])
    }
}

/// Mean masked MSE of a split (and optionally its predictions, channel last).
fn evaluate(env: &Env, net: &Net, tr: &Trainer, split: &DevSplit, bs: usize, keep: bool) -> (f64, Vec<f32>) {
    let gpu = &env.gpu;
    let ident: Vec<i32> = (0..split.n as i32).collect();
    gpu.htod(tr.perm.ptr, &ident);
    let scale = 1.0 / (split.n * tr.n_mask) as f64;
    let mut preds = Vec::new();
    let mut off = 0;
    while off < split.n {
        let b = bs.min(split.n - off);
        tr.gather(gpu, net, split, off, b);
        net.forward(env, b, tr.xb.ptr);
        tr.loss(gpu, net, b, false, 4095, scale, off > 0);
        if keep {
            preds.extend(gpu.download(net.pred(), b * net.k0 * net.out_channels));
        }
        off += b;
    }
    let v = gpu.download(&tr.acc, 4096)[4095];
    (v, preds)
}

pub fn run(cfg: &Config) -> Result<(), String> {
    let t_start = Instant::now();
    let gpu = Gpu::new(0)?;
    if cfg.train.tf32 {
        crate::cublas::cublas()?.set_tf32(gpu.handle, true)?;
    }
    let geo = crate::geometry::Geometry::new(&cfg.data.geometry);
    let tc = &cfg.train;
    let ebs = tc.eval_batch.unwrap_or(tc.batch);
    let bmax = tc.batch.max(ebs);
    let gpu_name = gpu.name.clone();
    let (net, env) = model::build(gpu, &cfg.model, &geo, bmax)?;
    let gpu = &env.gpu;
    let k = net.k0;
    let (cin, cout) = (net.in_channels, net.out_channels);
    let before_data = gpu.allocated_bytes();
    let train = load_split(gpu, &cfg.data.train, cin, cout, k)?;
    let valid = load_split(gpu, &cfg.data.valid, cin, cout, k)?;
    let test = match &cfg.data.test {
        Some(s) => Some(load_split(gpu, s, cin, cout, k)?),
        None => None,
    };
    let mask: Vec<f32> = match &cfg.data.mask {
        Some(p) => {
            let m = Npy::read(p)?;
            if m.len() != k {
                return Err(format!("{}: {} values, expected {k}", p.display(), m.len()));
            }
            m.to_f32().iter().map(|&v| if v != 0.0 { 1.0 } else { 0.0 }).collect()
        }
        None => vec![1.0; k],
    };
    let nperm = train.n.max(valid.n).max(test.as_ref().map_or(0, |t| t.n));
    let data_bytes = gpu.allocated_bytes() - before_data;
    let mut tr = Trainer::new(gpu, &net, bmax, &mask, nperm);
    tr.clip = tc.clip_grad_norm.unwrap_or(0.0) as f32;

    let mut host = init_params(&env, tc.seed);
    if let Some(dir) = &cfg.init_weights {
        load_params(&env, dir, &mut host)?;
    }
    gpu.htod(env.params.ptr, &host);
    let best: Buf<f32> = gpu.zeros(env.params.len);
    let adam = Adam::new(gpu, env.params.len);

    let spe = train.n.div_ceil(tc.batch);
    let steps = tc.epochs * spe;
    let warm = ((tc.warmup_epochs * spe as f64).round() as usize).max(1);
    let n_epochs = tc.max_epochs.unwrap_or(tc.epochs).min(tc.epochs);
    assert!(spe <= 4000, "too many steps per epoch for the loss buffer");
    let mut rng = Rng::new(tc.seed.wrapping_add(1));
    let mut hist_train = Vec::new();
    let mut hist_valid = Vec::new();
    let mut ep_times = Vec::new();
    let (mut best_v, mut best_ep) = (f64::INFINITY, 0usize);
    eprintln!(
        "{} {} params {} | train {} valid {} test {} | {} steps/epoch | GPU {}",
        net.family,
        format_widths(&cfg.model.widths()),
        env.n_params,
        train.n,
        valid.n,
        test.as_ref().map_or(0, |t| t.n),
        spe,
        gpu_name
    );
    // CUDA graphs: one per batch size, captured on its second use (the first
    // runs eagerly and warms cuBLAS up); off with HPX_NO_GRAPH, HPX_PROFILE, HPX_GPU_SYNC
    let use_graph = ["HPX_NO_GRAPH", "HPX_PROFILE", "HPX_GPU_SYNC"].iter().all(|v| std::env::var_os(v).is_none());
    let lr_host: Vec<f32> = (0..steps.max(1)).map(|s| if tc.schedule == "constant" { tc.lr as f32 } else { lr_at(s, tc.lr, warm, steps) as f32 }).collect();
    if !["constant", "warmup_cosine"].contains(&tc.schedule.as_str()) || !["best", "last"].contains(&tc.select.as_str()) {
        return Err("train.schedule: warmup_cosine | constant; train.select: best | last".into());
    }
    let lr_tab = gpu.upload(&lr_host);
    let st: Buf<i32> = gpu.zeros(2);
    let mut graphs: std::collections::HashMap<usize, cudarc::driver::CudaGraph> = Default::default();
    let mut warmed = std::collections::HashSet::new();
    for ep in 0..n_epochs {
        let te = Instant::now();
        let mut perm: Vec<i32> = (0..train.n as i32).collect();
        for i in (1..perm.len()).rev() {
            let j = rng.below(i + 1);
            perm.swap(i, j);
        }
        gpu.htod(tr.perm.ptr, &perm);
        let mut off = 0;
        let mut nb = 0;
        gpu.htod(st.ptr, &[0i32]);
        while off < train.n {
            let b = tc.batch.min(train.n - off);
            if let Some(g) = graphs.get(&b) {
                g.launch().map_err(|e| format!("graph launch: {e:?}"))?;
            } else if use_graph && warmed.contains(&b) {
                gpu.stream.begin_capture(cudarc::driver::sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED).map_err(|e| format!("capture: {e:?}"))?;
                tr.step_dev(&env, &net, &train, b, tc.batch, &st, &lr_tab, &adam, tc.weight_decay);
                let g = gpu.stream.end_capture(cudarc::driver::sys::CUgraphInstantiate_flags(0)).map_err(|e| format!("capture: {e:?}"))?.ok_or("empty graph")?;
                g.launch().map_err(|e| format!("graph launch: {e:?}"))?;
                graphs.insert(b, g);
            } else {
                tr.step_dev(&env, &net, &train, b, tc.batch, &st, &lr_tab, &adam, tc.weight_decay);
                warmed.insert(b);
            }
            nb += 1;
            off += b;
        }
        let losses = gpu.download(&tr.acc, nb);
        let tl = losses.iter().sum::<f64>() / nb as f64;
        let (vl, _) = evaluate(&env, &net, &tr, &valid, ebs, false);
        gpu.sync();
        ep_times.push(te.elapsed().as_secs_f64());
        if !tl.is_finite() {
            return Err(format!("epoch {ep}: train loss {tl}"));
        }
        hist_train.push(tl);
        hist_valid.push(vl);
        if vl < best_v {
            best_v = vl;
            best_ep = ep;
            gpu.copy::<f32>(best.ptr, env.params.ptr, env.params.len);
        }
        if ep % 25 == 0 || ep + 1 == n_epochs {
            eprintln!("ep {ep} train {tl:.4} valid {vl:.4} (best {best_v:.4} @{best_ep}) {:.2}s/epoch {:.0}s", ep_times[ep], t_start.elapsed().as_secs_f64());
        }
    }
    let sec_ep = if ep_times.len() > 1 { median(&ep_times[1..]) } else { ep_times[0] };
    if tc.select == "last" {
        best_ep = n_epochs - 1;
        best_v = *hist_valid.last().unwrap();
    } else {
        gpu.copy::<f32>(env.params.ptr, best.ptr, env.params.len);
    }
    if let Some(p) = &cfg.output.pred_valid {
        let (_, pv) = evaluate(&env, &net, &tr, &valid, ebs, true);
        npy::write_f32(p, &[valid.n, cout, k], &to_channel_first(&pv, valid.n, cout, k))?;
    }
    let mut res = json!({
        "family": net.family,
        "G": if net.family == "heal" { Some(cfg.model.gauges) } else { None },
        "features": cfg.model.widths(),
        "kernel": cfg.model.kernel,
        "down_mode": cfg.model.down,
        "weight_norm": cfg.model.weight_norm,
        "gauge_type": cfg.model.gauge_type,
        "params": env.n_params,
        "epochs": tc.epochs,
        "epochs_run": n_epochs,
        "lr": tc.lr,
        "weight_decay": tc.weight_decay,
        "batch": tc.batch,
        "seed": tc.seed,
        "best_epoch": best_ep,
        "select": tc.select,
        "schedule": tc.schedule,
        "clip_grad_norm": tc.clip_grad_norm,
        "valid_mse": best_v,
        "history": {"train": hist_train, "valid": hist_valid},
        "sec_per_epoch": sec_ep,
        "epoch_seconds": ep_times,
        "peak_mem_mib": gpu.peak_bytes() as f64 / (1u64 << 20) as f64,
        "peak_mem_mib_without_data": (gpu.peak_bytes() - data_bytes) as f64 / (1u64 << 20) as f64,
        "gpu": gpu_name,
        "impl": "hpx-unet (Rust/CUDA)",
        "tf32": tc.tf32,
    });
    if let Some(test) = &test {
        let (mse, pred) = evaluate(&env, &net, &tr, test, ebs, true);
        let mut clim = 0.0f64;
        for s in 0..test.n {
            for kk in 0..k {
                if mask[kk] != 0.0 {
                    let v = test.y_host[s * k * cout + kk * cout] as f64;
                    clim += v * v;
                }
            }
        }
        clim /= (test.n * tr.n_mask) as f64;
        res["test_mse"] = json!(mse);
        res["test_rmse"] = json!(mse.sqrt());
        res["clim_mse"] = json!(clim);
        res["test_r2"] = json!(1.0 - mse / clim);
        if let Some(p) = &cfg.output.pred_test {
            npy::write_f32(p, &[test.n, cout, k], &to_channel_first(&pred, test.n, cout, k))?;
        }
        eprintln!("test mse {mse:.4} R2 {:.3}", 1.0 - mse / clim);
    }
    if let Some(dir) = &cfg.output.weights {
        let host = gpu.download(&env.params, env.params.len);
        save_params(&env, &host, dir, "")?;
    }
    res["seconds"] = json!(t_start.elapsed().as_secs_f64());
    if let Some(dir) = cfg.output.results.parent() {
        if !dir.as_os_str().is_empty() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(&cfg.output.results, serde_json::to_string_pretty(&res).unwrap()).map_err(|e| format!("{}: {e}", cfg.output.results.display()))?;
    gpu.profile_report();
    eprintln!("best valid {best_v:.4} @ epoch {best_ep}; {sec_ep:.3} s/epoch; peak {:.0} MiB; results {}", gpu.peak_bytes() as f64 / 1048576.0, cfg.output.results.display());
    Ok(())
}

fn format_widths(w: &[usize]) -> String {
    if w.iter().all(|&x| x == w[0]) {
        format!("N={}", w[0])
    } else {
        format!("{w:?}")
    }
}
