//! Equivalence check against a PyTorch dump (python/make_reference.py):
//! the same weights and batch give the same prediction, loss, parameter
//! gradients and, optionally, parameters after one Adam step.

use crate::config::ModelCfg;
use crate::geometry::Geometry;
use crate::gpu::Gpu;
use crate::model;
use crate::npy::Npy;
use crate::train::{self, Adam, DevSplit, Trainer};
use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize)]
struct AdamCfg {
    lr: f64,
    weight_decay: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Case {
    model: ModelCfg,
    geometry: PathBuf,
    weights: PathBuf,
    x: PathBuf,
    y: PathBuf,
    #[serde(default)]
    mask: Option<PathBuf>,
    expect: PathBuf,
    #[serde(default)]
    adam: Option<AdamCfg>,
    /// Relative tolerance (max |diff| / max |ref|) of the forward and loss.
    #[serde(default = "d_tol_fwd")]
    tol_forward: f64,
    /// Relative tolerance of the gradients and the Adam step.
    #[serde(default = "d_tol_grad")]
    tol_grad: f64,
}

fn d_tol_fwd() -> f64 {
    1e-4
}
fn d_tol_grad() -> f64 {
    1e-3
}

pub struct Cmp {
    pub name: String,
    pub max_diff: f64,
    pub max_ref: f64,
}

impl Cmp {
    pub fn new(name: &str, got: &[f32], want: &[f32]) -> Self {
        assert_eq!(got.len(), want.len(), "{name}: length");
        let mut md = 0.0f64;
        let mut mr = 0.0f64;
        for (a, b) in got.iter().zip(want) {
            md = md.max((*a as f64 - *b as f64).abs());
            mr = mr.max((*b as f64).abs());
        }
        if got.iter().any(|v| !v.is_finite()) {
            md = f64::INFINITY;
        }
        Cmp { name: name.to_string(), max_diff: md, max_ref: mr }
    }
    pub fn rel(&self) -> f64 {
        self.max_diff / self.max_ref.max(1e-30)
    }
}

pub fn report(title: &str, rows: &[(Cmp, f64)], torch32: &std::collections::HashMap<String, f64>) -> bool {
    let mut ok = true;
    println!("{title}");
    println!("  {:<44} {:>12} {:>12} {:>10}  ", "array", "max|diff|", "max|ref|", "rel");
    if !torch32.is_empty() {
        println!("  (reference: PyTorch float64; last column: the error of PyTorch float32 on the same arrays)");
    }
    for (c, tol) in rows {
        let pass = c.rel() <= *tol;
        ok &= pass;
        let t = torch32.get(&c.name).map_or(String::new(), |v| format!("  torch fp32 {v:.2e}"));
        println!("  {:<44} {:>12.3e} {:>12.3e} {:>10.2e}  {}{t}", c.name, c.max_diff, c.max_ref, c.rel(), if pass { "ok" } else { "FAIL" });
    }
    ok
}

fn rd(p: &Path) -> Result<Npy, String> {
    Npy::read(p)
}

pub fn run(case_path: &Path) -> Result<bool, String> {
    let s = std::fs::read_to_string(case_path).map_err(|e| format!("{}: {e}", case_path.display()))?;
    let mut c: Case = serde_json::from_str(&s).map_err(|e| format!("{}: {e}", case_path.display()))?;
    let base = case_path.parent().unwrap_or(Path::new("."));
    for p in [&mut c.geometry, &mut c.weights, &mut c.x, &mut c.y, &mut c.expect] {
        if p.is_relative() {
            *p = base.join(&*p);
        }
    }
    if let Some(m) = c.mask.as_mut() {
        if m.is_relative() {
            *m = base.join(&*m);
        }
    }
    let gpu = Gpu::new(0)?;
    let geo = Geometry::new(&c.geometry);
    let xa = rd(&c.x)?;
    let bsz = xa.shape[0];
    let (net, env) = model::build(gpu, &c.model, &geo, bsz)?;
    let gpu = &env.gpu;
    let k = net.k0;
    let (cin, cout) = (net.in_channels, net.out_channels);
    let x = train::to_channel_last(&xa.to_f32(), bsz, cin, k);
    let y = train::to_channel_last(&rd(&c.y)?.to_f32(), bsz, cout, k);
    let mask: Vec<f32> = match &c.mask {
        Some(p) => rd(p)?.to_f32().iter().map(|&v| if v != 0.0 { 1.0 } else { 0.0 }).collect(),
        None => vec![1.0; k],
    };
    let split = DevSplit { n: bsz, x: gpu.upload(&x), y: gpu.upload(&y), y_host: y };
    let tr = Trainer::new(gpu, &net, bsz, &mask, bsz);
    let ident: Vec<i32> = (0..bsz as i32).collect();
    gpu.htod(tr.perm.ptr, &ident);

    let mut host = vec![0f32; env.params.len];
    train::load_params(&env, &c.weights, &mut host)?;
    gpu.htod(env.params.ptr, &host);

    tr.gather(gpu, &net, &split, 0, bsz);
    net.forward(&env, bsz, tr.xb.ptr);
    tr.loss(gpu, &net, bsz, true, 0, 1.0 / (bsz * tr.n_mask) as f64, false);
    net.backward(&env, bsz, tr.xb.ptr);
    let pred = train::to_channel_first(&gpu.download(net.pred(), bsz * k * cout), bsz, cout, k);
    let loss = gpu.download(&tr.acc, 1)[0] as f32;
    let grads = gpu.download(&env.grads, env.grads.len);

    let e = &c.expect;
    let mut rows = vec![
        (Cmp::new("prediction", &pred, &rd(&e.join("pred.npy"))?.to_f32()), c.tol_forward),
        (Cmp::new("loss", &[loss], &rd(&e.join("loss.npy"))?.to_f32()), c.tol_forward),
    ];
    // Gradients: a gradient that is zero analytically (e.g. the bias of a
    // layer followed by a GroupNorm with one channel per group) is float
    // noise on both sides, so its error is measured against the scale of the
    // gradients of the whole model: max |ref| is floored at 1e-3 of the
    // largest gradient of the model.
    let mut want_grads = Vec::new();
    for s in &env.specs {
        want_grads.push(rd(&e.join(format!("{}.grad.npy", s.name)))?.to_f32());
    }
    let gmax = want_grads.iter().flat_map(|v| v.iter()).fold(0f64, |m, &x| m.max((x as f64).abs()));
    let mut ref_grads = vec![0f32; env.grads.len];
    for (s, want) in env.specs.iter().zip(&want_grads) {
        let g = s.layout.to_torch(&grads[s.offset..s.offset + s.len]);
        let mut cmp = Cmp::new(&format!("grad {}", s.name), &g, want);
        cmp.max_ref = cmp.max_ref.max(1e-3 * gmax);
        rows.push((cmp, c.tol_grad));
        ref_grads[s.offset..s.offset + s.len].copy_from_slice(&s.layout.to_internal(want));
    }
    if let Some(a) = &c.adam {
        // the optimiser alone: one step from the reference gradients (a step
        // from our own gradients would flip the sign of the update wherever a
        // gradient is at the noise level: Adam's first step is ~ lr * sign(g))
        gpu.htod(env.grads.ptr, &ref_grads);
        let mut adam = Adam::new(gpu, env.params.len);
        adam.step(&env, a.lr, a.weight_decay);
        let after = gpu.download(&env.params, env.params.len);
        for s in &env.specs {
            let p = s.layout.to_torch(&after[s.offset..s.offset + s.len]);
            let p0 = s.layout.to_torch(&host[s.offset..s.offset + s.len]);
            let want = rd(&e.join(format!("{}.step.npy", s.name)))?.to_f32();
            // compare the update (p1 - p0): the parameters themselves hide it
            let du: Vec<f32> = p.iter().zip(&p0).map(|(a, b)| a - b).collect();
            let dw: Vec<f32> = want.iter().zip(&p0).map(|(a, b)| a - b).collect();
            rows.push((Cmp::new(&format!("adam update {}", s.name), &du, &dw), c.tol_grad));
        }
    }
    let title = format!(
        "{} ({}, {} params, batch {}) vs PyTorch: {}",
        net.family,
        case_path.file_stem().unwrap().to_string_lossy(),
        env.n_params,
        bsz,
        gpu.name
    );
    let t32: std::collections::HashMap<String, f64> = std::fs::read_to_string(base.join("torch_fp32_error.json")).ok().and_then(|s| serde_json::from_str(&s).ok()).unwrap_or_default();
    Ok(report(&title, &rows, &t32))
}
