//! JSON configuration of a run (see README.md for the schema).

use serde::Deserialize;
use std::path::{Path, PathBuf};

#[derive(Deserialize, Clone, Debug)]
#[serde(untagged)]
pub enum Features {
    Same(usize),
    PerLevel(Vec<usize>),
}

fn d_levels() -> usize {
    5
}
fn d_in() -> usize {
    7
}
fn d_out() -> usize {
    1
}
fn d_one() -> usize {
    1
}
fn d_kernel() -> usize {
    3
}
fn d_down() -> String {
    "smooth".into()
}
fn d_norm() -> String {
    "l2".into()
}
fn d_gauge() -> String {
    "phi".into()
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct ModelCfg {
    /// "heal" (gauge convolution), "gcn", "gat" or "flat".
    pub family: String,
    pub nside: usize,
    /// Number of resolution levels of the U-Net (5: nside 32 -> 2).
    #[serde(default = "d_levels")]
    pub levels: usize,
    /// Channels per level: N (the same at every level) or a list.
    pub features: Features,
    #[serde(default = "d_in")]
    pub in_channels: usize,
    #[serde(default = "d_out")]
    pub out_channels: usize,
    /// Gauges G of the heal family (one kernel shared by the G gauges).
    #[serde(default = "d_one")]
    pub gauges: usize,
    /// Stencil size: 3 or 5 (heal and flat).
    #[serde(default = "d_kernel")]
    pub kernel: usize,
    /// "smooth" or "maxpool" (HEALPix families).
    #[serde(default = "d_down")]
    pub down: String,
    /// "l1" or "l2" (HealPixDown / HealPixUp weights).
    #[serde(default = "d_norm")]
    pub weight_norm: String,
    /// "phi" or "projected_ref" (HealPixConv gauge).
    #[serde(default = "d_gauge")]
    pub gauge_type: String,
    /// Heads of the GAT layers (default: largest divisor of the width <= 4).
    #[serde(default)]
    pub gat_heads: Option<usize>,
    /// Flat family only: input channel added on the grid before the return
    /// to HEALPix and subtracted after it (the `Recon` wrapper of
    /// egu_recon.py around UNetSST_FlatRect; 5 there).  None: plain output.
    #[serde(default)]
    pub flat_identity_channel: Option<usize>,
    /// Family "hgnn" (healpix-ai HealPixGNNAutoEncoder, U-Net mode): graph operator options.
    #[serde(default)]
    pub gnn: Option<GnnCfg>,
}

fn d_gcn() -> String {
    "gcn".into()
}
fn d_max() -> String {
    "max".into()
}
fn d_discrete() -> String {
    "discrete".into()
}
fn d_bins() -> usize {
    8
}
fn d_true() -> bool {
    true
}

/// Options of the healpix-ai HealPixGraphConv (family "hgnn").
#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct GnnCfg {
    /// "gcn" (output divided by degree + 1) or "sage".
    #[serde(default = "d_gcn")]
    pub operator: String,
    /// "max" (the only aggregation implemented).
    #[serde(default = "d_max")]
    pub aggregation: String,
    /// First and second-order neighbours (hop embedding).
    #[serde(default = "d_true")]
    pub second_order: bool,
    /// "discrete" (learned per orientation bin) or "none".
    #[serde(default = "d_discrete")]
    pub orientation: String,
    #[serde(default = "d_bins")]
    pub orientation_bins: usize,
    /// Edge weights 1 / (1 + angular distance).
    #[serde(default = "d_true")]
    pub edge_distance: bool,
}

impl ModelCfg {
    pub fn widths(&self) -> Vec<usize> {
        match &self.features {
            Features::Same(n) => vec![*n; self.levels],
            Features::PerLevel(v) => {
                assert_eq!(v.len(), self.levels, "features: one width per level");
                v.clone()
            }
        }
    }
    pub fn level(&self) -> usize {
        assert!(self.nside.is_power_of_two(), "nside must be a power of 2");
        self.nside.trailing_zeros() as usize
    }
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Split {
    /// `[n, C, K]` inputs (channel first, as in PyTorch), float32 or float64.
    pub x: PathBuf,
    /// `[n, O, K]` targets.
    pub y: PathBuf,
    /// Optional `[start, end)` slice of the samples.
    #[serde(default)]
    pub range: Option<[usize; 2]>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct DataCfg {
    /// Directory of the geometry files (python/export_geometry.py).
    pub geometry: PathBuf,
    pub train: Split,
    pub valid: Split,
    #[serde(default)]
    pub test: Option<Split>,
    /// `[K]` mask of the cells in the loss (bool, 0/1); None: every cell.
    #[serde(default)]
    pub mask: Option<PathBuf>,
}

fn d_epochs() -> usize {
    150
}
fn d_batch() -> usize {
    16
}
fn d_lr() -> f64 {
    5e-4
}
fn d_wd() -> f64 {
    1e-6
}
fn d_warm() -> f64 {
    3.0
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct TrainCfg {
    #[serde(default = "d_epochs")]
    pub epochs: usize,
    #[serde(default = "d_batch")]
    pub batch: usize,
    #[serde(default = "d_lr")]
    pub lr: f64,
    #[serde(default = "d_wd")]
    pub weight_decay: f64,
    #[serde(default)]
    pub seed: u64,
    /// Linear warm-up length in epochs, then cosine decay to 0 at the last step.
    #[serde(default = "d_warm")]
    pub warmup_epochs: f64,
    /// Batch of the validation / test passes (default: `batch`).
    #[serde(default)]
    pub eval_batch: Option<usize>,
    /// Stop after this many epochs (timing runs); the schedule keeps `epochs`.
    #[serde(default)]
    pub max_epochs: Option<usize>,
    /// TF32 tensor cores in the GEMMs (faster, ~1e-3 relative error).
    #[serde(default)]
    pub tf32: bool,
    /// torch.nn.utils.clip_grad_norm_ before each Adam step (global L2 norm).
    #[serde(default)]
    pub clip_grad_norm: Option<f64>,
    /// "warmup_cosine" (default) or "constant".
    #[serde(default = "d_sched")]
    pub schedule: String,
    /// Weights kept at the end: "best" (validation loss) or "last" epoch.
    #[serde(default = "d_select")]
    pub select: String,
}

fn d_sched() -> String {
    "warmup_cosine".into()
}
fn d_select() -> String {
    "best".into()
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct OutputCfg {
    /// Results JSON.
    pub results: PathBuf,
    /// Test predictions `[n_test, O, K]` (float32 .npy).
    #[serde(default)]
    pub pred_test: Option<PathBuf>,
    /// Directory of the best weights (one .npy per state_dict key).
    #[serde(default)]
    pub weights: Option<PathBuf>,
    /// Validation predictions `[n_valid, O, K]` with the kept weights.
    #[serde(default)]
    pub pred_valid: Option<PathBuf>,
}

#[derive(Deserialize, Clone, Debug)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub model: ModelCfg,
    pub data: DataCfg,
    #[serde(default = "TrainCfg::default")]
    pub train: TrainCfg,
    pub output: OutputCfg,
    /// Directory of initial weights (one `<state_dict key>.npy` each).
    #[serde(default)]
    pub init_weights: Option<PathBuf>,
}

impl TrainCfg {
    fn default() -> Self {
        serde_json::from_str("{}").unwrap()
    }
}

impl Config {
    /// Reads the file; relative paths are taken from the file's directory.
    pub fn load(path: &Path) -> Result<Config, String> {
        let s = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let mut c: Config = serde_json::from_str(&s).map_err(|e| format!("{}: {e}", path.display()))?;
        let base = path.parent().unwrap_or(Path::new("."));
        let fix = |p: &mut PathBuf| {
            if p.is_relative() {
                *p = base.join(&*p);
            }
        };
        fix(&mut c.data.geometry);
        for s in [&mut c.data.train, &mut c.data.valid] {
            fix(&mut s.x);
            fix(&mut s.y);
        }
        if let Some(s) = c.data.test.as_mut() {
            fix(&mut s.x);
            fix(&mut s.y);
        }
        if let Some(m) = c.data.mask.as_mut() {
            fix(m);
        }
        fix(&mut c.output.results);
        if let Some(p) = c.output.pred_test.as_mut() {
            fix(p);
        }
        if let Some(p) = c.output.weights.as_mut() {
            fix(p);
        }
        if let Some(p) = c.output.pred_valid.as_mut() {
            fix(p);
        }
        if let Some(p) = c.init_weights.as_mut() {
            fix(p);
        }
        Ok(c)
    }
}
