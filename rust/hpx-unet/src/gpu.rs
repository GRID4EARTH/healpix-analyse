//! One CUDA device: context, a single stream, the kernels of `kernels.cu`
//! compiled by NVRTC for the device's architecture, cuBLAS, buffers and
//! launches.  Every operation is ordered on the one stream, so the host
//! never synchronises inside a training step.

use crate::cublas::{self, CuBlas, Handle};
use cudarc::driver::{result, sys, CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, DevicePtr, DeviceRepr, ValidAsZeroBits};
use cudarc::nvrtc::{result as nvrtc_result, sys as nvrtc_sys, Ptx};
use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::sync::Arc;

const SOURCE: &str = concat!(include_str!("kernels.cu"), include_str!("kernels_hgnn.cu"));

/// Names of the `extern "C"` kernels of `kernels.cu`.
const KERNELS: &[&str] = &[
    "fill_f32",
    "copy_rows",
    "gather_samples",
    "tap_gather",
    "tap_scatter",
    "tap_gather4",
    "tap_scatter4",
    "gn_finalize_blk",
    "ell_gather",
    "pool_max",
    "pool_max_back",
    "gn_partial",
    "gn_finalize",
    "gn_apply_relu",
    "gn_back_partial",
    "gn_back_reduce",
    "gn_back_coef",
    "gn_back_apply",
    "colsum_partial",
    "colsum_finish",
    "add_bias",
    "add_into",
    "axpy_col",
    "gat_scores",
    "gat_scores_w",
    "gat_delta_dz_w",
    "gat_softmax",
    "gat_agg",
    "gat_delta_dz",
    "gat_ds_src",
    "gat_dwh",
    "mse_mask",
    "loss_finish",
    "adam_step",
    "hg_agg",
    "scale_rows",
    "hg_back_dz",
    "hg_back_emb",
    "hg_emb_finish",
    "gelu_fwd",
    "gelu_back",
    "add2",
    "sumsq_partial",
    "clip_coef",
    "scale_by",
    "gather_samples_st",
    "loss_finish_st",
    "adam_step_st",
    "step_advance",
];

/// Compiles the kernels to a cubin for `sm_{major}{minor}` (IEEE division
/// and square root, no flush to zero).
fn compile(major: i32, minor: i32) -> Result<Ptx, String> {
    let src = CString::new(SOURCE).unwrap();
    let prog = nvrtc_result::create_program(&src, None).map_err(|e| format!("NVRTC: {e:?}"))?;
    let options = [
        format!("--gpu-architecture=sm_{major}{minor}"),
        "--prec-div=true".into(),
        "--prec-sqrt=true".into(),
        "--ftz=false".into(),
        "-default-device".into(),
    ];
    unsafe {
        if let Err(e) = nvrtc_result::compile_program(prog, &options) {
            let log = nvrtc_result::get_program_log(prog).unwrap_or_default();
            let log = CStr::from_ptr(log.as_ptr()).to_string_lossy().into_owned();
            return Err(format!("NVRTC: {e:?}\n{log}"));
        }
        let mut size = 0usize;
        nvrtc_sys::nvrtcGetCUBINSize(prog, &mut size).result().map_err(|e| format!("NVRTC: {e:?}"))?;
        let mut buf = vec![0u8; size];
        nvrtc_sys::nvrtcGetCUBIN(prog, buf.as_mut_ptr() as *mut c_char).result().map_err(|e| format!("NVRTC: {e:?}"))?;
        nvrtc_result::destroy_program(prog).map_err(|e| format!("NVRTC: {e:?}"))?;
        Ok(Ptx::from_binary(buf))
    }
}

/// A kernel argument, passed by value.
#[derive(Clone, Copy, Debug)]
pub enum Arg {
    /// A device address.
    Ptr(u64),
    /// `long long`.
    I64(i64),
    /// `int`.
    I32(i32),
    /// `float`.
    F32(f32),
    /// `double`.
    F64(f64),
}

impl From<usize> for Arg {
    fn from(v: usize) -> Self {
        Arg::I64(v as i64)
    }
}
impl From<i32> for Arg {
    fn from(v: i32) -> Self {
        Arg::I32(v)
    }
}
impl From<f32> for Arg {
    fn from(v: f32) -> Self {
        Arg::F32(v)
    }
}
impl From<f64> for Arg {
    fn from(v: f64) -> Self {
        Arg::F64(v)
    }
}

/// The null device address (an absent optional array).
pub const NULL: Arg = Arg::Ptr(0);

/// A device buffer of `f32` (or `i32`, `f64`) with its address cached.
pub struct Buf<T: DeviceRepr> {
    pub s: CudaSlice<T>,
    pub ptr: u64,
    pub len: usize,
}

impl<T: DeviceRepr> Buf<T> {
    /// Address of element `i`.
    pub fn at(&self, i: usize) -> u64 {
        debug_assert!(i <= self.len);
        self.ptr + (i * std::mem::size_of::<T>()) as u64
    }
    pub fn a(&self) -> Arg {
        Arg::Ptr(self.ptr)
    }
    pub fn off(&self, i: usize) -> Arg {
        Arg::Ptr(self.at(i))
    }
}

/// The device, its stream, kernels and cuBLAS handle.
pub struct Gpu {
    pub ctx: Arc<CudaContext>,
    pub stream: Arc<CudaStream>,
    _module: Arc<CudaModule>,
    funcs: HashMap<&'static str, CudaFunction>,
    pub name: String,
    pub sm_count: usize,
    blas: &'static CuBlas,
    pub handle: Handle,
    debug: bool,
    /// Bytes allocated through this object (the tracked peak is the
    /// analogue of `torch.cuda.max_memory_allocated`).
    allocated: Cell<usize>,
    peak: Cell<usize>,
    /// `HPX_PROFILE`: synchronised wall time per kernel / GEMM shape.
    prof: Option<std::cell::RefCell<HashMap<String, (f64, usize)>>>,
}

impl Gpu {
    /// Device `ordinal` (`HPX_GPU_DEVICE` overrides it).
    pub fn new(ordinal: usize) -> Result<Self, String> {
        let ordinal = std::env::var("HPX_GPU_DEVICE").ok().and_then(|v| v.parse().ok()).unwrap_or(ordinal);
        let err = |e: cudarc::driver::DriverError| format!("CUDA device {ordinal}: {e:?}");
        let ctx = CudaContext::new(ordinal).map_err(err)?;
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream().map_err(err)?;
        let (major, minor) = ctx.compute_capability().map_err(err)?;
        let module = ctx.load_module(compile(major, minor)?).map_err(err)?;
        let mut funcs = HashMap::new();
        for &name in KERNELS {
            funcs.insert(name, module.load_function(name).map_err(err)?);
        }
        let name = ctx.name().unwrap_or_default();
        let sm_count = ctx.attribute(sys::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT).map_err(err)? as usize;
        let blas = cublas::cublas()?;
        let handle = blas.handle(stream.cu_stream() as *mut c_void)?;
        if std::env::var_os("HPX_TF32").is_some() {
            blas.set_tf32(handle, true)?;
        }
        let debug = std::env::var_os("HPX_GPU_SYNC").is_some();
        Ok(Gpu { ctx, stream, _module: module, funcs, name, sm_count, blas, handle, debug, allocated: Cell::new(0), peak: Cell::new(0), prof: std::env::var_os("HPX_PROFILE").map(|_| Default::default()) })
    }

    fn track(&self, bytes: usize) {
        let a = self.allocated.get() + bytes;
        self.allocated.set(a);
        if a > self.peak.get() {
            self.peak.set(a);
        }
    }

    /// Peak of the bytes allocated through `alloc`/`upload`.
    pub fn peak_bytes(&self) -> usize {
        self.peak.get()
    }

    /// Bytes currently allocated (buffers are never freed during a run).
    pub fn allocated_bytes(&self) -> usize {
        self.allocated.get()
    }

    fn wrap<T: DeviceRepr>(&self, s: CudaSlice<T>, len: usize) -> Buf<T> {
        let ptr = if len == 0 {
            0
        } else {
            let (p, _g) = s.device_ptr(&self.stream);
            p
        };
        self.track(len * std::mem::size_of::<T>());
        Buf { s, ptr, len }
    }

    /// A zero-filled buffer of `n` values (at least one element is allocated).
    pub fn zeros<T: DeviceRepr + ValidAsZeroBits>(&self, n: usize) -> Buf<T> {
        let s = self.stream.alloc_zeros::<T>(n.max(1)).expect("device allocation");
        self.wrap(s, n)
    }

    /// A buffer holding `v`.
    pub fn upload<T: DeviceRepr>(&self, v: &[T]) -> Buf<T>
    where
        T: ValidAsZeroBits,
    {
        if v.is_empty() {
            return self.zeros(0);
        }
        let s = self.stream.clone_htod(v).expect("host to device copy");
        self.wrap(s, v.len())
    }

    /// Overwrites `b[..v.len()]` with `v`.
    pub fn write<T: DeviceRepr>(&self, b: &mut Buf<T>, v: &[T]) {
        assert!(v.len() <= b.len);
        if v.is_empty() {
            return;
        }
        let mut view = b.s.slice_mut(0..v.len());
        self.stream.memcpy_htod(v, &mut view).expect("host to device copy");
    }

    /// Copies `v` to the device address `dst` (stream ordered; `v` is read
    /// before the call returns for pageable memory).
    pub fn htod<T: DeviceRepr>(&self, dst: u64, v: &[T]) {
        if v.is_empty() {
            return;
        }
        self.ctx.bind_to_thread().unwrap();
        unsafe { result::memcpy_htod_async(dst, v, self.stream.cu_stream() as sys::CUstream) }.expect("host to device copy");
        self.sync();
    }

    /// Host copy of `b[..n]`; synchronises.
    pub fn download<T: DeviceRepr + ValidAsZeroBits + Clone + Default>(&self, b: &Buf<T>, n: usize) -> Vec<T> {
        if n == 0 {
            return Vec::new();
        }
        let mut v = vec![T::default(); n];
        let view = b.s.slice(0..n);
        self.stream.memcpy_dtoh(&view, &mut v).expect("device to host copy");
        self.sync();
        v
    }

    /// Device-to-device copy of `n` values.
    pub fn copy<T: DeviceRepr>(&self, dst: u64, src: u64, n: usize) {
        if n == 0 {
            return;
        }
        let bytes = n * std::mem::size_of::<T>();
        self.ctx.bind_to_thread().unwrap();
        unsafe { result::memcpy_dtod_async(dst, src, bytes, self.stream.cu_stream() as sys::CUstream) }.expect("dtod");
    }

    /// Zeroes `n` floats at `p`.
    pub fn memzero(&self, p: u64, n_bytes: usize) {
        if n_bytes == 0 {
            return;
        }
        self.ctx.bind_to_thread().unwrap();
        unsafe { result::memset_d8_async(p, 0, n_bytes, self.stream.cu_stream() as sys::CUstream) }.expect("memset");
    }

    pub fn sync(&self) {
        self.stream.synchronize().expect("kernel failure");
    }

    /// Launches `name` on `grid` blocks of `block` threads.
    pub fn launch3(&self, name: &str, grid: (u32, u32, u32), block: u32, args: &[Arg]) {
        if grid.0 == 0 || grid.1 == 0 || grid.2 == 0 {
            return;
        }
        let f = self.funcs.get(name).unwrap_or_else(|| panic!("unknown kernel {name}"));
        let mut values: Vec<u64> = args
            .iter()
            .map(|a| match *a {
                Arg::Ptr(p) => p,
                Arg::I64(v) => v as u64,
                Arg::I32(v) => v as u32 as u64,
                Arg::F32(v) => v.to_bits() as u64,
                Arg::F64(v) => v.to_bits(),
            })
            .collect();
        let mut params: Vec<*mut c_void> = values.iter_mut().map(|v| v as *mut u64 as *mut c_void).collect();
        let t0 = self.prof_start();
        unsafe { result::launch_kernel(f.cu_function(), grid, (block, 1, 1), 0, self.stream.cu_stream() as sys::CUstream, &mut params) }
            .unwrap_or_else(|e| panic!("launch {name}: {e:?}"));
        self.prof_end(name, t0);
        if self.debug {
            self.stream.synchronize().unwrap_or_else(|e| panic!("kernel {name}: {e:?}"));
        }
    }

    pub fn launch2(&self, name: &str, grid: (u32, u32), block: u32, args: &[Arg]) {
        self.launch3(name, (grid.0, grid.1, 1), block, args)
    }

    /// One thread per element of `n`.
    pub fn launch1(&self, name: &str, n: usize, args: &[Arg]) {
        if n == 0 {
            return;
        }
        let block = 256usize;
        let grid = n.div_ceil(block);
        assert!(grid < (1usize << 31), "{name}: grid too large");
        self.launch3(name, (grid as u32, 1, 1), block as u32, args);
    }

    /// Row-major `C[m,n] = alpha op(A) op(B) + beta C` (`ta`: A is stored
    /// transposed, i.e. A^T is `k x m` row-major), leading dimensions in
    /// elements.  cuBLAS is column-major: row-major C = A B is column-major
    /// C^T = B^T A^T.
    #[allow(clippy::too_many_arguments)]
    pub fn gemm(&self, ta: bool, tb: bool, m: usize, n: usize, k: usize, alpha: f32, a: u64, lda: usize, b: u64, ldb: usize, beta: f32, c: u64, ldc: usize) {
        if m == 0 || n == 0 {
            return;
        }
        let opb = if tb { cublas::OP_T } else { cublas::OP_N };
        let opa = if ta { cublas::OP_T } else { cublas::OP_N };
        let t0 = self.prof_start();
        unsafe { self.blas.sgemm(self.handle, opb, opa, n, m, k, alpha, b, ldb, a, lda, beta, c, ldc) }.expect("sgemm");
        if self.prof.is_some() {
            self.prof_end(&format!("sgemm {}{} {m}x{n}x{k}", if ta { "T" } else { "N" }, if tb { "T" } else { "N" }), t0);
        }
        if self.debug {
            self.stream.synchronize().expect("sgemm");
        }
    }
}

impl Drop for Gpu {
    fn drop(&mut self) {
        self.blas.destroy(self.handle);
    }
}

impl Gpu {
    fn prof_start(&self) -> Option<std::time::Instant> {
        self.prof.as_ref().map(|_| {
            self.sync();
            std::time::Instant::now()
        })
    }

    fn prof_end(&self, key: &str, t0: Option<std::time::Instant>) {
        if let (Some(p), Some(t0)) = (&self.prof, t0) {
            self.sync();
            let mut m = p.borrow_mut();
            let e = m.entry(key.to_string()).or_insert((0.0, 0));
            e.0 += t0.elapsed().as_secs_f64();
            e.1 += 1;
        }
    }

    /// The `HPX_PROFILE` table (kernels and GEMM shapes by total time).
    pub fn profile_report(&self) {
        if let Some(p) = &self.prof {
            let m = p.borrow();
            let mut v: Vec<_> = m.iter().collect();
            v.sort_by(|a, b| b.1 .0.partial_cmp(&a.1 .0).unwrap());
            let tot: f64 = v.iter().map(|x| x.1 .0).sum();
            eprintln!("profile (synchronised): total {tot:.3} s");
            for (k, (t, n)) in v.iter().take(40) {
                eprintln!("  {:>8.3} s {:>5.1}% {:>7} calls  {k}", t, 100.0 * t / tot, n);
            }
        }
    }
}
