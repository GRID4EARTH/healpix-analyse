//! The few cuBLAS entry points of the trainer (SGEMM), loaded at run time:
//! `HPX_CUBLAS` (a path) if set, else `libcublas.so` and its versioned
//! names on the library path (`cublas64_*.dll` on Windows).  The C
//! interface used here (`cublas*_v2`) is the same in cuBLAS 11 to 13.

use libloading::Library;
use std::ffi::{c_int, c_void};
use std::sync::OnceLock;

pub type Handle = *mut c_void;
pub const OP_N: c_int = 0;
pub const OP_T: c_int = 1;

type Sgemm = unsafe extern "C" fn(Handle, c_int, c_int, c_int, c_int, c_int, *const f32, *const f32, c_int, *const f32, c_int, *const f32, *mut f32, c_int) -> c_int;

pub struct CuBlas {
    _lib: Library,
    create: unsafe extern "C" fn(*mut Handle) -> c_int,
    destroy: unsafe extern "C" fn(Handle) -> c_int,
    set_stream: unsafe extern "C" fn(Handle, *mut c_void) -> c_int,
    set_math_mode: unsafe extern "C" fn(Handle, c_int) -> c_int,
    sgemm: Sgemm,
}

unsafe impl Send for CuBlas {}
unsafe impl Sync for CuBlas {}

fn check(code: c_int, what: &str) -> Result<(), String> {
    if code == 0 {
        Ok(())
    } else {
        Err(format!("cuBLAS {what}: error {code}"))
    }
}

fn load() -> Result<CuBlas, String> {
    let names: Vec<String> = match std::env::var("HPX_CUBLAS") {
        Ok(p) => vec![p],
        Err(_) => [
            "libcublas.so",
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so.11",
            "cublas64_13.dll",
            "cublas64_12.dll",
            "cublas64_11.dll",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect(),
    };
    let lib = names
        .iter()
        .find_map(|n| unsafe { Library::new(n.as_str()) }.ok())
        .ok_or_else(|| format!("cuBLAS not found ({}): add its directory to LD_LIBRARY_PATH or set HPX_CUBLAS", names.join(", ")))?;
    unsafe {
        macro_rules! sym {
            ($name:literal) => {
                *lib.get($name).map_err(|e| format!("cuBLAS {}: {e}", String::from_utf8_lossy($name)))?
            };
        }
        Ok(CuBlas {
            create: sym!(b"cublasCreate_v2"),
            destroy: sym!(b"cublasDestroy_v2"),
            set_stream: sym!(b"cublasSetStream_v2"),
            set_math_mode: sym!(b"cublasSetMathMode"),
            sgemm: sym!(b"cublasSgemm_v2"),
            _lib: lib,
        })
    }
}

/// The library, loaded once per process.
pub fn cublas() -> Result<&'static CuBlas, String> {
    static LIB: OnceLock<Result<CuBlas, String>> = OnceLock::new();
    LIB.get_or_init(load).as_ref().map_err(|e| e.clone())
}

impl CuBlas {
    pub fn handle(&self, stream: *mut c_void) -> Result<Handle, String> {
        let mut h: Handle = std::ptr::null_mut();
        unsafe {
            check((self.create)(&mut h), "create")?;
            check((self.set_stream)(h, stream), "stream")?;
            // CUBLAS_PEDANTIC_MATH is not needed: the default math mode is IEEE fp32.
        }
        Ok(h)
    }

    /// TF32 tensor cores for SGEMM (`CUBLAS_TF32_TENSOR_OP_MATH`): faster
    /// on Ampere and later, ~1e-3 relative error.  Off by default.
    pub fn set_tf32(&self, h: Handle, on: bool) -> Result<(), String> {
        unsafe { check((self.set_math_mode)(h, if on { 3 } else { 0 }), "math mode") }
    }

    pub fn destroy(&self, h: Handle) {
        unsafe {
            (self.destroy)(h);
        }
    }

    /// Column-major SGEMM on device addresses.
    ///
    /// # Safety
    /// The addresses must hold the matrices with the given leading dimensions.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn sgemm(&self, h: Handle, ta: c_int, tb: c_int, m: usize, n: usize, k: usize, alpha: f32, a: u64, lda: usize, b: u64, ldb: usize, beta: f32, c: u64, ldc: usize) -> Result<(), String> {
        check(
            (self.sgemm)(h, ta, tb, m as c_int, n as c_int, k as c_int, &alpha, a as *const f32, lda as c_int, b as *const f32, ldb as c_int, &beta, c as *mut f32, ldc as c_int),
            "sgemm",
        )
    }
}
