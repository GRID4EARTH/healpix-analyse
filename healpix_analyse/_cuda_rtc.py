"""Raw CUDA kernels compiled at run time by NVRTC, launched from PyTorch.

This module loads ``libnvrtc`` (shipped with the CUDA wheels of PyTorch) and
the CUDA driver (``libcuda``) with :mod:`ctypes`, compiles a CUDA C source
for the GPU of the machine, and launches its kernels on the current PyTorch
stream.  It needs neither a C compiler, nor ``nvcc``, nor Triton: only the
NVIDIA driver and NVRTC, which every CUDA build of PyTorch already depends
on.  This is the fallback of the fused GPU paths on machines without a C
compiler (Triton compiles a launcher with one).

Usage::

    mod = RtcModule(SOURCE)              # SOURCE: extern "C" __global__ kernels
    mod.launch("name", grid, block, [tensor, 3, 1.5, None], types="ppif")

Argument types: ``p`` a tensor (or None: a null pointer), ``i`` int32,
``l`` int64, ``f`` float32, ``d`` float64.

The compiled module is cached per (source, device).  ``HEALPIX_NVRTC`` and
``HEALPIX_LIBCUDA`` may point to the library files.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import glob
import os
import sys
import threading

import torch

__all__ = ["rtc_available", "rtc_error", "RtcModule"]

_LOCK = threading.RLock()  # _module() calls _load_libs() while holding it
_LIBS = None  # (nvrtc, cuda) once loaded, or an Exception
_NVRTC_SUCCESS = 0
_CUDA_SUCCESS = 0


def _candidates_nvrtc():
    env = os.environ.get("HEALPIX_NVRTC")
    if env:
        yield env
    win = sys.platform.startswith("win")
    pats = ["nvrtc64_*.dll"] if win else ["libnvrtc.so*", "libnvrtc-*.so*"]
    roots = [os.path.join(os.path.dirname(torch.__file__), "lib")]
    for sp in {os.path.dirname(os.path.dirname(torch.__file__))}:
        roots += glob.glob(os.path.join(sp, "nvidia", "*", "lib"))
        roots += glob.glob(os.path.join(sp, "nvidia", "*", "bin"))
    for var in ("CUDA_HOME", "CUDA_PATH", "CONDA_PREFIX"):
        if os.environ.get(var):
            roots += [os.path.join(os.environ[var], d) for d in ("lib64", "lib", "bin")]
    seen = set()
    for r in roots:
        for pat in pats:
            for f in sorted(glob.glob(os.path.join(r, pat)), reverse=True):
                if "builtins" in os.path.basename(f) or f in seen:
                    continue
                seen.add(f)
                yield f
    name = ctypes.util.find_library("nvrtc")
    if name:
        yield name
    yield "nvrtc64_120_0.dll" if win else "libnvrtc.so"


def _load_libs():
    global _LIBS
    with _LOCK:
        if _LIBS is not None:
            return _LIBS
        try:
            cuda_name = os.environ.get("HEALPIX_LIBCUDA") or (
                "nvcuda.dll" if sys.platform.startswith("win") else "libcuda.so.1"
            )
            cuda = ctypes.CDLL(cuda_name)
            nvrtc = None
            errs = []
            for cand in _candidates_nvrtc():
                try:
                    nvrtc = ctypes.CDLL(cand)
                    nvrtc.nvrtcVersion  # noqa: B018 - the symbol must exist
                    break
                except (OSError, AttributeError) as e:
                    errs.append(f"{cand}: {e}")
                    nvrtc = None
            if nvrtc is None:
                raise OSError("libnvrtc not found (" + "; ".join(errs[-3:]) + ")")
            nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p
            cuda.cuGetErrorString.argtypes = [ctypes.c_int, ctypes.POINTER(ctypes.c_char_p)]
            cuda.cuLaunchKernel.argtypes = [
                ctypes.c_void_p,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_uint,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_void_p,
            ]
            _LIBS = (nvrtc, cuda)
        except Exception as e:  # pragma: no cover - depends on the machine
            _LIBS = e
        return _LIBS


def rtc_error():
    """None when NVRTC kernels can run, else the reason (a string)."""
    if not torch.cuda.is_available():
        return "CUDA is not available"
    if torch.version.hip is not None:
        return "ROCm build of PyTorch"
    libs = _load_libs()
    if isinstance(libs, Exception):
        return str(libs)
    return None


def rtc_available() -> bool:
    """True when the NVRTC kernels can run (CUDA, libcuda and libnvrtc found)."""
    return rtc_error() is None


def _cu_check(cuda, res, what):
    if res != _CUDA_SUCCESS:
        s = ctypes.c_char_p()
        cuda.cuGetErrorString(res, ctypes.byref(s))
        msg = s.value.decode() if s.value else str(res)
        raise RuntimeError(f"CUDA driver error in {what}: {msg}")


def _compile(nvrtc, source, name, major, minor):
    """Source -> (image bytes, is_cubin).  Cubin for the exact arch when NVRTC knows it."""
    n_archs = ctypes.c_int()
    archs = []
    if hasattr(nvrtc, "nvrtcGetNumSupportedArchs"):
        if nvrtc.nvrtcGetNumSupportedArchs(ctypes.byref(n_archs)) == _NVRTC_SUCCESS:
            arr = (ctypes.c_int * n_archs.value)()
            nvrtc.nvrtcGetSupportedArchs(arr)
            archs = list(arr)
    want = major * 10 + minor
    if not archs or want in archs:
        arch, cubin = want, hasattr(nvrtc, "nvrtcGetCUBIN")
    else:  # a GPU newer than NVRTC: PTX of the newest arch it knows, JIT by the driver
        lower = [a for a in archs if a <= want]
        arch, cubin = (max(lower) if lower else min(archs)), False
    opts = [
        (f"--gpu-architecture={'sm' if cubin else 'compute'}_{arch}").encode(),
        b"--std=c++14",
        b"-default-device",
    ]
    prog = ctypes.c_void_p()
    res = nvrtc.nvrtcCreateProgram(
        ctypes.byref(prog), source.encode(), name.encode(), 0, None, None
    )
    if res != _NVRTC_SUCCESS:
        raise RuntimeError(f"nvrtcCreateProgram: {nvrtc.nvrtcGetErrorString(res).decode()}")
    try:
        c_opts = (ctypes.c_char_p * len(opts))(*opts)
        res = nvrtc.nvrtcCompileProgram(prog, len(opts), c_opts)
        if res != _NVRTC_SUCCESS:
            size = ctypes.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(size))
            log = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC compilation failed:\n" + log.value.decode(errors="replace"))
        size = ctypes.c_size_t()
        if cubin:
            nvrtc.nvrtcGetCUBINSize(prog, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetCUBIN(prog, buf)
        else:
            nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
            buf = ctypes.create_string_buffer(size.value)
            nvrtc.nvrtcGetPTX(prog, buf)
        return buf.raw, cubin
    finally:
        nvrtc.nvrtcDestroyProgram(ctypes.byref(prog))


_ARG_TYPES = {
    "i": ctypes.c_int32,
    "l": ctypes.c_int64,
    "f": ctypes.c_float,
    "d": ctypes.c_double,
}


class RtcModule:
    """A CUDA C source compiled by NVRTC, loaded lazily on each device it runs on."""

    def __init__(self, source: str, name: str = "healpix_kernels.cu"):
        self.source = source
        self.name = name
        self._mods = {}  # device index -> (CUmodule, {kernel name: CUfunction})

    def _module(self, device):
        dev = device.index if device.index is not None else torch.cuda.current_device()
        entry = self._mods.get(dev)
        if entry is not None:
            return entry
        with _LOCK:
            entry = self._mods.get(dev)
            if entry is not None:
                return entry
            libs = _load_libs()
            if isinstance(libs, Exception):
                raise RuntimeError(f"NVRTC kernels unavailable: {libs}")
            nvrtc, cuda = libs
            with torch.cuda.device(dev):
                torch.cuda.current_stream()  # the runtime makes the primary context current
                torch.empty(1, device=f"cuda:{dev}")
                major, minor = torch.cuda.get_device_capability(dev)
                image, _ = _compile(nvrtc, self.source, self.name, major, minor)
                mod = ctypes.c_void_p()
                _cu_check(cuda, cuda.cuModuleLoadData(ctypes.byref(mod), image), "cuModuleLoadData")
            entry = (mod, {})
            self._mods[dev] = entry
            return entry

    def function(self, name, device):
        mod, funcs = self._module(device)
        f = funcs.get(name)
        if f is None:
            _, cuda = _LIBS
            f = ctypes.c_void_p()
            _cu_check(
                cuda,
                cuda.cuModuleGetFunction(ctypes.byref(f), mod, name.encode()),
                f"cuModuleGetFunction({name})",
            )
            funcs[name] = f
        return f

    def launch(self, name, grid, block, args, types, device=None):
        """Launch kernel ``name`` on the current stream of ``device``.

        ``grid`` and ``block`` are ints or tuples of up to 3 ints; ``args``
        the kernel arguments, ``types`` one letter per argument (see the
        module docstring).
        """
        if device is None:
            device = next(a.device for a in args if isinstance(a, torch.Tensor))
        f = self.function(name, device)
        _, cuda = _LIBS
        grid = (grid,) if isinstance(grid, int) else tuple(grid)
        block = (block,) if isinstance(block, int) else tuple(block)
        grid = grid + (1,) * (3 - len(grid))
        block = block + (1,) * (3 - len(block))
        if grid[0] == 0 or grid[1] == 0 or grid[2] == 0:
            return
        if len(types) != len(args):
            raise ValueError(f"{name}: {len(args)} arguments, {len(types)} types")
        vals = []
        for a, t in zip(args, types):
            if t == "p":
                vals.append(ctypes.c_void_p(0 if a is None else a.data_ptr()))
            else:
                vals.append(_ARG_TYPES[t](a))
        ptrs = (ctypes.c_void_p * len(vals))(
            *[ctypes.cast(ctypes.byref(v), ctypes.c_void_p) for v in vals]
        )
        stream = torch.cuda.current_stream(device).cuda_stream
        with torch.cuda.device(device):
            res = cuda.cuLaunchKernel(f, *grid, *block, 0, ctypes.c_void_p(stream), ptrs, None)
        _cu_check(cuda, res, f"cuLaunchKernel({name})")
