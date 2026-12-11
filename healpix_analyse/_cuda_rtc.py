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

_LOCK = threading.RLock()  # reentrant: _module() calls _load_libs() while holding it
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


def _nvrtc_version(lib):
    major, minor = ctypes.c_int(), ctypes.c_int()
    if lib.nvrtcVersion(ctypes.byref(major), ctypes.byref(minor)) != _NVRTC_SUCCESS:
        raise OSError("nvrtcVersion failed")
    return major.value, minor.value


def _torch_cuda_major():
    try:
        return int(str(torch.version.cuda).split(".")[0])
    except (TypeError, ValueError):
        return None


def _choose_nvrtc(found, torch_major, driver):
    """Index in ``found`` [(name, (major, minor)), ...] of the NVRTC to use, or None.

    A cubin made by an NVRTC of a newer major version than the driver does
    not load ("device kernel image is invalid"), so those are excluded.
    Among the others: the first of the major version PyTorch was built with
    (its own NVRTC, which several CUDA versions installed side by side must
    not hide), else the newest.
    """
    ok = [i for i, (_, v) in enumerate(found) if driver is None or v[0] <= driver[0]]
    if not ok:
        return None
    same = [i for i in ok if found[i][1][0] == torch_major]
    if same:
        return same[0]
    return max(ok, key=lambda i: found[i][1])


def _driver_version(cuda):
    v = ctypes.c_int()
    if cuda.cuDriverGetVersion(ctypes.byref(v)) != _CUDA_SUCCESS or v.value <= 0:
        return None
    return v.value // 1000, (v.value % 1000) // 10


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
            driver = _driver_version(cuda)
            libs, found, errs, names = [], [], [], set()
            for cand in _candidates_nvrtc():
                try:
                    lib = ctypes.CDLL(cand)
                    ver = _nvrtc_version(lib)
                except (OSError, AttributeError) as e:
                    errs.append(f"{cand}: {e}")
                    continue
                if lib._name in names:
                    continue
                names.add(lib._name)
                libs.append(lib)
                found.append((cand, ver))
                if os.environ.get("HEALPIX_NVRTC") and len(found) == 1:
                    break  # the user's choice
                if ver[0] == _torch_cuda_major() and (driver is None or ver[0] <= driver[0]):
                    break  # PyTorch's own: no need to look further
            i = _choose_nvrtc(found, _torch_cuda_major(), driver)
            if i is None:
                seen = ", ".join(f"{n} ({v[0]}.{v[1]})" for n, v in found)
                raise OSError(
                    "no usable libnvrtc: "
                    + (
                        f"found {seen}, all newer than the driver (CUDA {driver[0]}.{driver[1]})"
                        if found
                        else "not found (" + "; ".join(errs[-3:]) + ")"
                    )
                )
            nvrtc = libs[i]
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
            for fn in ("cuDevicePrimaryCtxRetain", "cuCtxSetCurrent", "cuCtxGetCurrent"):
                getattr(cuda, fn)  # the driver must export them (CUDA >= 7)
            cuda.cuInit.argtypes = [ctypes.c_uint]
            cuda.cuDeviceGet.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int]
            cuda.cuDevicePrimaryCtxRetain.argtypes = [
                ctypes.POINTER(ctypes.c_void_p),
                ctypes.c_int,
            ]
            cuda.cuCtxSetCurrent.argtypes = [ctypes.c_void_p]
            cuda.cuCtxGetCurrent.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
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


_CTX = {}  # device index -> the primary context of that device (retained once)


def _make_current(cuda, dev):
    """Make the primary context of ``dev`` current on the calling thread.

    PyTorch runs on the primary context, but it is not always current on the
    thread that launches: the autograd engine runs the backward pass on a
    thread of its own, and CUDA runtimes before 12 make it current only at
    their first call on a thread.  The driver API needs it current, so it is
    set explicitly (one cheap check when it already is).
    """
    ctx = _CTX.get(dev)
    if ctx is None:
        with _LOCK:
            ctx = _CTX.get(dev)
            if ctx is None:
                _cu_check(cuda, cuda.cuInit(0), "cuInit")
                cudev = ctypes.c_int()
                _cu_check(cuda, cuda.cuDeviceGet(ctypes.byref(cudev), dev), "cuDeviceGet")
                ctx = ctypes.c_void_p()
                _cu_check(
                    cuda,
                    cuda.cuDevicePrimaryCtxRetain(ctypes.byref(ctx), cudev.value),
                    "cuDevicePrimaryCtxRetain",
                )
                _CTX[dev] = ctx
    cur = ctypes.c_void_p()
    if cuda.cuCtxGetCurrent(ctypes.byref(cur)) != _CUDA_SUCCESS or cur.value != ctx.value:
        _cu_check(cuda, cuda.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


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
        self._errors = {}  # device index -> why the module cannot be built there

    @staticmethod
    def _index(device):
        device = torch.device(device)
        return device.index if device.index is not None else torch.cuda.current_device()

    def _module(self, device):
        dev = self._index(device)
        entry = self._mods.get(dev)
        if entry is not None:
            return entry
        with _LOCK:  # reentrant: _load_libs and _make_current take it too
            entry = self._mods.get(dev)
            if entry is not None:
                return entry
            if dev in self._errors:
                raise RuntimeError(self._errors[dev])
            try:
                libs = _load_libs()
                if isinstance(libs, Exception):
                    raise RuntimeError(f"NVRTC kernels unavailable: {libs}")
                nvrtc, cuda = libs
                torch.empty(1, device=f"cuda:{dev}")  # PyTorch initialises the device
                _make_current(cuda, dev)
                major, minor = torch.cuda.get_device_capability(dev)
                image, _ = _compile(nvrtc, self.source, self.name, major, minor)
                mod = ctypes.c_void_p()
                _cu_check(cuda, cuda.cuModuleLoadData(ctypes.byref(mod), image), "cuModuleLoadData")
            except Exception as e:
                self._errors[dev] = str(e)
                raise
            entry = (mod, {})
            self._mods[dev] = entry
            return entry

    def error(self, device):
        """None when the module compiles and loads on ``device`` (cached), else the reason."""
        try:
            self._module(device)
        except Exception as e:
            return str(e)
        return None

    def function(self, name, device):
        mod, funcs = self._module(device)
        f = funcs.get(name)
        if f is None:
            _, cuda = _LIBS
            _make_current(cuda, self._index(device))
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
        _make_current(cuda, self._index(device))
        res = cuda.cuLaunchKernel(f, *grid, *block, 0, ctypes.c_void_p(stream), ptrs, None)
        _cu_check(cuda, res, f"cuLaunchKernel({name})")
