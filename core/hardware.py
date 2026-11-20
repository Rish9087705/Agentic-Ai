"""
Hardware detection.

Figures out what the current machine can do (CPU cores, RAM, NVIDIA / Apple /
AMD GPU and its memory) without importing any heavy ML framework, so every
other component can pick the fastest setting that fits.
"""
import ctypes
import glob
import logging
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import config

log = logging.getLogger("hardware")


@dataclass(frozen=True)
class HardwareProfile:
    os: str
    arch: str
    cpu_physical: int
    cpu_logical: int
    ram_total_gb: float
    ram_available_gb: float
    gpu_backend: str  # "cuda" | "metal" | "rocm" | "none"
    gpu_name: Optional[str] = None
    vram_total_gb: float = 0.0
    vram_free_gb: float = 0.0

    @property
    def has_gpu(self) -> bool:
        return self.gpu_backend != "none"

    @property
    def is_cuda(self) -> bool:
        return self.gpu_backend == "cuda"

    @property
    def gpu_memory_gb(self) -> float:
        """Memory usable by the GPU (unified memory on Apple silicon)."""
        if self.gpu_backend == "metal":
            # macOS lets the GPU use roughly 2/3 of unified memory by default
            return round(self.ram_total_gb * 0.66, 1)
        return self.vram_total_gb

    def describe(self) -> str:
        lines = [
            f"OS / arch      : {self.os} / {self.arch}",
            f"CPU            : {self.cpu_physical} cores / {self.cpu_logical} threads",
            f"RAM            : {self.ram_available_gb:.1f} GB free of {self.ram_total_gb:.1f} GB",
        ]
        if self.has_gpu:
            mem = (
                f"{self.vram_free_gb:.1f} GB free of {self.vram_total_gb:.1f} GB"
                if self.vram_total_gb
                else f"unified memory (~{self.gpu_memory_gb:.1f} GB usable)"
            )
            lines.append(f"GPU            : {self.gpu_name} [{self.gpu_backend}] {mem}")
        else:
            lines.append("GPU            : none detected (CPU mode)")
        return "\n".join(lines)


def _cpu_counts():
    logical = os.cpu_count() or 1
    physical = None
    try:
        import psutil

        physical = psutil.cpu_count(logical=False)
    except Exception:
        pass
    return max(1, physical or max(1, logical // 2)), logical


def _ram_gb():
    try:
        import psutil

        vm = psutil.virtual_memory()
        return vm.total / 1e9, vm.available / 1e9
    except Exception:
        pass
    try:  # Linux fallback without psutil
        info = {}
        with open("/proc/meminfo") as f:
            for line in f:
                k, v = line.split(":", 1)
                info[k] = int(v.split()[0]) * 1024
        return info["MemTotal"] / 1e9, info.get("MemAvailable", info["MemFree"]) / 1e9
    except Exception:
        return 8.0, 4.0


def _query_nvidia():
    exe = shutil.which("nvidia-smi")
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        )
    except Exception:
        return None
    if out.returncode != 0:
        return None
    best = None
    for line in out.stdout.strip().splitlines():
        try:
            name, total, free = [x.strip() for x in line.split(",")]
            gpu = (name, float(total) / 1024, float(free) / 1024)
        except ValueError:
            continue
        if best is None or gpu[2] > best[2]:
            best = gpu
    return best


def _query_rocm():
    exe = shutil.which("rocm-smi")
    if not exe:
        return None
    try:
        out = subprocess.run([exe, "--showmeminfo", "vram", "--csv"], capture_output=True, text=True, timeout=5)
        rows = [r.split(",") for r in out.stdout.strip().splitlines()[1:]]
        total, used = int(rows[0][1]) / 1e9, int(rows[0][2]) / 1e9
        return ("AMD GPU", total, total - used)
    except Exception:
        return ("AMD GPU", 0.0, 0.0)


@lru_cache(maxsize=1)
def detect() -> HardwareProfile:
    cpu_physical, cpu_logical = _cpu_counts()
    ram_total, ram_avail = _ram_gb()
    system, arch = platform.system(), platform.machine().lower()

    backend, name, vtotal, vfree = "none", None, 0.0, 0.0
    forced = config.DEVICE
    if forced != "cpu":
        nv = _query_nvidia() if forced in ("auto", "cuda") else None
        if nv:
            backend, (name, vtotal, vfree) = "cuda", nv
        elif system == "Darwin" and arch in ("arm64", "aarch64") and forced in ("auto", "metal", "mps"):
            backend, name = "metal", "Apple Silicon"
        elif forced in ("auto", "rocm"):
            amd = _query_rocm()
            if amd:
                backend, (name, vtotal, vfree) = "rocm", amd

    return HardwareProfile(
        os=system, arch=arch,
        cpu_physical=cpu_physical, cpu_logical=cpu_logical,
        ram_total_gb=round(ram_total, 1), ram_available_gb=round(ram_avail, 1),
        gpu_backend=backend, gpu_name=name,
        vram_total_gb=round(vtotal, 2), vram_free_gb=round(vfree, 2),
    )


def vram_free_now() -> float:
    """Fresh reading of free VRAM (GB); other components may have allocated since detect()."""
    hw = detect()
    if hw.is_cuda:
        nv = _query_nvidia()
        if nv:
            return nv[2]
    if hw.gpu_backend == "metal":
        return hw.gpu_memory_gb
    return hw.vram_free_gb


def ort_cuda_options() -> dict:
    """
    ONNX Runtime CUDA provider options for the small embedding / reranking
    models: a hard memory cap so they never crowd the LLM out of VRAM.
    """
    return {"arena_extend_strategy": "kSameAsRequested", "gpu_mem_limit": 384 * 1024 * 1024,
            "cudnn_conv_algo_search": "HEURISTIC"}


def with_fresh_vram(hw: "HardwareProfile") -> "HardwareProfile":
    """Copy of the profile with free VRAM re-read right now."""
    import dataclasses

    if not hw.is_cuda:
        return hw
    nv = _query_nvidia()
    return dataclasses.replace(hw, vram_free_gb=round(nv[2], 2)) if nv else hw


_cuda_libs_loaded = False


def preload_cuda_libs() -> None:
    """
    Make CUDA runtime libraries shipped as pip wheels (nvidia-cublas-cu12,
    nvidia-cudnn-cu12, ...) visible to llama.cpp and CTranslate2, so a GPU
    works without a system-wide CUDA toolkit install.
    """
    global _cuda_libs_loaded
    if _cuda_libs_loaded or not detect().is_cuda:
        return
    _cuda_libs_loaded = True

    roots = {sysconfig.get_paths()["purelib"], sysconfig.get_paths()["platlib"]}
    nvidia_dirs = [d for r in roots for d in glob.glob(os.path.join(r, "nvidia", "*"))]
    if not nvidia_dirs:
        return

    if sys.platform == "win32":
        for d in nvidia_dirs:
            bin_dir = os.path.join(d, "bin")
            if os.path.isdir(bin_dir):
                os.add_dll_directory(bin_dir)
                os.environ["PATH"] = bin_dir + os.pathsep + os.environ.get("PATH", "")
        return

    libs = sorted(p for d in nvidia_dirs for p in glob.glob(os.path.join(d, "lib", "lib*.so*")))
    # Libraries depend on each other; retry until no further progress is made.
    pending = libs
    while pending:
        failed = []
        for lib in pending:
            try:
                ctypes.CDLL(lib, mode=ctypes.RTLD_GLOBAL)
            except OSError:
                failed.append(lib)
        if len(failed) == len(pending):
            break
        pending = failed
    log.debug("preloaded %d CUDA libraries from pip wheels", len(libs) - len(pending))
