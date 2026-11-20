#!/usr/bin/env python3
"""
One-command, hardware-aware installer.

    python install.py            # auto-detect GPU, create .venv, install everything
    python install.py --cpu      # force CPU-only packages
    python install.py --no-venv  # install into the current interpreter

NVIDIA GPU -> prebuilt CUDA llama.cpp wheel + CUDA runtime wheels (no CUDA toolkit needed)
Apple M-series -> llama.cpp with Metal
AMD (ROCm) -> llama.cpp built with HIP
Otherwise -> CPU build
"""
import argparse
import os
import platform
import shutil
import subprocess
import sys
import venv
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LLAMA_VERSION = "0.3.19"
WHEEL_INDEX = "https://abetlen.github.io/llama-cpp-python/whl"
CUDA_RUNTIME = ["nvidia-cuda-runtime-cu12", "nvidia-cublas-cu12", "nvidia-cudnn-cu12",
                "nvidia-curand-cu12", "nvidia-cufft-cu12"]
ORT_CUDA12_INDEX = "https://aiinfra.pkgs.visualstudio.com/PublicPackages/_packaging/onnxruntime-cuda-12/pypi/simple/"


def run(cmd, env=None, cwd=None):
    print("$", " ".join(cmd))
    return subprocess.run(cmd, env={**os.environ, **(env or {})}, cwd=cwd).returncode == 0


def llama_works(py: str) -> bool:
    """True if the installed llama-cpp-python actually loads (prebuilt wheels can be broken)."""
    return subprocess.run([py, "-c", "import llama_cpp"], capture_output=True).returncode == 0


def detect_gpu() -> str:
    if shutil.which("nvidia-smi") and subprocess.run(["nvidia-smi", "-L"], capture_output=True).returncode == 0:
        return "cuda"
    if platform.system() == "Darwin" and platform.machine() == "arm64":
        return "metal"
    if shutil.which("rocm-smi") or shutil.which("hipconfig"):
        return "rocm"
    return "cpu"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cpu", action="store_true", help="force CPU-only install")
    ap.add_argument("--no-venv", action="store_true", help="install into the current Python")
    ap.add_argument("--build-web", action="store_true", help="rebuild the React web UI even if already built")
    args = ap.parse_args()

    if sys.version_info < (3, 9):
        sys.exit("Python 3.9+ is required.")

    if args.no_venv:
        py = sys.executable
    else:
        venv_dir = ROOT / ".venv"
        if not venv_dir.exists():
            print(f"Creating virtual environment in {venv_dir} ...")
            venv.create(venv_dir, with_pip=True)
        py = str(venv_dir / ("Scripts/python.exe" if os.name == "nt" else "bin/python"))

    uv = shutil.which("uv")
    pip = [uv, "pip", "install", "--python", py] if uv else [py, "-m", "pip", "install"]
    if not uv:
        run([py, "-m", "pip", "install", "-U", "pip"])

    gpu = "cpu" if args.cpu else detect_gpu()
    print(f"\nDetected accelerator: {gpu}\n")

    if not run(pip + ["-r", str(ROOT / "requirements.txt")]):
        sys.exit("Failed to install base requirements.")

    llama = f"llama-cpp-python=={LLAMA_VERSION}"
    extra = ["--index-strategy", "unsafe-best-match"] if uv else []
    ok = False
    if gpu == "cuda":
        run(pip + CUDA_RUNTIME)
        # GPU embeddings: CUDA 12 builds of onnxruntime live on Microsoft's index (1.30+ need CUDA 13).
        run(pip + ["onnxruntime-gpu<1.30", "--extra-index-url", ORT_CUDA12_INDEX] + extra)
        for cu in ("cu124", "cu123", "cu122", "cu121"):
            if run(pip + [llama, "--extra-index-url", f"{WHEEL_INDEX}/{cu}"] + extra):
                ok = True
                break
        if not ok and shutil.which("nvcc"):
            ok = run(pip + ["--no-binary", "llama-cpp-python", llama], env={"CMAKE_ARGS": "-DGGML_CUDA=on"})
    elif gpu == "metal":
        ok = run(pip + [llama, "--extra-index-url", f"{WHEEL_INDEX}/metal"] + extra) or \
            run(pip + [llama], env={"CMAKE_ARGS": "-DGGML_METAL=on"})
    elif gpu == "rocm":
        ok = run(pip + ["--no-binary", "llama-cpp-python", llama], env={"CMAKE_ARGS": "-DGGML_HIP=on"})

    if ok and not llama_works(py):
        print("\nThe prebuilt llama.cpp wheel does not load on this system; trying other builds.\n")
        ok = False
    if not ok:
        if gpu != "cpu":
            print("\nGPU build unavailable; falling back to the CPU build.\n")
        # Prebuilt CPU wheels first, verified; the Linux x86_64 ones are sometimes mis-built
        # (musl-linked), so compiling from source is the reliable last resort.
        ok = run(pip + [llama, "--extra-index-url", f"{WHEEL_INDEX}/cpu"] + extra) and llama_works(py)
        if not ok:
            print("\nCompiling llama.cpp from source (needs a C/C++ compiler and CMake; a few minutes)...\n")
            ok = run(pip + ["--no-binary", "llama-cpp-python", "--reinstall", llama]) and llama_works(py)
    if not ok:
        sys.exit("Failed to install a working llama-cpp-python. Install a C/C++ compiler and CMake "
                 "(Debian/Ubuntu: sudo apt install build-essential cmake) and run this installer again.")

    web = ROOT / "web"
    if (web / "package.json").exists() and shutil.which("npm"):
        if not (web / "dist" / "index.html").exists() or args.build_web:
            print("\nBuilding the web UI...\n")
            if run(["npm", "install", "--no-audit", "--no-fund"], cwd=web):
                run(["npm", "run", "build"], cwd=web)
    elif not (web / "dist" / "index.html").exists():
        print("\nNode.js/npm not found: the web UI will not be available (CLI still works). "
              "Install Node 18+ and run `python install.py --build-web`.")

    print("\nVerifying installation...\n")
    run([py, str(ROOT / "main.py"), "info"])
    activate = ".venv\\Scripts\\activate" if os.name == "nt" else "source .venv/bin/activate"
    print("\nDone. Start the app with:\n")
    print(f"  {activate}\n  python main.py\n" if not args.no_venv else "  python main.py\n")


if __name__ == "__main__":
    main()
