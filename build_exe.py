#!/usr/bin/env python3
"""
Package the app as a standalone folder with PyInstaller (no Python needed on
the target machine). Models are still downloaded on first run next to the
executable, so the build stays small.

    python build_exe.py            # -> dist/agentic-ai/agentic-ai(.exe)

Build on the OS you are targeting (PyInstaller does not cross-compile). For a
GPU build, run this from an environment where `python install.py` detected
the GPU; the CUDA runtime wheels are bundled automatically.
"""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent

HIDDEN = [
    "llama_cpp", "fastembed", "onnxruntime", "faiss", "faiss.loader", "faiss.swigfaiss", "pymupdf", "pypdf",
    "docx", "pptx", "openpyxl",
    "faster_whisper", "ctranslate2", "yt_dlp", "pyttsx3", "piper", "rapidocr_onnxruntime",
    "fastapi", "uvicorn", "sse_starlette", "multipart", "tokenizers", "huggingface_hub",
]
COLLECT = ["llama_cpp", "fastembed", "onnxruntime", "faiss", "ctranslate2", "faster_whisper", "piper",
           "rapidocr_onnxruntime", "yt_dlp", "pyttsx3", "nvidia", "pymupdf", "pypdf", "docx", "pptx", "openpyxl",
           "tokenizers", "huggingface_hub", "sse_starlette", "multipart"]


def main():
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])

    if not (ROOT / "web" / "dist" / "index.html").exists() and shutil.which("npm"):
        subprocess.check_call(["npm", "install", "--no-audit", "--no-fund"], cwd=ROOT / "web")
        subprocess.check_call(["npm", "run", "build"], cwd=ROOT / "web")

    sep = ";" if sys.platform == "win32" else ":"
    icon = ROOT / "packaging" / ("agentic-ai.ico" if sys.platform == "win32" else "agentic-ai.png")
    cmd = [sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--name", "agentic-ai",
           "--paths", str(ROOT), "--add-data", f"{ROOT / 'web' / 'dist'}{sep}web/dist",
           "--add-data", f"{ROOT / 'tests' / 'eval'}{sep}tests/eval",
           "--add-data", f"{ROOT / '.env.example'}{sep}.",
           "--add-data", f"{ROOT / 'packaging' / 'agentic-ai.png'}{sep}packaging"]
    if icon.exists():
        cmd += ["--icon", str(icon)]
    for mod in HIDDEN:
        cmd += ["--hidden-import", mod]
    for mod in COLLECT:
        cmd += ["--collect-all", mod]
    cmd.append(str(ROOT / "main.py"))
    print("$", " ".join(cmd))
    subprocess.check_call(cmd, cwd=ROOT)
    out = ROOT / "dist" / "agentic-ai"
    print(f"\nBuilt: {out}\nRun:   {out / 'agentic-ai'} setup   (once)   then   {out / 'agentic-ai'} app")
    print("Installers: ./packaging/build_deb.sh (Linux .deb)   |   iscc packaging\\installer.iss (Windows setup .exe)")


if __name__ == "__main__":
    main()
