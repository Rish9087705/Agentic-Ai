"""
Catalog of local GGUF models and hardware-aware selection.

Models are picked so they fit entirely in GPU memory when a GPU is available
(full offload is several times faster than a partial one), or in a safe share
of system RAM on CPU-only machines.
"""
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import config
from core.hardware import HardwareProfile

log = logging.getLogger("model")

GB = 1e9


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    filename: str
    size_gb: float
    n_layers: int
    kv_bytes_per_token: int  # fp16 KV cache: 2 * layers * kv_heads * head_dim * 2
    max_ctx: int


# Ordered from largest / best to smallest / fastest.
CATALOG = [
    ModelSpec("llama3.1-8b", "bartowski/Meta-Llama-3.1-8B-Instruct-GGUF", "Meta-Llama-3.1-8B-Instruct-Q4_K_M.gguf",
              4.92, 32, 131072, 131072),
    ModelSpec("qwen2.5-7b", "bartowski/Qwen2.5-7B-Instruct-GGUF", "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
              4.68, 28, 57344, 32768),
    ModelSpec("qwen3-4b", "bartowski/Qwen_Qwen3-4B-Instruct-2507-GGUF", "Qwen_Qwen3-4B-Instruct-2507-Q4_K_M.gguf",
              2.50, 36, 147456, 262144),
    ModelSpec("gemma3-4b", "bartowski/google_gemma-3-4b-it-GGUF", "google_gemma-3-4b-it-Q4_K_M.gguf",
              2.49, 34, 139264, 131072),
    ModelSpec("llama3.2-3b", "bartowski/Llama-3.2-3B-Instruct-GGUF", "Llama-3.2-3B-Instruct-Q4_K_M.gguf",
              2.02, 28, 114688, 131072),
    ModelSpec("qwen2.5-1.5b", "bartowski/Qwen2.5-1.5B-Instruct-GGUF", "Qwen2.5-1.5B-Instruct-Q4_K_M.gguf",
              0.99, 28, 28672, 32768),
    ModelSpec("qwen2.5-0.5b", "bartowski/Qwen2.5-0.5B-Instruct-GGUF", "Qwen2.5-0.5B-Instruct-Q4_K_M.gguf",
              0.40, 24, 12288, 32768),
]
CATALOG_BY_KEY = {m.key: m for m in CATALOG}

# Memory reserved for compute buffers / CUDA context on top of weights + KV cache
_OVERHEAD_GB = 0.6
_CTX_CHOICES = (8192, 6144, 4096, 2048)
_MIN_GOOD_CTX = 4096  # prefer a smaller model over a cramped context (RAG needs room for passages)
_DISPLAY_RESERVE_GB = 0.4  # VRAM the desktop typically holds on the primary GPU
# Live download progress, read by the web UI: name -> {done, total, rate, started}
DOWNLOADS: dict = {}


class ModelNotDownloaded(FileNotFoundError):
    pass


@dataclass
class ModelPlan:
    path: Optional[Path]  # local file (None until downloaded)
    spec: Optional[ModelSpec]
    n_ctx: int
    n_gpu_layers: int
    reason: str


def kv_cache_quantized(hw: HardwareProfile) -> bool:
    """q8_0 KV cache halves cache memory at negligible quality cost; needs flash attention (CUDA)."""
    return config.LLM_KV_Q8 and hw.is_cuda


def _need_gb(spec: ModelSpec, n_ctx: int, kv_q8: bool = False) -> float:
    kv = spec.kv_bytes_per_token * n_ctx / GB
    return spec.size_gb + (kv / 2 if kv_q8 else kv) + _OVERHEAD_GB


def _best_ctx(spec: ModelSpec, budget_gb: float, kv_q8: bool = False, min_ctx: int = 2048) -> Optional[int]:
    for ctx in _CTX_CHOICES:
        if ctx < min_ctx:
            break
        if ctx <= spec.max_ctx and _need_gb(spec, ctx, kv_q8) <= budget_gb:
            return ctx
    return None


def local_path(spec: ModelSpec) -> Path:
    return config.MODELS_DIR / spec.filename


def is_downloaded(spec: ModelSpec) -> bool:
    p = local_path(spec)
    return p.exists() and p.stat().st_size > spec.size_gb * GB * 0.9


def _cpu_ram_budget(hw: HardwareProfile) -> float:
    # Weights are mmap'd, so allow a bit beyond momentarily-free RAM, but never
    # more than half of physical RAM to keep the rest of the system responsive.
    return min(hw.ram_total_gb * 0.5, max(hw.ram_available_gb, hw.ram_total_gb * 0.35))


def plan(hw: HardwareProfile, gpu_offload_supported: bool = True) -> ModelPlan:
    """Choose model, context size and GPU layer count for this machine."""
    forced_ctx = config.LLM_CONTEXT or None
    use_gpu = hw.has_gpu and gpu_offload_supported

    # 1) explicit model path or catalog key
    choice = config.LLM_MODEL
    if choice != "auto":
        if choice in CATALOG_BY_KEY:
            candidates = [CATALOG_BY_KEY[choice]]
        else:
            path = Path(os.path.expanduser(choice))
            if not path.is_absolute() and not path.exists():
                path = config.MODELS_DIR / path
            if not path.exists():
                raise FileNotFoundError(f"LLM_MODEL not found: {choice}")
            size = path.stat().st_size / GB
            n_ctx = forced_ctx or 4096
            gpu_layers = _gpu_layers_for_custom(hw, size) if use_gpu else 0
            return ModelPlan(path, None, n_ctx, _override_layers(gpu_layers), "user-specified model file")
    else:
        candidates = CATALOG

    # 2) GPU: the model is chosen from the card's TOTAL memory (a stable property of the
    #    machine), so a temporarily busy GPU never triggers a different model download.
    #    How much of it goes on the GPU right now is decided from the FREE memory.
    if use_gpu:
        # The desktop / compositor always keeps some VRAM; choose as if it were gone.
        budget = hw.gpu_memory_gb - 0.25 - _DISPLAY_RESERVE_GB
        q8 = kv_cache_quantized(hw)
        for min_ctx in (_MIN_GOOD_CTX, 2048):
            for spec in candidates:
                if forced_ctx:
                    ctx = forced_ctx if _need_gb(spec, forced_ctx, q8) <= budget else None
                else:
                    ctx = _best_ctx(spec, budget, q8, min_ctx)
                if ctx:
                    free = hw.gpu_memory_gb if hw.gpu_backend == "metal" else (hw.vram_free_gb or hw.gpu_memory_gb)
                    if _need_gb(spec, ctx, q8) <= free - 0.25:
                        layers, why = -1, f"fits fully in {hw.gpu_name} memory ({hw.gpu_memory_gb:.1f} GB)"
                    else:
                        layers = _partial_layers(spec, ctx, free - 0.25)
                        busy = free < hw.gpu_memory_gb - _DISPLAY_RESERVE_GB - 0.5
                        why = (f"{hw.gpu_name}: only {free:.1f} GB free right now"
                               + (" (another process is using the GPU)" if busy else "")
                               + f"; {layers} of {spec.n_layers} layers on GPU")
                    return ModelPlan(local_path(spec), spec, ctx, _override_layers(layers),
                                     why + (" with q8 KV cache" if q8 else ""))

    # 3) CPU (or GPU too small): pick by RAM budget and core count. On CPU,
    #    generation speed scales with model size, so 7B is only chosen on
    #    machines with plenty of RAM and cores.
    budget = _cpu_ram_budget(hw)
    for min_ctx in (_MIN_GOOD_CTX, 2048):
      for spec in candidates:
        if spec.size_gb > 4 and len(candidates) > 1 and (hw.cpu_physical < 8 or hw.ram_total_gb < 24):
            continue  # 7B-8B models are too slow on small CPUs
        ctx = forced_ctx or _best_ctx(spec, budget, False, min_ctx)
        if ctx:
            layers = 0
            if use_gpu:  # partial offload still helps
                layers = _partial_layers(spec, ctx, hw.gpu_memory_gb)
            return ModelPlan(local_path(spec), spec, ctx, _override_layers(layers),
                             f"fits in RAM budget ({budget:.1f} GB)")

    spec = candidates[-1]
    log.warning("Very little memory available; using smallest model %s", spec.key)
    return ModelPlan(local_path(spec), spec, forced_ctx or 2048, _override_layers(0), "low-memory fallback")


def _partial_layers(spec: ModelSpec, n_ctx: int, vram_gb: float) -> int:
    per_layer = (spec.size_gb + spec.kv_bytes_per_token * n_ctx / GB) / spec.n_layers
    layers = int((vram_gb - _OVERHEAD_GB) / per_layer)
    return 0 if layers < 4 else min(spec.n_layers, layers)  # a handful of layers is not worth the CUDA overhead


def _gpu_layers_for_custom(hw: HardwareProfile, size_gb: float) -> int:
    if size_gb + 1.0 <= hw.gpu_memory_gb:
        return -1
    frac = max(0.0, (hw.gpu_memory_gb - 1.0) / size_gb)
    return int(32 * frac)  # most 7B-8B models have ~32 layers


def _override_layers(auto_value: int) -> int:
    v = config.LLM_GPU_LAYERS
    if v == "auto":
        return auto_value
    try:
        return int(v)
    except ValueError:
        return auto_value


def ensure_downloaded(model_plan: ModelPlan, allow_download: bool = True) -> Path:
    """Download the planned model from Hugging Face if it is not on disk yet."""
    if model_plan.path and model_plan.path.exists() and (model_plan.spec is None or is_downloaded(model_plan.spec)):
        return model_plan.path
    spec = model_plan.spec
    if spec is None:
        raise FileNotFoundError(model_plan.path)
    if not allow_download:
        raise ModelNotDownloaded(spec.filename)

    config.MODELS_DIR.mkdir(parents=True, exist_ok=True)
    dest = local_path(spec)
    url = f"https://huggingface.co/{spec.repo}/resolve/main/{spec.filename}"
    print(f"[model] Downloading {spec.filename} ({spec.size_gb:.1f} GB) — one-time setup...")
    download_with_resume(url, dest, expected_min_bytes=int(spec.size_gb * GB * 0.9))
    return dest


def download_with_resume(url: str, dest: Path, expected_min_bytes: int = 0, timeout: int = 30,
                         max_retries: int = 30, retry_delay: float = 2.0) -> Path:
    """
    Stall-proof HTTP download: a socket timeout aborts a hung connection and
    the transfer resumes from the last byte with a Range request. Partial data
    lives in `<dest>.part` and survives restarts of the app.
    """
    import socket
    import time as _time
    import urllib.error
    import urllib.request

    part = dest.with_name(dest.name + ".part")
    headers = {"User-Agent": "agentic-ai/2.0"}
    token = os.getenv("HF_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"

    attempt = 0
    while True:
        have = part.stat().st_size if part.exists() else 0
        req = urllib.request.Request(url, headers={**headers, **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                if have and resp.status != 206:  # server ignored the range: start over
                    have = 0
                total = have + int(resp.headers.get("Content-Length") or 0)
                mode = "ab" if have else "wb"
                t0, last_print, done = _time.time(), 0.0, have
                DOWNLOADS[dest.name] = {"done": done, "total": total, "rate": 0.0, "started": t0}
                with open(part, mode) as f:
                    while True:
                        block = resp.read(1 << 20)
                        if not block:
                            break
                        f.write(block)
                        done += len(block)
                        now = _time.time()
                        if now - last_print > 0.5:
                            rate = (done - have) / max(now - t0, 1e-6) / 1e6
                            DOWNLOADS[dest.name] = {"done": done, "total": total, "rate": rate, "started": t0}
                            pct = f"{done / total * 100:5.1f}%" if total else f"{done / 1e6:.0f} MB"
                            eta = f"ETA {int((total - done) / max(rate * 1e6, 1)) // 60}m" if total and rate else ""
                            print(f"\r[model] {pct}  {rate:5.1f} MB/s  {eta}   ", end="", flush=True)
                            last_print = now
            print()
            if total and done < total:
                raise IOError(f"connection closed early at {done}/{total} bytes")
            if done < expected_min_bytes:
                raise IOError(f"download too small ({done} bytes); the file may have moved")
            part.replace(dest)
            DOWNLOADS.pop(dest.name, None)
            return dest
        except urllib.error.HTTPError as e:
            if e.code == 416:  # range not satisfiable: the part file is already complete
                part.replace(dest)
                return dest
            if e.code in (401, 403, 404):
                raise RuntimeError(f"Cannot download {url}: HTTP {e.code}. Set HF_TOKEN if the model is gated.") from e
            err = e
        except (socket.timeout, TimeoutError, urllib.error.URLError, ConnectionError, IOError) as e:
            err = e
        attempt += 1
        if attempt > max_retries:
            DOWNLOADS.pop(dest.name, None)
            raise RuntimeError(f"Download failed after {max_retries} retries: {err}")
        print(f"\n[model] Connection stalled ({err}); resuming ({attempt}/{max_retries})...")
        _time.sleep(min(retry_delay * attempt, 20))


_ORT_MIN_HEADROOM_GB = 1.5


def ort_use_cuda(hw: HardwareProfile) -> bool:
    """
    Should the small ONNX models (embeddings, reranker) run on the GPU?
    Only when the planned LLM still fits with room to spare: the LLM gains
    far more from the GPU than they do, and ONNX sessions hold ~0.5-1 GB each.
    """
    if not hw.is_cuda:
        return False
    try:
        from core.hardware import with_fresh_vram

        fresh = with_fresh_vram(hw)
        p = plan(fresh)
        need = _need_gb(p.spec, p.n_ctx, kv_cache_quantized(fresh)) if p.spec else (p.path.stat().st_size / GB + 1.0)
        return fresh.vram_free_gb - need >= _ORT_MIN_HEADROOM_GB
    except Exception:
        return False


def download_progress() -> list:
    """Snapshot of active downloads for the UI."""
    out = []
    for name, d in list(DOWNLOADS.items()):
        total = d["total"] or 0
        out.append({"name": name, "done_mb": round(d["done"] / 1e6, 1), "total_mb": round(total / 1e6, 1),
                    "pct": round(d["done"] / total * 100, 1) if total else None, "rate_mb_s": round(d["rate"], 1)})
    return out


_LABELS = {
    "llama3.1-8b": "Llama 3.1 8B", "qwen2.5-7b": "Qwen 2.5 7B", "qwen3-4b": "Qwen3 4B", "gemma3-4b": "Gemma 3 4B",
    "llama3.2-3b": "Llama 3.2 3B", "qwen2.5-1.5b": "Qwen 2.5 1.5B", "qwen2.5-0.5b": "Qwen 2.5 0.5B",
}


def pretty_name(filename_or_key: str) -> str:
    """Human-readable model name: 'Llama-3.2-3B-Instruct-Q4_K_M.gguf' / 'llama3.2-3b' -> 'Llama 3.2 3B'."""
    import re as _re

    raw = str(filename_or_key).rsplit("/", 1)[-1]
    if raw in _LABELS:
        return _LABELS[raw]
    for spec in CATALOG:
        if spec.filename == raw:
            return _LABELS.get(spec.key, spec.key)
    name = _re.sub(r"\.gguf$", "", raw, flags=_re.I)
    name = _re.sub(r"[-_.](Q\d(?:_[A-Z0-9]+)*|IQ\d\w*|f16|bf16|fp16)$", "", name, flags=_re.I)
    name = _re.sub(r"[-_](instruct|it|chat)\b", "", name, flags=_re.I)
    name = _re.sub(r"^(meta|google|qwen)[-_](?=\w)", "", name, flags=_re.I)
    name = name.replace("_", " ").replace("-", " ")
    name = _re.sub(r"\b(\d+(?:\.\d+)?)b\b", lambda m: m.group(1) + "B", name)
    return _re.sub(r"\s+", " ", name).strip()
