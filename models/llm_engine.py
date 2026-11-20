"""
Local LLM engine with pluggable backends.

    llama_cpp  - llama-cpp-python (default; CUDA / Metal / ROCm / CPU)
    gpt4all    - gpt4all python bindings
    ollama     - a running Ollama server (http API)

`load_llm()` picks the best available backend and a model sized for the
detected hardware. Every backend exposes the same small interface, so agents
never depend on a specific library.
"""
import json
import logging
import time
import urllib.request
from abc import ABC, abstractmethod
from typing import Callable, Dict, List, Optional

import config
from core import hardware, memguard
from models import model_catalog

log = logging.getLogger("model")

Messages = List[Dict[str, str]]
TokenCallback = Optional[Callable[[str], None]]


class LLMBackend(ABC):
    name = "base"
    n_ctx = 4096
    description = ""

    stats = None  # optional core.stats.Stats, set by the runtime
    kind = "generation"  # label for the next stats record ("summary", "answer", ...)

    @abstractmethod
    def _chat(self, messages: Messages, max_tokens: int, temperature: float, on_token: TokenCallback) -> str:
        """Backend implementation of a streamed chat completion."""

    def chat(self, messages: Messages, max_tokens: int = 512, temperature: float = None,
             on_token: TokenCallback = None, kind: str = None) -> str:
        """Run a chat completion; stream tokens to `on_token` if given. Records tokens/s."""
        temperature = config.LLM_TEMPERATURE if temperature is None else temperature
        t0 = time.perf_counter()
        n, t_first = [0], [None]

        def count(piece):
            if t_first[0] is None:
                t_first[0] = time.perf_counter()
            n[0] += 1
            if on_token:
                on_token(piece)

        out = self._chat(messages, max_tokens, temperature, count)
        if self.stats is not None and n[0]:
            # Generation speed excludes prompt processing (time to first token), so a long
            # prompt does not make a fast model look slow.
            end = time.perf_counter()
            gen_seconds = (end - t_first[0]) if n[0] > 1 and t_first[0] else (end - t0)
            self.stats.record_generation(kind or self.kind, n[0] - 1 if n[0] > 1 else n[0], max(gen_seconds, 1e-3),
                                         prompt_seconds=(t_first[0] - t0) if t_first[0] else 0.0)
        return out

    def release_caches(self):
        pass

    def count_tokens(self, text: str) -> int:
        # ~3.5 chars per token is a safe estimate for English with BPE tokenizers
        return int(len(text) / 3.5) + 1

    def generate(self, prompt: str, max_tokens: int = 512, system: str = None, **kw) -> str:
        msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
        return self.chat(msgs, max_tokens=max_tokens, **kw)


# ---------------------------------------------------------------------------
# llama.cpp
# ---------------------------------------------------------------------------
class LlamaCppBackend(LLMBackend):
    name = "llama_cpp"

    def __init__(self, hw: hardware.HardwareProfile, allow_download: bool = True):
        import os

        if hw.is_cuda and "CUDA_VISIBLE_DEVICES" not in os.environ:
            # If the GPU is too full for even a partial offload (another process owns it),
            # hide it from llama.cpp entirely: its CUDA backend aborts the process on an
            # allocation failure, which no Python fallback can catch.
            try:
                if model_catalog.plan(hardware.with_fresh_vram(hw)).n_gpu_layers == 0:
                    os.environ["CUDA_VISIBLE_DEVICES"] = ""
                    log.warning("GPU memory is occupied by another process; running the LLM on the CPU.")
            except Exception:
                pass
        hardware.preload_cuda_libs()
        import llama_cpp

        gpu_ok = bool(getattr(llama_cpp, "llama_supports_gpu_offload", lambda: False)())
        gpu_hidden = os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        if hw.has_gpu and not gpu_ok and not gpu_hidden:
            log.warning("llama-cpp-python was built without GPU support; running on CPU. "
                        "Run `python install.py` to install the GPU build.")
        gpu_ok = gpu_ok and not gpu_hidden

        plan = model_catalog.plan(hardware.with_fresh_vram(hw), gpu_offload_supported=gpu_ok)
        path = model_catalog.ensure_downloaded(plan, allow_download)
        threads = config.LLM_THREADS or hw.cpu_physical
        on_gpu = gpu_ok and plan.n_gpu_layers != 0

        kwargs = dict(
            model_path=str(path),
            n_ctx=plan.n_ctx,
            n_gpu_layers=plan.n_gpu_layers if gpu_ok else 0,
            n_threads=threads,
            n_threads_batch=hw.cpu_logical if not on_gpu else threads,
            n_batch=1024 if on_gpu else 512,
            use_mmap=True,
            flash_attn=on_gpu,
            verbose=False,
        )
        if on_gpu and model_catalog.kv_cache_quantized(hw):
            kwargs.update(type_k=llama_cpp.GGML_TYPE_Q8_0, type_v=llama_cpp.GGML_TYPE_Q8_0)
        # mmap'd weights are page cache on GPU; on CPU they become resident, so check first.
        memguard.require_memory(1.0 if kwargs["n_gpu_layers"] == -1 else path.stat().st_size / 1e9 * 0.6 + 0.8,
                                f"load {path.name}")
        t0 = time.time()
        try:
            self.llm = llama_cpp.Llama(**kwargs)
        except Exception as e:
            if not on_gpu:
                raise
            log.warning("GPU load failed (%s); retrying on CPU.", e)
            kwargs.update(n_gpu_layers=0, flash_attn=False, n_batch=512, n_threads_batch=hw.cpu_logical)
            kwargs.pop("type_k", None)
            kwargs.pop("type_v", None)
            self.llm = llama_cpp.Llama(**kwargs)
            on_gpu = False

        self.n_ctx = self.llm.n_ctx()
        if config.LLM_SPECULATIVE:
            # Prompt-lookup decoding: drafts tokens by matching n-grams already in the
            # prompt. No extra model; speeds up outputs that quote the input (summaries, QA).
            try:
                from llama_cpp.llama_speculative import LlamaPromptLookupDecoding

                self.llm.draft_model = LlamaPromptLookupDecoding(num_pred_tokens=8)
            except Exception as e:
                log.debug("speculative decoding unavailable: %s", e)
        # Reuse the KV cache for repeated prompt prefixes (system prompt, chat history),
        # sized to what the machine can spare (off on low-memory machines).
        cache_bytes = memguard.prompt_cache_bytes()
        state_bytes = (plan.spec.kv_bytes_per_token if plan.spec else 131072) * self.n_ctx
        if cache_bytes < 2 * state_bytes:
            cache_bytes = 0  # saving a state copies the whole KV cache: not worth it on this machine
        if cache_bytes:
            try:
                self.llm.set_cache(llama_cpp.LlamaRAMCache(capacity_bytes=cache_bytes))
            except Exception as e:
                log.debug("prompt cache unavailable: %s", e)
        where = ("GPU (all layers)" if kwargs["n_gpu_layers"] == -1 else
                 f"GPU ({kwargs['n_gpu_layers']} layers) + CPU" if on_gpu else f"CPU ({threads} threads)")
        self.description = f"{path.name} | ctx={self.n_ctx} | {where}"
        log.info("Loaded %s in %.1fs — %s", path.name, time.time() - t0, plan.reason)

    def release_caches(self):
        """Drop the RAM prompt cache (called by the memory watchdog when RAM is low)."""
        try:
            self.llm.set_cache(None)
        except Exception:
            pass

    def count_tokens(self, text: str) -> int:
        return len(self.llm.tokenize(text.encode("utf-8", errors="ignore"), add_bos=False, special=False))

    def _chat(self, messages, max_tokens, temperature, on_token):
        stream = self.llm.create_chat_completion(
            messages=messages, max_tokens=max_tokens, temperature=temperature,
            repeat_penalty=1.1, stream=True,
        )
        parts = []
        for chunk in stream:
            piece = chunk["choices"][0]["delta"].get("content")
            if piece:
                parts.append(piece)
                if on_token:
                    on_token(piece)
        return "".join(parts).strip()


# ---------------------------------------------------------------------------
# GPT4All
# ---------------------------------------------------------------------------
class GPT4AllBackend(LLMBackend):
    name = "gpt4all"

    def __init__(self, hw: hardware.HardwareProfile, allow_download: bool = True):
        hardware.preload_cuda_libs()
        from gpt4all import GPT4All

        plan = model_catalog.plan(hw)
        path = model_catalog.ensure_downloaded(plan, allow_download)
        devices = {"cuda": ["cuda", "gpu"], "metal": ["gpu"], "rocm": ["amd", "gpu"]}.get(hw.gpu_backend, [])
        self.model = None
        for device in devices + ["cpu"]:
            try:
                self.model = GPT4All(
                    model_name=path.name, model_path=str(path.parent), allow_download=False,
                    device=device, n_ctx=plan.n_ctx, ngl=100 if plan.n_gpu_layers == -1 else plan.n_gpu_layers,
                    n_threads=config.LLM_THREADS or hw.cpu_physical,
                )
                break
            except Exception as e:
                log.debug("gpt4all device %s unavailable: %s", device, e)
        if self.model is None:
            raise RuntimeError("gpt4all could not load the model on any device")
        self.n_ctx = plan.n_ctx
        self.description = f"{path.name} | ctx={self.n_ctx} | gpt4all on {device}"

    def _chat(self, messages, max_tokens, temperature, on_token):
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        turns = [m for m in messages if m["role"] != "system"]
        prompt = turns[-1]["content"]
        history = "".join(f"{m['role'].upper()}: {m['content']}\n\n" for m in turns[:-1])
        parts = []
        with self.model.chat_session(system_message=system or ""):
            for piece in self.model.generate(history + prompt, max_tokens=max_tokens, temp=temperature,
                                             repeat_penalty=1.1, streaming=True):
                parts.append(piece)
                if on_token:
                    on_token(piece)
        return "".join(parts).strip()


# ---------------------------------------------------------------------------
# Ollama (server)
# ---------------------------------------------------------------------------
class OllamaBackend(LLMBackend):
    name = "ollama"

    def __init__(self, hw: hardware.HardwareProfile, allow_download: bool = True):
        tags = _ollama_tags()
        if tags is None:
            raise RuntimeError(f"Ollama server not reachable at {config.OLLAMA_HOST}")
        model = config.LLM_MODEL
        if model == "auto" or model in model_catalog.CATALOG_BY_KEY:
            if not tags:
                raise RuntimeError("Ollama is running but has no models; run `ollama pull llama3.2`")
            model = tags[0]
        self.model = model
        self.n_ctx = config.LLM_CONTEXT or 8192
        self.description = f"ollama:{model} | ctx={self.n_ctx}"

    def _chat(self, messages, max_tokens, temperature, on_token):
        body = json.dumps({
            "model": self.model, "messages": messages, "stream": True,
            "options": {"num_ctx": self.n_ctx, "num_predict": max_tokens, "temperature": temperature},
        }).encode()
        req = urllib.request.Request(f"{config.OLLAMA_HOST}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        parts = []
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                if not line.strip():
                    continue
                data = json.loads(line)
                piece = data.get("message", {}).get("content", "")
                if piece:
                    parts.append(piece)
                    if on_token:
                        on_token(piece)
                if data.get("done"):
                    break
        return "".join(parts).strip()


# ---------------------------------------------------------------------------
# OpenAI-compatible server (LM Studio, vLLM, llama-server, text-generation-webui, ...)
# ---------------------------------------------------------------------------
class OpenAIBackend(LLMBackend):
    name = "openai"

    def __init__(self, hw: hardware.HardwareProfile, allow_download: bool = True):
        self.base = config.OPENAI_BASE_URL.rstrip("/")
        self.headers = {"Content-Type": "application/json", "Authorization": f"Bearer {config.OPENAI_API_KEY}"}
        try:
            req = urllib.request.Request(f"{self.base}/models", headers=self.headers)
            with urllib.request.urlopen(req, timeout=2) as r:
                models = [m["id"] for m in json.load(r).get("data", [])]
        except Exception as e:
            raise RuntimeError(f"OpenAI-compatible server not reachable at {self.base}: {e}")
        model = config.LLM_MODEL
        if model == "auto" or model in model_catalog.CATALOG_BY_KEY:
            if not models:
                raise RuntimeError(f"No models served at {self.base}")
            model = models[0]
        self.model = model
        self.n_ctx = config.LLM_CONTEXT or 8192
        self.description = f"openai:{model} @ {self.base} | ctx={self.n_ctx}"

    def _chat(self, messages, max_tokens, temperature, on_token):
        body = json.dumps({"model": self.model, "messages": messages, "stream": True,
                           "max_tokens": max_tokens, "temperature": temperature}).encode()
        req = urllib.request.Request(f"{self.base}/chat/completions", data=body, headers=self.headers)
        parts = []
        with urllib.request.urlopen(req, timeout=600) as resp:
            for line in resp:
                line = line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data:"):
                    continue
                payload = line[5:].strip()
                if payload == "[DONE]":
                    break
                try:
                    piece = json.loads(payload)["choices"][0]["delta"].get("content")
                except (KeyError, IndexError, json.JSONDecodeError):
                    continue
                if piece:
                    parts.append(piece)
                    if on_token:
                        on_token(piece)
        return "".join(parts).strip()


def _ollama_tags() -> Optional[List[str]]:
    try:
        with urllib.request.urlopen(f"{config.OLLAMA_HOST}/api/tags", timeout=1.5) as r:
            return [m["name"] for m in json.load(r).get("models", [])]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Factory
# ---------------------------------------------------------------------------
_BACKENDS = {"llama_cpp": LlamaCppBackend, "gpt4all": GPT4AllBackend, "ollama": OllamaBackend, "openai": OpenAIBackend}


def _importable(module: str) -> bool:
    import importlib.util

    return importlib.util.find_spec(module) is not None


def load_llm(hw: hardware.HardwareProfile = None, allow_download: bool = True) -> LLMBackend:
    hw = hw or hardware.detect()
    choice = config.LLM_BACKEND
    if choice != "auto":
        if choice not in _BACKENDS:
            raise ValueError(f"Unknown LLM_BACKEND '{choice}'. Options: {', '.join(_BACKENDS)}")
        return _BACKENDS[choice](hw, allow_download)

    order = []
    if _importable("llama_cpp"):
        order.append(LlamaCppBackend)
    if _importable("gpt4all"):
        order.append(GPT4AllBackend)
    order.append(OllamaBackend)
    order.append(OpenAIBackend)

    errors = []
    for backend in order:
        try:
            return backend(hw, allow_download)
        except model_catalog.ModelNotDownloaded:
            raise
        except Exception as e:
            log.warning("%s backend unavailable: %s", backend.name, e)
            errors.append(f"{backend.name}: {e}")
    raise RuntimeError("No LLM backend could be loaded. Run `python install.py`.\n  " + "\n  ".join(errors))

