"""
Speech-to-text with faster-whisper, configured for the detected hardware:
CUDA float16 on NVIDIA GPUs, int8 on CPU. Voice-activity detection skips
silence, which typically cuts transcription time substantially.
"""
import gc
import logging
import time

import config
from core import hardware

log = logging.getLogger("transcriber")


def _plan(hw: hardware.HardwareProfile):
    """Return (device, compute_type, model_size)."""
    size = config.WHISPER_SIZE
    if hw.is_cuda:
        try:
            hardware.preload_cuda_libs()
            import ctranslate2

            if ctranslate2.get_cuda_device_count() > 0:
                free = hardware.vram_free_now()
                if free >= 1.0:
                    if size == "auto":
                        size = "large-v3-turbo" if free >= 5 else "small"
                    return "cuda", "float16" if free >= 2 else "int8_float16", size
        except Exception as e:
            log.debug("CUDA unavailable for whisper: %s", e)
    if size == "auto":
        size = "small" if hw.ram_total_gb >= 8 and hw.cpu_physical >= 4 else "base"
    return "cpu", "int8", size


class Transcriber:
    def __init__(self):
        self.hw = hardware.detect()

    def transcribe(self, audio_path: str) -> str:
        device, compute_type, size = _plan(self.hw)
        try:
            return self._run(audio_path, device, compute_type, size)
        except Exception as e:
            if device == "cpu":
                raise
            # GPU build missing, out of memory mid-transcription, driver issue: redo on CPU.
            log.warning("GPU transcription failed (%s); retrying on CPU.", e)
            return self._run(audio_path, "cpu", "int8", size)

    def _run(self, audio_path: str, device: str, compute_type: str, size: str) -> str:
        from faster_whisper import WhisperModel

        print(f"[transcriber] whisper-{size} on {device} ({compute_type})")
        try:  # cached model first (offline-safe), download only if missing
            model = WhisperModel(size, device=device, compute_type=compute_type, cpu_threads=self.hw.cpu_physical,
                                 local_files_only=True)
        except Exception:
            model = WhisperModel(size, device=device, compute_type=compute_type, cpu_threads=self.hw.cpu_physical)
        t0 = time.time()
        try:
            segments, info = model.transcribe(
                audio_path,
                beam_size=5 if device == "cuda" else 1,  # greedy decoding is ~2x faster on CPU
                vad_filter=True,
                condition_on_previous_text=False,  # avoids repetition loops on long audio
            )
            lines = []
            for seg in segments:
                lines.append(seg.text.strip())
                if info.duration:
                    print(f"\r[transcriber] {min(100, seg.end / info.duration * 100):5.1f}%", end="", flush=True)
            print()
        finally:
            del model  # release GPU memory for the LLM
            gc.collect()
        log.info("Transcribed %.0fs of audio in %.1fs (language=%s)", info.duration, time.time() - t0, info.language)
        return " ".join(l for l in lines if l)
