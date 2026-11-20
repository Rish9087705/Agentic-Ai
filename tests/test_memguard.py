import pytest

from core import memguard


def test_require_memory_raises_clear_error(monkeypatch):
    monkeypatch.setattr(memguard, "available_gb", lambda: 0.8)
    with pytest.raises(MemoryError) as e:
        memguard.require_memory(3.0, "load a model")
    assert "0.8 GB available" in str(e.value) and "smaller model" in str(e.value)
    memguard.require_memory(0.5, "something small")  # enough: no error


def test_prompt_cache_sized_to_machine(monkeypatch):
    monkeypatch.setattr(memguard, "available_gb", lambda: 2.0)
    assert memguard.prompt_cache_bytes() == 0
    monkeypatch.setattr(memguard, "available_gb", lambda: 6.0)
    assert 0 < memguard.prompt_cache_bytes() <= 512 * 1024 * 1024
    monkeypatch.setattr(memguard, "available_gb", lambda: 64.0)
    assert memguard.prompt_cache_bytes() == 512 * 1024 * 1024


def test_watchdog_releases_when_low(monkeypatch):
    calls = []
    wd = memguard.MemoryWatchdog(interval=0.01)
    wd.add_releaser(lambda: calls.append(1))
    monkeypatch.setattr(memguard, "available_gb", lambda: 0.2)
    wd.start()
    import time

    for _ in range(100):
        if calls:
            break
        time.sleep(0.01)
    assert calls, "releaser should run when memory is low"


def test_oom_preference_is_best_effort():
    memguard.prefer_this_process_for_oom()  # must never raise, on any OS
