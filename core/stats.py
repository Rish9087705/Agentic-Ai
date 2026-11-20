"""
Lightweight local usage statistics (never leaves the machine): generation
speed per call, question/summary counts, cache hits. Kept in memory and
mirrored to the store's SQLite so the numbers survive restarts.
"""
import threading
import time
from collections import deque
from typing import Dict, List, Optional


class Stats:
    def __init__(self, conn=None):
        self._lock = threading.Lock()
        self.recent: deque = deque(maxlen=200)
        self.totals: Dict[str, float] = {"generations": 0, "tokens": 0, "seconds": 0.0, "questions": 0,
                                         "summaries": 0, "cache_hits": 0}
        self.last_tok_s: Optional[float] = None
        self._conn = conn
        if conn is not None:
            self._load()

    # -- persistence -------------------------------------------------------
    def _load(self):
        try:
            self._conn.execute("CREATE TABLE IF NOT EXISTS stats_events (ts REAL, kind TEXT, tokens INTEGER, seconds REAL)")
            self._conn.execute("CREATE TABLE IF NOT EXISTS stats_counters (key TEXT PRIMARY KEY, value REAL)")
            for k, v in self._conn.execute("SELECT key, value FROM stats_counters"):
                self.totals[k] = v
            rows = self._conn.execute("SELECT ts, kind, tokens, seconds FROM stats_events ORDER BY ts DESC LIMIT 200").fetchall()
            for ts, kind, tokens, seconds in reversed(rows):
                self.recent.append(self._event(ts, kind, tokens, seconds))
            if self.recent:
                self.last_tok_s = self.recent[-1]["tok_s"]
        except Exception:
            self._conn = None

    def _save_counter(self, key: str):
        if self._conn is None:
            return
        try:
            self._conn.execute("INSERT OR REPLACE INTO stats_counters(key, value) VALUES (?, ?)", (key, self.totals[key]))
            self._conn.commit()
        except Exception:
            pass

    @staticmethod
    def _event(ts, kind, tokens, seconds):
        return {"ts": ts, "kind": kind, "tokens": tokens, "seconds": round(seconds, 2),
                "tok_s": round(tokens / seconds, 1) if seconds > 0 else 0.0}

    # -- recording -----------------------------------------------------------
    def record_generation(self, kind: str, tokens: int, seconds: float, prompt_seconds: float = 0.0):
        if tokens <= 0 or seconds <= 0:
            return
        with self._lock:
            ev = self._event(time.time(), kind, tokens, seconds)
            ev["prompt_s"] = round(prompt_seconds, 2)
            self.recent.append(ev)
            self.last_tok_s = ev["tok_s"]
            self.totals["generations"] += 1
            self.totals["tokens"] += tokens
            self.totals["seconds"] += seconds
            if self._conn is not None:
                try:
                    self._conn.execute("INSERT INTO stats_events VALUES (?,?,?,?)", (ev["ts"], kind, tokens, seconds))
                    self._conn.execute("DELETE FROM stats_events WHERE ts < ?", (ev["ts"] - 30 * 86400,))
                    self._conn.commit()
                except Exception:
                    pass
            for k in ("generations", "tokens", "seconds"):
                self._save_counter(k)

    def bump(self, key: str, n: int = 1):
        with self._lock:
            self.totals[key] = self.totals.get(key, 0) + n
            self._save_counter(key)

    # -- views -----------------------------------------------------------------
    def summary(self) -> Dict:
        t = self.totals
        return {
            "generations": int(t["generations"]),
            "avg_tok_s": round(t["tokens"] / t["seconds"], 1) if t["seconds"] else None,
            "last_tok_s": self.last_tok_s,
            "questions": int(t["questions"]),
            "summaries": int(t["summaries"]),
            "cache_hits": int(t["cache_hits"]),
        }

    def recent_events(self, n: int = 50) -> List[Dict]:
        return list(self.recent)[-n:]
