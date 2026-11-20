"""
Persistent hybrid vector store.

* SQLite is the single source of truth: chunk text, metadata and embeddings
  live in one file, so the index can never drift out of sync with the ids.
* Vectors are searched with FAISS when installed, otherwise with NumPy
  (a single matrix product is fast for up to ~10^5 chunks).
* Keyword search uses SQLite FTS5 (BM25); results are merged with vector
  results via reciprocal rank fusion, which helps with names, numbers and
  rare terms that embeddings miss.
* Documents and chunks are de-duplicated by content hash, and embeddings are
  reused for any chunk text that was embedded before.
"""
import hashlib
import json
import logging
import re
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

log = logging.getLogger("rag")

try:
    import faiss
except ImportError:
    faiss = None

_SCHEMA = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    source TEXT,
    content_hash TEXT UNIQUE,
    n_chunks INTEGER,
    created_at REAL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    doc_id TEXT REFERENCES documents(doc_id) ON DELETE CASCADE,
    source TEXT,
    chunk_index INTEGER,
    text TEXT,
    text_hash TEXT,
    metadata TEXT,
    embedding BLOB
);
CREATE INDEX IF NOT EXISTS idx_chunks_hash ON chunks(text_hash);
CREATE INDEX IF NOT EXISTS idx_chunks_doc ON chunks(doc_id);
CREATE TABLE IF NOT EXISTS summaries (
    content_hash TEXT,
    model TEXT,
    summary TEXT,
    created_at REAL,
    PRIMARY KEY (content_hash, model)
);
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    title TEXT,
    created_at REAL,
    updated_at REAL,
    messages TEXT
);
"""

_MIGRATIONS = [
    "ALTER TABLE documents ADD COLUMN meta TEXT",  # original path / kind, for page rendering
]

_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
"""


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


class VectorStore:
    def __init__(self, store_dir: Path, embedder_name: str, dim: int):
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.store_dir / "store.sqlite"
        self.dim = dim
        self.embedder_name = embedder_name
        self._lock = threading.RLock()

        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.executescript(_SCHEMA)
        for stmt in _MIGRATIONS:
            try:
                self.conn.execute(stmt)
            except sqlite3.OperationalError:
                pass  # already applied
        try:
            self.conn.executescript(_FTS_SCHEMA)
            self.has_fts = True
        except sqlite3.OperationalError:
            log.warning("SQLite FTS5 unavailable; keyword search disabled.")
            self.has_fts = False
        self.conn.commit()

        self._check_embedder()
        self._load_index()

    # ------------------------------------------------------------------
    # setup
    # ------------------------------------------------------------------
    def _meta(self, key: str) -> Optional[str]:
        row = self.conn.execute("SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def _set_meta(self, key: str, value: str):
        self.conn.execute("INSERT OR REPLACE INTO meta(key, value) VALUES (?, ?)", (key, value))

    def _check_embedder(self):
        stored = self._meta("embedder")
        if stored and stored != f"{self.embedder_name}:{self.dim}":
            # Vectors from a different model are not comparable: clear them,
            # they are re-embedded lazily by reembed_missing().
            log.warning("Embedding model changed (%s -> %s); stored vectors will be rebuilt.",
                        stored, self.embedder_name)
            self.conn.execute("UPDATE chunks SET embedding = NULL")
        self._set_meta("embedder", f"{self.embedder_name}:{self.dim}")
        self.conn.commit()

    def _load_index(self):
        rows = self.conn.execute("SELECT id, embedding FROM chunks WHERE embedding IS NOT NULL").fetchall()
        self.row_ids = np.array([r[0] for r in rows], dtype=np.int64)
        if rows:
            self.matrix = np.frombuffer(b"".join(r[1] for r in rows), dtype=np.float32).reshape(len(rows), self.dim).copy()
        else:
            self.matrix = np.zeros((0, self.dim), dtype=np.float32)
        self._build_faiss()

    def _build_faiss(self):
        self.faiss_index = None
        if faiss is not None and len(self.matrix):
            self.faiss_index = faiss.IndexFlatIP(self.dim)
            self.faiss_index.add(self.matrix)

    # ------------------------------------------------------------------
    # writes
    # ------------------------------------------------------------------
    def find_document(self, content_hash: str) -> Optional[str]:
        row = self.conn.execute("SELECT doc_id FROM documents WHERE content_hash=?", (content_hash,)).fetchone()
        return row[0] if row else None

    def cached_embeddings(self, hashes: List[str]) -> Dict[str, np.ndarray]:
        """Return already-computed embeddings for any of the given chunk hashes."""
        found = {}
        uniq = list(set(hashes))
        for i in range(0, len(uniq), 500):
            part = uniq[i:i + 500]
            q = f"SELECT text_hash, embedding FROM chunks WHERE embedding IS NOT NULL AND text_hash IN ({','.join('?' * len(part))})"
            for h, blob in self.conn.execute(q, part):
                found[h] = np.frombuffer(blob, dtype=np.float32)
        return found

    def add_document(self, source: str, content_hash: str, chunks: List[str], vectors: np.ndarray,
                     metadatas: Optional[List[Dict]] = None, doc_meta: Optional[Dict] = None) -> str:
        assert len(chunks) == len(vectors)
        metadatas = metadatas or [{} for _ in chunks]
        doc_id = str(uuid.uuid4())
        vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        with self._lock:
            cur = self.conn.cursor()
            try:
                cur.execute("INSERT INTO documents(doc_id, source, content_hash, n_chunks, created_at, meta) VALUES (?,?,?,?,?,?)",
                            (doc_id, source, content_hash, len(chunks), time.time(), json.dumps(doc_meta or {}, ensure_ascii=False)))
            except sqlite3.IntegrityError:
                # Another process indexed the same content while we were embedding: reuse it.
                self.conn.rollback()
                self._load_index()
                return self.find_document(content_hash)
            new_ids = []
            for i, (text, vec, md) in enumerate(zip(chunks, vectors, metadatas)):
                cur.execute(
                    "INSERT INTO chunks(doc_id, source, chunk_index, text, text_hash, metadata, embedding) VALUES (?,?,?,?,?,?,?)",
                    (doc_id, source, i, text, sha256(text), json.dumps(md, ensure_ascii=False), vec.tobytes()),
                )
                new_ids.append(cur.lastrowid)
            self.conn.commit()

            self.row_ids = np.concatenate([self.row_ids, np.array(new_ids, dtype=np.int64)])
            self.matrix = np.vstack([self.matrix, vectors]) if len(self.matrix) else vectors.copy()
            if faiss is not None:
                if self.faiss_index is None:
                    self._build_faiss()
                else:
                    self.faiss_index.add(vectors)
        return doc_id

    def document_meta(self, source: str) -> Dict:
        """Metadata of the most recent document with this source name (e.g. original path)."""
        row = self.conn.execute("SELECT meta FROM documents WHERE source=? ORDER BY created_at DESC LIMIT 1",
                                (source,)).fetchone()
        return json.loads(row[0]) if row and row[0] else {}

    def set_document_meta(self, doc_id: str, meta: Dict):
        with self._lock:
            self.conn.execute("UPDATE documents SET meta=? WHERE doc_id=?", (json.dumps(meta, ensure_ascii=False), doc_id))
            self.conn.commit()

    def neighbors(self, doc_id: str, chunk_index: int, radius: int = 1) -> List[Dict]:
        """Chunks adjacent to (and including) chunk_index in document order."""
        rows = self.conn.execute(
            "SELECT id, text, source, chunk_index, metadata FROM chunks WHERE doc_id=? AND chunk_index BETWEEN ? AND ? "
            "ORDER BY chunk_index", (doc_id, chunk_index - radius, chunk_index + radius)).fetchall()
        return [{"id": r[0], "text": r[1], "source": r[2], "chunk_index": r[3],
                 "metadata": json.loads(r[4]) if r[4] else {}} for r in rows]

    def document_vectors(self, doc_id: str) -> np.ndarray:
        rows = self.conn.execute("SELECT embedding FROM chunks WHERE doc_id=? ORDER BY chunk_index", (doc_id,)).fetchall()
        if not rows:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.frombuffer(b"".join(r[0] for r in rows), dtype=np.float32).reshape(len(rows), self.dim)

    def chunks_missing_embeddings(self) -> List[tuple]:
        return self.conn.execute("SELECT id, text FROM chunks WHERE embedding IS NULL").fetchall()

    def set_embeddings(self, ids: List[int], vectors: np.ndarray):
        with self._lock:
            self.conn.executemany("UPDATE chunks SET embedding=? WHERE id=?",
                                  [(v.astype(np.float32).tobytes(), i) for i, v in zip(ids, vectors)])
            self.conn.commit()
            self._load_index()

    def delete_source(self, source: str) -> int:
        with self._lock:
            n = self.conn.execute("DELETE FROM documents WHERE source=?", (source,)).rowcount
            self.conn.commit()
            self._load_index()
        return n

    def reset(self):
        with self._lock:
            self.conn.executescript("DELETE FROM chunks; DELETE FROM documents;")
            self.conn.commit()
            self._load_index()

    # ------------------------------------------------------------------
    # search
    # ------------------------------------------------------------------
    def _vector_search(self, q: np.ndarray, k: int) -> List[int]:
        if not len(self.matrix):
            return []
        k = min(k, len(self.matrix))
        if self.faiss_index is not None:
            _, idx = self.faiss_index.search(q.reshape(1, -1).astype(np.float32), k)
            idx = [i for i in idx[0] if i >= 0]
        else:
            scores = self.matrix @ q
            idx = np.argpartition(-scores, k - 1)[:k]
            idx = idx[np.argsort(-scores[idx])]
        return [int(self.row_ids[i]) for i in idx]

    def _keyword_search(self, query: str, k: int) -> List[int]:
        if not self.has_fts:
            return []
        terms = [t for t in re.findall(r"\w+", query.lower()) if len(t) > 1]
        if not terms:
            return []
        fts_query = " OR ".join(f'"{t}"' for t in terms)
        try:
            rows = self.conn.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT ?",
                (fts_query, k),
            ).fetchall()
        except sqlite3.OperationalError:
            return []
        return [r[0] for r in rows]

    def search(self, query_vec: np.ndarray, query_text: str = "", k: int = 5, hybrid: bool = True,
               source: Optional[str] = None) -> List[Dict]:
        pool = max(k * 4, 20)
        with self._lock:
            vec_ids = self._vector_search(query_vec, pool)
            kw_ids = self._keyword_search(query_text, pool) if hybrid and query_text else []

        # reciprocal rank fusion (k=60 is the standard constant)
        fused: Dict[int, float] = {}
        for ranking in (vec_ids, kw_ids):
            for rank, cid in enumerate(ranking):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (60 + rank)
        if not fused:
            return []

        ids = list(fused)
        rows = self.conn.execute(
            f"SELECT id, text, source, chunk_index, metadata, embedding, text_hash, doc_id FROM chunks "
            f"WHERE id IN ({','.join('?' * len(ids))})",
            ids,
        ).fetchall()
        rows.sort(key=lambda r: fused[r[0]], reverse=True)
        results, seen = [], set()
        for cid, text, src, chunk_index, meta, emb, text_hash, doc_id in rows:
            if source and src != source:
                continue
            if text_hash in seen:  # same passage indexed under several documents
                continue
            seen.add(text_hash)
            cos = float(np.frombuffer(emb, dtype=np.float32) @ query_vec) if emb else 0.0
            results.append({
                "id": cid, "doc_id": doc_id, "text": text, "source": src, "chunk_index": chunk_index,
                "metadata": json.loads(meta) if meta else {},
                "similarity": cos, "score": fused[cid],
            })
        return results[:k]

    # ------------------------------------------------------------------
    # summary cache
    # ------------------------------------------------------------------
    def get_summary(self, content_hash: str, model: str) -> Optional[str]:
        row = self.conn.execute("SELECT summary FROM summaries WHERE content_hash=? AND model=?",
                                (content_hash, model)).fetchone()
        return row[0] if row else None

    def set_summary(self, content_hash: str, model: str, summary: str):
        with self._lock:
            self.conn.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?,?)",
                              (content_hash, model, summary, time.time()))
            self.conn.commit()

    # ------------------------------------------------------------------
    # chat sessions
    # ------------------------------------------------------------------
    def list_sessions(self) -> List[Dict]:
        rows = self.conn.execute("SELECT id, title, created_at, updated_at, messages FROM sessions ORDER BY updated_at DESC").fetchall()
        return [{"id": r[0], "title": r[1], "created_at": r[2], "updated_at": r[3],
                 "messages": len(json.loads(r[4] or "[]"))} for r in rows]

    def create_session(self, title: str = "New chat") -> Dict:
        now = time.time()
        sid = uuid.uuid4().hex[:12]
        with self._lock:
            self.conn.execute("INSERT INTO sessions VALUES (?,?,?,?,?)", (sid, title, now, now, "[]"))
            self.conn.commit()
        return {"id": sid, "title": title, "created_at": now, "updated_at": now, "messages": []}

    def get_session(self, sid: str) -> Optional[Dict]:
        row = self.conn.execute("SELECT id, title, created_at, updated_at, messages FROM sessions WHERE id=?", (sid,)).fetchone()
        if not row:
            return None
        return {"id": row[0], "title": row[1], "created_at": row[2], "updated_at": row[3],
                "messages": json.loads(row[4] or "[]")}

    def append_session(self, sid: str, messages: List[Dict], title: Optional[str] = None):
        with self._lock:
            session = self.get_session(sid)
            if not session:
                return
            msgs = session["messages"] + messages
            new_title = title or session["title"]
            self.conn.execute("UPDATE sessions SET messages=?, updated_at=?, title=? WHERE id=?",
                              (json.dumps(msgs, ensure_ascii=False), time.time(), new_title, sid))
            self.conn.commit()

    def rename_session(self, sid: str, title: str) -> bool:
        with self._lock:
            n = self.conn.execute("UPDATE sessions SET title=?, updated_at=? WHERE id=?", (title, time.time(), sid)).rowcount
            self.conn.commit()
        return n > 0

    def delete_session(self, sid: str) -> bool:
        with self._lock:
            n = self.conn.execute("DELETE FROM sessions WHERE id=?", (sid,)).rowcount
            self.conn.commit()
        return n > 0

    # ------------------------------------------------------------------
    # info
    # ------------------------------------------------------------------
    def sources(self) -> List[Dict]:
        rows = self.conn.execute(
            "SELECT source, COUNT(*), SUM(n_chunks), MAX(created_at) FROM documents GROUP BY source ORDER BY MAX(created_at) DESC"
        ).fetchall()
        return [{"source": s, "documents": d, "chunks": c, "indexed_at": t} for s, d, c, t in rows]

    def stats(self) -> Dict:
        n_docs = self.conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        return {
            "documents": n_docs,
            "chunks": int(len(self.matrix)),
            "dim": self.dim,
            "search": ("faiss" if self.faiss_index is not None else "numpy") + (" + bm25" if self.has_fts else ""),
            "path": str(self.db_path),
        }

    def close(self):
        self.conn.close()
