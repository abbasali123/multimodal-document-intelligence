"""SQLite metadata store and on-disk page images."""

from __future__ import annotations

import json
import shutil
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

JSON_COLS = {
    "extraction",
    "scores",
    "issues",
    "pii",
    "route_reasons",
    "usage",
    "models",
    "corrections",
    "final_fields",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
  id TEXT PRIMARY KEY, filename TEXT NOT NULL, status TEXT NOT NULL, doc_type TEXT, type_confidence REAL,
  created_at REAL NOT NULL, expires_at REAL NOT NULL, page_count INTEGER DEFAULT 0, ocr_mean REAL,
  route_reasons TEXT, extraction TEXT, scores TEXT, issues TEXT, pii TEXT, usage TEXT, models TEXT,
  final_fields TEXT, reviewed_at REAL, reviewer TEXT, error TEXT, sent_external INTEGER DEFAULT 0,
  elapsed_s REAL
);
CREATE TABLE IF NOT EXISTS pages (
  doc_id TEXT NOT NULL, n INTEGER NOT NULL, width INTEGER, height INTEGER, lines TEXT,
  PRIMARY KEY (doc_id, n)
);
CREATE TABLE IF NOT EXISTS regions (
  doc_id TEXT NOT NULL, page INTEGER NOT NULL, idx INTEGER NOT NULL, text TEXT, x0 INTEGER, y0 INTEGER,
  x1 INTEGER, y1 INTEGER, vec BLOB, PRIMARY KEY (doc_id, page, idx)
);
CREATE TABLE IF NOT EXISTS reviews (
  id INTEGER PRIMARY KEY AUTOINCREMENT, doc_id TEXT NOT NULL, reviewer TEXT, action TEXT NOT NULL,
  corrections TEXT, note TEXT, created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS audit (
  id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL NOT NULL, actor TEXT, action TEXT NOT NULL, doc_id TEXT, detail TEXT
);
CREATE INDEX IF NOT EXISTS idx_docs_status ON documents(status, created_at);
"""


def _row(r: sqlite3.Row | None) -> dict[str, Any] | None:
    if r is None:
        return None
    d = dict(r)
    for k in JSON_COLS & d.keys():
        if d[k] is not None:
            d[k] = json.loads(d[k])
    return d


class Store:
    def __init__(self, data_dir: str):
        self.root = Path(data_dir)
        self.files = self.root / "docs"
        self.files.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.root / "docintel.db", check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.execute("PRAGMA journal_mode=WAL")
        self.db.executescript(SCHEMA)
        self.lock = threading.RLock()

    def _exec(self, sql: str, args: tuple | list = ()) -> sqlite3.Cursor:
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur

    # ---- documents
    def create_document(self, doc_id: str, filename: str, retention_days: int) -> None:
        now = time.time()
        self._exec(
            "INSERT INTO documents (id, filename, status, created_at, expires_at) VALUES (?,?,?,?,?)",
            (doc_id, filename, "processing", now, now + retention_days * 86400),
        )

    def update_document(self, doc_id: str, **fields: Any) -> None:
        cols = []
        vals: list[Any] = []
        for k, v in fields.items():
            cols.append(f"{k}=?")
            vals.append(json.dumps(v) if k in JSON_COLS and v is not None else v)
        self._exec(f"UPDATE documents SET {', '.join(cols)} WHERE id=?", [*vals, doc_id])

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        with self.lock:
            return _row(self.db.execute("SELECT * FROM documents WHERE id=?", (doc_id,)).fetchone())

    def list_documents(self, status: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        sql, args = "SELECT * FROM documents", []
        if status:
            sql += " WHERE status=?"
            args.append(status)
        sql += " ORDER BY created_at DESC LIMIT ?"
        args.append(limit)
        with self.lock:
            return [_row(r) for r in self.db.execute(sql, args).fetchall()]  # type: ignore[misc]

    def expired(self, now: float | None = None) -> list[str]:
        with self.lock:
            rows = self.db.execute(
                "SELECT id FROM documents WHERE expires_at < ?", (now or time.time(),)
            ).fetchall()
        return [r["id"] for r in rows]

    def delete_document(self, doc_id: str) -> bool:
        with self.lock:
            existed = (
                self.db.execute("SELECT 1 FROM documents WHERE id=?", (doc_id,)).fetchone()
                is not None
            )
            for table in ("regions", "pages", "reviews"):
                self.db.execute(f"DELETE FROM {table} WHERE doc_id=?", (doc_id,))
            self.db.execute("DELETE FROM documents WHERE id=?", (doc_id,))
            self.db.commit()
        shutil.rmtree(self.files / doc_id, ignore_errors=True)
        return existed

    # ---- pages and files
    def save_page(
        self, doc_id: str, n: int, width: int, height: int, lines: list[dict[str, Any]]
    ) -> None:
        self._exec(
            "INSERT OR REPLACE INTO pages (doc_id, n, width, height, lines) VALUES (?,?,?,?,?)",
            (doc_id, n, width, height, json.dumps(lines)),
        )

    def get_pages(self, doc_id: str) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM pages WHERE doc_id=? ORDER BY n", (doc_id,)
            ).fetchall()
        return [{**dict(r), "lines": json.loads(r["lines"])} for r in rows]

    def write_image(self, doc_id: str, n: int, kind: str, png: bytes) -> None:
        d = self.files / doc_id
        d.mkdir(parents=True, exist_ok=True)
        (d / f"page-{n}-{kind}.png").write_bytes(png)

    def read_image(self, doc_id: str, n: int, kind: str) -> bytes | None:
        p = self.files / doc_id / f"page-{n}-{kind}.png"
        return p.read_bytes() if p.exists() else None

    # ---- retrieval index
    def replace_regions(
        self, doc_id: str, rows: list[tuple[int, int, str, tuple[int, int, int, int], np.ndarray]]
    ) -> None:
        with self.lock:
            self.db.execute("DELETE FROM regions WHERE doc_id=?", (doc_id,))
            self.db.executemany(
                "INSERT INTO regions (doc_id, page, idx, text, x0, y0, x1, y1, vec) VALUES (?,?,?,?,?,?,?,?,?)",
                [(doc_id, p, i, t, *b, v.astype(np.float32).tobytes()) for p, i, t, b, v in rows],
            )
            self.db.commit()

    def load_regions(self, indexable_statuses: tuple[str, ...]) -> list[sqlite3.Row]:
        marks = ",".join("?" * len(indexable_statuses))
        with self.lock:
            return self.db.execute(
                f"SELECT r.*, d.filename, d.doc_type FROM regions r JOIN documents d ON d.id=r.doc_id "
                f"WHERE d.status IN ({marks}) ORDER BY r.doc_id, r.page, r.idx",
                indexable_statuses,
            ).fetchall()

    # ---- reviews and audit
    def add_review(
        self, doc_id: str, reviewer: str, action: str, corrections: dict | None, note: str | None
    ) -> None:
        self._exec(
            "INSERT INTO reviews (doc_id, reviewer, action, corrections, note, created_at) VALUES (?,?,?,?,?,?)",
            (
                doc_id,
                reviewer,
                action,
                json.dumps(corrections) if corrections else None,
                note,
                time.time(),
            ),
        )

    def list_reviews(self, doc_id: str) -> list[dict[str, Any]]:
        with self.lock:
            rows = self.db.execute(
                "SELECT * FROM reviews WHERE doc_id=? ORDER BY id", (doc_id,)
            ).fetchall()
        return [_row(r) for r in rows]  # type: ignore[misc]

    def audit(
        self, actor: str, action: str, doc_id: str | None = None, detail: str | None = None
    ) -> None:
        self._exec(
            "INSERT INTO audit (ts, actor, action, doc_id, detail) VALUES (?,?,?,?,?)",
            (time.time(), actor, action, doc_id, detail),
        )

    def list_audit(self, limit: int = 100) -> list[dict[str, Any]]:
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    "SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)
                ).fetchall()
            ]

    def stats(self) -> dict[str, Any]:
        with self.lock:
            by_status = {
                r["status"]: r["n"]
                for r in self.db.execute("SELECT status, COUNT(*) n FROM documents GROUP BY status")
            }
            row = self.db.execute(
                "SELECT AVG(ocr_mean) m, AVG(elapsed_s) e, SUM(sent_external) s FROM documents"
            ).fetchone()
        return {
            "by_status": by_status,
            "total": sum(by_status.values()),
            "mean_ocr": row["m"],
            "mean_seconds": row["e"],
            "sent_external": row["s"] or 0,
        }
