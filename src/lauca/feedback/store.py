"""Penyimpanan percakapan + feedback pengguna di SQLite (ringan untuk VPS 2 GB)."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS turns (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    model TEXT NOT NULL,
    messages TEXT NOT NULL,
    answer TEXT NOT NULL,
    consent INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS feedback (
    turn_id TEXT NOT NULL REFERENCES turns(id),
    created_at REAL NOT NULL,
    rating INTEGER NOT NULL CHECK (rating IN (-1, 1)),
    correction TEXT,
    PRIMARY KEY (turn_id)
);
"""


class FeedbackStore:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self._db = sqlite3.connect(self.path, check_same_thread=False)
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.executescript(SCHEMA)

    def log_turn(self, model: str, messages: list[dict], answer: str, consent: bool) -> str:
        tid = uuid.uuid4().hex
        self._db.execute(
            "INSERT INTO turns VALUES (?, ?, ?, ?, ?, ?)",
            (tid, time.time(), model, json.dumps(messages, ensure_ascii=False), answer, int(consent)),
        )
        self._db.commit()
        return tid

    def add_feedback(self, turn_id: str, rating: int, correction: str | None = None) -> None:
        if rating not in (-1, 1):
            raise ValueError("rating harus -1 atau 1")
        if not self._db.execute("SELECT 1 FROM turns WHERE id=?", (turn_id,)).fetchone():
            raise KeyError(turn_id)
        self._db.execute(
            "INSERT OR REPLACE INTO feedback VALUES (?, ?, ?, ?)",
            (turn_id, time.time(), rating, correction),
        )
        self._db.commit()

    def rows(self, since: float = 0.0, consent_only: bool = True) -> list[dict]:
        q = (
            "SELECT t.id, t.model, t.messages, t.answer, f.rating, f.correction, f.created_at "
            "FROM turns t JOIN feedback f ON f.turn_id = t.id WHERE f.created_at >= ?"
        )
        if consent_only:
            q += " AND t.consent = 1"
        out = []
        for r in self._db.execute(q, (since,)):
            out.append({"id": r[0], "model": r[1], "messages": json.loads(r[2]), "answer": r[3],
                        "rating": r[4], "correction": r[5], "feedback_at": r[6]})
        return out

    def close(self) -> None:
        self._db.close()
