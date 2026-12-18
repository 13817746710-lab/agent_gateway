"""SQLite persistence layer for the LLM Gateway (pragmatic single-process store).

Only governance data is stored: prompt templates, the usage/cost ledger and
optional stream checkpoints.  Chat message bodies and plaintext keys are never
persisted.
"""

from __future__ import annotations

import asyncio
import sqlite3
import threading
from pathlib import Path
from typing import Any

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS llm_prompts (
    id TEXT NOT NULL,
    version INTEGER NOT NULL,
    name TEXT NOT NULL,
    description TEXT,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    is_active INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    PRIMARY KEY (id, version)
);
CREATE INDEX IF NOT EXISTS idx_llm_prompts_active ON llm_prompts(id, is_active);

CREATE TABLE IF NOT EXISTS llm_usage_events (
    request_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    api_key_hash TEXT NOT NULL,
    endpoint TEXT NOT NULL,
    requested_model TEXT NOT NULL,
    provider TEXT,
    upstream_model TEXT,
    stream INTEGER NOT NULL,
    status TEXT NOT NULL,
    status_code INTEGER NOT NULL,
    input_tokens INTEGER NOT NULL,
    output_tokens INTEGER NOT NULL,
    cached_tokens INTEGER NOT NULL,
    cost_usd REAL NOT NULL,
    latency_ms REAL NOT NULL,
    first_token_ms REAL,
    retries INTEGER NOT NULL,
    fallbacks INTEGER NOT NULL,
    error_type TEXT,
    error_message TEXT,
    prompt_id TEXT,
    prompt_version INTEGER,
    metadata_json TEXT
);
CREATE INDEX IF NOT EXISTS idx_llm_usage_created ON llm_usage_events(created_at);
CREATE INDEX IF NOT EXISTS idx_llm_usage_model ON llm_usage_events(requested_model);

CREATE TABLE IF NOT EXISTS llm_stream_checkpoints (
    request_id TEXT PRIMARY KEY,
    api TEXT NOT NULL,
    model TEXT NOT NULL,
    status TEXT NOT NULL,
    content TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
"""


class Database:
    """Thread-safe SQLite wrapper exposing async methods."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False, isolation_level=None)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")

    def init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(SCHEMA_SQL)

    def _execute_sync(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            rowid = cur.lastrowid or 0
            cur.close()
            return int(rowid)

    def _query_all_sync(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        with self._lock:
            cur = self._conn.execute(sql, params)
            rows = [dict(r) for r in cur.fetchall()]
            cur.close()
            return rows

    def _query_one_sync(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        rows = self._query_all_sync(sql, params)
        return rows[0] if rows else None

    async def execute(self, sql: str, params: tuple[Any, ...] = ()) -> int:
        return await asyncio.to_thread(self._execute_sync, sql, params)

    async def query_all(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._query_all_sync, sql, params)

    async def query_one(self, sql: str, params: tuple[Any, ...] = ()) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._query_one_sync, sql, params)

    async def ping(self) -> bool:
        await asyncio.to_thread(self._query_one_sync, "SELECT 1 AS ok", ())
        return True

    async def close(self) -> None:
        def _close() -> None:
            with self._lock:
                self._conn.close()

        await asyncio.to_thread(_close)
