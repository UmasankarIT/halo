"""Async SQLite storage for detected model releases and deduplication."""

from __future__ import annotations

import asyncio
import json
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import aiosqlite

from .schemas import ModelRelease, RawItem, utc_now_iso

_SCHEMA = """
CREATE TABLE IF NOT EXISTS releases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    key TEXT NOT NULL UNIQUE,
    provider TEXT NOT NULL,
    model_name TEXT NOT NULL,
    modality TEXT NOT NULL,
    is_new_model_launch INTEGER NOT NULL DEFAULT 1,
    urgency_score INTEGER NOT NULL DEFAULT 5,
    summary TEXT NOT NULL DEFAULT '',
    key_specs TEXT NOT NULL DEFAULT '[]',
    source_name TEXT NOT NULL DEFAULT '',
    source_url TEXT NOT NULL DEFAULT '',
    published_at TEXT,
    detected_at TEXT NOT NULL,
    is_read INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_releases_detected ON releases(detected_at DESC);
CREATE INDEX IF NOT EXISTS idx_releases_urgency ON releases(urgency_score DESC);

CREATE TABLE IF NOT EXISTS seen_releases (
    uid TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT '',
    title TEXT NOT NULL DEFAULT '',
    first_seen_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_seen_first_seen ON seen_releases(first_seen_at DESC);
"""


class Database:
    """Small, dependency-light wrapper around aiosqlite.

    One connection is shared by the whole app; writes are serialised with a lock while
    reads can proceed concurrently. WAL mode keeps the UI polling fast.
    """

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self._conn: aiosqlite.Connection | None = None
        self._write_lock = asyncio.Lock()

    # ------------------------------------------------------------------ setup
    async def connect(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = await aiosqlite.connect(str(self.path))
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute("PRAGMA journal_mode=WAL")
        await self._conn.execute("PRAGMA synchronous=NORMAL")
        await self._conn.execute("PRAGMA busy_timeout=5000")
        await self._conn.commit()

    @property
    def conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            raise RuntimeError("Database.connect() has not been called")
        return self._conn

    async def init_schema(self) -> None:
        await self.conn.executescript(_SCHEMA)
        await self.conn.commit()

    async def close(self) -> None:
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    # ------------------------------------------------------------- dedupe API
    async def filter_unseen(self, items: Sequence[RawItem]) -> list[RawItem]:
        if not items:
            return []
        uids = [item.uid for item in items]
        seen: set[str] = set()
        for start in range(0, len(uids), 500):
            chunk = uids[start : start + 500]
            placeholders = ",".join("?" for _ in chunk)
            cursor = await self.conn.execute(
                f"SELECT uid FROM seen_releases WHERE uid IN ({placeholders})", chunk
            )
            rows = await cursor.fetchall()
            seen.update(row["uid"] for row in rows)
        return [item for item in items if item.uid not in seen]

    async def mark_seen(self, items: Iterable[RawItem]) -> int:
        rows = [(item.uid, item.source, item.title, utc_now_iso()) for item in items]
        if not rows:
            return 0
        async with self._write_lock:
            cursor = await self.conn.executemany(
                "INSERT OR IGNORE INTO seen_releases (uid, source, title, first_seen_at) "
                "VALUES (?, ?, ?, ?)",
                rows,
            )
            await self.conn.commit()
            return cursor.rowcount or 0

    # ------------------------------------------------------------ release API
    async def save_releases(self, releases: Iterable[ModelRelease]) -> list[ModelRelease]:
        saved: list[ModelRelease] = []
        async with self._write_lock:
            for release in releases:
                cursor = await self.conn.execute(
                    """
                    INSERT OR IGNORE INTO releases (
                        key, provider, model_name, modality, is_new_model_launch,
                        urgency_score, summary, key_specs, source_name, source_url,
                        published_at, detected_at, is_read
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        release.key,
                        release.provider,
                        release.model_name,
                        release.modality,
                        1 if release.is_new_model_launch else 0,
                        release.urgency_score,
                        release.summary,
                        json.dumps(release.key_specs),
                        release.source_name,
                        release.source_url,
                        release.published_at,
                        release.detected_at,
                    ),
                )
                if cursor.rowcount:
                    saved.append(release.model_copy(update={"id": cursor.lastrowid}))
            await self.conn.commit()
        return saved

    async def recent_releases(
        self, limit: int = 20, only_unread: bool = False
    ) -> list[ModelRelease]:
        where = "WHERE is_read = 0" if only_unread else ""
        cursor = await self.conn.execute(
            f"SELECT * FROM releases {where} ORDER BY detected_at DESC, urgency_score DESC LIMIT ?",
            (limit,),
        )
        rows = await cursor.fetchall()
        return [self._row_to_release(row) for row in rows]

    async def search_releases(
        self,
        query: str = "",
        modality: str = "",
        provider: str = "",
        limit: int = 8,
    ) -> list[ModelRelease]:
        clauses: list[str] = []
        params: list[Any] = []
        if query.strip():
            like = f"%{query.strip()}%"
            clauses.append(
                "(model_name LIKE ? OR provider LIKE ? OR summary LIKE ? OR key_specs LIKE ?)"
            )
            params.extend([like, like, like, like])
        if modality.strip():
            clauses.append("modality = ?")
            params.append(modality.strip().lower())
        if provider.strip():
            clauses.append("provider LIKE ?")
            params.append(f"%{provider.strip()}%")
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(max(1, min(int(limit), 25)))
        cursor = await self.conn.execute(
            f"""
            SELECT * FROM releases {where}
            ORDER BY urgency_score DESC, detected_at DESC
            LIMIT ?
            """,
            params,
        )
        rows = await cursor.fetchall()
        return [self._row_to_release(row) for row in rows]

    async def get_release(self, release_id: int) -> ModelRelease | None:
        cursor = await self.conn.execute("SELECT * FROM releases WHERE id = ?", (release_id,))
        row = await cursor.fetchone()
        return self._row_to_release(row) if row else None

    async def unread_count(self) -> int:
        cursor = await self.conn.execute("SELECT COUNT(*) AS n FROM releases WHERE is_read = 0")
        row = await cursor.fetchone()
        return int(row["n"]) if row else 0

    async def mark_all_read(self) -> int:
        async with self._write_lock:
            cursor = await self.conn.execute("UPDATE releases SET is_read = 1 WHERE is_read = 0")
            await self.conn.commit()
            return cursor.rowcount or 0

    async def count_releases(self) -> int:
        cursor = await self.conn.execute("SELECT COUNT(*) AS n FROM releases")
        row = await cursor.fetchone()
        return int(row["n"]) if row else 0

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _row_to_release(row: aiosqlite.Row) -> ModelRelease:
        try:
            key_specs = json.loads(row["key_specs"] or "[]")
        except (TypeError, ValueError):
            key_specs = []
        if not isinstance(key_specs, list):
            key_specs = []
        return ModelRelease(
            id=row["id"],
            key=row["key"],
            provider=row["provider"],
            model_name=row["model_name"],
            modality=row["modality"],
            is_new_model_launch=bool(row["is_new_model_launch"]),
            urgency_score=int(row["urgency_score"]),
            summary=row["summary"] or "",
            key_specs=[str(s) for s in key_specs],
            source_name=row["source_name"] or "",
            source_url=row["source_url"] or "",
            published_at=row["published_at"],
            detected_at=row["detected_at"],
            is_read=bool(row["is_read"]),
        )
