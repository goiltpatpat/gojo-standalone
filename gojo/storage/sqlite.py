"""
SQLite storage backend for standalone persistent workflows.
Stores artifacts, feed cache, FTS5 search index, and story snapshots in a local .db file.
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

from ..types import DigestArtifact, DigestFeedItem, artifact_row_to_model
from .base import (
    StorageBackend,
    build_topic_timeline,
    cosine_similarity,
    parse_iso_utc,
    parse_topic_clauses,
    rrf_fuse_artifacts,
)

_SNAPSHOT_CHUNK_SIZE = 500


def _sanitize_fts_query(query: str) -> str | None:
    """Convert an arbitrary query string into a safe FTS5 MATCH expression."""
    if not query or not query.strip():
        return None
    terms: list[str] = []
    for raw_token in query.split():
        cleaned = raw_token.replace('"', "").strip()
        if cleaned and re.search(r"\w", cleaned):
            terms.append(f'"{cleaned}"')
    if not terms:
        return None
    return " ".join(terms)


def _row_to_artifact(row: sqlite3.Row) -> DigestArtifact:
    data = dict(row)
    if data.get("summary_extra"):
        try:
            data["summary_extra"] = json.loads(data["summary_extra"])
        except Exception:
            data["summary_extra"] = {}
    return artifact_row_to_model(data)


class SQLiteStorage(StorageBackend):
    """File-backed SQLite storage for standalone deployments."""

    def __init__(self, db_path: str | Path = "gojo_hn.db") -> None:
        self.db_path = str(db_path)
        self._init_db()

    @property
    def layer_name(self) -> str:
        return "sqlite"

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        return conn

    def _get_connection(self) -> sqlite3.Connection:
        return self._connect()

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hn_artifacts (
                        id TEXT PRIMARY KEY,
                        fingerprint TEXT UNIQUE NOT NULL,
                        fingerprint_version TEXT DEFAULT 'v2',
                        feed_provider TEXT NOT NULL,
                        external_id TEXT NOT NULL,
                        title TEXT,
                        source_url TEXT,
                        locale TEXT NOT NULL,
                        prompt_version TEXT NOT NULL,
                        model TEXT,
                        summary_markdown TEXT NOT NULL,
                        summary_type TEXT DEFAULT 'quick',
                        summary_extra TEXT,
                        content_length INTEGER,
                        generated_ms INTEGER,
                        source_fetch_status TEXT,
                        model_version TEXT,
                        created_at TEXT,
                        created_by_user_id TEXT
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hn_artifacts_fingerprint
                    ON hn_artifacts(fingerprint);
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hn_artifacts_ext_id
                    ON hn_artifacts(external_id);
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hn_feed_cache (
                        cache_key TEXT PRIMARY KEY,
                        feed_id TEXT NOT NULL,
                        page INTEGER NOT NULL,
                        payload TEXT NOT NULL,
                        expires_at REAL NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE VIRTUAL TABLE IF NOT EXISTS hn_artifacts_fts USING fts5(
                        title,
                        summary_markdown,
                        source_url,
                        content='hn_artifacts',
                        content_rowid='rowid'
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS hn_artifacts_ai
                    AFTER INSERT ON hn_artifacts BEGIN
                        INSERT INTO hn_artifacts_fts(rowid, title, summary_markdown, source_url)
                        VALUES (
                            new.rowid,
                            COALESCE(new.title, ''),
                            COALESCE(new.summary_markdown, ''),
                            COALESCE(new.source_url, '')
                        );
                    END;
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS hn_artifacts_ad
                    AFTER DELETE ON hn_artifacts BEGIN
                        INSERT INTO hn_artifacts_fts(
                            hn_artifacts_fts, rowid, title, summary_markdown, source_url
                        )
                        VALUES (
                            'delete',
                            old.rowid,
                            COALESCE(old.title, ''),
                            COALESCE(old.summary_markdown, ''),
                            COALESCE(old.source_url, '')
                        );
                    END;
                    """
                )
                conn.execute(
                    """
                    CREATE TRIGGER IF NOT EXISTS hn_artifacts_au
                    AFTER UPDATE ON hn_artifacts BEGIN
                        INSERT INTO hn_artifacts_fts(
                            hn_artifacts_fts, rowid, title, summary_markdown, source_url
                        )
                        VALUES (
                            'delete',
                            old.rowid,
                            COALESCE(old.title, ''),
                            COALESCE(old.summary_markdown, ''),
                            COALESCE(old.source_url, '')
                        );
                        INSERT INTO hn_artifacts_fts(rowid, title, summary_markdown, source_url)
                        VALUES (
                            new.rowid,
                            COALESCE(new.title, ''),
                            COALESCE(new.summary_markdown, ''),
                            COALESCE(new.source_url, '')
                        );
                    END;
                    """
                )
                art_count = conn.execute("SELECT COUNT(*) FROM hn_artifacts;").fetchone()[0]
                fts_count = conn.execute(
                    "SELECT COUNT(*) FROM hn_artifacts_fts_docsize;"
                ).fetchone()[0]
                if art_count != fts_count:
                    conn.execute(
                        "INSERT INTO hn_artifacts_fts(hn_artifacts_fts) VALUES('rebuild');"
                    )

                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hn_story_snapshots (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        external_id TEXT NOT NULL,
                        feed_provider TEXT DEFAULT 'hn',
                        feed_id TEXT NOT NULL,
                        rank INTEGER NOT NULL,
                        score INTEGER,
                        descendants INTEGER,
                        seen_at TEXT NOT NULL,
                        title TEXT DEFAULT '',
                        url TEXT DEFAULT ''
                    );
                    """
                )
                existing_snap_cols = {
                    row["name"]
                    for row in conn.execute("PRAGMA table_info(hn_story_snapshots);").fetchall()
                }
                if "feed_provider" not in existing_snap_cols:
                    conn.execute(
                        "ALTER TABLE hn_story_snapshots ADD COLUMN feed_provider TEXT DEFAULT 'hn';"
                    )
                if "title" not in existing_snap_cols:
                    conn.execute(
                        "ALTER TABLE hn_story_snapshots ADD COLUMN title TEXT DEFAULT '';"
                    )
                if "url" not in existing_snap_cols:
                    conn.execute(
                        "ALTER TABLE hn_story_snapshots ADD COLUMN url TEXT DEFAULT '';"
                    )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hn_story_snapshots_ext_seen
                    ON hn_story_snapshots(external_id, seen_at DESC, id DESC);
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_hn_story_snapshots_seen_at
                    ON hn_story_snapshots(seen_at DESC);
                    """
                )
                # Hybrid search embeddings table (works zero-dep with pure-Python cosine or sqlite-vec)
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS hn_artifact_embeddings (
                        artifact_id TEXT PRIMARY KEY,
                        embedding_json TEXT NOT NULL,
                        dims INTEGER NOT NULL,
                        updated_at TEXT NOT NULL
                    );
                    """
                )
                # SQLite-Native Entity Temporal Knowledge Graph tables
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS gojo_entity_mentions (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        entity TEXT NOT NULL,
                        external_id TEXT NOT NULL,
                        feed_provider TEXT DEFAULT 'hn',
                        sentiment TEXT DEFAULT 'neutral',
                        seen_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_gojo_entity_mentions_seen
                    ON gojo_entity_mentions(seen_at DESC, entity);
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS gojo_entity_edges (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        src TEXT NOT NULL,
                        relation TEXT NOT NULL,
                        dst TEXT NOT NULL,
                        external_id TEXT NOT NULL,
                        sentiment TEXT DEFAULT 'neutral',
                        seen_at TEXT NOT NULL
                    );
                    """
                )
                conn.execute(
                    """
                    CREATE INDEX IF NOT EXISTS idx_gojo_entity_edges_seen
                    ON gojo_entity_edges(seen_at DESC, src, dst);
                    """
                )
        finally:
            conn.close()

    def _get_artifact_by_fingerprint_sync(self, fingerprint: str) -> DigestArtifact | None:
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT * FROM hn_artifacts WHERE fingerprint = ? LIMIT 1;", (fingerprint,)
            )
            row = cur.fetchone()
            return _row_to_artifact(row) if row else None
        finally:
            conn.close()

    async def get_artifact_by_fingerprint(self, fingerprint: str) -> DigestArtifact | None:
        return await asyncio.to_thread(self._get_artifact_by_fingerprint_sync, fingerprint)

    def _get_artifact_by_id_sync(self, artifact_id: str) -> DigestArtifact | None:
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT * FROM hn_artifacts WHERE id = ? LIMIT 1;", (artifact_id,)
            )
            row = cur.fetchone()
            return _row_to_artifact(row) if row else None
        finally:
            conn.close()

    async def get_artifact_by_id(self, artifact_id: str) -> DigestArtifact | None:
        return await asyncio.to_thread(self._get_artifact_by_id_sync, artifact_id)

    def _save_artifact_sync(self, artifact: DigestArtifact) -> DigestArtifact:
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO hn_artifacts (
                        id, fingerprint, fingerprint_version, feed_provider, external_id,
                        title, source_url, locale, prompt_version, model,
                        summary_markdown, summary_type, summary_extra, content_length,
                        generated_ms, source_fetch_status, model_version, created_at, created_by_user_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(fingerprint) DO UPDATE SET
                        title = excluded.title,
                        source_url = excluded.source_url,
                        summary_markdown = excluded.summary_markdown,
                        summary_extra = excluded.summary_extra,
                        model = excluded.model,
                        content_length = excluded.content_length,
                        generated_ms = excluded.generated_ms,
                        source_fetch_status = excluded.source_fetch_status,
                        model_version = excluded.model_version,
                        created_at = excluded.created_at,
                        created_by_user_id = excluded.created_by_user_id;
                    """,
                    (
                        artifact.id,
                        artifact.fingerprint,
                        artifact.fingerprint_version,
                        artifact.feed_provider,
                        artifact.external_id,
                        artifact.title,
                        artifact.source_url,
                        artifact.locale,
                        artifact.prompt_version,
                        artifact.model,
                        artifact.summary_markdown,
                        artifact.summary_type,
                        json.dumps(artifact.summary_extra, ensure_ascii=False),
                        artifact.content_length,
                        artifact.generated_ms,
                        artifact.source_fetch_status,
                        artifact.model_version,
                        artifact.created_at.isoformat() if artifact.created_at else None,
                        artifact.created_by_user_id,
                    ),
                )
                row = conn.execute(
                    "SELECT id FROM hn_artifacts WHERE fingerprint = ? LIMIT 1;",
                    (artifact.fingerprint,),
                ).fetchone()
            if row is not None and row["id"] != artifact.id:
                return artifact.model_copy(update={"id": row["id"]})
            return artifact
        finally:
            conn.close()

    async def save_artifact(self, artifact: DigestArtifact) -> DigestArtifact:
        return await asyncio.to_thread(self._save_artifact_sync, artifact)

    def _get_feed_cache_sync(
        self, feed_id: str, page: int, page_size: int
    ) -> dict[str, Any] | None:
        key = f"{feed_id}:{page}:{page_size}"
        now = time.time()
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT payload, expires_at FROM hn_feed_cache WHERE cache_key = ?;", (key,)
            )
            row = cur.fetchone()
            if not row:
                return None
            if now > row["expires_at"]:
                with conn:
                    conn.execute("DELETE FROM hn_feed_cache WHERE cache_key = ?;", (key,))
                return None
            try:
                return json.loads(row["payload"])
            except Exception:
                return None
        finally:
            conn.close()

    async def get_feed_cache(
        self, feed_id: str, page: int, page_size: int = 15
    ) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._get_feed_cache_sync, feed_id, page, page_size)

    def _set_feed_cache_sync(
        self,
        feed_id: str,
        page: int,
        data: dict[str, Any],
        ttl_seconds: int,
        page_size: int,
    ) -> None:
        key = f"{feed_id}:{page}:{page_size}"
        expires_at = time.time() + ttl_seconds
        payload = json.dumps(data, ensure_ascii=False)
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO hn_feed_cache (cache_key, feed_id, page, payload, expires_at)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(cache_key) DO UPDATE SET
                        payload = excluded.payload,
                        expires_at = excluded.expires_at;
                    """,
                    (key, feed_id, page, payload, expires_at),
                )
        finally:
            conn.close()

    async def set_feed_cache(
        self,
        feed_id: str,
        page: int,
        data: dict[str, Any],
        ttl_seconds: int,
        page_size: int = 15,
    ) -> None:
        await asyncio.to_thread(
            self._set_feed_cache_sync, feed_id, page, data, ttl_seconds, page_size
        )

    def _prune_expired_feed_cache_sync(self) -> int:
        now = time.time()
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    "DELETE FROM hn_feed_cache WHERE expires_at < ?;", (now,)
                )
                return max(0, cur.rowcount)
        finally:
            conn.close()

    async def prune_expired_feed_cache(self) -> int:
        return await asyncio.to_thread(self._prune_expired_feed_cache_sync)

    def _list_recent_artifacts_sync(self, limit: int) -> list[DigestArtifact]:
        if limit <= 0:
            return []
        conn = self._connect()
        try:
            cur = conn.execute(
                "SELECT * FROM hn_artifacts ORDER BY rowid DESC LIMIT ?;", (limit,)
            )
            return [_row_to_artifact(r) for r in cur.fetchall()]
        finally:
            conn.close()

    async def list_recent_artifacts(self, limit: int = 20) -> list[DigestArtifact]:
        return await asyncio.to_thread(self._list_recent_artifacts_sync, limit)

    def _search_artifacts_sync(self, query: str, limit: int) -> list[DigestArtifact]:
        if limit <= 0:
            return []
        fts_query = _sanitize_fts_query(query)
        if not fts_query:
            return []
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                SELECT a.*
                FROM hn_artifacts_fts f
                JOIN hn_artifacts a ON a.rowid = f.rowid
                WHERE hn_artifacts_fts MATCH ?
                ORDER BY bm25(hn_artifacts_fts, 3.0, 1.0, 0.5)
                LIMIT ?;
                """,
                (fts_query, limit),
            )
            return [_row_to_artifact(r) for r in cur.fetchall()]
        except sqlite3.OperationalError:
            return []
        finally:
            conn.close()

    async def search_artifacts(self, query: str, limit: int = 10) -> list[DigestArtifact]:
        return await asyncio.to_thread(self._search_artifacts_sync, query, limit)

    def _record_story_snapshots_sync(
        self, feed_id: str, items: list[DigestFeedItem]
    ) -> int:
        if not items:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        rows = [
            (
                str(item.external_id),
                str(item.feed_provider or "hn"),
                feed_id,
                rank,
                item.score,
                item.descendants,
                now_iso,
                item.title or "",
                item.url or "",
            )
            for rank, item in enumerate(items, start=1)
        ]
        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    """
                    INSERT INTO hn_story_snapshots (
                        external_id, feed_provider, feed_id, rank, score, descendants, seen_at, title, url
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    rows,
                )
            return len(rows)
        finally:
            conn.close()

    async def record_story_snapshots(
        self, feed_id: str, items: list[DigestFeedItem]
    ) -> int:
        return await asyncio.to_thread(self._record_story_snapshots_sync, feed_id, items)

    def _get_latest_snapshots_sync(
        self, external_ids: list[str], feed_provider: str | None = None
    ) -> dict[str, dict[str, Any]]:
        if not external_ids:
            return {}
        unique_ids = list(dict.fromkeys(str(eid) for eid in external_ids))
        result: dict[str, dict[str, Any]] = {}
        conn = self._connect()
        try:
            for start in range(0, len(unique_ids), _SNAPSHOT_CHUNK_SIZE):
                chunk = unique_ids[start : start + _SNAPSHOT_CHUNK_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                params: list[Any] = list(chunk)
                provider_clause = ""
                if feed_provider:
                    provider_clause = " AND COALESCE(feed_provider, 'hn') = ?"
                    params.append(feed_provider)
                cur = conn.execute(
                    f"""
                    SELECT external_id, COALESCE(feed_provider, 'hn') AS feed_provider,
                           feed_id, rank, score, descendants, seen_at
                    FROM (
                        SELECT
                            external_id,
                            feed_provider,
                            feed_id,
                            rank,
                            score,
                            descendants,
                            seen_at,
                            ROW_NUMBER() OVER (
                                PARTITION BY external_id
                                ORDER BY seen_at DESC, id DESC
                            ) AS rn
                        FROM hn_story_snapshots
                        WHERE external_id IN ({placeholders}){provider_clause}
                    )
                    WHERE rn = 1;
                    """,
                    params,
                )
                for row in cur.fetchall():
                    result[str(row["external_id"])] = {
                        "rank": row["rank"],
                        "score": row["score"],
                        "descendants": row["descendants"],
                        "seen_at": row["seen_at"],
                        "feed_id": row["feed_id"],
                        "feed_provider": row["feed_provider"],
                    }
            return result
        finally:
            conn.close()

    async def get_latest_snapshots(
        self, external_ids: list[str], *, feed_provider: str | None = None
    ) -> dict[str, dict[str, Any]]:
        return await asyncio.to_thread(
            self._get_latest_snapshots_sync, external_ids, feed_provider
        )

    def _query_snapshots_since_sync(self, cutoff_iso: str) -> list[dict[str, Any]]:
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                SELECT external_id, feed_id, rank, score, descendants, seen_at, title, url
                FROM hn_story_snapshots
                WHERE seen_at >= ?
                ORDER BY seen_at ASC, id ASC;
                """,
                (cutoff_iso,),
            )
            return [dict(row) for row in cur.fetchall()]
        finally:
            conn.close()

    async def get_topic_timeline(
        self, topic: str, *, days: int = 30, limit: int = 50
    ) -> dict[str, Any]:
        clauses = parse_topic_clauses(topic)
        window_days = max(0, int(days))
        if not clauses or window_days <= 0 or limit <= 0:
            return build_topic_timeline(topic, window_days, max(0, int(limit)), [], [])

        now = datetime.now(timezone.utc)
        # Pad SQL cutoff by 1 day to avoid excluding rows with non-UTC ISO offsets;
        # build_topic_timeline enforces the exact UTC cutoff.
        sql_cutoff_iso = (now - timedelta(days=window_days + 1)).isoformat()
        snapshots = await asyncio.to_thread(self._query_snapshots_since_sync, sql_cutoff_iso)

        art_limit = min(limit, 15)
        if len(clauses) == 1:
            artifacts = await self.search_artifacts(topic, limit=art_limit)
        else:
            seen_ids: set[str] = set()
            artifacts = []
            for clause in clauses:
                hits = await self.search_artifacts(" ".join(clause), limit=art_limit)
                for art in hits:
                    if art.id not in seen_ids:
                        seen_ids.add(art.id)
                        artifacts.append(art)
                        if len(artifacts) >= art_limit:
                            break
                if len(artifacts) >= art_limit:
                    break

        return build_topic_timeline(
            topic, window_days, limit, snapshots, artifacts, now=now
        )

    def _get_recent_interest_corpus_sync(self, limit: int) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        conn = self._connect()
        try:
            cur = conn.execute(
                """
                SELECT title, source_url, summary_extra, created_at
                FROM hn_artifacts
                ORDER BY rowid DESC
                LIMIT ?;
                """,
                (limit,),
            )
            corpus: list[dict[str, str]] = []
            for row in cur.fetchall():
                extra_raw = row["summary_extra"]
                key_takeaway = ""
                if extra_raw:
                    try:
                        parsed = json.loads(extra_raw)
                        if isinstance(parsed, dict):
                            key_takeaway = str(parsed.get("key_takeaway") or "")
                    except Exception:
                        key_takeaway = ""
                corpus.append(
                    {
                        "title": str(row["title"] or ""),
                        "key_takeaway": key_takeaway,
                        "source_url": str(row["source_url"] or ""),
                        "created_at": str(row["created_at"] or ""),
                    }
                )
            return corpus
        finally:
            conn.close()

    async def get_recent_interest_corpus(self, *, limit: int = 40) -> list[dict[str, str]]:
        return await asyncio.to_thread(self._get_recent_interest_corpus_sync, limit)

    def _get_artifacts_by_external_ids_sync(
        self, external_ids: list[str], feed_provider: str
    ) -> dict[str, list[DigestArtifact]]:
        unique_ids = list(dict.fromkeys(str(e) for e in external_ids if e))
        if not unique_ids:
            return {}
        out: dict[str, list[DigestArtifact]] = {}
        conn = self._connect()
        try:
            for start in range(0, len(unique_ids), _SNAPSHOT_CHUNK_SIZE):
                chunk = unique_ids[start : start + _SNAPSHOT_CHUNK_SIZE]
                placeholders = ",".join("?" for _ in chunk)
                cur = conn.execute(
                    f"""
                    SELECT * FROM hn_artifacts
                    WHERE feed_provider = ? AND external_id IN ({placeholders})
                    ORDER BY rowid DESC;
                    """,
                    [feed_provider, *chunk],
                )
                for row in cur.fetchall():
                    art = _row_to_artifact(row)
                    out.setdefault(art.external_id, []).append(art)
            return out
        finally:
            conn.close()

    async def get_artifacts_by_external_ids(
        self, external_ids: list[str], *, feed_provider: str = "hn"
    ) -> dict[str, list[DigestArtifact]]:
        return await asyncio.to_thread(
            self._get_artifacts_by_external_ids_sync, external_ids, feed_provider
        )

    def _prune_old_snapshots_sync(self, max_age_days: int) -> int:
        cutoff_iso = (datetime.now(timezone.utc) - timedelta(days=max(1, max_age_days))).isoformat()
        conn = self._connect()
        try:
            with conn:
                cur = conn.execute(
                    "DELETE FROM hn_story_snapshots WHERE seen_at < ?;", (cutoff_iso,)
                )
                return max(0, cur.rowcount)
        finally:
            conn.close()

    async def prune_old_snapshots(self, *, max_age_days: int = 90) -> int:
        return await asyncio.to_thread(self._prune_old_snapshots_sync, max_age_days)

    def _save_artifact_embedding_sync(self, artifact_id: str, embedding: list[float]) -> None:
        if not artifact_id or not embedding:
            return
        now_iso = datetime.now(timezone.utc).isoformat()
        payload = json.dumps([float(x) for x in embedding])
        conn = self._connect()
        try:
            with conn:
                conn.execute(
                    """
                    INSERT INTO hn_artifact_embeddings (artifact_id, embedding_json, dims, updated_at)
                    VALUES (?, ?, ?, ?)
                    ON CONFLICT(artifact_id) DO UPDATE SET
                        embedding_json = excluded.embedding_json,
                        dims = excluded.dims,
                        updated_at = excluded.updated_at;
                    """,
                    (str(artifact_id), payload, len(embedding), now_iso),
                )
        finally:
            conn.close()

    async def save_artifact_embedding(
        self, artifact_id: str, embedding: list[float]
    ) -> None:
        await asyncio.to_thread(self._save_artifact_embedding_sync, artifact_id, embedding)

    def _vector_search_artifacts_sync(
        self, query_embedding: list[float], limit: int
    ) -> list[DigestArtifact]:
        if not query_embedding or limit <= 0:
            return []
        conn = self._connect()
        try:
            rows = conn.execute(
                """
                SELECT e.embedding_json, a.*
                FROM hn_artifact_embeddings e
                JOIN hn_artifacts a ON a.id = e.artifact_id
                WHERE e.dims = ?;
                """,
                (len(query_embedding),),
            ).fetchall()
            scored: list[tuple[float, DigestArtifact]] = []
            for row in rows:
                try:
                    vec = json.loads(row["embedding_json"])
                except Exception:
                    continue
                sim = cosine_similarity(query_embedding, vec)
                if sim > 0.0:
                    scored.append((sim, _row_to_artifact(row)))
            scored.sort(key=lambda pair: pair[0], reverse=True)
            return [art for _, art in scored[:limit]]
        finally:
            conn.close()

    async def search_artifacts_hybrid(
        self,
        query: str,
        *,
        query_embedding: list[float] | None = None,
        limit: int = 10,
    ) -> list[DigestArtifact]:
        lexical = await self.search_artifacts(query, limit=max(limit * 2, 10))
        if not query_embedding:
            return lexical[:limit]
        vec_hits = await asyncio.to_thread(
            self._vector_search_artifacts_sync, query_embedding, max(limit * 2, 10)
        )
        if not vec_hits:
            return lexical[:limit]
        return rrf_fuse_artifacts(lexical, vec_hits, limit=limit)

    def _record_entity_mentions_sync(
        self,
        external_id: str,
        feed_provider: str,
        entities: list[str],
        relations: list[tuple[str, str, str]] | None,
        sentiment: str,
        seen_at: str | None,
    ) -> int:
        clean_ents = list(dict.fromkeys(e.strip().lower() for e in entities if e and e.strip()))
        if not clean_ents:
            return 0
        ts = seen_at or datetime.now(timezone.utc).isoformat()
        mention_rows = [
            (ent, str(external_id), feed_provider, sentiment, ts) for ent in clean_ents
        ]
        edge_rows: list[tuple[str, str, str, str, str, str]] = [
            (a, "co_occurs_with", b, str(external_id), sentiment, ts)
            for a, b in combinations(sorted(clean_ents[:10]), 2)
        ]
        for src, rel, dst in relations or []:
            s, r, d = src.strip().lower(), rel.strip().lower(), dst.strip().lower()
            if s and r and d and s != d:
                edge_rows.append((s, r, d, str(external_id), sentiment, ts))

        conn = self._connect()
        try:
            with conn:
                conn.executemany(
                    """
                    INSERT INTO gojo_entity_mentions (entity, external_id, feed_provider, sentiment, seen_at)
                    VALUES (?, ?, ?, ?, ?);
                    """,
                    mention_rows,
                )
                if edge_rows:
                    conn.executemany(
                        """
                        INSERT INTO gojo_entity_edges (src, relation, dst, external_id, sentiment, seen_at)
                        VALUES (?, ?, ?, ?, ?, ?);
                        """,
                        edge_rows,
                    )
            return len(clean_ents)
        finally:
            conn.close()

    async def record_entity_mentions(
        self,
        *,
        external_id: str,
        feed_provider: str = "hn",
        entities: list[str],
        relations: list[tuple[str, str, str]] | None = None,
        sentiment: str = "neutral",
        seen_at: str | None = None,
    ) -> int:
        return await asyncio.to_thread(
            self._record_entity_mentions_sync,
            external_id,
            feed_provider,
            entities,
            relations,
            sentiment,
            seen_at,
        )

    def _get_entity_graph_pulse_sync(
        self, entity: str | None, days: int, limit: int
    ) -> dict[str, Any]:
        window_days = max(1, int(days))
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=window_days)
        recent_cutoff = now - timedelta(days=max(1, window_days // 4))
        sql_cutoff = (cutoff - timedelta(days=1)).isoformat()

        conn = self._connect()
        try:
            m_rows = conn.execute(
                "SELECT entity, seen_at FROM gojo_entity_mentions WHERE seen_at >= ?;",
                (sql_cutoff,),
            ).fetchall()
            e_rows = conn.execute(
                "SELECT src, relation, dst, seen_at FROM gojo_entity_edges WHERE seen_at >= ?;",
                (sql_cutoff,),
            ).fetchall()
        finally:
            conn.close()

        counts: Counter[str] = Counter()
        recent_counts: Counter[str] = Counter()
        for row in m_rows:
            dt = parse_iso_utc(row["seen_at"])
            if dt is None or dt < cutoff:
                continue
            ent = str(row["entity"])
            counts[ent] += 1
            if dt >= recent_cutoff:
                recent_counts[ent] += 1

        top_entities = [
            {
                "entity": ent,
                "mentions": cnt,
                "recent_mentions": recent_counts.get(ent, 0),
                "momentum_ratio": round(recent_counts.get(ent, 0) / max(cnt, 1), 3),
            }
            for ent, cnt in counts.most_common(limit)
        ]

        target = entity.strip().lower() if entity and entity.strip() else None
        rel_counter: Counter[tuple[str, str, str]] = Counter()
        co_recent: Counter[tuple[str, str]] = Counter()
        co_total: Counter[tuple[str, str]] = Counter()
        for row in e_rows:
            dt = parse_iso_utc(row["seen_at"])
            if dt is None or dt < cutoff:
                continue
            src, rel, dst = str(row["src"]), str(row["relation"]), str(row["dst"])
            if target and target not in (src, dst):
                continue
            rel_counter[(src, rel, dst)] += 1
            if rel == "co_occurs_with":
                pair = (src, dst)
                co_total[pair] += 1
                if dt >= recent_cutoff:
                    co_recent[pair] += 1

        relations = [
            {"src": s, "relation": r, "dst": d, "weight": w}
            for (s, r, d), w in rel_counter.most_common(limit)
        ]
        bursts = [
            {
                "pair": [a, b],
                "total_cooccurrences": co_total[(a, b)],
                "recent_cooccurrences": co_recent[(a, b)],
                "burst_ratio": round(co_recent[(a, b)] / max(co_total[(a, b)], 1), 3),
            }
            for (a, b), _ in co_recent.most_common(limit)
            if co_recent[(a, b)] >= 1
        ]
        return {
            "entity": target,
            "window_days": window_days,
            "top_entities": top_entities,
            "relations": relations,
            "cooccurrence_bursts": bursts,
        }

    async def get_entity_graph_pulse(
        self,
        *,
        entity: str | None = None,
        days: int = 30,
        limit: int = 15,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(
            self._get_entity_graph_pulse_sync, entity, days, limit
        )
