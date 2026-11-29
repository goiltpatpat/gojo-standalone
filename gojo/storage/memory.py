"""
In-memory storage backend for testing and zero-file ephemeral runs.
"""

from __future__ import annotations

import copy
import re
import time
from collections import Counter
from datetime import datetime, timedelta, timezone
from itertools import combinations
from typing import Any

from ..types import DigestArtifact, DigestFeedItem
from .base import (
    StorageBackend,
    build_topic_timeline,
    cosine_similarity,
    parse_iso_utc,
    parse_topic_clauses,
    rrf_fuse_artifacts,
)


class MemoryStorage(StorageBackend):
    """Stores artifacts, feed cache, snapshots, embeddings, and entity TKG in process memory."""

    def __init__(self) -> None:
        self._artifacts_by_fp: dict[str, DigestArtifact] = {}
        self._artifacts_by_id: dict[str, DigestArtifact] = {}
        self._feed_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._snapshots: dict[str, list[dict[str, Any]]] = {}
        self._embeddings: dict[str, list[float]] = {}
        self._entity_mentions: list[dict[str, Any]] = []
        self._entity_edges: list[dict[str, Any]] = []

    @property
    def layer_name(self) -> str:
        return "memory"

    async def get_artifact_by_fingerprint(self, fingerprint: str) -> DigestArtifact | None:
        return self._artifacts_by_fp.get(fingerprint)

    async def get_artifact_by_id(self, artifact_id: str) -> DigestArtifact | None:
        return self._artifacts_by_id.get(artifact_id)

    async def save_artifact(self, artifact: DigestArtifact) -> DigestArtifact:
        existing = self._artifacts_by_fp.get(artifact.fingerprint)
        if existing is not None and existing.id != artifact.id:
            artifact = artifact.model_copy(update={"id": existing.id})
        self._artifacts_by_fp[artifact.fingerprint] = artifact
        self._artifacts_by_id[artifact.id] = artifact
        return artifact

    async def get_feed_cache(
        self, feed_id: str, page: int, page_size: int = 15
    ) -> dict[str, Any] | None:
        key = f"{feed_id}:{page}:{page_size}"
        item = self._feed_cache.get(key)
        if not item:
            return None
        expires_at, data = item
        if time.time() > expires_at:
            del self._feed_cache[key]
            return None
        return copy.deepcopy(data)

    async def set_feed_cache(
        self,
        feed_id: str,
        page: int,
        data: dict[str, Any],
        ttl_seconds: int,
        page_size: int = 15,
    ) -> None:
        key = f"{feed_id}:{page}:{page_size}"
        expires_at = time.time() + ttl_seconds
        self._feed_cache[key] = (expires_at, data)

    async def prune_expired_feed_cache(self) -> int:
        now = time.time()
        expired = [k for k, (expires_at, _) in self._feed_cache.items() if now > expires_at]
        for k in expired:
            del self._feed_cache[k]
        return len(expired)

    async def list_recent_artifacts(self, limit: int = 20) -> list[DigestArtifact]:
        if limit <= 0:
            return []
        items = list(self._artifacts_by_id.values())
        return list(reversed(items))[:limit]

    async def search_artifacts(self, query: str, limit: int = 10) -> list[DigestArtifact]:
        if limit <= 0 or not query or not query.strip():
            return []
        terms = re.findall(r"\w+", query.lower())
        if not terms:
            return []

        scored: list[tuple[float, int, DigestArtifact]] = []
        artifacts = list(self._artifacts_by_id.values())
        for idx, art in enumerate(artifacts):
            title_l = (art.title or "").lower()
            summary_l = (art.summary_markdown or "").lower()
            url_l = (art.source_url or "").lower()
            combined = f"{title_l}\n{summary_l}\n{url_l}"
            if not all(term in combined for term in terms):
                continue

            score = 0.0
            for term in terms:
                score += title_l.count(term) * 3.0
                score += summary_l.count(term) * 1.0
                score += url_l.count(term) * 0.5
            scored.append((score, idx, art))

        scored.sort(key=lambda entry: (entry[0], entry[1]), reverse=True)
        return [art for _, _, art in scored[:limit]]

    async def record_story_snapshots(
        self, feed_id: str, items: list[DigestFeedItem]
    ) -> int:
        if not items:
            return 0
        now_iso = datetime.now(timezone.utc).isoformat()
        for rank, item in enumerate(items, start=1):
            ext_id = str(item.external_id)
            snap = {
                "external_id": ext_id,
                "feed_provider": str(item.feed_provider or "hn"),
                "feed_id": feed_id,
                "rank": rank,
                "score": item.score,
                "descendants": item.descendants,
                "seen_at": now_iso,
                "title": item.title or "",
                "url": item.url or "",
            }
            self._snapshots.setdefault(ext_id, []).append(snap)
        return len(items)

    async def get_latest_snapshots(
        self, external_ids: list[str], *, feed_provider: str | None = None
    ) -> dict[str, dict[str, Any]]:
        if not external_ids:
            return {}
        result: dict[str, dict[str, Any]] = {}
        for ext_id in external_ids:
            key = str(ext_id)
            history = self._snapshots.get(key)
            if not history:
                continue
            filtered = (
                [s for s in history if s.get("feed_provider", "hn") == feed_provider]
                if feed_provider
                else history
            )
            if not filtered:
                continue
            # Tie-break on insertion order (mirrors SQLite's `id DESC`): coarse clocks,
            # e.g. on Windows, can give consecutive snapshots identical `seen_at`.
            _, latest = max(
                enumerate(filtered), key=lambda p: (str(p[1].get("seen_at") or ""), p[0])
            )
            result[key] = {
                "rank": latest["rank"],
                "score": latest["score"],
                "descendants": latest["descendants"],
                "seen_at": latest["seen_at"],
                "feed_id": latest["feed_id"],
                "feed_provider": latest.get("feed_provider", "hn"),
            }
        return result

    async def get_topic_timeline(
        self, topic: str, *, days: int = 30, limit: int = 50
    ) -> dict[str, Any]:
        clauses = parse_topic_clauses(topic)
        window_days = max(0, int(days))
        if not clauses or window_days <= 0 or limit <= 0:
            return build_topic_timeline(topic, window_days, max(0, int(limit)), [], [])

        now = datetime.now(timezone.utc)
        all_snapshots: list[dict[str, Any]] = []
        for history in self._snapshots.values():
            all_snapshots.extend(history)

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
            topic, window_days, limit, all_snapshots, artifacts, now=now
        )

    async def get_recent_interest_corpus(self, *, limit: int = 40) -> list[dict[str, str]]:
        if limit <= 0:
            return []
        recent = list(reversed(list(self._artifacts_by_id.values())))[:limit]
        return [
            {
                "title": art.title or "",
                "key_takeaway": str(art.summary_extra.get("key_takeaway") or ""),
                "source_url": art.source_url or "",
                "created_at": art.created_at.isoformat() if art.created_at else "",
            }
            for art in recent
        ]

    async def get_artifacts_by_external_ids(
        self, external_ids: list[str], *, feed_provider: str = "hn"
    ) -> dict[str, list[DigestArtifact]]:
        wanted = {str(e) for e in external_ids if e}
        if not wanted:
            return {}
        out: dict[str, list[DigestArtifact]] = {}
        for art in self._artifacts_by_id.values():
            if art.feed_provider == feed_provider and art.external_id in wanted:
                out.setdefault(art.external_id, []).append(art)
        return out

    async def prune_old_snapshots(self, *, max_age_days: int = 90) -> int:
        cutoff = datetime.now(timezone.utc) - timedelta(days=max(1, max_age_days))
        removed = 0
        for ext_id in list(self._snapshots.keys()):
            kept = []
            for snap in self._snapshots[ext_id]:
                dt = parse_iso_utc(snap.get("seen_at"))
                if dt is not None and dt < cutoff:
                    removed += 1
                else:
                    kept.append(snap)
            if kept:
                self._snapshots[ext_id] = kept
            else:
                del self._snapshots[ext_id]
        return removed

    async def save_artifact_embedding(
        self, artifact_id: str, embedding: list[float]
    ) -> None:
        if artifact_id and embedding:
            self._embeddings[str(artifact_id)] = [float(x) for x in embedding]

    async def search_artifacts_hybrid(
        self,
        query: str,
        *,
        query_embedding: list[float] | None = None,
        limit: int = 10,
    ) -> list[DigestArtifact]:
        lexical = await self.search_artifacts(query, limit=max(limit * 2, 10))
        if not query_embedding or not self._embeddings:
            return lexical[:limit]
        scored: list[tuple[float, DigestArtifact]] = []
        for art_id, vec in self._embeddings.items():
            art = self._artifacts_by_id.get(art_id)
            if art is None:
                continue
            sim = cosine_similarity(query_embedding, vec)
            if sim > 0.0:
                scored.append((sim, art))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        vec_hits = [art for _, art in scored[: max(limit * 2, 10)]]
        return rrf_fuse_artifacts(lexical, vec_hits, limit=limit)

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
        clean_ents = list(dict.fromkeys(e.strip().lower() for e in entities if e and e.strip()))
        if not clean_ents:
            return 0
        ts = seen_at or datetime.now(timezone.utc).isoformat()
        for ent in clean_ents:
            self._entity_mentions.append(
                {
                    "entity": ent,
                    "external_id": str(external_id),
                    "feed_provider": feed_provider,
                    "sentiment": sentiment,
                    "seen_at": ts,
                }
            )
        # Auto co-occurrence edges between distinct entities in the same story
        for a, b in combinations(sorted(clean_ents[:10]), 2):
            self._entity_edges.append(
                {
                    "src": a,
                    "relation": "co_occurs_with",
                    "dst": b,
                    "external_id": str(external_id),
                    "sentiment": sentiment,
                    "seen_at": ts,
                }
            )
        for src, rel, dst in relations or []:
            s, r, d = src.strip().lower(), rel.strip().lower(), dst.strip().lower()
            if s and r and d and s != d:
                self._entity_edges.append(
                    {
                        "src": s,
                        "relation": r,
                        "dst": d,
                        "external_id": str(external_id),
                        "sentiment": sentiment,
                        "seen_at": ts,
                    }
                )
        return len(clean_ents)

    async def get_entity_graph_pulse(
        self,
        *,
        entity: str | None = None,
        days: int = 30,
        limit: int = 15,
    ) -> dict[str, Any]:
        window_days = max(1, int(days))
        now = datetime.now(timezone.utc)
        cutoff = now - timedelta(days=window_days)
        recent_cutoff = now - timedelta(days=max(1, window_days // 4))

        mentions = [
            m
            for m in self._entity_mentions
            if (dt := parse_iso_utc(m.get("seen_at"))) is not None and dt >= cutoff
        ]
        edges = [
            e
            for e in self._entity_edges
            if (dt := parse_iso_utc(e.get("seen_at"))) is not None and dt >= cutoff
        ]

        counts: Counter[str] = Counter()
        recent_counts: Counter[str] = Counter()
        for m in mentions:
            ent = m["entity"]
            counts[ent] += 1
            dt = parse_iso_utc(m.get("seen_at"))
            if dt is not None and dt >= recent_cutoff:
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
        for e in edges:
            src, rel, dst = e["src"], e["relation"], e["dst"]
            if target and target not in (src, dst):
                continue
            rel_counter[(src, rel, dst)] += 1
            if rel == "co_occurs_with":
                pair = (src, dst)
                co_total[pair] += 1
                dt = parse_iso_utc(e.get("seen_at"))
                if dt is not None and dt >= recent_cutoff:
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
