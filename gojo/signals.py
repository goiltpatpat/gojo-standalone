"""
Six Eyes Signal Engine — Pure-Python, zero-dependency intelligence primitives:
- Gravity-normalized velocity, debate ratio, and deterministic signal badges
- URL canonicalization (tracking-parameter & fragment stripping)
- 64-bit deterministic SimHash & Hamming distance for near-duplicate detection
- Event-level story clustering (URL match, Jaccard overlap, SimHash proximity)
- Cross-source corroboration scoring & badge annotation across independent sensors
- Local Okapi BM25 focus-profile relevance ranking (zero LLM token cost)
- Adaptive focus profile derivation from local summary history
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit

from .types import DigestFeedItem

_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)
_PROFILE_TOKEN_RE = re.compile(
    r"[a-zA-Z0-9]+(?:[+#][a-zA-Z0-9+#]*)*|[^\W_]+",
    flags=re.UNICODE,
)

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "but",
        "by",
        "can",
        "do",
        "for",
        "from",
        "get",
        "has",
        "have",
        "hn",
        "how",
        "i",
        "in",
        "into",
        "is",
        "it",
        "its",
        "just",
        "more",
        "my",
        "new",
        "no",
        "not",
        "now",
        "of",
        "on",
        "one",
        "or",
        "our",
        "out",
        "over",
        "show",
        "ask",
        "tell",
        "so",
        "some",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "to",
        "up",
        "us",
        "use",
        "using",
        "was",
        "we",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "why",
        "will",
        "with",
        "you",
        "your",
    }
)

_PROFILE_STOPWORDS: frozenset[str] = _STOPWORDS | frozenset(
    {
        "about",
        "after",
        "all",
        "also",
        "announced",
        "announcement",
        "announcing",
        "any",
        "article",
        "author",
        "based",
        "because",
        "before",
        "being",
        "between",
        "blog",
        "both",
        "build",
        "building",
        "built",
        "com",
        "comment",
        "comments",
        "could",
        "did",
        "discussion",
        "does",
        "during",
        "each",
        "even",
        "every",
        "example",
        "first",
        "good",
        "great",
        "guide",
        "hacker",
        "had",
        "having",
        "here",
        "however",
        "http",
        "https",
        "instead",
        "introducing",
        "introduction",
        "io",
        "last",
        "launch",
        "launched",
        "like",
        "link",
        "make",
        "makes",
        "making",
        "many",
        "may",
        "might",
        "most",
        "much",
        "must",
        "need",
        "net",
        "news",
        "note",
        "only",
        "org",
        "other",
        "overview",
        "own",
        "page",
        "people",
        "post",
        "read",
        "really",
        "release",
        "released",
        "same",
        "says",
        "see",
        "should",
        "since",
        "site",
        "still",
        "story",
        "such",
        "summary",
        "take",
        "takeaway",
        "thing",
        "things",
        "think",
        "those",
        "thread",
        "through",
        "time",
        "too",
        "two",
        "under",
        "update",
        "used",
        "very",
        "via",
        "want",
        "way",
        "well",
        "while",
        "within",
        "without",
        "work",
        "working",
        "works",
        "would",
        "www",
        "year",
        "years",
        "system",
        "systems",
        "data",
        "code",
        "model",
        "models",
        "performance",
        "open",
        "source",
        "software",
        "server",
        "api",
        "memory",
        "users",
    }
)

_TRACKING_PARAMS: frozenset[str] = frozenset(
    {
        "ref",
        "ref_src",
        "ref_url",
        "fbclid",
        "gclid",
        "yclid",
        "mc_cid",
        "mc_eid",
        "igshid",
        "si",
        "mkt_tok",
        "_hsenc",
        "_hsmi",
        "spm",
    }
)


def _utc_now(now: datetime | None = None) -> datetime:
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        return now.replace(tzinfo=timezone.utc)
    return now.astimezone(timezone.utc)


def compute_story_signals(
    item: DigestFeedItem,
    now: datetime | None = None,
) -> dict[str, Any]:
    """
    Compute per-sensor calibrated gravity velocity, debate_ratio, and deterministic signal_badges.

    Formulas:
      - velocity = max(score - 1, 0) / ((age_hours + 2.0) ** 1.8)
      - debate_ratio = descendants / max(score, 1) (disabled for GitHub where descendants=forks)
    """
    ref_now = _utc_now(now)
    provider = (item.feed_provider or "hn").strip().lower()
    score = max(int(item.score or 0), 0)
    descendants = max(int(item.descendants or 0), 0)

    if item.time is not None:
        age_hours = max((ref_now.timestamp() - float(item.time)) / 3600.0, 0.0)
    elif item.created_at is not None:
        dt = (
            item.created_at.replace(tzinfo=timezone.utc)
            if item.created_at.tzinfo is None
            else item.created_at.astimezone(timezone.utc)
        )
        age_hours = max((ref_now.timestamp() - dt.timestamp()) / 3600.0, 0.0)
    else:
        age_hours = 0.0

    velocity = max(score - 1, 0) / ((age_hours + 2.0) ** 1.8)
    # GitHub Trending maps forks_count -> descendants, which is NOT discussion debate
    debate_ratio = 0.0 if provider == "github" else (descendants / max(score, 1))

    badges: list[str] = []
    if provider == "lobsters":
        # Lobste.rs has ~4-5x smaller voting scale than HN
        if velocity >= 3.5:
            badges.append("breakout")
        elif velocity >= 1.2:
            badges.append("rising")
        if descendants >= 8 and debate_ratio >= 0.75:
            badges.append("high-debate")
        if (
            age_hours >= 12.0
            and (score >= 25 or descendants >= 15)
            and "breakout" not in badges
            and "rising" not in badges
        ):
            badges.append("slow-burn")
    elif provider == "github":
        if velocity >= 25.0:
            badges.append("breakout")
        elif velocity >= 8.0:
            badges.append("rising")
        if (
            age_hours >= 24.0
            and score >= 500
            and "breakout" not in badges
            and "rising" not in badges
        ):
            badges.append("slow-burn")
    else:
        # Hacker News calibrated thresholds
        if velocity >= 15.0:
            badges.append("breakout")
        elif velocity >= 5.0:
            badges.append("rising")

        if descendants >= 20 and debate_ratio >= 0.75:
            badges.append("high-debate")

        if (
            age_hours >= 12.0
            and (score >= 100 or descendants >= 50)
            and "breakout" not in badges
            and "rising" not in badges
        ):
            badges.append("slow-burn")

    return {
        "velocity": round(velocity, 4),
        "debate_ratio": round(debate_ratio, 4),
        "age_hours": round(age_hours, 4),
        "signal_badges": badges,
    }


def enrich_items_with_signals(
    items: list[DigestFeedItem],
    now: datetime | None = None,
) -> list[DigestFeedItem]:
    """Return copies of feed items populated with velocity, debate_ratio, sensor_percentile, and signal_badges."""
    ref_now = _utc_now(now)
    raw_sigs = [compute_story_signals(item, now=ref_now) for item in items]

    # Compute within-sensor percentile rank (0.0..1.0) so HN, Lobste.rs, and GitHub are fairly comparable
    by_provider: dict[str, list[tuple[int, float]]] = {}
    for idx, (item, sig) in enumerate(zip(items, raw_sigs, strict=True)):
        prov = (item.feed_provider or "hn").strip().lower()
        by_provider.setdefault(prov, []).append((idx, float(sig["velocity"])))

    percentiles: dict[int, float] = {}
    for entries in by_provider.values():
        n = len(entries)
        if n == 1:
            percentiles[entries[0][0]] = 1.0
            continue
        sorted_entries = sorted(entries, key=lambda pair: (pair[1], -pair[0]))
        for rank_idx, (orig_idx, _) in enumerate(sorted_entries):
            percentiles[orig_idx] = round(rank_idx / max(n - 1, 1), 4)

    enriched: list[DigestFeedItem] = []
    for idx, (item, sig) in enumerate(zip(items, raw_sigs, strict=True)):
        enriched.append(
            item.model_copy(
                update={
                    "velocity": sig["velocity"],
                    "debate_ratio": sig["debate_ratio"],
                    "sensor_percentile": percentiles.get(idx, 0.5),
                    "signal_badges": sig["signal_badges"],
                }
            )
        )
    return enriched


def canonicalize_url(url: str) -> str:
    """
    Normalize a URL for deduplication:
    - lowercase scheme and host, strip www./m. prefixes
    - strip default ports (:80, :443) safely
    - normalize GitHub README subpaths and arXiv /pdf/ -> /abs/
    - strip tracking query params (utm_*, ref, fbclid, gclid, etc.)
    - sort remaining query params deterministically
    - strip fragments and trailing path slashes
    """
    raw = (url or "").strip()
    if not raw:
        return ""

    parts = urlsplit(raw)
    scheme = parts.scheme.lower()
    hostname = (parts.hostname or "").lower()
    if not scheme or not hostname:
        return raw.rstrip("/")

    if hostname.startswith("www.") and len(hostname) > 4:
        hostname = hostname[4:]
    elif hostname.startswith("m.") and len(hostname) > 2:
        hostname = hostname[2:]

    try:
        port = parts.port
    except ValueError:
        port = None

    if port is not None and not ((scheme == "http" and port == 80) or (scheme == "https" and port == 443)):
        netloc = f"{hostname}:{port}"
    else:
        netloc = hostname

    path = re.sub(r"/+", "/", parts.path or "").rstrip("/")

    # Normalize GitHub repo README/tree links to repo root for cross-sensor corroboration
    if hostname == "github.com":
        gh_match = re.match(r"^/([^/]+/[^/]+)(?:/(?:blob|tree)/[^/]+(?:/readme(?:\.md)?)?)?$", path, flags=re.I)
        if gh_match:
            path = f"/{gh_match.group(1)}"
    # Normalize arXiv /pdf/<id>.pdf to /abs/<id>
    elif hostname == "arxiv.org":
        arxiv_match = re.match(r"^/pdf/([^/]+?)(?:\.pdf)?$", path, flags=re.I)
        if arxiv_match:
            path = f"/abs/{arxiv_match.group(1)}"

    kept_params: list[tuple[str, str]] = []
    if parts.query:
        for k, v in parse_qsl(parts.query, keep_blank_values=False):
            kl = k.lower()
            if kl.startswith("utm_") or kl in _TRACKING_PARAMS:
                continue
            kept_params.append((k, v))
        kept_params.sort(key=lambda kv: (kv[0].lower(), kv[0], kv[1]))

    query = urlencode(kept_params, doseq=True)
    return urlunsplit((scheme, netloc, path, query, ""))


def _tokenize(text: str, *, drop_stopwords: bool = False) -> list[str]:
    tokens = [m.group(0).lower() for m in _PROFILE_TOKEN_RE.finditer(text or "")]
    if drop_stopwords:
        return [t for t in tokens if len(t) >= 2 and t not in _STOPWORDS]
    return tokens


def simhash64(text: str) -> int:
    """
    Compute a deterministic 64-bit Charikar SimHash fingerprint for near-duplicate detection.
    Combines normalized word unigrams and 4-char sliding shingles with BLAKE2b-64 so short
    headlines remain stable under minor insertions or rewordings across processes.
    """
    tokens = _tokenize(text, drop_stopwords=False)
    if not tokens:
        return 0

    features: Counter[str] = Counter()
    for tok in tokens:
        features[f"w:{tok}"] += 3

    joined = " ".join(tokens)
    if len(joined) >= 4:
        for i in range(len(joined) - 3):
            features[f"c:{joined[i : i + 4]}"] += 1

    vector = [0] * 64
    for feat, weight in features.items():
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            if (h >> bit) & 1:
                vector[bit] += weight
            else:
                vector[bit] -= weight

    fingerprint = 0
    for bit in range(64):
        if vector[bit] > 0:
            fingerprint |= 1 << bit
    return fingerprint


def hamming_distance(a: int, b: int) -> int:
    """Compute the 64-bit Hamming distance between two SimHash integers."""
    mask = (1 << 64) - 1
    return ((a ^ b) & mask).bit_count()


def _jaccard_similarity(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def cluster_related_stories(
    items: list[DigestFeedItem],
    max_hamming: int = 12,
    jaccard_threshold: float = 0.45,
) -> list[list[DigestFeedItem]]:
    """
    Group duplicate or related stories covering the same event while preserving rank order.

    Matching criteria (any triggers cluster merge):
      1. Canonical URL equality (when both items have non-empty URLs)
      2. Significant title-token Jaccard overlap >= jaccard_threshold (>= 2 significant tokens each)
      3. SimHash Hamming distance <= max_hamming on significant title tokens (>= 3 tokens each)
    """
    if not items:
        return []

    clusters: list[list[DigestFeedItem]] = []
    cluster_meta: list[list[tuple[str, set[str], int, int]]] = []

    for item in items:
        canon_url = canonicalize_url(item.url or "")
        sig_tokens = _tokenize(item.title or "", drop_stopwords=True)
        token_set = set(sig_tokens)
        sig_hash = simhash64(" ".join(sig_tokens)) if sig_tokens else 0
        sig_len = len(sig_tokens)

        matched_idx: int | None = None
        for idx, members_meta in enumerate(cluster_meta):
            for m_url, m_tokens, m_hash, m_len in members_meta:
                if canon_url and m_url and canon_url == m_url:
                    matched_idx = idx
                    break
                if len(token_set) >= 2 and len(m_tokens) >= 2:
                    if _jaccard_similarity(token_set, m_tokens) >= jaccard_threshold:
                        matched_idx = idx
                        break
                if sig_len >= 3 and m_len >= 3:
                    if hamming_distance(sig_hash, m_hash) <= max_hamming:
                        matched_idx = idx
                        break
            if matched_idx is not None:
                break

        meta_entry = (canon_url, token_set, sig_hash, sig_len)
        if matched_idx is not None:
            clusters[matched_idx].append(item)
            cluster_meta[matched_idx].append(meta_entry)
        else:
            clusters.append([item])
            cluster_meta.append([meta_entry])

    return clusters


def _extract_item_doc_tokens(item: DigestFeedItem) -> list[str]:
    """Build weighted token list from title (2x), URL host/path, and body text."""
    title_tokens = _tokenize(item.title or "", drop_stopwords=False)
    url_tokens: list[str] = []
    if item.url:
        parts = urlsplit(item.url)
        host = (parts.hostname or "").lower().removeprefix("www.")
        url_tokens = _tokenize(f"{host} {parts.path}", drop_stopwords=False)
    text_tokens = _tokenize(item.text or "", drop_stopwords=False)
    # Weight title tokens twice so headline relevance dominates noisy URLs/bodies
    return title_tokens + title_tokens + url_tokens + text_tokens


def rank_items_by_focus(
    items: list[DigestFeedItem],
    focus_query: str,
) -> list[tuple[DigestFeedItem, float]]:
    """
    Pure-Python Okapi BM25 local relevance ranker (zero LLM token cost).
    Supports comma- or space-separated focus terms and preserves input order on ties.
    """
    if not items:
        return []

    raw_query = (focus_query or "").strip()
    if not raw_query:
        return [(item, 0.0) for item in items]

    # Support comma-separated phrases as well as whitespace-separated terms
    phrases = [p.strip().lower() for p in raw_query.split(",") if p.strip()]
    query_terms: list[str] = []
    for phrase in phrases:
        for tok in _tokenize(phrase, drop_stopwords=False):
            if tok not in _STOPWORDS:
                query_terms.append(tok)

    # Deduplicate while preserving order; fallback to raw tokens if all were stopwords
    if not query_terms:
        query_terms = _tokenize(raw_query, drop_stopwords=False)
    unique_terms = list(dict.fromkeys(query_terms))
    if not unique_terms:
        return [(item, 0.0) for item in items]

    term_weights = {term: 1.0 for term in unique_terms}
    return _score_bm25_weighted(items, term_weights, phrases=phrases)


def _score_bm25_weighted(
    items: list[DigestFeedItem],
    term_weights: dict[str, float],
    *,
    phrases: list[str] | None = None,
) -> list[tuple[DigestFeedItem, float]]:
    """Core weighted Okapi BM25+ scorer shared by rank_items_by_focus & weighted profiles."""
    if not items or not term_weights:
        return [(item, 0.0) for item in items]

    docs = [_extract_item_doc_tokens(item) for item in items]
    n_docs = len(docs)
    avgdl = sum(len(d) for d in docs) / max(n_docs, 1)
    if avgdl <= 0.0:
        return [(item, 0.0) for item in items]

    doc_counters = [Counter(d) for d in docs]
    unique_terms = list(term_weights.keys())
    df: dict[str, int] = {
        term: sum(1 for c in doc_counters if c.get(term, 0) > 0)
        for term in unique_terms
    }

    k1 = 1.5
    b = 0.75
    scored: list[tuple[int, DigestFeedItem, float]] = []

    for idx, (item, tokens, counter) in enumerate(zip(items, docs, doc_counters, strict=True)):
        dl = len(tokens)
        score = 0.0
        for term in unique_terms:
            tf = counter.get(term, 0)
            if tf <= 0:
                continue
            idf = math.log(1.0 + (n_docs - df[term] + 0.5) / (df[term] + 0.5))
            denom = tf + k1 * (1.0 - b + b * (dl / avgdl))
            score += term_weights[term] * idf * (tf * (k1 + 1.0)) / denom

        if phrases:
            title_lower = (item.title or "").lower()
            for phrase in phrases:
                if " " in phrase and phrase in title_lower:
                    score += 0.5

        scored.append((idx, item, round(score, 6)))

    scored.sort(key=lambda row: (-row[2], row[0]))
    return [(item, score) for _, item, score in scored]


def rank_items_by_weighted_focus(
    items: list[DigestFeedItem],
    profile: list[tuple[str, float]],
    *,
    max_terms: int = 16,
) -> list[tuple[DigestFeedItem, float]]:
    """Rank items using normalized TF-IDF profile weights (preserves term importance)."""
    if not items or not profile:
        return [(item, 0.0) for item in items]
    sliced = [(str(t).strip().lower(), float(w)) for t, w in profile[:max_terms] if t and w > 0]
    if not sliced:
        return [(item, 0.0) for item in items]
    max_w = max(w for _, w in sliced) or 1.0
    term_weights = {t: round(w / max_w, 4) for t, w in sliced}
    return _score_bm25_weighted(items, term_weights)


def _tokenize_profile(text: str) -> list[str]:
    """Tokenize text for adaptive focus profiling while preserving short tech tokens."""
    tokens = [m.group(0).lower() for m in _PROFILE_TOKEN_RE.finditer(text or "")]
    return [
        tok
        for tok in tokens
        if len(tok) >= 2 and any(ch.isalpha() for ch in tok) and tok not in _PROFILE_STOPWORDS
    ]


def build_adaptive_focus_profile(
    corpus: list[dict[str, str]],
    *,
    top_terms: int = 20,
    decay: float = 0.92,
    half_life_days: float = 14.0,
    now: datetime | None = None,
) -> list[tuple[str, float]]:
    """
    Build a weighted adaptive focus profile from newest-first local summary history.

    Uses true exponential time decay (`0.5 ** (age_days / half_life_days)`) whenever
    `created_at` is present, falling back to smooth index decay (`decay ** idx`).
    """
    if not corpus or top_terms <= 0:
        return []

    eff_decay = max(0.0, float(decay))
    eff_half_life = max(1.0, float(half_life_days))
    ref_now = _utc_now(now)
    n_docs = len(corpus)
    weighted_tf: dict[str, float] = {}
    doc_freq: Counter[str] = Counter()

    for idx, entry in enumerate(corpus):
        if not isinstance(entry, dict):
            continue
        recency = eff_decay**idx
        raw_created = str(entry.get("created_at") or "").strip()
        if raw_created:
            try:
                dt = datetime.fromisoformat(raw_created.replace("Z", "+00:00"))
                if dt.tzinfo is None:
                    dt = dt.replace(tzinfo=timezone.utc)
                else:
                    dt = dt.astimezone(timezone.utc)
                age_days = max(0.0, (ref_now - dt).total_seconds() / 86400.0)
                recency = 0.5 ** (age_days / eff_half_life)
            except ValueError:
                pass
        title_tokens = _tokenize_profile(str(entry.get("title") or ""))
        takeaway_tokens = _tokenize_profile(str(entry.get("key_takeaway") or ""))
        if not title_tokens and not takeaway_tokens:
            continue

        seen_in_doc: set[str] = set()
        for tok in title_tokens:
            weighted_tf[tok] = weighted_tf.get(tok, 0.0) + 2.0 * recency
            seen_in_doc.add(tok)
        for tok in takeaway_tokens:
            weighted_tf[tok] = weighted_tf.get(tok, 0.0) + 1.0 * recency
            seen_in_doc.add(tok)

        for tok in seen_in_doc:
            doc_freq[tok] += 1

    if not weighted_tf:
        return []

    scored: list[tuple[str, float]] = []
    for term, tf_weight in weighted_tf.items():
        idf = 1.0 + math.log((n_docs + 1.0) / (doc_freq[term] + 1.0))
        scored.append((term, round(tf_weight * idf, 6)))

    scored.sort(key=lambda pair: (-pair[1], pair[0]))
    return scored[:top_terms]


def profile_to_focus_query(
    profile: list[tuple[str, float]],
    *,
    max_terms: int = 12,
) -> str:
    """
    Join top ``max_terms`` terms from an adaptive focus profile into a space-separated
    query string compatible with ``rank_items_by_focus()``.
    """
    if not profile or max_terms <= 0:
        return ""

    terms: list[str] = []
    seen: set[str] = set()
    for term, _weight in profile:
        cleaned = str(term or "").strip()
        if not cleaned or cleaned in seen:
            continue
        seen.add(cleaned)
        terms.append(cleaned)
        if len(terms) >= max_terms:
            break
    return " ".join(terms)


def annotate_cross_source_clusters(
    clusters: list[list[DigestFeedItem]],
) -> list[dict[str, Any]]:
    """
    Annotate story clusters with cross-source corroboration metadata and badges.

    Computes distinct ``feed_provider`` sources per cluster, marks ``is_corroborated``
    when 2+ independent sources are present (e.g. ``hn``, ``lobsters``, ``github``),
    appends ``"corroborated"`` to each item's ``signal_badges`` on shallow copies
    without mutating inputs, and sorts corroborated multi-sensor clusters first,
    followed by highest ``max_velocity`` and ``cluster_size``.
    """
    if not clusters:
        return []

    annotated: list[tuple[int, dict[str, Any]]] = []
    for idx, cluster in enumerate(clusters):
        if not cluster:
            continue

        sources = sorted({it.feed_provider for it in cluster if it.feed_provider})
        is_corroborated = len(sources) >= 2

        updated_items: list[DigestFeedItem] = []
        for it in cluster:
            badges = list(it.signal_badges or [])
            if is_corroborated and "corroborated" not in badges:
                badges.append("corroborated")
            updated_items.append(it.model_copy(update={"signal_badges": badges}))

        velocities = [float(it.velocity) for it in updated_items if it.velocity is not None]
        max_velocity = round(max(velocities), 4) if velocities else 0.0

        summary: dict[str, Any] = {
            "primary": updated_items[0],
            "items": updated_items,
            "sources": sources,
            "corroboration_count": len(sources),
            "is_corroborated": is_corroborated,
            "cluster_size": len(updated_items),
            "max_velocity": max_velocity,
        }
        annotated.append((idx, summary))

    annotated.sort(
        key=lambda row: (
            0 if row[1]["is_corroborated"] else 1,
            -row[1]["corroboration_count"] if row[1]["is_corroborated"] else 0,
            -row[1]["max_velocity"],
            -row[1]["cluster_size"],
            row[0],
        )
    )
    return [summary for _, summary in annotated]


# ---------------------------------------------------------------------------
# Six Eyes v3.0 Super-Intelligence Primitives:
# 1. Zero-Token Tech Entity & Alias Recognizer (feeds Entity TKG)
# 2. Bayesian Surprise & Novelty Engine (KL Divergence + Anti-Echo-Chamber)
# 3. Reciprocal Rank Fusion (RRF) for Multi-Sensor Radar
# ---------------------------------------------------------------------------

_CVE_RE = re.compile(r"\bCVE-\d{4}-\d{4,7}\b", flags=re.I)

_ENTITY_ALIASES: dict[str, str] = {
    "k8s": "kubernetes",
    "pg": "postgresql",
    "postgres": "postgresql",
    "js": "javascript",
    "ts": "typescript",
    "py": "python",
    "cpp": "c++",
    "golang": "go",
    "wasm": "webassembly",
    "genai": "llm",
    "llms": "llm",
    "chatgpt": "openai",
    "claude": "anthropic",
    "llama": "meta-llama",
    "react.js": "react",
    "reactjs": "react",
    "next.js": "nextjs",
    "node.js": "nodejs",
    "sqlite3": "sqlite",
}

_CANONICAL_TECH_ENTITIES: frozenset[str] = frozenset(
    {
        "rust",
        "python",
        "go",
        "zig",
        "c++",
        "c#",
        "typescript",
        "javascript",
        "elixir",
        "ocaml",
        "haskell",
        "swift",
        "kotlin",
        "linux",
        "kernel",
        "ebpf",
        "systemd",
        "nixos",
        "freebsd",
        "macos",
        "android",
        "ios",
        "sqlite",
        "postgresql",
        "duckdb",
        "redis",
        "clickhouse",
        "kafka",
        "mysql",
        "mongodb",
        "docker",
        "kubernetes",
        "terraform",
        "cloudflare",
        "aws",
        "gcp",
        "azure",
        "vercel",
        "nginx",
        "envoy",
        "webassembly",
        "webgpu",
        "webgl",
        "react",
        "nextjs",
        "nodejs",
        "deno",
        "bun",
        "vite",
        "svelte",
        "llm",
        "mcp",
        "ollama",
        "vllm",
        "pytorch",
        "jax",
        "cuda",
        "triton",
        "onnx",
        "gguf",
        "openai",
        "anthropic",
        "gemini",
        "deepseek",
        "qwen",
        "meta-llama",
        "mistral",
        "huggingface",
        "langchain",
        "rag",
        "agents",
        "gpu",
        "tpu",
        "npu",
        "risc-v",
        "arm64",
        "simd",
        "fpga",
        "quantum",
        "cryptography",
        "tls",
        "oauth",
        "passkeys",
        "zero-trust",
        "git",
        "llvm",
        "gcc",
        "clang",
        "neovim",
        "vim",
        "emacs",
        "vscode",
        "tailscale",
        "wireguard",
        "quic",
        "http3",
        "grpc",
        "graphql",
    }
)


def extract_tech_entities(text: str, *, max_entities: int = 12) -> list[str]:
    """
    Zero-token deterministic extractor for canonical technology entities and CVEs.
    Normalizes common aliases (k8s -> kubernetes, pg -> postgresql, cpp -> c++).
    """
    if not text or not text.strip():
        return []
    found: list[str] = []
    seen: set[str] = set()

    for m in _CVE_RE.finditer(text):
        cve = m.group(0).upper()
        if cve not in seen:
            seen.add(cve)
            found.append(cve)

    for tok in _tokenize(text, drop_stopwords=False):
        canonical = _ENTITY_ALIASES.get(tok, tok)
        if canonical in _CANONICAL_TECH_ENTITIES and canonical not in seen:
            seen.add(canonical)
            found.append(canonical)
            if len(found) >= max_entities:
                break
    return found[:max_entities]


class BayesianInterestModel:
    """
    Zero-token Dirichlet/Beta streaming interest model that computes KL-Divergence
    Bayesian Surprise to reward genuinely worldview-expanding stories over echo-chamber noise.
    """

    def __init__(self, prior_strength: float = 1.0) -> None:
        self.prior_strength = max(0.1, float(prior_strength))
        self.counts: dict[str, float] = {}

    @classmethod
    def from_profile(cls, profile: list[tuple[str, float]]) -> BayesianInterestModel:
        model = cls(prior_strength=1.0)
        for term, weight in profile:
            t = str(term or "").strip().lower()
            if t and weight > 0:
                model.counts[t] = model.counts.get(t, 0.0) + float(weight)
        return model

    def compute_surprise(self, tokens: list[str]) -> float:
        """
        Compute KL Divergence D_KL(Posterior || Prior) if the user were to read an item
        with `tokens`. High surprise = rare/emerging combination that shifts belief state.
        """
        if not tokens:
            return 0.0
        item_tf = Counter(t for t in tokens if len(t) >= 2 and t not in _PROFILE_STOPWORDS)
        if not item_tf:
            return 0.0

        vocab = set(self.counts.keys()) | set(item_tf.keys())
        bg_prior = max(10.0, sum(self.counts.values()) * 0.5)
        prior_total = bg_prior + sum(self.counts.get(t, 0.0) + self.prior_strength for t in vocab)
        post_total = prior_total + sum(item_tf.values())
        if prior_total <= 0.0 or post_total <= 0.0:
            return 0.0

        kl = (bg_prior / post_total) * math.log((bg_prior / post_total) / (bg_prior / prior_total))
        for t in vocab:
            p_prior = (self.counts.get(t, 0.0) + self.prior_strength) / prior_total
            p_post = (self.counts.get(t, 0.0) + self.prior_strength + item_tf.get(t, 0.0)) / post_total
            if p_post > 0.0 and p_prior > 0.0:
                kl += p_post * math.log(p_post / p_prior)
        # Scale smoothly into [0, 1] using 1 - exp(-kl * 4)
        return round(min(1.0, max(0.0, 1.0 - math.exp(-max(0.0, kl) * 4.0))), 4)


def enrich_items_with_surprise_and_novelty(
    items: list[DigestFeedItem],
    *,
    profile: list[tuple[str, float]] | None = None,
    recent_titles: list[str] | None = None,
) -> list[DigestFeedItem]:
    """
    Annotate items with `surprise_score` (Bayesian KL-divergence) and `novelty_score`
    (distance from recently seen titles in `recent_titles` or earlier items in the batch).
    """
    if not items:
        return []

    bayes = BayesianInterestModel.from_profile(profile or [])
    seen_hashes: list[int] = [
        simhash64(" ".join(_tokenize(t, drop_stopwords=True)))
        for t in (recent_titles or [])
        if t and t.strip()
    ]
    seen_hashes = [h for h in seen_hashes if h != 0]

    enriched: list[DigestFeedItem] = []
    for item in items:
        title_tokens = _tokenize(item.title or "", drop_stopwords=True)
        surprise = bayes.compute_surprise(title_tokens)

        item_hash = simhash64(" ".join(title_tokens)) if title_tokens else 0
        if item_hash == 0 or not seen_hashes:
            novelty = 1.0
        else:
            min_dist = min(hamming_distance(item_hash, h) for h in seen_hashes)
            # Distance >= 24 bits out of 64 -> completely novel (1.0); 0 bits -> duplicate (0.0)
            novelty = round(min(1.0, max(0.0, min_dist / 24.0)), 4)

        if item_hash != 0:
            seen_hashes.append(item_hash)

        enriched.append(
            item.model_copy(
                update={
                    "surprise_score": surprise,
                    "novelty_score": novelty,
                }
            )
        )
    return enriched


def fuse_radar_rankings(
    items: list[DigestFeedItem],
    *,
    focus_scores: dict[str, float] | None = None,
    rrf_k: int = 60,
    signal_weight: float = 1.2,
    focus_weight: float = 1.4,
    corroboration_weight: float = 1.0,
    novelty_weight: float = 0.5,
) -> list[DigestFeedItem]:
    """
    Multi-objective Reciprocal Rank Fusion (RRF) for Six Eyes Radar.
    Combines:
      1. Within-sensor normalized signal (sensor_percentile + velocity)
      2. Focus / Adaptive profile relevance (BM25 score, when provided)
      3. Cross-source corroboration badge boost
      4. Bayesian Surprise * Novelty anti-echo-chamber boost
    Prevents 1-point noise from beating high-signal corroborated breakouts under --focus.
    """
    if not items:
        return []

    def _key(it: DigestFeedItem) -> str:
        return f"{it.feed_provider}:{it.external_id}"

    # 1. Signal rank (fair across sensors via sensor_percentile, tie-break by velocity & score)
    signal_order = sorted(
        items,
        key=lambda it: (
            float(it.sensor_percentile) if it.sensor_percentile is not None else 0.5,
            float(it.velocity or 0.0),
            int(it.score or 0),
        ),
        reverse=True,
    )
    signal_ranks = {_key(it): idx for idx, it in enumerate(signal_order, start=1)}

    # 2. Focus rank (only items with focus_score > 0 receive focus RRF boost)
    focus_ranks: dict[str, int] = {}
    if focus_scores:
        matched_focus = [it for it in items if float(focus_scores.get(_key(it), 0.0)) > 0.0]
        matched_focus.sort(
            key=lambda it: (
                float(focus_scores.get(_key(it), 0.0)),
                float(it.sensor_percentile or 0.5),
            ),
            reverse=True,
        )
        focus_ranks = {_key(it): idx for idx, it in enumerate(matched_focus, start=1)}

    # 3. Novelty * Surprise rank
    nov_order = sorted(
        items,
        key=lambda it: (
            float(it.novelty_score if it.novelty_score is not None else 1.0)
            * (0.5 + 0.5 * float(it.surprise_score or 0.0)),
            float(it.sensor_percentile or 0.5),
        ),
        reverse=True,
    )
    nov_ranks = {_key(it): idx for idx, it in enumerate(nov_order, start=1)}

    scored: list[tuple[float, int, DigestFeedItem]] = []
    for idx, it in enumerate(items):
        k = _key(it)
        rrf = signal_weight / (rrf_k + signal_ranks[k])
        if k in focus_ranks:
            rrf += focus_weight / (rrf_k + focus_ranks[k])
        if "corroborated" in (it.signal_badges or []):
            rrf += corroboration_weight / (rrf_k + 1)
        rrf += novelty_weight / (rrf_k + nov_ranks[k])
        scored.append((rrf, idx, it))

    scored.sort(key=lambda row: (-row[0], row[1]))
    return [it for _, _, it in scored]
