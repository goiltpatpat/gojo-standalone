"""
Comprehensive behavioral test suite for Gojo Standalone Six Eyes v3.0 hardening
and super-intelligence upgrades:
- Pinned-IP SSRF anti-rebinding & provider external_id path-traversal guards
- Algolia truncation fix & race-free AutoLLMProvider CompletionResult / circuit breaker
- Per-sensor signal calibration, RRF fusion, weighted time-decay Adaptive Focus
- Bayesian Surprise & Novelty engine + zero-token Entity NER
- SQLite & Memory Hybrid RRF search + Entity Temporal Knowledge Graph
- Word-boundary Topic Pulse & history-gated 'rising'
- Epistemic Consensus/Contrarian split & deterministic Anti-Slop Linter
- Multi-sensor summarize (Lobste.rs + GitHub), JSON-safe max_chars, Gemini schema cleanup, CLI parity
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import AsyncMock

import httpx
import pytest

from gojo.agent_tools import (
    GojoAgentToolkit,
    _apply_max_chars_json,
)
from gojo.cli import build_parser
from gojo.interpretation import (
    extract_summary_extra_from_markdown,
    lint_digest_markdown,
)
from gojo.providers.algolia import HackerNewsAlgoliaProvider
from gojo.providers.github_trending import GitHubTrendingFeedSource
from gojo.providers.hn import HackerNewsFeedSource
from gojo.providers.llm import (
    AutoLLMProvider,
    CompletionResult,
    LLMProvider,
    _model_compatible_with_provider,
    _should_trip_cooldown,
)
from gojo.providers.lobsters import LobstersFeedSource
from gojo.service import GojoHNService, _build_pinned_request
from gojo.signals import (
    BayesianInterestModel,
    build_adaptive_focus_profile,
    canonicalize_url,
    compute_story_signals,
    enrich_items_with_signals,
    enrich_items_with_surprise_and_novelty,
    extract_tech_entities,
    fuse_radar_rankings,
    rank_items_by_focus,
    rank_items_by_weighted_focus,
)
from gojo.ssrf import is_public_http_url_for_fetch
from gojo.storage.base import build_topic_timeline, matches_topic_clauses, parse_topic_clauses
from gojo.storage.memory import MemoryStorage
from gojo.storage.sqlite import SQLiteStorage
from gojo.types import DigestArtifact, DigestFeedItem

# ---------------------------------------------------------------------------
# 1. Security: Pinned-IP SSRF & Path Traversal Guards
# ---------------------------------------------------------------------------


def test_build_pinned_request_ipv4_and_ipv6() -> None:
    url4, hdrs4, ext4 = _build_pinned_request("https://example.com/article?a=1", "93.184.216.34")
    assert url4 == "https://93.184.216.34/article?a=1"
    assert hdrs4 == {"Host": "example.com"}
    assert ext4 == {"sni_hostname": b"example.com"}

    url6, hdrs6, ext6 = _build_pinned_request("https://example.com:8443/path", "2606:2800:220:1:248:1893:25c8:1946")
    assert url6 == "https://[2606:2800:220:1:248:1893:25c8:1946]:8443/path"
    assert hdrs6 == {"Host": "example.com:8443"}
    assert ext6 == {"sni_hostname": b"example.com"}


def test_ssrf_rejects_empty_userinfo() -> None:
    assert is_public_http_url_for_fetch("https://@example.com/path") is False
    assert is_public_http_url_for_fetch("https://example.com/path") is True


@pytest.mark.asyncio
async def test_providers_reject_path_traversal_external_ids() -> None:
    hn = HackerNewsFeedSource()
    lob = LobstersFeedSource()
    gh = GitHubTrendingFeedSource()
    alg = HackerNewsAlgoliaProvider()

    with pytest.raises(ValueError):
        await hn.get_item(external_id="../user")
    with pytest.raises(ValueError):
        await lob.get_item(external_id="../admin")
    with pytest.raises(ValueError):
        await gh.get_item(external_id="../user")
    with pytest.raises(ValueError):
        await gh.get_item(external_id="owner/../secret")
    assert await alg.get_item("../bad") is None


# ---------------------------------------------------------------------------
# 2. Algolia Truncation & LLM Failover Correctness
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_algolia_truncates_oversized_top_comment_instead_of_empty() -> None:
    provider = HackerNewsAlgoliaProvider()
    long_comment = "A" * 550
    provider.get_item = AsyncMock(
        return_value={
            "id": 1,
            "children": [{"id": 2, "author": "alice", "text": long_comment, "points": 50, "children": []}],
        }
    )
    ctx = await provider.fetch_discussion_context("1", max_chars=250)
    assert ctx != ""
    assert "@alice" in ctx
    assert len(ctx) <= 260


def test_llm_model_compatibility_and_cooldown_policy() -> None:
    assert _model_compatible_with_provider("gpt-4o", "gemini") is False
    assert _model_compatible_with_provider("gemini-2.5-flash", "openai") is False
    assert _model_compatible_with_provider("gemini-2.5-flash", "gemini") is True

    req = httpx.Request("POST", "https://api.example.com/v1/chat")
    err_400 = httpx.HTTPStatusError("bad request", request=req, response=httpx.Response(400, request=req))
    err_429 = httpx.HTTPStatusError("rate limited", request=req, response=httpx.Response(429, request=req))
    assert _should_trip_cooldown(err_400) is False
    assert _should_trip_cooldown(err_429) is True


@pytest.mark.asyncio
async def test_auto_llm_complete_with_meta_returns_exact_model() -> None:
    class DummyProvider(LLMProvider):
        default_model = "gemini-2.5-flash"

        @property
        def provider_name(self) -> str:
            return "gemini"

        async def complete(self, *, system_prompt, user_message, model=None, max_tokens=4096) -> str:
            self.last_used_model = model or self.default_model
            return f"ok:{self.last_used_model}"

    auto = AutoLLMProvider(providers=[DummyProvider()])
    # Forwarding gpt-4o to gemini should fall back to gemini's default model instead of poisoning it
    res = await auto.complete_with_meta(
        system_prompt="sys", user_message="usr", model="gpt-4o"
    )
    assert isinstance(res, CompletionResult)
    assert res.provider == "gemini"
    assert res.model == "gemini-2.5-flash"
    assert res.text == "ok:gemini-2.5-flash"


# ---------------------------------------------------------------------------
# 3. Six Eyes v3.0 Signals: Per-Sensor Calibration, RRF, Bayesian Surprise, NER
# ---------------------------------------------------------------------------


def test_per_sensor_signal_calibration_and_percentile() -> None:
    now = datetime.now(timezone.utc)
    two_h_ago = int((now - timedelta(hours=2)).timestamp())

    gh_repo = DigestFeedItem(
        feed_provider="github",
        external_id="org/repo",
        title="org/repo: fast db",
        score=500,
        descendants=450,  # forks, NOT comments!
        time=two_h_ago,
    )
    lob_story = DigestFeedItem(
        feed_provider="lobsters",
        external_id="abc123",
        title="Kernel Memory Allocator",
        score=50,
        descendants=40,
        time=two_h_ago,
    )
    gh_sig = compute_story_signals(gh_repo, now=now)
    assert gh_sig["debate_ratio"] == 0.0
    assert "high-debate" not in gh_sig["signal_badges"]

    lob_sig = compute_story_signals(lob_story, now=now)
    assert "breakout" in lob_sig["signal_badges"]
    assert "high-debate" in lob_sig["signal_badges"]

    enriched = enrich_items_with_signals([gh_repo, lob_story], now=now)
    assert all(it.sensor_percentile == 1.0 for it in enriched)


def test_canonicalize_url_normalizes_www_github_and_arxiv() -> None:
    assert canonicalize_url("https://www.example.com/post?utm_source=hn") == "https://example.com/post"
    assert (
        canonicalize_url("https://github.com/org/repo/blob/main/README.md")
        == canonicalize_url("https://github.com/org/repo")
    )
    assert (
        canonicalize_url("https://arxiv.org/pdf/2501.12345.pdf")
        == canonicalize_url("https://arxiv.org/abs/2501.12345")
    )


def test_bm25_preserves_cpp_and_strips_single_phrase_stopwords() -> None:
    items = [
        DigestFeedItem(external_id="1", title="Modern C++ Memory Safety"),
        DigestFeedItem(external_id="2", title="C programming in the kernel"),
    ]
    ranked = rank_items_by_focus(items, "c++")
    assert ranked[0][0].external_id == "1"
    assert ranked[0][1] > ranked[1][1]

    # Single-phrase stopword leak fixed: "in the" should not score unrelated stories
    ranked_sw = rank_items_by_focus(items, "rust in the kernel")
    assert ranked_sw[0][0].external_id == "2"


def test_adaptive_focus_true_time_decay_and_weighted_bm25() -> None:
    now = datetime.now(timezone.utc)
    corpus = [
        {"title": "SQLite WAL Internals", "key_takeaway": "sqlite", "created_at": (now - timedelta(days=1)).isoformat()},
        {"title": "Kubernetes Pod Autoscaling", "key_takeaway": "kubernetes", "created_at": (now - timedelta(days=60)).isoformat()},
    ]
    profile = build_adaptive_focus_profile(corpus, now=now)
    weights = dict(profile)
    assert weights["sqlite"] > weights["kubernetes"]

    items = [
        DigestFeedItem(external_id="k1", title="Kubernetes Ingress Update"),
        DigestFeedItem(external_id="s1", title="SQLite Query Optimizer"),
    ]
    ranked = rank_items_by_weighted_focus(items, profile)
    assert ranked[0][0].external_id == "s1"


def test_bayesian_surprise_novelty_and_rrf_fusion() -> None:
    profile = [("llm", 10.0), ("openai", 8.0)]
    bayes = BayesianInterestModel.from_profile(profile)
    surprise_echo = bayes.compute_surprise(["llm", "openai"])
    surprise_novel = bayes.compute_surprise(["ebpf", "kernel", "verifiers"])
    assert surprise_novel > surprise_echo

    items = [
        DigestFeedItem(
            external_id="high",
            title="Rust Kernel eBPF Breakthrough",
            score=900,
            velocity=80.0,
            sensor_percentile=1.0,
            signal_badges=["breakout", "corroborated"],
        ),
        DigestFeedItem(
            external_id="low",
            title="Rust tiny typo fix",
            score=1,
            velocity=0.1,
            sensor_percentile=0.0,
            signal_badges=[],
        ),
    ]
    enriched = enrich_items_with_surprise_and_novelty(items, profile=profile)
    focus_scores = {"hn:high": 1.5, "hn:low": 1.6}
    fused = fuse_radar_rankings(enriched, focus_scores=focus_scores)
    # High-signal corroborated breakout beats 1-point noise under RRF!
    assert fused[0].external_id == "high"


def test_extract_tech_entities_and_cves() -> None:
    ents = extract_tech_entities("Fixing CVE-2025-12345 in k8s using pg, cpp, and WebGPU")
    assert "CVE-2025-12345" in ents
    assert "kubernetes" in ents
    assert "postgresql" in ents
    assert "c++" in ents
    assert "webgpu" in ents


# ---------------------------------------------------------------------------
# 4. Storage: Word-Boundary Pulse, Hybrid RRF & Entity TKG (SQLite + Memory)
# ---------------------------------------------------------------------------


def test_word_boundary_topic_matching_and_rising_mirage_fix() -> None:
    assert matches_topic_clauses("Sending Email at Scale", "", parse_topic_clauses("ai")) is False
    assert matches_topic_clauses("AI Agents in Production", "", parse_topic_clauses("ai")) is True
    assert matches_topic_clauses("Google Cloud Outage", "", parse_topic_clauses("go")) is False
    assert matches_topic_clauses("Go 1.24 Runtime", "", parse_topic_clauses("go")) is True

    now = datetime.now(timezone.utc)
    # Brand-new DB with only 2-day-old snapshots (no history before 15d midpoint) -> insufficient_data
    snaps = [
        {"external_id": "1", "title": "Rust Compiler", "url": "", "score": 100, "descendants": 20, "seen_at": (now - timedelta(days=2)).isoformat()},
        {"external_id": "2", "title": "Rust Async", "url": "", "score": 120, "descendants": 30, "seen_at": (now - timedelta(days=1)).isoformat()},
    ]
    tl = build_topic_timeline("rust", 30, 50, snaps, [], now=now)
    assert tl["trend_direction"] == "insufficient_data"


@pytest.mark.asyncio
async def test_hybrid_search_and_entity_tkg_parity(tmp_path: Path) -> None:
    backends = [MemoryStorage(), SQLiteStorage(tmp_path / "v3.db")]
    for st in backends:
        a1 = await st.save_artifact(
            DigestArtifact(
                fingerprint="fp_1_" + ("a" * 59),
                external_id="1001",
                title="Rust Borrow Checker Internals",
                summary_markdown="Memory safety without garbage collection.",
                created_at=datetime.now(timezone.utc),
            )
        )
        a2 = await st.save_artifact(
            DigestArtifact(
                fingerprint="fp_2_" + ("b" * 59),
                external_id="1002",
                title="SQLite WAL Optimization",
                summary_markdown="Fast local-first database storage.",
                created_at=datetime.now(timezone.utc),
            )
        )
        await st.save_artifact_embedding(a1.id, [1.0, 0.0, 0.0])
        await st.save_artifact_embedding(a2.id, [0.0, 1.0, 0.0])

        # Hybrid search finds a1 via vector similarity even when lexical query doesn't match title
        hits = await st.search_artifacts_hybrid("unrelated_term", query_embedding=[0.95, 0.05, 0.0], limit=5)
        assert hits and hits[0].external_id == "1001"

        # Batched lookup
        batch = await st.get_artifacts_by_external_ids(["1001", "1002"], feed_provider="hn")
        assert set(batch.keys()) == {"1001", "1002"}

        # Entity Temporal Knowledge Graph
        await st.record_entity_mentions(
            external_id="1001",
            feed_provider="hn",
            entities=["rust", "sqlite", "webgpu"],
            relations=[("rust", "powers", "sqlite")],
        )
        pulse = await st.get_entity_graph_pulse(entity="rust", days=30, limit=10)
        assert any(e["entity"] == "rust" for e in pulse["top_entities"])
        assert any(r["relation"] == "powers" and r["dst"] == "sqlite" for r in pulse["relations"])
        assert len(pulse["cooccurrence_bursts"]) >= 1


# ---------------------------------------------------------------------------
# 5. Epistemic Parser & Deterministic Anti-Slop Linter
# ---------------------------------------------------------------------------


def test_epistemic_consensus_contrarian_split_and_slop_linter() -> None:
    md = """
## Summary
SQLite WAL mode improves read concurrency.

### Community consensus
**Consensus:** Engineers confirmed 3x higher read throughput [1] @alice.
**Contrarian / Debunked:** [1.2] @bob disputed the write benchmark due to fsync disabled.

### Why it matters: Reduces operational overhead for single-node apps.

### Key takeaway
- Keep WAL checkpoints bounded.
- Monitor `-wal` file size.

### Gojo note
Always benchmark with `synchronous=NORMAL` on your target NVMe.
"""
    extra = extract_summary_extra_from_markdown(md)
    assert "3x higher" in extra["consensus"]
    assert "@bob" in extra["contrarian_debunked"]
    assert "[1] @alice" in extra["citations"]
    assert "[1.2] @bob" in extra["citations"]
    assert "\n" in extra["key_takeaway"]  # Preserves bullet newlines!
    assert "single-node" in extra["why_matters"]  # Inline-colon heading supported!

    clean_lint = lint_digest_markdown(md, include_discussion=True)
    assert clean_lint["passed"] is True
    assert clean_lint["slop_hits"] == []

    slop_lint = lint_digest_markdown("Let's delve into this game-changer landscape.", include_discussion=False)
    assert slop_lint["passed"] is False
    assert "delve" in slop_lint["slop_hits"]
    assert "game-changer" in slop_lint["slop_hits"]


# ---------------------------------------------------------------------------
# 6. Multi-Sensor Summarize, JSON-Safe max_chars, Gemini Schemas & CLI
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_multi_sensor_summarize_and_json_safe_max_chars() -> None:
    storage = MemoryStorage()
    mock_lobsters = AsyncMock()
    mock_lobsters.provider_id = "lobsters"
    mock_lobsters.get_item.return_value = {
        "short_id": "xyz99",
        "title": "Zig Async I/O Design",
        "url": "",
        "description": "Deep dive into Zig async I/O.",
    }
    mock_lobsters.fetch_discussion_context.return_value = "--- Lobste.rs Community Discussion ---\n\n[1] @zigdev: Clean design."

    mock_llm = AsyncMock()
    mock_llm.complete_with_meta.return_value = CompletionResult(
        text=(
            "## Summary\nZig async I/O.\n"
            "### Community consensus\n**Consensus:** [1] @zigdev praised the clean design.\n"
            "### Why it matters\nFast.\n"
            "### Key takeaway\nZero overhead.\n"
            "### Gojo note\nWatch 0.14."
        ),
        model="gpt-4o-mini",
        provider="openai",
    )

    svc = GojoHNService(storage=storage, lobsters_source=mock_lobsters, llm_provider=mock_llm)
    res = await svc.summarize(external_id="xyz99", feed_provider="lobsters")
    assert res.artifact.feed_provider == "lobsters"
    assert res.artifact.summary_extra["quality_lint"]["passed"] is True
    assert "zig" in res.artifact.summary_extra.get("entities", [])

    # JSON-safe max_chars NEVER produces invalid JSON
    big_obj = {"title": "A" * 500, "score": 123}
    truncated_json = _apply_max_chars_json(big_obj, max_chars=80)
    parsed = json.loads(truncated_json)
    assert parsed["truncated"] is True

    # Gemini schema strips 'default' keys & dispatch('hn_entity_graph') works
    kit = GojoAgentToolkit(service=svc)
    gemini_schemas = kit.schemas("gemini")
    for schema in gemini_schemas:
        assert '"default"' not in json.dumps(schema["parameters"])

    eg_text = await kit.dispatch("hn_entity_graph", {"entity": "zig"}, as_text=True)
    assert "zig" in str(eg_text).lower()

    # CLI parser accepts canonical feed IDs, summarize --provider, and entity-graph
    parser = build_parser()
    assert parser.parse_args(["list", "--feed", "hn_top"]).feed == "hn_top"
    assert parser.parse_args(["summarize", "xyz99", "--provider", "lobsters"]).provider == "lobsters"
    assert parser.parse_args(["entity-graph", "rust", "--days", "14"]).entity == "rust"
