"""
Parse structured insight sections, epistemic consensus vs contrarian splits,
and deterministic anti-slop lint checks from generated summary markdown.
Extracts: why_matters, key_takeaway, note, community_consensus, consensus,
contrarian_debunked, alternative_solutions, and thread citations across EN & TH.
"""

from __future__ import annotations

import re
from typing import Any

from .prompts import BANNED_SLOP_PHRASES

_BOUNDARY = r"(?=\n#{1,4}\s|\Z)"
_HEADING_PREFIX = r"^#{1,4}\s*(?:\d+\.\s*)?"

_SECTION_PATTERNS = {
    "why_matters": re.compile(
        rf"{_HEADING_PREFIX}(?:Why it matters|ทำไมเรื่องนี้ถึงสำคัญ|ทำไมถึงสำคัญ|ความสำคัญ)\s*(?::\s*|\n)([\s\S]*?){_BOUNDARY}",
        re.IGNORECASE | re.MULTILINE,
    ),
    "key_takeaway": re.compile(
        rf"{_HEADING_PREFIX}(?:Key takeaways?|ประเด็นสำคัญ|ข้อสรุปสำคัญ|สรุปประเด็นสำคัญ)\s*(?::\s*|\n)([\s\S]*?){_BOUNDARY}",
        re.IGNORECASE | re.MULTILINE,
    ),
    "note": re.compile(
        rf"{_HEADING_PREFIX}(?:Gojo\s*note|Gojo\s*(?:โน้ต|ข้อสังเกต|หมายเหตุ)|ข้อสังเกต(?:\s*Gojo)?|หมายเหตุ(?:\s*Gojo)?|Note)\s*(?::\s*|\n)([\s\S]*?){_BOUNDARY}",
        re.IGNORECASE | re.MULTILINE,
    ),
    "community_consensus": re.compile(
        rf"{_HEADING_PREFIX}(?:Community consensus|Community reaction|Discussion|ความเห็นชุมชน|เสียงสะท้อนจากชุมชน|มุมมองชุมชน|การถกเถียงในชุมชน)\s*(?::\s*|\n)([\s\S]*?){_BOUNDARY}",
        re.IGNORECASE | re.MULTILINE,
    ),
    "alternative_solutions": re.compile(
        rf"{_HEADING_PREFIX}(?:Alternative solutions|Prior art|Alternatives|ทางเลือกอื่น|โซลูชันทางเลือก|เครื่องมือทางเลือก)\s*(?::\s*|\n)([\s\S]*?){_BOUNDARY}",
        re.IGNORECASE | re.MULTILINE,
    ),
}

_CONSENSUS_SPLIT_RE = re.compile(
    r"(?:\*{0,2}Consensus\*{0,2}|ความเห็นพ้อง)\s*:?\s*([\s\S]*?)(?=(?:\*{0,2}Contrarian(?:\s*/\s*Debunked)?\*{0,2}|ข้อโต้แย้ง|ความเห็นต่าง)|\Z)",
    re.IGNORECASE,
)
_CONTRARIAN_SPLIT_RE = re.compile(
    r"(?:\*{0,2}Contrarian(?:\s*/\s*Debunked)?\*{0,2}|ข้อโต้แย้ง|ความเห็นต่าง)\s*:?\s*([\s\S]*?)\Z",
    re.IGNORECASE,
)
_CITATION_RE = re.compile(r"\[(\d+(?:\.\d+)*)\]\s*@([A-Za-z0-9_-]+(?:\.[A-Za-z0-9_-]+)*)")


def _strip_md_noise(s: str) -> str:
    """Normalize horizontal whitespace while preserving intentional newlines and bullet structure."""
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in (s or "").strip().splitlines()]
    cleaned = "\n".join(lines)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned).strip()
    return cleaned[:8000]


def extract_summary_extra_from_markdown(body: str) -> dict[str, Any]:
    """
    Extract structured interpretation fields from model markdown (EN & TH),
    including epistemic Consensus vs Contrarian/Debunked splits and thread citations.
    """
    text = body or ""
    extra: dict[str, Any] = {}
    for api_key, pat in _SECTION_PATTERNS.items():
        mm = pat.search(text)
        if mm:
            cleaned = _strip_md_noise(mm.group(1))
            if cleaned:
                extra[api_key] = cleaned

    # Epistemic split: separate Consensus from Contrarian / Debunked when present
    cc = extra.get("community_consensus")
    if isinstance(cc, str) and cc:
        cm = _CONSENSUS_SPLIT_RE.search(cc)
        if cm:
            cons_text = _strip_md_noise(cm.group(1))
            if cons_text:
                extra["consensus"] = cons_text
        ctm = _CONTRARIAN_SPLIT_RE.search(cc)
        if ctm:
            contr_text = _strip_md_noise(ctm.group(1))
            if contr_text:
                extra["contrarian_debunked"] = contr_text

    citations = [f"[{m.group(1)}] @{m.group(2)}" for m in _CITATION_RE.finditer(text)]
    if citations:
        extra["citations"] = list(dict.fromkeys(citations))

    return extra


def lint_digest_markdown(
    body: str,
    *,
    include_discussion: bool = False,
) -> dict[str, Any]:
    """
    Deterministic, zero-token anti-slop & structural completeness linter.
    Returns {passed, slop_hits, missing_sections, citation_count}.
    """
    text = body or ""
    lowered = text.lower()
    slop_hits: list[str] = []
    for phrase in BANNED_SLOP_PHRASES:
        pl = phrase.lower()
        if " " in pl:
            if pl in lowered:
                slop_hits.append(phrase)
        else:
            if re.search(rf"\b{re.escape(pl)}\b", lowered):
                slop_hits.append(phrase)

    extracted = extract_summary_extra_from_markdown(text)
    required = ["why_matters", "key_takeaway", "note"]
    if include_discussion:
        required.append("community_consensus")
    missing = [k for k in required if not extracted.get(k)]
    citations = extracted.get("citations") or []

    return {
        "passed": len(slop_hits) == 0 and len(missing) == 0,
        "slop_hits": slop_hits,
        "missing_sections": missing,
        "citation_count": len(citations),
    }


extract_interpretation_fields = extract_summary_extra_from_markdown
