"""Cryptographic provenance, corpus hygiene, boilerplate stripping & deduplication for Mundaneum.

Enforces strict clean-corpus guarantees for training & grounding Prometheus on
EB1911, Mundaneum UDC records, pre-1914 Project Gutenberg texts (Harris-era
cutoff ``pub_year <= 1914``), and 2027 Wikipedia/Wikimedia extracts:
  - Open/public-domain license allowlist (fail-closed)
  - Strict era verification (``1914_harris`` requires ``pub_year <= 1914``)
  - Project Gutenberg header/footer boilerplate stripping
  - Exact SHA-256 + 5-gram shingle Jaccard near-duplicate deduplication
  - Zero cross-split contamination (no ``audit`` doc or near-duplicate in ``train``)
  - Safe local file ingestion (rejects symlinks & path traversal)
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

ALLOWED_OPEN_LICENSES: frozenset[str] = frozenset(
    {
        "public_domain",
        "cc0",
        "cc-by-4.0",
        "cc-by-sa-3.0",
        "cc-by-sa-4.0",
        "gfdl",
        "apache-2.0",
        "mit",
    }
)

ALLOWED_SOURCES: frozenset[str] = frozenset(
    {
        "eb1911",
        "mundaneum_udc",
        "gutenberg_pre1914",
        "wikimedia_2027",
        "curated_open",
    }
)

ALLOWED_STRATA: frozenset[str] = frozenset({"1914_harris", "2027_wikimedia"})
ALLOWED_SPLITS: frozenset[str] = frozenset({"train", "dev", "audit"})

_GB_START_RE = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", re.I | re.S)
_GB_END_RE = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", re.I | re.S)


class CorpusHygieneError(ValueError):
    """Raised when a document violates provenance, license, era, or contamination rules."""


def strip_gutenberg_boilerplate(text: str) -> str:
    """Remove standard Project Gutenberg header/footer notices and normalize whitespace."""
    cleaned = text
    m_start = _GB_START_RE.search(cleaned)
    if m_start:
        cleaned = cleaned[m_start.end() :]
    m_end = _GB_END_RE.search(cleaned)
    if m_end:
        cleaned = cleaned[: m_end.start()]
    return re.sub(r"\s+", " ", cleaned).strip()


def canonical_text_sha256(text: str) -> str:
    norm = re.sub(r"\s+", " ", text.strip().lower())
    return hashlib.sha256(norm.encode("utf-8")).hexdigest()


def text_shingles(text: str, k: int = 5) -> frozenset[str]:
    toks = re.findall(r"[a-z0-9]+", text.lower())
    if len(toks) < k:
        return frozenset({" ".join(toks)}) if toks else frozenset()
    return frozenset(" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / max(1, union)


@dataclass(frozen=True)
class SourceDocument:
    """Provenance-verified, hygiene-cleaned document ready for Mundaneum indexing."""

    doc_id: str
    source: str
    title: str
    text: str
    pub_year: int
    stratum: str
    license: str
    udc_codes: tuple[str, ...] = ()
    author: str = ""
    language: str = "en"
    split: str = "train"
    claims: tuple[dict[str, Any], ...] = ()
    sha256: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "doc_id": self.doc_id,
            "source": self.source,
            "title": self.title,
            "text": self.text,
            "pub_year": self.pub_year,
            "stratum": self.stratum,
            "license": self.license,
            "udc_codes": list(self.udc_codes),
            "author": self.author,
            "language": self.language,
            "split": self.split,
            "claims": list(self.claims),
            "sha256": self.sha256,
        }


def validate_and_clean_document(raw: dict[str, Any]) -> SourceDocument:
    """Validate provenance, license, and era rules fail-closed and return a :class:`SourceDocument`."""
    if not isinstance(raw, dict):
        raise CorpusHygieneError("document record must be a JSON object")

    doc_id = str(raw.get("doc_id", "")).strip()
    if not doc_id or "/" in doc_id or ".." in doc_id:
        raise CorpusHygieneError(f"invalid doc_id: {doc_id!r}")

    source = str(raw.get("source", "")).strip().lower()
    if source not in ALLOWED_SOURCES:
        raise CorpusHygieneError(f"disallowed or unknown corpus source: {source!r}")

    lic = str(raw.get("license", "")).strip().lower()
    if lic not in ALLOWED_OPEN_LICENSES:
        raise CorpusHygieneError(f"disallowed license {lic!r} for doc {doc_id!r}")

    stratum = str(raw.get("stratum", "")).strip().lower()
    if stratum not in ALLOWED_STRATA:
        raise CorpusHygieneError(f"invalid temporal stratum {stratum!r} for doc {doc_id!r}")

    split = str(raw.get("split", "train")).strip().lower()
    if split not in ALLOWED_SPLITS:
        raise CorpusHygieneError(f"invalid split {split!r} for doc {doc_id!r}")

    pub_year_raw = raw.get("pub_year")
    if isinstance(pub_year_raw, bool) or not isinstance(pub_year_raw, int):
        raise CorpusHygieneError(f"pub_year must be integer for doc {doc_id!r}")
    pub_year = int(pub_year_raw)

    # Strict Harris-1914 cutoff enforcement!
    if stratum == "1914_harris" and pub_year > 1914:
        raise CorpusHygieneError(
            f"temporal contamination: doc {doc_id!r} has pub_year={pub_year} > 1914 in 1914_harris stratum"
        )
    if source in ("eb1911", "gutenberg_pre1914") and pub_year > 1914:
        raise CorpusHygieneError(
            f"source {source!r} requires pub_year <= 1914, got {pub_year} for {doc_id!r}"
        )
    if stratum == "2027_wikimedia" and pub_year < 1990:
        raise CorpusHygieneError(
            f"temporal mismatch: doc {doc_id!r} pub_year={pub_year} too old for 2027_wikimedia stratum"
        )

    title = str(raw.get("title", "")).strip()
    if not title:
        raise CorpusHygieneError(f"doc {doc_id!r} missing title")

    raw_text = str(raw.get("text", ""))
    cleaned = strip_gutenberg_boilerplate(raw_text) if source == "gutenberg_pre1914" else re.sub(r"\s+", " ", raw_text).strip()
    if len(cleaned) < 20:
        raise CorpusHygieneError(f"doc {doc_id!r} text too short after cleaning ({len(cleaned)} chars)")

    raw_udc = raw.get("udc_codes") or ()
    if not isinstance(raw_udc, (list, tuple)):
        raise CorpusHygieneError(f"udc_codes must be a list for {doc_id!r}")
    udc_codes = tuple(str(c).strip() for c in raw_udc if str(c).strip())

    raw_claims = raw.get("claims") or ()
    if not isinstance(raw_claims, (list, tuple)):
        raise CorpusHygieneError(f"claims must be a list for {doc_id!r}")
    claims = tuple(dict(c) for c in raw_claims if isinstance(c, dict))

    digest = canonical_text_sha256(cleaned)
    return SourceDocument(
        doc_id=doc_id,
        source=source,
        title=title,
        text=cleaned,
        pub_year=pub_year,
        stratum=stratum,
        license=lic,
        udc_codes=udc_codes,
        author=str(raw.get("author", "")).strip(),
        language=str(raw.get("language", "en")).strip().lower() or "en",
        split=split,
        claims=claims,
        sha256=digest,
    )


@dataclass(frozen=True)
class HygieneReport:
    accepted: tuple[SourceDocument, ...]
    rejected: tuple[dict[str, str], ...]
    exact_duplicates_dropped: int
    near_duplicates_dropped: int
    contamination_blocked: int
    manifest_sha256: str


def curate_corpus(
    raw_records: Sequence[dict[str, Any]],
    *,
    near_dup_threshold: float = 0.85,
) -> HygieneReport:
    """Validate, deduplicate, and check zero cross-split contamination across *raw_records*.

    Audit split documents are registered FIRST so any train/dev document matching
    or near-duplicating an audit document is blocked as cross-split contamination.
    """
    validated: list[SourceDocument] = []
    rejected: list[dict[str, str]] = []

    for idx, rec in enumerate(raw_records):
        try:
            validated.append(validate_and_clean_document(rec))
        except CorpusHygieneError as exc:
            rejected.append({"index": str(idx), "doc_id": str(rec.get("doc_id", f"row_{idx}")) if isinstance(rec, dict) else f"row_{idx}", "reason": str(exc)})

    # Process audit split first so contamination checks always protect audit split!
    ordered = sorted(validated, key=lambda d: (0 if d.split == "audit" else (1 if d.split == "dev" else 2), d.doc_id))

    accepted: list[SourceDocument] = []
    seen_hashes: dict[str, SourceDocument] = {}
    seen_shingles: list[tuple[SourceDocument, frozenset[str]]] = []
    exact_dups = 0
    near_dups = 0
    contamination = 0

    for doc in ordered:
        if doc.sha256 in seen_hashes:
            prior = seen_hashes[doc.sha256]
            if prior.split == "audit" and doc.split != "audit":
                contamination += 1
                rejected.append({"doc_id": doc.doc_id, "reason": f"audit contamination (exact match with {prior.doc_id})"})
            else:
                exact_dups += 1
                rejected.append({"doc_id": doc.doc_id, "reason": f"exact duplicate of {prior.doc_id}"})
            continue

        sh = text_shingles(doc.text)
        dup_of: SourceDocument | None = None
        for prior, prior_sh in seen_shingles:
            if jaccard_similarity(sh, prior_sh) >= near_dup_threshold:
                dup_of = prior
                break
        if dup_of is not None:
            if dup_of.split == "audit" and doc.split != "audit":
                contamination += 1
                rejected.append({"doc_id": doc.doc_id, "reason": f"audit contamination (near-duplicate of {dup_of.doc_id})"})
            else:
                near_dups += 1
                rejected.append({"doc_id": doc.doc_id, "reason": f"near-duplicate of {dup_of.doc_id}"})
            continue

        seen_hashes[doc.sha256] = doc
        seen_shingles.append((doc, sh))
        accepted.append(doc)

    # Deterministic manifest digest over accepted doc IDs + SHA-256 digests
    mh = hashlib.sha256()
    for d in sorted(accepted, key=lambda x: x.doc_id):
        mh.update(f"{d.doc_id}:{d.stratum}:{d.split}:{d.sha256}\n".encode("utf-8"))

    return HygieneReport(
        accepted=tuple(accepted),
        rejected=tuple(rejected),
        exact_duplicates_dropped=exact_dups,
        near_duplicates_dropped=near_dups,
        contamination_blocked=contamination,
        manifest_sha256=mh.hexdigest(),
    )


def load_jsonl_corpus(path: Path | str) -> list[dict[str, Any]]:
    """Safely read a local JSONL corpus file (rejects symlinks)."""
    p = Path(path)
    if p.is_symlink() or not p.is_file():
        raise CorpusHygieneError(f"corpus file missing or symlinked: {p}")
    records: list[dict[str, Any]] = []
    for line in p.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if s:
            records.append(json.loads(s))
    return records


__all__ = [
    "ALLOWED_OPEN_LICENSES",
    "ALLOWED_SOURCES",
    "ALLOWED_SPLITS",
    "ALLOWED_STRATA",
    "CorpusHygieneError",
    "HygieneReport",
    "SourceDocument",
    "canonical_text_sha256",
    "curate_corpus",
    "jaccard_similarity",
    "load_jsonl_corpus",
    "strip_gutenberg_boilerplate",
    "text_shingles",
    "validate_and_clean_document",
]
