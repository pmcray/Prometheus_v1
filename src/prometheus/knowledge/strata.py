"""Temporal Belief Stratum Engine (1914 Harris vs. 2027 Wikimedia): Friston Surprise + MDL + Hofstadter Analogies.

Maintains strictly separated belief strata (``1914_harris`` vs. ``2027_wikimedia``)
so historical encyclopaedic knowledge (EB1911, pre-1914 Gutenberg) and modern
2027 Wikimedia knowledge never silently overwrite or hallucinate into each other.

Instead, comparing the posterior distribution over claim values for any shared
``(subject, predicate)`` across strata yields an explicit **Friston Bayesian
Surprise** (KL divergence in bits):
  - High surprise -> **Paradigm Shift / Scientific Revision** (e.g., luminiferous
    ether -> spacetime/quantum fields; fixed continents -> plate tectonics).
  - Low surprise  -> **Enduring Structural Invariant** (e.g., Pythagorean theorem,
    conservation of energy, Maxwell's equations).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

from .provenance import SourceDocument


@dataclass(frozen=True)
class KnowledgeClaim:
    subject: str
    predicate: str
    value: str
    stratum: str
    confidence: float
    source_doc_id: str
    udc_code: str
    pub_year: int


@dataclass(frozen=True)
class ParadigmShiftReport:
    subject: str
    predicate: str
    udc_code: str
    belief_1914: str
    belief_2027: str
    kl_surprise_bits: float
    is_paradigm_shift: bool
    sources_1914: tuple[str, ...]
    sources_2027: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "subject": self.subject,
            "predicate": self.predicate,
            "udc_code": self.udc_code,
            "belief_1914": self.belief_1914,
            "belief_2027": self.belief_2027,
            "kl_surprise_bits": round(self.kl_surprise_bits, 4),
            "is_paradigm_shift": self.is_paradigm_shift,
            "sources_1914": list(self.sources_1914),
            "sources_2027": list(self.sources_2027),
        }


@dataclass(frozen=True)
class CrossFacetAnalogy:
    predicate: str
    udc_a: str
    subject_a: str
    udc_b: str
    subject_b: str
    shared_pattern: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicate": self.predicate,
            "udc_a": self.udc_a,
            "subject_a": self.subject_a,
            "udc_b": self.udc_b,
            "subject_b": self.subject_b,
            "shared_pattern": self.shared_pattern,
        }


def _stratum_value_distribution(
    claims: Sequence[KnowledgeClaim],
    all_values: Sequence[str],
    *,
    laplace_eps: float = 0.05,
) -> dict[str, float]:
    """Build a smoothed Bayesian belief distribution over candidate claim values."""
    weights: dict[str, float] = {v: laplace_eps for v in all_values}
    for c in claims:
        weights[c.value] = weights.get(c.value, laplace_eps) + max(0.05, min(1.0, c.confidence))
    total = sum(weights.values())
    return {v: w / max(1e-12, total) for v, w in weights.items()}


def _kl_bits(p: dict[str, float], q: dict[str, float]) -> float:
    kl = 0.0
    for k, pk in p.items():
        if pk > 1e-12:
            qk = max(1e-12, q.get(k, 1e-12))
            kl += pk * math.log2(pk / qk)
    return max(0.0, kl)


class TemporalStratumEngine:
    """Separates 1914 vs. 2027 beliefs, detects paradigm shifts, and mines UDC analogies."""

    def __init__(self, *, shift_surprise_threshold_bits: float = 1.5) -> None:
        self.shift_surprise_threshold_bits = float(shift_surprise_threshold_bits)
        self.claims: list[KnowledgeClaim] = []

    def ingest_document_claims(
        self,
        doc: SourceDocument,
        *,
        assigned_udc: Sequence[str] = (),
    ) -> int:
        """Register structured claims from *doc* strictly inside its declared temporal stratum."""
        primary_udc = (
            str(assigned_udc[0]).split(":")[0]
            if assigned_udc
            else (str(doc.udc_codes[0]).split(":")[0] if doc.udc_codes else "02")
        )
        added = 0
        for raw in doc.claims:
            subj = str(raw.get("subject", "")).strip().lower()
            pred = str(raw.get("predicate", "")).strip().lower()
            val = str(raw.get("value", "")).strip().lower()
            if not subj or not pred or not val:
                continue
            conf = float(raw.get("confidence", 0.9))
            self.claims.append(
                KnowledgeClaim(
                    subject=subj,
                    predicate=pred,
                    value=val,
                    stratum=doc.stratum,
                    confidence=max(0.05, min(1.0, conf)),
                    source_doc_id=doc.doc_id,
                    udc_code=str(raw.get("udc_code", primary_udc)),
                    pub_year=doc.pub_year,
                )
            )
            added += 1
        return added

    def query_belief(
        self,
        subject: str,
        *,
        stratum: str,
        predicate: str | None = None,
    ) -> list[dict[str, Any]]:
        """Query beliefs strictly within one temporal stratum (never mixes 1914 and 2027)."""
        s_low = subject.strip().lower()
        p_low = predicate.strip().lower() if predicate else None
        matched = [
            c
            for c in self.claims
            if c.stratum == stratum
            and c.subject == s_low
            and (p_low is None or c.predicate == p_low)
        ]
        by_pred: dict[str, list[KnowledgeClaim]] = {}
        for c in matched:
            by_pred.setdefault(c.predicate, []).append(c)

        out: list[dict[str, Any]] = []
        for pred, grp in sorted(by_pred.items()):
            vals = sorted({c.value for c in grp})
            dist = _stratum_value_distribution(grp, vals, laplace_eps=0.01)
            map_val = max(dist, key=lambda k: (dist[k], k))
            out.append(
                {
                    "subject": s_low,
                    "predicate": pred,
                    "stratum": stratum,
                    "map_value": map_val,
                    "confidence": round(dist[map_val], 4),
                    "sources": sorted({c.source_doc_id for c in grp}),
                    "udc_code": grp[0].udc_code,
                }
            )
        return out

    def detect_paradigm_shifts(self) -> list[ParadigmShiftReport]:
        """Compute Friston KL surprise between 1914_harris and 2027_wikimedia for all shared concepts."""
        grouped: dict[tuple[str, str], dict[str, list[KnowledgeClaim]]] = {}
        for c in self.claims:
            bucket = grouped.setdefault((c.subject, c.predicate), {"1914_harris": [], "2027_wikimedia": []})
            bucket[c.stratum].append(c)

        reports: list[ParadigmShiftReport] = []
        for (subj, pred), strata in sorted(grouped.items()):
            c14 = strata["1914_harris"]
            c27 = strata["2027_wikimedia"]
            if not c14 or not c27:
                continue
            all_vals = sorted({c.value for c in c14} | {c.value for c in c27})
            p14 = _stratum_value_distribution(c14, all_vals)
            p27 = _stratum_value_distribution(c27, all_vals)
            kl = _kl_bits(p27, p14)
            map14 = max(p14, key=lambda k: (p14[k], k))
            map27 = max(p27, key=lambda k: (p27[k], k))
            reports.append(
                ParadigmShiftReport(
                    subject=subj,
                    predicate=pred,
                    udc_code=c27[0].udc_code,
                    belief_1914=map14,
                    belief_2027=map27,
                    kl_surprise_bits=kl,
                    is_paradigm_shift=(kl >= self.shift_surprise_threshold_bits and map14 != map27),
                    sources_1914=tuple(sorted({c.source_doc_id for c in c14})),
                    sources_2027=tuple(sorted({c.source_doc_id for c in c27})),
                )
            )
        reports.sort(key=lambda r: (-r.kl_surprise_bits, r.subject))
        return reports

    def discover_cross_facet_analogies(self) -> list[CrossFacetAnalogy]:
        """Hofstadter cross-UDC analogy miner: finds shared structural principles across distinct domains."""
        by_pred_val: dict[tuple[str, str], list[KnowledgeClaim]] = {}
        for c in self.claims:
            if c.predicate in ("structural_principle", "governing_mechanism", "mathematical_form"):
                by_pred_val.setdefault((c.predicate, c.value), []).append(c)

        analogies: list[CrossFacetAnalogy] = []
        seen: set[tuple[str, str, str]] = set()
        for (pred, val), grp in sorted(by_pred_val.items()):
            # Pair claims from distinct UDC subclasses (e.g. 53 Physics <-> 57 Biology <-> 62 Cybernetics)
            unique_nodes = sorted({(c.udc_code, c.subject) for c in grp})
            for i in range(len(unique_nodes)):
                for j in range(i + 1, len(unique_nodes)):
                    ua, sa = unique_nodes[i]
                    ub, sb = unique_nodes[j]
                    if ua == ub or sa == sb:
                        continue
                    key = (pred, sa, sb)
                    if key not in seen:
                        seen.add(key)
                        analogies.append(
                            CrossFacetAnalogy(
                                predicate=pred,
                                udc_a=ua,
                                subject_a=sa,
                                udc_b=ub,
                                subject_b=sb,
                                shared_pattern=val,
                            )
                        )
        return analogies

    def mdl_compression_summary(self, docs: Sequence[SourceDocument]) -> dict[str, Any]:
        """Estimate Good's MDL compression achieved by representing corpus knowledge as structured claims."""
        raw_bytes = sum(len(d.text.encode("utf-8")) for d in docs)
        struct_bytes = sum(
            len(f"{c.subject}|{c.predicate}|{c.value}|{c.stratum}|{c.udc_code}".encode("utf-8"))
            for c in self.claims
        )
        ratio = round(raw_bytes / max(1, struct_bytes), 2) if struct_bytes > 0 else 0.0
        return {
            "raw_corpus_bytes": raw_bytes,
            "structured_claim_bytes": struct_bytes,
            "claim_count": len(self.claims),
            "mdl_compression_ratio_x": ratio,
        }


__all__ = [
    "CrossFacetAnalogy",
    "KnowledgeClaim",
    "ParadigmShiftReport",
    "TemporalStratumEngine",
]
