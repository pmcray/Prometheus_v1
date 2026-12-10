"""Unified Mundaneum Knowledge Engine, Markov-blanket Oracle, clean shard exporter, and 1914 vs 2027 fixture."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Sequence

from .provenance import HygieneReport, SourceDocument, curate_corpus
from .strata import TemporalStratumEngine
from .udc import MundaneumIndex


class KnowledgeOracle:
    """Markov-blanket-safe read-only query interface over the Mundaneum Knowledge Engine.

    Exposes only non-audit curated documents, UDC facet lookups, and strictly
    stratum-separated beliefs (``1914_harris`` vs. ``2027_wikimedia``).
    """

    def __init__(self, index: MundaneumIndex, strata: TemporalStratumEngine) -> None:
        self._index = index
        self._strata = strata

    def query_udc(self, facet_prefixes: Sequence[str], *, stratum: str | None = None) -> list[dict[str, Any]]:
        return self._index.query_by_udc(facet_prefixes, stratum=stratum, exclude_audit=True)

    def query_belief(
        self, subject: str, *, stratum: str, predicate: str | None = None
    ) -> list[dict[str, Any]]:
        return self._strata.query_belief(subject, stratum=stratum, predicate=predicate)


class MundaneumKnowledgeEngine:
    """End-to-end clean-corpus knowledge architecture for EB1911 + Mundaneum + Gutenberg + Wikimedia."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.index = MundaneumIndex(db_path=db_path)
        self.strata = TemporalStratumEngine()
        self.documents: list[SourceDocument] = []
        self.hygiene_report: HygieneReport | None = None

    def ingest(self, raw_records: Sequence[dict[str, Any]]) -> HygieneReport:
        """Curate, validate, deduplicate, UDC-index, and extract temporal claims."""
        rep = curate_corpus(raw_records)
        self.hygiene_report = rep
        for doc in rep.accepted:
            assigned = self.index.add_document(doc)
            if doc.split != "audit":
                self.strata.ingest_document_claims(doc, assigned_udc=assigned)
            self.documents.append(doc)
        return rep

    def oracle(self) -> KnowledgeOracle:
        return KnowledgeOracle(self.index, self.strata)

    def export_clean_shards(self, out_dir: Path | str) -> dict[str, Any]:
        """Export provenance-pinned, split-separated JSONL training shards + SHA-256 manifest."""
        root = Path(out_dir)
        root.mkdir(parents=True, exist_ok=True)
        by_key: dict[tuple[str, str], list[SourceDocument]] = {}
        for d in self.documents:
            by_key.setdefault((d.stratum, d.split), []).append(d)

        shards: dict[str, dict[str, Any]] = {}
        for (stratum, split), docs in sorted(by_key.items()):
            fname = f"mundaneum_{stratum}_{split}.jsonl"
            fp = root / fname
            lines = [json.dumps(d.to_dict(), sort_keys=True) for d in sorted(docs, key=lambda x: x.doc_id)]
            raw = ("\n".join(lines) + "\n").encode("utf-8")
            fp.write_bytes(raw)
            shards[fname] = {
                "stratum": stratum,
                "split": split,
                "documents": len(docs),
                "bytes": len(raw),
                "sha256": hashlib.sha256(raw).hexdigest(),
            }

        manifest = {
            "format": "prometheus-mundaneum-shards-v1",
            "corpus_manifest_sha256": self.hygiene_report.manifest_sha256 if self.hygiene_report else "",
            "shards": shards,
        }
        (root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        return manifest

    def close(self) -> None:
        self.index.close()


def build_sample_harris_1914_vs_2027_corpus() -> list[dict[str, Any]]:
    """Realistic paired EB1911 + pre-1914 Gutenberg + 2027 Wikimedia benchmark fixture."""
    return [
        # --- 1914 Harris Stratum (EB1911 + Pre-1914 Gutenberg + Mundaneum) ---
        {
            "doc_id": "eb1911_aether_001",
            "source": "eb1911",
            "title": "Aether (Encyclopaedia Britannica, 11th ed.)",
            "text": (
                "In physics, the luminiferous aether is posited as the continuous elastic medium "
                "pervading all space through which electromagnetic waves and light propagate according "
                "to Maxwell's equations."
            ),
            "pub_year": 1911,
            "stratum": "1914_harris",
            "license": "public_domain",
            "udc_codes": ["53:1911"],
            "author": "Joseph Larmor",
            "split": "train",
            "claims": [
                {"subject": "light_propagation", "predicate": "medium", "value": "luminiferous_aether", "confidence": 0.85, "udc_code": "53"},
                {"subject": "electromagnetism", "predicate": "governing_law", "value": "maxwell_equations", "confidence": 0.95, "udc_code": "53"},
                {"subject": "electromagnetism", "predicate": "structural_principle", "value": "wave_field_conservation", "confidence": 0.9, "udc_code": "53"},
            ],
        },
        {
            "doc_id": "eb1911_geology_002",
            "source": "eb1911",
            "title": "Geology and Continents (EB1911)",
            "text": (
                "The permanence of ocean basins and the slow secular contraction of a cooling terrestrial "
                "crust account for mountain chains and continental elevations without horizontal continental drift."
            ),
            "pub_year": 1911,
            "stratum": "1914_harris",
            "license": "public_domain",
            "udc_codes": ["55:1911"],
            "split": "train",
            "claims": [
                {"subject": "continental_motion", "predicate": "mechanism", "value": "cooling_crust_contraction", "confidence": 0.85, "udc_code": "55"},
            ],
        },
        {
            "doc_id": "eb1911_atom_003",
            "source": "eb1911",
            "title": "Atom and Matter (EB1911)",
            "text": (
                "Chemical elements consist of atoms whose corpuscular electrons are embedded within a "
                "sphere of positive electrification, though alpha-scattering experiments are newly challenging this."
            ),
            "pub_year": 1911,
            "stratum": "1914_harris",
            "license": "public_domain",
            "udc_codes": ["53:54:1911"],
            "split": "train",
            "claims": [
                {"subject": "atomic_structure", "predicate": "model", "value": "plum_pudding_electron_sphere", "confidence": 0.8, "udc_code": "53"},
            ],
        },
        {
            "doc_id": "gutenberg_darwin_1859",
            "source": "gutenberg_pre1914",
            "title": "On the Origin of Species (Excerpt)",
            "text": (
                "*** START OF THE PROJECT GUTENBERG EBOOK ORIGIN OF SPECIES *** "
                "Natural selection acts continuously through variation, inheritance, and differential survival, "
                "producing homeostatic adaptation of living lineages to ecological niches across generations. "
                "*** END OF THE PROJECT GUTENBERG EBOOK ORIGIN OF SPECIES ***"
            ),
            "pub_year": 1859,
            "stratum": "1914_harris",
            "license": "public_domain",
            "udc_codes": ["57:1859"],
            "author": "Charles Darwin",
            "split": "train",
            "claims": [
                {"subject": "biological_adaptation", "predicate": "mechanism", "value": "natural_selection", "confidence": 0.95, "udc_code": "57"},
                {"subject": "biological_adaptation", "predicate": "structural_principle", "value": "feedback_homeostasis", "confidence": 0.9, "udc_code": "57"},
            ],
        },
        {
            "doc_id": "gutenberg_bacteriology_1912",
            "source": "gutenberg_pre1914",
            "title": "Antiseptics and Bacterial Therapeutics (1912)",
            "text": (
                "Bacterial infections are managed principally through surgical antisepsis, antitoxin sera, "
                "and arsenic compounds; no broadly effective fungal antibiotic agent is known in clinical practice."
            ),
            "pub_year": 1912,
            "stratum": "1914_harris",
            "license": "public_domain",
            "udc_codes": ["61:1912"],
            "split": "train",
            "claims": [
                {"subject": "bacterial_infection_treatment", "predicate": "primary_therapy", "value": "antisepsis_and_sera", "confidence": 0.85, "udc_code": "61"},
            ],
        },
        {
            "doc_id": "mundaneum_otlet_1905",
            "source": "mundaneum_udc",
            "title": "Universal Decimal Classification Facet Index (Otlet)",
            "text": (
                "The Universal Bibliographic Repertory organizes human knowledge by colon-combined decimal facets "
                "linking scientific principles across physics, biology, engineering, and history."
            ),
            "pub_year": 1905,
            "stratum": "1914_harris",
            "license": "public_domain",
            "udc_codes": ["02:1905"],
            "author": "Paul Otlet",
            "split": "train",
            "claims": [
                {"subject": "knowledge_organization", "predicate": "indexing_scheme", "value": "universal_decimal_classification", "confidence": 0.95, "udc_code": "02"},
            ],
        },
        # --- 2027 Wikimedia Stratum ---
        {
            "doc_id": "wiki2027_relativity_qft",
            "source": "wikimedia_2027",
            "title": "Electromagnetic Radiation and Quantum Field Theory",
            "text": (
                "Light propagates through vacuum as excitations of the quantized electromagnetic field in "
                "relativistic spacetime; no luminiferous aether exists, while Maxwell's equations remain the "
                "classical continuum limit."
            ),
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": "cc-by-sa-4.0",
            "udc_codes": ["53:2027"],
            "split": "train",
            "claims": [
                {"subject": "light_propagation", "predicate": "medium", "value": "vacuum_quantum_electromagnetic_field", "confidence": 0.98, "udc_code": "53"},
                {"subject": "electromagnetism", "predicate": "governing_law", "value": "maxwell_equations", "confidence": 0.96, "udc_code": "53"},
            ],
        },
        {
            "doc_id": "wiki2027_plate_tectonics",
            "source": "wikimedia_2027",
            "title": "Plate Tectonics",
            "text": (
                "Earth's lithosphere is divided into rigid tectonic plates driven by mantle convection and "
                "slab pull, causing horizontal continental drift, seafloor spreading, and orogeny."
            ),
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": "cc-by-sa-4.0",
            "udc_codes": ["55:2027"],
            "split": "train",
            "claims": [
                {"subject": "continental_motion", "predicate": "mechanism", "value": "plate_tectonics_mantle_convection", "confidence": 0.98, "udc_code": "55"},
                {"subject": "plate_tectonics", "predicate": "structural_principle", "value": "wave_field_conservation", "confidence": 0.85, "udc_code": "55"},
            ],
        },
        {
            "doc_id": "wiki2027_standard_model",
            "source": "wikimedia_2027",
            "title": "Atomic Structure and the Standard Model",
            "text": (
                "Atoms comprise a dense nucleus of protons and neutrons made of quarks bound by gluons, "
                "surrounded by quantized electron orbitals governed by quantum mechanics."
            ),
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": "cc-by-sa-4.0",
            "udc_codes": ["53:54:2027"],
            "split": "train",
            "claims": [
                {"subject": "atomic_structure", "predicate": "model", "value": "quantum_nuclear_quark_standard_model", "confidence": 0.98, "udc_code": "53"},
            ],
        },
        {
            "doc_id": "wiki2027_evolution_dna",
            "source": "wikimedia_2027",
            "title": "Modern Evolutionary Synthesis and Genetics",
            "text": (
                "Biological adaptation operates through natural selection acting on heritable DNA sequence "
                "variation, gene regulation, and ecological feedback homeostasis."
            ),
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": "cc-by-sa-4.0",
            "udc_codes": ["57:2027"],
            "split": "train",
            "claims": [
                {"subject": "biological_adaptation", "predicate": "mechanism", "value": "natural_selection", "confidence": 0.98, "udc_code": "57"},
            ],
        },
        {
            "doc_id": "wiki2027_antibiotics",
            "source": "wikimedia_2027",
            "title": "Antibiotics and Antimicrobial Stewardship",
            "text": (
                "Bacterial infections are treated with targeted beta-lactam and macrolide antibiotics "
                "(descended from penicillin) alongside vaccines and antimicrobial resistance surveillance."
            ),
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": "cc-by-sa-4.0",
            "udc_codes": ["61:2027"],
            "split": "train",
            "claims": [
                {"subject": "bacterial_infection_treatment", "predicate": "primary_therapy", "value": "targeted_antibiotics_and_vaccines", "confidence": 0.97, "udc_code": "61"},
            ],
        },
        {
            "doc_id": "wiki2027_cybernetics_vsm",
            "source": "wikimedia_2027",
            "title": "Cybernetics, Ashby Ultrastability and Beer VSM",
            "text": (
                "Cybernetic systems maintain essential variables within viability bounds through "
                "feedback homeostasis, requisite variety, and recursive Systems 1-5 coordination."
            ),
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": "cc-by-sa-4.0",
            "udc_codes": ["62:004:2027"],
            "split": "train",
            "claims": [
                {"subject": "cybernetic_governance", "predicate": "structural_principle", "value": "feedback_homeostasis", "confidence": 0.95, "udc_code": "62"},
            ],
        },
        # Held-out audit split document (never exposed via KnowledgeOracle!)
        {
            "doc_id": "wiki2027_audit_holdout_001",
            "source": "wikimedia_2027",
            "title": "Held-out Verification Article",
            "text": (
                "This held-out Wikimedia evaluation record verifies zero cross-split leakage between "
                "curated training shards and independent evaluation checks."
            ),
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": "cc-by-sa-4.0",
            "udc_codes": ["02:2027"],
            "split": "audit",
            "claims": [],
        },
    ]


def run_mundaneum_benchmark(
    *,
    raw_records: Sequence[dict[str, Any]] | None = None,
    shard_out_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run the end-to-end Mundaneum hygiene, UDC indexing, 1914->2027 shift & analogy benchmark."""
    records = list(raw_records) if raw_records is not None else build_sample_harris_1914_vs_2027_corpus()
    eng = MundaneumKnowledgeEngine()
    try:
        hyg = eng.ingest(records)
        shifts = eng.strata.detect_paradigm_shifts()
        analogies = eng.strata.discover_cross_facet_analogies()
        mdl = eng.strata.mdl_compression_summary(hyg.accepted)
        facets = eng.index.facet_distribution()
        shards = eng.export_clean_shards(shard_out_dir) if shard_out_dir is not None else None
        return {
            "benchmark": "mundaneum_1914_vs_2027_knowledge_engine",
            "documents_accepted": len(hyg.accepted),
            "documents_rejected": len(hyg.rejected),
            "exact_duplicates_dropped": hyg.exact_duplicates_dropped,
            "near_duplicates_dropped": hyg.near_duplicates_dropped,
            "contamination_blocked": hyg.contamination_blocked,
            "manifest_sha256": hyg.manifest_sha256,
            "udc_main_class_counts": facets,
            "shared_concepts_compared": len(shifts),
            "paradigm_shifts_detected": sum(1 for s in shifts if s.is_paradigm_shift),
            "enduring_invariants_detected": sum(1 for s in shifts if not s.is_paradigm_shift),
            "paradigm_shifts": [s.to_dict() for s in shifts],
            "cross_facet_analogies": [a.to_dict() for a in analogies],
            "mdl_summary": mdl,
            "shards_manifest": shards,
        }
    finally:
        eng.close()


__all__ = [
    "KnowledgeOracle",
    "MundaneumKnowledgeEngine",
    "build_sample_harris_1914_vs_2027_corpus",
    "run_mundaneum_benchmark",
]
