"""Unit & integration tests for Mundaneum Clean-Corpus Knowledge & Provenance Engine (Workstream 4)."""

from __future__ import annotations

import json
from pathlib import Path

from prometheus.knowledge import (
    MundaneumKnowledgeEngine,
    build_sample_harris_1914_vs_2027_corpus,
    classify_udc,
    parse_udc_facet,
    run_mundaneum_benchmark,
    strip_gutenberg_boilerplate,
)


def test_gutenberg_boilerplate_stripping_and_udc_facet_parsing():
    raw = (
        "Header junk *** START OF THE PROJECT GUTENBERG EBOOK ORIGIN *** "
        "Natural selection drives adaptation. "
        "*** END OF THE PROJECT GUTENBERG EBOOK ORIGIN *** Footer junk"
    )
    cleaned = strip_gutenberg_boilerplate(raw)
    assert cleaned == "Natural selection drives adaptation."

    parsed = parse_udc_facet("53:93:1911")
    assert parsed.facets == ("53", "93")
    assert parsed.main_classes == ("5", "9")
    assert parsed.era_aux == "1911"

    auto = classify_udc("Plate Tectonics", "Earth lithosphere tectonic plates mantle convection", pub_year=2027)
    assert any(c.startswith("55") for c in auto)


def test_mundaneum_1914_vs_2027_paradigm_shifts_analogies_and_shards(tmp_path: Path):
    rep = run_mundaneum_benchmark(shard_out_dir=tmp_path / "shards")
    assert rep["documents_accepted"] == 13
    assert rep["documents_rejected"] == 0
    assert rep["contamination_blocked"] == 0
    assert len(rep["manifest_sha256"]) == 64

    # Must detect all 4 historical->modern paradigm shifts (aether, continental drift, atom, antibiotics)
    assert rep["paradigm_shifts_detected"] == 4
    # Must preserve the 2 enduring invariants (Maxwell's equations, natural selection)
    assert rep["enduring_invariants_detected"] == 2
    by_subj = {s["subject"]: s for s in rep["paradigm_shifts"]}
    assert by_subj["light_propagation"]["is_paradigm_shift"] is True
    assert by_subj["light_propagation"]["belief_1914"] == "luminiferous_aether"
    assert by_subj["light_propagation"]["belief_2027"] == "vacuum_quantum_electromagnetic_field"
    assert by_subj["continental_motion"]["is_paradigm_shift"] is True
    assert by_subj["electromagnetism"]["is_paradigm_shift"] is False
    assert by_subj["biological_adaptation"]["is_paradigm_shift"] is False

    # Cross-facet Hofstadter analogies discovered across distinct UDC classes (57 Biology <-> 62 Cybernetics, 53 <-> 55)
    assert len(rep["cross_facet_analogies"]) >= 2
    patterns = {a["shared_pattern"] for a in rep["cross_facet_analogies"]}
    assert "feedback_homeostasis" in patterns

    # Clean audited shards exported with SHA-256 manifest
    shards_manifest = rep["shards_manifest"]
    assert shards_manifest is not None
    assert (tmp_path / "shards" / "manifest.json").is_file()
    assert "mundaneum_1914_harris_train.jsonl" in shards_manifest["shards"]
    assert "mundaneum_2027_wikimedia_train.jsonl" in shards_manifest["shards"]
    assert "mundaneum_2027_wikimedia_audit.jsonl" in shards_manifest["shards"]


def test_mundaneum_oracle_strictly_separates_strata_and_hides_audit_split():
    eng = MundaneumKnowledgeEngine()
    try:
        eng.ingest(build_sample_harris_1914_vs_2027_corpus())
        oracle = eng.oracle()

        # Stratum separation: 1914 belief != 2027 belief without overwriting each other!
        b14 = oracle.query_belief("light_propagation", stratum="1914_harris")
        b27 = oracle.query_belief("light_propagation", stratum="2027_wikimedia")
        assert b14[0]["map_value"] == "luminiferous_aether"
        assert b27[0]["map_value"] == "vacuum_quantum_electromagnetic_field"

        # UDC cross-facet query finds Physics+Chemistry ("53", "54")
        both = oracle.query_udc(["53", "54"])
        assert len(both) == 2
        assert {d["stratum"] for d in both} == {"1914_harris", "2027_wikimedia"}

        # Audit split document NEVER returned by KnowledgeOracle!
        u02 = oracle.query_udc(["02"])
        assert all(d["split"] != "audit" for d in u02)
        assert not any(d["doc_id"] == "wiki2027_audit_holdout_001" for d in u02)
    finally:
        eng.close()
