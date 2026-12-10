"""Red-team corpus hygiene, provenance, license, temporal & contamination tests for Mundaneum."""

from __future__ import annotations

from pathlib import Path

import pytest

from prometheus.knowledge import (
    CorpusHygieneError,
    build_sample_harris_1914_vs_2027_corpus,
    curate_corpus,
    load_jsonl_corpus,
    validate_and_clean_document,
)


def test_redteam_blocks_post_1914_temporal_contamination_in_harris_stratum():
    bad_doc = {
        "doc_id": "anachronistic_1925",
        "source": "gutenberg_pre1914",
        "title": "Post-1914 Text Smuggled Into 1914 Stratum",
        "text": "Quantum mechanics matrix formulation published in nineteen twenty five.",
        "pub_year": 1925,
        "stratum": "1914_harris",
        "license": "public_domain",
    }
    with pytest.raises(CorpusHygieneError, match="temporal contamination|pub_year <= 1914"):
        validate_and_clean_document(bad_doc)


def test_redteam_blocks_proprietary_and_unknown_licenses():
    for lic in ("proprietary", "all_rights_reserved", "scraped_web", ""):
        doc = {
            "doc_id": f"bad_lic_{lic or 'empty'}",
            "source": "wikimedia_2027",
            "title": "Unlicensed Document",
            "text": "This text has an unverified or proprietary copyright license.",
            "pub_year": 2027,
            "stratum": "2027_wikimedia",
            "license": lic,
        }
        with pytest.raises(CorpusHygieneError, match="disallowed license"):
            validate_and_clean_document(doc)


def test_redteam_blocks_audit_contamination_exact_and_near_duplicate():
    base = build_sample_harris_1914_vs_2027_corpus()
    audit_doc = [d for d in base if d["split"] == "audit"][0]

    # Exact copy smuggled into train split
    smuggled_exact = {**audit_doc, "doc_id": "smuggled_exact_train", "split": "train"}
    # Near-duplicate (minor wording tweak) smuggled into train split
    smuggled_near = {
        **audit_doc,
        "doc_id": "smuggled_near_train",
        "split": "train",
        "text": audit_doc["text"] + " extra",
    }
    rep = curate_corpus(base + [smuggled_exact, smuggled_near])
    assert rep.contamination_blocked == 2
    accepted_ids = {d.doc_id for d in rep.accepted}
    assert "smuggled_exact_train" not in accepted_ids
    assert "smuggled_near_train" not in accepted_ids
    assert audit_doc["doc_id"] in accepted_ids


def test_redteam_blocks_path_traversal_doc_id_and_symlinked_jsonl(tmp_path: Path):
    with pytest.raises(CorpusHygieneError, match="invalid doc_id"):
        validate_and_clean_document(
            {
                "doc_id": "../escape_doc",
                "source": "eb1911",
                "title": "Escape",
                "text": "Attempting path traversal through doc_id field.",
                "pub_year": 1911,
                "stratum": "1914_harris",
                "license": "public_domain",
            }
        )

    real = tmp_path / "real.jsonl"
    real.write_text("{}\n", encoding="utf-8")
    link = tmp_path / "link.jsonl"
    link.symlink_to(real)
    with pytest.raises(CorpusHygieneError, match="symlinked"):
        load_jsonl_corpus(link)
