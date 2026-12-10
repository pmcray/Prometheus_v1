"""Clean-corpus Mundaneum Knowledge & Provenance Engine (EB1911 + UDC + Pre-1914 Gutenberg + 2027 Wikimedia)."""

from .engine import (
    KnowledgeOracle,
    MundaneumKnowledgeEngine,
    build_sample_harris_1914_vs_2027_corpus,
    run_mundaneum_benchmark,
)
from .provenance import (
    ALLOWED_OPEN_LICENSES,
    ALLOWED_SOURCES,
    ALLOWED_SPLITS,
    ALLOWED_STRATA,
    CorpusHygieneError,
    HygieneReport,
    SourceDocument,
    canonical_text_sha256,
    curate_corpus,
    load_jsonl_corpus,
    strip_gutenberg_boilerplate,
    validate_and_clean_document,
)
from .strata import (
    CrossFacetAnalogy,
    KnowledgeClaim,
    ParadigmShiftReport,
    TemporalStratumEngine,
)
from .udc import (
    UDC_MAIN_CLASSES,
    UDC_SUBCLASSES,
    MundaneumIndex,
    ParsedUDCFacet,
    classify_udc,
    parse_udc_facet,
)

__all__ = [
    "ALLOWED_OPEN_LICENSES",
    "ALLOWED_SOURCES",
    "ALLOWED_SPLITS",
    "ALLOWED_STRATA",
    "CorpusHygieneError",
    "CrossFacetAnalogy",
    "HygieneReport",
    "KnowledgeClaim",
    "KnowledgeOracle",
    "MundaneumIndex",
    "MundaneumKnowledgeEngine",
    "ParadigmShiftReport",
    "ParsedUDCFacet",
    "SourceDocument",
    "TemporalStratumEngine",
    "UDC_MAIN_CLASSES",
    "UDC_SUBCLASSES",
    "build_sample_harris_1914_vs_2027_corpus",
    "canonical_text_sha256",
    "classify_udc",
    "curate_corpus",
    "load_jsonl_corpus",
    "parse_udc_facet",
    "run_mundaneum_benchmark",
    "strip_gutenberg_boilerplate",
    "validate_and_clean_document",
]
