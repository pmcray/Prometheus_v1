"""Paul Otlet's Mundaneum Universal Decimal Classification (UDC) faceted index.

Implements hierarchical UDC main classes ``0``–``9``, colon-faceted cross-domain
combinations (e.g., ``53:93:1911`` = Physics : History : 1911), automatic UDC
classification for untagged passages, and a fast local SQLite faceted index.
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .provenance import SourceDocument

UDC_MAIN_CLASSES: dict[str, str] = {
    "0": "Generalities, Information, Computing & Knowledge Organization",
    "1": "Philosophy & Psychology",
    "2": "Religion & Theology",
    "3": "Social Sciences, Law & Economics",
    "5": "Mathematics & Natural Sciences",
    "6": "Applied Sciences, Medicine & Technology",
    "7": "The Arts, Architecture & Games",
    "8": "Language, Linguistics & Literature",
    "9": "Geography, Biography & History",
}

UDC_SUBCLASSES: dict[str, str] = {
    "004": "Computer Science & Computing",
    "02": "Librarianship, Mundaneum & Universal Documentation",
    "16": "Logic & Epistemology",
    "32": "Politics & Governance",
    "33": "Economics",
    "51": "Mathematics",
    "52": "Astronomy & Astrophysics",
    "53": "Physics",
    "54": "Chemistry",
    "55": "Earth Sciences & Geology",
    "57": "Biology & Evolution",
    "61": "Medicine & Physiology",
    "62": "Engineering & Cybernetics",
    "79": "Games & Strategy",
    "81": "Linguistics & Translation",
    "91": "Geography",
    "93": "History",
}

_UDC_KEYWORD_RULES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("004", ("computer", "turing", "transistor", "algorithm", "computing", "transformer", "silicon")),
    ("02", ("mundaneum", "catalogue", "index", "bibliography", "encyclopaedia", "classification", "otlet")),
    ("51", ("theorem", "algebra", "geometry", "calculus", "prime", "group", "axiom")),
    ("52", ("planet", "astronomy", "galaxy", "star", "orbit", "exoplanet", "pluto", "nebula", "cosmos")),
    ("53", ("ether", "relativity", "quantum", "atom", "electron", "electromagnetic", "maxwell", "light", "energy")),
    ("54", ("element", "molecule", "chemical", "periodic", "isotope", "valence")),
    ("55", ("continent", "tectonic", "geology", "earthquake", "crust", "mantle", "drift", "volcano")),
    ("57", ("evolution", "dna", "gene", "cell", "species", "darwin", "natural selection", "biology")),
    ("61", ("medicine", "bacteria", "penicillin", "antibiotic", "vaccine", "germ", "disease", "anatomy")),
    ("62", ("cybernetics", "feedback", "homeostasis", "telegraph", "engine", "railway", "aviation", "radio")),
    ("81", ("grammar", "translation", "morphology", "syntax", "language", "lexicon", "philology")),
    ("93", ("empire", "treaty", "century", "war", "dynasty", "history", "republic", "chronicle")),
)


@dataclass(frozen=True)
class ParsedUDCFacet:
    raw: str
    facets: tuple[str, ...]
    main_classes: tuple[str, ...]
    era_aux: str | None = None


def parse_udc_facet(code: str) -> ParsedUDCFacet:
    """Parse a Mundaneum colon-faceted UDC code (e.g. ``'53:93:1911'`` or ``'551'``)."""
    parts = [p.strip() for p in str(code).split(":") if p.strip()]
    facets: list[str] = []
    era_aux: str | None = None
    for part in parts:
        if re.fullmatch(r"\d{4}", part):
            era_aux = part
        elif re.fullmatch(r"\d+(?:\.\d+)?", part):
            facets.append(part)
    mains = tuple(sorted({f[0] for f in facets if f and f[0] in UDC_MAIN_CLASSES}))
    return ParsedUDCFacet(
        raw=str(code).strip(),
        facets=tuple(facets),
        main_classes=mains,
        era_aux=era_aux,
    )


def classify_udc(title: str, text: str, *, pub_year: int | None = None) -> tuple[str, ...]:
    """Automatically assign top matching UDC subclass codes for untagged documents."""
    hay = f"{title} {text}".lower()
    scores: list[tuple[int, str]] = []
    for code, kws in _UDC_KEYWORD_RULES:
        hits = sum(1 for kw in kws if kw in hay)
        if hits > 0:
            scores.append((hits, code))
    scores.sort(key=lambda t: (-t[0], t[1]))
    if not scores:
        base = "02"
        return (f"{base}:{pub_year}" if pub_year else base,)
    top = [code for _h, code in scores[:2]]
    if len(top) == 2:
        combined = f"{top[0]}:{top[1]}"
        if pub_year:
            combined = f"{combined}:{pub_year}"
        return (top[0], top[1], combined)
    return (top[0], f"{top[0]}:{pub_year}" if pub_year else top[0])


class MundaneumIndex:
    """Local SQLite-backed Paul Otlet Mundaneum UDC faceted document index."""

    def __init__(self, db_path: Path | str = ":memory:") -> None:
        self.db_path = str(db_path)
        self._conn = sqlite3.connect(self.db_path)
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    def _init_schema(self) -> None:
        self._conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                doc_id TEXT PRIMARY KEY,
                source TEXT NOT NULL,
                title TEXT NOT NULL,
                text TEXT NOT NULL,
                pub_year INTEGER NOT NULL,
                stratum TEXT NOT NULL,
                license TEXT NOT NULL,
                author TEXT NOT NULL,
                language TEXT NOT NULL,
                split TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                udc_json TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS doc_facets (
                doc_id TEXT NOT NULL,
                facet_code TEXT NOT NULL,
                main_class TEXT NOT NULL,
                PRIMARY KEY (doc_id, facet_code),
                FOREIGN KEY (doc_id) REFERENCES documents(doc_id)
            );
            CREATE INDEX IF NOT EXISTS idx_facets_code ON doc_facets(facet_code);
            CREATE INDEX IF NOT EXISTS idx_docs_stratum ON documents(stratum);
            CREATE INDEX IF NOT EXISTS idx_docs_split ON documents(split);
            """
        )
        self._conn.commit()

    def add_document(self, doc: SourceDocument) -> tuple[str, ...]:
        """Index *doc* under its explicit (or auto-classified) Mundaneum UDC facets."""
        codes = doc.udc_codes or classify_udc(doc.title, doc.text, pub_year=doc.pub_year)
        self._conn.execute(
            """
            INSERT OR REPLACE INTO documents
            (doc_id, source, title, text, pub_year, stratum, license, author, language, split, sha256, udc_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                doc.doc_id,
                doc.source,
                doc.title,
                doc.text,
                doc.pub_year,
                doc.stratum,
                doc.license,
                doc.author,
                doc.language,
                doc.split,
                doc.sha256,
                json.dumps(list(codes)),
            ),
        )
        self._conn.execute("DELETE FROM doc_facets WHERE doc_id = ?", (doc.doc_id,))
        atomic_facets: set[str] = set()
        for raw_c in codes:
            parsed = parse_udc_facet(raw_c)
            for f in parsed.facets:
                atomic_facets.add(f)
        for f in sorted(atomic_facets):
            self._conn.execute(
                "INSERT OR IGNORE INTO doc_facets (doc_id, facet_code, main_class) VALUES (?, ?, ?)",
                (doc.doc_id, f, f[0]),
            )
        self._conn.commit()
        return codes

    def query_by_udc(
        self,
        facet_prefixes: Sequence[str],
        *,
        stratum: str | None = None,
        exclude_audit: bool = True,
    ) -> list[dict[str, Any]]:
        """Query documents matching ALL given UDC facet prefixes (Mundaneum cross-facet lookup)."""
        prefixes = [str(p).strip() for p in facet_prefixes if str(p).strip()]
        if not prefixes:
            return []

        clauses = []
        params: list[Any] = []
        for pref in prefixes:
            clauses.append(
                "EXISTS (SELECT 1 FROM doc_facets df WHERE df.doc_id = d.doc_id AND df.facet_code LIKE ?)"
            )
            params.append(f"{pref}%")
        if stratum is not None:
            clauses.append("d.stratum = ?")
            params.append(stratum)
        if exclude_audit:
            clauses.append("d.split != 'audit'")

        sql = (
            "SELECT d.doc_id, d.source, d.title, d.pub_year, d.stratum, d.split, d.udc_json, d.sha256 "
            f"FROM documents d WHERE {' AND '.join(clauses)} ORDER BY d.pub_year, d.doc_id"
        )
        rows = self._conn.execute(sql, params).fetchall()
        return [
            {
                "doc_id": r["doc_id"],
                "source": r["source"],
                "title": r["title"],
                "pub_year": r["pub_year"],
                "stratum": r["stratum"],
                "split": r["split"],
                "udc_codes": json.loads(r["udc_json"]),
                "sha256": r["sha256"],
            }
            for r in rows
        ]

    def facet_distribution(self) -> dict[str, int]:
        rows = self._conn.execute(
            "SELECT main_class, COUNT(DISTINCT doc_id) AS n FROM doc_facets GROUP BY main_class ORDER BY main_class"
        ).fetchall()
        return {str(r["main_class"]): int(r["n"]) for r in rows}

    def close(self) -> None:
        self._conn.close()


__all__ = [
    "MundaneumIndex",
    "ParsedUDCFacet",
    "UDC_MAIN_CLASSES",
    "UDC_SUBCLASSES",
    "classify_udc",
    "parse_udc_facet",
]
