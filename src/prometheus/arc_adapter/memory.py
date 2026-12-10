"""Hofstadter colour-invariant structural analogy & Good's MDL motif memory for ARC-AGI.

Extracts colour-agnostic, scale-aware structural signatures from ARC training
pairs and compresses solved program skeletons (``ops`` tuples) into reusable
analogical motifs so novel ARC tasks recall high-prior program structures first.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from .blanket import ArcPair
from .dsl import connected_components


def _cosine(a: Sequence[float], b: Sequence[float]) -> float:
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def extract_arc_structural_signature(pairs: Sequence[ArcPair]) -> tuple[float, ...]:
    """Extract an 11-D colour-invariant structural signature from ARC training pairs.

    Features capture shape ratios, transposition, non-zero pixel preservation,
    colour-cardinality preservation, object/component counts, and symmetry/gravity
    shifts without depending on specific RGB colour IDs.
    """
    if not pairs:
        return (0.0,) * 11

    feats = [0.0] * 11
    for p in pairs:
        hi, wi = len(p.input), len(p.input[0])
        ho, wo = len(p.output), len(p.output[0])
        nz_in = sum(1 for row in p.input for v in row if v != 0)
        nz_out = sum(1 for row in p.output for v in row if v != 0)
        c_in = len({v for row in p.input for v in row if v != 0})
        c_out = len({v for row in p.output for v in row if v != 0})
        comp_in = len(connected_components(p.input))
        comp_out = len(connected_components(p.output))

        same_shape = 1.0 if (hi == ho and wi == wo) else 0.0
        swapped_shape = 1.0 if (hi == wo and wi == ho and hi != wi) else 0.0
        shrunk = 1.0 if (ho < hi or wo < wi) else 0.0
        grown = 1.0 if (ho > hi or wo > wi) else 0.0
        nz_ratio = min(4.0, nz_out / max(1, nz_in))
        color_ratio = min(3.0, c_out / max(1, c_in))
        color_set_changed = 1.0 if (
            {v for row in p.input for v in row if v != 0}
            != {v for row in p.output for v in row if v != 0}
        ) else 0.0
        comp_ratio = min(3.0, comp_out / max(1, comp_in))
        # Horizontal mirror symmetry of output
        sym_h = (
            1.0
            if all(row == tuple(reversed(row)) for row in p.output)
            else 0.0
        )
        # Bottom-row density increase (gravity cue)
        bot_in = sum(1 for v in p.input[-1] if v != 0) / max(1, wi)
        bot_out = sum(1 for v in p.output[-1] if v != 0) / max(1, wo)
        bot_shift = max(0.0, bot_out - bot_in)
        # Multi-component input flag
        multi_comp = 1.0 if comp_in >= 2 else 0.0

        vec = (
            same_shape,
            swapped_shape,
            shrunk,
            grown,
            nz_ratio,
            color_ratio,
            color_set_changed,
            comp_ratio,
            sym_h,
            bot_shift,
            multi_comp,
        )
        for i, val in enumerate(vec):
            feats[i] += val

    n = float(len(pairs))
    return tuple(round(v / n, 4) for v in feats)


@dataclass
class ArcMotif:
    motif_id: str
    ops: tuple[str, ...]
    signature: tuple[float, ...]
    support: int = 1
    mean_mdl_bits: float = 5.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "motif_id": self.motif_id,
            "ops": list(self.ops),
            "signature": list(self.signature),
            "support": self.support,
            "mean_mdl_bits": round(self.mean_mdl_bits, 4),
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ArcMotif":
        return cls(
            motif_id=str(raw["motif_id"]),
            ops=tuple(str(x) for x in raw.get("ops", ())),
            signature=tuple(float(x) for x in raw.get("signature", ())),
            support=int(raw.get("support", 1)),
            mean_mdl_bits=float(raw.get("mean_mdl_bits", 5.0)),
        )


class ArcAnalogyMemory:
    """MDL-compressed structural analogy library for ARC-AGI program transfer."""

    def __init__(self, *, merge_similarity: float = 0.92, max_motifs: int = 64) -> None:
        self.merge_similarity = float(merge_similarity)
        self.max_motifs = int(max_motifs)
        self.motifs: list[ArcMotif] = []
        self._next_id: int = 1
        self.total_absorbed: int = 0
        self.total_recalls: int = 0
        self.total_transfer_hits: int = 0

    def absorb(
        self,
        *,
        ops: Sequence[str],
        signature: Sequence[float],
        mdl_bits: float,
    ) -> str:
        """Compress a verified solution skeleton into MDL motif memory."""
        ops_t = tuple(str(x) for x in ops)
        sig_t = tuple(float(x) for x in signature)
        self.total_absorbed += 1
        for m in self.motifs:
            if m.ops == ops_t and _cosine(m.signature, sig_t) >= self.merge_similarity:
                w = m.support
                m.signature = tuple(
                    round((m.signature[i] * w + sig_t[i]) / (w + 1), 4)
                    for i in range(len(sig_t))
                )
                m.mean_mdl_bits = (m.mean_mdl_bits * w + float(mdl_bits)) / (w + 1)
                m.support += 1
                return "merge"

        motif = ArcMotif(
            motif_id=f"arc_m{self._next_id}",
            ops=ops_t,
            signature=sig_t,
            support=1,
            mean_mdl_bits=float(mdl_bits),
        )
        self._next_id += 1
        self.motifs.append(motif)
        if len(self.motifs) > self.max_motifs:
            self.motifs.sort(key=lambda m: (m.support, -m.mean_mdl_bits), reverse=True)
            self.motifs = self.motifs[: self.max_motifs]
        return "spawn"

    def recall(
        self,
        signature: Sequence[float],
        *,
        top_k: int = 6,
        min_similarity: float = 0.65,
    ) -> list[tuple[tuple[str, ...], float]]:
        """Recall ranked analogous program skeletons ``[(ops, similarity), ...]``."""
        self.total_recalls += 1
        scored: list[tuple[tuple[str, ...], float, int]] = []
        for m in self.motifs:
            sim = _cosine(m.signature, signature)
            if sim >= min_similarity:
                scored.append((m.ops, round(sim, 4), m.support))
        scored.sort(key=lambda t: (t[1], t[2]), reverse=True)
        seen: set[tuple[str, ...]] = set()
        out: list[tuple[tuple[str, ...], float]] = []
        for ops, sim, _sup in scored:
            if ops not in seen:
                seen.add(ops)
                out.append((ops, sim))
                if len(out) >= top_k:
                    break
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "total_absorbed": self.total_absorbed,
            "total_recalls": self.total_recalls,
            "total_transfer_hits": self.total_transfer_hits,
            "motifs": [m.to_dict() for m in self.motifs],
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ArcAnalogyMemory":
        mem = cls()
        mem._next_id = int(raw.get("next_id", 1))
        mem.total_absorbed = int(raw.get("total_absorbed", 0))
        mem.total_recalls = int(raw.get("total_recalls", 0))
        mem.total_transfer_hits = int(raw.get("total_transfer_hits", 0))
        mem.motifs = [ArcMotif.from_dict(m) for m in raw.get("motifs", [])]
        return mem

    def save(self, path: Path | str) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")


__all__ = [
    "ArcAnalogyMemory",
    "ArcMotif",
    "extract_arc_structural_signature",
]
