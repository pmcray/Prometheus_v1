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
    n = min(len(a), len(b))
    if n == 0:
        return 0.0
    a_s, b_s = a[:n], b[:n]
    na = math.sqrt(sum(x * x for x in a_s))
    nb = math.sqrt(sum(y * y for y in b_s))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return sum(x * y for x, y in zip(a_s, b_s, strict=False)) / (na * nb)


def extract_arc_structural_signature(pairs: Sequence[ArcPair]) -> tuple[float, ...]:
    """Extract a 16-D colour-invariant structural signature from ARC training pairs.

    Features capture shape ratios, transposition, integer scale/shrink factors,
    divider lines, non-zero pixel preservation, colour-cardinality preservation,
    object/component counts, symmetry/gravity shifts, and background non-zero cues
    without depending on specific RGB colour IDs.
    """
    if not pairs:
        return (0.0,) * 16

    feats = [0.0] * 16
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
        sym_h = (
            1.0
            if all(row == tuple(reversed(row)) for row in p.output)
            else 0.0
        )
        bot_in = sum(1 for v in p.input[-1] if v != 0) / max(1, wi)
        bot_out = sum(1 for v in p.output[-1] if v != 0) / max(1, wo)
        bot_shift = max(0.0, bot_out - bot_in)
        multi_comp = 1.0 if comp_in >= 2 else 0.0
        # 5 new structural-invariant cues for Phase 4 Wake-Sleep transfer:
        has_div_h = 1.0 if any(len(set(p.input[r])) == 1 and p.input[r][0] != 0 for r in range(1, hi - 1)) else 0.0
        has_div_v = 1.0 if any(len({p.input[r][c] for r in range(hi)}) == 1 and p.input[0][c] != 0 for c in range(1, wi - 1)) else 0.0
        int_scale = 1.0 if (ho >= hi and wo >= wi and ho % hi == 0 and wo % wi == 0 and (ho > hi or wo > wi)) else 0.0
        int_shrink = 1.0 if (hi >= ho and wi >= wo and hi % ho == 0 and wi % wo == 0 and (hi > ho or wi > wo)) else 0.0
        sym_v = 1.0 if (p.output == tuple(reversed(p.output))) else 0.0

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
            has_div_h,
            has_div_v,
            int_scale,
            int_shrink,
            sym_v,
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

    def __init__(self, *, merge_similarity: float = 0.92, max_motifs: int = 128) -> None:
        self.merge_similarity = float(merge_similarity)
        self.max_motifs = int(max_motifs)
        self.motifs: list[ArcMotif] = []
        self.learned_macros: list[tuple[str, ...]] = []
        self.learned_macro_signatures: dict[tuple[str, ...], tuple[float, ...]] = {}
        self.learned_macro_support: dict[tuple[str, ...], float] = {}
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

    def sleep_compress(self) -> dict[str, Any]:
        """DreamCoder-style Wake-Sleep Good's MDL abstraction pass.

        Merges near-identical program skeletons across similar structural clusters
        and computes total MDL description bits saved by reusing high-support
        program macros across the training corpus.
        """
        before = len(self.motifs)
        merged_count = 0
        consolidated: list[ArcMotif] = []
        for m in sorted(self.motifs, key=lambda x: (-x.support, x.mean_mdl_bits)):
            did_merge = False
            for c in consolidated:
                if c.ops == m.ops and _cosine(c.signature, m.signature) >= max(0.75, self.merge_similarity - 0.12):
                    w1, w2 = c.support, m.support
                    c.signature = tuple(
                        round((c.signature[i] * w1 + m.signature[i] * w2) / (w1 + w2), 4)
                        for i in range(min(len(c.signature), len(m.signature)))
                    )
                    c.mean_mdl_bits = (c.mean_mdl_bits * w1 + m.mean_mdl_bits * w2) / (w1 + w2)
                    c.support = w1 + w2
                    did_merge = True
                    merged_count += 1
                    break
            if not did_merge:
                consolidated.append(m)
        self.motifs = consolidated[: self.max_motifs]
        # Extract reusable multi-step macro abstractions (DreamCoder sleep library compression)
        # along with support-weighted structural signatures so macro recall is Friston-gated
        # to structurally compatible tasks rather than expanding search blindly.
        macro_scores: dict[tuple[str, ...], float] = {}
        macro_sig_acc: dict[tuple[str, ...], list[float]] = {}
        macro_sig_w: dict[tuple[str, ...], float] = {}

        def _add_macro(sub_ops: tuple[str, ...], weight: float, sig: tuple[float, ...]) -> None:
            macro_scores[sub_ops] = macro_scores.get(sub_ops, 0.0) + weight
            if sig:
                acc = macro_sig_acc.get(sub_ops)
                if acc is None:
                    macro_sig_acc[sub_ops] = [v * weight for v in sig]
                    macro_sig_w[sub_ops] = weight
                else:
                    n = min(len(acc), len(sig))
                    for j in range(n):
                        acc[j] += sig[j] * weight
                    macro_sig_w[sub_ops] += weight

        for m in self.motifs:
            if len(m.ops) >= 2:
                _add_macro(m.ops, m.support * (1.0 + 0.5 * len(m.ops)), m.signature)
            # Also extract frequent 2-op contiguous subchains from depth-3+ programs
            if len(m.ops) >= 3:
                for i in range(len(m.ops) - 1):
                    _add_macro(m.ops[i : i + 2], 0.8 * m.support, m.signature)

        ranked_macros = sorted(macro_scores.items(), key=lambda kv: (-kv[1], len(kv[0])))[:24]
        self.learned_macros = [ops for ops, _sc in ranked_macros]
        self.learned_macro_signatures = {}
        self.learned_macro_support = {}
        for ops, sc in ranked_macros:
            self.learned_macro_support[ops] = round(sc, 4)
            w = macro_sig_w.get(ops, 0.0)
            acc = macro_sig_acc.get(ops)
            if acc and w > 1e-9:
                self.learned_macro_signatures[ops] = tuple(round(v / w, 4) for v in acc)
        # MDL savings: each reused occurrence (support - 1) saves ~log2(|DSL|) bits of search code
        reused = sum(max(0, m.support - 1) for m in self.motifs)
        mdl_bits_saved = round(sum(max(0, m.support - 1) * max(2.0, m.mean_mdl_bits * 0.45) for m in self.motifs), 2)
        return {
            "motifs_before": before,
            "motifs_after": len(self.motifs),
            "merged_in_sleep": merged_count,
            "learned_macros": len(self.learned_macros),
            "reused_macro_instances": reused,
            "mdl_bits_saved": mdl_bits_saved,
        }

    def recall_macros(
        self,
        signature: Sequence[float],
        *,
        top_k: int = 4,
        min_similarity: float = 0.72,
    ) -> list[tuple[tuple[str, ...], float]]:
        """Recall DreamCoder sleep macros gated by structural signature similarity & support."""
        if not self.learned_macros:
            return []
        scored: list[tuple[tuple[str, ...], float, float]] = []
        for ops in self.learned_macros:
            msig = self.learned_macro_signatures.get(ops)
            if msig is None:
                # Backward-compat fallback when loading older checkpoints without macro signatures
                matching_sims = [
                    _cosine(m.signature, signature)
                    for m in self.motifs
                    if m.ops == ops or (len(ops) == 2 and len(m.ops) >= 2 and ops == m.ops[:2])
                ]
                sim = max(matching_sims) if matching_sims else 0.0
            else:
                sim = _cosine(msig, signature)
            if sim >= min_similarity:
                sup = self.learned_macro_support.get(ops, 1.0)
                scored.append((ops, round(sim, 4), sim * math.log1p(1.0 + sup)))
        scored.sort(key=lambda t: (t[2], t[1]), reverse=True)
        return [(ops, sim) for ops, sim, _w in scored[: max(1, int(top_k))]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "next_id": self._next_id,
            "total_absorbed": self.total_absorbed,
            "total_recalls": self.total_recalls,
            "total_transfer_hits": self.total_transfer_hits,
            "motifs": [m.to_dict() for m in self.motifs],
            "learned_macros": [list(ops) for ops in self.learned_macros],
            "learned_macro_signatures": {
                " -> ".join(ops): list(sig) for ops, sig in self.learned_macro_signatures.items()
            },
            "learned_macro_support": {
                " -> ".join(ops): sup for ops, sup in self.learned_macro_support.items()
            },
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ArcAnalogyMemory":
        mem = cls()
        mem._next_id = int(raw.get("next_id", 1))
        mem.total_absorbed = int(raw.get("total_absorbed", 0))
        mem.total_recalls = int(raw.get("total_recalls", 0))
        mem.total_transfer_hits = int(raw.get("total_transfer_hits", 0))
        mem.motifs = [ArcMotif.from_dict(m) for m in raw.get("motifs", [])]
        mem.learned_macros = [tuple(str(x) for x in ops) for ops in raw.get("learned_macros", ())]
        raw_sigs = raw.get("learned_macro_signatures") or {}
        if isinstance(raw_sigs, dict):
            for k, v in raw_sigs.items():
                ops_t = tuple(s.strip() for s in str(k).split(" -> ") if s.strip())
                if ops_t and isinstance(v, list):
                    mem.learned_macro_signatures[ops_t] = tuple(float(x) for x in v)
        raw_sup = raw.get("learned_macro_support") or {}
        if isinstance(raw_sup, dict):
            for k, v in raw_sup.items():
                ops_t = tuple(s.strip() for s in str(k).split(" -> ") if s.strip())
                if ops_t:
                    mem.learned_macro_support[ops_t] = float(v)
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
