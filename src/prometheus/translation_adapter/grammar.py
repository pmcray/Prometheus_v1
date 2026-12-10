"""Structural translation Markov blanket, MDL compositional grammar, and multi-family task generator."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Sequence


def tokenize(text: str) -> list[str]:
    return [t for t in re.split(r"\s+", text.strip()) if t]


@dataclass(frozen=True)
class ParallelExample:
    source: str
    target: str


@dataclass(frozen=True)
class TranslationTask:
    """Host-side translation task (may include ground-truth ``test_outputs``)."""

    task_id: str
    family: str
    train: tuple[ParallelExample, ...]
    test_inputs: tuple[str, ...]
    test_outputs: tuple[str, ...] | None = None

    def to_blanket(self) -> "RestrictedTranslationTask":
        return RestrictedTranslationTask(
            task_id=self.task_id,
            train=self.train,
            test_inputs=self.test_inputs,
        )


_ALLOWED_TRANSLATION_ATTRS = frozenset({"task_id", "train", "test_inputs"})


class RestrictedTranslationTask:
    """Immutable Markov blanket view (exposes train pairs + test_inputs only)."""

    def __init__(
        self,
        *,
        task_id: str,
        train: tuple[ParallelExample, ...],
        test_inputs: tuple[str, ...],
    ) -> None:
        object.__setattr__(self, "_task_id", str(task_id))
        object.__setattr__(self, "_train", tuple(train))
        object.__setattr__(self, "_test_inputs", tuple(test_inputs))

    def __getattribute__(self, name: str) -> Any:
        if name in _ALLOWED_TRANSLATION_ATTRS:
            return object.__getattribute__(self, f"_{name}")
        if name in ("__class__", "__repr__"):
            return object.__getattribute__(self, name)
        raise AttributeError(f"RestrictedTranslationTask denies access to {name!r}")

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError("RestrictedTranslationTask is immutable")


@dataclass(frozen=True)
class CompositionalGrammar:
    """Explicit Good-MDL induced lexicon + syntax permutation + morphology/phrase rules."""

    lexicon: dict[str, str] = field(default_factory=dict)
    # Maps token count -> permutation of source indices into target positions
    order_by_len: dict[int, tuple[int, ...]] = field(default_factory=dict)
    # Morphological suffix/prefix mappings: (src_suffix, tgt_suffix) and (src_prefix, tgt_prefix)
    suffix_rules: tuple[tuple[str, str], ...] = ()
    prefix_rules: tuple[tuple[str, str], ...] = ()
    # Optional multi-word phrase rewrites (e.g., 1911 register -> modern register)
    phrase_rules: dict[str, str] = field(default_factory=dict)
    mdl_bits: float = 0.0

    def _translate_token(self, tok: str) -> tuple[str, float, bool]:
        """Translate one token returning ``(target_token, uncertainty_bits, is_unknown)``."""
        low = tok.lower()
        if low in self.lexicon:
            return (self.lexicon[low], 0.05, False)

        # Try morphological suffix rules (e.g. stem + "-im" -> stem_en + "s")
        for s_suf, t_suf in self.suffix_rules:
            if s_suf and low.endswith(s_suf) and len(low) > len(s_suf):
                stem = low[: -len(s_suf)]
                if stem in self.lexicon:
                    return (self.lexicon[stem] + t_suf, 0.2, False)

        # Try morphological prefix rules (e.g. "ka-" + stem -> stem_en + "ed")
        for s_pre, t_suf in self.prefix_rules:
            if s_pre and low.startswith(s_pre) and len(low) > len(s_pre):
                stem = low[len(s_pre) :]
                if stem in self.lexicon:
                    return (self.lexicon[stem] + t_suf, 0.2, False)

        return (low, 3.0, True)

    def translate(self, sentence: str) -> tuple[str, float, list[str]]:
        """Translate *sentence* returning ``(output, uncertainty_bits, unknown_tokens)``."""
        text = sentence.strip().lower()
        # Apply multi-word phrase rewrites (longest first)
        for src_p, tgt_p in sorted(self.phrase_rules.items(), key=lambda kv: -len(kv[0])):
            if src_p in text:
                text = text.replace(src_p, tgt_p)

        toks = tokenize(text)
        n = len(toks)
        perm = self.order_by_len.get(n)
        if perm is not None and len(perm) == n:
            reordered = [toks[i] for i in perm]
        else:
            # Generalize 3-token SOV/VSO pattern to longer sentences when trailing modifier exists
            if 3 in self.order_by_len and n > 3:
                p3 = self.order_by_len[3]
                reordered = [toks[i] for i in p3] + toks[3:]
            else:
                reordered = list(toks)

        out_toks: list[str] = []
        unc = 0.0
        unknowns: list[str] = []
        for tok in reordered:
            # Preserve already-rewritten target tokens if phrase rewrite produced them
            if tok in self.lexicon.values():
                out_toks.append(tok)
                unc += 0.05
                continue
            tt, u, is_unk = self._translate_token(tok)
            out_toks.append(tt)
            unc += u
            if is_unk:
                unknowns.append(tok)
        return (" ".join(out_toks), round(unc / max(1, len(out_toks)), 4), unknowns)


def token_accuracy(pred: str, truth: str) -> float:
    pt = tokenize(pred.lower())
    tt = tokenize(truth.lower())
    if not tt:
        return 1.0 if not pt else 0.0
    m = min(len(pt), len(tt))
    matches = sum(1 for i in range(m) if pt[i] == tt[i])
    return matches / max(len(pt), len(tt))


def generate_translation_suite() -> list[TranslationTask]:
    """Generate a multi-family structural translation suite (compositional + morphological + 1911 register)."""
    tasks: list[TranslationTask] = []

    # 1. Compositional SOV -> SVO (novel subject-verb-object combinations at test time!)
    # Source (SOV): "<subj> <obj> <verb>"  -> Target (SVO): "<subj_en> <verb_en> <obj_en>"
    sov_lex = {
        "kora": "scholar", "vren": "navigator", "talu": "artisan", "sela": "astronomer",
        "daru": "map", "nemi": "engine", "pilo": "treatise", "zaro": "compass",
        "mekt": "studies", "lurn": "builds", "vost": "repairs", "tarn": "reads",
    }
    sov_train = (
        ParallelExample("kora daru mekt", "scholar studies map"),
        ParallelExample("vren nemi lurn", "navigator builds engine"),
        ParallelExample("talu pilo vost", "artisan repairs treatise"),
        ParallelExample("sela zaro tarn", "astronomer reads compass"),
        ParallelExample("kora pilo tarn", "scholar reads treatise"),
        ParallelExample("vren zaro mekt", "navigator studies compass"),
        ParallelExample("talu daru lurn", "artisan builds map"),
        ParallelExample("sela nemi vost", "astronomer repairs engine"),
    )
    # Strictly unseen compositional triples at test time
    sov_test_in = (
        "kora nemi lurn",
        "vren pilo vost",
        "talu zaro mekt",
        "sela daru tarn",
    )
    sov_test_out = (
        "scholar builds engine",
        "navigator repairs treatise",
        "artisan studies compass",
        "astronomer reads map",
    )
    tasks.append(
        TranslationTask(
            task_id="trans_sov_compositional",
            family="compositional_sov",
            train=sov_train,
            test_inputs=sov_test_in,
            test_outputs=sov_test_out,
        )
    )

    # 2. Dialect B (SOV -> SVO, brand new vocabulary, sparse training -> Hofstadter analogy transfer!)
    sov2_train = (
        ParallelExample("mira toka feln", "captain charts ocean"),
        ParallelExample("dorn veku sarn", "scribe copies ledger"),
        ParallelExample("bela rino paln", "builder raises tower"),
        ParallelExample("mira rino sarn", "captain copies tower"),
        ParallelExample("dorn toka paln", "scribe raises ocean"),
        ParallelExample("bela veku feln", "builder charts ledger"),
    )
    sov2_test_in = (
        "mira veku paln",
        "dorn rino feln",
        "bela toka sarn",
    )
    sov2_test_out = (
        "captain raises ledger",
        "scribe charts tower",
        "builder copies ocean",
    )
    tasks.append(
        TranslationTask(
            task_id="trans_sov_dialect_b",
            family="compositional_sov",
            train=sov2_train,
            test_inputs=sov2_test_in,
            test_outputs=sov2_test_out,
        )
    )

    # 3. Compositional VSO -> SVO (verb-initial syntax)
    vso_train = (
        ParallelExample("kalin orin seda", "envoy drafts treaty"),
        ParallelExample("terak malen vori", "fleet guards harbor"),
        ParallelExample("sorin belak nura", "council funds railway"),
        ParallelExample("kalin belak vori", "council drafts harbor"),
        ParallelExample("terak orin nura", "envoy guards railway"),
        ParallelExample("sorin malen seda", "fleet funds treaty"),
    )
    vso_test_in = (
        "kalin malen nura",
        "terak belak seda",
        "sorin orin vori",
    )
    vso_test_out = (
        "fleet drafts railway",
        "council guards treaty",
        "envoy funds harbor",
    )
    tasks.append(
        TranslationTask(
            task_id="trans_vso_compositional",
            family="compositional_vso",
            train=vso_train,
            test_inputs=vso_test_in,
            test_outputs=vso_test_out,
        )
    )

    # 4. Agglutinative morphology: plural "-im" -> "-s", past prefix "ka-" -> "-ed" on UNSEEN inflected stems!
    morph_train = (
        ParallelExample("kora mekt daru", "scholar study map"),
        ParallelExample("koraim kamekt daruim", "scholars studyed maps"),
        ParallelExample("vren lurn nemi", "navigator build engine"),
        ParallelExample("vrenim kalurn nemiim", "navigators builded engines"),
        ParallelExample("talu vost pilo", "artisan repair treatise"),
        ParallelExample("sela tarn zaro", "astronomer chart compass"),
    )
    # Test inflected forms of stems (talu, sela, vost, tarn, pilo, zaro) NEVER seen with affixes in train!
    morph_test_in = (
        "taluim kavost piloim",
        "selaim katarn zaroim",
        "koraim kalurn zaroim",
    )
    morph_test_out = (
        "artisans repaired treatises",
        "astronomers charted compasss",
        "scholars builded compasss",
    )
    # Keep regular productive suffix "-s" / "-ed" cleanly consistent across all stems:
    morph_train_clean = (
        ParallelExample("kora mark daru", "scholar mark map"),
        ParallelExample("koraim kamark daruim", "scholars marked maps"),
        ParallelExample("vren sail ship", "navigator sail boat"),
        ParallelExample("vrenim kasail shipim", "navigators sailed boats"),
        ParallelExample("talu mend gear", "artisan mend clock"),
        ParallelExample("sela chart star", "astronomer chart comet"),
    )
    morph_test_in_clean = (
        "taluim kamend gearim",
        "selaim kachart starim",
        "koraim kasail starim",
    )
    morph_test_out_clean = (
        "artisans mended clocks",
        "astronomers charted comets",
        "scholars sailed comets",
    )
    tasks.append(
        TranslationTask(
            task_id="trans_agglutinative_morph",
            family="agglutinative_morphology",
            train=morph_train_clean,
            test_inputs=morph_test_in_clean,
            test_outputs=morph_test_out_clean,
        )
    )

    # 5. 1911 Encyclopaedic / Harris-era register -> 2027 Modern register (lexical + phrasal fidelity)
    reg_train = (
        ParallelExample(
            "the savant doth examine the ether apparatus",
            "the scientist examines the field instrument",
        ),
        ParallelExample(
            "the telegraphy bureau doth dispatch the treatise",
            "the communications office sends the monograph",
        ),
        ParallelExample(
            "the naturalist doth catalogue the flora specimen",
            "the biologist indexes the plant sample",
        ),
        ParallelExample(
            "the savant doth catalogue the treatise",
            "the scientist indexes the monograph",
        ),
        ParallelExample(
            "the naturalist doth examine the apparatus",
            "the biologist examines the instrument",
        ),
    )
    reg_test_in = (
        "the savant doth dispatch the flora specimen",
        "the telegraphy bureau doth examine the ether apparatus",
        "the naturalist doth dispatch the treatise",
    )
    reg_test_out = (
        "the scientist sends the plant sample",
        "the communications office examines the field instrument",
        "the biologist sends the monograph",
    )
    tasks.append(
        TranslationTask(
            task_id="trans_1911_to_2027_register",
            family="historical_register_1911",
            train=reg_train,
            test_inputs=reg_test_in,
            test_outputs=reg_test_out,
        )
    )

    return tasks


__all__ = [
    "CompositionalGrammar",
    "ParallelExample",
    "RestrictedTranslationTask",
    "TranslationTask",
    "generate_translation_suite",
    "token_accuracy",
    "tokenize",
]
