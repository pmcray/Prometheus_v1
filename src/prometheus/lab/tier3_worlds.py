"""Opt-in Hidden-Law Lab v1 Preview: Tier-3 richer algebraic worlds (14 laws).

Strictly isolated from :class:`HiddenLawWorld` and Tier-1 :data:`LAWS` so
``AUDIT_SEEDS 1000-1049`` and ``lean/verified_1000_worlds.json`` remain
byte-for-byte unchanged.

Extends the 8 Tier-1 laws with 6 non-associative, quasigroup, and structural
symmetry laws (14 laws total — ``2^14 = 16,384`` truth assignments, motivating
the scalable :class:`FactoredBayesianBackend` over full joint enumeration):

  9.  ``left_alternative``    : ∀ a b, (a ⋆ a) ⋆ b = a ⋆ (a ⋆ b)
  10. ``right_alternative``   : ∀ a b, (a ⋆ b) ⋆ b = a ⋆ (b ⋆ b)
  11. ``flexible``            : ∀ a b, (a ⋆ b) ⋆ a = a ⋆ (b ⋆ a)
  12. ``medial``              : ∀ a b c d, (a ⋆ b) ⋆ (c ⋆ d) = (a ⋆ c) ⋆ (b ⋆ d)
  13. ``cancellative``        : left and right cancellation (Latin square / quasigroup)
  14. ``f_anti_homomorphism`` : ∀ a b, f(a ⋆ b) = f(b) ⋆ f(a)

Every :class:`Tier3World` subclasses :class:`HiddenLawWorld` so it operates
identically behind :class:`RestrictedWorld` (the immutable Markov blanket) and
supports Lean 4 ground-truth verification on both Lean ``4.34`` and ``4.9``.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from .algebra import (
    MAPS,
    Map,
    Table,
    cyclic,
    max_semilattice,
    random_magma,
    relabel,
    symmetric3,
)
from .laws import LAWS, Law, evaluate_laws
from .lean_layer import (
    _world_defs,
    _world_header,
    _world_theorems,
    verify_lean_source,
)
from .world import SYLLABLES, HiddenLawWorld


# ---------------------------------------------------------------------------
# Tier-3 extra hidden laws (laws 9..14)
# ---------------------------------------------------------------------------

def _left_alternative(op: Table, f: Map) -> bool:
    n = len(op)
    return all(op[op[a][a]][b] == op[a][op[a][b]] for a in range(n) for b in range(n))


def _right_alternative(op: Table, f: Map) -> bool:
    n = len(op)
    return all(op[op[a][b]][b] == op[a][op[b][b]] for a in range(n) for b in range(n))


def _flexible(op: Table, f: Map) -> bool:
    n = len(op)
    return all(op[op[a][b]][a] == op[a][op[b][a]] for a in range(n) for b in range(n))


def _medial(op: Table, f: Map) -> bool:
    n = len(op)
    return all(
        op[op[a][b]][op[c][d]] == op[op[a][c]][op[b][d]]
        for a in range(n)
        for b in range(n)
        for c in range(n)
        for d in range(n)
    )


def _cancellative(op: Table, f: Map) -> bool:
    n = len(op)
    for a in range(n):
        if len(set(op[a])) != n:
            return False
        if len({op[b][a] for b in range(n)}) != n:
            return False
    return True


def _f_anti_homomorphism(op: Table, f: Map) -> bool:
    n = len(op)
    return all(f[op[a][b]] == op[f[b]][f[a]] for a in range(n) for b in range(n))


TIER3_EXTRA_LAWS: tuple[Law, ...] = (
    Law(
        "left_alternative",
        "squaring on the left associates: (a ⋆ a) ⋆ b = a ⋆ (a ⋆ b)",
        "∀ a b : S, (a ⋆ a) ⋆ b = a ⋆ (a ⋆ b)",
        _left_alternative,
    ),
    Law(
        "right_alternative",
        "squaring on the right associates: (a ⋆ b) ⋆ b = a ⋆ (b ⋆ b)",
        "∀ a b : S, (a ⋆ b) ⋆ b = a ⋆ (b ⋆ b)",
        _right_alternative,
    ),
    Law(
        "flexible",
        "middle grouping is symmetric: (a ⋆ b) ⋆ a = a ⋆ (b ⋆ a)",
        "∀ a b : S, (a ⋆ b) ⋆ a = a ⋆ (b ⋆ a)",
        _flexible,
    ),
    Law(
        "medial",
        "entropic interchange holds: (a ⋆ b) ⋆ (c ⋆ d) = (a ⋆ c) ⋆ (b ⋆ d)",
        "∀ a b c d : S, (a ⋆ b) ⋆ (c ⋆ d) = (a ⋆ c) ⋆ (b ⋆ d)",
        _medial,
    ),
    Law(
        "cancellative",
        "both left and right cancellation hold (Latin square / quasigroup)",
        "(∀ a b c : S, a ⋆ b = a ⋆ c → b = c) ∧ (∀ a b c : S, b ⋆ a = c ⋆ a → b = c)",
        _cancellative,
    ),
    Law(
        "f_anti_homomorphism",
        "the transform reverses combination order: f(a ⋆ b) = f(b) ⋆ f(a)",
        "∀ a b : S, f (a ⋆ b) = f b ⋆ f a",
        _f_anti_homomorphism,
    ),
)

TIER3_LAWS: tuple[Law, ...] = LAWS + TIER3_EXTRA_LAWS
TIER3_EXTRA_LAW_NAMES: tuple[str, ...] = tuple(law.name for law in TIER3_EXTRA_LAWS)
TIER3_LAW_NAMES: tuple[str, ...] = tuple(law.name for law in TIER3_LAWS)


def evaluate_tier3_laws(op: Table, f: Map) -> dict[str, bool]:
    """Evaluate all 14 Tier-3 laws exactly by brute force."""
    return {law.name: law.holds(op, f) for law in TIER3_LAWS}


# ---------------------------------------------------------------------------
# Tier-3 algebraic families (n in {4, 5, 6}: fast Lean `decide` + full diversity)
# ---------------------------------------------------------------------------

def affine_quasigroup(n: int, rng: random.Random) -> Table:
    """Entropic/medial non-associative, non-commutative quasigroup ``(2a + 3b + c) mod n``."""
    c = rng.randrange(n)
    return [[(2 * a + 3 * b + c) % n for b in range(n)] for a in range(n)]


def midpoint_quasigroup(n: int, rng: random.Random) -> Table:
    """Commutative, idempotent, flexible, medial, cancellative non-associative quasigroup.

    Defined for odd ``n`` as ``((n + 1) // 2) * (a + b) mod n`` (modular midpoint).
    """
    inv2 = (n + 1) // 2
    return [[(inv2 * (a + b)) % n for b in range(n)] for a in range(n)]


def subtraction_quasigroup(n: int, rng: random.Random) -> Table:
    """Idempotent, medial, cancellative, non-commutative, non-flexible quasigroup ``(2a - b) mod n``."""
    return [[(2 * a - b) % n for b in range(n)] for a in range(n)]


def left_alt_skew(n: int, rng: random.Random) -> Table:
    """Non-associative magma satisfying ``left_alternative`` but not ``right_alternative`` or ``flexible``.

    Every row ``L_a`` is an idempotent map (``L_a(L_a(b)) = L_a(b)``) with ``op(a, a) = a``,
    so ``(a ⋆ a) ⋆ b = a ⋆ b = a ⋆ (a ⋆ b)`` holds identically while right-alternativity,
    flexibility, and associativity all fail.
    """
    # Base 4x4 idempotent left-alternative non-associative core; extend trivially for n > 4.
    base = [
        [0, 0, 2, 2],
        [1, 1, 3, 3],
        [0, 2, 2, 2],
        [0, 3, 0, 3],
    ]
    if n <= 4:
        return [row[:n] for row in base[:n]]
    table = [row + [row[0]] * (n - 4) for row in base]
    for a in range(4, n):
        # Constant-to-self row is idempotent and preserves left_alternative
        table.append([a] * n)
    return table


def right_alt_skew(n: int, rng: random.Random) -> Table:
    """Transpose of :func:`left_alt_skew`: satisfies ``right_alternative`` but not ``left_alternative``."""
    base = left_alt_skew(n, rng)
    return [[base[b][a] for b in range(n)] for a in range(n)]


def nonassoc_loop6(n: int, rng: random.Random) -> Table:
    """Non-associative cancellative loop of order 6 (identity + inverses + Latin, not associative).

    Constructed by swapping the 2x2 intercalate ``{1, 4} x {1, 4}`` (values ``{2, 5}``)
    inside ``Z_6``, which avoids the identity row/column ``0`` and all inverse pairs ``(a, -a)``.
    """
    base = [[(i + j) % 6 for j in range(6)] for i in range(6)]
    base[1][1], base[1][4] = base[1][4], base[1][1]
    base[4][1], base[4][4] = base[4][4], base[4][1]
    return base


TIER3_FAMILIES: dict[str, tuple[Callable[[int, random.Random], Table], tuple[int, ...]]] = {
    "affine_quasigroup": (affine_quasigroup, (5,)),
    "midpoint_quasigroup": (midpoint_quasigroup, (5,)),
    "subtraction_quasigroup": (subtraction_quasigroup, (5,)),
    "left_alt_skew": (left_alt_skew, (4, 5)),
    "right_alt_skew": (right_alt_skew, (4, 5)),
    "nonassoc_loop6": (nonassoc_loop6, (6,)),
    "symmetric3_t3": (symmetric3, (6,)),
    "cyclic_t3": (cyclic, (4, 5, 6)),
    "max_semilattice_t3": (max_semilattice, (4, 5, 6)),
    "random_magma_t3": (random_magma, (4, 5)),
}


@dataclass
class Tier3World(HiddenLawWorld):
    """Opt-in Hidden-Law Lab v1 preview world with 14 algebraic laws.

    Exposes the exact same Markov-blanket experiment interface as
    :class:`HiddenLawWorld` (``combine``, ``transform``, ``symbols``, ``noise``,
    ``budget``, ``remaining``, ``spent``), while :meth:`ground_truth` returns all
    14 laws in :data:`TIER3_LAW_NAMES`.
    """

    def _build(self, rng: random.Random, *, avoid_family: str | None = None) -> None:
        if avoid_family is not None:
            target_n = len(self.symbols)
            families = sorted(
                k for k, (_ctor, sizes) in TIER3_FAMILIES.items()
                if k != avoid_family and target_n in sizes
            )
            if not families:
                families = sorted(
                    k for k, (_ctor, sizes) in TIER3_FAMILIES.items()
                    if target_n in sizes
                )
            family = rng.choice(families)
            ctor, _sizes = TIER3_FAMILIES[family]
            n = target_n
        else:
            families = sorted(TIER3_FAMILIES)
            family = rng.choice(families)
            ctor, sizes = TIER3_FAMILIES[family]
            n = rng.choice(sizes)
        op = ctor(n, rng)
        valid_maps = [
            (name, f_val)
            for name in sorted(MAPS)
            if (f_val := MAPS[name](op, rng)) is not None
        ]
        map_kind, f = rng.choice(valid_maps)
        perm = list(range(n))
        rng.shuffle(perm)
        self._op, self._f = relabel(op, f, perm)
        self.family, self.map_kind = family, map_kind
        if avoid_family is None:
            self.symbols = rng.sample(SYLLABLES, n)
        self._index = {s: i for i, s in enumerate(self.symbols)}

    def ground_truth(self) -> dict[str, bool]:
        return evaluate_tier3_laws(self._op, self._f)

    def base_ground_truth(self) -> dict[str, bool]:
        """Return only the 8 Tier-1 laws for backward-compatible inspection."""
        return evaluate_laws(self._op, self._f)


# ---------------------------------------------------------------------------
# Lean 4 ground-truth statement & `decide` proof generator for Tier-3 (14 laws)
# ---------------------------------------------------------------------------

def _tier3_extra_theorems(truth: dict[str, bool], *, include_proofs: bool = True) -> list[str]:
    proof = " := by decide" if include_proofs else " := by sorry"
    theorems: list[str] = []

    if truth["left_alternative"]:
        theorems.append(
            f"theorem left_alternative : ∀ a b : Fin N, op (op a a) b = op a (op a b){proof}"
        )
    else:
        theorems.append(
            f"theorem not_left_alternative : ¬∀ a b : Fin N, op (op a a) b = op a (op a b){proof}"
        )

    if truth["right_alternative"]:
        theorems.append(
            f"theorem right_alternative : ∀ a b : Fin N, op (op a b) b = op a (op b b){proof}"
        )
    else:
        theorems.append(
            f"theorem not_right_alternative : ¬∀ a b : Fin N, op (op a b) b = op a (op b b){proof}"
        )

    if truth["flexible"]:
        theorems.append(
            f"theorem flexible : ∀ a b : Fin N, op (op a b) a = op a (op b a){proof}"
        )
    else:
        theorems.append(
            f"theorem not_flexible : ¬∀ a b : Fin N, op (op a b) a = op a (op b a){proof}"
        )

    if truth["medial"]:
        theorems.append(
            "theorem medial : "
            f"∀ a b c d : Fin N, op (op a b) (op c d) = op (op a c) (op b d){proof}"
        )
    else:
        theorems.append(
            "theorem not_medial : "
            f"¬∀ a b c d : Fin N, op (op a b) (op c d) = op (op a c) (op b d){proof}"
        )

    if truth["cancellative"]:
        theorems.append(
            "theorem cancellative : "
            "(∀ a b c : Fin N, op a b = op a c → b = c) ∧ "
            f"(∀ a b c : Fin N, op b a = op c a → b = c){proof}"
        )
    else:
        theorems.append(
            "theorem not_cancellative : "
            "¬((∀ a b c : Fin N, op a b = op a c → b = c) ∧ "
            f"(∀ a b c : Fin N, op b a = op c a → b = c)){proof}"
        )

    if truth["f_anti_homomorphism"]:
        theorems.append(
            f"theorem f_anti_homomorphism : ∀ a b : Fin N, f (op a b) = op (f b) (f a){proof}"
        )
    else:
        theorems.append(
            f"theorem not_f_anti_homomorphism : ¬∀ a b : Fin N, f (op a b) = op (f b) (f a){proof}"
        )

    return theorems


def tier3_world_lean_source(
    world: Tier3World,
    *,
    include_proofs: bool = True,
    lean_compat: str = "4.34",
    use_mathlib: bool = False,
) -> str:
    """Generate a self-contained Lean 4 file certifying all 14 Tier-3 laws for *world*."""
    truth = world.ground_truth()
    header = _world_header(world, use_mathlib=use_mathlib)
    defs = _world_defs(world, lean_compat=lean_compat, use_mathlib=use_mathlib)
    base_thms = _world_theorems(truth, include_proofs=include_proofs)
    extra_thms = _tier3_extra_theorems(truth, include_proofs=include_proofs)
    return header + defs + "\n" + "\n".join(base_thms + extra_thms) + "\n"


def verify_tier3_world(
    world: Tier3World,
    *,
    timeout: int = 90,
    lean_compat: str = "4.34",
    project_dir: Path | str | None = None,
) -> tuple[bool, str]:
    """Compile all 14 Tier-3 ground-truth theorems in Lean 4 (4.34 or 4.9)."""
    src = tier3_world_lean_source(world, include_proofs=True, lean_compat=lean_compat)
    return verify_lean_source(src, timeout=timeout, project_dir=project_dir)
