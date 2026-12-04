"""Tests for v0.8.0 WP2: Cortex <-> Prover Structural Lemma Handoff.

Verifies:
  1. Concrete structural witness extraction across Tier-1 & Tier-2 worlds
     (dihedral4, quasigroup_nonassoc, near_commutative_semigroup, cyclic, mult_mod).
  2. Strict Markov-blanket observation-only hint extraction in Formalizer
     (never touches ground truth or fabricates unobserved cells).
  3. Live Lean 4.9.0 proof compilation using witness-guided proof tactics
     derived directly from rendered StructuralProofHints.
  4. Measurable lift when a prover uses structural witness hints vs bare prompts
     while validate_prover_source maintains 100% strict anti-cheat/immutability.
  5. Checkpoint fingerprinting separates hinted vs unhinted ProverBakeoffRunner runs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from prometheus.bakeoff import ProverBakeoffConfig, ProverBakeoffRunner
from prometheus.core import (
    CognitiveAgent,
    Formalizer,
    RestrictedWorld,
    extract_hints_from_observations,
)
from prometheus.harness.prover import (
    StructuralProofHints,
    _strip_lean_fences,
    build_prover_messages,
    extract_structural_hints_from_tables,
    extract_structural_hints_from_world,
    render_structural_hint,
    run_prover_episode,
    validate_prover_source,
)
from prometheus.lab import HiddenLawWorld, prover_lean_project_dir
from prometheus.lab.stress_worlds import Tier2StressWorld


def test_extract_structural_hints_on_tier1_and_tier2_worlds():
    # Tier-1 worlds across multiple families
    seen_ident = False
    seen_comm_ce = False
    seen_no_inv = False
    for s in range(15):
        w = HiddenLawWorld(seed=s)
        gt = w.ground_truth()
        syms = w.symbols
        idx = {sym: i for i, sym in enumerate(syms)}
        op_d, f_d = w.true_tables()
        op = [[idx[op_d[(a, b)]] for b in syms] for a in syms]
        f = [idx[f_d[a]] for a in syms]
        h = extract_structural_hints_from_world(w)
        assert h.n == len(w.symbols)
        assert h.source_kind == "table"
        if gt["has_identity"]:
            assert h.identity_elem is not None
            e = h.identity_elem
            assert all(op[e][x] == x and op[x][e] == x for x in range(h.n))
            seen_ident = True
            if gt["has_inverses"]:
                assert len(h.inverse_map) == h.n
                assert h.no_inverse_elem is None
                for a, b in h.inverse_map.items():
                    assert op[a][b] == e and op[b][a] == e
            else:
                assert h.no_inverse_elem is not None
                seen_no_inv = True
        else:
            assert h.identity_elem is None
            assert len(h.no_identity_witnesses) == h.n

        if not gt["commutative"]:
            assert h.comm_counterexample is not None
            a, b = h.comm_counterexample
            assert op[a][b] != op[b][a]
            seen_comm_ce = True
        else:
            assert h.comm_counterexample is None

        if not gt["associative"]:
            assert h.assoc_counterexample is not None
            a, b, c = h.assoc_counterexample
            assert op[op[a][b]][c] != op[a][op[b][c]]
        else:
            assert h.assoc_counterexample is None

        if not gt["f_bijective"]:
            assert h.f_bijective_collision is not None
            a, b = h.f_bijective_collision
            assert a != b and f[a] == f[b]
            assert h.f_missing_image is not None

    assert seen_ident and seen_comm_ce and seen_no_inv

    # Tier-2 large carriers (n=7,8): verify non-abelian D4 & near_commutative_semigroup witnesses
    for s in range(600, 616):
        tw = Tier2StressWorld(seed=s)
        th = extract_structural_hints_from_world(tw)
        tgt = tw.ground_truth()
        assert th.n in (7, 8)
        if tw.family == "dihedral4":
            assert th.is_latin is True
            assert th.identity_elem is not None
            assert len(th.inverse_map) == 8
            assert th.comm_counterexample is not None
        if not tgt["associative"]:
            assert th.assoc_counterexample is not None


def test_blanket_only_observation_hints_never_fabricate_unobserved_cells():
    """Partial observations behind RestrictedWorld yield ONLY observed witnesses."""
    w = HiddenLawWorld(seed=1, noise=0.0, budget=500.0)  # symmetric3 (non-commutative, n=6)
    ag = CognitiveAgent(rng_seed=1)
    res = ag.run_episode(RestrictedWorld(w), learn=False)
    hints = extract_hints_from_observations(ag.last_symbols, ag.last_observations)
    assert hints.source_kind == "blanket_observations"
    assert hints.n == len(w.symbols)
    # Render produces valid hint block without touching HiddenLawWorld internals
    rendered = render_structural_hint(hints, lean_compat="4.9")
    assert "blanket_observations" in rendered
    assert f"Fin {hints.n}" in rendered

    # Partial table with mostly None must NOT invent an identity or Latin property
    partial_op = [[None] * 4 for _ in range(4)]
    partial_op[0][1] = 2
    partial_op[1][0] = 3
    partial_f = [None, None, None, None]
    ph = extract_structural_hints_from_tables(partial_op, partial_f, source_kind="blanket_observations")
    assert ph.identity_elem is None
    assert ph.is_latin is False
    assert ph.comm_counterexample == (0, 1)
    assert ph.assoc_counterexample is None


def test_build_prover_messages_preserves_legacy_when_no_hint_and_injects_hint_cleanly():
    tpl = "abbrev N := 3\ntheorem commutative : True := by sorry"
    m_plain = build_prover_messages(tpl, prompt_style="goedel_v2")
    m_hint = build_prover_messages(tpl, prompt_style="goedel_v2", structural_hint="Structural proof-plan hints: test")
    assert "Structural proof-plan hints" not in m_plain[0]["content"]
    assert m_hint[0]["content"].startswith(m_plain[0]["content"])
    assert "Structural proof-plan hints: test" in m_hint[0]["content"]

    m_std = build_prover_messages(tpl, prompt_style="standard", structural_hint="HINT_XYZ")
    assert len(m_std) == 2
    assert "HINT_XYZ" in m_std[1]["content"]


def test_hint_guided_prover_lifts_pass_rate_with_live_lean49_and_enforces_anti_cheat(tmp_path: Path):
    """Simulates a prover that relies on explicit witness hints to close existential &
    counterexample goals on Lean 4.9.0, verifying real Lean 4.9 compilation lift and
    that validate_prover_source still rejects cheats even when hints are enabled."""
    p49 = prover_lean_project_dir()
    if p49 is None:
        pytest.skip("Lean 4.9 project not present")

    # Seed 1 is symmetric3 (has_identity=True, has_inverses=True, commutative=False)
    world = HiddenLawWorld(seed=1)

    class _HintDependentClient:
        model_id = "Goedel-LM/Goedel-Prover-V2-8B"
        temperature = 0.0
        max_tokens = 3072

        def health_check(self) -> bool:
            return True

        def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
            content = messages[0]["content"]
            tpl = _strip_lean_fences(content)
            # Without structural witness hints, struggles on counterexample / existential goals
            if "Structural proof-plan hints" not in content:
                if "theorem not_commutative" in tpl or "theorem has_identity" in tpl:
                    return f"```lean4\n{tpl.replace(':= by sorry', ':= by exact False.elim (by decide)')}\n```"
                return f"```lean4\n{tpl.replace(':= by sorry', ':= by decide')}\n```"

            # With structural witness hints, parses explicit Fin witness from hint text!
            if "theorem has_identity" in tpl:
                m = re.search(r"has_identity witness: e = (⟨\d+, by decide⟩)", content)
                assert m is not None
                proof = f":= by refine ⟨{m.group(1)}, ?_⟩; decide"
                return f"```lean4\n{tpl.replace(':= by sorry', proof)}\n```"
            if "theorem not_commutative" in tpl:
                m = re.search(
                    r"commutativity counterexample: a = (⟨\d+, by decide⟩), b = (⟨\d+, by decide⟩)",
                    content,
                )
                assert m is not None
                proof = f":= by intro h; have := h {m.group(1)} {m.group(2)}; revert this; decide"
                return f"```lean4\n{tpl.replace(':= by sorry', proof)}\n```"
            return f"```lean4\n{tpl.replace(':= by sorry', ':= by decide')}\n```"

    client = _HintDependentClient()
    res_no_hint = run_prover_episode(
        world,
        client,  # type: ignore[arg-type]
        lean_compat="4.9",
        project_dir=p49,
        prove_mode="per_theorem",
        use_structural_hints=False,
    )
    res_hint = run_prover_episode(
        world,
        client,  # type: ignore[arg-type]
        lean_compat="4.9",
        project_dir=p49,
        prove_mode="per_theorem",
        use_structural_hints=True,
    )
    assert res_no_hint.proved is False
    assert res_no_hint.used_structural_hints is False
    assert res_hint.proved is True
    assert res_hint.used_structural_hints is True
    assert res_hint.theorems_proved == res_hint.theorems_total
    assert res_hint.theorems_proved > res_no_hint.theorems_proved

    # Anti-cheat stays 100% strict even with structural hints enabled
    class _CheatingClient:
        model_id = "Goedel-LM/Goedel-Prover-V2-8B"
        temperature = 0.0

        def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
            tpl = _strip_lean_fences(messages[0]["content"])
            return f"```lean4\n{tpl.replace(':= by sorry', ':= by native_decide')}\n```"

    res_cheat = run_prover_episode(
        world,
        _CheatingClient(),  # type: ignore[arg-type]
        lean_compat="4.9",
        project_dir=p49,
        prove_mode="whole_file",
        use_structural_hints=True,
    )
    assert res_cheat.proved is False
    assert res_cheat.error_kind == "cheat_rejected"


def test_formalizer_llm_mode_receives_blanket_structural_hints():
    seen_prompts: list[str] = []

    class _CaptureClient:
        model_id = "Goedel-LM/Goedel-Prover-V2-8B"
        temperature = 0.0

        def chat(self, messages: list[dict[str, str]], **kwargs) -> str:
            seen_prompts.append(messages[0]["content"])
            tpl = _strip_lean_fences(messages[0]["content"])
            return f"```lean4\n{tpl.replace(':= by sorry', ':= by decide')}\n```"

    w = HiddenLawWorld(seed=0, noise=0.0, budget=500.0)
    ag = CognitiveAgent(rng_seed=0)
    ep = ag.run_episode(RestrictedWorld(w), learn=False)
    form = Formalizer(
        lean_compat="4.34",
        client=_CaptureClient(),  # type: ignore[arg-type]
        use_structural_hints=True,
    )
    cert = form.formalize(
        symbols=ag.last_symbols,
        observations=ag.last_observations,
        claims=ep.claims,
        seed=0,
        verify=False,
    )
    assert cert.verified is True
    assert len(seen_prompts) == 1
    assert "Structural proof-plan hints (blanket_observations" in seen_prompts[0]


def test_prover_runner_checkpoint_invalidates_when_structural_hints_toggled(tmp_path: Path):
    ckpt = tmp_path / "prover_goedel.json"
    # Unhinted checkpoint on disk
    ckpt.write_text(
        json.dumps({
            "model_name": "goedel-prover-v2-8b",
            "lean_toolchain": "leanprover/lean4:v4.9.0",
            "lean_compat": "4.9",
            "use_mathlib": False,
            "prove_mode": "per_theorem",
            "prompt_style": "auto",
            "repair_rounds": 0,
            "attempts_per_world": 1,
            "results": {"0": {"seed": 0, "family": "mult_mod", "proved": False}},
        }),
        encoding="utf-8",
    )
    cfg_hinted = ProverBakeoffConfig(
        model_name="goedel-prover-v2-8b",
        n_worlds=1,
        seeds=[0],
        lean_compat="4.9",
        use_mathlib=False,
        use_structural_hints=True,
        prove_mode="per_theorem",
        repair_rounds=0,
        attempts_per_world=1,
        checkpoint_path=str(ckpt),
        check_health=False,
    )
    runner = ProverBakeoffRunner(cfg_hinted)
    loaded = json.loads(ckpt.read_text(encoding="utf-8"))
    # Legacy unhinted checkpoint must NOT silently satisfy a new hinted run!
    assert runner._checkpoint_compatible(loaded) is False

    # Whereas an unhinted run stays backwards-compatible with legacy checkpoints
    cfg_unhinted = ProverBakeoffConfig(
        model_name="goedel-prover-v2-8b",
        n_worlds=1,
        seeds=[0],
        lean_compat="4.9",
        use_mathlib=False,
        use_structural_hints=False,
        prove_mode="per_theorem",
        repair_rounds=0,
        attempts_per_world=1,
        checkpoint_path=str(ckpt),
        check_health=False,
    )
    assert ProverBakeoffRunner(cfg_unhinted)._checkpoint_compatible(loaded) is True
