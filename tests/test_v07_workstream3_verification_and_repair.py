"""Tests for v0.7.0 Workstream 3:
- Noise-calibrated witness-confidence gating in Active Verification (zero spurious flips at noise=0.20)
- Error-classified Lean 4.9 / Mathlib diagnostic repair prompts
- Standalone FormalProofCertificate re-verification (hash + anti-cheat + live Lean 4.34 & 4.9)
- Tier-2 large-carrier (n in {7, 8}) Formalizer + Lean 4 verification
"""

from __future__ import annotations

import hashlib

from prometheus.core import (
    CognitiveAgent,
    ExperimentAction,
    Formalizer,
    Observation,
    RestrictedWorld,
    calibrated_witness_thresholds,
    suggest_witness_confirmation_probes,
    verify_certificate,
)
from prometheus.harness.prover import (
    build_repair_message,
    classify_lean_error,
    run_prover_episode,
)
from prometheus.lab import HiddenLawWorld, Tier2StressWorld, world_lean_source
from prometheus.lab.laws import LAW_NAMES


def test_calibrated_witness_thresholds_scale_with_noise_and_bayesian_confidence():
    assert calibrated_witness_thresholds(0.05) == (2, 0.75)
    assert calibrated_witness_thresholds(0.12) == (3, 0.75)
    assert calibrated_witness_thresholds(0.20) == (4, 0.75)
    # Extra confirmation required to override a high-confidence Bayesian posterior under elevated noise
    assert calibrated_witness_thresholds(0.20, law_prob=0.95) == (5, 0.75)
    # At low noise (0.05), standard threshold stays 2
    assert calibrated_witness_thresholds(0.05, law_prob=0.95) == (2, 0.75)


def test_formalize_and_refine_blocks_noisy_two_obs_flip_at_high_noise():
    """At noise=0.20, a 2-obs witness must NOT flip a positive claim; 4 agreeing obs DOES."""
    syms = ["ka", "lu", "mo", "ni"]
    claims = {k: False for k in LAW_NAMES}
    claims["commutative"] = True

    two_obs = [
        Observation(0, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.2),
        Observation(1, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.1),
        Observation(2, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.2),
        Observation(3, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.1),
    ]
    form = Formalizer(lean_compat="4.34")
    # At noise=0.20 with high Bayesian belief (0.92), 2 obs is insufficient -> no flip & asks for probes
    refined_hi, flipped_hi, _ = form.formalize_and_refine(
        symbols=syms,
        observations=two_obs,
        claims=claims,
        verify=False,
        noise=0.20,
        law_probs={"commutative": 0.92},
    )
    assert flipped_hi == ()
    assert refined_hi["commutative"] is True

    probes = suggest_witness_confirmation_probes(
        syms, two_obs, claims, noise=0.20, law_probs={"commutative": 0.92}, max_probes=2
    )
    assert len(probes) == 2

    # With 5 agreeing observations on each cell, even high-noise high-confidence claim flips cleanly
    five_obs = two_obs + [
        Observation(4 + i, ExperimentAction("combine", ("ka", "lu"), 1.0), "mo", 0.1) for i in range(3)
    ] + [
        Observation(7 + i, ExperimentAction("combine", ("lu", "ka"), 1.0), "ni", 0.1) for i in range(3)
    ]
    refined_ok, flipped_ok, cert_ok = form.formalize_and_refine(
        symbols=syms,
        observations=five_obs,
        claims=claims,
        verify=True,
        noise=0.20,
        law_probs={"commutative": 0.92},
    )
    assert flipped_ok == ("commutative",)
    assert refined_ok["commutative"] is False
    assert cert_ok.verified is True, cert_ok.lean_error


def test_classify_lean_error_and_diagnostic_repair_prompts():
    cases = [
        ("error: (deterministic) timeout at `whnf`, maximum number of heartbeats reached", "tactic_timeout"),
        ("error: type mismatch\n  x\nhas type\n  Nat\nbut is expected to have type\n  Fin 4", "type_mismatch"),
        ("error: unknown identifier 'Finset.univ'", "unknown_identifier"),
        ("error: unsolved goals\n⊢ ∀ a : Fin 4, op a a = a", "unsolved_goals"),
        ("error: expected token ':='", "syntax_error"),
        ("error: some other compiler diagnostic", "lean_compile_error"),
    ]
    for msg, expected in cases:
        assert classify_lean_error(msg) == expected
        prompt = build_repair_message(msg, lean_compat="4.9", use_mathlib=True)
        if expected != "lean_compile_error":
            assert f"Diagnostic hint ({expected})" in prompt

    # Verify run_prover_episode attaches lean_error_class on compile failure and injects hint on repair
    w = HiddenLawWorld(seed=0)
    tpl = world_lean_source(w, include_proofs=False, lean_compat="4.9")
    bad = tpl.replace(":= by sorry", ":= by exact nonexistent_lemma_xyz")
    good = world_lean_source(w, include_proofs=True, lean_compat="4.9")
    seen_prompts: list[str] = []

    class _RepairClient:
        model_id = "Goedel-LM/Goedel-Prover-V2-8B"
        temperature = 0.0

        def chat(self, messages):
            seen_prompts.append(messages[-1]["content"])
            if len(seen_prompts) == 1:
                return f"```lean4\n{bad}\n```"
            return f"```lean4\n{good}\n```"

    res = run_prover_episode(w, _RepairClient(), lean_compat="4.9", repair_rounds=1)  # type: ignore[arg-type]
    assert res.proved is True
    assert res.repairs_used == 1
    assert len(seen_prompts) == 2
    assert "Diagnostic hint (unknown_identifier)" in seen_prompts[1]

    # When repair fails, lean_error_class records the fine-grained class while error_kind stays compatible
    class _AlwaysFailClient:
        model_id = "Goedel-LM/Goedel-Prover-V2-8B"
        temperature = 0.0

        def chat(self, messages):
            return f"```lean4\n{bad}\n```"

    res_fail = run_prover_episode(w, _AlwaysFailClient(), lean_compat="4.9", repair_rounds=0)  # type: ignore[arg-type]
    assert res_fail.proved is False
    assert res_fail.error_kind == "lean_compile_error"
    assert res_fail.lean_error_class == "unknown_identifier"


def test_verify_certificate_live_lean434_and_lean49_and_tamper_detection():
    """Standalone verify_certificate passes valid certificates and rejects tampered/cheating ones."""
    w = HiddenLawWorld(seed=3, noise=0.0, budget=250.0)
    ag = CognitiveAgent(rng_seed=3)
    ep = ag.run_episode(RestrictedWorld(w), learn=False)

    for compat in ("4.34", "4.9"):
        form = Formalizer(lean_compat=compat)
        cert = form.formalize(
            symbols=ag.last_symbols,
            observations=ag.last_observations,
            claims=ep.claims,
            seed=3,
            verify=True,
        )
        assert cert.verified is True, cert.lean_error
        ok, msg = verify_certificate(cert, verify_lean=True)
        assert ok is True, msg

        # Serialized dict round-trip with source
        ok_d, msg_d = verify_certificate(cert.to_dict(include_source=True), verify_lean=False)
        assert ok_d is True, msg_d

        # Tamper a single byte -> hash mismatch caught immediately!
        tampered = cert.to_dict(include_source=True)
        tampered["lean_source"] = tampered["lean_source"] + "\n-- tampered"
        ok_t, msg_t = verify_certificate(tampered, verify_lean=False)
        assert ok_t is False
        assert "mismatch" in msg_t

        # Even if attacker recomputes sha256 with a smuggled cheat primitive -> caught!
        cheat_src = "axiom magic : False\n" + cert.lean_source
        cheated = cert.to_dict(include_source=True)
        cheated["lean_source"] = cheat_src
        cheated["lean_source_sha256"] = hashlib.sha256(cheat_src.encode("utf-8")).hexdigest()
        ok_c, msg_c = verify_certificate(cheated, verify_lean=False)
        assert ok_c is False
        assert "forbidden proof primitive" in msg_c


def test_tier2_large_carrier_formalizer_verifies_in_lean49():
    """Tier-2 large-carrier (n in {7, 8}) observations formalize and verify cleanly in Lean 4.9."""
    w = Tier2StressWorld(seed=601, noise=0.0, budget=120.0)
    ag = CognitiveAgent(rng_seed=601)
    ep = ag.run_episode(RestrictedWorld(w), learn=False)
    form = Formalizer(lean_compat="4.9")
    cert = form.formalize(
        symbols=ag.last_symbols,
        observations=ag.last_observations,
        claims=ep.claims,
        seed=601,
        verify=True,
    )
    assert cert.n in (7, 8)
    assert cert.verified is True, cert.lean_error
    assert cert.n_verified_laws >= 1
    ok, msg = verify_certificate(cert, verify_lean=True)
    assert ok is True, msg
