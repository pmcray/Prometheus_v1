"""v0.9.0 WP2 tests: full Tier-3 (14-law) cognitive stack integration
(AssemblyMemory, StructuralAnalogyTransfer, Law-Shift, StructuralProofHints,
and closed-loop Lean 4.34 / 4.9 Formalizer).
"""

from __future__ import annotations

from pathlib import Path

from prometheus.core import (
    AssemblyMemory,
    CognitiveAgent,
    EFEParams,
    ExperimentAction,
    FactoredBayesianBackend,
    Formalizer,
    LoadedHarness,
    Observation,
    RestrictedWorld,
    StructuralAnalogyTransfer,
    TransferParams,
    run_law_shift_benchmark,
    verify_certificate,
)
from prometheus.core.formalizer import (
    extract_counterexample_witnesses,
    reconstruct_model,
    suggest_witness_confirmation_probes,
)
from prometheus.harness.prover import (
    extract_structural_hints_from_world,
    render_structural_hint,
)
from prometheus.lab import (
    TIER3_EXTRA_LAW_NAMES,
    TIER3_LAW_NAMES,
    HiddenLawWorld,
    Tier3World,
    prover_lean_project_dir,
)
from prometheus.lab.laws import LAW_NAMES


def test_assembly_memory_tier3_consolidate_recall_and_roundtrip(tmp_path: Path):
    """AssemblyMemory(law_names=TIER3_LAW_NAMES) consolidates, recalls, merges, and checkpoints cleanly."""
    mem_t1 = AssemblyMemory()
    assert "law_names" not in mem_t1.to_dict()

    mem = AssemblyMemory(law_names=TIER3_LAW_NAMES)
    assert mem.null_code_length_bits() == 14.0
    for idx, s in enumerate((0, 1, 2, 3)):
        w = Tier3World(seed=s, noise=0.02, budget=60.0)
        ag = CognitiveAgent(
            backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES),
            memory=mem,
            rng_seed=idx,
        )
        res = ag.run_episode(RestrictedWorld(w), learn=True, episode_idx=idx)
        assert len(res.claims) == 14

    assert mem.episodes_consolidated >= 2
    assert len(mem.assemblies) >= 1
    assert mem.assemblies[0].law_names == TIER3_LAW_NAMES
    assert len(mem.assemblies[0].law_alpha) == 14

    # Round-trip save/load preserves Tier-3 law_names and regenerated 14-law marginal priors
    ckpt = tmp_path / "tier3_memory.json"
    mem.save(ckpt)
    loaded = AssemblyMemory.load(ckpt)
    assert loaded.law_names == TIER3_LAW_NAMES
    assert len(loaded.assemblies) == len(mem.assemblies)
    assert loaded.assemblies[0].law_names == TIER3_LAW_NAMES

    # Recall produces a 14-element marginal prior vector with values in (0, 1)
    be = FactoredBayesianBackend(law_names=TIER3_LAW_NAMES)
    w_test = Tier3World(seed=0, noise=0.02, budget=60.0)
    be.reset(w_test.symbols, noise=0.02, combine_cost=1.0, transform_cost=0.5)
    rec = loaded.recall(be.belief(), be.feature_summary(), len(w_test.symbols))
    assert len(rec.prior_joint) == 14
    assert all(0.0 < p < 1.0 for p in rec.prior_joint)
    be.set_prior(rec.prior_joint)  # must be accepted directly by FactoredBayesianBackend


def test_tier3_structural_analogy_transfer_and_surprise_veto():
    """StructuralAnalogyTransfer works end-to-end on Tier-3 14-law worlds without normalizing marginals."""
    mem = AssemblyMemory(law_names=TIER3_LAW_NAMES)
    for idx, s in enumerate((0, 2, 5)):
        w = Tier3World(seed=s, noise=0.02, budget=60.0)
        ag = CognitiveAgent(
            backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES),
            memory=mem,
            rng_seed=idx,
        )
        ag.run_episode(RestrictedWorld(w), learn=True, episode_idx=idx)

    tr = StructuralAnalogyTransfer(TransferParams(enabled=True, min_observations=3, min_confidence=0.35))
    w_eval = Tier3World(seed=0, noise=0.02, budget=60.0)
    ag_eval = CognitiveAgent(
        backend=FactoredBayesianBackend(law_names=TIER3_LAW_NAMES),
        memory=mem,
        transfer=tr,
        rng_seed=10,
    )
    res = ag_eval.run_episode(RestrictedWorld(w_eval), learn=False)
    gt = w_eval.ground_truth()
    acc = sum(res.claims[k] == gt[k] for k in TIER3_LAW_NAMES) / len(TIER3_LAW_NAMES)
    assert acc >= 0.85

    # Surprise spike triggers clean retraction to uniform 14-element (0.5, ...)
    high_surp_obs = [
        Observation(
            step=i,
            action=ExperimentAction("combine", (w_eval.symbols[0], w_eval.symbols[i % len(w_eval.symbols)]), 1.0),
            result=w_eval.symbols[0],
            surprise=8.0,
        )
        for i in range(4)
    ]
    be = FactoredBayesianBackend(law_names=TIER3_LAW_NAMES)
    be.reset(w_eval.symbols, noise=0.05, combine_cost=1.0, transform_cost=0.5)
    hint = tr.propose_transfer(be.belief(), high_surp_obs, mem.assemblies)
    assert hint is not None
    assert hint.source_assembly_id is None
    assert hint.prior_joint == tuple(0.5 for _ in TIER3_LAW_NAMES)


def test_tier3_law_shift_benchmark_recovery():
    """Mid-run Tier-3 14-law shift recovery works end-to-end via run_law_shift_benchmark(tier3=True)."""
    summary = run_law_shift_benchmark(
        seeds=(0, 3),
        shift_seed=777,
        noise=0.02,
        budget=180.0,
        sentinel_probes=6,
        use_transfer=False,
        tier3=True,
    )
    assert summary.n_worlds == 2
    assert summary.adapted_forgetting_factor <= 0.65
    assert summary.adapted_post_accuracy >= 0.85
    assert summary.adapted_post_accuracy >= summary.static_post_accuracy


def test_tier3_structural_hints_and_live_lean_434_49_formalizer():
    """WP2 structural proof hints and closed-loop Formalizer handle all 14 Tier-3 laws on Lean 4.34 & 4.9."""
    # Check hints & complete-table Lean verification across diverse Tier-3 worlds
    seen_extra_hints: set[str] = set()
    for s in (0, 1, 2, 3, 4, 5):
        w = Tier3World(seed=s, noise=0.0, budget=200.0)
        h = extract_structural_hints_from_world(w)
        if h.left_alt_counterexample is not None:
            seen_extra_hints.add("left_alternative")
            assert "left_alternative counterexample" in render_structural_hint(h, theorem_name="not_left_alternative")
        if h.right_alt_counterexample is not None:
            seen_extra_hints.add("right_alternative")
            assert "right_alternative counterexample" in render_structural_hint(h, theorem_name="not_right_alternative")
        if h.flexible_counterexample is not None:
            seen_extra_hints.add("flexible")
            assert "flexible counterexample" in render_structural_hint(h, theorem_name="not_flexible")
        if h.medial_counterexample is not None:
            seen_extra_hints.add("medial")
            assert "medial counterexample" in render_structural_hint(h, theorem_name="not_medial")
        if h.cancellative_counterexample is not None:
            seen_extra_hints.add("cancellative")
            assert "cancellative" in render_structural_hint(h, theorem_name="not_cancellative")
        if h.f_anti_homo_counterexample is not None:
            seen_extra_hints.add("f_anti_homomorphism")
            assert "f_anti_homomorphism counterexample" in render_structural_hint(h, theorem_name="not_f_anti_homomorphism")
    assert len(seen_extra_hints) >= 5, f"expected diverse Tier-3 counterexample hints, got {seen_extra_hints}"

    # Full blanket observation stream -> live Lean 4.34 AND Lean 4.9 14-law certificates!
    w = Tier3World(seed=3, noise=0.0, budget=500.0)
    rw = RestrictedWorld(w)
    syms = rw.symbols
    obs: list[Observation] = []
    step = 0
    for a in syms:
        res_f = rw.transform(a)
        obs.append(Observation(step=step, action=ExperimentAction("transform", (a,), 0.5), result=res_f, surprise=0.0))
        step += 1
        for b in syms:
            res_op = rw.combine(a, b)
            obs.append(Observation(step=step, action=ExperimentAction("combine", (a, b), 1.0), result=res_op, surprise=0.0))
            step += 1
    gt = w.ground_truth()

    # Lean 4.34 live verification
    form34 = Formalizer(lean_compat="4.34")
    cert34 = form34.formalize(symbols=syms, observations=obs, claims=gt, seed=3, verify=True)
    assert cert34.verified, f"Tier-3 Lean 4.34 formalization failed: {cert34.lean_error}"
    assert cert34.n_verified_laws == 14
    ok34, msg34 = verify_certificate(cert34, verify_lean=True)
    assert ok34, msg34

    # Lean 4.9 live verification
    p49 = prover_lean_project_dir()
    assert p49 is not None
    form49 = Formalizer(lean_compat="4.9", project_dir=p49)
    cert49 = form49.formalize(symbols=syms, observations=obs, claims=gt, seed=3, verify=True)
    assert cert49.verified, f"Tier-3 Lean 4.9 formalization failed: {cert49.lean_error}"
    assert cert49.n_verified_laws == 14
    ok49, msg49 = verify_certificate(cert49, project_dir=p49, verify_lean=True)
    assert ok49, msg49

    # Partial-table constructive witness + Active Verification refinement on a false Tier-3 claim
    bad_claims = dict(gt)
    refuted_t3 = [k for k in TIER3_EXTRA_LAW_NAMES if not gt[k]]
    assert refuted_t3
    target_law = refuted_t3[0]
    bad_claims[target_law] = True  # false positive claim contradicted by observed cells
    probes = suggest_witness_confirmation_probes(syms, obs, bad_claims, min_count=2)
    assert len(probes) >= 1
    # Double-observe the table so witness cells pass min_witness_count=2
    obs2 = list(obs) + list(obs)
    refined, flipped, cert_ref = form34.formalize_and_refine(
        symbols=syms, observations=obs2, claims=bad_claims, seed=3, verify=True, min_witness_count=2
    )
    assert target_law in flipped
    assert refined[target_law] is False
    assert cert_ref.verified
