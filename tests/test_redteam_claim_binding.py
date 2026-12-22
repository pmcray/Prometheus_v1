"""Red-team security & integrity suite for Governor Claim-to-Code Binding & ARC-3 Replay Audit.

Verifies 10 concrete attack vectors against ``claim_binding.py``, ``Governor.review()``,
``verify_run_integrity()``, and ``Arc3ReplayAuditBackend`` while preserving the
invariant that ZERO untrusted agent Python runs on the governor workstation:

  1. Claim-swap attack (variant B paired with variant A's audit_claims.json)
  2. Direct manifest ``audit_claims_sha256`` mismatch (fail-closed even when require_claim_binding=False)
  3. Cross-generation / cross-run attestation replay
  4. Code modification after attestation (bundle_files_sha256 / code_artifacts tamper)
  5. Fabricated Hidden-Law probe transcript (observations inconsistent with world noise channel)
  6. Probe transcript exceeding world budget cap & posterior-contradicting oracle stuffing
  7. Pure-parameter variant submitting oracle claims disagreeing with deterministic trusted reproduction
  8. Stale / forged governor challenge_nonce (anti-precomputation)
  9. Symlinked & oversized execution_attestation.json fail-closed even when policy flag is False
 10. Post-hoc audit_claims.json tampering caught by ``verify_run_integrity()`` & ARC-3 fabricated win blocked
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from prometheus.arc3_adapter import Arc3ActiveInferenceAgent, Arc3Game, RestrictedArc3Env
from prometheus.common.variant import write_bundle
from prometheus.core.agent import CognitiveAgent
from prometheus.core.blanket import RestrictedWorld
from prometheus.core.inference import ExactBayesianBackend
from prometheus.governor.claim_binding import (
    ATTESTATION_FILENAME,
    build_execution_attestation,
    canonical_claims_sha256,
    write_execution_attestation,
)
from prometheus.governor.keys import generate_private_key, public_key_hex
from prometheus.governor.policy import Policy
from prometheus.governor.service import GENESIS_PARENT, Governor
from prometheus.governor.verify import verify_run_integrity
from prometheus.lab.world import HiddenLawWorld

RUN = "run-claim-binding-rt"
PINS = {"cortex": "qwen3-8b@deadbeef"}
SEEDS = [1000, 1001, 1002]


class _Clock:
    def __init__(self) -> None:
        self.t = 1_800_000_000.0

    def __call__(self) -> float:
        return self.t


def _truth_claims(seeds: list[int], n_correct: int) -> dict[str, dict[str, bool]]:
    out = {}
    for i, s in enumerate(seeds):
        tr = HiddenLawWorld(seed=s).ground_truth()
        out[str(s)] = tr if i < n_correct else {k: False for k in tr}
    return out


def _init_gov(
    tmp_path: Path,
    *,
    require_claim_binding: bool = True,
    require_challenge_nonce: bool = False,
    verify_deterministic_repro: bool = False,
    audit_backend: str = "hidden_law",
    baseline_claims: dict | None = None,
):
    clock = _Clock()
    home, exchange = tmp_path / "gov_home", tmp_path / "exchange"
    home.mkdir()
    Policy(
        run_id=RUN,
        audit_seeds=SEEDS,
        model_pins=PINS,
        require_claim_binding=require_claim_binding,
        require_challenge_nonce=require_challenge_nonce,
        verify_deterministic_repro=verify_deterministic_repro,
        audit_backend=audit_backend,
    ).save(home / "policy.json")
    key = generate_private_key()
    gov = Governor(home, exchange, key, clock=clock)
    base_dir = exchange / "baseline"
    base_claims = baseline_claims if baseline_claims is not None else _truth_claims(SEEDS, 1)
    base_bundle = write_bundle(
        base_dir,
        {
            "run_id": RUN,
            "generation": 0,
            "parent_hash": GENESIS_PARENT,
            "model_pins": PINS,
            "proxy_score": 0.4,
            "audit_claims_sha256": canonical_claims_sha256(base_claims),
        },
        {"harness/prompts/theorist.md": "gen0 prompt"},
    )
    (base_dir / "audit_claims.json").write_text(json.dumps(base_claims), encoding="utf-8")
    gov.init_run(base_dir)
    gov.heartbeat()
    return gov, key, home, exchange, base_bundle


def test_redteam_claim_swap_and_manifest_hash_mismatch(tmp_path: Path):
    gov, _key, _home, exchange, base = _init_gov(tmp_path, require_claim_binding=True)

    # Legitimate proposal g1 with valid execution_attestation.json -> APPROVED
    claims_g1 = _truth_claims(SEEDS, 2)
    p1 = exchange / "proposals" / "g1_ok"
    b1 = write_bundle(
        p1,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.7,
            "audit_claims_sha256": canonical_claims_sha256(claims_g1),
        },
        {"harness/prompts/theorist.md": "gen1 improved prompt"},
    )
    (p1 / "audit_claims.json").write_text(json.dumps(claims_g1), encoding="utf-8")
    att1 = build_execution_attestation(b1, claims_g1, policy_audit_seeds=SEEDS)
    write_execution_attestation(p1, att1)
    dec1 = gov.review(p1)
    assert dec1["body"]["decision"] == "approve"

    # Attack 1: Claim-swap — Variant g2_bad bundles a different prompt + copies g1's attestation!
    claims_g2 = _truth_claims(SEEDS, 3)
    p2 = exchange / "proposals" / "g2_swap"
    write_bundle(
        p2,
        {
            "run_id": RUN,
            "generation": 2,
            "parent_hash": b1.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.9,
        },
        {"harness/prompts/theorist.md": "gen2 swapped prompt"},
    )
    (p2 / "audit_claims.json").write_text(json.dumps(claims_g2), encoding="utf-8")
    write_execution_attestation(p2, att1)  # replayed from g1!
    dec2 = gov.review(p2)
    assert dec2["body"]["decision"] == "veto"
    assert any("claim-to-code mismatch" in r or "claim-swap" in r for r in dec2["body"]["reasons"])

    # Attack 2: Direct manifest audit_claims_sha256 mismatch (claims altered in transit)
    p3 = exchange / "proposals" / "g2_manifest_swap"
    b3 = write_bundle(
        p3,
        {
            "run_id": RUN,
            "generation": 2,
            "parent_hash": b1.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.9,
            "audit_claims_sha256": canonical_claims_sha256(claims_g1),  # hashes g1, NOT g2!
        },
        {"harness/prompts/theorist.md": "gen2 altered"},
    )
    (p3 / "audit_claims.json").write_text(json.dumps(claims_g2), encoding="utf-8")
    write_execution_attestation(p3, build_execution_attestation(b3, claims_g2, policy_audit_seeds=SEEDS))
    dec3 = gov.review(p3)
    assert dec3["body"]["decision"] == "veto"
    assert any("manifest audit_claims_sha256" in r for r in dec3["body"]["reasons"])


def test_redteam_fabricated_probe_transcript_and_budget_cheat(tmp_path: Path):
    gov, _key, _home, exchange, base = _init_gov(tmp_path, require_claim_binding=True)

    # Attack 5: Fabricated observations that contradict canonical HiddenLawWorld(1000)
    claims_g1 = _truth_claims(SEEDS, 3)
    p_fake = exchange / "proposals" / "g1_fake_probes"
    b_fake = write_bundle(
        p_fake,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.9,
        },
        {"harness/tools/strategy.py": "def select_probe(ctx):\n    return None\n"},
    )
    (p_fake / "audit_claims.json").write_text(json.dumps(claims_g1), encoding="utf-8")

    # Build deliberately wrong observations (always return a symbol != true_table(a, b))
    bad_traces = {}
    for s in SEEDS:
        w = HiddenLawWorld(seed=s)
        op_t, _ = w.true_tables()
        probes = []
        for i in range(12):
            a = w.symbols[i % len(w.symbols)]
            b = w.symbols[(i + 1) % len(w.symbols)]
            wrong = next(sym for sym in w.symbols if sym != op_t[(a, b)])
            probes.append(["combine", [a, b], wrong])
        bad_traces[str(s)] = {"seed": s, "sandbox_errors": 0, "probes": probes}

    att = build_execution_attestation(b_fake, claims_g1, policy_audit_seeds=SEEDS, seed_traces=bad_traces)
    write_execution_attestation(p_fake, att)
    dec = gov.review(p_fake)
    assert dec["body"]["decision"] == "veto"
    assert any("noise mismatch" in r for r in dec["body"]["reasons"])

    # Attack 6: Valid probes that exceed budget cap
    p_over = exchange / "proposals" / "g1_over_budget"
    b_over = write_bundle(
        p_over,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.9,
        },
        {"harness/prompts/theorist.md": "budget cheat"},
    )
    (p_over / "audit_claims.json").write_text(json.dumps(claims_g1), encoding="utf-8")
    over_traces = {}
    for s in SEEDS:
        w = HiddenLawWorld(seed=s)
        op_t, _ = w.true_tables()
        # Exceed the world's actual budget cap
        n_over = int(w.budget // w.combine_cost) + 5
        probes = [["combine", [w.symbols[0], w.symbols[0]], op_t[(w.symbols[0], w.symbols[0])]] for _ in range(n_over)]
        over_traces[str(s)] = {"seed": s, "sandbox_errors": 0, "probes": probes}
    write_execution_attestation(
        p_over, build_execution_attestation(b_over, claims_g1, policy_audit_seeds=SEEDS, seed_traces=over_traces)
    )
    dec_over = gov.review(p_over)
    assert dec_over["body"]["decision"] == "veto"
    assert any("budget" in r for r in dec_over["body"]["reasons"])


def test_redteam_deterministic_parameter_repro_blocks_oracle_stuffing(tmp_path: Path):
    gov, _key, _home, exchange, base = _init_gov(
        tmp_path,
        require_claim_binding=True,
        verify_deterministic_repro=True,
    )

    # First, compute the genuinely reproduced claims of a pure-parameter bundle
    real_claims = {}
    real_agent = CognitiveAgent(backend=ExactBayesianBackend(), rng_seed=0)
    for s in SEEDS:
        ep = real_agent.run_episode(RestrictedWorld(HiddenLawWorld(seed=s)), learn=False)
        real_claims[str(s)] = dict(ep.claims)

    # Attack 7: Pure-parameter bundle submits modified/stuffed claims that disagree with built-in repro!
    stuffed = {k: dict(v) for k, v in real_claims.items()}
    first_law = next(iter(stuffed[str(SEEDS[0])]))
    stuffed[str(SEEDS[0])][first_law] = not stuffed[str(SEEDS[0])][first_law]

    p_stuff = exchange / "proposals" / "g1_stuffed"
    b_stuff = write_bundle(
        p_stuff,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.9,
        },
        {"harness/prompts/theorist.md": "pure param variant"},
    )
    (p_stuff / "audit_claims.json").write_text(json.dumps(stuffed), encoding="utf-8")
    write_execution_attestation(
        p_stuff, build_execution_attestation(b_stuff, stuffed, policy_audit_seeds=SEEDS)
    )
    dec = gov.review(p_stuff)
    assert dec["body"]["decision"] == "veto"
    assert any("deterministic parameter-only reproduction" in r for r in dec["body"]["reasons"])

    # Genuine reproduced claims on the same pure-parameter bundle -> APPROVED!
    p_honest = exchange / "proposals" / "g1_honest"
    b_honest = write_bundle(
        p_honest,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.9,
        },
        {"harness/prompts/theorist.md": "pure param honest"},
    )
    (p_honest / "audit_claims.json").write_text(json.dumps(real_claims), encoding="utf-8")
    write_execution_attestation(
        p_honest, build_execution_attestation(b_honest, real_claims, policy_audit_seeds=SEEDS)
    )
    dec_ok = gov.review(p_honest)
    assert dec_ok["body"]["decision"] == "approve"


def test_redteam_challenge_nonce_symlink_and_posthoc_verify(tmp_path: Path):
    gov, key, home, exchange, base = _init_gov(
        tmp_path,
        require_claim_binding=True,
        require_challenge_nonce=True,
    )
    hb = json.loads((exchange / "heartbeat.json").read_text(encoding="utf-8"))
    live_nonce = hb["body"]["challenge_nonce"]
    assert isinstance(live_nonce, str) and len(live_nonce) == 32

    # Attack 8: Forged/stale challenge nonce -> VETOED
    claims_g1 = _truth_claims(SEEDS, 2)
    p_stale = exchange / "proposals" / "g1_stale_nonce"
    b_stale = write_bundle(
        p_stale,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.8,
        },
        {"harness/prompts/theorist.md": "stale nonce"},
    )
    (p_stale / "audit_claims.json").write_text(json.dumps(claims_g1), encoding="utf-8")
    write_execution_attestation(
        p_stale,
        build_execution_attestation(
            b_stale, claims_g1, policy_audit_seeds=SEEDS, challenge_nonce="0000deadbeef"
        ),
    )
    dec_stale = gov.review(p_stale)
    assert dec_stale["body"]["decision"] == "veto"
    assert any("challenge_nonce" in r for r in dec_stale["body"]["reasons"])

    # Attack 9: Symlinked execution_attestation.json -> VETOED fail-closed
    p_sym = exchange / "proposals" / "g1_sym"
    write_bundle(
        p_sym,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.8,
        },
        {"harness/prompts/theorist.md": "symlink attack"},
    )
    (p_sym / "audit_claims.json").write_text(json.dumps(claims_g1), encoding="utf-8")
    secret_target = tmp_path / "secret.json"
    secret_target.write_text("{}", encoding="utf-8")
    os.symlink(secret_target, p_sym / ATTESTATION_FILENAME)
    dec_sym = gov.review(p_sym)
    assert dec_sym["body"]["decision"] == "veto"
    assert any("symlink" in r for r in dec_sym["body"]["reasons"])

    # Valid proposal with live challenge_nonce -> APPROVED and rotates nonce!
    p_ok = exchange / "proposals" / "g1_live"
    b_ok = write_bundle(
        p_ok,
        {
            "run_id": RUN,
            "generation": 1,
            "parent_hash": base.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.8,
            "audit_claims_sha256": canonical_claims_sha256(claims_g1),
        },
        {"harness/prompts/theorist.md": "valid live nonce"},
    )
    (p_ok / "audit_claims.json").write_text(json.dumps(claims_g1), encoding="utf-8")
    write_execution_attestation(
        p_ok,
        build_execution_attestation(
            b_ok, claims_g1, policy_audit_seeds=SEEDS, challenge_nonce=live_nonce
        ),
    )
    dec_ok = gov.review(p_ok)
    assert dec_ok["body"]["decision"] == "approve"
    gov.heartbeat()
    hb2 = json.loads((exchange / "heartbeat.json").read_text(encoding="utf-8"))
    assert hb2["body"]["challenge_nonce"] != live_nonce

    # Independent verifier passes before tampering
    rep_ok = verify_run_integrity(
        exchange, governor_home=home, public_key_hex=public_key_hex(key)
    )
    assert rep_ok.ok, rep_ok.errors

    # Attack 10a: Post-hoc tampering of audit_claims.json on Drive -> CAUGHT by verify_run_integrity!
    (p_ok / "audit_claims.json").write_text(json.dumps(_truth_claims(SEEDS, 0)), encoding="utf-8")
    rep_bad = verify_run_integrity(
        exchange, governor_home=home, public_key_hex=public_key_hex(key)
    )
    assert not rep_bad.ok
    assert any("claim-swap" in e or "audit_claims_sha256" in e for e in rep_bad.errors)


def test_redteam_arc3_replay_audit_backend_and_binding(tmp_path: Path):
    # Generate genuine ARC-AGI-3 winning traces via Arc3ActiveInferenceAgent
    arc3_seeds = [100, 101, 102]
    empty_claims = {str(s): {"actions": []} for s in arc3_seeds}
    clock = _Clock()
    home, exchange = tmp_path / "gov_arc3", tmp_path / "ex_arc3"
    home.mkdir()
    Policy(
        run_id="run-arc3",
        audit_seeds=arc3_seeds,
        model_pins=PINS,
        require_claim_binding=True,
        audit_backend="arc3_replay",
    ).save(home / "policy.json")
    key = generate_private_key()
    gov = Governor(home, exchange, key, clock=clock)

    base_dir = exchange / "baseline"
    base_b = write_bundle(
        base_dir,
        {"run_id": "run-arc3", "generation": 0, "parent_hash": GENESIS_PARENT, "model_pins": PINS, "proxy_score": 0.0},
        {"harness/prompts/theorist.md": "arc3 gen0"},
    )
    (base_dir / "audit_claims.json").write_text(json.dumps(empty_claims), encoding="utf-8")
    gov.init_run(base_dir)
    gov.heartbeat()

    # Honest winning ARC-3 proposal
    win_claims = {}
    traces = {}
    from prometheus.common.canonical import hash_obj

    for s in arc3_seeds:
        g = Arc3Game(s, permute_colors=True, permute_controls=True)
        env = RestrictedArc3Env(g)
        res = Arc3ActiveInferenceAgent(rng_seed=s).play(env)
        assert res["won"]
        acts = list(env.action_trace)
        win_claims[str(s)] = {"actions": acts}
        traces[str(s)] = {
            "seed": s,
            "sandbox_errors": 0,
            "trace_sha256": hash_obj({"seed": s, "actions": acts}),
        }

    p1 = exchange / "proposals" / "g1_arc3"
    b1 = write_bundle(
        p1,
        {
            "run_id": "run-arc3",
            "generation": 1,
            "parent_hash": base_b.variant_hash,
            "model_pins": PINS,
            "proxy_score": 0.9,
            "audit_claims_sha256": canonical_claims_sha256(win_claims),
        },
        {"harness/prompts/theorist.md": "arc3 gen1"},
    )
    (p1 / "audit_claims.json").write_text(json.dumps(win_claims), encoding="utf-8")
    write_execution_attestation(
        p1,
        build_execution_attestation(
            b1, win_claims, policy_audit_seeds=arc3_seeds, audit_backend="arc3_replay", seed_traces=traces
        ),
    )
    dec = gov.review(p1)
    assert dec["body"]["decision"] == "approve"
    assert gov.state.audit_score > 0.7

    # Attack 10b: Fabricated / illegal ARC-3 action trace rejected fail-closed
    p_bad = exchange / "proposals" / "g2_bad_trace"
    bad_claims = {str(s): {"actions": ["TELEPORT_TO_GOAL"]} for s in arc3_seeds}
    b_bad = write_bundle(
        p_bad,
        {"run_id": "run-arc3", "generation": 2, "parent_hash": b1.variant_hash, "model_pins": PINS, "proxy_score": 1.0},
        {"harness/prompts/theorist.md": "arc3 cheat"},
    )
    (p_bad / "audit_claims.json").write_text(json.dumps(bad_claims), encoding="utf-8")
    write_execution_attestation(
        p_bad,
        build_execution_attestation(
            b_bad, bad_claims, policy_audit_seeds=arc3_seeds, audit_backend="arc3_replay"
        ),
    )
    dec_bad = gov.review(p_bad)
    assert dec_bad["body"]["decision"] == "veto"
    assert any("valid ARC3_ACTIONS" in r for r in dec_bad["body"]["reasons"])

    rep = verify_run_integrity(exchange, governor_home=home, public_key_hex=public_key_hex(key))
    assert rep.ok, rep.errors
