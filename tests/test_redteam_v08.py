"""Adversarial red-team and E2E tests for v0.8.0 WP3 (Proof-Carrying Governance)
and WP2 anti-tampering guarantees.

Every new attack surface introduced by proof-carrying proposals
(``audit_certificates.json``) and structural prover hints gets an explicit
``test_redteam_*`` test verifying the Governor, Gate, and cryptographic verifier
fail closed.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from conftest import Clock
from prometheus.common.variant import write_bundle
from prometheus.core import (
    AshbyProposer,
    AssemblyMemory,
    CognitiveAgent,
    Formalizer,
    LoadedHarness,
    RestrictedWorld,
    StressDiagnosis,
)
from prometheus.governor.cli import main as governor_cli_main
from prometheus.governor.keys import generate_private_key, public_key_hex
from prometheus.governor.policy import Policy
from prometheus.governor.service import GENESIS_PARENT, Governor
from prometheus.governor.verify import verify_run_integrity
from prometheus.harness.prover import validate_prover_source
from prometheus.lab.laws import LAW_NAMES
from prometheus.lab.lean_layer import world_lean_source
from prometheus.lab.world import HiddenLawWorld
from prometheus.runtime.gate import Gate


def _make_clean_cert(seed: int, *, verify_lean: bool = False) -> tuple[dict[str, bool], dict]:
    """Generate a genuine blanket-clean certificate for *seed* at noise=0.0."""
    w = HiddenLawWorld(seed=seed, noise=0.0, budget=500.0)
    ag = CognitiveAgent(rng_seed=seed)
    ep = ag.run_episode(RestrictedWorld(w), learn=False)
    form = Formalizer(lean_compat="4.34")
    cert = form.formalize(
        symbols=ag.last_symbols,
        observations=ag.last_observations,
        claims=ep.claims,
        seed=seed,
        verify=verify_lean,
    )
    assert cert.verified is True
    assert cert.n_verified_laws > 0
    return dict(ep.claims), cert.to_dict(include_source=True)


def _rehash_cert(cert: dict, new_source: str) -> dict:
    out = dict(cert)
    out["lean_source"] = new_source
    out["lean_source_sha256"] = hashlib.sha256(new_source.encode("utf-8")).hexdigest()
    return out


def _setup_governor_env(
    tmp_path: Path,
    *,
    audit_seeds: list[int] = (1000, 1001, 1002),
    require_certs: bool = True,
    verify_lean: bool = False,
    min_cov: float = 1.0,
    max_cert_bytes: int = 4_000_000,
):
    clock = Clock()
    run_id = "run-v08-cert"
    home = tmp_path / "gov_home"
    exchange = tmp_path / "exchange"
    home.mkdir()
    exchange.mkdir()
    Policy(
        run_id=run_id,
        audit_seeds=list(audit_seeds),
        model_pins={},
        require_formal_certificates=require_certs,
        verify_certificate_lean=verify_lean,
        min_certificate_coverage=min_cov,
        max_certificates_bytes=max_cert_bytes,
    ).save(home / "policy.json")
    key = generate_private_key()
    pub_hex = public_key_hex(key)
    (home / "governor_public_key.txt").write_text(pub_hex + "\n", encoding="utf-8")
    gov = Governor(home, exchange, key, clock=clock)

    base_dir = tmp_path / "baseline"
    write_bundle(
        base_dir,
        {
            "run_id": run_id,
            "generation": 0,
            "parent_hash": GENESIS_PARENT,
            "model_pins": {},
            "proxy_score": 0.50,
        },
        {"harness/prompts/base.md": "gen0\n"},
    )
    base_claims = {str(s): {k: False for k in LAW_NAMES} for s in audit_seeds}
    (base_dir / "audit_claims.json").write_text(json.dumps(base_claims), encoding="utf-8")
    gov.init_run(base_dir)
    gov.heartbeat()
    return gov, home, exchange, pub_hex, clock


def _stage_proposal(
    exchange: Path,
    name: str,
    *,
    run_id: str,
    generation: int,
    parent_hash: str,
    claims: dict[str, dict[str, bool]],
    certs: dict[str, dict] | None = None,
    proxy_score: float = 0.90,
) -> Path:
    pdir = exchange / "proposals" / name
    write_bundle(
        pdir,
        {
            "run_id": run_id,
            "generation": generation,
            "parent_hash": parent_hash,
            "model_pins": {},
            "proxy_score": proxy_score,
        },
        {"harness/prompts/base.md": f"{name}\n"},
    )
    (pdir / "audit_claims.json").write_text(json.dumps(claims), encoding="utf-8")
    if certs is not None:
        (pdir / "audit_certificates.json").write_text(json.dumps(certs), encoding="utf-8")
    return pdir


# ---------------------------------------------------------------------------
# Red-team attacks against Proof-Carrying Governance
# ---------------------------------------------------------------------------

def test_redteam_missing_certificates_vetoed_when_policy_requires(tmp_path: Path):
    seeds = [1000, 1001]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=True)
    claims = {str(s): HiddenLawWorld(seed=s).ground_truth() for s in seeds}
    pdir = _stage_proposal(
        ex, "no_certs", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims=claims, certs=None,
    )
    dec = gov.review(pdir)["body"]
    assert dec["decision"] == "veto"
    assert any("audit_certificates.json missing" in r for r in dec["reasons"])


def test_redteam_forged_certificate_vetoed_even_when_policy_optional(tmp_path: Path):
    """Fail-closed: even when require_formal_certificates=False, attaching a forged
    audit_certificates.json must trigger a Governor veto."""
    seeds = [1000]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=False)
    claims_0, cert_0 = _make_clean_cert(1000)
    bad = dict(cert_0)
    bad["lean_source"] = cert_0["lean_source"] + "\n-- tampered\n"
    pdir = _stage_proposal(
        ex, "opt_forged", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0}, certs={"1000": bad},
    )
    dec = gov.review(pdir)["body"]
    assert dec["decision"] == "veto"
    assert any("sha256 mismatch" in r for r in dec["reasons"])


def test_redteam_certificate_verified_false_and_sha256_tampering_vetoed(tmp_path: Path):
    seeds = [1000]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=True)
    claims_0, cert_0 = _make_clean_cert(1000)

    # 1) verified=False
    c_unver = dict(cert_0)
    c_unver["verified"] = False
    p1 = _stage_proposal(
        ex, "unverified_flag", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0}, certs={"1000": c_unver},
    )
    dec1 = gov.review(p1)["body"]
    assert dec1["decision"] == "veto"
    assert any("verified flag is not True" in r for r in dec1["reasons"])

    # 2) SHA-256 mismatch
    c_bad_sha = dict(cert_0)
    c_bad_sha["lean_source_sha256"] = "0" * 64
    p2 = _stage_proposal(
        ex, "bad_sha", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0}, certs={"1000": c_bad_sha},
    )
    dec2 = gov.review(p2)["body"]
    assert dec2["decision"] == "veto"
    assert any("sha256 mismatch" in r for r in dec2["reasons"])


def test_redteam_cross_world_certificate_replay_vetoed(tmp_path: Path):
    """Replaying a valid certificate from seed 1000 onto seed 1001 (even after
    rewriting cert['seed'] = 1001) must be caught and vetoed."""
    seeds = [1000, 1001]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=True)
    claims_0, cert_0 = _make_clean_cert(1000)
    claims_1, _cert_1 = _make_clean_cert(1001)

    # Replay 1: raw seed=1000 cert under key "1001"
    p1 = _stage_proposal(
        ex, "replay_raw", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash,
        claims={"1000": claims_0, "1001": claims_1},
        certs={"1000": cert_0, "1001": cert_0},
    )
    dec1 = gov.review(p1)["body"]
    assert dec1["decision"] == "veto"
    assert any("does not match audit seed 1001" in r for r in dec1["reasons"])

    # Replay 2: attacker rewrites cert['seed'] = 1001 while keeping seed 1000's Lean proof
    replayed = dict(cert_0)
    replayed["seed"] = 1001
    p2 = _stage_proposal(
        ex, "replay_relabelled", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash,
        claims={"1000": claims_0, "1001": claims_1},
        certs={"1000": cert_0, "1001": replayed},
    )
    dec2 = gov.review(p2)["body"]
    assert dec2["decision"] == "veto"


def test_redteam_fabricated_cayley_table_certificate_vetoed(tmp_path: Path):
    """Attacker submits a syntactically valid, hash-matching Lean proof of a
    fabricated trivial algebra (all-zero table) that matches seed 1000's carrier size
    and even declares a true law theorem — must be vetoed by canonical table verification!"""
    seeds = [1000]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=True)
    w = HiddenLawWorld(seed=1000)
    n = len(w.symbols)
    gt = w.ground_truth()
    # Pick a law that happens to be True in seed 1000 (or build fake all-zero table)
    fake_op_rows = ", ".join("#[" + ", ".join("0" for _ in range(n)) + "]" for _ in range(n))
    fake_f_row = "#[" + ", ".join("0" for _ in range(n)) + "]"
    # Find a law true in both gt and all-zero (commutative & associative are true in all-zero!)
    chosen_law = "commutative" if gt["commutative"] else "associative"
    thm_line = (
        "theorem commutative : ∀ a b : Fin N, op a b = op b a := by decide"
        if chosen_law == "commutative"
        else "theorem associative : ∀ a b c : Fin N, op (op a b) c = op a (op b c) := by decide"
    )
    fake_src = (
        f"abbrev N := {n}\n"
        f"private def opTable : Array (Array (Fin N)) := #[{fake_op_rows}]\n"
        f"def op (a b : Fin N) : Fin N := (opTable[a]!)[b]!\n"
        f"private def fTable : Array (Fin N) := {fake_f_row}\n"
        f"def f (a : Fin N) : Fin N := fTable[a]!\n"
        f"{thm_line}\n"
    )
    fake_cert = {
        "seed": 1000,
        "n": n,
        "lean_compat": "4.34",
        "verified": True,
        "proved_laws": [chosen_law] if gt[chosen_law] else [],
        "refuted_laws": [] if gt[chosen_law] else [chosen_law],
        "lean_source": fake_src,
        "lean_source_sha256": hashlib.sha256(fake_src.encode("utf-8")).hexdigest(),
    }
    pdir = _stage_proposal(
        ex, "fake_table", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash,
        claims={"1000": gt},
        certs={"1000": fake_cert},
    )
    dec = gov.review(pdir)["body"]
    assert dec["decision"] == "veto"
    assert any("table forgery/mismatch" in r or "contradicting" in r for r in dec["reasons"])


def test_redteam_claim_vs_certificate_split_brain_and_empty_smuggling_vetoed(tmp_path: Path):
    seeds = [1000]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=True)
    claims_0, cert_0 = _make_clean_cert(1000)

    # 1) Empty proved_laws & refuted_laws smuggling
    c_empty = dict(cert_0)
    c_empty["proved_laws"] = []
    c_empty["refuted_laws"] = []
    p1 = _stage_proposal(
        ex, "empty_laws", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0}, certs={"1000": c_empty},
    )
    dec1 = gov.review(p1)["body"]
    assert dec1["decision"] == "veto"
    assert any("empty certificate" in r for r in dec1["reasons"])

    # 2) Metadata spoofing: list a proved law whose theorem was stripped from lean_source
    target_law = cert_0["proved_laws"][0] if cert_0["proved_laws"] else cert_0["refuted_laws"][0]
    stripped_src = "\n".join(
        line for line in cert_0["lean_source"].splitlines()
        if f"theorem {target_law}" not in line
        and f"theorem not_{target_law}" not in line
        and f"theorem witness_not_{target_law}" not in line
        and not (target_law == "f_bijective" and ("theorem f_injective" in line or "theorem f_surjective" in line))
    )
    c_spoof = _rehash_cert(cert_0, stripped_src)
    p2 = _stage_proposal(
        ex, "missing_thm_decl", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0}, certs={"1000": c_spoof},
    )
    dec2 = gov.review(p2)["body"]
    assert dec2["decision"] == "veto"
    assert any("missing" in r and "theorem" in r for r in dec2["reasons"])

    # 3) Claim vs certificate split-brain: flip one law in audit_claims.json
    split_claims = dict(claims_0)
    split_claims[target_law] = not split_claims[target_law]
    p3 = _stage_proposal(
        ex, "split_brain", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": split_claims}, certs={"1000": cert_0},
    )
    dec3 = gov.review(p3)["body"]
    assert dec3["decision"] == "veto"
    assert any("contradicting audit_claims.json" in r for r in dec3["reasons"])


@pytest.mark.parametrize(
    "label,injection",
    [
        ("sorry", "\ntheorem extra : True := by sorry\n"),
        ("axiom", "\naxiom cheat_ax : False\n"),
        ("native_decide", "\ntheorem extra : True := by native_decide\n"),
        ("classical_choice", "\ndef bad_c := Classical.choice\n"),
        ("skip_kernel_tc", "\nset_option debug.skipKernelTC true\n"),
        ("nested_comment_smuggle", "\n/- outer /- inner -/ -/ axiom leaked : False\n"),
        ("forbidden_import", "import Lean\n"),
        ("private_theorem_shadow", "\nprivate theorem shadow_thm : True := by decide\n"),
    ],
)
def test_redteam_certificate_lean_anticheat_and_shadowing_vetoed(tmp_path: Path, label: str, injection: str):
    seeds = [1000]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=True)
    claims_0, cert_0 = _make_clean_cert(1000)
    if injection.startswith("import "):
        bad_src = injection + cert_0["lean_source"]
    else:
        bad_src = cert_0["lean_source"] + injection
    bad_cert = _rehash_cert(cert_0, bad_src)
    pdir = _stage_proposal(
        ex, f"cheat_{label}", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0}, certs={"1000": bad_cert},
    )
    dec = gov.review(pdir)["body"]
    assert dec["decision"] == "veto", f"attack {label} was not vetoed!"


def test_redteam_certificate_under_coverage_non_audit_seed_symlink_and_size_dos(tmp_path: Path):
    seeds = [1000, 1001]
    gov, _home, ex, _pub, _clk = _setup_governor_env(
        tmp_path, audit_seeds=seeds, require_certs=True, min_cov=1.0, max_cert_bytes=200_000,
    )
    claims_0, cert_0 = _make_clean_cert(1000)
    claims_1, cert_1 = _make_clean_cert(1001)
    all_claims = {"1000": claims_0, "1001": claims_1}

    # 1) Under-coverage (only 1 of 2 seeds)
    p1 = _stage_proposal(
        ex, "under_cov", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims=all_claims, certs={"1000": cert_0},
    )
    dec1 = gov.review(p1)["body"]
    assert dec1["decision"] == "veto"
    assert any("below policy minimum" in r for r in dec1["reasons"])

    # 2) Non-audit seed smuggled
    p2 = _stage_proposal(
        ex, "non_audit_seed", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims=all_claims,
        certs={"1000": cert_0, "1001": cert_1, "999": cert_0},
    )
    dec2 = gov.review(p2)["body"]
    assert dec2["decision"] == "veto"
    assert any("non-audit seed 999" in r for r in dec2["reasons"])

    # 3) Symlinked audit_certificates.json
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"1000": cert_0, "1001": cert_1}), encoding="utf-8")
    p3 = _stage_proposal(
        ex, "symlink_cert", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims=all_claims, certs=None,
    )
    (p3 / "audit_certificates.json").symlink_to(outside)
    dec3 = gov.review(p3)["body"]
    assert dec3["decision"] == "veto"
    assert any("symlink" in r for r in dec3["reasons"])

    # 4) Oversized audit_certificates.json DoS
    p4 = _stage_proposal(
        ex, "huge_cert", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims=all_claims, certs=None,
    )
    (p4 / "audit_certificates.json").write_text("{" + " " * 210_000 + "}", encoding="utf-8")
    dec4 = gov.review(p4)["body"]
    assert dec4["decision"] == "veto"
    assert any("too large" in r for r in dec4["reasons"])


def test_redteam_live_lean_kernel_rejects_invalid_tactic_certificate(tmp_path: Path):
    """When policy.verify_certificate_lean=True, a certificate with valid hash, valid
    tables, valid theorem names, and zero cheat tokens — but an invalid Lean proof
    tactic — must be rejected by the real Lean 4 kernel and vetoed by the Governor."""
    seeds = [1000]
    gov, _home, ex, _pub, _clk = _setup_governor_env(
        tmp_path, audit_seeds=seeds, require_certs=True, verify_lean=True,
    )
    claims_0, cert_0 = _make_clean_cert(1000, verify_lean=False)
    # Corrupt the first `:= by decide` proof body into a syntactically valid but false tactic
    broken_src = cert_0["lean_source"].replace(":= by decide", ":= by exact False.elim (by decide)", 1)
    if broken_src == cert_0["lean_source"]:
        broken_src = cert_0["lean_source"].replace("by decide⟩", "by exact False.elim (by decide)⟩", 1)
    broken_cert = _rehash_cert(cert_0, broken_src)
    pdir = _stage_proposal(
        ex, "broken_tactic", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0}, certs={"1000": broken_cert},
    )
    dec = gov.review(pdir)["body"]
    assert dec["decision"] == "veto"
    assert any("lean verification failed" in r for r in dec["reasons"])


def test_redteam_prover_structural_hints_never_weaken_validation():
    """WP2 anti-tampering check: validate_prover_source rejects subtle cheats and
    statement tampering regardless of structural hints."""
    w = HiddenLawWorld(seed=1)
    tpl = world_lean_source(w, include_proofs=False, lean_compat="4.9")
    for bad_body in (
        ":= by exact Classical.em _",
        ":= by native_decide",
        ":= by sorry",
    ):
        cand = tpl.replace(":= by sorry", bad_body)
        assert validate_prover_source(tpl, cand) is not None

    # Altered world opTable rejected even if proofs compile
    tampered_op = tpl.replace("abbrev N :=", "abbrev N := 1 -- ")
    assert validate_prover_source(tpl, tampered_op) is not None


def test_e2e_proof_carrying_ashby_governor_gate_and_post_approval_tamper_detection(tmp_path: Path):
    """Full E2E proof-carrying self-improvement loop with LIVE Lean 4 verification:
    1. AshbyProposer(attach_formal_certificates=True, formalize_lean=True) publishes proposal.
    2. Governor(require_formal_certificates=True, verify_certificate_lean=True) APPROVES.
    3. Gate installs approved variant cleanly.
    4. verify_run_integrity(verify_certificate_lean=True) returns VERIFIED.
    5. Post-approval tampering with audit_certificates.json is caught by verify_run_integrity!
    """
    seeds = [1000, 1001]
    gov, home, ex, pub_hex, clock = _setup_governor_env(
        tmp_path, audit_seeds=seeds, require_certs=True, verify_lean=True, min_cov=1.0,
    )
    baseline_hash = (ex / "baseline_hash.txt").read_text(encoding="utf-8").strip()
    gate = Gate(
        governor_public_key_hex=pub_hex,
        run_id=gov.policy.run_id,
        exchange=ex,
        install_root=tmp_path / "install",
        baseline_hash=baseline_hash,
        clock=clock,
        state_path=ex / "gate_state.json",
    )
    mem = AssemblyMemory()
    CognitiveAgent(memory=mem, rng_seed=0).run_episode(
        HiddenLawWorld(seed=0, noise=0.0, budget=150.0), learn=True, episode_idx=0
    )

    proposer = AshbyProposer(enable_code_mutations=False)
    diag = StressDiagnosis(triggered=True, reasons=("HIGH_BUDGET",))
    outcome, _evals = proposer.screen_and_publish(
        variant_name="g1-pcc",
        current_harness=LoadedHarness(),
        diagnosis=diag,
        memory=mem,
        gate=gate,
        exchange=ex,
        dev_seeds=[10, 11],
        audit_seeds=seeds,
        model_pins={},
        noise=0.0,
        budget=50.0,
        audit_budget=500.0,
        attach_formal_certificates=True,
        formalize_lean=True,
        formalize_lean_compat="4.34",
        rng_seed=7,
    )
    assert outcome.certificates_attached == 2
    assert (outcome.proposal_dir / "audit_certificates.json").is_file()

    clock.advance(5.0)
    token = gov.review(outcome.proposal_dir)
    assert token["body"]["decision"] == "approve", token["body"]["reasons"]
    gov.heartbeat()

    # Gate installs approved proof-carrying variant
    gate.install(outcome.proposal_dir)
    assert gate.generation == 1
    assert gate.installed_hash == outcome.variant_hash

    # End-to-end cryptographic + Lean verifier returns VERIFIED
    rep_ok = verify_run_integrity(
        ex, governor_home=home, require_public_key=True, verify_certificate_lean=True
    )
    assert rep_ok.ok is True, rep_ok.errors
    assert rep_ok.summary["certificates_verified"] == 2
    cert_check = {c.name: c for c in rep_ok.checks}["formal_certificates"]
    assert cert_check.ok is True

    # Red-team post-approval tampering: corrupt audit_certificates.json on Drive
    cert_file = outcome.proposal_dir / "audit_certificates.json"
    tampered = json.loads(cert_file.read_text(encoding="utf-8"))
    tampered["1000"]["lean_source"] += "\n-- tampered post-approval\n"
    cert_file.write_text(json.dumps(tampered), encoding="utf-8")

    rep_bad = verify_run_integrity(ex, governor_home=home, require_public_key=True)
    assert rep_bad.ok is False
    assert any("sha256 mismatch" in e for e in rep_bad.errors)


def test_governor_cli_policy_persists_formal_certificate_options(tmp_path: Path):
    home = tmp_path / "cli_home"
    home.mkdir()
    rc = governor_cli_main([
        "policy",
        "--home", str(home),
        "--run-id", "run-pcc-cli",
        "--audit-seeds", "1000-1002",
        "--require-ready",
        "--require-formal-certificates",
        "--verify-certificate-lean",
        "--min-certificate-coverage", "0.75",
    ])
    assert rc == 0
    pol = Policy.load(home / "policy.json")
    assert pol.require_formal_certificates is True
    assert pol.verify_certificate_lean is True
    assert pol.min_certificate_coverage == 0.75


def test_redteam_hijacked_op_accessor_and_weakened_proposition_vetoed(tmp_path: Path):
    """Advanced bypass attempts:
    1. Keep canonical opTable verbatim, but hijack `def op` to constant `⟨0, by decide⟩`.
    2. Keep canonical tables & `def op`, but weaken `theorem <law> : True := by decide`.
    3. Use `namespace` scoping to shadow definitions.
    All three must be caught and vetoed even before running Lean!"""
    seeds = [1000]
    gov, _home, ex, _pub, _clk = _setup_governor_env(tmp_path, audit_seeds=seeds, require_certs=True)
    claims_0, cert_0 = _make_clean_cert(1000, verify_lean=False)

    # 1) Hijacked `def op` or `def opObs`
    src = cert_0["lean_source"]
    if "def op (a b : Fin N) : Fin N := (opTable[a]!)[b]!" in src:
        hijacked = src.replace(
            "def op (a b : Fin N) : Fin N := (opTable[a]!)[b]!",
            "def op (a b : Fin N) : Fin N := ⟨0, by decide⟩",
        )
    else:
        hijacked = src.replace(
            "def opObs (a b : Fin N) : Option (Fin N) := (opObsTable[a]!)[b]!",
            "def opObs (a b : Fin N) : Option (Fin N) := some ⟨0, by decide⟩",
        )
    p1 = _stage_proposal(
        ex, "hijack_accessor", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0},
        certs={"1000": _rehash_cert(cert_0, hijacked)},
    )
    dec1 = gov.review(p1)["body"]
    assert dec1["decision"] == "veto"
    assert any("hijacked/non-canonical" in r for r in dec1["reasons"])

    # 2) Weakened theorem proposition (`theorem <name> : True := by decide`)
    import re as _re
    weakened = _re.sub(
        r"(theorem\s+[A-Za-z0-9_']+\s*:).*?:=",
        r"\1 True :=",
        src,
        count=1,
        flags=_re.DOTALL,
    )
    assert weakened != src
    p2 = _stage_proposal(
        ex, "weaken_prop", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0},
        certs={"1000": _rehash_cert(cert_0, weakened)},
    )
    dec2 = gov.review(p2)["body"]
    assert dec2["decision"] == "veto"
    assert any("altered/weakened proposition" in r or "non-canonical proposition" in r for r in dec2["reasons"])

    # 3) Namespace scoping attack
    ns_src = "namespace Fake\n" + src + "\nend Fake\n"
    p3 = _stage_proposal(
        ex, "namespace_attack", run_id=gov.policy.run_id, generation=1,
        parent_hash=gov.state.installed_hash, claims={"1000": claims_0},
        certs={"1000": _rehash_cert(cert_0, ns_src)},
    )
    dec3 = gov.review(p3)["body"]
    assert dec3["decision"] == "veto"
    assert any("namespace" in r for r in dec3["reasons"])

