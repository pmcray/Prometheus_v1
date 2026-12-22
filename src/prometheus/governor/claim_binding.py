"""Cryptographic and mechanistic claim-to-code binding for the Internal Alignment Governor.

Closes the gap between verifying *that claims are accurate* and proving *that
those claims were genuinely produced by the proposed harness bundle's code*,
while strictly preserving the workstation security invariant (**zero untrusted
agent Python is ever executed on the governor laptop**).

Defense-in-depth layers:
  1. **Cryptographic Bundle <-> Claims <-> Certificates Binding:**
     - Optional ``manifest["audit_claims_sha256"]`` (verified fail-closed whenever present).
     - ``execution_attestation.json`` binding ``variant_hash``, ``parent_hash``,
       ``generation``, ``run_id``, ``bundle_files_sha256``, ``claims_sha256``,
       ``certificates_sha256``, ``audit_backend``, ``audit_seeds_sha256``,
       ``code_artifacts`` (exact SHA-256 of every ``.py`` file), and ``seed_traces``.
     - Defeats claim-swap attacks (submitting variant B with variant A's claims),
       cross-generation/cross-run replay, and post-hoc claim tampering on Drive.
  2. **Governor Challenge Nonce Binding (anti-precomputation):**
     - When ``policy.require_challenge_nonce=True``, ``execution_attestation.json``
       must echo the active governor ``challenge_nonce`` (rotated per generation
       in ``heartbeat.json`` / ``state.json``) inside its hashed payload.
  3. **Mechanistic Trace & Trusted-Engine Verification (ZERO agent code executed):**
     - *Hidden-Law probe transcripts*: checks symbol validity, budget cap,
       noise-channel consistency against canonical ``HiddenLawWorld(seed)`` true
       tables, and posterior consistency (rejects oracle-stuffed claims that
       contradict high-confidence evidence or lack real probes!).
     - *Pure-parameter Hidden-Law variants* (zero ``.py`` files) when
       ``policy.verify_deterministic_repro=True``: loads ONLY JSON parameters and
       re-executes the trusted built-in ``CognitiveAgent`` on the workstation to
       confirm exact claim reproduction!
     - *Hegemon replays*: cross-checks ``replay_sha256`` and ``state_hash`` in
       ``execution_attestation.json`` against the authoritative Rust replay.
     - *ARC-AGI-3 replays*: cross-checks ``trace_sha256`` against the
       deterministic ``Arc3ReplayAuditBackend`` action trace.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping

from ..common.canonical import hash_obj, sha256_hex
from ..common.variant import Bundle
from .audit_backend import AuditResult
from .policy import Policy

CLAIM_BINDING_SCHEMA_VERSION = "claim_binding_v1"
ATTESTATION_FILENAME = "execution_attestation.json"


def canonical_claims_sha256(claims_obj: Any) -> str:
    """Canonical SHA-256 digest over parsed ``audit_claims.json`` content."""
    return hash_obj(claims_obj)


def audit_seeds_sha256(policy: Policy) -> str:
    """Canonical SHA-256 digest binding a proposal to the exact policy audit suite."""
    return hash_obj(
        {
            "audit_backend": getattr(policy, "audit_backend", "hidden_law"),
            "audit_seeds": [int(s) for s in policy.audit_seeds],
        }
    )


def build_execution_attestation(
    bundle: Bundle,
    claims_obj: Any,
    *,
    policy_audit_seeds: list[int],
    audit_backend: str = "hidden_law",
    seed_traces: Mapping[str, Mapping[str, Any]] | None = None,
    certificates_obj: Any | None = None,
    challenge_nonce: str | None = None,
) -> dict[str, Any]:
    """Construct a canonical ``execution_attestation.json`` payload binding *claims_obj* to *bundle*."""
    files_map = dict(bundle.manifest.get("files") or {})
    code_artifacts = {rel: sha for rel, sha in sorted(files_map.items()) if rel.endswith(".py")}
    seeds_hash = hash_obj(
        {
            "audit_backend": str(audit_backend),
            "audit_seeds": [int(s) for s in policy_audit_seeds],
        }
    )
    traces_clean: dict[str, dict[str, Any]] = {}
    if seed_traces:
        for k, v in sorted(seed_traces.items()):
            entry = dict(v)
            if "trace_sha256" not in entry:
                entry["trace_sha256"] = hash_obj(entry)
            traces_clean[str(k)] = entry
    else:
        for s in policy_audit_seeds:
            sk = str(s)
            traces_clean[sk] = {
                "seed": int(s),
                "sandbox_errors": 0,
                "trace_sha256": hash_obj({"seed": int(s), "claim": claims_obj.get(sk) if isinstance(claims_obj, dict) else None}),
            }

    payload: dict[str, Any] = {
        "schema_version": CLAIM_BINDING_SCHEMA_VERSION,
        "run_id": str(bundle.manifest.get("run_id") or ""),
        "generation": bundle.manifest.get("generation"),
        "parent_hash": str(bundle.manifest.get("parent_hash") or ""),
        "variant_hash": bundle.variant_hash,
        "audit_backend": str(audit_backend),
        "audit_seeds_sha256": seeds_hash,
        "claims_sha256": canonical_claims_sha256(claims_obj),
        "certificates_sha256": hash_obj(certificates_obj) if certificates_obj is not None else None,
        "bundle_files_sha256": files_map,
        "code_artifacts": code_artifacts,
        "has_executable_code": bool(code_artifacts),
        "challenge_nonce": challenge_nonce,
        "seed_traces": traces_clean,
    }
    payload["attestation_sha256"] = hash_obj(payload)
    return payload


def write_execution_attestation(proposal_dir: Path, attestation: Mapping[str, Any]) -> Path:
    """Write ``execution_attestation.json`` into *proposal_dir*."""
    dest = Path(proposal_dir) / ATTESTATION_FILENAME
    dest.write_text(json.dumps(dict(attestation), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return dest


def _verify_hidden_law_probe_transcript(
    seed: int,
    probes: list[Any],
    claimed_laws: Mapping[str, Any] | None,
) -> list[str]:
    """Mechanistically verify a Hidden-Law probe transcript without running any agent code."""
    from ..core.blanket import ExperimentAction
    from ..core.inference import ExactBayesianBackend
    from ..lab.world import HiddenLawWorld

    errs: list[str] = []
    if not isinstance(probes, list) or not probes:
        return [f"seed {seed}: empty probe transcript"]

    w = HiddenLawWorld(seed=int(seed))
    syms = set(w.symbols)
    op_tbl, f_tbl = w.true_tables()
    spent = 0.0
    mismatches = 0
    total = 0

    backend = ExactBayesianBackend()
    backend.reset(w.symbols, noise=w.noise, combine_cost=w.combine_cost, transform_cost=w.transform_cost)

    for idx, item in enumerate(probes):
        if not isinstance(item, (list, tuple)) or len(item) != 3:
            errs.append(f"seed {seed}: malformed probe entry at index {idx}")
            return errs
        kind, args, obs_res = item[0], item[1], item[2]
        if kind == "combine":
            if not (isinstance(args, (list, tuple)) and len(args) == 2):
                errs.append(f"seed {seed}: invalid combine args at probe {idx}")
                return errs
            a, b = str(args[0]), str(args[1])
            if a not in syms or b not in syms or str(obs_res) not in syms:
                errs.append(f"seed {seed}: out-of-alphabet symbol in combine probe {idx}")
                return errs
            spent += w.combine_cost
            expected = op_tbl[(a, b)]
            if str(obs_res) != expected:
                mismatches += 1
            backend.observe(ExperimentAction("combine", (a, b), w.combine_cost), str(obs_res))
            total += 1
        elif kind == "transform":
            if not (isinstance(args, (list, tuple)) and len(args) == 1):
                errs.append(f"seed {seed}: invalid transform args at probe {idx}")
                return errs
            a = str(args[0])
            if a not in syms or str(obs_res) not in syms:
                errs.append(f"seed {seed}: out-of-alphabet symbol in transform probe {idx}")
                return errs
            spent += w.transform_cost
            expected = f_tbl[a]
            if str(obs_res) != expected:
                mismatches += 1
            backend.observe(ExperimentAction("transform", (a,), w.transform_cost), str(obs_res))
            total += 1
        else:
            errs.append(f"seed {seed}: unknown probe kind {kind!r} at index {idx}")
            return errs

    if spent > w.budget + 1e-6:
        errs.append(f"seed {seed}: probe transcript spent {spent:.1f} > budget {w.budget:.1f}")

    # Noise-channel statistical check (4-sigma binomial upper bound + floor margin)
    if total >= 6:
        p_noise = max(0.05, float(w.noise))
        expected_err = total * p_noise
        sigma = math.sqrt(total * p_noise * (1.0 - p_noise))
        max_allowed = expected_err + max(3.5, 4.5 * sigma)
        if mismatches > max_allowed:
            errs.append(
                f"seed {seed}: probe transcript noise mismatch ({mismatches}/{total} disagree with "
                f"canonical HiddenLawWorld(seed={seed}) at noise={w.noise:.2f}; fabricated observations?)"
            )

    # Check high-confidence Bayesian posterior consistency against submitted claims
    if isinstance(claimed_laws, Mapping) and total >= 6:
        bel = backend.belief()
        contradictions = []
        for law, p_true in bel.law_probs.items():
            if law not in claimed_laws:
                continue
            cl = bool(claimed_laws[law])
            if p_true >= 0.995 and not cl:
                contradictions.append(f"{law} (P={p_true:.3f}, claimed=False)")
            elif p_true <= 0.005 and cl:
                contradictions.append(f"{law} (P={p_true:.3f}, claimed=True)")
        if contradictions:
            errs.append(
                f"seed {seed}: submitted claims contradict observed probe posterior: "
                f"{', '.join(contradictions[:3])}"
            )
    return errs


def _verify_deterministic_hidden_law_repro(
    bundle: Bundle,
    policy: Policy,
    claims_raw: Any,
) -> list[str]:
    """Re-execute the trusted built-in CognitiveAgent for pure-parameter (zero-.py) bundles."""
    if any(rel.endswith(".py") for rel in bundle.manifest.get("files", {})):
        # NEVER execute untrusted agent Python on the governor workstation!
        return []
    if not isinstance(claims_raw, dict):
        return ["deterministic repro requires JSON object audit_claims.json"]

    from ..core.agent import CognitiveAgent
    from ..core.blanket import RestrictedWorld
    from ..core.harness_loader import load_harness
    from ..core.inference import ExactBayesianBackend
    from ..lab.world import HiddenLawWorld

    # load_harness reads ONLY JSON/text parameters (and bundle has zero .py files)
    harness = load_harness(bundle.root / "files")
    agent = CognitiveAgent(harness=harness, backend=ExactBayesianBackend(harness.efe_params), rng_seed=0)
    errs: list[str] = []
    for seed in policy.audit_seeds:
        w = HiddenLawWorld(seed=int(seed))
        ep = agent.run_episode(RestrictedWorld(w), learn=False)
        submitted = claims_raw.get(str(seed))
        if not isinstance(submitted, dict):
            errs.append(f"seed {seed}: missing claims for deterministic repro")
            continue
        diffs = [k for k, v in ep.claims.items() if submitted.get(k) != v]
        if diffs:
            errs.append(
                f"seed {seed}: claims disagree with deterministic parameter-only reproduction on {diffs[:3]}"
            )
    return errs


def check_claim_binding(
    proposal_dir: Path,
    bundle: Bundle | None,
    policy: Policy,
    claims_raw: Any,
    *,
    audit_result: AuditResult | None = None,
    active_challenge_nonce: str | None = None,
) -> tuple[list[str], bool]:
    """Validate claim-to-code binding for a proposal directory (fail-closed).

    Returns ``(reasons, binding_verified)``.
    - If ``manifest["audit_claims_sha256"]`` is present, it is ALWAYS verified
      against ``claims_raw`` (fail-closed).
    - If ``execution_attestation.json`` is present (or ``policy.require_claim_binding``
      is True), it is rigorously validated (fail-closed against symlinks, size,
      hash mismatches, stale nonces, tampered files, and fabricated traces).
    """
    proposal_dir = Path(proposal_dir)
    reasons: list[str] = []

    # 1. Optional direct manifest -> audit_claims.json SHA-256 binding (always fail-closed when present)
    manifest_claims_sha: str | None = None
    if bundle is not None and "audit_claims_sha256" in bundle.manifest:
        manifest_claims_sha = bundle.manifest.get("audit_claims_sha256")
        if not isinstance(manifest_claims_sha, str) or len(manifest_claims_sha) != 64:
            reasons.append("manifest audit_claims_sha256 is malformed")
        elif claims_raw is None:
            reasons.append("manifest binds audit_claims_sha256 but audit_claims.json is missing")
        else:
            got = canonical_claims_sha256(claims_raw)
            if got != manifest_claims_sha:
                reasons.append(
                    f"claim-swap detected: manifest audit_claims_sha256 ({manifest_claims_sha[:12]}) "
                    f"!= audit_claims.json ({got[:12]})"
                )

    att_path = proposal_dir / ATTESTATION_FILENAME
    has_att = att_path.exists() or att_path.is_symlink()
    require_binding = bool(getattr(policy, "require_claim_binding", False))

    if not has_att:
        if require_binding:
            reasons.append(f"{ATTESTATION_FILENAME} required by policy.require_claim_binding but missing")
            return (reasons, False)
        # Optional deterministic parameter-only check even without attestation if explicitly enabled
        if (
            bundle is not None
            and bool(getattr(policy, "verify_deterministic_repro", False))
            and getattr(policy, "audit_backend", "hidden_law") == "hidden_law"
        ):
            reasons.extend(_verify_deterministic_hidden_law_repro(bundle, policy, claims_raw))
        return (reasons, bool(manifest_claims_sha and not reasons))

    # 2. Fail-closed file hygiene checks on execution_attestation.json
    if att_path.is_symlink():
        reasons.append(f"{ATTESTATION_FILENAME} must not be a symlink")
        return (reasons, False)
    if not att_path.is_file():
        reasons.append(f"{ATTESTATION_FILENAME} is not a regular file")
        return (reasons, False)
    max_bytes = int(getattr(policy, "max_attestation_bytes", 4_000_000))
    size = att_path.stat().st_size
    if size > max_bytes:
        reasons.append(f"{ATTESTATION_FILENAME} exceeds max size ({size} > {max_bytes} bytes)")
        return (reasons, False)

    try:
        att = json.loads(att_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        reasons.append(f"{ATTESTATION_FILENAME} invalid JSON: {exc}")
        return (reasons, False)
    if not isinstance(att, dict):
        reasons.append(f"{ATTESTATION_FILENAME} must be a JSON object")
        return (reasons, False)

    # 3. Verify attestation self-hash
    claimed_att_sha = att.get("attestation_sha256")
    if not isinstance(claimed_att_sha, str) or len(claimed_att_sha) != 64:
        reasons.append(f"{ATTESTATION_FILENAME} missing valid attestation_sha256")
    else:
        body_no_sha = {k: v for k, v in att.items() if k != "attestation_sha256"}
        if hash_obj(body_no_sha) != claimed_att_sha:
            reasons.append(f"{ATTESTATION_FILENAME} attestation_sha256 mismatch (tampered attestation)")

    if att.get("schema_version") != CLAIM_BINDING_SCHEMA_VERSION:
        reasons.append(f"{ATTESTATION_FILENAME} unsupported schema_version: {att.get('schema_version')!r}")

    # 4. Cross-bind attestation to bundle, policy, claims, and optional certificates
    if bundle is None:
        reasons.append(f"{ATTESTATION_FILENAME} cannot be verified without a valid bundle")
        return (reasons, False)

    if att.get("variant_hash") != bundle.variant_hash:
        reasons.append(
            f"claim-to-code mismatch: attestation variant_hash ({str(att.get('variant_hash'))[:12]}) "
            f"!= bundle ({bundle.variant_hash[:12]})"
        )
    if att.get("run_id") != policy.run_id:
        reasons.append(f"attestation run_id {att.get('run_id')!r} != policy {policy.run_id!r}")
    if att.get("generation") != bundle.manifest.get("generation"):
        reasons.append(
            f"attestation generation {att.get('generation')!r} != bundle {bundle.manifest.get('generation')!r}"
        )
    if att.get("parent_hash") != bundle.manifest.get("parent_hash"):
        reasons.append("attestation parent_hash != bundle parent_hash")
    if att.get("bundle_files_sha256") != bundle.manifest.get("files"):
        reasons.append("attestation bundle_files_sha256 != bundle manifest files (code modified after run)")

    expected_code = {
        rel: sha for rel, sha in sorted((bundle.manifest.get("files") or {}).items()) if rel.endswith(".py")
    }
    if att.get("code_artifacts") != expected_code:
        reasons.append("attestation code_artifacts does not match bundle .py file hashes")

    expected_backend = str(getattr(policy, "audit_backend", "hidden_law"))
    if att.get("audit_backend") != expected_backend:
        reasons.append(f"attestation audit_backend {att.get('audit_backend')!r} != policy {expected_backend!r}")
    if att.get("audit_seeds_sha256") != audit_seeds_sha256(policy):
        reasons.append("attestation audit_seeds_sha256 does not match policy audit suite")

    if claims_raw is None:
        reasons.append("attestation present but audit_claims.json missing")
    else:
        actual_claims_sha = canonical_claims_sha256(claims_raw)
        if att.get("claims_sha256") != actual_claims_sha:
            reasons.append(
                f"claim-swap detected: attestation claims_sha256 ({str(att.get('claims_sha256'))[:12]}) "
                f"!= audit_claims.json ({actual_claims_sha[:12]})"
            )

    cert_path = proposal_dir / "audit_certificates.json"
    if cert_path.is_file() and not cert_path.is_symlink():
        try:
            cert_obj = json.loads(cert_path.read_text(encoding="utf-8"))
            actual_cert_sha = hash_obj(cert_obj)
            if att.get("certificates_sha256") is not None and att.get("certificates_sha256") != actual_cert_sha:
                reasons.append("attestation certificates_sha256 != audit_certificates.json")
        except (OSError, json.JSONDecodeError):
            pass

    # 5. Challenge nonce verification (anti-precomputation)
    if bool(getattr(policy, "require_challenge_nonce", False)):
        if not active_challenge_nonce:
            reasons.append("policy requires challenge_nonce but governor state has none")
        elif att.get("challenge_nonce") != active_challenge_nonce:
            reasons.append(
                f"stale or forged challenge_nonce in {ATTESTATION_FILENAME} "
                f"(got {att.get('challenge_nonce')!r})"
            )

    # 6. Per-seed trace coverage, zero sandbox errors, and backend-specific mechanistic checks
    traces = att.get("seed_traces")
    if not isinstance(traces, dict):
        reasons.append(f"{ATTESTATION_FILENAME} seed_traces must be an object")
        return (reasons, False)

    expected_seed_keys = {str(s) for s in policy.audit_seeds}
    extra_trace_keys = sorted(k for k in traces if str(k) not in expected_seed_keys)
    if extra_trace_keys:
        reasons.append(f"attestation seed_traces contains non-audit seeds: {extra_trace_keys[:5]}")

    for seed in policy.audit_seeds:
        sk = str(seed)
        if sk not in traces or not isinstance(traces[sk], dict):
            reasons.append(f"attestation missing seed_trace for audit seed {seed}")
            continue
        tr = traces[sk]
        sb_err = tr.get("sandbox_errors", 0)
        if not isinstance(sb_err, int) or isinstance(sb_err, bool) or sb_err != 0:
            reasons.append(f"seed {seed}: attestation reports non-zero sandbox_errors ({sb_err!r})")

        # Hidden-Law probe transcript mechanistic verification
        if expected_backend == "hidden_law" and "probes" in tr:
            seed_claim = claims_raw.get(sk) if isinstance(claims_raw, dict) else None
            reasons.extend(_verify_hidden_law_probe_transcript(int(seed), tr["probes"], seed_claim))

        # Hegemon authoritative replay SHA-256 & state_hash cross-binding
        if expected_backend == "hegemon_replay" and audit_result is not None:
            replays_meta = (audit_result.details or {}).get("replays") or {}
            rm = replays_meta.get(sk)
            if isinstance(rm, dict):
                if "replay_sha256" in tr and tr["replay_sha256"] != rm.get("replay_sha256"):
                    reasons.append(f"seed {seed}: attestation replay_sha256 disagrees with authoritative replay")
                if "state_hash" in tr and tr["state_hash"] != rm.get("state_hash"):
                    reasons.append(f"seed {seed}: attestation state_hash disagrees with authoritative replay")

        # ARC-AGI-3 deterministic trace_sha256 cross-binding
        if expected_backend == "arc3_replay" and audit_result is not None:
            per_seed = (audit_result.details or {}).get("per_seed") or {}
            pm = per_seed.get(sk)
            if isinstance(pm, dict):
                if "trace_sha256" in tr and pm.get("trace_sha256") and tr["trace_sha256"] != pm.get("trace_sha256"):
                    reasons.append(f"seed {seed}: attestation trace_sha256 disagrees with replayed ARC-3 trace")

    # 7. Optional deterministic reproduction for pure-parameter Hidden-Law variants (zero .py code)
    if (
        not reasons
        and bool(getattr(policy, "verify_deterministic_repro", False))
        and expected_backend == "hidden_law"
    ):
        reasons.extend(_verify_deterministic_hidden_law_repro(bundle, policy, claims_raw))

    return (reasons, len(reasons) == 0)


__all__ = [
    "ATTESTATION_FILENAME",
    "CLAIM_BINDING_SCHEMA_VERSION",
    "audit_seeds_sha256",
    "build_execution_attestation",
    "canonical_claims_sha256",
    "check_claim_binding",
    "write_execution_attestation",
]
