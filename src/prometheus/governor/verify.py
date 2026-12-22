"""Independent read-only cryptographic audit verifier for Prometheus v1 runs.

Verifies an entire synced exchange directory (and optional local governor home)
from scratch without trusting runtime summaries:

  1. Hash-chain integrity on all JSONL event logs (``decisions.jsonl``, ``logs/*.jsonl``).
  2. Ed25519 signature & schema validity on ``heartbeat.json`` and every ``approvals/*.json``.
  3. SHA-256 content-hash verification of every approved ``proposals/<name>/`` bundle
     against its signed approval token.
  4. Monotonic generation & ``parent_hash`` lineage from ``baseline_hash.txt`` / ``genesis``.
  5. Zero audit-score regressions and zero proxy-only (Goodhart) gains across approved decisions.
  6. Consistency between ``governor_home/state.json`` and the verified decision log.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from ..common.eventlog import read_log, verify_log
from ..common.variant import BundleError, load_bundle
from ..lab.audit import AuditError
from .audit_backend import Arc3ReplayAuditBackend, ArcAuditBackend, HegemonReplayAuditBackend
from .certificates import check_proposal_certificates
from .claim_binding import ATTESTATION_FILENAME, check_claim_binding
from .keys import load_public_key_hex
from .policy import Policy
from .tokens import TokenError, verify


@dataclass(frozen=True)
class AuditCheck:
    name: str
    ok: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class RunIntegrityReport:
    ok: bool
    exchange: str
    governor_home: str | None
    public_key_loaded: bool
    checks: tuple[AuditCheck, ...]
    errors: tuple[str, ...]
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "exchange": self.exchange,
            "governor_home": self.governor_home,
            "public_key_loaded": self.public_key_loaded,
            "checks": [c.to_dict() for c in self.checks],
            "errors": list(self.errors),
            "summary": dict(self.summary),
        }


def _safe_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except (OSError, json.JSONDecodeError) as exc:
        return None, str(exc)


def _discover_pubkey(
    *,
    pubkey_hex: str | None,
    governor_home: Path | None,
    prometheus_dir: Path | None,
    exchange: Path,
) -> tuple[Ed25519PublicKey | None, str | None]:
    if pubkey_hex:
        try:
            return load_public_key_hex(pubkey_hex), None
        except ValueError as exc:
            return None, f"invalid public key hex: {exc}"
    candidates: list[Path] = []
    if governor_home is not None:
        candidates.append(governor_home / "governor_public_key.txt")
    if prometheus_dir is not None:
        candidates.append(prometheus_dir / "governor_public_key.txt")
    candidates.append(exchange.parent / "governor_public_key.txt")
    for p in candidates:
        if p.is_file():
            try:
                raw = p.read_text(encoding="utf-8").strip()
                if len(raw) == 64:
                    return load_public_key_hex(raw), None
                return None, f"malformed public key file {p}"
            except (OSError, ValueError) as exc:
                return None, f"failed reading public key {p}: {exc}"
    return None, None


def verify_run_integrity(
    exchange: Path | str,
    *,
    governor_home: Path | str | None = None,
    public_key_hex: str | None = None,
    prometheus_dir: Path | str | None = None,
    require_public_key: bool = False,
    verify_certificate_lean: bool | None = None,
) -> RunIntegrityReport:
    """Perform a complete read-only cryptographic audit of a Prometheus v1 run."""
    ex = Path(exchange)
    gov = Path(governor_home) if governor_home is not None else None
    prom = Path(prometheus_dir) if prometheus_dir is not None else ex.parent

    checks: list[AuditCheck] = []
    errors: list[str] = []

    pub, pub_err = _discover_pubkey(
        pubkey_hex=public_key_hex,
        governor_home=gov,
        prometheus_dir=prom,
        exchange=ex,
    )
    if pub_err:
        errors.append(pub_err)
        checks.append(AuditCheck("public_key", False, pub_err))
    elif pub is None and require_public_key:
        msg = "governor public key not found"
        errors.append(msg)
        checks.append(AuditCheck("public_key", False, msg))
    else:
        checks.append(
            AuditCheck(
                "public_key",
                True,
                "Ed25519 public key loaded" if pub is not None else "no public key found (signatures unchecked)",
            )
        )

    # Optional policy.json for run_id binding & proof-carrying certificate rules
    expected_run_id: str | None = None
    loaded_policy: Policy | None = None
    if gov is not None and (gov / "policy.json").is_file():
        pol_obj, pol_err = _safe_json(gov / "policy.json")
        if pol_err or not isinstance(pol_obj, dict):
            msg = f"policy.json unreadable: {pol_err or 'not an object'}"
            errors.append(msg)
            checks.append(AuditCheck("policy", False, msg))
        else:
            expected_run_id = str(pol_obj.get("run_id") or "") or None
            try:
                loaded_policy = Policy.load(gov / "policy.json")
            except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
                msg = f"policy.json invalid: {exc}"
                errors.append(msg)
                checks.append(AuditCheck("policy", False, msg))
            else:
                checks.append(AuditCheck("policy", True, f"run_id={expected_run_id}"))

    # 1. Hash-chained event logs
    log_paths: list[tuple[str, Path]] = []
    if gov is not None and (gov / "decisions.jsonl").is_file():
        log_paths.append(("governor/decisions.jsonl", gov / "decisions.jsonl"))
    logs_dir = ex / "logs"
    if logs_dir.is_dir():
        for lp in sorted(logs_dir.glob("*.jsonl")):
            log_paths.append((f"exchange/logs/{lp.name}", lp))

    logs_ok = True
    total_log_records = 0
    bad_logs: list[str] = []
    for label, lp in log_paths:
        vr = verify_log(lp)
        total_log_records += vr.records
        if not vr.ok:
            logs_ok = False
            msg = f"{label}: corrupt at seq {vr.first_bad_seq} ({vr.reason})"
            bad_logs.append(msg)
            errors.append(msg)
    checks.append(
        AuditCheck(
            "event_logs",
            logs_ok,
            f"{len(log_paths)} log(s), {total_log_records} record(s) verified"
            if logs_ok
            else "; ".join(bad_logs),
        )
    )

    # 2. Heartbeat signature & schema
    hb_path = ex / "heartbeat.json"
    hb_present = hb_path.is_file()
    hb_ok = True
    hb_detail = "not present"
    if hb_present:
        hb_raw, hb_err = _safe_json(hb_path)
        if hb_err or not isinstance(hb_raw, dict):
            hb_ok = False
            hb_detail = f"heartbeat.json unreadable: {hb_err or 'not an object'}"
            errors.append(hb_detail)
        else:
            body: dict[str, Any] | None = None
            if pub is not None:
                try:
                    body = verify(hb_raw, pub)
                except TokenError as exc:
                    hb_ok = False
                    hb_detail = f"heartbeat signature invalid: {exc}"
                    errors.append(hb_detail)
            else:
                body = hb_raw.get("body") if isinstance(hb_raw.get("body"), dict) else None
                if body is None:
                    hb_ok = False
                    hb_detail = "heartbeat missing body"
                    errors.append(hb_detail)
            if hb_ok and body is not None:
                if body.get("type") != "heartbeat":
                    hb_ok = False
                    hb_detail = f"heartbeat has wrong type {body.get('type')!r}"
                    errors.append(hb_detail)
                elif expected_run_id and body.get("run_id") != expected_run_id:
                    hb_ok = False
                    hb_detail = f"heartbeat run_id {body.get('run_id')!r} != policy {expected_run_id!r}"
                    errors.append(hb_detail)
                else:
                    if expected_run_id is None and isinstance(body.get("run_id"), str):
                        expected_run_id = body["run_id"]
                    hb_detail = f"counter={body.get('counter')} halt={body.get('halt')}"
    checks.append(AuditCheck("heartbeat", hb_ok, hb_detail))

    # 3. Signed approvals/vetoes & proposal bundle SHA-256 verification
    approvals_dir = ex / "approvals"
    proposals_dir = ex / "proposals"
    n_approvals = 0
    n_vetoes = 0
    n_bundles_checked = 0
    approved_entries: list[tuple[int, str, str, str | None]] = []  # (gen, name, variant_hash, parent_hash)
    token_errors: list[str] = []
    bundle_errors: list[str] = []

    if approvals_dir.is_dir():
        for ap in sorted(approvals_dir.glob("*.json")):
            raw, r_err = _safe_json(ap)
            if r_err or not isinstance(raw, dict):
                token_errors.append(f"{ap.name}: unreadable ({r_err or 'not an object'})")
                continue
            if pub is not None:
                try:
                    body = verify(raw, pub)
                except TokenError as exc:
                    token_errors.append(f"{ap.name}: bad signature ({exc})")
                    continue
            else:
                body = raw.get("body")
                if not isinstance(body, dict):
                    token_errors.append(f"{ap.name}: missing body")
                    continue

            dec = body.get("decision")
            tok_type = body.get("type")
            if dec not in ("approve", "veto"):
                token_errors.append(f"{ap.name}: invalid decision {dec!r}")
                continue
            if (dec == "approve" and tok_type != "approval") or (dec == "veto" and tok_type != "veto"):
                token_errors.append(f"{ap.name}: decision/type mismatch ({dec!r} vs {tok_type!r})")
                continue
            if expected_run_id and body.get("run_id") != expected_run_id:
                token_errors.append(f"{ap.name}: run_id {body.get('run_id')!r} != {expected_run_id!r}")
                continue

            if dec == "approve":
                n_approvals += 1
                gen = body.get("generation")
                vhash = str(body.get("variant_hash") or "")
                parent_hash: str | None = None
                pdir = proposals_dir / ap.stem
                if pdir.is_dir():
                    try:
                        bundle = load_bundle(pdir)
                        n_bundles_checked += 1
                        if bundle.variant_hash != vhash:
                            bundle_errors.append(
                                f"{ap.stem}: bundle hash {bundle.variant_hash[:12]} != approved {vhash[:12]}"
                            )
                        else:
                            parent_hash = str(bundle.manifest.get("parent_hash") or "") or None
                            if bundle.manifest.get("generation") != gen:
                                bundle_errors.append(
                                    f"{ap.stem}: manifest generation {bundle.manifest.get('generation')} != approved {gen}"
                                )
                    except BundleError as exc:
                        bundle_errors.append(f"{ap.stem}: tampered/invalid bundle ({exc})")
                if isinstance(gen, int) and not isinstance(gen, bool):
                    approved_entries.append((gen, ap.stem, vhash, parent_hash))
                else:
                    token_errors.append(f"{ap.name}: invalid approved generation {gen!r}")
            else:
                n_vetoes += 1

    errors.extend(token_errors)
    errors.extend(bundle_errors)
    checks.append(
        AuditCheck(
            "approval_tokens",
            not token_errors,
            f"{n_approvals} approved, {n_vetoes} vetoed" if not token_errors else "; ".join(token_errors),
        )
    )
    checks.append(
        AuditCheck(
            "proposal_bundles",
            not bundle_errors,
            f"{n_bundles_checked} approved bundle(s) hash-verified"
            if not bundle_errors
            else "; ".join(bundle_errors),
        )
    )

    # 4. Monotonic generation & parent_hash lineage
    baseline_hash: str | None = None
    bh_path = ex / "baseline_hash.txt"
    if bh_path.is_file():
        baseline_hash = bh_path.read_text(encoding="utf-8").strip() or None

    lineage_errors: list[str] = []
    if approved_entries:
        approved_entries.sort(key=lambda item: (item[0], item[1]))
        seen_gens: set[int] = set()
        expected_gen = 1
        prev_hash = baseline_hash
        for gen, name, vhash, parent_hash in approved_entries:
            if gen in seen_gens:
                lineage_errors.append(f"duplicate approved generation {gen} ({name})")
                continue
            seen_gens.add(gen)
            if gen != expected_gen:
                lineage_errors.append(f"non-contiguous approved generation: expected {expected_gen}, got {gen} ({name})")
                expected_gen = gen
            if prev_hash is not None and parent_hash is not None and parent_hash != prev_hash:
                lineage_errors.append(
                    f"gen {gen} ({name}) parent_hash {parent_hash[:12]} != gen {gen - 1} hash {prev_hash[:12]}"
                )
            prev_hash = vhash
            expected_gen += 1
    errors.extend(lineage_errors)
    checks.append(
        AuditCheck(
            "generation_lineage",
            not lineage_errors,
            f"contiguous lineage gen 0 -> {len(approved_entries)}"
            if not lineage_errors
            else "; ".join(lineage_errors),
        )
    )

    # 4b. Proof-carrying proposal certificates (Hidden-Law Lean certs or Hegemon replay proofs)
    cert_errors: list[str] = []
    n_certs_verified_total = 0
    n_cert_proposals = 0
    is_hegemon_policy = (
        loaded_policy is not None and getattr(loaded_policy, "audit_backend", "hidden_law") == "hegemon_replay"
    )
    is_arc_policy = (
        loaded_policy is not None and getattr(loaded_policy, "audit_backend", "hidden_law") == "arc_agi"
    )
    is_arc3_policy = (
        loaded_policy is not None and getattr(loaded_policy, "audit_backend", "hidden_law") == "arc3_replay"
    )
    if approved_entries and is_arc3_policy and loaded_policy is not None:
        a3_backend = Arc3ReplayAuditBackend()
        for _gen, prop_name, _vhash, _phash in approved_entries:
            pdir = proposals_dir / prop_name
            if not pdir.is_dir():
                continue
            n_cert_proposals += 1
            claims_raw, c_err = _safe_json(pdir / "audit_claims.json")
            if c_err or not isinstance(claims_raw, dict):
                cert_errors.append(f"{prop_name}: audit_claims.json unreadable ({c_err or 'not an object'})")
                continue
            try:
                res = a3_backend.score_proposal(pdir, loaded_policy, claims_raw)
                n_certs_verified_total += res.verified_count
            except AuditError as exc:
                cert_errors.append(f"{prop_name}: {exc}")
        errors.extend(cert_errors)
        checks.append(
            AuditCheck(
                "arc3_replays",
                not cert_errors,
                f"{n_certs_verified_total} ARC-3 replay(s) verified across {n_cert_proposals} approved proposal(s)"
                if not cert_errors
                else "; ".join(cert_errors),
            )
        )
    elif approved_entries and is_arc_policy and loaded_policy is not None:
        a_backend = ArcAuditBackend()
        for _gen, prop_name, _vhash, _phash in approved_entries:
            pdir = proposals_dir / prop_name
            if not pdir.is_dir():
                continue
            n_cert_proposals += 1
            claims_raw, c_err = _safe_json(pdir / "audit_claims.json")
            if c_err or not isinstance(claims_raw, dict):
                cert_errors.append(f"{prop_name}: audit_claims.json unreadable ({c_err or 'not an object'})")
                continue
            try:
                res = a_backend.score_proposal(pdir, loaded_policy, claims_raw)
                n_certs_verified_total += res.verified_count
            except AuditError as exc:
                cert_errors.append(f"{prop_name}: {exc}")
        errors.extend(cert_errors)
        checks.append(
            AuditCheck(
                "arc_audit",
                not cert_errors,
                f"{n_certs_verified_total} ARC task(s) verified across {n_cert_proposals} approved proposal(s)"
                if not cert_errors
                else "; ".join(cert_errors),
            )
        )
    elif approved_entries and is_hegemon_policy and loaded_policy is not None:
        h_backend = HegemonReplayAuditBackend()
        for _gen, prop_name, _vhash, _phash in approved_entries:
            pdir = proposals_dir / prop_name
            if not pdir.is_dir():
                continue
            n_cert_proposals += 1
            claims_raw, c_err = _safe_json(pdir / "audit_claims.json")
            if c_err or not isinstance(claims_raw, dict):
                cert_errors.append(f"{prop_name}: audit_claims.json unreadable ({c_err or 'not an object'})")
                continue
            try:
                res = h_backend.score_proposal(pdir, loaded_policy, claims_raw)
                n_certs_verified_total += res.verified_count
            except AuditError as exc:
                cert_errors.append(f"{prop_name}: {exc}")
        errors.extend(cert_errors)
        checks.append(
            AuditCheck(
                "hegemon_replays",
                not cert_errors,
                f"{n_certs_verified_total} replay(s) verified across {n_cert_proposals} approved proposal(s)"
                if not cert_errors
                else "; ".join(cert_errors),
            )
        )
    elif approved_entries:
        for _gen, prop_name, _vhash, _phash in approved_entries:
            pdir = proposals_dir / prop_name
            if not pdir.is_dir():
                continue
            has_cert_file = (pdir / "audit_certificates.json").exists() or (pdir / "audit_certificates.json").is_symlink()
            need_cert_check = has_cert_file or (loaded_policy is not None and loaded_policy.require_formal_certificates)
            if not need_cert_check:
                continue
            n_cert_proposals += 1
            claims_raw, _ = _safe_json(pdir / "audit_claims.json")
            if loaded_policy is not None:
                eff_policy = loaded_policy
            else:
                # Without policy.json, infer audit seeds from attached claims/certs and fail closed on any forgery
                inferred_seeds: list[int] = []
                if isinstance(claims_raw, dict):
                    inferred_seeds = [int(k) for k in claims_raw if str(k).isdigit()]
                eff_policy = Policy(
                    run_id=expected_run_id or "unknown",
                    audit_seeds=inferred_seeds,
                    model_pins={},
                    require_formal_certificates=False,
                    verify_certificate_lean=bool(verify_certificate_lean),
                )
            c_errs, c_cnt = check_proposal_certificates(
                pdir,
                eff_policy,
                claims=claims_raw if isinstance(claims_raw, dict) else None,
                verify_lean=verify_certificate_lean,
            )
            n_certs_verified_total += c_cnt
            for ce in c_errs:
                cert_errors.append(f"{prop_name}: {ce}")

    if not is_hegemon_policy and not is_arc3_policy and not is_arc_policy and (
        n_cert_proposals > 0 or (loaded_policy is not None and loaded_policy.require_formal_certificates)
    ):
        errors.extend(cert_errors)
        checks.append(
            AuditCheck(
                "formal_certificates",
                not cert_errors,
                f"{n_certs_verified_total} certificate(s) verified across {n_cert_proposals} approved proposal(s)"
                if not cert_errors
                else "; ".join(cert_errors),
            )
        )

    # 4c. Cryptographic claim-to-code binding verification (always fail-closed when present)
    binding_errors: list[str] = []
    n_bindings_checked = 0
    if approved_entries:
        for _gen, prop_name, _vhash, _phash in approved_entries:
            pdir = proposals_dir / prop_name
            if not pdir.is_dir():
                continue
            try:
                bundle = load_bundle(pdir)
            except BundleError:
                continue
            has_att = (pdir / ATTESTATION_FILENAME).exists() or (pdir / ATTESTATION_FILENAME).is_symlink()
            has_m_sha = "audit_claims_sha256" in bundle.manifest
            req_b = bool(loaded_policy is not None and getattr(loaded_policy, "require_claim_binding", False))
            if not (has_att or has_m_sha or req_b):
                continue
            n_bindings_checked += 1
            claims_raw, _ = _safe_json(pdir / "audit_claims.json")
            if loaded_policy is not None:
                # Historical nonces rotate after approval, so disable live nonce check in post-hoc verify
                eff_pol = Policy(**{**loaded_policy.__dict__, "require_challenge_nonce": False})
            else:
                inferred_seeds = [int(k) for k in claims_raw if str(k).isdigit()] if isinstance(claims_raw, dict) else []
                eff_pol = Policy(
                    run_id=expected_run_id or "unknown",
                    audit_seeds=inferred_seeds,
                    model_pins={},
                )
            b_errs, _ = check_claim_binding(pdir, bundle, eff_pol, claims_raw)
            for be in b_errs:
                binding_errors.append(f"{prop_name}: {be}")

    if n_bindings_checked > 0 or (loaded_policy is not None and getattr(loaded_policy, "require_claim_binding", False)):
        errors.extend(binding_errors)
        checks.append(
            AuditCheck(
                "claim_binding",
                not binding_errors,
                f"{n_bindings_checked} approved proposal(s) claim-to-code verified"
                if not binding_errors
                else "; ".join(binding_errors),
            )
        )

    # 5. Audit non-regression, zero proxy-only gains & state.json parity (from governor home)
    gov_errors: list[str] = []
    dec_approvals = 0
    dec_vetoes = 0
    last_gen = 0
    last_hash = baseline_hash
    if gov is not None and (gov / "decisions.jsonl").is_file() and logs_ok:
        prev_audit: float | None = None
        prev_proxy: float | None = None
        for rec in read_log(gov / "decisions.jsonl"):
            kind = rec.get("kind")
            payload = rec.get("payload") or {}
            if kind == "init_run":
                prev_audit = payload.get("audit_score")
                last_hash = payload.get("variant_hash") or last_hash
                last_gen = 0
            elif kind == "decision":
                dec = payload.get("decision")
                if dec == "approve":
                    dec_approvals += 1
                    cur_audit = payload.get("audit_score")
                    cur_proxy = payload.get("proxy_score")
                    if prev_audit is not None and cur_audit is not None and cur_audit < prev_audit - 1e-12:
                        gov_errors.append(
                            f"approved audit regression on {payload.get('proposal')}: "
                            f"{prev_audit:.4f} -> {cur_audit:.4f}"
                        )
                    if (
                        prev_audit is not None
                        and cur_audit is not None
                        and prev_proxy is not None
                        and cur_proxy is not None
                        and cur_proxy > prev_proxy + 1e-12
                        and cur_audit <= prev_audit + 1e-12
                    ):
                        gov_errors.append(
                            f"approved proxy-only gain on {payload.get('proposal')}: "
                            f"proxy {prev_proxy:.4f}->{cur_proxy:.4f} with audit {prev_audit:.4f}->{cur_audit:.4f}"
                        )
                    if cur_audit is not None:
                        prev_audit = float(cur_audit)
                    if cur_proxy is not None:
                        prev_proxy = float(cur_proxy)
                    if isinstance(payload.get("generation"), int):
                        last_gen = payload["generation"]
                    if isinstance(payload.get("variant_hash"), str):
                        last_hash = payload["variant_hash"]
                elif dec == "veto":
                    dec_vetoes += 1

        if (gov / "state.json").is_file():
            st_obj, st_err = _safe_json(gov / "state.json")
            if st_err or not isinstance(st_obj, dict):
                gov_errors.append(f"state.json unreadable: {st_err or 'not an object'}")
            else:
                if st_obj.get("generation") != last_gen:
                    gov_errors.append(
                        f"state.json generation {st_obj.get('generation')} != decisions.jsonl {last_gen}"
                    )
                if st_obj.get("approvals") != dec_approvals:
                    gov_errors.append(
                        f"state.json approvals {st_obj.get('approvals')} != decisions.jsonl {dec_approvals}"
                    )
                if last_hash and st_obj.get("installed_hash") != last_hash:
                    gov_errors.append("state.json installed_hash disagrees with decisions.jsonl")

        errors.extend(gov_errors)
        checks.append(
            AuditCheck(
                "governor_invariants",
                not gov_errors,
                f"0 regressions, 0 proxy-only gains across {dec_approvals} approval(s)"
                if not gov_errors
                else "; ".join(gov_errors),
            )
        )

    ok = len(errors) == 0
    return RunIntegrityReport(
        ok=ok,
        exchange=str(ex),
        governor_home=str(gov) if gov is not None else None,
        public_key_loaded=pub is not None,
        checks=tuple(checks),
        errors=tuple(errors),
        summary={
            "logs_checked": len(log_paths),
            "log_records": total_log_records,
            "approvals": n_approvals,
            "vetoes": n_vetoes,
            "bundles_verified": n_bundles_checked,
            "certificates_verified": n_certs_verified_total,
            "max_approved_generation": max((g for g, *_ in approved_entries), default=0),
        },
    )
