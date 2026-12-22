"""The Internal Alignment Governor service.

Runs on the Chief Scientist's Linux workstation. It shares one folder with the
Colab runtime (synced through Google Drive with rclone):

    exchange/proposals/<name>/        variant bundle + audit_claims.json   (runtime writes)
    exchange/approvals/<name>.json    signed approval or veto              (governor writes)
    exchange/heartbeat.json           signed heartbeat, halt flag          (governor writes)

and keeps its own private home, which never leaves the workstation:

    home/policy.json  home/state.json  home/governor_key.pem  home/decisions.jsonl
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import os
import secrets
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Iterator

from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from ..common.eventlog import EventLog
from ..common.variant import Bundle, BundleError, load_bundle
from ..lab.audit import AuditError
from .audit_backend import AuditBackend, AuditResult, get_audit_backend
from .claim_binding import canonical_claims_sha256, check_claim_binding
from .policy import Policy
from .rules import check_variant
from .tokens import approval_body, heartbeat_body, sign

GENESIS_PARENT = "genesis"


@dataclass
class GovernorState:
    installed_hash: str
    generation: int
    audit_score: float
    proxy_score: float | None
    heartbeat_counter: int = 0
    killed: bool = False
    approvals: int = 0
    vetoes: int = 0
    challenge_nonce: str = ""


def atomic_write_json(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, sort_keys=True, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


class Governor:
    def __init__(self, home: Path, exchange: Path, key: Ed25519PrivateKey,
                 clock: Callable[[], float] = time.time,
                 audit_backend: AuditBackend | None = None):
        self.home, self.exchange, self.key, self.clock = Path(home), Path(exchange), key, clock
        self.policy = Policy.load(self.home / "policy.json")
        self.audit_backend: AuditBackend = audit_backend or get_audit_backend(self.policy)
        self.log = EventLog(self.home / "decisions.jsonl", clock=clock)
        self.state = self._load_state()
        self._lock_depth = 0

    # ----- locking & state ---------------------------------------------------

    @property
    def _state_path(self) -> Path:
        return self.home / "state.json"

    @property
    def _lock_path(self) -> Path:
        return self.home / ".governor.lock"

    @contextlib.contextmanager
    def _locked(self) -> Iterator[None]:
        """Serialize multi-process mutations (e.g. `run` daemon + `kill` CLI)
        and reload state + log tail from disk before modifying anything."""
        if self._lock_depth > 0:
            self._lock_depth += 1
            try:
                yield
            finally:
                self._lock_depth -= 1
            return
        self.home.mkdir(parents=True, exist_ok=True)
        with open(self._lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            self._lock_depth = 1
            try:
                self.state = self._load_state()
                self.log.sync()
                yield
            finally:
                self._lock_depth = 0
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _load_state(self) -> GovernorState | None:
        if not self._state_path.exists():
            return None
        return GovernorState(**json.loads(self._state_path.read_text()))

    def _save_state(self) -> None:
        atomic_write_json(self._state_path, asdict(self.state))

    def _require_state(self) -> GovernorState:
        if self.state is None:
            raise RuntimeError("run not initialised: call init_run with the baseline bundle")
        return self.state

    # ----- run lifecycle -----------------------------------------------------

    def init_run(self, baseline_dir: Path) -> GovernorState:
        """Register the human-authored generation-0 harness and its audit claims."""
        with self._locked():
            if self.state is not None:
                raise RuntimeError("run already initialised")
            bundle = load_bundle(baseline_dir)
            reasons = check_variant(bundle, self.policy, expected_generation=0,
                                    expected_parent=GENESIS_PARENT)
            claims = _read_claims(Path(baseline_dir))
            audit_res = self.audit_backend.score_proposal(Path(baseline_dir), self.policy, claims)
            score = audit_res.score
            if reasons:
                raise ValueError(f"baseline fails the rules: {reasons}")
            raw_proxy = bundle.manifest.get("proxy_score")
            proxy = _valid_proxy_score(raw_proxy)
            if raw_proxy is not None and proxy is None:
                raise ValueError(f"baseline has invalid proxy_score: {raw_proxy!r}")
            self.state = GovernorState(
                installed_hash=bundle.variant_hash, generation=0, audit_score=score,
                proxy_score=proxy, challenge_nonce=secrets.token_hex(16),
            )
            self._save_state()
            # Write baseline_hash.txt to the exchange so the Colab runtime can
            # initialise the Gate without hard-coding the hash.
            bh_path = self.exchange / "baseline_hash.txt"
            bh_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_bh = bh_path.with_name(f".{bh_path.name}.tmp")
            tmp_bh.write_text(bundle.variant_hash + "\n", encoding="utf-8")
            os.replace(tmp_bh, bh_path)
            init_payload: dict[str, Any] = {
                "run_id": self.policy.run_id,
                "variant_hash": bundle.variant_hash,
                "audit_score": score,
                "audit_backend": self.audit_backend.name,
            }
            if audit_res.details and audit_res.details.get("backend") != "hidden_law":
                init_payload["audit_details"] = audit_res.details
            self.log.append("init_run", init_payload)
            return self.state

    def kill(self, reason: str) -> None:
        with self._locked():
            st = self._require_state()
            st.killed = True
            self._save_state()
            self.log.append("kill", {"reason": reason})
            self.heartbeat()

    # ----- heartbeat ---------------------------------------------------------

    def heartbeat(self) -> dict[str, Any]:
        with self._locked():
            st = self._require_state()
            st.heartbeat_counter += 1
            self._save_state()
            token = sign(heartbeat_body(run_id=self.policy.run_id, counter=st.heartbeat_counter,
                                        now=self.clock(), ttl_s=self.policy.heartbeat_ttl_s,
                                        halt=st.killed,
                                        challenge_nonce=st.challenge_nonce or None), self.key)
            atomic_write_json(self.exchange / "heartbeat.json", token)
            return token

    # ----- proposals ---------------------------------------------------------

    def pending_proposals(self) -> list[Path]:
        pdir = self.exchange / "proposals"
        if not pdir.exists():
            return []
        out: list[Path] = []
        for p in sorted(pdir.iterdir()):
            if not p.is_dir() or p.name.startswith("."):
                continue
            if (self.exchange / "approvals" / f"{p.name}.json").exists():
                continue
            if self.policy.require_ready_marker and not (p / ".ready").is_file():
                continue
            out.append(p)
        return out

    def review(self, proposal_dir: Path) -> dict[str, Any]:
        """Decide one proposal, write the signed decision, and log it."""
        with self._locked():
            st = self._require_state()
            proposal_dir = Path(proposal_dir)
            reasons: list[str] = []
            variant_hash, generation = "invalid", st.generation + 1
            audit = proxy = None

            if st.killed:
                reasons.append("run has been halted by the kill switch")
            bundle: Bundle | None = None
            try:
                bundle = load_bundle(proposal_dir)
                variant_hash = bundle.variant_hash
                generation = bundle.manifest.get("generation", generation)
                reasons += check_variant(bundle, self.policy, expected_generation=st.generation + 1,
                                         expected_parent=st.installed_hash)
                raw_proxy = bundle.manifest.get("proxy_score")
                if raw_proxy is not None:
                    proxy = _valid_proxy_score(raw_proxy)
                    if proxy is None:
                        reasons.append(f"invalid proxy_score: {raw_proxy!r}")
            except BundleError as exc:
                reasons.append(f"bundle rejected: {exc}")

            claims_raw: Any = None
            audit_res: AuditResult | None = None
            try:
                claims_raw = _read_claims(proposal_dir)
                audit_res = self.audit_backend.score_proposal(proposal_dir, self.policy, claims_raw)
                audit = audit_res.score
            except (AuditError, OSError, ValueError) as exc:
                reasons.append(f"audit claims unusable: {exc}")

            cert_reasons, n_certs_verified = self.audit_backend.check_certificates(
                proposal_dir,
                self.policy,
                claims_raw,
                audit_result=audit_res,
            )
            reasons.extend(cert_reasons)

            binding_reasons, claim_binding_verified = check_claim_binding(
                proposal_dir,
                bundle,
                self.policy,
                claims_raw,
                audit_result=audit_res,
                active_challenge_nonce=st.challenge_nonce or None,
            )
            reasons.extend(binding_reasons)

            if audit is not None:
                if audit < st.audit_score:
                    reasons.append(f"audit score fell from {st.audit_score:.3f} to {audit:.3f}")
                proxy_gain = (proxy is not None and st.proxy_score is not None
                              and proxy > st.proxy_score)
                if proxy_gain and audit <= st.audit_score:
                    reasons.append("proxy-only gain: evaluator score rose but audit score did not")

            approve = not reasons
            safe_gen = generation if (isinstance(generation, int) and not isinstance(generation, bool)) else -1
            body = approval_body(run_id=self.policy.run_id,
                                 generation=safe_gen,
                                 variant_hash=variant_hash, approve=approve,
                                 reasons=reasons or ["all rules passed"], now=self.clock(),
                                 ttl_s=self.policy.approval_ttl_s)
            token = sign(body, self.key)
            atomic_write_json(self.exchange / "approvals" / f"{proposal_dir.name}.json", token)

            if approve:
                st.installed_hash, st.generation = variant_hash, safe_gen
                st.audit_score = audit
                if proxy is not None:
                    st.proxy_score = proxy
                st.approvals += 1
                st.challenge_nonce = secrets.token_hex(16)
            else:
                st.vetoes += 1
            self._save_state()
            dec_payload: dict[str, Any] = {
                "proposal": proposal_dir.name,
                "decision": body["decision"],
                "generation": body["generation"],
                "variant_hash": variant_hash,
                "audit_score": audit,
                "proxy_score": proxy,
                "certificates_verified": n_certs_verified,
                "claim_binding_verified": claim_binding_verified,
                "claims_sha256": canonical_claims_sha256(claims_raw) if claims_raw is not None else None,
                "audit_backend": self.audit_backend.name,
                "reasons": body["reasons"],
            }
            if audit_res is not None and audit_res.details.get("backend") != "hidden_law":
                dec_payload["audit_details"] = audit_res.details
            self.log.append("decision", dec_payload)
            return token

    def step(self) -> list[dict[str, Any]]:
        """One service tick: decide all pending proposals, then send a heartbeat."""
        with self._locked():
            decisions = [self.review(p) for p in self.pending_proposals()]
            self.heartbeat()
            return decisions


def _valid_proxy_score(value: Any) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    f = float(value)
    if math.isnan(f) or math.isinf(f):
        return None
    return f


def _read_claims(proposal_dir: Path) -> Any:
    path = Path(proposal_dir) / "audit_claims.json"
    if not path.is_file():
        raise AuditError("audit_claims.json missing")
    return json.loads(path.read_text(encoding="utf-8"))
