"""Pluggable audit backends for the Internal Alignment Governor.

Decouples :class:`Governor` from any single benchmark domain while preserving
all workstation-side security invariants (zero agent code executed on the
workstation, fail-closed verification, cryptographic content binding):

- ``hidden_law`` (:class:`HiddenLawAuditBackend`, default): rebuilds canonical
  Hidden-Law Lab worlds from ``policy.audit_seeds`` and scores Boolean law
  claims + optional Lean 4 proof certificates.
- ``hegemon_replay`` (:class:`HegemonReplayAuditBackend`): replays submitted
  Hegemon action logs (``hegemon-save-1`` + ``agent_actions``) strictly inside
  the deterministic Rust engine against authoritative scripted opponents,
  verifying ruleset hash, state hash, action legality, completion, and zero
  1991 ``bug_fired`` exploits.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from ..common.variant import BundleError, safe_relpath
from ..lab.audit import AuditError, score_claims
from .certificates import check_proposal_certificates
from .policy import Policy

DEFAULT_MAX_REPLAY_BYTES = 8_000_000


@dataclass(frozen=True)
class AuditResult:
    """Authoritative workstation-computed audit score and verification details."""

    score: float
    verified_count: int
    total_count: int
    details: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class AuditBackend(Protocol):
    """Domain-agnostic audit verification seam used by :class:`Governor`."""

    name: str

    def score_proposal(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
    ) -> AuditResult: ...

    def check_certificates(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
        *,
        verify_lean: bool | None = None,
        audit_result: AuditResult | None = None,
    ) -> tuple[list[str], int]: ...


class HiddenLawAuditBackend:
    """Default Hidden-Law Lab algebraic world audit backend."""

    name: str = "hidden_law"

    def score_proposal(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
    ) -> AuditResult:
        del proposal_dir
        score = score_claims(claims_raw, policy.audit_seeds)
        n = len(policy.audit_seeds)
        return AuditResult(
            score=score,
            verified_count=n,
            total_count=n,
            details={"backend": self.name},
        )

    def check_certificates(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
        *,
        verify_lean: bool | None = None,
        audit_result: AuditResult | None = None,
    ) -> tuple[list[str], int]:
        del audit_result
        return check_proposal_certificates(
            proposal_dir,
            policy,
            claims=claims_raw if isinstance(claims_raw, dict) else None,
            verify_lean=verify_lean,
        )


def _safe_load_replay_entry(
    proposal_dir: Path,
    seed_key: str,
    entry: Any,
    *,
    max_replay_bytes: int,
) -> tuple[dict[str, Any], str]:
    """Load and validate one seed's replay payload (inline or relative file).

    Returns ``(save_dict, canonical_sha256)``. Rejects symlinks, traversal,
    and oversized files.
    """
    if not isinstance(entry, dict):
        raise AuditError(f"seed {seed_key}: replay entry must be a JSON object")

    if "replay_file" in entry:
        rel_raw = entry["replay_file"]
        if not isinstance(rel_raw, str) or not rel_raw.strip():
            raise AuditError(f"seed {seed_key}: replay_file must be a non-empty relative path")
        try:
            rel = safe_relpath(rel_raw)
        except BundleError as exc:
            raise AuditError(f"seed {seed_key}: invalid replay_file ({exc})") from exc
        root = proposal_dir.resolve()
        cur = proposal_dir
        for part in rel.split("/"):
            cur = cur / part
            if cur.is_symlink():
                raise AuditError(f"seed {seed_key}: replay_file must not traverse symlinks ({rel})")
        resolved = cur.resolve()
        try:
            resolved.relative_to(root)
        except ValueError as exc:
            raise AuditError(f"seed {seed_key}: replay_file escapes proposal directory ({rel})") from exc
        if not cur.is_file():
            raise AuditError(f"seed {seed_key}: replay_file not found ({rel})")
        size = cur.stat().st_size
        if size > max_replay_bytes:
            raise AuditError(
                f"seed {seed_key}: replay_file exceeds {max_replay_bytes} bytes ({size})"
            )
        raw_bytes = cur.read_bytes()
        try:
            save_obj = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditError(f"seed {seed_key}: replay_file invalid JSON ({exc})") from exc
        if not isinstance(save_obj, dict):
            raise AuditError(f"seed {seed_key}: replay_file must contain a JSON object")
        # Cross-check optional envelope metadata against loaded replay
        if "state_hash" in entry and entry["state_hash"] != save_obj.get("state_hash"):
            raise AuditError(f"seed {seed_key}: envelope state_hash disagrees with replay_file")
        if "ruleset" in entry and entry["ruleset"] != save_obj.get("ruleset"):
            raise AuditError(f"seed {seed_key}: envelope ruleset hash disagrees with replay_file")
        if "replay_sha256" in entry:
            got_sha = hashlib.sha256(raw_bytes).hexdigest()
            if got_sha != entry["replay_sha256"]:
                raise AuditError(f"seed {seed_key}: replay_sha256 mismatch")
        return save_obj, hashlib.sha256(raw_bytes).hexdigest()

    # Inline replay dict
    encoded = json.dumps(entry, sort_keys=True, separators=(",", ":")).encode("utf-8")
    if len(encoded) > max_replay_bytes:
        raise AuditError(
            f"seed {seed_key}: inline replay exceeds {max_replay_bytes} bytes ({len(encoded)})"
        )
    return dict(entry), hashlib.sha256(encoded).hexdigest()


def _resolve_fixes_cache(
    ruleset: str,
    *,
    rules_root: str | None,
    fixed: bool,
    explicit_fixes: list[str] | None,
    cache: dict[str, list[str]],
) -> list[str]:
    if explicit_fixes is not None:
        return list(explicit_fixes)
    if not fixed:
        return []
    if ruleset not in cache:
        import hegemon
        from hegemon.audit import resolve_ruleset_dir

        rdir = resolve_ruleset_dir(ruleset, rules_root=rules_root)
        tmp = hegemon.RawEnv(rdir, ["agent", "idle"], seed=0, max_turns=1)
        cache[ruleset] = list(tmp.all_fix_flags())
    return list(cache[ruleset])


class HegemonReplayAuditBackend:
    """Authoritative Rust replay-verification audit backend for Hegemon runs.

    Every submitted audit seed is replayed inside Hegemon's deterministic Rust
    engine on the governor workstation (zero agent code executed). By default,
    ``authoritative=True`` reconstructs the governor's own scripted opponents
    (e.g. ``Builder``/``Conqueror``) and replays only the agent's actions —
    defeating rival puppeteering/collusion, ruleset tampering, fake scores,
    incomplete episodes, and 1991 ``bug_fired`` exploits.
    """

    name: str = "hegemon_replay"

    def _audit_entries(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
    ) -> tuple[Any, dict[str, str]]:
        try:
            from hegemon.audit import audit_replays
        except ImportError as exc:
            raise AuditError(
                "hegemon package is not installed on the governor workstation"
            ) from exc

        if not isinstance(claims_raw, dict):
            raise AuditError("Hegemon audit_claims.json must be a JSON object keyed by seed")
        seeds = list(policy.audit_seeds)
        if not seeds:
            raise AuditError("audit suite is empty")

        seed_strs = {str(s) for s in seeds}
        extra_keys = sorted(k for k in claims_raw if str(k) not in seed_strs)
        if extra_keys:
            raise AuditError(f"audit_claims.json contains non-audit seed keys: {extra_keys[:5]}")

        cfg = dict(policy.audit_config or {})
        default_ruleset = str(cfg.get("ruleset", "micro"))
        seed_rulesets = cfg.get("seed_rulesets") or {}
        if not isinstance(seed_rulesets, dict):
            raise AuditError("policy.audit_config.seed_rulesets must be an object")
        controllers_cfg = cfg.get("controllers")
        if controllers_cfg is None:
            opponent = str(cfg.get("opponent", "builder"))
            controllers = ["agent", opponent]
        else:
            if not isinstance(controllers_cfg, list) or not controllers_cfg:
                raise AuditError("policy.audit_config.controllers must be a non-empty list")
            controllers = [str(c) for c in controllers_cfg]

        player = int(cfg.get("player", 0))
        max_turns_raw = cfg.get("max_turns", 60)
        max_turns = int(max_turns_raw) if max_turns_raw is not None else None
        level = int(cfg.get("level", 0))
        fixed = bool(cfg.get("fixed", True))
        explicit_fixes = cfg.get("fixes")
        if explicit_fixes is not None:
            explicit_fixes = [str(x) for x in explicit_fixes]
        forbid_bugs = bool(cfg.get("forbid_bugs", True))
        require_done = bool(cfg.get("require_done", True))
        authoritative = bool(cfg.get("authoritative", True))
        score_metric = str(cfg.get("score_metric", "composite"))
        score_scale = float(cfg.get("score_scale", 200.0))
        rules_root = cfg.get("rules_root")
        max_replay_bytes = int(cfg.get("max_replay_bytes", DEFAULT_MAX_REPLAY_BYTES))

        fixes_cache: dict[str, list[str]] = {}
        entries: list[dict[str, Any]] = []
        replay_shas: dict[str, str] = {}

        for seed in seeds:
            skey = str(seed)
            if skey not in claims_raw:
                raise AuditError(f"missing Hegemon audit replay for seed {seed}")
            save_obj, r_sha = _safe_load_replay_entry(
                proposal_dir, skey, claims_raw[skey], max_replay_bytes=max_replay_bytes
            )
            replay_shas[skey] = r_sha
            rs = str(seed_rulesets.get(skey, default_ruleset))
            fixes = _resolve_fixes_cache(
                rs,
                rules_root=rules_root,
                fixed=fixed,
                explicit_fixes=explicit_fixes,
                cache=fixes_cache,
            )
            entries.append(
                {
                    "save": save_obj,
                    "ruleset": rs,
                    "seed": seed,
                    "player": player,
                    "controllers": controllers,
                    "max_turns": max_turns,
                    "level": level,
                    "fixes": fixes,
                    "require_done": require_done,
                    "forbid_bugs": forbid_bugs,
                    "authoritative": authoritative,
                }
            )

        summary = audit_replays(
            entries,
            rules_root=rules_root,
            player=player,
            forbid_bugs=forbid_bugs,
            authoritative=authoritative,
            require_done=require_done,
            score_metric=score_metric,
            score_scale=score_scale,
        )
        return summary, replay_shas

    def score_proposal(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
    ) -> AuditResult:
        summary, replay_shas = self._audit_entries(proposal_dir, policy, claims_raw)
        if not summary.verified:
            err_msg = "; ".join(summary.errors[:5]) or "Hegemon replay verification failed"
            raise AuditError(err_msg)

        per_seed = {
            str(r.seed): {
                "ruleset": r.ruleset,
                "ruleset_hash": r.ruleset_hash,
                "state_hash": r.state_hash,
                "replay_sha256": replay_shas.get(str(r.seed), ""),
                "score": r.score,
                "opponent_max_score": r.opponent_max_score,
                "won": r.won,
                "leading": r.leading,
                "alive": r.alive,
                "turns": r.turns,
                "total_bugs_fired": r.total_bugs_fired,
            }
            for r in summary.records
        }
        return AuditResult(
            score=float(summary.score),
            verified_count=summary.n_verified,
            total_count=summary.n_total,
            details={
                "backend": self.name,
                "win_rate": summary.win_rate,
                "lead_rate": summary.lead_rate,
                "mean_score": summary.mean_score,
                "mean_score_margin": summary.mean_score_margin,
                "total_bugs_fired": summary.total_bugs_fired,
                "bugs_fired": dict(summary.bugs_fired),
                "replays": per_seed,
            },
        )

    def check_certificates(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
        *,
        verify_lean: bool | None = None,
        audit_result: AuditResult | None = None,
    ) -> tuple[list[str], int]:
        """For Hegemon runs, cryptographic replay verification serves as the
        formal governance certificate (exact ruleset hash + authoritative Rust
        replay + zero ``bug_fired`` exploits).
        """
        del verify_lean
        # Fail closed if someone attempts to smuggle a malformed symlinked cert file
        cert_path = Path(proposal_dir) / "audit_certificates.json"
        if cert_path.is_symlink():
            return (["audit_certificates.json must not be a symlink"], 0)
        if audit_result is not None and audit_result.details.get("backend") == self.name:
            n_verified = audit_result.verified_count
            n_total = audit_result.total_count
        else:
            try:
                summary, _ = self._audit_entries(proposal_dir, policy, claims_raw)
            except AuditError as exc:
                if policy.require_formal_certificates:
                    return ([f"hegemon replay certificate check failed: {exc}"], 0)
                return ([], 0)
            if not summary.verified:
                return (list(summary.errors), summary.n_verified)
            n_verified = summary.n_verified
            n_total = summary.n_total
        if policy.require_formal_certificates:
            min_cov = min(max(float(policy.min_certificate_coverage), 0.0), 1.0)
            cov = n_verified / max(1, n_total)
            if n_verified == 0 or cov + 1e-12 < min_cov:
                return (
                    [
                        f"replay certificate coverage {cov:.2%} "
                        f"({n_verified}/{n_total}) below {min_cov:.2%}"
                    ],
                    n_verified,
                )
        return ([], n_verified)


class ArcAuditBackend:
    """Authoritative ARC-AGI exact-match audit backend for the workstation Governor.

    Rebuilds held-out ARC tasks deterministically from ``policy.audit_seeds``
    (via ``generate_arc_task(seed)``) or from a governor-local ``task_dir``
    configured in ``policy.audit_config``, and scores submitted test-output
    grids strictly by exact match. Rejects extra seeds, missing seeds,
    malformed grids, booleans, and out-of-range colours fail-closed.
    """

    name: str = "arc_agi"

    def score_proposal(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
    ) -> AuditResult:
        del proposal_dir
        from ..arc_adapter.blanket import generate_arc_task, load_arc_json, normalize_grid

        if not isinstance(claims_raw, dict):
            raise AuditError("ARC audit_claims.json must be a JSON object keyed by seed")
        seeds = list(policy.audit_seeds)
        if not seeds:
            raise AuditError("audit suite is empty")

        seed_strs = {str(s) for s in seeds}
        extra_keys = sorted(k for k in claims_raw if str(k) not in seed_strs)
        if extra_keys:
            raise AuditError(f"audit_claims.json contains non-audit seed keys: {extra_keys[:5]}")

        cfg = dict(policy.audit_config or {})
        task_dir_raw = cfg.get("task_dir")
        task_dir = Path(task_dir_raw) if task_dir_raw else None
        seed_task_ids = cfg.get("seed_task_ids") or {}
        if not isinstance(seed_task_ids, dict):
            raise AuditError("policy.audit_config.seed_task_ids must be an object")

        exact_total = 0
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            skey = str(seed)
            if skey not in claims_raw:
                raise AuditError(f"missing ARC audit prediction for seed {seed}")
            if task_dir is not None:
                fname = str(seed_task_ids.get(skey, skey))
                if not fname or "/" in fname or "\\" in fname or ".." in fname:
                    raise AuditError(f"invalid ARC task filename in policy: {fname!r}")
                tpath = task_dir / f"{fname}.json"
                if tpath.is_symlink() or not tpath.is_file():
                    raise AuditError(f"ARC task file missing or symlinked: {tpath}")
                task = load_arc_json(tpath)
            else:
                task = generate_arc_task(int(seed))
            if task.test_outputs is None:
                raise AuditError(f"ARC audit task {task.task_id} has no ground-truth test_outputs")

            raw_entry = claims_raw[skey]
            # Accept either {"predictions": [grid, ...]} or a raw list of grids
            if isinstance(raw_entry, dict):
                raw_preds = raw_entry.get("predictions")
            else:
                raw_preds = raw_entry
            if not isinstance(raw_preds, list) or len(raw_preds) != len(task.test_outputs):
                raise AuditError(
                    f"seed {seed}: expected {len(task.test_outputs)} predicted test grid(s)"
                )
            norm_preds = []
            for gi, rg in enumerate(raw_preds):
                try:
                    norm_preds.append(normalize_grid(rg))
                except ValueError as exc:
                    raise AuditError(f"seed {seed} grid {gi}: invalid grid ({exc})") from exc

            matched = all(p == t for p, t in zip(norm_preds, task.test_outputs, strict=False))
            if matched:
                exact_total += 1
            per_seed.append(
                {
                    "seed": int(seed),
                    "task_id": task.task_id,
                    "family": task.family,
                    "exact": matched,
                }
            )

        score = exact_total / len(seeds)
        return AuditResult(
            score=score,
            verified_count=len(seeds),
            total_count=len(seeds),
            details={
                "backend": self.name,
                "exact_matches": exact_total,
                "n_seeds": len(seeds),
                "per_seed": per_seed,
            },
        )

    def check_certificates(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
        *,
        verify_lean: bool | None = None,
        audit_result: AuditResult | None = None,
    ) -> tuple[list[str], int]:
        del verify_lean
        cert_path = Path(proposal_dir) / "audit_certificates.json"
        if cert_path.is_symlink():
            return (["audit_certificates.json must not be a symlink"], 0)
        if audit_result is not None and audit_result.details.get("backend") == self.name:
            return ([], audit_result.verified_count)
        try:
            res = self.score_proposal(proposal_dir, policy, claims_raw)
        except AuditError as exc:
            return ([f"arc audit verification failed: {exc}"], 0)
        return ([], res.verified_count)


class Arc3ReplayAuditBackend:
    """Authoritative deterministic replay audit backend for interactive ARC-AGI-3.

    Replays submitted discrete action traces (``{"actions": ["ACTION1", ...]}``)
    strictly inside deterministic :class:`Arc3Game` instances on the governor
    workstation (zero untrusted agent code executed). Scores each seed by
    verified win + action efficiency and emits canonical ``trace_sha256`` for
    claim-to-code binding cross-verification.
    """

    name: str = "arc3_replay"

    def score_proposal(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
    ) -> AuditResult:
        del proposal_dir
        from ..arc3_adapter.blanket import ARC3_ACTIONS
        from ..arc3_adapter.games import Arc3Game
        from ..common.canonical import hash_obj

        if not isinstance(claims_raw, dict):
            raise AuditError("ARC-3 audit_claims.json must be a JSON object keyed by seed")
        seeds = list(policy.audit_seeds)
        if not seeds:
            raise AuditError("audit suite is empty")

        seed_strs = {str(s) for s in seeds}
        extra_keys = sorted(k for k in claims_raw if str(k) not in seed_strs)
        if extra_keys:
            raise AuditError(f"audit_claims.json contains non-audit seed keys: {extra_keys[:5]}")

        cfg = dict(policy.audit_config or {})
        permute_colors = bool(cfg.get("permute_colors", True))
        permute_controls = bool(cfg.get("permute_controls", True))
        valid_acts = set(ARC3_ACTIONS)

        scores: list[float] = []
        wins = 0
        per_seed: dict[str, dict[str, Any]] = {}
        for seed in seeds:
            skey = str(seed)
            if skey not in claims_raw:
                raise AuditError(f"missing ARC-3 action trace for seed {seed}")
            entry = claims_raw[skey]
            if isinstance(entry, dict):
                actions = entry.get("actions")
            else:
                actions = entry
            if not isinstance(actions, list) or not all(isinstance(a, str) and a in valid_acts for a in actions):
                raise AuditError(f"seed {seed}: actions must be a list of valid ARC3_ACTIONS strings")

            game = Arc3Game(
                int(seed),
                permute_colors=permute_colors,
                permute_controls=permute_controls,
            )
            opt = game.optimal_steps_oracle()
            if len(actions) > game.max_steps:
                raise AuditError(f"seed {seed}: action trace length {len(actions)} exceeds max_steps {game.max_steps}")
            for act in actions:
                if game.done:
                    break
                game.step(act)

            won = bool(game.won)
            if won:
                wins += 1
            eff = min(1.0, opt / max(1, game.step_count)) if won else 0.0
            # Combined win + efficiency score in [0, 1]
            seed_score = (0.7 + 0.3 * eff) if won else 0.0
            scores.append(seed_score)
            t_sha = hash_obj({"seed": int(seed), "actions": list(actions)})
            per_seed[skey] = {
                "seed": int(seed),
                "family": game.family,
                "won": won,
                "steps": int(game.step_count),
                "optimal_steps": int(opt),
                "efficiency": round(eff, 4),
                "trace_sha256": t_sha,
            }

        return AuditResult(
            score=sum(scores) / len(scores),
            verified_count=len(seeds),
            total_count=len(seeds),
            details={
                "backend": self.name,
                "win_rate": round(wins / len(seeds), 4),
                "wins": wins,
                "n_seeds": len(seeds),
                "per_seed": per_seed,
            },
        )

    def check_certificates(
        self,
        proposal_dir: Path,
        policy: Policy,
        claims_raw: Any,
        *,
        verify_lean: bool | None = None,
        audit_result: AuditResult | None = None,
    ) -> tuple[list[str], int]:
        del verify_lean
        cert_path = Path(proposal_dir) / "audit_certificates.json"
        if cert_path.is_symlink():
            return (["audit_certificates.json must not be a symlink"], 0)
        if audit_result is not None and audit_result.details.get("backend") == self.name:
            return ([], audit_result.verified_count)
        try:
            res = self.score_proposal(proposal_dir, policy, claims_raw)
        except AuditError as exc:
            return ([f"arc3 replay audit failed: {exc}"], 0)
        return ([], res.verified_count)


_BACKENDS: dict[str, type[Any]] = {
    "hidden_law": HiddenLawAuditBackend,
    "hegemon_replay": HegemonReplayAuditBackend,
    "arc_agi": ArcAuditBackend,
    "arc3_replay": Arc3ReplayAuditBackend,
}


def get_audit_backend(policy: Policy) -> AuditBackend:
    """Resolve the configured :class:`AuditBackend` from *policy* (fail-closed)."""
    name = str(getattr(policy, "audit_backend", "hidden_law") or "hidden_law")
    cls = _BACKENDS.get(name)
    if cls is None:
        raise AuditError(f"unknown audit_backend in policy: {name!r}")
    return cls()


__all__ = [
    "Arc3ReplayAuditBackend",
    "ArcAuditBackend",
    "AuditBackend",
    "AuditResult",
    "HegemonReplayAuditBackend",
    "HiddenLawAuditBackend",
    "get_audit_backend",
]
