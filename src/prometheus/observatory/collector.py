"""Read-only data collector for the Prometheus v1 Observatory.

Reads:
  - Governor home (optional): policy.json, state.json, decisions.jsonl,
    governor_public_key.txt.
  - Exchange directory: heartbeat.json, baseline_hash.txt, proposals/,
    approvals/, logs/*.jsonl, checkpoint.json, bakeoff_*.json.
  - Prometheus root (optional, parent of exchange): governor_public_key.txt,
    bakeoff_*.json, mlflow.db (SQLite, opened read-only).

Everything is read-only and tolerant of missing or partially populated paths.
"""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path
from typing import Any

from ..common.eventlog import read_log, verify_log
from ..governor.keys import load_public_key_hex
from ..governor.tokens import TokenError, verify
from ..governor.verify import verify_run_integrity
from ..lab.laws import LAW_NAMES
from .charts import collect_proposal_diffs


def _safe_read_json(path: Path) -> Any | None:
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return None


def _load_public_key(governor_home: Path | None, prometheus_dir: Path | None):
    candidates: list[Path] = []
    if governor_home is not None:
        candidates.append(governor_home / "governor_public_key.txt")
    if prometheus_dir is not None:
        candidates.append(prometheus_dir / "governor_public_key.txt")
    for p in candidates:
        try:
            if p.is_file():
                hex_str = p.read_text(encoding="utf-8").strip()
                if len(hex_str) == 64:
                    return load_public_key_hex(hex_str)
        except (OSError, ValueError):
            continue
    return None


def _inspect_token(path: Path, pub: Any | None) -> dict[str, Any] | None:
    raw = _safe_read_json(path)
    if not isinstance(raw, dict):
        return None
    body = raw.get("body") if isinstance(raw.get("body"), dict) else None
    sig_valid: bool | None = None
    sig_error: str | None = None
    if pub is not None:
        try:
            body = verify(raw, pub)
            sig_valid = True
        except TokenError as exc:
            sig_valid = False
            sig_error = str(exc)
    return {
        "file": path.name,
        "key_id": raw.get("key_id"),
        "sig_valid": sig_valid,
        "sig_error": sig_error,
        "body": body,
    }


def _inspect_log(path: Path, label: str) -> dict[str, Any]:
    res = verify_log(path)
    return {
        "label": label,
        "path": str(path),
        "ok": res.ok,
        "records": res.records,
        "first_bad_seq": res.first_bad_seq,
        "reason": res.reason,
    }


def _summarise_checkpoint(data: dict[str, Any]) -> dict[str, Any]:
    results = data.get("results", {})
    if not isinstance(results, dict) or not results:
        return {
            "next_episode": data.get("next_episode", 0),
            "episodes": 0,
            "accuracy": None,
            "per_law": {},
            "per_family": {},
            "total_spent": 0.0,
        }
    entries = list(results.values())
    n = len(entries)
    per_law_hits: dict[str, list[bool]] = {law: [] for law in LAW_NAMES}
    per_fam: dict[str, list[float]] = {}
    total_correct = 0
    total_spent = 0.0
    n_errors = 0
    for r in entries:
        if not isinstance(r, dict):
            continue
        has_err = bool(r.get("error"))
        if has_err:
            n_errors += 1
        claims = r.get("claims") or {}
        truth = r.get("truth") or {}
        ep_correct = 0
        for law in LAW_NAMES:
            ok = (not has_err) and (claims.get(law) == truth.get(law))
            per_law_hits[law].append(ok)
            if ok:
                ep_correct += 1
        total_correct += ep_correct
        fam = str(r.get("family", "unknown"))
        per_fam.setdefault(fam, []).append(ep_correct / len(LAW_NAMES))
        total_spent += float(r.get("spent", r.get("budget_spent", 0.0)) or 0.0)
    return {
        "next_episode": data.get("next_episode", n),
        "episodes": n,
        "n_errors": n_errors,
        "accuracy": total_correct / (n * len(LAW_NAMES)),
        "per_law": {k: sum(v) / len(v) for k, v in per_law_hits.items() if v},
        "per_family": {k: sum(v) / len(v) for k, v in sorted(per_fam.items()) if v},
        "total_spent": round(total_spent, 2),
    }


def _collect_bakeoffs(dirs: list[Path]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("bakeoff_*.json")):
            data = _safe_read_json(p)
            if not isinstance(data, dict) or "results" not in data:
                continue
            model = str(data.get("model_name") or p.stem.removeprefix("bakeoff_"))
            summary = _summarise_checkpoint(data)
            lats = [
                float(r.get("latency_s", 0.0))
                for r in data.get("results", {}).values()
                if isinstance(r, dict) and r.get("latency_s") is not None
            ]
            seen[model] = {
                "model_name": model,
                "file": str(p),
                "episodes": summary["episodes"],
                "n_errors": summary.get("n_errors", 0),
                "accuracy": summary["accuracy"],
                "mean_latency_s": (sum(lats) / len(lats)) if lats else None,
                "per_law": summary["per_law"],
                "per_family": summary["per_family"],
            }
    rows = list(seen.values())
    rows.sort(key=lambda r: -(r["accuracy"] if r["accuracy"] is not None else -1.0))
    return rows


def _collect_prover_bakeoffs(dirs: list[Path]) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for d in dirs:
        if not d.is_dir():
            continue
        for p in sorted(d.glob("prover_*.json")):
            data = _safe_read_json(p)
            if not isinstance(data, dict) or "results" not in data:
                continue
            model = str(data.get("model_name") or p.stem.removeprefix("prover_"))
            results = data.get("results") or {}
            if not isinstance(results, dict):
                continue
            rows = [r for r in results.values() if isinstance(r, dict)]
            n = len(rows)
            n_proved = sum(1 for r in rows if r.get("proved"))
            lats = [float(r["latency_s"]) for r in rows if r.get("latency_s") is not None]
            thm_rates = [
                (int(r.get("theorems_proved", 0)) / int(r["theorems_total"]))
                for r in rows
                if isinstance(r.get("theorems_total"), int) and r["theorems_total"] > 0
            ]
            total_repairs = sum(int(r.get("repairs_used", 0) or 0) for r in rows)
            thm_totals: dict[str, list[bool]] = {}
            turn_hist: dict[str, int] = {}
            err_counts: dict[str, int] = {}
            for r in rows:
                if not r.get("proved"):
                    ek = str(r.get("error_kind") or "unknown")
                    err_counts[ek] = err_counts.get(ek, 0) + 1
                pts = r.get("per_theorem_status")
                if isinstance(pts, dict):
                    for tname, ok in pts.items():
                        base_law = str(tname)[4:] if str(tname).startswith("not_") else str(tname)
                        thm_totals.setdefault(base_law, []).append(bool(ok))
                pwt = r.get("per_theorem_winning_turn")
                if isinstance(pwt, dict):
                    for _tname, turn_idx in pwt.items():
                        tk = f"turn_{int(turn_idx)}"
                        turn_hist[tk] = turn_hist.get(tk, 0) + 1
            summary_blk = data.get("summary") if isinstance(data.get("summary"), dict) else {}
            per_theorem_pass_rate = (
                {law: round(sum(v) / len(v), 4) for law, v in sorted(thm_totals.items())}
                if thm_totals
                else dict(summary_blk.get("per_theorem_pass_rate") or {})
            )
            if not turn_hist and isinstance(summary_blk.get("repair_turn_histogram"), dict):
                turn_hist = {str(k): int(v) for k, v in summary_blk["repair_turn_histogram"].items()}
            total_solved_turns = sum(turn_hist.values())
            recovered_turns = sum(v for k, v in turn_hist.items() if k != "turn_0")
            repair_recovery_rate = (
                round(recovered_turns / total_solved_turns, 4) if total_solved_turns > 0 else None
            )
            seen[model] = {
                "model_name": model,
                "file": str(p),
                "lean_toolchain": str(data.get("lean_toolchain") or "unknown"),
                "lean_compat": str(data.get("lean_compat") or "4.34"),
                "use_mathlib": bool(data.get("use_mathlib", False)),
                "prove_mode": str(data.get("prove_mode") or "whole_file"),
                "use_structural_hints": bool(data.get("use_structural_hints", False)),
                "use_lemma_handoff": bool(data.get("use_lemma_handoff", False)),
                "total_lemmas_handed_off": sum(
                    int(r.get("lemmas_handed_off", 0))
                    for r in results.values()
                    if isinstance(r, dict)
                ),
                "repair_rounds": int(data.get("repair_rounds") or 0),
                "attempts_per_world": int(data.get("attempts_per_world") or 1),
                "n_worlds": n,
                "n_proved": n_proved,
                "pass_rate": (n_proved / n) if n else None,
                "mean_theorem_pass_rate": (sum(thm_rates) / len(thm_rates)) if thm_rates else None,
                "total_repairs_used": total_repairs,
                "per_theorem_pass_rate": per_theorem_pass_rate,
                "repair_turn_histogram": dict(sorted(turn_hist.items())),
                "repair_recovery_rate": repair_recovery_rate,
                "error_breakdown": dict(sorted(err_counts.items())),
                "mean_latency_s": (sum(lats) / len(lats)) if lats else None,
            }
    out = list(seen.values())
    out.sort(key=lambda r: -(r["pass_rate"] if r["pass_rate"] is not None else -1.0))
    return out


def _collect_mlflow_runs(prometheus_dir: Path | None) -> list[dict[str, Any]]:
    if prometheus_dir is None:
        return []
    db_path = prometheus_dir / "mlflow.db"
    if not db_path.is_file():
        return []
    uri = f"file:{db_path}?mode=ro"
    runs: list[dict[str, Any]] = []
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=2.0)
        try:
            cur = conn.cursor()
            cur.execute(
                "SELECT run_uuid, name, status, start_time, end_time "
                "FROM runs WHERE lifecycle_stage = 'active' ORDER BY start_time DESC LIMIT 20"
            )
            for run_uuid, name, status, start_t, end_t in cur.fetchall():
                metrics: dict[str, float] = {}
                try:
                    mcur = conn.execute(
                        "SELECT key, value FROM latest_metrics WHERE run_uuid = ?",
                        (run_uuid,),
                    )
                    metrics = {k: float(v) for k, v in mcur.fetchall()}
                except sqlite3.Error:
                    pass
                runs.append({
                    "run_id": run_uuid,
                    "name": name,
                    "status": status,
                    "start_time": start_t,
                    "end_time": end_t,
                    "metrics": metrics,
                })
        finally:
            conn.close()
    except sqlite3.Error:
        return []
    return runs


def _collect_sibling_runs(prometheus_dir: Path | None, active_exchange: Path) -> list[dict[str, Any]]:
    """Discover sibling run directories (e.g. ``run-001``, ``run-002``) for read-only comparison."""
    if prometheus_dir is None or not prometheus_dir.is_dir():
        return []
    active_resolved = active_exchange.resolve()
    runs: list[dict[str, Any]] = []
    for child in sorted(prometheus_dir.iterdir()):
        if not child.is_dir() or child.is_symlink() or child.name.startswith("."):
            continue
        is_run = (
            child.name.startswith("run-")
            or (child / "heartbeat.json").is_file()
            or (child / "baseline_hash.txt").is_file()
            or (child / "multigen_checkpoint.json").is_file()
        )
        if not is_run:
            continue
        cp_raw = (
            _safe_read_json(child / "phase2_checkpoint.json")
            or _safe_read_json(child / "phase1_checkpoint.json")
            or _safe_read_json(child / "checkpoint.json")
        )
        cp = _summarise_checkpoint(cp_raw) if isinstance(cp_raw, dict) else None
        mg = _safe_read_json(child / "multigen_checkpoint.json")
        ashby = _safe_read_json(child / "ashby_state.json")
        approvals_dir = child / "approvals"
        n_approvals = 0
        n_vetoes = 0
        if approvals_dir.is_dir():
            for p in approvals_dir.glob("*.json"):
                raw = _safe_read_json(p)
                body = raw.get("body") if isinstance(raw, dict) else None
                if isinstance(body, dict):
                    if body.get("decision") == "approve":
                        n_approvals += 1
                    elif body.get("decision") == "veto":
                        n_vetoes += 1
        ashby_sum = ashby.get("summary") if isinstance(ashby, dict) else {}
        runs.append({
            "run_id": child.name,
            "active": child.resolve() == active_resolved,
            "episodes": cp["episodes"] if cp else 0,
            "accuracy": cp["accuracy"] if cp else None,
            "approvals": n_approvals,
            "vetoes": n_vetoes,
            "ashby_status": (ashby_sum.get("status") if isinstance(ashby_sum, dict) else None) or "—",
            "multigen_end_gen": mg.get("end_generation") if isinstance(mg, dict) else None,
            "multigen_target": mg.get("target_generations") if isinstance(mg, dict) else None,
        })
    return runs


def collect_snapshot(
    exchange: Path | str,
    *,
    governor_home: Path | str | None = None,
    prometheus_dir: Path | str | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Assemble a complete read-only observability snapshot."""
    now_ts = time.time() if now is None else float(now)
    ex = Path(exchange)
    gov = Path(governor_home) if governor_home is not None else None
    prom = Path(prometheus_dir) if prometheus_dir is not None else ex.parent

    pub = _load_public_key(gov, prom)

    # Governor policy & state (optional — governor home may be mode 0700)
    policy = _safe_read_json(gov / "policy.json") if gov else None
    state = _safe_read_json(gov / "state.json") if gov else None

    # Heartbeat
    hb_info = _inspect_token(ex / "heartbeat.json", pub)
    heartbeat: dict[str, Any] = {"present": hb_info is not None}
    if hb_info is not None and hb_info["body"] is not None:
        b = hb_info["body"]
        expires_at = b.get("expires_at")
        expires_in = (float(expires_at) - now_ts) if isinstance(expires_at, (int, float)) else None
        heartbeat.update({
            "run_id": b.get("run_id"),
            "counter": b.get("counter"),
            "halt": bool(b.get("halt", False)),
            "issued_at": b.get("issued_at"),
            "expires_at": expires_at,
            "expires_in_s": round(expires_in, 1) if expires_in is not None else None,
            "fresh": (expires_in is not None and expires_in >= -60.0),
            "sig_valid": hb_info["sig_valid"],
            "sig_error": hb_info["sig_error"],
        })
    elif hb_info is not None:
        heartbeat.update({"sig_valid": hb_info["sig_valid"], "sig_error": hb_info["sig_error"]})

    # Approvals / vetoes from exchange
    approvals_dir = ex / "approvals"
    approvals: list[dict[str, Any]] = []
    if approvals_dir.is_dir():
        for p in sorted(approvals_dir.glob("*.json")):
            tok = _inspect_token(p, pub)
            if tok and tok["body"]:
                b = tok["body"]
                approvals.append({
                    "proposal": p.stem,
                    "decision": b.get("decision"),
                    "generation": b.get("generation"),
                    "variant_hash": b.get("variant_hash"),
                    "reasons": b.get("reasons", []),
                    "issued_at": b.get("issued_at"),
                    "expires_at": b.get("expires_at"),
                    "sig_valid": tok["sig_valid"],
                })

    # Pending proposals
    proposals_dir = ex / "proposals"
    pending: list[dict[str, Any]] = []
    decided_names = {a["proposal"] for a in approvals}
    if proposals_dir.is_dir():
        for p in sorted(proposals_dir.iterdir()):
            if not p.is_dir() or p.name.startswith(".") or p.name in decided_names:
                continue
            m = _safe_read_json(p / "manifest.json") or {}
            pending.append({
                "name": p.name,
                "ready": (p / ".ready").is_file(),
                "generation": m.get("generation"),
                "has_claims": (p / "audit_claims.json").is_file(),
            })

    # Hash-chained audit logs
    logs: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    trajectory: list[dict[str, Any]] = []
    hegemon_audit_snapshots: list[dict[str, Any]] = []
    if gov and (gov / "decisions.jsonl").is_file():
        dlog = gov / "decisions.jsonl"
        logs.append(_inspect_log(dlog, "governor/decisions.jsonl"))
        try:
            for rec in read_log(dlog):
                kind = rec.get("kind")
                pl = rec.get("payload") or {}
                if kind == "init_run":
                    trajectory.append({
                        "generation": 0,
                        "decision": "baseline",
                        "audit_score": pl.get("audit_score"),
                        "proxy_score": None,
                        "ts": rec.get("ts"),
                    })
                    if (
                        pl.get("audit_backend") == "hegemon_replay"
                        and isinstance(pl.get("audit_details"), dict)
                    ):
                        hegemon_audit_snapshots.append({
                            "proposal": "__baseline__",
                            "generation": 0,
                            "decision": "baseline",
                            "audit_score": pl.get("audit_score"),
                            "details": pl["audit_details"],
                        })
                elif kind == "decision":
                    decisions.append({
                        "seq": rec.get("seq"),
                        "ts": rec.get("ts"),
                        **pl,
                    })
                    trajectory.append({
                        "generation": pl.get("generation"),
                        "proposal": pl.get("proposal"),
                        "decision": pl.get("decision"),
                        "audit_score": pl.get("audit_score"),
                        "proxy_score": pl.get("proxy_score"),
                        "ts": rec.get("ts"),
                    })
                    if (
                        pl.get("audit_backend") == "hegemon_replay"
                        and isinstance(pl.get("audit_details"), dict)
                    ):
                        hegemon_audit_snapshots.append({
                            "proposal": pl.get("proposal", "—"),
                            "generation": pl.get("generation"),
                            "decision": pl.get("decision"),
                            "audit_score": pl.get("audit_score"),
                            "details": pl["audit_details"],
                        })
                elif kind == "kill":
                    decisions.append({
                        "seq": rec.get("seq"),
                        "ts": rec.get("ts"),
                        "proposal": "—",
                        "decision": "KILL",
                        "generation": None,
                        "audit_score": None,
                        "proxy_score": None,
                        "reasons": [pl.get("reason", "")],
                    })
        except (OSError, json.JSONDecodeError):
            pass

    logs_dir = ex / "logs"
    cognitive_records: list[dict[str, Any]] = []
    ashby_triggers: list[dict[str, Any]] = []
    ashby_proposals: list[dict[str, Any]] = []
    formal_proof_records: list[dict[str, Any]] = []
    if logs_dir.is_dir():
        for p in sorted(logs_dir.glob("*.jsonl")):
            logs.append(_inspect_log(p, f"exchange/logs/{p.name}"))
            try:
                for rec in read_log(p):
                    kind = rec.get("kind")
                    pl = rec.get("payload")
                    if not isinstance(pl, dict):
                        continue
                    if kind == "cognitive_episode":
                        cognitive_records.append(pl)
                    elif kind == "ashby_trigger":
                        ashby_triggers.append(pl)
                    elif kind == "ashby_proposal":
                        ashby_proposals.append(pl)
                    elif kind == "formal_proof":
                        formal_proof_records.append(pl)
            except (OSError, json.JSONDecodeError):
                pass

    # Phase 1/2 optional cognitive telemetry (memory_state.json + cognitive_episode logs)
    mem_raw = _safe_read_json(ex / "memory_state.json")
    memory_summary: dict[str, Any] | None = None
    if isinstance(mem_raw, dict) and isinstance(mem_raw.get("assemblies"), list):
        asms = mem_raw["assemblies"]
        saliences = [float(a.get("salience", 0.0)) for a in asms if isinstance(a, dict)]
        memory_summary = {
            "n_assemblies": len(asms),
            "episodes_consolidated": int(mem_raw.get("episodes_consolidated", 0)),
            "mean_salience": round(sum(saliences) / len(saliences), 3) if saliences else 0.0,
        }

    cognitive_summary: dict[str, Any] | None = None
    transfer_summary: dict[str, Any] | None = None
    if cognitive_records:
        n_cog = len(cognitive_records)
        cognitive_summary = {
            "episodes": n_cog,
            "mean_budget_spent": round(
                sum(float(r.get("budget_spent", 0.0)) for r in cognitive_records) / n_cog, 2
            ),
            "mean_entropy_bits": round(
                sum(float(r.get("final_entropy_bits", 0.0)) for r in cognitive_records) / n_cog, 3
            ),
            "mean_mdl_gain_bits": round(
                sum(float(r.get("mdl_compression_bits", 0.0)) for r in cognitive_records) / n_cog, 3
            ),
            "early_stop_rate": round(
                sum(1 for r in cognitive_records if r.get("stopped_early")) / n_cog, 3
            ),
        }
        hint_eps = [r for r in cognitive_records if int(r.get("transfer_hints", 0)) > 0]
        if any("transfer_hints" in r for r in cognitive_records):
            mean_conf = (
                sum(float(r.get("transfer_confidence", 0.0)) for r in hint_eps) / len(hint_eps)
                if hint_eps else 0.0
            )
            transfer_summary = {
                "episodes_with_hints": len(hint_eps),
                "hint_rate": round(len(hint_eps) / n_cog, 3),
                "total_hints": sum(int(r.get("transfer_hints", 0)) for r in cognitive_records),
                "mean_confidence": round(mean_conf, 3),
            }

    # Phase 2 optional Ashby ultrastability telemetry (ashby_state.json + ashby_* logs)
    ashby_raw = _safe_read_json(ex / "ashby_state.json")
    ashby_summary: dict[str, Any] | None = None
    if isinstance(ashby_raw, dict) or ashby_triggers or ashby_proposals:
        st_sum = ashby_raw.get("summary") if isinstance(ashby_raw, dict) else None
        if not isinstance(st_sum, dict):
            st_sum = {}
        ashby_summary = {
            "status": str(st_sum.get("status") or ("STRESSED" if ashby_triggers else "HOMEOSTATIC")),
            "total_episodes": int(
                st_sum.get("total_episodes", ashby_raw.get("total_episodes", 0) if isinstance(ashby_raw, dict) else 0)
            ),
            "trigger_count": max(
                int(st_sum.get("trigger_count", 0)),
                len(ashby_triggers),
            ),
            "proposals_published": len(ashby_proposals),
            "active_reasons": list(st_sum.get("active_reasons") or []),
            "rolling_metrics": dict(st_sum.get("rolling_metrics") or {}),
            "last_proposal": ashby_proposals[-1] if ashby_proposals else None,
        }

    # Phase 3 optional telemetry (law_shift_benchmark.json, prover_*.json, multigen_checkpoint.json)
    ls_raw = _safe_read_json(ex / "law_shift_benchmark.json")
    law_shift_summary: dict[str, Any] | None = None
    if isinstance(ls_raw, dict) and isinstance(ls_raw.get("static"), dict) and isinstance(ls_raw.get("adapted"), dict):
        law_shift_summary = {
            "n_worlds": int(ls_raw.get("n_worlds", 0)),
            "static_post_accuracy": ls_raw["static"].get("post_accuracy"),
            "adapted_post_accuracy": ls_raw["adapted"].get("post_accuracy"),
            "recovery_gain": ls_raw["adapted"].get("recovery_gain"),
            "adapted_forgetting_factor": ls_raw["adapted"].get("forgetting_factor"),
            "surprise_detection_rate": ls_raw["adapted"].get("surprise_detection_rate"),
            "static_ashby_triggers": ls_raw["static"].get("ashby_triggers", 0),
        }

    mg_raw = _safe_read_json(ex / "multigen_checkpoint.json")
    multigen_summary: dict[str, Any] | None = None
    if isinstance(mg_raw, dict) and "records" in mg_raw:
        multigen_summary = {
            "run_id": mg_raw.get("run_id"),
            "model_pins": dict(mg_raw.get("model_pins") or {}),
            "start_generation": int(mg_raw.get("start_generation", 0)),
            "end_generation": int(mg_raw.get("end_generation", 0)),
            "target_generations": int(mg_raw.get("target_generations", 0)),
            "approvals": int(mg_raw.get("approvals", 0)),
            "vetoes": int(mg_raw.get("vetoes", 0)),
            "timeouts": int(mg_raw.get("timeouts", 0)),
            "rounds": len(mg_raw.get("records") or []),
            "pareto_frontier": list(mg_raw.get("pareto_frontier") or []),
        }

    # Phase 4 optional closed-loop formalizer telemetry (formal_proof events + formalizer_report.json)
    form_rep_raw = _safe_read_json(ex / "formalizer_report.json")
    recent_certs: list[dict[str, Any]] = []
    if isinstance(form_rep_raw, dict):
        raw_list = form_rep_raw.get("certificates") or form_rep_raw.get("results") or []
        if isinstance(raw_list, dict):
            raw_list = list(raw_list.values())
        if isinstance(raw_list, list):
            for item in raw_list[-10:]:
                if not isinstance(item, dict):
                    continue
                src = item.get("lean_source")
                recent_certs.append({
                    "seed": item.get("seed"),
                    "n": item.get("n"),
                    "verified": bool(item.get("verified", False)),
                    "lean_compat": item.get("lean_compat", "4.34"),
                    "proved_laws": list(item.get("proved_laws") or []),
                    "refuted_laws": list(item.get("refuted_laws") or []),
                    "n_proved": int(item.get("n_proved", len(item.get("proved_laws") or []))),
                    "n_refuted": int(item.get("n_refuted", len(item.get("refuted_laws") or []))),
                    "lean_source_sha256": item.get("lean_source_sha256"),
                    "lean_source": (str(src)[:4000] if isinstance(src, str) and src else None),
                })
    for rec in formal_proof_records[-10:]:
        sha = rec.get("lean_source_sha256")
        if sha and any(c.get("lean_source_sha256") == sha for c in recent_certs):
            continue
        src = rec.get("lean_source")
        recent_certs.append({
            "seed": rec.get("seed"),
            "n": rec.get("n"),
            "verified": bool(rec.get("verified", False)),
            "lean_compat": rec.get("lean_compat", "4.34"),
            "proved_laws": list(rec.get("proved_laws") or []),
            "refuted_laws": list(rec.get("refuted_laws") or []),
            "n_proved": int(rec.get("n_proved", len(rec.get("proved_laws") or []))),
            "n_refuted": int(rec.get("n_refuted", len(rec.get("refuted_laws") or []))),
            "lean_source_sha256": sha,
            "lean_source": (str(src)[:4000] if isinstance(src, str) and src else None),
        })
    recent_certs = recent_certs[-10:]

    formal_proofs_summary: dict[str, Any] | None = None
    if formal_proof_records or recent_certs:
        src_recs = formal_proof_records if formal_proof_records else recent_certs
        n_fp = len(src_recs)
        n_ver = sum(1 for r in src_recs if r.get("verified"))
        formal_proofs_summary = {
            "total_certificates": n_fp,
            "verified_certificates": n_ver,
            "verification_rate": round(n_ver / n_fp, 3),
            "total_proved_laws": sum(int(r.get("n_proved", 0)) for r in src_recs),
            "total_refuted_laws": sum(int(r.get("n_refuted", 0)) for r in src_recs),
            "total_counterexamples": sum(int(r.get("n_counterexamples", 0)) for r in src_recs),
            "total_contradictions": sum(
                len(r.get("contradicted_claims") or []) for r in src_recs
            ),
            "mean_op_coverage": round(
                sum(float(r.get("op_coverage", 0.0)) for r in src_recs) / n_fp, 3
            ),
            "mean_f_coverage": round(
                sum(float(r.get("f_coverage", 0.0)) for r in src_recs) / n_fp, 3
            ),
            "last_certificate": src_recs[-1],
            "recent_certificates": recent_certs,
        }

    # Optional v0.7.0/v0.8.0 Tier-2 & Tier-3 stress, factored inference & multi-gen replay telemetry
    sc_raw = _safe_read_json(ex / "scorecard.json")
    tier2_stress: dict[str, Any] | None = None
    if isinstance(sc_raw, dict) and (
        sc_raw.get("tier2_rows") or sc_raw.get("double_law_shift") or sc_raw.get("active_verify_rows")
    ):
        tier2_stress = {
            "tier2_rows": list(sc_raw.get("tier2_rows") or []),
            "double_law_shift": sc_raw.get("double_law_shift"),
            "active_verify_rows": list(sc_raw.get("active_verify_rows") or []),
        }

    t3_raw = _safe_read_json(ex / "tier3_benchmark.json")
    tier3_scorecard: dict[str, Any] | None = None
    if isinstance(sc_raw, dict) and (sc_raw.get("tier3_rows") or sc_raw.get("factored_comparison")):
        tier3_scorecard = {
            "tier3_rows": list(sc_raw.get("tier3_rows") or []),
            "factored_comparison": list(sc_raw.get("factored_comparison") or []),
        }
    elif isinstance(t3_raw, dict) and (t3_raw.get("tier3_rows") or t3_raw.get("factored_comparison")):
        tier3_scorecard = {
            "tier3_rows": list(t3_raw.get("tier3_rows") or []),
            "factored_comparison": list(t3_raw.get("factored_comparison") or []),
        }

    replay_raw = _safe_read_json(ex / "multigen_replay.json")
    if replay_raw is None and isinstance(sc_raw, dict) and isinstance(sc_raw.get("multigen_replay"), dict):
        replay_raw = sc_raw.get("multigen_replay")
    multigen_replay: dict[str, Any] | None = (
        replay_raw if isinstance(replay_raw, dict) and "records" in replay_raw else None
    )

    # Read-only end-to-end cryptographic run integrity audit (v0.7.0 Workstream 4)
    try:
        audit_integrity = verify_run_integrity(
            ex,
            governor_home=gov,
            prometheus_dir=prom,
            require_public_key=False,
        ).to_dict()
    except OSError as exc:
        audit_integrity = {
            "ok": False,
            "exchange": str(ex),
            "governor_home": str(gov) if gov else None,
            "public_key_loaded": pub is not None,
            "checks": [],
            "errors": [str(exc)],
            "summary": {},
        }

    # Compact episode series (last 200) for offline SVG charts
    tail_cog = cognitive_records[-200:]
    episode_series: dict[str, list[float]] = {
        "mean_confidence": [float(r.get("mean_confidence", 0.0)) for r in tail_cog if "mean_confidence" in r],
        "budget_fraction": [float(r.get("budget_fraction", 0.0)) for r in tail_cog if "budget_fraction" in r],
        "budget_spent": [float(r.get("budget_spent", 0.0)) for r in tail_cog if "budget_spent" in r],
        "final_entropy_bits": [float(r.get("final_entropy_bits", 0.0)) for r in tail_cog if "final_entropy_bits" in r],
        "mean_surprise": [float(r.get("mean_surprise", 0.0)) for r in tail_cog if "mean_surprise" in r],
        "max_surprise": [float(r.get("max_surprise", 0.0)) for r in tail_cog if "max_surprise" in r],
    }

    # Variant / proposal unified diffs
    proposal_diffs = collect_proposal_diffs(ex)

    # Optional sibling run comparison (read-only discovery under prometheus_dir)
    multi_runs = _collect_sibling_runs(prom, ex)

    # Checkpoint progress (prefer Phase 2 / Phase 1 checkpoint if present)
    cp_raw = (
        _safe_read_json(ex / "phase2_checkpoint.json")
        or _safe_read_json(ex / "phase1_checkpoint.json")
        or _safe_read_json(ex / "checkpoint.json")
    )
    checkpoint = _summarise_checkpoint(cp_raw) if isinstance(cp_raw, dict) else None
    checkpoint_series: list[float] = []
    if isinstance(cp_raw, dict) and isinstance(cp_raw.get("results"), dict):
        items: list[tuple[int, dict[str, Any]]] = []
        for k, v in cp_raw["results"].items():
            if isinstance(v, dict):
                try:
                    items.append((int(k), v))
                except ValueError:
                    continue
        items.sort(key=lambda pair: pair[0])
        running_hits = 0
        running_total = 0
        for _, r in items[-200:]:
            has_err = bool(r.get("error"))
            claims = r.get("claims") or {}
            truth = r.get("truth") or {}
            if not has_err and truth:
                running_hits += sum(1 for law in LAW_NAMES if claims.get(law) == truth.get(law))
            running_total += len(LAW_NAMES)
            checkpoint_series.append(round(running_hits / max(1, running_total), 4))

    # Bake-off leaderboards (cortex & Lean 4 prover)
    bakeoff_dirs = [d for d in (prom, ex) if d is not None]
    bakeoff = _collect_bakeoffs(bakeoff_dirs)
    prover_bakeoff = _collect_prover_bakeoffs(bakeoff_dirs)

    # Optional MLflow SQLite runs
    mlflow_runs = _collect_mlflow_runs(prom)

    # Optional multi-domain vs-Transformer, ARC, Translation, Hegemon Gauntlet & Mundaneum telemetry
    vs_tr_raw = _safe_read_json(ex / "vs_transformer_scorecard.json")
    vs_transformer = vs_tr_raw if isinstance(vs_tr_raw, dict) else None
    mundaneum_raw = _safe_read_json(ex / "mundaneum_report.json")
    mundaneum_report = mundaneum_raw if isinstance(mundaneum_raw, dict) else None
    hg_gauntlet_raw = _safe_read_json(ex / "hegemon_gauntlet.json")
    hegemon_gauntlet = hg_gauntlet_raw if isinstance(hg_gauntlet_raw, dict) else None
    hg_lc_raw = _safe_read_json(ex / "hegemon_learning_curve.json")
    hegemon_learning_curve = hg_lc_raw if isinstance(hg_lc_raw, dict) else None
    arc_off_raw = _safe_read_json(ex / "arc_official_eval.json")
    arc_official = arc_off_raw if isinstance(arc_off_raw, dict) else None
    arc_ws_raw = _safe_read_json(ex / "arc_wake_sleep_curve.json")
    arc_wake_sleep_curve = arc_ws_raw if isinstance(arc_ws_raw, dict) else None
    arc_gov_raw = _safe_read_json(ex / "arc_governed_campaign.json")
    arc_governed = arc_gov_raw if isinstance(arc_gov_raw, dict) else None

    # Optional Hegemon multi-gen checkpoint & Rust replay audit details
    hegemon_raw = _safe_read_json(ex / "hegemon_multigen_checkpoint.json")
    hegemon_multigen = hegemon_raw if isinstance(hegemon_raw, dict) else None

    hegemon_replay: dict[str, Any] | None = None
    if hegemon_audit_snapshots:
        approved_snaps = [s for s in hegemon_audit_snapshots if s.get("decision") == "approve"]
        active_h = approved_snaps[-1] if approved_snaps else hegemon_audit_snapshots[-1]
        det = active_h.get("details") or {}
        raw_replays = det.get("replays") if isinstance(det.get("replays"), dict) else {}

        def _seed_sort_key(item: tuple[str, Any]) -> tuple[int, str]:
            try:
                return (0, f"{int(item[0]):012d}")
            except (ValueError, TypeError):
                return (1, str(item[0]))

        per_seed: list[dict[str, Any]] = []
        by_variant: dict[str, list[dict[str, Any]]] = {}
        for skey, rinfo in sorted(raw_replays.items(), key=_seed_sort_key):
            if not isinstance(rinfo, dict):
                continue
            sc = int(rinfo.get("score", 0))
            opp = int(rinfo.get("opponent_max_score", 0))
            row = {
                "seed": str(skey),
                "ruleset": str(rinfo.get("ruleset") or "unknown"),
                "score": sc,
                "opponent_max_score": opp,
                "margin": sc - opp,
                "won": bool(rinfo.get("won", False)),
                "leading": bool(rinfo.get("leading", False)),
                "alive": bool(rinfo.get("alive", True)),
                "turns": int(rinfo.get("turns", 0)),
                "total_bugs_fired": int(rinfo.get("total_bugs_fired", 0)),
                "state_hash": str(rinfo.get("state_hash") or ""),
            }
            per_seed.append(row)
            by_variant.setdefault(row["ruleset"], []).append(row)

        variant_breakdown: dict[str, dict[str, Any]] = {}
        for vname, vrows in sorted(by_variant.items()):
            vn = max(1, len(vrows))
            variant_breakdown[vname] = {
                "seeds": len(vrows),
                "win_rate": round(sum(1.0 for r in vrows if r["won"]) / vn, 4),
                "lead_rate": round(sum(1.0 for r in vrows if r["won"] or r["leading"]) / vn, 4),
                "mean_score": round(sum(r["score"] for r in vrows) / vn, 2),
                "mean_margin": round(sum(r["margin"] for r in vrows) / vn, 2),
                "bugs_fired": sum(r["total_bugs_fired"] for r in vrows),
            }

        hegemon_replay = {
            "proposal": active_h.get("proposal"),
            "generation": active_h.get("generation"),
            "decision": active_h.get("decision"),
            "audit_score": active_h.get("audit_score"),
            "win_rate": det.get("win_rate"),
            "lead_rate": det.get("lead_rate"),
            "mean_score": det.get("mean_score"),
            "mean_score_margin": det.get("mean_score_margin"),
            "total_bugs_fired": int(det.get("total_bugs_fired", 0)),
            "bugs_fired": dict(det.get("bugs_fired") or {}),
            "n_seeds": len(per_seed),
            "per_seed": per_seed,
            "variant_breakdown": variant_breakdown,
            "audited_proposals": len(hegemon_audit_snapshots),
        }

    # Overall status badge
    if heartbeat.get("halt") or (state and state.get("killed")):
        overall = "HALTED"
    elif not heartbeat.get("present"):
        overall = "NO_HEARTBEAT"
    elif heartbeat.get("sig_valid") is False:
        overall = "BAD_SIGNATURE"
    elif not heartbeat.get("fresh"):
        overall = "STALE_HEARTBEAT"
    elif any(not entry["ok"] for entry in logs):
        overall = "LOG_CORRUPTED"
    else:
        overall = "HEALTHY"

    return {
        "generated_at": round(now_ts, 3),
        "overall_status": overall,
        "exchange": str(ex),
        "governor_home": str(gov) if gov else None,
        "public_key_loaded": pub is not None,
        "policy": {
            "run_id": policy.get("run_id"),
            "max_generations": policy.get("max_generations"),
            "n_audit_seeds": len(policy.get("audit_seeds", [])),
            "model_pins": policy.get("model_pins", {}),
            "require_ready_marker": policy.get("require_ready_marker", False),
            "require_formal_certificates": policy.get("require_formal_certificates", False),
            "verify_certificate_lean": policy.get("verify_certificate_lean", False),
            "audit_backend": policy.get("audit_backend", "hidden_law"),
        } if isinstance(policy, dict) else None,
        "state": state,
        "heartbeat": heartbeat,
        "pending_proposals": pending,
        "approvals": approvals,
        "decisions": decisions,
        "trajectory": trajectory,
        "logs": logs,
        "checkpoint": checkpoint,
        "bakeoff": bakeoff,
        "prover_bakeoff": prover_bakeoff,
        "mlflow_runs": mlflow_runs,
        "memory": memory_summary,
        "cognitive": cognitive_summary,
        "transfer": transfer_summary,
        "ashby": ashby_summary,
        "law_shift": law_shift_summary,
        "multigen": multigen_summary,
        "formal_proofs": formal_proofs_summary,
        "tier2_stress": tier2_stress,
        "tier3_scorecard": tier3_scorecard,
        "multigen_replay": multigen_replay,
        "hegemon_multigen": hegemon_multigen,
        "hegemon_replay": hegemon_replay,
        "hegemon_gauntlet": hegemon_gauntlet,
        "hegemon_learning_curve": hegemon_learning_curve,
        "arc_official": arc_official,
        "arc_wake_sleep_curve": arc_wake_sleep_curve,
        "arc_governed": arc_governed,
        "vs_transformer": vs_transformer,
        "mundaneum": mundaneum_report,
        "audit_integrity": audit_integrity,
        "episode_series": episode_series,
        "checkpoint_series": checkpoint_series,
        "proposal_diffs": proposal_diffs,
        "multi_runs": multi_runs,
    }
