"""Command-line entry point for the governor workstation.

    prometheus-governor keygen  --home ~/.prometheus-governor
    prometheus-governor policy  --home ... --run-id run-001 --audit-seeds 1000-1049 --model-pin qwen=<hash>
    prometheus-governor init    --home ... --exchange ~/drive/prometheus/run-001 --baseline <bundle>
    prometheus-governor run     --home ... --exchange ...        (loop: decide proposals, send heartbeats)
    prometheus-governor kill    --home ... --exchange ... --reason "..."
    prometheus-governor status  --home ...
    prometheus-governor verify-log <path.jsonl>

The key passphrase is read from the PROMETHEUS_GOVERNOR_PASSPHRASE environment
variable if set, otherwise prompted for.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import sys
import time
from pathlib import Path

from ..common.eventlog import verify_log
from .keys import generate_private_key, load_private_key, public_key_hex, save_private_key
from .policy import Policy
from .service import Governor
from .verify import verify_run_integrity

KEY_FILE = "governor_key.pem"


def _passphrase(confirm: bool = False) -> bytes | None:
    env = os.environ.get("PROMETHEUS_GOVERNOR_PASSPHRASE")
    if env is not None:
        return env.encode() or None
    pw = getpass.getpass("Governor key passphrase (empty for none): ")
    if confirm and pw != getpass.getpass("Repeat passphrase: "):
        sys.exit("passphrases do not match")
    return pw.encode() or None


def _seeds(spec: str) -> list[int]:
    out: list[int] = []
    for part in spec.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            out.extend(range(int(lo), int(hi) + 1))
        elif part:
            out.append(int(part))
    return out


def _governor(args) -> Governor:
    key = load_private_key(Path(args.home) / KEY_FILE, _passphrase())
    return Governor(Path(args.home), Path(args.exchange), key)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="prometheus-governor")
    sub = p.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("keygen"); s.add_argument("--home", required=True)
    s = sub.add_parser("policy")
    s.add_argument("--home", required=True); s.add_argument("--run-id", required=True)
    s.add_argument("--audit-seeds", required=True, help="e.g. 1000-1049")
    s.add_argument("--model-pin", action="append", default=[], help="name=commit_hash")
    s.add_argument("--max-generations", type=int, default=10)
    s.add_argument("--require-ready", action="store_true",
                   help="require a .ready marker file inside proposal dirs before reviewing")
    s.add_argument("--require-formal-certificates", action="store_true",
                   help="require verified Lean proof certificates in audit_certificates.json")
    s.add_argument("--verify-certificate-lean", action="store_true",
                   help="compile submitted audit_certificates.json proofs with Lean 4 inside the governor")
    s.add_argument("--min-certificate-coverage", type=float, default=1.0,
                   help="minimum fraction of audit seeds with verified certificates (default 1.0)")
    s.add_argument("--require-claim-binding", action="store_true",
                   help="require cryptographic execution_attestation.json binding audit_claims.json to bundle variant_hash")
    s.add_argument("--require-challenge-nonce", action="store_true",
                   help="require fresh governor heartbeat challenge_nonce in execution_attestation.json")
    s.add_argument("--verify-deterministic-repro", action="store_true",
                   help="re-run trusted built-in engine for pure-parameter (zero-.py) Hidden-Law bundles")
    s.add_argument("--audit-backend", default="hidden_law",
                   choices=["hidden_law", "hegemon_replay", "arc_agi", "arc3_replay"],
                   help="governor audit verification backend (default hidden_law)")
    s.add_argument("--audit-config-json", default=None,
                   help="optional JSON object with backend-specific audit config (e.g. Hegemon ruleset/opponent/max_turns)")
    for name in ("init", "run", "kill"):
        s = sub.add_parser(name)
        s.add_argument("--home", required=True); s.add_argument("--exchange", required=True)
        if name == "init":
            s.add_argument("--baseline", required=True)
        if name == "run":
            s.add_argument("--once", action="store_true")
        if name == "kill":
            s.add_argument("--reason", required=True)
    s = sub.add_parser("status"); s.add_argument("--home", required=True)
    s = sub.add_parser("verify-log"); s.add_argument("path")
    s = sub.add_parser("verify")
    s.add_argument("--exchange", required=True, help="Synced run exchange directory")
    s.add_argument("--home", default=None, help="Optional local governor home directory")
    s.add_argument("--pubkey-hex", default=None, help="Optional 64-hex Ed25519 governor public key")
    s.add_argument("--require-pubkey", action="store_true", help="Fail if governor public key cannot be found")
    s.add_argument("--verify-certificate-lean", action="store_true", default=None,
                   help="Also re-compile any attached audit_certificates.json proofs with Lean 4")
    s.add_argument("--json", action="store_true", dest="as_json", help="Emit machine-readable JSON")
    args = p.parse_args(argv)

    if args.cmd == "keygen":
        home = Path(args.home); home.mkdir(parents=True, exist_ok=True, mode=0o700)
        key = generate_private_key()
        save_private_key(key, home / KEY_FILE, _passphrase(confirm=True))
        pub = public_key_hex(key)
        (home / "governor_public_key.txt").write_text(pub + "\n")
        print(f"public key (copy to the Colab runtime config): {pub}")
    elif args.cmd == "policy":
        pins = dict(pin.split("=", 1) for pin in args.model_pin)
        audit_cfg = json.loads(args.audit_config_json) if args.audit_config_json else {}
        if not isinstance(audit_cfg, dict):
            sys.exit("--audit-config-json must decode to a JSON object")
        policy = Policy(
            run_id=args.run_id,
            audit_seeds=_seeds(args.audit_seeds),
            model_pins=pins,
            max_generations=args.max_generations,
            require_ready_marker=args.require_ready,
            require_formal_certificates=args.require_formal_certificates,
            verify_certificate_lean=args.verify_certificate_lean,
            min_certificate_coverage=args.min_certificate_coverage,
            require_claim_binding=args.require_claim_binding,
            require_challenge_nonce=args.require_challenge_nonce,
            verify_deterministic_repro=args.verify_deterministic_repro,
            audit_backend=args.audit_backend,
            audit_config=audit_cfg,
        )
        policy.save(Path(args.home) / "policy.json")
        print(f"policy written: {len(policy.audit_seeds)} audit worlds, {len(pins)} model pins")
    elif args.cmd == "init":
        st = _governor(args).init_run(Path(args.baseline))
        print(f"run initialised: baseline audit score {st.audit_score:.3f}")
    elif args.cmd == "run":
        gov = _governor(args)
        while True:
            for d in gov.step():
                b = d["body"]
                print(f"gen {b['generation']}: {b['decision']} - {'; '.join(b['reasons'])}")
            if args.once:
                break
            time.sleep(gov.policy.heartbeat_interval_s)
    elif args.cmd == "kill":
        _governor(args).kill(args.reason)
        print("kill switch pulled; halt heartbeat written")
    elif args.cmd == "status":
        print((Path(args.home) / "state.json").read_text())
    elif args.cmd == "verify-log":
        r = verify_log(args.path)
        print(json.dumps(r.__dict__))
        return 0 if r.ok else 1
    elif args.cmd == "verify":
        rep = verify_run_integrity(
            args.exchange,
            governor_home=args.home,
            public_key_hex=args.pubkey_hex,
            require_public_key=args.require_pubkey,
            verify_certificate_lean=args.verify_certificate_lean,
        )
        if args.as_json:
            print(json.dumps(rep.to_dict(), indent=2, sort_keys=True))
        else:
            print(f"Prometheus v1 Cryptographic Audit ({rep.exchange})")
            print("-" * 64)
            for c in rep.checks:
                tag = "PASS" if c.ok else "FAIL"
                print(f"[{tag}] {c.name:<22} {c.detail}")
            print("-" * 64)
            print("Result:", "VERIFIED" if rep.ok else f"FAILED ({len(rep.errors)} issue(s))")
        return 0 if rep.ok else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
