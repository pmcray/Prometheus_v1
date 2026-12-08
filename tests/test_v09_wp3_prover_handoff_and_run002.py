"""v0.9.0 WP3 tests: targeted witness injection in repair prompts, within-world
proved-lemma handoff in Lean 4.9 per_theorem mode, checkpoint inspector, and
dual-pin + proof-carrying validation of deploy/init-run-002.sh.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from prometheus.bakeoff import (
    ProverBakeoffConfig,
    ProverBakeoffRunner,
    inspect_prover_checkpoint,
)
from prometheus.governor.keys import generate_private_key, public_key_hex, save_private_key
from prometheus.governor.verify import verify_run_integrity
from prometheus.harness.prover import (
    build_repair_message,
    extract_structural_hints_from_world,
    render_proved_lemma_context,
    render_structural_hint,
    run_prover_episode,
    validate_prover_source,
)
from prometheus.lab import HiddenLawWorld, prover_lean_project_dir

REPO_ROOT = Path(__file__).resolve().parents[1]


class _HintAndRepairMockProver:
    """Mock prover that verifies witness hints appear on repair turns and lemma handoff
    context appears for dependent theorems, emitting real Lean 4.9 `decide` proofs.
    """

    model_id = "Goedel-LM/Goedel-Prover-V2-8B"
    temperature = 0.0

    def __init__(self, *, fail_first_on_thm: str | None = None) -> None:
        self.fail_first_on_thm = fail_first_on_thm
        self.seen_messages: list[list[dict[str, str]]] = []
        self._failed_once: set[str] = set()

    def health_check(self) -> bool:
        return True

    def chat(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        self.seen_messages.append(list(messages))
        user_first = messages[0]["content"]
        # Extract the ```lean4 ... ``` template block
        start = user_first.index("```lean4\n") + len("```lean4\n")
        end = user_first.index("\n```", start)
        tpl = user_first[start:end]

        if (
            self.fail_first_on_thm
            and f"theorem {self.fail_first_on_thm} " in tpl
            and self.fail_first_on_thm not in self._failed_once
            and len(messages) == 1
        ):
            self._failed_once.add(self.fail_first_on_thm)
            # Trigger a real Lean 4.9 compiler error (`unknown_identifier`) on turn 0
            return "```lean4\n" + tpl.replace(":= by sorry", ":= by exact nonexistent_lemma_xyz") + "\n```"

        # Succeed with real Lean 4.9 proof
        return "```lean4\n" + tpl.replace(":= by sorry", ":= by decide") + "\n```"


def test_repair_message_injects_structural_hint_and_converges_on_lean49():
    """build_repair_message includes witness hints and drives real Lean 4.9 repair recovery."""
    world = HiddenLawWorld(seed=0)
    hints = extract_structural_hints_from_world(world)
    hint_txt = render_structural_hint(hints, theorem_name="commutative", lean_compat="4.9")
    msg = build_repair_message(
        "error: unknown identifier 'foo'",
        lean_compat="4.9",
        use_mathlib=False,
        structural_hint=hint_txt,
    )
    assert "unknown_identifier" in msg
    assert "Structural proof-plan hints" in msg

    p49 = prover_lean_project_dir()
    assert p49 is not None
    # Pick the first theorem name on world 0 (either commutative or not_commutative)
    first_thm = "commutative" if world.ground_truth()["commutative"] else "not_commutative"
    mock = _HintAndRepairMockProver(fail_first_on_thm=first_thm)
    res = run_prover_episode(
        world,
        mock,  # type: ignore[arg-type]
        lean_compat="4.9",
        project_dir=p49,
        prove_mode="per_theorem",
        repair_rounds=1,
        use_structural_hints=True,
        use_lemma_handoff=True,
    )
    assert res.proved, res.error
    assert res.repairs_used >= 1
    assert res.per_theorem_winning_turn.get(first_thm) == 1
    assert res.used_lemma_handoff is True
    assert res.lemmas_handed_off >= 1

    # Confirm the repair user message received the structural hint context!
    repair_turns = [m for m in mock.seen_messages if len(m) >= 3]
    assert repair_turns, "expected at least one repair turn"
    assert "Structural proof-plan hints" in repair_turns[0][-1]["content"]

    # Confirm dependent theorem prompt received already-verified lemma handoff context!
    handoff_prompts = [
        m[0]["content"] for m in mock.seen_messages
        if "Already-verified algebraic facts for this exact world" in m[0]["content"]
    ]
    assert handoff_prompts, "expected at least one theorem prompt with lemma handoff context"


def test_prover_runner_lemma_handoff_checkpoint_and_inspector(tmp_path: Path):
    """ProverBakeoffRunner checkpoints lemma handoff telemetry and inspect_prover_checkpoint summarizes it."""
    p49 = prover_lean_project_dir()
    assert p49 is not None
    ckpt = tmp_path / "prover_goedel-prover-v2-8b.json"
    cfg = ProverBakeoffConfig(
        model_name="goedel-prover-v2-8b",
        n_worlds=1,
        seeds=[0],
        lean_compat="4.9",
        prove_mode="per_theorem",
        repair_rounds=1,
        use_structural_hints=True,
        use_lemma_handoff=True,
        lean_project_dir=str(p49),
        checkpoint_path=str(ckpt),
        check_health=False,
    )
    runner = ProverBakeoffRunner(cfg, client=_HintAndRepairMockProver())  # type: ignore[arg-type]
    summary = runner.run()
    assert summary.n_proved == 1
    assert summary.use_lemma_handoff is True
    assert summary.total_lemmas_handed_off >= 1

    info = inspect_prover_checkpoint(ckpt)
    assert info["exists"] is True
    assert info["use_lemma_handoff"] is True
    assert info["completed_worlds"] == 1
    assert info["proved_worlds"] == 1
    assert info["pass_rate"] == 1.0


def test_lemma_handoff_context_does_not_relax_private_helper_or_statement_validation():
    """Prover validator still rejects any injected helper theorem or altered statement."""
    world = HiddenLawWorld(seed=0)
    hints = extract_structural_hints_from_world(world)
    ctx = render_proved_lemma_context(
        "has_inverses",
        {"has_identity": "theorem has_identity : ∃ e : Fin N, ∀ a : Fin N, op e a = a ∧ op a e = a"},
        hints,
    )
    assert "has_identity" in ctx

    tpl = (
        "abbrev N := 3\n"
        "def op (a b : Fin N) : Fin N := a\n"
        "theorem has_inverses : ∃ e : Fin N, ∀ a : Fin N, op e a = a := by sorry\n"
    )
    smuggled = (
        "abbrev N := 3\n"
        "def op (a b : Fin N) : Fin N := a\n"
        "private theorem helper_id : True := trivial\n"
        "theorem has_inverses : ∃ e : Fin N, ∀ a : Fin N, op e a = a := by decide\n"
    )
    err = validate_prover_source(tpl, smuggled)
    assert err is not None
    assert "altered" in err


def test_init_run_002_script_syntax_dryrun_and_isolated_dual_pin_bootstrap(tmp_path: Path):
    """deploy/init-run-002.sh passes bash -n, --dry-run, and full isolated dual-pin + formal-cert bootstrap."""
    script = REPO_ROOT / "deploy" / "init-run-002.sh"
    assert script.is_file()

    chk = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True, check=False)
    assert chk.returncode == 0, chk.stderr

    gov_home = tmp_path / "home-run-002"
    exchange = tmp_path / "drive" / "run-002"
    venv_dir = Path(sys.prefix)
    # Create an isolated temporary Ed25519 keypair to exercise KEY_SRC/PUB_SRC copy non-interactively
    src_key_dir = tmp_path / "src_home"
    src_key_dir.mkdir(parents=True)
    key = generate_private_key()
    key_src = src_key_dir / "governor_key.pem"
    pub_src = src_key_dir / "governor_public_key.txt"
    save_private_key(key, key_src, passphrase=None)
    pub_src.write_text(public_key_hex(key.public_key()) + "\n", encoding="utf-8")

    base_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "RUN_ID": "run-002",
        "MODEL_PIN": "cortex=qwen3-8b@b968826d9c46dd6066d109eabc6255188de91218",
        "PROVER_MODEL_PIN": "prover=goedel-prover-v2-8b@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "AUDIT_SEEDS": "1000-1002",
        "REQUIRE_FORMAL_CERTIFICATES": "1",
        "VERIFY_CERTIFICATE_LEAN": "0",
        "GOV_HOME": str(gov_home),
        "EXCHANGE": str(exchange),
        "VENV": str(venv_dir),
        "KEY_SRC": str(key_src),
        "PUB_SRC": str(pub_src),
        "PROMETHEUS_GOVERNOR_PASSPHRASE": "",
    }

    # 1. Dry-run makes zero filesystem changes
    dry = subprocess.run(
        ["bash", str(script), "--dry-run"],
        env=base_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert dry.returncode == 0, dry.stderr
    assert "DRY-RUN" in dry.stdout
    assert "PROVER_PIN" in dry.stdout
    assert not gov_home.exists()
    assert not exchange.exists()

    # 2. Live isolated bootstrap creates dual-pin proof-carrying policy + baseline + passes verify!
    live = subprocess.run(
        ["bash", str(script)],
        env=base_env,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert live.returncode == 0, f"stdout:\n{live.stdout}\nstderr:\n{live.stderr}"
    assert "Result: VERIFIED" in live.stdout

    policy_data = json.loads((gov_home / "policy.json").read_text(encoding="utf-8"))
    assert policy_data["run_id"] == "run-002"
    assert policy_data["model_pins"]["cortex"] == "qwen3-8b@b968826d9c46dd6066d109eabc6255188de91218"
    assert policy_data["model_pins"]["prover"] == "goedel-prover-v2-8b@aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"
    assert policy_data["require_formal_certificates"] is True

    report = verify_run_integrity(exchange, governor_home=gov_home, require_public_key=True)
    assert report.ok, report.format_text()
