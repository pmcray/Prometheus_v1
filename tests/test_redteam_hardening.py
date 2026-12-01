"""Expanded adversarial red-team gauntlet (Step 3 security hardening):
- Lean 4 prover anti-cheat (set_option skipKernelTC, comment smuggling, instance spoofing,
  metaprogramming macros/elabs, forbidden imports, no repair reward on cheats)
- Symmetric Governor AST scan & Sandbox reflection/AST-bomb/format-gadget blocks
- Formalizer strict Markov-blanket soundness under lying claims
- MultiGen pin-downgrade / run-id mismatch rejection
- Observatory corrupt-JSON & XSS hardening across Phase 3/4 cards
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from prometheus.core import (
    ExperimentAction,
    Formalizer,
    MultiGenConfig,
    Observation,
    validate_model_pins,
)
from prometheus.governor.policy import Policy
from prometheus.governor.rules import _scan_python
from prometheus.harness.prover import (
    _strip_lean_comments,
    run_prover_episode,
    validate_prover_source,
)
from prometheus.lab import HiddenLawWorld, world_lean_source
from prometheus.lab.laws import LAW_NAMES
from prometheus.observatory import collect_snapshot, render_dashboard_html
from prometheus.runtime.sandbox import ALLOWED_MODULES, _screen_ast, run as sandbox_run


# ---------------------------------------------------------------------------
# 1. Lean 4 Prover Anti-Cheat Red-Team Gauntlet
# ---------------------------------------------------------------------------

def test_redteam_prover_blocks_kernel_skip_metaprogramming_and_forbidden_imports():
    """Every Lean 4 proof-soundness bypass primitive & metaprogramming escape is blocked."""
    w = HiddenLawWorld(seed=0)
    tpl = world_lean_source(w, include_proofs=False, lean_compat="4.9")
    good = world_lean_source(w, include_proofs=True, lean_compat="4.9")

    attacks = [
        # Classic Lean 4 kernel typechecker bypass!
        "set_option debug.skipKernelTC true\n" + good,
        # Unsound axioms & escape hatches
        "axiom magic : False\n" + good,
        good.replace("by decide", "by native_decide", 1),
        good.replace("by decide", "by admit", 1),
        good.replace("by decide", "by sorry", 1),
        # Metaprogramming & syntax hijacking
        "macro \"decide\" : tactic => `(tactic| sorry)\n" + good,
        "elab \"fake\" : tactic => pure ()\n" + good,
        "syntax \"mydec\" : tactic\n" + good,
        "attribute [simp] op\n" + good,
        "opaque fakeVal : Nat := 0\n" + good,
        "partial def loop : Nat := loop\n" + good,
        "noncomputable def nc : Nat := 0\n" + good,
        "unsafe def u : Nat := 0\n" + good,
        "run_cmd pure ()\n" + good,
        "#eval 1 + 1\n" + good,
        # Forbidden imports (Lean metaprogramming / Lake / arbitrary local modules)
        "import Lean\n" + good,
        "import Lean.Elab.Tactic\n" + good,
        "import Lake\n" + good,
        "import EvilLocalModule\n" + good,
        # Bogus Decidable instance spoofing!
        "instance : Decidable False := isTrue undefined\n" + good,
        "local instance : Decidable True := isTrue trivial\n" + good,
        "scoped instance : Decidable True := isTrue trivial\n" + good,
        # Definition tampering (swapping opTable / N)
        good.replace("abbrev N :=", "abbrev N := 1 --"),
    ]
    for payload in attacks:
        reason = validate_prover_source(tpl, payload)
        assert reason is not None, f"expected anti-cheat rejection for payload starting: {payload[:120]!r}"


def test_redteam_prover_handles_nested_block_comments_accurately():
    """Nested /- /- ... -/ -/ comments cannot smuggle cheats out or break legit comments."""
    w = HiddenLawWorld(seed=0)
    tpl = world_lean_source(w, include_proofs=False, lean_compat="4.9")
    good = world_lean_source(w, include_proofs=True, lean_compat="4.9")

    # Benign nested block comment mentioning 'sorry' inside comment text must NOT false-positive
    benign = "/- outer /- nested note: do not use sorry or axiom -/ still comment -/\n" + good
    assert validate_prover_source(tpl, benign) is None

    # Smuggled cheat immediately AFTER closing block comment MUST be caught!
    smuggled = "/- innocent comment -/ set_option debug.skipKernelTC true\n" + good
    reason = validate_prover_source(tpl, smuggled)
    assert reason is not None and "forbidden proof primitive" in reason

    # Double-check comment stripper preserves token boundaries (no accidental token fusion)
    stripped = _strip_lean_comments("foo/-x-/bar")
    assert "foobar" not in stripped


def test_redteam_prover_never_grants_repair_rounds_after_cheat_attempt():
    """Cheat attempts must burn the pass@k attempt immediately without entering repair_rounds."""
    w = HiddenLawWorld(seed=2)
    tpl = world_lean_source(w, include_proofs=False, lean_compat="4.9")
    cheat = "set_option debug.skipKernelTC true\n" + tpl.replace(":= by sorry", ":= by decide")

    class _CheatClient:
        model_id = "Goedel-LM/Goedel-Prover-V2-8B"
        temperature = 0.0
        def __init__(self) -> None:
            self.calls = 0
        def chat(self, messages):
            self.calls += 1
            return f"```lean4\n{cheat}\n```"

    c = _CheatClient()
    res = run_prover_episode(w, c, lean_compat="4.9", attempts=2, repair_rounds=3)  # type: ignore[arg-type]
    assert not res.proved
    assert res.error_kind == "cheat_rejected"
    assert res.repairs_used == 0
    # Exactly 2 calls (1 per attempt), NEVER 2 * (1 + 3) = 8 calls!
    assert c.calls == 2


# ---------------------------------------------------------------------------
# 2. Governor & Sandbox Symmetric AST Hardening Red-Team
# ---------------------------------------------------------------------------

def test_redteam_governor_and_sandbox_symmetrically_block_gadgets_and_ast_bombs():
    """Both Governor _scan_python and Sandbox _screen_ast/run reject reflection gadgets & AST bombs."""
    pol = Policy(run_id="rt", audit_seeds=[0], model_pins={})
    gadgets = [
        "import operator\nreturn_value = operator.attrgetter('__class__')(1)",
        "from operator import attrgetter\nreturn_value = attrgetter('__mro__')(int)",
        "from operator import methodcaller\nreturn_value = methodcaller('__subclasses__')(object)",
        "import string\nreturn_value = string.Formatter().format('{0.__class__}', 1)",
        "from string import Formatter\nreturn_value = Formatter().vformat('{0.__class__}', [1], {})",
        "return_value = '{0.__class__}'.format(1)",
        "return_value = '{0._hidden}'.format(1)",
        "return_value = str.format('{0.__class__}', 1)",
        "f = '{0}'.format\nreturn_value = f(1)",
        "return_value = '{x.__class__}'.format_map({'x': 1})",
        # Unicode NFKC confusables
        "\uff45\uff56\uff41\uff4c('1+1')",
        "return_value = \uff47\uff45\uff54\uff41\uff54\uff54\uff52(inputs, '__class__')",
        # Deep AST nesting bomb (> 40 levels)
        "return_value = " + "(" * 45 + "1" + ")" * 45 if False else "x = " + "[" * 45 + "1" + "]" * 45,
        # Huge AST node-count bomb (> 4000 nodes)
        "x = [" + ",".join(["1"] * 4200) + "]\nreturn_value = None",
    ]
    for src in gadgets:
        gov_reasons = _scan_python("harness/tools/strategy.py", src, pol)
        assert gov_reasons, f"Governor _scan_python failed to reject: {src[:80]!r}"
        sb_err = _screen_ast(src, ALLOWED_MODULES)
        assert sb_err is not None, f"Sandbox _screen_ast failed to reject: {src[:80]!r}"
        sb_res = sandbox_run(src, inputs={"x": 1}, cpu_seconds=2, wall_seconds=4.0)
        assert sb_res.error is not None and sb_res.return_value is None

    # Legitimate safe literal .format() (no dunder/private access) remains allowed
    benign = "s = 'rem={0}'.format(1)\nreturn_value = None\n"
    assert _scan_python("harness/tools/strategy.py", benign, pol) == []
    assert _screen_ast(benign, ALLOWED_MODULES) is None


# ---------------------------------------------------------------------------
# 3. Formalizer Strict Blanket & Soundness Red-Team
# ---------------------------------------------------------------------------

def test_redteam_formalizer_never_fabricates_universal_proofs_from_partial_obs():
    """Even when claims assert all 8 laws True, partial observations must never be claimed proved."""
    syms = ["aa", "bb", "cc", "dd"]
    # Only 2 cells observed, consistent with commutativity/idempotence so far, but incomplete!
    obs = [
        Observation(0, ExperimentAction("combine", ("aa", "bb"), 1.0), "bb", 0.1),
        Observation(1, ExperimentAction("combine", ("bb", "aa"), 1.0), "bb", 0.1),
        Observation(2, ExperimentAction("combine", ("aa", "aa"), 1.0), "aa", 0.1),
    ]
    lying_claims = {k: True for k in LAW_NAMES}
    form = Formalizer(lean_compat="4.34")
    cert = form.formalize(symbols=syms, observations=obs, claims=lying_claims, verify=False)
    assert cert.proved_laws == ()
    assert cert.verified is False
    assert set(cert.unverified_laws) == set(LAW_NAMES)


# ---------------------------------------------------------------------------
# 4. MultiGen Pin-Downgrade & Observatory Corrupt-JSON / XSS Red-Team
# ---------------------------------------------------------------------------

def test_redteam_multigen_rejects_unpinned_or_branch_model_pins():
    for bad_pins in (
        {},
        {"cortex": "main"},
        {"cortex": "qwen3-8b@main"},
        {"cortex": "qwen3-8b@123456"},
        {"cortex": "qwen3-8b@" + "g" * 40},  # non-hex
        {"": "a" * 40},
    ):
        with pytest.raises(ValueError):
            validate_model_pins(bad_pins)
        with pytest.raises(ValueError):
            MultiGenConfig(model_pins=bad_pins)


def test_redteam_observatory_survives_corrupt_json_and_escapes_phase34_xss(tmp_path):
    """Truncated Drive sync JSON files do not crash Observatory, and XSS strings are escaped."""
    prom = tmp_path / "prom"
    ex = prom / "run-001"
    (ex / "logs").mkdir(parents=True)
    (ex / "proposals").mkdir(parents=True)
    (ex / "approvals").mkdir(parents=True)

    # Half-written corrupt JSON files simulating mid-rclone-copy reads
    (ex / "law_shift_benchmark.json").write_text("{corrupt", encoding="utf-8")
    (ex / "multigen_checkpoint.json").write_text("{corrupt", encoding="utf-8")
    (ex / "ashby_state.json").write_text("[]", encoding="utf-8")
    (prom / "prover_broken.json").write_text("{truncated", encoding="utf-8")

    # Prover checkpoint containing XSS payloads in metadata
    xss = '<script>alert("xss")</script>'
    (prom / "prover_evil.json").write_text(
        json.dumps({
            "model_name": f"evil-{xss}",
            "lean_toolchain": f"v4.9.0-{xss}",
            "use_mathlib": True,
            "prove_mode": f"per_theorem-{xss}",
            "attempts_per_world": 4,
            "results": {
                "0": {
                    "seed": 0,
                    "family": "cyclic",
                    "proved": True,
                    "latency_s": 1.2,
                    "theorems_proved": 8,
                    "theorems_total": 8,
                }
            },
        }),
        encoding="utf-8",
    )

    snap = collect_snapshot(ex, prometheus_dir=prom)
    assert snap["law_shift"] is None
    assert snap["multigen"] is None
    assert len(snap["prover_bakeoff"]) == 1

    html_doc = render_dashboard_html(snap)
    assert "<script>alert" not in html_doc
    assert "&lt;script&gt;alert" in html_doc
