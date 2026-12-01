# Prometheus v1: context for Claude Code

## What this is
A small, fully inspectable demonstrator of I.J. Good's ultraintelligence principles
("Speculations Concerning the First Ultraintelligent Machine", 1966), combined with
Ashby's ultrastability (*Design for a Brain*), Hofstadter's strange loops (*GEB*) and
Friston's free-energy principle. The Chief Scientist is Paul (this machine's owner).
Built from scratch: Prometheus v0 code and definitions do not apply.

The full design is in the Claude Docs document "Prometheus v1 Demonstrator: Design and
Roadmap". Key decisions from it are summarised below; treat them as settled unless Paul
says otherwise.

## Settled design decisions
- **One environment:** the Hidden-Law Lab (`src/prometheus/lab/`): procedurally generated
  finite algebraic worlds with 8 hidden laws. The agent discovers laws by noisy, costed
  experiments, then states and proves them in Lean.
- **Foundation model runs locally, no web API, ever.** Open-weight, Apache 2.0, served by
  vLLM inside a Google Colab GPU runtime. Lead candidates: Qwen3.8-27B (cortex) and
  Goedel-Prover-V2-8B (Lean 4.9 proofs); Gemma 4 31B as alternative; gpt-oss-20b as a
  T4 fallback. Final pick comes from a Phase 0 bake-off. Weights are pinned to Hugging
  Face commit hashes, safetensors only, custom remote code disabled.
- **Self-improvement is bounded:** up to 10 gated generations per run. Variants may change
  only `harness/{prompts,mesh,memory_params,tools,evaluators}/`, never model weights,
  the governor, the audit suite, essential-variable bounds or the Markov-blanket schema.
- **Governor runs on this Linux laptop**, as a systemd service, outside Colab. It talks to
  Colab only through a Google Drive folder synced with rclone. It holds the only Ed25519
  signing key; Colab holds the public key. Colab installs nothing without a signed
  approval and halts when heartbeats stop, expire, are replayed or carry halt=true.
- **Audit scores are computed by the governor**, which rebuilds audit worlds from their
  seeds and checks the runtime's claims against ground truth. Proxy-only gains (evaluator
  score up, audit score not) are vetoed.
- **Stack:** Python 3.11+, PyTorch, vLLM, RxInfer.jl via juliacall (pymdp for prototypes),
  Lean 4.9 + matching Mathlib, MLflow file store, hash-chained JSONL logs on Drive.
  Everything on Colab must checkpoint to Drive and resume after a forced restart.

## Rules for working in this repo
- Never weaken a governor rule, the gate's checks or a `test_redteam_*` test to make
  something pass. If a rule blocks legitimate work, stop and ask Paul.
- Every new way of attacking the governor or gate gets a `test_redteam_*` test.
- Agent-generated code must never run on this laptop. The governor process needs no
  network (the systemd unit denies it); only the rclone job touches Drive.
- Never commit keys, passphrases or `state.json` (see `.gitignore`).
- Run `pytest -q` before every commit; all tests must pass.

## Commands
```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
pytest -q                     # 247+ tests (including live Lean 4 compilation + Phase 1, 2 & 3 suites)
pytest -q -k redteam          # governor, gate, sandbox, core, transfer, ashby, prover, law-shift & multigen red-team set
prometheus-governor --help
prometheus-observatory --help
prometheus-verify-worlds --help
prometheus-benchmark --help
```

## Where things stand (`v0.5.0` on `phase4-foundations` — Phases 0–2 live-verified on Colab; Phase 3 & Phase 4 Foundations complete)
Done (code, tests, workstation deployment, and live Colab verification):
- Audit log, variant bundles, governor (keys, signed approvals/heartbeats, file locking,
  rules, audit scoring, proxy-gain check, kill switch, CLI), and Colab-side gate with
  persistent Drive state (`INSTALL_ROOT` on local ext4 `/content/installed_harness`).
- Live Colab Phase 0, Phase 1 & Phase 2 verification (`run-001`): `g1c` (gen 1), `g2` (gen 2),
  and **`g3b` (gen 3, `analogy_balanced`)** approved & installed through live Drive/workstation
  governor (with `g3` veto `1.000 -> 0.998` verifying the safety loop live); forced restart
  recovery and governor-stop halt verified; `qwen3-8b` raw baseline 63.94% pinned at
  `b968826d9c46dd6066d109eabc6255188de91218`; live Phase 1+2 Colab runs scored **99.69%** on
  200 worlds (35.91 mean budget, 98.7% early-stop, 24 MDL assemblies, 2,601 analogy hints).
- Workstation deployment: `governor` user, `prometheus-governor.service` (network denied),
  `rclone-sync.timer` / `rclone-sync.service` syncing with Google Drive, and
  `deploy/init-run-002.sh` bootstrap helper for pinned `run-002`.
  Confirm with Paul before any `sudo` step when updating deployed units/venv.
- Hidden-Law Lab v0 + Lean 4 ground-truth statement & `decide` proof layer (`v4.34.1`
  pinned in `lean/PrometheusLaws/`, 1,000 worlds verified in `lean/verified_1000_worlds.json`)
  plus isolated Lean 4.9.0 prover project (`lean/PrometheusProver49/`).
- Hardened subprocess sandbox (`python -I`, AST screen, import allowlist, audit hook,
  rlimits, dedicated result pipe).
- **Phase 1 Cognitive Core (`src/prometheus/core/`):** immutable Markov blanket (`RestrictedWorld`,
  `EssentialBounds`), pure-Python `ExactBayesianBackend` (120 consistent law profiles, incremental
  Friston EFE, forgetting factor + surprise-driven global belief decay), Good's MDL `AssemblyMemory`,
  strict immutable→mutable `harness/` loader, and hybrid `CognitiveAgent`.
- **Phase 2 Hofstadter Transfer & Ashby Ultrastability (`transfer.py`, `ashby.py`):**
  symbol-agnostic `StructuralAnalogyTransfer` with tempered evidence-annealed priors, discriminative
  probe suggestions, and Bayesian surprise-spike anti-dogmatism guard; `HomeostaticMonitor` guarding
  immutable `EssentialBounds` with persistent `ashby_state.json`; dual-budget `AshbyProposer`.
- **Phase 3 Law-Shift Recovery, Lean 4.9 Prover Bake-off & Pinned Multi-Gen (`law_shift.py`, `prover_runner.py`, `multigen.py`):**
  - Mid-run `shift_laws()` stress benchmark (`run_law_shift_benchmark`) comparing static Gen-0 vs
    Ashby-adapted `forgetting_adapt` (**52.1% → 100.0%** post-shift recovery on 6-world suite).
  - Resumable Lean 4.9 `pass@k` prover bake-off (`ProverBakeoffRunner`, `lean_compat="4.9"`,
    `lean/PrometheusProver49/`, strict anti-cheat & statement-tampering validation).
  - Resumable pinned multi-generation self-improvement orchestrator (`MultiGenRunner`,
    `build_pinned_baseline_bundle`, `deploy/init-run-002.sh`) enforcing 40-hex `model_pins`.
- Resumable Colab runtime notebook (`colab/prometheus_runtime.ipynb`) wired with Phase 1, 2 & 3
  cells (Cell 4d Lean 4.9 `pass@k`, Cell 4e Ashby `g3b`, Cell 4f Law-Shift, Cell 4g `run-002` Multi-Gen).
- Local read-only Observatory dashboard (`src/prometheus/observatory/`) with Phase 1, 2, 3 & 4
  telemetry cards (`memory`, `cognitive`, `transfer`, `ashby`, `law_shift`, `prover_bakeoff`,
  `multigen`, `formal_proofs`), zero-dependency inline SVG charts against immutable `EssentialBounds`,
  proposal/generation unified diffs, and safe sibling multi-run comparison (`/?run=run-002`).
- **Phase 4 Foundations (`strategies.py`, `formalizer.py`, `charts.py`, `benchmark.py`):**
  - Code-mutating `AshbyProposer(enable_code_mutations=True)` synthesizing, 3-stage validating
    (governor AST + sandbox AST + live sandbox smoke test), and screening real Python
    `harness/tools/strategy.py` & `harness/evaluators/score.py` artifacts with full `sandbox_errors`
    accounting (E2E verified: Governor approves genuine sandboxed tool, vetoes Goodharted evaluator).
  - Blanket-respecting closed-loop `Formalizer` (Discover -> Reconstruct -> Witness/Prove in Lean 4)
    verifying complete universal theorems and partial-observation constructive counterexample
    witnesses across both Lean `4.34` and Lean `4.9.0`, emitting hash-chained `formal_proof` events.
  - Hardened sandbox (`operator.attrgetter`/`methodcaller`, `str.format`/`format_map` dunder blocks,
    Unicode NFKC & resource-bomb red-team tests) and `Gate` corrupt-state/malformed-timestamp checks.
  - Reproducible offline benchmark scorecard CLI (`prometheus-benchmark`).

Next (Live Colab GPU Execution of Phase 3):
1. Run Cell 4f (Law-Shift Stress Benchmark) on Colab and inspect the Phase 3 card in Observatory.
2. Run Cell 4b-setup (`goedel-prover-v2-8b`) + Cell 4d (Lean 4.9 `pass@4` prover bake-off) on Colab GPU.
3. Bootstrap `run-002` on workstation (`deploy/init-run-002.sh`) and run Cell 4g (pinned multi-generation self-improvement).
