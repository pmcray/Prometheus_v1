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
pytest -q                     # 397 tests (including live Lean 4.34 & 4.9 compilation + Phase 1-5, v0.7.0 & v0.8.0 WP1-5 suites)
pytest -q -k redteam          # 160 red-team tests (governor, gate, sandbox, core, transfer, ashby, prover, certificates, verifier, observatory)
prometheus-governor --help
prometheus-governor verify --help
prometheus-observatory --help
prometheus-report --help
prometheus-verify-worlds --help
prometheus-benchmark --help
prometheus-preflight
```

## Where things stand (`v0.8.0` on `main` — Phases 0–2 live-verified on Colab; Phases 3–5, WP1–WP5 Tier-2/Tier-3 Mastery, Proof-Carrying Governance & Multi-Gen Replay ready for Colab GPU)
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
- **Phase 4 Foundations & Goedel-Prover-V2 / Lean 4.9 Mathlib (`strategies.py`, `formalizer.py`, `charts.py`, `benchmark.py`, `preflight.py`):**
  - Goedel-Prover-V2-8B native proof-plan prompt (`prompt_style="goedel_v2"`), `per_theorem`
    proving + whole-world assembly, multi-turn Lean 4 compiler-error self-correction
    (`repair_rounds=2`), and cached Lake `LEAN_PATH` / Mathlib v4.9.0 resolution
    (`setup_prover_project`, `lake_lean_path`, `use_mathlib=True`).
  - Code-mutating `AshbyProposer(enable_code_mutations=True)` with structured LLM strategy
    synthesis prompts, 3-stage validation (governor AST + sandbox AST + live sandbox smoke
    test), and full `sandbox_errors` accounting (E2E verified: Governor approves genuine
    sandboxed tool, vetoes Goodharted evaluator).
  - Blanket-respecting closed-loop `Formalizer` (`formalize` + confidence-gated
    `formalize_and_refine`) verified **40/40 (100%)** across Lean `4.34.1` and Lean `4.9.0`.
  - Exact rank-1 optimization in `ExactBayesianBackend` (**3.71× speedup**, machine-precision
    exact) verified across 40-world noise sweeps (**99.7%** at 20% noise), tight-budget Pareto
    curves, and 16-world law-shift recovery (**56.2% → 96.9%**, `+40.6%` gain).
  - Symmetric Governor/Sandbox AST hardening (`operator.attrgetter`/`methodcaller`,
    `string.Formatter`, `.format`/`format_map`, NFKC, AST depth/node bombs) + hardened Lean
    prover anti-cheat (`set_option debug.skipKernelTC`, nested block comments, forbidden imports).
  - Updated 32-cell Colab notebook (`colab/prometheus_runtime.ipynb`, Cells 4d–4i),
    `deploy/rclone-sync.sh` telemetry coverage, `prometheus-preflight` CLI, and `COLAB_RUNBOOK.md`.
- **v0.6.0 Workstreams 1–6 (Colab/Prover Hardening, Strategy Tools, Active Verification, Pareto Ashby, Unified Report & Tier-2 Stress Suite):**
  - Diagnostic `ModelClient.health_check()` (`last_health_error` + configurable `max_retries`),
    `ModelSpec.role` guard blocking prover models from cortex `BakeoffRunner`, checkpoint config
    fingerprinting in `ProverBakeoffRunner`, T4-friendly `per_theorem_max_tokens` + live
    `on_theorem` callbacks, and Lean 4.9 `lakefile.lean` typecheck inside `prometheus-preflight`.
  - Fixed `budget=15` transfer regression (`91.6% → 93.8%`) via Friston-gated analogy probe
    adoption + Hofstadter-refines-MDL-recall blending; upgraded Phase 4 sandboxed Python strategy
    tools with homeostatic early-stop guards (**100.0%** at `B=25` for `precision_focus`, **0%**
    bound violations at `B=40` with **0** sandbox errors).
  - Closed-loop Proof-Guided Active Verification inside `CognitiveAgent`
    (`suggest_witness_confirmation_probes` + `Formalizer.formalize_and_refine`).
  - Multi-objective `ParetoArchive` + multi-file co-mutations + archive crossover in `AshbyProposer`
    and `MultiGenRunner`, plus red-team tests for sandbox state smuggling, CPU DoS, prover
    macro/elab/shadowing attacks, and dual `cortex`+`prover` Governor model pins.
  - Observatory Per-Theorem Prover Diagnostics (per-law pass rates + repair-turn lift histogram)
    and unified `prometheus-report` Markdown/HTML exporter CLI.
  - Opt-in Tier-2 harder stress suite (`src/prometheus/lab/stress_worlds.py`: `n ∈ {7, 8}` carriers
    including `dihedral4`, `quasigroup_nonassoc`, `near_commutative_semigroup`, bursty noise where
    `phase4_tool` beats Gen-0 `82.0% vs 78.1%`, and double mid-run law shifts `63.3% → 85.9%`).
- **v0.7.0 Workstreams 1–6 (Tier-2 Stress Mastery, Noise-Hardened Verification, Cryptographic Audit Verifier & Observatory Integrity — `benchmarks/v0.7.0_stress_ablations.md`):**
  - Online Bayesian channel-noise / burst inference (`EFEParams.adaptive_noise`) + multi-cell
    changepoint separation (`changepoint_min_distinct_cells`) improving Tier-2 `bursty_noise_b60`
    from `82.0% → 89.1%` (`v07_burst_tool`) and double law-shift post-shift accuracy from
    `85.9% → 90.6%` (`+28.1%` over static `62.5%`).
  - Out-of-distribution carrier-size confidence tempering in `AssemblyMemory.recall()` and
    `StructuralAnalogyTransfer` (`ood_size_temper=0.30`) + structural-role associativity witness
    probes: eliminated the Tier-2 `large_carrier_b40` regression (`88.3% → 92.2%`, beating
    `gen0_static` `91.4%`) and pushed Tier-1 40-world `phase2_transfer` to `94.1%` (`B=15`),
    `97.8%` (`B=25`), `100.0%` (`B=60`, `B=500`).
  - Statistical noise-calibrated witness confirmation in `Formalizer.formalize_and_refine`
    (`calibrated_witness_thresholds`): Active Verification hit **100.0%** at both `noise=0.15`
    and `noise=0.20` (`0` spurious claim flips, beating `bayesian_only` `99.4%`); added
    `verify_certificate()` (SHA-256 + anti-cheat + live Lean 4.34/4.9 compile) and error-classified
    Lean 4.9 prover repair prompts (`classify_lean_error`, `build_repair_message`).
  - Read-only end-to-end cryptographic audit verifier (`src/prometheus/governor/verify.py`,
    `prometheus-governor verify`) checking JSONL hash chains, Ed25519 signatures, bundle SHA-256
    hashes, monotonic lineage, zero audit regressions, zero proxy-only gains, and `state.json`
    parity; hardened `rules.py`/`sandbox.py` against `Formatter.parse()` attribute traversal &
    traceback/generator-frame escapes and `prover.py` against `Classical.*`/`deriving`/`private`
    shadowing (**140/140** red-team tests pass).
  - Burst-resilient (`TOOL_BURST_RESILIENT_SCHEDULER`) & large-carrier (`TOOL_LARGE_CARRIER_HUNTER`)
    sandboxed strategy tools, prompt+param+tool co-mutation in `AshbyProposer`, Tier-2 curriculum
    stages & winner formalization in `MultiGenRunner`, and `--tier2 --active-verify --workers` flags
    in `prometheus-benchmark`.
  - Observatory **Cryptographic Audit Integrity** badge/card, **Formal Proof Certificates** viewer,
    safe `?refresh=<sec>` toggle, **Multi-Run Comparison (Deltas vs Active)**, `prometheus-report
    --compare`, and Colab Cell 4j (34-cell notebook).
- **v0.8.0 WP1–WP5 (Prover Reliability, Tier-2 Mastery, Structural Lemma Handoff, Proof-Carrying Governance, Tier-3 Lab v1 Factored Inference & Multi-Gen Replay — `benchmarks/v0.8.0_stress_ablations.md`):**
  - Context-aware `ProverBakeoffRunner` `max_tokens` clamping (`spec_min_max_model_len`,
    `per_theorem_max_tokens=2048` on 4096-context models) + fail-fast on fatal HTTP 400 without
    poisoning checkpoints; auditable dry-run/rollback `deploy/upgrade-governor.sh` and fixed
    `COLAB_RUNBOOK.md` `verify --home` snippet.
  - **WP1:** 2-state quiet/burst HMM + ascertainment-corrected exact Bayesian noise-grid filter
    (`burst_probability`), large-carrier (`n >= 7`) inverse-witness calibration, blanket-safe
    tool telemetry, and EFE-gated `TOOL_BURST_RESILIENT_SCHEDULER` / `TOOL_LARGE_CARRIER_HUNTER`
    slashing Tier-2 bound violations from `75%–100%` to `6.2%–12.5%` across 32 worlds while lifting
    `bursty_noise_b60` (`+3.1%` on dev `600–615`, `+9.4%` on held-out `700–715`, 0 sandbox errors).
  - **WP2:** Cortex ↔ Prover `StructuralProofHints` (`extract_structural_hints_from_tables` /
    `extract_structural_hints_from_world` / blanket-only `extract_hints_from_observations` +
    `render_structural_hint`) wired into `build_prover_messages`, `run_prover_episode`,
    `ProverBakeoffConfig(use_structural_hints=...)` (checkpoint-fingerprinted), and `Formalizer`
    with live Lean 4.9.0 witness-guided proof verification and strict anti-cheat preservation.
  - **WP3:** Proof-carrying governance (`src/prometheus/governor/certificates.py`, opt-in `Policy`
    `require_formal_certificates` / `verify_certificate_lean` / `min_certificate_coverage`,
    fail-closed validation in `Governor.review()` and `verify_run_integrity()`, CLI flags on
    `prometheus-governor policy` & `verify`, and `attach_formal_certificates` in `AshbyProposer`
    & `MultiGenConfig`) checking SHA-256 binding, Lean anti-cheat, canonical `def op`/`f`/`opObs`/`fObs`
    accessors, canonical theorem propositions, canonical `HiddenLawWorld(seed)` table parity, and
    optional live Lean 4 compilation — verified by 20 new tests in `tests/test_redteam_v08.py`.
  - **WP4:** Opt-in Hidden-Law Lab v1 preview (`src/prometheus/lab/tier3_worlds.py`: `Tier3World`,
    14 algebraic laws adding `left_alternative`, `right_alternative`, `flexible`, `medial`,
    `cancellative`, `f_anti_homomorphism` across 10 diverse families with live Lean 4.34 & 4.9
    `decide` verification, keeping Tier-1 `AUDIT_SEEDS 1000–1049` untouched) paired with scalable
    `O(L)` `FactoredBayesianBackend` (`src/prometheus/core/factored_inference.py`, damped algebraic
    factor-graph belief propagation + incremental cell-scoped witness caches) matching
    `ExactBayesianBackend` head-to-head on Tier-1 (**100.0%** at `27.69` vs `38.91` budget) and
    scoring **98.7%** across 14 Tier-3 laws (16 worlds, `budget=80`).
  - **WP5:** Deterministic offline multi-gen LLM mutation replay harness
    (`src/prometheus/core/replay_benchmark.py`: 8-round replay reaching gen 8 with `5/8` 3-stage
    LLM survival, exact `syntax`/`ast_security`/`smoke_test` rejection breakdown, `+20.0%` budget
    reduction, live Goodhart veto, and `verify_run_integrity()` **VERIFIED**), Observatory inline
    SVG Pareto Frontier (`render_pareto_frontier_svg`) + Tier-3 & Replay cards in `server.py` /
    `report.py`, `--tier3`/`--replay` CLI flags in `prometheus-benchmark`, 36-cell Colab notebook
    (Cell 4k), and `dist/prometheus_v1-0.8.0-py3-none-any.whl` built & preflight-verified.
- **Hegemon Testbed Integration (Stage 1 Governance & Stage 2 Cognitive Core — `benchmarks/hegemon_integration_benchmark.md`):**
  - **Pluggable Governor `AuditBackend` (`src/prometheus/governor/audit_backend.py`):** Decoupled
    `Governor` from Hidden-Law Lab via `HiddenLawAuditBackend` (default, unchanged) and
    `HegemonReplayAuditBackend` (`policy.audit_backend="hegemon_replay"`, `--audit-backend` /
    `--audit-config-json` on `prometheus-governor policy`), replaying submitted `hegemon-save-1`
    and `agent_actions` logs strictly inside Hegemon's deterministic Rust engine against
    authoritative scripted opponents (defeating rival collusion, ruleset smuggling, fake scores,
    truncation, symlink/traversal attacks, and 1991 `bug_fired` exploits), plus live replay
    re-verification inside `verify_run_integrity()`.
  - **Stage-1 Runtime Adapter (`src/prometheus/hegemon_adapter/harness.py`, `runner.py`):**
    Validated mutable Hegemon harnesses strictly inside the 5 allowed `harness/` prefixes,
    3-stage sandboxed strategy tool & evaluator validation, `build_hegemon_baseline_bundle`,
    `HegemonAshbyProposer`, `HegemonMultiGenRunner`, Observatory/report Hegemon telemetry, and
    `prometheus-benchmark --hegemon` (verified Gen 0 `0.3750` → Gen 1 `0.5092`, `verify_run_integrity`
    **VERIFIED**).
  - **Stage-2 Cognitive Core on Hegemon (`src/prometheus/hegemon_adapter/{blanket,inference,memory,transfer,cognitive_agent}.py`):**
    Strict fog-of-war Markov blanket (`RestrictedHegemonWorld`, stripping `ruleset` hashes and
    blocking god-view/host methods), Friston `StrategicActiveInference` over `8 × 5 = 40` latent
    `(Phase-8 variant regime, opponent archetype)` hypotheses with Bayesian surprise changepoint
    detection and EFE role scoring, Good's MDL `StrategicAssemblyMemory`, Hofstadter
    `StrategicAnalogyTransfer` with anti-dogmatism surprise veto, closed-loop
    `HegemonCognitiveAgent`, cross-variant shift benchmark across all 7 Phase 8 variants, and
    dedicated red-team suite (`tests/test_redteam_hegemon.py`).

Next (Live Colab GPU Execution — see `COLAB_RUNBOOK.md`):
1. Run `prometheus-preflight` and `sudo bash deploy/upgrade-governor.sh` (dry-run preview before `--apply`), upload `dist/prometheus_v1-0.8.0-py3-none-any.whl` to Drive, and verify `run-001` via `prometheus-governor verify --exchange /var/lib/prometheus-governor/drive/run-001 --home /var/lib/prometheus-governor/home`.
2. Run Cell 4f (Law-Shift), Cell 4j (`v0.7.0`/`v0.8.0` Tier-2 scorecard + audit check), Cell 4k (`v0.8.0` Tier-3 14-law factored inference + WP2 structural hints), and Cell 4b-setup (`goedel-prover-v2-8b`) + Cell 4d-setup (Lean 4.9 + Mathlib v4.9.0) + Cell 4d-run (`per_theorem` `pass@2` + `repair_rounds=2` + `use_structural_hints=True`).
3. Run `prometheus-report --exchange /var/lib/prometheus-governor/drive/run-001 --out-md report.md --out-html report.html`, optionally run Cells 4h/4i, then bootstrap `run-002` (`deploy/init-run-002.sh`), run Cell 4g (pinned multi-gen with Pareto archive), and compare runs via `prometheus-report --compare`.
