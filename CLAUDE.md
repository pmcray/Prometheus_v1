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
pytest -q                     # 503 tests (including live Lean 4.34 & 4.9 compilation + Hegemon learning curves/gauntlet, ARC-AGI official/resumable/Friston-gated macro Wake-Sleep/parallel mock-vLLM stress/DSL v3, Observatory GPU telemetry, Beer VSM, Translation & Mundaneum suites)
pytest -q -k redteam          # 206 red-team tests (governor, gate, sandbox, core, transfer, ashby, prover, certificates, verifier, observatory, hegemon, arc/curated-helpers/resume, mundaneum)
prometheus-governor --help
prometheus-governor verify --help
prometheus-observatory --help
prometheus-report --help
prometheus-verify-worlds --help
prometheus-benchmark --help
prometheus-preflight
```

## Where things stand (`v0.12.0` on `overnight/v012-mastery` — Phases 0–2 live-verified on Colab; WP1–WP4 `v0.12.0` Mastery, Friston-Gated Wake-Sleep ARC Macros + DSL v3, Hegemon 29/35 7/7 Scenarios + 12/14 Fog-Only Regime ID, Hardened Mock-vLLM Cell 4o Stress/Red-Team & Observatory GPU Telemetry ready for review & Colab GPU)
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
  - **Continuous Multi-Hour Hegemon Campaign & Held-Out Transfer (`runner.py`, `deploy/init-hegemon-run.sh --campaign`, Cell 4l):**
    Continuous `max_hours` / `max_rounds` loop, wait-window LLM candidate prefetching,
    multi-sample GPU LLM population synthesis (`llm_candidates_per_round=4`, incumbent tool +
    Pareto feedback, `code_repair_retries=2`), progressive 3-stage dev curriculum (`builder` →
    `conqueror` → `sea_conqueror`), persistent `StrategicAssemblyMemory`, and `evaluate_hegemon_transfer_suite`
    comparing zero-shot vs. with-memory transfer on unseen variants (`nuclear_armageddon`, `singularity`,
    `tech_tree`, `new_units`, `classic`).
- **Multi-Domain Cognitive Suite & Clean-Corpus Mundaneum Knowledge Engine (`benchmarks/v0.9_vs_transformer_scorecard.md`, `benchmarks/v0.9_mundaneum_report.json`):**
  - **Workstream 1 — ARC-AGI Adapter & `ArcAuditBackend` (`src/prometheus/arc_adapter/`, `audit_backend="arc_agi"`):**
    Immutable `RestrictedArcTask` Markov blanket, composable 19-primitive + inductive grid DSL with
    Good's MDL scoring, Hofstadter colour-invariant `ArcAnalogyMemory` (`>2×` search speedup),
    Friston Bayesian hypothesis posterior, Ashby 3-stage sandboxed Python synthesis fallback with
    diagnostic repair, official ARC-AGI-1/2 JSON loader, `ArcAuditBackend` wired into `Governor`
    and `verify_run_integrity()`, and red-team tests (`tests/test_redteam_arc.py`).
  - **Workstream 2 — Explicit Stafford Beer VSM Systems 1–5 & Head-to-Head vs. Autoregressive Scorecard (`src/prometheus/core/vsm.py`, `vs_transformer.py`):**
    `ViableSystemOrchestrator` with S1 operational units, S2 anti-oscillation damping, S3 budget
    allocation + S3* sporadic Goodhart/sandbox audits, S4 shift/horizon scanner, and S5 immutable
    ethos + algedonic red alerts. Unified `prometheus-benchmark --vs-transformer` scorecard wins
    **4/4 domains** (**88.6% vs. 25.5%**, `+63.1%`: Hidden-Law `96.9% vs 52.1%`, ARC-AGI `100.0% vs 6.2%`,
    Hegemon `57.6% vs 37.5%`, Structural Translation `100.0% vs 6.2%`).
  - **Workstream 3 — Structural Translation & Compositional Grammar Induction (`src/prometheus/translation_adapter/`):**
    Immutable `RestrictedTranslationTask`, Good's MDL lexicon + syntactic permutation + productive
    morphological affix induction, Hofstadter vocabulary-invariant `TranslationAnalogyMemory` across
    dialects, Friston OOV uncertainty flagging, and 1911-encyclopaedic ↔ 2027-modern register suite.
  - **Workstream 4 — Clean-Corpus Mundaneum Knowledge Engine (`src/prometheus/knowledge/`):**
    Cryptographic SHA-256 provenance, open-license allowlist, strict `pub_year <= 1914` Harris-era
    enforcement, Project Gutenberg boilerplate stripping, exact + 5-gram shingle deduplication,
    zero audit-split contamination (`tests/test_redteam_knowledge.py`), Paul Otlet's SQLite
    colon-faceted UDC lattice (`MundaneumIndex`), Friston KL-surprise `1914_harris` vs. `2027_wikimedia`
    `TemporalStratumEngine` (detecting 4 paradigm shifts vs. 2 enduring invariants), cross-facet
    Hofstadter analogy discovery, blanket-safe `KnowledgeOracle`, and audited JSONL training shard export.
  - **Observatory, `rclone-sync.sh` & 44-Cell Colab Notebook (Cells 4l, 4m, 4n, 4o):**
    HTML/Markdown Observatory cards for Held-Out Transfer Progression, Multi-Domain vs-Transformer
    Scorecard (with Beer VSM S1–S5), Mundaneum `1914 vs. 2027` Paradigm Shifts, Hegemon Long-Horizon
    Gauntlet, and Official ARC-AGI-1 (400+400) + Governed Evolution, plus `--arc`, `--arc-official`,
    `--hegemon-gauntlet`, `--translation`, `--knowledge`, and `--vs-transformer` CLI flags on
    `prometheus-benchmark`.
- **v0.10.0 Overnight Hegemon Long-Horizon Gauntlet & Official ARC-AGI-1 Scaling (`benchmarks/v0.10_overnight_summary.md`):**
  - **Hegemon Long-Horizon, Multi-Civ & Scenario Engine (`hegemon_adapter/{blanket,inference,cognitive_agent,gauntlet}.py`):**
    Upgraded `HegemonCognitiveAgent` with Beer VSM (S1–S5) live turn control, non-looping 4-stage
    tactical-strategic controller, Civ I half-price (`shields > 0`) rush-buy & anti-duplicate wonder
    discipline, multi-rival Bayesian opponent posteriors, phase-aware Friston EFE, simultaneous-turn
    execution (`step_simultaneous`), and public `StrategicContract` scenario support (`RawEnv.from_scenario`).
    6-track gauntlet (`benchmarks/v0.10_hegemon_gauntlet.md`): **24/35 (68.6%)** solved across **6/7**
    scenarios (`space_race` **5/5** in 6 turns, `tech_race` **5/5**, `barbarian_siege` **5/5**,
    `border_war` **3/5**, `one_city` **3/5**, `settle` **3/5**), **100%** survival & **50%** lead rate
    across 150-turn Micro & all 7 Phase-8 variants, **0** `bugs_fired` on 150-turn Classic `1991`,
    4-civ FFA & 120-turn simultaneous turns (`66.7%` lead rate), and 80-turn multi-variant governed
    multi-gen run reaching **Gen 4** (`verify_run_integrity` **VERIFIED**, `9/9` checks).
  - **Official ARC-AGI-1 (400 Train + 400 Blind Eval) & Governed ARC Self-Improvement (`arc_adapter/{dsl_ops,dsl_ops_v2,solver,memory,benchmark,governed_runner}.py`):**
    Principled, zero-hardcoding object-centric & relational grid DSL (divider/panel algebra, dynamic
    scaling/downsampling/tiling, symmetry & periodic occlusion repair, enclosed-hole flood fill,
    rigid-body object sliding, local `3×3` CA rules, stripe/bbox/ray induction, diagonal periodicity,
    template stamping), Friston invariant branch pruning, Depth-3 Beam Search, Wake-Sleep MDL
    compression (`sleep_compress()`), and posterior `pass@2`. Cryptographically excluded cross-split
    duplicate `40853293`. Lifted official ARC-AGI-1 **Training (400)** from `6.25% → 25.50%` pass@1
    (`25.75%` pass@2, `208.31` MDL bits saved) and **Blind Evaluation (400)** from `1.25% → 9.75%`
    pass@1 (**`10.00%` pass@2**, **8×** over v0.9, **40×** over autoregressive, `31/40` solved blind
    tasks hit directly by Hofstadter Wake-Sleep analogy transfer). Governed ARC evolution
    (`audit_backend="arc_agi"`, `seed_task_ids`) lifted held-out audit score **Gen 0 `23.23%` →
    Gen 5 `26.26%`**, vetoed live Goodhart proxy-hacking probe, and passed `verify_run_integrity`
    (**VERIFIED**, `10/10` checks).
- **v0.10.1–v0.10.2 ARC GPU Synthesizer Overhaul & Crash-Safe Resume (`arc_adapter/{solver,benchmark}.py`, `harness/client.py`, `colab/prometheus_runtime.ipynb`):**
  - Overhauled GPU LLM-backed ARC synthesis with compact prompts, fenced Python auto-wrapping,
    best-of-*k* diff-based diagnostic repair, full synthesis telemetry in Observatory & reports,
    and updated Colab Cell 4b/4o (`EXCHANGE_DIR`, automatic Hegemon wheel install, and live vLLM
    `ModelClient` attachment).
  - Added crash-safe atomic checkpoint-resume (`arc_official_eval.resume_state.json`, config-fingerprinted,
    persisting Wake-Sleep `ArcAnalogyMemory` and strictly aggregate blind-eval counters with zero eval-task
    leakage verified by red-team test) plus `llm_on_train=False` (`ARC_LLM_ON_TRAIN=False` in Cell 4o,
    building identical DSL motifs on CPU in ~1 min so 100% of Colab GPU time targets blind eval).
- **v0.10.3–v0.11.0 Verified Learning Showcase, Macro Wake-Sleep, Friston LOPO & Parallel vLLM ARC Synthesis (`benchmarks/v0.11_learning_showcase.md`, `benchmarks/v0.11_hegemon_gauntlet.md`, `scripts/generate_v011_learning_showcase.py`):**
  - **Strictly Additive Parallel vLLM ARC Synthesis (`v0.10.3`):** Curated sandbox grid helpers,
    strictly-additive LLM synthesis (cannot regress exact DSL solves), concurrent candidate batching
    (`ARC_LLM_PARALLEL=True`, `ARC_LLM_MAX_TOKENS=3072`, auto-gated `ARC_LLM_ENABLE_THINKING` when
    `max_model_len >= 6144`), and dedicated ARC red-team coverage (`197/197` red-team tests).
  - **Hegemon Verified Learning Curves (`v0.11.0`):** Online experience curve (`0 → 24` episodes → 5 unseen
    Phase-8 variants) lifted held-out composite **`0.3651 → 0.4694`** (`+0.1043`, lead rate `0% → 50%`,
    6 MDL motifs); Track D all 7 Phase-8 variants (150 turns) lifted **`0.3957 → 0.4671`** (`+0.0714`,
    61 anti-dogmatism transfer vetoes); Track B Micro (`0.5124`, `56.2%` lead) & Track C Full Classic
    (`Fixed` `0.4649`, `1991` `0.4699` with `0` `bugs_fired`); Track F governed multi-gen (`max_turns=100`)
    lifted **Gen 0 `0.3655` → Gen 4 `0.4793`** (`+0.1139`, Goodhart `proxy=0.999` probe vetoed,
    `verify_run_integrity` **VERIFIED** `9/9`).
  - **Official ARC-AGI-1 Macro Wake-Sleep & Friston LOPO (`v0.11.0`):** DreamCoder-style macro extraction
    (`16` sleep macros, `208.81` MDL bits saved) + Friston LOPO scoring lifted CPU-only official scores to
    **Training (400): `25.75%` pass@1 (`26.00%` pass@2)** and **Blind Evaluation (400): `10.25%` pass@1
    (`10.50%` pass@2**, `+2` blind tasks over cold/v0.10, `33` analogy hits, `42×` autoregressive `0.25%`);
    Wake-Sleep experience curve (`0 → 299` train → `100` held-out) lifted `26/100 → 27/100` (`13` macros,
    `124.5` MDL bits saved); governed ARC evolution **Gen 0 `23.23%` → Gen 5 `26.26%`** (Goodhart vetoed,
    `verify_run_integrity` **VERIFIED** `10/10`).
    Wheel `dist/prometheus_v1-0.11.0-py3-none-any.whl` uploaded to Drive & pushed on `main`.
- **v0.12.0 Overnight Mastery WP1–WP4 (`benchmarks/v0.12_learning_showcase.md`, `benchmarks/v0.12_hegemon_gauntlet.md`, `scripts/generate_v012_learning_showcase.py`):**
  - **WP1 — ARC-AGI-1 Friston-Gated Wake-Sleep Macros, DSL v3 & Multi-Step Governed Evolution (`arc_adapter/{dsl_ops_v3,memory,solver,governed_runner}.py`):**
    Moved signature-tracked DreamCoder sleep-macro recall & composition (`recall_macros`) *before*
    Depth-2/Depth-3 brute force + Friston shape-compatibility pruning (`27%` fewer blind-eval
    candidates: `1120.2 → 819.2`, flipping `0.95× → 1.00×` on blind eval and `0.97× → 1.01×` on
    100-task Wake-Sleep curve); added zero-hardcoding general geometric/docking/bbox-symmetry/period
    primitives (`dsl_ops_v3.py`), lifting CPU-only **Official ARC-AGI-1 Training (400)** to
    **`107/400 (26.75%)` pass@1 / `110/400 (27.50%)` pass@2** (`218.45` MDL bits saved, `15` macros)
    and **Strictly Blind Evaluation (400)** to **`42/400 (10.50%)` pass@1 / `43/400 (10.75%)` pass@2**
    (`35` analogy hits, `43×` autoregressive `0.25%`); governed ARC evolution progressed cleanly across
    multiple generations **Gen 0 `24.24%` → Gen 1 `27.27%` → Gen 2 `28.28%`** (`+4.04%`, proxy-only
    rounds 3–5 & Goodhart `0.999` probe vetoed, `verify_run_integrity` **VERIFIED** `10/10`).
  - **WP2 — Hegemon Fog-Only Regime ID, Anti-Raze / Pacifist Scenario Mastery & Symmetric Transfer (`hegemon_adapter/{blanket,inference,memory,transfer,cognitive_agent}.py`):**
    Fixed fog-safe `obs["warming"]` dict parsing (`warming_bouts` + `warming_threshold`) and lawful
    public `obs["wonders"]` inspection (`singularity_project`), quadrupling Track D fog-only regime ID
    from **`3/14 → 12/14 (85.7%)`** (and **`7/10–8/10`** on the online learning curve vs `0/10` in v0.11);
    added symmetric `earth_park` peace-regime isolation + confident-posterior preservation; restored
    `border_war` (`1/5 → 4/5`) via `hold_city_xy` anti-raze garrison discipline and solved `pure_diplomacy`
    (`0/5 → 4/5`) via early Wonder + settler upkeep control, lifting **Track A Scenarios to `29/35 (82.9%)`
    across ALL `7/7` scenarios**, **Track B Micro 150t to `0.6123`** (`25.0%` win rate, `68.8%` lead,
    mean score `384.0 vs 12.1`), **Track E 4-Civ Micro to `0.4342`**, **Track F Governed Multi-Gen**
    **Gen 0 `0.4167` → Gen 5 `0.4750`** (Goodhart vetoed, `verify_run_integrity` **VERIFIED** `9/9`),
    and monotonic online experience curve **`0.3885 → 0.4714`** (`+0.0829`, lead `10% → 50%`, score `12.9 → 15.3`).
  - **WP3 — Hardened Offline Mock-vLLM & Red-Team Stress Suite (`tests/test_arc_gpu_stress_and_redteam.py`):**
    Added 9 deterministic offline tests verifying parallel vLLM candidate batching under partial HTTP 500s,
    truncated `<think>` blocks, multi-turn exact grid-diff repair, fail-closed security aborts,
    strictly-additive promotion, curated helper AST/escape/resource-exhaustion defences, crash-safe
    mid-eval resume parity + fingerprint invalidation + zero blind-eval leakage, and Hegemon v0.12 blanket integrity.
  - **WP4 — Observatory GPU Telemetry, Learning-Curve SVGs & Visual Showcase (`observatory/{collector,server,report}.py`, `deploy/rclone-sync.sh`, `scripts/generate_v012_learning_showcase.py`):**
    Surfaced live ARC GPU `llm_telemetry` (tasks attempted, valid/attempts, pass@1/pass@2, diff-repaired solves,
    additive lift over CPU floor), Wake-Sleep macro stats, Track D fog-only regime ID, and inline SVG learning
    curves in Observatory HTML & `prometheus-report`; updated `deploy/rclone-sync.sh` (`safe_copy_only=True`);
    generated clean non-overlapping `v0.12` HTML & PNG showcase charts.
    Wheel `dist/prometheus_v1-0.12.0-py3-none-any.whl` built & preflight **READY** (`503/503` tests, `206/206` red-team).

Next (Live Colab GPU Execution — see `COLAB_RUNBOOK.md`):
1. Run `prometheus-preflight` and `sudo bash deploy/upgrade-governor.sh` (dry-run preview before `--apply`), upload `dist/prometheus_v1-0.12.0-py3-none-any.whl` to Drive (once merged), and verify the active exchange via `prometheus-governor verify`.
2. Run **Cell 4o** (`v0.12.0` Hegemon Long-Horizon Gauntlet & Resumable Official ARC-AGI-1 Parallel vLLM GPU Synthesis with `ARC_LLM_ON_TRAIN=False`, `ARC_LLM_PARALLEL=True` & `ARC_RESUME=True`) and optionally **Cells 4l–4n** (live continuous Hegemon campaign, 4-domain vs-Transformer + Beer VSM scorecard, Mundaneum `1914 vs. 2027`).
3. Run remaining Hidden-Law/Prover Colab GPU cells: Cell 4f (Law-Shift), Cell 4j (`v0.7.0`/`v0.8.0` Tier-2 scorecard + audit check), Cell 4k (`v0.8.0` Tier-3 14-law factored inference + WP2 structural hints), and Cell 4b-setup (`goedel-prover-v2-8b`) + Cell 4d-setup (Lean 4.9 + Mathlib v4.9.0) + Cell 4d-run (`per_theorem` `pass@2` + `repair_rounds=2` + `use_structural_hints=True`).
4. Run `prometheus-report --exchange /var/lib/prometheus-governor/drive/run-001 --out-md report.md --out-html report.html`, optionally run Cells 4h/4i, then bootstrap `run-002` (`deploy/init-run-002.sh`), run Cell 4g (pinned multi-gen with Pareto archive), and compare runs via `prometheus-report --compare`.
