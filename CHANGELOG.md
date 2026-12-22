# Changelog — Prometheus v1

All notable release milestones for Prometheus v1. See `CLAUDE.md` for current settled
design decisions and active status, and `Prometheus v1 audit status, issues, gaps and roadmap.pdf`
for the Dec 2026 audit and 2027 Gates G0–G5 roadmap.

---

## Unreleased — Post-Audit G0/G1 Measurement, ARC-AGI-3 & Governor Claim Binding (`v0.12.0+`, Dec 2026)
- **G0 Measurement & Engineering Hygiene:**
  - Fixed Hegemon `I-1` (`RawEnv.winners()` returning `list[int]` via `Vec<u32>` instead of Python `bytes`), committed & pushed in Hegemon `ae2c94d` (49/49 tests).
  - Published frozen Hegemon Elo & evaluation protocol (`docs/elo_protocol.md`), unified `hegemon_composite_v1` (`src/prometheus/hegemon_adapter/metrics.py`), statistical bootstrap CI & Wald SPRT helpers (`src/prometheus/core/stats.py`), and post-`I-1` corrected Elo + 5-section principle ablation reports (`benchmarks/g0_hegemon_elo_corrected.{json,md}`, `benchmarks/g0_ablation_report.{json,md}`).
  - Sealed ARC-AGI-1 development split manifest (`benchmarks/arc_agi1_sealed_dev_manifest.json`: 299 `dev_train` / 100 `dev_val`, cross-split duplicate `40853293` excluded; public evaluation sealed to once-per-release).
  - Relabelled offline heuristic baselines (`offline_heuristic_baseline`) and synthetic DSL ARC self-tests (`synthetic_dsl_self_test=True`) across `core/vs_transformer.py` and superseded `v0.9`/`v0.10` scorecard headers.
  - Added GitHub Actions CI (`.github/workflows/ci.yml`) running `ruff check --select F,E9,B src tests scripts` (0 findings) + `pytest -q -rs`, MIT `LICENSE`, Lean auto-skip (`tests/conftest.py`), and personal-path cleanup.
- **G1 Real Transformer Baselines & Interactive ARC-AGI-3:**
  - Built interactive unknown-rule **ARC-AGI-3** adapter (`src/prometheus/arc3_adapter/`) across 6 game families + `Arc3ReplayAuditBackend` + `InteractiveArc3LLMArm`.
  - Evaluated real PyTorch causal Transformers (`core/neural_transformer.py`, `arc3_adapter/baselines.py`) and Hegemon Entity-Attention PPO (`benchmarks/g1_real_transformer_scorecard.{json,md}`): Prometheus beats causal Transformers on ARC-AGI-3 OOD (`100.0%` vs `3.3%`, `p=0.001`) and 14-law Hidden-Law (`91.1%` vs `70.1%`, `p=0.001`), while Entity-Attention PPO still beats Prometheus on Hegemon (`23.2%` vs `76.8%` on unseen Phase-8 variants).
  - Added thread-safe token & wall-clock telemetry to `ModelClient` (`usage_snapshot()`), 95% bootstrap CIs and compute accounting across all domains in `core/vs_transformer.py`, and Colab **Cell 4p** (`colab/prometheus_runtime.ipynb`, 46 cells) for live local open-weight LLM G1 runs (`Qwen3-8B` / `27B–32B`).
- **Governor Claim-to-Code Binding:**
  - Added cryptographic & mechanistic claim-to-code binding (`src/prometheus/governor/claim_binding.py`), challenge-nonce anti-precomputation, `Arc3ReplayAuditBackend`, and 10 red-team tests (`tests/test_redteam_claim_binding.py`), without executing untrusted code on the workstation.

## `v0.12.0` (Dec 19, 2026) — Overnight Mastery & Hegemon Elo Baseline
- **ARC-AGI-1 (CPU-only):** Friston-gated pre-search Wake-Sleep macros + DSL v3 (`arc_adapter/dsl_ops_v3.py`) reached `107/400 (26.75%)` pass@1 / `110/400 (27.50%)` pass@2 on Training (`218.45` MDL bits saved, `15` macros) and `42/400 (10.50%)` pass@1 / `43/400 (10.75%)` pass@2 on Evaluation (`27%` fewer candidates); governed ARC evolution Gen 0 `24.24%` → Gen 2 `28.28%` (`verify_run_integrity` VERIFIED `10/10`).
- **Hegemon:** Added `HegemonTournamentPlayer` and recorded anchored Micro & Classic opening Elo baselines; fixed fog-safe `obs["warming"]` & `obs["wonders"]` parsing (`12/14` fog-only regime ID), Track A `29/35` across all `7/7` scenarios, Track B Micro `0.6123`, Track F Gen 0 `0.4167` → Gen 5 `0.4750`.
- **Testing & Observatory:** Added offline mock-vLLM parallel stress & red-team suite (`tests/test_arc_gpu_stress_and_redteam.py`), Observatory GPU telemetry + SVG learning curves (`benchmarks/v0.12_learning_showcase.html`).

## `v0.10.1`–`v0.11.0` (Dec 10–14, 2026) — ARC GPU Synthesizer, Crash-Safe Resume & Learning Showcase
- Strictly additive parallel vLLM ARC synthesis with curated sandbox helpers, compact prompts, fenced Python auto-wrap, best-of-*k* diff repair, and atomic checkpoint-resume (`arc_official_eval.resume_state.json`, `llm_on_train=False`).
- DreamCoder-style Wake-Sleep macro extraction (`16` macros, `208.81` MDL bits saved) + Friston LOPO scoring (`benchmarks/v0.11_learning_showcase.html`).
- Hegemon online experience transfer curve (`0.3651 → 0.4694`), Track D memory lift (`+0.0714`), and governed Gen 0 `0.3655` → Gen 4 `0.4793`.

## `v0.9.0`–`v0.10.0` (Dec 4–10, 2026) — Multi-Domain Suite, Hegemon Integration, ARC-AGI-1 & Mundaneum
- Decoupled Governor via pluggable `AuditBackend` (`hidden_law`, `hegemon_replay`, `arc_agi`).
- Integrated Hegemon testbed: fog-of-war Markov blanket, `StrategicActiveInference`, `StrategicAssemblyMemory`, `StrategicAnalogyTransfer`, 6-track long-horizon gauntlet, and continuous campaign runner (Cell 4l).
- Added ARC-AGI-1/2 relational DSL (`dsl_ops.py`, `dsl_ops_v2.py`), official 400+400 evaluation, and governed ARC evolution (`arc_agi` backend).
- Added explicit Beer VSM (`core/vsm.py`), Structural Translation (`translation_adapter/`), and Clean-Corpus Mundaneum knowledge engine (`knowledge/`, 1914 Harris vs. 2027 Wikimedia).

## `v0.8.0` (Dec 3, 2026) — Tier-2 Mastery, Structural Lemma Handoff, Proof-Carrying Governance & Tier-3 Lab
- 2-state quiet/burst HMM + ascertainment-corrected noise-grid filter + EFE-gated Tier-2 strategy tools.
- Cortex ↔ Prover `StructuralProofHints` wired into Lean 4.9 prover episodes and `Formalizer`.
- Proof-carrying governance (`governor/certificates.py`, opt-in `require_formal_certificates` / `verify_certificate_lean` + 20 v0.8 red-team tests).
- Opt-in Hidden-Law Lab v1 Tier-3 (`lab/tier3_worlds.py`, 14 algebraic laws, Lean 4.34 & 4.9 verified) + scalable `O(L)` `FactoredBayesianBackend` (`core/factored_inference.py`).
- Offline multi-gen LLM mutation replay harness (`core/replay_benchmark.py`) and Observatory Pareto Frontier SVG.

## `v0.6.0`–`v0.7.0` (Dec 1–2, 2026) — Tier-2 Stress Suite, Active Verification & Audit Verifier
- Online Bayesian channel-noise inference, changepoint separation, OOD carrier-size tempering, noise-calibrated witness confirmation in `Formalizer.formalize_and_refine`, and error-classified Lean 4.9 prover repair prompts.
- Read-only end-to-end cryptographic audit verifier (`governor/verify.py`, `prometheus-governor verify`) + Observatory Audit Integrity & Multi-Run Comparison cards.
- Opt-in Tier-2 harder stress suite (`lab/stress_worlds.py`), Pareto archive + multi-file co-mutations, and unified `prometheus-report` exporter.

## Phases 0–4 Foundations (`v0.1.0`–`v0.5.0`, Nov 24–30, 2026)
- Hash-chained event log, Ed25519 Governor + Colab gate, hardened subprocess sandbox (`python -I`, AST screen, import allowlist, audit hook, rlimits, pipe IPC), and workstation systemd/rclone deployment.
- Live Colab verification (`run-001`): `qwen3-8b` raw baseline `63.94%`, Phase 1+2 `CognitiveAgent` **99.69%** on 200 worlds (`100.0%` on audit `1000–1049`), `g1c` / `g2` / `g3b` approved & installed (`g3` veto verified live), forced restart recovery & governor-stop halt verified.
- Hidden-Law Lab Lean 4 ground-truth proof layer (`v4.34.1`, 1,000 worlds verified) + isolated Lean `4.9.0` + Mathlib prover project (`Goedel-Prover-V2-8B` proof-plan, `per_theorem`, multi-turn repair).
- Phase 2 Hofstadter `StructuralAnalogyTransfer` & Ashby `HomeostaticMonitor` / `AshbyProposer`, Phase 3 `law_shift.py` (`52.1% → 100.0%`) & pinned `MultiGenRunner`, Phase 4 code-mutating Ashby (`enable_code_mutations=True`) & closed-loop `Formalizer` (`40/40` across Lean 4.34 & 4.9).
