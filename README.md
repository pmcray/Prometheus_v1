# Prometheus v1

A small, fully inspectable demonstrator of I.J. Good's ultraintelligence principles
combined with Ashby's ultrastability, Hofstadter's strange loops / analogy, and
Friston's free-energy principle: meaning as compression, recall as probabilistic
regeneration, assembly-style memory, active inference over sparse data, and a
self-improvement loop kept under control by a governor the agent cannot modify.

Design document: *Prometheus v1 Demonstrator: Design and Roadmap* (Claude Docs).

## Status: Post-Audit G0/G1 (`v0.12.0+` on `main`, 515+ tests, 216 red-team, CI + `ruff` clean)

See [Prometheus v1 audit status, issues, gaps and roadmap.pdf](Prometheus%20v1%20audit%20status,%20issues,%20gaps%20and%20roadmap.pdf) for the Dec 2026 audit & 2027 Gates **G0–G5**, [CHANGELOG.md](CHANGELOG.md) for release history, [docs/elo_protocol.md](docs/elo_protocol.md) for the frozen Hegemon Elo protocol, and [COLAB_RUNBOOK.md](COLAB_RUNBOOK.md) for GPU execution.

| Component | State | Where |
| --- | --- | --- |
| Hash-chained audit log | Done, tested | `src/prometheus/common/eventlog.py` |
| Variant bundles (content-hashed harness changes) | Done, tested | `src/prometheus/common/variant.py` |
| Governor: Ed25519 keys, signed approvals & heartbeats, file locking | Done, tested | `src/prometheus/governor/` |
| Governor: fixed rules, audit scoring, proxy-gain check, kill switch | Done, tested | `governor/rules.py`, `governor/service.py` |
| Governor CLI, systemd units, rclone two-way copy & `run-002` bootstrap | Done; deployed on workstation | `governor/cli.py`, `deploy/` |
| Colab-side gate (heartbeat check, verified atomic install, persistent state) | Done; live Drive round-trip verified (`g1c` gen 1, `g2` gen 2, `g3b` gen 3) | `src/prometheus/runtime/gate.py` |
| Sandbox for agent-written code (AST + audit hook + rlimits + pipe IPC) | Done, tested | `src/prometheus/runtime/sandbox.py` |
| Hidden-Law Lab world generator, 8 laws, law shift | Done, tested | `src/prometheus/lab/` |
| Lean 4 ground-truth statement & `decide` proof layer + Lean 4.9 prover project | Done, **1,000 worlds verified** (`v4.34.1`) + isolated `v4.9.0` project | `src/prometheus/lab/lean_layer.py`, `lean/PrometheusProver49/` |
| Resumable Colab runtime notebook (Phases 0–5 + Hegemon/ARC/VSM/Mundaneum + G1 Live LLM Cell 4p, semantic wheel sort, Mathlib v4.9.0 setup, vLLM GPU ARC synthesizer) | Done, syntax & smoke-tested (`46` cells) | `colab/prometheus_runtime.ipynb`, `COLAB_RUNBOOK.md` |
| Foundation-model & Lean 4.9 + Mathlib prover bake-off (`Goedel-Prover-V2-8B` proof-plan, `per_theorem`, `repair_rounds`) | Done; `qwen3-8b` pinned (`b968826d…`), `goedel-prover-v2-8b` wired | `src/prometheus/harness/prover.py`, `src/prometheus/bakeoff/` |
| Observatory dashboard (read-only web UI + JSON API + Phase 1/2/3 cards) | Done, live-verified | `src/prometheus/observatory/` |
| Phase 1 Cognitive core (Markov blanket, Friston EFE, Good MDL memory, hybrid LLM advisor, harness loader) | Done, **live-verified on Colab** (**99.69%** on 200 worlds; **100.0%** on audit `1000–1049`; `g2` approved) | `src/prometheus/core/` |
| Phase 2 Hofstadter structural analogy transfer & Ashby ultrastability proposer | Done, **live-verified on Colab** (`g3` veto caught, `g3b` approved at gen 3, **2,601** hints) | `src/prometheus/core/transfer.py`, `src/prometheus/core/ashby.py` |
| Phase 3 Law-shift stress recovery, Lean 4.9 `pass@k` prover bake-off & pinned multi-gen (`run-002`) | Done, tested (**52.1% → 100.0%** law-shift recovery; pinned `run-002` E2E verified) | `src/prometheus/core/law_shift.py`, `src/prometheus/bakeoff/prover_runner.py`, `src/prometheus/core/multigen.py` |
| Phase 4 Foundations: code-mutating Ashby (`tools/` & `evaluators/`), closed-loop Lean 4 Formalizer, offline Observatory SVG charts/diffs/multi-run, red-team hardening & offline benchmark scorecard | Done, tested (Lean 4.34 & 4.9.0 verified; Goodhart veto E2E verified) | `src/prometheus/core/strategies.py`, `src/prometheus/core/formalizer.py`, `src/prometheus/observatory/charts.py`, `src/prometheus/core/benchmark.py` |
| `v0.7.0` Hardening & Tier-2 Mastery: online Bayesian noise/burst inference + changepoint separation, cross-size calibrated Hofstadter transfer, noise-hardened Active Verification + diagnostic Lean 4.9 prover repair, end-to-end cryptographic audit verifier (`prometheus-governor verify`), burst/large-carrier sandboxed strategy tools, Tier-2 multi-gen curriculum & Observatory integrity/certificate/delta cards | Done, offline-verified (`benchmarks/v0.7.0_stress_ablations.md`) | `src/prometheus/governor/verify.py`, `src/prometheus/core/inference.py`, `src/prometheus/core/transfer.py`, `src/prometheus/observatory/` |
| `v0.8.0` WP1–WP5 Release: 2-state burst HMM + EFE-gated Tier-2 tools, Cortex ↔ Prover structural lemma handoff, proof-carrying governance (`audit_certificates.json` canonical Lean verification + 20 v0.8 red-team tests), Hidden-Law Lab v1 Tier-3 (14 laws, Lean 4.34 & 4.9) + scalable `O(L)` `FactoredBayesianBackend` (**100.0%** Tier-1, **98.7%** Tier-3), multi-gen LLM mutation replay harness & Observatory Pareto SVG / Tier-3 cards | Done, offline-verified (`benchmarks/v0.8.0_stress_ablations.md`) | `src/prometheus/lab/tier3_worlds.py`, `src/prometheus/core/factored_inference.py`, `src/prometheus/governor/certificates.py`, `src/prometheus/core/replay_benchmark.py`, `src/prometheus/observatory/charts.py` |
| `v0.9.0`–`v0.10.0` Multi-Domain & Hegemon/ARC-AGI Scaling: pluggable Governor `AuditBackend` (`hidden_law`, `hegemon_replay`, `arc_agi`), Beer VSM (`S1–S5`), multi-domain heuristic scorecard (superseded by G1 real-transformer scorecard), Structural Translation, Clean-Corpus Mundaneum (`1914` vs. `2027`), Hegemon 6-track long-horizon gauntlet (`24/35` scenarios, 150-turn survival, governed Gen 4), and Official ARC-AGI-1 (400 Train `25.50%` / 400 Eval `10.00%` `pass@2`, governed Gen 0 `23.23%` → Gen 5 `26.26%`) | Done, offline-verified (`benchmarks/v0.10_overnight_summary.md`) | `src/prometheus/governor/audit_backend.py`, `src/prometheus/hegemon_adapter/`, `src/prometheus/arc_adapter/`, `src/prometheus/translation_adapter/`, `src/prometheus/knowledge/`, `src/prometheus/core/vsm.py` |
| `v0.10.1`–`v0.10.2` ARC GPU Synthesizer Overhaul & Crash-Safe Resume: compact prompts, fenced Python auto-wrapping, best-of-*k* diff-based repair, full synthesis telemetry, crash-safe sidecar checkpoint-resume (`arc_official_eval.resume_state.json`, strict blind-eval firewall), `llm_on_train=False` CPU Wake-Sleep training mode, and Colab Cell 4b/4o live vLLM wiring | Done, tested (`488/488` tests, `196/196` red-team) | `src/prometheus/arc_adapter/solver.py`, `src/prometheus/arc_adapter/benchmark.py`, `src/prometheus/harness/client.py`, `colab/prometheus_runtime.ipynb` |
| `v0.10.3`–`v0.11.0` Verified Learning Showcase, Macro Wake-Sleep, Friston LOPO & Parallel vLLM ARC Synthesis: strictly-additive ARC LLM synthesis with curated sandbox helpers & parallel vLLM candidate batching, Hegemon online experience transfer curve (`0.3651 → 0.4694`, lead `0% → 50%`), Track D Phase-8 memory lift (`+0.0714`), governed Gen 0 `0.3655` → Gen 4 `0.4793` (Goodhart vetoed, `verify_run_integrity` VERIFIED), and Official ARC-AGI-1 CPU Macro Wake-Sleep (**25.75% / 26.00%** Train, **10.25% / 10.50%** Blind Eval `pass@1/pass@2`, `16` macros, `208.81` MDL bits saved) + HTML/PNG visual showcase | Done, tested (`494/494` tests, `197/197` red-team; `benchmarks/v0.11_learning_showcase.md`) | `src/prometheus/arc_adapter/`, `src/prometheus/hegemon_adapter/`, `scripts/generate_v011_learning_showcase.py`, `benchmarks/v0.11_learning_showcase.html`, `colab/prometheus_runtime.ipynb` |
| `v0.12.0` Overnight Mastery & Hegemon Elo: Friston-gated pre-search Wake-Sleep ARC macros + DSL v3 (`110/400` **27.50%** Train / `43/400` **10.75%** Eval `pass@2` CPU-only), Hegemon `29/35` across `7/7` scenarios, `12/14` fog-only regime ID, offline mock-vLLM stress/red-team suite & Observatory GPU telemetry | Done, tested (`benchmarks/v0.12_learning_showcase.md`) | `src/prometheus/arc_adapter/dsl_ops_v3.py`, `src/prometheus/hegemon_adapter/`, `tests/test_arc_gpu_stress_and_redteam.py` |
| **G0 / G1 Audit Response, ARC-AGI-3 & Governor Claim Binding:** Frozen Elo protocol (`docs/elo_protocol.md`), Hegemon `I-1` fix (`ae2c94d`), post-`I-1` Elo + 5-section principle ablations with 95% CIs (`benchmarks/g0_*.md`), sealed ARC-AGI-1 `dev_train`/`dev_val` split (`benchmarks/arc_agi1_sealed_dev_manifest.json`), interactive **ARC-AGI-3** adapter (`6` families + `Arc3ReplayAuditBackend`), real PyTorch causal Transformer & Entity-PPO scorecard (`benchmarks/g1_real_transformer_scorecard.md`), cryptographic/mechanistic Governor claim-to-code binding (+10 red-team tests), Colab **Cell 4p** live LLM G1 runner, CI + `ruff` clean + MIT `LICENSE` | Done locally; Colab GPU live LLM runs (`Qwen3-8B`, `27B–32B`) queued in Cell 4p | `src/prometheus/arc3_adapter/`, `src/prometheus/core/{neural_transformer,stats,ablations}.py`, `src/prometheus/governor/claim_binding.py`, `scripts/run_g0_benchmarks.py`, `scripts/run_g1_transformer_benchmarks.py` |

### Phase 0 vs Phase 1 Benchmark (`seeds 0–199`, `noise=0.05`, `budget=500.0`)

| System | 200-World Accuracy | Associativity | Mean Budget / 500 | Early-Stop | Audit `1000–1049` |
| --- | --- | --- | --- | --- | --- |
| Majority-vote floor | ~66.0% | — | — | — | 44.0%–56.0% |
| Phase 0 raw `Qwen/Qwen3-8B` (Colab GPU) | 63.94% | 30.0% | ~150+ (3-pass) | 0% | — |
| Phase 1 `CognitiveAgent` (EFE + MDL memory) | **99.69%** (1595/1600) | **99.0%** | **36.59** | **98.0%** | **100.00%** (read-only memory) |

Run `pytest -q` for the full suite, or `pytest -q -k redteam` for the governor/gate/sandbox/core/prover red-team checks.

## Layout

```
src/prometheus/
  common/       canonical JSON + hashing, event log, variant bundles    (shared)
  governor/     runs on the workstation only: keys, tokens, policy, rules, service, CLI
  runtime/      runs on Colab: cryptographic gate + hardened subprocess sandbox
  lab/          Hidden-Law Lab: planted algebraic worlds, law catalogue, audit, Lean 4 layer
  core/                 protected cognitive core: Markov blanket, EFE/Factored BP, MDL memory, Beer VSM, agent
  harness/              model client (vLLM OpenAI API), prompts/advisor, episode & prover runners
  bakeoff/              candidate model registry (GPU-aware vLLM flags) + resumable MLflow runner
  observatory/          local read-only workstation dashboard (HTML + /api/snapshot + report CLI)
  hegemon_adapter/      Hegemon testbed adapter: fog-of-war blanket, active inference, 6-track gauntlet, multi-gen
  arc_adapter/          ARC-AGI-1/2 adapter: relational DSL, Wake-Sleep MDL, GPU synthesizer, governed evolution
  arc3_adapter/         Interactive ARC-AGI-3 unknown-rule adapter: 6 game families, active inference, causal Transformer & LLM baselines
  translation_adapter/  compositional grammar induction & 1911 ↔ 2027 structural translation adapter
  knowledge/            Clean-Corpus Mundaneum engine: UDC lattice, provenance, 1914 vs. 2027 paradigm shifts
lean/           pinned Lean 4 toolchain, Mathlib manifest, and 1,000-world proof certificate
colab/          resumable Colab runtime + Phase 1 cognitive + bake-off notebook
tests/          pytest suite (red-team cases named test_redteam_*)
deploy/         systemd units and rclone two-way copy script for the governor workstation
```

## How the pieces fit

```
Colab runtime                       Google Drive (rclone)         Linux workstation
-------------                       ---------------------         -----------------
Ashby loop proposes variant  --->   proposals/<name>/      --->   governor: rules,
  (bundle + audit_claims.json)                                    audit re-scored from
                                                                  ground truth, signs
gate.install() verifies      <---   approvals/<name>.json  <---   approve / veto
gate.check_heartbeat()       <---   heartbeat.json         <---   every 5 min (halt flag)
                                    logs/, checkpoints     --->   observatory (127.0.0.1)
```

- The signing key never leaves the workstation. The runtime holds only the public key.
- An approval binds run, generation, the variant's content hash and an expiry, so it
  cannot be replayed onto different files, a different generation or a later time.
- The runtime cannot report its own audit score: it submits claims about the audit
  worlds and the governor rebuilds those worlds from their seeds and scores them.
- No heartbeat, an expired or replayed heartbeat, or a halt flag stops the run at its
  next step. A stopped workstation therefore stops the run, safely.

## Quick start (development)

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q
```

## CLI Entry Points

```bash
# Governor (workstation only)
prometheus-governor keygen --home ~/.prometheus-governor
prometheus-governor policy --home ~/.prometheus-governor --run-id run-001 \
    --audit-seeds 1000-1049 --model-pin cortex=<hf-commit> --model-pin prover=<hf-commit> \
    --require-ready
prometheus-governor init   --home ~/.prometheus-governor --exchange <synced-run-folder> \
    --baseline <baseline-bundle>
prometheus-governor run    --home ~/.prometheus-governor --exchange <synced-run-folder>
prometheus-governor kill   --home ~/.prometheus-governor --exchange <synced-run-folder> --reason "..."
prometheus-governor verify --home ~/.prometheus-governor --exchange <synced-run-folder>

# Observatory dashboard (workstation only, read-only, binds 127.0.0.1)
prometheus-observatory serve    --exchange <synced-run-folder> --governor-home ~/.prometheus-governor
prometheus-observatory snapshot --exchange <synced-run-folder> --governor-home ~/.prometheus-governor

# Batch Lean 4 verification of Hidden-Law Lab ground-truth proofs
prometheus-verify-worlds --seeds 0-999 --workers 8 --out lean/verified_1000_worlds.json

# Reproducible offline multi-phase + Tier-2 + Tier-3 + Replay + Multi-Domain benchmark scorecard
prometheus-benchmark --quick --tier2 --tier3 --replay --active-verify --workers 4 --out-md scorecard.md --out-json scorecard.json
# Multi-domain flags: --hegemon, --hegemon-gauntlet, --arc, --arc-official, --translation, --knowledge, --vs-transformer

# Read-only Colab & workstation pre-flight check (version, notebook, pins, Lean 4.34 & 4.9 + lakefile, rclone)
prometheus-preflight

# Unified or side-by-side comparative Markdown/HTML experiment report
prometheus-report --exchange <synced-run-folder> --governor-home ~/.prometheus-governor \
    --out-md report.md --out-html report.html
prometheus-report --exchange <run-001-folder> --compare <run-002-folder> --out-md compare.md
```

For unattended operation use `deploy/prometheus-governor.service` (systemd 250+ for
encrypted credentials: `systemd-creds encrypt`) with `deploy/rclone-sync.sh` on
`deploy/rclone-sync.timer`. The governor service itself is denied network access; only
the rclone job talks to Drive.

## Known limits of Phase 0

- On Colab (no user namespaces), the sandbox relies on isolated subprocess execution
  (`python -I`, stripped env), static AST screening, a strict allowlist import hook,
  an irreversible CPython `sys.addaudithook`, and kernel rlimits (`RLIMIT_CPU`,
  `RLIMIT_AS`, `RLIMIT_NPROC`).
- Rules are strict by design: a false veto costs one generation, a false approval
  could cost the run.
- `lean/PrometheusLaws/lean-toolchain` currently pins `v4.34.1` for Lean core `decide`
  ground-truth proofs; if `Goedel-Prover-V2-8B` is selected for the prover role, align
  the prover's Lean/Mathlib toolchain (Lean 4.9) before running Phase 0 step 5b.
- The Hidden-Law Lab currently covers finite algebraic structures with 8 laws. A
  majority-vote guesser scores about 66% on law claims; that is the floor the agent
  must beat.
