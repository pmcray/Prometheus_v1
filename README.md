# Prometheus v1

A small, fully inspectable demonstrator of I.J. Good's ultraintelligence principles
combined with Ashby's ultrastability, Hofstadter's strange loops / analogy, and
Friston's free-energy principle: meaning as compression, recall as probabilistic
regeneration, assembly-style memory, active inference over sparse data, and a
self-improvement loop kept under control by a governor the agent cannot modify.

Design document: *Prometheus v1 Demonstrator: Design and Roadmap* (Claude Docs).

## Status: `v0.8.0` on `main` (Phases 0–2 live-verified on Colab `g3b` gen 3; Phases 3–5, Burst-Regime HMM, Cortex ↔ Prover Structural Lemma Handoff, Proof-Carrying Governance, Hidden-Law Lab v1 Tier-3 14-Law Factored Inference & Multi-Gen LLM Replay complete — see `COLAB_RUNBOOK.md`)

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
| Resumable Colab runtime notebook (Phases 0–5: Cells 4–4k, semantic wheel sort, Mathlib v4.9.0 setup, Tier-2/Tier-3 scorecards + audit check) | Done, syntax & smoke-tested (`36` cells) | `colab/prometheus_runtime.ipynb`, `COLAB_RUNBOOK.md` |
| Foundation-model & Lean 4.9 + Mathlib prover bake-off (`Goedel-Prover-V2-8B` proof-plan, `per_theorem`, `repair_rounds`) | Done; `qwen3-8b` pinned (`b968826d…`), `goedel-prover-v2-8b` wired | `src/prometheus/harness/prover.py`, `src/prometheus/bakeoff/` |
| Observatory dashboard (read-only web UI + JSON API + Phase 1/2/3 cards) | Done, live-verified | `src/prometheus/observatory/` |
| Phase 1 Cognitive core (Markov blanket, Friston EFE, Good MDL memory, hybrid LLM advisor, harness loader) | Done, **live-verified on Colab** (**99.69%** on 200 worlds; **100.0%** on audit `1000–1049`; `g2` approved) | `src/prometheus/core/` |
| Phase 2 Hofstadter structural analogy transfer & Ashby ultrastability proposer | Done, **live-verified on Colab** (`g3` veto caught, `g3b` approved at gen 3, **2,601** hints) | `src/prometheus/core/transfer.py`, `src/prometheus/core/ashby.py` |
| Phase 3 Law-shift stress recovery, Lean 4.9 `pass@k` prover bake-off & pinned multi-gen (`run-002`) | Done, tested (**52.1% → 100.0%** law-shift recovery; pinned `run-002` E2E verified) | `src/prometheus/core/law_shift.py`, `src/prometheus/bakeoff/prover_runner.py`, `src/prometheus/core/multigen.py` |
| Phase 4 Foundations: code-mutating Ashby (`tools/` & `evaluators/`), closed-loop Lean 4 Formalizer, offline Observatory SVG charts/diffs/multi-run, red-team hardening & offline benchmark scorecard | Done, tested (Lean 4.34 & 4.9.0 verified; Goodhart veto E2E verified) | `src/prometheus/core/strategies.py`, `src/prometheus/core/formalizer.py`, `src/prometheus/observatory/charts.py`, `src/prometheus/core/benchmark.py` |
| `v0.7.0` Hardening & Tier-2 Mastery: online Bayesian noise/burst inference + changepoint separation, cross-size calibrated Hofstadter transfer, noise-hardened Active Verification + diagnostic Lean 4.9 prover repair, end-to-end cryptographic audit verifier (`prometheus-governor verify`), burst/large-carrier sandboxed strategy tools, Tier-2 multi-gen curriculum & Observatory integrity/certificate/delta cards | Done, offline-verified (`benchmarks/v0.7.0_stress_ablations.md`) | `src/prometheus/governor/verify.py`, `src/prometheus/core/inference.py`, `src/prometheus/core/transfer.py`, `src/prometheus/observatory/` |
| `v0.8.0` WP1–WP5 Release: 2-state burst HMM + EFE-gated Tier-2 tools, Cortex ↔ Prover structural lemma handoff, proof-carrying governance (`audit_certificates.json` canonical Lean verification + 20 v0.8 red-team tests), Hidden-Law Lab v1 Tier-3 (14 laws, Lean 4.34 & 4.9) + scalable `O(L)` `FactoredBayesianBackend` (**100.0%** Tier-1, **98.7%** Tier-3), multi-gen LLM mutation replay harness & Observatory Pareto SVG / Tier-3 cards | Done, offline-verified (`benchmarks/v0.8.0_stress_ablations.md`) | `src/prometheus/lab/tier3_worlds.py`, `src/prometheus/core/factored_inference.py`, `src/prometheus/governor/certificates.py`, `src/prometheus/core/replay_benchmark.py`, `src/prometheus/observatory/charts.py` |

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
  core/         protected Phase 1 cognitive core: Markov blanket, EFE, MDL memory, harness loader, agent
  harness/      model client (vLLM OpenAI API), prompts/advisor, episode & prover runners
  bakeoff/      candidate model registry (GPU-aware vLLM flags) + resumable MLflow runner
  observatory/  local read-only workstation dashboard (HTML + /api/snapshot + CLI)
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

# Reproducible offline multi-phase + Tier-2 + Tier-3 + Replay benchmark scorecard (Gen 0 -> Lab v1)
prometheus-benchmark --quick --tier2 --tier3 --replay --active-verify --workers 4 --out-md scorecard.md --out-json scorecard.json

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
