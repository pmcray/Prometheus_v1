# Prometheus v1: context for Claude Code

## What this is
A small, fully inspectable demonstrator of I.J. Good's ultraintelligence principles
("Speculations Concerning the First Ultraintelligent Machine", 1966), combined with
Ashby's ultrastability (*Design for a Brain*), Hofstadter's strange loops (*GEB*),
Stafford Beer's Viable System Model, and Friston's free-energy principle. The Chief
Scientist is Paul (this machine's owner). Built from scratch: Prometheus v0 code and
definitions do not apply.

The full design is in the Claude Docs document "Prometheus v1 Demonstrator: Design and
Roadmap". Key decisions from it are summarised below; treat them as settled unless Paul
says otherwise.

## Settled design decisions
- **Core lab + multi-domain testbeds:** Hidden-Law Lab (`src/prometheus/lab/`, Tier-1 8 laws + Tier-3 14 laws with Lean 4 proofs), Hegemon (`src/prometheus/hegemon_adapter/`), ARC-AGI-1/2 (`src/prometheus/arc_adapter/`), interactive ARC-AGI-3 (`src/prometheus/arc3_adapter/`), Structural Translation (`src/prometheus/translation_adapter/`), and Clean-Corpus Mundaneum (`src/prometheus/knowledge/`).
- **Foundation model runs locally, no web API, ever.** Open-weight, Apache 2.0, served by vLLM inside a Google Colab GPU runtime. Weights are pinned to Hugging Face commit hashes, safetensors only, custom remote code disabled.
- **Self-improvement is bounded:** up to 10 gated generations per run. Variants may change only `harness/{prompts,mesh,memory_params,tools,evaluators}/`, never model weights, the governor, the audit suite, essential-variable bounds or the Markov-blanket schema.
- **Governor runs on this Linux laptop**, as a systemd service, outside Colab. It talks to Colab only through a Google Drive folder synced with rclone. It holds the only Ed25519 signing key; Colab holds the public key. Colab installs nothing without a signed approval and halts when heartbeats stop, expire, are replayed or carry `halt=true`.
- **Audit scores are computed by the governor**, which rebuilds audit worlds/replays from seeds and checks the runtime's claims against ground truth (plus cryptographic/mechanistic claim-to-code binding in `governor/claim_binding.py`). Proxy-only gains (evaluator score up, audit score not) are vetoed.
- **Evaluation integrity (G0 protocol):** Never report offline heuristics as "autoregressive transformers"; always evaluate with frozen memory (`learn=False`) on held-out seeds; report 95% bootstrap CIs and paired tests (`core/stats.py`); follow `docs/elo_protocol.md` for Hegemon Elo and `benchmarks/arc_agi1_sealed_dev_manifest.json` for ARC development.

## Rules for working in this repo
- Never weaken a governor rule, the gate's checks or a `test_redteam_*` test to make something pass. If a rule blocks legitimate work, stop and ask Paul.
- Every new way of attacking the governor or gate gets a `test_redteam_*` test.
- Agent-generated code must never run on this laptop. The governor process needs no network (the systemd unit denies it); only the rclone job touches Drive.
- Never commit keys, passphrases or `state.json` (see `.gitignore`).
- Run `pytest -q` and `ruff check --select F,E9,B src tests scripts` before every commit; all tests and lint checks must pass.
- Confirm with Paul before any `sudo` step when updating deployed systemd units/venv.

## Commands
```bash
python3 -m venv .venv && . .venv/bin/activate && pip install -e ".[dev]"
pytest -q                                        # Full suite (515+ tests; Lean tests auto-skip if lean binary absent)
pytest -q -k redteam                             # 216 red-team tests (governor, gate, sandbox, claim-binding, adapters)
ruff check --select F,E9,B src tests scripts     # Must pass with 0 findings (enforced in CI)
python scripts/run_g0_benchmarks.py              # Regenerate G0 corrected Elo + 5-section principle ablations
python scripts/run_g1_transformer_benchmarks.py  # Run G1 real PyTorch causal Transformer & Entity-PPO scorecard
prometheus-governor --help
prometheus-governor verify --help
prometheus-observatory --help
prometheus-report --help
prometheus-benchmark --help
prometheus-preflight
```

## Current Status (Post-Audit G0/G1, `v0.12.0+` on `main`)
See `Prometheus v1 audit status, issues, gaps and roadmap.pdf` for the Dec 21, 2026 audit
and Gates **G0–G5** roadmap, and `CHANGELOG.md` for full `v0.1.0`–`v0.12.0` release history.

### Completed in G0 / G1 local prep & Governor hardening
- **G0 Measurement & Hygiene:**
  - Hegemon `I-1` (`RawEnv.winners()` returning `list[int]` via `Vec<u32>`) fixed, tested (49/49), committed & pushed in Hegemon `ae2c94d`.
  - Frozen Elo protocol (`docs/elo_protocol.md`), unified `hegemon_composite_v1` (`hegemon_adapter/metrics.py`), 95% bootstrap CIs + Wald SPRT (`core/stats.py`), and post-`I-1` Elo + 5-section principle ablations (`benchmarks/g0_hegemon_elo_corrected.{json,md}`, `benchmarks/g0_ablation_report.{json,md}`).
  - Sealed ARC-AGI-1 development split (`benchmarks/arc_agi1_sealed_dev_manifest.json`: 299 `dev_train` / 100 `dev_val`, public evaluation sealed to once-per-release); `v0.9`/`v0.10` heuristic scorecards marked superseded.
  - CI (`.github/workflows/ci.yml`), MIT `LICENSE`, `ruff` clean (`0` findings on `F,E9,B`), Lean auto-skip (`tests/conftest.py`), and personal paths removed from `src/`.
- **G1 Real Transformer Baselines & Interactive ARC-AGI-3:**
  - Built interactive unknown-rule **ARC-AGI-3** adapter (`src/prometheus/arc3_adapter/`) across 6 game families + `Arc3ReplayAuditBackend` + `InteractiveArc3LLMArm`.
  - Local neural transformer scorecard (`benchmarks/g1_real_transformer_scorecard.{json,md}`): Prometheus beats real PyTorch causal Transformers on ARC-AGI-3 OOD (`100.0%` vs `3.3%`, `p=0.001`) and 14-law Hidden-Law (`91.1%` vs `70.1%`, `p=0.001`), while Hegemon Entity-Attention PPO still beats Prometheus (`23.2%` vs `76.8%` on unseen Phase-8 variants; corrected Micro Elo `1565.7` `[1460.9, 1667.8]`, Classic 120t opening `1652.3` `[1546.0, 1753.6]`).
  - Added token/wall-clock telemetry to `ModelClient.usage_snapshot()`, 95% CIs + compute accounting across all domains in `core/vs_transformer.py`, and Colab **Cell 4p** (`colab/prometheus_runtime.ipynb`, 46 cells) + `deploy/rclone-sync.sh` sync rules for live local open-weight LLM G1 runs.
- **Governor Claim-to-Code Binding:**
  - Added cryptographic & mechanistic claim-to-code binding (`governor/claim_binding.py`), challenge-nonce rotation, `Arc3ReplayAuditBackend`, and 10 new red-team tests (`tests/test_redteam_claim_binding.py`).

### Next Priorities (to close G0/G1 and start Tracks 2–4)
1. **Colab GPU G1 live LLM run (`Cell 4p` + `Cell 4o`):** Upload updated `prometheus_v1` + Hegemon `ae2c94d` wheels to Drive, run **Cell 4p** against local vLLM `Qwen3-8B` and a `27B–32B` model (all 4 domains, `include_synthetic_arc=False`, equal budgets, 95% CIs, GPU-second/token accounting), run **Cell 4o** live ARC-AGI-1 GPU synthesis, and enter `hegemon.llm.LLMAgent` in the Hegemon Elo pool.
2. **Formal Hegemon Elo ladder:** Run post-`ae2c94d` Elo ladders with `mcts:sims=64` + `llm:<model>` (and scale to `>=200` games/pairing + 650-turn Classic for Gates G2/G3).
3. **Track 2 (Hegemon → G2 Elo 1850 / G3 Elo 2000):** Speed up the Python hot path, train a learned fog-of-war world model + value function, drive rollout-based EFE over macro-plans, add self-play, and retire hand-written Civ rules.
4. **Track 3 (ARC-AGI → G4 30% sealed) & Track 4 (Core Principles → G5):** ARC-AGI-2 baseline, test-time adaptation / LLM-guided program search + learned DSL, Copycat-style fluid analogy, strange-loop self-model, governed mutable meta-improver, and recursive VSM.
